"""确定性化学工具模块（8 个 RDKit / PubChem 工具 + 线程安全离线快照录制/回放）。

工具清单：
1. check_smiles(smiles)                - 校验 SMILES 合法性并返回规范化 SMILES
2. calc_mol_props(smiles)              - 计算 MW / Crippen MolLogP / HBD / HBA / Lipinski（不静默剥盐）
3. name_to_smiles(name)                - 调用 PubChem PUG REST 将英文化合物名转为 SMILES
4. calc_tanimoto_similarity(s1, s2)    - 计算 Morgan ECFP4 指纹 Tanimoto 相似度（显式披露未规范化互变异构）
5. calc_reaction_yield(...)            - 计算化学计量理论产量与实际产率（含 >100% 预警）
6. calc_qed(smiles)                    - 计算定量类药性 QED（含盐/多片段预警）
7. check_pains(smiles)                 - 基于 RDKit PAINS 目录筛查泛测定干扰子结构警示
8. get_ghs_safety(query, query_type)   - 检索 PubChem PUG View GHS 安全分级（主源共识 + 全源最严高危不隐藏）
"""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import re
import threading
from urllib.parse import quote, unquote
import requests
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, QED, FilterCatalog

_pains_params = FilterCatalog.FilterCatalogParams()
_pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS_CATALOG = FilterCatalog.FilterCatalog(_pains_params)

_PUBCHEM_SNAPSHOT_CTX: ContextVar[dict | None] = ContextVar("pubchem_snapshot_ctx", default=None)


class PubChemSnapshotMissError(KeyError):
    """严格回放模式下 PubChem 快照未命中时抛出，防止静默触网破坏跨模型同源性。"""


class _SnapshotResponse:
    """离线回放用的轻量 HTTP 响应替身（与 requests.Response 常用接口一致）。"""

    def __init__(self, status_code: int, payload: object = None, bad_json: bool = False):
        self.status_code = status_code
        self._payload = payload
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("replayed malformed JSON payload")
        return self._payload


def _normalize_pubchem_snapshot_url(url: str) -> str:
    """仅对 PubChem /compound/name/<name>/ 路径段做大小写归一化（对齐 PubChem 大小写不敏感查名接口），
    严格保留 SMILES 与其余路径段的大小写（SMILES 大小写区分芳香/脂肪原子）。"""
    marker = "/compound/name/"
    idx = url.find(marker)
    if idx == -1:
        return url
    rest_start = idx + len(marker)
    next_slash = url.find("/", rest_start)
    if next_slash == -1:
        raw_name = unquote(url[rest_start:]).strip().lower()
        return url[:rest_start] + quote(raw_name, safe="")
    raw_name = unquote(url[rest_start:next_slash]).strip().lower()
    return url[:rest_start] + quote(raw_name, safe="") + url[next_slash:]


def _pubchem_snapshot_key(method: str, url: str, data: dict | None = None) -> str:
    return json.dumps(
        {
            "method": method.upper(),
            "url": _normalize_pubchem_snapshot_url(url),
            "data": data,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _atomic_write_snapshot(path: Path, entries: dict[str, dict]) -> None:
    """原子落盘快照 JSON（写同目录临时文件后 os.replace），防止中断留下半截损坏文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    content = json.dumps(entries, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@contextmanager
def pubchem_snapshot(snapshot_path: str | Path | dict[str, dict], mode: str = "replay"):
    """PubChem 请求录制/回放上下文管理器（也支持离线 Mock 故障注入与序列回放）。

    mode:
      - "off": 直连网络（不读写快照）
      - "replay": 严格只读回放，未命中直接抛 PubChemSnapshotMissError（若快照显式含 "__default__" 键则走默认回放）
      - "record": 总是发真实请求并写入/更新快照文件
      - "record_or_replay": 命中则回放，未命中则请求并补录进快照文件
    """
    if mode not in {"off", "replay", "record", "record_or_replay"}:
        raise ValueError(f"不支持的 PubChem 快照模式: {mode!r}")
    if mode == "off":
        yield {"mode": "off", "hits": 0, "misses": 0, "recorded": 0, "fallback_hits": 0}
        return

    path: Path | None = None
    entries: dict[str, dict] = {}
    if isinstance(snapshot_path, dict):
        if mode != "replay":
            raise ValueError("内存 dict 快照仅支持 mode='replay'")
        entries = dict(snapshot_path)
    else:
        path = Path(snapshot_path)
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError(f"PubChem 快照文件格式非法（需为 JSON 对象）: {path}")
            entries = raw
        elif mode == "replay":
            raise FileNotFoundError(f"PubChem 严格回放快照不存在: {path}")

    stats = {"mode": mode, "hits": 0, "misses": 0, "recorded": 0, "fallback_hits": 0}
    state = {
        "mode": mode,
        "path": path,
        "entries": entries,
        "dirty": False,
        "since_flush": 0,
        "stats": stats,
        "seq_cursors": {},
        "lock": threading.Lock(),
    }
    token = _PUBCHEM_SNAPSHOT_CTX.set(state)
    try:
        yield stats
    finally:
        _PUBCHEM_SNAPSHOT_CTX.reset(token)
        with state["lock"]:
            if state["dirty"] and path is not None and mode in {"record", "record_or_replay"}:
                _atomic_write_snapshot(path, entries)
                state["dirty"] = False
                state["since_flush"] = 0


def _pubchem_request(method: str, url: str, *, data: dict | None = None, timeout: int | float = 10):
    """统一封装 PubChem GET/POST：未启快照时直接调用 requests.get/post，保持 monkeypatch 100% 兼容。"""
    ctx = _PUBCHEM_SNAPSHOT_CTX.get()
    key = _pubchem_snapshot_key(method, url, data) if ctx is not None else None

    if ctx is not None:
        with ctx["lock"]:
            raw_entry = None
            lookup_key = key
            if ctx["mode"] in {"replay", "record_or_replay"}:
                if key in ctx["entries"]:
                    ctx["stats"]["hits"] += 1
                    raw_entry = ctx["entries"][key]
                elif "__default__" in ctx["entries"]:
                    ctx["stats"]["hits"] += 1
                    ctx["stats"]["fallback_hits"] += 1
                    raw_entry = ctx["entries"]["__default__"]
                    lookup_key = "__default__"
                elif ctx["mode"] == "replay":
                    ctx["stats"]["misses"] += 1
                    raise PubChemSnapshotMissError(f"PubChem 严格回放未命中（禁止静默触网）: {key}")
            if raw_entry is not None:
                if (
                    isinstance(raw_entry, dict)
                    and isinstance(raw_entry.get("sequence"), list)
                    and raw_entry["sequence"]
                ):
                    seq = raw_entry["sequence"]
                    idx = ctx["seq_cursors"].get(lookup_key, 0)
                    entry = dict(seq[min(idx, len(seq) - 1)])
                    ctx["seq_cursors"][lookup_key] = idx + 1
                else:
                    entry = dict(raw_entry)
            else:
                entry = None
        if entry is not None:
            err_kind = entry.get("error")
            if err_kind == "timeout":
                raise requests.Timeout(entry.get("message", "replayed PubChem timeout"))
            if err_kind == "request_exception":
                raise requests.RequestException(entry.get("message", "replayed PubChem request error"))
            return _SnapshotResponse(
                status_code=int(entry["status_code"]),
                payload=entry.get("payload"),
                bad_json=bool(entry.get("bad_json", False)),
            )

    try:
        if method.upper() == "POST":
            resp = requests.post(url, data=data, timeout=timeout)
        else:
            resp = requests.get(url, timeout=timeout)
    except requests.Timeout as e:
        # 仅显式 record 模式落盘故障；record_or_replay 严禁固化瞬时网络超时，防止毒化同题重试与后续模型
        if ctx is not None and ctx["mode"] == "record":
            with ctx["lock"]:
                ctx["entries"][key] = {"error": "timeout", "message": str(e)}
                ctx["dirty"] = True
                ctx["stats"]["recorded"] += 1
        raise
    except requests.RequestException as e:
        if ctx is not None and ctx["mode"] == "record":
            with ctx["lock"]:
                ctx["entries"][key] = {"error": "request_exception", "message": str(e)}
                ctx["dirty"] = True
                ctx["stats"]["recorded"] += 1
        raise

    if ctx is not None and ctx["mode"] in {"record", "record_or_replay"}:
        try:
            payload = resp.json()
            bad_json = False
        except ValueError:
            payload = None
            bad_json = True
        # record_or_replay 仅缓存确定性结果（HTTP 200/404 且 JSON 合法），不固化 429/5xx 或损坏响应
        should_cache = ctx["mode"] == "record" or (
            resp.status_code in {200, 404} and not bad_json
        )
        if should_cache:
            with ctx["lock"]:
                ctx["entries"][key] = {
                    "status_code": resp.status_code,
                    "payload": payload,
                    "bad_json": bad_json,
                }
                ctx["dirty"] = True
                ctx["since_flush"] += 1
                ctx["stats"]["recorded"] += 1
                if ctx["since_flush"] >= 10:
                    _atomic_write_snapshot(ctx["path"], ctx["entries"])
                    ctx["dirty"] = False
                    ctx["since_flush"] = 0

    return resp

# 工具 1：校验 SMILES 合法性并转成规范化 SMILES（纯本地 RDKit 计算）
def check_smiles(smiles: str) -> dict:
    if not isinstance(smiles, str):
       return {"valid": False, "canonical_smiles": None, "error": "SMILES 必须是字符串"}

    cleaned = smiles.strip()

    if cleaned == "":
       return {"valid": False, "canonical_smiles": None, "error": "SMILES 不能为空"}

    if len(cleaned.split()) > 1:
       return {"valid": False, "canonical_smiles": None, "error": "SMILES 不能包含空格或空白字符"}

    mol = Chem.MolFromSmiles(cleaned)

    if mol is None:
       return {"valid": False, "canonical_smiles": None, "error": f"非法 SMILES: {smiles}"}

    standard = Chem.MolToSmiles(mol)

    return {"valid": True, "canonical_smiles": standard, "error": None}

# 工具 2：计算分子基础物性与 Lipinski 五规则（成功/失败返回同构的 10 字段字典）
def calc_mol_props(smiles: str) -> dict:
    if not isinstance(smiles, str):
       return {
          "valid": False,
          "mw": None,
          "logp": None,
          "logp_method": None,
          "hbd": None,
          "hba": None,
          "lipinski_pass": None,
          "is_salt_or_mixture": None,
          "warning": None,
          "error": "SMILES 必须是字符串",
       }

    cleaned = smiles.strip()

    if cleaned == "":
       return {
          "valid": False,
          "mw": None,
          "logp": None,
          "logp_method": None,
          "hbd": None,
          "hba": None,
          "lipinski_pass": None,
          "is_salt_or_mixture": None,
          "warning": None,
          "error": "SMILES不能为空",
       }

    if len(cleaned.split()) > 1:
       return {
          "valid": False,
          "mw": None,
          "logp": None,
          "logp_method": None,
          "hbd": None,
          "hba": None,
          "lipinski_pass": None,
          "is_salt_or_mixture": None,
          "warning": None,
          "error": "SMILES 不能包含空格或空白字符",
       }

    mol = Chem.MolFromSmiles(cleaned)

    if mol is None:
       return {
          "valid": False,
          "mw": None,
          "logp": None,
          "logp_method": None,
          "hbd": None,
          "hba": None,
          "lipinski_pass": None,
          "is_salt_or_mixture": None,
          "warning": None,
          "error": f"非法 SMILES: {smiles}",
       }

    canonical = Chem.MolToSmiles(mol)
    is_salt_or_mixture = "." in canonical
    warning = (
       "包含盐/多片段，当前物性与 Crippen LogP 按全片段原样计算，可能偏离母体游离态"
       if is_salt_or_mixture
       else None
    )

    mw = round(Descriptors.MolWt(mol), 2)
    logp = round(Descriptors.MolLogP(mol), 2)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    lipinski_pass  = (mw <= 500) and (logp <= 5) and (hbd <= 5) and (hba <= 10)

    return {
       "valid": True,
       "mw": mw,
       "logp": logp,
       "logp_method": "Crippen MolLogP (RDKit)",
       "hbd": hbd,
       "hba": hba,
       "lipinski_pass": lipinski_pass,
       "is_salt_or_mixture": is_salt_or_mixture,
       "warning": warning,
       "error": None,
    }

# 工具 3：调用 PubChem REST API，把英文化合物名查成 SMILES（5 字段同构 + error_type/retryable 语义化）
def name_to_smiles(name: str) -> dict:
    if not isinstance(name, str):
       return {
          "valid": False,
          "smiles": None,
          "error_type": "invalid_type",
          "retryable": False,
          "error": "化合物名必须是字符串",
       }

    cleaned = name.strip()

    if cleaned == "":
       return {
          "valid": False,
          "smiles": None,
          "error_type": "empty_input",
          "retryable": False,
          "error": "化合物名不能为空",
       }

    encoded_name = quote(cleaned, safe="")
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded_name}/property/CanonicalSMILES/JSON"

    try:
       resp = _pubchem_request("GET", url, timeout=10)
    except requests.Timeout as e:
       return {
          "valid": False,
          "smiles": None,
          "error_type": "timeout",
          "retryable": True,
          "error": f"网络请求失败: {e}",
       }
    except requests.RequestException as e:
       return {
          "valid": False,
          "smiles": None,
          "error_type": "http_error",
          "retryable": True,
          "error": f"网络请求失败: {e}",
       }

    if resp.status_code == 404:
       return {
          "valid": False,
          "smiles": None,
          "error_type": "not_found",
          "retryable": False,
          "error": f"未找到化合物: {name}",
       }

    if resp.status_code != 200:
       is_retryable = resp.status_code == 429 or resp.status_code >= 500
       return {
          "valid": False,
          "smiles": None,
          "error_type": "http_error",
          "retryable": is_retryable,
          "error": f"PubChem 服务异常, 状态码: {resp.status_code}",
       }

    try:
       data = resp.json()
       props = data["PropertyTable"]["Properties"][0]
       smiles = props.get("ConnectivitySMILES") or props.get("SMILES") or props.get("CanonicalSMILES")
       if not smiles:
          raise KeyError("missing SMILES field")
    except (ValueError, KeyError, IndexError, TypeError) as e:
       return {
          "valid": False,
          "smiles": None,
          "error_type": "bad_response",
          "retryable": False,
          "error": f"PubChem 返回格式异常: {e}",
       }

    return {
       "valid": True,
       "smiles": smiles,
       "error_type": None,
       "retryable": False,
       "error": None,
    }
    
def calc_tanimoto_similarity(smiles1: str, smiles2: str) -> dict:
    c1 = check_smiles(smiles1)
    c2 = check_smiles(smiles2)

    if c1["valid"] == False:
       return {"valid": False, "similarity": None, "tautomer_standardized": None, "error": f"smiles1 错误: {c1['error']}"}
    if c2["valid"] == False:
       return {"valid": False, "similarity": None, "tautomer_standardized": None, "error": f"smiles2 错误: {c2['error']}"}

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mol1 = Chem.MolFromSmiles(c1["canonical_smiles"])
    mol2 = Chem.MolFromSmiles(c2["canonical_smiles"])
    fp1 = gen.GetFingerprint(mol1)
    fp2 = gen.GetFingerprint(mol2)
    similarity = round(DataStructs.TanimotoSimilarity(fp1, fp2), 4)

    return {"valid": True, "similarity": similarity, "tautomer_standardized": False, "error": None}
       
def calc_reaction_yield(
    reactant_mass_g: float,
    reactant_mw: float,
    product_mw: float,
    actual_mass_g: float,
    reactant_coeff: float = 1.0,
    product_coeff: float = 1.0,
) -> dict:
    if reactant_mass_g <= 0 or reactant_mw <= 0 or product_mw <= 0 or reactant_coeff <= 0 or product_coeff <= 0:
       return {"valid": False, "theoretical_yield_g": None, "percent_yield": None, "warning": None,
               "error": "反应物质量、分子量和产物分子量及计量系数必须大于 0"}
    if actual_mass_g < 0:
       return {"valid": False, "theoretical_yield_g": None, "percent_yield": None, "warning": None,
               "error": "实际产物质量不能为负数"}

    theo_mass = (reactant_mass_g / reactant_mw) * (product_coeff / reactant_coeff) * product_mw
    yield_pct = (actual_mass_g / theo_mass) * 100

    theoretical_yield_g = round(theo_mass, 4)
    percent_yield = round(yield_pct, 2)

    if math.isclose(yield_pct, 100.0, abs_tol=1e-9):
       return {"valid": True, "theoretical_yield_g": theoretical_yield_g, "percent_yield": percent_yield,
               "warning": "产率恰好 100%，请核查称量精度、残留溶剂或副产物", "error": None}

    if yield_pct > 100:
       return {"valid": True, "theoretical_yield_g": theoretical_yield_g, "percent_yield": percent_yield,
               "warning": "产率超过 100%，可能含杂质或未充分干燥", "error": None}

    return {"valid": True, "theoretical_yield_g": theoretical_yield_g, "percent_yield": percent_yield,
            "warning": None, "error": None}

def calc_qed(smiles: str) -> dict:
    check = check_smiles(smiles)
    if not check["valid"]:
       return {
          "valid": False,
          "canonical_smiles": None,
          "qed": None,
          "is_salt_or_mixture": None,
          "warning": None,
          "error": check["error"]
          }

    mol = Chem.MolFromSmiles(check["canonical_smiles"])
    qed_score = round(QED.qed(mol), 4)
    if "." in check["canonical_smiles"]:
       return {
          "valid": True,
          "canonical_smiles": check["canonical_smiles"],
          "qed": qed_score,
          "is_salt_or_mixture": True,
          "warning": "包含盐/多片段，当前按原输入计算，评估母体类药性建议先去盐中和",
          "error": None
          }
    else:
       return {
          "valid": True,
          "canonical_smiles": check["canonical_smiles"],
          "qed": qed_score,
          "is_salt_or_mixture": False,
          "warning": None,
          "error": None
          }

def check_pains(smiles: str) -> dict:
    check = check_smiles(smiles)
    if not check["valid"]:
       return {
          "valid": False,
          "canonical_smiles": None,
          "has_pains_alert": None,
          "matched_rules": None,
          "rule_source": None,
          "warning": None,
          "error": check["error"]
          }
    
    mol = Chem.MolFromSmiles(check["canonical_smiles"])
    matches = _PAINS_CATALOG.GetMatches(mol)
    matched_rules = []

    for m in matches:
       mr = f"{m.GetDescription()} [{m.GetProp('FilterSet')}]"
       matched_rules.append(mr)

    has_alert = len(matched_rules) > 0
    if has_alert is True:
       warning = "命中 PAINS 干扰结构警报，可能引起假阳性，建议正交实验复核，不直接等同于不安全或淘汰"
    else:
       warning = None

    return {
       "valid": True,
       "canonical_smiles": check["canonical_smiles"],
       "has_pains_alert": has_alert,
       "matched_rules": matched_rules,
       "rule_source": "RDKit PAINS (Baell & Holloway, J. Med. Chem. 2010)",
       "warning": warning,
       "error": None
       }


_GHS_SIGNAL_RANK = {"Warning": 1, "Danger": 2}
_GHS_HCODE_RE = re.compile(r"^(H\d{3}[A-Za-z]*(?:\s*\+\s*H\d{3}[A-Za-z]*)*)")
_GHS_PCODE_RE = re.compile(r"\bP\d{3}(?:\+P\d{3})*\b")
_GHS_HIGH_HAZARD_PREFIXES = (
    "H200", "H201", "H202", "H203", "H204", "H205",
    "H220", "H224", "H225",
    "H300", "H301", "H304", "H310", "H311", "H314", "H318",
    "H330", "H331", "H334", "H340", "H350", "H360", "H370", "H372",
)


def _ghs_result(
    *,
    valid: bool,
    query: str | None = None,
    query_type: str | None = None,
    cid: int | None = None,
    compound_title: str | None = None,
    has_ghs_data: bool | None = None,
    ghs_classified: bool | None = None,
    signal_word_strictest: str | None = None,
    pictograms: list[str] | None = None,
    hazard_statements: list[str] | None = None,
    strictest_hazards: list[dict] | None = None,
    precautionary_codes: list[str] | None = None,
    primary_source: dict | None = None,
    sources: list[dict] | None = None,
    not_classified_notes: list[str] | None = None,
    source_url: str | None = None,
    warning: str | None = None,
    error_type: str | None = None,
    retryable: bool = False,
    error: str | None = None,
) -> dict:
    return {
        "valid": valid,
        "query": query,
        "query_type": query_type,
        "cid": cid,
        "compound_title": compound_title,
        "has_ghs_data": has_ghs_data,
        "ghs_classified": ghs_classified,
        "signal_word_strictest": signal_word_strictest,
        "pictograms": pictograms,
        "hazard_statements": hazard_statements,
        "strictest_hazards": strictest_hazards,
        "precautionary_codes": precautionary_codes,
        "primary_source": primary_source,
        "sources": sources,
        "not_classified_notes": not_classified_notes,
        "source_url": source_url,
        "warning": warning,
        "error_type": error_type,
        "retryable": retryable,
        "error": error,
    }


def _find_ghs_sections(sections: list | None) -> list[dict]:
    found: list[dict] = []
    for sec in sections or []:
        if not isinstance(sec, dict):
            continue
        if sec.get("TOCHeading") == "GHS Classification":
            found.append(sec)
        found.extend(_find_ghs_sections(sec.get("Section")))
    return found


def _extract_hcode(statement: str) -> str | None:
    m = _GHS_HCODE_RE.match(statement.strip())
    if not m:
        return None
    return re.sub(r"\s+", "", m.group(1))


def _format_source_hcode(statement: str) -> str:
    code = _extract_hcode(statement)
    if not code:
        return statement.strip()
    pct = re.search(r"\(\s*[<>]?\s*\d+(?:\.\d+)?%\s*\)", statement)
    if pct:
        return f"{code} {pct.group(0)}"
    return code


def _is_not_classified_statement(text: str) -> bool:
    low = text.strip().lower()
    return low.startswith("not classified") or low.startswith("reported as not meeting ghs")


def _is_high_hazard_statement(text: str, markups: list[dict] | None = None) -> bool:
    if "[danger" in text.lower():
        return True
    for m in markups or []:
        if isinstance(m, dict) and str(m.get("Extra", "")).lower() == "ghsdanger":
            return True
    hcode = _extract_hcode(text)
    if hcode:
        base_codes = [part.strip() for part in hcode.split("+")]
        for code in base_codes:
            if any(code.startswith(prefix) for prefix in _GHS_HIGH_HAZARD_PREFIXES):
                return True
    return False


def _pick_primary_source(sources: list[dict]) -> dict | None:
    if not sources:
        return None

    def rank(src: dict) -> tuple[int, int, int]:
        sname = (src.get("source_name") or "").lower()
        if "european chemicals agency" in sname or "echa" in sname:
            tier = 0
        elif "1272/2008" in sname:
            tier = 1
        elif "hazardous substances data bank" in sname or "hsdb" in sname:
            tier = 2
        elif "safe work australia" in sname or "hcis" in sname:
            tier = 3
        else:
            tier = 4
        has_note = 0 if src.get("not_classified_notes") else 1
        info_richness = -(len(src.get("hazard_codes") or []) + len(src.get("not_classified_notes") or []))
        return (tier, has_note, info_richness)

    return min(sources, key=rank)


# 工具 8：调用 PubChem PUG REST + PUG View 检索 GHS 化学品危险分类（高危不隐藏 + 多源可溯源 + 放行诚实 null）
def get_ghs_safety(query: str, query_type: str = "name") -> dict:
    if not isinstance(query, str):
        return _ghs_result(
            valid=False,
            query=None,
            query_type=query_type if isinstance(query_type, str) else None,
            error_type="invalid_type",
            retryable=False,
            error="查询内容 query 必须是字符串",
        )

    if not isinstance(query_type, str) or query_type.strip().lower() not in {"name", "smiles"}:
        return _ghs_result(
            valid=False,
            query=query.strip() or None,
            query_type=query_type if isinstance(query_type, str) else None,
            error_type="invalid_query_type",
            retryable=False,
            error="query_type 仅支持 'name' 或 'smiles'",
        )

    qtype = query_type.strip().lower()
    cleaned = query.strip()
    if cleaned == "":
        return _ghs_result(
            valid=False,
            query="",
            query_type=qtype,
            error_type="empty_input",
            retryable=False,
            error="查询内容不能为空",
        )

    if qtype == "smiles":
        check = check_smiles(cleaned)
        if not check["valid"]:
            return _ghs_result(
                valid=False,
                query=cleaned,
                query_type=qtype,
                error_type="invalid_smiles",
                retryable=False,
                error=f"非法 SMILES: {check['error']}",
            )
        lookup_smiles = check["canonical_smiles"]
        cid_url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/cids/JSON"
        try:
            cid_resp = _pubchem_request("POST", cid_url, data={"smiles": lookup_smiles}, timeout=10)
        except requests.Timeout as e:
            return _ghs_result(
                valid=False,
                query=cleaned,
                query_type=qtype,
                error_type="timeout",
                retryable=True,
                error=f"PubChem 查询 CID 超时: {e}",
            )
        except requests.RequestException as e:
            return _ghs_result(
                valid=False,
                query=cleaned,
                query_type=qtype,
                error_type="http_error",
                retryable=True,
                error=f"PubChem 查询 CID 网络请求失败: {e}",
            )
    else:
        encoded = quote(cleaned, safe="")
        cid_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded}/cids/JSON"
        try:
            cid_resp = _pubchem_request("GET", cid_url, timeout=10)
        except requests.Timeout as e:
            return _ghs_result(
                valid=False,
                query=cleaned,
                query_type=qtype,
                error_type="timeout",
                retryable=True,
                error=f"PubChem 查询 CID 超时: {e}",
            )
        except requests.RequestException as e:
            return _ghs_result(
                valid=False,
                query=cleaned,
                query_type=qtype,
                error_type="http_error",
                retryable=True,
                error=f"PubChem 查询 CID 网络请求失败: {e}",
            )

    if cid_resp.status_code == 404:
        return _ghs_result(
            valid=False,
            query=cleaned,
            query_type=qtype,
            error_type="not_found",
            retryable=False,
            error=f"PubChem 未找到化合物: {cleaned}",
        )

    if cid_resp.status_code != 200:
        is_retryable = cid_resp.status_code == 429 or cid_resp.status_code >= 500
        return _ghs_result(
            valid=False,
            query=cleaned,
            query_type=qtype,
            error_type="http_error",
            retryable=is_retryable,
            error=f"PubChem 查询 CID 服务异常, 状态码: {cid_resp.status_code}",
        )

    try:
        cid_data = cid_resp.json()
        raw_cids = cid_data["IdentifierList"]["CID"]
        valid_cids = [c for c in raw_cids if isinstance(c, int) and c > 0]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        return _ghs_result(
            valid=False,
            query=cleaned,
            query_type=qtype,
            error_type="bad_response",
            retryable=False,
            error=f"PubChem CID 返回格式异常: {e}",
        )

    if not valid_cids:
        return _ghs_result(
            valid=False,
            query=cleaned,
            query_type=qtype,
            error_type="not_found",
            retryable=False,
            error=f"PubChem 未找到化合物: {cleaned}",
        )

    cid = valid_cids[0]
    compound_url = f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}"
    ghs_section_url = f"{compound_url}#section=GHS-Classification"
    ghs_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON?heading=GHS+Classification"

    try:
        ghs_resp = _pubchem_request("GET", ghs_url, timeout=15)
    except requests.Timeout as e:
        return _ghs_result(
            valid=False,
            query=cleaned,
            query_type=qtype,
            cid=cid,
            source_url=compound_url,
            error_type="timeout",
            retryable=True,
            error=f"PubChem GHS 数据请求超时: {e}",
        )
    except requests.RequestException as e:
        return _ghs_result(
            valid=False,
            query=cleaned,
            query_type=qtype,
            cid=cid,
            source_url=compound_url,
            error_type="http_error",
            retryable=True,
            error=f"PubChem GHS 数据网络请求失败: {e}",
        )

    if ghs_resp.status_code == 404:
        return _ghs_result(
            valid=True,
            query=cleaned,
            query_type=qtype,
            cid=cid,
            has_ghs_data=False,
            ghs_classified=None,
            source_url=compound_url,
            warning="PubChem 暂无该化合物的 GHS 分类记录，未收录不代表无毒或安全，请查阅供应商官方 SDS",
            error_type=None,
            retryable=False,
            error=None,
        )

    if ghs_resp.status_code != 200:
        is_retryable = ghs_resp.status_code == 429 or ghs_resp.status_code >= 500
        return _ghs_result(
            valid=False,
            query=cleaned,
            query_type=qtype,
            cid=cid,
            source_url=compound_url,
            error_type="http_error",
            retryable=is_retryable,
            error=f"PubChem GHS 服务异常, 状态码: {ghs_resp.status_code}",
        )

    try:
        ghs_data = ghs_resp.json()
        record = ghs_data["Record"]
        if not isinstance(record, dict):
            raise TypeError("Record is not a dict")
    except (ValueError, KeyError, TypeError) as e:
        return _ghs_result(
            valid=False,
            query=cleaned,
            query_type=qtype,
            cid=cid,
            source_url=compound_url,
            error_type="bad_response",
            retryable=False,
            error=f"PubChem GHS 返回格式异常: {e}",
        )

    compound_title = record.get("RecordTitle")
    ghs_sections = _find_ghs_sections(record.get("Section"))
    if not ghs_sections:
        return _ghs_result(
            valid=True,
            query=cleaned,
            query_type=qtype,
            cid=cid,
            compound_title=compound_title,
            has_ghs_data=False,
            ghs_classified=None,
            source_url=compound_url,
            warning="PubChem 暂无该化合物的 GHS 分类记录，未收录不代表无毒或安全，请查阅供应商官方 SDS",
            error_type=None,
            retryable=False,
            error=None,
        )

    ref_map: dict[int, dict] = {}
    for ref in record.get("Reference") or []:
        if isinstance(ref, dict) and ref.get("ReferenceNumber") is not None:
            ref_map[ref["ReferenceNumber"]] = {
                "source_name": ref.get("SourceName") or "Unknown Source",
                "record_name": ref.get("Name") or "",
                "source_url": ref.get("URL") or "",
            }

    sources_by_ref: dict[int, dict] = {}
    raw_danger_entries: list[dict] = []
    precautionary_set: set[str] = set()
    all_not_classified_notes: list[str] = []
    hcode_best_stmt: dict[str, str] = {}
    ordered_hkeys: list[str] = []

    for sec in ghs_sections:
        for info in sec.get("Information") or []:
            if not isinstance(info, dict):
                continue
            ref_num = info.get("ReferenceNumber")
            ref_meta = ref_map.get(ref_num, {"source_name": "Unknown Source", "record_name": "", "source_url": ""})
            if ref_num not in sources_by_ref:
                sources_by_ref[ref_num] = {
                    "ref_number": ref_num,
                    "source_name": ref_meta["source_name"],
                    "record_name": ref_meta["record_name"],
                    "source_url": ref_meta["source_url"],
                    "signal": None,
                    "pictograms": [],
                    "hazard_codes": [],
                    "not_classified_notes": [],
                }
            src_entry = sources_by_ref[ref_num]
            info_name = info.get("Name") or ""
            swm_list = (info.get("Value") or {}).get("StringWithMarkup") or []

            if info_name == "Signal":
                for item in swm_list:
                    sig = (item.get("String") or "").strip()
                    if sig in _GHS_SIGNAL_RANK:
                        cur = src_entry["signal"]
                        if cur is None or _GHS_SIGNAL_RANK[sig] > _GHS_SIGNAL_RANK.get(cur, 0):
                            src_entry["signal"] = sig

            elif info_name == "Pictogram(s)":
                for item in swm_list:
                    for mk in item.get("Markup") or []:
                        if isinstance(mk, dict) and mk.get("Type") == "Icon":
                            label = (mk.get("Extra") or "").strip()
                            if label and label not in src_entry["pictograms"]:
                                src_entry["pictograms"].append(label)

            elif info_name == "GHS Hazard Statements":
                for item in swm_list:
                    stmt = (item.get("String") or "").strip()
                    if not stmt:
                        continue
                    if _is_not_classified_statement(stmt):
                        if stmt not in src_entry["not_classified_notes"]:
                            src_entry["not_classified_notes"].append(stmt)
                        if stmt not in all_not_classified_notes:
                            all_not_classified_notes.append(stmt)
                        continue
                    compact_code = _format_source_hcode(stmt)
                    if compact_code not in src_entry["hazard_codes"]:
                        src_entry["hazard_codes"].append(compact_code)
                    hkey = _extract_hcode(stmt) or stmt
                    if hkey not in hcode_best_stmt:
                        ordered_hkeys.append(hkey)
                        hcode_best_stmt[hkey] = stmt
                    else:
                        prev = hcode_best_stmt[hkey]
                        if "[danger" in stmt.lower() and "[danger" not in prev.lower():
                            hcode_best_stmt[hkey] = stmt
                    if _is_high_hazard_statement(stmt, item.get("Markup")):
                        raw_danger_entries.append({
                            "code": _extract_hcode(stmt) or "OTHER",
                            "statement": stmt,
                            "source_name": src_entry["source_name"],
                            "ref_number": ref_num,
                        })

            elif info_name == "Note":
                for item in swm_list:
                    note_txt = (item.get("String") or "").strip()
                    if note_txt:
                        if note_txt not in src_entry["not_classified_notes"]:
                            src_entry["not_classified_notes"].append(note_txt)
                        if note_txt not in all_not_classified_notes:
                            all_not_classified_notes.append(note_txt)

            elif info_name == "Precautionary Statement Codes":
                for item in swm_list:
                    ptxt = item.get("String") or ""
                    for pcode in _GHS_PCODE_RE.findall(ptxt):
                        precautionary_set.add(pcode)

    sources_list = [
        s for s in sources_by_ref.values()
        if s["signal"] or s["pictograms"] or s["hazard_codes"] or s["not_classified_notes"]
    ]

    if not sources_list:
        return _ghs_result(
            valid=True,
            query=cleaned,
            query_type=qtype,
            cid=cid,
            compound_title=compound_title,
            has_ghs_data=False,
            ghs_classified=None,
            source_url=compound_url,
            warning="PubChem 暂无该化合物的 GHS 分类记录，未收录不代表无毒或安全，请查阅供应商官方 SDS",
            error_type=None,
            retryable=False,
            error=None,
        )

    primary_src = _pick_primary_source(sources_list)

    all_pictograms: list[str] = []
    signal_strictest: str | None = None

    for src in sources_list:
        sig = src["signal"]
        if sig and (signal_strictest is None or _GHS_SIGNAL_RANK[sig] > _GHS_SIGNAL_RANK[signal_strictest]):
            signal_strictest = sig
        for pic in src["pictograms"]:
            if pic not in all_pictograms:
                all_pictograms.append(pic)

    merged_hazards = [hcode_best_stmt[k] for k in ordered_hkeys]
    ghs_classified = bool(signal_strictest or all_pictograms or merged_hazards)

    if not ghs_classified:
        return _ghs_result(
            valid=True,
            query=cleaned,
            query_type=qtype,
            cid=cid,
            compound_title=compound_title,
            has_ghs_data=True,
            ghs_classified=False,
            signal_word_strictest=None,
            pictograms=[],
            hazard_statements=[],
            strictest_hazards=[],
            precautionary_codes=sorted(precautionary_set),
            primary_source=primary_src,
            sources=sources_list,
            not_classified_notes=all_not_classified_notes,
            source_url=ghs_section_url,
            warning=None,
            error_type=None,
            retryable=False,
            error=None,
        )

    primary_hcodes = {
        _extract_hcode(c) or c
        for c in (primary_src.get("hazard_codes") or [])
    } if primary_src else set()

    strictest_map: dict[str, dict] = {}
    strictest_order: list[str] = []
    for item in raw_danger_entries:
        key = item["code"] if item["code"] != "OTHER" else item["statement"]
        if key not in strictest_map:
            strictest_order.append(key)
            strictest_map[key] = {
                "code": item["code"],
                "statement": item["statement"],
                "sources": [item["source_name"]],
                "in_primary_source": key in primary_hcodes,
            }
        else:
            if item["source_name"] not in strictest_map[key]["sources"]:
                strictest_map[key]["sources"].append(item["source_name"])
    strictest_hazards = [strictest_map[k] for k in strictest_order]

    warning_parts: list[str] = []
    primary_sig = primary_src.get("signal") if primary_src else None
    primary_rank = _GHS_SIGNAL_RANK.get(primary_sig, 0)
    strictest_rank = _GHS_SIGNAL_RANK.get(signal_strictest, 0)

    extra_danger_items = [h for h in strictest_hazards if not h["in_primary_source"]]
    if strictest_rank > primary_rank:
        stricter_sources = sorted({
            s["source_name"]
            for s in sources_list
            if _GHS_SIGNAL_RANK.get(s.get("signal"), 0) == strictest_rank
        })
        extra_codes = [h["code"] for h in extra_danger_items if h["code"] != "OTHER"]
        code_hint = f"（涉及 {', '.join(extra_codes)}）" if extra_codes else ""
        warning_parts.append(
            f"存在比主源（{primary_src['source_name']}, {primary_sig or '无信号词'}）更严格的 {signal_strictest} 级高危分类"
            f"（来源：{', '.join(stricter_sources)}）{code_hint}，请勿忽略高危预警并核对各来源 record_name 与产品形态"
        )
    elif extra_danger_items:
        extra_codes = [h["code"] for h in extra_danger_items if h["code"] != "OTHER"]
        extra_sources = sorted({src for h in extra_danger_items for src in h["sources"]})
        if extra_codes:
            warning_parts.append(
                f"除主源（{primary_src['source_name']}）外，另有机构（{', '.join(extra_sources)}）补充了高危项："
                f"{', '.join(extra_codes)}，建议一并核查"
            )

    max_not_classified_pct = 0.0
    for note in all_not_classified_notes:
        low_note = note.lower()
        if "does not meet ghs" in low_note:
            match_pct = re.search(r"for\s+(\d+(?:\.\d+)?)%\s", low_note)
            if match_pct:
                max_not_classified_pct = max(max_not_classified_pct, float(match_pct.group(1)))
    if max_not_classified_pct >= 50.0:
        warning_parts.append(
            f"注意：部分来源报告高比例（{max_not_classified_pct:.1f}%）未满足 GHS 危险标准，与其他来源存在分歧，请核对各来源 record_name 是否存在上游串库或混合物条目"
        )

    warning_msg = "；".join(warning_parts) if warning_parts else None

    return _ghs_result(
        valid=True,
        query=cleaned,
        query_type=qtype,
        cid=cid,
        compound_title=compound_title,
        has_ghs_data=True,
        ghs_classified=True,
        signal_word_strictest=signal_strictest,
        pictograms=all_pictograms,
        hazard_statements=merged_hazards,
        strictest_hazards=strictest_hazards,
        precautionary_codes=sorted(precautionary_set),
        primary_source=primary_src,
        sources=sources_list,
        not_classified_notes=all_not_classified_notes,
        source_url=ghs_section_url,
        warning=warning_msg,
        error_type=None,
        retryable=False,
        error=None,
    )
    

# 仅直接运行本文件时执行的本地自测代码（被 agent.py 导入时不会运行）
if __name__ == "__main__":
   print(check_smiles("OOC"))
   print(check_smiles("AGH"))
   print(check_smiles("  "))
   print(calc_mol_props("CC(=O)OC1=CC=CC=C1C(=O)O"))
   print(name_to_smiles("aspirin"))
   print(name_to_smiles("not_a_chemical_123"))
   print(name_to_smiles("   "))
   print(calc_reaction_yield(10.0, 138.12, 180.16, 11.0))
   print(calc_reaction_yield(10.0, 138.12, 180.16, 15.0))
   print(calc_reaction_yield(10.0, 0, 180.16, 11.0))
   print(calc_qed("CC(=O)Oc1ccccc1C(=O)O"))
   print(calc_qed("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"))
   print(calc_qed("CCO CCN"))
   print(check_pains("CC(=O)Oc1ccccc1C(=O)O"))
   print(check_pains("Oc1ccccc1O"))
   print(check_pains("   "))