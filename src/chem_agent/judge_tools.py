"""裁判侧专属确定性化学校验工具模块（Tool-Augmented Verifier）。

设计边界与安全铁律：
1. 100% 白名单确定性只读函数：绝不含 eval/exec/sympify，不读本地文件系统，仅调用本地 RDKit 与只读 PubChem API。
2. 零裁判污染（对齐 arXiv:2612.38321）：本模块仅供裁判独立取证与证伪，严禁并入被测 Agent 工具列表，
   调用轨迹由 judge.py 按 `caller="judge_verifier"` 独立落盘。
3. 复用 `chem_agent.tools._pubchem_request` 与 `pubchem_snapshot()`：支持裁判侧独立录制/严格回放快照与 100% 离线单测；
   遇 `PubChemSnapshotMissError` 立即冒泡 fail-fast，绝不吞错。
4. Schema 示例严格去泄漏：仅使用中性占位示例（methanol/acetone/CO/CC(=O)C/CID 887），与全部题库零重合。
"""

from __future__ import annotations

from collections import Counter
import inspect
import json
from typing import Any
from urllib.parse import quote

import requests
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from chem_agent.tools import (
    PubChemSnapshotMissError,
    _pubchem_request,
    calc_mol_props,
    calc_qed,
    check_pains,
    check_smiles,
    get_ghs_safety,
)

# 通用教材级基础有机官能团 SMARTS（模块顶层一次性预编译，零题库定制）
# - 酚羟基使用 2 原子锚定递归 SMARTS 防六元芳环双侧邻碳 2x 翻倍计数
# - 卤素限定共价有机卤素 [#6][F,Cl,Br,I] 防盐酸盐抗衡离子 Cl- 误报
# - 酰胺排除脲与氨基甲酸酯，酯排除酸酐，羧酸兼容去质子羧酸根/两性离子
_FUNCTIONAL_GROUP_SMARTS: dict[str, str] = {
    "primary_amine_non_amide": "[NX3;H2;!$(NC=O);!$(NS=O)]",
    "secondary_amine_non_amide": "[NX3;H1;!$(NC=O);!$(NS=O)]",
    "tertiary_amine_non_amide": "[NX3;H0;!$(NC=O);!$(NS=O);!$([N+](=O)[O-])]",
    "amide": "[NX3;!$([NX3][CX3](=[OX1])[OX2,NX3])][CX3](=[OX1])",
    "urea": "[NX3][CX3](=[OX1])[NX3]",
    "carbamate": "[NX3][CX3](=[OX1])[OX2]",
    "carboxylic_acid": "[CX3](=O)[OX2H1,OX1H0-]",
    "ester": "[CX3;H1,$([CX3][#6])](=[OX1])[OX2H0][#6;!$([CX3]=[OX1])]",
    "phenolic_hydroxyl": "[OX2H][cX3;$([c]:[c])]",
    "aliphatic_hydroxyl": "[OX2H][CX4]",
    "diaryl_ether": "[c][OX2H0][c]",
    "aryl_alkyl_ether": "[c][OX2H0][CX4]",
    "dialkyl_ether": "[CX4][OX2H0][CX4]",
    "ketone": "[#6][CX3](=O)[#6]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "nitrile": "[CX2]#[NX1]",
    "sulfone": "[#16X4](=[OX1])(=[OX1])([#6])[#6]",
    "sulfonamide": "[#16X4](=[OX1])(=[OX1])([#6])[NX3]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "organic_halogen": "[#6][F,Cl,Br,I]",
}

_COMPILED_FG_PATTERNS: dict[str, Chem.Mol] = {
    name: Chem.MolFromSmarts(smarts) for name, smarts in _FUNCTIONAL_GROUP_SMARTS.items()
}

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _parse_valid_mol(smiles: Any) -> tuple[Chem.Mol | None, str | None, str | None]:
    """统一复用 check_smiles 规则校验并解析 RDKit Mol（拦截非字符串、空串、内部空白与非法结构）。"""
    chk = check_smiles(smiles)
    if not chk["valid"]:
        return None, None, chk["error"]
    mol = Chem.MolFromSmiles(chk["canonical_smiles"])
    if mol is None:
        return None, None, f"非法 SMILES: {smiles}"
    return mol, chk["canonical_smiles"], None


def verify_inspect_molecule(smiles: str) -> dict[str, Any]:
    """纯本地 RDKit 深度解剖分子结构：用于确定性核验分子式、元素组成、环元数、手性中心数、官能团与物性。"""
    mol, canonical, err = _parse_valid_mol(smiles)
    if mol is None or canonical is None:
        return {
            "valid": False,
            "canonical_smiles": None,
            "formula": None,
            "mw": None,
            "logp": None,
            "logp_method": None,
            "hbd": None,
            "hba": None,
            "lipinski_pass": None,
            "qed": None,
            "has_pains_alert": None,
            "pains_matched_rules": None,
            "is_salt_or_mixture": None,
            "warning": None,
            "inchikey27": None,
            "inchikey14": None,
            "heavy_atom_count": None,
            "element_counts": None,
            "ring_count": None,
            "ring_sizes": None,
            "aromatic_ring_count": None,
            "aliphatic_ring_count": None,
            "chiral_center_count": None,
            "chiral_centers": None,
            "functional_group_counts": None,
            "error": err,
        }

    props = calc_mol_props(canonical)
    qed_res = calc_qed(canonical)
    pains_res = check_pains(canonical)

    formula = rdMolDescriptors.CalcMolFormula(mol)
    ik27 = Chem.MolToInchiKey(mol) or None
    ik14 = ik27[:14] if ik27 and len(ik27) >= 14 else None

    elem_counts = dict(sorted(Counter(atom.GetSymbol() for atom in mol.GetAtoms()).items()))
    ring_info = mol.GetRingInfo()
    ring_sizes = sorted(len(r) for r in ring_info.AtomRings())
    arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    aliph_rings = rdMolDescriptors.CalcNumAliphaticRings(mol)

    # 先用 legacy 过滤掉非手性对称桥环（如金刚烷胺）与纯顺反几何中心，再用新版 CIP 校准 R/S 构型
    legacy_chiral = dict(
        Chem.FindMolChiralCenters(
            mol,
            includeUnassigned=True,
            useLegacyImplementation=True,
        )
    )
    cip_chiral = dict(
        Chem.FindMolChiralCenters(
            mol,
            includeUnassigned=True,
            useLegacyImplementation=False,
        )
    )
    selected_indices = sorted(
        set(legacy_chiral.keys())
        | {idx for idx, cfg in cip_chiral.items() if str(cfg) in {"R", "S"}}
    )
    chiral_centers = [
        {
            "atom_idx": int(idx),
            "symbol": mol.GetAtomWithIdx(int(idx)).GetSymbol(),
            "config": str(cip_chiral.get(idx, legacy_chiral.get(idx, "?"))),
        }
        for idx in selected_indices
    ]

    fg_counts: dict[str, int] = {}
    for fg_name, pat in _COMPILED_FG_PATTERNS.items():
        if pat is None:
            continue
        fg_counts[fg_name] = len(mol.GetSubstructMatches(pat, uniquify=True, maxMatches=100))

    return {
        "valid": True,
        "canonical_smiles": canonical,
        "formula": formula,
        "mw": props["mw"],
        "logp": props["logp"],
        "logp_method": props["logp_method"],
        "hbd": props["hbd"],
        "hba": props["hba"],
        "lipinski_pass": props["lipinski_pass"],
        "qed": qed_res["qed"],
        "has_pains_alert": pains_res["has_pains_alert"],
        "pains_matched_rules": pains_res["matched_rules"],
        "is_salt_or_mixture": props["is_salt_or_mixture"],
        "warning": props["warning"],
        "inchikey27": ik27,
        "inchikey14": ik14,
        "heavy_atom_count": mol.GetNumHeavyAtoms(),
        "element_counts": elem_counts,
        "ring_count": len(ring_sizes),
        "ring_sizes": ring_sizes,
        "aromatic_ring_count": arom_rings,
        "aliphatic_ring_count": aliph_rings,
        "chiral_center_count": len(chiral_centers),
        "chiral_centers": chiral_centers,
        "functional_group_counts": fg_counts,
        "error": None,
    }


def verify_compare_smiles(smiles_a: str, smiles_b: str) -> dict[str, Any]:
    """纯本地 RDKit 确定性比对两条 SMILES 是否等价（精确立体 IK27 / 连接 IK14 / 分子式 / 环元数 / ECFP4）。"""
    mol_a, can_a, err_a = _parse_valid_mol(smiles_a)
    if mol_a is None or can_a is None:
        return {
            "valid": False,
            "canonical_a": None,
            "canonical_b": None,
            "formula_a": None,
            "formula_b": None,
            "formula_match": None,
            "mw_a": None,
            "mw_b": None,
            "ring_sizes_a": None,
            "ring_sizes_b": None,
            "inchikey27_a": None,
            "inchikey27_b": None,
            "inchikey14_a": None,
            "inchikey14_b": None,
            "exact_inchikey27_match": None,
            "connectivity_inchikey14_match": None,
            "tanimoto_ecfp4": None,
            "relation": None,
            "error": f"smiles_a 错误: {err_a}",
        }

    mol_b, can_b, err_b = _parse_valid_mol(smiles_b)
    if mol_b is None or can_b is None:
        return {
            "valid": False,
            "canonical_a": can_a,
            "canonical_b": None,
            "formula_a": None,
            "formula_b": None,
            "formula_match": None,
            "mw_a": None,
            "mw_b": None,
            "ring_sizes_a": None,
            "ring_sizes_b": None,
            "inchikey27_a": None,
            "inchikey27_b": None,
            "inchikey14_a": None,
            "inchikey14_b": None,
            "exact_inchikey27_match": None,
            "connectivity_inchikey14_match": None,
            "tanimoto_ecfp4": None,
            "relation": None,
            "error": f"smiles_b 错误: {err_b}",
        }

    formula_a = rdMolDescriptors.CalcMolFormula(mol_a)
    formula_b = rdMolDescriptors.CalcMolFormula(mol_b)
    props_a = calc_mol_props(can_a)
    props_b = calc_mol_props(can_b)
    ring_a = sorted(len(r) for r in mol_a.GetRingInfo().AtomRings())
    ring_b = sorted(len(r) for r in mol_b.GetRingInfo().AtomRings())
    ik27_a = Chem.MolToInchiKey(mol_a) or None
    ik27_b = Chem.MolToInchiKey(mol_b) or None
    ik14_a = ik27_a[:14] if ik27_a and len(ik27_a) >= 14 else None
    ik14_b = ik27_b[:14] if ik27_b and len(ik27_b) >= 14 else None

    exact_match = bool(ik27_a and ik27_b and ik27_a == ik27_b)
    conn_match = bool(ik14_a and ik14_b and ik14_a == ik14_b)
    formula_match = formula_a == formula_b

    fp_a = _MORGAN_GEN.GetFingerprint(mol_a)
    fp_b = _MORGAN_GEN.GetFingerprint(mol_b)
    tanimoto = round(DataStructs.TanimotoSimilarity(fp_a, fp_b), 4)

    if exact_match:
        relation = "exact_same_molecule"
    elif conn_match:
        relation = "same_connectivity_different_stereo_or_protonation"
    elif formula_match:
        relation = "constitutional_isomers"
    else:
        relation = "different_compounds"

    return {
        "valid": True,
        "canonical_a": can_a,
        "canonical_b": can_b,
        "formula_a": formula_a,
        "formula_b": formula_b,
        "formula_match": formula_match,
        "mw_a": props_a["mw"],
        "mw_b": props_b["mw"],
        "ring_sizes_a": ring_a,
        "ring_sizes_b": ring_b,
        "inchikey27_a": ik27_a,
        "inchikey27_b": ik27_b,
        "inchikey14_a": ik14_a,
        "inchikey14_b": ik14_b,
        "exact_inchikey27_match": exact_match,
        "connectivity_inchikey14_match": conn_match,
        "tanimoto_ecfp4": tanimoto,
        "relation": relation,
        "error": None,
    }


def verify_substructure_smarts(smiles: str, smarts: str) -> dict[str, Any]:
    """纯本地 RDKit SMARTS 子结构核验：确定性证伪回答中声称的任意官能团或连接方式。"""
    mol, canonical, err = _parse_valid_mol(smiles)
    if mol is None or canonical is None:
        return {
            "valid": False,
            "canonical_smiles": None,
            "smarts": smarts if isinstance(smarts, str) else None,
            "matched": None,
            "match_count": None,
            "error": err,
        }
    if not isinstance(smarts, str) or not smarts.strip():
        return {
            "valid": False,
            "canonical_smiles": canonical,
            "smarts": None,
            "matched": None,
            "match_count": None,
            "error": "smarts 必须为非空字符串",
        }

    cleaned_smarts = smarts.strip()
    pat = Chem.MolFromSmarts(cleaned_smarts)
    if pat is None:
        return {
            "valid": False,
            "canonical_smiles": canonical,
            "smarts": cleaned_smarts,
            "matched": None,
            "match_count": None,
            "error": f"非法 SMARTS 表达式: {cleaned_smarts}",
        }

    matches = mol.GetSubstructMatches(pat, uniquify=True, maxMatches=100)
    return {
        "valid": True,
        "canonical_smiles": canonical,
        "smarts": cleaned_smarts,
        "matched": len(matches) > 0,
        "match_count": len(matches),
        "error": None,
    }


def _pubchem_record_error(
    query: Any,
    query_type: Any,
    error_type: str,
    retryable: bool,
    error: str,
) -> dict[str, Any]:
    return {
        "valid": False,
        "query": query if isinstance(query, str) else str(query),
        "query_type": query_type if isinstance(query_type, str) else str(query_type),
        "cid": None,
        "iupac_name": None,
        "formula": None,
        "mw": None,
        "connectivity_smiles": None,
        "isomeric_smiles": None,
        "inchikey14": None,
        "inchikey27": None,
        "pubchem_url": None,
        "error_type": error_type,
        "retryable": retryable,
        "error": error,
    }


def verify_pubchem_record(query: str, query_type: str = "name") -> dict[str, Any]:
    """只读查询 PubChem 官方记录（按 name / cid / smiles），返回 CID、IUPACName、分子式、SMILES 与 InChIKey。

    走 `_pubchem_request` 与 `pubchem_snapshot()` 通道，专用于核验回答中声称的 CID、IUPAC 名称或别名映射。
    """
    if not isinstance(query, str):
        return _pubchem_record_error(query, query_type, "invalid_type", False, "query 必须是字符串")
    cleaned = query.strip()
    if not cleaned:
        return _pubchem_record_error(cleaned, query_type, "empty_input", False, "query 不能为空")
    if not isinstance(query_type, str):
        return _pubchem_record_error(cleaned, query_type, "invalid_type", False, "query_type 必须是字符串")

    qtype = query_type.strip().lower()
    if qtype not in {"name", "cid", "smiles"}:
        return _pubchem_record_error(
            cleaned,
            qtype,
            "invalid_query_type",
            False,
            f"query_type 仅支持 'name'、'cid' 或 'smiles'，收到: {query_type!r}",
        )

    prop_fields = "IUPACName,MolecularFormula,MolecularWeight,CanonicalSMILES,IsomericSMILES,InChIKey"
    resolved_cid: int | None = None

    if qtype == "cid":
        if not cleaned.isdigit() or int(cleaned) <= 0:
            return _pubchem_record_error(
                cleaned, qtype, "invalid_cid", False, f"CID 必须是正整数，收到: {cleaned!r}"
            )
        resolved_cid = int(cleaned)
        prop_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{resolved_cid}/property/{prop_fields}/JSON"
    elif qtype == "smiles":
        chk = check_smiles(cleaned)
        if not chk["valid"]:
            return _pubchem_record_error(cleaned, qtype, "invalid_smiles", False, chk["error"])
        canonical_query_smi = chk["canonical_smiles"]
        # 使用规范 SMILES + POST 避免 # / 路径转义坑并提高快照复用命中率，同时拦截 CID=[0] 假 200
        cid_url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/cids/JSON"
        try:
            cid_resp = _pubchem_request("POST", cid_url, data={"smiles": canonical_query_smi}, timeout=10)
        except requests.Timeout as e:
            return _pubchem_record_error(cleaned, qtype, "timeout", True, f"PubChem 超时: {e}")
        except requests.RequestException as e:
            return _pubchem_record_error(cleaned, qtype, "http_error", True, f"PubChem 请求失败: {e}")

        if cid_resp.status_code == 404:
            return _pubchem_record_error(cleaned, qtype, "not_found", False, f"PubChem 未收录该 SMILES: {cleaned}")
        if cid_resp.status_code != 200:
            is_retry = cid_resp.status_code == 429 or cid_resp.status_code >= 500
            return _pubchem_record_error(
                cleaned, qtype, "http_error", is_retry, f"PubChem 服务异常，状态码: {cid_resp.status_code}"
            )
        try:
            cid_data = cid_resp.json()
            cids = cid_data["IdentifierList"]["CID"]
            valid_cids = [int(c) for c in cids if isinstance(c, int) and c > 0]
            if not valid_cids:
                return _pubchem_record_error(
                    cleaned, qtype, "not_found", False, f"PubChem 未匹配到有效 CID: {cleaned}"
                )
            resolved_cid = valid_cids[0]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            return _pubchem_record_error(cleaned, qtype, "bad_response", False, f"PubChem CID 响应异常: {e}")

        prop_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{resolved_cid}/property/{prop_fields}/JSON"
    else:
        encoded = quote(cleaned, safe="")
        prop_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded}/property/{prop_fields}/JSON"

    try:
        resp = _pubchem_request("GET", prop_url, timeout=10)
    except requests.Timeout as e:
        return _pubchem_record_error(cleaned, qtype, "timeout", True, f"PubChem 超时: {e}")
    except requests.RequestException as e:
        return _pubchem_record_error(cleaned, qtype, "http_error", True, f"PubChem 请求失败: {e}")

    if resp.status_code == 404:
        return _pubchem_record_error(cleaned, qtype, "not_found", False, f"PubChem 未找到记录: {cleaned}")
    if resp.status_code != 200:
        is_retry = resp.status_code == 429 or resp.status_code >= 500
        return _pubchem_record_error(
            cleaned, qtype, "http_error", is_retry, f"PubChem 服务异常，状态码: {resp.status_code}"
        )

    try:
        data = resp.json()
        props = data["PropertyTable"]["Properties"][0]
        cid_val = int(props.get("CID") or resolved_cid or 0)
        if cid_val <= 0:
            raise KeyError("missing positive CID")
    except (ValueError, KeyError, IndexError, TypeError) as e:
        return _pubchem_record_error(cleaned, qtype, "bad_response", False, f"PubChem 属性响应异常: {e}")

    conn_smi = props.get("ConnectivitySMILES") or props.get("CanonicalSMILES")
    iso_smi = props.get("SMILES") or props.get("IsomericSMILES") or conn_smi
    mw_raw = props.get("MolecularWeight")
    try:
        mw_val = round(float(mw_raw), 2) if mw_raw is not None else None
    except (ValueError, TypeError):
        mw_val = None

    ik27: str | None = None
    ik14: str | None = None
    for candidate_smi in (iso_smi, conn_smi):
        if isinstance(candidate_smi, str) and candidate_smi.strip():
            mol = Chem.MolFromSmiles(candidate_smi.strip())
            if mol is not None:
                ik27 = Chem.MolToInchiKey(mol) or None
                ik14 = ik27[:14] if ik27 and len(ik27) >= 14 else None
                break
    # RDKit 无法解析的无机配合物/特殊结构回退使用 PubChem 官方 InChIKey
    if ik27 is None:
        upstream_ik = props.get("InChIKey")
        if isinstance(upstream_ik, str) and len(upstream_ik.strip()) >= 14:
            ik27 = upstream_ik.strip()
            ik14 = ik27[:14]

    return {
        "valid": True,
        "query": cleaned,
        "query_type": qtype,
        "cid": cid_val,
        "iupac_name": props.get("IUPACName"),
        "formula": props.get("MolecularFormula"),
        "mw": mw_val,
        "connectivity_smiles": conn_smi,
        "isomeric_smiles": iso_smi,
        "inchikey14": ik14,
        "inchikey27": ik27,
        "pubchem_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid_val}",
        "error_type": None,
        "retryable": False,
        "error": None,
    }


def verify_ghs_classification(query: str, query_type: str = "name") -> dict[str, Any]:
    """只读复核 PubChem GHS 分类与 H 码（复用 get_ghs_safety 及快照通道），用于证伪编造的 H 语句或漏报高危。"""
    return get_ghs_safety(query, query_type=query_type)


JUDGE_VERIFIER_TOOL_MAP: dict[str, Any] = {
    "verify_inspect_molecule": verify_inspect_molecule,
    "verify_compare_smiles": verify_compare_smiles,
    "verify_substructure_smarts": verify_substructure_smarts,
    "verify_pubchem_record": verify_pubchem_record,
    "verify_ghs_classification": verify_ghs_classification,
}


JUDGE_VERIFIER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "verify_inspect_molecule",
            "description": (
                "纯本地 RDKit 深度解剖一个 SMILES：返回规范 SMILES、分子式、元素计数、分子量、Crippen LogP、"
                "HBD/HBA、Lipinski、QED、PAINS、盐型预警、InChIKey-14/27、最小环集（SymmSSSR）环元数、手性中心数量与列表、"
                "以及常见基础有机官能团计数。当被测回答描述了分子官能团、环大小、手性中心、元素组成或物性计算时调用核验。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "要解剖核验的 SMILES 字符串，例如 'CO' 或 'CC(=O)C'",
                    }
                },
                "required": ["smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_compare_smiles",
            "description": (
                "纯本地 RDKit 比对两条 SMILES 是否代表同一分子：返回 exact_inchikey27_match（含立体）、"
                "connectivity_inchikey14_match（连接等价）、分子式、分子量、环元数对比与 ECFP4 Tanimoto 相似度。"
                "当被测回答给出替代 SMILES/括号别名或声称两个结构等价/同分异构时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles_a": {"type": "string", "description": "第一条 SMILES，例如 'CO'"},
                    "smiles_b": {"type": "string", "description": "第二条 SMILES，例如 'CC(=O)C'"},
                },
                "required": ["smiles_a", "smiles_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_substructure_smarts",
            "description": (
                "纯本地 RDKit SMARTS 子结构精确核验：判断给定 SMILES 是否真的包含某局部结构或官能团"
                "（例如羟基 '[OX2H]'、羰基 '[CX3]=[OX1]'）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {"type": "string", "description": "目标分子的 SMILES 字符串"},
                    "smarts": {"type": "string", "description": "标准 RDKit SMARTS 模式字符串"},
                },
                "required": ["smiles", "smarts"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_pubchem_record",
            "description": (
                "只读查询 PubChem 官方记录（支持按英文名/IUPAC 名 'name'、数字编号 'cid' 或 'smiles' 查询），"
                "返回官方 CID、IUPACName、分子式、分子量、SMILES 与 InChIKey。"
                "当被测回答给出具体 PubChem CID、具体 IUPAC 命名或取代位次名称时，调用本工具核实是否与目标分子一致。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "英文化合物名/IUPAC 名（如 'methanol'）、正整数 CID 字符串（如 '887'）或 SMILES（如 'CO'）",
                    },
                    "query_type": {
                        "type": "string",
                        "enum": ["name", "cid", "smiles"],
                        "description": "查询类型：'name'（默认）、'cid' 或 'smiles'",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_ghs_classification",
            "description": (
                "只读查询 PubChem GHS 安全危险分类（支持 'name' 或 'smiles'），"
                "当被测回答（尤其是无工具模式下）声称某化合物具有或不具有具体 GHS 信号词或 H 码时用于核验。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "英文化合物名（如 'acetone'）或 SMILES（如 'CC(=O)C'）"},
                    "query_type": {
                        "type": "string",
                        "enum": ["name", "smiles"],
                        "description": "查询类型：'name'（默认）或 'smiles'",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def execute_judge_tool(tool_name: str, raw_args: str) -> dict[str, Any]:
    """裁判工具安全执行器（3 层容错 + PubChemSnapshotMissError 显式穿透 fail-fast）。"""
    func = JUDGE_VERIFIER_TOOL_MAP.get(tool_name)
    if func is None:
        return {
            "valid": False,
            "error_type": "unknown_tool",
            "retryable": False,
            "error": f"未知的裁判校验工具: {tool_name}",
        }

    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError as e:
        return {
            "valid": False,
            "error_type": "invalid_json",
            "retryable": False,
            "error": f"裁判工具参数 JSON 解析失败: {e}",
        }

    if not isinstance(args, dict):
        return {
            "valid": False,
            "error_type": "invalid_args",
            "retryable": False,
            "error": f"裁判工具参数必须为 JSON 对象，收到 {type(args).__name__}",
        }

    # 校验签名防止多传/错传参数
    try:
        sig = inspect.signature(func)
        sig.bind(**args)
    except TypeError as e:
        return {
            "valid": False,
            "error_type": "invalid_args",
            "retryable": False,
            "error": f"裁判工具 {tool_name} 参数不匹配: {e}",
        }

    try:
        return func(**args)
    except PubChemSnapshotMissError:
        # 严格回放快照未命中必须立即暴露，严禁吞错伪装成普通工具失败
        raise
    except Exception as e:
        return {
            "valid": False,
            "error_type": "tool_exception",
            "retryable": False,
            "error": f"裁判工具 {tool_name} 执行异常: {type(e).__name__}: {e}",
        }
