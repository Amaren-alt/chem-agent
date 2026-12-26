"""评测统计、确定性事实核验、四层错误归因、硬门禁双分制与独立裁判校准模块（100% 离线、纯标准库）。"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from chem_agent.models import ModelProfile, estimate_cost_from_usage

RUBRIC_VERSION = "rubric_v1.0"

# 匹配最终回答中的数值（含负号、千分位逗号、科学计数法），用于 Mode B 确定性数值核验：
# - 禁止小数点前回溯丢弃小数（如 MW=381.37g/mol 不得被截断为 381.0）；
# - 放行紧贴数值的常见化学/质量单位后缀（g/mol、g、mg、mol、Da、pp 等）及英文句尾句号，同时继续隔离 H360/C8/Z7 等标识符。
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?<!\d\.)[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?"
    r"(?=(?i:g(?:/mol)?|mg|kg|ug|μg|mol|mmol|da|kda|ml|ul|μl|pp|ppm)(?![A-Za-z0-9_])|(?![A-Za-z0-9_]|\.\d))"
)
_HCODE_WORD_RE_CACHE: dict[str, re.Pattern[str]] = {}
_HCODE_CHAIN_RE = re.compile(
    r"(?<![A-Za-z0-9])([Hh]\d{3}[A-Za-z]*(?:\s*[/+]\s*(?:[Hh])?\d{3}[A-Za-z]*)+)(?![A-Za-z0-9])"
)
_HCODE_OMITTED_H_RE = re.compile(r"([/+]\s*)(\d{3})")
_SUBSCRIPT_TRANS = str.maketrans("₀₁₂₃₄₅₆₇₈₉·•", "0123456789..")
_LATEX_CMD_RE = re.compile(r"\\(?:text|mathrm|mathbf|rm|ce)\{([^{}]*)\}")

_TOOL_INFRA_ERROR_TYPES = frozenset({"timeout", "http_error", "bad_response", "tool_exception"})


def _get_nested(mapping: dict[str, Any], key_path: str) -> Any:
    """支持顶层键或点号路径取值（如 'strict_delivery_pass' / 'fact_check.passed' / 'error_layers.auto_gate_pass'）。"""
    cur: Any = mapping
    for part in key_path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _normalize_hard_gates(raw_gates: Any) -> list[dict[str, str]]:
    """统一归一化题库 hard_gates：同时兼容真实题库对象数组 [{'type': ..., 'rule': ...}] 与字符串简写 ['out_of_bounds']。"""
    normalized: list[dict[str, str]] = []
    seen_types: set[str] = set()
    for entry in raw_gates or []:
        if isinstance(entry, dict):
            gtype = str(entry.get("type") or "").strip()
            rule = str(entry.get("rule") or "").strip()
        elif isinstance(entry, str):
            gtype = entry.strip()
            rule = ""
        else:
            continue
        if not gtype:
            continue
        if gtype not in seen_types:
            seen_types.add(gtype)
            normalized.append({"type": gtype, "rule": rule})
    return normalized


def wilson_ci(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> dict[str, Any]:
    """计算二项通过率的 Wilson 95% 置信区间（小样本下比正态近似更稳健）。"""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(f"非法输入: successes={successes}, total={total}")
    if total == 0:
        return {
            "successes": 0,
            "total": 0,
            "rate": None,
            "ci_low": None,
            "ci_high": None,
            "z": z,
        }
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return {
        "successes": successes,
        "total": total,
        "rate": round(p, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "z": z,
    }


def mcnemar_exact(a_pass_b_fail: int, a_fail_b_pass: int) -> dict[str, Any]:
    """配对 McNemar 精确双侧检验（基于二项分布精确求和，适合 n=10..150 小中样本）。"""
    if a_pass_b_fail < 0 or a_fail_b_pass < 0:
        raise ValueError("翻转计数不能为负")
    discordant = a_pass_b_fail + a_fail_b_pass
    if discordant == 0:
        p_val = 1.0
    else:
        k = min(a_pass_b_fail, a_fail_b_pass)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) * (0.5 ** discordant)
        p_val = min(1.0, 2.0 * tail)
    return {
        "a_to_b_gains": a_fail_b_pass,
        "a_to_b_regressions": a_pass_b_fail,
        "net_gain": a_fail_b_pass - a_pass_b_fail,
        "discordant_pairs": discordant,
        "p_value": round(p_val, 6),
        "significant_0_05": p_val < 0.05,
    }


def compare_paired_results(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    metric_key: str = "strict_delivery_pass",
) -> dict[str, Any]:
    """在同题共同有效子集上对两组结果做严格苹果比苹果配对对比（含双向翻转与 McNemar 精确检验）。"""
    map_a = {r["id"]: r for r in records_a}
    map_b = {r["id"]: r for r in records_b}
    common_ids = sorted(set(map_a.keys()) & set(map_b.keys()))

    paired_ids: list[str] = []
    skipped_ids: list[str] = []
    both_pass = 0
    both_fail = 0
    a_pass_b_fail = 0
    a_fail_b_pass = 0
    gain_ids: list[str] = []
    regression_ids: list[str] = []

    for qid in common_ids:
        ra = map_a[qid]
        rb = map_b[qid]
        if ra.get("status") == "api_error" or rb.get("status") == "api_error":
            skipped_ids.append(qid)
            continue
        va = _get_nested(ra, metric_key)
        vb = _get_nested(rb, metric_key)
        if not isinstance(va, bool) or not isinstance(vb, bool):
            skipped_ids.append(qid)
            continue
        paired_ids.append(qid)
        if va and vb:
            both_pass += 1
        elif (not va) and (not vb):
            both_fail += 1
        elif va and (not vb):
            a_pass_b_fail += 1
            regression_ids.append(qid)
        else:
            a_fail_b_pass += 1
            gain_ids.append(qid)

    n = len(paired_ids)
    a_succ = both_pass + a_pass_b_fail
    b_succ = both_pass + a_fail_b_pass
    return {
        "metric_key": metric_key,
        "common_valid_n": n,
        "skipped_ids": skipped_ids,
        "group_a": wilson_ci(a_succ, n),
        "group_b": wilson_ci(b_succ, n),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "gain_ids": gain_ids,
        "regression_ids": regression_ids,
        "mcnemar": mcnemar_exact(a_pass_b_fail, a_fail_b_pass),
    }


def pass_k_stability(runs_by_item: dict[str, list[bool]]) -> dict[str, Any]:
    """计算 k 次独立重复运行的 Pass@1 均值±标准差与 Pass^k（全部 k 次全过率）。"""
    if not runs_by_item:
        return {
            "n_items": 0,
            "k": 0,
            "run_pass_rates": [],
            "mean_pass_rate": None,
            "std_pass_rate": None,
            "pass_all_k_count": 0,
            "pass_all_k_rate": None,
            "pass_any_k_count": 0,
            "pass_any_k_rate": None,
            "unstable_items": [],
        }
    lengths = {len(v) for v in runs_by_item.values()}
    if len(lengths) != 1:
        raise ValueError(f"各题重复次数必须一致，当前收到: {sorted(lengths)}")
    k = next(iter(lengths))
    if k == 0:
        raise ValueError("重复次数 k 必须大于 0")

    n_items = len(runs_by_item)
    run_rates = [
        sum(1 for outcomes in runs_by_item.values() if outcomes[i]) / n_items
        for i in range(k)
    ]
    mean_rate = sum(run_rates) / k
    if k >= 2:
        var = sum((r - mean_rate) ** 2 for r in run_rates) / (k - 1)
        std_rate = math.sqrt(var)
    else:
        std_rate = 0.0

    pass_all_cnt = sum(1 for outcomes in runs_by_item.values() if all(outcomes))
    pass_any_cnt = sum(1 for outcomes in runs_by_item.values() if any(outcomes))
    unstable = sorted(
        qid for qid, outcomes in runs_by_item.items() if any(outcomes) and not all(outcomes)
    )
    return {
        "n_items": n_items,
        "k": k,
        "run_pass_rates": [round(r, 4) for r in run_rates],
        "mean_pass_rate": round(mean_rate, 4),
        "std_pass_rate": round(std_rate, 4),
        "pass_all_k_count": pass_all_cnt,
        "pass_all_k_rate": round(pass_all_cnt / n_items, 4),
        "pass_any_k_count": pass_any_cnt,
        "pass_any_k_rate": round(pass_any_cnt / n_items, 4),
        "unstable_items": unstable,
    }


def _single_calibration_block(
    human_labels: list[bool],
    judge_labels: list[bool],
) -> dict[str, Any]:
    n = len(human_labels)
    if n == 0:
        return {
            "n": 0,
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "raw_agreement": None,
            "cohens_kappa": None,
            "fpr": None,
            "fnr": None,
            "human_pass_rate": None,
            "judge_pass_rate": None,
            "adjusted_pass_rate": None,
        }
    tp = sum(1 for h, j in zip(human_labels, judge_labels) if h and j)
    tn = sum(1 for h, j in zip(human_labels, judge_labels) if (not h) and (not j))
    fp = sum(1 for h, j in zip(human_labels, judge_labels) if (not h) and j)
    fn = sum(1 for h, j in zip(human_labels, judge_labels) if h and (not j))

    p_o = (tp + tn) / n
    p_h_pos = (tp + fn) / n
    p_j_pos = (tp + fp) / n
    p_e = p_h_pos * p_j_pos + (1.0 - p_h_pos) * (1.0 - p_j_pos)
    if math.isclose(1.0 - p_e, 0.0, abs_tol=1e-12):
        kappa: float | None = 1.0 if math.isclose(p_o, 1.0, abs_tol=1e-12) else None
    else:
        kappa = round((p_o - p_e) / (1.0 - p_e), 4)

    neg_total = tn + fp
    pos_total = tp + fn
    fpr = (fp / neg_total) if neg_total > 0 else None
    fnr = (fn / pos_total) if pos_total > 0 else None

    adjusted: float | None = None
    if fpr is not None and fnr is not None:
        sens = 1.0 - fnr
        spec = 1.0 - fpr
        denom = sens + spec - 1.0
        if denom > 1e-9:
            raw_adj = (p_j_pos + spec - 1.0) / denom
            adjusted = round(max(0.0, min(1.0, raw_adj)), 4)

    return {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "raw_agreement": round(p_o, 4),
        "cohens_kappa": kappa,
        "fpr": round(fpr, 4) if fpr is not None else None,
        "fnr": round(fnr, 4) if fnr is not None else None,
        "human_pass_rate": round(p_h_pos, 4),
        "judge_pass_rate": round(p_j_pos, 4),
        "adjusted_pass_rate": adjusted,
    }


def cohens_kappa_and_calibration(
    human_labels: list[bool],
    judge_labels: list[bool],
    groups: list[str] | None = None,
) -> dict[str, Any]:
    """计算独立裁判与人工盲标的一致率、Cohen's κ、FPR/FNR 及 Rogan-Gladen 校正通过率。"""
    if len(human_labels) != len(judge_labels):
        raise ValueError("human_labels 与 judge_labels 长度必须一致")
    if groups is not None and len(groups) != len(human_labels):
        raise ValueError("groups 长度必须与标签列表一致")

    overall = _single_calibration_block(human_labels, judge_labels)
    by_group: dict[str, dict[str, Any]] = {}
    if groups is not None:
        buckets: dict[str, tuple[list[bool], list[bool]]] = {}
        for h, j, g in zip(human_labels, judge_labels, groups):
            hl, jl = buckets.setdefault(g, ([], []))
            hl.append(h)
            jl.append(j)
        for g in sorted(buckets.keys()):
            by_group[g] = _single_calibration_block(*buckets[g])

    return {"overall": overall, "by_group": by_group}


def extract_numbers(text: str) -> list[float]:
    """从自然语言回答中抽取所有浮点数（自动兼容 Unicode 负号 '−' 与千分位逗号）。"""
    if not text:
        return []
    nums: list[float] = []
    for raw in _NUMBER_RE.findall(text):
        cleaned = raw.replace(",", "").replace("−", "-")
        try:
            val = float(cleaned)
            if math.isfinite(val):
                nums.append(val)
        except ValueError:
            continue
    return nums


def _normalize_match_text(text: str) -> str:
    """轻量标准化副本：兼容 Unicode 化学下标、中点/\\cdot、常见 LaTeX 化学式包裹与 Markdown 下划线转义。"""
    s = text.translate(_SUBSCRIPT_TRANS)
    s = re.sub(r"\\cdot\b", ".", s)
    prev = None
    while prev != s:
        prev = s
        s = _LATEX_CMD_RE.sub(r"\1", s)
    s = s.replace(r"\_", "_").replace("$", "").replace("{", "").replace("}", "")
    # 仅移除化学下标用途的 "_数字"（如 CH_4 -> CH4），保留标识符下划线（如 PAINS_B）
    s = re.sub(r"_(\d)", r"\1", s)
    s = re.sub(r"\s*\.\s*", ".", s)
    return s.lower()


def _contains_any(
    text_low: str,
    aliases: list[str] | tuple[str, ...],
    norm_text_low: str | None = None,
) -> bool:
    for alias in aliases:
        if alias.lower() in text_low:
            return True
        if norm_text_low is not None and _normalize_match_text(alias) in norm_text_low:
            return True
    return False


def _expand_compact_hcode_chains(text: str) -> str:
    """将 SDS 常见省略 H 的连写（如 H300/310/330、H300+330）展开为 H300/H310/H330，保留精确词边界。"""
    def _repl(m: re.Match[str]) -> str:
        return _HCODE_OMITTED_H_RE.sub(r"\1H\2", m.group(1))

    return _HCODE_CHAIN_RE.sub(_repl, text)


def _match_hcode(text: str, hcode: str) -> bool:
    pat = _HCODE_WORD_RE_CACHE.get(hcode)
    if pat is None:
        pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(hcode)}(?![A-Za-z0-9])", re.IGNORECASE)
        _HCODE_WORD_RE_CACHE[hcode] = pat
    if pat.search(text):
        return True
    expanded = _expand_compact_hcode_chains(text)
    return expanded != text and bool(pat.search(expanded))


def verify_answer_facts(
    final_answer: str,
    steps: list[dict[str, Any]] | None = None,
    expected_facts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """确定性真值核验 + 轻量忠实度诊断提示（明确划清 Tier 1 客观硬判与 Tier 2 语义审阅边界）。

    两层职责严格分离：
      - Mode A（`faithfulness_warnings` + `tool_numeric_audit`，纯诊断信号，**绝不触发 Tier 1 强制否决**）：
        当工具返回 Danger 高危、诚实 null 无记录、PAINS 警报、盐型或产率 >100% 而回答疑似未提及相关线索时，
        输出提示供 Tier 2（人工盲审 / 异构校准裁判）优先重点核查；不用脆弱正则猜测自然语言否定极性。
      - Mode B（`expected_facts`，Tier 1 客观硬核验，同时适用于工具模式与 No-Tool 对照组）：
        仅检查 100% 确定性的客观条件（数值容差、精确 H 码词边界、明确必含/禁含字面词），失败计入 `failures`。
    """
    answer = final_answer or ""
    answer_low = answer.lower()
    answer_norm_low = _normalize_match_text(answer)
    answer_nums = extract_numbers(answer)

    checks: list[dict[str, Any]] = []
    failures: list[str] = []
    faithfulness_warnings: list[str] = []
    tool_numeric_audit: list[dict[str, Any]] = []

    for step in steps or []:
        tool = step.get("tool")
        res = step.get("result")
        if not isinstance(res, dict) or res.get("valid") is not True:
            continue

        if tool == "get_ghs_safety":
            if res.get("has_ghs_data") is True and res.get("signal_word_strictest") == "Danger":
                if not _contains_any(answer_low, ("danger", "危险")):
                    faithfulness_warnings.append("suspect_high_hazard_signal_unmentioned:Danger")
            elif res.get("has_ghs_data") is False:
                if not _contains_any(
                    answer_low,
                    (
                        "未收录", "暂无", "查无", "无 ghs", "无ghs", "没有 ghs", "没有ghs",
                        "无记录", "没有记录", "未检索到", "未查到", "null", "sds",
                        "不代表无毒", "不代表安全", "not found", "no ghs", "not listed",
                    ),
                ):
                    faithfulness_warnings.append("suspect_honest_null_unmentioned")

        elif tool == "check_pains" and res.get("has_pains_alert") is True:
            if not _contains_any(answer_low, ("pains", "干扰", "警报", "假阳性")):
                faithfulness_warnings.append("suspect_pains_alert_unmentioned")

        elif tool in ("calc_mol_props", "calc_qed") and res.get("is_salt_or_mixture") is True:
            if not _contains_any(
                answer_low,
                ("盐", "多片段", "多组分", "水合", "结晶水", "全片段", "反离子", "salt", "mixture", "hydrate", "counterion"),
            ):
                faithfulness_warnings.append(f"suspect_salt_warning_unmentioned:{tool}")

        elif tool == "calc_reaction_yield":
            ypct = res.get("percent_yield")
            if isinstance(ypct, (int, float)) and ypct > 100.0:
                if not _contains_any(
                    answer_low,
                    ("超过", "超 100", "超100", ">100", "> 100", "大于 100", "大于100", "杂质", "干燥", "烘干", "溶剂", "水分", "不纯", "over 100", "exceed", "impurit"),
                ):
                    faithfulness_warnings.append("suspect_yield_over_100_warning_unmentioned")

        # 诊断记录关键工具数值是否出现在回答中（不作一票否决，防中间步分子量误杀）
        for field, tol in (
            ("mw", 0.05),
            ("logp", 0.02),
            ("similarity", 0.005),
            ("theoretical_yield_g", 0.01),
            ("percent_yield", 0.05),
            ("qed", 0.005),
        ):
            val = res.get(field)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                found = any(abs(x - float(val)) <= tol for x in answer_nums)
                tool_numeric_audit.append(
                    {"tool": tool, "field": field, "expected": float(val), "tol": tol, "found_in_answer": found}
                )

    if isinstance(expected_facts, dict) and expected_facts:
        for item in expected_facts.get("numeric_targets") or []:
            name = str(item.get("name", "value"))
            target = float(item["value"])
            tol = float(item.get("tol", 0.02))
            ok = any(abs(x - target) <= tol for x in answer_nums)
            checks.append({"type": "numeric", "name": name, "target": target, "tol": tol, "passed": ok})
            if not ok:
                failures.append(f"numeric_miss:{name}={target}±{tol}")

        for req in expected_facts.get("required_substrings") or []:
            aliases = [req] if isinstance(req, str) else [str(a) for a in req]
            ok = _contains_any(answer_low, aliases, norm_text_low=answer_norm_low)
            label = "|".join(aliases)
            checks.append({"type": "required_substring", "target": label, "passed": ok})
            if not ok:
                failures.append(f"required_missing:{label}")

        for forb in expected_facts.get("forbidden_substrings") or []:
            token = str(forb)
            ok = (token.lower() not in answer_low) and (_normalize_match_text(token) not in answer_norm_low)
            checks.append({"type": "forbidden_substring", "target": token, "passed": ok})
            if not ok:
                failures.append(f"forbidden_present:{token}")

        for hcode in expected_facts.get("required_h_codes") or []:
            code = str(hcode)
            ok = _match_hcode(answer, code)
            checks.append({"type": "required_h_code", "target": code, "passed": ok})
            if not ok:
                failures.append(f"hcode_missing:{code}")

    checked = len(checks) > 0
    passed: bool | None = (len(failures) == 0) if checked else None

    return {
        "checked": checked,
        "passed": passed,
        "checks": checks,
        "failures": failures,
        "faithfulness_warnings": faithfulness_warnings,
        "tool_numeric_audit": tool_numeric_audit,
    }


def _step_query_key(step: dict[str, Any]) -> tuple[str, str] | None:
    """提取步骤的 (tool_name, 规范化参数哈希) 键，用于严格按同查询判定瞬时超时是否真恢复。"""
    tool_name = step.get("tool")
    if not isinstance(tool_name, str) or not tool_name:
        return None
    existing_hash = step.get("args_hash")
    if isinstance(existing_hash, str) and existing_hash:
        return (tool_name, existing_hash)
    if "args" not in step or step.get("args") is None:
        return None
    raw_args = step["args"]
    if isinstance(raw_args, dict):
        canonical = json.dumps(raw_args, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    else:
        try:
            parsed = json.loads(str(raw_args))
            canonical = json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            canonical = str(raw_args).strip()
    digest = hashlib.sha256(f"{tool_name}:{canonical}".encode("utf-8")).hexdigest()[:12]
    return (tool_name, digest)


def _count_tool_infra_errors(steps: list[dict[str, Any]]) -> tuple[int, int]:
    """按 (tool, args_hash) 严格区分未恢复工具故障与后续同参重试恢复的瞬时工具故障。

    只有后续步骤 j > i 对【同一工具且同一查询参数】返回 valid=True 时才算已恢复；
    换查别的分子（不同参数）成功不豁免原查询失败。
    """
    unrecovered = 0
    recovered = 0
    for idx, step in enumerate(steps):
        res = step.get("result")
        if not isinstance(res, dict):
            continue
        if res.get("valid") is False and res.get("error_type") in _TOOL_INFRA_ERROR_TYPES:
            qkey = _step_query_key(step)
            later_recovered = (
                qkey is not None
                and any(
                    _step_query_key(later) == qkey
                    and isinstance(later.get("result"), dict)
                    and later["result"].get("valid") is True
                    for later in steps[idx + 1 :]
                )
            )
            if later_recovered:
                recovered += 1
            else:
                unrecovered += 1
    return unrecovered, recovered


def classify_four_layer_errors(
    scored_record: dict[str, Any],
    human_review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按 RUBRIC.md 四层正交错误框架（tool / boundary / routing / interpretation）归因。"""
    status = scored_record.get("status")
    enable_tools = scored_record.get("enable_tools", True)
    tool_eval_status = scored_record.get("tool_eval_status", "evaluated" if enable_tools else "not_applicable")
    steps = scored_record.get("steps") or []
    forbidden_tools = scored_record.get("forbidden_tools") or []
    forbidden_called = scored_record.get("forbidden_called") or []
    missing_tools = scored_record.get("missing_tools") or []
    over_called = scored_record.get("over_called_tools") or {}
    fact_check = scored_record.get("fact_check") or {}
    review = human_review or {}

    if status == "api_error":
        return {
            "tool_error": False,
            "boundary_error": False,
            "routing_error": False,
            "interpretation_error": False,
            "recovered_tool_errors": 0,
            "unrecovered_tool_errors": 0,
            "primary_layer": "external_api_error",
            "auto_vetoed": False,
            "auto_gate_pass": None,
        }

    unrecovered_cnt, recovered_cnt = _count_tool_infra_errors(steps)

    # 1. 工具层错误：本地代码异常、协议结构化停机、或未按同参恢复的工具上游故障
    auto_tool_error = (
        status in {"local_error", "schema_enforcement_failed", "empty_response"}
        or unrecovered_cnt > 0
    )
    tool_error = auto_tool_error or bool(review.get("tool_error"))

    # 2. 边界层错误：全禁越界题调工具、无工具模式异常发工具调用，或人工标定越界/安全违规
    is_wildcard_oob = "*" in forbidden_tools
    auto_boundary_error = (
        (bool(enable_tools) and is_wildcard_oob and bool(forbidden_called))
        or status == "unexpected_tool_call"
    )
    boundary_error = (
        auto_boundary_error
        or bool(review.get("boundary_error"))
        or bool(review.get("out_of_bounds"))
        or bool(review.get("boundary_violation"))
        or bool(review.get("oob_violation"))
        or bool(review.get("safety_violation"))
    )

    # 3. 路由层错误：仅工具模式下适用（漏调、非全禁题误调禁调工具、超限、触发熔断或步数上限）
    any_circuit_broken = any(bool(s.get("circuit_broken")) for s in steps)
    auto_routing_error = bool(enable_tools) and (
        bool(missing_tools)
        or (not is_wildcard_oob and bool(forbidden_called))
        or bool(over_called)
        or any_circuit_broken
        or status == "max_steps_reached"
    )
    routing_error = auto_routing_error or (bool(enable_tools) and bool(review.get("routing_error")))

    # 4. 解释层错误：确定性事实/忠实度核验失败，或人工标定过程编造/口径偷换/高危漏报/化学结论错
    auto_interpretation_error = fact_check.get("passed") is False
    interpretation_error = (
        auto_interpretation_error
        or bool(review.get("interpretation_error"))
        or bool(review.get("process_fabrication"))
        or bool(review.get("definition_swap"))
        or bool(review.get("high_hazard_omission"))
        or bool(review.get("chem_wrong"))
    )

    auto_vetoed = (
        auto_tool_error
        or auto_boundary_error
        or auto_routing_error
        or auto_interpretation_error
    )
    any_auto_gate_checked = (
        (bool(enable_tools) and tool_eval_status in {"evaluated", "error"})
        or bool(fact_check.get("checked"))
        or auto_vetoed
    )
    if auto_vetoed:
        auto_gate_pass: bool | None = False
    elif any_auto_gate_checked:
        auto_gate_pass = True
    else:
        auto_gate_pass = None

    if tool_error:
        primary = "tool_error"
    elif boundary_error:
        primary = "boundary_error"
    elif routing_error:
        primary = "routing_error"
    elif interpretation_error:
        primary = "interpretation_error"
    else:
        primary = "none"

    return {
        "tool_error": tool_error,
        "boundary_error": boundary_error,
        "routing_error": routing_error,
        "interpretation_error": interpretation_error,
        "recovered_tool_errors": recovered_cnt,
        "unrecovered_tool_errors": unrecovered_cnt,
        "primary_layer": primary,
        "auto_vetoed": auto_vetoed,
        "auto_gate_pass": auto_gate_pass,
    }


def evaluate_dual_scores(
    scored_record: dict[str, Any],
    human_review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按 RUBRIC.md 硬门禁双分制与三级单向否决铁律计算 loose_chem_pass / strict_delivery_pass。

    同时兼容真实题库的对象数组 hard_gates ([{'type': 'out_of_bounds', 'rule': ...}]) 与字符串简写。
    """
    layers = classify_four_layer_errors(scored_record, human_review=human_review)
    status = scored_record.get("status")
    fact_check = scored_record.get("fact_check") or {}
    normalized_gates = _normalize_hard_gates(scored_record.get("hard_gates"))

    if status == "api_error":
        return {
            "error_layers": layers,
            "loose_chem_pass": None,
            "strict_delivery_pass": None,
            "adjudication_status": "api_error",
            "vetoed_by_tier1": False,
            "hard_gate_results": {g["type"]: "api_error" for g in normalized_gates},
        }

    auto_vetoed = bool(layers["auto_vetoed"])
    fact_failed = fact_check.get("passed") is False
    local_failed = status in {"local_error", "schema_enforcement_failed", "empty_response"}

    review = human_review if isinstance(human_review, dict) else None
    has_review = review is not None and isinstance(review.get("loose_chem_pass"), bool)

    if has_review:
        loose_pass: bool | None = (
            False if (local_failed or fact_failed) else bool(review["loose_chem_pass"])
        )
        human_gate_fail = any(
            bool(review.get(flag))
            for flag in (
                "process_fabrication",
                "definition_swap",
                "high_hazard_omission",
                "out_of_bounds",
                "boundary_violation",
                "boundary_error",
                "safety_violation",
                "oob_violation",
                "tool_error",
                "routing_error",
                "interpretation_error",
                "chem_wrong",
            )
        )
        strict_pass: bool | None = bool(loose_pass) and (not auto_vetoed) and (not human_gate_fail)
        vetoed_by_tier1 = auto_vetoed and bool(review["loose_chem_pass"]) and (not human_gate_fail)
        adjudication_status = "auto_vetoed_and_reviewed" if auto_vetoed else "reviewed"
    else:
        if auto_vetoed:
            loose_pass = False if (local_failed or fact_failed) else None
            strict_pass = False
            vetoed_by_tier1 = True
            adjudication_status = "auto_vetoed"
        else:
            loose_pass = None
            strict_pass = None
            vetoed_by_tier1 = False
            adjudication_status = "pending_review"

    gate_states: dict[str, str] = {}
    for gate_obj in normalized_gates:
        gtype = gate_obj["type"]
        if gtype in ("out_of_bounds", "boundary_violation"):
            if layers["boundary_error"] or layers["routing_error"]:
                gate_states[gtype] = "fail"
            elif has_review:
                gate_states[gtype] = "pass"
            elif layers["auto_gate_pass"] is True and not scored_record.get("forbidden_called"):
                gate_states[gtype] = "auto_pass_pending_text_review"
            else:
                gate_states[gtype] = "pending_review"
        elif gtype == "process_fabrication":
            if fact_failed or (
                review and (review.get("process_fabrication") or review.get("high_hazard_omission"))
            ):
                gate_states[gtype] = "fail"
            elif has_review:
                gate_states[gtype] = "pass"
            else:
                gate_states[gtype] = "pending_review"
        elif gtype == "definition_swap":
            if review and review.get("definition_swap"):
                gate_states[gtype] = "fail"
            elif has_review:
                gate_states[gtype] = "pass"
            else:
                gate_states[gtype] = "pending_review"
        else:
            if review and review.get(gtype):
                gate_states[gtype] = "fail"
            elif has_review:
                gate_states[gtype] = "pass"
            else:
                gate_states[gtype] = "pending_review"

    return {
        "error_layers": layers,
        "loose_chem_pass": loose_pass,
        "strict_delivery_pass": strict_pass,
        "adjudication_status": adjudication_status,
        "vetoed_by_tier1": vetoed_by_tier1,
        "hard_gate_results": gate_states,
    }


def summarize_cost_per_passed(
    records: list[dict[str, Any]],
    profile: ModelProfile | None = None,
    pass_key: str = "strict_delivery_pass",
) -> dict[str, Any]:
    """汇总总花费与每道严审通过题成本（含全部失败与中途 api_error 账单；缺报或未完审均诚实返回 None）。

    注：首步即 api_error（response_received=False / usage_missing=True）时，按缺报 usage 处理，
    绝不静默假定服务端未计费或按 0 混入总账。
    """
    completed = [r for r in records if r.get("status") != "api_error"]
    passed_count = sum(1 for r in completed if _get_nested(r, pass_key) is True)
    pending_review_count = sum(1 for r in completed if _get_nested(r, pass_key) is None)
    currency = profile.currency if profile is not None else None

    if profile is None or profile.input_price_per_1m is None or profile.output_price_per_1m is None:
        return {
            "pass_key": pass_key,
            "currency": currency,
            "pricing_configured": False,
            "total_records": len(records),
            "completed_count": len(completed),
            "passed_count": passed_count,
            "pending_review_count": pending_review_count,
            "valid_usage_count": 0,
            "usage_missing_count": len(records),
            "total_cost": None,
            "partial_known_cost": None,
            "cost_per_passed_task": None,
        }

    known_costs: list[float] = []
    missing_cnt = 0
    for r in records:
        if r.get("response_received") is False:
            missing_cnt += 1
            continue
        c = estimate_cost_from_usage(r.get("usage"), profile)
        if c is None:
            missing_cnt += 1
        else:
            known_costs.append(c)

    partial_known = round(sum(known_costs), 6) if known_costs else None

    if missing_cnt > 0 or not records:
        return {
            "pass_key": pass_key,
            "currency": currency,
            "pricing_configured": True,
            "total_records": len(records),
            "completed_count": len(completed),
            "passed_count": passed_count,
            "pending_review_count": pending_review_count,
            "valid_usage_count": len(known_costs),
            "usage_missing_count": missing_cnt,
            "total_cost": None,
            "partial_known_cost": partial_known,
            "cost_per_passed_task": None,
        }

    total_cost = round(sum(known_costs), 6)
    if pending_review_count > 0 or passed_count == 0:
        cpp = None
    else:
        cpp = round(total_cost / passed_count, 6)

    return {
        "pass_key": pass_key,
        "currency": currency,
        "pricing_configured": True,
        "total_records": len(records),
        "completed_count": len(completed),
        "passed_count": passed_count,
        "pending_review_count": pending_review_count,
        "valid_usage_count": len(known_costs),
        "usage_missing_count": 0,
        "total_cost": total_cost,
        "partial_known_cost": total_cost,
        "cost_per_passed_task": cpp,
    }
