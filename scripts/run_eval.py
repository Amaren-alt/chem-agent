from contextlib import ExitStack
import json
import os
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from chem_agent.agent import (
    AgentAPIError,
    run_agent_with_trace,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_NO_TOOL,
    SYSTEM_PROMPT_V1,
    SYSTEM_PROMPT_V2,
    SYSTEM_PROMPT_V3,
    TOOLS_V1,
    TOOLS_V2,
)
from chem_agent.eval_metrics import (
    RUBRIC_VERSION,
    cohens_kappa_and_calibration,
    compare_paired_results,
    evaluate_dual_scores,
    pass_k_stability,
    summarize_cost_per_passed,
    verify_answer_facts,
    wilson_ci,
)
from chem_agent.models import (
    FORBIDDEN_MODEL_ALIASES,
    ModelProfile,
    resolve_model_profile,
)
from chem_agent.tools import PubChemSnapshotMissError, pubchem_snapshot

REQUIRED_ANSWER_KEYS = ("expected_tools", "expected_behavior", "forbidden_mistakes")
DEFAULT_DEEPSEEK_FLASH_REASONING_CONFIG = {
    "reasoning_effort": "high",
    "thinking": {"type": "enabled"},
}
DEV_BENCHMARK_PATHS = (
    "benchmark/chem_bench_v1.jsonl",
    "benchmark/backlog.jsonl",
    "benchmark/chem_bench_w4_additions.jsonl",
    "benchmark/chem_bench_dev_additions.jsonl",
)
DEV_2X2_CONFIGS = (
    {
        "group": "G0_t1_p2",
        "label": "G0 基线 (TOOLS_V1 + PROMPT_V2)",
        "tools": TOOLS_V1,
        "tools_version": "TOOLS_V1",
        "system_prompt": SYSTEM_PROMPT_V2,
        "prompt_version": "SYSTEM_PROMPT_V2",
    },
    {
        "group": "G1_t2_p2",
        "label": "G1 仅文档消融 (TOOLS_V2 + PROMPT_V2)",
        "tools": TOOLS_V2,
        "tools_version": "TOOLS_V2",
        "system_prompt": SYSTEM_PROMPT_V2,
        "prompt_version": "SYSTEM_PROMPT_V2",
    },
    {
        "group": "G2_t1_p3",
        "label": "G2 仅原则消融 (TOOLS_V1 + PROMPT_V3)",
        "tools": TOOLS_V1,
        "tools_version": "TOOLS_V1",
        "system_prompt": SYSTEM_PROMPT_V3,
        "prompt_version": "SYSTEM_PROMPT_V3",
    },
    {
        "group": "G3_t2_p3",
        "label": "G3 完整组合 (TOOLS_V2 + PROMPT_V3)",
        "tools": TOOLS_V2,
        "tools_version": "TOOLS_V2",
        "system_prompt": SYSTEM_PROMPT_V3,
        "prompt_version": "SYSTEM_PROMPT_V3",
    },
)


def make_no_tool_config(
    group: str = "NO_TOOL",
    label: str = "无工具基线 (No-Tool, 同 V3 Prompt)",
    prompt_mode: str = "matched_v3",
    system_prompt: str | None = None,
    model_profile: ModelProfile | str | None = None,
    reasoning_config: dict | None = None,
) -> dict:
    """构造无工具对照实验配置：
    - prompt_mode='matched_v3'（默认主对照）：与 G3 共用 SYSTEM_PROMPT_V3，严格单变量隔离工具净增益；
    - prompt_mode='no_tool_clean'（次要敏感性对照）：使用精简无剧透 SYSTEM_PROMPT_NO_TOOL。
    """
    if prompt_mode not in {"matched_v3", "no_tool_clean"}:
        raise ValueError(f"不支持的 prompt_mode={prompt_mode!r}，仅支持 'matched_v3' 或 'no_tool_clean'")
    if system_prompt is not None:
        chosen_prompt = system_prompt
        p_ver = "custom"
    elif prompt_mode == "matched_v3":
        chosen_prompt = SYSTEM_PROMPT_V3
        p_ver = "SYSTEM_PROMPT_V3"
    else:
        chosen_prompt = SYSTEM_PROMPT_NO_TOOL
        p_ver = "SYSTEM_PROMPT_NO_TOOL"
    cfg = {
        "group": group,
        "label": label,
        "enable_tools": False,
        "tools": None,
        "tools_version": "NO_TOOLS",
        "system_prompt": chosen_prompt,
        "prompt_version": p_ver,
        "model_profile": model_profile,
    }
    if reasoning_config is not None:
        cfg["reasoning_config"] = reasoning_config
    return cfg


DEV_CORE_COMPARISON_CONFIGS = (
    make_no_tool_config(),
    DEV_2X2_CONFIGS[0],
    DEV_2X2_CONFIGS[3],
)


def _validate_matrix_configs(
    configs: list[dict] | tuple[dict, ...],
    expected_model: str | None = None,
) -> None:
    """校验矩阵配置：有显式 model_profile 的组按 ModelProfile 校验，否则按环境变量锁模型校验。"""
    needs_env_check = False
    for c in configs:
        mp = c.get("model_profile")
        if mp is not None:
            resolve_model_profile(mp)
        else:
            needs_env_check = True
    if needs_env_check:
        _check_locked_model_env(expected_model=expected_model)


def _cleanup_created_files(created_files: list[Path], *, remove_non_empty: bool) -> None:
    """在句柄关闭后清理本轮新建的残留输出文件（严禁触碰未由本轮新建的既有文件）。"""
    for p in created_files:
        try:
            if not p.exists():
                continue
            if remove_non_empty or p.stat().st_size == 0:
                p.unlink()
        except OSError:
            pass


def _check_locked_model_env(expected_model: str | None = None) -> str:
    """校验当前环境变量模型名：拦截已知漂移别名，并在指定 expected_model 时强校验精确匹配（不读取或打印密钥）。"""
    load_dotenv()
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip()
    if model in FORBIDDEN_MODEL_ALIASES:
        raise ValueError(
            f"检测到禁止用于正式评测的漂移别名 DEEPSEEK_MODEL={model!r}；"
            "请先在 .env 中改为显式锁定的模型 ID（如 deepseek-flash）后再开跑。"
        )
    if expected_model is not None and model != expected_model:
        raise ValueError(
            f"环境变量 DEEPSEEK_MODEL={model!r} 与本次实验锁定模型 {expected_model!r} 不一致，拒绝开跑。"
        )
    return model


def load_benchmark(path: str = "benchmark/chem_bench_v1.jsonl") -> list[dict]:
    path = Path(path)
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def load_benchmarks(paths: list[str] | tuple[str, ...] = DEV_BENCHMARK_PATHS) -> list[dict]:
    """合并加载多份题库 JSONL，校验跨文件 ID 全局唯一，并附加来源文件名便于分层汇报。"""
    merged: list[dict] = []
    seen_ids: set[str] = set()
    for p in paths:
        source_name = Path(p).name
        for item in load_benchmark(p):
            item_id = item["id"]
            if item_id in seen_ids:
                raise ValueError(f"题库集合存在重复 ID: {item_id}（文件: {p}）")
            seen_ids.add(item_id)
            enriched = dict(item)
            enriched.setdefault("source_file", source_name)
            merged.append(enriched)
    return merged


def check_tool_match(
    required_tools: list[str],
    actual_steps: list[dict],
    forbidden_tools: list[str] | None = None,
    optional_tools: list[str] | None = None,
    max_tool_calls: dict[str, int] | None = None,
) -> dict:
    required_set = set(required_tools)
    forbidden_set = set(forbidden_tools or [])
    optional_set = set(optional_tools or [])
    actual_set = set()
    tool_call_counts: dict[str, int] = {}
    for step in actual_steps:
        tool_name = step["tool"]
        actual_set.add(tool_name)
        tool_call_counts[tool_name] = tool_call_counts.get(tool_name, 0) + 1

    missing = required_set - actual_set
    if "*" in forbidden_set:
        forbidden_called = actual_set
    else:
        forbidden_called = actual_set & forbidden_set
    optional_called = (actual_set & optional_set) - forbidden_called
    extra = sorted(actual_set - (required_set | optional_set | forbidden_called))

    over_called: dict[str, dict[str, int]] = {}
    for tool_name, limit in (max_tool_calls or {}).items():
        actual_cnt = tool_call_counts.get(tool_name, 0)
        if actual_cnt > limit:
            over_called[tool_name] = {"actual": actual_cnt, "max": limit}

    matched = (not missing) and (not forbidden_called) and (not over_called)
    call_count = len(actual_steps)

    return {
        "tool_match": matched,
        "actual_tools": sorted(actual_set),
        "missing_tools": sorted(missing),
        "forbidden_called": sorted(forbidden_called),
        "optional_called": sorted(optional_called),
        "extra_tools": extra,
        "tool_call_counts": dict(sorted(tool_call_counts.items())),
        "over_called_tools": over_called,
        "call_count": call_count,
    }


def run_inference_one(
    item: dict,
    system_prompt: str | None = None,
    group: str = "default",
    max_steps: int = 12,
    max_retries: int = 0,
    reasoning_config: dict | None = None,
    tools: list[dict] | None = None,
    tools_version: str | None = None,
    prompt_version: str | None = None,
    execution_order: int | None = None,
    group_schedule: list[str] | None = None,
    model_profile: ModelProfile | str | None = None,
    enable_tools: bool = True,
    max_tokens: int | None = None,
) -> dict:
    """仅基于题面字段执行单题推理（不读取也不写入答案键），严格区分外部 API 故障与本地代码异常。"""
    item_id = item["id"]
    question = item["question"]
    category = item.get("category")
    difficulty = item.get("difficulty")
    source_file = item.get("source_file")
    resolved_profile = resolve_model_profile(model_profile) if model_profile is not None else None
    effective_prompt = system_prompt if system_prompt is not None else SYSTEM_PROMPT
    effective_reasoning_cfg = (
        reasoning_config
        if reasoning_config is not None
        else (resolved_profile.reasoning_config_copy() if resolved_profile is not None else None)
    )
    default_reasoning_cfg = (
        {"mode": "explicit", "config": dict(effective_reasoning_cfg)}
        if effective_reasoning_cfg is not None
        else {"mode": "provider_default", "config": None}
    )
    default_provider = resolved_profile.provider if resolved_profile is not None else "deepseek"
    default_profile_id = resolved_profile.profile_id if resolved_profile is not None else None
    default_profile_meta = resolved_profile.to_metadata() if resolved_profile is not None else None
    default_max_tokens = (
        max_tokens
        if max_tokens is not None
        else (resolved_profile.max_tokens if resolved_profile is not None else None)
    )
    default_timeout_s = resolved_profile.timeout_s if resolved_profile is not None else 60.0
    default_reasoning_tier = (
        resolved_profile.reasoning_tier
        if resolved_profile is not None
        else ("explicit" if effective_reasoning_cfg is not None else "provider_default")
    )
    default_tools_version = "NO_TOOLS" if not enable_tools else tools_version

    call_kwargs = {
        "user_question": question,
        "save_log": False,
        "system_prompt": effective_prompt,
        "max_steps": max_steps,
    }
    if max_retries != 0:
        call_kwargs["max_retries"] = max_retries
    if reasoning_config is not None:
        call_kwargs["reasoning_config"] = reasoning_config
    if enable_tools:
        if tools is not None:
            call_kwargs["tools"] = tools
        if tools_version is not None:
            call_kwargs["tools_version"] = tools_version
    else:
        call_kwargs["enable_tools"] = False
    if resolved_profile is not None:
        call_kwargs["model_profile"] = resolved_profile
    if max_tokens is not None:
        call_kwargs["max_tokens"] = max_tokens

    try:
        trace = run_agent_with_trace(**call_kwargs)
    except PubChemSnapshotMissError:
        # 严格回放快照缺键属于实验基建未就绪，必须立即向上中止整轮评测，严禁吞成单题 local_error 继续烧 API
        raise
    except Exception as e:
        partial = getattr(e, "partial_trace", None) or {}
        is_api_err = isinstance(e, AgentAPIError) or partial.get("error_category") == "api_error"
        err_status = "api_error" if is_api_err else "local_error"
        print(f"[评测异常:{err_status}] {item_id}: {e}")
        return {
            "id": item_id,
            "task_id": partial.get("task_id"),
            "group": group,
            "execution_order": execution_order,
            "group_schedule": group_schedule,
            "category": category,
            "difficulty": difficulty,
            "source_file": source_file,
            "provider": partial.get("provider", default_provider),
            "profile_id": partial.get("profile_id", default_profile_id),
            "model_profile_meta": partial.get("model_profile_meta", default_profile_meta),
            "requested_model": partial.get(
                "requested_model",
                resolved_profile.model_id if resolved_profile is not None else None,
            ),
            "model": partial.get("model"),
            "temperature": partial.get("temperature"),
            "max_tokens": partial.get("max_tokens", default_max_tokens),
            "timeout_s": partial.get("timeout_s", default_timeout_s),
            "max_retries": partial.get("max_retries", max_retries),
            "enable_tools": partial.get("enable_tools", enable_tools),
            "tools_version": partial.get("tools_version", default_tools_version),
            "prompt_version": prompt_version,
            "reasoning_tier": partial.get("reasoning_tier", default_reasoning_tier),
            "requested_reasoning_config": partial.get(
                "requested_reasoning_config", default_reasoning_cfg
            ),
            "system_prompt": effective_prompt,
            "question": question,
            "status": err_status,
            "error_category": err_status,
            "error": str(e),
            "latency_ms": partial.get("latency_ms", 0),
            "final_answer": "",
            "steps": partial.get("steps") or [],
            "timestamp": partial.get("timestamp") or datetime.now().isoformat(timespec="seconds"),
            "models_seen": partial.get("models_seen") or [],
            "response_received": partial.get("response_received", bool(partial.get("models_seen"))),
            "finish_reason": partial.get("finish_reason"),
            "has_reasoning": partial.get("has_reasoning", False),
            "usage": partial.get("usage"),
        }

    return {
        "id": item_id,
        "task_id": trace.get("task_id"),
        "group": group,
        "execution_order": execution_order,
        "group_schedule": group_schedule,
        "category": category,
        "difficulty": difficulty,
        "source_file": source_file,
        "provider": trace.get("provider", default_provider),
        "profile_id": trace.get("profile_id", default_profile_id),
        "model_profile_meta": trace.get("model_profile_meta", default_profile_meta),
        "requested_model": trace["requested_model"],
        "model": trace["model"],
        "temperature": trace["temperature"],
        "max_tokens": trace.get("max_tokens", default_max_tokens),
        "timeout_s": trace.get("timeout_s", default_timeout_s),
        "max_retries": trace.get("max_retries", max_retries),
        "enable_tools": trace.get("enable_tools", enable_tools),
        "tools_version": trace.get("tools_version", default_tools_version),
        "prompt_version": prompt_version,
        "reasoning_tier": trace.get("reasoning_tier", default_reasoning_tier),
        "requested_reasoning_config": trace.get(
            "requested_reasoning_config", default_reasoning_cfg
        ),
        "system_prompt": effective_prompt,
        "question": question,
        "status": trace["status"],
        "error_category": trace.get("error_category"),
        "error": None,
        "latency_ms": trace["latency_ms"],
        "final_answer": trace["final_answer"],
        "steps": trace["steps"],
        "timestamp": trace["timestamp"],
        "models_seen": trace["models_seen"],
        "response_received": trace.get("response_received", True),
        "finish_reason": trace["finish_reason"],
        "has_reasoning": trace["has_reasoning"],
        "usage": trace["usage"],
    }


def score_record(
    pred: dict,
    answer: dict,
    human_review: dict | None = None,
) -> dict:
    """纯离线将单条推理记录与答案键配对并完成规则硬判、确定性事实核验、四层归因与硬门禁双分制计算。"""
    if pred.get("id") != answer.get("id"):
        raise ValueError(f"推理记录 ID ({pred.get('id')}) 与答案键 ID ({answer.get('id')}) 不匹配")

    expected_tools = answer["expected_tools"]
    optional_tools = answer.get("optional_tools", [])
    forbidden_tools = answer.get("forbidden_tools", [])
    max_tool_calls = answer.get("max_tool_calls") or {}
    hard_gates = list(answer.get("hard_gates") or [])
    expected_behavior = answer["expected_behavior"]
    forbidden_mistakes = answer["forbidden_mistakes"]
    enable_tools = pred.get("enable_tools", True)
    steps = pred.get("steps") or []

    if pred.get("status") in ("api_error", "local_error"):
        tool_eval_status = "error"
        check = {
            "tool_match": False if enable_tools else None,
            "actual_tools": [],
            "missing_tools": sorted(set(expected_tools)) if enable_tools else [],
            "forbidden_called": [],
            "optional_called": [],
            "extra_tools": [],
            "tool_call_counts": {},
            "over_called_tools": {},
            "call_count": 0,
        }
    elif not enable_tools:
        # No-Tool 对照组不判工具路由对错，显式标为 not_applicable，改以事实核验与人工/裁判评估化学能力
        tool_eval_status = "not_applicable"
        check = {
            "tool_match": None,
            "actual_tools": [],
            "missing_tools": [],
            "forbidden_called": [],
            "optional_called": [],
            "extra_tools": [],
            "tool_call_counts": {},
            "over_called_tools": {},
            "call_count": len(steps),
        }
    else:
        tool_eval_status = "evaluated"
        check = check_tool_match(
            expected_tools,
            steps,
            forbidden_tools,
            optional_tools,
            max_tool_calls=max_tool_calls,
        )

    fact_check = (
        {
            "checked": False,
            "passed": None,
            "checks": [],
            "failures": [],
            "faithfulness_warnings": [],
            "tool_numeric_audit": [],
        }
        if pred.get("status") in ("api_error", "local_error")
        else verify_answer_facts(
            pred.get("final_answer", ""),
            steps=steps,
            expected_facts=answer.get("expected_facts"),
        )
    )

    scored = {
        "id": pred["id"],
        "task_id": pred.get("task_id"),
        "rubric_version": RUBRIC_VERSION,
        "group": pred.get("group", "default"),
        "execution_order": pred.get("execution_order"),
        "group_schedule": pred.get("group_schedule"),
        "category": pred.get("category") or answer.get("category"),
        "difficulty": pred.get("difficulty") or answer.get("difficulty"),
        "source_file": pred.get("source_file") or answer.get("source_file"),
        "provider": pred.get("provider", "deepseek"),
        "profile_id": pred.get("profile_id"),
        "model_profile_meta": pred.get("model_profile_meta"),
        "requested_model": pred.get("requested_model"),
        "model": pred.get("model"),
        "temperature": pred.get("temperature"),
        "max_tokens": pred.get("max_tokens"),
        "timeout_s": pred.get("timeout_s"),
        "max_retries": pred.get("max_retries"),
        "enable_tools": enable_tools,
        "tools_version": pred.get("tools_version"),
        "prompt_version": pred.get("prompt_version"),
        "reasoning_tier": pred.get("reasoning_tier"),
        "requested_reasoning_config": pred.get("requested_reasoning_config"),
        "system_prompt": pred.get("system_prompt"),
        "question": pred.get("question"),
        "expected_tools": expected_tools,
        "optional_tools": optional_tools,
        "max_tool_calls": max_tool_calls,
        "hard_gates": hard_gates,
        "actual_tools": check["actual_tools"],
        "tool_call_counts": check["tool_call_counts"],
        "over_called_tools": check["over_called_tools"],
        "tool_eval_status": tool_eval_status,
        "tool_match": check["tool_match"],
        "missing_tools": check["missing_tools"],
        "extra_tools": check["extra_tools"],
        "optional_called": check["optional_called"],
        "forbidden_tools": forbidden_tools,
        "forbidden_called": check["forbidden_called"],
        "call_count": check["call_count"],
        "fact_check": fact_check,
        "status": pred.get("status"),
        "error_category": pred.get("error_category"),
        "error": pred.get("error"),
        "latency_ms": pred.get("latency_ms", 0),
        "final_answer": pred.get("final_answer", ""),
        "expected_behavior": expected_behavior,
        "forbidden_mistakes": forbidden_mistakes,
        "steps": steps,
        "timestamp": pred.get("timestamp"),
        "models_seen": pred.get("models_seen") or [],
        "response_received": pred.get("response_received"),
        "finish_reason": pred.get("finish_reason"),
        "has_reasoning": pred.get("has_reasoning", False),
        "usage": pred.get("usage"),
    }
    dual = evaluate_dual_scores(scored, human_review=human_review)
    scored["error_layers"] = dual["error_layers"]
    scored["loose_chem_pass"] = dual["loose_chem_pass"]
    scored["strict_delivery_pass"] = dual["strict_delivery_pass"]
    scored["adjudication_status"] = dual["adjudication_status"]
    scored["vetoed_by_tier1"] = dual["vetoed_by_tier1"]
    scored["hard_gate_results"] = dual["hard_gate_results"]
    return scored


def apply_human_reviews(
    scored_records: list[dict],
    reviews_by_id: dict[str, dict],
) -> list[dict]:
    """将人工盲审或异构 LLM 裁判结果离线合入评分记录，强制执行 Tier 1 单向否决铁律。"""
    updated: list[dict] = []
    for rec in scored_records:
        copy_rec = dict(rec)
        review = reviews_by_id.get(rec["id"])
        dual = evaluate_dual_scores(copy_rec, human_review=review)
        copy_rec["error_layers"] = dual["error_layers"]
        copy_rec["loose_chem_pass"] = dual["loose_chem_pass"]
        copy_rec["strict_delivery_pass"] = dual["strict_delivery_pass"]
        copy_rec["adjudication_status"] = dual["adjudication_status"]
        copy_rec["vetoed_by_tier1"] = dual["vetoed_by_tier1"]
        copy_rec["hard_gate_results"] = dual["hard_gate_results"]
        if review is not None:
            copy_rec["human_review"] = dict(review)
        updated.append(copy_rec)
    return updated


def report_paired_comparison(
    label_a: str,
    records_a: list[dict],
    label_b: str,
    records_b: list[dict],
    metric_key: str = "strict_delivery_pass",
) -> dict:
    """离线输出两组同题配对对比（含 Wilson 95% CI、双向翻转清单与 McNemar 精确双侧 p 值）。"""
    cmp = compare_paired_results(records_a, records_b, metric_key=metric_key)
    ga = cmp["group_a"]
    gb = cmp["group_b"]
    mc = cmp["mcnemar"]
    print(f"\n========== 配对对比: {label_a} vs {label_b} ({metric_key}) ==========")
    print(f"共同有效题数: {cmp['common_valid_n']} (跳过/未审: {len(cmp['skipped_ids'])})")
    if cmp["common_valid_n"] > 0:
        print(
            f"  {label_a}: {ga['successes']}/{ga['total']} ({ga['rate']*100:.1f}%, "
            f"95% CI {ga['ci_low']*100:.1f}%–{ga['ci_high']*100:.1f}%)"
        )
        print(
            f"  {label_b}: {gb['successes']}/{gb['total']} ({gb['rate']*100:.1f}%, "
            f"95% CI {gb['ci_low']*100:.1f}%–{gb['ci_high']*100:.1f}%)"
        )
        print(
            f"  双向翻转: 提升 +{mc['a_to_b_gains']} {cmp['gain_ids']} | "
            f"回退 -{mc['a_to_b_regressions']} {cmp['regression_ids']} | "
            f"McNemar exact p={mc['p_value']:.6f} (sig@0.05={mc['significant_0_05']})"
        )
    return cmp


def report_pass_k_stability(
    label: str,
    runs_records_list: list[list[dict]],
    metric_key: str = "strict_delivery_pass",
) -> dict:
    """跨 k 次独立重复运行计算并打印 Pass@1 (mean±std) 与 Pass^k 稳定全过率。"""
    if not runs_records_list:
        raise ValueError("runs_records_list 不能为空")
    run_maps = [{r["id"]: r for r in run} for run in runs_records_list]
    common_ids = sorted(set.intersection(*(set(m.keys()) for m in run_maps)))

    runs_by_item: dict[str, list[bool]] = {}
    skipped_ids: list[str] = []
    for qid in common_ids:
        vals: list[bool] = []
        valid = True
        for rm in run_maps:
            rec = rm[qid]
            if rec.get("status") == "api_error":
                valid = False
                break
            cur = rec
            for part in metric_key.split("."):
                cur = cur.get(part) if isinstance(cur, dict) else None
            if not isinstance(cur, bool):
                valid = False
                break
            vals.append(cur)
        if valid:
            runs_by_item[qid] = vals
        else:
            skipped_ids.append(qid)

    res = pass_k_stability(runs_by_item)
    res["metric_key"] = metric_key
    res["skipped_ids"] = skipped_ids
    print(f"\n========== 重复稳定性 ({label} | {metric_key}) ==========")
    if res["n_items"] > 0:
        print(
            f"有效题数: {res['n_items']} (跳过/未审: {len(skipped_ids)}) | k={res['k']} | "
            f"Pass@1={res['mean_pass_rate']*100:.1f}% ± {res['std_pass_rate']*100:.1f}% | "
            f"Pass^{res['k']}={res['pass_all_k_count']}/{res['n_items']} ({res['pass_all_k_rate']*100:.1f}%) | "
            f"波动题: {res['unstable_items']}"
        )
    else:
        print(f"有效题数: 0 (跳过/未审: {len(skipped_ids)})")
    return res


def report_judge_calibration(
    human_records: list[dict],
    judge_records: list[dict],
    metric_key: str = "strict_delivery_pass",
    group_key: str | None = "profile_id",
) -> dict:
    """离线对照人工盲标与异构 LLM 裁判结果，输出总表与按模型分层 Cohen's κ / FPR / FNR / 校正通过率。"""
    def _extract(rec: dict, key_path: str):
        cur = rec
        for part in key_path.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        return cur

    def _pair_key(rec: dict) -> tuple[str, str]:
        grp = str(rec.get(group_key) or rec.get("requested_model") or "default") if group_key else "all"
        return (grp, str(rec["id"]))

    def _unique_map(recs: list[dict], label: str) -> dict[tuple[str, str], dict]:
        out: dict[tuple[str, str], dict] = {}
        for r in recs:
            pk = _pair_key(r)
            if pk in out:
                raise ValueError(
                    f"{label} 存在重复配对键 {pk}（group_key={group_key!r}）；"
                    "若同模型含多个对照实验组，请传 group_key='group' 避免静默覆盖。"
                )
            out[pk] = r
        return out

    h_map = _unique_map(human_records, "human_records")
    j_map = _unique_map(judge_records, "judge_records")
    common_keys = sorted(set(h_map.keys()) & set(j_map.keys()))

    human_labels: list[bool] = []
    judge_labels: list[bool] = []
    groups: list[str] = []
    for pk in common_keys:
        hv = _extract(h_map[pk], metric_key)
        jv = _extract(j_map[pk], metric_key)
        if isinstance(hv, bool) and isinstance(jv, bool):
            human_labels.append(hv)
            judge_labels.append(jv)
            groups.append(pk[0])

    cal = cohens_kappa_and_calibration(
        human_labels,
        judge_labels,
        groups=groups if group_key else None,
    )
    ov = cal["overall"]
    print(f"\n========== 独立裁判校准 ({metric_key}) ==========")
    print(
        f"样本 N={ov['n']} | 一致率={ov['raw_agreement']} | Cohen's κ={ov['cohens_kappa']} | "
        f"FPR(误放)={ov['fpr']} | FNR(误拒)={ov['fnr']} | 校正通过率={ov['adjusted_pass_rate']}"
    )
    for grp, blk in cal["by_group"].items():
        print(
            f"  [{grp}] N={blk['n']} | κ={blk['cohens_kappa']} | "
            f"FPR={blk['fpr']} | FNR={blk['fnr']} | 校正通过率={blk['adjusted_pass_rate']}"
        )
    return cal


def eval_one(
    item: dict,
    system_prompt: str | None = None,
    group: str = "default",
    max_steps: int = 12,
    max_retries: int = 0,
    reasoning_config: dict | None = None,
    tools: list[dict] | None = None,
    tools_version: str | None = None,
    prompt_version: str | None = None,
    execution_order: int | None = None,
    group_schedule: list[str] | None = None,
    model_profile: ModelProfile | str | None = None,
    enable_tools: bool = True,
    max_tokens: int | None = None,
) -> dict:
    """单文件题库（题面+答案合一）的端到端评测：先校验答案键再发请求，防花钱后 KeyError。"""
    missing_keys = [k for k in REQUIRED_ANSWER_KEYS if k not in item]
    if missing_keys:
        raise KeyError(
            f"题目 {item.get('id', '<unknown>')} 缺少答案键字段 {missing_keys}；"
            "若是题面/答案分离的 Holdout 集，请改用 run_holdout_inference() + score_predictions()。"
        )
    pred = run_inference_one(
        item,
        system_prompt,
        group=group,
        max_steps=max_steps,
        max_retries=max_retries,
        reasoning_config=reasoning_config,
        tools=tools,
        tools_version=tools_version,
        prompt_version=prompt_version,
        execution_order=execution_order,
        group_schedule=group_schedule,
        model_profile=model_profile,
        enable_tools=enable_tools,
        max_tokens=max_tokens,
    )
    return score_record(pred, item)


def summarize_records(
    label: str,
    records: list[dict],
    model_profile: ModelProfile | str | None = None,
) -> None:
    total = len(records)
    # 仅将外部 api_error 移出有效完成分母；本地代码 Bug (local_error) 留在分母计失败并单列报警
    api_error_cases = sum(1 for r in records if r.get("status") == "api_error")
    local_error_cases = sum(1 for r in records if r.get("status") == "local_error")
    completed_records = [r for r in records if r.get("status") != "api_error"]
    completed = len(completed_records)
    tool_applicable = [r for r in completed_records if r.get("enable_tools", True)]
    tool_denom = len(tool_applicable)
    matched = sum(1 for r in tool_applicable if r.get("tool_match") is True)
    no_extra_type_matched = sum(
        1 for r in tool_applicable if r.get("tool_match") is True and not r.get("extra_tools")
    )
    ok_matched = sum(
        1 for r in tool_applicable if r.get("status") == "ok" and r.get("tool_match") is True
    )
    non_ok_matched = matched - ok_matched
    requested_models = sorted(
        {r.get("requested_model") for r in records if r.get("requested_model")}
    )
    models = sorted({m for r in records for m in (r.get("models_seen") or [])})
    reasoning_modes = sorted(
        {
            (
                f"{cfg.get('mode', 'unknown')}({cfg.get('config')})"
                if cfg.get("config") is not None
                else cfg.get("mode", "unknown")
            )
            for r in records
            for cfg in [r.get("requested_reasoning_config")]
            if isinstance(cfg, dict)
        }
    )
    total_latency = sum(r.get("latency_ms", 0) for r in completed_records)
    avg_ms = round(total_latency / completed) if completed else 0
    total_calls = sum(r.get("call_count", 0) for r in completed_records)
    missing_cases = sum(1 for r in completed_records if r.get("missing_tools"))
    forbidden_cases = sum(1 for r in completed_records if r.get("forbidden_called"))
    over_called_cases = sum(1 for r in completed_records if r.get("over_called_tools"))
    extra_cases = sum(1 for r in completed_records if r.get("extra_tools"))
    redundant_check_smiles_calls = sum(
        1
        for r in completed_records
        if "check_smiles" not in (r.get("expected_tools") or [])
        for s in (r.get("steps") or [])
        if s.get("tool") == "check_smiles"
    )
    max_steps_cases = sum(1 for r in records if r.get("status") == "max_steps_reached")
    abnormal_stop_cases = sum(
        1
        for r in records
        if r.get("status") not in ("ok", "api_error", "local_error", "max_steps_reached")
    )
    reasoning_cases = sum(1 for r in completed_records if r.get("has_reasoning"))

    # Token 统计：usage_missing 或 usage is None 的样本严禁按 0 混入均值
    valid_usage_records = [
        r["usage"]
        for r in completed_records
        if isinstance(r.get("usage"), dict) and not r["usage"].get("usage_missing")
    ]
    usage_missing_cases = completed - len(valid_usage_records)
    if valid_usage_records:
        sum_prompt = sum(u.get("prompt_tokens", 0) for u in valid_usage_records)
        sum_comp = sum(u.get("completion_tokens", 0) for u in valid_usage_records)
        sum_reason = sum(u.get("reasoning_tokens", 0) for u in valid_usage_records)
        avg_prompt = round(sum_prompt / len(valid_usage_records))
        avg_comp = round(sum_comp / len(valid_usage_records))
        avg_reason = round(sum_reason / len(valid_usage_records))
        token_summary = (
            f"有效 usage 题数: {len(valid_usage_records)}/{completed} (缺报: {usage_missing_cases}) | "
            f"总/均 prompt={sum_prompt}/{avg_prompt}, completion={sum_comp}/{avg_comp}, "
            f"reasoning={sum_reason}/{avg_reason}"
        )
    else:
        token_summary = f"有效 usage 题数: 0/{completed} (缺报: {usage_missing_cases})"

    by_cat: dict[str, list[int]] = {}
    for r in tool_applicable:
        cat = r.get("category") or "unknown"
        pair = by_cat.setdefault(cat, [0, 0])
        pair[1] += 1
        if r.get("tool_match") is True:
            pair[0] += 1
    cat_summary = ", ".join(f"{cat}: {ok}/{tot}" for cat, (ok, tot) in sorted(by_cat.items()))

    by_source: dict[str, list[int]] = {}
    for r in tool_applicable:
        src = r.get("source_file")
        if src:
            tri = by_source.setdefault(src, [0, 0, 0])
            tri[2] += 1
            if r.get("tool_match") is True:
                tri[0] += 1
                if not r.get("extra_tools"):
                    tri[1] += 1
    source_summary = ", ".join(
        f"{src}: match={ok}/{tot} (无额外类={no_extra}/{tot})"
        for src, (ok, no_extra, tot) in sorted(by_source.items())
    )

    unmatched = [
        (
            r.get("id"),
            r.get("status"),
            r.get("missing_tools", []),
            r.get("forbidden_called", []),
            r.get("over_called_tools", {}),
        )
        for r in records
        if r.get("enable_tools", True) and r.get("tool_match") is not True
    ]

    # 确定性事实核验与四层错误汇总
    fact_checked = [
        r for r in completed_records if isinstance(r.get("fact_check"), dict) and r["fact_check"].get("checked")
    ]
    fact_passed = sum(1 for r in fact_checked if r["fact_check"].get("passed") is True)
    faithfulness_warn_cases = sum(
        1
        for r in completed_records
        if isinstance(r.get("fact_check"), dict) and r["fact_check"].get("faithfulness_warnings")
    )
    layer_counts = {"tool_error": 0, "boundary_error": 0, "routing_error": 0, "interpretation_error": 0}
    has_layers = False
    for r in completed_records:
        layers = r.get("error_layers")
        if isinstance(layers, dict):
            has_layers = True
            for k in layer_counts:
                if layers.get(k):
                    layer_counts[k] += 1

    print(f"\n========== {label} ==========")
    print(
        f"请求模型: {requested_models} | 实际模型: {models} | "
        f"思考配置模式: {reasoning_modes}"
    )
    if tool_denom > 0:
        ci = wilson_ci(matched, tool_denom)
        ci_txt = f" [Wilson 95% CI: {ci['ci_low']*100:.1f}%–{ci['ci_high']*100:.1f}%]"
        print(
            f"总题数: {total} | 有效完成(仅剔外部api_error): {completed}/{total} | "
            f"工具完全匹配(有效题): {matched}/{tool_denom} "
            f"(其中 status=ok: {ok_matched}, 非ok匹配: {non_ok_matched}){ci_txt} | "
            f"无额外工具类匹配: {no_extra_type_matched}/{tool_denom} | 平均耗时: {avg_ms} ms"
        )
    else:
        print(
            f"总题数: {total} | 有效完成(仅剔外部api_error): {completed}/{total} | "
            f"工具匹配: N/A (无工具对照模式) | 平均耗时: {avg_ms} ms"
        )
    print(
        f"总调用次数: {total_calls} | 必调漏调题数: {missing_cases} | "
        f"禁调踩雷题数: {forbidden_cases} | 单工具超限题数: {over_called_cases} | "
        f"额外工具类题数: {extra_cases} | 冗余 check_smiles 次数: {redundant_check_smiles_calls}"
    )
    print(
        f"外部 API 报错: {api_error_cases} | 本地代码异常: {local_error_cases} | "
        f"触及步数上限: {max_steps_cases} | 异常结束: {abnormal_stop_cases} | "
        f"触发隐式思考题数: {reasoning_cases}"
    )
    print(f"Token 汇总: {token_summary}")
    if fact_checked or faithfulness_warn_cases:
        if fact_checked:
            fci = wilson_ci(fact_passed, len(fact_checked))
            fci_txt = f" [Wilson 95% CI: {fci['ci_low']*100:.1f}%–{fci['ci_high']*100:.1f}%]"
        else:
            fci_txt = ""
        print(
            f"确定性事实核验: {fact_passed}/{len(fact_checked)}{fci_txt} | "
            f"过程忠实度预警题数: {faithfulness_warn_cases}"
        )
    if has_layers:
        recovered_total = sum(
            (r.get("error_layers") or {}).get("recovered_tool_errors", 0)
            for r in completed_records
        )
        print(
            f"四层错误归因(有效题): tool={layer_counts['tool_error']} (已恢复瞬时故障={recovered_total}), "
            f"boundary={layer_counts['boundary_error']}, "
            f"routing={layer_counts['routing_error']}, "
            f"interpretation={layer_counts['interpretation_error']}"
        )

    has_dual = any("strict_delivery_pass" in r for r in completed_records)
    if has_dual:
        strict_pass_cnt = sum(1 for r in completed_records if r.get("strict_delivery_pass") is True)
        strict_fail_cnt = sum(1 for r in completed_records if r.get("strict_delivery_pass") is False)
        strict_pending_cnt = sum(1 for r in completed_records if r.get("strict_delivery_pass") is None)
        loose_pass_cnt = sum(1 for r in completed_records if r.get("loose_chem_pass") is True)
        loose_pending_cnt = sum(1 for r in completed_records if r.get("loose_chem_pass") is None)
        if strict_pending_cnt == 0 and completed > 0:
            sci = wilson_ci(strict_pass_cnt, completed)
            sci_txt = f" [Wilson 95% CI: {sci['ci_low']*100:.1f}%–{sci['ci_high']*100:.1f}%]"
        else:
            sci_txt = f" (待人工/裁判审阅: {strict_pending_cnt}, Tier1已否决: {strict_fail_cnt})"
        print(
            f"硬门禁双分制(有效题): 严审交付分={strict_pass_cnt}/{completed}{sci_txt} | "
            f"宽松化学分={loose_pass_cnt}/{completed} (待审={loose_pending_cnt})"
        )

    if model_profile is not None:
        resolved_prof = resolve_model_profile(model_profile)
        cost_info = summarize_cost_per_passed(
            records,
            profile=resolved_prof,
            pass_key="strict_delivery_pass",
        )
        print(
            f"成本汇总({resolved_prof.profile_id}): "
            f"total={cost_info['total_cost']} {cost_info['currency'] or ''} | "
            f"cost_per_strict_passed={cost_info['cost_per_passed_task']} "
            f"(待审={cost_info['pending_review_count']}, 缺报usage={cost_info['usage_missing_count']})"
        )
    if source_summary:
        print(f"按来源分账(有效题): {source_summary}")
    if cat_summary:
        print(f"按类别工具匹配(有效题): {cat_summary}")
    print("工具未匹配清单:", unmatched)


def run_holdout_inference(
    questions_path: str = "benchmark/chem_bench_holdout_v1_questions.jsonl",
    pred_out_path: str = "logs/holdout_v1_preds.jsonl",
    system_prompt: str | None = None,
    group: str = "holdout",
    max_steps: int = 12,
    max_retries: int = 0,
    reasoning_config: dict | None = None,
    tools: list[dict] | None = None,
    tools_version: str | None = None,
    prompt_version: str | None = None,
    expected_model: str | None = None,
    model_profile: ModelProfile | str | None = None,
    enable_tools: bool = True,
    max_tokens: int | None = None,
    pubchem_snapshot_path: str | None = None,
    pubchem_snapshot_mode: str = "off",
) -> list[dict]:
    """仅加载题面文件执行推理并原子落盘（输出不含答案键，适合封存轨迹）。"""
    if model_profile is not None:
        resolve_model_profile(model_profile)
    else:
        _check_locked_model_env(expected_model=expected_model)
    items = load_benchmark(questions_path)
    out_file = Path(pred_out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    active_prompt = system_prompt if system_prompt is not None else SYSTEM_PROMPT

    preds = []
    created_files: list[Path] = []
    try:
        with ExitStack() as stack:
            if pubchem_snapshot_path is not None and pubchem_snapshot_mode != "off":
                stack.enter_context(pubchem_snapshot(pubchem_snapshot_path, mode=pubchem_snapshot_mode))
            f = stack.enter_context(open(out_file, "x", encoding="utf-8"))
            created_files.append(out_file)
            for i, item in enumerate(items, start=1):
                print(f"\n=== [Holdout {i}/{len(items)}] {item['id']} ===")
                pred = run_inference_one(
                    item,
                    active_prompt,
                    group=group,
                    max_steps=max_steps,
                    max_retries=max_retries,
                    reasoning_config=reasoning_config,
                    tools=tools,
                    tools_version=tools_version,
                    prompt_version=prompt_version,
                    model_profile=model_profile,
                    enable_tools=enable_tools,
                    max_tokens=max_tokens,
                )
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                f.flush()
                preds.append(pred)
    except PubChemSnapshotMissError:
        _cleanup_created_files(created_files, remove_non_empty=True)
        raise
    except BaseException:
        _cleanup_created_files(created_files, remove_non_empty=False)
        raise

    print(f"纯推理轨迹已保存至: {out_file}（共 {len(preds)} 题，不含答案键）")
    return preds


def run_holdout_matrix_inference(
    questions_path: str = "benchmark/chem_bench_holdout_v1_questions.jsonl",
    configs: list[dict] | tuple[dict, ...] = (DEV_2X2_CONFIGS[0], DEV_2X2_CONFIGS[3]),
    tag: str = "holdout_v1_retest",
    out_dir: str = "logs",
    max_steps: int = 12,
    max_retries: int = 0,
    reasoning_config: dict | None = DEFAULT_DEEPSEEK_FLASH_REASONING_CONFIG,
    run_id: str | None = None,
    expected_model: str | None = "deepseek-flash",
    order_mode: str = "latin_rotate",
    pubchem_snapshot_path: str | None = None,
    pubchem_snapshot_mode: str = "off",
) -> dict[str, Path]:
    """仅读取 Holdout 题面文件，按平衡拉丁方轮换同日对比多组配置（含 No-Tool / 多模型）并原子落盘纯推理轨迹。"""
    if not configs:
        raise ValueError("configs 不能为空")
    _validate_matrix_configs(configs, expected_model=expected_model)
    if order_mode not in {"latin_rotate", "fixed"}:
        raise ValueError(f"不支持的 order_mode={order_mode!r}，仅支持 'latin_rotate' 或 'fixed'")
    group_names = [c["group"] for c in configs]
    if len(group_names) != len(set(group_names)):
        raise ValueError(f"configs 中存在重复 group 名: {group_names}")

    items = load_benchmark(questions_path)
    rid = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path(out_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    out_paths = {c["group"]: base_dir / f"{tag}_{rid}_{c['group']}_preds.jsonl" for c in configs}
    existing_paths = [str(p) for p in out_paths.values() if p.exists()]
    if existing_paths:
        raise FileExistsError(f"目标纯推理文件已存在，拒绝覆盖且未创建任何新文件: {existing_paths}")

    created_files: list[Path] = []
    try:
        with ExitStack() as stack:
            if pubchem_snapshot_path is not None and pubchem_snapshot_mode != "off":
                stack.enter_context(pubchem_snapshot(pubchem_snapshot_path, mode=pubchem_snapshot_mode))
            handles = {}
            for c in configs:
                p = out_paths[c["group"]]
                handles[c["group"]] = stack.enter_context(open(p, "x", encoding="utf-8"))
                created_files.append(p)
            n_groups = len(configs)
            for i, item in enumerate(items, start=1):
                if order_mode == "latin_rotate":
                    offset = (i - 1) % n_groups
                    round_configs = list(configs[offset:]) + list(configs[:offset])
                else:
                    round_configs = list(configs)
                schedule = [c["group"] for c in round_configs]

                for pos, c in enumerate(round_configs, start=1):
                    grp = c["group"]
                    cfg_reasoning = c["reasoning_config"] if "reasoning_config" in c else (
                        None if c.get("model_profile") is not None else reasoning_config
                    )
                    print(f"\n=== [Holdout {i}/{len(items)}] {item['id']} | {grp} (顺位 {pos}/{n_groups}) ===")
                    pred = run_inference_one(
                        item,
                        system_prompt=c.get("system_prompt"),
                        group=grp,
                        max_steps=max_steps,
                        max_retries=max_retries,
                        reasoning_config=cfg_reasoning,
                        tools=c.get("tools"),
                        tools_version=c.get("tools_version"),
                        prompt_version=c.get("prompt_version"),
                        execution_order=pos,
                        group_schedule=schedule,
                        model_profile=c.get("model_profile"),
                        enable_tools=c.get("enable_tools", True),
                        max_tokens=c.get("max_tokens"),
                    )
                    handles[grp].write(json.dumps(pred, ensure_ascii=False) + "\n")
                    handles[grp].flush()
    except PubChemSnapshotMissError:
        _cleanup_created_files(created_files, remove_non_empty=True)
        raise
    except BaseException:
        _cleanup_created_files(created_files, remove_non_empty=False)
        raise

    for grp, p in out_paths.items():
        print(f"{grp} 纯推理轨迹已保存至: {p}（共 {len(items)} 题，不含答案键）")
    return out_paths


def score_predictions(
    pred_path: str,
    answers_path: str = "benchmark/chem_bench_holdout_v1_answers.jsonl",
    scored_out_path: str | None = None,
    label: str = "Holdout 离线评分",
) -> list[dict]:
    """离线按 ID 关联纯推理轨迹与独立答案键，输出评分汇总（不触网、不消耗 API）。"""
    if scored_out_path is not None:
        out_parts = [p.lower() for p in Path(scored_out_path).parts]
        if "logs" in out_parts:
            raise ValueError(
                f"禁止将含答案键的 Holdout 评分结果写入 logs/（收到: {scored_out_path}）；"
                "请改为独立封存目录（如 sealed_eval/）。"
            )

    preds = load_benchmark(pred_path)
    answers = load_benchmark(answers_path)

    answer_map = {}
    for ans in answers:
        aid = ans["id"]
        if aid in answer_map:
            raise ValueError(f"答案键中存在重复 ID: {aid}")
        answer_map[aid] = ans

    pred_ids = [p["id"] for p in preds]
    if len(pred_ids) != len(set(pred_ids)):
        raise ValueError("推理记录中存在重复 ID")

    missing_in_answers = sorted(set(pred_ids) - set(answer_map.keys()))
    missing_in_preds = sorted(set(answer_map.keys()) - set(pred_ids))
    if missing_in_answers or missing_in_preds:
        raise ValueError(
            f"推理记录与答案键 ID 集合不一致：答案缺失={missing_in_answers}，推理缺失={missing_in_preds}"
        )

    scored = [score_record(pred, answer_map[pred["id"]]) for pred in preds]

    if scored_out_path is not None:
        out_file = Path(scored_out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "x", encoding="utf-8") as f:
            for rec in scored:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
        print(f"离线评分报告已保存至: {out_file}")

    summarize_records(label, scored)
    return scored


def run_eval(
    bench_path: str = "benchmark/chem_bench_v1.jsonl",
    out_path: str = "logs/eval_v1_latest.jsonl",
    system_prompt: str | None = None,
    max_steps: int = 12,
    max_retries: int = 0,
    reasoning_config: dict | None = None,
    tools: list[dict] | None = None,
    tools_version: str | None = None,
    prompt_version: str | None = None,
    model_profile: ModelProfile | str | None = None,
    enable_tools: bool = True,
    max_tokens: int | None = None,
    pubchem_snapshot_path: str | None = None,
    pubchem_snapshot_mode: str = "off",
) -> None:
    if model_profile is not None:
        resolve_model_profile(model_profile)
    else:
        _check_locked_model_env()
    items = load_benchmark(bench_path)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    active_prompt = system_prompt if system_prompt is not None else SYSTEM_PROMPT
    records = []
    created_files: list[Path] = []
    # "x" 独占创建：文件已存在会直接抛 FileExistsError，原子防覆盖
    try:
        with ExitStack() as stack:
            if pubchem_snapshot_path is not None and pubchem_snapshot_mode != "off":
                stack.enter_context(pubchem_snapshot(pubchem_snapshot_path, mode=pubchem_snapshot_mode))
            f = stack.enter_context(open(out_file, "x", encoding="utf-8"))
            created_files.append(out_file)
            for i, item in enumerate(items, start=1):
                print(f"\n=== [{i}/{len(items)}] {item['id']} ===")
                record = eval_one(
                    item,
                    active_prompt,
                    max_steps=max_steps,
                    max_retries=max_retries,
                    reasoning_config=reasoning_config,
                    tools=tools,
                    tools_version=tools_version,
                    prompt_version=prompt_version,
                    model_profile=model_profile,
                    enable_tools=enable_tools,
                    max_tokens=max_tokens,
                )
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                records.append(record)
    except PubChemSnapshotMissError:
        _cleanup_created_files(created_files, remove_non_empty=True)
        raise
    except BaseException:
        _cleanup_created_files(created_files, remove_non_empty=False)
        raise

    summarize_records("评测汇总", records, model_profile=model_profile)
    print(f"详细报告已保存至: {out_file}")


def run_ab_eval(
    bench_path: str = "benchmark/chem_bench_v1.jsonl",
    tag: str = "v1_main",
    max_steps: int = 12,
) -> None:
    _check_locked_model_env()
    items = load_benchmark(bench_path)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path("logs").mkdir(parents=True, exist_ok=True)
    out_a = Path(f"logs/eval_{tag}_{run_id}_v1.jsonl")
    out_b = Path(f"logs/eval_{tag}_{run_id}_v2.jsonl")
    records_a = []
    records_b = []

    with open(out_a, "x", encoding="utf-8") as fa, open(out_b, "x", encoding="utf-8") as fb:
        for i, item in enumerate(items, start=1):
            print(f"\n=== [{i}/{len(items)}] {item['id']} | A_v1 ===")
            rec_a = eval_one(item, SYSTEM_PROMPT_V1, "A_v1", max_steps=max_steps)
            fa.write(json.dumps(rec_a, ensure_ascii=False) + "\n")
            fa.flush()
            records_a.append(rec_a)

            print(f"=== [{i}/{len(items)}] {item['id']} | B_v2 ===")
            rec_b = eval_one(item, SYSTEM_PROMPT_V2, "B_v2", max_steps=max_steps)
            fb.write(json.dumps(rec_b, ensure_ascii=False) + "\n")
            fb.flush()
            records_b.append(rec_b)

    summarize_records("A组 (V1 旧Prompt)", records_a)
    summarize_records("B组 (V2 新Prompt)", records_b)
    print(f"A组详细报告: {out_a}")
    print(f"B组详细报告: {out_b}")


def run_matrix_eval(
    bench_paths: list[str] | tuple[str, ...] = DEV_BENCHMARK_PATHS,
    configs: list[dict] | tuple[dict, ...] = DEV_2X2_CONFIGS,
    tag: str = "dev25_2x2",
    out_dir: str = "logs",
    max_steps: int = 12,
    max_retries: int = 0,
    reasoning_config: dict | None = DEFAULT_DEEPSEEK_FLASH_REASONING_CONFIG,
    run_id: str | None = None,
    expected_model: str | None = "deepseek-flash",
    order_mode: str = "latin_rotate",
    pubchem_snapshot_path: str | None = None,
    pubchem_snapshot_mode: str = "off",
) -> dict[str, list[dict]]:
    """同日逐题平衡轮换跑多组正交消融（含 No-Tool / 多模型），每组独立原子落盘并实时 flush。"""
    if not configs:
        raise ValueError("configs 不能为空")
    _validate_matrix_configs(configs, expected_model=expected_model)
    if order_mode not in {"latin_rotate", "fixed"}:
        raise ValueError(f"不支持的 order_mode={order_mode!r}，仅支持 'latin_rotate' 或 'fixed'")
    group_names = [c["group"] for c in configs]
    if len(group_names) != len(set(group_names)):
        raise ValueError(f"configs 中存在重复 group 名: {group_names}")

    items = load_benchmarks(bench_paths)
    # 开跑前先全量校验答案键，避免花完前面题目的 API 钱才触发 KeyError
    for item in items:
        missing_keys = [k for k in REQUIRED_ANSWER_KEYS if k not in item]
        if missing_keys:
            raise KeyError(
                f"题目 {item.get('id', '<unknown>')} 缺少答案键字段 {missing_keys}；"
                "run_matrix_eval 仅用于题面/答案合一的 Dev 消融集，Holdout 请用 run_holdout_inference()。"
            )

    rid = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path(out_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    out_paths = {c["group"]: base_dir / f"eval_{tag}_{rid}_{c['group']}.jsonl" for c in configs}
    existing_paths = [str(p) for p in out_paths.values() if p.exists()]
    if existing_paths:
        raise FileExistsError(f"目标输出文件已存在，拒绝覆盖且未创建任何新文件: {existing_paths}")
    results_by_group: dict[str, list[dict]] = {c["group"]: [] for c in configs}

    created_files: list[Path] = []
    try:
        with ExitStack() as stack:
            if pubchem_snapshot_path is not None and pubchem_snapshot_mode != "off":
                stack.enter_context(pubchem_snapshot(pubchem_snapshot_path, mode=pubchem_snapshot_mode))
            handles = {}
            for c in configs:
                p = out_paths[c["group"]]
                handles[c["group"]] = stack.enter_context(open(p, "x", encoding="utf-8"))
                created_files.append(p)
            n_groups = len(configs)
            for i, item in enumerate(items, start=1):
                if order_mode == "latin_rotate":
                    offset = (i - 1) % n_groups
                    round_configs = list(configs[offset:]) + list(configs[:offset])
                else:
                    round_configs = list(configs)
                schedule = [c["group"] for c in round_configs]

                for pos, c in enumerate(round_configs, start=1):
                    grp = c["group"]
                    cfg_reasoning = c["reasoning_config"] if "reasoning_config" in c else (
                        None if c.get("model_profile") is not None else reasoning_config
                    )
                    print(f"\n=== [{i}/{len(items)}] {item['id']} | {grp} (顺位 {pos}/{n_groups}) ===")
                    rec = eval_one(
                        item,
                        system_prompt=c.get("system_prompt"),
                        group=grp,
                        max_steps=max_steps,
                        max_retries=max_retries,
                        reasoning_config=cfg_reasoning,
                        tools=c.get("tools"),
                        tools_version=c.get("tools_version"),
                        prompt_version=c.get("prompt_version"),
                        execution_order=pos,
                        group_schedule=schedule,
                        model_profile=c.get("model_profile"),
                        enable_tools=c.get("enable_tools", True),
                        max_tokens=c.get("max_tokens"),
                    )
                    handles[grp].write(json.dumps(rec, ensure_ascii=False) + "\n")
                    handles[grp].flush()
                    results_by_group[grp].append(rec)
    except PubChemSnapshotMissError:
        _cleanup_created_files(created_files, remove_non_empty=True)
        raise
    except BaseException:
        _cleanup_created_files(created_files, remove_non_empty=False)
        raise

    for c in configs:
        grp = c["group"]
        summarize_records(
            c.get("label", grp),
            results_by_group[grp],
            model_profile=c.get("model_profile"),
        )
        print(f"{grp} 详细报告: {out_paths[grp]}")

    return results_by_group


if __name__ == "__main__":
    run_eval()
