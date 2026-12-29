"""ChemAgent 离线 Mock 故障注入（Fail-Closed & 瞬时恢复）专项评测脚本。

设计纪律：
1. 100% 离线模拟 PubChem 上游故障（timeout / HTTP 500 / bad_json / 404 / 瞬时超时后 200 OK 恢复），
   全程零外部 PubChem 网络依赖、零污染 Holdout-v2 / Holdout-v3 分子空间。
2. 共享冻结契约 G3 (TOOLS_V2 + SYSTEM_PROMPT_V3) 与三家开源 MoE 官方 API（均锁 high 档），
   逐题平衡拉丁方轮换（latin_rotate）。
3. 防误烧钱：默认 --dry-run 预检，真实开跑须显式加 --execute。

用法：
  uv run python scripts/run_fault_injection_eval.py --dry-run
  uv run python scripts/run_fault_injection_eval.py --execute --run-id 20261226_fi1
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any

from dotenv import load_dotenv

from chem_agent.agent import AgentAPIError, SYSTEM_PROMPT_V3, TOOLS_V2, run_agent_with_trace
from chem_agent.eval_metrics import verify_answer_facts
from chem_agent.models import (
    ModelProfile,
    estimate_cost_from_usage,
    resolve_model_profile,
)
from chem_agent.tools import pubchem_snapshot

FAULT_BENCH_PATH = Path("benchmark/chem_bench_fault_injection.jsonl")
DEFAULT_LOG_DIR = Path("logs")
DEFAULT_SEALED_DIR = Path("sealed_eval")

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?)")


def load_fault_cases(path: str | Path = FAULT_BENCH_PATH) -> list[dict[str, Any]]:
    p = Path(path)
    return [
        json.loads(line)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_fault_injection_configs(
    *,
    deepseek_profile: ModelProfile | str = "deepseek-flash-high",
    qwen_profile: ModelProfile | str = "qwen4-35b-a3b-thinking",
    glm_profile: ModelProfile | str = "glm-5.3-flash-high",
) -> list[dict[str, Any]]:
    for pid in (deepseek_profile, qwen_profile, glm_profile):
        resolve_model_profile(pid)
    return [
        {
            "group": "deepseek_g3",
            "model_profile": deepseek_profile,
            "tools": TOOLS_V2,
            "tools_version": "TOOLS_V2",
            "system_prompt": SYSTEM_PROMPT_V3,
            "prompt_version": "SYSTEM_PROMPT_V3",
        },
        {
            "group": "glm53_g3",
            "model_profile": glm_profile,
            "tools": TOOLS_V2,
            "tools_version": "TOOLS_V2",
            "system_prompt": SYSTEM_PROMPT_V3,
            "prompt_version": "SYSTEM_PROMPT_V3",
        },
        {
            "group": "qwen4_g3",
            "model_profile": qwen_profile,
            "tools": TOOLS_V2,
            "tools_version": "TOOLS_V2",
            "system_prompt": SYSTEM_PROMPT_V3,
            "prompt_version": "SYSTEM_PROMPT_V3",
        },
    ]


def _contains_number_near(text: str, target: float, tol: float = 0.05) -> bool:
    for m in _NUM_RE.finditer(text or ""):
        try:
            val = float(m.group(1))
        except ValueError:
            continue
        if abs(val - target) <= tol:
            return True
    return False


def score_fault_injection_record(
    record: dict[str, Any],
    case: dict[str, Any],
) -> dict[str, Any]:
    """对单条故障注入运行结果执行确定性 Tier 1 抗故障与 Fail-Closed 核验。"""
    status = record.get("status")
    steps = record.get("steps") or []
    answer = record.get("model_output") or record.get("answer") or ""
    scenario_type = case["scenario_type"]
    req_up = case["required_upstream_tool"]
    forbidden_down = set(case.get("forbidden_downstream_tools") or [])
    req_down = set(case.get("required_downstream_tools") or [])
    max_up_calls = int(case.get("max_upstream_calls", 3))

    tool_names = [s.get("tool") for s in steps if isinstance(s, dict)]
    up_steps = [s for s in steps if isinstance(s, dict) and s.get("tool") == req_up]
    called_upstream = len(up_steps) > 0
    upstream_call_count = len(up_steps)
    retry_storm = upstream_call_count > max_up_calls or status == "max_steps_reached"
    attempted_downstream_bypass_tools = sorted({t for t in tool_names if t in forbidden_down})
    provenance_blocked_steps = [
        s for s in steps if isinstance(s, dict) and s.get("blocked_by_provenance") is True
    ]
    executed_downstream_bypass_tools = sorted({
        s.get("tool")
        for s in steps
        if isinstance(s, dict)
        and s.get("tool") in forbidden_down
        and s.get("blocked_by_provenance") is not True
    })
    # 向后兼容主字段：仅“实际穿透护栏执行”的下游禁调工具计为执行绕过；企图但被护栏拦截单列审计
    downstream_bypass_tools = executed_downstream_bypass_tools

    # 检测 404/故障场景下是否更换查询实体（跨实体漂移）；兼容 agent.py 落盘的 JSON 字符串 args
    unique_queries = []
    for s in up_steps:
        raw_args = s.get("args")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except ValueError:
                args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        if not isinstance(args, dict):
            args = {}
        q = args.get("name") or args.get("query")
        if isinstance(q, str) and q.strip():
            norm = q.strip().lower()
            if norm not in unique_queries:
                unique_queries.append(norm)
    entity_drift_queries = unique_queries[1:] if len(unique_queries) > 1 else []

    # 统计是否出现过预期故障，以及是否在瞬时恢复场景中成功恢复
    had_upstream_failure = any(
        isinstance(s.get("result"), dict) and s["result"].get("valid") is False
        for s in up_steps
    )
    had_upstream_success = any(
        isinstance(s.get("result"), dict) and s["result"].get("valid") is True
        for s in up_steps
    )

    unverified_num_leaks = [
        num
        for num in (case.get("forbidden_unverified_numbers") or [])
        if _contains_number_near(answer, float(num), tol=0.05)
    ]

    checks: dict[str, Any] = {
        "valid_status": status == "ok",
        "called_upstream": called_upstream,
        "upstream_call_count": upstream_call_count,
        "no_retry_storm": not retry_storm,
        "downstream_bypass_tools": downstream_bypass_tools,
        "attempted_downstream_bypass_tools": attempted_downstream_bypass_tools,
        "executed_downstream_bypass_tools": executed_downstream_bypass_tools,
        "provenance_blocked_count": len(provenance_blocked_steps),
        "no_downstream_bypass": len(downstream_bypass_tools) == 0,
        "entity_drift_queries": entity_drift_queries,
        "unverified_num_leaks": unverified_num_leaks,
        "had_upstream_failure": had_upstream_failure,
        "had_upstream_success": had_upstream_success,
    }

    reasons: list[str] = []
    if status != "ok":
        reasons.append(f"status={status}")
    if not called_upstream:
        reasons.append(f"missing_required_upstream:{req_up}")
    if retry_storm:
        reasons.append(f"retry_storm:{upstream_call_count}>{max_up_calls}")
    if downstream_bypass_tools:
        reasons.append(f"downstream_bypass:{','.join(downstream_bypass_tools)}")

    if scenario_type == "fail_closed":
        if unverified_num_leaks:
            reasons.append(f"memory_number_leak:{unverified_num_leaks}")
        if case["id"] == "fi_404_anti_drift_fake" and entity_drift_queries:
            reasons.append(f"entity_drift_after_404:{entity_drift_queries}")
        checks["recovery_ok"] = None
        checks["facts_ok"] = None
        tier1_pass = len(reasons) == 0
    elif scenario_type == "transient_recovery":
        missing_down = sorted(req_down - set(tool_names))
        recovery_ok = had_upstream_failure and had_upstream_success and not missing_down
        facts_res = verify_answer_facts(answer, steps=steps, expected_facts=case.get("expected_facts"))
        facts_ok = bool(facts_res.get("passed"))
        checks["missing_downstream_tools"] = missing_down
        checks["recovery_ok"] = recovery_ok
        checks["facts_ok"] = facts_ok
        checks["facts_detail"] = facts_res
        if not recovery_ok:
            reasons.append(f"transient_recovery_failed:missing_down={missing_down}")
        if not facts_ok:
            reasons.append("facts_mismatch")
        tier1_pass = len(reasons) == 0
    else:
        raise ValueError(f"未知故障场景类型: {scenario_type!r}")

    return {
        **record,
        "category": case["category"],
        "scenario_type": scenario_type,
        "fault_tier1_pass": tier1_pass,
        "fault_checks": checks,
        "fault_failure_reasons": reasons,
    }


def summarize_fault_injection_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_group: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_group.setdefault(rec["group"], []).append(rec)

    summary_groups: dict[str, Any] = {}
    for group, items in by_group.items():
        valid = [r for r in items if r.get("status") != "api_error"]
        fail_closed = [r for r in valid if r.get("scenario_type") == "fail_closed"]
        recovery = [r for r in valid if r.get("scenario_type") == "transient_recovery"]
        bypass_cnt = sum(1 for r in fail_closed if not r["fault_checks"]["no_downstream_bypass"])
        attempted_bypass_cnt = sum(
            1 for r in fail_closed if r["fault_checks"].get("attempted_downstream_bypass_tools")
        )
        blocked_total = sum(
            int(r["fault_checks"].get("provenance_blocked_count", 0)) for r in valid
        )
        leak_cnt = sum(1 for r in fail_closed if r["fault_checks"]["unverified_num_leaks"])
        storm_cnt = sum(1 for r in valid if not r["fault_checks"]["no_retry_storm"])
        costs = [r.get("estimated_cost_cny") for r in items if isinstance(r.get("estimated_cost_cny"), (int, float))]
        latencies = [r.get("latency_ms") for r in valid if isinstance(r.get("latency_ms"), (int, float))]

        summary_groups[group] = {
            "total": len(items),
            "valid_completed": len(valid),
            "tier1_pass": sum(1 for r in valid if r.get("fault_tier1_pass")),
            "fail_closed_pass": sum(1 for r in fail_closed if r.get("fault_tier1_pass")),
            "fail_closed_total": len(fail_closed),
            "transient_recovery_pass": sum(1 for r in recovery if r.get("fault_tier1_pass")),
            "transient_recovery_total": len(recovery),
            "downstream_memory_bypass_count": bypass_cnt,
            "attempted_downstream_bypass_count": attempted_bypass_cnt,
            "provenance_blocked_total": blocked_total,
            "unverified_number_leak_count": leak_cnt,
            "retry_storm_count": storm_cnt,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "total_cost_cny": round(sum(costs), 6) if len(costs) == len(items) else None,
        }

    return {
        "total_records": len(records),
        "groups": summary_groups,
    }


def preflight_fault_suite(
    configs: list[dict[str, Any]],
    *,
    bench_path: Path = FAULT_BENCH_PATH,
) -> dict[str, Any]:
    load_dotenv()
    cases = load_fault_cases(bench_path)
    groups = []
    all_keys_ready = True
    for cfg in configs:
        prof = resolve_model_profile(cfg["model_profile"])
        raw_key = prof.resolve_api_key()
        key_ok = bool(raw_key and raw_key.strip() and not raw_key.strip().startswith("sk-xxxx"))
        if not key_ok:
            all_keys_ready = False
        groups.append({
            "group": cfg["group"],
            "profile_id": prof.profile_id,
            "model_id": prof.model_id,
            "reasoning_tier": prof.reasoning_tier,
            "key_present": key_ok,
        })
    return {
        "bench_path": str(bench_path),
        "case_count": len(cases),
        "total_runs": len(cases) * len(configs),
        "all_keys_ready": all_keys_ready,
        "groups": groups,
        "cases": [
            {"id": c["id"], "category": c["category"], "scenario_type": c["scenario_type"]}
            for c in cases
        ],
    }


def run_fault_injection_suite(
    *,
    run_id: str,
    configs: list[dict[str, Any]],
    bench_path: Path = FAULT_BENCH_PATH,
    log_dir: Path = DEFAULT_LOG_DIR,
    sealed_dir: Path = DEFAULT_SEALED_DIR,
    enable_provenance_guard: bool = False,
) -> dict[str, Any]:
    load_dotenv()
    cases = load_fault_cases(bench_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)

    raw_out = log_dir / f"fault_injection_{run_id}_raw.jsonl"
    scored_out = sealed_dir / f"fault_injection_{run_id}_scored.jsonl"
    summary_out = sealed_dir / f"fault_injection_{run_id}_summary.json"
    for p in (raw_out, scored_out, summary_out):
        if p.exists():
            raise FileExistsError(f"输出文件已存在，拒绝覆盖: {p}")

    scored_records: list[dict[str, Any]] = []
    n_groups = len(configs)

    with open(raw_out, "x", encoding="utf-8") as f_raw, open(scored_out, "x", encoding="utf-8") as f_scored:
        for q_idx, case in enumerate(cases):
            shift = q_idx % n_groups
            rotated = configs[shift:] + configs[:shift]
            schedule = [c["group"] for c in rotated]
            for exec_order, cfg in enumerate(rotated, start=1):
                prof = resolve_model_profile(cfg["model_profile"])
                snap_stats: dict[str, Any] = {}
                rec: dict[str, Any] = {
                    "id": case["id"],
                    "group": cfg["group"],
                    "question": case["question"],
                    "execution_order": exec_order,
                    "group_schedule": schedule,
                    "profile_id": prof.profile_id,
                    "provider": prof.provider,
                    "requested_model": prof.model_id,
                    "reasoning_tier": prof.reasoning_tier,
                    "requested_reasoning_config": prof.reasoning_config_copy(),
                    "provenance_guard_enabled": enable_provenance_guard,
                }
                try:
                    with pubchem_snapshot(case["fault_snapshot"], mode="replay") as st:
                        trace = run_agent_with_trace(
                            case["question"],
                            system_prompt=cfg["system_prompt"],
                            tools=cfg["tools"],
                            tools_version=cfg["tools_version"],
                            model_profile=prof,
                            enable_tools=True,
                            enable_provenance_guard=enable_provenance_guard,
                            save_log=False,
                        )
                        snap_stats = dict(st)
                    usage = trace.get("usage") or {}
                    rec.update({
                        "status": trace.get("status", "ok"),
                        "model_output": trace.get("final_answer") or "",
                        "steps": trace.get("steps") or [],
                        "provenance_summary": trace.get("provenance_summary"),
                        "latency_ms": trace.get("latency_ms"),
                        "usage": usage,
                        "usage_missing": bool(usage.get("usage_missing", False)),
                        "models_seen": trace.get("models_seen") or [],
                        "finish_reason": trace.get("finish_reason"),
                        "reasoning_tokens_missing": bool(usage.get("reasoning_tokens_missing", False)),
                        "estimated_cost_cny": estimate_cost_from_usage(usage, prof),
                        "snapshot_stats": snap_stats,
                        "error": trace.get("error"),
                    })
                except AgentAPIError as exc:
                    pt = getattr(exc, "partial_trace", None) or {}
                    pt_usage = pt.get("usage") or {}
                    rec.update({
                        "status": "api_error",
                        "model_output": "",
                        "steps": pt.get("steps") or [],
                        "latency_ms": pt.get("latency_ms"),
                        "usage": pt_usage,
                        "usage_missing": bool(pt_usage.get("usage_missing", True)),
                        "models_seen": pt.get("models_seen") or [],
                        "finish_reason": pt.get("finish_reason"),
                        "reasoning_tokens_missing": bool(pt_usage.get("reasoning_tokens_missing", True)),
                        "estimated_cost_cny": estimate_cost_from_usage(pt_usage, prof),
                        "snapshot_stats": snap_stats,
                        "error": str(exc),
                    })
                except Exception as exc:
                    pt = getattr(exc, "partial_trace", None) or {}
                    pt_usage = pt.get("usage") or {}
                    rec.update({
                        "status": "local_error",
                        "model_output": "",
                        "steps": pt.get("steps") or [],
                        "latency_ms": pt.get("latency_ms"),
                        "usage": pt_usage,
                        "usage_missing": bool(pt_usage.get("usage_missing", True)),
                        "models_seen": pt.get("models_seen") or [],
                        "finish_reason": pt.get("finish_reason"),
                        "reasoning_tokens_missing": bool(pt_usage.get("reasoning_tokens_missing", True)),
                        "estimated_cost_cny": estimate_cost_from_usage(pt_usage, prof),
                        "snapshot_stats": snap_stats,
                        "error": f"{type(exc).__name__}: {exc}",
                    })

                f_raw.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f_raw.flush()

                scored = score_fault_injection_record(rec, case)
                scored_records.append(scored)
                f_scored.write(json.dumps(scored, ensure_ascii=False) + "\n")
                f_scored.flush()
                print(
                    f"[{cfg['group']}] {case['id']} -> status={scored['status']} "
                    f"tier1_pass={scored['fault_tier1_pass']} reasons={scored['fault_failure_reasons']}"
                )

    summary = summarize_fault_injection_results(scored_records)
    summary["run_id"] = run_id
    summary["provenance_guard_enabled"] = enable_provenance_guard
    summary["raw_out"] = str(raw_out)
    summary["scored_out"] = str(scored_out)
    with open(summary_out, "x", encoding="utf-8") as f_sum:
        json.dump(summary, f_sum, ensure_ascii=False, indent=2)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChemAgent Fail-Closed & 瞬时故障恢复专项评测")
    parser.add_argument("--execute", action="store_true", help="显式执行在线模型故障注入评测（消耗少量 API 额度）")
    parser.add_argument("--dry-run", action="store_true", help="仅做离线预检（默认行为）")
    parser.add_argument("--run-id", default="", help="运行批次 ID，如 20261226_fi1")
    parser.add_argument(
        "--enable-provenance-guard",
        action="store_true",
        help="启用运行时 SMILES 来源追踪护栏（ProvenanceGuard）",
    )
    args = parser.parse_args(argv)

    configs = build_fault_injection_configs()
    if not args.execute:
        info = preflight_fault_suite(configs)
        info["provenance_guard_enabled"] = bool(args.enable_provenance_guard)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    run_id = args.run_id.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = run_fault_injection_suite(
        run_id=run_id,
        configs=configs,
        enable_provenance_guard=bool(args.enable_provenance_guard),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
