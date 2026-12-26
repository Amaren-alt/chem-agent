"""多模型上线前最小协议探针（每个 profile 仅发 2 条非题库轻量请求）。

核验目标（不写 logs/、不打印任何密钥、不触碰 Benchmark/Holdout 题库）：
1. 纯文本非流式请求：确认鉴权、base_url、思考参数透传、response.model 回显、usage 与 reasoning_tokens；
2. 完整 TOOLS_V2（8 工具 + tool_choice="auto"）多步闭环：用非题库示例分子 CO（甲醇）跑本地 RDKit，
   确认多轮 tool_calls + role="tool" 往返不报协议 400、参数 JSON 合法、usage 完整上报。

用法：
  uv run python scripts/probe_models.py --dry-run
  uv run python scripts/probe_models.py --profiles qwen4-35b-a3b-thinking glm-5.3-flash-high
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from dotenv import load_dotenv

from chem_agent.agent import SYSTEM_PROMPT_V3, TOOLS_V2, run_agent_with_trace
from chem_agent.models import estimate_cost_from_usage, resolve_model_profile

DEFAULT_PROBE_PROFILES: tuple[str, ...] = (
    "qwen4-35b-a3b-thinking",
    "glm-5.3-flash-high",
)

PLAIN_PROBE_QUESTION = "请用一句话说明甲醇（CH3OH）的分子式，不要扩展其他内容。"
TOOL_PROBE_QUESTION = "请计算 SMILES CO 的分子量、LogP 和分子式。"


def _summarize_trace(trace: dict[str, Any], profile: Any) -> dict[str, Any]:
    usage = trace.get("usage") or {}
    steps = trace.get("steps") or []
    return {
        "status": trace.get("status"),
        "error_category": trace.get("error_category"),
        "error": trace.get("error"),
        "requested_model": trace.get("requested_model"),
        "models_seen": trace.get("models_seen"),
        "finish_reason": trace.get("finish_reason"),
        "has_reasoning": trace.get("has_reasoning"),
        "usage": usage,
        "estimated_cost": estimate_cost_from_usage(usage, profile),
        "currency": profile.currency,
        "latency_ms": trace.get("latency_ms"),
        "tools_called": [s.get("tool") for s in steps],
        "answer_preview": (trace.get("final_answer") or "")[:160],
    }


def probe_profile(profile_id: str, *, dry_run: bool = False) -> dict[str, Any]:
    """对单个 ModelProfile 执行干跑配置检查，或发起 2 条最小协议实测探针。"""
    load_dotenv()
    profile = resolve_model_profile(profile_id)
    api_key = profile.resolve_api_key()
    key_present = bool(api_key and api_key.strip() and not api_key.strip().startswith("sk-xxxx"))

    report: dict[str, Any] = {
        "profile_id": profile.profile_id,
        "provider": profile.provider,
        "model_id": profile.model_id,
        "api_key_env": profile.api_key_env,
        "key_present": key_present,
        "base_url": profile.resolve_base_url(),
        "reasoning_tier": profile.reasoning_tier,
        "reasoning_config": profile.reasoning_config_copy(),
        "tool_choice": profile.tool_choice,
        "dry_run": dry_run,
        "plain_text": None,
        "tools_v2_roundtrip": None,
        "ok": False,
    }

    if dry_run:
        report["ok"] = key_present
        return report

    if not key_present:
        report["plain_text"] = {"status": "skipped", "error": f"未检测到有效环境变量 {profile.api_key_env}"}
        report["tools_v2_roundtrip"] = {"status": "skipped", "error": f"未检测到有效环境变量 {profile.api_key_env}"}
        return report

    # 探针 1：纯文本 + 非流式思考参数
    try:
        plain_trace = run_agent_with_trace(
            PLAIN_PROBE_QUESTION,
            system_prompt=SYSTEM_PROMPT_V3,
            model_profile=profile,
            enable_tools=False,
            max_steps=1,
            save_log=False,
        )
        report["plain_text"] = _summarize_trace(plain_trace, profile)
    except Exception as exc:
        partial = getattr(exc, "partial_trace", None)
        if isinstance(partial, dict):
            report["plain_text"] = _summarize_trace(partial, profile)
        else:
            report["plain_text"] = {"status": "exception", "error": f"{type(exc).__name__}: {exc}"}

    # 探针 2：完整 TOOLS_V2 8 工具 Schema + tool_choice="auto" + 多步往返
    try:
        tool_trace = run_agent_with_trace(
            TOOL_PROBE_QUESTION,
            system_prompt=SYSTEM_PROMPT_V3,
            model_profile=profile,
            tools=TOOLS_V2,
            tools_version="TOOLS_V2",
            enable_tools=True,
            max_steps=4,
            save_log=False,
        )
        report["tools_v2_roundtrip"] = _summarize_trace(tool_trace, profile)
    except Exception as exc:
        partial = getattr(exc, "partial_trace", None)
        if isinstance(partial, dict):
            report["tools_v2_roundtrip"] = _summarize_trace(partial, profile)
        else:
            report["tools_v2_roundtrip"] = {"status": "exception", "error": f"{type(exc).__name__}: {exc}"}

    p1 = report["plain_text"] or {}
    p2 = report["tools_v2_roundtrip"] or {}
    p1_ok = p1.get("status") == "ok" and not (p1.get("usage") or {}).get("usage_missing", True)
    p2_ok = (
        p2.get("status") == "ok"
        and "calc_mol_props" in (p2.get("tools_called") or [])
        and not (p2.get("usage") or {}).get("usage_missing", True)
    )
    report["ok"] = bool(p1_ok and p2_ok)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChemAgent 多模型上线前最小协议探针（每家 2 条非题库请求）")
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=list(DEFAULT_PROBE_PROFILES),
        help="要探测的内置 ModelProfile ID 列表",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅检查配置与环境变量是否就绪，不发起任何网络请求",
    )
    args = parser.parse_args(argv)

    results = [probe_profile(pid, dry_run=args.dry_run) for pid in args.profiles]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(item["ok"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
