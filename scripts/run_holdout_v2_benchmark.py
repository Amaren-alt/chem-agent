"""Holdout-v2（30 题终审盲测集）多模型横评入口脚本。

设计纪律（对齐 benchmark/RUBRIC.md 评测规范）：
1. 严格题/答分离：推理阶段只读 benchmark/chem_bench_holdout_v2_questions.jsonl，
   纯推理轨迹落盘 logs/；离线评分 join answers 后仅落盘 sealed_eval/（严禁写入 logs/）。
2. 平衡拉丁方轮换（latin_rotate）：同日逐题轮换 4 组顺位，抵消时间漂移与缓存预热顺位偏差。
3. 不可变冻结快照保护：启动前将冻结基准 benchmark/snapshots/holdout_v2_pubchem_snapshot.json
   复制为本次运行专属副本 logs/<tag>_<run_id>_pubchem_snapshot.json；默认在副本上运行
   record_or_replay，既保证 53 条预录核心查询 0 外网零漂移命中，又避免某模型使用未预料同义词时
   整轮中断浪费已付 API 费用，并在结束时如实披露额外补录条数。
4. 防误烧钱：默认提供 --dry-run 预检；真实开跑须显式加 --execute。

用法：
  uv run python scripts/run_holdout_v2_benchmark.py --dry-run
  uv run python scripts/run_holdout_v2_benchmark.py --execute --run-id 20261225_r1
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
from typing import Any

from dotenv import load_dotenv

from chem_agent.agent import SYSTEM_PROMPT_V3, TOOLS_V2
from chem_agent.eval_metrics import summarize_cost_per_passed
from chem_agent.models import resolve_model_profile
from run_eval import (
    make_no_tool_config,
    run_holdout_matrix_inference,
    score_predictions,
)

HOLDOUT_V2_QUESTIONS_PATH = "benchmark/chem_bench_holdout_v2_questions.jsonl"
HOLDOUT_V2_ANSWERS_PATH = "benchmark/chem_bench_holdout_v2_answers.jsonl"
FROZEN_PUBCHEM_SNAPSHOT_PATH = Path("benchmark/snapshots/holdout_v2_pubchem_snapshot.json")


def build_holdout_v2_configs(
    *,
    deepseek_profile: str = "deepseek-flash-high",
    qwen_profile: str = "qwen4-35b-a3b-thinking",
    glm_profile: str = "glm-5.3-flash-high",
) -> list[dict[str, Any]]:
    """构建 4 组同日多模型横评矩阵（1 组 No-Tool 主对照 + 3 家开源 MoE 官方 API G3）。"""
    # 提前校验 3 个 profile 均合法且不可变
    for pid in (deepseek_profile, qwen_profile, glm_profile):
        resolve_model_profile(pid)

    return [
        make_no_tool_config(
            group="deepseek_no_tool",
            model_profile=deepseek_profile,
            prompt_mode="matched_v3",
        ),
        {
            "group": "deepseek_g3",
            "model_profile": deepseek_profile,
            "enable_tools": True,
            "tools": TOOLS_V2,
            "tools_version": "TOOLS_V2",
            "system_prompt": SYSTEM_PROMPT_V3,
            "prompt_version": "SYSTEM_PROMPT_V3",
        },
        {
            "group": "qwen4_g3",
            "model_profile": qwen_profile,
            "enable_tools": True,
            "tools": TOOLS_V2,
            "tools_version": "TOOLS_V2",
            "system_prompt": SYSTEM_PROMPT_V3,
            "prompt_version": "SYSTEM_PROMPT_V3",
        },
        {
            "group": "glm53_g3",
            "model_profile": glm_profile,
            "enable_tools": True,
            "tools": TOOLS_V2,
            "tools_version": "TOOLS_V2",
            "system_prompt": SYSTEM_PROMPT_V3,
            "prompt_version": "SYSTEM_PROMPT_V3",
        },
    ]


def build_holdout_v2_expansion4_configs(
    *,
    qwen4_max_profile: str = "qwen4-max-high",
    qwen38_flash_profile: str = "qwen3.8-flash-thinking",
    glm54_profile: str = "glm-5.4-high",
    minimax_profile: str = "minimax-m4-high",
) -> list[dict[str, Any]]:
    """构建 4 个新模型在固定 30 题 Holdout-v2 上的扩跑矩阵（100% 沿用冻结 G3 契约与冻结快照）。"""
    for pid in (qwen4_max_profile, qwen38_flash_profile, glm54_profile, minimax_profile):
        resolve_model_profile(pid)

    return [
        {
            "group": "qwen4_max_g3",
            "model_profile": qwen4_max_profile,
            "enable_tools": True,
            "tools": TOOLS_V2,
            "tools_version": "TOOLS_V2",
            "system_prompt": SYSTEM_PROMPT_V3,
            "prompt_version": "SYSTEM_PROMPT_V3",
        },
        {
            "group": "qwen38_flash_g3",
            "model_profile": qwen38_flash_profile,
            "enable_tools": True,
            "tools": TOOLS_V2,
            "tools_version": "TOOLS_V2",
            "system_prompt": SYSTEM_PROMPT_V3,
            "prompt_version": "SYSTEM_PROMPT_V3",
        },
        {
            "group": "glm54_g3",
            "model_profile": glm54_profile,
            "enable_tools": True,
            "tools": TOOLS_V2,
            "tools_version": "TOOLS_V2",
            "system_prompt": SYSTEM_PROMPT_V3,
            "prompt_version": "SYSTEM_PROMPT_V3",
        },
        {
            "group": "minimax_m4_g3",
            "model_profile": minimax_profile,
            "enable_tools": True,
            "tools": TOOLS_V2,
            "tools_version": "TOOLS_V2",
            "system_prompt": SYSTEM_PROMPT_V3,
            "prompt_version": "SYSTEM_PROMPT_V3",
        },
    ]


def prepare_run_snapshot_copy(
    frozen_path: Path,
    run_snapshot_path: Path,
) -> int:
    """将只读冻结快照原子复制到本次运行专属路径，返回基线条目数。"""
    if not frozen_path.exists():
        raise FileNotFoundError(
            f"冻结 PubChem 快照不存在: {frozen_path}；请先运行 scripts/record_holdout_v2_snapshot.py"
        )
    if run_snapshot_path.exists():
        raise FileExistsError(f"运行快照副本已存在，拒绝覆盖: {run_snapshot_path}")
    run_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(frozen_path, run_snapshot_path)
    data = json.loads(run_snapshot_path.read_text(encoding="utf-8"))
    return len(data)


def preflight_summary(
    configs: list[dict[str, Any]],
    *,
    frozen_snapshot: Path = FROZEN_PUBCHEM_SNAPSHOT_PATH,
    questions_path: str = HOLDOUT_V2_QUESTIONS_PATH,
) -> dict[str, Any]:
    """不发起任何外部请求，核验题面、快照、各组模型配置与环境变量就绪状态（绝不打印密钥）。"""
    load_dotenv()
    q_path = Path(questions_path)
    q_count = len([ln for ln in q_path.read_text(encoding="utf-8").splitlines() if ln.strip()]) if q_path.exists() else 0
    snap_entries = (
        len(json.loads(frozen_snapshot.read_text(encoding="utf-8")))
        if frozen_snapshot.exists()
        else 0
    )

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
            "enable_tools": cfg.get("enable_tools", True),
            "tools_version": cfg.get("tools_version"),
            "prompt_version": cfg.get("prompt_version"),
            "profile_id": prof.profile_id,
            "provider": prof.provider,
            "model_id": prof.model_id,
            "reasoning_tier": prof.reasoning_tier,
            "reasoning_config": prof.reasoning_config_copy(),
            "max_tokens": prof.max_tokens,
            "timeout_s": prof.timeout_s,
            "max_retries": prof.max_retries,
            "input_price_per_1m": prof.input_price_per_1m,
            "output_price_per_1m": prof.output_price_per_1m,
            "api_key_env": prof.api_key_env,
            "key_present": key_ok,
            "base_url": prof.resolve_base_url(),
        })

    return {
        "questions_path": str(q_path),
        "question_count": q_count,
        "total_runs": q_count * len(configs),
        "frozen_snapshot_path": str(frozen_snapshot),
        "frozen_snapshot_entries": snap_entries,
        "all_keys_ready": all_keys_ready,
        "groups": groups,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Holdout-v2（30 题）多模型横评入口")
    parser.add_argument(
        "--suite",
        choices=("core4", "expansion4"),
        default="core4",
        help="实验矩阵：core4（原 4 组基准）或 expansion4（4 个新模型扩跑为 7 模型全谱系主榜）",
    )
    parser.add_argument("--tag", default="holdout_v2_multimodel", help="输出文件前缀标签")
    parser.add_argument("--run-id", default=None, help="显式指定 run_id（默认时间戳）")
    parser.add_argument("--deepseek-profile", default="deepseek-flash-high")
    parser.add_argument("--qwen-profile", default="qwen4-35b-a3b-thinking")
    parser.add_argument("--glm-profile", default="glm-5.3-flash-high")
    parser.add_argument("--qwen4-max-profile", default="qwen4-max-high")
    parser.add_argument("--qwen38-flash-profile", default="qwen3.8-flash-thinking")
    parser.add_argument("--glm54-profile", default="glm-5.4-high")
    parser.add_argument("--minimax-profile", default="minimax-m4-high")
    parser.add_argument(
        "--snapshot-mode",
        choices=("record_or_replay", "replay"),
        default="record_or_replay",
        help="PubChem 快照模式（始终作用于本次运行专属副本，不改动冻结原件）",
    )
    parser.add_argument("--out-dir", default="logs", help="纯推理轨迹落盘目录")
    parser.add_argument("--sealed-dir", default="sealed_eval", help="含答案评分结果封存目录")
    parser.add_argument("--dry-run", action="store_true", help="仅预检配置与环境变量，不发起 API 请求")
    parser.add_argument("--execute", action="store_true", help="明确确认烧付费 API 正式开跑")
    args = parser.parse_args(argv)

    if args.suite == "expansion4":
        configs = build_holdout_v2_expansion4_configs(
            qwen4_max_profile=args.qwen4_max_profile,
            qwen38_flash_profile=args.qwen38_flash_profile,
            glm54_profile=args.glm54_profile,
            minimax_profile=args.minimax_profile,
        )
    else:
        configs = build_holdout_v2_configs(
            deepseek_profile=args.deepseek_profile,
            qwen_profile=args.qwen_profile,
            glm_profile=args.glm_profile,
        )
    info = preflight_summary(configs)
    print(json.dumps(info, ensure_ascii=False, indent=2))

    if args.dry_run or not args.execute:
        print("\n[dry-run / 未传 --execute] 未发起任何外部 API 请求。确认预算与红队节点 2 后加 --execute 开跑。")
        return 0 if info["all_keys_ready"] and info["frozen_snapshot_entries"] > 0 else 1

    if not info["all_keys_ready"]:
        raise SystemExit("存在未配置有效 API Key 的模型组，已中止开跑。")

    answers_path = Path(HOLDOUT_V2_ANSWERS_PATH)
    if not answers_path.exists():
        raise FileNotFoundError(f"答案键文件不存在，中止开跑: {answers_path}")

    rid = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    sealed_dir = Path(args.sealed_dir)
    if sealed_dir.resolve() == Path("logs").resolve():
        raise ValueError("sealed_dir 禁止设为 logs/，必须与纯推理轨迹目录隔离")
    existing_scored = [
        str(sealed_dir / f"{args.tag}_{rid}_{c['group']}_scored.jsonl")
        for c in configs
        if (sealed_dir / f"{args.tag}_{rid}_{c['group']}_scored.jsonl").exists()
    ]
    if existing_scored:
        raise FileExistsError(f"目标评分文件已存在，开跑前中止以防推理完成后落盘冲突: {existing_scored}")

    run_snapshot_path = Path(args.out_dir) / f"{args.tag}_{rid}_pubchem_snapshot.json"
    baseline_entries = prepare_run_snapshot_copy(FROZEN_PUBCHEM_SNAPSHOT_PATH, run_snapshot_path)

    try:
        pred_paths = run_holdout_matrix_inference(
            questions_path=HOLDOUT_V2_QUESTIONS_PATH,
            configs=configs,
            tag=args.tag,
            out_dir=args.out_dir,
            max_steps=12,
            max_retries=0,
            run_id=rid,
            expected_model=None,
            order_mode="latin_rotate",
            pubchem_snapshot_path=str(run_snapshot_path),
            pubchem_snapshot_mode=args.snapshot_mode,
        )
    except BaseException:
        # 若推理尚未产出任何非空预测文件，自动清理本次运行快照副本，避免 logs/ 残留垃圾
        has_any_non_empty_pred = any(
            (Path(args.out_dir) / f"{args.tag}_{rid}_{c['group']}_preds.jsonl").exists()
            and (Path(args.out_dir) / f"{args.tag}_{rid}_{c['group']}_preds.jsonl").stat().st_size > 0
            for c in configs
        )
        if not has_any_non_empty_pred and run_snapshot_path.exists():
            run_snapshot_path.unlink()
        raise

    final_entries = len(json.loads(run_snapshot_path.read_text(encoding="utf-8")))
    extra_recorded = final_entries - baseline_entries
    print(
        f"\n[PubChem 快照审计] 冻结基线条目={baseline_entries} | "
        f"本次结束条目={final_entries} | 额外补录={extra_recorded} | 副本路径={run_snapshot_path}"
    )

    sealed_dir.mkdir(parents=True, exist_ok=True)
    cfg_by_group = {c["group"]: c for c in configs}
    for grp, pred_path in pred_paths.items():
        scored_out = sealed_dir / f"{args.tag}_{rid}_{grp}_scored.jsonl"
        scored_records = score_predictions(
            pred_path=str(pred_path),
            answers_path=HOLDOUT_V2_ANSWERS_PATH,
            scored_out_path=str(scored_out),
            label=f"Holdout-v2 {grp}",
        )
        prof = resolve_model_profile(cfg_by_group[grp]["model_profile"])
        cost_info = summarize_cost_per_passed(scored_records, prof)
        print(
            f"[成本快照] {grp} ({prof.profile_id}): "
            f"total_cost={cost_info['total_cost']} {prof.currency} | "
            f"usage_missing={cost_info['usage_missing_count']} | "
            f"pending_review={cost_info['pending_review_count']} | "
            f"cost_per_passed={cost_info['cost_per_passed_task']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
