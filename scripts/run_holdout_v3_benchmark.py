"""Holdout-v3（20 题未拆封样本外复验集）零调参多模型盲测入口脚本。

设计纪律：
1. 严格题/答分离：推理只读 benchmark/chem_bench_holdout_v3_questions.jsonl，
   纯推理轨迹落 logs/，离线评分 join answers 落 sealed_eval/。
2. 零调参外推复验：100% 沿用冻结契约 G3 (TOOLS_V2 + SYSTEM_PROMPT_V3) 与三家开源 MoE 官方 API
   （deepseek_g3 / glm53_g3 / qwen4_g3，均锁 high 档），平衡拉丁方轮换（latin_rotate）。
3. 冻结快照保护：开跑前复制 benchmark/snapshots/holdout_v3_pubchem_snapshot.json 到专属运行副本，
   不修改冻结原件；开跑前若预检失败自动清理副本不留脏文件。
4. 防误烧钱：默认 --dry-run（且 --dry-run 优先于 --execute），真实开跑须显式加 --execute。

用法：
  uv run python scripts/run_holdout_v3_benchmark.py --dry-run
  uv run python scripts/run_holdout_v3_benchmark.py --execute --run-id 20261226_h3_r1
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from chem_agent.agent import SYSTEM_PROMPT_V3, TOOLS_V2
from chem_agent.models import resolve_model_profile
from run_eval import run_holdout_matrix_inference, score_predictions
from run_holdout_v2_benchmark import preflight_summary, prepare_run_snapshot_copy

HOLDOUT_V3_QUESTIONS_PATH = "benchmark/chem_bench_holdout_v3_questions.jsonl"
HOLDOUT_V3_ANSWERS_PATH = "benchmark/chem_bench_holdout_v3_answers.jsonl"
FROZEN_H3_SNAPSHOT_PATH = Path("benchmark/snapshots/holdout_v3_pubchem_snapshot.json")


def build_holdout_v3_configs(
    *,
    deepseek_profile: str = "deepseek-flash-high",
    qwen_profile: str = "qwen4-35b-a3b-thinking",
    glm_profile: str = "glm-5.3-flash-high",
) -> list[dict[str, Any]]:
    for pid in (deepseek_profile, qwen_profile, glm_profile):
        resolve_model_profile(pid)
    return [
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
            "group": "glm53_g3",
            "model_profile": glm_profile,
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
    ]


def execute_holdout_v3(
    *,
    run_id: str,
    configs: list[dict[str, Any]],
    questions_path: str = HOLDOUT_V3_QUESTIONS_PATH,
    answers_path: str = HOLDOUT_V3_ANSWERS_PATH,
    frozen_snapshot: Path = FROZEN_H3_SNAPSHOT_PATH,
    log_dir: Path = Path("logs"),
    sealed_dir: Path = Path("sealed_eval"),
) -> dict[str, Any]:
    """执行 Holdout-v3 零调参盲测并离线评分（前置校验 Key/答案键/防覆写，异常时清理副本快照）。"""
    info = preflight_summary(
        configs,
        frozen_snapshot=frozen_snapshot,
        questions_path=questions_path,
    )
    if not info["all_keys_ready"]:
        missing = [g["api_key_env"] for g in info["groups"] if not g["key_present"]]
        raise RuntimeError(f"缺少必要 API Key，拒绝开跑: {missing}")

    a_path = Path(answers_path)
    if not a_path.exists():
        raise FileNotFoundError(f"Holdout-v3 答案键不存在，拒绝开跑: {a_path}")

    tag = "holdout_v3_multimodel"
    sealed_dir.mkdir(parents=True, exist_ok=True)
    planned_scored = {
        cfg["group"]: sealed_dir / f"{tag}_{run_id}_{cfg['group']}_scored.jsonl"
        for cfg in configs
    }
    for sp in planned_scored.values():
        if sp.exists():
            raise FileExistsError(f"评分输出文件已存在，拒绝覆盖: {sp}")

    run_snap = log_dir / f"{tag}_{run_id}_pubchem_snapshot.json"
    base_entries = prepare_run_snapshot_copy(frozen_snapshot, run_snap)

    pred_paths: dict[str, Path] = {}
    try:
        pred_paths = run_holdout_matrix_inference(
            questions_path=questions_path,
            configs=configs,
            tag=tag,
            out_dir=str(log_dir),
            order_mode="latin_rotate",
            run_id=run_id,
            expected_model=None,
            pubchem_snapshot_path=str(run_snap),
            pubchem_snapshot_mode="record_or_replay",
        )
    except Exception:
        has_any_non_empty_pred = any(
            (log_dir / f"{tag}_{run_id}_{cfg['group']}_preds.jsonl").exists()
            and (log_dir / f"{tag}_{run_id}_{cfg['group']}_preds.jsonl").stat().st_size > 0
            for cfg in configs
        )
        if not has_any_non_empty_pred and run_snap.exists():
            try:
                run_snap.unlink()
            except OSError:
                pass
        raise

    after_entries = len(json.loads(run_snap.read_text(encoding="utf-8")))
    extra_recorded = after_entries - base_entries

    scored_paths: dict[str, str] = {}
    for group, pred_path in pred_paths.items():
        scored_out = planned_scored[group]
        score_predictions(
            pred_path=str(pred_path),
            answers_path=str(a_path),
            scored_out_path=str(scored_out),
            label=f"Holdout-v3 {group}",
        )
        scored_paths[group] = str(scored_out)

    return {
        "run_id": run_id,
        "frozen_snapshot_base_entries": base_entries,
        "extra_recorded_entries": extra_recorded,
        "run_snapshot_path": str(run_snap),
        "prediction_paths": {k: str(v) for k, v in pred_paths.items()},
        "scored_paths": scored_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChemAgent Holdout-v3（20 题）零调参多模型盲测")
    parser.add_argument("--execute", action="store_true", help="显式执行在线多模型盲测（消耗外部 API 额度）")
    parser.add_argument("--dry-run", action="store_true", help="仅离线预检（默认行为，且优先于 --execute）")
    parser.add_argument("--run-id", default="", help="运行批次 ID，如 20261226_h3_r1")
    args = parser.parse_args(argv)

    configs = build_holdout_v3_configs()
    if args.dry_run or not args.execute:
        info = preflight_summary(
            configs,
            frozen_snapshot=FROZEN_H3_SNAPSHOT_PATH,
            questions_path=HOLDOUT_V3_QUESTIONS_PATH,
        )
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    load_dotenv()
    run_id = args.run_id.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
    result = execute_holdout_v3(run_id=run_id, configs=configs)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
