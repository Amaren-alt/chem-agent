"""Holdout-v2/v3 Test-Time Verification（3-Arm 配对初稿消融）实验执行脚本（v1.2b）。

设计纪律：
1. 配对初稿零方差对照（Paired-Draft Controlled Ablation）：
   直接读取已冻结的 Arm A（No-Verify）纯推理初稿 `*_preds.jsonl`（严格白名单提取纯推理字段，
   严禁读取任何答案键、rubric 或人工评审），将完全相同的 Stage 1 初稿与工具轨迹分别喂入：
   - Arm B (`self_reflect`)：同模型纯自我反思（无外部工具）→ 硬冲突门控 → 最多 1 轮重写；
   - Arm C (`tool_verify`)：同模型 + 3 个纯本地 RDKit 只读校验工具 → 硬冲突门控 → 最多 1 轮重写。
   由此彻底剥离 Stage 1 采样随机波动，让每一例 `Fail->Pass` / `Pass->Fail` 翻转 100% 归因于校验机制本身。
2. 全成本透明记账：输出记录顶层 `usage` 与 `latency_ms` 均等于 `Draft + Verify + Rewrite` 三阶段之和，
   离线 `score_predictions` + `summarize_cost_per_passed` 自动按真实端到端全成本核算。
3. 严禁误烧钱与覆写基线：默认 `--dry-run` 预检并打印保守费用上限，须显式加 `--execute` 才会发起外部 API；
   新建输出文件使用 `open(..., "x")` 原子防覆写，支持 `--resume` 断点续跑；含答案评分结果仅落盘 `sealed_eval/`。

用法示例：
  uv run python scripts/run_ttv_eval.py --dry-run
  uv run python scripts/run_ttv_eval.py --execute --run-id 20261229_ttv_smoke --limit 3
  uv run python scripts/run_ttv_eval.py --execute --run-id 20261229_ttv_v1
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from chem_agent.eval_metrics import summarize_cost_per_passed
from chem_agent.models import ModelProfile, estimate_cost_from_usage, resolve_model_profile
from chem_agent.test_time_verify import (
    TTV_MODES,
    TTV_PROMPT_VERSION,
    build_ttv_verify_payload,
    create_ttv_client,
    verify_and_rewrite_draft,
)
from run_eval import score_predictions

DEFAULT_DRAFT_PREDS = "logs/holdout_v2_multimodel_20261225_r1_qwen4_g3_preds.jsonl"
DEFAULT_ANSWERS_PATH = "benchmark/chem_bench_holdout_v2_answers.jsonl"
DEFAULT_MODEL_PROFILE = "qwen4-35b-a3b-thinking"
DEFAULT_BASE_GROUP = "qwen4_g3"

# 白名单：从初稿文件仅保留纯推理期字段，彻底剔除任何可能存在的离线评分或答案键
_PURE_DRAFT_KEYS: tuple[str, ...] = (
    "id",
    "task_id",
    "category",
    "difficulty",
    "source_file",
    "provider",
    "profile_id",
    "model_profile_meta",
    "requested_model",
    "model",
    "temperature",
    "max_tokens",
    "timeout_s",
    "max_retries",
    "enable_tools",
    "tools_version",
    "prompt_version",
    "reasoning_tier",
    "requested_reasoning_config",
    "system_prompt",
    "question",
    "steps",
    "final_answer",
    "status",
    "error_category",
    "error",
    "latency_ms",
    "timestamp",
    "models_seen",
    "response_received",
    "finish_reason",
    "has_reasoning",
    "usage",
    "provenance_guard_enabled",
    "provenance_summary",
)


def _load_pure_drafts(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"初稿轨迹文件不存在: {path}")
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            raw = json.loads(s)
            if "human_review" in raw or "judge_output" in raw:
                raise ValueError(f"初稿输入 {path} 含有人工或裁判评审字段，拒绝加载以防污染")
            clean = {k: raw[k] for k in _PURE_DRAFT_KEYS if k in raw}
            if "id" not in clean or "question" not in clean or "final_answer" not in clean:
                raise ValueError(f"初稿记录缺少必需字段 id/question/final_answer: {list(raw.keys())}")
            records.append(clean)
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError(f"初稿文件为空: {path}")
    return records


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def estimate_ttv_budget(
    drafts: list[dict[str, Any]],
    profile: ModelProfile,
    modes: tuple[str, ...],
) -> dict[str, Any]:
    """保守估算各 TTV 对照臂的推理期新增费用（CNY，按 2.0 char/tok + 40% 预期重写率）。"""
    by_mode: dict[str, dict[str, Any]] = {}
    total_extra_cny = 0.0
    for mode in modes:
        verify_rounds = 2.0 if mode in {"tool_verify", "tool_verify_v2"} else 1.0
        extra_schema_chars = 2800 if mode == "tool_verify_v2" else (2400 if mode == "tool_verify" else 1200)
        est_in = 0
        est_out = 0
        for rec in drafts:
            payload = build_ttv_verify_payload(
                rec["question"], rec["final_answer"], rec.get("steps") or []
            )
            chars = len(json.dumps(payload, ensure_ascii=False)) + extra_schema_chars
            est_in += int((chars / 2.0) * verify_rounds)
            est_out += int(900 * verify_rounds)
            # 按保守 40% 触发重写率叠加 Stage 3 预算
            est_in += int((chars / 2.0) * 0.4)
            est_out += int(900 * 0.4)
        cost = (
            estimate_cost_from_usage(
                {
                    "prompt_tokens": est_in,
                    "completion_tokens": est_out,
                    "usage_missing": False,
                },
                profile,
            )
            or 0.0
        )
        by_mode[mode] = {
            "items": len(drafts),
            "est_extra_prompt_tokens": est_in,
            "est_extra_completion_tokens": est_out,
            "est_extra_cost_cny": round(cost, 4),
        }
        total_extra_cny += cost
    return {
        "profile_id": profile.profile_id,
        "model_id": profile.model_id,
        "items_per_mode": len(drafts),
        "modes": list(modes),
        "by_mode": by_mode,
        "total_est_extra_cost_cny": round(total_extra_cny, 4),
    }


def _run_one_ttv_item(
    draft: dict[str, Any],
    *,
    profile: ModelProfile,
    mode: str,
    group_name: str,
    client: Any,
    max_verify_steps: int,
    max_tokens: int | None,
) -> dict[str, Any]:
    ttv_res = verify_and_rewrite_draft(
        question=draft["question"],
        draft_answer=draft["final_answer"],
        draft_steps=draft.get("steps") or [],
        model_profile=profile,
        mode=mode,
        client=client,
        max_verify_steps=max_verify_steps,
        max_tokens=max_tokens,
        draft_usage=draft.get("usage"),
        draft_latency_ms=int(draft.get("latency_ms") or 0),
    )

    out = dict(draft)
    out["group"] = group_name
    out["provider"] = profile.provider
    out["profile_id"] = profile.profile_id
    out["model_profile_meta"] = profile.to_metadata()
    out["requested_model"] = profile.model_id
    out["ttv_mode"] = mode
    out["ttv_prompt_version"] = ttv_res["ttv_meta"]["ttv_prompt_version"]
    out["final_answer"] = ttv_res["final_answer"]
    out["usage"] = ttv_res["usage"]
    out["latency_ms"] = ttv_res["latency_ms"]
    out["ttv_meta"] = ttv_res["ttv_meta"]
    out["ttv_timestamp"] = datetime.now().isoformat(timespec="seconds")
    return out


def run_ttv_ablation(
    *,
    draft_preds_path: Path,
    answers_path: Path,
    model_profile: ModelProfile | str,
    base_group: str = DEFAULT_BASE_GROUP,
    modes: tuple[str, ...] = TTV_MODES,
    tag: str = "holdout_v2_ttv",
    run_id: str | None = None,
    out_dir: Path = Path("logs"),
    sealed_dir: Path = Path("sealed_eval"),
    limit: int | None = None,
    workers: int = 3,
    max_verify_steps: int = 3,
    max_tokens: int | None = None,
    dry_run: bool = True,
    resume: bool = False,
    client_factory: Any = None,
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError(f"workers 必须 >= 1，收到: {workers}")
    for m in modes:
        if m not in TTV_MODES:
            raise ValueError(f"不支持的 mode={m!r}，可选: {TTV_MODES}")
    if sealed_dir.resolve() == out_dir.resolve() or "logs" in [p.lower() for p in sealed_dir.parts]:
        raise ValueError(f"sealed_dir 禁止设为 logs/ 目录: {sealed_dir}")

    load_dotenv()
    profile = resolve_model_profile(model_profile)
    drafts = _load_pure_drafts(draft_preds_path, limit=limit)

    # 强制核验同模型铁律：初稿模型必须与当前自检/重写模型一致
    draft_profiles = {str(d.get("profile_id") or "") for d in drafts if d.get("profile_id")}
    if draft_profiles and profile.profile_id not in draft_profiles:
        raise ValueError(
            f"违反 Same-Model 同模型铁律：初稿来自 {sorted(draft_profiles)}，"
            f"严禁用不同模型 {profile.profile_id!r} 做推理期自检与重写。"
        )

    rid = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    budget = estimate_ttv_budget(drafts, profile, modes)
    raw_key = profile.resolve_api_key()
    key_ready = bool(raw_key and raw_key.strip() and not raw_key.strip().startswith("sk-xxxx"))

    print(
        f"=== Test-Time Verification 配对消融 ({TTV_PROMPT_VERSION} | profile={profile.profile_id} | "
        f"modes={list(modes)} | N={len(drafts)} | run_id={rid} | workers={workers}) ==="
    )
    print(f"  初稿来源: {draft_preds_path}")
    print(f"  API Key 就绪 ({profile.api_key_env}): {key_ready}")
    print(f"  保守新增预算合计: ~{budget['total_est_extra_cost_cny']:.4f} CNY")
    for m, mb in budget["by_mode"].items():
        print(
            f"    - {base_group}_{m}: {mb['items']} 题 | "
            f"est_in~{mb['est_extra_prompt_tokens']} tok, est_out~{mb['est_extra_completion_tokens']} tok | "
            f"~{mb['est_extra_cost_cny']:.4f} CNY"
        )

    if dry_run:
        print("\n[dry-run / 未传 --execute] 离线预检通过，未发起任何外部 API 请求。")
        return {
            "dry_run": True,
            "run_id": rid,
            "key_ready": key_ready,
            "budget": budget,
        }

    if not key_ready and client_factory is None:
        raise SystemExit(f"缺少有效 API Key ({profile.api_key_env})，已中止开跑。")
    if not answers_path.exists():
        raise FileNotFoundError(f"答案键文件不存在: {answers_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)

    # 预先检查输出冲突（非 resume 模式下拒绝覆盖）
    group_plans: list[dict[str, Any]] = []
    for mode in modes:
        grp = f"{base_group}_{mode}"
        pred_path = out_dir / f"{tag}_{rid}_{grp}_preds.jsonl"
        scored_path = sealed_dir / f"{tag}_{rid}_{grp}_scored.jsonl"
        if not resume:
            for p in (pred_path, scored_path):
                if p.exists():
                    raise FileExistsError(f"输出文件已存在，拒绝覆盖（如需断点续跑请传 --resume）: {p}")
        group_plans.append({"mode": mode, "group": grp, "pred_path": pred_path, "scored_path": scored_path})

    client = client_factory(profile) if client_factory is not None else create_ttv_client(profile, max_retries=1)
    start_all = time.perf_counter()
    results_summary: dict[str, Any] = {}

    try:
        for gp in group_plans:
            mode = gp["mode"]
            grp = gp["group"]
            pred_path: Path = gp["pred_path"]
            scored_path: Path = gp["scored_path"]

            selected_ids = {str(d["id"]) for d in drafts}
            done_by_id: dict[str, dict[str, Any]] = {}
            if resume and pred_path.exists():
                for prev in _load_jsonl(pred_path):
                    qid = str(prev["id"])
                    if qid not in selected_ids:
                        continue
                    meta = prev.get("ttv_meta") or {}
                    if meta.get("verify_status") == "ok" and meta.get("rewrite_status") in {"ok", "skipped"}:
                        done_by_id[qid] = prev
                print(f"[{grp}] --resume 已命中 {len(done_by_id)}/{len(drafts)} 条已完成样本。")

            pending = [(idx, d) for idx, d in enumerate(drafts, start=1) if str(d["id"]) not in done_by_id]
            if pending:
                file_mode = "a" if (resume and pred_path.exists()) else "x"
                with open(pred_path, file_mode, encoding="utf-8") as f_pred:
                    if workers == 1 or len(pending) == 1:
                        for idx, d in pending:
                            rec = _run_one_ttv_item(
                                d,
                                profile=profile,
                                mode=mode,
                                group_name=grp,
                                client=client,
                                max_verify_steps=max_verify_steps,
                                max_tokens=max_tokens,
                            )
                            f_pred.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            f_pred.flush()
                            done_by_id[str(d["id"])] = rec
                            m = rec["ttv_meta"]
                            print(
                                f"[{grp} {idx:02d}/{len(drafts):02d}] {d['id']} | "
                                f"verify={m['verify_status']} tools={m['verify_tool_calls_count']} "
                                f"gate={m['gate_triggered']} rewritten={m['rewritten']} | "
                                f"cost={m['total_cost_cny']} CNY | {m['total_latency_ms']}ms"
                            )
                    else:
                        pool = ThreadPoolExecutor(max_workers=workers)
                        try:
                            fut_map = {
                                pool.submit(
                                    _run_one_ttv_item,
                                    d,
                                    profile=profile,
                                    mode=mode,
                                    group_name=grp,
                                    client=client,
                                    max_verify_steps=max_verify_steps,
                                    max_tokens=max_tokens,
                                ): (idx, d)
                                for idx, d in pending
                            }
                            for fut in as_completed(fut_map):
                                idx, d = fut_map[fut]
                                rec = fut.result()
                                f_pred.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                f_pred.flush()
                                done_by_id[str(d["id"])] = rec
                                m = rec["ttv_meta"]
                                print(
                                    f"[{grp} {idx:02d}/{len(drafts):02d}] {d['id']} | "
                                    f"verify={m['verify_status']} tools={m['verify_tool_calls_count']} "
                                    f"gate={m['gate_triggered']} rewritten={m['rewritten']} | "
                                    f"cost={m['total_cost_cny']} CNY | {m['total_latency_ms']}ms"
                                )
                        except KeyboardInterrupt:
                            pool.shutdown(wait=False, cancel_futures=True)
                            raise
                        except BaseException:
                            pool.shutdown(wait=True, cancel_futures=True)
                            raise
                        else:
                            pool.shutdown(wait=True)

            # 无论并发返回顺序如何，按原始题序重写有序 pred 文件后再做离线 Tier 1 评分
            ordered_preds = [done_by_id[str(d["id"])] for d in drafts]
            with open(pred_path, "w", encoding="utf-8") as f_ord:
                for rec in ordered_preds:
                    f_ord.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f_ord.flush()

            # 若为全量题集则直接复用 score_predictions 产出与 run_judge_calibration 完全兼容的 *_scored.jsonl
            scored_records = None
            if limit is None:
                if resume and scored_path.exists():
                    scored_path.unlink()
                scored_records = score_predictions(
                    pred_path=str(pred_path),
                    answers_path=str(answers_path),
                    scored_out_path=str(scored_path),
                    label=f"TTV {grp}",
                )
                cost_info = summarize_cost_per_passed(scored_records, profile)
            else:
                cost_info = summarize_cost_per_passed(ordered_preds, profile)

            gate_cnt = sum(1 for r in ordered_preds if (r.get("ttv_meta") or {}).get("gate_triggered"))
            rw_cnt = sum(1 for r in ordered_preds if (r.get("ttv_meta") or {}).get("rewritten"))
            v_ok = sum(
                1 for r in ordered_preds if (r.get("ttv_meta") or {}).get("verify_status") == "ok"
            )
            tools_total = sum(
                int((r.get("ttv_meta") or {}).get("verify_tool_calls_count") or 0)
                for r in ordered_preds
            )
            extra_cost = round(
                sum(
                    float((r.get("ttv_meta") or {}).get("verify_cost_cny") or 0.0)
                    + float((r.get("ttv_meta") or {}).get("rewrite_cost_cny") or 0.0)
                    for r in ordered_preds
                ),
                6,
            )
            results_summary[grp] = {
                "mode": mode,
                "items": len(ordered_preds),
                "verify_ok": v_ok,
                "gate_triggered": gate_cnt,
                "rewritten": rw_cnt,
                "verify_tool_calls_total": tools_total,
                "extra_ttv_cost_cny": extra_cost,
                "all_in_total_cost_cny": cost_info["total_cost"],
                "pred_path": str(pred_path),
                "scored_path": str(scored_path) if scored_records is not None else None,
            }
            print(
                f"[TTV 汇总] {grp}: verify_ok={v_ok}/{len(ordered_preds)} | "
                f"gate={gate_cnt} | rewritten={rw_cnt} | rdkit_calls={tools_total} | "
                f"extra_cost={extra_cost} CNY | all_in_cost={cost_info['total_cost']} CNY"
            )
    finally:
        if hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass

    return {
        "dry_run": False,
        "run_id": rid,
        "elapsed_s": round(time.perf_counter() - start_all, 2),
        "groups": results_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChemAgent v1.2b Test-Time Verification 配对消融脚本")
    parser.add_argument("--draft-preds", default=DEFAULT_DRAFT_PREDS, help="冻结 Arm A 初稿 preds.jsonl 路径")
    parser.add_argument("--answers", default=DEFAULT_ANSWERS_PATH, help="离线评分答案键 JSONL 路径")
    parser.add_argument("--model-profile", default=DEFAULT_MODEL_PROFILE, help="同模型 ModelProfile ID")
    parser.add_argument("--base-group", default=DEFAULT_BASE_GROUP, help="基础组名前缀（生成 <base>_<mode>）")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(TTV_MODES),
        default=["self_reflect", "tool_verify"],
        help="要运行的 TTV 对照臂：self_reflect / tool_verify / tool_verify_v2",
    )
    parser.add_argument("--tag", default="holdout_v2_ttv", help="输出文件前缀标签")
    parser.add_argument("--run-id", default=None, help="显式指定 run_id")
    parser.add_argument("--out-dir", default="logs", help="纯推理预测落盘目录")
    parser.add_argument("--sealed-dir", default="sealed_eval", help="含答案评分结果封存目录")
    parser.add_argument("--limit", type=int, default=None, help="仅跑前 N 题（低成本冒烟用）")
    parser.add_argument("--workers", type=int, default=3, help="并发线程数（默认 3，主线程写盘）")
    parser.add_argument("--max-verify-steps", type=int, default=3, help="Stage 2 RDKit 工具自检最大轮数")
    parser.add_argument("--max-tokens", type=int, default=None, help="覆盖单次调用 max_tokens")
    parser.add_argument("--resume", action="store_true", help="断点续跑跳过已有 ok 样本")
    parser.add_argument("--dry-run", action="store_true", help="仅离线预检与估算费用")
    parser.add_argument("--execute", action="store_true", help="显式确认发起外部 API 请求")
    args = parser.parse_args(argv)

    run_ttv_ablation(
        draft_preds_path=Path(args.draft_preds),
        answers_path=Path(args.answers),
        model_profile=args.model_profile,
        base_group=args.base_group,
        modes=tuple(args.modes),
        tag=args.tag,
        run_id=args.run_id,
        out_dir=Path(args.out_dir),
        sealed_dir=Path(args.sealed_dir),
        limit=args.limit,
        workers=args.workers,
        max_verify_steps=args.max_verify_steps,
        max_tokens=args.max_tokens,
        dry_run=(args.dry_run or not args.execute),
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
