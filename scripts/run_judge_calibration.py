"""Holdout-v2 120 条人工金标准 Tier 3 异构 LLM 裁判校准执行脚本。

纪律：
1. 盲审隔离：裁判推理阶段仅读取纯 Tier 1 评分文件 `*_scored.jsonl`（严禁含 `human_review` 或已审状态），
   全部裁判落盘后再离线按 ID 关联 `*_reviewed.jsonl` 人工金标准计算双口径校准指标。
2. 严禁自评：强制经 `resolve_judge_profile_for_target` 校验 `judge_provider != target_provider`。
3. 客户端复用与可控低并发：按 `judge_profile` 复用 1 个 OpenAI 客户端（默认 `max_retries=2` 防瞬时限流），
   支持 `--workers`（默认 3，工作线程仅做网络调用，主线程统一写盘 + `f.flush()` + 按原序输出），并在 `finally` 关闭连接池。
4. 原子防覆写与幂等续跑：新建模式采用 `open(..., "x")` 防止误覆写基线；中断后可用 `--resume` 跳过
   `judge_status == "ok"` 的已完成样本，仅补跑缺失/错误样本并重建完整评分与校准汇总。
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import contextvars
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from chem_agent.judge import (
    JUDGE_PROMPT_VERSION,
    JUDGE_TOOL_PROMPT_VERSION,
    apply_judge_result_to_record,
    build_judge_payload,
    compute_dual_calibration,
    create_judge_client,
    resolve_judge_profile_for_target,
    resolve_target_provider,
    resolve_verifier_tools,
    run_judge_one,
)
from chem_agent.models import ModelProfile, estimate_cost_from_usage
from chem_agent.tools import pubchem_snapshot

DEFAULT_SOURCE_RUN_ID = "20261225_r1"
DEFAULT_SOURCE_TAG = "holdout_v2_multimodel"
DEFAULT_GROUPS = ("deepseek_no_tool", "deepseek_g3", "qwen4_g3", "glm53_g3")
DEFAULT_JUDGE_SNAPSHOT = PROJECT_ROOT / "benchmark" / "snapshots" / "judge_verifier_pubchem_snapshot.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                records.append(json.loads(s))
    return records


def _parse_judge_overrides(raw_specs: list[str] | None) -> dict[str, str]:
    """解析 `--judge-override group=profile_id` 列表。"""
    overrides: dict[str, str] = {}
    for spec in raw_specs or []:
        if "=" not in spec:
            raise ValueError(f"--judge-override 必须为 group=profile_id 格式，收到: {spec!r}")
        grp, prof = spec.split("=", 1)
        grp = grp.strip()
        prof = prof.strip()
        if not grp or not prof:
            raise ValueError(f"--judge-override 不可为空: {spec!r}")
        overrides[grp] = prof
    return overrides


def _build_plan(
    *,
    sealed_dir: Path,
    source_tag: str,
    source_run_id: str,
    groups: tuple[str, ...],
    judge_run_id: str,
    judge_tag: str,
    judge_overrides: dict[str, str],
    limit: int | None,
    require_reviewed: bool = True,
) -> list[dict[str, Any]]:
    unknown_override_groups = sorted(set(judge_overrides.keys()) - set(groups))
    if unknown_override_groups:
        raise ValueError(
            f"--judge-override 包含不在当前 --groups 列表中的组名: {unknown_override_groups}（有效组: {list(groups)}）"
        )

    plan: list[dict[str, Any]] = []
    for grp in groups:
        scored_path = sealed_dir / f"{source_tag}_{source_run_id}_{grp}_scored.jsonl"
        reviewed_path = sealed_dir / f"{source_tag}_{source_run_id}_{grp}_reviewed.jsonl"
        if not scored_path.exists():
            raise FileNotFoundError(f"缺少纯 Tier 1 评分输入文件: {scored_path}")
        if require_reviewed and not reviewed_path.exists():
            raise FileNotFoundError(f"缺少人工金标准对照文件: {reviewed_path}")

        scored_records = _load_jsonl(scored_path)
        if limit is not None:
            scored_records = scored_records[:limit]
        if not scored_records:
            raise ValueError(f"输入文件为空: {scored_path}")

        providers = {resolve_target_provider(r) for r in scored_records}
        if len(providers) != 1:
            raise ValueError(f"组 {grp} 包含多个 provider: {sorted(providers)}")
        target_provider = next(iter(providers))

        override_id = judge_overrides.get(grp)
        judge_profile = resolve_judge_profile_for_target(
            target_provider,
            judge_profile_override=override_id,
        )

        # 双重盲审防线：既不允许含 human_review，也不允许误喂入已审结的 *_reviewed 文件
        leaked_human = [
            r["id"]
            for r in scored_records
            if ("human_review" in r)
            or (r.get("adjudication_status") in {"reviewed", "auto_vetoed_and_reviewed"})
        ]
        if leaked_human:
            raise ValueError(f"盲审输入 {scored_path} 意外包含人工审阅字段/状态: {leaked_human[:5]}")

        out_raw_path = sealed_dir / f"{judge_tag}_{judge_run_id}_{grp}_judge_output.jsonl"
        out_scored_path = sealed_dir / f"{judge_tag}_{judge_run_id}_{grp}_judge_scored.jsonl"
        plan.append(
            {
                "group": grp,
                "target_provider": target_provider,
                "judge_profile": judge_profile,
                "scored_path": scored_path,
                "reviewed_path": reviewed_path,
                "scored_records": scored_records,
                "out_raw_path": out_raw_path,
                "out_scored_path": out_scored_path,
            }
        )
    return plan


def _estimate_dry_run_budget(
    plan: list[dict[str, Any]],
    *,
    enable_verifier_tools: bool = False,
) -> dict[str, Any]:
    """保守按 2.0 char/tok 估算输入 Token 与 900 completion tokens/题估算费用（工具模式按平均 2.2 轮放大）。"""
    round_mult = 2.2 if enable_verifier_tools else 1.0
    extra_schema_chars = 3200 if enable_verifier_tools else 1600
    by_judge: dict[str, dict[str, Any]] = {}
    total_calls = 0
    total_est_cost_idle = 0.0
    total_est_cost_peak = 0.0
    for entry in plan:
        prof: ModelProfile = entry["judge_profile"]
        recs = entry["scored_records"]
        est_prompt_tokens = 0
        for rec in recs:
            payload = build_judge_payload(rec, include_history=True)
            chars = len(json.dumps(payload, ensure_ascii=False)) + extra_schema_chars
            est_prompt_tokens += int((chars / 2.0) * round_mult)
        est_comp_tokens = int(len(recs) * 900 * round_mult)
        est_cost = (
            estimate_cost_from_usage(
                {
                    "prompt_tokens": est_prompt_tokens,
                    "completion_tokens": est_comp_tokens,
                    "usage_missing": False,
                },
                prof,
            )
            or 0.0
        )
        peak_mult = 2.0 if prof.provider == "deepseek" else 1.0
        est_cost_peak = round(est_cost * peak_mult, 4)

        bucket = by_judge.setdefault(
            prof.profile_id,
            {
                "calls": 0,
                "groups": [],
                "est_prompt_tokens": 0,
                "est_completion_tokens": 0,
                "est_cost_idle_cny": 0.0,
                "est_cost_peak_cny": 0.0,
            },
        )
        bucket["calls"] += len(recs)
        bucket["groups"].append(entry["group"])
        bucket["est_prompt_tokens"] += est_prompt_tokens
        bucket["est_completion_tokens"] += est_comp_tokens
        bucket["est_cost_idle_cny"] = round(bucket["est_cost_idle_cny"] + est_cost, 4)
        bucket["est_cost_peak_cny"] = round(bucket["est_cost_peak_cny"] + est_cost_peak, 4)
        total_calls += len(recs)
        total_est_cost_idle += est_cost
        total_est_cost_peak += est_cost_peak
    return {
        "total_calls": total_calls,
        "by_judge": by_judge,
        "total_est_cost_idle_cny": round(total_est_cost_idle, 4),
        "total_est_cost_peak_cny": round(total_est_cost_peak, 4),
    }


def _accumulate_cost(cost_summary: dict[str, dict[str, Any]], jres: dict[str, Any]) -> None:
    jid = str(jres.get("judge_profile_id") or "unknown")
    u = jres.get("judge_usage") or {}
    cb = cost_summary.setdefault(
        jid,
        {
            "calls": 0,
            "ok": 0,
            "api_error": 0,
            "parse_error": 0,
            "llm_rounds_total": 0,
            "tool_calls_total": 0,
            "items_with_tool_calls": 0,
            "max_steps_reached_items": 0,
            "tool_calls_by_name": {},
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "reasoning_tokens_missing_calls": 0,
            "usage_missing_calls": 0,
            "total_latency_ms": 0,
            "known_cost_idle_cny": 0.0,
        },
    )
    cb["calls"] += 1
    st = jres.get("judge_status")
    if st in ("ok", "api_error", "parse_error"):
        cb[st] += 1
    cb["llm_rounds_total"] += int(jres.get("judge_llm_calls") or 1)
    j_steps = jres.get("judge_tool_steps") or []
    cb["tool_calls_total"] += len(j_steps)
    if j_steps:
        cb["items_with_tool_calls"] += 1
        cnt = Counter(str(s.get("tool") or "unknown") for s in j_steps)
        for tname, tcnt in cnt.items():
            cb["tool_calls_by_name"][tname] = cb["tool_calls_by_name"].get(tname, 0) + tcnt
    if jres.get("judge_max_steps_reached"):
        cb["max_steps_reached_items"] += 1
    cb["prompt_tokens"] += u.get("prompt_tokens", 0)
    cb["completion_tokens"] += u.get("completion_tokens", 0)
    cb["reasoning_tokens"] += u.get("reasoning_tokens", 0)
    if u.get("reasoning_tokens_missing"):
        cb["reasoning_tokens_missing_calls"] += 1
    if u.get("usage_missing"):
        cb["usage_missing_calls"] += 1
    cb["total_latency_ms"] += jres.get("judge_latency_ms", 0)
    if jres.get("judge_estimated_cost") is not None:
        cb["known_cost_idle_cny"] = round(cb["known_cost_idle_cny"] + jres["judge_estimated_cost"], 6)


def _print_calibration_block(title: str, block: dict[str, Any]) -> None:
    ov = block["overall"]
    print(f"\n--- {title} ---")
    print(
        f"  [OVERALL] N={ov['n']} | TP={ov['tp']} TN={ov['tn']} FP={ov['fp']} FN={ov['fn']} | "
        f"agree={ov['raw_agreement']} | κ={ov['cohens_kappa']} | "
        f"FPR={ov['fpr']} | FNR={ov['fnr']} | "
        f"human={ov['human_pass_rate']} vs judge={ov['judge_pass_rate']} (adj={ov['adjusted_pass_rate']})"
    )
    for grp, gb in block["by_group"].items():
        print(
            f"  [{grp:16s}] N={gb['n']:2d} | TP={gb['tp']:2d} TN={gb['tn']:2d} FP={gb['fp']:2d} FN={gb['fn']:2d} | "
            f"agree={gb['raw_agreement']} | κ={gb['cohens_kappa']} | "
            f"FPR={gb['fpr']} | FNR={gb['fnr']} | "
            f"human={gb['human_pass_rate']} vs judge={gb['judge_pass_rate']} (adj={gb['adjusted_pass_rate']})"
        )


def _summarize_judge_scores_by_group(judge_scored: list[dict[str, Any]]) -> dict[str, Any]:
    """在 --score-only 无人工对照模式下，按组汇总工具增强裁判严审/宽松与硬门禁触发统计。"""
    by_grp: dict[str, list[dict[str, Any]]] = {}
    for rec in judge_scored:
        grp = str(rec.get("group") or rec.get("profile_id") or "default")
        by_grp.setdefault(grp, []).append(rec)

    summary: dict[str, Any] = {}
    for grp, recs in by_grp.items():
        n = len(recs)
        ok = [r for r in recs if r.get("judge_status") == "ok"]
        summary[grp] = {
            "total": n,
            "judge_ok": len(ok),
            "judge_errors": n - len(ok),
            "tier1_vetoed": sum(1 for r in recs if r.get("vetoed_by_tier1")),
            "strict_delivery_pass": sum(1 for r in recs if r.get("strict_delivery_pass") is True),
            "loose_chem_pass": sum(1 for r in recs if r.get("loose_chem_pass") is True),
            "raw_semantic_strict_pass": sum(1 for r in recs if r.get("judge_raw_strict_pass") is True),
            "process_fabrication": sum(
                1 for r in ok if bool((r.get("judge_output") or {}).get("process_fabrication"))
            ),
            "definition_swap": sum(
                1 for r in ok if bool((r.get("judge_output") or {}).get("definition_swap"))
            ),
            "out_of_bounds": sum(
                1 for r in ok if bool((r.get("judge_output") or {}).get("out_of_bounds"))
            ),
            "high_hazard_omission": sum(
                1 for r in ok if bool((r.get("judge_output") or {}).get("high_hazard_omission"))
            ),
            "flagged_ids": [
                {
                    "id": r["id"],
                    "tier1_vetoed": bool(r.get("vetoed_by_tier1")),
                    "judge_raw_strict": r.get("judge_raw_strict_pass"),
                    "strict_delivery_pass": r.get("strict_delivery_pass"),
                    "judge_output": r.get("judge_output"),
                }
                for r in recs
                if r.get("strict_delivery_pass") is not True or r.get("judge_raw_strict_pass") is not True
            ],
        }
    return summary


def run_calibration(
    *,
    sealed_dir: Path,
    source_tag: str = DEFAULT_SOURCE_TAG,
    source_run_id: str = DEFAULT_SOURCE_RUN_ID,
    groups: tuple[str, ...] = DEFAULT_GROUPS,
    judge_tag: str = "holdout_v2_tier3_judge",
    judge_run_id: str | None = None,
    judge_overrides: dict[str, str] | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    resume: bool = False,
    score_only: bool = False,
    workers: int = 3,
    judge_max_retries: int = 2,
    max_tokens: int | None = None,
    enable_verifier_tools: bool = False,
    verifier_tool_set: str = "full",
    max_judge_steps: int = 4,
    judge_snapshot_path: Path | None = None,
    judge_snapshot_mode: str | None = None,
    client_factory: Any = None,
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError(f"workers 必须 >= 1，收到: {workers}")
    if max_judge_steps < 1:
        raise ValueError(f"max_judge_steps 必须 >= 1，收到: {max_judge_steps}")
    if enable_verifier_tools:
        resolve_verifier_tools(verifier_tool_set)

    # 独立裁判 PubChem 快照策略：仅在启用含 PubChem 工具的 full 模式下默认开启 record_or_replay，绝不碰被测模型快照
    effective_snapshot_mode = (
        judge_snapshot_mode
        if judge_snapshot_mode is not None
        else ("record_or_replay" if (enable_verifier_tools and verifier_tool_set == "full") else "off")
    )
    effective_snapshot_path = judge_snapshot_path or DEFAULT_JUDGE_SNAPSHOT
    active_prompt_version = JUDGE_TOOL_PROMPT_VERSION if enable_verifier_tools else JUDGE_PROMPT_VERSION
    judge_mode = "tool_augmented" if enable_verifier_tools else "text_only"

    run_id = judge_run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    plan = _build_plan(
        sealed_dir=sealed_dir,
        source_tag=source_tag,
        source_run_id=source_run_id,
        groups=groups,
        judge_run_id=run_id,
        judge_tag=judge_tag,
        judge_overrides=judge_overrides or {},
        limit=limit,
        require_reviewed=not score_only,
    )
    summary_suffix = "score_summary.json" if score_only else "calibration_summary.json"
    summary_path = sealed_dir / f"{judge_tag}_{run_id}_{summary_suffix}"

    if not resume:
        target_outputs = [summary_path]
        for entry in plan:
            target_outputs.extend([entry["out_raw_path"], entry["out_scored_path"]])
        existing = [str(p) for p in target_outputs if p.exists()]
        if existing:
            raise FileExistsError(f"目标输出文件已存在，拒绝覆写（如需断点续跑请传 --resume）: {existing}")

    budget = _estimate_dry_run_budget(plan, enable_verifier_tools=enable_verifier_tools)
    print(
        f"=== Tier 3 异构 LLM 裁判校准 ({active_prompt_version} | mode={judge_mode} | "
        f"tools={verifier_tool_set if enable_verifier_tools else 'none'} | "
        f"snapshot={effective_snapshot_mode} | run_id={run_id} | workers={workers}) ==="
    )
    for entry in plan:
        prof: ModelProfile = entry["judge_profile"]
        print(
            f"  组 {entry['group']:16s} (target={entry['target_provider']:8s}, N={len(entry['scored_records']):2d}) "
            f"--> 裁判 {prof.profile_id} (provider={prof.provider}, tier={prof.reasoning_tier})"
        )
    print(
        f"  预计调用总样本: {budget['total_calls']} | 保守估算总费用: "
        f"闲时 ~{budget['total_est_cost_idle_cny']:.4f} CNY / DeepSeek工作日忙时 ~{budget['total_est_cost_peak_cny']:.4f} CNY"
    )
    for jid, jb in budget["by_judge"].items():
        print(
            f"    - {jid}: {jb['calls']} 题 ({jb['groups']}) | "
            f"est_in~{jb['est_prompt_tokens']} tok, est_out~{jb['est_completion_tokens']} tok, "
            f"闲时 ~{jb['est_cost_idle_cny']:.4f} / 忙时 ~{jb['est_cost_peak_cny']:.4f} CNY"
        )

    if dry_run:
        print("\n[dry-run] 离线预检全部通过（盲审隔离、异构跨家族校验、输出零冲突）；未发起任何 API 请求。")
        return {
            "dry_run": True,
            "run_id": run_id,
            "judge_mode": judge_mode,
            "judge_prompt_version": active_prompt_version,
            "verifier_tool_set": verifier_tool_set if enable_verifier_tools else None,
            "judge_snapshot_mode": effective_snapshot_mode,
            "budget": budget,
        }

    start_all = time.perf_counter()
    all_judge_scored: list[dict[str, Any]] = []
    all_human_reviewed: list[dict[str, Any]] = []
    cost_summary: dict[str, dict[str, Any]] = {}
    created_files: list[Path] = []
    clients_by_profile: dict[str, Any] = {}
    snapshot_stats: dict[str, Any] | None = None

    snap_cm = (
        pubchem_snapshot(effective_snapshot_path, mode=effective_snapshot_mode)
        if effective_snapshot_mode != "off"
        else nullcontext(None)
    )

    try:
        # 按 judge_profile 复用单个客户端连接池，避免重复建连泄漏
        for entry in plan:
            prof: ModelProfile = entry["judge_profile"]
            if prof.profile_id not in clients_by_profile:
                clients_by_profile[prof.profile_id] = (
                    client_factory(prof)
                    if client_factory is not None
                    else create_judge_client(prof, max_retries=judge_max_retries)
                )

        with snap_cm as snap_info:
            snapshot_stats = snap_info
            for entry in plan:
                grp = entry["group"]
                prof = entry["judge_profile"]
                recs: list[dict[str, Any]] = entry["scored_records"]
                out_raw_path: Path = entry["out_raw_path"]
                out_scored_path: Path = entry["out_scored_path"]
                client = clients_by_profile[prof.profile_id]

                # --resume 模式：强校验运行模式一致性、按当前 selected_ids 过滤，且不让失败行覆写历史 ok 记录
                selected_ids_grp = {str(r["id"]) for r in recs}
                expected_tool_set = verifier_tool_set if enable_verifier_tools else None
                latest_by_id: dict[str, dict[str, Any]] = {}
                ok_ids: set[str] = set()
                if resume and out_raw_path.exists():
                    for prev in _load_jsonl(out_raw_path):
                        prev_mode = prev.get("judge_mode", "text_only")
                        prev_ver = prev.get("judge_prompt_version")
                        prev_ts = prev.get("judge_verifier_tool_set")
                        if (
                            prev_mode != judge_mode
                            or prev_ver != active_prompt_version
                            or prev_ts != expected_tool_set
                        ):
                            raise ValueError(
                                f"--resume 模式配置冲突 ({out_raw_path.name}): "
                                f"历史记录 (mode={prev_mode!r}, version={prev_ver!r}, tools={prev_ts!r}) "
                                f"与本次 (mode={judge_mode!r}, version={active_prompt_version!r}, tools={expected_tool_set!r}) 不一致，"
                                "拒绝混染断点续跑。"
                            )
                        qid = str(prev["id"])
                        if qid not in selected_ids_grp:
                            continue
                        prev_is_ok = prev.get("judge_status") == "ok" and isinstance(prev.get("judge_output"), dict)
                        if prev_is_ok:
                            ok_ids.add(qid)
                            latest_by_id[qid] = prev
                        elif qid not in ok_ids:
                            latest_by_id[qid] = prev
                        _accumulate_cost(cost_summary, prev)
                    print(
                        f"[{grp}] --resume 已命中 {len(ok_ids)}/{len(recs)} 条历史成功记录，将补跑其余 {len(recs) - len(ok_ids)} 条。"
                    )

                pending_recs = [(idx, rec) for idx, rec in enumerate(recs, start=1) if str(rec["id"]) not in ok_ids]

                if pending_recs:
                    file_mode = "a" if (resume and out_raw_path.exists()) else "x"
                    if file_mode == "x":
                        created_files.append(out_raw_path)

                    with open(out_raw_path, file_mode, encoding="utf-8") as f_raw:
                        if workers == 1 or len(pending_recs) == 1:
                            for idx, rec in pending_recs:
                                jres = run_judge_one(
                                    rec,
                                    judge_profile=prof,
                                    client=client,
                                    include_history=True,
                                    max_tokens=max_tokens,
                                    enable_verifier_tools=enable_verifier_tools,
                                    verifier_tool_set=verifier_tool_set,
                                    max_judge_steps=max_judge_steps,
                                )
                                f_raw.write(json.dumps(jres, ensure_ascii=False) + "\n")
                                f_raw.flush()
                                latest_by_id[str(rec["id"])] = jres
                                _accumulate_cost(cost_summary, jres)
                                jsc_tmp = apply_judge_result_to_record(rec, jres)
                                print(
                                    f"[{grp} {idx:02d}/{len(recs):02d}] {rec['id']} | judge={prof.profile_id} | "
                                    f"status={jres['judge_status']} | tools={jres.get('judge_steps_count', 0)} | "
                                    f"raw_strict={jsc_tmp['judge_raw_strict_pass']} | "
                                    f"e2e_strict={jsc_tmp['strict_delivery_pass']} | {jres['judge_latency_ms']}ms"
                                )
                        else:
                            pool = ThreadPoolExecutor(max_workers=workers)
                            try:
                                future_to_meta = {}
                                for idx, rec in pending_recs:
                                    # 显式拷贝 ContextVar 传入 worker，确保多线程共享带锁 pubchem_snapshot 上下文
                                    ctx_copy = contextvars.copy_context()
                                    fut = pool.submit(
                                        ctx_copy.run,
                                        run_judge_one,
                                        rec,
                                        judge_profile=prof,
                                        client=client,
                                        include_history=True,
                                        max_tokens=max_tokens,
                                        enable_verifier_tools=enable_verifier_tools,
                                        verifier_tool_set=verifier_tool_set,
                                        max_judge_steps=max_judge_steps,
                                    )
                                    future_to_meta[fut] = (idx, rec)
                                for fut in as_completed(future_to_meta):
                                    idx, rec = future_to_meta[fut]
                                    jres = fut.result()
                                    # 仅主线程写盘 + flush + 计账 + 打印，保证线程安全
                                    f_raw.write(json.dumps(jres, ensure_ascii=False) + "\n")
                                    f_raw.flush()
                                    latest_by_id[str(rec["id"])] = jres
                                    _accumulate_cost(cost_summary, jres)
                                    jsc_tmp = apply_judge_result_to_record(rec, jres)
                                    print(
                                        f"[{grp} {idx:02d}/{len(recs):02d}] {rec['id']} | judge={prof.profile_id} | "
                                        f"status={jres['judge_status']} | tools={jres.get('judge_steps_count', 0)} | "
                                        f"raw_strict={jsc_tmp['judge_raw_strict_pass']} | "
                                        f"e2e_strict={jsc_tmp['strict_delivery_pass']} | {jres['judge_latency_ms']}ms"
                                    )
                            except KeyboardInterrupt:
                                pool.shutdown(wait=False, cancel_futures=True)
                                raise
                            except BaseException:
                                pool.shutdown(wait=True, cancel_futures=True)
                                raise
                            else:
                                pool.shutdown(wait=True)

                # 按原始题序稳定落盘 out_scored_path
                grp_judge_scored = [
                    apply_judge_result_to_record(rec, latest_by_id[str(rec["id"])])
                    for rec in recs
                ]
                scored_mode = "w" if resume else "x"
                if scored_mode == "x":
                    created_files.append(out_scored_path)
                with open(out_scored_path, scored_mode, encoding="utf-8") as f_sc:
                    for jsc in grp_judge_scored:
                        f_sc.write(json.dumps(jsc, ensure_ascii=False) + "\n")
                        f_sc.flush()

                all_judge_scored.extend(grp_judge_scored)

        elapsed_s = round(time.perf_counter() - start_all, 2)
        if score_only:
            cal = None
            score_summary = _summarize_judge_scores_by_group(all_judge_scored)
        else:
            # 全部裁判推理与落盘结束后，再离线按已跑 ID 集合精确加载人工金标准（不依赖行序）
            for entry in plan:
                selected_ids = {str(r["id"]) for r in entry["scored_records"]}
                reviewed_records = [
                    r for r in _load_jsonl(entry["reviewed_path"]) if str(r["id"]) in selected_ids
                ]
                all_human_reviewed.extend(reviewed_records)

            cal = compute_dual_calibration(all_human_reviewed, all_judge_scored, group_key="group")
            score_summary = None

        final_report = {
            "run_id": run_id,
            "source_tag": source_tag,
            "source_run_id": source_run_id,
            "judge_tag": judge_tag,
            "score_only": score_only,
            "judge_mode": judge_mode,
            "judge_prompt_version": active_prompt_version,
            "verifier_tool_set": verifier_tool_set if enable_verifier_tools else None,
            "max_judge_steps": max_judge_steps if enable_verifier_tools else 1,
            "judge_snapshot_mode": effective_snapshot_mode,
            "judge_snapshot_path": str(effective_snapshot_path) if effective_snapshot_mode != "off" else None,
            "judge_snapshot_stats": snapshot_stats,
            "workers": workers,
            "resumed": resume,
            "elapsed_s": elapsed_s,
            "cost_and_usage_by_judge": cost_summary,
            "score_summary_by_group": score_summary,
            "calibration": cal,
        }

        summary_mode = "w" if resume else "x"
        if summary_mode == "x":
            created_files.append(summary_path)
        with open(summary_path, summary_mode, encoding="utf-8") as f_sum:
            json.dump(final_report, f_sum, ensure_ascii=False, indent=2)
            f_sum.write("\n")
            f_sum.flush()
    except BaseException:
        for p in created_files:
            try:
                if p.exists() and p.stat().st_size == 0:
                    p.unlink()
            except OSError:
                pass
        raise
    finally:
        for cli in clients_by_profile.values():
            if hasattr(cli, "close"):
                try:
                    cli.close()
                except Exception:
                    pass

    if score_only:
        print(f"\n================ 裁判独立评分汇总 (elapsed={elapsed_s}s) ================")
        for grp, gs in (score_summary or {}).items():
            print(
                f"  [{grp:16s}] N={gs['total']:2d} | ok={gs['judge_ok']:2d} err={gs['judge_errors']} | "
                f"T1_veto={gs['tier1_vetoed']:2d} | loose={gs['loose_chem_pass']:2d}/{gs['total']} | "
                f"strict={gs['strict_delivery_pass']:2d}/{gs['total']} | "
                f"fab={gs['process_fabrication']} swap={gs['definition_swap']} "
                f"oob={gs['out_of_bounds']} haz={gs['high_hazard_omission']}"
            )
        print(f"汇总已落盘: {summary_path}")
        return final_report

    print(f"\n================ 校准结果汇总 (elapsed={elapsed_s}s) ================")
    _print_calibration_block("1. 端到端系统级 strict_delivery_pass（含 Tier 1 单向否决）", cal["end_to_end_strict"])
    _print_calibration_block("2. 纯 Tier 2 决策子集 strict_delivery_pass（剔除 Tier 1 已否决）", cal["tier2_only_strict"])
    _print_calibration_block("3. 全量纯语义原始 strict（human_review vs judge_output）", cal["raw_semantic_strict"])
    _print_calibration_block("4. 端到端 loose_chem_pass", cal["end_to_end_loose"])
    _print_calibration_block("5. 全量纯语义原始 loose_chem_pass", cal["raw_semantic_loose"])

    print("\n--- 6. 分硬门禁检测指标（全量纯语义 + 按组分层） ---")
    for flag, fm in cal["per_gate_metrics"].items():
        print(
            f"  {flag:22s}: TP={fm['tp']:2d} FP={fm['fp']:2d} FN={fm['fn']:2d} TN={fm['tn']:3d} | "
            f"P={fm['precision']} R={fm['recall']} F1={fm['f1']} κ={fm['cohens_kappa']}"
        )

    print(
        f"\n分歧样本数: {len(cal['disagreements'])} | 裁判异常跳过数: {len(cal['skipped_judge_errors'])} | "
        f"Tier1 不一致: {len(cal['tier1_auto_veto_mismatches'])}"
    )
    print(f"汇总已落盘: {summary_path}")
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 Holdout-v2 Tier 3 异构 LLM 裁判校准")
    parser.add_argument("--sealed-dir", default="sealed_eval", help="封存评测目录")
    parser.add_argument("--source-tag", default=DEFAULT_SOURCE_TAG)
    parser.add_argument("--source-run-id", default=DEFAULT_SOURCE_RUN_ID)
    parser.add_argument("--judge-tag", default="holdout_v2_tier3_judge")
    parser.add_argument("--judge-run-id", default=None)
    parser.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
    parser.add_argument(
        "--judge-override",
        action="append",
        default=[],
        help="覆盖单组裁判配置，格式 group=profile_id（仍强制校验异构跨家族）",
    )
    parser.add_argument("--limit", type=int, default=None, help="每组仅跑前 N 题（冒烟用）")
    parser.add_argument("--workers", type=int, default=3, help="单组并发工作线程数（默认 3，主线程统一写盘）")
    parser.add_argument("--judge-max-retries", type=int, default=2, help="裁判客户端 SDK 瞬时重试次数（默认 2）")
    parser.add_argument("--resume", action="store_true", help="断点续跑：跳过同 run_id 中已有 judge_status=ok 样本")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="独立裁判评分模式：不要求存在 *_reviewed.jsonl，仅执行跨家族盲审并汇总严审/硬门禁统计",
    )
    parser.add_argument("--max-tokens", type=int, default=None, help="覆盖裁判单次 max_tokens")
    parser.add_argument(
        "--enable-verifier-tools",
        action="store_true",
        help="启用 Tool-Augmented Verifier（裁判侧挂载确定性 RDKit/PubChem 校验工具）",
    )
    parser.add_argument(
        "--verifier-tool-set",
        choices=("full", "rdkit_only"),
        default="full",
        help="裁判校验工具集：full（5 工具：RDKit+PubChem）或 rdkit_only（仅 3 个纯本地 RDKit 工具，零外网）",
    )
    parser.add_argument("--max-judge-steps", type=int, default=4, help="工具增强裁判最大工具调用轮数（默认 4）")
    parser.add_argument(
        "--judge-snapshot",
        default=str(DEFAULT_JUDGE_SNAPSHOT),
        help="裁判侧独立 PubChem 快照文件路径（与被测模型快照完全隔离）",
    )
    parser.add_argument(
        "--judge-snapshot-mode",
        choices=("off", "replay", "record", "record_or_replay"),
        default=None,
        help="裁判侧 PubChem 快照模式（full 工具模式默认 record_or_replay，其余默认 off）",
    )
    parser.add_argument("--dry-run", action="store_true", help="离线预检与预算估算，不发 API 请求")
    args = parser.parse_args()

    run_calibration(
        sealed_dir=Path(args.sealed_dir),
        source_tag=args.source_tag,
        source_run_id=args.source_run_id,
        groups=tuple(args.groups),
        judge_tag=args.judge_tag,
        judge_run_id=args.judge_run_id,
        judge_overrides=_parse_judge_overrides(args.judge_override),
        limit=args.limit,
        dry_run=args.dry_run,
        resume=args.resume,
        score_only=args.score_only,
        workers=args.workers,
        judge_max_retries=args.judge_max_retries,
        max_tokens=args.max_tokens,
        enable_verifier_tools=args.enable_verifier_tools,
        verifier_tool_set=args.verifier_tool_set,
        max_judge_steps=args.max_judge_steps,
        judge_snapshot_path=Path(args.judge_snapshot) if args.judge_snapshot else None,
        judge_snapshot_mode=args.judge_snapshot_mode,
    )


if __name__ == "__main__":
    main()
