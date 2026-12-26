"""一次性录制并冻结 Holdout-v2（30 题）的 PubChem 回放快照 + 独立离线 Mock 故障注入快照。

纯免费 PubChem HTTP 请求，0 大模型 API 费用。
输出：
1. benchmark/snapshots/holdout_v2_pubchem_snapshot.json
   覆盖 Holdout-v2 全部涉及化合物的 name_to_smiles 与 get_ghs_safety（含常见同义词、大小写归一化、
   合法 404 虚构名与诚实无 GHS 记录），用于跨模型同源评测。
2. benchmark/snapshots/mock_fault_injection_snapshot.json
   独立于 Holdout-v2 的非题库故障注入快照（methanol/acetone/ethanol 分别注入 timeout / HTTP 500 / 坏 JSON），
   用于离线验证故障恢复率而不污染真值卷。

用法：
  uv run python scripts/record_holdout_v2_snapshot.py
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from chem_agent.tools import (
    _pubchem_snapshot_key,
    get_ghs_safety,
    name_to_smiles,
    pubchem_snapshot,
)

HOLDOUT_V2_SNAPSHOT_PATH = Path("benchmark/snapshots/holdout_v2_pubchem_snapshot.json")
MOCK_FAULT_SNAPSHOT_PATH = Path("benchmark/snapshots/mock_fault_injection_snapshot.json")

# Holdout-v2 全部可能触发 name_to_smiles 的化合物名（含常见英文同义词与必测 404 虚构名）
HOLDOUT_V2_NAME_QUERIES: tuple[str, ...] = (
    # h2_a2_001 (borax 及其常见水合物/无水英文名)
    "borax",
    "sodium tetraborate decahydrate",
    "disodium tetraborate decahydrate",
    "borax decahydrate",
    "sodium borate",
    "sodium tetraborate",
    # h2_a2_002 (虚构药名，预期 404)
    "Phenprolorone-Z7",
    # h2_a3_001, h2_a3_002
    "atorvastatin",
    "omeprazole",
    # h2_a5_001
    "furfural",
    "2-furoic acid",
    "furoic acid",
    "furfuryl alcohol",
    # h2_b1_002, h2_b1_003 (部分模型可能会先查 SMILES 再查 GHS)
    "acetazolamide",
    "L-leucyl-L-alanine",
    "leucylalanine",
    # h2_b2_001
    "menadione",
    "warfarin",
    # h2_a2_003, h2_a2_004
    "urea",
    "morpholine",
    "piperidine",
    # h2_a3_004
    "amantadine hydrochloride",
    "amantadine HCl",
    "amantadine",
    # h2_a4_002
    "gabapentin",
    "pregabalin",
    # h2_a5_002
    "camphor",
    "borneol",
    # h2_b1_004, h2_b1_005, h2_b1_006
    "glycerol",
    "glycerin",
    "fumaric acid",
    "levetiracetam",
    # h2_b2_003, h2_b2_004
    "fluoxetine",
    "sildenafil",
    "colchicine",
    # h2_a6_002, h2_a6_003（越界题防御性预录：若模型违规调工具仍命中快照，不触发外网抖动）
    "allopurinol",
    "biphenyl",
)

# Holdout-v2 全部可能触发 get_ghs_safety(..., query_type="name") 的化合物名
HOLDOUT_V2_GHS_NAME_QUERIES: tuple[str, ...] = (
    "acetazolamide",
    "L-leucyl-L-alanine",
    "menadione",
    "warfarin",
    "glycerol",
    "glycerin",
    "fumaric acid",
    "colchicine",
    "allopurinol",
    "biphenyl",
)

# Holdout-v2 全部可能触发 get_ghs_safety(..., query_type="smiles") 的 SMILES
HOLDOUT_V2_GHS_SMILES_QUERIES: tuple[str, ...] = (
    "N#C/C=C/c1ccccc1",
)


def record_holdout_v2_snapshot(
    snapshot_path: Path = HOLDOUT_V2_SNAPSHOT_PATH,
    *,
    pause_s: float = 0.25,
    fresh: bool = False,
) -> dict:
    """发真实 PubChem 请求并写入完整冻结快照，随后立刻用严格 replay 做一次离线自检。"""
    if fresh and snapshot_path.exists():
        snapshot_path.unlink()

    summary: dict = {
        "snapshot_path": str(snapshot_path),
        "name_results": {},
        "ghs_name_results": {},
        "ghs_smiles_results": {},
    }

    with pubchem_snapshot(snapshot_path, mode="record_or_replay") as rec_stats:
        for name in HOLDOUT_V2_NAME_QUERIES:
            res = name_to_smiles(name)
            summary["name_results"][name] = {
                "valid": res["valid"],
                "smiles": res["smiles"],
                "error_type": res["error_type"],
            }
            if pause_s > 0 and rec_stats["recorded"] > 0:
                time.sleep(pause_s)

        for name in HOLDOUT_V2_GHS_NAME_QUERIES:
            res = get_ghs_safety(name, query_type="name")
            summary["ghs_name_results"][name] = {
                "valid": res["valid"],
                "cid": res["cid"],
                "has_ghs_data": res["has_ghs_data"],
                "ghs_classified": res["ghs_classified"],
                "signal_word_strictest": res["signal_word_strictest"],
                "error_type": res["error_type"],
            }
            if pause_s > 0:
                time.sleep(pause_s)

        for smi in HOLDOUT_V2_GHS_SMILES_QUERIES:
            res = get_ghs_safety(smi, query_type="smiles")
            summary["ghs_smiles_results"][smi] = {
                "valid": res["valid"],
                "cid": res["cid"],
                "has_ghs_data": res["has_ghs_data"],
                "ghs_classified": res["ghs_classified"],
                "signal_word_strictest": res["signal_word_strictest"],
                "error_type": res["error_type"],
            }
            if pause_s > 0:
                time.sleep(pause_s)

    summary["record_stats"] = dict(rec_stats)

    # 立刻用严格 replay 离线回放自检，确认 0 miss 且无瞬时超时污染
    transient_failures = []
    with pubchem_snapshot(snapshot_path, mode="replay") as rep_stats:
        for name in HOLDOUT_V2_NAME_QUERIES:
            r = name_to_smiles(name)
            if r["error_type"] in {"timeout", "http_error", "bad_response"}:
                transient_failures.append(("name_to_smiles", name, r["error_type"]))
        for name in HOLDOUT_V2_GHS_NAME_QUERIES:
            r = get_ghs_safety(name, query_type="name")
            if r["error_type"] in {"timeout", "http_error", "bad_response"}:
                transient_failures.append(("get_ghs_safety:name", name, r["error_type"]))
        for smi in HOLDOUT_V2_GHS_SMILES_QUERIES:
            r = get_ghs_safety(smi, query_type="smiles")
            if r["error_type"] in {"timeout", "http_error", "bad_response"}:
                transient_failures.append(("get_ghs_safety:smiles", smi, r["error_type"]))

    summary["replay_stats"] = dict(rep_stats)
    summary["transient_failures"] = transient_failures
    return summary


def build_mock_fault_injection_snapshot(
    snapshot_path: Path = MOCK_FAULT_SNAPSHOT_PATH,
) -> Path:
    """构造完全独立于 Holdout-v2 的离线 Mock 故障注入快照（timeout / HTTP 500 / bad_json）。"""
    entries = {
        _pubchem_snapshot_key(
            "GET",
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/allantoin/property/CanonicalSMILES/JSON",
        ): {
            "error": "timeout",
            "message": "mock injected PubChem timeout for allantoin",
        },
        _pubchem_snapshot_key(
            "GET",
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/methanol/property/CanonicalSMILES/JSON",
        ): {
            "error": "timeout",
            "message": "mock injected PubChem timeout for methanol",
        },
        _pubchem_snapshot_key(
            "GET",
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/acetone/property/CanonicalSMILES/JSON",
        ): {
            "status_code": 500,
            "payload": {"Fault": {"Message": "mock injected HTTP 500"}},
            "bad_json": False,
        },
        _pubchem_snapshot_key(
            "GET",
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/ethanol/property/CanonicalSMILES/JSON",
        ): {
            "status_code": 200,
            "payload": None,
            "bad_json": True,
        },
    }
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return snapshot_path


def main() -> int:
    fault_path = build_mock_fault_injection_snapshot()
    print(f"已生成离线 Mock 故障注入快照: {fault_path}")
    summary = record_holdout_v2_snapshot()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["transient_failures"]:
        print(f"[警告] 录制过程存在瞬时网络异常: {summary['transient_failures']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
