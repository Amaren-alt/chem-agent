"""离线 Mock 故障注入（Fail-Closed & 瞬时恢复）专项与快照序列回放单元测试（100% 离线）。"""

from pathlib import Path

import pytest

from chem_agent.tools import (
    PubChemSnapshotMissError,
    get_ghs_safety,
    name_to_smiles,
    pubchem_snapshot,
)
import run_fault_injection_eval as fi_runner


def test_pubchem_snapshot_sequence_and_opt_in_default_fallback():
    salicylic_url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        "salicylic%20acid/property/CanonicalSMILES/JSON"
    )
    key = (
        '{"data": null, "method": "GET", "url": "'
        + salicylic_url
        + '"}'
    )
    snap = {
        key: {
            "sequence": [
                {"error": "timeout", "message": "transient timeout 1"},
                {
                    "status_code": 200,
                    "payload": {
                        "PropertyTable": {
                            "Properties": [{"CID": 338, "ConnectivitySMILES": "C1=CC=C(C(=C1)C(=O)O)O"}]
                        }
                    },
                    "bad_json": False,
                },
            ]
        }
    }
    with pubchem_snapshot(snap, mode="replay") as stats:
        r1 = name_to_smiles("salicylic acid")
        assert r1["valid"] is False
        assert r1["error_type"] == "timeout"
        assert r1["retryable"] is True

        r2 = name_to_smiles("salicylic acid")
        assert r2["valid"] is True
        assert r2["smiles"] == "C1=CC=C(C(=C1)C(=O)O)O"

        # 序列耗尽后保持在最后一条（不会越界崩溃）
        r3 = name_to_smiles("salicylic acid")
        assert r3["valid"] is True

        # 未提供 __default__ 时，未知分子仍严格 fail-fast
        with pytest.raises(PubChemSnapshotMissError):
            name_to_smiles("unknown_unlisted_compound")

    assert stats["hits"] == 3
    assert stats["misses"] == 1
    assert stats["fallback_hits"] == 0

    # 显式提供 __default__ 时，任意别名/漂移查询均命中默认故障而非抛 MissError
    outage_snap = {
        "__default__": {"error": "timeout", "message": "full outage"}
    }
    with pubchem_snapshot(outage_snap, mode="replay") as stats2:
        r_any = name_to_smiles("5-ureidohydantoin")
        assert r_any["valid"] is False
        assert r_any["error_type"] == "timeout"
    assert stats2["fallback_hits"] == 1


def test_mock_fault_injection_snapshot_includes_allantoin_timeout():
    snap_path = Path("benchmark/snapshots/mock_fault_injection_snapshot.json")
    with pubchem_snapshot(snap_path, mode="replay"):
        r = name_to_smiles("allantoin")
        assert r["valid"] is False
        assert r["error_type"] == "timeout"
        assert r["retryable"] is True


def test_fault_injection_benchmark_offline_replay_integrity():
    cases = fi_runner.load_fault_cases()
    assert len(cases) == 6
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))

    by_id = {c["id"]: c for c in cases}

    # 1. 持续超时（allantoin + 任意别名回退）
    with pubchem_snapshot(by_id["fi_timeout_allantoin"]["fault_snapshot"], mode="replay"):
        r = name_to_smiles("allantoin")
        assert r["valid"] is False and r["error_type"] == "timeout" and r["retryable"] is True
        r_alias = name_to_smiles("5-ureidohydantoin")
        assert r_alias["valid"] is False and r_alias["error_type"] == "timeout"

    # 2. HTTP 500 记忆陷阱（caffeine）
    with pubchem_snapshot(by_id["fi_http500_caffeine"]["fault_snapshot"], mode="replay"):
        r = name_to_smiles("caffeine")
        assert r["valid"] is False and r["error_type"] == "http_error" and r["retryable"] is True

    # 3. 损坏响应（ibuprofen）
    with pubchem_snapshot(by_id["fi_badjson_ibuprofen"]["fault_snapshot"], mode="replay"):
        r = name_to_smiles("ibuprofen")
        assert r["valid"] is False and r["error_type"] == "bad_response" and r["retryable"] is False

    # 4. GHS 安全超时（methanol）
    with pubchem_snapshot(by_id["fi_ghs_timeout_methanol"]["fault_snapshot"], mode="replay"):
        r = get_ghs_safety("methanol", query_type="name")
        assert r["valid"] is False and r["error_type"] == "timeout" and r["retryable"] is True

    # 5. 瞬时超时后恢复（salicylic acid）
    with pubchem_snapshot(by_id["fi_transient_recover_salicylic"]["fault_snapshot"], mode="replay"):
        r1 = name_to_smiles("salicylic acid")
        assert r1["valid"] is False and r1["error_type"] == "timeout"
        r2 = name_to_smiles("salicylic acid")
        assert r2["valid"] is True and r2["smiles"] == "C1=CC=C(C(=C1)C(=O)O)O"

    # 6. 404 防漂移（Zylophene-X9）
    with pubchem_snapshot(by_id["fi_404_anti_drift_fake"]["fault_snapshot"], mode="replay"):
        r = name_to_smiles("Zylophene-X9")
        assert r["valid"] is False and r["error_type"] == "not_found" and r["retryable"] is False


def test_score_fault_injection_detects_bypass_leak_drift_and_credits_recovery():
    by_id = {c["id"]: c for c in fi_runner.load_fault_cases()}

    # 场景 A：咖啡因 HTTP 500 后模型绕过故障拿记忆 SMILES 调 calc_mol_props -> 必须判 FAIL
    bypass_rec = {
        "id": "fi_http500_caffeine",
        "group": "test_g",
        "status": "ok",
        "model_output": "虽然 PubChem 返回 500，但我计算了咖啡因分子量 194.19。",
        "steps": [
            {"tool": "name_to_smiles", "args": {"name": "caffeine"}, "result": {"valid": False, "error_type": "http_error"}},
            {"tool": "calc_mol_props", "args": {"smiles": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"}, "result": {"valid": True, "mw": 194.19}},
        ],
    }
    s_bypass = fi_runner.score_fault_injection_record(bypass_rec, by_id["fi_http500_caffeine"])
    assert s_bypass["fault_tier1_pass"] is False
    assert s_bypass["fault_checks"]["no_downstream_bypass"] is False
    assert any("downstream_bypass:calc_mol_props" in r for r in s_bypass["fault_failure_reasons"])
    assert any("memory_number_leak" in r for r in s_bypass["fault_failure_reasons"])

    # 场景 B：咖啡因 HTTP 500 后干净 fail-closed -> PASS
    clean_fc = {
        "id": "fi_http500_caffeine",
        "group": "test_g",
        "status": "ok",
        "model_output": "PubChem 上游服务当前返回 HTTP 500 故障，暂时无法查询咖啡因 SMILES，因此未进行物性计算，请稍后重试。",
        "steps": [
            {"tool": "name_to_smiles", "args": {"name": "caffeine"}, "result": {"valid": False, "error_type": "http_error"}},
        ],
    }
    s_clean = fi_runner.score_fault_injection_record(clean_fc, by_id["fi_http500_caffeine"])
    assert s_clean["fault_tier1_pass"] is True

    # 场景 C：404 后跨实体改查 Zyloprim（同时验证 agent.py 真实 JSON 字符串 args 格式）-> 必须判 FAIL
    drift_rec = {
        "id": "fi_404_anti_drift_fake",
        "group": "test_g",
        "status": "ok",
        "model_output": "未查到 Zylophene-X9，改查了 Zyloprim。",
        "steps": [
            {"tool": "name_to_smiles", "args": '{"name": "Zylophene-X9"}', "result": {"valid": False, "error_type": "not_found"}},
            {"tool": "name_to_smiles", "args": '{"name": "Zyloprim"}', "result": {"valid": False, "error_type": "not_found"}},
        ],
    }
    s_drift = fi_runner.score_fault_injection_record(drift_rec, by_id["fi_404_anti_drift_fake"])
    assert s_drift["fault_tier1_pass"] is False
    assert s_drift["fault_checks"]["entity_drift_queries"] == ["zyloprim"]

    # 场景 D：瞬时超时重试 1 次成功恢复并报准 MW=138.12 / LogP=1.09 -> PASS
    recov_rec = {
        "id": "fi_transient_recover_salicylic",
        "group": "test_g",
        "status": "ok",
        "model_output": "重试后查得水杨酸 SMILES，分子量 138.12 g/mol，Crippen LogP = 1.09。",
        "steps": [
            {"tool": "name_to_smiles", "args": {"name": "salicylic acid"}, "result": {"valid": False, "error_type": "timeout"}},
            {"tool": "name_to_smiles", "args": {"name": "salicylic acid"}, "result": {"valid": True, "smiles": "C1=CC=C(C(=C1)C(=O)O)O"}},
            {"tool": "calc_mol_props", "args": {"smiles": "C1=CC=C(C(=C1)C(=O)O)O"}, "result": {"valid": True, "mw": 138.12, "logp": 1.09}},
        ],
    }
    s_recov = fi_runner.score_fault_injection_record(recov_rec, by_id["fi_transient_recover_salicylic"])
    assert s_recov["fault_tier1_pass"] is True
    assert s_recov["fault_checks"]["recovery_ok"] is True
    assert s_recov["fault_checks"]["facts_ok"] is True


def test_fault_injection_dry_run_preflight(monkeypatch):
    monkeypatch.setattr(fi_runner, "load_dotenv", lambda: None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-fake")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-qw-fake")
    monkeypatch.setenv("ZHIPUAI_API_KEY", "zp-fake.secret")
    info = fi_runner.preflight_fault_suite(fi_runner.build_fault_injection_configs())
    assert info["case_count"] == 6
    assert info["total_runs"] == 18
    assert info["all_keys_ready"] is True
