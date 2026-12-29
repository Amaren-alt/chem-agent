"""裁判侧确定性 RDKit/PubChem 校验工具离线单元测试（0 外网请求、0 付费 API 消耗）。"""

from __future__ import annotations

import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from chem_agent.judge_tools import (
    JUDGE_VERIFIER_TOOLS,
    execute_judge_tool,
    verify_compare_smiles,
    verify_ghs_classification,
    verify_inspect_molecule,
    verify_pubchem_record,
    verify_substructure_smarts,
)
from chem_agent.tools import PubChemSnapshotMissError, _pubchem_snapshot_key, pubchem_snapshot


def test_verify_inspect_molecule_chiral_rings_elements_and_functional_groups():
    # 1) 对称环己烷季碳（1-氨甲基环己基乙酸）：四面体手性中心必须为 0，含游离伯胺与羧酸
    sym_res = verify_inspect_molecule("NCC1(CC(=O)O)CCCCC1")
    assert sym_res["valid"] is True
    assert sym_res["chiral_center_count"] == 0
    assert sym_res["ring_sizes"] == [6]
    assert sym_res["functional_group_counts"]["primary_amine_non_amide"] == 1
    assert sym_res["functional_group_counts"]["carboxylic_acid"] == 1
    assert sym_res["functional_group_counts"]["amide"] == 0

    # 2) 酰胺 + 单手性中心（乙基取代吡咯烷酮酰胺结构）：手性中心 = 1，酰胺 = 2，游离伯胺 = 0
    amide_res = verify_inspect_molecule("CC[C@@H](C(N)=O)N1CCCC1=O")
    assert amide_res["valid"] is True
    assert amide_res["chiral_center_count"] == 1
    assert amide_res["ring_sizes"] == [5]
    assert amide_res["functional_group_counts"]["primary_amine_non_amide"] == 0
    assert amide_res["functional_group_counts"]["amide"] == 2

    # 3) 芳基-烷基醚（绝非二芳基醚）：精准区分 diaryl_ether=0 vs aryl_alkyl_ether=1
    ether_res = verify_inspect_molecule("CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1")
    assert ether_res["valid"] is True
    assert ether_res["functional_group_counts"]["diaryl_ether"] == 0
    assert ether_res["functional_group_counts"]["aryl_alkyl_ether"] == 1
    assert ether_res["functional_group_counts"]["secondary_amine_non_amide"] == 1
    assert ether_res["element_counts"]["F"] == 3

    # 4) 含硫环丁砜：元素计数明确含 S，环元数为 [5]，含 sulfone
    sulfone_res = verify_inspect_molecule("O=S1(=O)CCCC1")
    assert sulfone_res["valid"] is True
    assert sulfone_res["element_counts"]["S"] == 1
    assert sulfone_res["ring_sizes"] == [5]
    assert sulfone_res["functional_group_counts"]["sulfone"] == 1

    # 5) 红队 P0-1 回归：酚羟基 2 原子锚定防 2x 翻倍计数
    assert verify_inspect_molecule("Oc1ccccc1")["functional_group_counts"]["phenolic_hydroxyl"] == 1
    assert verify_inspect_molecule("CC(=O)Nc1ccc(O)cc1")["functional_group_counts"]["phenolic_hydroxyl"] == 1
    assert verify_inspect_molecule("Oc1ccccc1O")["functional_group_counts"]["phenolic_hydroxyl"] == 2
    assert (
        verify_inspect_molecule("CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O")["functional_group_counts"][
            "phenolic_hydroxyl"
        ]
        == 1
    )

    # 6) 红队 P0-2 & P1-1 回归：非手性桥环/顺反中心不误报手性、盐酸盐不误报有机卤素、尿素不误报酰胺、酸酐不误报酯
    aman_hcl = verify_inspect_molecule("NC12CC3CC(CC(C3)C1)C2.Cl")
    assert aman_hcl["chiral_center_count"] == 0
    assert aman_hcl["functional_group_counts"]["organic_halogen"] == 0
    assert aman_hcl["is_salt_or_mixture"] is True and aman_hcl["warning"] is not None
    assert verify_inspect_molecule("C1C2CC3CC1CC(C2)C3")["chiral_center_count"] == 0
    assert verify_inspect_molecule("CC1CCC(C)CC1")["chiral_center_count"] == 0

    urea_res = verify_inspect_molecule("NC(=O)N")
    assert urea_res["functional_group_counts"]["amide"] == 0
    assert urea_res["functional_group_counts"]["urea"] == 1
    assert verify_inspect_molecule("CC(=O)OC(=O)C")["functional_group_counts"]["ester"] == 0
    assert verify_inspect_molecule("CCOC(=O)C")["functional_group_counts"]["ester"] == 1
    assert verify_inspect_molecule("CC(=O)OC1=CC=CC=C1C(=O)O")["functional_group_counts"]["ester"] == 1
    assert verify_inspect_molecule("COC=O")["functional_group_counts"]["ester"] == 1
    assert verify_inspect_molecule("CCOC(=O)OCC")["functional_group_counts"]["ester"] == 0
    assert verify_inspect_molecule("[NH3+]CC(=O)[O-]")["functional_group_counts"]["carboxylic_acid"] == 1
    assert verify_inspect_molecule("Fc1ccccc1")["functional_group_counts"]["organic_halogen"] == 1

    # 7) 异常输入拦截与同构返回
    ok_keys = set(sym_res.keys())
    for bad in ("", "   ", "CO CCO", "not_a_smiles", 123):
        bad_res = verify_inspect_molecule(bad)  # type: ignore[arg-type]
        assert bad_res["valid"] is False
        assert bad_res["error"] is not None
        assert set(bad_res.keys()) == ok_keys


def test_verify_compare_smiles_equivalence_ring_size_and_isomers():
    # 芳香写法 vs Kekulé 写法完全等价
    same = verify_compare_smiles("c1ccccc1O", "OC1=CC=CC=C1")
    assert same["valid"] is True
    assert same["exact_inchikey27_match"] is True
    assert same["connectivity_inchikey14_match"] is True
    assert same["relation"] == "exact_same_molecule"
    assert same["tanimoto_ecfp4"] == 1.0

    # 5 元环 vs 6 元环（一眼抓出错误括号别名）
    diff_ring = verify_compare_smiles("O1CCNC1", "O1CCNCC1")
    assert diff_ring["valid"] is True
    assert diff_ring["formula_match"] is False
    assert diff_ring["ring_sizes_a"] == [5]
    assert diff_ring["ring_sizes_b"] == [6]
    assert diff_ring["relation"] == "different_compounds"

    # 位置异构体（分子式同但连接不同）
    iso = verify_compare_smiles("Cc1ccc(C(C)C)c(O)c1", "Cc1ccc(C(C)C)cc1O")
    assert iso["valid"] is True
    assert iso["formula_match"] is True
    assert iso["connectivity_inchikey14_match"] is False
    assert iso["relation"] == "constitutional_isomers"


def test_verify_substructure_smarts_and_errors():
    hit = verify_substructure_smarts("c1ccccc1Oc2ccccc2", "[c][OX2H0][c]")
    assert hit["valid"] is True
    assert hit["matched"] is True
    assert hit["match_count"] == 1

    miss = verify_substructure_smarts("COc1ccccc1", "[c][OX2H0][c]")
    assert miss["valid"] is True
    assert miss["matched"] is False
    assert miss["match_count"] == 0

    bad_smarts = verify_substructure_smarts("CCO", "[invalid_smarts")
    assert bad_smarts["valid"] is False
    assert "SMARTS" in bad_smarts["error"]


def test_verify_pubchem_record_offline_mock_and_snapshot_replay(monkeypatch, tmp_path: Path):
    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    def _fake_get(url: str, timeout: int = 10):
        if "/cid/887/" in url:
            return _FakeResp(
                200,
                {
                    "PropertyTable": {
                        "Properties": [
                            {
                                "CID": 887,
                                "IUPACName": "methanol",
                                "MolecularFormula": "CH4O",
                                "MolecularWeight": "32.04",
                                "ConnectivitySMILES": "CO",
                                "SMILES": "CO",
                            }
                        ]
                    }
                },
            )
        if "/name/missing_fake_chem/" in url:
            return _FakeResp(404, {"Fault": {"Message": "Not found"}})
        return _FakeResp(503, {"Fault": {"Message": "Busy"}})

    def _fake_post(url: str, data: dict | None = None, timeout: int = 10):
        smi = (data or {}).get("smiles")
        if smi == "CO":
            return _FakeResp(200, {"IdentifierList": {"CID": [887]}})
        # PubChem 未命中 SMILES 时的假 200 CID=[0] 坑
        return _FakeResp(200, {"IdentifierList": {"CID": [0]}})

    monkeypatch.setattr("chem_agent.tools.requests.get", _fake_get)
    monkeypatch.setattr("chem_agent.tools.requests.post", _fake_post)

    # 1) 按 CID 查询
    r_cid = verify_pubchem_record("887", query_type="cid")
    assert r_cid["valid"] is True
    assert r_cid["cid"] == 887
    assert r_cid["iupac_name"] == "methanol"
    assert r_cid["inchikey14"] == "OKKJLVBELUTLKV"

    # 2) 按 SMILES POST 查询 + 拦截 CID=[0]
    r_smi = verify_pubchem_record("CO", query_type="smiles")
    assert r_smi["valid"] is True and r_smi["cid"] == 887
    r_zero = verify_pubchem_record("CC(=O)C", query_type="smiles")
    assert r_zero["valid"] is False and r_zero["error_type"] == "not_found"

    # 3) 404 vs 503 vs 非法 CID
    r_404 = verify_pubchem_record("missing_fake_chem", query_type="name")
    assert r_404["valid"] is False and r_404["error_type"] == "not_found" and r_404["retryable"] is False
    r_503 = verify_pubchem_record("other_chem", query_type="name")
    assert r_503["valid"] is False and r_503["error_type"] == "http_error" and r_503["retryable"] is True
    r_bad_cid = verify_pubchem_record("not_digits", query_type="cid")
    assert r_bad_cid["valid"] is False and r_bad_cid["error_type"] == "invalid_cid"

    # 4) 严格回放快照命中与缺键 fail-fast（execute_judge_tool 绝不吞 PubChemSnapshotMissError）
    prop_url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/887/property/"
        "IUPACName,MolecularFormula,MolecularWeight,CanonicalSMILES,IsomericSMILES,InChIKey/JSON"
    )
    snap_path = tmp_path / "judge_snap.json"
    snap_path.write_text(
        json.dumps(
            {
                _pubchem_snapshot_key("GET", prop_url): {
                    "status_code": 200,
                    "payload": {
                        "PropertyTable": {
                            "Properties": [
                                {
                                    "CID": 887,
                                    "IUPACName": "methanol",
                                    "MolecularFormula": "CH4O",
                                    "MolecularWeight": "32.04",
                                    "ConnectivitySMILES": "CO",
                                }
                            ]
                        }
                    },
                    "bad_json": False,
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    def _forbid_network(*args, **kwargs):
        raise AssertionError("严格回放模式下禁止触网")

    monkeypatch.setattr("chem_agent.tools.requests.get", _forbid_network)
    with pubchem_snapshot(snap_path, mode="replay") as stats:
        hit = execute_judge_tool("verify_pubchem_record", '{"query": "887", "query_type": "cid"}')
        assert hit["valid"] is True and hit["cid"] == 887
        assert stats["hits"] == 1
        with pytest.raises(PubChemSnapshotMissError):
            execute_judge_tool("verify_pubchem_record", '{"query": "9999", "query_type": "cid"}')


def test_verify_ghs_classification_delegates_and_executor_guards(monkeypatch):
    monkeypatch.setattr(
        "chem_agent.judge_tools.get_ghs_safety",
        lambda query, query_type="name": {
            "valid": True,
            "query": query,
            "query_type": query_type,
            "primary_signal_word": "Danger",
        },
    )
    res = verify_ghs_classification("methanol", query_type="name")
    assert res["valid"] is True and res["primary_signal_word"] == "Danger"

    # 执行器 3 层防崩
    assert execute_judge_tool("nonexistent", "{}")["error_type"] == "unknown_tool"
    assert execute_judge_tool("verify_inspect_molecule", "{bad")["error_type"] == "invalid_json"
    assert execute_judge_tool("verify_inspect_molecule", '{"wrong": 1}')["error_type"] == "invalid_args"


def test_judge_tools_schema_no_leak_and_zero_code_eval():
    schema_str = json.dumps(JUDGE_VERIFIER_TOOLS, ensure_ascii=False).lower()
    for leaked in ("aspirin", "ibuprofen", "colchicine", "warfarin", "gabapentin", "levetiracetam"):
        assert leaked not in schema_str

    src_path = Path(__file__).resolve().parent.parent / "src" / "chem_agent" / "judge_tools.py"
    src_text = src_path.read_text(encoding="utf-8")
    assert not re.search(r"\b(eval|exec|parse_expr|sympify)\s*\(", src_text)
