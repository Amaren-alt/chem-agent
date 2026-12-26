import requests
from chem_agent.tools import check_smiles, calc_mol_props, name_to_smiles, calc_tanimoto_similarity, calc_reaction_yield, calc_qed, check_pains, get_ghs_safety

def test_check_smiles_valid():
    res = check_smiles("OCC")
    assert res["valid"] is True
    assert res["canonical_smiles"] == "CCO"
    assert res["error"] is None

def test_check_smiles_invalid():
    res = check_smiles("AGH")
    assert res["valid"] is False
    assert res["canonical_smiles"] is None
    assert res["error"] == "非法 SMILES: AGH"

def test_check_smiles_empty():
    res = check_smiles("   ")
    assert res["valid"] is False
    assert res["canonical_smiles"] is None
    assert res["error"] == "SMILES 不能为空"

def test_check_smiles_with_space():
    res = check_smiles("CCO CCN")
    assert res["valid"] is False
    assert res["canonical_smiles"] is None
    assert res["error"] == "SMILES 不能包含空格或空白字符"


def test_calc_mol_props_aspirin():
    res = calc_mol_props("CC(=O)OC1=CC=CC=C1C(=O)O")
    assert res["valid"] is True
    assert res["mw"] == 180.16
    assert res["logp"] == 1.31
    assert res["logp_method"] == "Crippen MolLogP (RDKit)"
    assert res["hbd"] == 1
    assert res["hba"] == 3
    assert res["lipinski_pass"] is True
    assert res["is_salt_or_mixture"] is False
    assert res["warning"] is None
    assert res["error"] is None

def test_calc_mol_props_salt_warning():
    res = calc_mol_props("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]")
    assert res["valid"] is True
    assert res["mw"] == 202.14
    assert res["logp"] == -3.02
    assert res["is_salt_or_mixture"] is True
    assert "盐" in res["warning"]
    assert res["error"] is None

def test_calc_mol_props_non_string():
    res = calc_mol_props(None)
    assert res["valid"] is False
    assert res["is_salt_or_mixture"] is None
    assert res["warning"] is None
    assert "字符串" in res["error"]

def test_calc_mol_props_lipinski_fail():
    res = calc_mol_props("C" * 20)
    assert res["valid"] is True
    assert res["lipinski_pass"] is False

def test_calc_mol_props_invalid():
    res = calc_mol_props("NOT_A_SMILES")
    assert res["valid"] is False
    assert res["mw"] is None
    assert res["logp_method"] is None
    assert res["error"] is not None

def test_calc_mol_props_empty():
    res = calc_mol_props("   ")
    assert res["valid"] is False
    assert res["mw"] is None
    assert res["error"] is not None

def test_calc_mol_props_with_space():
    res = calc_mol_props("CCO CCN")
    assert res["valid"] is False
    assert res["mw"] is None
    assert res["error"] == "SMILES 不能包含空格或空白字符"


class FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self) -> dict:
        return self._payload


def test_name_to_smiles_aspirin(monkeypatch):
    def fake_get(url, timeout=None):
        assert "aspirin" in url
        assert timeout == 10
        return FakeResponse(
            200,
            {"PropertyTable": {"Properties": [{"ConnectivitySMILES": "CC(=O)OC1=CC=CC=C1C(=O)O"}]}},
        )

    monkeypatch.setattr(requests, "get", fake_get)
    res = name_to_smiles("aspirin")
    assert res["valid"] is True
    assert res["smiles"] == "CC(=O)OC1=CC=CC=C1C(=O)O"
    assert res["error"] is None

def test_name_to_smiles_not_found(monkeypatch):
    def fake_get(url, timeout=None):
        return FakeResponse(404)

    monkeypatch.setattr(requests, "get", fake_get)
    res = name_to_smiles("not_a_chemical_123")
    assert res["valid"] is False
    assert res["smiles"] is None
    assert res["error"] == "未找到化合物: not_a_chemical_123"

def test_name_to_smiles_server_error(monkeypatch):
    def fake_get(url, timeout=None):
        return FakeResponse(500)

    monkeypatch.setattr(requests, "get", fake_get)
    res = name_to_smiles("aspirin")
    assert res["valid"] is False
    assert res["smiles"] is None
    assert "500" in res["error"]

def test_name_to_smiles_timeout(monkeypatch):
    def fake_get(url, timeout=None):
        raise requests.Timeout("mock timeout")

    monkeypatch.setattr(requests, "get", fake_get)
    res = name_to_smiles("aspirin")
    assert res["valid"] is False
    assert res["smiles"] is None
    assert "网络请求失败" in res["error"]

def test_name_to_smiles_empty():
    res = name_to_smiles("   ")
    assert res["valid"] is False
    assert res["smiles"] is None
    assert res["error"] == "化合物名不能为空"

def test_name_to_smiles_url_encodes_special_chars(monkeypatch):
    captured = {}

    def fake_get(url, timeout=None):
        captured["url"] = url
        return FakeResponse(200, {"PropertyTable": {"Properties": [{"ConnectivitySMILES": "CCO"}]}})

    monkeypatch.setattr(requests, "get", fake_get)
    res = name_to_smiles("a/b #1%2")
    assert res["valid"] is True
    assert "a%2Fb%20%231%252" in captured["url"]

def test_name_to_smiles_bad_json_payload(monkeypatch):
    def fake_get(url, timeout=None):
        return FakeResponse(200, {"PropertyTable": {"Properties": [{}]}})

    monkeypatch.setattr(requests, "get", fake_get)
    res = name_to_smiles("aspirin")
    assert res["valid"] is False
    assert res["smiles"] is None
    assert "格式异常" in res["error"]

def test_tanimoto_identical():
    res = calc_tanimoto_similarity("CCO", "OCC")
    assert res["valid"] is True
    assert res["similarity"] == 1.0000
    assert res["tautomer_standardized"] is False
    assert res["error"] is None

def test_tanimoto_ethanol_propanol():
    res = calc_tanimoto_similarity("CCO", "CCCO")
    assert res["valid"] is True
    assert res["similarity"] == 0.5556
    assert res["tautomer_standardized"] is False
    assert res["error"] is None

def test_tanimoto_4_methylimidazole_tautomer():
    res = calc_tanimoto_similarity("Cc1c[nH]cn1", "Cc1cnc[nH]1")
    assert res["valid"] is True
    assert res["similarity"] == 0.28
    assert res["tautomer_standardized"] is False
    assert res["error"] is None

def test_tanimoto_invalid():
    res = calc_tanimoto_similarity("CCO", "CCO CCN")
    assert res["valid"] is False
    assert res["similarity"] is None
    assert res["tautomer_standardized"] is None
    assert "smiles2" in res["error"]
    assert "空格" in res["error"]

def test_reaction_yield_normal():
    res = calc_reaction_yield(10.0, 138.12, 180.16, 11.0)
    assert res["valid"] is True
    assert res["theoretical_yield_g"] == 13.0437
    assert res["percent_yield"] == 84.33
    assert res["warning"] is None
    assert res["error"] is None

def test_reaction_yield_stoich_ratio():
    res = calc_reaction_yield(10.0, 100.0, 50.0, 7.5, 2, 3)
    assert res["valid"] is True
    assert res["theoretical_yield_g"] == 7.50
    assert res["percent_yield"] == 100.00
    assert "恰好 100%" in res["warning"]
    assert res["error"] is None

def test_reaction_yield_rounding_boundary():
    # 99.996% 四舍五入展示为 100.0%，但真值 < 100，不应误触发 100% 预警
    below = calc_reaction_yield(10.0, 100.0, 100.0, 9.9996)
    assert below["valid"] is True
    assert below["percent_yield"] == 100.0
    assert below["warning"] is None

    # 100.004% 四舍五入展示为 100.0%，但真值 > 100，必须触发超 100% 预警
    above = calc_reaction_yield(10.0, 100.0, 100.0, 10.0004)
    assert above["valid"] is True
    assert above["percent_yield"] == 100.0
    assert "超过 100%" in above["warning"]

def test_reaction_yield_over_100():
    res = calc_reaction_yield(10.0, 100.0, 50.0, 10.0, 2, 3)
    assert res["valid"] is True
    assert res["theoretical_yield_g"] == 7.50
    assert res["percent_yield"] == 133.33
    assert res["warning"] == "产率超过 100%，可能含杂质或未充分干燥"
    assert res["error"] is None

def test_reaction_yield_invalid():
    res = calc_reaction_yield(10.0, 0, 50.0, 7.0, 2, 3)
    assert res["valid"] is False
    assert res["theoretical_yield_g"] is None
    assert res["percent_yield"] is None
    assert res["warning"] is None
    assert "大于 0" in res["error"]

def test_reaction_yield_invalid_2():
    res = calc_reaction_yield(10.0, 100.0, 50.0, -1, 2, 3)
    assert res["valid"] is False
    assert res["theoretical_yield_g"] is None
    assert res["percent_yield"] is None
    assert res["warning"] is None
    assert "负数" in res["error"]

def test_calc_qed_aspirin():
    res = calc_qed("CC(=O)Oc1ccccc1C(=O)O")
    assert res["valid"] is True
    assert res["qed"] == 0.5501
    assert res["is_salt_or_mixture"] is False
    assert res["warning"] is None
    assert res["error"] is None

def test_calc_qed_salt():
    res = calc_qed("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]")
    assert res["valid"] is True
    assert res["qed"] == 0.2907
    assert res["is_salt_or_mixture"] is True
    assert "盐" in res["warning"]
    assert res["error"] is None

def test_calc_qed_invalid():
    res = calc_qed("CCO CCN")
    assert res["valid"] is False
    assert res["qed"] is None
    assert res["is_salt_or_mixture"] is None
    assert res["warning"] is None
    assert "空格" in res["error"]

def test_check_pains_aspirin():
    res = check_pains("CC(=O)Oc1ccccc1C(=O)O")
    assert res["valid"] is True
    assert res["has_pains_alert"] is False
    assert res["matched_rules"] == []
    assert res["warning"] is None
    assert res["error"] is None

def test_check_pains_catechol():
    res = check_pains("Oc1ccccc1O")
    assert res["valid"] is True
    assert res["has_pains_alert"] is True
    assert res["matched_rules"] == ["catechol_A(92) [PAINS_B]"]
    assert "命中" in res["warning"]
    assert res["error"] is None

def test_check_pains_invalid():
    res = check_pains("   ")
    assert res["valid"] is False
    assert res["has_pains_alert"] is None
    assert res["matched_rules"] is None
    assert res["warning"] is None
    assert "空" in res["error"]


GHS_EXPECTED_KEYS = {
    "valid",
    "query",
    "query_type",
    "cid",
    "compound_title",
    "has_ghs_data",
    "ghs_classified",
    "signal_word_strictest",
    "pictograms",
    "hazard_statements",
    "strictest_hazards",
    "precautionary_codes",
    "primary_source",
    "sources",
    "not_classified_notes",
    "source_url",
    "warning",
    "error_type",
    "retryable",
    "error",
}


def _make_pug_view_payload(title: str, references: list[dict], infos: list[dict]) -> dict:
    return {
        "Record": {
            "RecordTitle": title,
            "Reference": references,
            "Section": [
                {
                    "TOCHeading": "Safety and Hazards",
                    "Section": [
                        {
                            "TOCHeading": "Hazards Identification",
                            "Section": [
                                {
                                    "TOCHeading": "GHS Classification",
                                    "Information": infos,
                                }
                            ],
                        }
                    ],
                }
            ],
        }
    }


def test_get_ghs_safety_highlights_stricter_danger_source(monkeypatch):
    # 模拟阿司匹林真实场景：ECHA 报 Warning，NITE-CMC 报更严 Danger (H334/H360)
    pug_payload = _make_pug_view_payload(
        title="Aspirin",
        references=[
            {
                "ReferenceNumber": 54,
                "SourceName": "European Chemicals Agency (ECHA)",
                "Name": "O-acetylsalicylic acid (EC: 200-064-1)",
                "URL": "https://chem.echa.europa.eu/substance-search?searchText=200-064-1",
            },
            {
                "ReferenceNumber": 173,
                "SourceName": "NITE-CMC",
                "Name": "Aspirin - FY2024 (Revised classification)",
                "URL": "https://www.chem-info.nite.go.jp/chem/english/ghs/24-jniosh-2042e.html",
            },
        ],
        infos=[
            {
                "ReferenceNumber": 54,
                "Name": "Pictogram(s)",
                "Value": {"StringWithMarkup": [{"String": " ", "Markup": [{"Type": "Icon", "Extra": "Irritant"}]}]},
            },
            {
                "ReferenceNumber": 54,
                "Name": "Signal",
                "Value": {"StringWithMarkup": [{"String": "Warning"}]},
            },
            {
                "ReferenceNumber": 54,
                "Name": "GHS Hazard Statements",
                "Value": {
                    "StringWithMarkup": [
                        {"String": "H302 (95.6%): Harmful if swallowed [Warning Acute toxicity, oral]"}
                    ]
                },
            },
            {
                "ReferenceNumber": 54,
                "Name": "Precautionary Statement Codes",
                "Value": {"StringWithMarkup": [{"String": "P264, P270, and P301+P317"}]},
            },
            {
                "ReferenceNumber": 173,
                "Name": "Pictogram(s)",
                "Value": {"StringWithMarkup": [{"String": " ", "Markup": [{"Type": "Icon", "Extra": "Health Hazard"}]}]},
            },
            {
                "ReferenceNumber": 173,
                "Name": "Signal",
                "Value": {"StringWithMarkup": [{"String": "Danger"}]},
            },
            {
                "ReferenceNumber": 173,
                "Name": "GHS Hazard Statements",
                "Value": {
                    "StringWithMarkup": [
                        {
                            "String": "H334: May cause allergy or asthma symptoms [Danger Sensitization, respiratory]",
                            "Markup": [{"Extra": "GHSDanger", "Type": "Color"}],
                        },
                        {
                            "String": "H360: May damage fertility or the unborn child [Danger Reproductive toxicity]",
                            "Markup": [{"Extra": "GHSDanger", "Type": "Color"}],
                        },
                    ]
                },
            },
        ],
    )

    def fake_get(url, timeout=None):
        if "/cids/JSON" in url:
            return FakeResponse(200, {"IdentifierList": {"CID": [2244]}})
        if "pug_view" in url:
            return FakeResponse(200, pug_payload)
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(requests, "get", fake_get)
    res = get_ghs_safety("aspirin")

    assert set(res.keys()) == GHS_EXPECTED_KEYS
    assert res["valid"] is True
    assert res["cid"] == 2244
    assert res["has_ghs_data"] is True
    assert res["ghs_classified"] is True
    assert res["signal_word_strictest"] == "Danger"
    assert res["primary_source"]["source_name"] == "European Chemicals Agency (ECHA)"
    assert res["primary_source"]["signal"] == "Warning"
    assert res["pictograms"] == ["Irritant", "Health Hazard"]
    assert res["precautionary_codes"] == ["P264", "P270", "P301+P317"]
    assert len(res["strictest_hazards"]) == 2
    assert {h["code"] for h in res["strictest_hazards"]} == {"H334", "H360"}
    assert all(h["in_primary_source"] is False for h in res["strictest_hazards"])
    assert "更严格" in res["warning"] and "NITE-CMC" in res["warning"]
    assert res["source_url"] == "https://pubchem.ncbi.nlm.nih.gov/compound/2244#section=GHS-Classification"
    assert res["primary_source"]["hazard_codes"] == ["H302 (95.6%)"]
    assert res["sources"][1]["record_name"] == "Aspirin - FY2024 (Revised classification)"
    assert res["sources"][1]["hazard_codes"] == ["H334", "H360"]


def test_get_ghs_safety_nacl_source_mismatch_warning(monkeypatch):
    # 模拟食盐真实场景：ECHA 89.2% 未分类 + CLP 串库偶氮染料 Danger，检验双提醒与 record_name 溯源
    pug_payload = _make_pug_view_payload(
        title="Sodium Chloride",
        references=[
            {
                "ReferenceNumber": 95,
                "SourceName": "Regulation (EC) No 1272/2008 of the European Parliament and of the Council",
                "Name": "product-by-process definition polyazodyestuff obtained by coupling...",
                "URL": "https://eur-lex.europa.eu/eli/reg/2008/1272/oj",
            },
            {
                "ReferenceNumber": 52,
                "SourceName": "European Chemicals Agency (ECHA)",
                "Name": "Sodium chloride (EC: 231-598-3)",
                "URL": "https://chem.echa.europa.eu/substance-search?searchText=231-598-3",
            },
        ],
        infos=[
            {
                "ReferenceNumber": 95,
                "Name": "Signal",
                "Value": {"StringWithMarkup": [{"String": "Danger"}]},
            },
            {
                "ReferenceNumber": 95,
                "Name": "GHS Hazard Statements",
                "Value": {"StringWithMarkup": [{"String": "H318: Causes serious eye damage [Danger Serious eye damage]"}]},
            },
            {
                "ReferenceNumber": 52,
                "Name": "Note",
                "Value": {
                    "StringWithMarkup": [
                        {"String": "This chemical does not meet GHS hazard criteria for 89.2% (1840 of 2063) of all reports."}
                    ]
                },
            },
            {
                "ReferenceNumber": 52,
                "Name": "Signal",
                "Value": {"StringWithMarkup": [{"String": "Warning"}]},
            },
            {
                "ReferenceNumber": 52,
                "Name": "GHS Hazard Statements",
                "Value": {"StringWithMarkup": [{"String": "H319 (10.8%): Causes serious eye irritation [Warning]"}]},
            },
        ],
    )

    def fake_get(url, timeout=None):
        if "/cids/JSON" in url:
            return FakeResponse(200, {"IdentifierList": {"CID": [5234]}})
        return FakeResponse(200, pug_payload)

    monkeypatch.setattr(requests, "get", fake_get)
    res = get_ghs_safety("sodium chloride")

    assert set(res.keys()) == GHS_EXPECTED_KEYS
    assert res["valid"] is True
    assert res["signal_word_strictest"] == "Danger"
    assert "89.2%" in res["warning"]
    assert "record_name" in res["warning"]
    assert any("polyazodyestuff" in s["record_name"] for s in res["sources"])


def test_get_ghs_safety_not_classified_water(monkeypatch):
    pug_payload = _make_pug_view_payload(
        title="Water",
        references=[
            {
                "ReferenceNumber": 87,
                "SourceName": "European Chemicals Agency (ECHA)",
                "Name": "Water",
                "URL": "https://chem.echa.europa.eu/",
            }
        ],
        infos=[
            {
                "ReferenceNumber": 87,
                "Name": "Note",
                "Value": {
                    "StringWithMarkup": [
                        {"String": "This chemical does not meet GHS hazard criteria for 99.5% (1866 of 1876) of all reports."}
                    ]
                },
            },
            {
                "ReferenceNumber": 87,
                "Name": "GHS Hazard Statements",
                "Value": {
                    "StringWithMarkup": [
                        {"String": "Not Classified"},
                        {"String": "Reported as not meeting GHS hazard criteria by 1866 of 1876 companies."},
                    ]
                },
            },
        ],
    )

    def fake_get(url, timeout=None):
        if "/cids/JSON" in url:
            return FakeResponse(200, {"IdentifierList": {"CID": [962]}})
        return FakeResponse(200, pug_payload)

    monkeypatch.setattr(requests, "get", fake_get)
    res = get_ghs_safety("water")

    assert set(res.keys()) == GHS_EXPECTED_KEYS
    assert res["valid"] is True
    assert res["has_ghs_data"] is True
    assert res["ghs_classified"] is False
    assert res["signal_word_strictest"] is None
    assert res["pictograms"] == []
    assert res["hazard_statements"] == []
    assert res["strictest_hazards"] == []
    assert any("99.5%" in n for n in res["not_classified_notes"])
    assert res["warning"] is None


def test_get_ghs_safety_honest_null_when_no_ghs_record(monkeypatch):
    def fake_get(url, timeout=None):
        if "/cids/JSON" in url:
            return FakeResponse(200, {"IdentifierList": {"CID": [135403798]}})
        if "pug_view" in url:
            return FakeResponse(404, {"Fault": {"Code": "PUGVIEW.NotFound"}})
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(requests, "get", fake_get)
    res = get_ghs_safety("rare_compound")

    assert set(res.keys()) == GHS_EXPECTED_KEYS
    assert res["valid"] is True
    assert res["cid"] == 135403798
    assert res["has_ghs_data"] is False
    assert res["ghs_classified"] is None
    assert res["signal_word_strictest"] is None
    assert res["pictograms"] is None
    assert res["hazard_statements"] is None
    assert res["retryable"] is False
    assert res["error"] is None
    assert "不代表无毒或安全" in res["warning"]
    assert res["source_url"] == "https://pubchem.ncbi.nlm.nih.gov/compound/135403798"


def test_get_ghs_safety_smiles_mode_and_local_reject(monkeypatch):
    called = {"post": 0, "get": 0}

    def fake_post(url, data=None, timeout=None):
        called["post"] += 1
        assert data == {"smiles": "CCO"}
        return FakeResponse(200, {"IdentifierList": {"CID": [702]}})

    def fake_get(url, timeout=None):
        called["get"] += 1
        return FakeResponse(404)

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(requests, "get", fake_get)

    bad = get_ghs_safety("CCO CCN", query_type="smiles")
    assert set(bad.keys()) == GHS_EXPECTED_KEYS
    assert bad["valid"] is False
    assert bad["error_type"] == "invalid_smiles"
    assert bad["retryable"] is False
    assert called["post"] == 0 and called["get"] == 0

    ok = get_ghs_safety("OCC", query_type="smiles")
    assert set(ok.keys()) == GHS_EXPECTED_KEYS
    assert ok["valid"] is True
    assert ok["cid"] == 702
    assert ok["has_ghs_data"] is False
    assert called["post"] == 1 and called["get"] == 1


def test_get_ghs_safety_errors_and_retryable_flags(monkeypatch):
    # 非法入参
    r_type = get_ghs_safety(123)
    assert set(r_type.keys()) == GHS_EXPECTED_KEYS
    assert r_type["valid"] is False and r_type["error_type"] == "invalid_type" and r_type["retryable"] is False

    r_empty = get_ghs_safety("   ")
    assert set(r_empty.keys()) == GHS_EXPECTED_KEYS
    assert r_empty["valid"] is False and r_empty["error_type"] == "empty_input" and r_empty["retryable"] is False

    r_qtype = get_ghs_safety("methanol", query_type="cas")
    assert set(r_qtype.keys()) == GHS_EXPECTED_KEYS
    assert r_qtype["valid"] is False and r_qtype["error_type"] == "invalid_query_type" and r_qtype["retryable"] is False

    # CID=[0] 视作未找到
    monkeypatch.setattr(requests, "get", lambda url, timeout=None: FakeResponse(200, {"IdentifierList": {"CID": [0]}}))
    r_zero = get_ghs_safety("unknown_mol")
    assert set(r_zero.keys()) == GHS_EXPECTED_KEYS
    assert r_zero["valid"] is False and r_zero["error_type"] == "not_found" and r_zero["retryable"] is False

    # 超时应标 retryable=True
    def raise_timeout(url, timeout=None):
        raise requests.Timeout("mock timeout")

    monkeypatch.setattr(requests, "get", raise_timeout)
    r_to = get_ghs_safety("methanol")
    assert set(r_to.keys()) == GHS_EXPECTED_KEYS
    assert r_to["valid"] is False and r_to["error_type"] == "timeout" and r_to["retryable"] is True

    # 503 应标 retryable=True
    monkeypatch.setattr(requests, "get", lambda url, timeout=None: FakeResponse(503))
    r_503 = get_ghs_safety("methanol")
    assert set(r_503.keys()) == GHS_EXPECTED_KEYS
    assert r_503["valid"] is False and r_503["error_type"] == "http_error" and r_503["retryable"] is True

    # 畸形 JSON 应标 bad_response 且 retryable=False
    monkeypatch.setattr(requests, "get", lambda url, timeout=None: FakeResponse(200, {"unexpected": 1}))
    r_bad = get_ghs_safety("methanol")
    assert set(r_bad.keys()) == GHS_EXPECTED_KEYS
    assert r_bad["valid"] is False and r_bad["error_type"] == "bad_response" and r_bad["retryable"] is False


def test_name_to_smiles_structured_error_type_and_retryable_isomorphic(monkeypatch):
    expected_keys = {"valid", "smiles", "error_type", "retryable", "error"}

    r_type = name_to_smiles(123)
    assert set(r_type.keys()) == expected_keys
    assert r_type["error_type"] == "invalid_type" and r_type["retryable"] is False

    r_empty = name_to_smiles(" ")
    assert set(r_empty.keys()) == expected_keys
    assert r_empty["error_type"] == "empty_input" and r_empty["retryable"] is False

    monkeypatch.setattr(requests, "get", lambda url, timeout=None: FakeResponse(404))
    r_404 = name_to_smiles("ghost_drug")
    assert set(r_404.keys()) == expected_keys
    assert r_404["error_type"] == "not_found" and r_404["retryable"] is False

    monkeypatch.setattr(requests, "get", lambda url, timeout=None: FakeResponse(429))
    r_429 = name_to_smiles("methanol")
    assert set(r_429.keys()) == expected_keys
    assert r_429["error_type"] == "http_error" and r_429["retryable"] is True

    def raise_to(url, timeout=None):
        raise requests.Timeout("simulated timeout")

    monkeypatch.setattr(requests, "get", raise_to)
    r_to = name_to_smiles("methanol")
    assert set(r_to.keys()) == expected_keys
    assert r_to["error_type"] == "timeout" and r_to["retryable"] is True

    monkeypatch.setattr(
        requests,
        "get",
        lambda url, timeout=None: FakeResponse(200, {"PropertyTable": {"Properties": [{"ConnectivitySMILES": "CO"}]}}),
    )
    r_ok = name_to_smiles("methanol")
    assert set(r_ok.keys()) == expected_keys
    assert r_ok["valid"] is True and r_ok["error_type"] is None and r_ok["retryable"] is False


def test_pubchem_snapshot_record_replay_and_fault_injection(tmp_path, monkeypatch):
    import json
    import pytest
    from chem_agent.tools import PubChemSnapshotMissError, _pubchem_snapshot_key, pubchem_snapshot

    snap_file = tmp_path / "pubchem_snap.json"

    def fake_get(url, timeout=None):
        return FakeResponse(200, {"PropertyTable": {"Properties": [{"ConnectivitySMILES": "CO"}]}})

    monkeypatch.setattr(requests, "get", fake_get)
    with pubchem_snapshot(snap_file, mode="record") as rec_stats:
        res_rec = name_to_smiles("methanol")
    assert res_rec["valid"] is True and res_rec["smiles"] == "CO"
    assert rec_stats["recorded"] == 1
    assert snap_file.exists()

    # 切回严格 replay 模式并切断真实网络，验证 100% 离线复现与未命中 fail-fast
    def forbid_net(*args, **kwargs):
        raise AssertionError("严格 replay 模式不应触网")

    monkeypatch.setattr(requests, "get", forbid_net)
    with pubchem_snapshot(snap_file, mode="replay") as rep_stats:
        res_rep = name_to_smiles("methanol")
    assert res_rep == res_rec
    assert rep_stats["hits"] == 1

    with pubchem_snapshot(snap_file, mode="replay"):
        with pytest.raises(PubChemSnapshotMissError):
            name_to_smiles("acetone")

    # 注入超时故障条目，验证快照机制可直接用于离线 Mock 故障恢复测试
    entries = json.loads(snap_file.read_text(encoding="utf-8"))
    fault_url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/timeout_mol/property/CanonicalSMILES/JSON"
    entries[_pubchem_snapshot_key("GET", fault_url)] = {"error": "timeout", "message": "injected timeout"}
    snap_file.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")

    with pubchem_snapshot(snap_file, mode="replay"):
        res_fault = name_to_smiles("timeout_mol")
    assert res_fault["valid"] is False
    assert res_fault["error_type"] == "timeout"
    assert res_fault["retryable"] is True