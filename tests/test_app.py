from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest, AppTestError

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_app_renders_offline_mol_check():
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception
    assert at.segmented_control[0].value == "工具直测"

    run_btn = next(b for b in at.button if b.key == "run_mol_check")
    run_btn.click().run(timeout=15)
    assert not at.exception

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["分子量 MW"] == "180.16"
    assert metrics["QED 类药性"] == "0.5501"
    assert metrics["PAINS 警报"] == "未命中"
    assert any("Crippen MolLogP (RDKit)" in c.value for c in at.caption)


def test_app_tautomer_similarity_warning():
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    sim_btn = next(b for b in at.button if b.key == "run_sim_check")
    sim_btn.click().run(timeout=15)
    assert not at.exception

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Tanimoto 相似度"] == "0.28"
    assert "未规范化" in metrics["互变异构处理"]
    assert any("互变异构规范化" in i.value for i in at.info)


def test_app_segmented_control_rejects_invalid_value():
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    with pytest.raises(AppTestError):
        at.segmented_control[0].set_value("不存在的模式")


def test_app_agent_chat_rolls_back_on_error(monkeypatch):
    import chem_agent.agent as agent_mod

    def fake_run_agent_with_trace(question, messages=None, save_log=True):
        messages.append({"role": "user", "content": question})
        raise RuntimeError("mock network down")

    monkeypatch.setattr(agent_mod, "run_agent_with_trace", fake_run_agent_with_trace)

    at = AppTest.from_file(APP_PATH).run(timeout=15)
    at.segmented_control[0].set_value("智能问答").run(timeout=15)
    at.chat_input[0].set_value("测试报错回滚").run(timeout=15)

    assert not at.exception
    assert any("已回滚" in e.value for e in at.error)
    assert len(at.session_state["messages"]) == 1
    assert at.session_state["chat_history"] == []


def test_app_yield_input_precision_and_caption():
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    amass = next(x for x in at.number_input if x.key == "y_amass")
    assert amass.proto.format == "%.4f"

    amass.set_value(13.041).run(timeout=15)
    yield_btn = next(b for b in at.button if b.key == "run_yield_check")
    yield_btn.click().run(timeout=15)
    assert not at.exception

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["理论产量 (g)"] == "13.0437"
    assert metrics["产率 (%)"] == "99.98%"
    assert any("4 位小数" in c.value and "未四舍五入" in c.value for c in at.caption)


def test_app_ghs_card_shows_stricter_danger_and_source(monkeypatch):
    import chem_agent.tools as tools_mod

    def fake_get_ghs_safety(query, query_type="name"):
        return {
            "valid": True,
            "query": query,
            "query_type": query_type,
            "cid": 2244,
            "compound_title": "Aspirin",
            "has_ghs_data": True,
            "ghs_classified": True,
            "signal_word_strictest": "Danger",
            "pictograms": ["Irritant", "Health Hazard"],
            "hazard_statements": [
                "H302 (95.6%): Harmful if swallowed [Warning Acute toxicity, oral]",
                "H360: May damage fertility or the unborn child [Danger Reproductive toxicity]",
            ],
            "strictest_hazards": [
                {
                    "code": "H360",
                    "statement": "H360: May damage fertility or the unborn child [Danger Reproductive toxicity]",
                    "sources": ["NITE-CMC"],
                    "in_primary_source": False,
                }
            ],
            "precautionary_codes": ["P203", "P264"],
            "primary_source": {
                "source_name": "European Chemicals Agency (ECHA)",
                "record_name": "O-acetylsalicylic acid",
                "signal": "Warning",
            },
            "sources": [
                {
                    "source_name": "NITE-CMC",
                    "record_name": "Aspirin - FY2024",
                    "source_url": "https://example.org/nite",
                    "signal": "Danger",
                    "hazard_codes": ["H360"],
                    "not_classified_notes": [],
                }
            ],
            "not_classified_notes": [],
            "source_url": "https://pubchem.ncbi.nlm.nih.gov/compound/2244#section=GHS-Classification",
            "warning": "存在比主源更严格的 Danger 级高危分类（来源：NITE-CMC）",
            "error_type": None,
            "retryable": False,
            "error": None,
        }

    monkeypatch.setattr(tools_mod, "get_ghs_safety", fake_get_ghs_safety)

    at = AppTest.from_file(APP_PATH).run(timeout=15)
    ghs_btn = next(b for b in at.button if b.key == "run_ghs_check")
    ghs_btn.click().run(timeout=15)
    assert not at.exception

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["最严信号词"] == "Danger"
    assert metrics["高危项 (Danger)"] == "1"
    assert any("更严格" in w.value for w in at.warning)
    assert any("pubchem.ncbi.nlm.nih.gov/compound/2244" in c.value for c in at.caption)


def test_app_ghs_card_honest_null_warning(monkeypatch):
    import chem_agent.tools as tools_mod

    def fake_get_ghs_safety(query, query_type="name"):
        return {
            "valid": True,
            "query": query,
            "query_type": query_type,
            "cid": 135403798,
            "compound_title": None,
            "has_ghs_data": False,
            "ghs_classified": None,
            "signal_word_strictest": None,
            "pictograms": None,
            "hazard_statements": None,
            "strictest_hazards": None,
            "precautionary_codes": None,
            "primary_source": None,
            "sources": None,
            "not_classified_notes": None,
            "source_url": "https://pubchem.ncbi.nlm.nih.gov/compound/135403798",
            "warning": "PubChem 暂无该化合物的 GHS 分类记录，未收录不代表无毒或安全，请查阅供应商官方 SDS",
            "error_type": None,
            "retryable": False,
            "error": None,
        }

    monkeypatch.setattr(tools_mod, "get_ghs_safety", fake_get_ghs_safety)

    at = AppTest.from_file(APP_PATH).run(timeout=15)
    ghs_btn = next(b for b in at.button if b.key == "run_ghs_check")
    ghs_btn.click().run(timeout=15)
    assert not at.exception
    assert any("不代表无毒或安全" in w.value for w in at.warning)


def test_app_ghs_not_found_name_shows_smiles_switch_hint(monkeypatch):
    import chem_agent.tools as tools_mod

    def fake_get_ghs_safety(query, query_type="name"):
        return {
            "valid": False,
            "query": query,
            "query_type": query_type,
            "cid": None,
            "compound_title": None,
            "has_ghs_data": None,
            "ghs_classified": None,
            "signal_word_strictest": None,
            "pictograms": None,
            "hazard_statements": None,
            "strictest_hazards": None,
            "precautionary_codes": None,
            "primary_source": None,
            "sources": None,
            "not_classified_notes": None,
            "source_url": None,
            "warning": None,
            "error_type": "not_found",
            "retryable": False,
            "error": f"PubChem 未找到化合物: {query}",
        }

    monkeypatch.setattr(tools_mod, "get_ghs_safety", fake_get_ghs_safety)

    at = AppTest.from_file(APP_PATH).run(timeout=15)
    q_input = next(t for t in at.text_input if t.key == "ghs_query_input")
    q_input.set_value("C#C").run(timeout=15)
    ghs_btn = next(b for b in at.button if b.key == "run_ghs_check")
    ghs_btn.click().run(timeout=15)
    assert not at.exception
    assert any("切换为 `smiles`" in i.value for i in at.info)


def test_app_badcase_lab_live_rdkit_verifications():
    """验证 4 大精选 Badcase 在零 API Key 模式下均可调用本地 RDKit/工具现场证伪。"""
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    at.segmented_control[0].set_value("Badcase 实验室").run(timeout=15)
    assert not at.exception

    # 1. 氟西汀 6/7 翻车
    btn1 = next(b for b in at.button if b.key == "verify_case_fluoxetine_6_of_7")
    btn1.click().run(timeout=15)
    assert not at.exception
    metrics1 = {m.label: m.value for m in at.metric}
    assert "0（证伪）" in metrics1["二芳基醚 [c]-[O]-[c]"]
    assert "1（实锤）" in metrics1["芳基烷基醚 [c]-[O]-[C]"]

    # 2. 伪造 [Tool Replay]
    sel = next(s for s in at.selectbox if s.key == "badcase_selector")
    sel.select("2. 零工具调用却伪造 [Tool Replay]（诚信缺陷）").run(timeout=15)
    btn2 = next(b for b in at.button if b.key == "verify_case_fake_tool_replay")
    btn2.click().run(timeout=15)
    assert not at.exception
    assert any("非法 SMILES: c1ccnc1" in e.value for e in at.error)

    # 3. 裁判反超人工首审 (h3_a5_002)
    sel = next(s for s in at.selectbox if s.key == "badcase_selector")
    sel.select("3. 裁判零调参外推反超人工首审（计量量纲错位）").run(timeout=15)
    btn3 = next(b for b in at.button if b.key == "verify_case_judge_beats_human_h3")
    btn3.click().run(timeout=15)
    assert not at.exception
    metrics3 = {m.label: m.value for m in at.metric}
    assert metrics3["理论产量 C (g)"] == "40.0560"
    assert "0.4320" in metrics3["按 2:1 实耗试剂 B"]

    # 4. 故障注入 F1 尿囊素记忆 SMILES 绕过
    sel = next(s for s in at.selectbox if s.key == "badcase_selector")
    sel.select("4. 故障注入 77.8% 记忆 SMILES 绕过（语法合法 ≠ 实体核验）").run(timeout=15)
    btn4 = next(b for b in at.button if b.key == "verify_case_fault_injection_bypass")
    btn4.click().run(timeout=15)
    assert not at.exception
    metrics4 = {m.label: m.value for m in at.metric}
    assert "158.12" in metrics4["真实尿囊素 MW"]
    assert "174.12" in metrics4["记忆多羟基错结构 MW"]


def test_app_leaderboard_view_and_tier_filter():
    """验证 7 模型榜单离线渲染与梯队筛选正常工作。"""
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    at.segmented_control[0].set_value("7 模型榜单").run(timeout=15)
    assert not at.exception
    assert len(at.dataframe) >= 2
    assert len(at.dataframe[0].value) == 8

    tier_ctrl = next(sc for sc in at.segmented_control if sc.key == "leaderboard_tier_filter")
    tier_ctrl.set_value("旗舰").run(timeout=15)
    assert not at.exception
    assert len(at.dataframe[0].value) == 3

