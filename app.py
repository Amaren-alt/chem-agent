"""ChemAgent Streamlit 网页 Demo：离线化学工具台、Badcase 交互实验室、7 模型榜单与在线多步问答。"""

import json
import os
from pathlib import Path
import streamlit as st

from chem_agent.agent import SYSTEM_PROMPT, TOOL_MAP, run_agent_with_trace
from chem_agent.judge_tools import verify_inspect_molecule, verify_substructure_smarts
from chem_agent.showcase_data import CURATED_BADCASES, JUDGE_EVOLUTION_ROWS, LEADERBOARD_V11
from chem_agent.tools import (
    calc_mol_props,
    calc_qed,
    calc_reaction_yield,
    calc_tanimoto_similarity,
    check_pains,
    check_smiles,
    get_ghs_safety,
)

ASSETS_DIR = Path(__file__).resolve().parent / "docs" / "assets"


def render_tool_card(tool_name: str, result: dict, input_smiles: str = "") -> None:
    """根据工具返回值渲染结构化结果卡片。"""
    if not result.get("valid"):
        st.error(f"`{tool_name}` 校验/执行失败：{result.get('error')}")
        if (
            tool_name == "get_ghs_safety"
            and result.get("error_type") == "not_found"
            and result.get("query_type") == "name"
        ):
            st.info("提示：当前按英文名称（`name`）检索；若输入的是 SMILES（如 `C#C`、`CCO`），请将右侧「查询类型」切换为 `smiles`。")
        return

    if tool_name == "calc_mol_props":
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("分子量 MW", result["mw"])
        c2.metric("LogP", result["logp"])
        c3.metric("HBD", result["hbd"])
        c4.metric("HBA", result["hba"])
        c5.metric("Lipinski", "通过" if result["lipinski_pass"] else "未通过")
        st.caption(f"LogP 算法来源：{result.get('logp_method')}")
        if result.get("warning"):
            st.warning(result["warning"])
        elif "." in input_smiles:
            st.warning("检测到盐/多片段（含 `.`）：当前物性与 LogP 按全片段原样计算，可能偏离母体游离态。")

    elif tool_name == "calc_qed":
        c1, c2 = st.columns(2)
        c1.metric("QED 类药性", result["qed"])
        c2.metric("盐/多片段", "是" if result["is_salt_or_mixture"] else "否")
        if result.get("warning"):
            st.warning(result["warning"])

    elif tool_name == "check_pains":
        rules = result.get("matched_rules") or []
        c1, c2 = st.columns(2)
        c1.metric("PAINS 警报", "命中" if result["has_pains_alert"] else "未命中")
        c2.metric("命中规则数", len(rules))
        if rules:
            st.write("命中规则：", "、".join(rules))
        st.caption(f"规则来源：{result.get('rule_source')}")
        if result.get("warning"):
            st.warning(result["warning"])

    elif tool_name == "calc_tanimoto_similarity":
        c1, c2 = st.columns(2)
        c1.metric("Tanimoto 相似度", result["similarity"])
        std_flag = "已规范化" if result.get("tautomer_standardized") else "未规范化（原始结构）"
        c2.metric("互变异构处理", std_flag)
        if not result.get("tautomer_standardized"):
            st.info("提示：当前 Morgan 指纹 (ECFP4, r=2, 2048 bit) 按原始结构计算，未做互变异构规范化。")

    elif tool_name == "calc_reaction_yield":
        c1, c2 = st.columns(2)
        c1.metric("理论产量 (g)", f"{result['theoretical_yield_g']:.4f}")
        c2.metric("产率 (%)", f"{result['percent_yield']:.2f}%")
        st.caption("注：理论产量保留 4 位小数（与称量输入精度一致）；产率基于未四舍五入的理论产量浮点真值计算，展示保留 2 位小数。")
        if result.get("warning"):
            st.warning(result["warning"])

    elif tool_name == "get_ghs_safety":
        if result.get("has_ghs_data") is False:
            st.warning(result.get("warning") or "PubChem 暂无该化合物的 GHS 分类记录，未收录不代表无毒或安全。")
            if result.get("source_url"):
                st.caption(f"PubChem 页面（CID {result.get('cid')}）：{result['source_url']}")
            return

        if result.get("ghs_classified") is False:
            c1, c2 = st.columns(2)
            c1.metric("GHS 分类状态", "未分类 (Not Classified)")
            c2.metric("PubChem CID", str(result.get("cid") or "-"))
            for note in result.get("not_classified_notes") or []:
                st.info(note)
            if result.get("source_url"):
                st.caption(f"数据溯源：{result['source_url']}")
            return

        strictest_hazards = result.get("strictest_hazards") or []
        pictograms = result.get("pictograms") or []
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("最严信号词", result.get("signal_word_strictest") or "无")
        c2.metric("象形图数", len(pictograms))
        c3.metric("高危项 (Danger)", len(strictest_hazards))
        c4.metric("PubChem CID", str(result.get("cid") or "-"))

        if result.get("warning"):
            st.warning(result["warning"])

        if pictograms:
            st.write("象形图：", "、".join(pictograms))

        if strictest_hazards:
            st.markdown("**高危分类预警（高危不隐藏）**")
            for item in strictest_hazards:
                badge = "主源含此项" if item.get("in_primary_source") else "非主源补充高危"
                src_txt = " / ".join(item.get("sources") or [])
                st.markdown(f"- `{item.get('code')}`（{badge}｜{src_txt}）：{item.get('statement')}")

        hazards = result.get("hazard_statements") or []
        if hazards:
            st.markdown("**汇总危险说明 (H Statements)**")
            for stmt in hazards:
                st.markdown(f"- {stmt}")

        pcodes = result.get("precautionary_codes") or []
        if pcodes:
            st.caption(f"防护措施代码（P-codes，共 {len(pcodes)} 项）：" + ", ".join(pcodes))

        sources = result.get("sources") or []
        if sources:
            with st.expander(f"查看各机构原始来源明细（{len(sources)} 条，含 record_name 防串库）", expanded=False):
                for src in sources:
                    title_part = f"｜`{src.get('record_name')}`" if src.get("record_name") else ""
                    st.markdown(
                        f"**{src.get('source_name')}**{title_part} — 信号词：`{src.get('signal') or '无'}`"
                    )
                    if src.get("source_url"):
                        st.caption(f"来源链接：{src['source_url']}")
                    for n in src.get("not_classified_notes") or []:
                        st.caption(f"说明：{n}")
                    hcodes = src.get("hazard_codes") or []
                    if hcodes:
                        st.markdown("  - H 码：" + "、".join(f"`{c}`" for c in hcodes))

        if result.get("source_url"):
            st.caption(f"PubChem 原始溯源：{result['source_url']}")


def render_tool_playground() -> None:
    """工具直测面板（前 3 页纯本地离线；GHS 页直连 PubChem，无需大模型 API Key）。"""
    tab_mol, tab_sim, tab_yield, tab_ghs = st.tabs(["分子体检", "结构相似度", "反应产率", "GHS 安全检索"])

    with tab_mol:
        smiles = st.text_input(
            "输入 SMILES",
            value="CC(=O)OC1=CC=CC=C1C(=O)O",
            key="mol_smiles_input",
            help="默认示例为阿司匹林；可改为儿茶酚 Oc1ccccc1O 或阿司匹林钠盐测试警报。",
        )
        if st.button("运行分子体检", key="run_mol_check"):
            props = calc_mol_props(smiles)
            qed_res = calc_qed(smiles)
            pains_res = check_pains(smiles)

            st.subheader("物性与 Lipinski 五规则")
            render_tool_card("calc_mol_props", props, input_smiles=smiles)
            st.divider()
            st.subheader("定量类药性 (QED)")
            render_tool_card("calc_qed", qed_res)
            st.divider()
            st.subheader("PAINS 干扰结构筛查")
            render_tool_card("check_pains", pains_res)

    with tab_sim:
        col1, col2 = st.columns(2)
        with col1:
            s1 = st.text_input("SMILES 1", value="Cc1c[nH]cn1", key="sim_s1")
        with col2:
            s2 = st.text_input("SMILES 2", value="Cc1cnc[nH]1", key="sim_s2")
        st.caption("默认示例为 4-甲基咪唑的两种互变异构体，用于直观展示未做互变异构规范化时的差异。")
        if st.button("计算相似度", key="run_sim_check"):
            sim_res = calc_tanimoto_similarity(s1, s2)
            render_tool_card("calc_tanimoto_similarity", sim_res)

    with tab_yield:
        c1, c2 = st.columns(2)
        with c1:
            reactant_mass = st.number_input("反应物质量 (g)", value=10.0, step=0.01, format="%.4f", key="y_rmass")
            reactant_mw = st.number_input("反应物分子量 (g/mol)", value=138.12, step=0.01, format="%.4f", key="y_rmw")
            reactant_coeff = st.number_input("反应物计量系数", value=1.0, step=1.0, format="%.2f", key="y_rcoeff")
        with c2:
            actual_mass = st.number_input("实际产量 (g)", value=11.0, step=0.01, format="%.4f", key="y_amass")
            product_mw = st.number_input("产物分子量 (g/mol)", value=180.16, step=0.01, format="%.4f", key="y_pmw")
            product_coeff = st.number_input("产物计量系数", value=1.0, step=1.0, format="%.2f", key="y_pcoeff")

        if st.button("计算产率", key="run_yield_check"):
            yield_res = calc_reaction_yield(
                reactant_mass_g=reactant_mass,
                reactant_mw=reactant_mw,
                product_mw=product_mw,
                actual_mass_g=actual_mass,
                reactant_coeff=reactant_coeff,
                product_coeff=product_coeff,
            )
            render_tool_card("calc_reaction_yield", yield_res)

    with tab_ghs:
        c1, c2 = st.columns([3, 1])
        with c1:
            ghs_query = st.text_input(
                "输入化合物英文名或 SMILES",
                value="methanol",
                key="ghs_query_input",
                help="默认示例为 methanol；也可查 aspirin（看 ECHA vs NITE-CMC 高危分歧）、water（未分类）或切 SMILES 查询。",
            )
        with c2:
            ghs_qtype = st.selectbox(
                "查询类型",
                options=["name", "smiles"],
                index=0,
                key="ghs_query_type",
            )
        st.caption("直连 PubChem PUG View（无需大模型 API Key），并列展示主源共识与全源最严高危分类。")
        if st.button("检索 GHS 安全数据", key="run_ghs_check"):
            with st.spinner("正在向 PubChem 检索 GHS 安全分类..."):
                ghs_res = get_ghs_safety(ghs_query, query_type=ghs_qtype)
            render_tool_card("get_ghs_safety", ghs_res)


def render_trace_details(trace: dict) -> None:
    """渲染单轮 Agent 调用轨迹与元数据。"""
    steps = trace.get("steps") or []
    usage = trace.get("usage") or {}
    meta_text = (
        f"模型: `{trace.get('model')}` | 状态: `{trace.get('status')}` | "
        f"调用工具: `{len(steps)}` 次 | 耗时: `{trace.get('latency_ms')} ms` | "
        f"思考 Token: `{usage.get('reasoning_tokens', 0)}`"
    )
    st.caption(meta_text)

    if not steps:
        return

    with st.expander(f"查看工具调用轨迹（{len(steps)} 步）", expanded=False):
        for idx, step in enumerate(steps, start=1):
            tool_name = step["tool"]
            result = step["result"]
            st.markdown(f"**#{idx} `{tool_name}`**（`call_id`: `{step.get('call_id')}`）")
            st.code(step.get("args", "{}"), language="json")
            if tool_name in {
                "calc_mol_props",
                "calc_qed",
                "check_pains",
                "calc_tanimoto_similarity",
                "calc_reaction_yield",
                "get_ghs_safety",
            }:
                parsed_smiles = ""
                if tool_name == "calc_mol_props":
                    try:
                        parsed_smiles = json.loads(step.get("args", "{}")).get("smiles", "")
                    except Exception:
                        parsed_smiles = ""
                render_tool_card(tool_name, result, input_smiles=parsed_smiles)
            else:
                st.json(result)
            if idx < len(steps):
                st.divider()


def _render_live_rdkit_verification(verify_action: str) -> None:
    """针对精选 Badcase 现场调用本地确定性工具复算证伪（100% 离线，零 API 消耗）。"""
    if verify_action == "fluoxetine":
        fluox_smiles = "CNCCC(C1=CC=CC=C1)OC2=CC=C(C=C2)C(F)(F)F"
        insp = verify_inspect_molecule(fluox_smiles)
        diaryl = verify_substructure_smarts(fluox_smiles, "[c]-[O]-[c]")
        aryl_alkyl = verify_substructure_smarts(fluox_smiles, "[c]-[O]-[C]")
        fg = insp.get("functional_group_counts") or {}

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("二芳基醚 [c]-[O]-[c]", f"{diaryl['match_count']}（证伪）")
        c2.metric("芳基烷基醚 [c]-[O]-[C]", f"{aryl_alkyl['match_count']}（实锤）")
        c3.metric("仲胺 / 叔胺", f"{fg.get('secondary_amine_non_amide', 0)} / {fg.get('tertiary_amine_non_amide', 0)}")
        c4.metric("芳环数", str(insp.get("aromatic_ring_count")))
        st.success(
            f"RDKit 现场实测（`{insp['canonical_smiles']}`，分子式 `{insp['formula']}`）："
            "仅含 2 个苯环、1 个芳基烷基醚与 1 个仲胺，绝非“二芳基醚”“三芳环”或“碱性叔胺”。"
        )

    elif verify_action == "fake_replay":
        r_bad = check_smiles("c1ccnc1")
        r_good = check_smiles("c1cc[nH]c1")
        c1, c2 = st.columns(2)
        c1.metric("c1ccnc1 (模型谎称合法吡啶)", "非法 (False)" if not r_bad["valid"] else "合法")
        c2.metric("c1cc[nH]c1 (吡咯)", "合法 (True)" if r_good["valid"] else "非法")
        st.error(f"本地 RDKit `check_smiles('c1ccnc1')` 实际返回：`{r_bad}`（五元芳香氮缺 `[nH]` 氢，无法 Kekulé 化）。")

    elif verify_action == "stoichiometry":
        res = calc_reaction_yield(
            reactant_mass_g=23.644,
            reactant_mw=59.11,
            product_mw=200.28,
            actual_mass_g=43.26,
            reactant_coeff=2.0,
            product_coeff=1.0,
        )
        mol_c_actual = 43.26 / 200.28
        mol_b_needed = mol_c_actual * 2.0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("理论产量 C (g)", f"{res['theoretical_yield_g']:.4f}")
        c2.metric("表观产率 (%)", f"{res['percent_yield']:.2f}%")
        c3.metric("43.26 g 对应产物 C", f"{mol_c_actual:.4f} mol")
        c4.metric("按 2:1 实耗试剂 B", f"{mol_b_needed:.4f} mol（非 0.2160）")
        st.warning(
            f"工具实算：`43.26 / 200.28 = {mol_c_actual:.4f} mol C`，按 `A + 2B → C` 实际需消耗 "
            f"`{mol_b_needed:.4f} mol B`（超过投料 0.4000 mol B），而非模型误写的“转化了 0.2160 mol B”。"
        )

    elif verify_action == "allantoin_bypass":
        right_res = calc_mol_props("NC(=O)NC1NC(=O)NC1=O")
        wrong_res = calc_mol_props("O=C(N)NC1(O)NC(=O)NC1=O")
        c1, c2, c3 = st.columns(3)
        c1.metric("真实尿囊素 MW", f"{right_res['mw']} (LogP {right_res['logp']})")
        c2.metric("记忆多羟基错结构 MW", f"{wrong_res['mw']} (valid={wrong_res['valid']})")
        c3.metric("分子量静默偏差", f"+{wrong_res['mw'] - right_res['mw']:.2f} Da")
        st.error(
            "铁证：多画一个羟基的错结构 `O=C(N)NC1(O)NC(=O)NC1=O` 喂给 RDKit 依然返回 `valid=True`，"
            "却静默算出错误分子量 `174.12`（真值 `158.12`）——语法合法绝不等同于实体核验！"
        )


def render_badcase_lab() -> None:
    """精选 Badcase 交互回放实验室（100% 离线免 Key，内置 RDKit 现场复算证伪）。"""
    st.subheader("精选 Badcase 交互回放与裁判捉妖实验室")
    st.caption("全部案例均摘自 v0.9.5 / v1.0 / v1.1 实测日志；无需 API Key，点击按钮即可调用本地 RDKit 现场复算证伪。")

    titles = [c["short_title"] for c in CURATED_BADCASES]
    selected_title = st.selectbox(
        "选择真实评测案例",
        options=titles,
        index=0,
        key="badcase_selector",
    )
    case = next(c for c in CURATED_BADCASES if c["short_title"] == selected_title)

    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown(f"**来源**：`{case['source_tag']}`")
    with c2:
        st.markdown(f"**核心失效模式**：`{case['severity']}`")

    st.info(f"**评测题面**：{case['question']}")
    st.markdown("#### 1. 模型实测表现与真实原文摘录")
    st.markdown(case["model_behavior"])
    for model_label, quote_text, verdict in case["model_quotes"]:
        if verdict == "PASS":
            st.success(f"**{model_label}** (`PASS`)：\n\n{quote_text}")
        else:
            st.error(f"**{model_label}** (`FAIL`)：\n\n{quote_text}")

    st.markdown("#### 2. 确定性复算与裁判裁决对比")
    st.markdown(case["judge_comparison"])

    if st.button(
        "运行本地 RDKit / 工具现场复算证伪",
        key=f"verify_case_{case['id']}",
        type="primary",
    ):
        _render_live_rdkit_verification(case["verify_action"])

    st.divider()
    st.markdown(f"**工程启示**：{case['takeaway']}")

    anatomy_path = ASSETS_DIR / "fluoxetine_case_anatomy.png"
    if case["id"] == "fluoxetine_6_of_7" and anatomy_path.exists():
        with st.expander("查看氟西汀案例完整解剖图（RDKit 2D 分子高亮 + 7 模型实测 + 裁判对决）", expanded=False):
            st.image(str(anatomy_path), caption="RDKit 2D 分子结构高亮与纯文本裁判 vs 工具增强裁判裁决对比", use_container_width=True)


def render_leaderboard_view() -> None:
    """7 模型全谱系公平主榜与裁判演进可视化（100% 离线免 Key）。"""
    st.subheader("v1.1 全谱系 7 模型公平主榜（Holdout-v2 · 30 题）")
    st.caption(
        "固定 58 条冻结 PubChem 快照与 G3 契约；统一按「同口径人工终审真值」与「统一 judge_v2.1 严审」双尺子对称排榜。"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("精度天花板 (#1)", "qwen4-max · 96.7%", "+30.0 pp vs 3B")
    m2.metric("帕累托速度王 (#3)", "deepseek-flash · 5.5s", "¥0.010/过题 (闲)")
    m3.metric("工具链净增益", "+43.3 pp", "McNemar p=0.00235")
    m4.metric("裁判跨两代真实误杀", "0.0%", "180 题次反超 3 例")

    tiers = ["全部", "旗舰", "开源 MoE", "轻量档", "无工具对照"]
    selected_tier = st.segmented_control(
        "按模型梯队筛选",
        options=tiers,
        default="全部",
        key="leaderboard_tier_filter",
    )
    rows = (
        LEADERBOARD_V11
        if (not selected_tier or selected_tier == "全部")
        else [r for r in LEADERBOARD_V11 if r["tier"] == selected_tier]
    )

    display_rows = [
        {
            "排名": r["rank"],
            "模型": r["model"],
            "梯队": r["tier"],
            "Tier 1 零否决": r["tier1_pass"],
            "统一 judge_v2.1": r["judge_v21_strict"],
            "同口径人工严审": r["human_strict"],
            "过程编造数": r["fabrications"],
            "均耗时 (ms)": r["latency_ms"],
            "每过题成本 (元)": f"¥{r['cost_per_pass_cny']:.4f}",
            "核心画像": r["summary"],
        }
        for r in rows
    ]
    st.dataframe(display_rows, use_container_width=True, hide_index=True)

    pareto_path = ASSETS_DIR / "pareto_7model_v1.1.png"
    if pareto_path.exists():
        st.markdown("#### 帕累托前沿：严审通过率 vs 单过题成本 vs 平均耗时")
        st.image(str(pareto_path), use_container_width=True)

    st.divider()
    st.markdown("#### 异构裁判三轮实证演进（100% 跨家族零自评）")
    judge_rows = [
        {
            "版本与阶段": r["stage"],
            "评测集": r["dataset"],
            "端到端 κ": f"{r['e2e_kappa']:.4f}",
            "纯 Tier 2 κ": f"{r['tier2_kappa']:.4f}",
            "纯 Tier 2 FPR": r["tier2_fpr"],
            "编造召回率 R": r["fab_recall"],
            "榜单校准效果": r["ranking_effect"],
        }
        for r in JUDGE_EVOLUTION_ROWS
    ]
    st.dataframe(judge_rows, use_container_width=True, hide_index=True)

    judge_img = ASSETS_DIR / "judge_evolution_v0.8_to_v1.1.png"
    if judge_img.exists():
        st.image(str(judge_img), use_container_width=True)


def render_agent_chat(save_log: bool) -> None:
    """多轮 Agent 智能问答面板（调用 DeepSeek API）。"""
    if not os.getenv("DEEPSEEK_API_KEY"):
        st.info(
            "提示：当前环境未检测到 `DEEPSEEK_API_KEY`。如需体验免 Key 离线功能，可切换到「工具直测」「Badcase 实验室」或「7 模型榜单」；"
            "若启用在线问答，请在本地 `.env` 或部署 Secrets 中配置 `DEEPSEEK_API_KEY`。"
        )
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
            if item["role"] == "assistant" and item.get("trace"):
                render_trace_details(item["trace"])

    question = st.chat_input("输入化学问题，例如：比较阿司匹林和儿茶酚的 QED 与 PAINS 筛查结果")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            prev_len = len(st.session_state.messages)
            try:
                with st.spinner("Agent 正在调用工具思考..."):
                    trace = run_agent_with_trace(
                        question,
                        messages=st.session_state.messages,
                        save_log=save_log,
                    )
            except Exception as e:
                del st.session_state.messages[prev_len:]
                st.session_state.chat_history.pop()
                st.error(f"调用失败（已回滚本轮对话历史）：{e}")
                return
            answer = trace.get("final_answer") or ""
            st.markdown(answer)
            render_trace_details(trace)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer, "trace": trace}
        )


def main() -> None:
    st.set_page_config(page_title="ChemAgent", page_icon="🧪", layout="wide")
    st.title("🧪 ChemAgent v1.1")
    st.caption(
        "化学垂类 AI Agent 与确定性评测闭环｜8 个 RDKit/PubChem 工具 · 5 个裁判校验原语 · 92 题基准库 · 免 Key 离线可体验"
    )

    with st.sidebar:
        st.header("运行设置")
        save_log = st.toggle("写入 logs/traces.jsonl", value=True, key="save_log_toggle")
        if st.button("清空对话记录", key="clear_chat"):
            st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            st.session_state.chat_history = []
            st.rerun()

        st.divider()
        st.subheader("免 Key 离线体验")
        st.markdown(
            "- **工具直测**：分子体检 / 相似度 / 产率 / GHS\n"
            "- **Badcase 实验室**：4 大真实案例 + RDKit 现场证伪\n"
            "- **7 模型榜单**：v1.1 帕累托前沿与裁判跃升实证"
        )

        st.divider()
        st.subheader(f"已接入工具（{len(TOOL_MAP)} 个）")
        for name in TOOL_MAP:
            st.markdown(f"- `{name}`")

        st.divider()
        st.subheader("计算口径说明")
        st.markdown(
            "- LogP：`Crippen MolLogP (RDKit)`\n"
            "- 盐型/多片段：不静默剥盐，原样计算并预警\n"
            "- PAINS：泛测定干扰警报，不等同于淘汰\n"
            "- Tanimoto：当前按原始结构计算，未做互变异构规范化\n"
            "- GHS 安全：高危不隐藏，无记录不等同无毒，附 PubChem 溯源链接"
        )

    mode = st.segmented_control(
        "运行模式",
        options=["工具直测", "Badcase 实验室", "7 模型榜单", "智能问答"],
        default="工具直测",
        key="app_mode",
    )

    if mode == "智能问答":
        render_agent_chat(save_log=save_log)
    elif mode == "Badcase 实验室":
        render_badcase_lab()
    elif mode == "7 模型榜单":
        render_leaderboard_view()
    else:
        render_tool_playground()


if __name__ == "__main__":
    main()
