"""ChemAgent Streamlit 网页 Demo：离线化学工具工作台与在线多步 Agent 问答。"""

import json
import streamlit as st

from chem_agent.agent import SYSTEM_PROMPT, TOOL_MAP, run_agent_with_trace
from chem_agent.tools import (
    calc_mol_props,
    calc_qed,
    calc_reaction_yield,
    calc_tanimoto_similarity,
    check_pains,
    get_ghs_safety,
)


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


def render_agent_chat(save_log: bool) -> None:
    """多轮 Agent 智能问答面板（调用 DeepSeek API）。"""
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
    st.title("🧪 ChemAgent")
    st.caption("化学垂类 AI Agent Demo｜纯本地 RDKit 工具 + PubChem 查询 + 调用轨迹可观测")

    with st.sidebar:
        st.header("运行设置")
        save_log = st.toggle("写入 logs/traces.jsonl", value=True, key="save_log_toggle")
        if st.button("清空对话记录", key="clear_chat"):
            st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            st.session_state.chat_history = []
            st.rerun()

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
        options=["工具直测", "智能问答"],
        default="工具直测",
        key="app_mode",
    )

    if mode == "智能问答":
        render_agent_chat(save_log=save_log)
    else:
        render_tool_playground()


if __name__ == "__main__":
    main()
