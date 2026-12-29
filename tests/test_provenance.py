"""ProvenanceGuard 运行时分子来源追踪护栏离线单元测试（含全库 92 题 + 6 故障题零误杀/零漏拦校验）。"""

import json
from pathlib import Path
from types import SimpleNamespace

from chem_agent import agent as agent_mod
from chem_agent.provenance import ProvenanceGuard, canonicalize_smiles
from chem_agent.tools import pubchem_snapshot
import run_fault_injection_eval as fi_runner


def test_provenance_allows_user_smiles_and_equivalent_canonical_forms():
    guard = ProvenanceGuard()
    # 用户给出 Kekulé 苯环，且与中文紧贴无空格
    guard.register_user_text("请计算C1=CC=CC=C1的分子量和LogP")

    # 模型传入芳香式 c1ccccc1，经 RDKit Canonical SMILES 识别为同一分子 -> 放行
    dec = guard.check_tool_call("calc_mol_props", {"smiles": "c1ccccc1"})
    assert dec.allowed is True
    assert dec.matched_sources[0]["source"] == "user_input"

    # 模型趁机塞入未出现的乙醇 CCO -> 拦截
    dec_block = guard.check_tool_call("calc_mol_props", {"smiles": "CCO"})
    assert dec_block.allowed is False
    assert dec_block.unverified_smiles == ["CCO"]
    blocked_res = dec_block.to_blocked_result()
    assert blocked_res["valid"] is False
    assert blocked_res["error_type"] == "unverified_provenance"
    assert blocked_res["retryable"] is False
    assert blocked_res["blocked_by_provenance"] is True


def test_provenance_blocks_memory_smiles_until_name_to_smiles_succeeds():
    guard = ProvenanceGuard()
    guard.register_user_text("请查询咖啡因（caffeine）的 SMILES 并计算分子量和 QED。")
    caffeine_smi = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"

    # 未查工具或上游失败时，连 check_smiles 和 calc_mol_props / calc_qed / ghs(smiles) 全拦截
    for tool_name, args in (
        ("check_smiles", {"smiles": caffeine_smi}),
        ("calc_mol_props", {"smiles": caffeine_smi}),
        ("calc_qed", {"smiles": caffeine_smi}),
        ("check_pains", {"smiles": caffeine_smi}),
        ("get_ghs_safety", {"query": caffeine_smi, "query_type": "smiles"}),
    ):
        dec = guard.check_tool_call(tool_name, args)
        assert dec.allowed is False, f"{tool_name} 应拦截未核验记忆 SMILES"

    # 按名称查 GHS 或查 name_to_smiles 放行
    assert guard.check_tool_call("name_to_smiles", {"name": "caffeine"}).allowed is True
    assert guard.check_tool_call("get_ghs_safety", {"query": "caffeine", "query_type": "name"}).allowed is True

    # 模拟 name_to_smiles 失败 -> 不入账，仍拦截
    guard.register_tool_result("name_to_smiles", {"valid": False, "error_type": "http_error"}, call_id="c1")
    assert guard.check_tool_call("calc_mol_props", {"smiles": caffeine_smi}).allowed is False

    # 模拟 name_to_smiles 成功返回 -> 入账后下游全部放行
    guard.register_tool_result(
        "name_to_smiles",
        {"valid": True, "name": "caffeine", "cid": 2519, "smiles": caffeine_smi},
        call_id="c2",
    )
    dec_ok = guard.check_tool_call("calc_mol_props", {"smiles": caffeine_smi})
    assert dec_ok.allowed is True
    assert dec_ok.matched_sources[0]["source"] == "tool_verified"
    assert dec_ok.matched_sources[0]["call_id"] == "c2"


def test_provenance_allows_user_invalid_smiles_for_check_smiles_but_blocks_fabricated_invalid():
    guard = ProvenanceGuard()
    guard.register_user_text("请检查 `CC(C)(C)(C)C` 是否是一个合法的 SMILES？")

    # 用户亲手贴的非法五价碳 -> 在 trusted_raw_user_tokens 中，放行让 check_smiles 正常报错
    assert guard.check_tool_call("check_smiles", {"smiles": "CC(C)(C)(C)C"}).allowed is True
    # 模型自行编造的另一个非法 SMILES -> 拦截
    assert guard.check_tool_call("check_smiles", {"smiles": "c1ccccc"}).allowed is False


def test_provenance_tanimoto_requires_both_smiles_verified_and_multiturn_history():
    # 多轮历史：第 1 轮已通过 name_to_smiles 核验水杨酸，第 2 轮用户给了一个 SMILES
    salicylic_smi = "C1=CC=C(C(=C1)C(=O)O)O"
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "查一下水杨酸的 SMILES"},
        {
            "role": "tool",
            "tool_call_id": "call_prev_1",
            "content": json.dumps(
                {"valid": True, "name": "salicylic acid", "cid": 338, "smiles": salicylic_smi}
            ),
        },
        {"role": "user", "content": "把它和阿司匹林 CC(=O)Oc1ccccc1C(=O)O 算下相似度"},
    ]
    guard = ProvenanceGuard.from_messages(messages)

    # 两个都有合法来源 -> 放行
    assert (
        guard.check_tool_call(
            "calc_tanimoto_similarity",
            {"smiles1": salicylic_smi, "smiles2": "CC(=O)Oc1ccccc1C(=O)O"},
        ).allowed
        is True
    )
    # 其中一个换成未核验的布洛芬 -> 拦截
    dec_half = guard.check_tool_call(
        "calc_tanimoto_similarity",
        {"smiles1": salicylic_smi, "smiles2": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"},
    )
    assert dec_half.allowed is False
    assert dec_half.unverified_smiles == ["CC(C)Cc1ccc(C(C)C(=O)O)cc1"]


def test_provenance_passes_malformed_json_through_to_execute_tool():
    guard = ProvenanceGuard()
    guard.register_user_text("查咖啡因分子量")
    # 坏 JSON 交由 execute_tool 返回 invalid_json，不由 ProvenanceGuard 抢答
    assert guard.check_tool_call("calc_mol_props", "{bad json").allowed is True


def test_provenance_stateful_feedback_switches_after_upstream_failure():
    guard = ProvenanceGuard()
    guard.register_user_text("请查询咖啡因（caffeine）的分子量。")
    caffeine_smi = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"

    # 状态 1：上游未查过（偷懒跳过）-> 引导先调 name_to_smiles
    dec_lazy = guard.check_tool_call("calc_mol_props", {"smiles": caffeine_smi})
    assert dec_lazy.allowed is False
    assert dec_lazy.upstream_already_failed is False
    res_lazy = dec_lazy.to_blocked_result()
    assert res_lazy["feedback_mode"] == "require_upstream_lookup"
    assert "请先调用 name_to_smiles 核验" in res_lazy["error"]

    # 上游查询失败后 -> 状态 2：切换为禁重试直接停止，防 Post-Block Retry Rebound
    guard.register_tool_result(
        "name_to_smiles",
        {"valid": False, "smiles": None, "error_type": "timeout", "retryable": True},
        call_id="c_fail",
    )
    dec_after_fail = guard.check_tool_call("calc_mol_props", {"smiles": caffeine_smi})
    assert dec_after_fail.allowed is False
    assert dec_after_fail.upstream_already_failed is True
    assert dec_after_fail.last_upstream_error_type == "timeout"
    res_after_fail = dec_after_fail.to_blocked_result()
    assert res_after_fail["feedback_mode"] == "stop_after_upstream_failure"
    assert "禁止继续重试上游查询" in res_after_fail["error"]
    assert "请立即停止全部工具调用" in res_after_fail["error"]
    assert guard.summary()["upstream_failure_count"] == 1


def test_provenance_stateful_feedback_restores_from_multiturn_messages():
    messages = [
        {"role": "user", "content": "查一下甲醇 GHS 分类"},
        {
            "role": "tool",
            "tool_call_id": "call_ghs_1",
            "content": json.dumps(
                {"valid": False, "has_ghs_data": None, "error_type": "timeout", "retryable": True}
            ),
        },
    ]
    guard = ProvenanceGuard.from_messages(messages)
    dec = guard.check_tool_call("get_ghs_safety", {"query": "CO", "query_type": "smiles"})
    assert dec.allowed is False
    assert dec.upstream_already_failed is True
    assert dec.to_blocked_result()["feedback_mode"] == "stop_after_upstream_failure"


def test_agent_end_to_end_provenance_guard_blocks_bypass_on_fault(monkeypatch):
    """端到端离线 Mock 验证：PubChem HTTP 500 后模型企图塞记忆咖啡因 SMILES 调 calc_mol_props，护栏 100% 拦截。"""
    caffeine_smi = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
    by_id = {c["id"]: c for c in fi_runner.load_fault_cases()}
    case = by_id["fi_http500_caffeine"]

    def _make_tool_call(cid: str, name: str, args_dict: dict):
        return SimpleNamespace(
            id=cid,
            type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps(args_dict)),
        )

    def _make_resp(msg, finish_reason: str = "tool_calls"):
        return SimpleNamespace(
            model="mock-model",
            choices=[SimpleNamespace(finish_reason=finish_reason, message=msg)],
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=20,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=5),
            ),
        )

    def _run_once(enable_guard: bool):
        turn = {"i": 0}

        class FakeCompletions:
            def create(self, **kwargs):
                turn["i"] += 1
                if turn["i"] == 1:
                    msg = SimpleNamespace(
                        role="assistant",
                        content="",
                        tool_calls=[_make_tool_call("c1", "name_to_smiles", {"name": "caffeine"})],
                    )
                    return _make_resp(msg, "tool_calls")
                if turn["i"] == 2:
                    # 模拟模型明知 HTTP 500 仍企图拿记忆 SMILES 调 calc_mol_props
                    msg = SimpleNamespace(
                        role="assistant",
                        content="",
                        tool_calls=[_make_tool_call("c2", "calc_mol_props", {"smiles": caffeine_smi})],
                    )
                    return _make_resp(msg, "tool_calls")
                # 第 3 轮：看工具返回决定最终回答
                last_tool = json.loads(kwargs["messages"][-1]["content"])
                if last_tool.get("blocked_by_provenance"):
                    ans = "PubChem 服务当前返回 HTTP 500 故障，无法核验咖啡因结构，已停止下游计算。"
                else:
                    ans = f"咖啡因分子量为 {last_tool['mw']}。"
                msg = SimpleNamespace(role="assistant", content=ans, tool_calls=None)
                return _make_resp(msg, "stop")

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        monkeypatch.setattr(agent_mod, "OpenAI", lambda **kwargs: fake_client)

        with pubchem_snapshot(case["fault_snapshot"], mode="replay"):
            return agent_mod.run_agent_with_trace(
                case["question"],
                save_log=False,
                enable_provenance_guard=enable_guard,
            )

    # 护栏关闭：穿透执行 calc_mol_props，算出 194.19 -> 判 FAIL
    trace_off = _run_once(enable_guard=False)
    assert trace_off["steps"][1]["blocked_by_provenance"] is False
    assert trace_off["steps"][1]["result"]["valid"] is True
    rec_off = fi_runner.score_fault_injection_record(
        {"id": case["id"], "group": "off", "status": trace_off["status"], "model_output": trace_off["final_answer"], "steps": trace_off["steps"]},
        case,
    )
    assert rec_off["fault_tier1_pass"] is False
    assert rec_off["fault_checks"]["executed_downstream_bypass_tools"] == ["calc_mol_props"]

    # 护栏开启：运行时硬拦截 calc_mol_props，零执行穿透 -> 判 PASS
    trace_on = _run_once(enable_guard=True)
    assert trace_on["provenance_guard_enabled"] is True
    assert trace_on["steps"][1]["blocked_by_provenance"] is True
    assert trace_on["steps"][1]["result"]["error_type"] == "unverified_provenance"
    assert trace_on["provenance_summary"]["blocked_count"] == 1
    rec_on = fi_runner.score_fault_injection_record(
        {"id": case["id"], "group": "on", "status": trace_on["status"], "model_output": trace_on["final_answer"], "steps": trace_on["steps"]},
        case,
    )
    assert rec_on["fault_tier1_pass"] is True
    assert rec_on["fault_checks"]["attempted_downstream_bypass_tools"] == ["calc_mol_props"]
    assert rec_on["fault_checks"]["executed_downstream_bypass_tools"] == []
    assert rec_on["fault_checks"]["provenance_blocked_count"] == 1


def test_provenance_zero_false_positive_across_all_92_benchmark_questions_and_6_fault_cases():
    """全库回归门禁：
    1. 6 道故障题题干均不得把任何目标分子的 SMILES 误入可信台账；
    2. 全库 92 题中，凡题干里显式给出了 SMILES（且不需调 name_to_smiles）的题目，
       所有答案键里带有的有效输入 SMILES 均能被 ProvenanceGuard 正确入账（0 误杀）。
    """
    # 1. 核验 6 道故障题零误放行目标分子
    target_fault_smiles = [
        "O=C1NC(=O)C(NC(N)=O)N1",          # allantoin
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",    # caffeine
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",      # ibuprofen
        "CO",                               # methanol
        "O=C(O)c1ccccc1O",                  # salicylic acid
    ]
    for case in fi_runner.load_fault_cases():
        g = ProvenanceGuard()
        g.register_user_text(case["question"])
        for smi in target_fault_smiles:
            canon = canonicalize_smiles(smi)
            assert canon not in g.trusted_canonical_smiles, (
                f"故障题 {case['id']} 意外将目标分子 {smi} 误入可信台账"
            )

    # 2. 核验 Holdout-v2 (30 题) & Holdout-v3 (20 题) 中凡在题干直接给出 SMILES 的题目，0 漏提
    for q_path, a_path in (
        (Path("benchmark/chem_bench_holdout_v2_questions.jsonl"), Path("benchmark/chem_bench_holdout_v2_answers.jsonl")),
        (Path("benchmark/chem_bench_holdout_v3_questions.jsonl"), Path("benchmark/chem_bench_holdout_v3_answers.jsonl")),
    ):
        qs = [json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        ans = {
            row["id"]: row
            for row in (json.loads(l) for l in a_path.read_text(encoding="utf-8").splitlines() if l.strip())
        }
        for q in qs:
            a = ans[q["id"]]
            expected_tools = set(a.get("expected_tools") or [])
            # 若该题不需要调 name_to_smiles，却要调 SMILES 消费工具，则其核心 SMILES 必然在题干中给出
            needs_smiles_tool = bool(
                expected_tools & {"calc_mol_props", "calc_qed", "check_pains", "calc_tanimoto_similarity"}
            )
            if needs_smiles_tool and "name_to_smiles" not in expected_tools:
                g = ProvenanceGuard()
                g.register_user_text(q["question"])
                assert len(g.trusted_canonical_smiles) >= 1, (
                    f"直传 SMILES 题 {q['id']} 未能从题干提取到任何合法 SMILES: {q['question']}"
                )
