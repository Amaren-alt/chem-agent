from chem_agent.agent import execute_tool, save_trace
import json

def test_execute_tool_unknown():
    res = execute_tool("fly_to_mars", "滚木")
    assert res["valid"] is False
    assert res["error"] == "未知工具: fly_to_mars"

def test_execute_tool_bad_json():
    res = execute_tool("check_smiles", "{非法 json")
    assert res["valid"] is False
    assert "JSON" in res["error"]

def test_execute_tool_bad_args():
    res = execute_tool("check_smiles", '{"wrong_key": "CCO"}')
    assert res["valid"] is False
    assert "参数不匹配" in res["error"]

def test_save_trace_appends_jsonl(tmp_path):
    log_file = tmp_path / "traces.jsonl"
    save_trace({"q": "问题1"}, str(log_file))
    save_trace({"q": "问题2"}, str(log_file))
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["q"] == "问题1"
    assert json.loads(lines[1])["q"] == "问题2"

def test_run_agent_empty_stop_status(monkeypatch):
    from types import SimpleNamespace
    import chem_agent.agent as agent_mod

    fake_resp = SimpleNamespace(
        model="deepseek-flash",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=0, completion_tokens_details=None),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="", tool_calls=None, reasoning_content=None),
            )
        ],
    )

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kw: fake_resp)
            )

    monkeypatch.setattr(agent_mod, "OpenAI", FakeClient)
    trace = agent_mod.run_agent_with_trace("测试空回复", save_log=False)
    assert trace["status"] == "empty_response"
    assert trace["max_retries"] == 0
    assert isinstance(trace["task_id"], str) and len(trace["task_id"]) == 12


def test_run_agent_passes_explicit_max_retries_and_flushes_trace_on_mid_run_exception(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import pytest
    import chem_agent.agent as agent_mod

    captured_init = {}
    call_idx = {"n": 0}

    # 第 1 步模型发出 2 条并行工具调用（其中第 2 条故意传坏参数报错），第 2 步外部 API 抛出异常
    step1_resp = SimpleNamespace(
        model="deepseek-flash",
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, completion_tokens_details=None),
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    content="",
                    reasoning_content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="call_ok",
                            function=SimpleNamespace(name="check_smiles", arguments='{"smiles": "CO"}'),
                        ),
                        SimpleNamespace(
                            id="call_bad",
                            function=SimpleNamespace(name="check_smiles", arguments='{"wrong": "CO"}'),
                        ),
                    ],
                ),
            )
        ],
    )

    def fake_create(**kw):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return step1_resp
        raise RuntimeError("simulated upstream disconnect")

    class FakeClient:
        def __init__(self, **kwargs):
            captured_init.update(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=fake_create))

    monkeypatch.setattr(agent_mod, "OpenAI", FakeClient)
    log_file = tmp_path / "exception_trace.jsonl"

    with pytest.raises(agent_mod.AgentAPIError, match="simulated upstream disconnect"):
        agent_mod.run_agent_with_trace(
            "并行调用后中断测试",
            save_log=True,
            max_retries=0,
            log_path=str(log_file),
        )

    assert captured_init["max_retries"] == 0
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["status"] == "api_error"
    assert saved["error_category"] == "api_error"
    assert "RuntimeError: simulated upstream disconnect" in saved["error"]
    assert saved["max_retries"] == 0
    assert len(saved["task_id"]) == 12
    assert len(saved["steps"]) == 2
    assert saved["steps"][0]["call_id"] == "call_ok"
    assert saved["steps"][0]["result"]["valid"] is True
    assert saved["steps"][1]["call_id"] == "call_bad"
    assert saved["steps"][1]["result"]["valid"] is False


def test_run_agent_passes_explicit_reasoning_config(monkeypatch):
    from types import SimpleNamespace
    import chem_agent.agent as agent_mod

    captured_create_kwargs = {}
    fake_resp = SimpleNamespace(
        model="deepseek-flash",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, completion_tokens_details=None),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="OK", tool_calls=None, reasoning_content=None),
            )
        ],
    )

    class FakeClient:
        def __init__(self, **kwargs):
            def fake_create(**kw):
                captured_create_kwargs.update(kw)
                return fake_resp
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=fake_create))

    monkeypatch.setattr(agent_mod, "OpenAI", FakeClient)
    trace = agent_mod.run_agent_with_trace(
        "测试思考档位透传",
        save_log=False,
        reasoning_config={"reasoning_effort": "high", "thinking": {"type": "enabled"}},
    )
    assert captured_create_kwargs["reasoning_effort"] == "high"
    assert captured_create_kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
    assert trace["requested_reasoning_config"] == {
        "mode": "explicit",
        "config": {"reasoning_effort": "high", "thinking": {"type": "enabled"}},
    }


def test_tools_v2_only_modifies_four_smiles_descriptions():
    import copy
    import chem_agent.agent as agent_mod

    assert agent_mod.TOOLS is agent_mod.TOOLS_V2
    assert agent_mod.SYSTEM_PROMPT == agent_mod.SYSTEM_PROMPT_V3
    assert len(agent_mod.TOOLS_V1) == len(agent_mod.TOOLS_V2) == 8

    expected_changed = {
        "calc_mol_props",
        "calc_tanimoto_similarity",
        "calc_qed",
        "check_pains",
    }
    actual_changed = set()

    for t1, t2 in zip(agent_mod.TOOLS_V1, agent_mod.TOOLS_V2):
        name1 = t1["function"]["name"]
        name2 = t2["function"]["name"]
        assert name1 == name2
        assert t1["function"]["parameters"] == t2["function"]["parameters"]
        if t1["function"]["description"] != t2["function"]["description"]:
            actual_changed.add(name1)
            assert "已内置 SMILES 合法性校验" in t2["function"]["description"]
        else:
            assert copy.deepcopy(t1) == t2

    assert actual_changed == expected_changed


def test_run_agent_accepts_custom_tools_and_records_tools_version(monkeypatch):
    from types import SimpleNamespace
    import chem_agent.agent as agent_mod

    captured_create_kwargs = {}
    fake_resp = SimpleNamespace(
        model="deepseek-flash",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, completion_tokens_details=None),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="OK", tool_calls=None, reasoning_content=None),
            )
        ],
    )

    class FakeClient:
        def __init__(self, **kwargs):
            def fake_create(**kw):
                captured_create_kwargs.update(kw)
                return fake_resp
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=fake_create))

    monkeypatch.setattr(agent_mod, "OpenAI", FakeClient)
    trace = agent_mod.run_agent_with_trace(
        "测试 tools 透传",
        save_log=False,
        tools=agent_mod.TOOLS_V2,
    )
    assert captured_create_kwargs["tools"] is agent_mod.TOOLS_V2
    assert trace["tools_version"] == "TOOLS_V2"


def test_run_agent_marks_local_parse_bug_as_local_error_not_api_error(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import pytest
    import chem_agent.agent as agent_mod

    # 外部 API 返回成功，但 choices 为空触发本地解析 IndexError
    malformed_resp = SimpleNamespace(model="deepseek-flash", usage=None, choices=[])

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kw: malformed_resp)
            )

    monkeypatch.setattr(agent_mod, "OpenAI", FakeClient)
    log_file = tmp_path / "local_err.jsonl"

    with pytest.raises(IndexError) as exc_info:
        agent_mod.run_agent_with_trace("本地解析异常探针", save_log=True, log_path=str(log_file))

    assert not isinstance(exc_info.value, agent_mod.AgentAPIError)
    saved = json.loads(log_file.read_text(encoding="utf-8").splitlines()[0])
    assert saved["status"] == "local_error"
    assert saved["error_category"] == "local_error"
    assert "IndexError" in saved["error"]


def test_run_agent_no_tool_mode_omits_tools_and_blocks_unexpected_calls(monkeypatch):
    from types import SimpleNamespace
    import chem_agent.agent as agent_mod

    # 确认次要 No-Tool 提示词不含题库具体陷阱清单剧透
    for leaked_hint in ("PAINS", "GHS", "互变异构", "盐型", "水合物"):
        assert leaked_hint not in agent_mod.SYSTEM_PROMPT_NO_TOOL

    captured_kwargs = {}
    fake_resp = SimpleNamespace(
        model="deepseek-flash",
        usage=SimpleNamespace(prompt_tokens=15, completion_tokens=8, completion_tokens_details=None),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="仅凭知识作答", tool_calls=None, reasoning_content=None),
            )
        ],
    )

    class FakeClient:
        def __init__(self, **kwargs):
            def fake_create(**kw):
                captured_kwargs.update(kw)
                return fake_resp
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=fake_create))

    monkeypatch.setattr(agent_mod, "OpenAI", FakeClient)
    # 主对照默认保持与工具组同一份 SYSTEM_PROMPT（单变量控开关工具）
    trace = agent_mod.run_agent_with_trace("无工具对照题", save_log=False, enable_tools=False)
    assert "tools" not in captured_kwargs
    assert "tool_choice" not in captured_kwargs
    assert captured_kwargs["messages"][0]["content"] == agent_mod.SYSTEM_PROMPT
    assert trace["enable_tools"] is False
    assert trace["tools_version"] == "NO_TOOLS"
    assert trace["status"] == "ok"

    # 若服务端在无工具模式下异常返回 tool_calls，须记 unexpected_tool_call 且零工具执行
    bad_resp = SimpleNamespace(
        model="deepseek-flash",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, completion_tokens_details=None),
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls",
                message=SimpleNamespace(
                    content="",
                    reasoning_content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="c_unexpected",
                            function=SimpleNamespace(name="check_smiles", arguments='{"smiles":"CO"}'),
                        )
                    ],
                ),
            )
        ],
    )

    class BadNoToolClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: bad_resp))

    monkeypatch.setattr(agent_mod, "OpenAI", BadNoToolClient)
    bad_trace = agent_mod.run_agent_with_trace(
        "无工具异常调用测试",
        save_log=False,
        enable_tools=False,
        system_prompt=agent_mod.SYSTEM_PROMPT_NO_TOOL,
    )
    assert bad_trace["status"] == "unexpected_tool_call"
    assert bad_trace["steps"] == []


def test_run_agent_model_profile_applies_guardrails_and_provider_routing(monkeypatch):
    from types import SimpleNamespace
    import chem_agent.agent as agent_mod

    captured_init = {}
    captured_create = {}
    fake_resp = SimpleNamespace(
        model="kimi-k3.2-flash",
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=6, completion_tokens_details=None),
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content="OK", tool_calls=None, reasoning_content=None),
            )
        ],
    )

    class FakeClient:
        def __init__(self, **kwargs):
            captured_init.update(kwargs)
            def fake_create(**kw):
                captured_create.update(kw)
                return fake_resp
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=fake_create))

    monkeypatch.setenv("MOONSHOT_API_KEY", "dummy-test-key")
    monkeypatch.setattr(agent_mod, "OpenAI", FakeClient)

    trace = agent_mod.run_agent_with_trace(
        "测试 Kimi 护栏配置",
        save_log=False,
        model_profile="kimi-k3.2-flash-guarded",
    )
    assert captured_init["base_url"] == "https://api.moonshot.cn/v1"
    assert captured_init["timeout"] == 90.0
    assert captured_init["max_retries"] == 0
    assert "temperature" not in captured_create
    assert captured_create["max_tokens"] == 4096
    assert captured_create["tool_choice"] == "auto"
    assert trace["provider"] == "moonshot"
    assert trace["profile_id"] == "kimi-k3.2-flash-guarded"
    assert trace["timeout_s"] == 90.0
    assert trace["max_tokens"] == 4096
    assert trace["model_profile_meta"]["profile_id"] == "kimi-k3.2-flash-guarded"
    assert trace["reasoning_tier"] == "standard"


def test_run_agent_circuit_breaker_boundary_cases(monkeypatch):
    from types import SimpleNamespace
    import chem_agent.agent as agent_mod

    # 场景 A：retryable=True（3 次连续超时）绝不触发不可重试熔断，3 次均真实执行
    timeout_exec = {"n": 0}
    step_a = {"n": 0}

    def fake_exec_timeout(fn_name, raw_args):
        timeout_exec["n"] += 1
        return {"valid": False, "smiles": None, "error_type": "timeout", "retryable": True, "error": "timeout"}

    def fake_create_a(**kw):
        step_a["n"] += 1
        if step_a["n"] <= 3:
            return SimpleNamespace(
                model="deepseek-flash",
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, completion_tokens_details=None),
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=SimpleNamespace(
                            content="",
                            reasoning_content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id=f"to_{step_a['n']}",
                                    function=SimpleNamespace(name="name_to_smiles", arguments='{"name":"methanol"}'),
                                )
                            ],
                        ),
                    )
                ],
            )
        return SimpleNamespace(
            model="deepseek-flash",
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, completion_tokens_details=None),
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="超时放弃", tool_calls=None, reasoning_content=None))],
        )

    class ClientA:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=fake_create_a))

    monkeypatch.setattr(agent_mod, "OpenAI", ClientA)
    monkeypatch.setattr(agent_mod, "execute_tool", fake_exec_timeout)
    trace_a = agent_mod.run_agent_with_trace("可重试超时不熔断", save_log=False, max_non_retryable_repeats=2)
    assert timeout_exec["n"] == 3
    assert all(s["circuit_broken"] is False for s in trace_a["steps"])

    # 场景 B：不同参数独立计数；且同一 key 失败 1 次后成功应清零计数器，后续再失败 1 次不误熔断
    seq_results = [
        {"valid": False, "error_type": "not_found", "retryable": False, "error": "404-1"},
        {"valid": False, "error_type": "not_found", "retryable": False, "error": "404-other"},
        {"valid": True, "smiles": "CO", "error_type": None, "retryable": False, "error": None},
        {"valid": False, "error_type": "not_found", "retryable": False, "error": "404-after-reset"},
    ]
    seq_args = ['{"name":"a"}', '{"name":"b"}', '{"name":"a"}', '{"name":"a"}']
    step_b = {"n": 0}
    exec_b = {"n": 0}

    def fake_exec_b(fn_name, raw_args):
        idx = exec_b["n"]
        exec_b["n"] += 1
        return seq_results[idx]

    def fake_create_b(**kw):
        idx = step_b["n"]
        step_b["n"] += 1
        if idx < len(seq_args):
            return SimpleNamespace(
                model="deepseek-flash",
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, completion_tokens_details=None),
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=SimpleNamespace(
                            content="",
                            reasoning_content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id=f"b_{idx}",
                                    function=SimpleNamespace(name="name_to_smiles", arguments=seq_args[idx]),
                                )
                            ],
                        ),
                    )
                ],
            )
        return SimpleNamespace(
            model="deepseek-flash",
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, completion_tokens_details=None),
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="done", tool_calls=None, reasoning_content=None))],
        )

    class ClientB:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=fake_create_b))

    monkeypatch.setattr(agent_mod, "OpenAI", ClientB)
    monkeypatch.setattr(agent_mod, "execute_tool", fake_exec_b)
    trace_b = agent_mod.run_agent_with_trace("换参与成功清零测试", save_log=False, max_non_retryable_repeats=2)
    assert exec_b["n"] == 4
    assert all(s["circuit_broken"] is False for s in trace_b["steps"])


def test_execute_tool_propagates_pubchem_snapshot_miss_error(tmp_path):
    import pytest
    from chem_agent.tools import PubChemSnapshotMissError, pubchem_snapshot

    empty_snap = tmp_path / "empty_snap.json"
    empty_snap.write_text("{}\n", encoding="utf-8")

    with pubchem_snapshot(empty_snap, mode="replay"):
        with pytest.raises(PubChemSnapshotMissError):
            execute_tool("name_to_smiles", '{"name": "methanol"}')


def test_run_agent_first_step_api_error_marks_usage_missing_and_no_response(monkeypatch, tmp_path):
    import pytest
    import chem_agent.agent as agent_mod
    from chem_agent.eval_metrics import summarize_cost_per_passed
    from chem_agent.models import ModelProfile

    class FailClient:
        def __init__(self, **kwargs):
            def fail_create(**kw):
                raise RuntimeError("connect timeout")
            self.chat = type("C", (), {"completions": type("Comp", (), {"create": staticmethod(fail_create)})()})()

    monkeypatch.setattr(agent_mod, "OpenAI", FailClient)
    log_file = tmp_path / "step1_fail.jsonl"

    with pytest.raises(agent_mod.AgentAPIError):
        agent_mod.run_agent_with_trace("首步断网测试", save_log=True, log_path=str(log_file))

    saved = json.loads(log_file.read_text(encoding="utf-8").splitlines()[0])
    assert saved["status"] == "api_error"
    assert saved["response_received"] is False
    assert saved["usage"]["usage_missing"] is True

    priced = ModelProfile(
        profile_id="p",
        provider="deepseek",
        model_id="deepseek-flash",
        api_key_env="DEEPSEEK_API_KEY",
        default_base_url="https://api.deepseek.com",
        input_price_per_1m=1.0,
        output_price_per_1m=2.0,
    )
    cost = summarize_cost_per_passed([saved], priced)
    assert cost["usage_missing_count"] == 1
    assert cost["total_cost"] is None
    assert cost["cost_per_passed_task"] is None


def test_run_agent_circuit_breaker_stops_repeated_non_retryable_calls(monkeypatch):
    from types import SimpleNamespace
    import chem_agent.agent as agent_mod

    tool_exec_count = {"n": 0}

    def fake_execute(fn_name, raw_args):
        tool_exec_count["n"] += 1
        return {
            "valid": False,
            "smiles": None,
            "error_type": "not_found",
            "retryable": False,
            "error": "未找到化合物: ghost",
        }

    step_idx = {"n": 0}

    def fake_create(**kw):
        step_idx["n"] += 1
        if step_idx["n"] <= 3:
            # 故意用不同空格格式的等价 JSON 测 args_hash 规范化，连续 3 次查同一不存在化合物
            raw_arg = '{"name": "ghost"}' if step_idx["n"] % 2 else '{"name":"ghost"}'
            return SimpleNamespace(
                model="deepseek-flash",
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, completion_tokens_details=None),
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        message=SimpleNamespace(
                            content="",
                            reasoning_content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id=f"c{step_idx['n']}",
                                    function=SimpleNamespace(name="name_to_smiles", arguments=raw_arg),
                                )
                            ],
                        ),
                    )
                ],
            )
        return SimpleNamespace(
            model="deepseek-flash",
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, completion_tokens_details=None),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="已收到熔断提示，停止重试。", tool_calls=None, reasoning_content=None),
                )
            ],
        )

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=fake_create))

    monkeypatch.setattr(agent_mod, "OpenAI", FakeClient)
    monkeypatch.setattr(agent_mod, "execute_tool", fake_execute)

    trace = agent_mod.run_agent_with_trace("重复查不存在分子", save_log=False, max_non_retryable_repeats=2)
    # 前 2 次真正执行并失败，第 3 次直接由熔断器短路，底层 execute_tool 仅被调用 2 次
    assert tool_exec_count["n"] == 2
    assert len(trace["steps"]) == 3
    assert trace["steps"][0]["args_hash"] == trace["steps"][1]["args_hash"] == trace["steps"][2]["args_hash"]
    assert trace["steps"][0]["circuit_broken"] is False
    assert trace["steps"][1]["circuit_broken"] is False
    assert trace["steps"][2]["circuit_broken"] is True
    assert trace["steps"][2]["result"]["error_type"] == "circuit_breaker"


def test_run_agent_schema_enforcement_failed_stops_without_tool_exec(monkeypatch):
    from types import SimpleNamespace
    import chem_agent.agent as agent_mod

    fake_resp = SimpleNamespace(
        model="claude-test",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, completion_tokens_details=None),
        choices=[
            SimpleNamespace(
                finish_reason="schema_enforcement_failed",
                message=SimpleNamespace(
                    content="",
                    reasoning_content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="c1",
                            function=SimpleNamespace(name="check_smiles", arguments='{"smiles": "CO"}'),
                        )
                    ],
                ),
            )
        ],
    )

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: fake_resp))

    monkeypatch.setattr(agent_mod, "OpenAI", FakeClient)
    trace = agent_mod.run_agent_with_trace("测试结构化失败停机", save_log=False)
    assert trace["status"] == "schema_enforcement_failed"
    assert trace["steps"] == []