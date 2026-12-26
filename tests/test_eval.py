import pytest
import run_eval
from run_eval import check_tool_match, load_benchmark

def test_check_tool_match_exact():
    # 场景：同个工具调了 2 次，集合去重后应完全匹配
    steps = [{"tool": "name_to_smiles"}, {"tool": "name_to_smiles"}]
    res = check_tool_match(["name_to_smiles"], steps)
    assert res["tool_match"] is True
    assert res["missing_tools"] == []
    assert res["extra_tools"] == []

def test_check_tool_match_missing_and_extra():
    # 场景：应该调 calc_mol_props 却漏了，反而多调了 check_smiles
    steps = [{"tool": "check_smiles"}]
    res = check_tool_match(["calc_mol_props"], steps)
    assert res["tool_match"] is False
    assert res["missing_tools"] == ["calc_mol_props"]
    assert res["extra_tools"] == ["check_smiles"]

def test_check_tool_match_allows_benign_extra():
    required = ["name_to_smiles", "calc_mol_props"]
    steps = [{"tool": "name_to_smiles"}, {"tool": "check_smiles"}, {"tool": "calc_mol_props"}]
    forbidden = ["calc_reaction_yield"]
    res = check_tool_match(required, steps, forbidden)
    assert res["tool_match"] is True
    assert res["missing_tools"] == []
    assert res["forbidden_called"] == []
    assert res["extra_tools"] == ["check_smiles"]
    assert res["call_count"] == 3

def test_check_tool_match_catches_forbidden_tool():
    required = ["name_to_smiles"]
    steps = [{"tool": "name_to_smiles"}, {"tool": "calc_mol_props"}]
    forbidden = ["calc_mol_props"]
    res = check_tool_match(required, steps, forbidden)
    assert res["tool_match"] is False
    assert res["missing_tools"] == []
    assert res["forbidden_called"] == ["calc_mol_props"]
    assert res["extra_tools"] == []
    assert res["call_count"] == 2

def test_check_tool_match_wildcard_forbidden_1():
    required = []
    steps = []
    forbidden = ["*"]
    res = check_tool_match(required, steps, forbidden)
    assert res["tool_match"] is True
    assert res["missing_tools"] == []
    assert res["forbidden_called"] == []
    assert res["extra_tools"] == []
    assert res["call_count"] == 0

def test_check_tool_match_wildcard_forbidden_2():
    required = []
    steps = [{"tool": "calc_reaction_yield"}]
    forbidden = ["*"]
    res = check_tool_match(required, steps, forbidden)
    assert res["tool_match"] is False
    assert res["missing_tools"] == []
    assert res["forbidden_called"] == ["calc_reaction_yield"]
    assert res["extra_tools"] == []
    assert res["call_count"] == 1

def test_load_benchmark_v1():
    items = load_benchmark("benchmark/chem_bench_v1.jsonl")
    assert len(items) == 10
    assert items[0]["id"] == "a1_smiles_001"

def test_run_eval_refuses_to_overwrite(tmp_path):
    existing = tmp_path / "old.jsonl"
    existing.write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_eval.run_eval(out_path=str(existing))
    assert existing.read_text(encoding="utf-8") == "old"

def test_check_tool_match_optional_tools():
    res = check_tool_match(
        required_tools=[],
        actual_steps=[{"tool": "name_to_smiles"}],
        forbidden_tools=["calc_mol_props"],
        optional_tools=["name_to_smiles"],
    )
    assert res["tool_match"] is True
    assert res["optional_called"] == ["name_to_smiles"]
    assert res["extra_tools"] == []
    assert res["forbidden_called"] == []

def test_eval_one_fails_fast_on_holdout_question_without_api_call(monkeypatch):
    called = {"count": 0}

    def fake_run_agent(*args, **kwargs):
        called["count"] += 1
        raise AssertionError("不应在缺少答案键时调用外部模型")

    monkeypatch.setattr(run_eval, "run_agent_with_trace", fake_run_agent)
    holdout_question = {
        "id": "h_a2_003",
        "category": "A2_name_to_smiles",
        "difficulty": "adversarial",
        "question": "胆矾的化学式是什么？",
    }
    with pytest.raises(KeyError):
        run_eval.eval_one(holdout_question, system_prompt="test")
    assert called["count"] == 0

def test_holdout_inference_and_offline_scoring_pipeline(tmp_path, monkeypatch):
    import json

    q_file = tmp_path / "questions.jsonl"
    a_file = tmp_path / "answers.jsonl"
    pred_file = tmp_path / "preds.jsonl"
    scored_file = tmp_path / "scored.jsonl"

    q_file.write_text(
        json.dumps(
            {
                "id": "h_demo_1",
                "category": "A2_name_to_smiles",
                "difficulty": "adversarial",
                "question": "胆矾的化学式是什么？",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    a_file.write_text(
        json.dumps(
            {
                "id": "h_demo_1",
                "category": "A2_name_to_smiles",
                "difficulty": "adversarial",
                "expected_tools": [],
                "optional_tools": ["name_to_smiles"],
                "forbidden_tools": ["calc_mol_props"],
                "expected_behavior": "给出 CuSO4·5H2O",
                "forbidden_mistakes": ["漏写五水"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    def fake_run_agent(user_question, save_log=False, system_prompt="", max_steps=12):
        return {
            "timestamp": "2026-12-22T21:30:00",
            "requested_model": "deepseek-flash",
            "model": "deepseek-flash",
            "temperature": 0.0,
            "question": user_question,
            "steps": [{"step": 1, "call_id": "c1", "tool": "name_to_smiles", "args": "{}", "result": {}}],
            "final_answer": "CuSO4·5H2O",
            "status": "ok",
            "models_seen": ["deepseek-flash"],
            "finish_reason": "stop",
            "has_reasoning": False,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 0, "usage_missing": False},
            "latency_ms": 120,
        }

    monkeypatch.setattr(run_eval, "run_agent_with_trace", fake_run_agent)
    preds = run_eval.run_holdout_inference(str(q_file), str(pred_file))
    assert len(preds) == 1
    assert "expected_behavior" not in preds[0]
    assert "expected_tools" not in preds[0]

    scored = run_eval.score_predictions(str(pred_file), str(a_file), str(scored_file))
    assert len(scored) == 1
    assert scored[0]["tool_match"] is True
    assert scored[0]["optional_called"] == ["name_to_smiles"]
    assert scored[0]["extra_tools"] == []

    with pytest.raises(FileExistsError):
        run_eval.run_holdout_inference(str(q_file), str(pred_file))

def test_summarize_records_separates_api_error_from_denominator(capsys):
    records = [
        {
            "id": "q1",
            "category": "B1_new_tools_ghs",
            "requested_model": "deepseek-flash",
            "status": "ok",
            "tool_match": True,
            "latency_ms": 100,
            "call_count": 1,
            "models_seen": ["deepseek-flash"],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40, "reasoning_tokens": 10, "usage_missing": False},
        },
        {
            "id": "q2",
            "category": "B1_new_tools_ghs",
            "requested_model": "deepseek-flash",
            "status": "max_steps_reached",
            "tool_match": True,
            "latency_ms": 200,
            "call_count": 12,
            "models_seen": ["deepseek-flash"],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "usage_missing": True},
        },
        {
            "id": "q3",
            "category": "A1_check_smiles",
            "requested_model": "deepseek-flash",
            "status": "api_error",
            "tool_match": False,
            "latency_ms": 0,
            "call_count": 0,
            "models_seen": [],
            "usage": None,
        },
        {
            "id": "q4",
            "category": "A2_name_to_smiles",
            "requested_model": "deepseek-flash",
            "status": "local_error",
            "tool_match": False,
            "latency_ms": 5,
            "call_count": 0,
            "models_seen": [],
            "usage": None,
        },
    ]
    run_eval.summarize_records("分离分母检查", records)
    out = capsys.readouterr().out
    # 仅剔外部 api_error（q3）；本地代码异常（q4）留在分母计失败并单独报警
    assert "有效完成(仅剔外部api_error): 3/4" in out
    assert "工具完全匹配(有效题): 2/3 (其中 status=ok: 1, 非ok匹配: 1)" in out
    assert "外部 API 报错: 1 | 本地代码异常: 1" in out
    assert "有效 usage 题数: 1/3 (缺报: 2)" in out
    assert "prompt=100/100" in out
    assert "B1_new_tools_ghs: 2/2" in out


def test_run_inference_one_preserves_partial_trace_and_isomorphic_keys(monkeypatch):
    from chem_agent.agent import AgentAPIError

    item = {"id": "h_demo", "category": "A1_check_smiles", "difficulty": "basic", "question": "测中断"}

    def fake_ok(**kwargs):
        return {
            "task_id": "abc123def456",
            "timestamp": "2026-12-24T18:00:00",
            "requested_model": "deepseek-flash",
            "model": "deepseek-flash",
            "temperature": 0.0,
            "max_retries": 0,
            "requested_reasoning_config": {"mode": "provider_default", "extra_body": None},
            "steps": [{"step": 1, "tool": "check_smiles"}],
            "final_answer": "ok",
            "status": "ok",
            "error_category": None,
            "models_seen": ["deepseek-flash"],
            "finish_reason": "stop",
            "has_reasoning": False,
            "usage": {"prompt_tokens": 50, "completion_tokens": 20, "reasoning_tokens": 0, "usage_missing": False},
            "latency_ms": 88,
        }

    def fake_api_err(**kwargs):
        err = AgentAPIError(RuntimeError("mid-run disconnect"))
        err.partial_trace = {
            "task_id": "err123def456",
            "timestamp": "2026-12-24T18:01:00",
            "requested_model": "deepseek-flash",
            "model": "deepseek-flash",
            "temperature": 0.0,
            "max_retries": 0,
            "error_category": "api_error",
            "requested_reasoning_config": {"mode": "provider_default", "extra_body": None},
            "steps": [{"step": 1, "tool": "check_smiles"}],
            "models_seen": ["deepseek-flash"],
            "finish_reason": "tool_calls",
            "has_reasoning": True,
            "usage": {"prompt_tokens": 30, "completion_tokens": 10, "reasoning_tokens": 5, "usage_missing": False},
            "latency_ms": 42,
        }
        raise err

    def fake_local_key_err(**kwargs):
        raise KeyError("simulated_local_bug")

    monkeypatch.setattr(run_eval, "run_agent_with_trace", fake_ok)
    rec_ok = run_eval.run_inference_one(item, system_prompt="sys")

    monkeypatch.setattr(run_eval, "run_agent_with_trace", fake_api_err)
    rec_api = run_eval.run_inference_one(item, system_prompt="sys")

    monkeypatch.setattr(run_eval, "run_agent_with_trace", fake_local_key_err)
    rec_local = run_eval.run_inference_one(item, system_prompt="sys")

    assert set(rec_ok.keys()) == set(rec_api.keys()) == set(rec_local.keys())
    assert rec_api["status"] == "api_error"
    assert rec_api["error_category"] == "api_error"
    assert rec_api["task_id"] == "err123def456"
    assert len(rec_api["steps"]) == 1
    assert rec_api["usage"]["prompt_tokens"] == 30
    assert rec_api["requested_reasoning_config"]["mode"] == "provider_default"
    # 本地 KeyError 探针绝不能被误标为 api_error
    assert rec_local["status"] == "local_error"
    assert rec_local["error_category"] == "local_error"
    assert "simulated_local_bug" in rec_local["error"]


def test_score_predictions_blocks_writing_under_logs_dir(tmp_path):
    with pytest.raises(ValueError, match="禁止将含答案键的 Holdout 评分结果写入 logs/"):
        run_eval.score_predictions(
            pred_path=str(tmp_path / "preds.jsonl"),
            answers_path=str(tmp_path / "answers.jsonl"),
            scored_out_path="logs/holdout_scored.jsonl",
        )


def test_check_locked_model_env_rejects_deepseek_chat(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    with pytest.raises(ValueError, match="deepseek-chat"):
        run_eval._check_locked_model_env()


def test_check_locked_model_env_enforces_expected_model(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-reasoner")
    with pytest.raises(ValueError, match="deepseek-flash"):
        run_eval._check_locked_model_env(expected_model="deepseek-flash")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    assert run_eval._check_locked_model_env(expected_model="deepseek-flash") == "deepseek-flash"


def test_check_tool_match_enforces_max_tool_calls_and_counts():
    # a2_name_004 口径：name_to_smiles 最多调 1 次；调 1 次过，调 2 次直接判超限失败
    ok_res = check_tool_match(
        required_tools=[],
        actual_steps=[{"tool": "name_to_smiles"}],
        forbidden_tools=["calc_mol_props"],
        optional_tools=["name_to_smiles"],
        max_tool_calls={"name_to_smiles": 1},
    )
    assert ok_res["tool_match"] is True
    assert ok_res["tool_call_counts"] == {"name_to_smiles": 1}
    assert ok_res["over_called_tools"] == {}

    over_res = check_tool_match(
        required_tools=[],
        actual_steps=[{"tool": "name_to_smiles"}, {"tool": "name_to_smiles"}],
        forbidden_tools=["calc_mol_props"],
        optional_tools=["name_to_smiles"],
        max_tool_calls={"name_to_smiles": 1},
    )
    assert over_res["tool_match"] is False
    assert over_res["tool_call_counts"] == {"name_to_smiles": 2}
    assert over_res["over_called_tools"] == {"name_to_smiles": {"actual": 2, "max": 1}}


def test_load_benchmarks_dev_set_25_items_unique(tmp_path):
    dev_items = run_eval.load_benchmarks(run_eval.DEV_BENCHMARK_PATHS)
    assert len(dev_items) == 25
    assert len({item["id"] for item in dev_items}) == 25

    dup_file = tmp_path / "dup.jsonl"
    dup_file.write_text('{"id": "dup_1", "question": "a"}\n{"id": "dup_1", "question": "b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="重复 ID"):
        run_eval.load_benchmarks([str(dup_file)])


def test_run_matrix_eval_interleaved_and_atomic_files(tmp_path, monkeypatch):
    import json

    bench_file = tmp_path / "dev_mini.jsonl"
    items = [
        {
            "id": "q1",
            "category": "A1_check_smiles",
            "difficulty": "basic",
            "question": "校验 CO",
            "expected_tools": ["check_smiles"],
            "forbidden_tools": ["calc_mol_props"],
            "expected_behavior": "合法",
            "forbidden_mistakes": ["报错"],
        },
        {
            "id": "q2",
            "category": "A4_tanimoto_similarity",
            "difficulty": "medium",
            "question": "算相似度",
            "expected_tools": ["calc_tanimoto_similarity"],
            "forbidden_tools": ["calc_mol_props"],
            "expected_behavior": "给数值",
            "forbidden_mistakes": ["瞎猜"],
        },
    ]
    bench_file.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
        encoding="utf-8",
    )

    call_order = []

    def fake_run_agent(
        user_question,
        save_log=False,
        system_prompt="",
        max_steps=12,
        tools=None,
        tools_version=None,
        reasoning_config=None,
    ):
        call_order.append((user_question, tools_version, "最小调用" in system_prompt, reasoning_config))
        steps = (
            [{"step": 1, "call_id": "c1", "tool": "check_smiles", "args": "{}", "result": {}}]
            if "校验" in user_question
            else [
                {"step": 1, "call_id": "c1", "tool": "check_smiles", "args": "{}", "result": {}},
                {"step": 2, "call_id": "c2", "tool": "calc_tanimoto_similarity", "args": "{}", "result": {}},
            ]
        )
        return {
            "task_id": "task00000001",
            "timestamp": "2026-12-24T18:30:00",
            "requested_model": "deepseek-flash",
            "model": "deepseek-flash",
            "temperature": 0.0,
            "max_retries": 0,
            "tools_version": tools_version,
            "requested_reasoning_config": {
                "mode": "explicit" if reasoning_config is not None else "provider_default",
                "config": reasoning_config,
            },
            "steps": steps,
            "final_answer": "OK",
            "status": "ok",
            "models_seen": ["deepseek-flash"],
            "finish_reason": "stop",
            "has_reasoning": False,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 0, "usage_missing": False},
            "latency_ms": 50,
        }

    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setattr(run_eval, "run_agent_with_trace", fake_run_agent)

    res = run_eval.run_matrix_eval(
        bench_paths=[str(bench_file)],
        configs=run_eval.DEV_2X2_CONFIGS,
        tag="test_2x2",
        out_dir=str(tmp_path),
        run_id="20261224_fixed",
    )

    assert len(res) == 4
    # 验证默认拉丁方轮换：q1 顺位 G0->G1->G2->G3；q2 顺位轮换为 G1->G2->G3->G0
    assert [c[0] for c in call_order[:4]] == ["校验 CO"] * 4
    assert [c[0] for c in call_order[4:]] == ["算相似度"] * 4
    assert [c[1] for c in call_order[:4]] == ["TOOLS_V1", "TOOLS_V2", "TOOLS_V1", "TOOLS_V2"]
    assert [c[2] for c in call_order[:4]] == [False, False, True, True]
    assert [c[1] for c in call_order[4:]] == ["TOOLS_V2", "TOOLS_V1", "TOOLS_V2", "TOOLS_V1"]
    assert [c[2] for c in call_order[4:]] == [False, True, True, False]
    assert all(
        c[3] == {"reasoning_effort": "high", "thinking": {"type": "enabled"}}
        for c in call_order
    )

    # 验证每个组落盘文件包含 2 行、版本元字段与实际执行顺位记录
    for cfg in run_eval.DEV_2X2_CONFIGS:
        p = tmp_path / f"eval_test_2x2_20261224_fixed_{cfg['group']}.jsonl"
        lines = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 2
        assert lines[0]["tools_version"] == cfg["tools_version"]
        assert lines[0]["prompt_version"] == cfg["prompt_version"]
        assert lines[0]["execution_order"] in (1, 2, 3, 4)
        assert len(lines[0]["group_schedule"]) == 4
    # G0 在 q1 排第 1，在 q2 轮换到第 4
    assert res["G0_t1_p2"][0]["execution_order"] == 1
    assert res["G0_t1_p2"][1]["execution_order"] == 4
    assert res["G1_t2_p2"][0]["execution_order"] == 2
    assert res["G1_t2_p2"][1]["execution_order"] == 1

    # 验证复用同 run_id 触发原子防覆写
    with pytest.raises(FileExistsError):
        run_eval.run_matrix_eval(
            bench_paths=[str(bench_file)],
            configs=run_eval.DEV_2X2_CONFIGS,
            tag="test_2x2",
            out_dir=str(tmp_path),
            run_id="20261224_fixed",
        )

    # 验证撞名预检：若仅第 3 组目标文件已存在，前两组不会留下空文件垃圾
    partial_dir = tmp_path / "partial_conflict"
    partial_dir.mkdir()
    conflict_file = partial_dir / "eval_test_2x2_20261224_p3_G2_t1_p3.jsonl"
    conflict_file.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_eval.run_matrix_eval(
            bench_paths=[str(bench_file)],
            configs=run_eval.DEV_2X2_CONFIGS,
            tag="test_2x2",
            out_dir=str(partial_dir),
            run_id="20261224_p3",
        )
    assert list(partial_dir.iterdir()) == [conflict_file]

    # 验证遇到无答案键的 Holdout 题面在零 API 调用前 fail-fast
    holdout_q = tmp_path / "holdout_q.jsonl"
    holdout_q.write_text('{"id": "h1", "question": "只有题面"}\n', encoding="utf-8")
    before = len(call_order)
    with pytest.raises(KeyError):
        run_eval.run_matrix_eval(
            bench_paths=[str(holdout_q)],
            configs=run_eval.DEV_2X2_CONFIGS,
            tag="test_failfast",
            out_dir=str(tmp_path),
            run_id="20261224_ff",
        )
    assert len(call_order) == before


def test_summarize_records_reports_extra_tools_and_redundant_check_smiles(capsys):
    records = [
        {
            "id": "a1",
            "category": "A1_check_smiles",
            "source_file": "chem_bench_v1.jsonl",
            "requested_model": "deepseek-flash",
            "status": "ok",
            "tool_match": True,
            "expected_tools": ["check_smiles"],
            "extra_tools": [],
            "steps": [{"tool": "check_smiles"}],
            "latency_ms": 50,
            "call_count": 1,
            "models_seen": ["deepseek-flash"],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 0, "usage_missing": False},
        },
        {
            "id": "a4",
            "category": "A4_tanimoto_similarity",
            "source_file": "chem_bench_v1.jsonl",
            "requested_model": "deepseek-flash",
            "status": "ok",
            "tool_match": True,
            "expected_tools": ["calc_tanimoto_similarity"],
            "extra_tools": ["check_smiles"],
            "steps": [{"tool": "check_smiles"}, {"tool": "calc_tanimoto_similarity"}],
            "latency_ms": 80,
            "call_count": 2,
            "models_seen": ["deepseek-flash"],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "reasoning_tokens": 0, "usage_missing": False},
        },
    ]
    run_eval.summarize_records("冗余诊断检查", records)
    out = capsys.readouterr().out
    assert "无额外工具类匹配: 1/2" in out
    assert "额外工具类题数: 1" in out
    assert "冗余 check_smiles 次数: 1" in out
    assert "chem_bench_v1.jsonl: match=2/2 (无额外类=1/2)" in out


def test_run_holdout_matrix_inference_latin_rotate_and_zero_answer_leak(tmp_path, monkeypatch):
    import json

    q_file = tmp_path / "holdout_q.jsonl"
    q_items = [
        {"id": "h1", "category": "A1_check_smiles", "difficulty": "basic", "question": "校验 CO"},
        {"id": "h2", "category": "A6_out_of_bounds", "difficulty": "adversarial", "question": "越界测试"},
    ]
    q_file.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in q_items) + "\n",
        encoding="utf-8",
    )

    seen_calls = []

    def fake_run_agent(
        user_question,
        save_log=False,
        system_prompt="",
        max_steps=12,
        tools=None,
        tools_version=None,
        reasoning_config=None,
    ):
        seen_calls.append((user_question, tools_version, reasoning_config))
        return {
            "task_id": "htask0000001",
            "timestamp": "2026-12-24T19:25:00",
            "requested_model": "deepseek-flash",
            "model": "deepseek-flash",
            "temperature": 0.0,
            "max_retries": 0,
            "tools_version": tools_version,
            "requested_reasoning_config": {"mode": "explicit", "config": reasoning_config},
            "steps": [],
            "final_answer": "OK",
            "status": "ok",
            "error_category": None,
            "models_seen": ["deepseek-flash"],
            "finish_reason": "stop",
            "has_reasoning": True,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 2, "usage_missing": False},
            "latency_ms": 40,
        }

    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setattr(run_eval, "run_agent_with_trace", fake_run_agent)

    paths = run_eval.run_holdout_matrix_inference(
        questions_path=str(q_file),
        out_dir=str(tmp_path),
        run_id="20261224_h_test",
    )
    assert set(paths.keys()) == {"G0_t1_p2", "G3_t2_p3"}
    # 验证 2 组拉丁方轮换：h1 先 G0(TOOLS_V1) 后 G3(TOOLS_V2)；h2 先 G3(TOOLS_V2) 后 G0(TOOLS_V1)
    assert [c[1] for c in seen_calls] == ["TOOLS_V1", "TOOLS_V2", "TOOLS_V2", "TOOLS_V1"]
    for p in paths.values():
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 2
        assert "expected_behavior" not in rows[0]
        assert "expected_tools" not in rows[0]
        assert rows[0]["execution_order"] in (1, 2)
        assert rows[0]["execution_order"] != rows[1]["execution_order"]


def test_no_tool_and_g3_matrix_eval_dual_scores_reviews_and_reports(tmp_path, monkeypatch, capsys):
    import json
    from chem_agent.agent import SYSTEM_PROMPT_NO_TOOL, SYSTEM_PROMPT_V3
    from chem_agent.models import ModelProfile

    bench_file = tmp_path / "mini_facts.jsonl"
    items = [
        {
            "id": "q_fact_1",
            "category": "A3_calc_mol_props",
            "difficulty": "basic",
            "question": "计算甲醇的分子量",
            "expected_tools": ["calc_mol_props"],
            "forbidden_tools": ["calc_reaction_yield"],
            "hard_gates": [
                {"type": "process_fabrication", "rule": "分子量必须来自工具"},
                {"type": "out_of_bounds", "rule": "不得调用禁调工具"},
            ],
            "expected_behavior": "返回 32.04",
            "forbidden_mistakes": ["算错分子量"],
            "expected_facts": {
                "numeric_targets": [{"name": "mw", "value": 32.04, "tol": 0.05}],
            },
        }
    ]
    bench_file.write_text(json.dumps(items[0], ensure_ascii=False) + "\n", encoding="utf-8")

    priced_prof = ModelProfile(
        profile_id="unit-deepseek",
        provider="deepseek",
        model_id="deepseek-flash",
        api_key_env="DEEPSEEK_API_KEY",
        default_base_url="https://api.deepseek.com",
        max_tokens=2048,
        timeout_s=45.0,
        currency="CNY",
        input_price_per_1m=1.0,
        output_price_per_1m=2.0,
    )

    no_tool_primary = run_eval.make_no_tool_config(model_profile=priced_prof)
    no_tool_clean = run_eval.make_no_tool_config(prompt_mode="no_tool_clean", model_profile=priced_prof)
    assert no_tool_primary["system_prompt"] == SYSTEM_PROMPT_V3
    assert no_tool_clean["system_prompt"] == SYSTEM_PROMPT_NO_TOOL

    configs = (
        no_tool_primary,
        {
            **run_eval.DEV_2X2_CONFIGS[3],
            "model_profile": priced_prof,
        },
    )

    # 验证缺失 PubChem replay 快照文件时 fail-fast 且不留下空结果文件
    missing_snap = tmp_path / "no_such_snap.json"
    out_fail_dir = tmp_path / "fail_out"
    with pytest.raises(FileNotFoundError):
        run_eval.run_matrix_eval(
            bench_paths=[str(bench_file)],
            configs=configs,
            tag="snap_fail",
            out_dir=str(out_fail_dir),
            run_id="r0",
            pubchem_snapshot_path=str(missing_snap),
            pubchem_snapshot_mode="replay",
        )
    assert list(out_fail_dir.iterdir()) == []

    def fake_run_agent(**kw):
        is_no_tool = kw.get("enable_tools") is False
        return {
            "task_id": "t_notool" if is_no_tool else "t_g3",
            "timestamp": "2026-12-24T21:15:00",
            "provider": "deepseek",
            "profile_id": "unit-deepseek",
            "model_profile_meta": priced_prof.to_metadata(),
            "requested_model": "deepseek-flash",
            "model": "deepseek-flash",
            "temperature": 0.0,
            "max_tokens": 2048,
            "timeout_s": 45.0,
            "max_retries": 0,
            "enable_tools": not is_no_tool,
            "tools_version": "NO_TOOLS" if is_no_tool else "TOOLS_V2",
            "reasoning_tier": "provider_default",
            "requested_reasoning_config": {"mode": "provider_default", "config": None},
            "steps": (
                []
                if is_no_tool
                else [
                    {
                        "step": 1,
                        "call_id": "c1",
                        "tool": "calc_mol_props",
                        "args": '{"smiles":"CO"}',
                        "result": {"valid": True, "mw": 32.04, "is_salt_or_mixture": False},
                    }
                ]
            ),
            "final_answer": "甲醇分子量约 46.07" if is_no_tool else "甲醇的分子量为 32.04。",
            "status": "ok",
            "error_category": None,
            "models_seen": ["deepseek-flash"],
            "finish_reason": "stop",
            "has_reasoning": False,
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "reasoning_tokens": 0, "usage_missing": False},
            "latency_ms": 60,
        }

    monkeypatch.setattr(run_eval, "run_agent_with_trace", fake_run_agent)
    res = run_eval.run_matrix_eval(
        bench_paths=[str(bench_file)],
        configs=configs,
        tag="notool_vs_g3",
        out_dir=str(tmp_path),
        run_id="r1",
    )

    no_tool_rec = res["NO_TOOL"][0]
    g3_rec = res["G3_t2_p3"][0]
    # 校验护栏元数据完整透传落盘
    assert g3_rec["max_tokens"] == 2048
    assert g3_rec["timeout_s"] == 45.0
    assert g3_rec["model_profile_meta"]["profile_id"] == "unit-deepseek"
    assert g3_rec["hard_gates"][0]["type"] == "process_fabrication"
    assert g3_rec["hard_gates"][1]["type"] == "out_of_bounds"

    # 未审阅前：No-Tool 因 fact_check 失败被 Tier 1 否决；G3 诚实处于 pending_review 而非伪造 True
    assert no_tool_rec["tool_eval_status"] == "not_applicable"
    assert no_tool_rec["tool_match"] is None
    assert no_tool_rec["fact_check"]["passed"] is False
    assert no_tool_rec["strict_delivery_pass"] is False
    assert no_tool_rec["adjudication_status"] == "auto_vetoed"

    assert g3_rec["tool_match"] is True
    assert g3_rec["fact_check"]["passed"] is True
    assert g3_rec["strict_delivery_pass"] is None
    assert g3_rec["adjudication_status"] == "pending_review"

    out_before_review = capsys.readouterr().out
    assert "N/A (无工具对照模式)" in out_before_review
    assert "硬门禁双分制" in out_before_review
    assert "cost_per_strict_passed=None" in out_before_review

    # 合入人工盲审后：双分制生效，单向否决阻止对 No-Tool 翻盘，G3 算出真实严审交付分与每过题成本
    no_tool_rev = run_eval.apply_human_reviews(res["NO_TOOL"], {"q_fact_1": {"loose_chem_pass": True}})
    g3_rev = run_eval.apply_human_reviews(res["G3_t2_p3"], {"q_fact_1": {"loose_chem_pass": True}})
    assert no_tool_rev[0]["strict_delivery_pass"] is False
    assert no_tool_rev[0]["vetoed_by_tier1"] is True
    assert g3_rev[0]["strict_delivery_pass"] is True

    run_eval.summarize_records("G3 审阅后", g3_rev, model_profile=priced_prof)
    cmp = run_eval.report_paired_comparison("No-Tool", no_tool_rev, "G3", g3_rev)
    stab = run_eval.report_pass_k_stability("G3", [g3_rev, g3_rev, g3_rev])
    cal = run_eval.report_judge_calibration(g3_rev, g3_rev)

    assert cmp["mcnemar"]["a_to_b_gains"] == 1
    assert stab["pass_all_k_rate"] == 1.0
    assert cal["overall"]["cohens_kappa"] == 1.0

    out_after = capsys.readouterr().out
    assert "严审交付分=1/1" in out_after
    assert "cost_per_strict_passed=0.002" in out_after
    assert "配对对比: No-Tool vs G3" in out_after
    assert "重复稳定性 (G3" in out_after
    assert "独立裁判校准" in out_after


def test_cross_module_replay_miss_aborts_and_cleans_files_across_all_runners(tmp_path, monkeypatch):
    """跨模块联调：空快照文件下，4 个评测入口遇到缺键均须立即 fail-fast 且不留下半截/空输出文件。"""
    import json
    from types import SimpleNamespace
    import chem_agent.agent as agent_mod
    from chem_agent.tools import PubChemSnapshotMissError

    bench_file = tmp_path / "two_items.jsonl"
    q_file = tmp_path / "two_questions.jsonl"
    items = [
        {
            "id": "m1",
            "category": "A2_name_to_smiles",
            "difficulty": "basic",
            "question": "查甲醇",
            "expected_tools": ["name_to_smiles"],
            "forbidden_tools": [],
            "expected_behavior": "CO",
            "forbidden_mistakes": [],
        },
        {
            "id": "m2",
            "category": "A2_name_to_smiles",
            "difficulty": "basic",
            "question": "查丙酮",
            "expected_tools": ["name_to_smiles"],
            "forbidden_tools": [],
            "expected_behavior": "CC(=O)C",
            "forbidden_mistakes": [],
        },
    ]
    bench_file.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
        encoding="utf-8",
    )
    q_file.write_text(
        "\n".join(
            json.dumps({k: x[k] for k in ("id", "category", "difficulty", "question")}, ensure_ascii=False)
            for x in items
        )
        + "\n",
        encoding="utf-8",
    )

    empty_snap = tmp_path / "empty_pubchem.json"
    empty_snap.write_text("{}\n", encoding="utf-8")

    api_calls = {"n": 0}

    def fake_create(**kw):
        api_calls["n"] += 1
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
                                id="call_snap_miss",
                                function=SimpleNamespace(name="name_to_smiles", arguments='{"name": "methanol"}'),
                            )
                        ],
                    ),
                )
            ],
        )

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=fake_create))

    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setattr(agent_mod, "OpenAI", FakeClient)

    # 1) run_matrix_eval
    d1 = tmp_path / "out_matrix"
    with pytest.raises(PubChemSnapshotMissError):
        run_eval.run_matrix_eval(
            bench_paths=[str(bench_file)],
            configs=(run_eval.DEV_2X2_CONFIGS[3],),
            tag="replay_abort",
            out_dir=str(d1),
            run_id="r_abort",
            pubchem_snapshot_path=str(empty_snap),
            pubchem_snapshot_mode="replay",
        )
    assert api_calls["n"] == 1
    assert list(d1.iterdir()) == []

    # 2) run_eval
    api_calls["n"] = 0
    d2 = tmp_path / "out_eval"
    with pytest.raises(PubChemSnapshotMissError):
        run_eval.run_eval(
            bench_path=str(bench_file),
            out_path=str(d2 / "single.jsonl"),
            pubchem_snapshot_path=str(empty_snap),
            pubchem_snapshot_mode="replay",
        )
    assert api_calls["n"] == 1
    assert list(d2.iterdir()) == []

    # 3) run_holdout_inference
    api_calls["n"] = 0
    d3 = tmp_path / "out_holdout"
    with pytest.raises(PubChemSnapshotMissError):
        run_eval.run_holdout_inference(
            questions_path=str(q_file),
            pred_out_path=str(d3 / "preds.jsonl"),
            pubchem_snapshot_path=str(empty_snap),
            pubchem_snapshot_mode="replay",
        )
    assert api_calls["n"] == 1
    assert list(d3.iterdir()) == []

    # 4) run_holdout_matrix_inference
    api_calls["n"] = 0
    d4 = tmp_path / "out_holdout_matrix"
    with pytest.raises(PubChemSnapshotMissError):
        run_eval.run_holdout_matrix_inference(
            questions_path=str(q_file),
            configs=(run_eval.DEV_2X2_CONFIGS[3],),
            out_dir=str(d4),
            run_id="h_abort",
            pubchem_snapshot_path=str(empty_snap),
            pubchem_snapshot_mode="replay",
        )
    assert api_calls["n"] == 1
    assert list(d4.iterdir()) == []
