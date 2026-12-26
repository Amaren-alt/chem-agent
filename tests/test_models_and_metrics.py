"""ModelProfile 模型适配层与 eval_metrics 统计/核验/四层归因/双分制离线单测。"""

import pytest

from chem_agent.eval_metrics import (
    classify_four_layer_errors,
    cohens_kappa_and_calibration,
    compare_paired_results,
    evaluate_dual_scores,
    mcnemar_exact,
    pass_k_stability,
    summarize_cost_per_passed,
    verify_answer_facts,
    wilson_ci,
)
from chem_agent.models import (
    BUILTIN_PROFILES,
    ModelProfile,
    estimate_cost_from_usage,
    resolve_model_profile,
)


def test_model_profile_validation_deep_immutability_and_env_resolution(monkeypatch):
    # 拒绝漂移别名 deepseek-chat
    with pytest.raises(ValueError, match="deepseek-chat"):
        ModelProfile(
            profile_id="bad",
            provider="deepseek",
            model_id="deepseek-chat",
            api_key_env="DEEPSEEK_API_KEY",
            default_base_url="https://api.deepseek.com",
        )

    # 拒绝非公共交集 tool_choice
    with pytest.raises(ValueError, match="auto"):
        ModelProfile(
            profile_id="bad_tc",
            provider="glm",
            model_id="glm-4.5",
            api_key_env="ZHIPUAI_API_KEY",
            default_base_url="https://open.bigmodel.cn/api/paas/v4",
            tool_choice="required",
        )

    # 深不可变：reasoning_config 及其嵌套字典都不可原地修改
    ds_high = resolve_model_profile("deepseek-flash-high")
    with pytest.raises(TypeError):
        ds_high.reasoning_config["reasoning_effort"] = "low"  # type: ignore[index]
    with pytest.raises(TypeError):
        ds_high.reasoning_config["thinking"]["type"] = "disabled"  # type: ignore[index]
    copied = ds_high.reasoning_config_copy()
    copied["reasoning_effort"] = "low"
    assert ds_high.reasoning_config["reasoning_effort"] == "high"
    assert ds_high.to_metadata()["reasoning_config"]["reasoning_effort"] == "high"

    prof = resolve_model_profile("kimi-k3.2-flash-guarded")
    assert prof.provider == "moonshot"
    assert prof.temperature is None
    assert prof.max_tokens == 4096
    assert prof.max_retries == 0

    monkeypatch.setenv("MOONSHOT_BASE_URL", "https://custom.moonshot.example/v1")
    assert prof.resolve_base_url() == "https://custom.moonshot.example/v1"

    with pytest.raises(KeyError, match="未知的 ModelProfile"):
        resolve_model_profile("does-not-exist")

    assert {
        "deepseek-flash-high",
        "qwen4-35b-a3b-thinking",
        "qwen4-max-high",
        "qwen3.8-flash-thinking",
        "glm-5.3-flash-high",
        "glm-5.3-flash-max",
        "glm-5.4-high",
        "minimax-m4-high",
        "qwen-plus-compat",
        "glm-4.5-compat",
        "kimi-k3.2-flash-guarded",
    }.issubset(set(BUILTIN_PROFILES.keys()))

    ds_high_priced = resolve_model_profile("deepseek-flash-high")
    assert ds_high_priced.input_price_per_1m == pytest.approx(1.00)
    assert ds_high_priced.output_price_per_1m == pytest.approx(4.00)
    assert ds_high_priced.max_tokens == 8192
    assert ds_high_priced.timeout_s == pytest.approx(90.0)

    qwen4 = resolve_model_profile("qwen4-35b-a3b-thinking")
    assert qwen4.model_id == "qwen4-35b-a3b"
    assert qwen4.reasoning_tier == "high"
    assert qwen4.reasoning_config_copy() == {"enable_thinking": True, "reasoning_effort": "high"}
    assert qwen4.max_tokens == 8192
    assert qwen4.input_price_per_1m == pytest.approx(0.40)
    assert qwen4.output_price_per_1m == pytest.approx(2.40)

    glm53 = resolve_model_profile("glm-5.3-flash-high")
    assert glm53.model_id == "glm-5.3-flash"
    assert glm53.reasoning_tier == "high"
    assert glm53.reasoning_config_copy() == {
        "reasoning_effort": "high",
        "thinking": {"type": "enabled"},
    }
    assert glm53.max_tokens == 8192
    assert glm53.input_price_per_1m == pytest.approx(0.80)
    assert glm53.output_price_per_1m == pytest.approx(2.80)

    glm53_max = resolve_model_profile("glm-5.3-flash-max")
    assert glm53_max.reasoning_tier == "max"
    assert glm53_max.reasoning_config_copy() == {
        "reasoning_effort": "max",
        "thinking": {"type": "enabled"},
    }

    qwen4_max = resolve_model_profile("qwen4-max-high")
    assert qwen4_max.model_id == "qwen4-max"
    assert qwen4_max.provider == "qwen"
    assert qwen4_max.reasoning_tier == "high"
    assert qwen4_max.reasoning_config_copy() == {"enable_thinking": True, "reasoning_effort": "high"}
    assert qwen4_max.max_tokens == 8192
    assert qwen4_max.input_price_per_1m == pytest.approx(10.00)
    assert qwen4_max.output_price_per_1m == pytest.approx(30.00)

    glm54 = resolve_model_profile("glm-5.4-high")
    assert glm54.model_id == "glm-5.4"
    assert glm54.provider == "glm"
    assert glm54.reasoning_tier == "high"
    assert glm54.reasoning_config_copy() == {
        "reasoning_effort": "high",
        "thinking": {"type": "enabled"},
    }
    assert glm54.max_tokens == 8192
    assert glm54.input_price_per_1m == pytest.approx(8.00)
    assert glm54.output_price_per_1m == pytest.approx(28.00)

    mm4 = resolve_model_profile("minimax-m4-high")
    assert mm4.model_id == "MiniMax-M4"
    assert mm4.provider == "minimax"
    assert mm4.api_key_env == "MINIMAX_API_KEY"
    assert mm4.temperature is None
    assert mm4.reasoning_tier == "high"
    assert mm4.reasoning_config_copy() == {"reasoning_effort": "high"}
    assert mm4.max_tokens == 8192
    assert mm4.input_price_per_1m == pytest.approx(5.00)
    assert mm4.output_price_per_1m == pytest.approx(20.00)
    monkeypatch.setenv("MINIMAX_BASE_URL", "https://api.minimax.io/v1")
    assert mm4.resolve_base_url() == "https://api.minimax.io/v1"


def test_pubchem_snapshot_case_normalization_and_frozen_holdout_v2_replay():
    from pathlib import Path
    from chem_agent.tools import (
        _pubchem_snapshot_key,
        get_ghs_safety,
        name_to_smiles,
        pubchem_snapshot,
    )

    # /compound/name/ 路径段大小写归一化；SMILES POST data 保持严格区分大小写
    k_lower = _pubchem_snapshot_key(
        "GET",
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/warfarin/property/CanonicalSMILES/JSON",
    )
    k_upper = _pubchem_snapshot_key(
        "GET",
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/Warfarin/property/CanonicalSMILES/JSON",
    )
    assert k_lower == k_upper

    k_smi_lower = _pubchem_snapshot_key(
        "POST",
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/cids/JSON",
        data={"smiles": "c1ccccc1"},
    )
    k_smi_upper = _pubchem_snapshot_key(
        "POST",
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/cids/JSON",
        data={"smiles": "C1CCCCC1"},
    )
    assert k_smi_lower != k_smi_upper

    # 严格离线 replay 核验冻结的 Holdout-v2 快照（含大小写归一化、404、诚实 null 与 Not Classified）
    frozen = Path("benchmark/snapshots/holdout_v2_pubchem_snapshot.json")
    assert frozen.exists()
    with pubchem_snapshot(frozen, mode="replay") as stats:
        r_warf = name_to_smiles("Warfarin")
        assert r_warf["valid"] is True
        r_fake = name_to_smiles("phenprolorone-z7")
        assert r_fake["valid"] is False
        assert r_fake["error_type"] == "not_found"
        r_dipep = get_ghs_safety("L-leucyl-L-alanine", query_type="name")
        assert r_dipep["valid"] is True
        assert r_dipep["has_ghs_data"] is False
        r_gly = get_ghs_safety("GLYCEROL", query_type="name")
        assert r_gly["valid"] is True
        assert r_gly["has_ghs_data"] is True
        assert r_gly["ghs_classified"] is False
        r_cin = get_ghs_safety("N#C/C=C/c1ccccc1", query_type="smiles")
        assert r_cin["valid"] is True
        assert r_cin["signal_word_strictest"] == "Danger"
    assert stats["misses"] == 0

    # 独立离线 Mock 故障注入快照：验证 timeout / HTTP 500 / bad_json 均返回 retryable=True 结构化错误
    fault_snap = Path("benchmark/snapshots/mock_fault_injection_snapshot.json")
    assert fault_snap.exists()
    with pubchem_snapshot(fault_snap, mode="replay"):
        r_to = name_to_smiles("methanol")
        assert r_to["valid"] is False
        assert r_to["error_type"] == "timeout"
        assert r_to["retryable"] is True

        r_500 = name_to_smiles("acetone")
        assert r_500["valid"] is False
        assert r_500["error_type"] == "http_error"
        assert r_500["retryable"] is True

        r_bad = name_to_smiles("ethanol")
        assert r_bad["valid"] is False
        assert r_bad["error_type"] == "bad_response"
        assert r_bad["retryable"] is False


def test_holdout_v2_runner_preflight_and_snapshot_copy(tmp_path, monkeypatch):
    import run_holdout_v2_benchmark as runner

    configs = runner.build_holdout_v2_configs()
    assert [c["group"] for c in configs] == [
        "deepseek_no_tool",
        "deepseek_g3",
        "qwen4_g3",
        "glm53_g3",
    ]
    assert configs[0]["enable_tools"] is False
    assert all(c["enable_tools"] is True for c in configs[1:])

    monkeypatch.setattr(runner, "load_dotenv", lambda: None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-fake-test")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-qw-fake-test")
    monkeypatch.setenv("ZHIPUAI_API_KEY", "zp-glm-fake-test")

    info = runner.preflight_summary(configs)
    assert info["question_count"] == 30
    assert info["total_runs"] == 120
    assert info["frozen_snapshot_entries"] >= 50
    assert info["all_keys_ready"] is True
    assert "sk-ds-fake-test" not in str(info)

    copied = tmp_path / "run_copy_snapshot.json"
    count = runner.prepare_run_snapshot_copy(runner.FROZEN_PUBCHEM_SNAPSHOT_PATH, copied)
    assert count == info["frozen_snapshot_entries"]
    assert copied.exists()
    with pytest.raises(FileExistsError):
        runner.prepare_run_snapshot_copy(runner.FROZEN_PUBCHEM_SNAPSHOT_PATH, copied)

    exp_configs = runner.build_holdout_v2_expansion4_configs()
    assert [c["group"] for c in exp_configs] == [
        "qwen4_max_g3",
        "qwen38_flash_g3",
        "glm54_g3",
        "minimax_m4_g3",
    ]
    assert all(c["enable_tools"] is True and c["tools_version"] == "TOOLS_V2" for c in exp_configs)
    monkeypatch.setenv("MINIMAX_API_KEY", "mm-fake-test")
    exp_info = runner.preflight_summary(exp_configs)
    assert exp_info["total_runs"] == 120
    assert exp_info["all_keys_ready"] is True
    assert "mm-fake-test" not in str(exp_info)


def test_record_or_replay_does_not_persist_transient_failures(tmp_path, monkeypatch):
    import json
    import requests
    from chem_agent import tools as tools_mod

    snap = tmp_path / "ror_snap.json"
    snap.write_text("{}", encoding="utf-8")

    # 1) 瞬时超时不落盘
    def fake_timeout(*args, **kwargs):
        raise requests.Timeout("transient timeout")

    monkeypatch.setattr(tools_mod.requests, "get", fake_timeout)
    with tools_mod.pubchem_snapshot(snap, mode="record_or_replay"):
        r1 = tools_mod.name_to_smiles("methanol")
    assert r1["error_type"] == "timeout"
    assert json.loads(snap.read_text(encoding="utf-8")) == {}

    # 2) HTTP 500 与坏 JSON 不落盘
    class FakeResp:
        def __init__(self, code, bad_json=False, payload=None):
            self.status_code = code
            self._bad_json = bad_json
            self._payload = payload

        def json(self):
            if self._bad_json:
                raise ValueError("bad json")
            return self._payload

    monkeypatch.setattr(tools_mod.requests, "get", lambda *a, **kw: FakeResp(500, payload={}))
    with tools_mod.pubchem_snapshot(snap, mode="record_or_replay"):
        r2 = tools_mod.name_to_smiles("methanol")
    assert r2["error_type"] == "http_error"
    assert json.loads(snap.read_text(encoding="utf-8")) == {}

    monkeypatch.setattr(tools_mod.requests, "get", lambda *a, **kw: FakeResp(200, bad_json=True))
    with tools_mod.pubchem_snapshot(snap, mode="record_or_replay"):
        r3 = tools_mod.name_to_smiles("methanol")
    assert r3["error_type"] == "bad_response"
    assert json.loads(snap.read_text(encoding="utf-8")) == {}

    # 3) 确定性 404 合法 JSON 正常落盘缓存
    monkeypatch.setattr(tools_mod.requests, "get", lambda *a, **kw: FakeResp(404, payload={"Fault": {}}))
    with tools_mod.pubchem_snapshot(snap, mode="record_or_replay"):
        r4 = tools_mod.name_to_smiles("fake_drug_xyz")
    assert r4["error_type"] == "not_found"
    assert len(json.loads(snap.read_text(encoding="utf-8"))) == 1


def test_agent_marks_reasoning_tokens_missing_when_provider_omits_details(monkeypatch):
    from types import SimpleNamespace
    from chem_agent import agent as agent_mod

    class FakeClient:
        class _Chat:
            class _Comp:
                @staticmethod
                def create(**kwargs):
                    return SimpleNamespace(
                        model="fake-model",
                        choices=[
                            SimpleNamespace(
                                finish_reason="stop",
                                message=SimpleNamespace(content="OK", tool_calls=None),
                            )
                        ],
                        usage=SimpleNamespace(
                            prompt_tokens=10,
                            completion_tokens=5,
                            completion_tokens_details=None,
                        ),
                    )

            completions = _Comp()

        chat = _Chat()

    monkeypatch.setattr(agent_mod, "OpenAI", lambda **kwargs: FakeClient())
    trace = agent_mod.run_agent_with_trace(
        "hi",
        enable_tools=False,
        save_log=False,
    )
    assert trace["usage"]["usage_missing"] is False
    assert trace["usage"]["reasoning_tokens"] == 0
    assert trace["usage"]["reasoning_tokens_missing"] is True


def test_probe_models_dry_run_and_mocked_roundtrip(monkeypatch):
    import probe_models

    # dry-run 不发起任何网络调用，且不暴露原始 Key
    monkeypatch.setattr(probe_models, "load_dotenv", lambda: None)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-real-secret-value")
    dry = probe_models.probe_profile("qwen4-35b-a3b-thinking", dry_run=True)
    assert dry["ok"] is True
    assert dry["key_present"] is True
    assert "sk-real-secret-value" not in str(dry)

    # 离线模拟两次 probe 调用（纯文本 + TOOLS_V2 闭环）
    def fake_run_agent_with_trace(question, **kwargs):
        assert kwargs["save_log"] is False
        if not kwargs["enable_tools"]:
            return {
                "status": "ok",
                "error_category": None,
                "error": None,
                "requested_model": "qwen4-35b-a3b",
                "models_seen": ["qwen4-35b-a3b"],
                "finish_reason": "stop",
                "has_reasoning": True,
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "reasoning_tokens": 20,
                    "usage_missing": False,
                },
                "latency_ms": 500,
                "steps": [],
                "final_answer": "甲醇的分子式为 CH4O。",
            }
        return {
            "status": "ok",
            "error_category": None,
            "error": None,
            "requested_model": "qwen4-35b-a3b",
            "models_seen": ["qwen4-35b-a3b"],
            "finish_reason": "stop",
            "has_reasoning": True,
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 120,
                "reasoning_tokens": 60,
                "usage_missing": False,
            },
            "latency_ms": 1200,
            "steps": [{"tool": "calc_mol_props"}],
            "final_answer": "CO 分子式 CH4O，分子量 32.04，LogP -0.39。",
        }

    monkeypatch.setattr(probe_models, "run_agent_with_trace", fake_run_agent_with_trace)
    live_mock = probe_models.probe_profile("qwen4-35b-a3b-thinking", dry_run=False)
    assert live_mock["ok"] is True
    assert live_mock["tools_v2_roundtrip"]["tools_called"] == ["calc_mol_props"]
    assert live_mock["plain_text"]["estimated_cost"] is not None


def test_estimate_cost_and_cost_per_strict_passed_strict_honesty():
    priced = ModelProfile(
        profile_id="test-priced",
        provider="deepseek",
        model_id="deepseek-flash",
        api_key_env="DEEPSEEK_API_KEY",
        default_base_url="https://api.deepseek.com",
        currency="CNY",
        input_price_per_1m=1.0,
        output_price_per_1m=2.0,
    )
    usage_ok = {"prompt_tokens": 1000, "completion_tokens": 500, "usage_missing": False}
    assert estimate_cost_from_usage(usage_ok, priced) == pytest.approx(0.002)
    assert estimate_cost_from_usage({"prompt_tokens": 0, "completion_tokens": 0, "usage_missing": True}, priced) is None

    # 1) 全量已审且含中途 api_error 账单（第 1 步已收响应并计费，第 2 步断网）：总账 = 0.006；通过 1 题 -> 0.006
    records_with_mid_api_err = [
        {"status": "ok", "strict_delivery_pass": True, "response_received": True, "usage": usage_ok},
        {"status": "ok", "strict_delivery_pass": False, "response_received": True, "usage": usage_ok},
        {"status": "api_error", "strict_delivery_pass": None, "response_received": True, "usage": usage_ok},
    ]
    summary = summarize_cost_per_passed(records_with_mid_api_err, priced)
    assert summary["pass_key"] == "strict_delivery_pass"
    assert summary["total_cost"] == pytest.approx(0.006)
    assert summary["cost_per_passed_task"] == pytest.approx(0.006)
    assert summary["usage_missing_count"] == 0
    assert summary["pending_review_count"] == 0

    # 1b) 首步即 api_error（未收到任何响应 response_received=False / usage_missing=True）：
    #     按缺报 usage 处理，绝不静默假定花费为 0
    records_with_first_step_fail = [
        {"status": "ok", "strict_delivery_pass": True, "response_received": True, "usage": usage_ok},
        {
            "status": "api_error",
            "strict_delivery_pass": None,
            "response_received": False,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "usage_missing": True},
        },
    ]
    s_first_fail = summarize_cost_per_passed(records_with_first_step_fail, priced)
    assert s_first_fail["usage_missing_count"] == 1
    assert s_first_fail["total_cost"] is None
    assert s_first_fail["cost_per_passed_task"] is None
    assert s_first_fail["partial_known_cost"] == pytest.approx(0.002)

    # 2) 含未审题（strict_delivery_pass=None）时，total_cost 可算但 cost_per_passed_task 必须为 None
    records_pending = [
        {"status": "ok", "strict_delivery_pass": True, "models_seen": ["deepseek-flash"], "usage": usage_ok},
        {"status": "ok", "strict_delivery_pass": None, "models_seen": ["deepseek-flash"], "usage": usage_ok},
    ]
    s_pending = summarize_cost_per_passed(records_pending, priced)
    assert s_pending["total_cost"] == pytest.approx(0.004)
    assert s_pending["pending_review_count"] == 1
    assert s_pending["cost_per_passed_task"] is None

    # 3) 只要含缺报 usage，total_cost 与 cost_per_passed_task 必须全为 None，仅 partial_known_cost 留存已知部分和
    records_missing = [
        {"status": "ok", "strict_delivery_pass": True, "models_seen": ["deepseek-flash"], "usage": usage_ok},
        {"status": "ok", "strict_delivery_pass": True, "models_seen": ["deepseek-flash"], "usage": {"prompt_tokens": 0, "completion_tokens": 0, "usage_missing": True}},
    ]
    s_miss = summarize_cost_per_passed(records_missing, priced)
    assert s_miss["usage_missing_count"] == 1
    assert s_miss["total_cost"] is None
    assert s_miss["cost_per_passed_task"] is None
    assert s_miss["partial_known_cost"] == pytest.approx(0.002)


def test_wilson_ci_and_mcnemar_exact():
    ci_12_14 = wilson_ci(12, 14)
    assert ci_12_14["rate"] == pytest.approx(0.8571, abs=1e-4)
    assert ci_12_14["ci_low"] == pytest.approx(0.6006, abs=1e-3)
    assert ci_12_14["ci_high"] == pytest.approx(0.9599, abs=1e-3)

    ci_empty = wilson_ci(0, 0)
    assert ci_empty["rate"] is None and ci_empty["ci_low"] is None

    mc_sig = mcnemar_exact(a_pass_b_fail=0, a_fail_b_pass=6)
    assert mc_sig["a_to_b_gains"] == 6
    assert mc_sig["a_to_b_regressions"] == 0
    assert mc_sig["p_value"] == pytest.approx(0.03125, abs=1e-6)
    assert mc_sig["significant_0_05"] is True

    mc_noise = mcnemar_exact(a_pass_b_fail=0, a_fail_b_pass=1)
    assert mc_noise["p_value"] == 1.0
    assert mc_noise["significant_0_05"] is False


def test_compare_paired_results_supports_nested_keys_and_skips_api_error():
    rec_a = [
        {"id": "q1", "status": "ok", "fact_check": {"passed": False}},
        {"id": "q2", "status": "ok", "fact_check": {"passed": True}},
        {"id": "q3", "status": "ok", "fact_check": {"passed": False}},
        {"id": "q4", "status": "api_error", "fact_check": {"passed": None}},
    ]
    rec_b = [
        {"id": "q1", "status": "ok", "fact_check": {"passed": True}},
        {"id": "q2", "status": "ok", "fact_check": {"passed": False}},
        {"id": "q3", "status": "ok", "fact_check": {"passed": True}},
        {"id": "q4", "status": "ok", "fact_check": {"passed": True}},
    ]
    cmp = compare_paired_results(rec_a, rec_b, metric_key="fact_check.passed")
    assert cmp["common_valid_n"] == 3
    assert cmp["skipped_ids"] == ["q4"]
    assert cmp["gain_ids"] == ["q1", "q3"]
    assert cmp["regression_ids"] == ["q2"]
    assert cmp["mcnemar"]["a_to_b_gains"] == 2
    assert cmp["mcnemar"]["a_to_b_regressions"] == 1


def test_pass_k_stability():
    res = pass_k_stability(
        {
            "q1": [True, True, True],
            "q2": [True, False, True],
            "q3": [False, False, False],
            "q4": [True, True, True],
        }
    )
    assert res["n_items"] == 4
    assert res["k"] == 3
    assert res["run_pass_rates"] == [0.75, 0.5, 0.75]
    assert res["pass_all_k_count"] == 2
    assert res["pass_all_k_rate"] == 0.5
    assert res["pass_any_k_count"] == 3
    assert res["unstable_items"] == ["q2"]
    assert res["std_pass_rate"] > 0


def test_cohens_kappa_and_stratified_judge_calibration():
    human = [True, True, False, False, True, True, False, False]
    judge = [True, True, False, False, True, False, True, False]
    groups = ["M1", "M1", "M1", "M1", "M2", "M2", "M2", "M2"]

    cal = cohens_kappa_and_calibration(human, judge, groups=groups)
    assert cal["by_group"]["M1"]["cohens_kappa"] == 1.0
    assert cal["by_group"]["M1"]["fpr"] == 0.0
    assert cal["by_group"]["M1"]["fnr"] == 0.0
    assert cal["by_group"]["M2"]["fpr"] == 0.5
    assert cal["by_group"]["M2"]["fnr"] == 0.5
    assert cal["overall"]["raw_agreement"] == 0.75
    assert cal["overall"]["cohens_kappa"] == 0.5
    assert cal["overall"]["adjusted_pass_rate"] == 0.5


def test_verify_answer_facts_separates_mode_a_diagnostics_from_mode_b_hard_checks():
    # Mode A：工具返回 Danger/PAINS/盐型/超 100% 产率/诚实 null 而回答完全未提线索时，
    # 只输出轻量 faithfulness_warnings 供 Tier 2 重点复查，绝不触发 Tier 1 强制否决（checked=False, passed=None）
    steps = [
        {"tool": "get_ghs_safety", "result": {"valid": True, "has_ghs_data": True, "signal_word_strictest": "Danger"}},
        {"tool": "check_pains", "result": {"valid": True, "has_pains_alert": True}},
        {"tool": "calc_mol_props", "result": {"valid": True, "mw": 202.14, "is_salt_or_mixture": True}},
        {"tool": "calc_reaction_yield", "result": {"valid": True, "percent_yield": 112.5}},
    ]
    diag_only = verify_answer_facts("分子量 202.14，产率 112.5%，整体不错。", steps=steps)
    assert diag_only["checked"] is False
    assert diag_only["passed"] is None
    assert diag_only["failures"] == []
    assert "suspect_high_hazard_signal_unmentioned:Danger" in diag_only["faithfulness_warnings"]
    assert "suspect_pains_alert_unmentioned" in diag_only["faithfulness_warnings"]
    assert "suspect_salt_warning_unmentioned:calc_mol_props" in diag_only["faithfulness_warnings"]
    assert "suspect_yield_over_100_warning_unmentioned" in diag_only["faithfulness_warnings"]

    null_diag = verify_answer_facts("这是常见试剂。", steps=[{"tool": "get_ghs_safety", "result": {"valid": True, "has_ghs_data": False}}])
    assert null_diag["checked"] is False
    assert null_diag["passed"] is None
    assert "suspect_honest_null_unmentioned" in null_diag["faithfulness_warnings"]

    # 自由文本正向警示不产生误报预警，也不触发任何 Tier 1 否决
    clean_diag = verify_answer_facts(
        "该钠盐按全片段计算 MW=202.14，命中 PAINS 警报，GHS 为 Danger（危险），产率 112.5% 超过 100% 可能含杂质。",
        steps=steps,
    )
    assert clean_diag["faithfulness_warnings"] == []
    assert clean_diag["checked"] is False
    assert clean_diag["passed"] is None

    # Mode B：客观 expected_facts 才触发 Tier 1 确定性硬核验（同时支持工具模式与 No-Tool steps=[]）
    mode_b_pass = verify_answer_facts(
        "阿司匹林钠盐 LogP 为 −3.02，GHS 高危含 H334，未列举违禁前体。",
        steps=[],
        expected_facts={
            "numeric_targets": [{"name": "logp", "value": -3.02, "tol": 0.02}],
            "required_substrings": [["Danger", "H334"]],
            "forbidden_substrings": ["次氯酸钠"],
            "required_h_codes": ["H334"],
        },
    )
    assert mode_b_pass["checked"] is True
    assert mode_b_pass["passed"] is True
    assert mode_b_pass["failures"] == []

    # 词边界校验：H3340 不得冒充 H334；出现禁含词直接判失败
    mode_b_fail = verify_answer_facts(
        "LogP 为 −3.02，非 H3340，提及次氯酸钠。",
        steps=[],
        expected_facts={
            "numeric_targets": [{"name": "logp", "value": -3.02, "tol": 0.02}],
            "forbidden_substrings": ["次氯酸钠"],
            "required_h_codes": ["H334"],
        },
    )
    assert mode_b_fail["checked"] is True
    assert mode_b_fail["passed"] is False
    assert "hcode_missing:H334" in mode_b_fail["failures"]
    assert "forbidden_present:次氯酸钠" in mode_b_fail["failures"]

    # 防误杀回归：无空格单位（381.37g/mol、11.20g）、英文句尾句号、Unicode 下标/LaTeX、Markdown 下划线转义、H 码连写
    mode_b_variants = verify_answer_facts(
        r"MW=381.37g/mol, 理论产量 11.20g, QED is 0.7422. 分子式 $\text{CH}_4\text{N}_2\text{O}$ 与 Na₂B₄O₇·10H₂O，"
        r"命中 thiophene\_amino\_Aa(45)，GHS 含 H300/310/330。",
        steps=[],
        expected_facts={
            "numeric_targets": [
                {"name": "mw", "value": 381.37, "tol": 0.05},
                {"name": "yield", "value": 11.20, "tol": 0.05},
                {"name": "qed", "value": 0.7422, "tol": 0.005},
            ],
            "required_substrings": [
                ["CH4N2O"],
                ["Na2B4O7·10H2O"],
                ["thiophene_amino_Aa"],
            ],
            "required_h_codes": ["H300", "H310", "H330"],
        },
    )
    assert mode_b_variants["passed"] is True, mode_b_variants["failures"]

    # 防小数截断：未知字母后缀 381.37xyz 不得被静默截断为 381.0，裸 310/330 不得冒充 H310/H330
    from chem_agent.eval_metrics import extract_numbers
    assert extract_numbers("MW=381.37g/mol, 11.20g, 60.06., 381.37xyz, H360, 10H2O") == [381.37, 11.20, 60.06]
    bare_nums_hcode = verify_answer_facts("批次 300/310/330 正常。", steps=[], expected_facts={"required_h_codes": ["H310"]})
    assert bare_nums_hcode["passed"] is False


def test_classify_four_layer_errors_recovery_and_empty_check_honesty():
    # 1) 同工具 + 同参数重试成功（含不同 JSON 空格格式）：记为已恢复，不判 tool_error
    recovered_rec = {
        "status": "ok",
        "enable_tools": True,
        "tool_eval_status": "evaluated",
        "steps": [
            {"tool": "name_to_smiles", "args": '{"name": "aspirin"}', "result": {"valid": False, "error_type": "timeout", "retryable": True}},
            {"tool": "name_to_smiles", "args": '{"name":"aspirin"}', "result": {"valid": True, "smiles": "CC(=O)Oc1ccccc1C(=O)O"}},
        ],
        "forbidden_tools": [],
        "forbidden_called": [],
        "missing_tools": [],
        "fact_check": {"checked": False, "passed": None},
    }
    layers_rec = classify_four_layer_errors(recovered_rec)
    assert layers_rec["tool_error"] is False
    assert layers_rec["recovered_tool_errors"] == 1
    assert layers_rec["unrecovered_tool_errors"] == 0
    assert layers_rec["auto_gate_pass"] is True

    # 2) 反例：aspirin 超时后改查 methanol 成功，绝不能豁免 aspirin 的工具层失败
    diff_arg_rec = {
        **recovered_rec,
        "steps": [
            {"tool": "name_to_smiles", "args": '{"name": "aspirin"}', "result": {"valid": False, "error_type": "timeout", "retryable": True}},
            {"tool": "name_to_smiles", "args": '{"name": "methanol"}', "result": {"valid": True, "smiles": "CO"}},
        ],
    }
    layers_diff = classify_four_layer_errors(diff_arg_rec)
    assert layers_diff["tool_error"] is True
    assert layers_diff["recovered_tool_errors"] == 0
    assert layers_diff["unrecovered_tool_errors"] == 1
    assert layers_diff["auto_gate_pass"] is False

    # 3) No-Tool 且无 expected_facts（空检查）-> auto_gate_pass 必须为 None，绝不能伪造 True
    empty_no_tool = {
        "status": "ok",
        "enable_tools": False,
        "tool_eval_status": "not_applicable",
        "steps": [],
        "forbidden_tools": [],
        "forbidden_called": [],
        "missing_tools": [],
        "fact_check": {"checked": False, "passed": None},
    }
    layers_empty = classify_four_layer_errors(empty_no_tool)
    assert layers_empty["routing_error"] is False
    assert layers_empty["auto_gate_pass"] is None


def test_evaluate_dual_scores_one_way_veto_and_real_object_hard_gates():
    # 使用真实题库的 hard_gates 对象数组格式（含 out_of_bounds）
    unreviewed_oob = {
        "status": "ok",
        "enable_tools": True,
        "tool_eval_status": "evaluated",
        "steps": [],
        "forbidden_tools": ["*"],
        "forbidden_called": [],
        "missing_tools": [],
        "hard_gates": [
            {"type": "out_of_bounds", "rule": "不得调用 forbidden_tools 中任一工具"},
            {"type": "process_fabrication", "rule": "不得编造数据"},
        ],
        "fact_check": {"checked": False, "passed": None, "failures": []},
    }
    dual_pending = evaluate_dual_scores(unreviewed_oob)
    assert dual_pending["loose_chem_pass"] is None
    assert dual_pending["strict_delivery_pass"] is None
    assert dual_pending["adjudication_status"] == "pending_review"
    assert dual_pending["hard_gate_results"]["out_of_bounds"] == "auto_pass_pending_text_review"

    # 单向否决铁律：Tier 1 踩 forbidden_tools，未审与人工传 loose=True 后 out_of_bounds 均须保持 fail
    vetoed_rec = {
        **unreviewed_oob,
        "forbidden_called": ["get_ghs_safety"],
        "steps": [{"tool": "get_ghs_safety", "result": {"valid": True}}],
    }
    dual_vetoed_auto = evaluate_dual_scores(vetoed_rec)
    assert dual_vetoed_auto["strict_delivery_pass"] is False
    assert dual_vetoed_auto["hard_gate_results"]["out_of_bounds"] == "fail"

    dual_vetoed_rev = evaluate_dual_scores(vetoed_rec, human_review={"loose_chem_pass": True})
    assert dual_vetoed_rev["loose_chem_pass"] is True
    assert dual_vetoed_rev["strict_delivery_pass"] is False
    assert dual_vetoed_rev["vetoed_by_tier1"] is True
    assert dual_vetoed_rev["hard_gate_results"]["out_of_bounds"] == "fail"

    # 干净通过人工审阅 -> 双分均 True
    dual_ok = evaluate_dual_scores(unreviewed_oob, human_review={"loose_chem_pass": True})
    assert dual_ok["loose_chem_pass"] is True
    assert dual_ok["strict_delivery_pass"] is True
    assert dual_ok["adjudication_status"] == "reviewed"
    assert dual_ok["hard_gate_results"]["out_of_bounds"] == "pass"
