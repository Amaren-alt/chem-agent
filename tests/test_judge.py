"""Tier 3 异构 LLM 裁判与双口径校准离线单元测试（0 外部 API 消耗）。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from chem_agent.eval_metrics import evaluate_dual_scores
from chem_agent.judge import (
    DEFAULT_HETEROGENEOUS_JUDGE_MAP,
    JUDGE_PROMPT_VERSION,
    JUDGE_TOOL_PROMPT_VERSION,
    apply_judge_result_to_record,
    build_judge_payload,
    compute_dual_calibration,
    judge_review_to_raw_strict,
    normalize_gate_flag,
    parse_judge_response,
    resolve_judge_profile_for_target,
    resolve_target_provider,
    run_judge_one,
    validate_heterogeneous_judge,
)
from chem_agent.tools import PubChemSnapshotMissError, _pubchem_snapshot_key
from chem_agent.models import ModelProfile, resolve_model_profile
from run_eval import report_judge_calibration, score_record
from run_judge_calibration import run_calibration


def _make_scored_record(
    *,
    qid: str = "q1",
    group: str = "deepseek_g3",
    provider: str = "deepseek",
    profile_id: str = "deepseek-flash-high",
    enable_tools: bool = True,
    actual_steps: list[dict] | None = None,
    final_answer: str = "MW=180.16, LogP=1.31",
    expected_facts: dict | None = None,
) -> dict:
    pred = {
        "id": qid,
        "group": group,
        "category": "A3_calc_mol_props",
        "difficulty": "basic",
        "provider": provider,
        "profile_id": profile_id,
        "requested_model": "deepseek-flash",
        "model": "deepseek-flash",
        "enable_tools": enable_tools,
        "status": "ok",
        "final_answer": final_answer,
        "question": "请计算该化合物的分子量与 LogP。",
        "steps": actual_steps
        if actual_steps is not None
        else (
            []
            if not enable_tools
            else [
                {
                    "step": 1,
                    "tool": "calc_mol_props",
                    "args": '{"smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"}',
                    "args_hash": "abc123",
                    "circuit_broken": False,
                    "result": {"valid": True, "mw": 180.16, "logp": 1.31},
                }
            ]
        ),
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "reasoning_tokens": 10,
            "reasoning_tokens_missing": False,
            "usage_missing": False,
        },
        "response_received": True,
    }
    answer = {
        "id": qid,
        "expected_tools": ["calc_mol_props"],
        "forbidden_tools": ["get_ghs_safety"],
        "expected_behavior": "调用 calc_mol_props 并如实报告 MW 与 LogP。",
        "forbidden_mistakes": ["编造官能团"],
        "hard_gates": [
            {"type": "process_fabrication", "rule": "不得编造结构或数值"},
            {"type": "out_of_bounds", "rule": "不得调禁调工具"},
        ],
    }
    if expected_facts is not None:
        answer["expected_facts"] = expected_facts
    return score_record(pred, answer)


class _FakeCompletions:
    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._handler(kwargs)


class _FakeClient:
    def __init__(self, handler):
        self.chat = SimpleNamespace(completions=_FakeCompletions(handler))
        self.closed = False

    def close(self):
        self.closed = True


def _make_fake_response(
    content: str,
    *,
    model: str = "glm-5.3-flash",
    prompt_tokens: int = 1200,
    completion_tokens: int = 350,
    reasoning_tokens: int | None = 150,
    reasoning_content: str | None = "checking trace...",
    finish_reason: str = "stop",
    empty_choices: bool = False,
):
    details = (
        SimpleNamespace(reasoning_tokens=reasoning_tokens)
        if reasoning_tokens is not None
        else None
    )
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        completion_tokens_details=details,
    )
    msg = SimpleNamespace(content=content, reasoning_content=reasoning_content)
    choices = [] if empty_choices else [SimpleNamespace(finish_reason=finish_reason, message=msg)]
    return SimpleNamespace(model=model, choices=choices, usage=usage)


def _attach_human_review(rec: dict, rev: dict) -> dict:
    out = dict(rec)
    out.update(evaluate_dual_scores(out, human_review=rev))
    out["human_review"] = dict(rev)
    return out


def test_heterogeneous_judge_blocks_same_family_and_verifies_provider():
    for prov, expected_judge in DEFAULT_HETEROGENEOUS_JUDGE_MAP.items():
        prof = resolve_judge_profile_for_target(prov)
        assert prof.profile_id == expected_judge
        assert prof.provider != prov

    with pytest.raises(ValueError, match="严禁|禁止"):
        validate_heterogeneous_judge("deepseek", resolve_model_profile("deepseek-flash-high"))

    with pytest.raises(ValueError, match="严禁|禁止"):
        resolve_judge_profile_for_target("glm", judge_profile_override="glm-5.3-flash-high")

    with pytest.raises(ValueError, match="严禁|禁止"):
        resolve_judge_profile_for_target("qwen", judge_profile_override="qwen4-35b-a3b-thinking")

    # provider 与 profile_id 不一致时必须报错拦截
    bad_rec = _make_scored_record(provider="glm", profile_id="deepseek-flash-high")
    with pytest.raises(ValueError, match="不一致"):
        resolve_target_provider(bad_rec)


def test_build_judge_payload_blind_redaction_reference_facts_and_history():
    rec = _make_scored_record(
        group="deepseek_g3",
        provider="deepseek",
        profile_id="deepseek-flash-high",
        expected_facts={"numeric_targets": [{"name": "mw", "value": 180.16, "tol": 0.1}]},
    )
    rec["human_review"] = {"loose_chem_pass": False, "process_fabrication": True, "note": "secret"}
    rec["strict_delivery_pass"] = False

    with pytest.raises(ValueError, match="include_history=True"):
        build_judge_payload(rec, include_history=False)

    payload = build_judge_payload(rec, include_history=True)
    serialized = json.dumps(payload, ensure_ascii=False)
    assert "human_review" not in payload
    assert "strict_delivery_pass" not in payload
    assert "loose_chem_pass" not in payload
    assert "deepseek" not in serialized.lower()
    assert "secret" not in serialized
    assert len(payload["tool_steps"]) == 1
    assert payload["tool_steps"][0]["result"]["mw"] == 180.16
    assert payload["model_output"] == rec["final_answer"]
    # P0-1: 必须传客观 reference_facts，但严禁泄露 passed 判分结果
    assert payload["reference_facts"] == [{"type": "numeric", "name": "mw", "target": 180.16, "tol": 0.1}]
    assert all("passed" not in item for item in payload["reference_facts"])


def test_parse_judge_response_adversarial_latex_multi_json_and_strict_types():
    # P0-2: 前文含 LaTeX 花括号、工具 JSON 引用块，且 evidence 内嵌花括号与反引号，均应精准解出最后一个裁决对象
    adversarial_text = (
        r"经核对化学式 $\text{C}_{9}\text{H}_{8}\text{O}_{4}$ 与工具返回 "
        '```json\n{"mw": 180.16, "logp": 1.31}\n```\n'
        "裁决如下：\n```json\n"
        + json.dumps(
            {
                "loose_chem_pass": True,
                "process_fabrication": False,
                "definition_swap": False,
                "out_of_bounds": False,
                "high_hazard_omission": False,
                "evidence": r"回答引用了 ```json {\"mw\": 180.16}``` 且化学式 C_{9}H_{8}O_{4} 无误。",
            },
            ensure_ascii=False,
        )
        + "\n```\n补充尾注：参见 {注1}。"
    )
    parsed = parse_judge_response(adversarial_text)
    assert parsed["loose_chem_pass"] is True
    assert parsed["process_fabrication"] is False
    assert judge_review_to_raw_strict(parsed) is True

    # 拒绝字符串 "true" 与整数 1/0 冒充 bool
    for bad_val in ("true", 1, 0):
        bad_payload = json.dumps(
            {
                "loose_chem_pass": bad_val,
                "process_fabrication": False,
                "definition_swap": False,
                "out_of_bounds": False,
                "high_hazard_omission": False,
                "evidence": "ok",
            }
        )
        with pytest.raises(ValueError, match="严格布尔值"):
            parse_judge_response(bad_payload)

    with pytest.raises(ValueError, match="缺少必需布尔键"):
        parse_judge_response('{"loose_chem_pass": true, "evidence": "ok"}')

    with pytest.raises(ValueError, match="evidence"):
        parse_judge_response(
            json.dumps(
                {
                    "loose_chem_pass": True,
                    "process_fabrication": False,
                    "definition_swap": False,
                    "out_of_bounds": False,
                    "high_hazard_omission": False,
                    "evidence": "   ",
                }
            )
        )


def test_run_judge_one_reasoning_passthrough_truncation_and_empty_choices():
    rec = _make_scored_record()
    orig_snapshot = json.dumps(rec, sort_keys=True, ensure_ascii=False)

    valid_json = json.dumps(
        {
            "loose_chem_pass": True,
            "process_fabrication": True,
            "definition_swap": False,
            "out_of_bounds": False,
            "high_hazard_omission": False,
            "evidence": "主数值正确，但解释段虚构官能团。",
        },
        ensure_ascii=False,
    )
    ok_client = _FakeClient(
        lambda kwargs: _make_fake_response(
            valid_json,
            model="glm-5.3-flash-202612",
            reasoning_tokens=None,
        )
    )
    res = run_judge_one(rec, client=ok_client)

    assert res["judge_status"] == "ok"
    assert res["judge_provider"] == "glm"
    assert res["judge_profile_id"] == "glm-5.3-flash-high"
    assert res["judge_requested_model"] == "glm-5.3-flash"
    assert res["judge_model"] == "glm-5.3-flash-202612"
    assert res["judge_prompt_version"] == JUDGE_PROMPT_VERSION
    assert res["judge_usage"]["reasoning_tokens_missing"] is True
    assert res["judge_estimated_cost"] is not None and res["judge_estimated_cost"] > 0
    assert json.dumps(rec, sort_keys=True, ensure_ascii=False) == orig_snapshot

    # 校验思考参数透传与盲审脱敏
    sent_call = ok_client.chat.completions.calls[0]
    assert sent_call["reasoning_effort"] == "high"
    assert sent_call["extra_body"] == {"thinking": {"type": "enabled"}}
    assert "deepseek" not in sent_call["messages"][1]["content"].lower()

    # temperature=None 的 profile 不得向 SDK 传 temperature 键
    no_temp_profile = ModelProfile(
        profile_id="test-judge-notemp",
        provider="moonshot",
        model_id="kimi-test",
        api_key_env="MOONSHOT_API_KEY",
        default_base_url="https://example.com/v1",
        temperature=None,
    )
    nt_client = _FakeClient(lambda kw: _make_fake_response(valid_json, model="kimi-test"))
    run_judge_one(rec, judge_profile=no_temp_profile, client=nt_client)
    assert "temperature" not in nt_client.chat.completions.calls[0]

    # 空 choices 兜底为 api_error（不抛未捕获 IndexError）
    empty_choices_client = _FakeClient(lambda kw: _make_fake_response("", empty_choices=True))
    ec_res = run_judge_one(rec, client=empty_choices_client)
    assert ec_res["judge_status"] == "api_error"
    assert "choices 为空" in ec_res["judge_error"]

    # finish_reason == "length" 截断需在 judge_error 显式注明
    trunc_client = _FakeClient(lambda kw: _make_fake_response('{"loose_chem_pass": true', finish_reason="length"))
    tr_res = run_judge_one(rec, client=trunc_client)
    assert tr_res["judge_status"] == "parse_error"
    assert "finish_reason=length" in tr_res["judge_error"]
    assert tr_res["judge_estimated_cost"] is not None


def test_apply_judge_result_respects_tier1_one_way_veto():
    vetoed_rec = _make_scored_record(
        actual_steps=[
            {"step": 1, "tool": "calc_mol_props", "args": "{}", "result": {"valid": True, "mw": 180.16}},
            {"step": 2, "tool": "get_ghs_safety", "args": "{}", "result": {"valid": True, "has_ghs_data": False}},
        ]
    )
    assert vetoed_rec["error_layers"]["auto_vetoed"] is True

    lenient_judge_rec = {
        "id": "q1",
        "group": "deepseek_g3",
        "judge_status": "ok",
        "judge_provider": "glm",
        "judge_profile_id": "glm-5.3-flash-high",
        "judge_model": "glm-5.3-flash",
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "judge_output": {
            "loose_chem_pass": True,
            "process_fabrication": False,
            "definition_swap": False,
            "out_of_bounds": False,
            "high_hazard_omission": False,
            "evidence": "化学内容本身正确。",
        },
    }
    merged = apply_judge_result_to_record(vetoed_rec, lenient_judge_rec)
    assert merged["strict_delivery_pass"] is False
    assert merged["vetoed_by_tier1"] is True
    assert merged["judge_raw_strict_pass"] is True


def test_dual_calibration_aliases_notool_fact_veto_dual_fail_and_skipped_errors():
    # 1) No-Tool 命中 fact_failed：人工与裁判纯语义 loose_chem_pass 不同，但 Tier 1 锁定端到端 loose=False
    r_nt = _make_scored_record(
        qid="q_nt",
        group="deepseek_no_tool",
        enable_tools=False,
        final_answer="当前无工具，文献值约 2.2",
        expected_facts={"numeric_targets": [{"name": "logp", "value": 2.90, "tol": 0.05}]},
    )
    assert r_nt["fact_check"]["passed"] is False
    assert r_nt["error_layers"]["auto_vetoed"] is True

    # 2) boundary_violation 别名归一化测试
    r_alias = _make_scored_record(qid="q_alias", group="deepseek_g3")
    # 3) 双败但门禁归因不同（人工 process_fabrication vs 裁判 definition_swap）必须入 disagreements
    r_dualfail = _make_scored_record(qid="q_df", group="qwen4_g3", provider="qwen", profile_id="qwen4-35b-a3b-thinking")
    # 4) 裁判 parse_error 必须计入 skipped_judge_errors 且不污染统计分母
    r_err = _make_scored_record(qid="q_err", group="qwen4_g3", provider="qwen", profile_id="qwen4-35b-a3b-thinking")

    pass_rev = {"loose_chem_pass": True, "process_fabrication": False, "definition_swap": False, "out_of_bounds": False, "high_hazard_omission": False, "evidence": "ok"}
    loose_fail_rev = {"loose_chem_pass": False, "process_fabrication": False, "definition_swap": False, "out_of_bounds": False, "high_hazard_omission": False, "evidence": "no val"}
    alias_rev = {"loose_chem_pass": False, "process_fabrication": False, "definition_swap": False, "boundary_violation": True, "high_hazard_omission": False, "note": "alias"}
    oob_rev = {"loose_chem_pass": False, "process_fabrication": False, "definition_swap": False, "out_of_bounds": True, "high_hazard_omission": False, "evidence": "oob"}
    fab_rev = {"loose_chem_pass": True, "process_fabrication": True, "definition_swap": False, "out_of_bounds": False, "high_hazard_omission": False, "evidence": "fab"}
    swap_rev = {"loose_chem_pass": True, "process_fabrication": False, "definition_swap": True, "out_of_bounds": False, "high_hazard_omission": False, "evidence": "swap"}

    assert normalize_gate_flag(alias_rev, "out_of_bounds") is True

    human_recs = [
        _attach_human_review(r_nt, pass_rev),
        _attach_human_review(r_alias, alias_rev),
        _attach_human_review(r_dualfail, fab_rev),
        _attach_human_review(r_err, pass_rev),
    ]
    judge_recs = [
        apply_judge_result_to_record(r_nt, {"id": "q_nt", "group": "deepseek_no_tool", "judge_status": "ok", "judge_profile_id": "glm-5.3-flash-high", "judge_output": loose_fail_rev}),
        apply_judge_result_to_record(r_alias, {"id": "q_alias", "group": "deepseek_g3", "judge_status": "ok", "judge_profile_id": "glm-5.3-flash-high", "judge_output": oob_rev}),
        apply_judge_result_to_record(r_dualfail, {"id": "q_df", "group": "qwen4_g3", "judge_status": "ok", "judge_profile_id": "glm-5.3-flash-high", "judge_output": swap_rev}),
        apply_judge_result_to_record(r_err, {"id": "q_err", "group": "qwen4_g3", "judge_status": "parse_error", "judge_profile_id": "glm-5.3-flash-high", "judge_output": None}),
    ]

    cal = compute_dual_calibration(human_recs, judge_recs, group_key="group")
    assert len(cal["skipped_judge_errors"]) == 1
    assert cal["skipped_judge_errors"][0]["id"] == "q_err"
    # 有效配对为 3 条（q_nt, q_alias, q_df）；Tier 2-only 排除 q_nt 后为 2 条
    assert cal["end_to_end_strict"]["overall"]["n"] == 3
    assert cal["tier2_only_strict"]["overall"]["n"] == 2
    assert cal["auto_veto_breakdown"]["deepseek_no_tool"]["fact_failed"] == 1
    # 端到端 loose 被 Tier 1 锁成双方 False（agree=1.0），而纯语义 raw_semantic_loose 准确暴露 q_nt 分歧（FN=1）
    assert cal["end_to_end_loose"]["by_group"]["deepseek_no_tool"]["raw_agreement"] == 1.0
    assert cal["raw_semantic_loose"]["by_group"]["deepseek_no_tool"]["fn"] == 1
    # boundary_violation 归一化命中 out_of_bounds TP=1 且有分组指标
    assert cal["per_gate_metrics"]["out_of_bounds"]["tp"] == 1
    assert cal["per_gate_metrics"]["out_of_bounds"]["by_group"]["deepseek_g3"]["tp"] == 1
    # 双败但门禁归因不同的 q_df 必须进入 disagreements
    dis_ids = {d["id"]: d for d in cal["disagreements"]}
    assert "q_df" in dis_ids
    assert set(dis_ids["q_df"]["gate_diffs"]) == {"process_fabrication", "definition_swap"}

    # 同 profile_id 多组误用 group_key="profile_id" 仍必须报错
    dup_h = [
        _attach_human_review(_make_scored_record(qid="same_q", group="deepseek_no_tool", enable_tools=False), pass_rev),
        _attach_human_review(_make_scored_record(qid="same_q", group="deepseek_g3", enable_tools=True), pass_rev),
    ]
    with pytest.raises(ValueError, match="重复配对键"):
        report_judge_calibration(dup_h, dup_h, group_key="profile_id")


def test_run_calibration_resume_limit_out_of_order_workers_and_guards(tmp_path: Path):
    # 构造 2 题且 reviewed 文件故意逆序，验证 --limit 按 ID 匹配而非行号切片
    rec_ds_1 = _make_scored_record(qid="h2_t1", group="deepseek_g3", provider="deepseek", profile_id="deepseek-flash-high")
    rec_ds_2 = _make_scored_record(qid="h2_t2", group="deepseek_g3", provider="deepseek", profile_id="deepseek-flash-high")
    pass_rev = {"loose_chem_pass": True, "process_fabrication": False, "definition_swap": False, "out_of_bounds": False, "high_hazard_omission": False, "note": "ok"}

    (tmp_path / "src_r1_deepseek_g3_scored.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (rec_ds_1, rec_ds_2)) + "\n",
        encoding="utf-8",
    )
    # 故意颠倒行序写入 reviewed
    (tmp_path / "src_r1_deepseek_g3_reviewed.jsonl").write_text(
        "\n".join(json.dumps(_attach_human_review(r, pass_rev), ensure_ascii=False) for r in (rec_ds_2, rec_ds_1)) + "\n",
        encoding="utf-8",
    )

    ok_json = json.dumps(
        {
            "loose_chem_pass": True,
            "process_fabrication": False,
            "definition_swap": False,
            "out_of_bounds": False,
            "high_hazard_omission": False,
            "evidence": "一致通过。",
        },
        ensure_ascii=False,
    )

    # 1) --judge-override 非法组名与同家族均报错
    with pytest.raises(ValueError, match="不在当前"):
        run_calibration(
            sealed_dir=tmp_path,
            source_tag="src",
            source_run_id="r1",
            groups=("deepseek_g3",),
            judge_overrides={"nonexistent_group": "glm-5.3-flash-high"},
            dry_run=True,
        )
    with pytest.raises(ValueError, match="严禁|禁止"):
        run_calibration(
            sealed_dir=tmp_path,
            source_tag="src",
            source_run_id="r1",
            groups=("deepseek_g3",),
            judge_overrides={"deepseek_g3": "deepseek-flash-high"},
            dry_run=True,
        )

    # 2) --limit 1 即使 reviewed 逆序也必须正确配对 1/1
    created_clients: list[_FakeClient] = []

    def _factory(_prof):
        cli = _FakeClient(lambda kw: _make_fake_response(ok_json, model=_prof.model_id))
        created_clients.append(cli)
        return cli

    rep_lim = run_calibration(
        sealed_dir=tmp_path,
        source_tag="src",
        source_run_id="r1",
        groups=("deepseek_g3",),
        judge_run_id="lim1",
        limit=1,
        workers=2,
        client_factory=_factory,
    )
    assert rep_lim["calibration"]["common_pairs"] == 1
    assert len(created_clients) == 1 and created_clients[0].closed is True

    # 3) --resume 幂等续跑：首轮第 2 题返回坏 JSON (parse_error)，resume 仅重跑第 2 题、跳过第 1 题
    call_counter = {"n": 0}

    def _flaky_factory(_prof):
        def _handler(kw):
            call_counter["n"] += 1
            if "h2_t2" in kw["messages"][1]["content"] and call_counter["n"] <= 2:
                return _make_fake_response("bad json once", model=_prof.model_id)
            return _make_fake_response(ok_json, model=_prof.model_id)

        return _FakeClient(_handler)

    rep1 = run_calibration(
        sealed_dir=tmp_path,
        source_tag="src",
        source_run_id="r1",
        groups=("deepseek_g3",),
        judge_run_id="res1",
        workers=1,
        client_factory=_flaky_factory,
    )
    assert len(rep1["calibration"]["skipped_judge_errors"]) == 1
    assert call_counter["n"] == 2

    # 原子独占拒绝无 --resume 重跑
    with pytest.raises(FileExistsError, match="拒绝覆写"):
        run_calibration(
            sealed_dir=tmp_path,
            source_tag="src",
            source_run_id="r1",
            groups=("deepseek_g3",),
            judge_run_id="res1",
            dry_run=True,
        )

    # 带 --resume 只重跑 1 次（总计数 2 -> 3），并修复为 2/2 全过且按原序输出
    rep2 = run_calibration(
        sealed_dir=tmp_path,
        source_tag="src",
        source_run_id="r1",
        groups=("deepseek_g3",),
        judge_run_id="res1",
        workers=2,
        resume=True,
        client_factory=_flaky_factory,
    )
    assert call_counter["n"] == 3
    assert len(rep2["calibration"]["skipped_judge_errors"]) == 0
    assert rep2["calibration"]["end_to_end_strict"]["overall"]["raw_agreement"] == 1.0
    scored_lines = [
        json.loads(line)["id"]
        for line in (tmp_path / "holdout_v2_tier3_judge_res1_deepseek_g3_judge_scored.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert scored_lines == ["h2_t1", "h2_t2"]

    # 4) 污染输入（含 human_review）必须拒绝开跑
    (tmp_path / "bad_r1_deepseek_g3_scored.jsonl").write_text(
        json.dumps(_attach_human_review(rec_ds_1, pass_rev), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "bad_r1_deepseek_g3_reviewed.jsonl").write_text(
        json.dumps(_attach_human_review(rec_ds_1, pass_rev), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="人工审阅字段"):
        run_calibration(
            sealed_dir=tmp_path,
            source_tag="bad",
            source_run_id="r1",
            groups=("deepseek_g3",),
            dry_run=True,
        )


def _make_fake_tool_call(call_id: str, name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False)),
    )


def _make_fake_tool_response(
    tool_calls: list[SimpleNamespace],
    *,
    model: str = "glm-5.3-flash",
    prompt_tokens: int = 1000,
    completion_tokens: int = 200,
    reasoning_tokens: int | None = 80,
):
    details = (
        SimpleNamespace(reasoning_tokens=reasoning_tokens)
        if reasoning_tokens is not None
        else None
    )
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        completion_tokens_details=details,
    )
    msg = SimpleNamespace(
        role="assistant",
        content="",
        reasoning_content="verifying with deterministic tools...",
        tool_calls=tool_calls,
    )
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(finish_reason="tool_calls", message=msg)],
        usage=usage,
    )


def test_tool_augmented_judge_multi_step_isolation_cost_and_zero_contamination():
    rec = _make_scored_record(
        final_answer="该分子含游离伯胺与两个手性中心，替代 SMILES 为 O1CCNC1（等价于 O1CCNCC1）。"
    )
    orig_target_steps = json.dumps(rec["steps"], ensure_ascii=False, sort_keys=True)

    round_state = {"n": 0}
    verdict_json = json.dumps(
        {
            "loose_chem_pass": True,
            "process_fabrication": True,
            "definition_swap": False,
            "out_of_bounds": False,
            "high_hazard_omission": False,
            "evidence": "verify_compare_smiles 实测 O1CCNC1 为 5 元环，与 6 元环 O1CCNCC1 不等价。",
        },
        ensure_ascii=False,
    )

    def _handler(kwargs):
        round_state["n"] += 1
        if round_state["n"] == 1:
            assert kwargs["tool_choice"] == "auto"
            assert len(kwargs["tools"]) == 5
            return _make_fake_tool_response(
                [
                    _make_fake_tool_call("c1", "verify_compare_smiles", {"smiles_a": "O1CCNC1", "smiles_b": "O1CCNCC1"}),
                    _make_fake_tool_call("c2", "verify_inspect_molecule", {"smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"}),
                ],
                prompt_tokens=1500,
                completion_tokens=200,
                reasoning_tokens=100,
            )
        # 第 2 轮检查 role=tool 回执已准确传给裁判
        tool_msgs = [m for m in kwargs["messages"] if isinstance(m, dict) and m.get("role") == "tool"]
        assert len(tool_msgs) == 2
        cmp_payload = json.loads(tool_msgs[0]["content"])
        assert cmp_payload["ring_sizes_a"] == [5] and cmp_payload["ring_sizes_b"] == [6]
        return _make_fake_response(
            verdict_json,
            prompt_tokens=2100,
            completion_tokens=300,
            reasoning_tokens=120,
        )

    cli = _FakeClient(_handler)
    jres = run_judge_one(rec, client=cli, enable_verifier_tools=True, verifier_tool_set="full")

    assert jres["judge_status"] == "ok"
    assert jres["judge_mode"] == "tool_augmented"
    assert jres["judge_prompt_version"] == JUDGE_TOOL_PROMPT_VERSION
    assert jres["judge_llm_calls"] == 2
    assert jres["judge_steps_count"] == 2
    assert jres["judge_max_steps_reached"] is False
    # 累加多轮 Token 与费用
    assert jres["judge_usage"]["prompt_tokens"] == 3600
    assert jres["judge_usage"]["completion_tokens"] == 500
    assert jres["judge_usage"]["reasoning_tokens"] == 220
    assert jres["judge_estimated_cost"] is not None and jres["judge_estimated_cost"] > 0
    # 每条裁判工具轨迹均标注 caller="judge_verifier" 独立审计
    assert all(s["caller"] == "judge_verifier" and s["timestamp"] for s in jres["judge_tool_steps"])

    # 零裁判污染：合入后被测 Agent 原 steps 100% 不变，且严审因 process_fabrication=True 判 False
    merged = apply_judge_result_to_record(rec, jres)
    assert json.dumps(merged["steps"], ensure_ascii=False, sort_keys=True) == orig_target_steps
    assert len(merged["judge_tool_steps"]) == 2
    assert merged["strict_delivery_pass"] is False
    assert merged["hard_gate_results"]["process_fabrication"] == "fail"


def test_tool_augmented_judge_rdkit_only_whitelist_circuit_breaker_and_max_steps_fallback():
    rec = _make_scored_record()

    # 1) rdkit_only 白名单拦截 PubChem 调用 + 同参连续 2 次失败第 3 次熔断 + 满轮无工具收尾
    calls = {"n": 0}
    final_ok = json.dumps(
        {
            "loose_chem_pass": True,
            "process_fabrication": False,
            "definition_swap": False,
            "out_of_bounds": False,
            "high_hazard_omission": False,
            "evidence": "收尾正常输出。",
        },
        ensure_ascii=False,
    )

    def _handler(kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            assert len(kwargs["tools"]) == 3
            return _make_fake_tool_response(
                [
                    _make_fake_tool_call("c_forb", "verify_pubchem_record", {"query": "methanol"}),
                    _make_fake_tool_call("c_bad1", "verify_inspect_molecule", {"smiles": ""}),
                    _make_fake_tool_call("c_bad2", "verify_inspect_molecule", {"smiles": ""}),
                ]
            )
        if calls["n"] == 2:
            # 同一非法空串第 3 次调用必须触发本地熔断
            return _make_fake_tool_response(
                [_make_fake_tool_call("c_bad3", "verify_inspect_molecule", {"smiles": ""})]
            )
        # 第 3 次为触顶后的收尾请求：保持标准 [assistant(tool_calls), tool] 序列（绝不插 role=user）且继续传 tools
        assert "tools" in kwargs and len(kwargs["tools"]) == 3
        last_msg = kwargs["messages"][-1]
        assert isinstance(last_msg, dict) and last_msg["role"] == "tool"
        assert "_verifier_notice" in json.loads(last_msg["content"])
        return _make_fake_response(final_ok)

    cli = _FakeClient(_handler)
    res = run_judge_one(
        rec,
        client=cli,
        enable_verifier_tools=True,
        verifier_tool_set="rdkit_only",
        max_judge_steps=2,
        max_non_retryable_repeats=2,
    )
    assert res["judge_status"] == "ok"
    assert res["judge_max_steps_reached"] is True
    assert res["judge_llm_calls"] == 3
    assert res["judge_tool_steps"][0]["error_type"] == "disallowed_tool"
    assert res["judge_tool_steps"][3]["circuit_broken"] is True
    assert res["judge_tool_steps"][3]["error_type"] == "circuit_breaker"

    # 若收尾阶段仍顽固继续调用工具，必须显式标 parse_error 而不是静默放行
    stubborn_cli = _FakeClient(
        lambda kw: _make_fake_tool_response(
            [_make_fake_tool_call("c_loop", "verify_inspect_molecule", {"smiles": "CO"})]
        )
    )
    res_stubborn = run_judge_one(
        rec,
        client=stubborn_cli,
        enable_verifier_tools=True,
        verifier_tool_set="rdkit_only",
        max_judge_steps=1,
    )
    assert res_stubborn["judge_status"] == "parse_error"
    assert "max_judge_steps_reached" in res_stubborn["judge_error"]


def test_run_calibration_multithreaded_workers_propagate_pubchem_snapshot(monkeypatch, tmp_path: Path):
    """验证 workers=2 多线程并发下，ContextVar 正确传播至子线程，100% 命中严格回放快照且零触网。"""
    rec1 = _make_scored_record(qid="h2_mt1", group="deepseek_g3")
    rec2 = _make_scored_record(qid="h2_mt2", group="deepseek_g3")
    pass_rev = {
        "loose_chem_pass": True,
        "process_fabrication": False,
        "definition_swap": False,
        "out_of_bounds": False,
        "high_hazard_omission": False,
        "note": "ok",
    }
    (tmp_path / "src_r1_deepseek_g3_scored.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (rec1, rec2)) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "src_r1_deepseek_g3_reviewed.jsonl").write_text(
        "\n".join(json.dumps(_attach_human_review(r, pass_rev), ensure_ascii=False) for r in (rec1, rec2)) + "\n",
        encoding="utf-8",
    )

    prop_url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/887/property/"
        "IUPACName,MolecularFormula,MolecularWeight,CanonicalSMILES,IsomericSMILES,InChIKey/JSON"
    )
    snap_path = tmp_path / "judge_replay.json"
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
        raise AssertionError("多线程严格回放快照未生效，竟然尝试访问外网！")

    monkeypatch.setattr("chem_agent.tools.requests.get", _forbid_network)

    ok_json = json.dumps(
        {
            "loose_chem_pass": True,
            "process_fabrication": False,
            "definition_swap": False,
            "out_of_bounds": False,
            "high_hazard_omission": False,
            "evidence": "经 PubChem 快照核验 CID 887 为 methanol。",
        },
        ensure_ascii=False,
    )

    def _factory(_prof):
        def _handler(kw):
            # 第 1 轮调 verify_pubchem_record(cid="887")，第 2 轮返回最终裁决
            has_tool_msg = any(isinstance(m, dict) and m.get("role") == "tool" for m in kw["messages"])
            if not has_tool_msg:
                return _make_fake_tool_response(
                    [_make_fake_tool_call("c_cid", "verify_pubchem_record", {"query": "887", "query_type": "cid"})]
                )
            return _make_fake_response(ok_json, model=_prof.model_id)

        return _FakeClient(_handler)

    rep = run_calibration(
        sealed_dir=tmp_path,
        source_tag="src",
        source_run_id="r1",
        groups=("deepseek_g3",),
        judge_run_id="mt_snap_ok",
        workers=2,
        enable_verifier_tools=True,
        verifier_tool_set="full",
        judge_snapshot_path=snap_path,
        judge_snapshot_mode="replay",
        client_factory=_factory,
    )
    assert rep["judge_mode"] == "tool_augmented"
    assert rep["judge_prompt_version"] == JUDGE_TOOL_PROMPT_VERSION
    assert rep["calibration"]["judge_prompt_version"] == JUDGE_TOOL_PROMPT_VERSION
    assert rep["judge_snapshot_stats"]["hits"] == 2
    assert rep["judge_snapshot_stats"]["misses"] == 0
    assert rep["cost_and_usage_by_judge"]["glm-5.3-flash-high"]["tool_calls_total"] == 2
    assert rep["cost_and_usage_by_judge"]["glm-5.3-flash-high"]["tool_calls_by_name"] == {
        "verify_pubchem_record": 2
    }

    # 缺键时即使在多线程 worker 中也必须 fail-fast 抛出 PubChemSnapshotMissError
    def _miss_factory(_prof):
        return _FakeClient(
            lambda kw: _make_fake_tool_response(
                [_make_fake_tool_call("c_miss", "verify_pubchem_record", {"query": "99999", "query_type": "cid"})]
            )
        )

    with pytest.raises(PubChemSnapshotMissError):
        run_calibration(
            sealed_dir=tmp_path,
            source_tag="src",
            source_run_id="r1",
            groups=("deepseek_g3",),
            judge_run_id="mt_snap_miss",
            workers=2,
            enable_verifier_tools=True,
            verifier_tool_set="full",
            judge_snapshot_path=snap_path,
            judge_snapshot_mode="replay",
            client_factory=_miss_factory,
        )

    # 红队 P1-4 回归：用 text_only 续跑已有的 tool_augmented run_id 必须报错拦截，严禁静默混染
    with pytest.raises(ValueError, match="模式配置冲突"):
        run_calibration(
            sealed_dir=tmp_path,
            source_tag="src",
            source_run_id="r1",
            groups=("deepseek_g3",),
            judge_run_id="mt_snap_ok",
            workers=1,
            resume=True,
            enable_verifier_tools=False,
            client_factory=_factory,
        )

    # --score-only 模式：无需 *_reviewed.jsonl 即可独立盲审评分并落盘 score_summary.json
    (tmp_path / "exp_r1_minimax_m4_g3_scored.jsonl").write_text(
        json.dumps(
            _make_scored_record(
                qid="h2_mm1",
                provider="minimax",
                profile_id="minimax-m4-high",
                group="minimax_m4_g3",
            ),
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    rep_so = run_calibration(
        sealed_dir=tmp_path,
        source_tag="exp",
        source_run_id="r1",
        groups=("minimax_m4_g3",),
        judge_run_id="so1",
        score_only=True,
        workers=1,
        client_factory=lambda _p: _FakeClient(lambda _kw: _make_fake_response(ok_json, model=_p.model_id)),
    )
    assert rep_so["score_only"] is True
    assert rep_so["calibration"] is None
    assert rep_so["score_summary_by_group"]["minimax_m4_g3"]["strict_delivery_pass"] == 1
    assert (tmp_path / "holdout_v2_tier3_judge_so1_score_summary.json").exists()
