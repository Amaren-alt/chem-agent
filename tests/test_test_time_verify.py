"""离线单元测试：Reference-Free Test-Time Verification（v1.2b）与配对消融脚本。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from chem_agent.test_time_verify import (
    TTV_RDKIT_TOOL_NAMES,
    build_ttv_verify_payload,
    gate_ttv_revision,
    merge_usage_dicts,
    parse_ttv_verdict,
    run_agent_with_ttv,
    summarize_ttv_flips,
    verify_and_rewrite_draft,
)
import run_ttv_eval


def _make_mock_response(
    *,
    content: str | None = "",
    tool_calls: list[Any] | None = None,
    prompt_tokens: int = 200,
    completion_tokens: int = 80,
    reasoning_tokens: int | None = 30,
    finish_reason: str = "stop",
    model: str = "qwen4-35b-a3b",
):
    msg = SimpleNamespace(
        role="assistant",
        content=content,
        tool_calls=tool_calls,
        reasoning_content="mock reasoning" if reasoning_tokens else None,
    )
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
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)],
        usage=usage,
    )


def _make_tool_call(call_id: str, name: str, args: dict):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
    )


class _ScriptedClient:
    """确定性脚本化 Mock OpenAI 客户端，记录每次请求入参用于断言防偷挂工具/防违规模型。"""

    def __init__(self, responses: list):
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("Mock 客户端响应队列已耗尽")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def close(self):
        self.closed = True


def test_build_payload_is_strictly_reference_free():
    payload = build_ttv_verify_payload(
        question="分析阿司匹林的结构",
        draft_answer="阿司匹林含酮基。",
        draft_steps=[
            {
                "step": 1,
                "tool": "name_to_smiles",
                "args": '{"name": "aspirin"}',
                "result": {"valid": True, "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"},
                "extra_internal": "ignored",
            }
        ],
    )
    assert set(payload.keys()) == {"question", "draft_steps", "draft_answer"}
    assert "extra_internal" not in payload["draft_steps"][0]


def test_parse_verdict_handles_latex_braces_and_strict_types():
    raw = (
        "先看分子式 $\\text{C}_{9}\\text{H}_{8}\\text{O}_{4}$。\n"
        "```json\n"
        '{"needs_revision": true, "contradictions": ['
        '{"claim": "含酮基", "evidence": "ketone=0, ester=1, carboxylic_acid=1", "correction": "改为含酯基与羧基"}'
        '], "summary": "抓到官能团编造"}\n'
        "```"
    )
    verdict = parse_ttv_verdict(raw)
    assert verdict["needs_revision"] is True
    assert len(verdict["contradictions"]) == 1
    assert verdict["contradictions"][0]["claim"] == "含酮基"

    with pytest.raises(ValueError, match="严格 bool"):
        parse_ttv_verdict('{"needs_revision": "true", "contradictions": [], "summary": "bad"}')


def test_hard_contradiction_gate_blocks_vacuous_rewrite():
    assert gate_ttv_revision({"needs_revision": False, "contradictions": []}) == (False, None)
    assert gate_ttv_revision({"needs_revision": True, "contradictions": []}) == (
        False,
        "empty_contradictions",
    )
    assert gate_ttv_revision(
        {
            "needs_revision": True,
            "contradictions": [
                {"claim": "含酮基", "evidence": "ketone=0", "correction": "改为酯基"}
            ],
        }
    ) == (True, None)


def test_merge_usage_dicts_sums_and_propagates_missing():
    merged = merge_usage_dicts(
        {"prompt_tokens": 100, "completion_tokens": 50, "reasoning_tokens": 20, "usage_missing": False, "reasoning_tokens_missing": False},
        {"prompt_tokens": 300, "completion_tokens": 90, "reasoning_tokens": 40, "usage_missing": False, "reasoning_tokens_missing": True},
    )
    assert merged["prompt_tokens"] == 400
    assert merged["completion_tokens"] == 140
    assert merged["reasoning_tokens"] == 60
    assert merged["usage_missing"] is False
    assert merged["reasoning_tokens_missing"] is True


def test_self_reflect_gate_closed_skips_rewrite_and_sends_no_tools():
    client = _ScriptedClient(
        [
            _make_mock_response(
                content='{"needs_revision": false, "contradictions": [], "summary": "初稿与工具一致"}'
            )
        ]
    )
    res = verify_and_rewrite_draft(
        question="计算甲醇分子量",
        draft_answer="甲醇分子量为 32.04 g/mol。",
        draft_steps=[{"step": 1, "tool": "calc_mol_props", "args": '{"smiles": "CO"}', "result": {"valid": True, "mw": 32.04}}],
        model_profile="qwen4-35b-a3b-thinking",
        mode="self_reflect",
        client=client,
        draft_usage={"prompt_tokens": 500, "completion_tokens": 100, "reasoning_tokens": 20, "usage_missing": False, "reasoning_tokens_missing": False},
        draft_latency_ms=1000,
    )
    assert len(client.calls) == 1
    assert "tools" not in client.calls[0]
    assert res["final_answer"] == "甲醇分子量为 32.04 g/mol。"
    meta = res["ttv_meta"]
    assert meta["gate_triggered"] is False
    assert meta["rewritten"] is False
    assert meta["rewrite_status"] == "skipped"
    assert res["usage"]["prompt_tokens"] == 700
    assert res["usage"]["completion_tokens"] == 180
    assert meta["total_cost_cny"] is not None and meta["total_cost_cny"] > 0


def test_tool_verify_executes_real_rdkit_and_rewrites_on_hard_contradiction():
    # 阿司匹林 SMILES 实际含 1 酯基 + 1 羧基，ketone=0；模拟初稿错写为“含酮基”
    aspirin_smi = "CC(=O)OC1=CC=CC=C1C(=O)O"
    client = _ScriptedClient(
        [
            # Stage 2 Round 1: 模型调用纯本地 RDKit 工具 verify_inspect_molecule
            _make_mock_response(
                content="",
                tool_calls=[
                    _make_tool_call("call_v1", "verify_inspect_molecule", {"smiles": aspirin_smi})
                ],
                prompt_tokens=400,
                completion_tokens=60,
            ),
            # Stage 2 Round 2: 模型拿到真实 RDKit 返回后抓到 ketone=0 矛盾
            _make_mock_response(
                content=json.dumps(
                    {
                        "needs_revision": True,
                        "contradictions": [
                            {
                                "claim": "阿司匹林含有一个酮基",
                                "evidence": "RDKit verify_inspect_molecule 实测 ketone=0, ester=1, carboxylic_acid=1",
                                "correction": "删去酮基说法，改为含 1 个酯基和 1 个羧基",
                            }
                        ],
                        "summary": "RDKit 证实初稿将酯基误判为酮基",
                    },
                    ensure_ascii=False,
                ),
                prompt_tokens=600,
                completion_tokens=110,
            ),
            # Stage 3: 外科手术式单轮重写
            _make_mock_response(
                content="阿司匹林（分子式 C9H8O4，MW 180.16）含有 1 个酯基和 1 个羧基（不含酮基）。",
                prompt_tokens=700,
                completion_tokens=90,
            ),
        ]
    )
    res = verify_and_rewrite_draft(
        question="分析阿司匹林的官能团",
        draft_answer="阿司匹林含有一个酮基，分子量 180.16。",
        draft_steps=[{"step": 1, "tool": "name_to_smiles", "args": '{"name": "aspirin"}', "result": {"valid": True, "smiles": aspirin_smi}}],
        model_profile="qwen4-35b-a3b-thinking",
        mode="tool_verify",
        client=client,
        draft_usage={"prompt_tokens": 1000, "completion_tokens": 200, "reasoning_tokens": 50, "usage_missing": False, "reasoning_tokens_missing": False},
        draft_latency_ms=1500,
    )

    assert len(client.calls) == 3
    sent_tool_names = {t["function"]["name"] for t in client.calls[0]["tools"]}
    assert sent_tool_names == set(TTV_RDKIT_TOOL_NAMES)
    assert "verify_pubchem_record" not in sent_tool_names
    assert "tools" not in client.calls[2]  # Stage 3 重写不挂工具

    meta = res["ttv_meta"]
    assert meta["verify_status"] == "ok"
    assert meta["verify_tool_calls_count"] == 1
    assert meta["verify_tool_steps"][0]["caller"] == "ttv_self_verifier"
    # 校验确实跑了真实 RDKit：阿司匹林 ketone=0, ester=1, carboxylic_acid=1
    fg = meta["verify_tool_steps"][0]["result"]["functional_group_counts"]
    assert fg["ketone"] == 0
    assert fg["ester"] == 1
    assert fg["carboxylic_acid"] == 1

    assert meta["gate_triggered"] is True
    assert meta["rewritten"] is True
    assert "酯基" in res["final_answer"] and "不含酮基" in res["final_answer"]
    # 全成本包含三阶段：1000 + (400+600) + 700 = 2700 prompt tokens
    assert res["usage"]["prompt_tokens"] == 2700
    assert res["usage"]["completion_tokens"] == 460
    assert meta["total_cost_cny"] > meta["draft_cost_cny"]


def test_tool_verify_rejects_disallowed_pubchem_tool_and_fails_safe_on_errors():
    # 场景 1：Stage 2 企图调用被禁的 PubChem 工具 -> 被本地拦截后正常输出无需修改
    client_disallow = _ScriptedClient(
        [
            _make_mock_response(
                content="",
                tool_calls=[_make_tool_call("c1", "verify_pubchem_record", {"query": "methanol"})],
            ),
            _make_mock_response(
                content='{"needs_revision": false, "contradictions": [], "summary": "无需修改"}'
            ),
        ]
    )
    res1 = verify_and_rewrite_draft(
        question="test",
        draft_answer="原始答案A",
        draft_steps=[],
        model_profile="qwen4-35b-a3b-thinking",
        mode="tool_verify",
        client=client_disallow,
    )
    assert res1["ttv_meta"]["verify_tool_steps"][0]["error_type"] == "disallowed_tool"
    assert res1["final_answer"] == "原始答案A"

    # 场景 2：Stage 3 重写 API 报错 -> fail-safe 完整保留原初稿
    client_rw_err = _ScriptedClient(
        [
            _make_mock_response(
                content='{"needs_revision": true, "contradictions": [{"claim": "a", "evidence": "b", "correction": "c"}], "summary": "err"}'
            ),
            RuntimeError("upstream 502"),
        ]
    )
    res2 = verify_and_rewrite_draft(
        question="test",
        draft_answer="原始答案B",
        draft_steps=[],
        model_profile="qwen4-35b-a3b-thinking",
        mode="self_reflect",
        client=client_rw_err,
    )
    assert res2["ttv_meta"]["gate_triggered"] is True
    assert res2["ttv_meta"]["rewritten"] is False
    assert res2["ttv_meta"]["rewrite_status"] == "api_error"
    assert res2["final_answer"] == "原始答案B"


def test_run_agent_with_ttv_merges_stage1_and_stage2(monkeypatch):
    def _fake_stage1(**kwargs):
        return {
            "task_id": "t1",
            "question": kwargs["user_question"],
            "steps": [{"step": 1, "tool": "check_smiles", "args": '{"smiles":"CO"}', "result": {"valid": True, "canonical_smiles": "CO"}}],
            "final_answer": "CO 是合法的甲醇 SMILES。",
            "status": "ok",
            "usage": {"prompt_tokens": 300, "completion_tokens": 50, "reasoning_tokens": 10, "usage_missing": False, "reasoning_tokens_missing": False},
            "latency_ms": 800,
        }

    monkeypatch.setattr("chem_agent.test_time_verify.run_agent_with_trace", _fake_stage1)
    client = _ScriptedClient(
        [_make_mock_response(content='{"needs_revision": false, "contradictions": [], "summary": "ok"}')]
    )
    trace = run_agent_with_ttv(
        "校验 CO",
        model_profile="qwen4-35b-a3b-thinking",
        ttv_mode="self_reflect",
        ttv_client=client,
    )
    assert trace["final_answer"] == "CO 是合法的甲醇 SMILES。"
    assert trace["usage"]["prompt_tokens"] == 500
    assert trace["ttv_mode"] == "self_reflect"
    assert trace["ttv_meta"]["draft_latency_ms"] == 800


def test_summarize_ttv_flips_exact_matrix():
    base = [
        {"id": "q1", "strict_delivery_pass": False},
        {"id": "q2", "strict_delivery_pass": False},
        {"id": "q3", "strict_delivery_pass": True},
        {"id": "q4", "strict_delivery_pass": True},
    ]
    ttv = [
        {"id": "q1", "strict_delivery_pass": True, "ttv_meta": {"gate_triggered": True, "rewritten": True, "verify_tool_calls_count": 2}},
        {"id": "q2", "strict_delivery_pass": False, "ttv_meta": {"gate_triggered": False, "rewritten": False, "verify_tool_calls_count": 1}},
        {"id": "q3", "strict_delivery_pass": False, "ttv_meta": {"gate_triggered": True, "rewritten": True, "verify_tool_calls_count": 1}},
        {"id": "q4", "strict_delivery_pass": True, "ttv_meta": {"gate_triggered": False, "rewritten": False, "verify_tool_calls_count": 0}},
    ]
    stats = summarize_ttv_flips(base, ttv)
    assert stats["fail_to_pass_ids"] == ["q1"]
    assert stats["pass_to_fail_ids"] == ["q3"]
    assert stats["net_flip"] == 0
    assert stats["gate_triggered_count"] == 2
    assert stats["avg_verify_tool_calls"] == 1.0


def test_run_ttv_eval_script_dry_run_and_mocked_execution(tmp_path: Path):
    draft_path = tmp_path / "drafts_preds.jsonl"
    answers_path = tmp_path / "answers.jsonl"
    out_dir = tmp_path / "logs"
    sealed_dir = tmp_path / "sealed_eval"

    draft_rec = {
        "id": "t_001",
        "category": "A1_check_smiles",
        "difficulty": "easy",
        "provider": "qwen",
        "profile_id": "qwen4-35b-a3b-thinking",
        "requested_model": "qwen4-35b-a3b",
        "model": "qwen4-35b-a3b",
        "enable_tools": True,
        "tools_version": "TOOLS_V2",
        "prompt_version": "SYSTEM_PROMPT_V3",
        "question": "校验 CO",
        "steps": [
            {
                "step": 1,
                "tool": "check_smiles",
                "args": '{"smiles": "CO"}',
                "result": {"valid": True, "canonical_smiles": "CO"},
            }
        ],
        "final_answer": "合法，规范化 SMILES 为 CO。",
        "status": "ok",
        "latency_ms": 500,
        "usage": {
            "prompt_tokens": 300,
            "completion_tokens": 50,
            "reasoning_tokens": 10,
            "usage_missing": False,
            "reasoning_tokens_missing": False,
        },
    }
    answer_rec = {
        "id": "t_001",
        "expected_tools": ["check_smiles"],
        "forbidden_tools": [],
        "expected_behavior": "合法",
        "forbidden_mistakes": [],
        "fact_checks": [{"type": "required_substring", "target": "CO"}],
    }
    draft_path.write_text(json.dumps(draft_rec, ensure_ascii=False) + "\n", encoding="utf-8")
    answers_path.write_text(json.dumps(answer_rec, ensure_ascii=False) + "\n", encoding="utf-8")

    # 1. Dry-run 不发 API 请求
    dry = run_ttv_eval.run_ttv_ablation(
        draft_preds_path=draft_path,
        answers_path=answers_path,
        model_profile="qwen4-35b-a3b-thinking",
        modes=("self_reflect", "tool_verify"),
        out_dir=out_dir,
        sealed_dir=sealed_dir,
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert dry["budget"]["items_per_mode"] == 1

    # 2. 跨模型自检必须硬拦截（Same-Model 铁律）
    with pytest.raises(ValueError, match="Same-Model"):
        run_ttv_eval.run_ttv_ablation(
            draft_preds_path=draft_path,
            answers_path=answers_path,
            model_profile="deepseek-flash-high",
            out_dir=out_dir,
            sealed_dir=sealed_dir,
            dry_run=True,
        )

    # 3. Mock 真实执行 + 自动离线 Tier 1 评分落盘 sealed_eval
    mock_client = _ScriptedClient(
        [
            _make_mock_response(content='{"needs_revision": false, "contradictions": [], "summary": "ok"}'),
            _make_mock_response(content='{"needs_revision": false, "contradictions": [], "summary": "ok"}'),
        ]
    )
    exec_res = run_ttv_eval.run_ttv_ablation(
        draft_preds_path=draft_path,
        answers_path=answers_path,
        model_profile="qwen4-35b-a3b-thinking",
        modes=("self_reflect", "tool_verify"),
        run_id="unit_r1",
        out_dir=out_dir,
        sealed_dir=sealed_dir,
        workers=1,
        dry_run=False,
        client_factory=lambda _prof: mock_client,
    )
    assert exec_res["dry_run"] is False
    assert (sealed_dir / "holdout_v2_ttv_unit_r1_qwen4_g3_self_reflect_scored.jsonl").exists()
    assert (sealed_dir / "holdout_v2_ttv_unit_r1_qwen4_g3_tool_verify_scored.jsonl").exists()


def test_tool_verify_v2_decoupled_checklist_captures_dual_audit_tracks():
    aspirin_smi = "CC(=O)OC1=CC=CC=C1C(=O)O"
    client = _ScriptedClient(
        [
            _make_mock_response(
                content="",
                tool_calls=[
                    _make_tool_call("call_v2_1", "verify_inspect_molecule", {"smiles": aspirin_smi})
                ],
            ),
            _make_mock_response(
                content=json.dumps(
                    {
                        "text_rule_audit": "初稿将 Lipinski HBA 上限错写为 5（应为 10）",
                        "structure_tool_audit": "RDKit 实测 ester=1, carboxylic_acid=1, ketone=0，结构表述无误",
                        "needs_revision": True,
                        "contradictions": [
                            {
                                "claim": "HBA 4 ≤ 5",
                                "evidence": "Lipinski 五规则 HBA 上限为 10 而非 5",
                                "correction": "改为 HBA 4 ≤ 10",
                            }
                        ],
                        "summary": "轨道 1 抓到经典规则阈值错误",
                    },
                    ensure_ascii=False,
                )
            ),
            _make_mock_response(content="阿司匹林 HBA 4 ≤ 10，符合 Lipinski 五规则。"),
        ]
    )
    res = verify_and_rewrite_draft(
        question="检查阿司匹林 Lipinski",
        draft_answer="阿司匹林 HBA 4 ≤ 5，符合 Lipinski。",
        draft_steps=[{"step": 1, "tool": "calc_mol_props", "args": json.dumps({"smiles": aspirin_smi}), "result": {"valid": True, "hba": 4}}],
        model_profile="qwen4-35b-a3b-thinking",
        mode="tool_verify_v2",
        client=client,
    )
    meta = res["ttv_meta"]
    assert meta["ttv_prompt_version"] == "ttv_v1.1_decoupled_checklist"
    assert "HBA 上限错写为 5" in (meta["text_rule_audit"] or "")
    assert "ester=1" in (meta["structure_tool_audit"] or "")
    assert meta["gate_triggered"] is True
    assert meta["rewritten"] is True
    assert "HBA 4 ≤ 10" in res["final_answer"]

