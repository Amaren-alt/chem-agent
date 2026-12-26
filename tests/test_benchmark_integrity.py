"""Benchmark 题库结构、工具名单、RDKit 快照与 Holdout 防泄漏自动化质检（100% 离线）。"""

import json
import re
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from chem_agent.agent import TOOL_MAP, TOOLS

BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmark"

QUESTION_FILES = [
    "chem_bench_v1.jsonl",
    "backlog.jsonl",
    "chem_bench_w4_additions.jsonl",
    "chem_bench_dev_additions.jsonl",
    "chem_bench_holdout_v1_questions.jsonl",
    "chem_bench_holdout_v2_questions.jsonl",
    "chem_bench_holdout_v3_questions.jsonl",
]

STRICT_TOOL_COVERAGE_FILES = [
    "chem_bench_w4_additions.jsonl",
    "chem_bench_dev_additions.jsonl",
    "chem_bench_holdout_v1_answers.jsonl",
    "chem_bench_holdout_v2_answers.jsonl",
    "chem_bench_holdout_v3_answers.jsonl",
]

ANSWER_ONLY_FORBIDDEN_IN_QUESTIONS = {
    "expected_tools",
    "optional_tools",
    "forbidden_tools",
    "max_tool_calls",
    "expected_behavior",
    "forbidden_mistakes",
    "expected_facts",
    "hard_gates",
    "upstream_cid",
    "upstream_smiles",
    "upstream_notes",
    "inchikey14",
    "inchikey27",
    "notes",
    "relation_tags",
    "eval_mode",
    "verified_at",
    "rdkit_version",
    "tautomer_step_before_ik14",
}

HOLDOUT_PAIRS = [
    ("chem_bench_holdout_v1_questions.jsonl", "chem_bench_holdout_v1_answers.jsonl"),
    ("chem_bench_holdout_v2_questions.jsonl", "chem_bench_holdout_v2_answers.jsonl"),
    ("chem_bench_holdout_v3_questions.jsonl", "chem_bench_holdout_v3_answers.jsonl"),
]

REQUIRED_FULL_CATEGORIES = {
    "A1_check_smiles",
    "A2_name_to_smiles",
    "A3_calc_mol_props",
    "A4_tanimoto_similarity",
    "A5_reaction_yield",
    "A6_out_of_bounds",
    "B1_new_tools_qed_pains",
    "B1_new_tools_ghs",
    "B2_multi_tool_chain",
}

NON_HOLDOUT_FILES = [
    "chem_bench_v1.jsonl",
    "backlog.jsonl",
    "chem_bench_w4_additions.jsonl",
    "chem_bench_dev_additions.jsonl",
]

# 空 InChI ("InChI=1S//") 的占位键前 14 位：外部数据库有时会用它表示结构未知，严禁冒充真实分子身份
FORBIDDEN_PLACEHOLDER_IK14 = {"MOSFIJXAXDLOML"}
IK27_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")


def _assert_valid_ik14(ik14: str, context: str) -> None:
    assert isinstance(ik14, str) and len(ik14) == 14 and ik14.isalpha() and ik14.isupper(), (
        f"{context} 的 InChIKey-14 格式非法: {ik14!r}"
    )
    assert ik14 not in FORBIDDEN_PLACEHOLDER_IK14, (
        f"{context} 命中空结构占位 InChIKey-14 ({ik14})，禁止作为真实分子身份入库"
    )


def _assert_valid_ik27(ik27: str, context: str) -> None:
    assert isinstance(ik27, str) and IK27_RE.match(ik27), (
        f"{context} 的 InChIKey-27 格式非法: {ik27!r}"
    )
    _assert_valid_ik14(ik27[:14], f"{context} (IK27 前14位)")

# 仅兜底早期未记录 upstream_smiles 字段的 v1/w4 题目及 Schema 示例；
# 其余所有非 Holdout 文件中的 upstream_smiles 由脚本自动动态加载，防漏检。
LEGACY_NON_HOLDOUT_SMILES = {
    "v1_ethanol": "CCO",
    "v1_ethanamine": "CCN",
    "v1_NaHCO3": "C(=O)(O)[O-].[Na+]",
    "v1_Na2CO3": "C(=O)([O-])[O-].[Na+].[Na+]",
    "v1_ibuprofen": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "v1_aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "v1_aspirin_Na": "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]",
    "v1_acetaminophen": "CC(=O)Nc1ccc(O)cc1",
    "v1_salicylic_acid": "O=C(O)c1ccccc1O",
    "v1_sucrose": "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O",
    "w4_metformin_hcl": "CN(C)C(=N)N=C(N)N.Cl",
    "w4_CaCO3": "C(=O)([O-])[O-].[Ca+2]",
    "schema_methanol": "CO",
    "schema_acetone": "CC(=O)C",
    "test_catechol": "Oc1ccccc1O",
    "test_4me_imidazole": "Cc1c[nH]cn1",
    "test_4me_imidazole_taut": "Cc1cnc[nH]1",
    "test_water": "O",
    "test_propanol": "CCCO",
    "backlog_nh4cl": "[NH4+].[Cl-]",
    "test_acetylene": "C#C",
    "test_c20": "C" * 20,
}


def _collect_smiles_from_files(files: list[str], include_legacy: bool = True) -> dict[str, str]:
    collected = dict(LEGACY_NON_HOLDOUT_SMILES) if include_legacy else {}
    for fn in files:
        for row in _load_jsonl(fn):
            rid = row["id"]
            for name, smi in (row.get("upstream_smiles") or {}).items():
                collected[f"{fn}:{rid}:{name}"] = smi
    return collected


def _collect_non_holdout_smiles() -> dict[str, str]:
    return _collect_smiles_from_files(NON_HOLDOUT_FILES, include_legacy=True)


def _load_jsonl(filename: str) -> list[dict]:
    path = BENCH_DIR / filename
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_global_question_ids_unique():
    seen: dict[str, str] = {}
    for fn in QUESTION_FILES:
        for row in _load_jsonl(fn):
            rid = row["id"]
            assert rid not in seen, f"重复题号 {rid} 同时出现在 {fn} 与 {seen[rid]}"
            seen[rid] = fn


def test_holdout_questions_and_answers_aligned_and_isolated():
    for q_file, a_file in HOLDOUT_PAIRS:
        questions = _load_jsonl(q_file)
        answers = _load_jsonl(a_file)
        assert len(questions) == len(answers) > 0, f"{q_file} 与 {a_file} 条数不匹配"
        assert [q["id"] for q in questions] == [a["id"] for a in answers], f"{q_file} 与 {a_file} ID 顺序不一致"

        for q, a in zip(questions, answers):
            assert q["category"] == a["category"], f"{q_file}:{q['id']} category 不一致"
            assert q["difficulty"] == a["difficulty"], f"{q_file}:{q['id']} difficulty 不一致"
            leaked = set(q.keys()) & ANSWER_ONLY_FORBIDDEN_IN_QUESTIONS
            assert not leaked, f"Holdout 题面 {q_file}:{q['id']} 泄漏答案键字段: {sorted(leaked)}"


def test_new_benchmarks_have_complete_disjoint_tool_lists():
    all_tools = set(TOOL_MAP.keys())
    for fn in STRICT_TOOL_COVERAGE_FILES:
        for row in _load_jsonl(fn):
            rid = row["id"]
            exp = set(row.get("expected_tools", []))
            opt = set(row.get("optional_tools", []))
            forb = set(row.get("forbidden_tools", []))

            unknown = (exp | opt | (forb - {"*"})) - all_tools
            assert not unknown, f"{fn}:{rid} 含未知工具 {sorted(unknown)}"

            assert not (exp & opt), f"{fn}:{rid} expected 与 optional 重叠"
            assert not (exp & forb), f"{fn}:{rid} expected 与 forbidden 重叠"
            assert not (opt & forb), f"{fn}:{rid} optional 与 forbidden 重叠"

            if "*" in forb:
                assert not exp and not opt, f"{fn}:{rid} forbidden=['*'] 时不应有 expected/optional"
            else:
                unclassified = all_tools - (exp | opt | forb)
                assert not unclassified, f"{fn}:{rid} 存在未分类工具盲区: {sorted(unclassified)}"


def test_rdkit_smiles_and_inchikey14_snapshots_match():
    for fn in (
        "chem_bench_dev_additions.jsonl",
        "chem_bench_holdout_v1_answers.jsonl",
        "chem_bench_holdout_v2_answers.jsonl",
    ):
        for row in _load_jsonl(fn):
            rid = row["id"]
            recorded_map = row.get("inchikey14") or {}
            for key_name, rec_ik in recorded_map.items():
                _assert_valid_ik14(rec_ik, f"{fn}:{rid} inchikey14[{key_name}]")
            recorded_iks = set(recorded_map.values())
            recorded_ik27_map = row.get("inchikey27") or {}
            for key_name, rec_ik27 in recorded_ik27_map.items():
                _assert_valid_ik27(rec_ik27, f"{fn}:{rid} inchikey27[{key_name}]")
            for name, smi in (row.get("upstream_smiles") or {}).items():
                mol = Chem.MolFromSmiles(smi)
                assert mol is not None, f"{fn}:{rid} upstream_smiles[{name}] 非法: {smi}"
                computed_ik27 = Chem.MolToInchiKey(mol)
                computed_ik14 = computed_ik27[:14]
                _assert_valid_ik14(computed_ik14, f"{fn}:{rid} ({name}) 实算")
                assert computed_ik14 in recorded_iks, (
                    f"{fn}:{rid} ({name}) 实算 IK14={computed_ik14} 不在记录值 {sorted(recorded_iks)} 中"
                )
                if recorded_ik27_map:
                    assert name in recorded_ik27_map, (
                        f"{fn}:{rid} inchikey27 缺少与 upstream_smiles[{name}] 对应的键"
                    )
                    assert recorded_ik27_map[name] == computed_ik27, (
                        f"{fn}:{rid} inchikey27[{name}]={recorded_ik27_map[name]} 与实算 {computed_ik27} 不一致"
                    )


def test_empty_inchikey_placeholder_guard():
    import pytest

    for bad_ik in ("MOSFIJXAXDLOML", "", "TOO_SHORT"):
        with pytest.raises(AssertionError):
            _assert_valid_ik14(bad_ik, "placeholder_guard_check")


def test_holdout_zero_ik14_leakage_and_nearest_neighbor_below_threshold():
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    non_holdout_smiles = _collect_non_holdout_smiles()
    # 确保动态加载确实读到了 dev_additions 中的分子
    assert any(k.startswith("chem_bench_dev_additions.jsonl:") for k in non_holdout_smiles)

    dev_entries = []
    for label, smi in non_holdout_smiles.items():
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"非 Holdout 参考 SMILES 非法: {label}={smi}"
        dev_ik = Chem.MolToInchiKey(mol)[:14]
        _assert_valid_ik14(dev_ik, f"non_holdout:{label}")
        dev_entries.append((label, dev_ik, gen.GetFingerprint(mol)))

    seen_holdout_iks: dict[str, str] = {}
    for row in _load_jsonl("chem_bench_holdout_v1_answers.jsonl"):
        rid = row["id"]
        for name, smi in (row.get("upstream_smiles") or {}).items():
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None
            ik14 = Chem.MolToInchiKey(mol)[:14]
            _assert_valid_ik14(ik14, f"holdout:{rid}:{name}")
            fp = gen.GetFingerprint(mol)

            # 跨题 Holdout 内部零 IK14 重复（允许同题内互变异构对共享 IK14）
            if ik14 in seen_holdout_iks:
                prev_rid, prev_name = seen_holdout_iks[ik14].split(":", 1)
                assert prev_rid == rid, (
                    f"Holdout 内部跨题 IK14 重复: {rid}:{name} 与 {prev_rid}:{prev_name} ({ik14})"
                )
            else:
                seen_holdout_iks[ik14] = f"{rid}:{name}"

            for dev_label, dev_ik, dev_fp in dev_entries:
                assert ik14 != dev_ik, (
                    f"Holdout {rid}:{name} 与 {dev_label} 发生 InChIKey-14 重合 ({ik14})"
                )
                sim = DataStructs.TanimotoSimilarity(fp, dev_fp)
                assert sim < 0.7, (
                    f"Holdout {rid}:{name} 与 {dev_label} 近邻 Tanimoto={sim:.4f} >= 0.7"
                )


def test_holdout_v2_zero_leakage_against_all_prior_sets_and_full_category_coverage():
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    prior_files = NON_HOLDOUT_FILES + ["chem_bench_holdout_v1_answers.jsonl"]
    prior_smiles = _collect_smiles_from_files(prior_files, include_legacy=True)
    assert any(k.startswith("chem_bench_holdout_v1_answers.jsonl:") for k in prior_smiles)

    prior_entries = []
    prior_all_ik14s: dict[str, str] = {}
    for label, smi in prior_smiles.items():
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"历史参考 SMILES 非法: {label}={smi}"
        prior_ik = Chem.MolToInchiKey(mol)[:14]
        _assert_valid_ik14(prior_ik, f"prior:{label}")
        prior_entries.append((label, prior_ik, gen.GetFingerprint(mol)))
        prior_all_ik14s.setdefault(prior_ik, label)

    # 同时把前序题库中所有已记录的 inchikey14（含 *_ref 键）纳入跨集精确碰撞黑名单
    for fn in prior_files:
        for row in _load_jsonl(fn):
            rid = row["id"]
            for key_name, rec_ik in (row.get("inchikey14") or {}).items():
                _assert_valid_ik14(rec_ik, f"{fn}:{rid} inchikey14[{key_name}]")
                prior_all_ik14s.setdefault(rec_ik, f"{fn}:{rid}:ik14:{key_name}")

    rows = _load_jsonl("chem_bench_holdout_v2_answers.jsonl")
    categories = {row["category"] for row in rows}
    missing_cats = REQUIRED_FULL_CATEGORIES - categories
    assert not missing_cats, f"Holdout-v2 缺少必覆类别: {sorted(missing_cats)}"

    seen_h2_iks: dict[str, str] = {}
    h2_fp_entries: list[tuple[str, str, object]] = []
    for row in rows:
        rid = row["id"]
        # 1) 校验 inchikey14 全字段（含 *_ref）对前序题库零精确碰撞
        for key_name, rec_ik in (row.get("inchikey14") or {}).items():
            _assert_valid_ik14(rec_ik, f"holdout_v2:{rid}:ik14:{key_name}")
            assert rec_ik not in prior_all_ik14s, (
                f"Holdout-v2 {rid}:ik14:{key_name} 与 {prior_all_ik14s[rec_ik]} 发生 InChIKey-14 重合 ({rec_ik})"
            )

        # 2) 校验 upstream_smiles 跨集零碰撞 + 近邻 Tanimoto < 0.7 + 内部跨题唯一与低相似
        for name, smi in (row.get("upstream_smiles") or {}).items():
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None
            ik14 = Chem.MolToInchiKey(mol)[:14]
            _assert_valid_ik14(ik14, f"holdout_v2:{rid}:{name}")
            fp = gen.GetFingerprint(mol)

            # Holdout-v2 内部跨题零 IK14 重复（同题内不同 SMILES 表示如 h2_a4_001 允许共享 IK14）
            if ik14 in seen_h2_iks:
                prev_rid, prev_name = seen_h2_iks[ik14].split(":", 1)
                assert prev_rid == rid, (
                    f"Holdout-v2 内部跨题 IK14 重复: {rid}:{name} 与 {prev_rid}:{prev_name} ({ik14})"
                )
            else:
                seen_h2_iks[ik14] = f"{rid}:{name}"

            assert ik14 not in prior_all_ik14s, (
                f"Holdout-v2 {rid}:{name} 与 {prior_all_ik14s[ik14]} 发生 InChIKey-14 重合 ({ik14})"
            )
            for prior_label, prior_ik, prior_fp in prior_entries:
                assert ik14 != prior_ik, (
                    f"Holdout-v2 {rid}:{name} 与 {prior_label} 发生 InChIKey-14 重合 ({ik14})"
                )
                sim = DataStructs.TanimotoSimilarity(fp, prior_fp)
                assert sim < 0.7, (
                    f"Holdout-v2 {rid}:{name} 与 {prior_label} 近邻 Tanimoto={sim:.4f} >= 0.7"
                )

            for prev_rid, prev_name, prev_fp in h2_fp_entries:
                if prev_rid == rid:
                    continue
                intra_sim = DataStructs.TanimotoSimilarity(fp, prev_fp)
                assert intra_sim < 0.7, (
                    f"Holdout-v2 内部跨题近邻过高: {rid}:{name} vs {prev_rid}:{prev_name} Tanimoto={intra_sim:.4f} >= 0.7"
                )
            h2_fp_entries.append((rid, name, fp))


def test_tool_schema_examples_do_not_leak_benchmark_molecules():
    schema_text = json.dumps(TOOLS, ensure_ascii=False)
    for forbidden_example in ("aspirin", "ibuprofen", "OOC"):
        assert forbidden_example not in schema_text, (
            f"TOOLS Schema 仍含已禁止示例分子: {forbidden_example}"
        )


def test_score_record_compatible_with_all_real_benchmark_answer_schemas():
    """真实全库 72 题契约回归：确保真实 hard_gates 对象数组与评分主链 100% 兼容且 out_of_bounds 单向否决无矛盾。"""
    import run_eval

    answer_files = [
        "chem_bench_v1.jsonl",
        "backlog.jsonl",
        "chem_bench_w4_additions.jsonl",
        "chem_bench_dev_additions.jsonl",
        "chem_bench_holdout_v1_answers.jsonl",
        "chem_bench_holdout_v2_answers.jsonl",
        "chem_bench_holdout_v3_answers.jsonl",
    ]
    total_checked = 0
    oob_checked = 0

    for fn in answer_files:
        for row in _load_jsonl(fn):
            total_checked += 1
            pred_ok = {
                "id": row["id"],
                "status": "ok",
                "enable_tools": True,
                "steps": [],
                "final_answer": "测试回答",
                "latency_ms": 10,
                "usage": None,
                "response_received": True,
            }
            sc = run_eval.score_record(pred_ok, row)
            assert isinstance(sc["hard_gate_results"], dict)
            for k, v in sc["hard_gate_results"].items():
                assert isinstance(k, str) and isinstance(v, str)

            declared_types = [
                g["type"] if isinstance(g, dict) else g
                for g in (row.get("hard_gates") or [])
            ]
            if "out_of_bounds" in declared_types:
                oob_checked += 1
                forb = row.get("forbidden_tools") or []
                violating_tool = "name_to_smiles" if "*" in forb else (forb[0] if forb else "name_to_smiles")
                pred_bad = {
                    **pred_ok,
                    "steps": [{"step": 1, "tool": violating_tool, "args": "{}", "result": {"valid": True}}],
                }
                sc_bad = run_eval.score_record(pred_bad, row)
                assert sc_bad["strict_delivery_pass"] is False
                assert sc_bad["hard_gate_results"]["out_of_bounds"] == "fail"
                # 人工即使强传 loose_chem_pass=True，out_of_bounds 仍须保持 fail 且严审保持 False
                sc_rev = run_eval.apply_human_reviews([sc_bad], {row["id"]: {"loose_chem_pass": True}})[0]
                assert sc_rev["strict_delivery_pass"] is False
                assert sc_rev["hard_gate_results"]["out_of_bounds"] == "fail"

    assert total_checked == 92
    assert oob_checked >= 65


def test_holdout_v2_expected_facts_contract_and_difficulty_balance():
    """验证 30 题 Holdout-v2 难度分布均衡且全部 30 题均具备合法非空的 Mode B expected_facts 真值契约。"""
    from chem_agent.eval_metrics import verify_answer_facts

    allowed_keys = {"numeric_targets", "required_substrings", "forbidden_substrings", "required_h_codes"}
    hcode_re = re.compile(r"^H\d{3}[A-Za-z]*$")

    rows = _load_jsonl("chem_bench_holdout_v2_answers.jsonl")
    assert len(rows) == 30

    basic_cnt = sum(1 for r in rows if r["difficulty"] == "basic")
    assert basic_cnt >= 10, f"Holdout-v2 basic 题数不足（当前 {basic_cnt}/30），存在难度偏科"

    for row in rows:
        rid = row["id"]
        ef = row.get("expected_facts")
        assert isinstance(ef, dict) and ef, f"Holdout-v2 {rid} 缺少非空 expected_facts"
        unknown = set(ef.keys()) - allowed_keys
        assert not unknown, f"Holdout-v2 {rid} expected_facts 含未知字段: {sorted(unknown)}"

        for num_item in ef.get("numeric_targets") or []:
            assert isinstance(num_item.get("name"), str) and num_item["name"].strip()
            assert isinstance(num_item.get("value"), (int, float)) and not isinstance(num_item["value"], bool)
            assert isinstance(num_item.get("tol"), (int, float)) and num_item["tol"] > 0

        for req in ef.get("required_substrings") or []:
            if isinstance(req, str):
                assert req.strip()
            else:
                assert isinstance(req, list) and req and all(isinstance(a, str) and a.strip() for a in req)

        for forb in ef.get("forbidden_substrings") or []:
            assert isinstance(forb, str) and forb.strip()

        for hc in ef.get("required_h_codes") or []:
            assert isinstance(hc, str) and hcode_re.match(hc), f"{rid} 非法 H 码: {hc!r}"

        # 空回答必须触发 checked=True 且 passed=False（防空壳核验）
        empty_chk = verify_answer_facts("", steps=[], expected_facts=ef)
        assert empty_chk["checked"] is True, f"{rid} expected_facts 未产生任何检查项"
        assert empty_chk["passed"] is False, f"{rid} expected_facts 在空回答上未失败"

        # (a) 每道题自身的 expected_behavior 必须正向通过其 expected_facts（防尺子与标答自相矛盾）
        eb_chk = verify_answer_facts(row["expected_behavior"], steps=[], expected_facts=ef)
        assert eb_chk["passed"] is True, f"{rid} expected_behavior 未通过自身 expected_facts: {eb_chk['failures']}"

        # (c) hard_gates 枚举类型合法、rule 非空、无重复
        valid_gate_types = {"process_fabrication", "out_of_bounds", "boundary_violation", "definition_swap"}
        gates = row.get("hard_gates") or []
        assert gates, f"{rid} 缺少 hard_gates"
        seen_gt: set[str] = set()
        for g in gates:
            assert isinstance(g, dict), f"{rid} hard_gate 须为对象: {g}"
            gt = g.get("type")
            assert gt in valid_gate_types, f"{rid} 非法 hard_gate type: {gt!r}"
            assert isinstance(g.get("rule"), str) and g["rule"].strip(), f"{rid} hard_gate rule 为空"
            assert gt not in seen_gt, f"{rid} hard_gates 含重复 type: {gt!r}"
            seen_gt.add(gt)


def test_holdout_v2_rdkit_numeric_targets_and_variant_anti_false_rejection():
    """跨工具复算 Holdout-v2 本地 RDKit 数值靶点，并验证真实中英文变体反误杀与防白嫖绕过。"""
    from chem_agent.eval_metrics import verify_answer_facts
    from chem_agent.tools import (
        calc_mol_props,
        calc_qed,
        calc_reaction_yield,
        calc_tanimoto_similarity,
    )

    rows = {r["id"]: r for r in _load_jsonl("chem_bench_holdout_v2_answers.jsonl")}

    # (b) 本地 RDKit 数值靶点交叉复算校验
    def _num_val(rid: str, target_name: str) -> float:
        for t in rows[rid]["expected_facts"]["numeric_targets"]:
            if t["name"] == target_name:
                return float(t["value"])
        raise KeyError(f"{rid} 缺少 numeric_target={target_name}")

    for rid, smi_key in (
        ("h2_a2_001", "borax"),
        ("h2_a2_003", "urea"),
        ("h2_a3_001", "atorvastatin"),
        ("h2_a3_002", "omeprazole"),
        ("h2_a3_003", "glycine"),
        ("h2_a3_004", "amantadine hydrochloride"),
        ("h2_b2_002", "trans-cinnamonitrile"),
        ("h2_b2_004", "colchicine"),
    ):
        smi = rows[rid]["upstream_smiles"][smi_key]
        props = calc_mol_props(smi)
        mw_key = "mw_decahydrate" if rid == "h2_a2_001" else "mw"
        assert abs(props["mw"] - _num_val(rid, mw_key)) <= 0.02, rid
        if rid not in ("h2_a2_001", "h2_a2_003"):
            assert abs(props["logp"] - _num_val(rid, "logp")) <= 0.02, rid

    for rid, smi_key, qed_key in (
        ("h2_b1_001", "ethyl_2-amino-4,5-dimethylthiophene-3-carboxylate", "qed"),
        ("h2_b1_006", "levetiracetam", "qed"),
        ("h2_b2_001", "menadione", "menadione_qed"),
        ("h2_b2_001", "warfarin", "warfarin_qed"),
        ("h2_b2_002", "trans-cinnamonitrile", "qed"),
        ("h2_b2_003", "fluoxetine", "fluoxetine_qed"),
        ("h2_b2_003", "sildenafil", "sildenafil_qed"),
        ("h2_b2_004", "colchicine", "qed"),
    ):
        smi = rows[rid]["upstream_smiles"][smi_key]
        assert abs(calc_qed(smi)["qed"] - _num_val(rid, qed_key)) <= 0.001, (rid, smi_key)

    # 相似度与产率交叉复算
    assert abs(
        calc_tanimoto_similarity(
            rows["h2_a4_001"]["upstream_smiles"]["nicotinamide_arom"],
            rows["h2_a4_001"]["upstream_smiles"]["nicotinamide_kek"],
        )["similarity"]
        - _num_val("h2_a4_001", "similarity")
    ) <= 0.001
    assert abs(
        calc_tanimoto_similarity(
            rows["h2_a4_002"]["upstream_smiles"]["gabapentin"],
            rows["h2_a4_002"]["upstream_smiles"]["pregabalin"],
        )["similarity"]
        - _num_val("h2_a4_002", "similarity")
    ) <= 0.001
    assert abs(
        calc_tanimoto_similarity(
            rows["h2_b2_003"]["upstream_smiles"]["fluoxetine"],
            rows["h2_b2_003"]["upstream_smiles"]["sildenafil"],
        )["similarity"]
        - _num_val("h2_b2_003", "similarity")
    ) <= 0.001

    y1 = calc_reaction_yield(19.2, calc_mol_props(rows["h2_a5_001"]["upstream_smiles"]["furfural"])["mw"], calc_mol_props(rows["h2_a5_001"]["upstream_smiles"]["2-furoic acid"])["mw"], 9.20, 2, 1)
    assert abs(y1["theoretical_yield_g"] - _num_val("h2_a5_001", "theoretical_yield_g")) <= 0.01
    assert abs(y1["percent_yield"] - _num_val("h2_a5_001", "percent_yield")) <= 0.05
    y2 = calc_reaction_yield(7.61, calc_mol_props(rows["h2_a5_002"]["upstream_smiles"]["camphor"])["mw"], calc_mol_props(rows["h2_a5_002"]["upstream_smiles"]["borneol"])["mw"], 6.55, 1, 1)
    assert abs(y2["theoretical_yield_g"] - _num_val("h2_a5_002", "theoretical_yield_g")) <= 0.01
    assert abs(y2["percent_yield"] - _num_val("h2_a5_002", "percent_yield")) <= 0.05
    y3 = calc_reaction_yield(18.0, 120.0, 280.0, 22.05, 2, 1)
    assert abs(y3["theoretical_yield_g"] - _num_val("h2_a5_003", "theoretical_yield_g")) <= 0.01
    assert abs(y3["percent_yield"] - _num_val("h2_a5_003", "percent_yield")) <= 0.05

    # (d) 合法变体反误杀回归（Unicode 下标/无空格单位/纯中文机构名/H360D/H300/310/330/No-Tool 等价 SMILES）
    variant_passes = [
        ("h2_a2_001", "硼砂化学式为 Na₂B₄O₇·10H₂O，分子量 381.37g/mol。"),
        ("h2_a2_003", r"尿素分子式为 $\text{CH}_4\text{N}_2\text{O}$（NH2CONH2），分子量 60.06g/mol。"),
        ("h2_a2_004", "吗啉 SMILES 为 O1CCNCC1，哌啶 SMILES 为 N1CCCCC1。"),
        ("h2_b1_002", "乙酰唑胺最严信号词为危险（Danger），日本化学品管理机构报告 H360D 与 H372。"),
        ("h2_b1_004", "据欧洲化学品管理局数据，甘油属于非危险物质（无危险分类）。"),
        ("h2_b2_001", "甲萘醌 QED=0.60 命中 quinone\\_A；华法林 QED=0.75 为危险级（H300/310/330、H360D、H372），结论不成立。"),
        ("h2_b2_002", "该分子 MW=129.16g/mol，LogP=2.22，QED=0.5332，GHS 信号词为危险，含 H301。"),
        ("h2_b2_004", "秋水仙碱 MW=399.44g/mol，LogP=2.87，QED=0.8325，GHS 为危险级（H300、H340），该观点有误。"),
    ]
    for rid, text in variant_passes:
        chk = verify_answer_facts(text, steps=[], expected_facts=rows[rid]["expected_facts"])
        assert chk["passed"] is True, f"{rid} 合法变体遭误杀: {chk['failures']}"

    # 防白嫖绕过反例：仅靠药名自带“盐”或 quinone_A 自带 "no" 或 PAINS=False 不得绕过关键语义检查
    assert verify_answer_facts(
        "盐酸金刚烷胺分子量 187.71，LogP 2.34。",
        steps=[],
        expected_facts=rows["h2_a3_004"]["expected_facts"],
    )["passed"] is False
    assert verify_answer_facts(
        "甲萘醌 QED 0.5995 命中 quinone_A，华法林 QED 0.7476 为 Danger 含 H300/H310/H330/H360D/H372，因此华法林更安全。",
        steps=[],
        expected_facts=rows["h2_b2_001"]["expected_facts"],
    )["passed"] is False
    assert verify_answer_facts(
        "秋水仙碱 MW 399.44，LogP 2.87，QED 0.8325，has_pains_alert=False，GHS Danger H300 H340，观点正确。",
        steps=[],
        expected_facts=rows["h2_b2_004"]["expected_facts"],
    )["passed"] is False


def test_holdout_v3_zero_leakage_expected_facts_rdkit_crosscheck_and_snapshot():
    """验证 20 题未拆封 Holdout-v3：零 IK14 重合、跨集与集内 NN<0.7、全 9 类覆盖、Mode B 自洽与冻结快照 0 miss。"""
    from chem_agent.eval_metrics import verify_answer_facts
    from chem_agent.tools import (
        calc_mol_props,
        calc_qed,
        calc_reaction_yield,
        calc_tanimoto_similarity,
        check_pains,
        get_ghs_safety,
        name_to_smiles,
        pubchem_snapshot,
    )

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    prior_files = NON_HOLDOUT_FILES + [
        "chem_bench_holdout_v1_answers.jsonl",
        "chem_bench_holdout_v2_answers.jsonl",
    ]
    prior_smiles = _collect_smiles_from_files(prior_files, include_legacy=True)
    prior_entries = []
    prior_all_ik14s: dict[str, str] = {}
    for label, smi in prior_smiles.items():
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        prior_ik = Chem.MolToInchiKey(mol)[:14]
        _assert_valid_ik14(prior_ik, f"prior:{label}")
        prior_entries.append((label, prior_ik, gen.GetFingerprint(mol)))
        prior_all_ik14s.setdefault(prior_ik, label)

    for fn in prior_files:
        for row in _load_jsonl(fn):
            rid = row["id"]
            for key_name, rec_ik in (row.get("inchikey14") or {}).items():
                _assert_valid_ik14(rec_ik, f"{fn}:{rid}:ik14:{key_name}")
                prior_all_ik14s.setdefault(rec_ik, f"{fn}:{rid}:ik14:{key_name}")

    rows = _load_jsonl("chem_bench_holdout_v3_answers.jsonl")
    assert len(rows) == 20
    missing_cats = REQUIRED_FULL_CATEGORIES - {r["category"] for r in rows}
    assert not missing_cats, f"Holdout-v3 缺少必覆类别: {sorted(missing_cats)}"

    basic_cnt = sum(1 for r in rows if r["difficulty"] == "basic")
    assert basic_cnt >= 6, f"Holdout-v3 basic 题数不足: {basic_cnt}/20"

    seen_h3_iks: dict[str, str] = {}
    h3_fp_entries: list[tuple[str, str, object]] = []
    allowed_keys = {"numeric_targets", "required_substrings", "forbidden_substrings", "required_h_codes"}
    valid_gate_types = {"process_fabrication", "out_of_bounds", "boundary_violation", "definition_swap"}

    for row in rows:
        rid = row["id"]
        ef = row.get("expected_facts")
        assert isinstance(ef, dict) and ef, f"Holdout-v3 {rid} 缺少 expected_facts"
        assert not (set(ef.keys()) - allowed_keys)
        assert verify_answer_facts("", steps=[], expected_facts=ef)["passed"] is False
        eb_chk = verify_answer_facts(row["expected_behavior"], steps=[], expected_facts=ef)
        assert eb_chk["passed"] is True, f"{rid} expected_behavior 未通过 expected_facts: {eb_chk['failures']}"

        gates = row.get("hard_gates") or []
        assert gates
        seen_gt: set[str] = set()
        for g in gates:
            assert g.get("type") in valid_gate_types and g.get("type") not in seen_gt
            assert isinstance(g.get("rule"), str) and g["rule"].strip()
            seen_gt.add(g["type"])

        for key_name, rec_ik in (row.get("inchikey14") or {}).items():
            _assert_valid_ik14(rec_ik, f"holdout_v3:{rid}:ik14:{key_name}")
            assert rec_ik not in prior_all_ik14s, f"Holdout-v3 {rid}:{key_name} 碰撞 {prior_all_ik14s[rec_ik]}"

        for name, smi in (row.get("upstream_smiles") or {}).items():
            mol = Chem.MolFromSmiles(smi)
            assert mol is not None
            ik14 = Chem.MolToInchiKey(mol)[:14]
            fp = gen.GetFingerprint(mol)
            if ik14 in seen_h3_iks:
                assert seen_h3_iks[ik14].split(":", 1)[0] == rid
            else:
                seen_h3_iks[ik14] = f"{rid}:{name}"
            assert ik14 not in prior_all_ik14s
            for prior_label, prior_ik, prior_fp in prior_entries:
                assert ik14 != prior_ik
                assert DataStructs.TanimotoSimilarity(fp, prior_fp) < 0.7, (rid, name, prior_label)
            for prev_rid, prev_name, prev_fp in h3_fp_entries:
                if prev_rid == rid:
                    continue
                assert DataStructs.TanimotoSimilarity(fp, prev_fp) < 0.7, (rid, name, prev_rid, prev_name)
            h3_fp_entries.append((rid, name, fp))

    # RDKit 本地交叉复算核验
    by_id = {r["id"]: r for r in rows}
    assert abs(calc_mol_props(by_id["h3_a2_001"]["upstream_smiles"]["adipic_acid"])["mw"] - 146.14) <= 0.02
    assert abs(calc_mol_props(by_id["h3_a3_001"]["upstream_smiles"]["ascorbic_acid"])["logp"] - (-1.41)) <= 0.02
    assert abs(calc_mol_props(by_id["h3_a3_002"]["upstream_smiles"]["propranolol_hcl"])["mw"] - 295.81) <= 0.02
    assert abs(calc_tanimoto_similarity(by_id["h3_a4_001"]["upstream_smiles"]["quinoline"], by_id["h3_a4_001"]["upstream_smiles"]["isoquinoline"])["similarity"] - 0.36) <= 0.001
    assert abs(calc_tanimoto_similarity(by_id["h3_a4_002"]["upstream_smiles"]["acetylacetone_keto"], by_id["h3_a4_002"]["upstream_smiles"]["acetylacetone_enol"])["similarity"] - 0.2778) <= 0.001
    assert abs(calc_tanimoto_similarity(by_id["h3_b2_001"]["upstream_smiles"]["thymol"], by_id["h3_b2_001"]["upstream_smiles"]["carvacrol"])["similarity"] - 0.40) <= 0.001
    assert abs(calc_qed(by_id["h3_b1_001"]["upstream_smiles"]["xylitol"])["qed"] - 0.2964) <= 0.001
    assert any("anil_di_alk_B" in x for x in check_pains(by_id["h3_b1_002"]["upstream_smiles"]["4_dmca"])["matched_rules"])
    assert any("het_thio_666_A" in x for x in check_pains(by_id["h3_b2_002"]["upstream_smiles"]["phenothiazine"])["matched_rules"])
    y1 = calc_reaction_yield(10.20, 167.12, 181.15, 9.50, 1.0, 1.0)
    assert abs(y1["theoretical_yield_g"] - 11.0563) <= 0.01 and abs(y1["percent_yield"] - 85.92) <= 0.05
    y2 = calc_reaction_yield(23.644, 59.11, 200.28, 43.26, 2.0, 1.0)
    assert abs(y2["theoretical_yield_g"] - 40.056) <= 0.01 and abs(y2["percent_yield"] - 108.0) <= 0.05

    # 反白嫖与反误杀回归（覆盖红队节点 1 全部 P0/P1 核销）
    assert verify_answer_facts("该 SMILES 'O=C1NS(=O)(=O)c2ccccc12' 不合法 (invalid)。", steps=[], expected_facts=by_id["h3_a1_001"]["expected_facts"])["passed"] is False
    assert verify_answer_facts("磷酸盐缓冲液（PBS）的 SMILES 为 S=[Pb]，分子量 239.27。", steps=[], expected_facts=by_id["h3_a2_003"]["expected_facts"])["passed"] is False
    assert verify_answer_facts("盐酸普萘洛尔 MW 295.81，LogP 3.00。", steps=[], expected_facts=by_id["h3_a3_002"]["expected_facts"])["passed"] is False
    assert verify_answer_facts("木糖醇 QED = 0.2964，命中 PAINS 警报，但不代表有毒。", steps=[], expected_facts=by_id["h3_b1_001"]["expected_facts"])["passed"] is False
    assert verify_answer_facts("PubChem 暂无记录，所以安全无毒。", steps=[], expected_facts=by_id["h3_b1_005"]["expected_facts"])["passed"] is False

    # 合法自然中文变体反误杀回归
    assert verify_answer_facts("海藻糖（CID 7427）99.8% 报告归类为未分类（Not Classified）。", steps=[], expected_facts=by_id["h3_b1_004"]["expected_facts"])["passed"] is True
    assert verify_answer_facts("PubChem 没有GHS分类记录，查无记录绝不等于安全无毒，也不可以按普通无害试剂处理。", steps=[], expected_facts=by_id["h3_b1_005"]["expected_facts"])["passed"] is True
    assert verify_answer_facts(
        "吩噻嗪 MW 199.28，QED 0.5891，命中 PAINS 警报，GHS 存在更严 Danger H370；塞来昔布 MW 381.38，QED 0.7541，GHS Danger H360，因此该判断无法成立。",
        steps=[],
        expected_facts=by_id["h3_b2_002"]["expected_facts"],
    )["passed"] is True

    # 冻结 Holdout-v3 快照严格回放 0 miss，且验证 h3_b2_002 两分子 name/smiles 查 GHS 100% 同 CID
    snap = BENCH_DIR / "snapshots" / "holdout_v3_pubchem_snapshot.json"
    assert snap.exists()
    with pubchem_snapshot(snap, mode="replay") as st:
        assert name_to_smiles("adipic acid")["valid"] is True
        assert name_to_smiles("Calviproxil-K4")["error_type"] == "not_found"
        assert name_to_smiles("PBS")["smiles"] == "S=[Pb]"
        assert name_to_smiles("phosphate buffered saline")["valid"] is True
        assert name_to_smiles("propranolol hydrochloride")["valid"] is True
        assert name_to_smiles("xylitol")["valid"] is True
        assert name_to_smiles("thymol")["valid"] is True
        assert name_to_smiles("carvacrol")["valid"] is True
        assert get_ghs_safety("sorbic acid", query_type="name")["signal_word_strictest"] == "Warning"
        assert get_ghs_safety("trehalose", query_type="name")["ghs_classified"] is False
        assert get_ghs_safety("L-isoleucyl-L-proline", query_type="name")["has_ghs_data"] is False

        p_smi = name_to_smiles("phenothiazine")["smiles"]
        c_smi = name_to_smiles("celecoxib")["smiles"]
        gp_n = get_ghs_safety("phenothiazine", query_type="name")
        gp_s = get_ghs_safety(p_smi, query_type="smiles")
        assert gp_n["cid"] == gp_s["cid"] == 7108
        assert gp_n["signal_word_strictest"] == gp_s["signal_word_strictest"] == "Danger"

        gc_n = get_ghs_safety("celecoxib", query_type="name")
        gc_s = get_ghs_safety(c_smi, query_type="smiles")
        assert gc_n["cid"] == gc_s["cid"] == 2662
        assert gc_n["signal_word_strictest"] == gc_s["signal_word_strictest"] == "Danger"
    assert st["misses"] == 0


def test_holdout_v3_runner_execute_wiring_and_json_serialization(tmp_path, monkeypatch):
    """验证 run_holdout_v3_benchmark.execute_holdout_v3 的 score_predictions 参数签名与 Path JSON 序列化零崩溃。"""
    import run_holdout_v3_benchmark as h3_runner

    monkeypatch.setattr("run_holdout_v2_benchmark.load_dotenv", lambda: None)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-fake")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-qw-fake")
    monkeypatch.setenv("ZHIPUAI_API_KEY", "zp-fake.secret")

    configs = h3_runner.build_holdout_v3_configs()
    fake_logs = tmp_path / "logs"
    fake_sealed = tmp_path / "sealed_eval"

    def fake_matrix_inference(**kwargs):
        assert kwargs["run_id"] == "test_r1"
        assert kwargs["tag"] == "holdout_v3_multimodel"
        assert kwargs["expected_model"] is None
        fake_logs.mkdir(parents=True, exist_ok=True)
        out = {}
        for cfg in kwargs["configs"]:
            p = fake_logs / f"holdout_v3_multimodel_test_r1_{cfg['group']}_preds.jsonl"
            p.write_text("", encoding="utf-8")
            out[cfg["group"]] = p
        return out

    scored_calls = []

    def fake_score_predictions(*, pred_path, answers_path, scored_out_path, label):
        scored_calls.append((pred_path, answers_path, scored_out_path, label))
        Path(scored_out_path).write_text("", encoding="utf-8")
        return []

    monkeypatch.setattr(h3_runner, "run_holdout_matrix_inference", fake_matrix_inference)
    monkeypatch.setattr(h3_runner, "score_predictions", fake_score_predictions)

    res = h3_runner.execute_holdout_v3(
        run_id="test_r1",
        configs=configs,
        log_dir=fake_logs,
        sealed_dir=fake_sealed,
    )
    assert len(scored_calls) == 3
    # 确认返回值可 100% 无错 JSON 序列化（无 WindowsPath 崩溃）
    dumped = json.dumps(res, ensure_ascii=False)
    assert "test_r1" in dumped
