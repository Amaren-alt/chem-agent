# Changelog

本文档记录 ChemAgent 从 v0.1 原型到 v0.9 工具增强型裁判闭环的完整演进历程。各版本量化评测报告均完整留存于 [`benchmark/`](benchmark/) 目录。

## v0.9 — Tool-Augmented Verifier 全量 120 题校准（2026-12-26）

- 新增裁判侧只读确定性校验工具模块 `src/chem_agent/judge_tools.py`（5 工具：`verify_inspect_molecule` / `verify_compare_smiles` / `verify_substructure_smarts` / `verify_pubchem_record` / `verify_ghs_classification`，零 `eval/exec`，Schema 零题库分子泄漏）。
- 升级 `src/chem_agent/judge.py`、`scripts/run_judge_calibration.py` 与 `src/chem_agent/tools.py`：支持多轮取证循环、独立落盘 `judge_tool_steps`（强制标记 `caller="judge_verifier"`，防裁判污染）、独立裁判 PubChem 快照、线程锁与原子写盘、`--resume` 模式防混染校验；全量离线单测达 **`131 passed`**。
- 完成 `qwen4_g3` 30 题 `v1.1 → v2.0 → v2.1` 三代演进消融与 120 题全量校准（120/120 零报错零 `parse_error`，总费闲时 1.51 元），揭示“检出 vs 宽容降级”两层瓶颈与裁判工具主动性分化，并将默认跨家族路由 `DEFAULT_HETEROGENEOUS_JUDGE_MAP["qwen"]` 升级为 `deepseek-flash-high`。
- 120 题优选跨家族路由端到端 `strict` `κ` 由 `0.7042` 升至 **`0.8330`**，纯 Tier 2 `κ` 由 `0.3873` 跃升至 **`0.7049`**（`FPR` `72.2% → 33.3%`），`process_fabrication` 召回率由 `22.7%` 升至 **`54.5%`**，完整修复 v0.8 榜单翻转，真实误杀率 **`0.0%`**（反超抓出 2 例首轮人工漏检缺陷）。详见 [`benchmark/EVAL_REPORT_v0.9_tool_augmented_judge.md`](benchmark/EVAL_REPORT_v0.9_tool_augmented_judge.md)。

## v0.8 — Tier 3 异构 LLM 裁判双口径校准与跨厂商对决（2026-12-25）

- 新增严格跨家族盲审裁判模块 `src/chem_agent/judge.py`、校准脚本 `scripts/run_judge_calibration.py` 与离线测试 `tests/test_judge.py`（白名单脱敏、无结论 `reference_facts` 注入、`JSONDecoder.raw_decode` 免疫 LaTeX 花括号、并发主线程落盘与 `--resume` 续跑，`122 passed`）。
- 基于 120 条 `Holdout-v2` 人工金标准完成 120 次主校准 + 30 次 `qwen4_g3` DeepSeek 裁判对照（共 150 次，总费闲时 0.71 元），实证“Tier 1 遮蔽效应”（端到端 `κ = 0.7042` vs 纯 Tier 2 `κ = 0.3873` / `FPR = 72.2%`）与未校准纯文本裁判导致的模型榜单翻转。
- 在 `qwen4_g3` 同题对决中发现 GLM 与 DeepSeek 裁判一致率高达 `93.3%` 却共享 `5/8 (62.5%)` 结构/物性盲区，确立 Tool-Augmented Verifier 演进方向。详见 [`benchmark/EVAL_REPORT_v0.8_tier3_judge_calibration.md`](benchmark/EVAL_REPORT_v0.8_tier3_judge_calibration.md)。

## v0.7 — 30 题盲测终审集 `Holdout-v2` 多模型横评（2026-12-25）

- 将未拆封终审集 `Holdout-v2` 扩至 **30 题**（覆盖全部 9 类，`11 basic / 7 medium / 12 adversarial`，全库达 **72 题**），补齐全部 30 题 Mode B `expected_facts` 真值契约，全库保持 **0 `InChIKey-14` 重合**（跨集最大近邻 Tanimoto `0.3750`、内部跨题 `0.3429`）。
- 接入 `qwen4-35b-a3b`（35B/3B 开源 MoE）与 `glm-5.3-flash`（320B/18B MIT 开源 MoE）官方 API 适配层，统一锁定第 2/3 档 `high` 思考配置与对称护栏（`max_tokens=8192`、`timeout_s=90.0`），录制冻结 58 条 `Holdout-v2` PubChem 快照与独立离线 Mock 故障注入快照（`115 passed`）。
- 完成平衡拉丁方 4 组横评（120 题次零报错零截断）与全量 120 条 Tier 2 人工过程忠实度盲审：确立工具链净增益 **`+43.3 pp`（`43.3% → 86.7%`, McNemar `p = 0.00235`）**、揭示 3B 激活模型 `30.0 pp` MolReHallu 剪刀差及 16B–18B 模型正交失分机制。详见 [`benchmark/EVAL_REPORT_v0.7_holdout_v2_multimodel.md`](benchmark/EVAL_REPORT_v0.7_holdout_v2_multimodel.md)。

## v0.6 — `rubric_v1.0` 评测底座、2×2 正交消融与 `Holdout-v2` 建库（2026-12-24）

- 新增版本化评测规范 [`benchmark/RUBRIC.md`](benchmark/RUBRIC.md)、深不可变模型适配层 `src/chem_agent/models.py`、双分制与统计检验模块 `src/chem_agent/eval_metrics.py`，以及 PubChem 录制/严格回放快照机制（`108 passed`）。
- 新增正交 `TOOLS_V2` 与 `SYSTEM_PROMPT_V3`、`AgentAPIError` 单行窄 `try` 异常分离、`max_tool_calls` 上限与 `latin_rotate` 平衡拉丁方轮换，在 25 题 Dev 集完成 2×2 消融（100 题次，详见 [`benchmark/EVAL_REPORT_v0.6_dev_2x2_ablation.md`](benchmark/EVAL_REPORT_v0.6_dev_2x2_ablation.md)）：`G0 66.7% → G2 87.5% / G3 83.3%`，`A6` 越界由 `1/5` 拉回 `4/5–5/5`，实证同题第 1→4 顺位预热延迟下降 `26.0%`。
- 冻结默认配置为 **`G3 (TOOLS_V2 + SYSTEM_PROMPT_V3)`**，在 17 题 `Holdout-v1` 回归复测中严审分由 `58.8%` 升至 `94.1%`（[`benchmark/EVAL_REPORT_v0.6_holdout_v1_retest.md`](benchmark/EVAL_REPORT_v0.6_holdout_v1_retest.md)），并新建首版未触碰终审集 `Holdout-v2`（14 题，后扩至 30 题）。

## v0.5 — 第 8 工具 GHS/SDS 安全护栏与 `Holdout-v1` 盲测基线（2026-12-23 ~ 2026-12-24）

- 新增 `get_ghs_safety(query, query_type="name")`（PubChem PUG REST + PUG View），落地 20 字段四态同构返回（有危险分类 / `Not Classified` / 无记录诚实 `null` / 结构化异常）与“主源共识 + 全源最严高危不隐藏 + `record_name` 防串库”。
- `tests/test_benchmark_integrity.py` 加入空 InChI 占位键 `MOSFIJXAXDLOML` 黑名单；`agent.py` 锁定 `max_retries=0` 与 `try/finally` 异常轨迹留痕（`77 passed`）。
- 跑通 17 题 `Holdout-v1` 首版盲测基线（[`benchmark/EVAL_REPORT_v0.5_holdout_baseline.md`](benchmark/EVAL_REPORT_v0.5_holdout_baseline.md)）：宽松分 `16/17 (94.1%)` vs 严审分 `10/17 (58.8%)`，精准暴露 3 类可消融缺口。

## v0.4 — QED/PAINS 工具、Streamlit Demo 与防泄漏 `Holdout-v1`（2026-12-20 ~ 2026-12-22）

- 新增第 6、7 工具 `calc_qed()`（含盐/多片段预警、不静默剥盐）与 `check_pains()`（模块顶层缓存 `_PAINS_CATALOG`，返回命中规则与来源而非武断淘汰），全量 PubChem 单测改造为 `monkeypatch` 离线 Mock（`40 passed`）。
- 落地双模式网页 Demo `app.py`（Streamlit：离线「工具直测」+ 在线「智能问答」与轨迹卡片）；明确 `logp_method: "Crippen MolLogP (RDKit)"`、`tautomer_standardized: False` 及 4 位小数理论产量口径，并新增 `tests/test_app.py` 离线回归（`46 passed`）。
- 确立题干零剧透规范（Anti-Leading Rule）、建成物理题/答分离且零 `InChIKey-14` 重合的 `Holdout-v1`，新增 `tests/test_benchmark_integrity.py`（`62 passed`）。

## v0.3 — Benchmark v1、模型锁参纠偏与首轮 Prompt A/B 消融（2026-12-17 ~ 2026-12-19）

- 制定分期配额表 [`benchmark/QUOTA.md`](benchmark/QUOTA.md) 并冻结首版 10 题 `benchmark/chem_bench_v1.jsonl`；重构 `run_agent_with_trace()` 双记录 `requested_model` 与 `response.model`，纠偏 `deepseek-chat` 别名漂移并产出 [`benchmark/EVAL_REPORT_v0.2.md`](benchmark/EVAL_REPORT_v0.2.md)。
- 实现对称工具判定 `check_tool_match()`、`open(..., "x")` 原子防覆写与逐题交替 A/B 消融，完成 24 题次 Prompt 消融并产出 [`benchmark/EVAL_REPORT_v0.3_ablation.md`](benchmark/EVAL_REPORT_v0.3_ablation.md)（总调用 `-29.5%`、均耗时 `-26.8%`、思考 Token `-43.5%`、安全违规 `1→0`）。

## v0.1 – v0.2 — 核心工具链与结构化轨迹原型（2026-12-08 ~ 2026-12-16）

- 基于 Python 3.12+ / `uv` / RDKit / PubChem / OpenAI SDK 落地前 5 个化学工具（`check_smiles`、`calc_mol_props`、`name_to_smiles`、`calc_tanimoto_similarity`、`calc_reaction_yield`）、Function Calling 多步推理主循环与 `logs/traces.jsonl` 结构化轨迹日志（`24 passed`）。
