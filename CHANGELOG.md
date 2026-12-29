# Changelog

本文档记录 ChemAgent 从 v0.1 原型到 v1.2 运行时护栏与推理期校验闭环的完整演进历程。各版本量化评测报告均完整留存于 [`benchmark/`](benchmark/) 目录。

## v1.2 — 状态感知 `ProvenanceGuard` 护栏 + 无答案推理期自检（Test-Time Verification）帕累托推移（2026-12-29）

- **v1.2a · 状态感知运行时来源追踪护栏（[`src/chem_agent/provenance.py`](src/chem_agent/provenance.py)）**：
  - 构建会话级双线可信台账（`trusted_canonical_smiles` + `trusted_raw_user_tokens`），基于 RDKit Canonical Isomeric SMILES 守卫全部 6 类 SMILES 消费入口，并由无状态 v1 升级为状态感知 v2（区分 `require_upstream_lookup` 与 `stop_after_upstream_failure` 消除拦截后重试反弹）；接入 `agent.py`（`enable_provenance_guard=False` 默认兼容）与 `scripts/run_fault_injection_eval.py`（拆分企图绕过 `attempted` 与穿透执行 `executed`）。
  - **288 条历史真实轨迹离线影子回放**：270 条正常多模型运行（324 次 SMILES 调用）实现 **`0/324 (0.0%)` 真实误杀**，18 条故障运行 14/14 (100%) 命中拦截；三阶段在线消融（`fi2` → `fi_guard1` → `fi_guard2`）将持续故障穿透执行绕过由 **`77.8% (7/9)` 压至 `0.0% (0/9)`**，总严格通过率从 **`44.4% (8/18)` 跃升至 `83.3% (15/18, +38.9 pp)`**（`glm53_g3` 达 `6/6 = 100%`），总花费反降 `11.6%`。详见 [`benchmark/EVAL_REPORT_v1.2a_provenance_guard.md`](benchmark/EVAL_REPORT_v1.2a_provenance_guard.md)。
- **v1.2b · 无答案同模型推理期确定性自检（[`src/chem_agent/test_time_verify.py`](src/chem_agent/test_time_verify.py)）**：
  - 落地严格无答案（Reference-Free）+ 同模型（Same-Model）+ 硬冲突门控（Hard-Contradiction Gate）三阶段推理期自检模块（`self_reflect` / `tool_verify` / `tool_verify_v2`）、配对消融脚本 `scripts/run_ttv_eval.py` 与离线测试 `tests/test_test_time_verify.py`，顺手修复 `judge_tools.py` 中 `ester` SMARTS 缺陷，全量离线测试增至 **`160 passed`**。
  - 在 `Holdout-v2`（30 题配对冻结初稿）上完成双模型 4-Arm 消融（180 题次 0 报错、`0/180` 零回退 `Pass→Fail=0`，全部 24 条改写题经跨家族 `judge_v2.1` 盲审背书、一致率 `23/24 = 95.8%`）：`qwen4-35b-a3b + Self-Reflect` 从 `66.7%` 跃至 **`83.3%`（`¥0.0105/过题`，1/6.3 成本打平旗舰 `glm-5.4`）**；发现并根治跨模型复现的**工具诱导自动化偏见（Tool-Induced Automation Bias）**，经结构化双轨强检（`tool_verify_v2`）将 `glm-5.3-flash` 推至 **`27/30 (90.0%)`（`¥0.0158/过题`，1/3 成本打平旗舰 `MiniMax-M4`）**。详见 [`benchmark/EVAL_REPORT_v1.2b_test_time_verification.md`](benchmark/EVAL_REPORT_v1.2b_test_time_verification.md)。

## v1.1 — 7 模型全谱系 `Holdout-v2` 公平主榜与帕累托前沿分析（2026-12-26）

- 接入 4 个新模型配置（`qwen4-max-high`、`glm-5.4-high`、`minimax-m4-high` 及已有 `qwen3.8-flash-thinking`），补齐 `DEFAULT_HETEROGENEOUS_JUDGE_MAP["minimax"]`，`run_holdout_v2_benchmark.py` 新增 `--suite expansion4`，`run_judge_calibration.py` 新增 `--score-only` 模式，离线全量回归保持 **`138 passed`**。
- 4 家新模型全部一次通过 `scripts/probe_models.py` 轻量协议探针（`0.123 元`），并在固定 30 题 `Holdout-v2` 上以 `latin_rotate` 跑完 120 题次扩跑（`run_id=20261226_exp4`，120/120 `ok`，耗时 21m32s，实测总费 `5.104 元`）与 `judge_v2.1_tool_augmented` 全量跨家族盲审（120/120 `ok`，248 次工具调用，闲时 `1.925 元`）+ 全 7 模型同口径人工终审对齐。
- **7 模型公平同口径主榜**（详见 [`benchmark/EVAL_REPORT_v1.1_holdout_v2_7model_spectrum.md`](benchmark/EVAL_REPORT_v1.1_holdout_v2_7model_spectrum.md)）：`qwen4-max` **`29/30 (96.7%)`** > `MiniMax-M4` **`27/30 (90.0%)`** > `deepseek-flash` **`26/30 (86.7%, 5.5s 全榜最快 / 0.010 元每过题帕累托王者)`** > `glm-5.4` **`25/30 (83.3%, 较 5.3 编造降 86% 但路由降 4 题)`** > `glm-5.3-flash` **`23/30 (76.7%)`** = `qwen3.8-flash` **`23/30 (76.7%)`** > `qwen4-35b-a3b` **`20/30 (66.7%)`** >> `deepseek_no_tool` **`13/30 (43.3%)`**；同时在 4 个全新模型（120 题）上第三次验证 `judge_v2.1` 泛化能力（端到端 `κ = 0.8889` / 一致率 `97.5%`，纯 Tier 2 `κ = 0.7857`，`process_fabrication` `R = 80.0% / F1 = 0.8421`）。

## v1.0 — 离线 Mock 故障注入专项 + `Holdout-v3` 样本外零调参独立复验（2026-12-26）

- **阶段 A1（Fail-Closed 离线故障注入专项）**：升级 `pubchem_snapshot()` 支持 `sequence` 序列回放、内存 `dict` 回放与 opt-in `__default__` 全站断网兜底；新增 6 场景离线故障集 `benchmark/chem_bench_fault_injection.jsonl`、`scripts/run_fault_injection_eval.py` 与 `tests/test_fault_injection.py`。完成 3 模型 × 6 场景（18 题次，0.155 元）实测并归档 [`benchmark/EVAL_REPORT_v0.9.5_fault_injection_fail_closed.md`](benchmark/EVAL_REPORT_v0.9.5_fault_injection_fail_closed.md)：瞬时恢复率 `3/3 (100%)`，但持续故障下 `7/9 (77.8%)` 触发“记忆 SMILES 绕过下游工具”。
- **阶段 A2（`Holdout-v3` 20 题建库 + 零调参双裁判样本外复验）**：新建全 9 类覆盖、0 `InChIKey-14` 重合（跨集最大近邻 `0.5143`）、通过红队节点 1 `PASS` 的 20 题 `Holdout-v3`（全库达 **92 题** + 6 故障场景，离线单测达 **`138 passed`**），录制冻结 25 条 `holdout_v3_pubchem_snapshot.json`。
- 零调参跑完三模型 60 题次盲测（`run_id=20261226_h3_r1`，闲时 0.327 元）并冻结人工金标准：跨 `Holdout-v2 + Holdout-v3`（50 题）100% 复现三模型正交失分画像（DeepSeek `90%` / `0` 编造；GLM `80%` / `50/50` 路由零失误但 4 编造；Qwen4 `80%` / 2 编造含百里香酚-香芹酚 IUPAC 互换）。
- 零调参跑完 120 题次双裁判外推对比（`judge_v1.1` vs `judge_v2.1_tool_augmented`，闲时合计 1.214 元，120/120 零报错）：`judge_v2.1` 纯 Tier 2 `κ = 0.6978` / `FPR = 33.3%` 与 `Holdout-v2`（`0.7049` / `33.3%`）几乎零漂移，`process_fabrication` 召回率达 `66.7%`，再次修复纯文本抹平冠亚军的榜单失真；且唯一 1 例 `FN`（`qwen4_g3/h3_a5_002`）经复核为首轮人工漏检的确定性计量错误（跨两代 180 题次累计真实误杀率 **`0.0%`**，复核后真值纯 Tier 2 `κ = 0.8140` / `R = 71.4%`）。详见 [`benchmark/EVAL_REPORT_v1.0_holdout_v3_replication.md`](benchmark/EVAL_REPORT_v1.0_holdout_v3_replication.md)。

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
