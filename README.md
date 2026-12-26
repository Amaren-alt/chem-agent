# ChemAgent

> **面向药物化学与实验安全的垂类 AI Agent 及三层确定性评测闭环（Python + RDKit + PubChem + Tool-Augmented Verifier）**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![RDKit](https://img.shields.io/badge/Chem-RDKit-009688)](pyproject.toml)
[![Offline Tests](https://img.shields.io/badge/Offline%20Tests-131%20passed-2ea44f)](tests/)
[![Benchmark](https://img.shields.io/badge/Benchmark-72%20Items%20(0%20IK14%20Leak)-blue)](benchmark/QUOTA.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

ChemAgent 聚焦解决大模型在化学问答与分子分析中的三类高风险失效：**数值/性质编造（计算漂移）**、**过程官能团与立体化学幻觉（MolReHallu）**，以及**纯文本 LLM-as-a-Judge 在垂类评测中漏检结构错误甚至翻转模型榜单**。

项目交付 **8 个化学计算/检索工具 + 72 题零 `InChIKey-14` 重合评测集 + `rubric_v1.0` 双分制统计评测底座 + 5 工具只读确定性增强型裁判（Tool-Augmented Verifier）+ 131 条全离线单测**，全部核心实验结论均可通过冻结快照与评测报告公开核验。

---

## 核心量化结论（30 秒速览）

- **工具链带来高度显著的正向净增益（且更快、更便宜）**：在未拆封 30 题 `Holdout-v2` 同模型单变量对照下，挂工具使严审交付分由 `43.3%` 跃升至 **`86.7%`**（**`+43.3 pp`**, McNemar `p = 0.00235`），均耗时反降 **`17.7%`**（`6.7s → 5.5s`）、思考 Token 暴降 **`70.9%`**、每道严审通过题成本反降 **`19.9%`**。
- **撕开“Tier 1 vs Tier 2 剪刀差”**：3B 激活开源 MoE（`qwen4-35b-a3b`）在纯自动 Tier 1 客观判分高达 **`96.7%`**，但引入 Tier 2 过程忠实度审阅后爆发 8 例结构/规则幻觉（MolReHallu），严审分骤降 **`30.0 pp`** 至 `70.0%`。
- **实证纯文本异构裁判的“Tier 1 遮蔽效应”与榜单翻转**：在 120 条人工盲审金标准上，纯文本跨家族裁判表面端到端 `κ = 0.704`，但剔除 Tier 1 自动否决后纯 Tier 2 `κ` 骤降至 **`0.387`**（`FPR = 72.2%`, `process_fabrication` 召回率仅 **`22.7%`**），直接将人工第 3 的 3B 小模型虚抬 `+20.0 pp` 导致榜单翻转。
- **Tool-Augmented Verifier 破局并反超首轮人工盲审**：为异构裁判挂载 5 个只读确定性 RDKit/PubChem 校验工具（零 `eval/exec`、独立快照、隔离落盘防裁判污染）后，120 题纯 Tier 2 `κ` 由 `0.387` 跃升至 **`0.705`**（端到端 `κ = 0.833`），`FPR` 由 `72.2%` 压半至 **`33.3%`**，`process_fabrication` 召回率翻倍至 **`54.5%`**，**100% 恢复人工金标准排名**；人工复核全部 2 例 `FN` 均为首轮人工漏检的真实缺陷（**真实误杀率 `0.0%`**）。

---

## 核心实验结果

### 1. v0.7 多模型横评主表（`Holdout-v2` 30 题 · 冻结 PubChem 快照 · 平衡拉丁方轮换 · 均锁 `high` 档）

> 全部 4 组 120 题次同日完成（0 报错、0 截断），共享冻结契约 `G3 (TOOLS_V2 + SYSTEM_PROMPT_V3)`，并经全量 120 条 Tier 2 人工过程忠实度盲审。完整数据与 Badcase 见 [`EVAL_REPORT_v0.7_holdout_v2_multimodel.md`](benchmark/EVAL_REPORT_v0.7_holdout_v2_multimodel.md)。

| 模型配置 | Tier 1 工具匹配 | Tier 1 客观事实 | 宽松化学分 `loose` | **严审交付分 `strict` (95% CI)** | 剪刀差 (`loose−strict`) | 均耗时 | 每过题成本（元） | 四层归因主画像 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `deepseek_no_tool`（无工具主对照） | N/A | 17/30 (56.7%) | 17/30 (56.7%) | **13/30 (43.3%, 27.4%–60.8%)** | 13.3 pp | 6,715 ms | 闲 0.0125 / 忙 0.0250 | 缺计算/检索能力 + 3 例虚构工具越界 |
| `deepseek_g3`（V4.1-Flash 开源 MoE） | 27/30 (90.0%) | **30/30 (100%)** | 29/30 (96.7%) | **26/30 (86.7%, 70.3%–94.7%)** | **10.0 pp** | **5,524 ms** | 闲 0.0100 / 忙 0.0200 | **过程最稳**（Tier 2 仅 1 错），短板在 3 题过调用 |
| `glm53_g3`（GLM-5.3-Flash 开源 MoE） | **30/30 (100%)** | **30/30 (100%)** | **30/30 (100%)** | **25/30 (83.3%, 66.4%–92.7%)** | 16.7 pp | 12,785 ms | 0.0061 | **路由零失误**（30/30），5 错全在过程编造 |
| `qwen4_g3`（Qwen4-35B-A3B 开源 MoE） | 29/30 (96.7%) | **30/30 (100%)** | **30/30 (100%)** | **21/30 (70.0%, 52.1%–83.3%)** | **30.0 pp** | 7,508 ms | **0.0046** | **3B 激活幻觉断层**：8 例自由解释段 MolReHallu |

> **统计边界声明**：`deepseek_no_tool` → `deepseek_g3` 严审净增 `+43.3 pp`（`+15 / -2`, McNemar 双侧 `p = 0.00235`）高度显著；单轮 `N = 30` 下三家工具模型两两总分差未达 `p < 0.05`，但失分机制呈现清晰正交分化。

### 2. v0.8 → v0.9 异构裁判演进表（120 条 `Holdout-v2` 人工金标准 · 100% 跨家族零自评）

> 对比纯文本异构裁判（v0.8 `judge_v1.1`）与 5 工具增强型异构裁判（v0.9 `judge_v2.1` 优选跨家族路由：`DS → GLM+Qwen`, `GLM → DS×2`）。完整实验见 [`EVAL_REPORT_v0.8_tier3_judge_calibration.md`](benchmark/EVAL_REPORT_v0.8_tier3_judge_calibration.md) 与 [`EVAL_REPORT_v0.9_tool_augmented_judge.md`](benchmark/EVAL_REPORT_v0.9_tool_augmented_judge.md)。

| 校准维度（120 题全量） | v0.8 纯文本异构裁判 (`v1.1`, `N=118`) | **v0.9 工具增强型裁判 (`v2.1`, `N=120`)** | 演进幅度 |
| :--- | :---: | :---: | :---: |
| **JSON 解析成功率** | 118/120 (98.3%) | **120/120 (100%)** | 清零 `parse_error` |
| **端到端系统级 `strict` `κ` / 一致率** | `0.7042` / 89.0% | **`0.8330` / 93.3%** | **`+0.1288`** |
| **纯 Tier 2 决策子集 `strict` `κ` / `FPR`** | `0.3873` / `72.2%` | **`0.7049` / `33.3%`** | **`+0.3176` / `FPR -38.9 pp`** |
| **`process_fabrication` 召回率 `R` / `F1`** | `22.7%` / `0.333` | **`54.5%` / `0.600`** | **`R` 翻倍+ (`+31.8 pp`)** |
| **`high_hazard_omission` / `out_of_bounds` `R`** | `0.0%` / `100%` | **`100%` / `100%`** | 高危漏报全捕获 |
| **模型榜单排序**（人工：`DS 86.7 > GLM 83.3 > Qwen 70.0`） | **榜单翻转**：`GLM 93.3 > Qwen 90.0 ≈ DS 89.7` | **100% 恢复**：`DS 86.7 > GLM 83.3 > Qwen 76.7` | 彻底治愈排名失真 |
| **真实误杀率（人工复核全部 `FN`）** | `0.0%` | **`0.0%`（反超揪出 2 例人工首审漏检真缺陷）** | 零冤枉且补齐盲区 |

---

## 系统架构与三层确定性评测闭环

```mermaid
flowchart LR
    Q["评测题面<br/>(物理题/答分离 · 0 IK14 泄漏)"] --> A["ChemAgent 主循环<br/>(G3 契约 · 不可变 ModelProfile · 熔断护栏)"]
    A <--> T["8 个化学工具<br/>(RDKit 本地计算 + PubChem 快照回放)"]
    A --> L["结构化轨迹落盘<br/>(steps · usage · reasoning_config)"]
    L --> T1["Tier 1 确定性硬判<br/>(工具黑白名单 · 单向否决 · Mode B 客观事实)"]
    T1 --> T2["Tier 2 过程忠实度审阅<br/>(人工盲审金标准 / 4 类硬门禁)"]
    T1 --> T3["Tier 3 Tool-Augmented Verifier<br/>(100% 跨家族盲审 · 脱敏输入)"]
    T3 <--> VT["5 个只读校验工具<br/>(RDKit/SMARTS/PubChem 独立快照)<br/>caller=judge_verifier 隔离防污染"]
    T2 --> R["双分制与统计报告<br/>(Wilson CI · McNemar · Cohen κ · Rogan-Gladen)"]
    T3 --> R
```

### 关键工程与化学领域防线

1. **8 个 Agent 工具**（[`src/chem_agent/tools.py`](src/chem_agent/tools.py)）：
   - `check_smiles` / `calc_mol_props` / `name_to_smiles` / `calc_tanimoto_similarity` / `calc_reaction_yield` / `calc_qed` / `check_pains` / `get_ghs_safety`。
   - **化学口径铁律**：盐型/多组分分子**不静默剥盐**（原样全片段计算并显式返回 `is_salt_or_mixture` 与 `warning`）；明确标注 `Crippen MolLogP (RDKit)` 与 `tautomer_standardized: False`；GHS 四态严格同构并返回全源最严高危与 `record_name` 防串库；查无记录放行诚实 `null`，严禁逼迫编造。
2. **5 个裁判侧只读校验原语**（[`src/chem_agent/judge_tools.py`](src/chem_agent/judge_tools.py)）：
   - `verify_inspect_molecule`（分子式、元素计数、SymmSSSR 环元数、真手性中心数、20 类官能团 SMARTS、物性/QED/PAINS）、`verify_compare_smiles`（IK27/IK14 等价核验）、`verify_substructure_smarts`（任意 SMARTS 证伪）、`verify_pubchem_record`（官方 CID/IUPAC/InChIKey 核验）、`verify_ghs_classification`。
   - **防污染与安全边界**：零 `eval`/`exec`/`sympify`；裁判工具调用仅落盘至隔离字段 `judge_tool_steps`（`caller="judge_verifier"`），绝不回填被测 `steps`；使用独立裁判 PubChem 快照与原子写盘。
3. **72 题防泄漏评测集**（[`benchmark/QUOTA.md`](benchmark/QUOTA.md) · [`benchmark/RUBRIC.md`](benchmark/RUBRIC.md)）：
   - `Dev`（25 题：日常调优与 2×2 正交消融）+ `Holdout-v1`（17 题：v0.5 基线与 v0.6 回归复测）+ `Holdout-v2`（30 题：覆盖全 9 类与 Mode B 真值契约，用于固定多模型横评与裁判校准）。
   - `tests/test_benchmark_integrity.py` 自动守护全库 ID 唯一、Holdout 题/答隔离、空 InChI 占位键 `MOSFIJXAXDLOML` 黑名单、`Holdout-v2` 对全部前序题/Schema/单测分子 **0 `InChIKey-14` 重合**与最近邻 Tanimoto `≤ 0.3750`。

---

## Streamlit 网页 Demo 预览

无需配置任何 API Key 即可启动「工具直测」工作台；配置 `.env` 后可切换「智能问答」体验多步工具调用与结构化轨迹卡片。

| 离线分子体检与盐型不静默剥盐预警（阿司匹林钠盐） | 互变异构相似度差异与口径显式披露（4-甲基咪唑） |
| :---: | :---: |
| ![ChemAgent Workbench](docs/assets/demo_workbench.png) | ![ChemAgent Tautomer Similarity](docs/assets/demo_tautomer.png) |

---

## 快速开始（3 行复现）

> 环境要求：Python `>= 3.12` 与 [`uv`](https://docs.astral.sh/uv/)。

```powershell
# 1. 安装依赖并运行全量离线回归（131 passed，零 API Key、零外网请求）
uv sync
uv run pytest

# 2. 启动 Streamlit 网页工作台（默认进入离线「工具直测」模式，无需 API Key）
uv run streamlit run app.py
```

如需体验在线多步问答或复现评测脚本（按需消耗外部 API 额度，所有批量脚本默认先 `--dry-run` 预检）：

```powershell
# 复制环境变量模板并填入 DEEPSEEK_API_KEY（及可选的 QWEN / GLM API Key）
Copy-Item .env.example .env

# 预检 Holdout-v2 30 题横评配置与冻结快照（不发 API 请求）
uv run python scripts/run_holdout_v2_benchmark.py --dry-run

# 预检 Tool-Augmented Verifier 裁判校准配置（不发 API 请求）
uv run python scripts/run_judge_calibration.py --enable-verifier-tools --dry-run
```

---

## 目录结构与评测报告索引

```text
chem-agent/
├── app.py                              # Streamlit 双模式网页 Demo（离线工具台 + 在线多步问答）
├── src/chem_agent/
│   ├── tools.py                        # 8 个化学工具 + PubChem 录制/回放快照与线程安全原子落盘
│   ├── agent.py                        # 多步工具循环（G3 契约）、No-Tool 对照与重试熔断护栏
│   ├── models.py                       # 深不可变 ModelProfile（DeepSeek / Qwen / GLM 思考档位与计费）
│   ├── eval_metrics.py                 # rubric_v1.0 双分制、单向否决、四层归因、Wilson CI / McNemar / κ
│   ├── judge_tools.py                  # 5 个裁判侧只读确定性 RDKit/PubChem 校验原语
│   └── judge.py                        # 跨家族盲审裁判（v1.1 纯文本 & v2.1 Tool-Augmented Verifier）
├── scripts/                            # 批量评测、快照录制与裁判校准入口（均支持 --dry-run）
├── benchmark/
│   ├── RUBRIC.md / QUOTA.md            # 评分细则 v1.0 与题库配额/防泄漏规范
│   ├── chem_bench_*.jsonl              # 72 题评测集（Dev 25 + Holdout-v1 17 + Holdout-v2 30）
│   ├── snapshots/                      # 冻结 PubChem 快照、独立裁判快照与 Mock 故障注入快照
│   └── EVAL_REPORT_v0.*.md             # v0.2 – v0.9 全套量化评测与消融报告
├── tests/                              # 131 条全离线自动化测试与题库防泄漏门禁
└── CHANGELOG.md                        # v0.1 – v0.9 完整迭代日志
```

- **代表性评测报告**：
  - [v0.6 · 25 题 Dev 2×2 正交单变量消融（顺位预热 `-26%` 与 G3 冻结）](benchmark/EVAL_REPORT_v0.6_dev_2x2_ablation.md)
  - [v0.7 · 30 题 `Holdout-v2` 多模型横评（工具增益 `+43.3 pp` 与 MolReHallu 剪刀差）](benchmark/EVAL_REPORT_v0.7_holdout_v2_multimodel.md)
  - [v0.8 · Tier 3 异构裁判双口径校准（Tier 1 遮蔽效应与榜单翻转）](benchmark/EVAL_REPORT_v0.8_tier3_judge_calibration.md)
  - [v0.9 · Tool-Augmented Verifier 120 题全量校准（纯 Tier 2 `κ 0.387 → 0.705`）](benchmark/EVAL_REPORT_v0.9_tool_augmented_judge.md)

---

## License

本项目采用 [MIT License](LICENSE) 开源。
