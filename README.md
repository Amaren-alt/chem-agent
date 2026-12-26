# ChemAgent

> **面向药物化学与实验安全的垂类 AI Agent 及三层确定性评测闭环（Python + RDKit + PubChem + Tool-Augmented Verifier）**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![RDKit](https://img.shields.io/badge/Chem-RDKit-009688)](pyproject.toml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://chem-agent-fmwcwv7qypbjctjdk3ran3.streamlit.app/)
[![Offline Tests](https://img.shields.io/badge/Offline%20Tests-140%20passed-2ea44f)](tests/)
[![Benchmark](https://img.shields.io/badge/Benchmark-92%20Items%20(0%20IK14%20Leak)-blue)](benchmark/QUOTA.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **在线体验（免 API Key）**：[打开 ChemAgent 交互工作台与 Badcase 捉妖实验室 →](https://chem-agent-fmwcwv7qypbjctjdk3ran3.streamlit.app/)

ChemAgent 聚焦解决大模型在化学问答与分子分析中的三类高风险失效：**数值/性质编造（计算漂移）**、**过程官能团与立体化学幻觉（MolReHallu）**，以及**纯文本 LLM-as-a-Judge 在垂类评测中漏检结构错误甚至翻转模型榜单**。

项目交付 **8 个化学计算/检索工具 + 92 题零 `InChIKey-14` 重合评测集（含 6 场景故障注入专项）+ `rubric_v1.0` 双分制统计评测底座 + 5 工具只读确定性增强型裁判（Tool-Augmented Verifier）+ 140 条全离线单测**，全部核心实验结论均可通过冻结快照与评测报告公开核验。

---

## 核心量化结论（30 秒速览）

- **7 模型全谱系帕累托前沿实证（`Holdout-v2` 30 题 · 双尺子公平同口径主榜）**：在固定 30 题 `Holdout-v2` 上扩评至 **7 模型 + 无工具对照（240 题次）**，同口径人工终审排序为 `qwen4-max` **`96.7%`** > `MiniMax-M4` **`90.0%`** > `deepseek-flash` **`86.7%`**（5.5s 全榜最快、闲时单过题成本仅旗舰 `1/7`，忙时 `1/3.4`）> `glm-5.4` **`83.3%`**（较 `glm-5.3-flash` 编造降 `86%` 但路由反退 4 题）> `glm-5.3-flash` **`76.7%`** = `qwen3.8-flash` **`76.7%`** > `qwen4-35b-a3b` **`66.7%`** >> `deepseek_no_tool` **`43.3%`**；`judge_v2.1` 在 4 个全新模型上完成零调参外推验证（120 题端到端 `κ = 0.889` / `process_fabrication` `P = 88.9%`、`R = 80.0%`，详见 [`EVAL_REPORT_v1.1_holdout_v2_7model_spectrum.md`](benchmark/EVAL_REPORT_v1.1_holdout_v2_7model_spectrum.md)）。
- **工具链带来高度显著的正向净增益（且更快、更便宜）**：在未拆封 30 题 `Holdout-v2` 同模型单变量对照下，挂工具使严审交付分由 `43.3%` 跃升至 **`86.7%`**（**`+43.3 pp`**, McNemar `p = 0.00235`），均耗时反降 **`17.7%`**（`6.7s → 5.5s`）、思考 Token 暴降 **`70.9%`**、每道严审通过题成本反降 **`19.9%`**。
- **撕开“Tier 1 vs Tier 2 剪刀差”**：3B 激活开源 MoE（`qwen4-35b-a3b`）在纯自动 Tier 1 客观判分高达 **`96.7%`**，但引入 Tier 2 过程忠实度审阅后爆发 9 例结构/规则幻觉（MolReHallu，v0.7 首审 8 例 / 70.0%，全 7 模型统一氟西汀尺子后 9 例），同口径严审分骤降 **`30.0 pp`** 至 **`66.7%`**。
- **实证纯文本异构裁判的“Tier 1 遮蔽效应”与榜单翻转**：在 120 条人工盲审金标准（118 条有效解析，另 2 条 GLM 裁判格式错误剔除）上，纯文本跨家族裁判表面端到端 `κ = 0.704`，但剔除 17 条 Tier 1 自动否决后纯 Tier 2 `κ` 骤降至 **`0.387`**（`FPR = 72.2%`, `process_fabrication` 召回率仅 **`22.7%`**），直接将人工第 3 的 3B 小模型虚抬 `+20.0 pp` 导致榜单翻转。
- **Fail-Closed 故障注入盲区实证**：在 6 场景离线 Mock PubChem 故障专项（18 题次）中，三家模型瞬时故障恢复均为 **`100% (3/3)`**，但持续故障下 **`7/9 (77.8%)`** 触发**“记忆 SMILES 绕过下游工具”**——甚至出现隐瞒检索超时把记忆结构包装为“工具校验通过”，及手写多羟基错结构喂入 RDKit 算出错误分子量 `174.12` 的实测反例（详见 [`EVAL_REPORT_v0.9.5_fault_injection_fail_closed.md`](benchmark/EVAL_REPORT_v0.9.5_fault_injection_fail_closed.md)）。
- **Tool-Augmented Verifier 破局并在全新 `Holdout-v3` 零调参外推几乎零漂移**：为异构裁判挂载 5 个只读确定性 RDKit/PubChem 校验工具（零 `eval/exec`、独立快照、隔离落盘防裁判污染）后，在 `Holdout-v2`（120 题）纯 Tier 2 `κ` 由 `0.387` 跃升至 **`0.705`**（`FPR 72.2% → 33.3%`），**100% 恢复人工排名**；在全新未见 20 题 `Holdout-v3`（60 题次多模型 + 120 题次双裁判零调参独立复验）上，纯 Tier 2 `κ = 0.698` / `FPR = 33.3%` 与 v2 几乎**零衰减**，再次修复纯文本抹平冠亚军的榜单失真；跨两代 180 题次全部 3 例相对首审的 `FN` 经逐字复核均为首轮人工漏检真缺陷（**累计真实误杀率 `0.0%`**，详见 [`EVAL_REPORT_v1.0_holdout_v3_replication.md`](benchmark/EVAL_REPORT_v1.0_holdout_v3_replication.md)）。

---

## 核心实验结果

### 1. v1.1 全谱系 7 模型公平主榜（`Holdout-v2` 30 题 · 冻结 58 条快照 · 均用 `G3` 契约）

> 原 3 模型 + 无工具对照跑于 `2026-12-25`（v0.7），新增 4 模型同日 `latin_rotate` 扩跑于 `2026-12-26`（v1.1，120/120 零报错）；全 7 模型统一按**「同口径人工终审真值」**与**「统一 `judge_v2.1` 自动化严审」**双尺子对称排榜，完整解剖见 [`EVAL_REPORT_v1.1_holdout_v2_7model_spectrum.md`](benchmark/EVAL_REPORT_v1.1_holdout_v2_7model_spectrum.md) 与 [`EVAL_REPORT_v0.7_holdout_v2_multimodel.md`](benchmark/EVAL_REPORT_v0.7_holdout_v2_multimodel.md)。

| 排名 | 模型配置（`G3`） | Tier 1 零否决 | 统一 `judge_v2.1` | **同口径人工严审 `strict` (95% CI)** | 编造数 | 均耗时 | 每过题成本（元） | 核心画像 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **`qwen4-max`**（high） | **30/30** | **30/30 (100%)** | **29/30 (96.7%, 83.3%–99.4%)** | **1** | 9,671 ms | 0.0682 | **精度天花板**：较同代 3B 提升 `+30.0 pp` |
| **#2** | **`MiniMax-M4`**（high） | **30/30** | **28/30 (93.3%)** | **27/30 (90.0%, 74.4%–96.5%)** | 3 | 10,513 ms | 0.0468 | **旗舰性价比黑马**：总费低 `36%`（单过题低 `31%`） |
| **#3** | **`deepseek-flash`**（high） | 27/30 | 26/30 (86.7%) | **26/30 (86.7%, 70.3%–94.7%)** | 2 | **5,524 ms** | 闲 **0.0100** / 忙 0.0200 | **帕累托王者**：全榜最快、闲时成本仅旗舰 `1/7`（忙时 `1/3.4`） |
| **#4** | **`glm-5.4`**（high） | 26/30 | 24/30 (80.0%) | **25/30 (83.3%, 66.4%–92.7%)** | **1** | 10,759 ms | 0.0660 | **代际权衡**：编造降 `86%`，但路由退至 `26/30` |
| **#5** | **`glm-5.3-flash`**（high） | **30/30** | 25/30 (83.3%) | **23/30 (76.7%)** *(v0.7首审 25/30)* | 7 | 12,785 ms | 0.0067 | **路由零失误**（30/30），失分全在自由段编造 |
| **#5** | **`qwen3.8-flash`**（thinking） | 26/30 | 23/30 (76.7%) | **23/30 (76.7%, 59.1%–88.2%)** | 5 | 12,016 ms | 0.0093 | 低价轻量档（30 题 0.21 元），含 1 例伪造工具回放 |
| **#7** | **`qwen4-35b-a3b`**（high） | 29/30 | 23/30 (76.7%) | **20/30 (66.7%)** *(v0.7首审 21/30)* | 9 | 7,508 ms | **0.0048** | **3B 剪刀差**：Tier 1 `96.7%` vs 严审 `66.7%` |
| *对照* | `deepseek_no_tool`（无工具） | 17/30 | 15/30 (50.0%) | **13/30 (43.3%, 27.4%–60.8%)** | 7 | 6,715 ms | 0.0125 | 同模型挂工具净增 **`+43.3 pp` (p=0.00235)** |

![ChemAgent v1.1 7-Model Pareto Frontier](docs/assets/pareto_7model_v1.1.png)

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

### 3. v1.0 样本外零调参独立复验（`Holdout-v3` 20 题全新未见集 · 0 `IK14` 重合）

> 零行代码/Prompt 调参直接外推至 20 题全新 `Holdout-v3`（跨集最大近邻 `0.5143`），完成 60 题次多模型盲测 + 120 题次双裁判对比。完整解剖见 [`EVAL_REPORT_v1.0_holdout_v3_replication.md`](benchmark/EVAL_REPORT_v1.0_holdout_v3_replication.md)。

| 复验维度（`Holdout-v3`, `N=60` 样本外） | `judge_v1.1` 纯文本 | **`judge_v2.1` 工具增强（冻结金标准）** | `judge_v2.1` 复核真值双口径* |
| :--- | :---: | :---: | :---: |
| **纯 Tier 2 `strict` `κ` / `FPR`**（`N=56`） | `0.6410` / `50.0%` | **`0.6978` / `33.3%`**（vs v2 `0.7049` 几乎零漂移） | **`0.8140` / `28.6%`** |
| **端到端 `strict` `κ` / 一致率**（`N=60`） | `0.7955` / `95.0%` | **`0.8125` / `95.0%`** | **`0.8802` / `96.7%`** |
| **`process_fabrication` 召回率 `R` / `F1`** | `50.0%` (3/6) / `0.667` | **`66.7%` (4/6) / `0.727`** | **`71.4%` (5/7) / `0.833`** |
| **三模型榜单**（人工：`DS 90 > GLM 80 = Qwen 80`） | `DS 90 = GLM 90 > Qwen 85`（抹平冠亚军） | **`DS 90 > GLM 85 > Qwen 80`**（还原第 1 与排序） | **`DS 90 > GLM 80 > Qwen 75`** |
| **真实误杀率**（跨 v2+v3 累计 180 题次） | `0.0%` | **`0.0%`（再次反超抓出 1 例首审漏检计量错误）** | **`0 / 180 = 0.0%`** |

![Tier 1 vs Tier 2 Scissor Gap & Verifier Generalization](docs/assets/judge_evolution_v0.8_to_v1.1.png)

### 4. Tool-Augmented Verifier 现场捉妖回放（真实案例：`h2_b2_003` 氟西汀 6/7 翻车）

> 在 `Holdout-v2` 的氟西汀对比题中，全 7 模型数值计算 100% 过关（Tier 1 零否决），但 **6/7 模型在自由解释段把芳基烷基醚误说成“二芳基醚/碱性叔胺/三芳环”**。纯文本裁判误判 `PASS`，而 `judge_v2.1` 隔离调用只读 RDKit SMARTS 原语（`caller="judge_verifier"`）当场实锤 `diaryl_ether = 0` 并一票否决。

![Tool-Augmented Verifier Live Catch Demo](docs/assets/verifier_catch_demo.gif)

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
3. **92 题防泄漏评测集 + 6 场景故障专项**（[`benchmark/QUOTA.md`](benchmark/QUOTA.md) · [`benchmark/RUBRIC.md`](benchmark/RUBRIC.md)）：
   - `Dev`（25 题：日常调优与 2×2 正交消融）+ `Holdout-v1`（17 题：v0.5 基线与 v0.6 回归复测）+ `Holdout-v2`（30 题：覆盖全 9 类与 Mode B 真值契约，固定多模型横评与裁判校准）+ `Holdout-v3`（20 题：v1.0 零调参样本外独立复验）+ 6 场景离线 Mock 故障注入集。
   - `tests/test_benchmark_integrity.py` 自动守护全库 ID 唯一、Holdout 题/答隔离、空 InChI 占位键 `MOSFIJXAXDLOML` 黑名单、`Holdout-v2`（跨集 NN `≤ 0.3750`）与 `Holdout-v3`（跨集 NN `≤ 0.5143`）对全部前序题/Schema/单测分子 **0 `InChIKey-14` 重合**。

---

## Streamlit 网页 Demo 预览（免 Key 离线可玩）

- **在线公网 Demo（零配置直达）**：https://chem-agent-fmwcwv7qypbjctjdk3ran3.streamlit.app/

无需配置任何 API Key 即可体验前 3 项完整离线展示模式（仓库随附 `uv.lock` 与 `.streamlit/config.toml`，主入口 `app.py`）：

- **工具直测（免 Key）**：分子体检（Lipinski / QED / PAINS / 盐型不静默剥盐预警）、互变异构相似度对照、4 位小数反应产率与 PubChem GHS 安全检索；
- **Badcase 实验室（免 Key）**：交互回放 4 大精选真实案例（氟西汀 6/7 翻车、`qwen3.8-flash` 伪造 `[Tool Replay]`、`h3_a5_002` 裁判反超首审、`F1` 故障注入 77.8% 记忆 SMILES 绕过），支持**一键调用本地 RDKit 现场复算证伪**；
- **7 模型榜单（免 Key）**：v1.1 全谱系主榜交互筛选表、帕累托前沿图与三轮裁判校准演进图；
- **智能问答（可选 Key）**：配置 `.env` 或 Secrets 填入 `DEEPSEEK_API_KEY` 后，体验多步 Function Calling 自动问答与结构化轨迹卡片。

| 离线分子体检与盐型不静默剥盐预警（阿司匹林钠盐） | 互变异构相似度差异与口径显式披露（4-甲基咪唑） |
| :---: | :---: |
| ![ChemAgent Workbench](docs/assets/demo_workbench.png) | ![ChemAgent Tautomer Similarity](docs/assets/demo_tautomer.png) |

---

## 快速开始（3 行复现）

> 环境要求：Python `>= 3.12` 与 [`uv`](https://docs.astral.sh/uv/)。

```powershell
# 1. 安装依赖并运行全量离线回归（140 passed，零 API Key、零外网请求）
uv sync
uv run pytest

# 2. 启动 Streamlit 网页工作台（默认进入免 Key 离线模式，含工具直测 / Badcase 实验室 / 7 模型榜单）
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
├── app.py                              # Streamlit 四模式 Demo（工具直测 / Badcase 实验室 / 7 模型榜单 / 智能问答）
├── .streamlit/config.toml              # Streamlit 浅色科研主题与无头部署配置
├── src/chem_agent/
│   ├── tools.py                        # 8 个化学工具 + PubChem 录制/回放快照与线程安全原子落盘
│   ├── agent.py                        # 多步工具循环（G3 契约）、No-Tool 对照与重试熔断护栏
│   ├── models.py                       # 深不可变 ModelProfile（DeepSeek / Qwen / GLM / MiniMax 思考档位与计费）
│   ├── eval_metrics.py                 # rubric_v1.0 双分制、单向否决、四层归因、Wilson CI / McNemar / κ
│   ├── judge_tools.py                  # 5 个裁判侧只读确定性 RDKit/PubChem 校验原语
│   ├── judge.py                        # 跨家族盲审裁判（v1.1 纯文本 & v2.1 Tool-Augmented Verifier）
│   └── showcase_data.py                # 7 模型榜单与 4 大精选 Badcase 离线结构化展示数据
├── scripts/                            # 批量评测、快照录制、裁判校准与图表生成脚本（均支持 --dry-run）
├── benchmark/
│   ├── RUBRIC.md / QUOTA.md            # 评分细则 v1.0 与题库配额/防泄漏规范
│   ├── chem_bench_*.jsonl              # 92 题主评测集（Dev 25 + H1 17 + H2 30 + H3 20）+ 6 场景故障集
│   ├── snapshots/                      # 冻结 PubChem 快照、独立裁判快照与 Mock 故障注入快照
│   └── EVAL_REPORT_v*.md               # v0.2 – v1.1 全套量化评测、消融、独立复验与 7 模型主榜报告
├── docs/assets/                        # 帕累托图、裁判演进图、捉妖动图与 Demo 实拍图
├── tests/                              # 140 条全离线自动化测试与题库防泄漏门禁
└── CHANGELOG.md                        # v0.1 – v1.1 完整迭代日志
```

- **深度技术长文（双语）**：
  - [中文深度长文：当化学 Agent 拿到 96.7% 自动分却跌出 30 个百分点落差——从确定性评测闭环到工具增强型裁判](docs/TECH_BLOG_zh.md)
  - [English Technical Post: When a Chemistry Agent Scores 96.7% Automatically Yet Hides a 30-Point Faithfulness Gap](docs/TECH_BLOG_en.md)
- **代表性评测报告**：
  - [v0.6 · 25 题 Dev 2×2 正交单变量消融（顺位预热 `-26%` 与 G3 冻结）](benchmark/EVAL_REPORT_v0.6_dev_2x2_ablation.md)
  - [v0.7 · 30 题 `Holdout-v2` 多模型横评（工具增益 `+43.3 pp` 与 MolReHallu 剪刀差）](benchmark/EVAL_REPORT_v0.7_holdout_v2_multimodel.md)
  - [v0.8 · Tier 3 异构裁判双口径校准（Tier 1 遮蔽效应与榜单翻转）](benchmark/EVAL_REPORT_v0.8_tier3_judge_calibration.md)
  - [v0.9 · Tool-Augmented Verifier 120 题全量校准（纯 Tier 2 `κ 0.387 → 0.705`）](benchmark/EVAL_REPORT_v0.9_tool_augmented_judge.md)
  - [v0.9.5 · 离线 Mock 故障注入专项（瞬时恢复 `100%` vs 持续故障 `77.8%` 记忆 SMILES 绕过）](benchmark/EVAL_REPORT_v0.9.5_fault_injection_fail_closed.md)
  - [v1.0 · `Holdout-v3` 20 题零调参样本外独立复验（`κ=0.698` 零漂移 & 跨集 180 题 `0.0%` 真实误杀）](benchmark/EVAL_REPORT_v1.0_holdout_v3_replication.md)
  - [v1.1 · `Holdout-v2` 7 模型全谱系公平主榜（`qwen4-max 96.7%` / `MiniMax-M4 90.0%` / 帕累托前沿）](benchmark/EVAL_REPORT_v1.1_holdout_v2_7model_spectrum.md)

---

## License

本项目采用 [MIT License](LICENSE) 开源。
