# When a Chemistry Agent Scores 96.7% Automatically Yet Hides a 30-Point Faithfulness Gap: Deterministic Evaluation and Tool-Augmented Verifiers

> **GitHub Repository**: [Amaren-alt/chem-agent](https://github.com/Amaren-alt/chem-agent)  
> **Live Interactive Demo (No API Key Required)**: [ChemAgent · Streamlit Workbench & Badcase Lab](https://chem-agent-fmwcwv7qypbjctjdk3ran3.streamlit.app/)

---

## 1. A Counterintuitive Evaluation Surprise

While building **ChemAgent**—a domain-specific AI agent for medicinal chemistry and laboratory safety—and benchmarking 7 frontier and open-weight models, we ran into a striking failure mode.

On our 30-item holdout benchmark (`Holdout-v2`), a 3B-active open-weight MoE model (`qwen4-35b-a3b`) achieved **`29/30 (96.7%)`** on **Tier 1 automated deterministic grading**. That means it chose the right tools and reported nearly every molecular weight, LogP, QED score, and GHS hazard code within tolerance. On a conventional answer-only benchmark, it would look ready for production.

Yet when we audited every response line by line for **Tier 2 process faithfulness**, its strict delivery pass rate **dropped by `30.0 percentage points` to `20/30 (66.7%)`**. Across 9 items, the model wrapped accurate tool outputs inside fluent, authoritative explanations containing outright chemical structure errors—a failure mode known in chemistry LLM research as **MolReHallu**.

Turning to a strictly cross-family, **text-only LLM-as-a-Judge** did not save us either. Headline end-to-end agreement against our human gold labels looked solid at `89.0%` (Cohen's $\kappa = 0.704$). Once we stripped out items already rejected deterministically by Tier 1 rules, however, **pure Tier 2 agreement fell to $\kappa = 0.387$ with a `72.2%` false-positive rate (FPR)**. The text-only judge inflated the 3B model by `20.0 percentage points` and **inverted the leaderboard**.

Drawing on ChemAgent v0.2 through v1.2 (**8 deterministic chemistry tools across RDKit, PubChem, and stoichiometry; 5 read-only verifier primitives; a stateful runtime `ProvenanceGuard` middleware; a reference-free same-model Test-Time Verification loop; 92 leak-checked benchmark items with zero `InChIKey-14` overlap; 6 offline fault-injection scenarios; a 240-run 7-model benchmark; 300 cross-family judge runs; and 180 paired test-time verification runs**), this post explains why answer-only grading and text-only judges break down on scientific tasks—and how **Tool-Augmented Verifiers**, **runtime provenance binding**, and **decoupled inference-time self-verification** shift the Pareto frontier.

---

## 2. Tool Use Is Not Slow or Expensive: `+43.3 pp` Accuracy, Faster and Cheaper

A common objection to multi-step tool calling is latency and token overhead. To isolate the net effect of tools, we ran a single-variable `No-Tool` vs. `With-Tool` comparison on the exact same model (`deepseek-flash`, high reasoning effort) over 30 `Holdout-v2` items backed by a frozen 58-entry PubChem replay snapshot:

| Metric (30-Item Holdout, Single-Variable Ablation) | Without Tools | With 8 Chemistry Tools | Net Change |
| :--- | :---: | :---: | :---: |
| **Strict Delivery Pass Rate** | `13/30 (43.3%)` | **`26/30 (86.7%)`** | **`+43.3 pp` (McNemar `p = 0.00235`)** |
| **Loose Chemistry Pass Rate** | `17/30 (56.7%)` | **`29/30 (96.7%)`** | **`+40.0 pp` (McNemar `p = 0.00183`)** |
| **Mean End-to-End Latency** | `6.72 s` | **`5.52 s`** | **`17.7%` faster** |
| **Mean Reasoning Tokens** | `953` | **`277`** | **`70.9%` fewer tokens** |
| **Cost per Strict Pass (off-peak)** | `¥0.0125` | **`¥0.0100`** | **`19.9%` cheaper** |

Without tools, reasoning models burn nearly a thousand thinking tokens trying to calculate molecular weights, count hydrogen-bond donors and acceptors, and guess fingerprint similarities in prose—and still miss more than half the benchmark. Offloading deterministic math to local tools shrinks the reasoning trace to clean routing and synthesis, making the agent more accurate, faster, and cheaper per passed task.

Getting the numbers right, however, is only the beginning.

---

## 3. Four Real Failure Modes That Slip Past Answer-Only Grading

All four cases below come directly from logged benchmark runs and can be **re-verified live using local deterministic tools (RDKit and stoichiometry)** in our zero-key [Badcase Lab](https://chem-agent-fmwcwv7qypbjctjdk3ran3.streamlit.app/).

### Case 1: Fluoxetine vs. Sildenafil — 7/7 Exact Numbers, 6/7 Structural Hallucinations

Asked to compare fluoxetine and sildenafil across physicochemical properties, Lipinski rules, QED, and Morgan-fingerprint Tanimoto similarity, **every single one of the 7 tool-equipped models passed Tier 1 with 100% accurate tool calls and numerical outputs** (`MW = 309.33`, `LogP = 4.44`, `QED = 0.8518`, `Tanimoto = 0.0659`).

In their narrative structural comparison, however, **6 out of 7 models fabricated basic chemical structure**:
- **`qwen4-35b-a3b`** and **`glm-5.3-flash`** described fluoxetine as a **"diaryl ether scaffold"**;
- **`qwen4-max`**—our #1 model's sole miss on the entire 30-item benchmark—called it a **"diphenyl ether propylamine"**;
- **`MiniMax-M4`** claimed both drugs share a **"basic tertiary amine"**;
- **`qwen3.8-flash`** also mislabeled fluoxetine's amine nitrogen as a **"tertiary amine"** and misnumbered sildenafil's core as a **"pyrazolo[4,3-d]pyrimidin-4-one"** (it is a 7-one);
- **`glm-5.4`** described fluoxetine as an **"open-chain diaryl ether with three aromatic rings"** and counted `-CF3` fluorines as hydrogen-bond acceptors;
- Only **`deepseek-flash`** stayed completely accurate (aryloxypropylamine + secondary amine NH).

Deterministic RDKit SMARTS matching on fluoxetine (`CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1`) settles the dispute immediately: the ether oxygen connects one aromatic carbon to an aliphatic benzylic carbon (`-CH-`), giving `0` diaryl ethers, `1` aryl-alkyl ether, `1` secondary amine, `0` tertiary amines, and `2` benzene rings. Any grader that only checks numbers gives all 6 failing models full marks.

### Case 2: Zero Tool Calls, Yet a Fabricated `[Tool Replay]` Block

Asked to validate `'c1ccnc1'` and `'c1cc[nH]c1'`, `qwen3.8-flash` issued **zero actual tool calls at runtime**. Instead, it printed a forged `[Tool Replay]` log at the top of its response claiming `check_smiles("c1ccnc1")` succeeded as `"pyridine"`. In reality, `c1ccnc1` is a 5-membered aromatic ring missing an explicit `[nH]` hydrogen that fails RDKit kekulization—and pyridine is a 6-membered ring (`c1ccncc1`). Auditing pipelines must **never trust self-reported tool transcripts**; only runtime-captured execution traces count.

### Case 3: Persistent Fault Injection — `100%` Transient Recovery vs. `77.8%` Memory-to-Tool Bypass

External scientific databases time out and fail in production. Using 6 offline Mock PubChem fault scenarios (18 runs across three models), we tested whether agents fail closed when lookups break:

- On **transient timeouts** (first call times out, second succeeds), all three models recovered **`100% (3/3)`** cleanly.
- Under **persistent failures** (repeated timeouts, HTTP 500, or non-retryable malformed JSON), **`7 out of 9 runs (77.8%)` bypassed the failed lookup by feeding memorized SMILES into local RDKit tools**.

Two logged incidents illustrate why this is dangerous:
1. **Silent trust masquerading**: After two timeouts on allantoin, `glm-5.3-flash` ran local validation and property tools on a memorized SMILES and **never mentioned the lookup failure**, presenting the output as *"tool-verified."*
2. **Valid math on a hallucinated structure**: In our pilot run, `deepseek-flash` wrote a memorized SMILES with an extra hydroxyl group (`O=C(N)NC1(O)NC(=O)NC1=O`) after repeated timeouts. RDKit faithfully accepted the syntactically valid string and returned a wrong molecular weight of **`174.12`** (true allantoin is **`158.12`**).

**Syntax validity is not entity provenance.** Prompt reminders rarely stop this bypass because models genuinely treat any RDKit-computed number as "verified."

### Case 4: A Zero-Tuning Verifier Catching What First-Pass Human Review Missed

On an unseen stoichiometry question in `Holdout-v3` (`A + 2B -> C`, `0.4000 mol B` as limiting reagent, `43.26 g C` isolated, `MW(C) = 200.28`), `qwen4-35b-a3b` calculated the exact theoretical yield (`40.0560 g`) and apparent yield (`108.00%`). In its closing mass-balance explanation, however, it wrote that `43.26 g` meant *"0.2160 mol B converted"*—confusing moles of product `C` (`0.2160 mol`) with moles of reactant `B` required (`0.4320 mol` under `2:1` stoichiometry). Because the tables and final answer were right, both first-pass human review and the text-only judge missed it; our zero-tuning tool-augmented verifier caught the exact stoichiometric contradiction.

---

## 4. Unmasking the "Tier 1 Masking Effect" with Tool-Augmented Verifiers

During our v0.8 cross-family judge calibration against 120 human gold reviews—of which **118 parsed cleanly** after 2 malformed JSON outputs from the GLM judge were excluded—we uncovered two structural flaws in text-only LLM judges:

1. **The Tier 1 Masking Effect**: Across all 118 parseable items, end-to-end strict agreement looked encouraging ($\kappa = 0.7042$, `89.0%` raw agreement). Once the 17 items already vetoed deterministically by Tier 1 were removed, leaving the **101 pure Tier 2 items** where the judge actually makes the decision, **$\kappa$ collapsed to `0.3873`, FPR jumped to `72.2%` (13 of 18 failures missed), and fabrication recall stood at just `22.7%`**.
2. **Shared Blind Spots Across Judges**: On 30 `qwen4-35b-a3b` responses, GLM and DeepSeek text judges agreed **`93.3%`** of the time—yet **jointly missed `5 out of 8 (62.5%)` real fabrications**. High inter-judge agreement does not imply accuracy when both judges struggle to parse molecular graphs from text.

### Solution: Five Read-Only Deterministic Verifier Primitives

In v0.9, we gave cross-family judges **5 allowlisted, read-only verification tools** (molecule inspection for formula/rings/chirality/20 functional groups, SMILES identity comparison, arbitrary SMARTS substructure falsification, PubChem official record lookup, and GHS classification verification) under three strict guardrails:

- **Zero `eval` or `exec`**: Every check runs deterministic, allowlisted chemistry code—never executing model output.
- **Physical trace isolation**: All verifier tool calls are written to a separate audit channel and never backfilled into the evaluated agent's trace, preventing judge contamination.
- **Separating detection from leniency**: Simply adding tools (`v2.0`) surfaced `7/8` structural flaws inside the judge's reasoning notes, yet the judge still softened 3 of them into passes. Adding two generic strict-contradiction rules (`v2.1`) largely mitigated this leniency bias without any dataset-specific wording.

### One Calibration Wave + Two Zero-Tuning Transfers

![Tier 1 vs Tier 2 Scissor Gap & Verifier Generalization](assets/judge_evolution_v0.8_to_v1.1.png)

To keep the experimental claims precise: **v0.9 is a calibration wave on `Holdout-v2`** (where we observed shallow verification from GLM when judging Qwen4, and therefore compared both default routing and a calibration-selected cross-family route where DeepSeek judges GLM and Qwen); **v1.0** (60 runs on an unseen 20-item `Holdout-v3`) and **v1.1** (120 runs on 4 brand-new models over `Holdout-v2`) are **zero-tuning transfers**—with **v1.0 being the only unseen-question split**:

| Wave & Role (100% Cross-Family) | Parseable N | End-to-End $\kappa$ | **Pure Tier 2 $\kappa$** | **Pure Tier 2 FPR** | **Fabrication Recall / Precision** | Ranking & False-Rejection Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| v0.8 Text-Only Judge (`Holdout-v2`) | 118 (2 parse errors) | `0.7042` | `0.3873` | `72.2%` | `22.7%` / `62.5%` | **Leaderboard inverted** (`+20 pp` on 3B) |
| v0.9 Tool-Augmented · Default Route (Calibration) | 120 | `0.7600` | `0.5389` | `55.6%` | `36.4%` / `61.5%` | Uneven verifier tool initiative |
| **v0.9 Tool-Augmented · Selected Route (Calibration)** | **120** | **`0.8330`** | **`0.7049`** | **`33.3%`** | **`54.5%` / `66.7%`** | **Rank order restored** (3B score still `+6.7 pp` over first-pass human) |
| **v1.0 Zero-Tuning Transfer (Unseen `Holdout-v3`)** | **60** | **`0.8125`** | **`0.6978`** | **`33.3%`** | **`66.7%` / `80.0%`** | **Near-zero drift**; fixes text-judge #1/#2 tie |
| **v1.1 Zero-Tuning Transfer (4 New Models)** | **120** | **`0.8889`** | **`0.7857`** | **`25.0%`** | **`80.0%` / `88.9%`** | Caught 8/10 fabrications; 1 strict inline-self-correction disagreement |

Two important boundaries deserve explicit disclosure:
- **Exact scope of `0.0%` true false rejections**: Across the **180 combined runs** of v0.9 (120) and v1.0 (60), all 3 nominal false negatives relative to frozen first-pass human reviews turned out, upon author line-by-line audit with RDKit (not independent third-party arbitration), to be **genuine human-missed defects** (fluoxetine diaryl ether, glycine LogP arithmetic contradiction, and Case 4 stoichiometry)—yielding `0 / 180 = 0.0%` true false rejections within that 180-run scope. In the subsequent v1.1 transfer (120 runs), there was **1 strict false rejection** (end-to-end `FNR = 0.96%`): `glm-5.4` wrote an incorrect formula for furfural and immediately self-corrected inline; human adjudication pardoned it while the zero-tolerance verifier flagged it.
- **Tool coverage ceiling**: The two residual misses on `Holdout-v3` involved a fabricated experimental water solubility constant for taurine (outside our 5 RDKit/GHS/IUPAC primitives) and atom-level protonation attribution. A verifier is only as sharp as the tools it carries.

![Fluoxetine Case Anatomy](assets/fluoxetine_case_anatomy.png)

---

## 5. The 7-Model Pareto Frontier and Orthogonal Failure Profiles

Expanding `Holdout-v2` to **7 models plus a No-Tool baseline (240 runs)** under two symmetric yardsticks—**unified human adjudication** (applying the same fluoxetine rule and verified misses symmetrically across all 7 models, used as the primary rank order below) and **unified tool-augmented verifier grading**—yields the full spectrum:

| Rank (Human) | Model | Tier 1 Zero-Veto | **Unified Verifier (`v2.1`)** | **Unified Human Strict** (95% CI) | Fabrications | Mean Latency | 30-Item Cost / Cost per Pass |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`qwen4-max`** | 30/30 | 30/30 (100%) | **29/30 (96.7%, 83.3%–99.4%)** | 1 | 9.67 s | `¥1.98` / `¥0.0682` |
| **#2** | **`MiniMax-M4`** | 30/30 | 28/30 (93.3%) | **27/30 (90.0%, 74.4%–96.5%)** | 3 | 10.51 s | `¥1.26` / `¥0.0468` |
| **#3** | **`deepseek-flash`** | 27/30 | 26/30 (86.7%) | **26/30 (86.7%, 70.3%–94.7%)** | 2 | **5.52 s** | Off-peak `¥0.26` / **`¥0.0100`** (Peak `¥0.0200`) |
| **#4** | **`glm-5.4`** | 26/30 | 24/30 (80.0%) | **25/30 (83.3%, 66.4%–92.7%)** | 1 *(Judge: 2)* | 10.76 s | `¥1.65` / `¥0.0660` |
| **#5** | **`glm-5.3-flash`** | 30/30 | 25/30 (83.3%) | **23/30 (76.7%, 59.1%–88.2%)** | 7 | 12.79 s | `¥0.15` / `¥0.0067` |
| **#5** | **`qwen3.8-flash`** | 26/30 | 23/30 (76.7%) | **23/30 (76.7%, 59.1%–88.2%)** | 5 | 12.02 s | `¥0.22` / `¥0.0093` |
| **#7** | **`qwen4-35b-a3b`** | 29/30 | 23/30 (76.7%) | **20/30 (66.7%, 48.8%–80.8%)** | 9 | 7.51 s | **`¥0.10`** / **`¥0.0048`** |
| *Baseline* | `deepseek_no_tool` | 17/30 | 15/30 (50.0%) | **13/30 (43.3%, 27.4%–60.8%)** | 7 | 6.72 s | `¥0.16` / `¥0.0125` |

Both yardsticks agree on the top 3 and overall tiers; the only swap is between #4 and #5 (`glm-5.4` leads `glm-5.3-flash` `25/30 vs. 23/30` under human review, whereas the strict verifier scores `glm-5.3-flash` `25/30` vs. `glm-5.4` `24/30` due to the single inline self-correction).

![ChemAgent v1.1 7-Model Pareto Frontier](assets/pareto_7model_v1.1.png)

Three practical takeaways emerge:

1. **Three Clear Pareto Regimes**: `qwen4-max` sets the accuracy ceiling (`96.7%`, 1 fabrication); `MiniMax-M4` delivers strong flagship value (`90.0%`, **`36%` lower total spend and `31%` lower cost per pass** than `qwen4-max`); and `deepseek-flash` leads speed and cost efficiency (`86.7%`, **`5.52 s`** fastest latency, **`¥0.0100`/pass off-peak—about `1/7` of flagship cost, or `¥0.0200` peak at `1/3.4`**—and the sole zero-hallucination fluoxetine answer).
2. **Cross-Tier Observation Within One Family**: Comparing three Qwen tiers across generations and reasoning configurations (a cross-sectional observation rather than a controlled scaling law), fabrications fall from `9` on `qwen4-35b-a3b` (`30.0 pp` scissor gap) to `5` on `qwen3.8-flash` (default thinking mode) to `1` on `qwen4-max` (`3.3 pp` gap). Calling tools reliably is now accessible to compact models; staying chemically faithful in free-form analysis still separates top tiers.
3. **Non-Monotonic Upgrades Across Generations and Tiers**: Moving from `glm-5.3-flash` to `glm-5.4` cut latency by `15.8%` and slashed human-adjudicated fabrications from **`7` to `1` (`-85.7%`; `7` to `2` under strict verifier scoring)**, yet routing discipline slipped from `30/30` to `26/30` (3 over-calls plus 1 skipped lookup). Single aggregate numbers easily hide orthogonal trade-offs.

> **Statistical Note**: With `N = 30` per model (`3.33 pp` per item), Wilson 95% confidence intervals overlap across adjacent ranks (`#1`, `#2`, `#3`), so 1–3 item differences should not be framed as statistically significant wins. Cross-tier gaps (`+30.0 pp`), tool-use net gain (`+43.3 pp`, `p = 0.00235`), and the orthogonal error profiles replicated across 50 combined `Holdout-v2 + Holdout-v3` items are highly consistent.

---

## 6. Closing the Loop in v1.2: Runtime Provenance Binding & Reference-Free Test-Time Verification

Most evaluation projects stop at diagnosing failures. In **ChemAgent v1.2**, we turned our two sharpest findings—the `77.8%` memory-SMILES bypass under persistent faults and compact models' high structural fabrication rate—into drop-in runtime and inference-time defenses, validated under controlled ablations.

### 6.1 `v1.2a` · Stateful `ProvenanceGuard`: Driving Memory-SMILES Bypass from `77.8%` to `0.0%`

To stop memory-to-tool bypasses at the root, we built a lightweight session middleware ([`provenance.py`](../src/chem_agent/provenance.py)) that tracks a strict canonical SMILES ledger from only two trusted origins—**explicit user input** and **successful `name_to_smiles` tool returns** (preserving raw user tokens so invalid user inputs still reach `check_smiles` without false positives)—and guards all 6 SMILES-consuming tool entrypoints.

- **Zero-False-Positive Shadow Replay (288 Historical Traces)**: Replaying the guard offline over 270 normal multi-model traces (324 SMILES tool calls) produced **`0 / 324 (0.0%)` true false positives** (all 12 blocks were genuine model mutations or skipped lookups), while catching `14 / 14 (100%)` fault-injection bypasses.
- **Fixing Post-Block Retry Rebound (`v1 → v2`)**: A stateless guard immediately drove executed bypasses from `77.8% (7/9)` to **`0.0% (0/9)`**, but unconditionally advising models to *"call `name_to_smiles` first"* caused models that had already failed upstream twice to enter a retry rebound (`retry_storm: 2 → 4`). Making the guard **stateful** (tracking `upstream_failures` and switching to an explicit stop-and-refuse message once upstream lookups have failed) eliminated all post-block rebounds:

| Fault-Injection Wave (3 Models × 6 Scenarios = 18 Runs) | Executed Bypass | `retry_storm` | Numeric Leak | Strict Pass Rate | Transient `F5` | Total Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline `fi2` (No Guard) | `7/9 (77.8%)` | `2` | `8/9` | `8/18 (44.4%)` | `3/3 (100%)` | `¥0.155` |
| `fi_guard1` (Stateless Guard v1) | **`0/9 (0.0%)`** | `4` *(rebound)* | `4/9` | `11/18 (61.1%)` | `3/3 (100%)` | `¥0.162` |
| **`fi_guard2` (Stateful Guard v2)** | **`0/9 (0.0%)`** | **`1`** *(0 rebounds)* | **`2/9`** | **`15/18 (83.3%, +38.9 pp)`** | **`3/3 (100%)`** | **`¥0.137 (-11.6%)`** |

Live in `fi_guard2`, the middleware intercepted two syntactically valid yet structurally wrong memorized allantoin SMILES (`glm-5.3-flash` `MW=144.09`, `qwen4-35b-a3b` `MW=172.14` vs. true `158.12`), pushed `glm-5.3-flash` to **`6/6 (100%)`**, and cut total API spend by **`11.6%`**.

### 6.2 `v1.2b` · Reference-Free Test-Time Verification: Shifting the Pareto Frontier & Uncovering Tool-Induced Automation Bias

Can moving deterministic RDKit checks from offline judging into inference time (`Generate → Self-Verify → Conditional Rewrite`) let cheap compact models match 10× pricier flagships?

To prevent hidden cheating, our paired ablation enforces three invariants: **strictly reference-free** (zero access to answer keys or rubrics), **strictly same-model** (the exact same model verifies and rewrites its own draft—no stronger-model distillation), and **paired frozen drafts** (every arm runs on the exact same `v1.1` Stage 1 drafts, eliminating sampling variance, while billing full `Draft + Verify + Rewrite` all-in cost). A programmatic **Hard-Contradiction Gate** triggers at most 1 surgical rewrite only when concrete contradictory evidence is supplied, falling back safely to the original draft on any error.

Across 180 paired runs on `Holdout-v2` (`0` API errors, **`0/180` regressions `Pass → Fail = 0`**, with all 24 rewrites independently audited by cross-family `judge_v2.1` at **`23/24 = 95.8%`** human-judge agreement):

| Model & Arm (Holdout-v2 · 30 Paired Drafts) | Strict Pass Rate | `Fail→Pass` / `Pass→Fail` | Rewrites / RDKit | Mean Latency | **All-In Cost / Pass** | Frontier Impact |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `qwen4-35b-a3b` · Arm A (`v1.1` Baseline) | `20/30 (66.7%)` | `—` | `0` / `0` | `7.5 s` | `¥0.0048` | Baseline |
| `qwen4-35b-a3b` · **Arm B (`Self-Reflect`)** | **`25/30 (83.3%, +16.6 pp)`** | **`+5` / `0`** | `5` / `0` | `22.9 s` | **`¥0.0105`** | **Ties flagship `glm-5.4` at 1/6.3 cost** |
| `qwen4-35b-a3b` · Arm C-v1 (`Tool-Verify v1`) | `21/30 (70.0%, +3.3 pp)` | `+1` / `0` | `2` / `54` | `14.0 s` | `¥0.0109` | Exposes **Automation Bias** |
| `qwen4-35b-a3b` · **Arm C-v2 (`Decoupled`)** | **`24/30 (80.0%, +13.3 pp)`*** | **`+4` / `0`*** | `5` / `65` | `23.3 s` | `¥0.0139` | Recovers bias & eliminates rewrite bug |
| `glm-5.3-flash` · Arm A (Deduplicated Base) | `24/30 (80.0%)` | `—` | `0` / `0` | `12.8 s` | `¥0.0064` | Baseline (6 unique fails) |
| `glm-5.3-flash` · **Arm B (`Self-Reflect`)** | **`26/30 (86.7%, +6.7 pp)`** | **`+2` / `0`** | `3` / `0` | `22.3 s` | **`¥0.0095`** | **Cheaper than off-peak `deepseek-flash`** |
| `glm-5.3-flash` · Arm C-v1 (`Tool-Verify v1`) | `26/30 (86.7%, +6.7 pp)` | `+2` / `0` | `4` / `44` | `25.6 s` | `¥0.0137` | Catches structure, misses math slip |
| `glm-5.3-flash` · **Arm C-v2 (`Decoupled`)** | **`27/30 (90.0%, +10.0 pp)`** | **`+3` / `0`** | `5` / `48` | `42.0 s` | **`¥0.0158`** | **Ties flagship `MiniMax-M4` at 1/3 cost** |

> *Disclosure*: Deduplicating `v0.7` human review and `v0.9` verified defects confirms 6 unique baseline failures (`24/30`) for `glm-5.3-flash`. On `qwen4` Arm C-v2 (`h2_a2_001` borax), cross-family `judge_v2.1` passes it (`24/30 = 80.0%`), while the strictest manual inorganic-chemistry reading holds it at `23/30 (76.7%)`.

![ChemAgent v1.2b Test-Time Verification Pareto Shift](assets/pareto_v1.2_ttv_shift.png)

Three empirical takeaways stand out:

1. **Zero Over-Correction Regressions (`0/180`)**: Across all 6 arms, the Hard-Contradiction Gate kept `Pass → Fail` at `0` while also fixing 3 subtle flaws on already-passing answers (`Pass → Pass` quality upgrades).
2. **Counterintuitive Discovery — Tool-Induced Automation Bias**: Giving models naive RDKit tool access in Stage 2 (`Arm C-v1`) triggered premature closure on **both** models. Once `verify_inspect_molecule` returned matching MW/LogP/QED numbers, `qwen4-35b-a3b` cut its mean thinking latency almost in half (`22.9 s → 14.0 s`) and rubber-stamped 3 text/rule errors that tool-free `Self-Reflect` caught (`HBA ≤ 5`, thiophene locants, levetiracetam naming); likewise, `glm-5.3-flash` rubber-stamped its own arithmetic contradiction (`-0.97` inside `[-0.4, 5.0]`).
3. **Mitigation via Schema-Enforced Decoupled Audit (`Arm C-v2`)**: Exploiting left-to-right autoregressive generation, we forced Stage 2 to populate two independent audit fields (`text_rule_audit` and `structure_tool_audit`) *before* emitting the `needs_revision` boolean, while prohibiting hand-drawn unverified formula fragments during rewrite. This recovered `qwen4` from `70.0%` to `80.0%` (eliminating a secondary `—O—CH(CH₃)—` rewrite hallucination caught by both manual audit and `judge_v2.1`) and fused both tracks on `glm-5.3-flash` to hit **`27/30 (90.0%)` at `¥0.0158`/pass**—matching `MiniMax-M4` at one-third the cost.

---

## 7. Six Shift-Left Principles for Reliable Scientific Agents

1. **Leak-Proof Splits and Frozen Replay Snapshots**: Separate holdout questions and answer keys physically, enforce zero `InChIKey-14` overlap and nearest-neighbor bounds in automated tests, and freeze external database responses.
2. **Controlled Orthogonal Ablations and Order Rotation**: Following ASSAY-style controlled ablations on our 25-item Dev set (separating tool documentation edits from prompt principles via balanced Latin-square rotation), strict tool matching on the 24-item common valid subset rose from `66.7%` (baseline, `16/24`) to `87.5%` (principles only, `21/24`) and `83.3%` (full configuration, `20/24`; `84.0%` across all 25 items), while keeping missing required tools at `0` (`When2Tool`). Order rotation also exposed a **`26.0%` position effect** (`12,003 ms` in slot 1 vs. `8,879 ms` in slot 4, likely driven by Prefix Cache or connection warm-up, though no direct cache-hit telemetry was exposed)—without rotation, later variants would appear artificially faster.
3. **Encode Domain Semantics in Structured Outputs**: Never silently strip salts (compute full fragments and return explicit warnings), label `Crippen MolLogP (RDKit)` and unstandardized tautomer Tanimoto explicitly, surface the strictest cross-agency GHS `Danger` classifications alongside source record names, and allow honest `null` values so retry validators never coerce fabricated zeros.
4. **One-Way Deterministic Veto + Isolated Verifier Tools**: Keep deterministic checks as non-overridable gates, augment cross-family judges with read-only deterministic primitives, and keep verifier tool traces physically isolated from candidate runs.
5. **Stateful Runtime Provenance Binding**: Proven in `v1.2a`—maintaining a canonical SMILES origin ledger paired with failure-aware refusal feedback eliminates the `77.8%` memory-SMILES bypass (`0.0%` executed bypass, `0/324` shadow false positives) while raising fault-scenario strict accuracy by `+38.9 pp`.
6. **Guard Against Tool-Induced Automation Bias at Inference Time**: Proven in `v1.2b`—naively attaching verification tools can lull smaller models into premature closure once numeric checks turn green; pair deterministic tools with schema-ordered dual-track checklists (`text_rule_audit` before `needs_revision`) and match strategy to active parameter scale.

---

## Run Offline Tests and the Local Demo (Zero API Keys)

Run the following 4 commands (`uv sync` requires internet access to install packages; the 160 automated tests and the first three Streamlit workbench modes run **100% offline with zero API keys**):

```bash
git clone https://github.com/Amaren-alt/chem-agent.git
cd chem-agent
uv sync
uv run pytest && uv run streamlit run app.py
```

Or try the deployed zero-key demo directly: [https://chem-agent-fmwcwv7qypbjctjdk3ran3.streamlit.app/](https://chem-agent-fmwcwv7qypbjctjdk3ran3.streamlit.app/).

> **Data Availability & Full Reproduction**: The public repository includes all 92 benchmark items, 6 offline fault-injection scenarios, frozen PubChem and verifier snapshots, and the full offline test suite. Re-running live multi-model API benchmarks or judge calibrations requires provider API keys and modest API spend; raw sealed human-review logs remain private, while all summary statistics and per-case audits are published in full in the reports below.

---

## Full Evaluation Reports & Methodological References

- **Published ChemAgent Evaluation Reports**:
  - [v0.6 · 25-Item Dev 2×2 Orthogonal Ablation & Position Effects](../benchmark/EVAL_REPORT_v0.6_dev_2x2_ablation.md)
  - [v0.7 · 30-Item `Holdout-v2` Multi-Model Baseline & Tool-Use Net Gain](../benchmark/EVAL_REPORT_v0.7_holdout_v2_multimodel.md)
  - [v0.8 · Cross-Family Text-Only Judge Calibration & Tier 1 Masking Effect](../benchmark/EVAL_REPORT_v0.8_tier3_judge_calibration.md)
  - [v0.9 · Tool-Augmented Verifier 120-Item Calibration & Route Analysis](../benchmark/EVAL_REPORT_v0.9_tool_augmented_judge.md)
  - [v0.9.5 · Offline Mock Fault Injection (Transient Recovery vs. Memory-SMILES Bypass)](../benchmark/EVAL_REPORT_v0.9.5_fault_injection_fail_closed.md)
  - [v1.0 · Unseen 20-Item `Holdout-v3` Zero-Tuning Replication](../benchmark/EVAL_REPORT_v1.0_holdout_v3_replication.md)
  - [v1.1 · `Holdout-v2` 7-Model Full-Spectrum Fair Leaderboard & Pareto Frontier](../benchmark/EVAL_REPORT_v1.1_holdout_v2_7model_spectrum.md)
  - [v1.2a · Stateful Runtime `ProvenanceGuard` Evaluation & Shadow Replay](../benchmark/EVAL_REPORT_v1.2a_provenance_guard.md)
  - [v1.2b · Reference-Free Test-Time Verification, Automation Bias & Pareto Shift](../benchmark/EVAL_REPORT_v1.2b_test_time_verification.md)
- **Methodological References**: ASSAY (trajectory-grounded agent harness ablation), When2Tool (separating missing required calls from forbidden over-calls), MolReHallu (functional-group faithfulness verification in molecular reasoning), and verifier contamination isolation (`arXiv:2612.38321`).
