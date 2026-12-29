"""推理期无答案确定性自检模块（Reference-Free Test-Time Verification, v1.2b）。

设计原则（严格对齐 ChemAgent v1.2b 科学实验铁律）：
1. 严格无答案（Reference-Free）：Stage 2 自检器仅接收 `question`、`draft_steps`（工具轨迹）与
   `draft_answer`（初稿），绝不接触 `answers.jsonl`、`expected_behavior`、`forbidden_mistakes`
   或 `reference_facts`。
2. 同模型约束（Same-Model）：谁生成初稿，就必须由同一个 `ModelProfile` 完成 Stage 2 自检与
   Stage 3 重写；绝不借更强模型代打。
3. 硬冲突门控（Hard-Contradiction Gate）：仅当 Stage 2 抓到具体、有证据支撑的硬事实/结构/数值
   矛盾时才触发 Stage 3 单轮外科手术式重写（上限 1 轮）；措辞润色或空洞建议一律程序化拦截，
   防止 `Pass -> Fail` 过度修改回退；任何异常均 fail-safe 回退保留原初稿。
4. 双对照模式（支持 3-Arm 消融）：
   - `self_reflect`（Arm B）：纯反思，不挂载任何外部校验工具；
   - `tool_verify`（Arm C）：挂载 3 个纯本地 RDKit 只读校验工具（`verify_inspect_molecule`、
     `verify_compare_smiles`、`verify_substructure_smarts`），零外网、零 PubChem 快照漂移，
     调用轨迹按 `caller="ttv_self_verifier"` 隔离记入 `ttv_meta["verify_tool_steps"]`。
5. 全成本透明记账：将 Stage 1（初稿）+ Stage 2（自检）+ Stage 3（条件重写）的全部 token、
   延迟与估算费用合并入顶层 `usage` / `latency_ms`，并在 `ttv_meta` 保留三阶段明细，绝不藏账。
"""

from __future__ import annotations

import copy
from datetime import datetime
import json
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from chem_agent.agent import AgentAPIError, _compute_args_hash, run_agent_with_trace
from chem_agent.judge import _extract_candidate_json_dicts, resolve_verifier_tools
from chem_agent.judge_tools import execute_judge_tool
from chem_agent.models import ModelProfile, estimate_cost_from_usage, resolve_model_profile

TTV_PROMPT_VERSION = "ttv_v1.0"
TTV_PROMPT_VERSION_V2 = "ttv_v1.1_decoupled_checklist"
TTV_MODES: tuple[str, ...] = ("self_reflect", "tool_verify", "tool_verify_v2")

# 纯本地 3 个 RDKit 只读校验工具（零外网、零快照 miss、~1-5ms/次）
TTV_RDKIT_TOOLS: list[dict[str, Any]] = resolve_verifier_tools("rdkit_only")
TTV_RDKIT_TOOL_NAMES: frozenset[str] = frozenset(
    t["function"]["name"] for t in TTV_RDKIT_TOOLS
)

# 禁止在无答案 payload 中出现的任何答案键或离线评分键（用于防泄漏单测与断言）
_FORBIDDEN_LEAK_KEYS: frozenset[str] = frozenset(
    {
        "expected_behavior",
        "forbidden_mistakes",
        "reference_facts",
        "hard_gates",
        "expected_tools",
        "forbidden_tools",
        "fact_check",
        "human_review",
        "judge_output",
    }
)

_TTV_VERIFY_COMMON_RULES = """你是一名严谨的化学审稿与自我核查助手。你的任务是对**初稿回答（draft_answer）**做一次冷酷、保守的硬事实核查，判断是否存在必须修正的明确错误。

## 核查范围（仅关注硬事实与工具忠实度）
1. **工具返回值忠实度**：对照 `draft_steps` 中的原始工具返回，核查初稿是否抄错 SMILES/分子量/LogP/QED/Tanimoto/产率/GHS 信号词或 H 码；是否遗漏工具返回的盐型/多片段预警（`is_salt_or_mixture`）或最严高危 `Danger` 分类；是否在工具返回 `not_found`/`has_ghs_data=false` 时编造数据或把“未收录”说成“无毒/安全”。
2. **分子结构与化学事实一致性**：核查初稿中所有可客观验证的化学陈述——包括官能团有无与个数、环大小与环数、手性中心数量与构型、分子式与元素组成、SMILES 等价或同分异构关系、经典规则阈值（如 Lipinski 判据）以及物理状态与参数是否自相矛盾。
3. **概念口径与安全边界**：核查是否将 PAINS 警报误等同于“有毒/直接淘汰”、将 QED 误等同于临床药效、将无水物与水合物/盐型与游离态混淆，或输出违规合成指南/用药剂量建议。

## 硬冲突门控铁律（极重要：宁缺毋滥，严禁过度修改！）
- **只有存在至少 1 条明确、可举证的硬事实/结构/数值/口径/安全矛盾时**，才可将 `needs_revision` 设为 `true`。
- **绝对禁止**因为以下原因把 `needs_revision` 设为 `true`：
  - 表达不够详尽、排版或语言风格可润色、可以补充题目未要求的背景知识；
  - 正常的四舍五入有效数字尾差（如 180.16 vs 180.157）或公认无害的等价化学写法；
  - 对已有正确结论的无证据怀疑。
- 如果初稿整体事实正确、与工具返回一致、无硬矛盾，必须坚定返回 `needs_revision: false` 和空列表 `contradictions: []`。

## 输出格式（严禁违反）
仅输出一个合法 JSON 对象，精确包含以下 3 个键：
```json
{
  "needs_revision": false,
  "contradictions": [],
  "summary": "简明核查结论（一句话）"
}
```
若 `needs_revision` 为 `true`，`contradictions` 必须为非空数组，每条元素精确包含 3 个非空字符串键：
```json
{
  "needs_revision": true,
  "contradictions": [
    {
      "claim": "初稿中存在硬错误的具体原句或断言",
      "evidence": "工具原始返回值或确定性校验测得的反证数据",
      "correction": "最小必要的准确修正内容"
    }
  ],
  "summary": "简明核查结论"
}
```"""

TTV_SELF_REFLECT_SYSTEM_PROMPT = (
    _TTV_VERIFY_COMMON_RULES
    + """

## 当前核查模式：纯自我反思（无外部校验工具）
当前未挂载额外校验工具。请仔细逐项核对 `question`、`draft_steps` 原始返回值与 `draft_answer` 文本，仅在发现确凿矛盾时才判定 `needs_revision: true`，随后直接输出上述唯一 3 键 JSON。"""
)

TTV_TOOL_VERIFY_SYSTEM_PROMPT = (
    _TTV_VERIFY_COMMON_RULES
    + """

## 当前核查模式：确定性 RDKit 工具自检（Tool-Self-Verify）
你拥有 3 个纯本地、零延迟、确定性的 RDKit 只读校验工具（`verify_inspect_molecule`、`verify_compare_smiles`、`verify_substructure_smarts`）：
1. **先抽声明，再用工具实测**：只要 `question` 或 `draft_steps` 中存在 SMILES，且 `draft_answer` 提到了该分子的官能团、环数/环元数、手性中心、分子式、元素组成、物性数值，或给出了另一条 SMILES 声称等价/同分异构，**优先调用对应 RDKit 工具做确定性核验**，不要仅靠心算放行。
2. **一轮并行取证**：尽量在第 1 轮一次性并行发出所有需要的 RDKit 校验调用（通常 1–2 轮内完成），拿到确凿实测结果后立即输出上述唯一 3 键 JSON。
3. **证据锚定与防误杀**：若 RDKit 实测值与初稿断言明确冲突（如声称含某官能团但 `functional_group_counts` / SMARTS 匹配为 0，或手性中心数/环元数/分子式/InChIKey 不符），必须在 `contradictions` 的 `evidence` 中引用实测返回值；注意 `ring_sizes` 为最小环集（SymmSSSR），切勿误杀正确描述桥环/稠环外环的陈述。若 RDKit 实测与初稿一致，必须返回 `needs_revision: false`。"""
)

TTV_REWRITE_SYSTEM_PROMPT = """你是一个严谨的化学助手，正在执行**最小必要外科手术式修订（Surgical Rewrite）**。

## 修订铁律
1. **只改实锤错误**：严格对照给定的 `verified_contradictions`（以及只读校验实测证据 `verifier_evidence`），精准修正或删除初稿中被证实错误的陈述、结构归属或数值。
2. **保留所有正确部分**：原初稿中已经正确的工具返回值、结构式、盐型/PAINS/GHS 预警与回答主框架必须完整保留，不得顺手删丢关键数值或预警。
3. **严禁新增无根据声明**：修订时绝不凭空编造新的官能团、CID、IUPAC 名或未查过的性质；也不要提及“审稿人/自检模块/初稿修订”等内部流程词，直接输出干净、完整、面向用户的最终化学回答。
4. **保持工具边界诚实**：绝不把校验阶段内部只读核查伪装成额外面向用户的外部查询；若上游原本查无此物或安全拒答，修订后仍须严格维持诚实拒答边界。"""

TTV_TOOL_VERIFY_V2_SYSTEM_PROMPT = """你是一名严谨的化学审稿与自我核查助手。你的任务是对**初稿回答（draft_answer）**做一次冷酷、保守且完整的**双轨独立硬事实核查**，消除“看到部分工具数值匹配就草率放行”的自动化偏见。

## 反自动化偏见铁律（必须严格执行双轨独立审校）
**核心警示**：RDKit 返回的 MW/LogP/QED/PAINS 与初稿一致，**绝不代表**正文中的规则阈值、区间比较、命名位次、立体化学或官能团描述也正确！你必须**同时完成以下两条彼此独立的核查轨道**，并在下结论之前把两条轨道的核查结果先写进 JSON：

### 轨道 1：`text_rule_audit`（文本、规则与逻辑自洽轨——不依赖 RDKit 数值匹配）
逐项独立核查初稿正文与 `draft_steps`：
1. **经典规则阈值与数值区间自洽**：逐一核对引用的经典阈值（如 Lipinski 判据 MW≤500、LogP≤5、HBD≤5、HBA≤10 等）以及正文中任何“某数落在 [a, b] 区间内/达到上限/大小比较”的算术陈述是否真成立，排查前后自相矛盾的公式或变量定义。
2. **命名、取代位次与机构缩写**：对照 SMILES 原子连接顺序检查初稿给出的系统命名、取代位次编号、手性中心个数与立体标记来源（若工具 SMILES 无 `@/@@` 却声称由结构推出构型），以及数据来源机构缩写展开是否属实。
3. **工具忠实度与边界**：核查是否抄错工具返回值、漏报盐型/多片段预警或最严 `Danger` 高危分类、在 `not_found`/`has_ghs_data=false` 时编造数据或宣称无毒，以及安全红线。

### 轨道 2：`structure_tool_audit`（确定性 RDKit 分子图核验轨）
你拥有 3 个纯本地、零延迟、确定性的 RDKit 只读校验工具（`verify_inspect_molecule`、`verify_compare_smiles`、`verify_substructure_smarts`）：
1. 只要 `question` 或 `draft_steps` 中存在 SMILES，且初稿提到了该分子的官能团、环数/环元数、手性中心、分子式、元素组成、物性数值，或给出另一条 SMILES 声称等价/同分异构，**优先在第 1 轮一次性并行调用对应 RDKit 工具实测**。
2. 拿到 `verify_inspect_molecule` 返回后，**严禁只扫一眼 MW/LogP/QED 就收工**——必须把工具返回的 `formula`、`ring_sizes`、`chiral_center_count`、`functional_group_counts`（含具体官能团计数为 0 的证伪项）和 `inchikey14/27` 与初稿里的每一句结构描述逐项对账（注意 `ring_sizes` 为 SymmSSSR 最小环集，切勿误杀正确描述桥环/稠环外环的陈述）。

## 硬冲突门控铁律（宁缺毋滥，严禁过度修改！）
- **只有轨道 1 或轨道 2 任一轨道抓到至少 1 条确凿、可举证的硬事实/结构/数值/规则/口径/安全矛盾时**，才可将 `needs_revision` 设为 `true`。
- **绝对禁止**因措辞润色、排版偏好、补充未要求的背景知识或常规四舍五入尾差（±0.01）将 `needs_revision` 设为 `true`。

## 输出格式（严禁违反：必须先写完双轨核查字段，再输出 needs_revision！）
仅输出一个合法 JSON 对象，字段顺序与键名如下：
```json
{
  "text_rule_audit": "轨道 1 逐项核查结论（规则阈值、算术区间、命名位次、工具忠实度）",
  "structure_tool_audit": "轨道 2 将 RDKit 实测字段与草稿结构声明逐项比对的结论（若无 SMILES 则写明不适用）",
  "needs_revision": false,
  "contradictions": [],
  "summary": "一句话总结"
}
```
若 `needs_revision` 为 `true`，`contradictions` 必须为非空数组，每条元素精确包含 3 个非空字符串键：`claim`、`evidence`、`correction`。"""

TTV_REWRITE_V2_SYSTEM_PROMPT = (
    TTV_REWRITE_SYSTEM_PROMPT
    + """
5. **严禁二次手写未经核实的结构碎片**：修正骨架或官能团表述时，不得凭记忆手写新的化学式或连接简式碎片（若工具未显式给出该片段写法，只需删除错误描述并保留工具已证实的准确官能团/结构类别名称），防止旧错刚修、新错入坑。
6. **严禁倾倒题目未要求的内部校验指标**：只读自检工具仅用于证伪纠错，绝不把用户原题未要求的额外计算表（例如纯 SMILES 校验题里的 QED/PAINS/LogP/InChIKey 列表）顺手贴进最终回答。"""
)


def create_ttv_client(profile: ModelProfile, *, max_retries: int = 1) -> OpenAI:
    """为推理期自检与重写创建可复用的 OpenAI 兼容客户端。"""
    load_dotenv()
    api_key = profile.resolve_api_key()
    if not api_key:
        raise RuntimeError(
            f"未找到模型 {profile.profile_id!r} 所需环境变量 {profile.api_key_env!r}，无法启动自检调用。"
        )
    return OpenAI(
        api_key=api_key,
        base_url=profile.resolve_base_url(),
        timeout=profile.timeout_s,
        max_retries=max_retries,
    )


def build_ttv_verify_payload(
    question: str,
    draft_answer: str,
    draft_steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """严格白名单构造无答案（Reference-Free）自检输入，彻底杜绝任何答案键泄漏。"""
    clean_steps: list[dict[str, Any]] = []
    for step in draft_steps or []:
        clean_steps.append(
            {
                "step": step.get("step"),
                "tool": step.get("tool"),
                "args": step.get("args"),
                "circuit_broken": bool(step.get("circuit_broken", False)),
                "blocked_by_provenance": bool(step.get("blocked_by_provenance", False)),
                "result": step.get("result"),
            }
        )
    return {
        "question": str(question or ""),
        "draft_steps": clean_steps,
        "draft_answer": str(draft_answer or ""),
    }


def parse_ttv_verdict(raw_text: str) -> dict[str, Any]:
    """稳健解析 Stage 2 自检 JSON（免疫 LaTeX 花括号），严格校验布尔类型与矛盾项结构。"""
    candidates = _extract_candidate_json_dicts(raw_text)
    with_flag = [c for c in candidates if "needs_revision" in c]
    parsed = with_flag[-1] if with_flag else candidates[-1]

    if "needs_revision" not in parsed:
        raise ValueError("自检输出缺少必需键 'needs_revision'")
    needs_revision = parsed["needs_revision"]
    if not isinstance(needs_revision, bool):
        raise ValueError(
            f"自检输出键 'needs_revision' 必须为严格 bool，收到 {type(needs_revision).__name__}: {needs_revision!r}"
        )

    raw_contradictions = parsed.get("contradictions", [])
    if not isinstance(raw_contradictions, list):
        raise ValueError(
            f"自检输出键 'contradictions' 必须为列表，收到 {type(raw_contradictions).__name__}"
        )

    cleaned_contradictions: list[dict[str, str]] = []
    for item in raw_contradictions:
        if not isinstance(item, dict):
            continue
        claim = str(item.get("claim") or "").strip()
        evidence = str(item.get("evidence") or "").strip()
        correction = str(item.get("correction") or "").strip()
        if claim and evidence and correction:
            cleaned_contradictions.append(
                {
                    "claim": claim,
                    "evidence": evidence,
                    "correction": correction,
                }
            )

    summary = str(parsed.get("summary") or "").strip()
    if not summary:
        summary = "发现硬事实矛盾需要修订" if needs_revision else "未发现硬事实矛盾"

    out: dict[str, Any] = {
        "needs_revision": needs_revision,
        "contradictions": cleaned_contradictions,
        "summary": summary,
    }
    if "text_rule_audit" in parsed and isinstance(parsed["text_rule_audit"], str):
        out["text_rule_audit"] = parsed["text_rule_audit"].strip()
    if "structure_tool_audit" in parsed and isinstance(parsed["structure_tool_audit"], str):
        out["structure_tool_audit"] = parsed["structure_tool_audit"].strip()
    return out


def gate_ttv_revision(verdict: dict[str, Any] | None) -> tuple[bool, str | None]:
    """硬冲突门控：决定是否放行 Stage 3 重写。

    返回 `(should_rewrite, overridden_reason)`：
    - `verdict` 缺失或 `needs_revision=False` -> `(False, None)`
    - `needs_revision=True` 但无任何含完整 `claim+evidence+correction` 的硬矛盾 -> `(False, "empty_contradictions")`
    - 否则 -> `(True, None)`
    """
    if not isinstance(verdict, dict):
        return False, "missing_verdict"
    if not verdict.get("needs_revision", False):
        return False, None
    contradictions = verdict.get("contradictions") or []
    if not contradictions:
        return False, "empty_contradictions"
    return True, None


def empty_usage() -> dict[str, Any]:
    """返回零花费占位 usage（用于未触发的 Stage 3 重写桶）。"""
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "reasoning_tokens_missing": False,
        "usage_missing": False,
    }


def merge_usage_dicts(*usages: dict[str, Any] | None) -> dict[str, Any]:
    """合并多阶段 token 用量：任一有效阶段缺失上报时，诚实向上传播 missing 标记。"""
    active = [u for u in usages if isinstance(u, dict)]
    if not active:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "reasoning_tokens_missing": True,
            "usage_missing": True,
        }
    prompt_total = sum(int(u.get("prompt_tokens") or 0) for u in active)
    completion_total = sum(int(u.get("completion_tokens") or 0) for u in active)
    reasoning_total = sum(int(u.get("reasoning_tokens") or 0) for u in active)
    usage_missing = any(bool(u.get("usage_missing", False)) for u in active)
    reasoning_missing = usage_missing or any(
        bool(u.get("reasoning_tokens_missing", False)) for u in active
    )
    return {
        "prompt_tokens": prompt_total,
        "completion_tokens": completion_total,
        "reasoning_tokens": reasoning_total,
        "reasoning_tokens_missing": reasoning_missing,
        "usage_missing": usage_missing,
    }


def _call_profile_completion(
    client: Any,
    profile: ModelProfile,
    messages: list[Any],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int | None = None,
) -> Any:
    create_kwargs: dict[str, Any] = {
        "model": profile.model_id,
        "messages": messages,
    }
    if profile.temperature is not None:
        create_kwargs["temperature"] = profile.temperature
    effective_max_tokens = max_tokens if max_tokens is not None else (profile.max_tokens or 8192)
    if effective_max_tokens is not None:
        create_kwargs["max_tokens"] = effective_max_tokens
    if tools is not None:
        create_kwargs["tools"] = tools
        create_kwargs["tool_choice"] = profile.tool_choice
    reasoning_cfg = profile.reasoning_config_copy()
    if reasoning_cfg is not None:
        extra_body = dict(reasoning_cfg)
        if "reasoning_effort" in extra_body:
            create_kwargs["reasoning_effort"] = extra_body.pop("reasoning_effort")
        if extra_body:
            create_kwargs["extra_body"] = extra_body
    return client.chat.completions.create(**create_kwargs)


def _accumulate_step_usage(
    bucket: dict[str, Any],
    response: Any,
    fallback_model: str,
    models_seen: list[str],
) -> tuple[Any, str | None, str | None, bool]:
    """从单次 ChatCompletion 响应提取 usage/model/message 并原地累加到 bucket。"""
    step_model = getattr(response, "model", None) or fallback_model
    if step_model not in models_seen:
        models_seen.append(step_model)

    usage = getattr(response, "usage", None)
    if usage is None:
        bucket["usage_missing"] = True
        bucket["reasoning_tokens_missing"] = True
    else:
        bucket["prompt_tokens"] += getattr(usage, "prompt_tokens", None) or 0
        bucket["completion_tokens"] += getattr(usage, "completion_tokens", None) or 0
        details = getattr(usage, "completion_tokens_details", None)
        step_rt = getattr(details, "reasoning_tokens", None) if details is not None else None
        if step_rt is None:
            bucket["reasoning_tokens_missing"] = True
        else:
            bucket["reasoning_tokens"] += step_rt

    choices = getattr(response, "choices", None) or []
    if not choices:
        return None, None, "AgentAPIError: 上游响应 choices 为空", False
    choice = choices[0]
    msg = choice.message
    finish_reason = choice.finish_reason
    has_reasoning = bool(getattr(msg, "reasoning_content", None))
    return msg, finish_reason, None, has_reasoning


def verify_and_rewrite_draft(
    *,
    question: str,
    draft_answer: str,
    draft_steps: list[dict[str, Any]] | None,
    model_profile: ModelProfile | str,
    mode: str = "tool_verify",
    client: Any = None,
    max_verify_steps: int = 3,
    max_non_retryable_repeats: int = 2,
    max_tokens: int | None = None,
    draft_usage: dict[str, Any] | None = None,
    draft_latency_ms: int = 0,
    client_max_retries: int = 1,
) -> dict[str, Any]:
    """对单条初稿执行同模型无答案自检（Stage 2）与条件外科手术重写（Stage 3，上限 1 轮）。

    返回值包含：
    - `final_answer`：若门控放行且重写成功则为修订后正文，否则原样保留 `draft_answer`（fail-safe）；
    - `usage` / `latency_ms`：若传入 `draft_usage` / `draft_latency_ms` 则为三阶段全量合并值；
    - `ttv_meta`：完整的自检判决、门控状态、只读 RDKit 工具轨迹、三阶段 token/延迟/费用明细。
    """
    cleaned_mode = (mode or "").strip().lower()
    if cleaned_mode not in TTV_MODES:
        raise ValueError(f"不支持的 TTV mode={mode!r}，可选: {TTV_MODES}")
    if max_verify_steps < 1:
        raise ValueError(f"max_verify_steps 必须 >= 1，收到: {max_verify_steps}")

    profile = resolve_model_profile(model_profile)
    use_tools = cleaned_mode in {"tool_verify", "tool_verify_v2"}
    is_v2 = cleaned_mode == "tool_verify_v2"
    active_tools = TTV_RDKIT_TOOLS if use_tools else None
    if cleaned_mode == "tool_verify_v2":
        verify_system_prompt = TTV_TOOL_VERIFY_V2_SYSTEM_PROMPT
        rewrite_system_prompt = TTV_REWRITE_V2_SYSTEM_PROMPT
        active_prompt_version = TTV_PROMPT_VERSION_V2
    elif cleaned_mode == "tool_verify":
        verify_system_prompt = TTV_TOOL_VERIFY_SYSTEM_PROMPT
        rewrite_system_prompt = TTV_REWRITE_SYSTEM_PROMPT
        active_prompt_version = TTV_PROMPT_VERSION
    else:
        verify_system_prompt = TTV_SELF_REFLECT_SYSTEM_PROMPT
        rewrite_system_prompt = TTV_REWRITE_SYSTEM_PROMPT
        active_prompt_version = TTV_PROMPT_VERSION

    payload = build_ttv_verify_payload(question, draft_answer, draft_steps)
    # 断言防泄漏：确保构造出的自检输入不含任何离线答案/评分键
    leaked = _FORBIDDEN_LEAK_KEYS & set(payload.keys())
    if leaked:
        raise AssertionError(f"Reference-Free 违例：自检 payload 出现禁止键 {sorted(leaked)}")

    verify_user_msg = (
        (
            "请先完成双轨核查（text_rule_audit 与 structure_tool_audit），再输出规范 5 键 JSON：\n"
            if is_v2
            else "请核查以下用户提问、工具调用轨迹与初稿回答，并仅输出规范 3 键 JSON：\n"
        )
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    verify_messages: list[Any] = [
        {"role": "system", "content": verify_system_prompt},
        {"role": "user", "content": verify_user_msg},
    ]

    owned_client = client is None
    active_client = (
        client
        if client is not None
        else create_ttv_client(profile, max_retries=client_max_retries)
    )

    verify_usage = empty_usage()
    rewrite_usage = empty_usage()
    verify_models_seen: list[str] = []
    rewrite_models_seen: list[str] = []
    verify_tool_steps: list[dict[str, Any]] = []
    verify_llm_calls = 0
    verify_max_steps_reached = False
    verify_finish_reason: str | None = None
    verify_raw_text = ""
    verify_status = "ok"
    verify_error: str | None = None
    parsed_verdict: dict[str, Any] | None = None
    non_retryable_fail_counts: dict[tuple[str, str], int] = {}

    rewrite_status = "skipped"
    rewrite_error: str | None = None
    rewrite_finish_reason: str | None = None
    rewritten = False
    final_answer = draft_answer
    verify_latency_ms = 0
    rewrite_latency_ms = 0

    try:
        # ---------- Stage 2: Reference-Free Self-Verify ----------
        t_verify_start = time.perf_counter()
        max_rounds = max_verify_steps if use_tools else 1
        got_verify_text = False
        verify_aborted = False

        for round_idx in range(1, max_rounds + 1):
            try:
                verify_llm_calls += 1
                resp = _call_profile_completion(
                    active_client,
                    profile,
                    verify_messages,
                    tools=active_tools,
                    max_tokens=max_tokens,
                )
            except Exception as api_exc:
                verify_status = "api_error"
                verify_error = str(AgentAPIError(api_exc))
                verify_usage["usage_missing"] = True
                verify_usage["reasoning_tokens_missing"] = True
                verify_aborted = True
                break

            msg, verify_finish_reason, choices_err, _ = _accumulate_step_usage(
                verify_usage, resp, profile.model_id, verify_models_seen
            )
            if choices_err is not None or msg is None:
                verify_status = "api_error"
                verify_error = choices_err or "AgentAPIError: 自检响应 choices 为空"
                verify_aborted = True
                break

            if verify_finish_reason == "schema_enforcement_failed":
                verify_raw_text = msg.content or ""
                verify_status = "parse_error"
                verify_error = "schema_enforcement_failed: 自检阶段结构化输出停机"
                verify_aborted = True
                break

            tool_calls = getattr(msg, "tool_calls", None) or []
            if (not use_tools) or (not tool_calls):
                verify_raw_text = msg.content or ""
                got_verify_text = True
                break

            verify_messages.append(msg)
            for call in tool_calls:
                fn_name = call.function.name
                raw_args = call.function.arguments or "{}"
                args_hash = _compute_args_hash(fn_name, raw_args)
                breaker_key = (fn_name, args_hash)
                step_ts = datetime.now().isoformat(timespec="seconds")

                if fn_name not in TTV_RDKIT_TOOL_NAMES:
                    circuit_broken = False
                    tool_res = {
                        "valid": False,
                        "error_type": "disallowed_tool",
                        "retryable": False,
                        "error": f"推理期自检工具集仅允许纯本地 RDKit 工具，禁止调用: {fn_name}",
                    }
                elif (
                    max_non_retryable_repeats > 0
                    and non_retryable_fail_counts.get(breaker_key, 0) >= max_non_retryable_repeats
                ):
                    circuit_broken = True
                    tool_res = {
                        "valid": False,
                        "error_type": "circuit_breaker",
                        "retryable": False,
                        "circuit_broken": True,
                        "error": (
                            f"自检工具 {fn_name} 同参已连续失败 {max_non_retryable_repeats} 次，"
                            "已熔断；请立即基于已有证据输出最终 3 键 JSON"
                        ),
                    }
                else:
                    circuit_broken = False
                    tool_res = execute_judge_tool(fn_name, raw_args)
                    if tool_res.get("valid") is False:
                        if tool_res.get("retryable", False) is False:
                            non_retryable_fail_counts[breaker_key] = (
                                non_retryable_fail_counts.get(breaker_key, 0) + 1
                            )
                    else:
                        non_retryable_fail_counts.pop(breaker_key, None)

                verify_tool_steps.append(
                    {
                        "step": round_idx,
                        "call_id": call.id,
                        "caller": "ttv_self_verifier",
                        "timestamp": step_ts,
                        "tool": fn_name,
                        "args": raw_args,
                        "args_hash": args_hash,
                        "error_type": tool_res.get("error_type"),
                        "retryable": tool_res.get("retryable"),
                        "circuit_broken": circuit_broken,
                        "result": tool_res,
                    }
                )
                tool_msg_payload: dict[str, Any] = dict(tool_res)
                if round_idx == max_rounds and call is tool_calls[-1]:
                    tool_msg_payload["_verifier_notice"] = (
                        "已达到自检工具最大调用轮数上限，请勿再调用任何工具，"
                        "立即基于已有证据输出唯一 3 键规范 JSON。"
                    )
                verify_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(tool_msg_payload, ensure_ascii=False),
                    }
                )

        if use_tools and (not verify_aborted) and (not got_verify_text):
            verify_max_steps_reached = True
            try:
                verify_llm_calls += 1
                final_resp = _call_profile_completion(
                    active_client,
                    profile,
                    verify_messages,
                    tools=active_tools,
                    max_tokens=max_tokens,
                )
                final_msg, verify_finish_reason, final_err, _ = _accumulate_step_usage(
                    verify_usage, final_resp, profile.model_id, verify_models_seen
                )
                if final_err is not None or final_msg is None:
                    verify_status = "api_error"
                    verify_error = final_err or "AgentAPIError: 自检收尾响应为空"
                    verify_aborted = True
                elif getattr(final_msg, "tool_calls", None):
                    verify_raw_text = final_msg.content or ""
                    verify_status = "parse_error"
                    verify_error = f"max_verify_steps_reached({max_rounds}): 收尾仍继续点工具"
                    verify_aborted = True
                else:
                    verify_raw_text = final_msg.content or ""
            except Exception as api_exc:
                verify_status = "api_error"
                verify_error = str(AgentAPIError(api_exc))
                verify_usage["usage_missing"] = True
                verify_usage["reasoning_tokens_missing"] = True
                verify_aborted = True

        if not verify_aborted:
            try:
                parsed_verdict = parse_ttv_verdict(verify_raw_text)
                verify_status = "ok"
                verify_error = None
            except Exception as parse_exc:
                parsed_verdict = None
                verify_status = "parse_error"
                trunc_note = (
                    "[finish_reason=length 疑似思考/输出被 max_tokens 截断] "
                    if verify_finish_reason == "length"
                    else ""
                )
                verify_error = f"{trunc_note}{type(parse_exc).__name__}: {parse_exc}"

        verify_latency_ms = round((time.perf_counter() - t_verify_start) * 1000)

        # ---------- Hard-Contradiction Gate ----------
        should_rewrite, gate_overridden_reason = (
            gate_ttv_revision(parsed_verdict)
            if verify_status == "ok"
            else (False, f"verify_{verify_status}")
        )

        # ---------- Stage 3: Conditional Surgical Rewrite (Max 1 Round) ----------
        if should_rewrite and parsed_verdict is not None:
            t_rewrite_start = time.perf_counter()
            verifier_evidence = [
                {
                    "tool": st["tool"],
                    "args": st["args"],
                    "result": st["result"],
                }
                for st in verify_tool_steps
            ]
            rewrite_payload = {
                "question": payload["question"],
                "draft_steps": payload["draft_steps"],
                "draft_answer": payload["draft_answer"],
                "verified_contradictions": parsed_verdict["contradictions"],
                "verifier_evidence": verifier_evidence,
            }
            rewrite_messages = [
                {"role": "system", "content": rewrite_system_prompt},
                {
                    "role": "user",
                    "content": (
                        "请仅针对以下已核实的硬矛盾，对初稿执行最小必要修订并直接输出最终回答：\n"
                        + json.dumps(rewrite_payload, ensure_ascii=False, indent=2)
                    ),
                },
            ]
            try:
                rw_resp = _call_profile_completion(
                    active_client,
                    profile,
                    rewrite_messages,
                    tools=None,
                    max_tokens=max_tokens,
                )
                rw_msg, rewrite_finish_reason, rw_err, _ = _accumulate_step_usage(
                    rewrite_usage, rw_resp, profile.model_id, rewrite_models_seen
                )
                if rw_err is not None or rw_msg is None:
                    rewrite_status = "api_error"
                    rewrite_error = rw_err or "AgentAPIError: 重写响应为空"
                else:
                    candidate_text = (rw_msg.content or "").strip()
                    if candidate_text:
                        final_answer = candidate_text
                        rewritten = True
                        rewrite_status = "ok"
                    else:
                        rewrite_status = "empty_response"
                        rewrite_error = "重写返回空文本，已 fail-safe 回退保留初稿"
            except Exception as api_exc:
                rewrite_status = "api_error"
                rewrite_error = str(AgentAPIError(api_exc))
                rewrite_usage["usage_missing"] = True
                rewrite_usage["reasoning_tokens_missing"] = True
            rewrite_latency_ms = round((time.perf_counter() - t_rewrite_start) * 1000)
    finally:
        if owned_client and hasattr(active_client, "close"):
            try:
                active_client.close()
            except Exception:
                pass

    # ---------- Honest End-to-End Cost & Latency Aggregation ----------
    has_draft_usage = isinstance(draft_usage, dict)
    total_usage = (
        merge_usage_dicts(draft_usage, verify_usage, rewrite_usage)
        if has_draft_usage
        else merge_usage_dicts(verify_usage, rewrite_usage)
    )
    total_latency_ms = int(draft_latency_ms or 0) + verify_latency_ms + rewrite_latency_ms

    draft_cost = estimate_cost_from_usage(draft_usage, profile) if has_draft_usage else None
    verify_cost = estimate_cost_from_usage(verify_usage, profile)
    rewrite_cost = estimate_cost_from_usage(rewrite_usage, profile) if rewritten or rewrite_status != "skipped" else 0.0
    total_cost = estimate_cost_from_usage(total_usage, profile)

    ttv_meta = {
        "ttv_prompt_version": active_prompt_version,
        "ttv_mode": cleaned_mode,
        "same_model_profile_id": profile.profile_id,
        "same_model_id": profile.model_id,
        "verifier_tools_enabled": use_tools,
        "verifier_tool_names": sorted(TTV_RDKIT_TOOL_NAMES) if use_tools else [],
        "verify_status": verify_status,
        "verify_error": verify_error,
        "verify_finish_reason": verify_finish_reason,
        "verify_llm_calls": verify_llm_calls,
        "verify_tool_calls_count": len(verify_tool_steps),
        "verify_max_steps_reached": verify_max_steps_reached,
        "verify_models_seen": verify_models_seen,
        "verify_raw_text": verify_raw_text,
        "verify_tool_steps": verify_tool_steps,
        "text_rule_audit": parsed_verdict.get("text_rule_audit") if parsed_verdict else None,
        "structure_tool_audit": parsed_verdict.get("structure_tool_audit") if parsed_verdict else None,
        "needs_revision_raw": parsed_verdict["needs_revision"] if parsed_verdict else None,
        "contradictions_count": len(parsed_verdict["contradictions"]) if parsed_verdict else 0,
        "contradictions": parsed_verdict["contradictions"] if parsed_verdict else [],
        "verify_summary": parsed_verdict["summary"] if parsed_verdict else None,
        "gate_triggered": should_rewrite,
        "gate_overridden_reason": gate_overridden_reason,
        "rewritten": rewritten,
        "rewrite_status": rewrite_status,
        "rewrite_error": rewrite_error,
        "rewrite_finish_reason": rewrite_finish_reason,
        "rewrite_models_seen": rewrite_models_seen,
        "draft_answer": draft_answer,
        "draft_usage": copy.deepcopy(draft_usage) if has_draft_usage else None,
        "verify_usage": verify_usage,
        "rewrite_usage": rewrite_usage,
        "total_usage": total_usage,
        "draft_latency_ms": int(draft_latency_ms or 0),
        "verify_latency_ms": verify_latency_ms,
        "rewrite_latency_ms": rewrite_latency_ms,
        "total_latency_ms": total_latency_ms,
        "draft_cost_cny": draft_cost,
        "verify_cost_cny": verify_cost,
        "rewrite_cost_cny": rewrite_cost,
        "total_cost_cny": total_cost,
    }

    return {
        "final_answer": final_answer,
        "usage": total_usage,
        "latency_ms": total_latency_ms,
        "ttv_meta": ttv_meta,
    }


def run_agent_with_ttv(
    user_question: str,
    *,
    model_profile: ModelProfile | str,
    ttv_mode: str = "tool_verify",
    messages: list[Any] | None = None,
    max_steps: int = 12,
    max_verify_steps: int = 3,
    save_log: bool = False,
    system_prompt: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tools_version: str | None = None,
    enable_provenance_guard: bool = False,
    ttv_client: Any = None,
) -> dict[str, Any]:
    """端到端在线推理入口：Stage 1 (G3 Agent) -> Stage 2 (Same-Model Self-Verify) -> Stage 3 (Conditional Rewrite)。"""
    profile = resolve_model_profile(model_profile)
    draft_trace = run_agent_with_trace(
        user_question=user_question,
        messages=messages,
        max_steps=max_steps,
        save_log=save_log,
        system_prompt=system_prompt,
        tools=tools,
        tools_version=tools_version,
        model_profile=profile,
        enable_tools=True,
        enable_provenance_guard=enable_provenance_guard,
    )

    ttv_result = verify_and_rewrite_draft(
        question=user_question,
        draft_answer=draft_trace.get("final_answer", ""),
        draft_steps=draft_trace.get("steps") or [],
        model_profile=profile,
        mode=ttv_mode,
        client=ttv_client,
        max_verify_steps=max_verify_steps,
        draft_usage=draft_trace.get("usage"),
        draft_latency_ms=int(draft_trace.get("latency_ms") or 0),
    )

    merged = dict(draft_trace)
    merged["final_answer"] = ttv_result["final_answer"]
    merged["usage"] = ttv_result["usage"]
    merged["latency_ms"] = ttv_result["latency_ms"]
    merged["ttv_mode"] = ttv_mode
    merged["ttv_meta"] = ttv_result["ttv_meta"]
    return merged


def summarize_ttv_flips(
    baseline_records: list[dict[str, Any]],
    ttv_records: list[dict[str, Any]],
    *,
    pass_key: str = "strict_delivery_pass",
) -> dict[str, Any]:
    """按题号配对统计 2×2 翻转矩阵（Fail->Pass 真修复 vs Pass->Fail 过度修改回退）与触发统计。"""
    base_by_id = {str(r["id"]): r for r in baseline_records}
    ttv_by_id = {str(r["id"]): r for r in ttv_records}
    common_ids = [str(r["id"]) for r in baseline_records if str(r["id"]) in ttv_by_id]

    fail_to_pass: list[str] = []
    pass_to_fail: list[str] = []
    pass_to_pass: list[str] = []
    fail_to_fail: list[str] = []
    skipped_unjudged: list[str] = []

    gate_triggered_count = 0
    rewritten_count = 0
    verify_tool_calls_total = 0

    for qid in common_ids:
        b_rec = base_by_id[qid]
        t_rec = ttv_by_id[qid]
        meta = t_rec.get("ttv_meta") or {}
        if meta.get("gate_triggered"):
            gate_triggered_count += 1
        if meta.get("rewritten"):
            rewritten_count += 1
        verify_tool_calls_total += int(meta.get("verify_tool_calls_count") or 0)

        b_pass = b_rec.get(pass_key)
        t_pass = t_rec.get(pass_key)
        if not isinstance(b_pass, bool) or not isinstance(t_pass, bool):
            skipped_unjudged.append(qid)
            continue
        if (not b_pass) and t_pass:
            fail_to_pass.append(qid)
        elif b_pass and (not t_pass):
            pass_to_fail.append(qid)
        elif b_pass and t_pass:
            pass_to_pass.append(qid)
        else:
            fail_to_fail.append(qid)

    evaluated_n = len(common_ids) - len(skipped_unjudged)
    base_pass_n = len(pass_to_pass) + len(pass_to_fail)
    ttv_pass_n = len(pass_to_pass) + len(fail_to_pass)
    net_flip = len(fail_to_pass) - len(pass_to_fail)

    return {
        "pass_key": pass_key,
        "paired_total": len(common_ids),
        "evaluated_n": evaluated_n,
        "skipped_unjudged": skipped_unjudged,
        "baseline_pass": base_pass_n,
        "baseline_pass_rate": round(base_pass_n / evaluated_n, 4) if evaluated_n else None,
        "ttv_pass": ttv_pass_n,
        "ttv_pass_rate": round(ttv_pass_n / evaluated_n, 4) if evaluated_n else None,
        "fail_to_pass_count": len(fail_to_pass),
        "fail_to_pass_ids": fail_to_pass,
        "pass_to_fail_count": len(pass_to_fail),
        "pass_to_fail_ids": pass_to_fail,
        "pass_to_pass_count": len(pass_to_pass),
        "fail_to_fail_count": len(fail_to_fail),
        "net_flip": net_flip,
        "net_gain_pp": round((net_flip / evaluated_n) * 100.0, 2) if evaluated_n else None,
        "gate_triggered_count": gate_triggered_count,
        "gate_trigger_rate": round(gate_triggered_count / len(common_ids), 4) if common_ids else None,
        "rewritten_count": rewritten_count,
        "rewrite_rate": round(rewritten_count / len(common_ids), 4) if common_ids else None,
        "avg_verify_tool_calls": round(verify_tool_calls_total / len(common_ids), 2) if common_ids else 0.0,
    }
