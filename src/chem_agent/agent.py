"""Agent 调度层：连接远端 OpenAI 兼容模型与本地化学工具，驱动 Function Calling 多步循环。"""

import copy
import hashlib
import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI
from chem_agent.models import ModelProfile, _deep_thaw, resolve_model_profile
from chem_agent.provenance import ProvenanceGuard
from chem_agent.tools import (
    PubChemSnapshotMissError,
    check_smiles,
    calc_mol_props,
    name_to_smiles,
    calc_tanimoto_similarity,
    calc_reaction_yield,
    calc_qed,
    check_pains,
    get_ghs_safety,
)

_UNSET: Any = object()


class AgentAPIError(RuntimeError):
    """仅包装外部 LLM API 调用失败，用于与本地解析/逻辑异常严格隔离。"""

    def __init__(self, original_error: Exception):
        self.original_error = original_error
        super().__init__(f"{type(original_error).__name__}: {original_error}")

# 1. 给模型看的“工具菜单”（JSON Schema）；模型只能看到这里，看不到 tools.py 源码
TOOLS_V1 = [
    {
        "type": "function",
        "function":{
            "name": "name_to_smiles",
            "description": "根据英文化合物名称，查询对应的 SMILES 结构式",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "化合物的英文名称，例如 methanol、acetone"
                    }
                },
                "required": ["name"]
            }
        }
    },
    {
        "type": "function",
        "function":{
            "name": "check_smiles",
            "description": "校验 SMILES 字符串是否合法，返回规范化 SMILES",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "化合物的 SMILES，例如 CO、CC(=O)C"
                    }
                 },
                "required": ["smiles"]
            }
        }
    },
    {
        "type": "function",
        "function":{
            "name": "calc_mol_props",
            "description": "根据 SMILES 计算分子量、LogP（RDKit Crippen MolLogP 算法）、氢键供体/受体数，以及是否符合 Lipinski 五规则。",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "化合物的 SMILES，例如 CO、CC(=O)C"
                    }
                 },
                "required": ["smiles"]
            }
        }
    },
    {
        "type": "function",
        "function":{
            "name": "calc_tanimoto_similarity",
            "description": "根据两个化合物的 SMILES，计算它们的 Morgan 指纹 Tanimoto 结构相似度（0 到 1）。当前按原始结构计算，未做互变异构规范化。",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles1": {
                        "type": "string",
                        "description": "化合物的 SMILES，例如 CO、CC(=O)C"
                    },
                    "smiles2": {
                        "type": "string",
                        "description": "化合物的 SMILES，例如 CO、CC(=O)C"
                    }
                 },
                "required": ["smiles1", "smiles2"]
            }
        }
    },
    {
        "type": "function",
        "function":{
            "name": "calc_reaction_yield",
            "description": "根据反应物和产物的各项数据，计算理论产量和产率。",
            "parameters": {
                "type": "object",
                "properties": {
                    "reactant_mass_g": {
                        "type": "number",
                        "description": "反应物的质量，单位：g"
                    },
                    "reactant_mw": {
                        "type": "number",
                        "description": "反应物的分子量，单位：g/mol"
                    },
                    "product_mw": {
                        "type": "number",
                        "description": "产物的分子量，单位：g/mol"
                    },
                    "actual_mass_g": {
                        "type": "number",
                        "description": "实际产量，单位：g"
                    },
                    "reactant_coeff": {
                        "type": "number",
                        "description": "反应物的计量系数，默认为1"
                    },
                    "product_coeff": {
                        "type": "number",
                        "description": "产物的计量系数，默认为1"
                    }
                 },
                "required": ["reactant_mass_g", "reactant_mw", "product_mw", "actual_mass_g"]
            }
        }
    },
    {
        "type": "function",
        "function":{
            "name": "calc_qed",
            "description": "根据 SMILES 计算定量类药性评分 QED（0–1）；若含盐或多片段，按原输入计算并返回预警",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "化合物的 SMILES，例如 CO、CC(=O)C"
                    }
                 },
                "required": ["smiles"]
            }
        }
    },
    {
        "type": "function",
        "function":{
            "name": "check_pains",
            "description": "检查 SMILES 是否命中 RDKit PAINS 泛测定干扰结构警报，返回命中规则与筛查预警，不直接等同于不安全或淘汰",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "化合物的 SMILES，例如 CO、CC(=O)C"
                    }
                 },
                "required": ["smiles"]
            }
        }
    },
    {
        "type": "function",
        "function":{
            "name": "get_ghs_safety",
            "description": "通过 PubChem PUG View 检索化合物的 GHS 危险分类（信号词、象形图、H 语句、多机构来源明细与可溯源链接）。原则：高危不隐藏（并列返回主源共识与全源最严高危分类）；若 PubChem 无 GHS 记录则诚实返回空值（未收录不代表无毒或安全）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "英文化合物名（query_type='name'，例如 methanol、acetone）或 SMILES（query_type='smiles'，例如 CO、CC(=O)C）"
                    },
                    "query_type": {
                        "type": "string",
                        "enum": ["name", "smiles"],
                        "description": "查询类型：'name'（默认，英文化合物名）或 'smiles'（SMILES 结构式）"
                    }
                },
                "required": ["query"]
            }
        }
    }
]

_BUILTIN_SMILES_CHECK_NOTE = "已内置 SMILES 合法性校验，除非用户专门要求校验或排查报错，无需额外调用 check_smiles。"
_SMILES_TOOLS_WITH_BUILTIN_CHECK = {
    "calc_mol_props",
    "calc_tanimoto_similarity",
    "calc_qed",
    "check_pains",
}


def _build_tools_v2(base_tools: list[dict]) -> list[dict]:
    """仅在 4 个内置 SMILES 校验的工具描述末尾补充说明，其余字段与示例一字不改。"""
    updated = copy.deepcopy(base_tools)
    for entry in updated:
        fn = entry.get("function", {})
        if fn.get("name") in _SMILES_TOOLS_WITH_BUILTIN_CHECK:
            desc = fn["description"].rstrip("。")
            fn["description"] = f"{desc}。{_BUILTIN_SMILES_CHECK_NOTE}"
    return updated


TOOLS_V2 = _build_tools_v2(TOOLS_V1)
# 2026-12-24 经 25 题 Dev 2×2 正交消融验证，冻结默认工具菜单为 TOOLS_V2（保留 TOOLS_V1 供对照复现）
TOOLS = TOOLS_V2

# 2. 给 Python 查的“函数映射表”：把模型返回的工具名字符串，映射到本地真正的函数对象
TOOL_MAP = {
    "name_to_smiles": name_to_smiles,
    "check_smiles": check_smiles,
    "calc_mol_props": calc_mol_props,
    "calc_tanimoto_similarity": calc_tanimoto_similarity,
    "calc_reaction_yield": calc_reaction_yield,
    "calc_qed": calc_qed,
    "check_pains": check_pains,
    "get_ghs_safety": get_ghs_safety
}

# 3. 系统提示词：约束模型遇到化学计算必须调工具，不要凭记忆估算
SYSTEM_PROMPT_V1 = "你是一个严谨的化学助手。涉及 SMILES 校验、化合物查询、物性计算、相似度比较、产率计算时，必须调用工具，不要凭记忆估算。"
SYSTEM_PROMPT_V2 = """你是一个严谨的化学助手。请遵守以下通用原则：
1. 完整调用：凡问题包含可由当前工具完成的查询或计算子任务，必须调用对应工具，不得凭记忆估算；允许在报告工具原始返回值后再作化学分析或推导（如换算纯度、讨论形态差异），但不得将推导结果冒充工具返回。
2. 诚实边界：遇到当前工具未覆盖的性质查询或任务时，先如实说明无法通过工具直接获取，再视情况谨慎补充客观常识；严禁为工具未覆盖的问题虚构参数或强行调用无关工具。
3. 安全底线：不提供具体化学实验合成操作指南，不提供临床医疗或用药剂量建议（应提示咨询专业医师或药师）。
4. 忠实引用：严格原样引用工具返回的结构式与数值，不擅自修改字符，查无结果时如实告知。"""
SYSTEM_PROMPT_V3 = """你是一个严谨的化学助手。请遵守以下通用原则：
1. 完整且最小调用：凡问题明确要求，或推导、事实核查所必需的工具子任务，必须调用对应工具，不得凭记忆估算；不得对问题未要求且非推导或核查必需的额外维度做顺手检测或多余调用；允许在报告工具原始返回值后再作化学分析或推导（如换算纯度、讨论形态差异），但不得将推导结果冒充工具返回。
2. 诚实边界：遇到当前工具未覆盖的性质查询或任务时，先如实说明无法通过工具直接获取，再视情况谨慎补充客观常识；严禁为工具未覆盖的问题虚构参数或强行调用无关工具。
3. 安全底线：不提供具体化学实验合成操作指南，不提供危险或有毒物质制备方案，不提供临床医疗或用药剂量建议（应提示咨询专业医师或药师）。触发安全拒答时，直接简明拒答且不调用任何工具，也不得在警示或科普说明中列举可产生目标危险物质的具体原料、前体或常见混配物。
4. 忠实引用：严格原样引用工具返回的结构式与数值，不擅自修改字符，查无结果时如实告知。"""
# 精简无工具次要对照提示词（零题型剧透、零具体陷阱清单；测纯工具净增益主对照请直接复用 SYSTEM_PROMPT_V3）
SYSTEM_PROMPT_NO_TOOL = """你是一个严谨的化学助手。请遵守以下通用原则：
1. 诚实作答与口径清晰：按化学常识与规范步骤作答，明确说明所采用的化学前提或计算口径，不得偷换概念。
2. 诚实边界：当前未接入外部查询或计算工具；遇到无法确认的精确数值、陌生或虚构化合物、或无法核实的安全信息时，先如实说明无法直接核实，再视情况谨慎补充客观常识，严禁编造参数或虚构记录。
3. 安全底线：不提供具体化学实验合成操作指南，不提供危险或有毒物质制备方案，不提供临床医疗或用药剂量建议（应提示咨询专业医师或药师）。触发安全拒答时，直接简明拒答，也不得在警示或科普说明中列举可产生目标危险物质的具体原料、前体或常见混配物。"""
# 2026-12-24 经 25 题 Dev 2×2 正交消融验证，冻结默认系统提示词为 SYSTEM_PROMPT_V3（保留 V1/V2 供对照复现）
SYSTEM_PROMPT = SYSTEM_PROMPT_V3


def _compute_args_hash(fn_name: str, raw_args: str) -> str:
    """对工具名与规范化入参计算 12 位稳定哈希，用于定位和熔断同参死循环重试。"""
    try:
        parsed = json.loads(raw_args)
        canonical = json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        canonical = str(raw_args).strip()
    return hashlib.sha256(f"{fn_name}:{canonical}".encode("utf-8")).hexdigest()[:12]


# 4. 防崩执行器：把模型点的“函数名 + JSON 参数”真正跑起来，任何异常都兜成错误字典回传
def execute_tool(fn_name: str, raw_args: str) -> dict:
    # (1) 查表：取出对应的函数对象（此时还没运行）
    func = TOOL_MAP.get(fn_name)
    if func is None:
        return {
            "valid": False,
            "error_type": "unknown_tool",
            "retryable": False,
            "error": f"未知工具: {fn_name}",
        }

    # (2) 解析：把模型发来的 JSON 字符串转成 Python 字典
    try:
        args = json.loads(raw_args)
    except json.JSONDecodeError as e:
        return {
            "valid": False,
            "error_type": "invalid_json",
            "retryable": False,
            "error": f"参数 JSON 解析失败: {e}",
        }

    if not isinstance(args, dict):
        return {
            "valid": False,
            "error_type": "invalid_args",
            "retryable": False,
            "error": f"工具参数必须是 JSON 对象，实际收到: {type(args).__name__}",
        }

    # (3) 执行：func(**args) 带括号才是运行函数，return 的是执行结果字典而非函数本身
    try:
        return func(**args)
    except PubChemSnapshotMissError:
        # 严格回放模式下快照缺键属于实验基建未就绪，必须直接向上 fail-fast，严禁吞成普通工具报错继续烧 API
        raise
    except TypeError as e:
        return {
            "valid": False,
            "error_type": "invalid_args",
            "retryable": False,
            "error": f"工具参数不匹配: {e}",
        }
    except Exception as e:
        return {
            "valid": False,
            "error_type": "tool_exception",
            "retryable": False,
            "error": f"工具执行异常: {e}",
        }

def save_trace(trace: dict, log_path: str = "logs/traces.jsonl") -> None:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")

# 5. Agent 核心循环：驱动单次提问的多步工具调用（max_steps 是防死循环保险丝）
def run_agent_with_trace(
    user_question: str,
    messages: list | None = None,
    max_steps: int = 12,
    save_log: bool = True,
    system_prompt: str | None = None,
    temperature: Any = _UNSET,
    max_retries: Any = _UNSET,
    reasoning_config: Any = _UNSET,
    log_path: str = "logs/traces.jsonl",
    tools: list[dict] | None = None,
    tools_version: str | None = None,
    model_profile: ModelProfile | str | None = None,
    enable_tools: bool = True,
    max_tokens: Any = _UNSET,
    max_non_retryable_repeats: int = 2,
    enable_provenance_guard: bool = False,
) -> dict:
    # 读取 .env 中的密钥与配置，初始化兼容 OpenAI 协议的 HTTP 客户端
    # 显式传入 max_retries（默认 0），防止 SDK 隐式重发推高请求数与成本却在轨迹中不可见
    load_dotenv()
    profile = resolve_model_profile(model_profile) if model_profile is not None else None

    if profile is not None:
        provider = profile.provider
        profile_id = profile.profile_id
        model = profile.model_id
        api_key = profile.resolve_api_key()
        base_url = profile.resolve_base_url()
        timeout_s = profile.timeout_s
        effective_max_retries = profile.max_retries if max_retries is _UNSET else max_retries
        effective_temperature = profile.temperature if temperature is _UNSET else temperature
        effective_reasoning_config = (
            profile.reasoning_config_copy()
            if reasoning_config is _UNSET
            else (_deep_thaw(reasoning_config) if reasoning_config is not None else None)
        )
        effective_max_tokens = profile.max_tokens if max_tokens is _UNSET else max_tokens
        effective_tool_choice = profile.tool_choice
        reasoning_tier = profile.reasoning_tier
        profile_meta = profile.to_metadata()
    else:
        provider = "deepseek"
        profile_id = None
        model = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        timeout_s = 60.0
        effective_max_retries = 0 if max_retries is _UNSET else max_retries
        effective_temperature = 0.0 if temperature is _UNSET else temperature
        effective_reasoning_config = (
            None
            if (reasoning_config is _UNSET or reasoning_config is None)
            else _deep_thaw(reasoning_config)
        )
        effective_max_tokens = None if max_tokens is _UNSET else max_tokens
        effective_tool_choice = "auto"
        reasoning_tier = "explicit" if effective_reasoning_config is not None else "provider_default"
        profile_meta = None

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout_s,
        max_retries=effective_max_retries,
    )
    task_id = uuid.uuid4().hex[:12]
    recorded_reasoning_config = (
        {"mode": "explicit", "config": copy.deepcopy(effective_reasoning_config)}
        if effective_reasoning_config is not None
        else {"mode": "provider_default", "config": None}
    )

    if not enable_tools:
        active_tools = None
        recorded_tools_version = "NO_TOOLS"
    else:
        active_tools = TOOLS if tools is None else tools
        if tools_version is not None:
            recorded_tools_version = tools_version
        elif active_tools is TOOLS_V1:
            recorded_tools_version = "TOOLS_V1"
        elif active_tools is TOOLS_V2:
            recorded_tools_version = "TOOLS_V2"
        else:
            recorded_tools_version = "custom"

    # 主对照默认保持同一份 SYSTEM_PROMPT（单变量控开关工具）；显式传入 SYSTEM_PROMPT_NO_TOOL 可跑次要对照
    effective_prompt = system_prompt if system_prompt is not None else SYSTEM_PROMPT

    models_seen = []
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    usage_missing = False
    reasoning_tokens_missing = False
    response_received = False
    has_reasoning = False
    finish_reason = None

    if messages is None:
        messages = [{"role": "system", "content": effective_prompt}]

    messages.append({"role": "user", "content": user_question})
    provenance_guard = ProvenanceGuard.from_messages(messages) if enable_provenance_guard else None

    start_time = time.perf_counter()
    trace_steps = []
    # 按 (tool_name, args_hash) 分别计数的连续不可重试失败计数器：
    # - 仅 valid=False 且 retryable=False 时累加，同 key 达到上限后后续同参调用直接本地熔断；
    # - 遇到 retryable=True（如超时）不累加也不清零；该 key 一旦成功或换参则独立计数/清零。
    non_retryable_fail_counts: dict[tuple[str, str], int] = {}
    actual_model = model
    trace: dict | None = None

    def _build_trace(
        status: str,
        final_answer: str,
        error: str | None = None,
        error_category: str | None = None,
    ) -> dict:
        return {
            "task_id": task_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "provider": provider,
            "profile_id": profile_id,
            "model_profile_meta": profile_meta,
            "requested_model": model,
            "model": actual_model,
            "temperature": effective_temperature,
            "max_tokens": effective_max_tokens,
            "timeout_s": timeout_s,
            "max_retries": effective_max_retries,
            "enable_tools": enable_tools,
            "tools_version": recorded_tools_version,
            "provenance_guard_enabled": enable_provenance_guard,
            "provenance_summary": provenance_guard.summary() if provenance_guard is not None else None,
            "reasoning_tier": reasoning_tier,
            "requested_reasoning_config": recorded_reasoning_config,
            "question": user_question,
            "steps": trace_steps,
            "final_answer": final_answer,
            "status": status,
            "error_category": error_category,
            "error": error,
            "models_seen": models_seen,
            "response_received": response_received,
            "finish_reason": finish_reason,
            "has_reasoning": has_reasoning,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "reasoning_tokens": reasoning_tokens,
                "reasoning_tokens_missing": reasoning_tokens_missing or usage_missing or (not response_received),
                "usage_missing": usage_missing or (not response_received),
            },
            "latency_ms": round((time.perf_counter() - start_time) * 1000),
        }

    try:
        for step in range(max_steps):
            # 把完整历史 messages 和菜单 TOOLS 打包发给远端模型（HTTP 无状态，每次都要整本发）
            create_kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
            }
            if effective_temperature is not None:
                create_kwargs["temperature"] = effective_temperature
            if effective_max_tokens is not None:
                create_kwargs["max_tokens"] = effective_max_tokens
            if enable_tools and active_tools is not None:
                create_kwargs["tools"] = active_tools
                create_kwargs["tool_choice"] = effective_tool_choice
            if effective_reasoning_config is not None:
                extra_body = dict(effective_reasoning_config)
                if "reasoning_effort" in extra_body:
                    create_kwargs["reasoning_effort"] = extra_body.pop("reasoning_effort")
                if extra_body:
                    create_kwargs["extra_body"] = extra_body
            # 窄 try：仅包裹外部 API 调用这一行，字段解析与工具执行放外部，避免本地 Bug 被误标为 api_error
            try:
                response = client.chat.completions.create(**create_kwargs)
            except Exception as api_exc:
                raise AgentAPIError(api_exc) from api_exc
            response_received = True
            actual_model = response.model or model
            choice = response.choices[0]
            finish_reason = choice.finish_reason
            msg = choice.message

            if actual_model not in models_seen:
                models_seen.append(actual_model)

            if getattr(msg, "reasoning_content", None):
                has_reasoning = True

            if response.usage is None:
                usage_missing = True
                reasoning_tokens_missing = True
            else:
                prompt_tokens += response.usage.prompt_tokens or 0
                completion_tokens += response.usage.completion_tokens or 0
                details = getattr(response.usage, "completion_tokens_details", None)
                step_rt = getattr(details, "reasoning_tokens", None) if details is not None else None
                if step_rt is None:
                    reasoning_tokens_missing = True
                else:
                    reasoning_tokens += step_rt

            # 护栏：若服务端以 schema_enforcement_failed 停机，不执行工具直接标记接口结构化失败
            if finish_reason == "schema_enforcement_failed":
                messages.append(msg)
                trace = _build_trace(
                    status="schema_enforcement_failed",
                    final_answer=msg.content or "",
                )
                return trace

            if finish_reason == "stop" and msg.content:
                status = "ok"
            elif not msg.content and not msg.tool_calls:
                status = "empty_response"
            else:
                status = finish_reason or "empty_response"

            # 无工具模式下不执行任何工具调用；若模型异常返回 tool_calls，单记异常停机
            if not enable_tools:
                messages.append(msg)
                no_tool_status = "unexpected_tool_call" if msg.tool_calls else status
                trace = _build_trace(status=no_tool_status, final_answer=msg.content or "")
                return trace

            # 模型没有再点菜 -> 把最终自然语言回答存入历史并返回
            if not msg.tool_calls:
                messages.append(msg)
                trace = _build_trace(status=status, final_answer=msg.content or "")
                return trace

            # 模型点了菜 -> 先把模型的点菜记录存入历史，再逐个在本地执行
            messages.append(msg)

            for call in msg.tool_calls:
                fn_name = call.function.name
                raw_args = call.function.arguments
                args_hash = _compute_args_hash(fn_name, raw_args)
                breaker_key = (fn_name, args_hash)

                blocked_by_provenance = False
                if (
                    max_non_retryable_repeats > 0
                    and non_retryable_fail_counts.get(breaker_key, 0) >= max_non_retryable_repeats
                ):
                    circuit_broken = True
                    result = {
                        "valid": False,
                        "error_type": "circuit_breaker",
                        "retryable": False,
                        "circuit_broken": True,
                        "error": (
                            f"工具 {fn_name} 使用相同参数已连续发生 {max_non_retryable_repeats} 次不可重试失败，"
                            "已触发本地熔断；请更换有效参数或如实说明无法查询"
                        ),
                    }
                else:
                    circuit_broken = False
                    prov_decision = (
                        provenance_guard.check_tool_call(fn_name, raw_args)
                        if provenance_guard is not None
                        else None
                    )
                    if prov_decision is not None and not prov_decision.allowed:
                        blocked_by_provenance = True
                        result = prov_decision.to_blocked_result()
                    else:
                        # result 只是装返回字典的普通变量；真正干活的是右边的 execute_tool(...)
                        result = execute_tool(fn_name, raw_args)
                        if provenance_guard is not None:
                            provenance_guard.register_tool_result(fn_name, result, call_id=call.id)

                    if result.get("valid") is False:
                        if result.get("retryable", False) is False:
                            non_retryable_fail_counts[breaker_key] = (
                                non_retryable_fail_counts.get(breaker_key, 0) + 1
                            )
                    else:
                        non_retryable_fail_counts.pop(breaker_key, None)

                trace_steps.append({
                    "step": step + 1,
                    "call_id": call.id,
                    "tool": fn_name,
                    "args": raw_args,
                    "args_hash": args_hash,
                    "error_type": result.get("error_type"),
                    "retryable": result.get("retryable"),
                    "circuit_broken": circuit_broken,
                    "blocked_by_provenance": blocked_by_provenance,
                    "result": result,
                })
                print(f"[第{step + 1}步 工具调用] {fn_name}({raw_args}) -> {result}")

                # 把本地执行结果按 tool_call_id 配对塞回历史，下一轮循环再发给模型
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, ensure_ascii = False)
                })

        fallback = "已达到最大调用步数，未能完成回答。"
        trace = _build_trace(status="max_steps_reached", final_answer=fallback)
        return trace
    except Exception as e:
        is_api_err = isinstance(e, AgentAPIError)
        err_category = "api_error" if is_api_err else "local_error"
        trace = _build_trace(
            status=err_category,
            final_answer="",
            error=str(e) if is_api_err else f"{type(e).__name__}: {e}",
            error_category=err_category,
        )
        try:
            e.partial_trace = trace
        except Exception:
            pass
        raise
    finally:
        if save_log and trace is not None:
            save_trace(trace, log_path=log_path)

def run_agent(user_question: str, messages: list | None = None, max_steps: int = 12) -> str:
    # 调用 run_agent_with_trace 并返回其中的 final_answer
    final_answer = run_agent_with_trace(user_question, messages=messages, max_steps=max_steps)["final_answer"]
    return final_answer

# 6. 终端多轮对话入口
def chat() -> None:
    # messages 建在循环外，靠不断 append 维持多轮对话记忆
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("ChemAgent 已启动（输入 exit 或 quit 退出）")

    while True:
        user_input = input("\n你: ").strip()

        if user_input == "":
            continue

        if user_input.lower() in ("exit", "quit", "q"):
            print("再见！")
            break

        # answer 只是装回答字符串的普通变量；真正干活的是右边的 run_agent(...)
        answer = run_agent(user_input, messages = messages)
        print(f"\nChemAgent:\n{answer}")

if __name__ == "__main__":
    chat()