"""模型适配层（ModelProfile）：隔离不同模型厂商的协议参数、思考档位与资源护栏。

设计原则：
1. 化学工具契约（TOOLS_V2）与通用领域原则（SYSTEM_PROMPT_V3）对所有模型 100% 共享，
   绝不在适配层为单一模型偷塞化学提示词补丁。
2. 仅在此处显式声明模型 ID、环境变量名、合规思考参数、预算护栏（max_tokens/timeout）与参考单价，
   并随每条轨迹原样落盘，消除跨厂商字面同名档位误比。
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from types import MappingProxyType
from typing import Any, Mapping

FORBIDDEN_MODEL_ALIASES: frozenset[str] = frozenset({"deepseek-chat"})


def _deep_freeze(value: Any) -> Any:
    """递归冻结 dict/list，确保 ModelProfile 内部嵌套配置真正不可被原地修改。"""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _deep_freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_deep_freeze(v) for v in value)
    if isinstance(value, tuple):
        return tuple(_deep_freeze(v) for v in value)
    return value


def _deep_thaw(value: Any) -> Any:
    """将冻结的 MappingProxyType/tuple 还原为可 JSON 序列化的全新普通副本。"""
    if isinstance(value, Mapping):
        return {k: _deep_thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_deep_thaw(v) for v in value]
    return value


@dataclass(frozen=True)
class ModelProfile:
    """单个被测模型的显式运行配置（深不可变，防实验中途原地漂移）。"""

    profile_id: str
    provider: str
    model_id: str
    api_key_env: str
    default_base_url: str
    base_url_env: str | None = None
    reasoning_tier: str = "provider_default"
    reasoning_config: Mapping[str, Any] | None = None
    tool_choice: str = "auto"
    temperature: float | None = 0.0
    max_tokens: int | None = None
    timeout_s: float = 60.0
    max_retries: int = 0
    currency: str = "CNY"
    input_price_per_1m: float | None = None
    output_price_per_1m: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        cleaned_id = self.model_id.strip()
        if not cleaned_id:
            raise ValueError(f"ModelProfile({self.profile_id}) 的 model_id 不能为空")
        if cleaned_id in FORBIDDEN_MODEL_ALIASES:
            raise ValueError(
                f"ModelProfile({self.profile_id}) 使用了禁止的漂移别名 model_id={cleaned_id!r}；"
                "请改为显式锁定的模型 ID。"
            )
        if self.tool_choice != "auto":
            raise ValueError(
                f"ModelProfile({self.profile_id}) 的 tool_choice={self.tool_choice!r}；"
                "多模型公共基线统一锁定为 'auto'，避免跨厂商协议不兼容。"
            )
        if self.timeout_s <= 0:
            raise ValueError(f"ModelProfile({self.profile_id}) 的 timeout_s 必须大于 0")
        if self.max_retries < 0:
            raise ValueError(f"ModelProfile({self.profile_id}) 的 max_retries 不能为负")
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError(f"ModelProfile({self.profile_id}) 的 max_tokens 必须大于 0")
        if self.reasoning_config is not None:
            if not isinstance(self.reasoning_config, Mapping):
                raise TypeError("reasoning_config 必须是字典或 None")
            object.__setattr__(self, "reasoning_config", _deep_freeze(self.reasoning_config))

    def reasoning_config_copy(self) -> dict[str, Any] | None:
        """返回可安全序列化与透传给 SDK 的深拷贝字典。"""
        if self.reasoning_config is None:
            return None
        return _deep_thaw(self.reasoning_config)

    def resolve_base_url(self) -> str:
        if self.base_url_env:
            env_url = os.getenv(self.base_url_env)
            if env_url and env_url.strip():
                return env_url.strip()
        return self.default_base_url

    def resolve_api_key(self) -> str | None:
        return os.getenv(self.api_key_env)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "provider": self.provider,
            "model_id": self.model_id,
            "reasoning_tier": self.reasoning_tier,
            "reasoning_config": self.reasoning_config_copy(),
            "tool_choice": self.tool_choice,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout_s": self.timeout_s,
            "max_retries": self.max_retries,
            "currency": self.currency,
            "input_price_per_1m": self.input_price_per_1m,
            "output_price_per_1m": self.output_price_per_1m,
        }


BUILTIN_PROFILES: dict[str, ModelProfile] = {
    "deepseek-flash-high": ModelProfile(
        profile_id="deepseek-flash-high",
        provider="deepseek",
        model_id="deepseek-flash",
        api_key_env="DEEPSEEK_API_KEY",
        base_url_env="DEEPSEEK_BASE_URL",
        default_base_url="https://api.deepseek.com",
        reasoning_tier="high",
        reasoning_config={"reasoning_effort": "high", "thinking": {"type": "enabled"}},
        temperature=0.0,
        max_tokens=8192,
        timeout_s=90.0,
        max_retries=0,
        currency="CNY",
        input_price_per_1m=1.00,
        output_price_per_1m=4.00,
        notes=(
            "DeepSeek-V4.1-Flash 开源 MoE（552B 总参，输入 8B / 输出 16B 激活），经官方 API 流动别名调用；"
            "思考档位 3 开 1 关（none/low/high[默认]/max），此处锁 high（第 2/3 档）；"
            "所填单价为闲时刊例价（1.00/4.00 元/M，工作日 9-12/14-18 忙时为 2.00/8.00，未计缓存命中折扣）。"
        ),
    ),
    "deepseek-flash-default": ModelProfile(
        profile_id="deepseek-flash-default",
        provider="deepseek",
        model_id="deepseek-flash",
        api_key_env="DEEPSEEK_API_KEY",
        base_url_env="DEEPSEEK_BASE_URL",
        default_base_url="https://api.deepseek.com",
        reasoning_tier="provider_default",
        reasoning_config=None,
        temperature=0.0,
        timeout_s=60.0,
        max_retries=0,
        notes="DeepSeek Flash 服务端默认思考档位，仅用于对照历史基线。",
    ),
    "qwen4-35b-a3b-thinking": ModelProfile(
        profile_id="qwen4-35b-a3b-thinking",
        provider="qwen",
        model_id="qwen4-35b-a3b",
        api_key_env="DASHSCOPE_API_KEY",
        base_url_env="DASHSCOPE_BASE_URL",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        reasoning_tier="high",
        reasoning_config={"enable_thinking": True, "reasoning_effort": "high"},
        temperature=0.0,
        max_tokens=8192,
        timeout_s=90.0,
        max_retries=0,
        currency="CNY",
        input_price_per_1m=0.40,
        output_price_per_1m=2.40,
        notes=(
            "Qwen4-35B-A3B 开源 MoE（35B 总参 / 3B 激活），经阿里云百炼官方 API 调用；"
            "思考档位 3 开 1 关（off/low/high[默认]/xhigh，另支持 thinking_budget），此处显式锁 high（第 2/3 档）；"
            "单价为内地标准刊例价（0.40/2.40 元/M，未计缓存命中折扣）。"
        ),
    ),
    "qwen4-max-high": ModelProfile(
        profile_id="qwen4-max-high",
        provider="qwen",
        model_id="qwen4-max",
        api_key_env="DASHSCOPE_API_KEY",
        base_url_env="DASHSCOPE_BASE_URL",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        reasoning_tier="high",
        reasoning_config={"enable_thinking": True, "reasoning_effort": "high"},
        temperature=0.0,
        max_tokens=8192,
        timeout_s=90.0,
        max_retries=0,
        currency="CNY",
        input_price_per_1m=10.00,
        output_price_per_1m=30.00,
        notes=(
            "Qwen4-Max 旗舰推理模型，经阿里云百炼北京兼容端点调用；"
            "显式锁定 high 思考档位以与 DeepSeek/GLM/Qwen4-35B-A3B 对齐；"
            "内地标准刊例价 10.00/30.00 元/M（思考与非思考同价，未计缓存命中折扣）。"
        ),
    ),
    "qwen3.8-flash-thinking": ModelProfile(
        profile_id="qwen3.8-flash-thinking",
        provider="qwen",
        model_id="qwen3.8-flash",
        api_key_env="DASHSCOPE_API_KEY",
        base_url_env="DASHSCOPE_BASE_URL",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        reasoning_tier="thinking",
        reasoning_config={"enable_thinking": True},
        temperature=0.0,
        max_tokens=8192,
        timeout_s=90.0,
        max_retries=0,
        currency="CNY",
        input_price_per_1m=0.80,
        output_price_per_1m=2.70,
        notes="通义千问 Flash 档位备选，显式开启思考；正式横评前先跑探针核验兼容与实际回显模型名。",
    ),
    "glm-5.3-flash-high": ModelProfile(
        profile_id="glm-5.3-flash-high",
        provider="glm",
        model_id="glm-5.3-flash",
        api_key_env="ZHIPUAI_API_KEY",
        base_url_env="ZHIPUAI_BASE_URL",
        default_base_url="https://open.bigmodel.cn/api/paas/v4",
        reasoning_tier="high",
        reasoning_config={"reasoning_effort": "high", "thinking": {"type": "enabled"}},
        temperature=0.0,
        max_tokens=8192,
        timeout_s=90.0,
        max_retries=0,
        currency="CNY",
        input_price_per_1m=0.80,
        output_price_per_1m=2.80,
        notes=(
            "GLM-5.3-Flash 开源 MoE（zai-org/GLM-5.3-Flash，MIT，320B 总参 / 18B 激活），经智谱官方 API 调用；"
            "强制思考（不可 disabled），共 3 档（low/high/max[官方默认]），此处锁 high（第 2/3 档，低于官方默认 max）；"
            "tool_choice 固定 auto；单价为刊例价（0.80/2.80 元/M，未计缓存命中折扣）。"
        ),
    ),
    "glm-5.3-flash-max": ModelProfile(
        profile_id="glm-5.3-flash-max",
        provider="glm",
        model_id="glm-5.3-flash",
        api_key_env="ZHIPUAI_API_KEY",
        base_url_env="ZHIPUAI_BASE_URL",
        default_base_url="https://open.bigmodel.cn/api/paas/v4",
        reasoning_tier="max",
        reasoning_config={"reasoning_effort": "max", "thinking": {"type": "enabled"}},
        temperature=0.0,
        max_tokens=8192,
        timeout_s=90.0,
        max_retries=0,
        currency="CNY",
        input_price_per_1m=0.80,
        output_price_per_1m=2.80,
        notes=(
            "GLM-5.3-Flash 官方默认顶档（max，第 3/3 档）；用于与 high（第 2/3 档）对照或按各厂默认档位横评。"
        ),
    ),
    "glm-5.4-high": ModelProfile(
        profile_id="glm-5.4-high",
        provider="glm",
        model_id="glm-5.4",
        api_key_env="ZHIPUAI_API_KEY",
        base_url_env="ZHIPUAI_BASE_URL",
        default_base_url="https://open.bigmodel.cn/api/paas/v4",
        reasoning_tier="high",
        reasoning_config={"reasoning_effort": "high", "thinking": {"type": "enabled"}},
        temperature=0.0,
        max_tokens=8192,
        timeout_s=90.0,
        max_retries=0,
        currency="CNY",
        input_price_per_1m=8.00,
        output_price_per_1m=28.00,
        notes=(
            "GLM-5.4 旗舰 Loop Transformer 推理模型，经智谱官方 API 调用；"
            "强制思考（不可 disabled），共 3 档（low/high/max[官方默认]），此处锁 high 与其他高档模型对齐；"
            "单价为智谱官方人民币刊例价（8.00/28.00 元/M，未计缓存命中折扣）。"
        ),
    ),
    "minimax-m4-high": ModelProfile(
        profile_id="minimax-m4-high",
        provider="minimax",
        model_id="MiniMax-M4",
        api_key_env="MINIMAX_API_KEY",
        base_url_env="MINIMAX_BASE_URL",
        default_base_url="https://api.minimaxi.com/v1",
        reasoning_tier="high",
        reasoning_config={"reasoning_effort": "high"},
        temperature=None,
        max_tokens=8192,
        timeout_s=90.0,
        max_retries=0,
        currency="CNY",
        input_price_per_1m=5.00,
        output_price_per_1m=20.00,
        notes=(
            "MiniMax-M4 旗舰推理模型（中国大陆开放平台端点 api.minimaxi.com/v1，可通过 MINIMAX_BASE_URL 覆写）；"
            "思考常驻不可关，5 档（low/medium/high/xhigh/max[默认]），此处锁 high；"
            "官方 API 不支持自定义 temperature 故设为 None 省略；人民币刊例价 5.00/20.00 元/M。"
        ),
    ),
    "qwen-plus-compat": ModelProfile(
        profile_id="qwen-plus-compat",
        provider="qwen",
        model_id="qwen-plus",
        api_key_env="DASHSCOPE_API_KEY",
        base_url_env="DASHSCOPE_BASE_URL",
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        reasoning_tier="standard",
        reasoning_config=None,
        temperature=0.0,
        max_tokens=4096,
        timeout_s=60.0,
        max_retries=0,
        notes="通义千问 OpenAI 兼容端点模板；正式横评前须按官方文档核对精确快照模型 ID 与思考参数并跑单句 Schema 探针。",
    ),
    "glm-4.5-compat": ModelProfile(
        profile_id="glm-4.5-compat",
        provider="glm",
        model_id="glm-4.5",
        api_key_env="ZHIPUAI_API_KEY",
        base_url_env="ZHIPUAI_BASE_URL",
        default_base_url="https://open.bigmodel.cn/api/paas/v4",
        reasoning_tier="standard",
        reasoning_config=None,
        temperature=0.0,
        max_tokens=4096,
        timeout_s=60.0,
        max_retries=0,
        notes="智谱 GLM OpenAI 兼容端点模板；tool_choice 固定为 auto；正式横评前先做单句 Schema 与思考参数实测探测。",
    ),
    "kimi-k3.2-flash-guarded": ModelProfile(
        profile_id="kimi-k3.2-flash-guarded",
        provider="moonshot",
        model_id="kimi-k3.2-flash",
        api_key_env="MOONSHOT_API_KEY",
        base_url_env="MOONSHOT_BASE_URL",
        default_base_url="https://api.moonshot.cn/v1",
        reasoning_tier="standard",
        reasoning_config=None,
        temperature=None,
        max_tokens=4096,
        timeout_s=90.0,
        max_retries=0,
        notes="Kimi K3.2 Flash 护栏模板：避开易过度思考的 max 档位，显式加 max_tokens 与超时护栏；正式开通 API 后先核对官方模型 ID 与温度约束。",
    ),
}


def resolve_model_profile(profile_or_id: ModelProfile | str) -> ModelProfile:
    """将内置 profile ID 或 ModelProfile 实例解析为合法配置对象。"""
    if isinstance(profile_or_id, ModelProfile):
        return profile_or_id
    if isinstance(profile_or_id, str):
        key = profile_or_id.strip()
        if key in BUILTIN_PROFILES:
            return BUILTIN_PROFILES[key]
        raise KeyError(
            f"未知的 ModelProfile: {profile_or_id!r}；可用内置配置: {sorted(BUILTIN_PROFILES.keys())}"
        )
    raise TypeError(f"model_profile 仅支持 ModelProfile 或 str，收到: {type(profile_or_id).__name__}")


def estimate_cost_from_usage(
    usage: dict[str, Any] | None,
    profile: ModelProfile | None,
) -> float | None:
    """按 token 用量与模型单价估算单次请求花费；缺报或未配单价时诚实返回 None，绝不按 0 混入。"""
    if profile is None or not isinstance(usage, dict):
        return None
    if usage.get("usage_missing"):
        return None
    if profile.input_price_per_1m is None or profile.output_price_per_1m is None:
        return None
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if prompt_tokens is None or completion_tokens is None:
        return None
    cost = (
        (prompt_tokens / 1_000_000.0) * profile.input_price_per_1m
        + (completion_tokens / 1_000_000.0) * profile.output_price_per_1m
    )
    return round(cost, 8)
