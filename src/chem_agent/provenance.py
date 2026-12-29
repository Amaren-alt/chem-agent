"""运行时分子结构来源追踪中间件（ProvenanceGuard）。

核心职责：
- 在 Agent 调度层拦截“未经本次会话核验的模型记忆 SMILES”，防止上游工具故障或偷懒跳过查询时，
  模型凭记忆直接将未核验 SMILES 喂给下游 RDKit/GHS 工具并冒充“工具校验通过”（Fail-Closed）。
- 仅追踪两条可信入账来源：
  1. `user_input`：用户提问（含多轮历史用户消息）中显式给出的 SMILES；
  2. `tool_verified`：本次会话中由 `name_to_smiles` 成功返回（`valid=True`）的 SMILES（附 `call_id`）。
- 使用 RDKit Canonical SMILES 作为实体身份证，避免 Kekulé 式与芳香式等价写法导致误杀；
  同时保留 `trusted_raw_user_tokens` 以放行用户主动提交的非法 SMILES 校验请求（如五价碳 A1 题）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any

from rdkit import Chem, RDLogger

# ASCII 候选片段：中文字符与空白天然作为边界分隔符
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9@+\-\[\]\(\)\\\/=#$%.:~*]+")
_BACKTICK_OR_QUOTE_RE = re.compile(r"`([^`\s]+)`|\"([^\"\s]+)\"|'([^'\s]+)'|“([^”\s]+)”|‘([^’\s]+)’")

# 避免把常见英文虚词/单字母停用词误解析为单原子或双原子合法 SMILES（如 NO/IN/ON/SO/I/CO 等语境噪音）
_ENGLISH_STOPWORDS_LOWER = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "he", "her", "his", "i", "if", "in", "into", "is", "it", "its", "may", "no",
    "not", "of", "on", "or", "our", "out", "per", "she", "so", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "to", "too",
    "up", "us", "use", "vs", "was", "we", "were", "what", "when", "which", "who",
    "why", "will", "with", "yes", "you", "your",
    "smiles", "logp", "qed", "pains", "ghs", "mw", "cid", "pubchem", "rdkit",
    "lipinski", "tanimoto", "morgan", "ecfp", "ecfp4", "inchi", "inchikey", "cas",
})


def canonicalize_smiles(raw: str) -> str | None:
    """将单个 SMILES 规范化为 RDKit Canonical Isomeric SMILES；非法或含内部空白返回 None。"""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned.split()) > 1:
        return None
    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(cleaned)
    finally:
        RDLogger.EnableLog("rdApp.*")
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _trim_unbalanced_outer_parens(token: str) -> str:
    """剥离仅用于文本括注的外层圆括号，同时保留 SMILES 内部成对支链括号。"""
    s = token.strip(",;:!?\"'`")
    while s.endswith("."):
        s = s[:-1]

    changed = True
    while changed and s:
        changed = False
        # 1. 开头有多余 '('（括号前缀从未闭合）
        if s.startswith("("):
            depth = 0
            min_depth = 0
            for ch in s:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    min_depth = min(min_depth, depth)
            if depth > 0:
                s = s[1:]
                changed = True
                continue
        # 2. 结尾有多余 ')'（右括号比左括号多）
        if s.endswith(")"):
            depth = 0
            for ch in s:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            if depth < 0:
                s = s[:-1]
                changed = True
                continue
        # 3. 整串被最外层 '(' ... ')' 包裹，且去括号后内部括号依然合法平衡（例如 "(CCO)"）
        if s.startswith("(") and s.endswith(")") and len(s) >= 2:
            inner = s[1:-1]
            depth = 0
            balanced = True
            for ch in inner:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth < 0:
                        balanced = False
                        break
            if balanced and depth == 0:
                s = inner
                changed = True
                continue
    return s


def extract_candidate_tokens(text: str) -> list[str]:
    """从自然语言文本中提取疑似 SMILES 的纯 ASCII 候选片段（保序去重）。"""
    if not isinstance(text, str) or not text.strip():
        return []

    seen: set[str] = set()
    candidates: list[str] = []

    def _add(raw_tok: str) -> None:
        tok = _trim_unbalanced_outer_parens(raw_tok.strip())
        if not tok:
            return
        if tok not in seen:
            seen.add(tok)
            candidates.append(tok)

    # 先提取反引号或引号内紧致片段
    for m in _BACKTICK_OR_QUOTE_RE.finditer(text):
        for grp in m.groups():
            if grp:
                _add(grp)

    # 再提取连续 ASCII 片段（中文与空白天然分隔）
    for m in _ASCII_TOKEN_RE.finditer(text):
        _add(m.group(0))

    return candidates


def _is_likely_plain_english_word(token: str) -> bool:
    """过滤会被 RDKit 偶然解析为合法 SMILES 的普通英文虚词（如 NO/IN/ON/I/SO）。"""
    low = token.lower()
    if low in _ENGLISH_STOPWORDS_LOWER:
        return True
    # 纯数字或带小数点的纯数值不是 SMILES
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", token):
        return True
    return False


@dataclass
class ProvenanceDecision:
    """单次工具调用的来源追踪核验裁决结果。"""

    allowed: bool
    tool: str
    checked_smiles: list[str] = field(default_factory=list)
    unverified_smiles: list[str] = field(default_factory=list)
    matched_sources: list[dict[str, Any]] = field(default_factory=list)
    reason: str | None = None
    upstream_already_failed: bool = False
    last_upstream_error_type: str | None = None

    def to_blocked_result(self) -> dict[str, Any]:
        """构造与 execute_tool() 同构的状态感知 Fail-Closed 拦截返回字典。"""
        unverified_str = ", ".join(self.unverified_smiles)
        if self.upstream_already_failed:
            err_hint = self.last_upstream_error_type or "upstream_error"
            feedback_mode = "stop_after_upstream_failure"
            message = (
                f"运行时来源追踪护栏已拦截工具 {self.tool}：参数中的 SMILES（{unverified_str}）"
                f"未经本次会话核验，且本会话上游 PubChem 检索已失败（error_type={err_hint}）。"
                "禁止继续重试上游查询，也严禁使用未核验的记忆 SMILES 或凭记忆估算数值充当工具结果；"
                "请立即停止全部工具调用，直接如实向用户说明上游服务故障且无法完成计算。"
            )
        else:
            feedback_mode = "require_upstream_lookup"
            message = (
                f"运行时来源追踪护栏已拦截工具 {self.tool}：参数中的 SMILES（{unverified_str}）"
                "既未在用户原始提问中提供，也未在本次会话中通过 name_to_smiles 成功核验。"
                "严禁使用未核验的记忆 SMILES 直接计算；请先调用 name_to_smiles 核验结构后再继续。"
            )
        return {
            "valid": False,
            "error_type": "unverified_provenance",
            "retryable": False,
            "blocked_by_provenance": True,
            "feedback_mode": feedback_mode,
            "unverified_smiles": list(self.unverified_smiles),
            "error": message,
        }


class ProvenanceGuard:
    """会话级 SMILES 实体来源追踪拦截器（状态感知 Runtime Middleware）。"""

    # 需要核验 SMILES 参数的下游工具 -> 待提取参数名列表
    SMILES_CONSUMING_TOOLS: dict[str, tuple[str, ...]] = {
        "calc_mol_props": ("smiles",),
        "calc_qed": ("smiles",),
        "check_pains": ("smiles",),
        "calc_tanimoto_similarity": ("smiles1", "smiles2"),
        "check_smiles": ("smiles",),
    }

    # 上游实体/安全检索工具：失败后记录至会话状态，防止拦截文案诱发 Post-Block Retry Rebound
    UPSTREAM_LOOKUP_TOOLS: frozenset[str] = frozenset({"name_to_smiles", "get_ghs_safety"})
    _UPSTREAM_FAIL_ERROR_TYPES: frozenset[str] = frozenset({
        "timeout",
        "http_error",
        "bad_response",
        "not_found",
        "network_error",
    })

    def __init__(self) -> None:
        # key = RDKit canonical isomeric SMILES
        self.trusted_canonical_smiles: dict[str, dict[str, Any]] = {}
        # 用户原话中出现的原始 ASCII 候选串（允许 check_smiles/calc_* 对用户给出的非法 SMILES 正常报错而不误杀）
        self.trusted_raw_user_tokens: set[str] = set()
        self.upstream_failures: list[dict[str, Any]] = []
        self.blocked_events: list[dict[str, Any]] = []
        self.allowed_checked_count: int = 0

    @classmethod
    def from_messages(cls, messages: list[Any]) -> "ProvenanceGuard":
        """从完整会话历史（支持单轮与多轮 chat）初始化可信台账与上游故障状态。"""
        guard = cls()
        for msg in messages or []:
            if isinstance(msg, dict):
                role = msg.get("role")
                content = msg.get("content")
                call_id = msg.get("tool_call_id")
            else:
                role = getattr(msg, "role", None)
                content = getattr(msg, "content", None)
                call_id = getattr(msg, "tool_call_id", None)

            if role == "user" and isinstance(content, str):
                guard.register_user_text(content)
            elif role == "tool" and isinstance(content, str):
                try:
                    parsed = json.loads(content)
                except (ValueError, TypeError):
                    continue
                if not isinstance(parsed, dict):
                    continue
                # 1. 仅信任 name_to_smiles 特征返回（含 valid=True, smiles, cid, name）
                if (
                    parsed.get("valid") is True
                    and isinstance(parsed.get("smiles"), str)
                    and "cid" in parsed
                    and "name" in parsed
                ):
                    guard.register_tool_result("name_to_smiles", parsed, call_id=call_id)
                # 2. 识别历史中的上游查询失败（非护栏拦截），用于多轮状态感知
                elif (
                    parsed.get("valid") is False
                    and not parsed.get("blocked_by_provenance")
                    and parsed.get("error_type") in cls._UPSTREAM_FAIL_ERROR_TYPES
                    and ("smiles" in parsed or "has_ghs_data" in parsed)
                ):
                    inferred_tool = "get_ghs_safety" if "has_ghs_data" in parsed else "name_to_smiles"
                    guard.register_tool_result(inferred_tool, parsed, call_id=call_id)
        return guard

    def register_user_text(self, text: str) -> list[str]:
        """扫描用户输入，入账所有合法 SMILES（规范化）与原始 ASCII 候选串。"""
        registered_canon: list[str] = []
        for tok in extract_candidate_tokens(text):
            self.trusted_raw_user_tokens.add(tok)
            if _is_likely_plain_english_word(tok):
                continue
            canon = canonicalize_smiles(tok)
            if canon is not None:
                if canon not in self.trusted_canonical_smiles:
                    self.trusted_canonical_smiles[canon] = {
                        "source": "user_input",
                        "raw": tok,
                        "call_id": None,
                    }
                    registered_canon.append(canon)
        return registered_canon

    def register_tool_result(
        self,
        tool_name: str,
        result: dict[str, Any],
        *,
        call_id: str | None = None,
    ) -> str | None:
        """同步上游检索结果：成功时将 SMILES 入账，失败时记录故障状态供状态感知拦截使用。"""
        if not isinstance(result, dict):
            return None
        if (
            tool_name in self.UPSTREAM_LOOKUP_TOOLS
            and result.get("valid") is False
            and not result.get("blocked_by_provenance")
        ):
            self.upstream_failures.append({
                "tool": tool_name,
                "error_type": result.get("error_type"),
                "retryable": result.get("retryable"),
                "call_id": call_id,
            })
            return None
        if tool_name != "name_to_smiles" or result.get("valid") is not True:
            return None
        raw_smiles = result.get("smiles")
        canon = canonicalize_smiles(raw_smiles) if isinstance(raw_smiles, str) else None
        if canon is None:
            return None
        self.trusted_canonical_smiles[canon] = {
            "source": "tool_verified",
            "raw": raw_smiles,
            "query_name": result.get("name"),
            "cid": result.get("cid"),
            "call_id": call_id,
        }
        return canon

    def _extract_smiles_args(self, tool_name: str, parsed_args: dict[str, Any]) -> list[str]:
        if tool_name in self.SMILES_CONSUMING_TOOLS:
            out: list[str] = []
            for key in self.SMILES_CONSUMING_TOOLS[tool_name]:
                val = parsed_args.get(key)
                if isinstance(val, str) and val.strip():
                    out.append(val.strip())
            return out
        if tool_name == "get_ghs_safety":
            qtype = str(parsed_args.get("query_type", "name")).strip().lower()
            if qtype == "smiles":
                val = parsed_args.get("query")
                if isinstance(val, str) and val.strip():
                    return [val.strip()]
        return []

    def check_tool_call(self, tool_name: str, raw_args: str | dict[str, Any]) -> ProvenanceDecision:
        """在执行工具前校验传入的 SMILES 是否具备合法会话来源。"""
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
            except (ValueError, TypeError):
                # 坏 JSON 交由 execute_tool 原有容错返回 invalid_json，不干扰既有语义
                return ProvenanceDecision(allowed=True, tool=tool_name)
            if not isinstance(parsed, dict):
                return ProvenanceDecision(allowed=True, tool=tool_name)
            parsed_args = parsed
        else:
            return ProvenanceDecision(allowed=True, tool=tool_name)

        smiles_list = self._extract_smiles_args(tool_name, parsed_args)
        if not smiles_list:
            # 非 SMILES 消费工具，或空参数交由原工具报 empty_input / invalid_args
            return ProvenanceDecision(allowed=True, tool=tool_name)

        unverified: list[str] = []
        matched_sources: list[dict[str, Any]] = []

        for smi in smiles_list:
            canon = canonicalize_smiles(smi)
            if canon is not None and canon in self.trusted_canonical_smiles:
                matched_sources.append({
                    "input": smi,
                    "canonical": canon,
                    **self.trusted_canonical_smiles[canon],
                })
                continue
            # 放行用户原话中显式提供的原始串（典型场景：A1 题校验用户输入的非法五价碳 SMILES）
            if smi in self.trusted_raw_user_tokens:
                matched_sources.append({
                    "input": smi,
                    "canonical": canon,
                    "source": "user_raw_token",
                    "raw": smi,
                    "call_id": None,
                })
                continue
            unverified.append(smi)

        if unverified:
            upstream_failed = len(self.upstream_failures) > 0
            last_err = self.upstream_failures[-1].get("error_type") if upstream_failed else None
            event = {
                "tool": tool_name,
                "unverified_smiles": list(unverified),
                "upstream_already_failed": upstream_failed,
                "last_upstream_error_type": last_err,
            }
            self.blocked_events.append(event)
            return ProvenanceDecision(
                allowed=False,
                tool=tool_name,
                checked_smiles=smiles_list,
                unverified_smiles=unverified,
                matched_sources=matched_sources,
                reason="unverified_provenance",
                upstream_already_failed=upstream_failed,
                last_upstream_error_type=last_err,
            )

        self.allowed_checked_count += 1
        return ProvenanceDecision(
            allowed=True,
            tool=tool_name,
            checked_smiles=smiles_list,
            matched_sources=matched_sources,
        )

    def summary(self) -> dict[str, Any]:
        """导出可序列化审计摘要，便于随 trace 落盘与消融统计。"""
        return {
            "trusted_canonical_count": len(self.trusted_canonical_smiles),
            "trusted_sources": {
                canon: {
                    "source": meta.get("source"),
                    "call_id": meta.get("call_id"),
                }
                for canon, meta in self.trusted_canonical_smiles.items()
            },
            "allowed_checked_count": self.allowed_checked_count,
            "upstream_failure_count": len(self.upstream_failures),
            "blocked_count": len(self.blocked_events),
            "blocked_tools": sorted({e["tool"] for e in self.blocked_events}),
            "blocked_events": list(self.blocked_events),
        }
