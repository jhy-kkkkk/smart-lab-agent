"""三级上下文压缩引擎（Three-Tier Context Compressor）。

架构分层：
- L1 工具输出结构化摘要化（Tool Output Compaction）：
  历史轮次中冗长的 ToolMessage（开放实验室大 JSON、设备清单、数百字 RAG 证据块）自动折叠为
  单行结构化结论摘要（保留关键 ID、条款标签、拒答态或方案数），仅当轮工具结果保留原文；
- L2 滑动窗口 + 增量对话摘要（Sliding Window + Rolling Summary）：
  最近 `window_turns` 轮（默认 3 轮 = 6 条 user/assistant）保留原文保证指代自然，
  超窗早期消息确定性折叠为紧凑滚动摘要（≤ 320 字），零额外 LLM 调用开销；
- L3 结构化槽位状态锚点（Structured Slot State Anchor）：
  每轮把 `ReservationSlotState` 的真相 JSON 注入 System Context，确保即使早年对话已被压缩，
  Agent 对当前目标实验室/设备/日期/时段/人数与待选方案仍保持 100% 零漂移。
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from app.services.state.slot_state import ReservationSlotState

_CITATION_RE = re.compile(r"\[[^\[\]\n]+?§\d+(?:\.\d+)*\]")


class CompressionMetrics(BaseModel):
    raw_chars: int
    compressed_chars: int
    est_raw_tokens: int
    est_compressed_tokens: int
    saved_chars: int
    saved_tokens: int
    compression_ratio: float
    l1_compacted_tools: int = 0
    l2_folded_messages: int = 0
    l3_anchor_injected: bool = True


class CompressedContext(BaseModel):
    system_prompt: str
    rolling_summary: str
    window_messages: list[dict[str, Any]] = Field(default_factory=list)
    metrics: CompressionMetrics


def estimate_tokens(text: str) -> int:
    """中英混合文本的轻量确定性 Token 估算（中文字符约 0.75 token，ASCII 约 0.35 token）。"""
    if not text:
        return 0
    cn = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cn
    return max(1, round(cn * 0.78 + other * 0.35))


def compact_tool_output(tool_name: str, raw_output: str) -> str:
    """L1 压缩：将大块工具 JSON/RAG 输出压缩为紧凑单行结构化摘要。"""
    text = (raw_output or "").strip()
    if len(text) <= 120:
        return f"[L1工具摘要:{tool_name}] {text}"

    try:
        payload = json.loads(text)
    except Exception:
        payload = None

    if isinstance(payload, dict):
        if tool_name == "search_lab_docs":
            if payload.get("abstained"):
                return f"[L1工具摘要:search_lab_docs] 已触发超纲拒答（{payload.get('abstain_reason') or '未收录'}）"
            cites = payload.get("allowed_citations") or []
            return f"[L1工具摘要:search_lab_docs] 命中 {len(cites)} 条父条款：{'、'.join(cites)}"

        if tool_name == "list_open_labs":
            labs = payload.get("labs") or []
            brief = "、".join(f"{x.get('name')}(ID:{x.get('id')},容{x.get('capacity')})" for x in labs[:6])
            return f"[L1工具摘要:list_open_labs] 共 {payload.get('total', len(labs))} 个开放实验室：{brief}"

        if tool_name == "list_lab_equipments":
            eqs = payload.get("equipments") or []
            brief = "、".join(f"{x.get('name')}(ID:{x.get('id')},余/量{x.get('quantity')})" for x in eqs[:6])
            return f"[L1工具摘要:list_lab_equipments] 共 {payload.get('total', len(eqs))} 类设备：{brief}"

        if tool_name in ("plan_reservation_alternatives", "check_reservation_constraints"):
            ok = payload.get("feasible", payload.get("ok"))
            alts = payload.get("alternatives") or []
            return f"[L1工具摘要:{tool_name}] feasible={ok}, 候选替代方案={len(alts)}个"

        if tool_name == "create_lab_reservation":
            return (
                f"[L1工具摘要:create_lab_reservation] ok={payload.get('ok')} "
                f"{payload.get('message') or payload.get('error') or ''}"
            ).strip()

    # 兜底：保留条款引用和前 90 字
    cites = list(dict.fromkeys(_CITATION_RE.findall(text)))
    cite_str = f" 引用:{'、'.join(cites[:3])}" if cites else ""
    return f"[L1工具摘要:{tool_name}]{cite_str} {text[:90]}…"


def fold_messages_into_summary(
    existing_summary: str,
    folded_messages: list[dict[str, Any]],
    max_summary_chars: int = 320,
) -> str:
    """L2 压缩：将滑出窗口的历史对话增量折叠为紧凑滚动摘要（纯确定性、0ms 延迟）。"""
    if not folded_messages:
        return existing_summary

    facts: list[str] = []
    if existing_summary.strip():
        for part in existing_summary.split("；"):
            p = part.strip()
            if p and p not in facts:
                facts.append(p)

    for msg in folded_messages:
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip()
        if not content:
            continue

        if role == "tool":
            tool_name = msg.get("name") or "tool"
            compact = compact_tool_output(tool_name, content)
            # 只把 RAG 引用与关键冲突/创建结论记入长期摘要，避免列表噪声
            if tool_name in ("search_lab_docs", "create_lab_reservation", "plan_reservation_alternatives"):
                short = compact.replace(f"[L1工具摘要:{tool_name}] ", "")[:64]
                if short and short not in facts:
                    facts.append(short)
            continue

        if role == "user":
            # 抽取用户曾经问过的规则/查询主题（槽位状态已由 L3 锚点接管，无需在 L2 重复堆砌旧改期）
            if any(kw in content for kw in ("规范", "规则", "开放吗", "扣分", "配平", "宽限期", "报备", "红线", "安全", "违约", "护目镜", "废液")):
                note = f"曾问规章:{content[:26]}"
                if note not in facts:
                    facts.append(note)
            elif any(kw in content for kw in ("有哪些", "什么设备", "多少台", "查一下")):
                note = f"曾查资源:{content[:24]}"
                if note not in facts:
                    facts.append(note)
        elif role == "assistant":
            cites = list(dict.fromkeys(_CITATION_RE.findall(content)))
            if cites:
                cite_note = f"已引用{'/'.join(cites[:2])}"
                if cite_note not in facts:
                    facts.append(cite_note)

    # 控制摘要总长度，保留最新折叠的要点
    joined = "；".join(facts)
    while len(joined) > max_summary_chars and len(facts) > 1:
        facts.pop(0)
        joined = "；".join(facts)
    return joined[:max_summary_chars]


class ThreeTierContextCompressor:
    """统一组装 L1 + L2 + L3 压缩上下文并计算精确压缩率。"""

    def __init__(self, window_turns: int = 3, max_summary_chars: int = 320):
        self.window_turns = window_turns
        self.max_summary_chars = max_summary_chars

    def compress(
        self,
        base_system_prompt: str,
        full_history: list[dict[str, Any]],
        slot_state: ReservationSlotState,
        existing_summary: str = "",
        extra_memory_context: str = "",
    ) -> CompressedContext:
        """输入完整历史（含可选历史 tool 轨迹），输出三级压缩后的上下文与真实指标。

        full_history 元素格式：
            {"role": "user"|"assistant"|"tool", "content": "...", "name": "..."}
        """
        # 1. 计算未压缩基线体积（System + 全量历史原文 + 原始工具输出）
        raw_chars = len(base_system_prompt) + sum(len(m.get("content") or "") for m in full_history)
        est_raw_tokens = estimate_tokens(base_system_prompt) + sum(
            estimate_tokens(m.get("content") or "") for m in full_history
        )

        # 2. 划分滑窗：保留最近 window_turns 轮（按 user 消息计数，从最新往前取 window_turns 轮）
        user_indices = [i for i, m in enumerate(full_history) if m.get("role") == "user"]
        if len(user_indices) > self.window_turns:
            cut_idx = user_indices[-self.window_turns]
            older_msgs = full_history[:cut_idx]
            recent_raw = full_history[cut_idx:]
        else:
            older_msgs = []
            recent_raw = list(full_history)

        # 3. L2：折叠超窗历史进滚动摘要
        rolling_summary = fold_messages_into_summary(
            existing_summary=existing_summary,
            folded_messages=older_msgs,
            max_summary_chars=self.max_summary_chars,
        )

        # 4. L1：对窗口内的历史 tool 输出执行结构化摘要化（当前最新 user 消息之前的 tool 全压缩）
        last_user_pos = max(
            (i for i, m in enumerate(recent_raw) if m.get("role") == "user"),
            default=len(recent_raw) - 1,
        )
        l1_count = 0
        window_messages: list[dict[str, Any]] = []
        for idx, m in enumerate(recent_raw):
            role = m.get("role")
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if role == "tool":
                if idx < last_user_pos:
                    compacted = compact_tool_output(m.get("name") or "tool", content)
                    l1_count += 1
                    window_messages.append({"role": "assistant", "content": compacted})
                else:
                    window_messages.append(m)
            elif role in ("user", "assistant"):
                window_messages.append({"role": role, "content": content})

        # 统计 older_msgs 里被 L1/L2 折叠掉的 tool 数
        l1_count += sum(1 for m in older_msgs if m.get("role") == "tool")

        # 5. L3：构建注入槽位状态锚点 + L2 摘要的精炼 System Prompt
        anchor_json = json.dumps(slot_state.to_anchor_dict(), ensure_ascii=False)
        sections = [base_system_prompt.strip()]
        sections.append(
            "## [L3 结构化预约槽位真相锚点 - Single Source of Truth]\n"
            f"当前服务端状态机快照：{anchor_json}\n"
            "必须严格以该快照中的 lab_id/equipment_id/date/start_time/end_time/attendees/stage 为准，"
            "绝不可沿用历史对话中已被用户覆盖的旧参数。"
        )
        if rolling_summary:
            sections.append(f"## [L2 早期对话压缩摘要]\n{rolling_summary}")
        if extra_memory_context.strip():
            sections.append(f"## [用户长期画像记忆]\n{extra_memory_context.strip()}")

        final_system = "\n\n".join(sections)

        compressed_chars = len(final_system) + sum(len(m.get("content") or "") for m in window_messages)
        est_compressed_tokens = estimate_tokens(final_system) + sum(
            estimate_tokens(m.get("content") or "") for m in window_messages
        )
        saved_chars = raw_chars - compressed_chars
        saved_tokens = est_raw_tokens - est_compressed_tokens
        ratio = round(saved_tokens / est_raw_tokens, 4) if est_raw_tokens > 0 else 0.0

        metrics = CompressionMetrics(
            raw_chars=raw_chars,
            compressed_chars=compressed_chars,
            est_raw_tokens=est_raw_tokens,
            est_compressed_tokens=est_compressed_tokens,
            saved_chars=saved_chars,
            saved_tokens=saved_tokens,
            compression_ratio=ratio,
            l1_compacted_tools=l1_count,
            l2_folded_messages=len(older_msgs),
            l3_anchor_injected=True,
        )

        return CompressedContext(
            system_prompt=final_system,
            rolling_summary=rolling_summary,
            window_messages=window_messages,
            metrics=metrics,
        )

    @staticmethod
    def to_langchain_messages(compressed: CompressedContext) -> list[BaseMessage]:
        """转换为 LangGraph / LangChain 输入消息序列。"""
        lc_msgs: list[BaseMessage] = [SystemMessage(content=compressed.system_prompt)]
        for item in compressed.window_messages:
            role = item.get("role")
            content = item.get("content") or ""
            if role == "user":
                lc_msgs.append(HumanMessage(content=content))
            elif role == "assistant":
                lc_msgs.append(AIMessage(content=content))
            elif role == "tool":
                lc_msgs.append(
                    ToolMessage(
                        content=content,
                        tool_call_id=item.get("tool_call_id") or "compressed_tool",
                        name=item.get("name") or "tool",
                    )
                )
        return lc_msgs
