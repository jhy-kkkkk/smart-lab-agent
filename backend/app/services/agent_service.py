"""实验室智能预约主 Agent 服务（状态机 + 代码级确认门禁 + 三级上下文压缩 + 引用守护）。"""

from __future__ import annotations

import json
import traceback
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from sqlalchemy.orm import Session

from app.common.exceptions import BusinessException
from app.config import settings
from app.models.user import User
from app.schemas.ai import ChatRequest
from app.services import agent_tools, kb_service
from app.services.memory_service import MemoryService
from app.services.planning import BoundedReActPlanner, ConflictPlanResult, ReservationSpec
from app.services.state import (
    CompressedContext,
    ReservationSlotState,
    SessionStore,
    SlotMergeOutcome,
    SlotStateMachine,
    ThreeTierContextCompressor,
    compact_tool_output,
)

SYSTEM_PROMPT = """你是智能实验室预约系统的 AI Agent，回答简洁、准确、基于真实证据。

## 可用工具
1. `search_lab_docs`：查询实验室安全总则、预约细则、精密仪器 SOP 手册（返回完整父条款与白名单条款标签，超纲自动拒答）
2. `list_open_labs` / `list_lab_equipments`：查询真实的开放实验室与设备列表
3. `check_and_plan_reservation`：执行确定性硬约束核验，并在存在冲突时用有界 ReAct（≤2 轮）生成 Top-3 可直接执行的替代方案
4. `get_my_qualifications`：查询当前用户的安全准入资质
5. `create_lab_reservation`：仅在服务端状态机确认门禁放行后执行真实预约落库
6. `get_today`：获取服务器当前日期

## 严格执行纪律
1. 必须严格以【L3 结构化预约槽位真相锚点】中的 lab_id/equipment_id/date/start_time/end_time/attendees/stage 为准，绝不可沿用早年被覆盖的旧参数。
2. 当【冲突预检与 Top-3 替代方案】已给出冲突诊断与已核验替代方案时，必须如实向用户说明冲突原因并原样呈现这些经过数据库核验的 Top-3 方案，严禁编造列表之外的任何空闲时段或资源！
3. 当槽位已集齐且 `stage == "AWAITING_CONFIRM"`（或尚未确认）时，严禁调用 `create_lab_reservation`，必须向用户清晰复述全部预约信息并请用户回复【确认预约】。
4. 回答实验室规章、安全规范或仪器 SOP 问题时，必须调用 `search_lab_docs`：
   - 若返回 `abstained: true`，必须明确拒答并告知知识库未收录，禁止凭常识编造；
   - 若返回有效证据，必须在回答中严格附带白名单内的条款引用标签（格式 `[文档名 §条款号]`），禁止伪造条款号。
5. 不要编造数据库不存在的实验室、设备或空闲时段。
"""

TOOL_LABELS = {
    "search_lab_docs": "检索实验室长文档知识库",
    "list_open_labs": "查询开放实验室",
    "list_lab_equipments": "查询实验室设备",
    "check_and_plan_reservation": "硬约束核验与冲突规划",
    "get_my_qualifications": "查询我的准入资质",
    "create_lab_reservation": "提交预约单",
    "get_today": "获取当前日期",
}

_COMPRESSOR = ThreeTierContextCompressor(window_turns=3, max_summary_chars=320)
_PLANNER = BoundedReActPlanner(max_rounds=2, top_k=3)


def _chunk_text(chunk: Any) -> str:
    """从模型流式消息中提取文本"""
    if chunk is None:
        return ""
    content = getattr(chunk, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(part.get("text") or "")
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return str(content) if content is not None else ""


def _tool_output_preview(output: Any, limit: int = 200) -> str:
    if isinstance(output, ToolMessage):
        output = output.content
    text = output if isinstance(output, str) else str(output)
    return text if len(text) <= limit else text[:limit] + "…"


def _extract_raw_history(data: ChatRequest) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    for message in data.messages or []:
        content = (message.content or "").strip()
        if not content:
            continue
        if message.role in ("user", "assistant"):
            history.append({"role": message.role, "content": content})
    if not history:
        raise BusinessException(message="请输入您要对话的内容")
    return history


def prepare_turn_context(
    db: Session,
    current_user: User,
    data: ChatRequest,
    now: datetime | None = None,
    extra_memory_context: str = "",
    user_preferences: dict[str, Any] | None = None,
) -> tuple[
    Any,
    SlotMergeOutcome,
    CompressedContext,
    list[dict[str, Any]],
    ConflictPlanResult | None,
    dict[str, Any],
    list[dict[str, Any]],
]:
    """统一准备本轮对话的状态机合并、前置确定性冲突预检与三级压缩上下文。

    兼容两种调用方式：
    1. 传入 `session_id`：直接从 `chat_sessions` 恢复状态机与 L2 摘要，只增量合并最新一条用户消息；
    2. 未传 `session_id`（兼容旧前端）：基于传入 `data.messages` 顺序回放重建状态机，并执行 L1/L2/L3 压缩。
    """
    incoming = _extract_raw_history(data)
    latest_user = next((m["content"] for m in reversed(incoming) if m["role"] == "user"), "")
    if not latest_user:
        raise BusinessException(message="请输入您要对话的内容")

    # 长期用户画像记忆：先捕获本轮显式偏好，再按时间衰减加权召回画像与规划偏好
    captured_memories = MemoryService.extract_and_upsert_from_text(
        db, current_user.id, latest_user, now=now
    )
    memory_bundle = MemoryService.build_recall_bundle(db, current_user, top_k=5, now=now)
    effective_prefs = user_preferences if user_preferences is not None else memory_bundle["planner_preferences"]

    if data.session_id:
        session_rec = SessionStore.get_or_create(db, current_user.id, data.session_id)
        prev_state = SessionStore.load_slot_state(session_rec)
        existing_summary = session_rec.summary_text or ""
        persisted_recent = SessionStore.load_recent_messages(session_rec)

        outcome = SlotStateMachine.merge_user_turn(db, prev_state, latest_user, now=now)
        full_history = [*persisted_recent, {"role": "user", "content": latest_user}]
    else:
        session_rec = None
        state = ReservationSlotState()
        outcome = None
        for m in incoming:
            if m["role"] == "user":
                outcome = SlotStateMachine.merge_user_turn(db, state, m["content"], now=now)
                state = outcome.state
        assert outcome is not None
        existing_summary = ""
        full_history = incoming

    # 若用户未显式说明人数但长期记忆中有常规实验人数，在新起预约槽位时作为温和默认值注入
    typical_att = effective_prefs.get("typical_attendees")
    if (
        typical_att
        and not outcome.state.attendees_explicit
        and outcome.state.intent == "reserve"
        and outcome.state.attendees == 1
        and int(typical_att) > 1
    ):
        outcome.state.attendees = int(typical_att)

    # 前置确定性硬约束预检 + 有界 ReAct（≤2 轮）冲突消解：
    # 当本轮槽位集齐且存在变动（非纯插问、非最终确认提交）时自动预检，防止 LLM 盲目复述不可行方案或编造空闲时段
    precheck_plan: ConflictPlanResult | None = None
    if (
        outcome.state.stage == "AWAITING_CONFIRM"
        and outcome.state.is_core_complete()
        and not outcome.is_interleaved_qa
        and not outcome.gate_decision.allowed
        and bool(outcome.changes)
    ):
        spec = ReservationSpec(
            lab_id=outcome.state.lab_id,
            equipment_id=outcome.state.equipment_id,
            date=outcome.state.date,
            start_time=outcome.state.start_time,
            end_time=outcome.state.end_time,
            attendees=outcome.state.attendees,
        )
        precheck_plan = _PLANNER.plan(
            db,
            current_user,
            spec,
            now=now,
            user_preferences=effective_prefs,
        )
        if not precheck_plan.feasible:
            outcome.state.stage = "CONFLICT_RESOLVED"
            outcome.state.pending_alternatives = precheck_plan.to_slot_alternatives()
            outcome.state.last_conflict_summary = precheck_plan.verification.summary_text()
            outcome.gate_decision.allowed = False
            outcome.gate_decision.reason = f"硬约束预检未通过：{outcome.state.last_conflict_summary}"

    extra_sections: list[str] = []
    if memory_bundle["prompt_context"].strip():
        extra_sections.append(memory_bundle["prompt_context"].strip())
    if extra_memory_context.strip():
        extra_sections.append(extra_memory_context.strip())
    if precheck_plan is not None and not precheck_plan.feasible:
        extra_sections.append(
            "## [冲突预检与已核验 Top-3 替代方案（严禁编造列表之外的时段）]\n"
            + precheck_plan.format_user_markdown()
        )
    elif precheck_plan is not None and precheck_plan.feasible:
        extra_sections.append(
            "## [硬约束预检通过]\n目标槽位已通过数据库实时硬约束核验，请向用户复述以下确认单并等待回复【确认预约】：\n"
            + outcome.state.format_confirmation_card()
        )

    compressed = _COMPRESSOR.compress(
        base_system_prompt=SYSTEM_PROMPT,
        full_history=full_history,
        slot_state=outcome.state,
        existing_summary=existing_summary,
        extra_memory_context="\n\n".join(extra_sections),
    )
    # 顺带把偏好与新捕获记忆挂在 compressed 之外可通过 runtime_ctx 消费
    outcome.state.remark = outcome.state.remark  # 保持字段完整
    return session_rec, outcome, compressed, full_history, precheck_plan, effective_prefs, captured_memories


def build_agent(
    db: Session,
    current_user: User,
    *,
    slot_state: ReservationSlotState | None = None,
    gate_decision=None,
    runtime_context: dict[str, Any] | None = None,
):
    tools = agent_tools.build_tools(
        db,
        current_user,
        slot_state=slot_state,
        gate_decision=gate_decision,
        runtime_context=runtime_context,
    )
    llm = ChatOpenAI(
        api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL,
        model=settings.LLM_MODEL,
        temperature=0,
        streaming=True,
    ).bind_tools(tools)

    def agent_node(state: MessagesState):
        response = llm.invoke(state["messages"])
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


def _finalize_turn_persistence(
    db: Session,
    session_rec: Any,
    outcome: SlotMergeOutcome,
    compressed: CompressedContext,
    full_history: list[dict[str, Any]],
    assistant_text: str,
    tool_traces: list[dict[str, str]],
    runtime_context: dict[str, Any],
) -> tuple[str, ReservationSlotState]:
    """回答生成后的统一收口：强制条款引用守护 + 状态机终态更新 + 会话持久化。"""
    final_answer = assistant_text
    last_rag = runtime_context.get("last_rag_result")
    if last_rag is not None:
        final_answer, _ = kb_service.enforce_answer_citations(final_answer, last_rag)

    final_state = outcome.state.model_copy(deep=True)
    last_plan: ConflictPlanResult | None = runtime_context.get("last_plan_result")
    if last_plan is not None and not last_plan.feasible:
        final_state.stage = "CONFLICT_RESOLVED"
        final_state.pending_alternatives = last_plan.to_slot_alternatives()
        final_state.last_conflict_summary = last_plan.verification.summary_text()
    if runtime_context.get("reservation_submitted"):
        final_state.stage = "SUBMITTED"
        final_state.confirmed_version = final_state.slot_version
        final_state.pending_alternatives = []
        final_state.last_conflict_summary = None

    if session_rec is not None:
        updated_recent = list(compressed.window_messages)
        for trace in tool_traces:
            updated_recent.append(
                {
                    "role": "tool",
                    "name": trace["name"],
                    "content": compact_tool_output(trace["name"], trace["content"]),
                }
            )
        updated_recent.append({"role": "assistant", "content": final_answer})
        SessionStore.save_turn(
            db=db,
            record=session_rec,
            slot_state=final_state,
            summary_text=compressed.rolling_summary,
            recent_messages=updated_recent,
        )

    return final_answer, final_state


def run_agent(db: Session, current_user: User, data: ChatRequest) -> str:
    """同步对话入口（接入槽位状态机、长期记忆、冲突预检规划、确认门禁、三级压缩与引用守护）。"""
    session_rec, outcome, compressed, full_history, _, effective_prefs, _ = prepare_turn_context(
        db, current_user, data
    )
    runtime_ctx: dict[str, Any] = {"user_preferences": effective_prefs}
    agent = build_agent(
        db,
        current_user,
        slot_state=outcome.state,
        gate_decision=outcome.gate_decision,
        runtime_context=runtime_ctx,
    )
    lc_messages = _COMPRESSOR.to_langchain_messages(compressed)

    try:
        result = agent.invoke(
            {"messages": lc_messages},
            config={"recursion_limit": settings.AGENT_RECURSION_LIMIT},
        )
    except BusinessException:
        raise
    except Exception:
        traceback.print_exc()
        raise BusinessException(message="大模型调用失败，请稍后重试")

    messages = result.get("messages") or []
    if not messages:
        raise BusinessException(message="大模型没有任何返回内容")

    new_msgs = messages[len(lc_messages) :]
    tool_traces = [
        {"name": getattr(m, "name", None) or "tool", "content": str(m.content)}
        for m in new_msgs
        if isinstance(m, ToolMessage)
    ]

    answer = ""
    for message in reversed(new_msgs):
        if isinstance(message, AIMessage) and not message.tool_calls:
            text = _chunk_text(message).strip()
            if text:
                answer = text
                break

    if not answer:
        raise BusinessException(message="大模型没有任何返回内容")

    final_answer, _ = _finalize_turn_persistence(
        db=db,
        session_rec=session_rec,
        outcome=outcome,
        compressed=compressed,
        full_history=full_history,
        assistant_text=answer,
        tool_traces=tool_traces,
        runtime_context=runtime_ctx,
    )
    return final_answer


async def stream_agent(
    db: Session,
    current_user: User,
    data: ChatRequest,
) -> AsyncIterator[dict[str, Any]]:
    """流式运行 Agent，实时推送槽位状态、上下文压缩指标、工具轨迹与逐字 token。"""
    try:
        (
            session_rec,
            outcome,
            compressed,
            full_history,
            precheck_plan,
            effective_prefs,
            captured_memories,
        ) = prepare_turn_context(db, current_user, data)

        if session_rec is not None:
            yield {"type": "session", "session_id": session_rec.session_id}

        if captured_memories:
            yield {"type": "memory_updated", "memories": captured_memories}

        yield {
            "type": "slot_state",
            "state": outcome.state.to_anchor_dict(),
            "changes": [c.model_dump() for c in outcome.changes],
            "cascade_cleared": outcome.cascade_cleared,
            "gate_allowed": outcome.gate_decision.allowed,
            "gate_reason": outcome.gate_decision.reason,
        }
        if precheck_plan is not None and not precheck_plan.feasible:
            yield {
                "type": "alternatives",
                "conflict_summary": precheck_plan.verification.summary_text(),
                "violation_codes": precheck_plan.verification.violation_codes,
                "rounds_used": precheck_plan.rounds_used,
                "early_stopped": precheck_plan.early_stopped,
                "alternatives": precheck_plan.to_slot_alternatives(),
                "react_trace": [s.model_dump() for s in precheck_plan.react_trace],
            }
        yield {
            "type": "context_metrics",
            "metrics": compressed.metrics.model_dump(),
        }
        yield {"type": "status", "message": "正在思考…"}

        runtime_ctx: dict[str, Any] = {"user_preferences": effective_prefs}
        agent = build_agent(
            db,
            current_user,
            slot_state=outcome.state,
            gate_decision=outcome.gate_decision,
            runtime_context=runtime_ctx,
        )
        lc_messages = _COMPRESSOR.to_langchain_messages(compressed)

        collected_tokens: list[str] = []
        tool_traces: list[dict[str, str]] = []

        async for event in agent.astream_events(
            {"messages": lc_messages},
            version="v2",
            config={"recursion_limit": settings.AGENT_RECURSION_LIMIT},
        ):
            event_type = event.get("event")

            if event_type == "on_tool_start":
                name = event.get("name") or ""
                yield {
                    "type": "tool_start",
                    "name": name,
                    "label": TOOL_LABELS.get(name, name),
                }

            elif event_type == "on_tool_end":
                name = event.get("name") or ""
                raw_out = (event.get("data") or {}).get("output")
                out_str = (
                    raw_out.content
                    if isinstance(raw_out, ToolMessage)
                    else str(raw_out or "")
                )
                tool_traces.append({"name": name, "content": out_str})
                yield {
                    "type": "tool_end",
                    "name": name,
                    "label": TOOL_LABELS.get(name, name),
                    "preview": _tool_output_preview(raw_out),
                }

            elif event_type == "on_chat_model_stream":
                metadata = event.get("metadata") or {}
                if metadata.get("langgraph_node") not in (None, "agent"):
                    continue
                text = _chunk_text((event.get("data") or {}).get("chunk"))
                if text:
                    collected_tokens.append(text)
                    yield {"type": "token", "content": text}

        raw_answer = "".join(collected_tokens)
        final_answer, final_state = _finalize_turn_persistence(
            db=db,
            session_rec=session_rec,
            outcome=outcome,
            compressed=compressed,
            full_history=full_history,
            assistant_text=raw_answer,
            tool_traces=tool_traces,
            runtime_context=runtime_ctx,
        )

        # 若后置条款守护对回答进行了补齐/纠偏，增量推送给前端
        if final_answer != raw_answer:
            if final_answer.startswith(raw_answer):
                delta = final_answer[len(raw_answer) :]
                if delta:
                    yield {"type": "token", "content": delta}
            else:
                yield {"type": "replace_content", "content": final_answer}

        # 若本轮发生状态推进（如 SUBMITTED），同步最终槽位
        if final_state.stage != outcome.state.stage:
            yield {
                "type": "slot_state",
                "state": final_state.to_anchor_dict(),
                "changes": [],
                "cascade_cleared": [],
                "gate_allowed": False,
                "gate_reason": "预约已提交完成",
            }

        yield {"type": "done"}

    except BusinessException as exc:
        yield {"type": "error", "message": exc.message}
    except Exception as exc:
        traceback.print_exc()
        yield {"type": "error", "message": f"大模型调用失败：{str(exc)}"}
