import json

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.common.response import Response
from app.database import get_db
from app.dependencies.auth import get_current_user
from app.models.user import User
from app.schemas.ai import ChatMessage, ChatRequest
from app.services import agent_service
from app.services.memory_service import MemoryService
from app.services.planning.constraint_verifier import parse_user_certs
from app.services.state import SessionStore

router = APIRouter(prefix="/ai", tags=["AI相关的API"])


@router.post("/chat")
def chat(
    data: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    content = agent_service.run_agent(db, current_user, data)
    return Response.success(data=ChatMessage(role="assistant", content=content))


def _sse_line(payload: dict) -> str:
    """将字典转换成一条SSE消息"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/chat/stream")
async def chat_stream(
    data: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    async def event_gen():
        async for event in agent_service.stream_agent(
            db,
            current_user,
            data,
        ):
            yield _sse_line(event)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/session/{session_id}")
def get_session_state(
    session_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """查询当前会话的结构化槽位状态机与压缩摘要。"""
    rec = SessionStore.get_or_create(db, current_user.id, session_id)
    slot_state = SessionStore.load_slot_state(rec)
    return Response.success(
        data={
            "session_id": rec.session_id,
            "total_turns": rec.total_turns,
            "slot_state": slot_state.to_anchor_dict(),
            "summary_text": rec.summary_text,
        }
    )


@router.delete("/session/{session_id}")
def reset_session_state(
    session_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """清空指定会话的槽位状态与上下文摘要。"""
    SessionStore.reset_session(db, current_user.id, session_id)
    return Response.success(data={"session_id": session_id, "reset": True})


@router.get("/memories")
def get_user_memories(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """查询当前登录用户的长期画像记忆、偏好权重与已获安全资质。"""
    bundle = MemoryService.build_recall_bundle(db, current_user, top_k=10)
    return Response.success(
        data={
            "user_name": current_user.name,
            "department": getattr(current_user, "department", None),
            "certifications": sorted(parse_user_certs(current_user)),
            "memories": bundle["memories"],
            "planner_preferences": bundle["planner_preferences"],
        }
    )


@router.delete("/memories/{memory_key}")
def delete_single_memory(
    memory_key: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """删除单条用户长期记忆。"""
    deleted = MemoryService.delete_memory(db, current_user.id, memory_key)
    return Response.success(data={"memory_key": memory_key, "deleted": deleted})


@router.delete("/memories")
def clear_all_memories(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """清空当前用户的全部长期偏好记忆。"""
    count = MemoryService.clear_memories(db, current_user.id)
    return Response.success(data={"cleared_count": count})
