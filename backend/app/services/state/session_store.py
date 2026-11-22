"""多轮会话与状态机持久化仓储（基于 chat_sessions 表）。"""

from __future__ import annotations

import json
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.models.chat_session import ChatSession
from app.services.state.slot_state import ReservationSlotState


class SessionStore:
    """管理每个用户的会话状态、L2 摘要与压缩后近期消息窗口。"""

    @staticmethod
    def get_or_create(
        db: Session,
        user_id: int,
        session_id: str | None = None,
    ) -> ChatSession:
        sid = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:16]}"
        record = (
            db.query(ChatSession)
            .filter(ChatSession.session_id == sid, ChatSession.user_id == user_id)
            .first()
        )
        if record is None:
            # 防止传入他人 session_id 碰撞：若被其他用户占用则重新分配
            exists_other = db.query(ChatSession).filter(ChatSession.session_id == sid).first()
            if exists_other is not None:
                sid = f"sess_{uuid.uuid4().hex[:16]}"
            record = ChatSession(
                session_id=sid,
                user_id=user_id,
                slot_state_json=ReservationSlotState().model_dump_json(),
                summary_text="",
                recent_messages_json="[]",
                total_turns=0,
            )
            db.add(record)
            db.commit()
            db.refresh(record)
        return record

    @staticmethod
    def load_slot_state(record: ChatSession) -> ReservationSlotState:
        try:
            raw = json.loads(record.slot_state_json or "{}")
            return ReservationSlotState(**raw)
        except Exception:
            return ReservationSlotState()

    @staticmethod
    def load_recent_messages(record: ChatSession) -> list[dict[str, Any]]:
        try:
            data = json.loads(record.recent_messages_json or "[]")
            return data if isinstance(data, list) else []
        except Exception:
            return []

    @staticmethod
    def save_turn(
        db: Session,
        record: ChatSession,
        slot_state: ReservationSlotState,
        summary_text: str,
        recent_messages: list[dict[str, Any]],
        max_persisted_messages: int = 16,
    ) -> ChatSession:
        record.slot_state_json = slot_state.model_dump_json()
        record.summary_text = summary_text or ""
        record.recent_messages_json = json.dumps(
            recent_messages[-max_persisted_messages:], ensure_ascii=False
        )
        record.total_turns = (record.total_turns or 0) + 1
        db.add(record)
        db.commit()
        db.refresh(record)
        return record

    @staticmethod
    def reset_session(db: Session, user_id: int, session_id: str) -> bool:
        record = (
            db.query(ChatSession)
            .filter(ChatSession.session_id == session_id, ChatSession.user_id == user_id)
            .first()
        )
        if not record:
            return False
        record.slot_state_json = ReservationSlotState().model_dump_json()
        record.summary_text = ""
        record.recent_messages_json = "[]"
        record.total_turns = 0
        db.commit()
        return True
