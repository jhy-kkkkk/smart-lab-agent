from sqlalchemy import ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class ChatSession(Base):
    __tablename__ = "chat_sessions"
    __table_args__ = {"comment": "多轮对话会话与状态机持久化表"}

    session_id: Mapped[str] = mapped_column(
        String(64), unique=True, index=True, nullable=False, comment="会话唯一标识"
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id"), index=True, nullable=False, comment="所属用户ID"
    )
    slot_state_json: Mapped[str] = mapped_column(
        Text, default="{}", nullable=False, comment="Pydantic 槽位状态机 JSON 快照"
    )
    summary_text: Mapped[str] = mapped_column(
        Text, default="", nullable=False, comment="L2 历史对话增量压缩摘要"
    )
    recent_messages_json: Mapped[str] = mapped_column(
        Text, default="[]", nullable=False, comment="滑动窗口内近期对话与压缩工具轨迹 JSON"
    )
    total_turns: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False, comment="累计对话轮数"
    )
