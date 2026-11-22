from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class UserMemory(Base):
    __tablename__ = "user_memories"
    __table_args__ = (
        UniqueConstraint("user_id", "memory_key", name="uq_user_memory_key"),
        {"comment": "长期用户画像与偏好记忆表"},
    )

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id"), index=True, nullable=False, comment="所属用户ID"
    )
    memory_type: Mapped[str] = mapped_column(
        String(32),
        default="preference",
        nullable=False,
        comment="记忆类型：preference-偏好 / habit-习惯 / fact-背景事实",
    )
    memory_key: Mapped[str] = mapped_column(
        String(64), nullable=False, comment="记忆键，如 preferred_lab / typical_attendees"
    )
    memory_value: Mapped[str] = mapped_column(
        Text, nullable=False, comment="记忆值（文本或紧凑 JSON）"
    )
    confidence: Mapped[float] = mapped_column(
        Float, default=0.8, nullable=False, comment="置信度 0.0~1.0"
    )
    hit_count: Mapped[int] = mapped_column(
        Integer, default=1, nullable=False, comment="累计命中/强化次数"
    )
    last_used_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.now, nullable=False, comment="最近命中时间（用于衰减加权）"
    )
