from sqlalchemy import ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class ReservationSlotLock(Base):
    __tablename__ = "reservation_slot_locks"
    __table_args__ = (
        UniqueConstraint("lab_id", "date", name="uq_reservation_slot_lock_lab_date"),
        {"comment": "高并发预约资源-日期行级互斥锁表"},
    )

    lab_id: Mapped[int] = mapped_column(
        ForeignKey("labs.id"), nullable=False, comment="实验室ID"
    )
    date: Mapped[str] = mapped_column(
        String(20), nullable=False, comment="预约日期 YYYY-MM-DD"
    )
    lock_version: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False, comment="锁递增版本号（用于并发审计）"
    )
