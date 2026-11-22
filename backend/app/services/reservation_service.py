import asyncio
import time
from datetime import datetime

from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.common.exceptions import BusinessException
from app.common.response import PageResponse
from app.database import SessionLocal
from app.models.equipment import Equipment
from app.models.lab import Lab
from app.models.reservation import Reservation
from app.models.user import User
from app.schemas.reservation import ReservationCreateRequest, ReservationResponse
from app.services.memory_service import MemoryService
from app.services.planning.constraint_verifier import ConstraintVerifier, ReservationSpec
from app.services.reservation_lock import acquire_lab_date_lock


def create_reservation(db: Session, current_user: User, data: ReservationCreateRequest):
    """创建预约记录（幂等防重 + (lab_id, date) 悲观行锁 + 锁内当前读 8 维硬约束复核）。"""
    idem_key = (getattr(data, "idempotency_key", None) or "").strip() or None
    if idem_key:
        existing_idem = (
            db.query(Reservation)
            .filter(
                Reservation.user_id == current_user.id,
                Reservation.idempotency_key == idem_key,
            )
            .first()
        )
        if existing_idem is not None:
            return existing_idem

    spec = ReservationSpec(
        lab_id=data.lab_id,
        equipment_id=data.equipment_id,
        date=data.date,
        start_time=data.start_time,
        end_time=data.end_time,
        attendees=getattr(data, "attendees", 1) or 1,
    )

    # 先快速检查目标实验室存在，避免给不存在的 lab_id 插入外键锁锚点
    lab_exists = db.query(Lab.id).filter(Lab.id == spec.lab_id).first()
    if lab_exists is None:
        raise BusinessException(message=f"实验室（ID:{spec.lab_id}）不存在", code=400)

    max_attempts = 3
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        try:
            with acquire_lab_date_lock(db, spec.lab_id, spec.date) as lock_row:
                # 持锁期间用当前读二次核验幂等键（避免 REPEATABLE READ 旧快照漏读刚提交的同幂等单）
                if idem_key:
                    idem_q = db.query(Reservation).filter(
                        Reservation.user_id == current_user.id,
                        Reservation.idempotency_key == idem_key,
                    )
                    bind = db.get_bind()
                    if bind is not None and bind.dialect.name == "mysql":
                        idem_q = idem_q.with_for_update()
                    existing_idem = idem_q.first()
                    if existing_idem is not None:
                        db.rollback()
                        return existing_idem

                report = ConstraintVerifier.verify(
                    db,
                    current_user,
                    spec,
                    lock_current_read=True,
                )
                if not report.feasible:
                    db.rollback()
                    raise BusinessException(message=report.summary_text(), code=400)

                reservation_model = Reservation(
                    user_id=current_user.id,
                    lab_id=data.lab_id,
                    equipment_id=data.equipment_id,
                    date=data.date,
                    start_time=data.start_time,
                    end_time=data.end_time,
                    attendees=spec.attendees,
                    remark=data.remark,
                    idempotency_key=idem_key,
                    status=0,
                )
                db.add(reservation_model)
                if lock_row is not None:
                    lock_row.lock_version = (lock_row.lock_version or 0) + 1
                db.commit()
                db.refresh(reservation_model)

                # 预约成功落库后轻量沉淀用户长期画像习惯（不影响主事务结果）
                try:
                    MemoryService.record_reservation_habit(
                        db,
                        current_user.id,
                        lab_id=spec.lab_id,
                        lab_name=report.lab_name or f"实验室#{spec.lab_id}",
                        start_time=spec.start_time,
                        attendees=spec.attendees,
                        equipment_id=spec.equipment_id,
                        equipment_name=report.equipment_name,
                    )
                except Exception:
                    db.rollback()

                return reservation_model
        except BusinessException:
            raise
        except IntegrityError as exc:
            db.rollback()
            if idem_key:
                existing_idem = (
                    db.query(Reservation)
                    .filter(
                        Reservation.user_id == current_user.id,
                        Reservation.idempotency_key == idem_key,
                    )
                    .first()
                )
                if existing_idem is not None:
                    return existing_idem
            raise BusinessException(message="预约写入冲突，请稍后重试", code=409) from exc
        except OperationalError as exc:
            db.rollback()
            last_err = exc
            # InnoDB 偶发死锁（1213）或锁等待超时（1205）/ SQLite locked 短退避重试
            if attempt < max_attempts - 1:
                time.sleep(0.03 * (attempt + 1))
                continue
            raise BusinessException(message="当前预约并发较高，请稍后重试", code=429) from exc

    raise BusinessException(message=f"预约提交失败：{last_err}", code=500)


def get_reservation_page_list(
    db: Session,
    current_user: User,
    page: int,
    page_size: int,
    status: int | None = None,
    only_mine: bool = False,  # 新增
):
    """查询预约的记录"""
    query = db.query(Reservation)
    if only_mine or current_user.role != "admin":
        query = query.filter(Reservation.user_id == current_user.id)
    if status is not None:
        query = query.filter(Reservation.status == status)
    total = query.count()
    items = (
        query.order_by(Reservation.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    result = []
    for item in items:
        res = ReservationResponse.model_validate(item)
        res.user_name = item.user.name if item.user else None
        res.lab_name = item.lab.name if item.lab else None
        res.equipment_name = item.equipment.name if item.equipment else None
        res.type = "设备" if item.equipment_id else "实验室"
        result.append(res)
    return PageResponse(list=result, total=total)


def cancel_reservation(db: Session, current_user: User, reservation_id: int):
    """学生取消预约"""
    item = db.query(Reservation).filter(Reservation.id == reservation_id).first()
    if not item:
        raise BusinessException(message="预约记录不存在")
    if item.user_id != current_user.id:
        raise BusinessException(message="无权限", code=403)
    if item.status not in [0, 1]:
        raise BusinessException(message="当前状态无法取消")
    item.status = 3
    db.commit()


def audit_reservation(db: Session, reservation_id: int, status: int):
    """管理员审核预约"""
    if status not in [1, 2]:
        raise BusinessException(message="审核状态错误")
    item = db.query(Reservation).filter(Reservation.id == reservation_id).first()
    if not item:
        raise BusinessException(message="预约记录不存在")
    if item.status != 0:
        raise BusinessException(message="当前状态不支持审核")
    item.status = status
    db.commit()


def expire_pending_reservations():
    db = SessionLocal()
    try:
        now = datetime.now()
        today = now.strftime("%Y-%m-%d")
        now_time = now.strftime("%H:%M")
        items = db.query(Reservation).filter(Reservation.status == 0).all()
        changed = False
        for item in items:
            if item.date < today or (item.date == today and item.end_time <= now_time):
                item.status = 3
                changed = True
        if changed:
            db.commit()
    finally:
        db.close()


async def run_expire_scan():
    while True:
        expire_pending_reservations()
        await asyncio.sleep(60)


def get_my_reservations_as_dict(
    db: Session,
    current_user: User,
    page: int = 1,
    page_size: int = 10,
    status: int | None = None,
) -> dict:
    """为 MCP 工具查询并整理当前用户的预约。"""

    if page < 1:
        raise BusinessException(message="页码必须大于 0")

    if page_size < 1 or page_size > 50:
        raise BusinessException(message="每页数量必须在 1 到 50 之间")

    if status is not None and status not in (0, 1, 2, 3):
        raise BusinessException(message="预约状态只能是 0、1、2、3")

    result = get_reservation_page_list(
        db=db,
        current_user=current_user,
        page=page,
        page_size=page_size,
        status=status,
        only_mine=True,
    )

    items = [
        {
            "id": item.id,
            "lab_id": item.lab_id,
            "lab_name": item.lab_name,
            "equipment_id": item.equipment_id,
            "equipment_name": item.equipment_name,
            "date": item.date,
            "start_time": item.start_time,
            "end_time": item.end_time,
            "status": item.status,
        }
        for item in result.list
    ]

    return {
        "items": items,
        "count": result.total,
        "page": page,
        "page_size": page_size,
    }
