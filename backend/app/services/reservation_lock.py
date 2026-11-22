"""高并发防超约锁管理器（ReservationLockManager）。

为什么采用“专用资源-日期锁锚点表 + SELECT ... FOR UPDATE + 锁内当前读”？
1. 在 MySQL InnoDB 默认 REPEATABLE READ 下，当目标时段尚无任何预约行时，直接对 reservations
   执行范围 SELECT ... FOR UPDATE 会加间隙锁（Gap Lock），高并发下极易触发 InnoDB 死锁（1213）；
2. 通过 `reservation_slot_locks(lab_id, date)` 唯一键表，先幂等插入锁锚点行，再对其执行
   `SELECT ... FOR UPDATE` 获取确定性的排他记录锁（Record X-Lock），将同一 `(lab_id, date)`
   的并发写请求精准串行化，同时不同实验室或不同日期之间完全并行无阻塞；
3. 解决 FastAPI 同 Session 下 `get_current_user` 提前开启 MVCC ReadView 导致快照读陈旧的问题：
   持锁后在 `ConstraintVerifier` 内强制使用当前读（`with_for_update()`），100% 读取最新已提交预约；
4. SQLite 单测模式下自动叠加同进程细粒度 `(lab_id, date)` RLock，保证开发与生产双环境行为一致。
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.models.reservation_lock import ReservationSlotLock

_SQLITE_LOCKS_GUARD = threading.Lock()
_SQLITE_SLOT_LOCKS: dict[tuple[int, str], threading.RLock] = {}


def _get_process_slot_lock(lab_id: int, date: str) -> threading.RLock:
    key = (int(lab_id), str(date))
    with _SQLITE_LOCKS_GUARD:
        lock = _SQLITE_SLOT_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _SQLITE_SLOT_LOCKS[key] = lock
        return lock


def _ensure_lock_anchor_row(db: Session, lab_id: int, date: str) -> None:
    """幂等确保 (lab_id, date) 锁锚点行存在，且避免与并发事务相互死锁。"""
    bind = db.get_bind()
    dialect = bind.dialect.name if bind is not None else "sqlite"

    # 先快速检测行是否已存在，热路径 0 写开销
    existing = (
        db.query(ReservationSlotLock.id)
        .filter(
            ReservationSlotLock.lab_id == lab_id,
            ReservationSlotLock.date == date,
        )
        .first()
    )
    if existing is not None:
        return

    # 独立短连接幂等写入锁锚点行并立即提交，确保各并发事务均可见该唯一行后再抢 Record X-Lock
    if dialect == "mysql":
        with bind.begin() as conn:
            conn.execute(
                text(
                    "INSERT IGNORE INTO reservation_slot_locks "
                    "(lab_id, date, lock_version, create_time, update_time) "
                    "VALUES (:lab_id, :date, 0, NOW(), NOW())"
                ),
                {"lab_id": lab_id, "date": date},
            )
    else:
        with bind.begin() as conn:
            conn.execute(
                text(
                    "INSERT OR IGNORE INTO reservation_slot_locks "
                    "(lab_id, date, lock_version, create_time, update_time) "
                    "VALUES (:lab_id, :date, 0, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
                ),
                {"lab_id": lab_id, "date": date},
            )


@contextmanager
def acquire_lab_date_lock(db: Session, lab_id: int, date: str):
    """获取 `(lab_id, date)` 维度排他锁，保护同一事务内的冲突复核与落库。"""
    bind = db.get_bind()
    dialect = bind.dialect.name if bind is not None else "sqlite"

    if dialect == "mysql":
        _ensure_lock_anchor_row(db, lab_id, date)
        # 在当前事务中对唯一锚点行加 InnoDB 排他记录锁（FOR UPDATE）
        lock_row = (
            db.query(ReservationSlotLock)
            .filter(
                ReservationSlotLock.lab_id == lab_id,
                ReservationSlotLock.date == date,
            )
            .with_for_update()
            .first()
        )
        yield lock_row
    else:
        # SQLite 模式：进程级细粒度 (lab_id, date) RLock + 写锁保护
        proc_lock = _get_process_slot_lock(lab_id, date)
        with proc_lock:
            _ensure_lock_anchor_row(db, lab_id, date)
            lock_row = (
                db.query(ReservationSlotLock)
                .filter(
                    ReservationSlotLock.lab_id == lab_id,
                    ReservationSlotLock.date == date,
                )
                .first()
            )
            yield lock_row
