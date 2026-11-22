"""Step 4 单元测试：长期用户画像记忆（提取/衰减/排序加权）与高并发防超约锁/幂等防重。"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401
from app.database import Base
from app.models.equipment import Equipment
from app.models.lab import Lab
from app.models.reservation import Reservation
from app.models.user import User
from app.schemas.reservation import ReservationCreateRequest
from app.services import reservation_service
from app.services.memory_service import MemoryService
from app.services.planning import BoundedReActPlanner, ReservationSpec


class TestMemoryAndLocking(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        self.db_path = Path(tmp.name)
        self.engine = create_engine(
            f"sqlite:///{self.db_path}",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(bind=self.engine)
        self.Session = sessionmaker(bind=self.engine, autoflush=False)
        with self.Session() as db:
            db.add(
                User(
                    id=1,
                    username="stu1",
                    password="x",
                    name="张三",
                    role="student",
                    status=1,
                    certifications=json.dumps(["ai_cluster_basic"]),
                )
            )
            db.add(Lab(id=6, name="人工智能实验室", capacity=30, open_time="08:00", close_time="18:00", status=1))
            db.add(Equipment(id=22, lab_id=6, name="RTX4090", spec="24G", quantity=2, status=1, category="gpu", required_cert="ai_cluster_basic"))
            db.commit()

    def tearDown(self):
        self.engine.dispose()
        self.db_path.unlink(missing_ok=True)

    def test_memory_extract_decay_and_ranking_personalization(self):
        with self.Session() as db:
            u1 = db.get(User, 1)
            captured = MemoryService.extract_and_upsert_from_text(
                db, u1.id, "我以后尽量约上午做实验，我们课题组通常 5 人，常用人工智能实验室"
            )
            keys = {c["key"] for c in captured}
            self.assertEqual(keys, {"preferred_period", "typical_attendees", "preferred_lab"})

            old_rec = MemoryService.upsert_memory(
                db, u1.id, "old_pref", "x", confidence=0.9, now=datetime.now() - timedelta(days=40)
            )
            fresh_rec = MemoryService.upsert_memory(db, u1.id, "fresh_pref", "y", confidence=0.9)
            self.assertGreater(
                MemoryService.compute_effective_score(fresh_rec),
                MemoryService.compute_effective_score(old_rec) * 1.5,
            )

            # 对称冲突：11:00-13:00 已占，验证上午/下午偏好翻转 Top-1
            future_date = (datetime.now() + timedelta(days=5)).strftime("%Y-%m-%d")
            db.add(
                Reservation(
                    user_id=1, lab_id=6, equipment_id=None, date=future_date, start_time="11:00", end_time="13:00", attendees=5, status=1
                )
            )
            db.commit()
            planner = BoundedReActPlanner(max_rounds=2, top_k=3)
            spec = ReservationSpec(lab_id=6, date=future_date, start_time="11:00", end_time="13:00", attendees=5)
            p_am = planner.plan(db, u1, spec, user_preferences={"preferred_period": "morning"})
            p_pm = planner.plan(db, u1, spec, user_preferences={"preferred_period": "afternoon"})
            self.assertLess(p_am.alternatives[0].start_time, "12:00")
            self.assertGreaterEqual(p_pm.alternatives[0].start_time, "12:00")

    def test_concurrent_locking_prevents_overbooking_and_supports_idempotency(self):
        future_date = (datetime.now() + timedelta(days=6)).strftime("%Y-%m-%d")
        n_threads = 12
        barrier = threading.Barrier(n_threads)
        ok_cnt = 0
        lk = threading.Lock()

        def worker():
            nonlocal ok_cnt
            with self.Session() as db:
                user = db.get(User, 1)
                req = ReservationCreateRequest(
                    lab_id=6,
                    equipment_id=22,  # quantity = 2
                    date=future_date,
                    start_time="09:00",
                    end_time="11:00",
                    attendees=1,
                )
                barrier.wait(timeout=10)
                try:
                    reservation_service.create_reservation(db, user, req)
                    with lk:
                        ok_cnt += 1
                except Exception:
                    pass

        ts = [threading.Thread(target=worker) for _ in range(n_threads)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

        with self.Session() as db:
            rows = db.query(Reservation).filter(Reservation.date == future_date).count()
        self.assertEqual(ok_cnt, 2)
        self.assertEqual(rows, 2)

        # 幂等键防重测试
        with self.Session() as db:
            user = db.get(User, 1)
            r1 = reservation_service.create_reservation(
                db,
                user,
                ReservationCreateRequest(
                    lab_id=6, date=future_date, start_time="14:00", end_time="16:00", attendees=2, idempotency_key="idem_unit_01"
                ),
            )
            r2 = reservation_service.create_reservation(
                db,
                user,
                ReservationCreateRequest(
                    lab_id=6, date=future_date, start_time="14:00", end_time="16:00", attendees=2, idempotency_key="idem_unit_01"
                ),
            )
            self.assertEqual(r1.id, r2.id)


if __name__ == "__main__":
    unittest.main()
