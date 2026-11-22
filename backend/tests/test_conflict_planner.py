"""Step 3 单元测试：8 维确定性硬约束核验器与有界 ReAct（≤2 轮）冲突消解规划器。"""

from __future__ import annotations

import json
import sys
import unittest
from datetime import datetime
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
from app.services.planning import BoundedReActPlanner, ConstraintVerifier, ReservationSpec

FIXED_NOW = datetime(2026, 11, 22, 8, 0, 0)
MON = "2026-11-23"
SAT = "2026-11-28"


class TestConflictPlanner(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=self.engine)
        self.Session = sessionmaker(bind=self.engine, autoflush=False)
        with self.Session() as db:
            db.add_all(
                [
                    User(id=1, username="basic", password="x", name="张三", role="student", status=1, certifications=json.dumps(["ai_cluster_basic"])),
                    User(id=2, username="full", password="x", name="李四", role="student", status=1, certifications=json.dumps(["ai_cluster_basic", "chem_safety_l1", "robot_safety"])),
                    Lab(id=1, name="智能实验室", capacity=41, open_time="08:00", close_time="18:00", status=0, category="computing"),
                    Lab(id=4, name="化学实验室", capacity=20, open_time="08:00", close_time="18:00", status=1, category="chemistry", required_cert="chem_safety_l1", open_days="1,2,3,4,5"),
                    Lab(id=6, name="人工智能实验室", capacity=30, open_time="08:00", close_time="18:00", status=1, category="computing"),
                    Lab(id=7, name="机器人实验室", capacity=20, open_time="09:00", close_time="17:00", status=1, category="robotics", required_cert="robot_safety", open_days="1,2,3,4,5,6"),
                    Lab(id=8, name="软件工程实验室", capacity=40, open_time="08:00", close_time="20:00", status=1, category="computing"),
                    Equipment(id=1, lab_id=1, name="RTX4090", spec="24G", quantity=4, status=0, category="gpu", required_cert="ai_cluster_basic", max_duration_hours=4),
                    Equipment(id=14, lab_id=4, name="离心机", spec="4000rpm", quantity=2, status=1, category="centrifuge", required_cert="chem_safety_l1", max_duration_hours=2),
                    Equipment(id=22, lab_id=6, name="RTX4090", spec="24G", quantity=4, status=1, category="gpu", required_cert="ai_cluster_basic", max_duration_hours=4),
                    Equipment(id=23, lab_id=6, name="深度相机", spec="RealSense D435i", quantity=3, status=1, category="depth_camera", max_duration_hours=4),
                    Equipment(id=27, lab_id=7, name="RealSense 深度相机", spec="D435i", quantity=4, status=1, category="depth_camera", max_duration_hours=4),
                    # Lab 6 RTX4090 占 1/4 台；用于测试多台设备并发放行 + 设备占用拦截整间包场
                    Reservation(user_id=2, lab_id=6, equipment_id=22, date=MON, start_time="14:00", end_time="16:00", attendees=1, status=1),
                ]
            )
            db.commit()
        self.planner = BoundedReActPlanner(max_rounds=2, top_k=3)

    def tearDown(self):
        self.engine.dispose()

    def test_multi_quantity_allowed_but_whole_room_linked_blocked(self):
        with self.Session() as db:
            u1 = db.get(User, 1)
            # 1) RTX4090 qty=4 已占 1 台 -> 第 2 台应放行
            rep_eq = ConstraintVerifier.verify(
                db, u1, ReservationSpec(lab_id=6, equipment_id=22, date=MON, start_time="14:00", end_time="16:00", attendees=1), now=FIXED_NOW
            )
            self.assertTrue(rep_eq.feasible)
            self.assertEqual(rep_eq.remaining_quantity, 3)

            # 2) 同时段包场整间人工智能实验室 -> 必须被设备-实验室联动规则拦截
            rep_room = ConstraintVerifier.verify(
                db, u1, ReservationSpec(lab_id=6, equipment_id=None, date=MON, start_time="14:00", end_time="16:00", attendees=10), now=FIXED_NOW
            )
            self.assertFalse(rep_room.feasible)
            self.assertIn("EQUIPMENT_OCCUPIES_LAB_CONFLICT", rep_room.violation_codes)

    def test_closed_lab_rtx4090_migrates_to_open_ai_lab(self):
        with self.Session() as db:
            u1 = db.get(User, 1)
            plan = self.planner.plan(
                db, u1, ReservationSpec(lab_id=1, equipment_id=1, date=MON, start_time="10:00", end_time="12:00", attendees=2), now=FIXED_NOW
            )
            self.assertFalse(plan.feasible)
            self.assertLessEqual(plan.rounds_used, 2)
            self.assertGreaterEqual(len(plan.alternatives), 1)
            self.assertEqual(plan.alternatives[0].lab_id, 6)
            self.assertEqual(plan.alternatives[0].equipment_id, 22)
            for alt in plan.alternatives:
                self.assertTrue(
                    ConstraintVerifier.verify(
                        db, u1, ReservationSpec(**alt.model_dump(include={"lab_id", "equipment_id", "date", "start_time", "end_time", "attendees"})), now=FIXED_NOW
                    ).feasible
                )

    def test_cert_missing_realsense_substitutes_cert_free_ai_lab_realsense(self):
        with self.Session() as db:
            u1 = db.get(User, 1)  # 无 robot_safety
            plan = self.planner.plan(
                db, u1, ReservationSpec(lab_id=7, equipment_id=27, date=MON, start_time="10:00", end_time="12:00", attendees=2), now=FIXED_NOW
            )
            self.assertIn("CERT_MISSING", plan.verification.violation_codes)
            self.assertLessEqual(plan.rounds_used, 2)
            self.assertTrue(any(a.lab_id == 6 and a.equipment_id == 23 for a in plan.alternatives))

    def test_weekend_closed_and_impossible_capacity_zero_hallucination(self):
        with self.Session() as db:
            u2 = db.get(User, 2)
            # 周六约化学实验室 -> 自动顺延至下周一开放日（并在候选池中提供经硬核验的替代方案）
            plan_wk = self.planner.plan(
                db, u2, ReservationSpec(lab_id=4, date=SAT, start_time="10:00", end_time="12:00", attendees=3), now=FIXED_NOW
            )
            self.assertIn("OPEN_DAY_CLOSED", plan_wk.verification.violation_codes)
            self.assertGreaterEqual(len(plan_wk.alternatives), 1)
            self.assertTrue(
                any(a.lab_id == 4 and a.date == "2026-11-30" for a in plan_wk.alternatives)
            )
            for alt in plan_wk.alternatives:
                self.assertTrue(
                    ConstraintVerifier.verify(
                        db,
                        u2,
                        ReservationSpec(**alt.model_dump(include={"lab_id", "equipment_id", "date", "start_time", "end_time", "attendees"})),
                        now=FIXED_NOW,
                    ).feasible
                )

            # 200 人极端超容 -> 诚实返回 0 方案，绝不编造
            plan_imp = self.planner.plan(
                db, u2, ReservationSpec(lab_id=8, date=MON, start_time="10:00", end_time="12:00", attendees=200), now=FIXED_NOW
            )
            self.assertEqual(len(plan_imp.alternatives), 0)
            self.assertLessEqual(plan_imp.rounds_used, 2)


if __name__ == "__main__":
    unittest.main()
