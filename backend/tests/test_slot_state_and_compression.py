"""Step 2 单元测试：多轮槽位状态机、级联清理、代码级确认门禁与三级上下文压缩。"""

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
from app.models.user import User
from app.services import agent_tools
from app.services.state import (
    ReservationSlotState,
    SessionStore,
    SlotStateMachine,
    ThreeTierContextCompressor,
)

FIXED_NOW = datetime(2026, 11, 22, 10, 0, 0)


class TestSlotStateAndCompression(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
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
                    certifications=json.dumps(["ai_cluster_basic", "robot_safety"]),
                )
            )
            db.add_all(
                [
                    Lab(id=6, name="人工智能实验室", capacity=30, open_time="08:00", close_time="18:00", status=1, category="computing"),
                    Lab(id=7, name="机器人实验室", capacity=20, open_time="09:00", close_time="17:00", status=1, category="robotics", required_cert="robot_safety"),
                    Lab(id=8, name="软件工程实验室", capacity=40, open_time="08:00", close_time="20:00", status=1, category="computing"),
                ]
            )
            db.add_all(
                [
                    Equipment(id=22, lab_id=6, name="RTX4090", spec="24G", quantity=4, status=1, category="gpu", required_cert="ai_cluster_basic"),
                    Equipment(id=25, lab_id=7, name="UR5 机械臂", spec="5kg", quantity=2, status=1, category="robot_arm", required_cert="robot_safety"),
                ]
            )
            db.commit()

    def tearDown(self):
        self.engine.dispose()

    def test_lab_switch_cascade_clears_old_equipment_and_resets_confirm(self):
        with self.Session() as db:
            st = ReservationSlotState()
            o1 = SlotStateMachine.merge_user_turn(
                db, st, "我想预约明天下午两点到四点人工智能实验室 RTX4090，3个人", now=FIXED_NOW
            )
            self.assertEqual(o1.state.lab_id, 6)
            self.assertEqual(o1.state.equipment_id, 22)
            self.assertEqual(o1.state.date, "2026-11-23")
            self.assertEqual(o1.state.start_time, "14:00")
            self.assertEqual(o1.state.end_time, "16:00")
            self.assertEqual(o1.state.attendees, 3)
            self.assertEqual(o1.state.stage, "AWAITING_CONFIRM")
            self.assertFalse(o1.gate_decision.allowed)

            # 中途插问规章，槽位必须完全冻结
            o2 = SlotStateMachine.merge_user_turn(
                db, o1.state, "顺便问一下实验室爽约 3 次会扣分吗？", now=FIXED_NOW
            )
            self.assertTrue(o2.is_interleaved_qa)
            self.assertEqual(o2.state.equipment_id, 22)
            self.assertFalse(o2.gate_decision.allowed)

            # 切换实验室至软件工程实验室 -> 必须级联清空 RTX4090
            o3 = SlotStateMachine.merge_user_turn(
                db, o2.state, "改换成软件工程实验室吧", now=FIXED_NOW
            )
            self.assertEqual(o3.state.lab_id, 8)
            self.assertIsNone(o3.state.equipment_id)
            self.assertTrue(any("RTX4090" in x for x in o3.cascade_cleared))
            self.assertGreater(o3.state.slot_version, o1.state.slot_version)
            self.assertFalse(o3.gate_decision.allowed)

    def test_code_level_confirm_gate_blocks_unauthorized_tool_call(self):
        with self.Session() as db:
            user = db.get(User, 1)
            # 1) 首轮带“确认预约”字眼也必须拦截（未先经复述待确认态）
            o1 = SlotStateMachine.merge_user_turn(
                db, ReservationSlotState(), "帮我约明天 14:00-16:00 软件工程实验室，确认预约", now=FIXED_NOW
            )
            self.assertFalse(o1.gate_decision.allowed)
            tools = agent_tools.build_tools(db, user, slot_state=o1.state, gate_decision=o1.gate_decision)
            create_tool = next(t for t in tools if t.name == "create_lab_reservation")
            blocked_res = json.loads(
                create_tool.invoke({"lab_id": 8, "date": "2026-11-23", "start_time": "14:00", "end_time": "16:00"})
            )
            self.assertFalse(blocked_res["ok"])
            self.assertEqual(blocked_res["code"], "BLOCKED_BY_CONFIRM_GATE")

            # 2) 第二轮明确回复“确认预约” -> 门禁放行并落库
            o2 = SlotStateMachine.merge_user_turn(db, o1.state, "确认预约", now=FIXED_NOW)
            self.assertTrue(o2.gate_decision.allowed)
            tools2 = agent_tools.build_tools(db, user, slot_state=o2.state, gate_decision=o2.gate_decision)
            create_tool2 = next(t for t in tools2 if t.name == "create_lab_reservation")
            ok_res = json.loads(
                create_tool2.invoke({"lab_id": 8, "date": "2026-11-23", "start_time": "14:00", "end_time": "16:00"})
            )
            self.assertTrue(ok_res["ok"])

    def test_three_tier_compression_reduces_tokens_and_preserves_l3_anchor(self):
        compressor = ThreeTierContextCompressor(window_turns=2, max_summary_chars=240)
        huge_tool = json.dumps({"ok": True, "labs": [{"id": i, "name": f"实验室{i}", "desc": "详细说明" * 30} for i in range(8)]}, ensure_ascii=False)
        history = [
            {"role": "user", "content": "查开放实验室"},
            {"role": "tool", "name": "list_open_labs", "content": huge_tool},
            {"role": "assistant", "content": "共有8个开放实验室。"},
            {"role": "user", "content": "约后天下午 14:00-16:00 软件工程实验室，12人"},
            {"role": "assistant", "content": "已记录。"},
            {"role": "user", "content": "顺便问一下实验室安全规范"},
            {"role": "tool", "name": "search_lab_docs", "content": json.dumps({"abstained": False, "allowed_citations": ["[实验室安全管理总则 §2.1]"], "evidence": [{"content": "长文本" * 200}]}, ensure_ascii=False)},
            {"role": "assistant", "content": "禁穿拖鞋 [实验室安全管理总则 §2.1]。"},
            {"role": "user", "content": "确认预约"},
        ]
        slot = ReservationSlotState(
            intent="reserve",
            stage="AWAITING_CONFIRM",
            lab_id=8,
            lab_name="软件工程实验室",
            date="2026-11-24",
            start_time="14:00",
            end_time="16:00",
            attendees=12,
            slot_version=2,
        )
        compressed = compressor.compress("系统提示词", history, slot)
        self.assertGreater(compressed.metrics.compression_ratio, 0.5)
        self.assertIn("2026-11-24", compressed.system_prompt)
        self.assertIn("软件工程实验室", compressed.system_prompt)
        self.assertGreaterEqual(compressed.metrics.l1_compacted_tools, 2)

    def test_session_store_user_isolation(self):
        with self.Session() as db:
            rec1 = SessionStore.get_or_create(db, user_id=1, session_id="shared_sid")
            SessionStore.save_turn(db, rec1, ReservationSlotState(lab_id=8, stage="COLLECTING"), "摘要", [])
            rec2 = SessionStore.get_or_create(db, user_id=2, session_id="shared_sid")
            self.assertNotEqual(rec2.session_id, "shared_sid")
            self.assertEqual(SessionStore.load_slot_state(rec1).lab_id, 8)
            self.assertIsNone(SessionStore.load_slot_state(rec2).lab_id)


if __name__ == "__main__":
    unittest.main()
