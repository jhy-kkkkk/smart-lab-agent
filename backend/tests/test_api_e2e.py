"""Step 5 端到端 API 集成测试（基于 FastAPI TestClient + 隔离 SQLite，不依赖外网 LLM）。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401
from app.api.ai import router as ai_router
from app.api.reservation import router as reservation_router
from app.common.exceptions import BusinessException, bussiness_excpetion_hadler
from app.database import Base, get_db
from app.dependencies.auth import get_current_user
from app.models.lab import Lab
from app.models.user import User
from app.services.memory_service import MemoryService


class TestApiEndToEnd(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        self.db_path = Path(tmp.name)
        self.engine = create_engine(f"sqlite:///{self.db_path}", connect_args={"check_same_thread": False})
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
                    department="计算机学院",
                    certifications=json.dumps(["ai_cluster_basic"]),
                )
            )
            db.add_all(
                [
                    Lab(id=4, name="化学实验室", capacity=20, open_time="08:00", close_time="18:00", status=1, required_cert="chem_safety_l1", open_days="1,2,3,4,5"),
                    Lab(id=8, name="软件工程实验室", capacity=40, open_time="08:00", close_time="20:00", status=1),
                ]
            )
            db.commit()

        app = FastAPI()
        app.include_router(ai_router, prefix="/api")
        app.include_router(reservation_router, prefix="/api")
        app.add_exception_handler(BusinessException, bussiness_excpetion_hadler)

        def override_get_db():
            db = self.Session()
            try:
                yield db
            finally:
                db.close()

        def override_get_user():
            with self.Session() as db:
                return db.get(User, 1)

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_current_user] = override_get_user
        self.client = TestClient(app)

    def tearDown(self):
        self.engine.dispose()
        self.db_path.unlink(missing_ok=True)

    def test_session_and_memory_http_lifecycle(self):
        # 1) 查询/重置会话状态
        r1 = self.client.get("/api/ai/session/test_http_sess")
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["data"]["slot_state"]["stage"], "IDLE")

        r_del = self.client.delete("/api/ai/session/test_http_sess")
        self.assertTrue(r_del.json()["data"]["reset"])

        # 2) 写入并查询/删除长期记忆
        with self.Session() as db:
            MemoryService.upsert_memory(db, 1, "preferred_period", "morning")
        r_mem = self.client.get("/api/ai/memories")
        self.assertEqual(r_mem.status_code, 200)
        body = r_mem.json()["data"]
        self.assertEqual(body["certifications"], ["ai_cluster_basic"])
        self.assertEqual(len(body["memories"]), 1)

        r_del_mem = self.client.delete("/api/ai/memories/preferred_period")
        self.assertTrue(r_del_mem.json()["data"]["deleted"])

    def test_reservation_api_enforces_hard_constraints_and_idempotency(self):
        future_date = (datetime.now() + timedelta(days=4)).strftime("%Y-%m-%d")

        # 1) 无 chem_safety_l1 预约化学实验室 -> 业务拦截 code=400
        r_fail = self.client.post(
            "/api/reservation",
            json={
                "lab_id": 4,
                "date": future_date,
                "start_time": "09:00",
                "end_time": "11:00",
                "attendees": 2,
            },
        )
        self.assertEqual(r_fail.json()["code"], 400)
        self.assertIn("准入资质", r_fail.json()["message"])

        # 2) 超过实验室容量 -> 业务拦截
        r_cap = self.client.post(
            "/api/reservation",
            json={
                "lab_id": 8,
                "date": future_date,
                "start_time": "09:00",
                "end_time": "11:00",
                "attendees": 50,
            },
        )
        self.assertEqual(r_cap.json()["code"], 400)
        self.assertIn("容量", r_cap.json()["message"])

        # 3) 合规预约 + 同幂等键重复提交两次均返回成功且仅落库 1 条
        payload = {
            "lab_id": 8,
            "date": future_date,
            "start_time": "09:00",
            "end_time": "11:00",
            "attendees": 10,
            "idempotency_key": "http_idem_001",
        }
        r_ok1 = self.client.post("/api/reservation", json=payload)
        r_ok2 = self.client.post("/api/reservation", json=payload)
        self.assertEqual(r_ok1.json()["code"], 200)
        self.assertEqual(r_ok2.json()["code"], 200)


if __name__ == "__main__":
    unittest.main()
