"""Step 0 幂等数据库迁移与种子数据脚本。

兼容 MySQL 与 SQLite：
1. 自动检测并为 users / labs / equipments / reservations 补齐升级字段；
2. 自动创建 chat_sessions / user_memories / reservation_slot_locks 新表；
3. 为现有 8 个实验室、32 台设备和测试用户回填资质、开放星期与同品类标签（幂等安全）。

运行方式（在 backend 目录）：
    python scripts/migrate_and_seed.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from sqlalchemy import inspect, text

import app.models  # noqa: F401
from app.database import Base, SessionLocal, engine
from app.models.equipment import Equipment
from app.models.lab import Lab
from app.models.user import User

COLUMN_MIGRATIONS: list[tuple[str, str, str, str]] = [
    # (table_name, column_name, mysql_ddl, sqlite_ddl)
    (
        "users",
        "department",
        "ALTER TABLE users ADD COLUMN department VARCHAR(100) NULL COMMENT '所属院系/课题组'",
        "ALTER TABLE users ADD COLUMN department VARCHAR(100)",
    ),
    (
        "users",
        "certifications",
        "ALTER TABLE users ADD COLUMN certifications TEXT NOT NULL COMMENT '已通过资质JSON'",
        "ALTER TABLE users ADD COLUMN certifications TEXT NOT NULL DEFAULT '[]'",
    ),
    (
        "labs",
        "category",
        "ALTER TABLE labs ADD COLUMN category VARCHAR(50) NULL COMMENT '实验室类别'",
        "ALTER TABLE labs ADD COLUMN category VARCHAR(50)",
    ),
    (
        "labs",
        "required_cert",
        "ALTER TABLE labs ADD COLUMN required_cert VARCHAR(100) NULL COMMENT '准入资质编码'",
        "ALTER TABLE labs ADD COLUMN required_cert VARCHAR(100)",
    ),
    (
        "labs",
        "open_days",
        "ALTER TABLE labs ADD COLUMN open_days VARCHAR(50) NOT NULL DEFAULT '1,2,3,4,5,6,7' COMMENT '开放星期'",
        "ALTER TABLE labs ADD COLUMN open_days VARCHAR(50) NOT NULL DEFAULT '1,2,3,4,5,6,7'",
    ),
    (
        "equipments",
        "category",
        "ALTER TABLE equipments ADD COLUMN category VARCHAR(50) NULL COMMENT '设备品类编码'",
        "ALTER TABLE equipments ADD COLUMN category VARCHAR(50)",
    ),
    (
        "equipments",
        "required_cert",
        "ALTER TABLE equipments ADD COLUMN required_cert VARCHAR(100) NULL COMMENT '操作准入资质编码'",
        "ALTER TABLE equipments ADD COLUMN required_cert VARCHAR(100)",
    ),
    (
        "equipments",
        "max_duration_hours",
        "ALTER TABLE equipments ADD COLUMN max_duration_hours INT NOT NULL DEFAULT 4 COMMENT '单次最大预约时长(小时)'",
        "ALTER TABLE equipments ADD COLUMN max_duration_hours INTEGER NOT NULL DEFAULT 4",
    ),
    (
        "reservations",
        "attendees",
        "ALTER TABLE reservations ADD COLUMN attendees INT NOT NULL DEFAULT 1 COMMENT '预约人数'",
        "ALTER TABLE reservations ADD COLUMN attendees INTEGER NOT NULL DEFAULT 1",
    ),
    (
        "reservations",
        "idempotency_key",
        "ALTER TABLE reservations ADD COLUMN idempotency_key VARCHAR(64) NULL UNIQUE COMMENT '幂等防重键'",
        "ALTER TABLE reservations ADD COLUMN idempotency_key VARCHAR(64)",
    ),
]


def run_schema_migration(target_engine=engine) -> list[str]:
    """幂等补齐缺失列并创建新表，返回执行过的 DDL 列表。"""
    inspector = inspect(target_engine)
    dialect = target_engine.dialect.name
    executed: list[str] = []

    # 先创建不存在的新表
    Base.metadata.create_all(bind=target_engine)

    existing_tables = set(inspector.get_table_names())
    with target_engine.begin() as conn:
        for table, col, mysql_ddl, sqlite_ddl in COLUMN_MIGRATIONS:
            if table not in existing_tables:
                continue
            cols = {c["name"] for c in inspector.get_columns(table)}
            if col in cols:
                continue
            ddl = mysql_ddl if dialect == "mysql" else sqlite_ddl
            # MySQL TEXT 列不能带 DEFAULT，先允许 NULL 再回填 '[]' 再改 NOT NULL
            if dialect == "mysql" and table == "users" and col == "certifications":
                conn.execute(
                    text(
                        "ALTER TABLE users ADD COLUMN certifications TEXT NULL COMMENT '已通过资质JSON'"
                    )
                )
                conn.execute(
                    text("UPDATE users SET certifications = '[]' WHERE certifications IS NULL")
                )
                conn.execute(
                    text(
                        "ALTER TABLE users MODIFY COLUMN certifications TEXT NOT NULL COMMENT '已通过资质JSON'"
                    )
                )
                executed.append("users.certifications (mysql safe backfill)")
            else:
                conn.execute(text(ddl))
                executed.append(f"{table}.{col}")

    return executed


LAB_METADATA_RULES = {
    "智能实验室": {"category": "computing", "required_cert": None, "open_days": "1,2,3,4,5,6,7"},
    "科學实验室": {"category": "electronics", "required_cert": None, "open_days": "1,2,3,4,5,6"},
    "計網实验室": {"category": "physics", "required_cert": None, "open_days": "1,2,3,4,5,6,7"},
    "化学实验室": {"category": "chemistry", "required_cert": "chem_safety_l1", "open_days": "1,2,3,4,5"},
    "生物实验室": {"category": "biology", "required_cert": "bio_safety_l1", "open_days": "1,2,3,4,5"},
    "人工智能实验室": {"category": "computing", "required_cert": None, "open_days": "1,2,3,4,5,6,7"},
    "机器人实验室": {"category": "robotics", "required_cert": "robot_safety", "open_days": "1,2,3,4,5,6"},
    "软件工程实验室": {"category": "computing", "required_cert": None, "open_days": "1,2,3,4,5,6,7"},
}

EQUIPMENT_KEYWORD_RULES: list[tuple[str, dict]] = [
    ("RTX4090", {"category": "gpu", "required_cert": "ai_cluster_basic", "max_duration_hours": 4}),
    ("GPU 训练服务器", {"category": "gpu", "required_cert": "ai_cluster_basic", "max_duration_hours": 6}),
    ("深度相机", {"category": "depth_camera", "required_cert": None, "max_duration_hours": 4}),
    ("开发主机", {"category": "workstation", "required_cert": None, "max_duration_hours": 4}),
    ("标注工作站", {"category": "workstation", "required_cert": None, "max_duration_hours": 4}),
    ("投影仪", {"category": "projector", "required_cert": None, "max_duration_hours": 4}),
    ("离心机", {"category": "centrifuge", "required_cert": "chem_safety_l1", "max_duration_hours": 2}),
    ("氦氖激光器", {"category": "laser", "required_cert": "laser_safety", "max_duration_hours": 3}),
    ("UR5 机械臂", {"category": "robot_arm", "required_cert": "robot_safety", "max_duration_hours": 3}),
    ("Livox 激光雷达", {"category": "lidar", "required_cert": "robot_safety", "max_duration_hours": 4}),
    ("Jetson Orin", {"category": "edge_ai", "required_cert": None, "max_duration_hours": 4}),
    ("示波器", {"category": "electronics_meter", "required_cert": None, "max_duration_hours": 4}),
    ("显微镜", {"category": "microscope", "required_cert": "bio_safety_l1", "max_duration_hours": 3}),
    ("PCR 仪", {"category": "pcr", "required_cert": "bio_safety_l1", "max_duration_hours": 4}),
    ("通风橱", {"category": "fume_hood", "required_cert": "chem_safety_l1", "max_duration_hours": 4}),
]

USER_SEED_PROFILES = {
    "aaa": {
        "department": "计算机学院·大三本科生",
        "certifications": ["ai_cluster_basic"],
    },
    "bbb": {
        "department": "交叉信息研究院·硕士生",
        "certifications": [
            "ai_cluster_basic",
            "chem_safety_l1",
            "bio_safety_l1",
            "robot_safety",
            "laser_safety",
        ],
    },
    "ccc": {
        "department": "自动化系·本科生",
        "certifications": ["ai_cluster_basic", "robot_safety", "chem_safety_l1"],
    },
    "admin": {
        "department": "实验室资产管理处",
        "certifications": [
            "ai_cluster_basic",
            "chem_safety_l1",
            "bio_safety_l1",
            "robot_safety",
            "laser_safety",
        ],
    },
}


def backfill_metadata(session_factory=SessionLocal) -> dict[str, int]:
    """幂等回填实验室、设备与用户资质元数据。"""
    updated = {"labs": 0, "equipments": 0, "users": 0}
    with session_factory() as db:
        for lab in db.query(Lab).all():
            rule = LAB_METADATA_RULES.get(lab.name)
            if rule:
                lab.category = rule["category"]
                lab.required_cert = rule["required_cert"]
                lab.open_days = rule["open_days"]
                updated["labs"] += 1

        for eq in db.query(Equipment).all():
            matched = False
            for kw, rule in EQUIPMENT_KEYWORD_RULES:
                if kw in eq.name:
                    eq.category = rule["category"]
                    eq.required_cert = rule["required_cert"]
                    eq.max_duration_hours = rule["max_duration_hours"]
                    matched = True
                    break
            if not matched and not eq.category:
                eq.category = "general"
            updated["equipments"] += 1

        for user in db.query(User).all():
            profile = USER_SEED_PROFILES.get(user.username)
            if profile:
                user.department = profile["department"]
                user.certifications = json.dumps(profile["certifications"], ensure_ascii=False)
                updated["users"] += 1
            elif not user.certifications:
                user.certifications = "[]"

        db.commit()
    return updated


def main():
    ddls = run_schema_migration(engine)
    stats = backfill_metadata(SessionLocal)
    print(
        json.dumps(
            {"migrated_columns": ddls, "backfilled": stats},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
