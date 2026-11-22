"""长期用户画像记忆服务（MemoryService）。

核心机制：
1. 双源写入与强化：
   - 显式偏好提取：从多轮对话中捕获长期偏好声明（如“我以后尽量约上午”“我们课题组通常 6 人”“我常用人工智能实验室”）；
   - 隐式习惯沉淀：每次预约成功落库后自动强化常用实验室、常用设备、偏好时段与常规人数；
2. 时间衰减加权召回：
   effective_score = confidence * (1 + 0.1 * min(hit_count - 1, 5)) * exp(-0.02 * days_since_last_use)
3. 双路消费：
   - 生成紧凑记忆文本注入 System Context（辅助默认槽位建议）；
   - 输出结构化 `planner_preferences`（preferred_lab_ids / preferred_period）直接参与 Step 3 Top-3 方案排序打分；
4. 透明可控：提供查询、单条删除与一键清空接口。
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.models.lab import Lab
from app.models.user import User
from app.models.user_memory import UserMemory
from app.services.planning.constraint_verifier import parse_user_certs
from app.services.state.slot_state import _cn_to_int

# 显式偏好提取规则
_PREF_MORNING_RE = re.compile(r"(?:以后|平时|一般|通常|习惯|尽量|更喜欢|偏好).{0,8}(?:上午|早上)")
_PREF_AFTERNOON_RE = re.compile(r"(?:以后|平时|一般|通常|习惯|尽量|更喜欢|偏好).{0,8}(?:下午|午后)")
_PREF_ATTENDEES_RE = re.compile(
    r"(?:我们(?:课题组|小组|团队)?|平时|一般|通常|每次).{0,6}(?:一般|通常|大多|基本|大约|有)?\s*([零〇一二两三四五六七八九十\d]{1,3})\s*(?:个|名|位)?人"
)
_PREF_LAB_TRIGGER_RE = re.compile(r"(?:常用|经常用|一般约|习惯约|平时用|最常用|都在)")

# 时间衰减系数（约 35 天半衰期）
DECAY_LAMBDA = 0.02


class MemoryService:
    @staticmethod
    def upsert_memory(
        db: Session,
        user_id: int,
        memory_key: str,
        memory_value: str,
        *,
        memory_type: str = "preference",
        confidence: float = 0.85,
        now: datetime | None = None,
    ) -> UserMemory:
        ref = now or datetime.now()
        rec = (
            db.query(UserMemory)
            .filter(UserMemory.user_id == user_id, UserMemory.memory_key == memory_key)
            .first()
        )
        if rec is None:
            rec = UserMemory(
                user_id=user_id,
                memory_type=memory_type,
                memory_key=memory_key,
                memory_value=memory_value,
                confidence=min(0.98, max(0.1, confidence)),
                hit_count=1,
                last_used_at=ref,
            )
            db.add(rec)
        else:
            if rec.memory_value == memory_value:
                rec.hit_count = (rec.hit_count or 1) + 1
                rec.confidence = min(0.98, round(max(rec.confidence, confidence) + 0.03, 3))
            else:
                # 偏好更新：保留新值并重置适度置信度
                rec.memory_value = memory_value
                rec.memory_type = memory_type
                rec.hit_count = 1
                rec.confidence = min(0.98, max(0.75, confidence))
            rec.last_used_at = ref
        db.commit()
        db.refresh(rec)
        return rec

    @classmethod
    def extract_and_upsert_from_text(
        cls,
        db: Session,
        user_id: int,
        user_text: str,
        *,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """从用户对话中捕获显式长期偏好并写入记忆表。"""
        text = (user_text or "").strip()
        if not text:
            return []

        captured: list[dict[str, Any]] = []

        if _PREF_MORNING_RE.search(text):
            rec = cls.upsert_memory(
                db, user_id, "preferred_period", "morning", memory_type="preference", confidence=0.92, now=now
            )
            captured.append({"key": rec.memory_key, "value": rec.memory_value})
        elif _PREF_AFTERNOON_RE.search(text):
            rec = cls.upsert_memory(
                db, user_id, "preferred_period", "afternoon", memory_type="preference", confidence=0.92, now=now
            )
            captured.append({"key": rec.memory_key, "value": rec.memory_value})

        m_att = _PREF_ATTENDEES_RE.search(text)
        if m_att:
            val = _cn_to_int(m_att.group(1))
            if val is not None and 1 <= val <= 100:
                rec = cls.upsert_memory(
                    db,
                    user_id,
                    "typical_attendees",
                    str(val),
                    memory_type="habit",
                    confidence=0.90,
                    now=now,
                )
                captured.append({"key": rec.memory_key, "value": rec.memory_value})

        if _PREF_LAB_TRIGGER_RE.search(text):
            labs = db.query(Lab).order_by(Lab.id.asc()).all()
            for lab in sorted(labs, key=lambda l: len(l.name or ""), reverse=True):
                if lab.name and lab.name in text:
                    val_json = json.dumps({"lab_id": lab.id, "lab_name": lab.name}, ensure_ascii=False)
                    rec = cls.upsert_memory(
                        db,
                        user_id,
                        "preferred_lab",
                        val_json,
                        memory_type="preference",
                        confidence=0.92,
                        now=now,
                    )
                    captured.append({"key": rec.memory_key, "value": lab.name})
                    break

        return captured

    @classmethod
    def record_reservation_habit(
        cls,
        db: Session,
        user_id: int,
        *,
        lab_id: int,
        lab_name: str,
        start_time: str,
        attendees: int = 1,
        equipment_id: int | None = None,
        equipment_name: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """预约成功落库后自动强化用户隐式使用习惯。"""
        cls.upsert_memory(
            db,
            user_id,
            "preferred_lab",
            json.dumps({"lab_id": lab_id, "lab_name": lab_name}, ensure_ascii=False),
            memory_type="habit",
            confidence=0.80,
            now=now,
        )
        if equipment_id and equipment_name:
            cls.upsert_memory(
                db,
                user_id,
                "preferred_equipment",
                json.dumps(
                    {"equipment_id": equipment_id, "equipment_name": equipment_name, "lab_id": lab_id},
                    ensure_ascii=False,
                ),
                memory_type="habit",
                confidence=0.78,
                now=now,
            )
        if start_time and ":" in start_time:
            hour = int(start_time.split(":")[0])
            period = "morning" if hour < 12 else "afternoon"
            # 仅在没有更高置信度显式偏好或偏好一致时更新
            existing = (
                db.query(UserMemory)
                .filter(UserMemory.user_id == user_id, UserMemory.memory_key == "preferred_period")
                .first()
            )
            if existing is None or existing.memory_type != "preference" or existing.memory_value == period:
                cls.upsert_memory(
                    db,
                    user_id,
                    "preferred_period",
                    period,
                    memory_type="habit",
                    confidence=0.75,
                    now=now,
                )
        if attendees and attendees >= 1:
            cls.upsert_memory(
                db,
                user_id,
                "typical_attendees",
                str(attendees),
                memory_type="habit",
                confidence=0.76,
                now=now,
            )

    @staticmethod
    def compute_effective_score(rec: UserMemory, now: datetime | None = None) -> float:
        ref = now or datetime.now()
        last = rec.last_used_at or ref
        days = max(0.0, (ref - last).total_seconds() / 86400.0)
        freq_boost = 1.0 + 0.1 * min(max(0, (rec.hit_count or 1) - 1), 5)
        decay = math.exp(-DECAY_LAMBDA * days)
        return round(float(rec.confidence or 0.8) * freq_boost * decay, 4)

    @classmethod
    def list_memories(
        cls,
        db: Session,
        user_id: int,
        *,
        top_k: int = 8,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        rows = db.query(UserMemory).filter(UserMemory.user_id == user_id).all()
        items: list[dict[str, Any]] = []
        for r in rows:
            eff = cls.compute_effective_score(r, now=now)
            items.append(
                {
                    "id": r.id,
                    "memory_type": r.memory_type,
                    "memory_key": r.memory_key,
                    "memory_value": r.memory_value,
                    "confidence": r.confidence,
                    "hit_count": r.hit_count,
                    "last_used_at": r.last_used_at.isoformat(timespec="seconds") if r.last_used_at else None,
                    "effective_score": eff,
                }
            )
        items.sort(key=lambda x: x["effective_score"], reverse=True)
        return items[:top_k]

    @classmethod
    def build_recall_bundle(
        cls,
        db: Session,
        current_user: User,
        *,
        top_k: int = 5,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """同时构建供 System Prompt 注入的画像摘要与供 Planner 排序加权的结构化偏好字典。"""
        memories = cls.list_memories(db, current_user.id, top_k=top_k, now=now)
        certs = sorted(parse_user_certs(current_user))
        dept = getattr(current_user, "department", None)

        planner_prefs: dict[str, Any] = {
            "preferred_lab_ids": [],
            "preferred_period": None,
            "typical_attendees": None,
        }
        lines: list[str] = []
        if dept:
            lines.append(f"- 院系/身份：{dept}")
        lines.append(f"- 已获安全资质：{', '.join(certs) if certs else '暂无专项资质'}")

        for item in memories:
            if item["effective_score"] < 0.25:
                continue
            k = item["memory_key"]
            v = item["memory_value"]
            if k == "preferred_lab":
                try:
                    obj = json.loads(v)
                    lid = obj.get("lab_id")
                    lname = obj.get("lab_name")
                    if lid:
                        planner_prefs["preferred_lab_ids"].append(int(lid))
                        lines.append(f"- 常用实验室：{lname}（ID:{lid}，命中{item['hit_count']}次）")
                except Exception:
                    pass
            elif k == "preferred_equipment":
                try:
                    obj = json.loads(v)
                    lines.append(f"- 常用设备：{obj.get('equipment_name')}（命中{item['hit_count']}次）")
                except Exception:
                    pass
            elif k == "preferred_period":
                planner_prefs["preferred_period"] = v
                cn = "上午" if v == "morning" else "下午"
                lines.append(f"- 偏好时段：{cn}（权重 {item['effective_score']:.2f}）")
            elif k == "typical_attendees":
                if str(v).isdigit():
                    planner_prefs["typical_attendees"] = int(v)
                lines.append(f"- 常规实验人数：{v} 人")
            else:
                lines.append(f"- {k}：{v}")

        return {
            "memories": memories,
            "planner_preferences": planner_prefs,
            "prompt_context": "\n".join(lines),
        }

    @staticmethod
    def delete_memory(db: Session, user_id: int, memory_key: str) -> bool:
        deleted = (
            db.query(UserMemory)
            .filter(UserMemory.user_id == user_id, UserMemory.memory_key == memory_key)
            .delete()
        )
        db.commit()
        return deleted > 0

    @staticmethod
    def clear_memories(db: Session, user_id: int) -> int:
        deleted = db.query(UserMemory).filter(UserMemory.user_id == user_id).delete()
        db.commit()
        return deleted
