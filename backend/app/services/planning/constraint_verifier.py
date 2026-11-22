"""确定性硬约束核验引擎（ConstraintVerifier）。

100% 基于数据库实时状态执行确定性硬约束检查（零 LLM 猜测），被规划器与真实落库接口共同复用，
保证“规划通过的方案”与“数据库实际允许落库的规则”口径 100% 一致。

覆盖 8 大硬约束维度：
1. 时间合法性（日期格式、非过去时间、end_time > start_time、最短 30 分钟、单次时长上限）
2. 实验室开放状态（status == 1）
3. 营业星期限制（open_days，如化学/生物室周末不开放、机器人室周日检修）
4. 营业时段边界（open_time <= start_time < end_time <= close_time）
5. 人数容量硬约束（attendees <= lab.capacity）
6. 设备状态与归属（status == 1 且 equipment.lab_id == lab_id）
7. 用户准入资质（lab.required_cert & equipment.required_cert ⊆ user.certifications）
8. 资源占用与库存联动互斥（整间包场 vs 单台设备互斥 + 多台设备 quantity 并发余量计数）
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.models.equipment import Equipment
from app.models.lab import Lab
from app.models.reservation import Reservation
from app.models.user import User

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^\d{2}:\d{2}$")

DEFAULT_LAB_MAX_HOURS = 4
MIN_DURATION_MINUTES = 30
MAX_ADVANCE_DAYS = 30

CERT_LABELS = {
    "chem_safety_l1": "化学安全一级资质（chem_safety_l1）",
    "bio_safety_l1": "生物安全一级资质（bio_safety_l1）",
    "robot_safety": "机器人协作安全资质（robot_safety）",
    "laser_safety": "激光辐射防护资质（laser_safety）",
    "ai_cluster_basic": "高性能计算规范资质（ai_cluster_basic）",
}


class ReservationSpec(BaseModel):
    lab_id: int
    date: str
    start_time: str
    end_time: str
    equipment_id: int | None = None
    attendees: int = Field(default=1, ge=1, le=200)


class ConstraintViolation(BaseModel):
    code: str
    message: str
    severity: str = "hard"
    details: dict[str, Any] = Field(default_factory=dict)


class VerificationReport(BaseModel):
    feasible: bool
    violations: list[ConstraintViolation] = Field(default_factory=list)
    violation_codes: list[str] = Field(default_factory=list)
    lab_name: str | None = None
    equipment_name: str | None = None
    remaining_quantity: int | None = None

    def summary_text(self) -> str:
        if self.feasible:
            return "所有硬约束核验通过"
        return "；".join(v.message for v in self.violations)


def time_to_minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def minutes_to_time(total_minutes: int) -> str:
    h = total_minutes // 60
    m = total_minutes % 60
    return f"{h:02d}:{m:02d}"


def parse_user_certs(user: User | None) -> set[str]:
    if user is None:
        return set()
    raw = getattr(user, "certifications", None) or "[]"
    if isinstance(raw, (list, set, tuple)):
        return {str(x).strip() for x in raw if str(x).strip()}
    try:
        arr = json.loads(raw)
        if isinstance(arr, list):
            return {str(x).strip() for x in arr if str(x).strip()}
    except Exception:
        pass
    return {x.strip() for x in str(raw).split(",") if x.strip()}


def parse_open_days(open_days: str | None) -> set[int]:
    if not open_days:
        return {1, 2, 3, 4, 5, 6, 7}
    result: set[int] = set()
    for part in str(open_days).split(","):
        part = part.strip()
        if part.isdigit():
            d = int(part)
            if 1 <= d <= 7:
                result.add(d)
    return result or {1, 2, 3, 4, 5, 6, 7}


class ConstraintVerifier:
    """无状态确定性硬约束核验器。"""

    @staticmethod
    def verify(
        db: Session,
        current_user: User,
        spec: ReservationSpec,
        *,
        now: datetime | None = None,
        enforce_advance_window: bool = False,
        ignore_reservation_id: int | None = None,
        lock_current_read: bool = False,
    ) -> VerificationReport:
        ref = now or datetime.now()
        violations: list[ConstraintViolation] = []

        # 1. 日期与时间格式及基础边界检查
        valid_date = bool(_DATE_RE.match(spec.date or ""))
        valid_start = bool(_TIME_RE.match(spec.start_time or ""))
        valid_end = bool(_TIME_RE.match(spec.end_time or ""))
        parsed_date: datetime | None = None

        if not valid_date:
            violations.append(
                ConstraintViolation(
                    code="TIME_INVALID",
                    message=f"预约日期格式非法（{spec.date}），应为 YYYY-MM-DD",
                )
            )
        else:
            try:
                parsed_date = datetime.strptime(spec.date, "%Y-%m-%d")
            except ValueError:
                violations.append(
                    ConstraintViolation(
                        code="TIME_INVALID",
                        message=f"预约日期不存在（{spec.date}）",
                    )
                )

        if not valid_start or not valid_end:
            violations.append(
                ConstraintViolation(
                    code="TIME_INVALID",
                    message=f"起止时间格式非法（{spec.start_time} - {spec.end_time}），应为 HH:MM",
                )
            )

        duration_min = 0
        if parsed_date is not None and valid_start and valid_end:
            current_date = ref.strftime("%Y-%m-%d")
            current_time = ref.strftime("%H:%M")
            start_min = time_to_minutes(spec.start_time)
            end_min = time_to_minutes(spec.end_time)
            duration_min = end_min - start_min

            if spec.date < current_date:
                violations.append(
                    ConstraintViolation(
                        code="TIME_PAST",
                        message="预约日期不能早于当前日期",
                    )
                )
            elif spec.date == current_date and spec.start_time < current_time:
                violations.append(
                    ConstraintViolation(
                        code="TIME_PAST",
                        message="当天预约开始时间不能早于当前时刻",
                    )
                )

            if enforce_advance_window and parsed_date.date() > (ref.date() + timedelta(days=MAX_ADVANCE_DAYS)):
                violations.append(
                    ConstraintViolation(
                        code="TIME_TOO_FAR",
                        message=f"最多仅支持提前 {MAX_ADVANCE_DAYS} 天预约",
                    )
                )

            if end_min <= start_min:
                violations.append(
                    ConstraintViolation(
                        code="ZERO_OR_NEGATIVE_DURATION",
                        message="预约结束时间必须严格晚于开始时间（禁止 0 时长预约）",
                    )
                )
            elif duration_min < MIN_DURATION_MINUTES:
                violations.append(
                    ConstraintViolation(
                        code="DURATION_TOO_SHORT",
                        message=f"单次预约最短时长为 {MIN_DURATION_MINUTES} 分钟",
                    )
                )

        # 2. 实验室存在性与开放状态
        lab = db.query(Lab).filter(Lab.id == spec.lab_id).first()
        if lab is None:
            violations.append(
                ConstraintViolation(
                    code="LAB_NOT_FOUND",
                    message=f"实验室（ID:{spec.lab_id}）不存在",
                )
            )
            return VerificationReport(
                feasible=False,
                violations=violations,
                violation_codes=list(dict.fromkeys(v.code for v in violations)),
            )

        if lab.status != 1:
            violations.append(
                ConstraintViolation(
                    code="LAB_UNAVAILABLE",
                    message=f"{lab.name}（ID:{lab.id}）当前已关闭维护，暂停预约",
                    details={"lab_id": lab.id, "category": lab.category},
                )
            )

        # 3. 营业星期与开放时段边界
        if parsed_date is not None:
            iso_weekday = parsed_date.isoweekday()  # 1=周一 .. 7=周日
            allowed_days = parse_open_days(lab.open_days)
            if iso_weekday not in allowed_days:
                wd_cn = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][iso_weekday - 1]
                violations.append(
                    ConstraintViolation(
                        code="OPEN_DAY_CLOSED",
                        message=f"{lab.name}在{wd_cn}（{spec.date}）不开放（开放日：{lab.open_days}）",
                        details={"weekday": iso_weekday, "open_days": lab.open_days},
                    )
                )

        if valid_start and valid_end:
            if lab.open_time and spec.start_time < lab.open_time:
                violations.append(
                    ConstraintViolation(
                        code="OPEN_TIME_EXCEEDED",
                        message=f"预约开始时间 {spec.start_time} 早于{lab.name}开放时间 {lab.open_time}",
                        details={"open_time": lab.open_time, "close_time": lab.close_time},
                    )
                )
            if lab.close_time and spec.end_time > lab.close_time:
                violations.append(
                    ConstraintViolation(
                        code="OPEN_TIME_EXCEEDED",
                        message=f"预约结束时间 {spec.end_time} 晚于{lab.name}关闭时间 {lab.close_time}",
                        details={"open_time": lab.open_time, "close_time": lab.close_time},
                    )
                )

        # 4. 人数容量硬约束
        if lab.capacity and spec.attendees > lab.capacity:
            violations.append(
                ConstraintViolation(
                    code="CAPACITY_EXCEEDED",
                    message=f"预约人数（{spec.attendees}人）超过{lab.name}额定安全容量（{lab.capacity}人）",
                    details={"attendees": spec.attendees, "capacity": lab.capacity, "category": lab.category},
                )
            )

        # 5. 设备存在性、归属、状态与单次时长上限
        equipment: Equipment | None = None
        max_hours = DEFAULT_LAB_MAX_HOURS
        if spec.equipment_id is not None:
            equipment = db.query(Equipment).filter(Equipment.id == spec.equipment_id).first()
            if equipment is None:
                violations.append(
                    ConstraintViolation(
                        code="EQUIPMENT_NOT_FOUND",
                        message=f"设备（ID:{spec.equipment_id}）不存在",
                    )
                )
            else:
                if equipment.lab_id != lab.id:
                    violations.append(
                        ConstraintViolation(
                            code="EQUIPMENT_LAB_MISMATCH",
                            message=f"设备 {equipment.name} 不属于所选的 {lab.name}",
                            details={"actual_lab_id": equipment.lab_id},
                        )
                    )
                if equipment.status != 1:
                    violations.append(
                        ConstraintViolation(
                            code="EQUIPMENT_UNAVAILABLE",
                            message=f"{lab.name}的设备 {equipment.name}（ID:{equipment.id}）当前正在维修停用",
                            details={"equipment_id": equipment.id, "category": equipment.category},
                        )
                    )
                if equipment.max_duration_hours:
                    max_hours = equipment.max_duration_hours

        if duration_min > max_hours * 60:
            target_label = equipment.name if equipment else lab.name
            violations.append(
                ConstraintViolation(
                    code="DURATION_EXCEEDED",
                    message=f"单次预约时长（{duration_min / 60:.1f}小时）超过 {target_label} 允许上限（{max_hours}小时）",
                    details={"duration_minutes": duration_min, "max_hours": max_hours},
                )
            )

        # 6. 用户准入资质硬约束（实验室资质 + 设备资质）
        user_certs = parse_user_certs(current_user)
        required_certs: list[str] = []
        if lab.required_cert:
            required_certs.append(lab.required_cert)
        if equipment is not None and equipment.required_cert and equipment.required_cert not in required_certs:
            required_certs.append(equipment.required_cert)

        missing_certs = [c for c in required_certs if c not in user_certs]
        if missing_certs:
            desc = "、".join(CERT_LABELS.get(c, c) for c in missing_certs)
            violations.append(
                ConstraintViolation(
                    code="CERT_MISSING",
                    message=f"当前账号缺少准入资质：{desc}，无法预约该资源",
                    details={"missing_certs": missing_certs, "user_certs": sorted(user_certs)},
                )
            )

        # 7. 数据库实时资源占用与设备-实验室联动互斥检查
        remaining_qty: int | None = None
        if parsed_date is not None and valid_start and valid_end and duration_min > 0:
            overlap_q = db.query(Reservation).filter(
                Reservation.lab_id == lab.id,
                Reservation.date == spec.date,
                Reservation.status.in_([0, 1]),
                Reservation.start_time < spec.end_time,
                Reservation.end_time > spec.start_time,
            )
            if ignore_reservation_id is not None:
                overlap_q = overlap_q.filter(Reservation.id != ignore_reservation_id)
            # 高并发锁内检查：在 MySQL InnoDB REPEATABLE READ 下使用当前读（FOR UPDATE），
            # 避免同一 Session 先前查 user 时开启的旧 MVCC 快照漏读其他事务刚提交的预约
            bind = db.get_bind()
            if lock_current_read and bind is not None and bind.dialect.name == "mysql":
                overlap_q = overlap_q.with_for_update()
            overlaps = overlap_q.all()

            whole_room_overlaps = [r for r in overlaps if r.equipment_id is None]
            any_equipment_overlaps = [r for r in overlaps if r.equipment_id is not None]

            if spec.equipment_id is None:
                # 预约整间实验室：既不能与已有整间包场冲突，也不能与该时段已有单台设备占用冲突（§2.3 联动互斥）
                if whole_room_overlaps:
                    violations.append(
                        ConstraintViolation(
                            code="LAB_WHOLE_ROOM_CONFLICT",
                            message=f"{lab.name}在 {spec.date} {spec.start_time}-{spec.end_time} 已被整间包场预约",
                            details={"conflict_count": len(whole_room_overlaps)},
                        )
                    )
                elif any_equipment_overlaps:
                    violations.append(
                        ConstraintViolation(
                            code="EQUIPMENT_OCCUPIES_LAB_CONFLICT",
                            message=(
                                f"{lab.name}在 {spec.date} {spec.start_time}-{spec.end_time} "
                                f"已有 {len(any_equipment_overlaps)} 笔单台设备占用，按联动互斥规则不可再包场预约整间实验室"
                            ),
                            details={"conflict_count": len(any_equipment_overlaps)},
                        )
                    )
            elif equipment is not None:
                # 预约具体设备：若整间实验室已被包场则冲突；否则按 equipment.quantity 统计并发余量
                if whole_room_overlaps:
                    violations.append(
                        ConstraintViolation(
                            code="LAB_WHOLE_ROOM_CONFLICT",
                            message=(
                                f"{lab.name}在 {spec.date} {spec.start_time}-{spec.end_time} "
                                "已被整间包场占用，该时段内无法单独预约室内设备"
                            ),
                            details={"conflict_count": len(whole_room_overlaps)},
                        )
                    )
                else:
                    same_eq_count = sum(1 for r in overlaps if r.equipment_id == equipment.id)
                    total_qty = max(1, int(equipment.quantity or 1))
                    remaining_qty = max(0, total_qty - same_eq_count)
                    if same_eq_count >= total_qty:
                        violations.append(
                            ConstraintViolation(
                                code="EQUIPMENT_QUANTITY_FULL",
                                message=(
                                    f"{lab.name}的 {equipment.name} 在 {spec.date} "
                                    f"{spec.start_time}-{spec.end_time} 库存已满（已占 {same_eq_count}/{total_qty} 台）"
                                ),
                                details={
                                    "occupied": same_eq_count,
                                    "quantity": total_qty,
                                    "category": equipment.category,
                                },
                            )
                        )

        codes = list(dict.fromkeys(v.code for v in violations))
        return VerificationReport(
            feasible=len(violations) == 0,
            violations=violations,
            violation_codes=codes,
            lab_name=lab.name,
            equipment_name=equipment.name if equipment else None,
            remaining_quantity=remaining_qty,
        )
