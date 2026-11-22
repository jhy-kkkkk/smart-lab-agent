"""确定性候选池探测器与多维打分排序器（Candidate Pool & Ranker）。

铁律：任何候选方案进入候选池前，必须通过 `ConstraintVerifier.verify(...)` 的真实数据库二次硬核验
（`verified=True`），彻底杜绝 LLM 编造空闲时段或推荐不可执行方案。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.models.equipment import Equipment
from app.models.lab import Lab
from app.models.user import User
from app.services.planning.constraint_verifier import (
    DEFAULT_LAB_MAX_HOURS,
    MIN_DURATION_MINUTES,
    ConstraintVerifier,
    ReservationSpec,
    minutes_to_time,
    parse_open_days,
    time_to_minutes,
)


class AlternativeCandidate(BaseModel):
    option_id: int = 0
    lab_id: int
    lab_name: str
    equipment_id: int | None = None
    equipment_name: str | None = None
    date: str
    start_time: str
    end_time: str
    attendees: int = 1
    relaxation_type: str
    score: float = 0.0
    verified: bool = True
    remaining_quantity: int | None = None
    explanation: str = ""
    score_breakdown: dict[str, float] = Field(default_factory=dict)

    def dedup_key(self) -> tuple:
        return (self.lab_id, self.equipment_id, self.date, self.start_time, self.end_time)


def _safe_duration_minutes(spec: ReservationSpec, max_hours: int) -> int:
    try:
        dur = time_to_minutes(spec.end_time) - time_to_minutes(spec.start_time)
    except Exception:
        dur = 120
    if dur < MIN_DURATION_MINUTES:
        dur = 60
    max_min = max(MIN_DURATION_MINUTES, max_hours * 60)
    return min(dur, max_min)


def _try_verify_and_build(
    db: Session,
    current_user: User,
    *,
    lab: Lab,
    equipment: Equipment | None,
    date: str,
    start_time: str,
    end_time: str,
    attendees: int,
    relaxation_type: str,
    explanation: str,
    now: datetime | None = None,
) -> AlternativeCandidate | None:
    """严格硬约束终审守门：仅当数据库实时核验 feasible=True 时才构建候选对象。"""
    cand_spec = ReservationSpec(
        lab_id=lab.id,
        equipment_id=equipment.id if equipment else None,
        date=date,
        start_time=start_time,
        end_time=end_time,
        attendees=attendees,
    )
    report = ConstraintVerifier.verify(db, current_user, cand_spec, now=now)
    if not report.feasible:
        return None
    return AlternativeCandidate(
        lab_id=lab.id,
        lab_name=lab.name,
        equipment_id=equipment.id if equipment else None,
        equipment_name=equipment.name if equipment else None,
        date=date,
        start_time=start_time,
        end_time=end_time,
        attendees=attendees,
        relaxation_type=relaxation_type,
        verified=True,
        remaining_quantity=report.remaining_quantity,
        explanation=explanation,
    )


def probe_same_day_time_slots(
    db: Session,
    current_user: User,
    spec: ReservationSpec,
    *,
    now: datetime | None = None,
    step_minutes: int = 30,
    max_candidates: int = 6,
) -> list[AlternativeCandidate]:
    """探测原资源在目标日期内的所有无冲突合规时段（自动按偏移量由近到远排序）。"""
    lab = db.query(Lab).filter(Lab.id == spec.lab_id, Lab.status == 1).first()
    if lab is None:
        return []
    eq = (
        db.query(Equipment).filter(Equipment.id == spec.equipment_id, Equipment.status == 1).first()
        if spec.equipment_id is not None
        else None
    )
    if spec.equipment_id is not None and eq is None:
        return []

    max_hours = eq.max_duration_hours if (eq and eq.max_duration_hours) else DEFAULT_LAB_MAX_HOURS
    req_raw_dur = 0
    try:
        req_raw_dur = time_to_minutes(spec.end_time) - time_to_minutes(spec.start_time)
    except Exception:
        req_raw_dur = 120
    dur = _safe_duration_minutes(spec, max_hours)
    duration_clamped = req_raw_dur > dur

    open_min = time_to_minutes(lab.open_time or "08:00")
    close_min = time_to_minutes(lab.close_time or "18:00")
    try:
        target_start_min = time_to_minutes(spec.start_time)
    except Exception:
        target_start_min = open_min

    # 生成所有候选起止点，并按距离原期望开始时间的绝对偏移升序探测
    starts = list(range(open_min, close_min - dur + 1, step_minutes))
    starts.sort(key=lambda s: (abs(s - target_start_min), s))

    results: list[AlternativeCandidate] = []
    for s_min in starts:
        e_min = s_min + dur
        st_str = minutes_to_time(s_min)
        et_str = minutes_to_time(e_min)
        if st_str == spec.start_time and et_str == spec.end_time:
            continue
        shift = s_min - target_start_min
        if duration_clamped and shift == 0:
            reason = f"同日同时段起止，已按设备单次上限裁切为合规时长 {dur / 60:.1f} 小时"
        else:
            direction = "延后" if shift > 0 else "提前"
            reason = f"原资源同日邻近空闲时段（较期望{direction} {abs(shift)} 分钟），已通过硬约束核验"
            if duration_clamped:
                reason += f"（时长调整为上限 {dur / 60:.1f} 小时）"

        cand = _try_verify_and_build(
            db,
            current_user,
            lab=lab,
            equipment=eq,
            date=spec.date,
            start_time=st_str,
            end_time=et_str,
            attendees=spec.attendees,
            relaxation_type="same_day_time_shift" if not duration_clamped else "duration_adjusted",
            explanation=reason,
            now=now,
        )
        if cand is not None:
            results.append(cand)
            if len(results) >= max_candidates:
                break
    return results


def probe_same_category_alternatives(
    db: Session,
    current_user: User,
    spec: ReservationSpec,
    *,
    now: datetime | None = None,
    allow_cross_category_for_capacity: bool = False,
    allow_time_shift_fallback: bool = False,
    max_candidates: int = 6,
) -> list[AlternativeCandidate]:
    """探测同品类设备或同类/大容量开放实验室替代方案（支持跨室迁移与扩容）。"""
    orig_lab = db.query(Lab).filter(Lab.id == spec.lab_id).first()
    orig_eq = (
        db.query(Equipment).filter(Equipment.id == spec.equipment_id).first()
        if spec.equipment_id is not None
        else None
    )

    results: list[AlternativeCandidate] = []
    open_labs = db.query(Lab).filter(Lab.status == 1).order_by(Lab.id.asc()).all()
    labs_by_id = {l.id: l for l in open_labs}

    # 分支 A：原请求预约具体设备 -> 优先寻找同 category 的其他正常设备
    if orig_eq is not None:
        eq_query = db.query(Equipment).filter(Equipment.status == 1, Equipment.id != orig_eq.id)
        if orig_eq.category:
            same_cat_eqs = eq_query.filter(Equipment.category == orig_eq.category).all()
        else:
            same_cat_eqs = eq_query.filter(Equipment.name.ilike(f"%{orig_eq.name[:2]}%")).all()

        for eq in same_cat_eqs:
            lab = labs_by_id.get(eq.lab_id)
            if lab is None:
                continue
            max_h = eq.max_duration_hours or DEFAULT_LAB_MAX_HOURS
            dur = _safe_duration_minutes(spec, max_h)
            st = spec.start_time
            et = minutes_to_time(time_to_minutes(st) + dur) if _is_valid_hhmm(st) else spec.end_time
            cross_note = "跨室同类设备替代" if lab.id != spec.lab_id else "同室同类高性能替代设备"
            cand = _try_verify_and_build(
                db,
                current_user,
                lab=lab,
                equipment=eq,
                date=spec.date,
                start_time=st,
                end_time=et,
                attendees=spec.attendees,
                relaxation_type="same_category_equipment",
                explanation=f"{cross_note}：{lab.name}的 {eq.name}（{eq.spec or '同规格'}），原时段直接可用",
                now=now,
            )
            if cand is not None:
                results.append(cand)
            elif allow_time_shift_fallback:
                # Round 2：同品类设备同时段也忙时，允许在该替代设备上扫当日邻近时段
                shifted = probe_same_day_time_slots(
                    db,
                    current_user,
                    spec.model_copy(update={"lab_id": lab.id, "equipment_id": eq.id}),
                    now=now,
                    max_candidates=2,
                )
                for s_cand in shifted:
                    s_cand.relaxation_type = "same_category_and_time_shift"
                    s_cand.explanation = f"跨室同类替代+时段微调：{lab.name} {eq.name}（{s_cand.start_time}-{s_cand.end_time}）"
                    results.append(s_cand)
            if len(results) >= max_candidates:
                return results[:max_candidates]

    # 分支 B：原请求预约整间实验室（或设备找不到同品类替代且允许扩容跨室）
    if orig_eq is None or allow_cross_category_for_capacity:
        candidate_labs: list[Lab] = []
        # 优先同 category 且容量足够的实验室
        for lab in open_labs:
            if lab.id == spec.lab_id:
                continue
            if orig_lab and orig_lab.category and lab.category == orig_lab.category:
                candidate_labs.append(lab)
        if allow_cross_category_for_capacity:
            for lab in open_labs:
                if lab.id != spec.lab_id and lab not in candidate_labs:
                    candidate_labs.append(lab)

        # 容量越大、越接近需求的排前面
        candidate_labs.sort(key=lambda l: (l.capacity < spec.attendees, abs((l.capacity or 0) - spec.attendees)))

        for lab in candidate_labs:
            dur = _safe_duration_minutes(spec, DEFAULT_LAB_MAX_HOURS)
            st = spec.start_time if _is_valid_hhmm(spec.start_time) else (lab.open_time or "09:00")
            et = minutes_to_time(time_to_minutes(st) + dur)
            is_larger = orig_lab is not None and (lab.capacity or 0) > (orig_lab.capacity or 0)
            r_type = "larger_capacity_lab" if is_larger else "same_category_lab"
            note = (
                f"大容量替代实验室：{lab.name}（额定容量 {lab.capacity} 人，可容纳 {spec.attendees} 人）"
                if is_larger
                else f"同类开放实验室替代：{lab.name}（容量 {lab.capacity} 人），原时段空闲"
            )
            cand = _try_verify_and_build(
                db,
                current_user,
                lab=lab,
                equipment=None,
                date=spec.date,
                start_time=st,
                end_time=et,
                attendees=spec.attendees,
                relaxation_type=r_type,
                explanation=note,
                now=now,
            )
            if cand is not None:
                results.append(cand)
            elif allow_time_shift_fallback:
                shifted = probe_same_day_time_slots(
                    db,
                    current_user,
                    spec.model_copy(update={"lab_id": lab.id, "equipment_id": None}),
                    now=now,
                    max_candidates=2,
                )
                for s_cand in shifted:
                    s_cand.relaxation_type = "larger_capacity_and_time_shift" if is_larger else "same_category_and_time_shift"
                    s_cand.explanation = f"替代实验室+邻近时段：{lab.name}（容量 {lab.capacity} 人，{s_cand.start_time}-{s_cand.end_time}）"
                    results.append(s_cand)
            if len(results) >= max_candidates:
                break

    return results[:max_candidates]


def probe_nearby_days_slots(
    db: Session,
    current_user: User,
    spec: ReservationSpec,
    *,
    now: datetime | None = None,
    days_ahead: int = 3,
    allow_time_shift_on_next_days: bool = False,
    max_candidates: int = 6,
) -> list[AlternativeCandidate]:
    """向后顺延 +1 ~ +days_ahead 天，寻找原资源在开放日内的可用时段。"""
    lab = db.query(Lab).filter(Lab.id == spec.lab_id, Lab.status == 1).first()
    if lab is None:
        return []
    eq = (
        db.query(Equipment).filter(Equipment.id == spec.equipment_id, Equipment.status == 1).first()
        if spec.equipment_id is not None
        else None
    )
    if spec.equipment_id is not None and eq is None:
        return []

    try:
        base_dt = datetime.strptime(spec.date, "%Y-%m-%d")
    except Exception:
        base_dt = now or datetime.now()

    open_days = parse_open_days(lab.open_days)
    max_h = eq.max_duration_hours if (eq and eq.max_duration_hours) else DEFAULT_LAB_MAX_HOURS
    dur = _safe_duration_minutes(spec, max_h)
    st = spec.start_time if _is_valid_hhmm(spec.start_time) else (lab.open_time or "09:00")
    et = minutes_to_time(time_to_minutes(st) + dur)

    results: list[AlternativeCandidate] = []
    for offset in range(1, days_ahead + 1):
        dt = base_dt + timedelta(days=offset)
        if dt.isoweekday() not in open_days:
            continue
        date_str = dt.strftime("%Y-%m-%d")
        cand = _try_verify_and_build(
            db,
            current_user,
            lab=lab,
            equipment=eq,
            date=date_str,
            start_time=st,
            end_time=et,
            attendees=spec.attendees,
            relaxation_type="next_days_same_time",
            explanation=f"顺延 {offset} 天至开放日（{date_str}）原时段，资源空闲且合规",
            now=now,
        )
        if cand is not None:
            results.append(cand)
        elif allow_time_shift_on_next_days:
            shifted = probe_same_day_time_slots(
                db,
                current_user,
                spec.model_copy(update={"date": date_str}),
                now=now,
                max_candidates=2,
            )
            for s_cand in shifted:
                s_cand.relaxation_type = "next_days_time_shift"
                s_cand.explanation = f"顺延 {offset} 天（{date_str} {s_cand.start_time}-{s_cand.end_time}）邻近空闲时段"
                results.append(s_cand)
        if len(results) >= max_candidates:
            break

    return results[:max_candidates]


def probe_cert_free_alternatives(
    db: Session,
    current_user: User,
    spec: ReservationSpec,
    *,
    now: datetime | None = None,
    max_candidates: int = 6,
) -> list[AlternativeCandidate]:
    """当用户缺少准入资质时，优先找同品类免该资质设备，再找无需额外资质的替代工作站/实验室。"""
    results = probe_same_category_alternatives(
        db,
        current_user,
        spec,
        now=now,
        allow_cross_category_for_capacity=False,
        allow_time_shift_fallback=True,
        max_candidates=max_candidates,
    )
    for c in results:
        c.relaxation_type = "cert_free_alternative"
        c.explanation = f"免缺失资质替代：{c.explanation}"

    if len(results) >= max_candidates:
        return results[:max_candidates]

    # 若同品类没有免资质设备，则探测同实验室或通用计算类免资质替代资源（如标注工作站/开发主机/免资质实验室）
    open_labs = db.query(Lab).filter(Lab.status == 1).order_by(Lab.id.asc()).all()
    dur = _safe_duration_minutes(spec, DEFAULT_LAB_MAX_HOURS)
    st = spec.start_time if _is_valid_hhmm(spec.start_time) else "09:00"
    et = minutes_to_time(time_to_minutes(st) + dur)

    for lab in open_labs:
        # 优先尝试同实验室内的免资质设备（例如无 ai_cluster_basic 时在人工智能实验室改用标注工作站）
        eqs = (
            db.query(Equipment)
            .filter(Equipment.lab_id == lab.id, Equipment.status == 1, Equipment.required_cert.is_(None))
            .all()
        )
        for eq in eqs:
            if eq.id == spec.equipment_id:
                continue
            if lab.id != spec.lab_id and eq.category not in ("workstation", "depth_camera", "edge_ai"):
                continue
            cand = _try_verify_and_build(
                db,
                current_user,
                lab=lab,
                equipment=eq,
                date=spec.date,
                start_time=st,
                end_time=et,
                attendees=spec.attendees,
                relaxation_type="cert_free_downgrade",
                explanation=f"当前账号资质可直接预约的免门槛设备：{lab.name} {eq.name}（{eq.spec or '常规配置'}）",
                now=now,
            )
            if cand is not None:
                results.append(cand)
                if len(results) >= max_candidates:
                    return results[:max_candidates]

        # 或免资质整间实验室（满足人数容量）
        if not lab.required_cert and lab.id != spec.lab_id:
            cand = _try_verify_and_build(
                db,
                current_user,
                lab=lab,
                equipment=None,
                date=spec.date,
                start_time=st,
                end_time=et,
                attendees=spec.attendees,
                relaxation_type="cert_free_lab",
                explanation=f"无需专项准入资质的开放实验室：{lab.name}（容量 {lab.capacity} 人）",
                now=now,
            )
            if cand is not None:
                results.append(cand)
                if len(results) >= max_candidates:
                    return results[:max_candidates]

    return results[:max_candidates]


def _is_valid_hhmm(val: str | None) -> bool:
    if not val or ":" not in val:
        return False
    parts = val.split(":")
    return len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit()


def rank_and_select_top_k(
    spec: ReservationSpec,
    candidates: list[AlternativeCandidate],
    *,
    top_k: int = 3,
    user_preferences: dict[str, Any] | None = None,
) -> list[AlternativeCandidate]:
    """多维打分去重排序器：综合时间偏移、日期偏移、资源相似度与长期用户偏好输出 Top-K。"""
    prefs = user_preferences or {}
    pref_lab_ids = set(prefs.get("preferred_lab_ids") or [])
    pref_period = prefs.get("preferred_period")  # "morning" | "afternoon" | None

    try:
        orig_date = datetime.strptime(spec.date, "%Y-%m-%d").date()
    except Exception:
        orig_date = datetime.now().date()
    orig_start_min = time_to_minutes(spec.start_time) if _is_valid_hhmm(spec.start_time) else 540

    deduped: dict[tuple, AlternativeCandidate] = {}
    for cand in candidates:
        if not cand.verified:
            continue
        key = cand.dedup_key()
        if key in deduped:
            continue

        # 1. 日期偏移惩罚（每天 -8 分，上限 32）
        try:
            c_date = datetime.strptime(cand.date, "%Y-%m-%d").date()
            day_diff = abs((c_date - orig_date).days)
        except Exception:
            day_diff = 1
        date_penalty = min(32.0, day_diff * 8.0)

        # 2. 时段偏移惩罚（每 30 分钟 -2.5 分，上限 25）
        c_start_min = time_to_minutes(cand.start_time)
        time_diff_min = abs(c_start_min - orig_start_min)
        time_penalty = min(25.0, (time_diff_min / 30.0) * 2.5)

        # 3. 资源替换代价（优先保留原学科/原实验室；跨学科实验室仅作扩容/兜底替代）
        if cand.lab_id == spec.lab_id and cand.equipment_id == spec.equipment_id:
            resource_penalty = 0.0
        elif cand.relaxation_type == "same_category_equipment" and cand.lab_id == spec.lab_id:
            resource_penalty = 4.0
        elif cand.relaxation_type in ("same_category_equipment", "same_category_lab", "cert_free_alternative"):
            resource_penalty = 7.0
        elif cand.relaxation_type == "same_category_and_time_shift":
            resource_penalty = 11.0
        elif cand.relaxation_type in ("larger_capacity_lab", "larger_capacity_and_time_shift"):
            resource_penalty = 20.0
        else:
            resource_penalty = 22.0

        # 4. 长期用户偏好加成（为 Step 4 MemoryService 预留接口，上限 +10）
        pref_bonus = 0.0
        if cand.lab_id in pref_lab_ids:
            pref_bonus += 6.0
        if pref_period == "morning" and c_start_min < 12 * 60:
            pref_bonus += 4.0
        elif pref_period == "afternoon" and c_start_min >= 12 * 60:
            pref_bonus += 4.0

        final_score = round(max(1.0, min(100.0, 100.0 - date_penalty - time_penalty - resource_penalty + pref_bonus)), 2)
        cand.score = final_score
        cand.score_breakdown = {
            "base": 100.0,
            "date_penalty": -date_penalty,
            "time_penalty": -round(time_penalty, 2),
            "resource_penalty": -resource_penalty,
            "preference_bonus": pref_bonus,
        }
        deduped[key] = cand

    ranked = sorted(
        deduped.values(),
        key=lambda c: (c.score, c.date, c.start_time),
        reverse=True,
    )
    # 先按 score 降序，同分时优先日期更近、时间更早
    ranked = sorted(
        deduped.values(),
        key=lambda c: (-c.score, c.date, c.start_time, c.lab_id),
    )
    top = ranked[:top_k]
    for idx, item in enumerate(top, start=1):
        item.option_id = idx
    return top
