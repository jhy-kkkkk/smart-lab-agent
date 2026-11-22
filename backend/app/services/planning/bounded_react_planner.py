"""有界 ReAct（≤2 轮）冲突消解与确定性硬约束规划器（BoundedReActPlanner）。

核心工作流：
1. Step A（确定性初检）：调用 `ConstraintVerifier.verify`；若无冲突则 0 轮直接放行；
2. Step B（有界 ReAct 冲突消解循环，强制上限 `max_rounds = 2`）：
   - Round 1（定向松弛）：按冲突诊断码集合精准调度探测原语，将通过二次硬核验的方案写入候选池；
     若候选池已达 ≥3 个可执行方案，立即早停（1 轮结束）；
   - Round 2（仅当候选数 < 3 时触发）：自动扩大松弛半径（跨日 +5 天 / 替代资源+时段组合 / 跨类扩容 / 免资质降级）；
     达到 2 轮强制终止，彻底杜绝无界循环与长尾延迟；
3. Step C（终审排序输出 Top-3）：输出 100% 经过 `ConstraintVerifier` 二次核验的 Top-3 可执行方案，
   并记录完整可观测 `react_trace`（thought / actions / verified_added / elapsed_ms）。
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.models.user import User
from app.services.planning.candidate_pool import (
    AlternativeCandidate,
    probe_cert_free_alternatives,
    probe_nearby_days_slots,
    probe_same_category_alternatives,
    probe_same_day_time_slots,
    rank_and_select_top_k,
)
from app.services.planning.constraint_verifier import (
    ConstraintVerifier,
    ReservationSpec,
    VerificationReport,
)


class ReActStep(BaseModel):
    round_no: int
    thought: str
    actions: list[str] = Field(default_factory=list)
    verified_added: int = 0
    pool_size_after: int = 0
    elapsed_ms: float = 0.0


class ConflictPlanResult(BaseModel):
    feasible: bool
    original_request: ReservationSpec
    verification: VerificationReport
    rounds_used: int = 0
    max_rounds: int = 2
    early_stopped: bool = False
    total_candidates_verified: int = 0
    alternatives: list[AlternativeCandidate] = Field(default_factory=list)
    react_trace: list[ReActStep] = Field(default_factory=list)
    elapsed_ms: float = 0.0
    guidance: str = ""

    def to_slot_alternatives(self) -> list[dict[str, Any]]:
        """转换为可写入 ReservationSlotState.pending_alternatives 的标准字典列表。"""
        return [
            {
                "option_id": c.option_id,
                "lab_id": c.lab_id,
                "lab_name": c.lab_name,
                "equipment_id": c.equipment_id,
                "equipment_name": c.equipment_name,
                "date": c.date,
                "start_time": c.start_time,
                "end_time": c.end_time,
                "attendees": c.attendees,
                "relaxation_type": c.relaxation_type,
                "score": c.score,
                "verified": c.verified,
                "explanation": c.explanation,
            }
            for c in self.alternatives
        ]

    def format_user_markdown(self) -> str:
        if self.feasible:
            return "硬约束核验通过，目标时段和资源可直接预约。"

        lines = [
            f"检测到预约冲突，无法按原方案提交：{self.verification.summary_text()}。",
        ]
        if self.alternatives:
            lines.append(
                f"\n已通过有界规划（{self.rounds_used} 轮检索 + 数据库硬约束二次核验）为您生成 "
                f"Top-{len(self.alternatives)} 可直接执行的替代方案："
            )
            for alt in self.alternatives:
                target = (
                    f"{alt.lab_name} - {alt.equipment_name}"
                    if alt.equipment_id
                    else f"{alt.lab_name}（整间实验室）"
                )
                lines.append(
                    f"- **方案 {alt.option_id}**（匹配分 {alt.score:.1f}）：{target}｜"
                    f"{alt.date} {alt.start_time}-{alt.end_time}｜{alt.attendees}人\n"
                    f"  推荐理由：{alt.explanation}"
                )
            lines.append("\n回复 **「选方案1 / 选方案2 / 选方案3」** 即可一键切换至对应方案并进入确认。")
        else:
            lines.append("\n在 2 轮有界检索范围内未找到满足全部硬约束的可执行替代方案，请调整实验人数、更换日期或先完成对应安全资质培训。")
        if self.guidance:
            lines.append(f"\n补充提示：{self.guidance}")
        return "\n".join(lines)


class BoundedReActPlanner:
    """有界 ReAct（max_rounds <= 2）确定性冲突消解规划器。"""

    def __init__(self, max_rounds: int = 2, top_k: int = 3):
        self.max_rounds = min(2, max(1, max_rounds))
        self.top_k = top_k

    def plan(
        self,
        db: Session,
        current_user: User,
        spec: ReservationSpec,
        *,
        now: datetime | None = None,
        user_preferences: dict[str, Any] | None = None,
    ) -> ConflictPlanResult:
        t0 = time.perf_counter()
        report = ConstraintVerifier.verify(db, current_user, spec, now=now)

        # 无冲突：0 轮 ReAct 直接返回
        if report.feasible:
            return ConflictPlanResult(
                feasible=True,
                original_request=spec,
                verification=report,
                rounds_used=0,
                max_rounds=self.max_rounds,
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        codes = set(report.violation_codes)
        pool: dict[tuple, AlternativeCandidate] = {}
        trace: list[ReActStep] = []
        early_stopped = False

        def add_to_pool(items: list[AlternativeCandidate]) -> int:
            added = 0
            for item in items:
                if not item.verified:
                    continue
                k = item.dedup_key()
                if k not in pool:
                    pool[k] = item
                    added += 1
            return added

        # =========================
        # Round 1：基于诊断码的定向松弛检索
        # =========================
        r1_t0 = time.perf_counter()
        r1_actions: list[str] = []
        r1_added = 0
        r1_thoughts: list[str] = []

        if "CERT_MISSING" in codes:
            r1_thoughts.append("检测到准入资质不足，优先检索免该资质的同品类替代设备或免门槛资源")
            r1_actions.append("probe_cert_free_alternatives")
            r1_added += add_to_pool(
                probe_cert_free_alternatives(db, current_user, spec, now=now, max_candidates=6)
            )

        if codes & {"LAB_UNAVAILABLE", "EQUIPMENT_UNAVAILABLE", "EQUIPMENT_LAB_MISMATCH"}:
            r1_thoughts.append("目标实验室关闭或设备维修，优先跨室检索同品类正常设备/开放实验室")
            r1_actions.append("probe_same_category_alternatives")
            r1_added += add_to_pool(
                probe_same_category_alternatives(
                    db,
                    current_user,
                    spec,
                    now=now,
                    allow_cross_category_for_capacity=False,
                    allow_time_shift_fallback=False,
                    max_candidates=6,
                )
            )

        if "CAPACITY_EXCEEDED" in codes:
            r1_thoughts.append("人数超过目标实验室容量，优先检索同类更大容量开放实验室")
            if "probe_same_category_alternatives(larger)" not in r1_actions:
                r1_actions.append("probe_same_category_alternatives(larger)")
            r1_added += add_to_pool(
                probe_same_category_alternatives(
                    db,
                    current_user,
                    spec,
                    now=now,
                    allow_cross_category_for_capacity=True,
                    allow_time_shift_fallback=False,
                    max_candidates=6,
                )
            )

        if codes & {"OPEN_DAY_CLOSED", "TIME_PAST"}:
            r1_thoughts.append("目标日期非开放日或已过期，向后顺延检索近 3 天开放日同资源时段")
            r1_actions.append("probe_nearby_days_slots(days=3)")
            r1_added += add_to_pool(
                probe_nearby_days_slots(
                    db,
                    current_user,
                    spec,
                    now=now,
                    days_ahead=3,
                    allow_time_shift_on_next_days=False,
                    max_candidates=6,
                )
            )

        if codes & {
            "LAB_WHOLE_ROOM_CONFLICT",
            "EQUIPMENT_OCCUPIES_LAB_CONFLICT",
            "EQUIPMENT_QUANTITY_FULL",
            "OPEN_TIME_EXCEEDED",
            "DURATION_EXCEEDED",
            "ZERO_OR_NEGATIVE_DURATION",
            "DURATION_TOO_SHORT",
        }:
            r1_thoughts.append("检测到时段占用或时间边界冲突，并行探测当日邻近空闲窗与同品类替代资源")
            if "probe_same_day_time_slots" not in r1_actions:
                r1_actions.append("probe_same_day_time_slots")
                r1_added += add_to_pool(
                    probe_same_day_time_slots(db, current_user, spec, now=now, max_candidates=6)
                )
            if "probe_same_category_alternatives" not in r1_actions:
                r1_actions.append("probe_same_category_alternatives")
                r1_added += add_to_pool(
                    probe_same_category_alternatives(
                        db,
                        current_user,
                        spec,
                        now=now,
                        allow_cross_category_for_capacity=False,
                        allow_time_shift_fallback=False,
                        max_candidates=4,
                    )
                )

        trace.append(
            ReActStep(
                round_no=1,
                thought="；".join(r1_thoughts) or "按默认冲突策略执行首轮定向检索",
                actions=r1_actions,
                verified_added=r1_added,
                pool_size_after=len(pool),
                elapsed_ms=round((time.perf_counter() - r1_t0) * 1000, 2),
            )
        )

        # 早停判定：第 1 轮已获得足够 Top-K 方案时直接终止
        if len(pool) >= self.top_k:
            early_stopped = True
        elif self.max_rounds >= 2:
            # =========================
            # Round 2：扩大松弛半径补足 Top-3（强制止步于第 2 轮）
            # =========================
            r2_t0 = time.perf_counter()
            r2_actions: list[str] = []
            r2_added = 0
            r2_thoughts = [
                f"第 1 轮仅获 {len(pool)} 个已核验方案（<{self.top_k}），触发第 2 轮扩大半径检索"
            ]

            # 2.1 跨日顺延（扩大至 +5 天且允许微调时段）
            if not (codes & {"LAB_UNAVAILABLE", "EQUIPMENT_UNAVAILABLE", "CAPACITY_EXCEEDED", "CERT_MISSING"}):
                r2_actions.append("probe_nearby_days_slots(days=5,time_shift=True)")
                r2_added += add_to_pool(
                    probe_nearby_days_slots(
                        db,
                        current_user,
                        spec,
                        now=now,
                        days_ahead=5,
                        allow_time_shift_on_next_days=True,
                        max_candidates=6,
                    )
                )

            # 2.2 跨室/跨类别 + 时段微调组合松弛
            r2_actions.append("probe_same_category_alternatives(cross_cat=True,time_shift=True)")
            r2_added += add_to_pool(
                probe_same_category_alternatives(
                    db,
                    current_user,
                    spec,
                    now=now,
                    allow_cross_category_for_capacity=True,
                    allow_time_shift_fallback=True,
                    max_candidates=6,
                )
            )

            # 2.3 若仍不足且含资质问题，再次补充免资质跨日或免门槛资源
            if len(pool) < self.top_k and "CERT_MISSING" in codes:
                r2_actions.append("probe_cert_free_alternatives(extended)")
                r2_added += add_to_pool(
                    probe_cert_free_alternatives(db, current_user, spec, now=now, max_candidates=6)
                )

            trace.append(
                ReActStep(
                    round_no=2,
                    thought="；".join(r2_thoughts),
                    actions=r2_actions,
                    verified_added=r2_added,
                    pool_size_after=len(pool),
                    elapsed_ms=round((time.perf_counter() - r2_t0) * 1000, 2),
                )
            )

        # Step C：多维打分排序并截取 Top-K（全员经硬约束核验）
        top_alternatives = rank_and_select_top_k(
            spec,
            list(pool.values()),
            top_k=self.top_k,
            user_preferences=user_preferences,
        )

        guidance = ""
        if "CERT_MISSING" in codes:
            guidance = "如需使用原定高危/精密资源，请先参加线上安全考试（≥90分）及线下实操考核获取对应准入资质（参见《实验室安全管理总则 §1.1-§1.2》）。"

        return ConflictPlanResult(
            feasible=False,
            original_request=spec,
            verification=report,
            rounds_used=len(trace),
            max_rounds=self.max_rounds,
            early_stopped=early_stopped,
            total_candidates_verified=len(pool),
            alternatives=top_alternatives,
            react_trace=trace,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            guidance=guidance,
        )
