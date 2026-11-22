"""Agent 工具集（带代码级确认门禁与 RAG 结构化证据捕获）。"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from langchain_core.tools import tool
from sqlalchemy.orm import Session

from app.common.exceptions import BusinessException
from app.models.user import User
from app.schemas.reservation import ReservationCreateRequest
from app.services import equipment_service, kb_service, lab_service, reservation_service
from app.services.planning import BoundedReActPlanner, ReservationSpec, parse_user_certs
from app.services.state.slot_state import GateDecision, ReservationSlotState


def build_tools(
    db: Session,
    current_user: User,
    *,
    slot_state: ReservationSlotState | None = None,
    gate_decision: GateDecision | None = None,
    runtime_context: dict[str, Any] | None = None,
):
    ctx = runtime_context if runtime_context is not None else {}

    @tool
    def search_lab_docs(query: str) -> str:
        """检索实验室规章制度、准入资质与精密仪器 SOP 操作手册（返回完整父条款与强制引用标签，超纲问题自动拒答）。"""
        try:
            res = kb_service.search_structured(query, top_k=3)
            ctx["last_rag_result"] = res
            if res.abstained:
                return json.dumps(
                    {
                        "ok": True,
                        "abstained": True,
                        "abstain_reason": res.abstain_reason,
                        "message": res.abstain_message,
                        "allowed_citations": [],
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "ok": True,
                    "abstained": False,
                    "allowed_citations": res.allowed_citations,
                    "top_score": res.top_score,
                    "evidence": [
                        {
                            "citation_tag": ev.citation_tag,
                            "section_path": ev.section_path,
                            "score": ev.score,
                            "content": ev.content,
                        }
                        for ev in res.evidence
                    ],
                    "instruction": (
                        f"回答必须严格引用上述白名单条款标签（{'、'.join(res.allowed_citations)}），"
                        "禁止编造未出现的条款号或脱离证据外推。"
                    ),
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    @tool
    def list_open_labs(keywords: str = "") -> str:
        """查询开放的实验室列表"""
        try:
            keywords = keywords.strip() or None
            page = lab_service.get_lab_page_list(
                db, page=1, page_size=20, keywords=keywords, status=1
            )
            rows = [
                {
                    "id": item.id,
                    "name": item.name,
                    "location": item.location,
                    "capacity": item.capacity,
                    "open_time": item.open_time,
                    "close_time": item.close_time,
                    "category": item.category,
                    "required_cert": item.required_cert,
                    "open_days": item.open_days,
                }
                for item in page.list
            ]
            return json.dumps({"total": page.total, "labs": rows}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    @tool
    def list_lab_equipments(lab_id: int, keywords: str = "") -> str:
        """查询某个实验室的设备列表"""
        try:
            keywords = keywords.strip() or None
            page = equipment_service.get_equipment_page_list(
                db, page=1, page_size=20, lab_id=int(lab_id), keywords=keywords
            )
            rows = [
                {
                    "id": item.id,
                    "name": item.name,
                    "lab_id": item.lab_id,
                    "lab_name": item.lab_name,
                    "spec": item.spec,
                    "quantity": item.quantity,
                    "status": item.status,
                    "category": item.category,
                    "required_cert": item.required_cert,
                    "max_duration_hours": item.max_duration_hours,
                }
                for item in page.list
            ]
            return json.dumps(
                {"total": page.total, "equipments": rows}, ensure_ascii=False
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    @tool
    def create_lab_reservation(
        lab_id: int,
        date: str,
        start_time: str,
        end_time: str,
        equipment_id: int | None = None,
        attendees: int = 1,
        remark: str | None = None,
    ) -> str:
        """创建预约单预约实验室或设备（受代码级确认门禁硬保护）。"""
        # 代码级确认门禁：即使 LLM 擅自调用，未通过状态机确认门禁绝对禁止写库
        if gate_decision is not None and not gate_decision.allowed:
            ctx["blocked_by_confirm_gate"] = True
            return json.dumps(
                {
                    "ok": False,
                    "code": "BLOCKED_BY_CONFIRM_GATE",
                    "error": gate_decision.reason,
                    "missing_fields": gate_decision.missing_fields,
                    "confirmation_card": (
                        slot_state.format_confirmation_card()
                        if slot_state and slot_state.is_core_complete()
                        else None
                    ),
                },
                ensure_ascii=False,
            )

        # 以状态机真相锚点为准纠偏参数，防止 LLM 幻觉传错旧槽位
        if slot_state is not None and slot_state.is_core_complete():
            lab_id = slot_state.lab_id or lab_id
            equipment_id = slot_state.equipment_id
            date = slot_state.date or date
            start_time = slot_state.start_time or start_time
            end_time = slot_state.end_time or end_time
            attendees = slot_state.attendees or attendees

        try:
            req = ReservationCreateRequest(
                lab_id=int(lab_id),
                equipment_id=int(equipment_id) if equipment_id is not None else None,
                date=date,
                start_time=start_time,
                end_time=end_time,
                attendees=int(attendees or 1),
                remark=remark,
            )
            reservation_service.create_reservation(db, current_user, req)
            ctx["reservation_submitted"] = True
            return json.dumps(
                {
                    "ok": True,
                    "message": "预约已提交，请等待管理员审核",
                    "lab_id": req.lab_id,
                    "equipment_id": req.equipment_id,
                    "date": req.date,
                    "start_time": req.start_time,
                    "end_time": req.end_time,
                    "attendees": req.attendees,
                },
                ensure_ascii=False,
            )
        except BusinessException as exc:
            return json.dumps({"ok": False, "error": exc.message}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    @tool
    def check_and_plan_reservation(
        lab_id: int,
        date: str,
        start_time: str,
        end_time: str,
        equipment_id: int | None = None,
        attendees: int = 1,
    ) -> str:
        """执行确定性硬约束核验；若存在冲突（时段占用/满载/人数超容/资质不足/设备维修等），自动执行有界 ReAct（≤2 轮）生成 Top-3 可直接执行的替代方案。"""
        try:
            spec = ReservationSpec(
                lab_id=int(lab_id),
                equipment_id=int(equipment_id) if equipment_id is not None else None,
                date=date,
                start_time=start_time,
                end_time=end_time,
                attendees=int(attendees or 1),
            )
            planner = BoundedReActPlanner(max_rounds=2, top_k=3)
            plan = planner.plan(
                db,
                current_user,
                spec,
                user_preferences=ctx.get("user_preferences"),
            )
            ctx["last_plan_result"] = plan
            return json.dumps(
                {
                    "ok": True,
                    "feasible": plan.feasible,
                    "violations": [v.model_dump() for v in plan.verification.violations],
                    "rounds_used": plan.rounds_used,
                    "early_stopped": plan.early_stopped,
                    "alternatives": plan.to_slot_alternatives(),
                    "guidance": plan.guidance,
                    "markdown_summary": plan.format_user_markdown(),
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    @tool
    def get_my_qualifications() -> str:
        """查询当前登录用户已通过的安全与仪器准入资质编码列表。"""
        certs = sorted(parse_user_certs(current_user))
        return json.dumps(
            {
                "ok": True,
                "user_name": current_user.name,
                "department": getattr(current_user, "department", None),
                "certifications": certs,
            },
            ensure_ascii=False,
        )

    @tool
    def get_today() -> str:
        """获取服务器当前的日期 YYYY-MM-DD"""
        now = datetime.now()
        return now.strftime("%Y-%m-%d")

    return [
        search_lab_docs,
        list_open_labs,
        list_lab_equipments,
        check_and_plan_reservation,
        get_my_qualifications,
        create_lab_reservation,
        get_today,
    ]
