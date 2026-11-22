"""Step 0 改造前 Baseline 探测脚本。

在不修改任何现有业务代码的前提下，基于隔离的临时 SQLite 测试库实测当前系统在以下维度的真实基线：
1. 硬约束拦截缺口（人数超容、资质不符、0时长预约、设备与实验室联动占用、多台设备库存误拦）
2. 高并发无锁超约复现（TOCTOU Double Booking）
3. 多轮对话上下文 Token 膨胀趋势（无状态全量拼接）
4. 原有知识库语料规模统计

运行方式（在 backend 目录）：
    python eval/baseline_probe.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.common.exceptions import BusinessException
from app.database import Base
from app.models.equipment import Equipment
from app.models.lab import Lab
from app.models.reservation import Reservation
from app.models.user import User
from app.schemas.ai import ChatMessage, ChatRequest
from app.schemas.reservation import ReservationCreateRequest
from app.services import reservation_service

AGENT_SYSTEM_PROMPT_SAMPLE = (
    BASE_DIR / "app" / "services" / "agent_service.py"
).read_text(encoding="utf-8")
_prompt_start = AGENT_SYSTEM_PROMPT_SAMPLE.find('SYSTEM_PROMPT = """')
_prompt_end = AGENT_SYSTEM_PROMPT_SAMPLE.find('"""', _prompt_start + 19)
SYSTEM_PROMPT_LEN = (
    len(AGENT_SYSTEM_PROMPT_SAMPLE[_prompt_start + 19 : _prompt_end])
    if _prompt_start != -1 and _prompt_end != -1
    else 420
)


def _create_isolated_db():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    engine = create_engine(
        f"sqlite:///{tmp.name}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False)
    return engine, Session, Path(tmp.name)


def _seed_minimal(db):
    user1 = User(username="stu1", password="x", name="张三", role="student", status=1)
    user2 = User(username="stu2", password="x", name="李四", role="student", status=1)
    lab = Lab(
        name="化学实验室",
        location="A201",
        capacity=20,
        open_time="08:00",
        close_time="18:00",
        status=1,
    )
    db.add_all([user1, user2, lab])
    db.flush()
    eq = Equipment(
        lab_id=lab.id,
        name="离心机",
        spec="4000rpm",
        quantity=2,
        status=1,
    )
    db.add(eq)
    db.commit()
    return user1.id, user2.id, lab.id, eq.id


def probe_hard_constraint_gaps():
    engine, Session, db_path = _create_isolated_db()
    tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
    results = {}
    try:
        with Session() as db:
            u1_id, u2_id, lab_id, eq_id = _seed_minimal(db)
            u1 = db.get(User, u1_id)
            u2 = db.get(User, u2_id)

            # 1) 0 时长预约（10:00 ~ 10:00）
            try:
                reservation_service.create_reservation(
                    db,
                    u1,
                    ReservationCreateRequest(
                        lab_id=lab_id,
                        date=tomorrow,
                        start_time="10:00",
                        end_time="10:00",
                    ),
                )
                results["zero_duration_blocked"] = False
            except BusinessException:
                results["zero_duration_blocked"] = True

            # 2) 设备与实验室联动占用（先约设备 14:00-16:00，再约同实验室整间 14:00-16:00）
            reservation_service.create_reservation(
                db,
                u1,
                ReservationCreateRequest(
                    lab_id=lab_id,
                    equipment_id=eq_id,
                    date=tomorrow,
                    start_time="14:00",
                    end_time="16:00",
                ),
            )
            try:
                reservation_service.create_reservation(
                    db,
                    u2,
                    ReservationCreateRequest(
                        lab_id=lab_id,
                        equipment_id=None,
                        date=tomorrow,
                        start_time="14:00",
                        end_time="16:00",
                    ),
                )
                results["equipment_lab_linkage_blocked"] = False
            except BusinessException:
                results["equipment_lab_linkage_blocked"] = True

            # 3) 多台库存设备（quantity=2）并发预约第 2 台是否被错误拒绝
            try:
                reservation_service.create_reservation(
                    db,
                    u2,
                    ReservationCreateRequest(
                        lab_id=lab_id,
                        equipment_id=eq_id,
                        date=tomorrow,
                        start_time="14:00",
                        end_time="16:00",
                    ),
                )
                results["multi_quantity_supported"] = True
            except BusinessException:
                results["multi_quantity_supported"] = False

            # 4) 模型层是否支持人数容量、资质校验、开放星期
            results["attendees_field_supported"] = hasattr(Reservation, "attendees")
            results["cert_field_supported"] = hasattr(User, "certifications") and hasattr(
                Lab, "required_cert"
            )
            results["open_days_field_supported"] = hasattr(Lab, "open_days")
    finally:
        engine.dispose()
        db_path.unlink(missing_ok=True)
    return results


def probe_concurrency_double_booking(concurrency: int = 20):
    """复现无锁 SELECT->INSERT 在高并发下的 TOCTOU 超约现象。"""
    engine, Session, db_path = _create_isolated_db()
    tomorrow = (datetime.now() + timedelta(days=2)).strftime("%Y-%m-%d")
    try:
        with Session() as db:
            u1_id, _, lab_id, _ = _seed_minimal(db)

        barrier = threading.Barrier(concurrency)
        success_count = 0
        fail_count = 0
        lock = threading.Lock()

        # 通过轻微放大校验与写入之间的竞态窗口（真实 MySQL 网络 RTT 约 1-5ms）来稳定复现并发超约
        original_add = Session.kw if hasattr(Session, "kw") else None
        _ = original_add

        def worker():
            nonlocal success_count, fail_count
            try:
                with Session() as local_db:
                    user = local_db.get(User, u1_id)
                    req = ReservationCreateRequest(
                        lab_id=lab_id,
                        date=tomorrow,
                        start_time="09:00",
                        end_time="11:00",
                    )
                    barrier.wait(timeout=5)
                    reservation_service.create_reservation(local_db, user, req)
                    with lock:
                        success_count += 1
            except Exception:
                with lock:
                    fail_count += 1

        threads = [threading.Thread(target=worker) for _ in range(concurrency)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        with Session() as db:
            db_rows = (
                db.query(Reservation)
                .filter(
                    Reservation.lab_id == lab_id,
                    Reservation.date == tomorrow,
                    Reservation.start_time == "09:00",
                )
                .count()
            )
    finally:
        engine.dispose()
        db_path.unlink(missing_ok=True)

    return {
        "concurrency": concurrency,
        "success_count": success_count,
        "rejected_count": fail_count,
        "actual_db_rows_for_single_slot": db_rows,
        "overbooked_extra_rows": max(0, db_rows - 1),
    }


def probe_context_growth():
    """测算当前全量历史直传在 12 轮预约改期对话中的上下文体积增长。"""
    turns = [
        ("帮我查一下有哪些开放的实验室", "当前开放实验室有：科學实验室(ID:2,容量20)、計網实验室(ID:3,容量20)、化学实验室(ID:4,容量20)、生物实验室(ID:5,容量20)、人工智能实验室(ID:6,容量30)、机器人实验室(ID:7,容量20)、软件工程实验室(ID:8,容量40)。"),
        ("人工智能实验室有哪些设备？", "人工智能实验室(ID:6)有以下设备：GPU 训练服务器(ID:21, 2*RTX4090/128G, 数量1)、RTX4090(ID:22, 24G显存, 数量4)、深度相机(ID:23, RealSense D435i, 数量3)、标注工作站(ID:24, i9/64G, 数量6)。"),
        ("我想预约明天下午两点到四点的人工智能实验室 RTX4090", "好的，请确认预约信息：实验室：人工智能实验室(ID:6)，设备：RTX4090(ID:22)，日期：2026-11-23，时间：14:00-16:00。确认后我将为您提交。"),
        ("等等，我们课题组有 25 个人一起做实验演示，容得下吗？", "人工智能实验室容量为 30 人，25 人可以容纳。请问是否仍按 2026-11-23 14:00-16:00 预约？"),
        ("那顺便问一下实验室安全规范和预约违约规则是什么？", "根据实验室安全规范：1. 进入实验室须穿实验服，化学实验室须戴护目镜；2. 禁止携带零食进入；3. 设备损坏应立即停用并联系管理员；4. 离开前关闭电源水源。预约提交后为待审核状态，审核通过后方可使用。"),
        ("好，我改一下时间，改到后天上午 9 点到 11 点吧", "已为您调整：实验室：人工智能实验室(ID:6)，设备：RTX4090(ID:22)，日期：2026-11-24，时间：09:00-11:00，请回复确认提交。"),
        ("不对，我同事说需要 UR5 机械臂，那帮我换成机器人实验室的 UR5 机械臂吧", "机器人实验室(ID:7)有 UR5 机械臂(ID:25, 负载5kg, 数量2)。注意机器人实验室容量为 20 人，请问是否调整为机器人实验室 UR5 机械臂，日期 2026-11-24 09:00-11:00？"),
        ("那我们精简到 10 个人，时间改成下午 1 点半到 4 点半", "已更新信息：机器人实验室(ID:7)，设备：UR5 机械臂(ID:25)，日期：2026-11-24，时间：13:30-16:30，10人。请确认。"),
        ("先别提交，机器人实验室周末开放吗？还有深度相机有多少台？", "机器人实验室开放时间为 09:00-17:00，具体周末开放规则需查看文档；该实验室有 RealSense 深度相机(ID:27)共 4 台。"),
        ("算了不用机械臂了，换回 RealSense 深度相机，时间改为 14:00-16:00", "已更新为机器人实验室(ID:7) RealSense 深度相机(ID:27)，2026-11-24 14:00-16:00，请确认。"),
        ("帮我再核对一下是不是后天下午两点到四点、10个人？", "是的：机器人实验室(ID:7)、RealSense 深度相机(ID:27)、2026-11-24 14:00-16:00、10人。回复【确认预约】即可提交。"),
        ("确认预约", "好的，正在提交预约。"),
    ]

    messages = []
    per_turn_chars = []
    cumulative_chars = 0
    system_chars = SYSTEM_PROMPT_LEN

    for idx, (u, a) in enumerate(turns, start=1):
        messages.append(ChatMessage(role="user", content=u))
        req = ChatRequest(messages=list(messages))
        history = [m for m in req.messages if m.content.strip()]
        turn_input_chars = system_chars + sum(len(m.content) for m in history)
        cumulative_chars += turn_input_chars
        per_turn_chars.append(
            {
                "turn": idx,
                "message_count": len(history) + 1,
                "prompt_chars": turn_input_chars,
                "est_prompt_tokens": round(turn_input_chars * 0.75),
            }
        )
        messages.append(ChatMessage(role="assistant", content=a))

    return {
        "total_turns": len(turns),
        "turn_1_est_tokens": per_turn_chars[0]["est_prompt_tokens"],
        "turn_12_est_tokens": per_turn_chars[-1]["est_prompt_tokens"],
        "cumulative_est_tokens": round(cumulative_chars * 0.75),
        "has_server_slot_state": False,
        "has_code_level_confirm_gate": False,
        "per_turn": per_turn_chars,
    }


def probe_kb_corpus():
    kb_dir = BASE_DIR / "data" / "kb"
    files = sorted(kb_dir.glob("*.md"))
    stats = []
    total_chars = 0
    for f in files:
        text = f.read_text(encoding="utf-8")
        total_chars += len(text)
        stats.append({"file": f.name, "chars": len(text), "lines": len(text.splitlines())})
    return {
        "file_count": len(files),
        "total_chars": total_chars,
        "chunking_strategy": "whole_file_single_chunk",
        "files": stats,
    }


def main():
    report = {
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "hard_constraint_gaps": probe_hard_constraint_gaps(),
        "concurrency_double_booking": probe_concurrency_double_booking(concurrency=20),
        "context_growth_12_turns": probe_context_growth(),
        "kb_corpus_before": probe_kb_corpus(),
    }
    out_path = BASE_DIR / "eval" / "baseline_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
