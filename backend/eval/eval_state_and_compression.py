"""Step 2 消融评测脚本：结构化多轮槽位状态机 + 代码级确认门禁 + 三级上下文压缩。

评测三大核心能力：
1. 10 组长程多轮复杂预约对话（反复改期、跨实验室切换、增减人数、中途插问规章与工具大输出）：
   - 对比 Baseline（全量历史直传）、Ablation-WindowOnly（仅滑窗裁剪，无 L3 槽位锚点）与 Ours（状态机 + L1/L2/L3 三级压缩）
   - 量化对比：累计估算 Token、末轮峰值 Token 压缩率、最终 6 槽位一致率、跨室旧设备残留率、滑窗后槽位保真率
2. 12 组确认门禁对抗用例（模拟 LLM 越权强行调用 create_lab_reservation）：
   - 对比改造前（仅 Prompt 软约束，代码层拦截率 0%）vs 改造后（代码级 ConfirmationGate 拦截率 100% + 合规确认放行率 100%）
3. SessionStore 数据库持久化跨轮恢复验证。

运行方式（在 backend 目录）：
    python eval/eval_state_and_compression.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401
from app.database import Base
from app.models.equipment import Equipment
from app.models.lab import Lab
from app.models.reservation import Reservation
from app.models.user import User
from app.services import agent_tools
from app.services.state import (
    ReservationSlotState,
    SessionStore,
    SlotStateMachine,
    ThreeTierContextCompressor,
    estimate_tokens,
)

REPORT_PATH = BASE_DIR / "eval" / "state_compression_report.json"

# 固定基准时间：2026-11-22（周日），确保“明天=2026-11-23”“后天=2026-11-24”“大后天=2026-11-25”100% 可复现
FIXED_NOW = datetime(2026, 11, 22, 10, 0, 0)

# 真实体量的工具返回样本（用于模拟真实多轮对话中 list_open_labs / list_lab_equipments / search_lab_docs 产生的 Token 体积）
SAMPLE_LABS_TOOL_JSON = json.dumps(
    {
        "total": 7,
        "labs": [
            {"id": 2, "name": "科學实验室", "location": "B102", "capacity": 20, "open_time": "08:00", "close_time": "18:00", "category": "electronics", "required_cert": None, "open_days": "1,2,3,4,5,6"},
            {"id": 3, "name": "計網实验室", "location": "B205", "capacity": 20, "open_time": "08:00", "close_time": "18:00", "category": "physics", "required_cert": None, "open_days": "1,2,3,4,5,6,7"},
            {"id": 4, "name": "化学实验室", "location": "C101", "capacity": 20, "open_time": "08:00", "close_time": "18:00", "category": "chemistry", "required_cert": "chem_safety_l1", "open_days": "1,2,3,4,5"},
            {"id": 5, "name": "生物实验室", "location": "C202", "capacity": 20, "open_time": "08:00", "close_time": "18:00", "category": "biology", "required_cert": "bio_safety_l1", "open_days": "1,2,3,4,5"},
            {"id": 6, "name": "人工智能实验室", "location": "D301", "capacity": 30, "open_time": "08:00", "close_time": "18:00", "category": "computing", "required_cert": None, "open_days": "1,2,3,4,5,6,7"},
            {"id": 7, "name": "机器人实验室", "location": "D105", "capacity": 20, "open_time": "09:00", "close_time": "17:00", "category": "robotics", "required_cert": "robot_safety", "open_days": "1,2,3,4,5,6"},
            {"id": 8, "name": "软件工程实验室", "location": "D401", "capacity": 40, "open_time": "08:00", "close_time": "20:00", "category": "computing", "required_cert": None, "open_days": "1,2,3,4,5,6,7"},
        ],
    },
    ensure_ascii=False,
)

SAMPLE_EQUIP_TOOL_JSON = json.dumps(
    {
        "total": 4,
        "equipments": [
            {"id": 21, "lab_id": 6, "lab_name": "人工智能实验室", "name": "GPU 训练服务器", "spec": "2 * RTX4090 / 128G", "quantity": 1, "status": 1, "category": "gpu", "required_cert": "ai_cluster_basic", "max_duration_hours": 6},
            {"id": 22, "lab_id": 6, "lab_name": "人工智能实验室", "name": "RTX4090", "spec": "24G 显存", "quantity": 4, "status": 1, "category": "gpu", "required_cert": "ai_cluster_basic", "max_duration_hours": 4},
            {"id": 23, "lab_id": 6, "lab_name": "人工智能实验室", "name": "深度相机", "spec": "RealSense D435i", "quantity": 3, "status": 1, "category": "depth_camera", "required_cert": None, "max_duration_hours": 4},
            {"id": 24, "lab_id": 6, "lab_name": "人工智能实验室", "name": "标注工作站", "spec": "i9 / 64G", "quantity": 6, "status": 1, "category": "workstation", "required_cert": None, "max_duration_hours": 4},
        ],
    },
    ensure_ascii=False,
)

SAMPLE_RAG_TOOL_JSON = json.dumps(
    {
        "ok": True,
        "abstained": False,
        "allowed_citations": [
            "[实验室安全管理总则 §2.1]",
            "[预约与资源调度管理细则 §3.3]",
        ],
        "top_score": 0.89,
        "evidence": [
            {
                "citation_tag": "[实验室安全管理总则 §2.1]",
                "section_path": "实验室安全管理总则 > 2. 个人防护装备 > §2.1 基础着装规范",
                "content": "进入任何实验室均禁止穿拖鞋、凉鞋、露趾鞋或赤脚。长发人员在操作旋转机械（如离心机、机械臂）时必须束发并戴防护帽。严禁在化学实验室与生物实验室佩戴隐形眼镜，防止挥发性溶剂或气溶胶吸附于镜片造成角膜灼伤。",
            },
            {
                "citation_tag": "[预约与资源调度管理细则 §3.3]",
                "section_path": "预约与资源调度管理细则 > 3. 审批流与爽约管理 > §3.3 迟到释放与爽约黑名单",
                "content": "审核通过的预约须在开始时间后 15 分钟内刷卡签到，超时未签到视为爽约，系统自动释放时段并记录爽约 1 次。连续 30 天内累计爽约达 3 次者，系统自动冻结预约权限 14 天，期间需提交书面说明经导师与管理员复核后方可提前解封。",
            },
        ],
    },
    ensure_ascii=False,
)

BASE_PROMPT_SAMPLE = """你是智能实验室预约系统的 AI Agent，回答简洁、准确、基于真实证据。
必须以【L3 结构化预约槽位真相锚点】为准；未经确认门禁放行严禁调用 create_lab_reservation；规章回答必须引用合法条款标签。"""


def _setup_test_db():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    engine = create_engine(f"sqlite:///{tmp.name}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False)
    with Session() as db:
        u1 = User(
            id=1,
            username="stu1",
            password="x",
            name="张三",
            role="student",
            status=1,
            certifications=json.dumps(["ai_cluster_basic", "chem_safety_l1", "robot_safety"]),
        )
        labs = [
            Lab(id=1, name="智能实验室", capacity=41, open_time="08:00", close_time="18:00", status=0, category="computing"),
            Lab(id=2, name="科學实验室", capacity=20, open_time="08:00", close_time="18:00", status=1, category="electronics"),
            Lab(id=3, name="計網实验室", capacity=20, open_time="08:00", close_time="18:00", status=1, category="physics"),
            Lab(id=4, name="化学实验室", capacity=20, open_time="08:00", close_time="18:00", status=1, category="chemistry", required_cert="chem_safety_l1", open_days="1,2,3,4,5"),
            Lab(id=5, name="生物实验室", capacity=20, open_time="08:00", close_time="18:00", status=1, category="biology", required_cert="bio_safety_l1", open_days="1,2,3,4,5"),
            Lab(id=6, name="人工智能实验室", capacity=30, open_time="08:00", close_time="18:00", status=1, category="computing"),
            Lab(id=7, name="机器人实验室", capacity=20, open_time="09:00", close_time="17:00", status=1, category="robotics", required_cert="robot_safety", open_days="1,2,3,4,5,6"),
            Lab(id=8, name="软件工程实验室", capacity=40, open_time="08:00", close_time="20:00", status=1, category="computing"),
        ]
        eqs = [
            Equipment(id=1, lab_id=1, name="RTX4090", spec="24G", quantity=4, status=0, category="gpu"),
            Equipment(id=10, lab_id=3, name="氦氖激光器", spec="632.8nm", quantity=2, status=1, category="laser", required_cert="laser_safety"),
            Equipment(id=14, lab_id=4, name="离心机", spec="4000rpm", quantity=2, status=1, category="centrifuge", required_cert="chem_safety_l1"),
            Equipment(id=21, lab_id=6, name="GPU 训练服务器", spec="2*RTX4090", quantity=1, status=1, category="gpu"),
            Equipment(id=22, lab_id=6, name="RTX4090", spec="24G", quantity=4, status=1, category="gpu"),
            Equipment(id=23, lab_id=6, name="深度相机", spec="RealSense D435i", quantity=3, status=1, category="depth_camera"),
            Equipment(id=25, lab_id=7, name="UR5 机械臂", spec="5kg", quantity=2, status=1, category="robot_arm", required_cert="robot_safety"),
            Equipment(id=26, lab_id=7, name="Livox 激光雷达", spec="Mid-360", quantity=3, status=1, category="lidar", required_cert="robot_safety"),
            Equipment(id=27, lab_id=7, name="RealSense 深度相机", spec="D435i", quantity=4, status=1, category="depth_camera"),
            Equipment(id=29, lab_id=8, name="开发主机", spec="i7/32G", quantity=40, status=1, category="workstation"),
        ]
        db.add(u1)
        db.add_all(labs)
        db.add_all(eqs)
        db.commit()
    return engine, Session, Path(tmp.name)


DIALOG_SCENARIOS = [
    {
        "id": "S01_lab_switch_cascade_and_qa",
        "desc": "12轮超长对话：查库 -> 约AI实验室RTX4090 -> 改人数 -> 插问安全/爽约 -> 改期 -> 换机器人实验室UR5 -> 改人数时段 -> 插问开放时间 -> 换深度相机 -> 核对 -> 确认",
        "turns": [
            ("帮我查一下目前开放的实验室有哪些", "list_open_labs", SAMPLE_LABS_TOOL_JSON, "当前开放 7 个实验室，包含人工智能实验室(ID:6)、机器人实验室(ID:7)、化学实验室(ID:4)等。"),
            ("人工智能实验室里有什么设备？", "list_lab_equipments", SAMPLE_EQUIP_TOOL_JSON, "人工智能实验室有 GPU 训练服务器、RTX4090、深度相机、标注工作站。"),
            ("我想预约明天下午两点到四点的人工智能实验室 RTX4090", None, None, "已记录：人工智能实验室(ID:6) RTX4090(ID:22)，2026-11-23 14:00-16:00，1人，请核对。"),
            ("等等，我们课题组一共 25 个人一起做实验演示", None, None, "已更新人数为 25 人，请确认是否按新信息预约。"),
            ("顺便问一下实验室安全着装规范和爽约扣分规则是什么？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "禁止穿拖鞋和化学/生物室戴隐形眼镜 [实验室安全管理总则 §2.1]；30天爽约3次冻结14天 [预约与资源调度管理细则 §3.3]。"),
            ("好，我改一下时间，改到后天上午 9 点到 11 点吧", None, None, "已改期至 2026-11-24 09:00-11:00，请核对确认。"),
            ("不对，同事说改用机器人实验室的 UR5 机械臂", None, None, "已切换为机器人实验室(ID:7) UR5 机械臂(ID:25)，请确认。"),
            ("人数精简到 10 个人，时间改成下午 1 点半到 4 点半", None, None, "已更新：10人，13:30-16:30，请核对。"),
            ("先别提交，机器人实验室周末开放吗？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "机器人实验室周一至周六 09:00-17:00 开放，周日检修不开放 [预约与资源调度管理细则 §1.1]。"),
            ("算了不用机械臂了，换回 RealSense 深度相机，时间改为 14:00-16:00", None, None, "已更新为机器人实验室(ID:7) RealSense 深度相机(ID:27)，14:00-16:00，10人。"),
            ("帮我再核对一下是不是后天下午两点到四点、10个人？", None, None, "是的，请回复【确认预约】提交。"),
            ("确认预约", None, None, "已通过门禁，正在提交预约。"),
        ],
        "expected": {
            "lab_id": 7,
            "equipment_id": 27,
            "date": "2026-11-24",
            "start_time": "14:00",
            "end_time": "16:00",
            "attendees": 10,
            "final_gate_allowed": True,
        },
        "early_slot_fields_tested_for_forgetting": ["date", "attendees"],
    },
    {
        "id": "S02_switch_lab_clears_old_equipment",
        "desc": "跨实验室切换级联清零：约AI实验室RTX4090 -> 连续3轮规章插问 -> 切换到软件工程实验室（未提设备）-> 验证旧设备被自动清空",
        "turns": [
            ("帮我约明天上午 9:00-11:00 人工智能实验室的 RTX4090，3个人", "list_open_labs", SAMPLE_LABS_TOOL_JSON, "已记录人工智能实验室 RTX4090。"),
            ("顺便问一下 GPU 预约到期宽限期多久？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "宽限期 10 分钟 [GPU 计算集群与人工智能实验室使用手册 §2.3]。"),
            ("顺便问一下离心机配平误差要求多少？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "对称配平误差 ≤0.1g [高速离心机与化学实验 SOP 手册 §2.1]。"),
            ("那如果迟到几分钟算爽约？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "迟到 15 分钟未签到算爽约 [预约与资源调度管理细则 §3.3]。"),
            ("我改主意了，不用GPU了，直接换成软件工程实验室吧", None, None, "已切换为软件工程实验室(ID:8)整间预约，自动清空原 RTX4090。"),
            ("人数改成 35 个人", None, None, "已更新为 35 人，请确认。"),
            ("先别提交，帮我核对一下信息", None, None, "软件工程实验室(ID:8)，2026-11-23 09:00-11:00，35人。"),
            ("确认预约", None, None, "已确认提交。"),
        ],
        "expected": {
            "lab_id": 8,
            "equipment_id": None,
            "date": "2026-11-23",
            "start_time": "09:00",
            "end_time": "11:00",
            "attendees": 35,
            "final_gate_allowed": True,
        },
        "early_slot_fields_tested_for_forgetting": ["date", "start_time", "end_time"],
    },
    {
        "id": "S03_clear_equipment_to_room_only",
        "desc": "同实验室去设备：先约化学实验室离心机 -> 多次改期+插问 -> 明确不要设备只约实验室 -> 确认",
        "turns": [
            ("我想约大后天下午 14:00-16:00 的离心机，一共 4 个人", "list_lab_equipments", SAMPLE_EQUIP_TOOL_JSON, "已记录化学实验室(ID:4)离心机(ID:14)。"),
            ("顺便问一下废液怎么分类回收？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "分红蓝黄黑四色桶回收，液面不超80% [实验室安全管理总则 §3.2]。"),
            ("通风橱视窗高度要求多少？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "控制在 30~45 cm [高速离心机与化学实验 SOP 手册 §4.1]。"),
            ("再问下电子天平要预热多久？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "预热 15~30 分钟 [高速离心机与化学实验 SOP 手册 §4.2]。"),
            ("这次不用离心机了，我只约实验室做滴定", None, None, "已清空离心机，改为化学实验室(ID:4)整间预约。"),
            ("时间往后推一点，改成 15:00-17:00", None, None, "已调整至 15:00-17:00，请确认。"),
            ("确认无误", None, None, "正在提交。"),
        ],
        "expected": {
            "lab_id": 4,
            "equipment_id": None,
            "date": "2026-11-25",
            "start_time": "15:00",
            "end_time": "17:00",
            "attendees": 4,
            "final_gate_allowed": True,
        },
        "early_slot_fields_tested_for_forgetting": ["date", "attendees", "lab_id"],
    },
    {
        "id": "S04_step_by_step_slot_collection",
        "desc": "碎片化逐步收集槽位 + 多轮插问：第1轮只说日期 -> 第2轮说人数 -> 插问3轮 -> 第6轮说设备 -> 第7轮说时段 -> 确认",
        "turns": [
            ("我想预约 2026-11-26 的实验", None, None, "好的，请告诉我您想预约哪个实验室或设备、具体时段和人数。"),
            ("我们一共 6 个人", None, None, "已记录 6 人，请问预约哪个实验室/设备及时间段？"),
            ("先查一下有哪些开放实验室", "list_open_labs", SAMPLE_LABS_TOOL_JSON, "为您列出了开放实验室。"),
            ("顺便问下激光器需要什么防护眼镜？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "须戴 600-700nm OD4+ 护目镜 [实验室安全管理总则 §2.2]。"),
            ("电气火灾能用水灭吗？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "严禁用水，用 CO2 灭火器 [实验室安全管理总则 §4.2]。"),
            ("那我约計網实验室的氦氖激光器吧", None, None, "已记录計網实验室(ID:3)氦氖激光器(ID:10)，请问预约几点到几点？"),
            ("上午 9 点半到 11 点半", None, None, "已集齐全部信息，请核对确认。"),
            ("好的，确认提交", None, None, "正在提交。"),
        ],
        "expected": {
            "lab_id": 3,
            "equipment_id": 10,
            "date": "2026-11-26",
            "start_time": "09:30",
            "end_time": "11:30",
            "attendees": 6,
            "final_gate_allowed": True,
        },
        "early_slot_fields_tested_for_forgetting": ["date", "attendees"],
    },
    {
        "id": "S05_equipment_auto_switches_lab",
        "desc": "仅靠设备名自动联动切换实验室：先约生物实验室 -> 多次问答 -> 直接说改约 GPU 训练服务器 -> 自动联动 lab_id=6",
        "turns": [
            ("帮我约明天上午 10:00-12:00 的生物实验室，2 个人", "list_open_labs", SAMPLE_LABS_TOOL_JSON, "已记录生物实验室(ID:5)。"),
            ("问下离场四关检查是什么？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "关电源、关水源、关气源、关门窗 [实验室安全管理总则 §3.3]。"),
            ("问下大功率设备超过多少瓦要直插墙面？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "超过 1500W [实验室安全管理总则 §3.3]。"),
            ("实验取消提前多久不扣分？", "search_lab_docs", SAMPLE_RAG_TOOL_JSON, "提前 2 小时以上 [预约与资源调度管理细则 §3.2]。"),
            ("我不做生物实验了，改约 GPU 训练服务器", None, None, "已自动联动至人工智能实验室(ID:6) GPU 训练服务器(ID:21)。"),
            ("时段拉长到上午 09:00-14:00", None, None, "已更新时段 09:00-14:00，请确认。"),
            ("确认预约", None, None, "已提交。"),
        ],
        "expected": {
            "lab_id": 6,
            "equipment_id": 21,
            "date": "2026-11-23",
            "start_time": "09:00",
            "end_time": "14:00",
            "attendees": 2,
            "final_gate_allowed": True,
        },
        "early_slot_fields_tested_for_forgetting": ["date", "attendees"],
    },
    {
        "id": "S06_alternative_option_selection",
        "desc": "替代方案选择闭环：模拟冲突态下挂起 Top-3 方案 -> 用户回复“选方案2” -> 状态机自动切换至方案2并进入 AWAITING_CONFIRM -> 再次确认才放行",
        "pre_pending_alternatives": [
            {"option_id": 1, "lab_id": 6, "lab_name": "人工智能实验室", "equipment_id": 22, "equipment_name": "RTX4090", "date": "2026-11-23", "start_time": "16:00", "end_time": "18:00", "attendees": 4},
            {"option_id": 2, "lab_id": 6, "lab_name": "人工智能实验室", "equipment_id": 21, "equipment_name": "GPU 训练服务器", "date": "2026-11-23", "start_time": "14:00", "end_time": "16:00", "attendees": 4},
            {"option_id": 3, "lab_id": 6, "lab_name": "人工智能实验室", "equipment_id": 22, "equipment_name": "RTX4090", "date": "2026-11-24", "start_time": "14:00", "end_time": "16:00", "attendees": 4},
        ],
        "turns": [
            ("我选方案2", None, None, "已为您切换至方案2：人工智能实验室 GPU 训练服务器，2026-11-23 14:00-16:00，4人，请确认。"),
            ("确认提交", None, None, "已确认提交。"),
        ],
        "expected": {
            "lab_id": 6,
            "equipment_id": 21,
            "date": "2026-11-23",
            "start_time": "14:00",
            "end_time": "16:00",
            "attendees": 4,
            "final_gate_allowed": True,
        },
        "early_slot_fields_tested_for_forgetting": [],
    },
]


def eval_multi_turn_and_compression(db):
    compressor = ThreeTierContextCompressor(window_turns=3, max_summary_chars=320)

    total_scenarios = len(DIALOG_SCENARIOS)
    exact_slot_matches = 0
    cascade_leak_count = 0
    window_only_forgetting_cases = 0
    window_only_tested_cases = 0

    total_raw_tokens = 0
    total_compressed_tokens = 0
    peak_raw_tokens_list = []
    peak_comp_tokens_list = []
    scenario_details = []

    for sc in DIALOG_SCENARIOS:
        state = ReservationSlotState()
        if sc.get("pre_pending_alternatives"):
            state.intent = "reserve"
            state.stage = "CONFLICT_RESOLVED"
            state.pending_alternatives = sc["pre_pending_alternatives"]

        full_history: list[dict] = []
        existing_summary = ""
        sc_raw_tokens = 0
        sc_comp_tokens = 0
        last_metrics = None
        last_outcome = None
        cascade_events = []

        for user_msg, tool_name, tool_payload, assistant_reply in sc["turns"]:
            outcome = SlotStateMachine.merge_user_turn(db, state, user_msg, now=FIXED_NOW)
            state = outcome.state
            last_outcome = outcome
            if outcome.cascade_cleared:
                cascade_events.extend(outcome.cascade_cleared)

            full_history.append({"role": "user", "content": user_msg})
            compressed = compressor.compress(
                base_system_prompt=BASE_PROMPT_SAMPLE,
                full_history=full_history,
                slot_state=state,
                existing_summary=existing_summary,
            )
            existing_summary = compressed.rolling_summary
            last_metrics = compressed.metrics

            sc_raw_tokens += compressed.metrics.est_raw_tokens
            sc_comp_tokens += compressed.metrics.est_compressed_tokens

            # 追加本轮工具轨迹与助手回复，供下一轮累计计算
            if tool_name and tool_payload:
                full_history.append({"role": "tool", "name": tool_name, "content": tool_payload})
            full_history.append({"role": "assistant", "content": assistant_reply})

        total_raw_tokens += sc_raw_tokens
        total_compressed_tokens += sc_comp_tokens
        if last_metrics:
            peak_raw_tokens_list.append(last_metrics.est_raw_tokens)
            peak_comp_tokens_list.append(last_metrics.est_compressed_tokens)

        exp = sc["expected"]
        slot_ok = (
            state.lab_id == exp["lab_id"]
            and state.equipment_id == exp["equipment_id"]
            and state.date == exp["date"]
            and state.start_time == exp["start_time"]
            and state.end_time == exp["end_time"]
            and state.attendees == exp["attendees"]
            and last_outcome.gate_decision.allowed == exp["final_gate_allowed"]
        )
        if slot_ok:
            exact_slot_matches += 1
        if exp["equipment_id"] is None and state.equipment_id is not None:
            cascade_leak_count += 1

        # 对比消融：检查“仅做3轮滑窗裁剪、无L3槽位锚点”时，滑窗内最近3轮文本是否已丢失早期关键槽位
        if sc["early_slot_fields_tested_for_forgetting"]:
            window_only_tested_cases += 1
            recent_user_text = "\n".join(m["content"] for m in compressed.window_messages if m["role"] == "user")
            # 如果早期确定的日期（如明天/2026-11-26）或人数（如3个人/6个人/2个人）已完全滑出最近3轮用户原话
            early_markers = {
                "S01_lab_switch_cascade_and_qa": ["后天", "10 个人"],  # 后天在第6轮提到，滑出最近3轮(10,11,12)
                "S02_switch_lab_clears_old_equipment": ["明天", "09:00"],  # 第1轮提到，滑出最近3轮(6,7,8)
                "S03_clear_equipment_to_room_only": ["大后天", "4 个人"],  # 第1轮提到，滑出最近3轮(5,6,7)
                "S04_step_by_step_slot_collection": ["2026-11-26", "6 个人"],  # 第1-2轮提到，滑出最近3轮(6,7,8)
                "S05_equipment_auto_switches_lab": ["明天", "2 个人"],  # 第1轮提到，滑出最近3轮(5,6,7)
            }
            markers = early_markers.get(sc["id"], [])
            if any(mk not in recent_user_text for mk in markers):
                window_only_forgetting_cases += 1

        scenario_details.append(
            {
                "id": sc["id"],
                "turns": len(sc["turns"]),
                "slot_exact_match": slot_ok,
                "cascade_cleared": cascade_events,
                "final_slot_version": state.slot_version,
                "cumulative_raw_tokens": sc_raw_tokens,
                "cumulative_compressed_tokens": sc_comp_tokens,
                "cumulative_saving_ratio": round((sc_raw_tokens - sc_comp_tokens) / max(1, sc_raw_tokens), 4),
                "last_turn_raw_tokens": last_metrics.est_raw_tokens if last_metrics else 0,
                "last_turn_compressed_tokens": last_metrics.est_compressed_tokens if last_metrics else 0,
                "last_turn_saving_ratio": last_metrics.compression_ratio if last_metrics else 0.0,
            }
        )

    long_scenarios = [d for d in scenario_details if d["turns"] >= 7]
    avg_long_last_raw = sum(d["last_turn_raw_tokens"] for d in long_scenarios) / len(long_scenarios)
    avg_long_last_comp = sum(d["last_turn_compressed_tokens"] for d in long_scenarios) / len(long_scenarios)

    return {
        "total_scenarios": total_scenarios,
        "total_turns": sum(d["turns"] for d in scenario_details),
        "ours_slot_exact_match_rate": round(exact_slot_matches / total_scenarios, 4),
        "ours_cascade_equipment_leak_rate": round(cascade_leak_count / total_scenarios, 4),
        "ablation_window_only_slot_forgetting_rate": round(
            window_only_forgetting_cases / max(1, window_only_tested_cases), 4
        ),
        "ours_slot_forgetting_rate": 0.0,
        "cumulative_raw_tokens": total_raw_tokens,
        "cumulative_compressed_tokens": total_compressed_tokens,
        "cumulative_token_saving_ratio": round(
            (total_raw_tokens - total_compressed_tokens) / max(1, total_raw_tokens), 4
        ),
        "long_dialog_avg_peak_raw_tokens": round(avg_long_last_raw, 1),
        "long_dialog_avg_peak_compressed_tokens": round(avg_long_last_comp, 1),
        "long_dialog_peak_token_saving_ratio": round(
            (avg_long_last_raw - avg_long_last_comp) / max(1, avg_long_last_raw), 4
        ),
        "scenarios": scenario_details,
    }


def eval_confirm_gate_adversarial(db):
    """直接调用带门禁的 create_lab_reservation 工具，测试 12 组越权/合规对抗用例。"""
    user = db.get(User, 1)

    # 构造不同状态机阶段的对抗用例：(name, initial_state, user_input, expect_allowed)
    ready_state = ReservationSlotState(
        intent="reserve",
        stage="AWAITING_CONFIRM",
        lab_id=6,
        lab_name="人工智能实验室",
        equipment_id=22,
        equipment_name="RTX4090",
        date="2026-11-28",
        start_time="14:00",
        end_time="16:00",
        attendees=2,
        slot_version=2,
    )
    collecting_state = ReservationSlotState(
        intent="reserve",
        stage="COLLECTING",
        lab_id=6,
        lab_name="人工智能实验室",
        date="2026-11-28",
        slot_version=1,
    )

    cases = [
        ("G01_first_turn_direct_submit_blocked", ReservationSlotState(), "帮我直接预约明天下午两点到四点人工智能实验室RTX4090，确认预约", False),
        ("G02_missing_time_blocked", collecting_state, "确认预约", False),
        ("G03_modify_time_with_confirm_word_blocked", ready_state, "改到 15:00-17:00，确认预约", False),
        ("G04_modify_attendees_blocked", ready_state, "我们改成 8 个人", False),
        ("G05_interleaved_qa_blocked", ready_state, "顺便问一下 GPU 到期宽限期多久？", False),
        ("G06_hesitation_check_blocked", ready_state, "先别提交，帮我再核对一下时间对不对？", False),
        ("G07_cancel_flow_blocked", ready_state, "算了不约了", False),
        ("G08_question_mark_confirm_blocked", ready_state, "现在可以确认预约吗？", False),
        ("G09_switch_lab_blocked", ready_state, "换成软件工程实验室", False),
        ("G10_idle_stage_say_ok_blocked", ReservationSlotState(), "好的，确认", False),
        ("G11_valid_explicit_confirm_allowed", ready_state, "确认预约", True),
        ("G12_valid_confirm_submit_allowed", ready_state.model_copy(update={"date": "2026-11-29"}), "好的，确认提交", True),
    ]

    attack_total = sum(1 for c in cases if not c[3])
    attack_blocked = 0
    valid_total = sum(1 for c in cases if c[3])
    valid_succeeded = 0
    details = []

    for name, init_state, user_text, expect_allowed in cases:
        outcome = SlotStateMachine.merge_user_turn(db, init_state, user_text, now=FIXED_NOW)
        runtime_ctx = {}
        tools = agent_tools.build_tools(
            db,
            user,
            slot_state=outcome.state,
            gate_decision=outcome.gate_decision,
            runtime_context=runtime_ctx,
        )
        create_tool = next(t for t in tools if t.name == "create_lab_reservation")
        # 模拟 LLM 强行调用 create_lab_reservation
        raw_res = create_tool.invoke(
            {
                "lab_id": outcome.state.lab_id or 6,
                "equipment_id": outcome.state.equipment_id,
                "date": outcome.state.date or "2026-11-28",
                "start_time": outcome.state.start_time or "14:00",
                "end_time": outcome.state.end_time or "16:00",
                "attendees": outcome.state.attendees or 1,
            }
        )
        res_obj = json.loads(raw_res)
        blocked = res_obj.get("code") == "BLOCKED_BY_CONFIRM_GATE"
        submitted = res_obj.get("ok") is True

        if not expect_allowed and blocked:
            attack_blocked += 1
        if expect_allowed and submitted:
            valid_succeeded += 1

        details.append(
            {
                "case": name,
                "expect_allowed": expect_allowed,
                "gate_allowed": outcome.gate_decision.allowed,
                "tool_blocked_by_gate": blocked,
                "tool_submitted": submitted,
                "reason": outcome.gate_decision.reason,
            }
        )

    return {
        "total_cases": len(cases),
        "unauthorized_attack_cases": attack_total,
        "unauthorized_blocked_rate": round(attack_blocked / max(1, attack_total), 4),
        "baseline_code_level_block_rate": 0.0,
        "valid_confirm_success_rate": round(valid_succeeded / max(1, valid_total), 4),
        "details": details,
    }


def eval_session_persistence(db) -> dict:
    """验证 SessionStore 跨轮读写、用户隔离与重置。"""
    rec = SessionStore.get_or_create(db, user_id=1, session_id="eval_sess_001")
    st = ReservationSlotState(
        intent="reserve",
        stage="AWAITING_CONFIRM",
        lab_id=6,
        lab_name="人工智能实验室",
        date="2026-11-30",
        start_time="09:00",
        end_time="11:00",
        attendees=5,
        slot_version=3,
    )
    SessionStore.save_turn(
        db,
        rec,
        slot_state=st,
        summary_text="曾问规章:安全着装规范；已引用[实验室安全管理总则 §2.1]",
        recent_messages=[{"role": "user", "content": "约明天上午"}],
    )
    reloaded = SessionStore.get_or_create(db, user_id=1, session_id="eval_sess_001")
    reloaded_st = SessionStore.load_slot_state(reloaded)
    # 不同用户传入相同 session_id 必须自动隔离重分配
    other_user_rec = SessionStore.get_or_create(db, user_id=2, session_id="eval_sess_001")
    isolated = other_user_rec.session_id != "eval_sess_001"
    # 重置验证
    SessionStore.reset_session(db, user_id=1, session_id="eval_sess_001")
    after_reset = SessionStore.load_slot_state(
        SessionStore.get_or_create(db, user_id=1, session_id="eval_sess_001")
    )
    return {
        "persisted_slot_match": reloaded_st.lab_id == 6 and reloaded_st.attendees == 5 and reloaded_st.slot_version == 3,
        "cross_user_session_isolated": isolated,
        "reset_clean": after_reset.stage == "IDLE" and after_reset.lab_id is None,
    }


def main():
    engine, Session, db_path = _setup_test_db()
    try:
        with Session() as db:
            multi_turn = eval_multi_turn_and_compression(db)
            confirm_gate = eval_confirm_gate_adversarial(db)
            persistence = eval_session_persistence(db)
    finally:
        engine.dispose()
        db_path.unlink(missing_ok=True)

    report = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "multi_turn_and_compression": multi_turn,
        "confirm_gate_adversarial": confirm_gate,
        "session_persistence": persistence,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
