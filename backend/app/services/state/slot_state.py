"""结构化多轮槽位状态机（Pydantic v2）与代码级确认门禁。

解决的核心问题：
1. 多轮预约中反复改期、换实验室、换设备、增减人数、中途插问规章时的意图漂移与旧字段残留；
2. 将“确认后才能写库”从不可靠的 Prompt 软约束升级为代码层硬拦截（ConfirmationGate）；
3. 为 Step 3 的 Top-3 冲突替代方案选择提供统一的状态槽位协议。
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.models.equipment import Equipment
from app.models.lab import Lab

StageType = Literal[
    "IDLE",
    "COLLECTING",
    "CONFLICT_RESOLVED",
    "AWAITING_CONFIRM",
    "SUBMITTED",
]
IntentType = Literal["idle", "reserve", "qa", "query"]

# 中文数字映射（用于解析“下午两点半”“10个人”等自然表达）
_CN_NUM_MAP = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}

_WEEKDAY_MAP = {
    "一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6,
}

# 明确预约意图信号
_RESERVE_TRIGGERS = (
    "预约", "预订", "约一下", "帮我约", "想约", "要约", "改到", "改期", "改成",
    "换成", "换回", "改为", "改约", "调整为", "选方案", "方案", "人数", "个人", "人一起",
)

# 明确规则/知识库/查询插问信号
_QA_TRIGGERS = (
    "规范", "规则", "规定", "手册", "怎么办", "怎么操作", "怎么用", "怎么处置",
    "开放吗", "开放时间", "扣分", "爽约", "罚款", "资质", "有效期", "护目镜",
    "废液", "灭火", "配平", "宽限期", "报备", "红线", "违约", "能不能戴",
    "多少台", "有哪些", "有什么设备", "查一下", "我的预约", "历史预约",
)

# 阻断确认的否定/修改/核对意图词
_NON_CONFIRM_MARKERS = (
    "先别", "不要", "别提交", "暂不", "等等", "不对", "算了", "改", "换", "调整",
    "问一下", "顺便", "核对", "是不是", "吗", "？", "?", "如果", "取消", "不约",
)

# 明确确认指令模式
_CONFIRM_EXACT_PATTERNS = (
    re.compile(r"^(?:好的[，,。！!\s]*)?(?:我)?确认(?:预约|提交|下单)?[。！!]*$"),
    re.compile(r"^(?:就这样|没问题|可以)[，,。\s]*(?:确认|提交|帮我)?(?:预约|提交)?[。！!]*$"),
    re.compile(r"^(?:确认无误|确定预约|立即预约|帮我提交(?:吧)?|提交预约|确认提交)[。！!]*$"),
    re.compile(r"^(?:好|好的|行|可以|没问题)[，,。\s]*(?:就按这个|就这样)(?:预约|提交)?[。！!]*$"),
)

# 明确取消当前预约流程
_CANCEL_FLOW_RE = re.compile(r"(?:算了不约了|取消这次预约|不预约了|清空预约|重新开始预约)")

# 明确放弃设备（仅预约整间实验室）
_CLEAR_EQUIPMENT_RE = re.compile(
    r"(?:不用[\u4e00-\u9fa5A-Za-z0-9]{1,12}了|不需要设备|不要设备|不约设备|只约实验室|只预约实验室|包场预约)"
)

# 选择替代方案编号（为 Step 3 Top-3 替代方案直连）
_SELECT_OPTION_RE = re.compile(r"(?:选|选择|用|就选|采纳)?\s*(?:替代)?方案\s*([123一二三])")


class SlotChangeRecord(BaseModel):
    field: str
    old_value: Any = None
    new_value: Any = None
    reason: str = "user_update"


class GateDecision(BaseModel):
    allowed: bool
    reason: str
    missing_fields: list[str] = Field(default_factory=list)


class SlotMergeOutcome(BaseModel):
    state: "ReservationSlotState"
    changes: list[SlotChangeRecord] = Field(default_factory=list)
    cascade_cleared: list[str] = Field(default_factory=list)
    is_interleaved_qa: bool = False
    is_explicit_confirm: bool = False
    selected_option_index: int | None = None
    gate_decision: GateDecision


class ReservationSlotState(BaseModel):
    """多轮实验室预约的结构化状态机（Single Source of Truth）。"""

    intent: IntentType = "idle"
    stage: StageType = "IDLE"

    lab_id: int | None = None
    lab_name: str | None = None
    equipment_id: int | None = None
    equipment_name: str | None = None
    equipment_explicitly_none: bool = False

    date: str | None = None
    start_time: str | None = None
    end_time: str | None = None
    attendees: int = 1
    attendees_explicit: bool = False
    remark: str | None = None

    slot_version: int = 0
    confirmed_version: int | None = None
    pending_alternatives: list[dict[str, Any]] = Field(default_factory=list)
    last_conflict_summary: str | None = None
    missing_fields: list[str] = Field(default_factory=list)

    def compute_missing_fields(self) -> list[str]:
        missing: list[str] = []
        if not self.lab_id:
            missing.append("lab_id")
        if not self.date:
            missing.append("date")
        if not self.start_time:
            missing.append("start_time")
        if not self.end_time:
            missing.append("end_time")
        if self.attendees is None or self.attendees < 1:
            missing.append("attendees")
        self.missing_fields = missing
        return missing

    def is_core_complete(self) -> bool:
        return len(self.compute_missing_fields()) == 0

    def has_any_slot(self) -> bool:
        return any(
            [
                self.lab_id is not None,
                self.equipment_id is not None,
                self.date is not None,
                self.start_time is not None,
                self.end_time is not None,
                self.attendees_explicit,
            ]
        )

    def to_anchor_dict(self) -> dict[str, Any]:
        """生成供 L3 上下文注入与前端展示的紧凑真相锚点。"""
        self.compute_missing_fields()
        return {
            "intent": self.intent,
            "stage": self.stage,
            "slot_version": self.slot_version,
            "lab_id": self.lab_id,
            "lab_name": self.lab_name,
            "equipment_id": self.equipment_id,
            "equipment_name": self.equipment_name,
            "date": self.date,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "attendees": self.attendees,
            "missing_fields": self.missing_fields,
            "has_pending_alternatives": len(self.pending_alternatives) > 0,
            "last_conflict_summary": self.last_conflict_summary,
        }

    def format_confirmation_card(self) -> str:
        target = (
            f"{self.lab_name}（ID:{self.lab_id}） - {self.equipment_name}（ID:{self.equipment_id}）"
            if self.equipment_id
            else f"{self.lab_name}（ID:{self.lab_id}，整间实验室预约）"
        )
        return (
            "请核对以下预约信息（槽位版本 v"
            f"{self.slot_version}）：\n"
            f"- 预约资源：{target}\n"
            f"- 预约日期：{self.date}\n"
            f"- 预约时段：{self.start_time} - {self.end_time}\n"
            f"- 实验人数：{self.attendees} 人\n"
            "确认无误请回复【确认预约】，如需修改日期、时段、设备或人数请直接告诉我。"
        )


def _cn_to_int(token: str) -> int | None:
    token = token.strip()
    if token.isdigit():
        return int(token)
    if token in _CN_NUM_MAP:
        return _CN_NUM_MAP[token]
    if token.startswith("十") and len(token) == 2 and token[1] in _CN_NUM_MAP:
        return 10 + _CN_NUM_MAP[token[1]]
    if len(token) == 2 and token[0] in _CN_NUM_MAP and token[1] == "十":
        return _CN_NUM_MAP[token[0]] * 10
    if len(token) == 3 and token[1] == "十" and token[0] in _CN_NUM_MAP and token[2] in _CN_NUM_MAP:
        return _CN_NUM_MAP[token[0]] * 10 + _CN_NUM_MAP[token[2]]
    return None


def _parse_single_time(raw: str, period_hint: str | None = None) -> str | None:
    """将 '14:30' / '2点半' / '下午两点' / '1点半' 解析为 'HH:MM'。"""
    s = raw.strip()
    m_colon = re.match(r"^(\d{1,2})\s*[:：]\s*(\d{2})$", s)
    if m_colon:
        h, m = int(m_colon.group(1)), int(m_colon.group(2))
        if period_hint in ("下午", "晚上", "傍晚") and 1 <= h <= 11:
            h += 12
        if 0 <= h <= 23 and 0 <= m <= 59:
            return f"{h:02d}:{m:02d}"
        return None

    m_cn = re.match(r"^([零〇一二两三四五六七八九十\d]{1,3})\s*(?:点|时)(半|([0-5]?\d)分?)?$", s)
    if m_cn:
        h = _cn_to_int(m_cn.group(1))
        if h is None:
            return None
        tail = m_cn.group(2)
        if tail == "半":
            m = 30
        elif m_cn.group(3):
            m = int(m_cn.group(3))
        else:
            m = 0
        if period_hint in ("下午", "晚上", "傍晚") and 1 <= h <= 11:
            h += 12
        elif period_hint is None and 1 <= h <= 7:
            # 实验室不会预约凌晨 1~7 点，口语“2点到4点”默认下午
            h += 12
        if 0 <= h <= 23 and 0 <= m <= 59:
            return f"{h:02d}:{m:02d}"
    return None


def extract_date(text: str, now: datetime | None = None) -> str | None:
    ref = now or datetime.now()
    # 1. 显式 YYYY-MM-DD
    m_iso = re.search(r"(20\d{2})[-/.年](\d{1,2})[-/.月](\d{1,2})日?", text)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            pass

    # 2. M月D日 / M月D号
    m_md = re.search(r"(\d{1,2})月(\d{1,2})[日号]", text)
    if m_md:
        mo, d = int(m_md.group(1)), int(m_md.group(2))
        try:
            dt = datetime(ref.year, mo, d)
            if dt.date() < ref.date():
                dt = datetime(ref.year + 1, mo, d)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    # 3. 相对日期
    if "大后天" in text:
        return (ref + timedelta(days=3)).strftime("%Y-%m-%d")
    if "后天" in text:
        return (ref + timedelta(days=2)).strftime("%Y-%m-%d")
    if "明天" in text or "明日" in text:
        return (ref + timedelta(days=1)).strftime("%Y-%m-%d")
    if "今天" in text or "今日" in text:
        return ref.strftime("%Y-%m-%d")

    # 4. 本周/下周 X
    m_wk = re.search(r"(下周|本周|这周|周|星期)([一二三四五六日天])", text)
    if m_wk:
        prefix, wd_char = m_wk.group(1), m_wk.group(2)
        target_wd = _WEEKDAY_MAP[wd_char]
        cur_wd = ref.weekday()
        if prefix == "下周":
            delta = (7 - cur_wd) + target_wd
        else:
            delta = (target_wd - cur_wd) % 7
            if delta == 0 and prefix in ("周", "星期"):
                delta = 7
        return (ref + timedelta(days=delta)).strftime("%Y-%m-%d")

    return None


def extract_time_range(text: str) -> tuple[str | None, str | None]:
    # 1. 标准 HH:MM - HH:MM（可带上午/下午前缀）
    m_std = re.search(
        r"(上午|早上|中午|下午|晚上|傍晚)?\s*(\d{1,2}[:：]\d{2})\s*(?:[-~～至到]+)\s*(上午|早上|中午|下午|晚上|傍晚)?\s*(\d{1,2}[:：]\d{2})",
        text,
    )
    if m_std:
        p1, t1, p2, t2 = m_std.group(1), m_std.group(2), m_std.group(3), m_std.group(4)
        s = _parse_single_time(t1, p1)
        e = _parse_single_time(t2, p2 or p1)
        if s and e:
            return s, e

    # 2. 中文口语：“下午两点到四点”“上午 9 点到 11 点”“下午 1 点半到 4 点半”
    m_cn = re.search(
        r"(上午|早上|中午|下午|晚上|傍晚)?\s*([零〇一二两三四五六七八九十\d]{1,3}\s*(?:点|时)(?:半|[0-5]?\d分?)?)\s*(?:[-~～至到]+)\s*(上午|早上|中午|下午|晚上|傍晚)?\s*([零〇一二两三四五六七八九十\d]{1,3}\s*(?:点|时)(?:半|[0-5]?\d分?)?)",
        text,
    )
    if m_cn:
        p1, t1, p2, t2 = m_cn.group(1), m_cn.group(2), m_cn.group(3), m_cn.group(4)
        s = _parse_single_time(t1, p1)
        e = _parse_single_time(t2, p2 or p1)
        if s and e:
            return s, e

    return None, None


def extract_attendees(text: str) -> int | None:
    # 排除规章讨论句中的数字（如“超过 15 人的实验演示需要提前多少小时报备”）
    if any(kw in text for kw in ("报备", "容量为", "容得下", "规章", "细则")) and "我们" not in text and "一共" not in text and "改成" not in text and "精简" not in text:
        return None
    m = re.search(
        r"(?:一共|共|有|改成|改为|调整为|精简到|减少到|增加到|人数(?:为|是|改成|改为)?|带|约)?\s*([零〇一二两三四五六七八九十\d]{1,3})\s*(?:个|名|位)?人(?:一起|参加|做实验|演示|使用|来)?",
        text,
    )
    if m:
        val = _cn_to_int(m.group(1))
        if val is not None and 1 <= val <= 200:
            return val
    return None


def is_explicit_confirmation(text: str) -> bool:
    """严格判定用户输入是否为明确无歧义的确认提交指令。"""
    cleaned = (text or "").strip()
    if not cleaned or len(cleaned) > 28:
        return False
    if any(marker in cleaned for marker in _NON_CONFIRM_MARKERS):
        return False
    return any(pat.match(cleaned) for pat in _CONFIRM_EXACT_PATTERNS)


def is_interleaved_qa_message(text: str) -> bool:
    """识别预约流程中穿插的纯知识库问答/只读查询，防止污染已有槽位。"""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    has_qa = any(kw in cleaned for kw in _QA_TRIGGERS) or ("？" in cleaned or "?" in cleaned)
    has_strong_modify = any(
        kw in cleaned
        for kw in ("帮我约", "我要约", "我想约", "帮我预约", "我想预约", "改到", "改期", "改成", "换成", "换回", "改为", "改约", "精简到", "选方案", "确认预约")
    )
    if "先别提交" in cleaned or "顺便问" in cleaned or "帮我再核对" in cleaned or "核对一下" in cleaned:
        return True
    return has_qa and not has_strong_modify


class SlotStateMachine:
    """管理单个会话的槽位增量合并、级联清理与代码级确认门禁。"""

    @staticmethod
    def _load_catalog(db: Session) -> tuple[list[Lab], list[Equipment]]:
        labs = db.query(Lab).order_by(Lab.id.asc()).all()
        equipments = db.query(Equipment).order_by(Equipment.id.asc()).all()
        return labs, equipments

    @staticmethod
    def _match_lab(text: str, labs: list[Lab]) -> Lab | None:
        # 优先按名称长度降序匹配，避免“智能实验室”误撞“人工智能实验室”
        sorted_labs = sorted(labs, key=lambda x: len(x.name or ""), reverse=True)
        for lab in sorted_labs:
            if lab.name and lab.name in text:
                return lab
        # 常见简称/繁简别名兜底
        alias_map = {
            "AI实验室": "人工智能实验室",
            "ai实验室": "人工智能实验室",
            "科学实验室": "科學实验室",
            "计网实验室": "計網实验室",
            "软工实验室": "软件工程实验室",
        }
        for alias, canonical in alias_map.items():
            if alias in text:
                for lab in labs:
                    if lab.name == canonical:
                        return lab
        return None

    @staticmethod
    def _match_equipment(
        text: str,
        equipments: list[Equipment],
        target_lab_id: int | None,
        labs_by_id: dict[int, Lab],
    ) -> Equipment | None:
        t_low = text.lower()
        # 排除“不用 XXX 了”语境里的被弃用设备
        negated_spans = [m.group(0).lower() for m in re.finditer(r"不用[\u4e00-\u9fa5A-Za-z0-9\s]{1,12}了", text)]

        candidates: list[Equipment] = []
        sorted_eq = sorted(equipments, key=lambda x: len(x.name or ""), reverse=True)
        for eq in sorted_eq:
            name = (eq.name or "").strip()
            if not name:
                continue
            name_low = name.lower()
            aliases = {name_low}
            if "rtx4090" in name_low:
                aliases.update({"4090", "rtx 4090"})
            if "ur5" in name_low:
                aliases.update({"ur5", "机械臂"})
            if "深度相机" in name_low or "realsense" in name_low:
                aliases.update({"realsense", "d435i", "深度相机"})
            if "gpu 训练服务器" in name_low:
                aliases.update({"gpu服务器", "gpu训练服务器", "训练服务器"})
            if "激光雷达" in name_low or "livox" in name_low:
                aliases.update({"livox", "激光雷达"})
            if "氦氖激光器" in name_low:
                aliases.update({"激光器", "氦氖激光器"})
            if "pcr" in name_low:
                aliases.update({"pcr", "pcr仪"})

            matched_alias = next((a for a in sorted(aliases, key=len, reverse=True) if a in t_low), None)
            if not matched_alias:
                continue
            # 如果匹配词只出现在“不用XX了”短语里，则跳过
            if negated_spans and all(matched_alias in ns for ns in negated_spans):
                # 检查在非否定区域是否也出现
                cleaned_t = t_low
                for ns in negated_spans:
                    cleaned_t = cleaned_t.replace(ns, "")
                if matched_alias not in cleaned_t:
                    continue
            candidates.append(eq)

        if not candidates:
            return None

        # 优先选择属于当前目标实验室的设备
        if target_lab_id is not None:
            in_target = [c for c in candidates if c.lab_id == target_lab_id]
            if in_target:
                return in_target[0]

        # 其次优先选择所在实验室开放且设备正常的设备（例如 RTX4090 优先选人工智能实验室而非已关闭的智能实验室）
        healthy = [
            c
            for c in candidates
            if c.status == 1 and (labs_by_id.get(c.lab_id) is not None and labs_by_id[c.lab_id].status == 1)
        ]
        if healthy:
            return healthy[0]
        return candidates[0]

    @classmethod
    def merge_user_turn(
        cls,
        db: Session,
        state: ReservationSlotState,
        user_text: str,
        now: datetime | None = None,
    ) -> SlotMergeOutcome:
        """确定性地将一轮用户输入合并进槽位状态机，执行级联清理并输出确认门禁判定。"""
        text = (user_text or "").strip()
        new_state = state.model_copy(deep=True)
        changes: list[SlotChangeRecord] = []
        cascade_cleared: list[str] = []

        # 0. 用户取消当前预约流程
        if _CANCEL_FLOW_RE.search(text):
            reset_state = ReservationSlotState()
            return SlotMergeOutcome(
                state=reset_state,
                changes=[SlotChangeRecord(field="stage", old_value=state.stage, new_value="IDLE", reason="user_cancel")],
                gate_decision=GateDecision(allowed=False, reason="用户已取消当前预约流程"),
            )

        # 1. 检测是否为预约中途插问（只读 QA / 核对 / 阻断提交）
        interleaved_qa = is_interleaved_qa_message(text)
        explicit_confirm = is_explicit_confirmation(text)

        # 2. 检查是否正在选择 Step 3 生成的替代方案（例如“选方案2”）
        selected_opt_idx: int | None = None
        if new_state.pending_alternatives:
            m_opt = _SELECT_OPTION_RE.search(text)
            if m_opt:
                idx_map = {"1": 0, "一": 0, "2": 1, "二": 1, "3": 2, "三": 2}
                cand_idx = idx_map.get(m_opt.group(1))
                if cand_idx is not None and cand_idx < len(new_state.pending_alternatives):
                    selected_opt_idx = cand_idx
                    alt = new_state.pending_alternatives[cand_idx]
                    for f in ("lab_id", "lab_name", "equipment_id", "equipment_name", "date", "start_time", "end_time", "attendees"):
                        if f in alt and alt[f] != getattr(new_state, f):
                            changes.append(
                                SlotChangeRecord(
                                    field=f,
                                    old_value=getattr(new_state, f),
                                    new_value=alt[f],
                                    reason=f"select_alternative_{cand_idx + 1}",
                                )
                            )
                            setattr(new_state, f, alt[f])
                    new_state.intent = "reserve"
                    new_state.slot_version += 1
                    new_state.confirmed_version = None
                    new_state.pending_alternatives = []
                    new_state.last_conflict_summary = None
                    new_state.stage = "AWAITING_CONFIRM" if new_state.is_core_complete() else "COLLECTING"
                    gate = cls.evaluate_confirm_gate(new_state, text, is_confirm_turn=False, had_slot_change=True)
                    return SlotMergeOutcome(
                        state=new_state,
                        changes=changes,
                        is_interleaved_qa=False,
                        is_explicit_confirm=False,
                        selected_option_index=selected_opt_idx,
                        gate_decision=gate,
                    )

        # 3. 若是纯插问（如“顺便问一下安全规范”“先别提交，周末开放吗？”），冻结保护现有槽位
        if interleaved_qa:
            if not new_state.has_any_slot():
                new_state.intent = "qa"
            new_state.compute_missing_fields()
            gate = GateDecision(allowed=False, reason="本轮为插问/核对意图，已冻结当前预约槽位并拦截写库", missing_fields=new_state.missing_fields)
            return SlotMergeOutcome(
                state=new_state,
                is_interleaved_qa=True,
                is_explicit_confirm=False,
                gate_decision=gate,
            )

        # 4. 识别是否为纯确认指令（无槽位变更）
        if explicit_confirm:
            gate = cls.evaluate_confirm_gate(new_state, text, is_confirm_turn=True, had_slot_change=False)
            if gate.allowed:
                new_state.confirmed_version = new_state.slot_version
            return SlotMergeOutcome(
                state=new_state,
                is_interleaved_qa=False,
                is_explicit_confirm=True,
                gate_decision=gate,
            )

        # 5. 增量槽位提取与实体对齐
        labs, equipments = cls._load_catalog(db)
        labs_by_id = {lab.id: lab for lab in labs}

        matched_lab = cls._match_lab(text, labs)
        clear_eq = bool(_CLEAR_EQUIPMENT_RE.search(text))
        # 判断目标实验室上下文：若本轮指明了新实验室，先用新实验室 ID 匹配设备
        probe_lab_id = matched_lab.id if matched_lab else new_state.lab_id
        matched_eq = cls._match_equipment(text, equipments, probe_lab_id, labs_by_id)
        parsed_date = extract_date(text, now=now)
        parsed_start, parsed_end = extract_time_range(text)
        parsed_attendees = extract_attendees(text)

        # 若设备唯一归属另一实验室且用户未同时显式指定冲突实验室，自动联动切换实验室
        if matched_eq is not None and matched_lab is None:
            eq_lab = labs_by_id.get(matched_eq.lab_id)
            if eq_lab is not None and eq_lab.id != new_state.lab_id:
                matched_lab = eq_lab

        # 5.1 实验室变更 + 级联清理旧设备
        lab_switched = False
        if matched_lab is not None and matched_lab.id != new_state.lab_id:
            lab_switched = True
            changes.append(
                SlotChangeRecord(
                    field="lab_id",
                    old_value=new_state.lab_id,
                    new_value=matched_lab.id,
                )
            )
            new_state.lab_id = matched_lab.id
            new_state.lab_name = matched_lab.name

            # 级联清理：切换实验室时，若旧设备不属于新实验室且本轮未指定新设备，必须清空旧设备
            if new_state.equipment_id is not None and (
                matched_eq is None or matched_eq.lab_id != matched_lab.id
            ):
                cascade_cleared.append(f"equipment_id({new_state.equipment_name})")
                changes.append(
                    SlotChangeRecord(
                        field="equipment_id",
                        old_value=new_state.equipment_id,
                        new_value=None,
                        reason="cascade_clear_on_lab_switch",
                    )
                )
                new_state.equipment_id = None
                new_state.equipment_name = None
                new_state.equipment_explicitly_none = False

        # 5.2 设备变更 / 显式清空设备
        if matched_eq is not None:
            if matched_eq.id != new_state.equipment_id:
                changes.append(
                    SlotChangeRecord(
                        field="equipment_id",
                        old_value=new_state.equipment_id,
                        new_value=matched_eq.id,
                    )
                )
                new_state.equipment_id = matched_eq.id
                new_state.equipment_name = matched_eq.name
                new_state.equipment_explicitly_none = False
            # 确保 lab_id 与设备归属一致
            if new_state.lab_id != matched_eq.lab_id and matched_eq.lab_id in labs_by_id:
                eq_lab = labs_by_id[matched_eq.lab_id]
                new_state.lab_id = eq_lab.id
                new_state.lab_name = eq_lab.name
        elif clear_eq and new_state.equipment_id is not None:
            cascade_cleared.append(f"equipment_id({new_state.equipment_name})")
            changes.append(
                SlotChangeRecord(
                    field="equipment_id",
                    old_value=new_state.equipment_id,
                    new_value=None,
                    reason="user_cleared_equipment",
                )
            )
            new_state.equipment_id = None
            new_state.equipment_name = None
            new_state.equipment_explicitly_none = True

        # 5.3 日期 / 时段 / 人数增量更新
        if parsed_date is not None and parsed_date != new_state.date:
            changes.append(SlotChangeRecord(field="date", old_value=new_state.date, new_value=parsed_date))
            new_state.date = parsed_date

        if parsed_start is not None and parsed_end is not None:
            if parsed_start != new_state.start_time or parsed_end != new_state.end_time:
                changes.append(
                    SlotChangeRecord(
                        field="time_range",
                        old_value=f"{new_state.start_time}-{new_state.end_time}",
                        new_value=f"{parsed_start}-{parsed_end}",
                    )
                )
                new_state.start_time = parsed_start
                new_state.end_time = parsed_end

        if parsed_attendees is not None and (
            parsed_attendees != new_state.attendees or not new_state.attendees_explicit
        ):
            changes.append(
                SlotChangeRecord(
                    field="attendees",
                    old_value=new_state.attendees,
                    new_value=parsed_attendees,
                )
            )
            new_state.attendees = parsed_attendees
            new_state.attendees_explicit = True

        # 6. 状态迁移与版本递进
        has_reserve_intent = any(kw in text for kw in _RESERVE_TRIGGERS) or bool(changes) or new_state.intent == "reserve"
        had_slot_change = bool(changes)

        if had_slot_change:
            new_state.intent = "reserve"
            new_state.slot_version += 1
            # 任何核心槽位修改都会作废旧确认态和旧替代方案
            new_state.confirmed_version = None
            new_state.pending_alternatives = []
            new_state.last_conflict_summary = None
            if new_state.is_core_complete():
                new_state.stage = "AWAITING_CONFIRM"
            else:
                new_state.stage = "COLLECTING"
        elif has_reserve_intent and new_state.stage == "IDLE":
            new_state.intent = "reserve"
            new_state.stage = "AWAITING_CONFIRM" if new_state.is_core_complete() else "COLLECTING"
        else:
            new_state.compute_missing_fields()

        gate = cls.evaluate_confirm_gate(
            new_state,
            text,
            is_confirm_turn=False,
            had_slot_change=had_slot_change,
        )
        return SlotMergeOutcome(
            state=new_state,
            changes=changes,
            cascade_cleared=cascade_cleared,
            is_interleaved_qa=False,
            is_explicit_confirm=False,
            gate_decision=gate,
        )

    @staticmethod
    def evaluate_confirm_gate(
        state: ReservationSlotState,
        user_text: str,
        *,
        is_confirm_turn: bool,
        had_slot_change: bool,
    ) -> GateDecision:
        """代码级硬门禁：决定本轮是否允许调用 create_lab_reservation 写入数据库。"""
        missing = state.compute_missing_fields()
        if missing:
            return GateDecision(
                allowed=False,
                reason=f"槽位不完整，缺少必填字段：{', '.join(missing)}",
                missing_fields=missing,
            )
        if had_slot_change:
            return GateDecision(
                allowed=False,
                reason="本轮修改了预约槽位，必须先向用户复述最新信息并等待二次确认",
            )
        if state.stage != "AWAITING_CONFIRM":
            return GateDecision(
                allowed=False,
                reason=f"当前状态机阶段为 {state.stage}，未经过复述待确认阶段（AWAITING_CONFIRM），禁止直接落库",
            )
        if not is_confirm_turn or not is_explicit_confirmation(user_text):
            return GateDecision(
                allowed=False,
                reason="未检测到明确的二次确认指令（如【确认预约】），代码级门禁拦截提交",
            )
        return GateDecision(
            allowed=True,
            reason=f"已通过状态机确认门禁（stage=AWAITING_CONFIRM, slot_version=v{state.slot_version}）",
        )
