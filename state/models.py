"""
状态模型定义（V2）
支持多人协商的结构化状态模型。

V2 新增：
- UserPreference: 每个参与者的独立偏好
- NegotiationRound: 每轮协商记录
- ConsensusTracker: 共识追踪器
- 乐观锁版本号强制执行
"""

import time
import uuid
from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator


class TripStatus(str, Enum):
    """状态机节点"""
    IDLE = "idle"
    COLLECTING = "collecting"               # 收集用户偏好中
    NEGOTIATING = "negotiating"             # 多人协商中
    PARTIAL_CONSENSUS = "partial_consensus" # 部分共识达成
    FULL_CONSENSUS = "full_consensus"       # 完全共识达成
    PLANNING = "planning"                   # 生成最终方案中
    REVIEWING = "reviewing"                 # 方案展示，等待确认
    CONFIRMED = "confirmed"                 # 用户已确认
    DELIVERED = "delivered"                 # 已交付最终行程
    TIMEOUT = "timeout"                     # 超时关闭


class FeedbackType(str, Enum):
    """协商反馈类型"""
    SUPPORT = "support"         # 支持
    OBJECT = "object"           # 反对
    MODIFY = "modify"           # 修改建议
    ABSTAIN = "abstain"         # 弃权


class Preferences(BaseModel):
    """用户偏好（结构化收集）- 发起人/单人模式使用"""
    destination: Optional[str] = None
    budget: Optional[float] = None
    duration: Optional[str] = None
    num_people: int = 1
    preferences: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)

    @field_validator("duration", mode="before")
    @classmethod
    def coerce_duration_to_str(cls, v):
        if v is not None and not isinstance(v, str):
            return str(v)
        return v

    def is_complete(self, required_fields: List[str]) -> bool:
        for field in required_fields:
            val = getattr(self, field, None)
            if val is None or (isinstance(val, str) and not val.strip()):
                return False
        return True

    def missing_fields(self, required_fields: List[str]) -> List[str]:
        missing = []
        for field in required_fields:
            val = getattr(self, field, None)
            if val is None or (isinstance(val, str) and not val.strip()):
                missing.append(field)
        return missing


class UserPreference(BaseModel):
    """单个参与者的偏好（V2 多人协商）"""
    user_id: str                                    # 用户标识（如 "A", "B", "C", "D"）
    display_name: str = ""                          # 显示名
    destination: Optional[str] = None
    budget: Optional[float] = None
    duration: Optional[str] = None
    preferences: List[str] = Field(default_factory=list)  # 偏好标签
    constraints: List[str] = Field(default_factory=list)  # 约束
    joined_at: float = Field(default_factory=time.time)
    is_active: bool = True                          # 是否活跃（超时未加入=false）

    def merge_to_preferences(self) -> Preferences:
        """将多人偏好合并为统一 Preferences（取交集/平均）"""
        return Preferences(
            destination=self.destination,
            budget=self.budget,
            duration=self.duration,
            preferences=self.preferences[:],
            constraints=self.constraints[:],
        )


class NegotiationFeedback(BaseModel):
    """单个 User Agent 的反馈"""
    user_id: str
    feedback_type: FeedbackType
    reason: str = ""                    # 反馈理由
    suggested_changes: Dict[str, Any] = Field(default_factory=dict)  # 修改建议


class NegotiationRound(BaseModel):
    """单轮协商记录"""
    round_number: int
    proposal: Dict[str, Any] = Field(default_factory=dict)  # 本轮提案
    feedbacks: Dict[str, NegotiationFeedback] = Field(default_factory=dict)  # user_id -> feedback
    started_at: float = Field(default_factory=time.time)
    completed_at: Optional[float] = None


class ConsensusTracker(BaseModel):
    """共识追踪器 - 按维度追踪共识状态"""
    destination: bool = False
    budget: bool = False
    duration: bool = False
    activities: bool = False

    @property
    def is_full_consensus(self) -> bool:
        return all([self.destination, self.budget, self.duration, self.activities])

    @property
    def consensus_count(self) -> int:
        return sum([self.destination, self.budget, self.duration, self.activities])

    @property
    def consensus_dimensions(self) -> List[str]:
        dims = []
        if self.destination: dims.append("目的地")
        if self.budget: dims.append("预算")
        if self.duration: dims.append("时长")
        if self.activities: dims.append("活动")
        return dims


class BudgetBreakdown(BaseModel):
    """预算分配明细"""
    transport: float = 0.0
    accommodation: float = 0.0
    food: float = 0.0
    tickets: float = 0.0
    other: float = 0.0

    @property
    def total(self) -> float:
        return sum([self.transport, self.accommodation, self.food, self.tickets, self.other])

    def validate(self, budget: float, tolerance: float = 0.1) -> tuple:
        total = self.total
        if total > budget * (1 + tolerance):
            return False, f"预算超支：预估 {total:.0f} 元，超出预算 {budget:.0f} 元"
        if total < budget * 0.3:
            return True, f"预算充裕：预估 {total:.0f} 元，剩余 {budget - total:.0f} 元"
        return True, f"预算合理：预估 {total:.0f} 元 / 预算 {budget:.0f} 元"


class Proposal(BaseModel):
    """行程方案"""
    destination: str = ""
    duration: str = ""
    budget_breakdown: BudgetBreakdown = Field(default_factory=BudgetBreakdown)
    schedule: List[Dict[str, Any]] = Field(default_factory=list)
    activities: List[str] = Field(default_factory=list)
    tips: List[str] = Field(default_factory=list)
    weather_summary: str = ""
    accommodation_recommendation: Dict[str, Any] = Field(default_factory=dict)
    generated_at: float = Field(default_factory=time.time)
    # V2: 记录方案被哪些用户支持
    supported_by: List[str] = Field(default_factory=list)
    opposed_by: List[str] = Field(default_factory=list)


class ConflictInfo(BaseModel):
    """冲突信息（Human-in-the-loop）"""
    type: str = ""            # "budget" | "schedule" | "preference" | "destination"
    description: str = ""
    options: List[str] = Field(default_factory=list)
    affected_users: List[str] = Field(default_factory=list)


class TripState(BaseModel):
    """
    核心状态模型 V2
    支持多人协商的完整状态机。
    """
    # 会话标识
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    status: TripStatus = TripStatus.IDLE

    # 单人偏好（V1 兼容，单人模式使用）
    preferences: Preferences = Field(default_factory=Preferences)

    # 多人参与者（V2）
    participants: Dict[str, UserPreference] = Field(default_factory=dict)  # user_id -> UserPreference
    initiator_id: str = ""  # 发起人 user_id

    # 协商（V2）
    negotiation_rounds: List[NegotiationRound] = Field(default_factory=list)
    current_round: int = 0
    consensus: ConsensusTracker = Field(default_factory=ConsensusTracker)

    # 方案
    current_proposal: Optional[Proposal] = None
    revision_count: int = 0
    max_revisions: int = 3

    # 消息历史
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    max_messages: int = 20

    # 工具调用结果缓存
    tool_results: Dict[str, Any] = Field(default_factory=dict)

    # 冲突
    conflicts: List[ConflictInfo] = Field(default_factory=list)

    # 乐观锁
    version: int = 0

    # 时间戳
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)

    # 确认超时
    confirmation_deadline: Optional[float] = None

    # 追踪
    trace_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])

    def touch(self):
        self.updated_at = time.time()
        self.version += 1

    def add_message(self, role: str, content: str, user_id: str = ""):
        msg = {"role": role, "content": content, "ts": time.time()}
        if user_id:
            msg["user_id"] = user_id
        self.messages.append(msg)
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
        self.touch()

    def get_context_summary(self) -> str:
        parts = [f"状态: {self.status.value}"]
        if self.preferences.destination:
            parts.append(f"目的地: {self.preferences.destination}")
        if self.preferences.budget:
            parts.append(f"预算: {self.preferences.budget}元")
        if self.preferences.duration:
            parts.append(f"时长: {self.preferences.duration}")
        if self.participants:
            parts.append(f"参与者: {len(self.participants)}人")
            for uid, pref in self.participants.items():
                summary_parts = []
                if pref.destination: summary_parts.append(f"想去{pref.destination}")
                if pref.budget: summary_parts.append(f"预算{pref.budget}元")
                if pref.preferences: summary_parts.append(f"偏好{','.join(pref.preferences)}")
                if summary_parts:
                    parts.append(f"  {uid}: {'; '.join(summary_parts)}")
        if self.consensus.consensus_count > 0:
            parts.append(f"共识维度: {self.consensus.consensus_dimensions}")
        if self.conflicts:
            parts.append(f"待解决冲突: {len(self.conflicts)}")
        return " | ".join(parts)

    def get_negotiation_summary(self) -> str:
        """生成协商状态摘要"""
        if not self.negotiation_rounds:
            return "尚未开始协商"
        last_round = self.negotiation_rounds[-1]
        supports = sum(1 for f in last_round.feedbacks.values() if f.feedback_type == FeedbackType.SUPPORT)
        objects = sum(1 for f in last_round.feedbacks.values() if f.feedback_type == FeedbackType.OBJECT)
        modifies = sum(1 for f in last_round.feedbacks.values() if f.feedback_type == FeedbackType.MODIFY)
        return f"第{last_round.round_number}轮: {supports}支持/{objects}反对/{modifies}修改建议"

    def check_version(self, expected_version: int) -> bool:
        """乐观锁检查"""
        return self.version == expected_version

    def add_participant(self, user_id: str, display_name: str = "") -> UserPreference:
        """添加参与者"""
        if user_id not in self.participants:
            pref = UserPreference(user_id=user_id, display_name=display_name or user_id)
            self.participants[user_id] = pref
            self.touch()
            return pref
        return self.participants[user_id]

    def get_active_participants(self) -> List[UserPreference]:
        """获取活跃参与者"""
        return [p for p in self.participants.values() if p.is_active]
