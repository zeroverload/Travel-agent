"""
状态模型定义
定义状态机所有状态的 Pydantic Model，是系统的核心数据结构。

设计原则：
1. 结构化状态替代对话历史 → Token 消耗 O(n²) → O(n)
2. 所有字段有默认值 → 任何节点都能安全读取
3. V2 预留字段（participants, negotiation_round）→ 平滑升级
"""

import time
import uuid
from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator


class TripStatus(str, Enum):
    """状态机节点/状态"""
    IDLE = "idle"                           # 空闲，等待开始
    COLLECTING = "collecting"               # 收集用户偏好中
    PLANNING = "planning"                   # 生成方案中
    REVIEWING = "reviewing"                 # 方案展示，等待反馈
    CONFIRMED = "confirmed"                 # 用户已确认
    DELIVERED = "delivered"                 # 已交付最终行程
    # V2 扩展
    NEGOTIATING = "negotiating"             # 多人协商中
    PARTIAL_CONSENSUS = "partial_consensus" # 部分共识


class Preferences(BaseModel):
    """用户偏好（结构化收集）"""
    destination: Optional[str] = None       # 目的地
    budget: Optional[float] = None          # 预算（元）
    duration: Optional[str] = None          # 时长（如 "周末"、"3天"）
    num_people: int = 1                     # 人数

    @field_validator("duration", mode="before")
    @classmethod
    def coerce_duration_to_str(cls, v):
        """LLM 可能返回数字（如 2 代表2天），自动转为字符串"""
        if v is not None and not isinstance(v, str):
            return str(v)
        return v
    preferences: List[str] = Field(default_factory=list)  # 偏好标签（美食/户外/文化等）
    constraints: List[str] = Field(default_factory=list)  # 约束（不去某地、不吃辣等）

    def is_complete(self, required_fields: List[str]) -> bool:
        """检查必要字段是否齐全"""
        for field in required_fields:
            val = getattr(self, field, None)
            if val is None or (isinstance(val, str) and not val.strip()):
                return False
        return True

    def missing_fields(self, required_fields: List[str]) -> List[str]:
        """返回缺失的必要字段"""
        missing = []
        for field in required_fields:
            val = getattr(self, field, None)
            if val is None or (isinstance(val, str) and not val.strip()):
                missing.append(field)
        return missing


class BudgetBreakdown(BaseModel):
    """预算分配明细"""
    transport: float = 0.0      # 交通
    accommodation: float = 0.0  # 住宿
    food: float = 0.0           # 餐饮
    tickets: float = 0.0        # 门票
    other: float = 0.0          # 其他

    @property
    def total(self) -> float:
        return sum([self.transport, self.accommodation, self.food, self.tickets, self.other])

    def validate(self, budget: float, tolerance: float = 0.1) -> tuple:
        """
        校验预算是否合理
        返回: (is_valid: bool, message: str)
        """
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
    schedule: List[Dict[str, Any]] = Field(default_factory=list)  # 每日行程
    activities: List[str] = Field(default_factory=list)           # 活动列表
    tips: List[str] = Field(default_factory=list)                 # 出行提示
    weather_summary: str = ""                                     # 天气概况
    accommodation_recommendation: Dict[str, Any] = Field(default_factory=dict)  # 住宿推荐
    generated_at: float = Field(default_factory=time.time)        # 生成时间


class ConflictInfo(BaseModel):
    """冲突信息（Human-in-the-loop）"""
    type: str = ""            # "budget" | "schedule" | "preference"
    description: str = ""     # 冲突描述
    options: List[str] = Field(default_factory=list)  # 可选方案


class TripState(BaseModel):
    """
    核心状态模型 - 状态机的全部状态
    这是整个系统的数据中枢，所有模块都读写这个对象。
    """
    # 会话标识
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    status: TripStatus = TripStatus.IDLE

    # 偏好（结构化收集）
    preferences: Preferences = Field(default_factory=Preferences)

    # 方案
    current_proposal: Optional[Proposal] = None
    revision_count: int = 0
    max_revisions: int = 3

    # 消息历史（仅保留最近几轮，控制 Token）
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    max_messages: int = 20  # 最多保留 20 条消息

    # 工具调用结果缓存
    tool_results: Dict[str, Any] = Field(default_factory=dict)

    # 冲突（Human-in-the-loop）
    conflicts: List[ConflictInfo] = Field(default_factory=list)

    # 版本控制（乐观锁，V2 多人用）
    version: int = 0

    # 时间戳
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)

    # 参与者（V2 多人协商预留）
    participants: List[str] = Field(default_factory=list)
    negotiation_round: int = 0

    # 追踪
    trace_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])

    def touch(self):
        """更新时间戳和版本号"""
        self.updated_at = time.time()
        self.version += 1

    def add_message(self, role: str, content: str):
        """添加消息，自动裁剪"""
        self.messages.append({"role": role, "content": content, "ts": time.time()})
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
        self.touch()

    def get_context_summary(self) -> str:
        """生成结构化上下文摘要（替代完整对话历史，节省 Token）"""
        parts = [f"状态: {self.status.value}"]

        if self.preferences.destination:
            parts.append(f"目的地: {self.preferences.destination}")
        if self.preferences.budget:
            parts.append(f"预算: {self.preferences.budget}元")
        if self.preferences.duration:
            parts.append(f"时长: {self.preferences.duration}")
        if self.preferences.num_people > 1:
            parts.append(f"人数: {self.preferences.num_people}")
        if self.preferences.preferences:
            parts.append(f"偏好: {', '.join(self.preferences.preferences)}")
        if self.conflicts:
            parts.append(f"待解决冲突: {len(self.conflicts)}")

        return " | ".join(parts)
