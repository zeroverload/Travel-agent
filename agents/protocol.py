"""
Multi-Agent 通信协议（V2）

定义 User Agent ↔ Coordinator 之间的消息格式、轮次控制、终止条件。

设计原则：
1. 结构化消息，非自然语言传递
2. 每条消息有明确的类型和负载
3. 支持序列化和持久化
"""

import time
import uuid
from enum import Enum
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field


class MessageType(str, Enum):
    """Agent 间通信消息类型"""
    # Coordinator → User Agents
    PROPOSAL = "proposal"               # 发送提案供评审
    ROUND_RESULT = "round_result"       # 本轮协商结果
    CONSENSUS_REACHED = "consensus"     # 共识达成通知
    NEGOTIATION_END = "negotiation_end" # 协商结束

    # User Agent → Coordinator
    FEEDBACK = "feedback"               # 反馈（支持/反对/修改建议）
    PREFERENCE_UPDATE = "pref_update"   # 偏好更新

    # 系统
    JOIN = "join"                       # 新成员加入
    TIMEOUT = "timeout"                 # 超时
    ERROR = "error"                     # 错误


class AgentMessage(BaseModel):
    """Agent 间通信消息"""
    msg_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    msg_type: MessageType
    sender_id: str          # 发送者 ("coordinator" 或 user_id)
    receiver_id: str = ""   # 接收者（空=广播）
    session_id: str = ""
    round_number: int = 0

    # 消息负载
    payload: Dict[str, Any] = Field(default_factory=dict)
    # 时间戳
    timestamp: float = Field(default_factory=time.time)

    # 便捷构造
    @classmethod
    def proposal_msg(cls, session_id: str, round_num: int, proposal: Dict) -> "AgentMessage":
        return cls(
            msg_type=MessageType.PROPOSAL,
            sender_id="coordinator",
            session_id=session_id,
            round_number=round_num,
            payload={"proposal": proposal},
        )

    @classmethod
    def feedback_msg(cls, session_id: str, user_id: str, round_num: int,
                     feedback_type: str, reason: str = "",
                     suggested_changes: Dict = None) -> "AgentMessage":
        return cls(
            msg_type=MessageType.FEEDBACK,
            sender_id=user_id,
            receiver_id="coordinator",
            session_id=session_id,
            round_number=round_num,
            payload={
                "feedback_type": feedback_type,
                "reason": reason,
                "suggested_changes": suggested_changes or {},
            },
        )

    @classmethod
    def join_msg(cls, session_id: str, user_id: str, display_name: str = "") -> "AgentMessage":
        return cls(
            msg_type=MessageType.JOIN,
            sender_id=user_id,
            session_id=session_id,
            payload={"display_name": display_name or user_id},
        )


class NegotiationContext(BaseModel):
    """协商上下文 - 传递给 User Agent 的结构化信息"""
    session_id: str
    round_number: int
    current_proposal: Dict[str, Any]       # 当前提案
    user_preference: Dict[str, Any]        # 该用户的偏好
    other_users_summary: List[Dict] = Field(default_factory=list)  # 其他用户偏好概要
    consensus_status: Dict[str, bool] = Field(default_factory=dict)  # 各维度共识状态
    history_summary: str = ""              # 历史协商摘要

    def to_prompt(self) -> str:
        """转换为 LLM prompt"""
        parts = [
            f"## 协商上下文",
            f"- 会话: {self.session_id}",
            f"- 当前轮次: 第 {self.round_number} 轮",
            f"- 共识状态: {self.consensus_status}",
            "",
            f"## 当前提案",
            f"{self.current_proposal}",
            "",
            f"## 你的偏好",
            f"{self.user_preference}",
        ]
        if self.other_users_summary:
            parts.append("")
            parts.append("## 其他参与者偏好")
            for u in self.other_users_summary:
                parts.append(f"- {u.get('user_id', '?')}: {u}")
        if self.history_summary:
            parts.append("")
            parts.append(f"## 历史协商记录")
            parts.append(self.history_summary)

        return "\n".join(parts)
