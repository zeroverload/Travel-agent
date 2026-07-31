"""
User Agent（V2）

每个 User Agent 代表一个参与者的偏好和利益。
职责：
1. 接收 Coordinator 发来的提案
2. 根据自身偏好评估提案
3. 生成结构化反馈（支持/反对/修改建议）
4. 通过 LLM 做智能评估

设计原则：
- 每个 User Agent 有独立的 LLM 调用（模拟独立思考）
- 反馈是结构化的（FeedbackType + reason + suggested_changes）
- 支持偏好更新
"""

import logging
from typing import Optional, Dict, Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from .protocol import AgentMessage, NegotiationContext, MessageType
from state.models import (
    TripState, UserPreference, NegotiationFeedback, FeedbackType, NegotiationRound
)
from config.rules import get_rules

logger = logging.getLogger(__name__)


USER_AGENT_SYSTEM_PROMPT = """你是一个旅行协商参与者（{user_id}），你正在和朋友们一起规划一次旅行。

## 你的偏好
- 目的地偏好：{destination_pref}
- 预算：{budget}元
- 时长：{duration}
- 活动偏好：{activity_pref}
- 约束：{constraints}

## 你的角色
- 你要根据自身偏好评估当前提案
- 如果提案符合你的偏好，表示支持
- 如果提案与你的偏好冲突，表示反对并说明原因
- 如果提案部分符合，可以提出修改建议
- 你要像真实用户一样思考，不要过于理想化
- 考虑预算可行性，如果超预算要指出

## 输出格式
请以 JSON 格式输出你的反馈：
{{
    "feedback_type": "support" | "object" | "modify",
    "reason": "你的理由（简洁）",
    "suggested_changes": {{
        // 仅当 feedback_type 为 modify 时填写
        // 例如: {{"destination": "改为杭州"}}, {{"budget": 500}}
    }}
}}

只返回 JSON，不要其他内容。"""


class UserAgent:
    """
    代表单个参与者的 Agent

    每个 User Agent：
    - 持有该用户的偏好
    - 接收提案并生成反馈
    - 支持偏好更新
    """

    def __init__(self, user_id: str, llm: Optional[ChatOpenAI] = None):
        self.user_id = user_id
        self.rules = get_rules()
        self.llm = llm or ChatOpenAI(
            model=self.rules.model.name,
            temperature=0.5,  # User Agent 用较低 temperature，决策更稳定
            max_tokens=500,
        )

    async def evaluate_proposal(
        self,
        context: NegotiationContext,
    ) -> NegotiationFeedback:
        """
        评估提案，生成反馈。

        流程：
        1. 构建 prompt（个人偏好 + 当前提案 + 协商历史）
        2. LLM 评估
        3. 解析反馈
        """
        pref = context.user_preference

        system_prompt = USER_AGENT_SYSTEM_PROMPT.format(
            user_id=self.user_id,
            destination_pref=pref.get("destination", "无特别偏好"),
            budget=pref.get("budget", "未设定"),
            duration=pref.get("duration", "未设定"),
            activity_pref=", ".join(pref.get("preferences", [])) or "无特别偏好",
            constraints=", ".join(pref.get("constraints", [])) or "无",
        )

        user_prompt = f"""请评估以下旅行提案，并给出你的反馈：

{context.to_prompt()}

请输出 JSON 格式的反馈。"""

        try:
            response = await self.llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])

            return self._parse_feedback(response.content)

        except Exception as e:
            logger.error(f"User Agent {self.user_id} 评估失败: {e}")
            # 降级：基于规则的简单评估
            return self._rule_based_evaluate(context)

    def _parse_feedback(self, llm_output: str) -> NegotiationFeedback:
        """解析 LLM 输出的反馈"""
        import json
        import re

        try:
            json_match = re.search(r'\{[\s\S]*\}', llm_output)
            if json_match:
                raw = json.loads(json_match.group())
                fb_type = raw.get("feedback_type", "abstain")
                # 映射到 FeedbackType
                type_map = {
                    "support": FeedbackType.SUPPORT,
                    "object": FeedbackType.OBJECT,
                    "modify": FeedbackType.MODIFY,
                }
                return NegotiationFeedback(
                    user_id=self.user_id,
                    feedback_type=type_map.get(fb_type, FeedbackType.ABSTAIN),
                    reason=raw.get("reason", ""),
                    suggested_changes=raw.get("suggested_changes", {}),
                )
        except Exception as e:
            logger.warning(f"User Agent {self.user_id} 反馈解析失败: {e}")

        return NegotiationFeedback(
            user_id=self.user_id,
            feedback_type=FeedbackType.ABSTAIN,
            reason="反馈解析失败",
        )

    def _rule_based_evaluate(self, context: NegotiationContext) -> NegotiationFeedback:
        """
        基于规则的降级评估（LLM 调用失败时使用）

        简单逻辑：
        - 目的地匹配 → support
        - 预算超 20% → object
        - 其他 → modify（尝试调整）
        """
        pref = context.user_preference
        proposal = context.current_proposal

        # 目的地检查
        prop_dest = proposal.get("destination", "")
        user_dest = pref.get("destination", "")
        if user_dest and prop_dest and user_dest != prop_dest:
            return NegotiationFeedback(
                user_id=self.user_id,
                feedback_type=FeedbackType.OBJECT,
                reason=f"目的地不匹配：我想去{user_dest}，但提案是{prop_dest}",
                suggested_changes={"destination": user_dest},
            )

        # 预算检查
        user_budget = pref.get("budget")
        prop_budget = proposal.get("total_budget", 0)
        if user_budget and prop_budget > user_budget * 1.2:
            return NegotiationFeedback(
                user_id=self.user_id,
                feedback_type=FeedbackType.OBJECT,
                reason=f"预算超支：我的预算是{user_budget}元，方案预估{prop_budget}元",
                suggested_changes={"budget": user_budget},
            )

        # 默认支持
        return NegotiationFeedback(
            user_id=self.user_id,
            feedback_type=FeedbackType.SUPPORT,
            reason="方案基本符合我的偏好",
        )

    def update_preference(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """更新偏好"""
        return updates
