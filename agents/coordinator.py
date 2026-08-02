"""
Coordinator Agent（V2）

核心协调者，负责：
1. 收集各 User Agent 的偏好
2. 生成初始提案（基于工具数据 + 规则引擎）
3. 管理协商轮次（提案 → 收集反馈 → 调整 → 再提案）
4. 检测共识（按维度追踪）
5. 处理超时和异常
6. 裁决冲突（规则引擎第一层 + LLM 第二层）

设计原则：
- 提案-反馈制（非投票制，非自由辩论制）
- 结构化通信（通过 NegotiationContext 传递信息）
- 乐观锁保护并发修改
- 超时机制（Redis TTL）
"""

import time
import logging
import asyncio
from typing import Optional, Dict, Any, List

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from .protocol import AgentMessage, NegotiationContext, MessageType
from .user_agent import UserAgent
from state.models import (
    TripState, TripStatus, Preferences, Proposal, BudgetBreakdown,
    UserPreference, NegotiationRound, NegotiationFeedback, FeedbackType,
    ConsensusTracker, ConflictInfo,
)
from tools.router import ToolRouter, create_default_router
from config.rules import get_rules

logger = logging.getLogger(__name__)


COORDINATOR_SYSTEM_PROMPT = """你是旅行协商的协调者（Coordinator）。你的职责是：

1. 根据所有参与者的偏好，生成一个平衡各方需求的旅行提案
2. 在协商过程中，根据反馈调整提案
3. 当出现冲突时，提出折中方案
4. 确保方案在预算范围内，且可执行

## 裁决规则（优先级从高到低）
1. 硬约束不可违反（如预算上限、时间约束）
2. 偏好冲突时，优先满足多数人
3. 预算分配应合理（交通≤40%、住宿≤35%、餐饮≤20%）
4. 当无法满足所有人时，提出折中方案并说明原因

## 输出格式
请以 JSON 格式输出提案：
{{
    "destination": "目的地",
    "duration": "行程时长",
    "total_budget": 总预算估算,
    "budget_breakdown": {{
        "transport": 交通费,
        "accommodation": 住宿费,
        "food": 餐饮费,
        "tickets": 门票费,
        "other": 其他
    }},
    "activities": ["活动1", "活动2"],
    "rationale": "方案制定理由（简述为何这样安排）"
}}

## 当前参与者偏好
{participants_summary}

## 工具数据
{tool_data}

## 历史协商记录
{history}
"""


class CoordinatorAgent:
    """
    协调者 Agent

    管理整个多人协商流程。
    """

    def __init__(
        self,
        llm: Optional[ChatOpenAI] = None,
        tool_router: Optional[ToolRouter] = None,
    ):
        self.rules = get_rules()
        self.llm = llm or ChatOpenAI(
            model=self.rules.model.name,
            temperature=self.rules.model.temperature,
            max_tokens=self.rules.model.max_tokens,
        )
        self.tool_router = tool_router or create_default_router()
        # User Agent 池
        self._user_agents: Dict[str, UserAgent] = {}

    def get_or_create_user_agent(self, user_id: str) -> UserAgent:
        """获取或创建 User Agent"""
        if user_id not in self._user_agents:
            self._user_agents[user_id] = UserAgent(user_id=user_id, llm=self.llm)
        return self._user_agents[user_id]

    # ============================================================
    # 协商主流程
    # ============================================================

    async def run_negotiation_round(self, state: TripState) -> TripState:
        """
        执行一轮协商。

        流程：
        1. 调用工具获取数据
        2. Coordinator 生成提案
        3. 广播提案给所有 User Agent
        4. 收集反馈
        5. 更新共识状态
        6. 返回更新后的 state
        """
        state.current_round += 1
        round_num = state.current_round
        logger.info(f"[{state.trace_id}] 开始第 {round_num} 轮协商")

        # Step 1: 获取工具数据
        tool_data = await self._gather_tool_data(state)

        # Step 2: Coordinator 生成提案
        proposal = await self._generate_proposal(state, tool_data)
        if not proposal:
            logger.error("提案生成失败")
            return state

        # Step 3: 创建协商轮次记录
        round_record = NegotiationRound(
            round_number=round_num,
            proposal=proposal,
        )

        # Step 4: 并行调用所有 User Agent 评估
        feedbacks = await self._collect_feedbacks(state, proposal, round_num)
        round_record.feedbacks = {f.user_id: f for f in feedbacks}
        round_record.completed_at = time.time()
        state.negotiation_rounds.append(round_record)

        # Step 5: 更新共识状态
        self._update_consensus(state, feedbacks, proposal)

        # Step 6: 检测冲突
        self._detect_conflicts(state, feedbacks, proposal)

        logger.info(
            f"[{state.trace_id}] 第 {round_num} 轮协商完成: "
            f"共识维度 {state.consensus.consensus_count}/4"
        )

        return state

    async def _gather_tool_data(self, state: TripState) -> Dict[str, Any]:
        """调用工具获取数据"""
        data = {}

        # 确定目标城市（取多数人偏好或发起人偏好）
        city = self._get_consensus_destination(state)
        if not city:
            return data

        # 并行查询
        results = await asyncio.gather(
            self.tool_router.execute("query_attractions", city=city),
            self.tool_router.execute("query_weather", city=city),
            self.tool_router.execute("query_accommodation", city=city),
            return_exceptions=True,
        )

        tool_names = ["attractions", "weather", "accommodation"]
        for name, result in zip(tool_names, results):
            if isinstance(result, Exception):
                logger.warning(f"工具 {name} 异常: {result}")
            elif result.success:
                data[name] = result.data

        return data

    async def _generate_proposal(
        self, state: TripState, tool_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Coordinator 生成提案"""
        participants_summary = []
        for uid, pref in state.participants.items():
            participants_summary.append({
                "user_id": uid,
                "destination": pref.destination,
                "budget": pref.budget,
                "duration": pref.duration,
                "preferences": pref.preferences,
                "constraints": pref.constraints,
            })

        # 历史摘要
        history_parts = []
        for r in state.negotiation_rounds[:-1]:  # 不包括当前轮
            supports = sum(1 for f in r.feedbacks.values() if f.feedback_type == FeedbackType.SUPPORT)
            objects = sum(1 for f in r.feedbacks.values() if f.feedback_type == FeedbackType.OBJECT)
            history_parts.append(f"第{r.round_number}轮: {supports}支持/{objects}反对")
        history = "\n".join(history_parts) if history_parts else "首轮协商"

        system_prompt = COORDINATOR_SYSTEM_PROMPT.format(
            participants_summary=str(participants_summary),
            tool_data=str(tool_data) if tool_data else "暂无工具数据",
            history=history,
        )

        # 如果已有上一轮反馈，加入 prompt
        feedback_summary = ""
        if state.negotiation_rounds:
            last_round = state.negotiation_rounds[-1]
            feedback_parts = []
            for uid, fb in last_round.feedbacks.items():
                feedback_parts.append(f"- {uid}: {fb.feedback_type.value} - {fb.reason}")
                if fb.suggested_changes:
                    feedback_parts.append(f"  建议修改: {fb.suggested_changes}")
            feedback_summary = "\n".join(feedback_parts)

        user_prompt = f"请根据所有参与者的偏好生成旅行提案。"
        if feedback_summary:
            user_prompt += f"\n\n上一轮反馈：\n{feedback_summary}\n请根据反馈调整提案。"

        try:
            response = await self.llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ])
            return self._parse_proposal(response.content)
        except Exception as e:
            logger.error(f"Coordinator 提案生成失败: {e}")
            return self._build_fallback_proposal(state)

    async def _collect_feedbacks(
        self, state: TripState, proposal: Dict, round_num: int
    ) -> List[NegotiationFeedback]:
        """并行收集所有 User Agent 的反馈"""
        tasks = []
        for uid, pref in state.participants.items():
            if not pref.is_active:
                continue
            agent = self.get_or_create_user_agent(uid)
            context = NegotiationContext(
                session_id=state.session_id,
                round_number=round_num,
                current_proposal=proposal,
                user_preference=pref.model_dump(),
                other_users_summary=[
                    {"user_id": p.user_id, "destination": p.destination, "budget": p.budget}
                    for p in state.participants.values()
                    if p.user_id != uid and p.is_active
                ],
                consensus_status={
                    "destination": state.consensus.destination,
                    "budget": state.consensus.budget,
                    "duration": state.consensus.duration,
                    "activities": state.consensus.activities,
                },
            )
            tasks.append(agent.evaluate_proposal(context))

        results = await asyncio.gather(*tasks, return_exceptions=True)
        feedbacks = []
        for r in results:
            if isinstance(r, Exception):
                logger.error(f"User Agent 反馈异常: {r}")
            else:
                feedbacks.append(r)
        return feedbacks

    def _update_consensus(
        self, state: TripState, feedbacks: List[NegotiationFeedback], proposal: Dict
    ):
        """根据反馈更新共识状态"""
        active_count = len([f for f in feedbacks if f.user_id in state.participants])
        if active_count == 0:
            return

        threshold = self.rules.negotiation.consensus_threshold

        # 目的地共识
        support_dest = sum(
            1 for f in feedbacks
            if f.feedback_type == FeedbackType.SUPPORT
            or (f.feedback_type == FeedbackType.MODIFY and "destination" not in f.suggested_changes)
        )
        state.consensus.destination = (support_dest / active_count) >= threshold

        # 预算共识
        support_budget = sum(
            1 for f in feedbacks
            if f.feedback_type == FeedbackType.SUPPORT
            or (f.feedback_type == FeedbackType.MODIFY and "budget" not in f.suggested_changes)
        )
        state.consensus.budget = (support_budget / active_count) >= threshold

        # 时长共识
        support_duration = sum(
            1 for f in feedbacks
            if f.feedback_type == FeedbackType.SUPPORT
            or (f.feedback_type == FeedbackType.MODIFY and "duration" not in f.suggested_changes)
        )
        state.consensus.duration = (support_duration / active_count) >= threshold

        # 活动共识
        support_activities = sum(
            1 for f in feedbacks
            if f.feedback_type == FeedbackType.SUPPORT
        )
        state.consensus.activities = (support_activities / active_count) >= threshold

    def _detect_conflicts(
        self, state: TripState, feedbacks: List[NegotiationFeedback], proposal: Dict
    ):
        """检测硬约束冲突"""
        state.conflicts = []  # 重置

        for fb in feedbacks:
            if fb.feedback_type == FeedbackType.OBJECT:
                # 检查是否是预算冲突
                if "budget" in fb.suggested_changes or "预算" in fb.reason:
                    state.conflicts.append(ConflictInfo(
                        type="budget",
                        description=fb.reason,
                        options=["调整预算", "改期到淡季", "更换目的地"],
                        affected_users=[fb.user_id],
                    ))
                # 目的地冲突
                elif "destination" in fb.suggested_changes or "目的地" in fb.reason:
                    dest_suggestion = fb.suggested_changes.get("destination") or "讨论其他目的地"
                    state.conflicts.append(ConflictInfo(
                        type="destination",
                        description=fb.reason,
                        options=[dest_suggestion],
                        affected_users=[fb.user_id],
                    ))

    # ============================================================
    # 辅助方法
    # ============================================================

    def _get_consensus_destination(self, state: TripState) -> str:
        """获取共识目的地（多数投票或发起人偏好）"""
        dest_votes: Dict[str, int] = {}
        for pref in state.participants.values():
            if pref.is_active and pref.destination:
                dest_votes[pref.destination] = dest_votes.get(pref.destination, 0) + 1

        if dest_votes:
            return max(dest_votes, key=dest_votes.get)

        # 降级到发起人的偏好
        if state.initiator_id and state.initiator_id in state.participants:
            return state.participants[state.initiator_id].destination

        return state.preferences.destination

    def _parse_proposal(self, llm_output: str) -> Dict[str, Any]:
        """解析 LLM 输出的提案"""
        import json
        import re

        try:
            json_match = re.search(r'\{[\s\S]*\}', llm_output)
            if json_match:
                return json.loads(json_match.group())
        except Exception as e:
            logger.warning(f"提案解析失败: {e}")

        return {}

    def _build_fallback_proposal(self, state: TripState) -> Dict[str, Any]:
        """降级提案"""
        city = self._get_consensus_destination(state) or "未定"
        budgets = [p.budget for p in state.participants.values() if p.budget]
        avg_budget = sum(budgets) / len(budgets) if budgets else 500

        return {
            "destination": city,
            "duration": "2天",
            "total_budget": avg_budget,
            "budget_breakdown": {
                "transport": avg_budget * 0.3,
                "accommodation": avg_budget * 0.3,
                "food": avg_budget * 0.2,
                "tickets": avg_budget * 0.1,
                "other": avg_budget * 0.1,
            },
            "activities": ["当地热门景点", "特色美食体验"],
            "rationale": "基于参与者偏好的折中方案",
        }

    # ============================================================
    # 最终方案生成
    # ============================================================

    async def generate_final_plan(self, state: TripState) -> TripState:
        """协商完成后，生成最终详细行程方案"""
        # 获取工具数据
        tool_data = await self._gather_tool_data(state)

        city = self._get_consensus_destination(state) or ""
        budgets = [p.budget for p in state.participants.values() if p.budget]
        total_budget = sum(budgets) if budgets else (state.preferences.budget or 500)
        durations = [p.duration for p in state.participants.values() if p.duration]
        duration = durations[0] if durations else (state.preferences.duration or "2天")

        # 构建 prompt
        all_prefs = []
        for uid, pref in state.participants.items():
            all_prefs.append(f"- {uid}: 预算{pref.budget}元, 偏好{pref.preferences}")

        prompt = f"""根据协商结果生成详细行程方案。

目的地：{city}
时长：{duration}
总预算：{total_budget}元
参与者偏好：
{chr(10).join(all_prefs)}

工具数据：
{self._format_tool_data(tool_data)}

请输出 JSON 格式的详细方案，包含：
- destination, duration
- weather_summary（从天气工具数据获取）
- budget_breakdown（transport/accommodation/food/tickets/other）
- accommodation_recommendation（从住宿工具数据选取）
- schedule（每日行程，含时间/活动/地点/门票/费用）
- activities
- tips（含天气建议）
"""

        try:
            response = await self.llm.ainvoke([
                SystemMessage(content="你是行程规划专家，请基于工具数据生成详细方案。只输出JSON。"),
                HumanMessage(content=prompt),
            ])
            proposal = self._parse_final_proposal(response.content, city, duration, total_budget)
            state.current_proposal = proposal
        except Exception as e:
            logger.error(f"最终方案生成失败: {e}")
            state.current_proposal = Proposal(
                destination=city,
                duration=duration,
                tips=["方案生成异常，请重试"],
            )

        return state

    def _parse_final_proposal(self, llm_output: str, city: str, duration: str, budget: float) -> Proposal:
        """解析最终方案"""
        import json
        import re

        try:
            json_match = re.search(r'\{[\s\S]*\}', llm_output)
            if json_match:
                raw = json.loads(json_match.group())
                bb = raw.get("budget_breakdown", {})
                return Proposal(
                    destination=raw.get("destination", city),
                    duration=str(raw.get("duration", duration)),
                    budget_breakdown=BudgetBreakdown(
                        transport=bb.get("transport", 0),
                        accommodation=bb.get("accommodation", 0),
                        food=bb.get("food", 0),
                        tickets=bb.get("tickets", 0),
                        other=bb.get("other", 0),
                    ),
                    schedule=raw.get("schedule", []),
                    activities=raw.get("activities", []),
                    tips=raw.get("tips", []),
                    weather_summary=raw.get("weather_summary", ""),
                    accommodation_recommendation=raw.get("accommodation_recommendation", {}),
                )
        except Exception as e:
            logger.warning(f"最终方案解析失败: {e}")

        return Proposal(destination=city, duration=duration, tips=["方案解析异常"])

    def _format_tool_data(self, tool_data: Dict) -> str:
        parts = []
        for name, data in tool_data.items():
            parts.append(f"【{name}】\n{data}")
        return "\n\n".join(parts) if parts else "暂无工具数据"
