"""
Coordinator Agent（V3）

V3 增强：
1. 协商完成后调用 Reviewer Agent 审查方案
2. 审查不通过则带反馈重新协商
3. 集成 Prompt Versioning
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
    ConsensusTracker, ConflictInfo, ReviewRecord, EvaluationRecord,
)
from tools.router import ToolRouter, create_default_router
from config.rules import get_rules
from config.prompt_versions import get_prompt_manager
from evaluation.evaluator import ReviewerAgent, PlanEvaluator

logger = logging.getLogger(__name__)


class CoordinatorAgent:
    """协调者 Agent（V3）"""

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
        self._user_agents: Dict[str, UserAgent] = {}
        self.prompt_manager = get_prompt_manager()
        # V3: Reviewer Agent
        self.reviewer = ReviewerAgent(
            llm=ChatOpenAI(
                model=self.rules.model.name,
                temperature=self.rules.reviewer.low_temperature,
                max_tokens=2000,
            ),
            evaluator=PlanEvaluator(llm=self.llm),
        )

    def get_or_create_user_agent(self, user_id: str) -> UserAgent:
        if user_id not in self._user_agents:
            self._user_agents[user_id] = UserAgent(user_id=user_id, llm=self.llm)
        return self._user_agents[user_id]

    # ============================================================
    # 协商主流程
    # ============================================================

    async def run_negotiation_round(self, state: TripState) -> TripState:
        state.current_round += 1
        round_num = state.current_round
        logger.info(f"[{state.trace_id}] 开始第 {round_num} 轮协商")

        tool_data = await self._gather_tool_data(state)
        proposal = await self._generate_proposal(state, tool_data)
        if not proposal:
            logger.error("提案生成失败")
            return state

        round_record = NegotiationRound(round_number=round_num, proposal=proposal)
        feedbacks = await self._collect_feedbacks(state, proposal, round_num)
        round_record.feedbacks = {f.user_id: f for f in feedbacks}
        round_record.completed_at = time.time()
        state.negotiation_rounds.append(round_record)

        self._update_consensus(state, feedbacks, proposal)
        self._detect_conflicts(state, feedbacks, proposal)

        logger.info(f"[{state.trace_id}] 第 {round_num} 轮协商完成: 共识 {state.consensus.consensus_count}/4")
        return state

    async def _gather_tool_data(self, state: TripState) -> Dict[str, Any]:
        data = {}
        city = self._get_consensus_destination(state)
        if not city:
            return data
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

    async def _generate_proposal(self, state: TripState, tool_data: Dict) -> Dict:
        participants_summary = []
        for uid, pref in state.participants.items():
            participants_summary.append({
                "user_id": uid, "destination": pref.destination,
                "budget": pref.budget, "duration": pref.duration,
                "preferences": pref.preferences, "constraints": pref.constraints,
            })

        history_parts = []
        for r in state.negotiation_rounds[:-1]:
            supports = sum(1 for f in r.feedbacks.values() if f.feedback_type == FeedbackType.SUPPORT)
            objects = sum(1 for f in r.feedbacks.values() if f.feedback_type == FeedbackType.OBJECT)
            history_parts.append(f"第{r.round_number}轮: {supports}支持/{objects}反对")
        history = "\n".join(history_parts) if history_parts else "首轮协商"

        system_prompt = self.prompt_manager.get_prompt(
            "coordinator_system", session_id=state.session_id
        ).format(
            participants_summary=str(participants_summary),
            tool_data=str(tool_data) if tool_data else "暂无工具数据",
            history=history,
        )

        feedback_summary = ""
        if state.negotiation_rounds:
            last_round = state.negotiation_rounds[-1]
            feedback_parts = []
            for uid, fb in last_round.feedbacks.items():
                feedback_parts.append(f"- {uid}: {fb.feedback_type.value} - {fb.reason}")
                if fb.suggested_changes:
                    feedback_parts.append(f"  建议修改: {fb.suggested_changes}")
            feedback_summary = "\n".join(feedback_parts)

        user_prompt = "请根据所有参与者的偏好生成旅行提案。"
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

    async def _collect_feedbacks(self, state: TripState, proposal: Dict, round_num: int) -> List[NegotiationFeedback]:
        tasks = []
        for uid, pref in state.participants.items():
            if not pref.is_active:
                continue
            agent = self.get_or_create_user_agent(uid)
            context = NegotiationContext(
                session_id=state.session_id, round_number=round_num,
                current_proposal=proposal, user_preference=pref.model_dump(),
                other_users_summary=[
                    {"user_id": p.user_id, "destination": p.destination, "budget": p.budget}
                    for p in state.participants.values() if p.user_id != uid and p.is_active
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

    def _update_consensus(self, state: TripState, feedbacks: List, proposal: Dict):
        active_count = len([f for f in feedbacks if f.user_id in state.participants])
        if active_count == 0:
            return
        threshold = self.rules.negotiation.consensus_threshold

        support_dest = sum(1 for f in feedbacks if f.feedback_type == FeedbackType.SUPPORT or (f.feedback_type == FeedbackType.MODIFY and "destination" not in f.suggested_changes))
        state.consensus.destination = (support_dest / active_count) >= threshold

        support_budget = sum(1 for f in feedbacks if f.feedback_type == FeedbackType.SUPPORT or (f.feedback_type == FeedbackType.MODIFY and "budget" not in f.suggested_changes))
        state.consensus.budget = (support_budget / active_count) >= threshold

        support_duration = sum(1 for f in feedbacks if f.feedback_type == FeedbackType.SUPPORT or (f.feedback_type == FeedbackType.MODIFY and "duration" not in f.suggested_changes))
        state.consensus.duration = (support_duration / active_count) >= threshold

        support_activities = sum(1 for f in feedbacks if f.feedback_type == FeedbackType.SUPPORT)
        state.consensus.activities = (support_activities / active_count) >= threshold

    def _detect_conflicts(self, state: TripState, feedbacks: List, proposal: Dict):
        state.conflicts = []
        for fb in feedbacks:
            if fb.feedback_type == FeedbackType.OBJECT:
                if "budget" in fb.suggested_changes or "预算" in fb.reason:
                    state.conflicts.append(ConflictInfo(type="budget", description=fb.reason, options=["调整预算", "改期到淡季", "更换目的地"], affected_users=[fb.user_id]))
                elif "destination" in fb.suggested_changes or "目的地" in fb.reason:
                    dest_suggestion = fb.suggested_changes.get("destination") or "讨论其他目的地"
                    state.conflicts.append(ConflictInfo(type="destination", description=fb.reason, options=[dest_suggestion], affected_users=[fb.user_id]))

    def _get_consensus_destination(self, state: TripState) -> str:
        dest_votes: Dict[str, int] = {}
        for pref in state.participants.values():
            if pref.is_active and pref.destination:
                dest_votes[pref.destination] = dest_votes.get(pref.destination, 0) + 1
        if dest_votes:
            return max(dest_votes, key=dest_votes.get)
        if state.initiator_id and state.initiator_id in state.participants:
            return state.participants[state.initiator_id].destination
        return state.preferences.destination

    def _parse_proposal(self, llm_output: str) -> Dict:
        import json
        import re
        try:
            json_match = re.search(r'\{[\s\S]*\}', llm_output)
            if json_match:
                return json.loads(json_match.group())
        except Exception:
            pass
        return {}

    def _build_fallback_proposal(self, state: TripState) -> Dict:
        city = self._get_consensus_destination(state) or "未定"
        budgets = [p.budget for p in state.participants.values() if p.budget]
        avg_budget = sum(budgets) / len(budgets) if budgets else 500
        return {
            "destination": city, "duration": "2天", "total_budget": avg_budget,
            "budget_breakdown": {"transport": avg_budget * 0.3, "accommodation": avg_budget * 0.3, "food": avg_budget * 0.2, "tickets": avg_budget * 0.1, "other": avg_budget * 0.1},
            "activities": ["当地热门景点", "特色美食体验"], "rationale": "基于参与者偏好的折中方案",
        }

    # ============================================================
    # 最终方案生成 + V3 Reviewer 审查
    # ============================================================

    async def generate_final_plan(self, state: TripState) -> TripState:
        """协商完成后生成最终方案（含 Reviewer 审查循环）"""
        tool_data = await self._gather_tool_data(state)
        city = self._get_consensus_destination(state) or ""
        budgets = [p.budget for p in state.participants.values() if p.budget]
        total_budget = sum(budgets) if budgets else (state.preferences.budget or 500)
        durations = [p.duration for p in state.participants.values() if p.duration]
        duration = durations[0] if durations else (state.preferences.duration or "2天")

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
            state.current_proposal = Proposal(destination=city, duration=duration, tips=["方案生成异常，请重试"])

        # V3: Reviewer Agent 审查循环
        if self.rules.reviewer.enabled and state.current_proposal:
            state = await self._review_loop(state)

        return state

    async def _review_loop(self, state: TripState) -> TripState:
        """
        V3 Reviewer 审查循环

        流程：
        1. Reviewer 审查方案
        2. 通过 → 完成
        3. 不通过 → 根据反馈修正 → 再次审查
        4. 最多 max_review_rounds 轮
        """
        max_rounds = self.rules.reviewer.max_review_rounds

        for review_round in range(1, max_rounds + 1):
            if not state.current_proposal:
                break

            review_result = await self.reviewer.review(state.current_proposal, state)

            # 记录审查结果
            record = ReviewRecord(
                approved=review_result.approved,
                overall_score=review_result.overall_score,
                strengths=review_result.strengths,
                weaknesses=review_result.weaknesses,
                suggestions=review_result.suggestions,
                critical_issues=review_result.critical_issues,
            )
            state.add_review_record(record)

            logger.info(f"📋 Review #{review_round}: approved={review_result.approved}, score={review_result.overall_score:.1f}")

            if review_result.approved:
                logger.info(f"✅ 方案通过审查 (第 {review_round} 轮)")
                break

            if review_round < max_rounds:
                # 根据审查反馈修正方案
                if review_result.revised_proposal:
                    # Reviewer 提供了修订方案
                    try:
                        bb = review_result.revised_proposal.get("budget_breakdown", {})
                        state.current_proposal = Proposal(
                            destination=review_result.revised_proposal.get("destination", state.current_proposal.destination),
                            duration=str(review_result.revised_proposal.get("duration", state.current_proposal.duration)),
                            budget_breakdown=BudgetBreakdown(**bb),
                            schedule=review_result.revised_proposal.get("schedule", state.current_proposal.schedule),
                            activities=review_result.revised_proposal.get("activities", state.current_proposal.activities),
                            tips=review_result.revised_proposal.get("tips", state.current_proposal.tips),
                            weather_summary=review_result.revised_proposal.get("weather_summary", state.current_proposal.weather_summary),
                            accommodation_recommendation=review_result.revised_proposal.get("accommodation_recommendation", state.current_proposal.accommodation_recommendation),
                        )
                        logger.info(f"🔧 采用 Reviewer 修订方案")
                    except Exception as e:
                        logger.warning(f"修订方案解析失败: {e}")
                else:
                    # 让 LLM 根据审查反馈修正
                    state.current_proposal = await self._revise_proposal(state, review_result)

        # V3: 评估方案质量
        if self.rules.evaluation.enabled and state.current_proposal:
            evaluator = PlanEvaluator(llm=self.llm)
            score = await evaluator.full_evaluate(state.current_proposal, state)
            state.evaluation_record = EvaluationRecord(
                total_score=score.total_score,
                grade=score.grade,
                dimensions=score.to_dict()["dimensions"],
            )
            logger.info(f"📊 方案评估: {score.total_score:.1f}/10 ({score.grade})")

        return state

    async def _revise_proposal(self, state: TripState, review_result) -> Proposal:
        """根据审查反馈修正方案"""
        suggestions = review_result.suggestions + review_result.weaknesses
        feedback_text = "\n".join(f"- {s}" for s in suggestions)

        prompt = f"""请根据以下审查反馈修正旅行方案：

原方案：
目的地：{state.current_proposal.destination}
预算：¥{state.current_proposal.budget_breakdown.total:.0f}
行程：{state.current_proposal.schedule[:3]}

审查反馈：
{feedback_text}

请输出修正后的 JSON 方案。"""

        try:
            response = await self.llm.ainvoke([
                SystemMessage(content="你是方案修正专家。只输出JSON。"),
                HumanMessage(content=prompt),
            ])
            return self._parse_final_proposal(
                response.content,
                state.current_proposal.destination,
                state.current_proposal.duration,
                state.preferences.budget or 500,
            )
        except Exception:
            return state.current_proposal

    def _parse_final_proposal(self, llm_output: str, city: str, duration: str, budget: float) -> Proposal:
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
                        transport=bb.get("transport", 0), accommodation=bb.get("accommodation", 0),
                        food=bb.get("food", 0), tickets=bb.get("tickets", 0), other=bb.get("other", 0),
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
        parts = [f"【{name}】\n{data}" for name, data in tool_data.items()]
        return "\n\n".join(parts) if parts else "暂无工具数据"
