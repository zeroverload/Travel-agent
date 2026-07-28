"""
Planner Agent - 出行规划 Agent
负责意图解析、偏好提取、方案生成和方案优化。

设计原则：
1. 接收结构化的 TripState，不依赖对话历史
2. 通过 ToolRouter 调用外部工具
3. 输出结构化方案（Proposal），不输出自然语言
4. 预算校验通过规则引擎（第一层）+ LLM 优化（第二层）
"""

import logging
from typing import Optional, Dict, Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from state.models import TripState, TripStatus, Preferences, Proposal, BudgetBreakdown
from tools.router import ToolRouter, create_default_router
from config.rules import get_rules
from observability import get_tracer

logger = logging.getLogger(__name__)

# ============================================================
# System Prompt
# ============================================================

PLANNER_SYSTEM_PROMPT = """你是一个专业的出行规划助手。你的任务是根据用户的出行偏好，生成详细、可执行的行程方案。

## 工作原则
1. 严格基于用户提供的偏好信息，不臆测、不编造
2. 预算分配要合理，交通、住宿、餐饮、门票各项比例协调
3. 行程安排要符合时间逻辑，不走回头路
4. 如果信息不足，明确指出缺少什么信息，不要猜测
5. 方案必须是可执行的——包含具体时间、地点、预估费用

## 输出格式
请以 JSON 格式输出方案，包含以下字段：
{
    "destination": "目的地",
    "duration": "行程时长",
    "budget_breakdown": {
        "transport": 交通费用,
        "accommodation": 住宿费用,
        "food": 餐饮费用,
        "tickets": 门票费用,
        "other": 其他费用
    },
    "schedule": [
        {"day": 1, "time": "上午", "activity": "...", "location": "...", "cost": 0},
        ...
    ],
    "activities": ["活动1", "活动2", ...],
    "tips": ["注意事项1", ...]
}

## 当前收集到的偏好
{preferences_summary}
"""


class PlannerAgent:
    """
    出行规划 Agent

    职责：
    1. 从用户消息中提取偏好到 Preferences 结构
    2. 调用工具获取外部数据（天气、景点等）
    3. 生成行程方案 Proposal
    4. 预算校验（规则引擎 + LLM）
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
        self.tracer = get_tracer()

    # ============================================================
    # 偏好提取
    # ============================================================

    def extract_preferences(self, state: TripState, user_message: str) -> TripState:
        """
        从用户消息中提取/更新偏好信息。
        使用 LLM 做意图解析，提取结构化字段。
        """
        prompt = f"""从以下用户消息中提取出行偏好信息。
已有的偏好：{state.preferences.model_dump_json(ensure_ascii=False)}
用户消息："{user_message}"

请提取并更新以下字段（JSON 格式）：
- destination: 目的地（城市名）
- budget: 预算金额（数字，单位元）
- duration: 出行时长
- num_people: 人数
- preferences: 偏好标签列表
- constraints: 约束条件列表

如果某个字段没有新信息，保持原值。只返回 JSON，不要其他内容。"""

        with self.tracer.span("extract_preferences") as span:
            response = self.llm.invoke([
                SystemMessage(content="你是信息提取助手，只返回 JSON。"),
                HumanMessage(content=prompt),
            ])

            span.set_attr("user_message", user_message[:200])

            # 解析 LLM 返回的 JSON
            try:
                import json
                import re
                text = response.content.strip()
                # 尝试提取 JSON 块
                json_match = re.search(r'\{[\s\S]*\}', text)
                if json_match:
                    parsed = json.loads(json_match.group())
                    # 更新 state.preferences
                    for key, value in parsed.items():
                        if hasattr(state.preferences, key) and value is not None:
                            setattr(state.preferences, key, value)
                    logger.info(f"偏好更新: {state.preferences.model_dump()}")
            except Exception as e:
                logger.warning(f"偏好解析失败: {e}，原始回复: {text[:200]}")

        return state

    # ============================================================
    # 方案生成
    # ============================================================

    async def generate_plan(self, state: TripState) -> TripState:
        """
        生成行程方案。
        流程：
        1. 调用工具获取景点、天气等数据
        2. 用 LLM 生成方案
        3. 规则引擎校验预算
        """
        with self.tracer.span("generate_plan") as span:
            prefs = state.preferences

            # Step 1: 并行调用工具
            tool_data = await self._gather_tool_data(prefs)
            state.tool_results.update(tool_data)
            span.set_attr("tools_called", list(tool_data.keys()))

            # Step 2: LLM 生成方案
            pref_summary = state.get_context_summary()
            plan_prompt = PLANNER_SYSTEM_PROMPT.replace(
                "{preferences_summary}", pref_summary
            )

            user_prompt = f"""请为以下出行需求生成详细方案：
目的地：{prefs.destination or '未指定'}
时长：{prefs.duration or '未指定'}
预算：{prefs.budget or '未指定'}元
人数：{prefs.num_people or '未指定'}
偏好：{', '.join(prefs.preferences) if prefs.preferences else '无特别偏好'}

工具查询结果：
{self._format_tool_data(tool_data)}

请输出 JSON 格式的详细行程方案。"""

            response = self.llm.invoke([
                SystemMessage(content=plan_prompt),
                HumanMessage(content=user_prompt),
            ])

            # Step 3: 解析方案
            proposal = self._parse_proposal(response.content, prefs)

            # Step 4: 规则引擎校验预算
            if prefs.budget and proposal.budget_breakdown.total > 0:
                budget_check = self.tool_router._tools.get("check_budget")
                if budget_check:
                    check_result = budget_check.handler(
                        proposal={"costs": {
                            "transport": proposal.budget_breakdown.transport,
                            "accommodation": proposal.budget_breakdown.accommodation,
                            "food": proposal.budget_breakdown.food,
                            "tickets": proposal.budget_breakdown.tickets,
                            "other": proposal.budget_breakdown.other,
                        }},
                        budget=prefs.budget,
                    )
                    if not check_result["valid"]:
                        proposal.tips.insert(0, f"⚠️ 预算提示：{check_result['reason']}")

            state.current_proposal = proposal
            span.set_attr("proposal_generated", True)

        return state

    # ============================================================
    # 辅助方法
    # ============================================================

    async def _gather_tool_data(self, prefs: Preferences) -> Dict[str, Any]:
        """并行调用工具获取数据"""
        data = {}

        if prefs.destination:
            # 查询景点
            result = await self.tool_router.execute(
                "query_attractions", city=prefs.destination
            )
            if result.success:
                data["attractions"] = result.data

        return data

    def _format_tool_data(self, tool_data: Dict) -> str:
        """格式化工具数据为文本"""
        parts = []
        for name, data in tool_data.items():
            parts.append(f"【{name}】\n{data}")
        return "\n\n".join(parts) if parts else "暂无工具数据"

    def _parse_proposal(self, llm_output: str, prefs: Preferences) -> Proposal:
        """解析 LLM 输出的方案为 Proposal 对象"""
        import json
        import re

        try:
            json_match = re.search(r'\{[\s\S]*\}', llm_output)
            if json_match:
                raw = json.loads(json_match.group())
                budget_data = raw.get("budget_breakdown", {})
                return Proposal(
                    destination=raw.get("destination", prefs.destination or ""),
                    duration=raw.get("duration", prefs.duration or ""),
                    budget_breakdown=BudgetBreakdown(**budget_data),
                    schedule=raw.get("schedule", []),
                    activities=raw.get("activities", []),
                    tips=raw.get("tips", []),
                )
        except Exception as e:
            logger.warning(f"方案解析失败: {e}")

        # 解析失败时返回基础方案
        return Proposal(
            destination=prefs.destination or "",
            duration=prefs.duration or "",
            tips=["方案生成异常，请重试"],
        )
