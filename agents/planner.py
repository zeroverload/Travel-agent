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
1. 严格基于用户提供的偏好信息和工具查询结果，不臆测、不编造
2. 预算分配要合理，交通、住宿、餐饮、门票各项比例协调
3. 行程安排要符合时间逻辑，不走回头路
4. 如果信息不足，明确指出缺少什么信息，不要猜测
5. 方案必须是可执行的——包含具体时间、地点、预估费用
6. 必须充分利用工具查询结果中的数据（景点、天气、住宿），不可忽略
7. 每日行程中必须标注景点门票价格（来自工具数据），无门票则标注"免费"
8. 必须包含住宿推荐，从工具提供的住宿列表中选取匹配预算的选项

## 输出格式
请以 JSON 格式输出方案，包含以下字段：
{{
    "destination": "目的地",
    "duration": "行程时长",
    "weather_summary": "天气概况和出行建议（来自天气工具数据）",
    "budget_breakdown": {{
        "transport": 交通费用,
        "accommodation": 住宿费用,
        "food": 餐饮费用,
        "tickets": 门票费用,
        "other": 其他费用
    }},
    "accommodation_recommendation": {{
        "name": "酒店名称",
        "type": "类型",
        "price_per_night": 每晚价格,
        "location": "位置"
    }},
    "schedule": [
        {{"day": 1, "time": "上午", "activity": "...", "location": "...", "ticket": "门票价格或免费", "cost": 0}},
        ...
    ],
    "activities": ["活动1", "活动2", ...],
    "tips": ["注意事项1（含天气相关建议）", ...]
}}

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

    async def extract_preferences(self, state: TripState, user_message: str, user_id: str = "") -> TripState:
        """
        从用户消息中提取/更新偏好信息。
        使用 LLM 做意图解析，提取结构化字段。
        
        V2 增强：
        - 支持 user_id 参数，多人模式下更新 individual 偏好
        - async 方法，使用 ainvoke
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
            response = await self.llm.ainvoke([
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
                    
                    # V2: 如果有 user_id 且该用户在参与者列表中，更新该用户的独立偏好
                    if user_id and user_id in state.participants:
                        user_pref = state.participants[user_id]
                        for key, value in parsed.items():
                            if hasattr(user_pref, key) and value is not None:
                                setattr(user_pref, key, value)
                        logger.info(f"用户 {user_id} 偏好更新: destination={user_pref.destination}, budget={user_pref.budget}")
                    
                    # 同时更新共享偏好（单人模式使用，或作为发起人偏好）
                    if not user_id or user_id == state.initiator_id or user_id not in state.participants:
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
            plan_prompt = PLANNER_SYSTEM_PROMPT.format(
                preferences_summary=state.get_context_summary()
            )

            user_prompt = f"""请为以下出行需求生成详细方案：
目的地：{prefs.destination}
时长：{prefs.duration}
预算：{prefs.budget}元
人数：{prefs.num_people}
偏好：{', '.join(prefs.preferences) if prefs.preferences else '无特别偏好'}

以下是工具查询到的数据，请务必全部利用：

{self._format_tool_data(tool_data)}

请根据以上数据输出 JSON 格式的详细行程方案，要求：
1. weather_summary 必须填写天气工具返回的天气和建议
2. accommodation_recommendation 必须从住宿工具结果中选一个最匹配预算的
3. schedule 中每个景点活动必须标注门票价格（从景点工具数据中获取）
4. budget_breakdown 中 accommodation 和 tickets 必须根据工具数据合理估算，不能为 0"""

            response = await self.llm.ainvoke([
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
        """并行调用工具获取数据（景点 + 天气 + 住宿）"""
        data = {}

        if prefs.destination:
            # 并行查询三个工具
            import asyncio
            results = await asyncio.gather(
                self.tool_router.execute("query_attractions", city=prefs.destination),
                self.tool_router.execute("query_weather", city=prefs.destination),
                self.tool_router.execute("query_accommodation", city=prefs.destination, budget=prefs.budget),
                return_exceptions=True,
            )

            tool_names = ["attractions", "weather", "accommodation"]
            for name, result in zip(tool_names, results):
                if isinstance(result, Exception):
                    logger.warning(f"工具 {name} 调用异常: {result}")
                elif result.success:
                    data[name] = result.data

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
                    duration=str(raw.get("duration", prefs.duration or "")),
                    budget_breakdown=BudgetBreakdown(**budget_data),
                    schedule=raw.get("schedule", []),
                    activities=raw.get("activities", []),
                    tips=raw.get("tips", []),
                    weather_summary=raw.get("weather_summary", ""),
                    accommodation_recommendation=raw.get("accommodation_recommendation", {}),
                )
        except Exception as e:
            logger.warning(f"方案解析失败: {e}")

        # 解析失败时返回基础方案
        return Proposal(
            destination=prefs.destination or "",
            duration=prefs.duration or "",
            tips=["方案生成异常，请重试"],
        )
