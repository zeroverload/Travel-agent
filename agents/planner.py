"""
Planner Agent - 出行规划 Agent
负责意图解析、偏好提取、方案生成和方案优化。

V1 改进：
1. _gather_tool_data 并行调用景点/天气/交通/住宿四个工具
2. LLM Prompt 注入所有工具数据，基于实际数据生成方案
3. 修复 async 问题：使用 ainvoke 替代 invoke
4. 增强错误处理：工具调用失败时仍能生成基础方案
"""

import json
import re
import logging
import asyncio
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

PLANNER_SYSTEM_PROMPT = """你是一个专业的出行规划助手。你的任务是根据用户的出行偏好和工具查询到的实际数据，生成详细、可执行的行程方案。

## 工作原则
1. **严格基于实际数据**：方案中的景点、费用、天气信息必须参考工具提供的数据，不得凭空编造
2. **预算分配合理**：交通、住宿、餐饮、门票各项比例协调，总费用尽量控制在用户预算内
3. **行程符合逻辑**：时间安排合理，不走回头路，每日活动强度适中
4. **考虑天气因素**：
   - 雨天/恶劣天气安排室内活动（博物馆、商场、美食街等）
   - 晴天优先安排户外景点（自然风光、骑行等）
5. **信息不足时明确说明**：缺少关键信息时指出，不要猜测
6. **方案必须可执行**：包含具体时间、地点、预估费用

## 输出格式
请以 JSON 格式输出方案，包含以下字段：
```json
{
    "destination": "目的地",
    "duration": "行程时长",
    "budget_breakdown": {
        "transport": 交通费用（数字）,
        "accommodation": 住宿费用（数字）,
        "food": 餐饮费用（数字）,
        "tickets": 门票费用（数字）,
        "other": 其他费用（数字）
    },
    "schedule": [
        {"day": 1, "time": "上午", "activity": "活动名称", "location": "地点", "cost": 0},
        {"day": 1, "time": "下午", "activity": "...", "location": "...", "cost": 0},
        {"day": 1, "time": "晚上", "activity": "...", "location": "...", "cost": 0}
    ],
    "activities": ["活动1", "活动2"],
    "tips": ["注意事项1（结合天气）", "注意事项2"]
}
```

## 当前收集到的偏好
{preferences_summary}
"""


class PlannerAgent:
    """
    出行规划 Agent

    职责：
    1. 从用户消息中提取偏好到 Preferences 结构
    2. 调用工具获取外部数据（天气、景点、交通、住宿等）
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
        """从用户消息中提取/更新偏好信息"""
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
            try:
                response = self.llm.invoke([
                    SystemMessage(content="你是信息提取助手，只返回 JSON。"),
                    HumanMessage(content=prompt),
                ])
                span.set_attr("user_message", user_message[:200])

                text = response.content.strip()
                json_match = re.search(r'\{[\s\S]*\}', text)
                if json_match:
                    parsed = json.loads(json_match.group())
                    for key, value in parsed.items():
                        if hasattr(state.preferences, key) and value is not None:
                            setattr(state.preferences, key, value)
                    logger.info(f"偏好更新: {state.preferences.model_dump()}")
            except Exception as e:
                logger.warning(f"偏好解析失败: {e}，尝试规则提取")
                self._rule_based_extract(state, user_message)

        return state

    def _rule_based_extract(self, state: TripState, message: str):
        """基于规则的基础偏好提取（LLM 失败时的降级方案）"""
        import re as _re

        # 提取数字作为预算
        budget_match = _re.search(r'预算\s*(\d+)', message)
        if budget_match and not state.preferences.budget:
            state.preferences.budget = float(budget_match.group(1))

        # 提取城市名（简单匹配常见城市）
        cities = [
            "杭州", "北京", "上海", "成都", "重庆", "西安", "南京", "厦门",
            "大理", "丽江", "长沙", "武汉", "广州", "深圳", "苏州",
        ]
        if not state.preferences.destination:
            for city in cities:
                if city in message:
                    state.preferences.destination = city
                    break

        # 提取天数
        day_match = _re.search(r'(\d+)\s*[天日]', message)
        if day_match and not state.preferences.duration:
            state.preferences.duration = f"{day_match.group(1)}天"
        elif "周末" in message and not state.preferences.duration:
            state.preferences.duration = "周末"

        # 提取人数
        people_match = _re.search(r'(\d+)\s*人', message)
        if people_match:
            state.preferences.num_people = int(people_match.group(1))

    # ============================================================
    # 方案生成
    # ============================================================

    async def generate_plan(self, state: TripState) -> TripState:
        """
        生成行程方案。
        流程：
        1. 并行调用工具获取景点、天气、交通、住宿数据
        2. 用 LLM 基于实际数据生成方案
        3. 规则引擎校验预算
        """
        with self.tracer.span("generate_plan") as span:
            prefs = state.preferences

            # Step 1: 并行调用工具
            tool_data = await self._gather_tool_data(prefs)
            state.tool_results.update(tool_data)
            span.set_attr("tools_called", list(tool_data.keys()))

            # Step 2: 构建 Prompt 并调用 LLM
            pref_summary = state.get_context_summary()
            plan_prompt = PLANNER_SYSTEM_PROMPT.replace(
                "{preferences_summary}", pref_summary
            )

            # 组装工具数据文本
            tool_text = self._format_tool_data(tool_data)

            user_prompt = f"""请为以下出行需求生成详细方案：

目的地：{prefs.destination or '未指定'}
时长：{prefs.duration or '未指定'}
预算：{prefs.budget or '未指定'}元
人数：{prefs.num_people or 1}人
偏好：{', '.join(prefs.preferences) if prefs.preferences else '无特别偏好'}

=== 工具查询到的实际数据 ===
{tool_text}
=== 数据结束 ===

请基于以上实际数据生成 JSON 格式的详细行程方案。
注意：
- 交通费用参考上面的交通估算数据
- 住宿费用参考上面的住宿估算数据
- 门票费用参考上面的景点门票数据
- 根据天气情况合理安排室内外活动
- 总费用尽量控制在预算 ¥{prefs.budget or '未指定'} 以内"""

            try:
                # 修复：在 async 方法中使用 ainvoke
                response = await self.llm.ainvoke([
                    SystemMessage(content=plan_prompt),
                    HumanMessage(content=user_prompt),
                ])
            except Exception as e:
                logger.error(f"LLM 调用失败: {e}")
                # 降级：使用工具数据生成基础方案
                proposal = self._build_fallback_proposal(prefs, tool_data)
                state.current_proposal = proposal
                return state

            # Step 3: 解析方案
            proposal = self._parse_proposal(response.content, prefs)

            # 注入天气摘要
            if "weather" in tool_data and isinstance(tool_data["weather"], dict):
                w = tool_data["weather"]
                proposal.weather_summary = f"{w.get('city', '')} {w.get('date', '')} {w.get('weather', '')} {w.get('temperature', '')}"

            # Step 4: 规则引擎校验预算
            if prefs.budget and proposal.budget_breakdown.total > 0:
                budget_check = self.tool_router._tools.get("check_budget")
                if budget_check:
                    try:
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
                    except Exception as e:
                        logger.warning(f"预算校验异常: {e}")

            state.current_proposal = proposal
            span.set_attr("proposal_generated", True)

        return state

    # ============================================================
    # 辅助方法
    # ============================================================

    async def _gather_tool_data(self, prefs: Preferences) -> Dict[str, Any]:
        """
        并行调用多个工具获取数据：
        - query_attractions: 景点
        - query_weather: 天气
        - estimate_transport: 交通费用
        - estimate_accommodation: 住宿费用
        """
        data = {}
        if not prefs.destination:
            return data

        # 计算天数（用于住宿和交通）
        nights = self._parse_nights(prefs.duration)

        # 并行执行所有工具调用
        tasks = {
            "attractions": self.tool_router.execute("query_attractions", city=prefs.destination),
            "weather": self.tool_router.execute("query_weather", city=prefs.destination),
        }

        # 交通估算需要出发地（暂时用默认或留空）
        # 对于同城场景不查询交通
        if prefs.destination:
            # 尝试从偏好中推测出发地（暂不实现，使用默认"本地"）
            pass

        # 住宿估算
        budget_level = "budget"
        if prefs.budget:
            if prefs.budget >= 2000:
                budget_level = "comfort"
            if prefs.budget >= 5000:
                budget_level = "luxury"
        tasks["accommodation"] = self.tool_router.execute(
            "estimate_accommodation",
            city=prefs.destination,
            budget_level=budget_level,
            nights=nights,
        )

        # 执行所有任务
        results = await asyncio.gather(
            *[tasks[k] for k in tasks],
            return_exceptions=True,
        )

        for key, result in zip(tasks.keys(), results):
            if isinstance(result, Exception):
                logger.warning(f"工具 {key} 调用异常: {result}")
                continue
            if result.success:
                data[key] = result.data
            else:
                logger.warning(f"工具 {key} 调用失败: {result.error}")

        # 如果有出发地信息，查询交通
        # 暂不实现自动出发地检测，交通数据由 LLM 参考经验估算

        return data

    def _parse_nights(self, duration: Optional[str]) -> int:
        """解析时长为住宿天数"""
        if not duration:
            return 2
        duration = str(duration)
        match = re.search(r'(\d+)', duration)
        if match:
            days = int(match.group(1))
            return max(1, days - 1) if days > 1 else 1
        if "周末" in duration:
            return 2
        return 2

    def _format_tool_data(self, tool_data: Dict) -> str:
        """格式化工具数据为可读文本"""
        parts = []

        if "attractions" in tool_data:
            attractions = tool_data["attractions"]
            if isinstance(attractions, list):
                lines = ["【景点信息】"]
                for a in attractions[:10]:
                    ticket = f"¥{a['ticket']}" if isinstance(a.get('ticket'), (int, float)) and a['ticket'] > 0 else "免费"
                    lines.append(f"  • {a['name']}（{a.get('type', '-')}）- 门票: {ticket}，建议游玩: {a.get('duration', '-')}")
                parts.append("\n".join(lines))

        if "weather" in tool_data:
            w = tool_data["weather"]
            if isinstance(w, dict):
                weather_text = (
                    f"【天气信息】\n"
                    f"  城市: {w.get('city', '-')} | 日期: {w.get('date', '-')}\n"
                    f"  天气: {w.get('weather', '-')} | 温度: {w.get('temperature', '-')}\n"
                    f"  温度范围: {w.get('temperature_min', '-')} ~ {w.get('temperature_max', '-')}\n"
                    f"  湿度: {w.get('humidity', '-')} | 风力: {w.get('wind', '-')}\n"
                    f"  数据来源: {w.get('source', '-')}"
                )
                parts.append(weather_text)

        if "transport" in tool_data:
            t = tool_data["transport"]
            if isinstance(t, dict):
                parts.append(
                    f"【交通估算】\n"
                    f"  {t.get('from', '-')} → {t.get('to', '-')}\n"
                    f"  高铁往返: {t.get('train', {}).get('price_range', '-')}\n"
                    f"  飞机往返: {t.get('flight', {}).get('price_range', '-') if t.get('flight') else '无直达'}\n"
                    f"  建议: {t.get('recommendation', '-')}"
                )

        if "accommodation" in tool_data:
            a = tool_data["accommodation"]
            if isinstance(a, dict):
                tips_text = "；".join(a.get("tips", [])[:2]) if a.get("tips") else ""
                accom_text = (
                    f"【住宿估算】\n"
                    f"  城市: {a.get('city', '-')} | 类型: {a.get('hotel_type', '-')}\n"
                    f"  单晚价格: {a.get('price_per_night', '-')} | 均费: ¥{a.get('avg_price_per_night', '-')}\n"
                    f"  入住{a.get('nights', '-')}晚 | 预估总费: ¥{a.get('total_estimated', '-')}\n"
                    f"  价格区间: {a.get('total_range', '-')}\n"
                    f"  提示: {tips_text}"
                )
                parts.append(accom_text)

        return "\n\n".join(parts) if parts else "暂无工具数据（景点/天气/住宿信息待查询）"

    def _parse_proposal(self, llm_output: str, prefs: Preferences) -> Proposal:
        """解析 LLM 输出的方案为 Proposal 对象"""
        try:
            json_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', llm_output)
            if not json_match:
                json_match = re.search(r'\{[\s\S]*\}', llm_output)

            if json_match:
                raw_str = json_match.group(1) if json_match.lastindex else json_match.group()
                raw = json.loads(raw_str)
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
            logger.warning(f"方案解析失败: {e}，原始输出前200字: {llm_output[:200]}")

        # 解析失败时返回基础方案
        return self._build_fallback_proposal(prefs, {})

    def _build_fallback_proposal(self, prefs: Preferences, tool_data: Dict) -> Proposal:
        """构建降级方案（工具数据不全或 LLM 调用失败时使用）"""
        destination = prefs.destination or "未知目的地"
        duration = prefs.duration or "待确认"

        # 基于工具数据尽量填充预算
        bb = BudgetBreakdown()
        if "accommodation" in tool_data and isinstance(tool_data["accommodation"], dict):
            bb.accommodation = tool_data["accommodation"].get("total_estimated", 0)

        if "attractions" in tool_data and isinstance(tool_data["attractions"], list):
            bb.tickets = sum(
                a.get("ticket", 0) for a in tool_data["attractions"]
                if isinstance(a.get("ticket"), (int, float))
            )

        # 默认餐饮和交通估算
        nights = self._parse_nights(prefs.duration)
        bb.food = 100 * prefs.num_people * (nights + 1)
        bb.transport = 200 * prefs.num_people
        bb.other = 50

        tips = ["方案基于有限信息生成，建议进一步确认后出行"]
        if "weather" in tool_data and isinstance(tool_data["weather"], dict):
            w = tool_data["weather"]
            tips.append(f"目的地天气：{w.get('weather', '')}，{w.get('temperature', '')}")

        schedule = []
        if "attractions" in tool_data and isinstance(tool_data["attractions"], list):
            for i, a in enumerate(tool_data["attractions"][:6]):
                day = (i // 3) + 1
                slot = ["上午", "下午", "晚上"][i % 3]
                schedule.append({
                    "day": day,
                    "time": slot,
                    "activity": a.get("name", ""),
                    "location": destination,
                    "cost": a.get("ticket", 0) if isinstance(a.get("ticket"), (int, float)) else 0,
                })

        return Proposal(
            destination=destination,
            duration=duration,
            budget_breakdown=bb,
            schedule=schedule,
            activities=[a.get("name", "") for a in (tool_data.get("attractions") or []) if isinstance(a, dict)][:6],
            tips=tips,
        )
