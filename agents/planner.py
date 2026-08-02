"""
Planner Agent - 出行规划 Agent（V3）

V3 增强：
1. Reflection + Self-Verification（生成方案后自检）
2. Prompt Versioning（使用版本化 prompt）
3. 与 Reviewer Agent 协同（自检通过后再交审查）
"""

import logging
from typing import Optional, Dict, Any, List

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from state.models import (
    TripState, TripStatus, Preferences, Proposal, BudgetBreakdown,
    ReflectionRecord, VerificationIssue,
)
from tools.router import ToolRouter, create_default_router
from config.rules import get_rules
from config.prompt_versions import get_prompt_manager
from agents.reflection import ReflectionMixin
from observability import get_tracer

logger = logging.getLogger(__name__)


# 省份 → 省内代表旅游城市（用于把"省份级目的地"展开为多城市行程）
PROVINCE_CITIES = {
    "云南": ["昆明", "大理", "丽江", "香格里拉"],
    "四川": ["成都", "九寨沟", "乐山"],
    "浙江": ["杭州", "乌镇", "千岛湖"],
    "海南": ["三亚", "海口"],
    "广西": ["桂林", "阳朔", "北海"],
    "福建": ["厦门", "福州", "武夷山"],
    "湖南": ["长沙", "张家界", "凤凰古城"],
    "山东": ["青岛", "济南", "曲阜"],
    "江苏": ["南京", "苏州", "无锡"],
    "陕西": ["西安", "华山"],
    "贵州": ["贵阳", "黄果树", "西江千户苗寨"],
    "广东": ["广州", "深圳", "珠海"],
    "西藏": ["拉萨", "林芝"],
    "新疆": ["乌鲁木齐", "喀什", "吐鲁番"],
    "内蒙古": ["呼和浩特", "呼伦贝尔"],
    "甘肃": ["兰州", "敦煌"],
    "山西": ["太原", "平遥", "大同"],
    "河北": ["石家庄", "北戴河"],
    "江西": ["南昌", "庐山", "景德镇"],
    "安徽": ["黄山", "合肥"],
    "河南": ["郑州", "洛阳", "开封"],
    "湖北": ["武汉", "宜昌"],
    "辽宁": ["沈阳", "大连"],
    "吉林": ["长春", "延吉"],
    "黑龙江": ["哈尔滨", "漠河"],
    "青海": ["西宁", "青海湖"],
    "宁夏": ["银川", "中卫"],
    "台湾": ["台北", "花莲", "垦丁"],
}


class PlannerAgent(ReflectionMixin):
    """
    出行规划 Agent（V3）

    职责：
    1. 从用户消息中提取偏好到 Preferences 结构
    2. 调用工具获取外部数据（天气、景点等）
    3. 生成行程方案 Proposal
    4. 预算校验（规则引擎 + LLM）
    5. V3: Self-Verification（自检方案质量）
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
        self.prompt_manager = get_prompt_manager()

        # 初始化 ReflectionMixin
        ReflectionMixin.__init__(self, llm=self.llm)

    # ============================================================
    # 偏好提取
    # ============================================================

    async def extract_preferences(self, state: TripState, user_message: str, user_id: str = "") -> TripState:
        """从用户消息中提取/更新偏好信息"""
        prompt = f"""从以下用户消息中提取出行偏好信息。
已有的偏好：{state.preferences.model_dump_json(ensure_ascii=False)}
用户消息："{user_message}"

请提取并更新以下字段（JSON 格式）：
- origin: 出发地（城市名，如"北京"；若用户说"从X出发/我在X"则填X；未提及则为null）
- destination: 目的地（城市名或省份名，如"云南"；省份会被自动展开为省内多个城市）
- budget: 预算金额（数字，单位元）
- duration: 出发时长（如"3天"）
- num_people: 人数
- preferences: 偏好标签列表（如"美食"、"自然风光"）
- constraints: 约束条件列表（如"带老人"、"不爬山"）

如果某个字段没有新信息，保持原值（已有值非null时不要清空）。只返回 JSON，不要其他内容。"""

        with self.tracer.span("extract_preferences") as span:
            response = await self.llm.ainvoke([
                SystemMessage(content="你是信息提取助手，只返回 JSON。"),
                HumanMessage(content=prompt),
            ])
            span.set_attr("user_message", user_message[:200])

            try:
                import json
                import re
                text = response.content.strip()
                json_match = re.search(r'\{[\s\S]*\}', text)
                if json_match:
                    parsed = json.loads(json_match.group())

                    # V2: 多人模式更新独立偏好
                    if user_id and user_id in state.participants:
                        user_pref = state.participants[user_id]
                        for key, value in parsed.items():
                            if hasattr(user_pref, key) and value is not None:
                                setattr(user_pref, key, value)
                        logger.info(f"用户 {user_id} 偏好更新: dest={user_pref.destination}, budget={user_pref.budget}")

                    # 同时更新共享偏好
                    if not user_id or user_id == state.initiator_id or user_id not in state.participants:
                        for key, value in parsed.items():
                            if hasattr(state.preferences, key) and value is not None:
                                setattr(state.preferences, key, value)

                    logger.info(f"偏好更新: {state.preferences.model_dump()}")
            except Exception as e:
                logger.warning(f"偏好解析失败: {e}，原始回复: {text[:200]}")

        return state

    # ============================================================
    # 方案生成（V3 含 Reflection）
    # ============================================================

    async def generate_plan(self, state: TripState) -> TripState:
        """
        生成行程方案（V3 含 Self-Verification）

        流程：
        1. 调用工具获取数据
        2. LLM 生成方案
        3. 规则引擎校验预算
        4. V3: Self-Verification 自检
        5. V3: 记录 Reflection 日志
        """
        with self.tracer.span("generate_plan") as span:
            prefs = state.preferences

            # 记录使用的 prompt 版本
            prompt_version = self.prompt_manager._active_versions.get("planner_system", "v2")
            state.prompt_version_used = prompt_version

            # Step 1: 调用工具
            tool_data = await self._gather_tool_data(prefs)
            state.tool_results.update(tool_data)
            span.set_attr("tools_called", list(tool_data.keys()))

            # Step 2: LLM 生成方案（使用版本化 prompt）
            plan_prompt = self.prompt_manager.get_prompt(
                "planner_system", session_id=state.session_id
            ).format(preferences_summary=state.get_context_summary())

            cities = self._resolve_cities(prefs)
            dest_label = f"{prefs.destination}（含：{', '.join(cities)}）" if len(cities) > 1 else prefs.destination

            user_prompt = f"""请为以下出行需求生成详细方案：
出发地：{prefs.origin or '未提供（请说明无法估算往返交通费，并建议补充出发地）'}
目的地：{dest_label}
时长：{prefs.duration}
预算：{prefs.budget}元
人数：{prefs.num_people}
偏好：{', '.join(prefs.preferences) if prefs.preferences else '无特别偏好'}

以下是工具查询到的数据，请务必全部利用：

{self._format_tool_data(tool_data)}

请根据以上数据输出 JSON 格式的详细行程方案，要求：
1. weather_summary 必须填写天气工具返回的天气和建议
2. accommodation_recommendation 必须从住宿工具结果中选一个最匹配预算的
3. schedule 中每个景点活动必须标注门票价格（从景点工具数据中获取），并标注所在城市
4. budget_breakdown 中 accommodation 和 tickets 必须根据工具数据合理估算；transport 需根据出发地→目的地的往返交通估算（无出发地时 transport 设为 0 并在 tips 中说明）
5. 若目的地包含多个城市，schedule 必须按城市分段（每天标注城市），形成连贯的省内/多城路线"""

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

            # Step 5: V3 Self-Verification
            if self.rules.reflection.enabled:
                proposal, reflection_result, iterations = await self.reflection_loop(
                    proposal, state, max_iterations=self.rules.reflection.max_iterations
                )
                # 记录 Reflection
                record = ReflectionRecord(
                    iteration=iterations,
                    passed=reflection_result.get("passed", True),
                    issues=[
                        VerificationIssue(
                            issue_type=iss.get("type", ""),
                            description=iss.get("description", ""),
                            severity=iss.get("severity", "info"),
                        )
                        for iss in reflection_result.get("issues", [])
                    ],
                    auto_fixes_applied=len(reflection_result.get("auto_fixes", [])),
                )
                state.add_reflection_record(record)
                logger.info(f"🔍 Reflection 完成: passed={record.passed}, iterations={iterations}")

            state.current_proposal = proposal
            span.set_attr("proposal_generated", True)
            span.set_attr("reflection_iterations", state.reflection_iterations)

        return state

    # ============================================================
    # 辅助方法
    # ============================================================

    def _resolve_cities(self, prefs: Preferences) -> List[str]:
        """把目的地解析为城市列表：省份展开为省内城市，城市保持单元素。"""
        dest = (prefs.destination or "").strip()
        if not dest:
            return []
        if dest in PROVINCE_CITIES:
            return PROVINCE_CITIES[dest]
        # 兼容"云南省"这种带后缀写法
        if dest.endswith("省") and dest[:-1] in PROVINCE_CITIES:
            return PROVINCE_CITIES[dest[:-1]]
        return [dest]

    async def _gather_tool_data(self, prefs: Preferences) -> Dict[str, Any]:
        """按城市并行查询工具数据，返回 {城市: {attractions, weather, accommodation}}。"""
        data: Dict[str, object] = {}
        cities = self._resolve_cities(prefs)
        if not cities:
            return data
        import asyncio
        for city in cities:
            results = await asyncio.gather(
                self.tool_router.execute("query_attractions", city=city),
                self.tool_router.execute("query_weather", city=city),
                self.tool_router.execute("query_accommodation", city=city, budget=prefs.budget),
                return_exceptions=True,
            )
            city_data: Dict[str, Any] = {}
            for name, result in zip(["attractions", "weather", "accommodation"], results):
                if isinstance(result, Exception):
                    logger.warning(f"工具 {name}({city}) 调用异常: {result}")
                elif getattr(result, "success", False):
                    city_data[name] = result.data
            data[city] = city_data
        return data

    def _format_tool_data(self, tool_data: Dict) -> str:
        if not tool_data:
            return "暂无工具数据"
        parts = []
        for city, cdata in tool_data.items():
            inner = "\n".join(f"【{name}】\n{value}" for name, value in cdata.items())
            parts.append(f"## {city}\n{inner}")
        return "\n\n".join(parts)

    def _parse_proposal(self, llm_output: str, prefs: Preferences) -> Proposal:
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
        return Proposal(
            destination=prefs.destination or "",
            duration=prefs.duration or "",
            tips=["方案生成异常，请重试"],
        )
