"""
Tool Router - 工具路由器
统一管理工具的注册、调度、重试和降级。

设计思路：
1. 所有工具统一注册到路由器，Agent 通过名称调用
2. 每个工具有可选的 fallback（降级方案）
3. 自动重试（指数退避）
4. 工具调用日志自动记录到 Trace
"""

import time
import logging
import asyncio
from typing import Callable, Any, Optional, Dict, List
from dataclasses import dataclass, field
from pydantic import BaseModel

from config.rules import get_rules
from observability import get_metrics

logger = logging.getLogger(__name__)


class ToolResult(BaseModel):
    """工具调用结果"""
    success: bool
    data: Any = None
    error: str = ""
    elapsed_ms: float = 0
    from_fallback: bool = False  # 是否来自降级


@dataclass
class ToolEntry:
    """工具注册条目"""
    name: str
    handler: Callable           # 实际执行函数
    fallback: Optional[Callable] = None  # 降级函数
    description: str = ""
    max_retries: int = 3        # 覆盖全局配置


class ToolRouter:
    """
    工具路由器
    统一管理工具注册和调用。
    """

    def __init__(self):
        self._tools: Dict[str, ToolEntry] = {}
        self._rules = get_rules()
        self._metrics = get_metrics()

    def register(
        self,
        name: str,
        handler: Callable,
        fallback: Optional[Callable] = None,
        description: str = "",
        max_retries: Optional[int] = None,
    ):
        """注册工具"""
        self._tools[name] = ToolEntry(
            name=name,
            handler=handler,
            fallback=fallback,
            description=description,
            max_retries=max_retries or self._rules.retry.max_attempts,
        )
        logger.info(f"🔧 注册工具: {name}")

    def list_tools(self) -> List[Dict[str, str]]:
        """列出所有已注册工具"""
        return [
            {"name": t.name, "description": t.description}
            for t in self._tools.values()
        ]

    async def execute(self, tool_name: str, **kwargs) -> ToolResult:
        """
        执行工具调用（含重试 + 降级）

        流程:
        1. 查找工具 → 不存在则返回错误
        2. 执行 handler → 成功则返回
        3. 失败 → 指数退避重试（最多 max_retries 次）
        4. 重试仍失败 → 尝试 fallback
        5. fallback 也失败 → 返回错误
        """
        start_time = time.time()

        # 1. 查找工具
        if tool_name not in self._tools:
            self._metrics.increment("tool_error_total", tool=tool_name, reason="not_found")
            return ToolResult(
                success=False,
                error=f"工具 '{tool_name}' 不存在。可用工具: {list(self._tools.keys())}",
                elapsed_ms=(time.time() - start_time) * 1000,
            )

        entry = self._tools[tool_name]
        self._metrics.increment("tool_call_total", tool=tool_name)

        # 2. 重试执行
        last_error = None
        for attempt in range(1, entry.max_retries + 1):
            try:
                result = entry.handler(**kwargs)
                # 如果是异步函数，需要 await
                if asyncio.iscoroutine(result):
                    result = await result

                elapsed = (time.time() - start_time) * 1000
                logger.info(f"✅ 工具 {tool_name} 调用成功 ({elapsed:.0f}ms, attempt {attempt})")
                return ToolResult(success=True, data=result, elapsed_ms=elapsed)

            except Exception as e:
                last_error = str(e)
                self._metrics.increment("tool_error_total", tool=tool_name, reason=str(e)[:50])

                if attempt < entry.max_retries:
                    # 指数退避
                    delay = min(
                        self._rules.retry.base_delay_sec * (2 ** (attempt - 1)),
                        self._rules.retry.max_delay_sec,
                    )
                    logger.warning(
                        f"⚠️ 工具 {tool_name} 第{attempt}次失败: {last_error}，{delay}s 后重试"
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error(f"❌ 工具 {tool_name} {entry.max_retries}次重试均失败: {last_error}")

        # 3. 降级
        if entry.fallback:
            logger.info(f"🔄 工具 {tool_name} 启用降级方案")
            try:
                result = entry.fallback(**kwargs)
                if asyncio.iscoroutine(result):
                    result = await result
                elapsed = (time.time() - start_time) * 1000
                return ToolResult(
                    success=True, data=result,
                    elapsed_ms=elapsed, from_fallback=True,
                )
            except Exception as e:
                logger.error(f"❌ 降级也失败: {e}")

        return ToolResult(
            success=False,
            error=last_error or "未知错误",
            elapsed_ms=(time.time() - start_time) * 1000,
        )


# ============================================================
# 内置工具函数
# ============================================================

def _query_attractions(city: str) -> List[Dict]:
    """内置景点查询工具"""
    # V1: 静态数据，V2 接入真实 API
    ATTRACTIONS_DB = {
        "杭州": [
            {"name": "西湖", "type": "自然风光", "ticket": 0, "duration": "3h"},
            {"name": "灵隐寺", "type": "人文古迹", "ticket": 75, "duration": "2h"},
            {"name": "宋城", "type": "主题公园", "ticket": 310, "duration": "4h"},
            {"name": "河坊街", "type": "美食街", "ticket": 0, "duration": "2h"},
            {"name": "西溪湿地", "type": "自然风光", "ticket": 80, "duration": "3h"},
        ],
        "北京": [
            {"name": "故宫", "type": "人文古迹", "ticket": 60, "duration": "4h"},
            {"name": "长城", "type": "自然风光", "ticket": 40, "duration": "5h"},
            {"name": "南锣鼓巷", "type": "美食街", "ticket": 0, "duration": "2h"},
        ],
        "上海": [
            {"name": "外滩", "type": "城市景观", "ticket": 0, "duration": "2h"},
            {"name": "迪士尼", "type": "主题公园", "ticket": 475, "duration": "8h"},
            {"name": "城隍庙", "type": "美食街", "ticket": 0, "duration": "2h"},
        ],
    }
    return ATTRACTIONS_DB.get(city, [{"name": "暂无数据", "type": "-", "ticket": 0, "duration": "-"}])


def _fallback_attractions(city: str) -> List[Dict]:
    """景点查询降级：返回通用推荐"""
    return [
        {"name": "当地知名景点", "type": "推荐", "ticket": "以实际为准", "duration": "2-3h"},
        {"name": "当地美食街", "type": "美食", "ticket": "以实际为准", "duration": "1-2h"},
    ]


def check_budget_rules(proposal: dict, budget: float) -> dict:
    """
    预算规则引擎
    根据 YAML 配置的规则校验预算
    """
    rules = get_rules()
    total = sum(proposal.get("costs", {}).values())

    # 硬规则：最低预算
    if budget < rules.budget.minimum_amount:
        return {
            "valid": False,
            "reason": f"预算过低（{budget}元），最低要求 {rules.budget.minimum_amount} 元",
        }

    # 硬规则：交通占比
    transport = proposal.get("costs", {}).get("transport", 0)
    if total > 0 and transport / total > rules.budget.transport_ratio_limit:
        return {
            "valid": False,
            "reason": f"交通费占比 {transport/total:.0%}，超过上限 {rules.budget.transport_ratio_limit:.0%}",
        }

    # 软规则：容忍度
    tolerance = rules.budget.tolerance_ratio
    if total > budget * (1 + tolerance):
        return {
            "valid": False,
            "reason": f"总费用 {total} 元超预算 {budget} 元（容忍度 {tolerance:.0%}）",
        }

    return {
        "valid": True,
        "reason": f"预算合理：{total:.0f}/{budget:.0f} 元",
        "remaining": budget - total,
    }


def _query_weather(city: str) -> Dict:
    """内置天气查询工具"""
    # V1: 静态模拟数据，V2 接入真实天气 API（如和风天气、OpenWeather）
    WEATHER_DB = {
        "杭州": {"temp": "18-26°C", "condition": "多云转晴", "humidity": "65%", "advice": "适合出行，建议带薄外套"},
        "北京": {"temp": "15-28°C", "condition": "晴", "humidity": "40%", "advice": "干燥，注意补水和防晒"},
        "上海": {"temp": "20-27°C", "condition": "阴有小雨", "humidity": "75%", "advice": "建议携带雨具"},
        "成都": {"temp": "16-24°C", "condition": "多云", "humidity": "70%", "advice": "舒适，适合户外活动"},
        "西安": {"temp": "14-26°C", "condition": "晴", "humidity": "35%", "advice": "紫外线强，注意防晒"},
        "三亚": {"temp": "26-33°C", "condition": "晴间多云", "humidity": "80%", "advice": "炎热，做好防暑防晒"},
    }
    return WEATHER_DB.get(city, {"temp": "未知", "condition": "未知", "humidity": "未知", "advice": "建议出行前查询当地天气"})


def _fallback_weather(city: str) -> Dict:
    """天气查询降级"""
    return {"temp": "未知", "condition": "未知", "humidity": "未知", "advice": f"请出发前查询{city}实时天气"}


def _query_accommodation(city: str, budget: Optional[float] = None) -> List[Dict]:
    """内置住宿查询工具"""
    # V1: 静态模拟数据，V2 接入携程/美团等 API
    ACCOMMODATION_DB = {
        "杭州": [
            {"name": "西湖国宾馆", "type": "高档酒店", "price_per_night": 800, "rating": 4.8, "location": "西湖景区内"},
            {"name": "全季酒店(西湖店)", "type": "中档酒店", "price_per_night": 350, "rating": 4.5, "location": "湖滨商圈"},
            {"name": "亚朵酒店", "type": "中档酒店", "price_per_night": 300, "rating": 4.4, "location": "武林广场"},
            {"name": "如家快捷(西湖店)", "type": "经济型", "price_per_night": 180, "rating": 4.0, "location": "龙翔桥"},
            {"name": "西湖青年旅舍", "type": "青旅", "price_per_night": 80, "rating": 4.2, "location": "南山路"},
        ],
        "北京": [
            {"name": "北京饭店", "type": "高档酒店", "price_per_night": 900, "rating": 4.7, "location": "王府井"},
            {"name": "全季酒店(故宫店)", "type": "中档酒店", "price_per_night": 400, "rating": 4.5, "location": "东单"},
            {"name": "如家快捷(南锣鼓巷店)", "type": "经济型", "price_per_night": 200, "rating": 4.0, "location": "南锣鼓巷"},
        ],
        "上海": [
            {"name": "和平饭店", "type": "高档酒店", "price_per_night": 1200, "rating": 4.8, "location": "外滩"},
            {"name": "全季酒店(南京路店)", "type": "中档酒店", "price_per_night": 380, "rating": 4.5, "location": "南京路"},
            {"name": "如家快捷(城隍庙店)", "type": "经济型", "price_per_night": 220, "rating": 4.0, "location": "城隍庙"},
        ],
        "成都": [
            {"name": "成都香格里拉大酒店", "type": "高档酒店", "price_per_night": 700, "rating": 4.7, "location": "锦江区"},
            {"name": "全季酒店(春熙路店)", "type": "中档酒店", "price_per_night": 300, "rating": 4.5, "location": "春熙路"},
            {"name": "如家快捷(宽窄巷子店)", "type": "经济型", "price_per_night": 160, "rating": 4.0, "location": "宽窄巷子"},
        ],
        "西安": [
            {"name": "西安威斯汀大酒店", "type": "高档酒店", "price_per_night": 750, "rating": 4.7, "location": "大雁塔"},
            {"name": "全季酒店(钟楼店)", "type": "中档酒店", "price_per_night": 280, "rating": 4.4, "location": "钟楼"},
            {"name": "如家快捷(回民街店)", "type": "经济型", "price_per_night": 150, "rating": 4.0, "location": "回民街"},
        ],
        "三亚": [
            {"name": "亚龙湾万豪度假酒店", "type": "高档酒店", "price_per_night": 1500, "rating": 4.8, "location": "亚龙湾"},
            {"name": "全季酒店(三亚湾店)", "type": "中档酒店", "price_per_night": 400, "rating": 4.4, "location": "三亚湾"},
            {"name": "如家快捷(大东海店)", "type": "经济型", "price_per_night": 200, "rating": 4.0, "location": "大东海"},
        ],
    }
    hotels = ACCOMMODATION_DB.get(city, [{"name": "当地连锁酒店", "type": "中档", "price_per_night": 300, "rating": 4.0, "location": "市中心"}])
    if budget:
        nightly_budget = budget * 0.35 / 3
        hotels = sorted(hotels, key=lambda h: abs(h["price_per_night"] - nightly_budget))
    return hotels


def _fallback_accommodation(city: str, budget: Optional[float] = None) -> List[Dict]:
    """住宿查询降级"""
    return [
        {"name": "当地中档酒店", "type": "中档", "price_per_night": 300, "rating": 4.0, "location": "市中心"},
        {"name": "当地经济型酒店", "type": "经济型", "price_per_night": 150, "rating": 3.8, "location": "市中心"},
    ]


def create_default_router() -> ToolRouter:
    """创建默认的工具路由器，注册内置工具"""
    router = ToolRouter()

    router.register(
        name="query_attractions",
        handler=_query_attractions,
        fallback=_fallback_attractions,
        description="查询目的地热门景点（含门票价格、游玩时长）",
    )

    router.register(
        name="query_weather",
        handler=_query_weather,
        fallback=_fallback_weather,
        description="查询目的地天气情况和出行建议",
    )

    router.register(
        name="query_accommodation",
        handler=_query_accommodation,
        fallback=_fallback_accommodation,
        description="查询目的地住宿推荐（按预算排序）",
    )

    router.register(
        name="check_budget",
        handler=check_budget_rules,
        description="根据规则校验预算是否合理",
    )

    return router
