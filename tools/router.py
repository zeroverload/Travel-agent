"""
Tool Router - 工具路由器（V3）

V3 增强：
1. 集成 Circuit Breaker（熔断器）
2. 工具调用统计（成功率、延迟）
3. 自动跳过被熔断的工具
"""

import time
import logging
import asyncio
from typing import Callable, Any, Optional, Dict, List
from dataclasses import dataclass, field
from pydantic import BaseModel

from config.rules import get_rules
from observability import get_metrics
from tools.circuit_breaker import get_circuit_breaker

logger = logging.getLogger(__name__)


class ToolResult(BaseModel):
    """工具调用结果"""
    success: bool
    data: Any = None
    error: str = ""
    elapsed_ms: float = 0
    from_fallback: bool = False
    circuit_broken: bool = False  # V3: 是否被熔断


@dataclass
class ToolEntry:
    """工具注册条目"""
    name: str
    handler: Callable
    fallback: Optional[Callable] = None
    description: str = ""
    max_retries: int = 3
    # V3: 统计
    call_count: int = 0
    success_count: int = 0
    error_count: int = 0
    total_latency_ms: float = 0


class ToolRouter:
    """工具路由器（V3 含熔断器）"""

    def __init__(self):
        self._tools: Dict[str, ToolEntry] = {}
        self._rules = get_rules()
        self._metrics = get_metrics()
        self._circuit_breaker = get_circuit_breaker()

    def register(
        self,
        name: str,
        handler: Callable,
        fallback: Optional[Callable] = None,
        description: str = "",
        max_retries: Optional[int] = None,
    ):
        self._tools[name] = ToolEntry(
            name=name,
            handler=handler,
            fallback=fallback,
            description=description,
            max_retries=max_retries or self._rules.retry.max_attempts,
        )
        logger.info(f"🔧 注册工具: {name}")

    def list_tools(self) -> List[Dict[str, str]]:
        return [
            {"name": t.name, "description": t.description}
            for t in self._tools.values()
        ]

    async def execute(self, tool_name: str, **kwargs) -> ToolResult:
        """
        执行工具调用（含熔断 + 重试 + 降级）

        V3 流程：
        1. 检查熔断器 → OPEN 且未恢复则直接 fallback
        2. 正常执行 handler
        3. 失败 → 重试（指数退避）
        4. 重试仍失败 → fallback
        5. 更新熔断器状态
        """
        start_time = time.time()
        entry = self._tools.get(tool_name)

        if not entry:
            self._metrics.increment("tool_error_total", tool=tool_name, reason="not_found")
            return ToolResult(
                success=False,
                error=f"工具 '{tool_name}' 不存在。可用工具: {list(self._tools.keys())}",
                elapsed_ms=(time.time() - start_time) * 1000,
            )

        entry.call_count += 1
        self._metrics.increment("tool_call_total", tool=tool_name)

        # V3: 熔断器检查
        if not self._circuit_breaker.is_available(tool_name):
            logger.warning(f"⚡ 工具 {tool_name} 已被熔断，尝试 fallback")
            if entry.fallback:
                try:
                    result = entry.fallback(**kwargs)
                    if asyncio.iscoroutine(result):
                        result = await result
                    return ToolResult(
                        success=True, data=result,
                        elapsed_ms=(time.time() - start_time) * 1000,
                        from_fallback=True, circuit_broken=True,
                    )
                except Exception as e:
                    return ToolResult(
                        success=False,
                        error=f"工具被熔断且降级失败: {e}",
                        elapsed_ms=(time.time() - start_time) * 1000,
                        circuit_broken=True,
                    )
            return ToolResult(
                success=False,
                error=f"工具 {tool_name} 已被熔断，无可用 fallback",
                elapsed_ms=(time.time() - start_time) * 1000,
                circuit_broken=True,
            )

        # 正常执行（含重试）
        last_error = None
        for attempt in range(1, entry.max_retries + 1):
            try:
                result = entry.handler(**kwargs)
                if asyncio.iscoroutine(result):
                    result = await result

                elapsed = (time.time() - start_time) * 1000
                entry.success_count += 1
                entry.total_latency_ms += elapsed
                self._circuit_breaker.record_success(tool_name)
                logger.info(f"✅ 工具 {tool_name} 调用成功 ({elapsed:.0f}ms, attempt {attempt})")
                return ToolResult(success=True, data=result, elapsed_ms=elapsed)

            except Exception as e:
                last_error = str(e)
                entry.error_count += 1
                self._metrics.increment("tool_error_total", tool=tool_name, reason=str(e)[:50])
                self._circuit_breaker.record_failure(tool_name)

                if attempt < entry.max_retries:
                    delay = min(
                        self._rules.retry.base_delay_sec * (2 ** (attempt - 1)),
                        self._rules.retry.max_delay_sec,
                    )
                    logger.warning(
                        f"⚠️ 工具 {tool_name} 第{attempt}次失败: {last_error}，{delay}s 后重试"
                    )
                    await asyncio.sleep(delay)

        # 降级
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

    def get_tool_stats(self) -> Dict[str, Dict]:
        """获取工具调用统计"""
        stats = {}
        for name, entry in self._tools.items():
            total = entry.call_count
            success_rate = (entry.success_count / total * 100) if total > 0 else 0
            avg_latency = (entry.total_latency_ms / total) if total > 0 else 0
            stats[name] = {
                "calls": total,
                "success_rate": f"{success_rate:.1f}%",
                "avg_latency_ms": f"{avg_latency:.0f}",
                "circuit_state": self._circuit_breaker.get_or_create(name).state.value,
            }
        return stats


# ============================================================
# 内置工具函数
# ============================================================

def _query_attractions(city: str) -> List[Dict]:
    """内置景点查询工具"""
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
        "成都": [
            {"name": "大熊猫基地", "type": "自然风光", "ticket": 55, "duration": "3h"},
            {"name": "宽窄巷子", "type": "美食街", "ticket": 0, "duration": "2h"},
            {"name": "武侯祠", "type": "人文古迹", "ticket": 50, "duration": "2h"},
            {"name": "锦里", "type": "美食街", "ticket": 0, "duration": "2h"},
        ],
        "西安": [
            {"name": "兵马俑", "type": "人文古迹", "ticket": 120, "duration": "4h"},
            {"name": "华清池", "type": "人文古迹", "ticket": 120, "duration": "3h"},
            {"name": "回民街", "type": "美食街", "ticket": 0, "duration": "2h"},
        ],
        "三亚": [
            {"name": "亚龙湾", "type": "自然风光", "ticket": 0, "duration": "4h"},
            {"name": "天涯海角", "type": "自然风光", "ticket": 68, "duration": "2h"},
            {"name": "蜈支洲岛", "type": "自然风光", "ticket": 144, "duration": "6h"},
        ],
        "昆明": [
            {"name": "石林", "type": "自然风光", "ticket": 130, "duration": "4h"},
            {"name": "滇池", "type": "自然风光", "ticket": 0, "duration": "3h"},
            {"name": "云南民族村", "type": "人文古迹", "ticket": 90, "duration": "3h"},
            {"name": "翠湖公园", "type": "城市景观", "ticket": 0, "duration": "2h"},
        ],
        "大理": [
            {"name": "洱海", "type": "自然风光", "ticket": 0, "duration": "4h"},
            {"name": "大理古城", "type": "人文古迹", "ticket": 0, "duration": "3h"},
            {"name": "苍山", "type": "自然风光", "ticket": 40, "duration": "4h"},
            {"name": "双廊", "type": "自然风光", "ticket": 0, "duration": "3h"},
        ],
        "丽江": [
            {"name": "丽江古城", "type": "人文古迹", "ticket": 0, "duration": "3h"},
            {"name": "玉龙雪山", "type": "自然风光", "ticket": 100, "duration": "6h"},
            {"name": "束河古镇", "type": "人文古迹", "ticket": 0, "duration": "2h"},
            {"name": "拉市海", "type": "自然风光", "ticket": 30, "duration": "3h"},
        ],
    }
    return ATTRACTIONS_DB.get(city, _fallback_attractions(city))


def _fallback_attractions(city: str) -> List[Dict]:
    return [
        {"name": "当地知名景点", "type": "推荐", "ticket": "以实际为准", "duration": "2-3h"},
        {"name": "当地美食街", "type": "美食", "ticket": "以实际为准", "duration": "1-2h"},
    ]


def check_budget_rules(proposal: dict, budget: float) -> dict:
    rules = get_rules()
    total = sum(proposal.get("costs", {}).values())
    if budget < rules.budget.minimum_amount:
        return {"valid": False, "reason": f"预算过低（{budget}元），最低要求 {rules.budget.minimum_amount} 元"}
    transport = proposal.get("costs", {}).get("transport", 0)
    if total > 0 and transport / total > rules.budget.transport_ratio_limit:
        return {"valid": False, "reason": f"交通费占比 {transport/total:.0%}，超过上限 {rules.budget.transport_ratio_limit:.0%}"}
    tolerance = rules.budget.tolerance_ratio
    if total > budget * (1 + tolerance):
        return {"valid": False, "reason": f"总费用 {total} 元超预算 {budget} 元（容忍度 {tolerance:.0%}）"}
    return {"valid": True, "reason": f"预算合理：{total:.0f}/{budget:.0f} 元", "remaining": budget - total}


def _query_weather(city: str) -> Dict:
    WEATHER_DB = {
        "杭州": {"temp": "18-26°C", "condition": "多云转晴", "humidity": "65%", "advice": "适合出行，建议带薄外套"},
        "北京": {"temp": "15-28°C", "condition": "晴", "humidity": "40%", "advice": "干燥，注意补水和防晒"},
        "上海": {"temp": "20-27°C", "condition": "阴有小雨", "humidity": "75%", "advice": "建议携带雨具"},
        "成都": {"temp": "16-24°C", "condition": "多云", "humidity": "70%", "advice": "舒适，适合户外活动"},
        "西安": {"temp": "14-26°C", "condition": "晴", "humidity": "35%", "advice": "紫外线强，注意防晒"},
        "三亚": {"temp": "26-33°C", "condition": "晴间多云", "humidity": "80%", "advice": "炎热，做好防暑防晒"},
        "昆明": {"temp": "15-24°C", "condition": "四季如春·多云", "humidity": "60%", "advice": "气候宜人，注意防晒与昼夜温差"},
        "大理": {"temp": "12-22°C", "condition": "多云·微风", "humidity": "55%", "advice": "苍山洱海气候舒适，注意早晚温差"},
        "丽江": {"temp": "8-20°C", "condition": "晴间多云", "humidity": "50%", "advice": "高原紫外线强，注意防晒与保暖"},
    }
    return WEATHER_DB.get(city, _fallback_weather(city))


def _fallback_weather(city: str) -> Dict:
    return {"temp": "未知", "condition": "未知", "humidity": "未知", "advice": f"请出发前查询{city}实时天气"}


def _query_accommodation(city: str, budget: Optional[float] = None) -> List[Dict]:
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
        "昆明": [
            {"name": "昆明洲际酒店", "type": "高档酒店", "price_per_night": 700, "rating": 4.6, "location": "滇池"},
            {"name": "全季酒店(翠湖店)", "type": "中档酒店", "price_per_night": 320, "rating": 4.5, "location": "翠湖"},
            {"name": "如家快捷(火车站店)", "type": "经济型", "price_per_night": 160, "rating": 4.0, "location": "火车站"},
        ],
        "大理": [
            {"name": "大理古城英迪格酒店", "type": "高档酒店", "price_per_night": 600, "rating": 4.7, "location": "大理古城"},
            {"name": "全季酒店(大理古城店)", "type": "中档酒店", "price_per_night": 300, "rating": 4.5, "location": "大理古城"},
            {"name": "如家快捷(下关店)", "type": "经济型", "price_per_night": 150, "rating": 4.0, "location": "下关"},
        ],
        "丽江": [
            {"name": "丽江和府洲际度假酒店", "type": "高档酒店", "price_per_night": 750, "rating": 4.7, "location": "丽江古城"},
            {"name": "全季酒店(丽江古城店)", "type": "中档酒店", "price_per_night": 320, "rating": 4.5, "location": "丽江古城"},
            {"name": "如家快捷(丽江古城店)", "type": "经济型", "price_per_night": 160, "rating": 4.0, "location": "丽江古城"},
        ],
    }
    hotels = ACCOMMODATION_DB.get(city, _fallback_accommodation(city, budget))
    if budget:
        nightly_budget = budget * 0.35 / 3
        hotels = sorted(hotels, key=lambda h: abs(h["price_per_night"] - nightly_budget))
    return hotels


def _fallback_accommodation(city: str, budget: Optional[float] = None) -> List[Dict]:
    return [
        {"name": "当地中档酒店", "type": "中档", "price_per_night": 300, "rating": 4.0, "location": "市中心"},
        {"name": "当地经济型酒店", "type": "经济型", "price_per_night": 150, "rating": 3.8, "location": "市中心"},
    ]


def create_default_router() -> ToolRouter:
    router = ToolRouter()
    router.register("query_attractions", _query_attractions, _fallback_attractions, "查询目的地热门景点（含门票价格、游玩时长）")
    router.register("query_weather", _query_weather, _fallback_weather, "查询目的地天气情况和出行建议")
    router.register("query_accommodation", _query_accommodation, _fallback_accommodation, "查询目的地住宿推荐（按预算排序）")
    router.register("check_budget", check_budget_rules, description="根据规则校验预算是否合理")
    return router
