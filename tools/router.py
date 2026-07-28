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


def create_default_router() -> ToolRouter:
    """创建默认的工具路由器，注册内置工具"""
    router = ToolRouter()

    router.register(
        name="query_attractions",
        handler=_query_attractions,
        fallback=_fallback_attractions,
        description="查询目的地热门景点",
    )

    router.register(
        name="check_budget",
        handler=check_budget_rules,
        description="根据规则校验预算是否合理",
    )

    return router
