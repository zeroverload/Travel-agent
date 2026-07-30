"""
Tool Router - 工具路由器
统一管理工具的注册、调度、重试和降级。

V1 增强：
- 扩展景点数据库覆盖 15+ 热门旅游城市
- 新增天气查询工具（支持真实 API / mock 降级）
- 新增交通费用估算工具
- 新增住宿估算工具
"""

import os
import time
import json
import hashlib
import logging
import asyncio
import math
from typing import Callable, Any, Optional, Dict, List
from dataclasses import dataclass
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
    from_fallback: bool = False


@dataclass
class ToolEntry:
    """工具注册条目"""
    name: str
    handler: Callable
    fallback: Optional[Callable] = None
    description: str = ""
    max_retries: int = 3


class ToolRouter:
    """工具路由器 - 统一管理工具注册和调用"""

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
        """执行工具调用（含重试 + 降级）"""
        start_time = time.time()

        if tool_name not in self._tools:
            self._metrics.increment("tool_error_total", tool=tool_name, reason="not_found")
            return ToolResult(
                success=False,
                error=f"工具 '{tool_name}' 不存在。可用工具: {list(self._tools.keys())}",
                elapsed_ms=(time.time() - start_time) * 1000,
            )

        entry = self._tools[tool_name]
        self._metrics.increment("tool_call_total", tool=tool_name)

        last_error = None
        for attempt in range(1, entry.max_retries + 1):
            try:
                result = entry.handler(**kwargs)
                if asyncio.iscoroutine(result):
                    result = await result
                elapsed = (time.time() - start_time) * 1000
                logger.info(f"✅ 工具 {tool_name} 调用成功 ({elapsed:.0f}ms)")
                return ToolResult(success=True, data=result, elapsed_ms=elapsed)
            except Exception as e:
                last_error = str(e)
                self._metrics.increment("tool_error_total", tool=tool_name, reason=str(e)[:50])
                if attempt < entry.max_retries:
                    delay = min(
                        self._rules.retry.base_delay_sec * (2 ** (attempt - 1)),
                        self._rules.retry.max_delay_sec,
                    )
                    logger.warning(f"⚠️ 工具 {tool_name} 第{attempt}次失败: {last_error}，{delay}s 后重试")
                    await asyncio.sleep(delay)
                else:
                    logger.error(f"❌ 工具 {tool_name} 重试均失败: {last_error}")

        if entry.fallback:
            logger.info(f"🔄 工具 {tool_name} 启用降级方案")
            try:
                result = entry.fallback(**kwargs)
                if asyncio.iscoroutine(result):
                    result = await result
                elapsed = (time.time() - start_time) * 1000
                return ToolResult(success=True, data=result, elapsed_ms=elapsed, from_fallback=True)
            except Exception as e:
                logger.error(f"❌ 降级也失败: {e}")

        return ToolResult(
            success=False,
            error=last_error or "未知错误",
            elapsed_ms=(time.time() - start_time) * 1000,
        )


# ============================================================
# 景点数据库 - 15+ 热门旅游城市
# ============================================================

ATTRACTIONS_DB = {
    "杭州": [
        {"name": "西湖", "type": "自然风光", "ticket": 0, "duration": "3h"},
        {"name": "灵隐寺", "type": "人文古迹", "ticket": 75, "duration": "2h"},
        {"name": "宋城", "type": "主题公园", "ticket": 310, "duration": "4h"},
        {"name": "河坊街", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "西溪湿地", "type": "自然风光", "ticket": 80, "duration": "3h"},
        {"name": "千岛湖", "type": "自然风光", "ticket": 150, "duration": "5h"},
    ],
    "北京": [
        {"name": "故宫", "type": "人文古迹", "ticket": 60, "duration": "4h"},
        {"name": "长城（八达岭）", "type": "自然风光", "ticket": 40, "duration": "5h"},
        {"name": "南锣鼓巷", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "颐和园", "type": "人文古迹", "ticket": 30, "duration": "3h"},
        {"name": "天坛", "type": "人文古迹", "ticket": 15, "duration": "2h"},
        {"name": "环球影城", "type": "主题公园", "ticket": 528, "duration": "8h"},
    ],
    "上海": [
        {"name": "外滩", "type": "城市景观", "ticket": 0, "duration": "2h"},
        {"name": "迪士尼", "type": "主题公园", "ticket": 475, "duration": "8h"},
        {"name": "城隍庙", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "东方明珠", "type": "城市景观", "ticket": 199, "duration": "2h"},
        {"name": "南京路步行街", "type": "购物休闲", "ticket": 0, "duration": "2h"},
        {"name": "朱家角古镇", "type": "人文古迹", "ticket": 0, "duration": "4h"},
    ],
    "成都": [
        {"name": "宽窄巷子", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "大熊猫基地", "type": "自然风光", "ticket": 55, "duration": "3h"},
        {"name": "锦里", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "武侯祠", "type": "人文古迹", "ticket": 50, "duration": "2h"},
        {"name": "都江堰", "type": "人文古迹", "ticket": 80, "duration": "4h"},
        {"name": "春熙路", "type": "购物休闲", "ticket": 0, "duration": "2h"},
    ],
    "重庆": [
        {"name": "洪崖洞", "type": "城市景观", "ticket": 0, "duration": "2h"},
        {"name": "磁器口", "type": "美食街", "ticket": 0, "duration": "3h"},
        {"name": "武隆天坑", "type": "自然风光", "ticket": 135, "duration": "6h"},
        {"name": "长江索道", "type": "城市景观", "ticket": 20, "duration": "1h"},
        {"name": "李子坝轻轨穿楼", "type": "城市景观", "ticket": 0, "duration": "1h"},
        {"name": "大足石刻", "type": "人文古迹", "ticket": 115, "duration": "5h"},
    ],
    "西安": [
        {"name": "兵马俑", "type": "人文古迹", "ticket": 120, "duration": "4h"},
        {"name": "华清宫", "type": "人文古迹", "ticket": 120, "duration": "3h"},
        {"name": "回民街", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "大雁塔", "type": "人文古迹", "ticket": 40, "duration": "2h"},
        {"name": "城墙骑行", "type": "人文古迹", "ticket": 54, "duration": "2h"},
        {"name": "华山", "type": "自然风光", "ticket": 160, "duration": "8h"},
    ],
    "南京": [
        {"name": "中山陵", "type": "人文古迹", "ticket": 0, "duration": "3h"},
        {"name": "夫子庙", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "总统府", "type": "人文古迹", "ticket": 35, "duration": "2h"},
        {"name": "玄武湖", "type": "自然风光", "ticket": 0, "duration": "2h"},
        {"name": "南京博物院", "type": "人文古迹", "ticket": 0, "duration": "3h"},
        {"name": "牛首山", "type": "人文古迹", "ticket": 99, "duration": "4h"},
    ],
    "厦门": [
        {"name": "鼓浪屿", "type": "自然风光", "ticket": 35, "duration": "5h"},
        {"name": "曾厝垵", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "南普陀寺", "type": "人文古迹", "ticket": 0, "duration": "2h"},
        {"name": "厦门大学", "type": "人文古迹", "ticket": 0, "duration": "2h"},
        {"name": "环岛路骑行", "type": "自然风光", "ticket": 0, "duration": "3h"},
        {"name": "集美学村", "type": "人文古迹", "ticket": 0, "duration": "3h"},
    ],
    "大理": [
        {"name": "大理古城", "type": "人文古迹", "ticket": 0, "duration": "3h"},
        {"name": "洱海骑行", "type": "自然风光", "ticket": 0, "duration": "6h"},
        {"name": "苍山", "type": "自然风光", "ticket": 40, "duration": "5h"},
        {"name": "双廊古镇", "type": "自然风光", "ticket": 0, "duration": "3h"},
        {"name": "崇圣寺三塔", "type": "人文古迹", "ticket": 75, "duration": "2h"},
        {"name": "喜洲古镇", "type": "人文古迹", "ticket": 0, "duration": "2h"},
    ],
    "丽江": [
        {"name": "丽江古城", "type": "人文古迹", "ticket": 50, "duration": "3h"},
        {"name": "玉龙雪山", "type": "自然风光", "ticket": 180, "duration": "6h"},
        {"name": "蓝月谷", "type": "自然风光", "ticket": 0, "duration": "2h"},
        {"name": "束河古镇", "type": "人文古迹", "ticket": 0, "duration": "2h"},
        {"name": "泸沽湖", "type": "自然风光", "ticket": 70, "duration": "8h"},
        {"name": "黑龙潭公园", "type": "自然风光", "ticket": 0, "duration": "2h"},
    ],
    "长沙": [
        {"name": "橘子洲", "type": "人文古迹", "ticket": 0, "duration": "3h"},
        {"name": "太平老街", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "岳麓山", "type": "自然风光", "ticket": 0, "duration": "3h"},
        {"name": "湖南省博物馆", "type": "人文古迹", "ticket": 0, "duration": "3h"},
        {"name": "坡子街", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "世界之窗", "type": "主题公园", "ticket": 200, "duration": "5h"},
    ],
    "武汉": [
        {"name": "黄鹤楼", "type": "人文古迹", "ticket": 70, "duration": "2h"},
        {"name": "户部巷", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "东湖绿道", "type": "自然风光", "ticket": 0, "duration": "3h"},
        {"name": "武汉大学", "type": "人文古迹", "ticket": 0, "duration": "2h"},
        {"name": "江汉路步行街", "type": "购物休闲", "ticket": 0, "duration": "2h"},
        {"name": "归元寺", "type": "人文古迹", "ticket": 20, "duration": "1h"},
    ],
    "广州": [
        {"name": "广州塔", "type": "城市景观", "ticket": 150, "duration": "2h"},
        {"name": "沙面", "type": "人文古迹", "ticket": 0, "duration": "2h"},
        {"name": "北京路步行街", "type": "购物休闲", "ticket": 0, "duration": "2h"},
        {"name": "陈家祠", "type": "人文古迹", "ticket": 10, "duration": "2h"},
        {"name": "上下九步行街", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "长隆野生动物世界", "type": "主题公园", "ticket": 350, "duration": "6h"},
    ],
    "深圳": [
        {"name": "世界之窗", "type": "主题公园", "ticket": 220, "duration": "5h"},
        {"name": "东部华侨城", "type": "主题公园", "ticket": 180, "duration": "6h"},
        {"name": "大梅沙海滨", "type": "自然风光", "ticket": 0, "duration": "3h"},
        {"name": "莲花山公园", "type": "自然风光", "ticket": 0, "duration": "2h"},
        {"name": "南头古城", "type": "人文古迹", "ticket": 0, "duration": "2h"},
        {"name": "华侨城创意文化园", "type": "人文古迹", "ticket": 0, "duration": "2h"},
    ],
    "苏州": [
        {"name": "拙政园", "type": "人文古迹", "ticket": 70, "duration": "2h"},
        {"name": "虎丘", "type": "人文古迹", "ticket": 60, "duration": "2h"},
        {"name": "周庄古镇", "type": "人文古迹", "ticket": 100, "duration": "4h"},
        {"name": "平江路", "type": "美食街", "ticket": 0, "duration": "2h"},
        {"name": "金鸡湖", "type": "自然风光", "ticket": 0, "duration": "2h"},
        {"name": "留园", "type": "人文古迹", "ticket": 55, "duration": "2h"},
    ],
}


def _query_attractions(city: str) -> List[Dict]:
    """内置景点查询工具"""
    result = ATTRACTIONS_DB.get(city)
    if result:
        return result
    # 模糊匹配：检查城市名是否是子串
    for key, val in ATTRACTIONS_DB.items():
        if city in key or key in city:
            return val
    return [{"name": "暂无数据", "type": "-", "ticket": 0, "duration": "-"}]


def _fallback_attractions(city: str) -> List[Dict]:
    """景点查询降级"""
    return [
        {"name": "当地知名景点", "type": "推荐", "ticket": "以实际为准", "duration": "2-3h"},
        {"name": "当地美食街", "type": "美食", "ticket": "以实际为准", "duration": "1-2h"},
    ]


# ============================================================
# 天气查询工具
# ============================================================

def _city_hash_seed(city: str) -> int:
    """根据城市名生成确定性哈希种子"""
    return int(hashlib.md5(city.encode('utf-8')).hexdigest(), 16) % 1000


def _query_weather(city: str, date: str = "") -> Dict:
    """
    天气查询工具
    优先使用 OpenWeather API，不可用时使用 mock 数据
    """
    api_key = os.getenv("OPENWEATHER_API_KEY", "")
    if api_key and api_key != "your_openweather_api_key_here":
        return _query_weather_api(city, api_key, date)
    return _query_weather_mock(city, date)


def _query_weather_api(city: str, api_key: str, date: str = "") -> Dict:
    """调用 OpenWeather API 获取天气"""
    try:
        import urllib.request
        import urllib.parse
        url = (
            f"https://api.openweathermap.org/data/2.5/weather?"
            f"q={urllib.parse.quote(city)}&appid={api_key}&units=metric&lang=zh_cn"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "TravelAgent/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())

        return {
            "city": city,
            "date": date or "今日",
            "temperature": f"{data['main']['temp']:.0f}°C",
            "temperature_min": f"{data['main']['temp_min']:.0f}°C",
            "temperature_max": f"{data['main']['temp_max']:.0f}°C",
            "weather": data['weather'][0]['description'],
            "humidity": f"{data['main']['humidity']}%",
            "wind": f"{data['wind']['speed']}m/s",
            "source": "openweather_api",
        }
    except Exception as e:
        logger.warning(f"OpenWeather API 调用失败: {e}，降级为 mock")
        return _query_weather_mock(city, date)


def _query_weather_mock(city: str, date: str = "") -> Dict:
    """
    Mock 天气数据：基于城市哈希生成合理范围的天气
    确定性输出：同一城市同一天返回相同结果
    """
    seed = _city_hash_seed(city)
    if date:
        seed += hash(date) % 100

    # 根据城市大致纬度决定基础温度
    latitude_map = {
        "哈尔滨": 5, "长春": 8, "沈阳": 10, "北京": 12, "大连": 12,
        "西安": 14, "郑州": 14, "济南": 14, "青岛": 13,
        "南京": 16, "上海": 17, "成都": 16, "重庆": 17, "武汉": 16,
        "杭州": 17, "长沙": 18, "广州": 22, "深圳": 23, "厦门": 21,
        "大理": 15, "丽江": 12, "苏州": 17, "昆明": 15, "三亚": 27,
    }
    base_temp = 16
    for key, temp in latitude_map.items():
        if key in city or city in key:
            base_temp = temp
            break

    # 基于 seed 生成波动
    temp_variation = (seed % 15) - 7  # -7 ~ +7
    avg_temp = base_temp + temp_variation
    temp_min = avg_temp - (3 + seed % 5)
    temp_max = avg_temp + (3 + seed % 4)

    weather_options = ["晴", "多云", "阴", "小雨", "晴转多云", "多云转晴", "晴间多云"]
    weather = weather_options[seed % len(weather_options)]

    humidity = 40 + (seed % 45)  # 40-84%
    wind_speed = 1 + (seed % 8)  # 1-8 m/s

    return {
        "city": city,
        "date": date or "近期",
        "temperature": f"{avg_temp}°C",
        "temperature_min": f"{temp_min}°C",
        "temperature_max": f"{temp_max}°C",
        "weather": weather,
        "humidity": f"{humidity}%",
        "wind": f"{wind_speed}m/s",
        "source": "mock",
    }


def _fallback_weather(city: str, date: str = "") -> Dict:
    """天气降级方案"""
    return {
        "city": city,
        "date": date or "近期",
        "temperature": "15-25°C",
        "weather": "天气多变，建议出行前关注天气预报",
        "humidity": "适中",
        "wind": "微风",
        "source": "fallback",
    }


# ============================================================
# 交通费用估算工具
# ============================================================

# 主要城市间高铁/飞机参考价格（单程，二等座/经济舱）
# 使用城市对作为 key，格式：f"{city1}-{city2}" 或 f"{city2}-{city1}"
_TRANSPORT_PRICES = {
    # 以北京为中心
    "北京-上海": {"train": 553, "flight": 800},
    "北京-杭州": {"train": 626, "flight": 850},
    "北京-成都": {"train": 778, "flight": 1100},
    "北京-重庆": {"train": 709, "flight": 1000},
    "北京-西安": {"train": 515, "flight": 750},
    "北京-南京": {"train": 495, "flight": 700},
    "北京-厦门": {"train": 750, "flight": 1000},
    "北京-广州": {"train": 862, "flight": 1200},
    "北京-深圳": {"train": 944, "flight": 1300},
    "北京-长沙": {"train": 649, "flight": 900},
    "北京-武汉": {"train": 520, "flight": 750},
    # 上海出发
    "上海-杭州": {"train": 73, "flight": 350},
    "上海-成都": {"train": 925, "flight": 1200},
    "上海-重庆": {"train": 780, "flight": 1100},
    "上海-西安": {"train": 670, "flight": 950},
    "上海-南京": {"train": 135, "flight": 400},
    "上海-厦门": {"train": 400, "flight": 700},
    "上海-广州": {"train": 793, "flight": 1000},
    "上海-深圳": {"train": 600, "flight": 900},
    "上海-长沙": {"train": 480, "flight": 700},
    "上海-武汉": {"train": 400, "flight": 650},
    # 广州/深圳出发
    "广州-深圳": {"train": 75, "flight": 350},
    "广州-成都": {"train": 660, "flight": 900},
    "广州-重庆": {"train": 590, "flight": 850},
    "广州-长沙": {"train": 314, "flight": 550},
    "广州-武汉": {"train": 463, "flight": 650},
    "广州-厦门": {"train": 350, "flight": 600},
    "深圳-成都": {"train": 700, "flight": 950},
    "深圳-重庆": {"train": 620, "flight": 880},
    # 成都/重庆出发
    "成都-重庆": {"train": 155, "flight": 450},
    "成都-西安": {"train": 263, "flight": 550},
    "成都-大理": {"train": 300, "flight": 600},
    "成都-丽江": {"train": 350, "flight": 650},
    "重庆-西安": {"train": 280, "flight": 550},
    # 其他
    "杭州-南京": {"train": 117, "flight": 400},
    "杭州-苏州": {"train": 40, "flight": 350},
    "杭州-厦门": {"train": 350, "flight": 600},
    "南京-武汉": {"train": 250, "flight": 500},
    "长沙-武汉": {"train": 165, "flight": 400},
    "大理-丽江": {"train": 60, "flight": 350},
}


def _estimate_transport(from_city: str, to_city: str) -> Dict:
    """
    估算交通费用
    根据出发地和目的地给出高铁/飞机参考价格
    """
    if from_city == to_city:
        return {
            "from": from_city,
            "to": to_city,
            "train": {"price_range": "市内交通约50-150元/天", "duration": "-"},
            "flight": None,
            "recommendation": "同城出行，建议使用市内交通",
        }

    # 查找价格表
    key1 = f"{from_city}-{to_city}"
    key2 = f"{to_city}-{from_city}"
    prices = _TRANSPORT_PRICES.get(key1) or _TRANSPORT_PRICES.get(key2)

    if prices:
        train_price = prices["train"]
        flight_price = prices["flight"]
        # 往返翻倍
        return {
            "from": from_city,
            "to": to_city,
            "train": {
                "price_one_way": train_price,
                "price_range": f"¥{train_price * 2 - 50} ~ ¥{train_price * 2 + 50}",
                "duration": "高铁约3-8小时",
            },
            "flight": {
                "price_one_way": flight_price,
                "price_range": f"¥{flight_price * 2 - 200} ~ ¥{flight_price * 2 + 200}",
                "duration": "飞行约1.5-3小时",
            },
            "recommendation": f"高铁往返约¥{train_price * 2}，飞机往返约¥{flight_price * 2}",
        }

    # 基于距离估算（fallback）
    return _estimate_transport_fallback(from_city, to_city)


def _estimate_transport_fallback(from_city: str, to_city: str) -> Dict:
    """交通估算降级方案：基于城市名哈希粗略估算"""
    seed = abs(hash(from_city + to_city)) % 1000
    # 估算高铁价格：200-1000
    train_base = 200 + (seed % 800)
    flight_base = train_base + 200 + (seed % 300)

    return {
        "from": from_city,
        "to": to_city,
        "train": {
            "price_one_way": train_base,
            "price_range": f"¥{train_base * 2 - 100} ~ ¥{train_base * 2 + 100}",
            "duration": "高铁约3-10小时（预估）",
        },
        "flight": {
            "price_one_way": flight_base,
            "price_range": f"¥{flight_base * 2 - 300} ~ ¥{flight_base * 2 + 300}",
            "duration": "飞行约1.5-3小时（预估）",
        },
        "recommendation": f"预估高铁往返约¥{train_base * 2}，飞机往返约¥{flight_base * 2}（仅供参考）",
    }


def _fallback_transport(from_city: str, to_city: str) -> Dict:
    """交通估算降级"""
    return {
        "from": from_city,
        "to": to_city,
        "train": {"price_range": "¥300 ~ ¥1600（往返）", "duration": "参考实际车次"},
        "flight": {"price_range": "¥500 ~ ¥2600（往返）", "duration": "参考实际航班"},
        "recommendation": "建议查询12306或航空公司获取实时价格",
    }


# ============================================================
# 住宿估算工具
# ============================================================

# 城市等级与住宿参考价格（元/晚）
_ACCOMMODATION_TIERS = {
    "tier1": {  # 一线城市
        "cities": ["北京", "上海", "广州", "深圳"],
        "budget": {"name": "经济型", "range": "200-350", "avg": 280},
        "comfort": {"name": "舒适型", "range": "350-600", "avg": 480},
        "luxury": {"name": "豪华型", "range": "600-1500", "avg": 1000},
    },
    "tier2": {  # 新一线/热门旅游城市
        "cities": ["杭州", "成都", "重庆", "西安", "南京", "厦门", "长沙", "武汉", "苏州"],
        "budget": {"name": "经济型", "range": "150-280", "avg": 220},
        "comfort": {"name": "舒适型", "range": "280-500", "avg": 380},
        "luxury": {"name": "豪华型", "range": "500-1200", "avg": 800},
    },
    "tier3": {  # 旅游特色城市
        "cities": ["大理", "丽江", "三亚"],
        "budget": {"name": "经济型/民宿", "range": "100-250", "avg": 180},
        "comfort": {"name": "特色客栈", "range": "250-500", "avg": 380},
        "luxury": {"name": "精品度假酒店", "range": "500-2000", "avg": 1200},
    },
}


def _get_city_tier(city: str) -> str:
    """判断城市等级"""
    for tier, info in _ACCOMMODATION_TIERS.items():
        for c in info["cities"]:
            if c in city or city in c:
                return tier
    return "tier2"  # 默认二线


def _estimate_accommodation(city: str, budget_level: str = "comfort", nights: int = 2) -> Dict:
    """
    住宿估算工具
    根据城市等级和预算级别给出住宿建议
    budget_level: budget / comfort / luxury
    """
    tier = _get_city_tier(city)
    tier_data = _ACCOMMODATION_TIERS[tier]

    level = budget_level if budget_level in ("budget", "comfort", "luxury") else "comfort"
    level_data = tier_data[level]

    avg_price = level_data["avg"]
    total = avg_price * nights

    return {
        "city": city,
        "city_tier": tier,
        "budget_level": level,
        "hotel_type": level_data["name"],
        "price_per_night": f"¥{level_data['range']}",
        "avg_price_per_night": avg_price,
        "nights": nights,
        "total_estimated": total,
        "total_range": f"¥{int(avg_price * 0.7 * nights)} ~ ¥{int(avg_price * 1.5 * nights)}",
        "tips": [
            f"建议提前预订{level_data['name']}酒店",
            "节假日价格可能上浮30%-100%",
            "可考虑民宿/青旅降低住宿成本",
        ],
    }


def _fallback_accommodation(city: str, budget_level: str = "comfort", nights: int = 2) -> Dict:
    """住宿估算降级"""
    return {
        "city": city,
        "hotel_type": "参考当地酒店平台",
        "price_per_night": "¥200-500",
        "nights": nights,
        "total_estimated": 200 * nights,
        "tips": ["建议在携程/美团等平台查询实时价格"],
    }


# ============================================================
# 预算规则引擎
# ============================================================

def check_budget_rules(proposal: dict, budget: float) -> dict:
    """根据 YAML 配置的规则校验预算"""
    rules = get_rules()
    total = sum(proposal.get("costs", {}).values())

    if budget < rules.budget.minimum_amount:
        return {
            "valid": False,
            "reason": f"预算过低（{budget}元），最低要求 {rules.budget.minimum_amount} 元",
        }

    transport = proposal.get("costs", {}).get("transport", 0)
    if total > 0 and transport / total > rules.budget.transport_ratio_limit:
        return {
            "valid": False,
            "reason": f"交通费占比 {transport/total:.0%}，超过上限 {rules.budget.transport_ratio_limit:.0%}",
        }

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


# ============================================================
# 创建默认路由器
# ============================================================

def create_default_router() -> ToolRouter:
    """创建默认的工具路由器，注册所有工具"""
    router = ToolRouter()

    router.register(
        name="query_attractions",
        handler=_query_attractions,
        fallback=_fallback_attractions,
        description="查询目的地热门景点（覆盖15+城市）",
    )

    router.register(
        name="query_weather",
        handler=_query_weather,
        fallback=_fallback_weather,
        description="查询目的地天气信息（支持真实API和mock降级）",
    )

    router.register(
        name="estimate_transport",
        handler=_estimate_transport,
        fallback=_fallback_transport,
        description="估算出发地到目的地的交通费用",
    )

    router.register(
        name="estimate_accommodation",
        handler=_estimate_accommodation,
        fallback=_fallback_accommodation,
        description="估算目的地住宿费用（按城市等级和预算级别）",
    )

    router.register(
        name="check_budget",
        handler=check_budget_rules,
        description="根据规则校验预算是否合理",
    )

    return router
