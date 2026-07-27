"""
Weather MCP Server - 天气查询 MCP 服务器
提供实时天气查询和季节建议功能
"""

import os
import asyncio
import httpx
from mcp.server.fastmcp import FastMCP

# 初始化 MCP 服务器
mcp = FastMCP("WeatherServer")

# OpenWeather API 配置
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
OPENWEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5/weather"


async def fetch_weather(city: str) -> dict:
    """
    从 OpenWeather API 获取指定城市的天气数据。

    :param city: 城市名称（英文）
    :return: 天气数据字典
    """
    if not OPENWEATHER_API_KEY or OPENWEATHER_API_KEY == "your_openweather_api_key_here":
        # 如果没有配置 API Key，返回模拟数据
        return _mock_weather_data(city)

    params = {
        "q": city,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric",
        "lang": "zh_cn"
    }

    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(OPENWEATHER_BASE_URL, params=params)
        response.raise_for_status()
        return response.json()


def _mock_weather_data(city: str) -> dict:
    """生成模拟天气数据（未配置 API Key 时使用）"""
    import random
    random.seed(hash(city) % 2**32)

    return {
        "name": city.capitalize(),
        "main": {
            "temp": round(random.uniform(5, 35), 1),
            "feels_like": round(random.uniform(3, 33), 1),
            "humidity": random.randint(30, 90),
            "pressure": random.randint(1000, 1030),
        },
        "weather": [
            {
                "description": random.choice(["晴", "多云", "阴", "小雨", "阵雨"]),
                "main": random.choice(["Clear", "Clouds", "Rain"])
            }
        ],
        "wind": {
            "speed": round(random.uniform(1, 15), 1)
        },
        "visibility": random.randint(5000, 10000),
    }


def format_weather(data: dict) -> str:
    """
    格式化天气数据为可读字符串。

    :param data: 天气数据字典
    :return: 格式化后的天气信息字符串
    """
    city_name = data.get("name", "Unknown")
    main = data.get("main", {})
    weather_list = data.get("weather", [{}])
    wind = data.get("wind", {})

    temp = main.get("temp", "N/A")
    feels_like = main.get("feels_like", "N/A")
    humidity = main.get("humidity", "N/A")
    pressure = main.get("pressure", "N/A")
    description = weather_list[0].get("description", "N/A") if weather_list else "N/A"
    wind_speed = wind.get("speed", "N/A")
    visibility = data.get("visibility", "N/A")

    result = f"""🏙️ 城市: {city_name}
🌡️ 温度: {temp}°C
🤗 体感温度: {feels_like}°C
🌤️ 天气: {description}
💧 湿度: {humidity}%
💨 风速: {wind_speed} m/s
👁️ 能见度: {visibility} m
📊 气压: {pressure} hPa"""

    return result


@mcp.tool()
async def query_weather(city: str) -> str:
    """
    输入指定城市的英文名称，返回今日天气查询结果。
    
    :param city: 城市名称（需使用英文），例如 "Beijing", "Shanghai", "Tokyo"
    :return: 格式化后的天气信息
    """
    try:
        data = await fetch_weather(city)
        return format_weather(data)
    except httpx.HTTPStatusError as e:
        return f"❌ 天气查询失败: HTTP {e.response.status_code}。请检查城市名称是否正确（需使用英文）。"
    except Exception as e:
        return f"❌ 天气查询失败: {str(e)}"


@mcp.tool()
async def get_weather_tips(season: str) -> str:
    """
    获取指定季节的天气贴士和出行建议。
    
    :param season: 季节名称 (spring, summer, autumn, winter)
    :return: 该季节的天气贴士
    """
    tips = {
        "spring": """🌸 春季天气贴士
━━━━━━━━━━━━━━━━
• 多风天气，注意防风保暖
• 花粉浓度较高，过敏人群注意防护
• 早晚温差大，建议携带外套
• 适合户外活动，注意防晒""",

        "summer": """☀️ 夏季天气贴士
━━━━━━━━━━━━━━━━
• 高温炎热，注意防暑降温
• 紫外线强烈，做好防晒措施
• 午后易有雷阵雨，出行带伞
• 多补充水分，避免长时间户外活动""",

        "autumn": """🍂 秋季天气贴士
━━━━━━━━━━━━━━━━
• 天气干燥，注意保湿补水
• 昼夜温差增大，适时增减衣物
• 秋高气爽，适合户外旅行
• 注意预防秋季过敏""",

        "winter": """❄️ 冬季天气贴士
━━━━━━━━━━━━━━━━
• 气温低，注意防寒保暖
• 路面可能结冰，注意出行安全
• 空气干燥，注意室内保湿
• 雾霾天气较多，注意防护""",
    }

    season_lower = season.lower().strip()
    if season_lower in tips:
        return tips[season_lower]
    else:
        return f"❓ 未识别的季节: {season}。请输入 spring, summer, autumn 或 winter。"


if __name__ == "__main__":
    mcp.run(transport='stdio')
