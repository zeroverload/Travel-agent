"""
应用配置
集中管理所有配置项，支持环境变量覆盖。
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# 项目根目录
PROJECT_DIR = Path(__file__).parent.parent

# ============================================================
# LLM 配置
# ============================================================
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "dashscope")
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = os.getenv("MODEL", "qwen-plus")
MODEL_TEMPERATURE = float(os.getenv("MODEL_TEMPERATURE", "0.7"))
MODEL_MAX_TOKENS = int(os.getenv("MODEL_MAX_TOKENS", "2000"))

# ============================================================
# Redis 配置（可选）
# ============================================================
REDIS_URL = os.getenv("REDIS_URL", "")
REDIS_TTL_HOURS = int(os.getenv("REDIS_TTL_HOURS", "24"))

# ============================================================
# 服务配置
# ============================================================
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

# ============================================================
# 微信小程序配置（可选：用于登录 openid 与内容安全审核）
# 未配置时：登录接口返回 500 提示；内容审核自动放行（开发态）
# ============================================================
WECHAT_APPID = os.getenv("WECHAT_APPID", "")
WECHAT_SECRET = os.getenv("WECHAT_SECRET", "")
WECHAT_MSGSEC_ENABLED = os.getenv("WECHAT_MSGSEC_ENABLED", "true").lower() == "true"

# ============================================================
# 文件路径
# ============================================================
CONFIG_FILE = PROJECT_DIR / "config" / "business_rules.yaml"
PROMPT_FILE = PROJECT_DIR / "agent_prompts.txt"
STATIC_DIR = PROJECT_DIR / "static"
OUTPUT_DIR = PROJECT_DIR / "output"

# 确保目录存在
OUTPUT_DIR.mkdir(exist_ok=True)
