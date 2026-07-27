"""
API Server - FastAPI 后端服务
提供 HTTP API 接口，供前端调用
"""

import os
import json
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field

# LangChain / LangGraph
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_mcp_adapters.client import MultiServerMCPClient

# DashScope OpenAI 兼容接口地址
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# ============================================================
# 全局配置
# ============================================================

load_dotenv()

PROJECT_DIR = Path(__file__).parent
CONFIG_FILE = PROJECT_DIR / "servers_config.json"
PROMPT_FILE = PROJECT_DIR / "agent_prompts.txt"

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
MODEL_NAME = os.getenv("MODEL", "qwen-plus")

# 全局变量
mcp_client: MultiServerMCPClient = None
agent = None
cached_tools: list = []  # 缓存已加载的工具列表


class Configuration:
    """加载服务器配置"""

    @staticmethod
    def load_servers() -> dict:
        if not CONFIG_FILE.exists():
            raise FileNotFoundError(f"配置文件不存在: {CONFIG_FILE}")
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def load_prompt() -> str:
        if PROMPT_FILE.exists():
            return PROMPT_FILE.read_text(encoding="utf-8")
        return "你是一个智能出行助手，可以查询天气、保存文件和使用地图服务。请用中文回复。"


# ============================================================
# FastAPI 生命周期管理
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动/关闭时的资源管理"""
    global mcp_client, agent

    print("🚀 正在启动智能出行 Agent 服务...")

    # 1. 加载提示词
    prompt = Configuration.load_prompt()
    print(f"📝 提示词加载完成 ({len(prompt)} 字符)")

    # 2. 初始化大语言模型
    if not DASHSCOPE_API_KEY or DASHSCOPE_API_KEY == "your_dashscope_api_key_here":
        print("⚠️  警告: DASHSCOPE_API_KEY 未配置！请在 .env 文件中设置。")
    else:
        print(f"🤖 使用模型: {MODEL_NAME}")

    model = ChatOpenAI(
        model=MODEL_NAME,
        openai_api_key=DASHSCOPE_API_KEY if DASHSCOPE_API_KEY != "your_dashscope_api_key_here" else "EMPTY",
        openai_api_base=DASHSCOPE_BASE_URL,
        streaming=False,
    )

    # 3. 连接 MCP 服务器并获取工具（带容错）
    servers_cfg = Configuration.load_servers()
    # MultiServerMCPClient 需要的是 {"server_name": {...}} 格式，去掉外层 mcpServers 包装
    mcp_servers = servers_cfg.get("mcpServers", servers_cfg)
    print("🔌 正在连接 MCP 服务器...")

    # 分离本地 STDIO 服务器和远程 SSE 服务器
    stdio_servers = {k: v for k, v in mcp_servers.items() if v.get("transport") == "stdio"}
    remote_servers = {k: v for k, v in mcp_servers.items() if v.get("transport") != "stdio"}

    # 先连接本地服务器（稳定可靠）
    tools = []
    if stdio_servers:
        print(f"   连接本地服务器: {list(stdio_servers.keys())}")
        mcp_client = MultiServerMCPClient(stdio_servers)
        tools = await mcp_client.get_tools()
        print(f"   ✅ 本地工具: {[t.name for t in tools]}")

    # 再尝试连接远程服务器（可能不可达，跳过失败）
    if remote_servers:
        for name, cfg in remote_servers.items():
            try:
                print(f"   尝试连接远程服务器 {name}...")
                remote_client = MultiServerMCPClient({name: cfg})
                remote_tools = await remote_client.get_tools()
                tools.extend(remote_tools)
                print(f"   ✅ {name}: 加载 {[t.name for t in remote_tools]}")
            except Exception as e:
                print(f"   ⚠️  {name} 连接失败，已跳过: {str(e)[:60]}")

    if tools:
        tool_names = [t.name for t in tools]
        print(f"🛠️  共加载 {len(tools)} 个工具: {tool_names}")
    else:
        print("⚠️  警告: 未加载到任何工具，Agent 将只能进行普通对话")

    # 4. 创建 ReAct Agent（带记忆）
    checkpointer = MemorySaver()
    agent = create_react_agent(
        model=model,
        tools=tools,
        prompt=prompt,
        checkpointer=checkpointer,
    )
    print("✅ Agent 初始化完成！")
    print("─" * 50)

    yield  # 应用运行中

    # 5. 清理资源
    print("🛑 正在关闭服务...")
    # langchain-mcp-adapters 0.1.0+ 无需显式清理
    print("👋 服务已关闭")


# ============================================================
# FastAPI 应用
# ============================================================

app = FastAPI(
    title="智能出行 Agent API",
    description="基于 MCP + LangGraph 的智能出行助手 API 服务",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 配置（允许前端跨域访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 请求/响应模型
# ============================================================

class ChatRequest(BaseModel):
    message: str = Field(..., description="用户消息内容")
    thread_id: str = Field(default="default", description="会话ID，用于多轮对话")


class ChatResponse(BaseModel):
    content: str = Field(..., description="AI 回复内容")
    thread_id: str = Field(..., description="会话ID")


class ToolInfo(BaseModel):
    name: str
    description: str


class HealthResponse(BaseModel):
    status: str
    tools_count: int
    model: str


# ============================================================
# API 路由
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def root():
    """首页 - 返回前端页面"""
    html_path = PROJECT_DIR / "static" / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return HTMLResponse(
        content="<h1>智能出行 Agent API</h1><p>请将前端文件放置在 static/ 目录下</p>",
        status_code=200,
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    tools = await mcp_client.get_tools() if mcp_client else []
    return HealthResponse(
        status="running",
        tools_count=len(tools),
        model=MODEL_NAME,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    聊天接口 - 接收用户消息，返回 AI 回复
    """
    if agent is None:
        raise HTTPException(status_code=503, detail="Agent 尚未初始化完成")

    if not request.message.strip():
        raise HTTPException(status_code=400, detail="消息内容不能为空")

    try:
        # 调用 Agent 处理消息
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=request.message)]},
            config={"configurable": {"thread_id": request.thread_id}},
        )

        # 提取最后一条 AI 消息
        ai_message = result["messages"][-1]
        content = ai_message.content if hasattr(ai_message, "content") else str(ai_message)

        return ChatResponse(content=content, thread_id=request.thread_id)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"处理消息时出错: {str(e)}")


@app.get("/tools", response_model=list[ToolInfo])
async def list_tools():
    """列出所有可用的 MCP 工具"""
    if mcp_client is None:
        raise HTTPException(status_code=503, detail="MCP 客户端尚未初始化")

    tools = await mcp_client.get_tools()
    return [
        ToolInfo(name=t.name, description=t.description or "无描述")
        for t in tools
    ]


# ============================================================
# 静态文件服务
# ============================================================

static_dir = PROJECT_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ============================================================
# 启动入口
# ============================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
