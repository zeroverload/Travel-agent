"""
CLI Client - 命令行交互式客户端
提供终端内的聊天交互体验
"""

import os
import json
import asyncio
from pathlib import Path

from dotenv import load_dotenv

# LangChain / LangGraph
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_mcp_adapters.client import MultiServerMCPClient

# 加载环境变量
load_dotenv()

PROJECT_DIR = Path(__file__).parent
CONFIG_FILE = PROJECT_DIR / "servers_config.json"
PROMPT_FILE = PROJECT_DIR / "agent_prompts.txt"

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
MODEL_NAME = os.getenv("MODEL", "qwen-plus")


def load_config() -> dict:
    """加载 MCP 服务器配置"""
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def load_prompt() -> str:
    """加载 Agent 提示词"""
    if PROMPT_FILE.exists():
        return PROMPT_FILE.read_text(encoding="utf-8")
    return "你是一个智能出行助手。请用中文回复用户。"


async def run_chat_loop() -> None:
    """启动 MCP-Agent 聊天循环"""

    print("=" * 60)
    print("🚀 智能出行 Agent 助手 (CLI)")
    print("=" * 60)
    print()

    # 1. 检查 API Key
    if not DASHSCOPE_API_KEY or DASHSCOPE_API_KEY == "your_dashscope_api_key_here":
        print("⚠️  警告: DASHSCOPE_API_KEY 未配置！")
        print("   请在 .env 文件中设置你的通义千问 API Key")
        print("   获取地址: https://dashscope.console.aliyun.com/")
        print()

    # 2. 加载配置
    print("📋 加载 MCP 服务器配置...")
    servers_cfg = load_config()
    server_names = list(servers_cfg.get("mcpServers", {}).keys())
    print(f"   已配置 {len(server_names)} 个 MCP 服务器: {server_names}")

    # 3. 连接 MCP 服务器并获取工具
    # MultiServerMCPClient 需要的是 {"server_name": {...}} 格式，去掉外层 mcpServers 包装
    mcp_servers = servers_cfg.get("mcpServers", servers_cfg)
    print("🔌 正在连接 MCP 服务器...")
    mcp_client = MultiServerMCPClient(mcp_servers)
    tools = await mcp_client.get_tools()
    tool_names = [t.name for t in tools]
    print(f"🛠️  已加载 {len(tools)} 个工具: {tool_names}")

    # 4. 初始化大语言模型
    print(f"🤖 初始化模型: {MODEL_NAME}")
    model = ChatTongyi(
        model=MODEL_NAME,
        streaming=False,
        dashscope_api_key=DASHSCOPE_API_KEY if DASHSCOPE_API_KEY != "your_dashscope_api_key_here" else None,
    )

    # 5. 加载提示词
    prompt = load_prompt()

    # 6. 构造 Agent（带记忆）
    checkpointer = MemorySaver()
    agent = create_react_agent(
        model=model,
        tools=tools,
        prompt=prompt,
        checkpointer=checkpointer,
    )

    print()
    print("✅ 初始化完成！开始对话吧~")
    print("─" * 60)
    print("💡 输入 'quit' 或 'exit' 退出")
    print("💡 输入 'tools' 查看可用工具")
    print("─" * 60)

    # 7. 聊天循环
    thread_id = "cli-session-1"

    try:
        while True:
            try:
                user_input = input("\n🧑 你: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n\n👋 再见！")
                break

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit", "q"):
                print("\n👋 再见！")
                break

            if user_input.lower() == "tools":
                print(f"\n🛠️  可用工具 ({len(tools)} 个):")
                for t in tools:
                    desc = (t.description or "无描述")[:60]
                    print(f"   • {t.name}: {desc}...")
                continue

            # 调用 Agent
            try:
                print("\n🤖 AI 思考中...")
                result = await agent.ainvoke(
                    {"messages": [HumanMessage(content=user_input)]},
                    config={"configurable": {"thread_id": thread_id}},
                )

                # 提取回复
                ai_message = result["messages"][-1]
                response = ai_message.content if hasattr(ai_message, "content") else str(ai_message)
                print(f"\n🤖 AI: {response}")

            except Exception as e:
                print(f"\n❌ 处理出错: {str(e)}")

    finally:
        # 8. 清理资源
        await mcp_client.cleanup()
        print("🔌 MCP 连接已关闭")


def main():
    """主入口"""
    asyncio.run(run_chat_loop())


if __name__ == "__main__":
    main()
