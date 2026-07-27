"""
Simple Client - 单次调用示例
演示如何使用 Agent 进行单次对话
"""

import os
import json
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

PROJECT_DIR = Path(__file__).parent
CONFIG_FILE = PROJECT_DIR / "servers_config.json"
PROMPT_FILE = PROJECT_DIR / "agent_prompts.txt"

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
MODEL_NAME = os.getenv("MODEL", "qwen-plus")


async def simple_query(question: str) -> str:
    """
    单次查询示例：向 Agent 发送一个问题并获取回答。
    
    :param question: 用户问题
    :return: AI 回复内容
    """
    # 加载配置
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        servers_cfg = json.load(f)

    # 加载提示词
    prompt_file = PROJECT_DIR / "agent_prompts.txt"
    prompt = prompt_file.read_text(encoding="utf-8") if prompt_file.exists() else "你是智能助手，请用中文回复。"

    # 连接 MCP 并获取工具（去掉外层 mcpServers 包装）
    mcp_servers = servers_cfg.get("mcpServers", servers_cfg)
    mcp_client = MultiServerMCPClient(mcp_servers)
    tools = await mcp_client.get_tools()

    # 初始化模型和 Agent
    model = ChatTongyi(
        model=MODEL_NAME,
        streaming=False,
        dashscope_api_key=DASHSCOPE_API_KEY if DASHSCOPE_API_KEY != "your_dashscope_api_key_here" else None,
    )

    checkpointer = MemorySaver()
    agent = create_react_agent(
        model=model,
        tools=tools,
        prompt=prompt,
        checkpointer=checkpointer,
    )

    # 发送消息
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=question)]},
        config={"configurable": {"thread_id": "simple-query"}},
    )

    # 清理
    await mcp_client.cleanup()

    return result["messages"][-1].content


async def main():
    """主函数"""
    print("🚀 智能出行 Agent - 单次调用示例")
    print("─" * 40)

    # 示例问题
    question = "北京今天天气怎么样？帮我查一下。"
    print(f"\n🧑 问题: {question}")

    answer = await simple_query(question)
    print(f"\n🤖 回答: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
