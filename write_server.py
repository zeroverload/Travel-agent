"""
Write MCP Server - 文件写入 MCP 服务器
提供文件写入和读取功能
"""

import os
from datetime import datetime
from mcp.server.fastmcp import FastMCP

# 初始化 MCP 服务器
mcp = FastMCP("WriteServer")

# 默认输出目录
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def ensure_output_dir():
    """确保输出目录存在"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)


@mcp.tool()
async def write_file(filename: str, content: str) -> str:
    """
    将指定内容写入本地文件。文件保存在 output/ 目录下。
    
    :param filename: 文件名（如 "travel_plan.txt"、"notes.md"）
    :param content: 要写入的文件内容
    :return: 写入结果信息
    """
    try:
        ensure_output_dir()

        # 如果文件名包含路径分隔符，则使用相对于 output 目录的路径
        filepath = os.path.join(OUTPUT_DIR, filename)

        # 确保子目录存在
        subdir = os.path.dirname(filepath)
        if subdir != OUTPUT_DIR:
            os.makedirs(subdir, exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        file_size = os.path.getsize(filepath)
        return f"✅ 文件写入成功！\n📄 路径: {filepath}\n📦 大小: {file_size} 字节"

    except Exception as e:
        return f"❌ 文件写入失败: {str(e)}"


@mcp.tool()
async def read_file(filename: str) -> str:
    """
    读取 output/ 目录下的指定文件内容。
    
    :param filename: 文件名
    :return: 文件内容
    """
    try:
        filepath = os.path.join(OUTPUT_DIR, filename)

        if not os.path.exists(filepath):
            return f"❌ 文件不存在: {filepath}"

        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()

        return f"📄 文件: {filename}\n{'='*40}\n{content}"

    except Exception as e:
        return f"❌ 文件读取失败: {str(e)}"


@mcp.tool()
async def list_files() -> str:
    """
    列出 output/ 目录下的所有文件。
    
    :return: 文件列表
    """
    try:
        ensure_output_dir()

        files = []
        for root, dirs, filenames in os.walk(OUTPUT_DIR):
            for fname in filenames:
                rel_path = os.path.relpath(os.path.join(root, fname), OUTPUT_DIR)
                size = os.path.getsize(os.path.join(root, fname))
                files.append(f"  📄 {rel_path} ({size} bytes)")

        if not files:
            return "📂 output/ 目录为空，暂无文件。"

        return f"📂 output/ 目录文件列表:\n{'─'*30}\n" + "\n".join(files)

    except Exception as e:
        return f"❌ 列出文件失败: {str(e)}"


@mcp.tool()
async def append_file(filename: str, content: str) -> str:
    """
    向指定文件追加内容。如果文件不存在则创建。
    
    :param filename: 文件名
    :param content: 要追加的内容
    :return: 操作结果
    """
    try:
        ensure_output_dir()
        filepath = os.path.join(OUTPUT_DIR, filename)

        with open(filepath, "a", encoding="utf-8") as f:
            f.write(content)

        return f"✅ 内容已追加到文件: {filepath}"

    except Exception as e:
        return f"❌ 追加文件失败: {str(e)}"


if __name__ == "__main__":
    mcp.run(transport='stdio')
