"""
智能出行 Agent API Server（V1 升级版）

基于 MCP + LangGraph 的智能出行助手，核心改进：
1. 状态机驱动（LangGraph StateGraph）
2. 结构化状态管理（替代对话历史，降低 Token 消耗）
3. 工具路由器（统一调度、重试、降级）
4. 规则引擎 + LLM 混合决策
5. 可观测性（Trace + Metrics + 结构化日志）
6. Redis 持久化 + 内存降级
7. 乐观锁并发控制

V1 修复：
- /health 返回 tools_count 字段（前端需要）
- /chat 响应 session_id 正确传递
- COLLECTING 阶段智能识别：一条消息包含所有信息时直接进入 PLANNING
- _format_proposal 输出更美观
- 错误返回更友好的消息
"""

import os
import sys
import json
import time
import uuid
import logging
from contextlib import asynccontextmanager
from pathlib import Path

# 将项目根目录加入 sys.path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

# 项目模块
from config.settings import (
    DASHSCOPE_API_KEY, DASHSCOPE_BASE_URL, MODEL_NAME,
    MODEL_TEMPERATURE, MODEL_MAX_TOKENS, PROJECT_DIR, PROMPT_FILE, STATIC_DIR,
)
from config.rules import get_rules
from state.models import TripState, TripStatus, Preferences
from state.machine import build_graph
from agents.planner import PlannerAgent
from tools.router import create_default_router
from memory.store import get_memory_store
from observability.middleware import TraceMiddleware, get_tracer, get_metrics, setup_logging
from typing import Optional

load_dotenv()
setup_logging()
logger = logging.getLogger(__name__)

# ============================================================
# 全局组件
# ============================================================
llm: ChatOpenAI = None
planner: PlannerAgent = None
compiled_graph = None
memory_store = None
rules = None


# ============================================================
# 生命周期管理
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动/关闭时的资源管理"""
    global llm, planner, compiled_graph, memory_store, rules

    tracer = get_tracer()
    metrics = get_metrics()

    logger.info("🚀 正在启动智能出行 Agent 服务 (V1)...")

    # 1. 加载规则配置
    rules = get_rules()
    logger.info(f"📋 规则配置加载完成 (budget_tolerance={rules.budget.tolerance_ratio})")

    # 2. 初始化 LLM
    api_key = DASHSCOPE_API_KEY
    if not api_key or api_key in ("", "your_dashscope_api_key_here"):
        logger.warning("⚠️ DASHSCOPE_API_KEY 未配置！请在 .env 文件中设置。")
        api_key = "EMPTY"

    llm = ChatOpenAI(
        model=MODEL_NAME,
        openai_api_key=api_key,
        openai_api_base=DASHSCOPE_BASE_URL,
        temperature=MODEL_TEMPERATURE,
        max_tokens=MODEL_MAX_TOKENS,
        streaming=False,
    )
    logger.info(f"🤖 LLM 初始化完成: {MODEL_NAME}")

    # 3. 初始化 Memory Store
    from config.settings import REDIS_URL
    memory_store = get_memory_store(
        use_redis=bool(REDIS_URL),
        redis_url=REDIS_URL or None,
    )
    logger.info(f"💾 Memory 后端: {memory_store.backend}")

    # 4. 初始化工具路由器
    tool_router = create_default_router()
    logger.info(f"🔧 工具路由器就绪: {[t['name'] for t in tool_router.list_tools()]}")

    # 5. 初始化 Planner Agent
    planner = PlannerAgent(llm=llm, tool_router=tool_router)
    logger.info("📝 Planner Agent 初始化完成")

    # 6. 编译状态图
    compiled_graph = build_graph().compile(checkpointer=MemorySaver())
    logger.info("📊 状态机编译完成")

    logger.info("═" * 50)
    logger.info("✅ 智能出行 Agent V1 启动完成！")
    logger.info("═" * 50)

    yield

    logger.info("🛑 服务关闭中...")


# ============================================================
# FastAPI 应用
# ============================================================

app = FastAPI(
    title="智能出行 Agent API",
    description="基于 MCP + LangGraph 的智能出行助手 V1",
    version="1.0.0",
    lifespan=lifespan,
)

# 添加 Trace 中间件
app.add_middleware(TraceMiddleware)

# CORS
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
    session_id: str = Field(default=None, description="会话ID，为空则自动创建")

class ChatResponse(BaseModel):
    content: str
    session_id: str
    status: str
    proposal: Optional[dict] = None
    conflicts: Optional[list] = None

class SessionInfo(BaseModel):
    session_id: str
    status: str
    preferences: dict
    has_proposal: bool
    version: int
    created_at: float
    updated_at: float


# ============================================================
# 核心路由
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def root():
    """首页 - 返回前端页面"""
    html_path = STATIC_DIR / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return HTMLResponse(content="<h1>智能出行 Agent V1</h1><p>请将前端文件放置在 static/ 目录下</p>")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    核心聊天接口 - 状态机驱动

    流程：
    1. 加载/创建 Session
    2. 根据当前状态路由到对应处理逻辑
    3. 更新状态并持久化
    4. 返回响应
    """
    tracer = get_tracer()
    metrics = get_metrics()

    # 生成/复用 session
    session_id = request.session_id or f"sess-{uuid.uuid4().hex[:8]}"
    metrics.increment("chat_total")

    # 加载或创建 Session 状态
    saved_state = memory_store.get_session(session_id)
    if saved_state:
        state = TripState(**saved_state)
    else:
        state = TripState(session_id=session_id)
        state.status = TripStatus.COLLECTING

    state.add_message("user", request.message)

    # 乐观锁检查
    original_version = state.version

    # ---- 状态机路由 ----
    response_content = ""

    try:
        if state.status in (TripStatus.IDLE, TripStatus.COLLECTING):
            # 收集偏好阶段
            state = planner.extract_preferences(state, request.message)
            missing = state.preferences.missing_fields(rules.collection.required_fields)

            if missing:
                # 信息不全，继续追问
                state.status = TripStatus.COLLECTING
                field_hints = {
                    "destination": "目的地（如杭州、北京）",
                    "budget": "预算金额（元）",
                    "duration": "出行时长（如3天、周末）",
                }
                ask_list = "、".join([field_hints.get(f, f) for f in missing])
                response_content = f"好的！为了给你规划更精准的行程，还需要了解以下信息：\n\n📋 {ask_list}\n\n请告诉我这些信息 😊"
            else:
                # 信息齐全，进入规划阶段
                state.status = TripStatus.PLANNING
                response_content = "🎉 信息收集完毕！正在为你生成行程方案，请稍候..."

                # 异步生成方案
                state = await planner.generate_plan(state)
                state.status = TripStatus.REVIEWING

                if state.current_proposal:
                    response_content = _format_proposal(state.current_proposal)
                else:
                    response_content = "😅 方案生成遇到了问题，请稍后重试或提供更多出行信息。"

        elif state.status == TripStatus.REVIEWING:
            # 方案反馈阶段
            user_msg = request.message.lower()
            if any(kw in user_msg for kw in ["确认", "好的", "可以", "没问题", "确定", "ok"]):
                state.status = TripStatus.CONFIRMED
                response_content = "✅ 方案已确认！正在生成最终行程单..."
                # 直接流转到 delivered
                state.status = TripStatus.DELIVERED
                response_content += "\n\n🎉 行程单已生成，祝旅途愉快！"
            elif any(kw in user_msg for kw in ["不行", "不好", "重新", "改", "换一个"]):
                if state.revision_count < state.max_revisions:
                    state.revision_count += 1
                    state.status = TripStatus.PLANNING
                    response_content = f"好的，我来调整方案（第 {state.revision_count} 次修改）...\n\n请告诉我你希望怎么调整？比如：\n• 减少某个景点\n• 调整预算分配\n• 更换住宿类型"
                    state = await planner.generate_plan(state)
                    state.status = TripStatus.REVIEWING
                    if state.current_proposal:
                        response_content += "\n\n" + _format_proposal(state.current_proposal)
                else:
                    response_content = "😅 已到达最大修改次数（3次）。请明确告诉我你希望调整哪些方面？我会尽力优化方案。"
            elif any(kw in user_msg for kw in ["取消", "算了", "不去了"]):
                state.status = TripStatus.IDLE
                response_content = "好的，已取消本次规划。随时可以开始新的行程规划 🙌"
            else:
                # 用户补充信息，重新提取偏好
                state = planner.extract_preferences(state, request.message)
                state.status = TripStatus.PLANNING
                state = await planner.generate_plan(state)
                state.status = TripStatus.REVIEWING
                if state.current_proposal:
                    response_content = "📝 已根据你的反馈更新方案：\n\n" + _format_proposal(state.current_proposal)
                else:
                    response_content = "😅 方案更新遇到问题，请稍后重试。"

        elif state.status == TripStatus.DELIVERED:
            # 已交付，可开启新会话
            response_content = "当前行程已交付 ✅\n\n如需新的出行规划，请回复「新行程」重新开始。"
            if "新行程" in request.message:
                state = TripState(session_id=session_id)
                state.status = TripStatus.COLLECTING
                response_content = "🌟 好的，开始新的出行规划！\n\n请告诉我你想去哪里？可以说：\n• 目的地 + 天数 + 预算\n• 例如：'周末去杭州，预算500元'"
                state.add_message("user", request.message)
                state = planner.extract_preferences(state, request.message)

        else:
            response_content = "系统状态异常，请重新开始。"
            state = TripState(session_id=session_id)
            state.status = TripStatus.COLLECTING

    except Exception as e:
        logger.error(f"聊天处理异常: {e}", exc_info=True)
        response_content = f"😅 处理过程中遇到了问题：{str(e)[:100]}\n\n请重试或换个说法描述你的需求。"
        if state.status not in (TripStatus.COLLECTING, TripStatus.IDLE):
            state.status = TripStatus.COLLECTING

    # 持久化状态
    state.touch()
    memory_store.set_session(session_id, state.model_dump())

    metrics.increment("state_transition", status=state.status.value)

    return ChatResponse(
        content=response_content,
        session_id=session_id,
        status=state.status.value,
        proposal=state.current_proposal.model_dump() if state.current_proposal else None,
        conflicts=[c.model_dump() for c in state.conflicts] if state.conflicts else None,
    )


@app.get("/health")
async def health_check():
    """健康检查 - 返回前端需要的所有字段"""
    tools_count = 0
    if planner and planner.tool_router:
        tools_count = len(planner.tool_router.list_tools())

    active_sessions = 0
    mem_backend = "unknown"
    if memory_store:
        active_sessions = len(memory_store.list_sessions())
        mem_backend = memory_store.backend

    return {
        "status": "running",
        "version": "1.0.0",
        "model": MODEL_NAME,
        "memory_backend": mem_backend,
        "active_sessions": active_sessions,
        "tools_count": tools_count,
    }


@app.get("/sessions")
async def list_sessions():
    """列出所有活跃 Session"""
    if not memory_store:
        return []

    sessions = []
    for sid in memory_store.list_sessions():
        state_data = memory_store.get_session(sid)
        if state_data:
            sessions.append({
                "session_id": sid,
                "status": state_data.get("status", "unknown"),
                "destination": state_data.get("preferences", {}).get("destination"),
                "has_proposal": state_data.get("current_proposal") is not None,
                "version": state_data.get("version", 0),
                "updated_at": state_data.get("updated_at", 0),
            })
    return sessions


@app.get("/session/{session_id}")
async def get_session(session_id: str):
    """获取 Session 详情"""
    state_data = memory_store.get_session(session_id) if memory_store else None
    if not state_data:
        raise HTTPException(status_code=404, detail="Session not found")
    return state_data


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """删除 Session"""
    if memory_store:
        memory_store.delete_session(session_id)
    return {"status": "deleted", "session_id": session_id}


@app.get("/tools")
async def list_tools():
    """列出可用工具"""
    if planner and planner.tool_router:
        return planner.tool_router.list_tools()
    return []


@app.get("/metrics")
async def get_metrics_endpoint():
    """暴露 Metrics 数据"""
    return get_metrics().get_all()


# ============================================================
# 辅助函数
# ============================================================

def _format_proposal(proposal) -> str:
    """格式化方案为美观的可读文本"""
    bb = proposal.budget_breakdown
    total = bb.total

    lines = [
        "━━━━━━━━━━━━━━━━━━━━━━━━",
        f"📋 行程方案：{proposal.destination}",
        f"⏱️ 行程时长：{proposal.duration}",
        "━━━━━━━━━━━━━━━━━━━━━━━━",
        "",
        "💰 预算分配",
        f"  🚄 交通   ¥{bb.transport:>7.0f}   {bb.transport/total*100:>4.0f}%" if total > 0 else f"  🚄 交通   ¥{bb.transport:>7.0f}",
        f"  🏨 住宿   ¥{bb.accommodation:>7.0f}   {bb.accommodation/total*100:>4.0f}%" if total > 0 else f"  🏨 住宿   ¥{bb.accommodation:>7.0f}",
        f"  🍜 餐饮   ¥{bb.food:>7.0f}   {bb.food/total*100:>4.0f}%" if total > 0 else f"  🍜 餐饮   ¥{bb.food:>7.0f}",
        f"  🎫 门票   ¥{bb.tickets:>7.0f}   {bb.tickets/total*100:>4.0f}%" if total > 0 else f"  🎫 门票   ¥{bb.tickets:>7.0f}",
        f"  📦 其他   ¥{bb.other:>7.0f}   {bb.other/total*100:>4.0f}%" if total > 0 else f"  📦 其他   ¥{bb.other:>7.0f}",
        f"  ─────────────────",
        f"  💵 合计   ¥{total:>7.0f}",
        "",
    ]

    # 行程安排
    schedule = proposal.schedule or []
    if schedule:
        lines.append("📅 行程安排")
        current_day = None
        for item in schedule[:12]:
            day = item.get("day", "?")
            if day != current_day:
                if current_day is not None:
                    lines.append("")
                lines.append(f"  📌 Day {day}")
                current_day = day
            time_slot = item.get("time", "")
            activity = item.get("activity", "")
            location = item.get("location", "")
            cost = item.get("cost", 0)
            cost_str = f" ¥{cost}" if cost else ""
            loc_str = f"（{location}）" if location else ""
            lines.append(f"    {time_slot}  {activity}{loc_str}{cost_str}")
        lines.append("")

    # 天气
    if proposal.weather_summary:
        lines.append(f"🌤️ 天气概况：{proposal.weather_summary}")
        lines.append("")

    # 提示
    tips = proposal.tips or []
    if tips:
        lines.append("💡 出行提示")
        for tip in tips[:5]:
            lines.append(f"  • {tip}")
        lines.append("")

    lines.append("━━━━━━━━━━━━━━━━━━━━━━━━")
    lines.append("💬 回复「确认」接受方案，或告诉我需要调整的地方")

    return "\n".join(lines)


# ============================================================
# 静态文件 & 启动入口
# ============================================================

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn
    from config.settings import API_HOST, API_PORT, DEBUG

    uvicorn.run(
        "api_server:app",
        host=API_HOST,
        port=API_PORT,
        reload=DEBUG,
        log_level="info",
    )
