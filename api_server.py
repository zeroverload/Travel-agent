"""
智能出行 Agent API Server（V2）

核心改进：
1. 多人协商支持（Multi-Agent）
2. 乐观锁强制执行
3. 确认超时管理（Redis TTL）
4. 状态机驱动（含 NEGOTIATING/PARTIAL_CONSENSUS）
5. 规则引擎 + LLM 混合裁决
6. 结构化状态管理
7. 完整可观测性
"""

import os
import sys
import json
import time
import uuid
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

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

from config.settings import (
    DASHSCOPE_API_KEY, DASHSCOPE_BASE_URL, MODEL_NAME,
    MODEL_TEMPERATURE, MODEL_MAX_TOKENS, PROJECT_DIR, PROMPT_FILE, STATIC_DIR,
)
from config.rules import get_rules
from state.models import (
    TripState, TripStatus, Preferences, Proposal,
    UserPreference, NegotiationFeedback, FeedbackType, ConflictInfo, ConsensusTracker,
)
from state.machine import build_graph
from agents.planner import PlannerAgent
from agents.coordinator import CoordinatorAgent
from tools.router import create_default_router
from memory.store import get_memory_store
from observability.middleware import TraceMiddleware, get_tracer, get_metrics, setup_logging

load_dotenv()
setup_logging()
logger = logging.getLogger(__name__)

# ============================================================
# 全局组件
# ============================================================
llm: ChatOpenAI = None
planner: PlannerAgent = None
coordinator: CoordinatorAgent = None
compiled_graph = None
memory_store = None
rules = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm, planner, coordinator, compiled_graph, memory_store, rules

    logger.info("🚀 正在启动智能出行 Agent 服务 (V2)...")

    # 1. 加载规则
    rules = get_rules()
    logger.info(f"📋 规则加载完成 (budget_tolerance={rules.budget.tolerance_ratio}, "
                f"negotiation_max_rounds={rules.negotiation.max_rounds})")

    # 2. 初始化 LLM
    api_key = DASHSCOPE_API_KEY
    if not api_key or api_key in ("", "your_dashscope_api_key_here"):
        logger.warning("⚠️ DASHSCOPE_API_KEY 未配置！")
        api_key = "EMPTY"

    llm = ChatOpenAI(
        model=MODEL_NAME,
        openai_api_key=api_key,
        openai_api_base=DASHSCOPE_BASE_URL,
        temperature=MODEL_TEMPERATURE,
        max_tokens=MODEL_MAX_TOKENS,
        streaming=False,
    )
    logger.info(f"🤖 LLM 初始化: {MODEL_NAME}")

    # 3. Memory Store
    from config.settings import REDIS_URL
    memory_store = get_memory_store(use_redis=bool(REDIS_URL), redis_url=REDIS_URL or None)
    # 注册超时回调
    memory_store.register_timeout_callback(_on_confirmation_timeout)
    memory_store.start_timeout_polling(interval_sec=30)
    logger.info(f"💾 Memory 后端: {memory_store.backend}")

    # 4. 工具路由器
    tool_router = create_default_router()
    logger.info(f"🔧 工具路由器: {[t['name'] for t in tool_router.list_tools()]}")

    # 5. Agents
    planner = PlannerAgent(llm=llm, tool_router=tool_router)
    coordinator = CoordinatorAgent(llm=llm, tool_router=tool_router)
    logger.info("📝 Planner + Coordinator Agent 初始化完成")

    # 6. 状态图
    compiled_graph = build_graph().compile(checkpointer=MemorySaver())
    logger.info("📊 状态机编译完成")

    logger.info("=" * 50)
    logger.info("✅ 智能出行 Agent V2 启动完成！")
    logger.info("=" * 50)

    yield

    memory_store.stop_timeout_polling()
    logger.info("🛑 服务关闭")


# ============================================================
# FastAPI 应用
# ============================================================

app = FastAPI(
    title="智能出行 Agent API",
    description="基于 MCP + LangGraph 的智能出行助手 V2 - 多人协商版",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(TraceMiddleware)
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
    message: str = Field(..., description="用户消息")
    session_id: str = Field(default=None, description="会话ID")
    user_id: str = Field(default=None, description="用户ID（多人模式）")
    version: int = Field(default=None, description="客户端版本号（乐观锁）")


class JoinRequest(BaseModel):
    session_id: str = Field(..., description="会话ID")
    user_id: str = Field(..., description="用户ID")
    display_name: str = Field(default="", description="显示名")
    message: str = Field(default="", description="初始偏好消息")


class ChatResponse(BaseModel):
    content: str
    session_id: str
    user_id: str = ""
    status: str
    proposal: Optional[dict] = None
    conflicts: Optional[list] = None
    participants: Optional[dict] = None
    negotiation_summary: str = ""
    version: int = 0


# ============================================================
# 核心路由
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = STATIC_DIR / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return HTMLResponse(content="<h1>智能出行 Agent V2</h1>")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    核心聊天接口 - V2 状态机驱动

    支持两种模式：
    1. 单人模式：直接规划
    2. 多人模式：协商规划
    """
    tracer = get_tracer()
    metrics = get_metrics()

    session_id = request.session_id or f"sess-{uuid.uuid4().hex[:8]}"
    user_id = request.user_id or f"user-{uuid.uuid4().hex[:4]}"
    metrics.increment("chat_total")

    # 加载或创建 Session
    saved_state = memory_store.get_session(session_id)
    if saved_state:
        state = TripState(**saved_state)
        # 乐观锁检查（仅对已有会话执行，新会话无需检查）
        if request.version is not None and not state.check_version(request.version):
            raise HTTPException(
                status_code=409,
                detail=f"版本冲突：服务器版本 {state.version}，客户端版本 {request.version}。请刷新页面。"
            )
    else:
        state = TripState(session_id=session_id)
        state.status = TripStatus.COLLECTING
        state.initiator_id = user_id
        # 自动添加发起人为第一个参与者
        state.add_participant(user_id, display_name=f"用户{user_id[-4:]}")

    state.add_message("user", request.message, user_id=user_id)

    response_content = ""

    try:
        # ======== 状态机路由 ========

        if state.status in (TripStatus.IDLE, TripStatus.COLLECTING):
            # 检查是否为多人模式
            is_multi = len(state.get_active_participants()) >= rules.negotiation.min_participants

            if is_multi:
                # 多人模式：提取偏好后进入协商
                state = await planner.extract_preferences(state, request.message, user_id)
                missing = state.preferences.missing_fields(rules.collection.required_fields)

                if missing and state.current_round == 0:
                    # 第一轮收集：信息不全继续追问
                    state.status = TripStatus.COLLECTING
                    field_hints = {"destination": "目的地", "budget": "预算", "duration": "出行时长"}
                    ask_list = "、".join([field_hints.get(f, f) for f in missing])
                    response_content = f"好的，还需要了解：{ask_list}，方便开始规划 🗺️\n（其他参与者可通过 /join 加入）"
                else:
                    # 信息足够，开始协商
                    state.status = TripStatus.NEGOTIATING
                    response_content = "所有参与者信息收集完毕！开始协商... 🤝"

                    # 执行协商轮次
                    state = await coordinator.run_negotiation_round(state)

                    if state.consensus.is_full_consensus:
                        state.status = TripStatus.FULL_CONSENSUS
                        response_content += "\n✅ 已达成完全共识！正在生成详细行程方案..."
                        state = await coordinator.generate_final_plan(state)
                        state.status = TripStatus.REVIEWING
                        if state.current_proposal:
                            response_content += "\n\n" + _format_proposal(state.current_proposal)
                    elif state.consensus.consensus_count > 0:
                        state.status = TripStatus.PARTIAL_CONSENSUS
                        response_content += f"\n⚠️ 部分共识达成：{', '.join(state.consensus.consensus_dimensions)}"
                        response_content += "\n继续协商中..."
                        # 继续下一轮
                        for _ in range(rules.negotiation.max_rounds - 1):
                            state = await coordinator.run_negotiation_round(state)
                            if state.consensus.is_full_consensus:
                                break

                        state.status = TripStatus.FULL_CONSENSUS
                        response_content += "\n✅ 协商完成！正在生成行程方案..."
                        state = await coordinator.generate_final_plan(state)
                        state.status = TripStatus.REVIEWING
                        if state.current_proposal:
                            response_content += "\n\n" + _format_proposal(state.current_proposal)
                    else:
                        # 无共识，强制使用发起人偏好
                        state.status = TripStatus.PLANNING
                        response_content += "\n⚠️ 协商未达成共识，将基于发起人偏好生成方案..."
                        state = await planner.generate_plan(state)
                        state.status = TripStatus.REVIEWING
                        if state.current_proposal:
                            response_content += "\n\n" + _format_proposal(state.current_proposal)

            else:
                # 单人模式
                state = await planner.extract_preferences(state, request.message, user_id)
                missing = state.preferences.missing_fields(rules.collection.required_fields)

                if missing:
                    state.status = TripStatus.COLLECTING
                    field_hints = {"destination": "目的地", "budget": "预算（元）", "duration": "出行时长"}
                    ask_list = "、".join([field_hints.get(f, f) for f in missing])
                    response_content = f"好的，我还需要了解：{ask_list}，方便帮你规划行程 🗺️"
                else:
                    state.status = TripStatus.PLANNING
                    response_content = "信息收集完毕！正在为你生成行程方案，请稍候..."
                    state = await planner.generate_plan(state)
                    state.status = TripStatus.REVIEWING
                    if state.current_proposal:
                        response_content = _format_proposal(state.current_proposal)
                        # 设置确认超时
                        timeout_min = rules.timeout.confirmation_timeout_min
                        state.confirmation_deadline = time.time() + timeout_min * 60
                        memory_store.set_confirmation_deadline(session_id, timeout_min)
                        response_content += f"\n\n⏰ 请在 {timeout_min} 分钟内确认，超时将自动关闭。"
                    else:
                        response_content = "方案生成遇到问题，请重试。"

        elif state.status in (TripStatus.NEGOTIATING, TripStatus.PARTIAL_CONSENSUS):
            # 协商进行中，用户补充信息
            state = await planner.extract_preferences(state, request.message, user_id)
            state.status = TripStatus.NEGOTIATING
            response_content = f"收到 {user_id} 的补充信息，继续协商..."
            state = await coordinator.run_negotiation_round(state)

            if state.consensus.is_full_consensus:
                state.status = TripStatus.FULL_CONSENSUS
                response_content += "\n✅ 共识达成！生成方案中..."
                state = await coordinator.generate_final_plan(state)
                state.status = TripStatus.REVIEWING
                if state.current_proposal:
                    response_content += "\n\n" + _format_proposal(state.current_proposal)
            else:
                response_content += f"\n共识进度：{state.consensus.consensus_dimensions or '尚未达成任何共识'}"

        elif state.status == TripStatus.REVIEWING:
            # 方案反馈阶段
            user_msg = request.message.lower()

            # 检查超时
            if state.confirmation_deadline and time.time() > state.confirmation_deadline:
                state.status = TripStatus.TIMEOUT
                response_content = "⏰ 确认已超时，本次规划已关闭。如需重新规划，请回复「新行程」。"

            elif any(kw in user_msg for kw in ["确认", "好的", "可以", "没问题", "确定", "ok"]):
                state.status = TripStatus.CONFIRMED
                response_content = "✅ 方案已确认！"
                state.status = TripStatus.DELIVERED
                response_content += "\n🎉 行程单已生成，祝旅途愉快！"
                if state.current_proposal:
                    response_content += "\n\n" + _format_proposal(state.current_proposal)

            elif any(kw in user_msg for kw in ["不行", "不好", "重新", "改", "换一个"]):
                if state.revision_count < state.max_revisions:
                    state.revision_count += 1
                    state.status = TripStatus.PLANNING
                    response_content = f"好的，我来调整方案（第 {state.revision_count} 次修改）..."

                    # 多人模式用 Coordinator 重新协商
                    if len(state.get_active_participants()) >= 2:
                        state = await coordinator.run_negotiation_round(state)
                        state = await coordinator.generate_final_plan(state)
                    else:
                        state = await planner.generate_plan(state)

                    state.status = TripStatus.REVIEWING
                    if state.current_proposal:
                        response_content += "\n\n" + _format_proposal(state.current_proposal)
                else:
                    response_content = "已到达最大修改次数，请明确告诉我需要调整哪些方面？"

            elif any(kw in user_msg for kw in ["取消", "算了", "不去了"]):
                state.status = TripStatus.IDLE
                response_content = "好的，已取消本次规划。"

            else:
                # 用户补充信息
                state = await planner.extract_preferences(state, request.message, user_id)
                state.status = TripStatus.PLANNING
                if len(state.get_active_participants()) >= 2:
                    state = await coordinator.generate_final_plan(state)
                else:
                    state = await planner.generate_plan(state)
                state.status = TripStatus.REVIEWING
                if state.current_proposal:
                    response_content = "📝 已根据补充信息更新方案：\n\n" + _format_proposal(state.current_proposal)

        elif state.status == TripStatus.DELIVERED:
            response_content = "当前行程已交付。如需新的出行规划，请回复「新行程」。"
            if "新行程" in request.message:
                state = TripState(session_id=session_id)
                state.status = TripStatus.COLLECTING
                state.initiator_id = user_id
                state.add_participant(user_id, display_name=f"用户{user_id[-4:]}")
                state.add_message("user", request.message, user_id=user_id)
                state = await planner.extract_preferences(state, request.message, user_id)
                response_content = "好的，开始新的出行规划！请问你想去哪里？"

        elif state.status == TripStatus.TIMEOUT:
            response_content = "⏰ 本次规划已超时关闭。如需重新规划，请回复「新行程」。"
            if "新行程" in request.message:
                state = TripState(session_id=session_id)
                state.status = TripStatus.COLLECTING
                state.initiator_id = user_id
                state.add_participant(user_id, display_name=f"用户{user_id[-4:]}")
                state.add_message("user", request.message, user_id=user_id)
                response_content = "好的，开始新的出行规划！请问你想去哪里？"

        else:
            response_content = "系统状态异常，请重新开始。"
            state = TripState(session_id=session_id)
            state.status = TripStatus.COLLECTING

    except Exception as e:
        logger.error(f"处理消息异常: {e}", exc_info=True)
        response_content = f"⚠️ 处理消息时出错：{str(e)}\n请重试或联系客服。"

    # 持久化
    state.touch()
    memory_store.set_session(session_id, state.model_dump())
    metrics.increment("state_transition", status=state.status.value)

    return ChatResponse(
        content=response_content,
        session_id=session_id,
        user_id=user_id,
        status=state.status.value,
        proposal=state.current_proposal.model_dump() if state.current_proposal else None,
        conflicts=[c.model_dump() for c in state.conflicts] if state.conflicts else None,
        participants={uid: {"name": p.display_name, "active": p.is_active}
                      for uid, p in state.participants.items()} if state.participants else None,
        negotiation_summary=state.get_negotiation_summary(),
        version=state.version,
    )


# 允许加入的状态：早期收集/协商阶段，以及"待确认/已共识"阶段（支持增量加入）
_JOINABLE_STATUS = (
    TripStatus.COLLECTING,
    TripStatus.NEGOTIATING,
    TripStatus.PARTIAL_CONSENSUS,
    TripStatus.FULL_CONSENSUS,
    TripStatus.REVIEWING,
)


@app.post("/join", response_model=ChatResponse)
async def join_session(request: JoinRequest):
    """
    新参与者加入会话。

    允许在 COLLECTING / NEGOTIATING / PARTIAL_CONSENSUS 阶段加入；
    也允许在 FULL_CONSENSUS / REVIEWING（待确认）阶段增量加入——
    此时会清掉旧方案、重置共识，并把新成员偏好纳入后重新协商。
    """
    saved_state = memory_store.get_session(request.session_id)
    if not saved_state:
        raise HTTPException(status_code=404, detail="会话不存在，请先发起一次对话")

    state = TripState(**saved_state)

    if state.status not in _JOINABLE_STATUS:
        raise HTTPException(
            status_code=400,
            detail=f"当前状态「{state.status.value}」不允许新成员加入，请先回复「新行程」重置会话"
        )

    if request.user_id in state.participants:
        raise HTTPException(status_code=400, detail=f"用户 {request.user_id} 已在会话中，无需重复加入")

    # 添加参与者并提取初始偏好
    participant = state.add_participant(request.user_id, request.display_name)
    state.add_message("system", f"👋 {request.display_name or request.user_id} 加入了规划", request.user_id)
    if request.message:
        state = await planner.extract_preferences(state, request.message, request.user_id)

    # 待确认 / 已共识阶段加入 → 增量协商（纳入新成员后重新协商）
    if state.status in (TripStatus.FULL_CONSENSUS, TripStatus.REVIEWING):
        state.status = TripStatus.NEGOTIATING
        state.current_proposal = None
        state.consensus = ConsensusTracker()
        state.confirmation_deadline = None

        if request.message:
            # 已带初始偏好：立即跑一轮协商，给即时反馈
            state = await coordinator.run_negotiation_round(state)
            if state.consensus.is_full_consensus:
                state.status = TripStatus.FULL_CONSENSUS
                response_content = f"✅ {participant.display_name} 已加入！已重新协商并达成完全共识，正在生成方案..."
                state = await coordinator.generate_final_plan(state)
                state.status = TripStatus.REVIEWING
                if state.current_proposal:
                    response_content += "\n\n" + _format_proposal(state.current_proposal)
            else:
                response_content = f"✅ {participant.display_name} 已加入！已重新协商并纳入你的偏好，继续协商中..."
        else:
            # 未带偏好：先回到协商态，等其发言后再协商
            response_content = f"✅ {participant.display_name} 已加入！请描述你的出行偏好（目的地/预算/时长），协商将重新启动。"
    else:
        response_content = (
            f"✅ {participant.display_name} 已加入！"
            + ("偏好已记录，可继续对话或等待其他人加入。" if request.message
               else "请描述你的出行偏好（目的地/预算/时长/偏好）。")
        )

    state.touch()
    memory_store.set_session(request.session_id, state.model_dump())

    return ChatResponse(
        content=response_content,
        session_id=request.session_id,
        user_id=request.user_id,
        status=state.status.value,
        proposal=state.current_proposal.model_dump() if state.current_proposal else None,
        participants={uid: {"name": p.display_name, "active": p.is_active}
                      for uid, p in state.participants.items()},
        negotiation_summary=state.get_negotiation_summary(),
        version=state.version,
    )


# ============================================================
# 辅助接口
# ============================================================

@app.get("/health")
async def health_check():
    return {
        "status": "running",
        "version": "2.0.0",
        "model": MODEL_NAME,
        "memory_backend": memory_store.backend if memory_store else "unknown",
        "active_sessions": len(memory_store.list_sessions()) if memory_store else 0,
        "agents": ["planner", "coordinator"],
        "tools_count": len(planner.tool_router.list_tools()) if planner else 0,
    }


@app.get("/sessions")
async def list_sessions_endpoint():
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
                "participants_count": len(state_data.get("participants", {})),
                "negotiation_round": state_data.get("current_round", 0),
                "version": state_data.get("version", 0),
                "updated_at": state_data.get("updated_at", 0),
            })
    return sessions


@app.get("/session/{session_id}")
async def get_session_detail(session_id: str):
    state_data = memory_store.get_session(session_id) if memory_store else None
    if not state_data:
        raise HTTPException(status_code=404, detail="Session not found")
    return state_data


@app.delete("/session/{session_id}")
async def delete_session_endpoint(session_id: str):
    if memory_store:
        memory_store.delete_session(session_id)
    return {"status": "deleted", "session_id": session_id}


@app.get("/tools")
async def list_tools_endpoint():
    if planner and planner.tool_router:
        return planner.tool_router.list_tools()
    return []


@app.get("/metrics")
async def get_metrics_endpoint():
    return get_metrics().get_all()


# ============================================================
# 辅助函数
# ============================================================

def _format_proposal(proposal) -> str:
    """格式化方案"""
    lines = [
        f"📋 行程方案：{proposal.destination}",
        f"⏱️ 时长：{proposal.duration}",
    ]
    if proposal.weather_summary:
        lines.append(f"🌤️ 天气：{proposal.weather_summary}")
    lines.append("")

    lines.append("💰 预算分配：")
    bb = proposal.budget_breakdown
    lines.append(f"  交通: ¥{bb.transport:.0f}")
    lines.append(f"  住宿: ¥{bb.accommodation:.0f}")
    lines.append(f"  餐饮: ¥{bb.food:.0f}")
    lines.append(f"  门票: ¥{bb.tickets:.0f}")
    lines.append(f"  其他: ¥{bb.other:.0f}")
    lines.append(f"  合计: ¥{bb.total:.0f}")
    lines.append("")

    if proposal.accommodation_recommendation:
        acc = proposal.accommodation_recommendation
        lines.append("🏨 住宿推荐：")
        lines.append(f"  {acc.get('name', '未指定')}（{acc.get('type', '')}）")
        lines.append(f"  💲 ¥{acc.get('price_per_night', '?')}/晚 | 📍 {acc.get('location', '')}")
        lines.append("")

    lines.append("📅 行程安排：")
    for item in proposal.schedule[:10]:
        day = item.get("day", "?")
        time_slot = item.get("time", "")
        activity = item.get("activity", "")
        location = item.get("location", "")
        ticket = item.get("ticket", "")
        cost = item.get("cost", 0)
        ticket_str = f"🎫 {ticket}" if ticket else ""
        cost_str = f"💲 ¥{cost}" if cost else ""
        detail_parts = [p for p in [location, ticket_str, cost_str] if p]
        detail = " | ".join(detail_parts)
        lines.append(f"  Day {day} {time_slot}: {activity}")
        if detail:
            lines.append(f"    → {detail}")

    if proposal.tips:
        lines.append("")
        lines.append("💡 提示：")
        for tip in proposal.tips[:5]:
            lines.append(f"  • {tip}")

    lines.append("")
    lines.append("回复「确认」接受方案，或告诉我需要调整的地方。")
    return "\n".join(lines)


def _on_confirmation_timeout(session_id: str):
    """确认超时回调"""
    logger.info(f"⏰ Session {session_id} 确认超时")
    state_data = memory_store.get_session(session_id)
    if state_data:
        state = TripState(**state_data)
        if state.status == TripStatus.REVIEWING:
            state.status = TripStatus.TIMEOUT
            state.touch()
            memory_store.set_session(session_id, state.model_dump())


# ============================================================
# 静态文件 & 启动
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
