"""
智能出行 Agent API Server（V3）

核心改进：
1. 多人协商支持（Multi-Agent）
2. 乐观锁强制执行
3. Redis TTL 超时管理（Keyspace Notifications + 轮询双保险）
4. 状态机驱动（含 NEGOTIATING/PARTIAL_CONSENSUS）
5. 规则引擎 + LLM 混合裁决
6. 结构化状态管理
7. 完整可观测性
8. V3: Reflection + Self-Verification
9. V3: Reviewer Agent（独立审查）
10. V3: Evaluation 框架
11. V3: Long-term Memory（用户偏好学习）
12. V3: Prompt Versioning + A/B Test
13. V3: Circuit Breaker（工具熔断）
"""

import os
import sys
import json
import time
import uuid
import logging
import httpx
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
    WECHAT_APPID, WECHAT_SECRET, WECHAT_MSGSEC_ENABLED,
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
from tools.circuit_breaker import get_circuit_breaker
from memory.store import get_memory_store
from memory.long_term import LongTermMemory
from evaluation.evaluator import PlanEvaluator, ReviewerAgent
from config.prompt_versions import get_prompt_manager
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
long_term_memory = None
rules = None
prompt_manager = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm, planner, coordinator, compiled_graph, memory_store, rules
    global long_term_memory, prompt_manager

    logger.info("🚀 正在启动智能出行 Agent 服务 (V3)...")

    # 1. 加载规则
    rules = get_rules()
    logger.info(f"📋 规则加载 (budget_tolerance={rules.budget.tolerance_ratio}, "
                f"negotiation_max_rounds={rules.negotiation.max_rounds}, "
                f"reviewer={'ON' if rules.reviewer.enabled else 'OFF'}, "
                f"reflection={'ON' if rules.reflection.enabled else 'OFF'})")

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

    # 3. Memory Store（V3 完善版）
    from config.settings import REDIS_URL
    memory_store = get_memory_store(use_redis=bool(REDIS_URL), redis_url=REDIS_URL or None)
    memory_store.register_timeout_callback(_on_confirmation_timeout)
    memory_store.register_session_expiry_callback(_on_session_expired)
    memory_store.start_timeout_polling(interval_sec=15)
    logger.info(f"💾 Memory 后端: {memory_store.backend}")

    # 4. V3: Long-term Memory
    long_term_memory = LongTermMemory(store=memory_store)
    logger.info(f"📚 Long-term Memory: {'ON' if rules.long_term_memory.enabled else 'OFF'}")

    # 5. V3: Prompt Version Manager
    prompt_manager = get_prompt_manager()
    logger.info(f"📝 Prompt Versions: {list(prompt_manager._active_versions.items())}")

    # 6. 工具路由器（V3 含熔断器）
    tool_router = create_default_router()
    logger.info(f"🔧 工具路由器: {[t['name'] for t in tool_router.list_tools()]}")
    logger.info(f"⚡ Circuit Breaker: {'ON' if rules.circuit_breaker.enabled else 'OFF'}")

    # 7. Agents
    planner = PlannerAgent(llm=llm, tool_router=tool_router)
    coordinator = CoordinatorAgent(llm=llm, tool_router=tool_router)
    logger.info("📝 Planner + Coordinator + Reviewer Agent 初始化完成")

    # 8. 状态图
    compiled_graph = build_graph().compile(checkpointer=MemorySaver())
    logger.info("📊 状态机编译完成")

    logger.info("=" * 50)
    logger.info("✅ 智能出行 Agent V3 启动完成！")
    logger.info("=" * 50)

    yield

    memory_store.stop_timeout_polling()
    logger.info("🛑 服务关闭")


# ============================================================
# FastAPI 应用
# ============================================================

app = FastAPI(
    title="智能出行 Agent API",
    description="基于 MCP + LangGraph 的智能出行助手 V3 - Reflection + Reviewer + Evaluation",
    version="3.0.0",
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


class WxLoginRequest(BaseModel):
    code: str = Field(..., description="wx.login 返回的临时登录 code")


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
    # V3 新增字段
    review_approved: bool = False
    evaluation_score: Optional[float] = None
    evaluation_grade: str = ""
    reflection_summary: str = ""
    long_term_prefilled: bool = False


# ============================================================
# 微信小程序支撑（登录 / 内容安全）
# ============================================================

_wechat_token_cache = {"token": None, "expire_at": 0.0}


async def _get_wechat_access_token() -> Optional[str]:
    """获取并缓存微信 access_token（有效期 7200s）。未配置 APPID 时返回 None。"""
    if not (WECHAT_APPID and WECHAT_SECRET):
        return None
    now = time.time()
    if _wechat_token_cache["token"] and now < _wechat_token_cache["expire_at"] - 300:
        return _wechat_token_cache["token"]
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(
                "https://api.weixin.qq.com/cgi-bin/token",
                params={"grant_type": "client_credential", "appid": WECHAT_APPID, "secret": WECHAT_SECRET},
            )
            data = r.json()
            if data.get("access_token"):
                _wechat_token_cache["token"] = data["access_token"]
                _wechat_token_cache["expire_at"] = now + float(data.get("expires_in", 7200))
                return data["access_token"]
            logger.warning(f"获取微信 access_token 失败: {data}")
    except Exception as e:
        logger.warning(f"获取微信 access_token 异常: {e}")
    return None


async def msg_sec_check(text: str) -> bool:
    """
    文本安全审核。返回 True=内容安全（放行），False=违规。
    - 未启用 / 未配置微信：直接放行（开发态）。
    - 接口异常：放行以免误伤（可按需改为严格模式返回 False）。
    """
    if not WECHAT_MSGSEC_ENABLED:
        return True
    token = await _get_wechat_access_token()
    if not token:
        return True
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.post(
                "https://api.weixin.qq.com/wxa/msg_sec_check",
                params={"access_token": token},
                json={"content": text},
            )
            data = r.json()
            if data.get("errcode") == 0:
                return True
            if data.get("errcode") == 87014:
                return False
            logger.warning(f"msg_sec_check 非预期返回: {data}")
            return True
    except Exception as e:
        logger.warning(f"msg_sec_check 异常: {e}")
        return True


@app.post("/wx/login")
async def wx_login(request: WxLoginRequest):
    """微信小程序登录：用 wx.login 的 code 换取 openid，作为用户唯一标识。"""
    if not (WECHAT_APPID and WECHAT_SECRET):
        raise HTTPException(status_code=500, detail="服务端未配置微信 AppID/Secret（请在环境变量中设置）")
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(
                "https://api.weixin.qq.com/sns/jscode2session",
                params={
                    "appid": WECHAT_APPID,
                    "secret": WECHAT_SECRET,
                    "js_code": request.code,
                    "grant_type": "authorization_code",
                },
            )
            data = r.json()
            if data.get("openid"):
                return {"openid": data["openid"], "session_key": data.get("session_key", ""), "user_id": data["openid"]}
            raise HTTPException(status_code=400, detail=f"微信登录失败: {data.get('errmsg', data)}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"微信登录异常: {e}")


# ============================================================
# 核心路由
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = STATIC_DIR / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return HTMLResponse(content="<h1>智能出行 Agent V3</h1>")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """核心聊天接口 - V3"""
    tracer = get_tracer()
    metrics = get_metrics()

    session_id = request.session_id or f"sess-{uuid.uuid4().hex[:8]}"
    user_id = request.user_id or f"user-{uuid.uuid4().hex[:4]}"
    metrics.increment("chat_total")

    # 微信内容安全审核（未配置 APPID 时自动放行）
    if request.message:
        if not await msg_sec_check(request.message):
            raise HTTPException(status_code=400, detail="内容包含违规信息，请修改后重试")

    # 加载或创建 Session
    saved_state = memory_store.get_session(session_id)
    long_term_prefilled = False

    if saved_state:
        state = TripState(**saved_state)
        # 乐观锁检查
        if request.version is not None and not state.check_version(request.version):
            # 结构化返回，便于前端自动同步版本号并重试（而不是直接要求破坏性刷新）
            raise HTTPException(
                status_code=409,
                detail={
                    "message": f"版本冲突：服务器版本 {state.version}，客户端版本 {request.version}",
                    "server_version": state.version,
                },
            )
    else:
        state = TripState(session_id=session_id)
        state.status = TripStatus.COLLECTING
        state.initiator_id = user_id
        state.add_participant(user_id, display_name=f"用户{user_id[-4:]}")

        # V3: 长期记忆预填充
        if rules.long_term_memory.enabled and rules.long_term_memory.prefill_enabled:
            profile = long_term_memory.prefill_preferences(user_id)
            if profile:
                for key, value in profile.items():
                    if hasattr(state.preferences, key) and value is not None:
                        setattr(state.preferences, key, value)
                long_term_prefilled = True
                logger.info(f"📚 长期记忆预填充: {list(profile.keys())}")

    state.add_message("user", request.message, user_id=user_id)

    response_content = ""

    try:
        # ======== 状态机路由 ========

        if state.status in (TripStatus.IDLE, TripStatus.COLLECTING):
            is_multi = len(state.get_active_participants()) >= rules.negotiation.min_participants

            if is_multi:
                # 多人模式
                state = await planner.extract_preferences(state, request.message, user_id)
                missing = state.preferences.missing_fields(rules.collection.required_fields)

                if missing and state.current_round == 0:
                    state.status = TripStatus.COLLECTING
                    field_hints = {"origin": "出发地（城市）", "destination": "目的地", "budget": "预算", "duration": "出行时长"}
                    ask_list = "、".join([field_hints.get(f, f) for f in missing])
                    response_content = f"好的，还需要了解：{ask_list}，方便开始规划 🗺️\n（其他参与者可通过 /join 加入）"
                    if long_term_prefilled:
                        response_content += "\n💡 已根据你的历史偏好预填了部分信息"
                else:
                    state.status = TripStatus.NEGOTIATING
                    response_content = "所有参与者信息收集完毕！开始协商... 🤝"

                    state = await coordinator.run_negotiation_round(state)

                    if state.consensus.is_full_consensus:
                        state.status = TripStatus.FULL_CONSENSUS
                        response_content += "\n✅ 已达成完全共识！正在生成详细行程方案..."
                        state = await coordinator.generate_final_plan(state)
                        state.status = TripStatus.REVIEWING
                        if state.current_proposal:
                            response_content += "\n\n" + _format_proposal(state)
                    elif state.consensus.consensus_count > 0:
                        state.status = TripStatus.PARTIAL_CONSENSUS
                        response_content += f"\n⚠️ 部分共识达成：{', '.join(state.consensus.consensus_dimensions)}"
                        response_content += "\n继续协商中..."
                        for _ in range(rules.negotiation.max_rounds - 1):
                            state = await coordinator.run_negotiation_round(state)
                            if state.consensus.is_full_consensus:
                                break
                        state.status = TripStatus.FULL_CONSENSUS
                        response_content += "\n✅ 协商完成！正在生成行程方案..."
                        state = await coordinator.generate_final_plan(state)
                        state.status = TripStatus.REVIEWING
                        if state.current_proposal:
                            response_content += "\n\n" + _format_proposal(state)
                    else:
                        state.status = TripStatus.PLANNING
                        response_content += "\n⚠️ 协商未达成共识，将基于发起人偏好生成方案..."
                        state = await planner.generate_plan(state)
                        state.status = TripStatus.REVIEWING
                        if state.current_proposal:
                            response_content += "\n\n" + _format_proposal(state)

            else:
                # 单人模式
                state = await planner.extract_preferences(state, request.message, user_id)
                missing = state.preferences.missing_fields(rules.collection.required_fields)

                if missing:
                    state.status = TripStatus.COLLECTING
                    field_hints = {"origin": "出发地（城市）", "destination": "目的地", "budget": "预算（元）", "duration": "出行时长"}
                    ask_list = "、".join([field_hints.get(f, f) for f in missing])
                    response_content = f"好的，我还需要了解：{ask_list}，方便帮你规划行程 🗺️"
                    if long_term_prefilled:
                        response_content += "\n💡 已根据你的历史偏好预填了部分信息，但仍需补充以上内容"
                else:
                    state.status = TripStatus.PLANNING
                    response_content = "信息收集完毕！正在为你生成行程方案，请稍候..."
                    if long_term_prefilled:
                        response_content += "（已参考你的历史偏好 📚）"
                    state = await planner.generate_plan(state)
                    state.status = TripStatus.REVIEWING
                    if state.current_proposal:
                        response_content = _format_proposal(state)
                        timeout_min = rules.timeout.confirmation_timeout_min
                        state.confirmation_deadline = time.time() + timeout_min * 60
                        memory_store.set_confirmation_deadline(session_id, timeout_min)
                        response_content += f"\n\n⏰ 请在 {timeout_min} 分钟内确认，超时将自动关闭。"
                    else:
                        response_content = "方案生成遇到问题，请重试。"

        elif state.status in (TripStatus.NEGOTIATING, TripStatus.PARTIAL_CONSENSUS):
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
                    response_content += "\n\n" + _format_proposal(state)
            else:
                response_content += f"\n共识进度：{state.consensus.consensus_dimensions or '尚未达成任何共识'}"

        elif state.status == TripStatus.REVIEWING:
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
                    response_content += "\n\n" + _format_proposal(state)

                # V3: 学习用户偏好
                if rules.long_term_memory.enabled:
                    long_term_memory.learn_from_session(user_id, state.model_dump())
                    # 检测偏好漂移
                    if rules.long_term_memory.drift_detection:
                        drift = long_term_memory.detect_preference_drift(
                            user_id, state.preferences.model_dump()
                        )
                        if drift:
                            response_content += f"\n📊 注意到你的偏好有变化：{list(drift.keys())}"

            elif any(kw in user_msg for kw in ["不行", "不好", "重新", "改", "换一个"]):
                if state.revision_count < state.max_revisions:
                    state.revision_count += 1
                    state.status = TripStatus.PLANNING
                    response_content = f"好的，我来调整方案（第 {state.revision_count} 次修改）..."

                    if len(state.get_active_participants()) >= 2:
                        state = await coordinator.run_negotiation_round(state)
                        state = await coordinator.generate_final_plan(state)
                    else:
                        state = await planner.generate_plan(state)

                    state.status = TripStatus.REVIEWING
                    if state.current_proposal:
                        response_content += "\n\n" + _format_proposal(state)
                else:
                    response_content = "已到达最大修改次数，请明确告诉我需要调整哪些方面？"

            elif any(kw in user_msg for kw in ["取消", "算了", "不去了"]):
                state.status = TripStatus.IDLE
                response_content = "好的，已取消本次规划。"

            else:
                state = await planner.extract_preferences(state, request.message, user_id)
                state.status = TripStatus.PLANNING
                if len(state.get_active_participants()) >= 2:
                    state = await coordinator.generate_final_plan(state)
                else:
                    state = await planner.generate_plan(state)
                state.status = TripStatus.REVIEWING
                if state.current_proposal:
                    response_content = "📝 已根据补充信息更新方案：\n\n" + _format_proposal(state)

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

    # V3: 保存方案历史
    if state.current_proposal:
        memory_store.save_plan_history(session_id, {
            "proposal": state.current_proposal.model_dump(),
            "evaluation": state.evaluation_record.model_dump() if state.evaluation_record else None,
            "review_approved": state.review_approved,
            "timestamp": time.time(),
        })

    # 构建 reflection summary
    reflection_summary = ""
    if state.reflection_records:
        last_ref = state.reflection_records[-1]
        reflection_summary = f"自检{last_ref.iteration}轮, 修复{last_ref.auto_fixes_applied}项"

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
        review_approved=state.review_approved,
        evaluation_score=state.evaluation_record.total_score if state.evaluation_record else None,
        evaluation_grade=state.evaluation_record.grade if state.evaluation_record else "",
        reflection_summary=reflection_summary,
        long_term_prefilled=long_term_prefilled,
    )


# ============================================================
# /join 路由
# ============================================================

_JOINABLE_STATUS = (
    TripStatus.COLLECTING, TripStatus.NEGOTIATING, TripStatus.PARTIAL_CONSENSUS,
    TripStatus.FULL_CONSENSUS, TripStatus.REVIEWING,
)


@app.post("/join", response_model=ChatResponse)
async def join_session(request: JoinRequest):
    saved_state = memory_store.get_session(request.session_id)
    if not saved_state:
        raise HTTPException(status_code=404, detail="会话不存在，请先发起一次对话")

    state = TripState(**saved_state)

    if state.status not in _JOINABLE_STATUS:
        raise HTTPException(status_code=400, detail=f"当前状态「{state.status.value}」不允许新成员加入")

    if request.user_id in state.participants:
        raise HTTPException(status_code=400, detail=f"用户 {request.user_id} 已在会话中")

    # 微信内容安全审核（未配置 APPID 时自动放行）
    if request.message:
        if not await msg_sec_check(request.message):
            raise HTTPException(status_code=400, detail="内容包含违规信息，请修改后重试")

    participant = state.add_participant(request.user_id, request.display_name)
    state.add_message("system", f"👋 {request.display_name or request.user_id} 加入了规划", request.user_id)
    if request.message:
        state = await planner.extract_preferences(state, request.message, request.user_id)

    if state.status in (TripStatus.FULL_CONSENSUS, TripStatus.REVIEWING):
        state.status = TripStatus.NEGOTIATING
        state.current_proposal = None
        state.consensus = ConsensusTracker()
        state.confirmation_deadline = None
        state.review_approved = False

        if request.message:
            state = await coordinator.run_negotiation_round(state)
            if state.consensus.is_full_consensus:
                state.status = TripStatus.FULL_CONSENSUS
                response_content = f"✅ {participant.display_name} 已加入！已重新协商并达成完全共识，正在生成方案..."
                state = await coordinator.generate_final_plan(state)
                state.status = TripStatus.REVIEWING
                if state.current_proposal:
                    response_content += "\n\n" + _format_proposal(state)
            else:
                response_content = f"✅ {participant.display_name} 已加入！已重新协商并纳入你的偏好，继续协商中..."
        else:
            response_content = f"✅ {participant.display_name} 已加入！请描述你的出行偏好。"
    else:
        response_content = (
            f"✅ {participant.display_name} 已加入！"
            + ("偏好已记录。" if request.message else "请描述你的出行偏好。")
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
        review_approved=state.review_approved,
        evaluation_score=state.evaluation_record.total_score if state.evaluation_record else None,
        evaluation_grade=state.evaluation_record.grade if state.evaluation_record else "",
    )


# ============================================================
# 辅助接口
# ============================================================

@app.get("/health")
async def health_check():
    cb = get_circuit_breaker()
    return {
        "status": "running",
        "version": "3.0.0",
        "model": MODEL_NAME,
        "memory_backend": memory_store.backend if memory_store else "unknown",
        "active_sessions": len(memory_store.list_sessions()) if memory_store else 0,
        "agents": ["planner", "coordinator", "reviewer"],
        "tools_count": len(planner.tool_router.list_tools()) if planner else 0,
        "v3_features": {
            "reflection": rules.reflection.enabled,
            "reviewer": rules.reviewer.enabled,
            "evaluation": rules.evaluation.enabled,
            "long_term_memory": rules.long_term_memory.enabled,
            "circuit_breaker": rules.circuit_breaker.enabled,
            "prompt_versioning": True,
        },
        "circuit_breaker_status": cb.get_status() if rules.circuit_breaker.enabled else {},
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
                "review_approved": state_data.get("review_approved", False),
                "evaluation_score": state_data.get("evaluation_record", {}).get("total_score") if state_data.get("evaluation_record") else None,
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
        return {
            "tools": planner.tool_router.list_tools(),
            "stats": planner.tool_router.get_tool_stats(),
        }
    return []


@app.get("/metrics")
async def get_metrics_endpoint():
    return get_metrics().get_all()


@app.get("/prompts")
async def list_prompts_endpoint():
    """V3: 列出 Prompt 版本"""
    pm = get_prompt_manager()
    return pm.list_versions()


@app.post("/prompts/{name}/switch")
async def switch_prompt_version(name: str, version: str):
    """V3: 切换 Prompt 版本"""
    pm = get_prompt_manager()
    pm.set_active(name, version)
    return {"status": "ok", "name": name, "version": version}


@app.get("/evaluation/{session_id}")
async def get_evaluation(session_id: str):
    """V3: 获取方案评估详情"""
    state_data = memory_store.get_session(session_id)
    if not state_data:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "evaluation": state_data.get("evaluation_record"),
        "reviews": state_data.get("review_records", []),
        "reflections": state_data.get("reflection_records", []),
    }


# ============================================================
# 辅助函数
# ============================================================

def _format_proposal(state: TripState) -> str:
    """格式化方案（V3 含评估信息）"""
    proposal = state.current_proposal
    if not proposal:
        return ""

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

    # V3: 评估信息
    if state.review_approved:
        lines.append("")
        lines.append("✅ 已通过独立审查")
    if state.evaluation_record:
        lines.append(f"📊 方案评分: {state.evaluation_record.total_score:.1f}/10 ({state.evaluation_record.grade})")
    if state.reflection_records:
        last = state.reflection_records[-1]
        lines.append(f"🔍 自检: {last.iteration}轮迭代, 修复{last.auto_fixes_applied}项")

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


def _on_session_expired(session_id: str):
    """V3: Session 过期回调"""
    logger.info(f"🗑️ Session {session_id} 已过期（Redis TTL）")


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
