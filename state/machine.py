"""
状态机实现
使用 LangGraph StateGraph 定义状态流转。

V1 状态流：
IDLE → COLLECTING → PLANNING → REVIEWING → CONFIRMED → DELIVERED
                          ↑           │
                          └───────────┘ (revision)
"""

import json
import logging
from typing import Any, Dict, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from .models import TripState, TripStatus, Proposal
from config.rules import get_rules

logger = logging.getLogger(__name__)


# ============================================================
# 节点函数
# ============================================================

def collect_preferences(state: dict) -> dict:
    """
    收集偏好节点：
    - 解析用户最新消息中的偏好信息
    - 判断是否收集完毕
    - 如果完毕，流转到 planning
    """
    current_state = TripState(**state)
    rules = get_rules()

    # 记录当前状态
    current_state.status = TripStatus.COLLECTING
    current_state.touch()

    logger.info(f"[{current_state.trace_id}] collecting - prefs: {current_state.preferences.model_dump()}")

    return current_state.model_dump()


def plan_trip(state: dict) -> dict:
    """
    规划方案节点：
    - 根据偏好调用工具获取信息
    - 生成行程方案
    - 流转到 reviewing
    """
    current_state = TripState(**state)
    current_state.status = TripStatus.PLANNING
    current_state.touch()

    logger.info(f"[{current_state.trace_id}] planning for {current_state.preferences.destination}")

    return current_state.model_dump()


def review_proposal(state: dict) -> dict:
    """
    方案审查节点：
    - 展示方案给用户
    - 等待反馈
    """
    current_state = TripState(**state)
    current_state.status = TripStatus.REVIEWING
    current_state.touch()

    logger.info(f"[{current_state.trace_id}] reviewing proposal")

    return current_state.model_dump()


def confirm(state: dict) -> dict:
    """确认节点"""
    current_state = TripState(**state)
    current_state.status = TripStatus.CONFIRMED
    current_state.touch()

    logger.info(f"[{current_state.trace_id}] confirmed")

    return current_state.model_dump()


def deliver(state: dict) -> dict:
    """交付节点"""
    current_state = TripState(**state)
    current_state.status = TripStatus.DELIVERED
    current_state.touch()

    logger.info(f"[{current_state.trace_id}] delivered")

    return current_state.model_dump()


# ============================================================
# 路由函数（条件边）
# ============================================================

def route_after_collecting(state: dict) -> str:
    """
    收集后路由：判断信息是否充足
    - 充足 → planning
    - 不充足 → 继续 collecting（返回 END 等用户输入，但保持 collecting 状态）
    """
    current_state = TripState(**state)
    rules = get_rules()

    if current_state.preferences.is_complete(rules.collection.required_fields):
        logger.info(f"[{current_state.trace_id}] preferences complete → planning")
        return "planning"
    else:
        missing = current_state.preferences.missing_fields(rules.collection.required_fields)
        logger.info(f"[{current_state.trace_id}] missing fields: {missing} → wait for user")
        return "wait_for_user"


def route_after_reviewing(state: dict) -> str:
    """
    审查后路由：根据用户反馈决定下一步
    - 确认 → confirmed
    - 修改 → planning（重新规划，revision_count + 1）
    - 重新收集 → collecting
    """
    current_state = TripState(**state)

    # 检查最后一条用户消息中的意图
    if not current_state.messages:
        return "wait_for_user"

    last_msg = current_state.messages[-1].get("content", "").lower()

    # 简单意图识别（V1 用关键词，V2 用 LLM）
    confirm_keywords = ["确认", "好的", "可以", "没问题", "确定", "就这样", "ok", "好"]
    reject_keywords = ["不行", "不好", "重新", "改", "换一个", "不满意"]
    cancel_keywords = ["取消", "算了", "不去了"]

    if any(kw in last_msg for kw in confirm_keywords):
        return "confirmed"
    elif any(kw in last_msg for kw in cancel_keywords):
        return "idle"
    elif any(kw in last_msg for kw in reject_keywords):
        if current_state.revision_count >= current_state.max_revisions:
            logger.warning(f"[{current_state.trace_id}] max revisions reached")
            return "wait_for_user"  # 达到最大修改次数，等待用户明确指示
        current_state.revision_count += 1
        return "planning"
    else:
        return "wait_for_user"


# ============================================================
# 构建状态图
# ============================================================

def build_graph():
    """
    构建 LangGraph 状态图
    """
    workflow = StateGraph(dict)

    # 添加节点
    workflow.add_node("idle", lambda state: {**state, "status": TripStatus.IDLE.value})
    workflow.add_node("collecting", collect_preferences)
    workflow.add_node("planning", plan_trip)
    workflow.add_node("reviewing", review_proposal)
    workflow.add_node("confirmed", confirm)
    workflow.add_node("delivered", deliver)

    # 入口
    workflow.add_edge(START, "collecting")

    # 条件边：collecting 后判断信息是否完整
    workflow.add_conditional_edges(
        "collecting",
        route_after_collecting,
        {
            "planning": "planning",
            "wait_for_user": END,  # 等待用户输入
        }
    )

    # planning → reviewing
    workflow.add_edge("planning", "reviewing")

    # 条件边：reviewing 后根据用户反馈决定
    workflow.add_conditional_edges(
        "reviewing",
        route_after_reviewing,
        {
            "confirmed": "confirmed",
            "planning": "planning",
            "idle": "idle",
            "wait_for_user": END,
        }
    )

    # confirmed → delivered → END
    workflow.add_edge("confirmed", "delivered")
    workflow.add_edge("delivered", END)

    return workflow


def get_compiled_graph():
    """
    获取编译后的图（带内存 checkpointer）
    """
    workflow = build_graph()
    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)
