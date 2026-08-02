"""
V3 Long-term Memory

用户历史偏好学习模块。

功能：
1. 从多次会话中学习用户偏好模式
2. 预填充偏好（减少追问轮次）
3. 偏好漂移检测（发现用户偏好变化）
"""

import time
import logging
from typing import Optional, Dict, Any, List

from memory.store import get_memory_store

logger = logging.getLogger(__name__)


class LongTermMemory:
    """
    长期记忆管理器

    存储结构：
    {
        "user_id": "xxx",
        "preferences": {
            "preferred_destinations": ["杭州", "成都"],
            "avg_budget": 500,
            "budget_range": [200, 800],
            "preferred_duration": "2天",
            "activity_preferences": ["美食", "自然风光"],
            "constraints": ["不住青旅"],
            "last_active": 1234567890,
            "session_count": 5
        }
    }
    """

    def __init__(self, store=None):
        self._store = store or get_memory_store()

    def learn_from_session(self, user_id: str, state_data: Dict) -> bool:
        """
        从完成的会话中学习用户偏好

        触发条件：会话状态为 DELIVERED 或 CONFIRMED
        """
        if not user_id:
            return False

        prefs = state_data.get("preferences", {})
        if not prefs.get("destination"):
            return False

        # 获取现有长期偏好
        existing = self._store.get_user_preference(user_id) or {"user_id": user_id, "preferences": {}}
        long_prefs = existing.get("preferences", {})

        # 更新偏好模式
        updated = self._update_preference_patterns(long_prefs, prefs, state_data)

        # 保存
        return self._store.save_user_preference(user_id, updated)

    def get_user_profile(self, user_id: str) -> Optional[Dict]:
        """获取用户画像（长期偏好）"""
        data = self._store.get_user_preference(user_id)
        if data:
            return data.get("preferences", {})
        return None

    def prefill_preferences(self, user_id: str) -> Dict:
        """
        预填充用户偏好（基于历史）

        返回可以预填的偏好字段，减少追问轮次
        """
        profile = self.get_user_profile(user_id)
        if not profile:
            return {}

        result = {}

        # 最常用目的地
        dests = profile.get("preferred_destinations", [])
        if dests:
            result["destination"] = dests[0]

        # 平均预算
        avg_budget = profile.get("avg_budget")
        if avg_budget:
            result["budget"] = avg_budget

        # 常用时长
        duration = profile.get("preferred_duration")
        if duration:
            result["duration"] = duration

        # 活动偏好
        activities = profile.get("activity_preferences", [])
        if activities:
            result["preferences"] = activities[:3]

        logger.info(f"📚 长期记忆预填充: user={user_id}, fields={list(result.keys())}")
        return result

    def detect_preference_drift(self, user_id: str, current_prefs: Dict) -> Dict:
        """
        检测偏好漂移

        对比当前偏好与长期画像，发现显著变化
        """
        profile = self.get_user_profile(user_id)
        if not profile:
            return {}

        drift = {}

        # 预算漂移
        historical_avg = profile.get("avg_budget", 0)
        current_budget = current_prefs.get("budget", 0)
        if historical_avg and current_budget:
            drift_ratio = abs(current_budget - historical_avg) / historical_avg
            if drift_ratio > 0.5:
                drift["budget"] = {
                    "historical": historical_avg,
                    "current": current_budget,
                    "change": "+↑" if current_budget > historical_avg else "↓",
                }

        # 目的地漂移
        preferred = profile.get("preferred_destinations", [])
        current_dest = current_prefs.get("destination", "")
        if preferred and current_dest and current_dest not in preferred:
            drift["destination"] = {
                "historical": preferred,
                "current": current_dest,
            }

        if drift:
            logger.info(f"📊 偏好漂移检测: user={user_id}, drift={list(drift.keys())}")

        return drift

    def _update_preference_patterns(self, long_prefs: Dict, session_prefs: Dict, state_data: Dict) -> Dict:
        """更新偏好模式（增量学习）"""
        updated = dict(long_prefs)

        # 目的地频率追踪
        dests = updated.get("preferred_destinations", [])
        current_dest = session_prefs.get("destination")
        if current_dest and current_dest not in dests:
            dests.insert(0, current_dest)
            dests = dests[:5]  # 保留最近 5 个
        elif current_dest and current_dest in dests:
            # 移到最前
            dests.remove(current_dest)
            dests.insert(0, current_dest)
        updated["preferred_destinations"] = dests

        # 预算移动平均
        current_budget = session_prefs.get("budget", 0)
        if current_budget:
            session_count = updated.get("session_count", 0)
            old_avg = updated.get("avg_budget", 0)
            if old_avg and session_count > 0:
                new_avg = (old_avg * session_count + current_budget) / (session_count + 1)
            else:
                new_avg = current_budget
            updated["avg_budget"] = new_avg
            updated["session_count"] = session_count + 1

        # 时长偏好
        duration = session_prefs.get("duration")
        if duration:
            updated["preferred_duration"] = duration

        # 活动偏好合并
        activities = session_prefs.get("preferences", [])
        if activities:
            existing_acts = set(updated.get("activity_preferences", []))
            existing_acts.update(activities)
            updated["activity_preferences"] = list(existing_acts)[:10]

        # 约束条件
        constraints = session_prefs.get("constraints", [])
        if constraints:
            existing_cons = set(updated.get("constraints", []))
            existing_cons.update(constraints)
            updated["constraints"] = list(existing_cons)[:5]

        updated["last_active"] = time.time()

        return updated
