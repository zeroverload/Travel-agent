"""
Memory 存储层（V3）

Redis（主）+ 内存（降级）双模式。

V3 增强：
- 基于 Redis Keyspace Notifications 的 TTL 事件驱动回调
- 独立 deadline 追踪集合（ZSET），轮询 + 事件双保险
- 会话过期 / 确认超时 分类回调
- 长期偏好持久化（Long-term Memory 支持）
"""

import json
import time
import logging
import threading
from typing import Optional, Dict, Any, List, Callable, Set

from config.rules import get_rules

logger = logging.getLogger(__name__)

_store = None


class MemoryStore:
    """统一的 Memory 存储接口"""

    def __init__(self, use_redis: bool = True, redis_url: Optional[str] = None):
        self._use_redis = use_redis
        self._redis = None
        self._redis_pubsub = None
        self._memory_cache: Dict[str, Dict] = {}
        self._ttl_hours = get_rules().timeout.session_ttl_hours
        self._timeout_callbacks: List[Callable] = []
        self._session_expiry_callbacks: List[Callable] = []
        self._poll_thread = None
        self._pubsub_thread = None
        self._running = False

        # V3: deadline 追踪（ZSET: score=deadline_timestamp, member=session_id）
        self._deadline_set: Set[str] = set()  # 内存模式下的 deadline 追踪

        if use_redis:
            try:
                import redis
                self._redis = redis.from_url(
                    redis_url or "redis://localhost:6379/0",
                    decode_responses=True,
                )
                self._redis.ping()
                logger.info("✅ Redis 连接成功")
                # 启用 keyspace notifications（EX = 过期事件 + keyevent events）
                try:
                    self._redis.config_set("notify-keyspace-events", "Ex")
                    logger.info("✅ Redis keyspace notifications 已启用")
                except Exception as e:
                    logger.warning(f"⚠️ 无法启用 keyspace notifications（需要 redis.conf 配置）: {e}")
            except Exception as e:
                logger.warning(f"⚠️ Redis 连接失败，降级到内存存储: {e}")
                self._redis = None
                self._use_redis = False

    @property
    def backend(self) -> str:
        return "redis" if self._redis else "memory"

    # ============================================================
    # 基础 Session CRUD
    # ============================================================

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        key = f"trip:session:{session_id}"
        if self._redis:
            try:
                data = self._redis.get(key)
                if data:
                    return json.loads(data)
                return None
            except Exception as e:
                logger.error(f"Redis GET 失败: {e}")
                return self._memory_cache.get(key)
        else:
            return self._memory_cache.get(key)

    def set_session(self, session_id: str, state: Dict[str, Any]) -> bool:
        key = f"trip:session:{session_id}"
        state["updated_at"] = time.time()
        data = json.dumps(state, ensure_ascii=False)

        if self._redis:
            try:
                ttl_sec = int(self._ttl_hours * 3600)
                self._redis.setex(key, ttl_sec, data)
                return True
            except Exception as e:
                logger.error(f"Redis SET 失败: {e}")
                self._memory_cache[key] = json.loads(data)
                return False
        else:
            self._memory_cache[key] = json.loads(data)
            return True

    def delete_session(self, session_id: str) -> bool:
        key = f"trip:session:{session_id}"
        # 同时清理 deadline 追踪
        self._remove_deadline(session_id)

        if self._redis:
            try:
                return bool(self._redis.delete(key))
            except Exception as e:
                logger.error(f"Redis DELETE 失败: {e}")
                self._memory_cache.pop(key, None)
                return False
        else:
            return self._memory_cache.pop(key, None) is not None

    def list_sessions(self) -> list:
        if self._redis:
            try:
                keys = self._redis.keys("trip:session:*")
                return [k.replace("trip:session:", "") for k in keys]
            except Exception:
                return list(self._memory_cache.keys())
        else:
            return [k.replace("trip:session:", "") for k in self._memory_cache.keys()]

    def get_session_ttl(self, session_id: str) -> int:
        """获取 session 剩余 TTL（秒），-1=无TTL，-2=key不存在"""
        key = f"trip:session:{session_id}"
        if self._redis:
            try:
                return self._redis.ttl(key)
            except Exception:
                return -2
        else:
            return -1 if key in self._memory_cache else -2

    def refresh_session_ttl(self, session_id: str) -> bool:
        """重置 session TTL（续期）"""
        key = f"trip:session:{session_id}"
        ttl_sec = int(self._ttl_hours * 3600)
        if self._redis:
            try:
                return bool(self._redis.expire(key, ttl_sec))
            except Exception:
                return False
        return True

    # ============================================================
    # Proposal 快捷方法
    # ============================================================

    def get_proposal(self, session_id: str) -> Optional[Dict]:
        state = self.get_session(session_id)
        if state:
            return state.get("current_proposal")
        return None

    def save_proposal(self, session_id: str, proposal: Dict) -> bool:
        state = self.get_session(session_id) or {"session_id": session_id}
        state["current_proposal"] = proposal
        return self.set_session(session_id, state)

    # ============================================================
    # V3: 确认超时管理（完善版）
    # ============================================================

    def set_confirmation_deadline(self, session_id: str, timeout_minutes: int) -> bool:
        """
        设置确认截止时间。

        V3 改进：
        1. 同时写入 Redis ZSET（score=deadline时间戳）用于轮询检测
        2. 写入独立 Redis key（TTL=timeout_minutes*60），利用 keyspace notification 触发回调
        3. 双保险：即使 keyspace notification 不可用，轮询也能兜底
        """
        deadline = time.time() + timeout_minutes * 60
        deadline_key = f"trip:confirm_deadline:{session_id}"

        if self._redis:
            try:
                # 1. 写入独立 deadline key（带精确 TTL）
                self._redis.setex(deadline_key, timeout_minutes * 60, str(deadline))
                # 2. 写入 ZSET 用于轮询
                self._redis.zadd("trip:deadline_tracker", {session_id: deadline})
                logger.info(f"✅ Deadline 设置: session={session_id}, timeout={timeout_minutes}min")
                return True
            except Exception as e:
                logger.error(f"Redis set deadline 失败: {e}")
                # 降级到内存追踪
                self._deadline_set.add(session_id)
                return False
        else:
            self._deadline_set.add(session_id)
            return True

    def check_confirmation_timeout(self, session_id: str) -> bool:
        """检查是否超时，返回 True 表示已超时"""
        deadline_key = f"trip:confirm_deadline:{session_id}"

        if self._redis:
            try:
                val = self._redis.get(deadline_key)
                if val is None:
                    return True  # key 已过期 → 超时
                deadline = float(val)
                return time.time() > deadline
            except Exception as e:
                logger.error(f"Redis check deadline 失败: {e}")
                return False
        else:
            # 内存模式：检查 session 数据中的 deadline
            state = self._memory_cache.get(f"trip:session:{session_id}")
            if state:
                deadline = state.get("confirmation_deadline")
                if deadline:
                    return time.time() > deadline
            return session_id not in self._deadline_set

    def _remove_deadline(self, session_id: str):
        """清理 deadline 追踪数据"""
        deadline_key = f"trip:confirm_deadline:{session_id}"
        self._deadline_set.discard(session_id)
        if self._redis:
            try:
                self._redis.delete(deadline_key)
                self._redis.zrem("trip:deadline_tracker", session_id)
            except Exception:
                pass

    def register_timeout_callback(self, callback: Callable):
        """注册确认超时回调"""
        self._timeout_callbacks.append(callback)

    def register_session_expiry_callback(self, callback: Callable):
        """注册会话过期回调（Redis TTL 到期时触发）"""
        self._session_expiry_callbacks.append(callback)

    # ============================================================
    # V3: 超时轮询（轮询 + 事件双保险）
    # ============================================================

    def start_timeout_polling(self, interval_sec: int = 15):
        """
        启动超时轮询。

        V3 改进：
        1. 轮询间隔缩短到 15s（原 30s）
        2. 同时检查 Redis ZSET（deadline_tracker）和 session 内字段
        3. 超时后立即清理 deadline 数据，避免重复触发
        4. 启动 keyspace notification 监听线程（如果 Redis 可用）
        """
        if self._running:
            return
        self._running = True

        # 启动 keyspace notification 监听（Redis 模式）
        if self._redis:
            self._start_keyspace_listener()

        # 启动轮询线程
        self._poll_thread = threading.Thread(target=self._poll_loop, args=(interval_sec,), daemon=True)
        self._poll_thread.start()
        logger.info(f"✅ 超时轮询已启动 (interval={interval_sec}s)")

    def _poll_loop(self, interval_sec: int):
        """轮询主循环"""
        while self._running:
            try:
                self._check_deadlines()
                self._check_expired_sessions()
            except Exception as e:
                logger.error(f"超时轮询异常: {e}")
            time.sleep(interval_sec)

    def _check_deadlines(self):
        """检查确认超时"""
        expired_sessions = []

        if self._redis:
            try:
                # 从 ZSET 获取所有已超时的 deadline
                now = time.time()
                expired = self._redis.zrangebyscore("trip:deadline_tracker", "-inf", now)
                expired_sessions = expired if expired else []
            except Exception as e:
                logger.error(f"Redis ZSET 查询失败: {e}")
                # 降级：遍历所有 session
                expired_sessions = self._fallback_check_deadlines()
        else:
            # 内存模式
            expired_sessions = self._fallback_check_deadlines()

        # 触发回调
        for sid in expired_sessions:
            logger.info(f"⏰ Session {sid} 确认超时")
            self._remove_deadline(sid)
            for cb in self._timeout_callbacks:
                try:
                    cb(sid)
                except Exception as e:
                    logger.error(f"超时回调异常: {e}")

    def _fallback_check_deadlines(self) -> List[str]:
        """降级检查：遍历所有 session 的 deadline 字段"""
        expired = []
        for sid in self.list_sessions():
            state_data = self.get_session(sid)
            if not state_data:
                continue
            deadline = state_data.get("confirmation_deadline")
            if deadline and time.time() > deadline:
                expired.append(sid)
        return expired

    def _check_expired_sessions(self):
        """
        检查 session 整体过期（Redis TTL 到期后数据丢失的情况）。
        用于触发 session_expiry_callback（如清理长期记忆中无关联的临时数据）。
        """
        # 这个检查主要用于日志和统计，因为 Redis key 过期后数据已经丢失
        # 无法再获取 session 数据来触发常规回调
        pass

    def _start_keyspace_listener(self):
        """启动 Redis keyspace notification 监听线程"""
        if not self._redis:
            return

        def _listen():
            try:
                pubsub = self._redis.pubsub()
                # 监听 keyevent 过期事件（只监听 trip: 前缀的 key）
                pubsub.psubscribe("__keyevent@0__:expired")
                self._redis_pubsub = pubsub
                logger.info("✅ Redis keyspace listener 已启动")

                for message in pubsub.listen():
                    if not self._running:
                        break
                    if message["type"] != "pmessage":
                        continue

                    channel = message.get("channel", "")
                    key = message.get("data", "")

                    # 处理 deadline key 过期
                    if isinstance(key, str) and key.startswith("trip:confirm_deadline:"):
                        sid = key.replace("trip:confirm_deadline:", "")
                        logger.info(f"⏰ [Keyspace] Session {sid} deadline key 已过期")
                        self._remove_deadline(sid)
                        for cb in self._timeout_callbacks:
                            try:
                                cb(sid)
                            except Exception as e:
                                logger.error(f"Keyspace 回调异常: {e}")

                    # 处理 session key 过期
                    elif isinstance(key, str) and key.startswith("trip:session:"):
                        sid = key.replace("trip:session:", "")
                        logger.info(f"🗑️ [Keyspace] Session {sid} 已过期（Redis TTL）")
                        self._remove_deadline(sid)
                        for cb in self._session_expiry_callbacks:
                            try:
                                cb(sid)
                            except Exception as e:
                                logger.error(f"Session 过期回调异常: {e}")

            except Exception as e:
                logger.error(f"Redis keyspace listener 异常: {e}")

        t = threading.Thread(target=_listen, daemon=True, name="redis-keyspace-listener")
        t.start()
        self._pubsub_thread = t

    def stop_timeout_polling(self):
        self._running = False
        if self._redis_pubsub:
            try:
                self._redis_pubsub.punsubscribe()
                self._redis_pubsub.close()
            except Exception:
                pass

    # ============================================================
    # V3: 长期偏好存储
    # ============================================================

    def save_user_preference(self, user_id: str, preferences: Dict[str, Any]) -> bool:
        """保存用户长期偏好"""
        key = f"trip:user_pref:{user_id}"
        data = json.dumps({
            "user_id": user_id,
            "preferences": preferences,
            "updated_at": time.time(),
        }, ensure_ascii=False)

        if self._redis:
            try:
                # 长期偏好不设 TTL（或设 30 天）
                self._redis.setex(key, 30 * 24 * 3600, data)
                return True
            except Exception as e:
                logger.error(f"Redis save user pref 失败: {e}")
                return False
        else:
            self._memory_cache[key] = json.loads(data)
            return True

    def get_user_preference(self, user_id: str) -> Optional[Dict[str, Any]]:
        """获取用户长期偏好"""
        key = f"trip:user_pref:{user_id}"
        if self._redis:
            try:
                data = self._redis.get(key)
                if data:
                    return json.loads(data)
                return None
            except Exception:
                return self._memory_cache.get(key)
        else:
            return self._memory_cache.get(key)

    def update_user_preference(self, user_id: str, updates: Dict[str, Any]) -> bool:
        """增量更新用户偏好（合并）"""
        existing = self.get_user_preference(user_id) or {"user_id": user_id, "preferences": {}}
        prefs = existing.get("preferences", {})
        prefs.update(updates)
        return self.save_user_preference(user_id, prefs)

    # ============================================================
    # V3: 方案历史（用于评估和反思）
    # ============================================================

    def save_plan_history(self, session_id: str, plan_data: Dict) -> bool:
        """保存方案到历史（用于评估）"""
        key = f"trip:plan_history:{session_id}"
        data = json.dumps(plan_data, ensure_ascii=False)
        if self._redis:
            try:
                self._redis.setex(key, 7 * 24 * 3600, data)  # 7 天
                return True
            except Exception:
                return False
        else:
            self._memory_cache[key] = json.loads(data)
            return True

    def get_plan_history(self, session_id: str) -> Optional[Dict]:
        """获取方案历史"""
        key = f"trip:plan_history:{session_id}"
        if self._redis:
            try:
                data = self._redis.get(key)
                return json.loads(data) if data else None
            except Exception:
                return None
        else:
            return self._memory_cache.get(key)


def get_memory_store(use_redis: bool = True, redis_url: Optional[str] = None) -> MemoryStore:
    global _store
    if _store is None:
        _store = MemoryStore(use_redis=use_redis, redis_url=redis_url)
    return _store
