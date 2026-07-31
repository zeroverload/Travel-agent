"""
Memory 存储层（V2）
Redis（主）+ 内存（降级）双模式。

V2 增强：
- TTL 超时回调（通过 Redis Keyspace Notifications 或轮询）
- 确认截止时间追踪
- 会话级锁支持
"""

import json
import time
import logging
import threading
from typing import Optional, Dict, Any, List, Callable

from config.rules import get_rules

logger = logging.getLogger(__name__)

_store = None


class MemoryStore:
    """统一的 Memory 存储接口"""

    def __init__(self, use_redis: bool = True, redis_url: Optional[str] = None):
        self._use_redis = use_redis
        self._redis = None
        self._memory_cache: Dict[str, Dict] = {}
        self._ttl_hours = get_rules().timeout.session_ttl_hours
        self._timeout_callbacks: List[Callable] = []
        self._poll_thread = None
        self._running = False

        if use_redis:
            try:
                import redis
                self._redis = redis.from_url(
                    redis_url or "redis://localhost:6379/0",
                    decode_responses=True,
                )
                self._redis.ping()
                logger.info("✅ Redis 连接成功")
            except Exception as e:
                logger.warning(f"⚠️ Redis 连接失败，降级到内存存储: {e}")
                self._redis = None
                self._use_redis = False

    @property
    def backend(self) -> str:
        return "redis" if self._redis else "memory"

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
    # V2: 确认超时管理
    # ============================================================

    def set_confirmation_deadline(self, session_id: str, timeout_minutes: int) -> bool:
        """设置确认截止时间"""
        key = f"trip:confirm_deadline:{session_id}"
        deadline = time.time() + timeout_minutes * 60

        if self._redis:
            try:
                self._redis.setex(key, timeout_minutes * 60, str(deadline))
                return True
            except Exception as e:
                logger.error(f"Redis set deadline 失败: {e}")
        return False

    def check_confirmation_timeout(self, session_id: str) -> bool:
        """检查是否超时，返回 True 表示已超时"""
        key = f"trip:confirm_deadline:{session_id}"

        if self._redis:
            try:
                val = self._redis.get(key)
                if val is None:
                    return True  # key 已过期 → 超时
                deadline = float(val)
                return time.time() > deadline
            except Exception as e:
                logger.error(f"Redis check deadline 失败: {e}")
                return False
        return False

    def register_timeout_callback(self, callback: Callable):
        """注册超时回调"""
        self._timeout_callbacks.append(callback)

    def start_timeout_polling(self, interval_sec: int = 30):
        """启动超时轮询（内存模式用）"""
        if self._running:
            return
        self._running = True

        def _poll():
            while self._running:
                try:
                    for sid in self.list_sessions():
                        state_data = self.get_session(sid)
                        if not state_data:
                            continue
                        deadline = state_data.get("confirmation_deadline")
                        if deadline and time.time() > deadline:
                            logger.info(f"Session {sid} 确认超时")
                            for cb in self._timeout_callbacks:
                                try:
                                    cb(sid)
                                except Exception as e:
                                    logger.error(f"超时回调异常: {e}")
                except Exception as e:
                    logger.error(f"超时轮询异常: {e}")
                time.sleep(interval_sec)

        self._poll_thread = threading.Thread(target=_poll, daemon=True)
        self._poll_thread.start()

    def stop_timeout_polling(self):
        self._running = False


def get_memory_store(use_redis: bool = True, redis_url: Optional[str] = None) -> MemoryStore:
    global _store
    if _store is None:
        _store = MemoryStore(use_redis=use_redis, redis_url=redis_url)
    return _store
