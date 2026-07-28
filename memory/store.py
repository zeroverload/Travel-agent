"""
Memory 存储层
支持 Redis（主）和内存（降级）双模式。

设计原则：
1. Redis 可用时优先 Redis，支持 TTL 和持久化
2. Redis 不可用时自动降级到内存 dict
3. 统一接口，上层无感知
4. Session TTL 默认 24h（可配置）
"""

import json
import time
import logging
from typing import Optional, Dict, Any
from config.rules import get_rules

logger = logging.getLogger(__name__)

# 全局单例
_store = None


class MemoryStore:
    """统一的 Memory 存储接口"""

    def __init__(self, use_redis: bool = True, redis_url: Optional[str] = None):
        self._use_redis = use_redis
        self._redis = None
        self._memory_cache: Dict[str, Dict] = {}  # 内存降级存储
        self._ttl_hours = get_rules().timeout.session_ttl_hours

        if use_redis:
            try:
                import redis
                self._redis = redis.from_url(
                    redis_url or "redis://localhost:6379/0",
                    decode_responses=True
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
        """获取 Session 状态"""
        key = f"trip:session:{session_id}"

        if self._redis:
            try:
                data = self._redis.get(key)
                if data:
                    return json.loads(data)
                return None
            except Exception as e:
                logger.error(f"Redis GET 失败: {e}")
                # 降级到内存
                return self._memory_cache.get(key)
        else:
            return self._memory_cache.get(key)

    def set_session(self, session_id: str, state: Dict[str, Any]) -> bool:
        """保存 Session 状态"""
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
                # 降级到内存
                self._memory_cache[key] = json.loads(data)
                return False
        else:
            self._memory_cache[key] = json.loads(data)
            return True

    def delete_session(self, session_id: str) -> bool:
        """删除 Session"""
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
        """列出所有活跃 Session"""
        if self._redis:
            try:
                keys = self._redis.keys("trip:session:*")
                return [k.replace("trip:session:", "") for k in keys]
            except Exception:
                return list(self._memory_cache.keys())
        else:
            return [k.replace("trip:session:", "") for k in self._memory_cache.keys()]

    # ---- 便捷方法 ----

    def get_proposal(self, session_id: str) -> Optional[Dict]:
        """获取当前方案"""
        state = self.get_session(session_id)
        if state:
            return state.get("current_proposal")
        return None

    def save_proposal(self, session_id: str, proposal: Dict) -> bool:
        """保存方案（更新 current_proposal 字段）"""
        state = self.get_session(session_id) or {"session_id": session_id}
        state["current_proposal"] = proposal
        return self.set_session(session_id, state)


def get_memory_store(use_redis: bool = True, redis_url: Optional[str] = None) -> MemoryStore:
    """获取全局 Memory 存储单例"""
    global _store
    if _store is None:
        _store = MemoryStore(use_redis=use_redis, redis_url=redis_url)
    return _store
