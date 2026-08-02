"""
V3 Circuit Breaker（熔断器）

三种状态：
- CLOSED：正常状态，请求正常通过
- OPEN：熔断状态，所有请求直接走 fallback
- HALF_OPEN：半开状态，允许少量探测请求

状态转换：
CLOSED → (连续失败 >= threshold) → OPEN
OPEN → (等待 recovery_timeout) → HALF_OPEN
HALF_OPEN → (探测成功) → CLOSED
HALF_OPEN → (探测失败) → OPEN
"""

import time
import logging
from enum import Enum
from typing import Dict, Callable, Optional
from dataclasses import dataclass, field

from config.rules import get_rules

logger = logging.getLogger(__name__)


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreakerEntry:
    """单个工具的熔断器状态"""
    name: str
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    last_failure_time: float = 0
    last_state_change: float = 0
    half_open_calls: int = 0

    @property
    def is_available(self) -> bool:
        rules = get_rules()
        if self.state == CircuitState.CLOSED:
            return True
        elif self.state == CircuitState.OPEN:
            # 检查是否应该进入 half_open
            elapsed = time.time() - self.last_failure_time
            if elapsed >= rules.circuit_breaker.recovery_timeout_sec:
                return True  # 允许探测
            return False
        elif self.state == CircuitState.HALF_OPEN:
            return self.half_open_calls < rules.circuit_breaker.half_open_max_calls
        return False


class CircuitBreakerRegistry:
    """熔断器注册表"""

    def __init__(self):
        self._breakers: Dict[str, CircuitBreakerEntry] = {}
        self._rules = get_rules()

    def get_or_create(self, name: str) -> CircuitBreakerEntry:
        if name not in self._breakers:
            self._breakers[name] = CircuitBreakerEntry(name=name)
        return self._breakers[name]

    def record_success(self, name: str):
        """记录成功"""
        entry = self.get_or_create(name)
        if entry.state == CircuitState.HALF_OPEN:
            # 半开状态探测成功 → 恢复
            entry.state = CircuitState.CLOSED
            entry.failure_count = 0
            entry.half_open_calls = 0
            entry.last_state_change = time.time()
            logger.info(f"🟢 熔断器 {name}: HALF_OPEN → CLOSED")
        elif entry.state == CircuitState.CLOSED:
            entry.failure_count = 0

    def record_failure(self, name: str):
        """记录失败"""
        entry = self.get_or_create(name)
        entry.failure_count += 1
        entry.last_failure_time = time.time()

        if entry.state == CircuitState.HALF_OPEN:
            # 半开状态探测失败 → 重新熔断
            entry.state = CircuitState.OPEN
            entry.half_open_calls = 0
            entry.last_state_change = time.time()
            logger.warning(f"🔴 熔断器 {name}: HALF_OPEN → OPEN")
        elif entry.state == CircuitState.CLOSED:
            if entry.failure_count >= self._rules.circuit_breaker.failure_threshold:
                entry.state = CircuitState.OPEN
                entry.last_state_change = time.time()
                logger.warning(
                    f"🔴 熔断器 {name}: CLOSED → OPEN "
                    f"(连续失败 {entry.failure_count} 次)"
                )

    def is_available(self, name: str) -> bool:
        """检查工具是否可用"""
        if not self._rules.circuit_breaker.enabled:
            return True
        entry = self.get_or_create(name)
        return entry.is_available

    def get_status(self) -> Dict[str, str]:
        """获取所有熔断器状态"""
        return {name: entry.state.value for name, entry in self._breakers.items()}

    def reset(self, name: str):
        """手动重置熔断器"""
        entry = self.get_or_create(name)
        entry.state = CircuitState.CLOSED
        entry.failure_count = 0
        entry.half_open_calls = 0
        entry.last_state_change = time.time()
        logger.info(f"🔄 熔断器 {name} 已手动重置")


# 全局单例
_circuit_breaker: Optional[CircuitBreakerRegistry] = None


def get_circuit_breaker() -> CircuitBreakerRegistry:
    global _circuit_breaker
    if _circuit_breaker is None:
        _circuit_breaker = CircuitBreakerRegistry()
    return _circuit_breaker
