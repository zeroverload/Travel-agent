"""
Observability - 轻量可观测性方案

V1 实现：
1. TraceID 贯穿全链路
2. 结构化 JSON 日志
3. 基础 Metrics 计数器（内存存储，通过 /metrics 暴露）
4. Span 上下文管理

设计原则：
- 轻量，不引入 Prometheus/OpenTelemetry 重框架
- 所有日志自动携带 trace_id
- Metrics 通过 API 暴露，便于后续接入监控系统
"""

import time
import uuid
import json
import logging
from typing import Optional, Dict
from contextlib import contextmanager
from dataclasses import dataclass, field
from collections import defaultdict


# ============================================================
# 结构化日志
# ============================================================

class JSONFormatter(logging.Formatter):
    """结构化 JSON 日志格式器"""

    def format(self, record):
        log_data = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # 附加 trace_id（如果存在）
        trace_id = getattr(record, "trace_id", None)
        if trace_id:
            log_data["trace_id"] = trace_id

        # 附加额外字段
        for key in ("tool", "state_from", "state_to", "latency_ms", "error"):
            val = getattr(record, key, None)
            if val:
                log_data[key] = val

        return json.dumps(log_data, ensure_ascii=False)


def setup_logging(level: str = "INFO"):
    """初始化日志系统"""
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()
    root.addHandler(handler)


# ============================================================
# Trace（链路追踪）
# ============================================================

@dataclass
class Span:
    """追踪 Span"""
    name: str
    trace_id: str
    start_time: float = 0
    end_time: float = 0
    attributes: Dict = field(default_factory=dict)

    def set_attr(self, key: str, value):
        self.attributes[key] = value

    @property
    def duration_ms(self) -> float:
        if self.end_time and self.start_time:
            return (self.end_time - self.start_time) * 1000
        return 0


class Tracer:
    """轻量 Trace 管理器"""

    def __init__(self):
        self._current_trace_id: Optional[str] = None

    @contextmanager
    def span(self, name: str):
        """创建 Span 上下文"""
        trace_id = self._current_trace_id or uuid.uuid4().hex[:12]
        s = Span(name=name, trace_id=trace_id, start_time=time.time())

        logger = logging.getLogger(f"trace.{name}")
        logger.info(f"▶ {name} started", extra={"trace_id": trace_id})

        try:
            yield s
        except Exception as e:
            s.attributes["error"] = str(e)
            logger.error(f"✗ {name} failed: {e}", extra={"trace_id": trace_id})
            raise
        finally:
            s.end_time = time.time()
            logger.info(
                f"◀ {name} done ({s.duration_ms:.0f}ms)",
                extra={"trace_id": trace_id},
            )

    def set_trace_id(self, trace_id: str):
        self._current_trace_id = trace_id

    def get_trace_id(self) -> str:
        return self._current_trace_id or "unknown"


# ============================================================
# Metrics（指标计数）
# ============================================================

class MetricsCollector:
    """轻量 Metrics 收集器（内存存储）"""

    def __init__(self):
        self._counters: Dict[str, int] = defaultdict(int)
        self._histograms: Dict[str, list] = defaultdict(list)

    def increment(self, name: str, **tags):
        """递增计数器"""
        key = self._make_key(name, tags)
        self._counters[key] += 1

    def record(self, name: str, value: float, **tags):
        """记录直方图值"""
        key = self._make_key(name, tags)
        self._histograms[key].append(value)

    def get_all(self) -> dict:
        """获取所有指标"""
        result = {"counters": dict(self._counters), "histograms": {}}
        for key, values in self._histograms.items():
            if values:
                result["histograms"][key] = {
                    "count": len(values),
                    "avg": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                }
        return result

    def _make_key(self, name: str, tags: dict) -> str:
        if tags:
            tag_str = ",".join(f"{k}={v}" for k, v in sorted(tags.items()))
            return f"{name}{{{tag_str}}}"
        return name


# ============================================================
# 全局单例
# ============================================================

_tracer: Optional[Tracer] = None
_metrics: Optional[MetricsCollector] = None


def get_tracer() -> Tracer:
    global _tracer
    if _tracer is None:
        _tracer = Tracer()
    return _tracer


def get_metrics() -> MetricsCollector:
    global _metrics
    if _metrics is None:
        _metrics = MetricsCollector()
    return _metrics


# ============================================================
# FastAPI 中间件
# ============================================================

class TraceMiddleware:
    """
    FastAPI 中间件：
    1. 为每个请求生成/传递 trace_id
    2. 记录请求延迟
    3. 更新 Metrics
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        import time
        start = time.time()
        tracer = get_tracer()
        metrics = get_metrics()

        # 生成 trace_id
        trace_id = uuid.uuid4().hex[:12]
        tracer.set_trace_id(trace_id)

        # 记录请求
        path = scope.get("path", "/")
        method = scope.get("method", "UNKNOWN")
        metrics.increment("request_total", method=method, path=path)

        await self.app(scope, receive, send)

        # 记录延迟
        latency = (time.time() - start) * 1000
        metrics.record("request_latency_ms", latency, method=method, path=path)

        logging.getLogger("middleware").info(
            f"{method} {path} → {latency:.0f}ms",
            extra={"trace_id": trace_id, "latency_ms": latency},
        )
