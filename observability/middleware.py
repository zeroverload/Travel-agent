"""
Observability - 轻量可观测性方案（V3）

V3 实现：
1. TraceID 贯穿全链路
2. 结构化 JSON 日志
3. 基础 Metrics 计数器（内存存储，通过 /metrics 暴露）
4. Span 上下文管理
5. V3: Alert 告警规则引擎（基于 Metrics 阈值触发告警）
"""

import time
import uuid
import json
import logging
from typing import Optional, Dict, List, Callable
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
        trace_id = getattr(record, "trace_id", None)
        if trace_id:
            log_data["trace_id"] = trace_id
        for key in ("tool", "state_from", "state_to", "latency_ms", "error",
                     "circuit_state", "review_score", "reflection_iter"):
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
            logger.info(f"◀ {name} done ({s.duration_ms:.0f}ms)", extra={"trace_id": trace_id})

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
        key = self._make_key(name, tags)
        self._counters[key] += 1

    def record(self, name: str, value: float, **tags):
        key = self._make_key(name, tags)
        self._histograms[key].append(value)

    def get_all(self) -> dict:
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

    def get_counter(self, name: str) -> int:
        return self._counters.get(name, 0)

    def _make_key(self, name: str, tags: dict) -> str:
        if tags:
            tag_str = ",".join(f"{k}={v}" for k, v in sorted(tags.items()))
            return f"{name}{{{tag_str}}}"
        return name


# ============================================================
# V3: Alert 告警系统
# ============================================================

@dataclass
class AlertRule:
    """告警规则"""
    name: str
    metric_name: str
    operator: str  # "gt", "lt", "eq"
    threshold: float
    message: str
    severity: str = "warning"  # "info", "warning", "critical"
    cooldown_sec: int = 300  # 告警冷却时间


@dataclass
class AlertEvent:
    """告警事件"""
    rule_name: str
    message: str
    severity: str
    triggered_at: float
    metric_value: float
    threshold: float


class AlertEngine:
    """
    V3 告警引擎

    功能：
    1. 基于 Metrics 阈值触发告警
    2. 告警冷却（避免重复告警）
    3. 告警历史记录
    """

    def __init__(self, metrics: MetricsCollector):
        self._metrics = metrics
        self._rules: List[AlertRule] = []
        self._alerts: List[AlertEvent] = []
        self._last_alert_time: Dict[str, float] = {}
        self._init_default_rules()

    def _init_default_rules(self):
        """初始化默认告警规则"""
        self.add_rule(AlertRule(
            name="high_error_rate",
            metric_name="tool_error_total",
            operator="gt",
            threshold=10,
            message="工具调用错误率过高",
            severity="critical",
        ))
        self.add_rule(AlertRule(
            name="high_latency",
            metric_name="request_latency_ms",
            operator="gt",
            threshold=30000,
            message="请求延迟过高（>30s）",
            severity="warning",
        ))
        self.add_rule(AlertRule(
            name="too_many_sessions",
            metric_name="chat_total",
            operator="gt",
            threshold=100,
            message="活跃会话数过多",
            severity="warning",
        ))

    def add_rule(self, rule: AlertRule):
        self._rules.append(rule)

    def check_alerts(self) -> List[AlertEvent]:
        """检查所有告警规则，返回新触发的告警"""
        new_alerts = []
        now = time.time()
        counters = self._metrics._counters
        histograms = self._metrics._histograms

        for rule in self._rules:
            # 冷却检查
            last = self._last_alert_time.get(rule.name, 0)
            if now - last < rule.cooldown_sec:
                continue

            triggered = False
            metric_value = 0

            # 检查计数器
            for key, value in counters.items():
                if key.startswith(rule.metric_name):
                    metric_value = max(metric_value, value)
                    if self._check_condition(value, rule.operator, rule.threshold):
                        triggered = True

            # 检查直方图
            for key, values in histograms.items():
                if key.startswith(rule.metric_name) and values:
                    avg = sum(values) / len(values)
                    metric_value = max(metric_value, avg)
                    if self._check_condition(avg, rule.operator, rule.threshold):
                        triggered = True

            if triggered:
                alert = AlertEvent(
                    rule_name=rule.name,
                    message=rule.message,
                    severity=rule.severity,
                    triggered_at=now,
                    metric_value=metric_value,
                    threshold=rule.threshold,
                )
                new_alerts.append(alert)
                self._alerts.append(alert)
                self._last_alert_time[rule.name] = now
                logging.getLogger("alert").warning(
                    f"🚨 [{rule.severity.upper()}] {rule.message}: "
                    f"当前值={metric_value}, 阈值={rule.threshold}"
                )

        return new_alerts

    def _check_condition(self, value: float, operator: str, threshold: float) -> bool:
        if operator == "gt":
            return value > threshold
        elif operator == "lt":
            return value < threshold
        elif operator == "eq":
            return value == threshold
        return False

    def get_alerts(self) -> List[Dict]:
        """获取所有告警历史"""
        return [
            {
                "rule": a.rule_name,
                "message": a.message,
                "severity": a.severity,
                "triggered_at": a.triggered_at,
                "metric_value": a.metric_value,
                "threshold": a.threshold,
            }
            for a in self._alerts[-50:]  # 最近50条
        ]


# ============================================================
# 全局单例
# ============================================================

_tracer: Optional[Tracer] = None
_metrics: Optional[MetricsCollector] = None
_alert_engine: Optional[AlertEngine] = None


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


def get_alert_engine() -> AlertEngine:
    global _alert_engine
    if _alert_engine is None:
        _alert_engine = AlertEngine(get_metrics())
    return _alert_engine


# ============================================================
# FastAPI 中间件
# ============================================================

class TraceMiddleware:
    """
    FastAPI 中间件：
    1. 为每个请求生成/传递 trace_id
    2. 记录请求延迟
    3. 更新 Metrics
    4. V3: 定期检查告警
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

        trace_id = uuid.uuid4().hex[:12]
        tracer.set_trace_id(trace_id)

        path = scope.get("path", "/")
        method = scope.get("method", "UNKNOWN")
        metrics.increment("request_total", method=method, path=path)

        await self.app(scope, receive, send)

        latency = (time.time() - start) * 1000
        metrics.record("request_latency_ms", latency, method=method, path=path)

        logging.getLogger("middleware").info(
            f"{method} {path} → {latency:.0f}ms",
            extra={"trace_id": trace_id, "latency_ms": latency},
        )

        # V3: 每 10 个请求检查一次告警
        if metrics.get_counter("request_total") % 10 == 0:
            alert_engine = get_alert_engine()
            alert_engine.check_alerts()
