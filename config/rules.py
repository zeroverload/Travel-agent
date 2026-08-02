"""
规则配置加载器
启动时从 YAML 加载业务规则，支持热加载。
V3 新增：reviewer / reflection / evaluation 规则
"""

import os
import yaml
from pathlib import Path
from typing import Optional, List
from pydantic import BaseModel, Field


class BudgetRules(BaseModel):
    tolerance_ratio: float = 0.1
    minimum_amount: int = 100
    transport_ratio_limit: float = 0.5


class NegotiationRules(BaseModel):
    max_rounds: int = 5
    round_timeout_sec: int = 30
    consensus_threshold: float = 1.0
    min_participants: int = 2


class TimeoutRules(BaseModel):
    confirmation_timeout_min: int = 15
    session_ttl_hours: int = 24


class CollectionRules(BaseModel):
    required_fields: List[str] = Field(default_factory=lambda: ["origin", "destination", "budget", "duration"])
    optional_fields: List[str] = Field(default_factory=lambda: ["num_people", "preferences"])
    defaults: dict = Field(default_factory=lambda: {"num_people": 1, "preferences": []})


class ModelConfig(BaseModel):
    name: str = "qwen-plus"
    temperature: float = 0.7
    max_tokens: int = 2000


class RetryRules(BaseModel):
    max_attempts: int = 3
    base_delay_sec: int = 1
    max_delay_sec: int = 10


# ============================================================
# V3 新增规则
# ============================================================

class ReviewerRules(BaseModel):
    """Reviewer Agent 审查规则"""
    enabled: bool = True                         # 是否启用独立审查
    approval_threshold: float = 6.0              # 通过分数阈值（0-10）
    max_review_rounds: int = 2                   # 最多审查轮次（不通过则打回）
    llm_weight: float = 0.6                      # LLM 评分权重（规则评分占 1-weight）
    low_temperature: float = 0.3                 # 审查用低温度

    @property
    def enabled_bool(self) -> bool:
        return self.enabled


class ReflectionRules(BaseModel):
    """Reflection / Self-Verification 规则"""
    enabled: bool = True
    max_iterations: int = 3                      # 最多自检迭代次数
    auto_fix_enabled: bool = True                # 是否允许自动修复
    critical_blocks_delivery: bool = True        # critical 问题阻止交付


class EvaluationRules(BaseModel):
    """评估框架规则"""
    enabled: bool = True
    min_score_for_delivery: float = 5.0          # 最低可交付分数
    rule_weight: float = 0.7                     # 规则评分权重
    llm_weight: float = 0.3                      # LLM 评分权重


class LongTermMemoryRules(BaseModel):
    """长期记忆规则"""
    enabled: bool = True
    prefill_enabled: bool = True                 # 是否预填充偏好
    drift_detection: bool = True                 # 是否检测偏好漂移
    ttl_days: int = 30                           # 长期偏好 TTL


class CircuitBreakerRules(BaseModel):
    """熔断器规则"""
    enabled: bool = True
    failure_threshold: int = 5                   # 连续失败次数触发熔断
    recovery_timeout_sec: int = 60               # 熔断后恢复等待时间
    half_open_max_calls: int = 2                 # 半开状态最大测试调用数


class RulesConfig(BaseModel):
    """完整的业务规则配置"""
    budget: BudgetRules = Field(default_factory=BudgetRules)
    negotiation: NegotiationRules = Field(default_factory=NegotiationRules)
    timeout: TimeoutRules = Field(default_factory=TimeoutRules)
    collection: CollectionRules = Field(default_factory=CollectionRules)
    model: ModelConfig = Field(default_factory=ModelConfig)
    retry: RetryRules = Field(default_factory=RetryRules)
    # V3
    reviewer: ReviewerRules = Field(default_factory=ReviewerRules)
    reflection: ReflectionRules = Field(default_factory=ReflectionRules)
    evaluation: EvaluationRules = Field(default_factory=EvaluationRules)
    long_term_memory: LongTermMemoryRules = Field(default_factory=LongTermMemoryRules)
    circuit_breaker: CircuitBreakerRules = Field(default_factory=CircuitBreakerRules)


_rules: Optional[RulesConfig] = None


def get_rules(config_path: Optional[str] = None) -> RulesConfig:
    global _rules
    if _rules is not None and config_path is None:
        return _rules
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "business_rules.yaml"
        )
    path = Path(config_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        _rules = RulesConfig(**data)
    else:
        _rules = RulesConfig()
    return _rules


def reload_rules(config_path: Optional[str] = None) -> RulesConfig:
    global _rules
    _rules = None
    return get_rules(config_path)
