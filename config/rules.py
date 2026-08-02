"""
规则配置加载器
启动时从 YAML 加载业务规则，支持热加载。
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
    # 多人模式门槛：活跃参与者数量达到该值即进入多人协商流程
    min_participants: int = 2


class TimeoutRules(BaseModel):
    confirmation_timeout_min: int = 15
    session_ttl_hours: int = 24


class CollectionRules(BaseModel):
    required_fields: List[str] = Field(default_factory=lambda: ["destination", "budget", "duration"])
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


class RulesConfig(BaseModel):
    """完整的业务规则配置"""
    budget: BudgetRules = Field(default_factory=BudgetRules)
    negotiation: NegotiationRules = Field(default_factory=NegotiationRules)
    timeout: TimeoutRules = Field(default_factory=TimeoutRules)
    collection: CollectionRules = Field(default_factory=CollectionRules)
    model: ModelConfig = Field(default_factory=ModelConfig)
    retry: RetryRules = Field(default_factory=RetryRules)


# 全局单例
_rules: Optional[RulesConfig] = None


def get_rules(config_path: Optional[str] = None) -> RulesConfig:
    """
    获取业务规则配置（单例）。
    首次调用时从 YAML 加载，后续返回缓存。
    传入 config_path 可强制重新加载。
    """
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
    """强制重新加载配置（热加载用）"""
    global _rules
    _rules = None
    return get_rules(config_path)
