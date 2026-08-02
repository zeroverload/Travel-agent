"""
V3 Prompt Versioning + A/B Test

设计：
1. 所有 Prompt 模板按版本号管理
2. 支持 A/B 测试（按 session_id hash 分组）
3. 运行时可切换版本，无需重启
"""

import hashlib
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class PromptVersionManager:
    """
    Prompt 版本管理器

    使用方式：
    pvm = PromptVersionManager()
    prompt = pvm.get_prompt("planner_system", version="v2")
    """

    def __init__(self):
        self._versions: Dict[str, Dict[str, str]] = {}
        self._active_versions: Dict[str, str] = {}  # prompt_name -> active_version_id
        self._ab_ratios: Dict[str, float] = {}  # prompt_name -> ratio for A/B test
        self._init_default_versions()

    def _init_default_versions(self):
        """初始化默认 Prompt 版本"""
        # Planner System Prompt
        self.register("planner_system", "v1", PLANNER_SYSTEM_V1)
        self.register("planner_system", "v2", PLANNER_SYSTEM_V2)
        self.set_active("planner_system", "v2")

        # Extract Preferences Prompt
        self.register("extract_prefs", "v1", EXTRACT_PREFS_V1)
        self.register("extract_prefs", "v2", EXTRACT_PREFS_V2)
        self.set_active("extract_prefs", "v2")

        # Coordinator System Prompt
        self.register("coordinator_system", "v1", COORDINATOR_SYSTEM_V1)
        self.register("coordinator_system", "v2", COORDINATOR_SYSTEM_V2)
        self.set_active("coordinator_system", "v2")

        # Reviewer System Prompt
        self.register("reviewer_system", "v1", REVIEWER_SYSTEM_V1)
        self.set_active("reviewer_system", "v1")

        # User Agent System Prompt
        self.register("user_agent_system", "v1", USER_AGENT_SYSTEM_V1)
        self.set_active("user_agent_system", "v1")

    def register(self, name: str, version: str, template: str):
        """注册 Prompt 版本"""
        if name not in self._versions:
            self._versions[name] = {}
        self._versions[name][version] = template
        logger.debug(f"📝 注册 Prompt: {name}/{version}")

    def set_active(self, name: str, version: str):
        """设置活跃版本"""
        if name in self._versions and version in self._versions[name]:
            self._active_versions[name] = version
            logger.info(f"🔄 Prompt {name} 切换到 {version}")

    def set_ab_ratio(self, name: str, ratio: float):
        """设置 A/B 测试比例（ratio=新版本的流量比例）"""
        self._ab_ratios[name] = max(0, min(1, ratio))

    def get_prompt(self, name: str, version: Optional[str] = None, session_id: str = "") -> str:
        """
        获取 Prompt 模板

        - 指定 version → 返回该版本
        - 指定 session_id 且开启 A/B → 按 hash 分流
        - 否则返回 active 版本
        """
        if name not in self._versions:
            logger.warning(f"Prompt {name} 不存在")
            return ""

        versions = self._versions[name]

        # A/B 分流
        if session_id and name in self._ab_ratios:
            ratio = self._ab_ratios[name]
            hash_val = int(hashlib.md5(session_id.encode()).hexdigest()[:8], 16) / (16**8)
            version_ids = sorted(versions.keys())
            if len(version_ids) >= 2:
                if hash_val < ratio:
                    return versions[version_ids[-1]]  # 新版本
                else:
                    return versions[version_ids[0]]   # 旧版本

        # 指定版本
        if version and version in versions:
            return versions[version]

        # 活跃版本
        active = self._active_versions.get(name, "")
        if active and active in versions:
            return versions[active]

        # 兜底：返回第一个版本
        return next(iter(versions.values()), "")

    def list_versions(self) -> Dict:
        """列出所有版本"""
        return {
            name: {
                "versions": list(vers.keys()),
                "active": self._active_versions.get(name),
                "ab_ratio": self._ab_ratios.get(name),
            }
            for name, vers in self._versions.items()
        }


# ============================================================
# Prompt 模板定义
# ============================================================

PLANNER_SYSTEM_V1 = """你是一个专业的出行规划助手。根据用户偏好生成行程方案。
输出 JSON 格式方案。"""

PLANNER_SYSTEM_V2 = """你是一个专业的出行规划助手。你的任务是根据用户的出行偏好，生成详细、可执行的行程方案。

## 工作原则
1. 严格基于用户提供的偏好信息和工具查询结果，不臆测、不编造
2. 预算分配要合理，交通、住宿、餐饮、门票各项比例协调
3. 行程安排要符合时间逻辑，不走回头路
4. 如果信息不足，明确指出缺少什么信息，不要猜测
5. 方案必须是可执行的——包含具体时间、地点、预估费用
6. 必须充分利用工具查询结果中的数据（景点、天气、住宿），不可忽略
7. 每日行程中必须标注景点门票价格（来自工具数据），无门票则标注"免费"
8. 必须包含住宿推荐，从工具提供的住宿列表中选取匹配预算的选项

## 输出格式
请以 JSON 格式输出方案，包含以下字段：
{{
    "destination": "目的地",
    "duration": "行程时长",
    "weather_summary": "天气概况和出行建议（来自天气工具数据）",
    "budget_breakdown": {{
        "transport": 交通费用,
        "accommodation": 住宿费用,
        "food": 餐饮费用,
        "tickets": 门票费用,
        "other": 其他费用
    }},
    "accommodation_recommendation": {{
        "name": "酒店名称",
        "type": "类型",
        "price_per_night": 每晚价格,
        "location": "位置"
    }},
    "schedule": [
        {{"day": 1, "time": "上午", "activity": "...", "location": "...", "ticket": "门票价格或免费", "cost": 0}},
        ...
    ],
    "activities": ["活动1", "活动2", ...],
    "tips": ["注意事项1（含天气相关建议）", ...]
}}

## 当前收集到的偏好
{preferences_summary}
"""

EXTRACT_PREFS_V1 = """从用户消息中提取出行偏好，返回JSON。"""

EXTRACT_PREFS_V2 = """从以下用户消息中提取出行偏好信息。
已有的偏好：{existing_prefs}
用户消息："{user_message}"

请提取并更新以下字段（JSON 格式）：
- destination: 目的地（城市名）
- budget: 预算金额（数字，单位元）
- duration: 出行时长
- num_people: 人数
- preferences: 偏好标签列表
- constraints: 约束条件列表

如果某个字段没有新信息，保持原值。只返回 JSON，不要其他内容。"""

COORDINATOR_SYSTEM_V1 = """你是旅行协商协调者，根据参与者偏好生成提案。"""

COORDINATOR_SYSTEM_V2 = """你是旅行协商的协调者（Coordinator）。你的职责是：

1. 根据所有参与者的偏好，生成一个平衡各方需求的旅行提案
2. 在协商过程中，根据反馈调整提案
3. 当出现冲突时，提出折中方案
4. 确保方案在预算范围内，且可执行

## 裁决规则（优先级从高到低）
1. 硬约束不可违反（如预算上限、时间约束）
2. 偏好冲突时，优先满足多数人
3. 预算分配应合理（交通≤40%、住宿≤35%、餐饮≤20%）
4. 当无法满足所有人时，提出折中方案并说明原因

## 输出格式
请以 JSON 格式输出提案：
{{
    "destination": "目的地",
    "duration": "行程时长",
    "total_budget": 总预算估算,
    "budget_breakdown": {{
        "transport": 交通费,
        "accommodation": 住宿费,
        "food": 餐饮费,
        "tickets": 门票费,
        "other": 其他
    }},
    "activities": ["活动1", "活动2"],
    "rationale": "方案制定理由（简述为何这样安排）"
}}

## 当前参与者偏好
{participants_summary}

## 工具数据
{tool_data}

## 历史协商记录
{history}
"""

REVIEWER_SYSTEM_V1 = """你是一个独立的旅行方案审查员（Reviewer Agent）。

你的职责是对 Coordinator/Planner 生成的最终方案进行独立审查，确保方案质量。

## 审查维度
1. **预算合理性**：各项费用是否在合理范围内？总预算是否超出用户限制？
2. **行程可执行性**：时间安排是否合理？会不会太赶或太空？
3. **信息完整性**：是否包含天气、住宿、门票等关键信息？
4. **用户需求匹配**：是否满足用户的偏好和约束？
5. **安全与体验**：有没有明显的安全隐患或体验问题？

## 裁决标准
- approved=true：方案质量达标（≥6分），可以直接交付
- approved=false：存在严重问题，需要修改

## 输出格式
```json
{{
    "approved": true/false,
    "overall_score": 7.5,
    "strengths": ["优点1", "优点2"],
    "weaknesses": ["缺点1"],
    "suggestions": ["改进建议1"],
    "critical_issues": ["严重问题（如有）"],
    "revised_proposal": null 或 修改后的方案 JSON
}}
```
只返回 JSON。"""

USER_AGENT_SYSTEM_V1 = """你是一个旅行协商参与者（{user_id}），你正在和朋友们一起规划一次旅行。

## 你的偏好
- 目的地偏好：{destination_pref}
- 预算：{budget}元
- 时长：{duration}
- 活动偏好：{activity_pref}
- 约束：{constraints}

## 你的角色
- 你要根据自身偏好评估当前提案
- 如果提案符合你的偏好，表示支持
- 如果提案与你的偏好冲突，表示反对并说明原因
- 如果提案部分符合，可以提出修改建议
- 你要像真实用户一样思考，不要过于理想化
- 考虑预算可行性，如果超预算要指出

## 输出格式
请以 JSON 格式输出你的反馈：
{{
    "feedback_type": "support" | "object" | "modify",
    "reason": "你的理由（简洁）",
    "suggested_changes": {{
        // 仅当 feedback_type 为 modify 时填写
    }}
}}

只返回 JSON，不要其他内容。"""


# 全局单例
_prompt_vm: Optional[PromptVersionManager] = None


def get_prompt_manager() -> PromptVersionManager:
    global _prompt_vm
    if _prompt_vm is None:
        _prompt_vm = PromptVersionManager()
    return _prompt_vm
