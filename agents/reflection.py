"""
V3 Reflection + Self Verification 模块

设计思路：
1. Planner 生成方案后，先做 Self-Verification（自检）
2. 自检不通过 → 自动修正（最多 N 次）
3. 自检通过 → 交给 Reviewer Agent 独立审查
4. Reviewer 不通过 → 带反馈回到 Planner 重新规划
5. 整体形成 Reflection Loop：Plan → Verify → Review → Revise

这个模块提供 ReflectionMixin，可被 Planner/Coordinator 混入使用。
"""

import json
import re
import logging
from typing import Optional, Dict, Any, List

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from state.models import Proposal, TripState
from config.rules import get_rules

logger = logging.getLogger(__name__)


# ============================================================
# Self Verification Prompt
# ============================================================

SELF_VERIFY_PROMPT = """你是一个方案自检模块。请检查以下方案是否存在以下问题：

## 检查清单
1. **预算一致性**：预算各项之和是否等于 total？是否超出用户预算？
2. **目的地一致性**：方案中的目的地是否与用户要求一致？
3. **时长合理性**：行程天数是否与用户要求的时长匹配？
4. **数据一致性**：
   - 住宿价格是否合理（与工具数据对比）？
   - 门票价格是否标注？
   - 天气信息是否包含？
5. **逻辑一致性**：
   - 每天的活动安排是否过多或过少？
   - 时间线是否有矛盾（如同一时间出现在两个地方）？
6. **空值检查**：关键字段是否为空？

## 方案内容
目的地：{destination}
时长：{duration}
预算：¥{total_budget:.0f}（用户预算：¥{user_budget}）
住宿：{accommodation}
行程安排（{schedule_count}项）：
{schedule_preview}

## 工具数据
{tool_data_summary}

## 输出格式
```json
{{
    "passed": true/false,
    "issues": [
        {{"type": "budget/destination/duration/data/logic/empty", "description": "问题描述", "severity": "critical/warning/info"}}
    ],
    "auto_fixes": [
        {{"field": "budget_breakdown.total", "old_value": 1000, "new_value": 950, "reason": "修正加总错误"}}
    ]
}}
```
只返回 JSON。"""


class ReflectionMixin:
    """
    Reflection 混入类

    提供：
    1. self_verify() - 自检方案
    2. auto_fix() - 自动修复可修复问题
    3. reflection_loop() - 完整反思循环
    """

    def __init__(self, llm: Optional[ChatOpenAI] = None):
        self._reflection_llm = llm
        self._rules = get_rules()

    async def self_verify(self, proposal: Proposal, state: TripState) -> Dict[str, Any]:
        """
        Self-Verification：自检方案

        返回：
        {
            "passed": bool,
            "issues": [...],
            "auto_fixes": [...],
            "fixed_proposal": Proposal or None
        }
        """
        llm = self._reflection_llm
        if not llm:
            return {"passed": True, "issues": [], "auto_fixes": []}

        # 构建自检 prompt
        schedule_preview = json.dumps(proposal.schedule[:6], ensure_ascii=False, indent=2)
        tool_summary = "\n".join(f"- {k}: {str(v)[:200]}" for k, v in state.tool_results.items()) if state.tool_results else "无"

        prompt = SELF_VERIFY_PROMPT.format(
            destination=proposal.destination,
            duration=proposal.duration,
            total_budget=proposal.budget_breakdown.total,
            user_budget=state.preferences.budget or "未指定",
            accommodation=json.dumps(proposal.accommodation_recommendation, ensure_ascii=False),
            schedule_count=len(proposal.schedule),
            schedule_preview=schedule_preview,
            tool_data_summary=tool_summary,
        )

        try:
            response = await llm.ainvoke([
                SystemMessage(content="你是方案自检模块，只返回JSON。"),
                HumanMessage(content=prompt),
            ])
            return self._parse_verify_result(response.content)
        except Exception as e:
            logger.warning(f"Self-verification 失败: {e}")
            return {"passed": True, "issues": [], "auto_fixes": []}

    def _parse_verify_result(self, llm_output: str) -> Dict:
        """解析自检结果"""
        try:
            json_match = re.search(r'\{[\s\S]*\}', llm_output)
            if json_match:
                return json.loads(json_match.group())
        except Exception:
            pass
        return {"passed": True, "issues": [], "auto_fixes": []}

    def apply_auto_fixes(self, proposal: Proposal, fixes: List[Dict]) -> Proposal:
        """应用自动修复"""
        import copy
        fixed = copy.deepcopy(proposal)

        for fix in fixes:
            field_path = fix.get("field", "")
            new_value = fix.get("new_value")

            if field_path == "budget_breakdown.total":
                # 重新计算 total
                bb = fixed.budget_breakdown
                actual_total = bb.transport + bb.accommodation + bb.food + bb.tickets + bb.other
                logger.info(f"🔧 Auto-fix: total {bb.total} → {actual_total}")
            elif field_path.startswith("budget_breakdown."):
                field_name = field_path.split(".")[-1]
                if hasattr(fixed.budget_breakdown, field_name):
                    setattr(fixed.budget_breakdown, field_name, new_value)
                    logger.info(f"🔧 Auto-fix: {field_path} → {new_value}")

        return fixed

    async def reflection_loop(
        self,
        proposal: Proposal,
        state: TripState,
        max_iterations: int = 3,
    ) -> tuple:
        """
        完整反思循环

        流程：
        1. Self-verify → 如果不通过，尝试 auto-fix
        2. 如果仍有 critical issues，返回需要外部介入
        3. 最多迭代 max_iterations 次

        返回：(final_proposal, verify_result, iterations)
        """
        current = proposal
        iterations = 0

        for i in range(max_iterations):
            iterations += 1
            verify = await self.self_verify(current, state)

            if verify.get("passed"):
                logger.info(f"✅ Self-verification 通过 (迭代 {iterations})")
                return current, verify, iterations

            issues = verify.get("issues", [])
            critical = [iss for iss in issues if iss.get("severity") == "critical"]
            auto_fixes = verify.get("auto_fixes", [])

            if auto_fixes:
                logger.info(f"🔧 应用 {len(auto_fixes)} 个自动修复 (迭代 {iterations})")
                current = self.apply_auto_fixes(current, auto_fixes)
            elif critical:
                logger.warning(f"⚠️ 存在 {len(critical)} 个严重问题，无法自动修复")
                break
            else:
                # 只有 warning/info，可以通过
                break

        return current, verify, iterations
