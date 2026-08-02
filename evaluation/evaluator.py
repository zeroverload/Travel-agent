"""
V3 评估框架 + Reviewer Agent

两大组件：
1. PlanEvaluator - 多维度自动评估方案质量（确定性规则 + LLM 评分）
2. ReviewerAgent - 独立 Agent 审查方案（Reflection + Self Verification）
"""

import json
import re
import time
import logging
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from state.models import Proposal, TripState
from config.rules import get_rules

logger = logging.getLogger(__name__)


# ============================================================
# 评估结果模型
# ============================================================

class EvaluationScore(BaseModel):
    """多维度评估分数"""
    budget_score: float = 0.0          # 预算合理性 0-10
    completeness_score: float = 0.0    # 信息完整度 0-10
    feasibility_score: float = 0.0     # 可执行性 0-10
    diversity_score: float = 0.0       # 活动丰富度 0-10
    time_logic_score: float = 0.0      # 时间逻辑合理性 0-10
    tool_utilization_score: float = 0.0  # 工具数据利用率 0-10

    @property
    def total_score(self) -> float:
        """加权总分"""
        weights = {
            "budget_score": 0.25,
            "completeness_score": 0.15,
            "feasibility_score": 0.20,
            "diversity_score": 0.10,
            "time_logic_score": 0.15,
            "tool_utilization_score": 0.15,
        }
        scores = {
            "budget_score": self.budget_score,
            "completeness_score": self.completeness_score,
            "feasibility_score": self.feasibility_score,
            "diversity_score": self.diversity_score,
            "time_logic_score": self.time_logic_score,
            "tool_utilization_score": self.tool_utilization_score,
        }
        return sum(scores[k] * w for k, w in weights.items())

    @property
    def grade(self) -> str:
        """等级"""
        s = self.total_score
        if s >= 8: return "A"
        if s >= 6: return "B"
        if s >= 4: return "C"
        return "D"

    def to_dict(self) -> Dict:
        return {
            "total_score": round(self.total_score, 2),
            "grade": self.grade,
            "dimensions": {
                "budget": round(self.budget_score, 2),
                "completeness": round(self.completeness_score, 2),
                "feasibility": round(self.feasibility_score, 2),
                "diversity": round(self.diversity_score, 2),
                "time_logic": round(self.time_logic_score, 2),
                "tool_utilization": round(self.tool_utilization_score, 2),
            },
        }


class ReviewResult(BaseModel):
    """Reviewer Agent 审查结果"""
    approved: bool = False
    overall_score: float = 0.0
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)
    critical_issues: List[str] = Field(default_factory=list)
    revised_proposal: Optional[Dict] = None  # 如有修改建议，提供修订方案
    review_time: float = Field(default_factory=time.time)


# ============================================================
# 规则引擎评估器
# ============================================================

class PlanEvaluator:
    """
    多维度方案评估器

    评估方式：
    1. 确定性规则评分（快速、可解释）
    2. LLM 语义评分（深度、灵活）
    3. 综合加权
    """

    def __init__(self, llm: Optional[ChatOpenAI] = None):
        self.rules = get_rules()
        self.llm = llm

    def evaluate_rule_based(self, proposal: Proposal, state: TripState) -> EvaluationScore:
        """基于规则的确定性评估"""
        score = EvaluationScore()

        # 1. 预算合理性（0-10）
        score.budget_score = self._evaluate_budget(proposal, state)

        # 2. 信息完整度
        score.completeness_score = self._evaluate_completeness(proposal)

        # 3. 可执行性
        score.feasibility_score = self._evaluate_feasibility(proposal)

        # 4. 活动丰富度
        score.diversity_score = self._evaluate_diversity(proposal)

        # 5. 时间逻辑
        score.time_logic_score = self._evaluate_time_logic(proposal)

        # 6. 工具数据利用率
        score.tool_utilization_score = self._evaluate_tool_utilization(proposal, state)

        return score

    async def evaluate_with_llm(self, proposal: Proposal, state: TripState) -> Dict[str, Any]:
        """LLM 语义评估"""
        if not self.llm:
            return {"score": 5, "feedback": "LLM 未初始化"}

        prompt = f"""你是一个旅行方案评审专家。请对以下方案进行评分和评价。

## 方案内容
目的地：{proposal.destination}
时长：{proposal.duration}
预算分配：
  交通: ¥{proposal.budget_breakdown.transport:.0f}
  住宿: ¥{proposal.budget_breakdown.accommodation:.0f}
  餐饮: ¥{proposal.budget_breakdown.food:.0f}
  门票: ¥{proposal.budget_breakdown.tickets:.0f}
  其他: ¥{proposal.budget_breakdown.other:.0f}
  合计: ¥{proposal.budget_breakdown.total:.0f}

行程安排：
{json.dumps(proposal.schedule[:5], ensure_ascii=False, indent=2)}

活动列表：{', '.join(proposal.activities)}
天气概况：{proposal.weather_summary}
住宿推荐：{proposal.accommodation_recommendation.get('name', '未指定')}
提示：{', '.join(proposal.tips[:3])}

## 用户需求
{state.get_context_summary()}

## 评分要求
请从以下维度给出 1-10 分的评分和简要评语：
1. 预算合理性
2. 行程丰富度
3. 可执行性
4. 用户体验

请以 JSON 格式输出：
{{
    "overall_score": 总分,
    "budget_comment": "预算评价",
    "richness_comment": "丰富度评价",
    "feasibility_comment": "可执行性评价",
    "ux_comment": "用户体验评价",
    "top_suggestion": "最重要的改进建议"
}}
只返回 JSON。"""

        try:
            response = await self.llm.ainvoke([
                SystemMessage(content="你是旅行方案评审专家，请客观评分。只返回JSON。"),
                HumanMessage(content=prompt),
            ])
            text = response.content.strip()
            json_match = re.search(r'\{[\s\S]*\}', text)
            if json_match:
                return json.loads(json_match.group())
        except Exception as e:
            logger.warning(f"LLM 评估失败: {e}")

        return {"score": 5, "feedback": "评估异常"}

    async def full_evaluate(self, proposal: Proposal, state: TripState) -> EvaluationScore:
        """完整评估（规则 + LLM 加权）"""
        rule_score = self.evaluate_rule_based(proposal, state)

        # 如果有 LLM，做融合评分
        if self.llm:
            llm_result = await self.evaluate_with_llm(proposal, state)
            llm_overall = llm_result.get("overall_score", 5)
            # 规则评分 70% + LLM 评分 30%
            llm_normalized = llm_overall  # LLM 已是 1-10
            combined_total = rule_score.total_score * 0.7 + llm_normalized * 0.3
            # 等比缩放到各维度（保持比例）
            if rule_score.total_score > 0:
                ratio = combined_total / rule_score.total_score
                rule_score.budget_score = min(10, rule_score.budget_score * ratio)
                rule_score.completeness_score = min(10, rule_score.completeness_score * ratio)
                rule_score.feasibility_score = min(10, rule_score.feasibility_score * ratio)
                rule_score.diversity_score = min(10, rule_score.diversity_score * ratio)
                rule_score.time_logic_score = min(10, rule_score.time_logic_score * ratio)
                rule_score.tool_utilization_score = min(10, rule_score.tool_utilization_score * ratio)

        return rule_score

    # ============================================================
    # 各维度规则评估
    # ============================================================

    def _evaluate_budget(self, proposal: Proposal, state: TripState) -> float:
        """预算合理性评分"""
        budget = state.preferences.budget
        if not budget or budget <= 0:
            return 5.0  # 无预算约束，给中等分

        total = proposal.budget_breakdown.total
        if total <= 0:
            return 2.0  # 有预算但方案没费用

        ratio = total / budget
        tolerance = self.rules.budget.tolerance_ratio

        if 0.5 <= ratio <= 1.0 + tolerance:
            return 9.0  # 预算利用合理
        elif ratio < 0.5:
            return 6.0  # 预算利用不足
        elif ratio <= 1.3:
            return 5.0  # 轻微超支
        else:
            return 2.0  # 严重超支

    def _evaluate_completeness(self, proposal: Proposal) -> float:
        """信息完整度"""
        score = 0.0
        max_score = 0.0

        # 检查关键字段
        checks = [
            (bool(proposal.destination), 2.0),
            (bool(proposal.duration), 1.0),
            (proposal.budget_breakdown.total > 0, 2.0),
            (len(proposal.schedule) > 0, 2.0),
            (len(proposal.activities) > 0, 1.0),
            (bool(proposal.weather_summary), 1.0),
            (bool(proposal.accommodation_recommendation.get("name")), 1.0),
            (len(proposal.tips) > 0, 1.0),
        ]

        for passed, weight in checks:
            max_score += weight
            if passed:
                score += weight

        return (score / max_score * 10) if max_score > 0 else 0

    def _evaluate_feasibility(self, proposal: Proposal) -> float:
        """可执行性评估"""
        score = 5.0  # 基础分

        # 有具体时间安排
        if proposal.schedule:
            has_time = any(s.get("time") for s in proposal.schedule)
            has_location = any(s.get("location") for s in proposal.schedule)
            if has_time and has_location:
                score += 3.0
            elif has_time or has_location:
                score += 1.5

        # 有门票价格信息
        has_tickets = any(s.get("ticket") for s in proposal.schedule)
        if has_tickets:
            score += 1.0

        # 有费用明细
        has_costs = any(s.get("cost", 0) > 0 for s in proposal.schedule)
        if has_costs:
            score += 1.0

        return min(10.0, score)

    def _evaluate_diversity(self, proposal: Proposal) -> float:
        """活动丰富度"""
        if not proposal.activities:
            return 2.0

        types = set()
        for item in proposal.schedule:
            act_type = item.get("type", "")
            if act_type:
                types.add(act_type)

        # 活动类型多样性
        diversity = len(types)
        score = min(diversity * 2.0, 10.0)

        # 活动数量
        act_count = len(proposal.activities)
        score = min(score + act_count * 0.5, 10.0)

        return score

    def _evaluate_time_logic(self, proposal: Proposal) -> float:
        """时间逻辑合理性"""
        if not proposal.schedule:
            return 3.0

        score = 7.0  # 基础分

        # 检查每天是否有合理的活动量
        days = {}
        for item in proposal.schedule:
            day = item.get("day", 1)
            days.setdefault(day, []).append(item)

        for day, items in days.items():
            if len(items) > 5:
                score -= 1.0  # 一天安排太多
            if len(items) == 0:
                score -= 2.0  # 空天

        return max(0, min(10, score))

    def _evaluate_tool_utilization(self, proposal: Proposal, state: TripState) -> float:
        """工具数据利用率"""
        if not state.tool_results:
            return 3.0  # 没有工具数据

        score = 0.0
        tool_count = len(state.tool_results)

        # 检查天气数据是否被使用
        if "weather" in state.tool_results and proposal.weather_summary:
            score += 3.0

        # 检查住宿数据是否被使用
        if "accommodation" in state.tool_results and proposal.accommodation_recommendation.get("name"):
            score += 3.0

        # 检查景点数据是否被使用
        if "attractions" in state.tool_results and proposal.schedule:
            score += 4.0

        return min(10.0, score)


# ============================================================
# Reviewer Agent
# ============================================================

REVIEWER_SYSTEM_PROMPT = """你是一个独立的旅行方案审查员（Reviewer Agent）。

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


class ReviewerAgent:
    """
    独立审查 Agent

    职责：
    1. 接收最终方案 + 用户需求
    2. 独立评估方案质量
    3. 如果不通过，给出修改建议或修订方案
    4. 与 Reflection 机制配合，反馈给 Planner 改进
    """

    def __init__(self, llm: Optional[ChatOpenAI] = None, evaluator: Optional[PlanEvaluator] = None):
        self.rules = get_rules()
        self.llm = llm or ChatOpenAI(
            model=self.rules.model.name,
            temperature=0.3,  # 审查用低温度，决策更稳定
            max_tokens=2000,
        )
        self.evaluator = evaluator or PlanEvaluator(llm=self.llm)

    async def review(self, proposal: Proposal, state: TripState) -> ReviewResult:
        """
        审查方案

        流程：
        1. 规则引擎评估（快速）
        2. LLM 深度审查（准确）
        3. 综合裁决
        """
        # Step 1: 规则评估
        rule_score = self.evaluator.evaluate_rule_based(proposal, state)
        logger.info(f"📊 规则评估: {rule_score.total_score:.1f}/10 ({rule_score.grade})")

        # Step 2: LLM 审查
        review_prompt = self._build_review_prompt(proposal, state, rule_score)

        try:
            response = await self.llm.ainvoke([
                SystemMessage(content=REVIEWER_SYSTEM_PROMPT),
                HumanMessage(content=review_prompt),
            ])
            llm_review = self._parse_review(response.content)
        except Exception as e:
            logger.error(f"Reviewer LLM 调用失败: {e}")
            # 降级：仅基于规则评估
            llm_review = self._fallback_review(rule_score)

        # Step 3: 综合裁决
        # 规则评分 40% + LLM 评分 60%
        combined_score = rule_score.total_score * 0.4 + llm_review.get("overall_score", 5) * 0.6

        # 裁决逻辑
        threshold = self.rules.reviewer.approval_threshold
        has_critical = bool(llm_review.get("critical_issues"))
        approved = combined_score >= threshold and not has_critical

        result = ReviewResult(
            approved=approved,
            overall_score=combined_score,
            strengths=llm_review.get("strengths", []),
            weaknesses=llm_review.get("weaknesses", []),
            suggestions=llm_review.get("suggestions", []),
            critical_issues=llm_review.get("critical_issues", []),
            revised_proposal=llm_review.get("revised_proposal"),
        )

        logger.info(f"📋 Review 结果: approved={approved}, score={combined_score:.1f}")
        return result

    def _build_review_prompt(self, proposal: Proposal, state: TripState, score: EvaluationScore) -> str:
        """构建审查 prompt"""
        return f"""请审查以下旅行方案：

## 用户需求
{state.get_context_summary()}

## 方案详情
目的地：{proposal.destination}
时长：{proposal.duration}
预算：¥{proposal.budget_breakdown.total:.0f}
用户预算：¥{state.preferences.budget or '未指定'}

预算明细：
  交通: ¥{proposal.budget_breakdown.transport:.0f}
  住宿: ¥{proposal.budget_breakdown.accommodation:.0f}
  餐饮: ¥{proposal.budget_breakdown.food:.0f}
  门票: ¥{proposal.budget_breakdown.tickets:.0f}
  其他: ¥{proposal.budget_breakdown.other:.0f}

行程安排：
{json.dumps(proposal.schedule, ensure_ascii=False, indent=2)}

天气：{proposal.weather_summary}
住宿推荐：{json.dumps(proposal.accommodation_recommendation, ensure_ascii=False)}
提示：{json.dumps(proposal.tips, ensure_ascii=False)}

## 规则引擎预评分
总分: {score.total_score:.1f}/10 ({score.grade})
各维度: {json.dumps(score.to_dict()['dimensions'], ensure_ascii=False)}

请给出你的审查结论。"""

    def _parse_review(self, llm_output: str) -> Dict:
        """解析 LLM 审查结果"""
        try:
            json_match = re.search(r'\{[\s\S]*\}', llm_output)
            if json_match:
                return json.loads(json_match.group())
        except Exception:
            pass
        return {"overall_score": 5, "approved": False, "strengths": [], "weaknesses": ["解析失败"], "suggestions": []}

    def _fallback_review(self, score: EvaluationScore) -> Dict:
        """降级审查（仅基于规则评分）"""
        approved = score.total_score >= 6
        return {
            "overall_score": score.total_score,
            "approved": approved,
            "strengths": ["规则评估通过"] if approved else [],
            "weaknesses": ["LLM 审查不可用，仅基于规则评估"],
            "suggestions": [],
            "critical_issues": [],
        }
