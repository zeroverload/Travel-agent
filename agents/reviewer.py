"""
Reviewer Agent（V3）

独立审查 Agent，与 evaluation/evaluator.py 中的 ReviewerAgent 协同。
此文件提供 API Server 层面的集成逻辑。
"""

# Re-export from evaluation module for backward compatibility
from evaluation.evaluator import ReviewerAgent, ReviewResult, PlanEvaluator, EvaluationScore
