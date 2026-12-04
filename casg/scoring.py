"""环节③：在给定权重下计算总分。

核心公式（论文方法，θ 默认取 (1,1,1)）：

* full    -> ``max_score * theta_H``
* partial -> ``max_score * coverage_ratio ** alpha * theta_M``
* missing -> ``max_score * missing_factor * theta_L``

整卷总分 = ``sum_q (题目得分 * question_weight[q])``。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from .schema import (
    STATUS_FULL,
    STATUS_MISSING,
    STATUS_PARTIAL,
    Evaluation,
    Question,
)

# 学生-题目级分数映射：{question_id: {student_id: score}}
PerQuestionScores = Dict[str, Dict[str, float]]


@dataclass
class ScoringParams:
    """计分超参数。

    Attributes
    ----------
    alpha : float
        幂函数宽大指数，仅作用于 partial 要点。
    theta : tuple
        ``(theta_H, theta_M, theta_L)`` 三档质量乘子，默认 ``(1.0, 1.0, 1.0)``。
    missing_factor : float
        missing 要点的保底系数，默认 ``0.05``。
    missing_question_policy : str
        ``"zero"``（学生缺题按 0 计）或 ``"exclude"``（从结果中剔除该学生）。
    clip : tuple, optional
        ``(lo, hi)`` 总分截断区间，默认不截断。
    """

    alpha: float = 0.5
    theta: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    missing_factor: float = 0.05
    missing_question_policy: str = "zero"
    clip: Optional[Tuple[float, float]] = None


def _keypoint_score(keypoint_scores: Mapping[str, float], kp_id: str, fallback: float = 0.0) -> float:
    if kp_id in keypoint_scores:
        return float(keypoint_scores[kp_id])
    # 容忍 int/str 混用
    for k, v in keypoint_scores.items():
        if str(k) == kp_id:
            return float(v)
    return fallback


def score_evaluation(
    evaluation: Evaluation,
    keypoint_scores: Mapping[str, float],
    params: ScoringParams,
) -> float:
    """对单个（学生 × 题目）评估按公式求该题得分。"""
    th, tm, tl = params.theta
    total = 0.0
    for kp in evaluation.keypoints:
        ms = kp.max_score if kp.max_score > 0 else _keypoint_score(keypoint_scores, kp.keypoint_id)
        if kp.status == STATUS_FULL:
            total += ms * th
        elif kp.status == STATUS_PARTIAL:
            cov = max(0.0, min(1.0, kp.coverage_ratio))
            total += 0.0 if cov <= 0 else ms * (cov ** params.alpha) * tm
        else:  # missing
            total += ms * params.missing_factor * tl
    return total


def compute_scores(
    evaluations: Iterable[Evaluation],
    keypoint_scores: Mapping[str, Mapping[str, float]],
    weights: Mapping[str, float],
    params: ScoringParams,
) -> Tuple[Dict[str, float], PerQuestionScores]:
    """计算整卷总分。

    Parameters
    ----------
    evaluations : iterable of :class:`Evaluation`
        全部（学生 × 题目）评估。
    keypoint_scores : mapping
        ``{question_id: {keypoint_id: max_score}}``，用于评估缺失满分时回退。
    weights : mapping
        ``{question_id: weight}``，权重之和应为 1.0。
    params : ScoringParams
        计分参数。

    Returns
    -------
    (scores, per_question) : tuple
        ``scores`` 为 ``{student_id: 整卷总分}``；``per_question`` 为逐题明细。
    """
    per_q: PerQuestionScores = {}
    students: List[str] = []
    seen = set()

    for ev in evaluations:
        qkp = keypoint_scores.get(ev.question_id, {})
        per_q.setdefault(ev.question_id, {})[ev.student_id] = score_evaluation(ev, qkp, params)
        if ev.student_id not in seen:
            seen.add(ev.student_id)
            students.append(ev.student_id)

    question_ids = sorted(per_q.keys())
    scores: Dict[str, float] = {}
    for sid in students:
        total = 0.0
        complete = True
        for qid in question_ids:
            if sid in per_q[qid]:
                total += per_q[qid][sid] * float(weights.get(qid, 0.0))
            elif params.missing_question_policy == "zero":
                total += 0.0
            else:
                complete = False
                break
        if complete:
            if params.clip is not None:
                total = max(params.clip[0], min(params.clip[1], total))
            scores[sid] = total
    return scores, per_q


def keypoint_scores_from_questions(questions: Mapping[str, Question]) -> Dict[str, Dict[str, float]]:
    """从题目量规提取 ``{question_id: {keypoint_id: max_score}}``。"""
    return {qid: q.keypoint_scores() for qid, q in questions.items()}
