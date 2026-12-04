"""环节④：在分布目标下连续求解最优 α*。

在 ``alpha_bounds``（默认 ``[0, 2]``）内用有界 Brent 法最小化损失函数，
损失由环节③总分经 :func:`casg.metrics.compute_metrics` 得到的分布指标计算。
同时给出网格扫描轨迹，便于诊断损失曲面。
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

from scipy.optimize import minimize_scalar

from .losses import LossLike, resolve_loss
from .metrics import compute_metrics
from .schema import CalibrationResult, DistributionTargets, Evaluation
from .scoring import ScoringParams, compute_scores


def _metrics_at(
    alpha: float,
    evaluations: Iterable[Evaluation],
    keypoint_scores: Mapping[str, Mapping[str, float]],
    weights: Mapping[str, float],
    human: Mapping[str, float],
    params: ScoringParams,
    max_score: float,
) -> Dict[str, float]:
    p = replace(params, alpha=float(alpha))
    scores, _ = compute_scores(evaluations, keypoint_scores, weights, p)
    return compute_metrics(scores, human, max_score=max_score)


def calibrate_alpha(
    evaluations: Iterable[Evaluation],
    keypoint_scores: Mapping[str, Mapping[str, float]],
    weights: Mapping[str, float],
    human_scores: Mapping[str, float],
    loss: LossLike = "pdsigma01",
    targets: Optional[DistributionTargets] = None,
    alpha_bounds: Tuple[float, float] = (0.0, 2.0),
    params: Optional[ScoringParams] = None,
    sweep_step: float = 0.1,
    max_score: float = 100.0,
    xatol: float = 1e-6,
    maxiter: int = 100,
) -> CalibrationResult:
    """连续求解 α* 并返回校准结果。

    Parameters
    ----------
    evaluations : iterable of :class:`Evaluation`
    keypoint_scores : mapping
        ``{question_id: {keypoint_id: max_score}}``。
    weights : mapping
        ``{question_id: weight}``。
    human_scores : mapping
        ``{student_id: 人工总分}``，作为分布对齐的参照。
    loss : str | dict | callable
        损失名、损失定义字典或自定义函数，默认论文正式式 ``pdsigma01``。
    targets : DistributionTargets, optional
        分布目标，默认 ``P=0.20, D=0.30, sigma=10``。
    alpha_bounds : (float, float)
        α 搜索区间。
    params : ScoringParams, optional
        计分参数（θ / missing_factor 等）；其 ``alpha`` 会被求解覆盖。
    sweep_step : float
        网格扫描步长（用于输出诊断轨迹）。

    Returns
    -------
    CalibrationResult
    """
    evals = list(evaluations)
    targets = targets or DistributionTargets()
    params = params or ScoringParams()
    loss_fn = resolve_loss(loss, targets)

    def objective(a: float) -> float:
        m = _metrics_at(a, evals, keypoint_scores, weights, human_scores, params, max_score)
        if not m:
            return float("inf")
        return loss_fn(m)

    res = minimize_scalar(
        objective, bounds=(alpha_bounds[0], alpha_bounds[1]),
        method="bounded", options={"maxiter": maxiter, "xatol": xatol},
    )
    alpha_star = float(res.x)

    sweep: List[Dict[str, float]] = []
    lo, hi = alpha_bounds
    steps = int(round((hi - lo) / sweep_step)) + 1
    for i in range(steps):
        a = round(lo + i * sweep_step, 6)
        if a > hi + 1e-9:
            break
        m = _metrics_at(a, evals, keypoint_scores, weights, human_scores, params, max_score)
        if not m:
            continue
        sweep.append({"alpha": a, "loss": loss_fn(m), **m})

    m_star = _metrics_at(alpha_star, evals, keypoint_scores, weights, human_scores, params, max_score)
    return CalibrationResult(
        alpha_star=round(alpha_star, 6),
        loss=loss_fn(m_star) if m_star else float("nan"),
        loss_name=loss_fn.name,
        targets=targets,
        metrics=m_star,
        sweep=sweep,
    )
