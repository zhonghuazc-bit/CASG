"""端到端编排：把四个环节串成一条可对外调用的服务化管道。

流程：要点分解 -> 要点覆盖评估 -> 加权计分 -> α* 校准。

.. code-block:: python

    from casg import CASG

    casg = CASG(client=my_llm)
    questions = casg.decompose(questions)
    evaluations = casg.evaluate(questions, answers)
    report = casg.calibrate_and_score(evaluations, questions, human_scores)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .decompose import decompose_questions, decompose_subpoints_batch
from .evaluate import evaluate_all
from .io import default_equal_weights
from .llm import LLMClient
from .losses import LossLike
from .metrics import compute_metrics
from .optimize import calibrate_alpha
from .schema import (
    AnswerRow,
    CalibrationResult,
    DataFormatError,
    DistributionTargets,
    Evaluation,
    Question,
    ScoringReport,
)
from .scoring import ScoringParams, compute_scores, keypoint_scores_from_questions


def _normalize_weights(
    questions: Mapping[str, Question],
    weights: Optional[Mapping[str, float]],
) -> Dict[str, float]:
    if weights is None:
        return default_equal_weights(questions.keys())
    missing = [qid for qid in questions if qid not in weights]
    if missing:
        raise DataFormatError(f"以下题目缺少权重: {missing}")
    return {qid: float(weights[qid]) for qid in questions}


@dataclass
class CASG:
    """CASG 服务门面。

    Parameters
    ----------
    client : LLMClient
        LLM 客户端（在线 :class:`~casg.llm.OpenAIChatClient` 或离线
        :class:`~casg.llm.MockLLMClient`）。
    targets : DistributionTargets
        分布目标（损失锚点）。
    params : ScoringParams
        计分参数（θ / missing_factor）。
    max_workers : int
        批量评估的并发度。
    max_score : float
        满分制（默认 100）。
    """

    client: LLMClient
    targets: DistributionTargets = field(default_factory=DistributionTargets)
    params: ScoringParams = field(default_factory=ScoringParams)
    max_workers: int = 4
    max_score: float = 100.0

    # -- 环节① ---------------------------------------------------------------
    def decompose(
        self,
        questions: Mapping[str, Question],
        reference_answers: Optional[Mapping[str, Sequence[str]]] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Question]:
        return decompose_questions(
            questions, self.client, reference_answers,
            max_workers=self.max_workers, on_progress=on_progress,
        )

    def decompose_subpoints(
        self,
        questions: Mapping[str, Question],
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Question]:
        """为已有评分点补充子点（评分点本身不变），使量规达到论文三层。"""
        return decompose_subpoints_batch(
            questions, self.client,
            max_workers=self.max_workers, on_progress=on_progress,
        )

    # -- 环节② ---------------------------------------------------------------
    def evaluate(
        self,
        questions: Mapping[str, Question],
        answers: Iterable[AnswerRow],
        on_progress: Optional[Callable[[str, str], None]] = None,
    ) -> List[Evaluation]:
        return evaluate_all(
            questions, answers, self.client,
            max_workers=self.max_workers, on_progress=on_progress,
        )

    # -- 环节③ ---------------------------------------------------------------
    def score(
        self,
        evaluations: Iterable[Evaluation],
        questions: Mapping[str, Question],
        weights: Optional[Mapping[str, float]] = None,
        alpha: float = 0.5,
    ) -> Dict[str, float]:
        w = _normalize_weights(questions, weights)
        kp_scores = keypoint_scores_from_questions(questions)
        scores, _ = compute_scores(
            evaluations, kp_scores, w, _with_alpha(self.params, alpha)
        )
        return scores

    # -- 环节④ ---------------------------------------------------------------
    def calibrate(
        self,
        evaluations: Iterable[Evaluation],
        questions: Mapping[str, Question],
        human_scores: Mapping[str, float],
        weights: Optional[Mapping[str, float]] = None,
        loss: LossLike = "pdsigma01",
        alpha_bounds: Tuple[float, float] = (0.0, 2.0),
        sweep_step: float = 0.1,
    ) -> CalibrationResult:
        w = _normalize_weights(questions, weights)
        kp_scores = keypoint_scores_from_questions(questions)
        return calibrate_alpha(
            evaluations, kp_scores, w, human_scores,
            loss=loss, targets=self.targets, alpha_bounds=alpha_bounds,
            params=self.params, sweep_step=sweep_step, max_score=self.max_score,
        )

    # -- 编排 ---------------------------------------------------------------
    def calibrate_and_score(
        self,
        evaluations: Iterable[Evaluation],
        questions: Mapping[str, Question],
        human_scores: Optional[Mapping[str, float]] = None,
        weights: Optional[Mapping[str, float]] = None,
        loss: LossLike = "pdsigma01",
        alpha: Optional[float] = None,
    ) -> ScoringReport:
        """校准 α* 并用其打分；若未提供人工评分则使用给定 ``alpha``。"""
        evals = list(evaluations)
        w = _normalize_weights(questions, weights)
        kp_scores = keypoint_scores_from_questions(questions)
        warnings: List[str] = []
        calibration: Optional[CalibrationResult] = None

        if human_scores:
            calibration = self.calibrate(
                evals, questions, human_scores, weights=w, loss=loss
            )
            used_alpha = calibration.alpha_star
        else:
            used_alpha = 0.5 if alpha is None else alpha
            warnings.append("未提供人工评分，跳过 α* 校准，使用 alpha=%s" % used_alpha)

        scores, _ = compute_scores(evals, kp_scores, w, _with_alpha(self.params, used_alpha))
        metrics = compute_metrics(scores, human_scores or {}, max_score=self.max_score)
        return ScoringReport(
            scores=scores, alpha=used_alpha, metrics=metrics,
            calibration=calibration, warnings=warnings,
        )

    def run(
        self,
        questions: Mapping[str, Question],
        answers: Iterable[AnswerRow],
        human_scores: Optional[Mapping[str, float]] = None,
        weights: Optional[Mapping[str, float]] = None,
        loss: LossLike = "pdsigma01",
        reference_answers: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> Tuple[Dict[str, Question], List[Evaluation], ScoringReport]:
        """一键跑通全流程，返回 ``(questions_with_rubrics, evaluations, report)``。"""
        qs = self.decompose(questions, reference_answers) if _needs_rubric(questions) else dict(questions)
        evals = self.evaluate(qs, answers)
        report = self.calibrate_and_score(evals, qs, human_scores, weights=weights, loss=loss)
        return qs, evals, report


def _needs_rubric(questions: Mapping[str, Question]) -> bool:
    return any(not q.keypoints for q in questions.values())


def _with_alpha(params: ScoringParams, alpha: float) -> ScoringParams:
    from dataclasses import replace

    return replace(params, alpha=alpha)
