"""CASG: Coverage-Aware Structured Grading.

面向 LLM 主观题评分的分布感知校准 SDK。把评分建模为四步可复用管线：

1. :func:`casg.decompose.decompose_questions` 要点分解（构建量规）
2. :func:`casg.evaluate.evaluate_all` 要点覆盖评估
3. :func:`casg.scoring.compute_scores` 加权总分
4. :func:`casg.optimize.calibrate_alpha` 分布目标下的 α* 校准
"""

from .decompose import (
    decompose_question,
    decompose_questions,
    decompose_subpoints,
    decompose_subpoints_batch,
)
from .evaluate import evaluate_all, evaluate_answer
from .io import (
    default_equal_weights,
    load_answers,
    load_evaluations,
    load_human_scores,
    load_questions,
    load_weights,
    save_evaluations,
    save_report,
    save_scores,
)
from .llm import LLMClient, MockLLMClient, OpenAIChatClient, extract_json
from .losses import (
    LossFunction,
    LossTerm,
    builtin_config_path,
    builtin_losses,
    load_loss_config,
    resolve_loss,
)
from .metrics import compute_metrics, quadratic_weighted_kappa
from .optimize import calibrate_alpha
from .pipeline import CASG
from .scoring import ScoringParams, compute_scores, keypoint_scores_from_questions
from .schema import (
    AnswerRow,
    CalibrationResult,
    CasgError,
    DataFormatError,
    DistributionTargets,
    Evaluation,
    Keypoint,
    KeypointEvaluation,
    LLMError,
    Question,
    ScoringReport,
    Subpoint,
    coverage_from_subpoints,
    status_from_coverage,
)

__version__ = "1.0.0"

__all__ = [
    # 门面
    "CASG",
    # 环节
    "decompose_question",
    "decompose_questions",
    "decompose_subpoints",
    "decompose_subpoints_batch",
    "evaluate_answer",
    "evaluate_all",
    "compute_scores",
    "calibrate_alpha",
    "compute_metrics",
    "quadratic_weighted_kappa",
    # 配置
    "ScoringParams",
    "DistributionTargets",
    "keypoint_scores_from_questions",
    # 损失
    "LossFunction",
    "LossTerm",
    "builtin_losses",
    "resolve_loss",
    # LLM
    "LLMClient",
    "OpenAIChatClient",
    "MockLLMClient",
    "extract_json",
    # IO
    "load_questions",
    "load_answers",
    "load_human_scores",
    "load_weights",
    "load_evaluations",
    "save_evaluations",
    "save_scores",
    "save_report",
    "default_equal_weights",
    # 数据模型
    "Question",
    "Keypoint",
    "Subpoint",
    "coverage_from_subpoints",
    "status_from_coverage",
    "AnswerRow",
    "Evaluation",
    "KeypointEvaluation",
    "CalibrationResult",
    "ScoringReport",
    # 异常
    "CasgError",
    "DataFormatError",
    "LLMError",
]
