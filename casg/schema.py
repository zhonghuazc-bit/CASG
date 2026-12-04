"""CASG 对外数据契约。

本模块定义 SDK 全部输入/输出的规范化数据模型，是外部系统对接的唯一契约层。
所有模型均可无损地双向序列化（``to_dict`` / ``from_dict``），便于持久化与跨进程传输。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

# 覆盖状态取值，与提示词约定一致
STATUS_FULL = "full"
STATUS_PARTIAL = "partial"
STATUS_MISSING = "missing"
VALID_STATUSES = {STATUS_FULL, STATUS_PARTIAL, STATUS_MISSING}


class CasgError(Exception):
    """SDK 基础异常。"""


class DataFormatError(CasgError):
    """输入数据不符合契约。"""


class LLMError(CasgError):
    """LLM 调用或响应解析失败。"""


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def coverage_from_subpoints(covered: int, total: int) -> Optional[float]:
    """按论文 §3.2 公式由子点核算覆盖率：``覆盖子点数 / 子点总数``。

    子点总数为 0 时返回 ``None``，调用方应回退到模型自报的覆盖率。
    """
    if total <= 0:
        return None
    return max(0.0, min(1.0, covered / total))


def status_from_coverage(coverage: float, total: int) -> Optional[str]:
    """由覆盖率与子点总数推导覆盖状态；无子点信息时返回 ``None``。"""
    if total <= 0:
        return None
    if coverage >= 1.0:
        return STATUS_FULL
    if coverage <= 0.0:
        return STATUS_MISSING
    return STATUS_PARTIAL


@dataclass
class Subpoint:
    """子点（量规最细粒度单元）。

    论文 §3.2 三层结构的最内层：每个评分点预先分解为若干子点，分解在评估前固定，
    对同一题目的所有学生答案保持一致；``coverage_ratio`` 即被覆盖子点占子点总数的比例。

    Attributes
    ----------
    subpoint_id : str
        子点标识，建议形如 ``"1.1"``（评分点序号.子点序号）。
    text : str
        子点描述，即评分点内部的具体细节或关键概念。
    """

    subpoint_id: str
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, obj: Any) -> "Subpoint":
        if isinstance(obj, str):
            return cls(subpoint_id="", text=obj)
        if not isinstance(obj, dict):
            raise DataFormatError(f"subpoint 应为字符串或对象，实际为 {type(obj).__name__}")
        sp_id = obj.get("subpoint_id", obj.get("id", ""))
        text = obj.get("text", obj.get("desc", obj.get("description", obj.get("name", ""))))
        return cls(subpoint_id=str(sp_id), text=str(text))


@dataclass
class Keypoint:
    """评分要点（量规单元）。

    Attributes
    ----------
    keypoint_id : str
        要点在题目内的唯一标识，建议使用连续整数或稳定短串（如 ``"1"``、``"kp1"``）。
    name : str
        要点名称。
    max_score : float
        该要点满分（题目内各要点满分之和应等于题目满分）。
    description : str
        评分要点，判断学生是否涉及该主题。
    reference_answer : str
        详细答案，判断学生是否全面、准确。
    subpoints : list of Subpoint
        子点层；留空时该要点退化为两层评估（向后兼容），由模型自报覆盖率。
    """

    keypoint_id: str
    name: str = ""
    max_score: float = 0.0
    description: str = ""
    reference_answer: str = ""
    subpoints: List[Subpoint] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, obj: Dict[str, Any]) -> "Keypoint":
        if not isinstance(obj, dict):
            raise DataFormatError(f"keypoint 应为对象，实际为 {type(obj).__name__}")
        kp_id = obj.get("keypoint_id", obj.get("id", obj.get("kp_id")))
        if kp_id is None:
            raise DataFormatError("keypoint 缺少 keypoint_id")
        raw_sub = obj.get("subpoints", obj.get("sub_points", [])) or []
        return cls(
            keypoint_id=str(kp_id),
            name=str(obj.get("name", obj.get("kp_name", ""))),
            max_score=_as_float(obj.get("max_score", obj.get("kp_score", 0.0))),
            description=str(obj.get("description", obj.get("desc", ""))),
            reference_answer=str(obj.get("reference_answer", obj.get("answer", ""))),
            subpoints=[Subpoint.from_dict(s) for s in raw_sub],
        )


@dataclass
class Question:
    """题目及其量规。``keypoints`` 可留空，由 :func:`casg.decompose` 生成。"""

    question_id: str
    question_text: str
    max_score: float = 100.0
    keypoints: List[Keypoint] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question_text": self.question_text,
            "max_score": self.max_score,
            "keypoints": [kp.to_dict() for kp in self.keypoints],
        }

    @classmethod
    def from_dict(cls, obj: Dict[str, Any]) -> "Question":
        if not isinstance(obj, dict):
            raise DataFormatError("question 应为对象")
        qid = obj.get("question_id")
        if qid is None:
            raise DataFormatError("question 缺少 question_id")
        kps = obj.get("keypoints", []) or []
        return cls(
            question_id=str(qid),
            question_text=str(obj.get("question_text", obj.get("text", ""))),
            max_score=_as_float(obj.get("max_score", 100.0), 100.0),
            keypoints=[Keypoint.from_dict(k) for k in kps],
        )

    def keypoint_scores(self) -> Dict[str, float]:
        return {kp.keypoint_id: kp.max_score for kp in self.keypoints}


@dataclass
class AnswerRow:
    """一条学生作答记录（题目-学生-答案三元组）。"""

    question_id: str
    student_id: str
    answer_text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, obj: Dict[str, Any]) -> "AnswerRow":
        if not isinstance(obj, dict):
            raise DataFormatError("answer 记录应为对象")
        for key in ("question_id", "student_id"):
            if obj.get(key) is None:
                raise DataFormatError(f"answer 记录缺少 {key}")
        return cls(
            question_id=str(obj["question_id"]),
            student_id=str(obj["student_id"]),
            answer_text=str(obj.get("answer_text", obj.get("answer", ""))),
        )


@dataclass
class KeypointEvaluation:
    """单个要点的覆盖评估结果。"""

    keypoint_id: str
    status: str
    coverage_ratio: float = 0.0
    max_score: float = 0.0
    name: str = ""
    evidence: str = ""
    covered_subpoints: List[str] = field(default_factory=list)
    missing_subpoints: List[str] = field(default_factory=list)
    total_subpoints: int = 0
    reasoning: str = ""

    def normalized(self, fallback_max_score: Optional[float] = None) -> "KeypointEvaluation":
        """将状态与覆盖率规整到合法范围；缺失要点满分时用回退值补齐。"""
        status = self.status if self.status in VALID_STATUSES else STATUS_MISSING
        coverage = self.coverage_ratio
        if status == STATUS_FULL:
            coverage = 1.0
        elif status == STATUS_MISSING:
            coverage = 0.0
        else:
            coverage = max(0.0, min(1.0, coverage))
        max_score = self.max_score
        if max_score <= 0 and fallback_max_score is not None:
            max_score = fallback_max_score
        return KeypointEvaluation(
            keypoint_id=self.keypoint_id,
            status=status,
            coverage_ratio=coverage,
            max_score=max_score,
            name=self.name,
            evidence=self.evidence,
            covered_subpoints=list(self.covered_subpoints),
            missing_subpoints=list(self.missing_subpoints),
            total_subpoints=self.total_subpoints,
            reasoning=self.reasoning,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, obj: Dict[str, Any]) -> "KeypointEvaluation":
        if not isinstance(obj, dict):
            raise DataFormatError("keypoint evaluation 应为对象")
        kp_id = obj.get("keypoint_id", obj.get("id"))
        if kp_id is None:
            raise DataFormatError("keypoint evaluation 缺少 keypoint_id")
        return cls(
            keypoint_id=str(kp_id),
            status=str(obj.get("status", STATUS_MISSING)),
            coverage_ratio=_as_float(obj.get("coverage_ratio", 0.0)),
            max_score=_as_float(obj.get("max_score", 0.0)),
            name=str(obj.get("name", "")),
            evidence=str(obj.get("evidence", "")),
            covered_subpoints=list(obj.get("covered_subpoints", []) or []),
            missing_subpoints=list(obj.get("missing_subpoints", []) or []),
            total_subpoints=int(obj.get("total_subpoints", 0) or 0),
            reasoning=str(obj.get("reasoning", "")),
        )


@dataclass
class Evaluation:
    """一个学生在某道题上的逐要点评估，是环节③计分的直接输入。"""

    question_id: str
    student_id: str
    keypoints: List[KeypointEvaluation] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "student_id": self.student_id,
            "keypoints": [kp.to_dict() for kp in self.keypoints],
        }

    @classmethod
    def from_dict(cls, obj: Dict[str, Any]) -> "Evaluation":
        if not isinstance(obj, dict):
            raise DataFormatError("evaluation 应为对象")
        return cls(
            question_id=str(obj.get("question_id", "")),
            student_id=str(obj.get("student_id", "")),
            keypoints=[KeypointEvaluation.from_dict(k) for k in obj.get("keypoints", []) or []],
        )


@dataclass
class DistributionTargets:
    """分布目标（损失函数的锚点）。

    P 为难度（``1 - 均值/100``），D 为区分度，sigma 为标准差。默认值与论文一致。
    """

    P: float = 0.20
    D: float = 0.30
    sigma: float = 10.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CalibrationResult:
    """环节④ α* 校准结果。"""

    alpha_star: float
    loss: float
    loss_name: str
    targets: DistributionTargets
    metrics: Dict[str, float]
    sweep: List[Dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alpha_star": self.alpha_star,
            "loss": self.loss,
            "loss_name": self.loss_name,
            "targets": self.targets.to_dict(),
            "metrics": dict(self.metrics),
            "sweep": list(self.sweep),
        }


@dataclass
class ScoringReport:
    """一次完整评分运行的产出汇总。"""

    scores: Dict[str, float]
    alpha: float
    metrics: Dict[str, float] = field(default_factory=dict)
    calibration: Optional[CalibrationResult] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scores": dict(self.scores),
            "alpha": self.alpha,
            "metrics": dict(self.metrics),
            "calibration": self.calibration.to_dict() if self.calibration else None,
            "warnings": list(self.warnings),
        }
