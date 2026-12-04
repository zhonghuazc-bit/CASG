"""CASG 输入/输出的文件读写与格式校验。

支持的落盘格式与最小示例见 README。读取器对常见写法保持宽容（例如整卷总分对象或
记录数组均可），写出器统一输出规范化 JSON / JSONL。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Union

from .schema import (
    AnswerRow,
    DataFormatError,
    Evaluation,
    Question,
    ScoringReport,
    KeypointEvaluation,
)

PathLike = Union[str, Path]


def _read_json(path: PathLike) -> Any:
    p = Path(path)
    if not p.exists():
        raise DataFormatError(f"文件不存在: {p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: PathLike) -> List[Any]:
    p = Path(path)
    if not p.exists():
        raise DataFormatError(f"文件不存在: {p}")
    rows: List[Any] = []
    with p.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DataFormatError(f"{p} 第 {lineno} 行不是合法 JSON: {exc}") from exc
    return rows


def _read_records(path: PathLike, container_key: str) -> List[Any]:
    """读取记录数组，兼容 ``*.jsonl``、裸数组、``{"<key>": [...]}`` 三种写法。"""
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        return _read_jsonl(p)
    data = _read_json(p)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get(container_key), list):
        return data[container_key]
    raise DataFormatError(
        f"{p} 应为记录数组或 {{'{container_key}': [...]}}；实际为 {type(data).__name__}"
    )


def load_questions(path: PathLike) -> Dict[str, Question]:
    """读取题目与量规，返回 ``{question_id: Question}``。"""
    questions: Dict[str, Question] = {}
    for rec in _read_records(path, "questions"):
        q = Question.from_dict(rec)
        if q.question_id in questions:
            raise DataFormatError(f"question_id 重复: {q.question_id}")
        questions[q.question_id] = q
    if not questions:
        raise DataFormatError(f"{path} 未包含任何题目")
    return questions


def load_answers(path: PathLike) -> List[AnswerRow]:
    """读取学生作答记录，返回 :class:`AnswerRow` 列表。

    兼容两种结构：

    * 记录数组 / JSONL：``[{"question_id": .., "student_id": .., "answer_text": ..}, ...]``
    * 嵌套对象：``{"Q1": {"S001": "答案文本", ...}, ...}``
    """
    p = Path(path)
    if p.suffix.lower() != ".jsonl":
        data = _read_json(p)
        if isinstance(data, dict) and all(isinstance(v, dict) for v in data.values()):
            rows: List[AnswerRow] = []
            for qid, per_student in data.items():
                for sid, text in per_student.items():
                    rows.append(AnswerRow(question_id=str(qid), student_id=str(sid), answer_text=str(text)))
            if not rows:
                raise DataFormatError(f"{path} 未包含任何答案记录")
            return rows

    return [AnswerRow.from_dict(r) for r in _read_records(p, "answers")]


def load_human_scores(path: PathLike) -> Dict[str, float]:
    """读取人工评分基线（整卷总分），返回 ``{student_id: score}``。

    兼容两种结构：

    * 映射：``{"S001": 82.5, ...}``
    * 记录数组：``[{"student_id": "S001", "score": 82.5}, ...]``
    """
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        records = _read_jsonl(p)
    else:
        data = _read_json(p)
        if isinstance(data, dict) and isinstance(data.get("scores"), (dict, list)):
            data = data["scores"]
        if isinstance(data, dict) and all(not isinstance(v, (dict, list)) for v in data.values()):
            return {str(k): float(v) for k, v in data.items()}
        if isinstance(data, dict) and isinstance(data.get("students"), list):
            data = data["students"]
        records = data

    if not isinstance(records, list):
        raise DataFormatError(
            f"{path} 应为 {{student_id: score}} 映射或记录数组；实际为 {type(records).__name__}"
        )
    out: Dict[str, float] = {}
    for rec in records:
        if not isinstance(rec, dict):
            raise DataFormatError("人工评分记录应为对象")
        sid = rec.get("student_id")
        score = rec.get("score", rec.get("human_score", rec.get("human_total_100")))
        if sid is None or score is None:
            raise DataFormatError("人工评分记录需包含 student_id 与 score")
        out[str(sid)] = float(score)
    if not out:
        raise DataFormatError(f"{path} 未包含任何人工评分")
    return out


def load_weights(path: PathLike) -> Dict[str, float]:
    """读取题目权重 ``{question_id: weight}``；权重之和应为 1.0。"""
    data = _read_json(path)
    if isinstance(data, dict) and isinstance(data.get("weights"), dict):
        data = data["weights"]
    if not isinstance(data, dict):
        raise DataFormatError(f"{path} 应为 {{question_id: weight}} 映射")
    return {str(k): float(v) for k, v in data.items()}


def default_equal_weights(question_ids: Iterable[str]) -> Dict[str, float]:
    """生成等权权重，使权重之和为 1.0。"""
    qids = list(question_ids)
    if not qids:
        raise DataFormatError("无法为空题目集合生成权重")
    w = 1.0 / len(qids)
    return {qid: w for qid in qids}


def save_evaluations(evaluations: Iterable[Evaluation], path: PathLike) -> None:
    """写出逐要点评估结果，结构 ``{"<qid>": {"<sid>": {...}}}``。"""
    by_q: Dict[str, Dict[str, Any]] = {}
    for ev in evaluations:
        by_q.setdefault(ev.question_id, {})[ev.student_id] = ev.to_dict()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(by_q, f, ensure_ascii=False, indent=2)


def load_evaluations(path: PathLike) -> List[Evaluation]:
    """读取 :func:`save_evaluations` 写出的评估文件。"""
    data = _read_json(path)
    out: List[Evaluation] = []
    if isinstance(data, dict):
        for qid, per_student in data.items():
            if not isinstance(per_student, dict):
                continue
            for sid, ev in per_student.items():
                if isinstance(ev, dict) and "keypoints" in ev:
                    out.append(
                        Evaluation(
                            question_id=str(qid),
                            student_id=str(sid),
                            keypoints=[KeypointEvaluation.from_dict(k) for k in ev["keypoints"]],
                        )
                    )
    if not out:
        raise DataFormatError(f"{path} 未包含可解析的评估结果")
    return out


def save_scores(scores: Mapping[str, float], path: PathLike) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump({str(k): round(float(v), 4) for k, v in scores.items()}, f,
                  ensure_ascii=False, indent=2)


def save_report(report: ScoringReport, path: PathLike) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
