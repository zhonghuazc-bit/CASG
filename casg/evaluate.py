"""环节②：要点覆盖评估。

对每条（学生 × 题目）作答，调用 LLM 判定每个要点的覆盖状态（full/partial/missing）与
覆盖率。要点满分一律以量规为准，防止模型自行分配分值。
"""

from __future__ import annotations

import concurrent.futures as _futures
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from .llm import LLMClient, extract_json
from .prompts import (
    EVALUATE_SYSTEM_PROMPT,
    _normalize_keypoint_id,
    build_evaluate_user_prompt,
)
from .schema import (
    STATUS_MISSING,
    AnswerRow,
    DataFormatError,
    Evaluation,
    KeypointEvaluation,
    LLMError,
    Question,
    coverage_from_subpoints,
    status_from_coverage,
)


def _match_subpoints(returned: Sequence, all_subpoints: List) -> set:
    """把 LLM 返回的子点标识映射回预定义子点 ID 集合。

    支持按 ``subpoint_id`` 精确匹配，或按子点文本匹配（完全相等或包含关系）。
    """
    matched: set = set()
    for item in returned or []:
        s = str(item).strip()
        if not s:
            continue
        hit = next((sp for sp in all_subpoints if sp.subpoint_id and s == sp.subpoint_id), None)
        if hit is None:
            hit = next(
                (sp for sp in all_subpoints
                 if sp.text and (sp.text == s or sp.text in s or s in sp.text)),
                None,
            )
        if hit is not None:
            matched.add(hit.subpoint_id or hit.text)
    return matched


def _recompute_from_subpoints(kp_eval: KeypointEvaluation, ref) -> KeypointEvaluation:
    """依据预定义子点核算覆盖率与状态，遵循论文 §3.2 的 ``覆盖子点数 / 子点总数``。"""
    subpoints = list(ref.subpoints)
    total = len(subpoints)
    if total == 0:
        return kp_eval

    covered = _match_subpoints(kp_eval.covered_subpoints, subpoints)
    missing = _match_subpoints(kp_eval.missing_subpoints, subpoints)
    all_ids = {sp.subpoint_id or sp.text for sp in subpoints}
    if not missing:
        missing = all_ids - covered
    missing -= covered

    coverage = coverage_from_subpoints(len(covered), total)
    if coverage is None:
        coverage = kp_eval.coverage_ratio
    status = status_from_coverage(coverage, total) or kp_eval.status
    return KeypointEvaluation(
        keypoint_id=kp_eval.keypoint_id,
        status=status,
        coverage_ratio=coverage,
        max_score=ref.max_score,
        name=kp_eval.name or ref.name,
        evidence=kp_eval.evidence,
        covered_subpoints=sorted(covered),
        missing_subpoints=sorted(missing),
        total_subpoints=total,
        reasoning=kp_eval.reasoning,
    )


def parse_evaluate_response(obj: Mapping, question: Question) -> List[KeypointEvaluation]:
    """把覆盖评估响应解析为要点列表，对齐量规、补齐缺失。

    当评分点带有预定义子点时，按子点覆盖情况核算 ``coverage_ratio`` 并推导状态；
    否则回退到模型自报的覆盖率（两层兼容）。
    """
    raw = obj.get("keypoints") if isinstance(obj, Mapping) else None
    if not isinstance(raw, list):
        raise DataFormatError("覆盖评估响应缺少 keypoints 列表")

    rubric_order = {kp.keypoint_id: kp for kp in question.keypoints}
    parsed: Dict[str, KeypointEvaluation] = {}
    for item in raw:
        kp = KeypointEvaluation.from_dict(item)
        kp.keypoint_id = _normalize_keypoint_id(kp.keypoint_id, question)
        ref = rubric_order.get(kp.keypoint_id)
        fallback = ref.max_score if ref else None
        kp = kp.normalized(fallback_max_score=fallback)
        if ref is not None:
            kp.name = kp.name or ref.name
            kp.max_score = ref.max_score  # 满分以量规为准
            if ref.subpoints:
                kp = _recompute_from_subpoints(kp, ref)
        parsed[kp.keypoint_id] = kp

    out: List[KeypointEvaluation] = []
    for kp in question.keypoints:
        if kp.keypoint_id in parsed:
            out.append(parsed[kp.keypoint_id])
        else:
            out.append(
                KeypointEvaluation(
                    keypoint_id=kp.keypoint_id,
                    status=STATUS_MISSING,
                    coverage_ratio=0.0,
                    max_score=kp.max_score,
                    name=kp.name,
                    total_subpoints=len(kp.subpoints),
                    reasoning="LLM 未评估此评分点，默认记为 missing",
                )
            )
    return out


def evaluate_answer(
    question: Question,
    student_id: str,
    answer_text: str,
    client: LLMClient,
    max_retries: int = 3,
    max_answer_chars: int = 3000,
) -> Evaluation:
    """对单条作答执行逐要点覆盖评估。"""
    if not question.keypoints:
        raise DataFormatError(f"题目 {question.question_id} 缺少量规，请先执行要点分解")
    user = build_evaluate_user_prompt(
        question.question_id,
        question.question_text,
        answer_text,
        question.keypoints,
        max_answer_chars=max_answer_chars,
    )
    last_err: Optional[Exception] = None
    for _ in range(max_retries):
        try:
            text = client.complete(EVALUATE_SYSTEM_PROMPT, user)
            obj = extract_json(text)
            keypoints = parse_evaluate_response(obj, question)
            return Evaluation(question_id=question.question_id,
                              student_id=student_id, keypoints=keypoints)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise LLMError(
        f"学生 {student_id} 题目 {question.question_id} 覆盖评估失败: {last_err}"
    )


def evaluate_all(
    questions: Mapping[str, Question],
    answers: Iterable[AnswerRow],
    client: LLMClient,
    max_workers: int = 1,
    max_retries: int = 3,
    skip_empty: bool = True,
    on_progress: Optional[Callable[[str, str], None]] = None,
) -> List[Evaluation]:
    """批量评估所有作答，返回 :class:`Evaluation` 列表。"""
    tasks: List[tuple] = []
    for row in answers:
        question = questions.get(row.question_id)
        if question is None:
            raise DataFormatError(f"作答引用了未知题目: {row.question_id}")
        if not question.keypoints:
            raise DataFormatError(f"题目 {row.question_id} 缺少量规，请先执行要点分解")
        if skip_empty and not (row.answer_text or "").strip():
            continue
        tasks.append((question, row.student_id, row.answer_text))

    def work(item):
        question, sid, text = item
        ev = evaluate_answer(question, sid, text, client, max_retries=max_retries)
        if on_progress:
            on_progress(question.question_id, sid)
        return ev

    if max_workers <= 1:
        return [work(t) for t in tasks]
    with _futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(work, tasks))
