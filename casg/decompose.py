"""环节①：要点分解（构建量规）。

给定题目（可选参考作答），调用 LLM 生成要点与分值。产出的 :class:`Question` 携带
完整 ``keypoints``，可直接作为后续环节的输入。若外部已提供量规，可跳过本环节。
"""

from __future__ import annotations

import concurrent.futures as _futures
from dataclasses import replace
from typing import Callable, Dict, List, Mapping, Optional, Sequence

from .llm import LLMClient, extract_json
from .prompts import (
    DECOMPOSE_SYSTEM_PROMPT,
    SUBSPLIT_SYSTEM_PROMPT,
    build_decompose_user_prompt,
    build_subpoint_user_prompt,
    parse_decompose_response,
    parse_subpoint_response,
)
from .schema import LLMError, Question


def decompose_question(
    question: Question,
    client: LLMClient,
    reference_answers: Optional[Sequence[str]] = None,
    max_retries: int = 3,
) -> Question:
    """为单道题生成要点量规，返回带 ``keypoints`` 的新 :class:`Question`。"""
    user = build_decompose_user_prompt(question, reference_answers)
    last_err: Optional[Exception] = None
    for _ in range(max_retries):
        try:
            text = client.complete(DECOMPOSE_SYSTEM_PROMPT, user)
            obj = extract_json(text)
            keypoints = parse_decompose_response(obj, question)
            return replace(question, keypoints=keypoints)
        except Exception as exc:  # noqa: BLE001 - 汇总为 LLMError
            last_err = exc
    raise LLMError(f"题目 {question.question_id} 要点分解失败: {last_err}")


def decompose_questions(
    questions: Mapping[str, Question],
    client: LLMClient,
    reference_answers: Optional[Mapping[str, Sequence[str]]] = None,
    max_workers: int = 1,
    max_retries: int = 3,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Question]:
    """批量要点分解。

    仅处理 ``keypoints`` 为空的题目；已有量规的题目原样保留。
    """
    pending = [q for q in questions.values() if not q.keypoints]
    done: Dict[str, Question] = {qid: q for qid, q in questions.items() if q.keypoints}

    def work(q: Question) -> Question:
        refs = (reference_answers or {}).get(q.question_id)
        return decompose_question(q, client, refs, max_retries=max_retries)

    if max_workers <= 1:
        results = [work(q) for q in pending]
    else:
        with _futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(work, pending))

    for q in results:
        done[q.question_id] = q
        if on_progress:
            on_progress(q.question_id)
    return done


def decompose_subpoints(
    question: Question,
    client: LLMClient,
    max_retries: int = 3,
) -> Question:
    """为已有评分点补充子点，保留 id/name/max_score/description/reference_answer 不变。

    适用于已有评分点量规、但子点尚未固化的场景，对应论文 §3.2 的子点分解。
    """
    from .schema import DataFormatError

    if not question.keypoints:
        raise DataFormatError(f"题目 {question.question_id} 无评分点，无法分解子点")

    user = build_subpoint_user_prompt(question)
    last_err: Optional[Exception] = None
    for _ in range(max_retries):
        try:
            text = client.complete(SUBSPLIT_SYSTEM_PROMPT, user)
            obj = extract_json(text)
            subs_by_kp = parse_subpoint_response(obj, question)
            new_kps = [
                replace(kp, subpoints=subs_by_kp[kp.keypoint_id])
                if subs_by_kp.get(kp.keypoint_id) else kp
                for kp in question.keypoints
            ]
            return replace(question, keypoints=new_kps)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise LLMError(f"题目 {question.question_id} 子点分解失败: {last_err}")


def decompose_subpoints_batch(
    questions: Mapping[str, Question],
    client: LLMClient,
    max_workers: int = 1,
    max_retries: int = 3,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Question]:
    """批量子点分解；仅处理「有评分点但尚无任何子点」的题目，其余原样保留。"""
    pending = [
        q for q in questions.values()
        if q.keypoints and not any(kp.subpoints for kp in q.keypoints)
    ]
    done: Dict[str, Question] = dict(questions)

    if max_workers <= 1:
        results = [decompose_subpoints(q, client, max_retries) for q in pending]
    else:
        with _futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(
                lambda q: decompose_subpoints(q, client, max_retries), pending
            ))

    for q in results:
        done[q.question_id] = q
        if on_progress:
            on_progress(q.question_id)
    return done
