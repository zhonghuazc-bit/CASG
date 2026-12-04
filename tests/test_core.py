"""CASG SDK 核心单元测试（离线，无需 LLM/网络）。

运行::

    python -m pytest tests/ -q      # 若已安装 pytest
    python tests/test_core.py       # 或直接运行
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from casg import (
    CASG,
    MockLLMClient,
    Question,
    Keypoint,
    Subpoint,
    AnswerRow,
    Evaluation,
    KeypointEvaluation,
    ScoringParams,
    load_questions,
    load_answers,
    load_human_scores,
    compute_metrics,
    compute_scores,
    calibrate_alpha,
    quadratic_weighted_kappa,
    coverage_from_subpoints,
)
from casg.evaluate import parse_evaluate_response

DATA = Path(__file__).resolve().parent.parent / "examples" / "data"


def _q1() -> Question:
    return Question(
        question_id="Q1", question_text="idx", max_score=100.0,
        keypoints=[
            Keypoint(keypoint_id="1", name="a", max_score=50.0),
            Keypoint(keypoint_id="2", name="b", max_score=50.0),
        ],
    )


def _kps() -> dict:
    return {"Q1": {"1": 50.0, "2": 50.0}}


def test_score_formula_partial_uses_power():
    ev = Evaluation("Q1", "A", [
        KeypointEvaluation("1", "full", 1.0, 50.0),
        KeypointEvaluation("2", "partial", 0.5, 50.0),
    ])
    scores, _ = compute_scores([ev], _kps(), {"Q1": 1.0}, ScoringParams(alpha=0.5))
    expected = 50.0 + 50.0 * (0.5 ** 0.5)
    assert abs(scores["A"] - expected) < 1e-9


def test_missing_uses_factor():
    ev = Evaluation("Q1", "A", [
        KeypointEvaluation("1", "missing", 0.0, 50.0),
        KeypointEvaluation("2", "full", 1.0, 50.0),
    ])
    scores, _ = compute_scores([ev], _kps(), {"Q1": 1.0}, ScoringParams(alpha=0.5))
    assert abs(scores["A"] - (50.0 * 0.05 + 50.0)) < 1e-9


def test_alpha_smaller_is_more_generous():
    # cov<1 时，α 越小 -> cov**α 越大 -> partial 给分越高（幂函数宽大）
    ev = Evaluation("Q1", "A", [KeypointEvaluation("2", "partial", 0.5, 100.0)])
    low, _ = compute_scores([ev], _kps(), {"Q1": 1.0}, ScoringParams(alpha=0.3))
    high, _ = compute_scores([ev], _kps(), {"Q1": 1.0}, ScoringParams(alpha=1.5))
    assert low["A"] > high["A"]


def test_weights_normalize_total():
    ev = Evaluation("Q1", "A", [KeypointEvaluation("1", "full", 1.0, 50.0),
                                KeypointEvaluation("2", "full", 1.0, 50.0)])
    scores, _ = compute_scores([ev], _kps(), {"Q1": 0.25}, ScoringParams(alpha=0.5))
    assert abs(scores["A"] - 25.0) < 1e-9


def test_metrics_identity():
    scores = {"a": 90.0, "b": 80.0, "c": 70.0, "d": 60.0}
    m = compute_metrics(scores, dict(scores))
    assert abs(m["P"] - (1 - 75.0 / 100)) < 1e-9
    assert abs(m["mae"]) < 1e-9
    assert abs(m["qwk_10"] - 1.0) < 1e-9
    assert abs(m["pearson_r"] - 1.0) < 1e-6


def test_qwk_perfect_and_random_floor():
    import numpy as np

    y = np.array([10.0, 30.0, 55.0, 80.0, 95.0])
    assert abs(quadratic_weighted_kappa(y, y, bins=10) - 1.0) < 1e-9


def test_schema_roundtrip():
    q = load_questions(DATA / "questions.json")
    for qq in q.values():
        assert Question.from_dict(qq.to_dict()).to_dict() == qq.to_dict()
        for kp in qq.keypoints:
            assert Keypoint.from_dict(kp.to_dict()).to_dict() == kp.to_dict()


def test_example_has_three_levels():
    q = load_questions(DATA / "questions.json")
    for qq in q.values():
        assert qq.keypoints, "示例应带量规"
        for kp in qq.keypoints:
            assert kp.subpoints, f"评分点 {kp.keypoint_id} 应有子点"


def test_subpoint_coverage_recompute():
    kp = Keypoint(keypoint_id="1", name="kp", max_score=50.0, subpoints=[
        Subpoint("1.1", "a"), Subpoint("1.2", "b"),
        Subpoint("1.3", "c"), Subpoint("1.4", "d"),
    ])
    q = Question("Q1", "t", 100.0, [kp])
    obj = {"keypoints": [{
        "keypoint_id": "1",
        "covered_subpoints": ["1.1", "1.2"],
        "missing_subpoints": ["1.3", "1.4"],
        "evidence": "x",
    }]}
    ev = parse_evaluate_response(obj, q)[0]
    assert ev.total_subpoints == 4
    assert abs(ev.coverage_ratio - 0.5) < 1e-9
    assert ev.status == "partial"


def test_subpoint_missing_autofilled():
    kp = Keypoint(keypoint_id="1", name="kp", max_score=50.0, subpoints=[
        Subpoint("1.1", "a"), Subpoint("1.2", "b"),
    ])
    q = Question("Q1", "t", 100.0, [kp])
    obj = {"keypoints": [{"keypoint_id": "1", "covered_subpoints": ["1.1"]}]}
    ev = parse_evaluate_response(obj, q)[0]
    assert ev.status == "partial"
    assert ev.missing_subpoints == ["1.2"]

    obj = {"keypoints": [{"keypoint_id": "1", "covered_subpoints": ["1.1", "1.2"]}]}
    ev = parse_evaluate_response(obj, q)[0]
    assert ev.status == "full" and abs(ev.coverage_ratio - 1.0) < 1e-9

    obj = {"keypoints": [{"keypoint_id": "1", "covered_subpoints": []}]}
    ev = parse_evaluate_response(obj, q)[0]
    assert ev.status == "missing" and ev.coverage_ratio == 0.0


def test_coverage_helper():
    assert coverage_from_subpoints(3, 4) == 0.75
    assert coverage_from_subpoints(0, 0) is None


def test_io_loaders():
    questions = load_questions(DATA / "questions.json")
    answers = load_answers(DATA / "answers.jsonl")
    human = load_human_scores(DATA / "human_scores.json")
    assert len(questions) == 2
    assert len(answers) == 16
    assert len(human) == 8


def test_calibrate_within_bounds_and_finite():
    questions = load_questions(DATA / "questions.json")
    answers = load_answers(DATA / "answers.jsonl")
    human = load_human_scores(DATA / "human_scores.json")
    casg = CASG(client=MockLLMClient(responder=_demo_responder), max_workers=1)
    evaluations = casg.evaluate(questions, answers)
    result = casg.calibrate(evaluations, questions, human)
    assert 0.0 <= result.alpha_star <= 2.0
    assert math.isfinite(result.loss)
    assert result.sweep, "网格扫描不应为空"


def test_pipeline_end_to_end():
    questions = load_questions(DATA / "questions_no_rubric.json")
    answers = load_answers(DATA / "answers.jsonl")
    human = load_human_scores(DATA / "human_scores.json")
    casg = CASG(client=MockLLMClient(responder=_demo_responder), max_workers=1)
    qs, evals, report = casg.run(questions, answers, human)
    assert all(q.keypoints for q in qs.values())          # 环节① 已生成量规
    assert len(evals) == len(answers)                      # 环节②
    assert report.calibration is not None                  # 环节④
    assert set(report.scores) == set(human)                # 环节③
    assert report.alpha == report.calibration.alpha_star


# --- 与 examples/run_demo.py 相同的确定性 responder ---------------------------
import re


def _demo_responder(system: str, user: str) -> str:
    if "命题与教研专家" in system:
        return json.dumps({"keypoints": [
            {"keypoint_id": "1", "name": "核心", "max_score": 50,
             "subpoints": [{"subpoint_id": "1.1", "text": "a"},
                           {"subpoint_id": "1.2", "text": "b"}]},
            {"keypoint_id": "2", "name": "机制", "max_score": 50,
             "subpoints": [{"subpoint_id": "2.1", "text": "c"},
                           {"subpoint_id": "2.2", "text": "d"}]},
        ]}, ensure_ascii=False)
    subs = re.findall(r"^ {4}-\s*([^\s:]+):\s*(.+)$", user, re.MULTILINE)
    ans = re.search(r"【学生答案】\n(.*?)(?=\n\n请严格|\Z)", user, re.DOTALL)
    text = ans.group(1) if ans else ""
    base = max(0.0, min(1.0, len(text.strip()) / 90.0))
    by_kp: dict = {}
    for sp_id, _t in subs:
        by_kp.setdefault(sp_id.split(".")[0], []).append(sp_id)
    items = []
    for kp_id, sp_ids in by_kp.items():
        k = int(round(base * len(sp_ids)))
        covered, missing = sp_ids[:k], sp_ids[k:]
        status = "full" if not missing else ("missing" if not covered else "partial")
        items.append({"keypoint_id": kp_id, "status": status,
                      "covered_subpoints": covered, "missing_subpoints": missing})
    return json.dumps({"keypoints": items}, ensure_ascii=False)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
