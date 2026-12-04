"""CASG SDK 端到端演示（离线，使用 MockLLM，无需 API key）。

演示四个环节：
  ① 要点分解  -> ② 要点覆盖评估 -> ③ 加权计分 -> ④ α* 校准

运行::

    python examples/run_demo.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from casg import CASG, MockLLMClient, load_answers, load_human_scores, load_questions

DATA = Path(__file__).resolve().parent / "data"


# ---------------------------------------------------------------------------
# 一个确定性的“假 LLM”，仅用于离线演示：根据答案长度给出覆盖度
# ---------------------------------------------------------------------------
def _parse_eval_request(user: str):
    qid = re.search(r"题目ID:\s*(\S+)", user)
    subpoints = re.findall(r"^ {4}-\s*([^\s:]+):\s*(.+)$", user, re.MULTILINE)
    # 学生答案是【学生答案】之后、末尾指令之前的段落
    answer = re.search(r"【学生答案】\n(.*?)(?=\n\n请严格|\Z)", user, re.DOTALL)
    return (qid.group(1) if qid else "?"), subpoints, (answer.group(1) if answer else "")


def _base_coverage(text: str) -> float:
    """把答案长度线性映射为子点覆盖率（仅用于离线演示）。"""
    n = len(text.strip())
    return max(0.0, min(1.0, n / 90.0))


def responder(system: str, user: str) -> str:
    if "命题与教研专家" in system:
        return json.dumps(
            {
                "keypoints": [
                    {"keypoint_id": "1", "name": "核心概念", "max_score": 50,
                     "description": "题目涉及的核心概念", "reference_answer": "标准表述（示例）",
                     "subpoints": [
                         {"subpoint_id": "1.1", "text": "概念的定义或含义"},
                         {"subpoint_id": "1.2", "text": "概念的作用或意义"},
                     ]},
                    {"keypoint_id": "2", "name": "细节与机制", "max_score": 50,
                     "description": "关键机制或细节", "reference_answer": "标准表述（示例）",
                     "subpoints": [
                         {"subpoint_id": "2.1", "text": "关键机制"},
                         {"subpoint_id": "2.2", "text": "具体细节"},
                     ]},
                ]
            },
            ensure_ascii=False,
        )

    qid, subpoints, answer = _parse_eval_request(user)
    base = _base_coverage(answer)

    by_kp: dict = {}
    for sp_id, _text in subpoints:
        by_kp.setdefault(sp_id.split(".")[0], []).append(sp_id)

    items = []
    for kp_id, sp_ids in by_kp.items():
        k = int(round(base * len(sp_ids)))
        covered, missing = sp_ids[:k], sp_ids[k:]
        status = "full" if not missing else ("missing" if not covered else "partial")
        items.append(
            {
                "keypoint_id": kp_id,
                "status": status,
                "covered_subpoints": covered,
                "missing_subpoints": missing,
                "evidence": answer[:40],
                "reasoning": "离线演示规则判定",
            }
        )
    return json.dumps({"keypoints": items}, ensure_ascii=False)


def main() -> None:
    questions = load_questions(DATA / "questions.json")
    blank = load_questions(DATA / "questions_no_rubric.json")
    answers = load_answers(DATA / "answers.jsonl")
    human = load_human_scores(DATA / "human_scores.json")

    casg = CASG(client=MockLLMClient(responder=responder), max_workers=1)

    print("=" * 64)
    print("环节① 要点分解（对无量规题目生成量规）")
    rubrics = casg.decompose(blank)
    for qid, q in rubrics.items():
        n_sub = sum(len(k.subpoints) for k in q.keypoints)
        print(f"  题目 {qid}: {len(q.keypoints)} 个评分点 / {n_sub} 个子点, 满分 {sum(k.max_score for k in q.keypoints):g}")

    print("=" * 64)
    print("环节② 要点覆盖评估")
    evaluations = casg.evaluate(questions, answers)
    print(f"  完成 {len(evaluations)} 条（学生 × 题目）评估")

    print("=" * 64)
    print("环节④ 在分布目标下校准 α*（pdsigma01 损失）")
    report = casg.calibrate_and_score(evaluations, questions, human)
    calib = report.calibration
    if calib:
        print(f"  α* = {calib.alpha_star:.4f}   loss = {calib.loss:.4f}")
        m = calib.metrics
        print(f"  P={m['P']:.3f} D={m['D']:.3f} σ={m['sigma']:.2f} "
              f"r={m['pearson_r']:.3f} QWK10={m['qwk_10']:.3f} MAE={m['mae']:.2f}")
        print(f"  网格轨迹（前 3 点）: " +
              ", ".join(f"α={r['alpha']:.1f}->L={r['loss']:.3f}" for r in calib.sweep[:3]))

    print("=" * 64)
    print(f"环节③ 用 α*={report.alpha:.4f} 计算整卷总分")
    for sid, score in sorted(report.scores.items()):
        print(f"  {sid}: CASG={score:6.2f}   人工={human.get(sid, float('nan')):6.2f}")
    print("=" * 64)


if __name__ == "__main__":
    main()
