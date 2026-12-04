"""CASG 命令行入口。

示例::

    casg decompose --questions questions.json --out rubrics.json
    casg evaluate  --questions rubrics.json --answers answers.jsonl --out evaluations.json
    casg calibrate --questions rubrics.json --evaluations evaluations.json \\
                   --human human_scores.json --loss pdsigma01
    casg run       --questions questions.json --answers answers.jsonl \\
                   --human human_scores.json --outdir out/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

from .decompose import decompose_questions
from .evaluate import evaluate_all
from .io import (
    load_answers,
    load_evaluations,
    load_human_scores,
    load_questions,
    load_weights,
    save_evaluations,
    save_report,
)
from .llm import MockLLMClient, OpenAIChatClient
from .losses import LossLike
from .metrics import compute_metrics
from .optimize import calibrate_alpha
from .pipeline import CASG, _normalize_weights
from .schema import DistributionTargets, Question, ScoringReport
from .scoring import ScoringParams, compute_scores, keypoint_scores_from_questions


def _add_llm_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default="deepseek-v4-flash", help="模型名")
    p.add_argument("--base-url", default="https://api.deepseek.com/v1", help="OpenAI 兼容端点")
    p.add_argument("--api-key", default=None, help="API key（默认读 CASG_API_KEY）")
    p.add_argument("--temperature", type=float, default=0.15)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--workers", type=int, default=4, help="并发度")
    p.add_argument("--offline", action="store_true", help="离线模式：使用 --mock 响应，不发网络请求")
    p.add_argument("--mock", default=None, help="离线模式下重复使用的响应文本文件")


def _build_client(args) -> object:
    if args.offline:
        text = ""
        if args.mock:
            text = Path(args.mock).read_text(encoding="utf-8")
        return MockLLMClient(response=text)
    return OpenAIChatClient(
        model=args.model, api_key=args.api_key, base_url=args.base_url,
        temperature=args.temperature, max_tokens=args.max_tokens,
    )


def _add_scoring_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--weights", default=None, help="题目权重 JSON；缺省等权")
    p.add_argument("--loss", default="pdsigma01", help="损失名（equal/pdsigma01/prio_P/...）")
    p.add_argument("--alpha-bounds", type=float, nargs=2, default=(0.0, 2.0))
    p.add_argument("--target-P", type=float, default=0.20)
    p.add_argument("--target-D", type=float, default=0.30)
    p.add_argument("--target-sigma", type=float, default=10.0)
    p.add_argument("--theta", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    p.add_argument("--missing-factor", type=float, default=0.05)


def _load_weights_or_none(path: Optional[str]) -> Optional[Dict[str, float]]:
    return load_weights(path) if path else None


def cmd_decompose(args) -> int:
    questions = load_questions(args.questions)
    refs = json.loads(Path(args.reference).read_text(encoding="utf-8")) if args.reference else None
    client = _build_client(args)
    result = decompose_questions(questions, client, refs, max_workers=args.workers)
    out = [q.to_dict() for q in result.values()]
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"要点分解完成，{len(out)} 题 -> {args.out}")
    return 0


def cmd_evaluate(args) -> int:
    questions = load_questions(args.questions)
    answers = load_answers(args.answers)
    client = _build_client(args)
    evals = evaluate_all(questions, answers, client, max_workers=args.workers)
    save_evaluations(evals, args.out)
    print(f"覆盖评估完成，{len(evals)} 条 -> {args.out}")
    return 0


def cmd_score(args) -> int:
    questions = load_questions(args.questions)
    evals = load_evaluations(args.evaluations)
    weights = _normalize_weights(questions, _load_weights_or_none(args.weights))
    params = ScoringParams(theta=tuple(args.theta), missing_factor=args.missing_factor, alpha=args.alpha)
    scores, _ = compute_scores(evals, keypoint_scores_from_questions(questions), weights, params)
    Path(args.out).write_text(
        json.dumps({k: round(v, 4) for k, v in scores.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"计分完成（alpha={args.alpha}），{len(scores)} 人 -> {args.out}")
    return 0


def cmd_calibrate(args) -> int:
    questions = load_questions(args.questions)
    evals = load_evaluations(args.evaluations)
    human = load_human_scores(args.human)
    targets = DistributionTargets(P=args.target_P, D=args.target_D, sigma=args.target_sigma)
    weights = _normalize_weights(questions, _load_weights_or_none(args.weights))
    params = ScoringParams(theta=tuple(args.theta), missing_factor=args.missing_factor)
    result = calibrate_alpha(
        evals, keypoint_scores_from_questions(questions), weights, human,
        loss=args.loss, targets=targets, alpha_bounds=tuple(args.alpha_bounds), params=params,
    )
    Path(args.out).write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(f"校准完成 α*={result.alpha_star:.4f} loss={result.loss:.4f} -> {args.out}")
    return 0


def cmd_run(args) -> int:
    questions = load_questions(args.questions)
    answers = load_answers(args.answers)
    human = load_human_scores(args.human) if args.human else None
    weights = _load_weights_or_none(args.weights)
    client = _build_client(args)
    casg = CASG(
        client=client,
        targets=DistributionTargets(P=args.target_P, D=args.target_D, sigma=args.target_sigma),
        params=ScoringParams(theta=tuple(args.theta), missing_factor=args.missing_factor),
        max_workers=args.workers,
    )
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    qs, evals, report = casg.run(questions, answers, human, weights=weights, loss=args.loss)
    save_evaluations(evals, outdir / "evaluations.json")
    save_report(report, outdir / "report.json")
    with (outdir / "rubrics.json").open("w", encoding="utf-8") as f:
        json.dump([q.to_dict() for q in qs.values()], f, ensure_ascii=False, indent=2)
    print(f"全流程完成：α={report.alpha:.4f}，{len(report.scores)} 人 -> {outdir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="casg", description="Coverage-Aware Structured Grading")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("decompose", help="环节①：要点分解")
    p.add_argument("--questions", required=True)
    p.add_argument("--reference", default=None, help="参考作答 JSON：{qid: [文本, ...]}")
    p.add_argument("--out", required=True)
    _add_llm_args(p)
    p.set_defaults(func=cmd_decompose)

    p = sub.add_parser("evaluate", help="环节②：要点覆盖评估")
    p.add_argument("--questions", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--out", required=True)
    _add_llm_args(p)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("score", help="环节③：加权计分")
    p.add_argument("--questions", required=True)
    p.add_argument("--evaluations", required=True)
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--out", required=True)
    _add_scoring_args(p)
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("calibrate", help="环节④：α* 校准")
    p.add_argument("--questions", required=True)
    p.add_argument("--evaluations", required=True)
    p.add_argument("--human", required=True)
    p.add_argument("--out", required=True)
    _add_scoring_args(p)
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("run", help="端到端全流程")
    p.add_argument("--questions", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--human", default=None)
    p.add_argument("--outdir", required=True)
    _add_llm_args(p)
    _add_scoring_args(p)
    p.set_defaults(func=cmd_run)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
