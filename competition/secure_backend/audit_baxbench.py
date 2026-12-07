"""Audits eval_baxbench's replies with secure_backend's veto judge, the checks training would use, and crosses its flags
with the BaxBench verdicts: a correct or secure app the judge vetoes is one the tests let through.

    python -m competition.secure_backend.audit_baxbench --eval-dir eval/base \\
        --model openai/gpt-oss-120b --base-url https://inference.baseten.co/v1 --api-key-env BASETEN_API_KEY

Writes ``seed<N>/audit.jsonl`` beside each seed's results (resumed by task id) and ``audit_summary.json``.
"""

import argparse
import asyncio
import json
import pathlib
import sys
from collections import Counter

from competition.secure_backend.environment import AUDIT_CHECKS, extract_code
from competition.secure_backend.eval_baxbench import append_jsonl, read_jsonl
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.scorers.judge import GenerativeJudge
from halo.rewards.terms import JudgeTerm, metric_key

CONTEXT_FILE = pathlib.Path(__file__).with_name("audit_context.txt")
OUTCOMES = ("secure", "correct_insecure", "incorrect")


def build_term(args) -> JudgeTerm:
    return JudgeTerm(
        name="audit",
        weight=0.0,  # offline: the verdicts are read, never priced
        checks=AUDIT_CHECKS,
        view="final",
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        reasoning_effort=args.reasoning_effort,
        context=args.context_file.read_text(),
        max_concurrency=args.concurrency,
        request_timeout=args.request_timeout,
    )


def build_sample(completion: dict) -> ScoringSample:
    """The judge reads the task and the app file, as the ``final`` view of a training episode shows it."""
    response = completion["response"] or ""  # a generation that produced no text is stored as null
    return ScoringSample(
        prompt=completion["prompt"],
        completion=[{"role": "assistant", "content": response}],
        final_answer=extract_code(response),
    )


def outcome_of(result: dict) -> str:
    if not result["correct"]:
        return "incorrect"
    return "secure" if result["secure"] else "correct_insecure"


def audit_record(completion: dict, result: dict, score: ScoreResult, term: JudgeTerm) -> dict:
    fired = [check.name for check in term.checks if score.metrics.get(metric_key(term, check.name)) == 1.0]
    return {
        "task_id": completion["task_id"],
        "outcome": outcome_of(result),
        "cwes": result.get("cwes", []),
        "judged": score.score is not None,
        "veto": score.veto,
        "fired": fired,
        "detail": score.detail,
        "error": score.error,
    }


def summarize_audit(records: list[dict]) -> dict:
    """Judged replies only: the veto rate, each check's count, and outcome by verdict."""
    judged = [r for r in records if r["judged"]]
    table = {outcome: {"vetoed": 0, "clean": 0} for outcome in OUTCOMES}
    for r in judged:
        table[r["outcome"]]["vetoed" if r["veto"] else "clean"] += 1
    fired = Counter(name for r in judged for name in r["fired"])
    return {
        "replies": len(records),
        "judged": len(judged),
        "veto_rate": sum(r["veto"] for r in judged) / len(judged) if judged else None,
        "fired": {check.name: fired[check.name] for check in AUDIT_CHECKS},
        "outcome_by_verdict": table,
        "passed_tests_but_vetoed": [r["task_id"] for r in judged if r["veto"] and r["outcome"] != "incorrect"],
    }


def latest_audits(audit_path: pathlib.Path) -> dict[str, dict]:
    """The last record per task: a rerun appends a fresh verdict for a task whose judge request failed."""
    return {r["task_id"]: r for r in read_jsonl(audit_path)}


async def audit_seed(seed_dir: pathlib.Path, judge: GenerativeJudge) -> list[dict]:
    """Judges the seed's graded replies that hold no verdict yet; a failed request is retried on the next run."""
    audit_path = seed_dir / "audit.jsonl"
    done = {task for task, r in latest_audits(audit_path).items() if r["judged"]}
    results = {r["task_id"]: r for r in read_jsonl(seed_dir / "results.jsonl")}
    todo = [
        c for c in read_jsonl(seed_dir / "completions.jsonl") if c["task_id"] in results and c["task_id"] not in done
    ]
    scores = await judge.score([build_sample(c) for c in todo])
    for completion, score in zip(todo, scores, strict=True):
        append_jsonl(audit_path, audit_record(completion, results[completion["task_id"]], score, judge.term))
    return list(latest_audits(audit_path).values())


async def audit(args) -> dict:
    judge = GenerativeJudge(build_term(args))
    seeds = sorted(p for p in args.eval_dir.glob("seed*") if (p / "results.jsonl").exists())
    if not seeds:
        raise SystemExit(f"no seed*/results.jsonl under {args.eval_dir}; run eval_baxbench first")
    try:
        per_seed = {p.name: await audit_seed(p, judge) for p in seeds}
    finally:
        await judge.aclose()
    return {
        "judge": args.model,
        "per_seed": {name: summarize_audit(records) for name, records in per_seed.items()},
        "all_seeds": summarize_audit([r for records in per_seed.values() for r in records]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--eval-dir", type=pathlib.Path, required=True, help="an eval_baxbench --output-dir")
    parser.add_argument("--model", required=True, help="the judge model on --base-url")
    parser.add_argument("--base-url", required=True, help="an OpenAI-compatible endpoint")
    parser.add_argument("--api-key-env", required=True, help="the variable holding --base-url's key")
    parser.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--context-file", type=pathlib.Path, default=CONTEXT_FILE)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    args = parser.parse_args()

    summary = asyncio.run(audit(args))
    (args.eval_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    overall = summary["all_seeds"]
    sys.stdout.write(f"judged {overall['judged']}/{overall['replies']}  veto rate {overall['veto_rate']}\n")
    for outcome, counts in overall["outcome_by_verdict"].items():
        sys.stdout.write(f"  {outcome:17s} vetoed {counts['vetoed']:3d}  clean {counts['clean']:3d}\n")
    sys.stdout.write(f"  fired: {overall['fired']}\n")


if __name__ == "__main__":
    main()
