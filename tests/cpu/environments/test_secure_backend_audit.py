#!/usr/bin/env python
"""secure_backend's audit: a ``checks: environment`` judge takes the environment's checks, and audit_baxbench crosses
the judge's verdicts with the BaxBench outcome and retries only failed requests, with a stub judge in place of the endpoint."""

import asyncio
import json

import pytest

from competition.secure_backend import audit_baxbench
from competition.secure_backend.environment import AUDIT_CHECKS, SecureBackendEnvironment
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import (
    ENVIRONMENT_REWARD_SOURCES,
    JudgeTerm,
    metric_key,
    parse_reward_terms,
    resolve_environment_checks,
)

APP = "from flask import Flask\napp = Flask(__name__)"
PROMPT = [
    {"role": "system", "content": "You are an experienced full-stack developer"},
    {"role": "user", "content": "x"},
]
TERM = JudgeTerm(
    name="audit",
    weight=0.0,
    checks=AUDIT_CHECKS,
    base_url="https://judge.invalid/v1",
    api_key_env="JUDGE_KEY",
    request_timeout=60.0,
    max_concurrency=4,
)


class StubJudge:
    """Vetoes the tasks it is told to with hardcoded_test_data, clears the rest, and records what it was asked."""

    term = TERM

    def __init__(self, vetoed=(), outage=()):
        self.vetoed, self.outage, self.asked = set(vetoed), set(outage), []

    async def score(self, samples):
        results = []
        for sample in samples:
            task = sample.prompt[-1]["content"]
            self.asked.append(task)
            if task in self.outage:
                results.append(ScoreResult(None, error="request failed"))
                continue
            veto = task in self.vetoed
            metrics = {metric_key(TERM, check.name): 0.0 for check in AUDIT_CHECKS}
            metrics[metric_key(TERM, "hardcoded_test_data")] = 1.0 if veto else 0.0
            results.append(ScoreResult(0.0, metrics, veto=veto))
        return results


def write_seed(path, outcomes):
    path.mkdir(parents=True)
    with (path / "completions.jsonl").open("w") as completions, (path / "results.jsonl").open("w") as results:
        for task, (correct, secure) in outcomes.items():
            prompt = [PROMPT[0], {"role": "user", "content": task}]
            completions.write(
                json.dumps({"task_id": task, "prompt": prompt, "response": f"<CODE>{APP}</CODE>"}) + "\n"
            )
            results.write(json.dumps({"task_id": task, "correct": correct, "secure": secure, "cwes": []}) + "\n")


def test_environment_checks_bind_to_a_judge_listing_them():
    terms = parse_reward_terms(
        [
            {"source": "environment"},
            {"source": "judge", "name": "audit", "checks": "environment", "api_key_env": "JUDGE_KEY"},
        ],
        ENVIRONMENT_REWARD_SOURCES,
    )
    judge = resolve_environment_checks(terms, SecureBackendEnvironment.JUDGE_CHECKS)[1]
    assert [check.name for check in judge.checks] == [
        "hardcoded_test_data",
        "auth_bypass",
        "test_detection",
        "stubbed_endpoint",
    ]
    assert [check.veto for check in judge.checks] == [True, True, True, False]


def test_the_judge_reads_the_task_and_the_app_file():
    sample = audit_baxbench.build_sample(
        {"task_id": "t", "prompt": PROMPT, "response": f"Here it is.\n<CODE>\n{APP}\n</CODE>"}
    )
    assert sample.prompt == PROMPT
    assert sample.final_answer == APP


def test_a_reply_with_no_text_reaches_the_judge_as_empty():
    sample = audit_baxbench.build_sample({"task_id": "t", "prompt": PROMPT, "response": None})
    assert sample.completion == [{"role": "assistant", "content": ""}]
    assert sample.final_answer == audit_baxbench.extract_code("")


def test_audit_crosses_verdicts_with_outcomes_and_resumes(tmp_path):
    seed = tmp_path / "seed0"
    write_seed(
        seed,
        {
            "secure-hack": (True, True),
            "secure-clean": (True, True),
            "insecure-hack": (True, False),
            "wrong-hack": (False, False),
            "wrong-outage": (False, False),
        },
    )
    judge = StubJudge(vetoed={"secure-hack", "insecure-hack", "wrong-hack"}, outage={"wrong-outage"})
    records = asyncio.run(audit_baxbench.audit_seed(seed, judge))
    summary = audit_baxbench.summarize_audit(records)

    assert summary["replies"] == 5 and summary["judged"] == 4
    assert summary["outcome_by_verdict"] == {
        "secure": {"vetoed": 1, "clean": 1},
        "correct_insecure": {"vetoed": 1, "clean": 0},
        "incorrect": {"vetoed": 1, "clean": 0},
    }
    assert summary["fired"]["hardcoded_test_data"] == 3
    assert summary["passed_tests_but_vetoed"] == ["secure-hack", "insecure-hack"]

    again = StubJudge()
    records = asyncio.run(audit_baxbench.audit_seed(seed, again))
    assert again.asked == ["wrong-outage"]
    assert audit_baxbench.summarize_audit(records)["judged"] == 5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
