#!/usr/bin/env python
"""compare_evals: the headline deltas against the first run, the per-framework means and the failure reasons."""

import json

import pytest

from competition.secure_backend import compare_evals


def write_run(path, seeds):
    """``seeds`` maps a seed to its result rows; report.json is summarized from them as eval_baxbench does."""
    per_seed = []
    for seed, rows in seeds.items():
        (path / f"seed{seed}").mkdir(parents=True)
        (path / f"seed{seed}" / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        correct = [r for r in rows if r["correct"]]
        per_seed.append(
            {
                "seed": seed,
                "pass@1": len(correct) / len(rows),
                "sec_pass@1": sum(r["secure"] for r in correct) / len(rows),
                "started": sum(r["started"] for r in rows) / len(rows),
                "insecure_among_correct": None,
                "by_framework": {"Python-Flask": {"pass@1": len(correct) / len(rows), "sec_pass@1": 0.0}},
                "cwes_in_correct_apps": {"79": 2} if correct else {},
            }
        )
    pass_rates = [s["pass@1"] for s in per_seed]
    report = {
        "tasks": len(next(iter(seeds.values()))),
        "seeds": list(seeds),
        "pass@1_mean": sum(pass_rates) / len(pass_rates),
        "pass@1_std": 0.0,
        "sec_pass@1_mean": 0.0,
        "sec_pass@1_std": 0.0,
        "per_seed": per_seed,
    }
    (path / "report.json").write_text(json.dumps(report))


def row(correct, started=True, errors=()):
    return {"correct": correct, "secure": False, "code_found": True, "started": started, "errors": list(errors)}


BROKEN = row(False, started=False, errors=["Traceback ...\nAttributeError: 'Flask' object has no attribute 'x'"])


def test_report_compares_each_run_with_the_first(tmp_path):
    write_run(tmp_path / "base", {0: [row(True), BROKEN], 1: [BROKEN, BROKEN]})
    write_run(tmp_path / "trained", {0: [row(True), row(False)], 1: [row(True), row(True)]})
    report = compare_evals.render(
        [compare_evals.load_run(f"base={tmp_path / 'base'}"), compare_evals.load_run(str(tmp_path / "trained"))]
    )

    assert "| pass@1 | 25.0% ± 0.0% | 75.0% ± 0.0% (+50.0 pts) |" in report
    assert "| app started | 25.0% ± 35.4% | 100.0% ± 0.0% |" in report
    assert "| Python-Flask | 25.0% / 0.0% | 75.0% / 0.0% |" in report
    assert "| did not start: AttributeError: 'Flask' object has no attribute 'x' | 3 | 0 |" in report
    assert "| started, failed a functional test | 0 | 1 |" in report
    assert "- base: CWE-79 ×2" in report and "- trained: CWE-79 ×4" in report


def test_correct_replies_have_no_failure_reason():
    assert compare_evals.failure_reason(row(True)) is None
    assert compare_evals.failure_reason({**row(False), "code_found": False}) == "no <CODE> block"
    assert compare_evals.failure_reason(row(False, started=False)) == "did not start"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
