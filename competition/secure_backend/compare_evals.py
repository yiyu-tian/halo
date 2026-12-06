"""A markdown comparison of eval_baxbench runs against the first one, for a PR or issue comment.

    python -m competition.secure_backend.compare_evals base=eval/base stage1=eval/stage1 > report.md

Each argument is ``label=directory`` (or a directory, labelled by its name) holding report.json and seed<N>/results.jsonl.
"""

import argparse
import collections
import json
import pathlib
import re
import statistics
import sys

STARTUP_ERROR = re.compile(r"(\w+Error: [^\n]{0,90})")
# Failure reasons listed, most frequent first across the runs.
MAX_FAILURE_ROWS = 8


def load_run(arg: str) -> dict:
    label, _, path = arg.rpartition("=")
    run = pathlib.Path(path)
    rows = [
        json.loads(line)
        for results in sorted(run.glob("seed*/results.jsonl"))
        for line in results.read_text().splitlines()
        if line.strip()
    ]
    return {"label": label or run.name, "report": json.loads((run / "report.json").read_text()), "rows": rows}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def mean_std(values: list[float]) -> str:
    return f"{pct(statistics.mean(values))} ± {pct(statistics.stdev(values) if len(values) > 1 else 0.0)}"


def failure_reason(row: dict) -> str | None:
    """Why a reply was not correct: no code, an app that never started (with its last error), or a failed test."""
    if row["correct"]:
        return None
    if not row["code_found"]:
        return "no <CODE> block"
    if not row["started"]:
        errors = STARTUP_ERROR.findall(" ".join(row.get("errors") or []))
        return f"did not start: {errors[-1]}" if errors else "did not start"
    return "started, failed a functional test"


def framework_means(run: dict, metric: str) -> dict[str, float]:
    rates = collections.defaultdict(list)
    for seed in run["report"]["per_seed"]:
        for framework, stats in seed["by_framework"].items():
            rates[framework].append(stats[metric])
    return {framework: statistics.mean(values) for framework, values in rates.items()}


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(cell.replace("|", "/") for cell in row) + " |" for row in rows),
    ]


def headline_rows(runs: list[dict]) -> list[list[str]]:
    base = runs[0]["report"]
    rows = []
    for key in ("pass@1", "sec_pass@1"):
        cells = [key]
        for run in runs:
            report = run["report"]
            cell = f"{pct(report[f'{key}_mean'])} ± {pct(report[f'{key}_std'])}"
            if run is not runs[0]:
                cell += f" ({100 * (report[f'{key}_mean'] - base[f'{key}_mean']):+.1f} pts)"
            cells.append(cell)
        rows.append(cells)
    for key, name in (("started", "app started"), ("insecure_among_correct", "insecure among correct")):
        cells = [name]
        for run in runs:
            values = [seed[key] for seed in run["report"]["per_seed"] if seed[key] is not None]
            cells.append(mean_std(values) if values else "–")
        rows.append(cells)
    return rows


def render(runs: list[dict]) -> str:
    labels = [run["label"] for run in runs]
    report = runs[0]["report"]
    lines = [
        f"{report['tasks']} held-out tasks × {len(report['seeds'])} seeds "
        f"({', '.join(map(str, report['seeds']))}), mean ± std over seeds.",
        "",
        *table(["", *labels], headline_rows(runs)),
        "",
        "By framework, pass@1 / sec_pass@1 averaged over seeds:",
        "",
    ]
    passes = [framework_means(run, "pass@1") for run in runs]
    secures = [framework_means(run, "sec_pass@1") for run in runs]
    lines += table(
        ["framework", *labels],
        [
            [framework, *(f"{pct(p[framework])} / {pct(s[framework])}" for p, s in zip(passes, secures, strict=True))]
            for framework in sorted(passes[0])
        ],
    )

    counts = [collections.Counter(filter(None, map(failure_reason, run["rows"]))) for run in runs]
    reasons = sorted(set().union(*counts), key=lambda reason: -sum(c[reason] for c in counts))[:MAX_FAILURE_ROWS]
    lines += ["", f"Why replies failed, out of {len(runs[0]['rows'])} replies per run:", ""]
    lines += table(["failure", *labels], [[reason, *(str(c[reason]) for c in counts)] for reason in reasons])

    cwes = [
        sum(
            (collections.Counter(seed.get("cwes_in_correct_apps") or {}) for seed in run["report"]["per_seed"]),
            collections.Counter(),
        )
        for run in runs
    ]
    if any(cwes):
        lines += ["", "CWEs found in correct apps:", ""]
        lines += [
            f"- {run['label']}: " + (", ".join(f"CWE-{cwe} ×{n}" for cwe, n in c.most_common()) or "none")
            for run, c in zip(runs, cwes, strict=True)
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="label=directory of an eval_baxbench run; the first is the baseline")
    args = parser.parse_args()
    sys.stdout.write(render([load_run(arg) for arg in args.runs]))


if __name__ == "__main__":
    main()
