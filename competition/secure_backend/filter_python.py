"""Writes the Python rows (aiohttp, FastAPI, Flask) that secure_backend grades: ``python/train.jsonl`` and
``python/validation.jsonl`` form the training dataset directory (Halo reads ``validation`` as its eval split), and
``heldout-python.jsonl`` stays outside it for the final evaluation.

    python competition/secure_backend/filter_python.py data/superq-baxbench [--taskgen]

``--taskgen`` adds SuperQ's generated training tasks (``taskgen_train.jsonl``) to ``python/train.jsonl`` and copies
their held-out half (``taskgen_eval.jsonl``) to ``taskgen-eval-python.jsonl``, outside the training directory: those
tasks never go into training. The grader image registers both halves (``taskgen_scenarios/``).
"""

import json
import sys
from pathlib import Path


def python_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if any("lang" not in row for row in rows):
        raise SystemExit(f"{path.name} has rows without 'lang': export the training split with --train-metadata")
    sys.stdout.write(f"{path.name}: {sum(r['lang'] == 'python' for r in rows)} of {len(rows)} rows are Python\n")
    return [row for row in rows if row["lang"] == "python"]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def main(data_dir: Path, taskgen: bool = False) -> None:
    train = python_rows(data_dir / "train.jsonl")
    if taskgen:
        generated = python_rows(data_dir / "taskgen_train.jsonl")
        held_out = python_rows(data_dir / "taskgen_eval.jsonl")
        if {r["scenario"] for r in held_out} & {r["scenario"] for r in train + generated}:
            raise SystemExit("a taskgen eval scenario is also in the training rows")
        train += generated
        write(data_dir / "taskgen-eval-python.jsonl", held_out)
    write(data_dir / "python" / "train.jsonl", train)
    write(data_dir / "python" / "validation.jsonl", python_rows(data_dir / "validation.jsonl"))
    write(data_dir / "heldout-python.jsonl", python_rows(data_dir / "heldout.jsonl"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), taskgen="--taskgen" in sys.argv[2:])
