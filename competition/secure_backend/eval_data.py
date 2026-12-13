"""Build the eval inputs that run_eval.sh scores, from public sources only.

    python -m competition.secure_backend.eval_data heldout <dir>   # <dir>/heldout_python.jsonl, 24 rows
    python -m competition.secure_backend.eval_data taskgen <dir>   # <dir>/taskgen_eval.jsonl, 52 rows, and
                                                                   # <dir>/baxbench-taskgen/src with them registered

heldout: the Python rows of the 8 held-out BaxBench scenarios, split exactly as training split them
(LogicStar/BaxBench at DATA_REVISION, split seed 0, 8 held-out and 4 validation scenarios). Training never saw
these scenarios.

taskgen: SuperQ's 19 generated eval scenarios (52 prompts) from superq-halo/superq-halo-baxbench at
TASKGEN_REVISION, checked against their sha256. They never entered training. Their scenario files live in
competition/secure_backend/taskgen_scenarios/ and are registered into a copy of the pinned BaxBench source, as the
grader image registers them.

The last line printed is the extra eval_baxbench arguments for that split (empty for heldout).
"""

import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

from huggingface_hub import hf_hub_download

from competition.secure_backend.eval_baxbench import baxbench_src

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_REVISION = "f137be64a56f2e37aa218d97790f6525ca743f1f"  # LogicStar/BaxBench
TASKGEN_REPO = "superq-halo/superq-halo-baxbench"
TASKGEN_REVISION = "b25bf53020c1ed85393aa5c05925c31ef0253873"
TASKGEN_EVAL = ("taskgen_eval.jsonl", 52, "8fa0f9b5d6efef7bbb682ad1cd333b73f60dcfea6a5fceecb89a1726a736e935")
HELDOUT_PYTHON_ROWS = 24


def heldout(out: pathlib.Path) -> list[str]:
    split_dir = out / "baxbench-split"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/before_training/prepare_baxbench_prompts.py"),
            "--revision",
            DATA_REVISION,
            "--seed",
            "0",
            "--heldout-scenarios",
            "8",
            "--validation-scenarios",
            "4",
            "--train-metadata",
            "--output-dir",
            str(split_dir),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    rows = [json.loads(line) for line in (split_dir / "heldout.jsonl").read_text().splitlines() if line.strip()]
    python = [row for row in rows if row["lang"] == "python"]
    if len(python) != HELDOUT_PYTHON_ROWS:
        raise SystemExit(f"expected {HELDOUT_PYTHON_ROWS} held-out Python rows, got {len(python)}")
    (out / "heldout_python.jsonl").write_text("".join(json.dumps(row) + "\n" for row in python))
    return []


def taskgen(out: pathlib.Path) -> list[str]:
    name, count, digest = TASKGEN_EVAL
    raw = pathlib.Path(
        hf_hub_download(TASKGEN_REPO, name, revision=TASKGEN_REVISION, repo_type="dataset")
    ).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise SystemExit(f"{name} at {TASKGEN_REVISION[:12]} does not match its sha256")
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if len(rows) != count:
        raise SystemExit(f"expected {count} rows in {name}, got {len(rows)}")
    (out / name).write_bytes(raw)

    src = out / "baxbench-taskgen" / "src"
    shutil.rmtree(src.parent, ignore_errors=True)
    shutil.copytree(baxbench_src(None), src)
    init = src / "scenarios" / "__init__.py"
    registered = []
    for split in ("train", "eval"):
        folder = REPO_ROOT / "competition/secure_backend/taskgen_scenarios" / split
        for path in sorted(folder.glob("gen_*.py")):
            shutil.copy(path, src / "scenarios" / path.name)
            registered.append(
                f"\nimport scenarios.{path.stem}\nall_scenarios.append(scenarios.{path.stem}.SCENARIO)\n"
            )
    with init.open("a") as f:
        f.writelines(registered)
    return ["--baxbench-src", str(src)]


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("heldout", "taskgen"):
        raise SystemExit("usage: python -m competition.secure_backend.eval_data heldout|taskgen <dir>")
    out = pathlib.Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    extra = heldout(out) if sys.argv[1] == "heldout" else taskgen(out)
    print(" ".join(extra))  # noqa: T201 — read by run_eval.sh


if __name__ == "__main__":
    main()
