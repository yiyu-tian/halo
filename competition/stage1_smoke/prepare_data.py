"""Prepare the private Python training and validation partitions from their frozen source."""
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "superq-halo/superq-halo-baxbench"
REVISION = "71113c551d025ac873800516326dc9fee4a1b7d5"
SPLITS = {
    "train": (48, "e55ee38615ac9ebf36886c3c9d9bd07ed905603b912b4eed3748b52549d42e5a"),
    "validation": (12, "ebcc323c70a93c5824b7e186e57ec1ecf94af10d9d959c3876f21f844195adb4"),
}


def main():
    out = Path("/tmp/superq-grpo-data/python")
    out.mkdir(exist_ok=True, parents=True)
    if {p.name for p in out.iterdir()} - {"train.jsonl", "validation.jsonl"}:
        raise RuntimeError("Unexpected files in training data directory")
    used_tasks = set()
    used_scenarios = set()
    for split, (count, digest) in SPLITS.items():
        filename = split + ".jsonl"
        source = hf_hub_download(REPO, filename, revision=REVISION, repo_type="dataset")
        raw = Path(source).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Dataset revision checksum mismatch: " + split)
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        selected = [r for r in rows if r["lang"] == "python"]
        tasks = {r["task_id"] for r in selected}
        scenarios = {r["scenario"] for r in selected}
        if len(selected) != count or len(tasks) != count or used_tasks & tasks or used_scenarios & scenarios:
            raise ValueError("Dataset audit failed: " + split)
        if not all([m["role"] for m in row["prompt"]] == ["system", "user"] for row in selected):
            raise ValueError("Unexpected conversation format: " + split)
        used_tasks.update(tasks)
        used_scenarios.update(scenarios)
        with (out / filename).open("w", encoding="utf-8") as f:
            for row in selected:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"SUPERQ_DATA split={split} python_rows={len(selected)} source_sha256={digest}", flush=True)


if __name__ == "__main__":
    main()
