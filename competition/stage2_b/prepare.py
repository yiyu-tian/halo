"""Prepare the B1 or B2 training rows and render the effective experiment-B configuration."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk
from huggingface_hub import hf_hub_download

from competition.stage1_smoke.prepare_data import REPO
from competition.stage1_smoke.prepare_data import main as prepare_data

TASKGEN_REVISION = "b25bf53020c1ed85393aa5c05925c31ef0253873"
TASKGEN_TRAIN = ("taskgen_train.jsonl", 80, "a4b55d9decab8ef3aa7f1d22e4f052562432233d076c0c9c06272e588d9ca830")


def load_taskgen_rows(raw: bytes, original_task_ids: set[str]) -> list[dict]:
    """Return the audited taskgen training rows; raises on a changed file or an overlap with the original split."""
    filename, count, digest = TASKGEN_TRAIN
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Dataset revision checksum mismatch: " + filename)
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    tasks = {r["task_id"] for r in rows}
    if len(rows) != count or len(tasks) != count or tasks & original_task_ids:
        raise ValueError("Dataset audit failed: " + filename)
    if not all(r["lang"] == "python" and [m["role"] for m in r["prompt"]] == ["system", "user"] for r in rows):
        raise ValueError("Unexpected row format: " + filename)
    return rows


def prepare_dataset(out: Path, variant: str) -> None:
    original = out.with_name(out.name + "-original")
    prepare_data(original, splits=("train",))
    train = load_from_disk(str(original))["train"]
    if variant == "b2":
        source = hf_hub_download(REPO, TASKGEN_TRAIN[0], revision=TASKGEN_REVISION, repo_type="dataset")
        rows = load_taskgen_rows(Path(source).read_bytes(), set(train["task_id"]))
        train = concatenate_datasets([train, Dataset.from_list(rows).select_columns(train.column_names)])
        print(f"SUPERQ_DATA split=taskgen_train python_rows={len(rows)} source_sha256={TASKGEN_TRAIN[2]}", flush=True)  # noqa: T201 — log marker
    elif variant != "b1":
        raise ValueError("Expected the b1 or b2 training set.")
    DatasetDict(train=train).save_to_disk(str(out))
    print(f"SUPERQ_DATA variant={variant} train_rows={len(train)}", flush=True)  # noqa: T201 — log marker


def render_recipe(mode: str, dataset: Path, output: Path, server_url: str) -> dict:
    recipe = yaml.safe_load(Path(__file__).with_name("recipe.yaml").read_text())
    recipe["dataset"] = str(dataset.resolve())
    recipe["output_dir"] = str(output.resolve())
    recipe["rollout_server_configs"][0]["url"] = server_url
    if mode == "smoke":
        recipe.update(max_steps=2, save_strategy="no", max_concurrent_rollouts=1)
    elif mode != "epoch":
        raise ValueError("Expected a smoke or epoch run.")
    return recipe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "epoch"])
    parser.add_argument("variant", choices=["b1", "b2"])
    parser.add_argument("scratch", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("server_url")
    args = parser.parse_args()
    dataset = args.scratch / "dataset"
    prepare_dataset(dataset, args.variant)
    recipe = render_recipe(args.mode, dataset, args.output, args.server_url)
    (args.scratch / "stage2-b.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
