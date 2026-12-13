"""Prepare the B1-B4 training rows and render the effective experiment-B configuration.

B3 and B4 train on B2's 128 prompts for one full epoch (64 steps of two prompts) with a 12,288-token rollout
limit. B4 adds the length penalty: the last 2,048 tokens before that limit cost up to 0.5, linearly.
"""

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk
from huggingface_hub import hf_hub_download

from competition.stage1_smoke.prepare_data import REPO
from competition.stage1_smoke.prepare_data import main as prepare_data

VARIANTS = ("b1", "b2", "b3", "b4")
LONG_VARIANTS = ("b3", "b4")
LONG_COMPLETION = 12288
TRAIN_ROWS = 128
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
    if variant in LONG_VARIANTS or variant == "b2":
        source = hf_hub_download(REPO, TASKGEN_TRAIN[0], revision=TASKGEN_REVISION, repo_type="dataset")
        rows = load_taskgen_rows(Path(source).read_bytes(), set(train["task_id"]))
        train = concatenate_datasets([train, Dataset.from_list(rows).select_columns(train.column_names)])
        print(f"SUPERQ_DATA split=taskgen_train python_rows={len(rows)} source_sha256={TASKGEN_TRAIN[2]}", flush=True)  # noqa: T201 — log marker
    elif variant != "b1":
        raise ValueError("Expected a b1-b4 training set.")
    DatasetDict(train=train).save_to_disk(str(out))
    print(f"SUPERQ_DATA variant={variant} train_rows={len(train)}", flush=True)  # noqa: T201 — log marker


def render_recipe(mode: str, dataset: Path, output: Path, server_url: str, variant: str = "b2") -> dict:
    recipe = yaml.safe_load(Path(__file__).with_name("recipe.yaml").read_text())
    recipe["dataset"] = str(dataset.resolve())
    recipe["output_dir"] = str(output.resolve())
    recipe["rollout_server_configs"][0]["url"] = server_url
    if variant in LONG_VARIANTS:
        # One epoch of two prompts per step; the smaller microbatch and the chunked head bound training memory,
        # as in the 16,384-token stage-two A control.
        recipe.update(
            max_completion_length=LONG_COMPLETION,
            rollout_max_tokens=LONG_COMPLETION,
            rollout_max_episode_tokens=LONG_COMPLETION,
            max_train_row_tokens=recipe["max_prompt_length"] + LONG_COMPLETION,
            use_chunked_grpo_logprobs=True,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            steps_per_generation=4,
            request_timeout=600,
            episode_timeout=1200,
            max_steps=TRAIN_ROWS // 2,
            save_steps=16,
        )
        if variant == "b4":
            recipe["environment_kwargs"].update(
                length_penalty_limit=LONG_COMPLETION, length_penalty_window=2048, length_penalty_max=0.5
            )
    elif variant not in VARIANTS:
        raise ValueError(f"Unknown experiment-B variant: {variant!r}")
    if mode == "smoke":
        recipe.update(max_steps=2, save_strategy="no", max_concurrent_rollouts=1)
    elif mode == "trial":
        # The full configuration for two steps, to measure the step time and cost before an epoch.
        recipe.update(max_steps=2, save_strategy="no")
    elif mode != "epoch":
        raise ValueError("Expected a smoke, trial or epoch run.")
    return recipe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "trial", "epoch"])
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("server_url")
    args = parser.parse_args()
    dataset = args.scratch / "dataset"
    prepare_dataset(dataset, args.variant)
    recipe = render_recipe(args.mode, dataset, args.output, args.server_url, args.variant)
    (args.scratch / "stage2-b.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
