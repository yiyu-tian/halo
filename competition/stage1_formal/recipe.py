"""Render the full stage-1 run from the team's verified White Circle smoke recipe."""

import argparse
import sys
from pathlib import Path

import yaml

SMOKE_RECIPE = Path(__file__).resolve().parents[1] / "stage1_smoke/recipe.yaml"


def formal_recipe(output_dir: Path, server_host: str) -> dict:
    config = yaml.safe_load(SMOKE_RECIPE.read_text())
    config.update(
        # Eight completions per update. Each rank backpropagates through two rows at a time.
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        max_steps=24,
        num_train_epochs=1,
        max_completion_length=4096,
        save_strategy="steps",
        save_steps=12,
        save_only_model=False,
        save_sharded_ep=False,
        output_dir=str(output_dir.resolve()),
        vllm_server_host=server_host,
        log_completions=False,
        num_completions_to_print=0,
    )
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("server_host")
    args = parser.parse_args()
    yaml.safe_dump(formal_recipe(args.output_dir, args.server_host), sys.stdout, sort_keys=False)
