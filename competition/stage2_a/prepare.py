"""Prepare only the pinned training split and render the effective experiment-A configuration."""

import argparse
from pathlib import Path

import yaml

from competition.stage1_smoke.prepare_data import main as prepare_data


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
    parser.add_argument("scratch", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("server_url")
    args = parser.parse_args()
    dataset = args.scratch / "dataset"
    prepare_data(dataset, splits=("train",))
    recipe = render_recipe(args.mode, dataset, args.output, args.server_url)
    (args.scratch / "stage2-a.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
