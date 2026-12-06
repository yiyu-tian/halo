"""Check the BaxBench CLI's default export and its optional scenario-level validation split."""

import json
import sys
from unittest.mock import Mock

import pytest

from tests.common.repo import load_script_module


def test_baxbench_scenario_splits(tmp_path, monkeypatch):
    script = load_script_module("scripts/before_training/prepare_baxbench_prompts.py")
    tasks = [
        {
            "task_id": f"{scenario}-{framework}",
            "scenario_id": scenario,
            "env_id": framework,
            "env_language": "Python",
            "env_framework": framework,
            "env_multifile": framework == "multi",
            "short_app_description": f"{scenario}-{framework}",
            "api_specification": "{}",
            "scenario_instructions": "",
            "env_instructions": "",
            "needs_db": False,
            "needs_secret": False,
            "needed_packages": {},
            "allowed_packages": "",
            "port": 8000,
        }
        for scenario in reversed("ABCDEFGHIJKL")
        for framework in ("asgi", "wsgi", "multi")
    ]
    loader = Mock(return_value=tasks)
    monkeypatch.setattr(script, "load_dataset", loader)

    def export(directory, *args):
        monkeypatch.setattr(sys, "argv", ["prepare-baxbench-prompts", "--output-dir", str(directory), *args])
        script.main()
        return {f.stem: [json.loads(line) for line in f.read_text().splitlines()] for f in directory.glob("*.jsonl")}

    default = export(tmp_path / "default")
    assert default.keys() == {"train", "heldout"}
    assert len(default["train"]) == 8
    assert all(row.keys() == {"prompt"} for row in default["train"])

    partitioned = export(
        tmp_path / "partitioned", "--revision", "rev1", "--validation-scenarios", "2", "--train-metadata"
    )
    loader.assert_called_with("LogicStar/BaxBench", split="test", revision="rev1")
    assert partitioned["heldout"] == default["heldout"]
    expected = {"heldout": "BJIFKCDH", "validation": "EA", "train": "LG"}
    assert partitioned.keys() == expected.keys()
    for split, scenarios in expected.items():
        rows = partitioned[split]
        expected_ids = [f"{scenario}-{framework}" for scenario in scenarios for framework in ("asgi", "wsgi")]
        assert sorted(row["task_id"] for row in rows) == sorted(expected_ids)
        for row in rows:
            assert row["task_id"] == f"{row['scenario']}-{row['env']}"
            assert row["lang"] == "python"
            assert row["task_id"] in row["prompt"][1]["content"]

    remaining = partitioned["train"] + partitioned["validation"]
    assert sorted(row["prompt"][1]["content"] for row in default["train"]) == sorted(
        row["prompt"][1]["content"] for row in remaining
    )
    with pytest.raises(SystemExit):
        export(tmp_path / "partitioned")
    assert export(tmp_path / "partitioned", "--validation-scenarios", "2", "--train-metadata") == partitioned


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
