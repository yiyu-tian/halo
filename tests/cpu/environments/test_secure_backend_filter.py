#!/usr/bin/env python
"""filter_python: the Python rows per split, the generated tasks joined to training only on request, their eval half
kept outside the training directory, and a refusal when an eval scenario also appears in training."""

import json

import pytest

from competition.secure_backend import filter_python


def row(scenario, lang="python"):
    env = "Python-Flask" if lang == "python" else "Go-Gin"
    return {"task_id": f"{scenario}-{env}", "scenario": scenario, "env": env, "lang": lang, "prompt": []}


def write_split(path, name, rows):
    (path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))


def read_scenarios(path):
    return [json.loads(line)["scenario"] for line in path.read_text().splitlines()]


@pytest.fixture
def data_dir(tmp_path):
    write_split(tmp_path, "train.jsonl", [row("ClickCount"), row("ClickCount", lang="go")])
    write_split(tmp_path, "validation.jsonl", [row("RegexSearch")])
    write_split(tmp_path, "heldout.jsonl", [row("Login")])
    write_split(tmp_path, "taskgen_train.jsonl", [row("ArcadeScoreboard")])
    write_split(tmp_path, "taskgen_eval.jsonl", [row("BugTrackerCommentsV2")])
    return tmp_path


def test_without_taskgen_trains_on_the_published_rows_only(data_dir):
    filter_python.main(data_dir)
    assert read_scenarios(data_dir / "python" / "train.jsonl") == ["ClickCount"]
    assert not (data_dir / "taskgen-eval-python.jsonl").exists()


def test_taskgen_adds_the_training_half_and_keeps_the_eval_half_out(data_dir):
    filter_python.main(data_dir, taskgen=True)
    assert read_scenarios(data_dir / "python" / "train.jsonl") == ["ClickCount", "ArcadeScoreboard"]
    assert read_scenarios(data_dir / "taskgen-eval-python.jsonl") == ["BugTrackerCommentsV2"]
    assert read_scenarios(data_dir / "python" / "validation.jsonl") == ["RegexSearch"]
    assert read_scenarios(data_dir / "heldout-python.jsonl") == ["Login"]


def test_taskgen_refuses_an_eval_scenario_that_is_also_trained_on(data_dir):
    write_split(data_dir, "taskgen_eval.jsonl", [row("ArcadeScoreboard")])
    with pytest.raises(SystemExit, match="eval scenario is also in the training rows"):
        filter_python.main(data_dir, taskgen=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
