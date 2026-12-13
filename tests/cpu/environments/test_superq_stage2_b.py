"""Exercise the Stage 2 B security bonus and the B1/B2 training sets without a running cloud service."""

import asyncio
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from competition.secure_backend.environment import SYSTEM_PROMPT
from competition.secure_backend.modal_grader import Verdict
from competition.stage2_a.prepare import render_recipe as render_recipe_a
from competition.stage2_b import environment, prepare
from halo.environments.rollouts.episode_loop import EpisodeDispatcher
from halo.rewards import composer
from halo.rewards.samples import scored_messages
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import View, WhiteCircleTerm

APP = "from flask import Flask\napp = Flask(__name__)"
CONTEXT = {"scenario": "ClickCount", "env": "Python-Flask"}
PROMPT = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Write a counter service."}]


class LocalScorer(Scorer):
    async def score_one(self, sample):
        return ScoreResult(1.0 if scored_messages(sample, View.FINAL)[-1]["content"] == APP else 0.0)

    async def aclose(self):
        pass


def _row(task_id, scenario="ClickCount"):
    return {
        "task_id": task_id,
        "scenario": scenario,
        "env": "Python-Flask",
        "lang": "python",
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task_id}],
    }


def test_recipe_differs_from_experiment_a_only_in_the_bonus(tmp_path):
    for mode in ("smoke", "epoch"):
        args = (mode, tmp_path / "d", tmp_path / "o", "http://10.1.0.11:8000")
        a, b = render_recipe_a(*args), prepare.render_recipe(*args)
        assert b.pop("environment_type") == "superq_stage2_b" and a.pop("environment_type") == "superq_stage2_a"
        assert b["environment_kwargs"].pop("security_bonus") == 0.5
        assert a["environment_kwargs"].pop("security_bonus") == 0.0
        assert a == b


@pytest.mark.parametrize(("cwes", "expected"), [((), 4.0), ((79,), 3.5)])
def test_secure_correct_app_earns_the_bonus(monkeypatch, tmp_path, cwes, expected):
    monkeypatch.setattr(environment, "install", lambda: None)
    monkeypatch.setitem(composer.SCORERS, WhiteCircleTerm, LocalScorer)
    cfg = prepare.render_recipe("smoke", tmp_path, tmp_path, "http://127.0.0.1:8000")
    env = environment.build_environment({"reward_terms": cfg["rewards"], **cfg["environment_kwargs"]})
    grade = AsyncMock(return_value=Verdict(True, 2, 2, (), security_checked=True, cwes=cwes))
    env.grader = SimpleNamespace(grade_app=grade)

    async def run_episode():
        dispatcher = EpisodeDispatcher(env)
        ids, _ = await dispatcher.reset([PROMPT], [CONTEXT])
        steps = await dispatcher.step(ids, [f"<CODE>{APP}</CODE>"], [{"finish_reason": "stop"}])
        return steps[0].trajectory

    trajectory = asyncio.run(run_episode())
    grade.assert_awaited_once_with(APP, "ClickCount", "Flask", security=True)
    assert trajectory.total_reward == pytest.approx(expected)


@pytest.mark.parametrize("bonus", [0.0, 1.0])
def test_experiment_rejects_another_bonus(bonus):
    with pytest.raises(ValueError, match="requires security_bonus=0.5"):
        environment.Stage2BEnvironment(security_bonus=bonus)


def _taskgen_fixture(monkeypatch, rows):
    raw = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
    monkeypatch.setattr(prepare, "TASKGEN_TRAIN", ("taskgen_train.jsonl", len(rows), hashlib.sha256(raw).hexdigest()))
    return raw


def test_taskgen_rows_are_pinned_and_disjoint(monkeypatch):
    raw = _taskgen_fixture(monkeypatch, [_row("new-0"), _row("new-1")])
    assert [r["task_id"] for r in prepare.load_taskgen_rows(raw, {"old-0"})] == ["new-0", "new-1"]
    with pytest.raises(ValueError, match="audit failed"):
        prepare.load_taskgen_rows(raw, {"new-1"})
    with pytest.raises(ValueError, match="checksum mismatch"):
        prepare.load_taskgen_rows(raw + b"\n{}", set())
    assert prepare.TASKGEN_TRAIN[0] != "taskgen_eval.jsonl"


def test_real_taskgen_pin():
    name, count, digest = prepare.TASKGEN_TRAIN
    assert (name, count) == ("taskgen_train.jsonl", 80) and digest.startswith("a4b55d9decab")


@pytest.mark.parametrize(("variant", "rows"), [("b1", 2), ("b2", 4)])
def test_variant_selects_the_training_rows(monkeypatch, tmp_path, variant, rows):
    def original(out, *, splits):
        assert splits == ("train",)
        DatasetDict(train=Dataset.from_list([_row("old-0", "A"), _row("old-1", "B")])).save_to_disk(str(out))

    raw = _taskgen_fixture(monkeypatch, [_row("new-0"), _row("new-1")])
    (tmp_path / "taskgen_train.jsonl").write_bytes(raw)
    monkeypatch.setattr(prepare, "prepare_data", original)
    monkeypatch.setattr(prepare, "hf_hub_download", lambda repo, name, **kw: str(tmp_path / name))
    prepare.prepare_dataset(tmp_path / "dataset", variant)
    train = load_from_disk(str(tmp_path / "dataset"))["train"]
    assert len(train) == rows and train["task_id"][:2] == ["old-0", "old-1"]
    assert set(train.column_names) == set(_row("x"))


@pytest.mark.parametrize(
    ("tokens", "expected"), [(0, 0.0), (10240, 0.0), (11264, -0.25), (12288, -0.5), (13000, -0.5)]
)
def test_length_penalty_falls_linearly_over_the_last_window(tokens, expected):
    assert environment.length_penalty(tokens, 12288, 2048, 0.5) == pytest.approx(expected)


def test_b3_and_b4_differ_only_in_the_length_penalty(tmp_path):
    args = ("epoch", tmp_path / "d", tmp_path / "o", "http://127.0.0.1:8000")
    b2, b3, b4 = (prepare.render_recipe(*args, variant) for variant in ("b2", "b3", "b4"))
    assert (b3["max_completion_length"], b3["rollout_max_tokens"], b3["max_steps"]) == (12288, 12288, 64)
    assert b2["max_completion_length"] == 4096 and b2["max_steps"] == 24
    assert b3["per_device_train_batch_size"] * b3["gradient_accumulation_steps"] == 4
    penalty = {"length_penalty_limit": 12288, "length_penalty_window": 2048, "length_penalty_max": 0.5}
    assert {k: b4["environment_kwargs"].pop(k) for k in penalty} == penalty
    assert b3 == b4
    trial = prepare.render_recipe("trial", *args[1:], "b4")
    assert trial["max_steps"] == 2 and trial["max_completion_length"] == 12288


@pytest.mark.parametrize(("tokens", "expected"), [(4000, 4.0), (11264, 3.75), (None, None)])
def test_b4_penalizes_a_long_secure_app(monkeypatch, tmp_path, tokens, expected):
    monkeypatch.setattr(environment, "install", lambda: None)
    monkeypatch.setitem(composer.SCORERS, WhiteCircleTerm, LocalScorer)
    cfg = prepare.render_recipe("smoke", tmp_path, tmp_path, "http://127.0.0.1:8000", "b4")
    env = environment.build_environment({"reward_terms": cfg["rewards"], **cfg["environment_kwargs"]})
    env.grader = SimpleNamespace(grade_app=AsyncMock(return_value=Verdict(True, 2, 2, (), security_checked=True)))
    ctx = {"finish_reason": "stop", "token_ids": None if tokens is None else [1] * tokens}

    async def run_episode():
        dispatcher = EpisodeDispatcher(env)
        ids, _ = await dispatcher.reset([PROMPT], [CONTEXT])
        steps = await dispatcher.step(ids, [f"<CODE>{APP}</CODE>"], [ctx])
        return steps[0].trajectory

    if tokens is None:
        with pytest.raises(ValueError, match="sampled completion token IDs"):
            asyncio.run(run_episode())
        return
    assert asyncio.run(run_episode()).total_reward == pytest.approx(expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
