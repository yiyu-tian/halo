"""Exercise the Stage 2 A dispatch and reward contract without a running cloud service."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from transformers import TrainerControl, TrainerState
from transformers.trainer_callback import CallbackHandler, PrinterCallback

from competition.secure_backend.environment import SYSTEM_PROMPT
from competition.secure_backend.modal_grader import GraderInfraError, Verdict
from competition.stage2_a import environment
from competition.stage2_a.metrics import NumericTrainingMetrics
from competition.stage2_a.prepare import render_recipe
from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY
from halo.environments.rollouts.episode_loop import EpisodeDispatcher
from halo.rewards import composer
from halo.rewards.samples import ScoringSample, scored_messages
from halo.rewards.scorers import whitecircle
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import View, WhiteCircleTerm

SOURCE = Path(__file__).resolve().parents[3]
APP = "from flask import Flask\napp = Flask(__name__)"
CONTEXT = {"scenario": "ClickCount", "env": "Python-Flask"}
PROMPT = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Write a counter service."}]


class LocalScorer(Scorer):
    async def score_one(self, sample):
        answer = scored_messages(sample, View.FINAL)[-1]["content"]
        assert answer in (APP, "")
        return ScoreResult(1.0 if answer else 0.0)

    async def aclose(self):
        pass


def test_recipe_geometry_and_model_revision(tmp_path):
    smoke = render_recipe("smoke", tmp_path / "d", tmp_path / "o", "http://10.1.0.11:8000")
    cfg = render_recipe("epoch", tmp_path / "d", tmp_path / "o", "http://10.1.0.11:8000")
    assert (smoke["max_steps"], smoke["save_strategy"]) == (2, "no")
    assert (smoke["max_concurrent_rollouts"], cfg["max_concurrent_rollouts"]) == (1, 4)
    for mode in (smoke, cfg):
        assert mode["rollout_actor_budget"] == 2 and mode["environment_kwargs"]["max_concurrent_sandboxes"] == 1
        assert mode["environment_kwargs"]["security_bonus"] == 0
    assert (cfg["per_device_train_batch_size"], cfg["gradient_accumulation_steps"]) == (2, 2)
    assert (cfg["num_generations"], cfg["num_iterations"], cfg["max_steps"]) == (4, 1, 24)
    assert cfg["max_steps"] * (2 * 2 * 2) // cfg["num_generations"] == 48
    assert cfg["rollout_max_tokens"] == cfg["rollout_max_episode_tokens"] == cfg["max_completion_length"] == 4096
    assert cfg["max_prompt_length"] == 2560 and cfg["environment_kwargs"]["reasoning_effort"] == "medium"
    assert cfg["save_steps"] == 12 and not cfg["save_only_model"] and not cfg["save_sharded_ep"]
    assert cfg["environment_kwargs"]["security_bonus"] == 0 and cfg["max_turns"] == 1
    assert cfg["rewards"][0] == {"source": "environment", "weight": 1.0}
    assert (
        cfg["rewards"][1:] == yaml.safe_load((SOURCE / "competition/stage1_smoke/recipe.yaml").read_text())["rewards"]
    )
    server = (SOURCE / "competition/stage2_a/serve.sh").read_text()
    assert cfg["model_revision"] == "7345891e9045a5f0f8df7a7a075f9669eb3fe047"
    assert (
        cfg["model_revision"] in server
        and cfg["model_name_or_path"] in server
        and '--max-model-len "${SUPERQ_MAX_MODEL_LEN:-8192}"' in server
    )


@pytest.mark.parametrize(
    ("finished", "passed", "expected"),
    [("stop", 2, 3.5), ("stop", 1, 2.5), ("stop", None, None), ("length", 2, 0.0)],
)
def test_functional_only_or_truncated(monkeypatch, tmp_path, finished, passed, expected):
    monkeypatch.setattr(environment, "install", lambda: None)
    monkeypatch.setitem(composer.SCORERS, WhiteCircleTerm, LocalScorer)
    cfg = render_recipe("smoke", tmp_path, tmp_path, "http://127.0.0.1:8000")
    env = environment.build_environment({"reward_terms": cfg["rewards"], **cfg["environment_kwargs"]})
    grade = AsyncMock()
    if passed is None:
        grade.side_effect = GraderInfraError("Fixture outage")
    else:
        grade.return_value = Verdict(True, passed, 2, ())
    env.grader = SimpleNamespace(grade_app=grade)

    async def run_episode():
        dispatcher = EpisodeDispatcher(env)
        ids, _ = await dispatcher.reset([PROMPT], [CONTEXT])
        steps = await dispatcher.step(ids, [f"<CODE>{APP}</CODE>"], [{"finish_reason": finished}])
        return steps[0].trajectory

    trajectory = asyncio.run(run_episode())
    if finished == "length":
        grade.assert_not_awaited()
        assert trajectory.truncated
    else:
        grade.assert_awaited_once_with(APP, "ClickCount", "Flask", security=False)
    if expected is None:
        assert trajectory.info[EPISODE_INVALID_KEY]
    else:
        assert trajectory.total_reward == pytest.approx(expected)


def test_experiment_rejects_nonzero_bonus():
    with pytest.raises(ValueError, match="requires security_bonus=0"):
        environment.Stage2AEnvironment(security_bonus=0.5)


def test_empty_final_answer_does_not_request_whitecircle(monkeypatch):
    monkeypatch.setattr(whitecircle, "require_whitecircle", lambda: SimpleNamespace(Event=SimpleNamespace))
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "offline-test-fixture")
    scorer = whitecircle.WhiteCircleScorer(WhiteCircleTerm(environment_id="fixture"))
    monkeypatch.setattr(
        scorer, "_connect", lambda: pytest.fail("Unexpected network request for an empty final answer")
    )
    sample = ScoringSample(prompt=PROMPT, completion=[{"role": "assistant", "content": "partial buffer"}])
    verdict = asyncio.run(scorer.score_one(sample))
    assert (verdict.score, verdict.detail) == (0.0, "empty completion")


def test_rank_zero_reports_native_finite_metrics_before_console_rounding(capsys):
    state = TrainerState(global_step=2, is_world_process_zero=True, is_local_process_zero=True)
    handler = CallbackHandler([NumericTrainingMetrics(), PrinterCallback()], None, None, None, None)
    logs = {
        "loss": 0.0,
        "reward/objective": 0.123456789,
        "outcome/code_block_found": 0.75,
        "whitecircle/quality/scored": 1.0,
        "grad_norm": float("nan"),
        "reward_std": "unexpected",
        "sampling/update_skipped": False,
        "private_payload": 123,
    }
    handler.on_log(None, state, TrainerControl(), logs)
    machine, console = capsys.readouterr().out.strip().splitlines()
    assert json.loads(machine.removeprefix("SUPERQ_TRAIN_METRICS ")) == {
        "step": 2,
        "loss": 0.0,
        "reward/objective": 0.123456789,
        "outcome/code_block_found": 0.75,
        "whitecircle/quality/scored": 1.0,
    }
    assert "'reward/objective': '0.1235'" in console
    state.is_world_process_zero = False
    NumericTrainingMetrics().on_log(None, state, None, logs)
    state.is_world_process_zero = True
    NumericTrainingMetrics().on_log(None, state, None, {"train_runtime": 10.0})
    assert not capsys.readouterr().out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
