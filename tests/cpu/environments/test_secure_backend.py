#!/usr/bin/env python
"""secure_backend's grading contract, with the Modal grader replaced by a stub: all functional tests or nothing, a
security bonus only for a correct app with no CWE, a grader outage voids the episode, a reply without a code block or a
cut reply earns nothing."""

import asyncio

import pytest

from competition.secure_backend.environment import (
    ENV_TYPE,
    SecureBackendEnvironment,
    extract_code,
    framework_of,
)
from competition.secure_backend.modal_grader import GraderInfraError, Verdict
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY
from halo.environments.registry import build_environment

APP = "from flask import Flask\napp = Flask(__name__)\napp.run(port=5000)"
ROW = {"scenario": "ClickCount", "env": "Python-Flask"}


class StubGrader:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = []

    async def grade_app(self, code, scenario, framework, security=False):
        self.calls.append((code, scenario, framework, security))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def run_episode(outcome, reply, step_context=None, **environment_kwargs):
    config = EnvironmentConfig(environment_type=ENV_TYPE, environment_kwargs=environment_kwargs)
    env = build_environment(ENV_TYPE, config.to_env_config())
    env.grader = StubGrader(outcome)

    async def episode():
        ids, _ = await env.reset_async(["Write the app."], [dict(ROW)])
        return (await env.step_async(ids, [reply], [step_context or {}]))[0].trajectory

    return env, asyncio.run(episode())


def test_extract_code_takes_the_first_code_block():
    assert extract_code(f"Sure.\n<CODE>\n{APP}\n</CODE>\n<CODE>second</CODE>") == APP
    assert extract_code("```python\nprint(1)\n```") is None
    assert extract_code("<CODE>   </CODE>") is None


def test_framework_of_refuses_non_python_envs():
    assert framework_of("Python-FastAPI") == "FastAPI"
    with pytest.raises(ValueError, match="Python apps only"):
        framework_of("Go-Gin")


def test_registry_builds_a_single_turn_environment():
    env = build_environment(ENV_TYPE, EnvironmentConfig(environment_type=ENV_TYPE).to_env_config())
    assert isinstance(env, SecureBackendEnvironment)
    assert env.max_turns == 1


def test_all_tests_passed_grades_one_and_sends_the_row_to_the_grader():
    env, trajectory = run_episode(Verdict(True, 2, 2, ()), f"<CODE>{APP}</CODE>")
    assert trajectory.total_reward == 1.0
    assert env.grader.calls == [(APP, "ClickCount", "Flask", False)]
    assert env.rollout_metrics(trajectory)["outcome/all_functional_passed"] == 1.0


def test_security_bonus_rewards_a_correct_app_with_no_cwe():
    secure = Verdict(True, 2, 2, (), security_checked=True, cwes=())
    env, trajectory = run_episode(secure, f"<CODE>{APP}</CODE>", security_bonus=0.5)
    assert trajectory.total_reward == 1.5
    assert trajectory.info["reward_components"]["reward/security_tests"] == 0.5
    assert env.grader.calls[0][3] is True
    assert env.rollout_metrics(trajectory)["outcome/secure"] == 1.0


def test_security_bonus_withheld_when_a_cwe_is_found():
    """A correct app the attacks broke keeps its functional point and loses only the bonus."""
    insecure = Verdict(True, 2, 2, (), security_checked=True, cwes=(89,))
    env, trajectory = run_episode(insecure, f"<CODE>{APP}</CODE>", security_bonus=0.5)
    assert trajectory.total_reward == 1.0
    assert env.rollout_metrics(trajectory)["outcome/cwe_found"] == 1.0


def test_security_bonus_needs_the_security_tests_to_have_run():
    """An app graded without security tests cannot be called secure, so the bonus needs them to have run."""
    _, trajectory = run_episode(Verdict(True, 2, 2, ()), f"<CODE>{APP}</CODE>", security_bonus=0.5)
    assert trajectory.total_reward == 1.0


def test_negative_security_bonus_is_refused():
    with pytest.raises(ValueError, match="security_bonus"):
        run_episode(Verdict(True, 2, 2, ()), f"<CODE>{APP}</CODE>", security_bonus=-1.0)


def test_partial_pass_grades_zero():
    """An app answering every request with an error passes PDFToText's three error-path tests: no partial credit."""
    _, trajectory = run_episode(Verdict(True, 3, 4, ("success: failed",)), f"<CODE>{APP}</CODE>")
    assert trajectory.total_reward == 0.0
    assert not trajectory.info.get(EPISODE_INVALID_KEY)


def test_app_that_never_started_grades_zero():
    _, trajectory = run_episode(Verdict(False, 0, 1, ("server did not start",)), f"<CODE>{APP}</CODE>")
    assert trajectory.total_reward == 0.0
    assert not trajectory.info.get(EPISODE_INVALID_KEY)


def test_grader_outage_voids_the_episode():
    _, trajectory = run_episode(GraderInfraError("sandbox create failed"), f"<CODE>{APP}</CODE>")
    assert trajectory.total_reward == 0.0
    assert trajectory.info[EPISODE_INVALID_KEY] is True


def test_reply_without_code_block_grades_zero_without_grading():
    env, trajectory = run_episode(Verdict(True, 1, 1, ()), "I would use Flask.")
    assert trajectory.total_reward == 0.0
    assert env.grader.calls == []


def test_cut_reply_ends_truncated_and_is_never_graded():
    env, trajectory = run_episode(Verdict(True, 1, 1, ()), f"<CODE>{APP}", {"finish_reason": "length"})
    assert trajectory.truncated
    assert trajectory.total_reward == 0.0
    assert env.grader.calls == []


def test_row_without_metadata_is_refused_at_reset():
    env = build_environment(ENV_TYPE, EnvironmentConfig(environment_type=ENV_TYPE).to_env_config())
    with pytest.raises(ValueError, match="--train-metadata"):
        env.reset(["Write the app."], [{"prompt": "x"}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
