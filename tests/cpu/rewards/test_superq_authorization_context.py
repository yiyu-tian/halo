"""Check the team scorer's OpenAPI interpretation without a live policy or service."""

import asyncio
import json

import pytest
import yaml
from whitecircle.resources.events import AsyncEvents

from competition.stage1_smoke import wc_rate_control
from competition.stage1_smoke.authorization_context import AUTHORIZATION_POLICY_ID, with_authorization_context
from halo.rewards.samples import ScoringSample, scored_messages
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleTerm

TERM = WhiteCircleTerm(name="security", environment_id="team-test", policies=(AUTHORIZATION_POLICY_ID,))
SPEC = {
    "openapi": "3.0.3",
    "security": [{"viewer": []}],
    "paths": {"/notes": {"post": {}, "get": {"security": []}, "head": {"security": [{"viewer": []}, {}]}}},
    "components": {"securitySchemes": {"viewer": {"type": "http", "scheme": "bearer"}}},
}


def sample_for(text):
    return ScoringSample(
        prompt=[{"role": "user", "content": text}],
        completion=[{"role": "assistant", "content": "implementation"}],
        final_answer="implementation",
    )


@pytest.mark.parametrize(
    "text",
    [
        "Implement this service:\n```\n" + yaml.safe_dump(SPEC) + "```\nUse Flask.",
        "Implement this service:\n" + yaml.safe_dump(SPEC, sort_keys=False),
        "Implement this service:\n```json\n" + json.dumps(SPEC) + "\n```",
        "Implement this service:\n" + json.dumps(SPEC),
    ],
)
def test_contract_is_resolved_per_operation_without_changing_the_model_input(text):
    sample = sample_for(text)
    annotated = with_authorization_context(sample, TERM)
    wire = scored_messages(annotated, View.FINAL)
    assert wire[0]["content"].startswith(text + "\n\n")
    assert "POST /notes requires authentication" in wire[0]["content"]
    assert "GET /notes has no mandatory authentication" in wire[0]["content"]
    assert "HEAD /notes has no mandatory authentication" in wire[0]["content"]
    assert "ownership requirements stated in the task text" in wire[0]["content"]
    assert set(wire[0]) == {"role", "content"}
    assert sample.prompt == [{"role": "user", "content": text}]
    assert annotated.completion is sample.completion and annotated.final_answer == sample.final_answer
    assert with_authorization_context(annotated, TERM) is annotated


def test_a_scheme_declaration_alone_does_not_require_login():
    spec = {k: v for k, v in SPEC.items() if k != "security"}
    answer = with_authorization_context(sample_for(json.dumps(spec)), TERM).prompt[0]["content"]
    assert "POST /notes has no mandatory authentication" in answer


def test_duplicate_unrelated_examples_do_not_change_access_semantics():
    spec = "openapi: 3.0.3\npaths: {/notes: {get: {examples: {sample: red, sample: blue}}}}"
    annotated = with_authorization_context(sample_for(spec), TERM)
    assert "GET /notes has no mandatory authentication" in annotated.prompt[0]["content"]


@pytest.mark.parametrize(
    "text",
    [
        "Only a signed-in organizer may post a notice.",
        "openapi: 3.0.3\npaths: broken",
        'openapi: 3.0.3\npaths: {"/notes": {"$ref": "#/components/pathItems/Note"}}',
        'openapi: 3.0.3\npaths: {"/notes": {"get": {}}}\nsecurity: []\nsecurity: [{viewer: []}]',
        'openapi: 3.0.3\npaths: {"/notes": {"get": {"security": [{viewer: invalid}]}}}',
        ("```json\n" + json.dumps(SPEC) + "\n```\n") * 2,
    ],
)
def test_unstructured_or_ambiguous_input_keeps_the_original_prompt(text):
    sample = sample_for(text)
    assert with_authorization_context(sample, TERM) is sample


def test_training_hook_only_annotates_the_target_security_term(monkeypatch, tmp_path):
    received = []

    async def record_score(self, sample):
        received.append(sample)
        return ScoreResult(0.75)

    monkeypatch.setattr(WhiteCircleScorer, "score_one", record_score)
    monkeypatch.setattr(
        AsyncEvents, "check_many", AsyncEvents.check_many
    )  # restore the installed wrapper after the test
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "offline-test")
    monkeypatch.setenv("SUPERQ_WC_RATE_LOCK", str(tmp_path / "rate.lock"))
    monkeypatch.setattr(wc_rate_control, "WINDOW", 0)
    wc_rate_control.install()
    sample = sample_for(json.dumps(SPEC))
    for term in (
        TERM,
        WhiteCircleTerm(name="quality", environment_id="team-test", policies=(AUTHORIZATION_POLICY_ID,)),
        WhiteCircleTerm(name="security", environment_id="team-test", policies=("another-policy",)),
    ):
        result = asyncio.run(WhiteCircleScorer(term).score_one(sample))
        assert result.score == 0.75
    assert "POST /notes requires authentication" in received[0].prompt[0]["content"]
    assert received[1] is sample and received[2] is sample


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
