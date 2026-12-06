"""Publish the experiment's aggregate metrics in native precision, before console formatting."""

import json
import math
from numbers import Real

from transformers import TrainerCallback

METRICS = {
    "epoch",
    "loss",
    "grad_norm",
    "clip_ratio/region_mean",
    "num_unmasked_output_tokens_seen",
    "reward",
    "reward_std",
    "reward/within_group_std",
    "reward/objective",
    "reward/security",
    "reward/quality",
    "reward/repetition",
    "outcome/app_started",
    "outcome/code_block_found",
    "outcome/functional_pass_rate",
    "outcome/all_functional_passed",
    "outcome/solve_rate",
    "episode/error_rate",
    "episode/reward_scored",
    "episode/truncation_rate",
    "episode/length_cutoff_turns",
    "episode/empty_turns",
    "episode/natural_termination_rate",
    "episode/generation_tokens",
    "episode/generation_tokens_max",
    "episode/generation_tokens_p90",
    "async/total_rollouts",
    "async/total_generation_tokens",
    "async/mean_rollout_latency",
    "sampling/degenerate_group_frac",
    "sampling/invalid_episode_frac",
    "sampling/truncated_masked_frac",
    "sampling/update_skipped",
    "sampling/zero_gradient_round",
    *(
        f"whitecircle/{name}/{leaf}"
        for name in ("security", "quality", "repetition")
        for leaf in ("scored", "flagged")
    ),
}


class NumericTrainingMetrics(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs or "loss" not in logs:
            return
        values = {"step": state.global_step}
        for key in METRICS.intersection(logs):
            value = logs[key]
            if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value):
                values[key] = float(value)
        print("SUPERQ_TRAIN_METRICS " + json.dumps(values, allow_nan=False, sort_keys=True), flush=True)  # noqa: T201
