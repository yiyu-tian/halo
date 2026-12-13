"""Register the experiment's one-turn environment and enter the official Halo GRPO trainer."""

import os

from transformers.trainer import DEFAULT_CALLBACKS

from competition.stage1_smoke.train_with_probe import install_probe
from competition.stage2_a.metrics import NumericTrainingMetrics
from competition.stage2_b.environment import build_environment
from competition.stage2_b.long_attention import install_long_attention
from competition.stage2_b.prepare import LONG_VARIANTS
from halo.entrypoints.script import with_distributed_teardown
from halo.environments.registry import register_environment
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    if os.getenv("SUPERQ_STAGE2_VARIANT") in LONG_VARIANTS:
        install_long_attention()
    register_environment("superq_stage2_b", build_environment)
    DEFAULT_CALLBACKS.append(NumericTrainingMetrics)
    install_probe()
    with_distributed_teardown(main)()
