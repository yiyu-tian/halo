"""Launches environmental GRPO with ``secure_backend`` registered: the stock script resolves ``environment_type`` from
the registry, which holds only the built-ins until this module imports the environment.

    torchrun --nproc_per_node=4 competition/secure_backend/train.py competition/secure_backend/gptoss-20b-secure-backend-lora.yaml
"""

import competition.secure_backend.environment  # noqa: F401  (registers secure_backend)
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
