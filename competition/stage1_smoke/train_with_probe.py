"""Run the unchanged Halo trainer, observing whether real optimizer updates change weights."""

import json
import os
import runpy
import sys
from pathlib import Path

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

from competition.stage1_smoke.wc_rate_control import install

snapshots = []
steps = 0


@torch.no_grad()
def snapshot(optimizer, args, kwargs):
    snapshots.clear()
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is None:
                continue
            tensor = param.detach()
            if hasattr(tensor, "to_local"):
                tensor = tensor.to_local()
            if not tensor.is_contiguous() or tensor.numel() < 64 or not tensor.is_floating_point():
                continue
            flat = tensor.view(-1)
            stride = max(1, flat.numel() // 8192)
            sample = flat[::stride][:8192]
            snapshots.append((sample, sample.clone()))
            if len(snapshots) == 16:
                return


@torch.no_grad()
def verify(optimizer, args, kwargs):
    global steps
    steps += 1
    # Use host counts for portability across parameter devices.
    changed = sum(int(torch.count_nonzero(after != before).item()) for after, before in snapshots)
    tested = sum(before.numel() for _, before in snapshots)
    print(  # noqa: T201 — single_node.sh greps this marker
        "SUPERQ_OPTIMIZER "
        + json.dumps({"optimizer_step": steps, "sampled_weights": tested, "changed_weights": changed}),
        flush=True,
    )
    snapshots.clear()


def install_probe():
    if os.getenv("RANK", "0") == "0":
        register_optimizer_step_pre_hook(snapshot)
        register_optimizer_step_post_hook(verify)


if __name__ == "__main__":
    install_probe()
    install()
    target = Path.cwd() / "scripts/training/grpo/online.py"
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")
