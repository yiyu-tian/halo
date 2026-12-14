# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, white-circle, lovable
- Team lead: @yiyu-tian
- Branch of the public fork that holds the final code: superq-submission

## What changed and why

We post-trained gpt-oss-20b with GRPO to write single-file Python web backends that work and resist attacks. Stage 1 (`competition/stage1_formal`) runs 24 steps on BaxBench Python prompts; its reward is only White Circle security, quality and repetition checks. Stage 2 (`competition/stage2_b`, variant B2) continues for 24 steps on 128 prompts: the 48 BaxBench training prompts plus 80 prompts from 29 new tasks generated with Nebius Token Factory models (`competition/secure_backend/taskgen`). Its reward adds each app's functional and security tests, run in Modal sandboxes, and B2 gives a further 0.5 for an app that passes its functional tests and fires no attack. Eight BaxBench scenarios (24 Python tasks) and 19 generated tasks never enter training.

## Result

sec_pass@1 on the 24 held-out BaxBench Python tasks: 43.1% for unsloth/gpt-oss-20b-BF16, 69.4% for
superq-halo/gpt-oss-20b-baxbench-b2. Mean over eval seeds 0, 1 and 2 on one H100 (vLLM 0.32.0, Harmony template,
reasoning effort medium, temperature 1.0, top-p 1.0, 16,384 new tokens); std over seeds 6.4 and 4.8. Training seed 42.

- held-out sec_pass@1: 43.1% -> 69.4%
- held-out pass@1: 58.3% -> 90.3%
- generated eval sec_pass@1 (52 prompts from 19 held-out generated tasks, one H200): 18.6% -> 55.8%
- generated eval pass@1: 21.2% -> 61.5%

Full per-run reports are in `competition/results`.
Writeup: https://superq-halo-research-atlas.lovable.app/

[Team announcement on X](https://x.com/stzoozz/status/2132326981509517716)
[Team announcement on LinkedIn](https://www.linkedin.com/posts/yiyu-tian_llm-reinforcementlearning-aisecurity-share-7538088257176322049-ksCq/)

## How to reproduce

```bash
bash competition/secure_backend/run_eval.sh superq-halo/gpt-oss-20b-baxbench-b2 heldout
```

One H100, about 20 minutes for three seeds. Replace the model with `unsloth/gpt-oss-20b-BF16` for the baseline.
Training: `bash competition/stage2_b/train.sh epoch b2` on three H200s (one vLLM rollout GPU, two trainer GPUs),
starting from the published Stage 1 checkpoint `superq-halo/gpt-oss-20b-baxbench-stage1`.

## What it builds on

- [BaxBench](https://huggingface.co/datasets/LogicStar/BaxBench): scenarios, tests and the held-out eval
- [Halo](https://github.com/whitecircle/halo): the GRPO trainer, environments and vLLM image

## Limits

Python backends only (aiohttp, FastAPI, Flask); other BaxBench languages were not trained or tested. 24 held-out tasks and 3 seeds give a std of about 5 points. Training rollouts were capped at 4,096 tokens. The security score counts only the CWEs BaxBench tests.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @stzoozz, 2026-12-02
- Rules read and accepted by: @yiyu-tian, 2026-12-12
