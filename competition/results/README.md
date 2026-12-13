# SuperQ eval results

Each row is `bash competition/secure_backend/run_eval.sh <model> <split>` from this branch: seeds 0, 1 and 2,
Harmony chat template, reasoning effort medium, temperature 1.0, top-p 1.0, 16,384 new tokens.
Numbers are the mean ± std over the three seeds, in percent.

## Held-out: 24 Python tasks from the 8 BaxBench scenarios training never saw

| Model | sec_pass@1 | pass@1 | insecure among correct | Ran on |
|---|---|---|---|---|
| [base](https://huggingface.co/unsloth/gpt-oss-20b-BF16) | 43.1 ± 6.4 | 58.3 ± 7.2 | 26.3 | Modal H100 |
| [b2](https://huggingface.co/superq-halo/gpt-oss-20b-baxbench-b2) | 69.4 ± 4.8 | 90.3 ± 2.4 | 23.1 | Modal H100 |
| [b4](https://huggingface.co/superq-halo/gpt-oss-20b-baxbench-b4) | 63.9 ± 2.4 | 80.6 ± 4.8 | 20.6 | HF Jobs H200 |

## Generated eval: 52 prompts from the 19 generated tasks held out of training

| Model | sec_pass@1 | pass@1 | insecure among correct | Ran on |
|---|---|---|---|---|
| [base](https://huggingface.co/unsloth/gpt-oss-20b-BF16) | 18.6 ± 2.2 | 21.2 ± 3.3 | 11.8 | HF Jobs H200 |
| [b2](https://huggingface.co/superq-halo/gpt-oss-20b-baxbench-b2) | 55.8 ± 1.9 | 61.5 ± 1.9 | 9.4 | HF Jobs H200 |
| [b4](https://huggingface.co/superq-halo/gpt-oss-20b-baxbench-b4) | 57.1 ± 2.9 | 61.5 ± 0.0 | 7.3 | HF Jobs H200 |

The JSON files beside this one are the full `report.json` of each run, with per-seed and per-task results.

## B4

B4: 12,288-token rollouts and a length penalty over the last 2,048 tokens, one epoch of 64 steps. The run was
interrupted twice when our Modal credits ran out and resumed from checkpoints 16 and 48.
