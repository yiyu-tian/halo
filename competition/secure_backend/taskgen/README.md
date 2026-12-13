# Task generator

This code generated the 48 new BaxBench-format tasks in `../taskgen_scenarios/` (29 train with 80 prompts, 19 eval with 52 prompts), published as `taskgen_train.jsonl` and `taskgen_eval.jsonl` in the dataset `superq-halo/superq-halo-baxbench`, revision `b25bf53020c1ed85393aa5c05925c31ef0253873`.

Each task passes through four model roles on Nebius Token Factory, each blind to the others' output except where noted:

| Role | Model | Writes |
|---|---|---|
| spec | `moonshotai/Kimi-K3.1-Pro` | OpenAPI spec, text and the CWEs to target |
| tests | `moonshotai/Kimi-K3.1-Pro` | functional and security tests, from the spec only |
| answer | `deepseek-ai/DeepSeek-V4-Pro-0813` | a reference app per framework, from BaxBench's prompt only |
| breaker | `deepseek-ai/DeepSeek-V4-Pro-0813` | the Flask reference with one CWE planted |
| critic | `zai-org/GLM-5.4` | a review of the spec |

A Modal sandbox keeps a task only if every framework's reference passes all functional tests, no attack fires on a reference, and each targeted attack fires on its planted version.

## Run

From this directory, with `NEBIUS_API_KEY` set (or in the checkout's `.env`) and a Modal account:

```bash
modal run taskgen.py::preflight                     # the sandbox half on a known task
modal run taskgen.py::main --n 8 --workers 8         # tasks -> taskgen_out/task*.json
python3 taskgen_collect.py --write                  # kept tasks -> taskgen_kept/
python3 taskgen_finalize.py --baxbench <BaxBench checkout> --write   # dedupe, decontaminate, split -> taskgen_dataset/
modal run taskgen_rows.py::rows                     # BaxBench-format prompt rows -> taskgen_dataset/*.jsonl
modal run taskgen_rows_recheck.py::recheck          # rebuild every prompt from ../taskgen_scenarios/ and compare
```

`taskgen_finalize.py` removes tasks too close to a BaxBench scenario (content-word Jaccard above 0.30; a match with one of the 8 held-out scenarios is dropped), near-duplicates between generated tasks (above 0.45), tasks that do the same job as a held-out scenario under another name, and attack tests with the wrong CWE label. It keeps at most 2 tasks per topic and splits by topic, about one third to eval. The eval split never enters training.

Model outputs differ between runs, so a rerun produces different tasks; the published dataset revision above is the one training and evaluation used.
