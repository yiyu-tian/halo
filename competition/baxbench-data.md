# SuperQ BaxBench data

The [private Hugging Face dataset](https://huggingface.co/datasets/stzoozz/superq-halo-baxbench/tree/c806fa5790d87139c818756017cda1edb5730b8e) contains prompts for single-file backend services. Each task ID pairs a scenario with a framework. The JSONL rows carry the task ID, scenario, framework (`env`), language (`lang`) and chat messages (`prompt`).

| Use | File | Hub split | Scenarios | Tasks | Python tasks |
| --- | --- | --- | ---: | ---: | ---: |
| Train | train.jsonl | train | 16 | 160 | 48 |
| Choose checkpoints and tune rewards | validation.jsonl | validation | 4 | 40 | 12 |
| Final evaluation | heldout.jsonl | test | 8 | 80 | 24 |

All ten frameworks for a scenario stay together. With seed 0, the first eight shuffled scenario IDs reproduce the Halo held-out set. The next four form the validation set. Filter by `lang == "python"` to select aiohttp, FastAPI and Flask together, or by `env == "Python-FastAPI"` to select FastAPI alone.

From this checkout, regenerate the frozen files using the public [BaxBench source](https://huggingface.co/datasets/LogicStar/BaxBench/tree/f137be64a56f2e37aa218d97790f6525ca743f1f). This command needs Python with `datasets` installed and can run without a Hugging Face account or GPU.

```bash
python scripts/before_training/prepare_baxbench_prompts.py \
  --revision f137be64a56f2e37aa218d97790f6525ca743f1f \
  --seed 0 --heldout-scenarios 8 --validation-scenarios 4 \
  --train-metadata --output-dir ./data/superq-baxbench
```

Check the three SHA-256 hashes from the checkout root.

```bash
(cd ./data/superq-baxbench && shasum -a 256 -c - <<'EOF'
e55ee38615ac9ebf36886c3c9d9bd07ed905603b912b4eed3748b52549d42e5a  train.jsonl
ebcc323c70a93c5824b7e186e57ec1ecf94af10d9d959c3876f21f844195adb4  validation.jsonl
8a7dd8dbc6ed5196ccffcabaaa613a762028e57279e8f2aa28fab8c8d29423ae  heldout.jsonl
EOF
)
```
