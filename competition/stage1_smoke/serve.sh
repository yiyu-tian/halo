#!/usr/bin/env bash
set -euo pipefail
export VLLM_SERVER_DEV_MODE=1
template="${HALO_ROOT:-/workspace}/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
revision=cc89b3e7fd423253264883a80a4fa5abc619649f
exec vllm serve unsloth/gpt-oss-20b-BF16 \
  --revision "$revision" --tokenizer-revision "$revision" \
  --chat-template "$template" \
  --host "${1:-0.0.0.0}" --port 8000 --dtype bfloat16 --max-model-len 8192 \
  --enforce-eager --moe-backend triton --weight-transfer-config '{"backend":"nccl"}' \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
  --enable-prefix-caching
