#!/usr/bin/env bash
# Preserve the official vLLM image's Python path and NCCL compatibility shim.
set -euo pipefail
root="${HALO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd /tmp
revision=7345891e9045a5f0f8df7a7a075f9669eb3fe047
export VLLM_SERVER_DEV_MODE=1
exec vllm serve superq-halo/gpt-oss-20b-baxbench-stage1 --revision "$revision" --tokenizer-revision "$revision" \
  --host "${1:-127.0.0.1}" --port "${VLLM_SERVER_PORT:-8000}" --dtype bfloat16 --max-model-len "${SUPERQ_MAX_MODEL_LEN:-8192}" \
  --enforce-eager --moe-backend triton --weight-transfer-config '{"backend":"nccl"}' \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
  --chat-template "$root/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
