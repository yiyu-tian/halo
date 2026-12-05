#!/usr/bin/env bash
# Serves a model for eval_baxbench on Halo's vLLM image, with the chat template and gpt-oss reasoning parser the
# training run used, then waits until it answers. The eval reads the address from VLLM_SERVER_URL.
#
#   competition/secure_backend/serve_vllm.sh unsloth/gpt-oss-20b-BF16          # or a merged checkpoint directory
#   VLLM_SERVER_URL=http://localhost:8000 python -m competition.secure_backend.eval_baxbench --model <same> ...
set -euo pipefail

model="${1:?usage: serve_vllm.sh <model id or merged checkpoint dir>}"
port="${VLLM_PORT:-8000}"
image="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0}"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
mounts=(-v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" -v "$repo/jinja-templates:/jinja-templates:ro")
if [[ -d "$model" ]]; then
    model="$(cd "$model" && pwd)"
    mounts+=(-v "$model:$model:ro")
fi

docker run -d --rm --name "${VLLM_CONTAINER:-eval-vllm}" --gpus "${VLLM_GPUS:-all}" --ipc host -p "$port:$port" \
    -e HF_TOKEN="${HF_TOKEN:-}" "${mounts[@]}" "$image" \
    "$model" --port "$port" --dtype auto --moe-backend triton --enable-prefix-caching \
    --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss

until curl -sf "http://localhost:$port/health" >/dev/null; do sleep 5; done
echo "serving $model at http://localhost:$port"
