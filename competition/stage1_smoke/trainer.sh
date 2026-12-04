#!/usr/bin/env bash
set -euo pipefail
payload=$(cd "$(dirname "$0")" && pwd)
cd "${HALO_ROOT:-/workspace}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
python "$payload/prepare_data.py"
server="${VLLM_SERVER_HOST:-${HF_NETWORK_GROUP_PREFIX:+${HF_NETWORK_GROUP_PREFIX}vllm}}"
server="${server:-127.0.0.1}"
printf 'SuperQ gpt-oss-20b stage 1: serving host %s, trainer GPUs %s\n' "$server" "${CUDA_VISIBLE_DEVICES:-allocated GPUs}"
exec torchrun --standalone --nproc_per_node=2 "$payload/train_with_probe.py" "$payload/recipe.yaml" --vllm_server_host="$server" --vllm_server_port=8000
