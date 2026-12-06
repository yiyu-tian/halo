#!/usr/bin/env bash
# Run on one Linux x86_64 Docker host with three available H200 GPUs (0,1,2),
# NVIDIA Container Toolkit, Docker Compose 2.24.4+, and port 8000 available.
# Export HALO_SCRATCH (large disk), HF_TOKEN (read private SuperQ dataset),
# and WHITECIRCLE_API_KEY (reward scoring). From the team checkout, run:
#   bash competition/stage1_smoke/single_node.sh
# Add --dry-run to validate the Compose plan without credentials, a daemon or GPUs.
set -euo pipefail
cd "$(dirname "$0")/../.."
files=(-f docker-compose.vllm.yml -f competition/stage1_smoke/compose.yaml)
export VLLM_PORT=8000 NCCL_SOCKET_IFNAME='=lo' NCCL_NET=Socket NCCL_IB_DISABLE=1
if [[ "${1:-}" == --dry-run && $# == 1 ]]; then
  HALO_SCRATCH=/tmp/superq-preview HF_HOME=/tmp/superq-preview/hf SUPERQ_SMOKE_OUTPUT=/tmp/superq-preview/output \
    docker compose "${files[@]}" config --quiet
  echo "Single-node Docker Compose configuration is valid."
  exit 0
fi
if [[ $# != 0 ]]; then echo "Usage: bash $0 [--dry-run]" >&2; exit 2; fi
: "${HALO_SCRATCH:?Set the absolute path of a large writable disk for the model cache and logs.}"
: "${HF_TOKEN:?Export a token with read access to superq-halo/superq-halo-baxbench.}"
: "${WHITECIRCLE_API_KEY:?Export the reward-scoring API key.}"
HALO_SCRATCH=$(cd "$HALO_SCRATCH" && pwd -P)
export HALO_SCRATCH
export HF_HOME="$HALO_SCRATCH/huggingface"
if (echo >/dev/tcp/127.0.0.1/8000) 2>/dev/null; then
  echo "Another process is using port 8000. Stop it or select another host." >&2
  exit 1
fi
umask 077
mkdir -p "$HF_HOME" "$HALO_SCRATCH/tmp"
SUPERQ_SMOKE_OUTPUT=$(mktemp -d "$HALO_SCRATCH/superq-smoke-XXXXXXXX")
export SUPERQ_SMOKE_OUTPUT
project=$(basename "$SUPERQ_SMOKE_OUTPUT" | tr '[:upper:]' '[:lower:]')
compose=(docker compose --project-name "$project-$$" "${files[@]}")
trap '"${compose[@]}" down' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'Private smoke outputs: %s\n' "$SUPERQ_SMOKE_OUTPUT"
log="$SUPERQ_SMOKE_OUTPUT/compose.log"
"${compose[@]}" up --abort-on-container-exit --exit-code-from training --no-color 2>&1 | tee "$log"
if ! grep -Eq 'SUPERQ_OPTIMIZER .*"optimizer_step": 3[,}]' "$log" || \
   ! grep -Eq 'SUPERQ_OPTIMIZER .*"changed_weights": [1-9][0-9]*' "$log"; then
  echo "The log did not confirm three optimizer steps and a sampled weight change." >&2
  exit 1
fi
