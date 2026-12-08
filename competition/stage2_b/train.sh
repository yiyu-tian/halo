#!/usr/bin/env bash
# Run in the official Hopper trainer image with two training GPUs: train.sh <smoke|epoch> <b1|b2>.
set -euo pipefail
mode="${1:?Expected smoke or epoch}"
variant="${2:?Expected b1 or b2}"
shift 2
if [[ "$mode" != smoke && "$mode" != epoch ]] || [[ "$variant" != b1 && "$variant" != b2 ]]; then exit 2; fi
cd "${HALO_ROOT:-$(dirname "$0")/../..}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${SUPERQ_OUTPUT_DIR:?Set a checkpoint directory.}"
: "${WHITECIRCLE_API_KEY:?Supply the White Circle API key.}"
: "${MODAL_TOKEN_ID:?Supply the shared grader workspace token ID.}"
: "${MODAL_TOKEN_SECRET:?Supply the shared grader workspace token secret.}"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/superq-stage2-b.XXXXXXXX")
url="${VLLM_SERVER_URL:-http://${VLLM_SERVER_HOST:-127.0.0.1}:${VLLM_SERVER_PORT:-8000}}"
python -m competition.stage2_b.prepare "$mode" "$variant" "$scratch" "$SUPERQ_OUTPUT_DIR" "$url"
# Keep the reproducible configuration out of Halo's guarded checkpoint directory.
recipe="${SUPERQ_OUTPUT_DIR%/}.stage2-b.yaml"
mkdir -p "$(dirname "$recipe")"
cp "$scratch/stage2-b.yaml" "$recipe"
exec torchrun --standalone --nproc_per_node=2 competition/stage2_b/train.py "$recipe" "$@"
