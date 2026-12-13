#!/usr/bin/env bash
# Run in the pinned Halo trainer image with two H200s and a reachable stage1_smoke/serve.sh.
# The output directory must retain both full-weight checkpoints and their optimizer state.
set -euo pipefail
cd "${HALO_ROOT:-$(dirname "$0")/../..}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${SUPERQ_OUTPUT_DIR:?Set a persistent output directory for this run.}"
: "${WHITECIRCLE_API_KEY:?Set the scoring key as a job secret.}"
server="${VLLM_SERVER_HOST:-127.0.0.1}"
# Keep the reproducible recipe alongside the run. Halo checks that fresh checkpoint directories are empty.
recipe="${SUPERQ_OUTPUT_DIR%/}.stage1-recipe.yaml"
mkdir -p "$(dirname "$recipe")"
python -m competition.stage1_formal.recipe "$SUPERQ_OUTPUT_DIR" "$server" > "$recipe"
python -m competition.stage1_smoke.prepare_data
exec torchrun --standalone --nproc_per_node=2 competition/stage1_smoke/train_with_probe.py "$recipe" "$@"
