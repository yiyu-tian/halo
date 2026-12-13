#!/usr/bin/env bash
# SuperQ's eval in one command: score a model on secure Python backends (BaxBench sec_pass@1), seeds 0 1 2.
#
#   bash competition/secure_backend/run_eval.sh <model> [heldout|taskgen] [output dir]
#   bash competition/secure_backend/run_eval.sh unsloth/gpt-oss-20b-BF16                 # the base model
#   bash competition/secure_backend/run_eval.sh superq-halo/gpt-oss-20b-baxbench-b2      # ours
#
# heldout (default, the headline): the 24 Python tasks of the 8 BaxBench scenarios training never saw.
# taskgen: SuperQ's 52 generated eval prompts, reported separately.
# Everything it downloads is public. Generation uses $VLLM_SERVER_URL if set; otherwise it starts vLLM itself,
# in this container when `vllm` is on PATH (Halo's vLLM image) or through serve_vllm.sh (Docker) when not.
# Sampling: Harmony chat template, reasoning effort medium, temperature 1.0, top-p 1.0, 16,384 new tokens.
# SEEDS overrides the seeds ("0 1 2").
set -euo pipefail

model="${1:?usage: run_eval.sh <model> [heldout|taskgen] [output dir]}"
split="${2:-heldout}"
repo="$(cd "$(dirname "$0")/../.." && pwd)"
out="${3:-$repo/eval-out/$(basename "$model")-$split}"
port="${VLLM_PORT:-8000}"
cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"

data_dir="$out/data"
mkdir -p "$data_dir"
extra="$(python -m competition.secure_backend.eval_data "$split" "$data_dir" | tail -n 1)"
if [[ "$split" == heldout ]]; then rows="$data_dir/heldout_python.jsonl"; else rows="$data_dir/taskgen_eval.jsonl"; fi

stop_server() { :; }
if [[ -z "${VLLM_SERVER_URL:-}" ]]; then
    if command -v vllm >/dev/null; then
        vllm serve "$model" --port "$port" --dtype auto --moe-backend triton --enable-prefix-caching \
            --chat-template "$repo/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" \
            --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
            >"$out/vllm.log" 2>&1 &
        server=$!
        stop_server() { kill "$server" 2>/dev/null || true; }
        trap stop_server EXIT
        until curl -sf "http://localhost:$port/health" >/dev/null; do
            kill -0 "$server" 2>/dev/null || { tail -n 50 "$out/vllm.log"; exit 1; }
            sleep 10
        done
    else
        VLLM_PORT="$port" bash competition/secure_backend/serve_vllm.sh "$model"
        trap 'docker stop "${VLLM_CONTAINER:-eval-vllm}" >/dev/null 2>&1 || true' EXIT
    fi
    export VLLM_SERVER_URL="http://localhost:$port"
fi

# shellcheck disable=SC2086  # $extra and $SEEDS are word lists
python -m competition.secure_backend.eval_baxbench --model "$model" --data "$rows" --output-dir "$out" \
    --seeds ${SEEDS:-0 1 2} --max-new-tokens 16384 --temperature 1.0 --top-p 1.0 --reasoning-effort medium $extra

python -c "import json, sys; r = json.load(open(sys.argv[1])); print({k: v for k, v in r.items() if k.endswith(('_mean', '_std'))})" \
    "$out/report.json"
