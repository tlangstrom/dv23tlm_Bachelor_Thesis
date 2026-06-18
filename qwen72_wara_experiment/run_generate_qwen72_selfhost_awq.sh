#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

export LLM_API_KEY="EMPTY"

API_BASE_URL="http://127.0.0.1:8000/v1/chat/completions"
API_MODEL="Qwen/Qwen2-72B-Instruct-AWQ"

echo "Self-host Qwen2-72B-Instruct-AWQ run (OpenAI-compatible vLLM endpoint):"
echo "  endpoint:    $API_BASE_URL"
echo "  api model:   $API_MODEL"
echo "  hyperparams: temp=0.35  top_p=0.9"
echo "  output:      qwen72_wara_experiment/generated_edge_rendered_mazes"
echo

python generate_edge_rendered_maze_experiment.py \
  --api-base-url "$API_BASE_URL" \
  --api-model "$API_MODEL" \
  --api-key-env LLM_API_KEY \
  --api-timeout 240 \
  --api-max-retries 3 \
  --temp 0.35 \
  --top-p 0.9 \
  --iterations 1000 \
  --start-index 501 \
  --fast-target 300 \
  --slow-target 100 \
  --large-interval 10 \
  --output-dir qwen72_wara_experiment/generated_edge_rendered_mazes \
  --resume
