#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

: "${WARA_API_KEY:?Set WARA_API_KEY before running, e.g. export WARA_API_KEY=your_key}"

echo "Running WARA Qwen2-72B maze reliability experiment:"
echo "  WARA model: qwen2-72b-instruct-awq"
echo "  output: qwen72_wara_experiment/generated_edge_rendered_mazes"
echo "  small sizes target: 300 each"
echo "  large sizes target: 100 each"
echo "  large sizes scheduled every 10th round"
echo "  Exp2 uses exactly one A* feedback retry"
echo

python generate_edge_rendered_maze_experiment.py \
  --api-base-url "https://warahub-be.waraml.org/api/v1/chat/completions" \
  --api-model "qwen2-72b-instruct-awq" \
  --api-key-env WARA_API_KEY \
  --api-timeout 240 \
  --api-max-retries 3 \
  --iterations 1000 \
  --start-index 501 \
  --fast-target 300 \
  --slow-target 100 \
  --large-interval 10 \
  --output-dir qwen72_wara_experiment/generated_edge_rendered_mazes \
  --resume
