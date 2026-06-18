#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [ -d .venv ]; then source .venv/bin/activate; fi

export LLM_API_KEY="EMPTY"

python3 generate_edge_rendered_maze_experiment.py \
  --api-base-url "http://localhost:8000/v1/chat/completions" \
  --api-model "Qwen/Qwen2-72B-Instruct-AWQ" \
  --api-key-env LLM_API_KEY \
  --temp 0.35 \
  --top-p 0.9 \
  --iterations 1000 \
  --start-index 501 \
  --fast-target 300 \
  --slow-target 100 \
  --large-interval 10 \
  --output-dir qwen72_wara_experiment/generated_edge_rendered_mazes \
  --resume \
  --dry-run
