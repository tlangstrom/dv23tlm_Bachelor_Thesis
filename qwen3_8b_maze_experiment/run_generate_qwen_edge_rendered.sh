#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60

echo "Running Qwen3 8B maze reliability experiment:"
echo "  output: qwen3_8b_maze_experiment/generated_edge_rendered_mazes"
echo "  small sizes target: 300 each"
echo "  large sizes target: 100 each"
echo "  large sizes are scheduled every 3rd round after source index 150"
echo

python generate_edge_rendered_maze_experiment.py \
  --model qwen3_8b_maze_experiment/models/mlx-community__Qwen3-8B-4bit \
  --iterations 300 \
  --start-index 151 \
  --fast-target 300 \
  --slow-target 100 \
  --large-interval 3 \
  --large-start-after 150 \
  --output-dir qwen3_8b_maze_experiment/generated_edge_rendered_mazes \
  --adapter-root qwen3_8b_maze_experiment/outputs/qwen3_8b_maze_lora_expand_8192_5m \
  --resume
