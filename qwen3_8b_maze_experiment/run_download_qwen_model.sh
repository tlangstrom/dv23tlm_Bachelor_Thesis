#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60

echo "Downloading Qwen3 8B MLX 4-bit model only:"
echo "  train model: mlx-community/Qwen3-8B-4bit"
echo "  local dir: qwen3_8b_maze_experiment/models"
echo

python download_and_finetune_ministral_maze.py \
  --source-model-repo Qwen/Qwen3-8B \
  --train-model-repo mlx-community/Qwen3-8B-4bit \
  --dataset-dir data/strategic_game_maze \
  --download-dir qwen3_8b_maze_experiment/models \
  --prepared-data-dir maze_training_data_expand_8192_5m \
  --output-dir qwen3_8b_maze_experiment/outputs/qwen3_8b_maze_lora_expand_8192_5m \
  --skip-source-download \
  --skip-data-prep \
  --skip-training
