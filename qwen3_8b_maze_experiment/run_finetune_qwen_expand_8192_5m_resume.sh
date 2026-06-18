#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60

echo "Resuming Qwen3 8B expansion-only LoRA fine-tuning:"
echo "  train model: mlx-community/Qwen3-8B-4bit"
echo "  target source mazes: 5000000 using existing prepared text data"
echo "  max seq length: 8192"
echo "  checkpoints: every 50 iterations"
echo "  output: qwen3_8b_maze_experiment/outputs/qwen3_8b_maze_lora_expand_8192_5m"
echo

python download_and_finetune_ministral_maze.py \
  --source-model-repo Qwen/Qwen3-8B \
  --train-model-repo mlx-community/Qwen3-8B-4bit \
  --dataset-dir data/strategic_game_maze \
  --download-dir qwen3_8b_maze_experiment/models \
  --skip-source-download \
  --skip-train-model-download \
  --skip-data-prep \
  --task-modes expand \
  --output-dir qwen3_8b_maze_experiment/outputs/qwen3_8b_maze_lora_expand_8192_5m \
  --prepared-data-dir maze_training_data_expand_8192_5m \
  --max-examples 5000000 \
  --valid-examples 50000 \
  --resume-latest \
  --iters 1200 \
  --save-every 50 \
  --batch-size 1 \
  --grad-accumulation-steps 1 \
  --num-layers 2 \
  --max-seq-length 8192 \
  --steps-per-eval 100 \
  --val-batches 5
