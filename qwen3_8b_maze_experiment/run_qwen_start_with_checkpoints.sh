#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60

FREE_GB="$(df -g . | awk 'NR==2 {print $4}')"

echo "Starting Qwen3 8B download + LoRA fine-tuning with checkpoints."
echo "  Free disk now: ${FREE_GB} GB"
echo "  Model: mlx-community/Qwen3-8B-4bit"
echo "  Checkpoints: every 50 iterations"
echo "  Output: qwen3_8b_maze_experiment/outputs/qwen3_8b_maze_lora_expand_8192_5m"
echo
echo "If disk gets low or the process fails, free space and resume with:"
echo "  ./qwen3_8b_maze_experiment/run_finetune_qwen_expand_8192_5m_resume.sh"
echo

./qwen3_8b_maze_experiment/run_finetune_qwen_expand_8192_5m.sh
