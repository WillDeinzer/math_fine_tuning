#!/bin/bash
#SBATCH --job-name=grpo_train
#SBATCH -N1
#SBATCH --gres=gpu:1
#SBATCH --constraint="nvidia-gpu&cuda13"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 16:00:00
#SBATCH -o slurm/logs/%x-%j.out

# Submit from the repo root:  sbatch slurm/train_grpo.sbatch [extra train_grpo.py flags]
#   base model:      sbatch slurm/train_grpo.sbatch --output_dir ./grpo_checkpoints/base
#   from SFT:        sbatch slurm/train_grpo.sbatch --output_dir ./grpo_checkpoints/from_sft --init_model ./sft_checkpoints/checkpoint-N
# 16 hours is the GPU partitions' limit on PACE ICE. If a run hits it, resubmit the same command plus
#   --resume_from_checkpoint latest     (picks up from the newest checkpoint-N in --output_dir)

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ~/scratch/conda_envs/math_grpo

export HF_HOME=~/scratch/hf_cache
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nvidia-smi
python train_grpo.py "$@"
