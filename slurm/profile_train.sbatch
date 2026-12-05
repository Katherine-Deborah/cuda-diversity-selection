#!/bin/bash
# Step-zero profile of the PyTorch reward-model training step on an A40 (about 10 minutes).
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=slurm/logs/proftrain_%j.out
#SBATCH --error=slurm/logs/proftrain_%j.out
set -o pipefail
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
export HF_HOME="/scratch1/${USER}/ee451-cuda-diversity/huggingface" TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name --format=csv,noheader
$(which python) -u src/profile_train.py
