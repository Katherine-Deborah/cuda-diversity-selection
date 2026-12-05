#!/bin/bash
# Step A3: learning-rate sweep. 6 tasks = {random, kcenter} x lr {1e-5, 2e-5, 5e-5}, seed 0, 3 epochs. Submit from repo root: sbatch slurm/sweep_lr.sbatch
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-5
#SBATCH --output=slurm/logs/sweep_%A_%a.out
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
export HF_HOME="/scratch1/${USER}/ee451-cuda-diversity/huggingface" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
ARMS=(random kcenter); LRS=(1e-5 2e-5 5e-5)
python -u src/exp_arms.py ${ARMS[$((SLURM_ARRAY_TASK_ID % 2))]} 0 --lr ${LRS[$((SLURM_ARRAY_TASK_ID / 2))]} --epochs 3
