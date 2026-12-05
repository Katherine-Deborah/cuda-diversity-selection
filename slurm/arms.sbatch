#!/bin/bash
# Steps A + B4/B5/B7: 6 arms x 3 seeds = 18 tasks. Submit from repo root with the lr chosen from the sweep:
#   sbatch --export=ALL,LR=2e-5 slurm/arms.sbatch
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-17
#SBATCH --output=slurm/logs/arms_%A_%a.out
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
export HF_HOME="/scratch1/${USER}/ee451-cuda-diversity/huggingface" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
ARMS=(random kcenter kcenter_trim random_clean kcenter_clean kmeans)
python -u src/exp_arms.py ${ARMS[$((SLURM_ARRAY_TASK_ID % 6))]} $((SLURM_ARRAY_TASK_ID / 6)) --lr "${LR:-2e-5}" --epochs "${EPOCHS:-2}"
