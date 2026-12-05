#!/bin/bash
# TF32 + length-bucketed training: (task 0 only) step/eval profile with BUCKET=1, then accuracy check randsrc PCT% (default 5) x 3 seeds, dropout ON, same protocol as the select grid
# (compare with randsrc 5%: 54.89 +- 0.15, epoch time in the original logs). Submit: sbatch --array=0-2 slurm/fast.sbatch      (up to ~1 h per task)
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/fast_%A_%a.out
#SBATCH --error=slurm/logs/fast_%A_%a.out
set -o pipefail
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
export HF_HOME="/scratch1/${USER}/ee451-cuda-diversity/huggingface" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PCT=${PCT:-5}
SEED=$SLURM_ARRAY_TASK_ID; mkdir -p results3/logs; nvidia-smi --query-gpu=name --format=csv,noheader
if [ "$SEED" = 0 ]; then echo "== profile, BUCKET=1 (fp32 and TF32 rows)"; BUCKET=1 TAG=_bucket $(which python) -u src/profile_train.py; echo "== profile, no bucketing (same GPU, for the comparison)"; TAG=_nobucket $(which python) -u src/profile_train.py; fi
[ -n "$PROFILE_ONLY" ] && exit 0   # PROFILE_ONLY=1: stop after the profiles
echo "== accuracy: TF32 + BUCKET, dropout on, randsrc ${PCT}% seed $SEED"
TF32=1 BUCKET=1 TAG=_fast $(which python) -u src/exp_select.py randsrc $PCT $SEED --epochs 10 2>&1 | tee results3/logs/fast_randsrc_p${PCT}_s${SEED}.log
