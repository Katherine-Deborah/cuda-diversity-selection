#!/bin/bash
# Dropout-OFF accuracy check: randsrc PCT% (default 5) x 3 seeds, same protocol as the select grid (compare with randsrc 5%: 54.89 +- 0.15). 3 tasks (seed = task id). Up to ~1 h each.
# Submit: sbatch --array=0-2 slurm/nodrop.sbatch      (10%: PCT=10 sbatch --array=0-2 slurm/nodrop.sbatch)
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/nodrop_%A_%a.out
#SBATCH --error=slurm/logs/nodrop_%A_%a.out
set -o pipefail
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
export HF_HOME="/scratch1/${USER}/ee451-cuda-diversity/huggingface" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 NO_DROPOUT=1 TAG=_nodrop PCT=${PCT:-5}
SEED=$SLURM_ARRAY_TASK_ID; mkdir -p results3/logs; nvidia-smi --query-gpu=name --format=csv,noheader; echo "dropout OFF, randsrc ${PCT}% seed $SEED"
$(which python) -u src/exp_select.py randsrc $PCT $SEED --epochs 10 2>&1 | tee results3/logs/nodrop_randsrc_p${PCT}_s${SEED}.log
