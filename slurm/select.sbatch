#!/bin/bash
# Official-split DistilBERT on the CLEAN pool (prompts not in the official test): randsrc (3 seeds) vs k-center (1 seed, deterministic) at 5/10/20%. 12 tasks.
#   tasks 0-8 = randsrc: seed=i%3, pct=(5,10,20)[i/3]; tasks 9-11 = kcenter: pct=(5,10,20)[i-9], seed 0. Up to 10 epochs; early stop after 2 epochs without a better val accuracy.
# Submit with:  bash slurm/submit_select.sh   (all 12)  |  0-8 randsrc only  |  9-11 kcenter only
# Worst case (all 10 epochs) per task on an A40: 5% ~1 h, 10% ~1.7 h, 20% ~2.9 h; early stopping usually ends sooner.
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/select_%A_%a.out
#SBATCH --error=slurm/logs/select_%A_%a.out
set -o pipefail   # a Python crash must fail the task even though output goes through tee
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
export HF_HOME="/scratch1/${USER}/ee451-cuda-diversity/huggingface" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
i=$SLURM_ARRAY_TASK_ID; PCTS=(5 10 20)
if [ $i -lt 9 ]; then METHOD=randsrc; SEED=$((i % 3)); PCT=${PCTS[$((i / 3))]}; else METHOD=kcenter; SEED=0; PCT=${PCTS[$((i - 9))]}; fi
mkdir -p results3/logs; echo "task $i: $METHOD pct=$PCT seed=$SEED epochs=${EPOCHS:-10}"; nvidia-smi --query-gpu=name --format=csv,noheader
$(which python) -u src/exp_select.py $METHOD $PCT $SEED --epochs ${EPOCHS:-10} 2>&1 | tee results3/logs/${METHOD}_p${PCT}_s${SEED}.log
