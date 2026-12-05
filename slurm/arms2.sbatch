#!/bin/bash
# DistilBERT transfer check: tasks 0-14 = {randsrc,dissim,kcenter} x seeds 0-4; tasks 15-17 = full pool (20k pairs) seeds 0-2.
# Submit from repo root:  sbatch slurm/arms2.sbatch      (full tasks are ~10x longer; 4h limit covers all)
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-17
#SBATCH --output=slurm/logs/arms2_%A_%a.out
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
export HF_HOME="/scratch1/${USER}/ee451-cuda-diversity/huggingface" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
ARMS=(randsrc dissim kcenter)
T=$SLURM_ARRAY_TASK_ID
if [ $T -ge 15 ]; then ARM=full; SEED=$((T-15)); else ARM=${ARMS[$((T % 3))]}; SEED=$((T / 3)); fi
$(which python) -u src/exp_carc.py $ARM $SEED --lr "${LR:-5e-5}" --epochs "${EPOCHS:-2}"
