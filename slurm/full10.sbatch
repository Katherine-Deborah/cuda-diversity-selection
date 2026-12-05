#!/bin/bash
# DistilBERT on 10% of full train (13,569 pairs): tasks 0-2 = randsrc, dissim, kcenter (seed 0). Submit from ~/ee451-diverse:  sbatch slurm/full10.sbatch
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=slurm/logs/full10_%A_%a.out
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
export HF_HOME="/scratch1/${USER}/ee451-cuda-diversity/huggingface" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
ARMS=(randsrc dissim kcenter)
$(which python) -u src/exp_full10.py ${ARMS[$SLURM_ARRAY_TASK_ID]} 0
