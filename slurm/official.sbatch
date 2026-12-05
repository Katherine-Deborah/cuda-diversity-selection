#!/bin/bash
# Official-split DistilBERT runs on random subsets. Array task 0 = all pairs of the size, task 1 = same with train rows dropped whose prompt group is in the official test set.
# Submit from ~/ee451-diverse (mkdir -p slurm/logs results3 first):
#   sbatch --array=0-1 --time=01:00:00 slurm/official.sbatch 20000     # ~21 min training each on an A40 + val/test scoring
#   sbatch --array=0-1 --time=06:00:00 slurm/official.sbatch 0         # 0 = all 144,772 train pairs, ~2.6 h training each (estimate from 1 s/step)
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=slurm/logs/official_%A_%a.out
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
export HF_HOME="/scratch1/${USER}/ee451-cuda-diversity/huggingface" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
N=${1:?usage: sbatch ... slurm/official.sbatch N}
FLAG=""; [ "$SLURM_ARRAY_TASK_ID" = "1" ] && FLAG="--no-overlap"
nvidia-smi --query-gpu=name --format=csv,noheader
$(which python) -u src/exp_official.py "$N" 0 $FLAG
