#!/bin/bash
# Builds data3/kcenter_order_clean.json once (GPU k-center, 20% of the clean pool; 5% and 10% are its prefixes). ~2-5 min on an A40.
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/order_%j.out
#SBATCH --error=slurm/logs/order_%j.out
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
$(which python) -u src/exp_select.py kcenter 20 0 --select-only
