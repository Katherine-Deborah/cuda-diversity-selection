#!/bin/bash
#SBATCH --job-name=coverage
#SBATCH --account=prasanna_933
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=results_carc_dec05/coverage_%j.out

set -e

module load python/3.11.9

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8

cd "$HOME/cuda-diversity-selection/results_carc_dec05"

module purge
module load gcc/13.3.0 python/3.11.9
source ~/venvs/ee451/bin/activate
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
python3 -u coverage.py
python $HOME/cuda-diversity-selection/results_carc_dec05/outlier_check.py ~/bench_carc/pool_features_20000x1152.f32.bin ~/bench_carc/sel_cpu_20000_2000.txt
