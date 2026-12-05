#!/bin/bash
# A40 test of the fused-attention CUDA forward (cembed/minilm2.cu) vs the unfused one (minilm.cu), same node. About 8 minutes.
# Needs cembed/ from the earlier bundle on CARC (weights, data/*.tok, golden_4000.npz, compare.py).
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/fused_%j.out
#SBATCH --error=slurm/logs/fused_%j.out
set -o pipefail
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
nvidia-smi --query-gpu=name --format=csv,noheader
cd cembed; cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
nvcc -O2 -std=c++17 -arch=sm_$cc minilm.cu -o minilm -lcublas || exit 1
nvcc -O2 -std=c++17 -arch=sm_$cc minilm2.cu -o minilm2 -lcublas || exit 1
for v in minilm minilm2; do
 for cfg in "fp32 64" "tf32 64" "tf32 256"; do
  set -- $cfg; mode=$1; bs=$2; flag=""; [ "$mode" = "tf32" ] && flag="--tf32"
  for k in P A B; do echo "== $v $mode batch $bs side $k"; ./$v minilm_weights.bin data/$k.tok out/${v}_${mode}_b${bs}_$k.emb $bs $flag | grep wall || exit 1; done
 done
 echo "== $v profile tf32 b64 contexts"; ./$v minilm_weights.bin data/P.tok out/prof.emb 64 --tf32 --prof | tail -13; rm -f out/prof.emb
done
cd ..; python cembed/compare.py || exit 1; echo DONE
