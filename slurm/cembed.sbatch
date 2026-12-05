#!/bin/bash
# A40 test of the CUDA MiniLM forward pass (cembed/): fp32 vs TF32 (tensor cores), batch 64 vs 256, per-kernel profile, correctness vs PyTorch, k-center picks kept.
# Submit from ~/ee451-diverse:  mkdir -p slurm/logs cembed/out && sbatch slurm/cembed.sbatch      (about 10 minutes)
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=slurm/logs/cembed_%j.out
#SBATCH --error=slurm/logs/cembed_%j.out
set -o pipefail
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
mkdir -p cembed/out; cd cembed
nvidia-smi --query-gpu=name,clocks.max.sm --format=csv,noheader
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .); echo "arch sm_$cc"
nvcc -O2 -std=c++17 -arch=sm_$cc minilm.cu -o minilm -lcublas || exit 1
for cfg in "fp32 64" "fp32 256" "tf32 64" "tf32 256"; do
  set -- $cfg; mode=$1; bs=$2; flag=""; [ "$mode" = "tf32" ] && flag="--tf32"
  for k in P A B; do
    echo "== $mode batch $bs side $k"; ./minilm minilm_weights.bin data/$k.tok out/${mode}_b${bs}_$k.emb $bs $flag || exit 1
  done
done
echo "== per-kernel profile, fp32 batch 64, contexts"; ./minilm minilm_weights.bin data/P.tok out/prof_P.emb 64 --prof || exit 1
echo "== per-kernel profile, tf32 batch 64, contexts"; ./minilm minilm_weights.bin data/P.tok out/prof_tf32_P.emb 64 --tf32 --prof || exit 1
rm -f out/prof_*.emb; cd ..
python cembed/compare.py || exit 1
echo DONE
