#!/bin/bash
# PyTorch baseline vs CUDA MiniLM forward on the SAME A40 node, same 20k pairs, same protocol. About 10 minutes.
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=slurm/logs/baseline_%j.out
#SBATCH --error=slurm/logs/baseline_%j.out
set -o pipefail
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
nvidia-smi --query-gpu=name --format=csv,noheader
python cembed/baseline_torch.py || exit 1
cd cembed; cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
nvcc -O2 -std=c++17 -arch=sm_$cc minilm.cu -o minilm -lcublas || exit 1
for cfg in "fp32 64" "fp32 256" "tf32 64" "tf32 256"; do
  set -- $cfg; mode=$1; bs=$2; flag=""; [ "$mode" = "tf32" ] && flag="--tf32"
  for k in P A B; do echo "== cuda $mode batch $bs side $k"; ./minilm minilm_weights.bin data/$k.tok out/rerun_${mode}_b${bs}_$k.emb $bs $flag | grep wall || exit 1; done
done
rm -f out/rerun_*.emb; echo DONE
