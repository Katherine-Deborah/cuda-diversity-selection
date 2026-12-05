#!/bin/bash
# A40 test of the CUDA DistilBERT reward-model forward (cembed/distil.cu) on the full val split (16,028 pairs = 32,056 sequences):
# correctness vs PyTorch, speed fp32/TF32 at batch 64/256, per-kernel profile, and the PyTorch scorers timed the same way (current code path vs length-sorted). About 10 minutes.
# Submit from ~/ee451-diverse:  mkdir -p slurm/logs cembed/out cembed/data && sbatch slurm/distil.sbatch
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=slurm/logs/distil_%j.out
#SBATCH --error=slurm/logs/distil_%j.out
set -o pipefail
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
export HF_HOME="/scratch1/${USER}/ee451-cuda-diversity/huggingface" TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name --format=csv,noheader
mkdir -p cembed/out cembed/data
# several copies of this job may be queued on different GPU types: the first to start takes the lock, the others exit at once
[ -e cembed/out/distil_DONE ] && { echo "already finished by another job"; exit 0; }
LOCK=$PWD/cembed/.distil_lock; mkdir "$LOCK" 2>/dev/null || { echo "another distil job is running"; exit 0; }
trap 'rmdir "$LOCK"' EXIT
python -u cembed/export_distil.py data3/val.jsonl || exit 1
cd cembed; cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .); echo "arch sm_$cc"
nvcc -O2 -std=c++17 -arch=sm_$cc distil.cu -o distil -lcublas || exit 1
for cfg in "fp32 64" "fp32 256" "tf32 64" "tf32 256"; do
  set -- $cfg; mode=$1; bs=$2; flag=""; [ "$mode" = "tf32" ] && flag="--tf32"
  echo "== cuda $mode batch $bs"; ./distil distil_weights.bin data/distil_tokens.txt out/distil_${mode}_b${bs}.bin $bs $flag || exit 1
done
echo "== per-kernel profile, tf32 batch 64"; ./distil distil_weights.bin data/distil_tokens.txt out/prof.bin 64 --tf32 --prof || exit 1; rm -f out/prof.bin
cd ..; python cembed/compare_distil.py || exit 1; touch cembed/out/distil_DONE; echo DONE
