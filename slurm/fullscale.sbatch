#!/bin/bash
# FULL-SCALE pipeline timing on the official-split clean pool (128,592 pairs, k = 20% = 25,718), every stage timed in ONE job on ONE node:
#   tokenize (C++ 1 thread / all threads vs Python HF) -> embed (our CUDA MiniLM fp32+TF32 vs PyTorch fp32/TF32/fp16) -> features -> k-center (CUDA v2 warm vs optimised CPU, picks compared).
# Reward-model training is NOT run here (use the measured 20% run: 2,151 s, results3_select/logs/randsrc_p20_s0.log).  Smoke test: N=2000 sbatch slurm/fullscale.sbatch
# Submit:  sbatch --gres=gpu:a40:1 slurm/fullscale.sbatch      (about 25-40 min of compute; set RUN_CPU=0 to skip the optimised-CPU k-center run, which is the slowest part)
#SBATCH --account=<your-account>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=slurm/logs/fullscale_%j.out
#SBATCH --error=slurm/logs/fullscale_%j.out
set -o pipefail
module load gcc/13.3.0 cuda/12.6.3 conda
eval "$(conda shell.bash hook)"; conda activate ee451-pilot
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
NT=${SLURM_CPUS_PER_TASK:-8}; export OMP_NUM_THREADS=$NT; RUN_CPU=${RUN_CPU:-1}
FS=fullscale_data; R=results_fullscale; mkdir -p $FS $R slurm/logs
JID=${SLURM_JOB_ID:-local}; TL=$R/timings_$JID.csv; echo "stage,seconds" > $TL
tm() { local n=$1 t0 t1 rc; shift; t0=$(date +%s.%N); "$@"; rc=$?; t1=$(date +%s.%N); awk -v n="$n" -v s="$t0" -v e="$t1" 'BEGIN{printf "%s,%.3f\n", n, e - s}' >> $TL; return $rc; }
echo "== hardware"; hostname; nvidia-smi --query-gpu=name,clocks.max.sm --format=csv,noheader; lscpu | grep -E "Model name|^CPU\(s\)"; git rev-parse HEAD 2>/dev/null
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .); echo "arch sm_$cc, threads $NT"

echo "== build"
g++ -O2 -std=c++17 -pthread cpipe/wordpiece.cpp -o $FS/wp || exit 1
nvcc -O2 -std=c++17 -arch=sm_$cc cembed/minilm2.cu -o $FS/minilm2 -lcublas || exit 1
nvcc -O2 --fmad=false -std=c++17 -arch=sm_$cc bench_local/kcenter_cuda_v2.cu -o $FS/cuda_v2 || exit 1
g++ -O3 -mavx2 -ffp-contract=off -fopenmp -std=c++17 bench_local/kcenter_cpu_opt.cpp -o $FS/cpu_opt || exit 1

echo "== step 0 (not timed): pool as JSON lines"; python src/fullscale_prep.py $FS || exit 1
NP=$(wc -l < $FS/P.json); K=$(awk -v n=$NP 'BEGIN{printf "%d", n * 0.2 + 0.5}'); echo "pairs $NP, k $K"

tok_cpp() { for s in "P left" "A right" "B right"; do set -- $s; $FS/wp cpipe/vocab $FS/$1.json $FS/$1.tok $2 $THR || return 1; done; }
echo "== 1. tokenize (C++ vs Python)"
THR=1; tm tokenize_cpp_1thr tok_cpp; THR=$NT; tm tokenize_cpp_${NT}thr tok_cpp
tm tokenize_python python -u src/fullscale_hf_tok.py $FS

emb() { mode=$1; bs=$2; shift 2; for k in P A B; do $FS/minilm2 cembed/minilm_weights.bin $FS/$k.tok $FS/emb_${mode}_b${bs}_$k.emb $bs "$@" || return 1; done; }
echo "== 2. embed (our CUDA forward)"
tm embed_cuda_fp32_b64 emb fp32 64
tm embed_cuda_tf32_b256 emb tf32 256 --tf32
echo "== 2b. embed (PyTorch baseline, fp32/tf32/fp16 x batch 64/256, same tokens)"
tm embed_pytorch_all env N=$NP DATA=$FS TAG=_full python -u cembed/baseline_torch.py

echo "== 3. features"; tm features python -u src/fullscale_feat.py $FS fp32_b64 || exit 1

kc_gpu() { $FS/cuda_v2 $NP 1152 $K $FS/features.f32.bin 0 256 1 > $R/kc_v2_$JID.txt; }
kc_cpu() { $FS/cpu_opt $NP 1152 $K $FS/features.f32.bin 0 $NT > $R/kc_cpu_$JID.txt; }
echo "== 4. k-center (N=$NP, k=$K)"
tm kcenter_cuda_v2_warm kc_gpu; grep -E "^Time" $R/kc_v2_$JID.txt
if [ "$RUN_CPU" = 1 ]; then tm kcenter_cpu_opt_${NT}thr kc_cpu; grep -E "^Time" $R/kc_cpu_$JID.txt
  if cmp -s <(grep '^Selected' $R/kc_v2_$JID.txt) <(grep '^Selected' $R/kc_cpu_$JID.txt); then echo "PICKS IDENTICAL"; else echo "PICKS DIFFER"; fi; fi

rm -f $FS/*.emb $FS/features.f32.bin $FS/*.json
echo "== stage timings (wall seconds, includes file I/O and process start)"; cat $TL; echo DONE
