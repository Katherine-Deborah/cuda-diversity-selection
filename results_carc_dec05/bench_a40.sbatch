#!/bin/bash
#SBATCH --job-name=kcenter_v2
#SBATCH --account=prasanna_933
#SBATCH --partition=gpu,debug
#SBATCH --constraint=epyc-7313
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=surpreet@usc.edu
#SBATCH --output=results_carc_dec05/bench_a40_%j.out

set -uo pipefail

module purge
module load gcc/13.3.0 cuda/12.6.3

export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores

ROOT="$HOME/cuda-diversity-selection"
SRC="$ROOT/bench_local"
OUT="$ROOT/results_carc_dec05/a40_$SLURM_JOB_ID"
F="$HOME/bench_carc/pool_features_20000x1152.f32.bin"

mkdir -p "$OUT/picks" "$OUT/raw"
cd "$OUT"

echo "=== HARDWARE ==="
hostname
nvidia-smi -L
lscpu
gcc --version
nvcc --version
git -C "$ROOT" rev-parse HEAD

echo "=== COMPILING ==="
g++ -O3 -ffp-contract=off -std=c++17 "$SRC/kcenter_cpu.cpp" -o cpu_scalar || exit 1
g++ -O3 -mavx2 -ffp-contract=off -fopenmp -std=c++17 "$SRC/kcenter_cpu_opt.cpp" -o cpu_opt || exit 1
nvcc -O2 --fmad=false -std=c++17 -arch=sm_86 "$SRC/kcenter_cuda_bs.cu" -o cuda_v1 || exit 1
nvcc -O2 --fmad=false -std=c++17 -arch=sm_86 "$SRC/kcenter_cuda_v2.cu" -o cuda_v2 || exit 1
nvcc -O2 --fmad=false -std=c++17 -arch=sm_86 "$SRC/prof_rounds.cu" -o prof_rounds || exit 1

echo "impl,N,k,rep,seconds" > timings.csv
echo "impl,N,k,rep,identical" > correctness.csv

run_test()
{
    local impl=$1
    local n=$2
    local k=$3
    local rep=$4
    shift 4

    local output
    output=$("$@" 2>&1)
    echo "$output" > "raw/${impl}_${n}_${k}_${rep}.txt"

    local seconds
    seconds=$(echo "$output" | awk '/^Time:/{print $2}')
    if [ -z "$seconds" ]
    then
        echo "FAILED: $impl N=$n rep=$rep"
        echo "$impl,$n,$k,$rep,FAILED" >> correctness.csv
        return
    fi
    echo "$impl,$n,$k,$rep,$seconds" >> timings.csv

    local pickfile="picks/${impl}_${n}_${k}_${rep}.txt"
    echo "$output" | grep '^Selected indices:' > "$pickfile"

    if [ -s "$pickfile" ] && cmp -s "$pickfile" "picks/scalar_${n}_${k}_1.txt"
    then
        echo "$impl,$n,$k,$rep,TRUE" >> correctness.csv
    else
        echo "$impl,$n,$k,$rep,FALSE" >> correctness.csv
    fi

    echo "$impl N=$n k=$k rep=$rep time=$seconds"
}

echo "=== SCALABILITY AND CPU THREAD SWEEP ==="
for n in 2000 5000 10000 15000 20000
do
    k=$((n / 10))
    for rep in 1 2 3 4 5
    do
        run_test scalar "$n" "$k" "$rep" ./cpu_scalar "$n" 1152 "$k" "$F"

        for threads in 1 2 4 8 16
        do
            run_test "cpu_opt${threads}" "$n" "$k" "$rep" ./cpu_opt "$n" 1152 "$k" "$F" 0 "$threads"
        done

        for block in 32 256
        do
            run_test "v1_b${block}" "$n" "$k" "$rep" ./cuda_v1 "$n" 1152 "$k" "$F" 0 "$block"
            run_test "v2cold_b${block}" "$n" "$k" "$rep" ./cuda_v2 "$n" 1152 "$k" "$F" 0 "$block" 0
            run_test "v2warm_b${block}" "$n" "$k" "$rep" ./cuda_v2 "$n" 1152 "$k" "$F" 0 "$block" 1
        done
    done
done

echo "=== CUDA V2 BLOCK SIZE SWEEP (warm) ==="
for block in 64 128 512 1024
do
    for rep in 1 2 3 4 5
    do
        run_test "v2warm_b${block}" 20000 2000 "$rep" ./cuda_v2 20000 1152 2000 "$F" 0 "$block" 1
    done
done

echo "=== KERNEL PROFILING ==="
./prof_rounds "$F" 10000 1152 100 | tee prof_a40_N10000.txt
./prof_rounds "$F" 20000 1152 100 | tee prof_a40_N20000.txt

echo "=== COMPLETED ==="
