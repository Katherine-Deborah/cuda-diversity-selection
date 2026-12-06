#!/bin/bash
#SBATCH --job-name=kcenter_full
#SBATCH --account=prasanna_933
#SBATCH --partition=gpu,debug
#SBATCH --constraint=epyc-7313
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=surpreet@usc.edu
#SBATCH --output=/scratch1/%u/fullscale/bench_full_%j.out

set -uo pipefail

module purge
module load gcc/13.3.0 cuda/12.6.3

export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores

SRC="$HOME/cuda-diversity-selection/bench_local"
BASE="/scratch1/$USER/fullscale"
F="$BASE/pool_features_128592x1152.f32.bin"
OUT="$BASE/run_$SLURM_JOB_ID"
N=128592
D=1152
K=25718   # 20% of the clean pool, same as src/exp_select.py

test "$(stat -c %s "$F")" -eq $((N * D * 4)) || { echo "feature file has the wrong size"; exit 1; }

mkdir -p "$OUT"
cd "$OUT"

echo "=== HARDWARE ==="
hostname
nvidia-smi -L
lscpu
git -C "$HOME/cuda-diversity-selection" rev-parse HEAD

echo "=== COMPILING ==="
g++ -O3 -mavx2 -ffp-contract=off -fopenmp -std=c++17 "$SRC/kcenter_cpu_opt.cpp" -o cpu_opt || exit 1
nvcc -O2 --fmad=false -std=c++17 -arch=sm_86 "$SRC/kcenter_cuda_v2.cu" -o cuda_v2 || exit 1

echo "impl,N,k,rep,seconds" > timings.csv
echo "impl,N,k,rep,identical" > correctness.csv

run_test()
{
    local impl=$1
    local rep=$2
    shift 2

    local output
    output=$("$@" 2>&1)
    echo "$output" > "raw_${impl}_${rep}.txt"

    local seconds
    seconds=$(echo "$output" | awk '/^Time:/{print $2}')
    if [ -z "$seconds" ]
    then
        echo "FAILED: $impl rep=$rep"
        return
    fi
    echo "$impl,$N,$K,$rep,$seconds" >> timings.csv
    echo "$output" | grep '^Selected indices:' > "picks_${impl}_${rep}.txt"
    echo "$impl rep=$rep time=$seconds"
}

compare()
{
    local impl=$1
    local rep=$2
    local ref="picks_v2warm_b256_1.txt"
    local mine="picks_${impl}_${rep}.txt"

    if [ -s "$mine" ] && cmp -s "$mine" "$ref"
    then
        echo "IDENTICAL: $mine vs $ref"
        echo "$impl,$N,$K,$rep,TRUE" >> correctness.csv
    else
        echo "DIFFERENT: $mine vs $ref"
        echo "$impl,$N,$K,$rep,FALSE" >> correctness.csv
        paste <(tr ' ' '\n' < "$mine") <(tr ' ' '\n' < "$ref") \
            | awk '$1 != $2 {print "  first difference at selection step", NR - 2, ":", $1, "vs", $2; exit}'
    fi
}

echo "=== CUDA V2 (GPU first, so we always get these) ==="
for rep in 1 2 3
do
    run_test v2warm_b256 "$rep" ./cuda_v2 $N $D $K "$F" 0 256 1
    run_test v2cold_b256 "$rep" ./cuda_v2 $N $D $K "$F" 0 256 0
done
compare v2cold_b256 1

echo "=== OPTIMIZED CPU, 16 threads ==="
for rep in 1 2 3
do
    run_test cpu_opt16 "$rep" ./cpu_opt $N $D $K "$F" 0 16
    compare cpu_opt16 "$rep"
done

echo "=== OPTIMIZED CPU, 8 threads (one run, last in case time runs short) ==="
run_test cpu_opt8 1 ./cpu_opt $N $D $K "$F" 0 8
compare cpu_opt8 1

echo "=== COMPLETED ==="
