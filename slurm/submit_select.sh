#!/bin/bash
# run from ~/ee451-diverse. Builds the k-center order first, then starts the array after it succeeds (all 12 tasks, or pass e.g. 9-11).
# Needs data3/emb_minilm_train.npz (667 MB) on CARC. Logs dirs are created here because Slurm silently drops output if slurm/logs is missing.
mkdir -p slurm/logs results3/logs
[ -f data3/kcenter_order_clean.json ] && dep="" || { jid=$(sbatch --parsable slurm/order.sbatch); dep="--dependency=afterok:$jid"; echo "order job $jid"; }
sbatch $dep --array=${1:-0-11} slurm/select.sbatch
