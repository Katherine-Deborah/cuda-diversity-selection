# Experiment ledger: check here before running anything

Status: **DONE** = settled, do not repeat. **PARTIAL** = ran, but with a gap. **TODO** = not run yet. Numbers and context are in `REPORT.md` (working record) and `report/EE451_Final_Report_v3.docx` (final report). "Laptop" = GTX 1650 Ti + i7-1165G7; "A40" = CARC.

## A. Data and setup (Phase 1, all DONE)

| Test | Result | Evidence |
|---|---|---|
| Parse and clean HH-RLHF | 2,701 of 169,352 dropped (1.6%), 166,651 kept | `data/parse_report.json`, `src/parse.py` |
| Split by prompt group vs by row | Group split chosen; row split would leak (87% of val/test rows have a tree-mate in train) | `data/group_analysis.json`, `data/leakage_check.json` |
| Encoder: MiniLM vs BGE-small | MiniLM kept. BGE gives the same method ranking later (section D) | `data/encoder_study.json`, `results_fast/bge-small_*` |
| Left vs right truncation of contexts | Left kept (+7.5 pts retrieval on long contexts, n = 160) | `data/remeasure.json` |
| Whole-vector vs per-part normalization | Whole-vector kept; per-part also tried on every sweep, no rescue for k-center | `data/normalize_report.json`, `results_fast/*_comp_*` |
| Reward-model scaling 500 / 1k / 2k / 4k pairs | 2,000 is the smallest size with signal; chosen pool N = 20,000, k = 2,000 | `data/reward_pilot_scaling.json` |
| 200-pair pilot, k-center vs random | Both at chance, uninformative; do not repeat at this size | `data/reward_pilot_compare.json` |

## B. Systems: CUDA k-center (H1)

| Test | Result | Evidence | Status |
|---|---|---|---|
| CPU vs CUDA v1, k sweep, laptop | v1 slower than tuned CPU at 20k | `bench_local/local_results.json` | DONE |
| 5-way matrix, N = 2k to 20k (scalar CPU, opt CPU, v1 256, v1 32, v2) | v2 = 4.9x opt CPU, 28x scalar; identical picks | `bench_local/matrix.json` | DONE |
| Block-size sweep 32 to 1024, laptop | 32 is 2x faster than 256 for v1 only | `bench_local/prof_N*.txt`, `build_bs.log` | DONE |
| Per-round time breakdown | 98% is the update kernel; copies + merge 2% | `bench_local/prof_N20000.txt` | DONE |
| Edge cases (k = N, duplicates, N = 1) | Pass | `bench_local/edge_and_bs.py` | DONE |
| Full scale N = 135,694, v2 vs opt CPU vs v1 | 86 s / 338 s / 537 s, identical picks | `bench_local/fullscale_log.txt`, `starts_log.txt` | DONE |
| Scalar CPU at full scale | Not measured (NumPy estimate about 1.7 h) | | TODO |
| A40: v1 vs scalar CPU, k sweep, N sweep, block sizes | 45x at k = 2,000; picks identical | `a40res/` | DONE |
| **A40: v2 and optimized CPU** (`bench_v2`) | Output never copied back. Check `~/bench_carc/` on CARC (`bench_v2.csv`, `prof_a40.txt`, `bench_v2_*.out`); if absent, the optimised-kernel comparison stays laptop-only | `archive/carc_bundles/bench_v2/` | **TODO** |
| Nsight Compute hardware counters | Blocked (`ERR_NVGPUCTRPERM`, needs admin) | `bench_local/ncu_v1_256.txt` | TODO |
| Fewer bytes (16-bit features), fused rounds, CUDA graph | Not tried | | TODO |
| Dissimilar-half kernel: correctness + CPU/OpenMP/GPU timing | GPU resident 10 to 27x; end-to-end slower than CPU. Mentioned in the report under H1 only | `bench_local/dissim_*.txt`, `a40res/dissim_pool.txt` | DONE |
| K-center at official 20% scale (N = 128,592, k = 25,718): optimised CPU vs CUDA v2, laptop | CUDA v2 139.9 s vs optimised CPU 605.6 s = 4.3x, identical picks (laptop) | `bench_local/kcenter_official_scale.py` | DONE |

## C. Application, DistilBERT (H2). Pilot phase; dissimilar-half results are outside the final report's scope

| Test | Result | Evidence | Status |
|---|---|---|---|
| 2,000 of 20k, 5 seeds: source-matched random vs k-center vs dissimilar-half | k-center -1.42 (0/5); dissimilar-half positive 5/5 | `results2/{randsrc,kcenter,dissim}_s*.json` | DONE (see open item 1) |
| Full 20k pool reference, 3 seeds | 58.27 | `results2/full_s*.json` | DONE |
| 13,569 of 135,694, one seed per arm | k-center -2.10, dissimilar-half +0.57 | `results2/full10_*_s0.json` | **PARTIAL: one seed** |
| Learning-rate search (1e-5, 5e-5) | Script exists (`slurm/sweep_lr.sbatch`); main runs use 5e-5; no result recorded | `src/sanity_lr.py`, `data/sanity_lr.json` | check before repeating |
| Final test-set evaluation | Never run | | TODO |

## D. Application, frozen head (cheap, 10 seeds)

| Test | Result | Evidence | Status |
|---|---|---|---|
| k-center vs random, k = 100 to 4,000 | Never better than random | `results_fast/minilm_*` | DONE |
| k-means, proportional, tempered, stratified k-center | All about equal to or below random | `results_fast/minilm_*_a0.5`, `_a1.0` | DONE |
| PCA 64 | k-center still below random | `results_fast/minilm_final_pca64_*` | DONE |
| BGE-small encoder | Same pattern | `results_fast/bge-small_*` | DONE |
| 5 independent 20k pools | k-center below random in all 5 | `results_fast/pools_srcmatched.log` | DONE |
| Full-train pool, k = 2k / 13.5k / 27k; all-data reference | Dissimilar-half +0.2 to +0.5; all data 56.87 | `results_fast/pools_minilm_srcmatched.json` | DONE |
| 6 different k-center start points at 13,569 | All below random's lowest seed | `bench_local/full_cuda_*.txt`, `score_starts.py` | DONE |
| k-center inside dissimilar half | Level with random | `bench_local/combo_log.txt` | DONE |
| Prompt-only k-center inside dissimilar half | +0.75, parked | `results_fast/minilm_final_pca0_k2000_a0.5.json` | PARTIAL |
| Coverage metrics (mean/max distance to nearest selected) | Not computed | | TODO |

## Open items to resolve first

1. A40 `bench_v2` output: look in `~/bench_carc/` on CARC (B).
2. More k-center seeds at 10%, budgets above 20% (E).
3. More seeds for the 13,569-pair DistilBERT pilot runs (C), only if the pilot is cited again.
4. Dissimilar-half mismatch (deck 55.49 / +1.03 vs files 56.19 / +1.73): unresolved; the number is not used in the final report.
5. DONE: MiniLM revision pinned (`src/embed.py`, `cembed/export_weights.py`).

## E. Official split, clean pool (data3 minus rows whose prompt is in the official test: 128,592 pairs). All DONE unless noted

Test = official Anthropic test (8,552 pairs). Epoch chosen by val accuracy, never by test. Evidence: `results3_select/logs/*.log` (parsed by `src/parse_select_logs.py`, table in `results3_select/summary.json`); the JSON writer crashed after training (fixed in `src/exp_select.py`), so no per-run JSON and no selected-id lists.

| Test | Result | Status |
|---|---|---|
| Random baselines, official split: 2k / 20k / all pairs, with and without overlap rows (2 epochs, seed 0) | 54.9 / 57.5 (57.7) / 61.4 (62.0). Overlap rows do not inflate accuracy | DONE (`results3/random_n*`) |
| Source-matched random (3 seeds) vs k-center (1 seed) at 5 / 10 / 20% of the clean pool, up to 10 epochs, patience 2 | 5%: 54.89 +-0.15 vs 54.55; 10%: 56.72 +-0.72 vs 55.35; 20%: 57.84 +-0.52 vs 57.59. K-center below random at all three, below every random seed at 5% and 10% | DONE |
| Epoch count | Best val epoch is 2 in 11 of 12 runs; accuracy at epoch 4 is about 1 point lower (overfitting). More epochs do not help at these sizes | DONE |
| Dissimilar-half on the official split | Not run (parked) | TODO |
| K-center seeds beyond 1; budgets above 20% | Not run | TODO |

## F. Parallelisation of the rest of the pipeline (A40 unless noted). All DONE unless noted

| Test | Result | Evidence | Status |
|---|---|---|---|
| Embedding stage profile (PyTorch, laptop, 20k pairs) | Forward 97.1 s of 102.5 s (95%); padding waste 63.9% unsorted vs 0.46% sorted; C++ tokenizer 1.77 s / 0.77 s (1 / 8 threads) vs Python 4.02 s | `bench_local/embed_profile.json` | DONE |
| CUDA MiniLM forward v1, fp32 / TF32, batch 64 / 256 | cosine 0.9999998 (fp32), 0.999999 (TF32); picks kept 1.000 / 0.935 for TF32 b256 | `results_cembed/cembed_15119992.out` | DONE |
| PyTorch baseline (fp32 / TF32 / fp16, b64 / 256) | 8.91 / 5.99 / 4.07 s (b64); 7.96 / 4.99 / 2.45 s (b256) | `results_cembed/baseline_15166715.out` | DONE |
| Fused attention v2 | fp32 6.52 s; TF32 3.96 s (b64) / 3.65 s (b256); picks kept 1.000 | `results_cembed/fused_15167880.out` | DONE |
| fp16 path in CUDA; CPU/GPU overlap | Not built | | TODO |
| Reward-model training-step profile (PyTorch) | step 0.310 s fp32 / 0.188 s TF32; backward 2/3; eval 21-24% of an epoch; 46% padding | `results_rm/proftrain_15189177.out` | DONE |
| Dropout off, random 5%, 3 seeds | 54.43 +-0.59 vs 54.89 +-0.15 (dropout on) | `results_rm/nodrop_randsrc_p5_s*.log` | DONE |
| Dropout off at 10% | Not run; not needed unless the CUDA training step is built | | TODO (optional) |
| DistilBERT CUDA forward, L40S, 16,028 val pairs | PyTorch sorted fp32 908 / TF32 1,834 pairs/s; ours 854 / 1,921; current unsorted path 548 / 1,184 | `results_rm/distil_15608647.out` | DONE |
| DistilBERT CUDA forward on a laptop (2,048 pairs) | ours 42 vs sorted PyTorch 47 pairs/s | `results_rm/laptop_distil_*.log` | DONE |
| CUDA reward-model backward, AdamW, training loop | Not built | | TODO |


## CARC A40 runs (Surpreet, Dec 5)
- Job 15629183 (b11-09, EPYC 7313 + A40): N=2k-20k, 10% budget, 5 reps. opt-CPU 1-16 thr, CUDA v1, CUDA v2 cold/warm, v2 block sweep 32-1024. 320/320 picks identical to scalar. N=20k: v2 warm 0.354 s vs opt-CPU16 2.488 s (7.0x); <=15k only 1.0-1.4x (CPU L3-resident). Cold start adds a constant 0.17 s. v2 at 520 GB/s (75% of peak). Results: results_carc_dec05/a40_15629183/
- Job 15639265 (b11-09): full scale, clean pool N=128,592, k=25,718. v2 warm 29.71 s vs opt-CPU16 193.4 s median (6.5x); 5/5 picks identical. v2 513 GB/s (74%), CPU 79 GB/s. Results: results_carc_dec05/fullscale_15639265/
- Job 15629204: coverage on the 20k pool (5%/10%, 5 seeds). k-center max distance -11 to -13%, mean +4 to +6% vs random.
- Job 15629290: outlier check on the 20k pool. 70% (k=1000) / 56% (k=2000) of k-center picks come from the sparsest 10% of the pool.
- The optimized CPU vs CUDA v2 comparison on the A40, previously listed as missing, is now done.
