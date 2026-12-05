# CUDA-Accelerated Data Selection and Reward-Model Pipeline for Preference Data

**EE/CSCI 451 project** · Katherine Deborah Godwin Gnanaraj, Surpreet Kaur, Mohan Kumar Gunasekaran · updated December 2026. The formal write-up is `report/EE451_Final_Report_v3.docx`; this file is the working record behind it. Every experiment and its status is in `EXPERIMENTS.md`.

> **Question.** Reward models learn from preference pairs (prompt, chosen reply, rejected reply). Can we train on a smaller, well-chosen subset, and how much of the pipeline that produces and uses the subset can a GPU speed up?

## 1. Headline results

| # | Finding | Evidence | Confidence |
|---|---|---|---|
| 1 | **GPU k-center is 28x a scalar CPU and 4.9x an optimised CPU** (N = 20,000, k = 2,000), identical picks. The first kernel lost to the tuned CPU (0.77x); coalescing the reads fixed it. | Laptop GTX 1650 Ti, medians, 100-repeat per-round profile | Strong |
| 2 | **A fused-attention CUDA MiniLM forward is 1.37-1.51x faster than PyTorch at equal precision** (fp32, TF32) on an A40, but **PyTorch fp16 is 1.5x faster than our best** (we have no fp16 path). Fusing attention alone gave 1.34x. | 20,000 pairs (60,000 texts), same inputs, sorted batches, same job | Strong (single runs) |
| 3 | **The DistilBERT scoring forward in CUDA ties length-sorted PyTorch** (0.94x fp32, 1.05-1.17x TF32, L40S) and is 1.6x faster than the current unsorted scoring path. The gain comes from sorting and TF32, not from our kernels. | 16,028 val pairs, same job and GPU | Strong (single run) |
| 4 | **Reward-model training step profile (PyTorch, A40):** backward is two thirds of a step, evaluation is 21-24% of an epoch, 46% of training tokens are padding. The CUDA backward pass and training step were **not built**. | `profile_train` job | Strong |
| 5 | **K-center does not help accuracy** on the official HH-RLHF split: at or below source-matched random at 5/10/20% budgets (-0.34, -1.37, -0.25 points). | 3 random seeds, 1 k-center seed, official test set | Medium (k-center single seed) |

## 2. Project overview

**Pipeline (offline selection).** (1) Parse HH-RLHF and split. (2) Tokenize (C++ WordPiece). (3) Embed prompt, chosen and rejected with a frozen MiniLM-L6 (384-d). (4) Build one label-independent feature per pair and normalise it. (5) Select a subset by k-center or random. (6) Fine-tune DistilBERT as a reward model on the subset. (7) Score validation and test every epoch; the epoch is chosen by validation accuracy only.

**Hypotheses.** **H1 (systems):** a CUDA k-center is faster than an optimised CPU one with identical picks; the same treatment is then extended to the embedding stage and the reward model. **H2 (application):** at the same subset size, k-center data gives held-out accuracy at least as good as random.

**Hardware.** Laptop: GTX 1650 Ti Max-Q 4 GB (sm_75, no tensor cores), i7-1165G7. CARC: NVIDIA A40 (sm_86) with AMD EPYC 7313; the DistilBERT scoring comparison ran on an NVIDIA L40S (sm_89) because no A40 was free. CUDA 12.6.

## 3. Data and experimental design

### 3.1 Final setup: the official split (clean pool)

| Item | Value |
|---|---|
| Source | Anthropic HH-RLHF, 160,800 train + 8,552 official test rows |
| After cleaning | 144,772 train / 16,028 val / 8,552 official test (test never used for any decision) |
| Overlap removed | 16,180 train rows share a prompt with the official test; removing them leaves a **clean pool of 128,592 pairs**. They do not inflate accuracy (random 20k: 57.49 with, 57.72 without) |
| Budgets | 5 / 10 / 20% of the clean pool = 6,430 / 12,859 / 25,718 pairs; the k-center order is nested, so one 20% run serves all |
| Features | x = [p, (a+b)/2, \|a-b\|] (1,152-d, unit-normalised); swapping chosen and rejected gives an identical vector, so selection is label-blind |
| Reward model | DistilBERT (66.4M), AdamW lr 5e-5, effective batch 32, up to 10 epochs, early stopping (patience 2) on validation accuracy |

### 3.2 Pilot design (our own re-split, earlier phase)

Our own 80/10/10 group split (133,535 / 16,490 / 16,626) with a pooled, re-split test set; scores are **not comparable to published HH-RLHF numbers**. It gave the 2,000-pair-of-20,000 pilot, the encoder study (MiniLM kept over BGE-small: faster, tighter retrieval, 16% vs 1.7% truncated contexts), left-truncation (+7.5 points on long contexts), whole-vector normalisation, and the scaling test (500 / 1k / 2k / 4k pairs = 51.2 / 50.4 / 55.8 / 55.4%), which showed 2,000 pairs is the smallest size with a clear signal. The official split above replaced it for all final results.

## 4. Systems work

### 4.1 CUDA k-center (H1)

Greedy farthest-first (Gonzalez 1985): each of k rounds updates every point's distance to its nearest chosen centre, then takes a global argmax. Cost is N x k x D (2.1e12 at the full train set); the k rounds are a dependent chain, so parallelism is inside a round.

| Name | What it is |
|---|---|
| Scalar CPU | C++ -O3, one thread |
| Optimised CPU | AVX2 + 4 OpenMP threads, bit-identical sums |
| CUDA v1 | One thread per point, row-major data, block-tree argmax, host merge |
| CUDA v2 | Transposed (coalesced) layout, chosen points masked with -1, argmax on the GPU, no per-round host copies |

| N (k = 10%) | Scalar CPU | Opt. CPU | CUDA v1 (256 thr) | **CUDA v2** | v2 vs scalar | **v2 vs opt. CPU** |
|---:|---:|---:|---:|---:|---:|---:|
| 2,000 | 0.382 s | 0.040 s | 0.167 s | 0.0226 s | 17x | 1.8x |
| 5,000 | 2.42 s | 0.362 s | 0.515 s | 0.094 s | 26x | 3.9x |
| 10,000 | 9.71 s | 1.60 s | 1.42 s | 0.359 s | 27x | 4.5x |
| 15,000 | 21.8 s | 3.75 s | 4.15 s | 0.904 s | 24x | 4.2x |
| **20,000** | **39.4 s** | **6.87 s** | **8.94 s** | **1.39 s** | **28x** | **4.9x** |
| 135,694 (k = 13,569) | not measured | 338 s | 537 s | 86 s | n/a | 3.9x |

- v1 vs the optimised CPU: **0.24x at N = 2,000, 0.77x at N = 20,000.** Against a scalar CPU it looked good (4.4x); the baseline changed the conclusion.
- One round at N = 20,000: v1 reached 23 GB/s (strided reads), v2 138-154 GB/s. The update kernel is 98% of a round; copies and merge are 2%. I suspected the copies first and was wrong. 154 GB/s is the most any kernel streams on this GPU, so further gains must move fewer bytes (16-bit features, fused rounds, CUDA graphs).
- A40, initial kernel vs scalar CPU: 45x at k = 2,000 (0.86 s vs 38.3 s). **The A40 run of the optimised kernel (`bench_v2`) has not been confirmed back from CARC**; the optimised-kernel comparison is laptop-only unless it is found.
- Official-split 20% scale (N = 128,592, k = 25,718), laptop: CUDA v2 139.9 s vs optimised CPU 605.6 s = **4.3x**, identical picks (`bench_local/official_scale_log.txt`). Building that order on an A40 took about 35 s (to be confirmed from `slurm/logs/order_15107638.out`).
- All five implementations pick identical centres at every tested N, k and block size; edge cases (k = N, duplicates, N = 1) pass. Nsight Compute counters were blocked (`ERR_NVGPUCTRPERM`), so the breakdown rests on CUDA-event timers.
- A second kernel for a dissimilar-half selector (score each pair by \|\|a-b\|\|, keep the top half within each source, sample randomly) was also written and benchmarked: 10-27x faster than one CPU thread with the data resident, slower than CPU end to end because of the copy. It is not part of the final accuracy analysis.

### 4.2 CUDA embedding forward (MiniLM-L6)

Profiling PyTorch showed the transformer forward is **95%** of the embedding stage. The hand-written forward (`cembed/minilm.cu`, `minilm2.cu`) uses:
- **Length-sorted padded batches:** padding falls from 63.9% to 0.46% of tokens.
- cuBLAS for the linear layers (fused QKV GEMM) plus custom kernels for embed+LayerNorm, bias+residual+LayerNorm, bias+exact-erf GELU and pool+normalise.
- **v1 attention** (five kernels, [S,S] score matrix in memory) vs **v2 fused attention** (one thread per query row, K/V tiles in shared memory, online softmax, biases added on load).
- Optional **TF32** through cublasSetMathMode.

A40, 20,000 pairs (60,000 texts), wall seconds, same inputs, sorted batches and timing boundaries in one job:

| | fp32 b64 | fp32 b256 | TF32 b64 | TF32 b256 | fp16 b64 | fp16 b256 |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch / HF | 8.91 | 7.96 | 5.99 | 4.99 | 4.07 | **2.45** |
| CUDA v1 (unfused) | 8.12 | 7.75 | 5.29 | 5.00 | n/a | n/a |
| CUDA v2 (fused) | 6.52 | not run | **3.96** | **3.65** | n/a | n/a |

- v2 vs PyTorch, same precision: 1.37x (fp32 b64), 1.51x (TF32 b64), 1.37x (TF32 b256). PyTorch fp16 b256 is 1.5x faster than our best. Fusion: 1.34x (TF32). After fusion, GEMMs are 54% of the time and LayerNorm/GELU 23%.
- Accuracy vs PyTorch (first 4,000 pairs): fp32 cosine 0.9999998 (max diff 3.7e-7); TF32 cosine 0.999999 (max diff 2.8e-4). K-center picks kept (k = 400): fp32 1.000; TF32 v1 b64 1.000 / b256 0.935; TF32 v2 1.000 / 1.000. Greedy selection flips on near-ties, so this is one test, not a guarantee.
- Tokenising 60,000 texts: Python 4.02 s, C++ WordPiece 1.77 s (1 thread) / 0.77 s (8 threads, laptop CPU). All 170k pairs would embed in about 31 s at 3.65 s per 20k (extrapolated).

### 4.3 Reward model: profile and CUDA forward

PyTorch training step on an A40 (32 pairs, micro-batches of 8, unsorted):

| Config | Step | Forward | Backward | AdamW | Eval pairs/s | 20% epoch (train + eval) |
|---|---:|---:|---:|---:|---:|---:|
| fp32, dropout on | 0.310 s | 0.102 | 0.198 | 0.010 | 314 | 249 s + 78 s |
| TF32, dropout on | 0.188 s | 0.056 | 0.122 | 0.010 | 619 | 151 s + 40 s |
| TF32, dropout off | 0.182 s | 0.054 | 0.118 | 0.010 | 618 | 146 s + 40 s |

Backward is about twice the forward; the optimiser is 3-5%; evaluation is 21-24% of an epoch; 46% of training tokens are padding. Dropout does not change speed.

**What was parallelised:** a CUDA forward for DistilBERT (`cembed/distil.cu`: hidden 768, head dim 64, CLS pooling, fused attention), checked against PyTorch (fp32 max score difference 8.8e-7, 100% margin-sign agreement on 16,028 pairs; TF32 flips 0.12% of winners). L40S, 16,028 val pairs, pairs/s: PyTorch sorted fp32 908, TF32 1,834 (b64) / 1,613 (b256), current unsorted path 548 / 1,184; ours fp32 854, TF32 1,921 / 1,885. Laptop (no tensor cores): ours 42 vs sorted PyTorch 47 pairs/s, because GEMMs are 90.5% of the time there.

**What was not built:** the CUDA backward pass, fused AdamW and training loop. The backward needs a hand-written gradient for every operation (embedding scatter-add, LayerNorm, GELU, attention with softmax backward, and two GEMMs per linear layer), each verified against PyTorch gradients, plus saved activations and a training loop with early stopping. With the cluster queue saturated, that was not achievable with correct validation before the deadline, and the forward-only result (a tie with sorted PyTorch on equal footing) did not suggest a large win to chase. Dropout-off accuracy was checked at 5% (54.43 ± 0.59 vs 54.89 ± 0.15 with dropout, within noise) to license the CUDA version.

## 5. Application work: does selection help? (H2)

### 5.1 Official split, clean pool (final results)

Source-matched random copies k-center's per-source counts, so a different source mix cannot pose as selection quality. Official test accuracy (%), epoch chosen by validation:

| Budget | Pairs | Source-matched random (3 seeds) | K-center (1 seed) | Gap |
|---|---:|---:|---:|---:|
| 5% | 6,430 | 54.89 ± 0.15 | 54.55 | -0.34 |
| 10% | 12,859 | 56.72 ± 0.72 | 55.35 | -1.37 |
| 20% | 25,718 | 57.84 ± 0.52 | 57.59 | -0.25 |

References (single seed): 2,000 random pairs 54.9, 20,000 random pairs 57.5, all training pairs 61.4. K-center is below every random seed at 5% and 10%. The best validation epoch is 2 in 11 of 12 runs (epoch 4 is about 1 point lower): more epochs overfit. The per-run JSON files of this grid were lost to a bug (since fixed); accuracies come from the logs (`results3_select/logs`, parsed by `src/parse_select_logs.py`).

### 5.2 Pilot (own re-split, 2,000 of 20,000 pairs, 5 seeds)

K-center 53.03 ± 0.63 vs source-matched random 54.46 ± 0.37: **-1.42 [-2.66, -0.19], 0 of 5 seeds**; full 20k pool 58.27 ± 0.47. At 13,569 of 135,694 pairs (one seed): k-center 55.65 vs random 57.75 (-2.10); its loss is almost entirely on harmless pairs (47.56 vs 54.49).

### 5.3 Frozen-head sweeps (logistic regression on MiniLM vectors, 10 seeds, k = 2,000)

K-center (plain) 51.89 ± 0.44 vs source-matched random 53.21 ± 0.80 (-1.32 [-1.99, -0.65]). Across 5 independent 20k pools k-center was below random in all 5. None of these rescued it: k-means centres, proportional/tempered sampling, stratified k-center, BGE-small encoder, PCA to 64 dimensions, per-part normalisation, six different k-center start points (all below random's lowest seed). **Interpretation (hypothesis, not a tested mechanism):** farthest-first spreads over unusual and noisy pairs and under-selects harmless pairs.

## 6. Hypothesis scorecard

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: CUDA k-center faster than an optimised CPU, same picks | **Supported (laptop)**; A40 optimised-kernel run not confirmed. The initial kernel alone did not satisfy it (0.77x). | 4.9x at N = 20k, 3.9x at N = 135,694; identical picks |
| H1 extended: embedding and reward-model stages parallelised | **Partly.** Embedding forward done (1.37-1.51x PyTorch at equal precision; slower than PyTorch fp16). Reward-model scoring forward done (ties sorted PyTorch). Backward and training step not built. | Sections 4.2-4.3 |
| H2: selection matches or beats random | **Not supported for k-center** | -0.25 to -1.37 on the official split (3 vs 1 seeds); -1.42 (0/5 seeds) in the pilot |

## 7. Open items, stale items, and caveats

### 7.1 Open
1. Find the A40 `bench_v2` output on CARC (see `EXPERIMENTS.md`, B) or state the optimised comparison as laptop-only.
2. K-center has one seed per budget; more seeds at 10% and budgets above 20% are not run.
3. Scalar-CPU time at full scale not measured; Nsight counters unavailable.
4. fp16 path, CPU/GPU overlap of tokenisation, reward-model backward and training step not built.
5. MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` is now pinned in `src/embed.py` and `cembed/export_weights.py`; DistilBERT is pinned in `src/reward.py`. bge-small is not pinned.

### 7.2 Housekeeping
- `TEAM_SUMMARY.md`, `PROGRESS.md`, `data/NOTES.md` are Phase 1 records (pilot at N = 20,000, one seed, "CUDA next phase"); archive them.
- `deck/` has three versions: keep `_FINAL`, delete the rest. Local `*.tgz` bundles were cleaned; `official_bundle.tgz` remains.
- Git: `Documents/diverse` sits inside a git repo rooted at `Documents` (a meal-planner app). The project's repo is `github.com/Katherine-Deborah/cuda-diversity-selection`; push from a clean clone, not from here.
- Dissimilar-half accuracy results exist (pilot and frozen-head sweeps, `results2/`, `results_fast/`) but are outside the final report's scope; one number is unreconciled (deck +1.03 vs files +1.73) and is not used.

### 7.3 Caveats to state
- Laptop, A40 and L40S timings are not comparable with each other; every table says which machine produced it. The laptop GPU throttles on battery (300 vs 1,750 MHz); timings used plugged-in runs.
- Training is seeded but not deterministic; model revisions were not all pinned during the earlier runs.
- Absolute accuracies (55-62%) are low because HH-RLHF labels are noisy and DistilBERT is small; not comparable to published 7B-parameter reward models.
- Embedding and reward-model timings are single runs; differences under about 5% are noise.

## 8. Where things live

| What | Where |
|---|---|
| Final report | `report/EE451_Final_Report_v3.docx` (built by `report/build_report.py`, figures by `report/make_figs.py`) |
| Pipeline code | `src/` (parse, embed, features, normalize, kcenter, reward, exp_select, profile_train) |
| k-center kernels | `bench_local/kcenter_cuda.cu`, `kcenter_cuda_v2.cu`, `kcenter_cpu.cpp`, `kcenter_cpu_opt.cpp` |
| CUDA forward passes | `cembed/minilm.cu`, `minilm2.cu` (MiniLM), `distil.cu` (DistilBERT), `export_*.py`, `compare*.py` |
| Slurm jobs | `slurm/` (`select.sbatch`, `order.sbatch`, `cembed.sbatch`, `baseline.sbatch`, `fused.sbatch`, `distil.sbatch`, `profile_train.sbatch`, `nodrop.sbatch`) |
| Results | `results3_select/` (official split grid), `results_cembed/`, `results_rm/`, `bench_local/`, `a40res/` |
| Public repo | github.com/Katherine-Deborah/cuda-diversity-selection |
