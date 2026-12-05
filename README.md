# CUDA-accelerated data selection and reward-model pipeline for HH-RLHF (EE 451)

Katherine Deborah Godwin Gnanaraj, Surpreet Kaur, Mohan Kumar Gunasekaran.

Start here: `report/EE451_Final_Report_v3.docx` (final report), `REPORT.md` (working record of results), `EXPERIMENTS.md` (every experiment and its status, so nothing is rerun by accident).

| Folder | What it holds |
|---|---|
| `src/`, `tests/` | Pipeline code: parse, embed, features, k-center, reward model, experiment runners (`exp_select.py` is the official-split runner, `profile_train.py` the training-step profile) |
| `cpipe/` | C++ parsing/splitting and WordPiece tokenizer (sources and vocab; raw data and outputs are not included) |
| `bench_local/` | CUDA and CPU k-center kernels (scalar, AVX2+OpenMP, CUDA v1/v2), builds, timing scripts and logs |
| `cembed/` | CUDA forward passes: `minilm.cu` (v1), `minilm2.cu` (fused attention), `distil.cu` (DistilBERT reward model); weight export, comparison and PyTorch baseline scripts |
| `slurm/` | CARC job scripts (`select.sbatch`, `order.sbatch`, `cembed.sbatch`, `baseline.sbatch`, `fused.sbatch`, `distil.sbatch`, `profile_train.sbatch`, `nodrop.sbatch`, ...) |
| `report/` | `build_report.py` and `make_figs.py` build the report and its figures; the final `.docx` and a PDF preview |
| `results_cembed/`, `results_rm/`, `results3_select/`, `a40res/`, `results3/` | Logs and small results behind the report (embedding benchmarks, reward-model profile and DistilBERT CUDA forward, official-split accuracy grid, A40 k-center benchmark) |

Not in this repo (regenerable or too large): HH-RLHF data and splits, embeddings, model weights (`cembed/minilm_weights.bin`, `cembed/distil_weights.bin`, `cembed/hf_minilm/`), compiled binaries, job bundles. Regenerate weights with `cembed/export_weights.py` and `cembed/export_distil.py`.

Reproduce the main results (CARC, A40): `bash slurm/submit_select.sh` (official-split grid), `sbatch slurm/cembed.sbatch`, `sbatch slurm/baseline.sbatch`, `sbatch slurm/fused.sbatch`, `sbatch slurm/distil.sbatch`, `sbatch slurm/profile_train.sbatch`. The job scripts name the allocation account in an `#SBATCH --account` line; change it to yours.
