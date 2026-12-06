"""Builds report/EE451_Final_Report.docx (figures from report/figs, made by make_figs.py). Run: python report/make_figs.py && python report/build_report.py
Yellow [[TODO: ...]] markers are things still to finish. Markup in text: **bold**, [[TODO: ...]] (highlighted)."""
import re
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_COLOR_INDEX, WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

d = Document(); sec = d.sections[0]
sec.left_margin = sec.right_margin = Inches(0.8); sec.top_margin = Inches(0.7); sec.bottom_margin = Inches(0.7)
st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10); st.paragraph_format.space_after = Pt(4); st.paragraph_format.space_before = Pt(0)
for n, sz in (("Heading 1", 13), ("Heading 2", 11)):
    h = d.styles[n]; h.font.name = "Calibri"; h.font.size = Pt(sz); h.font.bold = True; h.font.color.rgb = RGBColor(0x1a, 0x36, 0x5d)
    h.paragraph_format.space_before = Pt(8 if n == "Heading 1" else 6); h.paragraph_format.space_after = Pt(3); h.paragraph_format.keep_with_next = True

import os
NOA40 = os.environ.get("A40") == "none"   # A40=none python report/build_report.py -> wording for submitting without the DistilBERT tensor-core run
SUBS = [("Whether TF32 tensor cores change this is the A40 question (job queued).", "Whether TF32 tensor cores change this could not be tested: the cluster queue did not start our A40/A100 job before the deadline, so the tensor-core comparison for the DistilBERT forward is untested."),
        ("[[TODO: A40 job distil.sbatch (queued)]]", "not run (queue)"), ("[[TODO: same job]]", "not run (queue)"),
        ("**done and checked against PyTorch; laptop timing in Table 6, A40 timing pending**", "**done and checked against PyTorch; timed on the laptop only (Table 6)**"),
        ("Laptop rows measured; A40 rows pending (job queued).", "Laptop rows measured; A40 rows not obtained because the cluster queue did not start the job in time.")]
def runs(p, text, size=None, italic=False):
    if NOA40:
        for a, b in SUBS: text = text.replace(a, b)
    for tok in re.split(r"(\[\[.*?\]\]|\*\*.*?\*\*)", text):
        if not tok: continue
        if tok.startswith("[["): r = p.add_run("[" + tok[2:-2] + "]"); r.font.highlight_color = WD_COLOR_INDEX.YELLOW; r.bold = True
        elif tok.startswith("**"): r = p.add_run(tok[2:-2]); r.bold = True
        else: r = p.add_run(tok)
        if size: r.font.size = Pt(size)
        if italic: r.italic = True
def P(text, **kw):
    p = d.add_paragraph(); runs(p, text, **kw); return p
def B(text):
    p = d.add_paragraph(style="List Bullet"); runs(p, text); p.paragraph_format.space_after = Pt(1); return p
def H1(t): d.add_heading(t, 1)
def H2(t): d.add_heading(t, 2)
def cap(t):
    p = d.add_paragraph(); runs(p, t, size=8.5, italic=True); p.paragraph_format.space_after = Pt(6); return p
def fig(path, width, caption):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(path, width=Inches(width)); p.paragraph_format.space_after = Pt(1); p.paragraph_format.keep_with_next = True; cap(caption)
def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color); tcPr.append(sh)
def table(rows, widths=None, caption=None, size=8.5):
    t = d.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = ""; p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); runs(p, str(v), size=size)
            if i == 0:
                shade(c, "D9E2EC")
                for r in p.runs: r.bold = True
            if widths: c.width = Inches(widths[j])
    if caption: cap(caption)
    else: d.add_paragraph().paragraph_format.space_after = Pt(2)
    return t

# ------------------------------------------------------------------ title
p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run("EE 451 Final Project Report"); r.font.size = Pt(11); r.bold = True
p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run("CUDA-Accelerated Data Selection and Reward-Model Pipeline for Preference Data"); r.font.size = Pt(16); r.bold = True
p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; runs(p, "Katherine Deborah Godwin Gnanaraj, Surpreet Kaur, Mohan Kumar Gunasekaran · University of Southern California · December 2026", size=9.5)
p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; runs(p, "Code: github.com/Katherine-Deborah/cuda-diversity-selection", size=9)

P("**Abstract.** Reward models for RLHF are trained on human preference pairs. We ask two questions: can a small, diverse subset chosen by greedy k-center selection replace a larger random sample, and how much of the pipeline that produces and uses the subset can be parallelised on a GPU? "
  "We implemented in C/CUDA (i) the k-center selection kernel, (ii) a fused-attention MiniLM forward pass for embedding, and (iii) a DistilBERT reward-model forward pass for evaluation, and we profiled the reward-model training step. "
  "On an NVIDIA A40 our embedding is 1.37-1.51x faster than PyTorch at equal precision (fp32, TF32) but slower than PyTorch fp16; the k-center kernel is 28x faster than a scalar CPU and 4.9x faster than an AVX2+OpenMP CPU with identical picks (laptop, N = 20,000); on an A40 it is 7.0x faster than a 16-thread CPU at N = 20,000 but only 1.0-1.4x at smaller N. "
  "The accuracy hypothesis gives a negative result: on the official HH-RLHF test split, k-center is at or below a source-matched random baseline at 5%, 10% and 20% budgets. "
  "Our DistilBERT scoring forward pass ties length-sorted PyTorch on an L40S (0.94-1.17x) and is 1.6x faster than the current scoring path; the reward-model backward pass and training step are profiled but not parallelised. [[TODO: final read of the abstract]]")

# ------------------------------------------------------------------ 1
H1("1. Background and problem definition")
P("A reward model scores a reply to a prompt so that preferred replies score higher. It is trained on preference pairs (prompt, chosen reply, rejected reply) with the pairwise loss softplus(-(r_chosen - r_rejected)). "
  "Anthropic's HH-RLHF data [1] has about 160,800 training and 8,552 test pairs; its labels are noisy, and collecting and training on such data is expensive. This motivates **selecting** a smaller training subset. "
  "Greedy k-center (farthest-first) [3, 4] picks points that are far from everything already chosen, in the hope of covering the data's variety with few examples.")
P("**Computational challenges.** (1) Selection needs an embedding of three texts per pair (prompt, chosen, rejected): about 510,000 transformer forward passes for 170,000 pairs. "
  "(2) Greedy k-center costs N x k x D multiply-adds (2.1e12 at N = 135,694, k = 13,569, D = 1,152) and its k rounds form a dependent chain, each ending in a global argmax, so parallelism lives inside a round. "
  "(3) Training DistilBERT (66M parameters) needs a forward and backward pass per step and a full evaluation every epoch.")
P("**Objectives.** The professor asked us to parallelise the whole pipeline in C/CUDA, so the project has two parts. "
  "Systems: **H1**, a CUDA k-center is faster than an optimised CPU one with identical picks; extend the same treatment to the embedding stage and to the reward model. "
  "Application: **H2**, a k-center subset gives held-out accuracy at least as good as a random subset of the same size. We also report negative results and what limits each speedup.")
fig("report/figs/fig1_pipeline.png", 6.9, "Figure 1. The pipeline and which stages we parallelised. Blue: GPU stage, finished and benchmarked. Orange: in progress (see Section 5.3).")

# ------------------------------------------------------------------ 2
H1("2. Related work and baselines")
P("**Data selection.** Greedy k-center is a 2-approximation for the minimax-distance problem [3] and was used as a core-set method for active learning [4]. For aligning language models, recent work argues that a small, high-quality subset can match or beat a larger one [10, 11]; we test whether embedding diversity is the right notion of quality for preference pairs.")
P("**Efficient transformer inference.** The linear layers of a transformer map to dense matrix multiplication (cuBLAS [12]); the rest is memory-bound element-wise work. Fusing attention so that the score matrix never reaches memory and normalising softmax online [8, 9] is the standard way to cut that traffic; we apply the same idea with plain fp32 CUDA cores at head dimensions 32 and 64. "
  "TF32 tensor-core math is available on the Ampere A40.")
P("**Why these baselines.** A GPU kernel compared with a slow serial CPU looks better than it is (our first kernel beat a scalar CPU 4.4x but lost to an optimised CPU), so for k-center we compare against both a scalar CPU and an AVX2 + OpenMP CPU. "
  "For embedding the fair comparison is PyTorch/Hugging Face MiniLM at the same precision and the same batching, plus PyTorch fp16 as the strongest practical option. For accuracy, the fair baseline is **source-matched random**: random sampling that copies k-center's per-source counts, so a different mix of HH-RLHF sources cannot pose as selection quality.")

# ------------------------------------------------------------------ 3
H1("3. Methodology and implementation")
H2("3.1 Data, features and selection setup")
P("We use the official HH-RLHF split. After cleaning we have 144,772 train, 16,028 validation and 8,552 test pairs (the official test set, never used for any decision). 16,180 train rows share a prompt with the official test; we remove them, leaving a **clean pool of 128,592 pairs**. "
  "Budgets of 5/10/20% are 6,430/12,859/25,718 pairs. Each pair becomes one 1,152-d vector x = [p, (a+b)/2, |a-b|] (prompt, mean and absolute difference of the two reply embeddings), normalised to unit length. Swapping chosen and rejected leaves x unchanged, so selection is label-blind. "
  "K-center's order is nested (a prefix of the 20% order is the 5% selection), so one run serves all budgets.")
H2("3.2 CUDA k-center")
P("Each round updates every point's distance to its nearest chosen centre (squared Euclidean, computed as |x|^2 + |c|^2 - 2x.c in fp32) and then takes a global argmax. "
  "**v1** assigns one thread per point on row-major data, uses a block-tree argmax and merges block winners on the host. **v2** stores the matrix transposed so that neighbouring threads read neighbouring addresses (coalesced), masks chosen points with -1, and does the whole argmax on the GPU without per-round host copies. "
  "Scalar CPU (C++ -O3, one thread) and optimised CPU (AVX2 SIMD, 4 OpenMP threads, bit-identical sums) are the baselines.")
H2("3.3 CUDA embedding forward (MiniLM-L6)")
P("Profiling the PyTorch embedding stage showed the transformer forward pass is **95%** of the stage (tokenizing, padding, copies and pooling are the rest). Our forward pass is hand-written CUDA with cuBLAS for the matrix multiplies, built up in steps:")
B("**Length-sorted padded batches.** Sorting texts by length before batching cuts padding from **63.9% to 0.46%** of all tokens, so compute is spent on real tokens.")
B("**Fused QKV GEMM + cuBLAS.** One GEMM computes Q, K and V together; the four linear layers per block use cublasSgemm (row-major trick). Custom kernels do embed+LayerNorm, bias+residual+LayerNorm (one block per token), bias+exact-erf GELU and masked mean-pool + L2-normalise.")
B("**v1 attention** = split heads, batched GEMM for QK^T, masked warp softmax, batched GEMM for PV, merge heads: five kernels, with the [S,S] score matrix written to and read from memory.")
B("**v2 fused attention.** One thread owns one query row of one (batch, head); keys and values stream through shared memory in tiles of 64 and are combined with an online softmax (running max and sum). The q/k/v biases are added while loading, and the output goes straight to the merged layout. The score matrix is never stored; five kernels become one.")
B("**TF32** is switched on through cublasSetMathMode (affects only the GEMMs; attention stays fp32).")
H2("3.4 A second selection kernel")
P("For H1 we also wrote a second, much simpler selection kernel (score each pair by ||a - b||, keep the top half within each source, sample at random from it): one GPU pass. With the data already on the GPU it is 9.6x faster than one CPU thread on the laptop (0.74 vs 7.16 ms at N = 20,000) and 26.6x on the A40 (0.27 ms), but including the host-to-device copy it is slower than the CPU (laptop 23.1 ms). We do not use it in the accuracy analysis.")
H2("3.5 Reward model: profile first, then CUDA")
P("The reward model is DistilBERT (6 layers, hidden 768, 12 heads) with a linear head on the [CLS] token, trained with AdamW (lr 5e-5, effective batch 32), up to 10 epochs with early stopping on validation accuracy (patience 2), and scored on validation and test after every epoch. "
  "We profiled the PyTorch training step first (Section 5.3), which showed the backward pass is two thirds of the step, evaluation is 21-24% of an epoch, and 46% of training tokens are padding. Plan: (a) a CUDA forward pass for evaluation, reusing the fused kernels at hidden 768 and head dimension 64 with CLS pooling (**done, checked against PyTorch, timed on the laptop and an L40S in Table 6**); "
  "(b) a CUDA backward pass, fused AdamW and training loop, which we did **not** build: the backward needs a hand-written gradient for every operation (embedding scatter-add, LayerNorm, GELU, attention with softmax backward, two GEMMs per linear layer), each verified against PyTorch gradients, and a long-queued cluster left too little time to validate it before the deadline. "
  "Dropout is turned off in the CUDA version; we checked that this does not change accuracy beyond seed noise (Section 5.5).")

# ------------------------------------------------------------------ 4
H1("4. Experimental setup and correctness")
table([["", "Laptop", "CARC cluster node"], ["GPU", "GTX 1650 Ti Max-Q, 4 GB (sm_75, no tensor cores)", "NVIDIA A40, 48 GB (sm_86, TF32 tensor cores)"], ["CPU", "Intel i7-1165G7", "AMD EPYC 7313"],
       ["Software", "CUDA 12.6, MSVC, PyTorch 2.5.1", "CUDA 12.6.3, PyTorch 2.14.1 (cu126), Slurm (partition gpu)"], ["Used for", "k-center speed (v1, v2, CPU baselines), development", "embedding, reward-model profile, all training runs"]],
      widths=[0.9, 3.0, 3.0], caption="Table 1. Hardware. Every table and figure says which machine produced it. The DistilBERT scoring comparison (Table 6) ran on an NVIDIA L40S node (Ada, sm_89) because no A40 was free.")
P("**Workloads.** Embedding benchmark: the first 20,000 train pairs (60,000 texts, 3.7M tokens). K-center: N = 2,000 to 135,694 real MiniLM features with k = 10% of N, and N = 128,592, k = 25,718 for the official clean pool. "
  "Reward model: the official split above. **Metrics.** Speed is wall-clock time including padding, host-to-device and device-to-host copies, medians where repeated; accuracy is pairwise (chosen scored above rejected, ties 0.5) on the 8,552-pair official test set, with the training epoch chosen by validation accuracy only.")
P("**Fair comparison.** All embedding implementations get the same token ids, the same length-sorted batches and the same timing boundaries on the same A40 node, in one job. PyTorch timings exclude one warm-up batch; the CUDA timing includes its cold start, which slightly favours PyTorch.")
P("**Correctness validation.** (i) All k-center implementations pick identical centres at every tested N, k and block size, plus edge cases (k = N, duplicates, N = 1). "
  "(ii) Embeddings are compared with the PyTorch embeddings (cosine, max absolute difference) and, because selection is what matters, by the fraction of k-center picks preserved (k = 400 of 4,000 pairs). "
  "(iii) The DistilBERT forward is compared with PyTorch scores and margin signs. (iv) Training runs are seeded; the GPU is not in deterministic mode; the DistilBERT revision (12040acc...) is pinned in the code and the MiniLM revision (1110a243...) is now pinned too; the earlier embeddings were made from the revision cached on the laptop, which is that same snapshot.")

# ------------------------------------------------------------------ 5
H1("5. Performance evaluation and analysis")
H2("5.1 K-center selection kernel")
table([["N (k = 10%)", "Scalar CPU", "Opt. CPU", "CUDA v1 (256 thr)", "CUDA v2", "v2 vs scalar", "v2 vs opt. CPU"],
       ["2,000", "0.382 s", "0.040 s", "0.167 s", "0.0226 s", "17x", "1.8x"], ["10,000", "9.71 s", "1.60 s", "1.42 s", "0.359 s", "27x", "4.5x"], ["20,000", "39.4 s", "6.87 s", "8.94 s", "1.39 s", "28x", "4.9x"],
       ["135,694", "not measured", "338 s", "537 s", "86 s", "n/a", "3.9x"]], widths=[0.9, 0.9, 0.8, 1.2, 0.8, 0.9, 1.0], caption="Table 2. K-center selection, laptop GTX 1650 Ti, medians, identical picks in every row.")
table([["N (k = 10%)", "Scalar CPU", "Best opt. CPU (threads)", "CUDA v1", "CUDA v2 cold", "CUDA v2 warm", "v2 warm vs best CPU"],
       ["2,000", "0.364 s", "0.020 s (4)", "0.218 s", "0.188 s", "0.017 s", "1.2x"], ["10,000", "9.16 s", "0.144 s (16)", "0.396 s", "0.279 s", "0.112 s", "1.3x"],
       ["15,000", "20.7 s", "0.220 s (16)", "0.536 s", "0.390 s", "0.220 s", "1.0x"], ["20,000", "36.8 s", "2.49 s (16)", "0.780 s", "0.528 s", "0.356 s", "7.0x"]], widths=[0.9, 0.9, 1.1, 0.8, 0.9, 0.9, 1.0],
      caption="Table 2b. K-center on an A40 (EPYC 7313 host), medians of 5 runs, 256 threads per block; best CPU = fastest of 1, 2, 4, 8, 16 threads. All 320 runs picked identical indices to the scalar CPU. Cold includes CUDA context creation (about 0.17 s); warm excludes it.")
fig("report/figs/fig2_kcenter.png", 6.7, "Figure 2. (a) Speedup of the optimised kernel grows with N. (b) Why: one round streams 92 MB; v1 reached 23 GB/s because of strided reads, v2's coalesced reads reach 154 GB/s.")
P("**Analysis.** v1 beat the scalar CPU 4.4x but ran at **0.24x-0.77x of the optimised CPU**, so the baseline changed the conclusion. We first suspected host copies, but the profile showed the distance update is 98% of a round and the copies only 2%; the cause was uncoalesced reads. "
  "Transposing the layout made a round about 6x faster, and 154 GB/s is the most any of our kernels streams on this GPU, so further gains must move fewer bytes (16-bit features, fused rounds) rather than add threads. On the A40 the initial kernel is 45x the scalar CPU (0.86 s vs 38.3 s at N = 20,000, k = 2,000); "
  "at the official-split 20% scale (N = 128,592, k = 25,718) CUDA v2 takes 139.9 s against 605.6 s for the optimised CPU on the laptop (4.3x, identical picks), and building that order on an A40 took about 35 s.")
P("**A40 result (Table 2b, run by a teammate).** The warm v2 kernel is only 1.0-1.4x the best optimised CPU up to N = 15,000 and 7.0x at N = 20,000 (0.356 s against 2.49 s with 16 threads; 13x against 4 threads). "
  "The CPU's effective bandwidth falls from 472 GB/s at N = 15,000 to 74 GB/s at N = 20,000, which is consistent with the feature matrix (92 MB) no longer fitting in its cache; we did not test that explanation directly. "
  "The kernel streams 520 GB/s, 75% of the A40's 696 GB/s peak, and block size does not change the time, so it is memory-bound. The CPU baseline uses 16 threads on this node and 4 on the laptop, so the two speedups are not directly comparable. A separate run of the same kernels on a second A40 node (EPYC 7282 host, 3 runs per size, 2 at N = 20,000) reproduced the warm v2 times to within 3% (0.357 s at N = 20,000, 0.110 s at 10,000) with identical picks at every size.")

H2("5.2 Embedding forward pass (A40)")
table([["20,000 pairs (60,000 texts)", "fp32 b64", "fp32 b256", "TF32 b64", "TF32 b256", "fp16 b64", "fp16 b256"],
       ["PyTorch / Hugging Face", "8.91 s", "7.96 s", "5.99 s", "4.99 s", "4.07 s", "**2.45 s**"], ["CUDA v1 (unfused attention)", "8.12 s", "7.75 s", "5.29 s", "5.00 s", "n/a", "n/a"],
       ["CUDA v2 (fused attention)", "6.52 s", "not run", "**3.96 s**", "**3.65 s**", "n/a", "n/a"], ["v2 speedup vs PyTorch, same precision/batch", "1.37x", "n/a", "1.51x", "1.37x", "no fp16 path", "0.67x vs fp16"]],
      widths=[2.0, 0.75, 0.8, 0.75, 0.8, 0.8, 0.9], caption="Table 3. Embedding wall time on the A40 (lower is better); same inputs, sorted batches, timing from token lists to host embeddings.")
fig("report/figs/fig3_embed.png", 6.7, "Figure 3. Same data as Table 3. At equal precision our CUDA forward is faster; PyTorch fp16 at batch 256 is the fastest overall.")
fig("report/figs/fig4_breakdown.png", 6.7, "Figure 4. Per-kernel GPU time (TF32, batch 64, 20,000 context texts). Fusing five attention kernels into one cut them from 1.23 s to 0.47 s.")
table([["Precision / version", "min cosine vs PyTorch", "max abs diff", "k-center picks kept"], ["fp32 (v1, v2)", "0.9999998", "3.7e-7 / 3.2e-7", "1.000 / 1.000"], ["TF32 v1, batch 64 / 256", "0.9999989", "2.8e-4 / 2.7e-4", "1.000 / 0.935"], ["TF32 v2, batch 64 / 256", "0.9999990", "2.9e-4 / 2.8e-4", "1.000 / 1.000"]],
      widths=[2.2, 1.7, 1.5, 1.5], caption="Table 4. Accuracy of the CUDA embeddings against PyTorch (first 4,000 pairs; picks kept: k-center with k = 400).")
P("**Analysis.** (1) Sorting by length is the largest single lever and is free in PyTorch too, so we applied it to every implementation and compare equal-batching numbers; our results should not be read as 'CUDA beats the default PyTorch loop'. "
  "(2) Tensor cores (TF32) give 1.5x for both implementations. (3) Fusing attention gives another 1.34x (TF32) because it removes the score matrix traffic; after it the GEMMs are 54% of the time and the small element-wise kernels (LayerNorm, GELU) 23%. "
  "(4) PyTorch fp16 still wins by 1.5x at batch 256: we have no half-precision path, and half precision also halves the memory traffic of the element-wise kernels. "
  "(5) TF32 changes embeddings by up to 2.8e-4, which flipped 6.5% of k-center picks in one configuration (batch 256, v1) and none in the others: greedy selection is sensitive to near-ties, so this is noise, but it is one test on 4,000 pairs. "
  "(6) At 3.65 s per 20,000 pairs the embedding of all 170,000 pairs would take about 31 s (extrapolated); tokenisation now matters as much as the forward pass: Python tokenising takes 4.0 s per 20,000 pairs, our C++ WordPiece 1.8 s (1 thread) or 0.77 s (8 threads, laptop CPU).")

H2("5.3 Reward model: profile and CUDA forward")
table([["PyTorch, A40", "step (32 pairs)", "forward", "backward", "AdamW", "eval pairs/s", "20% epoch: train + eval"],
       ["fp32, dropout on", "0.310 s", "0.102", "0.198", "0.010", "314", "249 s + 78 s"], ["TF32, dropout on", "0.188 s", "0.056", "0.122", "0.010", "619", "151 s + 40 s"],
       ["TF32, dropout off", "0.182 s", "0.054", "0.118", "0.010", "618", "146 s + 40 s"]], widths=[1.3, 0.95, 0.7, 0.75, 0.65, 0.9, 1.5], caption="Table 5. Training-step profile (mean of 20 steps, micro-batches of 8 pairs, unsorted padding).")
fig("report/figs/fig5_reward.png", 6.7, "Figure 5. (a) Backward is two thirds of a training step; the optimizer is 3-5%. (b) Scoring validation and test every epoch is 21-24% of an epoch.")
P("**Analysis.** Backward costs twice the forward, so a CUDA training step lives or dies on the backward pass; a custom AdamW kernel could save at most the 3-5% in the optimizer. "
  "Dropout has no speed effect, so removing it costs nothing. 46% of training tokens are padding because pairs are batched unsorted; bucketing by length is a free speedup of up to about 1.9x on compute-bound steps (not measured for DistilBERT). "
  "Evaluation is forward-only and large, so it is the cheapest place for the CUDA forward pass. The DistilBERT forward (cembed/distil.cu) matches PyTorch on 2,048 validation pairs (max score difference 5.4e-7, 100% margin-sign agreement; laptop, fp32). "
  "On the laptop it is about **1.75x faster than the current scoring path** (42 vs 24 pairs/s) but **about 10% slower than PyTorch with the same length-sorted batching** (42 vs 47 pairs/s): almost all of the gain comes from sorting, not from our kernels. "
  "The per-kernel profile explains why: matrix multiplies are 90.5% of the time on this GPU and our fused attention only 7.1%, so kernel-level work cannot show up on a card without tensor cores and cuBLAS dominates both implementations. "
  "On an L40S with tensor cores the picture is a tie with a small edge: in fp32 our forward is 6% slower than length-sorted PyTorch (854 vs 908 pairs/s), in TF32 it is 5% faster at batch 64 and 17% faster at batch 256 (1,921 and 1,885 vs 1,834 and 1,613 pairs/s), and it is 1.6x faster than the current scoring path (1,921 vs 1,184 pairs/s in TF32). "
  "TF32 doubles our throughput (matrix multiplies reach 52 TFLOP/s versus 23 in fp32). In the TF32 profile the matrix multiplies are 59% of the time, fused attention 24.8% (2.07 s) and bias+GELU 10.9%, so attention at head dimension 64 is now the largest non-GEMM cost. "
  "TF32 also changes scores by up to 5.0e-4 (0.77% of the score spread) and flips the winner of 0.12% of pairs (about 19 of 16,028) versus PyTorch fp32, against 1e-6 for fp32; the head is untrained here, so this tests arithmetic, not accuracy. "
  "Honest summary: on equal footing our hand-written forward is competitive with PyTorch but not clearly faster; the gain over the current code comes from length-sorted batching and TF32.")
table([["Scoring pairs/s (higher is better)", "PyTorch", "CUDA forward (distil.cu)"], ["Laptop GTX 1650 Ti, fp32, 2,048 val pairs: current path (unsorted, batches of 16 pairs)", "24", "n/a"],
       ["Laptop, length-sorted batches of 64 sequences", "47", "42 (batch 256: 40)"], ["L40S, 16,028 val pairs, current path (first 2,048 pairs)", "548 fp32 / 1,184 TF32", "n/a"],
       ["L40S, length-sorted, fp32, batch 64", "908", "854 (0.94x)"], ["L40S, length-sorted, TF32, batch 64", "1,834", "**1,921 (1.05x)**"], ["L40S, length-sorted, TF32, batch 256", "1,613", "**1,885 (1.17x)**"],
       ["Full training step (forward + backward + AdamW)", "0.31 s fp32 / 0.19 s TF32 per step (A40)", "not built (Section 3.5)"]],
      widths=[3.5, 1.7, 2.0], caption="Table 6. Reward-model scoring, PyTorch vs our CUDA forward (same job, same GPU, same sorted batches). The cluster had no free A40, so this ran on an NVIDIA L40S (Ada, sm_89, CUDA 12.6.3); the earlier A40 profile in Table 5 is unaffected.")

H2("5.4 Where the time goes across the pipeline")
table([["Stage (workload)", "Baseline", "Ours", "Hardware"], ["Tokenise 60,000 texts", "4.02 s (Python)", "0.77 s (C++ 8 threads) / 1.77 s (1 thread)", "laptop CPU"], ["Embed 60,000 texts", "8.91 s (PyTorch fp32) / 5.99 s (TF32)", "3.65 s (CUDA v2 TF32)", "A40"],
       ["Features + normalise (20,000 pairs)", "0.20 s", "not parallelised", "laptop CPU"], ["K-center, N = 128,592, k = 25,718", "605.6 s (optimised CPU, 4 threads)", "139.9 s (CUDA v2, 4.3x), identical picks; about 35 s on an A40", "laptop / A40"],
       ["Train one epoch, 20% budget", "151-249 s (PyTorch)", "not parallelised (PyTorch)", "A40"], ["Evaluate val+test per epoch (24,580 pairs)", "40-78 s (A40, current path); 20.8 s (L40S, TF32)", "12.8 s (CUDA TF32, L40S)", "A40 / L40S"]], widths=[2.1, 2.0, 2.2, 0.9], caption="Table 7. Stage times; hardware differs by row and is stated.")

H2("5.5 Does selection help? (H2)")
table([["Budget (clean pool)", "Pairs", "Source-matched random (3 seeds)", "K-center (1 seed)", "Gap"], ["5%", "6,430", "54.89 +- 0.15", "54.55", "-0.34"], ["10%", "12,859", "56.72 +- 0.72", "55.35", "-1.37"], ["20%", "25,718", "57.84 +- 0.52", "57.59", "-0.25"]],
      widths=[1.4, 0.8, 2.1, 1.3, 0.8], caption="Table 8. Official test accuracy (%), epoch chosen by validation accuracy, up to 10 epochs, patience 2. For reference: 2,000 random pairs 54.9, 20,000 random pairs 57.5, all training pairs 61.4 (single seed).")
fig("report/figs/fig6_accuracy.png", 3.4, "Figure 6. K-center is at or below source-matched random at every budget, and below every random seed at 5% and 10%.")
P("**Result.** H2 is not supported: k-center is at or below the fair random baseline at all three budgets. The best validation epoch is epoch 2 in 11 of 12 runs, so more epochs overfit (epoch 4 is about one point lower). "
  "In the earlier pilot on our own re-split (2,000 of 20,000 pairs, 5 seeds) k-center lost by 1.42 points [-2.66, -0.19] and 0 of 5 seeds. "
  "Farthest-first spreads over unusual pairs and under-selects harmless pairs (the second part is an earlier observation we did not re-measure); the coverage check below tests the first part. "
  "**Dropout check:** random 5% with dropout off scores 54.43 +- 0.59 (3 seeds) versus 54.89 +- 0.15 with dropout on: 0.46 points lower, within noise (about 1.3 standard errors) but not proven equal. We did not repeat it at 10%: the check only matters for a CUDA training step without dropout, which we did not build.")

table([["Budget on the 20k pool", "Measure", "K-center", "Random (5 seeds, mean)", "K-center vs random"],
       ["5% (k = 1,000)", "max nearest-centre distance", "1.128", "1.269", "-11.2%"], ["", "mean distance", "0.986", "0.930", "+6.0%"], ["", "95th percentile", "1.102", "1.091", "+1.0%"], ["", "picks in sparsest 10% of pool", "70.3%", "about 10%", "7.0x"],
       ["10% (k = 2,000)", "max nearest-centre distance", "1.077", "1.241", "-13.3%"], ["", "mean distance", "0.895", "0.859", "+4.1%"], ["", "95th percentile", "1.058", "1.066", "-0.7%"], ["", "picks in sparsest 10% of pool", "56.0%", "about 10%", "5.6x"]],
      widths=[1.3, 2.0, 0.9, 1.4, 1.1], caption="Table 8b. Coverage and outlier check of the k-center picks on the 20,000-pair pool (distance from every pool point to its nearest selected point, in the unit-normalised 1,152-d feature space; 'sparsest' = points with the largest distance to their nearest neighbour in the pool).")
P("**Why k-center does not help (coverage check, 20k pool).** K-center does what it optimises: it cuts the worst-case distance to a selected point by 11-13%. But it makes the average point 4-6% farther from the selection than random does, and the 95th percentile is about the same. "
  "70% (k = 1,000) and 56% (k = 2,000) of its picks come from the sparsest 10% of the pool, 5.6-7x the random rate, while random subsets match the pool's distribution. So the budget goes to atypical points, not typical ones, which is consistent with k-center being no better than random on accuracy. "
  "Limits: this was measured on the 20,000-pair pool (k = 1,000 and 2,000), not on the 128,592-pair official pool; k-center is deterministic so it has one value per budget; and we did not test whether the atypical points are noisy labels.")

H2("5.6 Bottlenecks and trade-offs")
B("**K-center:** memory-bound; coalescing fixed the real bottleneck, not the suspected one.")
B("**Embedding:** matrix multiplies and attention traffic dominate; precision helps (TF32 1.5x), fp16 would help further but changes embeddings more and needs the picks check.")
B("**Reward model:** backward and padding dominate; evaluation is the cheap CUDA target.")
B("**Sensitivity:** greedy selection can flip picks on near-ties, so any speedup that changes numerics needs the picks-kept check.")

# ------------------------------------------------------------------ 6
H1("6. Conclusions and limitations")
P("**Findings.** (1) A coalesced CUDA k-center is 28x faster than a scalar CPU and 4.9x faster than an AVX2+OpenMP CPU with identical picks (laptop, N = 20,000); on an A40 it is 7.0x faster than a 16-thread CPU at N = 20,000 and only 1.0-1.4x at N up to 15,000. (2) A fused-attention MiniLM forward is 1.37-1.51x faster than PyTorch at the same precision on an A40, but PyTorch fp16 is 1.5x faster than our best. "
  "(3) In the reward-model step, backward and padding dominate and evaluation is the cheap CUDA target; our DistilBERT scoring forward ties length-sorted PyTorch (0.94-1.17x on an L40S) and is 1.6x faster than the current scoring path, with the gain coming mostly from sorting and TF32. "
  "(4) Selection by k-center does not help reward-model accuracy at 5-20% budgets; it is at or below the fair random baseline.")
P("**Limitations.** K-center has one seed per budget, so its gaps at 5% and 20% are within a random seed's spread; budgets above 20% and other k-center variants were not run on the official split. "
  "The per-run result files of the 12-run grid were lost to a bug and accuracies come from logs. Laptop, A40 and L40S numbers are not comparable with each other; the optimised-kernel comparison at the official 20% scale (N = 128,592) is laptop-only, and the A40 comparison covers N up to 20,000. "
  "Embedding and reward-model timings are single runs; differences under about 5% are noise. Absolute accuracies (55-62%) are low because HH-RLHF labels are noisy and DistilBERT is small, so they are not comparable with published results for 7B-parameter reward models. "
  "The fp16 path, CPU/GPU overlap of tokenisation and the reward-model backward pass and training step were not built, so the reward model is only partly parallelised (profile plus the scoring forward).")

# ------------------------------------------------------------------ 7
H1("7. Presentation feedback")
P("[[TODO: list the comments received during the presentation and, for each, where in this report it is addressed (new section/table) and what was added or revised.]]")

# ------------------------------------------------------------------ refs
H1("References")
for r in ["[1] Y. Bai et al., Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback, arXiv:2204.05862, 2022.",
          "[2] L. Ouyang et al., Training language models to follow instructions with human feedback, NeurIPS 2022.",
          "[3] T. F. Gonzalez, Clustering to minimize the maximum intercluster distance, Theoretical Computer Science 38, 1985.",
          "[4] O. Sener and S. Savarese, Active learning for convolutional neural networks: a core-set approach, ICLR 2018.",
          "[5] W. Wang et al., MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers, NeurIPS 2020.",
          "[6] V. Sanh et al., DistilBERT, a distilled version of BERT, arXiv:1910.01108, 2019.",
          "[7] N. Reimers and I. Gurevych, Sentence-BERT, EMNLP 2019 (the all-MiniLM-L6-v2 model is distributed with sentence-transformers).",
          "[8] M. Milakov and N. Gimelshein, Online normalizer calculation for softmax, arXiv:1805.02867, 2018.",
          "[9] T. Dao et al., FlashAttention: fast and memory-efficient exact attention with IO-awareness, NeurIPS 2022.",
          "[10] C. Zhou et al., LIMA: Less is more for alignment, NeurIPS 2023.",
          "[11] L. Chen et al., AlpaGasus: Training a better Alpaca with fewer data, arXiv:2307.08701, 2023.",
          "[12] NVIDIA, cuBLAS Library documentation (CUDA 12.6)."]:
    P(r, size=8.5).paragraph_format.space_after = Pt(1)

# ------------------------------------------------------------------ checklist
d.add_page_break(); H1("Completion checklist (delete this page before submitting)")
for t in ["DONE: DistilBERT CUDA forward vs PyTorch timed on an L40S (Table 6). Optional: re-run on an A40 if one frees up (the three queued jobs: cancel them or let them exit).",
          "Fill the two K-center cells of Table 7 from bench_local/official_scale_log.txt.",
          "DONE: A40 optimised-kernel comparison (Table 2b). Optional: add the full-scale A40 run (N = 128,592) when it finishes.",
          "Optional experiments: more k-center seeds at 10%, budgets above 20%.",
          "Fill Section 7 (presentation feedback); verify the references.",
          "Push the latest code (cembed/, slurm/, report/) to the GitHub repo and check the repo link; confirm the page count is 10 or fewer excluding references."]:
    B(t)
import os; OUT = os.environ.get("OUT", "report/EE451_Final_Report.docx"); d.save(OUT); print("saved", OUT)
