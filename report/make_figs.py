"""Figures for the EE451 report. Run: python report/make_figs.py  -> report/figs/*.png. All numbers are copied from the logs named in the report (see build_report.py captions)."""
import os, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patches as pa, numpy as np
os.makedirs("report/figs", exist_ok=True)
C = dict(blue="#2b6cb0", orange="#dd6b20", green="#2f855a", gray="#718096", red="#c53030", light="#cbd5e0", purple="#6b46c1")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "axes.titlesize": 8.5, "axes.titleweight": "bold"})

# ---- Fig 1: pipeline with parallelisation status
fig, ax = plt.subplots(figsize=(7.2, 1.9)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 26)
st = [("1 Parse +\nsplit", "C++ (CPU)", C["light"]), ("2 Tokenize", "C++ WordPiece\n(CPU, 8 threads)", C["light"]), ("3 Embed\n(MiniLM)", "CUDA forward\n(this work)", C["blue"]),
      ("4 Features\n+ norm.", "CPU/NumPy", C["light"]), ("5 Select\n(k-center)", "CUDA kernel\n(this work)", C["blue"]), ("6 Train\nDistilBERT", "profiled;\nbackward TODO", C["orange"]),
      ("7 Evaluate\n(val, test)", "CUDA forward\n(DistilBERT)", C["orange"])]
w = 12.0; gap = 2.0
for i, (t, s, c) in enumerate(st):
    x = 1 + i * (w + gap); ax.add_patch(pa.FancyBboxPatch((x, 9), w, 14, boxstyle="round,pad=0.2,rounding_size=1", fc=c, ec="none"))
    tc = "white" if c in (C["blue"], C["orange"]) else "black"; ax.text(x + w / 2, 16, t, ha="center", va="center", color=tc, fontsize=6.8, fontweight="bold")
    ax.text(x + w / 2, 4.3, s, ha="center", va="center", fontsize=6)
    if i < len(st) - 1: ax.annotate("", xy=(x + w + gap - 0.2, 16), xytext=(x + w + 0.3, 16), arrowprops=dict(arrowstyle="->", color=C["gray"]))
for c, t, x in [(C["blue"], "GPU stage, done", 2), (C["orange"], "GPU stage, in progress", 28), (C["light"], "CPU / not parallelised", 58)]:
    ax.add_patch(pa.Rectangle((x, 24.2), 2, 1.6, fc=c, ec="none")); ax.text(x + 3, 25, t, va="center", fontsize=6.5)
fig.savefig("report/figs/fig1_pipeline.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig 2: k-center speed (laptop) and per-round throughput
N = [2000, 5000, 10000, 15000, 20000]; sc = [17, 26, 27, 24, 28]; op = [1.8, 3.9, 4.5, 4.2, 4.9]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
a.plot(N, sc, "o-", color=C["blue"], label="CUDA v2 vs scalar CPU"); a.plot(N, op, "s-", color=C["orange"], label="CUDA v2 vs optimized CPU (AVX2+OpenMP)")
a.axhline(1, color=C["gray"], lw=0.8, ls="--"); a.set_xlabel("N points (k = 10% of N)"); a.set_ylabel("speedup (x)"); a.set_title("(a) k-center speedup, laptop GTX 1650 Ti"); a.legend(frameon=False, fontsize=6.5)
for x, y in zip(N, sc): a.text(x, y + 1.2, f"{y}x", ha="center", fontsize=6)
for x, y in zip(N, op): a.text(x, y + 1.2, f"{y}x", ha="center", fontsize=6)
lab = ["v1\n256 thr", "v1\n32 thr", "v2\n256 thr", "v2\n32 thr"]; gb = [23, 44, 138, 154]
b.bar(lab, gb, color=[C["light"], C["light"], C["blue"], C["blue"]]); [b.text(i, v + 3, str(v), ha="center", fontsize=7) for i, v in enumerate(gb)]
b.set_ylabel("memory throughput (GB/s)"); b.set_title("(b) one round, N = 20,000: coalescing fixes it"); fig.tight_layout(); fig.savefig("report/figs/fig2_kcenter.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig 3: embedding, 20k pairs = 60k texts, A40, wall seconds
fig, ax = plt.subplots(figsize=(7.2, 2.5)); groups = ["fp32", "TF32", "fp16"]
ser = [("PyTorch b64", [8.91, 5.99, 4.07], C["light"]), ("PyTorch b256", [7.96, 4.99, 2.45], C["gray"]), ("CUDA v1 b64", [8.12, 5.29, np.nan], "#90cdf4"), ("CUDA v2 (fused) b64", [6.52, 3.96, np.nan], C["blue"]), ("CUDA v2 (fused) b256", [np.nan, 3.65, np.nan], "#1a365d")]
wd = 0.16
for i, (n, v, c) in enumerate(ser):
    xs = np.arange(3) + (i - 2) * wd; ax.bar(xs, v, wd, label=n, color=c)
    for x, y in zip(xs, v):
        if not np.isnan(y): ax.text(x, y + 0.12, f"{y:.2f}", ha="center", fontsize=5.8)
ax.text(2 + 0.2, 0.5, "no fp16 path\nin our code", ha="center", fontsize=6.5, color=C["red"]); ax.set_xticks(range(3)); ax.set_xticklabels(groups)
ax.set_ylabel("seconds for 20,000 pairs (lower is better)"); ax.legend(frameon=False, ncol=5, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.16)); fig.tight_layout()
fig.savefig("report/figs/fig3_embed.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig 4: kernel breakdown TF32 b64 contexts (20k texts)
cats = ["linear-layer GEMMs", "attention (split+QK+softmax+PV+merge / fused)", "bias+residual+LayerNorm", "bias+GELU", "embed+pool"]
v1 = [0.31 + 0.13 + 0.35 + 0.29, 0.20 + 0.30 + 0.37 + 0.29 + 0.07, 0.20, 0.26, 0.02]; v2 = [0.31 + 0.13 + 0.36 + 0.30, 0.47, 0.20, 0.26, 0.02]
fig, ax = plt.subplots(figsize=(7.2, 2.1)); cols = [C["gray"], C["orange"], C["green"], C["purple"], C["light"]]
for r, (name, v) in enumerate([("unfused (v1)", v1), ("fused attention (v2)", v2)]):
    left = 0
    for c, x, k in zip(cols, v, cats):
        ax.barh(r, x, left=left, color=c, label=k if r == 0 else None)
        if x > 0.12: ax.text(left + x / 2, r, f"{x:.2f}", ha="center", va="center", color="white", fontsize=7)
        left += x
    ax.text(left + 0.03, r, f"{left:.2f} s", va="center", fontsize=7)
ax.set_yticks([0, 1]); ax.set_yticklabels(["unfused (v1)", "fused attention (v2)"]); ax.invert_yaxis(); ax.set_xlabel("GPU seconds, 20,000 context texts, TF32, batch 64, A40", labelpad=2); ax.set_xlim(0, 3.2)
ax.legend(frameon=False, ncol=3, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.42)); fig.tight_layout(); fig.savefig("report/figs/fig4_breakdown.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig 5: reward model profile (PyTorch, A40)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.2))
for i, (n, f, bw, o) in enumerate([("fp32", 0.102, 0.198, 0.010), ("TF32", 0.056, 0.122, 0.010)]):
    a.bar(i, f, color=C["blue"], label="forward" if i == 0 else None); a.bar(i, bw, bottom=f, color=C["orange"], label="backward" if i == 0 else None); a.bar(i, o, bottom=f + bw, color=C["green"], label="AdamW" if i == 0 else None)
    a.text(i, f + bw + o + 0.008, f"{f + bw + o:.3f} s", ha="center", fontsize=7)
a.set_xticks([0, 1]); a.set_xticklabels(["fp32", "TF32"]); a.set_ylabel("seconds per step (32 pairs)"); a.set_title("(a) PyTorch training step, A40"); a.legend(frameon=False, fontsize=6.5)
for i, (n, tr, ev) in enumerate([("fp32", 249, 78), ("TF32", 151, 40)]):
    b.bar(i, tr, color=C["blue"], label="train (25,718 pairs)" if i == 0 else None); b.bar(i, ev, bottom=tr, color=C["purple"], label="evaluate val+test (24,580 pairs)" if i == 0 else None)
    b.text(i, tr + ev + 5, f"{tr + ev} s", ha="center", fontsize=7)
b.set_xticks([0, 1]); b.set_xticklabels(["fp32", "TF32"]); b.set_ylim(0, 420); b.set_ylabel("seconds per epoch (20% budget)"); b.set_title("(b) projected epoch: evaluation is 21-24%"); b.legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig("report/figs/fig5_reward.png", bbox_inches="tight"); plt.close(fig)

# ---- Fig 6: accuracy vs budget, official split
fig, ax = plt.subplots(figsize=(3.6, 2.3)); P = [5, 10, 20]; r = [54.89, 56.72, 57.84]; rs = [0.15, 0.72, 0.52]; k = [54.55, 55.35, 57.59]
ax.errorbar(P, r, yerr=rs, fmt="o-", color=C["blue"], capsize=3, label="source-matched random (3 seeds, ±sd)"); ax.plot(P, k, "s--", color=C["orange"], label="k-center (1 seed)")
ax.set_xticks(P); ax.set_xticklabels(["5%\n6,430", "10%\n12,859", "20%\n25,718"]); ax.set_ylabel("official test accuracy (%)"); ax.set_xlabel("budget (share of 128,592 clean pairs)"); ax.legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig("report/figs/fig6_accuracy.png", bbox_inches="tight"); plt.close(fig)
print("figures written")
