"""Compare CUDA MiniLM outputs from several runs against the PyTorch golden embeddings, and check that k-center picks survive the precision change.
Usage: python cembed/compare.py   (reads cembed/out/<tag>_{P,A,B}.emb for every tag found; golden = cembed/data/golden_4000.npz, first 4000 pairs)
For each tag: min cosine / max abs diff vs golden, and the overlap of k-center picks (k = 10% of 4000) made from its features vs from the golden features."""
import glob, os, sys, numpy as np
sys.path.insert(0, "src")
from normalize import feat_final
from kcenter import kcenter
NP = 4000; G = np.load("cembed/data/golden_4000.npz"); gold = {k: G[k][:NP] for k in "PAB"}
pick = lambda E: set(kcenter(feat_final(E["P"], E["A"], E["B"]), NP // 10))
base = pick(gold); tags = sorted({os.path.basename(f).rsplit("_", 1)[0] for f in glob.glob("cembed/out/*_P.emb")}); res = {}
print(f"{'run':22} {'min cos':>10} {'max |diff|':>11} {'k-center picks kept':>20}")
for t in tags:
    E = {k: np.fromfile(f"cembed/out/{t}_{k}.emb", np.float32).reshape(-1, 384)[:NP] for k in "PAB"}
    cos = min(float((E[k] * gold[k]).sum(1).min()) for k in "PAB"); md = max(float(np.abs(E[k] - gold[k]).max()) for k in "PAB")
    keep = len(pick(E) & base) / len(base); res[t] = dict(min_cos=cos, max_abs_diff=md, picks_kept=keep)
    print(f"{t:22} {cos:10.7f} {md:11.2e} {keep:20.3f}")
import json; json.dump(res, open("cembed/out/compare.json", "w"), indent=1)
