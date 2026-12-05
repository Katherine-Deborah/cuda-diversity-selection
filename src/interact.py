"""Prompt-interaction check on cached MiniLM embeddings: head on D=A-B  vs  [D, s*P*D] (P=context, elementwise; s=sqrt(384) fixed a priori so both blocks have similar scale).
Flip augmentation (D,-D) stays consistent because P*(-D) = -(P*D). Reports val acc (all 16,776 pairs, ties 0.5): full pool 20k, all 135,694 train, and source-matched random k=2000 (30 paired seeds)."""
import json, numpy as np
from sklearn.linear_model import LogisticRegression
from quota import source_random
z, v, t = np.load("data2/emb_minilm_pool.npz"), np.load("data2/emb_minilm_val.npz"), np.load("data2/emb_minilm_train.npz")
S = 384 ** .5; rep = {"D": lambda P, D: D, "D+PD": lambda P, D: np.hstack([D, S * P * D])}
ids = json.load(open("data2/pool_ids.json")); sub = {}
for l in open("data2/pool.jsonl", encoding="utf-8"): x = json.loads(l); sub[x["id"]] = x["subset"]
SUB = np.array([sub[i] for i in ids]); Pp, Dp = z["P"], z["A"] - z["B"]; Dv0, Pv = v["A"] - v["B"], v["P"]
def acc(name, P, D, C):
    X = rep[name](P, D); X = np.vstack([X, -X]); y = np.r_[np.ones(len(D)), np.zeros(len(D))]
    w = LogisticRegression(C=C, fit_intercept=False, max_iter=500).fit(X, y).coef_[0]; s = rep[name](Pv, Dv0) @ w; return float(((s > 0) + .5 * (s == 0)).mean())
for C in (1, 10):
    print(f"C={C}")
    print(f"  full pool 20k   D {acc('D', Pp, Dp, C)*100:.2f}   D+PD {acc('D+PD', Pp, Dp, C)*100:.2f}")
    print(f"  all train 135k  D {acc('D', t['P'], t['A'] - t['B'], C)*100:.2f}   D+PD {acc('D+PD', t['P'], t['A'] - t['B'], C)*100:.2f}", flush=True)
    r = {n: [] for n in rep}
    for s in range(30):
        ix = source_random(SUB, 2000, s)
        for n in rep: r[n].append(acc(n, Pp[ix], Dp[ix], C))
    d = (np.array(r["D+PD"]) - np.array(r["D"])) * 100; se = d.std(ddof=1) / 30 ** .5
    print(f"  random k=2000 x30  D {np.mean(r['D'])*100:.2f}   D+PD {np.mean(r['D+PD'])*100:.2f}   gap {d.mean():+.2f} [{d.mean()-2.05*se:+.2f},{d.mean()+2.05*se:+.2f}]", flush=True)
