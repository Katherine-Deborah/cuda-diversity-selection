import json, glob, numpy as np
from sklearn.linear_model import LogisticRegression
tz, vz = np.load("../data2/emb_minilm_train.npz"), np.load("../data2/emb_minilm_val.npz")
D = tz["A"] - tz["B"]; Dv = vz["A"] - vz["B"]
def acc(sel):
    X = np.vstack([D[sel], -D[sel]]); y = np.r_[np.ones(len(sel)), np.zeros(len(sel))]
    w = LogisticRegression(C=1.0, fit_intercept=False, max_iter=300).fit(X, y).coef_[0]; s = Dv @ w
    return float(((s > 0) + 0.5 * (s == 0)).mean()) * 100
files = ["full_cuda_out.txt"] + [f"full_cuda_start{s}.txt" for s in range(1, 6)]
a = []
for f in files:
    sel = [int(i) for i in open(f).read().split("Selected indices:")[1].split()]; assert len(sel) == len(set(sel)) == 13569
    a.append(acc(sel)); print(f, round(a[-1], 2), flush=True)
a = np.array(a); r = np.array(json.load(open("../results_fast/pools_minilm_srcmatched.json"))["full_k13569"]["random"]) * 100
print(f"k-center 6 starts: mean {a.mean():.2f} sd {a.std(ddof=1):.2f} min {a.min():.2f} max {a.max():.2f}")
print(f"random (10 seeds): mean {r.mean():.2f} sd {r.std(ddof=1):.2f} min {r.min():.2f} max {r.max():.2f}")
d = a.mean() - r.mean(); se = np.sqrt(a.var(ddof=1) / len(a) + r.var(ddof=1) / len(r)); print(f"gap {d:+.2f} (approx 95% CI +/- {2.2 * se:.2f}); every start below random min: {a.max() < r.min()}")
