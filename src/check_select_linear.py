"""Training-free-ish check: does k-center beat random for a linear preference model on frozen embeddings?
Select k=2000 from first 16,000 pool pairs; test on last 4,000. Writes data/check_select_linear.json"""
import sys, json, numpy as np; sys.path.insert(0, "src")
from sklearn.linear_model import LogisticRegression
from normalize import feat_final
from kcenter import kcenter
z = np.load("data/main_emb.npz"); P, A, B = z["P"], z["A"], z["B"]
rng = np.random.default_rng(0); s = rng.choice([-1, 1], len(P))[:, None]; D = (A - B) * s; y = (s[:, 0] > 0).astype(int)
F = feat_final(P, A, B); TR, TE = 16000, slice(16000, 20000)
acc = lambda ix: LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000).fit(D[ix], y[ix]).score(D[TE], y[TE])
out = {"random": [acc(np.random.default_rng(i).choice(TR, 2000, replace=False)) for i in range(20)], "kcenter": []}
for st in (0, 4000, 9000):
    out["kcenter"].append(acc(np.array(kcenter(F[:TR], 2000, start=st)))); print("kcenter start", st, out["kcenter"][-1], flush=True)
r = np.array(out["random"]); print("random mean %.4f sd %.4f min %.4f max %.4f" % (r.mean(), r.std(), r.min(), r.max()))
json.dump(out, open("data/check_select_linear.json", "w"))
