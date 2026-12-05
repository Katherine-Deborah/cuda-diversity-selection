"""Pool robustness: random vs dissim-half (subset mix kept) vs k-center, MiniLM, linear head, ALL val pairs, paired seeds.
random = SOURCE-MATCHED random. Part 1: 5 different random 20k pools, k=2000.  Part 2: the full train set (135,694) at k=2000 / 10% / 20%.  Usage: python src/harness_pools.py [--seeds 10]"""
import json, random, sys, time, numpy as np, torch
from sklearn.linear_model import LogisticRegression
from normalize import feat_final
from quota import source_random, source_dissim
S = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 10
dev = "cuda" if torch.cuda.is_available() else "cpu"
z, v = np.load("data2/emb_minilm_train.npz"), np.load("data2/emb_minilm_val.npz")
P, A, B = z["P"], z["A"], z["B"]; Dv = v["A"] - v["B"]; NT = len(P)
ids = json.load(open("data2/train_ids.json")); sub = {}
for l in open("data2/train.jsonl", encoding="utf-8"): x = json.loads(l); sub[x["id"]] = x["subset"]
SUB = np.array([sub[i] for i in ids]); QD = np.linalg.norm(A - B, axis=1)

def acc(sel):
    D = (A - B)[sel]; X = np.vstack([D, -D]); y = np.r_[np.ones(len(D)), np.zeros(len(D))]
    s = Dv @ LogisticRegression(C=1.0, fit_intercept=False, max_iter=300).fit(X, y).coef_[0]; return float(((s > 0) + .5 * (s == 0)).mean())
def dissim(pool, k, seed): return [int(pool[i]) for i in source_dissim(SUB[pool], QD[pool], k, seed)]   # same quotas as source_random (src/quota.py)
def kcenter(pool, k, seed):
    X = torch.tensor(feat_final(P[pool], A[pool], B[pool]), device=dev); j = random.Random(seed).randrange(len(pool))
    d = ((X - X[j]) ** 2).sum(1); sel = [j]; d[j] = -1
    for _ in range(k - 1):
        j = int(d.argmax()); sel.append(j); d = torch.minimum(d, ((X - X[j]) ** 2).sum(1)); d[sel] = -1
    return [int(pool[i]) for i in sel]
def run(tag, pool, k, seeds, kc):
    r = {"random": [acc([int(pool[i]) for i in source_random(SUB[pool], k, s)]) for s in seeds], "dissim": [acc(dissim(pool, k, s)) for s in seeds]}
    if kc: r["kcenter"] = [acc(kcenter(pool, k, s)) for s in seeds]
    base = np.array(r["random"]); line = f"{tag:22} k={k:6} random {base.mean()*100:6.2f}"
    for m in r:
        if m != "random": x = (np.array(r[m]) - base) * 100; line += f" | {m} {x.mean():+.2f} ±{2.05*x.std(ddof=1)/len(x)**.5:.2f}"
    print(line, flush=True); return r
res, t0 = {}, time.time()
for p in range(5):
    pool = np.array(sorted(random.Random(100 + p).sample(range(NT), 20000)))
    res[f"pool{p}"] = run(f"20k pool {p}", pool, 2000, range(S), True)
full = np.arange(NT)
for k in (2000, NT // 10, NT // 5): res[f"full_k{k}"] = run("full 135,694", full, k, range(S), False)
res["all_data"] = acc(list(range(NT))); print(f"all {NT} pairs: {res['all_data']*100:.2f}   ({time.time()-t0:.0f}s)")
json.dump(res, open("results_fast/pools_minilm_srcmatched.json", "w"))
