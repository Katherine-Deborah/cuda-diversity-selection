"""Fast frozen-feature harness: select k pairs from the pool -> fit a logistic head on (A-B) -> accuracy on ALL val pairs (ties = 0.5).
Paired seeds: every method uses the same seed s (start row / random draw / cluster draw); the head is convex, so there is no init noise.
Usage: python src/harness.py ENC [--methods random,kcenter,...] [--seeds 30] [--k 2000] [--alpha 0.5] [--pca 0] [--norm final|comp] [--clusters 200]
Methods: random | kcenter | kmeans | prop (alpha=1 proportional over clusters) | temper (size^alpha) | stratkc (alloc size^alpha, k-center inside each cluster) | hybrid (half random, half kcenter) | full (whole pool, reference)
Needs data2/emb_<ENC>_{pool,val}.npz (src/embed_all.py). Writes results_fast/<ENC>_<tag>.json"""
import json, os, random, sys, time, numpy as np, torch
from sklearn.linear_model import LogisticRegression
from normalize import feat_final, feat_comp
from quota import source_random, source_dissim, quota

ENC = sys.argv[1]
arg = lambda f, d: type(d)(sys.argv[sys.argv.index(f) + 1]) if f in sys.argv else d
METHODS = arg("--methods", "random,kcenter,kmeans,prop,temper,hybrid,full").split(",")
CREG = arg("--C", 1.0)
SEEDS, K, ALPHA, PCA, NORM, NCL = arg("--seeds", 30), arg("--k", 2000), arg("--alpha", 0.5), arg("--pca", 0), arg("--norm", "final"), arg("--clusters", 200)
dev = "cuda" if torch.cuda.is_available() else "cpu"
pz, vz = np.load(f"data2/emb_{ENC}_pool.npz"), np.load(f"data2/emb_{ENC}_val.npz")
P, A, B = pz["P"], pz["A"], pz["B"]; N = len(P); Dv = vz["A"] - vz["B"]
F = (feat_final if NORM == "final" else feat_comp)(P, A, B)
if PCA:  # fit on the pool only
    Fc = F - F.mean(0); _, _, Vt = np.linalg.svd(Fc, full_matrices=False); F = (Fc @ Vt[:PCA].T).astype(np.float32)
Ft = torch.tensor(F, device=dev)

def kcenter(k, start, X=None):  # farthest-first on the GPU/CPU via torch (ponytail: argmax tie order not guaranteed; fine for a harness)
    X = Ft if X is None else X; d = ((X - X[start]) ** 2).sum(1); sel = [start]; d[start] = -1
    for _ in range(k - 1):
        j = int(d.argmax()); sel.append(j); d = torch.minimum(d, ((X - X[j]) ** 2).sum(1)); d[sel] = -1
    return sel

def lloyd(c, seed, it=30):  # k-means on the pool, returns (labels, centroids)
    g = torch.Generator(device="cpu").manual_seed(seed); C = Ft[torch.randperm(N, generator=g)[:c].to(dev)].clone()
    for _ in range(it):
        lab = torch.cdist(Ft, C).argmin(1); S = torch.zeros_like(C).index_add_(0, lab, Ft); n = torch.bincount(lab, minlength=c)
        C = torch.where(n[:, None] > 0, S / n.clamp(min=1)[:, None], C)
    return torch.cdist(Ft, C).argmin(1).cpu().numpy(), C

def kmeans_reps(seed):
    lab, C = lloyd(K, seed); d = ((Ft - C[torch.tensor(lab, device=dev)]) ** 2).sum(1).cpu().numpy(); sel = []
    for c in range(K):
        m = np.flatnonzero(lab == c)
        if len(m): sel.append(int(m[d[m].argmin()]))
    rest = [i for i in range(N) if i not in set(sel)]; return sel + random.Random(seed).sample(rest, K - len(sel))

CL = lloyd(NCL, 0)[0]; groups = [np.flatnonzero(CL == c) for c in range(NCL)]   # fixed pool clusters for prop/temper
def alloc(alpha):  # n_c ~ size^alpha, largest-remainder rounding, capped at cluster size (small clusters CAN get 0)
    w = np.array([len(g) ** alpha for g in groups]); n = np.zeros(NCL, int); cap = np.array([len(g) for g in groups]); left = K
    while left > 0:
        raw = w / w[cap > n].sum() * left * (cap > n); add = np.minimum(np.floor(raw).astype(int), cap - n)
        if add.sum() == 0: add[np.argsort(-(raw - np.floor(raw)))[:left]] = 1; add = np.minimum(add, cap - n)
        n += add; left -= add.sum()
    return n
def strat(seed, alpha):
    r = random.Random(seed); n = alloc(alpha); return [int(i) for g, m in zip(groups, n) for i in r.sample(list(g), m)]

def stratkc(seed, alpha):  # allocate across clusters (size^alpha), then k-center INSIDE each cluster
    r = random.Random(seed); n = alloc(alpha); out = []
    for g, m in zip(groups, n):
        if m: out += [int(g[i]) for i in kcenter(int(m), r.randrange(len(g)), Ft[torch.tensor(g, device=dev)])]
    return out

QD = np.linalg.norm(A - B, axis=1)
_ids = json.load(open("data2/pool_ids.json")); _w = set(_ids); _r = {}
for _l in open("data2/train.jsonl", encoding="utf-8"):
    _x = json.loads(_l)
    if _x["id"] in _w: _r[_x["id"]] = _x["subset"]
SUB = np.array([_r[i] for i in _ids])
def dissim_strat(frac=None, seed=0):  # top-q within each subset, subset mix = pool mix; frac=None -> top K, else random K from top `frac` share of each subset
    out = []
    for u in sorted(set(SUB)):
        ix = np.flatnonzero(SUB == u); k = round(K * len(ix) / N); o = ix[np.argsort(-QD[ix])]
        out += [int(i) for i in (o[:k] if frac is None else random.Random(seed).sample(list(o[:int(len(ix) * frac)]), k))]
    return out   # reply dissimilarity: ||A-B||^2 = 2 - 2cos(A,B) for unit vectors
def kc_on(cand, s):  # k-center restricted to a candidate set
    cand = np.asarray(cand); return [int(cand[i]) for i in kcenter(K, random.Random(s).randrange(len(cand)), Ft[torch.tensor(cand, device=dev)])]
HALF = np.argsort(-QD)[:N // 2]
HALF_S = np.concatenate([np.flatnonzero(SUB == u)[np.argsort(-QD[SUB == u])[:int((SUB == u).sum() * .5)]] for u in sorted(set(SUB))])
def kc_quota(seed, frac, XF=None):  # k-center INSIDE each subset with the same quotas as randsrc; candidates = top-`frac` of the subset by ||A-B|| (frac=1 -> all)
    out, r = [], random.Random(seed)
    for u, n in quota(SUB, K).items():
        ix = np.flatnonzero(SUB == u); cand = ix[np.argsort(-QD[ix], kind="stable")][:int(len(ix) * frac)]
        out += [int(cand[i]) for i in kcenter(n, r.randrange(len(cand)), (Ft if XF is None else XF)[torch.tensor(cand, device=dev)])]
    return out
PT = torch.tensor(P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-6), device=dev)  # prompt-only unit vectors (topic coverage)
def select(m, s):
    if m == "kcpromptsrchalf": return kc_quota(s, .5, PT)  # k-center on PROMPT embeddings only, inside the most-different half, source-matched
    if m == "kcsrc": return kc_quota(s, 1.0)         # source-matched k-center (all pairs)
    if m == "kcsrchalf": return kc_quota(s, .5)      # source-matched k-center on the most-different half = dissimilar-half + k-center combined
    if m == "kcdh": return kc_on(HALF, s)            # k-center on the most-dissimilar half of the pool
    if m == "kcdhstrat": return kc_on(HALF_S, s)     # same, half taken within each subset (subset mix preserved)
    if m == "dissimstrat": return dissim_strat()
    if m == "dissimstrathalf": return source_dissim(SUB, QD, K, s)      # same quotas as randsrc (src/quota.py)
    if m == "randsrc": return source_random(SUB, K, s)                 # source-matched random = the fair baseline
    if m == "dissim": return [int(i) for i in np.argsort(-QD)[:K]]                       # REAL-style: K most dissimilar pairs (deterministic)
    if m == "dissimhalf": return random.Random(s).sample([int(i) for i in np.argsort(-QD)[:N // 2]], K)  # random K from the most-dissimilar half
    if m == "stratkc": return stratkc(s, ALPHA)
    if m == "random": return random.Random(s).sample(range(N), K)
    if m == "kcenter": return kcenter(K, random.Random(s).randrange(N))
    if m == "kmeans": return kmeans_reps(s)
    if m == "prop": return strat(s, 1.0)
    if m == "temper": return strat(s, ALPHA)
    if m == "hybrid": r = random.Random(s).sample(range(N), K // 2); kc = [i for i in kcenter(K, random.Random(s).randrange(N)) if i not in set(r)]; return r + kc[:K - len(r)]
    if m == "full": return list(range(N))

def acc(sel):  # fit w on (A-B) with flip augmentation, score val; tie => 0.5
    D = (A - B)[sel]; X = np.vstack([D, -D]); y = np.r_[np.ones(len(D)), np.zeros(len(D))]
    w = LogisticRegression(C=CREG, fit_intercept=False, max_iter=300).fit(X, y).coef_[0]; s = Dv @ w
    return float(((s > 0) + 0.5 * (s == 0)).mean())

res, t0 = {}, time.time()
for m in METHODS:
    seeds = [0] if m == "full" else range(SEEDS)
    res[m] = [acc(select(m, s)) for s in seeds]; print(f"{m:8} done {time.time()-t0:.0f}s", flush=True)
full = res.get("full", [None])[0]; BN = "randsrc" if "randsrc" in res else "random"; base = np.array(res[BN]) if BN in res else None
print(f"\n{ENC} norm={NORM} pca={PCA} k={K} seeds={SEEDS} alpha={ALPHA} clusters={NCL}   (val pairs {len(Dv)}, ties=0.5)")
print(f"{'method':8}{'acc %':>9}{'sd':>6}{'gap vs '+BN+' (pts)':>26}{'% of full':>11}")
for m, a in res.items():
    a = np.array(a); d = ""
    if base is not None and m not in ("random", "randsrc", "full"):
        x = (a - base) * 100; se = x.std(ddof=1) / len(x) ** .5; d = f"{x.mean():+.2f} [{x.mean()-2.05*se:+.2f},{x.mean()+2.05*se:+.2f}]"
    print(f"{m:8}{a.mean()*100:9.2f}{(a.std(ddof=1)*100 if len(a) > 1 else 0):6.2f}{d:>26}{(f'{a.mean()/full*100:11.1f}' if full else '')}")
os.makedirs("results_fast", exist_ok=True)
json.dump(dict(args=sys.argv[1:], res=res), open(f"results_fast/{ENC}_{NORM}_pca{PCA}_k{K}_a{ALPHA}.json", "w"))
