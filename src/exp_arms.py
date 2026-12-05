"""One experiment arm on the fixed main pool (N=20000, k=2000): select a subset, train the reward model, score ALL val pairs.
Usage (from repo root, data/ holds train.jsonl val.jsonl main_emb.npz main_pool_ids.json):
  python src/exp_arms.py ARM SEED [--lr 2e-5] [--epochs 2] [--select-only]
ARM: random | kcenter | kcenter_trim | random_clean | kcenter_clean | kmeans
  kcenter_trim  : drop the sparsest 10% of the pool (kNN-10 distance), then k-center       (compare vs random)
  *_clean       : drop the 10% of pairs with the smallest ||a-b|| (most similar replies; q<0.639) for BOTH methods  (compare random_clean vs kcenter_clean)
  kmeans        : k-means (k=2000) on the same features, take the member nearest each centre
random / kcenter reproduce data/main_compare_seed<SEED>.json's selections exactly (same recipe)."""
import json, os, random, sys, time, numpy as np, torch
from normalize import feat_final
from kcenter import kcenter

ARM, SEED = sys.argv[1], int(sys.argv[2])
arg = lambda f, d: type(d)(sys.argv[sys.argv.index(f) + 1]) if f in sys.argv else d
LR, EPOCHS, N, K = arg("--lr", 2e-5), arg("--epochs", 2), 20000, 2000

z = np.load("data/main_emb.npz"); P, A, B = z["P"], z["A"], z["B"]; F = feat_final(P, A, B)
ids = json.load(open("data/main_pool_ids.json")); assert F.shape == (N, 1152) and len(ids) == N
q = np.linalg.norm(np.abs(A - B), axis=1)                                   # reply-difference norm

def knn10(F):                                                                # mean sq. distance to 10 nearest other points
    dev = "cuda" if torch.cuda.is_available() else "cpu"; X = torch.tensor(F, device=dev); out = []
    for i in range(0, N, 2000):
        D = 2 - 2 * X[i:i + 2000] @ X.T; D[torch.arange(len(D)), torch.arange(i, i + len(D))] = 9
        out.append(D.topk(10, largest=False).values.mean(1).cpu())
    return torch.cat(out).numpy()
dens = knn10(F)

def kmeans_pick(F, seed):  # ponytail: sklearn Lloyd, max_iter=100, n_init=1; fine for 20k x 1152
    from sklearn.cluster import KMeans
    km = KMeans(K, n_init=1, max_iter=100, random_state=seed).fit(F)
    d = ((F - km.cluster_centers_[km.labels_]) ** 2).sum(1); sel = []
    for c in range(K):
        m = np.flatnonzero(km.labels_ == c)
        if len(m): sel.append(int(m[d[m].argmin()]))
    rest = [i for i in range(N) if i not in set(sel)]                         # empty cluster (rare) -> top up randomly
    return sel + random.Random(seed).sample(rest, K - len(sel))

t0 = time.time(); allix = np.arange(N)
keep = {"kcenter_trim": allix[dens <= np.percentile(dens, 90)],
        "random_clean": allix[q >= np.percentile(q, 10)], "kcenter_clean": allix[q >= np.percentile(q, 10)]}.get(ARM, allix)
if ARM.startswith("kcenter"):
    start = random.Random(SEED).randrange(len(keep))                        # for ARM=kcenter: same start as main_compare.py
    sel = [int(keep[i]) for i in kcenter(F[keep], K, start=start)]
elif ARM == "kmeans": sel = kmeans_pick(F, SEED)
elif ARM.startswith("random"): sel = random.Random(SEED).sample(list(keep), K)
else: sys.exit(f"unknown arm {ARM}")
sel_sec = time.time() - t0
assert len(set(sel)) == K and set(sel) <= set(keep.tolist())
stats = dict(n_candidates=len(keep), select_sec=sel_sec, mean_diff_norm=float(q[sel].mean()),
             share_in_sparsest_decile=float((dens[sel] > np.percentile(dens, 90)).mean()))
print(ARM, SEED, stats, flush=True)
if "--select-only" in sys.argv: sys.exit()

import reward as R                                                           # needs a GPU; imported late so --select-only works anywhere
rows = {}
for f in ("train", "val"):
    for l in open(f"data/{f}.jsonl", encoding="utf-8"): r = json.loads(l); rows[r["id"]] = r
val = [r for r in rows.values() if r["split"] == "val"]; print("val pairs:", len(val), flush=True)   # ALL of them (16,490)
res = R.train(R.prep([rows[ids[i]] for i in sel]), R.prep(val), epochs=EPOCHS, seed=SEED, eval0=False, lr=LR)
best = min(res["history"], key=lambda h: h["loss"])                         # checkpoint rule: epoch with lowest val loss
out = dict(arm=ARM, seed=SEED, lr=LR, epochs=EPOCHS, val_n=len(val), selection=stats, selected_ids=[ids[i] for i in sel],
           best_epoch=best["epoch"], best_acc=best["acc"], best_loss=best["loss"], **res)
os.makedirs("results", exist_ok=True)
json.dump(out, open(f"results/{ARM}_s{SEED}_lr{LR:g}.json", "w"), indent=1)
print(f"{ARM} seed {SEED} lr {LR:g}: best epoch {best['epoch']} acc {best['acc']:.4f} loss {best['loss']:.4f}")
