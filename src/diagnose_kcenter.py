"""What does k-center pick? Compare k-center vs random subset vs the whole pool on the main pool (N=20000, k=2000).
Usage: python src/diagnose_kcenter.py [seed]   (CPU only; reuses data/main_emb.npz, rebuilds the selections exactly as main_compare.py)
Writes data/diagnose_kcenter_seed<seed>.json and prints a table. Read the table, not just the numbers:
  - k-center >> pool on diff_norm / length / sparse-region share  => it is hoarding outliers
  - coverage max_nn drops a lot but mean_nn barely moves        => it covers the edges, not the bulk
"""
import json, random, sys, numpy as np
from normalize import feat_final
from kcenter import kcenter

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
N, K, H = 20000, 2000, 384
z = np.load("data/main_emb.npz"); P, A, B = z["P"], z["A"], z["B"]
F = feat_final(P, A, B)
ids = json.load(open("data/main_pool_ids.json")); want = set(ids)
rows = {}
for l in open("data/train.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r["id"] in want: rows[r["id"]] = r
pool = [rows[i] for i in ids]

start = random.Random(SEED).randrange(N)                      # same recipe as main_compare.py
kc = kcenter(F, K, start=start); rnd = random.Random(SEED).sample(range(N), K)
try:
    ref = json.load(open(f"data/main_compare_seed{SEED}.json"))
    assert ref["kcenter_start"] == start and ref["kcenter_random_overlap"] == len(set(kc) & set(rnd)), "selection != the one that was trained"
except FileNotFoundError: print("(no main_compare json to cross-check)")

def nn_stats(S):  # per pool point: sq. distance to nearest selected point (coverage); S = selected rows
    d = np.empty(N, np.float32)
    for i in range(0, N, 2000): d[i:i + 2000] = (2 - 2 * F[i:i + 2000] @ F[S].T).min(1)
    return np.maximum(d, 0)

# local density: mean sq. distance to the 10 nearest *other* pool points (big = sparse region / outlier-ish)
knn = np.empty(N, np.float32)
for i in range(0, N, 2000):
    D = 2 - 2 * F[i:i + 2000] @ F.T; D[np.arange(len(D)), np.arange(i, i + len(D))] = 9
    knn[i:i + 2000] = np.partition(D, 10, axis=1)[:, :10].mean(1)

q = np.linalg.norm(np.abs(A - B), axis=1); m = np.linalg.norm((A + B) / 2, axis=1)
feats = dict(
    diff_norm=q, mean_norm=m, knn10_sqdist=knn,
    ctx_chars=np.array([len(r["context"]) for r in pool]), chosen_chars=np.array([len(r["chosen"]) for r in pool]),
    rejected_chars=np.array([len(r["rejected"]) for r in pool]),
    abs_len_gap=np.array([abs(len(r["chosen"]) - len(r["rejected"])) for r in pool]),
    n_turns=np.array([r["context"].count("Human:") for r in pool]))
sparse = knn > np.percentile(knn, 90)   # "sparse region" = top-decile kNN distance in the pool

rep = {}
for name, S in (("pool", np.arange(N)), ("random", np.array(rnd)), ("kcenter", np.array(kc))):
    e = {k: float(v[S].mean()) for k, v in feats.items()}
    e["share_diff_norm_lt_0.1"] = float((q[S] < 0.1).mean())          # near-identical replies
    e["share_in_sparse_decile"] = float(sparse[S].mean())               # pool average = 0.10
    e["prompt_groups"] = len({pool[i]["group"] for i in S})
    if name != "pool":
        d = nn_stats(S); e["coverage_mean_nn_sqdist"] = float(d.mean()); e["coverage_max_nn_sqdist"] = float(d.max())
    rep[name] = e
rep["meta"] = dict(seed=SEED, N=N, k=K, kcenter_start=start, overlap=len(set(kc) & set(rnd)))
json.dump(rep, open(f"data/diagnose_kcenter_seed{SEED}.json", "w"), indent=2)

keys = list(rep["pool"]) + ["coverage_mean_nn_sqdist", "coverage_max_nn_sqdist"]
print(f"{'':28}{'pool':>10}{'random':>10}{'kcenter':>10}{'kc/pool':>9}")
for k in keys:
    v = [rep[n].get(k) for n in ("pool", "random", "kcenter")]
    f = lambda x: "" if x is None else f"{x:10.3f}"
    print(f"{k:28}{f(v[0])}{f(v[1])}{f(v[2])}{(v[2] / v[0]):9.2f}" if v[0] else f"{k:28}{f(v[0])}{f(v[1])}{f(v[2])}")
