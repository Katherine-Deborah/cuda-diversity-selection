"""ONE source of truth for source-matched selection (used by harness.py and exp_carc.py).
Both selectors get the SAME per-subset quota (largest-remainder share of K); they differ only in WHICH pairs inside a subset."""
import random, numpy as np

def quota(sub, K):  # {subset: n}; sums to K exactly
    u, c = np.unique(sub, return_counts=True); raw = K * c / c.sum(); q = np.floor(raw).astype(int)
    q[np.argsort(-(raw - q))[:K - q.sum()]] += 1; return dict(zip(u, q.tolist()))

def source_random(sub, K, seed):  # random n_u from each subset
    out = []
    for u, n in quota(sub, K).items(): out += random.Random(seed).sample(list(np.flatnonzero(sub == u)), n)
    return [int(i) for i in out]

def source_dissim(sub, qd, K, seed, frac=.5):  # random n_u from the top-`frac` most-different (largest qd=||A-B||) pairs of each subset
    out = []
    for u, n in quota(sub, K).items():
        ix = np.flatnonzero(sub == u); top = ix[np.argsort(-qd[ix], kind="stable")][:int(len(ix) * frac)]
        out += random.Random(seed).sample(list(top), n)
    return [int(i) for i in out]

if __name__ == "__main__":  # the check: equal quotas, exact K, dissim picks only top-half, no dups
    rng = np.random.default_rng(0); sub = rng.choice(["a", "b", "c", "d"], 20000, p=[.3, .3, .1, .3]); qd = rng.random(20000)
    r, d = source_random(sub, 2000, 3), source_dissim(sub, qd, 2000, 3)
    assert len(r) == len(d) == 2000 == len(set(r)) == len(set(d)) and quota(sub, 2000) == {u: int((sub[d] == u).sum()) for u in "abcd"} == {u: int((sub[r] == u).sum()) for u in "abcd"}
    assert all(qd[i] >= np.median(qd[sub == sub[i]]) - 1e-9 for i in d); print("quota ok", quota(sub, 2000))
