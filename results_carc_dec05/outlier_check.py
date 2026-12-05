import sys
import numpy as np

N, D = 20000, 1152
K_NN = 10

X = np.fromfile(sys.argv[1], dtype=np.float32).reshape(N, D)
tokens = open(sys.argv[2]).read().split("Selected indices:")[-1].split()
sel = []
for tok in tokens:
    if not tok.isdigit():
        break
    sel.append(int(tok))
sel = np.array(sel, dtype=np.int64)
print("loaded", len(sel), "greedy indices, first five:", sel[:5])
assert sel.min() >= 0 and sel.max() < N, "indices must be 0-based and < N"

# distance from every point to its 10th nearest neighbour (self excluded)
sq = np.einsum("ij,ij->i", X, X)
knn = np.empty(N, dtype=np.float32)
for start in range(0, N, 1000):
    end = min(start + 1000, N)
    d2 = sq[start:end, None] + sq[None, :] - 2.0 * (X[start:end] @ X.T)
    np.maximum(d2, 0.0, out=d2)
    d2[np.arange(end - start), np.arange(start, end)] = np.inf
    knn[start:end] = np.sqrt(np.partition(d2, K_NN - 1, axis=1)[:, K_NN - 1])

def show(name, idx):
    v = knn[idx]
    print(f"{name:>16s} k={len(idx):5d} median={np.median(v):.4f} "
          f"mean={v.mean():.4f} p90={np.percentile(v, 90):.4f}")

print("=== OUTLIER CHECK ===")
show("whole pool", np.arange(N))
sparse_cut = np.percentile(knn, 90)
for k in (1000, 2000):
    show("greedy", sel[:k])
    for seed in range(5):
        rng = np.random.default_rng(seed)
        show(f"random s{seed}", rng.choice(N, size=k, replace=False))
    frac = np.mean(knn[sel[:k]] > sparse_cut)
    print(f"  greedy picks in sparsest 10% of pool: {frac:.3f} (random expects ~0.100)")
