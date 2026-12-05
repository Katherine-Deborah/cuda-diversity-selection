import numpy as np
import csv
from pathlib import Path

root = Path.home() / "bench_carc"

N = 20000
D = 1152

X = np.fromfile(
    root / "pool_features_20000x1152.f32.bin",
    dtype=np.float32
).reshape(N, D)

assert np.isfinite(X).all()

norms = np.sum(X * X, axis=1)

text = (root / "sel_cpu_20000_2000.txt").read_text()
selected = np.array(
    text.split(":", 1)[1].split(),
    dtype=int
)

assert len(selected) == 2000
assert len(np.unique(selected)) == 2000
assert np.all((selected >= 0) & (selected < N))

def coverage(indices):
    C = X[indices]
    cn = norms[indices]
    distances = []

    for start in range(0, N, 512):
        stop = min(start + 512, N)
        d2 = (
            norms[start:stop, None]
            + cn[None, :]
            - 2 * (X[start:stop] @ C.T)
        )

        np.maximum(d2, 0, out=d2)
        distances.extend(np.sqrt(d2.min(axis=1)))

    d = np.array(distances)
    d[indices] = 0

    return [
        float(d.mean()),
        float(np.percentile(d, 95)),
        float(d.max())
    ]

with open("coverage.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "method", "N", "k", "seed",
        "mean_distance", "p95_distance",
        "max_distance"
    ])

    for k in (1000, 2000):
        metrics = coverage(selected[:k])
        writer.writerow(["kcenter", N, k, 0, *metrics])
        print("kcenter", k, metrics, flush=True)

        for seed in range(5):
            rng = np.random.default_rng(seed)
            indices = rng.choice(N, k, replace=False)
            metrics = coverage(indices)
            writer.writerow(["random", N, k, seed, *metrics])
            print("random", k, seed, metrics, flush=True)

        f.flush()

print("COVERAGE EXPERIMENT COMPLETE")
