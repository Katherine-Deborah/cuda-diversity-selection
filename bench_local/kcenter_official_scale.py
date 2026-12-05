"""Measure k-center at the official 20% scale (clean pool N = 128,592, k = 25,718): optimised CPU (AVX2, 4 threads) vs CUDA v2, same features, laptop.
Usage (from the repo root): python bench_local/kcenter_official_scale.py   -> bench_local/official_scale_log.txt"""
import json, os, re, subprocess, sys, time, numpy as np
sys.path.insert(0, "src"); from normalize import feat_final
rows = [json.loads(l) for l in open("data3/train.jsonl", encoding="utf-8")]; keep = [i for i, r in enumerate(rows) if not r["official_overlap"]]
z = np.load("data3/emb_minilm_train.npz"); X = np.ascontiguousarray(feat_final(*(z[k][keep] for k in "PAB")), dtype=np.float32); N, D = X.shape; K = round(0.2 * N)
F = "bench_local/official_features.f32.bin"; X.tofile(F); print("features", X.shape, "k", K, flush=True)
def run(exe, *extra):
    o = subprocess.run([os.path.abspath("bench_local/" + exe), str(N), str(D), str(K), os.path.abspath(F), *map(str, extra)], capture_output=True, text=True, cwd="bench_local").stdout
    return float(re.search(r"Time: ([\d.e+-]+)", o).group(1)), re.search(r"Selected indices:(.*)", o).group(1).split()
t2, p2 = run("./kcenter_cuda_v2.exe", 0, 256, 1); print(f"CUDA v2 (laptop GTX 1650 Ti): {t2:.1f}s", flush=True)
tc, pc = run("./kcenter_cpu_opt.exe", 0, 4); print(f"optimized CPU (AVX2, 4 threads): {tc:.1f}s  picks identical to v2: {pc == p2}", flush=True)
print(f"speedup {tc / t2:.1f}x"); os.remove(F); print("DONE")
