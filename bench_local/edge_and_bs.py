import subprocess, re, hashlib, statistics as st, numpy as np
D = 1152
def pick(exe, f, n, k, *extra):
    r = subprocess.run([exe, str(n), str(D), str(k), f, *map(str, extra)], capture_output=True, text=True)
    m = re.search(r"Selected indices:(.*)", r.stdout)
    t = re.search(r"Time: ([\d.e+-]+)", r.stdout)
    return (m.group(1).split() if m else None), (float(t.group(1)) if t else None), r.returncode
rng = np.random.default_rng(0)
def save(name, X): X.astype(np.float32).tofile(name); return name
cases = []
X = rng.standard_normal((64, D)); cases += [("random N=64, k=64 (k=N)", save("e_rand64.bin", X), 64, 64), ("random N=64, k=1", "e_rand64.bin", 64, 1), ("random N=64, k=2", "e_rand64.bin", 64, 2)]
U = rng.standard_normal((100, D)); X = np.repeat(U, 5, axis=0)[rng.permutation(500)]
cases += [("duplicates: 100 rows x5, N=500, k=500 (k=N)", save("e_dup500.bin", X), 500, 500), ("duplicates, k=100", "e_dup500.bin", 500, 100), ("duplicates, k=250", "e_dup500.bin", 500, 250)]
X = np.tile(rng.standard_normal((1, D)), (100, 1)); cases += [("all rows identical, N=100, k=100", save("e_same100.bin", X), 100, 100), ("all rows identical, k=10", "e_same100.bin", 100, 10)]
X = rng.standard_normal((1, D)); cases += [("N=1, k=1", save("e_one.bin", X), 1, 1)]
print("== correctness edge cases (CPU vs CUDA picks)")
allok = True
for name, f, n, k in cases:
    c, _, rc1 = pick("./kcenter_cpu.exe", f, n, k); g, _, rc2 = pick("./kcenter_cuda.exe", f, n, k)
    ok = c is not None and c == g and len(set(c)) == k; allok &= ok
    print(f"  {name:48s} {'PASS' if ok else 'FAIL'}  (picks {len(c) if c else None}, exit {rc1}/{rc2})")
print("  ALL PASS" if allok else "  SOME FAILED")
F = "../bench_h1/pool_features_20000x1152.f32.bin"; BS = [32, 64, 128, 256, 512, 1024]
for n, k in ((10000, 1000), (2000, 200)):
    t = {b: [] for b in BS}; h = {}
    for rep in range(3):
        for b in BS:
            p, tt, _ = pick("./kcenter_cuda_bs.exe", F, n, k, 0, b); t[b].append(tt); h[b] = hashlib.md5(" ".join(p).encode()).hexdigest()
    print(f"== block-size sweep N={n}, k={k} (median of 3, interleaved)")
    for b in BS: print(f"  threads/block {b:5d}  time {st.median(t[b]):7.3f} s  picks same as 256: {h[b] == h[256]}")
