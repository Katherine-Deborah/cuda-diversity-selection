import subprocess, re, statistics as st, numpy as np
F = "../bench_h1/pool_features_20000x1152.f32.bin"; D = 1152
def run(exe, f, n, k, *extra, d=D):
    r = subprocess.run([exe, str(n), str(d), str(k), f, *map(str, extra)], capture_output=True, text=True)
    m = re.search(r"Selected indices:(.*)", r.stdout); t = re.search(r"Time: ([\d.e+-]+)", r.stdout)
    return (float(t.group(1)) if t else None), (m.group(1).split() if m else None)
BS = [32, 64, 128, 256, 512, 1024]
for n, k in ((20000, 2000), (10000, 1000), (2000, 200)):
    t = {b: [] for b in BS}; ref = None; same = True
    for rep in range(3):
        for b in BS:
            tt, p = run("./kcenter_cuda_v2.exe", F, n, k, 0, b); t[b].append(tt)
            if ref is None: ref = p
            same &= (p == ref)
    print(f"v2 block-size sweep N={n} k={k} (median of 3): " + "  ".join(f"{b}:{st.median(t[b]):.3f}s" for b in BS) + f"   picks identical across sizes: {same}", flush=True)
# warm vs cold (context created before the timer)
for mode in (0, 1):
    ts = [run("./kcenter_cuda_v2.exe", F, 20000, 2000, 0, 256, mode)[0] for _ in range(3)]
    print(f"v2 N=20000 k=2000 warm={mode}: median {st.median(ts):.3f}s")
# edge cases vs the exact CPU reference
rng = np.random.default_rng(1)
def save(name, X): X.astype(np.float32).tofile(name); return name
U = rng.standard_normal((100, D)); cases = [
 ("random N=64, k=64 (k=N)", save("e_rand64.bin", rng.standard_normal((64, D))), 64, 64), ("random N=64, k=1", "e_rand64.bin", 64, 1), ("random N=64, k=2", "e_rand64.bin", 64, 2),
 ("duplicates x5, N=500, k=500 (k=N)", save("e_dup500.bin", np.repeat(U, 5, axis=0)[rng.permutation(500)]), 500, 500), ("duplicates, k=100", "e_dup500.bin", 500, 100), ("duplicates, k=250", "e_dup500.bin", 500, 250),
 ("all rows identical, N=100, k=100", save("e_same100.bin", np.tile(rng.standard_normal((1, D)), (100, 1))), 100, 100), ("all rows identical, k=10", "e_same100.bin", 100, 10),
 ("N=1, k=1", save("e_one.bin", rng.standard_normal((1, D))), 1, 1),
 ("N=33 (not a multiple of the block), k=33", save("e_33.bin", rng.standard_normal((33, D))), 33, 33),
 ("N=1000, k=1000 (k=N), block 1024", save("e_1000.bin", rng.standard_normal((1000, D))), 1000, 1000)]
ok = True
for name, f, n, k in cases:
    tc, c = run("./kcenter_cpu.exe", f, n, k)
    for b in (32, 256, 1024):
        tg, g = run("./kcenter_cuda_v2.exe", f, n, k, 0, b); good = (c is not None and c == g and len(set(c)) == k); ok &= good
        if not good: print("   FAIL", name, "block", b)
    print(f"  {name:46s} {'PASS (blocks 32/256/1024)' if ok else 'CHECK'}")
print("EDGE CASES (v2 vs CPU): ALL PASS" if ok else "EDGE CASES: SOME FAILED")
