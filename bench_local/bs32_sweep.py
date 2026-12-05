import subprocess, re, statistics as st
F = "../bench_h1/pool_features_20000x1152.f32.bin"; cpu = {2000: 0.401, 5000: 2.522, 10000: 9.843, 15000: 22.135, 20000: 43.291}
def t(n, k, b):
    o = subprocess.run(["./kcenter_cuda_bs.exe", str(n), "1152", str(k), F, "0", str(b)], capture_output=True, text=True).stdout
    return float(re.search(r"Time: ([\d.e+-]+)", o).group(1))
print("k = 10% of N: CUDA time with 256 vs 32 threads/block (median of 3, interleaved); speedup vs the measured CPU time")
for n in (2000, 5000, 10000, 15000, 20000):
    k = n // 10; a, b = [], []
    for _ in range(3): a.append(t(n, k, 256)); b.append(t(n, k, 32))
    ta, tb = st.median(a), st.median(b)
    print(f"  N={n:6d} k={k:5d}  256: {ta:6.3f}s ({cpu[n]/ta:4.1f}x)   32: {tb:6.3f}s ({cpu[n]/tb:4.1f}x)   per-round 32: {(tb-0.14)/k*1000:5.2f} ms")
print("k = 100, 32 threads/block, time vs N:")
for n in (5000, 10000, 15000, 20000): print(f"  N={n:6d}  {st.median([t(n, 100, 32) for _ in range(3)]):.3f} s")
