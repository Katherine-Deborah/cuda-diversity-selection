import subprocess, statistics as st, re, hashlib
F = "../bench_h1/pool_features_20000x1152.f32.bin"; N, K = 20000, 2000; BS = [32, 64, 128, 256, 512, 1024]
t = {b: [] for b in BS}; h = {}
for rep in range(3):
    for b in BS:
        o = subprocess.run(["./kcenter_cuda_bs.exe", str(N), "1152", str(K), F, "0", str(b)], capture_output=True, text=True).stdout
        t[b].append(float(re.search(r"Time: ([\d.e+-]+)", o).group(1))); h[b] = hashlib.md5(re.search(r"Selected indices:(.*)", o).group(1).encode()).hexdigest()
        print(rep, b, t[b][-1], flush=True)
print("RESULT N=20000 k=2000 (median of 3, interleaved)")
for b in BS: print(f"  threads/block {b:5d}  blocks {-(-N//b):5d}  time {st.median(t[b]):6.2f} s  picks same as 256: {h[b] == h[256]}")
