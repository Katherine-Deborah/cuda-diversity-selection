import subprocess, re, statistics as st, json
F = "../bench_h1/pool_features_20000x1152.f32.bin"
def run(exe, n, k, *extra):
    o = subprocess.run([exe, str(n), "1152", str(k), F, *map(str, extra)], capture_output=True, text=True).stdout
    return float(re.search(r"Time: ([\d.e+-]+)", o).group(1)), re.search(r"Selected indices:(.*)", o).group(1).split()
cfg = {"cpu1": ("./kcenter_cpu.exe",), "cpuopt4": ("./kcenter_cpu_opt.exe", 0, 4), "v1_256": ("./kcenter_cuda_bs.exe", 0, 256), "v1_32": ("./kcenter_cuda_bs.exe", 0, 32), "v2": ("./kcenter_cuda_v2.exe", 0, 256, 1)}
res = {}
for n in (2000, 5000, 10000, 15000, 20000):
    k = n // 10; reps = 3 if n < 20000 else 2; t = {c: [] for c in cfg}; picks = {}
    for r in range(reps):
        for c, a in cfg.items():
            tt, p = run(a[0], n, k, *a[1:]); t[c].append(tt); picks[c] = p
    same = all(picks[c] == picks["cpu1"] for c in cfg)
    res[n] = {c: st.median(v) for c, v in t.items()}; res[n]["k"] = k; res[n]["identical"] = same
    print(f"N={n:6d} k={k:5d} " + "  ".join(f"{c} {res[n][c]:7.3f}s" for c in cfg) + f"   all picks identical: {same}", flush=True)
json.dump(res, open("matrix.json", "w"))
print("speedup vs scalar CPU / vs optimized CPU (4 threads):")
for n, r in res.items(): print(f"  N={n:6d}  v1-256 {r['cpu1']/r['v1_256']:5.1f}x / {r['cpuopt4']/r['v1_256']:4.2f}x   v1-32 {r['cpu1']/r['v1_32']:5.1f}x / {r['cpuopt4']/r['v1_32']:4.2f}x   v2 {r['cpu1']/r['v2']:5.1f}x / {r['cpuopt4']/r['v2']:4.2f}x")
