import subprocess, statistics as st, re
F = "../bench_h1/pool_features_20000x1152.f32.bin"
def run(impl, n, k):
    o = subprocess.run([f"./kcenter_{impl}.exe", str(n), "1152", str(k), F], capture_output=True, text=True).stdout
    return float(re.search(r"Time: ([\d.e+-]+)", o).group(1)), re.search(r"Selected indices:(.*)", o).group(1).split()
for n in (2000, 5000, 10000, 15000, 20000):
    k = n // 10
    c = [run("cpu", n, k) for _ in range(3)]; g = [run("cuda", n, k) for _ in range(3)]
    tc, tg = st.median(t for t, _ in c), st.median(t for t, _ in g)
    print(f"N={n:6d} k={k:5d}  cpu {tc:7.3f}s  cuda {tg:7.3f}s  speedup {tc/tg:4.2f}x  identical {c[0][1] == g[0][1]}", flush=True)
