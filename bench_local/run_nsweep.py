import subprocess, statistics as st, re
F = "../bench_h1/pool_features_20000x1152.f32.bin"
def run(impl, n, k):
    o = subprocess.run([f"./kcenter_{impl}.exe", str(n), "1152", str(k), F], capture_output=True, text=True).stdout
    return float(re.search(r"Time: ([\d.e+-]+)", o).group(1)), re.search(r"Selected indices:(.*)", o).group(1).split()
for n in (2000, 10000, 20000):
    c = [run("cpu", n, 100) for _ in range(5)]; g = [run("cuda", n, 100) for _ in range(5)]
    tc, tg = st.median(t for t, _ in c), st.median(t for t, _ in g)
    print(n, 100, f"cpu {tc:.3f} cuda {tg:.3f} speedup {tc/tg:.2f}x identical {c[0][1] == g[0][1]}", flush=True)
