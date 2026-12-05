import subprocess, statistics as st, re, sys, json, numpy as np
sys.path.insert(0, "../src"); from kcenter import kcenter
F = "../bench_h1/pool_features_20000x1152.f32.bin"; N, D = 20000, 1152
def run(impl, k):
    o = subprocess.run([f"./kcenter_{impl}.exe", str(N), str(D), str(k), F], capture_output=True, text=True).stdout
    return float(re.search(r"Time: ([\d.e+-]+)", o).group(1)), re.search(r"Selected indices:(.*)", o).group(1).split()
res = {}
for k in (1, 100, 500, 1000, 2000):
    c = [run("cpu", k) for _ in range(3)]; g = [run("cuda", k) for _ in range(3)]
    same = c[0][1] == g[0][1]
    res[k] = dict(cpu=st.median(t for t, _ in c), cuda=st.median(t for t, _ in g), identical=same)
    print(k, res[k], flush=True)
    if k == 500:  # independent numpy reference (src/kcenter.py, start 0)
        X = np.fromfile(F, dtype=np.float32).reshape(N, D); ref = [str(i) for i in kcenter(X, k, 0)]
        print("matches src/kcenter.py:", ref == c[0][1], ref == g[0][1], flush=True)
json.dump(res, open("local_results.json", "w"))
