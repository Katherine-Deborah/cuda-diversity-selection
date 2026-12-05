import subprocess, re
F = "train_features.f32.bin"; N, K = 135694, 13569
def run(exe, *extra):
    o = subprocess.run([exe, str(N), "1152", str(K), F, *map(str, extra)], capture_output=True, text=True).stdout
    return float(re.search(r"Time: ([\d.e+-]+)", o).group(1)), re.search(r"Selected indices:(.*)", o).group(1).split()
t2, p2 = run("./kcenter_cuda_v2.exe", 0, 256, 1); print(f"v2 full scale: {t2:.1f}s", flush=True)
v1 = re.search(r"Selected indices:(.*)", open("full_cuda_out.txt").read()).group(1).split(); print("v2 picks == v1 (earlier 537 s run):", p2 == v1, flush=True)
tc, pc = run("./kcenter_cpu_opt.exe", 0, 4); print(f"optimized CPU (AVX2, 4 threads) full scale: {tc:.1f}s  picks == v2: {pc == p2}", flush=True)
