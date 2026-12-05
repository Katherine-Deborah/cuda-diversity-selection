import random, subprocess, json
N, K = 135694, 13569
for s in range(1, 6):
    st = random.Random(s).randrange(N)
    o = subprocess.run(["./kcenter_cuda.exe", str(N), "1152", str(K), "train_features.f32.bin", str(st)], capture_output=True, text=True).stdout
    open(f"full_cuda_start{s}.txt", "w").write(o); print(s, st, o.split("\n")[1], flush=True)
