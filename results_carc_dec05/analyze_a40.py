import csv
import sys
import statistics
from collections import defaultdict

D = 1152
A40_PEAK_GBS = 696.0

folder = sys.argv[1]

times = defaultdict(list)
with open(f"{folder}/timings.csv") as f:
    for row in csv.DictReader(f):
        times[(row["impl"], int(row["N"]), int(row["k"]))].append(float(row["seconds"]))

print(f"{'impl':>14s} {'N':>6s} {'k':>5s} {'median_s':>10s} {'min_s':>10s} {'max_s':>10s} {'GB/s':>8s} {'%A40peak':>9s}")
for (impl, n, k) in sorted(times, key=lambda key: (key[1], key[0])):
    t = times[(impl, n, k)]
    med = statistics.median(t)
    gbs = n * D * 4 * k / med / 1e9      # assumes every round streams the whole feature matrix once
    print(f"{impl:>14s} {n:6d} {k:5d} {med:10.4f} {min(t):10.4f} {max(t):10.4f} {gbs:8.1f} {100 * gbs / A40_PEAK_GBS:8.1f}%")

print("\n=== best warm CUDA v2 vs best optimized CPU (medians) ===")
for n in sorted({key[1] for key in times}):
    cpu = {key[0]: statistics.median(v) for key, v in times.items() if key[1] == n and key[0].startswith("cpu_opt")}
    gpu = {key[0]: statistics.median(v) for key, v in times.items() if key[1] == n and key[0].startswith("v2warm")}
    if cpu and gpu:
        best_cpu = min(cpu, key=cpu.get)
        best_gpu = min(gpu, key=gpu.get)
        print(f"N={n:6d}  {best_cpu}={cpu[best_cpu]:.4f}s  {best_gpu}={gpu[best_gpu]:.4f}s  speedup={cpu[best_cpu] / gpu[best_gpu]:.2f}x")

print("\n=== correctness ===")
counts = defaultdict(int)
with open(f"{folder}/correctness.csv") as f:
    for row in csv.DictReader(f):
        counts[row["identical"]] += 1
        if row["identical"] != "TRUE":
            print("  NOT IDENTICAL:", row)
print(dict(counts))
