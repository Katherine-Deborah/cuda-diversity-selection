"""Summarize results/*.json: per (arm, lr) mean +- sd of best-epoch val accuracy over seeds, and paired diff vs its random baseline.
Usage: python src/summarize.py [lr]   (default: every lr found)"""
import glob, json, sys, numpy as np
BASE = {"kcenter": "random", "kcenter_trim": "random", "kmeans": "random", "random_clean": "random", "kcenter_clean": "random_clean"}
R = {}
for f in glob.glob("results/*.json"):
    r = json.load(open(f)); R[(r["arm"], r["lr"], r["seed"])] = r
lrs = sorted({k[1] for k in R}) if len(sys.argv) < 2 else [float(sys.argv[1])]
print(f"{'arm':15}{'lr':>8}{'seeds':>6}{'acc %':>14}{'val loss':>10}{'epoch':>7}{'diff vs base (pts)':>22}")
for lr in lrs:
    for arm in ["random", "kcenter", "kcenter_trim", "random_clean", "kcenter_clean", "kmeans"]:
        s = sorted(k[2] for k in R if k[0] == arm and k[1] == lr)
        if not s: continue
        a = np.array([R[(arm, lr, i)]["best_acc"] for i in s]) * 100
        L = np.mean([R[(arm, lr, i)]["best_loss"] for i in s]); ep = [R[(arm, lr, i)]["best_epoch"] for i in s]
        d = ""
        if arm in BASE:
            c = [i for i in s if (BASE[arm], lr, i) in R]
            if c:
                x = np.array([R[(arm, lr, i)]["best_acc"] - R[(BASE[arm], lr, i)]["best_acc"] for i in c]) * 100
                d = f"{x.mean():+.2f} +- {x.std(ddof=1) if len(x) > 1 else float('nan'):.2f} (n={len(x)}) vs {BASE[arm]}"
        print(f"{arm:15}{lr:8g}{len(s):6}{a.mean():8.2f}+-{(a.std(ddof=1) if len(a) > 1 else float('nan')):4.2f}{L:10.4f}{str(ep):>7}  {d}")
