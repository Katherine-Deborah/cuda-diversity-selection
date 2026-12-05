"""Summarize results2/*.json: per-arm mean/sd for overall/helpful/harmless, paired gap vs randsrc (same seed), full-pool reference."""
import glob, json, numpy as np
R = {}
for f in glob.glob("results2/*.json"):
    d = json.load(open(f)); R.setdefault(d["arm"], {})[d["seed"]] = d
keys = ("acc", "acc_helpful", "acc_harmless")
print(f"{'arm':9}{'n':>3}" + "".join(f"{k:>22}" for k in keys) + f"{'train s':>9}")
for a in ("randsrc", "dissim", "kcenter", "full"):
    if a not in R: continue
    v = [R[a][s]["final"] for s in sorted(R[a])]
    print(f"{a:9}{len(v):3}" + "".join(f"{np.mean([x[k] for x in v])*100:15.2f} ±{np.std([x[k] for x in v], ddof=1)*100 if len(v)>1 else 0:4.2f}" for k in keys) + f"{np.mean([R[a][s]['train_sec'] for s in R[a]]):9.0f}")
print("\npaired gap vs randsrc (points, mean [95% CI by t], wins/n)")
T = {2: 12.7, 3: 4.30, 4: 3.18, 5: 2.78}
for a in ("dissim", "kcenter"):
    if a not in R: continue
    S = sorted(set(R[a]) & set(R["randsrc"])); line = f"{a:9}"
    for k in keys:
        d = np.array([(R[a][s]["final"][k] - R["randsrc"][s]["final"][k]) * 100 for s in S]); h = T.get(len(d), 2) * d.std(ddof=1) / len(d) ** .5
        line += f"  {k[4:] or 'overall':9}{d.mean():+.2f} [{d.mean()-h:+.2f},{d.mean()+h:+.2f}] {int((d>0).sum())}/{len(d)}"
    print(line)
print("\nper-seed overall acc:"); [print(f"  {a:8}", [round(R[a][s]['final']['acc']*100, 2) for s in sorted(R[a])]) for a in R]
print("subsets picked (seed 0):"); [print(f"  {a:8}", R[a][0]["selection"]["per_subset"]) for a in R if 0 in R[a]]
print("epoch history (seed 0, overall acc):"); [print(f"  {a:8}", [round(h['acc']*100, 2) for h in R[a][0]['history']]) for a in R if 0 in R[a]]
