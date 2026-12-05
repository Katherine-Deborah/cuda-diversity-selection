"""Check distil.cu scores against the PyTorch golden rewards. Usage: python cembed/compare_distil.py  (reads cembed/out/distil_<tag>.bin and cembed/data/distil_golden.npy)
Per run: max |score diff|, the same relative to the score spread, and for pairs (line 2i = chosen, 2i+1 = rejected): margin sign agreement and accuracy vs PyTorch."""
import glob, os, json, numpy as np
g = np.load("cembed/data/distil_golden.npy"); sd = float(g.std()); mg = g[0::2] - g[1::2]; res = {}
acc = lambda d: float(((d > 0) + 0.5 * (d == 0)).mean())
print(f"golden: n={len(g)}  score std {sd:.4f}  accuracy {acc(mg):.4f}")
print(f"{'run':16} {'max|diff|':>10} {'diff/std':>9} {'sign agree':>11} {'accuracy':>9}")
for f in sorted(glob.glob("cembed/out/distil_*.bin")):
    s = np.fromfile(f, np.float32); t = os.path.basename(f)[7:-4]
    if len(s) != len(g): print(t, "size mismatch", len(s), len(g)); continue
    m = s[0::2] - s[1::2]; md = float(np.abs(s - g).max()); res[t] = dict(max_abs_diff=md, rel=md / sd, sign_agree=float(((m > 0) == (mg > 0)).mean()), acc=acc(m))
    print(f"{t:16} {md:10.2e} {md / sd:9.2e} {res[t]['sign_agree']:11.4f} {res[t]['acc']:9.4f}")
json.dump(res, open("cembed/out/distil_compare.json", "w"), indent=1)
