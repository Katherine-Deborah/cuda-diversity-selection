"""Recover results of the select grid from its per-epoch log lines (the JSON writer crashed after training; the logs hold every epoch's val and test accuracy).
Usage: python src/parse_select_logs.py results3_select/logs   -> prints per-run and per-(method, budget) tables, writes results3_select/summary.json
Each run reports: epochs run, best-val epoch (chosen by VAL only), test at that epoch, test at the final epoch."""
import ast, glob, json, os, re, sys, numpy as np
d = sys.argv[1] if len(sys.argv) > 1 else "results3_select/logs"; runs = []
for f in sorted(glob.glob(os.path.join(d, "*.log"))):
    m = re.match(r"((?:nodrop_)?(?:randsrc|kcenter))_p(\d+)_s(\d+)\.log", os.path.basename(f))
    if not m: continue
    eps, n = [], None
    for l in open(f, encoding="utf-8", errors="ignore"):
        if l.startswith("train pairs:"): n = int(l.split()[2])
        if l.startswith("{'epoch'"): eps.append(ast.literal_eval(l.strip()))
    if not eps: print("no epochs in", f); continue
    b = max(eps, key=lambda e: e["acc"])
    runs.append(dict(method=m[1], pct=int(m[2]), seed=int(m[3]), n=n, epochs_run=len(eps), best_val_epoch=b["epoch"], val_best=b["acc"], test_at_best_val=b["test"]["acc"],
                     test_final=eps[-1]["test"]["acc"], helpful=b["test"]["acc_helpful"], harmless=b["test"]["acc_harmless"], stopped_early=bool(eps[-1].get("stop")), curve=[(e["epoch"], round(e["acc"], 4), round(e["test"]["acc"], 4)) for e in eps]))
print(f"{'method':14} {'%':>3} {'seed':>4} {'pairs':>6} {'ep':>3} {'bestEp':>6} {'val':>7} {'test@bestVal':>12} {'testFinal':>9} {'helpf':>6} {'harml':>6}")
for r in runs: print(f"{r['method']:14} {r['pct']:>3} {r['seed']:>4} {r['n']:>6} {r['epochs_run']:>3} {r['best_val_epoch']:>6} {r['val_best']:7.4f} {r['test_at_best_val']:12.4f} {r['test_final']:9.4f} {r['helpful']:6.3f} {r['harmless']:6.3f}")
print("\nper (method, budget): test accuracy at the val-chosen epoch")
for pct in sorted({r["pct"] for r in runs}):
    out = []
    for me in sorted({r["method"] for r in runs}):
        v = [r["test_at_best_val"] for r in runs if r["method"] == me and r["pct"] == pct]
        if v: out.append(f"{me} {100*np.mean(v):.2f}" + (f" +-{100*np.std(v, ddof=1):.2f} (n={len(v)})" if len(v) > 1 else " (n=1)"))
    print(f"{pct:>3}%  " + "   ".join(out))
json.dump(runs, open(os.path.join(os.path.dirname(d.rstrip('/\\')) or ".", "summary.json"), "w"), indent=1)
