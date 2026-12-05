"""Pipeline sanity + LR sweep. Writes data/sanity_lr.json (after each step)."""
import sys, json, random; sys.path.insert(0, "src")
import reward as R
rows = {}
for f in ("train", "val"):
    for l in open(f"data/{f}.jsonl", encoding="utf-8"): r = json.loads(l); rows[r["id"]] = r
pool = [rows[i] for i in json.load(open("data/pilot_ids.json"))]
val = random.Random(0).sample([r for r in rows.values() if r["split"] == "val"], 1000); vd = R.prep(val)
out = {}; save = lambda: json.dump(out, open("data/sanity_lr.json", "w"), indent=2)
# 1. shuffled labels: random half of 1000 pairs get chosen/rejected swapped -> no signal, expect ~50% on true val
g = random.Random(1); tr = R.prep(pool[:1000]); tr = [(b, a) if g.random() < .5 else (a, b) for a, b in tr]
out["shuffled_labels_1000"] = R.train(tr, vd, epochs=2); save(); print(out["shuffled_labels_1000"]["history"], flush=True)
# 2. LR sweep on 2,000 pilot pairs; swapped-eval check on the 2e-5 model
td = R.prep(pool)
for lr in (2e-5, 1e-5, 5e-5):
    R.LR = lr; print("== lr", lr, flush=True); res, m = R.train(td, vd, epochs=2, keep=True); out[f"lr{lr}"] = res
    if lr == 2e-5:
        out["swapped_eval_of_lr2e-5"] = R.evaluate(m, [(b, a) for a, b in vd]); print("swapped eval", out["swapped_eval_of_lr2e-5"], flush=True)
    del m; R.torch.cuda.empty_cache(); save()
