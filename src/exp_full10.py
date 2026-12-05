"""DistilBERT on a pre-selected 10% of full train (13,569 pairs). Usage: python src/exp_full10.py ARM SEED [--check]   ARM: randsrc|dissim|kcenter
Needs data2/sel13569_<ARM>.jsonl and data2/val.jsonl. Same recipe as exp_carc.py (lr 5e-5, 2 epochs, final-epoch model, all val pairs, ties 0.5). Writes results2/full10_<ARM>_s<SEED>.json"""
import json, os, sys, numpy as np
ARM, SEED = sys.argv[1], int(sys.argv[2])
tr = [json.loads(l) for l in open(f"data2/sel13569_{ARM}.jsonl", encoding="utf-8")]; assert len(tr) == 13569 and len({r["id"] for r in tr}) == 13569
val = [json.loads(l) for l in open("data2/val.jsonl", encoding="utf-8")]; print(ARM, SEED, "train", len(tr), "val", len(val), flush=True)
if "--check" in sys.argv: sys.exit()
import reward as R
res, model = R.train(R.prep(tr), R.prep(val), epochs=2, seed=SEED, eval0=False, lr=5e-5, keep=True)
d = R.margins(model, R.prep(val)).numpy(); hit = (d > 0) + 0.5 * (d == 0); h = np.array([r["subset"].startswith("helpful") for r in val])
final = dict(acc=float(hit.mean()), acc_helpful=float(hit[h].mean()), acc_harmless=float(hit[~h].mean()), n=len(d))
os.makedirs("results2", exist_ok=True); json.dump(dict(arm=ARM, seed=SEED, k=13569, final=final, **res), open(f"results2/full10_{ARM}_s{SEED}.json", "w"), indent=1)
print(f"full10 {ARM} seed {SEED}: acc {final['acc']:.4f} helpful {final['acc_helpful']:.4f} harmless {final['acc_harmless']:.4f} ({res['train_sec']:.0f}s)")
