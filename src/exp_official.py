"""Official-split DistilBERT run. Usage: python src/exp_official.py N SEED [--lr 5e-5] [--epochs 2] [--no-overlap]
Trains on N random pairs from data3/train (N=0 -> all), validates on data3/val each epoch, scores the OFFICIAL test set ONCE with the final-epoch model (no checkpoint picking).
--no-overlap drops training rows whose prompt group also appears in the official test set. Writes results3/random_n<N>_s<SEED>[_noovl].json"""
import json, os, sys, random, numpy as np
arg = lambda f, d: type(d)(sys.argv[sys.argv.index(f) + 1]) if f in sys.argv else d
N, SEED, LR, EPOCHS, NOOVL = int(sys.argv[1]), int(sys.argv[2]), arg("--lr", 5e-5), arg("--epochs", 2), "--no-overlap" in sys.argv
rd = lambda s: [json.loads(l) for l in open(f"data3/{s}.jsonl", encoding="utf-8")]
def report(d, subsets):  # d = r(chosen)-r(rejected); ties 0.5
    hit = (d > 0) + 0.5 * (d == 0); h = np.array([s.startswith("helpful") for s in subsets])
    return dict(acc=float(hit.mean()), acc_helpful=float(hit[h].mean()), acc_harmless=float(hit[~h].mean()), n=len(d))
tr, val, test = rd("train"), rd("val"), rd("test")
if NOOVL: tr = [r for r in tr if not r["official_overlap"]]
sel = tr if N == 0 else random.Random(SEED).sample(tr, N); print("train pairs:", len(sel), "val:", len(val), "test:", len(test), flush=True)
import reward as R                                                         # needs a GPU
res, model = R.train(R.prep(sel), R.prep(val), epochs=EPOCHS, seed=SEED, eval0=False, lr=LR, keep=True)
fin = {n: report(R.margins(model, R.prep(rs)).numpy(), [r["subset"] for r in rs]) for n, rs in (("val", val), ("test", test))}
out = dict(n=len(sel), seed=SEED, lr=LR, epochs=EPOCHS, no_overlap=NOOVL, selected_ids=[r["id"] for r in sel], final=fin, **res)
os.makedirs("results3", exist_ok=True); json.dump(out, open(f"results3/random_n{N}_s{SEED}{'_noovl' if NOOVL else ''}.json", "w"), indent=1)
print({k: round(v["acc"], 4) for k, v in fin.items()}, f"({res['train_sec']:.0f}s)")
