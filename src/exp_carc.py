"""DistilBERT transfer check on the fixed 20k pool (data2), k=2000. Usage: python src/exp_carc.py ARM SEED [--lr 5e-5] [--epochs 2] [--select-only]
ARM: randsrc (source-matched random) | dissim (source-matched random from the most-different half of each subset) | kcenter (plain, random start from SEED) | full (all 20,000 pool pairs)
randsrc/dissim share src/quota.py quotas. Final-epoch model is reported (no checkpoint picking on val). Reports ALL val pairs: overall / helpful-* / harmless-base, ties = 0.5.
Needs data2/{pool.jsonl,val.jsonl,pool_ids.json,emb_minilm_pool.npz}  (bundle made by make_bundle.sh). Writes results2/<arm>_s<seed>.json"""
import json, os, sys, time, numpy as np
from normalize import feat_final
from quota import source_random, source_dissim, quota
arg = lambda f, d: type(d)(sys.argv[sys.argv.index(f) + 1]) if f in sys.argv else d

def report(d, subsets):  # d = r(chosen)-r(rejected) per val pair; ties 0.5
    hit = (d > 0) + 0.5 * (d == 0); help_ = np.array([s.startswith("helpful") for s in subsets])
    return dict(acc=float(hit.mean()), acc_helpful=float(hit[help_].mean()), acc_harmless=float(hit[~help_].mean()), n=len(d), n_helpful=int(help_.sum()), n_harmless=int((~help_).sum()))

if "--selftest" in sys.argv:
    r = report(np.array([1., -1., 0., 2.]), ["helpful-base", "helpful-base", "harmless-base", "harmless-base"])
    assert r == dict(acc=.625, acc_helpful=.5, acc_harmless=.75, n=4, n_helpful=2, n_harmless=2), r; print("report ok"); sys.exit()

ARM, SEED, LR, EPOCHS, K = sys.argv[1], int(sys.argv[2]), arg("--lr", 5e-5), arg("--epochs", 2), 2000
pool = [json.loads(l) for l in open("data2/pool.jsonl", encoding="utf-8")]; ids = json.load(open("data2/pool_ids.json"))
assert [r["id"] for r in pool] == ids and len(ids) == 20000
z = np.load("data2/emb_minilm_pool.npz"); P, A, B = z["P"], z["A"], z["B"]; SUB = np.array([r["subset"] for r in pool]); QD = np.linalg.norm(A - B, axis=1)
t0 = time.time()
if ARM == "randsrc": sel = source_random(SUB, K, SEED)
elif ARM == "dissim": sel = source_dissim(SUB, QD, K, SEED)
elif ARM == "kcenter":
    import random; from kcenter import kcenter; sel = [int(i) for i in kcenter(feat_final(P, A, B), K, start=random.Random(SEED).randrange(len(ids)))]
elif ARM == "full": sel = list(range(len(ids)))
else: sys.exit(f"unknown arm {ARM}")
sel_sec = time.time() - t0; assert len(set(sel)) == len(sel) == (20000 if ARM == "full" else K)
stats = dict(select_sec=sel_sec, mean_diff_norm=float(QD[sel].mean()), mean_diff_norm_pool=float(QD.mean()),
             per_subset={u: int((SUB[sel] == u).sum()) for u in sorted(set(SUB))}, quota_target=quota(SUB, K) if ARM in ("randsrc", "dissim") else None)
print(ARM, SEED, stats, flush=True)
if "--select-only" in sys.argv: sys.exit()

import reward as R                                                         # needs a GPU
val = [json.loads(l) for l in open("data2/val.jsonl", encoding="utf-8")]; print("val pairs:", len(val), flush=True)
res, model = R.train(R.prep([pool[i] for i in sel]), R.prep(val), epochs=EPOCHS, seed=SEED, eval0=False, lr=LR, keep=True)
final = report(R.margins(model, R.prep(val)).numpy(), [r["subset"] for r in val])
out = dict(arm=ARM, seed=SEED, lr=LR, epochs=EPOCHS, selection=stats, selected_ids=[ids[i] for i in sel], final=final, **res)
os.makedirs("results2", exist_ok=True); json.dump(out, open(f"results2/{ARM}_s{SEED}.json", "w"), indent=1)
print(f"{ARM} seed {SEED}: acc {final['acc']:.4f} helpful {final['acc_helpful']:.4f} harmless {final['acc_harmless']:.4f}  ({res['train_sec']:.0f}s)")
