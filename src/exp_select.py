"""Official-split DistilBERT run on a SELECTED subset. Usage:
  python src/exp_select.py METHOD PCT SEED [--epochs 10] [--patience 2] [--lr 5e-5] [--select-only]
METHOD: random (plain) | randsrc (random, same per-subset counts as k-center) | kcenter (GPU farthest-first on x=[p,(a+b)/2,|a-b|], unit-normalized, start row 0)
PCT: percent of the CLEAN train pool = train pairs whose prompt is NOT in the official test (128,592; 10 -> 12,859).
Early stopping: stop after PATIENCE epochs without a new best VAL accuracy (--patience 0 = off). SEED drives random sampling, head init and shuffling (k-center itself is deterministic).
Val and the official test are scored after EVERY epoch; the JSON reports the final epoch and the epoch chosen by VAL accuracy (never by test).
Writes results3/<method>_p<PCT>_e<EPOCHS>_s<SEED>.json"""
import json, os, sys, random, collections, numpy as np, torch
arg = lambda f, d: type(d)(sys.argv[sys.argv.index(f) + 1]) if f in sys.argv else d
METHOD, PCT, SEED = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); EPOCHS, LR, PAT = arg("--epochs", 10), arg("--lr", 5e-5), arg("--patience", 2)
rd = lambda s: [json.loads(l) for l in open(f"data3/{s}.jsonl", encoding="utf-8")]
def report(d, subsets):  # d = r(chosen)-r(rejected); ties 0.5
    hit = (d > 0) + 0.5 * (d == 0); h = np.array([s.startswith("helpful") for s in subsets])
    return dict(acc=float(hit.mean()), acc_helpful=float(hit[h].mean()), acc_harmless=float(hit[~h].mean()), n=len(d))

def kcenter_gpu(X, k, start=0):  # same rule as src/kcenter.py (squared Euclidean, -1 masks chosen rows); ||x-c||^2 = |x|^2+|c|^2-2x.c
    X = torch.from_numpy(X).cuda(); sq = (X * X).sum(1); sel = torch.empty(k, dtype=torch.long, device="cuda"); sel[0] = start
    d = sq + sq[start] - 2 * (X @ X[start]); d[start] = -1
    for i in range(1, k):
        j = d.argmax(); sel[i] = j; d = torch.minimum(d, sq + sq[j] - 2 * (X @ X[j])); d[j] = -1
    return sel.cpu().tolist()

tr_all, val, test = rd("train"), rd("val"), rd("test"); keep = [i for i, r in enumerate(tr_all) if not r["official_overlap"]]; tr = [tr_all[i] for i in keep]; N = round(PCT / 100 * len(tr))
if METHOD in ("kcenter", "randsrc"):  # greedy order is nested (first 5% of the 20% order == the 5% selection), so one cached order serves every PCT
    CACHE = "data3/kcenter_order_clean.json"  # indices into the clean pool
    if os.path.exists(CACHE) and len(json.load(open(CACHE))) >= N: order = json.load(open(CACHE))
    else:
        from normalize import feat_final
        z = np.load("data3/emb_minilm_train.npz"); assert json.load(open("data3/train_ids.json")) == [r["id"] for r in tr_all]; P, A, B = (z[k][keep] for k in "PAB")
        import time; t = time.time(); order = kcenter_gpu(feat_final(P, A, B), max(N, round(0.2 * len(tr)))); print(f"k-center {len(order)} of {len(tr)}: {time.time()-t:.0f}s", flush=True)
        json.dump(order, open(CACHE + ".tmp", "w")); os.replace(CACHE + ".tmp", CACHE)
    sel = [tr[i] for i in order[:N]]
if METHOD == "randsrc":  # same number of pairs from each subset (helpful-base, ...) as k-center chose
    by = collections.defaultdict(list); [by[r["subset"]].append(r) for r in tr]; g = random.Random(SEED)
    sel = [r for s, c in collections.Counter(r["subset"] for r in sel).items() for r in g.sample(by[s], c)]
elif METHOD == "random": sel = random.Random(SEED).sample(tr, N)
elif METHOD != "kcenter": sys.exit("METHOD must be random | randsrc | kcenter")
comp = dict(collections.Counter(r["subset"] for r in sel)); print("train pairs:", len(sel), comp, flush=True)
if "--select-only" in sys.argv: sys.exit()
import reward as R                                                         # needs a GPU
tdata = R.prep(test)
best = dict(acc=-1, ep=0)
def cb(ep, model, h):
    if h["acc"] > best["acc"]: best.update(acc=h["acc"], ep=ep)
    return dict(test=report(R.margins(model, tdata).numpy(), [r["subset"] for r in test]), stop=bool(PAT) and ep - best["ep"] >= PAT)
res = R.train(R.prep(sel), R.prep(val), epochs=EPOCHS, seed=SEED, eval0=False, lr=LR, on_epoch=cb)
hist = res["history"]; bh = max(hist, key=lambda h: h["acc"])
out = dict(method=METHOD, pct=PCT, n=len(sel), seed=SEED, lr=LR, epochs=EPOCHS, patience=PAT, composition=comp, selected_ids=[r["id"] for r in sel],
           test_final=hist[-1]["test"], test_at_best_val_epoch=bh["test"], best_val_epoch=bh["epoch"], epochs_run=len(hist), **res)
os.makedirs("results3", exist_ok=True); json.dump(out, open(f"results3/{METHOD}_p{PCT:g}_e{EPOCHS}_s{SEED}{os.environ.get('TAG', '')}.json", "w"), indent=1)
print("per-epoch val/test:", [(h["epoch"], round(h["acc"], 4), round(h["test"]["acc"], 4)) for h in hist], "| best val epoch", bh["epoch"], flush=True)
