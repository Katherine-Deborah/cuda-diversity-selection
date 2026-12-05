"""Main experiment: k-center vs random subsets (k=2000) from a fixed 20,000-pair pool. Usage: python src/main_compare.py <seed>
Pool + embeddings are built once (data/main_pool_ids.json, data/main_emb.npz) and reused.
Per seed: random subset draw, k-center start row and training randomness change; pool, val/test split do not.
Writes data/main_compare_seed<seed>.json after each method."""
import json, os, random, sys, time, numpy as np, torch
from normalize import feat_final
from kcenter import kcenter
import reward as R

N, K, EPOCHS, SEED = 20000, 2000, 2, int(sys.argv[1])
rows = {}
for f in ("train", "val"):
    for l in open(f"data/{f}.jsonl", encoding="utf-8"): r = json.loads(l); rows[r["id"]] = r
train_rows = [r for r in rows.values() if r["split"] == "train"]
pool = random.Random(0).sample(train_rows, N)          # pool fixed for all seeds
json.dump([r["id"] for r in pool], open("data/main_pool_ids.json", "w"))

if not os.path.exists("data/main_emb.npz"):             # embed once: MiniLM, context left-truncated, replies right-truncated
    from embed import load, encode_context, encode_response
    t = time.time(); m = load("minilm")
    P = encode_context(m, [r["context"] for r in pool]); A = encode_response(m, [r["chosen"] for r in pool]); B = encode_response(m, [r["rejected"] for r in pool])
    np.savez("data/main_emb.npz", P=P, A=A, B=B); del m; torch.cuda.empty_cache(); print(f"embedded pool in {time.time()-t:.0f}s", flush=True)
z = np.load("data/main_emb.npz"); F = feat_final(z["P"], z["A"], z["B"])
assert F.shape == (N, 1152) and np.isfinite(F).all()

start = random.Random(SEED).randrange(N)
t = time.time(); kc = kcenter(F, K, start=start); print(f"k-center (start row {start}) in {time.time()-t:.0f}s", flush=True)
rnd = random.Random(SEED).sample(range(N), K)
assert len(set(kc)) == K and len(set(rnd)) == K
val = [r for r in rows.values() if r["split"] == "val"]; print("val pairs:", len(val), flush=True)
vd = R.prep(val)
out = dict(seed=SEED, N=N, k=K, kcenter_start=start, kcenter_random_overlap=len(set(kc) & set(rnd)),
           prompt_groups_kcenter=len({pool[i]["group"] for i in kc}), prompt_groups_random=len({pool[i]["group"] for i in rnd}))
for name, ix in (("random", rnd), ("kcenter", kc)):
    print("==", name, flush=True); t = time.time()
    out[name] = R.train(R.prep([pool[i] for i in ix]), vd, epochs=EPOCHS, seed=SEED, eval0=False)
    out[name]["total_sec"] = time.time() - t
    json.dump(out, open(f"data/main_compare_seed{SEED}.json", "w"), indent=2)
print("done", flush=True)
