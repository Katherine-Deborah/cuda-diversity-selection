"""Embed the new pool (20000 train pairs, seed 0) and all val pairs with one encoder. Usage: python src/embed_all.py minilm|bge-small
-> data2/pool_ids.json (once), data2/emb_<enc>_{pool,val}.npz (P=context, A=chosen, B=rejected; unit vectors)"""
import json, random, sys, time, numpy as np
from embed import load, encode_context, encode_response

name = sys.argv[1]; rd = lambda f: [json.loads(l) for l in open(f"data2/{f}.jsonl", encoding="utf-8")]
tr = rd("train"); pool = random.Random(0).sample(tr, 20000); json.dump([r["id"] for r in pool], open("data2/pool_ids.json", "w"))
m = load(name)
for tag, rs in (("pool", pool), ("val", rd("val"))):
    t = time.time()
    np.savez(f"data2/emb_{name}_{tag}.npz", P=encode_context(m, [r["context"] for r in rs]),
             A=encode_response(m, [r["chosen"] for r in rs]), B=encode_response(m, [r["rejected"] for r in rs]))
    print(name, tag, len(rs), f"{time.time()-t:.0f}s", flush=True)
