"""Embed ALL train pairs (135,694) with one encoder: python src/embed_train.py minilm -> data2/train_ids.json, data2/emb_<enc>_train.npz (P,A,B unit vectors, row order = train.jsonl)"""
import json, sys, time, numpy as np
from embed import load, encode_context, encode_response
name = sys.argv[1]; rs = [json.loads(l) for l in open("data2/train.jsonl", encoding="utf-8")]
json.dump([r["id"] for r in rs], open("data2/train_ids.json", "w")); m = load(name); t = time.time(); out = {}
for k, f, col in (("P", encode_context, "context"), ("A", encode_response, "chosen"), ("B", encode_response, "rejected")):
    out[k] = f(m, [r[col] for r in rs]).astype(np.float32); print(name, k, len(rs), f"{time.time()-t:.0f}s", flush=True)
np.savez(f"data2/emb_{name}_train.npz", **out)
