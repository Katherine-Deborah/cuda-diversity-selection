"""Build data3/emb_minilm_{train,val,test}.npz (P,A,B unit vectors, row order = data3/<split>.jsonl) + data3/<split>_ids.json.
Reuses data2 embeddings (same text, same encoder) for the 152,470 rows already embedded; embeds only the rest. Spot-checks 300 reused rows.
Run: python src/embed_data3.py"""
import json, time, numpy as np
from embed import load, encode_context, encode_response
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
have = {}                                           # id -> (P, A, B), from data2
for s in ("train", "val"):
    ids = rd_ids = [r["id"] for r in rd(f"data2/{s}.jsonl")]; z = np.load(f"data2/emb_minilm_{s}.npz")
    P, A, B = z["P"], z["A"], z["B"]; assert len(ids) == len(P) == len(A) == len(B)
    for i, k in enumerate(ids): have[k] = (P[i], A[i], B[i])
print("reusable embeddings:", len(have), flush=True)
splits = {s: rd(f"data3/{s}.jsonl") for s in ("train", "val", "test")}
new = [r for rs in splits.values() for r in rs if r["id"] not in have]
print("to embed:", len(new), flush=True); m = load("minilm"); t = time.time()
if new:
    E = [f(m, [r[c] for r in new]).astype(np.float32) for f, c in ((encode_context, "context"), (encode_response, "chosen"), (encode_response, "rejected"))]
    for i, r in enumerate(new): have[r["id"]] = (E[0][i], E[1][i], E[2][i])
print(f"embedded {len(new)} in {time.time()-t:.0f}s", flush=True)
rs = [r for r in splits["train"][:6000:20]]          # 300 reused train rows, re-embedded fresh
fresh = [f(m, [r[c] for r in rs]) for f, c in ((encode_context, "context"), (encode_response, "chosen"), (encode_response, "rejected"))]
cos = min(float((fresh[j][i] * have[r["id"]][j]).sum()) for i, r in enumerate(rs) for j in range(3))
print("min cosine, reused vs fresh (300 rows x 3):", cos); assert cos > 0.999
for s, rs in splits.items():
    np.savez(f"data3/emb_minilm_{s}.npz", **{k: np.stack([have[r["id"]][j] for r in rs]) for j, k in enumerate("PAB")})
    json.dump([r["id"] for r in rs], open(f"data3/{s}_ids.json", "w")); print(s, len(rs), flush=True)
