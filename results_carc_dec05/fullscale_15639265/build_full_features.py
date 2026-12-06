import json
import sys
import numpy as np

sys.path.insert(0, "src")
from normalize import feat_final   # Katherine's feature builder: [p, (a+b)/2, |a-b|], unit-normalized

rows = [json.loads(line) for line in open("data3/train.jsonl", encoding="utf-8")]
ids = json.load(open("data3/train_ids.json"))
assert ids == [r["id"] for r in rows], "train_ids.json does not match train.jsonl"

# same clean pool as src/exp_select.py: train pairs whose prompt is not in the official test
keep = [i for i, r in enumerate(rows) if not r["official_overlap"]]
print("train rows:", len(rows), " clean pool:", len(keep), flush=True)

z = np.load("data3/emb_minilm_train.npz")
P, A, B = (z[name][keep] for name in "PAB")
X = np.ascontiguousarray(feat_final(P, A, B), dtype=np.float32)

norms = np.linalg.norm(X, axis=1)
print("features:", X.shape, X.dtype, " row norm min/max:", norms.min(), norms.max(), flush=True)
assert X.shape == (128592, 1152), "unexpected pool size"

X.tofile("pool_features_128592x1152.f32.bin")
json.dump(keep, open("clean_pool_rows.json", "w"))
print("wrote pool_features_128592x1152.f32.bin", X.nbytes, "bytes")
