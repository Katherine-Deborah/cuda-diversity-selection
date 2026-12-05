"""Build the 10%-of-full-train selections (k=13,569) for the DistilBERT check -> data2/sel13569_{randsrc,dissim,kcenter}.jsonl (selected train rows only).
kcenter comes from the local CUDA run (bench_local/full_cuda_out.txt, start row 0). Seed 0 for the random-based arms."""
import json, sys, numpy as np
from quota import source_random, source_dissim
K = 13569
ids = json.load(open("data2/train_ids.json")); rows = [json.loads(l) for l in open("data2/train.jsonl", encoding="utf-8")]
assert [r["id"] for r in rows] == ids and len(ids) == 135694
SUB = np.array([r["subset"] for r in rows]); z = np.load("data2/emb_minilm_train.npz"); QD = np.linalg.norm(z["A"] - z["B"], axis=1)
kc = [int(i) for i in open("bench_local/full_cuda_out.txt").read().split("Selected indices:")[1].split()]
for arm, sel in (("randsrc", source_random(SUB, K, 0)), ("dissim", source_dissim(SUB, QD, K, 0)), ("kcenter", kc)):
    assert len(sel) == len(set(sel)) == K
    with open(f"data2/sel{K}_{arm}.jsonl", "w", encoding="utf-8") as f:
        for i in sel: f.write(json.dumps(rows[i]) + "\n")
    print(arm, {u: int((SUB[sel] == u).sum()) for u in sorted(set(SUB))}, "mean ||A-B||", round(float(QD[sel].mean()), 3), "(all", round(float(QD.mean()), 3), ")")
