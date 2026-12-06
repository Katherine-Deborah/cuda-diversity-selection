"""Full-scale pipeline timing, step 0 (not timed): write the clean official-split pool (train minus official-test overlap, 128,592 pairs) as one JSON string per line.
Usage: [N=<limit>] python src/fullscale_prep.py OUTDIR   -> OUTDIR/{P,A,B}.json  (P = context, A = chosen, B = rejected)"""
import json, os, sys
out = sys.argv[1]; N = int(os.environ.get("N", 0)); os.makedirs(out, exist_ok=True)
rows = [r for r in map(json.loads, open("data3/train.jsonl", encoding="utf-8")) if not r["official_overlap"]]
if N: rows = rows[:N]
for k, f in (("P", "context"), ("A", "chosen"), ("B", "rejected")):
    with open(f"{out}/{k}.json", "w", encoding="utf-8") as fh:
        for r in rows: fh.write(json.dumps(r[f], ensure_ascii=False) + "\n")
print(len(rows), "pairs")
