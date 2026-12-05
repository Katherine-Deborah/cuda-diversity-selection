"""How much leakage would a plain random-by-row 80/10/10 split cause?
Rows are linked into conversation trees when one row's context = another row's context + one of its replies.
Writes data/leakage_check.json"""
import json, random, re
from collections import defaultdict, Counter
rows = [json.loads(l) for s in ("train", "val", "test") for l in open(f"data/{s}.jsonl", encoding="utf-8")]
n = lambda s: re.sub(r"\s+", " ", s).strip()
ext = defaultdict(list)                       # key of (context + one reply) -> rows that own that continuation
for i, r in enumerate(rows):
    for rep in (r["chosen"], r["rejected"]): ext[n(r["context"]) + "||" + n(rep)].append(i)
par = list(range(len(rows)))
def find(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for i, r in enumerate(rows):
    t = re.split(r"\n\n(?=Human:|Assistant:)", r["context"].strip())   # [H1, A1, H2, ...]
    for j in range(1, len(t) - 1, 2):                                    # every assistant turn inside the context
        key = n("\n\n".join(t[:j])) + "||" + n(re.sub(r"^Assistant:", "", t[j].strip()))
        for a in ext.get(key, ()): par[find(i)] = find(a)
tree = [find(i) for i in range(len(rows))]; size = Counter(tree)
out = dict(n_rows=len(rows), n_trees=len(size), rows_in_multi_row_trees=sum(v for v in size.values() if v > 1),
           trees_multi=sum(1 for v in size.values() if v > 1), max_tree=max(size.values()))
rng = random.Random(0); asg = [("train" if u < .8 else "val" if u < .9 else "test") for u in (rng.random() for _ in rows)]
by = defaultdict(set)
for i, t in enumerate(tree): by[t].add(asg[i])
for s in ("val", "test"):
    idx = [i for i in range(len(rows)) if asg[i] == s]
    out[f"{s}_rows_with_treemate_in_train"] = sum(1 for i in idx if "train" in by[tree[i]] and size[tree[i]] > 1)
    out[f"{s}_rows"] = len(idx)
out["trees_spanning_multiple_splits"] = sum(1 for v in by.values() if len(v) > 1)
json.dump(out, open("data/leakage_check.json", "w"), indent=1); print(json.dumps(out, indent=1))
