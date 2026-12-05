"""How good is 'group = first human turn'? Writes data/group_analysis.json"""
import json, re, numpy as np
from collections import defaultdict, Counter
rows = [json.loads(l) for s in ("train", "val", "test") for l in open(f"data/{s}.jsonl", encoding="utf-8")]
def first_h(c): return re.split(r"\n\nAssistant:", c.strip(), maxsplit=1)[0]
def root(c):  # (first human turn, first assistant reply); reply is None for single-turn contexts
    t = re.split(r"\n\n(?=Human:|Assistant:)", c.strip())  # [H1, A1, H2, ...]
    return (t[0], t[1] if len(t) > 2 else None)
G = defaultdict(list)
for r in rows: G[r["group"]].append(r)
sz = np.array([len(v) for v in G.values()]); out = dict(n_rows=len(rows), n_groups=len(G))
out["group_size"] = dict(singleton_groups=int((sz == 1).sum()), median=float(np.median(sz)), p90=float(np.percentile(sz, 90)),
                         p99=float(np.percentile(sz, 99)), max=int(sz.max()),
                         rows_in_groups_ge5=int(sz[sz >= 5].sum()), rows_in_groups_ge20=int(sz[sz >= 20].sum()))
out["largest"] = [(len(v), first_h(v[0]["context"])[:70]) for v in sorted(G.values(), key=len, reverse=True)[:8]]
# merged conversations: distinct (first human, first assistant reply) roots inside one group, multi-turn rows only
multi_roots = {g: {root(r["context"]) for r in v if root(r["context"])[1] is not None} for g, v in G.items()}
many = {g for g, s in multi_roots.items() if len(s) >= 2}
out["groups_with_ge2_distinct_conversation_roots"] = len(many)
out["rows_in_those_groups"] = sum(len(G[g]) for g in many)
nroots = np.array([len(s) for s in multi_roots.values() if s]); out["roots_per_group_p99"] = float(np.percentile(nroots, 99)); out["roots_per_group_max"] = int(nroots.max())
# alternative key = (first human, first assistant reply) conversation root; single-turn rows keyed by first human only
alt = Counter(root(r["context"]) for r in rows); out["alt_key_groups"] = len(alt); out["alt_key_max_group"] = max(alt.values())
# the leakage that motivated the re-split: first human turns shared between OFFICIAL train and test rows
src = defaultdict(set)
for r in rows: src[r["group"]].add(r["source"])
both = [g for g, s in src.items() if len(s) == 2]
out["official_train_test_shared_groups"] = len(both)
out["official_test_rows_in_shared_groups"] = sum(1 for r in rows if r["source"] == "test" and r["group"] in set(both))
out["official_test_rows"] = sum(1 for r in rows if r["source"] == "test")
json.dump(out, open("data/group_analysis.json", "w"), indent=1); print(json.dumps(out, indent=1))
