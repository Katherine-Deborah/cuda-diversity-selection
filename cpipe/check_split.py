"""Compare cpipe/out/{train,val,test}.jsonl (C++) with data3/ (Python, read-only): same ids per split, same fields per row."""
import json, sys
from pathlib import Path
root = Path(__file__).resolve().parent.parent
bad = 0
for s in ("train", "val", "test"):
    rd = lambda p: {d["id"]: d for d in map(json.loads, open(p, encoding="utf-8"))}
    py, cx = rd(root / "data3" / f"{s}.jsonl"), rd(root / "cpipe" / "out" / f"{s}.jsonl")
    only_py, only_cx = set(py) - set(cx), set(cx) - set(py)
    diff = {}
    for k in set(py) & set(cx):
        for f in py[k]:
            if py[k][f] != cx[k].get(f): diff.setdefault(f, []).append(k)
    print(f"{s}: python {len(py)} c++ {len(cx)} | only-python {len(only_py)} only-c++ {len(only_cx)} | field mismatches { {f: len(v) for f, v in diff.items()} }")
    for f, v in diff.items(): print("  e.g.", f, v[:3])
    bad += len(only_py) + len(only_cx) + sum(map(len, diff.values()))
print("IDENTICAL" if bad == 0 else f"MISMATCH ({bad})"); sys.exit(bad != 0)
