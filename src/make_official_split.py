"""Official-test split. Reads data2/{train,val,test}.jsonl (all 169,352 rows, uncleaned, `source` = official origin).
test = every official-test row (source=='test', 8,552). val = ~10% of official-train rows, chosen by prompt-group hash (no group in both train and val).
Each train/val row gets official_overlap=True if its prompt group also appears in the official test set (for a decontaminated second report).
Run: python src/make_official_split.py -> data3/{train,val,test}.jsonl, data3/split_report.json"""
import json, hashlib
from pathlib import Path
from parse import SPLIT_SEED
VAL_FRAC = 0.10
root = Path(__file__).resolve().parent.parent; out = root / "data3"; out.mkdir(exist_ok=True)
rows = [json.loads(l) for s in ("train", "val", "test") for l in open(root / "data2" / f"{s}.jsonl", encoding="utf-8")]
assert len({r["id"] for r in rows}) == len(rows) == 169352
u = lambda g: int(hashlib.sha1(f"{SPLIT_SEED}:val:{g}".encode()).hexdigest()[:8], 16) / 16**8
test_groups = {r["group"] for r in rows if r["source"] == "test"}
by = {"train": [], "val": [], "test": []}
for r in sorted(rows, key=lambda r: r["id"]):
    r["split"] = "test" if r["source"] == "test" else "val" if u(r["group"]) < VAL_FRAC else "train"
    r["official_overlap"] = r["split"] != "test" and r["group"] in test_groups
    by[r["split"]].append(r)
G = {s: {r["group"] for r in rs} for s, rs in by.items()}
assert not (G["train"] & G["val"]), "group in both train and val"
assert all(r["source"] == "test" for r in by["test"]) and sum(r["source"] == "test" for s in ("train", "val") for r in by[s]) == 0
for s, rs in by.items(): (out / f"{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
rep = {s: dict(n=len(rs), overlap=sum(r["official_overlap"] for r in rs)) for s, rs in by.items()}
rep["train_val_groups_shared_with_test"] = len(test_groups & (G["train"] | G["val"]))
(out / "split_report.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))
