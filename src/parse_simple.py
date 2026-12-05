"""Simple base data: NO content filters. Reads the 4 HH-RLHF pair subsets directly (so we keep the subset label),
parses chosen/rejected independently, pools official train+test, splits by prompt group (same hash/seed as parse.py).
Pair context = the CHOSEN transcript's context; mismatches with the rejected one are counted, not dropped.
Run: python src/parse_simple.py -> data2/{train,val,test}.jsonl, data2/parse_report.json"""
import gzip, json, sys
from collections import Counter
from pathlib import Path
from huggingface_hub import hf_hub_download
from parse import SEP, group_id, split_of

SUBSETS = ["harmless-base", "helpful-base", "helpful-online", "helpful-rejection-sampled"]

def parse(chosen, rejected):
    ci, ri = chosen.rfind(SEP), rejected.rfind(SEP)
    if ci < 0 or ri < 0: return None
    ctx = chosen[:ci].strip()
    return ctx, chosen[ci + len(SEP):].strip(), rejected[ri + len(SEP):].strip(), chosen[:ci] != rejected[:ri]

if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data2"; out.mkdir(exist_ok=True)
    rows, c = [], Counter()
    for sub in SUBSETS:
        for src in ("train", "test"):
            p = hf_hub_download("Anthropic/hh-rlhf", f"{sub}/{src}.jsonl.gz", repo_type="dataset")
            for i, l in enumerate(gzip.open(p, "rt", encoding="utf-8")):
                ex = json.loads(l); r = parse(ex["chosen"], ex["rejected"]); c["rows"] += 1
                if r is None: c["no_assistant_turn_skipped"] += 1; continue
                ctx, a, b, mism = r; g = group_id(ctx)
                c["context_mismatch_kept"] += mism; c["empty_reply_kept"] += (not a or not b); c["identical_reply_kept"] += (a == b)
                rows.append(dict(id=f"{sub}-{src}-{i}", group=g, split=split_of(g), source=src, subset=sub,
                                 context=ctx, chosen=a, rejected=b))
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    for s, rs in by.items(): (out / f"{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    G = {s: {r["group"] for r in rs} for s, rs in by.items()}
    assert not (G["train"] & G["val"] or G["train"] & G["test"] or G["val"] & G["test"]), "groups leak across splits"
    rep = dict(counts={s: len(r) for s, r in by.items()}, subsets={s: dict(Counter(r["subset"] for r in rs)) for s, rs in by.items()}, notes=dict(c))
    (out / "parse_report.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))
