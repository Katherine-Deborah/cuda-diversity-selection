"""Verify wordpiece.exe against the HF tokenizer on real texts from data3 (read-only), then time both.
Run: python cpipe/check_wordpiece.py [n_pairs_for_match=16028] [n_pairs_for_timing=50000]"""
import json, subprocess, sys, time, collections, os
from pathlib import Path
from transformers import AutoTokenizer
here = Path(__file__).resolve().parent; root = here.parent; exe = str(here / "wordpiece.exe")
tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
os.makedirs(here / "out", exist_ok=True)

def run_cpp(texts, side, threads=8):
    inp, outp = here / "out" / "wp_in.jsonl", here / "out" / "wp_out.txt"
    inp.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in texts), encoding="utf-8")
    msg = subprocess.run([exe, str(here / "vocab"), str(inp), str(outp), side, str(threads)], capture_output=True, text=True, check=True).stdout.strip()
    return [list(map(int, l.split())) for l in outp.read_text().splitlines()], msg

def run_hf(texts, side, batch=True):
    tok.truncation_side = side; t = time.time()
    ids = tok(texts, truncation=True, max_length=256)["input_ids"] if batch else [tok(x, truncation=True, max_length=256)["input_ids"] for x in texts]
    return ids, time.time() - t

def compare(name, texts, side):
    cpp, msg = run_cpp(texts, side); hf, _ = run_hf(texts, side)
    bad = [i for i in range(len(texts)) if cpp[i] != hf[i]]
    print(f"{name} ({side}): {len(texts)} texts, exact match {len(texts) - len(bad)} ({100 * (1 - len(bad) / len(texts)):.3f}%)  | {msg}")
    return bad, cpp, hf

rd = lambda s: [json.loads(l) for l in open(root / "data3" / f"{s}.jsonl", encoding="utf-8")]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 16028
val = rd("val")[:n]
allbad = []
for name, texts, side in (("val contexts", [r["context"] for r in val], "left"), ("val chosen", [r["chosen"] for r in val], "right"), ("val rejected", [r["rejected"] for r in val], "right")):
    bad, cpp, hf = compare(name, texts, side); allbad += [(name, texts[i], cpp[i], hf[i]) for i in bad]
print("mismatches total:", len(allbad))
cls = collections.Counter()
for name, t, c, h in allbad:
    d = next((i for i in range(min(len(c), len(h))) if c[i] != h[i]), min(len(c), len(h)))
    cls[(len(c) != len(h), any(ord(ch) > 127 for ch in t))] += 1
    if sum(cls.values()) <= 5: print("  e.g.", name, "first diff at", d, "cpp", c[max(0, d - 2):d + 3], "hf", h[max(0, d - 2):d + 3], repr(t[:80]))
print("mismatch classes {(length differs, has non-ASCII): count}:", dict(cls))
# edge cases
edge = ["Héllo, WORLD! 你好 don't  x-ray  naïve test", "İstanbul ΣΊΣΥΦΟΣ straße ﬁne", "a​b́c\x00d\tf\r\ng", "😀 emoji 👍🏽 ok", "x" * 150 + " y", "ünïcödé " * 60, "", "   ", "[CLS] [SEP] [MASK] ##ing",
        "Ａｂｃ １２３ ！？", "é é", " line sep", "word" * 40, "a-b_c.d,e;f:g"]
for side in ("left", "right"):
    cpp, _ = run_cpp(edge, side); hf, _ = run_hf(edge, side)
    print(f"edge cases ({side}):", sum(c == h for c, h in zip(cpp, hf)), "/", len(edge), "match", [i for i in range(len(edge)) if cpp[i] != hf[i]])
# timing on a larger set (contexts + chosen + rejected of train pairs)
m = int(sys.argv[2]) if len(sys.argv) > 2 else 50000
tr = rd("train")[:m]; texts = [r["context"] for r in tr] + [r["chosen"] for r in tr] + [r["rejected"] for r in tr]
print(f"timing set: {len(texts)} texts from {m} train pairs")
for th in (1, 8):
    _, msg = run_cpp(texts, "right", th); print("  C++", msg)
_, s = run_hf(texts, "right"); print(f"  HF fast tokenizer, batched (Rust, its default parallelism): {s:.3f} s ({len(texts) / s:.0f} texts/s)")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sub = texts[:20000]; _, s1 = run_hf(sub, "right", batch=False); print(f"  HF fast tokenizer, one text at a time, 20000 texts: {s1:.3f} s ({len(sub) / s1:.0f} texts/s)")
