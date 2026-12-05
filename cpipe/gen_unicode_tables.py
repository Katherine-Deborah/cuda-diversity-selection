"""One-time: derive the BERT text-normalization tables from the real HF tokenizer, so the C++ needs no Unicode library.
Writes cpipe/vocab/uni.txt:
  R a b   code points a..b are removed (control/format/unassigned)
  M c h.. code point c is replaced by the hex code points h.. (lowercase, accent strip, CJK spacing, whitespace -> space)
  P a b   code points a..b are punctuation (the pre-tokenizer isolates each one)
Run: python cpipe/gen_unicode_tables.py   (about a minute)"""
from pathlib import Path
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").backend_tokenizer
norm, pre = t.normalizer.normalize_str, t.pre_tokenizer.pre_tokenize_str
R, M, P = [], [], []
def add_range(lst, c):
    if lst and lst[-1][1] == c - 1: lst[-1][1] = c
    else: lst.append([c, c])
for c in range(0x110000):
    if 0xD800 <= c <= 0xDFFF: continue
    ch = chr(c); o = norm(ch)
    if o == "": add_range(R, c)
    elif o != ch: M.append((c, o))
    if o == ch or o:   # punctuation flag is about the normalized output: test each output char on its own
        pass
# punctuation: ask the pre-tokenizer about every character that can appear after normalization
outs = {chr(c) for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF} - {chr(c) for a, b in R for c in range(a, b + 1)}
for ch in sorted(outs):
    if ch.isspace(): continue
    if [w for w, _ in pre("a" + ch + "a")] == ["a", ch, "a"]: add_range(P, ord(ch))
out = Path(__file__).resolve().parent / "vocab" / "uni.txt"
with open(out, "w", encoding="ascii") as f:
    for a, b in R: f.write(f"R {a} {b}\n")
    for c, o in M: f.write(f"M {c} " + " ".join(f"{ord(x):x}" for x in o) + "\n")
    for a, b in P: f.write(f"P {a} {b}\n")
print("remove ranges", len(R), "maps", len(M), "punct ranges", len(P))
