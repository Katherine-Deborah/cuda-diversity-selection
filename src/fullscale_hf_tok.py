"""Full-scale timing: the Python (HuggingFace fast tokenizer) baseline for the C++ WordPiece tokenizer, same texts, same truncation, plus an id check against the C++ output.
Usage: python src/fullscale_hf_tok.py DIR   (DIR has {P,A,B}.json and the C++ {P,A,B}.tok); prints 'HF_TOKENIZE_SEC <s>' and the match rate on the first 2000 texts per side."""
import json, sys, time
from transformers import AutoTokenizer
d = sys.argv[1]; tok = AutoTokenizer.from_pretrained("cpipe/vocab"); tot = 0.; bad = 0; seen = 0
for k, side in (("P", "left"), ("A", "right"), ("B", "right")):
    texts = [json.loads(l) for l in open(f"{d}/{k}.json", encoding="utf-8")]; tok.truncation_side = side
    t = time.perf_counter(); ids = tok(texts, truncation=True, max_length=256)["input_ids"]; tot += time.perf_counter() - t
    ref = [l.split() for l in open(f"{d}/{k}.tok").read().splitlines()[:2000]]
    bad += sum(list(map(str, a)) != b for a, b in zip(ids[:2000], ref)); seen += len(ref)
print(f"HF_TOKENIZE_SEC {tot:.3f}"); print(f"id match vs C++ on first 2000 per side: {1 - bad / seen:.4f}")
