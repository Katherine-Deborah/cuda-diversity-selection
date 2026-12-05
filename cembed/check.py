"""Check cembed/minilm.exe against the existing PyTorch embeddings (data3/emb_minilm_train.npz) on the first NP train pairs.
Pipeline under test: cpipe/wordpiece.exe (C++ tokenizer) -> cembed/minilm.exe (CUDA forward). Usage: python cembed/check.py [NP=2000] [extra minilm args, e.g. --tf32]
Writes cembed/check_result.json"""
import json, os, subprocess, sys, numpy as np
NP = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 2000; extra = [a for a in sys.argv[1:] if not a.isdigit()]
rows = []
with open("data3/train.jsonl", encoding="utf-8") as f:
    for _, l in zip(range(NP), f): rows.append(json.loads(l))
z = np.load("data3/emb_minilm_train.npz"); os.makedirs("cembed/tmp", exist_ok=True); res = {}
for key, col, side in (("P", "context", "left"), ("A", "chosen", "right"), ("B", "rejected", "right")):
    open(f"cembed/tmp/{key}.jsonl", "w", encoding="utf-8").write("\n".join(json.dumps(r[col]) for r in rows))
    subprocess.run([os.path.abspath("cpipe/wordpiece.exe"), "cpipe/vocab", f"cembed/tmp/{key}.jsonl", f"cembed/tmp/{key}.tok", side, "8"], check=True, capture_output=True)
    r = subprocess.run([os.path.abspath("cembed/minilm.exe"), "cembed/minilm_weights.bin", f"cembed/tmp/{key}.tok", f"cembed/tmp/{key}.emb", "64"] + extra, check=True, capture_output=True, text=True)
    E = np.fromfile(f"cembed/tmp/{key}.emb", np.float32).reshape(-1, 384); G = z[key][:NP]
    cos = (E * G).sum(1); res[key] = dict(min_cos=float(cos.min()), mean_cos=float(cos.mean()), max_abs_diff=float(np.abs(E - G).max()), nan=int(np.isnan(E).sum()), timing=r.stdout.strip().splitlines())
    print(key, res[key], flush=True)
json.dump(res, open("cembed/check_result.json", "w"), indent=1)
