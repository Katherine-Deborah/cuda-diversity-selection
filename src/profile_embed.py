"""E0: per-stage profile of the embedding stage (MiniLM-L6, PyTorch) on NP random train pairs (3 texts each). Usage: python src/profile_embed.py [NP=20000]
Stages: tokenize | batch+pad | H2D copy | GPU forward | pool+normalize | D2H copy | features. Also: padding waste sorted vs unsorted, C++ tokenizer timing,
end-to-end SentenceTransformer.encode baseline, and a check against the existing embeddings (data3/emb_minilm_train.npz). Writes bench_local/embed_profile" + ("_first" if os.environ.get("FIRST") else "") + ".json"""
import json, sys, time, random, subprocess, os, numpy as np, torch
from sentence_transformers import SentenceTransformer
from normalize import feat_final
NP = int(sys.argv[1]) if len(sys.argv) > 1 else 20000; BS = 64; dev = "cuda"
clk = lambda: subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
tr = [json.loads(l) for l in open("data3/train.jsonl", encoding="utf-8")]
idx = list(range(NP)) if os.environ.get("FIRST") else sorted(random.Random(0).sample(range(len(tr)), NP)); rs = [tr[i] for i in idx]
texts = {"P": [r["context"] for r in rs], "A": [r["chosen"] for r in rs], "B": [r["rejected"] for r in rs]}; side = {"P": "left", "A": "right", "B": "right"}
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev).eval(); tok, bert = m.tokenizer, m[0].auto_model.half() if False else m[0].auto_model
T = dict(tokenize=0., batch_pad=0., h2d=0., forward=0., pool_norm=0., d2h=0.); stat = dict(real=0, padded_sorted=0, padded_unsorted=0, texts=0, clocks=[clk()])
sync = lambda: torch.cuda.synchronize(); E = {}
def add(k, t0): sync(); T[k] += time.perf_counter() - t0
with torch.no_grad():
    w = tok(["warm up"] * 8, return_tensors="pt").to(dev); bert(**w); sync()          # warm-up (CUDA init, cuBLAS handles)
    for key in "PAB":
        tok.truncation_side = side[key]; t = time.perf_counter()
        ids = tok(texts[key], truncation=True, max_length=256, add_special_tokens=True)["input_ids"]; T["tokenize"] += time.perf_counter() - t
        L = np.array([len(x) for x in ids]); order = np.argsort(-L, kind="stable"); n = len(ids); stat["texts"] += n; stat["real"] += int(L.sum())
        stat["padded_unsorted"] += sum(int(L[i:i + BS].max()) * len(L[i:i + BS]) for i in range(0, n, BS))
        out = np.empty((n, 384), np.float32)
        for s in range(0, n, BS):
            b = order[s:s + BS]; t = time.perf_counter(); mx = int(L[b].max()); stat["padded_sorted"] += mx * len(b)
            x = np.zeros((len(b), mx), np.int64); mk = np.zeros((len(b), mx), np.int64)
            for j, i in enumerate(b): x[j, :L[i]] = ids[i]; mk[j, :L[i]] = 1
            T["batch_pad"] += time.perf_counter() - t
            t = time.perf_counter(); xt, mt = torch.from_numpy(x).to(dev), torch.from_numpy(mk).to(dev); add("h2d", t)
            t = time.perf_counter(); h = bert(input_ids=xt, attention_mask=mt).last_hidden_state; add("forward", t)
            t = time.perf_counter(); mf = mt.unsqueeze(-1).float(); e = (h * mf).sum(1) / mf.sum(1).clamp(min=1e-9); e = torch.nn.functional.normalize(e, dim=1); add("pool_norm", t)
            t = time.perf_counter(); out[b] = e.cpu().numpy(); T["d2h"] += time.perf_counter() - t
            if (s // BS) % 100 == 0: stat["clocks"].append(clk())
        E[key] = out
t = time.perf_counter(); X = feat_final(E["P"], E["A"], E["B"]); T["features"] = time.perf_counter() - t
z = np.load("data3/emb_minilm_train.npz"); cos = {k: float((E[k] * z[k][idx]).sum(1).min()) for k in "PAB"}   # staged path vs existing PyTorch embeddings
tot = sum(T.values()); print({k: round(v, 2) for k, v in T.items()}, "total", round(tot, 1), "min cos vs file", cos, flush=True)
# end-to-end baseline: what embed_data3.py does (encode_context / encode_response, batch 64)
from embed import encode_context, encode_response
sync(); t = time.perf_counter(); encode_context(m, texts["P"]); encode_response(m, texts["A"]); encode_response(m, texts["B"]); sync(); base = time.perf_counter() - t
print("encode baseline s:", round(base, 1), flush=True)
# C++ tokenizer on the same contexts (1 and 8 threads), tokenization only
cpp = {}
if os.path.exists("cpipe/wordpiece.exe"):
    os.makedirs("cpipe/tmp", exist_ok=True); open("cpipe/tmp/in.jsonl", "w", encoding="utf-8").write("\n".join(json.dumps(x) for k in "PAB" for x in texts[k]))
    for th in (1, 8):
        t = time.perf_counter(); subprocess.run([os.path.abspath("cpipe/wordpiece.exe"), "cpipe/vocab", "cpipe/tmp/in.jsonl", "cpipe/tmp/out.txt", "right", str(th)], check=True, capture_output=True); cpp[f"{th}_threads_s"] = time.perf_counter() - t
res = dict(pairs=NP, texts=stat["texts"], stage_sec=T, stage_total_sec=tot, encode_baseline_sec=base, cpp_tokenizer=cpp, tokens=dict(real=stat["real"], padded_sorted=stat["padded_sorted"], padded_unsorted=stat["padded_unsorted"],
           waste_sorted=1 - stat["real"] / stat["padded_sorted"], waste_unsorted=1 - stat["real"] / stat["padded_unsorted"]), min_cos_vs_file=cos, gpu_clocks=stat["clocks"][:: max(1, len(stat["clocks"]) // 8)] + [clk()],
           peak_gpu_mb=torch.cuda.max_memory_allocated() / 2**20)
json.dump(res, open("bench_local/embed_profile" + ("_first" if os.environ.get("FIRST") else "") + ".json", "w"), indent=1); print(json.dumps(res, indent=1))
