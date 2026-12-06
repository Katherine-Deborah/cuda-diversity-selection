"""PyTorch baseline for the CUDA MiniLM forward (cembed/minilm.cu), same inputs and same protocol.
Inputs: cembed/data/{P,A,B}.tok (token ids, one text per line, 20,000 pairs), model in cembed/hf_minilm.
Protocol (matches minilm.cu): length-sorted padded batches, timed from host token lists to host embeddings
(padding + H2D + forward + mean-pool + normalize + D2H), one warm-up batch excluded.
Configs: fp32, tf32, fp16 x batch 64/256. Prints a table, writes cembed/out/torch_baseline.json, saves fp32_b64 embeddings for a sanity check."""
import json, os, sys, time, numpy as np, torch
from transformers import AutoModel
dev = "cuda"; print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
base = AutoModel.from_pretrained("cembed/hf_minilm").eval().to(dev)
N = int(os.environ.get("N", 20000))
DATA, TAG = os.environ.get("DATA", "cembed/data"), os.environ.get("TAG", "")   # DATA/TAG: run on other token files without touching the 20k outputs (TAG also skips the golden check)
tk = {k: [list(map(int, l.split())) for l in list(open(f"{DATA}/{k}.tok"))[:N]] for k in "PAB"}
G = None if TAG else np.load("cembed/data/golden_4000.npz"); os.makedirs("cembed/out", exist_ok=True)

@torch.inference_mode()
def run(model, toks, bs, dtype):
    n = len(toks); order = sorted(range(n), key=lambda i: -len(toks[i])); out = np.zeros((n, 384), np.float32)
    def batch(idx):
        S = len(toks[idx[0]]); ids = np.zeros((len(idx), S), np.int64); m = np.zeros((len(idx), S), np.int64)
        for r, i in enumerate(idx): ids[r, :len(toks[i])] = toks[i]; m[r, :len(toks[i])] = 1
        ids, m = torch.from_numpy(ids).to(dev), torch.from_numpy(m).to(dev)
        h = model(input_ids=ids, attention_mask=m).last_hidden_state.float()
        mf = m.unsqueeze(-1).float(); e = (h * mf).sum(1) / mf.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(e, dim=1).cpu().numpy()
    batch(order[:bs]); torch.cuda.synchronize()          # warm-up, excluded
    t0 = time.perf_counter()
    for s in range(0, n, bs):
        idx = order[s:s + bs]; out[idx] = batch(idx)
    torch.cuda.synchronize(); return time.perf_counter() - t0, out

res = {}
for mode in ("fp32", "tf32", "fp16"):
    torch.backends.cuda.matmul.allow_tf32 = mode == "tf32"; torch.backends.cudnn.allow_tf32 = mode == "tf32"
    model = base.half() if mode == "fp16" else base.float()
    for bs in (64, 256):
        t = {}
        for k in "PAB":
            t[k], E = run(model, tk[k], bs, mode)
            if mode == "fp32" and bs == 64 and not TAG: E.tofile(f"cembed/out/torchfp32_b64_{k}.emb")
            if mode != "fp32" or bs != 64: pass
        tot = sum(t.values()); res[f"{mode}_b{bs}"] = dict(P=t["P"], A=t["A"], B=t["B"], total=tot, texts_per_s=3 * N / tot)
        print(f"{mode} batch {bs}: P {t['P']:.2f}s A {t['A']:.2f}s B {t['B']:.2f}s total {tot:.2f}s ({3 * N / tot:.0f} texts/s)", flush=True)
json.dump(res, open(f"cembed/out/torch_baseline{TAG}.json", "w"), indent=1)
if TAG: print("DONE"); sys.exit(0)
# sanity: fp32 b64 vs golden (first 4000 rows)
E = {k: np.fromfile(f"cembed/out/torchfp32_b64_{k}.emb", np.float32).reshape(-1, 384)[:4000] for k in "PAB"}
m = min(N, 4000); print("fp32 b64 vs golden: min cos", min(float((E[k][:m] * G[k][:m]).sum(1).min()) for k in "PAB"))
print("DONE")
