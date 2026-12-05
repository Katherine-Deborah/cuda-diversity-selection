"""Setup for cembed/distil.cu (DistilBERT reward-model forward). Run from the repo root:  python cembed/export_distil.py [DATA.jsonl] [N_PAIRS]
Builds the reward model exactly as src/reward.py does (pretrained DistilBERT + scalar head, seed 0), then writes
  cembed/distil_weights.bin       flat float32 weights (order = distil.cu: word, pos, emb LN, 6 x layer, head w, head b; q,k,v concatenated)   [~270 MB, not for git]
  cembed/data/distil_tokens.txt   2 lines per pair: chosen sequence then rejected sequence (reward.encode)
  cembed/data/distil_golden.npy   PyTorch fp32 rewards for every sequence (the check for distil.cu)
and times the PyTorch scorers (current code path vs length-sorted batches, fp32 and TF32) -> cembed/out/torch_eval.json."""
import json, os, sys, time, numpy as np, torch
sys.path.insert(0, "src"); import reward as R
path = sys.argv[1] if len(sys.argv) > 1 else "data3/val.jsonl"; N = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
rows = [json.loads(l) for l in open(path, encoding="utf-8")][:N]; N = len(rows); print("pairs", N, flush=True)
torch.manual_seed(0); m = R.RM().eval(); e = m.enc; c = e.config
assert (c.dim, c.n_layers, c.n_heads, c.hidden_dim, c.vocab_size, c.max_position_embeddings) == (768, 6, 12, 3072, 30522, 512), c
f = lambda t: t.detach().float().cpu().numpy().ravel(); parts = [f(e.embeddings.word_embeddings.weight), f(e.embeddings.position_embeddings.weight), f(e.embeddings.LayerNorm.weight), f(e.embeddings.LayerNorm.bias)]
for L in e.transformer.layer:
    a = L.attention
    parts += [np.concatenate([f(a.q_lin.weight), f(a.k_lin.weight), f(a.v_lin.weight)]), np.concatenate([f(a.q_lin.bias), f(a.k_lin.bias), f(a.v_lin.bias)]), f(a.out_lin.weight), f(a.out_lin.bias),
              f(L.sa_layer_norm.weight), f(L.sa_layer_norm.bias), f(L.ffn.lin1.weight), f(L.ffn.lin1.bias), f(L.ffn.lin2.weight), f(L.ffn.lin2.bias), f(L.output_layer_norm.weight), f(L.output_layer_norm.bias)]
parts += [f(m.head.weight), f(m.head.bias)]
w = np.concatenate(parts).astype(np.float32); w.tofile("cembed/distil_weights.bin"); print("weights floats", w.size, flush=True)
os.makedirs("cembed/data", exist_ok=True); os.makedirs("cembed/out", exist_ok=True)
data = R.prep(rows); seqs = [s for p in data for s in p]
with open("cembed/data/distil_tokens.txt", "w") as fo:
    for s in seqs: fo.write(" ".join(map(str, s)) + "\n")
print("sequences", len(seqs), "max len", max(map(len, seqs)), "mean len", np.mean(list(map(len, seqs))), flush=True)

@torch.no_grad()
def score_sorted(model, bs):  # length-sorted padded batches; timed from host token lists to host scores (like distil.cu)
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i])); out = np.zeros(len(seqs), np.float32)
    torch.cuda.synchronize(); t = time.perf_counter()
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]; ids, msk = R.batchify([seqs[i] for i in idx]); out[idx] = model(ids, msk).float().cpu().numpy()
    torch.cuda.synchronize(); return out, time.perf_counter() - t
m = m.cuda(); res = {}
torch.backends.cuda.matmul.allow_tf32 = False; score_sorted(m, 64)   # warm-up
gold, t = score_sorted(m, 64); res["torch_sorted_fp32_b64_s"] = t; np.save("cembed/data/distil_golden.npy", gold); print(f"torch sorted fp32 b64: {t:.2f}s ({N / t:.0f} pairs/s)", flush=True)
for bs in (64, 256):
    torch.backends.cuda.matmul.allow_tf32 = True; _, t = score_sorted(m, bs); res[f"torch_sorted_tf32_b{bs}_s"] = t; print(f"torch sorted tf32 b{bs}: {t:.2f}s ({N / t:.0f} pairs/s)", flush=True)
torch.backends.cuda.matmul.allow_tf32 = False; K = min(N, 2048)   # current code path (reward.margins: unsorted batches of 16 pairs), first K pairs
for tf in (False, True):
    torch.backends.cuda.matmul.allow_tf32 = tf; torch.cuda.synchronize(); t = time.perf_counter(); R.margins(m, data[:K]); torch.cuda.synchronize(); dt = time.perf_counter() - t
    res[f"torch_current_{'tf32' if tf else 'fp32'}_pairs_per_s"] = K / dt; print(f"torch current path ({'tf32' if tf else 'fp32'}): {K / dt:.0f} pairs/s", flush=True)
res["n_pairs"] = N; json.dump(res, open("cembed/out/torch_eval.json", "w"), indent=1); print("DONE")
