"""One-time setup: write all-MiniLM-L6-v2 weights as one flat float32 file for minilm.cu (q,k,v concatenated per layer).
Order: word, pos, type, emb_ln_g, emb_ln_b, then per layer: wqkv[1152x384], bqkv, wo, bo, ln1_g, ln1_b, w1[1536x384], b1, w2[384x1536], b2, ln2_g, ln2_b.
Run: python cembed/export_weights.py  -> cembed/minilm_weights.bin (about 87 MB, regenerable, not for git)"""
import numpy as np, torch
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu", revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41"); b = m[0].auto_model; c = b.config
assert (c.hidden_size, c.num_hidden_layers, c.num_attention_heads, c.intermediate_size, c.vocab_size, c.max_position_embeddings, c.hidden_act) == (384, 6, 12, 1536, 30522, 512, "gelu"), c
assert c.layer_norm_eps == 1e-12
f = lambda t: t.detach().float().numpy().ravel(); parts = []
e = b.embeddings; parts += [f(e.word_embeddings.weight), f(e.position_embeddings.weight), f(e.token_type_embeddings.weight), f(e.LayerNorm.weight), f(e.LayerNorm.bias)]
for L in b.encoder.layer:
    a, o = L.attention.self, L.attention.output
    parts += [np.concatenate([f(a.query.weight), f(a.key.weight), f(a.value.weight)]), np.concatenate([f(a.query.bias), f(a.key.bias), f(a.value.bias)]),
              f(o.dense.weight), f(o.dense.bias), f(o.LayerNorm.weight), f(o.LayerNorm.bias),
              f(L.intermediate.dense.weight), f(L.intermediate.dense.bias), f(L.output.dense.weight), f(L.output.dense.bias), f(L.output.LayerNorm.weight), f(L.output.LayerNorm.bias)]
w = np.concatenate(parts).astype(np.float32); w.tofile("cembed/minilm_weights.bin"); print("floats:", w.size, "bytes:", w.nbytes)
