"""BUCKET=1 must not change the maths: same eval margins, same gradients for one step (dropout off). Run: NO_DROPOUT=1 python tests/test_bucket.py (needs a GPU)"""
import os, sys, json, torch, torch.nn.functional as Fn
os.environ["NO_DROPOUT"] = "1"; sys.path.insert(0, "src")
import reward as R
rows = [json.loads(l) for l in open("data/val.jsonl", encoding="utf-8")][:48]; d = R.prep(rows)
torch.manual_seed(0); m = R.RM().to("cuda")
R.BUCKET = False; a = R.margins(m, d); R.BUCKET = True; b = R.margins(m, d)
print("margin max diff", (a - b).abs().max().item()); assert torch.allclose(a, b, atol=1e-4)
def grads(sort):
    m.train(); m.zero_grad(); bt = sorted(d[:32], key=R.plen) if sort else d[:32]
    for j in range(0, 32, R.MICRO):
        x, y = R.scores(m, bt[j:j + R.MICRO]); (Fn.softplus(-(x - y)).sum() / 32).backward()
    return torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
g0, g1 = grads(False), grads(True); rel = ((g0 - g1).norm() / g0.norm()).item()
print("grad rel diff", rel); assert rel < 1e-3; print("OK")
