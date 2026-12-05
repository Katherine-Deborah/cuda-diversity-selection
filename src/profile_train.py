"""Step-zero profile of the PyTorch reward-model training step (DistilBERT, src/reward.py) before any CUDA rewrite.
Usage: python src/profile_train.py   (needs data_prof/train2k.jsonl, data_prof/val1k.jsonl; a GPU)
For each of {dropout on/off} x {TF32 off/on}: seconds per effective batch (32 pairs = 4 micro-batches of 8) split into forward / backward / optimizer,
evaluation throughput (pairs/s, current code: batches of 16, unsorted), token padding waste, peak memory.
Prints an epoch-time projection for a 20% budget (25,718 pairs) with val 16,028 + test 8,552 scored every epoch. Writes data_prof/profile_train.json"""
import json, os, time, numpy as np, torch, torch.nn.functional as Fn
import reward as R
rd = lambda f: [json.loads(l) for l in open(f, encoding="utf-8")]
tr, va = R.prep(rd("data_prof/train2k.jsonl")), R.prep(rd("data_prof/val1k.jsonl"))
real = sum(len(a) + len(b) for a, b in tr); pad = 0
for i in range(0, len(tr), R.MICRO): mb = tr[i:i + R.MICRO] if not R.BUCKET else sorted(tr[i // R.EFF_BS * R.EFF_BS:(i // R.EFF_BS + 1) * R.EFF_BS], key=R.plen)[i % R.EFF_BS:][:R.MICRO]; n = max(len(x) for p in mb for x in p); pad += 2 * len(mb) * n
print(f"train tokens real {real} padded {pad} (waste {1 - real / pad:.1%}); mean len {real / (2 * len(tr)):.0f}", flush=True)
sync = torch.cuda.synchronize; out = {}
for drop in (True, False):
    for tf32 in ((False,) if os.environ.get('QUICK') else (False, True)):
        os.environ.pop("NO_DROPOUT", None)
        if not drop: os.environ["NO_DROPOUT"] = "1"
        torch.backends.cuda.matmul.allow_tf32 = tf32; torch.backends.cudnn.allow_tf32 = tf32   # overrides reward.py's TF32 env; BUCKET=1 env adds the length sort
        torch.manual_seed(0); m = R.RM().to("cuda"); opt = torch.optim.AdamW(m.parameters(), lr=5e-5); m.train(); torch.cuda.reset_peak_memory_stats()
        T = dict(fwd=0., bwd=0., opt=0.); nstep = 0
        for s in range(int(os.environ.get('STEPS', 23))):
            b = tr[s * R.EFF_BS:(s + 1) * R.EFF_BS]; b = sorted(b, key=R.plen) if R.BUCKET else b; opt.zero_grad(); f = bw = 0.
            for j in range(0, len(b), R.MICRO):
                sync(); t = time.perf_counter(); a, c = R.scores(m, b[j:j + R.MICRO]); loss = Fn.softplus(-(a - c)).sum() / len(b); sync(); t1 = time.perf_counter()
                loss.backward(); sync(); f += t1 - t; bw += time.perf_counter() - t1
            sync(); t = time.perf_counter(); opt.step(); sync(); o = time.perf_counter() - t
            if s >= 3: T["fwd"] += f; T["bwd"] += bw; T["opt"] += o; nstep += 1
        step = {k: v / nstep for k, v in T.items()}; step["total"] = sum(step.values())
        mem = torch.cuda.max_memory_allocated() / 2**20
        sync(); t = time.perf_counter(); R.margins(m, va[:int(os.environ.get('EVN', 1024))]); sync(); ev = int(os.environ.get('EVN', 1024)) / (time.perf_counter() - t)
        key = f"dropout_{'on' if drop else 'off'}_tf32_{'on' if tf32 else 'off'}"
        ep = 25718 / R.EFF_BS * step["total"]; evs = (16028 + 8552) / ev
        out[key] = dict(step_sec=step, eval_pairs_per_s=ev, peak_mb=mem, proj_train_epoch_s=ep, proj_eval_s=evs, eval_share=evs / (ep + evs))
        print(f"{key}: step {step['total']:.3f}s (fwd {step['fwd']:.3f} bwd {step['bwd']:.3f} opt {step['opt']:.3f}) | eval {ev:.0f} pairs/s | peak {mem:.0f} MB | "
              f"20% epoch: train {ep:.0f}s + eval {evs:.0f}s (eval {evs / (ep + evs):.0%})", flush=True)
        del m, opt; torch.cuda.empty_cache()
json.dump(out, open(f"data_prof/profile_train{os.environ.get('TAG', '')}.json", "w"), indent=1); print("DONE")
