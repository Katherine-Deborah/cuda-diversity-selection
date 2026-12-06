"""Full-scale timing: features x = [p,(a+b)/2,|a-b|], unit-normalised (src/normalize.feat_final), from the three embedding files written by cembed/minilm2.
Usage: python src/fullscale_feat.py DIR TAG  (reads DIR/emb_TAG_{P,A,B}.emb) -> DIR/features.f32.bin; prints FEATURES_SEC and WRITE_SEC"""
import sys, time, numpy as np; sys.path.insert(0, "src")
from normalize import feat_final
d, tag = sys.argv[1], sys.argv[2]; P, A, B = (np.fromfile(f"{d}/emb_{tag}_{k}.emb", np.float32).reshape(-1, 384) for k in "PAB")
t = time.perf_counter(); X = feat_final(P, A, B).astype(np.float32); t1 = time.perf_counter(); X.tofile(f"{d}/features.f32.bin"); t2 = time.perf_counter()
print(f"N {len(X)} D {X.shape[1]}\nFEATURES_SEC {t1 - t:.3f}\nWRITE_SEC {t2 - t1:.3f}")
