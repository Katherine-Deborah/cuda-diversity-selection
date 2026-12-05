import sys, json, numpy as np
from sklearn.linear_model import LogisticRegression
tz, vz = np.load("../data2/emb_minilm_train.npz"), np.load("../data2/emb_minilm_val.npz")
D = tz["A"] - tz["B"]; Dv = vz["A"] - vz["B"]
sel = [int(i) for i in open(sys.argv[1]).read().split("Selected indices:")[1].split()]
assert len(sel) == len(set(sel)) == int(sys.argv[2])
X = np.vstack([D[sel], -D[sel]]); y = np.r_[np.ones(len(sel)), np.zeros(len(sel))]
w = LogisticRegression(C=1.0, fit_intercept=False, max_iter=300).fit(X, y).coef_[0]; s = Dv @ w
print("k-center frozen-head val acc:", round(float(((s > 0) + 0.5 * (s == 0)).mean()) * 100, 2), "k =", len(sel))
