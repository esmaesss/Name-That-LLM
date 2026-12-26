"""Does the XGBoost rhythm view add to the strong 7-reader stack (0.666)? Same nested protocol as stack_eval.py."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.model_selection import StratifiedGroupKFold
D = Path.home() / "ntl-local" / "data"; O = Path.home() / "ntl-local" / "out"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); y = tr.model.map(LAB.index).values; g = tr.prompt_id.values
lsm = lambda L: L - L.max(1, keepdims=True) - np.log(np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True))
def load(f):
    d = np.load(f, allow_pickle=True); pos = pd.Series(np.arange(len(d["ids"])), index=d["ids"].astype(str)).loc[tr.id.astype(str)].values
    return lsm(d["lp"][pos][:, [list(d["labels"].astype(str)).index(c) for c in LAB]].astype(float))
R = [load(f) for f in sorted(glob.glob(str(D / "sid" / "oof__*.npz")))]
F = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tr, y, g))
stack = np.zeros((len(tr), 18)); X = np.hstack(R)
for a, b in F: stack[b] = LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced").fit(X[a], y[a]).predict_log_proba(X[b])
names = ["logistic regression", "random forest", "LightGBM", "XGBoost"]
T = np.load(O / "rhythm_tree_probs.npy")
def ci(pa, pb, B=1000):
    r = np.random.RandomState(0); ug = np.unique(g); by = {k: np.flatnonzero(g == k) for k in ug}; d = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))]); d.append(BA(y[ii], pb[ii]) - BA(y[ii], pa[ii]))
    return np.percentile(d, [2.5, 97.5])
print(f"7-reader stack {BA(y, stack.argmax(1)):.4f}")
for n, P in zip(names, T):
    Lt = lsm(np.log(np.clip(P, 1e-9, 1))); out = np.zeros_like(stack); lams = []
    for a, b in F:
        lam = max((0, .05, .1, .2, .3), key=lambda l: BA(y[a], (stack[a] + l * Lt[a]).argmax(1))); lams.append(lam); out[b] = stack[b] + lam * Lt[b]
    lo, hi = ci(stack.argmax(1), out.argmax(1))
    print(f"+ rhythm via {n:20s} {BA(y, out.argmax(1)):.4f}  gain {BA(y, out.argmax(1)) - BA(y, stack.argmax(1)):+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  λ {lams}")
