"""Do our own readers add to the TUNED stacker (standardized, C=0.01, the stack_tuning winner)? Nested-free: C fixed from tuning."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.model_selection import StratifiedGroupKFold
D = Path.home() / "ntl-local" / "data"; K_ = Path.home() / "ntl-local" / "k"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); y = tr.model.map(LAB.index).values; g = tr.prompt_id.values
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tr, y, g))
def lsm(L): L = L - L.max(1, keepdims=True); return L - np.log(np.exp(L).sum(1, keepdims=True))
def load(f):
    d = np.load(f, allow_pickle=True); pos = pd.Series(np.arange(len(d["ids"])), index=d["ids"].astype(str)).loc[tr.id.astype(str)].values
    return lsm(d["lp"][pos][:, [list(d["labels"].astype(str)).index(c) for c in LAB]].astype(np.float64))
base = [load(f) for f in sorted(glob.glob(str(D / "sid" / "oof__*.npz")))]
def stack(Ls, C=0.01):
    X = np.hstack(Ls); o = np.zeros((len(tr), len(LAB)))
    for a, b in FOLDS:
        s = StandardScaler().fit(X[a]); o[b] = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(s.transform(X[a]), y[a]).predict_log_proba(s.transform(X[b]))
    return o
def ci(pa, pb, B=1000):
    r = np.random.RandomState(0); ug = np.unique(g); by = {k: np.flatnonzero(g == k) for k in ug}; dd = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))]); dd.append(BA(y[ii], pb[ii]) - BA(y[ii], pa[ii]))
    return np.percentile(dd, [2.5, 97.5])
s7 = stack(base); print(f"tuned 7-reader stack {BA(y, s7.argmax(1)):.4f}", flush=True)
cands = {"NTL-10 4B pool": K_ / "n10" / "reader_noproxy.npz", "NTL-11 4B stage2": K_ / "n11" / "oof_stage2.npz",
         "NTL-13 14B pool": K_ / "n13" / "reader_q14_stage1.npz", "NTL-14 14B stage2": K_ / "n14" / "oof_stage2.npz"}
for n, f in cands.items():
    if not f.exists(): print(n, "missing"); continue
    L = load(f); ok = np.isfinite(L).all(1)
    if not ok.all(): print(n, "incomplete rows", (~ok).sum()); continue
    s8 = stack(base + [L]); lo, hi = ci(s7.argmax(1), s8.argmax(1))
    print(f"+ {n:18s} {BA(y, s8.argmax(1)):.4f}  gain CI [{lo:+.4f}, {hi:+.4f}]", flush=True)
