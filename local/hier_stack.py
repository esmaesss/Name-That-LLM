"""
Hierarchical (two-level) hybrid stacker vs the flat stacker, honest nested OOF.

Architecture A (flat, current): one 18-way logistic stacker on the 7 readers' log-probs.
Architecture B (hierarchical, "hybrid agents"):
  level 1  router   : 6-way family classifier (claude/gemini/gpt/glm/kimi/qwen) on family-summed reader log-probs
  level 2  experts  : one stacker per multi-member family, trained only on that family's rows, reading only
                      the in-family (renormalised) log-probs of every reader
  combine           : log P(model) = log P(family) + log P(model | family)
  variants          : expert = logistic (C chosen inside) or XGBoost; router = logistic
Architecture C (mixture): average of A and B probabilities, weight chosen on inner folds.
Everything chosen on the 4 training folds of each outer fold; paired prompt-bootstrap CI vs A.
"""
import glob, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
D = Path.home() / "ntl-local" / "data"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); K = len(LAB)
y = tr.model.map(LAB.index).values; g = tr.prompt_id.values
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tr, y, g))
FAMN = ["claude", "gemini", "gpt", "glm", "kimi", "qwen"]
FAM = [[LAB.index(c) for c in LAB if c.startswith(p)] for p in FAMN]
fam_of = np.zeros(K, int)
for f, ids in enumerate(FAM): fam_of[ids] = f
yf = fam_of[y]

def lsm(L): L = L - L.max(1, keepdims=True); return L - np.log(np.exp(L).sum(1, keepdims=True))
RD = []
for f in sorted(glob.glob(str(D / "sid" / "oof__*.npz"))):
    d = np.load(f, allow_pickle=True)
    pos = pd.Series(np.arange(len(d["ids"])), index=d["ids"].astype(str)).loc[tr.id].values
    RD.append(lsm(d["lp"][pos][:, [list(d["labels"].astype(str)).index(c) for c in LAB]].astype(np.float64)))
X_flat = np.hstack(RD)
X_fam = np.hstack([np.stack([np.logaddexp.reduce(L[:, ids], 1) for ids in FAM], 1) for L in RD])
X_in = {f: np.hstack([L[:, ids] - np.logaddexp.reduce(L[:, ids], 1, keepdims=True) for L in RD]) for f, ids in enumerate(FAM) if len(ids) > 1}

def LR(Xa, ya, Xb, C, n):
    s = StandardScaler().fit(Xa); m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(s.transform(Xa), ya)
    out = np.full((len(Xb), n), -30.0); out[:, m.classes_] = m.predict_log_proba(s.transform(Xb)); return out
def XG(Xa, ya, Xb, n):
    cw = len(ya) / (n * np.bincount(ya, minlength=n).clip(1))
    m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6,
                      min_child_weight=2, reg_lambda=3, tree_method="hist", n_jobs=-1, verbosity=0, num_class=n, objective="multi:softprob")
    m.fit(Xa, ya, sample_weight=cw[ya]); return np.log(np.clip(m.predict_proba(Xb), 1e-9, 1))

def hier(a, b, expert, C=0.3):
    out = np.zeros((len(b), K))
    out += LR(X_fam[a], yf[a], X_fam[b], C, 6)[:, fam_of]              # log P(family), broadcast to members
    for f, ids in enumerate(FAM):
        if len(ids) == 1: out[:, ids] += 0.0; continue
        ra = a[yf[a] == f]; ya = np.array([ids.index(v) for v in y[ra]])
        sub = LR(X_in[f][ra], ya, X_in[f][b], C, len(ids)) if expert == "lr" else XG(X_in[f][ra], ya, X_in[f][b], len(ids))
        out[:, ids] += sub
    return out

res = {n: np.zeros((len(tr), K)) for n in ("A flat LR C=0.1", "B hier LR-experts", "B hier XGB-experts", "C mix A+B(lr)", "C mix A+B(xgb)")}
for fo, (a, b) in enumerate(FOLDS):
    A = LR(X_flat[a], y[a], X_flat[b], 0.1, K); res["A flat LR C=0.1"][b] = A
    Bl = hier(a, b, "lr"); Bx = hier(a, b, "xgb"); res["B hier LR-experts"][b] = Bl; res["B hier XGB-experts"][b] = Bx
    inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=fo).split(a, y[a], g[a]))
    oA, oL, oX = (np.zeros((len(a), K)) for _ in range(3))
    for ia, ib in inner:
        oA[ib] = LR(X_flat[a[ia]], y[a[ia]], X_flat[a[ib]], 0.1, K); oL[ib] = hier(a[ia], a[ib], "lr"); oX[ib] = hier(a[ia], a[ib], "xgb")
    for nm, oB, Bb in (("C mix A+B(lr)", oL, Bl), ("C mix A+B(xgb)", oX, Bx)):
        w = max((0, .25, .5, .75, 1), key=lambda w: BA(y[a], np.logaddexp(np.log(1 - w + 1e-12) + lsm(oA), np.log(w + 1e-12) + lsm(oB)).argmax(1)))
        res[nm][b] = np.logaddexp(np.log(1 - w + 1e-12) + lsm(A), np.log(w + 1e-12) + lsm(Bb))
    log(f"fold {fo}", {n: round(BA(y[b], v[b].argmax(1)), 4) for n, v in res.items()})

def ci(pa, pb, B=1000):
    r = np.random.RandomState(0); ug = np.unique(g); by = {k: np.flatnonzero(g == k) for k in ug}; dd = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))]); dd.append(BA(y[ii], pb[ii]) - BA(y[ii], pa[ii]))
    return np.percentile(dd, [2.5, 97.5])
A = res["A flat LR C=0.1"]
for n, v in res.items():
    lo, hi = ci(A.argmax(1), v.argmax(1)); fam_acc = (fam_of[v.argmax(1)] == yf).mean()
    print(f"{n:22s} BA {BA(y, v.argmax(1)):.4f}  CI vs A [{lo:+.4f}, {hi:+.4f}]  family accuracy {fam_acc:.3f}")
