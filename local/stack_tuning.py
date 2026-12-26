"""
Tune the stacking layer honestly: regularization, normalization, feature engineering, model type,
balanced-accuracy calibration. Everything is chosen INSIDE the training folds (nested) and scored
on the held-out fold, with a paired prompt-bootstrap CI against the current stacker (LR, C=0.1).

Inputs: 7 shared reader OOFs (+ GLM-likelihood agent applied after stacking, as in the base).
Variants (each nested over 5 prompt-grouped outer folds, 4 inner folds):
  V1 regularization  : C chosen from a grid on inner folds
  V2 normalization   : per-reader temperature scaling + standardization before the stacker
  V3 features        : + per-reader entropy, top-2 margin, family masses; reader agreement
  V4 model           : XGBoost stacker (depth/rounds chosen inside) on V3 features
  V5 blend           : average of V3-LR and V4-XGB probabilities
  V6 bias            : per-class log-bias for balanced accuracy, fitted on inner OOF, on top of the best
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
D = Path.home() / "ntl-local" / "data"; OUT = Path.home() / "ntl-local" / "out"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); K = len(LAB)
y = tr.model.map(LAB.index).values; g = tr.prompt_id.values
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tr, y, g))
FAMS = [[c for c in LAB if c.startswith(p)] for p in ("claude", "gemini", "gpt", "glm", "kimi", "qwen")]
GLMF = ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]

def lsm(L): L = L - L.max(1, keepdims=True); return L - np.log(np.exp(L).sum(1, keepdims=True))
RD = []
for f in sorted(glob.glob(str(D / "sid" / "oof__*.npz"))):
    d = np.load(f, allow_pickle=True)
    pos = pd.Series(np.arange(len(d["ids"])), index=d["ids"].astype(str)).loc[tr.id].values
    RD.append(lsm(d["lp"][pos][:, [list(d["labels"].astype(str)).index(c) for c in LAB]].astype(np.float64)))

def temp(L, rows):          # temperature that minimises NLL on `rows`
    grid = np.exp(np.linspace(np.log(0.3), np.log(3), 25))
    return min(grid, key=lambda t: -lsm(L[rows] / t)[np.arange(len(rows)), y[rows]].mean())

def build(rows_fit, norm, eng):
    """Feature matrix for ALL rows; temperatures fitted on rows_fit only."""
    parts = []
    for L in RD:
        Lt = lsm(L / temp(L, rows_fit)) if norm else L
        parts.append(Lt)
        if eng:
            p = np.exp(Lt); srt = np.sort(Lt, 1)
            parts += [-(p * Lt).sum(1, keepdims=True), (srt[:, -1] - srt[:, -2])[:, None],
                      np.stack([np.logaddexp.reduce(Lt[:, [LAB.index(c) for c in fm]], 1) for fm in FAMS], 1)]
    X = np.hstack(parts)
    if eng:
        votes = np.stack([L.argmax(1) for L in RD], 1)
        X = np.hstack([X, np.stack([(votes == k).sum(1) for k in range(K)], 1)])
    return X

def lr(Xa, ya, Xb, C, scale):
    if scale: s = StandardScaler().fit(Xa); Xa, Xb = s.transform(Xa), s.transform(Xb)
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xa, ya).predict_log_proba(Xb)

def xgb(Xa, ya, Xb, depth, n):
    cw = len(ya) / (K * np.bincount(ya, minlength=K)); m = XGBClassifier(n_estimators=n, max_depth=depth, learning_rate=0.05,
         subsample=0.8, colsample_bytree=0.5, min_child_weight=3, reg_lambda=3, tree_method="hist", n_jobs=-1, verbosity=0)
    m.fit(Xa, ya, sample_weight=cw[ya]); return np.log(np.clip(m.predict_proba(Xb), 1e-9, 1))

def inner_pick(a, fn, grid):
    inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=7).split(a, y[a], g[a]))
    def score(p):
        o = np.zeros((len(a), K))
        for ia, ib in inner: o[ib] = fn(a[ia], a[ib], p)
        return BA(y[a], o.argmax(1)), o
    res = {p: score(p) for p in grid}; best = max(res, key=lambda p: res[p][0]); return best, res[best][1]

def fit_bias(Lo, yy, iters=2, grid=np.arange(-1, 1.01, 0.1)):
    b = np.zeros(K)
    for _ in range(iters):
        for k in range(K):
            b[k] = max(grid, key=lambda v: BA(yy, (Lo + np.where(np.arange(K) == k, v, b)).argmax(1)))
    return b

variants = {n: np.zeros((len(tr), K)) for n in ("V0 base LR C=0.1", "V1 tuned C", "V2 +normalize", "V3 +features",
                                                 "V4 XGB stacker", "V5 LR+XGB blend", "V6 +class bias")}
picks = []
for fo, (a, b) in enumerate(FOLDS):
    X0 = build(a, False, False); variants["V0 base LR C=0.1"][b] = lr(X0[a], y[a], X0[b], 0.1, False)
    Cg = (0.01, 0.03, 0.1, 0.3, 1.0)
    c1, _ = inner_pick(a, lambda ia, ib, C: lr(X0[ia], y[ia], X0[ib], C, True), Cg); variants["V1 tuned C"][b] = lr(X0[a], y[a], X0[b], c1, True)
    X2 = build(a, True, False)
    c2, _ = inner_pick(a, lambda ia, ib, C: lr(X2[ia], y[ia], X2[ib], C, True), Cg); variants["V2 +normalize"][b] = lr(X2[a], y[a], X2[b], c2, True)
    X3 = build(a, True, True)
    c3, o3 = inner_pick(a, lambda ia, ib, C: lr(X3[ia], y[ia], X3[ib], C, True), Cg); L3 = lr(X3[a], y[a], X3[b], c3, True); variants["V3 +features"][b] = L3
    xp, o4 = inner_pick(a, lambda ia, ib, p: xgb(X3[ia], y[ia], X3[ib], *p), [(2, 300), (3, 300), (4, 200)]); L4 = xgb(X3[a], y[a], X3[b], *xp)
    variants["V4 XGB stacker"][b] = L4
    L5 = lsm(np.logaddexp(L3, L4)); variants["V5 LR+XGB blend"][b] = L5
    bias = fit_bias(lsm(np.logaddexp(o3, o4)), y[a]); variants["V6 +class bias"][b] = L5 + bias
    picks.append(dict(fold=fo, C1=c1, C2=c2, C3=c3, xgb=xp))
    log(f"fold {fo} done", picks[-1], {n: round(BA(y[b], v[b].argmax(1)), 4) for n, v in variants.items()})

# GLM agent after stacking (same nested procedure as the base), to compare like with like
def in_family(L, gi, Le, lam):
    L = L.copy(); mass = np.logaddexp.reduce(L[:, gi], axis=1, keepdims=True)
    L[:, gi] = mass + lsm((1 - lam) * (L[:, gi] - mass) + lam * Le); return L
def with_glm(S):
    if not (OUT / "lik_glmfable.npy").exists(): return S
    lik = lsm(np.load(OUT / "lik_glmfable.npy")); gi = [LAB.index(c) for c in GLMF]; o = S.copy()
    for a, b in FOLDS:
        lam = max((0, .25, .5, .75), key=lambda l: BA(y[a], in_family(S[a], gi, lik[a], l).argmax(1)))
        o[b] = in_family(S[b], gi, lik[b], lam)
    return o

def ci(pa, pb, B=1000):
    r = np.random.RandomState(0); ug = np.unique(g); by = {k: np.flatnonzero(g == k) for k in ug}; dd = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))]); dd.append(BA(y[ii], pb[ii]) - BA(y[ii], pa[ii]))
    return np.percentile(dd, [2.5, 97.5])

base0 = variants["V0 base LR C=0.1"]; g0 = with_glm(base0); rows = []
for n, v in variants.items():
    gv = with_glm(v); lo, hi = ci(base0.argmax(1), v.argmax(1)); lo2, hi2 = ci(g0.argmax(1), gv.argmax(1))
    rows.append(dict(variant=n, stack=round(BA(y, v.argmax(1)), 4), ci=f"[{lo:+.4f}, {hi:+.4f}]",
                     with_glm=round(BA(y, gv.argmax(1)), 4), ci_glm=f"[{lo2:+.4f}, {hi2:+.4f}]"))
print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(picks).to_string(index=False))
