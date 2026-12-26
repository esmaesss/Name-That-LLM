"""Reader blend of the 0.776 notebook vs alternatives, on 6,486 passages the readers never saw
(aryanawasthiteykik/ntl-frozen-features: only its CSV data is read; its scorer.py is NOT executed, the scoring is
re-implemented here). CPU, seconds. Alternatives are fitted with prompt-grouped CV and scored out of fold."""
import itertools, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

F = Path.home() / "ntl-local/ext/frozen"
rows = pd.read_csv(F / "outside_passages.csv"); t = pd.read_csv(F / "reader_log_probs.csv")
LAB = list(t.columns[2:]); y = rows.model.map({l: i for i, l in enumerate(LAB)}).to_numpy(); g = np.unique(rows.prompt_id, return_inverse=True)[1]
def lsm(z): z = np.asarray(z, float); z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
LP = {r: lsm(x.set_index("id").loc[rows.id, LAB].to_numpy()) for r, x in t.groupby("reader", sort=False)}
def acc(p, r):
    yy = y[r]; n = np.bincount(yy, minlength=len(LAB)); return float((np.bincount(yy[yy == p[r]], minlength=len(LAB))[n > 0] / n[n > 0]).mean())
ALL = np.arange(len(y))
def compare(pa, pc, draws=300, seed=0):
    rng = np.random.default_rng(seed); k = g.max() + 1
    d = np.array([acc(pc, r) - acc(pa, r) for r in (np.flatnonzero(np.isin(g, rng.permutation(k)[:k // 2])) for _ in range(draws))])
    return f"gain {d.mean():+.4f}, wins {(d > 0).sum()}/{draws}"
print("readers", list(LP), "| passages", len(y), "| classes present", len(np.unique(y)))

NB = {"phi4": (0.1184, 0.9482), "q14": (0.154, 1.0122), "mistral": (0.2987, 0.9844), "gemma": (0.2652, 0.9116)}
for r in NB: print(f"  {r:8s} alone {acc(LP[r].argmax(1), ALL):.4f}")
names = list(NB); LT = {r: LP[r] / NB[r][1] for r in names}           # the notebook divides by temp, then weights
def mixp(w): return sum(wi * LT[n] for wi, n in zip(w, names)).argmax(1)
p_nb = mixp([NB[n][0] for n in names]); print("0.776 notebook reader blend:", round(acc(p_nb, ALL), 4))

rng = np.random.default_rng(0); k = g.max() + 1; half = np.isin(g, rng.permutation(k)[:k // 2]); A, B = np.flatnonzero(half), np.flatnonzero(~half)
grid = [w for w in itertools.product(np.arange(0, 1.01, .1), repeat=4) if abs(sum(w) - 1) < 1e-9]
for S, T in ((A, B), (B, A)):
    wb = max(grid, key=lambda w: acc(mixp(w), S))
    print("  weights chosen on one half", np.round(wb, 1), "-> other half", round(acc(mixp(wb), T), 4), "| notebook on that half", round(acc(p_nb, T), 4))

X = np.hstack([LP[n] for n in names])
for C in (0.003, 0.01, 0.03, 0.1, 1.0):
    oof = np.zeros((len(y), len(LAB)))
    for tr, te in GroupKFold(5).split(X, y, g):
        s = StandardScaler().fit(X[tr]); m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(s.transform(X[tr]), y[tr])
        P = np.full((len(te), len(LAB)), -30.0); P[:, m.classes_] = m.predict_log_proba(s.transform(X[te])); oof[te] = P
    print(f"  LR stacker C={C}: {acc(oof.argmax(1), ALL):.4f}   vs notebook blend: {compare(p_nb, oof.argmax(1))}", flush=True)

# ---- fairness check: the bank contains only 12 of 18 classes; the stacker can learn "the other 6 never occur".
present = np.unique(y); mask = np.full(len(LAB), -1e9); mask[present] = 0
p_nb12 = (sum(NB[n][0] * LT[n] for n in names) + mask).argmax(1)
print("\nFAIR: notebook blend restricted to the same 12 classes:", round(acc(p_nb12, ALL), 4))
for C in (0.01, 0.1):
    oof = np.zeros((len(y), len(LAB)))
    for tr, te in GroupKFold(5).split(X, y, g):
        s = StandardScaler().fit(X[tr]); m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(s.transform(X[tr]), y[tr])
        P = np.full((len(te), len(LAB)), -30.0); P[:, m.classes_] = m.predict_log_proba(s.transform(X[te])); oof[te] = P
    print(f"  LR stacker C={C}: {acc(oof.argmax(1), ALL):.4f}   vs 12-class notebook blend: {compare(p_nb12, oof.argmax(1))}")
# per-class bias only (no reader reweighting): fit 12 class offsets on the blend, grouped CV
from scipy.optimize import minimize
blend = sum(NB[n][0] * LT[n] for n in names) + mask; oofb = np.zeros(len(y), int)
for tr, te in GroupKFold(5).split(X, y, g):
    def loss(bias): z = blend[tr] + bias; z = z - z.max(1, keepdims=True); lp = z - np.log(np.exp(z).sum(1, keepdims=True)); w = 1 / np.bincount(y[tr], minlength=len(LAB))[y[tr]]; return -(w * lp[np.arange(len(tr)), y[tr]]).sum() / w.sum()
    bias = minimize(loss, np.zeros(len(LAB)), method="L-BFGS-B").x; oofb[te] = (blend[te] + bias).argmax(1)
print(f"  12-class blend + learned class bias: {acc(oofb, ALL):.4f}   vs 12-class notebook blend: {compare(p_nb12, oofb)}")
