"""
Combine the generalist with any saved experts and compare architectures.

Inputs (all out-of-fold on the 2,699 official rows, same 5 prompt-grouped folds):
  out/bench_L_base.npy      generalist 18-way log-probs            (bench.py)
  out/deep_<group>.npy      deep expert log P(label | group)        (deep_expert.py)
Experts plug in like functions in a program: each answers one narrow question
("which sibling of this group?"); the architecture decides how their answers flow.

Architectures (same as bench.py, so results are comparable):
  E  soft in-family   group mass from the generalist, split inside the group blended
  A  cascade          router = generalist's top label; only its group's expert is called
  C  gated            expert weight grows with the generalist's confidence in the group
  B  stacking         a meta-classifier learns how much to trust every expert
All blend weights are chosen on 4 folds and applied on the 5th (nested, no peeking).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

DATA = Path.home() / "ntl-local" / "data"
OUT = Path.home() / "ntl-local" / "out"
GROUPS = {
    "gemini": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "gpt56": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "glmfable": ["claude-fable-5", "glm-5.3", "glm-5.3-flash"],
    "claude2": ["claude-opus-4-8", "claude-sonnet-5"],
    "gpt55qwen": ["gpt-5.5", "qwen3.8-max"],
}

train = pd.read_csv(DATA / "train.csv")
LABELS = sorted(train.model.unique())
K = len(LABELS)
y = train.model.map({c: i for i, c in enumerate(LABELS)}).values
groups = train.prompt_id.values
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(train, y, groups))


def lsm(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


L_base = lsm(np.load(OUT / "bench_L_base.npy"))
EXPERTS = {}
import sys
# Which agent kinds to load: deep_ (DeBERTa), lik_ (likelihood). Several agents for the same
# group are averaged in log space (a small "committee" inside the group).
KINDS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["deep", "lik"]
loaded = []
for name, labs in GROUPS.items():
    Ls = [lsm(np.load(OUT / f"{k}_{name}.npy")) for k in KINDS if (OUT / f"{k}_{name}.npy").exists()]
    if Ls:
        EXPERTS[tuple(LABELS.index(c) for c in labs)] = lsm(sum(Ls) / len(Ls))
        loaded.append(f"{name}({len(Ls)})")
print("agents loaded:", loaded)


def soft_family(L, ex, lam):
    L = L.copy()
    for g, Le in ex.items():
        g = list(g)
        mass = np.logaddexp.reduce(L[:, g], axis=1, keepdims=True)
        L[:, g] = mass + lsm((1 - lam) * (L[:, g] - mass) + lam * Le)
    return L


def cascade(L, ex, lam):
    Ls, top, out = soft_family(L, ex, lam), L.argmax(1), L.copy()
    for g in ex:
        r = np.isin(top, list(g))
        out[r] = Ls[r]
    return out


def gated(L, ex, lam, tau=0.5):
    L = L.copy()
    for g, Le in ex.items():
        g = list(g)
        mass = np.logaddexp.reduce(L[:, g], axis=1, keepdims=True)
        gate = np.clip((np.exp(mass) - tau) / (1 - tau), 0, 1) * lam
        L[:, g] = mass + lsm((1 - gate) * (L[:, g] - mass) + gate * Le)
    return L


def stacking(L, ex):
    feats = [L]
    for g, Le in ex.items():
        E = np.zeros((len(L), K))
        E[:, list(g)] = Le
        feats.append(E)
    F = np.hstack(feats)
    out = np.zeros_like(L)
    for a, b in FOLDS:
        out[b] = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(F[a], y[a]).predict_log_proba(F[b])
    return out


def nested(fn, L, ex, grid=(0.25, 0.5, 0.75, 1.0)):
    out, picks = np.zeros_like(L), []
    for a, b in FOLDS:
        sub = lambda rows, lam: fn(L[rows], {g: e[rows] for g, e in ex.items()}, lam)
        lam = grid[int(np.argmax([balanced_accuracy_score(y[a], sub(a, l).argmax(1)) for l in grid]))]
        picks.append(lam)
        out[b] = sub(b, lam)
    return out, picks


def fit_bias(Le, yy, g, grid=np.arange(-1.5, 1.51, 0.25), sweeps=2):
    """Per-class bias for one agent (Principle 2: external data teaches the skill, official
    data sets the operating point). Coordinate search on within-group balanced accuracy;
    the first class is the reference (bias 0)."""
    m = np.isin(yy, g)
    yg = np.array([list(g).index(v) for v in yy[m]])
    b = np.zeros(len(g))
    for _ in range(sweeps):
        for j in range(1, len(g)):
            def sc(v):
                bb = b.copy(); bb[j] = v
                return balanced_accuracy_score(yg, (Le[m] + bb).argmax(1))
            b[j] = max(grid, key=sc)
    return b


def calibrated(ex):
    """Out-of-fold calibrated agents: biases fit on 4 folds' official rows, applied to the 5th."""
    out = {g: np.zeros_like(e) for g, e in ex.items()}
    for a, b in FOLDS:
        for g, e in ex.items():
            out[g][b] = lsm(e[b] + fit_bias(e[a], y[a], g))
    return out


def paired_ci(pa, pb, B=1000):
    r = np.random.RandomState(0)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    d = []
    for _ in range(B):
        ii = np.concatenate([idx[g] for g in r.choice(ug, len(ug))])
        d.append(balanced_accuracy_score(y[ii], pb[ii]) - balanced_accuracy_score(y[ii], pa[ii]))
    return np.percentile(d, [2.5, 97.5])


base_pred = L_base.argmax(1)
base_ba = balanced_accuracy_score(y, base_pred)
rows = [dict(arch="generalist", bal_acc=round(base_ba, 4), delta=0.0, ci="")]


def add(name, L):
    p = L.argmax(1)
    ba = balanced_accuracy_score(y, p)
    lo, hi = paired_ci(base_pred, p)
    rows.append(dict(arch=name, bal_acc=round(ba, 4), delta=round(ba - base_ba, 4), ci=f"[{lo:+.4f}, {hi:+.4f}]"))


# How good is each expert on its own question, vs the generalist on the same question?
for g, Le in EXPERTS.items():
    m = np.isin(y, g)
    yg = np.array([list(g).index(v) for v in y[m]])
    print(f"{[LABELS[i] for i in g]}: expert {balanced_accuracy_score(yg, Le[m].argmax(1)):.3f}"
          f" | generalist {balanced_accuracy_score(yg, L_base[m][:, list(g)].argmax(1)):.3f}"
          f" | 50/50 blend {balanced_accuracy_score(yg, (Le[m] + L_base[m][:, list(g)]).argmax(1)):.3f}")

if EXPERTS:
    add("E soft-family λ=1", soft_family(L_base, EXPERTS, 1.0))
    L, p = nested(soft_family, L_base, EXPERTS); add(f"E soft-family nested {p}", L)
    L, p = nested(cascade, L_base, EXPERTS); add(f"A cascade nested {p}", L)
    L, p = nested(gated, L_base, EXPERTS); add(f"C gated nested {p}", L)
    add("B stacking", stacking(L_base, EXPERTS))
    EXC = calibrated(EXPERTS)
    for g, Le in EXC.items():
        m = np.isin(y, g)
        yg = np.array([list(g).index(v) for v in y[m]])
        print(f"calibrated {[LABELS[i][:12] for i in g]}: expert {balanced_accuracy_score(yg, Le[m].argmax(1)):.3f}")
    L, p = nested(soft_family, L_base, EXC); add(f"E soft-family + calibration nested {p}", L)
    add("B stacking + calibration", stacking(L_base, EXC))
R = pd.DataFrame(rows)
print(R.to_string(index=False))
R.to_csv(OUT / "combine_results.csv", index=False)
