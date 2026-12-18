"""
Measure our agents on top of a STRONG stack, with honest out-of-fold numbers.

Why
---
The public leaderboard is too noisy to read small gains (SD ~0.01 per submission). The
pipeline write-up (#767293, siddhantrajhans/name-that-llm-pipeline-code, Apache-2.0)
shared out-of-fold 18-way log-probs of its LLM readers on all 2,699 official passages.
Stacking them gives a strong base (~0.68 reported), close to what the public notebooks
start from. Any agent that still adds accuracy on top of THAT base is worth shipping.

Steps
-----
1. Stack: the shared readers' log-probs -> logistic-regression stacker, out-of-fold over
   our 5 prompt-grouped folds (seed 42). Also the plain sum as a reference.
2. Agents, all out-of-fold on EVERY official row (never only rows of the true group,
   which would leak the label):
     glmfable : GLM-likelihood agent (glm_expert.py -> out/lik_glmfable.npy)
     gemini   : Flash agent, TF-IDF + linear model on pool + real 3.7/3.8 pairs + official
                training folds, computed here; optional per-class calibration (nested)
     deep     : DeBERTa agents (deep_expert.py -> out/deep_<group>.npy) if present
3. Wiring: in-family correction (E) and stacking (B), weights chosen on 4 folds and
   applied to the 5th; paired prompt-bootstrap CI of the gain over the stack.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

DATA = Path.home() / "ntl-local" / "data"
OUT = Path.home() / "ntl-local" / "out"
train = pd.read_csv(DATA / "train.csv")
LABELS = sorted(train.model.unique())
K = len(LABELS)
y = train.model.map({c: i for i, c in enumerate(LABELS)}).values
groups = train.prompt_id.values
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(train, y, groups))
FLASH = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
GLMF = ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]


def lsm(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def bacc(L):
    return balanced_accuracy_score(y, L.argmax(1))


# ------------------------------------------------------------------ 1. strong stack from shared readers
readers = {}
for f in sorted(glob.glob(str(DATA / "sid" / "oof__*.npz"))):
    d = np.load(f, allow_pickle=True)
    pos = pd.Series(np.arange(len(d["ids"])), index=d["ids"].astype(str)).loc[train.id].values
    cols = [list(d["labels"].astype(str)).index(c) for c in LABELS]
    readers[Path(f).stem.replace("oof__", "")] = lsm(d["lp"][pos][:, cols].astype(np.float64))
for n, L in readers.items():
    print(f"reader {n:28s} alone {bacc(L):.4f}")

R = np.hstack(list(readers.values()))
plain = lsm(sum(readers.values()))
stack = np.zeros((len(train), K))
for a, b in FOLDS:
    m = LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced").fit(R[a], y[a])
    stack[b] = m.predict_log_proba(R[b])
print(f"\nplain sum of readers {bacc(plain):.4f} | stacked (OOF) {bacc(stack):.4f}")


# ------------------------------------------------------------------ 2. agents (OOF on every row)
def flash_agent():
    """TF-IDF Flash agent: pool sample + real matched pairs + official training folds."""
    cache = OUT / "agent_flash_tfidf.npy"
    if cache.exists():
        return np.load(cache)
    pool = pd.read_parquet(DATA / "pool_sample_3000.parquet")
    c0 = pd.read_csv(DATA / "c0_pairs.csv")
    c0 = c0[(c0.model == c0.model_version) & c0.format_ok][["text", "model"]]
    ext = pd.concat([pool[pool.model.isin(FLASH)], c0], ignore_index=True).drop_duplicates("text")
    vecs = [TfidfVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False, sublinear_tf=True, min_df=3,
                            max_features=300_000, dtype=np.float32),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False, sublinear_tf=True, min_df=2,
                            token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=150_000, dtype=np.float32)]
    Xe = sparse.hstack([v.fit_transform(ext.text) for v in vecs]).tocsr()   # vocabulary from external text only
    Xt = sparse.hstack([v.transform(train.text) for v in vecs]).tocsr()
    ye = ext.model.map(FLASH.index).values
    L = np.zeros((len(train), 3))
    for a, b in FOLDS:
        a = a[train.model.values[a] != "x"]
        ta = a[np.isin(train.model.values[a], FLASH)]
        X = sparse.vstack([Xe, Xt[ta]]).tocsr()
        yy = np.concatenate([ye, train.model.values[ta]]).astype(object)
        yy = np.array([FLASH.index(v) if isinstance(v, str) else v for v in yy])
        w = np.concatenate([np.ones(Xe.shape[0]), np.full(len(ta), 5.0)])
        for k in range(3):
            w[yy == k] *= len(yy) / (3 * (yy == k).sum())
        clf = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=30, tol=1e-4, random_state=42, n_jobs=-1)
        clf.fit(X, yy, sample_weight=w / w.mean())
        L[b] = np.log(np.clip(clf.predict_proba(Xt[b]), 1e-12, 1))
    np.save(cache, L)
    return L


AGENTS = {}
if (OUT / "lik_glmfable.npy").exists():
    AGENTS["glm-likelihood"] = (GLMF, lsm(np.load(OUT / "lik_glmfable.npy")))
AGENTS["flash-tfidf"] = (FLASH, lsm(flash_agent()))
if (OUT / "deep_gemini.npy").exists():
    AGENTS["flash-deberta"] = (FLASH, lsm(np.load(OUT / "deep_gemini.npy")))

for n, (g, Le) in AGENTS.items():
    gi = [LABELS.index(c) for c in g]
    m = np.isin(y, gi)
    yg = np.array([gi.index(v) for v in y[m]])
    print(f"agent {n:15s} in-group {balanced_accuracy_score(yg, Le[m].argmax(1)):.3f} "
          f"| stack in-group {balanced_accuracy_score(yg, stack[m][:, gi].argmax(1)):.3f}")


# ------------------------------------------------------------------ 3. wiring on top of the stack
def fit_bias(Le, rows, gi, grid=np.arange(-1.5, 1.51, 0.25)):
    m = rows[np.isin(y[rows], gi)]
    yg = np.array([gi.index(v) for v in y[m]])
    b = np.zeros(len(gi))
    for _ in range(2):
        for j in range(1, len(gi)):
            b[j] = max(grid, key=lambda v: balanced_accuracy_score(yg, (Le[m] + np.where(np.arange(len(gi)) == j, v, b)).argmax(1)))
    return b


def in_family(L, agents, lams):
    L = L.copy()
    for (gi, Le), lam in zip(agents, lams):
        mass = np.logaddexp.reduce(L[:, gi], axis=1, keepdims=True)
        L[:, gi] = mass + lsm((1 - lam) * (L[:, gi] - mass) + lam * Le)
    return L


def evaluate(names, calibrate):
    """Nested: per outer fold, choose each agent's λ (and bias) on the other 4 folds."""
    out = np.zeros_like(stack)
    picks = []
    for a, b in FOLDS:
        ags = []
        for n in names:
            g, Le = AGENTS[n]
            gi = [LABELS.index(c) for c in g]
            Lc = lsm(Le + fit_bias(Le, a, gi)) if calibrate else Le
            ags.append((gi, Lc))
        lams = []
        for i in range(len(ags)):  # greedy per agent, others at their chosen λ so far
            best = max((0.0, 0.25, 0.5, 0.75),
                       key=lambda l: balanced_accuracy_score(y[a], in_family(stack[a], [(gi, Lc[a]) for gi, Lc in ags[: i + 1]], lams + [l]).argmax(1)))
            lams.append(best)
        picks.append(lams)
        out[b] = in_family(stack[b], [(gi, Lc[b]) for gi, Lc in ags], lams)
    return out, picks


def paired_ci(pa, pb, B=1000):
    r = np.random.RandomState(0)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    d = []
    for _ in range(B):
        ii = np.concatenate([idx[g] for g in r.choice(ug, len(ug))])
        d.append(balanced_accuracy_score(y[ii], pb[ii]) - balanced_accuracy_score(y[ii], pa[ii]))
    return np.percentile(d, [2.5, 97.5])


base_ba = bacc(stack)
rows = [dict(setup="stack of shared readers", bal_acc=round(base_ba, 4), delta=0.0, ci="", lambdas="")]
combos = [[n] for n in AGENTS] + [list(AGENTS)]
for names in combos:
    for cal in (False, True):
        L, picks = evaluate(names, cal)
        lo, hi = paired_ci(stack.argmax(1), L.argmax(1))
        rows.append(dict(setup=" + ".join(names) + (" (calibrated)" if cal else ""), bal_acc=round(bacc(L), 4),
                         delta=round(bacc(L) - base_ba, 4), ci=f"[{lo:+.4f}, {hi:+.4f}]", lambdas=str(picks)))
        print(rows[-1])
T = pd.DataFrame(rows)
print("\n" + T.to_string(index=False))
T.to_csv(OUT / "stack_eval.csv", index=False)
