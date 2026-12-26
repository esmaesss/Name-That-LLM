"""
Generative evidence on CPU: class-conditional n-gram models (Multinomial / Complement Naive Bayes)
trained on the community pool only (never on train.csv -> honest on all 2,699 official rows).

Why: every stack member is discriminative. A generative per-model n-gram distribution asks
"how likely is this text under model X's own n-gram distribution", a different kind of evidence
(the GLM-likelihood agent, a true generative signal, added +0.042).
Tests: each NB alone, and as an extra member of the TUNED stacker (standardize + C=0.01),
paired prompt-bootstrap CI.
"""
import glob, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.model_selection import StratifiedGroupKFold

T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
D = Path.home() / "ntl-local" / "data"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); y = tr.model.map(LAB.index).values; g = tr.prompt_id.values
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tr, y, g))
pool = pd.read_parquet(D / "pool_sample_3000.parquet")
pool = pool[pool.model.isin(LAB) & ~pool.text.isin(set(tr.text))].drop_duplicates("text")
yp = pool.model.map(LAB.index).values
log("pool rows", len(pool), pool.model.value_counts().min(), "min per label")

def lsm(L): L = L - L.max(1, keepdims=True); return L - np.log(np.exp(L).sum(1, keepdims=True))
views = {"char1-5": CountVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False, min_df=3, max_features=400_000),
         "word1-2": CountVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False, min_df=2, token_pattern=r"(?u)\b\w+\b|[^\w\s]", max_features=300_000)}
members = {}
for vn, v in views.items():
    Xp = v.fit_transform(pool.text); Xt = v.transform(tr.text); log(vn, Xp.shape)
    for mn, M in (("MNB", MultinomialNB), ("CNB", ComplementNB)):
        for a in (0.1, 0.5):
            m = M(alpha=a).fit(Xp, yp)
            L = m.predict_joint_log_proba(Xt) if hasattr(m, "predict_joint_log_proba") else m.predict_log_proba(Xt)
            L = L / np.maximum(np.asarray(Xt.sum(1)).ravel(), 1)[:, None]       # per-token average: length-normalised
            members[f"{mn}-{vn}-a{a}"] = lsm(L); log(f"{mn}-{vn}-a{a} alone BA {BA(y, L.argmax(1)):.4f}")

def load(f):
    d = np.load(f, allow_pickle=True); pos = pd.Series(np.arange(len(d["ids"])), index=d["ids"].astype(str)).loc[tr.id.astype(str)].values
    return lsm(d["lp"][pos][:, [list(d["labels"].astype(str)).index(c) for c in LAB]].astype(np.float64))
base = [load(f) for f in sorted(glob.glob(str(D / "sid" / "oof__*.npz")))]
def stack(Ls):
    X = np.hstack(Ls); o = np.zeros((len(tr), len(LAB)))
    for a, b in FOLDS:
        s = StandardScaler().fit(X[a]); o[b] = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit(s.transform(X[a]), y[a]).predict_log_proba(s.transform(X[b]))
    return o
def ci(pa, pb, B=1000):
    r = np.random.RandomState(0); ug = np.unique(g); by = {k: np.flatnonzero(g == k) for k in ug}; dd = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))]); dd.append(BA(y[ii], pb[ii]) - BA(y[ii], pa[ii]))
    return np.percentile(dd, [2.5, 97.5])
s7 = stack(base); log(f"tuned 7-reader stack {BA(y, s7.argmax(1)):.4f}")
best = sorted(members, key=lambda k: -BA(y, members[k].argmax(1)))[:3]
for k in best:
    s8 = stack(base + [members[k]]); lo, hi = ci(s7.argmax(1), s8.argmax(1))
    log(f"+ {k:20s} {BA(y, s8.argmax(1)):.4f}  gain CI [{lo:+.4f}, {hi:+.4f}]")
s9 = stack(base + [members[k] for k in best]); lo, hi = ci(s7.argmax(1), s9.argmax(1))
log(f"+ top-3 NB together  {BA(y, s9.argmax(1)):.4f}  gain CI [{lo:+.4f}, {hi:+.4f}]")
np.savez(Path.home() / "ntl-local" / "out" / "nb_members.npz", **members)
