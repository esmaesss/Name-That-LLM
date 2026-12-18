"""
User's idea (2026-12-18): every LLM has its own opening words, favourite words, praise/hedging habits and length.
TF-IDF already sees favourite words but NOT position. Test position-aware "signature" features:
  - opening: first 1-3 words of the passage, first word of every sentence
  - closing: last 1-3 words of the passage
  - tone: praise / hedge / certainty word rates, length and sentence-length stats
Train on POOL ONLY (honest on all 2,699 official passages); paired prompt-bootstrap CI.
"""
import re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.preprocessing import StandardScaler

D = Path.home() / "ntl-local" / "data"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); y = tr.model.map(LAB.index).values; g = tr.prompt_id.values
pool = pd.read_parquet(D / "pool_sample_3000.parquet"); yp = pool.model.map(LAB.index).values
W = re.compile(r"\w+|[^\w\s]")
def sig_tokens(t):
    t = t.strip(); toks = W.findall(t)
    out = ["S1_" + "_".join(toks[:1]), "S2_" + "_".join(toks[:2]), "S3_" + "_".join(toks[:3]),
           "E1_" + "_".join(toks[-1:]), "E2_" + "_".join(toks[-2:]), "E3_" + "_".join(toks[-3:])]
    for s in re.split(r"(?<=[.!?])\s+", t)[1:]:
        st = W.findall(s)
        if st: out += ["SS_" + st[0], "SS2_" + "_".join(st[:2])]
    return " ".join(x.lower() for x in out)
PRAISE = r"\b(great|excellent|wonderful|fantastic|amazing|remarkable|incredible|fascinating|beautiful|brilliant|truly|deeply|profound)\b"
HEDGE = r"\b(may|might|perhaps|often|typically|generally|likely|can|could|somewhat|arguably)\b"
CERT = r"\b(always|never|clearly|certainly|definitely|undoubtedly|essentially|fundamentally|simply)\b"
def tone(texts):
    rows = []
    for t in texts:
        w = max(1, len(t.split())); sents = [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]
        sl = [len(s.split()) for s in sents] or [0]
        rows.append([len(re.findall(PRAISE, t, re.I)) / w, len(re.findall(HEDGE, t, re.I)) / w, len(re.findall(CERT, t, re.I)) / w,
                     np.log(w), np.mean(sl), np.std(sl), len(sents), t.count("—") / w, t.count(";") / w, t.count(":") / w,
                     t.count(",") / w, t.count("(") / w, sum(c.isupper() for c in t) / max(1, len(t))])
    return np.array(rows)
print("== most characteristic openings (first 2 words) per model, pool rows")
first2 = pool.text.map(lambda t: " ".join(t.split()[:2]))
tab = pd.crosstab(first2, pool.model); tot = tab.sum(1)
for m in LAB:
    sc = (tab[m] / tab[m].sum()) / ((tot + 20) / tot.sum())          # lift vs all models, smoothed
    top = sc[tab[m] >= 25].sort_values(ascending=False).head(4)
    print(f"{m:24s}", " | ".join(f'"{k}" ×{v:.1f}' for k, v in top.items()))

base_vec = [TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=200_000, dtype=np.float32),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=100_000, dtype=np.float32)]
Xb = sparse.hstack([v.fit_transform(pool.text) for v in base_vec]).tocsr(); Tb = sparse.hstack([v.transform(tr.text) for v in base_vec]).tocsr()
sv = TfidfVectorizer(analyzer=str.split, min_df=3, sublinear_tf=True, dtype=np.float32)
Xs = sv.fit_transform(pool.text.map(sig_tokens)); Ts = sv.transform(tr.text.map(sig_tokens))
sc = StandardScaler().fit(tone(pool.text)); Xt = sparse.csr_matrix(sc.transform(tone(pool.text)) * 0.3); Tt = sparse.csr_matrix(sc.transform(tone(tr.text)) * 0.3)
def fit(X, T):
    return SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=20, tol=None, class_weight="balanced", random_state=0, n_jobs=-1).fit(X, yp).predict(T)
def ci(pa, pb, B=1000):
    r = np.random.RandomState(0); ug = np.unique(g); by = {k: np.flatnonzero(g == k) for k in ug}; d = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))]); d.append(BA(y[ii], pb[ii]) - BA(y[ii], pa[ii]))
    return np.percentile(d, [2.5, 97.5])
P = {"TF-IDF (current)": fit(Xb, Tb),
     "signature only (openings/closings)": fit(Xs, Ts),
     "tone only (praise/hedge/length)": fit(Xt, Tt),
     "TF-IDF + signature": fit(sparse.hstack([Xb, Xs]).tocsr(), sparse.hstack([Tb, Ts]).tocsr()),
     "TF-IDF + signature + tone": fit(sparse.hstack([Xb, Xs, Xt]).tocsr(), sparse.hstack([Tb, Ts, Tt]).tocsr())}
base = P["TF-IDF (current)"]
print("\n== honest test on 2,699 official passages")
for n, p in P.items():
    lo, hi = ci(base, p) if n != "TF-IDF (current)" else (0, 0)
    print(f"{n:38s} {BA(y, p):.4f}  gain {BA(y, p) - BA(y, base):+.4f}  CI [{lo:+.4f}, {hi:+.4f}]")
best = P["TF-IDF + signature + tone"]
rec = lambda p: pd.Series([(p[y == k] == k).mean() for k in range(len(LAB))], index=LAB)
print("\n== per-model recall change (TF-IDF+signature+tone minus TF-IDF)")
print((rec(best) - rec(base)).round(3).sort_values().to_string())
