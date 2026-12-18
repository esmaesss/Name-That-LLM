"""
Does a fidelity filter on pool rows help? (cheap TF-IDF test before spending Kaggle GPU)

For each prompt-grouped outer fold f:
  1. scorer = TF-IDF + LR trained on the OFFICIAL rows of the other 4 folds
  2. score every pool row: p(its own label) under the scorer = "how host-like is this row"
  3. keep the top q of each label's pool rows (q = 1.0, 0.7, 0.5, 0.3), plus a RANDOM
     control of the same size (to separate "better rows" from "fewer rows")
  4. train a pool-only SGD classifier on the kept rows, test on fold f's official rows
Fold f is never seen by the scorer or the classifier, so the numbers are honest.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

D = Path.home() / "ntl-local" / "data"
tr = pd.read_csv(D / "train.csv"); pool = pd.read_parquet(D / "pool_sample_3000.parquet")
LAB = sorted(tr.model.unique()); ix = {c: i for i, c in enumerate(LAB)}
y = tr.model.map(ix).values; yp = pool.model.map(ix).values
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tr, y, tr.prompt_id))
vec = [TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=200_000, dtype=np.float32),
       TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=100_000, dtype=np.float32)]
Xp = sparse.hstack([v.fit_transform(pool.text) for v in vec]).tocsr()
Xt = sparse.hstack([v.transform(tr.text) for v in vec]).tocsr()
rng = np.random.RandomState(0)
res = {}
for f, (a, b) in enumerate(folds):
    sc = LogisticRegression(C=2, max_iter=2000, class_weight="balanced").fit(Xt[a], y[a])
    fid = sc.predict_log_proba(Xp)[np.arange(len(yp)), yp]
    for q in (1.0, 0.7, 0.5, 0.3):
        for kind in (("fid", "rand") if q < 1 else ("all",)):
            keep = []
            for k in range(len(LAB)):
                r = np.flatnonzero(yp == k); n = int(len(r) * q)
                keep.append(r[np.argsort(-fid[r])[:n]] if kind == "fid" else rng.choice(r, n, replace=False))
            keep = np.concatenate(keep)
            clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=20, tol=None, class_weight="balanced", random_state=0, n_jobs=-1)
            clf.fit(Xp[keep], yp[keep])
            s = balanced_accuracy_score(y[b], clf.predict(Xt[b]))
            res.setdefault((q, kind), []).append(s)
            print(f"fold {f} q={q} {kind:4s} {s:.4f}", flush=True)
print("\nkeep  kind   mean BA")
for (q, kind), v in sorted(res.items(), key=lambda t: (-t[0][0], t[0][1])):
    print(f"{q:4.1f}  {kind:5s} {np.mean(v):.4f}  folds {np.round(v, 3).tolist()}")
