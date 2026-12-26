"""
Pair specialists for the most-confused model pairs (light CPU, a few minutes).
1. Tuned stack (standardize + C=0.01) OOF -> confusion -> top-K confused pairs.
2. For each pair (A, B): a binary specialist trained ONLY on A/B rows of the training folds, with
   features the stack does not use directly: char 1-4 TF-IDF of the text + 14B white-box stats + the
   readers' A-vs-B log-odds. Applied only on held-out rows whose stack top-2 is {A, B}.
3. The specialist's log-odds is blended into the stack's A-vs-B margin with weight w; w and K are
   chosen on inner folds (nested), so the reported score is honest. Paired prompt-bootstrap CI.
"""
import glob, itertools; from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer; from scipy import sparse
from sklearn.metrics import balanced_accuracy_score as BA, confusion_matrix; from sklearn.model_selection import StratifiedGroupKFold
D = Path.home() / "ntl-local" / "data"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); y = tr.model.map(LAB.index).values; g = tr.prompt_id.values; n = len(tr)
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tr, y, g))
def lsm(L): L = L - L.max(1, keepdims=True); return L - np.log(np.exp(L).sum(1, keepdims=True))
def load(f):
    d = np.load(f, allow_pickle=True); pos = pd.Series(np.arange(len(d["ids"])), index=d["ids"].astype(str)).loc[tr.id.astype(str)].values
    return lsm(d["lp"][pos][:, [list(d["labels"].astype(str)).index(c) for c in LAB]].astype(np.float64))
base = [load(f) for f in sorted(glob.glob(str(D / "sid" / "oof__*.npz")))]; WB = np.load(Path.home() / "ntl-local/out/wb/q14.npy")
Xs = np.hstack(base)

def stack_lp(tr_idx, te_idx):
    s = StandardScaler().fit(Xs[tr_idx]); m = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit(s.transform(Xs[tr_idx]), y[tr_idx])
    return m.predict_log_proba(s.transform(Xs[te_idx]))

def pairs_from(idx, lp, K):
    cm = confusion_matrix(y[idx], lp.argmax(1), labels=range(len(LAB))).astype(float)
    sym = cm + cm.T; np.fill_diagonal(sym, 0)
    return sorted({tuple(sorted(p)) for p in zip(*np.unravel_index(np.argsort(-sym, None), sym.shape))}, key=lambda p: -sym[p])[:K]

def specialist(a, b, tr_idx, te_idx):
    rows = tr_idx[np.isin(y[tr_idx], [a, b])]
    tf = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True, max_features=60000).fit(tr.text.values[rows])
    dense = lambda ii: np.c_[WB[ii], np.stack([L[ii, a] - L[ii, b] for L in base], 1)]
    sc = StandardScaler().fit(dense(rows))
    feat = lambda ii: sparse.hstack([tf.transform(tr.text.values[ii]), sparse.csr_matrix(sc.transform(dense(ii)) * 0.3)]).tocsr()
    m = LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced").fit(feat(rows), (y[rows] == a).astype(int))
    return m.decision_function(feat(te_idx))                                    # >0 means A

def apply(lp, idx, pairs, scores, w):
    out = lp.copy(); top2 = np.argsort(-lp, 1)[:, :2]
    for (a, b), s in zip(pairs, scores):
        hit = ((top2[:, 0] == a) & (top2[:, 1] == b)) | ((top2[:, 0] == b) & (top2[:, 1] == a))
        mid = (out[hit, a] + out[hit, b]) / 2; marg = (out[hit, a] - out[hit, b]) + w * s[hit]
        out[hit, a] = mid + marg / 2; out[hit, b] = mid - marg / 2
    return out

W_GRID, K_GRID = (0.0, 0.25, 0.5, 1.0, 2.0), (3, 6, 10)
final = np.zeros(n, int); plain = np.zeros(n, int); chosen = []
for fi, (a_idx, b_idx) in enumerate(FOLDS):
    # inner folds on the outer-training part: pick K and w
    inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=fi).split(a_idx, y[a_idx], g[a_idx]))
    res = {}
    for ia, ib in inner:
        ia, ib = a_idx[ia], a_idx[ib]; lp = stack_lp(ia, ib); P = pairs_from(ib, lp, max(K_GRID))   # pairs from inner-train confusions are fine too
        S = [specialist(p, q, ia, ib) for p, q in P]
        for K in K_GRID:
            for w in W_GRID:
                res.setdefault((K, w), []).append(BA(y[ib], apply(lp, ib, P[:K], S[:K], w).argmax(1)))
    K, w = max(res, key=lambda k: np.mean(res[k])); chosen.append((K, w))
    lp = stack_lp(a_idx, b_idx); lp_tr = np.zeros((len(a_idx), len(LAB)))
    for ia, ib in inner: lp_tr[np.searchsorted(a_idx, a_idx[ib])] = stack_lp(a_idx[ia], a_idx[ib])
    P = pairs_from(a_idx, lp_tr, K)                                              # pairs chosen from TRAINING-side OOF only
    S = [specialist(p, q, a_idx, b_idx) for p, q in P]
    plain[b_idx] = lp.argmax(1); final[b_idx] = apply(lp, b_idx, P, S, w).argmax(1)
    print(f"fold {fi}: chose K={K} w={w}  pairs={[(LAB[p][:14], LAB[q][:14]) for p, q in P[:3]]}...  "
          f"{BA(y[b_idx], plain[b_idx]):.4f} -> {BA(y[b_idx], final[b_idx]):.4f}", flush=True)
r = np.random.RandomState(0); ug = np.unique(g); by = {k: np.flatnonzero(g == k) for k in ug}; dd = []
for _ in range(1000):
    ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))]); dd.append(BA(y[ii], final[ii]) - BA(y[ii], plain[ii]))
print(f"\nNESTED: stack {BA(y, plain):.4f} -> + pair specialists {BA(y, final):.4f}   gain CI [{np.percentile(dd, 2.5):+.4f}, {np.percentile(dd, 97.5):+.4f}]  choices {chosen}")
