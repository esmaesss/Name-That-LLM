"""
Many "views" of a text, each a different mathematical lens, combined SELECTIVELY per model (user's idea).
Every view is trained on POOL ONLY and scores the 2,699 official passages -> honest inputs.
Selective combination is chosen on 4 prompt-grouped folds and applied to the 5th (nested), never on the test fold.

V0 tfidf     char 2-5 + word 1-2 TF-IDF -> SGD (current baseline)
V1 signature first/last 1-3 tokens of the passage + first tokens of every sentence (position-aware)
V2 rhythm    sentence-length sequence stats, autocorrelation, word-length entropy, type-token ratio, hapax,
             Yule's K, Zipf slope, punctuation rates, praise/hedge/certainty rates
V3 skeleton  content words masked, only function words + punctuation kept -> 1-4 grams (topic-free style)
V4 compress  zlib with a per-model dictionary (32 KB of that model's text): bits needed to encode the passage
V5 subspace  LSA (SVD) space; per-model principal subspace (k=12); score = -residual norm after projection (CLAFIC)
V6 delta     Burrows' Delta: z-scored frequencies of the 300 most frequent words, -Manhattan distance to model centroid
"""
import re, zlib
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

D = Path.home() / "ntl-local" / "data"; OUT = Path.home() / "ntl-local" / "out"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); K = len(LAB)
y = tr.model.map(LAB.index).values; g = tr.prompt_id.values
pool = pd.read_parquet(D / "pool_sample_3000.parquet"); yp = pool.model.map(LAB.index).values
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tr, y, g))
lsm = lambda L: L - L.max(1, keepdims=True) - np.log(np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True))
sgd = lambda: SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=20, tol=None, class_weight="balanced", random_state=0, n_jobs=-1)
def lp(clf, T): return np.log(np.clip(clf.predict_proba(T), 1e-9, 1))
V = {}
TOK = re.compile(r"\w+|[^\w\s]")

# V0 ----------------------------------------------------------------------------------------------
vec = [TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=200_000, dtype=np.float32),
       TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=100_000, dtype=np.float32)]
Xp = sparse.hstack([v.fit_transform(pool.text) for v in vec]).tocsr(); Xt = sparse.hstack([v.transform(tr.text) for v in vec]).tocsr()
V["V0 tfidf"] = lp(sgd().fit(Xp, yp), Xt); print("V0 done", flush=True)

# V5 subspace (re-uses V0 space) --------------------------------------------------------------------
svd = TruncatedSVD(256, random_state=0).fit(Xp); Zp = svd.transform(Xp); Zt = svd.transform(Xt)
nz = lambda Z: Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(1e-9)
Zp, Zt = nz(Zp), nz(Zt); S = np.zeros((len(tr), K))
for k in range(K):
    A = Zp[yp == k]; mu = A.mean(0); U = np.linalg.svd(A - mu, full_matrices=False)[2][:12]   # top-12 principal directions
    R = (Zt - mu) - ((Zt - mu) @ U.T) @ U                                                    # residual after projection
    S[:, k] = -np.linalg.norm(R, axis=1)
V["V5 subspace"] = S * 40; print("V5 done", flush=True); del Xp, Xt

# V1 signature --------------------------------------------------------------------------------------
def sig(t):
    t = t.strip(); w = TOK.findall(t.lower()); o = [f"S{i}_" + "_".join(w[:i]) for i in (1, 2, 3)] + [f"E{i}_" + "_".join(w[-i:]) for i in (1, 2, 3)]
    for s in re.split(r"(?<=[.!?])\s+", t)[1:]:
        st = TOK.findall(s.lower()); o += ["SS_" + st[0], "SS2_" + "_".join(st[:2])] if st else []
    return " ".join(o)
sv = TfidfVectorizer(analyzer=str.split, min_df=3, sublinear_tf=True, dtype=np.float32)
V["V1 signature"] = lp(sgd().fit(sv.fit_transform(pool.text.map(sig)), yp), sv.transform(tr.text.map(sig))); print("V1 done", flush=True)

# V2 rhythm / richness ------------------------------------------------------------------------------
PR = re.compile(r"\b(great|excellent|wonderful|fantastic|amazing|remarkable|incredible|fascinating|beautiful|brilliant|truly|deeply|profound)\b", re.I)
HE = re.compile(r"\b(may|might|perhaps|often|typically|generally|likely|can|could|somewhat|arguably)\b", re.I)
CE = re.compile(r"\b(always|never|clearly|certainly|definitely|undoubtedly|essentially|fundamentally|simply)\b", re.I)
def rhythm(t):
    words = re.findall(r"\w+", t.lower()); n = max(1, len(words)); c = Counter(words)
    sl = np.array([len(s.split()) for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s] or [0], float)
    ac = np.corrcoef(sl[:-1], sl[1:])[0, 1] if len(sl) > 2 and sl.std() > 0 else 0.0
    wl = np.bincount([min(len(w), 15) for w in words], minlength=16) / n; ent = -(wl[wl > 0] * np.log(wl[wl > 0])).sum()
    freqs = np.sort(np.array(list(c.values())))[::-1]; r = np.arange(1, len(freqs) + 1)
    zipf = np.polyfit(np.log(r), np.log(freqs), 1)[0] if len(freqs) > 3 else 0.0
    yule = 1e4 * (sum(v * v for v in Counter(c.values()).items() for v in [v[0] * v[0] * v[1]][:0]) or (sum(f * f for f in freqs) - n)) / (n * n)
    return [np.log(n), sl.mean(), sl.std(), sl.max(), len(sl), ac, ent, len(c) / n, sum(1 for v in c.values() if v == 1) / n, yule, zipf,
            len(PR.findall(t)) / n, len(HE.findall(t)) / n, len(CE.findall(t)) / n,
            *[t.count(ch) / n for ch in ",;:—–-()\"'!?"], sum(ch.isupper() for ch in t) / max(1, len(t)), t.count("\n") / n]
Rp = np.nan_to_num(np.array([rhythm(t) for t in pool.text])); Rt = np.nan_to_num(np.array([rhythm(t) for t in tr.text]))
sc = StandardScaler().fit(Rp)
V["V2 rhythm"] = np.log(np.clip(LogisticRegression(C=1, max_iter=3000, class_weight="balanced").fit(sc.transform(Rp), yp).predict_proba(sc.transform(Rt)), 1e-9, 1))
print("V2 done", flush=True)

# V3 skeleton ---------------------------------------------------------------------------------------
fw = set(pd.Series(Counter(w for t in pool.text.sample(20000, random_state=0) for w in re.findall(r"[a-z']+", t.lower()))).sort_values(ascending=False).index[:250])
skel = lambda t: " ".join(w if (w in fw or not w[0].isalnum()) else "_" for w in TOK.findall(t.lower()))
kv = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 4), min_df=3, sublinear_tf=True, max_features=200_000, dtype=np.float32)
V["V3 skeleton"] = lp(sgd().fit(kv.fit_transform(pool.text.map(skel)), yp), kv.transform(tr.text.map(skel))); print("V3 done", flush=True)

# V4 compression with per-model dictionaries -------------------------------------------------------
dicts = {}
for k in range(K):
    s = "\n".join(pool.text[yp == k].sample(frac=1, random_state=k)).encode()[:32768]; dicts[k] = s
def clen(t, d): c = zlib.compressobj(9, zdict=d); return len(c.compress(t) + c.flush())
C = np.zeros((len(tr), K))
for i, t in enumerate(tr.text):
    b = t.encode(); C[i] = [clen(b, dicts[k]) for k in range(K)]
C = -(C - C.mean(1, keepdims=True)) / C.std(1, keepdims=True).clip(1e-9)
V["V4 compress"] = C * 1.5; print("V4 done", flush=True)

# V6 Burrows' Delta --------------------------------------------------------------------------------
cv = CountVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=True, max_features=300)
Fp = cv.fit_transform(pool.text).toarray().astype(float); Ft = cv.transform(tr.text).toarray().astype(float)
Fp /= Fp.sum(1, keepdims=True).clip(1); Ft /= Ft.sum(1, keepdims=True).clip(1)
mu, sd = Fp.mean(0), Fp.std(0).clip(1e-9); Zp, Zt = (Fp - mu) / sd, (Ft - mu) / sd
cent = np.stack([Zp[yp == k].mean(0) for k in range(K)])
V["V6 delta"] = -np.abs(Zt[:, None, :] - cent[None]).mean(2) * 8; print("V6 done", flush=True)
np.savez(OUT / "views.npz", **{k.split()[0]: v for k, v in V.items()})

# ------------------------------------------------------------------ evaluation
print("\n== each view alone (pool-trained, honest on 2,699 official; chance 0.056)")
for n, L in V.items(): print(f"{n:14s} {BA(y, L.argmax(1)):.4f}")
def ci(pa, pb, B=1000):
    r = np.random.RandomState(0); ug = np.unique(g); by = {k: np.flatnonzero(g == k) for k in ug}; d = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))]); d.append(BA(y[ii], pb[ii]) - BA(y[ii], pa[ii]))
    return np.percentile(d, [2.5, 97.5])
base = lsm(V["V0 tfidf"])
def gate(views):
    """Per-model selective use (user's idea): final[:,k] = base[:,k] + sum_v w[v,k] * view_v[:,k],
    w chosen from {0, .25, .5, 1} by coordinate ascent on the 4 training folds, applied to the 5th."""
    Ls = [lsm(V[v]) for v in views]; out = np.zeros_like(base); W_all = []
    for a, b in FOLDS:
        w = np.zeros((len(views), K))
        cur = base.copy()
        for _ in range(2):
            for vi, L in enumerate(Ls):
                for k in range(K):
                    best, bs = w[vi, k], -1
                    for cand in (0, .25, .5, 1.0):
                        trial = cur[a].copy(); trial[:, k] += (cand - w[vi, k]) * L[a][:, k]
                        s = BA(y[a], trial.argmax(1))
                        if s > bs + 1e-9: best, bs = cand, s
                    cur[:, k] += (best - w[vi, k]) * L[:, k]; w[vi, k] = best
        out[b] = cur[b]; W_all.append(w)
    return out, np.mean(W_all, 0)
def stacker(views):
    R = np.hstack([lsm(V[v]) for v in views]); out = np.zeros_like(base)
    for a, b in FOLDS:
        out[b] = LogisticRegression(C=0.05, max_iter=4000, class_weight="balanced").fit(R[a], y[a]).predict_log_proba(R[b])
    return out
print(f"\n== combinations (nested), baseline V0 {BA(y, base.argmax(1)):.4f}")
rows = []
extra = [v for v in V if v != "V0 tfidf"]
st0 = stacker(["V0 tfidf"])
for v in extra:
    G, w = gate([v]); lo, hi = ci(base.argmax(1), G.argmax(1))
    rows.append((f"V0 + {v} (per-model gate)", BA(y, G.argmax(1)), lo, hi)); print(rows[-1], flush=True)
G, wall = gate(extra); lo, hi = ci(base.argmax(1), G.argmax(1)); rows.append(("V0 + ALL views (per-model gate)", BA(y, G.argmax(1)), lo, hi))
S1 = stacker(list(V)); lo, hi = ci(st0.argmax(1), S1.argmax(1))
rows.append((f"stacker V0 only = {BA(y, st0.argmax(1)):.4f} -> stacker ALL views", BA(y, S1.argmax(1)), lo, hi))
print("\n" + "\n".join(f"{n:60s} {s:.4f}  gain vs its base CI [{lo:+.4f}, {hi:+.4f}]" for n, s, lo, hi in rows))
print("\n== which views each model uses (average gate weight over folds, ALL-views gate)")
print(pd.DataFrame(wall.T, index=LAB, columns=[v.split()[1] for v in extra]).round(2).to_string())
rec = lambda p: pd.Series([(p[y == k] == k).mean() for k in range(K)], index=LAB)
print("\n== recall change per model (ALL-views gate minus V0)"); print((rec(G.argmax(1)) - rec(base.argmax(1))).round(3).sort_values().to_string())
