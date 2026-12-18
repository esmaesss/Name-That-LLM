"""
Local experiment bench: generalist + family experts + combining architectures.

Why a bench
-----------
The 18-way problem is easy at the family level (GPT / Gemini / Claude / GLM / Kimi / Qwen)
and hard inside a family. The user's idea: give each hard sub-task its own expert and
combine the experts with whichever architecture scores best. This file makes that
comparison honest and repeatable:

  * every model is scored out-of-fold on the 2,699 official passages, folds grouped by
    prompt (a prompt's 18 answers never sit on both sides), the same 5 folds everywhere;
  * the hard groups are DISCOVERED from the generalist's confusion matrix, not assumed;
  * every architecture is compared on the same OOF rows, with paired prompt-bootstrap CIs.

Experts here are cheap (TF-IDF + linear models) so the ARCHITECTURE question can be
answered fast on a laptop. Stronger experts (DeBERTa, likelihood features, Kaggle LLM
readers) later plug into the same `combine_*` functions through their OOF matrices.

Run:  ~/ntl-local/.venv/bin/python bench.py      (CPU; ~10–20 min, < 5 GB RAM)
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

DATA = Path.home() / "ntl-local" / "data"
OUT = Path.home() / "ntl-local" / "out"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
POOL_PER_LABEL = 3000   # memory-bounded sample of the Open Pool per label (7 GB RAM laptop)
TRAIN_W = 5.0           # an official row is the target distribution: worth more than a pool row
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ data
train = pd.read_csv(DATA / "train.csv")
LABELS = sorted(train.model.unique())
K = len(LABELS)
CI = {c: i for i, c in enumerate(LABELS)}
y = train.model.map(CI).values
groups = train.prompt_id.values
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(train, y, groups))
FAMILY = {c: c.split("-")[0] if not c.startswith("qwen") else "qwen" for c in LABELS}


def load_pool_sample():
    """Clean, weighted, per-label sample of the Open Pool (cached)."""
    cache = DATA / f"pool_sample_{POOL_PER_LABEL}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    cols = ["text", "model", "w", "gen_reasoning", "flag_near_train_prompt", "flag_train_prompt_regen",
            "flag_gemini37_routing_risk"]
    p = pq.read_table(DATA / "ntl_open_pool.parquet", columns=cols).to_pandas()
    keep = ~(p.flag_near_train_prompt.fillna(False) | p.flag_train_prompt_regen.fillna(False))
    # 3.7 rows that may really be 3.8 (served after Google's routing change) are label noise.
    keep &= ~((p.model == "gemini-3.7-flash") & p.flag_gemini37_routing_risk.fillna(False))
    # Real kimi-k3 passages were written with reasoning on (pool v14 finding).
    keep &= ~((p.model == "kimi-k3") & (p.gen_reasoning != "high"))
    p = p[keep & p.model.isin(LABELS) & (p.w > 0)]
    # Weighted sampling without replacement (Efraimidis–Spirakis): key = u^(1/w), keep the
    # largest keys. Works even when a few rows carry huge weights, unlike pandas' sampler.
    rng = np.random.default_rng(SEED)
    p = p.assign(_key=rng.random(len(p)) ** (1.0 / p.w.values))
    s = (p.sort_values("_key", ascending=False).groupby("model", group_keys=False).head(POOL_PER_LABEL)
         .reset_index(drop=True)[["text", "model"]])
    s.to_parquet(cache, index=False)
    return s


pool = load_pool_sample()
yp = pool.model.map(CI).values
log("pool sample", pool.shape, "| train", train.shape)

# Vectorizers are fit on the POOL only, so no official text leaks into the vocabulary.
VECS = [
    TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True,
                    min_df=3, max_features=200_000, dtype=np.float32),
    TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False, sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b|[^\w\s]", min_df=3, max_features=150_000, dtype=np.float32),
]
Xp = sparse.hstack([v.fit_transform(pool.text) for v in VECS]).tocsr()
Xt = sparse.hstack([v.transform(train.text) for v in VECS]).tocsr()
log("features", Xp.shape)


def sgd(alpha=1e-5):
    return SGDClassifier(loss="log_loss", alpha=alpha, max_iter=30, tol=1e-4, class_weight=None,
                         n_jobs=-1, random_state=SEED)


def fit_rows(label_idx, a):
    """Training rows for a model restricted to `label_idx`: pool rows + official fold rows a."""
    pm = np.isin(yp, label_idx)
    tm = np.isin(y[a], label_idx)
    X = sparse.vstack([Xp[pm], Xt[a][tm]]).tocsr()
    yy = np.concatenate([yp[pm], y[a][tm]])
    w = np.concatenate([np.ones(pm.sum()), np.full(tm.sum(), TRAIN_W)])
    for k in label_idx:  # balance classes: balanced accuracy weighs every label equally
        w[yy == k] *= len(yy) / (len(label_idx) * max((yy == k).sum(), 1))
    return X, yy, w


def log_proba(clf, X, label_idx):
    """Log-probabilities in the order of label_idx (clf.classes_ may be any order)."""
    P = np.full((X.shape[0], len(label_idx)), -30.0)
    lp = np.log(np.clip(clf.predict_proba(X), 1e-12, 1))
    for j, k in enumerate(clf.classes_):
        P[:, label_idx.index(k)] = lp[:, j]
    return P


# ------------------------------------------------------------------ generalist (18-way)
ALL = list(range(K))
L_base = np.zeros((len(train), K))
for f, (a, b) in enumerate(FOLDS):
    X, yy, w = fit_rows(ALL, a)
    clf = sgd().fit(X, yy, sample_weight=w / w.mean())
    L_base[b] = log_proba(clf, Xt[b], ALL)
    log(f"generalist fold {f}: BA={balanced_accuracy_score(y[b], L_base[b].argmax(1)):.4f}")


def lsm(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


L_base = lsm(L_base)

# ------------------------------------------------------------------ discover hard groups
pred = L_base.argmax(1)
C = np.zeros((K, K))
for t, p in zip(y, pred):
    C[t, p] += 1
C /= C.sum(1, keepdims=True)
S = (C + C.T) / 2                # symmetric confusion = similarity
np.fill_diagonal(S, 1.0)
Z = linkage(1 - S[np.triu_indices(K, 1)], method="average")
# Cut so that labels confused with each other >= ~8% of the time end up together.
cl = fcluster(Z, t=0.92, criterion="distance")
HARD = [sorted(np.flatnonzero(cl == c).tolist()) for c in np.unique(cl) if (cl == c).sum() > 1]
FAM_GROUPS = [sorted(CI[c] for c in LABELS if FAMILY[c] == f) for f in sorted(set(FAMILY.values()))]
FAM_GROUPS = [g for g in FAM_GROUPS if len(g) > 1]
log("discovered hard groups:", [[LABELS[i] for i in g] for g in HARD])
log("family groups:", [[LABELS[i] for i in g] for g in FAM_GROUPS])
top_conf = sorted(((S[i, j], LABELS[i], LABELS[j]) for i in range(K) for j in range(i + 1, K)), reverse=True)[:12]
for s, i, j in top_conf:
    log(f"  confusion {s:.3f}  {i} <-> {j}")


# ------------------------------------------------------------------ experts (one per group)
def train_experts(group_list):
    """For every group: OOF log P(label | group) on all official rows."""
    out = {}
    for g in group_list:
        Lg = np.zeros((len(train), len(g)))
        for a, b in FOLDS:
            X, yy, w = fit_rows(g, a)
            clf = sgd().fit(X, yy, sample_weight=w / w.mean())
            Lg[b] = log_proba(clf, Xt[b], g)
        out[tuple(g)] = lsm(Lg)
        within = np.isin(y, g)
        acc = balanced_accuracy_score(y[within], np.array(g)[Lg[within].argmax(1)])
        base_acc = balanced_accuracy_score(y[within], np.array(g)[L_base[within][:, g].argmax(1)])
        log(f"expert {[LABELS[i][:14] for i in g]}: within-group BA {acc:.3f} vs generalist {base_acc:.3f}")
    return out


# ------------------------------------------------------------------ combining architectures
def arch_soft_family(L, experts, lam=1.0):
    """E. Mass-preserving: the group's total probability comes from the generalist,
    the split inside the group is a geometric blend of generalist and expert."""
    L = L.copy()
    for g, Le in experts.items():
        g = list(g)
        mass = np.logaddexp.reduce(L[:, g], axis=1, keepdims=True)
        cond = L[:, g] - mass
        L[:, g] = mass + lsm((1 - lam) * cond + lam * Le)
    return L


def arch_cascade(L, experts, lam=1.0):
    """A. Router → expert: only rows whose top label falls in a group get the expert."""
    Ls = arch_soft_family(L, experts, lam)
    top = L.argmax(1)
    out = L.copy()
    for g in experts:
        r = np.isin(top, list(g))
        out[r] = Ls[r]
    return out


def arch_gated(L, experts, lam=1.0, tau=0.5):
    """C. Gating: the expert's say grows with how sure the generalist is that the row
    belongs to the group (soft version of the cascade)."""
    L = L.copy()
    for g, Le in experts.items():
        g = list(g)
        mass = np.logaddexp.reduce(L[:, g], axis=1, keepdims=True)
        gate = np.clip((np.exp(mass) - tau) / (1 - tau), 0, 1) * lam
        cond = L[:, g] - mass
        L[:, g] = mass + lsm((1 - gate) * cond + gate * Le)
    return L


def arch_stack(L, experts):
    """B. Stacking: a multinomial LR over [generalist log-probs, every expert's
    in-group log-probs scattered to 18 columns], fit out-of-fold (meta folds = same folds)."""
    feats = [L]
    for g, Le in experts.items():
        E = np.zeros((len(L), K))
        E[:, list(g)] = Le
        feats.append(E)
    F = np.hstack(feats)
    out = np.zeros_like(L)
    for a, b in FOLDS:
        m = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(F[a], y[a])
        out[b] = m.predict_log_proba(F[b])
    return out


def nested_lambda(fn, L, experts, grid=(0.25, 0.5, 0.75, 1.0)):
    """Choose the blend weight on 4 folds, apply on the 5th: no peeking at the scored fold."""
    out = np.zeros_like(L)
    picks = []
    for a, b in FOLDS:
        sc = [balanced_accuracy_score(y[a], fn(L[a], {g: e[a] for g, e in experts.items()}, lam).argmax(1)) for lam in grid]
        lam = grid[int(np.argmax(sc))]
        picks.append(lam)
        out[b] = fn(L[b], {g: e[b] for g, e in experts.items()}, lam)
    return out, picks


def paired_ci(pred_a, pred_b, B=1000):
    """Prompt-bootstrap CI of BA(b) - BA(a)."""
    r = np.random.RandomState(0)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    d = []
    for _ in range(B):
        ii = np.concatenate([idx[g] for g in r.choice(ug, len(ug))])
        d.append(balanced_accuracy_score(y[ii], pred_b[ii]) - balanced_accuracy_score(y[ii], pred_a[ii]))
    return np.percentile(d, [2.5, 97.5])


results = []


def score(name, L):
    p = L.argmax(1)
    ba = balanced_accuracy_score(y, p)
    lo, hi = paired_ci(L_base.argmax(1), p)
    results.append(dict(arch=name, bal_acc=round(ba, 4), delta_vs_base=round(ba - results[0]["bal_acc"], 4) if results else 0.0,
                        delta_ci=f"[{lo:+.4f}, {hi:+.4f}]"))
    log(f"{name:48s} BA={ba:.4f}  Δ CI [{lo:+.4f}, {hi:+.4f}]")


score("generalist (18-way TF-IDF SGD)", L_base)
for tag, grp in (("discovered", HARD), ("family", FAM_GROUPS)):
    if not grp:
        continue
    EX = train_experts(grp)
    score(f"E soft-family λ=1 [{tag}]", arch_soft_family(L_base, EX, 1.0))
    Ln, picks = nested_lambda(arch_soft_family, L_base, EX)
    score(f"E soft-family nested λ{picks} [{tag}]", Ln)
    score(f"A cascade λ=1 [{tag}]", arch_cascade(L_base, EX, 1.0))
    Ln, picks = nested_lambda(arch_gated, L_base, EX)
    score(f"C gated nested λ{picks} [{tag}]", Ln)
    score(f"B stacking [{tag}]", arch_stack(L_base, EX))
    np.savez_compressed(OUT / f"bench_experts_{tag}.npz", **{"_".join(map(str, g)): e for g, e in EX.items()})

np.save(OUT / "bench_L_base.npy", L_base)
R = pd.DataFrame(results)
R.to_csv(OUT / "bench_results.csv", index=False)
print(R.to_string(index=False))
rec = pd.Series([(L_base.argmax(1)[y == k] == k).mean() for k in range(K)], index=LABELS).sort_values()
print("\ngeneralist recall per label:\n" + rec.round(3).to_string())
json.dump({"hard_groups": [[LABELS[i] for i in g] for g in HARD]}, open(OUT / "hard_groups.json", "w"), indent=1)
log("done")
