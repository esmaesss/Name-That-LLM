"""
CPU screening of candidate data arms for the next GPU reader (rule: screen cheaply, GPU only for winners).

Every arm = a different way of choosing pool rows. Same model for all (TF-IDF + SGD), trained on POOL
ONLY and scored on all 2,699 official passages -> honest. Paired prompt-bootstrap CI vs the base arm.

Base cleaning for all arms (project rules + rules safety):
  drop near-train prompts / train-prompt regenerations / Gemini-3.7 routing risk / Kimi not reasoning=high,
  drop proxy rows generated AFTER the organiser's ruling (flag_kb_proxy_after_ruling; status unanswered),
  drop exact official duplicates.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score as BA

D = Path.home() / "ntl-local" / "data"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); y = tr.model.map(LAB.index).values; g = tr.prompt_id.values
cols = ["text", "model", "w", "prompt_group", "n_words", "source_dataset", "gen_reasoning", "flag_kb_proxy",
        "flag_kb_proxy_after_ruling", "flag_near_train_prompt", "flag_train_prompt_regen", "flag_gemini37_routing_risk"]
p = pd.read_parquet(D / "ntl_open_pool.parquet", columns=cols)
f = lambda c: p[c].fillna(False).astype(bool)
keep = ~(f("flag_near_train_prompt") | f("flag_train_prompt_regen") | f("flag_kb_proxy_after_ruling"))
keep &= ~((p.model == "gemini-3.7-flash") & f("flag_gemini37_routing_risk"))
keep &= ~((p.model == "kimi-k3") & (p.gen_reasoning != "high"))
p = p[keep & p.model.isin(LAB)].drop_duplicates("text"); p = p[~p.text.isin(set(tr.text))].reset_index(drop=True)
print("clean pool", len(p), p.model.value_counts().min(), "rows in smallest label", flush=True)
rng = np.random.RandomState(42)
p["_k"] = np.log(rng.rand(len(p))) / p.w.clip(lower=1e-6).values      # Efraimidis–Spirakis key (weighted)
p["_u"] = rng.rand(len(p))                                            # uniform key

def top(df, key, n): return df.sort_values(key, ascending=False).groupby("model", group_keys=False).head(n)
# length bins of official passages (label-free histogram) for the length-matched arm
bins = np.array([0, 60, 90, 120, 150, 180, 220, 300, 10_000]); offh = np.histogram(tr.text.str.split().str.len(), bins)[0] / len(tr)
def length_matched(df, n):
    out = []
    for m, gdf in df.groupby("model"):
        b = np.digitize(gdf.n_words.fillna(0), bins) - 1
        for i, share in enumerate(offh):
            out.append(gdf[b == i].sort_values("_k", ascending=False).head(int(round(share * n))))
    return pd.concat(out)
def prompt_diverse(df, n):
    d = df.sort_values("_k", ascending=False).drop_duplicates(["model", "prompt_group"])
    return top(d, "_k", n)
def source_capped(df, n, cap=0.35):
    out = []
    for m, gdf in df.groupby("model"):
        gdf = gdf.sort_values("_k", ascending=False); gdf = gdf[gdf.groupby("source_dataset").cumcount() < int(cap * n)]
        out.append(gdf.head(n))
    return pd.concat(out)

N = 3000
ARMS = {
    "A base: weighted 3k/label": lambda: top(p, "_k", N),
    "B more data: weighted 8k/label": lambda: top(p, "_k", 8000),
    "C unweighted 3k/label": lambda: top(p, "_u", N),
    "D one row per prompt 3k/label": lambda: prompt_diverse(p, N),
    "E length-matched 3k/label": lambda: length_matched(p, N),
    "F source-capped (≤35%) 3k/label": lambda: source_capped(p, N),
    "G no proxy rows at all 3k/label": lambda: top(p[~p.flag_kb_proxy.fillna(False).astype(bool)], "_k", N),
}
def ci(pa, pb, B=1000):
    r = np.random.RandomState(0); ug = np.unique(g); by = {k: np.flatnonzero(g == k) for k in ug}; d = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))]); d.append(BA(y[ii], pb[ii]) - BA(y[ii], pa[ii]))
    return np.percentile(d, [2.5, 97.5])
res, base_pred = [], None
for name, make in ARMS.items():
    a = make(); ya = a.model.map(LAB.index).values
    vec = [TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=200_000, dtype=np.float32),
           TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=100_000, dtype=np.float32)]
    Xa = sparse.hstack([v.fit_transform(a.text) for v in vec]).tocsr(); Xt = sparse.hstack([v.transform(tr.text) for v in vec]).tocsr()
    clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=20, tol=None, class_weight="balanced", random_state=0, n_jobs=-1).fit(Xa, ya)
    pred = clf.predict(Xt); s = BA(y, pred)
    if base_pred is None: base_pred, lo, hi = pred, 0, 0
    else: lo, hi = ci(base_pred, pred)
    res.append(dict(arm=name, rows=len(a), bal_acc=round(s, 4), gain=round(s - res[0]["bal_acc"], 4) if res else 0.0, ci=f"[{lo:+.4f}, {hi:+.4f}]"))
    print(res[-1], flush=True); del Xa, Xt
T = pd.DataFrame(res); print("\n" + T.to_string(index=False)); T.to_csv(Path.home() / "ntl-local" / "out" / "arm_screen.csv", index=False)
