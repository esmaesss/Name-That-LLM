"""
Free fidelity check: do our AI Studio Gemini generations look like the competition's Gemini passages?
Signals: em-dash rate (forum #763835: fresh Vertex output uses em dashes, competition Gemini almost never),
length, paragraph/markdown shape, and how a pool-trained TF-IDF model labels them (vs official passages of the same label).
"""
import glob, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
D = Path.home() / "ntl-local" / "data"
rows = []
for f in glob.glob("gen/data/generations_*.jsonl"):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        t = r.get("text") or r.get("passage") or r.get("response")
        lab = r.get("label") or r.get("model_version") or r.get("model")
        if t and lab: rows.append(dict(text=t, model=lab, requested=r.get("model"), served=r.get("model_version") or r.get("modelVersion")))
gen = pd.DataFrame(rows); print("generated rows:", len(gen)); print(gen.groupby(["requested", "model"]).size().to_string(), "\n")
tr = pd.read_csv(D / "train.csv"); off = tr[tr.model.str.startswith("gemini-3.") & tr.model.str.contains("flash")]
def stats(s):
    w = s.str.split().str.len()
    return pd.Series({"n": len(s), "words (median)": w.median(), "em dash per 100 words": (s.str.count("—") / w * 100).mean(),
                      "% with em dash": (s.str.contains("—")).mean() * 100, "% multi-paragraph": s.str.contains("\n").mean() * 100,
                      "% markdown (*,#)": s.str.contains(r"\*\*|^#", regex=True).mean() * 100, "commas per 100 words": (s.str.count(",") / w * 100).mean()})
T = {}
for m in sorted(gen.model.unique()):
    if m in set(off.model): T[f"{m} · official"] = stats(off[off.model == m].text); T[f"{m} · ours"] = stats(gen[gen.model == m].text)
print(pd.DataFrame(T).T.round(2).to_string())
pool = pd.read_parquet(D / "pool_sample_3000.parquet"); LAB = sorted(tr.model.unique())
vec = [TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=200_000, dtype=np.float32),
       TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=100_000, dtype=np.float32)]
X = sparse.hstack([v.fit_transform(pool.text) for v in vec]).tocsr()
clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=20, tol=None, class_weight="balanced", random_state=0, n_jobs=-1).fit(X, pool.model)
enc = lambda s: sparse.hstack([v.transform(s) for v in vec]).tocsr()
print("\npool-trained model on each set: % predicted exactly right / % predicted as SOME gemini flash")
for m in sorted(gen.model.unique()):
    for name, s in (("official", off[off.model == m].text), ("ours", gen[gen.model == m].text)):
        if len(s) == 0: continue
        p = clf.predict(enc(s)); print(f"{m:18s} {name:9s} n={len(s):3d}  exact {np.mean(p == m)*100:5.1f}%  any-flash {np.mean(pd.Series(p).str.contains('flash'))*100:5.1f}%")
