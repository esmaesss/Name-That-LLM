"""
NTL-04 · Gemini Flash family specialist (3.6 vs 3.7 vs 3.8), measured honestly.

Question
--------
The 0.744 stack usually knows a passage is "a Gemini Flash", but often not WHICH Flash
(train recall 0.45–0.59 for these classes). Can external, real-API data teach a 3-way
specialist that beats chance on the official train passages?

Why the test is honest
----------------------
The specialist is trained ONLY on external data (Open Pool + c0nn1e 3.7/3.8 matched pairs
+ our own AI Studio generations if attached). None of it contains train prompts, so the
450 official Flash passages in train.csv are an untouched test set: no folds needed.
A second variant adds train rows with prompt-grouped CV, to see what train adds on top.

Ablation over data sources tells us which source carries the signal, so later spending of
quota/GPU goes where it matters.

Output: flash_oof.npz with per-row 3-way log-probs for train's Flash rows (for stacking later)
and results.csv with every number printed here.
"""
import glob
import os
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

T0 = time.time()
FLASH = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
CI = {c: i for i, c in enumerate(FLASH)}
RESULTS = []


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    return hits[0] if hits else None


# ---------------------------------------------------------------- data
train = pd.read_csv(find("/kaggle/input/**/name-that-llm/train.csv"))
test_rows = train[train.model.isin(FLASH)].reset_index(drop=True)  # 450 rows, 150 per class
y_test = test_rows.model.map(CI).values
log("official Flash rows:", len(test_rows), test_rows.model.value_counts().to_dict())

sources = {}

pool_path = find("/kaggle/input/**/ntl_open_pool.parquet")
if pool_path:
    import pyarrow.parquet as pq

    cols = [c for c in ("text", "model", "match_weight", "w", "source", "prompt_canon")
            if c in pq.read_schema(pool_path).names]
    pool = pq.read_table(pool_path, columns=cols, filters=[("model", "in", FLASH)]).to_pandas()
    pool["weight"] = pool["w"] if "w" in pool else pool.get("match_weight", 1.0)
    sources["pool"] = pool
    log("pool Flash rows:", pool.model.value_counts().to_dict())

pairs_path = find("/kaggle/input/**/ntl-gemini-37-38-flash-matched-pairs/**/generations.csv")
if pairs_path:
    c0 = pd.read_csv(pairs_path)
    # Trust the served model version, and keep only well-formed answers.
    c0 = c0[(c0.model == c0.model_version) & c0.format_ok].copy()
    c0["weight"] = 1.0
    c0["prompt_canon"] = c0.prompt_id
    sources["pairs"] = c0
    log("matched-pairs rows:", c0.model.value_counts().to_dict())

own_path = find("/kaggle/input/**/ntl-gemini-free-gen/**/generations.jsonl")
if own_path:
    own = pd.read_json(own_path, lines=True)
    own = own[own.usable].copy()
    own["weight"] = 1.0
    own["prompt_canon"] = own.prompt_id
    sources["own"] = own
    log("own AI Studio rows:", own.model.value_counts().to_dict())

# Remove exact duplicates across sources (several public datasets re-share the same rows).
for name in list(sources):
    sources[name] = sources[name].drop_duplicates("text")[["text", "model", "weight", "prompt_canon"]]
    sources[name]["src"] = name


# ---------------------------------------------------------------- model
def vectorizers():
    # Raw case and punctuation kept on purpose: typography (em dash, curly quotes) is a strong cue.
    return [
        TfidfVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False, sublinear_tf=True,
                        min_df=3, max_features=400_000),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False, sublinear_tf=True,
                        token_pattern=r"(?u)\b\w+\b|[^\w\s]", min_df=2, max_features=200_000),
    ]


def fit_predict(train_df, eval_texts, C=4.0):
    """Fit TF-IDF+LR on train_df, return log-probs over FLASH for eval_texts."""
    vecs = vectorizers()
    X = sparse.hstack([v.fit_transform(train_df.text) for v in vecs]).tocsr()
    Xe = sparse.hstack([v.transform(eval_texts) for v in vecs]).tocsr()
    y = train_df.model.map(CI).values
    # Balance classes so the decision matches balanced accuracy; keep per-row source weights.
    w = train_df.weight.values.astype(float)
    for k in range(len(FLASH)):
        w[y == k] *= len(y) / (len(FLASH) * max((y == k).sum(), 1))
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit(X, y, sample_weight=w / w.mean())
    return clf.predict_log_proba(Xe)


def bootstrap_ci(y, pred, groups, B=1000, seed=0):
    """Prompt-level bootstrap: answers to one prompt are dependent, so resample prompts."""
    r = np.random.RandomState(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    s = []
    for _ in range(B):
        ii = np.concatenate([idx[g] for g in r.choice(ug, len(ug))])
        s.append(balanced_accuracy_score(y[ii], pred[ii]))
    return np.percentile(s, [2.5, 97.5])


def report(name, logp):
    pred = logp.argmax(1)
    ba = balanced_accuracy_score(y_test, pred)
    lo, hi = bootstrap_ci(y_test, pred, test_rows.prompt_id.values)
    rec = np.diag(confusion_matrix(y_test, pred, labels=range(3))) / 150
    RESULTS.append(dict(variant=name, bal_acc=round(ba, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                        **{f"recall_{c[7:10]}": round(r, 3) for c, r in zip(FLASH, rec)}))
    log(f"{name:38s} 3-way BA={ba:.4f}  95% CI [{lo:.3f}, {hi:.3f}]  recalls {np.round(rec, 3)}")
    return ba


log("chance level for 3-way balanced accuracy = 0.333")

# ---------------------------------------------------------------- A. external data only (untouched test)
saved = {}
combos = [[s] for s in sources] + ([list(sources)] if len(sources) > 1 else [])
for combo in combos:
    df = pd.concat([sources[s] for s in combo], ignore_index=True)
    if df.model.nunique() < 3:
        log("skip", combo, "- not all three Flash labels present")
        continue
    lp = fit_predict(df, test_rows.text)
    report("external: " + "+".join(combo), lp)
    saved["ext_" + "_".join(combo)] = lp

# ---------------------------------------------------------------- B. external + train, prompt-grouped CV
if sources:
    ext = pd.concat(sources.values(), ignore_index=True)
    TRAIN_W = 5.0  # an official row is worth more than an external one: it IS the target distribution
    lp_cv = np.zeros((len(test_rows), 3))
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(test_rows, y_test, test_rows.prompt_id):
        part = test_rows.iloc[a].assign(weight=TRAIN_W, prompt_canon=test_rows.prompt_id.iloc[a], src="train")
        lp_cv[b] = fit_predict(pd.concat([ext, part[ext.columns]], ignore_index=True), test_rows.text.iloc[b])
    report("external + train (5-fold grouped)", lp_cv)
    saved["ext_plus_train_cv"] = lp_cv

# Train-only reference, same CV.
lp_tr = np.zeros((len(test_rows), 3))
for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(test_rows, y_test, test_rows.prompt_id):
    part = test_rows.iloc[a].assign(weight=1.0)
    lp_tr[b] = fit_predict(part, test_rows.text.iloc[b])
report("train only (5-fold grouped)", lp_tr)

pd.DataFrame(RESULTS).to_csv("/kaggle/working/results.csv", index=False)
np.savez_compressed("/kaggle/working/flash_oof.npz", ids=test_rows.id.values, y=y_test, **saved)
print(pd.DataFrame(RESULTS).to_string(index=False))
log("done")
