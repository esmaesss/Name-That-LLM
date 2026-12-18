"""
NTL-06 · Train the final Gemini Flash agent (3.6 / 3.7 / 3.8) once and save it.

Same recipe as NTL-04's best variant ("external + train", BA 0.598 -> 0.633 with calibration):
  * Open Pool Flash rows (quality weight `w`) + c0nn1e real 3.7/3.8 matched pairs
    (served model == label, format ok) + ALL official Flash rows (weight 5: target distribution);
  * TF-IDF char 1–5 + word 1–2 (case and punctuation kept) -> multinomial logistic regression,
    class-balanced weights;
  * per-class calibration biases learned out-of-fold in NTL-04 (identical in 5/5 folds):
    3.6 = 0, 3.7 = +1.0, 3.8 = -0.5. External "3.7" text is shifted from the host's 3.7;
    the bias moves the operating point back.
Output: flash_agent.joblib (vectorizers + classifier) and flash_agent.json (labels, biases).
Runs on the SAME docker image as the submission notebook so the pickled sklearn objects load.
"""
import glob, json, time
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)
FLASH = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
BIAS = [0.0, 1.0, -0.5]
find = lambda p: sorted(glob.glob(p, recursive=True))[0]

train = pd.read_csv(find("/kaggle/input/**/name-that-llm/train.csv"))
off = train[train.model.isin(FLASH)].assign(weight=5.0)[["text", "model", "weight"]]

pool_path = find("/kaggle/input/**/ntl_open_pool.parquet")
pool = pq.read_table(pool_path, columns=["text", "model", "w"], filters=[("model", "in", FLASH)]).to_pandas()
pool = pool.rename(columns={"w": "weight"})
c0 = pd.read_csv(find("/kaggle/input/**/ntl-gemini-37-38-flash-matched-pairs/**/generations.csv"))
c0 = c0[(c0.model == c0.model_version) & c0.format_ok].assign(weight=1.0)[["text", "model", "weight"]]
ext = pd.concat([pool, c0], ignore_index=True).drop_duplicates("text")
df = pd.concat([ext, off], ignore_index=True)
log("rows by label:", df.model.value_counts().to_dict())

vecs = [
    TfidfVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=400_000),
    TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False, sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b|[^\w\s]", min_df=2, max_features=200_000),
]
X = sparse.hstack([v.fit_transform(df.text) for v in vecs]).tocsr()
y = df.model.map({c: i for i, c in enumerate(FLASH)}).values
w = df.weight.values.astype(float)
for k in range(3):  # class balance: balanced accuracy weighs every label equally
    w[y == k] *= len(y) / (3 * (y == k).sum())
clf = LogisticRegression(C=4.0, max_iter=3000).fit(X, y, sample_weight=w / w.mean())
log("fitted", X.shape)

# Sanity check on the official rows (in-sample, so optimistic; the honest number is NTL-04's 0.633).
Xo = sparse.hstack([v.transform(off.text) for v in vecs]).tocsr()
pred = (clf.predict_log_proba(Xo) + BIAS).argmax(1)
log("in-sample recalls", [round((pred[off.model.values == c] == i).mean(), 3) for i, c in enumerate(FLASH)])

joblib.dump({"vecs": vecs, "clf": clf}, "/kaggle/working/flash_agent.joblib", compress=3)
json.dump({"labels": FLASH, "bias": BIAS, "oof_ba_ntl04": 0.6333, "recipe": "pool+c0pairs+train(w5), tfidf char1-5+word1-2, LR C=4"},
          open("/kaggle/working/flash_agent.json", "w"), indent=1)
log("saved")
