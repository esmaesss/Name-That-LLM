"""
Likelihood agent for the GLM-5.3 / GLM-5.3-Flash / Claude-Fable-5 corner.

Different information, on purpose
---------------------------------
TF-IDF sees which character/word patterns occur. This agent instead asks the open-weight
models themselves: "how natural is this passage to GLM-5.3, and to GLM-5.3-Flash?"
A model finds its own writing unsurprising (high log-prob, low rank, low entropy), so
these numbers carry authorship evidence that no n-gram view contains.

Features: the public precomputed per-passage scores (teddybrown414/glm53-user-prefix-
likelihood-ntl-train, IQ3_XXS llama.cpp builds, 256-token prefix): 24 statistics under
each of GLM-5.3 and GLM-5.3-Flash, plus contrasts (GLM-5.3 minus Flash), which separate
the two GLM siblings from each other, and both of them from Fable.

Model: within-group classifier (3 labels), fit on the 4 training folds' in-group official
rows, predicting every row of the 5th fold -> OOF log P(label | group).
Compared: logistic regression vs LightGBM (small data: 450 in-group rows).
Saved as out/lik_glmfable.npy for combine.py.
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path.home() / "ntl-local" / "data"
OUT = Path.home() / "ntl-local" / "out"
GROUP = ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]

train = pd.read_csv(DATA / "train.csv")
LABELS = sorted(train.model.unique())
y_all = train.model.map({c: i for i, c in enumerate(LABELS)}).values
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(train, y_all, train.prompt_id))

F = pd.read_csv(DATA / "glm" / "features_256.csv").set_index("id").loc[train.id]
# Contrasts: the same statistic under the two GLM siblings. A GLM-5.3 passage should look
# relatively more natural to GLM-5.3 than to Flash, and vice versa.
for c in [c.split(":", 1)[1] for c in F.columns if c.startswith("glm53:")]:
    if f"flash:{c}" in F:
        F[f"diff:{c}"] = F[f"glm53:{c}"] - F[f"flash:{c}"]
X = F.fillna(0).values.astype(np.float32)
print("features", X.shape)

gi = {c: i for i, c in enumerate(GROUP)}
in_g = train.model.isin(GROUP).values
yg = np.array([gi.get(c, -1) for c in train.model])

# Single-feature sanity check: how well does "is this natural to GLM" separate GLM from Fable?
glm_vs_fable = in_g & (train.model != "glm-5.3-flash").values
print("AUC glm-5.3 vs fable, glm53:lp_mean:",
      round(roc_auc_score(train.model[glm_vs_fable] == "glm-5.3", F["glm53:lp_mean"][glm_vs_fable]), 3))


def oof(make):
    L = np.zeros((len(train), len(GROUP)))
    for a, b in FOLDS:
        a = a[in_g[a]]
        m = make().fit(X[a], yg[a])
        L[b] = np.log(np.clip(m.predict_proba(X[b]), 1e-9, 1))
    return L


models = {
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000, class_weight="balanced")),
    "lgbm": lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=15,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.6, class_weight="balanced",
                                       verbose=-1, random_state=42),
}
res = {}
for name, make in models.items():
    L = oof(make)
    res[name] = L
    print(f"{name:7s} within-group BA {balanced_accuracy_score(yg[in_g], L[in_g].argmax(1)):.4f}  "
          f"recalls {[round((L[in_g].argmax(1)[yg[in_g] == k] == k).mean(), 3) for k in range(3)]}")
L = (res["logreg"] + res["lgbm"]) / 2  # two different learners: average their log-probs
print(f"avg     within-group BA {balanced_accuracy_score(yg[in_g], L[in_g].argmax(1)):.4f}")
np.save(OUT / "lik_glmfable.npy", L)
