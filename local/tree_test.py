"""
Rhythm/richness view (V2, ~27 dense columns: sentence-length stats, vocabulary richness, Zipf slope,
punctuation and praise/hedge rates). Which learner reads it best?
logistic regression vs random forest vs LightGBM vs XGBoost. Pool-only training -> honest on 2,699 official rows.
CPU only.
"""
from pathlib import Path
import numpy as np, pandas as pd, re
from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb, xgboost as xgb

src = open("views_test.py").read()
exec(src[src.index("PR = re.compile"):src.index("Rp = np.nan_to_num")])          # the exact rhythm() used in views_test
D = Path.home() / "ntl-local" / "data"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); y = tr.model.map(LAB.index).values; g = tr.prompt_id.values
pool = pd.read_parquet(D / "pool_sample_3000.parquet"); yp = pool.model.map(LAB.index).values
Rp = np.nan_to_num(np.array([rhythm(t) for t in pool.text])); Rt = np.nan_to_num(np.array([rhythm(t) for t in tr.text]))
sw = compute_sample_weight("balanced", yp); sc = StandardScaler().fit(Rp)
P = {}
P["logistic regression"] = LogisticRegression(C=1, max_iter=3000, class_weight="balanced").fit(sc.transform(Rp), yp).predict_proba(sc.transform(Rt))
P["random forest (500 trees)"] = RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=0).fit(Rp, yp).predict_proba(Rt)
P["LightGBM"] = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, verbose=-1, random_state=0).fit(Rp, yp, sample_weight=sw).predict_proba(Rt)
P["XGBoost"] = xgb.XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=7, subsample=0.8, colsample_bytree=0.8,
                                 tree_method="hist", device="cpu", n_jobs=-1, random_state=0).fit(Rp, yp, sample_weight=sw).predict_proba(Rt)
def ci(pa, pb, B=1000):
    r = np.random.RandomState(0); ug = np.unique(g); by = {k: np.flatnonzero(g == k) for k in ug}; d = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))]); d.append(BA(y[ii], pb[ii]) - BA(y[ii], pa[ii]))
    return np.percentile(d, [2.5, 97.5])
base = P["logistic regression"].argmax(1)
print("rhythm view, 27 features, chance 0.056")
for n, p in P.items():
    lo, hi = ci(base, p.argmax(1)) if n != "logistic regression" else (0, 0)
    print(f"{n:28s} {BA(y, p.argmax(1)):.4f}   vs logistic regression CI [{lo:+.4f}, {hi:+.4f}]")
# does the best tree view add to TF-IDF? (nested per-model gate from views_test)
V0 = np.load(Path.home() / "ntl-local" / "out" / "views.npz")["V0"]
best = max([k for k in P if k != "logistic regression"], key=lambda k: BA(y, P[k].argmax(1)))
lsm = lambda L: L - L.max(1, keepdims=True) - np.log(np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True))
from sklearn.model_selection import StratifiedGroupKFold
F = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tr, y, g))
Lb, Lt = lsm(V0), lsm(np.log(np.clip(P[best], 1e-9, 1))); out = np.zeros_like(Lb)
for a, b in F:
    lam = max((0, .1, .2, .3, .5), key=lambda l: BA(y[a], (Lb[a] + l * Lt[a]).argmax(1)))
    out[b] = Lb[b] + lam * Lt[b]; print("fold lambda", lam)
lo, hi = ci(Lb.argmax(1), out.argmax(1))
print(f"TF-IDF {BA(y, Lb.argmax(1)):.4f} -> TF-IDF + {best} rhythm {BA(y, out.argmax(1)):.4f}  CI [{lo:+.4f}, {hi:+.4f}]")

print("\n== same single-weight blend with every learner (attribution)")
np.save(Path.home() / "ntl-local" / "out" / "rhythm_tree_probs.npy", np.stack([P[k] for k in P]))
for n in P:
    Lt = lsm(np.log(np.clip(P[n], 1e-9, 1))); out = np.zeros_like(Lb); lams = []
    for a, b in F:
        lam = max((0, .1, .2, .3, .5), key=lambda l: BA(y[a], (Lb[a] + l * Lt[a]).argmax(1))); lams.append(lam)
        out[b] = Lb[b] + lam * Lt[b]
    lo, hi = ci(Lb.argmax(1), out.argmax(1))
    print(f"TF-IDF + {n:28s} {BA(y, out.argmax(1)):.4f}  gain {BA(y, out.argmax(1)) - BA(y, Lb.argmax(1)):+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  λ {lams}")
