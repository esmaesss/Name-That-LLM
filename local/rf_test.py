"""Rhythm/richness features (V2, ~27 dense columns): logistic regression vs random forest vs LightGBM, pool-trained, honest on official."""
import re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
sys.argv = ["x"]; src = open("views_test.py").read()
exec(src[src.index("PR = re.compile"):src.index("Rp = np.nan_to_num")])   # reuse rhythm() exactly
D = Path.home() / "ntl-local" / "data"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); y = tr.model.map(LAB.index).values
pool = pd.read_parquet(D / "pool_sample_3000.parquet"); yp = pool.model.map(LAB.index).values
Rp = np.nan_to_num(np.array([rhythm(t) for t in pool.text])); Rt = np.nan_to_num(np.array([rhythm(t) for t in tr.text]))
sc = StandardScaler().fit(Rp)
m = {"logistic regression": LogisticRegression(C=1, max_iter=3000, class_weight="balanced").fit(sc.transform(Rp), yp).predict(sc.transform(Rt)),
     "random forest (500 trees)": RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=0).fit(Rp, yp).predict(Rt),
     "LightGBM": lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, class_weight="balanced", subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=0).fit(Rp, yp).predict(Rt)}
for n, p in m.items(): print(f"{n:28s} {BA(y, p):.4f}")
