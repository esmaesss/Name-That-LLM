"""
Evaluate the NTL-09 readers (CPU only, small files).
1. Filtered vs random reader on half B (prompts unseen by the filter and both readers),
   with a paired prompt-bootstrap CI.
2. Random-arm reader (never saw official data -> honest on all 2,699 rows) added as an
   8th member to the stack of 7 shared reader OOFs; nested 5-fold stacker, paired CI.
"""
import glob
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.model_selection import StratifiedGroupKFold

D = Path.home() / "ntl-local" / "data"; N9 = Path.home() / "ntl-local" / "k" / "n09"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); y = tr.model.map(LAB.index).values
g = tr.prompt_id.values

def load(f):
    d = np.load(f, allow_pickle=True)
    pos = pd.Series(np.arange(len(d["ids"])), index=d["ids"].astype(str)).loc[tr.id.astype(str)].values
    L = d["lp"][pos][:, [list(d["labels"].astype(str)).index(c) for c in LAB]].astype(np.float64)
    return L - np.log(np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)) - L.max(1, keepdims=True)

def ci(pa, pb, mask, B=1000):
    r = np.random.RandomState(0); idx = np.flatnonzero(mask); gg = g[idx]; ug = np.unique(gg)
    by = {k: idx[gg == k] for k in ug}; d = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))])
        d.append(BA(y[ii], pb[ii]) - BA(y[ii], pa[ii]))
    return np.percentile(d, [2.5, 97.5])

off = pd.read_parquet(N9 / "official.parquet").set_index("id").loc[tr.id]
B = (off.half == "B").values
fid, rnd = load(N9 / "reader_fid.npz"), load(N9 / "reader_rand.npz")
print("== 1. filtered vs random reader (half B,", B.sum(), "rows)")
for n, L in (("filtered", fid), ("random", rnd)):
    print(f"{n:9s} BA {BA(y[B], L[B].argmax(1)):.4f}")
lo, hi = ci(rnd.argmax(1), fid.argmax(1), B); print(f"filtered - random: [{lo:+.4f}, {hi:+.4f}]")
print("random reader on ALL rows:", round(BA(y, rnd.argmax(1)), 4))
rec = pd.Series([BA(y[y == k] * 0, (rnd.argmax(1)[y == k] == k).astype(int) * 0) if False else (rnd.argmax(1)[y == k] == k).mean() for k in range(len(LAB))], index=LAB)
print("per-class recall (random reader):\n", rec.round(3).to_string())

print("\n== 2. random reader as an 8th stack member (all rows, nested 5-fold)")
readers = [load(f) for f in sorted(glob.glob(str(D / "sid" / "oof__*.npz")))]
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tr, y, g))
def stack(Ls):
    R = np.hstack(Ls); out = np.zeros((len(tr), len(LAB)))
    for a, b in folds:
        out[b] = LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced").fit(R[a], y[a]).predict_log_proba(R[b])
    return out
s7, s8 = stack(readers), stack(readers + [rnd])
print(f"7 shared readers {BA(y, s7.argmax(1)):.4f} | + NTL-09 reader {BA(y, s8.argmax(1)):.4f}")
lo, hi = ci(s7.argmax(1), s8.argmax(1), np.ones(len(tr), bool)); print(f"gain CI [{lo:+.4f}, {hi:+.4f}]")
w = rnd.argmax(1) == y; wrong7 = s7.argmax(1) != y
print(f"on the {wrong7.sum()} rows the 7-reader stack gets wrong, NTL-09 reader is right {w[wrong7].mean():.3f}")
