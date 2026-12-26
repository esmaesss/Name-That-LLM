"""
White-box likelihood features on the local RTX 4050 (no Kaggle quota).
A small base LM (Qwen3-1.7B-Base, fp16, ~3.4 GB) reads every official passage once and we summarise
how "surprised" it is: mean/std/quantiles of token log-prob, entropy, rank buckets, and the gap
between the observed log-prob and the expected log-prob (a Fast-DetectGPT-style curvature).
Different LLMs leave different likelihood fingerprints under the same observer.
Test: features alone (LR, prompt-grouped folds) and as extra columns in the TUNED stack (standardize + C=0.01),
with a paired prompt-bootstrap CI. Honest: the LM is never trained on train.csv.
"""
import glob, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-1.7B-Base"
D = Path.home() / "ntl-local" / "data"; OUT = Path.home() / "ntl-local" / "out"
tr = pd.read_csv(D / "train.csv")
tag = MODEL.split("/")[-1]; fp = OUT / f"wb_{tag}.npy"
if not fp.exists():
    tok = AutoTokenizer.from_pretrained(MODEL); m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
    log("loaded", MODEL)
    F = []
    order = np.argsort(tr.text.str.len().values)            # length-sorted batches
    feats = [None] * len(tr)
    B = 4
    for i in range(0, len(order), B):
        idx = order[i:i + B]
        enc = tok([tr.text.iloc[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
        tlp_l, ent_l, el_l, vl_l, rk_l = [], [], [], [], []
        with torch.no_grad():
            hid = m.model(**enc).last_hidden_state[:, :-1]
            tgt = enc.input_ids[:, 1:]; msk = enc.attention_mask[:, 1:].bool()
            for c in range(0, hid.shape[1], 128):                       # chunk positions: never hold full-vocab logits for all tokens
                lp = torch.log_softmax(m.lm_head(hid[:, c:c + 128]).float(), -1); t = tgt[:, c:c + 128]
                tl = lp.gather(-1, t[..., None])[..., 0]; p = lp.exp()
                e1 = (p * lp).sum(-1); e2 = (p * lp * lp).sum(-1)
                tlp_l.append(tl); el_l.append(e1); vl_l.append(e2 - e1 * e1); ent_l.append(-e1)
                rk_l.append((lp > tl[..., None]).sum(-1)); del lp, p
        tlp = torch.cat(tlp_l, 1); ent = torch.cat(ent_l, 1); exp_lp = torch.cat(el_l, 1); var_lp = torch.cat(vl_l, 1); rank = torch.cat(rk_l, 1)
        for k, j in enumerate(idx):
            mk = msk[k]; a = tlp[k][mk].cpu().numpy(); e = ent[k][mk].cpu().numpy(); r = rank[k][mk].cpu().numpy()
            el = exp_lp[k][mk].cpu().numpy(); vl = var_lp[k][mk].cpu().numpy()
            curv = (a.sum() - el.sum()) / np.sqrt(vl.sum() + 1e-6)          # Fast-DetectGPT score
            feats[j] = np.r_[a.mean(), a.std(), np.percentile(a, [5, 25, 50, 75, 95]), e.mean(), e.std(),
                             (r == 0).mean(), (r < 3).mean(), (r < 10).mean(), (r >= 100).mean(), np.log1p(r).mean(),
                             curv, (a - el).mean(), np.log(len(a)),
                             a[: len(a) // 3].mean(), a[len(a) // 3: 2 * len(a) // 3].mean(), a[2 * len(a) // 3:].mean()]
        if i % 400 == 0: log(i, "/", len(tr))
    np.save(fp, np.array(feats)); del m; torch.cuda.empty_cache()
W = np.load(fp); log("features", W.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.model_selection import StratifiedGroupKFold
LAB = sorted(tr.model.unique()); y = tr.model.map(LAB.index).values; g = tr.prompt_id.values
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tr, y, g))
def lsm(L): L = L - L.max(1, keepdims=True); return L - np.log(np.exp(L).sum(1, keepdims=True))
def load(f):
    d = np.load(f, allow_pickle=True); pos = pd.Series(np.arange(len(d["ids"])), index=d["ids"].astype(str)).loc[tr.id.astype(str)].values
    return lsm(d["lp"][pos][:, [list(d["labels"].astype(str)).index(c) for c in LAB]].astype(np.float64))
base = [load(f) for f in sorted(glob.glob(str(D / "sid" / "oof__*.npz")))]
def stack(Ls, C=0.01):
    X = np.hstack(Ls); o = np.zeros((len(tr), len(LAB)))
    for a, b in FOLDS:
        s = StandardScaler().fit(X[a]); o[b] = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(s.transform(X[a]), y[a]).predict_log_proba(s.transform(X[b]))
    return o
def ci(pa, pb, B=1000):
    r = np.random.RandomState(0); ug = np.unique(g); by = {k: np.flatnonzero(g == k) for k in ug}; dd = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))]); dd.append(BA(y[ii], pb[ii]) - BA(y[ii], pa[ii]))
    return np.percentile(dd, [2.5, 97.5])
alone = stack([W], C=1.0); log(f"white-box features alone {BA(y, alone.argmax(1)):.4f}  (chance 0.056)")
s7 = stack(base); log(f"tuned 7-reader stack {BA(y, s7.argmax(1)):.4f}")
for C in (0.01, 0.03):
    s8 = stack(base + [W], C=C); lo, hi = ci(s7.argmax(1), s8.argmax(1))
    log(f"+ white-box (C={C})   {BA(y, s8.argmax(1)):.4f}  gain CI [{lo:+.4f}, {hi:+.4f}]")
