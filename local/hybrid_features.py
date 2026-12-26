"""
Hybrid agent team with feature extraction, measured honestly (CPU only).

Design (the user's "hybrid agents" idea + per-model signature features)
----------------------------------------------------------------------
1. Base = strong stack: 7 shared LLM readers -> logistic stacker, plus the GLM-likelihood agent
   inside its family (nested lambda, calibrated). This mimics what the submitted public stack
   already knows (readers + GLM stage), so a gain here is a gain over the real submission.
2. Feature bank (~170 hand-made features, grouped):
     typo   : typography / unicode punctuation rates (curly quotes, dashes, ellipsis, ...)
     rhythm : sentence and word length statistics, paragraphs, commas per sentence, ...
     open   : how the passage opens and closes (first-word classes, "Behold", "Picture", ...)
     lex    : function-word profile (Burrows-style) + hedge / praise / sensory word rates
3. Family specialists: for each lab (Claude, Gemini, GPT, GLM) an XGBoost model reads
   [base in-family log-probs + chosen feature groups] and decides only BETWEEN SIBLINGS.
   Its output replaces part of the base's in-family split; the family's total mass is kept.
4. Router decisions, per family, chosen on the 4 training folds and applied to the 5th:
   which feature groups the specialist uses (none / each / all) and its weight lambda.
   So every family decides for itself which features help it and how much to trust them.
Outputs: per-family decisions, nested OOF balanced accuracy, paired prompt-bootstrap CI.
"""
import glob, re, string, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as BA
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

T0 = time.time()
D = Path.home() / "ntl-local" / "data"; OUT = Path.home() / "ntl-local" / "out"
tr = pd.read_csv(D / "train.csv"); LAB = sorted(tr.model.unique()); K = len(LAB)
y = tr.model.map(LAB.index).values; g = tr.prompt_id.values
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(tr, y, g))
FAM = {"claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
       "gemini": ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
       "gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
       "glm": ["glm-5.3", "glm-5.3-flash"]}
GLMF = ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]

def lsm(L):
    L = L - L.max(1, keepdims=True); return L - np.log(np.exp(L).sum(1, keepdims=True))

# ------------------------------------------------------------------ 1. base: stack + GLM agent
R = []
for f in sorted(glob.glob(str(D / "sid" / "oof__*.npz"))):
    d = np.load(f, allow_pickle=True)
    pos = pd.Series(np.arange(len(d["ids"])), index=d["ids"].astype(str)).loc[tr.id].values
    R.append(lsm(d["lp"][pos][:, [list(d["labels"].astype(str)).index(c) for c in LAB]].astype(np.float64)))
R = np.hstack(R); stack = np.zeros((len(tr), K))
for a, b in FOLDS:
    stack[b] = LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced").fit(R[a], y[a]).predict_log_proba(R[b])

def in_family(L, gi, Le, lam):
    L = L.copy(); mass = np.logaddexp.reduce(L[:, gi], axis=1, keepdims=True)
    L[:, gi] = mass + lsm((1 - lam) * (L[:, gi] - mass) + lam * Le); return L

def fit_bias(Le, rows, gi, grid=np.arange(-1.5, 1.51, 0.25)):
    m = rows[np.isin(y[rows], gi)]; yg = np.array([gi.index(v) for v in y[m]]); bb = np.zeros(len(gi))
    for _ in range(2):
        for j in range(1, len(gi)):
            bb[j] = max(grid, key=lambda v: BA(yg, (Le[m] + np.where(np.arange(len(gi)) == j, v, bb)).argmax(1)))
    return bb

base = stack.copy()
if (OUT / "lik_glmfable.npy").exists():
    lik = lsm(np.load(OUT / "lik_glmfable.npy")); gi = [LAB.index(c) for c in GLMF]
    for a, b in FOLDS:
        Lc = lsm(lik + fit_bias(lik, a, gi))
        lam = max((0, .25, .5, .75), key=lambda l: BA(y[a], in_family(stack[a], gi, Lc[a], l).argmax(1)))
        base[b] = in_family(stack[b], gi, Lc[b], lam)
print(f"stack {BA(y, stack.argmax(1)):.4f} | base = stack + GLM agent {BA(y, base.argmax(1)):.4f}  [{time.time()-T0:.0f}s]")

# ------------------------------------------------------------------ 2. feature bank
SENT = re.compile(r"(?<=[.!?])\s+"); WORD = re.compile(r"[A-Za-z']+")
FUNC = ("the a an and but or of to in on at for with by from as is was are were be been it its this that these those "
        "there here which who whom whose what when where while not no so very just only even also yet still such").split()
HEDGE = "perhaps maybe might seems somehow almost nearly quietly gently softly slowly".split()
PRAISE = "beautiful stunning remarkable extraordinary breathtaking magnificent vibrant timeless elegant delicate".split()
SENSE = "glow glows glowing light shadow shadows whisper whispers scent smell warm cold silver golden amber hum".split()
OPEN = ["behold", "picture", "imagine", "at", "in", "deep", "high", "think", "there", "the", "beneath", "under", "across",
        "every", "when", "on", "it", "this", "few", "long"]
CHARS = {"curly_s": "\u2019", "curly_d": "\u201c\u201d", "straight_s": "'", "straight_d": '"', "emdash": "\u2014",
         "endash": "\u2013", "hyphen": "-", "ellipsis": "\u2026", "dots3": "...", "semicolon": ";", "colon": ":",
         "excl": "!", "quest": "?", "paren": "(", "comma": ",", "star": "*", "hash": "#", "digit": "0123456789"}

def feats(t):
    w = WORD.findall(t); wl = np.array([len(x) for x in w]) if w else np.array([0]); lw = [x.lower() for x in w]
    s = [x for x in SENT.split(t.strip()) if x]; sl = np.array([len(WORD.findall(x)) for x in s]) if s else np.array([0])
    n, nc = max(len(w), 1), max(len(t), 1); f = {}
    for k, cs in CHARS.items():                                             # typo
        f["typo_" + k] = (t.count(cs) if len(cs) > 1 and k in ("dots3",) else sum(t.count(c) for c in cs)) / nc * 1000
    f["typo_nonascii"] = sum(ord(c) > 127 for c in t) / nc * 1000
    f["typo_upper"] = sum(c.isupper() for c in t) / nc * 1000
    f["rhythm_words"] = len(w); f["rhythm_sents"] = len(s); f["rhythm_paras"] = t.count("\n\n") + 1
    f["rhythm_sl_mean"] = sl.mean(); f["rhythm_sl_std"] = sl.std(); f["rhythm_sl_max"] = sl.max(); f["rhythm_sl_min"] = sl.min()
    f["rhythm_wl_mean"] = wl.mean(); f["rhythm_wl_std"] = wl.std(); f["rhythm_long_words"] = (wl >= 9).mean()
    f["rhythm_ttr"] = len(set(lw)) / n; f["rhythm_comma_per_sent"] = t.count(",") / max(len(s), 1)
    f["rhythm_first_sl"] = sl[0]; f["rhythm_last_sl"] = sl[-1]; f["rhythm_ends_period"] = float(t.rstrip().endswith("."))
    first = lw[0] if lw else ""; last = lw[-1] if lw else ""                # open
    for o in OPEN: f["open_" + o] = float(first == o)
    f["open_first_len"] = len(first); f["open_second_the"] = float(len(lw) > 1 and lw[1] == "the")
    f["open_starts_quote"] = float(t[:1] in "\"\u201c'"); f["open_last_len"] = len(last)
    f["open_sent_start_the"] = np.mean([x.split()[0].lower() == "the" for x in s if x.split()]) if s else 0
    f["open_sent_start_and"] = np.mean([x.split()[0].lower() in ("and", "but", "yet") for x in s if x.split()]) if s else 0
    cnt = pd.Series(lw).value_counts() if lw else pd.Series(dtype=float)  # lex
    for fw in FUNC: f["lex_fw_" + fw] = cnt.get(fw, 0) / n * 100
    for nm, L in (("hedge", HEDGE), ("praise", PRAISE), ("sense", SENSE)): f["lex_" + nm] = sum(cnt.get(x, 0) for x in L) / n * 100
    f["lex_ly"] = sum(x.endswith("ly") for x in lw) / n * 100; f["lex_ing"] = sum(x.endswith("ing") for x in lw) / n * 100
    f["lex_i_you"] = (cnt.get("i", 0) + cnt.get("you", 0) + cnt.get("your", 0)) / n * 100
    return f

F = pd.DataFrame([feats(t) for t in tr.text]); GROUPS = ["typo", "rhythm", "open", "lex"]
print(f"features: {F.shape[1]} ({', '.join(f'{gr} {sum(c.startswith(gr) for c in F.columns)}' for gr in GROUPS)})  [{time.time()-T0:.0f}s]")

# ------------------------------------------------------------------ 3-4. family specialists + router
def spec_fit_predict(Xa, ya, Xb, nk):
    m = XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.6,
                      min_child_weight=2, reg_lambda=2.0, objective="multi:softprob", num_class=nk, n_jobs=-1,
                      tree_method="hist", random_state=42, verbosity=0)
    cw = len(ya) / (nk * np.bincount(ya, minlength=nk).clip(1))
    m.fit(Xa, ya, sample_weight=cw[ya]); return np.log(np.clip(m.predict_proba(Xb), 1e-9, 1))

def design(L, rows, gi, fset):
    inf = L[rows][:, gi] - np.logaddexp.reduce(L[rows][:, gi], axis=1, keepdims=True)
    cols = [c for c in F.columns if c.split("_")[0] in fset]
    return np.hstack([inf, F.loc[rows, cols].values]) if cols else inf

FSETS = [()] + [(gr,) for gr in GROUPS] + [tuple(GROUPS)]
LAMS = (0.0, 0.25, 0.5, 0.75, 1.0)

def specialist_oof(L, rows, gi, fset, inner):
    """OOF specialist predictions for `rows` using an inner prompt-grouped split; trained on family rows only."""
    out = np.zeros((len(rows), len(gi)))
    for ia, ib in inner:
        tr_rows = rows[ia][np.isin(y[rows[ia]], gi)]
        ya = np.array([gi.index(v) for v in y[tr_rows]])
        out[ib] = spec_fit_predict(design(L, tr_rows, gi, fset), ya, design(L, rows[ib], gi, fset), len(gi))
    return out

final = base.copy(); decisions = []
for fo, (a, b) in enumerate(FOLDS):
    cur_a, cur_b = base[a].copy(), base[b].copy()
    inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=fo).split(a, y[a], g[a]))
    for fam, members in FAM.items():
        gi = [LAB.index(c) for c in members]
        best = (BA(y[a], cur_a.argmax(1)), (), 0.0)
        for fset in FSETS:
            sp = specialist_oof(base, a, gi, fset, inner)
            for lam in LAMS[1:]:
                tmp = cur_a.copy(); mass = np.logaddexp.reduce(tmp[:, gi], axis=1, keepdims=True)
                tmp[:, gi] = mass + lsm((1 - lam) * (tmp[:, gi] - mass) + lam * sp)
                s = BA(y[a], tmp.argmax(1))
                if s > best[0] + 0.002: best = (s, fset, lam)       # demand a margin: change only for a clear inner gain
        _, fset, lam = best; decisions.append(dict(fold=fo, family=fam, features="+".join(fset) or "-", lam=lam))
        if lam > 0:
            tr_rows = a[np.isin(y[a], gi)]; ya = np.array([gi.index(v) for v in y[tr_rows]])
            sp_b = spec_fit_predict(design(base, tr_rows, gi, fset), ya, design(base, b, gi, fset), len(gi))
            sp_a = specialist_oof(base, a, gi, fset, inner)
            for Lx, spx in ((cur_b, sp_b), (cur_a, sp_a)):
                mass = np.logaddexp.reduce(Lx[:, gi], axis=1, keepdims=True)
                Lx[:, gi] = mass + lsm((1 - lam) * (Lx[:, gi] - mass) + lam * spx)
    final[b] = cur_b
    print(f"fold {fo}: base {BA(y[b], base[b].argmax(1)):.4f} -> hybrid {BA(y[b], cur_b.argmax(1)):.4f}  [{time.time()-T0:.0f}s]", flush=True)

def ci(pa, pb, B=1000):
    r = np.random.RandomState(0); ug = np.unique(g); by = {k: np.flatnonzero(g == k) for k in ug}; dd = []
    for _ in range(B):
        ii = np.concatenate([by[k] for k in r.choice(ug, len(ug))]); dd.append(BA(y[ii], pb[ii]) - BA(y[ii], pa[ii]))
    return np.percentile(dd, [2.5, 97.5])

print("\nrouter decisions (chosen on the 4 training folds of each outer fold):")
print(pd.DataFrame(decisions).pivot(index="family", columns="fold", values=["features", "lam"]).to_string())
lo, hi = ci(base.argmax(1), final.argmax(1))
print(f"\nbase (stack + GLM agent) {BA(y, base.argmax(1)):.4f} | hybrid team {BA(y, final.argmax(1)):.4f} | gain CI [{lo:+.4f}, {hi:+.4f}]")
for fam, members in FAM.items():
    gi = [LAB.index(c) for c in members]; m = np.isin(y, gi)
    print(f"  {fam:7s} recall base {np.mean([(base[m].argmax(1) == y[m])[y[m] == k].mean() for k in gi]):.3f}"
          f" -> hybrid {np.mean([(final[m].argmax(1) == y[m])[y[m] == k].mean() for k in gi]):.3f}")
np.save(OUT / "hybrid_final.npy", final); np.save(OUT / "hybrid_base.npy", base)
