"""Light CPU check of the Colab white-box features: honesty of the +0.013 (14B) result."""
import glob; from pathlib import Path; import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score as BA; from sklearn.model_selection import StratifiedGroupKFold
D=Path.home()/"ntl-local"/"data"; W={k:np.load(Path.home()/f"ntl-local/out/wb/{k}.npy") for k in ("q17","q8","q14")}
tr=pd.read_csv(D/"train.csv"); LAB=sorted(tr.model.unique()); y=tr.model.map(LAB.index).values; g=tr.prompt_id.values
print("feature corr 1.7B-8B %.3f  8B-14B %.3f"%(np.corrcoef(W["q17"][:,0],W["q8"][:,0])[0,1],np.corrcoef(W["q8"][:,0],W["q14"][:,0])[0,1]))
def lsm(L): L=L-L.max(1,keepdims=True); return L-np.log(np.exp(L).sum(1,keepdims=True))
def load(f):
    d=np.load(f,allow_pickle=True); pos=pd.Series(np.arange(len(d["ids"])),index=d["ids"].astype(str)).loc[tr.id.astype(str)].values
    return lsm(d["lp"][pos][:,[list(d["labels"].astype(str)).index(c) for c in LAB]].astype(np.float64))
base=[load(f) for f in sorted(glob.glob(str(D/"sid"/"oof__*.npz")))]
def stack(Ls,folds,C=0.01):
    X=np.hstack(Ls); o=np.zeros(len(tr),int)
    for a,b in folds:
        s=StandardScaler().fit(X[a]); o[b]=LogisticRegression(C=C,max_iter=3000,class_weight="balanced").fit(s.transform(X[a]),y[a]).predict(s.transform(X[b]))
    return o
for seed in (42,7,123):            # does the gain survive other fold splits?
    F=list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(tr,y,g)); b0=BA(y,stack(base,F))
    print(f"seed {seed}: base {b0:.4f} | " + " | ".join(f"+{k} {BA(y,stack(base+[W[k]],F))-b0:+.4f}" for k in W) + f" | +all3 {BA(y,stack(base+list(W.values()),F))-b0:+.4f}", flush=True)
