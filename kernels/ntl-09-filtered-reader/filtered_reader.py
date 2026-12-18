"""
NTL-09 · Does a fidelity-filtered pool train a better LLM reader?  (clean A/B, 2×T4)

Arm "fid" : pool rows ranked by how host-like they are (p(own label) under a TF-IDF model
            fitted on OFFICIAL rows of half the prompts, "half A"); top third per label.
Arm "rand": same number of rows per label, drawn at random from the same candidates.
Both arms: Qwen3-4B-base + LoRA sequence classifier, identical settings, one GPU each.
Test: official rows of the OTHER half of prompts ("half B"), unseen by filter and readers.
"""
import glob, json, os, subprocess, sys, time
import numpy as np, pandas as pd

T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
find = lambda p: sorted(glob.glob(p, recursive=True))[0]
W = "/kaggle/working"
PER_LABEL_CAND, PER_LABEL_KEEP = 6000, 2000
SEED = 42

if len(sys.argv) == 1:  # ---------------------------------------------------- driver
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from scipy import sparse
    train = pd.read_csv(find("/kaggle/input/**/name-that-llm/train.csv"))
    LAB = sorted(train.model.unique())
    prompts = np.array(sorted(train.prompt_id.unique()))
    rng = np.random.RandomState(SEED); rng.shuffle(prompts)
    halfA = set(prompts[: len(prompts) // 2])
    train["half"] = np.where(train.prompt_id.isin(halfA), "A", "B")

    cols = ["text", "model", "w", "gen_reasoning", "flag_near_train_prompt", "flag_train_prompt_regen", "flag_gemini37_routing_risk"]
    p = pd.read_parquet(find("/kaggle/input/**/ntl_open_pool.parquet"), columns=cols)
    keep = ~(p.flag_near_train_prompt.fillna(False) | p.flag_train_prompt_regen.fillna(False))
    keep &= ~((p.model == "gemini-3.7-flash") & p.flag_gemini37_routing_risk.fillna(False))
    keep &= ~((p.model == "kimi-k3") & (p.gen_reasoning != "high"))
    p = p[keep & p.model.isin(LAB)].drop_duplicates("text")
    p = p[~p.text.isin(set(train.text))]
    # Efraimidis–Spirakis weighted sample of candidates per label
    u = np.random.RandomState(SEED).rand(len(p))
    p["_k"] = np.log(u) / p.w.clip(lower=1e-6).values
    cand = p.sort_values("_k", ascending=False).groupby("model", group_keys=False).head(PER_LABEL_CAND).reset_index(drop=True)
    log("candidates", cand.model.value_counts().to_dict())

    A = train[train.half == "A"]
    vec = [TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=200_000, dtype=np.float32),
           TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=100_000, dtype=np.float32)]
    Xc = sparse.hstack([v.fit_transform(cand.text) for v in vec]).tocsr()
    XA = sparse.hstack([v.transform(A.text) for v in vec]).tocsr()
    sc = LogisticRegression(C=2, max_iter=3000, class_weight="balanced").fit(XA, A.model.map(LAB.index))
    cand["fid"] = sc.predict_log_proba(Xc)[np.arange(len(cand)), cand.model.map(LAB.index).values]
    fid = cand.sort_values("fid", ascending=False).groupby("model", group_keys=False).head(PER_LABEL_KEEP)
    rnd = cand.groupby("model", group_keys=False).apply(lambda g: g.sample(min(len(g), PER_LABEL_KEEP), random_state=SEED))
    fid[["text", "model"]].to_parquet(f"{W}/arm_fid.parquet"); rnd[["text", "model"]].to_parquet(f"{W}/arm_rand.parquet")
    train[["id", "text", "model", "half"]].to_parquet(f"{W}/official.parquet")
    json.dump(LAB, open(f"{W}/labels.json", "w"))
    log("arms", len(fid), len(rnd), "overlap", len(set(fid.text) & set(rnd.text)))

    procs = [subprocess.Popen([sys.executable, __file__, arm], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)},
                              stdout=open(f"{W}/log_{arm}.txt", "w"), stderr=subprocess.STDOUT) for g, arm in enumerate(["fid", "rand"])]
    while any(pr.poll() is None for pr in procs):
        time.sleep(300)
        for arm in ("fid", "rand"):
            t = open(f"{W}/log_{arm}.txt").read().strip().split("\n")
            log(arm, "|", t[-1][-160:] if t else "")
    from sklearn.metrics import balanced_accuracy_score as BA
    res = []
    for arm in ("fid", "rand"):
        print(open(f"{W}/log_{arm}.txt").read()[-1500:])
        f = f"{W}/reader_{arm}.npz"
        if not os.path.exists(f): res.append(dict(arm=arm, status="failed")); continue
        z = np.load(f, allow_pickle=True); off = pd.read_parquet(f"{W}/official.parquet")
        y = off.model.map(LAB.index).values; pred = z["lp"].argmax(1)
        for h in ("A", "B"):
            m = (off.half == h).values
            res.append(dict(arm=arm, half=h, rows=int(m.sum()), bal_acc=round(BA(y[m], pred[m]), 4)))
    R = pd.DataFrame(res); print(R.to_string(index=False)); R.to_csv(f"{W}/results.csv", index=False)
    sys.exit(0)

# ------------------------------------------------------------------------------- worker (one arm, one GPU)
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
# The Kaggle image ships torchao 0.10, which this peft rejects at import of its torchao
# dispatcher; plain LoRA never needs torchao, so report it as unavailable.
import peft.import_utils as _piu
_piu.is_torchao_available = lambda: False
import peft.tuners.lora.torchao as _pto
_pto.is_torchao_available = lambda: False
from peft import LoraConfig, get_peft_model
arm = sys.argv[1]
torch.manual_seed(SEED)
LAB = json.load(open(f"{W}/labels.json"))
df = pd.read_parquet(f"{W}/arm_{arm}.parquet").sample(frac=1, random_state=SEED).reset_index(drop=True)
off = pd.read_parquet(f"{W}/official.parquet")
base = os.path.dirname(find("/kaggle/input/**/4b-base/**/config.json"))
tok = AutoTokenizer.from_pretrained(base); tok.padding_side = "right"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(LAB), torch_dtype=torch.float16).cuda()
model.config.pad_token_id = tok.pad_token_id
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
for n, prm in model.named_parameters():          # trainable weights in fp32, frozen base in fp16
    if prm.requires_grad: prm.data = prm.data.float()
MAXLEN, BS, ACC, LR = 320, 8, 2, 1e-4
enc = lambda texts: tok(list(texts), truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
y = torch.tensor(df.model.map(LAB.index).values)
steps = len(df) // (BS * ACC)
opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
scaler = torch.cuda.amp.GradScaler()
model.train(); t0 = time.time()
for s in range(steps):
    for a in range(ACC):
        i = (s * ACC + a) * BS
        b = enc(df.text.values[i:i + BS]); b = {k: v.cuda() for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(**b)
        loss = torch.nn.functional.cross_entropy(out.logits.float(), y[i:i + BS].cuda(), label_smoothing=0.05) / ACC
        scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
    if s % 50 == 0: print(f"{arm} step {s}/{steps} loss {loss.item()*ACC:.3f} {time.time()-t0:.0f}s", flush=True)
    if time.time() - T0 > 9.5 * 3600: print("time cap"); break
model.eval(); lp = []
order = np.argsort(off.text.str.len().values)
with torch.no_grad():
    for i in range(0, len(off), 16):
        idx = order[i:i + 16]
        b = enc(off.text.values[idx]); b = {k: v.cuda() for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            lp.append((idx, torch.log_softmax(model(**b).logits.float(), -1).cpu().numpy()))
L = np.zeros((len(off), len(LAB)), np.float32)
for idx, v in lp: L[idx] = v
np.savez(f"{W}/reader_{arm}.npz", ids=off.id.values.astype(str), lp=L, labels=np.array(LAB))
model.save_pretrained(f"{W}/lora_{arm}")
print(arm, "done", f"{time.time()-t0:.0f}s", flush=True)
