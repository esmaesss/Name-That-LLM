"""
NTL-10 · More data, and do proxy rows help or hurt?  (clean A/B, 2×T4; arms chosen by the CPU screen)

CPU screen (local/arm_screen.py, TF-IDF): 8k vs 3k rows/label +0.034 (CI +0.019..+0.050);
no-proxy rows +0.011 (CI -0.001..+0.024, borderline). NTL-09: filtering = random.
Arm "all"    : weighted pool sample, PER_LABEL rows per label, proxy rows INCLUDED (nothing excluded beyond project cleaning).
Arm "noproxy": same procedure on pool rows that were NOT generated through the Kaggle Benchmarks proxy.
Both arms: Qwen3-4B-base + LoRA, settings identical to NTL-09. Pool-only training -> honest on all 2,699 official rows.
Compare with NTL-09's random arm (2,000 rows/label) for the data-size effect.
"""
import glob, json, os, subprocess, sys, time
import numpy as np, pandas as pd

T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
find = lambda p: sorted(glob.glob(p, recursive=True))[0]
W = "/kaggle/working"
PER_LABEL = 3400
SEED = 42

if len(sys.argv) == 1:  # ---------------------------------------------------- driver
    train = pd.read_csv(find("/kaggle/input/**/name-that-llm/train.csv"))
    LAB = sorted(train.model.unique())
    cols = ["text", "model", "w", "gen_reasoning", "flag_kb_proxy", "flag_near_train_prompt", "flag_train_prompt_regen", "flag_gemini37_routing_risk"]
    p = pd.read_parquet(find("/kaggle/input/**/ntl_open_pool.parquet"), columns=cols)
    f = lambda c: p[c].fillna(False).astype(bool)
    keep = ~(f("flag_near_train_prompt") | f("flag_train_prompt_regen"))
    keep &= ~((p.model == "gemini-3.7-flash") & f("flag_gemini37_routing_risk"))
    keep &= ~((p.model == "kimi-k3") & (p.gen_reasoning != "high"))
    p = p[keep & p.model.isin(LAB)].drop_duplicates("text")
    p = p[~p.text.isin(set(train.text))].reset_index(drop=True)
    u = np.random.RandomState(SEED).rand(len(p))
    p["_k"] = np.log(u) / p.w.clip(lower=1e-6).values             # Efraimidis–Spirakis key, shared by both arms
    proxy = p.flag_kb_proxy.fillna(False).astype(bool)
    top = lambda d: d.sort_values("_k", ascending=False).groupby("model", group_keys=False).head(PER_LABEL)
    arm_all, arm_np = top(p), top(p[~proxy])
    # equal size per label: if the proxy-free pool is short for a label, cut the "all" arm to the same count
    n_np = arm_np.model.value_counts()
    arm_all = arm_all.groupby("model", group_keys=False).apply(lambda d: d.head(int(n_np.get(d.name, 0))))
    log("rows per label all/noproxy:", {m: (int((arm_all.model == m).sum()), int(n_np.get(m, 0))) for m in LAB})
    log("proxy share in arm all:", round(float(p.loc[arm_all.index, "flag_kb_proxy"].fillna(False).astype(bool).mean()), 3))
    arm_all[["text", "model"]].to_parquet(f"{W}/arm_all.parquet"); arm_np[["text", "model"]].to_parquet(f"{W}/arm_noproxy.parquet")
    train["half"] = "all"
    train[["id", "text", "model", "half"]].to_parquet(f"{W}/official.parquet")
    json.dump(LAB, open(f"{W}/labels.json", "w"))
    log("arms", len(arm_all), len(arm_np), "overlap", len(set(arm_all.text) & set(arm_np.text)))
    ARMS = ["all", "noproxy"]
    procs = [subprocess.Popen([sys.executable, __file__, arm], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
                              stdout=open(f"{W}/log_{arm}.txt", "w"), stderr=subprocess.STDOUT) for gpu, arm in enumerate(ARMS)]
    while any(pr.poll() is None for pr in procs):
        time.sleep(300)
        for arm in ARMS:
            t = open(f"{W}/log_{arm}.txt").read().strip().split("\n")
            log(arm, "|", t[-1][-160:] if t else "")
    from sklearn.metrics import balanced_accuracy_score as BA
    off = pd.read_parquet(f"{W}/official.parquet"); y = off.model.map(LAB.index).values; res = []
    for arm in ARMS:
        print(open(f"{W}/log_{arm}.txt").read()[-1500:])
        fz = f"{W}/reader_{arm}.npz"
        if not os.path.exists(fz): res.append(dict(arm=arm, status="failed")); continue
        res.append(dict(arm=arm, rows=len(off), bal_acc=round(BA(y, np.load(fz)["lp"].argmax(1)), 4)))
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
    if time.time() - T0 > 10.6 * 3600: print("time cap"); break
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
