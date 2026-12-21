"""
NTL-14 · Stage 2 for the Qwen3-14B reader: fine-tune the NTL-13 QLoRA pool reader (NF4) on the OFFICIAL train.csv, 5 prompt-grouped folds (2×T4).

Why: every strong single reader in this competition is trained in two stages (large pool, then train.csv);
our NTL-09/10 readers stopped after stage 1 (pool only, 0.51). Stage 2 adapts them to the host's own
prompt format and model versions.
Folds: StratifiedGroupKFold(5, shuffle, seed 42) by prompt_id, the SAME folds as local/stack_eval.py,
so the out-of-fold predictions are honest and can be stacked with the 7 shared readers directly.
Start: the NTL-13 14B stage-1 adapter (pool only, 3,628 rows/label, honest BA 0.579), LoRA + head kept trainable.
Outputs: oof_stage2.npz (ids, lp, labels) + one LoRA adapter per fold (for test-time inference).
"""
import glob, json, os, subprocess, sys, time
import numpy as np, pandas as pd

T0 = time.time()
log = lambda *a: print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
find = lambda p: sorted(glob.glob(p, recursive=True))[0]
W = "/kaggle/working"; SEED = 42
EPOCHS, MAXLEN, BS, ACC, LR = 2, 320, 4, 4, 5e-5

if len(sys.argv) == 1:  # ---------------------------------------------------- driver
    from sklearn.model_selection import StratifiedGroupKFold
    train = pd.read_csv(find("/kaggle/input/**/name-that-llm/train.csv"))
    LAB = sorted(train.model.unique()); y = train.model.map(LAB.index).values
    folds = np.full(len(train), -1)
    for f, (_, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(train, y, train.prompt_id)): folds[b] = f
    train["fold"] = folds; train[["id", "text", "model", "fold"]].to_parquet(f"{W}/official.parquet"); json.dump(LAB, open(f"{W}/labels.json", "w"))
    whl = find("/kaggle/input/**/qwen38-offline-linux/bitsandbytes-*.whl")
    log("pip bitsandbytes", subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "-q", whl]).returncode)
    arm = "q14_stage1"; json.dump({"arm": arm}, open(f"{W}/start.json", "w"))
    plan = {0: [0, 2, 4], 1: [1, 3]}                   # folds per GPU
    # one fresh process per fold (v1 ran out of GPU memory on the second fold of a process: the 4-bit model was not fully freed)
    chain = lambda fs: " ; ".join(f"{sys.executable} {__file__} {f}" for f in fs)
    procs = [subprocess.Popen(["bash", "-c", chain(fs)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
                              stdout=open(f"{W}/log_gpu{gpu}.txt", "w"), stderr=subprocess.STDOUT) for gpu, fs in plan.items()]
    while any(p.poll() is None for p in procs):
        time.sleep(300)
        for gpu in plan:
            t = open(f"{W}/log_gpu{gpu}.txt").read().strip().split("\n"); log(f"gpu{gpu}", "|", t[-1][-160:] if t else "")
    from sklearn.metrics import balanced_accuracy_score as BA
    L = np.full((len(train), len(LAB)), np.nan, np.float32)
    for f in range(5):
        fz = f"{W}/fold{f}.npz"
        if os.path.exists(fz): z = np.load(fz); L[z["idx"]] = z["lp"]
    for gpu in plan: print(open(f"{W}/log_gpu{gpu}.txt").read()[-1200:])
    ok = ~np.isnan(L).any(1)
    np.savez(f"{W}/oof_stage2.npz", ids=train.id.values.astype(str), lp=L, labels=np.array(LAB), ok=ok)
    out = {"arm": arm, "rows_scored": int(ok.sum()), "oof_bal_acc": round(BA(y[ok], L[ok].argmax(1)), 4) if ok.any() else None}
    for f in range(5):
        m = ok & (folds == f)
        if m.any(): out[f"fold{f}"] = round(BA(y[m], L[m].argmax(1)), 4)
    log("RESULT", out); json.dump(out, open(f"{W}/results.json", "w"))
    sys.exit(0)

# ------------------------------------------------------------------------------- worker (some folds, one GPU)
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
import peft.import_utils as _piu
_piu.is_torchao_available = lambda: False          # Kaggle image ships torchao 0.10, rejected by this peft; LoRA never needs it
import peft.tuners.lora.torchao as _pto
_pto.is_torchao_available = lambda: False
from peft import PeftModel, prepare_model_for_kbit_training
my_folds = [int(x) for x in sys.argv[1].split(",")]
LAB = json.load(open(f"{W}/labels.json")); off = pd.read_parquet(f"{W}/official.parquet"); arm = json.load(open(f"{W}/start.json"))["arm"]
base = os.path.dirname(find("/kaggle/input/**/14b-base/**/config.json"))
lora_dir = os.path.dirname(find(f"/kaggle/input/**/lora_{arm}/adapter_config.json"))
tok = AutoTokenizer.from_pretrained(base); tok.padding_side = "right"
if tok.pad_token is None: tok.pad_token = tok.eos_token
enc = lambda texts: tok(list(texts), truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
for f in my_folds:
    torch.manual_seed(SEED + f); t0 = time.time()
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(LAB), quantization_config=q, torch_dtype=torch.float16, device_map={"": 0})
    model.config.pad_token_id = tok.pad_token_id
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    model = PeftModel.from_pretrained(model, lora_dir, is_trainable=True)          # stage-1 LoRA + head, kept trainable
    for n, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    tr = off[off.fold != f].sample(frac=1, random_state=SEED + f).reset_index(drop=True); te = off[off.fold == f]
    # class-balanced oversampling of the official training folds (the metric is balanced accuracy)
    tr = tr.groupby("model", group_keys=False).apply(lambda d: d.sample(tr.model.value_counts().max(), replace=True, random_state=SEED)).sample(frac=1, random_state=SEED)
    y = torch.tensor(tr.model.map(LAB.index).values)
    steps = EPOCHS * len(tr) // (BS * ACC)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler(); model.train(); n = len(tr)
    for s in range(steps):
        for a in range(ACC):
            i = ((s * ACC + a) * BS) % n; idx = np.arange(i, i + BS) % n
            b = enc(tr.text.values[idx]); b = {k: v.cuda() for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16): out = model(**b)
            loss = torch.nn.functional.cross_entropy(out.logits.float(), y[idx].cuda(), label_smoothing=0.05) / ACC
            scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        if s % 50 == 0: print(f"fold {f} step {s}/{steps} loss {loss.item()*ACC:.3f} {time.time()-t0:.0f}s", flush=True)
    model.eval(); order = np.argsort(te.text.str.len().values); L = np.zeros((len(te), len(LAB)), np.float32)
    with torch.no_grad():
        for i in range(0, len(te), 8):
            ii = order[i:i + 8]; b = enc(te.text.values[ii]); b = {k: v.cuda() for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16): L[ii] = torch.log_softmax(model(**b).logits.float(), -1).cpu().numpy()
    np.savez(f"{W}/fold{f}.npz", idx=te.index.values, lp=L)
    acc = (L.argmax(1) == te.model.map(LAB.index).values).mean()
    model.save_pretrained(f"{W}/lora_stage2_fold{f}")
    print(f"fold {f} done in {time.time()-t0:.0f}s, plain accuracy {acc:.3f}", flush=True)
    del model, opt; torch.cuda.empty_cache()
