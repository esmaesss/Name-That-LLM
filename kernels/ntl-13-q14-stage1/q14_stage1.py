"""
NTL-13 · Stage 1 of a Qwen3-14B reader: QLoRA (NF4) on the community pool, both T4s via DDP.

Why: our Qwen3-4B reader is capacity-limited (pool 0.555 -> stage-2 0.563, no stack gain); forum 14B single
readers reach 0.66-0.68 LB with the same two-stage recipe. This kernel is stage 1 (pool only -> honest on all
2,699 official rows); stage 2 (train.csv, 5 folds) follows in NTL-14 from the adapter saved here.
Data: the NTL-10 "all" arm recipe (proxy rows kept), ordered so any prefix is class-balanced; training stops on a
time budget with a time-based cosine LR, so the run always ends cleanly with a saved adapter.
Speed: length-bucketed batches (less padding).
"""
import glob, json, math, os, subprocess, sys, time
import numpy as np, pandas as pd

T0 = float(os.environ.get("NTL_T0", time.time()))
log = lambda *a: print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
find = lambda p: sorted(glob.glob(p, recursive=True))[0]
W = "/kaggle/working"; SEED = 42
PER_LABEL = 6000                      # candidate pool per label; time decides how much is used
TRAIN_END = 9.9 * 3600                # stop training at this session time, then evaluate and save
MAXLEN, BS, ACC, LR = 320, 4, 4, 1e-4

if len(sys.argv) == 1:  # ---------------------------------------------------- driver
    train = pd.read_csv(find("/kaggle/input/**/name-that-llm/train.csv"))
    LAB = sorted(train.model.unique())
    cols = ["text", "model", "w", "gen_reasoning", "flag_near_train_prompt", "flag_train_prompt_regen", "flag_gemini37_routing_risk"]
    p = pd.read_parquet(find("/kaggle/input/**/ntl_open_pool.parquet"), columns=cols)
    f = lambda c: p[c].fillna(False).astype(bool)
    keep = ~(f("flag_near_train_prompt") | f("flag_train_prompt_regen"))
    keep &= ~((p.model == "gemini-3.7-flash") & f("flag_gemini37_routing_risk"))
    keep &= ~((p.model == "kimi-k3") & (p.gen_reasoning != "high"))
    p = p[keep & p.model.isin(LAB)].drop_duplicates("text")
    p = p[~p.text.isin(set(train.text))].reset_index(drop=True)
    r = np.random.RandomState(SEED)
    p["_k"] = np.log(r.rand(len(p))) / p.w.clip(lower=1e-6).values
    p = p.sort_values("_k", ascending=False).groupby("model", group_keys=False).head(PER_LABEL)
    p["_rank"] = p.groupby("model").cumcount()                       # balanced prefix: round-robin over labels
    p = p.assign(_t=r.rand(len(p))).sort_values(["_rank", "_t"]).reset_index(drop=True)
    p[["text", "model"]].to_parquet(f"{W}/stage1.parquet")
    train[["id", "text", "model"]].to_parquet(f"{W}/official.parquet"); json.dump(LAB, open(f"{W}/labels.json", "w"))
    log("candidate rows", len(p), "per label", p.model.value_counts().to_dict())
    # offline bitsandbytes (no internet): wheel shipped in a public competition dataset (used by the public 0.75x stack)
    whl = find("/kaggle/input/**/qwen38-offline-linux/bitsandbytes-*.whl")
    log("pip", subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "-q", whl], capture_output=True, text=True).returncode, whl)
    try: import accelerate
    except ImportError:
        log("pip accelerate", subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "-q", find("/kaggle/input/**/qwen38-offline-linux/accelerate-*.whl")]).returncode)
    import bitsandbytes; log("bitsandbytes", bitsandbytes.__version__)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", __file__, "worker"]
    pr = subprocess.Popen(cmd, env={**os.environ, "NTL_T0": str(T0)}, stdout=open(f"{W}/log_train.txt", "w"), stderr=subprocess.STDOUT)
    while pr.poll() is None:
        time.sleep(300); t = open(f"{W}/log_train.txt").read().strip().split("\n"); log("|", t[-1][-170:] if t else "")
    print(open(f"{W}/log_train.txt").read()[-3000:])
    from sklearn.metrics import balanced_accuracy_score as BA
    off = pd.read_parquet(f"{W}/official.parquet"); y = off.model.map(LAB.index).values
    if os.path.exists(f"{W}/reader_q14_stage1.npz"):
        L = np.load(f"{W}/reader_q14_stage1.npz")["lp"]; res = {"bal_acc_all_official": round(BA(y, L.argmax(1)), 4)}
        res.update({c: round(float((L.argmax(1)[y == k] == k).mean()), 3) for k, c in enumerate(LAB)})
    else: res = {"status": "failed"}
    log("RESULT", res); json.dump(res, open(f"{W}/results.json", "w"))
    sys.exit(0)

# ------------------------------------------------------------------------------- worker (DDP rank)
import torch, torch.distributed as dist
from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
import peft.import_utils as _piu
_piu.is_torchao_available = lambda: False      # Kaggle image ships torchao 0.10, rejected by this peft; LoRA never needs it
import peft.tuners.lora.torchao as _pto
_pto.is_torchao_available = lambda: False
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
dist.init_process_group("nccl"); rank = int(os.environ["LOCAL_RANK"]); world = dist.get_world_size()
torch.cuda.set_device(rank); torch.manual_seed(SEED)
P = (lambda *a: log(*a)) if rank == 0 else (lambda *a: None)
LAB = json.load(open(f"{W}/labels.json")); df = pd.read_parquet(f"{W}/stage1.parquet"); off = pd.read_parquet(f"{W}/official.parquet")
base = os.path.dirname(find("/kaggle/input/**/14b-base/**/config.json"))
tok = AutoTokenizer.from_pretrained(base); tok.padding_side = "right"
if tok.pad_token is None: tok.pad_token = tok.eos_token
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(LAB), quantization_config=q,
                                                           torch_dtype=torch.float16, device_map={"": rank})
model.config.pad_token_id = tok.pad_token_id
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
for n, prm in model.named_parameters():
    if prm.requires_grad: prm.data = prm.data.float()
P("model loaded", f"{torch.cuda.memory_allocated()/2**30:.1f} GB")
ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])
# length-bucketed batches: keep the balanced order at the scale of 64 batches, sort by length inside each block
lens = df.text.str.len().values; G = BS * world; batches = []
for s in range(0, len(df) - G * 64 + 1, G * 64):
    blk = np.arange(s, s + G * 64); blk = blk[np.argsort(lens[blk])]
    bb = [blk[i:i + G] for i in range(0, len(blk), G)]; np.random.RandomState(s).shuffle(bb); batches += bb
y_all = torch.tensor(df.model.map(LAB.index).values)
enc = lambda texts: tok(list(texts), truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=LR, weight_decay=0.01)
scaler = torch.cuda.amp.GradScaler(); t_start = time.time() - T0; budget = TRAIN_END - t_start
lr_at = lambda frac: LR * min(1.0, frac / 0.03) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))   # warmup + cosine over TIME
ddp.train(); step = 0; seen = 0
for bi in range(0, len(batches) - ACC + 1, ACC):
    frac = (time.time() - T0 - t_start) / budget
    stop = torch.tensor([1.0 if frac >= 1 else 0.0], device="cuda"); dist.all_reduce(stop)
    if stop.item() > 0: P("time budget reached"); break
    for g in opt.param_groups: g["lr"] = lr_at(frac)
    for a in range(ACC):
        idx = batches[bi + a][rank::world]
        b = {k: v.cuda() for k, v in enc(df.text.values[idx]).items()}
        ctx = ddp.no_sync() if a < ACC - 1 else torch.enable_grad()
        with ctx:
            with torch.autocast("cuda", dtype=torch.float16): out = ddp(**b)
            loss = torch.nn.functional.cross_entropy(out.logits.float(), y_all[idx].cuda(), label_smoothing=0.05) / ACC
            scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1; seen += ACC * G
    if step % 25 == 0: P(f"step {step} seen {seen} ({seen/18:.0f}/label) loss {loss.item()*ACC:.3f} lr {lr_at(frac):.2e} {time.time()-T0:.0f}s")
P(f"trained on {seen} rows ({seen/18:.0f} per label)")
model.eval(); half = np.arange(len(off))[rank::world]; half = half[np.argsort(off.text.str.len().values[half])]
L = np.zeros((len(half), len(LAB)), np.float32)
with torch.no_grad():
    for i in range(0, len(half), 8):
        b = {k: v.cuda() for k, v in enc(off.text.values[half[i:i + 8]]).items()}
        with torch.autocast("cuda", dtype=torch.float16): L[i:i + 8] = torch.log_softmax(model(**b).logits.float(), -1).cpu().numpy()
np.savez(f"{W}/_eval_rank{rank}.npz", idx=half, lp=L)
if rank == 0: model.save_pretrained(f"{W}/lora_q14_stage1"); json.dump({"rows_seen": seen}, open(f"{W}/stage1_info.json", "w"))
dist.barrier()
if rank == 0:
    A = np.zeros((len(off), len(LAB)), np.float32)
    for r_ in range(world): z = np.load(f"{W}/_eval_rank{r_}.npz"); A[z["idx"]] = z["lp"]
    np.savez(f"{W}/reader_q14_stage1.npz", ids=off.id.values.astype(str), lp=A, labels=np.array(LAB)); P("saved reader + adapter")
dist.destroy_process_group()
