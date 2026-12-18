"""
Deep expert for ONE hard group (e.g. Gemini 3.6/3.7/3.8), trained on the local GPU.

Why a deep model
----------------
Bench v1 showed that experts seeing the same TF-IDF features as the generalist add
nothing: an expert only helps when it brings DIFFERENT information. A fine-tuned
transformer reads the passage as a sequence (word order, rhythm, phrasing in context),
which bag-of-n-grams cannot see, so its errors should differ from the generalist's.

What it does
------------
* Labels = only the group's members; the model answers "which of these siblings?".
* Training data per fold: clean Open Pool sample for the group's labels (+ the real
  3.7/3.8 matched pairs for the Gemini group) + official train rows of the 4 training
  folds (repeated, since they are the target distribution).
* Prediction: the held-out official fold -> OOF log P(label | group) for every train row.
* Same 5 prompt-grouped folds (seed 42) as bench.py, so outputs plug straight into the
  combining architectures there.

Run:  ~/ntl-local/.venv/bin/python deep_expert.py --group gemini
Fits a 6 GB laptop GPU: deberta-v3-small, fp16, max 256 tokens, batch 16.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

DATA = Path.home() / "ntl-local" / "data"
OUT = Path.home() / "ntl-local" / "out"
GROUPS = {  # discovered by bench.py from the generalist's confusion matrix
    "gemini": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "gpt56": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "glmfable": ["claude-fable-5", "glm-5.3", "glm-5.3-flash"],
    "claude2": ["claude-opus-4-8", "claude-sonnet-5"],
    "gpt55qwen": ["gpt-5.5", "qwen3.8-max"],
}
SEED = 42
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=GROUPS)
    ap.add_argument("--model", default="microsoft/deberta-v3-small")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--train_rep", type=int, default=3, help="repeat official rows: they are the target distribution")
    args = ap.parse_args()
    torch.manual_seed(SEED)
    labels = GROUPS[args.group]
    li = {c: i for i, c in enumerate(labels)}

    train = pd.read_csv(DATA / "train.csv")
    all_labels = sorted(train.model.unique())
    y_all = train.model.map({c: i for i, c in enumerate(all_labels)}).values
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(train, y_all, train.prompt_id))

    pool = pd.read_parquet(DATA / "pool_sample_3000.parquet")   # written by bench.py
    ext = pool[pool.model.isin(labels)]
    if args.group == "gemini":
        # Real, served-model-verified 3.7/3.8 answers to the same prompts: different DATA too.
        c0 = pd.read_csv(DATA / "c0_pairs.csv")
        c0 = c0[(c0.model == c0.model_version) & c0.format_ok][["text", "model"]]
        ext = pd.concat([ext, c0], ignore_index=True).drop_duplicates("text")
    log(args.group, "external rows:", ext.model.value_counts().to_dict())

    tok = AutoTokenizer.from_pretrained(args.model)
    dev = torch.device("cuda")

    def batches(texts, ys=None, shuffle=False):
        idx = np.arange(len(texts))
        def collate(ix):
            enc = tok([texts[i] for i in ix], truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
            if ys is not None:
                enc["labels"] = torch.tensor([ys[i] for i in ix])
            return enc
        return DataLoader(idx, batch_size=args.bs, shuffle=shuffle, collate_fn=collate)

    L = np.zeros((len(train), len(labels)))   # OOF log P(label | group) for every official row
    in_group = train.model.isin(labels).values
    for f, (a, b) in enumerate(folds):
        tr = train.iloc[a]
        tr = tr[tr.model.isin(labels)]
        df = pd.concat([ext] + [tr[["text", "model"]]] * args.train_rep, ignore_index=True).sample(frac=1, random_state=f)
        # Class balance by resampling to the largest class (balanced accuracy = equal label weight).
        n = df.model.value_counts().max()
        df = pd.concat([g.sample(n, replace=len(g) < n, random_state=f) for _, g in df.groupby("model")]).sample(frac=1, random_state=f)
        texts, ys = df.text.tolist(), df.model.map(li).tolist()

        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=len(labels), dtype=torch.float32).to(dev)  # fp32 master weights for AMP
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        dl = batches(texts, ys, shuffle=True)
        steps = int(len(dl) * args.epochs)
        sched = get_cosine_schedule_with_warmup(opt, int(0.06 * steps), steps)
        scaler = torch.amp.GradScaler()
        model.train()
        step = 0
        while step < steps:
            for batch in dl:
                batch = {k: v.to(dev) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(**batch)
                # label smoothing: siblings are genuinely ambiguous, do not push to 0/1
                loss = torch.nn.functional.cross_entropy(out.logits.float(), batch["labels"], label_smoothing=0.05)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                step += 1
                if step % 200 == 0:
                    log(f"fold {f} step {step}/{steps} loss {loss.item():.3f}")
                if step >= steps:
                    break

        model.eval()
        texts_b = train.text.values[b].tolist()
        preds = []
        with torch.inference_mode():
            for batch in batches(texts_b):
                batch = {k: v.to(dev) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=torch.float16):
                    preds.append(torch.log_softmax(model(**batch).logits.float(), -1).cpu().numpy())
        L[b] = np.concatenate(preds)
        m = in_group[b]
        yb = train.model.values[b][m]
        ba = balanced_accuracy_score([li[c] for c in yb], L[b][m].argmax(1))
        log(f"fold {f}: within-group BA {ba:.4f}  (rows {m.sum()})")
        del model, opt
        torch.cuda.empty_cache()

    yg = np.array([li.get(c, -1) for c in train.model.values])
    ba = balanced_accuracy_score(yg[in_group], L[in_group].argmax(1))
    log(f"{args.group}: OOF within-group BA {ba:.4f}  (chance {1 / len(labels):.3f})")
    np.save(OUT / f"deep_{args.group}.npy", L)


if __name__ == "__main__":
    main()
