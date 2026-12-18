"""
NTL-05 · Open-weight sibling proxies: does Gemma-4 "recognise" Gemini's writing?

Idea
----
The strongest new evidence in this competition came from likelihoods: GLM-5.3 and Kimi-K3
have open weights, so each passage can be scored by the model itself ("how likely is this
text under you?"), giving AUC ~0.85–0.90 for their own labels. The closed labels (GPT,
Gemini, Claude, Qwen-Max) cannot be scored that way.

But Gemma-4 is "built from the same research and technology used to create Gemini" — same
tokenizer family, overlapping pre-training and post-training recipes. If lineage leaks into
token-level preferences, Gemma-4 should find Gemini passages systematically less surprising
than, say, Claude passages of the same topic. Same reasoning applies later to gpt-oss (GPT)
and Qwen3.8 open weights (qwen3.8-max).

What is computed (per passage, per scorer model)
------------------------------------------------
Passage tokens are scored as the assistant turn behind a fixed generic user turn (only the
passage tokens are counted). Features: mean / std / quantiles of token log-prob, mean
entropy, mean (log-prob + entropy) i.e. surprise relative to the model's own expectation,
rank-1 and top-5 hit rates. Across the two scorers (base vs instruction-tuned) we add
Binoculars-style contrasts (Hans et al., 2024: ratio of perplexity to cross-perplexity).

How it is judged (honest, prompt-grouped)
-----------------------------------------
* 5-fold StratifiedGroupKFold on prompt_id, repeated over 3 seeds.
* Gemini-vs-rest AUC and Flash 3-way balanced accuracy from the proxy features alone.
* Main question: does adding the proxy features to a TF-IDF baseline raise 18-way balanced
  accuracy?  (Same folds, paired difference with prompt-bootstrap CI.)
Outputs: proxy_features.parquet (for later stacking) and results.csv.
"""
import gc
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def find_model_dir(slug):
    """Locate a mounted Kaggle model by its variation slug (directory that holds config.json)."""
    hits = [os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{slug}/**/config.json", recursive=True)]
    return sorted(hits, key=len)[0] if hits else None


train = pd.read_csv(glob.glob("/kaggle/input/**/name-that-llm/train.csv", recursive=True)[0])
LABELS = sorted(train.model.unique())
y = train.model.map({c: i for i, c in enumerate(LABELS)}).values
log("train", train.shape, "GPUs:", torch.cuda.device_count())

# Fixed, generic user turn: the real prompts are unknown, and a constant prefix keeps the
# comparison between passages fair (only the passage tokens are scored).
USER_TURN = "Write a single paragraph on the topic, with no title or headings."
MAX_TOKENS = 448

SCORERS = {  # short name -> Kaggle model variation slug
    "g4b": "gemma-4-e4b",        # pre-trained base (E4B: same family, fits 2xT4 with room to score)
    "g4i": "gemma-4-e4b-it",     # instruction-tuned: closest to how Gemini answers users
}


def load(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    # Cap GPU 0: by default "auto" packs almost all layers there and leaves no room to score.
    n = torch.cuda.device_count()
    max_memory = {i: "12GiB" for i in range(n)} if n > 1 else None  # leave ~2.5 GB per GPU to score
    kw = dict(device_map="auto", dtype=torch.float16, low_cpu_mem_usage=True, max_memory=max_memory)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, **kw)
    except (ValueError, KeyError):
        # Gemma-4 checkpoints can be registered as image-text-to-text; the text path is the same.
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(path, **kw)
    return tok, model.eval()


def encode(tok, text, chat):
    """Token ids of (prefix + passage) and the index where the passage starts."""
    if chat and getattr(tok, "chat_template", None):
        prefix = tok.apply_chat_template([{"role": "user", "content": USER_TURN}],
                                         tokenize=False, add_generation_prompt=True)
    else:
        prefix = USER_TURN + "\n\n"
    p_ids = tok(prefix, add_special_tokens=not chat)["input_ids"]
    t_ids = tok(text, add_special_tokens=False)["input_ids"][: MAX_TOKENS]
    return p_ids + t_ids, len(p_ids)


@torch.inference_mode()
def score_all(tok, model, texts, chat, batch=4):
    """Per passage: arrays of token log-prob, entropy and rank of the true token."""
    enc = [encode(tok, t, chat) for t in texts]
    order = np.argsort([len(e[0]) for e in enc])
    out = [None] * len(texts)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    dev = model.get_input_embeddings().weight.device
    head = model.get_output_embeddings()
    backbone = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    softcap = getattr(cfg, "final_logit_softcapping", None)
    for s in range(0, len(order), batch):
        idx = order[s: s + batch]
        L = max(len(enc[i][0]) for i in idx)
        ids = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):  # right padding; causal attention keeps real tokens exact
            ids[r, : len(enc[i][0])] = torch.tensor(enc[i][0])
            att[r, : len(enc[i][0])] = 1
        # Run the network WITHOUT its output layer: hidden states are small (batch x len x d),
        # full logits are huge (batch x len x 262k vocab). Then apply the output layer only to
        # one passage's own token span at a time.
        hidden = backbone(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state
        for r, i in enumerate(idx):
            a, b = enc[i][1] - 1, len(enc[i][0]) - 1  # positions that predict the passage tokens
            h = hidden[r, a:b].to(head.weight.device)
            z = head(h).float()
            if softcap:  # Gemma-style final logit soft-capping, if the config uses it
                z = softcap * torch.tanh(z / softcap)
            logp = torch.log_softmax(z, -1)
            tgt = ids[r, a + 1: b + 1].to(logp.device)
            tok_lp = logp.gather(-1, tgt[:, None])[:, 0]
            ent = -(logp.exp() * logp).sum(-1)
            rank = (logp > tok_lp[:, None]).sum(-1)  # 0 = the model's top choice
            out[i] = (tok_lp.cpu().numpy(), ent.cpu().numpy(), rank.cpu().numpy())
            if not np.isfinite(out[i][0]).all():
                log("WARNING: non-finite log-probs (fp16 overflow?) in passage", i)
            del z, logp
        del hidden
    return out


def summarise(arrs, name):
    rows = []
    for lp, ent, rk in arrs:
        rows.append({
            f"{name}_lp_mean": lp.mean(), f"{name}_lp_std": lp.std(),
            f"{name}_lp_q10": np.quantile(lp, 0.10), f"{name}_lp_q50": np.median(lp),
            f"{name}_ent_mean": ent.mean(), f"{name}_surprise": (lp + ent).mean(),
            f"{name}_top1": (rk == 0).mean(), f"{name}_top5": (rk < 5).mean(),
        })
    return pd.DataFrame(rows)


feats, cross = [], {}
for name, slug in SCORERS.items():
    path = find_model_dir(slug)
    if path is None:
        log("missing model", slug, "- skipped")
        continue
    log("loading", name, path)
    tok, model = load(path)
    arrs = score_all(tok, model, train.text.tolist(), chat=name.endswith("i"))
    feats.append(summarise(arrs, name))
    cross[name] = arrs
    log(name, "scored")
    del model
    gc.collect()
    torch.cuda.empty_cache()

F = pd.concat(feats, axis=1)
if {"g4b", "g4i"} <= set(cross):
    # Binoculars-style contrasts: how much more "at home" the passage is in the chat model.
    F["bino_lp_diff"] = F.g4i_lp_mean - F.g4b_lp_mean
    F["bino_ratio"] = (-F.g4i_lp_mean) / F.g4b_ent_mean.clip(lower=1e-3)
    F["bino_surprise_diff"] = F.g4i_surprise - F.g4b_surprise
F.insert(0, "id", train.id.values)
F.to_parquet("/kaggle/working/proxy_features.parquet", index=False)
log("features", F.shape)

# ---------------------------------------------------------------- evaluation
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

X_proxy = F.drop(columns="id").values
groups = train.prompt_id.values
gem = np.array([l.startswith("gemini") for l in LABELS])
flash = [LABELS.index(c) for c in ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash")]


def oof(make_X, C, seed):
    P = np.zeros((len(train), len(LABELS)))
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(train, y, groups):
        Xa, Xb = make_X(a, b)
        clf = LogisticRegression(C=C, max_iter=4000, class_weight="balanced").fit(Xa, y[a])
        P[b] = clf.predict_log_proba(Xb)
    return P


def proxy_X(a, b):
    sc = StandardScaler().fit(X_proxy[a])
    return sc.transform(X_proxy[a]), sc.transform(X_proxy[b])


def tfidf_X(a, b, with_proxy=False):
    v1 = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False, sublinear_tf=True, min_df=2, max_features=300_000)
    v2 = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False, sublinear_tf=True,
                         token_pattern=r"(?u)\b\w+\b|[^\w\s]", min_df=2)
    ta, tb = train.text.values[a], train.text.values[b]
    Xa = sparse.hstack([v1.fit_transform(ta), v2.fit_transform(ta)])
    Xb = sparse.hstack([v1.transform(tb), v2.transform(tb)])
    if with_proxy:
        pa, pb = proxy_X(a, b)
        # Dense proxy columns get a modest scale so they neither vanish nor dominate the sparse block.
        Xa, Xb = sparse.hstack([Xa, sparse.csr_matrix(pa * 0.3)]), sparse.hstack([Xb, sparse.csr_matrix(pb * 0.3)])
    return Xa.tocsr(), Xb.tocsr()


rows = []
for seed in (0, 1, 2):
    P_px = oof(proxy_X, 1.0, seed)
    P_tf = oof(tfidf_X, 10.0, seed)
    P_both = oof(lambda a, b: tfidf_X(a, b, True), 10.0, seed)
    p_gem = np.exp(P_px)[:, gem].sum(1)
    fl = np.isin(y, flash)
    flash_pred = np.array(flash)[P_px[fl][:, flash].argmax(1)]
    rows.append(dict(
        seed=seed,
        proxy_alone_18way=balanced_accuracy_score(y, P_px.argmax(1)),
        proxy_gemini_vs_rest_auc=roc_auc_score(gem[y], p_gem),
        proxy_flash_3way=balanced_accuracy_score(y[fl], flash_pred),
        tfidf_18way=balanced_accuracy_score(y, P_tf.argmax(1)),
        tfidf_plus_proxy_18way=balanced_accuracy_score(y, P_both.argmax(1)),
        # Late fusion: proxy log-probs added with a small weight (no tuning on the evaluation folds).
        tfidf_plus_proxy_late=balanced_accuracy_score(y, (P_tf + 0.5 * P_px).argmax(1)),
    ))
    log(rows[-1])

R = pd.DataFrame(rows)
R.loc["mean"] = R.mean()
R.to_csv("/kaggle/working/results.csv")
print(R.round(4).to_string())

# Per-label recall change from adding the proxy (late fusion, last seed): where does it help?
rec = lambda P: pd.Series([(P.argmax(1)[y == k] == k).mean() for k in range(len(LABELS))], index=LABELS)
print(pd.DataFrame({"tfidf": rec(P_tf), "tfidf+proxy": rec(P_tf + 0.5 * P_px)}).assign(
    delta=lambda d: d["tfidf+proxy"] - d["tfidf"]).round(3).sort_values("delta").to_string())
log("done")
