"""
NTL-12 · Standalone submission of our own Qwen3-4B reader (diagnostic: CV vs public LB).
Uses the NTL-11 stage-2 fold adapters (average of fold log-probs) when attached, else the NTL-10 'noproxy' pool reader.
Writes /kaggle/working/submission.parquet with columns [id, model].
"""
import glob, json, os, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import peft.import_utils as _piu
_piu.is_torchao_available = lambda: False
import peft.tuners.lora.torchao as _pto
_pto.is_torchao_available = lambda: False
from peft import PeftModel
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
find = lambda p: sorted(glob.glob(p, recursive=True))
test = pd.read_csv(find("/kaggle/input/**/name-that-llm/test.csv")[0], dtype={"id": str})
train = pd.read_csv(find("/kaggle/input/**/name-that-llm/train.csv")[0]); LAB = sorted(train.model.unique())
base = os.path.dirname(find("/kaggle/input/**/4b-base/**/config.json")[0])
adapters = [os.path.dirname(p) for p in find("/kaggle/input/**/lora_stage2_fold*/adapter_config.json")] \
        or [os.path.dirname(p) for p in find("/kaggle/input/**/lora_noproxy/adapter_config.json")]
log("test rows", len(test), "| adapters:", adapters)
tok = AutoTokenizer.from_pretrained(base); tok.padding_side = "right"
if tok.pad_token is None: tok.pad_token = tok.eos_token
order = np.argsort(test.text.str.len().values); acc = np.zeros((len(test), len(LAB)), np.float32)
for ad in adapters:
    m = AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(LAB), torch_dtype=torch.float16).cuda()
    m.config.pad_token_id = tok.pad_token_id
    m = PeftModel.from_pretrained(m, ad).eval()
    with torch.no_grad():
        for i in range(0, len(test), 16):
            ii = order[i:i + 16]
            b = tok(list(test.text.values[ii]), truncation=True, max_length=320, padding=True, return_tensors="pt")
            b = {k: v.cuda() for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                acc[ii] += torch.log_softmax(m(**b).logits.float(), -1).cpu().numpy()
    log("done", ad); del m; torch.cuda.empty_cache()
sub = pd.DataFrame({"id": test.id.values, "model": np.array(LAB)[acc.argmax(1)]})
assert sub.id.is_unique and sub.model.isin(LAB).all()
sub.to_parquet("/kaggle/working/submission.parquet", index=False)
np.save("/kaggle/working/test_logprobs.npy", acc / len(adapters))
log("wrote submission", sub.model.value_counts().to_dict())
