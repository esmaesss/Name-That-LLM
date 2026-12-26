# NTL-09 · Filtered Reader: does cleaner pool data train a better LLM reader?

> **Kaggle notebook:** [`esmaal/ntl-09-filtered-reader`](https://www.kaggle.com/code/esmaal/ntl-09-filtered-reader) · **Code:** [`kernels/ntl-09-filtered-reader/filtered_reader.py`](../kernels/ntl-09-filtered-reader/filtered_reader.py) · **Evaluation:** [`local/eval_ntl09.py`](../local/eval_ntl09.py)
> **Hardware:** Kaggle 2 × Tesla T4 (one experiment arm per GPU) · **Base model:** Qwen3-4B-base + LoRA

---

## 1. Why this experiment

The competition asks which of 18 LLMs wrote a 40–275 word paragraph. Only **2,699 official passages** come with labels, so every strong solution also learns from the public **Open Pool** (~478k community-generated passages).

The pool's text comes from the same model names, but not always from the same *setup* the host used (snapshot, reasoning mode, prompt format). The forum reported gains from cleaning the pool, and our leaderboard research pointed the same way: **the readers' training data is the biggest lever**. That led to this hypothesis:

> **Hypothesis.** If we keep only the pool rows that look most like the official data, a reader trained on fewer but more "host-like" rows will beat a reader trained on the same number of random rows.

This sits inside the broader **Model Agents** design ([docs/model-agents.md](model-agents.md)). Its first principle is that *an agent must bring information the stack lacks*. A reader trained on better-matched data is one candidate for that.

## 2. What we expected

| Question | Expectation before running |
|---|---|
| Does filtering beat random selection at equal size? | Yes, by a small but clear margin (+0.01 to +0.03 balanced accuracy). |
| Is a pool-only Qwen3-4B reader useful on its own? | Weaker than the public 8B–27B readers (≈ 0.55–0.62), but possibly with different errors. |
| Does it add to a strong stack? | Only if its errors differ from the existing Qwen readers'. |

A cheap check with a simple TF-IDF model, run before the GPU job, already hinted that the first expectation might fail (see §5.1).

## 3. Architecture

```mermaid
flowchart LR
    subgraph DATA["Data preparation (CPU)"]
        P[("Open Pool<br/>~478k rows")] --> C["Clean<br/>• drop near-train prompts & regenerations<br/>• drop Gemini-3.7 routing risk<br/>• Kimi only with reasoning=high<br/>• drop exact train duplicates"]
        C --> S["Weighted sample<br/>6,000 candidates / label<br/>(Efraimidis–Spirakis on pool weight w)"]
        T[("Official train<br/>2,699 rows")] --> H{"Split prompts<br/>in two halves"}
        H -->|half A| F["Fidelity scorer<br/>TF-IDF char 2–5 + word 1–2<br/>→ logistic regression"]
        S --> F
        F -->|"score = log p(own label)"| R1["Arm FID<br/>top 2,000 / label"]
        S --> R2["Arm RAND<br/>random 2,000 / label"]
    end
    subgraph GPU["Training (one arm per T4)"]
        R1 --> M1["Qwen3-4B-base + LoRA<br/>GPU 0"]
        R2 --> M2["Qwen3-4B-base + LoRA<br/>GPU 1"]
    end
    H -->|half B · never seen| E["Honest test"]
    M1 --> E
    M2 --> E
    M2 --> K["8th member of a strong<br/>stack of 7 shared readers"]
```

**Why the test is honest.** The official prompts are split into two halves. The fidelity filter only sees **half A**. Both readers see **no official rows at all**, and are scored on **half B**, which nothing has touched. Both arms get exactly the same number of rows per label, so any difference comes from *which* rows were chosen, not *how many*.

## 4. What is inside the notebook

### 4.1 Data preparation (driver process, CPU)
1. **Pool cleaning.** The same rules used throughout the project:
   - remove rows flagged as near a train prompt, or as regenerations of one;
   - remove Gemini-3.7 rows that may have been routed to 3.8;
   - keep Kimi-K3 rows only if they were generated with reasoning=high;
   - remove exact duplicates of official texts.
2. **Candidate sampling.** 6,000 rows per label, drawn without replacement, weighted by the pool's quality weight `w` (Efraimidis–Spirakis keys, which handle extreme weights correctly).
3. **Fidelity score.** A TF-IDF model (character 2–5-grams + word 1–2-grams → class-balanced logistic regression) is trained on official **half A** only. Each candidate gets the score `log p(own label)`: how strongly an "official-data eye" recognises the row as its claimed model.
4. **Two arms of equal size.**
   - **FID:** the 2,000 best-scored rows per label (the top third).
   - **RAND:** 2,000 random rows per label from the same candidates.

   Each arm has 36,000 rows.

### 4.2 Reader training (two worker processes, one per GPU)
| Setting | Value |
|---|---|
| Backbone | Qwen3-4B-base, frozen in fp16 |
| Head | 18-way sequence classifier (`score` layer) |
| Adapter | LoRA r = 16, α = 32, dropout 0.05, on all attention and MLP projections |
| Precision | fp16 autocast, trainable weights in fp32, gradient scaling |
| Sequence length | 320 tokens |
| Batch | 8 × 2 accumulation = 16 |
| Optimiser | AdamW, lr 1e-4, one-cycle schedule (5% warm-up), weight decay 0.01 |
| Loss | cross-entropy with label smoothing 0.05 |
| Epochs | 1 (time cap 9.5 h) |

Both workers then score all 2,699 official passages and save their 18-way log-probabilities (`reader_fid.npz`, `reader_rand.npz`) together with the LoRA weights.

### 4.3 Evaluation (local, CPU only)
- **Filtered vs random** on half B, with a paired 95% confidence interval from resampling whole prompts (prompt bootstrap).
- **Stack test.** The RAND reader never saw official data, so its predictions are honest on **all** rows. It is added as an 8th member to a stack of the 7 reader out-of-fold predictions shared in the public pipeline write-up (forum #767293), with a logistic-regression stacker trained out-of-fold over 5 prompt-grouped folds.

### 4.4 Engineering note
The first run (v1) failed before training started: the Kaggle image ships `torchao 0.10`, and the installed `peft` refuses it at import time even when it isn't needed. v2 marks torchao as unavailable before importing `peft`, since plain LoRA never uses it.

## 5. Results

### 5.1 Pre-check: the same idea with a TF-IDF classifier
Honest prompt-grouped 5-fold check; the filter is fitted on the training folds only.

| Pool rows kept per label | Filtered (most host-like) | Random (same size) |
|---|---|---|
| 100% | **0.4716** | — |
| 70% | 0.4460 | 0.4531 |
| 50% | 0.4275 | 0.4263 |
| 30% | 0.3886 | 0.3912 |

Filtering was **no better than random** at any size, and every cut was worse than keeping all the data.

### 5.2 NTL-09: Qwen3-4B readers
<!-- RESULTS:NTL09 -->
Both arms trained for the full 2,250 steps (about 4.7 h each, in parallel), with no errors.

**Filtered vs random**, scored on half B (1,349 official passages the filter and both readers never saw):

| Reader | Balanced accuracy, half B | Half A (for reference)* |
|---|---|---|
| FID (top third by fidelity) | **0.4922** | 0.5363 |
| RAND (random, same size) | **0.4907** | 0.5281 |
| Difference (FID − RAND) | +0.0015, 95% CI **[−0.018, +0.024]** | |

\* The filter was fitted on half A, so half A is optimistic for FID and is not used for the decision.

**The RAND reader alone** (never saw an official passage, so honest on all 2,699 rows): **0.509**.

| Strongest classes | Recall | Weakest classes | Recall |
|---|---|---|---|
| claude-opus-4-6 | 0.79 | glm-5.3 | 0.19 |
| claude-opus-5 | 0.79 | gemini-3.7-flash | 0.23 |
| gemini-3.1-pro-preview | 0.76 | glm-5.3-flash | 0.32 |
| gpt-6-astra | 0.76 | gpt-5.6-luna | 0.37 |

**As an 8th member of the strong stack** (7 shared reader OOFs, nested 5-fold logistic-regression stacker):

| Setup | Balanced accuracy |
|---|---|
| 7 shared readers | 0.6650 |
| + NTL-09 reader | 0.6624 (gain −0.003, 95% CI [−0.010, +0.006]) |

On the 904 passages the 7-reader stack gets wrong, the NTL-09 reader is right 24.4% of the time. That is close to the 22–23% a forum post measured for other Qwen readers (#769262): its mistakes overlap with the stack's.

## 6. Conclusions
<!-- CONCLUSIONS:NTL09 -->
| Expectation (§2) | Outcome |
|---|---|
| Filtering beats random by +0.01 to +0.03 | ❌ **No.** +0.0015, within noise. Confirms the TF-IDF pre-check with a strong reader. |
| A pool-only Qwen3-4B reader scores ≈ 0.55–0.62 | ⚠️ Lower: **0.509**, with 36k rows, 1 epoch and no official data. |
| It adds to the strong stack if its errors differ | ❌ **No** (−0.003). Its errors overlap with the existing Qwen readers'. |

**What we learned**
1. **Selecting "host-like" pool rows does not help**, either for a linear model or for an LLM reader. The cut removes as much useful variety as it removes noise. Data *amount* matters more (CPU screen: 8k rows per label → +0.034).
2. **Another Qwen reader trained on the same pool is not new information.** The stack already has seven. This agrees with the project's first principle: an agent must bring something the stack lacks.
3. The readers' blind spots stay the same: glm-5.3, gemini-3.7-flash, glm-5.3-flash and the gpt-5.6 siblings. These are exactly the groups where likelihood-based agents (GLM: +0.042 on the same stack) helped.

**Decision for NTL-10.** The GPU budget goes to arms that change the *kind* of information or greatly increase the data, not to filtering:
- many more pool rows per label (the CPU winner), with and without proxy rows (+0.011 borderline on CPU); and
- likelihood-style agents for the remaining blind spots, rather than one more 18-way reader.

---
*Part of the [Model Agents](model-agents.md) line of experiments. All scores are balanced accuracy over the 18 classes; all checks are prompt-grouped so no passage is scored by a model that saw its prompt.*
