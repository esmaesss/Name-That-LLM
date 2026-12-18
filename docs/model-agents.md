# Model Agents: specialist models for the hard parts of Name That LLM

## 1. Where the idea came from

Name That LLM asks which of 18 frontier models wrote a short paragraph. Looking at the
errors, it became clear that **this is not one problem but several**:

| hard part | evidence (prompt-grouped out-of-fold) |
|---|---|
| Gemini 3.6 / 3.7 / 3.8 Flash — consecutive versions of one model | 3.7 ↔ 3.8 confused **30 %** of the time |
| GPT-5.6 luna / sol / terra — three siblings | sol ↔ terra 20 %, luna ↔ sol 17 % |
| GLM-5.3 / GLM-5.3-Flash / Claude-Fable-5 — the worst corner | recall 0.19 / 0.31 / 0.25; GLM-5.3 reads "more Claude than GLM" |
| Claude Opus 4.8 ↔ Sonnet 5 | 12 % |
| gpt-5.5 ↔ qwen3.8-max — a cross-family surprise | 10 % |
| short passages (≤ 60 words) | accuracy 0.38 vs 0.63 for long ones |
| new topics in the test set | deep layers encode topic, not style (0.31 vs 0.39) |

A single model that must solve all of these at once has to **trade them off against each
other**: capacity, features and training signal that help separate Gemini versions are not
the ones that separate GLM from Claude, and a loss summed over 18 labels is dominated by
the easy family-level decisions.

So instead of one model doing everything, the system is designed **like a software
project made of functions**: each hard part gets its own model — a *specialist agent* —
that is trained only on its narrow question ("which of these siblings wrote it?") and
becomes an expert in exactly that. A generalist handles the easy, family-level part.

## 2. The design principle that the experiments added

The first experiment (bench v1) gave the specialists the **same TF-IDF features and data**
as the generalist. Result: no gain (0.4942 → 0.4949 … 0.4964, all CIs contain 0).

> A specialist only helps if it brings **information the generalist does not have**.

So every agent must differ from the generalist in at least one of:
1. **how it reads** (features / model): fine-tuned transformer, likelihood under an
   open-weight relative (GLM, Gemma for Gemini, gpt-oss for GPT), style-only views;
2. **what it learns from** (data): real matched 3.7/3.8 pairs, free API generations,
   fidelity-filtered pool rows;
3. **what it is asked to optimise** (objective): sibling-only labels, paired panels.

## 3. How the agents talk to each other (architecture)

Like functions in a program, agents can run in parallel, be chained (one's output is
another's input), or be called only when needed. The candidate wirings:

| | wiring | analogy |
|---|---|---|
| **A** | **cascade**: generalist routes → the group's agent decides the sibling | a function calling another and waiting for its result |
| **B** | **parallel + stacker**: all agents run, a meta-model weighs them | several agents in parallel, one judge |
| **C** | **gated**: an agent's say grows with the generalist's confidence in its group | a dispatcher sending each job to the right worker |
| **D** | **duels**: a pairwise agent is called only when the top-2 is its pair | a tie-breaker called on demand |
| **E** | **in-family correction**: the agent only re-splits probability inside its group; the group's total stays the generalist's | the safest delegation: an agent can never move a passage to another family |

Which wiring wins is **decided by experiment**, never assumed: every agent and wiring is
scored on the same 2,699 official passages with prompt-grouped 5-fold out-of-fold
predictions, blend weights chosen on 4 folds and applied to the 5th, and paired
prompt-bootstrap confidence intervals.

## 4. Results so far

| experiment | balanced acc. | Δ vs generalist |
|---|---|---|
| generalist: TF-IDF (char 2–5 + word 1–2) + SGD, pool + train | 0.4942 | — |
| v1: same-feature specialists, E in-family (nested λ) | 0.4949 | +0.001 (n.s.) |
| v1: same-feature specialists, B stacking | 0.4964 | +0.002 (n.s.) |
| v1: A cascade / C gated | 0.4908 | −0.003 (n.s.) |
| **v2: GLM-likelihood agent for GLM-5.3 / GLM-Flash / Fable, E in-family (nested λ=0.5 in 5/5 folds)** | **0.5520** | **+0.058** [+0.049, +0.066] |
| v2: same agent, B stacking | 0.5531 | +0.059 [+0.043, +0.074] |
| v2: same agent, A cascade | 0.5361 | +0.042 [+0.035, +0.049] |
| v2: same agent, C gated | 0.5131 | +0.019 [+0.014, +0.025] |
| v2: DeBERTa-v3-small agents | *running* | |

**The likelihood agent** reads each passage through GLM-5.3 and GLM-5.3-Flash themselves
(log-prob, entropy and rank statistics, plus GLM-5.3 − Flash contrasts) and decides only
"Fable, GLM-5.3 or GLM-5.3-Flash?". Inside its group it scores **0.786** (LightGBM) against
0.395 for the TF-IDF generalist — it doubles the accuracy of the worst corner, exactly
because it brings information the generalist cannot see. Blending agent and generalist
inside the group (0.797) beats either alone.

**What the wirings taught us:**
- **E (in-family correction) and B (stacking) win.** E is preferred: one parameter, the same
  value chosen in every fold, a narrower interval, and it can never move a passage to
  another family.
- **A (cascade) loses ground:** a hard routing decision passes the router's mistakes down
  the chain — a passage sent to the wrong group can no longer be corrected.
- **C (gating) is weakest:** the generalist is rarely confident enough to open the gate.

**Gemini Flash agent (NTL-04, trained on external data, tested on the 450 untouched official Flash rows):**

| training data | 3-way BA | recall 3.6 / 3.7 / 3.8 |
|---|---|---|
| official train only (5-fold) | 0.471 | 0.58 / 0.44 / 0.39 |
| Open Pool | 0.576 | 0.75 / **0.16** / 0.81 |
| Open Pool + real 3.7/3.8 matched pairs | 0.591 | 0.77 / **0.16** / 0.84 |
| external + official (5-fold) | 0.598 | 0.76 / 0.21 / 0.83 |
| **external + official + per-class bias calibration (nested)** | **0.633** | 0.80 / **0.53** / 0.57 |

External data teaches 3.6 and 3.8 well but barely recognises the competition's 3.7: external
"3.7" text is shifted from the host's 3.7. A per-class bias learned on 4 folds and applied
to the 5th fixes most of it, and the learned biases were identical in all 5 folds
(+1.0 for 3.7, −0.5 for 3.8), so the shift is systematic, not noise.

> Principle 2: every agent ends with a small **calibration step learned on the competition's
> own passages** — external data teaches the skill, official data sets the operating point.

Hard groups were **discovered automatically** by clustering the generalist's confusion
matrix; they match the groups listed in §1.

## 5. Files

| file | role |
|---|---|
| `local/bench.py` | generalist, automatic discovery of hard groups, v1 agents, architectures A/B/C/E |
| `local/deep_expert.py` | one deep agent per hard group (DeBERTa-v3-small, local GPU) |
| `local/combine.py` | plugs any saved agents into the architectures and compares them |
| `kernels/ntl-04-*` | Gemini Flash agent trained on external data only (Kaggle) |
| `kernels/ntl-05-*` | open-weight relative likelihood (Gemma-4 for Gemini) (Kaggle GPU) |
