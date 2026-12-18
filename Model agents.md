# Model agents: one specialist per hard decision

For the Kaggle **Name That LLM** competition (which of 18 models wrote a paragraph), the system is built like a program of functions: a generalist decides the family, and specialist agents settle the near-identical siblings inside it.

+0.058

Balanced accuracy gained by adding **one** agent that brings new information: a GLM-likelihood specialist for the GLM-5.3 / GLM-5.3-Flash / Claude-Fable-5 corner (0.494 → 0.552, 95% CI +0.049 to +0.066).

**0.40 → 0.79** worst corner, inside its group

**0.21 → 0.53** Gemini 3.7 recall after calibration

**5 groups** found automatically from errors

The generalist keeps each family's total probability; an agent may only re-split it among its siblings, so it can never move a passage to another family.

[Why agents](#why) [Principles](#principles) [Wiring](#wiring) [Results](#results) [Next](#next) [Files](#files)

## One task hides several different problems

Looking at the errors, the 18-way task is easy at the family level and hard inside families. A single model must **trade these problems off** against each other: the features and capacity that separate Gemini versions are not the ones that separate GLM from Claude, and a loss summed over 18 labels is dominated by the easy family decisions.

So each hard part gets its own model, trained only on its narrow question ("which of these siblings wrote it?"), the way a project splits work into functions with one job each.

| Hard part | Evidence (prompt-grouped OOF) |
| --- | --- |
| Gemini 3.6 / 3.7 / 3.8 Flash | 3.7 ↔ 3.8 confused 30% of the time |
| GPT-5.6 luna / sol / terra | sol ↔ terra 20%, luna ↔ sol 17% |
| GLM-5.3 / GLM-5.3-Flash / Claude-Fable-5 | recall 0.19 / 0.31 / 0.25 |
| Claude Opus 4.8 ↔ Sonnet 5 | 12% |
| gpt-5.5 ↔ qwen3.8-max | 10%, a cross-family surprise |
| Short passages (≤ 60 words) | 0.38 vs 0.63 for long ones |
| New topics in the test set | deep layers encode topic, not style |

## Two principles the experiments added

### 1. An agent must bring information the generalist lacks

Bench v1 gave the specialists the same TF-IDF features and data as the generalist. They added nothing: 0.4942 → at most 0.4964, every interval containing zero. An expert that sees the same evidence learns the same thing.

Every agent differs in how it reads (likelihood, deep model, style-only view), what it learns from (real matched pairs, filtered pool rows) or what it optimises (sibling-only labels).

### 2. External data teaches, official data calibrates

The Gemini agent trained on public data recognised the competition's 3.7 only 16–21% of the time: external "3.7" text is shifted from the host's. One bias per class, learned on four folds and applied to the fifth, lifted 3.7 recall to 0.53 and the agent from 0.598 to 0.633. The biases were identical in all five folds (+1.0 for 3.7, −0.5 for 3.8), so the shift is systematic.

Agents trained on external data end with a calibration step; agents trained on official rows don't need one (for the GLM agent it changed nothing).

## How agents talk to each other: in-family correction wins

Like functions, agents can be chained, run in parallel or called on demand. Each wiring was scored on the same 2,699 official passages, out-of-fold over five prompt-grouped folds, blend weights chosen on four folds and applied to the fifth, with paired prompt-bootstrap intervals. Bars show 18-way balanced accuracy with the GLM-likelihood agent added.

Generalist alone 0.494

C · gated 0.513 +0.019

A · cascade 0.536 +0.042

E · in-family correction 0.552 +0.058

B · stacking 0.553 +0.059

### Why E is preferred over B

Nearly the same score as stacking with one parameter, the same value (λ = 0.5) chosen in all five folds, a narrower interval, and a guarantee that a passage never leaves its family.

### Why A and C lose

The cascade makes a hard routing decision, so a passage sent to the wrong group can no longer be corrected. The gate rarely opens because the generalist is seldom confident enough about the group.

## Agents are judged on their own question first

Within-group balanced accuracy, tested on official passages the agent never saw.

### GLM-5.3 / GLM-5.3-Flash / Claude-Fable-5 (chance 0.33)

TF-IDF generalist 0.395

TF-IDF agent (v1) 0.401

GLM likelihood, log. regression 0.764

GLM likelihood, LightGBM 0.786

Agent + generalist blend 0.797

### Gemini 3.6 / 3.7 / 3.8 Flash (chance 0.33)

Official rows only 0.471

Open Pool 0.576

Pool + real 3.7/3.8 pairs 0.591

External + official 0.598

\+ per-class calibration 0.633

## The hard test: on top of strong LLM readers

An agent that beats a weak model may add nothing to a strong one. So both agents were
re-tested on top of a stack of 7 public Qwen readers (0.666), with the same honest
protocol:

| added to the 7-reader stack | balanced acc. | gain |
|---|---|---|
| nothing | 0.666 | — |
| GLM-likelihood agent | 0.708 | **+0.042** (CI +0.033 to +0.051) |
| Gemini Flash agent | 0.669 | +0.003 (CI includes zero) |

The GLM agent still brings what no reader has: GLM's own likelihoods. The Flash agent
splits Gemini versions *worse* than the readers already do (0.611 vs 0.651), so it adds
nothing. This adds a third principle: **judge every agent against the strongest base
available.**

### Ideas that did not work

- Specialists with the generalist's own features: no gain (bench v1).
- Gemma-4-E4B likelihood as a Gemini fingerprint: Gemini-vs-rest AUC 0.70, and adding it lowered 18-way accuracy (0.346 → 0.343).
- Calibrating an agent already trained on official rows: no change (0.552 → 0.547).
- The Gemini Flash agent on top of strong readers: +0.003, within noise.
- Keeping only the most "official-looking" pool rows: no better than random rows of the same size, and worse than keeping all (0.472).
- DeBERTa-v3-small Gemini agent: 0.51 / 0.50 / 0.61 on three folds, weaker than the readers; stopped.

## Next steps

- NTL-09: does a filtered pool train a better Qwen3-4B reader than random rows? And does a pool-only reader add new information to the 7-reader stack? (running on Kaggle)
- Agents for the GPT-5.6 siblings with a reader the stack does not have (gpt-oss likelihood).
- More data, not cleaner data: train readers on many more pool rows.

## Caveats

The first results were measured against our own TF-IDF generalist (0.494); the strong-reader test above corrects for that. The public 0.744/0.754 notebooks already include a GLM-likelihood stage, so the GLM agent's gain is mostly taken there. Single public leaderboard scores vary by about ±0.01, so decisions are made with prompt-grouped cross-validation, not leaderboard differences.

## Files

| File | Role |
| --- | --- |
| `local/bench.py` | generalist, automatic hard-group discovery, v1 agents, wirings A/B/C/E |
| `local/glm_expert.py` | GLM-likelihood agent for the GLM / Fable corner |
| `local/deep_expert.py` | DeBERTa agent per hard group (local GPU) |
| `local/combine.py` | plugs saved agents into the wirings, with nested calibration |
| `kernels/ntl-04-flash-specialist` | Gemini agent trained on external data (Kaggle) |
| `kernels/ntl-05-proxy-likelihood` | Gemma-4 proxy likelihood (Kaggle GPU) |
| `kernels/ntl-06-flash-agent` | final Gemini agent for submission |
| `local/stack_eval.py` | agents tested on top of 7 strong readers |
| `local/filter_test.py` | fidelity filter vs random pool rows |
| `kernels/ntl-09-filtered-reader` | filtered vs random Qwen3-4B reader |

Repository branch `model-agents` of Name-That-LLM. Numbers are from local and Kaggle runs on 17–18 December 2026.