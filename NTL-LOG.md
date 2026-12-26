# Name That LLM — experiment log

Plan: /home/esmaesss/.claude/plans/snappy-wibbling-parnas-of-0e6f197b-2a21-4e58-bc0c-9e3330a49dac.md
Budget 0 TL · Kaggle account `esmaal` · deadline 2027-01-14 (entry 2027-01-06)

## LB submissions
| date | ref | kernel | what | public LB |
|---|---|---|---|---|
| 2026-12-17 | 60020029 | esmaal/ntl-02-baseline-744 v1 | public 0.744 stack replay (Areeb Ali V-latest) | **0.738** |
| 2026-12-18 | 60062826 | esmaal/ntl-07-flash-submit v2 | stack + Gemini Flash agent (NTL-06), in-family correction λ=0.5 | pending |
| 2026-12-18 | 60062883 | esmaal/ntl-07-flash-submit v3 | same, λ=0.25 | pending |
| 2026-12-18 | 60067403 | esmaal/ntl-08-flash-on-754 v1 | public 0.754 stack (r27 Qwen3.8-27B NF4 reader, w 2.2) + Flash agent λ=0.5 | pending |

## 2026-12-17 — findings
- LB: #1 0.842, #10 0.816, #50 0.775, #200–#1000 = 0.744 (public-notebook tie), 10,087 teams.
- Rules (#752084): self-generated API data OK within reasonable cost, need not be published; Kaggle Benchmarks proxy NOT for training data; public community datasets OK.
- NTL-01 results (TF-IDF/LR, prompt-grouped CV, 30-prompt holdout):
  - train-only 0.338 · pool-only 0.495 · joint pool+train 0.501 OOF / 0.485 holdout · blend holdout 0.504
  - plain argmax ≥ Sinkhorn/EM → keep argmax.
  - Weakest classes (joint recall): glm-5.3 0.19, claude-fable-5 0.25, glm-5.3-flash 0.31, gpt-5.6-terra/luna/sol 0.32–0.41, kimi-k3 0.43, gemini-3.7/3.8-flash 0.45–0.47.
  - Short texts (≤60 words) are much harder (0.38 vs 0.63 for >180).
- Caveat: an honest OOF for the full 0.744 stack is NOT reproducible — its public readers were trained on all train rows. Use family-level OOF of our own new members instead, and the LB for the stack.

## Public pools found (all allowed)
crtproduction/name-that-llm-open-pool (478k, weighted) · prvsiyan/prvsiyans-extended-name-that-llm-dataset · c0nn1e/ntl-gemini-37-38-flash-matched-pairs · markbarney/ntl-matched-passages-five-models-1k · seyitkaangunes/ntl-extra-api-passages · willrice/name-that-llm-openrouter-harvest · enaimaan/ntl-openai-generated-responses · zbigniewkirchner/ntl-extra-gpt-passages · lucasboesen/ntl-free-proxy-generations · olegzholobov/name-that-llm-response-corpus · zeminglii/ntl-own-exact-route-generations · dhananjayk2609/ntl-panel-gap-passages-kaggle-benchmarks · prvsiyan/ntl-public-in-style-pool-v1 · darragh1walsh/ntl-kaggle-ai-gen-run-1

## 2026-12-17 (evening) — free generation + research
- AI Studio free tier: 3.6-flash served as 3.6 ✅; 3.7-flash is routed to 3.8 (label from `modelVersion`); 3.1-pro has no free quota.
  Daily quota ≈ 3–5 answers per model (timeouts count too) → free generation = small, daily top-up only. `gen/gen_gemini.py`, one process per model.
- Public 3.7 data: c0nn1e matched pairs = 4,377 real 3.7 + 4,371 real 3.8 (pre-routing, Vertex AI).
- Kaggle Model created via API: `esmaal/ntl-family-specialists` (id 805458).

### Forum takeaways
- Top-10 reachable without paid data (Keanan, #749447).
- Likelihood under open-weight label models (GLM, Kimi) = strongest new evidence: AUC 0.85–0.90, +0.026 LB (#767293).
- Early/mid layers carry style better than the last layer: 0.39 vs 0.31 (#750462); readers pool 25/40/55/70/85% depth.
- Test-time grouping: gain depends on answers-per-test-prompt (unknown); centring hurt on LB; cavity estimates are safer (#750213).
- Junk filtering of the pool: +0.027 (#753779). Pool-trained models: balance to equal mass (+0.02).

### Running experiments
- NTL-04 Flash specialist (CPU, TF-IDF, external-only training → tested on 450 official Flash rows).
- NTL-05 **open-weight sibling proxy likelihood** (new idea): Gemma-4-12B base + it scoring of all train passages, Binoculars contrasts; does it recognise Gemini? Next: gpt-oss → GPT, Qwen3.8-27B → qwen3.8-max.

## 2026-12-18
- **LB: NTL-02 baseline (public 0.744 replay) = 0.738** (noise vs 0.744).
- NTL-04 Flash agent: external 0.591 → ext+train 0.598 → **+ nested per-class bias 0.633**; 3.7 recall 0.21 → 0.53; biases identical in 5/5 folds.
- NTL-05 v2/v3 OOM (Gemma-4-12B ≈ 24 GB fp16 does not leave scoring room on 2×T4) → v4 uses Gemma-4-E4B.
- Local bench v1: same-feature agents add nothing (0.494 → ≤0.496) → agents must bring different information (features / data / objective). Hard groups discovered automatically from the confusion matrix.
- DeBERTa-v3-small Gemini agent training on local RTX 4050 (restarted after session kill).
- AI Studio quota resets at 11:00 TR time.
- NTL-05 v4 (Gemma-4-E4B base+it proxy likelihood): Gemini-vs-rest AUC 0.70, Flash 3-way 0.44 from 20 features, but TF-IDF+proxy 18-way 0.346 → 0.343 (hurts). Weak family fingerprint; larger Gemma deprioritised. Features saved for stacker.
- Laptop sleep pauses local runs (DeBERTa lost ~3.5 h); keep plugged in, sleep off.
- NTL-06: final Flash agent (71k rows, 600k features) → Kaggle Model instance esmaal/ntl-family-specialists/ScikitLearn/gemini-flash-agent.
- NTL-07: stack + agent cell after ATLAS; final label lifted to the top of the stack split so later stages are respected; guard ≤35% Flash rows changed; mock-tested locally.
- Local DeBERTa-v3-small Gemini agent: folds 0–1 at 0.51 / 0.50 (weak).
- Design page (artifact): https://claude.ai/artifact/XzRnsGxJha6V8sA6FjL6AU

### Leaderboard research (2026-12-18)
- Public best 0.754 (kozykappa V1): +0.01 came from ONE stronger reader (Qwen3.8-27B NF4 LoRA "r27", weight 2.2). Big jumps = new strong evidence, not weight tuning.
- Public LB noise: SD ≈ 0.010–0.012 per submission; ≥0.0075 difference needed to rank two submissions reliably (#769318). Decide with prompt-grouped CV.
- Test set is NOT 18 answers per prompt: test-time grouping cost 0.027 on LB (#769262); Hungarian +0.10 CV → 0.000 LB (#767025). Dropped.
- Non-Qwen 7–8B readers add no diversity (#769262). Whole-test inference methods are allowed (#767213).
- Likely top-team lever (0.82–0.84): large self-generated real-API data in host format + 27B-class readers trained on it.

### Agents measured on a strong stack (local/stack_eval.py, 2026-12-18)
Base: 7 shared reader OOFs (siddhantrajhans pipeline, #767293) stacked → 0.6657 (plain sum 0.6750). Nested λ, paired prompt-bootstrap CI.
| setup | BA | Δ | 95% CI |
|---|---|---|---|
| stack | 0.6657 | — | — |
| + GLM-likelihood agent | 0.7076 | +0.042 | [+0.033, +0.051] |
| + Flash TF-IDF agent | 0.6687 | +0.003 | [−0.002, +0.007] |
| + both, calibrated | 0.7132 | +0.048 | [+0.038, +0.058] |
- Flash agent in-group 0.611 < readers' own 0.651: the LLM readers already split Flash better; agent adds ≈ nothing, prefers λ=0.25. Expect NTL-07/08 ≈ base.
- GLM gain is large here, but the public 0.744/0.754 stacks ALREADY contain a GLM-likelihood stage → not a free gain on them.
- Local DeBERTa Gemini agent: folds 0–2 = 0.51/0.50/0.61, then the run died with a CUDA "unknown error" (WSL GPU fault). Not restarted: weaker than readers.

### Fidelity filter test (local/filter_test.py, TF-IDF, honest 5-fold)
Pool rows ranked by p(own label) under a TF-IDF model trained on the other folds' official rows.
| keep per label | filtered | random (same size) |
|---|---|---|
| 100% | 0.4716 | — |
| 70% | 0.4460 | 0.4531 |
| 50% | 0.4275 | 0.4263 |
| 30% | 0.3886 | 0.3912 |
→ Filtering by TF-IDF fidelity = random selection; amount of data dominates. NTL-09 (same A/B with a Qwen3-4B LoRA reader, 2×T4) running to confirm with a strong reader.

### User's signature/style idea + math views (2026-12-18, CPU, pool-only training, honest on 2,699 official rows)
Openings are real per-model signatures ("Behold the" ×5.7 opus-4-8, "Picture a" opus-5, "At dawn," gpt-5.6, "High above" gemini-3.6).
| view (alone, chance 0.056) | BA |
|---|---|
| V0 TF-IDF | 0.473 |
| V3 skeleton (function words + punctuation) | 0.378 |
| V2 rhythm/richness (27 stats) | 0.270 (XGBoost 0.279, RF 0.276, LGBM 0.264) |
| V5 per-model SVD subspace residual | 0.205 |
| V1 openings/closings | 0.184 |
| V4 zlib with per-model dictionary | 0.162 |
| V6 Burrows' Delta | 0.117 |
- Per-model gating (18 × 4 weights chosen on 4 folds): no gain for any view; per-class choices overfit.
- One global weight: TF-IDF + rhythm via XGBoost 0.473 → 0.494 (+0.021, CI +0.011..+0.031, λ=0.3 in 5/5); LR +0.013, LGBM +0.018, RF +0.010.
- On the strong 7-reader stack (0.666): rhythm adds nothing (best LGBM +0.003, CI −0.005..+0.011). LLM readers already see rhythm.
Lesson: surface-style views are all functions of the same characters; they help a weak model but not LLM readers. Finer selective control needs more labelled rows, otherwise it overfits.

### NTL-09 result (2026-12-19)
Filtered vs random Qwen3-4B LoRA reader on unseen half B: 0.4922 vs 0.4907 (CI −0.018..+0.024): no difference. Pool-only reader on all rows 0.509; as an 8th stack member 0.6650 → 0.6624 (−0.003). Full write-up: docs/NTL-09.md.

### Free fidelity check of our AI Studio Gemini generations (2026-12-19, local/fidelity_check.py)
35 rows (24× 3.6, 11× 3.8; every 3.7 request was served as 3.8). vs 150 official passages per label:
- em dash: official 0% of passages, ours 17% (3.6) / 9% (3.8) → same drift as forum #763835.
- length: 3.6 ours 106 words median vs official 96; 3.8 equal (84).
- pool-trained TF-IDF: official 3.6 recognised 69%, ours 42%; 3.8 ours 82% (n=11).
→ Fresh Gemini output differs from the competition's; would need em-dash filtering. Google Cloud prepayment postponed.

### Plan to silver (2026-12-19)
Leaderboard: silver = top 517 ≥ 0.752 (681 teams ≥ 0.752, 94 ≥ 0.760); we are 0.751 (~700th). Safe silver needs ≈ 0.760.
Research: every strong single reader is two-stage (pool → train.csv); 14B ≈ 0.66–0.68 LB, 27B 0.67 LB / 0.706 CV; Keanan (top 10, no paid data):
diminishing returns from more pool, 3/4 of errors inside the right lab; #769677: GLM stage worth 0.048, additions rarely transfer.
NTL-11: stage-2 5-fold fine-tune of the best NTL-10 arm on train.csv, same folds as stack_eval (auto-pushed when NTL-10 finishes).
Next if good: Qwen3-14B QLoRA two-stage; add our 5-fold reader to the public 0.754 stack.

### NTL-10 / NTL-11 / NTL-12 results (2026-12-19/20)
- NTL-10 (3,400/label, pool only): ALL 0.5524, NOPROXY 0.5550 → +0.045 vs NTL-09 rand (2,000/label, 0.509). Proxy rows: no effect.
- NTL-11 (stage 2 on train.csv, 5 folds, from NOPROXY): OOF BA 0.5631 (folds .552/.578/.556/.567/.563); vs pool-only CI [-0.007, +0.023].
  Weakest: glm-5.3 0.25, glm-flash 0.35, fable 0.38, gemini-3.7 0.40, gpt-5.6-sol 0.41.
- As 8th stack member: 0.6650 → 0.6561, CI [-0.018, +0.000] → does not help (right on 25% of stack errors, too correlated/weak).
- NTL-12: 5-fold NTL-11 adapters averaged, submitted standalone (diagnostic).
Conclusion: the 4B model is capacity-limited; stage 2 adds little. Next: Qwen3-14B QLoRA two-stage.
- NTL-12 public LB 0.527 (CV 0.563): LB ≈ CV − 0.036.
- NTL-13 (Qwen3-14B NF4 QLoRA, DDP 2×T4, pool only, 3,628 rows/label, 9.9 h): BA 0.5787 (4B same data 0.555).
  As 8th stack member: 0.6650 → 0.6579, CI [-0.015, +0.002] → no gain. NTL-14 (stage 2, 5 folds) running.

### Hybrid agent team + feature extraction (2026-12-20, local/hybrid_features.py, CPU)
Base = 7-reader stack + GLM-likelihood agent (nested): 0.7098. 116 hand features in 4 groups (typo 20, rhythm 15, open 26, lex 55).
Per-family XGBoost specialists (Claude/Gemini/GPT/GLM) read in-family base log-probs + chosen feature groups; a router picks,
per family and on the 4 training folds, the feature groups and weight (margin 0.002 required).
Result: router said "no" in 18 of 20 family×fold decisions; hybrid 0.7098, gain CI [-0.0015, +0.0015]. Not submitted.
Lesson: on top of strong LLM readers, hand-made style features carry no extra evidence; the router correctly refuses them.

### Stacking-layer tuning + hierarchical architecture (2026-12-21, CPU, nested OOF)
local/stack_tuning.py (7 shared readers; all choices inside training folds):
| variant | stack | CI vs LR C=0.1 | + GLM agent |
|---|---|---|---|
| V0 LR C=0.1 (old default) | 0.6657 | — | 0.7076 |
| V1 standardize + tuned C (0.01 in 5/5 folds) | 0.6965 | [+0.018, +0.044] | 0.7413 |
| V2 + per-reader temperature | 0.6958 | [+0.017, +0.043] | 0.7406 |
| V3 + engineered features (entropy, margin, family masses, votes) | 0.7013 | [+0.023, +0.049] | 0.7373 |
| V4 XGBoost stacker | 0.6813 | [+0.003, +0.029] | 0.7284 |
| V5 LR+XGB blend | 0.6987 | [+0.019, +0.046] | 0.7406 |
| V6 + per-class bias | 0.6943 | [+0.016, +0.042] | 0.7343 |
Lesson: our default stacker was under-regularized; standardize + C=0.01 is the new offline base (0.6965 / 0.7413 with GLM).
Caveat: sid's own pipeline already uses a tuned logistic stacker (public 0.727–0.732, CV 0.761), so this is a fix to OUR evaluator, not a new LB lever by itself.
local/hier_stack.py: family router + per-family expert stackers: 0.6764 vs flat 0.6828 (CI [-0.020, +0.008]); mix flat+hier(XGB) 0.6891 (CI [+0.000, +0.012]). Hierarchy alone loses family accuracy (0.860 vs 0.878).
local/reader_on_tuned.py (tuned base 0.6965): + NTL-10 0.6991 [-0.002, +0.007]; + NTL-11 0.7013 [-0.002, +0.011]; + NTL-13 0.6947 [-0.007, +0.003].
On the tuned base our readers no longer hurt; NTL-11 is borderline positive. NTL-14 pending.
- NTL-14 (Qwen3-14B stage 2 on train.csv, 5 folds, one process per fold after a v1 OOM): OOF BA 0.5909 (folds .585/.617/.609/.584/.559), vs stage 1 0.579.
  On the tuned stack: 0.6965 → 0.6958, CI [-0.007, +0.005] → no gain. Conclusion: our 4B/14B readers (pool or two-stage) do not add evidence beyond the 7 public readers.
- 2026-12-21 local/generative_nb.py: class-conditional NB (Multinomial/Complement, char1-5 and word1-2, trained on 54k pool rows only).
  Alone 0.31–0.37. On the tuned stack: best +0.004 [-0.003, +0.010]; top-3 together +0.000. Generative n-gram evidence is already covered by the readers → no gain.
- Leaderboard: NTL-17 (public lightningv08 0.756) = 0.756, rank ~194–373 (medal zone). NTL-15 (two 0.755 tweaks combined) = 0.746. NTL-16 = no score (likely a 9 h timeout; forum #770656 reports Kaggle model files mounted over NFS reading 5–11× slower on some sessions).
- NTL-18 = kozykappa "LB 0.757" pinned to version 45 (0.756 base + Kimi probe 0.10→0.08; v46–49 are later untested experiments). Push blocked by the weekly 30 h GPU quota (used by NTL-13/14 training); a retry script pushes it when the quota resets, then submits after the run.
  Lesson: keep ≥10 h of weekly GPU in reserve for submission runs.
- 2026-12-26 White-box likelihood features (local/whitebox_local.py, run on Colab A100 since the user forbade heavy local jobs; colab/ntl_whitebox_colab.ipynb).
  20 stats per passage (token log-prob quantiles, entropy, rank buckets, Fast-DetectGPT curvature) under Qwen3 base models.
  Colab: alone 0.132 / 0.141 / 0.142 (1.7B / 8B / 14B); on the tuned stack +0.007 / +0.007 / +0.013 (14B CI [+0.005, +0.021]).
  Robustness check (local/wb_check.py, CPU, three fold seeds): 14B +0.007 / +0.005 / -0.000; all three models together +0.003 / +0.001 / +0.002.
  Verdict: real but small (~+0.004 on average) and seed-dependent; the Colab +0.013 was partly a lucky split. Not worth a 14B pass inside a 9 h submission notebook.
- 2026-12-26 local/pair_specialists.py (CPU, nested): binary specialists for the most-confused pairs (char TF-IDF + 14B white-box + reader log-odds), applied only where the stack's top-2 is that pair, K and w chosen on inner folds.
  Top pairs every fold: gemini-3.7-flash/3.8-flash, glm-5.3/glm-5.3-flash, claude-fable-5/glm-5.3. Stack 0.6965 → 0.7021 (+0.006, CI [-0.001, +0.012]); 4 of 5 folds up.
  Borderline. The public 0.776 pipeline already runs paired/family ATLAS duels on the same pairs, so the gain on top of it is likely smaller.
- 2026-12-26 Research (forum, 25–26 Dec): the 0.769–0.776 notebooks run 4 "Bi-Cluster" group readers (Phi-4, Qwen3-14B, Mistral-24B, Gemma-4-31B) with groups of 6 (ArtKoo: +0.008 offline, +0.001–0.002 LB). NTL-19 already has max_k 6 and all 4 readers.
  Many runs finish COMPLETE without a score (timeouts; one report: 4 of 10 scored). Prompt-matched training data +0.02 for small models. New verified corpus: jamesweatherhead (12,209 passages, all 18 models).
- local/bank_blend.py: the 4 readers' outputs on 6,486 unseen passages (aryanawasthiteykik/ntl-frozen-features; CSVs only, the dataset's scorer.py was not run).
  Readers alone 0.748–0.760; the 0.776 notebook's reader blend 0.778. Grid-tuned weights: +0.005 / +0.001 on the two halves (noise).
  A standardized LR stacker looked like +0.062, but the bank has only 12 of 18 classes. Fair 12-class comparison: +0.011, and a class-bias-only fit already gives +0.008.
  So most of the gain is class-prior fitting to this bank's mix, which will not transfer to the 18-class hidden test. Reader-level stacking beyond priors ≈ +0.003 → not worth a submission.
