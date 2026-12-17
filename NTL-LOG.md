# Name That LLM — experiment log

Plan: /home/esmaesss/.claude/plans/snappy-wibbling-parnas-of-0e6f197b-2a21-4e58-bc0c-9e3330a49dac.md
Budget 0 TL · Kaggle account `esmaal` · deadline 2027-01-14 (entry 2027-01-06)

## LB submissions
| date | ref | kernel | what | public LB |
|---|---|---|---|---|
| 2026-12-17 | 60020029 | esmaal/ntl-02-baseline-744 v1 | public 0.744 stack replay (Areeb Ali V-latest) | pending |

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
