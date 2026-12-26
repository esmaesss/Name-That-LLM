# Name That LLM

Kaggle competition [name-that-llm](https://www.kaggle.com/competitions/name-that-llm): given a 40–250 word paragraph, name which of 18 frontier LLMs wrote it. Metric: balanced accuracy.

## Approach (0 TL budget)
1. **Base:** the public 0.744 reader stack (six LLM readers + GLM/Kimi likelihoods + GPT sibling LM + ATLAS review).
2. **New evidence on the weakest families** (train recall 0.19–0.47): Gemini Flash 3.6/3.7/3.8, GLM-5.3 / GLM-5.3-Flash / Claude-Fable-5, the GPT-5.6 siblings.
3. **Free real-API data:** Google AI Studio free tier (`gen/gen_gemini.py`) + public Kaggle pools.
4. **Honest validation:** specialists trained on external data only are tested on the untouched official train rows; prompt-grouped CV + prompt-level bootstrap CIs.

**Roadmap:** see [`ROADMAP.md`](ROADMAP.md) for everything we tried, kept and dropped (with diagrams).

## Layout
| path | what |
|---|---|
| `gen/gen_gemini.py` | resumable, quota-aware AI Studio generator; labels come from the served `modelVersion` |
| `kernels/ntl-04-flash-specialist/` | Kaggle script kernel: Flash 3-way specialist + data-source ablation |
| `notebooks/` | the same experiments as notebooks (synced with Kaggle) |
| `NTL-LOG.md` | experiment and leaderboard log |
