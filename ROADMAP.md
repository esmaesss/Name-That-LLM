# Name That LLM: roadmap

This is the story of the project in order: what we tried, what we kept and what we dropped.
The details and the numbers behind each step are in [`NTL-LOG.md`](NTL-LOG.md).

**About the competition.** The task is to name which of 18 frontier LLMs wrote a 40–250 word passage. The score is balanced accuracy. The final deadline is 14 January 2027, and entries close on 6 January 2027.

**Goal.** This is course homework, done solo and with almost no budget. We aim for a medal on the private leaderboard: bronze first, then silver.

## 1. Where we are

| | |
|---|---|
| Best public LB | **0.756** (NTL-17) · **NTL-19 (0.776 notebook) is being scored** |
| Medal lines (26 Dec) | bronze 0.771 · silver 0.775 · gold 0.814 |
| Teams | about 11,600 |
| Main lesson | Our biggest leaderboard jumps came from **verified public notebooks, submitted early**. Our own additions usually add +0.003 to +0.006 offline, which is too small to move the board. |

## 2. Public leaderboard over time

```mermaid
xychart-beta
    title "Our public LB score per submission"
    x-axis ["NTL-02 17/12", "NTL-07 18/12", "NTL-08 18/12", "NTL-12 19/12", "NTL-15 20/12", "NTL-17 20/12", "NTL-19 26/12"]
    y-axis "balanced accuracy" 0.50 --> 0.80
    line [0.738, 0.737, 0.751, 0.527, 0.746, 0.756, 0.776]
```

NTL-19 is plotted at its notebook's public score (0.776). Our own score for it is pending. NTL-16 finished without a score, most likely a 9-hour timeout, so it is not on the chart.

| Date | Submission | What it was | Public LB |
|---|---|---|---|
| 17 Dec | NTL-02 | replay of the public 0.744 stack | 0.738 |
| 18 Dec | NTL-07 | stack + our Gemini Flash agent | 0.737 |
| 18 Dec | NTL-08 | public 0.754 stack + Flash agent | 0.751 |
| 19 Dec | NTL-12 | our own Qwen3-4B reader alone (diagnostic) | 0.527 |
| 20 Dec | NTL-15 | two public 0.755 tweaks combined | 0.746 ❌ |
| 20 Dec | NTL-16 | public 0.755, unchanged | no score (timeout) |
| 20 Dec | NTL-17 | public 0.756 (lightningv08), unchanged | **0.756** ✅ |
| 26 Dec | NTL-19 | public 0.776 (proamari v8), unchanged | pending |

## 3. Timeline

```mermaid
timeline
    title What we did, day by day
    17 Dec : Validation setup (prompt-grouped CV, bootstrap CIs) : Baseline replay 0.738 : Free Gemini generation (AI Studio)
    18 Dec : Gemini Flash agent (TF-IDF) : Signature and style views : Fidelity filter test : NTL-08 = 0.751
    19 Dec : NTL-09 filtered vs random reader : Gemini fidelity check : NTL-10 data arms (4B)
    20 Dec : NTL-11 two-stage 4B : NTL-13 Qwen3-14B (2×T4) : Hybrid agent team : Fork public 0.755 / 0.756
    21 Dec : Stacker tuning (+0.031 offline) : Hierarchical stacker : NTL-14 14B two-stage : NB generative test : NTL-17 = 0.756 : GPU quota used up
    26 Dec : Quota back, fork public 0.776 (NTL-19) : White-box likelihood on Colab A100 : Pair specialists : Reader blend on unseen texts : Verified 18-model corpus
```

## 4. Every idea and what happened to it

```mermaid
flowchart TD
    S[Start: public 0.744 stack] --> V[Honest validation<br/>prompt-grouped CV + bootstrap CI]
    V --> A{New evidence?}

    A --> D1[More / filtered pool data]
    D1 --> D1a[Fidelity filtering = random selection ❌]
    D1 --> D1b[Free Gemini API data: em-dash drift, small quota ❌]

    A --> R1[Our own LLM readers]
    R1 --> R1a[Qwen3-4B pool / two-stage<br/>0.55–0.56 alone, no stack gain ❌]
    R1 --> R1b[Qwen3-14B pool / two-stage<br/>0.58–0.59 alone, no stack gain ❌]

    A --> F1[Hand features]
    F1 --> F1a[Openings, rhythm, skeleton, zlib, Delta<br/>help TF-IDF, not LLM readers ❌]
    F1 --> F1b[Hybrid agent team + router ❌]
    F1 --> F1c[Generative Naive Bayes ❌]

    A --> L1[Likelihood evidence]
    L1 --> L1a[GLM likelihood agent +0.042 ✅<br/>already inside public stacks]
    L1 --> L1b[White-box stats, Qwen3 1.7B/8B/14B<br/>~+0.004, unstable ⚠️]

    A --> C1[Combining layer]
    C1 --> C1a[Standardize + strong L2, C=0.01<br/>+0.031 offline ✅]
    C1 --> C1b[XGB / hierarchical / class bias ≈ 0 ❌]
    C1 --> C1c[Pair specialists for confused pairs<br/>+0.006, CI touches 0 ⚠️]
    C1 --> C1d[0.776 reader blend on unseen texts<br/>gain = class priors only ❌]

    A --> P1[Public notebooks, submitted early]
    P1 --> P1a[0.751 → 0.756 → 0.776 ✅]
```

✅ kept · ⚠️ borderline, not submitted · ❌ dropped

## 5. What we dropped and why

| Idea | Result | Why we dropped it |
|---|---|---|
| Filtering pool data by fidelity | same as random selection | the amount of data matters more than its selection |
| Free Gemini API generations | style drift (em dashes), 3.7 routed to 3.8 | does not match the competition's data, tiny daily quota |
| Our own 4B / 14B readers | 0.55–0.59 alone; −0.009 to −0.002 as stack members | too correlated with stronger public readers |
| Signature / style views | +0.021 on TF-IDF, +0.000 on the reader stack | LLM readers already see the style |
| Hybrid agent team with a router | router refused 18 of 20 decisions | no new information to route |
| XGBoost / hierarchical stackers | ≤ flat logistic | splitting the decision loses information |
| Combining two 0.755 tweaks (NTL-15) | 0.746 on LB | small public tweaks are fragile and do not add up |
| White-box likelihood statistics | +0.007 / +0.005 / −0.000 across fold seeds | real but small; not worth an hour in a 9 h notebook |
| Pair specialists | +0.006, CI [−0.001, +0.012] | the 0.776 notebook already runs pairwise duels |
| Re-weighting the 0.776 readers | the gain was class priors of a 12-class bank | will not transfer to the 18-class test |

## 6. What we kept

1. **Honest evaluation.** Prompt-grouped folds, nested selection and paired prompt-bootstrap CIs. These caught several gains that only looked real.
2. **Standardized, strongly regularized stacking** (C=0.01): +0.031 offline on the shared readers.
3. **Following and verifying public notebooks.** We pin the exact scored version before forking, and submit early because earlier submissions win ties.
4. **Compute discipline.** Screen ideas on CPU, run heavy jobs on Colab, keep the Kaggle GPU for submissions, and keep ≥10 h of weekly quota in reserve.

## 7. Next steps

```mermaid
flowchart LR
    A[NTL-19 score<br/>tonight] --> B{≥ silver line?}
    B -- yes --> C[Keep as safe final pick]
    B -- no / timeout --> D[Resubmit or next verified notebook]
    E[Colab A100: 0.776 readers on the<br/>verified 18-model vault] --> F[CPU: fair blend / stacker / calibration test]
    F -- verified gain --> G[Patch the 0.776 notebook → submit]
    F -- no gain --> H[Stay with public best]
    C & G --> I[Final 2 picks before 14 Jan:<br/>one safe, one strongest]
```

- **Running now:** the four Bi-Cluster readers of the 0.776 notebook are reading the verified vault on a Colab A100. The vault has 2,700 passages, 150 for each of the 18 models, none of them seen by the readers. They also read 3,000 hard-twin passages. With every class covered, the blend and stacker test is finally fair.
- **Watching:** the leaderboard every 2 hours. Any verified public notebook above our best is forked unchanged and submitted early.
- **Final selection:** two picks, one safe (best verified public notebook) and one with the strongest validated addition.
