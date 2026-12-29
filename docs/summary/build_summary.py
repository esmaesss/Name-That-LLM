"""Builds Esma's 2-page project summary PDF (same layout as the team's other summaries).

    python build_summary.py            -> Name_That_LLM_Project_Summary_Esma.pdf next to this file
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from weasyprint import HTML

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "Esma [SURNAME]"
STUDENT_NO = "[STUDENT NUMBER]"
NOTEBOOK = "https://www.kaggle.com/code/esmaal/ntl-20-public-780"

# ---------- figure: public leaderboard per submission ----------
subs = [("NTL-02\n17 Dec", 0.738, "pub"), ("NTL-07\n18 Dec", 0.737, "own"), ("NTL-08\n18 Dec", 0.751, "own"),
        ("NTL-12\n19 Dec", 0.527, "own"), ("NTL-15\n20 Dec", 0.746, "own"), ("NTL-17\n20 Dec", 0.756, "pub"),
        ("NTL-19\n26 Dec", 0.776, "pub"), ("NTL-20\n28 Dec", 0.779, "pub")]
col = {"pub": "#2b5c9e", "own": "#e0a030"}
fig, ax = plt.subplots(figsize=(4.6, 3.2), dpi=200)
x = range(len(subs))
ax.plot(x, [s[1] for s in subs], color="#9aa7b8", lw=1, zorder=1)
for i, (lab, v, k) in enumerate(subs):
    ax.scatter(i, v, color=col[k], s=34, zorder=2)
    ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
for y, name, c in [(0.778, "bronze 0.778", "#b07a3c")]:
    ax.axhline(y, ls="--", lw=0.8, color=c)
    ax.text(0, y + 0.004, name, fontsize=6.5, color=c, ha="left")
ax.set_xticks(list(x), [s[0] for s in subs], fontsize=6.5)
ax.set_ylim(0.50, 0.80)
ax.set_ylabel("public LB (balanced acc.)", fontsize=7)
ax.tick_params(axis="y", labelsize=7)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.scatter([], [], color=col["pub"], label="public notebook, verified and forked")
ax.scatter([], [], color=col["own"], label="with our own addition")
ax.legend(fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.42))
plt.tight_layout()
fig.savefig(os.path.join(HERE, "lb.png"))

# ---------- page ----------
box = lambda kind, title, body, cls="": (f'<div class="box {cls}"><div class="k">{kind}</div><div class="t">{title}</div>'
                                         f'<div class="b">{body}</div></div>')
arrow = '<div class="ar">&rarr;</div>'
pipeline = f"""
<div class="row">{box("INPUT", "Raw test text", "test.csv, ~4,000 passages,<br>18 candidate models")}{arrow}
{box("1 PREPROCESSING", "Group by prompt", "no text cleaning; Qwen3-Embedding<br>similarity &ge; 0.70")}{arrow}
{box("2 FEATURES", "Read together", "up to 6 answers to one prompt<br>tokenized as one sequence")}{arrow}
{box("3 MODEL, 70%", "Four LoRA readers", "Phi-4, Qwen3-14B, Mistral-24B,<br>Gemma-4 31B")}</div>
<div class="row">{box("OUTPUT", "submission.parquet", "id, model; one row per passage")}<div class="ar">&larr;</div>
{box("5 PREDICTION", "Final label", "class balancing, best label,<br>IDs and labels checked")}<div class="ar">&larr;</div>
{box("RECHECK", "Close calls", "GLM / Kimi likelihoods,<br>pairwise duels")}<div class="ar">&larr;</div>
{box("BLEND", "Readers + support (30%)", "equal reader weights;<br>our tests: reader share 0.6 / 0.8 / 0.9", "hl")}</div>
<div class="row">{box("4 VALIDATION, OFFLINE", "Prompt-grouped 5-fold CV", "nested selection, paired prompt-bootstrap 95% CI", "hl wide")}
{box("TRIED, NOT IN THE FINAL MODEL", "Own readers, agents, stackers", "Qwen3-4B/14B readers, Flash agent, style views,<br>white-box likelihood, pair specialists", "grey wide")}</div>
<div class="legend"><span class="sw"></span>public base notebook &nbsp; <span class="sw hl"></span>added or changed in this work
&nbsp; <span class="sw grey"></span>tested and left out</div>"""

rows = [
    ("TF-IDF + logistic regression", "Our baseline, train.csv only / + public pool data", "0.338 / 0.501", "&ndash;"),
    ("Public 0.744 stack (NTL-02)", "Replay of the public notebook, unchanged", "&ndash;", "0.738"),
    ("+ Gemini Flash agent (NTL-07/08)", "TF-IDF specialist for the Gemini Flash triad, nested class bias", "+0.003", "0.737 / 0.751"),
    ("Own Qwen3-4B LoRA reader (NTL-12)", "Pool-trained, then train.csv; alone, as a diagnostic", "0.563", "0.527"),
    ("Own Qwen3-14B QLoRA reader (NTL-13)", "Same recipe on 2&times;T4, 9.9 h; added to the stack", "0.579 / &minus;0.007", "not submitted"),
    ("Style and signature views", "Openings, rhythm, skeleton, zlib, Burrows' Delta", "+0.021 TF-IDF / +0.000 stack", "not submitted"),
    ("Hybrid agent team + router", "Per-family feature agents, router decides per fold", "+0.000", "not submitted"),
    ("Tuned stacker", "Standardize + strong L2 (C=0.01) on 7 shared readers", "0.666 &rarr; 0.697", "not submitted"),
    ("GLM likelihood agent", "Log-likelihood under an open GLM model", "+0.042", "in public stacks"),
    ("Two public tweaks combined (NTL-15)", "Two 0.755 changes together", "&ndash;", "0.746"),
    ("White-box likelihood (Colab A100)", "20 token statistics under Qwen3 1.7B/8B/14B", "+0.007/+0.005/&minus;0.000", "not submitted"),
    ("Pair specialists", "Nested classifiers for the most confused pairs", "+0.006 [&minus;0.001, +0.012]", "not submitted"),
    ("Public notebooks (NTL-17/19)", "Verified scored version, forked unchanged, submitted early", "&ndash;", "0.756 / 0.776"),
    ("<b>Equal reader weights (NTL-20)</b>", "<b>Final: four readers with equal votes</b>", "&ndash;", "<b>0.779</b>"),
    ("Reader share 0.8 / 0.6 / 0.9 (NTL-21&ndash;23)", "Our own change to the final blend", "&ndash;", "pending"),
]
table = "".join(f'<tr class="{"fin" if "NTL-20" in r[0] else ""}"><td>{r[0]}</td><td>{r[1]}</td><td class="n">{r[2]}</td>'
                f'<td class="n">{r[3]}</td></tr>' for r in rows)

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 15mm 14mm; }}
body {{ font-family: 'Source Sans 3','Source Sans Pro','DejaVu Sans',sans-serif; font-size: 8.9pt; line-height: 1.32; color: #111; }}
h1 {{ font-size: 17pt; margin: 0 0 4px; border-bottom: 2px solid #1d3f73; padding-bottom: 4px; }}
h2 {{ font-size: 11pt; color: #1d4f91; margin: 9px 0 3px; }}
table.meta td {{ padding: 1px 12px 1px 0; }} table.meta td:first-child {{ font-weight: bold; }}
a {{ color: #1d4f91; text-decoration: none; }}
.row {{ display: flex; align-items: center; justify-content: center; margin: 4px 0; }}
.box {{ border: 1px solid #7d9cc8; background: #eef3fa; border-radius: 4px; width: 118px; padding: 4px 5px; text-align: center; }}
.box.hl {{ border-color: #e0a030; background: #fdf3df; }} .box.grey {{ border-color: #b8bec7; background: #f3f4f6; }}
.box.wide {{ width: 245px; margin: 0 6px; }}
.k {{ font-size: 5.8pt; color: #2b5c9e; font-weight: bold; letter-spacing: .3px; }} .t {{ font-weight: bold; font-size: 7.8pt; }}
.b {{ font-size: 6.2pt; color: #444; }} .ar {{ width: 14px; text-align: center; color: #555; font-size: 10pt; }}
.legend {{ font-size: 6.5pt; color: #555; text-align: center; }}
.sw {{ display: inline-block; width: 10px; height: 7px; border: 1px solid #7d9cc8; background: #eef3fa; }}
.sw.hl {{ border-color: #e0a030; background: #fdf3df; }} .sw.grey {{ border-color: #b8bec7; background: #f3f4f6; }}
dl {{ display: grid; grid-template-columns: 92px 1fr; margin: 4px 0; }} dt {{ font-weight: bold; }} dd {{ margin: 0 0 3px; }}
table.res {{ border-collapse: collapse; width: 100%; font-size: 7.8pt; }}
table.res th {{ text-align: left; border-bottom: 1.2px solid #222; padding: 2px 4px; }}
table.res td {{ border-bottom: 0.5px solid #ddd; padding: 2px 4px; }} td.n, th.n {{ text-align: right; white-space: nowrap; }}
tr.fin td {{ background: #fdf3df; }}
.note {{ font-size: 7pt; color: #555; }}
.two {{ display: flex; gap: 12px; }} .two > div:first-child {{ flex: 1; }}
</style></head><body>
<h1>Name That LLM: Project Summary</h1>
<table class="meta"><tr><td>Team name</td><td>{NAME}</td></tr><tr><td>Members</td><td>{NAME}, {STUDENT_NO}</td></tr>
<tr><td>Kaggle user</td><td>esmaal</td></tr><tr><td>Notebook link</td><td><a href="{NOTEBOOK}">{NOTEBOOK}</a></td></tr></table>

<h2>1. Data</h2>
The training set has 2,699 answers from 18 models to 150 prompts, with balanced classes (149&ndash;150 each). Passages are
English prose of 36&ndash;274 words (median 101). The test prompts never appear in training, so every validation split must be
grouped by prompt. Extra public pools exist (tens of thousands of passages), but they differ in format from the host's data
(line breaks, bold, length); in our tests, filtering them for quality worked no better than random selection.

<h2>2. Pipeline</h2>
{pipeline}
<dl>
<dt>1 Preprocessing</dt><dd>No text cleaning: dashes, quotes and casing are evidence. Test passages are grouped by likely prompt.</dd>
<dt>2 Features</dt><dd>Baseline: character and word TF-IDF. Tried: 116 hand features (typography, rhythm, openings, lexicon) and white-box
token statistics. Final: each LLM reads up to six answers to one prompt together.</dd>
<dt>3 Model</dt><dd>Tried: our own Qwen3-4B and Qwen3-14B LoRA readers, a Gemini Flash agent, a hybrid agent team, XGBoost and
hierarchical stackers, pair specialists. Final: Phi-4, Qwen3-14B, Mistral-24B and Gemma-4 31B LoRA readers with equal weights
(70% of the vote) plus support models (30%).</dd>
<dt>4 Validation</dt><dd>5-fold CV grouped by prompt (no prompt in both fit and score), nested selection of every weight, and paired
prompt-bootstrap 95% confidence intervals. A gain counts only if its interval stays above zero.</dd>
<dt>5 Prediction</dt><dd>Scores are balanced across classes, close calls are rechecked, IDs and labels are checked before saving.</dd>
</dl>

<h2>3. Results: all methods tried (balanced accuracy)</h2>
<table class="res"><tr><th>Method</th><th>What it does</th><th class="n">Validation (CV)</th><th class="n">Leaderboard</th></tr>{table}</table>
<div class="note">Validation is prompt-grouped CV on train.csv; "+x" is the gain over the base it was added to. It is not directly comparable with the
leaderboard. Public LB noise is about &plusmn;0.01 per submission. The final version is highlighted.</div>

<h2>4. Leaderboard progress and error analysis</h2>
<div class="two"><div>
<b>Key experiments.</b> The jumps on the leaderboard came from stronger readers that compare answers to the same prompt
(0.738 &rarr; 0.779). Our own readers scored 0.56&ndash;0.58 alone and did not help the stack, because they were too similar to
the stronger public readers. Changing the stacking layer helped most offline (+0.031); likelihood evidence from an open GLM
model added +0.042, but public stacks already contain it. Most other ideas stayed within noise.<br><br>
<b>Errors.</b> About three quarters of the errors stay inside the right lab. In every fold the most confused pairs were Gemini
3.7 / 3.8 Flash, GLM-5.3 / GLM-5.3-Flash and Claude Fable-5 / GLM-5.3. The Flash triad shares formatting almost exactly;
GLM and Claude differ by a typographic habit (spaced em dashes).
</div><div><img src="lb.png" style="width:300px"></div></div>

<h2>5. Conclusion and limitations</h2>
Reading the answers to one prompt together works much better than judging each text alone. Honest validation caught several
gains that only looked real (one apparent +0.062 was mostly class priors). Our own models did not beat the public readers, and
the public leaderboard is too noisy to separate changes under &plusmn;0.01. Next: test the blend settings on a verified unseen corpus.

<h2>Member contributions</h2>
{NAME} (individual entry within a three-person group): set the goals, budget and compute rules, chose which ideas to test and
approved every submission. Coding and analysis were done with AI assistance.

<h2>AI tools used</h2>
Claude (Anthropic) was used extensively: comparing public notebooks, writing code and validation scripts, running experiments on
Kaggle and Colab, and drafting this summary and its figure.

<h2>References</h2>
lightningv08, "0.780 | 4 Equal Bi-Cluster Readers + Qwen3.8-27B", Kaggle notebook (final base). proamari, "NTL &middot; The Line-up:
Who Is Mistaken for Whom?", Kaggle notebook. J. Weatherhead, "Name That LLM: 18 Models, 12,209 Verified Passages", Kaggle dataset.
</body></html>"""
HTML(string=html, base_url=HERE).write_pdf(os.path.join(HERE, "Name_That_LLM_Project_Summary_Esma.pdf"))
print("ok")
