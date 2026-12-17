#!/usr/bin/env python3
"""
Free-tier passage generator for the Kaggle "Name That LLM" competition.

What it does
------------
Takes host-format prompts ("... Write a single paragraph of about N words, with no
title or headings.") from data/prompt_queue.jsonl and asks each target Gemini model
to answer them through the Google AI Studio API. Every answer is appended as one
JSON line to data/generations.jsonl.

Design choices (why it is written this way)
-------------------------------------------
* Same prompt, every model: a prompt is sent to ALL target models before moving on.
  Matched panels let a classifier learn the difference between models rather than
  the difference between topics (the trap the competition notes warn about).
* Default generation settings: no temperature, thinking or system-prompt overrides.
  The goal is passages that look like the host's, and the host most likely used
  defaults. Fidelity beats quota.
* Honest labels: the API reports which model REALLY answered (`modelVersion`).
  Google routes gemini-3.7-flash to 3.8, so the label is taken from modelVersion,
  never from the name we requested. Rows whose served model is not a competition
  label are kept in the file but flagged `usable=False`.
* Crash-safe and resumable: output is append-only and flushed per row; on restart,
  finished (prompt, model) pairs are skipped. Ctrl+C at any time is safe.
* Quota-aware: 503 / 500 → exponential backoff and retry; 429 per-minute → wait;
  429 per-day → that model is parked until the next run. The script stops on its
  own when every model is parked.
* Standard library only (Python 3.8+), so it runs anywhere without installing anything.

Usage
-----
    python3 gen_gemini.py                 # run until quota is exhausted
    python3 gen_gemini.py --limit 20      # quick smoke test: 20 prompts
The API key is read from ~/.config/ntl/gemini_key (never hard-coded).
"""
import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUEUE = HERE / "data" / "prompt_queue.jsonl"
OUT = HERE / "data" / "generations.jsonl"
KEY_FILE = Path.home() / ".config" / "ntl" / "gemini_key"
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Model we request -> competition labels we accept when the server reports them.
# gemini-3.7-flash is requested on purpose: if Google ever serves real 3.7 again we keep it;
# while it is routed to 3.8 those answers are simply stored as 3.8 data.
TARGETS = ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-3.7-flash"]
COMPETITION_LABELS = {"gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(*msg):
    print(f"[{datetime.now():%H:%M:%S}]", *msg, flush=True)


def served_label(model_version):
    """Map the API's modelVersion (e.g. 'gemini-3.8-flash-001') to a competition label, or None."""
    mv = (model_version or "").lower()
    for label in COMPETITION_LABELS:
        if mv.startswith(label):
            return label
    return None


def check_passage(text):
    """Return (ok, reason). Mirrors the competition's visible data: one paragraph, 36–275 words, no markup."""
    words = len(text.split())
    if not 36 <= words <= 275:
        return False, f"length {words}"
    if "\n\n" in text.strip():
        return False, "multi-paragraph"
    if re.search(r"^\s*(#|[-*] |\d+\. )", text, re.M) or "**" in text:
        return False, "markdown"
    return True, "ok"


class DailyQuotaExceeded(Exception):
    pass


def call(model, prompt, key, max_tries=6):
    """One generateContent call with retry. Returns the parsed JSON response."""
    body = json.dumps({"contents": [{"role": "user", "parts": [{"text": prompt}]}]}).encode()
    for attempt in range(max_tries):
        req = urllib.request.Request(
            API.format(model=model), data=body, method="POST",
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if e.code == 429:
                # The error body names the violated quota; per-day means stop this model for today.
                if "PerDay" in detail or "per day" in detail.lower():
                    raise DailyQuotaExceeded(model)
                m = re.search(r'"retryDelay":\s*"(\d+)s"', detail)
                wait = int(m.group(1)) + 2 if m else 30 * (attempt + 1)
            elif e.code in (500, 502, 503, 504):
                wait = min(300, 10 * 2 ** attempt) + random.uniform(0, 5)  # overloaded: back off
            else:
                raise RuntimeError(f"HTTP {e.code}: {detail[:300]}")
            log(f"  {model}: HTTP {e.code}, retry in {wait:.0f}s")
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError) as e:
            wait = 15 * (attempt + 1)
            log(f"  {model}: network error {e}, retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"{model}: gave up after {max_tries} tries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="max prompts to process this run")
    ap.add_argument("--pause", type=float, default=4.0, help="seconds between calls (stays under per-minute limits)")
    ap.add_argument("--models", default=",".join(TARGETS),
                    help="comma-separated subset; run one process per model so a busy model never blocks the others")
    args = ap.parse_args()
    targets = [m for m in args.models.split(",") if m]
    # One output file per process avoids two writers interleaving lines in the same file.
    out_path = OUT if targets == TARGETS else OUT.with_name(f"generations_{'_'.join(targets)}.jsonl")

    key = KEY_FILE.read_text().strip()
    queue = [json.loads(line) for line in QUEUE.open(encoding="utf-8")]

    # Resume: every (prompt, requested model) already attempted with a final outcome is skipped.
    done = set()
    for f in OUT.parent.glob("generations*.jsonl"):   # all shards count, so nothing is redone
        for line in f.open(encoding="utf-8"):
            row = json.loads(line)
            done.add((row["prompt_id"], row["requested_model"]))
    log(f"queue {len(queue)} prompts, {len(done)} (prompt, model) pairs already done")

    parked = set()           # models whose daily quota ran out in this run
    stats = {m: 0 for m in targets}
    processed = 0
    with out_path.open("a", encoding="utf-8") as out:
        for item in queue:
            if args.limit is not None and processed >= args.limit:
                break
            todo = [m for m in targets if m not in parked and (item["prompt_id"], m) not in done]
            if not todo:
                continue
            processed += 1
            for model in todo:
                try:
                    resp = call(model, item["prompt"], key)
                except DailyQuotaExceeded:
                    log(f"{model}: daily quota exhausted, parking it until the next run")
                    parked.add(model)
                    continue
                except RuntimeError as e:
                    log(f"{model}: {e}")  # not recorded, so it is retried on the next run
                    continue
                cand = (resp.get("candidates") or [{}])[0]
                # Thinking models can return thought parts first; keep only the visible answer text.
                parts = cand.get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
                label = served_label(resp.get("modelVersion"))
                ok, reason = check_passage(text) if text else (False, f"empty ({cand.get('finishReason')})")
                usage = resp.get("usageMetadata", {})
                row = {
                    "prompt_id": item["prompt_id"], "prompt": item["prompt"], "n_words_asked": item["n_words"],
                    "requested_model": model, "model_version": resp.get("modelVersion"), "model": label,
                    "text": text, "words": len(text.split()), "finish_reason": cand.get("finishReason"),
                    "thought_tokens": usage.get("thoughtsTokenCount"), "output_tokens": usage.get("candidatesTokenCount"),
                    "usable": bool(ok and label), "reject_reason": None if ok and label else (reason if not ok else "served model not a competition label"),
                    "created_utc": now(), "source": "ai-studio-free",
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                done.add((item["prompt_id"], model))
                if row["usable"]:
                    stats[model] += 1
                time.sleep(args.pause)
            if len(parked) == len(targets):
                log("all models parked for today, stopping")
                break
            if processed % 10 == 0:
                log(f"{processed} prompts this run, usable rows by requested model: {stats}")
    log(f"finished: {processed} prompts, usable rows: {stats}")


if __name__ == "__main__":
    sys.exit(main())
