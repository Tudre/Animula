#!/usr/bin/env python3
"""Summarise llm-decode JSONL runs into one CSV row per run.

Drops the first turn of each run (cold caches), then reports p50/p90/p99
(numpy's default linear interpolation, NIST type 7) for:
  ttft_ms         request sent -> first streamed token, measured by the client
  e2e_ms          request sent -> response finished
  decode_tok_s    llama-server's predicted_per_second for the turn
  prefill_tok_s   llama-server's prompt_per_second for the turn
plus draft acceptance (speculative decoding only) and peak memory / swap use
over the whole run.

Usage:
  python3 analyze.py ../raw/*.jsonl --out ../results/YYYY-MM-DD-llm-decode-x.csv
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

PCTS = (50, 90, 99)


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(values, q):
    return round(float(np.percentile(values, q)), 2) if values else None


def summarise(events):
    start = next(e for e in events if e["event"] == "run_start")
    sent, first, done = {}, {}, {}
    for e in events:
        if e["event"] == "request_sent":
            sent[e["turn"]] = e["t"]
        elif e["event"] == "first_token":
            first[e["turn"]] = e["t"]
        elif e["event"] == "response_done":
            done[e["turn"]] = e
    turns = sorted(t for t in done if t != 0)  # drop the first turn

    ttft = [(first[t] - sent[t]) * 1000 for t in turns if t in first]
    e2e = [(done[t]["t"] - sent[t]) * 1000 for t in turns]
    tim = [done[t]["timings"] or {} for t in turns]
    decode = [x["predicted_per_second"] for x in tim if "predicted_per_second" in x]
    prefill = [x["prompt_per_second"] for x in tim if x.get("prompt_n", 0) > 0]
    gen_tokens = [x.get("predicted_n", 0) for x in tim]
    drafted = sum(x.get("draft_n", 0) for x in tim)
    accepted = sum(x.get("draft_n_accepted", 0) for x in tim)
    hit_limit = sum(1 for t in turns if done[t].get("finish_reason") == "length")

    mem = [e for e in events if e["event"] == "mem"]
    used_mb = [(m["MemTotal"] - m["MemAvailable"]) / 1024 for m in mem]
    swap_mb = [(m["SwapTotal"] - m["SwapFree"]) / 1024 for m in mem]

    pm = start.get("power_mode") or {}
    row = {
        "date": start["date"],
        "l4t": start["l4t"],
        "power_mode": f'{pm.get("name")} (id {pm.get("id")})' if pm else None,
        "config": start["label"],
        "model": start["model"],
        "model_source": start["model_source"],
        "binary": start["binary"],
        "server_args": start["server_args"],
        "other_load": start["other_load"],
        "turns_counted": len(turns),
        "turns_hit_max_tokens": hit_limit,
        "gen_tokens_mean": round(float(np.mean(gen_tokens)), 1) if gen_tokens else None,
    }
    for name, vals in (("ttft_ms", ttft), ("e2e_ms", e2e),
                       ("decode_tok_s", decode), ("prefill_tok_s", prefill)):
        for q in PCTS:
            row[f"{name}_p{q}"] = pct(vals, q)
    row["draft_acceptance"] = round(accepted / drafted, 3) if drafted else None
    row["peak_mem_used_mb"] = round(max(used_mb)) if used_mb else None
    row["peak_swap_used_mb"] = round(max(swap_mb)) if swap_mb else None
    # Older event streams predate these flags. Leave unknown counts blank.
    for channel in ("content", "reasoning"):
        flag = f"has_{channel}"
        row[f"turns_with_{channel}"] = (
            sum(done[t][flag] for t in turns)
            if turns and all(flag in done[t] for t in turns) else None
        )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("jsonl", nargs="+")
    p.add_argument("--out", help="CSV path; prints to stdout if omitted")
    a = p.parse_args()
    rows = [summarise(load(path)) for path in a.jsonl]
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out = open(a.out, "w", newline="") if a.out else sys.stdout
    w = csv.DictWriter(out, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    if a.out:
        out.close()


if __name__ == "__main__":
    main()
