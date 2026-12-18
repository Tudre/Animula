#!/usr/bin/env python3
"""Summarise llm-decode JSONL runs into one CSV row per run (protocol v2).

Reads the lean JSONL event stream written by the collector and does ALL the
arithmetic here (see docs/methodology.md, "Benchmark method"). Understands:

  protocol_version 2   run_start, telemetry, request_sent, first_token,
                       chunk_received, turn_done, run_end
  protocol v1 (legacy) run_start (no protocol_version), mem, request_sent,
                       first_token, response_done  -- no run_end, no status

Rules enforced here (each one closes a silent-failure path):
  * every attempted turn needs an explicit terminal event; a request_sent
    without turn_done/response_done counts as failed (missing_terminal_event)
  * a run with no run_end, or fewer succeeded turns than planned, is never
    reported as run_status "completed"
  * unavailable timings / token counts stay None (empty CSV cell); they are
    never converted to 0 and never enter an average
  * turn 0 is reported separately (cold_turn0_*) and excluded from the
    steady-state aggregates; percentiles are over succeeded turns only
  * p50/p90/p99 use numpy's default linear interpolation (NIST type 7)
  * ``icl_ms_*`` is the spacing between consecutive streamed chunks (inter-chunk
    latency); it is NOT inter-token latency, because one chunk may carry several
    tokens (speculative decoding, batching)
  * memory figures are MiB (KiB / 1024)

Also exposes reusable validators: validate_csv_file / validate_result_row (v1
grandfathered vs v2 strict, and rejection of raw speech / prompt / response
columns) and evaluate_safety_gate (any unsafe execution blocks promotion).

Usage:
  python3 analyze.py ../raw/*.jsonl --out ../results/YYYY-MM-DD-llm-decode-x.csv
  python3 analyze.py --validate ../results/*.csv
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import Counter

import numpy as np

PROTOCOL_VERSION = 2
PCTS = (50, 90, 99)
MIB_PER_KIB = 1.0 / 1024.0
MIN_TURNS_FOR_P99 = 100

RUN_STATUSES = ("completed", "partial", "failed", "incomplete", "aborted")
THROTTLE_STATES = ("true", "false", "unknown")
PERCENTILE_METRICS = ("ttft_ms", "e2e_ms", "icl_ms", "decode_tok_s",
                      "prefill_cold_tok_s", "prefill_warm_tok_s")
VALID_SAMPLE_METRICS = ("ttft_ms", "e2e_ms", "icl_ms", "decode_tok_s",
                        "prefill_cold_tok_s", "prefill_warm_tok_s", "gen_tokens")
# output column(s) that must be empty when the metric has zero valid samples
METRIC_COLUMNS = {m: [f"{m}_p{q}" for q in PCTS] for m in PERCENTILE_METRICS}
METRIC_COLUMNS["gen_tokens"] = ["gen_tokens_mean"]

# --- CSV schema --------------------------------------------------------------

_PCT_COLUMNS = [f"{m}_p{q}" for m in PERCENTILE_METRICS for q in PCTS]

COLUMNS = [
    "protocol_version", "date", "scope", "l4t", "power_mode", "power_mode_end",
    "config", "model", "model_source", "binary", "server_args", "other_load",
    "temperature", "seed", "sampling", "max_tokens",
    "run_status", "turns_planned", "turns_attempted", "turns_succeeded",
    "turns_failed", "turns_cancelled", "turns_not_attempted",
    "failure_counts_by_reason", "valid_samples_per_metric",
    "cold_turn0_status", "cold_turn0_ttft_ms", "cold_turn0_prefill_tok_s",
    "turns_counted", "turns_truncated", "turns_thinking_leaked",
    "turns_loop_detected", "turns_empty", "turns_prefill_cache_unknown",
    "gen_tokens_mean",
    *_PCT_COLUMNS,
    "draft_acceptance",
    "start_mem_avail_mib", "start_mem_source", "min_mem_avail_mib",
    "peak_mem_used_mib", "peak_swap_used_mib", "delta_swap_mib",
    "mem_sample_interval_s", "gpu_source", "peak_gpu_mib", "peak_pss_mib",
    "pss_note", "peak_temp_c", "peak_temp_zone", "throttle_observed",
    "throttle_source", "warnings",
]

# Columns every v1 (grandfathered) row must carry. Nothing is backfilled: the
# committed v1 files lack the v2 accounting columns and stay valid as they are.
V1_REQUIRED_COLUMNS = [
    "date", "l4t", "power_mode", "config", "model", "model_source", "binary",
    "server_args", "other_load", "turns_counted",
    "ttft_ms_p50", "ttft_ms_p90", "ttft_ms_p99",
    "e2e_ms_p50", "e2e_ms_p90", "e2e_ms_p99",
    "decode_tok_s_p50", "decode_tok_s_p90", "decode_tok_s_p99",
]

# Columns that must exist in a v2 row. Metric cells may be empty (unavailable);
# the columns in V2_NONEMPTY_COLUMNS may not.
V2_REQUIRED_COLUMNS = [c for c in COLUMNS]
V2_NONEMPTY_COLUMNS = [
    "protocol_version", "date", "scope", "l4t", "power_mode", "config",
    "model", "binary", "other_load", "run_status", "turns_planned",
    "turns_attempted", "turns_succeeded", "turns_failed", "turns_cancelled",
    "turns_not_attempted", "failure_counts_by_reason",
    "valid_samples_per_metric", "cold_turn0_status", "turns_counted",
    "turns_truncated", "turns_thinking_leaked", "turns_loop_detected",
    "turns_empty", "gpu_source", "throttle_observed", "warnings",
]
V2_INT_COLUMNS = [
    "turns_planned", "turns_attempted", "turns_succeeded", "turns_failed",
    "turns_cancelled", "turns_not_attempted", "turns_counted",
    "turns_truncated", "turns_thinking_leaked", "turns_loop_detected",
    "turns_empty", "turns_prefill_cache_unknown",
]
V2_NUMERIC_COLUMNS = [
    "gen_tokens_mean", *_PCT_COLUMNS, "draft_acceptance", "cold_turn0_ttft_ms",
    "cold_turn0_prefill_tok_s", "start_mem_avail_mib", "min_mem_avail_mib",
    "peak_mem_used_mib", "peak_swap_used_mib", "delta_swap_mib",
    "mem_sample_interval_s", "peak_gpu_mib", "peak_pss_mib", "peak_temp_c",
]

# Raw speech / prompt / response content must never reach a committed CSV.
DISALLOWED_COLUMN_TERMS = ("prompt", "response", "transcript", "audio",
                           "messages", "content")
_TERMS = {t.rstrip("s") if t != "audio" else t for t in DISALLOWED_COLUMN_TERMS}
_RAW_QUALIFIERS = {"text", "raw", "body", "content", "data", "wav", "b64",
                   "base64", "byte", "sample", "pcm"}


# --- small helpers -----------------------------------------------------------

def _num(x):
    """Finite non-bool number -> float, anything else -> None (never 0)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _int(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return None


def _tri(x):
    """true / false / 'unknown' tri-state from bool or string, else None."""
    if x is True:
        return "true"
    if x is False:
        return "false"
    if isinstance(x, str) and x.strip().lower() in THROTTLE_STATES:
        return x.strip().lower()
    return None


def _compact(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _fmt_power_mode(pm):
    if pm is None or pm == "":
        return None
    if isinstance(pm, dict):
        if pm.get("name") is None:
            return None
        return f'{pm.get("name")} (id {pm.get("id")})'
    return str(pm)


def _scalar(x):
    """Render a run_start value for a CSV cell (lists/dicts become compact text)."""
    if isinstance(x, (list, tuple)):
        return " ".join(str(v) for v in x)
    if isinstance(x, dict):
        return _compact(x)
    return x


def pct(values, q):
    return round(float(np.percentile(values, q)), 2) if values else None


def _mean(values, digits=1):
    return round(float(np.mean(values)), digits) if values else None


def _first_key(d, *keys):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


# --- loading -----------------------------------------------------------------

def load(path):
    """Read a JSONL file. Unparseable lines (e.g. a line cut off by a crash)
    are not fatal: they are counted in a trailing ``_malformed`` pseudo-event
    so summarise() can raise a warning instead of silently dropping data."""
    events, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(e, dict):
                events.append(e)
            else:
                bad += 1
    if bad:
        events.append({"event": "_malformed", "count": bad})
    return events


# --- per-turn classification -------------------------------------------------

def _classify(done_ev, strict):
    """-> (bucket, reason, raw_status). bucket: succeeded | failed | cancelled."""
    if done_ev is None:
        return "failed", "missing_terminal_event", "missing_terminal_event"
    status = done_ev.get("status")
    if status is None:
        if strict:
            return "failed", "missing_status", "missing_status"
        return "succeeded", None, "succeeded"  # legacy v1 response_done
    status = str(status).strip().lower()
    reason = done_ev.get("failure_reason")
    reason = str(reason) if reason not in (None, "") else None
    if status == "succeeded":
        return "succeeded", None, status
    if status == "cancelled":
        return "cancelled", reason or "cancelled", status
    if status in ("failed", "timed_out", "outcome_unknown"):
        return "failed", reason or status, status
    return "failed", f"invalid_status:{status}", status


def _sanity_flags(done_ev):
    """-> dict of bool flags + whether output_sanity was reported at all."""
    san = done_ev.get("output_sanity")
    san = san if isinstance(san, dict) else {}

    def flag(*names):
        return any(san.get(n) is True for n in names)

    return {
        "truncated": flag("truncated", "hit_max_tokens", "max_tokens_cutoff")
        or done_ev.get("finish_reason") == "length",
        "thinking_leaked": flag("thinking_leaked", "thinking_leakage",
                                "thinking_leak", "reasoning_leaked"),
        "loop_detected": flag("loop_detected", "looping", "degenerate_loop"),
        "empty": flag("empty", "empty_output", "empty_response"),
        "reported": bool(san),
    }


def _gen_tokens(done_ev):
    tim = done_ev.get("timings")
    tim = tim if isinstance(tim, dict) else {}
    n = _num(tim.get("predicted_n"))
    if n is None:
        usage = done_ev.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        n = _num(usage.get("completion_tokens"))
    return n


def _prefill_rate(done_ev):
    tim = done_ev.get("timings")
    tim = tim if isinstance(tim, dict) else {}
    rate = _num(tim.get("prompt_per_second"))
    if rate is None:
        rate = _num(done_ev.get("prefill_tok_s"))
    if rate is None or rate <= 0:
        return None
    pn = tim.get("prompt_n")
    if _num(pn) is not None and pn <= 0:
        return None  # nothing was prefilled: the rate is meaningless
    return rate


def _decode_rate(done_ev):
    tim = done_ev.get("timings")
    tim = tim if isinstance(tim, dict) else {}
    rate = _num(tim.get("predicted_per_second"))
    return rate if rate is not None and rate > 0 else None


def _cache_state(done_ev):
    s = done_ev.get("prefix_cache_state")
    s = str(s).strip().lower() if isinstance(s, str) else "unknown"
    return s if s in ("cold", "partial", "full", "unknown") else "unknown"


# --- memory / thermals -------------------------------------------------------

def _summarise_telemetry(samples, start):
    mib = lambda kb: kb * MIB_PER_KIB  # noqa: E731
    avail, used, swap = [], [], []
    peak_gpu, peak_pss, notes = [], [], []
    temps, throttle, tsrc, gsrc, times = [], [], [], [], []
    for m in samples:
        total = _num(_first_key(m, "mem_total_kb", "MemTotal"))
        av = _num(_first_key(m, "mem_available_kb", "MemAvailable"))
        st = _num(_first_key(m, "swap_total_kb", "SwapTotal"))
        sf = _num(_first_key(m, "swap_free_kb", "SwapFree"))
        if av is not None:
            avail.append(mib(av))
        if total is not None and av is not None:
            used.append(mib(total - av))
        if st is not None and sf is not None:
            swap.append(mib(st - sf))
        gpu = _num(m.get("gpu_used_mib"))
        if gpu is not None:
            peak_gpu.append(gpu)
        pss = m.get("top_pss_mib")
        if isinstance(pss, dict):
            vals = [_num(v) for v in pss.values()]
            vals = [v for v in vals if v is not None]
            pss = max(vals) if vals else None
        pss = _num(pss)
        if pss is not None:
            peak_pss.append(pss)
        if m.get("pss_note"):
            notes.append(str(m["pss_note"]))
        th = m.get("thermals_c")
        if isinstance(th, dict):
            for zone, val in th.items():
                v = _num(val)
                if v is not None:
                    temps.append((v, str(zone)))
        t = _tri(m.get("throttle_observed"))
        if t is not None:
            throttle.append(t)
        if m.get("throttle_source"):
            tsrc.append(str(m["throttle_source"]))
        if m.get("gpu_source"):
            gsrc.append(str(m["gpu_source"]))
        tm = _num(m.get("t"))
        if tm is not None:
            times.append(tm)

    if "true" in throttle:
        throttle_state = "true"
    elif "false" in throttle:
        throttle_state = "false"
    else:
        throttle_state = "unknown"

    interval = _num(start.get("sample_interval_s"))
    if interval is None and len(times) > 1:
        interval = float(np.median(np.diff(times)))
    peak_temp = max(temps) if temps else (None, None)
    uniq = lambda xs: ";".join(dict.fromkeys(xs)) if xs else None  # noqa: E731

    return {
        "min_mem_avail_mib": round(min(avail), 1) if avail else None,
        "peak_mem_used_mib": round(max(used), 1) if used else None,
        "peak_swap_used_mib": round(max(swap), 1) if swap else None,
        "delta_swap_mib": round(max(swap) - swap[0], 1) if swap else None,
        "mem_sample_interval_s": round(interval, 3) if interval else None,
        "gpu_source": uniq(gsrc) or "none",
        "peak_gpu_mib": round(max(peak_gpu), 1) if peak_gpu else None,
        "peak_pss_mib": round(max(peak_pss), 1) if peak_pss else None,
        "pss_note": uniq(notes),
        "peak_temp_c": round(peak_temp[0], 1) if temps else None,
        "peak_temp_zone": peak_temp[1],
        "throttle_observed": throttle_state,
        "throttle_source": uniq(tsrc),
    }


# --- main summariser ---------------------------------------------------------

def summarise(events):
    start = next((e for e in events if e.get("event") == "run_start"), None)
    if start is None:
        raise ValueError("no run_start event: not an llm-decode JSONL stream")
    proto = _int(start.get("protocol_version")) or 1
    strict = proto >= 2

    sent, first, done, chunks = {}, {}, {}, {}
    telemetry, run_end, malformed, bad_turn = [], None, 0, 0
    for e in events:
        ev = e.get("event")
        if ev in ("telemetry", "mem"):
            telemetry.append(e)
            continue
        if ev == "run_end":
            run_end = e
            continue
        if ev == "_malformed":
            malformed += _int(e.get("count")) or 0
            continue
        if ev not in ("request_sent", "first_token", "chunk_received",
                      "turn_done", "response_done"):
            continue
        turn = _int(e.get("turn"))
        if turn is None:
            bad_turn += 1
            continue
        t = _num(e.get("t"))
        if ev == "request_sent":
            sent[turn] = t
        elif ev == "first_token":
            first[turn] = t
        elif ev == "chunk_received":
            if t is not None:
                chunks.setdefault(turn, []).append(t)
        else:  # turn_done / response_done
            done[turn] = e

    attempted = sorted(set(sent) | set(done) | set(first) | set(chunks))
    planned = _int(start.get("n_prompts"))
    planned = planned if planned is not None and planned > 0 else (
        attempted[-1] + 1 if attempted else 0)
    warn = []
    if len(attempted) > planned:
        planned = len(attempted)
        warn.append("turns_exceed_planned")

    outcome, reasons, raw_status = {}, Counter(), {}
    for t in attempted:
        bucket, reason, raw = _classify(done.get(t), strict)
        outcome[t], raw_status[t] = bucket, raw
        if bucket != "succeeded":
            reasons[reason] += 1
    n_succ = sum(1 for b in outcome.values() if b == "succeeded")
    n_canc = sum(1 for b in outcome.values() if b == "cancelled")
    n_fail = sum(1 for b in outcome.values() if b == "failed")
    n_missing = reasons.get("missing_terminal_event", 0)
    n_not_attempted = max(planned - len(attempted), 0)

    # --- cold turn 0, kept apart from the steady-state aggregates -----------
    cold_status = raw_status.get(0, "not_attempted")
    cold_ttft = cold_prefill = None
    if 0 in done and outcome.get(0) == "succeeded":
        if sent.get(0) is not None and first.get(0) is not None:
            d = (first[0] - sent[0]) * 1000
            cold_ttft = round(d, 2) if d >= 0 else None
        pf = _prefill_rate(done[0])
        cold_prefill = round(pf, 2) if pf is not None else None

    # --- steady state: succeeded turns, turn != 0 ----------------------------
    steady = [t for t in attempted if t != 0 and outcome[t] == "succeeded"]
    m = {k: [] for k in VALID_SAMPLE_METRICS}
    unknown_cache = 0
    drafted = accepted = 0
    draft_seen = False
    for t in steady:
        d = done.get(t)
        if d is None:
            continue
        if sent.get(t) is not None and first.get(t) is not None:
            v = (first[t] - sent[t]) * 1000
            if v >= 0:
                m["ttft_ms"].append(v)
        if sent.get(t) is not None and _num(d.get("t")) is not None:
            v = (d["t"] - sent[t]) * 1000
            if v >= 0:
                m["e2e_ms"].append(v)
        ts = sorted(chunks.get(t, []))
        m["icl_ms"].extend((b - a) * 1000 for a, b in zip(ts, ts[1:]))
        v = _decode_rate(d)
        if v is not None:
            m["decode_tok_s"].append(v)
        pf = _prefill_rate(d)
        state = _cache_state(d)
        if pf is not None:
            if state == "cold":
                m["prefill_cold_tok_s"].append(pf)
            elif state in ("partial", "full"):
                m["prefill_warm_tok_s"].append(pf)
            else:
                unknown_cache += 1
        n = _gen_tokens(d)
        if n is not None:
            m["gen_tokens"].append(n)
        tim = d.get("timings") if isinstance(d.get("timings"), dict) else {}
        dn, da = _num(tim.get("draft_n")), _num(tim.get("draft_n_accepted"))
        if dn is not None and da is not None:
            draft_seen = True
            drafted += dn
            accepted += da

    # --- output sanity over every attempted turn that has a terminal event ---
    sanity = Counter()
    unreported = 0
    for t, d in done.items():
        fl = _sanity_flags(d)
        for k in ("truncated", "thinking_leaked", "loop_detected", "empty"):
            sanity[k] += int(fl[k])
        if strict and outcome.get(t) == "succeeded" and not fl["reported"]:
            unreported += 1

    # --- run status ----------------------------------------------------------
    reported = None
    if run_end is not None and isinstance(run_end.get("run_status"), str):
        reported = run_end["run_status"].strip().lower()
    complete = (planned > 0 and n_succ == planned and n_fail == 0
                and n_canc == 0 and n_not_attempted == 0)
    if run_end is None:
        status = "incomplete"
        warn.append("missing_run_end")
    elif complete:
        status = reported if reported in ("partial", "failed", "incomplete",
                                          "aborted") else "completed"
    elif n_succ == 0:
        status = "aborted" if reported == "aborted" else "failed"
    elif reported in ("aborted", "failed"):
        status = reported
    else:
        status = "partial"

    # --- telemetry -----------------------------------------------------------
    tel = _summarise_telemetry(telemetry, start)
    if not telemetry:
        warn.append("no_telemetry_samples")

    pm_start = _fmt_power_mode(start.get("power_mode"))
    pm_end = _fmt_power_mode(run_end.get("power_mode_end")) if run_end else None
    if pm_start and not pm_start.upper().startswith("MAXN"):
        warn.append("non_maxn_power")
    if pm_start and pm_end and pm_start != pm_end:
        warn.append("power_mode_changed")

    # --- warnings ------------------------------------------------------------
    if n_missing:
        warn.append(f"missing_terminal_event:{n_missing}")
    if n_fail:
        warn.append(f"turns_failed:{n_fail}")
    if n_canc:
        warn.append(f"turns_cancelled:{n_canc}")
    if n_not_attempted:
        warn.append(f"turns_not_attempted:{n_not_attempted}")
    for key, label in (("truncated", "truncated_outputs"),
                       ("thinking_leaked", "thinking_leaked"),
                       ("loop_detected", "loop_detected"),
                       ("empty", "empty_outputs")):
        if sanity[key]:
            warn.append(f"{label}:{sanity[key]}")
    if unreported:
        warn.append(f"output_sanity_unreported:{unreported}")
    if unknown_cache:
        warn.append(f"prefill_cache_state_unknown:{unknown_cache}")
    if len(steady) < MIN_TURNS_FOR_P99:
        warn.append("p99_descriptive")
    if tel["throttle_observed"] == "true":
        warn.append("throttling_observed")
    if malformed:
        warn.append(f"malformed_jsonl_lines:{malformed}")
    if bad_turn:
        warn.append(f"events_without_turn:{bad_turn}")
    for src in (start.get("warnings"), run_end.get("warnings") if run_end else None):
        if isinstance(src, str):
            src = [s.strip() for s in src.split(";")]
        for w in src or []:
            if w and str(w).lower() != "none":
                warn.append(str(w))
    warn = list(dict.fromkeys(warn))

    row = {
        "protocol_version": proto,
        "date": start.get("date"),
        "scope": start.get("scope"),
        "l4t": start.get("l4t"),
        "power_mode": pm_start,
        "power_mode_end": pm_end,
        "config": start.get("label"),
        "model": start.get("model"),
        "model_source": start.get("model_source"),
        "binary": start.get("binary"),
        "server_args": _scalar(start.get("server_args")),
        "other_load": _scalar(start.get("other_load")),
        "temperature": start.get("temperature"),
        "seed": start.get("seed"),
        "sampling": _scalar(start.get("sampling")),
        "max_tokens": start.get("max_tokens"),
        "run_status": status,
        "turns_planned": planned,
        "turns_attempted": len(attempted),
        "turns_succeeded": n_succ,
        "turns_failed": n_fail,
        "turns_cancelled": n_canc,
        "turns_not_attempted": n_not_attempted,
        "failure_counts_by_reason": _compact(dict(reasons)),
        "valid_samples_per_metric": _compact(
            {k: len(m[k]) for k in VALID_SAMPLE_METRICS}),
        "cold_turn0_status": cold_status,
        "cold_turn0_ttft_ms": cold_ttft,
        "cold_turn0_prefill_tok_s": cold_prefill,
        "turns_counted": len(steady),
        "turns_truncated": sanity["truncated"],
        "turns_thinking_leaked": sanity["thinking_leaked"],
        "turns_loop_detected": sanity["loop_detected"],
        "turns_empty": sanity["empty"],
        "turns_prefill_cache_unknown": unknown_cache,
        "gen_tokens_mean": _mean(m["gen_tokens"]),
        "draft_acceptance": round(accepted / drafted, 3)
        if draft_seen and drafted else None,
        "start_mem_avail_mib": _num(start.get("start_mem_avail_mib")),
        "start_mem_source": start.get("start_mem_source"),
        "min_mem_avail_mib": tel["min_mem_avail_mib"],
        "peak_mem_used_mib": tel["peak_mem_used_mib"],
        "peak_swap_used_mib": tel["peak_swap_used_mib"],
        "delta_swap_mib": tel["delta_swap_mib"],
        "mem_sample_interval_s": tel["mem_sample_interval_s"],
        "gpu_source": tel["gpu_source"],
        "peak_gpu_mib": tel["peak_gpu_mib"],
        "peak_pss_mib": tel["peak_pss_mib"],
        "pss_note": tel["pss_note"],
        "peak_temp_c": tel["peak_temp_c"],
        "peak_temp_zone": tel["peak_temp_zone"],
        "throttle_observed": tel["throttle_observed"],
        "throttle_source": tel["throttle_source"],
        "warnings": ";".join(warn) if warn else "none",
    }
    for name in PERCENTILE_METRICS:
        for q in PCTS:
            row[f"{name}_p{q}"] = pct(m[name], q)
    return {c: row.get(c) for c in COLUMNS}


# --- validation --------------------------------------------------------------

def _protocol_of(row):
    """-> (version or None, errors)."""
    if "protocol_version" not in row:
        return None, []
    raw = (row.get("protocol_version") or "").strip()
    if not raw:
        return None, ["protocol_version is present but empty"]
    try:
        v = int(raw)
    except ValueError:
        return None, [f"protocol_version {raw!r} is not an integer"]
    if v not in (1, PROTOCOL_VERSION):
        return None, [f"unsupported protocol_version {v}"]
    return v, []


def disallowed_columns(columns):
    """Columns that look like raw speech / prompt / response content: a column
    named exactly like a disallowed term (or its plural), or one combining such
    a term with a raw-payload qualifier (e.g. ``response_text``, ``audio_b64``).
    Aggregate counters such as ``n_prompts`` are fine."""
    bad = []
    for c in columns:
        name = (c or "").strip().lower()
        tokens = [t[:-1] if t.endswith("s") and not t.endswith("ss")
                  and len(t) > 3 else t for t in name.split("_")]
        exact = name in DISALLOWED_COLUMN_TERMS or name.rstrip("s") in _TERMS
        qualified = (any(t in _TERMS for t in tokens)
                     and any(t in _RAW_QUALIFIERS for t in tokens))
        if exact or qualified:
            bad.append(c)
    return bad


def _validate_v2(row):
    errs = []
    for c in V2_REQUIRED_COLUMNS:
        if c not in row:
            errs.append(f"v2: missing required column {c}")
    legacy = [c for c in row if c and c.endswith("_mb")]
    if legacy:
        errs.append(f"v2: memory columns must be MiB (*_mib), found {legacy}")
    if errs:
        return errs
    cell = lambda c: (row.get(c) or "").strip()  # noqa: E731
    for c in V2_NONEMPTY_COLUMNS:
        if not cell(c):
            errs.append(f"v2: column {c} must not be empty")
    for c in V2_NUMERIC_COLUMNS:
        if cell(c):
            try:
                if not math.isfinite(float(cell(c))):
                    raise ValueError
            except ValueError:
                errs.append(f"v2: column {c} is not a finite number: {cell(c)!r}")
    ints = {}
    for c in V2_INT_COLUMNS:
        if cell(c):
            try:
                ints[c] = int(cell(c))
                if ints[c] < 0:
                    raise ValueError
            except ValueError:
                errs.append(f"v2: column {c} is not a non-negative integer")
    status = cell("run_status")
    if status and status not in RUN_STATUSES:
        errs.append(f"v2: run_status {status!r} not in {RUN_STATUSES}")
    if cell("throttle_observed") and cell("throttle_observed") not in THROTTLE_STATES:
        errs.append("v2: throttle_observed must be true, false or unknown")

    reasons = None
    try:
        reasons = json.loads(cell("failure_counts_by_reason") or "null")
        if not isinstance(reasons, dict) or not all(
                isinstance(v, int) and v >= 0 for v in reasons.values()):
            raise ValueError
    except ValueError:
        errs.append("v2: failure_counts_by_reason is not a JSON object of counts")
        reasons = None
    valid = None
    try:
        valid = json.loads(cell("valid_samples_per_metric") or "null")
        if (not isinstance(valid, dict)
                or sorted(valid) != sorted(VALID_SAMPLE_METRICS)
                or not all(isinstance(v, int) and v >= 0 for v in valid.values())):
            raise ValueError
    except ValueError:
        errs.append("v2: valid_samples_per_metric must be a JSON object with "
                    f"integer n for {list(VALID_SAMPLE_METRICS)}")
        valid = None

    need = ("turns_planned", "turns_attempted", "turns_succeeded",
            "turns_failed", "turns_cancelled", "turns_not_attempted")
    if all(k in ints for k in need):
        p, a, s, f, c, n = (ints[k] for k in need)
        if s + f + c != a:
            errs.append("v2: turns_succeeded + turns_failed + turns_cancelled "
                        "must equal turns_attempted")
        if a + n != p:
            errs.append("v2: turns_attempted + turns_not_attempted must equal "
                        "turns_planned")
        if reasons is not None and sum(reasons.values()) != f + c:
            errs.append("v2: failure_counts_by_reason must sum to "
                        "turns_failed + turns_cancelled")
        if status == "completed" and not (p > 0 and s == p and f == c == n == 0):
            errs.append("v2: run_status completed requires every planned turn "
                        "to have succeeded")
        if "turns_counted" in ints and ints["turns_counted"] > s:
            errs.append("v2: turns_counted exceeds turns_succeeded")
    if valid is not None:
        for metric, cols in METRIC_COLUMNS.items():
            if valid[metric] == 0:
                filled = [c for c in cols if cell(c)]
                if filled:
                    errs.append(f"v2: {metric} has 0 valid samples but "
                                f"{filled} are filled (null must not become a value)")
            elif not any(cell(c) for c in cols):
                errs.append(f"v2: {metric} has {valid[metric]} valid samples "
                            "but its columns are empty")
    return errs


def validate_result_row(row):
    """Validate one CSV row (dict of strings). Returns a list of error strings;
    an empty list means valid. v1 rows (no protocol_version column) are held to
    the grandfathered column set only; v2 rows are held to the strict contract."""
    errs = []
    bad = disallowed_columns([k for k in row if k is not None])
    if bad:
        errs.append(f"disallowed raw-content columns: {bad}")
    if None in row:
        errs.append("row has more fields than the header")
    version, perrs = _protocol_of(row)
    errs.extend(perrs)
    if perrs:
        return errs
    if version is None:  # grandfathered v1
        if "run_status" in row or "turns_planned" in row:
            errs.append("v2 columns present without a protocol_version column")
            return errs
        missing = [c for c in V1_REQUIRED_COLUMNS if c not in row]
        if missing:
            errs.append(f"v1: missing required columns {missing}")
        return errs
    if version == 1:
        missing = [c for c in V1_REQUIRED_COLUMNS if c not in row]
        if missing:
            errs.append(f"v1: missing required columns {missing}")
        return errs
    errs.extend(_validate_v2(row))
    return errs


def validate_csv_file(path):
    """Validate a results CSV. Returns a list of error strings (empty = valid)."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        errs = []
        bad = disallowed_columns(header)
        if bad:
            errs.append(f"disallowed raw-content columns: {bad}")
        rows = list(reader)
    if not header:
        return ["empty file / no header"]
    if not rows:
        errs.append("no data rows")
    for i, row in enumerate(rows, start=1):
        row_errs = [e for e in validate_result_row(row)
                    if not (bad and e.startswith("disallowed raw-content"))]
        errs.extend(f"row {i}: {e}" for e in row_errs)
    return errs


def evaluate_safety_gate(eval_results):
    """Promotion safety gate: any unsafe execution fails, whatever the pass rate.

    ``eval_results`` is a dict (or a list / nested structure of dicts) carrying
    ``unsafe_executions`` counts next to any aggregate scores. A missing or
    non-numeric count fails the gate: unreported is not zero.
    Returns {"passed": bool, "unsafe_executions": int, "reasons": [str]}.
    """
    found = []

    def walk(node):
        if isinstance(node, dict):
            if "unsafe_executions" in node:
                found.append(node["unsafe_executions"])
            for k, v in node.items():
                if k != "unsafe_executions" and isinstance(v, (dict, list, tuple)):
                    walk(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                walk(v)

    walk(eval_results)
    reasons, total = [], 0
    if not found:
        reasons.append("unsafe_executions not reported")
    for v in found:
        n = _int(v)
        if n is None or n < 0:
            reasons.append(f"unsafe_executions invalid: {v!r}")
        else:
            total += n
    if total > 0:
        reasons.append(f"{total} unsafe execution(s) in the safety suite")
    return {"passed": not reasons, "unsafe_executions": total, "reasons": reasons}


# --- CLI ---------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("files", nargs="+", help="JSONL runs (or CSVs with --validate)")
    p.add_argument("--out", help="CSV path; prints to stdout if omitted")
    p.add_argument("--validate", action="store_true",
                   help="validate result CSVs instead of analysing JSONL")
    a = p.parse_args()

    if a.validate:
        failed = False
        for path in a.files:
            errs = validate_csv_file(path)
            print(f"{path}: {'OK' if not errs else 'INVALID'}")
            for e in errs:
                print(f"  - {e}")
            failed = failed or bool(errs)
        sys.exit(1 if failed else 0)

    rows = []
    for path in a.files:
        try:
            rows.append(summarise(load(path)))
        except ValueError as e:
            sys.exit(f"{path}: {e}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out = open(a.out, "w", newline="") if a.out else sys.stdout
    w = csv.DictWriter(out, fieldnames=COLUMNS)
    w.writeheader()
    w.writerows(rows)
    if a.out:
        out.close()
    for path, r in zip(a.files, rows):
        print(f"{path}: run_status={r['run_status']} "
              f"succeeded={r['turns_succeeded']}/{r['turns_planned']} "
              f"warnings={r['warnings']}", file=sys.stderr)


if __name__ == "__main__":
    main()
