#!/usr/bin/env python3
"""Analyze protocol-v2 LFM3 runs. No reply hashes or text in the CSV.

Pure Python 3 standard library only. Produces the same 80-column protocol-v2
CSV schema as ``analyze_dflash2.py`` and the published Nanbeige4.3 DFlash2
results, for both undrafted quant screens and speculative-drafter A/B/A runs.

Inputs per row:
  * ``run.jsonl`` from ``lfm3_decode.py`` (required)
  * ``run.log`` beside it (server log; used to count draft verifications)
  * ``mem_trace.csv`` / ``watchdog.json`` (same directory or sibling
    ``wd-<run-dir>``; used as a memory fallback and for watchdog status
    warnings)

Usage:
  python3 analyze_lfm3.py run-a/run.jsonl run-b/run.jsonl \\
    --model-source 'label=LiquidAI/LFM3-1.7B-GGUF@<revision>' \\
    --reference run-b/run.jsonl --out ../results/YYYY-MM-DD-llm-decode-x.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

PCTS = (50, 90, 99)
METRIC_NAMES = (
    "ttft_ms", "e2e_ms", "decode_tok_s", "icl_ms", "gen_tokens",
    "prefill_partial_tok_s", "prefill_cold_tok_s", "prefill_full_tok_s",
    "prefill_unknown_tok_s",
)
BASE_COLUMNS = [
    "protocol_version", "scope", "date", "l4t", "model", "model_source",
    "binary", "server_args", "other_load", "config", "sampling", "power_mode",
    "power_mode_end", "thermal_and_clocks", "sample_interval_s",
    "throttle_observed", "throttle_source", "start_mem_avail_mib",
    "min_mem_avail_mib", "peak_mem_used_mib", "peak_swap_mib",
    "incremental_swap_mib", "peak_pss_mib", "pss_reason", "gpu_source",
    "gpu_mib", "run_status", "turns_planned", "turns_attempted",
    "turns_succeeded", "turns_failed", "turns_cancelled",
    "turns_not_attempted", "failure_counts_by_reason", "turns_counted",
    "valid_samples_per_metric", "startup_ms", "cold_cache", "cold_ttft_ms",
    "cold_e2e_ms", "cold_decode_tok_s", "cold_prefill_tok_s", "cache_counts",
    "draft_tokens", "accepted_tokens", "draft_acceptance",
    "tokens_per_verification", "greedy_matches", "greedy_compared",
    "fact_markers_passed", "fact_markers_checked", "retrieval_tokens_exact",
    "warnings",
]
COLUMNS = BASE_COLUMNS + [
    f"{name}_p{q}" for name in METRIC_NAMES for q in PCTS
]

DRAFT_STATS_RE = re.compile(
    r"statistics\s+\S+:\s+#calls\(b,g,a\)\s*=\s*(\d+)\s+(\d+)\s+(\d+),"
    r"\s+#gen drafts\s*=\s*(\d+),\s+#acc drafts\s*=\s*(\d+),"
    r"\s+#gen tokens\s*=\s*(\d+),\s+#acc tokens\s*=\s*(\d+)")
N_MAX_RE = re.compile(r"--spec-draft-n-max(?:=|\s+)(\d+)")


def compact(values):
    return json.dumps(values, separators=(",", ":"), sort_keys=True)


def load(path):
    with open(path, encoding="utf-8", errors="replace") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def pct(values, q):
    """NIST type-7 percentile, matching numpy.percentile(..., method='linear')."""
    if not values:
        return None
    vals = sorted(float(v) for v in values)
    if len(vals) == 1:
        return round(vals[0], 2)
    k = (len(vals) - 1) * (q / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(vals[int(k)], 2)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 2)


def cache(timing):
    n = timing.get("cache_n")
    if n is None:
        return "unknown"
    if n == 0:
        return "cold"
    return "full" if timing.get("prompt_n") == 0 else "partial"


def mode(power):
    if not power:
        return None
    return f'{power.get("name")} (id {power.get("id")})'


def load_reference(path):
    """Map turn -> {digest, prompt_sha256} from a run JSONL."""
    records = {}
    for event in load(path):
        if event.get("event") != "terminal":
            continue
        turn = event.get("turn")
        digest = event.get("reply_sha256") or event.get("digest")
        if turn is None or not digest:
            continue
        records[int(turn)] = {
            "digest": digest,
            "prompt_sha256": event.get("prompt_sha256"),
        }
    return records


def parse_draft_steps(log_text, turn_count):
    """Return cumulative draft-verification steps per turn from the server log.

    llama.cpp's per-turn ``common_specu: statistics ...`` lines are cumulative;
    the difference between consecutive ``#gen drafts`` values is the number of
    draft verification steps in that turn. Returns a list of length
    ``turn_count`` or None when the log does not have one usable line per turn.
    """
    if not log_text or turn_count <= 0:
        return None
    counts = [int(m.group(4)) for m in DRAFT_STATS_RE.finditer(log_text)]
    if len(counts) < turn_count:
        return None
    counts = counts[:turn_count]
    steps = []
    previous = 0
    for value in counts:
        delta = value - previous
        if delta < 0:
            return None
        steps.append(delta)
        previous = value
    return steps


def parse_n_max(server_args):
    if not server_args:
        return None
    match = N_MAX_RE.search(str(server_args))
    return int(match.group(1)) if match else None


def load_watchdog(path):
    if path is None or not Path(path).is_file():
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_mem_trace(path):
    """Read a watchdog ``mem_trace.csv`` into run-JSONL-style mem events."""
    if path is None or not Path(path).is_file():
        return []
    events = []
    with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return []
        required = {"mem_total_mib", "mem_avail_mib",
                    "swap_total_mib", "swap_free_mib"}
        if not required.issubset(reader.fieldnames):
            return []
        for row in reader:
            try:
                events.append({
                    "t": float(row.get("ts_monotonic") or 0.0),
                    "MemTotal": float(row["mem_total_mib"]) * 1024.0,
                    "MemAvailable": float(row["mem_avail_mib"]) * 1024.0,
                    "SwapTotal": float(row["swap_total_mib"]) * 1024.0,
                    "SwapFree": float(row["swap_free_mib"]) * 1024.0,
                    "mode": (row.get("power_mode") or "").strip(),
                    "sensors": {},
                })
            except (TypeError, ValueError):
                continue
    return events


def find_watchdog_files(run_path, watchdog_dir=None):
    """Locate watchdog.json / mem_trace.csv for a run JSONL."""
    run_path = Path(run_path)
    candidates = []
    if watchdog_dir:
        candidates.append(Path(watchdog_dir))
    candidates.append(run_path.parent)
    candidates.append(run_path.parent.parent / f"wd-{run_path.parent.name}")
    for directory in candidates:
        watchdog = directory / "watchdog.json"
        mem_trace = directory / "mem_trace.csv"
        if watchdog.is_file() or mem_trace.is_file():
            return (watchdog if watchdog.is_file() else None,
                    mem_trace if mem_trace.is_file() else None)
    return None, None


def _watchdog_warnings(watchdog):
    warnings = []
    if not watchdog:
        return warnings
    exit_code = watchdog.get("exit_code")
    if exit_code not in (None, 0):
        warnings.append(f"watchdog_exit_{exit_code}")
    child_rc = watchdog.get("child_rc")
    if child_rc not in (None, 0) and child_rc != exit_code:
        warnings.append(f"watchdog_child_rc_{child_rc}")
    if watchdog.get("docker_oom_killed") is True:
        warnings.append("docker_oom_kill")
    if watchdog.get("preflight_error"):
        warnings.append("watchdog_preflight_error")
    if watchdog.get("dirty_reasons"):
        warnings.append("watchdog_dirty")
    return warnings


def summarise(events, reference=None, *, log_path=None, watchdog_path=None,
               mem_trace_path=None, model_source=None):
    reference = reference or {}
    start = next(e for e in events if e.get("event") == "run_start")
    by = defaultdict(list)
    for event in events:
        by[event.get("event")].append(event.copy())
    times = {name: {e["turn"]: e["t"] for e in by[name] if "turn" in e}
             for name in ("request_sent", "first_token")}
    done = {e["turn"]: e for e in by["response_done"] if "turn" in e}
    terminal = {e["turn"]: e for e in by["terminal"] if "turn" in e}

    def turn_timings(turn):
        timings = (done.get(turn) or {}).get("timings")
        if not timings:
            timings = (terminal.get(turn) or {}).get("timings")
        return timings or {}

    planned = int(start["n_prompts"])
    attempted = set(times["request_sent"])
    counts = Counter(e.get("status") for i, e in terminal.items() if i in attempted)
    missing = attempted - terminal.keys()
    failed = (counts["failed"] + counts["timed_out"] + counts["outcome_unknown"]
              + len(missing))
    reasons = Counter(r for i, e in terminal.items() if i in attempted
                       for r in (e.get("reasons") or []))
    if missing:
        reasons["outcome_unknown"] = len(missing)
    valid = sorted(i for i in attempted
                    if i in terminal and terminal[i].get("status") == "succeeded")
    warm = [i for i in valid if i != 0]

    watchdog = load_watchdog(watchdog_path)
    warn = set()
    end = by["run_end"][-1] if by["run_end"] else {}
    warn.update(str(w) for w in (end.get("warnings") or []))
    warn.update(reasons)
    warn.update(_watchdog_warnings(watchdog))
    for event in by["abort"]:
        if event.get("reason"):
            warn.add(str(event["reason"]))
    if not end:
        warn.add("incomplete_log")

    mem = by["mem"]
    if mem_trace_path:
        trace_events = load_mem_trace(mem_trace_path)
        if trace_events:
            if any(m.get("mode") not in (None, "", "pmode:0002")
                   for m in trace_events):
                warn.add("power_mode_drift")
            if not mem:
                mem = trace_events
                warn.add("mem_from_mem_trace")
    if not mem and watchdog:
        if (watchdog.get("peak_used_mib") is not None
                or watchdog.get("min_mem_avail_mib") is not None):
            warn.add("mem_from_watchdog")
    if mem and any(m.get("mode") != "pmode:0002" for m in mem):
        warn.add("power_mode_drift")

    sensors = defaultdict(list)
    for m in mem:
        for k, v in (m.get("sensors") or {}).items():
            if v is not None and str(v).lstrip("-").isdigit():
                sensors[k].append(int(v))
    clocks = {k: [min(v), max(v), v[-1]] for k, v in sensors.items()}
    gpu_load = sensors.get("gpu_load") or []
    if not gpu_load or not max(gpu_load):
        warn.add("gpu_activity_unverified")
    oc = any(k.endswith("_event_cnt") and max(v) != min(v)
             for k, v in sensors.items())
    if oc:
        warn.add("overcurrent_counter_changed")
    if by["abort"] and by["workload_end"] and not any(
            str(e.get("reason", "")).startswith("cleanup_")
            for e in by["abort"]):
        warn.add("check_teardown_log")

    swap = [(m["SwapTotal"] - m["SwapFree"]) / 1024 for m in mem]
    avail = [m["MemAvailable"] / 1024 for m in mem]
    pss = [m["Pss"] / 1024 for m in mem if "Pss" in m]
    gpu = [m["driver_kib"] / 1024 for m in mem if "driver_kib" in m]

    cold = done.get(0, {})
    cold_tim = cold.get("timings") or {}

    def latency(i, finish):
        if finish is not None and i in attempted:
            return round((finish - times["request_sent"][i]) * 1000, 4)

    metrics = {name: [] for name in METRIC_NAMES}
    chunks = defaultdict(list)
    for event in by["chunk"]:
        if "turn" in event:
            chunks[event["turn"]].append(event["t"])
    drafted = accepted = 0
    cache_states = Counter()
    for i in warm:
        t = done[i]["timings"] or turn_timings(i)
        state = cache(t)
        cache_states[state] += 1
        metrics["ttft_ms"].append(latency(i, times["first_token"].get(i)))
        metrics["e2e_ms"].append(latency(i, done[i]["t"]))
        metrics["decode_tok_s"].append(t.get("predicted_per_second"))
        metrics["gen_tokens"].append(t.get("predicted_n"))
        if t.get("prompt_n", 0) > 0:
            metrics[f"prefill_{state}_tok_s"].append(t.get("prompt_per_second"))
        metrics["icl_ms"].extend((y - x) * 1000
                                  for x, y in zip(chunks[i], chunks[i][1:]))
        if "draft_n" in t and "draft_n_accepted" in t:
            drafted += t["draft_n"] or 0
            accepted += t["draft_n_accepted"] or 0
    if (start.get("spec_type") or start.get("draft_model")) and not drafted:
        warn.add("draft_unverified")
    if len(warm) < 20:
        warn.add("insufficient_samples")
    metrics = {k: [x for x in v if x is not None]
               for k, v in metrics.items()}

    facts = [terminal[i]["fact"] for i in warm
             if terminal[i].get("fact") is not None]
    paired = [i for i in warm
               if i in reference and terminal[i].get("digest")]
    matched = 0
    for i in paired:
        ref = reference[i]
        ref_digest = ref["digest"] if isinstance(ref, dict) else ref
        if terminal[i]["digest"] != ref_digest:
            continue
        ref_prompt = (ref.get("prompt_sha256")
                       if isinstance(ref, dict) else None)
        cur_prompt = terminal[i].get("prompt_sha256")
        if ref_prompt is not None and cur_prompt is not None and (
                ref_prompt != cur_prompt):
            warn.add("prompt_mismatch")
            continue
        matched += 1
    if paired and matched != len(paired):
        warn.add("greedy_mismatch")
    if any(not e.get("exact") for e in by["retrieval"]):
        warn.add("retrieval_miss")

    if 0 in attempted and (0 not in terminal
                            or terminal[0].get("status") != "succeeded"):
        warn.add("cold_turn0_failed")

    # Draft verification steps (warm, successful turns) from the server log.
    steps = None
    if drafted and log_path is not None and Path(log_path).is_file():
        log_text = Path(log_path).read_text(encoding="utf-8", errors="replace")
        per_turn = parse_draft_steps(log_text, planned)
        if per_turn is not None:
            steps = sum(per_turn[i] for i in warm if i < len(per_turn))
    tokens_per_verification = None
    if drafted:
        if steps:
            tokens_per_verification = round(1 + accepted / steps, 3)
        else:
            n_max = parse_n_max(start.get("server_args"))
            if n_max:
                tokens_per_verification = round(1 + n_max * accepted / drafted, 3)
                warn.add("tokens_per_verification_from_n_max")
            else:
                warn.add("tokens_per_verification_unverified")

    if mem:
        start_mem_avail = round(avail[0], 2)
        min_mem_avail = round(min(avail), 2)
        peak_mem_used = round(mem[0]["MemTotal"] / 1024 - min(avail), 2)
        peak_swap = round(max(swap), 2)
        incremental_swap = round(max(swap) - swap[0], 2)
    elif watchdog:
        start_mem_avail = watchdog.get("start_mem_avail_mib")
        min_mem_avail = watchdog.get("min_mem_avail_mib")
        peak_mem_used = watchdog.get("peak_used_mib")
        peak_swap = watchdog.get("peak_swap_used_mib")
        incremental_swap = watchdog.get("max_swap_delta_mib_observed")
    else:
        start_mem_avail = min_mem_avail = None
        peak_mem_used = peak_swap = incremental_swap = None

    run_status = "completed" if (
        len(valid) == planned and end and not by["abort"]
        and not end.get("warnings") and by["workload_end"]
        and not _watchdog_warnings(watchdog)) else "failed"

    row = {k: start.get(k) for k in (
        "protocol_version", "scope", "date", "l4t", "model",
        "model_source", "binary", "server_args", "other_load")}
    if model_source is not None:
        row["model_source"] = model_source
    row.update(
        config=start.get("label"),
        sampling=f'temp={start.get("temperature")}, max_tokens={start.get("max_tokens")}',
        power_mode=mode(start.get("power_mode")),
        power_mode_end=mode(end.get("power_mode")),
        thermal_and_clocks=compact(clocks),
        sample_interval_s=0.5,
        throttle_observed="true" if oc else "unknown",
        throttle_source="hwmon OC event counters (duration unknown)",
        start_mem_avail_mib=start_mem_avail,
        min_mem_avail_mib=min_mem_avail,
        peak_mem_used_mib=peak_mem_used,
        peak_swap_mib=peak_swap,
        incremental_swap_mib=incremental_swap,
        peak_pss_mib=round(max(pss), 2) if pss else None,
        pss_reason=None if pss else "container smaps_rollup unavailable",
        gpu_source="drm:fdinfo" if gpu else "none",
        gpu_mib=round(max(gpu), 1) if gpu else None,
        run_status=run_status,
        turns_planned=planned,
        turns_attempted=len(attempted),
        turns_succeeded=len(valid),
        turns_failed=failed,
        turns_cancelled=counts["cancelled"],
        turns_not_attempted=planned - len(attempted),
        failure_counts_by_reason=compact(dict(reasons)),
        turns_counted=len(warm),
        valid_samples_per_metric=compact(
            {k: len(v) for k, v in metrics.items()}),
        startup_ms=(round(1000 * (by["ready"][0]["t"] - by["launch"][0]["t"]), 2)
                     if by["ready"] and by["launch"] else None),
        cold_cache=cache(cold_tim),
        cold_ttft_ms=latency(0, times["first_token"].get(0)),
        cold_e2e_ms=latency(0, cold.get("t")),
        cold_decode_tok_s=cold_tim.get("predicted_per_second"),
        cold_prefill_tok_s=cold_tim.get("prompt_per_second"),
        cache_counts=compact(dict(cache_states)),
        draft_tokens=drafted or None,
        accepted_tokens=accepted if drafted else None,
        draft_acceptance=round(accepted / drafted, 5) if drafted else None,
        tokens_per_verification=tokens_per_verification,
        greedy_matches=matched if paired else None,
        greedy_compared=len(paired),
        fact_markers_passed=sum(facts) if facts else None,
        fact_markers_checked=len(facts),
        retrieval_tokens_exact=compact(
            [[x["tokens"], x["exact"]] for x in by["retrieval"]]),
        warnings=",".join(sorted(warn)) or "none",
    )
    for name, values in metrics.items():
        for q in PCTS:
            row[f"{name}_p{q}"] = pct(values, q)
    return row


def resolve_model_source(label, overrides):
    """Resolve ``[LABEL=]SOURCE`` overrides for one run."""
    specific = overrides.get("labels", {}).get(label)
    if specific is not None:
        return specific
    return overrides.get("default")


def parse_model_sources(values, labels):
    labels = set(labels)
    parsed = {"labels": {}, "default": None}
    for value in values or []:
        if "=" in value:
            key, source = value.split("=", 1)
            if key in labels:
                parsed["labels"][key] = source
                continue
        parsed["default"] = value
    return parsed


def choose_reference(run_path, label, before_refs, explicit_refs):
    run_path = Path(run_path).resolve()
    for ref in explicit_refs or []:
        if Path(ref).resolve() != run_path:
            return Path(ref)
    if explicit_refs:
        return None
    matches = [(base, path) for base, path in before_refs
               if label.startswith(base) and Path(path).resolve() != run_path]
    if matches:
        return max(matches, key=lambda pair: len(pair[0]))[1]
    if len(before_refs) == 1 and Path(before_refs[0][1]).resolve() != run_path:
        return before_refs[0][1]
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model-source", action="append", default=[],
        metavar="[LABEL=]SOURCE",
        help="replace the recorded model_source (for example local GGUF) "
             "with official Hugging Face provenance; repeat per label or "
             "give one value for all rows")
    parser.add_argument(
        "--reference", action="append", type=Path, default=[],
        help="run JSONL used for greedy digest comparison; may be repeated "
             "(default: auto-detect a label ending in -before)")
    parser.add_argument(
        "--watchdog-dir", default=None,
        help="directory containing watchdog.json / mem_trace.csv")
    args = parser.parse_args(argv)

    runs = []
    for path in args.jsonl:
        events = load(path)
        start = next(e for e in events if e.get("event") == "run_start")
        runs.append((path, events, start))

    labels = [start.get("label") for _, _, start in runs]
    model_sources = parse_model_sources(args.model_source, labels)
    explicit_refs = [path for path in args.reference]
    before_refs = [
        (str(start.get("label"))[:-len("-before")], path)
        for path, _, start in runs
        if str(start.get("label", "")).endswith("-before")
    ]
    reference_cache = {}

    def load_reference_cached(path):
        key = Path(path).resolve()
        if key not in reference_cache:
            reference_cache[key] = load_reference(path)
        return reference_cache[key]

    rows = []
    for path, events, start in runs:
        label = start.get("label")
        ref_path = choose_reference(path, str(label), before_refs,
                                     explicit_refs)
        reference = load_reference_cached(ref_path) if ref_path else {}
        watchdog_path, mem_trace_path = find_watchdog_files(
            path, args.watchdog_dir)
        row = summarise(
            events, reference,
            log_path=path.with_suffix(".log"),
            watchdog_path=watchdog_path,
            mem_trace_path=mem_trace_path,
            model_source=resolve_model_source(label, model_sources),
        )
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
