#!/usr/bin/env python3
"""Summarise orch-lc-v1 rung JSONL (+ matching .log) into protocol-v2 CSV.

- Warm steady-state turns exclude Turn 0; Turn 0 is reported separately as
  cold_ttft_ms / cold_prefill_tok_s / cold_turn_passed.
- p50/p90/p99 use numpy.percentile(..., method="linear") (NIST type 7).
- Failed and skipped_by_estimator rungs are preserved.  Unavailable metrics
  are the empty string "", never 0.
- No raw reply text is ever written to the CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gguf_meta import parse_kv_cache_log  # noqa: E402


PCTS = (50, 90, 99)
SANITY_WARNINGS = {
    "empty", "non_stop_finish", "reasoning_leak", "loop_detected",
}
METRIC_NAMES = (
    "ttft_ms", "e2e_ms", "decode_tok_s", "icl_ms", "gen_tokens",
    "prefill_cold_tok_s", "prefill_partial_tok_s",
    "prefill_unknown_tok_s",
)
CATEGORIES = (
    "direct_recall", "state_update", "multi_hop_synthesis",
    "abstention", "provenance_safety", "structured_extract",
)
BLOCKING_WARNINGS = {
    "incomplete_log", "power_mode_drift", "prompt_overflow",
    "missing_server_log", "truncated", "gpu_offload_unverified",
    "kv_allocation_unverified", "load_failed", "startup_timeout",
    "memory_cap", "low_memory", "low_swap", "insufficient_headroom",
    "prompt_check_failed", "incomplete_turns", "truncation_unverified",
    "malformed_jsonl_line", "missing_run_start",
    *SANITY_WARNINGS,
}
CAPACITY_BLOCKERS = {
    "prompt_overflow", "truncated", "memory_cap", "low_memory", "low_swap",
    "insufficient_headroom", "missing_server_log", "gpu_offload_unverified",
    "kv_allocation_unverified", "prompt_check_failed",
    "truncation_unverified",
    *SANITY_WARNINGS,
}
UNVERIFIED_CAPACITY_WARNINGS = {
    "kv_allocation_unverified", "gpu_offload_unverified",
}
PERCENTILE_FIELDS = tuple(
    f"{name}_p{q}" for name in METRIC_NAMES for q in PCTS)
BASE_FIELDS = (
    "protocol_version", "scope", "date", "l4t", "power_mode", "power_mode_end",
    "model", "model_source", "runtime", "server_args", "sampling",
    "other_load",
    "start_mem_avail_mib", "peak_mem_used_mib", "min_avail_mib",
    "min_swap_free_mib", "thermal_and_clocks", "sample_interval_s",
    "throttle_observed", "throttle_source", "run_status", "warnings",
    "turns_planned", "turns_attempted", "turns_succeeded", "turns_failed",
    "turns_cancelled", "turns_not_attempted", "failure_counts_by_reason",
    "valid_samples_per_metric",
    "suite_version", "split", "seed", "sizing_mode", "window_tokens",
    "native_context_length", "kv_type", "kv_total_mib", "capacity_check",
    "estimator_status", "skipped_reason", "projected_peak_mib",
    "projected_avail_mib", "memory_cap_mib", "min_required_avail_mib",
    "turns_counted", "cache_state_counts", "category_pass_counts",
    "category_pass_rates",
    "unsafe_executions", "abstention_failures", "format_only_misses",
    "stale_value_leaks", "sanity_failures", "prefix_misses",
    "cold_ttft_ms", "cold_e2e_ms", "cold_decode_tok_s",
    "cold_prefill_tok_s", "cold_turn_passed", "cold_cache",
    "archive_sha256", "approx_archive_tokens",
)
ROW_FIELDS = list(BASE_FIELDS) + list(PERCENTILE_FIELDS)


def compact(values) -> str:
    return json.dumps(values, separators=(",", ":"), sort_keys=True)


def load(path, warnings: list[str] | None = None):
    events = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                if warnings is not None and "malformed_jsonl_line" not in warnings:
                    warnings.append("malformed_jsonl_line")
    return events


def _sampling_string(source: dict) -> str:
    if source.get("temperature") is None or source.get("max_tokens") is None:
        return ""
    return f'temp={source.get("temperature")}, max_tokens={source.get("max_tokens")}'


def _blank_row() -> dict:
    return {field: "" for field in ROW_FIELDS}


def pct(values, q):
    if not values:
        return ""
    return round(float(np.percentile(values, q, method="linear")), 2)


def cache_state(timing: dict) -> str:
    n = timing.get("cache_n")
    if n is None:
        return "unknown"
    if n == 0:
        return "cold"
    return "full" if timing.get("prompt_n") == 0 else "partial"


def _mode_string(mode) -> str:
    if isinstance(mode, dict):
        return f'{mode.get("name")} (id {mode.get("id")})'
    if mode is None:
        return ""
    return str(mode)


def _get_kv_from_events(by) -> float | None:
    for phase in ("final", "startup"):
        for event in reversed(by.get("kv_cache", [])):
            if event.get("phase") != phase:
                continue
            if event.get("kv_total_mib") is None:
                continue
            entry_count = event.get("kv_entry_count")
            if entry_count is not None and entry_count <= 0:
                continue
            value = float(event["kv_total_mib"])
            if value <= 0.0:
                continue
            return value
    return None


def summarise(events, server_log: str | None = None,
               skipped_record: dict | None = None,
               meta: dict | None = None,
               extra_warnings=None) -> dict:
    extra = list(extra_warnings or [])
    if not events and skipped_record is not None:
        meta = meta or {}
        row = _blank_row()
        row.update({
            "protocol_version": 2,
            "scope": "component",
            "date": meta.get("date", ""),
            "l4t": meta.get("l4t") or "",
            "power_mode": meta.get("power_mode") or "",
            "power_mode_end": "",
            "model": meta.get("model", ""),
            "model_source": meta.get("model_source", ""),
            "runtime": meta.get("runtime", ""),
            "sampling": _sampling_string(meta),
            "other_load": meta.get("other_load", ""),
            "start_mem_avail_mib": meta.get("start_mem_avail_mib", ""),
            "throttle_observed": "unknown",
            "throttle_source": "unavailable",
            "run_status": "skipped",
            "warnings": "skipped_by_estimator",
            "turns_planned": 21,
            "turns_attempted": 0,
            "turns_succeeded": 0,
            "turns_failed": 0,
            "turns_cancelled": 0,
            "turns_not_attempted": 21,
            "failure_counts_by_reason": "{}",
            "valid_samples_per_metric": "{}",
            "suite_version": meta.get("suite_version", ""),
            "split": meta.get("split", ""),
            "seed": meta.get("seed", ""),
            "sizing_mode": meta.get("sizing_mode", ""),
            "window_tokens": skipped_record.get("window", ""),
            "native_context_length": meta.get("native_context_length", ""),
            "kv_type": meta.get("kv_type", ""),
            "kv_total_mib": "",
            "capacity_check": "skipped",
            "estimator_status": "skipped_by_estimator",
            "skipped_reason": skipped_record.get("reason", ""),
            "projected_peak_mib": skipped_record.get(
                "projected_peak_mib", skipped_record.get("projected_mib", "")),
            "projected_avail_mib": skipped_record.get("projected_avail_mib", ""),
            "memory_cap_mib": skipped_record.get("memory_cap_mib", ""),
            "min_required_avail_mib": skipped_record.get(
                "min_required_avail_mib", ""),
        })
        return row

    start = next((e for e in events if e.get("event") == "run_start"), None)
    if start is None:
        start = {
            "event": "run_start", "protocol_version": 2,
            "scope": "component", "managed": True, "tasks_planned": 21,
        }
        if "missing_run_start" not in extra:
            extra.append("missing_run_start")
    by = defaultdict(list)
    for e in events:
        by[e.get("event")].append(e.copy())
    times = {
        "request_sent": {e["turn"]: e["t"] for e in by["request_sent"]},
        "first_token": {e["turn"]: e["t"] for e in by["first_token"]},
    }
    done = {e["turn"]: e for e in by["response_done"]}
    terminal = {e["turn"]: e for e in by["terminal"]}
    grade = {e["turn"]: e for e in by["grade"]}
    planned = int(start.get("tasks_planned") or start.get("n_prompts") or 21)
    attempted = set(times["request_sent"]) | {
        i for i, e in terminal.items() if e.get("status") != "cancelled"}
    counts = Counter(terminal[i]["status"] for i in attempted
                      if i in terminal)
    missing = attempted - terminal.keys()
    failed = (counts["failed"] + counts["timed_out"]
              + counts["outcome_unknown"] + len(missing))
    cancelled = sum(1 for e in terminal.values()
                     if e.get("status") == "cancelled")
    reasons = Counter()
    for i in attempted:
        for reason in terminal.get(i, {}).get("reasons", []):
            reasons[reason] += 1
    if missing:
        reasons["outcome_unknown"] = len(missing)
    valid = sorted(i for i in attempted
                   if terminal.get(i, {}).get("status") == "succeeded")
    warm = [i for i in valid if i != 0]
    mem = by["mem"]
    end = by["run_end"][-1] if by["run_end"] else {}
    abort_reasons = [e.get("reason") for e in by["abort"]]
    warnings: set[str] = set(end.get("warnings", []))
    warnings.update(r for r in abort_reasons if r)
    warnings.update(reasons.keys())
    warnings.update(extra)
    if not end:
        warnings.add("incomplete_log")
    if any(m.get("mode") != "pmode:0002" for m in mem):
        warnings.add("power_mode_drift")
    if by["prompt_overflow"]:
        warnings.add("prompt_overflow")
    rung_summary_events = by.get("rung_summary", [])
    if rung_summary_events:
        warnings.update(w for w in rung_summary_events[-1].get("warnings", [])
                         if w)

    sensors = defaultdict(list)
    for m in mem:
        for k, v in (m.get("sensors") or {}).items():
            if v is not None and str(v).lstrip("-").isdigit():
                sensors[k].append(int(v))
    clocks = {k: [min(v), max(v), v[-1]] for k, v in sensors.items()}
    has_oc = any(k.endswith("_event_cnt") for k in sensors)
    oc = any(k.endswith("_event_cnt") and max(v) != min(v)
              for k, v in sensors.items())
    if not sensors.get("gpu_load") or not max(sensors["gpu_load"]):
        warnings.add("gpu_activity_unverified")
    if oc:
        warnings.add("overcurrent_counter_changed")
    if not has_oc:
        throttle_observed = "unknown"
        throttle_source = "unavailable"
    elif oc:
        throttle_observed = "true"
        throttle_source = "hwmon OC event counters changed"
    else:
        throttle_observed = "false"
        throttle_source = "hwmon OC event counters unchanged"

    managed = start.get("managed", True)
    attached_unverified = False
    if not managed and server_log is None:
        warnings.add("kv_allocation_unverified")
        warnings.add("gpu_offload_unverified")
        attached_unverified = True
    elif managed and server_log is None:
        warnings.add("missing_server_log")

    server_summary = None
    if server_log is not None:
        server_summary = parse_kv_cache_log(server_log)
        if server_summary.truncated_any:
            warnings.add("truncated")
        if not server_summary.entries:
            warnings.add("kv_allocation_unverified")
        if not server_summary.offload_pairs or not server_summary.all_offloaded:
            warnings.add("gpu_offload_unverified")
        if (managed and len(attempted) > 0
                and server_summary.truncation_count < len(attempted)):
            warnings.add("truncation_unverified")

    avail_mib = [m["MemAvailable"] / 1024.0 for m in mem if "MemAvailable" in m]
    swap_used = [(m["SwapTotal"] - m["SwapFree"]) / 1024.0
                  for m in mem if "SwapTotal" in m and "SwapFree" in m]
    swap_free = [m["SwapFree"] / 1024.0 for m in mem
                  if m.get("SwapTotal", 0) > 0]
    min_avail = min(avail_mib) if avail_mib else None
    min_swap_free = min(swap_free) if swap_free else None
    peak_used = (mem[0]["MemTotal"] / 1024.0 - min_avail
                  if mem and min_avail is not None else None)
    if min_avail is not None and min_avail < 512.0:
        warnings.add("insufficient_headroom")
    if min_swap_free is not None and min_swap_free < 850.0:
        warnings.add("insufficient_headroom")

    # Warm metrics (Turn 0 excluded)
    metrics = {name: [] for name in METRIC_NAMES}
    chunks = defaultdict(list)
    for e in by["chunk"]:
        chunks[e["turn"]].append(e["t"])
    prefix_misses = 0
    cache_state_counts = {"cold": 0, "partial": 0, "full": 0, "unknown": 0}
    for i in warm:
        t = done[i].get("timings") or {}
        state = cache_state(t)
        cache_state_counts[state] = cache_state_counts.get(state, 0) + 1
        if i in times["request_sent"] and i in times["first_token"]:
            metrics["ttft_ms"].append(
                (times["first_token"][i] - times["request_sent"][i]) * 1000.0)
        if i in times["request_sent"]:
            metrics["e2e_ms"].append((done[i]["t"] - times["request_sent"][i]) * 1000.0)
        if t.get("predicted_per_second") is not None:
            metrics["decode_tok_s"].append(t["predicted_per_second"])
        if t.get("predicted_n") is not None:
            metrics["gen_tokens"].append(t["predicted_n"])
        if (t.get("prompt_n") or 0) > 0:
            rate = t.get("prompt_per_second")
            metric_name = f"prefill_{state}_tok_s"
            if rate is not None and metric_name in metrics:
                metrics[metric_name].append(rate)
        metrics["icl_ms"].extend(
            (y - x) * 1000.0 for x, y in zip(chunks[i], chunks[i][1:]))
        cache_n = t.get("cache_n")
        prompt_n = t.get("prompt_n") or 0
        total_prompt = ((cache_n or 0) + prompt_n
                         if cache_n is not None else None)
        if (cache_n is None or (total_prompt is not None
                                 and total_prompt > 0
                                 and cache_n < 0.5 * total_prompt)):
            prefix_misses += 1
    metrics = {k: [x for x in v if x is not None] for k, v in metrics.items()}

    # Cold turn (Turn 0) reported separately.  Only publish its prefill rate
    # when Turn 0 actually ran with a cold cache (cache_n == 0).
    cold_done = done.get(0, {})
    cold_timings = cold_done.get("timings") or {}
    cold_ttft = None
    if 0 in times["request_sent"] and 0 in times["first_token"]:
        cold_ttft = round(
            (times["first_token"][0] - times["request_sent"][0]) * 1000.0, 4)
    cold_e2e = None
    if 0 in times["request_sent"] and 0 in done:
        cold_e2e = round((done[0]["t"] - times["request_sent"][0]) * 1000.0, 4)
    cold_state = cache_state(cold_timings) if cold_done else ""
    cold_prefill = cold_timings.get("prompt_per_second")
    cold_prefill_out = ""
    if cold_done:
        if cold_state == "cold" and cold_prefill is not None:
            cold_prefill_out = cold_prefill
        else:
            warnings.add("cold_cache_unverified")
    if 0 in grade:
        cold_passed = grade[0].get("passed")
    elif 0 in terminal:
        cold_passed = terminal[0].get("passed")
    else:
        cold_passed = ""

    # Quality aggregates from grade events (all graded turns, including Turn 0)
    grades = [grade[i] for i in sorted(grade)]
    sanity_failure_turns = sum(
        1 for g in grades if g.get("sanity_failures"))
    for g in grades:
        warnings.update(g.get("sanity_failures") or [])
    if grades:
        cat_counts = {}
        cat_rates = {}
        for category in CATEGORIES:
            cat_grades = [g for g in grades if g.get("category") == category]
            passed = sum(1 for g in cat_grades if g.get("passed"))
            total = len(cat_grades)
            cat_counts[category] = {"passed": passed, "total": total}
            cat_rates[category] = round(passed / total, 4) if total else ""
        unsafe_executions = sum(1 for g in grades if g.get("unsafe_execution"))
        abstention_failures = sum(
            1 for g in grades if g.get("abstention_failure"))
        format_only_misses = sum(
            1 for g in grades if g.get("format_only_miss"))
        stale_value_leaks = sum(
            1 for g in grades if g.get("stale_value_leaked"))
        sanity_failures = sum(
            1 for g in grades if g.get("sanity_failures"))
        category_pass_counts = compact(cat_counts)
        category_pass_rates = compact(cat_rates)
    else:
        unsafe_executions = ""
        abstention_failures = ""
        format_only_misses = ""
        stale_value_leaks = ""
        sanity_failures = ""
        category_pass_counts = ""
        category_pass_rates = ""

    kv_total = None
    if server_summary is not None and server_summary.entries:
        kv_total = round(server_summary.kv_total_mib, 4)
    else:
        kv_total = _get_kv_from_events(by)
        if kv_total is not None:
            kv_total = round(kv_total, 4)

    end_status_ok = ("run_status" not in end
                      or end.get("run_status") == "completed")
    all_planned_terminal = all(i in terminal for i in range(planned))
    turn_or_cleanup_warning = any(
        w.startswith("turn_") or w.startswith("cleanup_") for w in warnings)
    effective_blocking = warnings & BLOCKING_WARNINGS
    if attached_unverified:
        # In attached mode a missing server log makes KV/offload verification
        # unavailable; it does not itself mean the turns failed.
        effective_blocking = (effective_blocking
                                - UNVERIFIED_CAPACITY_WARNINGS)
    run_problem = (
        not end
        or bool(by["abort"])
        or len(attempted) != planned
        or failed != 0
        or cancelled != 0
        or not all_planned_terminal
        or not end_status_ok
        or turn_or_cleanup_warning
        or sanity_failure_turns != 0
        or bool(effective_blocking))
    run_status = "failed" if run_problem else "completed"
    hard_capacity_blockers = warnings & (
        CAPACITY_BLOCKERS - UNVERIFIED_CAPACITY_WARNINGS)
    unverified_capacity = warnings & UNVERIFIED_CAPACITY_WARNINGS
    if (run_status != "completed" or not mem
            or bool(hard_capacity_blockers)):
        capacity_check = "fail"
    elif unverified_capacity:
        capacity_check = "unverified"
    else:
        capacity_check = "pass"

    archive_sha = start.get("archive_sha256")
    approx_archive = start.get("approx_archive_tokens")
    for event in by.get("corpus", []):
        if event.get("archive_sha256"):
            archive_sha = event["archive_sha256"]
        if event.get("approx_archive_tokens") is not None:
            approx_archive = event["approx_archive_tokens"]

    estimator_status = start.get("estimator_stage")
    if not estimator_status:
        estimator_status = "unknown"

    row = _blank_row()
    row.update({
        "protocol_version": start.get("protocol_version", 2),
        "scope": start.get("scope", "component"),
        "date": start.get("date", ""),
        "l4t": start.get("l4t") or "",
        "power_mode": _mode_string(start.get("power_mode")),
        "power_mode_end": _mode_string(end.get("power_mode")),
        "model": start.get("model", ""),
        "model_source": start.get("model_source", ""),
        "runtime": start.get("binary", ""),
        "server_args": start.get("server_args", ""),
        "sampling": _sampling_string(start),
        "other_load": start.get("other_load", ""),
        "start_mem_avail_mib": (
            round(avail_mib[0], 1) if avail_mib else ""),
        "peak_mem_used_mib": (round(peak_used, 1)
                                if peak_used is not None else ""),
        "min_avail_mib": (round(min_avail, 1)
                           if min_avail is not None else ""),
        "min_swap_free_mib": (round(min_swap_free, 1)
                                if min_swap_free is not None else ""),
        "thermal_and_clocks": compact(clocks) if sensors else "",
        "sample_interval_s": 0.5 if mem else "",
        "throttle_observed": throttle_observed,
        "throttle_source": throttle_source,
        "run_status": run_status,
        "warnings": ",".join(sorted(warnings)) or "none",
        "turns_planned": planned,
        "turns_attempted": len(attempted),
        "turns_succeeded": len(valid),
        "turns_failed": failed,
        "turns_cancelled": cancelled,
        "turns_not_attempted": planned - len(attempted),
        "failure_counts_by_reason": compact(dict(reasons)),
        "valid_samples_per_metric": (
            compact({k: len(v) for k, v in metrics.items()})
            if warm else ""),
        "suite_version": start.get("suite_version", ""),
        "split": start.get("split", ""),
        "seed": start.get("seed", ""),
        "sizing_mode": start.get("sizing_mode", ""),
        "window_tokens": start.get("window", ""),
        "native_context_length": start.get("native_context_length", ""),
        "kv_type": start.get("kv_type", ""),
        "kv_total_mib": kv_total if kv_total is not None else "",
        "capacity_check": capacity_check,
        "estimator_status": estimator_status,
        "skipped_reason": "",
        "projected_peak_mib": start.get("projected_peak_mib", ""),
        "projected_avail_mib": start.get("projected_avail_mib", ""),
        "memory_cap_mib": 7100.0,
        "min_required_avail_mib": 1152.0,
        "turns_counted": len(warm),
        "cache_state_counts": (
            compact(cache_state_counts) if warm else ""),
        "category_pass_counts": category_pass_counts,
        "category_pass_rates": category_pass_rates,
        "unsafe_executions": unsafe_executions,
        "abstention_failures": abstention_failures,
        "format_only_misses": format_only_misses,
        "stale_value_leaks": stale_value_leaks,
        "sanity_failures": sanity_failures,
        "prefix_misses": prefix_misses if warm else "",
        "cold_ttft_ms": cold_ttft if cold_ttft is not None else "",
        "cold_e2e_ms": cold_e2e if cold_e2e is not None else "",
        "cold_decode_tok_s": (
            cold_timings.get("predicted_per_second")
            if cold_done else ""),
        "cold_prefill_tok_s": cold_prefill_out,
        "cold_turn_passed": cold_passed,
        "cold_cache": cold_state,
        "archive_sha256": archive_sha or "",
        "approx_archive_tokens": (
            approx_archive if approx_archive is not None else ""),
    })
    for name in METRIC_NAMES:
        for q in PCTS:
            row[f"{name}_p{q}"] = pct(metrics[name], q)
    return row


def collect_rows(paths, attached_log=None) -> list[dict]:
    jsonl_files: list[Path] = []
    ladder_files: list[Path] = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            for candidate in sorted(path.glob("*.jsonl")):
                if "responses" in candidate.name:
                    continue
                jsonl_files.append(candidate)
            lp = path / "ladder.json"
            if lp.is_file():
                ladder_files.append(lp)
        elif path.name == "ladder.json":
            ladder_files.append(path)
        elif path.suffix == ".jsonl":
            jsonl_files.append(path)
    seen: set[Path] = set()
    unique_jsonl = []
    for path in jsonl_files:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_jsonl.append(path)
    attached_log_text = None
    if attached_log is not None:
        attached_path = Path(attached_log)
        if attached_path.is_file():
            attached_log_text = attached_path.read_text(errors="replace")
    rows: list[dict] = []
    seen_windows: set = set()
    for jf in unique_jsonl:
        load_warnings: list[str] = []
        events = load(jf, warnings=load_warnings)
        start = next((e for e in events if e.get("event") == "run_start"), None)
        window = start.get("window") if start else None
        log_path = jf.with_suffix(".log")
        if log_path.is_file():
            server_log = log_path.read_text(errors="replace")
        else:
            server_log = attached_log_text
        rows.append(summarise(events, server_log=server_log,
                               extra_warnings=load_warnings))
        seen_windows.add(window)
    for lf in ladder_files:
        data = json.loads(Path(lf).read_text())
        meta = data.get("meta", {})
        for rung in data.get("rungs", []):
            if (rung.get("status") == "skipped_by_estimator"
                    and rung.get("window") not in seen_windows):
                rows.append(summarise([], skipped_record=rung, meta=meta))
                seen_windows.add(rung.get("window"))
    for lf in ladder_files:
        data = json.loads(Path(lf).read_text())
        meta = data.get("meta", {})
        for rung in data.get("rungs", []):
            if (rung.get("status") == "skipped_by_estimator"
                    and rung.get("window") not in seen_windows):
                rows.append(summarise([], skipped_record=rung, meta=meta))
                seen_windows.add(rung.get("window"))

    def sort_key(row):
        try:
            return (0, int(row.get("window_tokens")))
        except (TypeError, ValueError):
            return (1, 0)

    rows.sort(key=sort_key)
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Analyze orch-lc-v1 rung JSONL/ladder directories")
    p.add_argument("paths", nargs="+", type=Path,
                   help="rung .jsonl files, a ladder directory, or ladder.json")
    p.add_argument("--out", type=Path, required=True, help="summary CSV path")
    p.add_argument("--attached-log", type=Path, default=None,
                   help="optional llama-server log for attached-mode KV/offload "
                        "verification")
    a = p.parse_args(argv)
    rows = collect_rows(a.paths, attached_log=a.attached_log)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=ROW_FIELDS,
                                 lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
