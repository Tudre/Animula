"""Analyze protocol-v2 Nanbeige runs. No reply hashes or text in the CSV."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import kv_context
from analyze import PCTS, load, pct


def compact(values):
    return json.dumps(values, separators=(",", ":"), sort_keys=True)


def cache(timing):
    n = timing.get("cache_n")
    if n is None:
        return "unknown"
    if n == 0:
        return "cold"
    return "full" if timing.get("prompt_n") == 0 else "partial"


def check_server_log(path, start):
    """Cross-check the pinned server's actual allocations and released requests."""
    if not path.is_file():
        return None, "missing_server_log"
    log = path.read_text(errors="replace")
    caches = re.findall(
        r"llama_kv_cache: size =\s*([\d.]+) MiB \(\s*(\d+) cells,\s*(\d+) layers,"
        r".*?K \((\w+)\):.*?V \((\w+)\):", log)
    expected = [(str(start["window"]), layers, start["kv"], start["kv"])
                for layers in ("44", "5")]
    if [c[1:] for c in caches] != expected:
        return None, "kv_allocation_unverified"
    size = sum(float(c[0]) for c in caches)
    if any(f"offloaded {n}/{n} layers to GPU" not in log for n in (45, 6)):
        return size, "gpu_offload_unverified"
    released = re.findall(r"stop processing: .*?truncated = (\d+)", log)
    if any(flag != "0" for flag in released):
        return size, "truncated"
    if len(released) != start["n_prompts"] + 1:
        return size, "truncation_unverified"
    return size, None


def client_timings(by, terminal):
    """Use the same visible-token estimator on both standalone servers."""
    chunks = defaultdict(list)
    for event in by["chunk"]:
        chunks[event["turn"]].append(event["t"])
    for event in by["response_done"]:
        i = event["turn"]
        turn = terminal.get(i, {})
        n = turn.get("visible_tokens")
        times = chunks[i]
        rate = None
        if n and n > 1 and len(times) > 1 and times[-1] > times[0]:
            rate = (n - 1) / (times[-1] - times[0])
        event["timings"] = dict(cache_n=turn.get("cached"), predicted_n=n,
                                predicted_per_second=rate)


def summarise(events, reference, server_log=None):
    start = events[0]
    standalone = start.get("workload") == "standalone"
    by = defaultdict(list)
    for e in events:
        by[e["event"]].append(e.copy())
    times = {name: {e["turn"]: e["t"] for e in by[name]}
             for name in ("request_sent", "first_token")}
    done = {e["turn"]: e for e in by["response_done"]}
    terminal = {e["turn"]: e for e in by["terminal"]}
    if standalone:
        client_timings(by, terminal)
    planned = start["n_prompts"]
    attempted = set(times["request_sent"])
    counts = Counter(e["status"] for i, e in terminal.items() if i in attempted)
    missing = attempted - terminal.keys()
    failed = counts["failed"] + counts["timed_out"] + counts["outcome_unknown"] + len(missing)
    reasons = Counter(r for i, e in terminal.items() if i in attempted for r in e["reasons"])
    if missing:
        reasons["outcome_unknown"] = len(missing)
    valid = sorted(i for i in attempted if i in terminal and terminal[i]["status"] == "succeeded")
    warm = [i for i in valid if i != 0]
    mem = by["mem"]
    end = by["run_end"][-1] if by["run_end"] else {}
    warn = set(end.get("warnings", [])) | set(reasons)
    warn.update(e["reason"] for e in by["abort"])
    if not end:
        warn.add("incomplete_log")
    if any(m["mode"] != "pmode:0002" for m in mem):
        warn.add("power_mode_drift")
    sensors = defaultdict(list)
    for m in mem:
        for k, v in m["sensors"].items():
            if v is not None and v.lstrip("-").isdigit():
                sensors[k].append(int(v))
    clocks = {k: [min(v), max(v), v[-1]] for k, v in sensors.items()}
    if not sensors["gpu_load"] or not max(sensors["gpu_load"]):
        warn.add("gpu_activity_unverified")
    oc = any(k.endswith("_event_cnt") and max(v) != min(v) for k, v in sensors.items())
    if oc:
        warn.add("overcurrent_counter_changed")
    if not standalone and by["abort"] and by["workload_end"] and len(by["retrieval"]) < 2:
        warn.add("retrieval_incomplete")
    if by["abort"] and by["workload_end"] and not any(e["reason"].startswith("cleanup_") for e in by["abort"]):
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

    metrics = {name: [] for name in ["ttft_ms", "e2e_ms", "decode_tok_s", "icl_ms",
                                      "gen_tokens", "prefill_partial_tok_s", "prefill_cold_tok_s",
                                      "prefill_full_tok_s", "prefill_unknown_tok_s"]}
    chunks = defaultdict(list)
    for e in by["chunk"]:
        chunks[e["turn"]].append(e["t"])
    drafted = accepted = 0
    cache_states = Counter()
    for i in warm:
        t = done[i]["timings"] or {}
        state = cache(t)
        cache_states[state] += 1
        metrics["ttft_ms"].append(latency(i, times["first_token"].get(i)))
        metrics["e2e_ms"].append(latency(i, done[i]["t"]))
        metrics["decode_tok_s"].append(t.get("predicted_per_second"))
        metrics["gen_tokens"].append(t.get("predicted_n"))
        if t.get("prompt_n", 0) > 0:
            metrics[f"prefill_{state}_tok_s"].append(t.get("prompt_per_second"))
        metrics["icl_ms"].extend((y - x) * 1000 for x, y in zip(chunks[i], chunks[i][1:]))
        if "draft_n" in t and "draft_n_accepted" in t:
            drafted += t["draft_n"]
            accepted += t["draft_n_accepted"]
    if "draft-dflash2" in start["server_args"] and not drafted:
        warn.add("draft_unverified")
    if len(warm) < 20:
        warn.add("insufficient_samples")
    metrics = {k: [x for x in v if x is not None] for k, v in metrics.items()}
    facts = [terminal[i]["fact"] for i in warm if terminal[i].get("fact") is not None]
    paired = [i for i in warm if i in reference and terminal[i].get("digest")]
    matched = sum(terminal[i]["digest"] == reference[i] for i in paired)
    if paired and matched != len(paired):
        warn.add("greedy_mismatch")
    if any(not e["exact"] for e in by["retrieval"]):
        warn.add("retrieval_miss")

    def mode(m):
        return f'{m["name"]} (id {m["id"]})' if m else None

    row = {k: start[k] for k in ("protocol_version", "scope", "date", "l4t", "model",
                                  "model_source", "binary", "server_args", "other_load")}
    row.update(
        config=start["label"], sampling=f'temp={start["temperature"]}, max_tokens={start["max_tokens"]}',
        power_mode=mode(start["power_mode"]), power_mode_end=mode(end.get("power_mode")),
        thermal_and_clocks=compact(clocks), sample_interval_s=0.5,
        throttle_observed="true" if oc else "unknown",
        throttle_source="hwmon OC event counters (duration unknown)",
        start_mem_avail_mib=round(avail[0], 1) if avail else None,
        min_mem_avail_mib=round(min(avail), 1) if avail else None,
        peak_mem_used_mib=round(mem[0]["MemTotal"]/1024 - min(avail), 1) if mem else None,
        peak_swap_mib=round(max(swap), 1) if swap else None,
        incremental_swap_mib=round(max(swap) - swap[0], 1) if swap else None,
        peak_pss_mib=round(max(pss), 1) if pss else None,
        pss_reason=None if pss else "container smaps_rollup unavailable",
        gpu_source="drm:fdinfo" if gpu else "none", gpu_mib=round(max(gpu), 1) if gpu else None,
        run_status="completed" if len(valid) == planned and end and not by["abort"]
                   and not end.get("warnings") and
                   (bool(by["workload_end"]) if standalone else len(by["retrieval"]) == 2) else "failed",
        turns_planned=planned, turns_attempted=len(attempted), turns_succeeded=len(valid),
        turns_failed=failed, turns_cancelled=counts["cancelled"],
        turns_not_attempted=planned-len(attempted), failure_counts_by_reason=compact(dict(reasons)),
        turns_counted=len(warm), valid_samples_per_metric=compact({k: len(v) for k,v in metrics.items()}),
        startup_ms=round(1000*(by["ready"][0]["t"]-by["launch"][0]["t"]), 2) if by["ready"] else None,
        cold_cache=cache(cold_tim), cold_ttft_ms=latency(0, times["first_token"].get(0)),
        cold_e2e_ms=latency(0, cold.get("t")), cold_decode_tok_s=cold_tim.get("predicted_per_second"),
        cold_prefill_tok_s=cold_tim.get("prompt_per_second"), cache_counts=compact(dict(cache_states)),
        draft_tokens=drafted or None, accepted_tokens=accepted if drafted else None,
        draft_acceptance=round(accepted/drafted, 5) if drafted else None,
        tokens_per_verification=round(1 + 7 * accepted/drafted, 3) if drafted else None,
        greedy_matches=matched if paired else None, greedy_compared=len(paired),
        fact_markers_passed=sum(facts) if facts else None, fact_markers_checked=len(facts),
        retrieval_tokens_exact=compact([[x["tokens"], x["exact"]] for x in by["retrieval"]]),
        warnings=",".join(sorted(warn)) or "none",
    )
    for name, values in metrics.items():
        for q in PCTS:
            row[f"{name}_p{q}"] = pct(values, q)
    if standalone:
        row.update(trim_client=start.get("trim_client", False), input_sha256=start["input_sha256"], decode_source="client visible tokens",
                   cold_visible_tokens=cold_tim.get("predicted_n"),
                   min_swap_free_mib=round(min(m["SwapFree"] for m in mem)/1024, 1) if mem else None)
        if not pss:
            row["pss_reason"] = "server smaps_rollup unavailable"
        if not end or start["power_mode"] != end.get("power_mode") or warn.intersection(
                {"power_mode_drift", "gpu_activity_unverified", "insufficient_samples"}):
            row["run_status"] = "failed"
    if start.get("window"):
        window = start["window"]
        allocation, issue = (check_server_log(server_log, start) if server_log
                             else (None, "missing_server_log"))
        if issue:
            warn.add(issue)
        lengths = [e["prompt_tokens"] for e in terminal.values() if "prompt_tokens" in e]
        probes = by["retrieval"]
        half = probes[0] if probes else {}
        full = probes[1] if len(probes) > 1 else {}
        free_swap = [m["SwapFree"] / 1024 for m in mem if m["SwapTotal"]]
        if half and not 0.47 * window <= half["tokens"] <= 0.51 * window:
            warn.add("incorrect_half_fill")
        if cold_tim.get("cache_n") != 0:
            warn.add("cold_cache_unverified")
        if any(not window * .98 <= n <= window - kv_context.LIMIT for n in lengths):
            warn.add("incorrect_fill")
        if {e.get("position") for e in terminal.values()} != set(range(len(kv_context.KEYS))):
            warn.add("incomplete_coverage")
        if (not avail or min(avail) < kv_context.MIN_AVAILABLE_MIB
                or (free_swap and min(free_swap) < kv_context.MIN_SWAP_MIB)):
            warn.add("insufficient_headroom")
        if start["power_mode"] != end.get("power_mode") or (start["power_mode"] or {}).get("id") != 2:
            warn.add("power_mode_drift")
        # Overcurrent events are disclosed independently of retrieval capacity.
        passed = (row["run_status"] == "completed" and half.get("exact")
                  and full.get("exact") and len(warm) == 20 and len(lengths) == 21
                  and not (warn - {"overcurrent_counter_changed"}))
        row.update(window_tokens=window, kv_type=start["kv"], kv_total_mib=allocation,
                   archive_seed=start["archive_seed"],
                   half_exact=half.get("exact"), near_full_exact=full.get("exact"),
                   min_prompt_tokens=min(lengths) if lengths else None,
                   max_prompt_tokens=max(lengths) if lengths else None,
                   min_swap_free_mib=round(min(free_swap), 1) if free_swap else None,
                   capacity_check="pass" if passed else "fail",
                   warnings=",".join(sorted(warn)) or "none")
        if not passed:
            row["run_status"] = "failed"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = [load(path) for path in args.jsonl]
    if len({(bool(e[0].get("window")), e[0].get("workload"), e[0].get("input_sha256"))
            for e in runs}) > 1:
        parser.error("summarize identical workloads together")
    refs = {events[0]["label"].rsplit("-", 1)[0]:
            {e["turn"]: e["digest"] for e in events if e["event"] == "terminal"
             and e["status"] == "succeeded"} for events in runs if events[0]["label"].endswith("-before")}
    rows = []
    first_replies = {}
    for path, events in zip(args.jsonl, runs):
        label = events[0]["label"]
        group = "q4" if events[0].get("workload") == "standalone" else label.rsplit("-", 1)[0]
        ref = {} if label.endswith("-before") else refs.get(group, {})
        row = summarise(events, ref, path.with_suffix(".log"))
        if events[0].get("workload") == "standalone":
            backend = "edge" if label == "edge" else "q4"
            replies = {e["turn"]: e["digest"] for e in events if e["event"] == "terminal"
                       and e["status"] == "succeeded" and e["turn"] != 0}
            prior = first_replies.get(backend, {})
            paired = replies.keys() & prior.keys()
            first_replies.setdefault(backend, replies)
            row.update(run_order=len(rows) + 1, repeat_compared=len(paired),
                       repeat_matches=sum(replies[i] == prior[i] for i in paired) if paired else None)
        rows.append(row)
    with args.out.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
