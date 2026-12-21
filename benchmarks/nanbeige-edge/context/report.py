"""Summarize guarded suites. Run from the scratch directory with run names."""

import csv
import json
import re
import sys
from pathlib import Path

from score import score


def percentile(values, q):
    values = sorted(values)
    pos = (len(values) - 1) * q
    i = int(pos)
    return round(values[i] + (values[i+1] - values[i]) * (pos - i), 2)


def summarize(name):
    def read(ext):
        return Path(name + ext).read_text()

    answers = json.loads(read(".answers.json"))
    if len(answers) != 22:
        raise ValueError("expected two warmups and twenty scheduled requests")
    size = answers[-1]["length"]
    log = read(".log")
    mem = [list(map(float, row.split())) for row in read(".mem").splitlines()]
    thermal = [json.loads(row) for row in read(".thermal").splitlines()]
    start, swap = map(int, re.search(r"preflight MiB (\d+) (\d+)", log).groups())
    minimum = int(min(x[2] for x in mem))
    oc = "hwmon3/oc3_event_cnt"
    active = all(t["mode"] == "pmode:0002" for t in thermal)
    row = dict(protocol_version=2, scope="component", date="2026-12-20",
               jetpack="7.2", l4t="R39.2.2", power_mode="MAXN_SUPER",
               power_mode_end=thermal[-1]["mode"], mode_stable=active,
               run=name, seed=answers[-1]["seed"], prompt_tokens=size,
               kv_slots=size+40, kv_mib=(size+40)*196/1024,
               max_input=1024 if size == 984 else size,
               model="Nanbeige4.3-3B + DFlash2 INT4", binary="Edge-LLM v0.12.1 patched",
               other_load="idle host, isolated GPU, profilers paused",
               sampling="greedy top_k=1 temperature=0", gpu_source="shared RAM",
               peak_pss_mib="", pss_reason="system memory sampled",
               sample_interval_s=0.025, throttle_source="OC3 counter only",
               failure_counts_by_reason="warmup interrupted by swap guard",
               warnings="SIGTERM during cold warmup",
               start_mem_avail_mib=start, min_mem_avail_mib=int(min(x[1] for x in mem)),
               start_swap_free_mib=swap, min_swap_free_mib=minimum,
               peak_swap_mib_approx=2048-minimum, incremental_swap_mib=swap-minimum,
               peak_tj_c=max(int(t["tj-thermal"]) for t in thermal)/1000,
               oc3_delta=int(thermal[-1][oc])-int(thermal[0][oc]),
               throttle_observed="unknown", run_status="swap_guard",
               turns_planned=20, turns_attempted=0, turns_succeeded=0,
               turns_failed=0, turns_cancelled=0, turns_not_attempted=20,
               turns_counted=0, warmups_complete=0, cold_base_gpu_ms="",
               base_gpu_ms_p50="", base_gpu_ms_p90="", base_gpu_ms_p99="",
               accepted="", proposed="")
    if "guard stop" in log:
        if minimum >= 1000 or Path(name + ".json.partial").exists():
            raise ValueError("inspect partial run manually")
        return row
    if (not active or minimum < 1000 or row["min_mem_avail_mib"] < 1800
            or "Reduce max" in log or "status 0 exit MiB" not in log
            or "aliases saved 263172096" not in log or log.count("r--s") < 2):
        raise ValueError("check run conditions")
    if not score(name):
        raise ValueError("failed retrieval")
    p = json.loads(read(".prof.json"))
    inv = {x["request_id"]: x["gpu_ms"] for x in p["invocations"]
           if x["parent_stage"] == "llm_prefill" and x["stage"] == "forward/base"}
    times = [inv[i] for i in range(3, 23)]
    acc = [x for x in p["acceptance"] if 3 <= x["request_id"] <= 22]
    row.update(run_status="passed", failure_counts_by_reason="", warnings="",
               turns_attempted=20, turns_succeeded=20,
               turns_not_attempted=0, turns_counted=20, warmups_complete=2,
               cold_base_gpu_ms=round(inv[1], 2),
               base_gpu_ms_p50=percentile(times, .5),
               base_gpu_ms_p90=percentile(times, .9),
               base_gpu_ms_p99=percentile(times, .99),
               accepted=sum(x["accepted_drafts"] for x in acc),
               proposed=sum(x["proposed_drafts"] for x in acc))
    return row


if __name__ == "__main__":
    rows = [summarize(name) for name in sys.argv[2:]]
    with open(sys.argv[1], "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
