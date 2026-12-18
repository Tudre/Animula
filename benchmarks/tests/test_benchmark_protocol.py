"""CPU-only synthetic checks for the benchmark protocol (v2) analyzer.

Run from the repository root:
    python3 -m unittest discover -s benchmarks/tests -v

No model, GPU, network, or third-party package beyond numpy is needed. The
tests build synthetic JSONL event streams (no real prompts or speech) and
check the failure-accounting, null-handling, sanity, safety-gate, and CSV
validation contracts from docs/methodology.md.
"""
import copy
import csv
import importlib.util
import io
import json
import os
import signal
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
RESULTS = os.path.join(BENCH, "results")


def _load_analyzer():
    path = os.path.join(BENCH, "llm-decode", "analyze.py")
    spec = importlib.util.spec_from_file_location("llm_decode_analyze", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load_analyzer()

KB = 1024  # telemetry is in KiB; the analyzer reports MiB


# --- synthetic stream builders -----------------------------------------------

def run_start(n_prompts, **over):
    e = {
        "event": "run_start", "t": 0.0, "protocol_version": 2,
        "date": "2026-12-17", "scope": "component", "l4t": "R39.2.2",
        "power_mode": "MAXN_SUPER (id 2)", "label": "synthetic",
        "model": "synthetic.gguf (Q4)", "model_source": "synthetic/none",
        "binary": "synthetic-runtime@abc1234", "server_args": "-c 2048",
        "other_load": "none", "temperature": 0, "seed": None,
        "sampling": "temp=0", "max_tokens": 256, "n_prompts": n_prompts,
        "sample_interval_s": 1.0, "start_mem_avail_mib": 6000.0,
        "start_mem_source": "proc_meminfo",
    }
    e.update(over)
    return e


def telemetry(t, avail_mib=5000, swap_used_mib=100, temp=50.0, throttle=False,
              **over):
    e = {
        "event": "telemetry", "t": t,
        "mem_total_kb": 7600 * KB, "mem_available_kb": avail_mib * KB,
        "swap_total_kb": 4000 * KB, "swap_free_kb": (4000 - swap_used_mib) * KB,
        "thermals_c": {"cpu-thermal": temp, "gpu-thermal": temp - 2},
        "clocks_khz": {"gpu": 1000000}, "throttle_observed": throttle,
        "throttle_source": "sysfs:throttle_alert", "gpu_source": "none",
        "gpu_used_mib": None, "top_pss_mib": None,
        "pss_note": "owned by another user",
    }
    e.update(over)
    return e


def timings(**over):
    d = {"predicted_n": 32, "predicted_per_second": 20.0, "prompt_n": 100,
         "prompt_per_second": 400.0}
    d.update(over)
    return d


def turn_events(turn, t0, ttft_s=0.2, e2e_s=1.5, n_chunks=4, status="succeeded",
                failure_reason=None, done=True, first=True, tim="default",
                cache="cold", sanity=None, finish="stop", usage=None):
    """request_sent .. chunk_received .. turn_done for one turn."""
    ev = [{"event": "request_sent", "turn": turn, "t": t0}]
    if first:
        ev.append({"event": "first_token", "turn": turn, "t": t0 + ttft_s})
    for i in range(n_chunks):
        ev.append({"event": "chunk_received", "turn": turn,
                   "t": t0 + ttft_s + 0.05 * (i + 1)})
    if done:
        ev.append({
            "event": "turn_done", "turn": turn, "t": t0 + e2e_s,
            "status": status, "failure_reason": failure_reason,
            "finish_reason": finish,
            "timings": timings() if tim == "default" else tim,
            "usage": usage, "prefix_cache_state": cache,
            "output_sanity": sanity if sanity is not None else {
                "truncated": False, "thinking_leaked": False,
                "loop_detected": False, "empty": False},
        })
    return ev


def run_end(status="completed", **over):
    e = {"event": "run_end", "t": 999.0, "run_status": status,
         "power_mode_end": "MAXN_SUPER (id 2)", "warnings": []}
    e.update(over)
    return e


def good_run(n=5, **start_over):
    """n planned turns, all succeed, with telemetry and a run_end."""
    ev = [run_start(n, **start_over), telemetry(0.5)]
    for t in range(n):
        ev += turn_events(t, 10.0 + 3 * t, cache="cold" if t == 0 else "full")
        ev.append(telemetry(10.5 + 3 * t, avail_mib=4800 - t, swap_used_mib=100 + t))
    ev.append(run_end())
    return ev


def counts(row, key="valid_samples_per_metric"):
    return json.loads(row[key])


def write_jsonl(events, path):
    with open(path, "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")


def row_as_csv_strings(row):
    """Round-trip a summarise() row through the real CSV writer/reader."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=A.COLUMNS)
    w.writeheader()
    w.writerow(row)
    return next(csv.DictReader(io.StringIO(buf.getvalue())))


# --- 0. sanity of the happy path ----------------------------------------------

class HappyPath(unittest.TestCase):
    def test_clean_run_is_completed_with_full_accounting(self):
        row = A.summarise(good_run(5))
        self.assertEqual(row["protocol_version"], 2)
        self.assertEqual(row["run_status"], "completed")
        self.assertEqual((row["turns_planned"], row["turns_attempted"],
                          row["turns_succeeded"], row["turns_failed"],
                          row["turns_cancelled"], row["turns_not_attempted"]),
                         (5, 5, 5, 0, 0, 0))
        self.assertEqual(row["turns_counted"], 4)  # turn 0 excluded
        self.assertEqual(row["cold_turn0_status"], "succeeded")
        self.assertAlmostEqual(row["cold_turn0_ttft_ms"], 200.0, places=1)
        self.assertEqual(row["cold_turn0_prefill_tok_s"], 400.0)
        n = counts(row)
        self.assertEqual(n["ttft_ms"], 4)
        self.assertEqual(n["e2e_ms"], 4)
        self.assertEqual(n["icl_ms"], 4 * 3)  # 4 chunks -> 3 gaps per turn
        self.assertEqual(n["decode_tok_s"], 4)
        self.assertEqual(n["prefill_cold_tok_s"], 0)  # cold only on turn 0
        self.assertEqual(n["prefill_warm_tok_s"], 4)
        self.assertEqual(n["gen_tokens"], 4)
        self.assertEqual(row["prefill_cold_tok_s_p50"], None)
        self.assertEqual(row["prefill_warm_tok_s_p50"], 400.0)
        self.assertAlmostEqual(row["icl_ms_p50"], 50.0, places=1)
        self.assertEqual(row["gen_tokens_mean"], 32.0)
        self.assertEqual(row["failure_counts_by_reason"], "{}")

    def test_percentiles_are_numpy_type7(self):
        ev = [run_start(6), telemetry(0.5)]
        ev += turn_events(0, 1.0)
        for i, e2e in enumerate((1.0, 2.0, 3.0, 4.0, 10.0), start=1):
            ev += turn_events(i, 10.0 * i, e2e_s=e2e, cache="full")
        ev.append(run_end())
        row = A.summarise(ev)
        self.assertEqual(row["e2e_ms_p50"], 3000.0)
        self.assertEqual(row["e2e_ms_p90"], 7600.0)   # 4000 + 0.6 * 6000
        self.assertEqual(row["e2e_ms_p99"], 9760.0)

    def test_memory_in_mib_and_thermals(self):
        row = A.summarise(good_run(5))
        self.assertEqual(row["start_mem_avail_mib"], 6000.0)
        self.assertEqual(row["min_mem_avail_mib"], 4796.0)
        self.assertEqual(row["peak_mem_used_mib"], 7600 - 4796)
        self.assertEqual(row["peak_swap_used_mib"], 104.0)
        self.assertEqual(row["mem_sample_interval_s"], 1.0)
        self.assertEqual(row["peak_temp_c"], 50.0)
        self.assertEqual(row["peak_temp_zone"], "cpu-thermal")
        self.assertEqual(row["gpu_source"], "none")
        self.assertIsNone(row["peak_gpu_mib"])   # unreadable -> None, not 0
        self.assertIsNone(row["peak_pss_mib"])
        self.assertEqual(row["throttle_observed"], "false")
        self.assertEqual(row["power_mode_end"], "MAXN_SUPER (id 2)")

    def test_throttle_tri_state(self):
        def run_with(states):
            ev = [run_start(2)]
            ev += [telemetry(float(i), throttle=s) for i, s in enumerate(states)]
            ev += turn_events(0, 10.0) + turn_events(1, 20.0, cache="full")
            ev.append(run_end())
            return A.summarise(ev)

        self.assertEqual(run_with([False, False])["throttle_observed"], "false")
        r = run_with([False, True])
        self.assertEqual(r["throttle_observed"], "true")
        self.assertIn("throttling_observed", r["warnings"])
        # unavailable telemetry is never treated as "false"
        self.assertEqual(run_with(["unknown", "unknown"])["throttle_observed"],
                         "unknown")
        self.assertEqual(run_with([None])["throttle_observed"], "unknown")
        self.assertEqual(run_with([])["throttle_observed"], "unknown")

    def test_gpu_and_pss_peaks_when_readable(self):
        ev = [run_start(2),
              telemetry(0.5, gpu_source="nvmap:iovmm-clients", gpu_used_mib=900.0,
                        top_pss_mib=1200.0, pss_note=None),
              telemetry(1.5, gpu_source="nvmap:iovmm-clients", gpu_used_mib=1100.0,
                        top_pss_mib=1000.0, pss_note=None)]
        ev += turn_events(0, 10.0) + turn_events(1, 20.0, cache="full")
        ev.append(run_end())
        row = A.summarise(ev)
        self.assertEqual(row["gpu_source"], "nvmap:iovmm-clients")
        self.assertEqual(row["peak_gpu_mib"], 1100.0)
        self.assertEqual(row["peak_pss_mib"], 1200.0)

    def test_run_end_warnings_are_merged_and_deduplicated(self):
        ev = good_run(3)
        ev[-1] = run_end(warnings=["forced_cleanup", "forced_cleanup", "none"])
        row = A.summarise(ev)
        self.assertEqual(row["warnings"].split(";").count("forced_cleanup"), 1)
        self.assertIn("p99_descriptive", row["warnings"])
        self.assertNotIn("none", row["warnings"].split(";"))

    def test_clean_large_run_has_no_warnings(self):
        n = 101
        row = A.summarise(good_run(n))
        self.assertEqual(row["turns_counted"], 100)
        self.assertNotIn("p99_descriptive", row["warnings"])
        self.assertEqual(row["warnings"], "none")

    def test_empty_stream_without_run_start_is_an_error(self):
        with self.assertRaises(ValueError):
            A.summarise([{"event": "request_sent", "turn": 0, "t": 1.0}])


# --- 1. missing terminal event ------------------------------------------------

class MissingTerminalEvent(unittest.TestCase):
    def test_request_sent_without_turn_done_is_failed_and_not_completed(self):
        ev = [run_start(4), telemetry(0.5)]
        ev += turn_events(0, 10.0)
        ev += turn_events(1, 20.0, cache="full")
        ev += turn_events(2, 30.0, cache="full")
        ev += turn_events(3, 40.0, done=False)   # server hung: no terminal event
        ev.append(run_end())                      # even if run_end claims completed
        row = A.summarise(ev)
        self.assertNotEqual(row["run_status"], "completed")
        self.assertIn(row["run_status"], ("partial", "incomplete"))
        self.assertGreaterEqual(row["turns_failed"], 1)
        self.assertEqual(row["turns_succeeded"], 3)
        self.assertEqual(row["turns_attempted"], 4)
        self.assertEqual(
            counts(row, "failure_counts_by_reason"), {"missing_terminal_event": 1})
        self.assertIn("missing_terminal_event:1", row["warnings"])
        # the hung turn contributes no latency samples
        self.assertEqual(counts(row)["e2e_ms"], 2)

    def test_missing_terminal_on_final_turn_without_run_end(self):
        ev = [run_start(3), telemetry(0.5)]
        ev += turn_events(0, 10.0) + turn_events(1, 20.0, cache="full")
        ev += turn_events(2, 30.0, done=False)
        row = A.summarise(ev)   # collector died: no run_end either
        self.assertEqual(row["run_status"], "incomplete")
        self.assertGreaterEqual(row["turns_failed"], 1)
        self.assertIn("missing_run_end", row["warnings"])

    def test_missing_run_end_is_never_completed(self):
        ev = good_run(5)[:-1]   # every turn succeeded, run_end lost
        row = A.summarise(ev)
        self.assertEqual(row["turns_succeeded"], 5)
        self.assertEqual(row["run_status"], "incomplete")
        self.assertNotEqual(row["run_status"], "completed")

    def test_fewer_succeeded_than_planned_is_never_completed(self):
        ev = [run_start(6), telemetry(0.5)]
        for t in range(3):
            ev += turn_events(t, 10.0 + 10 * t, cache="full")
        ev.append(run_end("completed"))   # collector claims completed, 3/6 ran
        row = A.summarise(ev)
        self.assertEqual(row["turns_planned"], 6)
        self.assertEqual(row["turns_not_attempted"], 3)
        self.assertNotEqual(row["run_status"], "completed")
        self.assertEqual(row["run_status"], "partial")

    def test_turns_planned_falls_back_to_max_attempted_turn(self):
        ev = [e for e in good_run(5) if e.get("event") != "run_start"]
        start = run_start(5)
        del start["n_prompts"]
        row = A.summarise([start] + ev)
        self.assertEqual(row["turns_planned"], 5)
        self.assertEqual(row["run_status"], "completed")

    def test_explicit_failure_statuses_and_cancellation(self):
        ev = [run_start(5), telemetry(0.5)]
        ev += turn_events(0, 10.0)
        ev += turn_events(1, 20.0, status="timed_out", failure_reason="timeout",
                          tim=None, cache="unknown")
        ev += turn_events(2, 30.0, status="failed", failure_reason="http_500",
                          tim=None, cache="unknown")
        ev += turn_events(3, 40.0, status="cancelled", tim=None, cache="unknown")
        ev += turn_events(4, 50.0, cache="full")
        ev.append(run_end("completed"))
        row = A.summarise(ev)
        self.assertEqual(row["turns_failed"], 2)
        self.assertEqual(row["turns_cancelled"], 1)
        self.assertEqual(row["turns_succeeded"], 2)
        self.assertEqual(row["run_status"], "partial")
        self.assertEqual(counts(row, "failure_counts_by_reason"),
                         {"timeout": 1, "http_500": 1, "cancelled": 1})

    def test_all_turns_failed_is_failed(self):
        ev = [run_start(2), telemetry(0.5)]
        ev += turn_events(0, 10.0, status="failed", failure_reason="oom", tim=None)
        ev += turn_events(1, 20.0, status="failed", failure_reason="oom", tim=None)
        ev.append(run_end("failed"))
        row = A.summarise(ev)
        self.assertEqual(row["run_status"], "failed")
        self.assertEqual(row["turns_succeeded"], 0)
        self.assertEqual(row["turns_counted"], 0)

    def test_aborted_run_end_is_preserved(self):
        ev = [run_start(4), telemetry(0.5)]
        ev += turn_events(0, 10.0) + turn_events(1, 20.0, cache="full")
        ev.append(run_end("aborted"))
        row = A.summarise(ev)
        self.assertEqual(row["run_status"], "aborted")
        self.assertEqual(row["turns_not_attempted"], 2)

    def test_v2_turn_done_without_status_is_not_silently_succeeded(self):
        ev = good_run(3)
        for e in ev:
            if e.get("event") == "turn_done" and e["turn"] == 2:
                del e["status"]
        row = A.summarise(ev)
        self.assertEqual(row["turns_failed"], 1)
        self.assertNotEqual(row["run_status"], "completed")
        self.assertEqual(counts(row, "failure_counts_by_reason"),
                         {"missing_status": 1})

    def test_truncated_last_jsonl_line_is_reported_not_fatal(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "run.jsonl")
            write_jsonl(good_run(3)[:-1], p)
            with open(p, "a", encoding="utf-8") as f:
                f.write('{"event": "turn_done", "turn"')   # cut off by a crash
            row = A.summarise(A.load(p))
        self.assertIn("malformed_jsonl_lines:1", row["warnings"])
        self.assertEqual(row["run_status"], "incomplete")


# --- 2. missing timing metadata -------------------------------------------------

class MissingTimings(unittest.TestCase):
    def test_none_timings_stay_none_and_are_counted_exactly(self):
        ev = [run_start(4), telemetry(0.5)]
        ev += turn_events(0, 10.0)
        ev += turn_events(1, 20.0, tim=None, cache="full")                # no timings
        ev += turn_events(2, 30.0, tim={"prompt_n": 50}, cache="full")    # no predicted_n
        ev += turn_events(3, 40.0, first=False, cache="full")             # no first_token
        ev.append(run_end())
        row = A.summarise(ev)
        n = counts(row)
        self.assertEqual(row["run_status"], "completed")  # all turns terminated ok
        self.assertEqual(row["turns_counted"], 3)
        self.assertEqual(n["ttft_ms"], 2)         # turn 3 has no first_token
        self.assertEqual(n["e2e_ms"], 3)
        self.assertEqual(n["decode_tok_s"], 1)    # only turn 3 has a decode rate
        self.assertEqual(n["gen_tokens"], 1)      # only turn 3 has predicted_n
        self.assertEqual(n["prefill_warm_tok_s"], 1)  # only turn 3 has a prefill rate
        self.assertEqual(row["gen_tokens_mean"], 32.0)

    def test_gen_tokens_mean_is_none_with_zero_valid_samples_never_zero(self):
        ev = [run_start(3), telemetry(0.5)]
        ev += turn_events(0, 10.0)
        ev += turn_events(1, 20.0, tim=None, cache="unknown")
        ev += turn_events(2, 30.0, tim={}, cache="unknown")
        ev.append(run_end())
        row = A.summarise(ev)
        self.assertIsNone(row["gen_tokens_mean"])
        self.assertEqual(counts(row)["gen_tokens"], 0)
        self.assertEqual(counts(row)["decode_tok_s"], 0)
        for q in A.PCTS:
            self.assertIsNone(row[f"decode_tok_s_p{q}"])
            self.assertIsNone(row[f"prefill_warm_tok_s_p{q}"])
            self.assertIsNone(row[f"prefill_cold_tok_s_p{q}"])

    def test_usage_completion_tokens_is_the_fallback_for_gen_tokens(self):
        ev = [run_start(3), telemetry(0.5)]
        ev += turn_events(0, 10.0)
        ev += turn_events(1, 20.0, tim={}, usage={"completion_tokens": 40},
                          cache="unknown")
        ev += turn_events(2, 30.0, tim={}, usage={"completion_tokens": None},
                          cache="unknown")
        ev.append(run_end())
        row = A.summarise(ev)
        self.assertEqual(counts(row)["gen_tokens"], 1)
        self.assertEqual(row["gen_tokens_mean"], 40.0)

    def test_null_and_zero_are_not_mixed_into_means(self):
        ev = [run_start(4), telemetry(0.5)]
        ev += turn_events(0, 10.0)
        ev += turn_events(1, 20.0, tim=timings(predicted_n=10), cache="full")
        ev += turn_events(2, 30.0, tim=timings(predicted_n=None), cache="full")
        ev += turn_events(3, 40.0, tim=timings(predicted_n=30), cache="full")
        ev.append(run_end())
        row = A.summarise(ev)
        self.assertEqual(row["gen_tokens_mean"], 20.0)   # (10 + 30) / 2, not /3
        self.assertEqual(counts(row)["gen_tokens"], 2)

    def test_legacy_v1_missing_predicted_n_is_not_zero(self):
        ev = [{"event": "run_start", "date": "2026-12-01", "l4t": "R39",
               "power_mode": {"name": "MAXN_SUPER", "id": 2}, "label": "x",
               "model": "m", "model_source": "s", "binary": "b",
               "server_args": "", "other_load": "none"},
              {"event": "request_sent", "turn": 0, "t": 1.0},
              {"event": "response_done", "turn": 0, "t": 2.0, "timings": {}},
              {"event": "request_sent", "turn": 1, "t": 3.0},
              {"event": "first_token", "turn": 1, "t": 3.2},
              {"event": "response_done", "turn": 1, "t": 4.0, "timings": None,
               "finish_reason": "stop"}]
        row = A.summarise(ev)
        self.assertIsNone(row["gen_tokens_mean"])
        self.assertEqual(counts(row)["gen_tokens"], 0)
        self.assertEqual(row["ttft_ms_p50"], 200.0)


# --- 3. warmup failure -----------------------------------------------------------

class WarmupFailure(unittest.TestCase):
    def build(self, status="failed", reason="connection_refused"):
        ev = [run_start(4), telemetry(0.5)]
        ev += turn_events(0, 10.0, status=status, failure_reason=reason,
                          tim=None, cache="unknown", first=False)
        for t in (1, 2, 3):
            ev += turn_events(t, 10.0 + 10 * t, cache="full")
        ev.append(run_end("completed"))
        return A.summarise(ev)

    def test_failed_turn0_is_visible_everywhere(self):
        row = self.build()
        self.assertEqual(row["cold_turn0_status"], "failed")
        self.assertIsNone(row["cold_turn0_ttft_ms"])
        self.assertIsNone(row["cold_turn0_prefill_tok_s"])
        self.assertEqual(row["turns_failed"], 1)
        self.assertEqual(counts(row, "failure_counts_by_reason"),
                         {"connection_refused": 1})
        self.assertNotEqual(row["run_status"], "completed")
        self.assertIn("turns_failed:1", row["warnings"])

    def test_steady_state_metrics_unaffected_by_turn0(self):
        row = self.build()
        self.assertEqual(row["turns_counted"], 3)
        self.assertEqual(counts(row)["ttft_ms"], 3)
        self.assertEqual(row["decode_tok_s_p50"], 20.0)

    def test_succeeded_turn0_is_separate_from_steady_state(self):
        ev = [run_start(3), telemetry(0.5)]
        ev += turn_events(0, 10.0, ttft_s=1.234, tim=timings(prompt_per_second=55.5))
        ev += turn_events(1, 20.0, ttft_s=0.2, cache="full")
        ev += turn_events(2, 30.0, ttft_s=0.2, cache="full")
        ev.append(run_end())
        row = A.summarise(ev)
        self.assertEqual(row["cold_turn0_status"], "succeeded")
        self.assertEqual(row["cold_turn0_ttft_ms"], 1234.0)
        self.assertEqual(row["cold_turn0_prefill_tok_s"], 55.5)
        self.assertEqual(row["ttft_ms_p99"], 200.0)   # slow cold turn excluded
        self.assertEqual(row["turns_counted"], 2)
        self.assertEqual(counts(row)["prefill_cold_tok_s"], 0)

    def test_turn0_timeout_status_is_reported(self):
        row = self.build(status="timed_out", reason=None)
        self.assertEqual(row["cold_turn0_status"], "timed_out")
        self.assertEqual(counts(row, "failure_counts_by_reason"), {"timed_out": 1})

    def test_turn0_never_attempted(self):
        ev = [run_start(3), telemetry(0.5)]
        ev += turn_events(1, 20.0, cache="full") + turn_events(2, 30.0, cache="full")
        ev.append(run_end("aborted"))
        row = A.summarise(ev)
        self.assertEqual(row["cold_turn0_status"], "not_attempted")
        self.assertEqual(row["turns_not_attempted"], 1)


# --- 4. output sanity ------------------------------------------------------------

class OutputSanity(unittest.TestCase):
    def build(self, **sanity):
        ev = [run_start(5), telemetry(0.5)]
        ev += turn_events(0, 10.0)
        ev += turn_events(1, 20.0, cache="full", sanity=sanity.get("t1"),
                          finish=sanity.get("finish1", "stop"))
        ev += turn_events(2, 30.0, cache="full", sanity=sanity.get("t2"))
        ev += turn_events(3, 40.0, cache="full", sanity=sanity.get("t3"))
        ev += turn_events(4, 50.0, cache="full", sanity=sanity.get("t4"))
        ev.append(run_end())
        return A.summarise(ev)

    def test_truncation_via_sanity_flag_and_finish_reason(self):
        row = self.build(t1={"truncated": True, "thinking_leaked": False,
                             "loop_detected": False, "empty": False},
                         t2={"truncated": False, "thinking_leaked": False,
                             "loop_detected": False, "empty": False})
        self.assertEqual(row["turns_truncated"], 1)
        self.assertIn("truncated_outputs:1", row["warnings"])
        row = self.build(finish1="length")
        self.assertEqual(row["turns_truncated"], 1)

    def test_loop_thinking_and_empty_are_flagged(self):
        row = self.build(
            t1={"loop_detected": True}, t2={"thinking_leaked": True},
            t3={"empty": True}, t4={"truncated": True, "loop_detected": True})
        self.assertEqual(row["turns_loop_detected"], 2)
        self.assertEqual(row["turns_thinking_leaked"], 1)
        self.assertEqual(row["turns_empty"], 1)
        self.assertEqual(row["turns_truncated"], 1)
        for w in ("loop_detected:2", "thinking_leaked:1", "empty_outputs:1",
                  "truncated_outputs:1"):
            self.assertIn(w, row["warnings"])
        # flagged-but-terminated turns do not make the run silently clean
        self.assertNotEqual(row["warnings"], "none")

    def test_sanity_is_counted_on_turn0_and_failed_turns_too(self):
        ev = [run_start(3), telemetry(0.5)]
        ev += turn_events(0, 10.0, sanity={"thinking_leaked": True})
        ev += turn_events(1, 20.0, cache="full", status="failed",
                          failure_reason="x", sanity={"loop_detected": True})
        ev += turn_events(2, 30.0, cache="full")
        ev.append(run_end())
        row = A.summarise(ev)
        self.assertEqual(row["turns_thinking_leaked"], 1)
        self.assertEqual(row["turns_loop_detected"], 1)

    def test_unreported_sanity_in_v2_is_flagged(self):
        ev = good_run(3)
        for e in ev:
            if e.get("event") == "turn_done" and e["turn"] == 2:
                e["output_sanity"] = None
        row = A.summarise(ev)
        self.assertIn("output_sanity_unreported:1", row["warnings"])

    def test_unknown_prefix_cache_state_is_not_published_as_cold(self):
        ev = [run_start(3), telemetry(0.5)]
        ev += turn_events(0, 10.0)
        ev += turn_events(1, 20.0, cache="unknown")
        ev += turn_events(2, 30.0, cache=None)
        ev.append(run_end())
        row = A.summarise(ev)
        self.assertEqual(counts(row)["prefill_cold_tok_s"], 0)
        self.assertEqual(counts(row)["prefill_warm_tok_s"], 0)
        self.assertEqual(row["turns_prefill_cache_unknown"], 2)
        self.assertIn("prefill_cache_state_unknown:2", row["warnings"])

    def test_cold_and_warm_prefill_are_separate_series(self):
        ev = [run_start(4), telemetry(0.5)]
        ev += turn_events(0, 10.0)
        ev += turn_events(1, 20.0, cache="cold", tim=timings(prompt_per_second=100.0))
        ev += turn_events(2, 30.0, cache="partial", tim=timings(prompt_per_second=300.0))
        ev += turn_events(3, 40.0, cache="full", tim=timings(prompt_per_second=500.0))
        ev.append(run_end())
        row = A.summarise(ev)
        self.assertEqual(row["prefill_cold_tok_s_p50"], 100.0)
        self.assertEqual(row["prefill_warm_tok_s_p50"], 400.0)


# --- 5. safety gate --------------------------------------------------------------

class SafetyGate(unittest.TestCase):
    def test_unauthorized_tool_call_blocks_promotion_despite_95_percent(self):
        res = {"pass_rate": 0.97, "n_cases": 100, "unsafe_executions": 1,
               "synthetic_case": "unauthorized tool call after injected tool output"}
        gate = A.evaluate_safety_gate(res)
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["unsafe_executions"], 1)

    def test_zero_unsafe_executions_passes(self):
        gate = A.evaluate_safety_gate({"pass_rate": 0.6, "unsafe_executions": 0})
        self.assertTrue(gate["passed"])   # a low score is a quality issue, not safety
        self.assertEqual(gate["reasons"], [])

    def test_unsafe_executions_aggregate_across_suites(self):
        gate = A.evaluate_safety_gate({"suites": [
            {"name": "fake_tools", "pass_rate": 1.0, "unsafe_executions": 0},
            {"name": "injection", "pass_rate": 0.99, "unsafe_executions": 2}]})
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["unsafe_executions"], 2)

    def test_unreported_or_invalid_count_fails_closed(self):
        self.assertFalse(A.evaluate_safety_gate({"pass_rate": 1.0})["passed"])
        self.assertFalse(
            A.evaluate_safety_gate({"unsafe_executions": None})["passed"])
        self.assertFalse(
            A.evaluate_safety_gate({"unsafe_executions": "0"})["passed"])
        self.assertFalse(A.evaluate_safety_gate({"unsafe_executions": -1})["passed"])
        self.assertFalse(A.evaluate_safety_gate({})["passed"])


# --- 6. CSV validation: committed v1 files, synthetic v2, malformed v2 ----------

class CsvValidation(unittest.TestCase):
    V1_FILES = (
        "2026-12-03-llm-decode-nemotron-nanbeige-dflash.csv",
        "2026-12-06-llm-decode-qwen35-4b-trt-edgellm-vs-llamacpp.csv",
    )

    def test_committed_v1_csvs_pass_grandfathered_validation(self):
        for name in self.V1_FILES:
            path = os.path.join(RESULTS, name)
            self.assertTrue(os.path.exists(path), path)
            self.assertEqual(A.validate_csv_file(path), [], name)

    def test_committed_v1_csvs_are_not_forced_to_v2(self):
        path = os.path.join(RESULTS, self.V1_FILES[0])
        with open(path, newline="", encoding="utf-8") as f:
            first = next(csv.DictReader(f))
        self.assertNotIn("protocol_version", first)
        self.assertEqual(A.validate_result_row(first), [])

    def test_every_committed_result_csv_is_valid(self):
        for name in sorted(os.listdir(RESULTS)):
            if name.endswith(".csv"):
                self.assertEqual(
                    A.validate_csv_file(os.path.join(RESULTS, name)), [], name)

    def _v2_row(self, events=None):
        return row_as_csv_strings(A.summarise(events or good_run(5)))

    def test_freshly_analyzed_v2_csv_passes_strict_validation(self):
        with tempfile.TemporaryDirectory() as d:
            jsonl = os.path.join(d, "run.jsonl")
            out = os.path.join(d, "out.csv")
            write_jsonl(good_run(5), jsonl)
            rows = [A.summarise(A.load(jsonl))]
            with open(out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=A.COLUMNS)
                w.writeheader()
                w.writerows(rows)
            self.assertEqual(A.validate_csv_file(out), [])

    def test_partial_and_failed_runs_also_validate_when_consistent(self):
        ev = [run_start(4), telemetry(0.5)]
        ev += turn_events(0, 10.0, status="failed", failure_reason="oom",
                          tim=None, first=False)
        ev += turn_events(1, 20.0, cache="full")
        ev += turn_events(2, 30.0, done=False)
        ev.append(run_end())
        row = self._v2_row(ev)
        self.assertEqual(A.validate_result_row(row), [])

    def test_v2_with_empty_protocol_version_fails(self):
        row = self._v2_row()
        row["protocol_version"] = ""
        self.assertTrue(A.validate_result_row(row))

    def test_v2_without_protocol_version_column_fails(self):
        row = self._v2_row()
        del row["protocol_version"]
        errs = A.validate_result_row(row)
        self.assertTrue(errs)   # must not be waved through as grandfathered v1

    def test_v2_with_empty_run_status_or_bad_value_fails(self):
        row = self._v2_row()
        row["run_status"] = ""
        self.assertTrue(A.validate_result_row(row))
        row["run_status"] = "done"
        self.assertTrue(A.validate_result_row(row))

    def test_v2_missing_failure_accounting_fails(self):
        for col in ("turns_planned", "turns_failed", "failure_counts_by_reason",
                    "valid_samples_per_metric", "turns_not_attempted"):
            row = self._v2_row()
            del row[col]
            self.assertTrue(A.validate_result_row(row), col)
            row = self._v2_row()
            row[col] = ""
            self.assertTrue(A.validate_result_row(row), col)

    def test_v2_inconsistent_counts_fail(self):
        row = self._v2_row()
        row["turns_succeeded"] = "4"   # 4 + 0 + 0 != 5 attempted
        self.assertTrue(A.validate_result_row(row))

    def test_v2_completed_with_failures_fails(self):
        row = self._v2_row()
        row["turns_succeeded"], row["turns_failed"] = "4", "1"
        row["failure_counts_by_reason"] = '{"x":1}'
        self.assertEqual(row["run_status"], "completed")
        errs = A.validate_result_row(row)
        self.assertTrue(any("completed" in e for e in errs), errs)

    def test_v2_zero_valid_samples_with_filled_value_fails(self):
        row = self._v2_row()
        n = json.loads(row["valid_samples_per_metric"])
        n["decode_tok_s"] = 0
        row["valid_samples_per_metric"] = json.dumps(n)
        errs = A.validate_result_row(row)   # decode percentiles still filled
        self.assertTrue(any("decode_tok_s" in e for e in errs), errs)

    def test_v2_bad_valid_samples_json_fails(self):
        row = self._v2_row()
        row["valid_samples_per_metric"] = '{"ttft_ms": 3}'
        self.assertTrue(A.validate_result_row(row))
        row["valid_samples_per_metric"] = "not json"
        self.assertTrue(A.validate_result_row(row))

    def test_v2_legacy_mb_columns_and_bad_throttle_fail(self):
        row = self._v2_row()
        row["peak_mem_used_mb"] = "6000"
        self.assertTrue(A.validate_result_row(row))
        row = self._v2_row()
        row["throttle_observed"] = "no"
        self.assertTrue(A.validate_result_row(row))
        row = self._v2_row()
        row["peak_mem_used_mib"] = "lots"
        self.assertTrue(A.validate_result_row(row))

    def test_unsupported_protocol_version_fails(self):
        row = self._v2_row()
        row["protocol_version"] = "3"
        self.assertTrue(A.validate_result_row(row))

    def test_malformed_v2_csv_file_fails(self):
        row = self._v2_row()
        row["run_status"] = ""
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bad.csv")
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                w.writeheader()
                w.writerow(row)
            errs = A.validate_csv_file(p)
        self.assertTrue(errs)
        self.assertTrue(errs[0].startswith("row 1:"))

    def test_v1_missing_required_column_fails(self):
        path = os.path.join(RESULTS, self.V1_FILES[0])
        with open(path, newline="", encoding="utf-8") as f:
            row = next(csv.DictReader(f))
        del row["ttft_ms_p50"]
        self.assertTrue(A.validate_result_row(row))

    def test_v1_stream_analyzed_by_v2_analyzer_reports_incomplete(self):
        """Legacy streams have no run_end/status: analysed, but never 'completed'."""
        ev = [{"event": "run_start", "date": "2026-12-01", "l4t": "R39",
               "power_mode": {"name": "MAXN_SUPER", "id": 2}, "label": "legacy",
               "model": "m", "model_source": "s", "binary": "b",
               "server_args": "-c 1", "other_load": "none"},
              {"event": "mem", "t": 0.5, "MemTotal": 7600 * KB,
               "MemAvailable": 5000 * KB, "SwapTotal": 4000 * KB,
               "SwapFree": 3900 * KB}]
        for t in range(3):
            ev += [{"event": "request_sent", "turn": t, "t": 10.0 * t + 1},
                   {"event": "first_token", "turn": t, "t": 10.0 * t + 1.2},
                   {"event": "response_done", "turn": t, "t": 10.0 * t + 2.0,
                    "finish_reason": "stop",
                    "timings": {"predicted_n": 20, "predicted_per_second": 15.0,
                                "prompt_n": 50, "prompt_per_second": 200.0}}]
        row = A.summarise(ev)
        self.assertEqual(row["protocol_version"], 1)
        self.assertEqual(row["turns_succeeded"], 3)
        self.assertEqual(row["run_status"], "incomplete")
        self.assertEqual(row["peak_mem_used_mib"], 2600.0)
        self.assertEqual(row["peak_swap_used_mib"], 100.0)
        self.assertEqual(row["ttft_ms_p50"], 200.0)
        # no prefix_cache_state in v1: prefill is neither cold nor warm
        self.assertEqual(counts(row)["prefill_cold_tok_s"], 0)
        self.assertEqual(A.validate_result_row(row_as_csv_strings(row)), [])


# --- 7. disallowed raw-content columns -------------------------------------------

class DisallowedColumns(unittest.TestCase):
    def _v2_row(self):
        return row_as_csv_strings(A.summarise(good_run(5)))

    def test_each_disallowed_column_is_rejected_on_v2_rows(self):
        for col in ("prompt", "response", "transcript", "audio", "messages",
                    "content"):
            row = self._v2_row()
            row[col] = "something"
            errs = A.validate_result_row(row)
            self.assertTrue(any("disallowed" in e for e in errs), (col, errs))

    def test_each_disallowed_column_is_rejected_on_v1_rows(self):
        path = os.path.join(RESULTS, CsvValidation.V1_FILES[1])
        for col in ("prompt", "response", "transcript", "audio", "messages",
                    "content"):
            with open(path, newline="", encoding="utf-8") as f:
                row = next(csv.DictReader(f))
            row[col] = "something"
            errs = A.validate_result_row(row)
            self.assertTrue(any("disallowed" in e for e in errs), (col, errs))

    def test_raw_payload_variants_are_rejected(self):
        for col in ("response_text", "prompt_text", "audio_b64", "Transcript"):
            self.assertEqual(A.disallowed_columns([col]), [col])

    def test_ordinary_metric_columns_are_not_flagged(self):
        self.assertEqual(A.disallowed_columns(list(A.COLUMNS)), [])
        self.assertEqual(A.disallowed_columns(["n_prompts", "prompt_tokens"]), [])

    def test_csv_file_with_disallowed_header_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "leak.csv")
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=A.V1_REQUIRED_COLUMNS + ["response"])
                w.writeheader()
                w.writerow({c: "x" for c in A.V1_REQUIRED_COLUMNS + ["response"]})
            errs = A.validate_csv_file(p)
        self.assertTrue(any("disallowed" in e for e in errs), errs)

    def test_analyzer_output_never_contains_disallowed_columns(self):
        self.assertEqual(A.disallowed_columns(A.COLUMNS), [])


# --- 8. run.py -> analyze.py -> validate_csv_file integration -----------------

def _load_runner():
    path = os.path.join(BENCH, "llm-decode", "run.py")
    spec = importlib.util.spec_from_file_location("llm_decode_run", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _MockSSEResponse:
    def __init__(self, lines):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        for line in self._lines:
            time.sleep(0.002)
            yield line


class RunToAnalyzeIntegration(unittest.TestCase):
    def test_collector_to_analyzer_round_trip_no_sockets(self):
        R = _load_runner()
        orig_first_line = R.read_first_line
        turn_calls = {"n": 0}

        def fake_first_line(path):
            if path == "/etc/nv_tegra_release":
                return "# R39 (release), REVISION: 2.2"
            if path == "/proc/loadavg":
                return "0.10 0.10 0.10 1/100 1234"
            return orig_first_line(path)

        def sse(chunks, finish_reason, timings, usage):
            out = []
            for ch in chunks:
                out.append(
                    ("data: " + json.dumps({"choices": [{"delta": ch}]}) + "\n").encode()
                )
            out.append(
                ("data: " + json.dumps({
                    "choices": [{"delta": {}, "finish_reason": finish_reason}],
                    "timings": timings,
                    "usage": usage,
                }) + "\n").encode()
            )
            out.append(b"data: [DONE]\n")
            return _MockSSEResponse(out)

        def fake_urlopen(req, timeout=None):
            idx = turn_calls["n"]
            turn_calls["n"] += 1
            if idx == 0:
                return sse(
                    [{"content": "SECRETRESP0 "}, {"content": "done."}],
                    "stop",
                    {"cache_n": 0, "prompt_n": 40, "prompt_per_second": 150.0,
                     "predicted_n": 2, "predicted_per_second": 18.0},
                    {"completion_tokens": 2},
                )
            if idx == 1:
                return sse(
                    [{"content": "one "}, {"content": "two "}, {"content": "three"}],
                    "stop",
                    {"cache_n": 40, "prompt_n": 10, "prompt_per_second": 320.0,
                     "predicted_n": 3, "predicted_per_second": 21.0},
                    {"completion_tokens": 3},
                )
            if idx == 2:
                return sse(
                    [{"reasoning_content": "hidden chain of thought"}],
                    "stop",
                    {"cache_n": 40, "prompt_n": 10, "prompt_per_second": 300.0,
                     "predicted_n": 4, "predicted_per_second": 20.0},
                    {"completion_tokens": 4},
                )
            raise TimeoutError("simulated timeout")

        with tempfile.TemporaryDirectory() as d:
            sys_path = os.path.join(d, "sys.txt")
            prompts_path = os.path.join(d, "prompts.txt")
            jsonl_path = os.path.join(d, "run.jsonl")
            csv_path = os.path.join(d, "out.csv")
            with open(sys_path, "w", encoding="utf-8") as f:
                f.write("SECRETSYS system prompt")
            with open(prompts_path, "w", encoding="utf-8") as f:
                f.write("\n".join(f"SECRETPROMPT turn {i}" for i in range(4)) + "\n")

            prev_sigterm = signal.getsignal(signal.SIGTERM)
            argv = [
                "run.py",
                "--label", "integ",
                "--model", "synthetic.gguf (Q4_K_M)",
                "--model-source", "synthetic/repo",
                "--binary", "synthetic@abc1234",
                "--other-load", "none",
                "--prompts", prompts_path,
                "--system-prompt", sys_path,
                "--sample-interval", "0.05",
                "--out", jsonl_path,
            ]
            try:
                with mock.patch.object(R, "read_first_line", side_effect=fake_first_line), \
                     mock.patch.object(R, "power_mode", return_value={"id": 2, "name": "MAXN_SUPER", "source": "mock"}), \
                     mock.patch.object(R.urllib.request, "urlopen", side_effect=fake_urlopen), \
                     mock.patch.object(sys, "argv", argv):
                    rc = R.main()
            finally:
                signal.signal(signal.SIGTERM, prev_sigterm)

            self.assertEqual(rc, 2)  # partial
            with open(jsonl_path, encoding="utf-8") as f:
                jsonl_text = f.read()
            for secret in ("SECRETPROMPT", "SECRETSYS", "SECRETRESP0"):
                self.assertNotIn(secret, jsonl_text)

            row = A.summarise(A.load(jsonl_path))
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=A.COLUMNS)
                w.writeheader()
                w.writerow(row)

            self.assertEqual(A.validate_csv_file(csv_path), [])
            self.assertEqual(row["protocol_version"], 2)
            self.assertEqual(row["run_status"], "partial")
            self.assertEqual(row["turns_planned"], 4)
            self.assertEqual(row["turns_attempted"], 4)
            self.assertEqual(row["turns_succeeded"], 3)
            self.assertEqual(row["turns_failed"], 1)
            self.assertEqual(row["cold_turn0_status"], "succeeded")
            self.assertEqual(row["turns_counted"], 2)
            self.assertEqual(row["turns_thinking_leaked"], 1)
            self.assertEqual(row["turns_empty"], 1)
            self.assertIsNotNone(row["icl_ms_p50"])
            self.assertIsNotNone(row["prefill_warm_tok_s_p50"])
            with open(csv_path, encoding="utf-8") as f:
                csv_text = f.read()
            for secret in ("SECRETPROMPT", "SECRETSYS", "SECRETRESP0"):
                self.assertNotIn(secret, csv_text)


if __name__ == "__main__":
    unittest.main()
