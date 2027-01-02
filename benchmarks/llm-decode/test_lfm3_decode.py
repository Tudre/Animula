"""Regression checks for analyze_lfm3.py and lfm3_decode.py (no GPU/model)."""
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import analyze_lfm3
import lfm3_decode

PUBLISHED_DFLASH2_CSV = (
    Path(__file__).resolve().parent.parent / "results"
    / "2026-12-19-llm-decode-nanbeige43-dflash2.csv")


def make_events(label, turns, *, spec_type=None, draft_model=None,
                 server_args="-c 2048 -np 1 -ngl 999",
                 model="LFM3-1.7B-QAD-Q4_0.gguf",
                 model_source="local GGUF"):
    """Build a minimal protocol-v2 event stream.
    turns: list of dicts with keys status, reasons, decode, prompt_rate,
    cache_n, prompt_n, draft_n, draft_n_accepted, digest.
    """
    events = []
    base = 1000.0
    events.append({
        "event": "run_start", "t": base, "protocol_version": 2,
        "scope": "component", "label": label, "date": "2027-01-02",
        "model": model, "model_source": model_source, "binary": "img",
        "server_args": server_args, "other_load": "idle",
        "l4t": "# R39 (release), REVISION: 2.2",
        "power_mode": {"id": 2, "name": "MAXN_SUPER"},
        "temperature": 0, "max_tokens": 256, "enable_thinking": False,
        "context": 2048, "n_prompts": len(turns),
        "spec_type": spec_type, "draft_model": draft_model,
    })
    events.append({
        "event": "mem", "t": base + 0.1, "MemTotal": 8192 * 1024,
        "MemAvailable": 6000 * 1024, "SwapTotal": 2048 * 1024,
        "SwapFree": 2000 * 1024, "mode": "pmode:0002",
        "sensors": {"gpu_load": "0", "gpu_hz": "100",
                     "oc3_event_cnt": "10"},
    })
    events.append({"event": "launch", "t": base + 0.2, "image": "img"})
    events.append({"event": "ready", "t": base + 0.7})
    now = base + 1.0
    for i, turn in enumerate(turns):
        events.append({"event": "request_sent", "t": now, "turn": i})
        events.append({
            "event": "first_token", "t": now + 0.02, "turn": i})
        events.append({"event": "chunk", "t": now + 0.03, "turn": i})
        events.append({"event": "chunk", "t": now + 0.05, "turn": i})
        timings = {
            "cache_n": turn.get("cache_n", 0 if i == 0 else 60),
            "prompt_n": turn.get("prompt_n", 84 if i == 0 else 24),
            "prompt_per_second": turn.get("prompt_rate", 400.0),
            "predicted_n": turn.get("predicted_n", 40),
            "predicted_per_second": turn.get("decode", 50.0),
        }
        if turn.get("draft_n") is not None:
            timings["draft_n"] = turn["draft_n"]
            timings["draft_n_accepted"] = turn["draft_n_accepted"]
        events.append({
            "event": "response_done", "t": now + 0.5, "turn": i,
            "finish_reason": "stop", "timings": timings,
        })
        events.append({
            "event": "terminal", "t": now + 0.5, "turn": i,
            "status": turn.get("status", "succeeded"),
            "reasons": turn.get("reasons", []),
            "digest": turn.get("digest", f"digest-{i}"),
            "prompt_sha256": turn.get("prompt_sha256", f"prompt-{i}"),
            "timings": timings,
        })
        now += 1.0
    events.append({"event": "workload_end", "t": now})
    events.append({
        "event": "mem", "t": now + 0.1, "MemTotal": 8192 * 1024,
        "MemAvailable": 5000 * 1024, "SwapTotal": 2048 * 1024,
        "SwapFree": 1900 * 1024, "mode": "pmode:0002",
        "sensors": {"gpu_load": "500", "gpu_hz": "900",
                     "oc3_event_cnt": "25"},
    })
    events.append({
        "event": "run_end", "t": now + 0.2,
        "power_mode": {"id": 2, "name": "MAXN_SUPER"}, "warnings": [],
    })
    return events


def write_run(directory, label, turns, **kwargs):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run.jsonl"
    events = make_events(label, turns, **kwargs)
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    return path


def write_log(path, steps_per_turn):
    lines = []
    cumulative = 0
    for index, steps in enumerate(steps_per_turn, start=1):
        cumulative += steps
        lines.append(
            f"0.01.000.000 I spec common_specu: statistics    draft-dflash2: "
            f"#calls(b,g,a) = {index} {cumulative} {cumulative}, "
            f"#gen drafts = {cumulative}, #acc drafts = {cumulative}, "
            f"#gen tokens = {cumulative * 10}, #acc tokens = {cumulative}, "
            f"#mean acc len = 2.00, dur(b,g,a) = 0.001, 1.0, 0.001 ms")
    Path(path).write_text("\n".join(lines) + "\n")


class Lfm3DecodeHelperTests(unittest.TestCase):
    def test_resolve_prompt_path_defaults_next_to_module(self):
        path = lfm3_decode.resolve_prompt_path(None, "prompts.txt")
        self.assertEqual(path.parent, Path(lfm3_decode.__file__).resolve().parent)
        self.assertTrue(path.is_file())
        explicit = lfm3_decode.resolve_prompt_path("~/prompts.txt", "prompts.txt")
        self.assertEqual(explicit, Path.home() / "prompts.txt")

    def test_server_layout_same_and_separate_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = root / "LFM3-1.7B-QAD-Q4_0.gguf"
            draft = root / "LFM3-1.7B-DFlash2-Q4_K_M.gguf"
            model.write_bytes(b"x")
            draft.write_bytes(b"y")
            model_arg, draft_arg, mounts = lfm3_decode.server_layout(model, draft)
            self.assertEqual(model_arg, "/models/LFM3-1.7B-QAD-Q4_0.gguf")
            self.assertEqual(draft_arg, "/models/LFM3-1.7B-DFlash2-Q4_K_M.gguf")
            self.assertEqual(mounts, [(root.resolve(), "/models")])
            other = root / "drafts"
            other.mkdir()
            draft2 = other / "LFM3-1.7B-DSpark-Q4_K_M.gguf"
            draft2.write_bytes(b"z")
            _, draft2_arg, mounts2 = lfm3_decode.server_layout(model, draft2)
            self.assertEqual(draft2_arg, "/draft-models/LFM3-1.7B-DSpark-Q4_K_M.gguf")
            self.assertEqual(mounts2, [
                (root.resolve(), "/models"),
                (other.resolve(), "/draft-models"),
            ])

    def test_build_server_args_with_draft_and_extra_flags(self):
        args = lfm3_decode.build_server_args(
            context=2048, spec_type="draft-dflash2",
            draft_arg="/models/draft.gguf",
            extra_server_args=["--spec-draft-n-max", "15"])
        self.assertIn("--spec-draft-ngl", args)
        self.assertEqual(args[args.index("--spec-draft-ngl") + 1], "999")
        self.assertEqual(args[args.index("--spec-type") + 1], "draft-dflash2")
        self.assertEqual(args[args.index("--spec-draft-n-max") + 1], "15")
        plain = lfm3_decode.build_server_args(
            context=2048, spec_type=None, draft_arg=None,
            extra_server_args=[])
        self.assertNotIn("--spec-type", plain)

    def test_build_docker_run_args_does_not_inject_watchdog_flags_by_default(self):
        env_backup = {}
        for key in list(lfm3_decode.os.environ):
            if key.startswith("ANIMULA_WATCHDOG_DOCKER_"):
                env_backup[key] = lfm3_decode.os.environ.pop(key)
        try:
            args = lfm3_decode.build_docker_run_args(
                image="img", port=8080, model_arg="/models/m.gguf",
                mounts=[("/models", "/models")],
                server_args=["-c", "2048"])
        finally:
            lfm3_decode.os.environ.update(env_backup)
        self.assertNotIn("--memory", args)
        self.assertNotIn("--label", args)
        self.assertIn("/models:/models:ro", args)
        self.assertEqual(args[-1], "2048")

    def test_percentile_matches_nist_type7(self):
        self.assertEqual(lfm3_decode.percentile([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(lfm3_decode.percentile([10], 90), 10.0)
        self.assertIsNone(lfm3_decode.percentile([], 50))
        self.assertEqual(lfm3_decode.percentile([1, 2, 3, 4], 0), 1.0)
        self.assertEqual(lfm3_decode.percentile([1, 2, 3, 4], 100), 4.0)

    def test_parse_draft_acceptance_from_log(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "run.log"
            log.write_text(
                "slot print_timing: id  0 | task 0 | draft acceptance = "
                "0.50000 (    5 accepted /    10 generated), mean len =  2.00\n"
                "slot print_timing: id  0 | task 1 | draft acceptance = "
                "0.25000 (   10 accepted /    40 generated), mean len =  1.50\n"
                "spec common_specu: statistics draft-dflash2: "
                "#calls(b,g,a) = 2 20 20, #mean acc len = 2.25\n")
            stats = lfm3_decode.parse_draft_acceptance(log)
        self.assertTrue(stats["server_log_found"])
        self.assertEqual(stats["draft_requests"], 2)
        self.assertEqual(stats["draft_accepted"], 15)
        self.assertEqual(stats["draft_generated"], 50)
        self.assertEqual(stats["draft_acceptance_rate"], 0.3)
        self.assertEqual(stats["mean_accepted_length"], 2.25)

    def test_parse_draft_acceptance_missing_log_is_unavailable(self):
        stats = lfm3_decode.parse_draft_acceptance(
            Path("/nonexistent/does-not-exist.log"))
        self.assertFalse(stats["server_log_found"])
        self.assertIsNone(stats["draft_acceptance_rate"])
        self.assertIsNone(stats["mean_accepted_length"])

    def test_oc_deltas_and_reference_records(self):
        mem_events = [
            {"sensors": {"oc1_event_cnt": "0", "oc3_event_cnt": "10"}},
            {"sensors": {"oc1_event_cnt": "0", "oc3_event_cnt": "25"}},
        ]
        self.assertEqual(lfm3_decode._oc_deltas(mem_events),
                         {"oc1": 0, "oc2": None, "oc3": 15})
        events = [
            {"event": "terminal", "turn": 1, "reply_sha256": "aaa",
             "prompt_sha256": "p1"},
            {"event": "terminal", "turn": 2, "digest": "bbb",
             "prompt_sha256": "p2"},
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "run.jsonl"
            path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
            records = lfm3_decode.load_reference_records(path)
        self.assertEqual(records[1]["reply_sha256"], "aaa")
        self.assertEqual(records[2]["reply_sha256"], "bbb")
        self.assertEqual(records[1]["prompt_sha256"], "p1")


class AnalyzeLfm3Tests(unittest.TestCase):
    def test_columns_are_exact_80_column_protocol_v2_schema(self):
        self.assertEqual(len(analyze_lfm3.COLUMNS), 80)
        self.assertEqual(len(set(analyze_lfm3.COLUMNS)), 80)
        with PUBLISHED_DFLASH2_CSV.open(newline="") as handle:
            header = next(csv.reader(handle))
        self.assertEqual(analyze_lfm3.COLUMNS, header)

    def test_pct_matches_type7(self):
        self.assertEqual(analyze_lfm3.pct([1, 2, 3, 4], 50), 2.5)
        self.assertEqual(analyze_lfm3.pct([53.4, 53.51, 53.48], 50), 53.48)
        self.assertEqual(analyze_lfm3.pct([10], 99), 10.0)
        self.assertIsNone(analyze_lfm3.pct([], 50))

    def test_voice_row_counts_failed_turns_and_greedy_denominator(self):
        turns = [
            {"digest": "d0"},  # cold, succeeded
            {"digest": "d1"},  # warm, succeeded
            {"status": "failed", "reasons": ["reasoning_leak"],
             "digest": "d2", "decode": 999.0},  # failed: excluded
            {"digest": "d3"},  # warm, succeeded
        ]
        events = make_events("lfm3-test", turns)
        reference = {
            0: {"digest": "d0", "prompt_sha256": "prompt-0"},
            1: {"digest": "d1", "prompt_sha256": "prompt-1"},
            2: {"digest": "d2", "prompt_sha256": "prompt-2"},
            3: {"digest": "other", "prompt_sha256": "prompt-3"},
        }
        row = analyze_lfm3.summarise(
            events, reference,
            model_source="LiquidAI/LFM3-1.7B-GGUF@revision")
        self.assertEqual(len(row), 80)
        self.assertEqual(row["turns_planned"], 4)
        self.assertEqual(row["turns_attempted"], 4)
        self.assertEqual(row["turns_succeeded"], 3)
        self.assertEqual(row["turns_failed"], 1)
        self.assertEqual(row["turns_counted"], 2)
        self.assertEqual(row["failure_counts_by_reason"],
                         '{"reasoning_leak":1}')
        self.assertEqual(row["greedy_matches"], 1)
        self.assertEqual(row["greedy_compared"], 2)
        self.assertEqual(row["decode_tok_s_p50"], 50.0)
        self.assertEqual(row["run_status"], "failed")
        self.assertIn("insufficient_samples", row["warnings"])
        self.assertIn("greedy_mismatch", row["warnings"])
        self.assertIn("reasoning_leak", row["warnings"])
        self.assertIn("overcurrent_counter_changed", row["warnings"])
        self.assertEqual(row["model_source"],
                         "LiquidAI/LFM3-1.7B-GGUF@revision")
        self.assertEqual(row["date"], "2027-01-02")
        self.assertEqual(row["power_mode"], "MAXN_SUPER (id 2)")
        self.assertEqual(row["peak_mem_used_mib"], 3192.0)
        self.assertEqual(row["min_mem_avail_mib"], 5000.0)
        self.assertEqual(row["cold_cache"], "cold")
        self.assertEqual(row["cold_ttft_ms"], 20.0)
        self.assertNotIn("cold_turn0_failed", row["warnings"])

    def test_cold_turn0_failure_warns_and_counts_reason(self):
        turns = [
            {"status": "failed", "reasons": ["reasoning_leak"],
             "digest": "d0"},
            {"digest": "d1"},
            {"digest": "d2"},
        ]
        events = make_events("lfm3-cold-fail", turns)
        row = analyze_lfm3.summarise(events, {})
        self.assertIn("cold_turn0_failed", row["warnings"])
        self.assertEqual(row["failure_counts_by_reason"],
                         '{"reasoning_leak":1}')
        self.assertEqual(row["turns_counted"], 2)
        self.assertIsNone(row["greedy_matches"])
        self.assertEqual(row["greedy_compared"], 0)

    def test_drafter_acceptance_and_tokens_per_verification_from_log(self):
        turns = [
            {},  # cold
            {"draft_n": 15, "draft_n_accepted": 2},
            {"status": "failed", "reasons": ["reasoning_leak"],
             "draft_n": 15, "draft_n_accepted": 10},
            {"draft_n": 15, "draft_n_accepted": 4},
        ]
        events = make_events(
            "lfm3-drafter", turns, spec_type="draft-dflash2",
            draft_model="LFM3-1.7B-DFlash2-Q4_K_M.gguf",
            server_args="-c 2048 --spec-draft-n-max 15")
        reference = {
            1: {"digest": "digest-1", "prompt_sha256": "prompt-1"},
            2: {"digest": "digest-2", "prompt_sha256": "prompt-2"},
            3: {"digest": "other", "prompt_sha256": "prompt-3"},
        }
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "run.log"
            # cumulative #gen drafts: turn0=5, turn1=15, turn2=25, turn3=40
            write_log(log, [5, 10, 10, 15])
            row = analyze_lfm3.summarise(events, reference, log_path=log)
        self.assertEqual(row["draft_tokens"], 30)
        self.assertEqual(row["accepted_tokens"], 6)
        self.assertEqual(row["draft_acceptance"], 0.2)
        # Warm successful turns are 1 and 3: steps 10 + 15 = 25 -> 1+6/25.
        self.assertEqual(row["tokens_per_verification"], 1.24)
        self.assertEqual(row["greedy_matches"], 1)
        self.assertEqual(row["greedy_compared"], 2)
        self.assertNotIn("tokens_per_verification_from_n_max", row["warnings"])

    def test_drafter_tokens_per_verification_falls_back_to_n_max(self):
        turns = [
            {},
            {"draft_n": 15, "draft_n_accepted": 3},
            {"draft_n": 15, "draft_n_accepted": 3},
        ]
        events = make_events(
            "lfm3-drafter", turns, spec_type="draft-dflash2",
            draft_model="draft.gguf",
            server_args="-c 2048 --spec-draft-n-max 15")
        row = analyze_lfm3.summarise(events, {}, log_path=Path("/missing.log"))
        # 1 + 15 * (6 / 30) = 4.0
        self.assertEqual(row["tokens_per_verification"], 4.0)
        self.assertIn("tokens_per_verification_from_n_max", row["warnings"])

    def test_undrafted_draft_columns_blank(self):
        turns = [{}, {}, {}]
        events = make_events("lfm3-undrafted", turns)
        row = analyze_lfm3.summarise(events, {})
        self.assertIsNone(row["draft_tokens"])
        self.assertIsNone(row["accepted_tokens"])
        self.assertIsNone(row["draft_acceptance"])
        self.assertIsNone(row["tokens_per_verification"])

    def test_shared_prompt_mismatch_is_not_counted_as_greedy_match(self):
        turns = [{}, {"digest": "same"}, {"digest": "same"}]
        events = make_events("lfm3-prompt", turns)
        reference = {
            1: {"digest": "same", "prompt_sha256": "prompt-1"},
            2: {"digest": "same", "prompt_sha256": "different-prompt"},
        }
        row = analyze_lfm3.summarise(events, reference)
        self.assertEqual(row["greedy_matches"], 1)
        self.assertEqual(row["greedy_compared"], 2)
        self.assertIn("prompt_mismatch", row["warnings"])

    def test_watchdog_and_mem_trace_fallback_and_status_warnings(self):
        with tempfile.TemporaryDirectory() as td:
            exp = Path(td)
            run_dir = exp / "qad_q4_0"
            run_dir.mkdir()
            events = make_events("lfm3-wd", [{}, {}])
            # Remove the run's own mem events to force mem_trace fallback.
            events = [e for e in events if e["event"] != "mem"]
            path = run_dir / "run.jsonl"
            path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
            wd = exp / "wd-qad_q4_0"
            wd.mkdir()
            (wd / "mem_trace.csv").write_text(
                "ts_monotonic,elapsed_s,mem_total_mib,mem_free_mib,"
                "mem_avail_mib,mem_used_mib,swap_total_mib,swap_free_mib,"
                "swap_used_mib,swap_delta_mib,pswpin_mib_s,pswpout_mib_s,"
                "swap_io_mib_s,cached_mib,anon_mib,shmem_mib,power_mode,event\n"
                "1.0,0.0,8192.0,5000.0,6000.0,2192.0,2048.0,2000.0,"
                "48.0,0.0,,,,0,0,0,pmode:0002,\n"
                "2.0,1.0,8192.0,4000.0,5000.0,3192.0,2048.0,1900.0,"
                "148.0,100.0,,,,0,0,0,pmode:0002,\n")
            (wd / "watchdog.json").write_text(json.dumps({
                "exit_code": 137, "child_rc": 137,
                "docker_oom_killed": True, "preflight_error": None,
                "dirty_reasons": ["docker_oom"],
                "start_mem_avail_mib": 6000.0,
                "min_mem_avail_mib": 5000.0,
                "peak_used_mib": 3192.0,
            }))
            watchdog, mem_trace = analyze_lfm3.find_watchdog_files(path)
            self.assertEqual(watchdog, wd / "watchdog.json")
            self.assertEqual(mem_trace, wd / "mem_trace.csv")
            row = analyze_lfm3.summarise(
                events, {}, watchdog_path=watchdog, mem_trace_path=mem_trace)
        self.assertIn("mem_from_mem_trace", row["warnings"])
        self.assertIn("watchdog_exit_137", row["warnings"])
        self.assertIn("docker_oom_kill", row["warnings"])
        self.assertIn("watchdog_dirty", row["warnings"])
        self.assertEqual(row["peak_mem_used_mib"], 3192.0)
        self.assertEqual(row["min_mem_avail_mib"], 5000.0)
        self.assertEqual(row["run_status"], "failed")

    def test_watchdog_memory_fallback_without_mem_events(self):
        events = make_events("lfm3-wd2", [{}, {}])
        events = [e for e in events if e["event"] != "mem"]
        with tempfile.TemporaryDirectory() as td:
            watchdog = Path(td) / "watchdog.json"
            watchdog.write_text(json.dumps({
                "exit_code": 0, "child_rc": 0,
                "start_mem_avail_mib": 6000.0,
                "min_mem_avail_mib": 5000.0,
                "peak_used_mib": 3192.0,
                "peak_swap_used_mib": 100.0,
                "max_swap_delta_mib_observed": 50.0,
            }))
            row = analyze_lfm3.summarise(events, {}, watchdog_path=watchdog)
        self.assertIn("mem_from_watchdog", row["warnings"])
        self.assertEqual(row["peak_mem_used_mib"], 3192.0)
        self.assertEqual(row["min_mem_avail_mib"], 5000.0)
        self.assertEqual(row["peak_swap_mib"], 100.0)
        self.assertEqual(row["incremental_swap_mib"], 50.0)
        self.assertNotIn("watchdog_exit_0", row["warnings"])

    def test_parse_draft_steps_requires_one_line_per_turn(self):
        steps = analyze_lfm3.parse_draft_steps(
            "statistics    draft-dflash2: #calls(b,g,a) = 1 2 2, "
            "#gen drafts = 2, #acc drafts = 1, #gen tokens = 20, "
            "#acc tokens = 1\n"
            "statistics    draft-dflash2: #calls(b,g,a) = 2 5 5, "
            "#gen drafts = 5, #acc drafts = 2, #gen tokens = 50, "
            "#acc tokens = 4\n", 2)
        self.assertEqual(steps, [2, 3])
        self.assertIsNone(analyze_lfm3.parse_draft_steps("", 2))
        self.assertIsNone(analyze_lfm3.parse_draft_steps(
            "statistics    draft-dflash2: #calls(b,g,a) = 1 2 2, "
            "#gen drafts = 2, #acc drafts = 1, #gen tokens = 20, "
            "#acc tokens = 1\n", 2))

    def test_model_source_overrides_per_label_and_default(self):
        labels = ["lfm3-a", "lfm3-b"]
        parsed = analyze_lfm3.parse_model_sources(
            ["lfm3-a=Org/A@rev1", "Org/Default@rev2"], labels)
        self.assertEqual(analyze_lfm3.resolve_model_source("lfm3-a", parsed),
                         "Org/A@rev1")
        self.assertEqual(analyze_lfm3.resolve_model_source("lfm3-b", parsed),
                         "Org/Default@rev2")
        bare = analyze_lfm3.parse_model_sources(["Org/Only@rev3"], labels)
        self.assertEqual(analyze_lfm3.resolve_model_source("lfm3-b", bare),
                         "Org/Only@rev3")

    def test_choose_reference_explicit_skips_self_and_auto_uses_before(self):
        before = Path("/tmp/run-before.jsonl")
        other = Path("/tmp/run-other.jsonl")
        self.assertIsNone(analyze_lfm3.choose_reference(
            before, "lfm3-undrafted-before", [("lfm3-undrafted", before)],
            []))
        self.assertEqual(analyze_lfm3.choose_reference(
            other, "lfm3-dflash2-q4-n15", [("lfm3-undrafted", before)], []),
            before)
        explicit = Path("/tmp/ref.jsonl")
        self.assertEqual(analyze_lfm3.choose_reference(
            other, "lfm3-q6", [], [explicit]), explicit)
        self.assertIsNone(analyze_lfm3.choose_reference(
            explicit, "lfm3-q8", [], [explicit]))

    def test_main_writes_csv_with_overrides_and_references(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q8 = write_run(root / "q8_0", "lfm3-q8_0", [
                {"digest": "d0"},
                {"digest": "d1"},
                {"digest": "d2"},
            ])
            qad = write_run(root / "qad_q4_0", "lfm3-qad_q4_0", [
                {"digest": "d0"},
                {"digest": "d1"},
                {"digest": "different"},
            ])
            out = root / "out.csv"
            with redirect_stdout(io.StringIO()):
                analyze_lfm3.main([
                    str(qad), str(q8),
                    "--reference", str(q8),
                    "--model-source",
                    "LiquidAI/LFM3-1.7B-GGUF@revQ8",
                    "--model-source",
                    "lfm3-qad_q4_0=LiquidAI/LFM3-1.7B-GGUF@revQAD",
                    "--out", str(out),
                ])
            with out.open(newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                header = reader.fieldnames
        self.assertEqual(header, analyze_lfm3.COLUMNS)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["config"], "lfm3-qad_q4_0")
        self.assertEqual(rows[0]["model_source"],
                         "LiquidAI/LFM3-1.7B-GGUF@revQAD")
        self.assertEqual(rows[0]["greedy_matches"], "1")
        self.assertEqual(rows[0]["greedy_compared"], "2")
        self.assertEqual(rows[1]["config"], "lfm3-q8_0")
        self.assertEqual(rows[1]["model_source"],
                         "LiquidAI/LFM3-1.7B-GGUF@revQ8")
        self.assertEqual(rows[1]["greedy_matches"], "")
        self.assertEqual(rows[1]["greedy_compared"], "0")


if __name__ == "__main__":
    unittest.main()
