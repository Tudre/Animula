"""Regression checks for the v2 component run. No Jetson or model required."""
import unittest
from unittest.mock import patch

from analyze_dflash2 import summarise
from dflash2 import check_turn


class Recorder:
    def __init__(self):
        self.events = []

    def write(self, event, **fields):
        self.events.append(dict(event=event, t=len(self.events), **fields))


def start(rec):
    rec.write("run_start", label="q4-dflash2", n_prompts=24, protocol_version=2,
              date="", l4t="", scope="component", model="", model_source="", binary="",
              server_args="--spec-type draft-dflash2", other_load="", temperature=0,
              max_tokens=256, power_mode={"id": 2, "name": "MAXN_SUPER"})


class ProtocolTests(unittest.TestCase):
    def test_startup_failure_is_not_zero_latency(self):
        rec = Recorder()
        start(rec)
        rec.write("abort", reason="load_failed")
        row = summarise(rec.events, {})
        self.assertEqual(row["run_status"], "failed")
        self.assertEqual(row["turns_not_attempted"], 24)
        self.assertIsNone(row["ttft_ms_p50"])
        self.assertIsNone(row["draft_acceptance"])
        self.assertIsNone(row["peak_mem_used_mib"])

    def test_control_comparison_excludes_failed_and_cold(self):
        rec = Recorder()
        start(rec)
        for i in range(4):
            rec.write("request_sent", turn=i)
            rec.write("first_token", turn=i)
            rec.write("chunk", turn=i)
            rec.write("chunk", turn=i)
            rec.write("response_done", turn=i, timings=dict(
                predicted_n=35, predicted_per_second=[999, 10, 12, 500][i],
                cache_n=60 if i else 0, prompt_n=10, prompt_per_second=75,
                draft_n=28, draft_n_accepted=[20, 10, 4, 14][i]))
            rec.write("terminal", turn=i, status="failed" if i == 3 else "succeeded",
                      reasons=["loop"] if i == 3 else [], digest="example")
        row = summarise(rec.events, {1: "example", 2: "different"})
        self.assertEqual(row["turns_counted"], 2)
        self.assertEqual(row["turns_failed"], 1)
        self.assertEqual(row["turns_not_attempted"], 20)
        self.assertEqual(row["greedy_matches"], 1)
        self.assertEqual(row["greedy_compared"], 2)
        self.assertEqual(row["draft_acceptance"], 0.25)
        self.assertEqual(row["decode_tok_s_p50"], 11)
        self.assertEqual(row["gen_tokens_p50"], 35)
        self.assertEqual(row["cold_cache"], "cold")
        self.assertEqual(row["prefill_partial_tok_s_p50"], 75)
        self.assertIsNone(row["prefill_cold_tok_s_p50"])

    def test_stream_sanity(self):
        rec = Recorder()
        for text, reason in [("Canberra", None), ("repeated string" * 5, "loop"),
                             ("", "empty")]:
            def simulate(*args, observe):
                observe(text)
                return dict(finish_reason="stop", has_reasoning=False)

            with patch("dflash2.run.one_turn", side_effect=simulate):
                check_turn(rec, 17, "", "", [])
            last = rec.events[-1]
            self.assertEqual(last["reasons"], [reason] if reason else [])
            self.assertEqual(last["fact"], text == "Canberra")
            if text:
                self.assertNotIn(text, repr(rec.events))


if __name__ == "__main__":
    unittest.main()
