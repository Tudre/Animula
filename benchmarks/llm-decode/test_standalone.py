"""Synthetic protocol tests for the standalone comparison, no engine required."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from analyze_dflash2 import main, summarise
from standalone import request
from test_dflash2 import Recorder, start


class TestStandalone(unittest.TestCase):
    def stream(self, edge, cached=0, finish="stop", prompt_n=3, complete=True):
        rec = Recorder()
        lines = [{"choices": [{"text": "one two"}]}, {"choices": [{"text": " three"}]},
                 {"choices": [{"text": "", "finish_reason": finish}],
                  "usage": {"prompt_tokens": prompt_n, "completion_tokens": 4,
                            "prompt_tokens_details": {"cached_tokens": cached}}}]
        stream = [b"data: " + json.dumps(line).encode() for line in lines]
        if complete:
            stream.append(b"data: [DONE]")
        tok = Mock()
        tok.encode.return_value.ids = [1, 2, 3]
        with patch("standalone.urllib.request.urlopen") as send:
            send.return_value.__enter__.return_value = stream
            ok = request(rec, 1, [1, 2, 3], edge, tok, [])
            body = json.loads(send.call_args.args[0].data)
            self.assertFalse(body["reuse_context" if edge else "cache_prompt"])
        return ok, rec.events

    def test_validation(self):
        ok, events = self.stream(True)
        self.assertTrue(ok)
        self.assertEqual(events[-1]["visible_tokens"], 3)
        self.assertNotIn("one two", repr(events))
        self.assertFalse(self.stream(False, cached=1)[0])
        self.assertFalse(self.stream(True, cached=None)[0])
        self.assertFalse(self.stream(True, prompt_n=4)[0])
        self.assertEqual(self.stream(True, finish="length")[1][-1]["status"], "failed")
        self.assertIn("incomplete_stream", self.stream(False, complete=False)[1][-1]["reasons"])

    def test_repeats_are_compared_with_the_same_backend(self):
        rows = []
        for label, digest in (("q4-before", "a"), ("edge", "b"),
                              ("q4-after", "a"), ("edge", "b")):
            rec = Recorder()
            start(rec)
            rec.events[0].update(label=label, workload="standalone", input_sha256="test",
                                 server_args="", n_prompts=2)
            for turn in range(2):
                for event in self.stream(label == "edge")[1]:
                    if event["event"] == "terminal":
                        event["digest"] = digest
                    rec.events.append(dict(event, turn=turn, t=len(rec.events)))
            rows.append(rec.events)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.csv"
            args = ["analyze_dflash2.py", "a", "b", "c", "d", "--out", str(out)]
            with patch("sys.argv", args), patch("analyze_dflash2.load", side_effect=rows):
                main()
            with out.open() as f:
                data = list(csv.DictReader(f))
            self.assertEqual([r["greedy_matches"] for r in data], ["", "0", "1", "0"])
            self.assertEqual([r["repeat_matches"] for r in data], ["", "", "1", "1"])
            self.assertEqual([r["run_order"] for r in data], ["1", "2", "3", "4"])
            rows[-1][0]["input_sha256"] = "other"
            with patch("sys.argv", args), patch("analyze_dflash2.load", side_effect=rows), \
                    patch("sys.stderr"), self.assertRaises(SystemExit):
                main()

    def test_same_client_metric_for_both(self):
        for edge in (False, True):
            rec = Recorder()
            start(rec)
            rec.events[0].update(workload="standalone", input_sha256="test",
                                 server_args="", n_prompts=24)
            rec.write("mem", MemTotal=7600000, MemAvailable=2000000, SwapTotal=2000000,
                      SwapFree=1200000, sensors={"gpu_load": "970"}, mode="pmode:0002")
            for turn in range(24):
                for event in self.stream(edge)[1]:
                    rec.events.append(dict(event, turn=turn, t=len(rec.events)))
            rec.write("workload_end")
            rec.write("run_end", warnings=[], power_mode={"id": 2, "name": "MAXN_SUPER"})
            row = summarise(rec.events, {})
            self.assertEqual(row["run_status"], "completed")
            self.assertEqual(row["decode_tok_s_p50"], 2)
            self.assertEqual(row["turns_counted"], 23)
            self.assertEqual(row["cache_counts"], '{"cold":23}')
            self.assertIsNone(row["prefill_cold_tok_s_p50"])
            self.assertEqual(summarise(rec.events[:-2], {})["run_status"], "failed")


if __name__ == "__main__":
    unittest.main()
