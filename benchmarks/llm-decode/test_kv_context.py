"""Synthetic protocol checks, no model or GPU needed."""
import unittest
from unittest.mock import Mock, patch

import kv_context
from analyze_dflash2 import summarise
from test_dflash2 import Recorder, start


class ContextTest(unittest.TestCase):
    def test_document(self):
        def post(path, body):
            if path == "/apply-template":
                return {"prompt": body["messages"][1]["content"]}
            return {"tokens": body["content"].split()}

        doc, ids = kv_context.build(post, 4096, 743)
        self.assertEqual((doc, ids), kv_context.build(post, 4096, 743))
        self.assertNotEqual(ids, kv_context.records(744))
        self.assertTrue(all(doc.count(code) == 1 for code in ids.values()))
        self.assertEqual(len(set(ids.values())), 21)
        self.assertTrue(4048 <= len(kv_context.question(doc, "eagle").split()) <= 4056)

    def test_retrieval_and_headroom(self):
        rec = Recorder()
        start(rec)
        rec.events[0].update(window=4096, kv="q8_0", archive_seed=743, n_prompts=21)
        rec.write("mem", MemTotal=7600000, MemAvailable=1200000, SwapTotal=2097152,
                  SwapFree=1100000, mode="pmode:0002", sensors={"gpu_load": "980"})
        rec.write("retrieval", size=2048, tokens=2005, exact=True)
        ids = kv_context.records(743)

        def simulate(rec, url, system, prompt, turn, limit, **kwargs):
            key = prompt.split()[-1].rstrip("?")
            rec.write("request_sent", turn=turn)
            rec.write("first_token", turn=turn)
            kwargs["observe"](ids[key])
            n = 4040 if turn else 0
            t = dict(cache_n=n, prompt_n=4053-n, predicted_n=16, draft_n=14,
                     draft_n_accepted=14, predicted_per_second=35)
            rec.write("response_done", turn=turn, timings=t)
            return dict(timings=t, has_reasoning=False, finish_reason="stop")

        with patch("kv_context.run.one_turn", side_effect=simulate):
            for i in range(21):
                self.assertTrue(kv_context.lookup(rec, "", i, ("", ids), 4096, []))
        rec.write("run_end", power_mode={"name": "MAXN_SUPER", "id": 2})
        self.assertEqual({e["position"] for e in rec.events if "position" in e}, set(range(21)))
        log = Mock()
        log.read_text.return_value = (
            "offloaded 45/45 layers to GPU\noffloaded 6/6 layers to GPU\n"
            "llama_kv_cache: size = 374.00 MiB ( 4096 cells, 44 layers, 1/1 seqs), K (q8_0): x, V (q8_0): x\n"
            "llama_kv_cache: size = 42.50 MiB ( 4096 cells, 5 layers, 1/1 seqs), K (q8_0): x, V (q8_0): x\n"
            + "stop processing: n_tokens = 4069, truncated = 0\n" * 22)
        self.assertEqual(summarise(rec.events, {})["capacity_check"], "fail")
        row = summarise(rec.events, {}, log)
        self.assertEqual(row["capacity_check"], "pass")
        self.assertEqual(row["kv_total_mib"], 416.5)
        rec.events[1]["SwapFree"] = 800 * 1024
        self.assertEqual(summarise(rec.events, {}, log)["capacity_check"], "fail")
        rec.events[1]["SwapFree"] = 1100000
        rec.events[2]["exact"] = False
        self.assertEqual(summarise(rec.events, {}, log)["capacity_check"], "fail")
        rec.events[2]["exact"] = True
        log.read_text.return_value = log.read_text.return_value.replace("truncated = 0", "truncated = 1", 1)
        self.assertIn("truncated", summarise(rec.events, {}, log)["warnings"])
        last = rec.events[-2]
        last["position"] = 10
        self.assertIn("incomplete_coverage", summarise(rec.events, {})["warnings"])

    def test_reject_bad_reply_and_prefix_miss(self):
        rec = Recorder()

        def simulate(*args, **kwargs):
            kwargs["observe"]("wrong")
            return dict(timings=dict(cache_n=1, prompt_n=4052, draft_n=7),
                        has_reasoning=False, finish_reason="stop")

        with patch("kv_context.run.one_turn", side_effect=simulate):
            self.assertFalse(kv_context.lookup(rec, "", 1, ("", kv_context.records(743)), 4096, []))
        self.assertEqual(rec.events[-1]["reasons"], ["wrong_identifier", "prefix_miss"])

    def test_load_abort_is_not_a_capacity_result(self):
        rec = Recorder()
        start(rec)
        rec.events[0].update(window=4096, kv="q8_0", archive_seed=743, n_prompts=21)
        rec.write("abort", reason="low_swap")
        row = summarise(rec.events, {})
        self.assertEqual(row["capacity_check"], "fail")
        self.assertIsNone(row["near_full_exact"])
        self.assertIn("low_swap", row["warnings"])


if __name__ == "__main__":
    unittest.main()
