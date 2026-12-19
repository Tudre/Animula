"""Run in the Edge-LLM build environment. No engines or checkpoints needed."""
import unittest

import numpy as np

from build import TwoPass
from convert import layouts, pack


class TestPort(unittest.TestCase):
    def test_order(self):
        calls = []

        class Decoder:
            layers = [object()] * 22

            def __call__(self, hidden, past, rope, ragged, **kw):
                calls.append((hidden, past, rope, ragged, kw))
                return hidden + 1, past, [100+i for i in past]

        model = TwoPass(Decoder())
        y, cache, states = model(2, list(range(44)), "rope", "ragged", attention_mask="mask")
        self.assertEqual(calls, [(2, list(range(22)), "rope", "ragged", {"attention_mask": "mask"}),
                                 (3, list(range(22, 44)), "rope", "ragged", {"attention_mask": "mask"})])
        self.assertEqual(y, 4)
        self.assertEqual(cache, list(range(44)))
        self.assertEqual([states[i] for i in (1, 10, 22, 32, 40)], [101, 110, 122, 132, 140])
        with self.assertRaises(ValueError):
            model(2, list(range(22)), None, None)

    def test_packing(self):
        x = np.random.default_rng(743).normal(size=(16, 256)).astype(np.float32)
        x[0] = 0
        weights, scales = pack(x)
        self.assertEqual(weights.shape, (32, 16))
        self.assertEqual(scales.shape, (2, 16))
        for k in range(256):
            code = (weights[k // 8] >> (4 * (k % 8))) & 15
            scale = scales[k // 128].astype(np.float32)
            self.assertTrue(np.all(abs(x[:, k] - (code - 8) * scale) <= .501 * scale))

    def test_layout(self):
        for name in ["fc.weight", "model.embed_tokens.weight", "candidate_selector.hidden_projection.weight"]:
            self.assertEqual(layouts(name, (8, 128)), {name: ("F16", (8, 128))})
        self.assertEqual(layouts("lm_head.weight", (8, 128))["lm_head.qweight"], ("I32", (16, 8)))
        with self.assertRaises(ValueError):
            layouts("lm_head.weight", (8, 127))


if __name__ == "__main__":
    unittest.main()
