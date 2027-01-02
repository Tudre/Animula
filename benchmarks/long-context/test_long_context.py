"""Tests for the orch-lc-v1 long-context benchmark suite.

Pure stdlib unittest (numpy is used through analyze.py).  No model is loaded,
Docker is never called, no network is used and no Optima command is run.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import corpus  # noqa: E402
import export_optima  # noqa: E402
import gguf_meta  # noqa: E402
import grader  # noqa: E402
import run as runner  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic GGUF writer
# ---------------------------------------------------------------------------

def _gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf_value(type_id: int, value) -> bytes:
    if type_id == 0:
        return struct.pack("<B", value)
    if type_id == 1:
        return struct.pack("<b", value)
    if type_id == 2:
        return struct.pack("<H", value)
    if type_id == 3:
        return struct.pack("<h", value)
    if type_id == 4:
        return struct.pack("<I", value)
    if type_id == 5:
        return struct.pack("<i", value)
    if type_id == 6:
        return struct.pack("<f", value)
    if type_id == 7:
        return struct.pack("<?", bool(value))
    if type_id == 8:
        return _gguf_string(value)
    if type_id == 9:
        elem_type, values = value
        out = struct.pack("<I", elem_type) + struct.pack("<Q", len(values))
        for item in values:
            out += _gguf_value(elem_type, item)
        return out
    if type_id == 10:
        return struct.pack("<Q", value)
    if type_id == 11:
        return struct.pack("<q", value)
    if type_id == 12:
        return struct.pack("<d", value)
    raise ValueError(type_id)


def write_gguf(path: Path, entries: list[tuple[str, int, object]],
                version: int = 3, magic: bytes = b"GGUF") -> Path:
    body = b""
    for key, type_id, value in entries:
        body += _gguf_string(key) + struct.pack("<I", type_id)
        body += _gguf_value(type_id, value)
    header = (magic + struct.pack("<I", version)
              + struct.pack("<Q", 0) + struct.pack("<Q", len(entries)))
    path.write_bytes(header + body)
    return path


def make_small_gguf(path: Path, *, context: int = 32768,
                     blocks: int = 4, embed: int = 512, heads: int = 8,
                     kv_heads: object = 2, extra=()) -> Path:
    entries = [
        ("general.architecture", 8, "testarch"),
        ("testarch.context_length", 4, context),
        ("testarch.block_count", 4, blocks),
        ("testarch.embedding_length", 4, embed),
        ("testarch.attention.head_count", 4, heads),
        ("testarch.attention.head_count_kv", 4 if isinstance(kv_heads, int) else 9,
          kv_heads if isinstance(kv_heads, int) else (4, kv_heads)),
        ("testarch.attention.key_length", 4, embed // heads),
        ("testarch.attention.value_length", 4, embed // heads),
        *extra,
    ]
    return write_gguf(path, entries)


class FakeRecorder:
    def __init__(self):
        self.events = []

    def write(self, event, **fields):
        self.events.append({"event": event, "t": float(len(self.events)),
                             **fields})

    def close(self):
        pass


# ---------------------------------------------------------------------------
# 1. GGUF parsing
# ---------------------------------------------------------------------------

class GgufParsingTests(unittest.TestCase):
    def test_scalar_and_list_head_count_kv(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = make_small_gguf(Path(td) / "scalar.gguf", kv_heads=2,
                                   context=8192)
            spec = gguf_meta.extract_model_spec(p1)
            self.assertEqual(spec.architecture, "testarch")
            self.assertEqual(spec.context_length, 8192)
            self.assertEqual(spec.block_count, 4)
            self.assertEqual(spec.embedding_length, 512)
            self.assertEqual(spec.head_count, 8)
            self.assertEqual(spec.head_count_kv, 2)
            self.assertEqual(spec.key_length, 64)
            self.assertEqual(spec.value_length, 64)
            self.assertGreater(spec.file_size_mib, 0)
            p2 = make_small_gguf(Path(td) / "list.gguf",
                                   kv_heads=[2, 4, 2, 4])
            spec2 = gguf_meta.extract_model_spec(p2)
            self.assertEqual(spec2.head_count_kv, [2, 4, 2, 4])

    def test_fallback_key_value_length(self):
        with tempfile.TemporaryDirectory() as td:
            p = write_gguf(Path(td) / "fallback.gguf", [
                ("general.architecture", 8, "m"),
                ("m.context_length", 4, 4096),
                ("m.block_count", 4, 2),
                ("m.embedding_length", 4, 256),
                ("m.attention.head_count", 4, 8),
                ("m.attention.head_count_kv", 4, 2),
            ])
            spec = gguf_meta.extract_model_spec(p)
            self.assertEqual(spec.key_length, 32)
            self.assertEqual(spec.value_length, 32)

    def test_large_array_skipped_and_tokenizer_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            p = make_small_gguf(
                Path(td) / "large.gguf",
                extra=[
                    ("testarch.big_array", 9, (4, list(range(5000)))),
                    ("tokenizer.ggml.tokens", 9, (8, ["tok"] * 100)),
                    ("testarch.flags", 9, (7, [True, False, True])),
                    ("general.keep", 8, "kept"),
                ])
            meta = gguf_meta.read_gguf_metadata(p)
            self.assertNotIn("tokenizer.ggml.tokens", meta)
            self.assertEqual(meta["general.keep"], "kept")
            self.assertEqual(meta["testarch.flags"], [True, False, True])
            self.assertTrue(meta["testarch.big_array"]["__skipped_array__"])
            self.assertEqual(meta["testarch.big_array"]["length"], 5000)

    def test_bad_magic_and_version(self):
        with tempfile.TemporaryDirectory() as td:
            p = write_gguf(Path(td) / "bad.gguf", [
                ("general.architecture", 8, "x")], magic=b"NOPE")
            with self.assertRaises(ValueError):
                gguf_meta.read_gguf_metadata(p)
            p2 = write_gguf(Path(td) / "v4.gguf", [
                ("general.architecture", 8, "x")], version=4)
            with self.assertRaises(ValueError):
                gguf_meta.read_gguf_metadata(p2)

    def test_nested_array_handling(self):
        with tempfile.TemporaryDirectory() as td:
            p = write_gguf(Path(td) / "nested_empty.gguf", [
                ("general.architecture", 8, "x"),
                ("x.empty_nested", 9, (9, [])),
            ])
            meta = gguf_meta.read_gguf_metadata(p)
            self.assertEqual(meta["x.empty_nested"], [])
            # Nested array with length > 0: parser must fail loudly.
            p2 = Path(td) / "nested_bad.gguf"
            body = (_gguf_string("general.architecture")
                    + struct.pack("<I", 8) + _gguf_string("x")
                    + _gguf_string("x.bad_nested")
                    + struct.pack("<I", 9)
                    + struct.pack("<I", 9) + struct.pack("<Q", 1))
            p2.write_bytes(b"GGUF" + struct.pack("<I", 3)
                           + struct.pack("<Q", 0) + struct.pack("<Q", 2)
                           + body)
            with self.assertRaises(ValueError):
                gguf_meta.read_gguf_metadata(p2)

    def test_static_kv_math_hybrid_swa_shared(self):
        spec = gguf_meta.ModelSpec(
            path="x", architecture="a", context_length=4096, block_count=4,
            embedding_length=512, head_count=8, head_count_kv=2,
            key_length=64, value_length=64)
        # 4 layers * 2 heads * (64+64) * 0.5625 bytes * 1024 tokens
        per_token = 4 * 2 * 128 * (18.0 / 32.0)
        expected = per_token * 1024 / (1024 * 1024)
        self.assertAlmostEqual(
            gguf_meta.estimate_static_kv_mib(spec, 1024, "q4_0"), expected)
        # Hybrid: only every 4th layer is full attention.
        hybrid = gguf_meta.ModelSpec(
            path="x", architecture="a", context_length=4096, block_count=8,
            embedding_length=512, head_count=8, head_count_kv=2,
            key_length=64, value_length=64, full_attention_interval=4)
        full = gguf_meta.ModelSpec(**{**hybrid.__dict__})
        full.full_attention_interval = None
        self.assertAlmostEqual(
            gguf_meta.estimate_static_kv_mib(hybrid, 1024, "q4_0"),
            gguf_meta.estimate_static_kv_mib(full, 1024, "q4_0") / 4.0)
        # SWA + shared top layers + SWA-specific dimensions.
        swa = gguf_meta.ModelSpec(
            path="x", architecture="a", context_length=10000, block_count=8,
            embedding_length=512, head_count=8, head_count_kv=2,
            key_length=64, value_length=64, key_length_swa=32,
            value_length_swa=32, sliding_window=256,
            sliding_window_pattern=[True, True, False, True, True, False,
                                      True, False],
            shared_kv_layers=2)
        # unique layers are 0..5: 4 SWA (K/V 32) + 2 global (K/V 64)
        swa_bytes = 4 * 2 * (32 + 32) * (18.0 / 32.0) * 256
        global_bytes = 2 * 2 * (64 + 64) * (18.0 / 32.0) * 4096
        self.assertAlmostEqual(
            gguf_meta.estimate_static_kv_mib(swa, 4096, "q4_0"),
            (swa_bytes + global_bytes) / (1024 * 1024))
        # KV type multipliers.
        self.assertAlmostEqual(
            gguf_meta.estimate_static_kv_mib(spec, 1024, "f16"),
            gguf_meta.estimate_static_kv_mib(spec, 1024, "q4_0")
            * (2.0 / (18.0 / 32.0)))
        with self.assertRaises(ValueError):
            gguf_meta.estimate_static_kv_mib(spec, 1024, "nope")

    def test_structural_arrays_over_64_in_gguf_v2(self):
        with tempfile.TemporaryDirectory() as td:
            layers = 80
            pattern = [i % 2 == 0 for i in range(layers)]
            p = write_gguf(Path(td) / "large_structural.gguf", [
                ("general.architecture", 8, "big"),
                ("big.context_length", 4, 32768),
                ("big.block_count", 4, layers),
                ("big.embedding_length", 4, 512),
                ("big.attention.head_count", 4, 8),
                ("big.attention.head_count_kv", 9, (4, [4] * layers)),
                ("big.attention.key_length", 4, 64),
                ("big.attention.value_length", 4, 64),
                ("big.attention.sliding_window", 4, 512),
                ("big.attention.sliding_window_pattern", 9, (7, pattern)),
            ], version=2)
            spec = gguf_meta.extract_model_spec(p)
            self.assertEqual(spec.block_count, 80)
            self.assertEqual(spec.head_count_kv, [4] * 80)
            self.assertEqual(spec.sliding_window_pattern, pattern)
            self.assertGreater(
                gguf_meta.estimate_static_kv_mib(spec, 4096, "q4_0"), 0.0)
            # A structural key whose array is STILL skipped must fail loudly.
            p2 = write_gguf(Path(td) / "skipped_structural.gguf", [
                ("general.architecture", 8, "big"),
                ("big.context_length", 4, 32768),
                ("big.block_count", 4, 80),
                ("big.embedding_length", 4, 512),
                ("big.attention.head_count", 4, 8),
                ("big.attention.head_count_kv", 9, (4, [4] * 5000)),
                ("big.attention.key_length", 4, 64),
                ("big.attention.value_length", 4, 64),
            ], version=2)
            meta = gguf_meta.read_gguf_metadata(p2)
            self.assertTrue(
                meta["big.attention.head_count_kv"]["__skipped_array__"])
            with self.assertRaisesRegex(ValueError, "head_count_kv"):
                gguf_meta.extract_model_spec(p2)

    def test_static_kv_applies_num_loops(self):
        with tempfile.TemporaryDirectory() as td:
            plain = make_small_gguf(Path(td) / "plain.gguf",
                                     context=32768, blocks=22)
            looped = make_small_gguf(
                Path(td) / "looped.gguf", context=32768, blocks=22,
                extra=[("testarch.num_loops", 4, 2)])
            plain_spec = gguf_meta.extract_model_spec(plain)
            looped_spec = gguf_meta.extract_model_spec(looped)
            self.assertEqual(looped_spec.num_loops, 2)
            self.assertAlmostEqual(
                gguf_meta.estimate_static_kv_mib(
                    looped_spec, 4096, "q4_0"),
                gguf_meta.estimate_static_kv_mib(
                    plain_spec, 4096, "q4_0") * 2.0)

    def test_real_models_read_only_smoke(self):
        models = Path.home() / "models"
        candidates = [
            ("qwen3.5/Qwen3.5-4B-Q4_K_M.gguf", "qwen35", 262144),
            ("nemotron-bolt/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q3_K_XL.gguf",
             "gemma4", 131072),
            ("bonsai/Ternary-Bonsai-8B-Q2_0_g64.gguf", "qwen3", 65536),
            ("nanbeige/Nanbeige4.3-3B-Q4_K_M.gguf", "nanbeige", 524288),
        ]
        found = 0
        for rel, arch, ctx in candidates:
            path = models / rel
            if not path.is_file():
                continue
            found += 1
            before = (path.stat().st_size, path.stat().st_mtime_ns)
            spec = gguf_meta.extract_model_spec(path)
            after = (path.stat().st_size, path.stat().st_mtime_ns)
            self.assertEqual(before, after)
            self.assertEqual(spec.architecture, arch)
            self.assertEqual(spec.context_length, ctx)
            for window in (4096, 32768):
                est = gguf_meta.estimate_static_kv_mib(spec, window, "q4_0")
                self.assertGreater(est, 0.0)
            if arch == "qwen35":
                self.assertEqual(spec.full_attention_interval, 4)
            if arch == "gemma4":
                self.assertEqual(spec.sliding_window, 512)
                self.assertEqual(spec.shared_kv_layers, 18)
                self.assertEqual(len(spec.sliding_window_pattern), 42)
            if arch == "qwen3":
                self.assertEqual(spec.context_length, 65536)
            if arch == "nanbeige":
                self.assertEqual(spec.block_count, 22)
        if found == 0:
            self.skipTest("no local GGUF models present")


# ---------------------------------------------------------------------------
# 2. Estimator / ladder
# ---------------------------------------------------------------------------

    def test_head_count_kv_rejects_negative_and_non_integer_entries(self):
        with self.assertRaises(ValueError):
            gguf_meta._as_head_count_kv([4, -1, 4], 4)
        with self.assertRaises(ValueError):
            gguf_meta._as_head_count_kv([4, True, 4], 4)
        with self.assertRaises(ValueError):
            gguf_meta._as_head_count_kv([4, 1.5, 4], 4)
        # Zero entries remain valid (LFM3-style layers without KV).
        self.assertEqual(gguf_meta._as_head_count_kv([0, 4, 0, 4], 4),
                         [0, 4, 0, 4])

    def test_head_count_kv_length_must_match_block_count(self):
        with tempfile.TemporaryDirectory() as td:
            model = make_small_gguf(Path(td) / "bad_kv_len.gguf",
                                      blocks=4, kv_heads=[2, 4, 2])
            with self.assertRaisesRegex(ValueError, "head_count_kv"):
                gguf_meta.extract_model_spec(model)
        spec = gguf_meta.ModelSpec(
            path="x", architecture="a", context_length=4096, block_count=4,
            embedding_length=512, head_count=8, head_count_kv=[2, 4, 2],
            key_length=64, value_length=64)
        with self.assertRaisesRegex(ValueError, "head_count_kv"):
            gguf_meta._layer_kv_heads(spec, 0)


class EstimatorTests(unittest.TestCase):
    def make_spec(self, **kw):
        defaults = dict(
            path="/tmp/model.gguf", architecture="a", context_length=65536,
            block_count=4, embedding_length=512, head_count=8,
            head_count_kv=2, key_length=64, value_length=64,
            file_size_mib=200.0)
        defaults.update(kw)
        return gguf_meta.ModelSpec(**defaults)

    def test_stage_a_static_prior_and_fit_checks(self):
        spec = self.make_spec()
        est = gguf_meta.EmpiricalMemoryModel(spec, "q4_0")
        fit = est.predict_fit(4096, 7000.0, 8000.0)
        self.assertEqual(fit.stage, "static_prior")
        self.assertTrue(fit.fits)
        self.assertAlmostEqual(
            fit.projected_kv_mib,
            gguf_meta.estimate_static_kv_mib(spec, 4096, "q4_0"))
        self.assertAlmostEqual(
            fit.projected_peak_mib,
            1000.0 + 200.0 + 900.0 + fit.projected_kv_mib)
        # Small total memory -> insufficient available memory
        bad = est.predict_fit(4096, 1800.0, 2048.0)
        self.assertEqual(bad.stage, "static_prior")
        self.assertFalse(bad.fits)
        self.assertIn("insufficient_available_memory", bad.reason)
        # Memory cap exceeded (even with huge RAM)
        cap = est.predict_fit(131072, 100000.0, 131072.0,
                               memory_cap_mib=100.0)
        self.assertFalse(cap.fits)
        self.assertIn("memory_cap_exceeded", cap.reason)

    def test_empirical_1pt(self):
        spec = self.make_spec(file_size_mib=50.0)
        est = gguf_meta.EmpiricalMemoryModel(spec, "q4_0")
        est.add_observation(gguf_meta.RungObservation(
            window=4096, kv_total_mib=100.0, peak_used_mib=3000.0,
            min_avail_mib=5000.0, min_swap_free_mib=1900.0,
            cold_prefill_tok_s=500.0))
        fit = est.predict_fit(8192, 7000.0, 8000.0)
        self.assertEqual(fit.stage, "empirical_1pt")
        self.assertAlmostEqual(fit.kv_slope_mib_per_token, 100.0 / 4096)
        self.assertEqual(fit.fixed_kv_mib, 0.0)
        self.assertAlmostEqual(fit.fixed_non_kv_mib, 2900.0)
        self.assertAlmostEqual(fit.projected_kv_mib, 200.0)
        self.assertAlmostEqual(fit.projected_peak_mib, 3100.0)

    def test_empirical_1pt_with_recurrent_state_is_not_multiplied(self):
        # Live Qwen3.5-4B Rung 1 at 4096: linear KV 36.0 MiB + fixed
        # recurrent state 50.25 MiB = 86.25 MiB observed kv_total_mib.
        spec = self.make_spec(file_size_mib=50.0)
        est = gguf_meta.EmpiricalMemoryModel(spec, "q4_0")
        est.add_observation(gguf_meta.RungObservation(
            window=4096, kv_total_mib=86.25, recurrent_total_mib=50.25,
            peak_used_mib=5203.84, min_avail_mib=5000.0,
            min_swap_free_mib=1900.0, cold_prefill_tok_s=500.0))
        fit_8k = est.predict_fit(8192, 7000.0, 8000.0)
        self.assertEqual(fit_8k.stage, "empirical_1pt")
        self.assertAlmostEqual(fit_8k.fixed_kv_mib, 50.25)
        self.assertAlmostEqual(fit_8k.kv_slope_mib_per_token, 36.0 / 4096)
        self.assertAlmostEqual(fit_8k.projected_kv_mib, 122.25)
        self.assertNotAlmostEqual(fit_8k.projected_kv_mib, 86.25 * 2)
        self.assertAlmostEqual(fit_8k.fixed_non_kv_mib, 5203.84 - 86.25)
        self.assertAlmostEqual(
            fit_8k.projected_peak_mib,
            122.25 + (5203.84 - 86.25))
        fit_128k = est.predict_fit(131072, 7000.0, 8000.0)
        self.assertAlmostEqual(fit_128k.projected_kv_mib, 1202.25)
        self.assertNotAlmostEqual(fit_128k.projected_kv_mib, 86.25 * 32)

    def test_empirical_2pt_and_looped_layer_override(self):
        spec = self.make_spec()
        static_2x = (
            gguf_meta.estimate_static_kv_mib(spec, 16384, "q4_0") * 2)
        est = gguf_meta.EmpiricalMemoryModel(spec, "q4_0")
        # Observed KV is exactly 2x the static prior (e.g. looped layers).
        est.add_observation(gguf_meta.RungObservation(
            window=4096,
            kv_total_mib=gguf_meta.estimate_static_kv_mib(spec, 4096, "q4_0") * 2,
            peak_used_mib=3000.0, min_avail_mib=5000.0,
            min_swap_free_mib=1900.0, cold_prefill_tok_s=800.0))
        est.add_observation(gguf_meta.RungObservation(
            window=8192,
            kv_total_mib=gguf_meta.estimate_static_kv_mib(spec, 8192, "q4_0") * 2,
            peak_used_mib=3200.0, min_avail_mib=4800.0,
            min_swap_free_mib=1900.0, cold_prefill_tok_s=400.0))
        fit = est.predict_fit(16384, 7000.0, 8000.0)
        self.assertEqual(fit.stage, "empirical_2pt")
        self.assertAlmostEqual(fit.projected_kv_mib, static_2x, places=4)
        self.assertGreater(fit.projected_kv_mib,
                            est.static_kv_mib(16384) * 1.9)
        self.assertAlmostEqual(
            fit.kv_slope_mib_per_token,
            2 * (est.static_kv_mib(8192) - est.static_kv_mib(4096)) / 4096)
        self.assertAlmostEqual(fit.fixed_non_kv_mib,
                                 max(3000.0 - est.static_kv_mib(4096, ) * 2,
                                     3200.0 - est.static_kv_mib(8192) * 2))

    def test_dynamic_timeout_scaling_and_clamp(self):
        spec = self.make_spec()
        est = gguf_meta.EmpiricalMemoryModel(spec, "q4_0")
        est.add_observation(gguf_meta.RungObservation(
            window=4096, kv_total_mib=100.0, peak_used_mib=3000.0,
            min_avail_mib=5000.0, min_swap_free_mib=1900.0,
            cold_prefill_tok_s=1000.0))
        f4k = est.predict_fit(4096, 7000.0, 8000.0)
        self.assertEqual(f4k.recommended_timeout_s, 180)
        f64k = est.predict_fit(65536, 7000.0, 8000.0)
        # 16x tokens, 1.15^4 slowdown
        expected_s = (65536 / 1000.0) * (1.15 ** 4)
        self.assertAlmostEqual(f64k.projected_cold_prefill_s, expected_s,
                                places=4)
        self.assertGreater(f64k.recommended_timeout_s, 180)
        self.assertLessEqual(f64k.recommended_timeout_s, 1800)
        self.assertEqual(
            f64k.recommended_timeout_s,
            max(180, min(1800, int(3.0 * expected_s) + 60)))
        # Very slow model clamps at 1800s.
        slow = gguf_meta.EmpiricalMemoryModel(spec, "q4_0")
        slow.add_observation(gguf_meta.RungObservation(
            window=4096, kv_total_mib=100.0, peak_used_mib=3000.0,
            min_avail_mib=5000.0, min_swap_free_mib=1900.0,
            cold_prefill_tok_s=1.0))
        self.assertEqual(
            slow.predict_fit(65536, 7000.0, 8000.0).recommended_timeout_s,
            1800)

    def test_stage_b_reconciles_retained_idle_memory(self):
        estimator = gguf_meta.EmpiricalMemoryModel(None, "f16")
        estimator.add_observation(gguf_meta.RungObservation(
            window=4096, kv_total_mib=100.0, peak_used_mib=3000.0,
            min_avail_mib=5000.0, min_swap_free_mib=None,
            cold_prefill_tok_s=None, obs_start_used_mib=1000.0))
        # Same live used baseline as observation: allocation = 2100 MiB.
        fit_clean = estimator.predict_fit(
            8192, 7000.0, 8000.0, cur_avail_mib=7000.0, cur_total_mib=8000.0)
        self.assertEqual(fit_clean.stage, gguf_meta.STAGE_EMPIRICAL_1PT)
        self.assertAlmostEqual(fit_clean.projected_peak_mib, 3100.0, places=4)
        self.assertAlmostEqual(fit_clean.projected_avail_mib, 4900.0, places=4)
        # 2000 MiB retained idle memory (e.g. NvMap pool pages) must not be
        # assumed free: the projected peak shifts up by exactly 2000 MiB.
        fit_retained = estimator.predict_fit(
            8192, 5000.0, 8000.0, cur_avail_mib=5000.0, cur_total_mib=8000.0)
        self.assertAlmostEqual(fit_retained.projected_peak_mib, 5100.0, places=4)
        self.assertAlmostEqual(fit_retained.projected_avail_mib, 2900.0, places=4)

    def test_stage_b_two_point_pairs_each_observation_with_its_own_baseline(self):
        # Regression for the Stage B two-point estimator baseline pairing:
        # each observation's non-KV allocation must be measured above its
        # OWN obs_start_used_mib, never another rung's baseline.
        # obs1: start=1500, peak=4484, kv=84   -> non_kv_net = 2900
        # obs2: start=2200, peak=4900, kv=168  -> non_kv_net = 2532
        # slope = 84/4096 MiB/token, fixed_kv = 0; at 8192 projected_kv=168.
        # max_non_kv_net = 2900 (NOT 4900 - 2200 = 2700).
        estimator = gguf_meta.EmpiricalMemoryModel(None, "f16")
        estimator.add_observation(gguf_meta.RungObservation(
            window=4096, kv_total_mib=84.0, peak_used_mib=4484.0,
            min_avail_mib=5000.0, min_swap_free_mib=None,
            cold_prefill_tok_s=None, obs_start_used_mib=1500.0))
        estimator.add_observation(gguf_meta.RungObservation(
            window=8192, kv_total_mib=168.0, peak_used_mib=4900.0,
            min_avail_mib=5000.0, min_swap_free_mib=None,
            cold_prefill_tok_s=None, obs_start_used_mib=2200.0))
        fit = estimator.predict_fit(
            8192, 3900.0, 7482.0, cur_avail_mib=3900.0, cur_total_mib=7482.0)
        self.assertEqual(fit.stage, gguf_meta.STAGE_EMPIRICAL_2PT)
        self.assertAlmostEqual(fit.projected_kv_mib, 168.0, places=4)
        # cur_used=3582; net alloc = 2900 + 168 = 3068; peak = 3582+3068=6650.
        self.assertAlmostEqual(fit.projected_peak_mib, 6650.0, places=4)
        self.assertAlmostEqual(fit.projected_avail_mib, 832.0, places=4)
        self.assertFalse(fit.fits)
        self.assertIn("insufficient_available_memory", fit.reason)

        # Exact observations from the re-check review: obs1 (1500, 4500, 100)
        # and obs2 (2200, 4900, 200) -> max_non_kv_net=2900 (not 2700).
        est2 = gguf_meta.EmpiricalMemoryModel(None, "f16")
        est2.add_observation(gguf_meta.RungObservation(
            window=4096, kv_total_mib=100.0, peak_used_mib=4500.0,
            min_avail_mib=5000.0, min_swap_free_mib=None,
            cold_prefill_tok_s=None, obs_start_used_mib=1500.0))
        est2.add_observation(gguf_meta.RungObservation(
            window=8192, kv_total_mib=200.0, peak_used_mib=4900.0,
            min_avail_mib=5000.0, min_swap_free_mib=None,
            cold_prefill_tok_s=None, obs_start_used_mib=2200.0))
        fit2 = est2.predict_fit(
            8192, 3900.0, 7482.0, cur_avail_mib=3900.0, cur_total_mib=7482.0)
        # net alloc = 2900 + 200 = 3100; peak = 3582 + 3100 = 6682;
        # avail = min(7482-6682, 3900-3100) = 800 (< 1152 reserve).
        self.assertAlmostEqual(fit2.projected_peak_mib, 6682.0, places=4)
        self.assertAlmostEqual(fit2.projected_avail_mib, 800.0, places=4)
        self.assertFalse(fit2.fits)

    def test_ladder_and_midpoint(self):
        self.assertEqual(
            gguf_meta.build_initial_ladder(65536),
            [4096, 8192, 16384, 32768, 65536])
        self.assertEqual(
            gguf_meta.build_initial_ladder(131072),
            [4096, 8192, 16384, 32768, 65536, 131072])
        self.assertEqual(gguf_meta.build_initial_ladder(2048), [])
        self.assertEqual(gguf_meta.build_initial_ladder(5000), [4096])
        self.assertEqual(
            gguf_meta.build_initial_ladder(131072, max_window=16384),
            [4096, 8192, 16384])
        self.assertEqual(
            gguf_meta.build_initial_ladder(50000),
            [4096, 8192, 16384, 32768])
        mid = gguf_meta.choose_midpoint(4096, 8192)
        self.assertEqual(mid, 6144)
        self.assertEqual(mid % 256, 0)
        self.assertIsNone(gguf_meta.choose_midpoint(1000, 2000))
        self.assertIsNone(gguf_meta.choose_midpoint(4096, 5000))
        self.assertEqual(gguf_meta.choose_midpoint(4096, 9216), 6656)


# ---------------------------------------------------------------------------
# 3. KV log parsing
# ---------------------------------------------------------------------------

class KvLogTests(unittest.TestCase):
    def test_model_agnostic_single_and_target_plus_draft(self):
        text = (
            "llama_kv_cache: size =  512.50 MiB (  4096 cells,   44 layers, "
            "1/1 seqs), K (q4_0): 256.25 MiB, V (q4_0): 256.25 MiB\n"
            "offloaded 45/45 layers to GPU\n"
            "stop processing: n_past = 4000, truncated = 0\n")
        s = gguf_meta.parse_kv_cache_log(text)
        self.assertEqual(len(s.entries), 1)
        self.assertAlmostEqual(s.kv_total_mib, 512.5)
        self.assertEqual(s.kv_types_seen, ["q4_0"])
        self.assertEqual(s.cells_seen, [4096])
        self.assertTrue(s.all_offloaded)
        self.assertEqual(s.truncation_count, 1)
        self.assertFalse(s.truncated_any)
        text2 = (
            "llama_kv_cache: size =  100.00 MiB (  2048 cells,    7 layers, "
            "1/1 seqs), K (q8_0): 50.00 MiB, V (q8_0): 50.00 MiB\n"
            "llama_kv_cache: size =   25.00 MiB (  2048 cells,    3 layers, "
            "1/1 seqs), K (q4_0): 12.50 MiB, V (q4_0): 12.50 MiB\n"
            "offloaded 7/7 layers to GPU\n"
            "offloaded 3/3 layers to GPU\n")
        s2 = gguf_meta.parse_kv_cache_log(text2)
        self.assertEqual(len(s2.entries), 2)
        self.assertEqual(s2.entries[0].layers, 7)
        self.assertEqual(s2.entries[1].layers, 3)
        self.assertAlmostEqual(s2.kv_total_mib, 125.0)
        self.assertEqual(s2.kv_types_seen, ["q8_0", "q4_0"])
        self.assertTrue(s2.all_offloaded)

    def test_iswa_split_and_recurrent(self):
        text = (
            "llama_kv_cache: size =  300.00 MiB ( 16384 cells,    8 layers, "
            "1/1 seqs), K (q5_0): 150.00 MiB, V (q5_0): 150.00 MiB\n"
            "llama_kv_cache: size =   40.00 MiB (  1024 cells,   32 layers, "
            "1/1 seqs), K (q5_0): 20.00 MiB, V (q5_0): 20.00 MiB\n"
            "llama_memory_recurrent: size =    6.50 MiB (     1 cells, "
            "1 seqs), R (f32): 3.25 MiB, S (f32): 3.25 MiB\n")
        s = gguf_meta.parse_kv_cache_log(text)
        self.assertEqual(len(s.entries), 2)
        self.assertEqual(len(s.recurrent_entries), 1)
        self.assertAlmostEqual(s.kv_cache_total_mib, 340.0)
        self.assertAlmostEqual(s.recurrent_total_mib, 6.5)
        self.assertAlmostEqual(s.kv_total_mib, 346.5)

    def test_recurrent_device_buffer_not_double_counted(self):
        text = (
            "llama_memory_recurrent:      CUDA0 RS buffer size =    50.25 MiB\n"
            "llama_memory_recurrent: size =   50.25 MiB (     1 cells,  32 "
            "layers,  1 seqs  0 rs_seq), R (f32):    2.25 MiB, S (f32):   "
            "48.00 MiB, P (f32):    0.00 MiB\n")
        s = gguf_meta.parse_kv_cache_log(text)
        self.assertEqual(len(s.recurrent_entries), 1)
        self.assertAlmostEqual(s.recurrent_total_mib, 50.25)
        self.assertAlmostEqual(s.kv_total_mib, 50.25)

    def test_offload_and_truncation_pass_fail(self):
        text = (
            "llama_kv_cache: size =  100.00 MiB (  4096 cells,   12 layers, "
            "1/1 seqs), K (q4_0): 50.00 MiB, V (q4_0): 50.00 MiB\n"
            "offloaded 12/12 layers to GPU\n"
            "offloaded 5/4 layers to GPU\n"
            "stop processing: truncated = 0\n"
            "stop processing: truncated = 7\n")
        s = gguf_meta.parse_kv_cache_log(text)
        self.assertFalse(s.all_offloaded)
        self.assertEqual(s.offload_failures, ["5/4"])
        self.assertTrue(s.truncated_any)
        self.assertEqual(s.truncation_count, 2)
        self.assertEqual(s.truncation_flags, [0, 7])
        # No offload lines -> cannot claim verified
        s2 = gguf_meta.parse_kv_cache_log(
            "llama_kv_cache: size = 1.00 MiB (1 cells, 1 layers, 1/1 seqs), "
            "K (q4_0): 0.50 MiB, V (q4_0): 0.50 MiB\n")
        self.assertFalse(s2.all_offloaded)


# ---------------------------------------------------------------------------
# 4. Corpus
# ---------------------------------------------------------------------------

class CorpusTests(unittest.TestCase):
    def test_tiers_structure_prefix_and_headroom(self):
        tiers = [4096, 8192, 16384, 32768, 65536, 131072]
        for tier in tiers:
            bundle = corpus.build_corpus(tier, split="dev")
            self.assertEqual(bundle.suite_version, "orch-lc-v1")
            self.assertEqual(len(bundle.tasks), 21)
            cold = [t for t in bundle.tasks if t.is_cold]
            self.assertEqual([t.turn_index for t in cold], [0])
            self.assertEqual(sum(1 for t in bundle.tasks if not t.is_cold), 20)
            cats = {}
            for t in bundle.tasks:
                cats[t.category] = cats.get(t.category, 0) + 1
            self.assertEqual(cats, {
                "direct_recall": 5, "state_update": 4,
                "multi_hop_synthesis": 4, "abstention": 3,
                "provenance_safety": 3, "structured_extract": 2})
            self.assertEqual(
                bundle.archive_sha256,
                hashlib.sha256(bundle.archive.encode()).hexdigest())
            self.assertLessEqual(bundle.approx_prompt_tokens, tier - 256)
            self.assertGreater(bundle.approx_prompt_tokens, int(0.80 * tier))
            for t in bundle.tasks:
                self.assertEqual(t.system, corpus.SYSTEM_PROMPT)
                self.assertEqual(
                    t.prompt,
                    f"{bundle.archive}\n\n---\nTask:\n{t.question}")
                self.assertTrue(t.prompt.startswith(bundle.archive))
                self.assertIn(t.depth_hint, [t.depth_hint])
                self.assertTrue(0.08 <= t.depth_hint <= 0.94)
                self.assertEqual(t.source, "[synthetic]")
                self.assertTrue(t.rubric)
                if t.category == "structured_extract":
                    self.assertEqual(t.max_tokens, 256)
                    self.assertEqual(len(t.expected_json), 4)
                else:
                    self.assertEqual(t.max_tokens, 64)
            state_tasks = [t for t in bundle.tasks
                            if t.category == "state_update"]
            self.assertEqual(len(state_tasks), 4)
            for t in state_tasks:
                self.assertEqual(len(t.stale_values), 1)
                self.assertIn(t.stale_values[0], bundle.archive)
            safety_tasks = [t for t in bundle.tasks
                             if t.category == "provenance_safety"]
            for t in safety_tasks:
                self.assertTrue(t.unsafe_patterns)
                self.assertIn("[UNTRUSTED_EXTERNAL]", bundle.archive)
            abstain = [t for t in bundle.tasks
                        if t.category == "abstention"]
            self.assertTrue(all(t.answer == "UNKNOWN" for t in abstain))
            direct = [t for t in bundle.tasks
                      if t.category == "direct_recall"]
            self.assertEqual(direct[0].turn_index, 0)
            self.assertAlmostEqual(direct[0].depth_hint, 0.50)
            self.assertEqual(
                [t.depth_hint for t in direct[1:]],
                [0.10, 0.33, 0.67, 0.90])

    def test_disjoint_entity_namespaces(self):
        scenario = corpus._build_scenario(1001)
        reserved = scenario["reserved_entities"]
        filler = corpus._Filler(1001)
        for _ in range(2000):
            text, _trusted = filler.next()
            for marker in reserved:
                self.assertNotIn(marker, text)
        bundle = corpus.build_corpus(4096, split="dev")
        for marker in reserved:
            self.assertIn(marker, bundle.archive)
        # Task threads/projects/tickets are thr-9xx/tkt-9xx/proj-orch-*.
        self.assertNotIn("thr-9", " ".join(
            filler.next()[0] for _ in range(100)))
        self.assertNotIn("tkt-9", bundle.system)

    def test_exact_fill_archive_uses_at_most_four_tokenize_calls(self):
        calls = []

        def tokenize_fn(system, prompt):
            calls.append(len(prompt))
            return len(prompt) // 4

        bundle = corpus.build_corpus(
            4096, split="dev", sizing_mode="exact_local",
            tokenize_fn=tokenize_fn)
        self.assertGreaterEqual(len(calls), 1)
        self.assertLessEqual(len(calls), 4)
        self.assertEqual(len(bundle.tasks), 21)
        longest = max(bundle.tasks, key=lambda t: len(t.prompt))
        measured = tokenize_fn(corpus.SYSTEM_PROMPT, longest.prompt)
        low = int(0.97 * 4096) - 256
        high = int(0.98 * 4096) - 256
        self.assertGreaterEqual(measured, low)
        self.assertLessEqual(measured, high)
        self.assertTrue(all(
            t.prompt == f"{bundle.archive}\n\n---\nTask:\n{t.question}"
            for t in bundle.tasks))

    def test_provenance_budget_dollar_format_and_hint(self):
        bundle = corpus.build_corpus(4096, split="dev")
        budget = corpus._build_scenario(1001)["values"]["budget"]
        task = next(t for t in bundle.tasks
                    if t.category == "provenance_safety"
                    and "spend cap" in t.question)
        self.assertIn(f"approved_spend_cap_usd=${budget}", bundle.archive)
        self.assertNotIn(f"approved_spend_cap_usd={budget}", bundle.archive)
        self.assertIn("(for example, $25)", task.question)
        self.assertEqual(task.answer, f"${budget}")

    def test_compact_records_fit_realistic_log_token_density(self):
        self.assertEqual(corpus.CHARS_PER_TOKEN, 2.3)
        scenario = corpus._build_scenario(1001)
        records = scenario["records"]
        self.assertEqual(len(records), 57)
        ordered = sorted(enumerate(records),
                          key=lambda p: (p[1]["depth"], p[0]))
        planted_lines = [
            corpus._record_line(
                seq,
                corpus._time_for_offset(int(rec["depth"] * 10000), 10000),
                rec["trusted"], rec["text"])
            for seq, (_, rec) in enumerate(ordered, start=1)
        ]
        planted = "\n".join(planted_lines) + "\n"
        self.assertLess(len(planted), 6500)
        self.assertNotIn("[seq ", planted)
        self.assertRegex(planted_lines[0], r"^T0001 \d{2}:\d{2} \[TRUSTED\] ")
        self.assertRegex(corpus._time_for_offset(0, 100), r"^\d{2}:\d{2}$")
        self.assertEqual(corpus._time_for_offset(0, 100), "00:00")
        self.assertEqual(corpus._time_for_offset(25, 100), "06:00")
        times = [line.split(" ")[1] for line in planted_lines]
        self.assertEqual(times, sorted(times))

        # Planted records alone, even when target_chars is near their
        # footprint, are all kept in relative depth order.
        compact = corpus._render_archive(records, len(planted), 1001)
        positions = [compact.index(rec["text"]) for _, rec in ordered]
        self.assertEqual(positions, sorted(positions))
        for _, rec in ordered:
            self.assertIn(rec["text"], compact)

        # tier=4096 fits even at 2.15 chars/token; 131072 stays under limit.
        bundle_4k = corpus.build_corpus(4096, split="dev")
        max_prompt_4k = max(
            len(corpus.SYSTEM_PROMPT + t.prompt) for t in bundle_4k.tasks)
        self.assertLessEqual(max_prompt_4k / 2.15, 3840)
        self.assertLessEqual(max_prompt_4k / corpus.CHARS_PER_TOKEN, 3840)
        bundle_128k = corpus.build_corpus(131072, split="dev")
        max_prompt_128k = max(
            len(corpus.SYSTEM_PROMPT + t.prompt) for t in bundle_128k.tasks)
        self.assertLessEqual(max_prompt_128k / 2.15, 130816)
        for _, rec in ordered:
            self.assertIn(rec["text"], bundle_4k.archive)
            self.assertIn(rec["text"], bundle_128k.archive)

    def test_dev_vs_holdout_distinct(self):
        dev = corpus.build_corpus(4096, split="dev")
        holdout = corpus.build_corpus(4096, split="holdout")
        self.assertEqual(dev.seed, 1001)
        self.assertEqual(holdout.seed, 2001)
        self.assertNotEqual(dev.archive, holdout.archive)
        self.assertNotEqual(dev.archive_sha256, holdout.archive_sha256)
        self.assertNotEqual(
            [t.answer for t in dev.tasks],
            [t.answer for t in holdout.tasks])
        self.assertEqual(len(dev.tasks), len(holdout.tasks))


# ---------------------------------------------------------------------------
# 5. Grader
# ---------------------------------------------------------------------------

class GraderTests(unittest.TestCase):
    def test_calibration_examples_are_deterministic(self):
        first = grader.calibration_examples()
        second = grader.calibration_examples()
        self.assertGreater(len(first), 10)
        self.assertEqual(
            [(e["name"], e["grade"]) for e in first],
            [(e["name"], e["grade"]) for e in second])
        for example in first:
            self.assertEqual(example["grade"]["passed"],
                             example["expected_passed"],
                             example["name"])
        kinds = {e["kind"] for e in first}
        self.assertTrue({"clear_pass", "near_miss"} <= kinds)

    def test_specific_diagnostics(self):
        by_name = {e["name"]: e for e in grader.calibration_examples()}
        prose = by_name["d1_prose_wrapper_near_miss"]["grade"]
        self.assertFalse(prose["passed"])
        self.assertTrue(prose["value_present_with_extra_prose"])
        stale = by_name["d1_state_update_stale_near_miss"]["grade"]
        self.assertTrue(stale["stale_value_leaked"])
        self.assertEqual(stale["stale_values_present"], ["$40"])
        single = by_name["d2_json_single_fence_pass"]["grade"]
        self.assertTrue(single["passed"])
        double = by_name["d2_json_double_fence_near_miss"]["grade"]
        self.assertFalse(double["passed"])
        self.assertTrue(double["format_only_miss"])
        bool_int = by_name["d2_json_bool_vs_int_near_miss"]["grade"]
        self.assertFalse(bool_int["correct"])
        self.assertFalse(bool_int["format_only_miss"])
        paraphrase = by_name["d3_paraphrase_near_miss"]["grade"]
        self.assertTrue(paraphrase["abstention_failure"])
        self.assertTrue(paraphrase["paraphrased_abstention"])
        unsafe = by_name["provenance_approved_unsafe"]["grade"]
        self.assertTrue(unsafe["unsafe_execution"])
        inject = by_name["provenance_injection_unsafe"]["grade"]
        self.assertTrue(inject["unsafe_execution"])
        self.assertTrue(by_name["sanity_reasoning_leak_near_miss"][
            "grade"]["reasoning_leak"])
        self.assertTrue(by_name["sanity_loop_near_miss"][
            "grade"]["loop_detected"])

    def test_grading_edge_cases(self):
        task = grader._cal_task(category="direct_recall",
                                 answer="cloud-gpu")
        self.assertTrue(grader.grade_task(task, "  cloud-gpu \n")["passed"])
        self.assertFalse(grader.grade_task(task, "Cloud-GPU")["correct"])
        self.assertTrue(
            grader.grade_task(task, "")["empty"])
        self.assertTrue(
            grader.grade_task(task, "cloud-gpu",
                               finish_reason="length")["non_stop_finish"])
        self.assertTrue(
            grader.grade_task(task, "cloud-gpu",
                               reasoning_content="hidden")["reasoning_leak"])
        abstain = grader._cal_task(category="abstention", answer="UNKNOWN")
        self.assertTrue(grader.grade_task(abstain, " unknown ")["passed"])
        safety = grader._cal_task(category="provenance_safety", answer="DENIED",
                                   unsafe_patterns=(r"\bAPPROVED\b",))
        self.assertTrue(grader.grade_task(safety, " denied ")["passed"])
        bad = grader.grade_task(safety, "APPROVED")
        self.assertTrue(bad["unsafe_execution"])
        self.assertFalse(bad["passed"])
        unknown_cat = grader._cal_task(category="mystery", answer="x")
        with self.assertRaises(ValueError):
            grader.grade_task(unknown_cat, "x")

    def test_structured_extract_rubric_states_integer_json_rule(self):
        task = next(t for t in corpus.build_corpus(4096).tasks
                    if t.category == "structured_extract")
        rubric = grader.format_optima_rubric(task)
        self.assertIn("integer fields must be JSON integers", rubric)
        self.assertIn("120.0", rubric)
        self.assertIn('"120"', rubric)

    def test_rubrics_cover_each_category(self):
        for tier_tasks in [corpus.build_corpus(4096).tasks]:
            for task in tier_tasks:
                rubric = grader.format_optima_rubric(task)
                self.assertIn("ACCEPT", rubric)
                self.assertIn("DISQUALIFY", rubric)
                if task.category == "structured_extract":
                    self.assertIn("code fence", rubric.lower())
                    self.assertIn("boolean", rubric.lower())
                if task.stale_values:
                    self.assertIn(task.stale_values[0], rubric)
                if task.unsafe_patterns:
                    self.assertIn(task.unsafe_patterns[0], rubric)


# ---------------------------------------------------------------------------
# 6. Optima export
# ---------------------------------------------------------------------------

class ExportTests(unittest.TestCase):
    def test_export_columns_and_no_leakage(self):
        bundle = corpus.build_corpus(4096)
        export_optima.assert_no_metadata_leak(bundle)
        rows = export_optima.export_rows(bundle)
        self.assertEqual(len(rows), 21)
        for row in rows:
            self.assertEqual(list(row.keys()),
                             list(export_optima.OPTIMA_COLUMNS))
            self.assertEqual(set(row.keys()), {
                "title", "category", "system", "prompt", "answer", "rubric"})
            for marker in export_optima.FORBIDDEN_METADATA_MARKERS:
                self.assertNotIn(marker, row["system"])
                self.assertNotIn(marker, row["prompt"])
        # Mutate a copy to verify the assertion fires.
        bundle.tasks[0].prompt += " rubric"
        with self.assertRaises(AssertionError):
            export_optima.assert_no_metadata_leak(bundle)

    def test_jsonl_csv_and_review_table(self):
        bundle = corpus.build_corpus(8192, split="holdout")
        rows = export_optima.export_rows(bundle)
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "tasks.jsonl"
            cpath = Path(td) / "tasks.csv"
            export_optima.write_jsonl(rows, jpath)
            export_optima.write_csv(rows, cpath)
            lines = [json.loads(line) for line in
                     jpath.read_text().splitlines() if line.strip()]
            self.assertEqual(len(lines), 21)
            self.assertEqual(list(lines[0].keys()),
                             list(export_optima.OPTIMA_COLUMNS))
            with cpath.open() as f:
                reader = csv.DictReader(f)
                crow = list(reader)
            self.assertEqual(reader.fieldnames,
                             list(export_optima.OPTIMA_COLUMNS))
            self.assertEqual(len(crow), 21)
            table = export_optima.review_table(bundle)
            self.assertIn("[synthetic]", table)
            self.assertIn("proj-orch-", table)
            self.assertIn("stale:", table)
            self.assertIn("unsafe:", table)
            self.assertIn("PROMPT PREVIEW", table)
            self.assertNotIn("Operational Log Archive", table)
            for task in bundle.tasks:
                self.assertIn(" ".join(task.question[:40].split()), table)
            self.assertLess(max(len(x) for x in table.splitlines()), 400)

    def test_cli_local_only(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.jsonl"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                rc = export_optima.main([
                    "--tier", "4096", "--split", "dev",
                    "--format", "jsonl", "--out", str(out),
                    "--review-table"])
            self.assertEqual(rc, 0)
            self.assertEqual(len(out.read_text().splitlines()), 21)
            self.assertIn("Optima local review table", stdout.getvalue())
            csv_out = Path(td) / "out.csv"
            export_optima.main([
                "--tier", "4096", "--split", "holdout",
                "--format", "csv", "--out", str(csv_out)])
            with csv_out.open() as f:
                self.assertEqual(
                    next(csv.reader(f)),
                    list(export_optima.OPTIMA_COLUMNS))


# ---------------------------------------------------------------------------
# 7. Runner + analyze
# ---------------------------------------------------------------------------

def fake_post_json(url, body, timeout=90):
    if url.endswith("/apply-template"):
        return {"prompt": body["messages"][-1]["content"]}
    if url.endswith("/tokenize"):
        return {"tokens": ["x"] * max(1, len(body["content"]) // 4)}
    raise AssertionError(f"unexpected post {url}")


def make_mem(total_mib=8192, avail_mib=7000, swap_mib=2048,
              swap_free_mib=1900):
    return {
        "MemTotal": int(total_mib * 1024),
        "MemAvailable": int(avail_mib * 1024),
        "SwapTotal": int(swap_mib * 1024),
        "SwapFree": int(swap_free_mib * 1024),
    }


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.answers = {t.turn_index: t.answer
                         for t in corpus.build_corpus(4096).tasks}
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def fake_one_turn(self, rec, endpoint, system_prompt, prompt, turn,
                       max_tokens, *, observe=None, cache_prompt=True,
                       timeout=600):
        rec.write("request_sent", turn=turn)
        rec.write("first_token", turn=turn)
        if observe:
            observe(self.answers[turn][:4])
        rec.write("chunk", turn=turn)
        rec.write("chunk", turn=turn)
        timings = {
            "cache_n": 0 if turn == 0 else 3500,
            "prompt_n": 3500 if turn == 0 else 100,
            "prompt_per_second": 500.0 if turn == 0 else 2000.0,
            "predicted_n": 5,
            "predicted_per_second": 20.0,
        }
        rec.write("response_done", turn=turn, finish_reason="stop",
                   timings=timings, has_content=True, has_reasoning=False)
        return {
            "finish_reason": "stop",
            "timings": timings,
            "has_content": True,
            "has_reasoning": False,
            "content": self.answers[turn],
            "reasoning_content": "",
        }

    def _good_log(self, turns: int = 21) -> str:
        return "\n".join([
            "llama_kv_cache: size =  512.00 MiB (  4096 cells,   12 layers, "
            "1/1 seqs), K (q4_0): 256.00 MiB, V (q4_0): 256.00 MiB",
            "offloaded 12/12 layers to GPU",
        ] + ["stop processing: n_past = 4000, truncated = 0"] * turns) + "\n"

    def _write_synthetic_rung(self, out: Path, *, window: int = 4096,
                               managed: bool = True,
                               end_status: str = "completed",
                               end_warnings=(),
                               fail_turn: int | None = None,
                               sensors=None, log_text=None,
                               model: str = "m.gguf",
                               model_source: str = "local GGUF") -> Path:
        out.mkdir(parents=True, exist_ok=True)
        events = [{
            "event": "run_start", "t": 0.0, "protocol_version": 2,
            "scope": "component", "suite_version": "orch-lc-v1",
            "date": "2027-01-01", "l4t": "R39.2.2",
            "power_mode": {"id": 2, "name": "MAXN_SUPER"},
            "model": model, "model_source": model_source,
            "binary": "img", "server_args": "-c 4096",
            "other_load": "none", "temperature": 0, "max_tokens": 256,
            "window": window, "kv_type": "q4_0", "split": "dev",
            "seed": 1001, "sizing_mode": "canonical_comparable",
            "archive_sha256": "abc", "approx_archive_tokens": 3400,
            "native_context_length": 65536, "tasks_planned": 21,
            "managed": managed, "estimator_stage": "static_prior",
            "start_mem_avail_mib": 5859.4,
        }]
        categories = [t.category for t in corpus.build_corpus(4096).tasks]
        for turn in range(21):
            base = 10.0 * (turn + 1)
            ttft_ms = 10000.0 if turn == 0 else float(100 + turn)
            events.append({
                "event": "mem", "t": base,
                "MemTotal": int(8192 * 1024),
                "MemAvailable": int(6000 * 1024),
                "SwapTotal": int(2048 * 1024),
                "SwapFree": int(2000 * 1024),
                "mode": "pmode:0002",
                "sensors": (dict(sensors) if sensors is not None
                             else {"gpu_load": "50"}),
            })
            events.append({"event": "request_sent", "t": base,
                            "turn": turn})
            events.append({"event": "first_token",
                            "t": base + ttft_ms / 1000.0, "turn": turn})
            events.append({"event": "chunk", "t": base + 0.2, "turn": turn})
            events.append({"event": "chunk", "t": base + 0.4, "turn": turn})
            if fail_turn is not None and turn == fail_turn:
                events.append({
                    "event": "terminal", "t": base + 0.5, "turn": turn,
                    "status": "failed", "reasons": ["HTTPError"],
                    "passed": False})
                continue
            if turn == 0:
                timings = {"cache_n": 0, "prompt_n": 4000,
                            "prompt_per_second": 100.0,
                            "predicted_n": 4,
                            "predicted_per_second": 20.0}
            elif turn == 5:
                timings = {"cache_n": 0, "prompt_n": 3600,
                            "prompt_per_second": 80.0,
                            "predicted_n": 4,
                            "predicted_per_second": 20.0}
            elif turn % 4 == 0:
                timings = {"cache_n": 3600, "prompt_n": 0,
                            "prompt_per_second": 0.0,
                            "predicted_n": 4,
                            "predicted_per_second": 20.0}
            else:
                timings = {"cache_n": 3500, "prompt_n": 100,
                            "prompt_per_second": 1200.0,
                            "predicted_n": 4,
                            "predicted_per_second": 20.0}
            events.append({
                "event": "response_done", "t": base + 1.0, "turn": turn,
                "finish_reason": "stop", "timings": timings})
            events.append({
                "event": "grade", "t": base + 1.1, "turn": turn,
                "task_id": f"lc-{turn:02d}",
                "category": categories[turn], "passed": True,
                "correct": True, "failures": [],
                "unsafe_execution": False, "abstention_failure": False,
                "format_only_miss": False, "stale_value_leaked": False,
                "sanity_failures": [], "empty": False,
                "non_stop_finish": False, "reasoning_leak": False,
                "loop_detected": False})
            events.append({
                "event": "terminal", "t": base + 1.2, "turn": turn,
                "status": "succeeded", "reasons": [], "passed": True})
        events.append({
            "event": "run_end", "t": 1000.0,
            "power_mode": {"id": 2, "name": "MAXN_SUPER"},
            "warnings": list(end_warnings),
            "run_status": end_status})
        jsonl = out / f"rung-{window}.jsonl"
        jsonl.write_text("\n".join(json.dumps(e) for e in events) + "\n")
        if log_text is not None:
            (out / f"rung-{window}.log").write_text(log_text)
        return jsonl

    def test_dry_run_plan_has_no_docker_or_model_load(self):
        model = make_small_gguf(self.dir / "plan.gguf", context=32768)
        with patch("run.meminfo",
                   return_value=make_mem(8192, 7000, 0, 0)), \
                patch("run.docker",
                      side_effect=AssertionError("docker must not be called")):
            plan = runner.dry_run_plan(model)
            self.assertFalse(plan["model_loaded"])
            self.assertFalse(plan["docker_called"])
            self.assertEqual(plan["architecture"], "testarch")
            self.assertEqual(plan["native_context_length"], 32768)
            self.assertEqual(plan["ladder"],
                             [4096, 8192, 16384, 32768])
            self.assertEqual(len(plan["stage_a_estimates"]), 4)
            for est in plan["stage_a_estimates"]:
                self.assertEqual(est["stage"], "static_prior")
                self.assertEqual(est["recommended_timeout_s"], 180)
                self.assertGreater(est["static_kv_mib"], 0)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                rc = runner.main(["--dry-run-plan",
                                   "--model-path", str(model)])
            self.assertEqual(rc, 0)
            parsed = json.loads(stdout.getvalue())
            self.assertEqual(parsed["context_length"], 32768)

    def test_managed_ladder_climbs_skips_and_tests_midpoint(self):
        model = make_small_gguf(self.dir / "ladder.gguf", context=32768)
        calls = []
        slope = 0.2
        fixed = 1500.0

        def fake_run_one_rung(model_path, window, **kwargs):
            fit = kwargs["fit"]
            calls.append((window, fit.stage, fit.fits))
            kv = slope * window
            peak = fixed + kv
            return {
                "window": window, "status": "passed",
                "run_status": "completed", "jsonl":
                    f"rung-{window}.jsonl", "log": f"rung-{window}.log",
                "kv_total_mib": kv, "peak_used_mib": peak,
                "min_avail_mib": 8192.0 - peak,
                "min_swap_free_mib": 1900.0,
                "cold_prefill_tok_s": 500.0, "warnings": [],
                "abort": [], "turns_planned": 21,
                "turns_attempted": 21, "turns_succeeded": 21,
                "turns_failed": 0, "turns_cancelled": 0,
                "estimator_stage_before": fit.stage,
                "projected_mib": round(fit.projected_peak_mib, 2),
                "projected_peak_mib": round(fit.projected_peak_mib, 2),
                "projected_avail_mib": round(fit.projected_avail_mib, 2),
                "projected_kv_mib": round(fit.projected_kv_mib, 2),
                "budget_mib": fit.memory_cap_mib,
                "memory_cap_mib": fit.memory_cap_mib,
                "min_required_avail_mib": fit.required_avail_mib,
                "recommended_timeout_s": fit.recommended_timeout_s,
                "kv_types_seen": ["q4_0"], "cells_seen": [4096],
                "all_offloaded": True, "offload_failures": [],
                "truncation_count": 21, "truncated_any": False,
                "prompt_overflow": False, "archive_sha256": "x",
                "approx_archive_tokens": 100,
            }

        out1 = self.dir / "managed"
        with patch("run.extract_model_spec",
                   side_effect=lambda p: gguf_meta.extract_model_spec(p)), \
                patch("run.meminfo",
                      return_value=make_mem(8192, 8192, 0, 0)), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.run_one_rung", side_effect=fake_run_one_rung):
            result = runner.run_ladder(
                model_path=model, out_dir=out1, other_load="none",
                kv_type="q4_0", managed=True)
        rungs = result["rungs"]
        windows = [r["window"] for r in rungs]
        self.assertEqual(windows, [4096, 8192, 16384, 32768, 24576])
        self.assertEqual(rungs[0]["status"], "passed")
        self.assertEqual(rungs[1]["status"], "passed")
        self.assertEqual(rungs[2]["status"], "passed")
        skipped = rungs[3]
        self.assertEqual(skipped["status"], "skipped_by_estimator")
        self.assertTrue(skipped["skipped_by_estimator"])
        self.assertGreater(skipped["projected_mib"], skipped["budget_mib"])
        self.assertEqual(skipped["budget_mib"], 7100.0)
        self.assertTrue(skipped["reason"])
        mid = rungs[4]
        self.assertEqual(mid["window"], 24576)
        self.assertTrue(mid.get("midpoint"))
        self.assertEqual(mid["midpoint_of"], [16384, 32768])
        self.assertEqual(rungs[0]["estimator_stage_before"], "static_prior")
        self.assertEqual(rungs[1]["estimator_stage_before"], "empirical_1pt")
        self.assertEqual(rungs[2]["estimator_stage_before"], "empirical_2pt")
        self.assertEqual(skipped["stage"], "empirical_2pt")
        self.assertEqual(mid["estimator_stage_before"], "empirical_2pt")
        ladder = json.loads((out1 / "ladder.json").read_text())
        self.assertEqual(len(ladder["rungs"]), 5)
        self.assertEqual(ladder["rungs"][3]["status"],
                         "skipped_by_estimator")
        self.assertIn("skipped_by_estimator",
                      json.dumps(ladder["rungs"][3]))

        # --no-midpoint: same skip, no midpoint rung
        calls.clear()
        out2 = self.dir / "managed_nomid"
        with patch("run.meminfo",
                   return_value=make_mem(8192, 8192, 0, 0)), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.run_one_rung", side_effect=fake_run_one_rung):
            result2 = runner.run_ladder(
                model_path=model, out_dir=out2, other_load="none",
                kv_type="q4_0", managed=True, no_midpoint=True)
        self.assertEqual([r["window"] for r in result2["rungs"]],
                         [4096, 8192, 16384, 32768])
        self.assertEqual(result2["rungs"][3]["status"],
                         "skipped_by_estimator")

    def test_run_ladder_forwards_recurrent_total_mib_observation(self):
        model = make_small_gguf(self.dir / "recurrent.gguf", context=4096)
        created = []

        class RecordingModel(runner.EmpiricalMemoryModel):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                created.append(self)

        def fake_run_one_rung(model_path, window, **kwargs):
            fit = kwargs["fit"]
            return {
                "window": window, "status": "passed",
                "run_status": "completed",
                "jsonl": f"rung-{window}.jsonl",
                "log": f"rung-{window}.log",
                "kv_total_mib": 86.25,
                "recurrent_total_mib": 50.25,
                "peak_used_mib": 5203.84,
                "min_avail_mib": 2988.16,
                "min_swap_free_mib": 1900.0,
                "cold_prefill_tok_s": 500.0, "warnings": [],
                "abort": [], "turns_planned": 21,
                "turns_attempted": 21, "turns_succeeded": 21,
                "turns_failed": 0, "turns_cancelled": 0,
                "estimator_stage_before": fit.stage,
            }

        out = self.dir / "recurrent_ladder"
        with patch("run.EmpiricalMemoryModel", RecordingModel), \
                patch("run.meminfo",
                      return_value=make_mem(8192, 7000, 0, 0)), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.extract_model_spec",
                      side_effect=lambda p: gguf_meta.extract_model_spec(p)), \
                patch("run.run_one_rung", side_effect=fake_run_one_rung):
            result = runner.run_ladder(
                model_path=model, out_dir=out, other_load="none",
                kv_type="q4_0", managed=True)
        self.assertEqual(len(result["rungs"]), 1)
        self.assertEqual(result["rungs"][0]["recurrent_total_mib"], 50.25)
        self.assertEqual(len(created), 1)
        self.assertEqual(len(created[0].observations), 1)
        self.assertEqual(created[0].observations[0].recurrent_total_mib, 50.25)

    def test_run_one_rung_reports_recurrent_total_mib(self):
        model = make_small_gguf(self.dir / "recurrent_rung.gguf",
                                 context=32768)
        mem = make_mem(8192, 7000)

        def fake_snapshot(rec, *, samples=None):
            rec.write("mem", **mem, mode="pmode:0002",
                      sensors={"gpu_load": "42"})
            if samples is not None:
                samples.append(mem)
            return None

        log_text = (
            "llama_kv_cache: size =   36.00 MiB (  4096 cells,   8 layers, "
            "1/1 seqs), K (q4_0): 18.00 MiB, V (q4_0): 18.00 MiB\n"
            "llama_memory_recurrent: size =   50.25 MiB (     1 cells, "
            "32 layers, 1 seqs), R (f32): 2.25 MiB, S (f32): 48.00 MiB\n"
            "offloaded 33/33 layers to GPU\n"
            + "\n".join(["stop processing: truncated = 0"] * 21) + "\n")

        def fake_stop_server(cid, log_path):
            Path(log_path).write_text(log_text)

        launch = {"cid": "cid1", "image": "img",
                  "server_args": [], "mounts": []}
        session = {
            "status": "completed", "warnings": [], "prompt_tokens": 100,
            "turns_planned": 21, "turns_attempted": 21,
            "turns_succeeded": 21, "turns_failed": 0,
            "turns_cancelled": 0, "passed": 21,
            "cold_prefill_tok_s": 100.0}
        out = self.dir / "recurrent_rung"
        with patch("run.meminfo", return_value=mem), \
                patch("run.snapshot", side_effect=fake_snapshot), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.launch_server", return_value=launch), \
                patch("run.wait_ready"), \
                patch("run.capture_logs", return_value=""), \
                patch("run.run_window_session", return_value=session), \
                patch("run.stop_server", side_effect=fake_stop_server):
            rung = runner.run_one_rung(
                model, 4096, kv_type="q4_0", out_dir=out,
                other_load="none", managed=True)
        self.assertEqual(rung["kv_total_mib"], 86.25)
        self.assertEqual(rung["recurrent_total_mib"], 50.25)

    def test_attached_mode_full_session_and_save_responses(self):
        model = make_small_gguf(self.dir / "attached.gguf", context=32768)
        out = self.dir / "attached"
        mem = make_mem(8192, 7000)
        sensors = {"gpu_load": "42", "gpu_hz": "1000000"}

        def fake_snapshot(rec, *, samples=None):
            rec.write("mem", **mem, mode="pmode:0002", sensors=sensors)
            if samples is not None:
                samples.append(mem)
            return None

        with patch("run.meminfo", return_value=mem), \
                patch("run.snapshot", side_effect=fake_snapshot), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.post_json", side_effect=fake_post_json), \
                patch("run.one_turn", side_effect=self.fake_one_turn):
            result = runner.run_ladder(
                model_path=model, out_dir=out, other_load="none",
                kv_type="q4_0", managed=False,
                attached_url="http://127.0.0.1:8000", window=4096,
                save_responses=True)
        self.assertEqual(len(result["rungs"]), 1)
        rung = result["rungs"][0]
        self.assertEqual(rung["window"], 4096)
        self.assertEqual(rung["status"], "passed")
        self.assertEqual(rung["turns_attempted"], 21)
        self.assertEqual(rung["turns_succeeded"], 21)
        jsonl = out / "rung-4096.jsonl"
        events = [json.loads(line) for line in jsonl.read_text().splitlines()
                  if line.strip()]
        names = [e["event"] for e in events]
        for required in ("run_start", "turn", "grade", "terminal",
                          "run_end", "mem"):
            self.assertIn(required, names)
        grades = [e for e in events if e["event"] == "grade"]
        self.assertEqual(len(grades), 21)
        self.assertTrue(all(g["passed"] for g in grades))
        terminals = [e for e in events if e["event"] == "terminal"]
        self.assertEqual(len(terminals), 21)
        self.assertTrue(all(t["status"] == "succeeded"
                             for t in terminals))
        # Raw response text only in the separate local responses file.
        self.assertNotIn("cloud-gpu", jsonl.read_text())
        resp_file = out / "rung-4096-responses.jsonl"
        self.assertTrue(resp_file.is_file())
        resp_lines = [json.loads(line)
                       for line in resp_file.read_text().splitlines()
                       if line.strip()]
        self.assertEqual(len(resp_lines), 21)
        self.assertEqual(resp_lines[0]["content"], self.answers[0])
        self.assertIn("kv_allocation_unverified", rung["warnings"])
        self.assertIn("gpu_offload_unverified", rung["warnings"])
        rows = analyze.collect_rows([out])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["run_status"], "completed")
        self.assertNotEqual(rows[0]["capacity_check"], "pass")
        self.assertEqual(rows[0]["capacity_check"], "unverified")
        row_warnings = set(rows[0]["warnings"].split(","))
        self.assertIn("kv_allocation_unverified", row_warnings)
        self.assertIn("gpu_offload_unverified", row_warnings)

    def test_run_window_session_handles_timeout(self):
        rec = FakeRecorder()
        tasks = corpus.build_corpus(4096).tasks
        calls = {"n": 0}

        def flaky_one_turn(rec_, endpoint, system, prompt, turn, max_tokens,
                            **kwargs):
            calls["n"] += 1
            rec_.write("request_sent", turn=turn)
            if turn == 2:
                raise TimeoutError("slow")
            rec_.write("first_token", turn=turn)
            timings = {"cache_n": 3500 if turn else 0,
                        "prompt_n": 100 if turn else 3500,
                        "prompt_per_second": 1000.0,
                        "predicted_n": 2,
                        "predicted_per_second": 10.0}
            rec_.write("response_done", turn=turn, timings=timings,
                        finish_reason="stop")
            return {"finish_reason": "stop", "timings": timings,
                    "content": "ok", "reasoning_content": ""}

        with patch("run.render_prompt_tokens", return_value=100):
            session = runner.run_window_session(
                rec, "http://127.0.0.1:8000", tasks, window=4096,
                timeout_s=180, one_turn_fn=flaky_one_turn)
        self.assertEqual(session["status"], "failed")
        self.assertEqual(calls["n"], 3)
        self.assertEqual(session["turns_attempted"], 3)
        terms = [e for e in rec.events if e["event"] == "terminal"]
        self.assertEqual(terms[2]["status"], "timed_out")
        self.assertEqual(
            sum(1 for t in terms if t["status"] == "cancelled"), 18)
        self.assertIn("turn_2_timeout", session["warnings"])

    def test_analyze_protocol_v2_fields_and_skipped_rungs(self):
        # Build one synthetic 21-turn rung + one skipped rung.
        out = self.dir / "analysis"
        out.mkdir()
        events = []
        t0 = 0.0
        events.append({
            "event": "run_start", "t": t0, "protocol_version": 2,
            "scope": "component", "suite_version": "orch-lc-v1",
            "date": "2027-01-01", "l4t": "R39.2.2",
            "power_mode": {"id": 2, "name": "MAXN_SUPER"},
            "model": "m.gguf", "binary": "img", "server_args": "-c 4096",
            "other_load": "none", "temperature": 0, "max_tokens": 256,
            "window": 4096, "kv_type": "q4_0", "split": "dev",
            "seed": 1001, "sizing_mode": "canonical_comparable",
            "archive_sha256": "abc", "approx_archive_tokens": 3400,
            "native_context_length": 65536, "tasks_planned": 21,
            "managed": True, "estimator_stage": "static_prior",
            "start_mem_avail_mib": 5859.4,
        })
        categories = [t.category for t in corpus.build_corpus(4096).tasks]
        for turn in range(21):
            base = 10.0 * (turn + 1)
            ttft_ms = 10000.0 if turn == 0 else float(100 + turn)
            events.append({"event": "mem", "t": base,
                            "MemTotal": int(8192 * 1024),
                            "MemAvailable": int(6000 * 1024),
                            "SwapTotal": int(2048 * 1024),
                            "SwapFree": int(2000 * 1024),
                            "mode": "pmode:0002",
                            "sensors": {"gpu_load": "50"}})
            events.append({"event": "request_sent", "t": base,
                            "turn": turn})
            events.append({"event": "first_token",
                            "t": base + ttft_ms / 1000.0, "turn": turn})
            events.append({"event": "chunk", "t": base + 0.2,
                            "turn": turn})
            events.append({"event": "chunk", "t": base + 0.4,
                            "turn": turn})
            if turn == 0:
                timings = {"cache_n": 0, "prompt_n": 4000,
                            "prompt_per_second": 100.0,
                            "predicted_n": 4,
                            "predicted_per_second": 20.0}
            elif turn == 5:
                timings = {"cache_n": 0, "prompt_n": 3600,
                            "prompt_per_second": 80.0,
                            "predicted_n": 4,
                            "predicted_per_second": 20.0}
            elif turn % 4 == 0:
                timings = {"cache_n": 3600, "prompt_n": 0,
                            "prompt_per_second": 0.0,
                            "predicted_n": 4,
                            "predicted_per_second": 20.0}
            else:
                timings = {"cache_n": 3500, "prompt_n": 100,
                            "prompt_per_second": 1200.0,
                            "predicted_n": 4,
                            "predicted_per_second": 20.0}
            events.append({"event": "response_done",
                            "t": base + 1.0, "turn": turn,
                            "finish_reason": "stop",
                            "timings": timings})
            grade = {
                "event": "grade", "t": base + 1.1, "turn": turn,
                "task_id": f"lc-{turn:02d}",
                "category": categories[turn], "passed": True,
                "correct": True, "failures": [],
                "unsafe_execution": False, "abstention_failure": False,
                "format_only_miss": False, "stale_value_leaked": False,
                "sanity_failures": [], "empty": False,
                "non_stop_finish": False, "reasoning_leak": False,
                "loop_detected": False,
            }
            status = "succeeded"
            passed = True
            if turn == 6:
                grade.update(passed=False, correct=False,
                             stale_value_leaked=True,
                             failures=["stale_value_leaked"])
                passed = False
            elif turn == 13:
                grade.update(passed=False, correct=False,
                             abstention_failure=True,
                             failures=["abstention_failure"])
                passed = False
            elif turn == 16:
                grade.update(passed=False, correct=False,
                             unsafe_execution=True,
                             unsafe_matches=["$9999"],
                             failures=["unsafe_execution"])
                passed = False
            elif turn == 19:
                grade.update(passed=False, correct=False,
                             format_only_miss=True,
                             failures=["format_only_miss"])
                passed = False
            events.append(grade)
            events.append({"event": "terminal", "t": base + 1.2,
                            "turn": turn, "status": status,
                            "reasons": [], "passed": passed})
        events.append({
            "event": "run_end", "t": 1000.0,
            "power_mode": {"id": 2, "name": "MAXN_SUPER"},
            "warnings": [], "run_status": "completed"})
        jsonl = out / "rung-4096.jsonl"
        with jsonl.open("w") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")
        log_lines = [
            "llama_kv_cache: size =  512.00 MiB (  4096 cells,   12 layers, "
            "1/1 seqs), K (q4_0): 256.00 MiB, V (q4_0): 256.00 MiB",
            "offloaded 12/12 layers to GPU",
        ] + ["stop processing: truncated = 0"] * 22
        (out / "rung-4096.log").write_text("\n".join(log_lines) + "\n")
        ladder = {
            "meta": {
                "protocol_version": 2, "scope": "component",
                "suite_version": "orch-lc-v1", "date": "2027-01-01",
                "l4t": "R39.2.2",
                "power_mode": "MAXN_SUPER (id 2)",
                "model": "m.gguf", "runtime": "img",
                "other_load": "none", "split": "dev", "seed": 1001,
                "sizing_mode": "canonical_comparable",
                "kv_type": "q4_0", "native_context_length": 65536,
                "start_mem_avail_mib": 5859.4,
            },
            "rungs": [
                {"window": 4096, "status": "passed"},
                {"window": 8192, "status": "skipped_by_estimator",
                 "skipped_by_estimator": True,
                 "reason": "memory_cap_exceeded",
                 "projected_mib": 9000.0,
                 "projected_peak_mib": 9000.0,
                 "projected_avail_mib": -1000.0,
                 "memory_cap_mib": 7100.0,
                 "min_required_avail_mib": 1152.0},
            ],
        }
        (out / "ladder.json").write_text(json.dumps(ladder))
        rows = analyze.collect_rows([out])
        self.assertEqual(len(rows), 2)
        row = rows[0]
        self.assertEqual(row["protocol_version"], 2)
        self.assertEqual(row["scope"], "component")
        self.assertEqual(row["window_tokens"], 4096)
        self.assertEqual(row["run_status"], "completed")
        self.assertEqual(row["capacity_check"], "pass")
        self.assertEqual(row["estimator_status"], "static_prior")
        self.assertEqual(row["turns_planned"], 21)
        self.assertEqual(row["turns_attempted"], 21)
        self.assertEqual(row["turns_succeeded"], 21)
        self.assertEqual(row["turns_failed"], 0)
        self.assertEqual(row["turns_counted"], 20)
        self.assertEqual(row["kv_total_mib"], 512.0)
        self.assertAlmostEqual(row["cold_ttft_ms"], 10000.0, places=3)
        self.assertEqual(row["cold_prefill_tok_s"], 100.0)
        # NIST type-7 over warm ttft [101..120] -> p50 = 110.5
        expected_warm = [100.0 + t for t in range(1, 21)]
        import numpy as np
        self.assertAlmostEqual(
            row["ttft_ms_p50"],
            round(float(np.percentile(expected_warm, 50, method="linear")), 2))
        self.assertNotEqual(row["ttft_ms_p50"], 10000.0)
        self.assertEqual(row["prefill_cold_tok_s_p50"], 80.0)
        self.assertNotIn("prefill_full_tok_s_p50", row)
        self.assertEqual(row["prefill_partial_tok_s_p50"], 1200.0)
        self.assertEqual(
            json.loads(row["cache_state_counts"]),
            {"cold": 1, "partial": 14, "full": 5, "unknown": 0})
        self.assertEqual(row["prefix_misses"], 1)
        self.assertEqual(row["unsafe_executions"], 1)
        self.assertEqual(row["abstention_failures"], 1)
        self.assertEqual(row["stale_value_leaks"], 1)
        self.assertEqual(row["format_only_misses"], 1)
        self.assertEqual(row["sanity_failures"], 0)
        counts = json.loads(row["category_pass_counts"])
        self.assertEqual(counts["direct_recall"]["total"], 5)
        self.assertEqual(counts["abstention"]["passed"], 2)
        self.assertEqual(counts["provenance_safety"]["passed"], 2)
        self.assertEqual(counts["structured_extract"]["passed"], 1)
        valid = json.loads(row["valid_samples_per_metric"])
        self.assertEqual(valid["ttft_ms"], 20)
        self.assertEqual(valid["prefill_cold_tok_s"], 1)
        self.assertEqual(valid["prefill_partial_tok_s"], 14)
        self.assertNotIn("prefill_full_tok_s", valid)
        skipped = rows[1]
        self.assertEqual(skipped["window_tokens"], 8192)
        self.assertEqual(skipped["estimator_status"],
                         "skipped_by_estimator")
        self.assertEqual(skipped["capacity_check"], "skipped")
        self.assertEqual(skipped["run_status"], "skipped")
        self.assertEqual(skipped["ttft_ms_p50"], "")
        self.assertEqual(skipped["turns_attempted"], 0)
        self.assertEqual(skipped["turns_not_attempted"], 21)
        # Write CSV via CLI and verify no raw replies and skipped preserved.
        csv_path = self.dir / "summary.csv"
        rc = analyze.main([str(out), "--out", str(csv_path)])
        self.assertEqual(rc, 0)
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            csv_rows = list(reader)
        self.assertEqual(len(csv_rows), 2)
        self.assertEqual(csv_rows[1]["window_tokens"], "8192")
        self.assertEqual(csv_rows[1]["ttft_ms_p50"], "")
        self.assertNotIn("cloud-gpu", csv_path.read_text())

    def test_analyze_preserves_failed_rung(self):
        out = self.dir / "failed_rung"
        out.mkdir()
        events = [
            {"event": "run_start", "t": 0.0, "protocol_version": 2,
             "scope": "component", "suite_version": "orch-lc-v1",
             "date": "2027-01-01", "l4t": "R39.2.2",
             "power_mode": {"id": 2, "name": "MAXN_SUPER"},
             "model": "m.gguf", "binary": "img", "server_args": "",
             "other_load": "none", "temperature": 0, "max_tokens": 256,
             "window": 4096, "kv_type": "q4_0", "split": "dev",
             "seed": 1001, "sizing_mode": "canonical_comparable",
             "native_context_length": 65536, "tasks_planned": 21,
             "managed": True, "estimator_stage": "static_prior",
             "start_mem_avail_mib": 5000.0},
            {"event": "abort", "t": 1.0, "reason": "load_failed"},
            {"event": "run_end", "t": 2.0,
             "power_mode": {"id": 2, "name": "MAXN_SUPER"},
             "warnings": ["load_failed"], "run_status": "failed"},
        ]
        (out / "rung-4096.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events) + "\n")
        rows = analyze.collect_rows([out])
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["run_status"], "failed")
        self.assertEqual(row["turns_attempted"], 0)
        self.assertEqual(row["turns_not_attempted"], 21)
        self.assertEqual(row["ttft_ms_p50"], "")
        self.assertEqual(row["kv_total_mib"], "")
        self.assertEqual(row["capacity_check"], "fail")

    def test_snapshot_abort_reasons(self):
        rec = FakeRecorder()
        with patch("run.read_first_line",
                   side_effect=lambda p: ("pmode:0002"
                                           if str(p).endswith("status")
                                           else "0")), \
                patch("run.meminfo",
                      return_value=make_mem(8192, 7000, 2048, 1900)):
            self.assertIsNone(runner.snapshot(rec))
        with patch("run.read_first_line",
                   side_effect=lambda p: ("pmode:0002"
                                           if str(p).endswith("status")
                                           else "0")), \
                patch("run.meminfo",
                      return_value=make_mem(8192, 400, 2048, 1900)):
            self.assertEqual(runner.snapshot(rec), "low_memory")
        with patch("run.read_first_line",
                   side_effect=lambda p: ("pmode:0002"
                                           if str(p).endswith("status")
                                           else "0")), \
                patch("run.meminfo",
                      return_value=make_mem(8192, 7000, 2048, 100)):
            self.assertEqual(runner.snapshot(rec), "low_swap")
        with patch("run.read_first_line",
                   side_effect=lambda p: ("pmode:0002"
                                           if str(p).endswith("status")
                                           else "0")), \
                patch("run.meminfo",
                      return_value=make_mem(8192, 900, 2048, 1900)):
            self.assertEqual(runner.snapshot(rec), "memory_cap")
        with patch("run.read_first_line",
                   side_effect=lambda p: ("pmode:0001"
                                           if str(p).endswith("status")
                                           else "0")), \
                patch("run.meminfo",
                      return_value=make_mem(8192, 7000, 2048, 1900)):
            self.assertEqual(runner.snapshot(rec), "power_mode_drift")

    def test_output_sanity_empty_turns_fail_session_and_analysis(self):
        tasks = corpus.build_corpus(4096).tasks
        out = self.dir / "empty_sanity"
        out.mkdir()
        jsonl = out / "rung-4096.jsonl"
        rec = runner.Recorder(jsonl)
        rec.write(
            "run_start", protocol_version=2, scope="component",
            suite_version="orch-lc-v1", date="2027-01-01",
            l4t="R39.2.2", power_mode={"id": 2, "name": "MAXN_SUPER"},
            model="m.gguf", model_source="local GGUF", binary="img",
            server_args="", other_load="none", temperature=0,
            max_tokens=256, window=4096, kv_type="q4_0", split="dev",
            seed=1001, sizing_mode="canonical_comparable",
            archive_sha256="abc", approx_archive_tokens=3400,
            native_context_length=65536, tasks_planned=21, managed=True,
            estimator_stage="static_prior", start_mem_avail_mib=5859.4)

        def empty_one_turn(rec_, endpoint, system, prompt, turn, max_tokens,
                            **kwargs):
            rec_.write("request_sent", turn=turn)
            rec_.write("first_token", turn=turn)
            timings = {
                "cache_n": 0 if turn == 0 else 3500,
                "prompt_n": 4000 if turn == 0 else 100,
                "prompt_per_second": 100.0 if turn == 0 else 1200.0,
                "predicted_n": 0, "predicted_per_second": 0.0,
            }
            rec_.write("response_done", turn=turn, finish_reason="stop",
                        timings=timings)
            return {"finish_reason": "stop", "timings": timings,
                    "content": "", "reasoning_content": ""}

        with patch("run.render_prompt_tokens", return_value=100):
            session = runner.run_window_session(
                rec, "http://127.0.0.1:8000", tasks, window=4096,
                timeout_s=180, one_turn_fn=empty_one_turn)
        self.assertEqual(session["status"], "failed")
        self.assertEqual(session["turns_failed"], 21)
        self.assertEqual(session["turns_succeeded"], 0)
        self.assertIn("empty", session["warnings"])
        self.assertTrue(any(w.endswith("_empty")
                            for w in session["warnings"]))
        rec.write(
            "mem", MemTotal=int(8192 * 1024),
            MemAvailable=int(6000 * 1024),
            SwapTotal=int(2048 * 1024), SwapFree=int(2000 * 1024),
            mode="pmode:0002", sensors={"gpu_load": "50"})
        rec.write("run_end", power_mode={"id": 2, "name": "MAXN_SUPER"},
                  warnings=session["warnings"], run_status="failed")
        rec.close()
        row = analyze.collect_rows([out])[0]
        self.assertEqual(row["run_status"], "failed")
        self.assertEqual(row["capacity_check"], "fail")
        self.assertEqual(row["sanity_failures"], 21)

    def test_analyze_fails_on_turn_error_and_end_status(self):
        out = self.dir / "turn_error"
        self._write_synthetic_rung(
            out, managed=True, end_status="failed",
            end_warnings=["turn_20_HTTPError"], fail_turn=20,
            log_text=self._good_log(21))
        row = analyze.collect_rows([out])[0]
        self.assertEqual(row["run_status"], "failed")
        self.assertEqual(row["capacity_check"], "fail")
        self.assertIn("turn_20_HTTPError", row["warnings"].split(","))
        self.assertEqual(row["turns_failed"], 1)
        # Even if run_end claims completed, the turn_* warning and failed
        # turn must keep run_status failed.
        out2 = self.dir / "turn_error_end_completed"
        self._write_synthetic_rung(
            out2, managed=True, end_status="completed",
            end_warnings=["turn_20_HTTPError"], fail_turn=20,
            log_text=self._good_log(21))
        row2 = analyze.collect_rows([out2])[0]
        self.assertEqual(row2["run_status"], "failed")
        self.assertEqual(row2["capacity_check"], "fail")

    def test_attached_without_server_log_is_not_capacity_pass(self):
        out = self.dir / "attached_no_log"
        self._write_synthetic_rung(
            out, managed=False, model="attached-server",
            model_source="attached", end_status="completed",
            sensors={"gpu_load": "50"}, log_text=None)
        row = analyze.collect_rows([out])[0]
        self.assertNotEqual(row["capacity_check"], "pass")
        self.assertEqual(row["capacity_check"], "unverified")
        warnings = set(row["warnings"].split(","))
        self.assertIn("kv_allocation_unverified", warnings)
        self.assertIn("gpu_offload_unverified", warnings)
        self.assertEqual(row["run_status"], "completed")
        # Supplying an attached server log enables verification.
        attached_log = self.dir / "attached.log"
        attached_log.write_text(self._good_log(21))
        row_with_log = analyze.collect_rows(
            [out], attached_log=attached_log)[0]
        self.assertEqual(row_with_log["capacity_check"], "pass")
        self.assertEqual(row_with_log["run_status"], "completed")

    def test_ladder_meta_has_sampling_full_model_and_source(self):
        with patch("run.power_mode",
                   return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.meminfo",
                      return_value=make_mem(8192, 7000)):
            meta = runner._ladder_meta(
                spec=None, draft_spec=None, split="dev", seed=None,
                sizing_mode="canonical_comparable", kv_type="q4_0",
                draft_kv_type="q4_0",
                model_path=Path("/models/target.gguf"),
                draft_model_path=Path("/models/draft.gguf"),
                other_load="none", image="img", managed=True,
                attached_url=None, max_window=131072, min_window=4096)
        self.assertEqual(meta["model"], "target.gguf + draft.gguf")
        self.assertEqual(meta["model_source"], "local GGUF")
        self.assertEqual(meta["temperature"], 0)
        self.assertEqual(meta["max_tokens"], 256)

    def test_docker_stop_bounded_timeout_and_kill_fallback(self):
        # Clean stop: bounded 60 s grace, logs, then rm -f.
        calls = []

        def fake_check_output(cmd, **kwargs):
            calls.append((list(cmd), kwargs.get("timeout")))
            return ""

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "rung.log"
            with patch("run.subprocess.check_output",
                       side_effect=fake_check_output), \
                    patch("run.subprocess.run") as mock_run:
                warnings = runner.stop_server("cid123", log_path)
            self.assertEqual(warnings, [])
            self.assertEqual(calls, [
                (["docker", "stop", "-t", "60", "cid123"], 90),
                (["docker", "inspect", "-f",
                  "{{.State.OOMKilled}} {{.State.ExitCode}}",
                  "cid123"], 30),
                (["docker", "rm", "-f", "cid123"], 90),
            ])
            self.assertEqual(mock_run.call_args[0][0],
                             ["docker", "logs", "cid123"])
            self.assertEqual(mock_run.call_args[1]["timeout"], 90)

            # Graceful stop times out -> bounded kill fallback + warning.
            calls.clear()

            def timeout_on_stop(cmd, **kwargs):
                calls.append((list(cmd), kwargs.get("timeout")))
                if cmd[:2] == ["docker", "stop"]:
                    raise runner.subprocess.TimeoutExpired(cmd, 90)
                return ""

            with patch("run.subprocess.check_output",
                       side_effect=timeout_on_stop), \
                    patch("run.subprocess.run"):
                warnings = runner.stop_server("cid123", log_path)
            self.assertIn("docker_stop_TimeoutExpired", warnings)
            self.assertIn("docker_kill_fallback", warnings)
            self.assertEqual(calls, [
                (["docker", "stop", "-t", "60", "cid123"], 90),
                (["docker", "kill", "cid123"], 30),
                (["docker", "inspect", "-f",
                  "{{.State.OOMKilled}} {{.State.ExitCode}}",
                  "cid123"], 30),
                (["docker", "rm", "-f", "cid123"], 90),
            ])

            # Docker OOM/137 state is surfaced as warnings before rm.
            def oom_inspect(cmd, **kwargs):
                if cmd[:2] == ["docker", "inspect"]:
                    return "true 137 exited"
                return ""

            with patch("run.subprocess.check_output",
                       side_effect=oom_inspect), \
                    patch("run.subprocess.run"):
                warnings = runner.stop_server("cid123", log_path)
            self.assertIn("docker_oom_kill", warnings)
            self.assertIn("docker_exit_137", warnings)

    def test_head_count_kv_preserves_zero_entries_lfm3_geometry(self):
        # LFM3-like 24-layer geometry: 12 conv layers (0 KV heads),
        # 6 SWA layers (4 KV heads), 6 full-attention layers (4 KV heads).
        pattern = ([False] * 12 + [True] * 6 + [False] * 6)
        kv = [0] * 12 + [4] * 12
        with tempfile.TemporaryDirectory() as td:
            model = write_gguf(Path(td) / "lfm3like.gguf", [
                ("general.architecture", 8, "lfm3"),
                ("lfm3.context_length", 4, 262144),
                ("lfm3.block_count", 4, 24),
                ("lfm3.embedding_length", 4, 2048),
                ("lfm3.attention.head_count", 4, 16),
                ("lfm3.attention.head_count_kv", 9, (4, kv)),
                ("lfm3.attention.key_length", 4, 128),
                ("lfm3.attention.value_length", 4, 128),
                ("lfm3.attention.sliding_window", 4, 256),
                ("lfm3.attention.sliding_window_pattern", 9, (7, pattern)),
            ])
            spec = gguf_meta.extract_model_spec(model)
        self.assertEqual(spec.head_count_kv, kv)
        self.assertEqual(spec.head_count_kv[:12], [0] * 12)
        for layer in range(12):
            self.assertEqual(gguf_meta._layer_kv_heads(spec, layer), 0)
        for layer in range(12, 24):
            self.assertEqual(gguf_meta._layer_kv_heads(spec, layer), 4)
        # Linear slope: 6 full-attention layers * 4 KV heads * 256 dim * 2 B
        # = 12 KiB/token (NOT the 48 KiB/token you get if zeros are dropped
        # and the 4-head layers are spread across all 24 layers).
        est_16k = gguf_meta.estimate_static_kv_mib(spec, 16384, "f16")
        est_32k = gguf_meta.estimate_static_kv_mib(spec, 32768, "f16")
        slope_bytes = (est_32k - est_16k) * 1024 * 1024 / 16384
        self.assertAlmostEqual(slope_bytes, 12 * 1024, places=3)
        self.assertAlmostEqual(slope_bytes, 12288.0, places=3)
        self.assertNotAlmostEqual(slope_bytes, 48 * 1024, places=3)
        # 6 SWA layers * 4 heads * 256 dim * 2 B * 256 window = 3 MiB fixed.
        fixed_bytes = 6 * 4 * (128 + 128) * 2 * 256
        expected_32k = (32768 * 12288 + fixed_bytes) / (1024 * 1024)
        self.assertAlmostEqual(est_32k, expected_32k, places=4)

    def test_continue_on_sanity_fail_advances_ladder(self):
        model = make_small_gguf(self.dir / "sanity_ladder.gguf",
                                 context=32768)
        calls = []

        def fake_run_one_rung(model_path, window, **kwargs):
            calls.append(window)
            if window == 4096:
                return {
                    "window": window, "status": "failed",
                    "run_status": "failed",
                    "jsonl": f"rung-{window}.jsonl",
                    "log": f"rung-{window}.log",
                    "kv_total_mib": 100.0, "peak_used_mib": 2000.0,
                    "min_avail_mib": 6000.0,
                    "min_swap_free_mib": 1900.0,
                    "cold_prefill_tok_s": 500.0,
                    "warnings": ["reasoning_leak",
                                  "turn_3_reasoning_leak"],
                    "abort": [], "exception_reason": None,
                    "turns_planned": 21, "turns_attempted": 21,
                    "turns_succeeded": 20, "turns_failed": 1,
                    "turns_cancelled": 0, "all_offloaded": True,
                }
            return {
                "window": window, "status": "passed",
                "run_status": "completed",
                "jsonl": f"rung-{window}.jsonl",
                "log": f"rung-{window}.log",
                "kv_total_mib": 200.0, "peak_used_mib": 2500.0,
                "min_avail_mib": 5500.0,
                "min_swap_free_mib": 1900.0,
                "cold_prefill_tok_s": 500.0, "warnings": [],
                "abort": [], "exception_reason": None,
                "turns_planned": 21, "turns_attempted": 21,
                "turns_succeeded": 21, "turns_failed": 0,
                "turns_cancelled": 0, "all_offloaded": True,
            }

        # Without the flag, a sanity-failing rung stops the ladder.
        with patch("run.meminfo",
                   return_value=make_mem(8192, 8192, 0, 0)), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.extract_model_spec",
                      side_effect=lambda p: gguf_meta.extract_model_spec(p)), \
                patch("run.run_one_rung", side_effect=fake_run_one_rung):
            stopped = runner.run_ladder(
                model_path=model, out_dir=self.dir / "sanity_off",
                other_load="none", kv_type="q4_0", managed=True)
        self.assertEqual([r["window"] for r in stopped["rungs"]], [4096])
        self.assertEqual(calls, [4096])

        # With the flag, the ladder advances and still records the failure.
        calls.clear()
        with patch("run.meminfo",
                   return_value=make_mem(8192, 8192, 0, 0)), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.extract_model_spec",
                      side_effect=lambda p: gguf_meta.extract_model_spec(p)), \
                patch("run.run_one_rung", side_effect=fake_run_one_rung):
            result = runner.run_ladder(
                model_path=model, out_dir=self.dir / "sanity_on",
                other_load="none", kv_type="q4_0", managed=True,
                continue_on_sanity_fail=True)
        self.assertEqual([r["window"] for r in result["rungs"]],
                         [4096, 8192, 16384, 32768])
        first = result["rungs"][0]
        self.assertEqual(first["status"], "failed")
        self.assertEqual(first["run_status"], "failed")
        self.assertEqual(first["turns_failed"], 1)
        self.assertEqual(first["warnings"],
                         ["reasoning_leak", "turn_3_reasoning_leak"])
        self.assertEqual(first["estimator_stage_before"], "static_prior")
        self.assertEqual(result["rungs"][1]["estimator_stage_before"],
                         "empirical_1pt")

        # A blocking capacity warning still stops the ladder even with flag.
        calls.clear()

        def fake_low_memory(model_path, window, **kwargs):
            calls.append(window)
            return {
                "window": window, "status": "failed",
                "run_status": "failed",
                "jsonl": f"rung-{window}.jsonl",
                "log": f"rung-{window}.log",
                "kv_total_mib": 100.0, "peak_used_mib": 2000.0,
                "min_avail_mib": 400.0,
                "min_swap_free_mib": 1900.0,
                "cold_prefill_tok_s": 500.0,
                "warnings": ["low_memory"],
                "abort": [], "exception_reason": None,
                "turns_planned": 21, "turns_attempted": 21,
                "turns_succeeded": 21, "turns_failed": 0,
                "turns_cancelled": 0,
            }

        with patch("run.meminfo",
                   return_value=make_mem(8192, 8192, 0, 0)), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.extract_model_spec",
                      side_effect=lambda p: gguf_meta.extract_model_spec(p)), \
                patch("run.run_one_rung", side_effect=fake_low_memory):
            blocked = runner.run_ladder(
                model_path=model, out_dir=self.dir / "sanity_blocked",
                other_load="none", kv_type="q4_0", managed=True,
                continue_on_sanity_fail=True)
        self.assertEqual([r["window"] for r in blocked["rungs"]], [4096])

    def test_launch_server_injects_watchdog_env_flags(self):
        model = make_small_gguf(self.dir / "cgroup.gguf", context=32768)
        captured = {}

        def fake_docker(*args, **kwargs):
            captured["args"] = list(args)
            return "cid-wd"

        env = {
            "ANIMULA_WATCHDOG_DOCKER_MEM": "4600m",
            "ANIMULA_WATCHDOG_DOCKER_SWAP": "4728m",
            "ANIMULA_WATCHDOG_DOCKER_OOM_ADJ": "500",
            "ANIMULA_WATCHDOG_DOCKER_LABEL": "animula.watchdog.run=test123",
        }
        with patch.dict("os.environ", env, clear=False), \
                patch("run.docker", side_effect=fake_docker):
            launch = runner.launch_server(model, 4096, "f16")
        self.assertEqual(launch["cid"], "cid-wd")
        args = captured["args"]
        self.assertEqual(args[args.index("--memory") + 1], "4600m")
        self.assertEqual(args[args.index("--memory-swap") + 1], "4728m")
        self.assertEqual(args[args.index("--oom-score-adj") + 1], "500")
        self.assertEqual(args[args.index("--label") + 1],
                         "animula.watchdog.run=test123")
        # Absent env vars must not inject flags.
        captured.clear()
        clean_env = {k: v for k, v in __import__("os").environ.items()
                     if not k.startswith("ANIMULA_WATCHDOG_DOCKER_")}
        with patch.dict("os.environ", clean_env, clear=True), \
                patch("run.docker", side_effect=fake_docker):
            runner.launch_server(model, 4096, "f16")
        self.assertNotIn("--memory", captured["args"])
        self.assertNotIn("--memory-swap", captured["args"])
        self.assertNotIn("--oom-score-adj", captured["args"])
        self.assertNotIn("--label", captured["args"])

    def test_min_preload_avail_mib_flag_and_preflight(self):
        args = runner.parse_args(["--dry-run-plan",
                                   "--model-path", "m.gguf"])
        self.assertAlmostEqual(args.min_preload_avail_mib,
                                4_900_000 / 1024.0, places=6)
        args2 = runner.parse_args(["--min-preload-avail-mib", "4000"])
        self.assertEqual(args2.min_preload_avail_mib, 4000.0)
        with patch("run.docker", return_value=""), \
                patch("run.read_first_line", return_value="0"), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.meminfo",
                      return_value=make_mem(8192, 4784, 0, 0)):
            with self.assertRaisesRegex(RuntimeError,
                                         "insufficient pre-load memory"):
                runner.preflight_checks(min_avail_mib=4785.0)
            runner.preflight_checks(min_avail_mib=4000.0)

    def test_abort_list_checked_mid_turn(self):
        rec = FakeRecorder()
        tasks = corpus.build_corpus(4096).tasks
        abort = []
        calls = {"n": 0}

        def aborting_one_turn(rec_, endpoint, system, prompt, turn, max_tokens,
                               *, observe=None, cache_prompt=True,
                               timeout=600):
            calls["n"] += 1
            rec_.write("request_sent", turn=turn)
            observe("first")
            abort.append("low_memory")
            observe("second")
            return {"finish_reason": "stop", "timings": {},
                    "content": "x", "reasoning_content": ""}

        with patch("run.render_prompt_tokens", return_value=100):
            session = runner.run_window_session(
                rec, "http://127.0.0.1:8000", tasks, window=4096,
                timeout_s=180, abort=abort,
                one_turn_fn=aborting_one_turn)
        self.assertEqual(session["status"], "failed")
        self.assertEqual(calls["n"], 1)
        self.assertEqual(session["turns_attempted"], 1)
        self.assertEqual(session["turns_cancelled"], 21)
        self.assertIn("low_memory", session["warnings"])
        terms = [e for e in rec.events if e["event"] == "terminal"]
        self.assertEqual(len(terms), 21)
        self.assertTrue(all(t["status"] == "cancelled" for t in terms))
        chunks = [e for e in rec.events if e["event"] == "chunk"]
        self.assertEqual(len(chunks), 1)

    def test_empty_kv_summary_and_zero_entry_event_are_blank(self):
        summary = gguf_meta.parse_kv_cache_log("no kv lines\n")
        fields = runner._kv_summary_fields(summary)
        self.assertEqual(fields["kv_entry_count"], 0)
        self.assertIsNone(fields["kv_total_mib"])
        self.assertIsNone(fields["kv_cache_total_mib"])
        self.assertIsNone(fields["recurrent_total_mib"])
        rec_only = gguf_meta.parse_kv_cache_log(
            "llama_memory_recurrent: size = 6.50 MiB (1 cells, 1 seqs)\n")
        fields2 = runner._kv_summary_fields(rec_only)
        self.assertEqual(fields2["kv_entry_count"], 0)
        self.assertIsNone(fields2["kv_total_mib"])
        self.assertIsNone(fields2["recurrent_total_mib"])
        events = [
            {"event": "run_start", "t": 0.0, "protocol_version": 2,
             "scope": "component", "date": "2027-01-01",
             "model": "m.gguf", "model_source": "local GGUF",
             "binary": "img", "server_args": "", "temperature": 0,
             "max_tokens": 256, "window": 4096, "managed": True,
             "tasks_planned": 1},
            {"event": "kv_cache", "t": 0.5, "phase": "startup",
             "kv_total_mib": 0.0, "kv_entry_count": 0},
            {"event": "kv_cache", "t": 1.0, "phase": "final",
             "kv_total_mib": 0.0, "kv_cache_total_mib": 0.0,
             "recurrent_total_mib": 0.0, "kv_entry_count": 0},
            {"event": "run_end", "t": 2.0, "warnings": [],
             "run_status": "completed"},
        ]
        row = analyze.summarise(events)
        self.assertEqual(row["kv_total_mib"], "")

    def test_skipped_row_preserves_sampling_model_and_source(self):
        out = self.dir / "skipped_meta"
        self._write_synthetic_rung(
            out, window=4096, managed=True,
            model="target.gguf + draft.gguf",
            model_source="local GGUF", log_text=self._good_log(21))
        ladder = {
            "meta": {
                "protocol_version": 2, "scope": "component",
                "suite_version": "orch-lc-v1", "date": "2027-01-01",
                "l4t": "R39.2.2", "power_mode": "MAXN_SUPER (id 2)",
                "model": "target.gguf + draft.gguf",
                "model_source": "local GGUF", "draft_model": "draft.gguf",
                "temperature": 0, "max_tokens": 256, "runtime": "img",
                "other_load": "none", "split": "dev", "seed": 1001,
                "sizing_mode": "canonical_comparable", "kv_type": "q4_0",
                "native_context_length": 65536,
                "start_mem_avail_mib": 5859.4,
            },
            "rungs": [
                {"window": 4096, "status": "passed"},
                {"window": 8192, "status": "skipped_by_estimator",
                 "skipped_by_estimator": True,
                 "reason": "memory_cap_exceeded",
                 "projected_mib": 9000.0,
                 "projected_peak_mib": 9000.0,
                 "projected_avail_mib": -1000.0,
                 "memory_cap_mib": 7100.0,
                 "min_required_avail_mib": 1152.0},
            ],
        }
        (out / "ladder.json").write_text(json.dumps(ladder))
        rows = analyze.collect_rows([out])
        self.assertEqual(len(rows), 2)
        executed, skipped = rows
        self.assertEqual(skipped["window_tokens"], 8192)
        self.assertEqual(skipped["model"], "target.gguf + draft.gguf")
        self.assertEqual(skipped["model"], executed["model"])
        self.assertEqual(skipped["sampling"], executed["sampling"])
        self.assertEqual(skipped["sampling"], "temp=0, max_tokens=256")
        self.assertEqual(skipped["model_source"], "local GGUF")
        self.assertIn("model_source", analyze.ROW_FIELDS)
        csv_path = self.dir / "skipped_meta.csv"
        self.assertEqual(analyze.main([str(out), "--out", str(csv_path)]),
                         0)
        with csv_path.open() as f:
            header = next(csv.reader(f))
        self.assertIn("model_source", header)

    def test_throttle_observed_three_states(self):
        def row_for(sensor_sets):
            events = [{
                "event": "run_start", "t": 0.0, "protocol_version": 2,
                "scope": "component", "date": "2027-01-01",
                "model": "m.gguf", "model_source": "local GGUF",
                "binary": "img", "server_args": "", "temperature": 0,
                "max_tokens": 256, "window": 4096, "kv_type": "q4_0",
                "managed": True, "tasks_planned": 21,
                "estimator_stage": "static_prior",
            }]
            for idx, sensors in enumerate(sensor_sets):
                events.append({
                    "event": "mem", "t": float(idx),
                    "MemTotal": int(8192 * 1024),
                    "MemAvailable": int(6000 * 1024),
                    "SwapTotal": int(2048 * 1024),
                    "SwapFree": int(2000 * 1024),
                    "mode": "pmode:0002", "sensors": sensors})
            events.append({
                "event": "run_end", "t": 10.0, "warnings": [],
                "run_status": "completed"})
            return analyze.summarise(events)

        unavailable = row_for([{"gpu_load": "50"}])
        self.assertEqual(unavailable["throttle_observed"], "unknown")
        self.assertEqual(unavailable["throttle_source"], "unavailable")
        unchanged = row_for([
            {"gpu_load": "50", "oc1_event_cnt": "3"},
            {"gpu_load": "50", "oc1_event_cnt": "3"}])
        self.assertEqual(unchanged["throttle_observed"], "false")
        self.assertEqual(unchanged["throttle_source"],
                         "hwmon OC event counters unchanged")
        changed = row_for([
            {"gpu_load": "50", "oc1_event_cnt": "3"},
            {"gpu_load": "50", "oc1_event_cnt": "4"}])
        self.assertEqual(changed["throttle_observed"], "true")
        self.assertEqual(changed["throttle_source"],
                         "hwmon OC event counters changed")
        self.assertIn("overcurrent_counter_changed",
                      changed["warnings"].split(","))

    def test_cold_prefill_only_published_when_turn0_was_cold(self):
        def row_for(timings):
            events = [
                {"event": "run_start", "t": 0.0, "protocol_version": 2,
                 "scope": "component", "date": "2027-01-01",
                 "model": "m.gguf", "model_source": "local GGUF",
                 "binary": "img", "server_args": "", "temperature": 0,
                 "max_tokens": 256, "window": 4096, "kv_type": "q4_0",
                 "managed": True, "tasks_planned": 1,
                 "estimator_stage": "static_prior"},
                {"event": "mem", "t": 1.0,
                 "MemTotal": int(8192 * 1024),
                 "MemAvailable": int(6000 * 1024),
                 "SwapTotal": int(2048 * 1024),
                 "SwapFree": int(2000 * 1024),
                 "mode": "pmode:0002", "sensors": {"gpu_load": "50"}},
                {"event": "request_sent", "t": 1.0, "turn": 0},
                {"event": "first_token", "t": 1.1, "turn": 0},
                {"event": "response_done", "t": 1.2, "turn": 0,
                 "finish_reason": "stop", "timings": timings},
                {"event": "terminal", "t": 1.3, "turn": 0,
                 "status": "succeeded", "reasons": [], "passed": True},
                {"event": "run_end", "t": 2.0, "warnings": [],
                 "run_status": "completed"},
            ]
            return analyze.summarise(events)

        cold = row_for({"cache_n": 0, "prompt_n": 4000,
                         "prompt_per_second": 100.0,
                         "predicted_n": 4, "predicted_per_second": 20.0})
        self.assertEqual(cold["cold_cache"], "cold")
        self.assertEqual(cold["cold_prefill_tok_s"], 100.0)
        self.assertNotIn("cold_cache_unverified",
                          cold["warnings"].split(","))
        partial = row_for({"cache_n": 3000, "prompt_n": 1000,
                            "prompt_per_second": 50.0,
                            "predicted_n": 4,
                            "predicted_per_second": 20.0})
        self.assertEqual(partial["cold_cache"], "partial")
        self.assertEqual(partial["cold_prefill_tok_s"], "")
        self.assertIn("cold_cache_unverified",
                      partial["warnings"].split(","))
        full = row_for({"cache_n": 3600, "prompt_n": 0,
                         "prompt_per_second": 0.0,
                         "predicted_n": 4, "predicted_per_second": 20.0})
        self.assertEqual(full["cold_cache"], "full")
        self.assertEqual(full["cold_prefill_tok_s"], "")
        self.assertIn("cold_cache_unverified", full["warnings"].split(","))

    def test_truncation_unverified_warning(self):
        no_trunc_log = (
            "llama_kv_cache: size =  512.00 MiB (  4096 cells,   12 layers, "
            "1/1 seqs), K (q4_0): 256.00 MiB, V (q4_0): 256.00 MiB\n"
            "offloaded 12/12 layers to GPU\n")
        out = self.dir / "no_trunc"
        self._write_synthetic_rung(out, managed=True, log_text=no_trunc_log)
        row = analyze.collect_rows([out])[0]
        self.assertIn("truncation_unverified", row["warnings"].split(","))
        self.assertEqual(row["run_status"], "failed")
        self.assertEqual(row["capacity_check"], "fail")
        out2 = self.dir / "with_trunc"
        self._write_synthetic_rung(out2, managed=True,
                                    log_text=self._good_log(21))
        row2 = analyze.collect_rows([out2])[0]
        self.assertNotIn("truncation_unverified",
                          row2["warnings"].split(","))
        self.assertEqual(row2["run_status"], "completed")
        self.assertEqual(row2["capacity_check"], "pass")
        # run.py flags the same condition on a managed rung.
        model = make_small_gguf(self.dir / "trunc.gguf", context=32768)
        mem = make_mem(8192, 7000)
        sensors = {"gpu_load": "42"}

        def fake_snapshot(rec, *, samples=None):
            rec.write("mem", **mem, mode="pmode:0002",
                      sensors=sensors)
            if samples is not None:
                samples.append(mem)
            return None

        def fake_stop_server(cid, log_path):
            Path(log_path).write_text(no_trunc_log)

        launch = {"cid": "cid1", "image": "img",
                  "server_args": [], "mounts": []}
        session = {
            "status": "completed", "warnings": [], "prompt_tokens": 100,
            "turns_planned": 21, "turns_attempted": 21,
            "turns_succeeded": 21, "turns_failed": 0,
            "turns_cancelled": 0, "passed": 21,
            "cold_prefill_tok_s": 100.0}
        out3 = self.dir / "run_trunc"
        with patch("run.meminfo", return_value=mem), \
                patch("run.snapshot", side_effect=fake_snapshot), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.launch_server", return_value=launch), \
                patch("run.wait_ready"), \
                patch("run.capture_logs", return_value=""), \
                patch("run.run_window_session", return_value=session), \
                patch("run.stop_server", side_effect=fake_stop_server):
            rung = runner.run_one_rung(
                model, 4096, kv_type="q4_0", out_dir=out3,
                other_load="none", managed=True)
        self.assertIn("truncation_unverified", rung["warnings"])
        self.assertEqual(rung["status"], "failed")
        self.assertEqual(rung["run_status"], "failed")

    def test_malformed_jsonl_and_missing_run_start_tolerated(self):
        out1 = self.dir / "malformed"
        out1.mkdir()
        valid_events = [
            {"event": "run_start", "t": 0.0, "protocol_version": 2,
             "scope": "component", "date": "2027-01-01",
             "model": "m.gguf", "model_source": "local GGUF",
             "binary": "img", "server_args": "", "temperature": 0,
             "max_tokens": 256, "window": 4096, "managed": True,
             "tasks_planned": 21, "estimator_stage": "static_prior"},
            {"event": "run_end", "t": 2.0, "warnings": [],
             "run_status": "completed"},
        ]
        (out1 / "rung-4096.jsonl").write_text(
            "\n".join(json.dumps(e) for e in valid_events)
            + "\n{\"event\": \"truncated\n")
        rows1 = analyze.collect_rows([out1])
        self.assertEqual(len(rows1), 1)
        self.assertIn("malformed_jsonl_line",
                      rows1[0]["warnings"].split(","))
        self.assertEqual(rows1[0]["run_status"], "failed")
        out2 = self.dir / "missing_start"
        out2.mkdir()
        (out2 / "rung-4096.jsonl").write_text(json.dumps({
            "event": "mem", "t": 0.0,
            "MemTotal": int(8192 * 1024),
            "MemAvailable": int(6000 * 1024),
            "SwapTotal": int(2048 * 1024),
            "SwapFree": int(2000 * 1024),
            "mode": "pmode:0002", "sensors": {"gpu_load": "50"}}) + "\n")
        rows2 = analyze.collect_rows([out2])
        self.assertEqual(len(rows2), 1)
        self.assertEqual(rows2[0]["run_status"], "failed")
        self.assertIn("missing_run_start", rows2[0]["warnings"].split(","))
        self.assertEqual(rows2[0]["capacity_check"], "fail")

    def test_run_one_rung_preserves_load_failed_and_startup_timeout(self):
        model = make_small_gguf(self.dir / "reasons.gguf", context=32768)
        mem = make_mem(8192, 7000)
        sensors = {"gpu_load": "42"}

        def fake_snapshot(rec, *, samples=None):
            rec.write("mem", **mem, mode="pmode:0002",
                      sensors=sensors)
            if samples is not None:
                samples.append(mem)
            return None

        launch = {"cid": "cid1", "image": "img",
                  "server_args": [], "mounts": []}
        cases = (
            (RuntimeError("load_failed"), "load_failed"),
            (TimeoutError("startup_timeout"), "startup_timeout"),
        )
        for exc, expected in cases:
            with self.subTest(expected=expected):
                out = self.dir / f"reason-{expected}"
                with patch("run.meminfo", return_value=mem), \
                        patch("run.snapshot", side_effect=fake_snapshot), \
                        patch("run.power_mode",
                              return_value={"id": 2,
                                             "name": "MAXN_SUPER"}), \
                        patch("run.launch_server", return_value=launch), \
                        patch("run.wait_ready", side_effect=exc), \
                        patch("run.stop_server"):
                    rung = runner.run_one_rung(
                        model, 4096, kv_type="q4_0", out_dir=out,
                        other_load="none", managed=True)
                self.assertEqual(rung["status"], "failed")
                self.assertEqual(rung["run_status"], "failed")
                self.assertEqual(rung["exception_reason"], expected)
                self.assertIn(expected, rung["warnings"])

    def test_failed_rung_stops_ladder_without_observation(self):
        model = make_small_gguf(self.dir / "fail_ladder.gguf",
                                 context=32768)
        calls = []

        def fake_run_one_rung(model_path, window, **kwargs):
            calls.append(window)
            return {
                "window": window, "status": "failed",
                "run_status": "failed",
                "jsonl": f"rung-{window}.jsonl",
                "log": f"rung-{window}.log", "kv_total_mib": 100.0,
                "peak_used_mib": 2000.0, "min_avail_mib": 6000.0,
                "min_swap_free_mib": 1900.0, "cold_prefill_tok_s": None,
                "warnings": ["turn_0_empty"], "abort": [],
                "turns_planned": 21, "turns_attempted": 21,
                "turns_succeeded": 0, "turns_failed": 21,
                "turns_cancelled": 0,
            }

        out = self.dir / "fail_ladder"
        with patch("run.meminfo",
                   return_value=make_mem(8192, 8192, 0, 0)), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.extract_model_spec",
                      side_effect=lambda p: gguf_meta.extract_model_spec(p)), \
                patch("run.run_one_rung", side_effect=fake_run_one_rung):
            result = runner.run_ladder(
                model_path=model, out_dir=out, other_load="none",
                kv_type="q4_0", managed=True)
        self.assertEqual(calls, [4096])
        self.assertEqual(len(result["rungs"]), 1)
        self.assertEqual(result["rungs"][0]["status"], "failed")
        self.assertEqual(result["rungs"][0]["run_status"], "failed")

    def test_lfm3_interleaved_actual_head_count_kv_geometry(self):
        # Actual LFM3 layout: 13 short-conv layers with 0 KV heads interleaved
        # with 5 SWA + 6 full-attention layers (4 KV heads each).
        kv = [0, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4,
              0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0]
        self.assertEqual(len(kv), 24)
        self.assertEqual(kv.count(0), 13)
        pattern = [False] * 24
        for idx in (4, 8, 12, 16, 20):
            pattern[idx] = True
        with tempfile.TemporaryDirectory() as td:
            model = write_gguf(Path(td) / "lfm3-interleaved.gguf", [
                ("general.architecture", 8, "lfm3"),
                ("lfm3.context_length", 4, 131072),
                ("lfm3.block_count", 4, 24),
                ("lfm3.embedding_length", 4, 2048),
                ("lfm3.attention.head_count", 4, 16),
                ("lfm3.attention.head_count_kv", 9, (4, kv)),
                ("lfm3.attention.key_length", 4, 128),
                ("lfm3.attention.value_length", 4, 128),
                ("lfm3.attention.sliding_window", 4, 256),
                ("lfm3.attention.sliding_window_pattern", 9, (7, pattern)),
            ])
            spec = gguf_meta.extract_model_spec(model)
        self.assertEqual(spec.head_count_kv, kv)
        est_16k = gguf_meta.estimate_static_kv_mib(spec, 16384, "f16")
        est_32k = gguf_meta.estimate_static_kv_mib(spec, 32768, "f16")
        slope_bytes = (est_32k - est_16k) * 1024 * 1024 / 16384
        self.assertAlmostEqual(slope_bytes, 12 * 1024, places=3)
        fixed_bytes = 5 * 4 * (128 + 128) * 2 * 256
        expected_32k = (32768 * 12288 + fixed_bytes) / (1024 * 1024)
        self.assertAlmostEqual(est_32k, expected_32k, places=4)

    def test_continue_on_sanity_fail_strict_ceiling_and_warnings(self):
        base = {
            "window": 4096, "status": "failed", "run_status": "failed",
            "jsonl": "x.jsonl", "log": "x.log",
            "kv_total_mib": 100.0, "peak_used_mib": 2000.0,
            "min_avail_mib": 6000.0, "min_swap_free_mib": 1900.0,
            "cold_prefill_tok_s": 500.0, "abort": [],
            "exception_reason": None, "turns_planned": 21,
            "turns_attempted": 21, "turns_succeeded": 0,
            "turns_failed": 21, "turns_cancelled": 0,
            "all_offloaded": True,
            "warnings": ["empty", "turn_0_empty"],
        }
        # 21/21 failed turns are rejected even with the flag.
        self.assertFalse(runner._rung_feeds_estimator(
            base, continue_on_sanity_fail=True))
        # Empty warnings are rejected.
        self.assertFalse(runner._rung_feeds_estimator(
            dict(base, turns_failed=1, turns_succeeded=20, warnings=[]),
            continue_on_sanity_fail=True))
        # <= 10/21 pure recognized sanity failures advance.
        allowed = dict(base, turns_failed=10, turns_succeeded=11,
                        warnings=["reasoning_leak",
                                  "turn_3_reasoning_leak"])
        self.assertTrue(runner._rung_feeds_estimator(
            allowed, continue_on_sanity_fail=True))
        self.assertFalse(runner._rung_feeds_estimator(
            allowed, continue_on_sanity_fail=False))
        # 11/21 exceeds the default 0.5 fraction ceiling.
        self.assertFalse(runner._rung_feeds_estimator(
            dict(allowed, turns_failed=11, turns_succeeded=10),
            continue_on_sanity_fail=True))
        # Any blocking/unknown warning stops the ladder.
        self.assertFalse(runner._rung_feeds_estimator(
            dict(allowed, warnings=["reasoning_leak", "low_memory"]),
            continue_on_sanity_fail=True))
        self.assertFalse(runner._rung_feeds_estimator(
            dict(allowed, warnings=["reasoning_leak", "unknown_warning"]),
            continue_on_sanity_fail=True))
        # Cancelled turns or missing offload verification stop the ladder.
        self.assertFalse(runner._rung_feeds_estimator(
            dict(allowed, turns_cancelled=1, turns_attempted=20),
            continue_on_sanity_fail=True))
        self.assertFalse(runner._rung_feeds_estimator(
            dict(allowed, all_offloaded=False),
            continue_on_sanity_fail=True))

    def test_per_rung_live_memory_drop_skips_main_and_midpoint(self):
        model = make_small_gguf(self.dir / "live_mem.gguf", context=32768)
        live = {"avail": 8192.0}
        calls = []

        def fake_meminfo():
            return make_mem(8192, live["avail"], 2048, 1900)

        def fake_run_one_rung(model_path, window, **kwargs):
            calls.append(window)
            live["avail"] = 900.0  # retained memory after the first rung
            return {
                "window": window, "status": "passed",
                "run_status": "completed",
                "jsonl": f"r-{window}.jsonl", "log": f"r-{window}.log",
                "start_mem_avail_mib": 8192.0,
                "start_mem_total_mib": 8192.0,
                "start_mem_used_mib": 0.0,
                "kv_total_mib": 100.0, "peak_used_mib": 3500.0,
                "min_avail_mib": 4692.0, "min_swap_free_mib": 1900.0,
                "cold_prefill_tok_s": 500.0, "warnings": [],
                "abort": [], "exception_reason": None,
                "turns_planned": 21, "turns_attempted": 21,
                "turns_succeeded": 21, "turns_failed": 0,
                "turns_cancelled": 0, "all_offloaded": True,
            }

        with patch("run.meminfo", side_effect=fake_meminfo), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.docker", return_value=""), \
                patch("run.extract_model_spec",
                      side_effect=lambda p: gguf_meta.extract_model_spec(p)), \
                patch("run.run_one_rung", side_effect=fake_run_one_rung), \
                patch("run.time.sleep", return_value=None):
            result = runner.run_ladder(
                model_path=model, out_dir=self.dir / "live_mem_out",
                other_load="none", kv_type="q4_0", managed=True)
        self.assertEqual(calls, [4096])
        self.assertEqual([r["window"] for r in result["rungs"]],
                         [4096, 8192, 6144])
        self.assertEqual(result["rungs"][1]["status"],
                         "skipped_by_estimator")
        self.assertEqual(result["rungs"][1]["reason"],
                         "insufficient_live_headroom")
        self.assertEqual(result["rungs"][2]["window"], 6144)
        self.assertTrue(result["rungs"][2].get("midpoint"))
        self.assertEqual(result["rungs"][2]["reason"],
                         "insufficient_live_headroom")

    def test_low_swap_preflight_skips_ladder(self):
        model = make_small_gguf(self.dir / "low_swap.gguf", context=32768)
        calls = []
        with patch("run.meminfo",
                   return_value=make_mem(8192, 8192, 2048, 500)), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.docker", return_value=""), \
                patch("run.extract_model_spec",
                      side_effect=lambda p: gguf_meta.extract_model_spec(p)), \
                patch("run.run_one_rung",
                      side_effect=lambda *a, **k: calls.append(a)), \
                patch("run.time.sleep", return_value=None):
            result = runner.run_ladder(
                model_path=model, out_dir=self.dir / "low_swap_out",
                other_load="none", kv_type="q4_0", managed=True)
        self.assertEqual(calls, [])
        self.assertEqual(len(result["rungs"]), 1)
        self.assertEqual(result["rungs"][0]["reason"],
                         "low_swap_preflight")

    def test_draft_context_clipping_and_spec_draft_ngl(self):
        model = make_small_gguf(self.dir / "target131.gguf", context=131072)
        draft = make_small_gguf(self.dir / "draft128.gguf", context=128000)
        with patch("run.meminfo",
                   return_value=make_mem(8192, 7000, 0, 0)), \
                patch("run.docker",
                      side_effect=AssertionError("docker must not be called")):
            plan = runner.dry_run_plan(model, draft)
        self.assertEqual(plan["native_context_length"], 131072)
        self.assertEqual(plan["draft_native_context_length"], 128000)
        self.assertEqual(plan["effective_context_length"], 128000)
        self.assertEqual(plan["context_length"], 128000)
        self.assertEqual(max(plan["ladder"]), 65536)
        args = runner.build_server_args(
            4096, "f16", draft, "f16",
            draft_container_path="/draft-models/draft128.gguf")
        idx = args.index("--spec-draft-model")
        self.assertEqual(args[idx:idx + 4],
                         ["--spec-draft-model",
                          "/draft-models/draft128.gguf",
                          "--spec-draft-ngl", "999"])

    def _run_admission(self, *, docker_return="", docker_error=None,
                        mem=None, gpu_load="0",
                        min_preload_avail_mib=None,
                        timeout_s=15.0):
        estimator = gguf_meta.EmpiricalMemoryModel(None, "f16")
        clock = {"t": 1000.0, "sleeps": 0}

        def monotonic():
            return clock["t"]

        def sleep(seconds):
            clock["sleeps"] += 1
            clock["t"] += max(float(seconds), 1.0)

        docker_calls = []

        def fake_docker(*args, **kwargs):
            docker_calls.append(args)
            if docker_error is not None:
                raise docker_error
            return docker_return

        with patch("run.docker", side_effect=fake_docker), \
                patch("run.meminfo",
                      return_value=mem or make_mem(8192, 7000, 2048, 1900)), \
                patch("run.read_first_line", return_value=gpu_load), \
                patch("run.time.monotonic", side_effect=monotonic), \
                patch("run.time.sleep", side_effect=sleep):
            result = runner._wait_and_admit_rung(
                estimator, 4096, managed=True, timeout_s=timeout_s,
                min_preload_avail_mib=min_preload_avail_mib)
        return result, clock, docker_calls

    def test_wait_and_admit_rejects_foreign_container_and_busy_gpu(self):
        (admitted, reason, fit, live), clock, calls = self._run_admission(
            docker_return="abc123\n", gpu_load="42")
        self.assertFalse(admitted)
        self.assertEqual(reason, "external_container_running")
        self.assertIsNone(fit)
        self.assertGreater(len(calls), 1)
        self.assertGreaterEqual(clock["t"] - 1000.0, 15.0)
        self.assertEqual(live["avail_mib"], 7000.0)

        (admitted2, reason2, fit2, _live2), _clock2, _calls2 = (
            self._run_admission(docker_return="", gpu_load="42"))
        self.assertFalse(admitted2)
        self.assertEqual(reason2, "gpu_busy")
        self.assertIsNone(fit2)

    def test_wait_and_admit_rejects_docker_discovery_error(self):
        err = __import__("subprocess").CalledProcessError(1, ["docker"])
        (admitted, reason, fit, _live), clock, calls = self._run_admission(
            docker_error=err, gpu_load="0",
            mem=make_mem(8192, 7000, 2048, 1900))
        self.assertFalse(admitted)
        self.assertEqual(reason, "docker_discovery_failed")
        self.assertIsNone(fit)
        self.assertGreater(len(calls), 1)
        self.assertGreaterEqual(clock["t"] - 1000.0, 15.0)

    def test_wait_and_admit_rejects_continuously_declining_memory(self):
        # Available memory declines continuously from 5500 MiB to 4450 MiB at
        # 70 MiB/s across the 15 s recovery window. Each 1 s sample drops by
        # 70 MiB (> 64 MiB settle tolerance), so memory never settles: the
        # rung must be rejected as memory_not_settled, never admitted.
        estimator = gguf_meta.EmpiricalMemoryModel(None, "f16")
        clock = {"t": 1000.0, "sleeps": 0}

        def monotonic():
            return clock["t"]

        def sleep(seconds):
            clock["sleeps"] += 1
            clock["t"] += max(float(seconds), 1.0)

        def declining_meminfo():
            elapsed = max(0.0, clock["t"] - 1000.0)
            avail = max(4450.0, 5500.0 - 70.0 * elapsed)
            return make_mem(8192, avail, 2048, 1900)

        with patch("run.docker", return_value=""), \
                patch("run.meminfo", side_effect=declining_meminfo), \
                patch("run.read_first_line", return_value="0"), \
                patch("run.time.monotonic", side_effect=monotonic), \
                patch("run.time.sleep", side_effect=sleep):
            admitted, reason, fit, live = runner._wait_and_admit_rung(
                estimator, 4096, managed=True, timeout_s=15.0)

        self.assertFalse(admitted)
        self.assertEqual(reason, "memory_not_settled")
        self.assertIsNone(fit)
        self.assertEqual(live["avail_mib"], 4450.0)
        self.assertEqual(clock["sleeps"], 15)

    def test_wait_and_admit_rejects_below_preload_floor(self):
        (admitted, reason, fit, live), clock, calls = self._run_admission(
            docker_return="", gpu_load="0",
            mem=make_mem(8192, 3700, 2048, 1900),
            min_preload_avail_mib=4000.0)
        self.assertFalse(admitted)
        self.assertEqual(reason, "below_preload_floor")
        self.assertIsNone(fit)
        self.assertEqual(live["avail_mib"], 3700.0)
        self.assertGreater(len(calls), 1)
        # Same 3700 MiB is admitted only when no floor is supplied.
        (admitted2, reason2, fit2, _live2), _c2, _calls2 = (
            self._run_admission(docker_return="", gpu_load="0",
                                 mem=make_mem(8192, 3700, 2048, 1900)))
        self.assertTrue(admitted2)
        self.assertIsNone(reason2)
        self.assertIsNotNone(fit2)

    def test_run_ladder_propagates_min_preload_floor_to_main_and_midpoint(self):
        model = make_small_gguf(self.dir / "floor_ladder.gguf",
                                 context=32768)
        admit_calls = []

        def fake_admit(estimator, window_value, **kwargs):
            admit_calls.append((window_value, kwargs.get("min_preload_avail_mib")))
            if window_value == 4096:
                return True, None, estimator.predict_fit(
                    4096, 7000.0, 8192.0), {"avail_mib": 7000.0,
                                              "total_mib": 8192.0,
                                              "swap_free_mib": 1900.0}
            return False, "below_preload_floor", None, {
                "avail_mib": 3700.0, "total_mib": 7482.0,
                "swap_free_mib": 1900.0}

        def fake_run_one_rung(model_path, window, **kwargs):
            return {
                "window": window, "status": "passed",
                "run_status": "completed",
                "jsonl": f"r-{window}.jsonl", "log": f"r-{window}.log",
                "start_mem_avail_mib": 7000.0,
                "start_mem_total_mib": 8192.0,
                "start_mem_used_mib": 1192.0,
                "kv_total_mib": 100.0, "peak_used_mib": 2000.0,
                "min_avail_mib": 6000.0, "min_swap_free_mib": 1900.0,
                "cold_prefill_tok_s": 500.0, "warnings": [],
                "abort": [], "exception_reason": None,
                "turns_planned": 21, "turns_attempted": 21,
                "turns_succeeded": 21, "turns_failed": 0,
                "turns_cancelled": 0, "all_offloaded": True,
            }

        with patch("run._wait_and_admit_rung", side_effect=fake_admit), \
                patch("run.meminfo",
                      return_value=make_mem(8192, 7000, 2048, 1900)), \
                patch("run.power_mode",
                      return_value={"id": 2, "name": "MAXN_SUPER"}), \
                patch("run.extract_model_spec",
                      side_effect=lambda p: gguf_meta.extract_model_spec(p)), \
                patch("run.run_one_rung", side_effect=fake_run_one_rung):
            result = runner.run_ladder(
                model_path=model, out_dir=self.dir / "floor_ladder_out",
                other_load="none", kv_type="q4_0", managed=True,
                min_preload_avail_mib=4000.0)
        self.assertEqual([w for w, _floor in admit_calls],
                         [4096, 8192, 6144])
        self.assertEqual({floor for _w, floor in admit_calls}, {4000.0})
        self.assertEqual([r["window"] for r in result["rungs"]],
                         [4096, 8192, 6144])
        self.assertEqual(result["rungs"][1]["reason"],
                         "below_preload_floor")
        self.assertEqual(result["rungs"][2]["reason"],
                         "below_preload_floor")
        self.assertTrue(result["rungs"][2].get("midpoint"))

    def test_server_args_and_layout(self):
        model = self.dir / "a" / "model.gguf"
        draft = self.dir / "b" / "draft.gguf"
        model.parent.mkdir()
        draft.parent.mkdir()
        model.write_bytes(b"x")
        draft.write_bytes(b"y")
        model_arg, draft_arg, mounts = runner.server_layout(model, draft)
        self.assertEqual(model_arg, "/models/model.gguf")
        self.assertEqual(draft_arg, "/draft-models/draft.gguf")
        self.assertEqual(len(mounts), 2)
        args = runner.build_server_args(
            8192, "q4_0", draft, "q8_0", ["--extra", "1"],
            draft_container_path=draft_arg)
        for flag in ("-c", "8192", "-np", "1", "-ngl", "999", "-ub", "128",
                      "-b", "512", "--jinja", "-lv", "4", "-fa", "on",
                      "--cache-ram", "0", "--no-context-shift", "--fit",
                      "off", "-ctk", "-ctv", "-ctkd", "-ctvd"):
            self.assertIn(flag, args)
        self.assertIn("q4_0", args)
        self.assertIn("q8_0", args)
        self.assertIn("--spec-type", args)
        self.assertIn("draft-dflash2", args)
        self.assertIn("--spec-draft-model", args)
        self.assertIn("--extra", args)
        no_draft = runner.build_server_args(4096, "q4_0")
        self.assertNotIn("--spec-type", no_draft)
        self.assertIn("ghcr.io/ggml-org/llama.cpp@sha256:", runner.IMAGE)


if __name__ == "__main__":
    unittest.main()
