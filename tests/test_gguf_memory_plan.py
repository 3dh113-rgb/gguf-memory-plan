#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gguf_memory_plan import (
    BYTES_PER_PARAM,
    fmt_bytes,
    kv_cache_bytes,
    main,
    parse_param_count,
    weight_bytes,
)


class TestParse(unittest.TestCase):
    def test_b_suffix(self):
        self.assertEqual(parse_param_count("7B"), 7e9)
        self.assertEqual(parse_param_count("7b"), 7e9)

    def test_m_suffix(self):
        self.assertEqual(parse_param_count("350M"), 350e6)

    def test_raw(self):
        self.assertEqual(parse_param_count("7000000000"), 7e9)


class TestWeights(unittest.TestCase):
    def test_fp16_7b(self):
        # 7e9 * 2 = 14e9 bytes
        self.assertAlmostEqual(weight_bytes(7e9, "FP16"), 14e9)

    def test_q4_k_m_factor(self):
        self.assertAlmostEqual(
            weight_bytes(1e9, "Q4_K_M"), 1e9 * BYTES_PER_PARAM["Q4_K_M"]
        )

    def test_q8_0(self):
        self.assertAlmostEqual(weight_bytes(1e9, "Q8_0"), 1e9)

    def test_unknown(self):
        with self.assertRaises(ValueError):
            weight_bytes(1e9, "NOPE")


class TestKV(unittest.TestCase):
    def test_formula(self):
        # 2 * 32 * 8 * 128 * 2048 * 2
        expected = 2 * 32 * 8 * 128 * 2048 * 2
        self.assertEqual(
            kv_cache_bytes(32, 8, 128, 2048, 2.0), expected
        )


class TestFmt(unittest.TestCase):
    def test_gib(self):
        self.assertIn("GiB", fmt_bytes(2 * 1024**3))


class TestCLI(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(main(["--params", "7B", "--quant", "Q4_K_M"]), 0)

    def test_with_kv(self):
        self.assertEqual(
            main(
                [
                    "--params",
                    "7B",
                    "--quant",
                    "Q8_0",
                    "--layers",
                    "32",
                    "--n-kv-heads",
                    "8",
                    "--head-dim",
                    "128",
                    "--seq-len",
                    "4096",
                ]
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main()
