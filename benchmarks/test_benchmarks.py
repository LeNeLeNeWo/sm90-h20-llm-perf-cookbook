"""CPU-runnable unit tests for roofline_h20.py and abbaab_harness.py."""

from __future__ import annotations

import unittest
import numpy as np

from benchmarks.abbaab_harness import (
    ABBAAB_ORDER,
    check_numerical_accuracy,
    format_result_markdown,
    run_paired_abbaab,
)
from benchmarks.roofline_h20 import GPU_SPECS, gemm_arithmetic_intensity, summarize_gemm_sweep


class TestRooflineH20(unittest.TestCase):
    def test_ridge_point_gap_h100_vs_h20(self) -> None:
        h20 = GPU_SPECS["H20-SXM-96GB"]
        h100 = GPU_SPECS["H100-SXM-80GB"]
        self.assertAlmostEqual(h20.ridge_fp16, 37.0, places=1)
        self.assertGreater(h100.ridge_fp16, 290.0)
        self.assertGreater(h20.hbm_bw_tb_s, h100.hbm_bw_tb_s)
        self.assertFalse(h20.native_fp4_tc)

    def test_regime_inversion_zone(self) -> None:
        rows = summarize_gemm_sweep([1, 64, 1024], n=14336, k=4096, weight_bytes=2.0)
        # M=1 is memory-bound on both; M=64 inverts (compute-bound on H20, memory-bound on H100)
        self.assertEqual(rows[0]["h20_regime"], "memory-bound")
        self.assertEqual(rows[0]["h100_regime"], "memory-bound")
        self.assertEqual(rows[1]["h20_regime"], "compute-bound")
        self.assertEqual(rows[1]["h100_regime"], "memory-bound")
        self.assertTrue(rows[1]["regime_inversion"])
        self.assertEqual(rows[2]["h20_regime"], "compute-bound")
        self.assertEqual(rows[2]["h100_regime"], "compute-bound")

    def test_gemm_ai_monotonic_in_m(self) -> None:
        ai_1 = gemm_arithmetic_intensity(1, 4096, 4096)
        ai_64 = gemm_arithmetic_intensity(64, 4096, 4096)
        ai_512 = gemm_arithmetic_intensity(512, 4096, 4096)
        self.assertLess(ai_1, ai_64)
        self.assertLess(ai_64, ai_512)


class TestABBAABHarness(unittest.TestCase):
    def test_symmetric_abbaab_execution_order(self) -> None:
        trace: list[str] = []

        def fn_a() -> None:
            trace.append("A")

        def fn_b() -> None:
            trace.append("B")

        res = run_paired_abbaab(
            "order_check",
            fn_a,
            fn_b,
            warmup=0,
            repeats_per_block=2,
            cycles=2,
            l2_flush_mb=0,
        )
        self.assertEqual(res.blocks_executed, ABBAAB_ORDER * 2)
        expected_trace = [tag for tag in (ABBAAB_ORDER * 2) for _ in range(2)]
        self.assertEqual(trace, expected_trace)
        self.assertEqual(len(res.baseline_samples_us), 12)
        self.assertEqual(len(res.candidate_samples_us), 12)
        self.assertIn("order_check", format_result_markdown(res))

    def test_accuracy_gate_passes_and_rejects_nan(self) -> None:
        ref = np.linspace(-2.0, 2.0, 1024, dtype=np.float32)
        good = ref + np.float32(1e-5)
        rep = check_numerical_accuracy(good, ref, min_cosine=0.99999, max_rel_l2=1e-4)
        self.assertTrue(rep.passed)
        self.assertGreater(rep.cosine_sim, 0.999999)

        bad = ref.copy()
        bad[0] = np.nan
        rep_bad = check_numerical_accuracy(bad, ref)
        self.assertFalse(rep_bad.passed)
        self.assertTrue(rep_bad.has_non_finite)


if __name__ == "__main__":
    unittest.main()
