#!/usr/bin/env python3
"""NVIDIA Hopper (H20 vs H100) Roofline calculator and LLM workload classifier.

Computes peak arithmetic intensity ridge points and classifies typical LLM
Prefill / Decode / MoE / Attention workloads across Hopper and Blackwell GPUs.

Example:
    python3 benchmarks/roofline_h20.py
    python3 benchmarks/roofline_h20.py --batch-sizes 1,4,16,64,256,1024 --hidden 4096 --inter 14336
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class GPUSpec:
    name: str
    arch: str
    fp16_tflops: float
    fp8_tflops: float
    hbm_bw_tb_s: float
    hbm_gb: int
    native_fp4_tc: bool

    @property
    def ridge_fp16(self) -> float:
        """FP16/BF16 arithmetic intensity ridge point in FLOP/Byte."""
        return self.fp16_tflops / self.hbm_bw_tb_s

    @property
    def ridge_fp8(self) -> float:
        """FP8 arithmetic intensity ridge point in FLOP/Byte."""
        return self.fp8_tflops / self.hbm_bw_tb_s

    def attainable_tflops(self, ai_flop_per_byte: float, *, fp8: bool = False) -> float:
        """Roofline ceiling at a given arithmetic intensity (FLOP/Byte)."""
        peak = self.fp8_tflops if fp8 else self.fp16_tflops
        return min(peak, ai_flop_per_byte * self.hbm_bw_tb_s)

    def regime(self, ai_flop_per_byte: float, *, fp8: bool = False) -> str:
        ridge = self.ridge_fp8 if fp8 else self.ridge_fp16
        return "compute-bound" if ai_flop_per_byte >= ridge else "memory-bound"


GPU_SPECS: dict[str, GPUSpec] = {
    "H20-SXM-96GB": GPUSpec(
        name="NVIDIA H20 SXM (96GB)",
        arch="SM90 (Hopper)",
        fp16_tflops=148.0,
        fp8_tflops=296.0,
        hbm_bw_tb_s=4.0,
        hbm_gb=96,
        native_fp4_tc=False,
    ),
    "H100-SXM-80GB": GPUSpec(
        name="NVIDIA H100 SXM (80GB)",
        arch="SM90 (Hopper)",
        fp16_tflops=989.0,
        fp8_tflops=1979.0,
        hbm_bw_tb_s=3.35,
        hbm_gb=80,
        native_fp4_tc=False,
    ),
    "H200-SXM-141GB": GPUSpec(
        name="NVIDIA H200 SXM (141GB)",
        arch="SM90 (Hopper)",
        fp16_tflops=989.0,
        fp8_tflops=1979.0,
        hbm_bw_tb_s=4.8,
        hbm_gb=141,
        native_fp4_tc=False,
    ),
    "B200-SXM-192GB": GPUSpec(
        name="NVIDIA B200 SXM (192GB)",
        arch="SM100 (Blackwell)",
        fp16_tflops=2250.0,
        fp8_tflops=4500.0,
        hbm_bw_tb_s=8.0,
        hbm_gb=192,
        native_fp4_tc=True,
    ),
}


def gemm_arithmetic_intensity(
    m: int,
    n: int,
    k: int,
    *,
    act_bytes: float = 2.0,
    weight_bytes: float = 2.0,
    out_bytes: float = 2.0,
) -> float:
    """Compute theoretical GEMM arithmetic intensity (FLOP/Byte) for (M, K) x (K, N)."""
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError("GEMM dimensions must be positive integers")
    flops = 2.0 * m * n * k
    bytes_moved = m * k * act_bytes + k * n * weight_bytes + m * n * out_bytes
    return flops / bytes_moved


def summarize_gemm_sweep(
    batch_sizes: Sequence[int],
    n: int,
    k: int,
    *,
    weight_bytes: float = 2.0,
    fp8: bool = False,
) -> list[dict[str, object]]:
    h20 = GPU_SPECS["H20-SXM-96GB"]
    h100 = GPU_SPECS["H100-SXM-80GB"]
    rows: list[dict[str, object]] = []
    for m in batch_sizes:
        ai = gemm_arithmetic_intensity(m, n, k, weight_bytes=weight_bytes)
        r_h20 = h20.regime(ai, fp8=fp8)
        r_h100 = h100.regime(ai, fp8=fp8)
        inversion = r_h20 != r_h100
        rows.append(
            {
                "tokens_m": m,
                "ai_flop_per_byte": ai,
                "h20_regime": r_h20,
                "h100_regime": r_h100,
                "regime_inversion": inversion,
                "h20_ceiling_tflops": h20.attainable_tflops(ai, fp8=fp8),
                "h100_ceiling_tflops": h100.attainable_tflops(ai, fp8=fp8),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="SM90 H20 vs H100 Roofline Analyzer")
    parser.add_argument("--batch-sizes", default="1,4,16,32,64,128,256,512,1024")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--inter", type=int, default=14336)
    parser.add_argument("--weight-bytes", type=float, default=2.0, help="2.0=BF16, 1.0=FP8, 0.5=W4A16")
    args = parser.parse_args()

    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]

    print("=== GPU Hardware Roofline Specs ===")
    print(f"{'GPU':26s} {'Arch':18s} {'FP16 TFLOPS':>11s} {'HBM TB/s':>9s} {'FP16 Ridge':>11s} {'FP4 TC':>7s}")
    for spec in GPU_SPECS.values():
        print(
            f"{spec.name:26s} {spec.arch:18s} {spec.fp16_tflops:11.1f} "
            f"{spec.hbm_bw_tb_s:9.2f} {spec.ridge_fp16:8.1f} F/B {'Yes' if spec.native_fp4_tc else 'No':>7s}"
        )

    print(
        f"\n=== GEMM Sweep (K={args.hidden}, N={args.inter}, weight_bytes={args.weight_bytes}) ==="
    )
    print(
        f"{'M':>6s} {'AI (F/B)':>10s} {'H20 Regime':>15s} {'H100 Regime':>15s} "
        f"{'Inversion?':>11s} {'H20 TFLOPS':>11s} {'H100 TFLOPS':>12s}"
    )
    for row in summarize_gemm_sweep(batch_sizes, args.inter, args.hidden, weight_bytes=args.weight_bytes):
        inv = "YES (!)" if row["regime_inversion"] else "-"
        print(
            f"{row['tokens_m']:6d} {row['ai_flop_per_byte']:10.2f} "
            f"{str(row['h20_regime']):>15s} {str(row['h100_regime']):>15s} "
            f"{inv:>11s} {row['h20_ceiling_tflops']:11.1f} {row['h100_ceiling_tflops']:12.1f}"
        )


if __name__ == "__main__":
    main()
