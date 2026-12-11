#!/usr/bin/env python3
"""Paired ABBAAB GPU/CPU microbenchmark harness with L2 flush, CUDA Graph capture,
and numerical accuracy gates.

Why ABBAAB instead of AAAA -> BBBB?
    Sequential A-then-B timing is easily biased by GPU boost-clock drift, thermal
    throttling, allocator warmup, and residual L2 cache lines. Symmetric ABBAAB
    interleaving pairs baseline (A) and candidate (B) across identical temporal
    windows and reports paired median speedup with bootstrap confidence intervals.

Works on CUDA GPUs when PyTorch + CUDA are available, and gracefully supports
CPU wall-clock timing for unit testing and CI verification.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

ABBAAB_ORDER: tuple[str, ...] = ("A", "B", "B", "A", "A", "B")


@dataclass(frozen=True)
class AccuracyReport:
    passed: bool
    max_abs_err: float
    rel_l2_err: float
    cosine_sim: float
    has_non_finite: bool


@dataclass(frozen=True)
class PairedBenchmarkResult:
    name: str
    mode: str
    l2_flushed: bool
    baseline_median_us: float
    candidate_median_us: float
    baseline_p90_us: float
    candidate_p90_us: float
    speedup_median: float
    speedup_ci95: tuple[float, float]
    blocks_executed: tuple[str, ...]
    baseline_samples_us: tuple[float, ...]
    candidate_samples_us: tuple[float, ...]


def check_numerical_accuracy(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    min_cosine: float = 0.9999,
    max_rel_l2: float = 1e-2,
    max_abs_tol: float | None = None,
) -> AccuracyReport:
    """Compare candidate output against an FP32/FP64 reference array."""
    cand = np.asarray(candidate, dtype=np.float64).ravel()
    ref = np.asarray(reference, dtype=np.float64).ravel()
    if cand.shape != ref.shape:
        raise ValueError(f"Shape mismatch: {cand.shape} vs {ref.shape}")

    has_non_finite = bool(not (np.all(np.isfinite(cand)) and np.all(np.isfinite(ref))))
    if has_non_finite:
        return AccuracyReport(
            passed=False,
            max_abs_err=float("inf"),
            rel_l2_err=float("inf"),
            cosine_sim=float("nan"),
            has_non_finite=True,
        )

    diff = cand - ref
    max_abs_err = float(np.max(np.abs(diff))) if diff.size else 0.0
    ref_norm = float(np.linalg.norm(ref))
    cand_norm = float(np.linalg.norm(cand))
    diff_norm = float(np.linalg.norm(diff))

    if ref_norm == 0.0 and cand_norm == 0.0:
        rel_l2_err = 0.0
        cosine_sim = 1.0
    else:
        rel_l2_err = diff_norm / max(ref_norm, 1e-12)
        denom = max(ref_norm * cand_norm, 1e-12)
        cosine_sim = float(np.dot(cand, ref) / denom)

    passed = (cosine_sim >= min_cosine) and (rel_l2_err <= max_rel_l2)
    if max_abs_tol is not None:
        passed = passed and (max_abs_err <= max_abs_tol)

    return AccuracyReport(
        passed=passed,
        max_abs_err=max_abs_err,
        rel_l2_err=rel_l2_err,
        cosine_sim=cosine_sim,
        has_non_finite=False,
    )


def _bootstrap_speedup_ci(
    a_us: Sequence[float],
    b_us: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr_a = np.asarray(a_us, dtype=np.float64)
    arr_b = np.asarray(b_us, dtype=np.float64)
    n_a, n_b = len(arr_a), len(arr_b)
    if n_a == 0 or n_b == 0:
        raise ValueError("Empty timing sample array")
    idx_a = rng.integers(0, n_a, size=(n_resamples, n_a))
    idx_b = rng.integers(0, n_b, size=(n_resamples, n_b))
    med_a = np.median(arr_a[idx_a], axis=1)
    med_b = np.median(arr_b[idx_b], axis=1)
    ratios = med_a / np.maximum(med_b, 1e-12)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return (float(lo), float(hi))


def _make_l2_flusher(l2_flush_mb: int) -> Callable[[], None]:
    """Allocate a scratch buffer larger than Hopper's 50 MiB L2 cache to evict stale lines."""
    if l2_flush_mb <= 0:
        return lambda: None
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            n_elems = (l2_flush_mb * 1024 * 1024) // 4
            buf = torch.empty(n_elems, dtype=torch.int32, device="cuda")

            def _flush_cuda() -> None:
                buf.zero_()

            return _flush_cuda
    except ImportError:
        pass

    return lambda: None


def _time_single_call_us(
    fn: Callable[[], object],
    *,
    use_cuda_events: bool,
    flush_l2: Callable[[], None],
) -> float:
    flush_l2()
    if use_cuda_events:
        import torch  # type: ignore

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end) * 1000.0)

    t0 = time.perf_counter_ns()
    fn()
    t1 = time.perf_counter_ns()
    return (t1 - t0) / 1000.0


def _capture_cuda_graph(
    fn: Callable[[], object],
    *,
    warmup: int = 5,
    replay_steps: int = 1,
) -> Callable[[], None]:
    import torch  # type: ignore

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(replay_steps):
            fn()
    torch.cuda.synchronize()
    return graph.replay


def run_paired_abbaab(
    name: str,
    baseline_fn: Callable[[], object],
    candidate_fn: Callable[[], object],
    *,
    warmup: int = 10,
    repeats_per_block: int = 15,
    cycles: int = 1,
    l2_flush_mb: int = 256,
    mode: str = "eager",
    graph_replay_steps: int = 1,
    bootstrap_seed: int = 42,
) -> PairedBenchmarkResult:
    """Execute a symmetric ABBAAB paired benchmark for baseline (A) vs candidate (B).

    Args:
        name: Human-readable workload label.
        baseline_fn: Zero-argument callable running the baseline implementation.
        candidate_fn: Zero-argument callable running the candidate implementation.
        warmup: Unmeasured warmup calls for each callable before timing starts.
        repeats_per_block: Timed iterations inside each A or B block.
        cycles: Number of full ABBAAB cycles (each cycle has 3 A blocks and 3 B blocks).
        l2_flush_mb: Scratch buffer size in MiB for L2 cache eviction (256 MiB > 50 MiB Hopper L2).
        mode: Either ``"eager"`` or ``"cudagraph"`` (CUDA GPU required for ``"cudagraph"``).
        graph_replay_steps: Number of kernel replays captured inside one CUDA Graph.
        bootstrap_seed: RNG seed for deterministic 95% confidence intervals.
    """
    if mode not in ("eager", "cudagraph"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if repeats_per_block <= 0 or cycles <= 0:
        raise ValueError("repeats_per_block and cycles must be positive")

    use_cuda = False
    try:
        import torch  # type: ignore

        use_cuda = bool(torch.cuda.is_available())
    except ImportError:
        use_cuda = False

    if mode == "cudagraph" and not use_cuda:
        raise RuntimeError("mode='cudagraph' requires PyTorch with an active CUDA GPU")

    run_a: Callable[[], object] = baseline_fn
    run_b: Callable[[], object] = candidate_fn
    divisor = 1.0

    if mode == "cudagraph":
        run_a = _capture_cuda_graph(baseline_fn, warmup=max(3, warmup), replay_steps=graph_replay_steps)
        run_b = _capture_cuda_graph(candidate_fn, warmup=max(3, warmup), replay_steps=graph_replay_steps)
        divisor = float(graph_replay_steps)
    else:
        for _ in range(warmup):
            baseline_fn()
            candidate_fn()
        if use_cuda:
            import torch  # type: ignore

            torch.cuda.synchronize()

    flush_l2 = _make_l2_flusher(l2_flush_mb if use_cuda else 0)
    a_samples: list[float] = []
    b_samples: list[float] = []
    executed_blocks: list[str] = []

    for _ in range(cycles):
        for tag in ABBAAB_ORDER:
            executed_blocks.append(tag)
            fn = run_a if tag == "A" else run_b
            bucket = a_samples if tag == "A" else b_samples
            for _ in range(repeats_per_block):
                elapsed_us = _time_single_call_us(
                    fn, use_cuda_events=use_cuda, flush_l2=flush_l2
                )
                bucket.append(elapsed_us / divisor)

    a_arr = np.asarray(a_samples, dtype=np.float64)
    b_arr = np.asarray(b_samples, dtype=np.float64)
    a_med = float(np.median(a_arr))
    b_med = float(np.median(b_arr))
    speedup = a_med / max(b_med, 1e-12)
    ci95 = _bootstrap_speedup_ci(a_samples, b_samples, seed=bootstrap_seed)

    return PairedBenchmarkResult(
        name=name,
        mode=mode,
        l2_flushed=bool(use_cuda and l2_flush_mb > 0),
        baseline_median_us=a_med,
        candidate_median_us=b_med,
        baseline_p90_us=float(np.percentile(a_arr, 90)),
        candidate_p90_us=float(np.percentile(b_arr, 90)),
        speedup_median=speedup,
        speedup_ci95=ci95,
        blocks_executed=tuple(executed_blocks),
        baseline_samples_us=tuple(a_samples),
        candidate_samples_us=tuple(b_samples),
    )


def format_result_markdown(result: PairedBenchmarkResult) -> str:
    lo, hi = result.speedup_ci95
    return (
        f"| {result.name} | {result.mode} | "
        f"{result.baseline_median_us:.2f} us (p90 {result.baseline_p90_us:.2f}) | "
        f"{result.candidate_median_us:.2f} us (p90 {result.candidate_p90_us:.2f}) | "
        f"**{result.speedup_median:.2f}x** (95% CI [{lo:.2f}x, {hi:.2f}x]) |"
    )


if __name__ == "__main__":
    # Lightweight CPU self-demo verifying ABBAAB ordering and vectorized speedup
    x = np.random.default_rng(0).standard_normal((256, 256), dtype=np.float32)

    def _baseline() -> np.ndarray:
        return np.ascontiguousarray(x.T) + np.float32(1.0)

    def _candidate() -> np.ndarray:
        return x.T + np.float32(1.0)

    acc = check_numerical_accuracy(_candidate(), _baseline(), max_abs_tol=0.0)
    res = run_paired_abbaab("Strided transpose add (CPU demo)", _baseline, _candidate, warmup=5, repeats_per_block=10)
    print(f"Accuracy passed: {acc.passed} (max_abs={acc.max_abs_err:.1e}, cos={acc.cosine_sim:.6f})")
    print("| Workload | Mode | Baseline | Candidate | Speedup |")
    print("| :--- | :--- | ---: | ---: | ---: |")
    print(format_result_markdown(res))
    assert math.isfinite(res.speedup_median)
