# LLM Inference Performance on NVIDIA H20 (SM90) — Part 1: Roofline Bounds, Benchmarking & MXFP4 MoE Routing

> Language: [简体中文](../01_h20_roofline_and_sm90_pitfalls.md) | **English**

Part 1 of the *NVIDIA H20 (SM90) LLM Inference Performance Analysis* series. Companion Roofline calculators, paired benchmarking harnesses, and raw sanitized hardware measurements live in [sm90-h20-llm-perf-cookbook](../../README_en.md).

---

## 1. Why H100 Defaults Break Down on H20

Read through the dispatch code of `vLLM`, `SGLang`, `FlashInfer`, `Triton`, or `DeepGEMM` and one pattern stands out immediately: nearly all Hopper (SM90) tiling schedules, kernel thresholds, and quantization routing heuristics assume an **NVIDIA H100 SXM (80 GB)**, while newer FP4 paths assume **Blackwell B200 (SM100)** native FP4 Tensor Cores.

In large-scale Chinese production clusters, however, **NVIDIA H20 SXM (96 GB)** is frequently the primary serving GPU. H20 exposes the exact same SM90 ISA features as H100 (`WGMMA`, `TMA`, `Thread Block Cluster`), yet its compute-to-bandwidth ratio differs by almost an order of magnitude: HBM capacity and memory bandwidth are higher than H100, while dense BF16/FP8 Tensor Core throughput is only 15% of H100.

Running unmodified defaults on H20 triggers two recurring failure modes:

- **Mismatched quantization backends**: Dispatchers that only inspect model quantization format (`MXFP4`) or check `sm >= 90` route MoE layers into backends designed for native FP4 or large-batch GEMM throughput, leaving small-batch decode slower than memory-oriented W4A16 kernels.
- **Compressed compute-bound threshold**: Medium batches (`M = 64–256`) that remain solidly memory-bound on H100 already saturate compute on H20. Conversely, inside the `M ≤ 32` decode window, the core GEMM finishes so quickly that a stray `.contiguous()` call or a few microseconds of metadata kernel launches suddenly account for a large share of step latency.

This article establishes the empirical hardware bounds of H20 using both analytical Roofline curves and a 14-point single-H20 BF16 GEMM sweep, documents the microsecond-level benchmarking protocol used across all three parts, and walks through [`sgl-project/sglang#54712`](https://github.com/sgl-project/sglang/pull/54712) (merged into `main`), which fixes SM90 MXFP4 MoE routing and uneven `TP=4` sharding validation.

---

## 2. H20 vs. H100 Roofline & 14-Point Single-H20 GEMM Sweep

### 2.1 The Hardware Ratio Gap

In the Roofline model, the crossover from memory-bound to compute-bound execution occurs at the hardware arithmetic-intensity ridge point:

$$I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{HBM}}} \quad (\text{FLOP/Byte})$$

Table 1 summarizes representative Hopper and Blackwell SXM specifications (reproducible via [`benchmarks/roofline_h20.py`](../../benchmarks/roofline_h20.py)):

| GPU Model | Architecture | Native FP4 TC | HBM Capacity | HBM Bandwidth | Dense BF16 | Dense FP8 | BF16 Ridge Point |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA H100 SXM | SM90 (Hopper) | No | 80 GB | 3.35 TB/s | 989 TFLOPS | 1979 TFLOPS | 295.2 FLOP/B |
| NVIDIA H20 SXM | SM90 (Hopper) | No | **96 GB** | **4.00 TB/s** | 148 TFLOPS | 296 TFLOPS | **37.0 FLOP/B** |
| NVIDIA H200 SXM | SM90 (Hopper) | No | 141 GB | 4.80 TB/s | 989 TFLOPS | 1979 TFLOPS | 206.0 FLOP/B |
| NVIDIA B200 SXM | SM100 (Blackwell) | Yes | 192 GB | 8.00 TB/s | 2250 TFLOPS | 4500 TFLOPS | 281.2 FLOP/B |

Taking elementwise H20/H100 ratios gives the core trade-off in one line: `1.20×` HBM capacity, `1.19×` HBM bandwidth, `0.15×` BF16/FP8 compute, and a BF16 ridge point drop from `295.2 FLOP/B` down to `37.0 FLOP/B` (`0.13×`).

![BF16 rooflines for H20 and H100. The empirical H20 ridge is about 47.1 FLOP/B, between batch sizes 32 and 64.](../../assets/figures/en/fig1_h100_vs_h20_roofline.svg)

*Figure 1. In the shaded interval, the model predicts compute-bound execution on H20 and bandwidth-bound execution on H100. Circles show 12 GEMM measurements after L2 eviction. The two comparisons below the plots include the runs without eviction.*

### 2.2 Empirical Single-H20 BF16 GEMM Measurements (`K=4096, N=14336`)

Datasheet peaks hide real achieved bandwidth efficiency and the actual empirical knee. To pin down both, we swept a standard 7B–8B FFN projection shape $(M, 4096) \times (4096, 14336)$ in BF16 (weight matrix footprint `112 MiB`) on a single NVIDIA H20 (CUDA 13.0, PyTorch 2.9.1+cu130).

For a BF16 $(M, K) \times (K, N)$ GEMM, total floating-point operations are $2MNK$ and minimum traffic reading $A, B$ and writing $C$ once is $2(MK + KN + MN)$ bytes, yielding arithmetic intensity:

$$I_{\text{GEMM}}(M, N, K) = \frac{MNK}{MK + KN + MN}$$

CUDA Events bracket exactly one captured CUDA Graph replay of `torch.matmul` (96 samples per point). On L2-flushed rows, each replay is preceded by sweeping a `256 MiB` eviction buffer excluded from kernel timing. Raw samples are archived under `experiments.C` in [`benchmarks/data/h20_part3_results.json`](../../benchmarks/data/h20_part3_results.json):

| Batch `M` | Arithmetic Intensity (FLOP/B) | L2 Flush | H20 p50 / p95 (μs) | Effective TFLOPS | Effective I/O (GB/s) | H20 Regime | H100 Theoretical |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | 1.00 | 256 MiB | 40.94 / 43.15 | 2.87 | **2,869.2** | Memory-bound | Memory-bound |
| 2 | 2.00 | 256 MiB | 41.07 / 43.42 | 5.72 | **2,861.2** | Memory-bound | Memory-bound |
| 4 | 3.99 | 256 MiB | 41.22 / 43.04 | 11.40 | **2,853.0** | Memory-bound | Memory-bound |
| 8 | 7.98 | 256 MiB | 41.39 / 44.82 | 22.70 | **2,844.4** | Memory-bound | Memory-bound |
| 16 | 15.92 | 256 MiB | 42.26 / 45.90 | 44.47 | **2,793.2** | Memory-bound | Memory-bound |
| 16 (no flush) | 15.92 | 0 MiB | 39.73 / 41.83 | 47.30 | 2,971.0 | Memory-bound | Memory-bound |
| 32 | 31.68 | 256 MiB | 43.38 / 47.66 | 86.64 | **2,734.7** | Knee edge | Memory-bound |
| 64 | 62.74 | 256 MiB | 64.08 / 65.06 | **117.29** | 1,869.5 | **Compute-bound** | Memory-bound |
| 64 (no flush) | 62.74 | 0 MiB | 64.19 / 64.78 | 117.09 | 1,866.3 | **Compute-bound** | Memory-bound |
| 128 | 123.06 | 256 MiB | 120.19 / 121.28 | **125.07** | 1,016.4 | **Compute-bound** | Memory-bound |
| 256 | 236.96 | 256 MiB | 232.69 / 233.63 | **129.21** | 545.3 | **Compute-bound** | Memory-bound |
| 512 | 441.11 | 256 MiB | 456.85 / 457.91 | **131.62** | 298.4 | Compute-bound | Compute-bound |
| 1024 | 774.92 | 256 MiB | 897.54 / 898.98 | **133.99** | 172.9 | Compute-bound | Compute-bound |
| 2048 | 1246.61 | 256 MiB | 1778.58 / 1784.18 | **135.23** | 108.5 | Compute-bound | Compute-bound |

Four concrete engineering boundaries fall straight out of Figure 1 and this table:

1. **Empirical effective bandwidth is `~2.87 TB/s` (72% of peak), empirical BF16 compute ceiling is `135.23 TFLOPS` (91.4% of peak), and the actual ridge sits around `47.1 FLOP/B`.**
   Latency makes the knee unmistakable: from `M = 1` through `M = 32`, p50 stays nearly flat at `40.94–43.38 μs` because time is spent streaming the `112 MiB` weight tensor from HBM ($112\text{ MiB} / 2.87\text{ TB/s} \approx 40.9\ \mu\text{s}$). Doubling `M` from `32` to `64` jumps latency by `+47.7%` to `64.08 μs` (`117.29 TFLOPS`), after which every doubling of `M` scales runtime almost strictly `2×` (`64 → 120 → 233 → 457 → 898 → 1779 μs`).
2. **`M ∈ [64, 256]` is the sharpest divergence zone between H20 and H100.**
   At `M = 128` (`123.1 FLOP/B`), an H100 still sits more than `2×` below its `295 FLOP/B` ridge and remains bandwidth-bound; an H20 is already burning `125 TFLOPS` (92% of its empirical compute ceiling). In colocated serving, this explains why even moderately sized Chunked Prefill slices monopolize H20 Tensor Cores and stall concurrent decode steps (Part 3 documents a ~6× TPOT spike in raw per-wave traces).
3. **Microsecond auxiliary overheads matter disproportionately at `M ≤ 32`.**
   When a large dense FFN projection takes `41–42 μs`, smaller ops—linear attention decode, MoE metadata prep, quantization packing, or top-1 logprob reduction—run in `2–35 μs`. One accidental `.contiguous()`, `torch.zeros()`, or multi-kernel launch chain easily doubles latency.
4. **SM90 has no hardware shortcut for MXFP4.**
   4-bit weights cut weight traffic `4×` relative to BF16, but without Blackwell's native FP4 Tensor Cores, SM90 kernels must dequantize into BF16/FP16 in registers or shared memory before MMA. Dequantization instruction layout, Split-K reduction, and sharding alignment therefore dominate low-batch SM90 efficiency.

---

## 3. Microsecond Benchmarking & Numerical Verification Protocol

At microsecond scale, sloppy timing produces larger artifacts than real optimizations. After chasing thermal drift and warm-L2 mirages on H20, we locked every microbenchmark in [`benchmarks/abbaab_harness.py`](../../benchmarks/abbaab_harness.py) to four rules—pre-timing validation, 256 MiB L2 eviction, symmetric interleaved `ABBAAB` runs, and dual Eager / CUDA Graph reporting (Figure 2).

![Timing short GPU kernels: output validation, 256 MiB L2 cache control, interleaved ABBAAB runs, and Eager / CUDA Graph reporting](../../assets/figures/en/fig2_abbaab_methodology.svg)

### 3.1 Regime-Dependent L2 Cache Distortion

Hopper GPUs carry a `50 MiB` L2 cache. The two unflushed rows in Table 2 provide direct proof of how L2 residency distorts timing depending on the operating regime:
- At `M = 16` (memory-bound, `15.92 FLOP/B`), even though the `112 MiB` weight matrix exceeds the 50 MiB L2, partial cache residency lowers unflushed p50 to `39.73 μs`; adding a `256 MiB` L2 flush restores true HBM latency to **`42.26 μs` (+6.36%)**, pulling apparent bandwidth back from `2.97` to `2.79 TB/s`.
- At `M = 64` (compute-bound, `62.74 FLOP/B`), flushed vs. unflushed p50 is `64.08` vs. `64.19 μs` (**< 0.2%** delta) because Tensor Core execution hides partial L2 hits.
- For smaller tensors under 50 MiB, skipping L2 eviction becomes wildly misleading: in Part 2 (`FlagGems #11108`, `16 MB` BF16 tensor), skipping L2 flush inflates apparent speedup to `7.91×`, while a `256 MiB` flush brings it down to the true HBM-level **`3.41×`**.

Every GPU microbenchmark in this series sweeps a `256 MiB` eviction buffer (>5× Hopper L2 capacity) prior to timed execution.

### 3.2 Paired `ABBAAB`, Dual Execution Modes & Pre-Timing Accuracy Gates

Running `AAAA -> BBBB` sequentially conflates real speedups with boost-clock throttling, thermal drift, and allocator warmup. Executing symmetric interleaved blocks **`A → B → B → A → A → B`** cancels linear drift across paired blocks; reporting `median`, `p90`, and 95% bootstrap confidence intervals keeps claims honest.

Three non-negotiable rules apply across all benchmarks:
1. **Numerical gate before timing**: Compare against FP32/FP64 references or exact baselines (`torch.equal` for bitwise-preserving changes; `cosine_sim ≥ 0.9999` and `rel_l2_err` for reordered/dequantized ops) across unaligned tail shapes (`M=17, 33, 129`), strided views, and empty batches.
2. **Report both Eager and CUDA Graph Replay**: Eager timing includes `20–35 μs` of Python/host dispatch overhead that masks tiny GPU kernel wins, while CUDA Graph alone hides C++ host dispatch overhead (such as `DeepGEMM #560` in Part 2).
3. **Include non-fast-path negative controls**: Always measure shapes that bypass the fast path (large batch, contiguous inputs, `k > 1`) to verify strict `1.00×` non-regression.

Minimal usage:

```python
from benchmarks.abbaab_harness import (
    check_numerical_accuracy,
    format_result_markdown,
    run_paired_abbaab,
)

acc = check_numerical_accuracy(cand_out, ref_out, min_cosine=0.9999, max_rel_l2=1e-2)
assert acc.passed, f"Accuracy gate failed: {acc}"

res = run_paired_abbaab(
    name="sm90_decode_kernel",
    baseline_fn=run_baseline,
    candidate_fn=run_candidate,
    warmup=10,
    repeats_per_block=15,
    l2_flush_mb=256,
    mode="cudagraph",
)
print(format_result_markdown(res))
```

---

## 4. Case Study: SGLang PR #54712 (SM90 MXFP4 MoE Routing & Uneven TP=4 Alignment)

> Upstream PR: [`sgl-project/sglang#54712`](https://github.com/sgl-project/sglang/pull/54712) (fixes Issue [`#54537`](https://github.com/sgl-project/sglang/issues/54537), **Merged into `main`**)

### 4.1 Two Coupled Issues on 4×H20 (`gpt-oss-120b`, `TP=4`)

Deploying MXFP4-quantized `gpt-oss-120b` / `gpt-oss-20b` (`E=128, top_k=4, H=2880, intermediate_size=2880, group_size=32`) on 4×NVIDIA H20 (`TP=4`) surfaced two linked issues:

First, SGLang's `_gpt_oss_overrides` defaulted `moe_runner_backend == "auto"` unconditionally to `flashinfer_mxfp4`. That makes sense on SM100/SM120 with native FP4 Tensor Cores, but on SM90 (H20 / H100) `flashinfer_mxfp4` falls back to a `cutlass_sm90` W4A16 grouped GEMM whose small-batch decode latency trails the memory-optimized `marlin` backend.

Second, attempting to override manually with `--moe-runner-backend marlin` crashed during model startup inside `check_moe_marlin_supports_layer` (Issue `#54537`). The validator checked whether the nominal equal split `intermediate_size_per_partition = 2880 // 4 = 720` was divisible by `group_size = 32`. Because `720 % 32 = 16 ≠ 0`, startup aborted.

### 4.2 Root Cause & Minimal Two-Point Fix

Inspecting the MXFP4 tensor-parallel weight loader shows why `720` was the wrong number to validate. To avoid splitting 32-channel quantization scale blocks across ranks, the loader uses **whole-block uneven sharding**:
- Ranks 0, 1, and 2 each load `736` channels (`23 × 32`);
- Rank 3 loads `672` channels (`21 × 32`);
- Total width is `736 × 3 + 672 = 2880`, and every rank stores its actual loaded width in `layer.loaded_intermediate_size`, which is strictly divisible by `32`.

The figure below contrasts an equal-width split (which cuts across a 32-channel scale group) against whole-group sharding (`736 / 736 / 736 / 672`). The fix itself touches only two places while preserving explicit CLI overrides:

![Sharding quantized weights on Hopper: equal-width split (720) bisects a 32-channel quantization group, whereas whole-group split (736/736/736/672) keeps every rank aligned](../../assets/figures/en/concept_hopper_whole_block_sharding.svg)

```python
# 1. python/sglang/srt/layers/quantization/marlin_utils.py
# Validate group_size divisibility against actual per-rank loaded width
intermediate_size_per_partition = getattr(
    layer, "loaded_intermediate_size", layer.intermediate_size_per_partition
)

# 2. python/sglang/srt/arg_groups/model_overrides/gpt_oss.py
# Route auto mode on SM90 to marlin; keep flashinfer_mxfp4 on SM100/SM120
if server_args.moe_runner_backend == "auto":
    if is_sm90_supported() and not is_sm100_supported():
        server_args.moe_runner_backend = "marlin"
    else:
        server_args.moe_runner_backend = "flashinfer_mxfp4"
```

### 4.3 4×H20 (`TP=4`) Measurements & Crossover Boundary

On 4×NVIDIA H20 (`SM90, TP=4`, BF16 activations, E8M0 MXFP4 weights, SwiGLU bias/clamp), single-layer sweeps of `gpt-oss-120b` (`warmup=10`, CUDA Graph `repeats=50`, Eager `repeats=40`) verified numerical accuracy against an FP32/BF16 dequantized reference: `marlin` achieves cosine similarity **`0.999990`** (`rel_l2_err = 0.0049 @ M=1`, `0.0045 @ M=64`, zero `NaN`/`Inf`), matching `flashinfer_mxfp4` (`0.999993`).

Table 3 reports layer latency for both backends. Figure 3(a) shows the speedup for the full layer including AllReduce, and Figure 3(b) isolates the MoE kernel.

| Tokens `M` | Mode | `flashinfer_mxfp4` TP4+AR (ms) | `marlin` TP4+AR (ms) | TP4+AR Speedup | MoE Kernel Only |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | CUDA Graph | 0.0742 (p90 0.0751) | **0.0597** (p90 0.0605) | **1.24×** | **1.43×** |
| 2 | CUDA Graph | 0.0912 (p90 0.0924) | **0.0712** (p90 0.0721) | **1.28×** | **1.47×** |
| 4 | CUDA Graph | 0.1253 (p90 0.1297) | **0.0987** (p90 0.0999) | **1.27×** | **1.41×** |
| 32 | CUDA Graph | 0.3490 (p90 0.3505) | **0.3232** (p90 0.3290) | **1.08×** | **1.34×** |
| 64 | CUDA Graph | 0.4479 (p90 0.4500) | **0.3945** (p90 0.3981) | **1.14×** | **1.36×** |
| 128 | CUDA Graph | 0.5196 (p90 0.5207) | **0.4573** (p90 0.4643) | **1.14×** | **1.31×** |
| 512 | Eager | **0.9397** (p90 0.9501) | 1.0920 (p90 1.1186) | 0.86× | 0.85× |
| 1024 | Eager | **1.4052** (p90 1.5086) | 1.4667 (p90 1.4843) | 0.96× | 0.96× |

![Marlin speedup over flashinfer_mxfp4 on four H20s. All six CUDA Graph decode measurements exceed 1×, while both eager prefill measurements fall below 1×.](../../assets/figures/en/fig3_sglang_54712_marlin_sm90.svg)

*Figure 3. MXFP4 MoE in gpt-oss-120b on four H20s with TP = 4. The left panel includes AllReduce. The right panel isolates the kernel.*

The crossover lines up directly with Section 2's Roofline bounds:
- **`M ≤ 128` (decode regime)**: Across 128 experts with `top_k=4`, even `M = 128` routes an average of only `4` tokens per expert—far below H20's `~47 FLOP/B` empirical ridge. Execution is weight-load and dequantization bound, where Marlin's register-level dequantization and Split-K schedule deliver **1.31×–1.47×** pure kernel speedup and **1.08×–1.28×** end-to-end single-layer speedup including TP4 AllReduce.
- **`M ≥ 512` (heavy prefill regime)**: Active tokens per expert push arithmetic intensity past the ridge into compute-bound territory, where CUTLASS SM90's large-tile WGMMA pipeline pulls ahead by `4%–14%`.
- **Deployment takeaway**: Leave `auto` enabled on colocated and PD-disaggregated **decode** instances (`marlin` on SM90), and pass `--moe-runner-backend flashinfer_mxfp4` explicitly on dedicated **prefill-only** instances.

---

## 5. Summary & Next

With H20's empirical coordinate system established (`~2.87 TB/s` effective HBM bandwidth, `~135 TFLOPS` BF16 ceiling, `~47 FLOP/B` empirical ridge between `M=32` and `M=64`, and no native FP4 Tensor Cores), Part 2 zooms into the `M ≤ 32` decode hot path across `vLLM`, `Triton`, `SGLang`, `FlashInfer`, `DeepGEMM`, and `FlagGems` to dissect eight concrete PRs that remove hidden copies, redundant zero-initializations, small-kernel launch chains, and eager host-dispatch bloat.

Continue reading:
- Part 2: [Decode Hot-Path Zero-Copy, Fusion & Specialization](02_h20_decode_zero_copy_and_fusion.md)
- Part 3: [Multi-Tier KV Cache, PD Sizing & System Co-Design](03_h20_kv_cache_pd_disagg_and_vlm.md)
