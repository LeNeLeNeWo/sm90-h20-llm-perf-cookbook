# SM90 H20 LLM Perf Cookbook

> Language: [简体中文](README.md) | **English**

Practical performance analysis notes, hardware-verified benchmarks, Roofline & paired `ABBAAB` scripts, and upstream PR case studies for serving large language models on **NVIDIA H20 SXM (SM90, 96 GB HBM3, 4.0 TB/s, 148 TFLOPS BF16)**.

![NVIDIA H20 Measured Summary: 9 Upstream PR Speedups](assets/figures/en/fig7_h20_cookbook_overview_summary.svg)

---

## 1. Hardware Comparison & Single-H20 Empirical Highlights

Default tiling parameters, kernel dispatch thresholds, and quantization backend heuristics in mainstream inference stacks (`vLLM`, `SGLang`, `Triton`, `FlashInfer`, `DeepGEMM`) are tuned around **NVIDIA H100 SXM** or **Blackwell B200 (SM100)**. H20 shares Hopper's SM90 ISA with H100, yet its compute-to-bandwidth ratio sits in a completely different regime:

| Specification | NVIDIA H100 SXM | NVIDIA H20 SXM | Ratio (H20 / H100) | Single-H20 Empirical Verification ([raw JSON](benchmarks/data/h20_part3_results.json)) |
| :--- | ---: | ---: | ---: | :--- |
| ISA & Native FP4 TC | SM90 · No | SM90 · No | Same | MXFP4 dequantizes to W4A16; SM90 `marlin` beats CUTLASS by `1.24×–1.28×` on decode |
| HBM3 Capacity | 80 GB | **96 GB** | 1.20× (+20%) | Working sets exceeding GPU KV capacity trigger LRU thrashing; 8 GiB Host DRAM cuts 4K/8K TTFT p50 by **68.0% / 78.8%** |
| HBM3 Bandwidth | 3.35 TB/s | **4.00 TB/s** | 1.19× (+19%) | L2-flushed BF16 GEMM (`M=1–16`) sustains **`2.79–2.87 TB/s`** effective I/O (72% peak) |
| Dense BF16 Compute | 989 TFLOPS | **148 TFLOPS** | 0.15× (-85%) | BF16 GEMM (`M=2048`) reaches **`135.23 TFLOPS`** (91.4% peak) |
| BF16 Ridge Point | 295.2 FLOP/B | **37.0 FLOP/B** | 0.13× (-87%) | Empirical ridge lands at **`~47.1 FLOP/B`** (`M=32 → 64`); concurrent long prefill degrades colocated TPOT by ~6× |

---

## 2. Three-Part Technical Series (Bilingual · Complete)

| Part | English Version | 简体中文版 | Coverage & Hardware Data |
| :--- | :--- | :--- | :--- |
| **Part 1** | [Roofline Bounds, Benchmarking & MXFP4 MoE Routing](articles/en/01_h20_roofline_and_sm90_pitfalls.md) | [Roofline 特征、基准测试方法与 MXFP4 MoE 路由修复](articles/01_h20_roofline_and_sm90_pitfalls.md) | H100 vs H20 Roofline, **14-point H20 BF16 GEMM sweep & L2 flush controls**, paired ABBAAB protocol, merged [`SGLang #54712`](https://github.com/sgl-project/sglang/pull/54712) deep dive (Figs. 1–3) |
| **Part 2** | [Decode Hot-Path Zero-Copy, Fusion & Specialization](articles/en/02_h20_decode_zero_copy_and_fusion.md) | [Decode 热路径的拷贝消除、调度融合与算子特化](articles/02_h20_decode_zero_copy_and_fusion.md) | Four classes of decode overhead outside core GEMM, 8 upstream PR code diffs & H20 benchmarks, profiling checklist (Figs. 4–7) |
| **Part 3** | [Multi-Tier KV Cache, 24-GPU PD Disaggregation & Co-Design](articles/en/03_h20_kv_cache_pd_disagg_and_vlm.md) | [多级 KV Cache、跨机 24 卡 PD 分离实测与系统协同](articles/03_h20_kv_cache_pd_disagg_and_vlm.md) | **Single-H20 multi-tier KV Cache** (TTFT p50 `−68.0% / −78.8%`, TPOT p95 `−82.7% / −83.8%`), **3-node `24×H20` (RoCE) & `3×H20` PD disaggregation sweeps (31,200 requests)**, `page_size=16/64` alignment, Host RSS & `veRL #8954` (Figs. 8–10) |

---

## 3. Upstream PR Index

All 10 public PRs referenced across the series (status tracked against upstream repositories):

| Repository | PR | Category | Verified NVIDIA H20 Result | Numerical / Test Gate | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sgl-project/sglang` | [#54712](https://github.com/sgl-project/sglang/pull/54712) | SM90 routing + uneven TP4 sharding | 1.24×–1.28× TP4+AR (Kernel 1.41×–1.47×) | `cos = 0.999990`, 0 NaN | **Merged to `main`** |
| `vllm-project/vllm` | [#72208](https://github.com/vllm-project/vllm/pull/72208) | Zero-copy (Bailing linear decode strides) | 1.47×–1.97× (CUDA Graph / Eager) | Bitwise exact | Open / In Review |
| `vllm-project/vllm` | [#73278](https://github.com/vllm-project/vllm/pull/73278) | Zero-init removal (AWQ Split-K `empty`) | 1.06×–1.15× (CUDA Graph / Eager) | Bitwise + NaN-poisoned test | Open / In Review |
| `triton-lang/triton` | [#13196](https://github.com/triton-lang/triton/pull/13196) | Zero-copy (3D MoE MXFP quantization) | 1.99×–2.49× (CUDA Graph) | Exact values & scales | Open / In Review |
| `triton-lang/triton` | [#13143](https://github.com/triton-lang/triton/pull/13143) | Single-kernel fusion (MoE ragged metadata) | 1.83×–2.03× (CUDA Graph) | Bitwise exact (26 tests) | Open / In Review |
| `sgl-project/sglang` | [#55711](https://github.com/sgl-project/sglang/pull/55711) | Compile-time specialization (Top-1 logprob) | 1.42×–1.82× (`k=2` control 1.00×) | Bitwise + FP64 reference | Open / In Review |
| `flashinfer-ai/flashinfer` | [#10444](https://github.com/flashinfer-ai/flashinfer/pull/10444) | Single-block `BlockScan` (`segment_packbits`) | 2.18×–2.35× (FA2 `plan+run` 1.33×) | Bitwise exact | Open / In Review |
| `deepseek-ai/DeepGEMM` | [#560](https://github.com/deepseek-ai/DeepGEMM/pull/560) | Dispatch pruning (SM90 eager layouts) | 1.12×–1.31× (`M=4096` control 1.00×) | Identical kernel & outputs | Open / In Review |
| `flagos-ai/FlagGems` | [#11108](https://github.com/flagos-ai/FlagGems/pull/11108) | Zero-copy (2D row-padded ReGLU) | 1.38×–3.41× (Graph + L2 Flush) | `max_abs_diff = 0.0` | Open / In Review |
| `verl-project/verl` | [#8954](https://github.com/verl-project/verl/pull/8954) | Async RL observability (rollout staleness) | Surfaces rollout lag & silent PPO clipping | Unit & regression tests pass | Open / In Review |

---

## 4. Reproduction Tools & Layout

```bash
# 1. Compute H20 vs H100 Roofline ridge points and BF16 GEMM sweep
python3 benchmarks/roofline_h20.py --batch-sizes 1,4,16,32,64,128,256,512,1024

# 2. Run the paired ABBAAB & accuracy gate demo (auto-falls back to CPU if no GPU)
python3 benchmarks/abbaab_harness.py

# 3. Run unit tests
python3 -m unittest discover -s benchmarks -p "test_*.py" -v

# 4. Export both language editions as native SVGs and PNG previews.
python3 -m pip install numpy matplotlib resvg-py
python3 scripts/generate_figures.py
python3 scripts/generate_figures_en.py
```

Each edition uses ten numbered figures and three supplementary diagrams. The articles link to self-contained SVGs with outlined lettering. The script reads the original vector artwork from `assets/figure-art/*.svg` and `assets/figures/**/concept_*.svg`. The PNGs are previews. To regenerate the Chinese plots, use a CJK font such as Hiragino Sans GB or Noto Sans CJK SC.

```text
sm90-h20-llm-perf-cookbook/
├── README.md                              # Chinese homepage
├── README_en.md                           # English homepage
├── articles/
│   ├── 01_h20_roofline_and_sm90_pitfalls.md
│   ├── 02_h20_decode_zero_copy_and_fusion.md
│   ├── 03_h20_kv_cache_pd_disagg_and_vlm.md
│   └── en/
│       ├── 01_h20_roofline_and_sm90_pitfalls.md
│       ├── 02_h20_decode_zero_copy_and_fusion.md
│       └── 03_h20_kv_cache_pd_disagg_and_vlm.md
├── assets/figure-art/                     # Vector artwork for the nine data figures
├── assets/figures/                        # Chinese figures fig1–fig10 (PNG + SVG)
│   └── en/                                # English figures fig1–fig10 (PNG + SVG)
├── benchmarks/
│   ├── data/h20_part3_results.json        # Sanitized raw H20 runs (Exp A 3/24-GPU PD + Exp B KV + Exp C Roofline)
│   ├── roofline_h20.py
│   ├── abbaab_harness.py
│   └── test_benchmarks.py
├── scripts/
│   ├── generate_figures.py
│   └── generate_figures_en.py
└── LICENSE
```

## License

MIT License
