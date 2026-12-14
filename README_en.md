# SM90 H20 LLM Perf Cookbook

> Language: [简体中文](README.md) | **English**

Two-part practical performance analysis series for serving large language models on **NVIDIA H20 SXM (SM90, 96 GB HBM3, 4.0 TB/s, 148 TFLOPS BF16)**, covering empirical Roofline sweeps, microsecond benchmarking discipline, the merged SM90 MXFP4 MoE routing fix in SGLang ([`#54712`](https://github.com/sgl-project/sglang/pull/54712)), single-GPU multi-tier KV caching, and 3-node 24×H20 RoCE Prefill-Decode disaggregation benchmarks.

![BF16 rooflines for H20 and H100 alongside 14 single-H20 GEMM measurements](assets/figures/en/fig1_h100_vs_h20_roofline.svg)

---

## 1. H100 vs. H20 Hardware Comparison

Default tiling parameters, kernel dispatch thresholds, and quantization backend heuristics in mainstream inference stacks (`vLLM`, `SGLang`, `Triton`, `FlashInfer`, `DeepGEMM`) are tuned around **NVIDIA H100 SXM** or **Blackwell B200 (SM100)**. H20 shares Hopper's SM90 ISA with H100, yet its compute-to-bandwidth ratio sits in a completely different regime:

| Specification | NVIDIA H100 SXM | NVIDIA H20 SXM | Ratio (H20 / H100) |
| :--- | ---: | ---: | ---: |
| ISA & Native FP4 TC | SM90 · No | SM90 · No | Same |
| HBM3 Capacity | 80 GB | **96 GB** | 1.20× (+20%) |
| HBM3 Bandwidth | 3.35 TB/s | **4.00 TB/s** | 1.19× (+19%) |
| Dense BF16 Compute | 989 TFLOPS | **148 TFLOPS** | 0.15× (-85%) |
| BF16 Ridge Point | 295.2 FLOP/B | **37.0 FLOP/B** | 0.13× (-87%) |

---

## 2. Two-Part Technical Series (Bilingual)

| Part | English Version | 简体中文版 | Coverage & Hardware Data |
| :--- | :--- | :--- | :--- |
| **Part 1** | [Roofline Bounds, Benchmarking & MXFP4 MoE Routing](articles/en/01_h20_roofline_and_sm90_pitfalls.md) | [Roofline 特征、基准测试方法与 MXFP4 MoE 路由修复](articles/01_h20_roofline_and_sm90_pitfalls.md) | H100 vs H20 Roofline, **14-point H20 BF16 GEMM sweep & L2 flush controls**, paired ABBAAB protocol, merged [`SGLang #54712`](https://github.com/sgl-project/sglang/pull/54712) deep dive (Figs. 1–3) |
| **Part 2** | [Multi-Tier KV Cache, 24-GPU PD Disaggregation & Co-Design](articles/en/02_h20_kv_cache_pd_disagg_and_vlm.md) | [多级 KV Cache、跨机 24 卡 PD 分离实测与系统协同](articles/02_h20_kv_cache_pd_disagg_and_vlm.md) | **Single-H20 multi-tier KV Cache** (TTFT p50 `−68.0% / −78.8%`, TPOT p95 `−82.7% / −83.8%`), **3-node `24×H20` (RoCE) & `3×H20` PD disaggregation sweeps (31,200 requests)**, `page_size=16/64` alignment, Host RSS & VLM co-design (Figs. 4–6) |

---

## 3. Repository Layout

```text
sm90-h20-llm-perf-cookbook/
├── README.md                              # Chinese homepage
├── README_en.md                           # English homepage
├── articles/
│   ├── 01_h20_roofline_and_sm90_pitfalls.md
│   ├── 02_h20_kv_cache_pd_disagg_and_vlm.md
│   └── en/
│       ├── 01_h20_roofline_and_sm90_pitfalls.md
│       └── 02_h20_kv_cache_pd_disagg_and_vlm.md
├── assets/figures/                        # Chinese vector figures (SVG)
│   └── en/                                # English vector figures (SVG)
├── data/
│   └── h20_benchmark_results.json         # Sanitized raw H20 runs (Exp A 3/24-GPU PD + Exp B KV + Exp C Roofline)
└── LICENSE
```

## License

MIT License
