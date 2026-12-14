# SM90 H20 LLM Perf Cookbook

> Language: **简体中文** | [English](README_en.md)

面向 **NVIDIA H20 SXM（SM90, 96 GB HBM3, 4.0 TB/s, 148 TFLOPS BF16）** 的大模型推理性能分析报告（上、下两篇），涵盖 Roofline 单卡实测、微秒级测速规范、已合入 SGLang 主干的 SM90 MXFP4 MoE 路由修复（[`#54712`](https://github.com/sgl-project/sglang/pull/54712)），以及单卡多级 KV Cache 与跨三机 24 卡 RoCE PD 分离压测分析。

![NVIDIA H20 与 H100 的 BF16 Roofline 及单卡 H20 真机 14 组 GEMM 实测](assets/figures/fig1_h100_vs_h20_roofline.svg)

---

## 1. H100 与 H20 硬件参数对比

主流开源推理引擎（`vLLM`、`SGLang`、`Triton`、`FlashInfer`、`DeepGEMM`）的默认分块、后端路由与调度阈值，大多围绕 **H100 SXM** 或 **Blackwell B200（SM100）** 的硬件配比设定。H20 与 H100 同属 Hopper（SM90），但关键硬件参数剪刀差显著：

| 硬件维度 | NVIDIA H100 SXM | NVIDIA H20 SXM | 比值（H20 / H100） |
| :--- | ---: | ---: | ---: |
| 架构与原生 FP4 TC | SM90 · 否 | SM90 · 否 | 一致 |
| HBM3 容量 | 80 GB | **96 GB** | 1.20× (+20%) |
| HBM3 带宽 | 3.35 TB/s | **4.00 TB/s** | 1.19× (+19%) |
| BF16 稠密算力 | 989 TFLOPS | **148 TFLOPS** | 0.15× (-85%) |
| BF16 算术强度拐点 | 295.2 FLOP/B | **37.0 FLOP/B** | 0.13× (-87%) |

---

## 2. 技术报告目录（中英双语 · 上下两篇）

| 篇目 | 简体中文版 | English Version | 核心内容与真机数据 |
| :--- | :--- | :--- | :--- |
| **上篇 / Part 1** | [Roofline 特征、基准测试方法与 MXFP4 MoE 路由修复](articles/01_h20_roofline_and_sm90_pitfalls.md) | [Roofline Bounds, Benchmarking & MXFP4 MoE Routing](articles/en/01_h20_roofline_and_sm90_pitfalls.md) | H100 vs H20 Roofline、**14 组 H20 BF16 GEMM 实测与 L2 驱逐对照**、ABBAAB 测速规范、已合入主干的 [`SGLang #54712`](https://github.com/sgl-project/sglang/pull/54712) 深度复盘（图 1–3） |
| **下篇 / Part 2** | [多级 KV Cache、跨机 24 卡 PD 分离实测与系统协同](articles/02_h20_kv_cache_pd_disagg_and_vlm.md) | [Multi-Tier KV Cache, 24-GPU PD Disaggregation & Co-Design](articles/en/02_h20_kv_cache_pd_disagg_and_vlm.md) | **单卡多级 KV Cache 实测**（TTFT p50 `−68.0% / −78.8%`、TPOT p95 `−82.7% / −83.8%`）、**跨三节点 `24×H20`（RoCE）与单机 `3×H20` PD 分离压测（31,200 请求）**、`page_size=16/64` 对齐、Host RSS 与 VLM 系统协同（图 4–6） |

---

## 3. 仓库目录

```text
sm90-h20-llm-perf-cookbook/
├── README.md                              # 简体中文首页
├── README_en.md                           # English README
├── articles/
│   ├── 01_h20_roofline_and_sm90_pitfalls.md
│   ├── 02_h20_kv_cache_pd_disagg_and_vlm.md
│   └── en/
│       ├── 01_h20_roofline_and_sm90_pitfalls.md
│       └── 02_h20_kv_cache_pd_disagg_and_vlm.md
├── assets/figures/                        # 中文矢量图表（SVG）
│   └── en/                                # English vector figures (SVG)
├── data/
│   └── h20_benchmark_results.json         # 脱敏真机实测记录（实验 A 3卡/24卡 PD + 实验 B 多级缓存 + 实验 C Roofline）
└── LICENSE
```

## License

MIT License
