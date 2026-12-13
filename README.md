# SM90 H20 LLM Perf Cookbook

> Language: **简体中文** | [English](README_en.md)

面向 **NVIDIA H20 SXM（SM90, 96 GB HBM3, 4.0 TB/s, 148 TFLOPS BF16）** 的大模型推理性能分析报告（上、中、下全三篇）、真机基准数据、Roofline 与配对 ABBAAB 复现脚本，以及提交至主流推理引擎与算子库的上游优化实践汇总。

![NVIDIA H20 实测汇总：9 项推理引擎与算子库 PR 加速比一览](assets/figures/fig7_h20_cookbook_overview_summary.svg)

---

## 1. 硬件参数与 H20 单卡真机实测摘要

主流开源推理引擎（`vLLM`、`SGLang`、`Triton`、`FlashInfer`、`DeepGEMM`）的默认分块、后端路由与调度阈值，大多围绕 **H100 SXM** 或 **Blackwell B200（SM100）** 的硬件配比设定。H20 与 H100 同属 Hopper（SM90），但关键硬件参数剪刀差显著：

| 硬件维度 | NVIDIA H100 SXM | NVIDIA H20 SXM | 比值（H20 / H100） | H20 真机实测验证（[原始 JSON](benchmarks/data/h20_part3_results.json)） |
| :--- | ---: | ---: | ---: | :--- |
| 架构与原生 FP4 TC | SM90 · 否 | SM90 · 否 | 一致 | MXFP4 需反量化走 W4A16；SM90 `marlin` 较 CUTLASS 小批解码提速 `1.24×–1.28×` |
| HBM3 容量 | 80 GB | **96 GB** | 1.20× (+20%) | 超出单卡 KV 容量后易发 LRU 抖动，加入 8 GiB Host DRAM 使 4K/8K TTFT p50 降 **68.0% / 78.8%** |
| HBM3 带宽 | 3.35 TB/s | **4.00 TB/s** | 1.19× (+19%) | BF16 GEMM（清 L2 `M=1–16`）稳态有效 I/O 带宽 **`2.79–2.87 TB/s`**（72% 峰值） |
| BF16 稠密算力 | 989 TFLOPS | **148 TFLOPS** | 0.15× (-85%) | BF16 GEMM（`M=2048`）实测达 **`135.23 TFLOPS`**（91.4% 峰值） |
| BF16 算术强度拐点 | 295.2 FLOP/B | **37.0 FLOP/B** | 0.13× (-87%) | 实测拐点约 **`47.1 FLOP/B`**（`M=32 → 64` 间饱和），并发长 Prefill 可使同卡 TPOT 劣化约 6× |

---

## 2. 技术报告目录（中英双语 · 全三篇已完成）

| 篇目 | 简体中文版 | English Version | 核心内容与真机数据 |
| :--- | :--- | :--- | :--- |
| **上篇 / Part 1** | [Roofline 特征、基准测试方法与 MXFP4 MoE 路由修复](articles/01_h20_roofline_and_sm90_pitfalls.md) | [Roofline Bounds, Benchmarking & MXFP4 MoE Routing](articles/en/01_h20_roofline_and_sm90_pitfalls.md) | H100 vs H20 Roofline、**14 组 H20 BF16 GEMM 实测与 L2 驱逐对照**、ABBAAB 规范、已合入主干的 [`SGLang #54712`](https://github.com/sgl-project/sglang/pull/54712)（图 1–3） |
| **中篇 / Part 2** | [Decode 热路径的拷贝消除、调度融合与算子特化](articles/02_h20_decode_zero_copy_and_fusion.md) | [Decode Hot-Path Zero-Copy, Fusion & Specialization](articles/en/02_h20_decode_zero_copy_and_fusion.md) | 四类解码热路径开销定量分析、8 项上游 PR 改造与 H20 实测对照表、排查清单（图 4–7） |
| **下篇 / Part 3** | [多级 KV Cache、跨机 24 卡 PD 分离实测与系统协同](articles/03_h20_kv_cache_pd_disagg_and_vlm.md) | [Multi-Tier KV Cache, 24-GPU PD Disaggregation & Co-Design](articles/en/03_h20_kv_cache_pd_disagg_and_vlm.md) | **单卡多级 KV Cache 实测**（TTFT p50 `−68.0% / −78.8%`、TPOT p95 `−82.7% / −83.8%`）、**跨三节点 `24×H20`（RoCE）与单机 `3×H20` PD 分离压测（31,200 请求）**、`page_size=16/64` 对齐、Host RSS 与 `veRL #8954`（图 8–10） |

---

## 3. 上游 PR 实测索引

下表记录本系列引用的全部 10 项公开 PR（状态随上游仓库合并进度更新）：

| 仓库 | PR | 优化类型 | NVIDIA H20 实测收益 / 作用 | 数值与测试验收 | 当前状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `sgl-project/sglang` | [#54712](https://github.com/sgl-project/sglang/pull/54712) | SM90 路由 + TP4 非均匀对齐 | 1.24×–1.28× TP4+AR（Kernel 1.41×–1.47×） | `cos = 0.999990`, 0 NaN | **已合入 `main`** |
| `vllm-project/vllm` | [#72208](https://github.com/vllm-project/vllm/pull/72208) | 零拷贝（Bailing 线性解码步长直读） | 1.47×–1.97×（CUDA Graph / Eager） | Bitwise 一致 | 社区审稿中 |
| `vllm-project/vllm` | [#73278](https://github.com/vllm-project/vllm/pull/73278) | 消零（AWQ Split-K `zeros` → `empty`） | 1.06×–1.15×（CUDA Graph / Eager） | Bitwise + NaN 投毒单测 | 社区审稿中 |
| `triton-lang/triton` | [#13196](https://github.com/triton-lang/triton/pull/13196) | 零拷贝（3D MoE MXFP 专家权重量化） | 1.99×–2.49×（CUDA Graph） | 打包值与 Scale 一致 | 社区审稿中 |
| `triton-lang/triton` | [#13143](https://github.com/triton-lang/triton/pull/13143) | 调度融合（小批 MoE Ragged 单核化） | 1.83×–2.03×（CUDA Graph） | Bitwise 一致（26 用例） | 社区审稿中 |
| `sgl-project/sglang` | [#55711](https://github.com/sgl-project/sglang/pull/55711) | 特化归约（Fused Top-1 Logprob） | 1.42×–1.82×（`k=2` 对照 1.00×） | Bitwise + FP64 对齐 | 社区审稿中 |
| `flashinfer-ai/flashinfer` | [#10444](https://github.com/flashinfer-ai/flashinfer/pull/10444) | 调度融合（`segment_packbits` BlockScan） | 2.18×–2.35×（FA2 `plan+run` 1.33×） | Bitwise 一致 | 社区审稿中 |
| `deepseek-ai/DeepGEMM` | [#560](https://github.com/deepseek-ai/DeepGEMM/pull/560) | 选核剪枝（SM90 Eager Dispatch） | 1.12×–1.31×（`M=4096` 对照 1.00×） | 选核与输出 Bitwise 一致 | 社区审稿中 |
| `flagos-ai/FlagGems` | [#11108](https://github.com/flagos-ai/FlagGems/pull/11108) | 零拷贝（2D 行填充 ReGLU） | 1.38×–3.41×（Graph + L2 Flush） | `max_abs_diff = 0.0` | 社区审稿中 |
| `verl-project/verl` | [#8954](https://github.com/verl-project/verl/pull/8954) | 异步 RL 可观测（Rollout 滞后与裁剪告警） | 及时暴露异步采样滞后与 PPO 静默裁剪 | 单元与回归测试通过 | 社区审稿中 |

---

## 4. 复现工具与目录结构

```bash
# 1. 计算 H20 vs H100 Roofline 拐点与 GEMM 批量扫描
python3 benchmarks/roofline_h20.py --batch-sizes 1,4,16,32,64,128,256,512,1024

# 2. 运行 ABBAAB 配对基准与精度门禁演示（无 GPU 自动回退 CPU 演示）
python3 benchmarks/abbaab_harness.py

# 3. 运行单元测试
python3 -m unittest discover -s benchmarks -p "test_*.py" -v

# 4. 导出两个语言版本的原生 SVG 和 PNG 预览图。
python3 -m pip install numpy matplotlib resvg-py
python3 scripts/generate_figures.py
python3 scripts/generate_figures_en.py
```

每个语言版本有 10 张编号图和 3 张补充示意图。正文直接引用独立 SVG，图中文字已转为路径。脚本从 `assets/figure-art/*.svg` 和 `assets/figures/**/concept_*.svg` 读取矢量原稿，PNG 仅供预览。重新生成中文图表时可使用冬青黑体简体中文或思源黑体（Noto Sans CJK SC）。

```text
sm90-h20-llm-perf-cookbook/
├── README.md                              # 简体中文首页
├── README_en.md                           # English README
├── articles/
│   ├── 01_h20_roofline_and_sm90_pitfalls.md
│   ├── 02_h20_decode_zero_copy_and_fusion.md
│   ├── 03_h20_kv_cache_pd_disagg_and_vlm.md
│   └── en/
│       ├── 01_h20_roofline_and_sm90_pitfalls.md
│       ├── 02_h20_decode_zero_copy_and_fusion.md
│       └── 03_h20_kv_cache_pd_disagg_and_vlm.md
├── assets/figure-art/                     # 九张数据图的矢量插图
├── assets/figures/                        # 中文图表 fig1–fig10 (PNG + SVG)
│   └── en/                                # English figures fig1–fig10 (PNG + SVG)
├── benchmarks/
│   ├── data/h20_part3_results.json        # 脱敏真机实测记录（实验 A 3卡/24卡 PD + 实验 B 多级缓存 + 实验 C Roofline）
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
