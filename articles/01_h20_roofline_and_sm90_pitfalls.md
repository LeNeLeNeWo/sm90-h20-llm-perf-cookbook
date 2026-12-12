# NVIDIA H20（SM90）大模型推理性能分析（上）：Roofline 特征、基准测试方法与 MXFP4 MoE 路由修复

> Language: **简体中文** | [English](en/01_h20_roofline_and_sm90_pitfalls.md)

本文是《NVIDIA H20（SM90）大模型推理性能分析》系列的上篇。配套 Roofline 计算脚本、配对测速工具与脱敏真机数据位于 [sm90-h20-llm-perf-cookbook](../README.md)。

---

## 1. 为什么 H100 的默认启发式在 H20 上经常失灵

打开 `vLLM`、`SGLang`、`FlashInfer`、`Triton` 或 `DeepGEMM` 的源码，大多数面向 Hopper（SM90）的默认分块、后端选择逻辑和阈值，都是按 **NVIDIA H100 SXM（80 GB）** 写的；到了 FP4 量化路径，默认逻辑又往往围绕 **Blackwell B200（SM100）** 的原生 FP4 Tensor Core 展开。

但在国内线上集群里，主力推理卡通常是 **NVIDIA H20 SXM（96 GB）**。H20 和 H100 用的是同一代 Hopper 指令集，SM90 特性开关（`WGMMA`、`TMA`、`Thread Block Cluster`）完全一致，但算力和显存带宽的比例差了将近一个数量级：HBM 容量和带宽比 H100 更高，BF16/FP8 Tensor Core 峰值却只有 H100 的 15%。

直接套用默认配置时，H20 上最常碰到两类具体现象：

- **量化后端选错**：框架只判断模型是 MXFP4 或设备属于 SM90+，就把 MoE 路由交给为原生 FP4 或高算力 GEMM 准备的后端，结果小批量 Decode 反而比专门优化 W4A16 访存的内核更慢。
- **瓶颈区整体前移**：在 H100 上还属于纯访存受限的中等批量（比如 `M = 64–256`），到 H20 上已经顶到算力上限；反过来，在 `M ≤ 32` 的小批量 Decode 区间，主计算本来很快，入口多一次 `.contiguous()` 或几微秒的元信息小核启动，占比就会被放大得很明显。

这篇文章分三部分展开：先用理论 Roofline 和我们在单卡 H20 上跑的 14 组 BF16 GEMM 实测点把硬件边界定下来；接着交代整套系列文章采用的微秒级测速与数值验收规范；最后以已合入 SGLang 主干的 [`PR #54712`](https://github.com/sgl-project/sglang/pull/54712) 为例，拆解 SM90 上 MXFP4 MoE 的路由选择与 `TP=4` 非均匀分片校验问题。

---

## 2. H20 与 H100 的 Roofline 对比及 14 组真机 GEMM 验证

### 2.1 硬件规格剪刀差

在 Roofline 模型里，算子从访存受限（Memory-bound）切到算力受限（Compute-bound）的临界点是硬件算术强度拐点（Ridge Point）：

$$I_{\text{ridge}} = \frac{P_{\text{peak}}}{B_{\text{HBM}}} \quad (\text{FLOP/Byte})$$

下表整理了 Hopper 和 Blackwell 常见 SXM 规格的参数对比（可用 [`benchmarks/roofline_h20.py`](../benchmarks/roofline_h20.py) 直接计算）：

| 硬件型号 | 架构代际 | 原生 FP4 TC | HBM 容量 | HBM 带宽 | BF16 稠密算力 | FP8 稠密算力 | BF16 理论拐点 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA H100 SXM | SM90 (Hopper) | 否 | 80 GB | 3.35 TB/s | 989 TFLOPS | 1979 TFLOPS | 295.2 FLOP/B |
| NVIDIA H20 SXM | SM90 (Hopper) | 否 | **96 GB** | **4.00 TB/s** | 148 TFLOPS | 296 TFLOPS | **37.0 FLOP/B** |
| NVIDIA H200 SXM | SM90 (Hopper) | 否 | 141 GB | 4.80 TB/s | 989 TFLOPS | 1979 TFLOPS | 206.0 FLOP/B |
| NVIDIA B200 SXM | SM100 (Blackwell) | 是 | 192 GB | 8.00 TB/s | 2250 TFLOPS | 4500 TFLOPS | 281.2 FLOP/B |

把 H20 和 H100 逐项相除，关系很直白：HBM 容量是 `1.20×`，带宽是 `1.19×`，BF16/FP8 峰值算力是 `0.15×`，结果 BF16 拐点从 `295.2 FLOP/B` 掉到 `37.0 FLOP/B`（约 `0.13×`）。

![H20 与 H100 的 BF16 Roofline。H20 的实测拐点约为 47.1 FLOP/B，位于批量 32 和 64 之间。](../assets/figures/fig1_h100_vs_h20_roofline.svg)

*图 1　左图浅黄色区间内，理论模型预测 H20 受算力限制，H100 受带宽限制。圆点对应 12 组驱逐 L2 后的 GEMM 测量，图底部另列两组不驱逐 L2 的对照。*

### 2.2 单卡 H20 BF16 GEMM 实测散点（`K=4096, N=14336`）

只看纸面规格容易漏掉实际有效带宽和真实拐点的偏移。我们对 7B–8B 稠密模型典型的 FFN 投影形状 $(M, 4096) \times (4096, 14336)$（BF16，权重矩阵 $K \times N$ 体积为 `112 MiB`）在单卡 NVIDIA H20（CUDA 13.0，PyTorch 2.9.1+cu130）上做了完整扫点。

对 $(M, K) \times (K, N)$ 的 BF16 矩阵乘，总浮点运算量为 $2MNK$，按 $A, B, C$ 各读写一次计算的最小搬运字节数为 $2(MK + KN + MN)$，对应的算术强度为：

$$I_{\text{GEMM}}(M, N, K) = \frac{MNK}{MK + KN + MN}$$

测试时用 CUDA Event 只包住一次已捕获的 CUDA Graph Replay；清 L2 档每次采样前先遍历一块 `256 MiB` 的驱逐缓冲区（驱逐耗时不计入 GEMM），每个点采集 96 次样本。原始样本存在 [`benchmarks/data/h20_part3_results.json`](../benchmarks/data/h20_part3_results.json) 的 `experiments.C` 字段，14 组汇总如下：

| Token 数 `M` | 算术强度（FLOP/B） | L2 驱逐 | H20 实测 p50 / p95（μs） | 有效算力（TFLOPS） | 有效 I/O（GB/s） | H20 实测状态 | H100 理论状态 |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | 1.00 | 256 MiB | 40.94 / 43.15 | 2.87 | **2,869.2** | Memory-bound | Memory-bound |
| 2 | 2.00 | 256 MiB | 41.07 / 43.42 | 5.72 | **2,861.2** | Memory-bound | Memory-bound |
| 4 | 3.99 | 256 MiB | 41.22 / 43.04 | 11.40 | **2,853.0** | Memory-bound | Memory-bound |
| 8 | 7.98 | 256 MiB | 41.39 / 44.82 | 22.70 | **2,844.4** | Memory-bound | Memory-bound |
| 16 | 15.92 | 256 MiB | 42.26 / 45.90 | 44.47 | **2,793.2** | Memory-bound | Memory-bound |
| 16（不清 L2） | 15.92 | 0 MiB | 39.73 / 41.83 | 47.30 | 2,971.0 | Memory-bound | Memory-bound |
| 32 | 31.68 | 256 MiB | 43.38 / 47.66 | 86.64 | **2,734.7** | 拐点前沿 | Memory-bound |
| 64 | 62.74 | 256 MiB | 64.08 / 65.06 | **117.29** | 1,869.5 | **Compute-bound** | Memory-bound |
| 64（不清 L2） | 62.74 | 0 MiB | 64.19 / 64.78 | 117.09 | 1,866.3 | **Compute-bound** | Memory-bound |
| 128 | 123.06 | 256 MiB | 120.19 / 121.28 | **125.07** | 1,016.4 | **Compute-bound** | Memory-bound |
| 256 | 236.96 | 256 MiB | 232.69 / 233.63 | **129.21** | 545.3 | **Compute-bound** | Memory-bound |
| 512 | 441.11 | 256 MiB | 456.85 / 457.91 | **131.62** | 298.4 | Compute-bound | Compute-bound |
| 1024 | 774.92 | 256 MiB | 897.54 / 898.98 | **133.99** | 172.9 | Compute-bound | Compute-bound |
| 2048 | 1246.61 | 256 MiB | 1778.58 / 1784.18 | **135.23** | 108.5 | Compute-bound | Compute-bound |

把图 1 和这 14 行实测数据对照着看，有几个很实际的工程边界：

1. **实测有效带宽约 `2.87 TB/s`（理论峰值的 72%），实测 BF16 算力上限 `135.23 TFLOPS`（理论峰值的 91.4%），真实拐点落在 `47.1 FLOP/B` 左右。**
   看延迟变化更直观：`M` 从 `1` 一路翻倍到 `32`，p50 延迟几乎贴在一条水平线上（`40.94 → 43.38 μs`），因为耗时全花在把 `112 MiB` 权重从 HBM 读进 SM 上（$112\text{ MiB} / 2.87\text{ TB/s} \approx 40.9\ \mu\text{s}$）。而 `M` 从 `32` 再翻一倍到 `64`，延迟直接跳到 `64.08 μs`（`+47.7%`），算力冲到 `117.29 TFLOPS`，此后每翻倍一次 `M`，延迟基本严格按 2 倍增长（`64 → 120 → 233 → 457 → 898 → 1779 μs`）。
2. **`M ∈ [64, 256]` 是 H20 和 H100 行为分叉最剧烈的区间。**
   同样是 `M = 128`（`AI = 123.1 FLOP/B`），H100 离 `295 FLOP/B` 的拐点还差两倍多，依旧是访存受限；H20 此时已经跑在 `125 TFLOPS`（接近实测算力屋顶的 92%）。落到在线服务上，这就是为什么在 H20 上跑 Chunked Prefill 时，只要块大小或并发 Prefill 稍微偏大，就会立刻把整张卡的 Tensor Core 占满，把同卡 Decode 步长拖垮（下篇实验 B 里我们会看到同卡 TPOT 被直接拖慢约 6 倍的原始波次数据）。
3. **小批量 Decode（`M ≤ 32`）反而不能轻视“几微秒的小开销”。**
   单层一个大 FFN 投影在 `M = 1–16` 下只跑 `41–42 μs`；如果是尺寸更小的线性注意力、量化打包、MoE 路由元数据准备或 Top-1 采样，真实核时间往往只有 `2–35 μs`。一旦外层 Python 包装顺手做了次 `.contiguous()` 或 `torch.zeros()`，或者拆成了两三个细碎 Kernel，额外花掉的时间完全可能和主算子持平甚至超过主算子。
4. **MXFP4 / W4A16 在 SM90 上没有硬件捷径。**
   4-bit 权重把每次解码的权重读取量压缩到了 BF16 的 1/4，理论上能大幅压低访存时间，但 SM90 没有原生 FP4 Tensor Core，读进来的权重要先在寄存器或共享内存里反量化成 BF16/FP16 再喂给 MMA 指令。反量化指令排布、Split-K 归约和分片对齐如果不针对小批量做优化，省下来的带宽会被额外指令和低占用率吃掉。

---

## 3. 微秒级算子测速与数值验收规范

做算子优化时，如果计时方式不干净，测出来的“提速 10%”很可能只是 GPU 频率波动或者 L2 缓存残留。我们在 H20 上反反复复踩过三类坑，最后把微基准评测固定成四条硬原则，并在 [`benchmarks/abbaab_harness.py`](../benchmarks/abbaab_harness.py) 中实现了对称配对 `ABBAAB` 与 `256 MiB` L2 驱逐框架（图 2）。

![短内核如何计时：前置输出校验、256 MiB L2 缓存控制、对称交错 ABBAAB 与 Eager / CUDA Graph 双模式汇报](../assets/figures/fig2_abbaab_methodology.svg)

### 3.1 为什么必须做 256 MiB L2 清空，且不同形状表现不同

Hopper 架构带有 `50 MiB` 的 L2 Cache。上面实验 C 里的两组热缓存对照就是一个现成的证据：
- 在 `M = 16`（访存受限，`AI = 15.92`），尽管权重本身有 `112 MiB`（大于 50 MiB L2），连续重放不清空 L2 依然会有部分权重块常驻在 L2 里，p50 测出来是 `39.73 μs`；加上 `256 MiB` L2 驱逐后，p50 回到 **`42.26 μs`（+6.36%）**，有效带宽从 `2.97 TB/s` 回到真实的 `2.79 TB/s`。
- 在 `M = 64`（算力受限，`AI = 62.74`），清与不清 L2 的 p50 分别是 `64.08 μs` 和 `64.19 μs`（差异 **`< 0.2%`**），因为此时主瓶颈已经变成 Tensor Core 计算流水，少量 L2 命中被计算掩盖掉了。
- 如果是体量不到 50 MiB 的逐元素或拷贝类算子，不清 L2 的失真会夸张得多——中篇的 `FlagGems #11108`（`16 MB` BF16 输入）里，不清 L2 时表面测出 `7.91×`，加上 `256 MiB` L2 清空后真实 HBM 级加速比是 **`3.41×`**。

因此，我们在所有 GPU 微基准的每次迭代前统一写入一块 `256 MiB` 的清零缓冲（大于 Hopper 50 MiB L2 的 5 倍），强制把待测张量挤回 HBM。

### 3.2 对称配对 `ABBAAB`、双模式与前置数值门禁

把基线 `A` 连续跑 100 次再把候选 `B` 连续跑 100 次（`AAAA -> BBBB`），很容易被温控降频或显存分配器状态带偏。改成对称配对序列 **`A → B → B → A → A → B`** 后，单调变化的频率/温度漂移在每对块之间基本相互抵消，再对配对样本算 `median`、`p90` 和 95% Bootstrap 置信区间，结果稳定很多。

同时有三条硬规则贯穿整个系列：
1. **精度门禁永远跑在计时前面**：所有改动必须先跟 FP32/FP64 参考或基线逐项比对（零 `NaN`/`Inf`，要求逐位一致的算子直接用 `torch.equal`，涉及浮点重排或反量化的检查 `cosine_sim ≥ 0.9999` 与 `rel_l2_err`），专门构造非对齐尾块（如 `M=17, 33, 129`）、跨步视图和空输入。
2. **Eager 与 CUDA Graph 同时报数**：只报 Eager 会掺进 `20–35 μs` 的 Python / Host Launch 开销，看不清核内改动；只报 CUDA Graph 又会漏掉 Host 侧 Dispatch 逻辑的耗时（例如中篇的 `DeepGEMM #560`）。
3. **强制带大批量/非快速路径负对照**：每个优化都同时测未命中的分支（大 Batch、稠密张量、`k > 1` 等），确保加速比严格保持 `1.00×`、不把其他路径拖慢。

最小调用示例：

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

## 4. 实例复盘：SGLang PR #54712（SM90 MXFP4 MoE 路由与 TP=4 非均匀对齐）

> 上游链接：[`sgl-project/sglang#54712`](https://github.com/sgl-project/sglang/pull/54712)（修复 Issue [`#54537`](https://github.com/sgl-project/sglang/issues/54537)，**已合入 `main`**）

### 4.1 在 4×H20 上部署 `gpt-oss-120b` 遇到的两个连锁问题

在 4×NVIDIA H20（`TP=4`）上启动 MXFP4 量化的 `gpt-oss-120b` / `gpt-oss-20b`（`E=128, top_k=4, H=2880, intermediate_size=2880, group_size=32`）时，踩到两个连在一起的问题：

第一，SGLang 的模型默认配置 `_gpt_oss_overrides` 在 `moe_runner_backend == "auto"` 时一律切到 `flashinfer_mxfp4`。在带原生 FP4 Tensor Core 的 SM100/SM120 上这么选没毛病；但在 SM90（H20 / H100）上，`flashinfer_mxfp4` 没有 FP4 硬件指令可调，底层回退到了 `cutlass_sm90` W4A16 分组 GEMM。在 Decode 小批量区间，这条回退路径比专为低批量 W4A16 设计的 `marlin` 后端慢一截。

第二，想手动加上 `--moe-runner-backend marlin` 切过去时，模型还没起起来，直接在 `check_moe_marlin_supports_layer` 里报校验错退出（即 Issue `#54537`）。看报错原因挺直白：校验函数拿的是名义均分宽度 `intermediate_size_per_partition = 2880 // 4 = 720`，然后检查 `720 % group_size(32) == 0`，结果 `720 % 32 = 16 ≠ 0`，当场被拒。

### 4.2 权重实际是怎么分片的，以及两处精准改动

顺着 MXFP4 的 TP 权重加载代码往下翻就会发现，加载器为了不把 32 通道的量化 scale block 切碎在两张卡之间，实际走的并不是均分，而是**整块非均匀分片（whole-block sharding）**：
- Rank 0、Rank 1、Rank 2 各加载 `736` 个通道（`23 × 32`）；
- Rank 3 加载 `672` 个通道（`21 × 32`）；
- 合计 `736 × 3 + 672 = 2880`，每张卡的真实加载宽度存在 `layer.loaded_intermediate_size` 里，全部严格整除 `32`。

校验函数读错了属性，误杀了完全合法的 Marlin 配置。下图对比了名义均分和实际分片的边界。最终源码只改了两处。

![Hopper 上的整块分片与后端选择：均分边界（720）会切碎 32 通道量化块，实际整块分片（736/736/736/672）严格对齐](../assets/figures/concept_hopper_whole_block_sharding.svg)

```python
# 1. python/sglang/srt/layers/quantization/marlin_utils.py
# 优先读取整块分片后的真实每卡加载宽度做 group_size 校验
intermediate_size_per_partition = getattr(
    layer, "loaded_intermediate_size", layer.intermediate_size_per_partition
)

# 2. python/sglang/srt/arg_groups/model_overrides/gpt_oss.py
# 仅在 auto 模式下区分 SM90 与 SM100/SM120，保留用户显式参数覆盖
if server_args.moe_runner_backend == "auto":
    if is_sm90_supported() and not is_sm100_supported():
        server_args.moe_runner_backend = "marlin"
    else:
        server_args.moe_runner_backend = "flashinfer_mxfp4"
```

### 4.3 4×H20（TP=4）扫点实测与明确的适用边界

我们在 4×NVIDIA H20（`SM90, TP=4`，BF16 激活、E8M0 MXFP4 权重及完整 SwiGLU bias/clamp）上对 `gpt-oss-120b` 单层做了跨批量扫点（`warmup=10`，CUDA Graph `repeats=50`，Eager `repeats=40`）。数值上，相对 FP32/BF16 反量化参考，`marlin` 余弦相似度为 **`0.999990`**（`rel_l2_err = 0.0049 @ M=1`、`0.0045 @ M=64`，零 `NaN`/`Inf`），和 `flashinfer_mxfp4`（`0.999993`）基本重合。

下表列出两种后端的单层延迟。图 3(a) 和图 3(b) 分别对比含 AllReduce 的单层加速比和纯 MoE 内核加速比。

| Token 数 `M` | 执行模式 | `flashinfer_mxfp4` TP4+AR（ms） | `marlin` TP4+AR（ms） | TP4+AR 加速比 | 纯 MoE Kernel 加速比 |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | CUDA Graph | 0.0742（p90 0.0751） | **0.0597**（p90 0.0605） | **1.24×** | **1.43×** |
| 2 | CUDA Graph | 0.0912（p90 0.0924） | **0.0712**（p90 0.0721） | **1.28×** | **1.47×** |
| 4 | CUDA Graph | 0.1253（p90 0.1297） | **0.0987**（p90 0.0999） | **1.27×** | **1.41×** |
| 32 | CUDA Graph | 0.3490（p90 0.3505） | **0.3232**（p90 0.3290） | **1.08×** | **1.34×** |
| 64 | CUDA Graph | 0.4479（p90 0.4500） | **0.3945**（p90 0.3981） | **1.14×** | **1.36×** |
| 128 | CUDA Graph | 0.5196（p90 0.5207） | **0.4573**（p90 0.4643） | **1.14×** | **1.31×** |
| 512 | Eager | **0.9397**（p90 0.9501） | 1.0920（p90 1.1186） | 0.86× | 0.85× |
| 1024 | Eager | **1.4052**（p90 1.5086） | 1.4667（p90 1.4843） | 0.96× | 0.96× |

![Marlin 相对 flashinfer_mxfp4 在 4×H20 上的加速比。六组 CUDA Graph 解码结果均高于 1×，两组 Eager 预填充结果均低于 1×。](../assets/figures/fig3_sglang_54712_marlin_sm90.svg)

*图 3　gpt-oss-120b 的 MXFP4 MoE 在 4 张 H20 上运行，TP = 4。左图计入 AllReduce，右图只计内核耗时。*

表里的反转点正好验证了第 2 节的 Roofline 边界：
- **`M ≤ 128`（典型 Decode 区间）**：128 个专家配合 `top_k=4`，哪怕 `M = 128`，平均每个专家也只分到 `4` 个 Token，算术强度远低于 H20 的 `~47 FLOP/B` 实测拐点。此时受限于权重加载与寄存器反量化，Marlin 靠小块 Split-K 和紧凑反量化拿到 **1.31×–1.47×** 的纯核提速；即便摊上不可省的 TP4 AllReduce 通信，单层端到端仍有 **1.08×–1.28×** 的稳定收益。
- **`M ≥ 512`（重 Prefill 区间）**：单个专家分得的 Token 数上来之后，算子跨过拐点进入 Compute-bound，CUTLASS SM90 面向大块 GEMM 的 WGMMA 流水线吞吐反超，Marlin 慢 `4%–14%`。
- **生产部署建议**：这也是 PR 只改 `auto` 默认值而保留命令行开关的原因——在线混布或 PD 分离里的 **Decode 节点**直接用默认 `auto`（SM90 自动走 `marlin`）；如果部署的是 **PD 分离中的纯 Prefill 节点**，启动参数里显式加上 `--moe-runner-backend flashinfer_mxfp4` 即可。

---

## 5. 小结与下篇导读

把 H20 的硬件账算清楚之后，后面所有优化其实都围绕同一个坐标系展开：有效 HBM 带宽 `~2.87 TB/s`、BF16 实测上限 `~135 TFLOPS`、实测拐点 `~47 FLOP/B`（位于 `M = 32 → 64` 之间），且 SM90 没有原生 FP4 Tensor Core。

接下来在中篇，我们钻进 `M ≤ 32` 的 Decode 热路径内部，看 `vLLM`、`Triton`、`SGLang`、`FlashInfer`、`DeepGEMM` 和 `FlagGems` 里 8 个具体热点的源码与 H20 实测，拆解那些藏在主 GEMM 旁边、白白吃掉 10%–70% 时间的拷贝、清零、小核碎片与选核枚举开销。

继续阅读：
- 中篇：[NVIDIA H20（SM90）大模型推理性能分析（中）：Decode 热路径的拷贝消除、调度融合与算子特化](02_h20_decode_zero_copy_and_fusion.md)
- 下篇：[NVIDIA H20（SM90）大模型推理性能分析（下）：多级 KV Cache 实测、PD 分离配比分析与系统协同](03_h20_kv_cache_pd_disagg_and_vlm.md)
