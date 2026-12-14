# NVIDIA H20（SM90）大模型推理性能分析（中）：Decode 热路径的拷贝消除、调度融合与算子特化

> Language: **简体中文** | [English](en/02_h20_decode_zero_copy_and_fusion.md)

本文是《NVIDIA H20（SM90）大模型推理性能分析》系列的中篇。上篇参见 [Roofline 特征、基准测试方法与 MXFP4 MoE 路由修复](01_h20_roofline_and_sm90_pitfalls.md)，下篇参见 [多级 KV Cache、跨机 24 卡 PD 分离实测与系统协同](03_h20_kv_cache_pd_disagg_and_vlm.md)。

---

## 1. Decode 热路径里那些不在 GEMM 里的耗时

上篇的 14 组 BF16 GEMM 实测给出了一个明确的刻度：在 `M ≤ 32` 的 Decode 区间，H20 处于访存与启动延迟受限区，有效 HBM 带宽约 `2.87 TB/s`，一个 `4096 × 14336` 的大 FFN 投影也就跑 `41–43 μs`。

但在 `vLLM`、`SGLang`、`Triton`、`FlashInfer`、`DeepGEMM` 和 `FlagGems` 上实际拉 `nsys` 时间线时，经常能看到很多本来不该出现的时间被耗在主计算外围：
- 内核入口处顺手插了一句 `.contiguous()` 或触发拷贝的 `.transpose().reshape()`；
- 给 MoE 路由或变长 Mask 准备几百字节元数据，却拆成了 `memset` 加多步小核启动；
- 后面每个线程块本来都会把输出写满，前面还多做一次全缓冲区 `torch.zeros()`；
- 线上绝大多数请求只取 `top_logprobs = 1`，却跑着通用的多槽归并排序网络；
- Eager 模式下 GPU 核只跑十几微秒，C++ 侧选核逻辑却重复校验了几十组无效布局。

这类改动普遍只有 20–60 行代码，不需要手写 PTX 汇编，却经常能在保持输出逐位一致的前提下把对应路径压快 `1.1×–3.4×`。下面把我们在 H20 上定位并提交给上游仓库的 8 个具体 PR 按四类模式归类（图 4），逐个交代搬运量估算、关键代码差异和实测数据。

> 说明：本篇涉及的 8 项 PR 均已在 NVIDIA H20 真机通过单元测试与精度门禁，目前处于各上游仓库的社区审稿阶段；首页索引表会随合并状态同步更新。

![解码开销的四个来源：隐式拷贝、多次启动、冗余内核工作与重复调度](../assets/figures/fig4_decode_four_antipatterns.svg)

---

## 2. 隐式连续化与转置拷贝消除

在 Python + Triton 混合代码里，最容易埋下带宽浪费的地方是「接口防卫性拷贝」：底层内核其实已经接收了步长（stride），或者加两三个步长参数就能原位读取非连续视图，但外层 wrapper 为了省事直接调用 `.contiguous()`，或者在非连续转置结果上调 `.reshape()` 静默触发整张量设备内拷贝（`Memcpy DtoD` / `aten::copy_`）。在带宽受限区，一次多余拷贝直接把读写流量翻倍，外加一次额外的 Kernel Launch（原理对比见下图）。

![直接读取跨步张量：线性解码 QKV 切片与 3D 专家权重量化跳过临时拷贝直接原位读取](../assets/figures/concept_strided_zero_copy.svg)

### 2.1 `vLLM #72208`：Bailing 线性注意力解码的步长直读与直写

在 `vLLM` 的 `bailing_linear_attn` 单步递推解码路径（[`vllm-project/vllm#72208`](https://github.com/vllm-project/vllm/pull/72208)）里，上游融合 QKV 投影切出来的 `q`、`k`、`v` 往往是带步长的非连续视图。原来的 `linear_attention_decode` 在进 `_linear_attn_decode_kernel` 前把 `q, k, v` 全调了一遍 `.contiguous()`；核内先写到一个 4D 临时缓冲，出来后再用 `einops.rearrange(...).squeeze(1).contiguous()` 整理成 `[B, H * D]`。

以 `17 × 8`（`head_dim=128`）这类小批量为例，单份视图数据量只有几十 KB，CUDA Graph 下主解码核本身才跑 `4.1 μs`，前后四次隐式拷贝直接把总耗时拉到了 `8.14 μs`——一半时间全花在搬运和额外 Launch 上。

改动思路很直接：把 `q`、`k`、`v` 各自的四维步长 `(stride(0)..stride(3))` 显式传进 `_linear_attn_decode_kernel` 原位读取；输出直接分配扁平连续的 `(B, H * D)`，写回时按 `(batch_id * H + head_id) * D + v_d_offsets` 落盘，彻底删掉入口和出口的全部拷贝：

```python
# 改动前：入口 3 次 .contiguous()，出口 4D 临时缓冲 + rearrange + .contiguous()
q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
out_4d = torch.empty((B, H, 1, D), device=q.device, dtype=q.dtype)
_linear_attn_decode_kernel[grid](q, k, v, out_4d, ...)
return einops.rearrange(out_4d, "b h s d -> b s (h d)").squeeze(1).contiguous()

# 改动后：步长参数下沉到核内原位读，输出直接按扁平布局原位写
out = torch.empty((B, H * D), device=q.device, dtype=q.dtype)
_linear_attn_decode_kernel[grid](
    q, k, v, out,
    q.stride(0), q.stride(1), q.stride(2), q.stride(3),
    k.stride(0), k.stride(1), k.stride(2), k.stride(3),
    v.stride(0), v.stride(1), v.stride(2), v.stride(3),
    ...
)
```

在单卡 H20（`head_dim=128`, BF16 递推隐状态）上，跨步视图、Packed QKV 切片和 `-1` 填充槽位的输出及更新后隐状态全部与基线逐位一致（`pytest -k linear_decode_forward_triton`: 7/7 通过）。中位延迟见表 1：

| Tokens × Heads | 输入布局 | Eager 基线 → PR（μs） | CUDA Graph 基线 → PR（μs） |
| :--- | :--- | ---: | ---: |
| `4 × 8` | Dense Q/K, strided V | 38.98 → 26.27（**1.48×**） | 3.62 → 2.46（**1.47×**） |
| `17 × 8` | Dense Q/K, strided V + pad | 38.39 → 26.20（**1.47×**） | 5.35 → 4.13（**1.30×**） |
| `17 × 8` | Packed QKV slice | 50.83 → 26.22（**1.94×**） | 8.14 → 4.14（**1.97×**） |
| `64 × 8` | Dense Q/K, strided V | 38.54 → 26.26（**1.47×**） | 13.30 → 12.16（**1.09×**） |

这组数字的缩放规律很清晰：`17 × 8` Packed QKV 里 Q、K、V 三个输入全触发了拷贝，消掉后 CUDA Graph 几乎砍半（`1.97×`）；批量扩大到 `64 × 8` 后，隐状态读写占了大头，Graph 加速比自然收敛到 `1.09×`，而 Eager 模式因为少发了几次 Python 侧拷核算子，仍然稳在 `1.47×`。

### 2.2 `Triton #13196`：3D MoE 专家权重 MXFP 量化的批量步长下沉

在 `triton_kernels` 里把连续 3D MoE 专家权重 `[E, K, N]` 沿 `axis=1`（`K` 维）量化到 MXFP4 或 MXFP8 时（[`triton-lang/triton#13196`](https://github.com/triton-lang/triton/pull/13196)），原来的预处理只有一行：

```python
x.storage.data.transpose(axis, -1).reshape(-1, x.shape[axis])
```

问题就藏在这行里。原本连续的 `[E, K, N]` 交换后两维变成 `[E, N, K]`，此时第 0 维步长是 `K * N`，第 1 维步长是 `1`，已经不满足 `stride(0) == shape[1] * stride(1)` 的展平条件。因此后面的 `.reshape(-1, K)` 会静默分配一整块新显存，把全部专家权重搬运一遍。

算一笔流量账就能预估提速上限：以 GPT-OSS-20B 的 `gate/up` 专家权重 `4 × 2880 × 5760`（BF16）为例，单份权重是 `132.7 MB`。
- 静默转置拷贝：`132.7 MB` 读 + `132.7 MB` 写 = **`265.4 MB`**；
- 后面的 MXFP4 量化本体：`132.7 MB` 读 + 约 `35 MB` 打包值与 scale 写 = **`~168 MB`**。
也就是说，那行 `.reshape` 把总 HBM 流量从 `~168 MB` 拉到了 `~433 MB`，膨胀了 **`2.58×`**；如果是 MXFP8，输出字节约 `68 MB`，流量膨胀比例同样在 `2.3×–2.5×` 左右。

改动对 `axis=1` 且采用 `uint8` MXFP Scale 的 3D 批量权重新增 `_downcast_to_mxfp_batched`，直接把专家维 `E` 映射到三维网格的 `tl.program_id(2)`，核内按 `src_batch_stride` 索引每个专家切片，写出的 `y_value` 和 `y_scale` 布局与原路径完全一致。实测（表 2 与图 5(b)）基本贴着刚才的流量估算走：

| 专家权重形状（`E × K × N`） | 目标格式 | CUDA Graph 基线 → PR（μs） | Eager 基线 → PR（μs） |
| :--- | :--- | ---: | ---: |
| `4 × 2880 × 5760`（GPT-OSS-20B gate/up） | MXFP4 | 764.05 → 377.70（**2.02×**） | 814.25 → 453.09（**1.80×**） |
| `4 × 2880 × 2880`（GPT-OSS-20B down） | MXFP4 | 385.62 → 193.25（**2.00×**） | 436.40 → 267.08（**1.63×**） |
| `2 × 14336 × 4096`（Mixtral-8x7B down） | MXFP4 | 1297.63 → 652.61（**1.99×**） | 1348.96 → 725.58（**1.86×**） |
| `4 × 2880 × 2880`（GPT-OSS-20B down） | MXFP8 | 297.38 → 119.55（**2.49×**） | 350.81 → 195.26（**1.80×**） |

![步长感知零拷贝优化在 NVIDIA H20 上的延迟对比](../assets/figures/fig5_zero_copy_speedup_h20.svg)

*图 5　两组实验均在 H20 上用 CUDA Graph 回放计时。横轴为延迟（μs），每行右侧标出相对基线的加速比。*

### 2.3 `FlagGems #11108`：2D 行填充 ReGLU 零拷贝与 L2 清空前后对比

`FlagGems` 里的 `reglu`（[`flagos-ai/FlagGems#11108`](https://github.com/flagos-ai/FlagGems/pull/11108)）很能说明「既要修拷贝，也要会测速」。

`reglu_kernel` 自己原本就接收 `stride_m` 和 `stride_n`，外层入口却无条件写了 `input_tensor.contiguous().view(M, last_dim)`。当输入来自融合大投影切分出的 2D 行填充视图（`ndim == 2` 且 `stride(1) == 1`），只要地址跨度没超核内 32 位索引上限（`(M - 1) * stride(0) + last_dim <= 2**31`），根本不用拷贝，直接透传步长即可；高维视图、非单位内步长或超 32 位跨度继续走原回退分支。

在单卡 H20 上实测（36/36 单测通过，相对 FP64 舍入参考 `max_abs_diff = 0.0`）：

| 形状与精度（2D 视图） | CUDA Graph 不清 L2（μs） | CUDA Graph + 256 MiB 清 L2（μs） | Eager（μs） |
| :--- | ---: | ---: | ---: |
| `1024 × 8192` BF16（行填充） | 32.49 → 4.11（7.91×） | 41.65 → 12.21（**3.41×**） | 36.73 → 29.69（1.24×） |
| `256 × 4096` BF16（行填充） | 5.61 → 1.43（3.92×） | 11.64 → 6.47（**1.80×**） | 36.97 → 29.94（1.23×） |
| `33 × 4096` FP16（行填充） | 3.04 → 1.06（2.87×） | 8.62 → 5.60（**1.54×**） | 37.70 → 30.07（1.25×） |
| `129 × 2050` FP32（行填充） | 3.26 → 1.64（1.99×） | 8.19 → 5.93（**1.38×**） | 36.86 → 29.81（1.24×） |
| `1024 × 8192` BF16（稠密对照） | 4.12 → 4.10（1.00×） | 12.29 → 12.29（**1.00×**） | 29.80 → 30.25（0.99×） |

对照前两列看得很清楚：`1024 × 8192` BF16 输入只有 `16 MB`，连 Hopper `50 MiB` L2 的三分之一都不到。如果偷懒不清 L2，优化后每次重放直接从 L2 命中（`4.11 μs`），纸面上会算出离谱的 `7.91×`；启用 `256 MiB` L2 驱逐后，两边都老老实实从 HBM 冷读，真实 HBM 级加速比是 **`3.41×`**——正好和消掉整张量拷贝的流量账对得上。稠密对照稳在 `1.00×`，说明多加的几行步长判断没有引入额外成本。

---

## 3. 小批量元数据与调度多核启动融合

除了消掉整张量拷贝之外，第 3–5 节讨论的另外四项小批量减负手段可以统一归结为四类动作——融合元数据内核、特化高频 Top-1 归约、剪除冗余调度候选与跳过全覆盖写前的清零（见下图原理总览，实测汇总见图 6）。

![减少小批量解码开销：融合元数据内核、特化 Top-1、剪除调度候选与跳过冗余清零](../assets/figures/concept_small_batch_overhead_reduction.svg)

MoE 分组 GEMM 和自定义 Mask Attention 在主算子跑之前，通常要先算一小批元数据（专家块调度表 `block_schedule`、分段打包偏移 `packed_indptr`）。数据量往往只有几百字节到几 KB，按大批量通用思路拆成两三个核或者几步 PyTorch 操作，在小批量下就会出现「启动和空转比干活还慢」。

### 3.1 `Triton #13143`：小批量 MoE Ragged 调度单核融合

`triton_kernels` 的 `make_ragged_tensor_metadata`（[`triton-lang/triton#13143`](https://github.com/triton-lang/triton/pull/13143)）根据各专家分得的 Token 数生成块级调度表。旧实现分两步：先发 `_ragged_tensor_metadata_memset` 清空缓冲，再按 `(n_slices, block_size_num)` 的二维网格发 `_ragged_tensor_metadata_compute`。对 DeepSeek-V3（256 专家）或 GPT-OSS（32 专家）的小批量 Decode（比如总共就 17–64 个 Token），大部分专家其实是空的，却照样按全部专家数起了一大堆空转 Program。

改动为 `2 <= n_slices <= 256` 且 `1 <= n_total_rows <= 256` 的 CUDA 路径增加单次启动的 `_ragged_tensor_metadata_small`，只起 `block_size_num + 1` 个 CTA：
- `pid == 0` 单独做前缀和并写出 `slice_offs`；
- 其余每个 CTA 负责一个 `block_size`，单趟扫过 `SliceSizes`，连续写出活跃块索引，并顺手把尾部填成 `-1` 哨兵值（省掉独立 memset 核）。

更大批量、单切片输入及 HIP 后端维持原双核实现。单卡 H20 实测（CUDA Graph 单次重放中位延迟，26/26 单测逐位一致）：

| 模型路由几何 | Tokens | 专家数 / Top-k | 基线（μs） | PR #13143（μs） | 加速比 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Mixtral-8x7B | 32 | 8 / 2 | 2.31 | 1.14 | **2.03×** |
| GPT-OSS-20B | 17 | 32 / 4 | 2.31 | 1.26 | **1.83×** |
| GPT-OSS-20B | 64 | 32 / 4 | 2.33 | 1.23 | **1.89×** |
| DeepSeek-V3 | 32 | 256 / 8 | 2.58 | 1.41 | **1.83×** |
| 单专家极端倾斜 | 32 | 256 / 8 | 2.50 | 1.92 | **1.30×** |

注意最后一行负压边界：当 32 个 Token 全部砸到同一个专家里时，单个 CTA 要串行写出全部活跃块，加速比从 `1.83×–2.03×` 掉到 `1.30×`。虽然还是快于双核，但已经说明不能把这条小批量路径无限制放大——这也是把上限硬锁在 `n_total_rows <= 256` 的工程原因。

### 3.2 `FlashInfer #10444`：`segment_packbits` 偏移准备的 `cub::BlockScan` 单核融合

在 `FlashInfer` 自定义 Mask Attention 的规划阶段（[`flashinfer-ai/flashinfer#10444`](https://github.com/flashinfer-ai/flashinfer/pull/10444)），`segment_packbits` 需要先根据输入 `indptr` 算出按位打包后的字节偏移 `packed_indptr`，再取末项分配输出缓冲区。原来这段是在 Python 侧串了好几个细粒度 PyTorch 算子（差分、向上取整、cumsum、拼首零），在常见的 `<= 128` 分段批量下，算力几乎为零，耗时全卡在多次小核 Launch 和同步上。

我们在 `include/flashinfer/quantization.cuh` 里加了一个单 Block 的 `cub::BlockScan` 核函数 `SegmentPackBitsIndptrKernel`（通过 `csrc/quantization.cu` 暴露），对连续 1D `int32`/`int64` 且分段数 `<= 128` 的输入一次启动算完前缀偏移和总字节数，大于 128 段继续走原路径。单卡 H20（CUDA 13.0）同步墙钟延迟（`median / mean / p90`）见表 4：

| 测试负载 | 基线（μs） | PR #10444（μs） | 加速比 |
| :--- | ---: | ---: | ---: |
| `segment_packbits`（1 段, `int32`） | 88.28 / 88.72 / 89.99 | 37.58 / 37.62 / 38.06 | **2.35×** |
| `segment_packbits`（32 段, `int32`） | 88.02 / 88.09 / 88.57 | 37.39 / 37.37 / 37.52 | **2.35×** |
| `segment_packbits`（64 段, `int64`） | 95.63 / 95.44 / 96.88 | 43.88 / 44.22 / 44.68 | **2.18×** |
| FA2 Ragged Custom-Mask `plan + run`（BF16, B=32） | 281.32 / 287.50 / 305.32 | 212.10 / 212.02 / 213.42 | **1.33×** |

只融合一个几十微秒的元数据准备步骤，就把整条 FlashAttention-2 Ragged Custom-Mask `plan + run` 端到端压低了约 25%（`281.3 → 212.1 μs`，`1.33×`）。

---

## 4. 冗余零初始化消除与高频路径编译期特化

### 4.1 `vLLM #73278`：AWQ Split-K 工作区由 `torch.zeros` 改为 `torch.empty`

`vLLM` 的 `awq_gemm_triton`（[`vllm-project/vllm#73278`](https://github.com/vllm-project/vllm/pull/73278)）启动前用 `torch.zeros((split_k_iters, M, N), ...)` 分配 Split-K 部分和工作区。顺着 `awq_gemm_kernel` 逐行核对覆盖条件会发现：每个 Split-K Program 在寄存器里先把累加器初始化为 0，循环结束后对自身负责的所有掩码内 `(M, N)` 位置执行无条件写回——哪怕某个 `split_k` 分片越过矩阵维度 `K`、循环一次也没跑，末尾照样会把寄存器里的 0 写回去。前置 `torch.zeros` 纯属多发了一次 `cudaMemsetAsync` 外加一遍全工作区写流量。

改 `zeros` 为 `empty` 最大的风险不是主路径，而是某个边角分片漏写导致读出未初始化脏显存。所以除了替换分配方式，我们在 `tests/kernels/quantization/test_awq_triton.py` 里补了一条专门投毒的单测 `test_gemm_overwrites_all_split_k_partials`：开启 `torch.utils.deterministic.fill_uninitialized_memory = True`（强制所有 `empty` 显存填满 `NaN`），专门测非对齐形状 `33 × 40` 和含大量空分片的 `K=64, split_k_iters=8`，361 项单测全部逐位一致。

单卡 H20 上 Qwen2.5-7B-AWQ（FP16 激活、INT4 group-128 权重）的实测延迟见表 5：

| 投影层 | 形状（`M × K × N`） | Eager 基线 → PR（μs） | CUDA Graph 基线 → PR（μs） |
| :--- | :--- | ---: | ---: |
| Attn out | `1 × 3584 × 3584` | 46.51 → 42.98（**1.08×**） | 29.95 → 28.93（1.04×） |
| QKV | `17 × 3584 × 4608` | 47.10 → 42.60（**1.11×**） | 37.65 → 36.39（1.03×） |
| Attn out | `64 × 3584 × 3584` | 59.17 → 56.05（**1.06×**） | 54.23 → 52.26（1.04×） |
| 尾块 + 空转分片 | `33 × 64 × 40` | 45.32 → 40.94（**1.11×**） | 6.72 → 5.82（**1.15×**） |

### 4.2 `SGLang #55711`：Fused Top-1 Logprob 的 `K == 1` 编译期特化

大词表模型（比如 Qwen 系列 `vocab = 151,936`）在线采样时，`top_logprobs = 1` 或贪心采样是最常见的分支。`SGLang` 的 `_row_logsumexp_topk_kernel`（[`sgl-project/sglang#55711`](https://github.com/sgl-project/sglang/pull/55711)）对所有 `K` 共用一套多槽归并排序逻辑；当 `K == 1` 时，每个 Block 只需要做一次标量 `tl.max(cand_keys)`，维护多槽缓冲区和合并排序完全多余。

改动借助 `K: tl.constexpr` 在编译期切出 `K == 1` 分支，直接更新标量最大值 `kth_key = tl.maximum(kth_key, tl.max(cand_keys))`，完整保留 packed tie-break 键、块跳过剪枝和 online logsumexp 归一化。四个返回张量全部逐位一致，shifted logsumexp 相对 FP64 参考误差在 `rtol=1e-5, atol=1e-5` 以内（11/11 单测通过）。单卡 H20 实测见表 6：

| 形状（`rows × vocab`） | Dtype | `k` | Graph + L2 清空（μs） | Graph 加速比 | Eager（μs） | Eager 加速比 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `8 × 128256` | BF16 | 1 | 36.43 → 28.74 | **1.27×** | 30.88 → 27.10 | **1.14×** |
| `64 × 151936` | BF16 | 1 | 53.34 → 37.49 | **1.42×** | 46.59 → 30.55 | **1.52×** |
| `64 × 151936` | FP32 | 1 | 56.86 → 39.33 | **1.45×** | 47.44 → 29.99 | **1.58×** |
| `256 × 151936` | BF16 | 1 | 132.61 → 74.38 | **1.78×** | 127.57 → 69.97 | **1.82×** |
| `64 × 151936`（对照组） | BF16 | 2 | 58.40 → 58.43 | 1.00× | 51.67 → 51.67 | 1.00× |

随着行数从 `8` 涨到 `256`，多槽归并的寄存器压力和指令占比线性放大，特化收益从 `1.27×` 一路扩大到 `1.78×`（Eager `1.82×`），`k = 2` 对照组保持 `1.00×`。

---

## 5. SM90 Eager Dispatch 的布局枚举剪枝

小批量 FP8 算子跑在 Eager 模式下时，经常出现一种反直觉现象：GPU 核本身只跑不到 `10 μs`，Host 侧 C++ 选核器自己却花掉了 `3–5 μs`。

翻 `DeepGEMM` 的 `SM90ArchSpec::get_layout_candidates`（[`deepseek-ai/DeepGEMM#560`](https://github.com/deepseek-ai/DeepGEMM/pull/560)）能看到两个重复动作：
1. 枚举 `(block_m, block_n, block_k, cluster_m, cluster_n)` 时，对每个 `(cluster_m, cluster_n)` 都重复调了一遍 `get_storage_config` 和 `get_pipeline_config`，但共享内存 swizzle 与流水级数只跟 `(block_m, block_n, block_k)` 有关，和 Cluster 尺寸无关。
2. 当总 CTA 数不超过 SM 数（`num_blocks <= num_sms`，即单波次全并行）时，代价模型里 `cluster > 1` 的多播候选得分总是严格差于同尺寸的 `1 × 1` 布局，枚举出来也永远不会被选中。

改动把校验提到 `cluster = 1 × 1` 处只算一次，再从合法列表扩展 `2 × 1` / `1 × 2`（严格保持原排序和平局决胜逻辑）；同时在 `get_num_blocks(desc, layout) <= desc.num_sms` 时直接跳过多播扩展。所有稠密 FP8/BF16 与分组 GEMM 测试的选核结果和计算输出全部逐位一致。单卡 H20 上 DeepSeek-V3 FP8 投影形状的 Eager 单次调用实测（含 Host Dispatch + GPU 执行）见表 7 与图 6(c)：

| 测试负载 | 形状（`M × N × K`） | 基线（μs） | PR #560（μs） | 加速比 |
| :--- | :--- | ---: | ---: | ---: |
| FP8 gate/up（TP4, aligned scales） | `1 × 512 × 7168` | 15.23 | 11.65 | **1.31×** |
| FP8 gate/up（TP4） | `1 × 512 × 7168` | 22.21 | 18.68 | **1.19×** |
| FP8 gate/up | `16 × 2048 × 7168` | 21.99 | 18.47 | **1.19×** |
| FP8 gate/up（TP4） | `33 × 512 × 7168` | 19.81 | 17.68 | **1.12×** |
| FP8 gate/up（大批量对照） | `4096 × 2048 × 7168` | 460.27 | 460.18 | 1.00× |

![小批量调度融合、Top-1 特化归约、清零消除与 Eager Dispatch 剪枝实测](../assets/figures/fig6_small_batch_launch_fusion.svg)

---

## 6. 汇总与 H20 解码热路径排查顺序

图 7 把上、中两篇涉及的 9 项 NVIDIA H20 实测优化汇总到同一张总览图里：

![NVIDIA H20 实测汇总：9 项推理引擎与算子库 PR 加速比一览](../assets/figures/fig7_h20_cookbook_overview_summary.svg)

在 H20 上拿到一份解码慢的 `nsys` 报告时，按下面五个步骤从外往里排查，效率最高：

1. **先扫 `Memcpy DtoD` 和 `aten::copy_`**。凡是在 Decode 步内冒出来的设备内拷贝，往上追 `.contiguous()`、`transpose().reshape()` 或 `einops.rearrange`，看核函数是不是本来就能吃 stride（`vLLM #72208`、`Triton #13196`、`FlagGems #11108`）。
2. **再看高频工作区的 `cudaMemsetAsync`**。对 Split-K 或临时归约缓冲，逐行核对核内是否全覆盖写回（包含越界空分片），确认后改 `torch.empty` 并配 `fill_uninitialized_memory=True` 投毒单测（`vLLM #73278`）。
3. **盯紧 `< 5 μs` 的元数据小核串联**。MoE 路由表、变长 `indptr`、Mask 打包在限定小批量范围内合并成单核扫描（`Triton #13143`、`FlashInfer #10444`），超界继续回退通用路径。
4. **检查高频特例与 Eager 选核路径**。把 `K == 1` 这类高频分支用编译期常量拆开（`SGLang #55711`）；把 Eager 侧 C++ 选核器里的重复布局校验和单波次无效多播剪掉（`DeepGEMM #560`）。
5. **最后核对 SM90 与 SM100 的量化后端路由**。确保 SM90 在 Decode 区间不误落入面向原生 FP4 或重 Prefill 的慢路径，非均匀 TP 校验读的是单卡真实加载宽度（`SGLang #54712`）。

---

## 继续阅读

把单卡 Decode 算子清理干净之后，在线长上下文服务真正的硬骨头转到了系统层：活跃前缀超出单卡显存容量后的 LRU 抖动、H20 算力上限导致的同卡 Prefill-Decode 干扰与分离配比，以及高分辨率多模态视觉 Token 带来的 Prefill 算力墙。在下篇中，我们用单卡 H20 上 `Qwen2.5-7B-Instruct` 的多级 KV Cache 实测、分页对齐与主机内存水位数据逐项拆解。

继续阅读：[NVIDIA H20（SM90）大模型推理性能分析（下）：多级 KV Cache 实测、PD 分离配比分析与系统协同](03_h20_kv_cache_pd_disagg_and_vlm.md)
