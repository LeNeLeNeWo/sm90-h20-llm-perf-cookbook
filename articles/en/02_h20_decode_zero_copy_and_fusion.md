# LLM Inference Performance on NVIDIA H20 (SM90) — Part 2: Decode Hot-Path Zero-Copy, Fusion & Specialization

> Language: [简体中文](../02_h20_decode_zero_copy_and_fusion.md) | **English**

Part 2 of the *NVIDIA H20 (SM90) LLM Inference Performance Analysis* series. See [Part 1: Roofline Bounds, Benchmarking & MXFP4 MoE Routing](01_h20_roofline_and_sm90_pitfalls.md) and [Part 3: Multi-Tier KV Cache, 24-GPU PD Disaggregation & Co-Design](03_h20_kv_cache_pd_disagg_and_vlm.md).

---

## 1. Where Decode Latency Hides Outside Core GEMM

Part 1's 14-point BF16 GEMM sweep established that at decode batch sizes `M ≤ 32`, NVIDIA H20 operates firmly inside the memory- and launch-bound regime (`~2.87 TB/s` effective HBM bandwidth), completing a full `4096 × 14336` FFN projection in `41–43 μs`.

Inspecting real `nsys` traces across `vLLM`, `SGLang`, `Triton`, `FlashInfer`, `DeepGEMM`, and `FlagGems` reveals that a surprising fraction of decode step time never touches the main GEMM or Attention math at all. Instead, it goes to five mundane wrapper-level habits:
- Defensive `.contiguous()` calls or copy-triggering `.transpose().reshape()` sequences right before stride-capable kernels;
- Tiny MoE routing or variable-length mask metadata computations split across `memset` plus multiple tiny kernel launches;
- Full-buffer `torch.zeros()` allocations before kernels that unconditionally overwrite every output slot;
- Generic multi-slot top-K merge networks running on the overwhelmingly common `top_logprobs = 1` case;
- C++ eager kernel dispatchers re-validating shared-memory configs across invalid layouts while the GPU kernel itself finishes in `< 15 μs`.

None of these require writing raw PTX. Most take 20–60 lines of clean code, preserve bitwise equivalence (or strict numerical gates), and yield `1.1×–3.4×` speedups on H20. Below we group eight upstream PRs into four recurring patterns (Figure 4), walking through memory-traffic estimates, code diffs, and H20 benchmark tables.

> Note: All eight PRs in this part passed unit tests and numerical verification on NVIDIA H20 hardware and are currently under upstream review; the root README tracks merge status.

![Four sources of H20 decode overhead. Strided reads bypass copies, fused scans combine launches, full overwrites and top-1 specialize kernel work, and single-wave dispatch prunes multi-CTA cluster layouts.](../../assets/figures/en/fig4_decode_four_antipatterns.svg)

*Figure 4.* The top row covers implicit copies (vLLM #72208, Triton #13196 and FlagGems #11108) and multiple launches (Triton #13143 and FlashInfer #10444). The lower left shows two independent optimizations, skipping zero-fill before a full overwrite (vLLM #73278) and specializing top-1 (SGLang #55711). The lower right shows single-wave dispatch pruning (DeepGEMM #560).

---

## 2. Eliminating Implicit Contiguous & Transpose Copies

In Python/Triton codebases, bandwidth waste most often starts as a defensive `.contiguous()` in a wrapper even when the underlying kernel already takes strides (or needs only a handful of stride arguments to read strided views in place). In a memory-bound kernel, one extra device-to-device copy (`Memcpy DtoD` / `aten::copy_`) adds a full read plus a full write of the tensor along with an extra kernel launch (illustrated below for both linear decode and 3D expert quantization).

![Reading strided tensors in place: skipping temporary copies in linear decode QKV slices and 3D MoE expert quantization](../../assets/figures/en/concept_strided_zero_copy.svg)

### 2.1 `vLLM #72208`: Strided In-Place Reads & Writes in Bailing Linear Decode

In `vLLM`'s `bailing_linear_attn` single-token recurrent decode path ([`vllm-project/vllm#72208`](https://github.com/vllm-project/vllm/pull/72208)), slicing a fused QKV projection produces non-contiguous `q`, `k`, and `v` views. The original `linear_attention_decode` forced `.contiguous()` on all three inputs before launching `_linear_attn_decode_kernel`, wrote into a 4D staging buffer, and finished with `einops.rearrange(...).squeeze(1).contiguous()` to emit a 2D `[B, H * D]` tensor.

For small decode batches like `17 × 8` (`head_dim=128`), the core Triton kernel executes in `~4.1 μs` under CUDA Graph, while those four entry/exit copies stretch total time to `8.14 μs`. Passing each tensor's 4D strides directly into `_linear_attn_decode_kernel` and writing directly into a flat contiguous `(B, H * D)` output at `(batch_id * H + head_id) * D + v_d_offsets` removes every copy:

```python
# Before: 3 input .contiguous() copies + 4D staging buffer + rearrange().contiguous()
q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
out_4d = torch.empty((B, H, 1, D), device=q.device, dtype=q.dtype)
_linear_attn_decode_kernel[grid](q, k, v, out_4d, ...)
return einops.rearrange(out_4d, "b h s d -> b s (h d)").squeeze(1).contiguous()

# After: pass per-tensor strides directly and write straight into flat [B, H * D]
out = torch.empty((B, H * D), device=q.device, dtype=q.dtype)
_linear_attn_decode_kernel[grid](
    q, k, v, out,
    q.stride(0), q.stride(1), q.stride(2), q.stride(3),
    k.stride(0), k.stride(1), k.stride(2), k.stride(3),
    v.stride(0), v.stride(1), v.stride(2), v.stride(3),
    ...
)
```

On a single NVIDIA H20 (`head_dim=128`, BF16 recurrent state), outputs and updated hidden states match the baseline bitwise across strided views, packed QKV slices, and `-1` padded slots (`pytest -k linear_decode_forward_triton`: 7/7 passed). Median latencies appear in Table 1:

| Tokens × Heads | Input Layout | Eager Base → PR (μs) | CUDA Graph Base → PR (μs) |
| :--- | :--- | ---: | ---: |
| `4 × 8` | Dense Q/K, strided V | 38.98 → 26.27 (**1.48×**) | 3.62 → 2.46 (**1.47×**) |
| `17 × 8` | Dense Q/K, strided V + pad | 38.39 → 26.20 (**1.47×**) | 5.35 → 4.13 (**1.30×**) |
| `17 × 8` | Packed QKV slice | 50.83 → 26.22 (**1.94×**) | 8.14 → 4.14 (**1.97×**) |
| `64 × 8` | Dense Q/K, strided V | 38.54 → 26.26 (**1.47×**) | 13.30 → 12.16 (**1.09×**) |

The scaling behaves exactly as expected: packed QKV slices eliminate three input copies (`1.97×` in CUDA Graph), whereas at `64 × 8` recurrent state traffic dominates and CUDA Graph speedup narrows to `1.09×` while Eager stays at `1.47×` due to fewer Python kernel launches.

### 2.2 `Triton #13196`: Batched 3D Stride Indexing for MoE MXFP Expert Quantization

When `triton_kernels` quantizes contiguous 3D MoE expert weights `[E, K, N]` along `axis=1` (`K`) into MXFP4 or MXFP8 ([`triton-lang/triton#13196`](https://github.com/triton-lang/triton/pull/13196)), the original code ran:

```python
x.storage.data.transpose(axis, -1).reshape(-1, x.shape[axis])
```

Transposing `(K, N)` produces `[E, N, K]` with `stride(0) = K * N` and `stride(1) = 1`, violating the `stride(0) == shape[1] * stride(1)` requirement for a zero-copy 2D view. The subsequent `.reshape(-1, K)` silently materializes a full copy of the entire expert weight tensor.

A back-of-the-envelope traffic count predicts the speedup immediately. For GPT-OSS-20B `gate/up` weights (`4 × 2880 × 5760` BF16 = `132.7 MB`):
- Silent transpose copy: `132.7 MB` read + `132.7 MB` write = **`265.4 MB`**;
- Actual MXFP4 quantization kernel: `132.7 MB` read + `~35 MB` packed values & scales = **`~168 MB`**.
That single `.reshape` inflates total HBM traffic from `~168 MB` to `~433 MB` (**`2.58×`**).

Adding `_downcast_to_mxfp_batched` for `axis=1` with `uint8` MXFP scales maps the expert axis `E` directly onto `tl.program_id(2)` and indexes each expert slice via `src_batch_stride`, emitting identical `y_value` and `y_scale` layouts. Measured H20 speedups (Table 2 & Figure 5(b)) track the `~2.0×–2.5×` traffic estimate closely:

| Weight Shape (`E × K × N`) | Format | CUDA Graph Base → PR (μs) | Eager Base → PR (μs) |
| :--- | :--- | ---: | ---: |
| `4 × 2880 × 5760` (GPT-OSS-20B gate/up) | MXFP4 | 764.05 → 377.70 (**2.02×**) | 814.25 → 453.09 (**1.80×**) |
| `4 × 2880 × 2880` (GPT-OSS-20B down) | MXFP4 | 385.62 → 193.25 (**2.00×**) | 436.40 → 267.08 (**1.63×**) |
| `2 × 14336 × 4096` (Mixtral-8x7B down) | MXFP4 | 1297.63 → 652.61 (**1.99×**) | 1348.96 → 725.58 (**1.86×**) |
| `4 × 2880 × 2880` (GPT-OSS-20B down) | MXFP8 | 297.38 → 119.55 (**2.49×**) | 350.81 → 195.26 (**1.80×**) |

![Zero-Copy Stride Optimizations on NVIDIA H20](../../assets/figures/en/fig5_zero_copy_speedup_h20.svg)

*Figure 5. Both panels show CUDA Graph replay latency on H20 in microseconds. The value on the right of each row gives the speedup over its baseline.*

### 2.3 `FlagGems #11108`: 2D Row-Padded ReGLU & Direct L2-Flush Contrast

`FlagGems`'s `reglu` operator ([`flagos-ai/FlagGems#11108`](https://github.com/flagos-ai/FlagGems/pull/11108)) illustrates both zero-copy stride pass-through and Part 1's L2 eviction warning.

`reglu_kernel` already accepted `stride_m` and `stride_n`, yet its Python entry point unconditionally called `input_tensor.contiguous().view(M, last_dim)`. For 2D row-padded views (`ndim == 2`, `stride(1) == 1`) whose span fits within 32-bit kernel indexing (`(M - 1) * stride(0) + last_dim <= 2**31`), passing the view directly eliminates the copy while preserving the fallback for higher-rank or wide-span inputs.

Single-H20 measurements (36/36 unit tests passed, `max_abs_diff = 0.0` vs. FP64-rounded reference):

| Shape & Dtype (2D View) | CUDA Graph No L2 Flush (μs) | CUDA Graph + 256 MiB Flush (μs) | Eager (μs) |
| :--- | ---: | ---: | ---: |
| `1024 × 8192` BF16 (row-padded) | 32.49 → 4.11 (7.91×) | 41.65 → 12.21 (**3.41×**) | 36.73 → 29.69 (1.24×) |
| `256 × 4096` BF16 (row-padded) | 5.61 → 1.43 (3.92×) | 11.64 → 6.47 (**1.80×**) | 36.97 → 29.94 (1.23×) |
| `33 × 4096` FP16 (row-padded) | 3.04 → 1.06 (2.87×) | 8.62 → 5.60 (**1.54×**) | 37.70 → 30.07 (1.25×) |
| `129 × 2050` FP32 (row-padded) | 3.26 → 1.64 (1.99×) | 8.19 → 5.93 (**1.38×**) | 36.86 → 29.81 (1.24×) |
| `1024 × 8192` BF16 (dense control) | 4.12 → 4.10 (1.00×) | 12.29 → 12.29 (**1.00×**) | 29.80 → 30.25 (0.99×) |

Compare the first two columns on `1024 × 8192` BF16 (`16 MB` < Hopper's `50 MiB` L2): skipping L2 flush lets the zero-copy kernel hit warm L2 (`4.11 μs`) and report an artificial `7.91×`, whereas flushing 256 MiB forces cold HBM reads on both sides and reveals the true **`3.41×`** HBM speedup. The dense control stays cleanly at `1.00×`.

---

## 3. Fusing Small-Batch Metadata & Scheduling Launches

Beyond removing tensor copies, Sections 3–5 cover four complementary small-batch mechanisms—fusing tiny metadata launches, specializing `K == 1` top-1 reduction, pruning redundant eager dispatch candidates, and skipping redundant zero-fill on full-overwrite workspaces (overview below; measured speedups in Figure 6).

![Removing work from small-batch decode: fuse metadata launches, specialize top-1, prune dispatch candidates, and skip redundant zero-fill](../../assets/figures/en/concept_small_batch_overhead_reduction.svg)

Before MoE grouped GEMM or custom-mask Attention executes, engines assemble tiny scheduling arrays (`block_schedule`, `packed_indptr`) weighing only hundreds of bytes to a few KB. Splitting this work across `memset` plus multi-step PyTorch ops causes launch overhead and idle CTAs to outweigh actual math at small decode batch sizes.

### 3.1 `Triton #13143`: Single-Kernel Fusion for Small-Batch MoE Ragged Metadata

`make_ragged_tensor_metadata` in `triton_kernels` ([`triton-lang/triton#13143`](https://github.com/triton-lang/triton/pull/13143)) builds per-block routing tables from device-side expert counts. Previously it launched `_ragged_tensor_metadata_memset` followed by a 2D `(n_slices, block_size_num)` grid of `_ragged_tensor_metadata_compute`. On DeepSeek-V3 (256 experts) or GPT-OSS (32 experts) at decode batch `17–64`, most experts receive zero tokens, leaving most CTAs doing empty work.

For `2 <= n_slices <= 256` and `1 <= n_total_rows <= 256` on CUDA, `_ragged_tensor_metadata_small` collapses both kernels into a single launch of `block_size_num + 1` CTAs: `pid == 0` computes prefix offsets `slice_offs`, while each remaining CTA handles one `block_size`, emitting active block indices and writing trailing `-1` sentinels in one pass. Larger batches, single-slice inputs, and HIP keep the original two-kernel path.

Single-H20 CUDA Graph median latency (26/26 tests bitwise identical, covering uniform, empty, and skewed routing):

| Routing Geometry | Tokens | Experts / Top-k | Base (μs) | PR #13143 (μs) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Mixtral-8x7B | 32 | 8 / 2 | 2.31 | 1.14 | **2.03×** |
| GPT-OSS-20B | 17 | 32 / 4 | 2.31 | 1.26 | **1.83×** |
| GPT-OSS-20B | 64 | 32 / 4 | 2.33 | 1.23 | **1.89×** |
| DeepSeek-V3 | 32 | 256 / 8 | 2.58 | 1.41 | **1.83×** |
| Extreme single-expert skew | 32 | 256 / 8 | 2.50 | 1.92 | **1.30×** |

Notice the adversarial skew row: when every token lands on one expert, a single CTA serializes all output blocks, pulling speedup down from `1.83×–2.03×` to `1.30×`. That behavior is precisely why the fused fast path caps at `n_total_rows <= 256`.

### 3.2 `FlashInfer #10444`: Single-Block `cub::BlockScan` for `segment_packbits`

In `FlashInfer`'s custom-mask attention planner ([`flashinfer-ai/flashinfer#10444`](https://github.com/flashinfer-ai/flashinfer/pull/10444)), `segment_packbits` computes byte offsets `packed_indptr` from `indptr` before allocating the bit-packed output buffer. Performing those steps via chained PyTorch tensor ops dominated runtime for `<= 128` segments.

Adding a single-block `cub::BlockScan` kernel `SegmentPackBitsIndptrKernel` in `include/flashinfer/quantization.cuh` (exposed via `csrc/quantization.cu`) handles contiguous 1D `int32`/`int64` inputs up to 128 segments in one launch, falling back to PyTorch above 128 segments. Synchronized wall-clock latency (`median / mean / p90`) on single H20 (CUDA 13.0):

| Workload | Base (μs) | PR #10444 (μs) | Speedup |
| :--- | ---: | ---: | ---: |
| `segment_packbits` (1 seg, `int32`) | 88.28 / 88.72 / 89.99 | 37.58 / 37.62 / 38.06 | **2.35×** |
| `segment_packbits` (32 seg, `int32`) | 88.02 / 88.09 / 88.57 | 37.39 / 37.37 / 37.52 | **2.35×** |
| `segment_packbits` (64 seg, `int64`) | 95.63 / 95.44 / 96.88 | 43.88 / 44.22 / 44.68 | **2.18×** |
| FA2 Ragged Custom-Mask `plan + run` (BF16, B=32) | 281.32 / 287.50 / 305.32 | 212.10 / 212.02 / 213.42 | **1.33×** |

Fusing just the offset-preparation step cuts full FlashAttention-2 custom-mask `plan + run` end-to-end latency by ~25% (`1.33×`).

---

## 4. Redundant Zero-Init Removal & Compile-Time Specialization

### 4.1 `vLLM #73278`: Replacing `torch.zeros` with `torch.empty` in AWQ Split-K

`vLLM`'s `awq_gemm_triton` ([`vllm-project/vllm#73278`](https://github.com/vllm-project/vllm/pull/73278)) allocated its Split-K partial-sum workspace with `torch.zeros((split_k_iters, M, N), ...)`. Auditing `awq_gemm_kernel` shows every Split-K CTA initializes its accumulator in registers and unconditionally stores to every masked `(M, N)` output element—even when its `split_k` slice exceeds `K` and runs zero loop iterations. The preceding `torch.zeros` merely added a redundant `cudaMemsetAsync` and full-workspace HBM write.

To guard against silent uninitialized-memory bugs on edge tiles, we added `test_gemm_overwrites_all_split_k_partials` in `tests/kernels/quantization/test_awq_triton.py` with `torch.utils.deterministic.fill_uninitialized_memory = True` (poisoning every `empty` byte with `NaN`), testing unaligned `33 × 40` shapes and empty slices (`K=64, split_k_iters=8`); all 361 unit tests pass bitwise identically.

Single-H20 latencies on Qwen2.5-7B-AWQ (FP16 activations, INT4 group-128 weights):

| Layer | Shape (`M × K × N`) | Eager Base → PR (μs) | CUDA Graph Base → PR (μs) |
| :--- | :--- | ---: | ---: |
| Attn out | `1 × 3584 × 3584` | 46.51 → 42.98 (**1.08×**) | 29.95 → 28.93 (1.04×) |
| QKV | `17 × 3584 × 4608` | 47.10 → 42.60 (**1.11×**) | 37.65 → 36.39 (1.03×) |
| Attn out | `64 × 3584 × 3584` | 59.17 → 56.05 (**1.06×**) | 54.23 → 52.26 (1.04×) |
| Unaligned + empty slices | `33 × 64 × 40` | 45.32 → 40.94 (**1.11×**) | 6.72 → 5.82 (**1.15×**) |

### 4.2 `SGLang #55711`: `K == 1` Compile-Time Specialization in Fused Top-1 Logprob

On large-vocabulary models (`vocab = 151,936`), `top_logprobs = 1` or greedy decoding is the most frequent sampling path. `SGLang`'s `_row_logsumexp_topk_kernel` ([`sgl-project/sglang#55711`](https://github.com/sgl-project/sglang/pull/55711)) ran its general multi-slot merge/sort network for all `K`, even though `K == 1` needs only a scalar `tl.max(cand_keys)` per block.

Specializing `K == 1` via `K: tl.constexpr` reduces the loop body to `kth_key = tl.maximum(kth_key, tl.max(cand_keys))` while preserving packed tie-break keys, block-skip checks, and online logsumexp normalization. All four returned tensors match bitwise, with shifted logsumexp within `rtol=1e-5, atol=1e-5` of FP64 (11/11 tests passed):

| Shape (`rows × vocab`) | Dtype | `k` | Graph + L2 Flush (μs) | Graph Speedup | Eager (μs) | Eager Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `8 × 128256` | BF16 | 1 | 36.43 → 28.74 | **1.27×** | 30.88 → 27.10 | **1.14×** |
| `64 × 151936` | BF16 | 1 | 53.34 → 37.49 | **1.42×** | 46.59 → 30.55 | **1.52×** |
| `64 × 151936` | FP32 | 1 | 56.86 → 39.33 | **1.45×** | 47.44 → 29.99 | **1.58×** |
| `256 × 151936` | BF16 | 1 | 132.61 → 74.38 | **1.78×** | 127.57 → 69.97 | **1.82×** |
| `64 × 151936` (control) | BF16 | 2 | 58.40 → 58.43 | 1.00× | 51.67 → 51.67 | 1.00× |

As batch rows increase from 8 to 256, register and instruction overhead from multi-slot merging grows, expanding specialization gains from `1.27×` to `1.78×` (Eager `1.82×`) while the `k = 2` control remains strictly `1.00×`.

---

## 5. Pruning SM90 Eager Host-Dispatch Layout Enumeration

In eager-mode small-batch FP8 GEMM, the GPU kernel can finish in `< 10 μs` while C++ host layout selection eats `3–5 μs` (20%–30% of call time).

In `DeepGEMM`'s `SM90ArchSpec::get_layout_candidates` ([`deepseek-ai/DeepGEMM#560`](https://github.com/deepseek-ai/DeepGEMM/pull/560)), enumerating `(block_m, block_n, block_k, cluster_m, cluster_n)` recomputed `get_storage_config` and `get_pipeline_config` for every `(cluster_m, cluster_n)` even though shared-memory swizzle and stage count depend only on `(block_m, block_n, block_k)`. Moreover, whenever `num_blocks <= num_sms` (single-wave execution), multicast `cluster > 1` candidates strictly lose to `1 × 1` in the cost model anyway.

Hoisting validation to `cluster = 1 × 1` before expanding valid `2 × 1` / `1 × 2` layouts (preserving exact ordering and tie-breakers) and pruning `cluster > 1` whenever `get_num_blocks(desc, layout) <= desc.num_sms` yields identical selected kernels and bitwise-exact outputs across dense and grouped GEMM suites. Single-H20 eager latencies on DeepSeek-V3 FP8 projections:

| Workload | Shape (`M × N × K`) | Base (μs) | PR #560 (μs) | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| FP8 gate/up (TP4, aligned scales) | `1 × 512 × 7168` | 15.23 | 11.65 | **1.31×** |
| FP8 gate/up (TP4) | `1 × 512 × 7168` | 22.21 | 18.68 | **1.19×** |
| FP8 gate/up | `16 × 2048 × 7168` | 21.99 | 18.47 | **1.19×** |
| FP8 gate/up (TP4) | `33 × 512 × 7168` | 19.81 | 17.68 | **1.12×** |
| FP8 gate/up (large-batch control) | `4096 × 2048 × 7168` | 460.27 | 460.18 | 1.00× |

![Small-Batch Fusion, Top-1 Specialization, Zero-Init Removal & Eager Dispatch Pruning on H20](../../assets/figures/en/fig6_small_batch_launch_fusion.svg)

---

## 6. Summary & Five-Step H20 Decode Profiling Checklist

Figure 7 collects all nine verified H20 kernel/engine PRs from Parts 1 and 2 on a single scale:

![NVIDIA H20 Measured Summary: 9 Upstream PR Speedups](../../assets/figures/en/fig7_h20_cookbook_overview_summary.svg)

When triaging a slow H20 decode `nsys` trace, working outside-in through these five checks usually catches the fastest wins first:

1. **Audit `Memcpy DtoD` and `aten::copy_`**: Trace any device copy inside a decode step back to `.contiguous()`, `transpose().reshape()`, or `einops.rearrange`, and check whether the underlying kernel already takes strides (`vLLM #72208`, `Triton #13196`, `FlagGems #11108`).
2. **Audit `cudaMemsetAsync` on scratch workspaces**: Verify whether every CTA—including empty Split-K slices and edge tiles—overwrites its full output mask; if so, switch to `torch.empty` and guard it with a `fill_uninitialized_memory=True` unit test (`vLLM #73278`).
3. **Collapse `< 5 μs` metadata launch chains**: Fuse small-batch MoE routing tables, variable-length `indptr`, and mask packing into single-launch scans capped at small batches (`Triton #13143`, `FlashInfer #10444`).
4. **Specialize dominant `K == 1` paths & prune eager dispatch**: Split `K == 1` at compile time (`SGLang #55711`) and remove redundant C++ layout validation on single-wave shapes (`DeepGEMM #560`).
5. **Verify SM90 vs. SM100 quantization routing**: Confirm SM90 decode does not fall into heavy-prefill CUTLASS fallbacks and that uneven TP sharding validates `loaded_intermediate_size` (`SGLang #54712`).

---

## Continue Reading

Once single-card decode kernels are clean, serving bottlenecks shift up to the cluster and memory-hierarchy layer: GPU KV Cache LRU thrashing on multi-session workloads, colocated Prefill-Decode interference driven by H20's 148 TFLOPS compute ceiling, PD disaggregation node ratios, and high-resolution VLM prefill walls. Part 3 examines these with real single-H20 multi-tier KV Cache measurements and per-wave traces.

Continue reading: [Part 3: Multi-Tier KV Cache, PD Sizing & System Co-Design](03_h20_kv_cache_pd_disagg_and_vlm.md)
