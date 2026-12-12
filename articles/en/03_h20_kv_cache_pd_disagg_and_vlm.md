# LLM Inference Performance on NVIDIA H20 (SM90) — Part 3: Multi-Tier KV Cache, PD Sizing & System Co-Design

> Language: [简体中文](../03_h20_kv_cache_pd_disagg_and_vlm.md) | **English**

Part 3 of the *NVIDIA H20 (SM90) LLM Inference Performance Analysis* series. See [Part 1](01_h20_roofline_and_sm90_pitfalls.md) for the 14-point H20 Roofline sweep and `SGLang #54712`, and [Part 2](02_h20_decode_zero_copy_and_fusion.md) for decode hot-path kernel optimizations. All sanitized raw JSON measurements (per-request TTFT/TPOT samples, 12 page-alignment runs, 5 host-RSS runs, and the 2P1D block record) live in [`benchmarks/data/h20_part3_results.json`](../../benchmarks/data/h20_part3_results.json).

---

## 1. How H20's Hardware Ratio Propagates to the Serving Layer

Parts 1 and 2 pinned down both sides of a single NVIDIA H20: inside `M ≤ 32`, H20 sustains `~2.87 TB/s` of effective HBM bandwidth and decodes cleanly once wrapper copies and launch fragmentation are removed; above `M = 64` (`~47.1 FLOP/B`), compute saturates quickly around `~135 TFLOPS`.

In long-context serving, that hardware ratio amplifies three system-level bottlenecks:

1. **Working-set overflow in GPU KV Cache hurts both TTFT and colocated TPOT**: Recomputing a 4K–8K prefill on H20 takes `450–1,000 ms`. Once active multi-session prefixes exceed GPU KV capacity, GPU-only Radix Cache degrades into 0%-hit LRU thrashing, and the recomputed prefills stall concurrent decode requests on the same GPU.
2. **Prefill-Decode (PD) disaggregation ratios cannot be copied from H100**: With `0.15×` the compute and `1.19×` the HBM bandwidth of H100, balanced H20 clusters shift heavily toward prefill-rich topologies (`2P1D` / `3P1D`).
3. **High-resolution VLM inputs saturate H20 compute on a single image**: Thousands of visual tokens push a single forward pass straight into H20's `148 TFLOPS` ceiling and $O(N^2)$ attention wall, requiring algorithm-system co-design rather than kernel fusion alone.

We start with single-H20 multi-tier KV Cache measurements, dissect the exact per-wave admission mechanics from the raw request traces, and work upward to page alignment, host memory budgeting, PD sizing, and VLM/RL co-design.

---

## 2. Multi-Tier KV Cache (GPU + Host DRAM) Under Working-Set Overflow

### 2.1 Capacity Math & Benchmark Setup

All runs execute on a single NVIDIA H20 (96 GB HBM3, CUDA 12.8, PyTorch 2.9.1+cu128, SGLang 0.5.6.post2, Mooncake Transfer Engine 0.3.14) serving `Qwen/Qwen2.5-7B-Instruct` (BF16) with Chunked Prefill (`chunked_prefill_size = 2,048`) and CUDA Graph (`max_batch = 32`).

Exact KV footprint accounting for `Qwen2.5-7B-Instruct` (28 layers, GQA 4 KV heads, `head_dim = 128`, BF16):

$$28 \times 4 \times 128 \times 2\text{ (K+V)} \times 2\text{ B} = 57{,}344\text{ B} = 56\text{ KiB/token}$$

That immediately sets the physical budget:
- One `4,096`-token prompt occupies **`224 MiB`** of KV cache; one `8,192`-token prompt occupies **`448 MiB`**;
- We cap single-GPU KV capacity at **`max_total_tokens = 24,576`** (`mem_fraction_static = 0.55`, `~1.31 GiB` KV HBM) to reproduce the realistic multi-tenant regime where active prefixes exceed GPU KV capacity;
- The second-tier Host DRAM pool is configured at **`8 GiB`** (SGLang HiCache, `page_size = 16`), holding up to **`~149,800` tokens**—enough to absorb the full active working set.

Two synthetic long-prefix working sets are primed in order and then replayed in **3-request concurrent waves**:
- **4K suite (`ISL = 4,096`, `OSL = 32`)**: 12 distinct prefixes totaling `48,768 tokens` (`~2.60 GiB`, `2.0×` GPU KV cap);
- **8K suite (`ISL = 8,192`, `OSL = 32`)**: 8 distinct prefixes totaling `65,280 tokens` (`~3.49 GiB`, `2.7×` GPU KV cap).

We compare `baseline` (prefix cache disabled), `gpu_only` (GPU Radix Cache only), and `gpu_host` (GPU + 8 GiB Host DRAM).

### 2.2 Core Results: Joint TTFT Drop & Colocated TPOT Relief

Table 1 and Figure 8 report end-to-end latencies (including client-to-server queueing):

| Cache Mode | ISL | Working Set (tok) | Token Hit Rate | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | Peak Host RSS (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 4,096 | 48,768 | 0.00% | 899.72 | 1,332.10 | 19.77 | 34.02 | 39.65 |
| `gpu_only` | 4,096 | 48,768 | 0.00% | 904.65 | 1,336.73 | 19.77 | 34.01 | 16.20 |
| **`gpu_host` (8 GiB)** | **4,096** | **48,768** | **99.22%** | **288.14** | **383.03** | **5.79** | **5.87** | **23.64** |
| `baseline` | 8,192 | 65,280 | 0.00% | 1,950.89 | 3,111.79 | 5.91 | 36.80 | 39.65 |
| `gpu_only` | 8,192 | 65,280 | 0.00% | 1,951.76 | 3,111.68 | 5.92 | 36.82 | 16.20 |
| **`gpu_host` (8 GiB)** | **8,192** | **65,280** | **99.61%** | **413.74** | **804.72** | **5.86** | **5.94** | **23.64** |

![Single-H20 Multi-Tier KV Cache: TTFT Drop and Prefill-Decode TPOT Relief](../../assets/figures/en/fig8_h20_kv_cache_multitier.svg)

*Figure 8. SGLang serving Qwen2.5-7B-Instruct in BF16 on one H20. The 4K and 8K labels give input lengths. The baseline has no prefix cache.*

First, once the active working set exceeds GPU capacity, **`gpu_only` collapses to 0.00% hit rate**: sequential replay evicts every prefix from the `24,576`-token LRU pool before its next reuse, leaving `gpu_only` indistinguishable from disabling caching altogether (`904.65 vs 899.72 ms`, `1,951.76 vs 1,950.89 ms`).

Second, adding 8 GiB of Host DRAM transforms both prefill and decode latency. Moving `224 MiB` (4K) or `448 MiB` (8K) over PCIe Gen4/Gen5 H2D requires only `~5–18 ms` of wire time (plus metadata lookup, page gather, 3-way concurrency overhead, and 32 unshared suffix tokens), far cheaper than recomputing BF16 prefill on H20's `148 TFLOPS`:
- **4K (`4,064 / 4,096 = 99.22%` hit)**: TTFT p50 drops **68.0%** (`899.72 → 288.14 ms`), p95 drops **71.2%** (`1,332.10 → 383.03 ms`);
- **8K (`8,160 / 8,192 = 99.61%` hit)**: TTFT p50 drops **78.8%** (`1,950.89 → 413.74 ms`), p95 drops **74.1%** (`3,111.79 → 804.72 ms`).

### 2.3 Per-Wave Forensics: Why `TPOT p50` Is `19.77 ms` on 4K, `5.91 ms` on 8K, Yet `p95` Is `34–37 ms` on Both

Looking closely at the raw per-request arrays in `benchmarks/data/h20_part3_results.json` resolves an otherwise puzzling discrepancy—why `baseline_8192` shows a calm `5.91 ms` TPOT median despite a `36.80 ms` TPOT p95, and why `gpu_host_8192` jumps from `413.7 ms` TTFT p50 to `804.7 ms` p95:

| Suite | Wave Req 1 (TTFT / TPOT) | Wave Req 2 (TTFT / TPOT) | Wave Req 3 (TTFT / TPOT) | Admission & Contention Mechanics |
| :--- | :---: | :---: | :---: | :--- |
| `baseline_4096` (4 waves × 3) | `458.6 ms` / **`34.01 ms`** | `899.7 ms` / **`19.77 ms`** | `1,331.4 ms` / `5.83 ms` | All 3 fit (`3 × 4,128 = 12,384 < 24,576`). Req 1 decode stalls behind Req 2 + Req 3 prefills (~5.8× slower); Req 2 stalls behind Req 3 (~3.4× slower). |
| `gpu_host_4096` (4 waves × 3) | `286.4 ms` / **`5.85 ms`** | `288.4 ms` / **`5.77 ms`** | `288.2 ms` / **`5.77 ms`** | Only 32 suffix tokens prefilled; zero long prefill contention. Wave 1 warms at `381–383 ms`; waves 2–4 hold flat at `~287 ms` / `~5.8 ms`. |
| `baseline_8192` (2 × 3 + 1 × 2) | `996.9 ms` / **`36.79 ms`** | `1,953.6 ms` / `5.91 ms` | `3,111.1 ms` / `5.64 ms` | **3 requests need `3 × 8,224 = 24,672 > 24,576`** (96 tokens over pool!). Req 3 waits in queue; Req 1 stalls 6.3× during Req 2's prefill, then Req 2 decodes uncontended before Req 3 can enter—pulling median TPOT down to `5.91 ms`. |
| `gpu_host_8192` (2 × 3 + 1 × 2) | `411.9 ms` / **`5.91 ms`** | `412.9 ms` / **`5.86 ms`** | **`803.0 ms`** / **`5.56 ms`** | Same `24,672 > 24,576` capacity gate holds every 3rd request (`req[2], req[5]`) until the first two free KV slots, doubling its TTFT to `~800 ms` while keeping all TPOTs clean at `5.55–5.96 ms`. |

Two practical lessons stand out:
1. **Host DRAM caching yields a major second-order win on H20 by removing colocated Prefill-Decode interference**, cutting TPOT p95 by **82.7%** (`34.02 → 5.87 ms`) at 4K and **83.8%** (`36.80 → 5.94 ms`) at 8K.
2. **Missing the GPU KV pool budget by even 96 tokens creates a hard `2×` tail-latency cliff** (`413 → 805 ms`). Production sizing should always budget `target_concurrency × (ISL + OSL)` rounded up to full page multiples with explicit headroom.

---

## 3. Page Alignment, Host Memory Watermarks & Distributed Lease Failures

### 3.1 Off-by-One Page Boundary Sensitivity (`page_size = 16` vs. `64`)

Testing `page_size = 16` and `64` at aligned lengths `512`, `2,048`, and `4,096` against `L - 1` (each with 32 unshared suffix tokens) produces the 12-row alignment table below (Figure 9(a)):

| `page_size` | Nominal `L` | Actual Prefix (`L / L-1`) | Cached Tokens | Token Hit Rate | Off-by-One Drop | TTFT p50 (ms) |
| ---: | ---: | :---: | :---: | :---: | ---: | :---: |
| 16 | 512 | `512 / 511` | `512 / 496` | `94.12% → 91.34%` | −2.77 pp (15 tok lost) | `122.24 / 37.90` |
| 16 | 2,048 | `2,048 / 2,047` | `2,048 / 2,032` | `98.46% → 97.74%` | −0.72 pp (15 tok lost) | `35.82 / 121.98` |
| 16 | 4,096 | `4,096 / 4,095` | `4,096 / 4,080` | `99.22% → 98.86%` | −0.36 pp (15 tok lost) | `36.50 / 39.47` |
| 64 | 512 | `512 / 511` | `512 / 448` | `94.12% → 82.50%` | **−11.61 pp (63 tok lost)** | `205.78 / 144.14` |
| 64 | 2,048 | `2,048 / 2,047` | `2,048 / 1,984` | `98.46% → 95.43%` | **−3.03 pp (63 tok lost)** | `121.46 / 119.73` |
| 64 | 4,096 | `4,096 / 4,095` | `4,096 / 4,032` | `99.22% → 97.70%` | **−1.53 pp (63 tok lost)** | `34.87 / 47.98` |

Table 3 and Figure 9(a) use unrounded hit rates to calculate the loss in percentage points.

> Note: With 4 samples per cell, individual TTFTs fluctuate depending on whether the first batch pulls from Host DRAM or hits hot GPU RadixTree pages; the deterministic invariant is exact cached tokens $\lfloor L / P \rfloor \cdot P$.

Falling 1 token short of a page boundary invalidates up to `P - 1` tokens, making `page_size = 64` suffer **`63 / 15 = 4.2×`** steeper boundary loss than `page_size = 16`. Use `page_size = 64` only when stable prefixes are long (several thousand tokens) and padded/trimmed to multiples of 64; keep `page_size = 16` for shorter or dynamically templated prompts.

### 3.2 Host DRAM Quota vs. Cold-Start RSS

Table 4 and Figure 9(b) show process-tree cold-start and full-run peak RSS (summed across worker processes, which may double-count shared pages):

| Config | Host Quota (GiB) | `page_size` | Cold-Start Peak RSS (GiB) | Full-Run Peak RSS (GiB) |
| :--- | ---: | ---: | ---: | ---: |
| `gpu_only` | 0 | 16 | 6.72 | 16.20 |
| `gpu_host` | 8 | 16 | 11.84 | 23.64 |
| `layout64` | 8 | 64 | 11.89 | 23.66 |
| `rss_more` (startup-only) | 16 | 16 | **19.34** | — |

Two facts stand out: `page_size = 16` vs. `64` has negligible RSS impact (`11.84 vs 11.89 GiB` startup; `23.64 vs 23.66 GiB` peak), whereas doubling Host DRAM quota from `8 → 16 GiB` lifts cold-start RSS by **`+7.50 GiB`** (nearly 1:1). Leaving oversized default host-cache reservations (hundreds of GiB to 1 TiB) inside memory-capped containers reliably triggers cold-start OOM kills during weight loading; always size host cache backward from `cgroup_limit - model_load_peak_rss - safety_headroom`.

![Page Alignment Sensitivity, Host RSS Watermarks & H20 P:D Ratio Model](../../assets/figures/en/fig9_h20_page_rss_and_pd_sizing.svg)

*Figure 9. Panels (a) and (b) report measurements on one H20. Panel (c) estimates the prefill-to-decode GPU ratio with a first-order model.*

### 3.3 Silent Lease Expiration & Health-Check False Positives in External KV Clusters

Scaling KV caching out to multi-node sharded stores (LMCache / Mooncake) introduces a subtle production failure mode: **all `/health` checks stay green while prefix hit rate collapses to 0%**.

To limit control-plane overhead, some sharded KV backends renew shard TTL leases (e.g., `3,600 s`) only on actual data-plane reads/writes that exceed a full chunk threshold (e.g., `256` or `1,024` tokens). During quiet off-peak periods with only short prompts, `/health` keeps returning 200 (false positive) while all shard registrations expire and get evicted—forcing peak-hour long prompts to fall back to full GPU recomputation.

Three safeguards eliminate this class of outage:
- Run periodic **data-plane keepalive probes** with a prefix slightly longer than the chunk threshold (e.g., `chunk_size + 10%`) to renew all shard leases;
- Alert directly on **`prefix_token_hit_rate`**, not just HTTP 200 liveness;
- Cap per-shard host memory reservations using Section 3.2's cold-start RSS budget and stagger rolling restarts.

---

## 4. Prefill-Decode Disaggregation Sizing on H20 & 3-GPU `2P1D` Field Notes

### 4.1 First-Order P:D Node Ratio Model

For cold-prefix long-context traffic where caching cannot prevent recomputation, decoupling Prefill and Decode onto separate pools removes the `5.8 → 36.8 ms` colocated interference seen in Section 2.3. For input length $L_{\text{in}}$, output length $L_{\text{out}}$, per-GPU prefill rate $R_P$, and per-GPU decode rate $R_D$ at the target TPOT SLO, throughput balance requires:

$$\frac{N_P}{N_D} = \frac{L_{\text{in}}}{L_{\text{out}}} \cdot \frac{R_D}{R_P}$$

Plugging in our measured single-H20 `Qwen2.5-7B-Instruct` BF16 prefill rate ($R_P^{\text{H20}} \approx 9.1\text{k tok/s}$ at 4K, dipping to `~8.2k tok/s` at 8K) alongside H20's `0.15×` compute / `1.19×` HBM bandwidth ratio vs. H100 shifts the required $N_P / N_D$ ratio upward by **`~6×–7×`** relative to H100 (Figure 9(c)). Across `ISL/OSL = 8` (`4K/512`) to `16` (`4K/256`), workloads that run `1P2D` or `1P1D` on H100 require **`2P1D` to `3P1D`** on H20.

This also pairs cleanly with Part 1's [`SGLang #54712`](https://github.com/sgl-project/sglang/pull/54712): on disaggregated MXFP4 MoE clusters running on H20, keep **`auto` (`marlin`) on Decode nodes** (`1.24×–1.28×` faster at low batch) while setting **`--moe-runner-backend flashinfer_mxfp4` explicitly on Prefill-only nodes** (higher WGMMA throughput at `M ≥ 512`).

### 4.2 3-GPU H20 `2P1D` Deployment Notes (`HTTP 503` Record)

We also deployed a 3-GPU exclusive `2P1D` topology on H20 (`SGLang 0.5.6.post2`, `SGLang Router 0.3.2`, `Mooncake 0.3.14`, `Qwen/Qwen2.5-7B-Instruct` BF16, `ISL=4,096 / OSL=256`):
- **Passed**: All three workers (2P + 1D) and Mooncake transfer initialization came up cleanly, and **single-request 2P1D smoke generation passed**;
- **Blocked**: The first steady-load request routed through `sglang-router` returned **`HTTP 503`**. Because the exclusive multi-GPU slot returned to higher-priority training work before a second debug pass, we omit unmeasured PD throughput curves here and record the exact status in `experiments.A` of [`h20_part3_results.json`](../../benchmarks/data/h20_part3_results.json).

For teams standing up `SGLang Router + Mooncake` PD benchmarks on H20, three pre-flight gates prevent wasted runs:
1. Verify CUDA 12/13 runtime library alignment (`libnvrtc.so.12` / cuBLAS) with an isolated kernel import check before launching multi-GPU workers;
2. Gate load generation on Router-side `healthy` status across all P/D workers **plus** three consecutive 200 responses through the Router itself;
3. Always capture Router `stderr` alongside Mooncake handshake logs on `503` to separate worker registration races from bootstrap-queue backpressure.

---

## 5. Algorithm-System Co-Design: VLM Prefill Walls & Async RL Telemetry

### 5.1 High-Resolution VLM Prefill Walls on H20

High-resolution images or video frames turn a single multimodal request into `1,500–4,000+` visual tokens—pushing H20 well past its `~47 FLOP/B` ridge into compute-bound FFN execution (`135–148 TFLOPS`) plus $O(N^2)$ attention, while inflating per-request KV Cache with redundant background patches.

At that point, kernel fusion alone cannot defeat $O(N^2)$ scaling. Moving **training-free visual token pruning** ahead of the LLM backbone (combining local spatial redundancy scoring, GPU-vectorized greedy selection, and cross-layer budget reallocation) cuts both Prefill FLOPs and KV Cache memory directly at the source. Implementing the selection step with pure GPU tensor vectorization (avoiding vendor-specific assembly or complex control flow) also keeps the optimization portable from NVIDIA H20 to domestic heterogeneous accelerators without rewriting custom kernels.

### 5.2 Async RL Post-Training: Rollout Staleness Telemetry (`veRL #8954`)

In modern RLHF / GRPO / DAPO training pipelines, inference engines (`vLLM` / `SGLang`) serve as the rollout generator while policy updates run asynchronously to keep H20 clusters utilized. When rollout queues back up or weight syncs lag, stale trajectories silently get clipped away by PPO—leaving GPU utilization high while effective training progress drops. In [`verl-project/verl#8954`](https://github.com/verl-project/verl/pull/8954) (under review), we added explicit staleness-step and silent PPO clipping rate telemetry/alerts so mixed training-inference clusters surface synchronization drift immediately.

---

## 6. Full-Series H20 Optimization Decision Table

| Layer | H20 Hardware / System Trait | Priority Actions & Empirical References |
| :--- | :--- | :--- |
| **L1 · Arch & Backend Routing** | SM90 lacks native FP4 TC; empirical BF16 ridge `~47.1 FLOP/B` (`M=32→64`) | Route SM90 MXFP4 decode to W4A16-tuned kernels ([`SGLang #54712`](https://github.com/sgl-project/sglang/pull/54712), merged, `1.24×–1.28×` TP4); keep CUTLASS SM90 for heavy prefill |
| **L2 · Decode Hot Path** | `M ≤ 32` is HBM/launch-bound (`~2.87 TB/s` effective I/O) | Strip `Memcpy DtoD` (`vLLM #72208`, `Triton #13196`, `FlagGems #11108`), redundant `zeros` (`vLLM #73278`), metadata chains (`Triton #13143`, `FlashInfer #10444`), `K==1` merge loops (`SGLang #55711`), and eager dispatch bloat (`DeepGEMM #560`); verify with 256 MiB L2 flush + ABBAAB |
| **L3 · Multi-Tier KV & Sizing** | Working-set overflow causes LRU thrashing and 6× colocated TPOT stalls | Enable GPU + Host DRAM caching (`−68.0% / −78.8%` TTFT p50, `−82.7% / −83.8%` TPOT p95); align stable prefixes to `page_size`; cap Host quota via 1:1 cold-start RSS; use >chunk-size data-plane keepalive probes |
| **L4 · Cluster & Co-Design** | Cold long-context shifts `N_P / N_D` toward Prefill; VLM hits 148 TFLOPS wall | Provision prefill-heavy PD ratios (`2P1D`/`3P1D`) with asymmetric P/D backends; apply portable pre-LLM visual token pruning for VLM; monitor async RL staleness ([`veRL #8954`](https://github.com/verl-project/verl/pull/8954)) |

---

Back to [README](../../README_en.md) · Revisit [Part 1](01_h20_roofline_and_sm90_pitfalls.md) · Revisit [Part 2](02_h20_decode_zero_copy_and_fusion.md)
