# LLM Inference Performance on NVIDIA H20 (SM90) — Part 3: Multi-Tier KV Cache, 24-GPU Cross-Node PD Disaggregation & System Co-Design

> Language: [简体中文](../03_h20_kv_cache_pd_disagg_and_vlm.md) | **English**

Part 3 of the *NVIDIA H20 (SM90) LLM Inference Performance Analysis* series. See [Part 1](01_h20_roofline_and_sm90_pitfalls.md) for the 14-point H20 Roofline sweep and `SGLang #54712`, and [Part 2](02_h20_decode_zero_copy_and_fusion.md) for decode hot-path kernel optimizations. All sanitized measurements—single-H20 multi-tier KV Cache request traces, 12 page-alignment runs, 5 host-RSS watermarks, plus single-node 3-GPU (8 tiers) and 3-node 24-GPU RoCE (12 tiers, 31,200 sampled requests) `SGLang + Mooncake` PD disaggregation sweeps—live in [`benchmarks/data/h20_part3_results.json`](../../benchmarks/data/h20_part3_results.json).

---

## 1. How H20's Hardware Ratio Propagates to the Serving Layer

Parts 1 and 2 pinned down both sides of a single NVIDIA H20: inside `M ≤ 32`, H20 sustains `~2.87 TB/s` of effective HBM bandwidth and decodes cleanly once wrapper copies and launch fragmentation are removed; above `M = 64` (`~47.1 FLOP/B`), compute saturates quickly around `~135 TFLOPS`.

In long-context serving, that hardware ratio amplifies three system-level bottlenecks:

1. **Working-set overflow in GPU KV Cache hurts both TTFT and colocated TPOT**: Recomputing a 4K–8K prefill on H20 takes `450–1,000 ms`. Once active multi-session prefixes exceed GPU KV capacity, GPU-only Radix Cache degrades into 0%-hit LRU thrashing, and the recomputed prefills stall concurrent decode requests on the same GPU.
2. **Prefill-Decode (PD) disaggregation ratios cannot be copied from H100 and depend tightly on prefix hit rate**: With `0.15×` the compute and `1.19×` the HBM bandwidth of H100, cold-prefix workloads tilt heavily toward prefill-rich topologies (`2P1D` / `3P1D`), whereas `~75%` prefix-affinity traffic splits cleanly between `12P12D` (peak SLO Goodput) and `16P8D` (lowest TTFT).
3. **High-resolution VLM inputs saturate H20 compute on a single image**: Thousands of visual tokens push a single forward pass straight into H20's `148 TFLOPS` ceiling and $O(N^2)$ attention wall, requiring algorithm-system co-design rather than kernel fusion alone.

We start with single-H20 multi-tier KV Cache measurements, dissect per-wave admission mechanics, page alignment, and host memory budgeting, then analyze the 3-GPU and 3-node 24-GPU RoCE `SGLang + Mooncake` PD disaggregation sweeps before closing with VLM/RL co-design.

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

## 4. Prefill-Decode Disaggregation Sizing & 3-Node `24×H20` (RoCE) Benchmarks

### 4.1 First-Order P:D Node Ratio Model (Cold vs. Prefix-Cached Traffic)

When concurrency rises or prefixes are only partially cached, colocated Prefill chunks repeatedly stall active Decode batches (the `5.8 → 36.8 ms` degradation in Section 2.3). Decoupling Prefill and Decode onto separate GPU pools isolates the two phases. For total input length $L_{\text{in}}$, prefix token hit rate $h$ (effective uncached prefill length $L_{\text{in, eff}} = (1 - h)L_{\text{in}}$), output length $L_{\text{out}}$, per-GPU prefill rate $R_P$, and per-GPU decode rate $R_D$ at the target TPOT SLO, steady-state throughput balance requires:

$$\frac{N_P}{N_D} = \frac{(1 - h)L_{\text{in}}}{L_{\text{out}}} \cdot \frac{R_D}{R_P}$$

Plugging in our measured single-H20 `Qwen2.5-7B-Instruct` BF16 prefill rate ($R_P^{\text{H20}} \approx 9.1\text{k tok/s}$ at 4K, dipping to `~8.2k tok/s` at 8K) alongside H20's `0.15×` compute / `1.19×` HBM bandwidth ratio vs. H100 shifts $N_P / N_D$ upward by **`~6×–7×`** relative to H100 (Figure 9(c)):
- **Cold-prefix workloads ($h = 0$)**: Across `ISL/OSL = 8` (`4K/512`) to `16` (`4K/256`), traffic that runs `1P2D` or `1P1D` on H100 shifts to **`2P1D`–`3P1D`** on H20;
- **Prefix-cached workloads (e.g., `cache_aware` routing at $h \approx 0.75$)**: On `4K/256`, uncached prefill drops to $L_{\text{in, eff}} \approx 1{,}024$ (effective ratio `4`), bringing steady-state throughput balance back near **`1:1` (`12P12D`)**, while **`2:1` (`16P8D`)** trades decode pool capacity for extra prefill headroom and lower TTFT queueing. Our 24-GPU sweep below verifies both regimes directly.

This also pairs naturally with Part 1's [`SGLang #54712`](https://github.com/sgl-project/sglang/pull/54712): on disaggregated MXFP4 MoE clusters running on H20, keep **`auto` (`marlin`) on Decode nodes** (`1.24×–1.28×` faster at small batch) while setting **`--moe-runner-backend flashinfer_mxfp4` explicitly on Prefill-only nodes** (higher WGMMA throughput at `M ≥ 512`).

### 4.2 3-Node `24×H20` (RoCE) and Single-Node `3×H20` Sweep (31,200 Requests)

We executed all 20 planned load tiers across both a **3-node × 8-GPU (`24×H20`) RoCE cluster** and a **single-node `3×H20` setup** (31,200 sampled requests total):
- **Stack & Interconnect**: `CUDA 13.0`, `PyTorch 2.9.1+cu130`, `SGLang 0.5.6.post2`, `sglang-router 0.3.2`, `Mooncake Transfer Engine 0.3.14`, with explicit single-RoCE-NIC binding per node;
- **Model & Engine Knobs**: `Qwen/Qwen2.5-7B-Instruct` (BF16), `page_size = 16`, `mem_fraction_static = 0.72`, `chunked_prefill_size = 2,048` on Prefill/Colocated workers, `cuda_graph_max_batch = 32` on Decode/Colocated workers, `cache_aware` prefix-affinity routing for Prefill, and round-robin Decode selection;
- **Workload & SLO Definition**: `ISL = 4,096`, `OSL = 256` across 8 prefix groups (`3,072` shared prefix tokens + `1,024` unique suffix tokens; `75%` steady-state prefix ceiling). Each tier runs a fixed arrival trace with `15 s` warmup followed by a `45 s` steady measurement window (excluding warmup-issued and post-window completions). **SLOs are `TTFT ≤ 1,500 ms` and `TPOT ≤ 50 ms/tok`**; `SLO Goodput` counts requests (or output tokens) meeting both bounds divided by `45 s`.

Table 5 and Figure 10 compare `24×Colocated`, `12P12D (1:1)`, and `16P8D (2:1)` across `16 / 32 / 48 / 64 QPS` on **24 H20 GPUs**:

| Topology (`24×H20`) | Target QPS | Completed | Actual QPS | Prefix Hit | TTFT p50 / p95 / p99 (ms) | TPOT p50 / p95 / p99 (ms) | E2E p95 (ms) | SLO Met | SLO Goodput (req/s / tok/s) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| `colocated_24gpu` | 16 | 671 | 14.91 | 75.00% | `134.5 / 196.8 / 306.4` | `11.90 / 14.32 / 15.51` | 3,824.8 | 100.00% | `14.91 / 3,817` |
| `colocated_24gpu` | 32 | 1,241 | 27.58 | 73.01% | `148.1 / 435.7 / 511.2` | `23.34 / 44.72 /` **`51.72`** | 11,774.2 | 98.23% | `27.09 / 6,935` |
| `colocated_24gpu` | 48 | 1,891 | 42.02 | 73.80% | `146.6 / 432.3 / 560.3` | `21.94 / 49.14 /` **`52.05`** | 12,873.8 | 96.09% | `40.38 / 10,337` |
| `colocated_24gpu` | 64 | 2,550 | 56.67 | 73.72% | `139.1 / 546.8 / 841.6` | `14.16 / 47.87 /` **`55.12`** | 12,604.9 | 96.16% | `54.49 / 13,949` |
| `pd_12p12d_24gpu` | 16 | 681 | 15.13 | 73.97% | `154.2 / 248.5 / 471.4` | `9.14 / 9.17 / 9.18` | 2,541.5 | **100.00%** | `15.13 / 3,874` |
| `pd_12p12d_24gpu` | 32 | 1,360 | 30.22 | 75.00% | `153.8 / 353.3 / 489.2` | `9.19 / 9.20 / 9.21` | 2,626.9 | **100.00%** | **`30.22 / 7,737`** |
| `pd_12p12d_24gpu` | 48 | 2,036 | 45.24 | 75.00% | `199.2 / 450.0 / 583.4` | `9.36 / 9.45 / 9.48` | 2,756.0 | **100.00%** | **`45.24 / 11,583`** |
| **`pd_12p12d_24gpu`** | **64** | **2,711** | **60.24** | **75.00%** | `254.8 / 613.9 / 909.5` | **`9.10 / 9.40 / 9.42`** | **2,877.4** | **100.00%** | **`60.24 / 15,423`** |
| `pd_16p8d_24gpu` | 16 | 681 | 15.13 | 75.89% | `154.2 / 243.8 / 340.1` | `9.14 / 9.19 / 9.23` | 2,533.5 | **100.00%** | `15.13 / 3,874` |
| `pd_16p8d_24gpu` | 32 | 1,358 | 30.18 | 76.40% | `154.2 /` **`270.2`** `/ 378.8` | `9.35 / 9.40 / 9.42` | 2,629.3 | **100.00%** | `30.18 / 7,726` |
| `pd_16p8d_24gpu` | 48 | 2,035 | 45.22 | 76.69% | `156.9 /` **`360.3`** `/ 496.2` | `9.33 / 9.36 / 9.38` | **2,693.5** | **100.00%** | `45.22 / 11,577` |
| **`pd_16p8d_24gpu`** | **64** | **2,641** | **58.69** | **76.64%** | **`194.7 / 466.2 / 571.8`** | `13.95 / 14.01 / 14.11` | 3,945.5 | **100.00%** | `58.69 / 15,024` |

![3-Node 24×H20 (RoCE, SGLang + Mooncake) PD Disaggregation Sweep](../../assets/figures/en/fig10_h20_pd_24gpu_roce.svg)

*Figure 10. Cross-node 24-H20 (RoCE) comparison of colocated serving against `12P12D` and `16P8D` disaggregation on `Qwen2.5-7B-Instruct` (`ISL=4,096 / OSL=256`, ~75% prefix hit, 45 s steady windows).*

Table 6 summarizes the companion **single-node `3×H20`** control sweep (`2 / 4 / 6 / 8 QPS`):

| `3×H20` Topology | Target QPS | Completed | Actual QPS | Prefix Hit | TTFT p50 / p95 (ms) | TPOT p50 / p95 / p99 (ms) | E2E p95 (ms) | SLO Goodput (req/s) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `colocated_3gpu` | 2 / 4 | `85 / 169` | `1.89 / 3.76` | `74.1% / 75.0%` | `132.9 / 138.3` · `132.8 / 136.9` | `9.99 / 10.47 / 10.55` · `10.89 / 12.65 / 14.27` | `2,804.8 / 3,364.9` | `1.89 / 3.76` |
| `colocated_3gpu` | 6 / 8 | `253 / 333` | `5.62 / 7.40` | `75.0% / 75.0%` | `133.4 / 137.4` · `132.9 / 137.5` | `12.19 / 15.41 / 15.89` · `13.76 / 16.88 / 17.89` | `4,066.9 / 4,443.7` | `5.62 / 7.40` |
| `pd_2p1d_3gpu` | 2 / 4 | `86 / 170` | `1.91 / 3.78` | `73.3% / 74.6%` | `148.8 / 152.8` · `150.7 / 155.1` | `9.17 / 9.18 / 9.19` · `9.36 / 9.36 / 9.36` | `2,493.4 / 2,542.6` | `1.91 / 3.78` |
| `pd_2p1d_3gpu` | 6 / 8 | `255 / 331` | `5.67 / 7.36` | `75.0% / 75.0%` | `150.5 / 154.8` · `154.3 / 160.7` | `9.33 / 9.33 / 9.33` · `13.99 / 14.06 / 14.07` | `2,534.1 / 3,743.0` | `5.67 / 7.36` |

Three concrete takeaways emerge from Tables 5–6:

1. **At cluster scale (`24×H20`), colocated Prefill contention breaches the 50 ms TPOT SLO from `32 QPS` onward, whereas RoCE PD disaggregation cuts tail TPOT by `74%–83%`**: Under `24×Colocated`, `TPOT p99` jumps from `15.51 ms` at `16 QPS` to **`51.72–55.12 ms`** across `32–64 QPS`, inflating `E2E p95` to **`11.77–12.87 s`**. Both `12P12D` and `16P8D` maintain **100.00% SLO compliance across every load tier**, holding `48–64 QPS` `TPOT p99` to **`9.42–9.48 ms` (`−81.8%` to `−82.9%`)** on `12P12D` and **`9.38–14.11 ms` (`−74.4%` to `−82.0%`)** on `16P8D`, while compressing `E2E p95` down to **`2.69–3.95 s` (`−68.7%` to `−79.1%`)**.
2. **With `~75%` prefix cache hit rate, `12P12D` maximizes `SLO Goodput` while `16P8D` minimizes `TTFT P95`**: Because `cache_aware` routing leaves only `~1,024` uncached prefill tokens per 4K request, Section 4.1's balance point lands near `1:1`—and `12P12D` delivers the highest **`SLO Goodput` of `60.24 req/s` (`15,423 tok/s`)** at `64 QPS` (`+10.6%` over Colocated; **`+12.0%` at `48 QPS`**: `45.24 vs 40.38 req/s`). Allocating more prefill GPUs in `16P8D` absorbs burst queueing to achieve the lowest **`TTFT p95`** across medium-to-heavy load (`270.20 ms` at `32 QPS`, **`−38.0%` vs. Colocated**; `466.19 ms` at `64 QPS`, **`−14.7%` vs. Colocated and `−24.1%` vs. `12P12D`**, with `TTFT p99` down `32.1%` / `37.1%`), while `1.5×` higher per-GPU decode concurrency across 8 Decode cards nudges `TPOT p99` from `9.42 ms` to `14.11 ms` (still `74.4%` lower than Colocated with ample 50 ms SLO headroom).
3. **At small scale / light load (`3×H20` at `2–8 QPS` or `24×H20` at `16 QPS`), Mooncake transfer overhead adds a fixed `~16–21 ms` TTFT floor**: On 3 GPUs where colocated `TPOT p99` stays below `17.9 ms`, `2P1D` still trims `TPOT p99` by `41.3% / 21.4%` (`E2E p95` by `37.7% / 15.8%`) at `6 / 8 QPS`, at the cost of `~17–23 ms` higher `TTFT` from explicit KV handoff.

### 4.3 Eliminating First-Packet `HTTP 503` Races in Multi-Node `sglang-router + Mooncake`

During initial smoke probes on both single-node `2P1D` and cross-host `1P1D`, we hit a subtle readiness race: **every worker's own `/health_generate` endpoint had already returned `HTTP 200` (weights loaded and CUDA Graphs captured), yet the very first request sent through `sglang-router` failed with `HTTP 503`**.

Router diagnostics pinpointed the cause: `sglang-router` populates its asynchronous PD worker registry on a background discovery loop, so firing traffic immediately after worker-local `/health_generate` succeeds can hit the router before any Prefill worker has entered the active pairing table. Enforcing three pre-flight gates eliminated `503` errors across all 20 single-node and 3-node tiers:
1. **Explicit port & single-RoCE-NIC isolation**: Assign distinct `--port` and `--disaggregation-bootstrap-port` values per GPU on multi-GPU hosts (never share default `8998`) and bind Mooncake explicitly to a single active RoCE interface per node;
2. **Two-stage readiness verification**: Wait for worker-local `/health_generate` `200 OK` on every P/D process, **then inspect the router's internal worker registry** to confirm all target Prefill and Decode instances are registered and healthy;
3. **Five-request routed generation gate**: Require `5/5` consecutive `512 → 16` token generations routed end-to-end through `sglang-router` to return `HTTP 200` before starting timed load.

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
| **L4 · Cluster & Co-Design** | `24×Colocated` breaches TPOT SLO at `≥32 QPS`; VLM hits 148 TFLOPS wall | Deploy RoCE PD disaggregation (`24×H20`: **`−74%` to `−83%` TPOT p99, `−69%` to `−79%` E2E p95**; at 75% prefix hit `12P12D` peaks at `60.24 req/s` Goodput while `16P8D` cuts TTFT p95 to `466 ms` / `−38.0%` at 32 QPS); apply portable pre-LLM visual token pruning; monitor async RL staleness ([`veRL #8954`](https://github.com/verl-project/verl/pull/8954)) |

---

Back to [README](../../README_en.md) · Revisit [Part 1](01_h20_roofline_and_sm90_pitfalls.md) · Revisit [Part 2](02_h20_decode_zero_copy_and_fusion.md)
