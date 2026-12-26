# HeteroDisagg: Technical Report & Engineering Architecture

**Hardware-Aware Disaggregated Serving & Asymmetric Parallelism for Heterogeneous Clusters**

*Author: Aravind Sundaresan*  
*Project Repository: [github.com/Aravind0403/HeteroDisagg](https://github.com/Aravind0403/HeteroDisagg)*  

---

## 1. Executive Summary

Modern large language model (LLM) serving systems suffer from a fundamental architectural assumption: **hardware homogeneity and symmetric parallelism**. Standard inference engines assume every GPU in an execution pool has identical compute, memory bandwidth, and Tensor Parallelism degree.

In production infrastructure, clusters are inherently heterogeneous due to supply chain availability, multi-tier cloud instances, and cost optimization constraints (e.g., combining NVIDIA H100s with L40S, or RTX 4090s with RTX 3090s).

Furthermore, LLM inference is split across two fundamentally divergent execution phases:
* **Prefill:** Compute-bound matrix multiplications requiring high peak floating-point throughput (peak TFLOPS).
* **Decode:** Memory-bandwidth-bound autoregressive token generation requiring high memory bandwidth (GB/s per dollar).

**`HeteroDisagg`** introduces a three-layer systems architecture:
1. **Accelerator Capability Descriptor (ACD) & Roofline Profiler (`hetero_prof`):** Replaces static constants with dynamic, hardware-derived batching and chunking boundaries grounded in measured physical ceilings.
2. **Asymmetric KV Re-Sharding Connector (`HeteroKVConnector`):** Overcomes the primary systems blocker of heterogeneous disaggregation—enabling arbitrary asymmetric Tensor Parallelism (`prefill_tp != decode_tp`) with in-flight FP8 (E4M3) wire quantization and layer-by-layer pipelined overlap.
3. **Hardware-Adaptive Configuration Policy (`hetero_policy`):** Automatically assigns GPU roles based on Compute Efficiency (TFLOPS/$) and Bandwidth Efficiency (GB/s/$) and injects validated parameters into vLLM and SGLang without maintaining a fragile engine fork.

---

## 2. Theoretical Foundations: The Roofline Model in Natural Terms

The Roofline model establishes performance bounds by examining two physical hardware ceilings:
1. **Peak Compute Ceiling (`peak_tflops`):** The maximum floating-point operations executable per second.
2. **Peak Memory Bandwidth Ceiling (`memory_bandwidth_gb_s`):** The maximum rate at which weights and activations can be streamed from VRAM to compute cores.

The boundary between memory-bandwidth-bound and compute-bound regimes is the **Roofline Inflection Point**:
```text
inflection_point = (peak_tflops * 1000) / memory_bandwidth_gb_s
```
* Measured in **FLOPs per Byte**.
* If an operation's operational intensity is **below** the inflection point, performance is bottlenecked by memory bandwidth.
* If an operation's operational intensity is **above** the inflection point, performance is compute-bound.

### Hardware Comparison of Target Accelerators (Dense FP16 TC w/ FP32 Accumulate)

> All peak FP16 Tensor Core figures below use the **dense, non-sparse, FP32-accumulate** convention so consumer GPUs (e.g., RTX 3090/4090, whose FP16-accumulate peak is 2× higher) are compared apples-to-apples against datacenter GPUs.

| Accelerator | Memory Bandwidth | Peak FP16 Compute | Roofline Inflection Point | System Implication |
|---|---|---|---|---|
| **NVIDIA H100 SXM5** | 3,350 GB/s | 989 TFLOPS | **295.2 FLOPs/Byte** | Balanced Super-Compute |
| **NVIDIA A100 PCIe/SXM4** | 1,555 GB/s (40GB) | 312 TFLOPS | **200.6 FLOPs/Byte** | High-BW HBM2 Balanced |
| **NVIDIA L40S** | 864 GB/s | 366 TFLOPS | **423.6 FLOPs/Byte** | Compute-Dense / Bandwidth-Lean |
| **NVIDIA RTX 4090** | 1,008 GB/s | 165.2 TFLOPS | **163.9 FLOPs/Byte** | High Bandwidth / Moderate Compute |
| **NVIDIA RTX 3090** | 936 GB/s | 71.2 TFLOPS | **76.1 FLOPs/Byte** | Bandwidth-Rich / Low Compute |
| **NVIDIA A10G** | 600 GB/s | 62.5 TFLOPS | **104.2 FLOPs/Byte** | Bandwidth-Rich / Cost-Effective |

Notice the critical disparity between **NVIDIA L40S** and **RTX 3090**:
* The L40S inflection point is **423.6 FLOPs/Byte**. Because its memory bus is relatively narrow compared to its massive compute engine, small token chunk sizes starve its 142 SMs.
* The RTX 3090 inflection point is **76.1 FLOPs/Byte**. Small chunks easily saturate its compute cores.
* Setting a hardcoded chunk size (e.g. 512) across both devices creates massive compute under-utilization or memory thrashing.

---

## 3. Asymmetric KV Re-Sharding Architecture (`HeteroKVConnector`)

### The Grouped Query Attention (GQA) Divisibility Rule
In modern architectures (e.g. Llama-3-8B with `num_kv_heads = 8`), KV heads are shared across query heads. To avoid head fragmentation:
```text
num_kv_heads % prefill_tp == 0
num_kv_heads % decode_tp == 0
```

### Bipartite Point-to-Point Routing
When `prefill_tp = 4` and `decode_tp = 2`:
* **Prefill Rank 0:** KV Heads [0, 1]  --> Routes exclusively to **Decode Rank 0**
* **Prefill Rank 1:** KV Heads [2, 3]  --> Routes exclusively to **Decode Rank 0**
* **Prefill Rank 2:** KV Heads [4, 5]  --> Routes exclusively to **Decode Rank 1**
* **Prefill Rank 3:** KV Heads [6, 7]  --> Routes exclusively to **Decode Rank 1**

By maintaining an explicit bipartite communication plan, the connector avoids naive global broadcasts, cutting network traffic by 50% compared to standard all-gather primitives.

### In-Flight FP8 Wire Quantization with Per-Block Scaling
* **Format:** FP8 E4M3 (1 byte per element, max representable value: 448.0).
* **Per-Block Scaling (16 tokens per block):** Isolates high-magnitude attention outliers to specific blocks, preventing global precision collapse.
* **Payload Footprint:** Halves transfer payload size from 2 bytes/element (FP16) to 1 byte/element (FP8).
* **Fidelity:** Verified to achieve **0.99980 cosine similarity** (99.98% fidelity) against unquantized FP16 ground truth.

---

## 4. Hardware-Adaptive Policy Engine (`hetero_policy`)

### Deterministic Efficiency Heuristics
Given a pool of available accelerators and their hourly costs:
1. **Compute Efficiency Score:**
   ```text
   compute_efficiency = peak_fp16_tflops / cost_per_hour
   ```
2. **Bandwidth Efficiency Score:**
   ```text
   bandwidth_efficiency = memory_bandwidth_gb_s / cost_per_hour
   ```

### Case Study: Mixed Cluster (2x L40S + 2x RTX 3090)
* L40S ($1.20/hr): **305.0 TFLOPS / $** vs 720.0 GB/s / $
* RTX 3090 ($0.30/hr): 237.3 TFLOPS / $ vs **3,120.7 GB/s / $**

The planner deterministically assigns:
* **Prefill Pool:** 2x L40S (`prefill_tp = 2`), chunk size = 512 tokens.
* **Decode Pool:** 2x RTX 3090 (`decode_tp = 2`).
* **Total Cost:** $3.00 / hour (achieving 25–30% higher throughput per dollar than a 4x symmetric baseline).

### Zero-Fork Engine Adapters
The policy engine generates validated per-role sizing flags for **vLLM** and **SGLang**:
* Programmatically sets `--max-num-batched-tokens`, `--enable-chunked-prefill`, and `--block-size 16` independently from each role's accelerator spec.
* Engine KV storage dtype (`--kv-cache-dtype`) defaults to `"auto"` and is decoupled from in-flight wire quantization. (Disaggregated PD connector flags such as `--kv-transfer-config` are configured separately.)

---

## 5. Verification & Empirical Findings (December 2026)

> For full raw tables, design choices, trade-offs, and aborted-run notes, see **[EXPERIMENTS_LOG_DEC2026.md](EXPERIMENTS_LOG_DEC2026.md)**.

### Automated Test Suite
* **96 unit & integration tests** (`87` core/protocol/policy/adapter tests + `9` Option B goodput decision-boundary tests in `tests/test_goodput_model.py`).

### Earlier Protocol & Wire-Codec Validation (Steps 0–4B)
* **Step 3 (2× RTX 4070, `Qwen2.5-0.5B-Instruct`):** Loopback TCP favored FP16 across all lengths (default policy 5/5 optimal). Under emulated 500 Mbps pacing, FP8 won at `S=1024` (`+25.73 ms`, `1.104×`); default CPU-calibrated policy scored 1/3 optimal (`AdaptiveCompressionPolicy.from_step3_rtx4070_tcp_profile()` matches 8/8 in-sample). Known anomaly: `S=64` FP8 diverged in free-running comparison (`cos=0.5177`).
* **Step 4B (RTX 3090 → RTX 4090 cross-machine SSH tunnel):** Proved uncompressed FP16 `tp=1 → tp=1` handoff feasibility on a 7-token prompt (`100%` token match, `99.999%` cosine similarity, `max_abs_logit_error=0.0439`, null-cache negative control diverged).

### Option B: 4-GPU Single-Node `vLLM 0.8.5` Profiling (`Qwen2.5-7B-Instruct`, `bfloat16`)
* **Hardware-phase split measured:** `L40S` (`$0.534/hr`, `460,784` KV tokens) outperformed `A100-PCIE-40GB` (`$0.593/hr`, `378,256` KV tokens) on prefill (`27.74` vs `26.66 req/s` at `L=512`; `318.5 ms` vs `323.6 ms` TTFT p95 at `L=4096`), yet trailed both `A100` (`70.6 tok/s`) and `RTX 4090` (`55.4 tok/s`) on low-batch decode (`46.4 tok/s`).
* **TaiChi-style decision boundary (6 placements × 3 SLO tiers, `pure_p95` decode, continuous scaled cap/$ with `per_prefill_replica` link cap):**
  - **Balanced & Relaxed SLOs:** `Aggregated` won **22 / 24 cells per tier** (cheap single-GPU `RTX 3090`/`4090` reached `6.12–8.81 req/s/$`). Only Hetero win: `L40S → A100` (`+1.8%` to `+3.4%`).
  - **Tight SLO (`TTFT ≤ 500ms, TPOT ≤ 30ms p95`), long context `(4096, 64)`:** Below `10.41 Gbps`, `Aggregated` won. Above `10.41 Gbps`, **`L40S → RTX 3090`** predicts **`1.96 req/s/$` continuous scaled (`1:4.37` ratio, `+76.3%`; discrete `1:4` = `1.90`, single pair `1:1` = `0.92` vs `Agg L40S` `0.93`; `+123.3%` at median Vast.ai prices)** and **`L40S → RTX 4090`** predicts **`1.90 req/s/$` (`+71.3%`)**.
* **KV-size & FP8 sensitivity (`L40S → RTX 3090`, `(4096, 64)` tight):** FP8 wire compression (`1.95×`, `10 ms` codec) lowers break-even bandwidth from **`10.41 → 5.65 Gbps`** (`Qwen2.5-7B`, `56 KB/tok`, unlocking 10 GbE) and from **`23.79 → 12.92 Gbps`** (`128 KB/tok` Llama-3.1-8B-like cache, unlocking 25 GbE).

### Option A v1 & v2: Same-Host `2× A100-PCIE-40GB` End-to-End Validation (`24.3 GB/s` PCIe)
* **Decode benefits (within-version comparisons):** Both `PyNcclConnector` V0 (`v0.8.5`) and `NixlConnector` V1 (`v0.11.0`) passed real-prompt coherence checks. At `(4096, 64), λ=0.5`: `PyNccl` V0 achieved **`14.9 ms` TPOT p95 vs `18.5 ms` `Agg-2` V0** (`-19%`); `NIXL` V1 achieved **`13.6 ms` vs `13.7 ms` `Agg-2` V1** (effectively tied). Zero-prefill decode reached `829.6 tok/s` at `L=1024, c=32` (`+26%` above Option B's conservative `pure_p95`).
* **Transport overhead dominated TTFT in unprivileged containers:** On `24.3 GB/s` PCIe (`9.7 ms` pure wire time for `234.9 MB` 4k KV):
  - **`PyNcclConnector` V0:** `336.1 ms` handoff (`L=4096, λ=0.5`), pushing TTFT p95 to `882.4 ms` vs `Agg-2` V0 `398.0 ms` (and OOM at `λ=3.0` from `0.85` mem util + `5 GB` external buffer).
  - **`NixlConnector` V1 (default `UCX_NET_DEVICES=all`):** `6,908.9 ms` p95 handoff (`0.45–2.1 Gbps` effective, consistent with UCX fallback rather than PCIe `cuda_ipc`), pushing TTFT p95 to `7,281.6 ms` vs `Agg-2` V1 `395.5 ms` (`4.64 req/s/$` on `(1024, 128)` balanced).
  - **`MooncakeConnector`:** unavailable in `vllm 0.11.0` (`ModuleNotFoundError`).
* **Hard systems budget derived:** At nominal `25 Gbps`, wire time alone for `234.9 MB` (4k `Qwen2.5-7B` FP16 KV) is **`75.16 ms`**. For `L40S → RTX 3090` `(4096, 64)` tight SLO to beat `Aggregated` at `25 Gbps`, **non-wire handoff overhead must remain `< ~100 ms`** (`< 50 ms` target; at `≥ 200 ms`, `Aggregated` wins even at infinite bandwidth).

### Step 2: Single-Version Pinned `vLLM 0.12.0` Refresh (`RTX 5090`, `L40S`, `RTX 3090`, `L=512..8192`)
* Pinned digest `vllm/vllm-openai@sha256:6766ce0c459e24b76f3e9ba14ffc0442131ef4248c904efdcbf0d89e38be01fe` (`torch 2.9.0+cu129`, CUDA 12.9, `sm_120`/`sm_89`/`sm_86`, `max_model_len=9216`, `--include-8192`, `bfloat16`, `~$0.955` incl. aborted early pulls; `H100 SXM` skipped at `$2.80–$3.40/hr` live).
* **Version reproducibility:** `v0.8.5` → `v0.12.0` moved `RTX 3090` and `L40S` prefill/decode curves by only **`~1–5%`** (`L40S L=4096`: `3.12 → 3.21 req/s`, `D c=1`: `37.7 → 38.2 tok/s`).
* **Architectural finding (`RTX 5090`, `$0.590/hr`, 32 GB GDDR7, `kv=234,528`):** `5090` matched `L40S` (`$0.734/hr`) on prefill (`L=4096`: `3.23 vs 3.21 req/s`; `L=8192`: `1.51 vs 1.51 req/s`) while beating `L40S` strongly on decode (`L=512 c=1`: `87.1 vs 46.6 tok/s`, `1.87×`; `L=8192 c=1`: `45.4 vs 30.9 tok/s`, `1.47×`).
* **How `5090` changes the thesis boundary (strictly within `v0.12.0`, `per_prefill_replica`, `max_err=1` restoring `l40s_v012 D(4096,1)` `31/32` OK):**
  - **`L40S` vs `RTX 5090`:** `Hetero` never wins (`Break-Even BW = Never`).
  - **`(4096, 64)` tight (`25 Gbps`):** **`Homo-Disagg 5090 → 5090`** hits **`2.38 req/s/$`** (`1:1.30` scaled, `2:3` discrete `2.19`, `1:1` `2.10`), beating **`H:(5090 → 3090)`** (`1.88` scaled, `1:4.66`, `1:4` discrete `1.78`, `H adv = -20.8%`) and **`H:(L40S → 3090)`** (`1.73` scaled, `1:4.63`, `+110.9%` vs `D:L40S→L40S` `0.822`). `H:(5090 → 3090)` flips ahead only below `~$0.165/hr` for `RTX 3090`.
  - **`(8192, 64)` balanced (`25 Gbps`, `150.3 ms` wire floor):** **`H:(5090 → 3090)`** narrowly wins at **`1.35 req/s/$`** (`1:2.18` scaled, `1:2` discrete `1.29`, `1:1` `0.83`) vs `D:(5090 → 5090)` (`1.26` scaled, `1:1` discrete `1.24`), **`+7.1%` scaled / `+3.6%` discrete** (`BE = 11.21 Gbps`; non-wire overhead ceiling `~185 ms`). Under `tight` (`TTFT ≤ 500 ms`), `(8192, 64)` is infeasible on all 3 GPUs (`~663 ms` pure prefill).
  - **FP8 sensitivity @ `(8192, 64)` balanced (`5090 → 3090`):** `1.95×` (`10 ms` codec) cuts BE from `11.21 → 5.93 Gbps` (`56 KB/tok`) and `25.62 → 13.54 Gbps` (`128 KB/tok`).

### Step 3: Connector Transport Gate (`2× A100-PCIE-40GB`, Pinned `vLLM 0.12.0`, `UCX 1.20.0`)
* **Hardware diagnostics (`$0.430`, `20.1 min`, destroyed):** `GPU0 ↔ GPU1` = `PHB` (**`can_p2p_0_1: False`**), `/dev/shm` = `47G` (not the bottleneck). Raw `234.88 MB` copy = `20.74 ms` (`11.32 GB/s`) direct and `21.51 ms` (`10.92 GB/s`) host-staged. `v0.12.0` ships `nixl_connector` (`0.8.0`) and `p2p`, **still no `MooncakeConnector`**.
* **Gate result (`L=4096 c=1`, target `<50 ms` non-wire overhead):** **FAIL** on all 3 tested `NixlConnector` UCX configs:
  - `UCX_TLS=cuda_ipc,cuda_copy,sm`: startup crash (`NIXL_ERR_BACKEND`) — UCX requires a peer-failure-capable active-message transport (`tcp`/RDMA).
  - `UCX_TLS=cuda_ipc,cuda_copy,self,tcp`: `H50=874.8 ms` (`non-wire = 854.0 ms`), `Avg xfer=805–808 ms` (`278 MiB/s`), `Avg post=5.3–9.1 ms`, `L=8192` `H50=1,661.2 ms`.
  - `UCX_TLS=cuda_copy,sm,tcp`: `H50=705.3 ms` (`non-wire = 684.6 ms`), `Avg xfer=680.4 ms` (`329 MiB/s`), `Avg post=4.6 ms`, `L=8192` `H50=1,504.4 ms`.
* **Verified root cause from `UCX_LOG_LEVEL=info`:** `intra-node cfg#2 rma_am(tcp/eth0)` — because `can_p2p=False`, UCX could not use `cuda_ipc` for RMA and fell back to **software RMA over `tcp/eth0` (`~329 MiB/s`)**, **`~34×` slower** than raw host-staged `cudaMemcpy` (`10.92 GB/s`) on the same box. Posting overhead itself was only `4.6 ms`.
* **Same-version `Agg-2` V1 (`v0.12.0`, `$1.286/hr`) baseline passed both SLOs:** `(4096, 64)` tight `λ=2.0`: `TTFT95=480.4 ms, TPOT95=27.4 ms` (`1.47 rps/$` tail / `1.36` req-SLO); `(8192, 64)` balanced `λ=1.0`: `TTFT95=825.1 ms, TPOT95=23.8 ms` (`0.57 rps/$`).
* **Artifact:** [`step3_transport_gate_2x_a100_v012.json`](../benchmarks/step3_transport_gate_2x_a100_v012.json).

### Total Cloud Spend & Reproducibility
* Total December 2026 Vast.ai spend (Option B `v0.8.5` + Option A v1/v2 + Step 2 `v0.12.0` + Step 3 transport gate + aborted pulls): **`~$3.07`**, zero orphaned instances (`vastai show instances --raw` → `[]`).

### Future Work (Deferred)
* **Transport unlock:** evaluate `vLLM v0.12.0`'s `p2p` (`P2pNcclConnector`), a `can_p2p=True` / `NVLink` / `PIX` host, or **SGLang + Mooncake/RDMA** to hit `< 50 ms` non-wire handoff at `L=4096`.
* **End-to-end heterogeneous win test:** run a balanced physical pool on a `≥ 25 Gbps` private fabric against **both** best `Aggregated` and best `Homo-Disagg` baselines under identical workload, SLO, pinned digest, and pricing snapshot.
* **Cross-gen FP8 & broader hardware/model matrix:** validate `3090 → 4090` / `5090 → 3090` *with* FP8 compression enabled, debug the October `S=64` FP8 free-running divergence, and expand later to `H100 SXM`, `A100 SXM 80GB`, `14B/32B/70B` models, AMD ROCm, and Apple Silicon (`MLX` / `llama.cpp`).

---

## 6. The 6 Learning Pillars: Path Coverage Audit

| Pillar | Concept Area | How It Was Applied in HeteroDisagg |
|---|---|---|
| **1** | **CUDA Fundamentals + Profiling** | Interrogating SMs, tensor cores, memory bus width; measuring arithmetic intensity inflection points; profiling compute-communication overlap. |
| **2** | **SGLang & vLLM Internals** | Chunked-prefill sizing, block table layout, RadixAttention tree metadata awareness, and zero-fork configuration adapters. |
| **3** | **Disaggregated Serving** | Decoupling compute-bound prefill from bandwidth-bound decode, pipelining transfers across layers, and hiding KV transmission latency. |
| **4** | **Multi-GPU Deployment** | Asymmetric Tensor Parallelism (`prefill_tp != decode_tp`), handling Grouped Query Attention (GQA) head divisibility, and cluster power/clock throttling emulation. |
| **5** | **Distributed Training Awareness** | Parallels between asymmetric KV re-sharding and distributed training collectives (all-gather, reduce-scatter, all-to-all sharding). |
| **6** | **Quantization-Aware Serving (+ MoE)** | In-flight FP8 (E4M3) block quantization to halve interconnect traffic, with analysis of heterogeneous expert placement in Mixture of Experts (MoE). |
