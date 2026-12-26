# HeteroDisagg

**Hardware-Aware Disaggregated Serving & Asymmetric Parallelism for Heterogeneous Clusters**

---

## Executive Summary

Modern LLM inference engines (such as vLLM and SGLang) assume homogeneous hardware and symmetric parallelism: every GPU across prefill and decode is assumed to have identical compute power, memory bandwidth, and Tensor Parallelism degree.

In reality, data center clusters are heterogeneous (e.g. mixing H100s with L40S, A100s with A10Gs, or consumer RTX 4090s with 3090s). Furthermore:
* **Prefill is compute-bound:** demands high peak TFLOPS to crunch prompt tokens rapidly.
* **Decode is memory-bandwidth-bound:** demands high memory bandwidth (GB/s) per dollar to step through generation tokens.

**HeteroDisagg** solves this hardware-workload mismatch through three systems:
1. **Accelerator Capability Descriptor (ACD) & Roofline Profiler:** Ground engine scheduling heuristics in real, measured hardware characteristics instead of hardcoded defaults.
2. **HeteroKVConnector (Asymmetric Tensor Parallelism):** Re-shards KV caches between mismatched prefill and decode ranks (e.g., prefill tensor parallelism = 4 running on compute GPUs transferring to decode tensor parallelism = 1 running on memory GPUs) with in-flight FP8 wire quantization.
3. **Hardware-Adaptive Configuration Policy & Placement Planner:** Programmatically calculates and injects optimal batch sizes, chunked-prefill token budgets, and GPU roles into vLLM/SGLang without maintaining a fragile internal fork.

---

## System Architecture

```text
+-------------------------------------------------------------------------+
|                  HeteroDisagg Architecture Overview                     |
+-------------------------------------------------------------------------+

  [Hardware Discovery]
           |
           v
  +---------------------------------------------------------------------+
  | Phase 1: Accelerator Capability Descriptor (ACD) & Roofline Profiler|
  | - Interrogates SM count, peak TFLOPS, memory bandwidth, interconnect|
  | - Calculates: inflection_point = peak_tflops / memory_bandwidth     |
  | - Determines: optimal_chunk_size_tokens based on hardware limits    |
  | - Emits: accelerator_spec.json                                      |
  +---------------------------------------------------------------------+
           |
           v
  +---------------------------------------------------------------------+
  | Phase 3: Hardware-Adaptive Policy & Heuristic Placement Planner     |
  | - Inspects available cluster inventory (e.g., 2x L40S + 2x RTX 3090)|
  | - Assigns roles: High TFLOPS -> Prefill, High BW/$ -> Decode        |
  | - Configures vLLM / SGLang flags (chunk tokens, max batched tokens) |
  +---------------------------------------------------------------------+
           |
           | Schedules Prefill & Decode Workers
           v
  +---------------------------------------------------------------------+
  | Phase 2: HeteroKVConnector (Asymmetric KV Re-Sharder)               |
  |                                                                     |
  |   Prefill Pool (prefill_tp = 4)                                     |
  |   [Rank 0: Heads 0-1] [Rank 1: Heads 2-3]                           |
  |   [Rank 2: Heads 4-5] [Rank 3: Heads 6-7]                           |
  |                          |                                          |
  |   In-Flight Wire Quant: FP16/BF16 -> FP8 (E4M3 block quantization)  |
  |   Re-sharding & Transfer: All-Gather / Point-to-Point               |
  |                          v                                          |
  |   Decode Pool (decode_tp = 1 or decode_tp = 2)                      |
  |   [Rank 0: All Heads 0-7]                                           |
  +---------------------------------------------------------------------+
```

---

## Quickstart

### Installation
```bash
# Clone the repository
git clone https://github.com/Aravind0403/HeteroDisagg.git
cd HeteroDisagg

# Install in editable mode
pip install -e ".[dev]"
```

### 1. Hardware Profiling & Roofline Analysis (Phase 1)
```bash
# Inspect active GPU (or auto-detect fallback)
hetero-prof inspect

# Inspect a reference hardware spec
hetero-prof inspect --spec configs/hardware/nvidia_h100_sxm5.json

# Calculate Roofline inflection and optimal chunk sizing for Llama 3 8B
hetero-prof roofline --spec configs/hardware/nvidia_l40s.json --dtype fp16

# Get hardware-derived chunk sizing recommendation
hetero-prof recommend --spec configs/hardware/nvidia_l40s.json --dtype fp16

# Export a standardized hardware capability descriptor
hetero-prof export --spec configs/hardware/nvidia_rtx_4090.json --output accelerator_spec.json
```

### 2. Asymmetric KV Transfer & FP8 Wire Quantization (Phase 2)
```bash
# Run end-to-end 32-layer Llama-3-8B transfer comparison (FP16 vs. FP8 wire quantization)
python scripts/demo_hetero_kv.py
```

### 3. Cluster Placement Planning & Zero-Fork Engine Launch (Phase 3)
```bash
# Evaluate a mixed cluster (2x L40S + 2x RTX 3090) for Llama-3-8B
hetero-plan plan --cluster l40s_and_3090.json --model llama-3-8b

# Evaluate a cloud hybrid cluster (2x H100 + 4x A10G) for Llama-3-70B
hetero-plan plan --cluster h100_and_a10g.json --model llama-3-70b

# Generate native vLLM launch scripts (launch_prefill_vllm.sh & launch_decode_vllm.sh)
hetero-plan generate --cluster l40s_and_3090.json --model llama-3-8b --engine vllm

# Generate native SGLang launch scripts
hetero-plan generate --cluster l40s_and_3090.json --model llama-3-8b --engine sglang
```

---

## Thesis Results (December 2026: Option B Quartet & Option A Same-Host Validation)

> **Thesis Question:** *Under what workload and network conditions does heterogeneous prefill/decode placement improve SLO-compliant throughput per dollar over the best aggregated and homogeneous configurations?*

Using **`Qwen/Qwen2.5-7B-Instruct` (`bfloat16`, prefix cache disabled)** in real **`vLLM`** across **`~$3.07` total cloud spend** (all instances verified destroyed), we collected:
* Four single-GPU **`vLLM 0.8.5`** profiles (**Option B**),
* Two end-to-end `2× A100-PCIE-40GB` validations (**Option A v1/v2**),
* Three single-version pinned **`vLLM 0.12.0`** profiles (`sha256:6766ce0c...`, `torch 2.9.0+cu129`, CUDA 12.9, `max_model_len=9216`, `--include-8192`) adding **`RTX 5090`** (Blackwell `sm_120`), and
* **Step 3 connector transport gate** (`2× A100-PCIE-40GB`, `v0.12.0`, `UCX_LOG_LEVEL=info`).

For complete raw tables, design rationale, trade-offs, and aborted-run notes, see **[docs/EXPERIMENTS_LOG_DEC2026.md](docs/EXPERIMENTS_LOG_DEC2026.md)**.

### 1. Real Hardware-Phase Split Confirmed (Option B `v0.8.5` & Step 2 Pinned `v0.12.0`)

**Pinned `vLLM 0.12.0` (`max_model_len=9216`, `L=512..8192`, `--include-8192`):**

| GPU | `$/hr` | `max_kv_tokens` | `P4096 c=1` (rps) | `P8192 c=1` (rps) | Min `P8192` TTFT p95 | `D512 c=1` (tok/s) | `D8192 c=1` (tok/s) | Artifact |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **RTX 3090** | `$0.242` | `104,080` | `1.16` | `0.54` | `1,869.9 ms` | `44.1` | `19.6` | [`option_b_v012_rtx3090_qwen7b.json`](benchmarks/option_b_v012_rtx3090_qwen7b.json) |
| **L40S 45GB** | `$0.734` | **`454,368`** | `3.21` | `1.51` | **`662.6 ms`** | `46.6` | `30.9` | [`option_b_v012_l40s_qwen7b.json`](benchmarks/option_b_v012_l40s_qwen7b.json) |
| **RTX 5090 32GB** | `$0.590` | `234,528` | **`3.23`** | **`1.51`** | `663.8 ms` | **`87.1`** | **`45.4`** | [`option_b_v012_rtx5090_qwen7b.json`](benchmarks/option_b_v012_rtx5090_qwen7b.json) |

`v0.8.5` → `v0.12.0` shifted `RTX 3090` and `L40S` curves by only `~1–5%` (`v0.8.5` also profiled `RTX 4090` and `A100-PCIE-40GB`, see [docs/EXPERIMENTS_LOG_DEC2026.md](docs/EXPERIMENTS_LOG_DEC2026.md)). **Key twist from adding `RTX 5090`:** `5090` ties `L40S` on prefill while beating it by **`1.87×` on `L=512 c=1` decode** (`1.47×` at `L=8192`) at 20% lower live cost (`$0.590` vs `$0.734/hr`).

### 2. Decision Boundary (`v0.12.0` 3-Pair Matrix, `pure_p95`, Continuous Scaled Cap/$)

> **Reporting note:** Continuous-mode figures below are **scaled capacity-per-dollar predictions** assuming an optimally balanced `P:D` ratio (`per_prefill_replica` link cap), **not** single `1P:1D` pair rates. `max_err=1` restores `l40s_v012 D(4096,1)` (`31/32` OK, `0` HTTP errors) so `Homo-Disagg L40S→L40S` is not falsely dropped.

* **Within `L40S` + `RTX 3090` (`v0.12.0`):**
  * **`(4096, 64)` tight (`TTFT ≤ 500ms, TPOT ≤ 30ms p95`), 25 Gbps:** **`H:(L40S → 3090)`** predicts **`1.73 req/s/$`** (`1:4.63` scaled, `1:4` discrete `1.63`, `1:1` `0.71`, **`+110.9%`** vs `D:(L40S→L40S)` `0.822`; BE `9.82 Gbps`) — [`boundary_v012_l40s_vs_rtx3090_tight.png`](benchmarks/boundary_v012_l40s_vs_rtx3090_tight.png). At ref `$0.534/hr`: `1.94 req/s/$` (`+71.9%`).
  * **`(8192, 64)` balanced (`TTFT ≤ 1000ms, TPOT ≤ 50ms p95`), 25 Gbps:** **`H:(L40S → 3090)`** predicts **`1.19 req/s/$`** (`1:2.18` scaled, `1:2` discrete `1.13`, `1:1` `0.71`, **`+78.7%`**, BE `11.17 Gbps`) — [`boundary_v012_l40s_vs_rtx3090_balanced.png`](benchmarks/boundary_v012_l40s_vs_rtx3090_balanced.png).
* **Adding `RTX 5090` (`$0.590/hr`) collapses the `(4096, 64)` tight Hetero win, leaving a narrow `(8192, 64)` balanced win:**
  * **`L40S` vs `RTX 5090`:** `Hetero` **never wins** (`Break-Even BW = Never` on every workload) — [`boundary_v012_l40s_vs_rtx5090_tight.png`](benchmarks/boundary_v012_l40s_vs_rtx5090_tight.png).
  * **`(4096, 64)` tight, 25 Gbps (`5090` vs `3090`):** **`Homo-Disagg 5090 → 5090`** wins at **`2.38 req/s/$`** (`1:1.30` scaled, **`2:3` discrete `2.19`**, **`1:1` `2.10`**), beating `H:(5090 → 3090)` (`1.88` scaled, `1:4.66`, `1:4` discrete `1.78`, `1:1` `0.83`; `H adv = -20.8%`) and `H:(L40S → 3090)` (`1.73`). `H:(5090 → 3090)` only flips ahead if `RTX 3090` drops below `~$0.165/hr` (`$0.160/hr` → `+1.8%`) — [`boundary_v012_rtx5090_vs_rtx3090_tight.png`](benchmarks/boundary_v012_rtx5090_vs_rtx3090_tight.png).
  * **`(8192, 64)` balanced, 25 Gbps (`5090` vs `3090`):** **`H:(5090 → 3090)`** narrowly wins at **`1.35 req/s/$`** (`1:2.18` scaled, **`1:2` discrete `1.29`**, `1:1` `0.83`) vs `D:(5090 → 5090)` (`1.26` scaled, `1:1` discrete `1.24`), **`+7.1%` scaled / `+3.6%` discrete** (`BE = 11.21 Gbps`; `150.3 ms` wire floor leaves `~185 ms` non-wire TTFT headroom) — [`boundary_v012_rtx5090_vs_rtx3090_balanced.png`](benchmarks/boundary_v012_rtx5090_vs_rtx3090_balanced.png).
  * **`(8192, 64)` tight (`TTFT ≤ 500ms`):** Infeasible on all 3 GPUs (pure `L=8192` prefill takes `~663 ms` on `5090`/`L40S`).
* **Baseline `v0.8.5` Quartet (`L40S=$0.534`):** Balanced/Relaxed won by `Aggregated` in 22/24 cells/tier; Tight `(4096, 64)` `L40S → RTX 3090` predicted `1.96 req/s/$` (`1:4.37` scaled, `+76.3%`, BE `10.41 Gbps`) — [`boundary_l40s_vs_rtx3090_tight.png`](benchmarks/boundary_l40s_vs_rtx3090_tight.png).
* **KV-Size & FP8 Wire Sensitivity (`56 KB/tok` vs `128 KB/tok`):** FP8 (`1.95×`, `10 ms` codec) lowers `5090 → 3090` `(8192, 64)` balanced BE from **`11.21 → 5.93 Gbps`** (`56 KB/tok`) and **`25.62 → 13.54 Gbps`** (`128 KB/tok`, unlocks 25 GbE).

### 3. End-to-End Same-Host Validation: Transport Overhead Is the Make-or-Break Wall (Option A v1/v2)

On **`2× A100-PCIE-40GB` (`24.3 GB/s` PCIe, `9.7 ms` pure wire time for `234.9 MB` 4k KV)**, both connectors passed coherence checks (`"The capital city of France is"` → `" Paris. It is located in the northern"`) and zero-prefill decode beat Option B's `pure_p95` by `+22–26%` (`829.6 tok/s` at `L=1024, c=32`). Within-version TPOT p95 comparisons at `(4096, 64), λ=0.5`:
* **`vLLM 0.8.5` V0:** `PyNccl` **`14.9 ms`** vs `Agg-2` V0 **`18.5 ms`** (`-19%`)
* **`vLLM 0.11.0` V1:** `NIXL` **`13.6 ms`** vs `Agg-2` V1 **`13.7 ms`** (effectively tied)

In **both** versions, **non-wire handoff overhead pushed TTFT past the `500 ms` SLO**:

| System | `(4096, 64)` `λ=0.5` TTFT p95 | Handoff (`H`) | TPOT p95 | `(4096, 64)` Best `req_gp/$` | `(1024, 128)` Best `req_gp/$` |
|---|---:|---:|---:|---:|---:|
| **`Agg-2` V0 (`v0.8.5`)** | `398.0 ms` | `0 ms` | `18.5 ms` | `1.39` (`tail`: `0.97`) | `4.09` (`tail=True`) |
| **`Agg-2` V1 (`v0.11.0`)** | **`395.5 ms`** | `0 ms` | `13.7 ms` | **`1.50`** (`tail`: `0.75`) | **`4.64`** (`tail=True`) |
| **`1P → 1D PyNccl` V0 (`v0.8.5`)** | `882.4 ms` (`544 + 336`) | **`336.1 ms`** | `14.9 ms` | `0.48` (`tail=False`) | *(OOM @ `λ=3.0`)* |
| **`1P → 1D NIXL` V1 (`v0.11.0`, default UCX)** | `7,281.6 ms` (`420 + 6,909`) | **`6,908.9 ms`** | **`13.6 ms`** | `0.00` (`tail=False`) | `1.12` (`tail`: `1.00` @ `λ=1.0`) |

*Sensitivity takeaway:* At nominal `25 Gbps`, wire time alone for `234.9 MB` (4k `Qwen2.5-7B` FP16 KV) is **`75.16 ms`**. For **`L40S → RTX 3090`** at `(4096, 64)` tight SLO (25 Gbps), **non-wire handoff overhead must stay below `~100 ms`** (`< 50 ms` target; above `~180–200 ms`, `Aggregated` wins even at infinite bandwidth). (`MooncakeConnector` is absent in both `v0.11.0` and `v0.12.0`.)

**Step 3 connector transport gate (`v0.12.0`, `NIXL 0.8.0`, `UCX 1.20.0`, `2× A100 PCIe`, `$0.430`):** **FAIL (`≥100 ms`)** — [`step3_transport_gate_2x_a100_v012.json`](benchmarks/step3_transport_gate_2x_a100_v012.json). `UCX_LOG_LEVEL=info` captured the exact root cause: on a `PHB` / `can_p2p=False` host (`/dev/shm` = `47G`, raw host-staged copy = `10.92 GB/s`), `cuda_ipc,cuda_copy,sm` failed startup (`no peer failure handler`), while `cuda_ipc,cuda_copy,self,tcp` (`H50=874.8 ms`, `non-wire=854.0 ms`) and `cuda_copy,sm,tcp` (`H50=705.3 ms`, `non-wire=684.6 ms`) fell back to **`rma_am(tcp/eth0)` at `~278–329 MiB/s` (`~34×` slower than raw host-staged `cudaMemcpy`)**, even though NIXL post time itself was only **`4.6 ms`**. Same-version `Agg-2` V1 (`v0.12.0`) passed both `(4096, 64)` tight (`λ=2.0`: `480.4 ms / 27.4 ms`, `1.47 rps/$`) and `(8192, 64)` balanced (`λ=1.0`: `825.1 ms / 23.8 ms`, `0.57 rps/$`). *(Note: distinct from the October 2026 Step 3 FP8 controlled transfer study below.)*

### 4. Current Status & Future Work

* **Ready & verified now:** Roofline profiler & cluster planner, unit-tested asymmetric TP / FP8 wire codec, single-GPU `vLLM` profiles across 5 GPUs (`RTX 3090`, `RTX 4090`, `A100 40GB`, `L40S`, `RTX 5090`), `v0.12.0` 3-pair decision boundaries (`L=512..8192`), and the exact `NIXL`/`UCX` `rma_am(tcp/eth0)` bottleneck diagnosis.
* **Not yet proven (Future Work):** Fast `<50 ms` non-wire connector path (`P2pNcclConnector`, `can_p2p=True` / `NVLink`, or `SGLang + Mooncake/RDMA`), end-to-end heterogeneous pool win vs. both `Aggregated` and `Homo-Disagg` on a real `≥25 Gbps` private fabric, cross-generation FP8 transfer (Step 4B only tested uncompressed `float16`), and expansion to `H100 SXM`, `A100 SXM 80GB`, larger models (`14B/32B/70B`), AMD ROCm, and Apple Silicon.

---

## Staged Hardware Validation Progression (Steps 0 – 4)

HeteroDisagg follows a strict 5-stage empirical validation ladder on real physical silicon, moving systematically from single-host readiness and physical multi-GPU handoff to controlled transfer studies and full cross-machine networked execution across disparate GPU architectures:

```text
[Step 0: Local Readiness] 
      │ (CPU protocol, fail-closed gates, process/socket lifecycle verification)
      ▼
[Step 1: Single-GPU Validation] 
      │ (NVIDIA Ada/Ampere silicon smoke test, wire codec scaling & reconstruction)
      ▼
[Step 2: Two-GPU Same-Host Handoff] 
      │ (Separate physical GPUs: cuda:0 -> cuda:1, CUDA sync, null-cache ablation)
      ▼
[Step 3: Controlled Transfer Study]
      │ (Prompt length sweeps: S in [64, 1024], uncompressed FP16 vs FP8 vs Adaptive Policy)
      ▼
[Step 4: Cross-Machine Heterogeneous Cloud Handoff]
        (Separate physical nodes & IPs: Ampere SM 8.6 RTX 3090 -> Ada Lovelace SM 8.9 RTX 4090)
```

### Milestone Summary & Artifacts

| Stage | Hardware Testbed | Core Question / Focus | Key Empirical Result | Verified Artifact |
|---|---|---|---|---|
| **Step 0: Local Readiness** | Localhost (CPU) | Protocol validity & fail-closed gates | CPU end-to-end socket handoff (`S=7`, `float32`); zero process/resource leakage; FP8 expands +14.7% vs FP16 on short prompts due to 16-token block padding | [`step0_local_readiness.json`](benchmarks/step0_local_readiness.json) |
| **Step 1: Single GPU** | 1x NVIDIA GeForce RTX 4090 (Ada CC 8.9, 23.52 GB) | Wire codec correctness on silicon | `Qwen/Qwen2.5-0.5B-Instruct` (`S=11`, 4 decode steps): microbench codec `0.084–0.091 ms` (2.0× ratio); uncomp `2.55 ms` (`max_err=0.0`), FP8 `16.55 ms` (`cos=0.999688`) | [`step1_single_gpu_validation.json`](benchmarks/step1_single_gpu_validation.json) |
| **Step 2: Two-GPU Handoff** | 2x NVIDIA GeForce RTX 4070 SUPER (`cuda:0` $\to$ `cuda:1`, non-P2P) | Physical multi-GPU process handoff | Null-cache ablation proves cache consumption; FP16 logit error = 0.0 (`7.62 ms`), FP8 cosine sim = 0.999414 (`18.34 ms`, `0.894×` expansion on short prompt) | [`step2_two_gpu_handoff.json`](benchmarks/step2_two_gpu_handoff.json) |
| **Step 3: Controlled Study** | 2x NVIDIA GeForce RTX 4070 (`cuda:0` $\to$ `cuda:1`, non-P2P) | Does compression reduce handoff latency, and does policy choose appropriately? | `Qwen/Qwen2.5-0.5B-Instruct` only. **Loopback:** FP16 wins 5/5 (default policy 5/5 optimal). **500 Mbps paced (`reps=2`):** FP8 wins only at $S=1024$ (**+25.73 ms**, 1.104×); **`policy_chose_appropriately_across_all_configs: false`** (wrong at $S=64, 256$; calibrated profile 8/8 in-sample); **`always_fp8` diverges at $S=64$ (`cos=0.5177`, `max_abs_logit_error=26.771`)** | [`step3_controlled_transfer_study.json`](benchmarks/step3_controlled_transfer_study.json) <br> [`step3_controlled_transfer_study_bandwidth_500mbps.json`](benchmarks/step3_controlled_transfer_study_bandwidth_500mbps.json) |
| **Step 4A: Network Protocol & Failure Gates** | Localhost (CPU) | Decoupled endpoints, bounded monotonic TCP framing, two-phase validation ACK sequencing, dynamic dtypes (FP16/BF16/FP32) | 9/9 automated protocol tests pass; zero socket leakage; fail-closed rejection on checkpoint mismatch, truncated frames, server unavailable, and dtype mismatch | [`step4_producer_uncompressed.json`](benchmarks/step4_producer_uncompressed.json) <br> [`step4_consumer_uncompressed.json`](benchmarks/step4_consumer_uncompressed.json) |
| **Step 4B: Cross-Machine Cloud Handoff** | 1x RTX 3090 (Ampere SM 8.6) $\to$ 1x RTX 4090 (Ada SM 8.9) across independent cloud hosts via double-hop SSH tunnel | Disaggregated cache handoff across disparate GPU microarchitectures and un-synchronized monotonic clocks | Uncompressed **`float16`**, **`enable_fp8=false`**, **`tp=1→1`**, **`S=7`**, 4 decode steps: null-cache diverged; **100% free-running token match**; **99.999% cosine similarity**; bounded logit error (`0.0439 ≤ 0.05`); zero orphaned instances (feasibility check only, not throughput/goodput) | [`step4b_producer_evidence.json`](benchmarks/step4b_producer_evidence.json) <br> [`step4b_consumer_evidence.json`](benchmarks/step4b_consumer_evidence.json) |

### Step 3 Empirical Findings: Compression Crossover & Observed Failures

The Step 3 controlled transfer study evaluated **`Qwen/Qwen2.5-0.5B-Instruct`** cache transport across target prompt sequence lengths $S \in [64, 128, 256, 512, 1024]$ (measured prompt token counts: `63, 126, 252, 504, 1007`) on **2× NVIDIA GeForce RTX 4070** GPUs (non-P2P, localhost TCP with CPU staging) under two interconnect regimes:

#### 1. Unrestricted Localhost TCP Socket (Loopback, `reps=3`, $S \in [64, 128, 256, 512, 1024]$)
* **Transport Architecture:** Independent OS processes communicating over `127.0.0.1` TCP socket with host-memory staging.
* **Result:** Uncompressed FP16 is strictly faster across all five sequence lengths (`29.835–49.591 ms` vs `89.519–124.091 ms`, FP8 speedup `0.331×–0.405×`). Because loopback transfer is sub-50 ms, pure-PyTorch quantization/packing and metadata framing overhead cannot be amortized.
* **Policy Verdict:** Default `AdaptiveCompressionPolicy()` achieved **5/5 optimal selection** (`policy_chose_appropriately_across_all_configs: true`), selecting `uncompressed_fp16` across all sequence lengths.
* **Numerical Failure Flag:** `always_fp8` **failed token match across all 3 repetitions at $S=64$** (`cosine_similarity = 0.5177`, `max_abs_logit_error = 26.771`); $S \in [128, 256, 512, 1024]$ matched tokens with cosine similarity `0.9990–0.9995`.

#### 2. Calibrated Bandwidth Link (500 Mbps Userspace `time.sleep` Chunk Pacing, `reps=2`, $S \in [64, 256, 1024]$)
* **Exact Sweep Results:**

| Target `S` | FP16 Wire / Median | FP8 Wire / Median | FP8 Ratio | FP8 Speedup | Adaptive Policy Pick | Optimal? | FP8 Tokens Match |
|---|---|---|---|---|---|---|---|
| `64` | `809,693 B` / `49.284 ms` | `431,932 B` / `109.740 ms` | `1.875×` | `0.449×` (+60.5 ms slower) | `block_fp8` (`106.461 ms`) | **No** | **No** (`cos=0.5177`, `max_err=26.771`) |
| `256` | `3,133,456 B` / `98.510 ms` | `1,617,711 B` / `146.013 ms` | `1.937×` | `0.675×` (+47.5 ms slower) | `block_fp8` (`137.381 ms`) | **No** | Yes (`cos=0.9995`, `max_err=0.809`) |
| `1024` | `12,415,653 B` / `273.465 ms` | `6,260,708 B` / `247.731 ms` | `1.983×` | **`1.104×`** (**−25.734 ms saved**) | `block_fp8` (`235.694 ms`) | Yes | Yes (`cos=0.9990`, `max_err=0.732`) |

* **Policy Verdict & Calibration:** The JSON records **`policy_chose_appropriately_across_all_configs: false`** (1/3 optimal at 500 Mbps) because the default CPU constants underestimated Python/PyTorch/JSON per-frame dispatch cost (`4.02 ms` predicted vs `~60 ms` measured at $S=64$). An in-sample calibrated profile (`AdaptiveCompressionPolicy.from_step3_rtx4070_tcp_profile()`) matches **8/8** Step 3 scenarios (5 loopback + 3 @ 500 Mbps) and requires held-out validation on new models/hardware.
* **Known Quality Anomaly (`S=64` FP8):** Reproducible `always_fp8` divergence at $S=64$ (`measured=63`) appears in both loopback and 500 Mbps artifacts (`cos=0.5177`, `max_abs_logit_error=26.771`). The FP8 codec round-trip itself passes cleanly at `seq_len=63` (`cos=0.999647`); Step 3 compares free-running multi-step logits rather than teacher-forced aligned logits, so an argmax flip at step 0 diverges step 1 comparisons (model not cached locally offline to inspect step-0 logits directly).

### Step 4 Empirical Findings: Cross-Node Network Handoff & Heterogeneous Microarchitectures

The Step 4B cross-machine deployment evaluated **uncompressed FP16**, single-rank (`prefill_tp=1 -> decode_tp=1`), single-request (`seq_len=7`) handoff across physically disparate cloud instances (NVIDIA RTX 3090 Ampere SM 8.6 prefill node $\to$ NVIDIA RTX 4090 Ada Lovelace SM 8.9 decode node) running `Qwen/Qwen2.5-0.5B-Instruct` over an SSH tunnel bridge. It establishes **cross-architecture handoff feasibility and numerical agreement** — not FP8 cross-node transfer, asymmetric TP on cloud, throughput, or SLO-compliant goodput. Note: the checked-in Step 4B JSON artifacts predate `HETERODISAGG_GIT_*` propagation and record `git_provenance.commit_hash: "unknown"`.

#### 1. Transport Layer Hardening & Two-Phase Synchronization
* **Exact-Length Monotonic Framing:** Solved TCP segmentation false timeouts over WAN and tunnel relays by enforcing exact-byte reads (`recv_exact`) under a single absolute monotonic deadline across both header and payload frames.
* **Two-Phase Handshake Sequencing:** Decoupled physical wire reception (`MAGIC_ACK_TRANSFER` = `b"ACKT"`) from consumer decoding verification (`MAGIC_VAL_PASSED` = `b"VALP"` / `MAGIC_VAL_FAILED` = `b"VALF"`). This ensures network transport RTT is cleanly isolated from local consumer decoding time.
* **Dynamic Dtype Representation:** Replaced static FP16 wire assumptions with dynamic tensor-derived metadata supporting `float16`, `bfloat16`, and `float32` via raw contiguous byte views (`shard.contiguous().view(torch.uint8).cpu().numpy().tobytes()`), strictly validating consumer dtype compatibility before allocation.

#### 2. Cross-Architecture Numerical Equivalence
* **Negative Control Divergence:** An empty/null cache baseline generated `" the code/API/API"`, immediately diverging from uninterrupted baseline generation.
* **Token Identity:** With the transferred cache, the consumer generated `" the use of different"` (`[279, 990, 315, 2155]`), achieving **100% token agreement** with the consumer-local uninterrupted baseline.
* **Microarchitecture Variance:** Across identical hardware (or CPU $\to$ CPU), uncompressed logit error is exactly `0.0`. Across different physical GPU microarchitectures (Ampere SM 8.6 with 82 SMs vs. Ada Lovelace SM 8.9 with 128 SMs), cuBLAS floating-point accumulation ordering causes a minor numerical delta (`max_abs_logit_error = 0.0439` at logit values $\sim 16$, mean absolute error `0.0052`). The output preserved **99.999% cosine similarity** (`0.999990`) and **100% aligned top-1 token agreement**.

#### 3. Decoupled Local Timing
Because independent nodes have unsynchronized hardware clocks, cross-machine monotonic timestamps are never subtracted:
* **Producer Prefill Time (RTX 3090):** `289.80 ms`
* **Wire Transfer ACK RTT:** `2,873.00 ms` (103,815 wire bytes across 48 frames)
* **Total Validation Session RTT:** `3,284.65 ms`
* **Consumer Cache Reconstruction (RTX 4090):** `1.72 ms`
* **Consumer First Decode Step Latency:** `14.03 ms`
* **Consumer Subsequent Step Median:** `14.21 ms`

### Reproducing the Validation Ladder

```bash
# Step 0: Run local readiness predicates and lifecycle cleanup checks (CPU)
python scripts/run_local_step0_checks.py --model Qwen/Qwen2.5-0.5B-Instruct

# Step 1: Run single-GPU silicon smoke and wire codec verification
python scripts/run_step1_single_gpu_validation.py --device cuda:0 --model Qwen/Qwen2.5-0.5B-Instruct

# Step 2: Run two-GPU physical same-host cache handoff with null-cache ablation
python scripts/run_step2_two_gpu_handoff.py --prefill-device cuda:0 --decode-device cuda:1 --model Qwen/Qwen2.5-0.5B-Instruct

# Step 3: Run controlled transfer study (uncompressed vs FP8 vs adaptive policy)
python scripts/run_step3_controlled_transfer_study.py --seq-lens 64,128,256,512,1024 --bandwidth-mbps 500

# Step 4A: Run automated local protocol and failure-injection test suite (9 tests)
python scripts/test_step4_cross_machine_local.py

# Step 4A (Manual): Run standalone consumer and producer endpoints locally
python scripts/run_step4_cross_machine_handoff.py --role consumer --bind-host 127.0.0.1 --bind-port 50051 --device cpu --dtype float32 &
python scripts/run_step4_cross_machine_handoff.py --role producer --dest-host 127.0.0.1 --dest-port 50051 --device cpu --dtype float32

# Step 4B: Run automated remote cloud execution across heterogeneous GPUs (Vast.ai)
python scripts/run_step4b_remote_handoff.py
```

---

## Historical Exploratory Study (v0.1.0 Baseline — September 2026)

Prior to establishing the formal October 2026 5-stage validation ladder, an initial exploratory benchmark evaluated isolated GPU kernel timings and container networking constraints on physical Ampere silicon (Datacenter Host ID `399360`, California, US) running `meta-llama/Meta-Llama-3-8B-Instruct`:

* **Prefill Node:** 1x NVIDIA A100-SXM4-40GB ($0.4889/hr, 312.0 TFLOPS FP16 TC w/ FP32 acc, 1,555 GB/s HBM2)
* **Decode Node:** 1x NVIDIA RTX 3090-24GB ($0.1822/hr, 71.2 TFLOPS FP16 TC w/ FP32 acc [142.0 TFLOPS w/ FP16 acc], 936 GB/s GDDR6X)
* **Total Disaggregated Cluster Cost:** **$0.6711/hr**

### Key Takeaways from the Exploratory Phase:
1. **Architectural Workload-Hardware Match:** Using a consistent FP16 Tensor Core w/ FP32-accumulate convention (`configs/hardware/*.json`), the A100 delivered **4.38x higher peak compute** (`312.0` vs. `71.2` TFLOPS; `2.20x` if comparing RTX 3090 FP16-acc peak `142.0` TFLOPS) for compute-bound prefill, while the RTX 3090 yielded **5,137 GB/s per dollar** (**+61.5% higher memory bandwidth efficiency per dollar**) for memory-bound token decoding.
2. **In-Flight FP8 Wire Quantization:** Halved wire payload volume (128 MB to 64 MB at $C=2$) while preserving **99.98% cosine fidelity** and passing the strict zero-loss threshold ($\Delta\text{PPL} \le 0.0018$).
3. **Container Virtualization Reality:** Rented containers across separate chassis on the same provider experienced multi-tenant NAT/bridging bottlenecks (~0.1 MB/s), demonstrating that physical disaggregation requires dedicated L2/L3 networking or tunnel relays, which directly motivated the robust framing and two-phase transport engineered in **Step 4**.

> [!NOTE]
> For complete historical logs, socket RTT distributions, raw `iperf3` container bridge results, and analytical fabric projections from this exploratory phase, see [archive/SAME_HOST_BENCHMARKS.md](archive/SAME_HOST_BENCHMARKS.md).

---

## Repository Structure

* [ARCHITECTURE.md](ARCHITECTURE.md): Progressive architectural decisions, Roofline inflection formulas, and deep-dive technical specs.
* [TRADEOFFS.md](TRADEOFFS.md): Explicit record of design trade-offs, rejected alternatives, and systems rationale.
* [BENCHMARKS.md](BENCHMARKS.md): Formal validation protocol, statistical standards, quality guardrails ($\Delta\text{PPL}$), and benchmark progression.
* [docs/UPSTREAM_RFC.md](docs/UPSTREAM_RFC.md): Formal proposal for vLLM / SGLang communities.
* [docs/EXPERIMENTS_LOG_DEC2026.md](docs/EXPERIMENTS_LOG_DEC2026.md): Full December 2026 experiments log (Option B Quartet, Option A v1/v2, exact benchmarks, design decisions, and trade-offs).
* [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md): Comprehensive engineering report.
* [archive/SAME_HOST_BENCHMARKS.md](archive/SAME_HOST_BENCHMARKS.md): Archived September 2026 exploratory study on Vast.ai Host ID `399360`.
* [configs/hardware/](configs/hardware/): Reference hardware specifications for modern accelerators.
* [configs/clusters/](configs/clusters/): Reference heterogeneous cluster inventory profiles.
* `hetero_prof/`: Phase 1 profiler, hardware detector, and roofline analysis engine.
* `hetero_kv/`: Phase 2 asymmetric KV re-sharding connector with in-flight FP8 quantization.
* `hetero_policy/`: Phase 3 hardware-adaptive engine adapter and cluster placement planner.
* `scripts/`: Benchmark, profiling, and staged hardware validation runners (Steps 0–4).
* `benchmarks/`: Empirical JSON validation artifacts, sweep traces, and execution logs.
* `tests/`: Automated unit, integration, and fail-closed milestone acceptance gates.



