# HeteroDisagg Experiments Log (December 2026)

Complete record of the audit, profiling, analytical decision-boundary modeling, and end-to-end same-host validation experiments executed against the thesis question:

> **Under what workload and network conditions does heterogeneous prefill/decode placement improve SLO-compliant throughput per dollar over the best aggregated and homogeneous configurations?**

All numerical values below are extracted directly from the checked-in JSON artifacts under `benchmarks/`. Every Vast.ai instance was verified destroyed after each run (`vastai show instances --raw` → `[]`).

---

## 1. Spend, Inventory & Timeline Summary

| Experiment | Date / Commit | Hardware | Engine / Mode | Lease / Status | Est. Cost (USD) | Primary Artifact |
|---|---|---|---|---|---:|---|
| **Audit & Cleanup (Step 1)** | `aa33e13` | Local CPU | `pytest` (87 tests) | Complete | `$0.00` | Code/docs fixes |
| **Option B Toolkit** | `c0f5b40`, `63ca06d` | Local CPU | `pytest` (5 new tests) | Complete | `$0.00` | `hetero_policy/goodput_model.py` |
| **Option B — `a100_40gb`** | `85154ba` (`git=63ca06d`) | 1× A100-PCIE-40GB (EE) | `vLLM 0.8.5` V1 | 18.7 min, destroyed | `$0.185` | [`option_b_a100_40gb_qwen7b.json`](../benchmarks/option_b_a100_40gb_qwen7b.json) |
| **Option B — `rtx4090`** | `85154ba` (`git=63ca06d`) | 1× RTX 4090 24GB (JP) | `vLLM 0.8.5` V1 | 27.6 min, destroyed | `$0.144` | [`option_b_rtx4090_qwen7b.json`](../benchmarks/option_b_rtx4090_qwen7b.json) |
| **Option B — `l40s`** | `85154ba` (`git=63ca06d`) | 1× L40S 45GB (IL) | `vLLM 0.8.5` V1 | 27.7 min, destroyed | `$0.247` | [`option_b_l40s_qwen7b.json`](../benchmarks/option_b_l40s_qwen7b.json) |
| **Option B — `rtx3090`** | `85154ba` (`git=63ca06d`) | 1× RTX 3090 24GB (CZ) | `vLLM 0.8.5` V1 | 27.0 min, destroyed | `$0.109` | [`option_b_rtx3090_qwen7b.json`](../benchmarks/option_b_rtx3090_qwen7b.json) |
| **Option B — 3 aborted attempts** | — | A100 SFTP fail, 3090 1200s timeout, 3090 slow image pull | `vLLM 0.8.5` | All destroyed | `~$0.140` | Fixed in runner (`y\n`, SSH stream, 2400s timeout) |
| **Option A v1** | `31ae753` | 2× A100-PCIE-40GB (`id=52618402`, EE, `24.3 GB/s` PCIe) | `vLLM 0.8.5` V0 (`Agg-2` vs `PyNcclConnector`) | 18.4 min, destroyed (OOM at `λ=3.0`) | `$0.361` | [`option_a_summary.json`](../benchmarks/option_a_summary.json), [`option_a_2x_a100_qwen7b.json`](../benchmarks/option_a_2x_a100_qwen7b.json) |
| **Option A v2** | `c62b125` (`git=31ae753`) | 2× A100-PCIE-40GB (`id=52618402`, EE, `24.3 GB/s` PCIe) | `vLLM 0.11.0` V1 (`Agg-2` vs `NixlConnector`; `Mooncake` skipped) | 25.2 min, destroyed | `$0.495` | [`option_a_v2_2x_a100_qwen7b.json`](../benchmarks/option_a_v2_2x_a100_qwen7b.json) |
| **Step 2 — `rtx5090_v012`** | `4d931d4` | 1× RTX 5090 32GB (CA, US) | Pinned `vLLM 0.12.0` (`cu129`, `9216` ctx, `+8192`) | 26.7 min, destroyed (`67958785`) | `$0.263` | [`option_b_v012_rtx5090_qwen7b.json`](../benchmarks/option_b_v012_rtx5090_qwen7b.json) |
| **Step 2 — `l40s_v012`** | `4d931d4` | 1× L40S 45GB (RO) | Pinned `vLLM 0.12.0` (`cu129`, `9216` ctx, `+8192`) | 33.7 min, destroyed (`67959263`) | `$0.412` | [`option_b_v012_l40s_qwen7b.json`](../benchmarks/option_b_v012_l40s_qwen7b.json) |
| **Step 2 — `rtx3090_v012`** | `4d931d4` | 1× RTX 3090 24GB (CZ) | Pinned `vLLM 0.12.0` (`cu129`, `9216` ctx, `+8192`) | 36.4 min, destroyed (`67962278`) | `$0.147` | [`option_b_v012_rtx3090_qwen7b.json`](../benchmarks/option_b_v012_rtx3090_qwen7b.json) |
| **Step 2 — 3 aborted pulls** | — | Slow Docker unpack hosts (`66356782`×2, `50556739`) | `vLLM 0.12.0` | All destroyed | `~$0.133` | Host exclusions added |
| **Step 3 — Transport gate** | `cb6c954` | 2× A100-PCIE-40GB (`id=59949141`, EE, `PHB`, `can_p2p=False`) | Pinned `vLLM 0.12.0` (`NIXL 0.8.0` / `UCX 1.20.0`) | 20.1 min, destroyed (`68078395`) | `$0.430` | [`step3_transport_gate_2x_a100_v012.json`](../benchmarks/step3_transport_gate_2x_a100_v012.json) |
| **Total Verified Cloud Spend** | — | — | — | **0 active instances** | **`~$3.07`** | — |

---

## 2. Design Choices: Why We Chose What We Chose & Trade-Offs

| Decision | Why We Chose It | Trade-Off / Caveat |
|---|---|---|
| **Sequence: `Option B → Option A → (C/D)`** | Single-GPU profiling (B) avoids Vast.ai bridged container networking (`~0.1 MB/s`) and maps the entire 6-pair × 3-SLO × bandwidth grid for `~$0.82` before committing multi-GPU time. Same-host validation (A) then tests B's predictions on real connectors without inter-node noise. | B is compute-measured + analytically networked, so it initially missed connector handoff overhead until A caught it. |
| **Model: `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`)** | 7.61B params (`~15.2 GB` weights) fits `tp=1` on every target GPU including 24 GB RTX 3090/4090 (`~110k–114k` KV tokens measured), Apache 2.0 **ungated** (no HF token on ephemeral nodes), `num_kv_heads=4` supports future `prefill_tp=4/2 → decode_tp=1`. | Smaller KV footprint (`56 KB/tok`) than Llama-3.1-8B / Mistral-7B (`128 KB/tok`, 2.29× larger). Handled explicitly via KV-size sensitivity modeling. |
| **Prefix caching disabled (`--no-enable-prefix-caching`)** | Holds Mooncake-style KV reuse constant so measurements isolate raw prefill/decode compute and KV transfer cost. | Does not quantify workloads with heavy shared system prompts or multi-turn prefix hits. |
| **Hardware Quartet: `L40S`, `A100 40GB`, `RTX 4090`, `RTX 3090`** | Covers the widest practical roofline spread under `$1/hr` per GPU using **dense FP16 TC w/ FP32-accumulate** specs: `L40S` (`423.6` FLOP/B) vs `A100` (`200.6`) vs `4090` (`163.9`) vs `3090` (`76.1`). | Live Vast.ai pricing fluctuates (e.g., `rtx3090` was `$0.242/hr` on the fast CZ host vs `$0.166/hr` market min; `l40s` was `$0.534/hr` vs `$0.734/hr` median). We report both measured run prices and median-price sensitivity. |
| **Same-host `2× A100 PCIe 40GB` (`id=52618402`) for Option A** | Exact same host/hardware family as Option B `a100_40gb`, `24.3 GB/s` PCIe, `9.3 Gbps` pull speed, and zero inter-node NAT bottleneck. | Tests **homogeneous** `1P → 1D` transport/interference validation rather than heterogeneous `L40S → 3090` end-to-end (Vast.ai places mixed GPUs on separate `machine_id`s with slow bridged NAT). |
| **Use `vLLM` (not custom Python TCP server) for goodput** | Real continuous batching, PagedAttention, CUDA graphs, FlashAttention, and real streaming TTFT/TPOT. `hetero_kv` stays a focused protocol/codec testbed. | Less direct control over connector internals (`PyNcclConnector` V0 required `VLLM_USE_V1=0`; `NixlConnector` V1 used default UCX inside Docker; `MooncakeConnector` was absent from `vllm 0.11.0`). |
| **`--quick` sweep + `pure_p95` decode correction in Option B** | Keeps each single-GPU lease under `~28 min` (`$0.11–$0.25/GPU`). Because `--quick` used `output_len=64` in closed-loop Phase 2, raw `decode_tok_per_s` included prefill time. Computing `pure_p95 = concurrency * 1000 / tpot_p95_ms` removes double-counted prefill conservatively. | `pure_p95` slightly *underestimated* true zero-prefill decode rate relative to Option A v1 (`829.6` vs `659.8 tok/s` at `L=1024, c=32`). Also, Phase 3 used `n=20` Poisson requests per rate (expanded to `n=80` in Option A v1 and `n=60` in Option A v2). |
| **Strict hardware TFLOPS convention** | All docs & configs now use **dense FP16 Tensor Core w/ FP32 accumulate** (consumer GPUs report 2× higher FP16-accumulate peak, which previously biased `A100` vs `3090` by 2×). | Requires noting both conventions (`71.2` vs `142.0` TFLOPS for RTX 3090) when comparing against vendor marketing tables. |
| **Plain SSH stdin/stdout file transfer + `input="y\n"` destroy** | Vast.ai SSH proxies disabled SFTP subsystem (`scp` failed on `ssh7.vast.ai`), and `vastai destroy instance` blocks on interactive `[y/N]`. | Slightly higher shell boilerplate, completely eliminated orphaned-instance hangs. |

---

## 3. Code & Doc Audit Fixes (Commit `aa33e13`)

Before running Option B/A, we fixed discrepancies found between docs, code, and October 2026 JSON artifacts (`pytest -q`: **87 passed**):

1. **Step 3 policy accuracy & `S=64` FP8 anomaly:**
   - Default `AdaptiveCompressionPolicy()` scored **5/5** on loopback but **1/3** at emulated 500 Mbps (`policy_chose_appropriately_across_all_configs: false`) because default CPU throughput constants predicted `4.02 ms` codec cost vs `~60 ms` measured Python/PyTorch/JSON dispatch. Added `AdaptiveCompressionPolicy.from_step3_rtx4070_tcp_profile()` (in-sample **8/8** match; `per_frame_dispatch_overhead_sec=6.2e-4`, `encode=1.4 GB/s`, `decode=2.0 GB/s`).
   - Documented `always_fp8` `S=64` (`measured_prompt_tokens=63`) divergence (`tokens_match=false`, `cos=0.5177`, `max_abs_logit_error=26.7715` across 5/5 runs). Verified codec round-trip itself passes cleanly at `seq_len=63` (`cos=0.999647`, `max_err=0.1289`), pointing to a free-running step-0 argmax flip diverging step-1 logits (model not cached locally offline to inspect step-0 logits directly).
   - Fixed Step 3 README model (`Qwen/Qwen2.5-0.5B-Instruct` only) and exact byte counts (`774,144 B` body / `809,693 B` wire at `S=64`).
2. **Code correctness fixes:**
   - `hetero_policy/planner.py`: `decode_assignment.optimal_chunk_size_tokens` now derives from `decode_item.spec` instead of copying `prefill_item.spec`.
   - `hetero_policy/vllm_adapter.py`: stopped auto-injecting `--kv-cache-dtype fp8_e4m3` on `prefill_tp != decode_tp` (defaults to `"auto"`, decoupled from wire quantization); added docstrings clarifying adapters emit sizing flags only (no PD transfer connector flags).
   - `scripts/run_step4b_remote_handoff.py` & `run_step4_cross_machine_handoff.py`: propagate local git provenance via `HETERODISAGG_GIT_*` env vars.
   - `hetero_policy/schema.py`: updated `qwen-2.5-7b` `parameter_count_billions` from `7.0` → `7.61`.
3. **Quality guardrail labeling:** `BENCHMARKS.md` Section 2 (`scripts/eval_perplexity.py`) explicitly labeled as a **synthetic `torch.randn` smoke test**, separate from real-model `Qwen2.5-0.5B-Instruct` FP8 evals (`benchmarks/expanded_fp8_quality.json`).

---

## 4. Option B — Measured Single-GPU `vLLM 0.8.5` Profiles (`Qwen2.5-7B-Instruct`)

Exact values from `benchmarks/option_b_*_qwen7b.json` (`bfloat16`, `max_model_len=8192`, `gpu_memory_utilization=0.90`, prefix cache off, `git=63ca06d`):

| GPU Profile | Device Name | VRAM (GB) | Cost (`$/hr`) | Measured `max_kv_tokens` | `P512` (rps) | `P1024` (rps) | `P2048` (rps) | `P4096` (rps) | Min `P4096` TTFT p95 | `D512 c=1` (tok/s) | `D512 c=32` (raw tok/s) | `D4096 c=8` (raw tok/s) | Preemptions (Decode Sweep) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rtx3090`** | RTX 3090 | `24.00` | `$0.242` | `114,064` | `9.85` | `4.92` | `2.41` | `1.16` | `873.1 ms` | `43.6` | `413.4` | `59.3` | `6` (at `L=4096, c=32`) |
| **`rtx4090`** | RTX 4090 | `23.99` | `$0.314` | `109,808` | `16.47` | `8.22` | `4.04` | `1.98` | `512.9 ms` | `55.4` | `602.4` | `95.4` | `7` (at `L=4096, c=32`) |
| **`a100_40gb`** | A100-PCIE-40GB | `40.00` | `$0.593` | `378,256` | `26.66` | `13.30` | `6.57` | `3.15` | `323.6 ms` | **`70.6`** | **`886.0`** | **`142.3`** | `0` |
| **`l40s`** | L40S | `44.99` | `$0.534` | **`460,784`** | **`27.74`** | **`13.56`** | **`6.64`** | **`3.15`** | **`318.5 ms`** | `46.4` | `683.0` | `125.9` | `0` |

**Key empirical observation:** `L40S` beat `A100-PCIE-40GB` at prefill (`27.74` vs `26.66 rps` at `L=512`, `318.5 ms` vs `323.6 ms` TTFT at `L=4096`) at lower cost (`$0.534` vs `$0.593/hr`), while losing even to `RTX 4090` at low-batch decode (`46.4` vs `55.4` vs `70.6 tok/s`).

### Decision-Boundary Matrix (`pure_p95`, 25 Gbps, `KV=56 KB/tok`, continuous scaled cap/$, `per_prefill_replica` link cap)

> Continuous-mode figures are **scaled capacity-per-dollar predictions** assuming an optimally balanced `P:D` ratio, **not** what a single `1P:1D` pair delivers. At `(4096, 64)` tight / `25 Gbps`, `L40S → RTX 3090` yields **`1.96 req/s/$` (`1:4.37` scaled)**, **`1.90 req/s/$` (`1:4` discrete, `$1.502/hr`)**, and **`0.92 req/s/$` (`1:1` single pair, `$0.776/hr` — below `Agg L40S` `0.93 req/s/$`)**.

- **Balanced (`TTFT ≤ 1000ms, TPOT ≤ 50ms p95`) & Relaxed (`TTFT ≤ 2500ms, TPOT ≤ 100ms p95`):**
  - `Aggregated` won **22 / 24** pair×workload cells per tier (`RTX 3090`/`4090` hit `6.12–8.81 req/s/$` without transfer or pool-imbalance cost).
  - Only Hetero wins: `L40S → A100` (`+1.8%` on `(512, 256)`, `+3.4%` on `(1024, 128)`).
- **Tight (`TTFT ≤ 500ms, TPOT ≤ 30ms p95`) on long context `(4096, 64)`:**
  - `≤ 10.4 Gbps`: `Aggregated` wins (KV transfer of `234.9 MB` + `L40S` `318.5 ms` prefill breaks `500 ms` TTFT).
  - **`> 10.4 Gbps`:**
    - **`L40S → RTX 3090`:** **`1.96 req/s/$` (`1:4.37` scaled, `+76.3%` vs best non-hetero; `1:4` = `1.90`; `1:1` = `0.92`; BE `10.409 Gbps`)** — [`boundary_l40s_vs_rtx3090_tight.png`](../benchmarks/boundary_l40s_vs_rtx3090_tight.png)
    - **`L40S → RTX 4090`:** **`1.90 req/s/$` (`+71.3%`, BE `10.409 Gbps`)** — [`boundary_l40s_vs_rtx4090_tight.png`](../benchmarks/boundary_l40s_vs_rtx4090_tight.png)
    - **`L40S → A100 40GB`:** **`2.25 req/s/$` (`+4.7%`, BE `10.409 Gbps`)** — [`boundary_l40s_vs_a100_tight.png`](../benchmarks/boundary_l40s_vs_a100_tight.png)
  - Neither `RTX 4090` (`512.9 ms` TTFT) nor `RTX 3090` (`873.1 ms` TTFT) meets `500 ms` TTFT alone at `L=4096`.
- **Median Vast.ai Price Sensitivity (`L40S=$0.734, A100=$0.801, 4090=$0.481, 3090=$0.227`, `(4096, 64)` tight, 25 Gbps):**
  - `L40S → RTX 3090`: **`1.81 req/s/$` (`+123.3%`, BE `10.409 Gbps`)**
  - `L40S → RTX 4090`: **`1.28 req/s/$` (`+58.8%`, BE `10.409 Gbps`)**
  - `A100 → RTX 3090`: **`1.73 req/s/$` (`+8.7%`, BE `10.713 Gbps`)**
  - `L40S → A100`: **`1.66 req/s/$` (`+4.0%`, BE `10.409 Gbps`)**

### KV-Size & FP8 Wire Compression Sensitivity (`L40S → RTX 3090`, `(4096, 64)`, tight SLO)

| Configuration | Break-Even Bandwidth | Fabric Unlocked |
|---|---:|---|
| `Qwen2.5-7B` (`56 KB/tok`), FP16 wire | **`10.409 Gbps`** | Needs >10 GbE (e.g. 25 GbE) |
| `Qwen2.5-7B` (`56 KB/tok`), FP8 (`1.95×`, `10 ms` codec) | **`5.651 Gbps`** | Unlocks **10 GbE** |
| `Llama-3.1-8B`-like (`128 KB/tok`), FP16 wire | **`23.792 Gbps`** | Needs >25 GbE |
| `Llama-3.1-8B`-like (`128 KB/tok`), FP8 (`1.95×`, `10 ms` codec) | **`12.917 Gbps`** | Unlocks **25 GbE** |
| `Llama-3.1-8B`-like (`128 KB/tok`), FP8 (`1.95×`, `30 ms` codec) | **`14.633 Gbps`** | Still inside **25 GbE** |

---

## 5. Option A v1 & v2 — Same-Host End-to-End Validation (`2× A100-PCIE-40GB`, `24.3 GB/s` PCIe)

Both runs executed on Vast.ai offer `id=52618402` (`$1.180/hr`, Estonia, EE) using `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`). Pure PCIe wire time for a 4096-token KV cache (`234.9 MB`) at `24.3 GB/s` is **`9.7 ms`**.

### Coherence Checks (Proving Real KV Consumption)
- **Option A v1 (`PyNcclConnector`, `v0.8.5` V0):** `ok=True`, `"The capital city of France is"` → `" Paris. It is located in the northern"`, `ttft=199.2 ms`, `handoff=147.1 ms`.
- **Option A v2 (`NixlConnector`, `v0.11.0` V1):** `ok=True`, `had_kv_params=True`, same output `" Paris. It is located in the northern"`, `ttft=929.4 ms`, `handoff=890.6 ms`.
- **Option A v2 (`MooncakeConnector`):** skipped cleanly (`ModuleNotFoundError: No module named 'vllm.distributed.kv_transfer.kv_connector.v1.mooncake_connector'` in `vllm 0.11.0`).

### Zero-Prefill Decode Calibration (`1P → 1D` vs Option B `pure_p95`)

| Workload (`L, out, c`) | Option B `raw` | Option B `pure_p95` | **Option A v1 (`PyNccl`)** | v1 TPOT p50/p95 | Option A v2 (`NIXL`) | v2 TPOT p50/p95 |
|---|---:|---:|---:|---:|---:|---:|
| `(4096, 64, c=4)` | `115.3 tok/s` | `138.9 tok/s` | `114.4 tok/s` (`H50=362.0 ms`) | `14.5 / 19.9 ms` | `67.7 tok/s` (`H50=2128.4 ms`) | `13.7 / 13.8 ms` |
| `(4096, 64, c=8)` | `142.3 tok/s` | `161.3 tok/s` | `140.2 tok/s` (`H50=416.4 ms`) | `16.6 / 41.9 ms` | `82.1 tok/s` (`H50=4280.9 ms`) | `13.7 / 14.2 ms` |
| `(1024, 128, c=16)` | `459.5 tok/s` | `507.9 tok/s` | **`621.9 tok/s`** (`+22%` vs `pure_p95`) | `15.4 / 17.4 ms` | `486.3 tok/s` (`H50=1300.4 ms`) | `14.1 / 14.7 ms` |
| `(1024, 128, c=32)` | `558.5 tok/s` | `659.8 tok/s` | **`829.6 tok/s`** (`+26%` vs `pure_p95`) | `18.0 / 26.1 ms` | `527.2 tok/s` (`H50=4473.8 ms`) | `15.4 / 16.5 ms` |

*(Takeaway: Option A v1 verified Option B's `pure_p95` was conservative — real zero-prefill decode is **22–26% faster** at `L=1024`. NIXL's lower `tok/s` was purely stalled waiting on `H`, while its in-step `TPOT` stayed rock-flat at `13.7–16.5 ms`.)*

### End-to-End Poisson Comparison

| Workload & Rate | System | `ach` (rps) | TTFT p95 (`P + H`) | TPOT p95 | `tail_p95_pass` | `req_gp/$` | Errors |
|---|---|---:|---:|---:|---|---:|---:|
| **`(4096, 64)` `λ=0.5`** *(tight)* | `Agg-2` V0 (`v0.8.5`) | `0.48` | **`398.0 ms`** | `18.5 ms` | **True** (`0.40`) | **`0.40`** | `0` |
| | `Agg-2` V1 (`v0.11.0`) | `0.44` | **`395.5 ms`** | `13.7 ms` | **True** (`0.37`) | `0.37` | `0` |
| | `1P→1D PyNccl` V0 | `0.48` | `882.4 ms` (`543.8 + 336.1`) | `14.9 ms` | False | `0.32` | `0` |
| | `1P→1D NIXL` V1 (default UCX) | `0.43` | `7281.6 ms` (`420.4 + 6908.9`) | **`13.6 ms`** | False | `0.00` | `0` |
| **`(4096, 64)` `λ=1.0`** *(tight)* | `Agg-2` V0 (`v0.8.5`) | `1.14` | `401.0 ms` | `19.0 ms` | **True** (`0.97`) | **`0.95`** | `0` |
| | `Agg-2` V1 (`v0.11.0`) | `0.89` | **`395.7 ms`** | `18.0 ms` | **True** (`0.75`) | `0.74` | `0` |
| | `1P→1D PyNccl` V0 | `1.13` | `977.1 ms` (`699.0 + 364.1`) | `24.2 ms` | False | `0.48` | `0` |
| | `1P→1D NIXL` V1 (default UCX) | `0.88` | `16060.6 ms` (`593.3 + 15736.8`) | **`15.0 ms`** | False | `0.00` | `0` |
| **`(4096, 64)` `λ=2.0`** *(tight)* | `Agg-2` V0 (`v0.8.5`) | `2.19` | `586.9 ms` | `35.4 ms` | False | `1.39` | `0` |
| | `Agg-2` V1 (`v0.11.0`) | `2.36` | `731.2 ms` | `30.7 ms` | False | **`1.50`** | `0` |
| | `1P→1D PyNccl` V0 | `2.17` | `4589.6 ms` (`2010.1 + 3133.7`) | `120.3 ms` | False | `0.25` | `0` |
| | `1P→1D NIXL` V1 (default UCX) | `0.73` | `67076.4 ms` (`1237.4 + 66621.2`) | **`22.2 ms`** | False | `0.00` | `0` |
| **`(1024, 128)` `λ=6.0`** *(bal.)* | `Agg-2` V0 (`v0.8.5`) | `4.83` | **`128.1 ms`** | `21.3 ms` | **True** (`4.09`) | `4.09` | `0` |
| | `Agg-2` V1 (`v0.11.0`) | `5.48` | `158.4 ms` | `19.9 ms` | **True** (`4.64`) | **`4.64`** | `0` |
| | `1P→1D NIXL` V1 (default UCX) | `2.56` | `16892.4 ms` (`204.0 + 16812.4`) | **`17.9 ms`** | False | `0.14` | `0` |

*Root causes & within-version TPOT comparisons:*
- **Within-version TPOT p95 at `(4096, 64), λ=0.5`:** `vLLM 0.8.5` V0: `PyNccl` **`14.9 ms`** vs `Agg-2` V0 **`18.5 ms`** (`-19%`); `vLLM 0.11.0` V1: `NIXL` **`13.6 ms`** vs `Agg-2` V1 **`13.7 ms`** (effectively tied). Both disaggregated runs missed the `500 ms` TTFT SLO due to handoff overhead.
- **`PyNcclConnector` V0 OOM at `λ=3.0` (`4096, 64`):** `gpu_memory_utilization=0.85` + `5 GB` `kv_buffer_size` outside PagedAttention pool hit `39.26 / 39.49 GiB`.
- **`NixlConnector` V1 slow handoff (`0.45–2.1 Gbps` effective vs `24.3 GB/s` PCIe):** launched with default `UCX_NET_DEVICES=all` (no pinned `UCX_TLS=cuda_ipc,cuda_copy,sm`) inside unprivileged Docker; cross-process `cuda_ipc`/GPUDirect did not deliver PCIe speed, falling back to slow host-staged transport while still preserving flat `13.6–17.9 ms` decode TPOT.

### Real Non-Wire Handoff Overhead Ceiling (`L40S → RTX 3090`, `(4096, 64)` tight SLO)

> At nominal `25 Gbps`, wire time alone for `234.9 MB` (4k `Qwen2.5-7B` FP16 KV) is **`75.16 ms`**. Gate target for Step 3: **`< 50 ms` non-wire overhead** (review gate: **`< 100 ms` non-wire overhead**), verifying transport path from backend logs.

| Non-Wire Handoff Overhead | Break-Even BW | Winner @ 25 Gbps | Margin |
|---|---:|---|---:|
| `1.0 ms` *(idealized)* | `10.41 Gbps` | `hetero_disagg` | `+76.3%` |
| `20.0 ms` | `11.63 Gbps` | `hetero_disagg` | `+76.3%` |
| `50.0 ms` | `14.29 Gbps` | `hetero_disagg` | `+76.3%` |
| `100.0 ms` | `23.05 Gbps` | `hetero_disagg` | `+76.3%` |
| `150.0 ms` | `59.61 Gbps` | `aggregated` | `-100.0%` |
| `≥ 200 ms` *(`PyNccl`: `336 ms`; `NIXL` default: `6,909 ms`)* | **Never** | `aggregated` | `-100.0%` |

---

## 6. Step 2 — Pinned `vLLM 0.12.0` Refresh (`RTX 5090`, `L40S`, `RTX 3090`, `L=512..8192`)

All three runs used the identical pinned digest **`vllm/vllm-openai@sha256:6766ce0c459e24b76f3e9ba14ffc0442131ef4248c904efdcbf0d89e38be01fe`** (`v0.12.0`, `torch 2.9.0+cu129`, CUDA 12.9, archs `sm_70..sm_120`, `CUDA_MATMUL_OK` smoke gate), `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`), `--max-model-len 9216`, `--include-8192`, `--quick`, prefix cache disabled. `H100 SXM` was skipped for this batch (`$2.805/hr` min / `$3.403/hr` median live on Vast.ai).

### Raw Measurements (`v0.12.0`)

| GPU Profile | VRAM (GB) | Live `$/hr` | `max_kv_tokens` (`9,216` ctx) | `P512 c=1` | `P4096 c=1` | `P8192 c=1` (TTFT p95) | `D512 c=1` (p95) | `D4096 c=4` (p95) | `D8192 c=1` (p95) | Preemptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`rtx3090_v012`** | `24.00` | `$0.242` | `104,080` (`11.29×`) | `8.52` | `1.16` | `0.54` (`1,869.9 ms`) | `44.1` (`22.0 ms`) | `51.8` (`61.9 ms`) | `19.6` (`22.6 ms`) | `12` @ `D(8192,16)`, `6` @ `A(8192,0.5)` |
| **`l40s_v012`** | `44.99` | `$0.734` | **`454,368`** (`49.30×`) | `20.76` | `3.21` | `1.51` (**`662.6 ms`**) | `46.6` (`20.7 ms`) | `94.4` (`36.3 ms`) | `30.9` (`21.5 ms`) | `0` |
| **`rtx5090_v012`** | `31.84` | `$0.590` | `234,528` (`25.45×`) | **`25.79`** | **`3.23`** | **`1.51`** (`663.8 ms`) | **`87.1`** (`10.8 ms`) | **`130.0`** (`25.2 ms`) | **`45.4`** (`11.2 ms`) | `0` |

### `v0.8.5` → `v0.12.0` Stability & Data-Quality Audit
* **Version delta is small (`~1–5%`):** `RTX 3090` `P4096 c=1` `1.14 → 1.16 rps`, `D512 c=1` `43.6 → 44.1 tok/s`; `L40S` `P4096 c=1` `3.12 → 3.21 rps`, `D512 c=1` `46.4 → 46.6 tok/s`, `D4096 c=1` `37.7 → 38.2 tok/s`.
* **Single-request `errors=1` client quirk (`200 OK`, zero server HTTP errors):** All **7/7** profiling runs (`v0.8.5` + `v0.12.0`) hit `errors=1` at `P(512, 2)` from a deterministic random-token prompt returning an empty chunk with `output_len=1`. `l40s_v012` also hit `errors=1` at `D(4096, 1)` (`31/32` OK, `0` preemptions), and `rtx3090_v012` at `A(8192, 0.25)` (`19/20` OK). Passing `--max-errors-per-point 1` to `scripts/analyze_decision_boundary.py` (raw JSONs untouched; default remains `0`) changed **only 1 cell** across all 45 pair×SLO×workload cells: `L40S+3090` `(4096, 64)` tight restored `Homo-Disagg L40S→L40S` (`0.822` at `$0.734`, `1.130` at `$0.534`), correcting `H:(L40S→3090)`'s margin from `+223.3% → +110.9%` (`+163.6% → +71.9%` at `$0.534`).

### 3-Pair Decision Boundary (`v0.12.0`, `pure_p95`, `25 Gbps`, `per_prefill_replica`, `max_err=1`)

| Pair & Case | Winner | Cont. Scaled `req/s/$` (`P:D`) | `1:1` Pair `req/s/$` | Discrete Pool (`$/hr`, `req/s`) | Hetero vs Best Non-Hetero | BE BW | Artifact |
|---|---|---:|---:|---|---:|---:|---|
| **`L40S+3090`, `(4096,64)` tight** (`$0.734`/`$0.242`) | `H: L40S→3090` | `1.73` (`1:4.63`) | `0.71` | `1:4` → `1.63` (`$1.702`, `2.78`) | **`+110.9%`** (vs `D:L40S 0.822`) | `9.82 G` | [`boundary_v012_l40s_vs_rtx3090_tight.png`](../benchmarks/boundary_v012_l40s_vs_rtx3090_tight.png) |
| **`L40S+3090`, `(8192,64)` bal.** (`$0.734`/`$0.242`) | `H: L40S→3090` | `1.19` (`1:2.18`) | `0.71` | `1:2` → `1.13` (`$1.218`, `1.38`) | **`+78.7%`** | `11.17 G` | [`boundary_v012_l40s_vs_rtx3090_balanced.png`](../benchmarks/boundary_v012_l40s_vs_rtx3090_balanced.png) |
| **`5090+3090`, `(4096,64)` tight** (`$0.590`/`$0.242`) | **`D: 5090→5090`** | **`2.38`** (`1:1.30`) | **`2.10`** | `2:3` → **`2.19`** (`$2.952`, `6.47`) | **`-20.8%`** (`H:5090→3090` `1.88`, `1:4.66` / `1:4`=`1.78`) | Never | [`boundary_v012_rtx5090_vs_rtx3090_tight.png`](../benchmarks/boundary_v012_rtx5090_vs_rtx3090_tight.png) |
| **`5090+3090`, `(8192,64)` bal.** (`$0.590`/`$0.242`) | **`H: 5090→3090`** | **`1.35`** (`1:2.18`) | `0.83` | `1:2` → **`1.29`** (`$1.074`, `1.38`) | **`+7.1%`** scaled / **`+3.6%`** disc. (vs `D:5090 1.26`/`1.24`) | `11.21 G` | [`boundary_v012_rtx5090_vs_rtx3090_balanced.png`](../benchmarks/boundary_v012_rtx5090_vs_rtx3090_balanced.png) |
| **`L40S+5090`, all workloads** | `Agg/D: 5090` | `2.38` (`4k` tight) / `6.47` (`512` tight) | `2.10` / `3.75` | `5090` dominates every cell | **`-3.2%` to `-43.2%`** | Never | [`boundary_v012_l40s_vs_rtx5090_tight.png`](../benchmarks/boundary_v012_l40s_vs_rtx5090_tight.png) |

* **Key sensitivity checks:**
  * **Price flip on `(4096, 64)` tight:** With `5090` at `$0.590/hr`, `H:(5090→3090)` beats `D:(5090→5090)` only when `RTX 3090` falls below **`~$0.165/hr`** (`$0.170` → `-1.6%`, `$0.160` → `+1.8%`, `$0.150` → `+5.5%`).
  * **Pool ratio check:** Measured `5090→3090` ratio at `(4096, 64)` tight is **`1:4.66` scaled / `1:4` discrete** (not `1:2`).
  * **`L=8192` wire floor & non-wire ceiling (`5090→3090` balanced, 25 Gbps):** `469.76 MB` FP16 KV = **`150.32 ms`** pure wire time; `H:(5090→3090)` stays feasible up to **`~185 ms`** non-wire overhead (`≥ 190 ms` flips to `Aggregated 5090`). At `(4096, 64)` tight (`75.16 ms` wire floor), ceiling is **`~115 ms`** non-wire overhead (`≥ 120 ms` flips to `Aggregated`).
  * **`shared_pool` vs `per_prefill_replica` (`5090+3090` `(4096, 64)` tight, discrete `10 Gbps`):** `per_prefill_replica` picks `2:3` (`2.19 req/s/$`, `6.47 req/s`), whereas `shared_pool` caps the pool and drops to `1:1` (`2.10 req/s/$`, `2.48 req/s`).
  * **FP8 wire compression @ `(8192, 64)` balanced (`5090→3090`):** `56 KB/tok` FP16 `11.21 Gbps` → FP8 (`1.95×`, `10 ms`) **`5.93 Gbps`**; `128 KB/tok` FP16 `25.62 Gbps` → FP8 (`10 ms`) **`13.54 Gbps`**.

---

## 7. Step 3 — Connector Transport Gate (`2× A100-PCIE-40GB`, Pinned `vLLM 0.12.0`)

Executed on offer `id=59949141` (`$1.286/hr`, Estonia, EE, `9.3 Gbps` pull, contract `68078395`, `20.1 min`, `$0.430`, destroyed). Using `UCX_LOG_LEVEL=info` to record exact transport selection from backend logs:

* **Hardware & runtime diagnostics:** `GPU0 ↔ GPU1` topology = **`PHB`**, **`can_p2p_0_1: False`**, `/dev/shm` = `47G`, `nixl_ver: 0.8.0`, `UCX 1.20.0`. Measured raw `234.88 MB` (`4096 × 56 KiB`) GPU0→GPU1 copy = **`20.743 ms` (`11.32 GB/s`)** direct and **`21.510 ms` (`10.92 GB/s`)** host-staged. Connectors present in `v0.12.0`: `base`, `decode_bench_connector`, `lmcache_*`, `multi_connector`, `nixl_connector`, `offloading_connector`, `p2p`, `shared_storage_connector` (**no `MooncakeConnector`**).

| Config | `L=4096 c=1` `H50` (`non-wire`) | `L=4096 c=4` `H50` | `L=8192 c=1` `H50` | NIXL `Avg xfer` / `post` (`224 MiB`) | Selected UCX Transport | Gate |
|---|---:|---:|---:|---|---|---|
| `UCX_TLS=cuda_ipc,cuda_copy,sm` | *(startup crash)* | — | — | `NIXL_ERR_BACKEND` | None (`no peer failure handler` / `no am bcopy`) | **FAIL** |
| `UCX_TLS=cuda_ipc,cuda_copy,self,tcp` | `874.8 ms` (`854.0 ms`) | `2,695.2 ms` | `1,661.2 ms` | `805–808 ms` (`278 MiB/s`) / `5.3–9.1 ms` | `rma_am(tcp/eth0)`, `am(tcp/eth0 cuda_ipc/cuda)` | **FAIL** |
| `UCX_TLS=cuda_copy,sm,tcp` | **`705.3 ms`** (`684.6 ms`) | `2,593.0 ms` | `1,504.4 ms` | **`680.4 ms` (`329 MiB/s`) / `4.6 ms`** | `rma_am(tcp/eth0)`, `am(tcp/eth0 cma/memory)` | **FAIL** |

* **Root cause proved:** NIXL’s async **post time is only `4.6 ms`**, and `cuda_ipc` requires peer-failure-capable `tcp` in `UCX_TLS` to even start. On a `PHB` / `can_p2p=False` host, UCX cannot place `cuda_ipc` in `rma_am(...)` and silently falls back to **`rma_am(tcp/eth0)` at `~329 MiB/s` (`~2.7 Gbps`)** — **`~34×` slower** than raw host-staged `cudaMemcpy` (`10.92 GB/s`). Notice `TPOT p95` stayed flat at **`13.5–16.1 ms`** on every run.
* **Same-version `Agg-2` V1 (`v0.12.0`, `$1.286/hr`) baseline:**
  * `(4096, 64)` tight: `λ=0.5` (`389.7 ms / 17.9 ms`, `0.39 rps/$`), `λ=1.0` (`388.8 ms / 17.9 ms`, `0.63 rps/$`), **`λ=2.0` (`480.4 ms / 27.4 ms`, `tail=True`, `1.47 rps/$` tail / `1.36` req-SLO, `0` errors)**.
  * `(8192, 64)` balanced: `λ=0.5` (`751.3 ms / 23.7 ms`, `0.49 rps/$`), **`λ=1.0` (`825.1 ms / 23.8 ms`, `tail=True`, `0.57 rps/$`, `0` errors)**.

---

## 8. Inventory of Scripts & Artifacts Created

* **Model & Analyzer:** `hetero_policy/goodput_model.py`, `scripts/analyze_decision_boundary.py`, `tests/test_goodput_model.py`
* **Cloud Profilers & Orchestrators:** `scripts/profile_single_gpu_vllm.py`, `scripts/run_option_b_vast.py`, `scripts/run_option_a_same_host_vllm.py`, `scripts/run_option_a_vast.py`, `scripts/run_option_a_v2_connectors.py`, `scripts/run_option_a_v2_vast.py`, `scripts/run_step3_transport_gate.py`, `scripts/run_step3_vast.py`
* **Profiles & Logs (`v0.8.5`, `v0.11.0`, `v0.12.0`):** `benchmarks/option_b_{rtx3090,rtx4090,a100_40gb,l40s}_qwen7b.{json,vllm.log}`, `benchmarks/option_b_v012_{rtx3090,l40s,rtx5090}_qwen7b.{json,vllm.log}`, `benchmarks/option_a_2x_a100_qwen7b.json`, `benchmarks/option_a_summary.json`, `benchmarks/option_a_v2_2x_a100_qwen7b.json`, `benchmarks/optA_*.log`, `benchmarks/optAv2_*.log`, `benchmarks/step3_transport_gate_2x_a100_v012.json`, `benchmarks/step3_*.log`
* **Heatmaps & Boundary Reports:** `benchmarks/boundary_l40s_vs_{rtx3090,rtx4090,a100}_tight.{json,png}`, `benchmarks/boundary_l40s_vs_{rtx4090,a100}_balanced.{json,png}`, `benchmarks/boundary_v012_{rtx5090_vs_rtx3090,l40s_vs_rtx3090}_{tight,balanced}.{json,png}`, `benchmarks/boundary_v012_l40s_vs_rtx5090_tight.{json,png}`

---

## 9. Current Status & Future Work

> **Paused here (December 2026) — zero active cloud instances (`~$3.07` cumulative spend).** All data above is verified and checked in.

**Completed:**
1. Protocol tightening (`link_scope` enforced consistently, `1P:1D` vs continuous scaled cap/$ separated, `L=8192` headroom validated, within-version TPOT reported).
2. Single-version pinned `vLLM v0.12.0` refresh (`RTX 3090`, `L40S`, `RTX 5090`, `L=512..8192`), 3-pair decision boundaries & heatmaps.
3. Connector transport gate (`2× A100 PCIe`, `v0.12.0`, `NIXL 0.8.0`, `UCX 1.20.0`): **FAIL** (`684.6–854.0 ms` non-wire @ `L=4096`), root cause proved from `UCX_LOG_LEVEL=info` (`rma_am(tcp/eth0)` fallback at `~278–329 MiB/s` on `PHB` / `can_p2p=False` while NIXL post time is `4.6 ms` and raw host-staged `cudaMemcpy` is `10.92 GB/s`). *(Distinct from the October 2026 Step 3 FP8 controlled transfer study on `2× RTX 4070`.)*

**Future Work (Deferred):**
1. **Transport unlock (`Option 3B / 3C`):** test `vLLM v0.12.0`'s `p2p` (`P2pNcclConnector`), a `can_p2p=True` / `NVLink` / `PIX` host, or **SGLang + Mooncake/RDMA** to hit `< 50 ms` non-wire handoff overhead at `L=4096`.
2. **End-to-end heterogeneous win test (`Step 4 / Option C`):** run a balanced physical pool (e.g., `1P:2D` `5090 → 3090` at `(8192, 64)` balanced, or `1P:4D` `L40S → 3090` / `5090 → 3090` at favorable `3090` pricing) on a real private VPC / `≥ 25 Gbps` fabric against **both** best **Aggregated** and best **Homo-Disagg** pools under identical workload, SLO, software digest, and pricing snapshot.
3. **Cross-generation FP8 handoff:** test `RTX 3090 → RTX 4090` (or `5090 → 3090`) *with* FP8 wire compression enabled (so far Step 4B only tested uncompressed `float16`), and investigate/resolve the October `S=64` FP8 free-running divergence.
4. **Hardware & model expansion:** `H100 SXM` (when live pricing fits budget), `A100 SXM 80GB`, `A40`/`A10G`, larger models (`14B/32B/70B`), AMD ROCm, and Apple Silicon (`MLX` / `llama.cpp`).
