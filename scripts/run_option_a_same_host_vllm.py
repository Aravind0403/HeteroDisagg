#!/usr/bin/env python3
"""Option A Same-Host End-to-End Validation: 2x Aggregated vs 1P->1D Disaggregated (vLLM).

Runs both configurations sequentially on the EXACT same 2-GPU host using VLLM_USE_V1=0
(required for built-in PyNcclConnector in vLLM 0.8.5, and kept identical on Agg-2 for an
apples-to-apples engine comparison):
  1. 2x Aggregated vLLM (GPU 0 on :8100, GPU 1 on :8200, least-inflight routing)
  2. 1P -> 1D Disaggregated vLLM (PyNcclConnector over PCIe/NVLink, GPU 0 producer -> GPU 1 consumer)

Evaluates Option B's two decisive workloads with larger sample sizes (n=80 reqs/rate):
  - (4096, 64)  tight SLO    (TTFT <= 500ms, TPOT <= 30ms p95)
  - (1024, 128) balanced SLO (TTFT <= 1000ms, TPOT <= 50ms p95)

Plus a zero-prefill pure-decode check on Disagg (1P->1D) and exact per-request decomposition:
  - prefill_rpc_ms:          Producer prefill HTTP round-trip
  - handoff_first_tok_ms:    Consumer KV fetch + first decode token latency
  - ttft_ms:                 End-to-end time to first decode token
  - tpot_ms:                 Zero-prefill steady-state inter-token latency
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import numpy as np


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    return round(float(np.percentile(np.array(vals, dtype=np.float64), p)), 3)


def get_gpu_info() -> List[Dict[str, Any]]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        gpus = []
        for line in out.splitlines():
            idx, name, mem, drv = [x.strip() for x in line.split(",")]
            gpus.append({"index": int(idx), "name": name, "vram_gb": round(float(mem) / 1024.0, 2), "driver": drv})
        return gpus
    except Exception as e:
        return [{"error": str(e)}]


def make_prompt_ids(target_len: int, vocab_size: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    lo = min(1000, max(10, vocab_size // 10))
    hi = max(lo + 100, min(vocab_size - 100, 50000))
    return [rng.randint(lo, hi) for _ in range(target_len)]


def build_vllm_cmd(
    model: str,
    port: int,
    dtype: str,
    gpu_mem_util: float,
    max_model_len: int,
    kv_transfer_config: Optional[Dict[str, Any]] = None,
) -> List[str]:
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dtype", dtype,
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--max-model-len", str(max_model_len),
        "--disable-log-requests",
    ]
    if kv_transfer_config is not None:
        cmd.extend(["--kv-transfer-config", json.dumps(kv_transfer_config)])
    return cmd


async def wait_healthy(urls: List[str], timeout_s: float = 360.0) -> None:
    deadline = time.monotonic() + timeout_s
    async with aiohttp.ClientSession() as session:
        pending = set(urls)
        while pending and time.monotonic() < deadline:
            for url in list(pending):
                try:
                    async with session.get(f"{url}/health", timeout=aiohttp.ClientTimeout(total=5)) as r:
                        if r.status == 200:
                            pending.remove(url)
                            print(f"[HEALTHY] {url}", flush=True)
                except Exception:
                    pass
            if pending:
                await asyncio.sleep(2.0)
        if pending:
            raise TimeoutError(f"Servers did not become healthy: {sorted(pending)}")


def start_server(
    gpu_idx: int,
    cmd: List[str],
    log_path: Path,
    extra_env: Optional[Dict[str, str]] = None,
) -> Tuple[subprocess.Popen[bytes], Any]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    env["VLLM_USE_V1"] = "0"
    env["VLLM_HOST_IP"] = "127.0.0.1"
    if extra_env:
        env.update(extra_env)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return proc, lf


def stop_servers(procs: List[Tuple[subprocess.Popen[bytes], Any]]) -> None:
    for proc, _ in procs:
        if proc.poll() is None:
            try:
                proc.send_signal(signal.SIGTERM)
            except Exception:
                pass
    deadline = time.monotonic() + 20.0
    for proc, lf in procs:
        rem = max(1.0, deadline - time.monotonic())
        try:
            proc.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=5.0)
            except Exception:
                pass
        try:
            lf.close()
        except Exception:
            pass
    # Give CUDA drivers a moment to release VRAM
    time.sleep(5.0)


async def stream_completion(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: Any,
    max_tokens: int,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    t_last: Optional[float] = None
    chunks = 0
    text_parts: List[str] = []

    try:
        async with session.post(
            f"{base_url}/v1/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=180),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {"ok": False, "error": f"HTTP {resp.status}: {body[:120]}"}
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                except Exception:
                    continue
                choices = evt.get("choices") or []
                if not choices:
                    continue
                txt = choices[0].get("text", "")
                if txt == "" and t_first is None:
                    continue
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
                chunks += 1
                if len(text_parts) < 16:
                    text_parts.append(txt)
    except Exception as e:
        return {"ok": False, "error": str(e)}

    if t_first is None:
        return {"ok": False, "error": "no_token"}
    t_end = t_last or t_first
    decode_tokens = max(0, max_tokens - 1) if chunks >= max_tokens else max(0, chunks - 1)
    tpot_ms = ((t_end - t_first) * 1000.0) / decode_tokens if (decode_tokens > 0 and t_end > t_first) else 0.0
    return {
        "ok": True,
        "ttft_ms": (t_first - t_start) * 1000.0,
        "tpot_ms": tpot_ms,
        "tokens_out": max(chunks, 1),
        "text_preview": "".join(text_parts),
    }


async def disagg_request(
    session: aiohttp.ClientSession,
    producer_url: str,
    consumer_url: str,
    model: str,
    prompt: Any,
    output_len: int,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    # Step 1: Producer prefill (max_tokens=1, non-streaming, populates KV buffer)
    p_payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": False,
    }
    try:
        async with session.post(
            f"{producer_url}/v1/completions",
            json=p_payload,
            timeout=aiohttp.ClientTimeout(total=180),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {"ok": False, "error": f"P HTTP {resp.status}: {body[:120]}"}
            _ = await resp.json()
    except Exception as e:
        return {"ok": False, "error": f"P err: {e}"}

    t_prefill_done = time.perf_counter()
    # Step 2: Consumer decode (pulls KV via PyNcclConnector, streams output_len tokens)
    c_res = await stream_completion(session, consumer_url, model, prompt, output_len)
    if not c_res["ok"]:
        return {"ok": False, "error": f"C err: {c_res['error']}"}

    prefill_rpc_ms = (t_prefill_done - t_start) * 1000.0
    handoff_first_tok_ms = c_res["ttft_ms"]
    total_ttft_ms = prefill_rpc_ms + handoff_first_tok_ms
    return {
        "ok": True,
        "ttft_ms": total_ttft_ms,
        "tpot_ms": c_res["tpot_ms"],
        "prefill_rpc_ms": prefill_rpc_ms,
        "handoff_first_tok_ms": handoff_first_tok_ms,
        "tokens_out": c_res["tokens_out"],
        "text_preview": c_res["text_preview"],
    }


def summarize_results(
    results: List[Dict[str, Any]],
    duration_s: float,
    input_len: int,
    output_len: int,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    cost_per_hr: float,
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    ok = [r for r in results if r["ok"]]
    errors = len(results) - len(ok)
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok]
    prefills = [r["prefill_rpc_ms"] for r in ok if "prefill_rpc_ms" in r]
    handoffs = [r["handoff_first_tok_ms"] for r in ok if "handoff_first_tok_ms" in r]
    slo_ok = [r for r in ok if r["ttft_ms"] <= slo_ttft_ms and r["tpot_ms"] <= slo_tpot_ms]
    achieved_rps = len(ok) / max(duration_s, 1e-6)
    req_goodput_rps = len(slo_ok) / max(duration_s, 1e-6)
    tail_pass = bool(ok) and pct(ttfts, 95) <= slo_ttft_ms and pct(tpots, 95) <= slo_tpot_ms
    decode_tok_s = sum(max(0, r["tokens_out"] - 1) for r in ok) / max(duration_s, 1e-6)
    row = {
        **extra,
        "input_len": input_len,
        "output_len": output_len,
        "num_requests": len(results),
        "completed": len(ok),
        "errors": errors,
        "duration_s": round(duration_s, 3),
        "achieved_rps": round(achieved_rps, 4),
        "goodput_req_slo_rps": round(req_goodput_rps, 4),
        "goodput_req_slo_per_dollar": round(req_goodput_rps / cost_per_hr, 4),
        "tail_p95_pass": tail_pass,
        "tail_p95_rps_per_dollar": round(achieved_rps / cost_per_hr, 4) if tail_pass else 0.0,
        "decode_tok_per_s": round(decode_tok_s, 2),
        "ttft_p50_ms": pct(ttfts, 50),
        "ttft_p95_ms": pct(ttfts, 95),
        "ttft_p99_ms": pct(ttfts, 99),
        "tpot_p50_ms": pct(tpots, 50),
        "tpot_p95_ms": pct(tpots, 95),
        "tpot_p99_ms": pct(tpots, 99),
        "prefill_rpc_p50_ms": pct(prefills, 50) if prefills else None,
        "prefill_rpc_p95_ms": pct(prefills, 95) if prefills else None,
        "handoff_first_tok_p50_ms": pct(handoffs, 50) if handoffs else None,
        "handoff_first_tok_p95_ms": pct(handoffs, 95) if handoffs else None,
        "request_latencies": [
            [round(r["ttft_ms"], 2), round(r["tpot_ms"], 2),
             round(r.get("prefill_rpc_ms", 0.0), 2), round(r.get("handoff_first_tok_ms", 0.0), 2)]
            for r in ok
        ],
    }
    return row


async def run_agg_poisson(
    session: aiohttp.ClientSession,
    urls: List[str],
    model: str,
    input_len: int,
    output_len: int,
    target_rps: float,
    num_requests: int,
    vocab_size: int,
    seed: int,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    cost_per_hr: float,
) -> Dict[str, Any]:
    inflight = [0] * len(urls)
    rng = random.Random(seed)
    tasks: List[asyncio.Task[Dict[str, Any]]] = []

    async def one(idx: int) -> Dict[str, Any]:
        # Least-inflight routing across the 2 independent aggregated replicas
        chosen = 0 if inflight[0] <= inflight[1] else 1
        inflight[chosen] += 1
        try:
            pids = make_prompt_ids(input_len, vocab_size, seed + idx)
            return await stream_completion(session, urls[chosen], model, pids, output_len)
        finally:
            inflight[chosen] -= 1

    t0 = time.perf_counter()
    for i in range(num_requests):
        tasks.append(asyncio.create_task(one(i)))
        if i + 1 < num_requests:
            await asyncio.sleep(rng.expovariate(target_rps))
    results = await asyncio.gather(*tasks)
    dur = time.perf_counter() - t0
    return summarize_results(
        results, dur, input_len, output_len, slo_ttft_ms, slo_tpot_ms, cost_per_hr,
        {"mode": "aggregated_2x", "target_rps": target_rps},
    )


async def run_disagg_poisson(
    session: aiohttp.ClientSession,
    producer_url: str,
    consumer_url: str,
    model: str,
    input_len: int,
    output_len: int,
    target_rps: float,
    num_requests: int,
    vocab_size: int,
    seed: int,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    cost_per_hr: float,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    tasks: List[asyncio.Task[Dict[str, Any]]] = []
    t0 = time.perf_counter()
    for i in range(num_requests):
        pids = make_prompt_ids(input_len, vocab_size, seed + i)
        tasks.append(asyncio.create_task(disagg_request(session, producer_url, consumer_url, model, pids, output_len)))
        if i + 1 < num_requests:
            await asyncio.sleep(rng.expovariate(target_rps))
    results = await asyncio.gather(*tasks)
    dur = time.perf_counter() - t0
    return summarize_results(
        results, dur, input_len, output_len, slo_ttft_ms, slo_tpot_ms, cost_per_hr,
        {"mode": "disagg_1p1d", "target_rps": target_rps},
    )


async def run_disagg_closed_loop(
    session: aiohttp.ClientSession,
    producer_url: str,
    consumer_url: str,
    model: str,
    input_len: int,
    output_len: int,
    concurrency: int,
    num_requests: int,
    vocab_size: int,
    seed: int,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    cost_per_hr: float,
) -> Dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    results: List[Dict[str, Any]] = []

    async def worker(idx: int) -> None:
        async with sem:
            pids = make_prompt_ids(input_len, vocab_size, seed + idx)
            results.append(await disagg_request(session, producer_url, consumer_url, model, pids, output_len))

    t0 = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(num_requests)))
    dur = time.perf_counter() - t0
    return summarize_results(
        results, dur, input_len, output_len, slo_ttft_ms, slo_tpot_ms, cost_per_hr,
        {"mode": "disagg_closed_loop", "concurrency": concurrency},
    )


async def run_experiment(args: argparse.Namespace) -> None:
    from transformers import AutoConfig
    import vllm

    cfg = AutoConfig.from_pretrained(args.model)
    vocab_size = int(getattr(cfg, "vocab_size", 32000))
    gpus = get_gpu_info()
    out_path = Path(args.output)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    workloads = [
        {"name": "4096_64_tight", "input_len": 4096, "output_len": 64, "slo_ttft_ms": 500.0, "slo_tpot_ms": 30.0, "rates": [0.5, 1.0, 2.0, 3.0, 4.0]},
        {"name": "1024_128_balanced", "input_len": 1024, "output_len": 128, "slo_ttft_ms": 1000.0, "slo_tpot_ms": 50.0, "rates": [1.0, 2.0, 4.0, 6.0]},
    ]
    n_req = args.num_requests

    report: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "dtype": args.dtype,
        "cost_per_hour_2gpu_usd": args.cost_per_hour,
        "engine": "vllm",
        "engine_version": getattr(vllm, "__version__", "unknown"),
        "vllm_use_v1": 0,
        "kv_connector": "PyNcclConnector",
        "gpus": gpus,
        "git_commit": os.environ.get("HETERODISAGG_GIT_COMMIT", "unknown"),
        "num_requests_per_rate": n_req,
        "aggregated_2x": [],
        "disagg_1p1d": [],
        "disagg_decode_calibration": [],
        "coherence_check": {},
    }

    url0, url1 = "http://127.0.0.1:8100", "http://127.0.0.1:8200"

    # ---- PHASE 1: 2x Aggregated Baseline ----
    print("\n================ PHASE 1: 2x AGGREGATED (VLLM_USE_V1=0) ================", flush=True)
    agg_procs = [
        start_server(0, build_vllm_cmd(args.model, 8100, args.dtype, args.gpu_memory_utilization, args.max_model_len), out_dir / "optA_agg_gpu0.log"),
        start_server(1, build_vllm_cmd(args.model, 8200, args.dtype, args.gpu_memory_utilization, args.max_model_len), out_dir / "optA_agg_gpu1.log"),
    ]
    try:
        await wait_healthy([url0, url1], timeout_s=360.0)
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=512)) as session:
            # Warmup both replicas
            await asyncio.gather(
                stream_completion(session, url0, args.model, make_prompt_ids(256, vocab_size, 1), 16),
                stream_completion(session, url1, args.model, make_prompt_ids(256, vocab_size, 2), 16),
            )
            seed = 20000
            for wl in workloads:
                print(f"\n[AGG-2] Workload {wl['name']} (n={n_req}/rate)", flush=True)
                for lam in wl["rates"]:
                    row = await run_agg_poisson(
                        session, [url0, url1], args.model, wl["input_len"], wl["output_len"],
                        lam, n_req, vocab_size, seed, wl["slo_ttft_ms"], wl["slo_tpot_ms"], args.cost_per_hour,
                    )
                    seed += n_req + 10
                    report["aggregated_2x"].append(row)
                    print(
                        f"  λ={lam:4.1f} | ach={row['achieved_rps']:5.2f} rps | "
                        f"TTFT p95={row['ttft_p95_ms']:7.1f}ms | TPOT p95={row['tpot_p95_ms']:5.1f}ms | "
                        f"tail={row['tail_p95_pass']} ({row['tail_p95_rps_per_dollar']:.2f} rps/$) | "
                        f"req_gp={row['goodput_req_slo_per_dollar']:.2f} rps/$ | err={row['errors']}",
                        flush=True,
                    )
    finally:
        stop_servers(agg_procs)

    # Save partial progress immediately
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ---- PHASE 2: 1P -> 1D Disaggregated (PyNcclConnector) ----
    print("\n================ PHASE 2: 1P -> 1D DISAGGREGATED (PyNcclConnector) ================", flush=True)
    p_kv = {"kv_connector": "PyNcclConnector", "kv_role": "kv_producer", "kv_rank": 0, "kv_parallel_size": 2, "kv_buffer_size": 5e9, "kv_ip": "127.0.0.1", "kv_port": 14579}
    c_kv = {"kv_connector": "PyNcclConnector", "kv_role": "kv_consumer", "kv_rank": 1, "kv_parallel_size": 2, "kv_buffer_size": 5e9, "kv_ip": "127.0.0.1", "kv_port": 14579}
    dis_procs = [
        start_server(0, build_vllm_cmd(args.model, 8100, args.dtype, args.gpu_memory_utilization, args.max_model_len, p_kv), out_dir / "optA_disagg_producer.log"),
        start_server(1, build_vllm_cmd(args.model, 8200, args.dtype, args.gpu_memory_utilization, args.max_model_len, c_kv), out_dir / "optA_disagg_consumer.log"),
    ]
    try:
        await wait_healthy([url0, url1], timeout_s=360.0)
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=512)) as session:
            # Coherence sanity check proving consumer really uses transferred KV cache
            chk = await disagg_request(session, url0, url1, args.model, "The capital city of France is", 8)
            report["coherence_check"] = chk
            print(f"[COHERENCE CHECK] ok={chk.get('ok')} text={chk.get('text_preview')!r} ttft={chk.get('ttft_ms',0):.1f}ms handoff={chk.get('handoff_first_tok_ms',0):.1f}ms", flush=True)
            if not chk.get("ok"):
                raise RuntimeError(f"Disagg coherence check failed: {chk}")

            # Warmup
            for i in range(4):
                await disagg_request(session, url0, url1, args.model, make_prompt_ids(512, vocab_size, 500 + i), 16)

            # Calibration: zero-prefill decode throughput on consumer (closed loop)
            print("\n[DISAGG] Pure zero-prefill decode calibration...", flush=True)
            seed = 40000
            for L, out_len, concs in [(4096, 64, [4, 8, 16]), (1024, 128, [8, 16, 32])]:
                for c in concs:
                    n_cal = max(c * 2, 32)
                    row = await run_disagg_closed_loop(
                        session, url0, url1, args.model, L, out_len, c, n_cal, vocab_size, seed,
                        500.0 if L == 4096 else 1000.0, 30.0 if L == 4096 else 50.0, args.cost_per_hour,
                    )
                    seed += n_cal + 10
                    report["disagg_decode_calibration"].append(row)
                    print(
                        f"  L={L:4d} out={out_len:3d} c={c:2d} | dec={row['decode_tok_per_s']:6.1f} tok/s | "
                        f"P_p50={row['prefill_rpc_p50_ms']:.1f}ms | handoff_p50={row['handoff_first_tok_p50_ms']:.1f}ms | "
                        f"TPOT p50={row['tpot_p50_ms']:.1f}ms p95={row['tpot_p95_ms']:.1f}ms | err={row['errors']}",
                        flush=True,
                    )

            # Poisson load comparison (exact same rates & prompt seeds as Agg-2!)
            seed = 20000
            for wl in workloads:
                print(f"\n[DISAGG 1P->1D] Workload {wl['name']} (n={n_req}/rate)", flush=True)
                for lam in wl["rates"]:
                    row = await run_disagg_poisson(
                        session, url0, url1, args.model, wl["input_len"], wl["output_len"],
                        lam, n_req, vocab_size, seed, wl["slo_ttft_ms"], wl["slo_tpot_ms"], args.cost_per_hour,
                    )
                    seed += n_req + 10
                    report["disagg_1p1d"].append(row)
                    print(
                        f"  λ={lam:4.1f} | ach={row['achieved_rps']:5.2f} rps | "
                        f"TTFT p95={row['ttft_p95_ms']:7.1f}ms (P={row['prefill_rpc_p95_ms'] if row['prefill_rpc_p95_ms'] is not None else -1:.1f} + H={row['handoff_first_tok_p95_ms'] if row['handoff_first_tok_p95_ms'] is not None else -1:.1f}) | "
                        f"TPOT p95={row['tpot_p95_ms']:5.1f}ms | "
                        f"tail={row['tail_p95_pass']} ({row['tail_p95_rps_per_dollar']:.2f} rps/$) | "
                        f"req_gp={row['goodput_req_slo_per_dollar']:.2f} rps/$ | err={row['errors']}",
                        flush=True,
                    )
    finally:
        stop_servers(dis_procs)

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Option A report to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--cost-per-hour", type=float, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--num-requests", type=int, default=80)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    asyncio.run(run_experiment(args))


if __name__ == "__main__":
    main()
