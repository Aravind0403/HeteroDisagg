#!/usr/bin/env python3
"""Option A v2: vLLM V1 Async Production Connectors on 2x A100 PCIe 40GB.

Compares on the exact same 2-GPU host under the V1 engine:
  1. 2x Aggregated (V1 baseline, least-inflight routing, prefix cache disabled)
  2. 1P -> 1D NixlConnector (async pull-based KV transfer via kv_transfer_params)
  3. 1P -> 1D MooncakeConnector (if registered/importable in this build; skips cleanly otherwise)

Workloads (n=60 reqs/rate):
  - (4096, 64)  tight SLO    (TTFT <= 500ms, TPOT <= 30ms p95)
  - (1024, 128) balanced SLO (TTFT <= 1000ms, TPOT <= 50ms p95)

Saves JSON incrementally after EVERY phase & rate so zero data is lost on any error.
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
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import numpy as np


def pct(vals: List[float], p: float) -> Optional[float]:
    if not vals:
        return None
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
    help_text: str,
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
    ]
    if "--no-enable-prefix-caching" in help_text:
        cmd.append("--no-enable-prefix-caching")
    if "--disable-log-requests" in help_text:
        cmd.append("--disable-log-requests")
    elif "--no-enable-log-requests" in help_text:
        cmd.append("--no-enable-log-requests")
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
    env["VLLM_USE_V1"] = "1"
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
    time.sleep(5.0)


async def stream_completion(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: Any,
    max_tokens: int,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }
    if extra_body:
        payload.update(extra_body)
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
                return {"ok": False, "error": f"HTTP {resp.status}: {body[:160]}"}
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


async def disagg_request_v1(
    session: aiohttp.ClientSession,
    producer_url: str,
    consumer_url: str,
    model: str,
    prompt: Any,
    output_len: int,
    connector_name: str,
) -> Dict[str, Any]:
    """V1 disaggregated handshake: Producer returns kv_transfer_params -> passed to Consumer."""
    req_id = f"optav2-{uuid.uuid4().hex[:12]}"
    t_start = time.perf_counter()

    p_payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "min_tokens": 1,
        "temperature": 0.0,
        "stream": False,
        "kv_transfer_params": {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "remote_engine_id": None,
            "remote_block_ids": None,
            "remote_host": None,
            "remote_port": None,
        },
    }
    if connector_name == "NixlConnector":
        p_payload["request_id"] = req_id

    try:
        async with session.post(
            f"{producer_url}/v1/completions",
            json=p_payload,
            timeout=aiohttp.ClientTimeout(total=180),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {"ok": False, "error": f"P HTTP {resp.status}: {body[:160]}"}
            p_json = await resp.json()
    except Exception as e:
        return {"ok": False, "error": f"P err: {e}"}

    t_prefill_done = time.perf_counter()
    kv_params = p_json.get("kv_transfer_params")
    extra_c: Dict[str, Any] = {}
    if kv_params is not None:
        extra_c["kv_transfer_params"] = kv_params
    if connector_name == "NixlConnector":
        extra_c["request_id"] = req_id

    c_res = await stream_completion(session, consumer_url, model, prompt, output_len, extra_body=extra_c)
    if not c_res["ok"]:
        return {"ok": False, "error": f"C err: {c_res['error']}"}

    prefill_rpc_ms = (t_prefill_done - t_start) * 1000.0
    handoff_first_tok_ms = c_res["ttft_ms"]
    return {
        "ok": True,
        "ttft_ms": prefill_rpc_ms + handoff_first_tok_ms,
        "tpot_ms": c_res["tpot_ms"],
        "prefill_rpc_ms": prefill_rpc_ms,
        "handoff_first_tok_ms": handoff_first_tok_ms,
        "tokens_out": c_res["tokens_out"],
        "text_preview": c_res["text_preview"],
        "had_kv_params": kv_params is not None,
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
    req_gp = len(slo_ok) / max(duration_s, 1e-6)
    ttft_p95 = pct(ttfts, 95)
    tpot_p95 = pct(tpots, 95)
    tail_pass = bool(ok) and ttft_p95 is not None and tpot_p95 is not None and ttft_p95 <= slo_ttft_ms and tpot_p95 <= slo_tpot_ms
    decode_tok_s = sum(max(0, r["tokens_out"] - 1) for r in ok) / max(duration_s, 1e-6)
    sample_err = next((r.get("error") for r in results if not r["ok"]), None)
    return {
        **extra,
        "input_len": input_len,
        "output_len": output_len,
        "num_requests": len(results),
        "completed": len(ok),
        "errors": errors,
        "sample_error": sample_err,
        "duration_s": round(duration_s, 3),
        "achieved_rps": round(achieved_rps, 4),
        "goodput_req_slo_rps": round(req_gp, 4),
        "goodput_req_slo_per_dollar": round(req_gp / cost_per_hr, 4),
        "tail_p95_pass": tail_pass,
        "tail_p95_rps_per_dollar": round(achieved_rps / cost_per_hr, 4) if tail_pass else 0.0,
        "decode_tok_per_s": round(decode_tok_s, 2),
        "ttft_p50_ms": pct(ttfts, 50),
        "ttft_p95_ms": ttft_p95,
        "ttft_p99_ms": pct(ttfts, 99),
        "tpot_p50_ms": pct(tpots, 50),
        "tpot_p95_ms": tpot_p95,
        "tpot_p99_ms": pct(tpots, 99),
        "prefill_rpc_p50_ms": pct(prefills, 50),
        "prefill_rpc_p95_ms": pct(prefills, 95),
        "handoff_first_tok_p50_ms": pct(handoffs, 50),
        "handoff_first_tok_p95_ms": pct(handoffs, 95),
        "request_latencies": [
            [round(r["ttft_ms"], 2), round(r["tpot_ms"], 2),
             round(r.get("prefill_rpc_ms", 0.0), 2), round(r.get("handoff_first_tok_ms", 0.0), 2)]
            for r in ok
        ],
    }


def fmt(v: Optional[float], w: int = 6) -> str:
    return f"{v:{w}.1f}" if v is not None else "   N/A"


def save_report(out_path: Path, report: Dict[str, Any]) -> None:
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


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
    return summarize_results(
        results, time.perf_counter() - t0, input_len, output_len,
        slo_ttft_ms, slo_tpot_ms, cost_per_hr,
        {"mode": "aggregated_2x_v1", "target_rps": target_rps},
    )


async def run_disagg_suite(
    connector_name: str,
    p_kv: Dict[str, Any],
    c_kv: Dict[str, Any],
    p_env: Dict[str, str],
    c_env: Dict[str, str],
    args: argparse.Namespace,
    help_text: str,
    vocab_size: int,
    workloads: List[Dict[str, Any]],
    out_path: Path,
    report: Dict[str, Any],
    section_key: str,
) -> None:
    out_dir = out_path.parent
    url0, url1 = "http://127.0.0.1:8100", "http://127.0.0.1:8200"
    tag = connector_name.lower()
    procs = [
        start_server(0, build_vllm_cmd(args.model, 8100, args.dtype, args.gpu_memory_utilization, args.max_model_len, help_text, p_kv), out_dir / f"optAv2_{tag}_producer.log", p_env),
        start_server(1, build_vllm_cmd(args.model, 8200, args.dtype, args.gpu_memory_utilization, args.max_model_len, help_text, c_kv), out_dir / f"optAv2_{tag}_consumer.log", c_env),
    ]
    section: Dict[str, Any] = {"status": "starting", "coherence_check": {}, "decode_calibration": [], "poisson": []}
    report[section_key] = section
    save_report(out_path, report)

    try:
        await wait_healthy([url0, url1], timeout_s=360.0)
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=512)) as session:
            chk = await disagg_request_v1(session, url0, url1, args.model, "The capital city of France is", 8, connector_name)
            section["coherence_check"] = chk
            save_report(out_path, report)
            print(
                f"[{connector_name} COHERENCE] ok={chk.get('ok')} had_kv_params={chk.get('had_kv_params')} "
                f"text={chk.get('text_preview')!r} ttft={fmt(chk.get('ttft_ms'))}ms handoff={fmt(chk.get('handoff_first_tok_ms'))}ms err={chk.get('error')}",
                flush=True,
            )
            if not chk.get("ok"):
                section["status"] = "coherence_failed"
                return

            # Warmup
            for i in range(4):
                await disagg_request_v1(session, url0, url1, args.model, make_prompt_ids(512, vocab_size, 700 + i), 16, connector_name)

            # Zero-prefill decode calibration
            print(f"\n[{connector_name}] Pure zero-prefill decode calibration...", flush=True)
            seed = 40000
            for L, out_len, concs in [(4096, 64, [4, 8]), (1024, 128, [8, 16, 32])]:
                for c in concs:
                    n_cal = max(c * 2, 24)
                    sem = asyncio.Semaphore(c)
                    res_list: List[Dict[str, Any]] = []
                    async def w(idx: int) -> None:
                        async with sem:
                            res_list.append(await disagg_request_v1(session, url0, url1, args.model, make_prompt_ids(L, vocab_size, seed + idx), out_len, connector_name))
                    t0 = time.perf_counter()
                    await asyncio.gather(*(w(i) for i in range(n_cal)))
                    row = summarize_results(
                        res_list, time.perf_counter() - t0, L, out_len,
                        500.0 if L == 4096 else 1000.0, 30.0 if L == 4096 else 50.0, args.cost_per_hour,
                        {"mode": f"{tag}_closed_loop", "concurrency": c},
                    )
                    seed += n_cal + 10
                    section["decode_calibration"].append(row)
                    save_report(out_path, report)
                    print(
                        f"  L={L:4d} out={out_len:3d} c={c:2d} | dec={row['decode_tok_per_s']:6.1f} tok/s | "
                        f"P_p50={fmt(row['prefill_rpc_p50_ms'])}ms | H_p50={fmt(row['handoff_first_tok_p50_ms'])}ms | "
                        f"TPOT p50={fmt(row['tpot_p50_ms'])} p95={fmt(row['tpot_p95_ms'])}ms | err={row['errors']}",
                        flush=True,
                    )

            # Poisson load comparison
            seed = 20000
            for wl in workloads:
                print(f"\n[{connector_name}] Workload {wl['name']} (n={args.num_requests}/rate)", flush=True)
                for lam in wl["rates"]:
                    rng = random.Random(seed)
                    tasks: List[asyncio.Task[Dict[str, Any]]] = []
                    t0 = time.perf_counter()
                    for i in range(args.num_requests):
                        pids = make_prompt_ids(wl["input_len"], vocab_size, seed + i)
                        tasks.append(asyncio.create_task(disagg_request_v1(session, url0, url1, args.model, pids, wl["output_len"], connector_name)))
                        if i + 1 < args.num_requests:
                            await asyncio.sleep(rng.expovariate(lam))
                    results = await asyncio.gather(*tasks)
                    row = summarize_results(
                        results, time.perf_counter() - t0, wl["input_len"], wl["output_len"],
                        wl["slo_ttft_ms"], wl["slo_tpot_ms"], args.cost_per_hour,
                        {"mode": tag, "target_rps": lam},
                    )
                    seed += args.num_requests + 10
                    section["poisson"].append(row)
                    save_report(out_path, report)
                    print(
                        f"  λ={lam:4.1f} | ach={row['achieved_rps']:5.2f} rps | "
                        f"TTFT p95={fmt(row['ttft_p95_ms'], 7)}ms (P={fmt(row['prefill_rpc_p95_ms'])} + H={fmt(row['handoff_first_tok_p95_ms'])}) | "
                        f"TPOT p95={fmt(row['tpot_p95_ms'])}ms | "
                        f"tail={row['tail_p95_pass']} ({row['tail_p95_rps_per_dollar']:.2f}) | "
                        f"req_gp={row['goodput_req_slo_per_dollar']:.2f} rps/$ | err={row['errors']}",
                        flush=True,
                    )
            section["status"] = "completed"
    except Exception as e:
        section["status"] = "error"
        section["error"] = str(e)
        print(f"[{connector_name} ERROR] {e}", flush=True)
    finally:
        stop_servers(procs)
        save_report(out_path, report)


async def run_all(args: argparse.Namespace) -> None:
    from transformers import AutoConfig
    import vllm

    cfg = AutoConfig.from_pretrained(args.model)
    vocab_size = int(getattr(cfg, "vocab_size", 32000))
    help_text = ""
    try:
        help_text = subprocess.check_output(
            [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--help"],
            stderr=subprocess.STDOUT, text=True, timeout=60,
        )
    except Exception:
        pass

    out_path = Path(args.output)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    workloads = [
        {"name": "4096_64_tight", "input_len": 4096, "output_len": 64, "slo_ttft_ms": 500.0, "slo_tpot_ms": 30.0, "rates": [0.5, 1.0, 2.0, 3.0, 4.0]},
        {"name": "1024_128_balanced", "input_len": 1024, "output_len": 128, "slo_ttft_ms": 1000.0, "slo_tpot_ms": 50.0, "rates": [1.0, 2.0, 4.0, 6.0]},
    ]

    report: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "dtype": args.dtype,
        "cost_per_hour_2gpu_usd": args.cost_per_hour,
        "engine": "vllm",
        "engine_version": getattr(vllm, "__version__", "unknown"),
        "vllm_use_v1": 1,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "gpus": get_gpu_info(),
        "git_commit": os.environ.get("HETERODISAGG_GIT_COMMIT", "unknown"),
        "num_requests_per_rate": args.num_requests,
        "aggregated_2x_v1": [],
        "nixl_1p1d": {},
        "mooncake_1p1d": {},
    }

    # ---- PHASE 1: 2x Aggregated (V1 Engine Baseline) ----
    print("\n================ PHASE 1: 2x AGGREGATED (VLLM_USE_V1=1) ================", flush=True)
    url0, url1 = "http://127.0.0.1:8100", "http://127.0.0.1:8200"
    agg_procs = [
        start_server(0, build_vllm_cmd(args.model, 8100, args.dtype, args.gpu_memory_utilization, args.max_model_len, help_text), out_dir / "optAv2_agg_gpu0.log"),
        start_server(1, build_vllm_cmd(args.model, 8200, args.dtype, args.gpu_memory_utilization, args.max_model_len, help_text), out_dir / "optAv2_agg_gpu1.log"),
    ]
    try:
        await wait_healthy([url0, url1], timeout_s=360.0)
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=512)) as session:
            await asyncio.gather(
                stream_completion(session, url0, args.model, make_prompt_ids(256, vocab_size, 1), 16),
                stream_completion(session, url1, args.model, make_prompt_ids(256, vocab_size, 2), 16),
            )
            seed = 20000
            for wl in workloads:
                print(f"\n[AGG-2 V1] Workload {wl['name']} (n={args.num_requests}/rate)", flush=True)
                for lam in wl["rates"]:
                    row = await run_agg_poisson(
                        session, [url0, url1], args.model, wl["input_len"], wl["output_len"],
                        lam, args.num_requests, vocab_size, seed,
                        wl["slo_ttft_ms"], wl["slo_tpot_ms"], args.cost_per_hour,
                    )
                    seed += args.num_requests + 10
                    report["aggregated_2x_v1"].append(row)
                    save_report(out_path, report)
                    print(
                        f"  λ={lam:4.1f} | ach={row['achieved_rps']:5.2f} rps | "
                        f"TTFT p95={fmt(row['ttft_p95_ms'], 7)}ms | TPOT p95={fmt(row['tpot_p95_ms'])}ms | "
                        f"tail={row['tail_p95_pass']} ({row['tail_p95_rps_per_dollar']:.2f}) | "
                        f"req_gp={row['goodput_req_slo_per_dollar']:.2f} rps/$ | err={row['errors']}",
                        flush=True,
                    )
    finally:
        stop_servers(agg_procs)

    # ---- PHASE 2: NixlConnector (V1) ----
    print("\n================ PHASE 2: 1P -> 1D NixlConnector (V1) ================", flush=True)
    await run_disagg_suite(
        connector_name="NixlConnector",
        p_kv={"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
        c_kv={"kv_connector": "NixlConnector", "kv_role": "kv_consumer"},
        p_env={"VLLM_NIXL_SIDE_CHANNEL_PORT": "5600", "UCX_NET_DEVICES": "all"},
        c_env={"VLLM_NIXL_SIDE_CHANNEL_PORT": "5700", "UCX_NET_DEVICES": "all"},
        args=args, help_text=help_text, vocab_size=vocab_size, workloads=workloads,
        out_path=out_path, report=report, section_key="nixl_1p1d",
    )

    # ---- PHASE 3: MooncakeConnector (V1, if supported in build) ----
    print("\n================ PHASE 3: 1P -> 1D MooncakeConnector (V1) ================", flush=True)
    mc_check = subprocess.run(
        [sys.executable, "-c", "import mooncake.engine; from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_connector import MooncakeConnector; print('MOONCAKE_OK')"],
        capture_output=True, text=True, timeout=30,
    )
    if mc_check.returncode == 0 and "MOONCAKE_OK" in mc_check.stdout:
        await run_disagg_suite(
            connector_name="MooncakeConnector",
            p_kv={"kv_connector": "MooncakeConnector", "kv_role": "kv_producer"},
            c_kv={"kv_connector": "MooncakeConnector", "kv_role": "kv_consumer"},
            p_env={"MOONCAKE_PROTOCOL": "tcp"},
            c_env={"MOONCAKE_PROTOCOL": "tcp"},
            args=args, help_text=help_text, vocab_size=vocab_size, workloads=workloads,
            out_path=out_path, report=report, section_key="mooncake_1p1d",
        )
    else:
        msg = (mc_check.stderr or mc_check.stdout).strip()[-400:]
        print(f"[MooncakeConnector SKIPPED] {msg}", flush=True)
        report["mooncake_1p1d"] = {"status": "unavailable", "reason": msg}
        save_report(out_path, report)

    print(f"\n[DONE] Saved Option A v2 report to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--cost-per-hour", type=float, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--num-requests", type=int, default=60)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
