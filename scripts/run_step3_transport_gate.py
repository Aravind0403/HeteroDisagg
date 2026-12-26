#!/usr/bin/env python3
"""Step 3: vLLM v0.12.0 Connector Transport Gate (Same-Host 2x GPU).

Diagnoses and gates real non-wire KV handoff overhead before spending on a
multi-GPU heterogeneous cluster (Step 4).

Measures on the SAME 2-GPU host under pinned vLLM v0.12.0 (V1 engine):
  1. Hardware & UCX transport diagnostics:
     - nvidia-smi topo -m
     - torch.cuda.can_device_access_peer(0, 1)
     - raw 234.9 MB (L=4096 Qwen2.5-7B FP16 KV) GPU0->GPU1 transfer bandwidth
     - /dev/shm size, ucx_info -d transports, available vLLM v1 connectors
  2. 2x Aggregated V1 baseline:
     - (4096, 64) tight SLO  (TTFT <= 500ms, TPOT <= 30ms p95)
     - (8192, 64) balanced SLO (TTFT <= 1000ms, TPOT <= 50ms p95)
  3. NixlConnector transport ablations (with UCX_LOG_LEVEL=info to prove actual path):
     - Variant A: cuda_ipc_sm  (UCX_TLS=cuda_ipc,cuda_copy,sm)
     - Variant B: cuda_ipc_only (UCX_TLS=cuda_ipc,cuda_copy,self,tcp) -- only if A slow/fails
     - Variant C: nixl_default (skip; already measured 6,909 ms in Option A v2)
     - Optional: MooncakeConnector if importable in v0.12.0

Explicitly separates:
  - wire_floor_ms = payload_bytes / measured_peer_gbps
  - non_wire_overhead_ms = handoff_first_tok_p50_ms - wire_floor_ms
Gate criteria at L=4096 (c=1):
  - PASS:       non_wire_overhead_ms < 50 ms
  - BORDERLINE: 50 <= non_wire_overhead_ms < 100 ms
  - FAIL:       non_wire_overhead_ms >= 100 ms
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import shlex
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

# Qwen2.5-7B-Instruct KV footprint (bfloat16/fp16, 28 layers, 4 kv heads, 128 head_dim)
QWEN7B_KV_BYTES_PER_TOK = 2 * 28 * 4 * 128 * 2  # 57,344 B/tok (56 KiB/tok)


def pct(vals: List[float], p: float) -> Optional[float]:
    if not vals:
        return None
    return round(float(np.percentile(np.array(vals, dtype=np.float64), p)), 3)


def fmt(v: Optional[float], w: int = 6) -> str:
    return f"{v:{w}.1f}" if v is not None else "   N/A"


def save_report(out_path: Path, report: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def run_shell(cmd: str, timeout: float = 30.0) -> str:
    try:
        p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
        return (p.stdout + ("\n" + p.stderr if p.stderr.strip() else "")).strip()
    except Exception as e:
        return f"ERR: {e}"


def collect_diagnostics(payload_bytes_4k: int) -> Dict[str, Any]:
    diag: Dict[str, Any] = {}
    diag["gpus"] = run_shell("nvidia-smi --query-gpu=index,name,memory.total,driver_version,pci.bus_id --format=csv,noheader")
    diag["topo"] = run_shell("nvidia-smi topo -m")
    diag["dev_shm"] = run_shell("df -h /dev/shm")
    diag["ipc_info"] = run_shell("ls -ld /dev/shm; cat /proc/self/status | grep -E 'CapEff|NoNewPrivs|Seccomp' || true")
    diag["ucx_transports"] = run_shell(
        "(command -v ucx_info >/dev/null && ucx_info -d | grep -E 'Transport:|Device:' | head -n 40) || "
        "python3 -c 'import glob,subprocess; p=glob.glob(\"/usr/local/lib/**/ucx_info\",recursive=True); print(p)'"
    )
    diag["vllm_connectors"] = run_shell(
        "python3 -c \""
        "import pkgutil, vllm.distributed.kv_transfer.kv_connector.v1 as kv1; "
        "print([m.name for m in pkgutil.iter_modules(kv1.__path__)])\""
    )
    diag["nixl_info"] = run_shell(
        "python3 -c \""
        "import nixl; print('nixl_file:', nixl.__file__); "
        "from importlib.metadata import version; print('nixl_ver:', version('nixl'))\""
    )

    # Measure raw GPU0 -> GPU1 peer copy bandwidth (both peer P2P and host-staged)
    bw_script = f"""
import time, torch
n_bytes = {payload_bytes_4k}
n_elems = n_bytes // 2
can_p2p = bool(torch.cuda.can_device_access_peer(0, 1)) if torch.cuda.device_count() >= 2 else False
print("can_p2p_0_1:", can_p2p)
if torch.cuda.device_count() >= 2:
    src = torch.empty(n_elems, dtype=torch.float16, device="cuda:0")
    dst = torch.empty(n_elems, dtype=torch.float16, device="cuda:1")
    for _ in range(3):
        dst.copy_(src, non_blocking=False)
    torch.cuda.synchronize()
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        dst.copy_(src, non_blocking=False)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    med_ms = sorted(times)[len(times)//2]
    print(f"copy_0_to_1_med_ms: {{med_ms:.3f}}")
    print(f"copy_0_to_1_gbps_dec: {{(n_bytes * 8 / (med_ms/1000.0)) / 1e9:.2f}}")
    print(f"copy_0_to_1_GBs: {{(n_bytes / (med_ms/1000.0)) / 1e9:.2f}}")
    # Also host-staged copy (upper bound for non-IPC host bounce)
    cpu = torch.empty(n_elems, dtype=torch.float16, pin_memory=True)
    for _ in range(2):
        cpu.copy_(src, non_blocking=False); dst.copy_(cpu, non_blocking=False)
    torch.cuda.synchronize()
    stimes = []
    for _ in range(6):
        t0 = time.perf_counter()
        cpu.copy_(src, non_blocking=False)
        dst.copy_(cpu, non_blocking=False)
        torch.cuda.synchronize()
        stimes.append((time.perf_counter() - t0) * 1000.0)
    smed = sorted(stimes)[len(stimes)//2]
    print(f"host_staged_med_ms: {{smed:.3f}}")
    print(f"host_staged_GBs: {{(n_bytes / (smed/1000.0)) / 1e9:.2f}}")
"""
    raw_bw = run_shell(f"python3 -c {shlex.quote(bw_script)}", timeout=60.0)
    diag["peer_bw_raw"] = raw_bw
    for k, pat in [
        ("can_p2p_0_1", r"can_p2p_0_1:\s*(\w+)"),
        ("copy_0_to_1_med_ms", r"copy_0_to_1_med_ms:\s*([\d.]+)"),
        ("copy_0_to_1_GBs", r"copy_0_to_1_GBs:\s*([\d.]+)"),
        ("host_staged_med_ms", r"host_staged_med_ms:\s*([\d.]+)"),
        ("host_staged_GBs", r"host_staged_GBs:\s*([\d.]+)"),
    ]:
        m = re.search(pat, raw_bw)
        if m:
            val = m.group(1)
            diag[k] = (val == "True") if k == "can_p2p_0_1" else float(val)
    return diag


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
    if "--no-enable-log-requests" in help_text:
        cmd.append("--no-enable-log-requests")
    elif "--disable-log-requests" in help_text:
        cmd.append("--disable-log-requests")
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


def extract_transport_evidence(log_path: Path) -> List[str]:
    if not log_path.exists():
        return []
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    pat = re.compile(
        r"(UCX INFO|UCX WARN|UCX ERROR|NIXL INFO|NIXL WARN|NIXL ERROR|"
        r"Backend .* was instantiated|cuda_ipc|cuda_copy|posix|sysv|cma|"
        r"KV Transfer metrics|Registering KV_Caches|layout to HND|ep .* using)",
        re.IGNORECASE,
    )
    hits = [ln.strip() for ln in text.splitlines() if pat.search(ln)]
    # Deduplicate while preserving order, keep up to 40 informative lines
    seen = set()
    uniq: List[str] = []
    for h in hits:
        key = re.sub(r"\d{2}:\d{2}:\d{2}|\d{4}-\d{2}-\d{2}", "", h)[:140]
        if key not in seen:
            seen.add(key)
            uniq.append(h[:240])
        if len(uniq) >= 40:
            break
    return uniq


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
    req_id = f"step3-{uuid.uuid4().hex[:12]}"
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
    wire_floor_ms: Optional[float],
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
    h50 = pct(handoffs, 50)
    h95 = pct(handoffs, 95)
    non_wire_p50 = round(h50 - wire_floor_ms, 3) if (h50 is not None and wire_floor_ms is not None) else None
    non_wire_p95 = round(h95 - wire_floor_ms, 3) if (h95 is not None and wire_floor_ms is not None) else None
    tail_pass = bool(ok) and ttft_p95 is not None and tpot_p95 is not None and ttft_p95 <= slo_ttft_ms and tpot_p95 <= slo_tpot_ms
    decode_tok_s = sum(max(0, r["tokens_out"] - 1) for r in ok) / max(duration_s, 1e-6)
    return {
        **extra,
        "input_len": input_len,
        "output_len": output_len,
        "num_requests": len(results),
        "completed": len(ok),
        "errors": errors,
        "sample_error": next((r.get("error") for r in results if not r["ok"]), None),
        "duration_s": round(duration_s, 3),
        "achieved_rps": round(achieved_rps, 4),
        "goodput_req_slo_rps": round(req_gp, 4),
        "goodput_req_slo_per_dollar": round(req_gp / cost_per_hr, 4),
        "tail_p95_pass": tail_pass,
        "tail_p95_rps_per_dollar": round(achieved_rps / cost_per_hr, 4) if tail_pass else 0.0,
        "decode_tok_per_s": round(decode_tok_s, 2),
        "ttft_p50_ms": pct(ttfts, 50),
        "ttft_p95_ms": ttft_p95,
        "tpot_p50_ms": pct(tpots, 50),
        "tpot_p95_ms": tpot_p95,
        "prefill_rpc_p50_ms": pct(prefills, 50),
        "prefill_rpc_p95_ms": pct(prefills, 95),
        "handoff_first_tok_p50_ms": h50,
        "handoff_first_tok_p95_ms": h95,
        "wire_floor_ms": round(wire_floor_ms, 3) if wire_floor_ms is not None else None,
        "non_wire_overhead_p50_ms": non_wire_p50,
        "non_wire_overhead_p95_ms": non_wire_p95,
    }


def classify_gate(non_wire_ms: Optional[float]) -> str:
    if non_wire_ms is None:
        return "UNKNOWN"
    if non_wire_ms < 50.0:
        return "PASS (<50ms)"
    if non_wire_ms < 100.0:
        return "BORDERLINE (50-100ms)"
    return "FAIL (>=100ms)"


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
        slo_ttft_ms, slo_tpot_ms, cost_per_hr, None,
        {"mode": "aggregated_2x_v1", "target_rps": target_rps},
    )


async def run_variant(
    variant_label: str,
    connector_name: str,
    p_kv: Dict[str, Any],
    c_kv: Dict[str, Any],
    extra_env: Dict[str, str],
    args: argparse.Namespace,
    help_text: str,
    vocab_size: int,
    workloads: List[Dict[str, Any]],
    peer_bw_GBs: Optional[float],
    out_path: Path,
    report: Dict[str, Any],
) -> Dict[str, Any]:
    out_dir = out_path.parent
    url0, url1 = "http://127.0.0.1:8100", "http://127.0.0.1:8200"
    p_log = out_dir / f"step3_{variant_label}_producer.log"
    c_log = out_dir / f"step3_{variant_label}_consumer.log"
    p_env = {**extra_env, "VLLM_NIXL_SIDE_CHANNEL_PORT": "5600"}
    c_env = {**extra_env, "VLLM_NIXL_SIDE_CHANNEL_PORT": "5700"}

    print(f"\n================ VARIANT: {variant_label} ({connector_name}) ================", flush=True)
    print(f"[ENV] {extra_env}", flush=True)
    procs = [
        start_server(0, build_vllm_cmd(args.model, 8100, args.dtype, args.gpu_memory_utilization, args.max_model_len, help_text, p_kv), p_log, p_env),
        start_server(1, build_vllm_cmd(args.model, 8200, args.dtype, args.gpu_memory_utilization, args.max_model_len, help_text, c_kv), c_log, c_env),
    ]
    sec: Dict[str, Any] = {
        "variant": variant_label,
        "connector": connector_name,
        "env": extra_env,
        "status": "starting",
        "coherence_check": {},
        "isolated_handoff": [],
        "poisson": [],
        "gate_4k_c1": "UNKNOWN",
        "producer_transport_logs": [],
        "consumer_transport_logs": [],
    }
    report["variants"][variant_label] = sec
    save_report(out_path, report)

    try:
        await wait_healthy([url0, url1], timeout_s=360.0)
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=256)) as session:
            chk = await disagg_request_v1(session, url0, url1, args.model, "The capital city of France is", 8, connector_name)
            sec["coherence_check"] = chk
            save_report(out_path, report)
            print(
                f"[{variant_label} COHERENCE] ok={chk.get('ok')} had_kv={chk.get('had_kv_params')} "
                f"text={chk.get('text_preview')!r} ttft={fmt(chk.get('ttft_ms'))}ms H={fmt(chk.get('handoff_first_tok_ms'))}ms err={chk.get('error')}",
                flush=True,
            )
            if not chk.get("ok"):
                sec["status"] = "coherence_failed"
                return sec

            # Warmup
            for i in range(4):
                await disagg_request_v1(session, url0, url1, args.model, make_prompt_ids(512, vocab_size, 900 + i), 16, connector_name)

            # Isolated handoff gate (c=1 and c=4)
            print(f"\n[{variant_label}] Isolated handoff gate...", flush=True)
            seed = 50000
            h4k_nonwire: Optional[float] = None
            for L, out_len, c, n_req in [(4096, 64, 1, 12), (4096, 64, 4, 16), (8192, 64, 1, 8)]:
                payload_bytes = L * QWEN7B_KV_BYTES_PER_TOK
                wire_ms = (payload_bytes / (peer_bw_GBs * 1e9)) * 1000.0 if peer_bw_GBs and peer_bw_GBs > 0 else None
                sem = asyncio.Semaphore(c)
                res_list: List[Dict[str, Any]] = []

                async def w(idx: int) -> None:
                    async with sem:
                        res_list.append(await disagg_request_v1(
                            session, url0, url1, args.model,
                            make_prompt_ids(L, vocab_size, seed + idx), out_len, connector_name,
                        ))

                t0 = time.perf_counter()
                await asyncio.gather(*(w(i) for i in range(n_req)))
                row = summarize_results(
                    res_list, time.perf_counter() - t0, L, out_len,
                    500.0 if L == 4096 else 1000.0, 30.0 if L == 4096 else 50.0,
                    args.cost_per_hour, wire_ms,
                    {"concurrency": c, "payload_mb": round(payload_bytes / 1e6, 2)},
                )
                seed += n_req + 10
                sec["isolated_handoff"].append(row)
                save_report(out_path, report)
                if L == 4096 and c == 1:
                    h4k_nonwire = row["non_wire_overhead_p50_ms"]
                    sec["gate_4k_c1"] = classify_gate(h4k_nonwire)
                print(
                    f"  L={L:4d} c={c} | P50={fmt(row['prefill_rpc_p50_ms'])}ms | H50={fmt(row['handoff_first_tok_p50_ms'])}ms "
                    f"H95={fmt(row['handoff_first_tok_p95_ms'])}ms | wire={fmt(row['wire_floor_ms'])}ms | "
                    f"nonwire50={fmt(row['non_wire_overhead_p50_ms'])}ms | TPOT95={fmt(row['tpot_p95_ms'])}ms | err={row['errors']}",
                    flush=True,
                )
            print(f"[{variant_label} GATE @ L=4096 c=1] {sec['gate_4k_c1']} (non-wire p50={h4k_nonwire} ms)", flush=True)

            # Run Poisson ONLY if non-wire handoff is promising (< 200 ms) to save lease cost
            if h4k_nonwire is not None and h4k_nonwire < 200.0:
                seed = 30000
                for wl in workloads:
                    print(f"\n[{variant_label}] Poisson {wl['name']} (n={wl['n']}/rate)", flush=True)
                    for lam in wl["rates"]:
                        rng = random.Random(seed)
                        tasks: List[asyncio.Task[Dict[str, Any]]] = []
                        payload_bytes = wl["input_len"] * QWEN7B_KV_BYTES_PER_TOK
                        wire_ms = (payload_bytes / (peer_bw_GBs * 1e9)) * 1000.0 if peer_bw_GBs and peer_bw_GBs > 0 else None
                        t0 = time.perf_counter()
                        for i in range(wl["n"]):
                            pids = make_prompt_ids(wl["input_len"], vocab_size, seed + i)
                            tasks.append(asyncio.create_task(
                                disagg_request_v1(session, url0, url1, args.model, pids, wl["output_len"], connector_name)
                            ))
                            if i + 1 < wl["n"]:
                                await asyncio.sleep(rng.expovariate(lam))
                        results = await asyncio.gather(*tasks)
                        row = summarize_results(
                            results, time.perf_counter() - t0, wl["input_len"], wl["output_len"],
                            wl["slo_ttft_ms"], wl["slo_tpot_ms"], args.cost_per_hour, wire_ms,
                            {"target_rps": lam},
                        )
                        seed += wl["n"] + 10
                        sec["poisson"].append(row)
                        save_report(out_path, report)
                        print(
                            f"  λ={lam:4.1f} | ach={row['achieved_rps']:4.2f} | "
                            f"TTFT95={fmt(row['ttft_p95_ms'], 6)}ms (P={fmt(row['prefill_rpc_p95_ms'])}+H={fmt(row['handoff_first_tok_p95_ms'])}) | "
                            f"TPOT95={fmt(row['tpot_p95_ms'])}ms | tail={row['tail_p95_pass']} ({row['tail_p95_rps_per_dollar']:.2f}) | "
                            f"req_gp={row['goodput_req_slo_per_dollar']:.2f} rps/$ | err={row['errors']}",
                            flush=True,
                        )
            else:
                print(f"[{variant_label}] Skipping full Poisson sweep (non-wire p50={h4k_nonwire} ms >= 200 ms).", flush=True)
            sec["status"] = "completed"
    except Exception as e:
        sec["status"] = "error"
        sec["error"] = str(e)
        print(f"[{variant_label} ERROR] {e}", flush=True)
    finally:
        stop_servers(procs)
        sec["producer_transport_logs"] = extract_transport_evidence(p_log)
        sec["consumer_transport_logs"] = extract_transport_evidence(c_log)
        save_report(out_path, report)
    return sec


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

    print("================ DIAGNOSTICS ================", flush=True)
    diag = collect_diagnostics(4096 * QWEN7B_KV_BYTES_PER_TOK)
    for k in ["gpus", "topo", "dev_shm", "ucx_transports", "vllm_connectors", "nixl_info", "peer_bw_raw"]:
        print(f"--- {k} ---\n{diag.get(k, '')}\n", flush=True)
    peer_bw_GBs = diag.get("copy_0_to_1_GBs")

    workloads = [
        {"name": "4096_64_tight", "input_len": 4096, "output_len": 64, "slo_ttft_ms": 500.0, "slo_tpot_ms": 30.0, "rates": [0.5, 1.0, 2.0], "n": args.num_requests},
        {"name": "8192_64_balanced", "input_len": 8192, "output_len": 64, "slo_ttft_ms": 1000.0, "slo_tpot_ms": 50.0, "rates": [0.5, 1.0], "n": max(24, args.num_requests // 2)},
    ]

    report: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "dtype": args.dtype,
        "cost_per_hour_2gpu_usd": args.cost_per_hour,
        "engine": "vllm",
        "engine_version": getattr(vllm, "__version__", "unknown"),
        "vllm_image": os.environ.get("HETERODISAGG_VLLM_IMAGE", "unknown"),
        "vllm_use_v1": 1,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "git_commit": os.environ.get("HETERODISAGG_GIT_COMMIT", "unknown"),
        "diagnostics": diag,
        "aggregated_2x_v1": [],
        "variants": {},
    }
    save_report(out_path, report)

    # Variant A: NixlConnector with pinned UCX_TLS=cuda_ipc,cuda_copy,sm
    v_a = await run_variant(
        variant_label="nixl_ucx_cuda_ipc_sm",
        connector_name="NixlConnector",
        p_kv={"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
        c_kv={"kv_connector": "NixlConnector", "kv_role": "kv_consumer"},
        extra_env={"UCX_TLS": "cuda_ipc,cuda_copy,sm", "UCX_LOG_LEVEL": "info"},
        args=args, help_text=help_text, vocab_size=vocab_size, workloads=workloads,
        peer_bw_GBs=peer_bw_GBs, out_path=out_path, report=report,
    )

    # Variant B (only if A didn't PASS <50ms): explicit cuda_ipc,cuda_copy,self,tcp without sm
    if not str(v_a.get("gate_4k_c1", "")).startswith("PASS"):
        await run_variant(
            variant_label="nixl_ucx_ipc_tcp",
            connector_name="NixlConnector",
            p_kv={"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
            c_kv={"kv_connector": "NixlConnector", "kv_role": "kv_consumer"},
            extra_env={"UCX_TLS": "cuda_ipc,cuda_copy,self,tcp", "UCX_LOG_LEVEL": "info"},
            args=args, help_text=help_text, vocab_size=vocab_size, workloads=workloads,
            peer_bw_GBs=peer_bw_GBs, out_path=out_path, report=report,
        )

    # Variant C: NixlConnector with UCX_TLS=cuda_copy,sm,tcp (explicit non-IPC check) only if A failed completely
    if v_a.get("status") != "completed":
        await run_variant(
            variant_label="nixl_ucx_copy_sm_tcp",
            connector_name="NixlConnector",
            p_kv={"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
            c_kv={"kv_connector": "NixlConnector", "kv_role": "kv_consumer"},
            extra_env={"UCX_TLS": "cuda_copy,sm,tcp", "UCX_LOG_LEVEL": "info"},
            args=args, help_text=help_text, vocab_size=vocab_size, workloads=workloads,
            peer_bw_GBs=peer_bw_GBs, out_path=out_path, report=report,
        )

    # Baseline: 2x Aggregated V1 (same v0.12.0 digest, same workloads)
    print("\n================ BASELINE: 2x AGGREGATED (v0.12.0 V1) ================", flush=True)
    url0, url1 = "http://127.0.0.1:8100", "http://127.0.0.1:8200"
    agg_procs = [
        start_server(0, build_vllm_cmd(args.model, 8100, args.dtype, args.gpu_memory_utilization, args.max_model_len, help_text), out_dir / "step3_agg_gpu0.log"),
        start_server(1, build_vllm_cmd(args.model, 8200, args.dtype, args.gpu_memory_utilization, args.max_model_len, help_text), out_dir / "step3_agg_gpu1.log"),
    ]
    try:
        await wait_healthy([url0, url1], timeout_s=360.0)
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=256)) as session:
            await asyncio.gather(
                stream_completion(session, url0, args.model, make_prompt_ids(256, vocab_size, 1), 16),
                stream_completion(session, url1, args.model, make_prompt_ids(256, vocab_size, 2), 16),
            )
            seed = 30000
            for wl in workloads:
                print(f"\n[AGG-2 V1] Poisson {wl['name']} (n={wl['n']}/rate)", flush=True)
                for lam in wl["rates"]:
                    row = await run_agg_poisson(
                        session, [url0, url1], args.model, wl["input_len"], wl["output_len"],
                        lam, wl["n"], vocab_size, seed,
                        wl["slo_ttft_ms"], wl["slo_tpot_ms"], args.cost_per_hour,
                    )
                    seed += wl["n"] + 10
                    report["aggregated_2x_v1"].append(row)
                    save_report(out_path, report)
                    print(
                        f"  λ={lam:4.1f} | ach={row['achieved_rps']:4.2f} | "
                        f"TTFT95={fmt(row['ttft_p95_ms'], 6)}ms | TPOT95={fmt(row['tpot_p95_ms'])}ms | "
                        f"tail={row['tail_p95_pass']} ({row['tail_p95_rps_per_dollar']:.2f}) | "
                        f"req_gp={row['goodput_req_slo_per_dollar']:.2f} rps/$ | err={row['errors']}",
                        flush=True,
                    )
    finally:
        stop_servers(agg_procs)

    print(f"\n[DONE] Saved Step 3 report to {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--cost-per-hour", type=float, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.82)
    parser.add_argument("--max-model-len", type=int, default=9216)
    parser.add_argument("--num-requests", type=int, default=40)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
