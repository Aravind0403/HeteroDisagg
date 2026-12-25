#!/usr/bin/env python3
"""Option B Single-GPU vLLM Serving Profiler.

Measures three empirical curves on ONE GPU running real vLLM continuous batching:
  1. Prefill capacity curve:    (input_len, concurrency) -> req/s, TTFT p50/p95/p99
  2. Decode capacity curve:     (input_len, concurrency) -> decode tok/s, TPOT p50/p95/p99
  3. Aggregated mixed workload: (input_len, output_len, Poisson λ) -> per-request (TTFT, TPOT)

Emits a standardized JSON profile consumed by scripts/analyze_decision_boundary.py.

Usage (on a rented GPU with vLLM installed):
  python3 scripts/profile_single_gpu_vllm.py \
    --gpu-label rtx3090 --cost-per-hour 0.166 \
    --model Qwen/Qwen2.5-7B-Instruct \
    --output benchmarks/option_b_rtx3090_qwen7b.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import aiohttp
import numpy as np


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    return round(float(np.percentile(np.array(vals, dtype=np.float64), p)), 3)


def get_git_metadata() -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        branch = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        return {"commit_hash": commit, "branch": branch}
    except Exception:
        return {
            "commit_hash": os.environ.get("HETERODISAGG_GIT_COMMIT", "unknown"),
            "branch": os.environ.get("HETERODISAGG_GIT_BRANCH", "unknown"),
        }


def get_gpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"gpu_name": "unknown", "vram_gb": 0.0, "driver": "unknown"}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        name, mem_mb, driver = [x.strip() for x in out.split(",")]
        info = {"gpu_name": name, "vram_gb": round(float(mem_mb) / 1024.0, 2), "driver": driver}
    except Exception as e:
        info["error"] = str(e)
    return info


def get_model_kv_bytes_per_token(model_id: str, dtype: str = "bfloat16") -> Tuple[int, Dict[str, Any]]:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_id)
    num_layers = int(getattr(cfg, "num_hidden_layers"))
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads")))
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
    bytes_per_elem = 2 if dtype in ("float16", "bfloat16", "half", "bf16", "fp16") else (1 if "fp8" in dtype else 4)
    kv_bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * bytes_per_elem
    return kv_bytes_per_token, {
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "bytes_per_elem": bytes_per_elem,
    }


def make_prompt_ids(target_len: int, vocab_size: int, seed: int) -> List[int]:
    """Generate unique deterministic token IDs to avoid prefix-caching hits."""
    rng = random.Random(seed)
    lo = min(1000, max(10, vocab_size // 10))
    hi = max(lo + 100, min(vocab_size - 100, 50000))
    return [rng.randint(lo, hi) for _ in range(target_len)]


async def wait_for_server(base_url: str, timeout_s: float = 300.0) -> None:
    deadline = time.monotonic() + timeout_s
    async with aiohttp.ClientSession() as session:
        while time.monotonic() < deadline:
            try:
                async with session.get(f"{base_url}/health", timeout=aiohttp.ClientTimeout(total=5)) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            await asyncio.sleep(2.0)
    raise TimeoutError(f"vLLM server at {base_url} did not become healthy within {timeout_s}s")


async def scrape_preemptions(base_url: str, session: aiohttp.ClientSession) -> int:
    try:
        async with session.get(f"{base_url}/metrics", timeout=aiohttp.ClientTimeout(total=5)) as resp:
            if resp.status != 200:
                return 0
            text = await resp.text()
            total = 0.0
            for line in text.splitlines():
                if line.startswith("vllm:num_preemptions_total") or line.startswith("vllm:num_preemptions{"):
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        total += float(parts[-1])
            return int(total)
    except Exception:
        return 0


async def send_streaming_completion(
    session: aiohttp.ClientSession,
    base_url: str,
    model_id: str,
    prompt_ids: List[int],
    max_tokens: int,
) -> Dict[str, Any]:
    """Streams /v1/completions with ignore_eos=True to measure exact TTFT and TPOT."""
    payload = {
        "model": model_id,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    t_last: Optional[float] = None
    chunks = 0
    itls_ms: List[float] = []
    prev_t: Optional[float] = None

    try:
        async with session.post(
            f"{base_url}/v1/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=180),
        ) as resp:
            if resp.status != 200:
                return {"ok": False, "error": f"HTTP {resp.status}"}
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
                text = choices[0].get("text", "")
                # Skip empty metadata chunks
                if text == "" and t_first is None:
                    continue
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                else:
                    itls_ms.append((now - (prev_t or now)) * 1000.0)
                prev_t = now
                t_last = now
                chunks += 1
    except Exception as e:
        return {"ok": False, "error": str(e)}

    if t_first is None:
        return {"ok": False, "error": "no_token_received"}

    ttft_ms = (t_first - t_start) * 1000.0
    t_end = t_last or t_first
    decode_tokens = max(0, max_tokens - 1) if chunks >= max_tokens else max(0, chunks - 1)
    if decode_tokens > 0 and t_end > t_first:
        tpot_ms = ((t_end - t_first) * 1000.0) / decode_tokens
    else:
        tpot_ms = 0.0
    return {
        "ok": True,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "mean_itl_ms": float(np.mean(itls_ms)) if itls_ms else tpot_ms,
        "tokens_out": max(chunks, 1),
        "total_s": t_end - t_start,
    }


async def run_closed_loop(
    session: aiohttp.ClientSession,
    base_url: str,
    model_id: str,
    input_len: int,
    output_len: int,
    concurrency: int,
    num_requests: int,
    vocab_size: int,
    seed_offset: int,
) -> Dict[str, Any]:
    pre_before = await scrape_preemptions(base_url, session)
    sem = asyncio.Semaphore(concurrency)
    results: List[Dict[str, Any]] = []

    async def worker(idx: int) -> None:
        async with sem:
            pids = make_prompt_ids(input_len, vocab_size, seed_offset + idx)
            res = await send_streaming_completion(session, base_url, model_id, pids, output_len)
            results.append(res)

    t0 = time.perf_counter()
    await asyncio.gather(*(worker(i) for i in range(num_requests)))
    duration_s = max(time.perf_counter() - t0, 1e-6)
    pre_after = await scrape_preemptions(base_url, session)

    ok = [r for r in results if r["ok"]]
    errors = len(results) - len(ok)
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok if output_len > 1]
    total_out = sum(max(0, r["tokens_out"] - 1) for r in ok)
    return {
        "input_len": input_len,
        "output_len": output_len,
        "concurrency": concurrency,
        "duration_s": round(duration_s, 3),
        "req_per_s": round(len(ok) / duration_s, 4),
        "prompt_tok_per_s": round((len(ok) * input_len) / duration_s, 2),
        "decode_tok_per_s": round(total_out / duration_s, 2),
        "ttft_p50_ms": pct(ttfts, 50),
        "ttft_p95_ms": pct(ttfts, 95),
        "ttft_p99_ms": pct(ttfts, 99),
        "tpot_p50_ms": pct(tpots, 50),
        "tpot_p95_ms": pct(tpots, 95),
        "tpot_p99_ms": pct(tpots, 99),
        "preemptions": max(0, pre_after - pre_before),
        "errors": errors,
    }


async def run_poisson_load(
    session: aiohttp.ClientSession,
    base_url: str,
    model_id: str,
    input_len: int,
    output_len: int,
    target_rps: float,
    num_requests: int,
    vocab_size: int,
    seed_offset: int,
) -> Dict[str, Any]:
    pre_before = await scrape_preemptions(base_url, session)
    rng = random.Random(seed_offset)
    tasks: List[asyncio.Task[Dict[str, Any]]] = []

    t0 = time.perf_counter()
    for i in range(num_requests):
        pids = make_prompt_ids(input_len, vocab_size, seed_offset + i)
        tasks.append(asyncio.create_task(send_streaming_completion(session, base_url, model_id, pids, output_len)))
        if i + 1 < num_requests:
            await asyncio.sleep(rng.expovariate(target_rps))
    results = await asyncio.gather(*tasks)
    duration_s = max(time.perf_counter() - t0, 1e-6)
    pre_after = await scrape_preemptions(base_url, session)

    ok = [r for r in results if r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok]
    return {
        "input_len": input_len,
        "output_len": output_len,
        "target_rps": round(target_rps, 4),
        "achieved_rps": round(len(ok) / duration_s, 4),
        "duration_s": round(duration_s, 3),
        "ttft_p50_ms": pct(ttfts, 50),
        "ttft_p95_ms": pct(ttfts, 95),
        "ttft_p99_ms": pct(ttfts, 99),
        "tpot_p50_ms": pct(tpots, 50),
        "tpot_p95_ms": pct(tpots, 95),
        "tpot_p99_ms": pct(tpots, 99),
        "request_latencies": [[round(r["ttft_ms"], 2), round(r["tpot_ms"], 2)] for r in ok],
        "preemptions": max(0, pre_after - pre_before),
        "errors": len(results) - len(ok),
    }


def parse_max_kv_tokens_from_log(log_path: Path) -> Optional[int]:
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"Maximum concurrency for.*?(\d+)\s+tokens|GPU KV cache size:\s*([\d,]+)\s*tokens", text)
    if m:
        val = m.group(2) or m.group(1)
        return int(val.replace(",", ""))
    return None


def validate_max_model_len(
    max_model_len: int,
    prefill_lens: List[int],
    decode_lens: List[int],
    decode_out: int,
    agg_workloads: List[Tuple[int, int]],
) -> int:
    """Verify max_model_len accommodates prompt + generated output for every workload."""
    max_required = max(
        [L + 1 for L in prefill_lens]
        + [L + decode_out for L in decode_lens]
        + [L + O for L, O in agg_workloads]
    )
    if max_model_len < max_required:
        raise ValueError(
            f"max_model_len ({max_model_len}) is smaller than max required context "
            f"prompt+output ({max_required}). Increase --max-model-len (e.g. >= {((max_required + 1023) // 1024) * 1024})."
        )
    return max_required


async def run_profile(args: argparse.Namespace) -> Dict[str, Any]:
    kv_bpt, model_geom = get_model_kv_bytes_per_token(args.model, dtype=args.dtype)
    gpu_info = get_gpu_info()
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(args.model)
    vocab_size = int(getattr(cfg, "vocab_size", 32000))

    if args.quick:
        prefill_lens = [512, 1024, 2048, 4096]
        prefill_concs = [1, 2, 4, 8]
        decode_lens = [512, 1024, 2048, 4096]
        decode_concs = [1, 4, 8, 16, 32]
        agg_workloads = [(512, 256), (1024, 128), (2048, 128), (4096, 64)]
        agg_rates = [0.25, 0.5, 1.0, 2.0, 4.0]
        n_prefill = 16
        n_decode = 32
        n_agg = 20
        decode_out = 64
    else:
        prefill_lens = [256, 512, 1024, 2048, 4096]
        prefill_concs = [1, 2, 4, 8, 16]
        decode_lens = [256, 512, 1024, 2048, 4096]
        decode_concs = [1, 2, 4, 8, 16, 32, 48]
        agg_workloads = [(512, 256), (512, 512), (1024, 128), (2048, 128), (4096, 64)]
        agg_rates = [0.2, 0.5, 1.0, 2.0, 4.0, 8.0]
        n_prefill = 24
        n_decode = 48
        n_agg = 32
        decode_out = 128

    if args.include_8192:
        prefill_lens.append(8192)
        decode_lens.append(8192)
        agg_workloads.append((8192, 64))

    max_required_ctx = validate_max_model_len(
        args.max_model_len, prefill_lens, decode_lens, decode_out, agg_workloads
    )

    if args.dry_run:
        print(f"[DRY RUN] GPU={gpu_info['gpu_name']} ({gpu_info['vram_gb']} GB) | Model={args.model} | KV={kv_bpt} B/tok")
        print(f"  max_model_len={args.max_model_len} (max required prompt+output={max_required_ctx})")
        print(f"  Prefill: lens={prefill_lens} concs={prefill_concs} (n={n_prefill})")
        print(f"  Decode:  lens={decode_lens} concs={decode_concs} out={decode_out} (n={n_decode})")
        print(f"  Agg:     workloads={agg_workloads} rates={agg_rates} (n={n_agg})")
        return {}

    base_url = f"http://127.0.0.1:{args.port}"
    log_path = Path(args.output).with_suffix(".vllm.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")

    # Detect optional vLLM CLI flags dynamically across v0.7–v0.11+
    help_text = ""
    try:
        help_text = subprocess.check_output(
            [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--help"],
            stderr=subprocess.STDOUT, text=True, timeout=60,
        )
    except Exception:
        pass

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.model,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--dtype", args.dtype,
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--max-model-len", str(args.max_model_len),
    ]
    # Disable prefix caching so prompts measure true compute/KV transfer cost (Mooncake deferred).
    if "--no-enable-prefix-caching" in help_text:
        cmd.append("--no-enable-prefix-caching")
    if "--disable-log-requests" in help_text:
        cmd.append("--disable-log-requests")
    elif "--no-enable-log-requests" in help_text:
        cmd.append("--no-enable-log-requests")
    print(f"[SERVER] Starting: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)

    import vllm
    prefill_curve: List[Dict[str, Any]] = []
    decode_curve: List[Dict[str, Any]] = []
    agg_curve: List[Dict[str, Any]] = []

    try:
        await wait_for_server(base_url, timeout_s=360.0)
        print("[SERVER] Healthy. Running warmup...")
        connector = aiohttp.TCPConnector(limit=256)
        async with aiohttp.ClientSession(connector=connector) as session:
            # Warmup
            await run_closed_loop(session, base_url, args.model, 256, 16, 2, 4, vocab_size, 100)

            print("\n[PHASE 1/3] Prefill capacity curve (output_len=1)...")
            seed = 10000
            for L in prefill_lens:
                for c in prefill_concs:
                    n_req = max(c * 2, n_prefill)
                    res = await run_closed_loop(session, base_url, args.model, L, 1, c, n_req, vocab_size, seed)
                    seed += n_req + 1
                    prefill_curve.append({
                        "input_len": res["input_len"],
                        "concurrency": res["concurrency"],
                        "req_per_s": res["req_per_s"],
                        "prompt_tok_per_s": res["prompt_tok_per_s"],
                        "ttft_p50_ms": res["ttft_p50_ms"],
                        "ttft_p95_ms": res["ttft_p95_ms"],
                        "ttft_p99_ms": res["ttft_p99_ms"],
                        "errors": res["errors"],
                    })
                    print(f"  P L={L:4d} c={c:2d} | {res['req_per_s']:6.2f} req/s | TTFT p50={res['ttft_p50_ms']:7.1f}ms p95={res['ttft_p95_ms']:7.1f}ms")

            print(f"\n[PHASE 2/3] Decode capacity curve (output_len={decode_out})...")
            for L in decode_lens:
                for c in decode_concs:
                    n_req = max(c, n_decode)
                    res = await run_closed_loop(session, base_url, args.model, L, decode_out, c, n_req, vocab_size, seed)
                    seed += n_req + 1
                    decode_curve.append({
                        "input_len": res["input_len"],
                        "output_len": res["output_len"],
                        "concurrency": res["concurrency"],
                        "decode_tok_per_s": res["decode_tok_per_s"],
                        "tpot_p50_ms": res["tpot_p50_ms"],
                        "tpot_p95_ms": res["tpot_p95_ms"],
                        "tpot_p99_ms": res["tpot_p99_ms"],
                        "preemptions": res["preemptions"],
                        "errors": res["errors"],
                    })
                    print(f"  D L={L:4d} c={c:2d} | {res['decode_tok_per_s']:7.1f} tok/s | TPOT p50={res['tpot_p50_ms']:5.1f}ms p95={res['tpot_p95_ms']:5.1f}ms | pre={res['preemptions']}")
                    # Stop sweeping higher concurrency if severe preemption starts or TPOT > 250ms
                    if res["tpot_p95_ms"] > 250.0:
                        break

            print("\n[PHASE 3/3] Aggregated mixed workload (Poisson arrivals)...")
            for L, O in agg_workloads:
                for lam in agg_rates:
                    res = await run_poisson_load(session, base_url, args.model, L, O, lam, n_agg, vocab_size, seed)
                    seed += n_agg + 1
                    agg_curve.append(res)
                    print(f"  A ({L:4d},{O:3d}) λ={lam:4.2f} | ach={res['achieved_rps']:5.2f} rps | TTFT p95={res['ttft_p95_ms']:7.1f}ms | TPOT p95={res['tpot_p95_ms']:5.1f}ms | pre={res['preemptions']}")
                    # Skip absurdly overloaded rates once TTFT explodes
                    if res["ttft_p95_ms"] > 10000.0 and res["tpot_p95_ms"] > 200.0:
                        break
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_file.close()

    max_kv_tokens = parse_max_kv_tokens_from_log(log_path)
    profile = {
        "gpu_label": args.gpu_label,
        "gpu_name": gpu_info["gpu_name"],
        "vram_gb": gpu_info["vram_gb"],
        "cost_per_hour_usd": args.cost_per_hour,
        "model_id": args.model,
        "dtype": args.dtype,
        "kv_bytes_per_token": kv_bpt,
        "engine": "vllm",
        "engine_version": getattr(vllm, "__version__", "unknown"),
        "max_kv_tokens": max_kv_tokens,
        "prefill_curve": prefill_curve,
        "decode_curve": decode_curve,
        "aggregated_curve": agg_curve,
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "git": get_git_metadata(),
            "driver": gpu_info.get("driver"),
            "model_geom": model_geom,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_model_len": args.max_model_len,
            "include_8192": args.include_8192,
            "vllm_image": os.environ.get("HETERODISAGG_VLLM_IMAGE", "unknown"),
            "prefix_caching": False,
            "quick": args.quick,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    print(f"\n[DONE] Saved profile to {out_path} (max_kv_tokens={max_kv_tokens})")
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Option B single-GPU vLLM profiler")
    parser.add_argument("--gpu-label", required=True, help="Short label, e.g. rtx3090, rtx4090, l40s, a100")
    parser.add_argument("--cost-per-hour", type=float, required=True, help="Hourly GPU cost in USD")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--include-8192", action="store_true",
                        help="Add 8192-token prompts to prefill/decode/agg grids (requires --max-model-len >= 8256/8320)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--quick", action="store_true", help="Smaller sweep (~4 min)")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without starting vLLM")
    parser.add_argument("--output", required=True, help="Output JSON path")
    args = parser.parse_args()
    asyncio.run(run_profile(args))


if __name__ == "__main__":
    main()
