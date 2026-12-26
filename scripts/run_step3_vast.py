#!/usr/bin/env python3
"""Vast.ai orchestrator for Step 3: vLLM v0.12.0 Connector Transport Gate."""

from __future__ import annotations

import argparse
import shlex
import sys
import time
from pathlib import Path
from typing import Optional

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
from scripts.run_option_a_vast import create_2gpu_instance, find_2x_offer
from scripts.run_option_b_vast import (
    destroy_instance,
    get_local_git_env_prefix,
    run_scp_from,
    run_scp_to,
    run_ssh,
    wait_ssh_ready,
)

PINNED_V012_IMAGE = "vllm/vllm-openai@sha256:6766ce0c459e24b76f3e9ba14ffc0442131ef4248c904efdcbf0d89e38be01fe"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-name", default="A100_PCIE")
    parser.add_argument("--max-price", type=float, default=1.45)
    parser.add_argument("--preferred-offer-id", type=int, default=59949145)
    parser.add_argument("--min-vram-gb", type=int, default=38)
    parser.add_argument("--num-requests", type=int, default=40)
    parser.add_argument("--image", default=PINNED_V012_IMAGE)
    parser.add_argument("--output", default="benchmarks/step3_transport_gate_2x_a100_v012.json")
    parser.add_argument("--run-timeout-s", type=float, default=2100.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    offer = find_2x_offer(args.gpu_name, args.max_price, args.min_vram_gb, args.preferred_offer_id)
    dph = float(offer["dph_total"])
    print(
        f"[OFFER] 2x {offer['gpu_name']} id={offer['id']} ${dph:.3f}/hr | "
        f"pcie={offer.get('pcie_bw', 0):.1f}GB/s | inet={offer.get('inet_down', 0):.0f}Mbps | "
        f"rel={offer.get('reliability', 0):.3f} | {offer.get('geolocation')}",
        flush=True,
    )
    if args.dry_run:
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    inst_id: Optional[int] = None
    t0 = time.monotonic()
    try:
        inst_id = create_2gpu_instance(offer["id"], "step3-transport-gate", args.image, disk_gb=80)
        print(f"[CREATED] contract {inst_id}", flush=True)
        host, port = wait_ssh_ready(inst_id, timeout_s=480.0)

        setup_cmd = (
            "mkdir -p /workspace/out && "
            "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader && "
            "python3 -c 'import torch, vllm; print(\"torch:\", torch.__version__, \"cuda:\", torch.version.cuda, \"vllm:\", vllm.__version__)' && "
            "(python3 -c 'import nixl; print(\"nixl: preinstalled\")' 2>/dev/null || pip install -q nixl || echo 'nixl install failed') && "
            "(python3 -c 'import aiohttp, numpy, transformers' || pip install -q aiohttp numpy transformers)"
        )
        print("[SETUP] Checking vLLM v0.12.0, nixl & deps...", flush=True)
        rc, out, err = run_ssh(host, port, setup_cmd, timeout=300.0)
        print(f"[SETUP OUT]\n{out.strip()}", flush=True)
        if err.strip():
            print(f"[SETUP ERR]\n{err.strip()[-500:]}", flush=True)

        rc, _, err = run_scp_to(
            host, port,
            repo_root / "scripts" / "run_step3_transport_gate.py",
            "/workspace/run_step3_transport_gate.py",
            timeout=30.0,
        )
        if rc != 0:
            raise RuntimeError(f"upload failed: {err}")

        remote_json = f"/workspace/out/{out_path.name}"
        img_env = f"HETERODISAGG_VLLM_IMAGE={shlex.quote(args.image)}"
        cmd = (
            f"{get_local_git_env_prefix()} {img_env} python3 -u /workspace/run_step3_transport_gate.py "
            f"--cost-per-hour {dph:.6f} "
            f"--num-requests {args.num_requests} "
            f"--output {shlex.quote(remote_json)}"
        )
        print(f"[RUN] Executing Step 3 transport gate (timeout={args.run_timeout_s}s)...", flush=True)
        rc, out, err = run_ssh(host, port, cmd, timeout=args.run_timeout_s)
        print(f"[STEP 3 OUT]\n{out}", flush=True)
        if err.strip():
            print(f"[STEP 3 ERR]\n{err}", flush=True)

        run_scp_from(host, port, remote_json, out_path, timeout=60.0)
        for logname in [
            "step3_agg_gpu0.log", "step3_agg_gpu1.log",
            "step3_nixl_ucx_cuda_ipc_sm_producer.log", "step3_nixl_ucx_cuda_ipc_sm_consumer.log",
            "step3_nixl_ucx_ipc_tcp_producer.log", "step3_nixl_ucx_ipc_tcp_consumer.log",
            "step3_nixl_ucx_copy_sm_tcp_producer.log", "step3_nixl_ucx_copy_sm_tcp_consumer.log",
        ]:
            run_scp_from(host, port, f"/workspace/out/{logname}", out_path.parent / logname, timeout=45.0)

        elapsed_min = (time.monotonic() - t0) / 60.0
        print(
            f"[DONE] Saved {out_path} (exists={out_path.exists()}, rc={rc}) | "
            f"elapsed={elapsed_min:.1f} min | est_cost=${dph * elapsed_min / 60.0:.3f}",
            flush=True,
        )
    finally:
        if inst_id is not None:
            destroy_instance(inst_id)
            elapsed_min = (time.monotonic() - t0) / 60.0
            print(f"[BILLING] Total lease ~{elapsed_min:.1f} min (~${dph * elapsed_min / 60.0:.3f})", flush=True)


if __name__ == "__main__":
    main()
