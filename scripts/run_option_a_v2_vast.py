#!/usr/bin/env python3
"""Vast.ai orchestrator for Option A v2 (vLLM v0.11.0 V1 + NixlConnector + MooncakeConnector)."""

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

V1_IMAGE = "vllm/vllm-openai:v0.11.0"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-name", default="A100_PCIE")
    parser.add_argument("--max-price", type=float, default=1.40)
    parser.add_argument("--preferred-offer-id", type=int, default=52618402)
    parser.add_argument("--min-vram-gb", type=int, default=38)
    parser.add_argument("--num-requests", type=int, default=60)
    parser.add_argument("--image", default=V1_IMAGE)
    parser.add_argument("--output", default="benchmarks/option_a_v2_2x_a100_qwen7b.json")
    parser.add_argument("--run-timeout-s", type=float, default=2700.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    offer = find_2x_offer(args.gpu_name, args.max_price, args.min_vram_gb, args.preferred_offer_id)
    dph = float(offer["dph_total"])
    print(
        f"[OFFER] 2x {offer['gpu_name']} id={offer['id']} ${dph:.3f}/hr | "
        f"pcie={offer.get('pcie_bw',0):.1f}GB/s | inet={offer.get('inet_down',0):.0f}Mbps | "
        f"rel={offer.get('reliability',0):.3f} | {offer.get('geolocation')}",
        flush=True,
    )
    if args.dry_run:
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    inst_id: Optional[int] = None
    t0 = time.monotonic()
    try:
        inst_id = create_2gpu_instance(offer["id"], "optAv2-2x-a100", args.image, disk_gb=80)
        print(f"[CREATED] contract {inst_id}", flush=True)
        host, port = wait_ssh_ready(inst_id, timeout_s=480.0)

        setup_cmd = (
            "mkdir -p /workspace/out && "
            "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader && "
            "python3 -c 'import vllm; print(\"vllm:\", vllm.__version__)' && "
            "(python3 -c 'import nixl' 2>/dev/null && echo 'nixl: preinstalled' || pip install -q nixl || echo 'nixl install failed') && "
            "(python3 -c 'import mooncake.engine' 2>/dev/null && echo 'mooncake: preinstalled' || pip install -q mooncake-transfer-engine || echo 'mooncake install failed') && "
            "(python3 -c 'import aiohttp, numpy, transformers' || pip install -q aiohttp numpy transformers)"
        )
        print("[SETUP] Checking vLLM, nixl, mooncake, deps...", flush=True)
        rc, out, err = run_ssh(host, port, setup_cmd, timeout=300.0)
        print(f"[SETUP OUT]\n{out.strip()}", flush=True)
        if err.strip():
            print(f"[SETUP ERR]\n{err.strip()[-500:]}", flush=True)

        rc, _, err = run_scp_to(host, port, repo_root / "scripts" / "run_option_a_v2_connectors.py", "/workspace/run_option_a_v2_connectors.py", timeout=30.0)
        if rc != 0:
            raise RuntimeError(f"upload failed: {err}")

        remote_json = f"/workspace/out/{out_path.name}"
        cmd = (
            f"{get_local_git_env_prefix()} python3 -u /workspace/run_option_a_v2_connectors.py "
            f"--cost-per-hour {dph:.6f} "
            f"--num-requests {args.num_requests} "
            f"--output {shlex.quote(remote_json)}"
        )
        print(f"[RUN] Executing Option A v2 (timeout={args.run_timeout_s}s)...", flush=True)
        rc, out, err = run_ssh(host, port, cmd, timeout=args.run_timeout_s)
        print(f"[OPT A v2 OUT]\n{out}", flush=True)
        if err.strip():
            print(f"[OPT A v2 ERR]\n{err}", flush=True)

        run_scp_from(host, port, remote_json, out_path, timeout=60.0)
        for logname in [
            "optAv2_agg_gpu0.log", "optAv2_agg_gpu1.log",
            "optAv2_nixlconnector_producer.log", "optAv2_nixlconnector_consumer.log",
            "optAv2_mooncakeconnector_producer.log", "optAv2_mooncakeconnector_consumer.log",
        ]:
            run_scp_from(host, port, f"/workspace/out/{logname}", out_path.parent / logname, timeout=45.0)

        elapsed_min = (time.monotonic() - t0) / 60.0
        print(f"[DONE] Saved {out_path} (exists={out_path.exists()}, rc={rc}) | elapsed={elapsed_min:.1f} min | est_cost=${dph * elapsed_min / 60.0:.3f}", flush=True)
    finally:
        if inst_id is not None:
            destroy_instance(inst_id)
            elapsed_min = (time.monotonic() - t0) / 60.0
            print(f"[BILLING] Total lease ~{elapsed_min:.1f} min (~${dph * elapsed_min / 60.0:.3f})", flush=True)


if __name__ == "__main__":
    main()
