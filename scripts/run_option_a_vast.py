#!/usr/bin/env python3
"""Vast.ai orchestrator for Option A (2x A100 PCIe 40GB same-host Agg vs Disagg validation)."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
from scripts.run_option_b_vast import (
    DEFAULT_IMAGE,
    destroy_instance,
    get_local_git_env_prefix,
    run_cmd,
    run_scp_from,
    run_scp_to,
    run_ssh,
    wait_ssh_ready,
)


def find_2x_offer(gpu_name: str, max_price: float, min_vram_gb: int, preferred_id: Optional[int] = None) -> Dict[str, Any]:
    q = (
        f"rentable=true num_gpus=2 reliability>0.97 inet_down>800 "
        f"disk_space>=80 gpu_ram>={min_vram_gb} gpu_name={gpu_name}"
    )
    rc, out, err = run_cmd(["vastai", "search", "offers", q, "--raw", "--limit", "50"], timeout=30.0)
    if rc != 0:
        raise RuntimeError(f"search failed: {err}")
    offers = [
        o for o in json.loads(out)
        if o.get("rentable") is True
        and o.get("dph_total", 999.0) <= max_price
        and "CN" not in (o.get("geolocation") or "")
        and o.get("gpu_ram", 0) >= min_vram_gb * 1000
    ]
    if not offers:
        raise RuntimeError(f"No 2x {gpu_name} offers <= ${max_price:.3f}/hr")
    if preferred_id is not None:
        for o in offers:
            if o["id"] == preferred_id:
                return o
    offers.sort(key=lambda o: o["dph_total"])
    return offers[0]


def create_2gpu_instance(offer_id: int, label: str, image: str, disk_gb: int = 80) -> int:
    rc, out, err = run_cmd([
        "vastai", "create", "instance", str(offer_id),
        "--image", image,
        "--disk", str(disk_gb),
        "--label", label,
        "--ssh", "--direct", "--raw",
    ], timeout=30.0)
    if rc != 0:
        raise RuntimeError(f"create failed: {err or out}")
    data = json.loads(out)
    if not data.get("success") or "new_contract" not in data:
        raise RuntimeError(f"unexpected create response: {out}")
    return int(data["new_contract"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-name", default="A100_PCIE")
    parser.add_argument("--max-price", type=float, default=1.40)
    parser.add_argument("--preferred-offer-id", type=int, default=52618402)
    parser.add_argument("--min-vram-gb", type=int, default=38)
    parser.add_argument("--num-requests", type=int, default=80)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--output", default="benchmarks/option_a_2x_a100_qwen7b.json")
    parser.add_argument("--run-timeout-s", type=float, default=2400.0)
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
        inst_id = create_2gpu_instance(offer["id"], "optA-2x-a100", args.image, disk_gb=80)
        print(f"[CREATED] contract {inst_id}", flush=True)
        host, port = wait_ssh_ready(inst_id, timeout_s=480.0)

        # Verify 2 GPUs + upload script
        rc, out, err = run_ssh(host, port, "mkdir -p /workspace/out && nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader && python3 -c 'import vllm; print(\"vllm:\", vllm.__version__)' && (python3 -c 'import aiohttp, numpy, transformers' || pip install -q aiohttp numpy transformers)", timeout=180.0)
        print(f"[SETUP]\n{out.strip()}", flush=True)
        if rc != 0:
            raise RuntimeError(f"setup failed: {err}")

        rc, _, err = run_scp_to(host, port, repo_root / "scripts" / "run_option_a_same_host_vllm.py", "/workspace/run_option_a_same_host_vllm.py", timeout=30.0)
        if rc != 0:
            raise RuntimeError(f"upload failed: {err}")

        remote_json = f"/workspace/out/{out_path.name}"
        cmd = (
            f"{get_local_git_env_prefix()} python3 -u /workspace/run_option_a_same_host_vllm.py "
            f"--cost-per-hour {dph:.6f} "
            f"--num-requests {args.num_requests} "
            f"--output {shlex.quote(remote_json)}"
        )
        print(f"[RUN] Executing Option A (timeout={args.run_timeout_s}s)...", flush=True)
        rc, out, err = run_ssh(host, port, cmd, timeout=args.run_timeout_s)
        print(f"[OPT A OUT]\n{out}", flush=True)
        if err.strip():
            print(f"[OPT A ERR]\n{err}", flush=True)

        # Always download JSON + key logs
        run_scp_from(host, port, remote_json, out_path, timeout=60.0)
        for logname in ["optA_agg_gpu0.log", "optA_agg_gpu1.log", "optA_disagg_producer.log", "optA_disagg_consumer.log"]:
            run_scp_from(host, port, f"/workspace/out/{logname}", out_path.parent / logname, timeout=45.0)

        if rc != 0 or not out_path.exists():
            for logname in ["optA_disagg_producer.log", "optA_disagg_consumer.log", "optA_agg_gpu0.log"]:
                lp = out_path.parent / logname
                if lp.exists():
                    tail = "\n".join(lp.read_text(errors="ignore").splitlines()[-30:])
                    print(f"[{logname} TAIL]\n{tail}", flush=True)
            raise RuntimeError(f"Option A failed (rc={rc}, json_exists={out_path.exists()})")

        elapsed_min = (time.monotonic() - t0) / 60.0
        print(f"[SUCCESS] Saved {out_path} | elapsed={elapsed_min:.1f} min | est_cost=${dph * elapsed_min / 60.0:.3f}", flush=True)
    finally:
        if inst_id is not None:
            destroy_instance(inst_id)
            elapsed_min = (time.monotonic() - t0) / 60.0
            print(f"[BILLING] Total lease ~{elapsed_min:.1f} min (~${dph * elapsed_min / 60.0:.3f})", flush=True)


if __name__ == "__main__":
    main()
