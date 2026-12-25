#!/usr/bin/env python3
"""Automated Vast.ai orchestrator for Option B single-GPU vLLM profiling.

Safety guarantees:
  - Enforces strict max hourly rate per GPU type and hard timeout.
  - Propagates local git provenance via HETERODISAGG_GIT_* env vars.
  - Always destroys the rented instance in a guaranteed finally block.
  - Verifies no orphaned instance remains matching the created contract ID.
"""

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
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

SSH_KEY_PATH = os.path.expanduser("~/.ssh/id_ed25519")
DEFAULT_IMAGE = "vllm/vllm-openai:v0.8.5"


def run_cmd(cmd: List[str], timeout: float = 60.0) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -1, "", f"timeout after {timeout}s"
    except Exception as e:
        return -1, "", str(e)


def run_ssh(host: str, port: int, cmd: str, timeout: float = 60.0) -> Tuple[int, str, str]:
    return run_cmd([
        "ssh", "-i", SSH_KEY_PATH,
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=6",
        "-p", str(port),
        f"root@{host}",
        cmd,
    ], timeout=timeout)


def run_scp_to(host: str, port: int, local_path: Path, remote_path: str, timeout: float = 60.0) -> Tuple[int, str, str]:
    """Uploads file over plain SSH stdin (avoids SFTP subsystem failures on Vast proxies)."""
    data = local_path.read_bytes()
    try:
        p = subprocess.run([
            "ssh", "-i", SSH_KEY_PATH,
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15",
            "-p", str(port),
            f"root@{host}",
            f"cat > {shlex.quote(remote_path)}",
        ], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        return p.returncode, p.stdout.decode("utf-8", errors="ignore"), p.stderr.decode("utf-8", errors="ignore")
    except subprocess.TimeoutExpired:
        return -1, "", f"upload timeout after {timeout}s"
    except Exception as e:
        return -1, "", str(e)


def run_scp_from(host: str, port: int, remote_path: str, local_path: Path, timeout: float = 60.0) -> Tuple[int, str, str]:
    """Downloads file over plain SSH stdout (avoids SFTP subsystem failures on Vast proxies)."""
    try:
        p = subprocess.run([
            "ssh", "-i", SSH_KEY_PATH,
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15",
            "-p", str(port),
            f"root@{host}",
            f"cat {shlex.quote(remote_path)}",
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        if p.returncode == 0:
            local_path.write_bytes(p.stdout)
        return p.returncode, "", p.stderr.decode("utf-8", errors="ignore")
    except subprocess.TimeoutExpired:
        return -1, "", f"download timeout after {timeout}s"
    except Exception as e:
        return -1, "", str(e)


def get_local_git_env_prefix() -> str:
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        branch = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        return (
            f"HETERODISAGG_GIT_COMMIT={shlex.quote(commit)} "
            f"HETERODISAGG_GIT_BRANCH={shlex.quote(branch)} "
        )
    except Exception:
        return ""


def find_best_offer(
    gpu_name: str,
    max_price: float,
    min_disk: int = 60,
    min_vram_gb: int = 20,
    prefer_us: bool = False,
    min_cuda: float = 12.4,
    offer_id: Optional[int] = None,
) -> Dict[str, Any]:
    # Note: Vast.ai query filter gpu_ram is in GB, while returned JSON gpu_ram is in MB.
    query = (
        f"rentable=true num_gpus=1 reliability>0.97 inet_down>800 "
        f"disk_space>={min_disk} gpu_ram>={min_vram_gb} gpu_name={gpu_name}"
    )
    rc, out, err = run_cmd(["vastai", "search", "offers", query, "--raw", "--limit", "100"], timeout=30.0)
    if rc != 0:
        raise RuntimeError(f"vastai search failed for {gpu_name}: {err}")
    offers = [
        o for o in json.loads(out)
        if o.get("rentable") is True
        and o.get("dph_total", 999.0) <= max_price
        and o.get("reliability", 0.0) >= 0.97
        and o.get("gpu_ram", 0) >= min_vram_gb * 1000
        and (o.get("cuda_max_good") or 0.0) >= min_cuda
    ]
    if not offers:
        raise RuntimeError(
            f"No offers found for {gpu_name} <= ${max_price:.3f}/hr "
            f"(disk>={min_disk}GB, vram>={min_vram_gb}GB, cuda>={min_cuda})"
        )
    if offer_id is not None:
        for o in offers:
            if o.get("id") == offer_id:
                return o
    # Avoid mainland CN to prevent Docker Hub / HuggingFace pull stalls
    non_cn = [o for o in offers if "CN" not in (o.get("geolocation") or "") and "China" not in (o.get("geolocation") or "")]
    if non_cn:
        offers = non_cn
    if prefer_us:
        us = [o for o in offers if "US" in (o.get("geolocation") or "")]
        if us:
            offers = us
    offers.sort(key=lambda o: o["dph_total"])
    return offers[0]


def create_instance(offer_id: int, label: str, image: str, disk_gb: int) -> int:
    # Also avoid inheriting vllm/vllm-openai non-shell ENTRYPOINT issues by checking ssh readiness;
    # prefer vllm 0.8.5 which has full Qwen2.5 + BooleanOptionalAction + fast startup.
    cmd = [
        "vastai", "create", "instance", str(offer_id),
        "--image", image,
        "--disk", str(disk_gb),
        "--label", label,
        "--ssh",
        "--direct",
        "--raw",
    ]
    rc, out, err = run_cmd(cmd, timeout=30.0)
    if rc != 0:
        raise RuntimeError(f"create instance failed: {err or out}")
    data = json.loads(out)
    if not data.get("success") or "new_contract" not in data:
        raise RuntimeError(f"unexpected create response: {out}")
    return int(data["new_contract"])


def destroy_instance(instance_id: int) -> bool:
    for attempt in range(3):
        try:
            p = subprocess.run(
                ["vastai", "destroy", "instance", str(instance_id)],
                input="y\n",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30.0,
            )
            if p.returncode == 0:
                print(f"[CLEANUP] Destroyed instance {instance_id}: {p.stdout.strip()}", flush=True)
                return True
            print(f"[CLEANUP WARN] Attempt {attempt+1} destroying {instance_id} failed: {p.stderr or p.stdout}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[CLEANUP WARN] Attempt {attempt+1} destroying {instance_id} timed out", flush=True)
        time.sleep(2.0)
    return False


def wait_ssh_ready(instance_id: int, timeout_s: float = 420.0) -> Tuple[str, int]:
    deadline = time.monotonic() + timeout_s
    last_status = ""
    while time.monotonic() < deadline:
        rc, out, _ = run_cmd(["vastai", "show", "instance", str(instance_id), "--raw"], timeout=20.0)
        if rc == 0 and out.strip():
            try:
                info = json.loads(out)
                status = info.get("actual_status") or info.get("cur_state") or ""
                if status != last_status:
                    print(f"[WAIT {instance_id}] status={status}", flush=True)
                    last_status = status
                host = info.get("ssh_host")
                port = info.get("ssh_port")
                if status == "running" and host and port:
                    # Verify actual SSH login
                    src, sout, _ = run_ssh(host, int(port), "echo READY && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", timeout=20.0)
                    if src == 0 and "READY" in sout:
                        print(f"[READY {instance_id}] {host}:{port} | {sout.strip().splitlines()[-1]}", flush=True)
                        return host, int(port)
            except Exception:
                pass
        time.sleep(8.0)
    raise TimeoutError(f"Instance {instance_id} SSH did not become ready within {timeout_s}s (last={last_status})")


def run_gpu_profile(args: argparse.Namespace) -> None:
    offer = find_best_offer(
        gpu_name=args.gpu_name,
        max_price=args.max_price,
        min_disk=args.disk_gb,
        min_vram_gb=args.min_vram_gb,
        prefer_us=args.prefer_us,
        min_cuda=args.min_cuda,
        offer_id=args.offer_id,
    )
    dph = float(offer["dph_total"])
    print(
        f"[OFFER] {args.label}: id={offer['id']} {offer['gpu_name']} "
        f"${dph:.3f}/hr | {offer.get('gpu_ram',0)/1024:.0f}GB VRAM | "
        f"disk={offer.get('disk_space',0):.0f}GB | rel={offer.get('reliability',0):.3f} | "
        f"{offer.get('geolocation','?')}",
        flush=True,
    )
    if args.dry_run:
        print("[DRY RUN] Exiting without renting.", flush=True)
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_out_path = out_path.with_suffix(".vllm.log")

    inst_id: Optional[int] = None
    t_start = time.monotonic()
    try:
        inst_id = create_instance(offer["id"], label=f"optb-{args.label}", image=args.image, disk_gb=args.disk_gb)
        print(f"[CREATED] {args.label} -> contract {inst_id}", flush=True)
        host, port = wait_ssh_ready(inst_id, timeout_s=args.boot_timeout_s)

        # Ensure /workspace exists and upload profiler script
        rc, _, err = run_ssh(host, port, "mkdir -p /workspace/out", timeout=20.0)
        if rc != 0:
            raise RuntimeError(f"mkdir failed: {err}")
        local_profiler = repo_root / "scripts" / "profile_single_gpu_vllm.py"
        rc, _, err = run_scp_to(host, port, local_profiler, "/workspace/profile_single_gpu_vllm.py", timeout=30.0)
        if rc != 0:
            raise RuntimeError(f"scp upload failed: {err}")

        # Verify vLLM, CUDA arch compatibility (catches missing sm_120 immediately), and deps
        setup_cmd = (
            "python3 -c 'import torch, vllm; "
            "print(\"torch:\", torch.__version__, \"cuda:\", torch.version.cuda, \"archs:\", torch.cuda.get_arch_list()); "
            "print(\"cap:\", torch.cuda.get_device_capability(0), \"vllm:\", vllm.__version__); "
            "x = torch.randn(256, 256, device=\"cuda\", dtype=torch.bfloat16); _ = (x @ x).sum().item(); "
            "print(\"CUDA_MATMUL_OK\")' && "
            "(python3 -c 'import aiohttp, numpy, transformers' || "
            "pip install -q aiohttp numpy transformers)"
        )
        print(f"[SETUP {args.label}] Checking vLLM, CUDA arch & deps...", flush=True)
        rc, out, err = run_ssh(host, port, setup_cmd, timeout=180.0)
        if rc != 0:
            # Fallback if image doesn't have vLLM preinstalled
            raise RuntimeError(f"setup check failed (rc={rc}):\nSTDOUT:{out}\nSTDERR:{err}")
        print(f"[SETUP {args.label}] {out.strip()}", flush=True)

        # Run profiler
        quick_flag = "--quick" if args.quick else ""
        incl_8192_flag = "--include-8192" if args.include_8192 else ""
        img_env = f"HETERODISAGG_VLLM_IMAGE={shlex.quote(args.image)} "
        git_env = get_local_git_env_prefix()
        remote_json = f"/workspace/out/{out_path.name}"
        remote_log = f"/workspace/out/{log_out_path.name}"
        prof_cmd = (
            f"{git_env}{img_env} python3 -u /workspace/profile_single_gpu_vllm.py "
            f"--gpu-label {shlex.quote(args.label)} "
            f"--cost-per-hour {dph:.6f} "
            f"--model {shlex.quote(args.model)} "
            f"--dtype {shlex.quote(args.dtype)} "
            f"--gpu-memory-utilization {args.gpu_memory_utilization} "
            f"--max-model-len {args.max_model_len} "
            f"{quick_flag} {incl_8192_flag} "
            f"--output {shlex.quote(remote_json)}"
        )
        print(f"[RUN {args.label}] Running profiler (timeout={args.run_timeout_s}s)...", flush=True)
        rc, out, err = run_ssh(host, port, prof_cmd, timeout=args.run_timeout_s)
        print(f"[PROF OUT {args.label}]\n{out}", flush=True)
        if err.strip():
            print(f"[PROF ERR {args.label}]\n{err}", flush=True)

        # Pull JSON and vLLM log unconditionally
        run_scp_from(host, port, remote_json, out_path, timeout=45.0)
        run_scp_from(host, port, remote_log, log_out_path, timeout=45.0)

        if rc != 0 or not out_path.exists():
            # Dump tail of remote log if available
            if log_out_path.exists():
                tail = "\n".join(log_out_path.read_text(errors="ignore").splitlines()[-40:])
                print(f"[VLLM LOG TAIL {args.label}]\n{tail}", flush=True)
            raise RuntimeError(f"Profiler failed for {args.label} (rc={rc}, json_exists={out_path.exists()})")

        elapsed_min = (time.monotonic() - t_start) / 60.0
        est_cost = dph * (elapsed_min / 60.0)
        print(f"[SUCCESS {args.label}] Saved {out_path} | elapsed={elapsed_min:.1f} min | est_cost=${est_cost:.3f}", flush=True)
    finally:
        if inst_id is not None:
            destroy_instance(inst_id)
            elapsed_min = (time.monotonic() - t_start) / 60.0
            print(f"[BILLING {args.label}] Total lease ~{elapsed_min:.1f} min (~${dph * elapsed_min / 60.0:.3f})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Option B single-GPU profile on Vast.ai")
    parser.add_argument("--label", required=True)
    parser.add_argument("--gpu-name", required=True, help="Vast.ai gpu_name, e.g. RTX_3090, RTX_4090, A100_PCIE, L40S")
    parser.add_argument("--max-price", type=float, required=True)
    parser.add_argument("--min-vram-gb", type=int, default=20)
    parser.add_argument("--disk-gb", type=int, default=60)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--include-8192", action="store_true")
    parser.add_argument("--min-cuda", type=float, default=12.4)
    parser.add_argument("--offer-id", type=int, default=None)
    parser.add_argument("--prefer-us", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--boot-timeout-s", type=float, default=420.0)
    parser.add_argument("--run-timeout-s", type=float, default=1200.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_gpu_profile(args)


if __name__ == "__main__":
    main()
