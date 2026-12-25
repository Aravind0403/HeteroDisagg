#!/usr/bin/env python3
"""Option B Decision-Boundary Analyzer & Heatmap Generator.

Consumes two single-GPU profile JSONs (from scripts/profile_single_gpu_vllm.py),
evaluates all 6 serving configurations:
  Agg-A, Agg-B, Homo-Disagg A->A, Homo-Disagg B->B, Hetero-Disagg A->B, Hetero-Disagg B->A
across a 2D grid of (workload, link bandwidth) and SLO regimes, plus KV-size
sensitivity (e.g., Qwen2.5-7B 56 KB/tok vs Llama-3.1-8B-like 128 KB/tok).

Outputs:
  - Rich summary table to stdout
  - Structured JSON report (--output-json)
  - Decision-boundary PNG heatmap (--output-plot)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from rich.console import Console
from rich.table import Table

from hetero_policy.goodput_model import (
    BoundaryPointResult,
    DEFAULT_SLO_TIERS,
    GPUProfile,
    NetworkModel,
    SLOTarget,
    evaluate_pair_point,
)

console = Console()


def parse_workloads(spec: str) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for item in spec.split(","):
        in_s, out_s = item.strip().split(":")
        pairs.append((int(in_s), int(out_s)))
    return pairs


def render_heatmap(
    grid: List[List[BoundaryPointResult]],
    workloads: List[Tuple[int, int]],
    bws: List[float],
    title: str,
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.parse_math"] = False
    from matplotlib.colors import ListedColormap
    import matplotlib.patches as mpatches
    import numpy as np

    cat_to_idx = {"infeasible": 0, "aggregated": 1, "homo_disagg": 2, "hetero_disagg": 3}
    colors = ["#d9d9d9", "#4e79a7", "#f28e2b", "#59a14f"]
    labels = ["Infeasible", "Aggregated wins", "Homo-Disagg wins", "Hetero-Disagg wins"]
    cmap = ListedColormap(colors)

    mat = np.zeros((len(workloads), len(bws)), dtype=int)
    for i, row in enumerate(grid):
        for j, pt in enumerate(row):
            mat[i, j] = cat_to_idx[pt.winner_category]

    fig, ax = plt.subplots(figsize=(max(10, 1.85 * len(bws) + 2.2), max(5.2, 1.05 * len(workloads) + 1.8)))
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=3, aspect="auto")

    def _short_gpu(name: str) -> str:
        return (
            name.replace("_v012", "")
            .replace("rtx", "")
            .replace("a100_40gb", "a100")
            .upper()
        )

    for i, row in enumerate(grid):
        for j, pt in enumerate(row):
            if pt.winner_category == "infeasible":
                txt = "N/A"
            else:
                adv = f"{pt.hetero_advantage_pct:+.1f}%" if pt.hetero_advantage_pct is not None else "H-only"
                win_ev = next((e for e in pt.evaluations if e.name == pt.winner), None)
                if win_ev:
                    if win_ev.category == "aggregated":
                        short_w = f"A:{_short_gpu(win_ev.prefill_gpu)}"
                    elif win_ev.category == "homo_disagg":
                        short_w = f"D:{_short_gpu(win_ev.prefill_gpu)}→{_short_gpu(win_ev.decode_gpu)}"
                    else:
                        short_w = f"H:{_short_gpu(win_ev.prefill_gpu)}→{_short_gpu(win_ev.decode_gpu)}"
                else:
                    short_w = pt.winner
                if win_ev and win_ev.is_scaled_continuous_estimate:
                    p11 = f"{win_ev.single_pair_1p1d_gpd:.2f}" if win_ev.single_pair_1p1d_gpd is not None else "-"
                    txt = (
                        f"{short_w}\n{pt.winner_goodput_per_dollar:.2f} req/s/$ ({win_ev.pool_ratio})\n"
                        f"1:1={p11} | H:{adv}"
                    )
                else:
                    txt = f"{short_w}\n{pt.winner_goodput_per_dollar:.2f} req/s/$\n(H vs best: {adv})"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.8, color="#111111", fontweight="bold")

    ax.set_xticks(range(len(bws)))
    ax.set_xticklabels([f"{bw:g} Gbps" for bw in bws])
    ax.set_yticks(range(len(workloads)))
    ax.set_yticklabels([f"in={L}, out={O}" for L, O in workloads])
    ax.set_xlabel("Effective Inter-Node Link Bandwidth (decimal Gbps)")
    ax.set_ylabel("Workload (Prompt / Output Tokens)")
    ax.set_title(title, fontsize=11, fontweight="bold")

    patches = [mpatches.Patch(color=c, label=l) for c, l in zip(colors, labels)]
    ax.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def apply_decode_rate_mode(profile: GPUProfile, mode: str) -> GPUProfile:
    """Adjust Phase 2 decode throughput when prefill was included in closed-loop timing."""
    if mode == "raw":
        return profile
    updated = []
    for d in profile.decode_curve:
        if mode == "pure_p95" and d.tpot_p95_ms > 0:
            rate = (d.concurrency * 1000.0) / d.tpot_p95_ms
        elif mode == "pure_p50" and d.tpot_p50_ms > 0:
            rate = (d.concurrency * 1000.0) / d.tpot_p50_ms
        else:
            rate = d.decode_tok_per_s
        updated.append(d.model_copy(update={"decode_tok_per_s": rate}))
    return profile.model_copy(update={"decode_curve": updated})


def apply_max_errors_filter(profile: GPUProfile, max_errors: int) -> GPUProfile:
    """Optionally treat up to max_errors transient client flakes as non-fatal for sensitivity."""
    if max_errors <= 0:
        return profile
    return profile.model_copy(update={
        "prefill_curve": [p.model_copy(update={"errors": 0}) if p.errors <= max_errors else p for p in profile.prefill_curve],
        "decode_curve": [d.model_copy(update={"errors": 0}) if d.errors <= max_errors else d for d in profile.decode_curve],
        "aggregated_curve": [a.model_copy(update={"errors": 0}) if a.errors <= max_errors else a for a in profile.aggregated_curve],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Option B goodput/$ decision boundary")
    parser.add_argument("--gpu-a", required=True, help="Path to GPU A profile JSON")
    parser.add_argument("--gpu-b", required=True, help="Path to GPU B profile JSON")
    parser.add_argument("--cost-a", type=float, default=None, help="Override GPU A $/hr")
    parser.add_argument("--cost-b", type=float, default=None, help="Override GPU B $/hr")
    parser.add_argument("--slo", default="balanced", choices=sorted(DEFAULT_SLO_TIERS.keys()))
    parser.add_argument("--ttft-slo-ms", type=float, default=None)
    parser.add_argument("--tpot-slo-ms", type=float, default=None)
    parser.add_argument("--workloads", default="512:256,1024:128,2048:128,4096:64",
                        help="Comma-separated input:output token pairs")
    parser.add_argument("--bandwidths-gbps", default="0.5,1,5,10,25,100",
                        help="Comma-separated decimal Gbps values")
    parser.add_argument("--kv-bytes-per-token", type=int, default=None,
                        help="Override KV bytes/token for sensitivity (e.g. 131072 for Llama-3.1-8B)")
    parser.add_argument("--compression-ratio", type=float, default=1.0)
    parser.add_argument("--codec-overhead-ms", type=float, default=0.0)
    parser.add_argument("--fixed-overhead-ms", type=float, default=1.0)
    parser.add_argument("--ratio-mode", default="continuous", choices=["continuous", "discrete"])
    parser.add_argument("--link-scope", default="per_prefill_replica", choices=["per_prefill_replica", "shared_pool"],
                        help="Network cap topology applied identically in continuous and discrete modes")
    parser.add_argument("--decode-rate-mode", default="pure_p95", choices=["raw", "pure_p95", "pure_p50"],
                        help="Use prefill-free c/tpot_p95 (recommended for --quick output_len=64) or raw")
    parser.add_argument("--no-link-cap", action="store_true")
    parser.add_argument("--max-errors-per-point", type=int, default=0,
                        help="Optional sensitivity override (default 0 strict; e.g. 1 to keep 31/32 points with 0 HTTP errors)")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-plot", default=None)
    args = parser.parse_args()

    gpu_a = apply_max_errors_filter(
        apply_decode_rate_mode(GPUProfile.from_json(args.gpu_a), args.decode_rate_mode),
        args.max_errors_per_point,
    )
    gpu_b = apply_max_errors_filter(
        apply_decode_rate_mode(GPUProfile.from_json(args.gpu_b), args.decode_rate_mode),
        args.max_errors_per_point,
    )
    if args.cost_a is not None:
        gpu_a = gpu_a.with_cost(args.cost_a)
    if args.cost_b is not None:
        gpu_b = gpu_b.with_cost(args.cost_b)

    base_slo = DEFAULT_SLO_TIERS[args.slo]
    slo = SLOTarget(
        name=base_slo.name,
        ttft_slo_ms=args.ttft_slo_ms or base_slo.ttft_slo_ms,
        tpot_slo_ms=args.tpot_slo_ms or base_slo.tpot_slo_ms,
        metric=base_slo.metric,
    )

    workloads = parse_workloads(args.workloads)
    bws = [float(x) for x in args.bandwidths_gbps.split(",")]
    kv_bpt = args.kv_bytes_per_token or gpu_a.kv_bytes_per_token

    grid: List[List[BoundaryPointResult]] = []
    for L, O in workloads:
        row: List[BoundaryPointResult] = []
        for bw in bws:
            net = NetworkModel(
                link_bandwidth_gbps=bw,
                compression_ratio=args.compression_ratio,
                codec_overhead_ms=args.codec_overhead_ms,
                fixed_handoff_overhead_ms=args.fixed_overhead_ms,
                enforce_link_capacity=not args.no_link_cap,
                link_scope=args.link_scope,
            )
            pt = evaluate_pair_point(
                gpu_a=gpu_a,
                gpu_b=gpu_b,
                input_len=L,
                output_len=O,
                slo=slo,
                network=net,
                kv_bytes_per_token=kv_bpt,
                ratio_mode=args.ratio_mode,
            )
            row.append(pt)
        grid.append(row)

    # Rich summary table
    mode_label = "continuous scaled cap/$" if args.ratio_mode == "continuous" else "discrete pool"
    table = Table(
        title=(
            f"Decision Boundary: {gpu_a.gpu_label} (${gpu_a.cost_per_hour_usd:.3f}/hr) vs "
            f"{gpu_b.gpu_label} (${gpu_b.cost_per_hour_usd:.3f}/hr) | "
            f"SLO={slo.name} (TTFT<={slo.ttft_slo_ms:g}ms, TPOT<={slo.tpot_slo_ms:g}ms {slo.metric}) | "
            f"KV={kv_bpt//1024}KB/tok | {mode_label} | link={args.link_scope}"
        )
    )
    table.add_column("Workload", style="cyan")
    table.add_column("Break-Even BW", justify="right")
    for bw in bws:
        table.add_column(f"{bw:g} Gbps", justify="center")

    for (L, O), row in zip(workloads, grid):
        be = row[0].break_even_bandwidth_gbps
        be_str = f"{be:g} Gbps" if be is not None else "Never"
        cells = []
        for pt in row:
            adv = f"{pt.hetero_advantage_pct:+.1f}%" if pt.hetero_advantage_pct is not None else "H-only"
            color = {"hetero_disagg": "green", "homo_disagg": "yellow", "aggregated": "blue", "infeasible": "dim"}[pt.winner_category]
            cells.append(f"[{color}]{pt.winner_category}[/{color}]\n{pt.winner_goodput_per_dollar:.2f} ({adv})")
        table.add_row(f"({L}, {O})", be_str, *cells)
    console.print(table)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "gpu_a": {"label": gpu_a.gpu_label, "name": gpu_a.gpu_name, "cost_per_hour_usd": gpu_a.cost_per_hour_usd},
        "gpu_b": {"label": gpu_b.gpu_label, "name": gpu_b.gpu_name, "cost_per_hour_usd": gpu_b.cost_per_hour_usd},
        "slo": slo.model_dump(),
        "kv_bytes_per_token": kv_bpt,
        "compression_ratio": args.compression_ratio,
        "codec_overhead_ms": args.codec_overhead_ms,
        "ratio_mode": args.ratio_mode,
        "link_scope": args.link_scope,
        "estimate_semantics": (
            "continuous_scaled_capacity_per_dollar (NOT single 1P:1D pair rate; see single_pair_1p1d_gpd)"
            if args.ratio_mode == "continuous"
            else "discrete_integer_pool_ratios"
        ),
        "decode_rate_mode": args.decode_rate_mode,
        "max_errors_per_point": args.max_errors_per_point,
        "workloads": workloads,
        "bandwidths_gbps": bws,
        "grid": [[pt.model_dump() for pt in row] for row in grid],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    console.print(f"[green]Saved JSON report:[/green] {out_json}")

    if args.output_plot:
        err_tag = f" | max_err={args.max_errors_per_point}" if args.max_errors_per_point > 0 else ""
        title = (
            f"{gpu_a.gpu_label} (${gpu_a.cost_per_hour_usd:.3f}/hr) vs "
            f"{gpu_b.gpu_label} (${gpu_b.cost_per_hour_usd:.3f}/hr) — "
            f"{slo.name} SLO (TTFT≤{slo.ttft_slo_ms:g}ms, TPOT≤{slo.tpot_slo_ms:g}ms) | "
            f"KV={kv_bpt//1024}KB/tok | {mode_label} | {args.link_scope}{err_tag}"
        )
        render_heatmap(grid, workloads, bws, title, Path(args.output_plot))
        console.print(f"[green]Saved heatmap PNG:[/green] {args.output_plot}")


if __name__ == "__main__":
    main()
