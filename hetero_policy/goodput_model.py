"""Analytical SLO-compliant Goodput/$ decision-boundary model for Option B.

Grounded in measured single-GPU vLLM/SGLang curves:
  - Prefill curve: (input_len, concurrency) -> (req_per_s, ttft_p50/p95/p99_ms)
  - Decode curve:  (input_len, concurrency) -> (decode_tok_per_s, tpot_p50/p95/p99_ms, preemptions)
  - Aggregated curve: (input_len, output_len, arrival_rate_rps) -> (goodput_rps, ttft_*, tpot_*)

Evaluates for any accelerator pair (A, B), workload (input_len, output_len),
SLO target (ttft_slo_ms, tpot_slo_ms), and link bandwidth (Gbps):
  1. Aggregated-A
  2. Aggregated-B
  3. Homo-Disagg A->A
  4. Homo-Disagg B->B
  5. Hetero-Disagg A->B
  6. Hetero-Disagg B->A

Outputs winning configuration on goodput/$ (req/s per $/hr), percentage margin
over the best non-heterogeneous baseline, pool utilization & bottleneck, and
break-even link bandwidth where heterogeneity becomes profitable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field


SLOMetric = Literal["p50", "p95", "p99"]


class PrefillPoint(BaseModel):
    input_len: int
    concurrency: int
    req_per_s: float
    prompt_tok_per_s: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    errors: int = 0

    def ttft_for(self, metric: SLOMetric) -> float:
        return float(getattr(self, f"ttft_{metric}_ms"))


class DecodePoint(BaseModel):
    input_len: int
    output_len: int
    concurrency: int
    decode_tok_per_s: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    tpot_p99_ms: float
    preemptions: int = 0
    errors: int = 0

    def tpot_for(self, metric: SLOMetric) -> float:
        return float(getattr(self, f"tpot_{metric}_ms"))


class AggregatedPoint(BaseModel):
    input_len: int
    output_len: int
    target_rps: float
    achieved_rps: float
    goodput_rps: Optional[float] = None
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    tpot_p99_ms: float
    # Optional per-request latencies to evaluate arbitrary SLO targets accurately
    request_latencies: Optional[List[Tuple[float, float]]] = Field(
        None, description="Optional list of (ttft_ms, tpot_ms) per completed request"
    )
    duration_s: float = 1.0
    preemptions: int = 0
    errors: int = 0

    def ttft_for(self, metric: SLOMetric) -> float:
        return float(getattr(self, f"ttft_{metric}_ms"))

    def tpot_for(self, metric: SLOMetric) -> float:
        return float(getattr(self, f"tpot_{metric}_ms"))


class GPUProfile(BaseModel):
    """Measured single-GPU serving profile emitted by scripts/profile_single_gpu_vllm.py."""
    gpu_label: str
    gpu_name: str
    vram_gb: float
    cost_per_hour_usd: float
    model_id: str
    dtype: str = "bfloat16"
    kv_bytes_per_token: int
    engine: str = "vllm"
    engine_version: str = "unknown"
    max_kv_tokens: Optional[int] = None
    prefill_curve: List[PrefillPoint] = Field(default_factory=list)
    decode_curve: List[DecodePoint] = Field(default_factory=list)
    aggregated_curve: List[AggregatedPoint] = Field(default_factory=list)
    metadata: Dict[str, object] = Field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "GPUProfile":
        with open(path, "r", encoding="utf-8") as f:
            return cls.model_validate(json.load(f))

    def with_cost(self, cost_per_hour_usd: float) -> "GPUProfile":
        return self.model_copy(update={"cost_per_hour_usd": cost_per_hour_usd})


class SLOTarget(BaseModel):
    name: str = "balanced"
    ttft_slo_ms: float
    tpot_slo_ms: float
    metric: SLOMetric = "p95"


class NetworkModel(BaseModel):
    """KV transfer timing model (decimal Gbps: 1 Gbps = 1e9 bits/s = 125 MB/s).

    link_scope defines the physical topology enforced identically in continuous and discrete modes:
      - "per_prefill_replica": each prefill GPU has its own `link_bandwidth_gbps` egress link
        (p_cap_eff = min(p_cap, link_cap)).
      - "shared_pool": all prefill->decode traffic in the cluster shares one `link_bandwidth_gbps`
        fabric (discrete caps pool total at min(n_p*p_cap, n_d*d_cap, link_cap); continuous reports
        the unbounded-fabric scaled upper bound and flags the shared-fabric limit explicitly).
    """
    link_bandwidth_gbps: float = 10.0
    compression_ratio: float = 1.0
    codec_overhead_ms: float = 0.0
    fixed_handoff_overhead_ms: float = 1.0
    enforce_link_capacity: bool = True
    link_scope: Literal["per_prefill_replica", "shared_pool"] = "per_prefill_replica"

    def wire_bytes(self, kv_bytes_per_token: int, input_len: int) -> float:
        return (kv_bytes_per_token * input_len) / max(self.compression_ratio, 1e-9)

    def transfer_time_ms(self, kv_bytes_per_token: int, input_len: int) -> float:
        bw_bytes_per_sec = (self.link_bandwidth_gbps * 1e9) / 8.0
        wire = self.wire_bytes(kv_bytes_per_token, input_len)
        wire_ms = (wire / bw_bytes_per_sec) * 1000.0 if bw_bytes_per_sec > 0 else float("inf")
        return wire_ms + self.codec_overhead_ms + self.fixed_handoff_overhead_ms

    def max_link_rps(self, kv_bytes_per_token: int, input_len: int) -> float:
        bw_bytes_per_sec = (self.link_bandwidth_gbps * 1e9) / 8.0
        wire = self.wire_bytes(kv_bytes_per_token, input_len)
        return bw_bytes_per_sec / wire if wire > 0 else float("inf")


class PlacementEvaluation(BaseModel):
    name: str
    category: Literal["aggregated", "homo_disagg", "hetero_disagg"]
    prefill_gpu: str
    decode_gpu: Optional[str] = None
    pool_ratio: str = "1"
    goodput_rps: float
    hourly_cost_usd: float
    goodput_per_dollar: float
    prefill_cap_rps: Optional[float] = None
    decode_cap_rps: Optional[float] = None
    link_cap_rps: Optional[float] = None
    single_pair_1p1d_gpd: Optional[float] = None
    is_scaled_continuous_estimate: bool = False
    kv_transfer_ms: float = 0.0
    bottleneck: str = "none"
    prefill_util: Optional[float] = None
    decode_util: Optional[float] = None
    feasible: bool = False
    note: str = ""


class BoundaryPointResult(BaseModel):
    input_len: int
    output_len: int
    slo_name: str
    ttft_slo_ms: float
    tpot_slo_ms: float
    link_bandwidth_gbps: float
    kv_bytes_per_token: int
    compression_ratio: float
    evaluations: List[PlacementEvaluation]
    winner: str
    winner_category: Literal["aggregated", "homo_disagg", "hetero_disagg", "infeasible"]
    winner_goodput_per_dollar: float
    best_hetero_name: str
    best_hetero_gpd: float
    best_non_hetero_name: str
    best_non_hetero_gpd: float
    hetero_advantage_pct: Optional[float] = None
    break_even_bandwidth_gbps: Optional[float] = None


DEFAULT_CLUSTER_RATIOS: List[Tuple[int, int]] = [
    (1, 1),
    (1, 2),
    (2, 1),
    (1, 3),
    (3, 1),
    (1, 4),
    (2, 3),
    (3, 2),
]

DEFAULT_SLO_TIERS: Dict[str, SLOTarget] = {
    "tight": SLOTarget(name="tight", ttft_slo_ms=500.0, tpot_slo_ms=30.0, metric="p95"),
    "balanced": SLOTarget(name="balanced", ttft_slo_ms=1000.0, tpot_slo_ms=50.0, metric="p95"),
    "relaxed": SLOTarget(name="relaxed", ttft_slo_ms=2500.0, tpot_slo_ms=100.0, metric="p95"),
}


def _select_bracketing_keys(keys: List[int], target: int) -> Tuple[int, Optional[int], float]:
    """Return (lo, hi, weight) for linear interpolation; exact match sets hi=None."""
    uniq = sorted(set(keys))
    if not uniq:
        raise ValueError("No measured points available.")
    if target in uniq:
        return target, None, 0.0
    if target < uniq[0]:
        return uniq[0], None, 0.0
    if target > uniq[-1]:
        return uniq[-1], None, 0.0
    for lo, hi in zip(uniq, uniq[1:]):
        if lo < target < hi:
            w = (target - lo) / (hi - lo)
            return lo, hi, w
    return uniq[-1], None, 0.0


def _prefill_capacity_at_len(
    points: List[PrefillPoint],
    ttft_budget_ms: float,
    metric: SLOMetric,
) -> float:
    if ttft_budget_ms <= 0:
        return 0.0
    ok = [p for p in points if p.errors == 0 and p.ttft_for(metric) <= ttft_budget_ms]
    return max((p.req_per_s for p in ok), default=0.0)


def estimate_prefill_capacity_rps(
    profile: GPUProfile,
    input_len: int,
    ttft_budget_ms: float,
    metric: SLOMetric = "p95",
) -> Tuple[float, str]:
    """Estimate single-GPU prefill capacity (req/s) meeting ttft_budget_ms."""
    if not profile.prefill_curve or ttft_budget_ms <= 0:
        return 0.0, "no_data_or_no_budget"
    lengths = [p.input_len for p in profile.prefill_curve]
    lo, hi, w = _select_bracketing_keys(lengths, input_len)
    cap_lo = _prefill_capacity_at_len(
        [p for p in profile.prefill_curve if p.input_len == lo], ttft_budget_ms, metric
    )
    if hi is None:
        note = "" if lo == input_len else f"nearest_len={lo}"
        return cap_lo, note
    cap_hi = _prefill_capacity_at_len(
        [p for p in profile.prefill_curve if p.input_len == hi], ttft_budget_ms, metric
    )
    cap = (1.0 - w) * cap_lo + w * cap_hi
    return cap, f"interp[{lo},{hi}]"


def _decode_capacity_at_len(
    points: List[DecodePoint],
    output_len: int,
    tpot_slo_ms: float,
    metric: SLOMetric,
    allow_preemptions: bool = False,
) -> float:
    ok = [
        p for p in points
        if p.errors == 0
        and p.tpot_for(metric) <= tpot_slo_ms
        and (allow_preemptions or p.preemptions == 0)
    ]
    if not ok:
        return 0.0
    return max(p.decode_tok_per_s / max(1, output_len) for p in ok)


def estimate_decode_capacity_rps(
    profile: GPUProfile,
    input_len: int,
    output_len: int,
    tpot_slo_ms: float,
    metric: SLOMetric = "p95",
    allow_preemptions: bool = False,
) -> Tuple[float, str]:
    """Estimate single-GPU decode capacity (req/s) meeting tpot_slo_ms."""
    if not profile.decode_curve or output_len <= 0:
        return 0.0, "no_data"
    lengths = [p.input_len for p in profile.decode_curve]
    lo, hi, w = _select_bracketing_keys(lengths, input_len)
    cap_lo = _decode_capacity_at_len(
        [p for p in profile.decode_curve if p.input_len == lo],
        output_len, tpot_slo_ms, metric, allow_preemptions,
    )
    if hi is None:
        note = "" if lo == input_len else f"nearest_len={lo}"
        return cap_lo, note
    cap_hi = _decode_capacity_at_len(
        [p for p in profile.decode_curve if p.input_len == hi],
        output_len, tpot_slo_ms, metric, allow_preemptions,
    )
    cap = (1.0 - w) * cap_lo + w * cap_hi
    return cap, f"interp[{lo},{hi}]"


def evaluate_aggregated(
    profile: GPUProfile,
    input_len: int,
    output_len: int,
    slo: SLOTarget,
) -> PlacementEvaluation:
    """Evaluate single-GPU aggregated serving from measured mixed-load curve."""
    name = f"Aggregated ({profile.gpu_label})"
    exact = [
        p for p in profile.aggregated_curve
        if p.input_len == input_len and p.output_len == output_len and p.errors == 0
    ]
    note = ""
    candidates = exact
    if not candidates and profile.aggregated_curve:
        # Nearest workload fallback — flagged explicitly so reviewers see it isn't exact.
        best_pair = min(
            {(p.input_len, p.output_len) for p in profile.aggregated_curve},
            key=lambda pair: abs(pair[0] - input_len) / max(1, input_len)
            + abs(pair[1] - output_len) / max(1, output_len),
        )
        candidates = [
            p for p in profile.aggregated_curve
            if (p.input_len, p.output_len) == best_pair and p.errors == 0
        ]
        note = f"nearest_workload={best_pair[0]}/{best_pair[1]}"

    best_goodput = 0.0
    for p in candidates:
        if p.request_latencies is not None and p.duration_s > 0:
            ok_reqs = sum(
                1 for ttft, tpot in p.request_latencies
                if ttft <= slo.ttft_slo_ms and tpot <= slo.tpot_slo_ms
            )
            best_goodput = max(best_goodput, ok_reqs / p.duration_s)
        elif p.ttft_for(slo.metric) <= slo.ttft_slo_ms and p.tpot_for(slo.metric) <= slo.tpot_slo_ms:
            best_goodput = max(best_goodput, p.achieved_rps)

    if best_goodput <= 0:
        return PlacementEvaluation(
            name=name,
            category="aggregated",
            prefill_gpu=profile.gpu_label,
            decode_gpu=profile.gpu_label,
            pool_ratio="1",
            goodput_rps=0.0,
            hourly_cost_usd=profile.cost_per_hour_usd,
            goodput_per_dollar=0.0,
            bottleneck="slo_unmet" if candidates else "no_agg_data",
            feasible=False,
            note=note,
        )

    gpd = best_goodput / profile.cost_per_hour_usd
    return PlacementEvaluation(
        name=name,
        category="aggregated",
        prefill_gpu=profile.gpu_label,
        decode_gpu=profile.gpu_label,
        pool_ratio="1",
        goodput_rps=round(best_goodput, 4),
        hourly_cost_usd=round(profile.cost_per_hour_usd, 4),
        goodput_per_dollar=round(gpd, 4),
        feasible=True,
        note=note,
    )


def evaluate_disaggregated(
    prefill_profile: GPUProfile,
    decode_profile: GPUProfile,
    input_len: int,
    output_len: int,
    slo: SLOTarget,
    network: NetworkModel,
    kv_bytes_per_token: Optional[int] = None,
    ratio_mode: Literal["continuous", "discrete"] = "continuous",
    cluster_ratios: Optional[List[Tuple[int, int]]] = None,
    allow_preemptions: bool = False,
) -> PlacementEvaluation:
    """Evaluate disaggregated P->D placement for a given workload, SLO, and network."""
    is_hetero = prefill_profile.gpu_label != decode_profile.gpu_label
    category: Literal["homo_disagg", "hetero_disagg"] = "hetero_disagg" if is_hetero else "homo_disagg"
    prefix = "Hetero-Disagg" if is_hetero else "Homo-Disagg"
    name = f"{prefix} ({prefill_profile.gpu_label} -> {decode_profile.gpu_label})"

    kv_bpt = kv_bytes_per_token if kv_bytes_per_token is not None else prefill_profile.kv_bytes_per_token
    transfer_ms = network.transfer_time_ms(kv_bpt, input_len)
    ttft_budget_ms = slo.ttft_slo_ms - transfer_ms
    link_cap = network.max_link_rps(kv_bpt, input_len) if network.enforce_link_capacity else float("inf")
    cost_1p1d = prefill_profile.cost_per_hour_usd + decode_profile.cost_per_hour_usd

    if ttft_budget_ms <= 0:
        return PlacementEvaluation(
            name=name,
            category=category,
            prefill_gpu=prefill_profile.gpu_label,
            decode_gpu=decode_profile.gpu_label,
            pool_ratio="-",
            goodput_rps=0.0,
            hourly_cost_usd=round(cost_1p1d, 4),
            goodput_per_dollar=0.0,
            link_cap_rps=round(link_cap, 4) if link_cap != float("inf") else None,
            single_pair_1p1d_gpd=0.0,
            is_scaled_continuous_estimate=(ratio_mode == "continuous"),
            kv_transfer_ms=round(transfer_ms, 2),
            bottleneck="transfer_exceeds_ttft_slo",
            feasible=False,
        )

    p_cap, p_note = estimate_prefill_capacity_rps(prefill_profile, input_len, ttft_budget_ms, slo.metric)
    d_cap, d_note = estimate_decode_capacity_rps(
        decode_profile, input_len, output_len, slo.tpot_slo_ms, slo.metric, allow_preemptions
    )
    notes = ", ".join(x for x in [p_note, d_note] if x)

    if p_cap <= 0 or d_cap <= 0:
        bn = "ttft_slo" if p_cap <= 0 else "tpot_slo"
        return PlacementEvaluation(
            name=name,
            category=category,
            prefill_gpu=prefill_profile.gpu_label,
            decode_gpu=decode_profile.gpu_label,
            pool_ratio="-",
            goodput_rps=0.0,
            hourly_cost_usd=round(cost_1p1d, 4),
            goodput_per_dollar=0.0,
            prefill_cap_rps=round(p_cap, 4),
            decode_cap_rps=round(d_cap, 4),
            link_cap_rps=round(link_cap, 4) if link_cap != float("inf") else None,
            single_pair_1p1d_gpd=0.0,
            is_scaled_continuous_estimate=(ratio_mode == "continuous"),
            kv_transfer_ms=round(transfer_ms, 2),
            bottleneck=bn,
            feasible=False,
            note=notes,
        )

    # Always compute the discrete 1P:1D baseline using the exact same link_scope assumption.
    if network.enforce_link_capacity:
        rps_1p1d = min(p_cap, d_cap, link_cap)
    else:
        rps_1p1d = min(p_cap, d_cap)
    gpd_1p1d = rps_1p1d / cost_1p1d if cost_1p1d > 0 else 0.0

    if ratio_mode == "continuous":
        if network.enforce_link_capacity and network.link_scope == "per_prefill_replica":
            p_cap_eff = min(p_cap, link_cap)
            link_bound = link_cap < p_cap
        else:
            p_cap_eff = p_cap
            link_bound = False

        cost_per_rps = (
            prefill_profile.cost_per_hour_usd / p_cap_eff
            + decode_profile.cost_per_hour_usd / d_cap
        )
        gpd = 1.0 / cost_per_rps
        raw_ratio = d_cap / p_cap_eff
        ratio_str = f"{raw_ratio:.2f}:1" if raw_ratio >= 1 else f"1:{1.0/raw_ratio:.2f}"
        # Scaled rate corresponding to a reference hourly budget equal to cost_1p1d
        # (NOT what 1 physical P + 1 physical D delivers — see single_pair_1p1d_gpd!).
        goodput_rps = gpd * cost_1p1d
        bn = "link_per_prefill_balanced" if link_bound else "balanced_continuous"
        if network.enforce_link_capacity and network.link_scope == "shared_pool" and link_cap < min(p_cap, d_cap):
            notes = (
                (notes + "; " if notes else "")
                + f"unbounded_pool_fabric_upper_bound (shared_pool link_cap={link_cap:.2f}rps)"
            )
        elif link_bound:
            notes = (notes + "; " if notes else "") + f"capped_per_prefill_link={link_cap:.2f}rps"
        return PlacementEvaluation(
            name=name,
            category=category,
            prefill_gpu=prefill_profile.gpu_label,
            decode_gpu=decode_profile.gpu_label,
            pool_ratio=ratio_str,
            goodput_rps=round(goodput_rps, 4),
            hourly_cost_usd=round(cost_1p1d, 4),
            goodput_per_dollar=round(gpd, 4),
            prefill_cap_rps=round(p_cap_eff, 4),
            decode_cap_rps=round(d_cap, 4),
            link_cap_rps=round(link_cap, 4) if link_cap != float("inf") else None,
            single_pair_1p1d_gpd=round(gpd_1p1d, 4),
            is_scaled_continuous_estimate=True,
            kv_transfer_ms=round(transfer_ms, 2),
            bottleneck=bn,
            prefill_util=1.0,
            decode_util=1.0,
            feasible=True,
            note=notes,
        )

    # Discrete integer P:D pool ratios
    ratios = cluster_ratios or DEFAULT_CLUSTER_RATIOS
    best: Optional[PlacementEvaluation] = None
    for n_p, n_d in ratios:
        if network.enforce_link_capacity and network.link_scope == "per_prefill_replica":
            p_cap_eff = min(p_cap, link_cap)
            p_tot = n_p * p_cap_eff
            d_tot = n_d * d_cap
            raw_rps = min(n_p * p_cap, d_tot)
            eff_rps = min(p_tot, d_tot)
            if eff_rps < raw_rps:
                bn = "link_per_prefill"
            elif p_tot <= d_tot:
                bn = "prefill"
            else:
                bn = "decode"
        else:
            p_tot = n_p * p_cap
            d_tot = n_d * d_cap
            raw_rps = min(p_tot, d_tot)
            eff_rps = min(raw_rps, link_cap) if network.enforce_link_capacity else raw_rps
            if eff_rps < raw_rps:
                bn = "link_shared_pool"
            elif p_tot <= d_tot:
                bn = "prefill"
            else:
                bn = "decode"
        cost = n_p * prefill_profile.cost_per_hour_usd + n_d * decode_profile.cost_per_hour_usd
        gpd = eff_rps / cost if cost > 0 else 0.0
        cand = PlacementEvaluation(
            name=name,
            category=category,
            prefill_gpu=prefill_profile.gpu_label,
            decode_gpu=decode_profile.gpu_label,
            pool_ratio=f"{n_p}:{n_d}",
            goodput_rps=round(eff_rps, 4),
            hourly_cost_usd=round(cost, 4),
            goodput_per_dollar=round(gpd, 4),
            prefill_cap_rps=round(p_cap, 4),
            decode_cap_rps=round(d_cap, 4),
            link_cap_rps=round(link_cap, 4) if link_cap != float("inf") else None,
            single_pair_1p1d_gpd=round(gpd_1p1d, 4),
            is_scaled_continuous_estimate=False,
            kv_transfer_ms=round(transfer_ms, 2),
            bottleneck=bn,
            prefill_util=round(eff_rps / max(n_p * p_cap, 1e-9), 3),
            decode_util=round(eff_rps / max(n_d * d_cap, 1e-9), 3),
            feasible=eff_rps > 0,
            note=notes,
        )
        if best is None or cand.goodput_per_dollar > best.goodput_per_dollar:
            best = cand
    assert best is not None
    return best


def find_break_even_bandwidth_gbps(
    gpu_a: GPUProfile,
    gpu_b: GPUProfile,
    input_len: int,
    output_len: int,
    slo: SLOTarget,
    compression_ratio: float = 1.0,
    codec_overhead_ms: float = 0.0,
    fixed_handoff_overhead_ms: float = 1.0,
    kv_bytes_per_token: Optional[int] = None,
    ratio_mode: Literal["continuous", "discrete"] = "continuous",
    enforce_link_capacity: bool = True,
    link_scope: Literal["per_prefill_replica", "shared_pool"] = "per_prefill_replica",
    bw_min_gbps: float = 0.1,
    bw_max_gbps: float = 1000.0,
    iterations: int = 24,
) -> Optional[float]:
    """Binary search lowest link bandwidth where Hetero-Disagg beats best non-hetero."""
    def hetero_margin(bw_gbps: float) -> float:
        res = evaluate_pair_point(
            gpu_a=gpu_a,
            gpu_b=gpu_b,
            input_len=input_len,
            output_len=output_len,
            slo=slo,
            network=NetworkModel(
                link_bandwidth_gbps=bw_gbps,
                compression_ratio=compression_ratio,
                codec_overhead_ms=codec_overhead_ms,
                fixed_handoff_overhead_ms=fixed_handoff_overhead_ms,
                enforce_link_capacity=enforce_link_capacity,
                link_scope=link_scope,
            ),
            kv_bytes_per_token=kv_bytes_per_token,
            ratio_mode=ratio_mode,
            compute_break_even=False,
        )
        return res.best_hetero_gpd - res.best_non_hetero_gpd

    if hetero_margin(bw_max_gbps) <= 0:
        return None
    if hetero_margin(bw_min_gbps) > 0:
        return round(bw_min_gbps, 3)

    lo, hi = bw_min_gbps, bw_max_gbps
    for _ in range(iterations):
        mid = (lo * hi) ** 0.5  # geometric midpoint for log-scale bandwidth
        if hetero_margin(mid) > 0:
            hi = mid
        else:
            lo = mid
    return round(hi, 3)


def evaluate_pair_point(
    gpu_a: GPUProfile,
    gpu_b: GPUProfile,
    input_len: int,
    output_len: int,
    slo: SLOTarget,
    network: NetworkModel,
    kv_bytes_per_token: Optional[int] = None,
    ratio_mode: Literal["continuous", "discrete"] = "continuous",
    cluster_ratios: Optional[List[Tuple[int, int]]] = None,
    allow_preemptions: bool = False,
    compute_break_even: bool = True,
) -> BoundaryPointResult:
    """Compare Agg-A, Agg-B, Homo A->A, Homo B->B, Hetero A->B, and Hetero B->A."""
    kv_bpt = kv_bytes_per_token if kv_bytes_per_token is not None else gpu_a.kv_bytes_per_token
    evals = [
        evaluate_aggregated(gpu_a, input_len, output_len, slo),
        evaluate_aggregated(gpu_b, input_len, output_len, slo),
        evaluate_disaggregated(
            gpu_a, gpu_a, input_len, output_len, slo, network,
            kv_bytes_per_token=kv_bpt, ratio_mode=ratio_mode,
            cluster_ratios=cluster_ratios, allow_preemptions=allow_preemptions,
        ),
        evaluate_disaggregated(
            gpu_b, gpu_b, input_len, output_len, slo, network,
            kv_bytes_per_token=kv_bpt, ratio_mode=ratio_mode,
            cluster_ratios=cluster_ratios, allow_preemptions=allow_preemptions,
        ),
        evaluate_disaggregated(
            gpu_a, gpu_b, input_len, output_len, slo, network,
            kv_bytes_per_token=kv_bpt, ratio_mode=ratio_mode,
            cluster_ratios=cluster_ratios, allow_preemptions=allow_preemptions,
        ),
        evaluate_disaggregated(
            gpu_b, gpu_a, input_len, output_len, slo, network,
            kv_bytes_per_token=kv_bpt, ratio_mode=ratio_mode,
            cluster_ratios=cluster_ratios, allow_preemptions=allow_preemptions,
        ),
    ]

    best_all = max(evals, key=lambda e: e.goodput_per_dollar)
    heteros = [e for e in evals if e.category == "hetero_disagg"]
    non_heteros = [e for e in evals if e.category != "hetero_disagg"]
    best_h = max(heteros, key=lambda e: e.goodput_per_dollar)
    best_nh = max(non_heteros, key=lambda e: e.goodput_per_dollar)

    if best_all.goodput_per_dollar <= 0:
        winner = "infeasible"
        winner_cat: Literal["aggregated", "homo_disagg", "hetero_disagg", "infeasible"] = "infeasible"
    else:
        winner = best_all.name
        winner_cat = best_all.category

    if best_nh.goodput_per_dollar > 0:
        adv_pct = round(((best_h.goodput_per_dollar - best_nh.goodput_per_dollar) / best_nh.goodput_per_dollar) * 100.0, 2)
    elif best_h.goodput_per_dollar > 0:
        adv_pct = None  # non-hetero infeasible while hetero feasible
    else:
        adv_pct = 0.0

    break_even = None
    if compute_break_even:
        break_even = find_break_even_bandwidth_gbps(
            gpu_a=gpu_a,
            gpu_b=gpu_b,
            input_len=input_len,
            output_len=output_len,
            slo=slo,
            compression_ratio=network.compression_ratio,
            codec_overhead_ms=network.codec_overhead_ms,
            fixed_handoff_overhead_ms=network.fixed_handoff_overhead_ms,
            kv_bytes_per_token=kv_bpt,
            ratio_mode=ratio_mode,
            enforce_link_capacity=network.enforce_link_capacity,
            link_scope=network.link_scope,
        )

    return BoundaryPointResult(
        input_len=input_len,
        output_len=output_len,
        slo_name=slo.name,
        ttft_slo_ms=slo.ttft_slo_ms,
        tpot_slo_ms=slo.tpot_slo_ms,
        link_bandwidth_gbps=network.link_bandwidth_gbps,
        kv_bytes_per_token=kv_bpt,
        compression_ratio=network.compression_ratio,
        evaluations=evals,
        winner=winner,
        winner_category=winner_cat,
        winner_goodput_per_dollar=best_all.goodput_per_dollar,
        best_hetero_name=best_h.name,
        best_hetero_gpd=best_h.goodput_per_dollar,
        best_non_hetero_name=best_nh.name,
        best_non_hetero_gpd=best_nh.goodput_per_dollar,
        hetero_advantage_pct=adv_pct,
        break_even_bandwidth_gbps=break_even,
    )
