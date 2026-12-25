"""Unit tests for the Option B SLO-compliant Goodput/$ decision-boundary model."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from hetero_policy.goodput_model import (
    AggregatedPoint,
    DecodePoint,
    GPUProfile,
    NetworkModel,
    PrefillPoint,
    SLOTarget,
    evaluate_disaggregated,
    evaluate_pair_point,
    find_break_even_bandwidth_gbps,
)


def _make_profiles():
    # Synthetic asymmetric pair mimicking compute-heavy Prefill GPU (A) and cheap BW-rich Decode GPU (B)
    gpu_a = GPUProfile(
        gpu_label="l40s",
        gpu_name="NVIDIA L40S",
        vram_gb=48.0,
        cost_per_hour_usd=0.60,
        model_id="Qwen/Qwen2.5-7B-Instruct",
        kv_bytes_per_token=57344,  # 56 KB/tok
        prefill_curve=[
            PrefillPoint(input_len=1024, concurrency=1, req_per_s=4.0, prompt_tok_per_s=4096, ttft_p50_ms=250, ttft_p95_ms=270, ttft_p99_ms=290),
            PrefillPoint(input_len=1024, concurrency=4, req_per_s=10.0, prompt_tok_per_s=10240, ttft_p50_ms=400, ttft_p95_ms=450, ttft_p99_ms=480),
            PrefillPoint(input_len=1024, concurrency=8, req_per_s=12.0, prompt_tok_per_s=12288, ttft_p50_ms=700, ttft_p95_ms=850, ttft_p99_ms=920),
            PrefillPoint(input_len=4096, concurrency=1, req_per_s=1.0, prompt_tok_per_s=4096, ttft_p50_ms=950, ttft_p95_ms=980, ttft_p99_ms=1020),
        ],
        decode_curve=[
            DecodePoint(input_len=1024, output_len=128, concurrency=16, decode_tok_per_s=500, tpot_p50_ms=30, tpot_p95_ms=35, tpot_p99_ms=40),
            DecodePoint(input_len=4096, output_len=64, concurrency=8, decode_tok_per_s=220, tpot_p50_ms=34, tpot_p95_ms=42, tpot_p99_ms=48),
        ],
        aggregated_curve=[
            AggregatedPoint(
                input_len=1024, output_len=128, target_rps=3.0, achieved_rps=3.0,
                ttft_p50_ms=500, ttft_p95_ms=750, ttft_p99_ms=900,
                tpot_p50_ms=32, tpot_p95_ms=45, tpot_p99_ms=52,
            ),
            AggregatedPoint(
                input_len=4096, output_len=64, target_rps=0.7, achieved_rps=0.7,
                ttft_p50_ms=800, ttft_p95_ms=950, ttft_p99_ms=1100,
                tpot_p50_ms=35, tpot_p95_ms=48, tpot_p99_ms=55,
            ),
        ],
    )

    gpu_b = GPUProfile(
        gpu_label="rtx3090",
        gpu_name="NVIDIA GeForce RTX 3090",
        vram_gb=24.0,
        cost_per_hour_usd=0.20,
        model_id="Qwen/Qwen2.5-7B-Instruct",
        kv_bytes_per_token=57344,
        prefill_curve=[
            PrefillPoint(input_len=1024, concurrency=1, req_per_s=1.2, prompt_tok_per_s=1228, ttft_p50_ms=820, ttft_p95_ms=900, ttft_p99_ms=950),
            PrefillPoint(input_len=4096, concurrency=1, req_per_s=0.3, prompt_tok_per_s=1228, ttft_p50_ms=3200, ttft_p95_ms=3400, ttft_p99_ms=3500),
        ],
        decode_curve=[
            DecodePoint(input_len=1024, output_len=128, concurrency=16, decode_tok_per_s=480, tpot_p50_ms=31, tpot_p95_ms=38, tpot_p99_ms=44),
            DecodePoint(input_len=4096, output_len=64, concurrency=8, decode_tok_per_s=200, tpot_p50_ms=38, tpot_p95_ms=46, tpot_p99_ms=52),
        ],
        aggregated_curve=[
            AggregatedPoint(
                input_len=1024, output_len=128, target_rps=0.8, achieved_rps=0.8,
                ttft_p50_ms=700, ttft_p95_ms=900, ttft_p99_ms=980,
                tpot_p50_ms=38, tpot_p95_ms=48, tpot_p99_ms=55,
            ),
        ],
    )
    return gpu_a, gpu_b


def test_evaluate_all_six_placements_and_hetero_win_on_fast_link():
    gpu_a, gpu_b = _make_profiles()
    slo = SLOTarget(name="balanced", ttft_slo_ms=1000.0, tpot_slo_ms=50.0, metric="p95")
    res = evaluate_pair_point(
        gpu_a=gpu_a,
        gpu_b=gpu_b,
        input_len=1024,
        output_len=128,
        slo=slo,
        network=NetworkModel(link_bandwidth_gbps=25.0),
        ratio_mode="continuous",
    )
    assert len(res.evaluations) == 6
    assert res.winner_category == "hetero_disagg"
    assert res.winner == "Hetero-Disagg (l40s -> rtx3090)"
    # Verify exact continuous balanced formula: 1 / (cost_p/cap_p + cost_d/cap_d)
    # cap_p(l40s @ ttft<=1000-19.8ms) = 12.0 req/s, cap_d(3090) = 480/128 = 3.75 req/s
    expected_gpd = 1.0 / (0.60 / 12.0 + 0.20 / 3.75)
    assert res.winner_goodput_per_dollar == pytest.approx(expected_gpd, rel=1e-3)
    assert res.hetero_advantage_pct is not None and res.hetero_advantage_pct > 0


def test_slow_link_kills_hetero_advantage():
    gpu_a, gpu_b = _make_profiles()
    slo = SLOTarget(name="balanced", ttft_slo_ms=1000.0, tpot_slo_ms=50.0, metric="p95")
    # 0.2 Gbps = 25 MB/s -> 58.7 MB KV @ 1024 takes ~2,349 ms (> 1000 ms TTFT SLO!)
    res = evaluate_pair_point(
        gpu_a=gpu_a,
        gpu_b=gpu_b,
        input_len=1024,
        output_len=128,
        slo=slo,
        network=NetworkModel(link_bandwidth_gbps=0.2),
        ratio_mode="continuous",
    )
    assert res.best_hetero_gpd == 0.0
    assert res.winner_category == "aggregated"


def test_discrete_pool_ratio_enforces_link_saturation():
    gpu_a, gpu_b = _make_profiles()
    slo = SLOTarget(name="balanced", ttft_slo_ms=1000.0, tpot_slo_ms=50.0, metric="p95")
    ev = evaluate_disaggregated(
        gpu_a, gpu_b, input_len=1024, output_len=128, slo=slo,
        network=NetworkModel(link_bandwidth_gbps=1.0, enforce_link_capacity=True),
        ratio_mode="discrete",
    )
    # 1 Gbps = 125 MB/s; 1024 * 56 KB = 58.72 MB -> link cap ~2.13 req/s
    assert ev.feasible is True
    assert ev.bottleneck == "link_per_prefill"
    assert ev.link_cap_rps is not None
    n_p = int(ev.pool_ratio.split(":")[0])
    assert ev.goodput_rps == pytest.approx(n_p * ev.link_cap_rps, rel=1e-3)


def test_break_even_bandwidth_increases_with_kv_size():
    gpu_a, gpu_b = _make_profiles()
    slo = SLOTarget(name="balanced", ttft_slo_ms=1000.0, tpot_slo_ms=50.0, metric="p95")
    be_qwen = find_break_even_bandwidth_gbps(
        gpu_a, gpu_b, 1024, 128, slo, kv_bytes_per_token=57344
    )
    be_llama = find_break_even_bandwidth_gbps(
        gpu_a, gpu_b, 1024, 128, slo, kv_bytes_per_token=131072
    )
    assert be_qwen is not None and be_llama is not None
    assert be_llama > be_qwen


def test_continuous_per_prefill_link_scope_caps_gpd():
    """Continuous mode must enforce per-prefill link_cap identically to discrete mode."""
    gpu_a, gpu_b = _make_profiles()
    slo = SLOTarget(name="balanced", ttft_slo_ms=1000.0, tpot_slo_ms=50.0, metric="p95")
    # At 2 Gbps = 250 MB/s, 1024*56KB = 58.72 MB -> link_cap ~4.26 rps < l40s p_cap=12.0 rps
    ev = evaluate_disaggregated(
        gpu_a, gpu_b, input_len=1024, output_len=128, slo=slo,
        network=NetworkModel(link_bandwidth_gbps=2.0, enforce_link_capacity=True, link_scope="per_prefill_replica"),
        ratio_mode="continuous",
    )
    assert ev.feasible is True
    assert ev.is_scaled_continuous_estimate is True
    assert ev.bottleneck == "link_per_prefill_balanced"
    assert ev.link_cap_rps is not None and ev.prefill_cap_rps == pytest.approx(ev.link_cap_rps, rel=1e-3)
    expected_gpd = 1.0 / (0.60 / ev.link_cap_rps + 0.20 / ev.decode_cap_rps)
    assert ev.goodput_per_dollar == pytest.approx(expected_gpd, rel=1e-3)


def test_shared_pool_link_scope_behavior():
    """shared_pool caps discrete pool total and labels continuous as unbounded-fabric upper bound."""
    gpu_a, gpu_b = _make_profiles()
    slo = SLOTarget(name="balanced", ttft_slo_ms=1000.0, tpot_slo_ms=50.0, metric="p95")
    net = NetworkModel(link_bandwidth_gbps=1.0, enforce_link_capacity=True, link_scope="shared_pool")

    ev_disc = evaluate_disaggregated(gpu_a, gpu_b, 1024, 128, slo, net, ratio_mode="discrete")
    assert ev_disc.bottleneck == "link_shared_pool"
    assert ev_disc.goodput_rps == pytest.approx(ev_disc.link_cap_rps, rel=1e-3)

    ev_cont = evaluate_disaggregated(gpu_a, gpu_b, 1024, 128, slo, net, ratio_mode="continuous")
    assert "unbounded_pool_fabric_upper_bound" in ev_cont.note
    assert ev_cont.single_pair_1p1d_gpd is not None and ev_cont.single_pair_1p1d_gpd < ev_cont.goodput_per_dollar


def test_single_pair_1p1d_reported_separately_from_continuous_ratio():
    """Verify L40S->3090 balanced ratio (1:4.37) is distinct from physical 1P:1D."""
    gpu_a, gpu_b = _make_profiles()
    slo = SLOTarget(name="balanced", ttft_slo_ms=1000.0, tpot_slo_ms=50.0, metric="p95")
    ev = evaluate_disaggregated(
        gpu_a, gpu_b, 1024, 128, slo,
        NetworkModel(link_bandwidth_gbps=25.0, link_scope="per_prefill_replica"),
        ratio_mode="continuous",
    )
    assert ev.is_scaled_continuous_estimate is True
    # p_cap=12.0, d_cap=3.75 -> 1P:1D = min(12,3.75)/(0.60+0.20) = 4.6875 vs scaled continuous ~9.68
    assert ev.single_pair_1p1d_gpd == pytest.approx(3.75 / 0.80, rel=1e-3)
    assert ev.goodput_per_dollar > ev.single_pair_1p1d_gpd


def test_validate_max_model_len_rejects_insufficient_headroom():
    """An 8192-token prompt plus output tokens must reject max_model_len=8192."""
    from scripts.profile_single_gpu_vllm import validate_max_model_len

    with pytest.raises(ValueError, match="smaller than max required context"):
        validate_max_model_len(8192, [4096, 8192], [4096, 8192], 64, [(8192, 64)])
    assert validate_max_model_len(9216, [4096, 8192], [4096, 8192], 64, [(8192, 64)]) == 8256


def test_analyze_cli_end_to_end_with_heatmap(tmp_path: Path):
    gpu_a, gpu_b = _make_profiles()
    pa = tmp_path / "a.json"
    pb = tmp_path / "b.json"
    out_json = tmp_path / "boundary.json"
    out_png = tmp_path / "boundary.png"
    pa.write_text(json.dumps(gpu_a.model_dump()), encoding="utf-8")
    pb.write_text(json.dumps(gpu_b.model_dump()), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable, "scripts/analyze_decision_boundary.py",
            "--gpu-a", str(pa),
            "--gpu-b", str(pb),
            "--workloads", "1024:128,4096:64",
            "--bandwidths-gbps", "0.5,5,25",
            "--output-json", str(out_json),
            "--output-plot", str(out_png),
        ],
        capture_output=True, text=True, check=True,
    )
    assert out_json.exists()
    assert out_png.exists() and out_png.stat().st_size > 10_000
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["grid"]) == 2
    assert len(data["grid"][0]) == 3
    assert "Saved heatmap PNG" in proc.stdout
