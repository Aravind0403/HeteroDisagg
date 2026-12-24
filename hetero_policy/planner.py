"""Heuristic cluster placement planner for heterogeneous disaggregated serving."""

import json
from pathlib import Path
from typing import List, Tuple
from hetero_prof.device_detector import load_spec_from_file
from hetero_prof.roofline import recommend_chunk_size
from hetero_policy.schema import (
    GPUInventoryItem,
    ModelMetadata,
    RoleAssignment,
    ClusterPlacementPlan,
    POPULAR_MODELS,
)


def _find_cluster_config_dir() -> Path:
    local_dir = Path(__file__).resolve().parent.parent / "configs" / "clusters"
    if local_dir.exists():
        return local_dir
    try:
        import configs.clusters  # type: ignore
        return Path(configs.clusters.__file__).resolve().parent
    except Exception:
        pass
    return local_dir


def load_cluster_inventory(cluster_path: str | Path) -> Tuple[str, List[GPUInventoryItem]]:
    """Load cluster inventory from JSON file."""
    path = Path(cluster_path)
    if not path.exists():
        # Check configs/clusters/
        candidate = _find_cluster_config_dir() / cluster_path
        if candidate.exists():
            path = candidate
        else:
            raise FileNotFoundError(f"Cluster config not found: {cluster_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cluster_name = data.get("cluster_name", "HeteroCluster")
    items: List[GPUInventoryItem] = []
    for raw in data.get("inventory", []):
        spec = load_spec_from_file(raw["device_spec"])
        items.append(
            GPUInventoryItem(
                spec=spec,
                count=int(raw["count"]),
                cost_per_hour_usd=float(raw["cost_per_hour_usd"]),
            )
        )
    return cluster_name, items


def _find_best_tp_degree(available_count: int, num_kv_heads: int) -> int:
    """
    Find the largest valid Tensor Parallelism degree <= available_count
    that evenly divides num_kv_heads.
    """
    if available_count <= 0:
        return 0
    for tp in [8, 4, 2, 1]:
        if tp <= available_count and num_kv_heads % tp == 0:
            return tp
    return 1


def plan_cluster_placement(
    inventory: List[GPUInventoryItem],
    model: ModelMetadata,
    cluster_name: str = "HeteroCluster",
) -> ClusterPlacementPlan:
    """
    Given a cluster inventory and a target model, deterministically assign
    accelerator tiers to Prefill vs. Decode roles and determine TP degrees.
    Enforces GPU count positivity, memory feasibility, and valid tier partitioning.
    """
    if not inventory:
        raise ValueError("Cannot plan placement for an empty GPU inventory.")

    for item in inventory:
        if item.count < 1:
            raise ValueError(
                f"GPU inventory item count must be >= 1, got {item.count} for {item.spec.device_name}"
            )
        if item.cost_per_hour_usd <= 0:
            raise ValueError(
                f"GPU rental cost must be positive, got ${item.cost_per_hour_usd} for {item.spec.device_name}"
            )

    if len(inventory) == 1:
        # Single tier cluster: split GPUs between Prefill and Decode
        item = inventory[0]
        if item.count < 2:
            raise ValueError(f"Need at least 2 GPUs to form disaggregated prefill/decode pools, got {item.count}.")
        prefill_count = item.count // 2
        decode_count = item.count - prefill_count
        prefill_item = GPUInventoryItem(spec=item.spec, count=prefill_count, cost_per_hour_usd=item.cost_per_hour_usd)
        decode_item = GPUInventoryItem(spec=item.spec, count=decode_count, cost_per_hour_usd=item.cost_per_hour_usd)
    else:
        # Multi-tier cluster: select best compute efficiency tier by index to handle duplicates safely
        best_compute_idx = max(
            range(len(inventory)),
            key=lambda i: inventory[i].compute_efficiency_tflops_per_dollar,
        )
        prefill_item = inventory[best_compute_idx]

        # Remaining tiers evaluated for Bandwidth Efficiency
        remaining_tiers = [item for i, item in enumerate(inventory) if i != best_compute_idx]
        decode_item = max(
            remaining_tiers,
            key=lambda x: x.bandwidth_efficiency_gb_s_per_dollar,
        )

    # Calculate valid TP degrees respecting GQA head divisibility
    prefill_tp = _find_best_tp_degree(prefill_item.count, model.num_kv_heads)
    decode_tp = _find_best_tp_degree(decode_item.count, model.num_kv_heads)

    if prefill_tp == 0 or decode_tp == 0:
        raise ValueError("Cannot form a valid plan: computed TP degree is 0.")

    # Memory feasibility validation: weights + workspace/cache headroom check
    # Engines reserve memory (e.g. vLLM default gpu_memory_utilization = 0.90)
    # Weights cannot consume the entire nominal GPU capacity, leaving no allowance for cache or workspace.
    DEFAULT_GPU_MEMORY_UTILIZATION = 0.90
    MIN_WORKSPACE_CACHE_GB = 2.0  # Minimum allowance for KV cache, workspace, and CUDA runtime context

    min_weights_fp16_gb = model.parameter_count_billions * 2.0
    min_weights_fp8_gb = model.parameter_count_billions * 1.0

    prefill_vram_gb = prefill_item.spec.memory_capacity_gb * prefill_tp
    decode_vram_gb = decode_item.spec.memory_capacity_gb * decode_tp

    usable_prefill_vram_gb = prefill_vram_gb * DEFAULT_GPU_MEMORY_UTILIZATION
    usable_decode_vram_gb = decode_vram_gb * DEFAULT_GPU_MEMORY_UTILIZATION

    if usable_prefill_vram_gb < (min_weights_fp8_gb + MIN_WORKSPACE_CACHE_GB):
        raise ValueError(
            f"Infeasible plan: Prefill tier ({prefill_tp}x {prefill_item.spec.device_name}, {prefill_vram_gb:.1f} GB total, "
            f"{usable_prefill_vram_gb:.1f} GB usable at {DEFAULT_GPU_MEMORY_UTILIZATION*100:.0f}% utilization) cannot fit "
            f"{model.model_name} (~{min_weights_fp8_gb:.1f} GB FP8 weights + {MIN_WORKSPACE_CACHE_GB:.1f} GB cache/workspace allowance)."
        )
    if usable_decode_vram_gb < (min_weights_fp8_gb + MIN_WORKSPACE_CACHE_GB):
        raise ValueError(
            f"Infeasible plan: Decode tier ({decode_tp}x {decode_item.spec.device_name}, {decode_vram_gb:.1f} GB total, "
            f"{usable_decode_vram_gb:.1f} GB usable at {DEFAULT_GPU_MEMORY_UTILIZATION*100:.0f}% utilization) cannot fit "
            f"{model.model_name} (~{min_weights_fp8_gb:.1f} GB FP8 weights + {MIN_WORKSPACE_CACHE_GB:.1f} GB cache/workspace allowance)."
        )

    if usable_prefill_vram_gb < (min_weights_fp16_gb + MIN_WORKSPACE_CACHE_GB) or usable_decode_vram_gb < (min_weights_fp16_gb + MIN_WORKSPACE_CACHE_GB):
        memory_status = "requires_fp8_weight_quantization"
    else:
        memory_status = "feasible_fp16"

    # Derive optimal chunk sizes independently for prefill and decode accelerators
    prefill_chunk_rec = recommend_chunk_size(
        prefill_item.spec,
        hidden_size=model.hidden_size,
        num_layers=model.num_layers,
        dtype="fp16",
    )
    decode_chunk_rec = recommend_chunk_size(
        decode_item.spec,
        hidden_size=model.hidden_size,
        num_layers=model.num_layers,
        dtype="fp16",
    )

    prefill_hourly_cost = prefill_item.count * prefill_item.cost_per_hour_usd
    decode_hourly_cost = decode_item.count * decode_item.cost_per_hour_usd
    total_cost = prefill_hourly_cost + decode_hourly_cost

    prefill_assignment = RoleAssignment(
        role="prefill",
        device_name=prefill_item.spec.device_name,
        num_gpus=prefill_item.count,
        tp_degree=prefill_tp,
        optimal_chunk_size_tokens=prefill_chunk_rec.recommended_chunk_size_tokens,
        hourly_cost_usd=round(prefill_hourly_cost, 2),
    )

    decode_assignment = RoleAssignment(
        role="decode",
        device_name=decode_item.spec.device_name,
        num_gpus=decode_item.count,
        tp_degree=decode_tp,
        optimal_chunk_size_tokens=decode_chunk_rec.recommended_chunk_size_tokens,
        hourly_cost_usd=round(decode_hourly_cost, 2),
    )

    quant_note = (
        " Note: Decode tier requires FP8 weight quantization to fit model weights."
        if memory_status == "requires_fp8_weight_quantization"
        else ""
    )

    rationale = (
        f"Assigned {prefill_item.count}x {prefill_item.spec.device_name} to Prefill (prefill_tp={prefill_tp}) "
        f"yielding {prefill_item.compute_efficiency_tflops_per_dollar:.1f} TFLOPS/$ for compute-heavy prompt encoding "
        f"(chunk size {prefill_chunk_rec.recommended_chunk_size_tokens} tokens). "
        f"Assigned {decode_item.count}x {decode_item.spec.device_name} to Decode (decode_tp={decode_tp}) "
        f"yielding {decode_item.bandwidth_efficiency_gb_s_per_dollar:.1f} GB/s/$ for memory-bound token generation "
        f"(chunk size {decode_chunk_rec.recommended_chunk_size_tokens} tokens).{quant_note}"
    )

    return ClusterPlacementPlan(
        cluster_name=cluster_name,
        model_name=model.model_name,
        prefill_assignment=prefill_assignment,
        decode_assignment=decode_assignment,
        total_cluster_cost_per_hour_usd=round(total_cost, 2),
        prefill_tp=prefill_tp,
        decode_tp=decode_tp,
        num_kv_heads=model.num_kv_heads,
        rationale=rationale,
        memory_status=memory_status,
    )
