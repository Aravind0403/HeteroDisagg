"""Zero-Fork configuration generator and validator for vLLM."""

from typing import Dict, Any, List
from hetero_policy.schema import ClusterPlacementPlan


def generate_vllm_args(
    plan: ClusterPlacementPlan,
    role: str = "prefill",
    host: str = "0.0.0.0",
    port: int = 8000,
    kv_cache_dtype: str = "auto",
) -> List[str]:
    """
    Generate command-line arguments for launching a native vLLM instance
    customized for the target node's hardware role.

    Note: Emits per-role sizing flags only (not disaggregated KV-transfer connector
    flags such as --kv-transfer-config). Engine KV cache storage dtype (`kv_cache_dtype`)
    is kept independent of in-flight wire quantization and defaults to "auto".
    """
    if plan.memory_status == "requires_fp8_weight_quantization":
        raise ValueError(
            f"Cannot generate vLLM launch commands for {plan.model_name}: plan memory status is "
            f"'{plan.memory_status}'. Unquantized weights exceed usable GPU memory capacity, "
            f"and weight quantization or quantized checkpoint is unresolved. "
            f"HeteroDisagg refuses launch generation for unsupported or unresolved memory states."
        )
    if plan.memory_status != "feasible_fp16":
        raise ValueError(
            f"Cannot generate vLLM launch commands: memory status '{plan.memory_status}' is unsupported."
        )

    role_lower = role.lower()
    if role_lower == "prefill":
        assignment = plan.prefill_assignment
        tp = plan.prefill_tp
    elif role_lower == "decode":
        assignment = plan.decode_assignment
        tp = plan.decode_tp
    else:
        raise ValueError(f"Unknown role '{role}', choose 'prefill' or 'decode'.")

    args = [
        "vllm", "serve", plan.model_name,
        "--host", host,
        "--port", str(port),
        "--tensor-parallel-size", str(tp),
        "--max-num-batched-tokens", str(assignment.optimal_chunk_size_tokens),
        "--enable-chunked-prefill", "True",
        "--block-size", "16",
        "--gpu-memory-utilization", "0.90",
    ]

    # Only set engine KV cache storage dtype when explicitly requested;
    # asymmetric prefill_tp != decode_tp uses wire quantization, not engine storage dtype.
    if kv_cache_dtype != "auto":
        args.extend(["--kv-cache-dtype", kv_cache_dtype])

    return args


def generate_vllm_command(
    plan: ClusterPlacementPlan,
    role: str = "prefill",
    host: str = "0.0.0.0",
    port: int = 8000,
    kv_cache_dtype: str = "auto",
) -> str:
    """Format vLLM launch arguments as a runnable bash command string."""
    args = generate_vllm_args(plan, role=role, host=host, port=port, kv_cache_dtype=kv_cache_dtype)
    return " ".join(args)


def generate_vllm_config_dict(
    plan: ClusterPlacementPlan,
    role: str = "prefill",
    kv_cache_dtype: str = "auto",
) -> Dict[str, Any]:
    """Generate a structured JSON configuration dict for vLLM."""
    if plan.memory_status == "requires_fp8_weight_quantization":
        raise ValueError(
            f"Cannot generate vLLM config for {plan.model_name}: plan memory status is "
            f"'{plan.memory_status}'. Unquantized weights exceed usable GPU memory capacity, "
            f"and weight quantization or quantized checkpoint is unresolved. "
            f"HeteroDisagg refuses launch generation for unsupported or unresolved memory states."
        )
    if plan.memory_status != "feasible_fp16":
        raise ValueError(
            f"Cannot generate vLLM config: memory status '{plan.memory_status}' is unsupported."
        )

    role_lower = role.lower()
    assignment = plan.prefill_assignment if role_lower == "prefill" else plan.decode_assignment
    tp = plan.prefill_tp if role_lower == "prefill" else plan.decode_tp

    return {
        "model": plan.model_name,
        "tensor_parallel_size": tp,
        "max_num_batched_tokens": assignment.optimal_chunk_size_tokens,
        "enable_chunked_prefill": True,
        "block_size": 16,
        "gpu_memory_utilization": 0.90,
        "kv_cache_dtype": kv_cache_dtype,
        "role": role_lower,
        "device_name": assignment.device_name,
    }
