"""WP0 analytical models for server DRAM savings, DRAM traffic amplification, and CPU feasibility."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ServerMemoryResult:
    total_dram_gb: float
    activation_share: float
    raw_act_gb: float
    other_mem_gb: float
    codec_cr: float
    compressed_payload_gb: float
    pool_overhead_gb: float
    staging_buffer_gb: float
    total_after_gb: float
    saved_gb: float
    total_reduction_pct: float
    activation_only_reduction_pct: float


@dataclass(frozen=True)
class DramTrafficResult:
    codec_cr: float
    raw_offload_d: float
    cpu_compress_d: float
    gpu_compress_d: float
    cpu_vs_raw_amplification: float


@dataclass(frozen=True)
class ThroughputFeasibilityResult:
    num_gpus: int
    offload_gbps_per_gpu: float
    total_offload_gbps: float
    codec_cr: float
    required_enc_cores: float
    required_dec_cores: float
    total_required_cores: float
    available_cores: int
    core_utilization: float
    core_feasible: bool
    steady_state_dram_bw_gbps: float
    available_dram_bw_gbps: float
    dram_bw_utilization: float
    dram_bw_feasible: bool


def evaluate_server_memory_savings(
    total_dram_gb: float,
    activation_share: float,
    codec_cr: float,
    staging_buffer_gb: float = 4.0,
    pool_overhead_ratio: float = 0.05,
) -> ServerMemoryResult:
    """Compute realistic server DRAM capacity savings accounting for staging and pool metadata."""
    if total_dram_gb <= 0:
        raise ValueError("total_dram_gb must be positive")
    if not (0.0 <= activation_share <= 1.0):
        raise ValueError("activation_share must lie in [0, 1]")
    if codec_cr <= 0:
        raise ValueError("codec_cr must be positive")

    raw_act_gb = total_dram_gb * activation_share
    other_mem_gb = total_dram_gb - raw_act_gb
    compressed_payload_gb = raw_act_gb / codec_cr
    pool_overhead_gb = compressed_payload_gb * pool_overhead_ratio
    act_after_gb = compressed_payload_gb + pool_overhead_gb + staging_buffer_gb
    total_after_gb = other_mem_gb + act_after_gb
    saved_gb = total_dram_gb - total_after_gb
    total_reduction_pct = (saved_gb / total_dram_gb) * 100.0
    act_only_reduction_pct = ((raw_act_gb - act_after_gb) / raw_act_gb * 100.0) if raw_act_gb > 0 else 0.0

    return ServerMemoryResult(
        total_dram_gb=total_dram_gb,
        activation_share=activation_share,
        raw_act_gb=raw_act_gb,
        other_mem_gb=other_mem_gb,
        codec_cr=codec_cr,
        compressed_payload_gb=compressed_payload_gb,
        pool_overhead_gb=pool_overhead_gb,
        staging_buffer_gb=staging_buffer_gb,
        total_after_gb=total_after_gb,
        saved_gb=saved_gb,
        total_reduction_pct=total_reduction_pct,
        activation_only_reduction_pct=act_only_reduction_pct,
    )


def required_codec_cr_for_target_reduction(
    raw_act_gb: float,
    target_act_reduction: float,
    staging_buffer_gb: float = 4.0,
    pool_overhead_ratio: float = 0.05,
) -> float:
    """Solve for minimum Codec CR required to achieve target fractional peak Activation DRAM reduction."""
    if raw_act_gb <= 0:
        raise ValueError("raw_act_gb must be positive")
    if not (0.0 < target_act_reduction < 1.0):
        raise ValueError("target_act_reduction must lie in (0, 1)")

    target_act_after_gb = raw_act_gb * (1.0 - target_act_reduction)
    payload_budget_gb = target_act_after_gb - staging_buffer_gb
    if payload_budget_gb <= 0:
        raise ValueError("Target memory budget is smaller than staging_buffer_gb")
    return (raw_act_gb * (1.0 + pool_overhead_ratio)) / payload_budget_gb


def evaluate_dram_traffic(codec_cr: float) -> DramTrafficResult:
    """Normalized CPU DRAM traffic per tensor size D: raw=2D, CPU=(4+2/r)D, GPU=(2/r)D."""
    if codec_cr <= 0:
        raise ValueError("codec_cr must be positive")
    raw_d = 2.0
    cpu_d = 4.0 + 2.0 / codec_cr
    gpu_d = 2.0 / codec_cr
    return DramTrafficResult(
        codec_cr=codec_cr,
        raw_offload_d=raw_d,
        cpu_compress_d=cpu_d,
        gpu_compress_d=gpu_d,
        cpu_vs_raw_amplification=cpu_d / raw_d,
    )


def evaluate_codec_throughput_feasibility(
    num_gpus: int,
    offload_gbps_per_gpu: float,
    codec_cr: float,
    enc_gbps_per_core: float,
    dec_gbps_per_core: float,
    available_cores: int,
    available_dram_bw_gbps: float,
) -> ThroughputFeasibilityResult:
    """Check whether CPU cores and DRAM bandwidth sustain N-GPU concurrent offload/reload."""
    if num_gpus <= 0 or available_cores <= 0 or available_dram_bw_gbps <= 0:
        raise ValueError("Resource counts and capacities must be positive")
    if enc_gbps_per_core <= 0 or dec_gbps_per_core <= 0 or codec_cr <= 0:
        raise ValueError("Per-core throughput and codec_cr must be positive")

    total_offload = num_gpus * offload_gbps_per_gpu
    req_enc = total_offload / enc_gbps_per_core
    req_dec = total_offload / dec_gbps_per_core
    total_req_cores = req_enc + req_dec
    core_util = total_req_cores / available_cores

    dram_traffic = evaluate_dram_traffic(codec_cr)
    steady_dram_bw = dram_traffic.cpu_compress_d * total_offload
    dram_util = steady_dram_bw / available_dram_bw_gbps

    return ThroughputFeasibilityResult(
        num_gpus=num_gpus,
        offload_gbps_per_gpu=offload_gbps_per_gpu,
        total_offload_gbps=total_offload,
        codec_cr=codec_cr,
        required_enc_cores=req_enc,
        required_dec_cores=req_dec,
        total_required_cores=total_req_cores,
        available_cores=available_cores,
        core_utilization=core_util,
        core_feasible=total_req_cores <= available_cores,
        steady_state_dram_bw_gbps=steady_dram_bw,
        available_dram_bw_gbps=available_dram_bw_gbps,
        dram_bw_utilization=dram_util,
        dram_bw_feasible=steady_dram_bw <= available_dram_bw_gbps,
    )
