"""Platform, policy, and telemetry dataclasses for WP4/WP5 simulation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PlatformConfig:
    """Hardware capacity and bandwidth parameters for a training node."""

    num_gpus: int = 8
    pcie_d2h_gbps: float = 48.0
    pcie_h2d_gbps: float = 48.0
    cpu_cores: int = 8
    enc_gbps_per_core: float = 2.5
    dec_gbps_per_core: float = 3.5
    dram_bw_gbps: float = 240.0
    staging_budget_bytes: int = 512 * 1024**2
    pool_metadata_ratio: float = 0.05


@dataclass(frozen=True)
class PolicyConfig:
    """Scheduling and memory-pool policy configuration."""

    name: str
    mode: str
    pool_type: str = "arena"
    min_cr: float = 1.15
    min_lifetime_ratio: float = 2.0
    score_threshold: float = 0.0
    prefetch_lead_ms: float = 2.0
    enable_dynamic_raw_fallback: bool = True


@dataclass(frozen=True)
class SimulationMetrics:
    """End-to-end simulation output metrics for a single policy run."""

    policy_name: str
    peak_dram_bytes: int
    peak_pool_bytes: int
    peak_staging_bytes: int
    peak_dram_reduction_pct: float
    dram_traffic_bytes: int
    traffic_amplification: float
    compressed_tensors: int
    raw_fallback_tensors: int
    deadline_miss_count: int
    deadline_miss_rate: float
    p99_deadline_miss_ms: float
    total_backward_stall_ms: float
    makespan_ms: float
    throughput_loss_pct: float
