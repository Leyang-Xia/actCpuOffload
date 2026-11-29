"""WP4/WP5 discrete-event simulator for compression-aware async activation offload."""

from .config import PlatformConfig, PolicyConfig, SimulationMetrics
from .engine import compute_compression_score, run_policy_sweep, simulate_trace

__all__ = [
    "PlatformConfig",
    "PolicyConfig",
    "SimulationMetrics",
    "compute_compression_score",
    "run_policy_sweep",
    "simulate_trace",
]
