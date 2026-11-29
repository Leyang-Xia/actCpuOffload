"""Unit tests for WP4/WP5 discrete-event activation offload simulator."""

import unittest

from act_cpu_offload.simulator.config import PlatformConfig, PolicyConfig
from act_cpu_offload.simulator.engine import run_policy_sweep, simulate_trace
from act_cpu_offload.traces.synthetic import generate_lifecycle_trace


class TestSimulator(unittest.TestCase):
    def test_raw_baseline_and_decode_priority_vs_fifo(self) -> None:
        trace = generate_lifecycle_trace(
            schedule_mode="1f1b",
            num_layers=8,
            num_microbatches=4,
            step_count=1,
            hidden_size=4096,
            seq_len=4096,
            seed=42,
        )
        # Realistic CPU budget with bounded staging and decode priority contention.
        platform = PlatformConfig(
            cpu_cores=12,
            enc_gbps_per_core=2.5,
            dec_gbps_per_core=3.5,
            dram_bw_gbps=240.0,
            staging_budget_bytes=512 * 1024**2,
        )
        results = run_policy_sweep(trace, platform)
        by_name = {r.policy_name: r for r in results}

        raw = by_name["raw_offload"]
        self.assertEqual(raw.deadline_miss_count, 0)
        self.assertAlmostEqual(raw.traffic_amplification, 1.0, places=5)

        fifo = by_name["always_compress_fifo"]
        prio = by_name["always_compress_decode_prio"]
        aware = by_name["score_deadline_aware"]

        self.assertGreater(prio.peak_dram_reduction_pct, 10.0)
        self.assertGreater(fifo.traffic_amplification, 2.0)
        self.assertLessEqual(prio.total_backward_stall_ms, fifo.total_backward_stall_ms + 1e-6)
        self.assertLessEqual(aware.total_backward_stall_ms, fifo.total_backward_stall_ms + 1e-6)

    def test_score_deadline_aware_falls_back_under_severe_core_scarcity(self) -> None:
        trace = generate_lifecycle_trace(
            schedule_mode="lifo",
            num_layers=6,
            num_microbatches=1,
            step_count=1,
            hidden_size=4096,
            seq_len=4096,
            seed=7,
        )
        tiny_cpu = PlatformConfig(cpu_cores=1, enc_gbps_per_core=0.4, dec_gbps_per_core=0.5)
        pol = PolicyConfig(name="aware", mode="score_deadline_aware", pool_type="arena", enable_dynamic_raw_fallback=True)
        res = simulate_trace(trace, tiny_cpu, pol)
        self.assertGreater(res.raw_fallback_tensors, 0)


if __name__ == "__main__":
    unittest.main()
