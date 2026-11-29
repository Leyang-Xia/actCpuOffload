"""Unit tests for WP3 size predictors and variable-size memory pools."""

import unittest

from act_cpu_offload.memory.pool import (
    FixedTensorPool,
    IndependentCompressedPool,
    LifoStackPool,
    SharedArenaPool,
)
from act_cpu_offload.memory.predictor import LastStepPredictor, QuantilePredictor
from act_cpu_offload.traces.synthetic import generate_lifecycle_trace


class TestMemoryPoolsAndPredictors(unittest.TestCase):
    def test_quantile_predictor_tracks_q99_and_overflow(self) -> None:
        pred = QuantilePredictor(window_size=10, quantile=0.90)
        key = (0, "rmsnorm")
        self.assertEqual(pred.predict(key, 1000), 1000)
        for sz in [600, 610, 620, 630, 640, 650, 660, 670, 680, 700]:
            pred.observe(key, sz, predicted_bytes=pred.predict(key, 1000))
        est = pred.predict(key, 1000)
        self.assertGreaterEqual(est, 680)
        res = pred.observe(key, 750, predicted_bytes=est)
        self.assertGreater(res["overflow_bytes"], 0)
        self.assertGreaterEqual(pred.overflow_events, 1)

        last = LastStepPredictor(margin=0.10)
        last.observe(key, 500, predicted_bytes=1000)
        self.assertEqual(last.predict(key, 1000), 550)

    def test_fixed_vs_arena_peak_memory_reduction(self) -> None:
        trace = generate_lifecycle_trace("1f1b", num_layers=6, num_microbatches=4, step_count=1, hidden_size=1024, seq_len=1024)
        fixed = FixedTensorPool()
        arena = SharedArenaPool(chunk_bytes=32 * 1024 * 1024, metadata_ratio=0.05)

        events: list[tuple[float, int, str, object]] = []
        for r in trace.records:
            events.append((r.t_offload_ms, 0, "alloc", r))
            events.append((r.t_free_ms, 1, "free", r))
        events.sort(key=lambda x: (x[0], x[1]))

        for _, _, kind, r in events:
            if kind == "alloc":
                fixed.allocate(r.tensor_id, r.raw_bytes, r.compressed_bytes)
                arena.allocate(r.tensor_id, r.raw_bytes, r.compressed_bytes)
            else:
                fixed.free(r.tensor_id)
                arena.free(r.tensor_id)

        fs = fixed.stats()
        ars = arena.stats()
        self.assertLess(ars.peak_committed_bytes, fs.peak_committed_bytes * 0.85)
        self.assertEqual(ars.current_payload_bytes, 0)

    def test_lifo_stack_reclaims_lifo_vs_retains_1f1b_tombstones(self) -> None:
        stack_lifo = LifoStackPool()
        stack_lifo.allocate("a", 1000, 600)
        stack_lifo.allocate("b", 1000, 600)
        stack_lifo.free("b")
        stack_lifo.free("a")
        self.assertEqual(stack_lifo.stats().current_committed_bytes, 0)

        stack_1f1b = LifoStackPool()
        stack_1f1b.allocate("a", 1000, 600)
        stack_1f1b.allocate("b", 1000, 600)
        # Non-LIFO free: freeing older 'a' leaves 'b' pinning stack top.
        stack_1f1b.free("a")
        st = stack_1f1b.stats()
        self.assertGreater(st.current_committed_bytes, 0)
        self.assertGreater(st.external_fragmentation_ratio, 0.4)

        ind = IndependentCompressedPool()
        ind.allocate("x", 8192, 5000, predicted_bytes=4096)
        self.assertEqual(ind.stats().overflow_count, 1)
        ind.free("x")
        self.assertEqual(ind.stats().current_committed_bytes, 0)


if __name__ == "__main__":
    unittest.main()
