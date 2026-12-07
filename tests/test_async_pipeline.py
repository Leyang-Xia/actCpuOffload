"""Tests for asynchronous offload lifecycle primitives."""

from __future__ import annotations

import threading
import unittest

from act_cpu_offload.offload.async_pipeline import (
    PRIORITY_DEMAND_DECODE,
    PRIORITY_ENCODE,
    PRIORITY_PREFETCH_DECODE,
    AsyncHandle,
    AsyncPipelineConfig,
    AsyncTelemetry,
    PrefetchScheduler,
    PriorityWorkerPool,
)


class TestPrefetchScheduler(unittest.TestCase):
    def test_scheduler_prefetches_reverse_neighbors_once(self) -> None:
        scheduler = PrefetchScheduler(prefetch_depth=2, size=5)
        calls: list[int] = []

        scheduler.request(4, calls.append)
        scheduler.request(4, calls.append)

        self.assertEqual(calls, [4, 3, 2])

    def test_scheduler_clamps_depth_at_available_neighbors(self) -> None:
        scheduler = PrefetchScheduler(prefetch_depth=8, size=3)
        calls: list[int] = []

        scheduler.request(1, calls.append)

        self.assertEqual(calls, [1, 0])

    def test_scheduler_dynamic_register_priority_and_reset(self) -> None:
        scheduler = PrefetchScheduler(prefetch_depth=1)
        handles = [scheduler.register() for _ in range(4)]
        self.assertEqual([h.index for h in handles], [0, 1, 2, 3])
        self.assertEqual(scheduler.size, 4)

        events: list[tuple[int, bool]] = []
        h3, was_sched_3 = scheduler.request_with_priority(3, lambda idx, is_demand: events.append((idx, is_demand)))
        self.assertIs(h3, handles[3])
        self.assertFalse(was_sched_3)
        self.assertEqual(events, [(3, True), (2, False)])

        events.clear()
        h2, was_sched_2 = scheduler.request_with_priority(2, lambda idx, is_demand: events.append((idx, is_demand)))
        self.assertIs(h2, handles[2])
        self.assertTrue(was_sched_2)
        self.assertEqual(events, [(1, False)])

        scheduler.reset()
        self.assertEqual(scheduler.size, 0)
        with self.assertRaises(IndexError):
            scheduler.handle(0)

    def test_scheduler_zero_prefetch_depth_only_schedules_demand(self) -> None:
        scheduler = PrefetchScheduler(prefetch_depth=0, size=3)
        calls: list[tuple[int, bool]] = []

        _, was_sched = scheduler.request_with_priority(2, lambda idx, is_demand: calls.append((idx, is_demand)))

        self.assertFalse(was_sched)
        self.assertEqual(calls, [(2, True)])


class TestAsyncHandle(unittest.TestCase):
    def test_handle_propagates_background_error(self) -> None:
        handle = AsyncHandle(index=0)
        error = RuntimeError("codec failed")

        handle.mark_error(error)

        self.assertTrue(handle.is_ready())
        with self.assertRaisesRegex(RuntimeError, "codec failed"):
            handle.wait()

    def test_handle_wait_returns_value_after_ready_and_clear_drops_ref(self) -> None:
        handle = AsyncHandle(index=2)
        self.assertFalse(handle.is_ready())
        handle.mark_ready("decoded")
        self.assertTrue(handle.is_ready())
        self.assertEqual(handle.wait(), "decoded")

        handle.clear_value()
        self.assertIsNone(handle.wait())

    def test_handle_rejects_duplicate_completion(self) -> None:
        handle = AsyncHandle(index=1)
        handle.mark_ready("first")

        with self.assertRaisesRegex(RuntimeError, "already completed"):
            handle.mark_error(RuntimeError("second"))


class TestAsyncTelemetry(unittest.TestCase):
    def test_telemetry_serializes_async_counters_and_hit_rate(self) -> None:
        empty = AsyncTelemetry(prefetch_depth=2)
        self.assertEqual(empty.prefetch_hit_rate, 0.0)

        telemetry = AsyncTelemetry(prefetch_depth=2)
        telemetry.prefetch_requests = 4
        telemetry.prefetch_hits = 3
        telemetry.prefetch_waits = 1
        telemetry.deadline_wait_s = 0.25
        telemetry.encode_bypassed_tensors = 2

        result = telemetry.as_dict()

        self.assertEqual(result["prefetch_depth"], 2)
        self.assertEqual(result["prefetch_requests"], 4)
        self.assertEqual(result["prefetch_hits"], 3)
        self.assertEqual(result["prefetch_waits"], 1)
        self.assertAlmostEqual(result["deadline_wait_s"], 0.25)
        self.assertEqual(result["encode_bypassed_tensors"], 2)
        self.assertAlmostEqual(result["prefetch_hit_rate"], 0.75)


class TestAsyncPipelineConfig(unittest.TestCase):
    def test_config_rejects_negative_prefetch_depth(self) -> None:
        with self.assertRaises(ValueError):
            AsyncPipelineConfig(prefetch_depth=-1)


class TestPriorityWorkerPool(unittest.TestCase):
    def test_priority_ordering_runs_demand_and_prefetch_before_encode(self) -> None:
        pool = PriorityWorkerPool(max_workers=1)
        gate_entered = threading.Event()
        gate_release = threading.Event()
        order: list[str] = []
        waits: list[float] = []

        def blocker() -> None:
            gate_entered.set()
            gate_release.wait(timeout=5.0)

        blocker_fut = pool.submit(PRIORITY_ENCODE, blocker)
        self.assertTrue(gate_entered.wait(timeout=5.0))

        f_enc = pool.submit(PRIORITY_ENCODE, lambda: order.append("encode"), on_start=waits.append)
        f_dem = pool.submit(PRIORITY_DEMAND_DECODE, lambda: order.append("demand_decode"), on_start=waits.append)
        f_pre = pool.submit(PRIORITY_PREFETCH_DECODE, lambda: order.append("prefetch_decode"), on_start=waits.append)

        gate_release.set()
        blocker_fut.result(timeout=5.0)
        f_enc.result(timeout=5.0)
        f_dem.result(timeout=5.0)
        f_pre.result(timeout=5.0)

        self.assertEqual(order, ["demand_decode", "prefetch_decode", "encode"])
        self.assertEqual(len(waits), 3)
        self.assertTrue(all(w >= 0.0 for w in waits))

        pool.shutdown(wait=True)
        pool.shutdown(wait=True)  # idempotent
        with self.assertRaises(RuntimeError):
            pool.submit(PRIORITY_ENCODE, lambda: None)

    def test_exception_propagates_from_future(self) -> None:
        pool = PriorityWorkerPool(max_workers=1)
        try:
            fut = pool.submit(PRIORITY_DEMAND_DECODE, lambda: 1 / 0)
            with self.assertRaises(ZeroDivisionError):
                fut.result(timeout=5.0)
            pool.wait_idle()
        finally:
            pool.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
