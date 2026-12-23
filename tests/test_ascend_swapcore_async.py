"""Phase B background pipeline tests: B2-a background encode, B2-b predecode.

CPU-only (no NPU/CUDA). Requires the native AdaCode library
(ACT_CODEC_LIB_PATH or native/build/libact_codec.so).
"""

from __future__ import annotations

import threading
import time
import unittest
from typing import Any
from unittest import mock

import torch

from act_cpu_offload.ascend import (
    RefSlabArena,
    RefSwapCache,
    SwapCodecConfig,
    SwapCoreAdaCodeCodec,
    SwapState,
)
from act_cpu_offload.offload.device_backend import CpuRuntimeBackend
from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor


def _bf16_tensor(op: str, numel: int, *, seed: int = 1) -> torch.Tensor:
    raw = generate_synthetic_bf16_tensor(op, numel, seed=seed)
    return torch.frombuffer(bytearray(raw.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16)


def _codec(**kw: Any) -> SwapCoreAdaCodeCodec:
    base = dict(enabled=True, storage_mode="native_arena", codec_threads=1, min_tensor_bytes=4096)
    base.update(kw)
    return SwapCoreAdaCodeCodec(SwapCodecConfig(**base), torch_mod=torch)


def _settle(cache: RefSwapCache, handles: list[Any], timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        cache._poll_background_encodes()
        if all(not h.encode_pending for h in handles):
            return
        time.sleep(0.001)
    raise AssertionError("background encodes did not settle")


def _live(codec: SwapCoreAdaCodeCodec) -> tuple[int, int]:
    b = codec.stats()["bytes"]
    return int(b["live_allocated_bytes"]), int(b["live_metadata_bytes"])


class _OrderBackend(CpuRuntimeBackend):
    def __init__(self, order: list[str]) -> None:
        super().__init__(torch_mod=torch)
        self.order = order

    def host_synchronize_event(self, event: Any) -> None:
        self.order.append("host_sync")
        super().host_synchronize_event(event)


class TestSwitchesAndDefaults(unittest.TestCase):
    def test_defaults_keep_synchronous_path(self) -> None:
        cfg = SwapCodecConfig()
        self.assertFalse(cfg.async_encode)
        self.assertFalse(cfg.async_decode)
        self.assertEqual(cfg.predecode_lookahead, 2)
        cfg2 = SwapCodecConfig.from_dict({"async_encode": True, "async_decode": True, "predecode_lookahead": 1})
        self.assertTrue(cfg2.async_encode and cfg2.async_decode)
        self.assertEqual(cfg2.predecode_lookahead, 1)
        with self.assertRaises(ValueError):
            SwapCodecConfig(predecode_lookahead=9)
        # cpu_bytes has no background API: switches are ignored there.
        c = _codec(storage_mode="cpu_bytes", async_encode=True, async_decode=True)
        self.assertFalse(c.async_encode_enabled)
        self.assertFalse(c.async_decode_enabled)
        c.close()


class TestB2aBackgroundEncode(unittest.TestCase):
    def test_host_sync_precedes_background_submit(self) -> None:
        order: list[str] = []
        backend = _OrderBackend(order)
        arena = RefSlabArena(slab_size_mb=None, pin_memory=False, torch_mod=torch)
        codec = _codec(async_encode=True)
        cache = RefSwapCache(arena, capacity_mb=0.0, codec=codec, backend=backend)
        orig = codec.submit_encode_window

        def spy(*a: Any, **k: Any) -> Any:
            order.append("submit_encode")
            return orig(*a, **k)

        with mock.patch.object(codec, "submit_encode_window", side_effect=spy):
            h = cache.put(_bf16_tensor("qkv_proj", 8192, seed=3), site_key="sync_order")
        self.assertEqual(order[:2], ["host_sync", "submit_encode"])
        _settle(cache, [h])
        cache.step_end(0)
        cache.close()

    def test_background_encode_matches_sync_and_releases_pinned_after_completion(self) -> None:
        backend = CpuRuntimeBackend(torch_mod=torch)
        results = {}
        for name, kw in (("sync", {}), ("async", {"async_encode": True})):
            arena = RefSlabArena(slab_size_mb=None, pin_memory=False, torch_mod=torch)
            codec = _codec(**kw)
            cache = RefSwapCache(arena, capacity_mb=0.0, codec=codec, backend=backend)
            tensors = [_bf16_tensor("qkv_proj", 8192, seed=10 + i) for i in range(4)]
            hs = [cache.put(t.clone(), site_key=f"k{i}") for i, t in enumerate(tensors)]
            if name == "async":
                for h in hs:
                    # pinned source stays alive while encode is in flight or until published
                    self.assertTrue(h.encode_pending or h.compressed_block is not None)
                    if h.encode_pending:
                        self.assertIsNotNone(h.pinned_slot)
                        self.assertIsNone(h.compressed_block)
                _settle(cache, hs)
            outs = []
            for h, t in zip(hs, tensors):
                self.assertIsNotNone(h.compressed_block, name)
                self.assertIsNone(h.pinned_slot, name)
                outs.append(cache.pop(h))
            for o, t in zip(outs, tensors):
                self.assertTrue(torch.equal(o.view(torch.int16), t.view(torch.int16)))
            cache.step_end(0)
            self.assertEqual(codec.pending_job_count, 0)
            self.assertEqual(_live(codec), (0, 0))
            self.assertEqual(arena.stats()["active_used"] if "active_used" in arena.stats() else 0, 0)
            results[name] = codec.stats()["outcomes"]["compressed"]
            cache.close()
        self.assertEqual(results["sync"], results["async"])
        self.assertEqual(results["async"], 4)

    def test_early_pop_before_encode_finishes_uses_pinned_and_drops_late_block(self) -> None:
        backend = CpuRuntimeBackend(torch_mod=torch)
        arena = RefSlabArena(slab_size_mb=None, pin_memory=False, torch_mod=torch)
        codec = _codec(async_encode=True)
        cache = RefSwapCache(arena, capacity_mb=0.0, codec=codec, backend=backend)
        gate = threading.Event()
        store = codec._ensure_store()
        orig_wait = store.wait_encode

        def slow_wait(job_id: int) -> Any:
            gate.wait(10.0)
            return orig_wait(job_id)

        t = _bf16_tensor("qkv_proj", 16384, seed=21)
        with mock.patch.object(store, "wait_encode", side_effect=slow_wait):
            h = cache.put(t.clone(), site_key="early")
            # Force the "not finished" situation regardless of worker speed.
            if not h.encode_pending:
                self.skipTest("encode finished before pop; timing-dependent path not exercised")
            pinned_before = h.pinned_slot
            self.assertIsNotNone(pinned_before)
            with mock.patch.object(codec, "cancel_encode", wraps=codec.cancel_encode):
                # Pop while the encode result is withheld: must read pinned directly.
                out_holder: dict[str, Any] = {}

                def do_pop() -> None:
                    out_holder["out"] = cache.pop(h)

                th = threading.Thread(target=do_pop)
                th.start()
                time.sleep(0.05)
                gate.set()
                th.join(10.0)
            out = out_holder["out"]
        self.assertTrue(torch.equal(out.view(torch.int16), t.view(torch.int16)))
        self.assertEqual(h.state, SwapState.EMPTY)
        self.assertIsNone(h.compressed_block)
        self.assertIsNone(h.pinned_slot)
        self.assertEqual(codec.pending_job_count, 0)
        self.assertEqual(_live(codec), (0, 0))
        cache.step_end(0)
        self.assertEqual(_live(codec), (0, 0))
        cache.close()

    def test_step_end_drains_unconsumed_background_encodes(self) -> None:
        backend = CpuRuntimeBackend(torch_mod=torch)
        arena = RefSlabArena(slab_size_mb=None, pin_memory=False, torch_mod=torch)
        codec = _codec(async_encode=True)
        cache = RefSwapCache(arena, capacity_mb=0.0, codec=codec, backend=backend)
        hs = [cache.put(_bf16_tensor("qkv_proj", 8192, seed=30 + i), site_key=f"u{i}") for i in range(6)]
        cache.step_end(0)
        self.assertEqual(codec.pending_job_count, 0)
        for h in hs:
            self.assertEqual(h.state, SwapState.EMPTY)
            self.assertIsNone(h.pinned_slot)
            self.assertIsNone(h.compressed_block)
            self.assertIsNone(h._encode_ticket)
        self.assertEqual(_live(codec), (0, 0))
        self.assertEqual(int(arena.stats().get("active_slot_bytes", 0)), 0)
        native = codec.stats().get("native_arena") or {}
        if native:
            self.assertEqual(int(native.get("arena_current_live_span_bytes", 0)), 0)
        cache.close()

    def test_fallback_keeps_pinned_and_verify_roundtrip(self) -> None:
        backend = CpuRuntimeBackend(torch_mod=torch)
        for verify in (False, True):
            arena = RefSlabArena(slab_size_mb=None, pin_memory=False, torch_mod=torch)
            codec = _codec(async_encode=True, verify_roundtrip=verify)
            cache = RefSwapCache(arena, capacity_mb=0.0, codec=codec, backend=backend)
            small = _bf16_tensor("qkv_proj", 512, seed=41)  # below min_tensor_bytes -> fallback
            h = cache.put(small.clone(), site_key="small")
            self.assertFalse(h.encode_pending)
            self.assertIsNotNone(h.pinned_slot)
            self.assertIsNone(h.compressed_block)
            out = cache.pop(h)
            self.assertTrue(torch.equal(out.view(torch.int16), small.view(torch.int16)))
            big = _bf16_tensor("qkv_proj", 8192, seed=42)
            h2 = cache.put(big.clone(), site_key="big")
            _settle(cache, [h2])
            self.assertIsNotNone(h2.compressed_block)
            out2 = cache.pop(h2)
            self.assertTrue(torch.equal(out2.view(torch.int16), big.view(torch.int16)))
            if verify:
                self.assertGreaterEqual(codec.stats()["timing"]["verify_calls"], 1)
            cache.step_end(0)
            self.assertEqual(_live(codec), (0, 0))
            cache.close()

    def test_codec_lock_not_held_across_waits(self) -> None:
        codec = _codec(async_encode=True, async_decode=True)
        store = codec._ensure_store()
        violations: list[str] = []

        def guard(name: str, fn: Any) -> Any:
            def wrapped(*a: Any, **k: Any) -> Any:
                acquired = codec._lock.acquire(blocking=False)
                if acquired:
                    codec._lock.release()
                else:
                    violations.append(name)
                return fn(*a, **k)
            return wrapped

        w = _bf16_tensor("qkv_proj", 8192, seed=51).view(torch.uint8)
        with mock.patch.object(store, "wait_encode", side_effect=guard("wait_encode", store.wait_encode)), \
             mock.patch.object(store, "wait_decode", side_effect=guard("wait_decode", store.wait_decode)), \
             mock.patch.object(store, "decode_sync", side_effect=guard("decode_sync", store.decode_sync)), \
             mock.patch.object(store, "wait_next_encode", side_effect=guard("wait_next_encode", store.wait_next_encode)):
            tickets = [codec.submit_encode_window(w, orig_dtype=torch.bfloat16, site_key="lk")[0] for _ in range(3)]
            codec.poll_completed_encodes()
            blocks = []
            for tk in tickets:
                if tk is None:
                    continue
                _, b = codec.wait_encode_job(tk)
                if b is not None:
                    blocks.append(b)
            self.assertTrue(blocks)
            dst = torch.empty_like(w)
            dt = codec.submit_decode_window(blocks[0], dst)
            self.assertTrue(codec.wait_decode_job(dt))
            codec.decompress_into_window(blocks[0], torch.empty_like(w))
            for b in blocks:
                codec.release_block(b)
        self.assertEqual(violations, [])
        codec.close()


class TestB2bPredecode(unittest.TestCase):
    def _run_iteration(self, cache: RefSwapCache, tensors: list[torch.Tensor], order: list[int]) -> list[torch.Tensor]:
        hs = [cache.put(t.clone(), site_key=f"p{i}") for i, t in enumerate(tensors)]
        return [cache.pop(hs[i]) for i in order]

    def test_predecode_matches_sync_bytes_and_no_duplicate_submit(self) -> None:
        backend = CpuRuntimeBackend(torch_mod=torch)
        tensors = [_bf16_tensor("qkv_proj", 8192, seed=60 + i) for i in range(6)]
        order = [5, 3, 1, 4, 0, 2]
        outputs = {}
        for name, kw, prefetch in (
            ("sync", {}, True),
            ("b2b", {"async_decode": True, "predecode_lookahead": 2}, True),
            ("b2b_async_enc", {"async_decode": True, "async_encode": True}, True),
        ):
            arena = RefSlabArena(slab_size_mb=None, pin_memory=False, torch_mod=torch)
            codec = _codec(**kw)
            cache = RefSwapCache(arena, capacity_mb=0.0, enable_prefetch=prefetch, codec=codec, backend=backend)
            submitted_blocks: list[int] = []
            orig = codec.submit_decode_window

            def spy(block: Any, dst: Any, **k: Any) -> Any:
                submitted_blocks.append(id(block))
                self.assertFalse(k.get("free_slot_on_done", False))
                return orig(block, dst, **k)

            with mock.patch.object(codec, "submit_decode_window", side_effect=spy):
                self._run_iteration(cache, tensors, order)  # learning iteration
                cache.step_end(0)
                outs = self._run_iteration(cache, tensors, order)
                submitted = codec.stats()["async_pipeline"]["async_decode_submitted"]
                hits_before_end = submitted
                cache.step_end(1)
            outputs[name] = [o.clone() for o in outs]
            if name == "sync":
                self.assertEqual(submitted, 0)
            else:
                self.assertGreater(submitted, 0, name)
                self.assertEqual(len(submitted_blocks), len(set(submitted_blocks)), "duplicate predecode submit")
            self.assertEqual(codec.pending_job_count, 0)
            self.assertEqual(_live(codec), (0, 0))
            self.assertEqual(hits_before_end, submitted)
            cache.close()
        for name in ("b2b", "b2b_async_enc"):
            for a, b, t in zip(outputs["sync"], outputs[name], [tensors[i] for i in order]):
                self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)), name)
                self.assertTrue(torch.equal(b.view(torch.int16), t.view(torch.int16)), name)

    def test_predecode_keeps_block_for_replicated_zero_copy_evict(self) -> None:
        backend = CpuRuntimeBackend(torch_mod=torch)
        arena = RefSlabArena(slab_size_mb=None, pin_memory=False, torch_mod=torch)
        codec = _codec(async_decode=True)
        cache = RefSwapCache(arena, capacity_mb=0.0, codec=codec, backend=backend)
        t = _bf16_tensor("qkv_proj", 8192, seed=71)
        h = cache.put(t.clone(), site_key="rep")
        self.assertIsNotNone(h.compressed_block)
        self.assertTrue(h.start_predecode())
        self.assertFalse(h.start_predecode())  # marked: no second submit
        h.swap_in(wait=True)
        self.assertEqual(h.state, SwapState.REPLICATED)
        self.assertIsNotNone(h.compressed_block)
        self.assertFalse(h.compressed_block.released)
        h.evict_from_replicated()
        self.assertEqual(h.state, SwapState.DDR_ONLY)
        h.swap_in(wait=True)
        out = h.consume()
        self.assertTrue(torch.equal(out.view(torch.int16), t.view(torch.int16)))
        cache.step_end(0)
        self.assertEqual(_live(codec), (0, 0))
        cache.close()

    def test_clear_with_pending_predecode_leaves_nothing(self) -> None:
        backend = CpuRuntimeBackend(torch_mod=torch)
        arena = RefSlabArena(slab_size_mb=None, pin_memory=False, torch_mod=torch)
        codec = _codec(async_decode=True, async_encode=True)
        cache = RefSwapCache(arena, capacity_mb=0.0, enable_prefetch=True, codec=codec, backend=backend)
        hs = [cache.put(_bf16_tensor("qkv_proj", 8192, seed=80 + i), site_key=f"c{i}") for i in range(4)]
        _settle(cache, hs)
        for h in hs:
            h.start_predecode()
        cache.clear()
        self.assertEqual(codec.pending_job_count, 0)
        for h in hs:
            self.assertEqual(h.state, SwapState.EMPTY)
            self.assertIsNone(h.predecode_staging_slot)
            self.assertIsNone(h.compressed_block)
        self.assertEqual(_live(codec), (0, 0))
        self.assertEqual(int(arena.stats().get("active_slot_bytes", 0)), 0)
        cache.close()

    def test_failed_predecode_falls_back_to_sync_decode(self) -> None:
        backend = CpuRuntimeBackend(torch_mod=torch)
        arena = RefSlabArena(slab_size_mb=None, pin_memory=False, torch_mod=torch)
        codec = _codec(async_decode=True)
        cache = RefSwapCache(arena, capacity_mb=0.0, codec=codec, backend=backend)
        t = _bf16_tensor("qkv_proj", 8192, seed=91)
        h = cache.put(t.clone(), site_key="fail")
        self.assertTrue(h.start_predecode())
        with mock.patch.object(codec, "wait_decode_job", return_value=False):
            out = cache.pop(h)
        self.assertTrue(torch.equal(out.view(torch.int16), t.view(torch.int16)))
        self.assertEqual(h.predecode_miss_count, 1)
        cache.step_end(0)
        self.assertEqual(_live(codec), (0, 0))
        cache.close()


if __name__ == "__main__":
    unittest.main()
