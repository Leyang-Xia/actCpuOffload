"""Tests for the CUDA offload harness (sync, async mocked, and CUDA-gated)."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import threading
import unittest
from typing import Any

from act_cpu_offload.offload import (
    AsyncCudaAdaCodeOffload,
    AsyncOffloadStats,
    CudaAdaCodeOffload,
    OffloadStats,
)


class TestCudaOffloadSupport(unittest.TestCase):
    def test_stats_ratio_excludes_nothing_but_uses_stored_bytes(self) -> None:
        stats = OffloadStats(raw_bytes=200, compressed_bytes=125, header_bytes=20, payload_bytes=105)
        self.assertEqual(stats.compression_ratio, 1.6)
        payload = stats.as_dict()
        self.assertEqual(payload["compression_ratio"], 1.6)
        self.assertEqual(payload["header_bytes"], 20)
        self.assertEqual(payload["payload_bytes"], 105)
        self.assertEqual(payload["nbits_counts"], {})

    def test_mode_validation_happens_without_torch(self) -> None:
        with self.assertRaises(ValueError):
            CudaAdaCodeOffload(object(), mode="invalid")
        offload = CudaAdaCodeOffload(object(), mode="resident")
        self.assertEqual(offload.mode, "resident")

    def test_host_peak_tracks_residency_not_cumulative_traffic(self) -> None:
        offload = CudaAdaCodeOffload(object(), mode="adacode")
        offload._live_pinned = 1000
        offload._live_compressed = 400
        offload._note_host()
        offload._live_pinned = 64
        offload._note_host()
        offload._live_pinned = 0
        offload._live_compressed = 0
        offload._note_host()
        self.assertEqual(offload.stats.peak_pinned_bytes, 1000)
        self.assertEqual(offload.stats.peak_compressed_bytes, 400)
        self.assertEqual(offload.stats.peak_host_bytes, 1400)
        self.assertEqual(offload.stats.gpu_to_cpu_bytes, 0)

    def test_reset_refuses_live_host_buffers(self) -> None:
        offload = CudaAdaCodeOffload(object(), mode="raw")
        offload._live_pinned = 8
        with self.assertRaises(RuntimeError):
            offload.reset_measurements()
        offload._live_pinned = 0
        offload.stats.packed_tensors = 3
        offload.reset_measurements()
        self.assertEqual(offload.stats.packed_tensors, 0)


class TestNativeAdaCode(unittest.TestCase):
    def test_cpp_codec_roundtrip_matches_values(self) -> None:
        from act_cpu_offload.codecs.adacode import AdaCodeCodec
        from act_cpu_offload.codecs.native_adacode import NativeAdaCodeCodec
        from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

        try:
            native = NativeAdaCodeCodec(selector="contiguous_opt")
        except OSError:
            self.skipTest("C++ AdaCode library is not built")
        python = AdaCodeCodec(selector="contiguous_opt")
        values = generate_synthetic_bf16_tensor("qkv_proj", 8192, seed=7)
        block = native.encode(values)
        self.assertEqual(native.decode(block), values)
        self.assertGreater(block.compression_ratio, 1.2)
        self.assertEqual(block.raw_fallback, python.encode(values).raw_fallback)
        self.assertIn(native.simd_backend, {"ARM64-NEON", "x86-AVX2", "x86-SSSE3", "Scalar"})

    def test_cpp_codec_zero_copy_ptr_roundtrip_and_multithreaded(self) -> None:
        import concurrent.futures
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from act_cpu_offload.codecs.native_adacode import NativeAdaCodeCodec
        from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

        try:
            native = NativeAdaCodeCodec(selector="contiguous_opt", threads=2)
        except OSError:
            self.skipTest("C++ AdaCode library is not built")

        values = generate_synthetic_bf16_tensor("qkv_proj", 8192, seed=19)
        src = torch.frombuffer(bytearray(values.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16)
        block_ptr = native.encode_from_ptr(src.data_ptr(), src.numel())
        block_arr = native.encode(values)
        self.assertEqual(block_ptr.payload, block_arr.payload)

        dst = torch.empty_like(src)
        got = native.decode_into_ptr(block_ptr, dst.data_ptr(), dst.numel())
        self.assertEqual(got, src.numel())
        self.assertTrue(torch.equal(dst.view(torch.uint16), src.view(torch.uint16)))

        def worker(worker_seed: int) -> None:
            for step in range(8):
                vec = generate_synthetic_bf16_tensor("swiglu", 8192, seed=worker_seed * 31 + step)
                t_in = torch.frombuffer(bytearray(vec.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16)
                t_out = torch.empty_like(t_in)
                blk = native.encode_from_ptr(t_in.data_ptr(), t_in.numel())
                native.decode_into_ptr(blk, t_out.data_ptr(), t_out.numel())
                if not torch.equal(t_out.view(torch.uint16), t_in.view(torch.uint16)):
                    raise AssertionError(f"mismatch for seed={worker_seed}, step={step}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, idx) for idx in range(4)]
            for fut in futures:
                fut.result()


class TestCudaOffloadRoundtrip(unittest.TestCase):
    def test_adacode_matches_raw_and_keeps_header_out_of_d2h(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")

        torch.manual_seed(2026)
        device = torch.device("cuda")

        class Net(torch.nn.Module):
            def __init__(self, linear_cls: Any) -> None:
                super().__init__()
                self.lin = linear_cls(32, 32, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.silu(self.lin(x)).sum()

        from scripts.run_cuda_adacode_offload import BF16EmulatedLinear, _probe_bf16_linear

        linear_cls = torch.nn.Linear if _probe_bf16_linear(torch, device) else BF16EmulatedLinear

        def once(mode: str) -> tuple[float, OffloadStats]:
            torch.manual_seed(2026)
            model = Net(linear_cls).to(device=device, dtype=torch.bfloat16)
            opt = torch.optim.SGD(model.parameters(), lr=1e-3)
            x = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
            with CudaAdaCodeOffload(model, mode=mode, min_elements=1, pin_memory=True) as hook:
                opt.zero_grad(set_to_none=True)
                loss = model(x)
                loss.backward()
                opt.step()
                torch.cuda.synchronize(device)
                value = float(loss.detach().float().cpu())
                stats = hook.stats
            self.assertEqual(stats.packed_tensors, stats.unpacked_tensors)
            return value, stats

        raw_loss, raw = once("raw")
        ada_loss, ada = once("adacode")
        self.assertEqual(raw_loss, ada_loss)
        self.assertEqual(raw.header_bytes, 0)
        self.assertGreater(ada.header_bytes, 0)
        self.assertEqual(ada.compressed_bytes, ada.header_bytes + ada.payload_bytes)
        self.assertEqual(raw.gpu_to_cpu_bytes, raw.raw_bytes)
        self.assertEqual(ada.gpu_to_cpu_bytes, ada.raw_bytes)
        self.assertLess(ada.header_bytes, ada.gpu_to_cpu_bytes)
        self.assertGreater(ada.peak_host_bytes, 0)
        self.assertLessEqual(ada.peak_host_bytes, raw.peak_host_bytes)
        self.assertEqual(raw.cpu_to_gpu_bytes, raw.gpu_to_cpu_bytes)


class _FakeEvent:
    def __init__(self, *, completed: bool = False) -> None:
        self.completed = completed
        self.recorded_on: Any = None
        self.elapsed_s_value = 0.00025
        self.done = threading.Event()
        if completed:
            self.done.set()

    def complete(self) -> None:
        self.completed = True
        self.done.set()


class _FakeStream:
    def __init__(self, name: str) -> None:
        self.name = name
        self.waited_streams: list[Any] = []
        self.waited_events: list[_FakeEvent] = []


class _FakeCudaBackend:
    """In-process fake CUDA backend backed by CPU PyTorch tensors for non-CUDA hosts."""

    def __init__(self, *, allow_h2d_complete: bool = True) -> None:
        import torch

        self.torch = torch
        self.allow_h2d_complete = allow_h2d_complete
        self.compute_stream = _FakeStream("compute")
        self.created_streams: list[_FakeStream] = []
        self.events: list[_FakeEvent] = []
        self.record_stream_calls: list[tuple[int, str]] = []
        self._lock = threading.Lock()

    def require_cuda(self) -> None:
        return None

    def is_cuda_tensor(self, tensor: Any) -> bool:
        return isinstance(tensor, self.torch.Tensor)

    def is_bf16(self, tensor: Any) -> bool:
        return tensor.dtype == self.torch.bfloat16

    def current_stream(self, device: Any) -> _FakeStream:
        del device
        return self.compute_stream

    def create_stream(self, device: Any) -> _FakeStream:
        stream = _FakeStream(f"stream-{len(self.created_streams)}-{device}")
        self.created_streams.append(stream)
        return stream

    def create_event(self) -> _FakeEvent:
        ev = _FakeEvent(completed=False)
        with self._lock:
            self.events.append(ev)
        return ev

    @contextlib.contextmanager
    def device_context(self, device: Any) -> Any:
        del device
        yield

    @contextlib.contextmanager
    def stream_context(self, stream: _FakeStream) -> Any:
        del stream
        yield

    def empty_pinned(self, shape: tuple[int, ...], dtype: Any, pin_memory: bool) -> Any:
        del pin_memory
        return self.torch.empty(shape, dtype=dtype, device="cpu")

    def empty_device(self, shape: tuple[int, ...], dtype: Any, device: Any) -> Any:
        del device
        return self.torch.empty(shape, dtype=dtype, device="cpu")

    def copy_async(self, dst: Any, src: Any) -> None:
        dst.copy_(src)

    def record_stream(self, tensor: Any, stream: _FakeStream) -> None:
        self.record_stream_calls.append((int(tensor.untyped_storage().data_ptr()), stream.name))

    def wait_stream(self, dst_stream: _FakeStream, src_stream: _FakeStream) -> None:
        dst_stream.waited_streams.append(src_stream)

    def wait_event(self, stream: _FakeStream, event: _FakeEvent) -> None:
        stream.waited_events.append(event)

    def record_event(self, event: _FakeEvent, stream: _FakeStream) -> None:
        event.recorded_on = stream
        is_h2d = stream.name.startswith("stream-") and len(self.created_streams) >= 2 and stream is self.created_streams[1]
        if not is_h2d or self.allow_h2d_complete:
            event.complete()

    def event_query(self, event: _FakeEvent) -> bool:
        return event.completed

    def event_synchronize(self, event: _FakeEvent) -> None:
        if not event.completed:
            event.complete()

    def event_elapsed_s(self, start_event: _FakeEvent, end_event: _FakeEvent) -> float:
        del start_event, end_event
        return 0.00025

    def stream_synchronize(self, stream: _FakeStream) -> None:
        del stream
        self.complete_all_events()

    def complete_all_events(self) -> None:
        with self._lock:
            for ev in self.events:
                ev.complete()

    def saved_tensors_hooks(self, pack: Any, unpack: Any) -> Any:
        return self.torch.autograd.graph.saved_tensors_hooks(pack, unpack)


class TestAsyncCudaOffloadMocked(unittest.TestCase):
    def _require_torch_and_codec(self) -> tuple[Any, Any]:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from act_cpu_offload.codecs.native_adacode import NativeAdaCodeCodec

        try:
            codec = NativeAdaCodeCodec(selector="contiguous_opt", threads=1)
        except OSError:
            self.skipTest("C++ AdaCode library is not built")
        return torch, codec

    def test_async_raw_and_adacode_bit_exact_roundtrip(self) -> None:
        torch, codec = self._require_torch_and_codec()
        from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

        class DummyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))

        model = DummyModel()
        tensors = []
        for idx, op in enumerate(("rmsnorm", "qkv_proj", "mlp_up", "swiglu")):
            vec = generate_synthetic_bf16_tensor(op, 4096, seed=100 + idx)
            t = torch.frombuffer(bytearray(vec.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16).reshape(64, 64)
            tensors.append(t)

        for mode in ("async_raw", "async_adacode"):
            backend = _FakeCudaBackend()
            with AsyncCudaAdaCodeOffload(
                model,
                mode=mode,
                prefetch_depth=2,
                max_workers=2,
                bypass_unstarted_encode=False,
                _backend=backend,
                _codec=codec if mode == "async_adacode" else None,
            ) as offloader:
                packed = [offloader._pack(t) for t in tensors]
                restored = [offloader._unpack(p) for p in reversed(packed)]
                restored.reverse()

            for orig, got in zip(tensors, restored):
                self.assertTrue(torch.equal(orig.view(torch.uint16), got.view(torch.uint16)))
            stats = offloader.stats
            self.assertEqual(stats.packed_tensors, len(tensors))
            self.assertEqual(stats.unpacked_tensors, len(tensors))
            self.assertEqual(stats.gpu_to_cpu_bytes, stats.raw_bytes)
            self.assertEqual(stats.cpu_to_gpu_bytes, stats.raw_bytes)
            self.assertEqual(stats.prefetch_requests, len(tensors))
            if mode == "async_adacode":
                self.assertGreater(stats.header_bytes, 0)
                self.assertEqual(stats.compressed_bytes, stats.header_bytes + stats.payload_bytes)
                self.assertGreater(stats.adacode_tensors, 0)
            else:
                self.assertEqual(stats.header_bytes, 0)

    def test_reverse_prefetch_hits_vs_zero_depth(self) -> None:
        torch, codec = self._require_torch_and_codec()
        from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

        model = torch.nn.Module()
        tensors = [
            torch.frombuffer(
                bytearray(generate_synthetic_bf16_tensor("qkv_proj", 4096, seed=50 + idx).tobytes()),
                dtype=torch.uint16,
            )
            .clone()
            .view(torch.bfloat16)
            for idx in range(6)
        ]

        # depth=2: first unpack schedules [5, 4, 3]; after background decode completes, 4 and 3 hit.
        with AsyncCudaAdaCodeOffload(
            model,
            mode="async_adacode",
            prefetch_depth=2,
            max_workers=2,
            bypass_unstarted_encode=False,
            _backend=_FakeCudaBackend(),
            _codec=codec,
        ) as offloader:
            packed = [offloader._pack(t) for t in tensors]
            offloader._pool.wait_idle()
            first = offloader._unpack(packed[5])
            self.assertTrue(torch.equal(first.view(torch.uint16), tensors[5].view(torch.uint16)))
            offloader._pool.wait_idle()
            for idx in range(4, -1, -1):
                got = offloader._unpack(packed[idx])
                self.assertTrue(torch.equal(got.view(torch.uint16), tensors[idx].view(torch.uint16)))
                offloader._pool.wait_idle()
            self.assertGreater(offloader.stats.prefetch_hits, 0)
            self.assertGreater(offloader.stats.prefetch_hit_rate, 0.5)

        # depth=0: every unpack is on-demand, zero prefetch hits.
        with AsyncCudaAdaCodeOffload(
            model,
            mode="async_adacode",
            prefetch_depth=0,
            max_workers=2,
            bypass_unstarted_encode=False,
            _backend=_FakeCudaBackend(),
            _codec=codec,
        ) as no_prefetch:
            packed = [no_prefetch._pack(t) for t in tensors]
            for idx in range(5, -1, -1):
                no_prefetch._unpack(packed[idx])
            self.assertEqual(no_prefetch.stats.prefetch_hits, 0)
            self.assertEqual(no_prefetch.stats.prefetch_waits, 6)

    def test_out_of_order_unpack_waits_and_returns_exact_tensors(self) -> None:
        torch, codec = self._require_torch_and_codec()
        model = torch.nn.Module()
        tensors = [torch.randn(512, dtype=torch.bfloat16) for _ in range(4)]

        with AsyncCudaAdaCodeOffload(
            model,
            mode="async_adacode",
            prefetch_depth=1,
            max_workers=2,
            bypass_unstarted_encode=False,
            _backend=_FakeCudaBackend(),
            _codec=codec,
        ) as offloader:
            packed = [offloader._pack(t) for t in tensors]
            order = [0, 3, 1, 2]
            for idx in order:
                got = offloader._unpack(packed[idx])
                self.assertTrue(torch.equal(got.view(torch.uint16), tensors[idx].view(torch.uint16)))

    def test_unsupported_dtype_small_tensor_and_incompressible_fallback(self) -> None:
        torch, codec = self._require_torch_and_codec()
        from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

        model = torch.nn.Module()
        fp32_t = torch.randn(512, dtype=torch.float32)
        small_bf16 = torch.randn(16, dtype=torch.bfloat16)
        noise_u16 = generate_synthetic_bf16_tensor("incompressible_noise", 4096, seed=99)
        noise_bf16 = torch.frombuffer(bytearray(noise_u16.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16)

        with AsyncCudaAdaCodeOffload(
            model,
            mode="async_adacode",
            min_elements=256,
            prefetch_depth=2,
            bypass_unstarted_encode=False,
            _backend=_FakeCudaBackend(),
            _codec=codec,
        ) as offloader:
            inputs = [fp32_t, small_bf16, noise_bf16]
            packed = [offloader._pack(t) for t in inputs]
            offloader._pool.wait_idle()
            for orig, pkg in reversed(list(zip(inputs, packed))):
                got = offloader._unpack(pkg)
                self.assertEqual(got.dtype, orig.dtype)
                if orig.dtype == torch.bfloat16:
                    self.assertTrue(torch.equal(got.view(torch.uint16), orig.view(torch.uint16)))
                else:
                    self.assertTrue(torch.equal(got, orig))

            self.assertEqual(offloader.stats.raw_tensors, 2)
            self.assertEqual(offloader.stats.adacode_tensors, 1)
            self.assertEqual(offloader.stats.raw_fallback_tensors, 1)

    def test_record_stream_and_deferred_h2d_staging_release(self) -> None:
        torch, _ = self._require_torch_and_codec()
        model = torch.nn.Module()
        backend = _FakeCudaBackend(allow_h2d_complete=False)
        t = torch.randn(512, dtype=torch.bfloat16)

        with AsyncCudaAdaCodeOffload(
            model,
            mode="async_raw",
            prefetch_depth=1,
            _backend=backend,
        ) as offloader:
            packed = offloader._pack(t)
            restored = offloader._unpack(packed)
            self.assertTrue(torch.equal(restored.view(torch.uint16), t.view(torch.uint16)))
            # H2D event has not completed yet -> staging buffer must stay alive in _live_pinned.
            self.assertGreater(offloader._live_pinned, 0)
            stream_names = [name for _, name in backend.record_stream_calls]
            self.assertTrue(any(name.startswith("stream-") for name in stream_names))
            self.assertIn("compute", stream_names)

            backend.complete_all_events()
            offloader._reap_completed_h2d(wait=False)
            self.assertEqual(offloader._live_pinned, 0)

    def test_worker_encode_and_decode_errors_propagate_and_exit_cleans_up(self) -> None:
        torch, _ = self._require_torch_and_codec()
        model = torch.nn.Module()
        t = torch.randn(512, dtype=torch.bfloat16)

        class FailEncodeCodec:
            def encode(self, values: Any) -> Any:
                del values
                raise RuntimeError("boom encode")

        with self.assertRaisesRegex(RuntimeError, "boom encode"):
            with AsyncCudaAdaCodeOffload(
                model,
                mode="async_adacode",
                bypass_unstarted_encode=False,
                _backend=_FakeCudaBackend(),
                _codec=FailEncodeCodec(),
            ) as offloader:
                pkg = offloader._pack(t)
                offloader._unpack(pkg)

        self.assertEqual(offloader._live_pinned, 0)
        self.assertEqual(offloader._live_compressed, 0)

        class FailDecodeCodec:
            def encode(self, values: Any) -> Any:
                from act_cpu_offload.codecs.base import EncodedBlock

                del values
                return EncodedBlock(codec_name="mock", payload=b"\x00" * 32, raw_bytes=1024, num_elements=512)

            def decode(self, block: Any) -> Any:
                del block
                raise ValueError("boom decode")

        with self.assertRaisesRegex(ValueError, "boom decode"):
            with AsyncCudaAdaCodeOffload(
                model,
                mode="async_adacode",
                bypass_unstarted_encode=False,
                _backend=_FakeCudaBackend(),
                _codec=FailDecodeCodec(),
            ) as offloader:
                pkg = offloader._pack(t)
                offloader._unpack(pkg)

        self.assertEqual(offloader._live_pinned, 0)
        self.assertEqual(offloader._live_compressed, 0)

    def test_multi_step_reset_measurements_and_live_guard(self) -> None:
        torch, codec = self._require_torch_and_codec()
        model = torch.nn.Module()
        t = torch.randn(512, dtype=torch.bfloat16)

        with AsyncCudaAdaCodeOffload(
            model,
            mode="async_adacode",
            prefetch_depth=1,
            bypass_unstarted_encode=False,
            _backend=_FakeCudaBackend(),
            _codec=codec,
        ) as offloader:
            pkg = offloader._pack(t)
            with self.assertRaises(RuntimeError):
                offloader.reset_measurements()
            offloader._unpack(pkg)
            offloader.reset_measurements()
            self.assertEqual(offloader.stats.packed_tensors, 0)
            self.assertEqual(offloader.stats.prefetch_requests, 0)

    def test_deadlock_freedom_and_bypass_under_rapid_pack_and_reverse_unpack(self) -> None:
        torch, codec = self._require_torch_and_codec()
        model = torch.nn.Module()
        tensors = [torch.randn(512, dtype=torch.bfloat16) for _ in range(24)]

        for workers in (1, 2):
            for bypass in (True, False):
                with AsyncCudaAdaCodeOffload(
                    model,
                    mode="async_adacode",
                    prefetch_depth=2,
                    max_workers=workers,
                    bypass_unstarted_encode=bypass,
                    _backend=_FakeCudaBackend(),
                    _codec=codec,
                ) as offloader:
                    packed = [offloader._pack(t) for t in tensors]
                    for orig, pkg in reversed(list(zip(tensors, packed))):
                        got = offloader._unpack(pkg)
                        self.assertTrue(torch.equal(got.view(torch.uint16), orig.view(torch.uint16)))
                self.assertEqual(offloader._live_pinned, 0)
                self.assertEqual(offloader._live_compressed, 0)


class TestAsyncCudaOffload(unittest.TestCase):
    def test_async_raw_and_adacode_match_resident_and_sync_losses(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")

        device = torch.device("cuda")

        class DeepNet(torch.nn.Module):
            def __init__(self, linear_cls: Any) -> None:
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [linear_cls(64, 64, bias=False) for _ in range(4)]
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.layers:
                    x = torch.nn.functional.silu(layer(x))
                return x.float().sum()

        from scripts.run_cuda_adacode_offload import BF16EmulatedLinear, _probe_bf16_linear

        linear_cls = torch.nn.Linear if _probe_bf16_linear(torch, device) else BF16EmulatedLinear

        def run_mode(mode: str) -> tuple[float, Any]:
            torch.manual_seed(2026)
            model = DeepNet(linear_cls).to(device=device, dtype=torch.bfloat16)
            opt = torch.optim.SGD(model.parameters(), lr=1e-3)
            x = torch.randn(8, 64, device=device, dtype=torch.bfloat16)
            if mode in ("resident", "raw", "adacode"):
                ctx = CudaAdaCodeOffload(model, mode=mode, min_elements=1, pin_memory=True)
            else:
                ctx = AsyncCudaAdaCodeOffload(
                    model,
                    mode=mode,
                    min_elements=1,
                    pin_memory=True,
                    prefetch_depth=2,
                    bypass_unstarted_encode=False,
                )
            with ctx as hook:
                opt.zero_grad(set_to_none=True)
                loss = model(x)
                loss.backward()
                opt.step()
                torch.cuda.synchronize(device)
                value = float(loss.detach().float().cpu())
                stats = hook.stats
            return value, stats

        res_loss, _ = run_mode("resident")
        raw_loss, _ = run_mode("raw")
        araw_loss, araw_stats = run_mode("async_raw")
        aada_loss, aada_stats = run_mode("async_adacode")

        self.assertEqual(res_loss, raw_loss)
        self.assertEqual(raw_loss, araw_loss)
        self.assertEqual(raw_loss, aada_loss)
        self.assertEqual(araw_stats.packed_tensors, araw_stats.unpacked_tensors)
        self.assertEqual(aada_stats.packed_tensors, aada_stats.unpacked_tensors)
        self.assertEqual(araw_stats.cpu_to_gpu_bytes, araw_stats.gpu_to_cpu_bytes)
        self.assertEqual(aada_stats.cpu_to_gpu_bytes, aada_stats.gpu_to_cpu_bytes)
        self.assertGreater(aada_stats.header_bytes, 0)
        self.assertGreater(aada_stats.prefetch_requests, 0)
        self.assertIsInstance(aada_stats, AsyncOffloadStats)


class TestCudaBenchmarkSchema(unittest.TestCase):
    def _synthetic_case(
        self,
        mode: str,
        *,
        step_ms: float,
        gpu_mib: float,
        pinned_mib: float,
        compressed_mib: float,
        header_bytes: int,
        hit_rate: float = 0.0,
        deadline_ms: float = 0.0,
    ) -> dict[str, Any]:
        host_bytes = int((pinned_mib + compressed_mib) * 2**20)
        raw_bytes = 100 * 2**20
        stored_bytes = int(raw_bytes / 1.35) if "adacode" in mode else raw_bytes
        return {
            "mode": mode,
            "device": "cuda",
            "gpu_name": "Tesla T4",
            "config": {
                "steps": 5,
                "warmup": 2,
                "batch_size": 4,
                "seq_len": 256,
                "hidden_size": 768,
                "layers": 6,
                "vocab_size": 4096,
                "selector": "contiguous_opt",
                "min_elements": 256,
                "pin_memory": True,
                "prefetch_depth": 2 if "async" in mode else 0,
            },
            "training": {
                "loss_start": 9.5,
                "loss_end": 9.25,
                "step_time_mean_s": step_ms / 1000.0,
                "step_time_p50_s": step_ms / 1000.0,
                "step_time_p95_s": (step_ms * 1.1) / 1000.0,
                "step_times_s": [step_ms / 1000.0],
                "peak_gpu_allocated_bytes": int(gpu_mib * 2**20),
                "peak_gpu_allocated_gib": gpu_mib / 1024.0,
            },
            "offload": {
                "packed_tensors": 0 if mode == "resident" else 180,
                "unpacked_tensors": 0 if mode == "resident" else 180,
                "raw_tensors": 180 if "raw" in mode else 51,
                "adacode_tensors": 129 if "adacode" in mode else 0,
                "raw_fallback_tensors": 0,
                "raw_bytes": 0 if mode == "resident" else raw_bytes,
                "compressed_bytes": 0 if mode == "resident" else stored_bytes,
                "header_bytes": header_bytes,
                "payload_bytes": 0 if mode == "resident" else stored_bytes - header_bytes,
                "gpu_to_cpu_bytes": 0 if mode == "resident" else raw_bytes,
                "cpu_to_gpu_bytes": 0 if mode == "resident" else raw_bytes,
                "peak_pinned_bytes": int(pinned_mib * 2**20),
                "peak_compressed_bytes": int(compressed_mib * 2**20),
                "peak_host_bytes": host_bytes,
                "nbits_counts": {"3": 129} if "adacode" in mode else {},
                "compression_ratio": (raw_bytes / stored_bytes) if ("adacode" in mode and mode != "resident") else 1.0,
                "prefetch_depth": 2 if "async" in mode else 0,
                "prefetch_requests": 180 if "async" in mode else 0,
                "prefetch_hits": int(180 * hit_rate) if "async" in mode else 0,
                "prefetch_waits": 180 - int(180 * hit_rate) if "async" in mode else 0,
                "prefetch_hit_rate": hit_rate if "async" in mode else 0.0,
                "deadline_wait_s": deadline_ms / 1000.0,
                "encode_queue_wait_s": 0.002,
                "decode_queue_wait_s": 0.001,
                "encode_bypassed_tensors": 3 if mode == "async_adacode" else 0,
            },
        }

    def test_resolve_modes_and_percentile(self) -> None:
        from scripts.run_cuda_adacode_offload import _percentile, resolve_modes

        self.assertEqual(resolve_modes("all"), ("resident", "raw", "async_raw", "adacode", "async_adacode"))
        self.assertEqual(resolve_modes("sync"), ("resident", "raw", "adacode"))
        self.assertEqual(resolve_modes("both"), ("raw", "adacode"))
        self.assertEqual(resolve_modes("async_adacode"), ("async_adacode",))
        self.assertAlmostEqual(_percentile([10.0], 95.0), 10.0)
        self.assertAlmostEqual(_percentile([10.0, 20.0, 30.0], 50.0), 20.0)
        self.assertAlmostEqual(_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95.0), 48.0)

    def test_five_way_comparison_and_html_render(self) -> None:
        from scripts.render_cuda_adacode_report import render_html
        from scripts.run_cuda_adacode_offload import _comparison

        cases = [
            self._synthetic_case("resident", step_ms=15.0, gpu_mib=250.0, pinned_mib=0.0, compressed_mib=0.0, header_bytes=0),
            self._synthetic_case("raw", step_ms=28.0, gpu_mib=200.0, pinned_mib=150.0, compressed_mib=0.0, header_bytes=0),
            self._synthetic_case(
                "async_raw", step_ms=19.0, gpu_mib=205.0, pinned_mib=150.0, compressed_mib=0.0, header_bytes=0, hit_rate=0.9, deadline_ms=1.2
            ),
            self._synthetic_case("adacode", step_ms=115.0, gpu_mib=200.0, pinned_mib=30.0, compressed_mib=85.0, header_bytes=2580),
            self._synthetic_case(
                "async_adacode",
                step_ms=32.0,
                gpu_mib=206.0,
                pinned_mib=34.0,
                compressed_mib=84.0,
                header_bytes=2580,
                hit_rate=0.85,
                deadline_ms=4.5,
            ),
        ]
        comp = _comparison(cases)
        self.assertAlmostEqual(comp["async_raw_vs_resident_pct"], (19.0 / 15.0 - 1.0) * 100.0)
        self.assertAlmostEqual(comp["async_adacode_vs_async_raw_pct"], (32.0 / 19.0 - 1.0) * 100.0)
        self.assertAlmostEqual(comp["async_adacode_vs_adacode_pct"], (32.0 / 115.0 - 1.0) * 100.0)
        self.assertAlmostEqual(comp["async_adacode_prefetch_hit_rate"], 0.85)
        self.assertAlmostEqual(comp["async_adacode_deadline_wait_ms"], 4.5)
        self.assertAlmostEqual(comp["loss_end_abs_delta_raw_vs_adacode"], 0.0)
        self.assertAlmostEqual(comp["loss_end_abs_delta_async_raw_vs_async_adacode"], 0.0)

        payload = {
            "experiment": "cuda_adacode_activation_offload",
            "codec_impl": "c++",
            "simd_backend": "x86-AVX2",
            "git_commit": "abc1234",
            "cpu_count": 2,
            "gpu_name": "Tesla T4",
            "torch_version": "2.6.0+cu124",
            "cuda_version": "12.4",
            "bf16_compute_mode": "emulated",
            "selector": "contiguous_opt",
            "cases": cases,
            "comparison": comp,
        }
        page = render_html(payload)
        self.assertIn("异步 Raw", page)
        self.assertIn("异步 AdaCode", page)
        self.assertIn("异步预取与调度遥测", page)
        self.assertIn("p50 ms", page)
        self.assertIn("p95 ms", page)
        self.assertIn("<svg", page)

        legacy_cases = [
            self._synthetic_case("resident", step_ms=15.0, gpu_mib=250.0, pinned_mib=0.0, compressed_mib=0.0, header_bytes=0),
            self._synthetic_case("raw", step_ms=28.0, gpu_mib=200.0, pinned_mib=150.0, compressed_mib=0.0, header_bytes=0),
            self._synthetic_case("adacode", step_ms=115.0, gpu_mib=200.0, pinned_mib=30.0, compressed_mib=85.0, header_bytes=2580),
        ]
        legacy_payload = {
            **payload,
            "cases": legacy_cases,
            "comparison": _comparison(legacy_cases),
        }
        legacy_html = render_html(legacy_payload)
        self.assertIn("三组对照", legacy_html)
        self.assertNotIn("异步预取与调度遥测", legacy_html)

    def test_emulated_bf16_linear_preserves_bf16_activations(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from scripts.run_cuda_adacode_offload import ToyTransformer

        model = ToyTransformer(64, 32, 2, emulate_bf16_linear=True).to(dtype=torch.bfloat16)
        inputs = torch.randint(64, (2, 8))
        labels = torch.randint(64, (2, 8))
        saved_dtypes: list[Any] = []

        def pack_probe(t: Any) -> Any:
            saved_dtypes.append(t.dtype)
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack_probe, lambda x: x):
            loss = model(inputs, labels)
            loss.backward()

        self.assertIn(torch.bfloat16, saved_dtypes)
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_cli_nt_store_flag_defaults_false_and_config_schema(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        import argparse
        from unittest import mock
        from act_cpu_offload.codecs.native_runtime import NativeHostStore, normalize_nt_store_policy
        from act_cpu_offload.offload.async_cuda_adacode import AsyncOffloadStats
        from scripts.run_cuda_adacode_offload import (
            _resolve_nt_store_policy,
            _resolve_use_nt_stores,
            run_case,
        )

        self.assertEqual(normalize_nt_store_policy(), "auto")
        self.assertEqual(normalize_nt_store_policy(None, True), "on")
        self.assertEqual(normalize_nt_store_policy(None, False), "off")
        self.assertEqual(normalize_nt_store_policy("auto", True), "auto")
        with self.assertRaises(ValueError):
            normalize_nt_store_policy("invalid")

        args = argparse.Namespace(
            device="cpu",
            steps=1,
            warmup=0,
            batch_size=1,
            seq_len=4,
            hidden_size=8,
            layers=1,
            vocab_size=16,
            learning_rate=1e-3,
            selector="contiguous_opt",
            min_elements=256,
            seed=1,
            prefetch_depth=2,
            codec_threads=1,
            max_workers=1,
            no_encode_bypass=False,
            no_dedup=False,
            staging_budget_mib=128.0,
            event_timing=False,
            nt_store_policy="auto",
            nt_store_llc_mib=0.0,
            use_nt_stores=False,
            no_nt_stores=False,
            no_pin_memory=True,
        )
        self.assertEqual(_resolve_nt_store_policy(args), "auto")
        self.assertFalse(_resolve_use_nt_stores(args))
        args.use_nt_stores = True
        self.assertEqual(_resolve_nt_store_policy(args), "on")
        self.assertTrue(_resolve_use_nt_stores(args))
        args.no_nt_stores = True
        self.assertEqual(_resolve_nt_store_policy(args), "off")
        self.assertFalse(_resolve_use_nt_stores(args))
        args.use_nt_stores = False
        args.no_nt_stores = False
        args.nt_store_policy = "on"
        self.assertEqual(_resolve_nt_store_policy(args), "on")
        self.assertTrue(_resolve_use_nt_stores(args))
        args.nt_store_policy = "auto"

        captured_kwargs: dict[str, Any] = {}

        class _FakeOffloader:
            def __init__(self, model: Any, **kwargs: Any) -> None:
                del model
                captured_kwargs.update(kwargs)
                self.stats = AsyncOffloadStats(prefetch_depth=kwargs.get("prefetch_depth", 0))

            def __enter__(self) -> "_FakeOffloader":
                return self

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                del exc_type, exc, tb

            def end_step(self) -> None:
                return None

            def reset_measurements(self) -> None:
                return None

        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.manual_seed_all"),
            mock.patch("torch.cuda.empty_cache"),
            mock.patch("torch.cuda.reset_peak_memory_stats"),
            mock.patch("torch.cuda.synchronize"),
            mock.patch("torch.cuda.max_memory_allocated", return_value=1024),
            mock.patch("torch.cuda.get_device_name", return_value="MockGPU"),
            mock.patch("torch.nn.Module.to", lambda self, *a, **kw: self),
            mock.patch(
                "torch.randint",
                lambda high, size, device=None: torch.zeros(size, dtype=torch.long),
            ),
            mock.patch("act_cpu_offload.offload.AsyncCudaAdaCodeOffload", _FakeOffloader),
        ):
            out = run_case(args, "async_adacode", emulate_bf16_linear=True, bf16_compute_mode="emulated")

        self.assertEqual(captured_kwargs["nt_store_policy"], "auto")
        self.assertEqual(captured_kwargs["nt_store_llc_bytes"], 0)
        cfg = out["config"]
        self.assertEqual(cfg["staging_budget_mib"], 128.0)
        self.assertEqual(cfg["staging_budget_bytes"], 128 * 1024 * 1024)
        self.assertTrue(cfg["dedup_storage"])
        self.assertFalse(cfg["enable_event_timing"])
        self.assertEqual(cfg["nt_store_policy"], "auto")
        self.assertFalse(cfg["use_nt_stores"])

        try:
            s_auto = NativeHostStore(num_workers=4, nt_store_policy="auto", nt_store_llc_bytes=6 * 1024 * 1024)
        except OSError:
            return
        try:
            from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

            self.assertEqual(s_auto.nt_store_policy, "auto")
            self.assertFalse(s_auto.use_nt_stores)
            t_small = torch.frombuffer(
                bytearray(generate_synthetic_bf16_tensor("qkv_proj", 2 * 1024 * 1024, seed=11).tobytes()),
                dtype=torch.uint16,
            ).clone().view(torch.bfloat16)
            t_big = torch.frombuffer(
                bytearray(generate_synthetic_bf16_tensor("qkv_proj", 4 * 1024 * 1024, seed=12).tobytes()),
                dtype=torch.uint16,
            ).clone().view(torch.bfloat16)
            dst_big = torch.empty_like(t_big)
            e1 = s_auto.encode_sync(1, t_small.data_ptr(), t_small.numel())
            self.assertEqual(s_auto.stats()["nt_store_encode_jobs"], 0)
            e2 = s_auto.encode_sync(2, t_big.data_ptr(), t_big.numel())
            s_auto.decode_sync(e2.slot_id, dst_big.data_ptr(), dst_big.numel(), free_slot=True)
            s_auto.free_slot(e1.slot_id)
            st = s_auto.stats()
            self.assertEqual(st["effective_llc_bytes"], 6 * 1024 * 1024)
            self.assertEqual(st["nt_store_policy"], "auto")
            if (os.cpu_count() or 1) > 2:
                self.assertEqual(st["nt_store_encode_jobs"], 1)
                self.assertEqual(st["nt_store_decode_jobs"], 1)
        finally:
            s_auto.close()


class TestNativeHostStorePython(unittest.TestCase):
    def test_sync_async_promote_cancel_empty_and_incompressible(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from act_cpu_offload.codecs.native_runtime import NativeHostStore
        from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

        try:
            store = NativeHostStore(num_workers=2, selector="contiguous_opt")
        except OSError:
            self.skipTest("C++ AdaCode runtime is not built")

        try:
            vec = generate_synthetic_bf16_tensor("qkv_proj", 8192, seed=42)
            src = torch.frombuffer(bytearray(vec.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16)
            dst = torch.empty_like(src)

            enc = store.encode_sync(101, src.data_ptr(), src.numel())
            self.assertEqual(enc.status, store.STATUS_COMPLETED)
            self.assertGreater(enc.slot_id, 0)
            self.assertLess(enc.stored_bytes, enc.raw_bytes)
            dec = store.decode_sync(enc.slot_id, dst.data_ptr(), dst.numel(), free_slot=True)
            self.assertEqual(dec.status, store.STATUS_COMPLETED)
            self.assertTrue(torch.equal(dst.view(torch.uint16), src.view(torch.uint16)))

            dst2 = torch.empty_like(src)
            ejid = store.submit_encode(102, src.data_ptr(), src.numel(), score=1.0)
            eres = store.wait_encode(ejid)
            self.assertEqual(eres.status, store.STATUS_COMPLETED)
            djid = store.submit_decode(eres.slot_id, dst2.data_ptr(), dst2.numel(), priority_tier=1, free_slot_on_done=True)
            store.promote_job(djid, new_tier=0, deadline_ms=0.0)
            dres = store.wait_decode(djid)
            self.assertEqual(dres.status, store.STATUS_COMPLETED)
            self.assertTrue(torch.equal(dst2.view(torch.uint16), src.view(torch.uint16)))

            # Empty tensor roundtrip
            empty_src = torch.empty(0, dtype=torch.bfloat16)
            empty_dst = torch.empty(0, dtype=torch.bfloat16)
            e_empty = store.encode_sync(103, 0, 0)
            self.assertEqual(e_empty.status, store.STATUS_COMPLETED)
            d_empty = store.decode_sync(e_empty.slot_id, 0, 0, free_slot=True)
            self.assertEqual(d_empty.status, store.STATUS_COMPLETED)
            self.assertEqual(empty_dst.numel(), empty_src.numel())

            # Incompressible noise fallback
            noise = generate_synthetic_bf16_tensor("incompressible_noise", 4096, seed=77)
            nsrc = torch.frombuffer(bytearray(noise.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16)
            ndst = torch.empty_like(nsrc)
            enoise = store.encode_sync(104, nsrc.data_ptr(), nsrc.numel())
            self.assertTrue(enoise.raw_fallback)
            store.decode_sync(enoise.slot_id, ndst.data_ptr(), ndst.numel(), free_slot=True)
            self.assertTrue(torch.equal(ndst.view(torch.uint16), nsrc.view(torch.uint16)))

            # Cancellation on queued encode jobs on single-worker store
            s1 = NativeHostStore(num_workers=1)
            try:
                big = torch.frombuffer(
                    bytearray(generate_synthetic_bf16_tensor("mlp_up", 65536, seed=9).tobytes()),
                    dtype=torch.uint16,
                ).clone().view(torch.bfloat16)
                jids = [s1.submit_encode(200 + i, big.data_ptr(), big.numel(), score=float(i)) for i in range(12)]
                cancelled_any = any(s1.cancel_job(j) for j in reversed(jids))
                self.assertTrue(cancelled_any or s1.stats()["encode_jobs"] == 12)
                s1.wait_idle()
            finally:
                s1.close()

            # Out-of-order wait_next_encode + empty timeout
            ej_ooo = store.submit_encode(105, src.data_ptr(), src.numel(), score=2.0)
            popped = store.wait_next_encode(timeout_s=2.0)
            self.assertIsNotNone(popped)
            pop_jid, pop_res = popped  # type: ignore[misc]
            self.assertEqual(pop_jid, ej_ooo)
            self.assertEqual(pop_res.status, store.STATUS_COMPLETED)
            self.assertTrue(store.free_slot(pop_res.slot_id))
            self.assertIsNone(store.wait_next_encode(timeout_s=0.0))

            st = store.stats()
            self.assertGreater(st["arena_peak_payload_bytes"], 0)
            self.assertGreaterEqual(st["arena_free_count"], 3)
        finally:
            store.close()


class TestPinnedStagingPool(unittest.TestCase):
    def test_bucket_reuse_raw_quota_and_blocking_backpressure(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from act_cpu_offload.offload.pinned_staging import PinnedStagingPool

        backend = _FakeCudaBackend()
        pool = PinnedStagingPool(backend, pin_memory=False, budget_bytes=16384, raw_quota_bytes=8192)

        h1 = pool.acquire((64, 32), torch.bfloat16, 4096)
        pool.release(h1)
        h2 = pool.acquire((64, 32), torch.bfloat16, 4096)
        self.assertGreaterEqual(pool.stats()["hits"], 1)
        pool.release(h2)

        self.assertTrue(pool.can_acquire_raw_quota(8192))
        r1 = pool.acquire((64, 64), torch.bfloat16, 8192, is_raw_quota=True)
        self.assertFalse(pool.can_acquire_raw_quota(4096))
        pool.release(r1)
        self.assertTrue(pool.can_acquire_raw_quota(4096))

        held = [pool.acquire((64, 64), torch.bfloat16, 8192) for _ in range(2)]
        reaped = {"done": False}

        def on_wait() -> None:
            if not reaped["done"] and held:
                reaped["done"] = True
                pool.release(held.pop(0))

        h3 = pool.acquire((64, 32), torch.bfloat16, 4096, wait_if_full=True, timeout_s=1.0, on_wait=on_wait)
        self.assertTrue(reaped["done"])
        self.assertGreaterEqual(pool.stats()["backpressure_waits"], 1)
        pool.release(h3)
        for h in held:
            pool.release(h)
        self.assertEqual(pool.stats()["live_bytes"], 0)
        pool.clear()

    def test_coalescing_pinned_arena_dynamic_shapes_and_fragmentation_fallback(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from act_cpu_offload.offload.pinned_staging import PinnedStagingPool

        budget = 256 * 1024
        backend = _FakeCudaBackend()
        pool = PinnedStagingPool(backend, pin_memory=False, budget_bytes=budget, raw_quota_bytes=64 * 1024)

        # Dynamic MoE-style sizes all served from a single contiguous arena allocation (misses == 1).
        handles = [
            pool.acquire((6 * 1024,), torch.bfloat16, 12 * 1024),
            pool.acquire((10 * 1024,), torch.bfloat16, 20 * 1024),
            pool.acquire((14 * 1024,), torch.bfloat16, 28 * 1024),
            pool.acquire((16 * 1024,), torch.bfloat16, 32 * 1024),
            pool.acquire((32 * 1024,), torch.bfloat16, 64 * 1024),
        ]
        self.assertEqual(pool.stats()["misses"], 1)
        self.assertLessEqual(pool.stats()["peak_live_bytes"], budget)
        # Non-LIFO release must coalesce back into a single full 256 KiB span.
        for idx in (2, 0, 4, 1, 3):
            pool.release(handles[idx])
        self.assertEqual(pool.stats()["live_bytes"], 0)
        full = pool.acquire((128 * 1024,), torch.bfloat16, budget)
        self.assertEqual(pool.stats()["misses"], 1)
        pool.release(full)

        # Fragmentation guard: allocate four 64 KiB spans, free #0 and #2 (two non-adjacent 64 KiB holes).
        blocks = [pool.acquire((32 * 1024,), torch.bfloat16, 64 * 1024) for _ in range(4)]
        pool.release(blocks[0])
        pool.release(blocks[2])
        # Total live is 128 KiB, reserve_fraction=0.25 -> spec_limit=192 KiB, but max contiguous span is 64 KiB!
        self.assertFalse(pool.can_acquire_speculative(96 * 1024, reserve_fraction=0.25))
        self.assertIsNone(pool.try_acquire_speculative((48 * 1024,), torch.bfloat16, 96 * 1024, reserve_fraction=0.25))
        self.assertTrue(pool.can_acquire_speculative(64 * 1024, reserve_fraction=0.25))

        # Blocked demand acquire under fragmentation falls back cleanly to a slab after timeout without deadlock.
        fb = pool.acquire(
            (48 * 1024,),
            torch.bfloat16,
            96 * 1024,
            wait_if_full=True,
            timeout_s=0.01,
            can_progress=lambda: False,
        )
        self.assertEqual(fb.arena_offset, -1)
        pool.release(fb)
        pool.release(blocks[1])
        pool.release(blocks[3])
        self.assertEqual(pool.stats()["live_bytes"], 0)
        pool.clear()

    def test_dual_ended_arena_isolates_short_and_long_lived_buffers(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from act_cpu_offload.offload.pinned_staging import PinnedStagingPool

        budget = 256 * 1024
        backend = _FakeCudaBackend()
        pool = PinnedStagingPool(backend, pin_memory=False, budget_bytes=budget, raw_quota_bytes=64 * 1024)

        d1 = pool.acquire((16 * 1024,), torch.bfloat16, 32 * 1024, is_raw_quota=False)
        d2 = pool.acquire((16 * 1024,), torch.bfloat16, 32 * 1024, is_raw_quota=False)
        self.assertEqual(d1.arena_offset, 0)
        self.assertEqual(d2.arena_offset, 32 * 1024)

        s1 = pool.try_acquire_speculative(
            (16 * 1024,), torch.bfloat16, 32 * 1024, reserve_fraction=0.25
        )
        self.assertIsNotNone(s1)
        assert s1 is not None
        r1 = pool.acquire((16 * 1024,), torch.bfloat16, 32 * 1024, is_raw_quota=True)
        self.assertEqual(s1.arena_offset, budget - 32 * 1024)
        self.assertEqual(r1.arena_offset, budget - 64 * 1024)

        # Releasing short-lived low-end demand buffers while keeping high-end buffers pinned
        # coalesces the entire low end back into a single contiguous free span at offset 0.
        pool.release(d1)
        pool.release(d2)
        d3 = pool.acquire((96 * 1024,), torch.bfloat16, 192 * 1024, wait_if_full=False)
        self.assertEqual(d3.arena_offset, 0)
        self.assertEqual(pool.stats()["misses"], 1)

        pool.release(d3)
        pool.release(r1)
        pool.release(s1)
        self.assertEqual(pool.stats()["live_bytes"], 0)
        pool.clear()


class TestAsyncPhase0Features(unittest.TestCase):
    def _require_runtime(self) -> Any:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from act_cpu_offload.codecs.native_runtime import NativeHostStore

        try:
            s = NativeHostStore(num_workers=1)
            s.close()
        except OSError:
            self.skipTest("C++ AdaCode runtime is not built")
        return torch

    def test_storage_weakref_dedup_distinct_slices_and_drop_safety(self) -> None:
        torch = self._require_runtime()
        from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

        vec = generate_synthetic_bf16_tensor("rmsnorm", 4096, seed=11)
        t = torch.frombuffer(bytearray(vec.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16).reshape(64, 64)
        model = torch.nn.Module()

        with AsyncCudaAdaCodeOffload(
            model,
            mode="async_adacode",
            prefetch_depth=2,
            bypass_unstarted_encode=False,
            dedup_storage=True,
            _backend=_FakeCudaBackend(),
        ) as offloader:
            p1 = offloader._pack(t)
            p2 = offloader._pack(t)
            p3 = offloader._pack(t)
            self.assertEqual(p1, p2)
            self.assertEqual(p2, p3)
            self.assertEqual(offloader.stats.packed_tensors, 3)
            self.assertEqual(offloader.stats.dedup_hits, 2)
            self.assertEqual(offloader.stats.dedup_saved_bytes, 2 * t.numel() * 2)
            self.assertEqual(offloader.stats.gpu_to_cpu_bytes, t.numel() * 2)

            offloader._pool.wait_idle()
            r1 = offloader._unpack(p3)
            r2 = offloader._unpack(p2)
            r3 = offloader._unpack(p1)
            for r in (r1, r2, r3):
                self.assertTrue(torch.equal(r.view(torch.uint16), t.view(torch.uint16)))
            offloader.end_step()
            self.assertEqual(offloader.stats.unpacked_tensors, 3)
            self.assertEqual(offloader.stats.cpu_to_gpu_bytes, t.numel() * 2)
            self.assertEqual(len(offloader._records), 0)

            # Distinct non-overlapping views on shared storage must NOT dedup falsely.
            base = torch.arange(4096, dtype=torch.int16).view(torch.bfloat16)
            v1 = base[:2048]
            v2 = base[2048:]
            pv1 = offloader._pack(v1)
            pv2 = offloader._pack(v2)
            self.assertNotEqual(pv1, pv2)
            self.assertEqual(offloader.stats.dedup_hits, 2)
            self.assertTrue(torch.equal(offloader._unpack(pv2).view(torch.uint16), v2.view(torch.uint16)))
            self.assertTrue(torch.equal(offloader._unpack(pv1).view(torch.uint16), v1.view(torch.uint16)))

            # Dropped storage expiry check prevents false hit even if data_ptr matches.
            ephemeral = torch.randn(1024, dtype=torch.bfloat16)
            old_ptr = int(ephemeral.untyped_storage().data_ptr())
            pe = offloader._pack(ephemeral)
            rec = offloader._records[pe[1]]
            del ephemeral
            self.assertTrue(rec.storage_ref is None or rec.storage_ref.expired())
            candidate = torch.randn(1024, dtype=torch.bfloat16)
            # Even if candidate happened to land on old_ptr, storage_ref.expired() blocks dedup.
            _ = old_ptr
            pc = offloader._pack(candidate)
            self.assertNotEqual(pc, pe)
            offloader._unpack(pc)
            offloader._unpack(pe)
            offloader.end_step()

        self.assertEqual(offloader._live_pinned, 0)
        self.assertEqual(offloader._live_compressed, 0)

    def test_native_store_2stage_prefetch_h2d_overlap_and_bounded_budget(self) -> None:
        torch = self._require_runtime()
        from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

        model = torch.nn.Module()
        tensors = [
            torch.frombuffer(
                bytearray(generate_synthetic_bf16_tensor("qkv_proj", 4096, seed=120 + idx).tobytes()),
                dtype=torch.uint16,
            ).clone().view(torch.bfloat16)
            for idx in range(6)
        ]

        with AsyncCudaAdaCodeOffload(
            model,
            mode="async_adacode",
            prefetch_depth=2,
            max_workers=2,
            bypass_unstarted_encode=False,
            staging_budget_bytes=128 * 1024,
            _backend=_FakeCudaBackend(),
        ) as offloader:
            packed = [offloader._pack(t) for t in tensors]
            offloader._pool.wait_idle()
            first = offloader._unpack(packed[5])
            self.assertTrue(torch.equal(first.view(torch.uint16), tensors[5].view(torch.uint16)))
            offloader._pool.wait_idle()
            for idx in range(4, -1, -1):
                got = offloader._unpack(packed[idx])
                self.assertTrue(torch.equal(got.view(torch.uint16), tensors[idx].view(torch.uint16)))
                offloader._pool.wait_idle()
            offloader.end_step()
            self.assertGreater(offloader.stats.prefetch_hits, 0)
            self.assertGreater(offloader.stats.h2d_overlap_hits, 0)
            self.assertGreater(offloader.stats.arena_peak_payload_bytes, 0)
            self.assertGreater(offloader.stats.staging_pool_hits, 0)
            self.assertEqual(len(offloader._records), 0)

        self.assertEqual(offloader._live_pinned, 0)
        self.assertEqual(offloader._live_compressed, 0)

    def test_async_encode_priority_oldest_first_and_nt_default_false(self) -> None:
        torch = self._require_runtime()
        model = torch.nn.Module()
        tensors = [torch.randn(1024, dtype=torch.bfloat16) for _ in range(3)]
        recorded_scores: list[tuple[int, float]] = []

        class _SpyStore:
            STATUS_COMPLETED = 2
            STATUS_CANCELLED = 3

            def submit_encode(self, key_hash: int, data_ptr: int, count: int, *, score: float = 0.0) -> int:
                del key_hash, data_ptr, count
                jid = len(recorded_scores) + 1
                recorded_scores.append((jid, score))
                return jid

            def wait_encode(self, job_id: int) -> Any:
                del job_id
                return type(
                    "_Res",
                    (),
                    {
                        "status": 2,
                        "slot_id": 1,
                        "stored_bytes": 1024,
                        "encode_time_s": 0.001,
                        "queue_wait_s": 0.0,
                        "nbits": 3,
                        "raw_fallback": False,
                        "num_exceptions": 0,
                    },
                )()

            def cancel_job(self, job_id: int) -> bool:
                del job_id
                return True

            def free_slot(self, slot_id: int) -> bool:
                del slot_id
                return True

            def wait_idle(self) -> None:
                return None

            def stats(self) -> dict[str, int]:
                return {
                    "arena_peak_committed_bytes": 0,
                    "arena_peak_payload_bytes": 0,
                    "arena_overflow_count": 0,
                }

            def close(self) -> None:
                return None

        with AsyncCudaAdaCodeOffload(
            model,
            mode="async_adacode",
            prefetch_depth=1,
            bypass_unstarted_encode=False,
            _backend=_FakeCudaBackend(),
        ) as offloader:
            self.assertFalse(offloader.use_nt_stores)
            # Swap store before packing so _d2h_watcher submits to _SpyStore.
            assert offloader._store is not None
            offloader._store.close()
            offloader._store = _SpyStore()
            for t in tensors:
                offloader._pack(t)
            offloader._pool.wait_idle()

        self.assertEqual(len(recorded_scores), 3)
        # C++ sub_key = -score, so older (smaller index) records must get larger scores.
        self.assertGreater(recorded_scores[0][1], recorded_scores[1][1])
        self.assertGreater(recorded_scores[1][1], recorded_scores[2][1])

    def test_async_raw_uncapped_by_staging_budget_regression(self) -> None:
        torch = self._require_runtime()
        model = torch.nn.Module()
        tensors = [torch.randn(2048, dtype=torch.bfloat16) for _ in range(4)]

        with AsyncCudaAdaCodeOffload(
            model,
            mode="async_raw",
            prefetch_depth=1,
            staging_budget_bytes=4096,
            _backend=_FakeCudaBackend(),
        ) as offloader:
            packed = [offloader._pack(t) for t in tensors]
            for orig, pkg in reversed(list(zip(tensors, packed))):
                got = offloader._unpack(pkg)
                self.assertTrue(torch.equal(got.view(torch.uint16), orig.view(torch.uint16)))
            offloader.end_step()
            self.assertEqual(offloader.stats.staging_backpressure_waits, 0)


class TestChunkCodecSession1F1B(unittest.TestCase):
    def test_1f1b_non_lifo_autograd_loss_and_3way_admission(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from act_cpu_offload.codecs.native_runtime import NativeHostStore
        from act_cpu_offload.offload.chunk_session import (
            DeadlineAdmitController,
            WarmupCalibrationTable,
        )
        from act_cpu_offload.offload.pinned_staging import PinnedStagingPool
        from scripts.run_1f1b_offload_bench import _CpuSimulatedCudaBackend, run_1f1b_mode

        try:
            s = NativeHostStore(num_workers=1)
            s.close()
        except OSError:
            self.skipTest("C++ AdaCode runtime is not built")

        # 1) Verify WarmupCalibrationTable + DeadlineAdmitController 3-way admission
        cal = WarmupCalibrationTable(min_compression_ratio=1.2, deadline_safety_factor=0.8)
        key_good = (0, 0, -1, 0, "stage0")
        cal.record_observation(
            key_good,
            raw_bytes=16384,
            stored_bytes=6000,
            encode_s=0.0005,
            decode_s=0.001,
            h2d_s=0.0005,
        )
        self.assertEqual(cal.policy_for(key_good, raw_bytes=16384, slack_s=0.01), "compress")
        self.assertEqual(cal.policy_for(key_good, raw_bytes=16384, slack_s=0.001), "raw_pinned")

        backend = _CpuSimulatedCudaBackend()
        pool = PinnedStagingPool(backend, pin_memory=False, budget_bytes=65536, raw_quota_bytes=16384)
        ctrl = DeadlineAdmitController()
        self.assertEqual(
            ctrl.decide(
                key_good, 16384, mode="adacode_deadline", slack_s=0.01, calibration=cal, staging_pool=pool
            ),
            "compress",
        )
        self.assertEqual(
            ctrl.decide(
                key_good, 16384, mode="adacode_deadline", slack_s=0.001, calibration=cal, staging_pool=pool
            ),
            "raw_pinned",
        )
        held_raw = pool.acquire((64, 64), torch.bfloat16, 8192, is_raw_quota=True)
        self.assertEqual(
            ctrl.decide(
                key_good, 16384, mode="adacode_deadline", slack_s=0.001, calibration=cal, staging_pool=pool
            ),
            "backpressure_compress",
        )
        pool.release(held_raw)
        pool.clear()

        # 2) Verify full P=3, M=6 1F1B schedule bit-exact loss parity across all 4 modes
        import argparse

        args = argparse.Namespace(
            stages=3,
            microbatches=6,
            layers_per_stage=1,
            batch_size=2,
            seq_len=16,
            hidden_size=64,
            vocab_size=128,
            learning_rate=1e-3,
            warmup=1,
            steps=1,
            seed=2026,
            selector="contiguous_opt",
            min_elements=256,
            codec_threads=2,
            staging_budget_mib=16.0,
            raw_quota_mib=4.0,
            slack_ms=2.0,
            no_pin_memory=True,
            event_timing=False,
            no_nt_stores=False,
        )
        outs = {
            mode: run_1f1b_mode(
                args,
                mode,
                device=torch.device("cpu"),
                use_cuda=False,
                emulate_bf16_linear=True,
            )
            for mode in ("resident", "raw", "adacode_strict", "adacode_deadline")
        }
        res_loss = outs["resident"]["loss"]
        for mode in ("raw", "adacode_strict", "adacode_deadline"):
            self.assertEqual(outs[mode]["loss"], res_loss, f"loss mismatch in {mode}")
            st = outs[mode]["stats"]
            self.assertEqual(st["packed_tensors"], st["unpacked_tensors"])
            self.assertGreater(st["peak_host_bytes"], 0)
        self.assertGreater(outs["adacode_strict"]["stats"]["adacode_tensors"], 0)
        self.assertGreater(outs["adacode_strict"]["compression_ratio"], 1.0)
        self.assertTrue(outs["adacode_deadline"]["stats"]["calibration_finalized"])
        self.assertGreater(outs["adacode_deadline"]["stats"]["calibration_hits"], 0)
        self.assertEqual(outs["adacode_deadline"]["stats"]["calibration_misses"], 0)

        # 3) Verify cross-step calibration triggers 3-way admission under tight slack + small raw quota
        tight_args = argparse.Namespace(
            stages=3,
            microbatches=6,
            layers_per_stage=1,
            batch_size=2,
            seq_len=16,
            hidden_size=64,
            vocab_size=128,
            learning_rate=1e-3,
            warmup=1,
            steps=1,
            seed=2026,
            selector="contiguous_opt",
            min_elements=256,
            codec_threads=2,
            staging_budget_mib=16.0,
            raw_quota_mib=0.05,
            slack_ms=0.0001,
            no_pin_memory=True,
            event_timing=False,
            use_nt_stores=False,
            no_nt_stores=False,
        )
        tight_res = run_1f1b_mode(
            tight_args,
            "adacode_deadline",
            device=torch.device("cpu"),
            use_cuda=False,
            emulate_bf16_linear=True,
        )
        self.assertEqual(tight_res["loss"], res_loss)
        tst = tight_res["stats"]
        self.assertGreater(tst["calibration_hits"], 0)
        self.assertEqual(tst["calibration_misses"], 0)
        self.assertGreater(tst["admit_raw_pinned_count"], 0)
        self.assertGreater(tst["admit_backpressure_compress_count"], 0)
        total_admit = (
            tst["admit_compress_count"]
            + tst["admit_raw_pinned_count"]
            + tst["admit_backpressure_compress_count"]
        )
        self.assertEqual(
            total_admit,
            outs["adacode_strict"]["stats"]["adacode_tensors"],
        )


if __name__ == "__main__":
    unittest.main()
