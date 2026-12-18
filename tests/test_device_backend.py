"""Unit tests for device-agnostic runtime backends (Ascend NPU mocked, CUDA, CPU, RSS)."""

from __future__ import annotations

import contextlib
from pathlib import Path
import sys
import types
from typing import Any
import unittest
from unittest import mock
import warnings

from act_cpu_offload.offload import (
    AscendNpuRuntimeBackend,
    AsyncCudaAdaCodeOffload,
    ChunkCodecSession,
    CudaAdaCodeOffload,
    MegatronFGAOAdaCodeAdapter,
    device_memory_stats,
    get_process_rss_bytes,
    is_npu_available,
    resolve_device_backend,
    resolve_device_type,
)
from act_cpu_offload.offload.async_cuda_adacode import _CudaRuntimeBackend
from act_cpu_offload.offload.device_backend import CpuRuntimeBackend


class _FakeNpuEvent:
    def __init__(self, enable_timing: bool = False) -> None:
        self.enable_timing = enable_timing
        self.recorded_on: Any = None
        self.queried = 0
        self.synced = 0

    def record(self, stream: Any) -> None:
        self.recorded_on = stream

    def query(self) -> bool:
        self.queried += 1
        return True

    def synchronize(self) -> None:
        self.synced += 1

    def elapsed_time(self, other: "_FakeNpuEvent") -> float:
        del other
        return 2.5


class _FakeNpuStream:
    def __init__(self, device: Any = None) -> None:
        self.device = device
        self.waited_streams: list[Any] = []
        self.waited_events: list[Any] = []
        self.synced = 0

    def wait_stream(self, other: Any) -> None:
        self.waited_streams.append(other)

    def wait_event(self, event: Any) -> None:
        self.waited_events.append(event)

    def synchronize(self) -> None:
        self.synced += 1


class _FakeTensor:
    def __init__(self, device_type: str, dtype: str = "bfloat16") -> None:
        self.device = types.SimpleNamespace(type=device_type, index=0)
        self.dtype = dtype
        self.copied_from: Any = None
        self.non_blocking: bool | None = None
        self.recorded_streams: list[Any] = []

    def copy_(self, src: Any, non_blocking: bool = False) -> None:
        self.copied_from = src
        self.non_blocking = non_blocking

    def record_stream(self, stream: Any) -> None:
        self.recorded_streams.append(stream)


def _make_mock_torch(
    *,
    npu_available: bool = True,
    cuda_available: bool = False,
) -> Any:
    cur_stream = _FakeNpuStream("npu:0")
    npu_ns = types.SimpleNamespace(
        is_available=lambda: npu_available,
        current_stream=lambda dev: cur_stream,
        Stream=lambda device=None: _FakeNpuStream(device),
        Event=lambda enable_timing=False: _FakeNpuEvent(enable_timing=enable_timing),
        device=lambda dev: contextlib.nullcontext(dev),
        stream=lambda st: contextlib.nullcontext(st),
        memory_allocated=lambda dev=None: 123456,
        max_memory_allocated=lambda dev=None: 234567,
        memory_reserved=lambda dev=None: 345678,
        max_memory_reserved=lambda dev=None: 456789,
    )
    cuda_ns = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        current_stream=lambda dev: _FakeNpuStream("cuda:0"),
        Stream=lambda device=None: _FakeNpuStream(device),
        Event=lambda enable_timing=False: _FakeNpuEvent(enable_timing=enable_timing),
        device=lambda dev: contextlib.nullcontext(dev),
        stream=lambda st: contextlib.nullcontext(st),
        memory_allocated=lambda dev=None: 111,
        max_memory_allocated=lambda dev=None: 222,
        memory_reserved=lambda dev=None: 333,
        max_memory_reserved=lambda dev=None: 444,
    )
    return types.SimpleNamespace(
        Tensor=_FakeTensor,
        bfloat16="bfloat16",
        npu=npu_ns,
        cuda=cuda_ns,
        empty=lambda shape, dtype=None, device="cpu", pin_memory=False: (
            shape,
            dtype,
            device,
            pin_memory,
        ),
        autograd=types.SimpleNamespace(
            graph=types.SimpleNamespace(saved_tensors_hooks=lambda p, u: (p, u))
        ),
    )


class TestDeviceDetectionAndStats(unittest.TestCase):
    def test_is_npu_available_never_raises_when_missing_or_broken(self) -> None:
        torch_no_npu = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
        self.assertFalse(is_npu_available(torch_no_npu))

        with mock.patch("importlib.import_module", side_effect=OSError("no ascend driver")):
            self.assertFalse(is_npu_available(torch_no_npu))

        broken_npu = types.SimpleNamespace(
            npu=types.SimpleNamespace(is_available=mock.Mock(side_effect=RuntimeError("boom")))
        )
        self.assertFalse(is_npu_available(broken_npu))

        mock_torch = _make_mock_torch(npu_available=True)
        self.assertTrue(is_npu_available(mock_torch))

    def test_resolve_device_type_priority_and_normalization(self) -> None:
        both = _make_mock_torch(npu_available=True, cuda_available=True)
        cuda_only = _make_mock_torch(npu_available=False, cuda_available=True)
        cpu_only = _make_mock_torch(npu_available=False, cuda_available=False)

        self.assertEqual(resolve_device_type("auto", torch_mod=both), "npu")
        self.assertEqual(resolve_device_type("auto", torch_mod=cuda_only), "cuda")
        self.assertEqual(resolve_device_type("auto", torch_mod=cpu_only), "cpu")

        self.assertEqual(resolve_device_type(" NPU ", torch_mod=cpu_only), "npu")
        self.assertEqual(resolve_device_type("npu:0", torch_mod=cpu_only), "npu")
        self.assertEqual(resolve_device_type("CUDA:1", torch_mod=cpu_only), "cuda")
        self.assertEqual(resolve_device_type("cpu", torch_mod=both), "cpu")

        with self.assertRaises(ValueError):
            resolve_device_type("tpu", torch_mod=cpu_only)

    def test_get_process_rss_bytes_proc_status_and_rusage_fallback(self) -> None:
        live = get_process_rss_bytes()
        self.assertGreater(live["rss_bytes"], 0)
        self.assertGreater(live["hwm_bytes"], 0)

        fake_status = "Name:\tpython3\nVmHWM:\t  20480 kB\nVmRSS:\t  10240 kB\n"
        with mock.patch("act_cpu_offload.offload.device_backend._PROC_STATUS_PATH") as fake_path:
            fake_path.is_file.return_value = True
            fake_path.read_text.return_value = fake_status
            parsed = get_process_rss_bytes()
        self.assertEqual(parsed["rss_bytes"], 10240 * 1024)
        self.assertEqual(parsed["hwm_bytes"], 20480 * 1024)

        fake_rusage = types.SimpleNamespace(ru_maxrss=4096)
        with (
            mock.patch("act_cpu_offload.offload.device_backend._PROC_STATUS_PATH") as missing_path,
            mock.patch("resource.getrusage", return_value=fake_rusage),
        ):
            missing_path.is_file.return_value = False
            with mock.patch("sys.platform", "darwin"):
                mac = get_process_rss_bytes()
            self.assertEqual(mac, {"rss_bytes": 4096, "hwm_bytes": 4096})

            with mock.patch("sys.platform", "linux"):
                linux = get_process_rss_bytes()
            self.assertEqual(linux, {"rss_bytes": 4096 * 1024, "hwm_bytes": 4096 * 1024})

    def test_device_memory_stats_npu_cuda_and_cpu(self) -> None:
        mock_torch = _make_mock_torch(npu_available=True, cuda_available=True)
        npu_stats = device_memory_stats("npu:0", torch_mod=mock_torch)
        self.assertEqual(
            npu_stats,
            {
                "allocated_bytes": 123456,
                "max_allocated_bytes": 234567,
                "reserved_bytes": 345678,
                "max_reserved_bytes": 456789,
            },
        )
        cuda_stats = device_memory_stats("cuda", torch_mod=mock_torch)
        self.assertEqual(cuda_stats["allocated_bytes"], 111)
        self.assertEqual(cuda_stats["max_reserved_bytes"], 444)

        cpu_stats = device_memory_stats("cpu", torch_mod=mock_torch)
        self.assertEqual(
            cpu_stats,
            {
                "allocated_bytes": 0,
                "max_allocated_bytes": 0,
                "reserved_bytes": 0,
                "max_reserved_bytes": 0,
            },
        )


class TestAscendNpuRuntimeBackendAndIntegration(unittest.TestCase):
    def test_ascend_backend_methods_and_cuda_symmetry(self) -> None:
        mock_torch = _make_mock_torch(npu_available=True, cuda_available=True)
        npu_backend = resolve_device_backend("npu", torch_mod=mock_torch)
        self.assertIsInstance(npu_backend, AscendNpuRuntimeBackend)
        self.assertEqual(npu_backend.default_device_type, "npu")
        self.assertEqual(_CudaRuntimeBackend.default_device_type, "cuda")

        npu_backend.require_device()
        npu_backend.require_cuda()

        t_npu = _FakeTensor("npu", "bfloat16")
        t_cpu = _FakeTensor("cpu", "float32")
        self.assertTrue(npu_backend.is_device_tensor(t_npu))
        self.assertTrue(npu_backend.is_cuda_tensor(t_npu))
        self.assertFalse(npu_backend.is_device_tensor(t_cpu))
        self.assertTrue(npu_backend.is_bf16(t_npu))
        self.assertFalse(npu_backend.is_bf16(t_cpu))

        s0 = npu_backend.current_stream("npu:0")
        s1 = npu_backend.create_stream("npu:0")
        ev0 = npu_backend.create_event(enable_timing=True)
        ev1 = npu_backend.create_event(False)
        with npu_backend.device_context("npu:0"), npu_backend.stream_context(s1):
            npu_backend.wait_stream(s1, s0)
            npu_backend.copy_async(t_npu, t_cpu)
            npu_backend.record_event(ev0, s1)
            npu_backend.record_event(ev1, s1)
            npu_backend.wait_event(s0, ev1)
            npu_backend.record_stream(t_npu, s1)

        self.assertIs(t_npu.copied_from, t_cpu)
        self.assertTrue(t_npu.non_blocking)
        self.assertIn(s1, t_npu.recorded_streams)
        self.assertTrue(npu_backend.event_query(ev1))
        npu_backend.event_synchronize(ev0)
        npu_backend.host_synchronize_event(ev1)
        self.assertEqual(ev0.synced, 1)
        self.assertEqual(ev1.synced, 1)
        self.assertAlmostEqual(npu_backend.event_elapsed_s(ev0, ev1), 0.0025)
        npu_backend.stream_synchronize(s1)
        self.assertEqual(s1.synced, 1)

        # None event safety
        self.assertTrue(npu_backend.event_query(None))
        npu_backend.event_synchronize(None)
        npu_backend.host_synchronize_event(None)
        npu_backend.wait_event(s1, None)

        cuda_be = _CudaRuntimeBackend.__new__(_CudaRuntimeBackend)
        cuda_be.host_synchronize_event(None)
        ev_sym = _FakeNpuEvent()
        cuda_be.host_synchronize_event(ev_sym)
        self.assertEqual(ev_sym.synced, 1)

        self.assertEqual(
            npu_backend.empty_pinned((4,), "bfloat16", True),
            ((4,), "bfloat16", "cpu", True),
        )
        self.assertEqual(
            npu_backend.empty_device((4,), "bfloat16", "npu:0"),
            ((4,), "bfloat16", "npu:0", False),
        )
        self.assertEqual(npu_backend.saved_tensors_hooks("p", "u"), ("p", "u"))

        cuda_resolved = resolve_device_backend("cuda", torch_mod=mock_torch)
        self.assertIsInstance(cuda_resolved, _CudaRuntimeBackend)
        cpu_resolved = resolve_device_backend("cpu", torch_mod=mock_torch)
        self.assertIsInstance(cpu_resolved, CpuRuntimeBackend)

    def test_offload_adapters_select_ascend_backend_when_npu_available(self) -> None:
        mock_torch = _make_mock_torch(npu_available=True, cuda_available=False)
        real_cls = AscendNpuRuntimeBackend

        def make_npu_backend(torch_mod: Any = None) -> AscendNpuRuntimeBackend:
            return real_cls(torch_mod=mock_torch if torch_mod is None else torch_mod)

        with (
            mock.patch("act_cpu_offload.offload.device_backend._is_cuda_available", return_value=False),
            mock.patch("act_cpu_offload.offload.cuda_adacode.is_npu_available", return_value=True),
            mock.patch(
                "act_cpu_offload.offload.cuda_adacode.AscendNpuRuntimeBackend",
                side_effect=make_npu_backend,
            ),
        ):
            sync_off = CudaAdaCodeOffload(object(), mode="resident", device_type="auto")
            self.assertIsInstance(sync_off._runtime(), real_cls)

        with (
            mock.patch("act_cpu_offload.offload.device_backend._is_cuda_available", return_value=False),
            mock.patch("act_cpu_offload.offload.async_cuda_adacode.is_npu_available", return_value=True),
            mock.patch(
                "act_cpu_offload.offload.async_cuda_adacode.AscendNpuRuntimeBackend",
                side_effect=make_npu_backend,
            ),
        ):
            async_off = AsyncCudaAdaCodeOffload(object(), mode="async_raw", device_type="auto")
            be = async_off._runtime()
            self.assertIsInstance(be, real_cls)
            self.assertEqual(be.default_device_type, "npu")

        with (
            mock.patch("act_cpu_offload.offload.device_backend._is_cuda_available", return_value=False),
            mock.patch("act_cpu_offload.offload.chunk_session.is_npu_available", return_value=True),
            mock.patch(
                "act_cpu_offload.offload.chunk_session.AscendNpuRuntimeBackend",
                side_effect=make_npu_backend,
            ),
        ):
            session = ChunkCodecSession(mode="raw", device_type="auto")
            self.assertIsInstance(session._runtime(), real_cls)

        # Verify _is_real_cuda_backend recognizes unpatched AscendNpuRuntimeBackend
        async_explicit = AsyncCudaAdaCodeOffload(
            object(), mode="async_raw", _backend=real_cls(torch_mod=mock_torch)
        )
        self.assertTrue(async_explicit._is_real_cuda_backend())
        session_explicit = ChunkCodecSession(mode="raw", _backend=real_cls(torch_mod=mock_torch))
        self.assertTrue(session_explicit._is_real_cuda_backend())

    def test_sync_offload_with_mock_npu_backend_roundtrip(self) -> None:
        import torch

        class MockNpuBackend(CpuRuntimeBackend):
            default_device_type = "npu"

        model = torch.nn.Module()
        offload = CudaAdaCodeOffload(
            model,
            mode="adacode",
            min_elements=256,
            pin_memory=False,
            use_native_store=False,
            device_type="npu",
            _backend=MockNpuBackend(torch),
        )
        x = torch.randn(64, 64, dtype=torch.bfloat16)
        with offload:
            packed = offload._pack(x)
            restored = offload._unpack(packed)
        self.assertTrue(torch.equal(restored.view(torch.uint16), x.view(torch.uint16)))
        self.assertGreater(offload.stats.adacode_tensors, 0)

    def test_megatron_fgao_on_backpressure_uses_backend_default_device_type(self) -> None:
        mock_torch = _make_mock_torch(npu_available=True, cuda_available=False)
        npu_backend = AscendNpuRuntimeBackend(torch_mod=mock_torch)
        adapter = MegatronFGAOAdaCodeAdapter(mode="adacode_strict", _backend=npu_backend)
        adapter.host_store = types.SimpleNamespace(staging_pool=None)

        fake_entry = types.SimpleNamespace(lock=mock.MagicMock(), state="consumed")
        fake_ctx = types.SimpleNamespace(
            handler=types.SimpleNamespace(d2h_stream=None),
            pending_flush_entries=[fake_entry],
        )
        adapter._tls.active_offload_ctx = fake_ctx
        with mock.patch.object(npu_backend, "current_stream", wraps=npu_backend.current_stream) as cur_spy:
            adapter._on_backpressure()
            cur_spy.assert_called_once_with("npu")

    def test_ascend_empty_pinned_error_and_explicit_fallback(self) -> None:
        mock_torch = _make_mock_torch(npu_available=True, cuda_available=False)

        def flaky_empty(shape: Any, dtype: Any = None, device: str = "cpu", pin_memory: bool = False) -> Any:
            if pin_memory:
                raise RuntimeError("aclrtMallocHost failed")
            return (shape, dtype, device, pin_memory)

        mock_torch.empty = flaky_empty

        strict_be = AscendNpuRuntimeBackend(torch_mod=mock_torch)
        with self.assertRaises(RuntimeError) as ctx:
            strict_be.empty_pinned((8,), "bfloat16", True)
        self.assertIn("ulimit -l", str(ctx.exception))
        self.assertIn("allow_unpinned_fallback=True", str(ctx.exception))
        self.assertEqual(strict_be.empty_pinned((8,), "bfloat16", False), ((8,), "bfloat16", "cpu", False))

        fallback_be = AscendNpuRuntimeBackend(torch_mod=mock_torch, allow_unpinned_fallback=True)
        with self.assertWarns(RuntimeWarning):
            buf = fallback_be.empty_pinned((8,), "bfloat16", True)
        self.assertEqual(fallback_be.pin_fallback_count, 1)
        self.assertEqual(buf, ((8,), "bfloat16", "cpu", False))

    def test_cuda_first_auto_ignores_stray_npu_and_honors_model_device(self) -> None:
        mock_torch = _make_mock_torch(npu_available=True, cuda_available=True)
        real_npu_cls = AscendNpuRuntimeBackend

        def make_npu_backend(torch_mod: Any = None) -> AscendNpuRuntimeBackend:
            return real_npu_cls(torch_mod=mock_torch if torch_mod is None else torch_mod)

        fake_npu_model = types.SimpleNamespace(
            parameters=lambda: [types.SimpleNamespace(device=types.SimpleNamespace(type="npu"))]
        )

        with (
            mock.patch("act_cpu_offload.offload.device_backend._is_cuda_available", return_value=True),
            mock.patch("act_cpu_offload.offload.cuda_adacode.is_npu_available", return_value=True),
            mock.patch("act_cpu_offload.offload.async_cuda_adacode.is_npu_available", return_value=True),
            mock.patch("act_cpu_offload.offload.chunk_session.is_npu_available", return_value=True),
            mock.patch("act_cpu_offload.offload.cuda_adacode.AscendNpuRuntimeBackend", side_effect=make_npu_backend),
            mock.patch(
                "act_cpu_offload.offload.async_cuda_adacode.AscendNpuRuntimeBackend", side_effect=make_npu_backend
            ),
            mock.patch("act_cpu_offload.offload.chunk_session.AscendNpuRuntimeBackend", side_effect=make_npu_backend),
        ):
            sync_cuda = CudaAdaCodeOffload(object(), mode="resident", device_type="auto")
            self.assertIsInstance(sync_cuda._runtime(), _CudaRuntimeBackend)

            async_cuda = AsyncCudaAdaCodeOffload(object(), mode="async_raw", device_type="auto")
            self.assertIsInstance(async_cuda._runtime(), _CudaRuntimeBackend)

            sess_cuda = ChunkCodecSession(mode="raw", device_type="auto")
            self.assertIsInstance(sess_cuda._runtime(), _CudaRuntimeBackend)

            sync_explicit = CudaAdaCodeOffload(object(), mode="resident", device_type="npu")
            self.assertIsInstance(sync_explicit._runtime(), real_npu_cls)

            sync_model_npu = CudaAdaCodeOffload(fake_npu_model, mode="resident", device_type="auto")
            self.assertIsInstance(sync_model_npu._runtime(), real_npu_cls)

            async_model_npu = AsyncCudaAdaCodeOffload(fake_npu_model, mode="async_raw", device_type="auto")
            self.assertIsInstance(async_model_npu._runtime(), real_npu_cls)


if __name__ == "__main__":
    unittest.main()
