"""Asynchronous CUDA saved-tensor offload with reverse-order prefetch."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
import threading
import time
from typing import Any

from ..codecs.adacode import ADAC_HEADER_SIZE
from .async_pipeline import (
    PRIORITY_DEMAND_DECODE,
    PRIORITY_ENCODE,
    PRIORITY_PREFETCH_DECODE,
    AsyncHandle,
    AsyncPipelineConfig,
    PriorityWorkerPool,
)
from .cuda_adacode import OffloadStats, _bf16_to_u16

ASYNC_MODES = ("async_raw", "async_adacode")


@dataclass
class AsyncOffloadStats(OffloadStats):
    """Aggregate offload accounting plus asynchronous scheduling telemetry."""

    prefetch_depth: int = 0
    prefetch_requests: int = 0
    prefetch_hits: int = 0
    prefetch_waits: int = 0
    deadline_wait_s: float = 0.0
    encode_queue_wait_s: float = 0.0
    decode_queue_wait_s: float = 0.0
    encode_bypassed_tensors: int = 0

    @property
    def prefetch_hit_rate(self) -> float:
        return self.prefetch_hits / self.prefetch_requests if self.prefetch_requests else 0.0

    def prefetch_summary(self) -> dict[str, Any]:
        return {
            "prefetch_depth": self.prefetch_depth,
            "prefetch_requests": self.prefetch_requests,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_waits": self.prefetch_waits,
            "prefetch_hit_rate": self.prefetch_hit_rate,
            "deadline_wait_s": self.deadline_wait_s,
            "encode_queue_wait_s": self.encode_queue_wait_s,
            "decode_queue_wait_s": self.decode_queue_wait_s,
            "encode_bypassed_tensors": self.encode_bypassed_tensors,
        }

    def as_dict(self) -> dict[str, Any]:
        result = super().as_dict()
        result["prefetch_hit_rate"] = self.prefetch_hit_rate
        return result


class _CudaRuntimeBackend:
    """Thin wrapper around PyTorch CUDA primitives so logic can also be tested without CUDA."""

    def __init__(self) -> None:
        import torch

        self.torch = torch

    def require_cuda(self) -> None:
        if not self.torch.cuda.is_available():
            raise RuntimeError("CUDA is required for AsyncCudaAdaCodeOffload")

    def is_cuda_tensor(self, tensor: Any) -> bool:
        return isinstance(tensor, self.torch.Tensor) and tensor.device.type == "cuda"

    def is_bf16(self, tensor: Any) -> bool:
        return tensor.dtype == self.torch.bfloat16

    def current_stream(self, device: Any) -> Any:
        return self.torch.cuda.current_stream(device)

    def create_stream(self, device: Any) -> Any:
        return self.torch.cuda.Stream(device=device)

    def create_event(self) -> Any:
        return self.torch.cuda.Event(enable_timing=True)

    def device_context(self, device: Any) -> Any:
        return self.torch.cuda.device(device)

    def stream_context(self, stream: Any) -> Any:
        return self.torch.cuda.stream(stream)

    def empty_pinned(self, shape: tuple[int, ...], dtype: Any, pin_memory: bool) -> Any:
        return self.torch.empty(shape, dtype=dtype, device="cpu", pin_memory=pin_memory)

    def empty_device(self, shape: tuple[int, ...], dtype: Any, device: Any) -> Any:
        return self.torch.empty(shape, dtype=dtype, device=device)

    def copy_async(self, dst: Any, src: Any) -> None:
        dst.copy_(src, non_blocking=True)

    def record_stream(self, tensor: Any, stream: Any) -> None:
        tensor.record_stream(stream)

    def wait_stream(self, dst_stream: Any, src_stream: Any) -> None:
        dst_stream.wait_stream(src_stream)

    def wait_event(self, stream: Any, event: Any) -> None:
        stream.wait_event(event)

    def record_event(self, event: Any, stream: Any) -> None:
        event.record(stream)

    def event_query(self, event: Any) -> bool:
        return bool(event.query())

    def event_synchronize(self, event: Any) -> None:
        event.synchronize()

    def event_elapsed_s(self, start_event: Any, end_event: Any) -> float:
        return max(0.0, float(start_event.elapsed_time(end_event)) / 1000.0)

    def stream_synchronize(self, stream: Any) -> None:
        stream.synchronize()

    def saved_tensors_hooks(self, pack: Any, unpack: Any) -> Any:
        return self.torch.autograd.graph.saved_tensors_hooks(pack, unpack)


@dataclass
class _TensorRecord:
    """State machine for a single asynchronously offloaded activation."""

    index: int
    handle: AsyncHandle
    shape: tuple[int, ...]
    dtype: Any
    device: Any
    numel: int
    raw_bytes: int
    d2h_start_event: Any
    d2h_end_event: Any
    lock: threading.Lock
    encode_done: threading.Event
    encode_state: str  # raw_only | queued | encoding | encoded | bypassed | cancelled | error
    pinned: Any = None
    block: Any = None
    stored_bytes: int = 0
    encode_error: BaseException | None = None
    d2h_time_recorded: bool = False
    consumed: bool = False


@dataclass
class _RestoredPayload:
    """GPU tensor and in-flight H2D staging lifetime guard."""

    record: _TensorRecord
    gpu_tensor: Any
    h2d_start_event: Any
    h2d_end_event: Any
    h2d_staging: Any
    staging_bytes: int
    d2h_end_event: Any = None


class AsyncCudaAdaCodeOffload:
    """Overlap D2H + CPU AdaCode encode with forward and prefetch decode + H2D in backward."""

    def __init__(
        self,
        model: Any,
        *,
        mode: str = "async_adacode",
        selector: str = "contiguous_opt",
        block_shift: int = 10,
        min_elements: int = 1,
        pin_memory: bool = True,
        prefetch_depth: int = 2,
        codec_threads: int = 0,
        max_workers: int = 2,
        bypass_unstarted_encode: bool = True,
        record_metadata: bool = False,
        _backend: Any = None,
        _codec: Any = None,
    ) -> None:
        if mode not in ASYNC_MODES:
            raise ValueError(f"mode must be one of {ASYNC_MODES}")
        config = AsyncPipelineConfig(
            prefetch_depth=prefetch_depth,
            codec_threads=codec_threads,
            max_workers=max_workers,
        )
        self.model = model
        self.mode = mode
        self.selector = selector
        self.block_shift = block_shift
        self.min_elements = max(1, int(min_elements))
        self.pin_memory = pin_memory
        self.prefetch_depth = config.prefetch_depth
        self.codec_threads = config.codec_threads
        self.max_workers = config.max_workers
        cpu_total = os.cpu_count() or 1
        self.effective_codec_threads = (
            self.codec_threads if self.codec_threads > 0 else max(1, cpu_total // self.max_workers)
        )
        self.bypass_unstarted_encode = bool(bypass_unstarted_encode)
        self.record_metadata = record_metadata
        self._backend = _backend
        self.codec: Any = _codec
        self.stats = AsyncOffloadStats(prefetch_depth=self.prefetch_depth)
        self.block_metadata: list[dict[str, Any]] = []
        self._param_ptrs: set[int] = set()
        self._ctx: Any = None
        self._pool: PriorityWorkerPool | None = None
        self._scheduler = self._new_scheduler()
        self._records: dict[int, _TensorRecord] = {}
        self._inflight_h2d_releases: deque[_RestoredPayload] = deque()
        self._d2h_streams: dict[Any, Any] = {}
        self._h2d_streams: dict[Any, Any] = {}
        self._stats_lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._codec_lock = threading.Lock()
        self._h2d_enqueue_lock = threading.Lock()
        self._reap_lock = threading.Lock()
        self._live_pinned = 0
        self._live_compressed = 0

    def _new_scheduler(self) -> Any:
        from .async_pipeline import PrefetchScheduler

        return PrefetchScheduler(prefetch_depth=self.prefetch_depth)

    def _runtime(self) -> Any:
        if self._backend is None:
            self._backend = _CudaRuntimeBackend()
        return self._backend

    def _codec(self) -> Any:
        if self.codec is not None:
            return self.codec
        with self._codec_lock:
            if self.codec is None:
                from ..codecs.native_adacode import NativeAdaCodeCodec

                self.codec = NativeAdaCodeCodec(
                    selector=self.selector,
                    block_shift=self.block_shift,
                    threads=self.effective_codec_threads,
                )
            return self.codec

    def _stream_for(self, cache: dict[Any, Any], device: Any) -> Any:
        key = str(device)
        with self._stream_lock:
            stream = cache.get(key)
            if stream is None:
                stream = self._runtime().create_stream(device)
                cache[key] = stream
            return stream

    def _d2h_stream(self, device: Any) -> Any:
        return self._stream_for(self._d2h_streams, device)

    def _h2d_stream(self, device: Any) -> Any:
        return self._stream_for(self._h2d_streams, device)

    def _note_host_locked(self) -> None:
        if self._live_pinned < 0 or self._live_compressed < 0:
            raise RuntimeError("host residency counter went negative")
        stats = self.stats
        if self._live_pinned > stats.peak_pinned_bytes:
            stats.peak_pinned_bytes = self._live_pinned
        if self._live_compressed > stats.peak_compressed_bytes:
            stats.peak_compressed_bytes = self._live_compressed
        total = self._live_pinned + self._live_compressed
        if total > stats.peak_host_bytes:
            stats.peak_host_bytes = total

    def _remember_block_locked(self, block: Any, raw_bytes: int) -> None:
        if not self.record_metadata:
            return
        self.block_metadata.append(
            {
                "raw_bytes": raw_bytes,
                "compressed_bytes": block.compressed_bytes,
                "header_bytes": ADAC_HEADER_SIZE,
                "nbits": int(block.metadata.get("nbits", 0)),
                "raw_fallback": bool(block.raw_fallback),
                "num_exceptions": int(block.metadata.get("num_exceptions", 0)),
            }
        )

    def _refresh_parameter_ptrs(self) -> None:
        self._param_ptrs = set()
        for parameter in self.model.parameters():
            self._param_ptrs.add(int(parameter.untyped_storage().data_ptr()))
        for buffer in self.model.buffers():
            self._param_ptrs.add(int(buffer.untyped_storage().data_ptr()))

    def _record_d2h_elapsed(self, record: _TensorRecord) -> None:
        with record.lock:
            if record.d2h_time_recorded:
                return
            record.d2h_time_recorded = True
            start_ev = record.d2h_start_event
            end_ev = record.d2h_end_event
        if start_ev is not None and end_ev is not None:
            elapsed = self._runtime().event_elapsed_s(start_ev, end_ev)
            with self._stats_lock:
                self.stats.d2h_time_s += elapsed

    def _reap_completed_h2d(self, *, wait: bool) -> None:
        backend = self._runtime()
        with self._reap_lock:
            while self._inflight_h2d_releases:
                item = self._inflight_h2d_releases[0]
                if not wait and not backend.event_query(item.h2d_end_event):
                    break
                self._inflight_h2d_releases.popleft()
                if wait:
                    backend.event_synchronize(item.h2d_end_event)
                h2d_elapsed = backend.event_elapsed_s(item.h2d_start_event, item.h2d_end_event)
                if item.d2h_end_event is not None:
                    self._record_d2h_elapsed(item.record)
                item.h2d_staging = None
                with self._stats_lock:
                    self.stats.h2d_time_s += h2d_elapsed
                    self._live_pinned -= item.staging_bytes
                    self._note_host_locked()

    def _encode_buffer(self, codec: Any, pinned: Any, numel: int) -> Any:
        if hasattr(codec, "encode_from_ptr") and hasattr(pinned, "data_ptr"):
            return codec.encode_from_ptr(int(pinned.data_ptr()), numel)
        return codec.encode(_bf16_to_u16(pinned))

    def _decode_into_buffer(self, codec: Any, block: Any, staging: Any, numel: int) -> None:
        if hasattr(codec, "decode_into_ptr") and hasattr(staging, "data_ptr"):
            codec.decode_into_ptr(block, int(staging.data_ptr()), numel)
            return
        values = codec.decode(block)
        raw = values.tobytes()
        backend = self._runtime()
        cpu = backend.torch.frombuffer(bytearray(raw), dtype=backend.torch.uint16)
        staging.view(backend.torch.uint16).reshape(-1).copy_(cpu)

    def _enqueue_h2d(
        self,
        record: _TensorRecord,
        staging: Any,
        *,
        wait_d2h_event: Any = None,
    ) -> _RestoredPayload:
        backend = self._runtime()
        h2d_stream = self._h2d_stream(record.device)
        with self._h2d_enqueue_lock:
            with backend.device_context(record.device), backend.stream_context(h2d_stream):
                if wait_d2h_event is not None:
                    backend.wait_event(h2d_stream, wait_d2h_event)
                gpu_tensor = backend.empty_device(record.shape, record.dtype, record.device)
                h2d_start = backend.create_event()
                h2d_end = backend.create_event()
                backend.record_event(h2d_start, h2d_stream)
                backend.copy_async(gpu_tensor, staging)
                backend.record_event(h2d_end, h2d_stream)
        return _RestoredPayload(
            record=record,
            gpu_tensor=gpu_tensor,
            h2d_start_event=h2d_start,
            h2d_end_event=h2d_end,
            h2d_staging=staging,
            staging_bytes=record.raw_bytes,
            d2h_end_event=wait_d2h_event,
        )

    def _run_encode(self, record: _TensorRecord) -> None:
        with record.lock:
            if record.encode_state != "queued":
                return
            record.encode_state = "encoding"
            pinned = record.pinned
            d2h_end = record.d2h_end_event
        backend = self._runtime()
        try:
            backend.event_synchronize(d2h_end)
            self._record_d2h_elapsed(record)
            codec = self._codec()
            encode_start = time.perf_counter()
            block = self._encode_buffer(codec, pinned, record.numel)
            encode_elapsed = time.perf_counter() - encode_start
        except BaseException as exc:
            with record.lock:
                record.pinned = None
                record.encode_state = "error"
                record.encode_error = exc
                record.encode_done.set()
            with self._stats_lock:
                self._live_pinned -= record.raw_bytes
                self._note_host_locked()
            return

        stored = int(block.compressed_bytes)
        with record.lock:
            record.block = block
            record.stored_bytes = stored
            record.pinned = None
            record.encode_state = "encoded"
            record.encode_done.set()

        header = ADAC_HEADER_SIZE
        nbits = int(block.metadata.get("nbits", 0))
        with self._stats_lock:
            self._live_pinned -= record.raw_bytes
            self._live_compressed += stored
            self._note_host_locked()
            self.stats.encode_time_s += encode_elapsed
            self.stats.adacode_tensors += 1
            self.stats.compressed_bytes += stored
            self.stats.header_bytes += header
            self.stats.payload_bytes += stored - header
            self.stats.nbits_counts[nbits] = self.stats.nbits_counts.get(nbits, 0) + 1
            if block.raw_fallback:
                self.stats.raw_fallback_tensors += 1
            self._remember_block_locked(block, record.raw_bytes)

    def _run_restore(self, record: _TensorRecord) -> None:
        run_inline_encode = False
        bypassed_pinned: Any = None
        with record.lock:
            if record.encode_state == "raw_only":
                bypassed_pinned = record.pinned
                record.pinned = None
            elif record.encode_state == "queued":
                if self.bypass_unstarted_encode:
                    record.encode_state = "bypassed"
                    record.encode_done.set()
                    bypassed_pinned = record.pinned
                    record.pinned = None
                else:
                    run_inline_encode = True

        if bypassed_pinned is not None:
            if record.encode_state == "bypassed":
                with self._stats_lock:
                    self.stats.raw_tensors += 1
                    self.stats.compressed_bytes += record.raw_bytes
                    self.stats.payload_bytes += record.raw_bytes
                    self.stats.encode_bypassed_tensors += 1
            try:
                payload = self._enqueue_h2d(record, bypassed_pinned, wait_d2h_event=record.d2h_end_event)
            except BaseException as exc:
                with self._stats_lock:
                    self._live_pinned -= record.raw_bytes
                    self._note_host_locked()
                record.handle.mark_error(exc)
                return
            record.handle.mark_ready(payload)
            return

        if run_inline_encode:
            self._run_encode(record)

        record.encode_done.wait()
        with record.lock:
            if record.encode_state == "error":
                assert record.encode_error is not None
                record.handle.mark_error(record.encode_error)
                return
            if record.encode_state == "cancelled":
                record.handle.mark_error(RuntimeError(f"handle {record.index} cancelled on context exit"))
                return
            if record.encode_state == "bypassed":
                bypassed_pinned = record.pinned
                record.pinned = None
            block = record.block
            stored = record.stored_bytes
            record.block = None

        if block is None:
            record.handle.mark_error(RuntimeError(f"handle {record.index} missing encoded block"))
            return

        backend = self._runtime()
        staging_accounted = False
        compressed_accounted = True
        try:
            staging = backend.empty_pinned(record.shape, record.dtype, self.pin_memory)
            with self._stats_lock:
                self._live_pinned += record.raw_bytes
                self._note_host_locked()
            staging_accounted = True

            codec = self._codec()
            decode_start = time.perf_counter()
            self._decode_into_buffer(codec, block, staging, record.numel)
            decode_elapsed = time.perf_counter() - decode_start
            del block

            with self._stats_lock:
                self.stats.decode_time_s += decode_elapsed
                self._live_compressed -= stored
                self._note_host_locked()
            compressed_accounted = False

            payload = self._enqueue_h2d(record, staging)
        except BaseException as exc:
            with self._stats_lock:
                if staging_accounted:
                    self._live_pinned -= record.raw_bytes
                if compressed_accounted:
                    self._live_compressed -= stored
                self._note_host_locked()
            record.handle.mark_error(exc)
            return

        record.handle.mark_ready(payload)

    def _schedule_restore(self, index: int, is_demand: bool) -> None:
        record = self._records[index]
        raw_pinned: Any = None
        with record.lock:
            if record.encode_state == "raw_only":
                raw_pinned = record.pinned
                record.pinned = None
        if raw_pinned is not None:
            try:
                payload = self._enqueue_h2d(record, raw_pinned, wait_d2h_event=record.d2h_end_event)
            except BaseException as exc:
                with self._stats_lock:
                    self._live_pinned -= record.raw_bytes
                    self._note_host_locked()
                record.handle.mark_error(exc)
                return
            record.handle.mark_ready(payload)
            return

        assert self._pool is not None
        priority = PRIORITY_DEMAND_DECODE if is_demand else PRIORITY_PREFETCH_DECODE

        def on_start(queue_wait_s: float) -> None:
            with self._stats_lock:
                self.stats.decode_queue_wait_s += queue_wait_s

        self._pool.submit(priority, lambda: self._run_restore(record), on_start=on_start)

    def _pack(self, tensor: Any) -> tuple[str, Any]:
        backend = self._runtime()
        if not isinstance(tensor, backend.torch.Tensor):
            return ("passthrough", tensor)
        if not backend.is_cuda_tensor(tensor):
            with self._stats_lock:
                self.stats.skipped_non_cuda += 1
            return ("passthrough", tensor)
        ptr = int(tensor.untyped_storage().data_ptr())
        if ptr in self._param_ptrs:
            with self._stats_lock:
                self.stats.skipped_parameters += 1
            return ("passthrough", tensor)

        self._reap_completed_h2d(wait=False)

        raw_bytes = int(tensor.numel() * tensor.element_size())
        shape = tuple(int(dim) for dim in tensor.shape)
        numel = int(tensor.numel())
        device = tensor.device
        dtype = tensor.dtype

        compute_stream = backend.current_stream(device)
        d2h_stream = self._d2h_stream(device)
        source = tensor.detach().contiguous()

        with backend.device_context(device):
            backend.wait_stream(d2h_stream, compute_stream)
            with backend.stream_context(d2h_stream):
                pinned = backend.empty_pinned(shape, dtype, self.pin_memory)
                d2h_start = backend.create_event()
                d2h_end = backend.create_event()
                backend.record_event(d2h_start, d2h_stream)
                backend.copy_async(pinned, source)
                backend.record_event(d2h_end, d2h_stream)
            backend.record_stream(source, d2h_stream)

        should_encode = (
            self.mode == "async_adacode"
            and backend.is_bf16(tensor)
            and numel >= self.min_elements
        )
        handle = self._scheduler.register()
        record = _TensorRecord(
            index=handle.index,
            handle=handle,
            shape=shape,
            dtype=dtype,
            device=device,
            numel=numel,
            raw_bytes=raw_bytes,
            d2h_start_event=d2h_start,
            d2h_end_event=d2h_end,
            lock=threading.Lock(),
            encode_done=threading.Event(),
            encode_state="queued" if should_encode else "raw_only",
            pinned=pinned,
        )
        self._records[handle.index] = record

        with self._stats_lock:
            self.stats.packed_tensors += 1
            self.stats.raw_bytes += raw_bytes
            self.stats.gpu_to_cpu_bytes += raw_bytes
            self._live_pinned += raw_bytes
            self._note_host_locked()
            if not should_encode:
                self.stats.raw_tensors += 1
                self.stats.compressed_bytes += raw_bytes
                self.stats.payload_bytes += raw_bytes

        if should_encode:
            assert self._pool is not None

            def on_start(queue_wait_s: float) -> None:
                with self._stats_lock:
                    self.stats.encode_queue_wait_s += queue_wait_s

            self._pool.submit(PRIORITY_ENCODE, lambda: self._run_encode(record), on_start=on_start)
        else:
            record.encode_done.set()

        return ("async", handle.index)

    def _unpack(self, packed: tuple[str, Any]) -> Any:
        kind, payload = packed
        if kind == "passthrough":
            return payload

        backend = self._runtime()
        self._reap_completed_h2d(wait=False)

        index = int(payload)
        record = self._records[index]
        handle, was_scheduled = self._scheduler.request_with_priority(index, self._schedule_restore)
        ready_now = was_scheduled and handle.is_ready()

        wait_start = time.perf_counter()
        restored: _RestoredPayload = handle.wait()
        wait_elapsed = 0.0 if ready_now else (time.perf_counter() - wait_start)

        compute_stream = backend.current_stream(record.device)
        backend.wait_event(compute_stream, restored.h2d_end_event)
        gpu_tensor = restored.gpu_tensor
        backend.record_stream(gpu_tensor, compute_stream)
        restored.gpu_tensor = None
        handle.clear_value()
        record.consumed = True

        with self._reap_lock:
            self._inflight_h2d_releases.append(restored)

        with self._stats_lock:
            self.stats.unpacked_tensors += 1
            self.stats.cpu_to_gpu_bytes += record.raw_bytes
            self.stats.prefetch_requests += 1
            if ready_now:
                self.stats.prefetch_hits += 1
            else:
                self.stats.prefetch_waits += 1
                self.stats.deadline_wait_s += wait_elapsed

        return gpu_tensor

    def _synchronize_streams(self) -> None:
        backend = self._runtime()
        with self._stream_lock:
            streams = list(self._d2h_streams.values()) + list(self._h2d_streams.values())
        for stream in streams:
            backend.stream_synchronize(stream)

    def reset_measurements(self) -> None:
        """Wait for outstanding async work, verify host buffers drained, then reset counters."""
        if self._pool is not None:
            self._pool.wait_idle()
        self._synchronize_streams()
        self._reap_completed_h2d(wait=True)
        with self._stats_lock:
            if self._live_pinned or self._live_compressed:
                raise RuntimeError("cannot reset while offloaded activations are still live")
            self.stats = AsyncOffloadStats(prefetch_depth=self.prefetch_depth)
        self.block_metadata.clear()
        self._records.clear()
        self._scheduler.reset()

    def _cleanup_unconsumed_records(self) -> None:
        for record in list(self._records.values()):
            if record.handle.is_ready():
                try:
                    value = record.handle.wait()
                except BaseException:
                    value = None
                if isinstance(value, _RestoredPayload):
                    value.gpu_tensor = None
                    value.h2d_staging = None
                    with self._stats_lock:
                        self._live_pinned -= value.staging_bytes
                        self._note_host_locked()
                record.handle.clear_value()

            with record.lock:
                if record.pinned is not None:
                    record.pinned = None
                    with self._stats_lock:
                        self._live_pinned -= record.raw_bytes
                        self._note_host_locked()
                if record.block is not None:
                    stored = record.stored_bytes
                    record.block = None
                    record.stored_bytes = 0
                    with self._stats_lock:
                        self._live_compressed -= stored
                        self._note_host_locked()

        self._records.clear()
        self._scheduler.reset()

    def __enter__(self) -> "AsyncCudaAdaCodeOffload":
        self._refresh_parameter_ptrs()
        backend = self._runtime()
        backend.require_cuda()
        self._pool = PriorityWorkerPool(max_workers=self.max_workers)
        self._ctx = backend.saved_tensors_hooks(self._pack, self._unpack)
        self._ctx.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        try:
            if self._ctx is not None:
                self._ctx.__exit__(exc_type, exc, traceback)
                self._ctx = None
        finally:
            for record in list(self._records.values()):
                with record.lock:
                    if record.encode_state == "queued":
                        record.encode_state = "cancelled"
                        record.encode_done.set()
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None
            if self._backend is not None or self._d2h_streams or self._h2d_streams:
                self._synchronize_streams()
                self._reap_completed_h2d(wait=True)
            self._cleanup_unconsumed_records()
