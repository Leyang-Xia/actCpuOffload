"""Asynchronous CUDA saved-tensor offload with C++17 host store and 2-stage prefetch."""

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
    PrefetchScheduler,
    PriorityWorkerPool,
)
from .cuda_adacode import OffloadStats, _bf16_to_u16
from .device_backend import (
    AscendNpuRuntimeBackend,
    CpuRuntimeBackend,
    _normalize_device_type_spec,
    is_npu_available,
    resolve_cuda_preferred_device_type,
    resolve_device_type,
)
from .pinned_staging import PinnedBufferHandle, PinnedStagingPool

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
    dedup_hits: int = 0
    dedup_saved_bytes: int = 0
    staging_pool_hits: int = 0
    staging_pool_misses: int = 0
    staging_backpressure_waits: int = 0
    arena_peak_committed_bytes: int = 0
    arena_peak_payload_bytes: int = 0
    arena_overflow_count: int = 0
    h2d_overlap_hits: int = 0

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
            "dedup_hits": self.dedup_hits,
            "dedup_saved_bytes": self.dedup_saved_bytes,
            "staging_pool_hits": self.staging_pool_hits,
            "h2d_overlap_hits": self.h2d_overlap_hits,
        }

    def as_dict(self) -> dict[str, Any]:
        result = super().as_dict()
        result["prefetch_hit_rate"] = self.prefetch_hit_rate
        return result


class _CudaRuntimeBackend:
    """Thin wrapper around PyTorch CUDA primitives so logic can also be tested without CUDA."""

    default_device_type = "cuda"

    def __init__(self, torch_mod: Any = None) -> None:
        if torch_mod is None:
            import torch

            torch_mod = torch
        self.torch = torch_mod

    def require_device(self) -> None:
        self.require_cuda()

    def require_cuda(self) -> None:
        if not self.torch.cuda.is_available():
            raise RuntimeError("CUDA is required for AsyncCudaAdaCodeOffload")

    def is_device_tensor(self, tensor: Any) -> bool:
        return self.is_cuda_tensor(tensor)

    def is_cuda_tensor(self, tensor: Any) -> bool:
        return isinstance(tensor, self.torch.Tensor) and tensor.device.type == "cuda"

    def is_bf16(self, tensor: Any) -> bool:
        return tensor.dtype == self.torch.bfloat16

    def current_stream(self, device: Any) -> Any:
        return self.torch.cuda.current_stream(device)

    def create_stream(self, device: Any) -> Any:
        return self.torch.cuda.Stream(device=device)

    def create_event(self, enable_timing: bool = False) -> Any:
        return self.torch.cuda.Event(enable_timing=bool(enable_timing))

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
        if event is not None:
            stream.wait_event(event)

    def record_event(self, event: Any, stream: Any) -> None:
        event.record(stream)

    def event_query(self, event: Any) -> bool:
        if event is None:
            return True
        return bool(event.query())

    def event_synchronize(self, event: Any) -> None:
        if event is not None:
            event.synchronize()

    def host_synchronize_event(self, event: Any) -> None:
        self.event_synchronize(event)

    def event_elapsed_s(self, start_event: Any, end_event: Any) -> float:
        return max(0.0, float(start_event.elapsed_time(end_event)) / 1000.0)

    def stream_synchronize(self, stream: Any) -> None:
        if stream is not None:
            stream.synchronize()

    def saved_tensors_hooks(self, pack: Any, unpack: Any) -> Any:
        return self.torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def _make_storage_weakref(tensor: Any) -> Any:
    try:
        from torch.multiprocessing.reductions import StorageWeakRef

        return StorageWeakRef(tensor.untyped_storage())
    except Exception:
        return None


@dataclass
class _Stage1Ready:
    """CPU-side restored/bypassed host staging ready for main-thread H2D (Stage 2)."""

    staging_handle: PinnedBufferHandle | None
    staging_bytes: int
    wait_d2h_event: Any = None


@dataclass
class _RestoredPayload:
    """GPU tensor and in-flight H2D staging lifetime guard."""

    record: "_TensorRecord"
    gpu_tensor: Any
    h2d_start_event: Any
    h2d_end_event: Any
    h2d_staging_handle: PinnedBufferHandle | None
    staging_bytes: int
    d2h_start_event: Any = None
    d2h_end_event: Any = None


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
    key_hash: int
    d2h_start_event: Any
    d2h_end_event: Any
    lock: threading.Lock
    encode_done: threading.Event
    encode_state: str  # raw_only | d2h_inflight | queued | encoding | encoded | bypassed | cancelled | error
    pinned_handle: PinnedBufferHandle | None = None
    block: Any = None
    slot_id: int = 0
    stored_bytes: int = 0
    encode_error: BaseException | None = None
    d2h_time_recorded: bool = False
    consumed: bool = False
    remaining_unpacks: int = 1
    storage_ref: Any = None
    dedup_key: tuple[Any, ...] | None = None
    native_encode_job_id: int = 0
    native_encode_wait_started: bool = False
    native_decode_job_id: int = 0
    is_demand_requested: bool = False
    stage2_payload: _RestoredPayload | None = None
    cached_gpu_tensor: Any = None


class _PoolCoordinator:
    """Adapter exposing ``wait_idle()`` over D2H watcher, NativeHostStore, reaper, and Python pool."""

    def __init__(self, owner: "AsyncCudaAdaCodeOffload") -> None:
        self._owner = owner

    def wait_idle(self) -> None:
        self._owner._wait_async_idle()


class AsyncCudaAdaCodeOffload:
    """Overlap D2H + C++17 AdaCode encode with forward and 2-stage split prefetch in backward."""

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
        dedup_storage: bool = True,
        staging_budget_bytes: int = 0,
        enable_event_timing: bool = False,
        nt_store_policy: str | None = None,
        use_nt_stores: bool | None = None,
        nt_store_llc_bytes: int = 0,
        use_native_store: bool = True,
        device_type: str = "auto",
        _backend: Any = None,
        _codec: Any = None,
    ) -> None:
        if mode not in ASYNC_MODES:
            raise ValueError(f"mode must be one of {ASYNC_MODES}")
        from ..codecs.native_runtime import normalize_nt_store_policy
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
        self.dedup_storage = bool(dedup_storage)
        self.staging_budget_bytes = max(0, int(staging_budget_bytes))
        self.enable_event_timing = bool(enable_event_timing)
        self.nt_store_policy = normalize_nt_store_policy(nt_store_policy, use_nt_stores)
        self.use_nt_stores = self.nt_store_policy == "on"
        self.nt_store_llc_bytes = max(0, int(nt_store_llc_bytes))
        self.use_native_store = bool(use_native_store)
        self.device_type = _normalize_device_type_spec(device_type)
        self._backend = _backend
        self.codec: Any = _codec
        self.stats = AsyncOffloadStats(prefetch_depth=self.prefetch_depth)
        self.block_metadata: list[dict[str, Any]] = []
        self._param_ptrs: set[int] = set()
        self._ctx: Any = None
        self._py_pool: PriorityWorkerPool | None = None
        self._pool: _PoolCoordinator | None = None
        self._store: Any = None
        self._staging_pool: PinnedStagingPool | None = None
        self._scheduler = self._new_scheduler()
        self._records: dict[int, _TensorRecord] = {}
        self._dedup_map: dict[tuple[Any, ...], _TensorRecord] = {}
        self._inflight_h2d_releases: deque[_RestoredPayload] = deque()
        self._d2h_streams: dict[Any, Any] = {}
        self._h2d_streams: dict[Any, Any] = {}
        self._event_pool: deque[Any] = deque()

        self._stats_lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._codec_lock = threading.Lock()
        self._event_pool_lock = threading.Lock()
        self._h2d_enqueue_lock = threading.Lock()
        self._reap_lock = threading.Lock()

        self._d2h_cond = threading.Condition()
        self._pending_d2h_q: deque[_TensorRecord] = deque()
        self._d2h_active_count = 0
        self._stop_watcher = False
        self._d2h_watcher: threading.Thread | None = None

        self._reaper_cond = threading.Condition()
        self._inflight_native_encodes: deque[_TensorRecord] = deque()
        self._reaper_active_count = 0
        self._stop_reaper = False
        self._shutting_down = False
        self._encode_reaper: threading.Thread | None = None

        self._use_native_store_active = False
        self._live_pinned = 0
        self._live_compressed = 0

    def _new_scheduler(self) -> PrefetchScheduler:
        return PrefetchScheduler(prefetch_depth=self.prefetch_depth)

    def _runtime(self) -> Any:
        if self._backend is None:
            resolved = resolve_cuda_preferred_device_type(
                self.device_type,
                model=self.model,
                npu_probe=is_npu_available,
            )
            if resolved == "npu":
                self._backend = AscendNpuRuntimeBackend()
            elif resolved == "cpu":
                self._backend = CpuRuntimeBackend()
            else:
                self._backend = _CudaRuntimeBackend()
        return self._backend

    def _is_real_cuda_backend(self) -> bool:
        return isinstance(self._runtime(), (_CudaRuntimeBackend, AscendNpuRuntimeBackend))

    def _timing_enabled(self) -> bool:
        return self.enable_event_timing or not self._is_real_cuda_backend()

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

    def _acquire_event(self) -> Any:
        backend = self._runtime()
        if self._is_real_cuda_backend():
            with self._event_pool_lock:
                if self._event_pool:
                    return self._event_pool.pop()
            return backend.create_event(enable_timing=self.enable_event_timing)
        return backend.create_event()

    def _release_event(self, ev: Any) -> None:
        if ev is None or not self._is_real_cuda_backend():
            return
        with self._event_pool_lock:
            if len(self._event_pool) < 4096:
                self._event_pool.append(ev)

    def _release_pinned_handle(self, handle: PinnedBufferHandle | None) -> None:
        if handle is None:
            return
        if self._staging_pool is not None:
            self._staging_pool.release(handle)
        else:
            handle.tensor = None
            handle.backing = None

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

    def _remember_block_locked(
        self,
        *,
        raw_bytes: int,
        stored_bytes: int,
        nbits: int,
        raw_fallback: bool,
        num_exceptions: int,
    ) -> None:
        if not self.record_metadata:
            return
        self.block_metadata.append(
            {
                "raw_bytes": raw_bytes,
                "compressed_bytes": stored_bytes,
                "header_bytes": ADAC_HEADER_SIZE,
                "nbits": nbits,
                "raw_fallback": raw_fallback,
                "num_exceptions": num_exceptions,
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
        if start_ev is not None and end_ev is not None and self._timing_enabled():
            elapsed = self._runtime().event_elapsed_s(start_ev, end_ev)
            with self._stats_lock:
                self.stats.d2h_time_s += elapsed

    def _finalize_reaped_h2d(self, item: _RestoredPayload, backend: Any) -> None:
        h2d_elapsed = 0.0
        if item.h2d_start_event is not None and item.h2d_end_event is not None and self._timing_enabled():
            h2d_elapsed = backend.event_elapsed_s(item.h2d_start_event, item.h2d_end_event)
        if item.d2h_end_event is not None:
            self._record_d2h_elapsed(item.record)
        self._release_pinned_handle(item.h2d_staging_handle)
        item.h2d_staging_handle = None
        self._release_event(item.h2d_start_event)
        self._release_event(item.h2d_end_event)
        self._release_event(item.d2h_start_event)
        self._release_event(item.d2h_end_event)
        item.h2d_start_event = None
        item.h2d_end_event = None
        item.d2h_start_event = None
        item.d2h_end_event = None
        with self._stats_lock:
            self.stats.h2d_time_s += h2d_elapsed
            self._live_pinned -= item.staging_bytes
            self._note_host_locked()

    def _reap_completed_h2d(self, *, wait: bool) -> None:
        backend = self._runtime()
        reaped: list[_RestoredPayload] = []
        with self._reap_lock:
            while self._inflight_h2d_releases:
                item = self._inflight_h2d_releases[0]
                if not wait and not backend.event_query(item.h2d_end_event):
                    break
                self._inflight_h2d_releases.popleft()
                if wait:
                    backend.event_synchronize(item.h2d_end_event)
                reaped.append(item)
        for item in reaped:
            self._finalize_reaped_h2d(item, backend)

    def _reap_one_oldest_h2d(self) -> bool:
        backend = self._runtime()
        with self._reap_lock:
            if not self._inflight_h2d_releases:
                return False
            item = self._inflight_h2d_releases.popleft()
            backend.event_synchronize(item.h2d_end_event)
        self._finalize_reaped_h2d(item, backend)
        return True

    def _on_staging_backpressure(self) -> None:
        self._reap_completed_h2d(wait=False)
        self._reap_one_oldest_h2d()

    def _encode_buffer(self, codec: Any, pinned_tensor: Any, numel: int) -> Any:
        if hasattr(codec, "encode_from_ptr") and hasattr(pinned_tensor, "data_ptr"):
            return codec.encode_from_ptr(int(pinned_tensor.data_ptr()), numel)
        return codec.encode(_bf16_to_u16(pinned_tensor))

    def _decode_into_buffer(self, codec: Any, block: Any, staging_tensor: Any, numel: int) -> None:
        if hasattr(codec, "decode_into_ptr") and hasattr(staging_tensor, "data_ptr"):
            codec.decode_into_ptr(block, int(staging_tensor.data_ptr()), numel)
            return
        values = codec.decode(block)
        raw = values.tobytes()
        backend = self._runtime()
        cpu = backend.torch.frombuffer(bytearray(raw), dtype=backend.torch.uint16)
        staging_tensor.view(backend.torch.uint16).reshape(-1).copy_(cpu)

    def _enqueue_h2d(
        self,
        record: _TensorRecord,
        staging_handle: PinnedBufferHandle,
        staging_bytes: int,
        *,
        wait_d2h_event: Any = None,
    ) -> _RestoredPayload:
        backend = self._runtime()
        h2d_stream = self._h2d_stream(record.device)
        h2d_start = self._acquire_event() if self._timing_enabled() else None
        h2d_end = self._acquire_event()
        with self._h2d_enqueue_lock:
            with backend.device_context(record.device), backend.stream_context(h2d_stream):
                if wait_d2h_event is not None:
                    backend.wait_event(h2d_stream, wait_d2h_event)
                gpu_tensor = backend.empty_device(record.shape, record.dtype, record.device)
                if h2d_start is not None:
                    backend.record_event(h2d_start, h2d_stream)
                backend.copy_async(gpu_tensor, staging_handle.tensor)
                backend.record_event(h2d_end, h2d_stream)
        return _RestoredPayload(
            record=record,
            gpu_tensor=gpu_tensor,
            h2d_start_event=h2d_start,
            h2d_end_event=h2d_end,
            h2d_staging_handle=staging_handle,
            staging_bytes=staging_bytes,
            d2h_start_event=record.d2h_start_event if wait_d2h_event is not None else None,
            d2h_end_event=wait_d2h_event,
        )

    def _d2h_watcher_loop(self) -> None:
        backend = self._runtime()
        while True:
            batch: list[_TensorRecord] = []
            with self._d2h_cond:
                while not self._pending_d2h_q and not self._stop_watcher:
                    self._d2h_cond.wait()
                if self._stop_watcher and not self._pending_d2h_q:
                    return
                q_len = len(self._pending_d2h_q)
                not_ready = False
                for _ in range(q_len):
                    rec = self._pending_d2h_q[0]
                    with rec.lock:
                        state = rec.encode_state
                        d2h_end_ev = rec.d2h_end_event
                    if state != "d2h_inflight" or d2h_end_ev is None:
                        self._pending_d2h_q.popleft()
                        continue
                    if backend.event_query(d2h_end_ev):
                        self._pending_d2h_q.popleft()
                        batch.append(rec)
                    else:
                        not_ready = True
                        break
                if batch:
                    self._d2h_active_count += len(batch)
                elif not_ready and not self._stop_watcher:
                    self._d2h_cond.wait(timeout=0.0002)
                    continue

            if not batch:
                continue

            try:
                for rec in batch:
                    self._record_d2h_elapsed(rec)
                    submit_py = False
                    release_d2h_events = False
                    with rec.lock:
                        if rec.encode_state != "d2h_inflight":
                            continue
                        if self._shutting_down:
                            rec.encode_state = "cancelled"
                            rec.encode_done.set()
                            continue
                        rec.encode_state = "queued"
                        release_d2h_events = True
                        if self._use_native_store_active:
                            assert self._store is not None
                            assert rec.pinned_handle is not None
                            job_id = self._store.submit_encode(
                                rec.key_hash,
                                rec.pinned_handle.data_ptr(),
                                rec.numel,
                                score=float(-rec.index),
                            )
                            rec.native_encode_job_id = job_id
                            with self._reaper_cond:
                                self._inflight_native_encodes.append(rec)
                                self._reaper_cond.notify()
                        else:
                            submit_py = True

                    if release_d2h_events:
                        with rec.lock:
                            d2h_start_ev = rec.d2h_start_event
                            d2h_end_ev = rec.d2h_end_event
                            rec.d2h_start_event = None
                            rec.d2h_end_event = None
                        self._release_event(d2h_start_ev)
                        self._release_event(d2h_end_ev)

                    if submit_py:
                        assert self._py_pool is not None

                        def on_start(queue_wait_s: float) -> None:
                            with self._stats_lock:
                                self.stats.encode_queue_wait_s += queue_wait_s

                        self._py_pool.submit(
                            PRIORITY_ENCODE,
                            lambda r=rec: self._run_py_encode(r),
                            on_start=on_start,
                        )
            finally:
                with self._d2h_cond:
                    self._d2h_active_count -= len(batch)
                    self._d2h_cond.notify_all()

    def _encode_reaper_loop(self) -> None:
        while True:
            with self._reaper_cond:
                while not self._inflight_native_encodes and not self._stop_reaper:
                    self._reaper_cond.wait()
                if self._stop_reaper and not self._inflight_native_encodes:
                    return
                rec = self._inflight_native_encodes.popleft()
                self._reaper_active_count += 1

            try:
                job_id = 0
                with rec.lock:
                    job_id = rec.native_encode_job_id
                    if job_id != 0:
                        rec.native_encode_wait_started = True
                if job_id == 0:
                    continue

                assert self._store is not None
                res = self._store.wait_encode(job_id)

                if res.status == self._store.STATUS_COMPLETED:
                    with rec.lock:
                        pinned_h = rec.pinned_handle
                        rec.pinned_handle = None
                        rec.slot_id = res.slot_id
                        rec.stored_bytes = int(res.stored_bytes)
                        rec.native_encode_job_id = 0
                        rec.encode_state = "encoded"
                    self._release_pinned_handle(pinned_h)
                    with self._stats_lock:
                        self._live_pinned -= rec.raw_bytes
                        self._live_compressed += int(res.stored_bytes)
                        self._note_host_locked()
                        self.stats.encode_time_s += res.encode_time_s
                        self.stats.encode_queue_wait_s += res.queue_wait_s
                        self.stats.adacode_tensors += 1
                        self.stats.compressed_bytes += int(res.stored_bytes)
                        self.stats.header_bytes += ADAC_HEADER_SIZE
                        self.stats.payload_bytes += int(res.stored_bytes) - ADAC_HEADER_SIZE
                        self.stats.nbits_counts[res.nbits] = self.stats.nbits_counts.get(res.nbits, 0) + 1
                        if res.raw_fallback:
                            self.stats.raw_fallback_tensors += 1
                        self._remember_block_locked(
                            raw_bytes=rec.raw_bytes,
                            stored_bytes=int(res.stored_bytes),
                            nbits=res.nbits,
                            raw_fallback=res.raw_fallback,
                            num_exceptions=res.num_exceptions,
                        )
                    rec.encode_done.set()
                elif res.status == self._store.STATUS_CANCELLED:
                    pinned_to_drop: PinnedBufferHandle | None = None
                    with rec.lock:
                        rec.native_encode_job_id = 0
                        if self._shutting_down:
                            pinned_to_drop = rec.pinned_handle
                            rec.pinned_handle = None
                            rec.encode_state = "cancelled"
                        else:
                            rec.encode_state = "bypassed"
                    if pinned_to_drop is not None:
                        self._release_pinned_handle(pinned_to_drop)
                        with self._stats_lock:
                            self._live_pinned -= rec.raw_bytes
                            self._note_host_locked()
                    rec.encode_done.set()
                else:
                    with rec.lock:
                        pinned_h = rec.pinned_handle
                        rec.pinned_handle = None
                        rec.native_encode_job_id = 0
                        rec.encode_state = "error"
                        rec.encode_error = RuntimeError(f"NativeHostStore encode failed (status={res.status})")
                    self._release_pinned_handle(pinned_h)
                    with self._stats_lock:
                        self._live_pinned -= rec.raw_bytes
                        self._note_host_locked()
                    rec.encode_done.set()
            finally:
                with self._reaper_cond:
                    self._reaper_active_count -= 1
                    self._reaper_cond.notify_all()

    def _run_py_encode(self, record: _TensorRecord) -> None:
        with record.lock:
            if record.encode_state not in ("d2h_inflight", "queued"):
                return
            need_d2h_sync = record.encode_state == "d2h_inflight"
            record.encode_state = "encoding"
            pinned_h = record.pinned_handle
            d2h_end = record.d2h_end_event

        backend = self._runtime()
        try:
            if need_d2h_sync and d2h_end is not None:
                backend.event_synchronize(d2h_end)
                self._record_d2h_elapsed(record)
            codec = self._codec()
            assert pinned_h is not None
            encode_start = time.perf_counter()
            block = self._encode_buffer(codec, pinned_h.tensor, record.numel)
            encode_elapsed = time.perf_counter() - encode_start
        except BaseException as exc:
            with record.lock:
                record.pinned_handle = None
                record.encode_state = "error"
                record.encode_error = exc
            self._release_pinned_handle(pinned_h)
            with self._stats_lock:
                self._live_pinned -= record.raw_bytes
                self._note_host_locked()
            record.encode_done.set()
            return

        stored = int(block.compressed_bytes)
        with record.lock:
            record.block = block
            record.stored_bytes = stored
            record.pinned_handle = None
            d2h_start_ev = record.d2h_start_event
            d2h_end_ev = record.d2h_end_event
            record.d2h_start_event = None
            record.d2h_end_event = None
            record.encode_state = "encoded"

        self._release_pinned_handle(pinned_h)
        self._release_event(d2h_start_ev)
        self._release_event(d2h_end_ev)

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
            self._remember_block_locked(
                raw_bytes=record.raw_bytes,
                stored_bytes=stored,
                nbits=nbits,
                raw_fallback=bool(block.raw_fallback),
                num_exceptions=int(block.metadata.get("num_exceptions", 0)),
            )
        record.encode_done.set()

    def _run_native_encode_inline(self, record: _TensorRecord) -> None:
        with record.lock:
            if record.encode_state != "d2h_inflight":
                return
            record.encode_state = "encoding"
            pinned_h = record.pinned_handle
            d2h_end = record.d2h_end_event
            d2h_start = record.d2h_start_event

        backend = self._runtime()
        try:
            if d2h_end is not None:
                backend.event_synchronize(d2h_end)
                self._record_d2h_elapsed(record)
            assert self._store is not None
            assert pinned_h is not None
            res = self._store.encode_sync(record.key_hash, pinned_h.data_ptr(), record.numel)
        except BaseException as exc:
            with record.lock:
                record.pinned_handle = None
                record.encode_state = "error"
                record.encode_error = exc
            self._release_pinned_handle(pinned_h)
            with self._stats_lock:
                self._live_pinned -= record.raw_bytes
                self._note_host_locked()
            record.encode_done.set()
            return

        with record.lock:
            record.slot_id = res.slot_id
            record.stored_bytes = int(res.stored_bytes)
            record.pinned_handle = None
            record.d2h_start_event = None
            record.d2h_end_event = None
            record.encode_state = "encoded"

        self._release_pinned_handle(pinned_h)
        self._release_event(d2h_start)
        self._release_event(d2h_end)

        with self._stats_lock:
            self._live_pinned -= record.raw_bytes
            self._live_compressed += int(res.stored_bytes)
            self._note_host_locked()
            self.stats.encode_time_s += res.encode_time_s
            self.stats.adacode_tensors += 1
            self.stats.compressed_bytes += int(res.stored_bytes)
            self.stats.header_bytes += ADAC_HEADER_SIZE
            self.stats.payload_bytes += int(res.stored_bytes) - ADAC_HEADER_SIZE
            self.stats.nbits_counts[res.nbits] = self.stats.nbits_counts.get(res.nbits, 0) + 1
            if res.raw_fallback:
                self.stats.raw_fallback_tensors += 1
            self._remember_block_locked(
                raw_bytes=record.raw_bytes,
                stored_bytes=int(res.stored_bytes),
                nbits=res.nbits,
                raw_fallback=res.raw_fallback,
                num_exceptions=res.num_exceptions,
            )
        record.encode_done.set()

    def _run_stage1(self, record: _TensorRecord) -> None:
        run_inline_py_encode = False
        run_inline_native_encode = False
        bypassed_pinned: PinnedBufferHandle | None = None
        wait_d2h_ev: Any = None
        mark_bypassed_stats = False

        with record.lock:
            if record.encode_state == "raw_only":
                bypassed_pinned = record.pinned_handle
                record.pinned_handle = None
                wait_d2h_ev = record.d2h_end_event
            elif record.encode_state == "d2h_inflight":
                if self.bypass_unstarted_encode:
                    record.encode_state = "bypassed"
                    record.encode_done.set()
                    bypassed_pinned = record.pinned_handle
                    record.pinned_handle = None
                    wait_d2h_ev = record.d2h_end_event
                    mark_bypassed_stats = True
                elif self._use_native_store_active:
                    run_inline_native_encode = True
                else:
                    run_inline_py_encode = True
            elif record.encode_state == "queued":
                if self.bypass_unstarted_encode:
                    if self._use_native_store_active:
                        if not record.native_encode_wait_started and record.native_encode_job_id != 0:
                            assert self._store is not None
                            if self._store.cancel_job(record.native_encode_job_id):
                                record.native_encode_job_id = 0
                                record.encode_state = "bypassed"
                                record.encode_done.set()
                                bypassed_pinned = record.pinned_handle
                                record.pinned_handle = None
                                wait_d2h_ev = None
                                mark_bypassed_stats = True
                    else:
                        record.encode_state = "bypassed"
                        record.encode_done.set()
                        bypassed_pinned = record.pinned_handle
                        record.pinned_handle = None
                        wait_d2h_ev = None
                        mark_bypassed_stats = True
                elif not self._use_native_store_active:
                    run_inline_py_encode = True

        if mark_bypassed_stats:
            with self._stats_lock:
                self.stats.raw_tensors += 1
                self.stats.compressed_bytes += record.raw_bytes
                self.stats.payload_bytes += record.raw_bytes
                self.stats.encode_bypassed_tensors += 1

        if bypassed_pinned is not None:
            record.handle.mark_ready(
                _Stage1Ready(
                    staging_handle=bypassed_pinned,
                    staging_bytes=record.raw_bytes,
                    wait_d2h_event=wait_d2h_ev,
                )
            )
            return

        if run_inline_native_encode:
            self._run_native_encode_inline(record)
        elif run_inline_py_encode:
            self._run_py_encode(record)

        record.encode_done.wait()
        slot_id = 0
        block: Any = None
        stored = 0
        was_demand = False
        with record.lock:
            if record.encode_state == "error":
                assert record.encode_error is not None
                record.handle.mark_error(record.encode_error)
                return
            if record.encode_state == "cancelled":
                record.handle.mark_error(RuntimeError(f"handle {record.index} cancelled on context exit"))
                return
            if record.encode_state == "bypassed":
                bypassed_pinned = record.pinned_handle
                record.pinned_handle = None
                wait_d2h_ev = record.d2h_end_event
            else:
                slot_id = record.slot_id
                block = record.block
                stored = record.stored_bytes
                record.slot_id = 0
                record.block = None
                was_demand = record.is_demand_requested

        if bypassed_pinned is not None:
            with self._stats_lock:
                self.stats.raw_tensors += 1
                self.stats.compressed_bytes += record.raw_bytes
                self.stats.payload_bytes += record.raw_bytes
                self.stats.encode_bypassed_tensors += 1
            record.handle.mark_ready(
                _Stage1Ready(
                    staging_handle=bypassed_pinned,
                    staging_bytes=record.raw_bytes,
                    wait_d2h_event=wait_d2h_ev,
                )
            )
            return

        if slot_id == 0 and block is None:
            record.handle.mark_error(RuntimeError(f"handle {record.index} missing encoded data"))
            return

        assert self._staging_pool is not None
        dst_handle: PinnedBufferHandle | None = None
        staging_accounted = False
        compressed_accounted = True
        try:
            dst_handle = self._staging_pool.acquire(
                record.shape,
                record.dtype,
                record.raw_bytes,
                wait_if_full=True,
                on_wait=self._on_staging_backpressure,
            )
            with self._stats_lock:
                self._live_pinned += record.raw_bytes
                self._note_host_locked()
            staging_accounted = True

            if slot_id != 0:
                assert self._store is not None
                tier = PRIORITY_DEMAND_DECODE if was_demand else PRIORITY_PREFETCH_DECODE
                dec_job_id = self._store.submit_decode(
                    slot_id,
                    dst_handle.data_ptr(),
                    record.numel,
                    priority_tier=tier,
                    deadline_ms=0.0,
                    free_slot_on_done=True,
                )
                with record.lock:
                    record.native_decode_job_id = dec_job_id
                    if record.is_demand_requested:
                        self._store.promote_job(dec_job_id, new_tier=0, deadline_ms=0.0)
                dec_res = self._store.wait_decode(dec_job_id)
                with record.lock:
                    record.native_decode_job_id = 0
                slot_id = 0
                if dec_res.status != self._store.STATUS_COMPLETED:
                    raise RuntimeError(f"NativeHostStore decode failed (status={dec_res.status})")
                decode_elapsed = dec_res.decode_time_s
                decode_q_wait = dec_res.queue_wait_s
            else:
                codec = self._codec()
                decode_start = time.perf_counter()
                self._decode_into_buffer(codec, block, dst_handle.tensor, record.numel)
                decode_elapsed = time.perf_counter() - decode_start
                decode_q_wait = 0.0
                del block

            with self._stats_lock:
                self.stats.decode_time_s += decode_elapsed
                self.stats.decode_queue_wait_s += decode_q_wait
                self._live_compressed -= stored
                self._note_host_locked()
            compressed_accounted = False
        except BaseException as exc:
            if slot_id != 0 and self._store is not None:
                self._store.free_slot(slot_id)
            if dst_handle is not None:
                self._release_pinned_handle(dst_handle)
            with self._stats_lock:
                if staging_accounted:
                    self._live_pinned -= record.raw_bytes
                if compressed_accounted:
                    self._live_compressed -= stored
                self._note_host_locked()
            record.handle.mark_error(exc)
            return

        record.handle.mark_ready(
            _Stage1Ready(
                staging_handle=dst_handle,
                staging_bytes=record.raw_bytes,
                wait_d2h_event=None,
            )
        )

    def _schedule_stage1(self, index: int, is_demand: bool) -> None:
        record = self._records[index]
        if is_demand:
            with record.lock:
                record.is_demand_requested = True

        raw_pinned: PinnedBufferHandle | None = None
        wait_ev: Any = None
        with record.lock:
            if record.encode_state == "raw_only":
                raw_pinned = record.pinned_handle
                record.pinned_handle = None
                wait_ev = record.d2h_end_event

        if raw_pinned is not None:
            record.handle.mark_ready(
                _Stage1Ready(
                    staging_handle=raw_pinned,
                    staging_bytes=record.raw_bytes,
                    wait_d2h_event=wait_ev,
                )
            )
            return

        assert self._py_pool is not None
        priority = PRIORITY_DEMAND_DECODE if is_demand else PRIORITY_PREFETCH_DECODE

        def on_start(queue_wait_s: float) -> None:
            with self._stats_lock:
                self.stats.decode_queue_wait_s += queue_wait_s

        self._py_pool.submit(priority, lambda: self._run_stage1(record), on_start=on_start)

    def _dedup_key_for_tensor(self, tensor: Any, shape: tuple[int, ...]) -> tuple[Any, ...] | None:
        if not self.dedup_storage or not hasattr(tensor, "untyped_storage"):
            return None
        try:
            st = tensor.untyped_storage()
            return (
                int(st.data_ptr()),
                int(tensor.storage_offset()),
                shape,
                tuple(int(s) for s in tensor.stride()),
                str(tensor.dtype),
                int(getattr(tensor, "_version", 0)),
            )
        except Exception:
            return None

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

        dedup_key = self._dedup_key_for_tensor(tensor, shape)
        if dedup_key is not None:
            existing = self._dedup_map.get(dedup_key)
            if existing is not None:
                dup_index = -1
                with existing.lock:
                    if (
                        not existing.consumed
                        and existing.storage_ref is not None
                        and not existing.storage_ref.expired()
                    ):
                        existing.remaining_unpacks += 1
                        dup_index = existing.index
                if dup_index >= 0:
                    with self._stats_lock:
                        self.stats.packed_tensors += 1
                        self.stats.dedup_hits += 1
                        self.stats.dedup_saved_bytes += raw_bytes
                    return ("async", dup_index)

        assert self._staging_pool is not None
        pinned_handle = self._staging_pool.acquire(
            shape,
            dtype,
            raw_bytes,
            wait_if_full=True,
            on_wait=self._on_staging_backpressure,
        )

        compute_stream = backend.current_stream(device)
        d2h_stream = self._d2h_stream(device)
        source = tensor.detach().contiguous()
        d2h_start = self._acquire_event() if self._timing_enabled() else None
        d2h_end = self._acquire_event()

        try:
            with backend.device_context(device):
                backend.wait_stream(d2h_stream, compute_stream)
                with backend.stream_context(d2h_stream):
                    if d2h_start is not None:
                        backend.record_event(d2h_start, d2h_stream)
                    backend.copy_async(pinned_handle.tensor, source)
                    backend.record_event(d2h_end, d2h_stream)
                backend.record_stream(source, d2h_stream)
        except BaseException:
            self._release_pinned_handle(pinned_handle)
            self._release_event(d2h_start)
            self._release_event(d2h_end)
            raise

        should_encode = (
            self.mode == "async_adacode"
            and backend.is_bf16(tensor)
            and numel >= self.min_elements
        )
        handle = self._scheduler.register()
        key_hash = hash((handle.index, shape)) & 0xFFFFFFFFFFFFFFFF
        record = _TensorRecord(
            index=handle.index,
            handle=handle,
            shape=shape,
            dtype=dtype,
            device=device,
            numel=numel,
            raw_bytes=raw_bytes,
            key_hash=key_hash,
            d2h_start_event=d2h_start,
            d2h_end_event=d2h_end,
            lock=threading.Lock(),
            encode_done=threading.Event(),
            encode_state="d2h_inflight" if should_encode else "raw_only",
            pinned_handle=pinned_handle,
            storage_ref=_make_storage_weakref(tensor) if dedup_key is not None else None,
            dedup_key=dedup_key,
        )
        self._records[handle.index] = record
        if dedup_key is not None:
            self._dedup_map[dedup_key] = record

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
            with self._d2h_cond:
                self._pending_d2h_q.append(record)
                self._d2h_cond.notify()
        else:
            record.encode_done.set()

        return ("async", handle.index)

    def _stage2_restore(self, record: _TensorRecord, stage1: _Stage1Ready) -> _RestoredPayload:
        assert stage1.staging_handle is not None
        try:
            payload = self._enqueue_h2d(
                record,
                stage1.staging_handle,
                stage1.staging_bytes,
                wait_d2h_event=stage1.wait_d2h_event,
            )
        except BaseException:
            self._release_pinned_handle(stage1.staging_handle)
            with self._stats_lock:
                self._live_pinned -= stage1.staging_bytes
                self._note_host_locked()
            raise
        stage1.staging_handle = None
        return payload

    def _maybe_overlap_next_h2d(self, current_index: int) -> None:
        if self.prefetch_depth <= 0 or current_index <= 0:
            return
        next_idx = current_index - 1
        next_rec = self._records.get(next_idx)
        if next_rec is None:
            return
        with next_rec.lock:
            if next_rec.consumed or next_rec.stage2_payload is not None:
                return
        if not next_rec.handle.is_ready():
            return
        try:
            stage1 = next_rec.handle.wait(timeout=0.0)
        except BaseException:
            return
        if not isinstance(stage1, _Stage1Ready) or stage1.staging_handle is None:
            return
        payload = self._stage2_restore(next_rec, stage1)
        next_rec.handle.clear_value()
        with next_rec.lock:
            next_rec.stage2_payload = payload

    def _unpack(self, packed: tuple[str, Any]) -> Any:
        kind, payload = packed
        if kind == "passthrough":
            return payload

        backend = self._runtime()
        self._reap_completed_h2d(wait=False)

        index = int(payload)
        record = self._records[index]

        with record.lock:
            cached_gpu = record.cached_gpu_tensor
        if cached_gpu is not None:
            compute_stream = backend.current_stream(record.device)
            backend.record_stream(cached_gpu, compute_stream)
            with record.lock:
                record.remaining_unpacks -= 1
                if record.remaining_unpacks <= 0:
                    record.cached_gpu_tensor = None
                    record.consumed = True
                    if record.dedup_key is not None and self._dedup_map.get(record.dedup_key) is record:
                        self._dedup_map.pop(record.dedup_key, None)
            with self._stats_lock:
                self.stats.unpacked_tensors += 1
            return cached_gpu

        handle, was_scheduled = self._scheduler.request_with_priority(index, self._schedule_stage1)

        with record.lock:
            record.is_demand_requested = True
            dec_job_id = record.native_decode_job_id
            pre_staged = record.stage2_payload
            if pre_staged is not None:
                record.stage2_payload = None

        if dec_job_id != 0 and self._store is not None:
            self._store.promote_job(dec_job_id, new_tier=0, deadline_ms=0.0)

        if pre_staged is not None:
            ready_now = True
            wait_elapsed = 0.0
            restored = pre_staged
            with self._stats_lock:
                self.stats.h2d_overlap_hits += 1
        else:
            ready_now = was_scheduled and handle.is_ready()
            wait_start = time.perf_counter()
            stage1: _Stage1Ready = handle.wait()
            wait_elapsed = 0.0 if ready_now else (time.perf_counter() - wait_start)
            restored = self._stage2_restore(record, stage1)
            handle.clear_value()

        compute_stream = backend.current_stream(record.device)
        backend.wait_event(compute_stream, restored.h2d_end_event)
        gpu_tensor = restored.gpu_tensor
        backend.record_stream(gpu_tensor, compute_stream)
        restored.gpu_tensor = None

        with record.lock:
            record.remaining_unpacks -= 1
            if record.remaining_unpacks > 0:
                record.cached_gpu_tensor = gpu_tensor
                record.consumed = False
            else:
                record.cached_gpu_tensor = None
                record.consumed = True
                if record.dedup_key is not None and self._dedup_map.get(record.dedup_key) is record:
                    self._dedup_map.pop(record.dedup_key, None)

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

        self._maybe_overlap_next_h2d(index)
        return gpu_tensor

    def _synchronize_streams(self) -> None:
        backend = self._runtime()
        with self._stream_lock:
            streams = list(self._d2h_streams.values()) + list(self._h2d_streams.values())
        for stream in streams:
            backend.stream_synchronize(stream)

    def _wait_async_idle(self) -> None:
        while True:
            with self._d2h_cond:
                while self._pending_d2h_q or self._d2h_active_count > 0:
                    self._d2h_cond.wait(timeout=0.001)
            if self._store is not None:
                self._store.wait_idle()
            with self._reaper_cond:
                while self._inflight_native_encodes or self._reaper_active_count > 0:
                    self._reaper_cond.wait(timeout=0.001)
            if self._py_pool is not None:
                self._py_pool.wait_idle()
            with self._d2h_cond, self._reaper_cond:
                if (
                    not self._pending_d2h_q
                    and self._d2h_active_count == 0
                    and not self._inflight_native_encodes
                    and self._reaper_active_count == 0
                ):
                    break

    def _sync_store_and_pool_stats(self) -> None:
        staging_stats = self._staging_pool.stats() if self._staging_pool is not None else None
        store_stats = self._store.stats() if self._store is not None else None
        with self._stats_lock:
            if staging_stats is not None:
                self.stats.staging_pool_hits = staging_stats["hits"]
                self.stats.staging_pool_misses = staging_stats["misses"]
                self.stats.staging_backpressure_waits = staging_stats["backpressure_waits"]
            if store_stats is not None:
                self.stats.arena_peak_committed_bytes = store_stats["arena_peak_committed_bytes"]
                self.stats.arena_peak_payload_bytes = store_stats["arena_peak_payload_bytes"]
                self.stats.arena_overflow_count = store_stats["arena_overflow_count"]

    def end_step(self) -> None:
        """Reap completed H2D transfers, sync telemetry, and evict consumed step records."""
        self._reap_completed_h2d(wait=True)
        self._sync_store_and_pool_stats()

        to_remove: list[int] = []
        for idx, rec in list(self._records.items()):
            with rec.lock:
                if rec.consumed:
                    rec.cached_gpu_tensor = None
                    if rec.dedup_key is not None and self._dedup_map.get(rec.dedup_key) is rec:
                        self._dedup_map.pop(rec.dedup_key, None)
                    to_remove.append(idx)
        for idx in to_remove:
            self._records.pop(idx, None)
        if not self._records:
            self._dedup_map.clear()
            self._scheduler.reset()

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
        self._dedup_map.clear()
        self._scheduler.reset()

    def _cleanup_unconsumed_records(self) -> None:
        for record in list(self._records.values()):
            if record.handle.is_ready():
                try:
                    value = record.handle.wait()
                except BaseException:
                    value = None
                if isinstance(value, _Stage1Ready):
                    if value.staging_handle is not None:
                        self._release_pinned_handle(value.staging_handle)
                        value.staging_handle = None
                        with self._stats_lock:
                            self._live_pinned -= value.staging_bytes
                            self._note_host_locked()
                    self._release_event(value.wait_d2h_event)
                    value.wait_d2h_event = None
                elif isinstance(value, _RestoredPayload):
                    value.gpu_tensor = None
                    self._release_pinned_handle(value.h2d_staging_handle)
                    value.h2d_staging_handle = None
                    self._release_event(value.h2d_start_event)
                    self._release_event(value.h2d_end_event)
                    with self._stats_lock:
                        self._live_pinned -= value.staging_bytes
                        self._note_host_locked()
                record.handle.clear_value()

            stage2_drop: _RestoredPayload | None = None
            pinned_drop: PinnedBufferHandle | None = None
            slot_drop = 0
            stored_drop = 0
            d2h_start_drop: Any = None
            d2h_end_drop: Any = None
            with record.lock:
                record.cached_gpu_tensor = None
                if record.stage2_payload is not None:
                    stage2_drop = record.stage2_payload
                    record.stage2_payload = None
                if record.pinned_handle is not None:
                    pinned_drop = record.pinned_handle
                    record.pinned_handle = None
                if record.slot_id != 0:
                    slot_drop = record.slot_id
                    stored_drop = record.stored_bytes
                    record.slot_id = 0
                    record.stored_bytes = 0
                elif record.block is not None:
                    stored_drop = record.stored_bytes
                    record.block = None
                    record.stored_bytes = 0
                d2h_start_drop = record.d2h_start_event
                d2h_end_drop = record.d2h_end_event
                record.d2h_start_event = None
                record.d2h_end_event = None

            if stage2_drop is not None:
                stage2_drop.gpu_tensor = None
                self._release_pinned_handle(stage2_drop.h2d_staging_handle)
                stage2_drop.h2d_staging_handle = None
                self._release_event(stage2_drop.h2d_start_event)
                self._release_event(stage2_drop.h2d_end_event)
                with self._stats_lock:
                    self._live_pinned -= stage2_drop.staging_bytes
                    self._note_host_locked()
            if pinned_drop is not None:
                self._release_pinned_handle(pinned_drop)
                with self._stats_lock:
                    self._live_pinned -= record.raw_bytes
                    self._note_host_locked()
            if slot_drop != 0 and self._store is not None:
                self._store.free_slot(slot_drop)
            if stored_drop > 0:
                with self._stats_lock:
                    self._live_compressed -= stored_drop
                    self._note_host_locked()
            self._release_event(d2h_start_drop)
            self._release_event(d2h_end_drop)

        self._records.clear()
        self._dedup_map.clear()
        self._scheduler.reset()

    def __enter__(self) -> "AsyncCudaAdaCodeOffload":
        self._refresh_parameter_ptrs()
        backend = self._runtime()
        backend.require_cuda()
        self._shutting_down = False
        self._stop_watcher = False
        self._stop_reaper = False

        self._staging_pool = PinnedStagingPool(
            backend,
            pin_memory=self.pin_memory,
            budget_bytes=self.staging_budget_bytes if self.mode == "async_adacode" else 0,
        )
        self._use_native_store_active = (
            self.mode == "async_adacode" and self.codec is None and self.use_native_store
        )
        if self._use_native_store_active:
            from ..codecs.native_runtime import NativeHostStore

            num_store_workers = (
                self.codec_threads if self.codec_threads > 0 else max(1, os.cpu_count() or 1)
            )
            self._store = NativeHostStore(
                num_workers=num_store_workers,
                selector=self.selector,
                block_shift=self.block_shift,
                nt_store_policy=self.nt_store_policy,
                nt_store_llc_bytes=self.nt_store_llc_bytes,
            )
            self._encode_reaper = threading.Thread(
                target=self._encode_reaper_loop,
                name="actc-encode-reaper",
                daemon=True,
            )
            self._encode_reaper.start()
        else:
            self._store = None

        self._py_pool = PriorityWorkerPool(max_workers=self.max_workers)
        self._pool = _PoolCoordinator(self)
        self._d2h_watcher = threading.Thread(
            target=self._d2h_watcher_loop,
            name="actc-d2h-watcher",
            daemon=True,
        )
        self._d2h_watcher.start()

        self._ctx = backend.saved_tensors_hooks(self._pack, self._unpack)
        self._ctx.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        try:
            if self._ctx is not None:
                self._ctx.__exit__(exc_type, exc, traceback)
                self._ctx = None
        finally:
            self._shutting_down = True
            for record in list(self._records.values()):
                with record.lock:
                    if record.encode_state == "d2h_inflight":
                        record.encode_state = "cancelled"
                        record.encode_done.set()
                    elif (
                        record.encode_state == "queued"
                        and record.native_encode_job_id != 0
                        and not record.native_encode_wait_started
                        and self._store is not None
                    ):
                        if self._store.cancel_job(record.native_encode_job_id):
                            record.native_encode_job_id = 0
                            record.encode_state = "cancelled"
                            record.encode_done.set()
                    elif record.encode_state == "queued" and not self._use_native_store_active:
                        record.encode_state = "cancelled"
                        record.encode_done.set()

            with self._d2h_cond:
                self._stop_watcher = True
                self._d2h_cond.notify_all()
            if self._d2h_watcher is not None:
                self._d2h_watcher.join()
                self._d2h_watcher = None

            if self._py_pool is not None:
                self._py_pool.shutdown(wait=True)
                self._py_pool = None
            self._pool = None

            with self._reaper_cond:
                self._stop_reaper = True
                self._reaper_cond.notify_all()
            if self._encode_reaper is not None:
                self._encode_reaper.join()
                self._encode_reaper = None

            if self._store is not None:
                self._store.wait_idle()

            if self._backend is not None or self._d2h_streams or self._h2d_streams:
                self._synchronize_streams()
                self._reap_completed_h2d(wait=True)

            self._cleanup_unconsumed_records()
            self._sync_store_and_pool_stats()

            with self._event_pool_lock:
                self._event_pool.clear()
            if self._staging_pool is not None:
                self._staging_pool.clear()
                self._staging_pool = None
            if self._store is not None:
                self._store.close()
                self._store = None
            self._use_native_store_active = False
