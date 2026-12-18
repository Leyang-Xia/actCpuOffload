"""Phase 1 Scheme I 1F1B chunk codec session with warmup calibration and 3-way admission."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
import contextlib
from dataclasses import dataclass, field
import os
import threading
import time
from typing import Any

from ..codecs.adacode import ADAC_HEADER_SIZE
from .async_cuda_adacode import _CudaRuntimeBackend, _make_storage_weakref
from .async_pipeline import PriorityWorkerPool
from .device_backend import (
    AscendNpuRuntimeBackend,
    CpuRuntimeBackend,
    _normalize_device_type_spec,
    is_npu_available,
    resolve_device_type,
)
from .pinned_staging import PinnedBufferHandle, PinnedStagingPool

CHUNK_MODES = ("resident", "raw", "adacode_strict", "adacode_deadline")


def normalize_group_key(group_key: Any) -> tuple[int, int, int, int, str]:
    """Normalize a schedule key into ``(pp_stage, vp_stage, mb_idx, layer_id, module_group)``."""
    if isinstance(group_key, tuple) and len(group_key) == 5:
        pp, vp, mb, layer, group = group_key
        return (int(pp), int(vp), int(mb), int(layer), str(group))
    if isinstance(group_key, tuple) and len(group_key) == 2:
        pp, mb = group_key
        return (int(pp), 0, int(mb), 0, "default")
    return (0, 0, 0, 0, str(group_key))


class CompressedHostStore:
    """Unified Phase 0/1 host store coupling C++17 SharedArenaPool and PinnedStagingPool."""

    def __init__(
        self,
        backend: Any,
        *,
        num_workers: int = 0,
        arena_chunk_bytes: int = 16 * 1024 * 1024,
        selector: str = "contiguous_opt",
        block_shift: int = 10,
        staging_budget_bytes: int = 0,
        raw_quota_bytes: int = 0,
        pin_memory: bool = True,
        nt_store_policy: str | None = None,
        use_nt_stores: bool | None = None,
        nt_store_llc_bytes: int = 0,
        enable_codec: bool = True,
    ) -> None:
        from ..codecs.native_runtime import normalize_nt_store_policy

        policy = normalize_nt_store_policy(nt_store_policy, use_nt_stores)
        self.nt_store_policy = policy
        self.use_nt_stores = policy == "on"
        self.nt_store_llc_bytes = max(0, int(nt_store_llc_bytes))
        self.staging_pool = PinnedStagingPool(
            backend,
            pin_memory=pin_memory,
            budget_bytes=staging_budget_bytes,
            raw_quota_bytes=raw_quota_bytes,
        )
        self.native_store: Any = None
        if enable_codec:
            from ..codecs.native_runtime import NativeHostStore

            workers = num_workers if num_workers > 0 else max(1, os.cpu_count() or 1)
            self.native_store = NativeHostStore(
                num_workers=workers,
                arena_chunk_bytes=arena_chunk_bytes,
                selector=selector,
                block_shift=block_shift,
                nt_store_policy=policy,
                nt_store_llc_bytes=self.nt_store_llc_bytes,
            )

    def wait_idle(self) -> None:
        if self.native_store is not None:
            self.native_store.wait_idle()

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {"staging_pool": self.staging_pool.stats()}
        if self.native_store is not None:
            out["native_store"] = self.native_store.stats()
        return out

    def close(self) -> None:
        if self.native_store is not None:
            self.native_store.close()
            self.native_store = None
        self.staging_pool.clear()


@dataclass
class WarmupSiteStats:
    """Empirical codec/transfer telemetry collected for a single module site."""

    samples: int = 0
    total_raw_bytes: int = 0
    total_stored_bytes: int = 0
    total_encode_s: float = 0.0
    total_decode_s: float = 0.0
    total_h2d_s: float = 0.0
    policy: str = "compress"


class WarmupCalibrationTable:
    """Calibrates compress vs raw_pinned per ``(pp_stage, vp_stage, mb_idx, layer_id, group)``."""

    def __init__(
        self,
        *,
        min_compression_ratio: float = 1.15,
        deadline_safety_factor: float = 0.80,
    ) -> None:
        self.min_compression_ratio = float(min_compression_ratio)
        self.deadline_safety_factor = float(deadline_safety_factor)
        self._lock = threading.Lock()
        self._entries: dict[tuple[int, int, int, int, str], WarmupSiteStats] = {}
        self._group_lifetimes: dict[tuple[int, int, int, int, str], list[float]] = {}
        self.finalized = False
        self.hits = 0
        self.misses = 0

    def _site_fallback_key(
        self, key: tuple[int, int, int, int, str]
    ) -> tuple[int, int, int, int, str]:
        pp, vp, _mb, layer, group = key
        return (pp, vp, -1, layer, group)

    def record_observation(
        self,
        key: tuple[int, int, int, int, str],
        *,
        raw_bytes: int,
        stored_bytes: int,
        encode_s: float,
        decode_s: float,
        h2d_s: float = 0.0,
    ) -> None:
        norm = normalize_group_key(key)
        fb = self._site_fallback_key(norm)
        with self._lock:
            for k in (norm, fb):
                st = self._entries.get(k)
                if st is None:
                    st = WarmupSiteStats()
                    self._entries[k] = st
                st.samples += 1
                st.total_raw_bytes += max(0, int(raw_bytes))
                st.total_stored_bytes += max(0, int(stored_bytes))
                st.total_encode_s += max(0.0, float(encode_s))
                st.total_decode_s += max(0.0, float(decode_s))
                st.total_h2d_s += max(0.0, float(h2d_s))

    def _lookup_locked(self, key: tuple[int, int, int, int, str]) -> WarmupSiteStats | None:
        norm = normalize_group_key(key)
        st = self._entries.get(norm)
        if st is not None and st.samples > 0:
            return st
        fb = self._site_fallback_key(norm)
        st = self._entries.get(fb)
        if st is not None and st.samples > 0:
            return st
        return None

    def record_group_lifetime(
        self,
        group_key: tuple[int, int, int, int, str],
        lifetime_s: float,
    ) -> None:
        norm = normalize_group_key(group_key)
        fb = self._site_fallback_key(norm)
        val = max(0.0, float(lifetime_s))
        with self._lock:
            for k in (norm, fb):
                acc = self._group_lifetimes.get(k)
                if acc is None:
                    self._group_lifetimes[k] = [val, 1.0]
                else:
                    acc[0] += val
                    acc[1] += 1.0

    def lifetime_for(self, group_key: tuple[int, int, int, int, str]) -> float | None:
        norm = normalize_group_key(group_key)
        with self._lock:
            acc = self._group_lifetimes.get(norm)
            if acc is not None and acc[1] > 0.0:
                return acc[0] / acc[1]
            acc = self._group_lifetimes.get(self._site_fallback_key(norm))
            if acc is not None and acc[1] > 0.0:
                return acc[0] / acc[1]
            return None

    def _compute_policy_locked(
        self,
        st: WarmupSiteStats,
        *,
        raw_bytes: int,
        slack_s: float | None,
        lifetime_s: float | None = None,
    ) -> str:
        ratio = (
            st.total_raw_bytes / st.total_stored_bytes
            if st.total_stored_bytes > 0
            else 1.0
        )
        if ratio < self.min_compression_ratio:
            return "raw_pinned"
        if slack_s is not None and st.total_raw_bytes > 0:
            mean_restore_per_byte = (st.total_decode_s + st.total_h2d_s) / st.total_raw_bytes
            predicted_restore_s = mean_restore_per_byte * raw_bytes
            if predicted_restore_s > max(0.0, float(slack_s)) * self.deadline_safety_factor:
                return "raw_pinned"
        elif lifetime_s is not None and st.total_raw_bytes > 0:
            mean_roundtrip_per_byte = (
                st.total_encode_s + st.total_decode_s + st.total_h2d_s
            ) / st.total_raw_bytes
            predicted_roundtrip_s = mean_roundtrip_per_byte * raw_bytes
            if predicted_roundtrip_s > max(0.0, float(lifetime_s)) * self.deadline_safety_factor:
                return "raw_pinned"
        return "compress"

    def policy_for(
        self,
        key: tuple[int, int, int, int, str],
        *,
        raw_bytes: int,
        slack_s: float | None = None,
        lifetime_s: float | None = None,
    ) -> str:
        with self._lock:
            st = self._lookup_locked(key)
            if st is None:
                self.misses += 1
                return "compress"
            self.hits += 1
            return self._compute_policy_locked(
                st,
                raw_bytes=raw_bytes,
                slack_s=slack_s,
                lifetime_s=lifetime_s,
            )

    def reset_lookup_stats(self) -> None:
        with self._lock:
            self.hits = 0
            self.misses = 0

    def finalize_warmup(self) -> dict[str, int]:
        with self._lock:
            compress_sites = 0
            raw_sites = 0
            for st in self._entries.values():
                avg_bytes = st.total_raw_bytes // max(1, st.samples)
                st.policy = self._compute_policy_locked(st, raw_bytes=avg_bytes, slack_s=None)
                if st.policy == "raw_pinned":
                    raw_sites += 1
                else:
                    compress_sites += 1
            self.finalized = True
            return {
                "calibrated_entries": len(self._entries),
                "compress_sites": compress_sites,
                "raw_pinned_sites": raw_sites,
            }


class DeadlineAdmitController:
    """Three-way physical offload router: ``compress``, ``raw_pinned``, or ``backpressure_compress``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.compress_count = 0
        self.raw_pinned_count = 0
        self.backpressure_compress_count = 0

    def decide(
        self,
        key: tuple[int, int, int, int, str],
        raw_bytes: int,
        *,
        mode: str,
        slack_s: float | None,
        calibration: WarmupCalibrationTable,
        staging_pool: PinnedStagingPool,
        lifetime_s: float | None = None,
    ) -> str:
        if mode == "resident":
            return "resident"
        if mode == "raw":
            with self._lock:
                self.raw_pinned_count += 1
            return "raw_pinned"
        if mode == "adacode_strict":
            with self._lock:
                self.compress_count += 1
            return "compress"

        desired = calibration.policy_for(
            key,
            raw_bytes=raw_bytes,
            slack_s=slack_s,
            lifetime_s=lifetime_s,
        )
        if desired == "raw_pinned":
            if staging_pool.can_acquire_raw_quota(raw_bytes):
                with self._lock:
                    self.raw_pinned_count += 1
                return "raw_pinned"
            with self._lock:
                self.backpressure_compress_count += 1
            return "backpressure_compress"

        with self._lock:
            self.compress_count += 1
        return "compress"

    def reset(self) -> None:
        with self._lock:
            self.compress_count = 0
            self.raw_pinned_count = 0
            self.backpressure_compress_count = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "compress_count": self.compress_count,
                "raw_pinned_count": self.raw_pinned_count,
                "backpressure_compress_count": self.backpressure_compress_count,
            }


@dataclass
class _ChunkEntry:
    entry_id: int
    group_key: tuple[int, int, int, int, str]
    site_key: tuple[int, int, int, int, str]
    shape: tuple[int, ...]
    dtype: Any
    device: Any
    numel: int
    raw_bytes: int
    key_hash: int
    route: str  # raw_pinned | compress | backpressure_compress
    lock: threading.Lock
    encode_done: threading.Event
    decode_done: threading.Event
    state: str  # raw_only | staging_d2h | queued | encoded | decoded | restored | consumed | cancelled | error
    d2h_start_event: Any = None
    d2h_end_event: Any = None
    pinned_handle: PinnedBufferHandle | None = None
    slot_id: int = 0
    stored_bytes: int = 0
    encode_time_s: float = 0.0
    decode_time_s: float = 0.0
    encode_error: BaseException | None = None
    decode_error: BaseException | None = None
    decode_handle: PinnedBufferHandle | None = None
    decode_wait_d2h_event: Any = None
    restored_gpu_tensor: Any = None
    h2d_staging_handle: PinnedBufferHandle | None = None
    h2d_start_event: Any = None
    h2d_end_event: Any = None
    d2h_time_s: float = 0.0
    native_encode_job_id: int = 0
    native_encode_wait_started: bool = False
    native_decode_job_id: int = 0
    decode_started: bool = False
    remaining_unpacks: int = 1
    storage_ref: Any = None
    dedup_key: tuple[Any, ...] | None = None
    is_demand: bool = False


class ChunkCodecSession:
    """Non-LIFO chunk-scoped offload session for 1F1B pipeline schedules."""

    def __init__(
        self,
        *,
        mode: str = "adacode_deadline",
        selector: str = "contiguous_opt",
        block_shift: int = 10,
        min_elements: int = 1,
        pin_memory: bool = True,
        codec_threads: int = 0,
        staging_budget_bytes: int = 0,
        raw_quota_bytes: int = 0,
        min_compression_ratio: float = 1.15,
        deadline_safety_factor: float = 0.80,
        dedup_storage: bool = True,
        enable_event_timing: bool = False,
        nt_store_policy: str | None = None,
        use_nt_stores: bool | None = None,
        nt_store_llc_bytes: int = 0,
        device_type: str = "auto",
        _backend: Any = None,
    ) -> None:
        if mode not in CHUNK_MODES:
            raise ValueError(f"mode must be one of {CHUNK_MODES}")
        from ..codecs.native_runtime import normalize_nt_store_policy

        self.mode = mode
        self.selector = selector
        self.block_shift = int(block_shift)
        self.min_elements = max(1, int(min_elements))
        self.pin_memory = bool(pin_memory)
        self.codec_threads = int(codec_threads)
        self.staging_budget_bytes = max(0, int(staging_budget_bytes))
        self.raw_quota_bytes = max(0, int(raw_quota_bytes))
        self.dedup_storage = bool(dedup_storage)
        self.enable_event_timing = bool(enable_event_timing)
        self.nt_store_policy = normalize_nt_store_policy(nt_store_policy, use_nt_stores)
        self.use_nt_stores = self.nt_store_policy == "on"
        self.nt_store_llc_bytes = max(0, int(nt_store_llc_bytes))
        self.device_type = _normalize_device_type_spec(device_type)
        self._backend = _backend

        self.calibration = WarmupCalibrationTable(
            min_compression_ratio=min_compression_ratio,
            deadline_safety_factor=deadline_safety_factor,
        )
        self.admit = DeadlineAdmitController()

        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._reap_lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._d2h_cond = threading.Condition()
        self._reaper_cond = threading.Condition()

        self._param_ptrs: set[int] = set()
        self._groups: dict[tuple[int, int, int, int, str], list[_ChunkEntry]] = {}
        self._entries_by_id: dict[int, _ChunkEntry] = {}
        self._dedup_by_group: dict[
            tuple[int, int, int, int, str], dict[tuple[Any, ...], _ChunkEntry]
        ] = {}
        self._group_pack_counts: dict[tuple[int, int, int, int, str], int] = {}
        self._next_entry_id = 1

        self._d2h_streams: dict[Any, Any] = {}
        self._h2d_streams: dict[Any, Any] = {}
        self._inflight_h2d: deque[_ChunkEntry] = deque()

        self._pending_d2h_q: deque[_ChunkEntry] = deque()
        self._d2h_active_count = 0
        self._stop_watcher = False
        self._d2h_watcher: threading.Thread | None = None

        self._inflight_encode_reap_q: deque[_ChunkEntry] = deque()
        self._reaper_active_count = 0
        self._stop_reaper = False
        self._encode_reaper: threading.Thread | None = None

        self._decode_pool: PriorityWorkerPool | None = None
        self.host_store: CompressedHostStore | None = None

        self._started = False
        self._shutting_down = False
        self._reset_counters()

    def _reset_counters(self) -> None:
        self._packed_tensors = 0
        self._unpacked_tensors = 0
        self._dedup_hits = 0
        self._dedup_saved_bytes = 0
        self._skipped_parameters = 0
        self._skipped_non_cuda = 0
        self._resident_tensors = 0
        self._resident_bytes = 0
        self._raw_tensors = 0
        self._adacode_tensors = 0
        self._raw_fallback_tensors = 0
        self._raw_bytes = 0
        self._compressed_bytes = 0
        self._header_bytes = 0
        self._payload_bytes = 0
        self._gpu_to_cpu_bytes = 0
        self._cpu_to_gpu_bytes = 0
        self._live_pinned = 0
        self._live_compressed = 0
        self._peak_pinned_bytes = 0
        self._peak_compressed_bytes = 0
        self._peak_host_bytes = 0
        self._encode_time_s = 0.0
        self._decode_time_s = 0.0
        self._d2h_time_s = 0.0
        self._h2d_time_s = 0.0

    def _runtime(self) -> Any:
        if self._backend is None:
            if self.device_type == "auto":
                resolved = "npu" if is_npu_available() else "cuda"
            else:
                resolved = resolve_device_type(self.device_type)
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

    def _create_event(self) -> Any:
        backend = self._runtime()
        if self._is_real_cuda_backend():
            return backend.create_event(enable_timing=self.enable_event_timing)
        return backend.create_event()

    def _stream_for(self, cache: dict[Any, Any], device: Any) -> Any:
        key = str(device)
        with self._stream_lock:
            stream = cache.get(key)
            if stream is None:
                stream = self._runtime().create_stream(device)
                cache[key] = stream
            return stream

    def _ensure_started(self) -> None:
        if self._started:
            return
        backend = self._runtime()
        backend.require_cuda()
        enable_codec = self.mode in ("adacode_strict", "adacode_deadline")
        self.host_store = CompressedHostStore(
            backend,
            num_workers=self.codec_threads,
            selector=self.selector,
            block_shift=self.block_shift,
            staging_budget_bytes=self.staging_budget_bytes if enable_codec else 0,
            raw_quota_bytes=self.raw_quota_bytes if enable_codec else 0,
            pin_memory=self.pin_memory,
            nt_store_policy=self.nt_store_policy,
            nt_store_llc_bytes=self.nt_store_llc_bytes,
            enable_codec=enable_codec,
        )
        self._shutting_down = False
        self._stop_watcher = False
        self._stop_reaper = False
        if enable_codec:
            self._decode_pool = PriorityWorkerPool(max_workers=2)
            self._encode_reaper = threading.Thread(
                target=self._encode_reaper_loop,
                name="actc-chunk-encode-reaper",
                daemon=True,
            )
            self._encode_reaper.start()
            self._d2h_watcher = threading.Thread(
                target=self._d2h_watcher_loop,
                name="actc-chunk-d2h-watcher",
                daemon=True,
            )
            self._d2h_watcher.start()
        self._started = True

    def register_module(self, module: Any) -> None:
        """Exclude a module's parameter and buffer storages from activation offload."""
        for p in module.parameters():
            self._param_ptrs.add(int(p.untyped_storage().data_ptr()))
        for b in module.buffers():
            self._param_ptrs.add(int(b.untyped_storage().data_ptr()))

    def _note_host_locked(self) -> None:
        if self._live_pinned > self._peak_pinned_bytes:
            self._peak_pinned_bytes = self._live_pinned
        if self._live_compressed > self._peak_compressed_bytes:
            self._peak_compressed_bytes = self._live_compressed
        total = self._live_pinned + self._live_compressed
        if total > self._peak_host_bytes:
            self._peak_host_bytes = total

    def _reap_completed_h2d(self, *, wait: bool) -> None:
        assert self.host_store is not None
        backend = self._runtime()
        reaped: list[_ChunkEntry] = []
        with self._reap_lock:
            while self._inflight_h2d:
                item = self._inflight_h2d[0]
                if not wait and not backend.event_query(item.h2d_end_event):
                    break
                self._inflight_h2d.popleft()
                if wait and item.h2d_end_event is not None:
                    backend.event_synchronize(item.h2d_end_event)
                reaped.append(item)
        for item in reaped:
            h2d_s = 0.0
            if (
                item.h2d_start_event is not None
                and item.h2d_end_event is not None
                and self._timing_enabled()
            ):
                h2d_s = backend.event_elapsed_s(item.h2d_start_event, item.h2d_end_event)
            self.host_store.staging_pool.release(item.h2d_staging_handle)
            item.h2d_staging_handle = None
            item.h2d_start_event = None
            item.h2d_end_event = None
            with self._stats_lock:
                self._h2d_time_s += h2d_s
                self._live_pinned = max(0, self._live_pinned - item.raw_bytes)
                self._note_host_locked()
            self.calibration.record_observation(
                item.site_key,
                raw_bytes=item.raw_bytes,
                stored_bytes=item.stored_bytes if item.stored_bytes > 0 else item.raw_bytes,
                encode_s=item.encode_time_s,
                decode_s=item.decode_time_s,
                h2d_s=h2d_s,
            )

    def _on_backpressure(self) -> None:
        self._reap_completed_h2d(wait=False)
        with self._reap_lock:
            oldest = self._inflight_h2d.popleft() if self._inflight_h2d else None
        if oldest is not None:
            backend = self._runtime()
            if oldest.h2d_end_event is not None:
                backend.event_synchronize(oldest.h2d_end_event)
            h2d_s = 0.0
            if (
                oldest.h2d_start_event is not None
                and oldest.h2d_end_event is not None
                and self._timing_enabled()
            ):
                h2d_s = backend.event_elapsed_s(oldest.h2d_start_event, oldest.h2d_end_event)
            assert self.host_store is not None
            self.host_store.staging_pool.release(oldest.h2d_staging_handle)
            oldest.h2d_staging_handle = None
            oldest.h2d_start_event = None
            oldest.h2d_end_event = None
            with self._stats_lock:
                self._h2d_time_s += h2d_s
                self._live_pinned = max(0, self._live_pinned - oldest.raw_bytes)
                self._note_host_locked()
            self.calibration.record_observation(
                oldest.site_key,
                raw_bytes=oldest.raw_bytes,
                stored_bytes=oldest.stored_bytes if oldest.stored_bytes > 0 else oldest.raw_bytes,
                encode_s=oldest.encode_time_s,
                decode_s=oldest.decode_time_s,
                h2d_s=h2d_s,
            )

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

    def _pack_tensor(
        self,
        group_key: tuple[int, int, int, int, str],
        tensor: Any,
        *,
        slack_s: float | None = None,
    ) -> tuple[str, Any]:
        self._ensure_started()
        assert self.host_store is not None
        backend = self._runtime()
        if not isinstance(tensor, backend.torch.Tensor):
            return ("passthrough", tensor)
        if not backend.is_cuda_tensor(tensor):
            with self._stats_lock:
                self._skipped_non_cuda += 1
            return ("passthrough", tensor)
        if int(tensor.untyped_storage().data_ptr()) in self._param_ptrs:
            with self._stats_lock:
                self._skipped_parameters += 1
            return ("passthrough", tensor)

        raw_bytes = int(tensor.numel() * tensor.element_size())
        if self.mode == "resident":
            with self._stats_lock:
                self._resident_tensors += 1
                self._resident_bytes += raw_bytes
            return ("passthrough", tensor)

        self._reap_completed_h2d(wait=False)

        shape = tuple(int(dim) for dim in tensor.shape)
        numel = int(tensor.numel())
        device = tensor.device
        dtype = tensor.dtype

        dedup_key = self._dedup_key_for_tensor(tensor, shape)
        if dedup_key is not None:
            group_dedup = self._dedup_by_group.setdefault(group_key, {})
            existing = group_dedup.get(dedup_key)
            if existing is not None:
                with existing.lock:
                    if (
                        existing.state not in ("consumed", "cancelled", "error")
                        and existing.storage_ref is not None
                        and not existing.storage_ref.expired()
                    ):
                        existing.remaining_unpacks += 1
                        with self._stats_lock:
                            self._packed_tensors += 1
                            self._dedup_hits += 1
                            self._dedup_saved_bytes += raw_bytes
                        return ("chunk_ref", existing.entry_id)

        with self._lock:
            entry_idx = self._next_entry_id
            self._next_entry_id += 1
            group_ordinal = self._group_pack_counts.get(group_key, 0)
            self._group_pack_counts[group_key] = group_ordinal + 1
        pp, vp, mb, layer, mgrp = group_key
        site_key = (pp, vp, mb, layer, f"{mgrp}#{group_ordinal}")

        can_encode_dtype = backend.is_bf16(tensor) and numel >= self.min_elements
        if not can_encode_dtype or self.mode == "raw":
            route = "raw_pinned"
        else:
            route = self.admit.decide(
                site_key,
                raw_bytes,
                mode=self.mode,
                slack_s=slack_s,
                calibration=self.calibration,
                staging_pool=self.host_store.staging_pool,
            )

        is_raw_quota = route == "raw_pinned"
        pinned_handle = self.host_store.staging_pool.acquire(
            shape,
            dtype,
            raw_bytes,
            is_raw_quota=is_raw_quota,
            wait_if_full=True,
            on_wait=self._on_backpressure,
        )

        compute_stream = backend.current_stream(device)
        d2h_stream = self._stream_for(self._d2h_streams, device)
        source = tensor.detach().contiguous()
        d2h_start = self._create_event() if self._timing_enabled() else None
        d2h_end = self._create_event()
        with backend.device_context(device):
            backend.wait_stream(d2h_stream, compute_stream)
            with backend.stream_context(d2h_stream):
                if d2h_start is not None:
                    backend.record_event(d2h_start, d2h_stream)
                backend.copy_async(pinned_handle.tensor, source)
                backend.record_event(d2h_end, d2h_stream)
            backend.record_stream(source, d2h_stream)

        should_compress = route in ("compress", "backpressure_compress") and can_encode_dtype
        entry = _ChunkEntry(
            entry_id=entry_idx,
            group_key=group_key,
            site_key=site_key,
            shape=shape,
            dtype=dtype,
            device=device,
            numel=numel,
            raw_bytes=raw_bytes,
            key_hash=hash((pp, vp, layer, mgrp, group_ordinal, shape)) & 0xFFFFFFFFFFFFFFFF,
            route=route,
            lock=threading.Lock(),
            encode_done=threading.Event(),
            decode_done=threading.Event(),
            state="staging_d2h" if should_compress else "raw_only",
            d2h_start_event=d2h_start,
            d2h_end_event=d2h_end,
            pinned_handle=pinned_handle,
            storage_ref=_make_storage_weakref(tensor) if dedup_key is not None else None,
            dedup_key=dedup_key,
        )
        if not should_compress:
            entry.encode_done.set()

        with self._lock:
            self._groups.setdefault(group_key, []).append(entry)
            self._entries_by_id[entry_idx] = entry
        if dedup_key is not None:
            self._dedup_by_group.setdefault(group_key, {})[dedup_key] = entry

        with self._stats_lock:
            self._packed_tensors += 1
            self._raw_bytes += raw_bytes
            self._gpu_to_cpu_bytes += raw_bytes
            self._live_pinned += raw_bytes
            self._note_host_locked()
            if not should_compress:
                self._raw_tensors += 1
                self._compressed_bytes += raw_bytes
                self._payload_bytes += raw_bytes
                entry.stored_bytes = raw_bytes

        return ("chunk_ref", entry_idx)

    @contextlib.contextmanager
    def capture_forward_group(
        self,
        group_key: Any,
        *,
        slack_s: float | None = None,
    ) -> Iterator[None]:
        """Hook ``saved_tensors_hooks`` for one forward stage/microbatch chunk and commit encode."""
        self._ensure_started()
        norm = normalize_group_key(group_key)
        backend = self._runtime()

        def pack_fn(tensor: Any) -> tuple[str, Any]:
            return self._pack_tensor(norm, tensor, slack_s=slack_s)

        def unpack_fn(packed: tuple[str, Any]) -> Any:
            return self._unpack_tensor(packed)

        with backend.saved_tensors_hooks(pack_fn, unpack_fn):
            yield
        self.on_group_commit_forward(norm, slack_s=slack_s)

    def offload_group(
        self,
        group_key: Any,
        tensors: list[Any],
        *,
        slack_s: float | None = None,
    ) -> list[tuple[str, Any]]:
        """Explicitly offload a list of tensors under ``group_key`` and commit encode."""
        norm = normalize_group_key(group_key)
        refs = [self._pack_tensor(norm, t, slack_s=slack_s) for t in tensors]
        self.on_group_commit_forward(norm, slack_s=slack_s)
        return refs

    def on_group_commit_forward(
        self,
        group_key: Any,
        *,
        slack_s: float | None = None,
    ) -> None:
        """Finalize forward capture of a chunk and enqueue compressible entries for background encode."""
        del slack_s
        if self.mode not in ("adacode_strict", "adacode_deadline"):
            return
        self._ensure_started()
        norm = normalize_group_key(group_key)
        with self._lock:
            entries = list(self._groups.get(norm, ()))
        to_queue: list[_ChunkEntry] = []
        for entry in entries:
            with entry.lock:
                if entry.state == "staging_d2h":
                    to_queue.append(entry)
        if to_queue:
            with self._d2h_cond:
                self._pending_d2h_q.extend(to_queue)
                self._d2h_cond.notify_all()

    def _d2h_watcher_loop(self) -> None:
        backend = self._runtime()
        assert self.host_store is not None
        store = self.host_store.native_store
        assert store is not None

        while True:
            ready_batch: list[_ChunkEntry] = []
            with self._d2h_cond:
                while not self._pending_d2h_q and not self._stop_watcher:
                    self._d2h_cond.wait()
                if self._stop_watcher and not self._pending_d2h_q:
                    return
                q_len = len(self._pending_d2h_q)
                not_ready = False
                for _ in range(q_len):
                    entry = self._pending_d2h_q[0]
                    with entry.lock:
                        state = entry.state
                        d2h_end_ev = entry.d2h_end_event
                    if state != "staging_d2h":
                        self._pending_d2h_q.popleft()
                        continue
                    if d2h_end_ev is None or backend.event_query(d2h_end_ev):
                        self._pending_d2h_q.popleft()
                        ready_batch.append(entry)
                    else:
                        not_ready = True
                        break
                if ready_batch:
                    self._d2h_active_count += len(ready_batch)
                elif not_ready and not self._stop_watcher:
                    self._d2h_cond.wait(timeout=0.0002)
                    continue

            if not ready_batch:
                continue

            try:
                for entry in ready_batch:
                    if (
                        entry.d2h_start_event is not None
                        and entry.d2h_end_event is not None
                        and self._timing_enabled()
                    ):
                        entry.d2h_time_s = backend.event_elapsed_s(
                            entry.d2h_start_event, entry.d2h_end_event
                        )
                        with self._stats_lock:
                            self._d2h_time_s += entry.d2h_time_s
                    with entry.lock:
                        if entry.state != "staging_d2h":
                            continue
                        if self._shutting_down:
                            entry.state = "cancelled"
                            entry.encode_done.set()
                            continue
                        assert entry.pinned_handle is not None
                        entry.state = "queued"
                        entry.d2h_start_event = None
                        entry.d2h_end_event = None
                        job_id = store.submit_encode(
                            entry.key_hash,
                            entry.pinned_handle.data_ptr(),
                            entry.numel,
                            score=float(-entry.entry_id),
                        )
                        entry.native_encode_job_id = job_id
                        with self._reaper_cond:
                            self._inflight_encode_reap_q.append(entry)
                            self._reaper_cond.notify()
            finally:
                with self._d2h_cond:
                    self._d2h_active_count -= len(ready_batch)
                    self._d2h_cond.notify_all()

    def _encode_reaper_loop(self) -> None:
        assert self.host_store is not None
        store = self.host_store.native_store
        assert store is not None

        while True:
            with self._reaper_cond:
                while not self._inflight_encode_reap_q and not self._stop_reaper:
                    self._reaper_cond.wait()
                if self._stop_reaper and not self._inflight_encode_reap_q:
                    return
                entry = self._inflight_encode_reap_q.popleft()
                self._reaper_active_count += 1

            try:
                with entry.lock:
                    job_id = entry.native_encode_job_id
                    if job_id != 0:
                        entry.native_encode_wait_started = True
                if job_id == 0:
                    continue

                res = store.wait_encode(job_id)
                if res.status == store.STATUS_COMPLETED:
                    with entry.lock:
                        pinned_h = entry.pinned_handle
                        entry.pinned_handle = None
                        entry.native_encode_job_id = 0
                        entry.slot_id = res.slot_id
                        entry.stored_bytes = int(res.stored_bytes)
                        entry.encode_time_s = res.encode_time_s
                        entry.state = "encoded"
                    self.host_store.staging_pool.release(pinned_h)
                    with self._stats_lock:
                        self._live_pinned = max(0, self._live_pinned - entry.raw_bytes)
                        self._live_compressed += int(res.stored_bytes)
                        self._note_host_locked()
                        self._encode_time_s += res.encode_time_s
                        self._adacode_tensors += 1
                        self._compressed_bytes += int(res.stored_bytes)
                        self._header_bytes += ADAC_HEADER_SIZE
                        self._payload_bytes += int(res.stored_bytes) - ADAC_HEADER_SIZE
                        if res.raw_fallback:
                            self._raw_fallback_tensors += 1
                    entry.encode_done.set()
                elif res.status == store.STATUS_CANCELLED:
                    pinned_drop: PinnedBufferHandle | None = None
                    with entry.lock:
                        entry.native_encode_job_id = 0
                        if self._shutting_down:
                            pinned_drop = entry.pinned_handle
                            entry.pinned_handle = None
                            entry.state = "cancelled"
                        else:
                            entry.state = "raw_only"
                            entry.stored_bytes = entry.raw_bytes
                    if pinned_drop is not None:
                        self.host_store.staging_pool.release(pinned_drop)
                        with self._stats_lock:
                            self._live_pinned = max(0, self._live_pinned - entry.raw_bytes)
                            self._note_host_locked()
                    elif not self._shutting_down:
                        with self._stats_lock:
                            self._raw_tensors += 1
                            self._compressed_bytes += entry.raw_bytes
                            self._payload_bytes += entry.raw_bytes
                    entry.encode_done.set()
                else:
                    with entry.lock:
                        pinned_h = entry.pinned_handle
                        entry.pinned_handle = None
                        entry.native_encode_job_id = 0
                        entry.state = "error"
                        entry.encode_error = RuntimeError(
                            f"NativeHostStore encode failed (status={res.status})"
                        )
                    self.host_store.staging_pool.release(pinned_h)
                    with self._stats_lock:
                        self._live_pinned = max(0, self._live_pinned - entry.raw_bytes)
                        self._note_host_locked()
                    entry.encode_done.set()
            finally:
                with self._reaper_cond:
                    self._reaper_active_count -= 1
                    self._reaper_cond.notify_all()

    def _run_stage1_decode(self, entry: _ChunkEntry, *, priority_tier: int, deadline_ms: float) -> None:
        assert self.host_store is not None
        store = self.host_store.native_store

        with entry.lock:
            if entry.decode_done.is_set() or entry.decode_started:
                already_started = entry.decode_started and not entry.decode_done.is_set()
            else:
                entry.decode_started = True
                already_started = False
        if already_started:
            entry.decode_done.wait()
            return

        allow_bypass = self.mode == "adacode_deadline"
        with entry.lock:
            if entry.decode_done.is_set():
                return
            if entry.state == "raw_only" or (allow_bypass and entry.state == "staging_d2h"):
                # Hand raw-only (or deadline-bypassed unstarted) tensors straight through.
                if entry.state == "staging_d2h":
                    entry.state = "raw_only"
                    entry.stored_bytes = entry.raw_bytes
                    entry.encode_done.set()
                    with self._stats_lock:
                        self._raw_tensors += 1
                        self._compressed_bytes += entry.raw_bytes
                        self._payload_bytes += entry.raw_bytes
                if entry.pinned_handle is not None and entry.decode_handle is None:
                    entry.decode_handle = entry.pinned_handle
                    entry.pinned_handle = None
                    entry.decode_wait_d2h_event = entry.d2h_end_event
                    entry.d2h_end_event = None
                entry.decode_done.set()
                return
            if (
                allow_bypass
                and entry.state == "queued"
                and store is not None
                and not entry.native_encode_wait_started
            ):
                if entry.native_encode_job_id != 0 and store.cancel_job(entry.native_encode_job_id):
                    entry.native_encode_job_id = 0
                    entry.state = "raw_only"
                    entry.stored_bytes = entry.raw_bytes
                    entry.encode_done.set()
                    entry.decode_handle = entry.pinned_handle
                    entry.pinned_handle = None
                    entry.decode_wait_d2h_event = entry.d2h_end_event
                    entry.d2h_end_event = None
                    entry.decode_done.set()
                    with self._stats_lock:
                        self._raw_tensors += 1
                        self._compressed_bytes += entry.raw_bytes
                        self._payload_bytes += entry.raw_bytes
                    return

        entry.encode_done.wait()
        with entry.lock:
            if entry.decode_done.is_set():
                return
            if entry.state == "error":
                entry.decode_error = entry.encode_error
                entry.decode_done.set()
                return
            if entry.state == "cancelled":
                entry.decode_error = RuntimeError("Chunk entry cancelled before decode")
                entry.decode_done.set()
                return
            if entry.state == "raw_only":
                if entry.pinned_handle is not None and entry.decode_handle is None:
                    entry.decode_handle = entry.pinned_handle
                    entry.pinned_handle = None
                    entry.decode_wait_d2h_event = entry.d2h_end_event
                    entry.d2h_end_event = None
                entry.decode_done.set()
                return
            slot_id = entry.slot_id
            stored = entry.stored_bytes
            entry.slot_id = 0
            tier = 0 if entry.is_demand else priority_tier

        if slot_id == 0:
            entry.decode_done.set()
            return

        assert store is not None
        dst_handle: PinnedBufferHandle | None = None
        staging_accounted = False
        try:
            dst_handle = self.host_store.staging_pool.acquire(
                entry.shape,
                entry.dtype,
                entry.raw_bytes,
                wait_if_full=True,
                on_wait=self._on_backpressure,
            )
            with self._stats_lock:
                self._live_pinned += entry.raw_bytes
                self._note_host_locked()
            staging_accounted = True

            dec_job = store.submit_decode(
                slot_id,
                dst_handle.data_ptr(),
                entry.numel,
                priority_tier=tier,
                deadline_ms=deadline_ms,
                free_slot_on_done=True,
            )
            with entry.lock:
                entry.native_decode_job_id = dec_job
                if entry.is_demand:
                    store.promote_job(dec_job, new_tier=0, deadline_ms=0.0)
            res = store.wait_decode(dec_job)
            with entry.lock:
                entry.native_decode_job_id = 0
            slot_id = 0
            if res.status != store.STATUS_COMPLETED:
                raise RuntimeError(f"ChunkCodecSession decode failed (status={res.status})")

            with entry.lock:
                entry.decode_handle = dst_handle
                entry.decode_time_s = res.decode_time_s
                entry.state = "decoded"
                entry.decode_done.set()
            with self._stats_lock:
                self._decode_time_s += res.decode_time_s
                self._live_compressed = max(0, self._live_compressed - stored)
                self._note_host_locked()
        except BaseException as exc:
            if slot_id != 0:
                store.free_slot(slot_id)
            if dst_handle is not None:
                self.host_store.staging_pool.release(dst_handle)
            with self._stats_lock:
                if staging_accounted:
                    self._live_pinned = max(0, self._live_pinned - entry.raw_bytes)
                self._live_compressed = max(0, self._live_compressed - stored)
                self._note_host_locked()
            with entry.lock:
                entry.decode_error = exc
                entry.state = "error"
                entry.decode_done.set()

    def pre_reload_group(
        self,
        group_key: Any,
        *,
        deadline_ms: float = 0.0,
    ) -> None:
        """Issue non-blocking Stage 1 CPU decode prefetch for a chunk group (zero GPU calls)."""
        if self.mode == "resident":
            return
        self._ensure_started()
        norm = normalize_group_key(group_key)
        with self._lock:
            entries = list(self._groups.get(norm, ()))
        for entry in entries:
            with entry.lock:
                if entry.decode_done.is_set() or entry.decode_started:
                    continue
            if self._decode_pool is None:
                self._run_stage1_decode(entry, priority_tier=1, deadline_ms=deadline_ms)
            else:
                self._decode_pool.submit(
                    1,
                    lambda e=entry, dm=deadline_ms: self._run_stage1_decode(
                        e, priority_tier=1, deadline_ms=dm
                    ),
                )

    def _enqueue_entry_h2d(self, entry: _ChunkEntry) -> Any:
        assert self.host_store is not None
        backend = self._runtime()

        with entry.lock:
            if entry.restored_gpu_tensor is not None:
                return entry.restored_gpu_tensor
            dec_job = entry.native_decode_job_id
            entry.is_demand = True
        if dec_job != 0 and self.host_store.native_store is not None:
            self.host_store.native_store.promote_job(dec_job, new_tier=0, deadline_ms=0.0)

        if not entry.decode_done.is_set():
            self._run_stage1_decode(entry, priority_tier=0, deadline_ms=0.0)
        entry.decode_done.wait()

        with entry.lock:
            if entry.decode_error is not None:
                raise entry.decode_error
            if entry.restored_gpu_tensor is not None:
                return entry.restored_gpu_tensor
            staging = entry.decode_handle
            wait_d2h_ev = entry.decode_wait_d2h_event
            entry.decode_handle = None
            entry.decode_wait_d2h_event = None

        assert staging is not None
        h2d_stream = self._stream_for(self._h2d_streams, entry.device)
        h2d_start = self._create_event() if self._timing_enabled() else None
        h2d_end = self._create_event()
        with backend.device_context(entry.device), backend.stream_context(h2d_stream):
            if wait_d2h_ev is not None:
                backend.wait_event(h2d_stream, wait_d2h_ev)
            gpu_tensor = backend.empty_device(entry.shape, entry.dtype, entry.device)
            if h2d_start is not None:
                backend.record_event(h2d_start, h2d_stream)
            backend.copy_async(gpu_tensor, staging.tensor)
            backend.record_event(h2d_end, h2d_stream)

        with entry.lock:
            entry.h2d_staging_handle = staging
            entry.h2d_start_event = h2d_start
            entry.h2d_end_event = h2d_end
            entry.restored_gpu_tensor = gpu_tensor
            entry.state = "restored"

        with self._stats_lock:
            self._cpu_to_gpu_bytes += entry.raw_bytes
        return gpu_tensor

    def bulk_reload_group(self, group_key: Any) -> list[Any]:
        """Promote Stage 1, execute Stage 2 main-thread H2D for all entries in ``group_key``."""
        if self.mode == "resident":
            return []
        self._ensure_started()
        norm = normalize_group_key(group_key)
        with self._lock:
            entries = list(self._groups.get(norm, ()))
        restored: list[Any] = []
        for entry in entries:
            restored.append(self._enqueue_entry_h2d(entry))
        return restored

    def _unpack_tensor(self, packed: tuple[str, Any]) -> Any:
        kind, payload = packed
        if kind == "passthrough":
            return payload
        entry_id = int(payload)
        with self._lock:
            entry = self._entries_by_id[entry_id]
        gpu_tensor = self._enqueue_entry_h2d(entry)
        backend = self._runtime()
        compute_stream = backend.current_stream(entry.device)
        with entry.lock:
            h2d_end = entry.h2d_end_event
            entry.remaining_unpacks = max(0, entry.remaining_unpacks - 1)
        if h2d_end is not None:
            backend.wait_event(compute_stream, h2d_end)
        backend.record_stream(gpu_tensor, compute_stream)
        with self._stats_lock:
            self._unpacked_tensors += 1
        return gpu_tensor

    def on_group_commit_backward(self, group_key: Any) -> None:
        """Drop restored GPU references, queue H2D staging release, and reap completed H2Ds."""
        if self.mode == "resident":
            return
        norm = normalize_group_key(group_key)
        with self._lock:
            entries = self._groups.pop(norm, [])
            self._dedup_by_group.pop(norm, None)
            self._group_pack_counts.pop(norm, None)
            for e in entries:
                self._entries_by_id.pop(e.entry_id, None)

        to_reap: list[_ChunkEntry] = []
        for entry in entries:
            with entry.lock:
                entry.restored_gpu_tensor = None
                entry.state = "consumed"
                if entry.h2d_staging_handle is not None:
                    to_reap.append(entry)
                elif entry.decode_handle is not None:
                    assert self.host_store is not None
                    self.host_store.staging_pool.release(entry.decode_handle)
                    entry.decode_handle = None
                    with self._stats_lock:
                        self._live_pinned = max(0, self._live_pinned - entry.raw_bytes)
                        self._note_host_locked()
                elif entry.pinned_handle is not None:
                    assert self.host_store is not None
                    self.host_store.staging_pool.release(entry.pinned_handle)
                    entry.pinned_handle = None
                    with self._stats_lock:
                        self._live_pinned = max(0, self._live_pinned - entry.raw_bytes)
                        self._note_host_locked()
                if entry.slot_id != 0 and self.host_store and self.host_store.native_store:
                    self.host_store.native_store.free_slot(entry.slot_id)
                    entry.slot_id = 0
                    with self._stats_lock:
                        self._live_compressed = max(0, self._live_compressed - entry.stored_bytes)
                        self._note_host_locked()

        if to_reap:
            with self._reap_lock:
                self._inflight_h2d.extend(to_reap)
            self._reap_completed_h2d(wait=False)

    def post_warmup_callback(self) -> dict[str, int]:
        """Finalize calibration after warmup step(s) and return policy counts."""
        return self.calibration.finalize_warmup()

    def end_step(self) -> None:
        """Wait on remaining async work for completed groups and reap H2D buffers."""
        if not self._started:
            return
        while True:
            with self._d2h_cond:
                while self._pending_d2h_q or self._d2h_active_count > 0:
                    self._d2h_cond.wait(timeout=0.001)
            if self.host_store is not None:
                self.host_store.wait_idle()
            with self._reaper_cond:
                while self._inflight_encode_reap_q or self._reaper_active_count > 0:
                    self._reaper_cond.wait(timeout=0.001)
            if self._decode_pool is not None:
                self._decode_pool.wait_idle()
            with self._d2h_cond, self._reaper_cond:
                if (
                    not self._pending_d2h_q
                    and self._d2h_active_count == 0
                    and not self._inflight_encode_reap_q
                    and self._reaper_active_count == 0
                ):
                    break

        backend = self._runtime()
        with self._stream_lock:
            streams = list(self._d2h_streams.values()) + list(self._h2d_streams.values())
        for stream in streams:
            backend.stream_synchronize(stream)
        self._reap_completed_h2d(wait=True)

    def reset_measurements(self) -> None:
        self.end_step()
        with self._lock:
            self._group_pack_counts.clear()
        self.admit.reset()
        self.calibration.reset_lookup_stats()
        with self._stats_lock:
            if self._live_pinned or self._live_compressed:
                raise RuntimeError("cannot reset ChunkCodecSession while host buffers are live")
            self._reset_counters()

    def stats(self) -> dict[str, Any]:
        store_stats = self.host_store.stats() if self.host_store is not None else {}
        staging = store_stats.get("staging_pool", {})
        native = store_stats.get("native_store", {})
        admit = self.admit.stats()
        with self._stats_lock:
            compression_ratio = (
                self._raw_bytes / self._compressed_bytes if self._compressed_bytes else 1.0
            )
            return {
                "mode": self.mode,
                "packed_tensors": self._packed_tensors,
                "unpacked_tensors": self._unpacked_tensors,
                "dedup_hits": self._dedup_hits,
                "dedup_saved_bytes": self._dedup_saved_bytes,
                "skipped_parameters": self._skipped_parameters,
                "skipped_non_cuda": self._skipped_non_cuda,
                "resident_tensors": self._resident_tensors,
                "resident_bytes": self._resident_bytes,
                "raw_tensors": self._raw_tensors,
                "adacode_tensors": self._adacode_tensors,
                "raw_fallback_tensors": self._raw_fallback_tensors,
                "raw_bytes": self._raw_bytes,
                "compressed_bytes": self._compressed_bytes,
                "header_bytes": self._header_bytes,
                "payload_bytes": self._payload_bytes,
                "gpu_to_cpu_bytes": self._gpu_to_cpu_bytes,
                "cpu_to_gpu_bytes": self._cpu_to_gpu_bytes,
                "compression_ratio": compression_ratio,
                "peak_pinned_bytes": self._peak_pinned_bytes,
                "peak_compressed_bytes": self._peak_compressed_bytes,
                "peak_host_bytes": self._peak_host_bytes,
                "encode_time_s": self._encode_time_s,
                "decode_time_s": self._decode_time_s,
                "d2h_time_s": self._d2h_time_s,
                "h2d_time_s": self._h2d_time_s,
                "staging_pool_hits": staging.get("hits", 0),
                "staging_backpressure_waits": staging.get("backpressure_waits", 0),
                "arena_peak_committed_bytes": native.get("arena_peak_committed_bytes", 0),
                "arena_peak_payload_bytes": native.get("arena_peak_payload_bytes", 0),
                "admit_compress_count": admit["compress_count"],
                "admit_raw_pinned_count": admit["raw_pinned_count"],
                "admit_backpressure_compress_count": admit["backpressure_compress_count"],
                "calibration_finalized": self.calibration.finalized,
                "calibration_hits": self.calibration.hits,
                "calibration_misses": self.calibration.misses,
                "nt_store_policy": self.nt_store_policy,
                "nt_store_encode_jobs": int(native.get("nt_store_encode_jobs", 0)),
                "nt_store_decode_jobs": int(native.get("nt_store_decode_jobs", 0)),
                "effective_llc_bytes": int(native.get("effective_llc_bytes", 0)),
            }

    def close(self) -> None:
        if not self._started:
            return
        self._shutting_down = True
        with self._lock:
            leftover = list(self._entries_by_id.values())
        for entry in leftover:
            with entry.lock:
                if entry.state == "staging_d2h":
                    entry.state = "cancelled"
                    entry.encode_done.set()
                elif (
                    entry.state == "queued"
                    and entry.native_encode_job_id != 0
                    and not entry.native_encode_wait_started
                    and self.host_store is not None
                    and self.host_store.native_store is not None
                ):
                    if self.host_store.native_store.cancel_job(entry.native_encode_job_id):
                        entry.native_encode_job_id = 0
                        entry.state = "cancelled"
                        entry.encode_done.set()

        with self._d2h_cond:
            self._stop_watcher = True
            self._d2h_cond.notify_all()
        if self._d2h_watcher is not None:
            self._d2h_watcher.join()
            self._d2h_watcher = None

        if self._decode_pool is not None:
            self._decode_pool.shutdown(wait=True)
            self._decode_pool = None

        with self._reaper_cond:
            self._stop_reaper = True
            self._reaper_cond.notify_all()
        if self._encode_reaper is not None:
            self._encode_reaper.join()
            self._encode_reaper = None

        if self.host_store is not None:
            self.host_store.wait_idle()

        backend = self._runtime()
        with self._stream_lock:
            streams = list(self._d2h_streams.values()) + list(self._h2d_streams.values())
        for stream in streams:
            backend.stream_synchronize(stream)
        self._reap_completed_h2d(wait=True)

        with self._lock:
            remaining_groups = list(self._groups.keys())
            self._group_pack_counts.clear()
        for gk in remaining_groups:
            self.on_group_commit_backward(gk)
        self._reap_completed_h2d(wait=True)

        if self.host_store is not None:
            self.host_store.close()
            self.host_store = None
        self._started = False

    def __enter__(self) -> "ChunkCodecSession":
        self._ensure_started()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
