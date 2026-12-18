"""Megatron-Core Fine-Grained Activation Offloading (FGAO) adapter backed by AdaCode.

This module implements Phase 1 (P1-A) from ``docs/design/megatron_adacode_integration.md``:
it leaves Megatron's 1F1B / VPP microbatch scheduling untouched and mounts
``CompressedHostStore`` + ``PinnedStagingPool`` + ``WarmupCalibrationTable`` +
``DeadlineAdmitController`` onto ``ChunkOffloadHandler``'s host-store seam
(``offload`` / ``reload`` + ``bulk_offload_group`` / ``bulk_reload_group`` +
Stage 1 pure-CPU pre-decode lookahead on backward triggers).
"""

from __future__ import annotations

from collections import deque
import contextlib
from dataclasses import dataclass
import importlib
import os
import sys
import threading
import time
import types
from typing import Any

from ..codecs.adacode import ADAC_HEADER_SIZE
from .async_cuda_adacode import _CudaRuntimeBackend, _make_storage_weakref
from .async_pipeline import PriorityWorkerPool
from .chunk_session import (
    CompressedHostStore,
    DeadlineAdmitController,
    WarmupCalibrationTable,
    normalize_group_key,
)
from .device_backend import (
    AscendNpuRuntimeBackend,
    CpuRuntimeBackend,
    _normalize_device_type_spec,
    is_npu_available,
    resolve_device_type,
)
from .pinned_staging import PinnedBufferHandle

FGAO_MODES = ("raw", "adacode_strict", "adacode_deadline")

_MOE_OFFLOAD_MODULES = frozenset(
    {"expert_fc1", "moe_act", "fused_group_mlp", "fused_moe_op"}
)


def ensure_nvte_cpu_offload_v1() -> str:
    """Export ``NVTE_CPU_OFFLOAD_V1=1`` required by TE >= 2.10 weight opt-out hooks."""
    os.environ["NVTE_CPU_OFFLOAD_V1"] = "1"
    return os.environ["NVTE_CPU_OFFLOAD_V1"]


def install_te_cpu_offload_stub() -> bool:
    """Install a minimal ``megatron.core.extensions.transformer_engine`` stub if TE is absent.

    Returns ``True`` when a stub was installed and ``False`` when the real
    ``cpu_offload`` module was already importable.
    """
    mod_name = "megatron.core.extensions.transformer_engine.cpu_offload"
    existing = sys.modules.get(mod_name)
    if existing is not None and hasattr(existing, "CPUOffloadEnabled"):
        return False

    try:
        importlib.import_module(mod_name)
        return False
    except Exception:
        pass

    import megatron.core.extensions as extensions

    te_pkg = types.ModuleType("megatron.core.extensions.transformer_engine")
    cpu_offload = types.ModuleType(mod_name)
    cpu_offload.CPUOffloadEnabled = False  # type: ignore[attr-defined]
    te_pkg.cpu_offload = cpu_offload  # type: ignore[attr-defined]
    sys.modules[te_pkg.__name__] = te_pkg
    sys.modules[cpu_offload.__name__] = cpu_offload
    extensions.transformer_engine = te_pkg
    return True


def resolve_megatron_fgao_module() -> Any:
    """Import Megatron-Core's FGAO module across 0.20.1 and newer upstream layouts."""
    candidates = (
        "megatron.core.pipeline_parallel.fine_grained_activation_offload",
        "megatron.core.activation_policy.offload.fine_grained_activation_offload",
    )
    last_exc: Exception | None = None
    for path in candidates:
        try:
            return importlib.import_module(path)
        except ModuleNotFoundError as exc:
            last_exc = exc
            continue
    raise ImportError(
        "Could not import Megatron-Core fine_grained_activation_offload from "
        f"{candidates}"
    ) from last_exc


def validate_fgao_compatibility(
    *,
    offload_modules: tuple[str, ...] | list[str] | set[str],
    recompute_granularity: str | None = None,
    recompute_modules: tuple[str, ...] | list[str] | set[str] = (),
    overlap_moe_expert_parallel_comm: bool = False,
    cuda_graph_impl: str | None = None,
    cuda_graph_modules: tuple[str, ...] | list[str] | set[str] = (),
    cuda_graph_scope: tuple[str, ...] | list[str] | set[str] = (),
    te_installed: bool = False,
    torch_module: Any = None,
) -> list[str]:
    """Validate §3.4.3 SAC & §3.4.4 CUDA Graph compatibility rules for FGAO + AdaCode.

    Raises ``ValueError`` on hard conflicts and returns a list of diagnostic
    warnings for silent-disable or environment configuration traps.
    """
    offload_set = set(offload_modules)
    recompute_set = set(recompute_modules)
    cg_modules_set = set(cuda_graph_modules)
    cg_scope_set = set(cuda_graph_scope)
    warnings: list[str] = []

    if "mhc" in recompute_set:
        raise ValueError("FGAO is incompatible with recompute_modules containing 'mhc'")
    if "moe" in recompute_set and (offload_set & _MOE_OFFLOAD_MODULES):
        raise ValueError(
            "FGAO MoE offload modules conflict with recompute_modules='moe': "
            f"{sorted(offload_set & _MOE_OFFLOAD_MODULES)}"
        )
    if "gdp_in_proj" in recompute_set and "gdp_qkv" in offload_set:
        raise ValueError("FGAO 'gdp_qkv' conflicts with recompute_modules='gdp_in_proj'")
    if recompute_granularity == "full" and overlap_moe_expert_parallel_comm:
        raise ValueError(
            "FGAO cannot be combined with recompute_granularity='full' and "
            "overlap_moe_expert_parallel_comm=True"
        )

    if "core_attn" in recompute_set and "core_attn" in offload_set:
        warnings.append(
            "core_attn recomputation bypasses core_attn_manager offload; core_attn FGAO will be skipped"
        )
    if te_installed and os.environ.get("NVTE_CPU_OFFLOAD_V1") != "1":
        warnings.append(
            "NVTE_CPU_OFFLOAD_V1 != '1' with Transformer Engine installed; TE weights may not opt out"
        )

    if cuda_graph_impl == "full_iteration":
        tmod = torch_module
        if tmod is None:
            try:
                import torch as tmod  # type: ignore[no-redef]
            except ImportError:
                tmod = None
        ag_graph = getattr(getattr(tmod, "autograd", None), "graph", None)
        if ag_graph is None or not hasattr(ag_graph, "set_override_stale_capture_stream"):
            raise ValueError(
                "cuda_graph_impl='full_iteration' with FGAO requires "
                "torch.autograd.graph.set_override_stale_capture_stream (unavailable in this PyTorch)"
            )
    elif cuda_graph_impl == "local":
        if "moe" in cg_modules_set:
            raise ValueError("FGAO cannot be combined with local CUDA Graph module 'moe'")
        if not offload_set.issubset(_MOE_OFFLOAD_MODULES):
            raise ValueError(
                "cuda_graph_impl='local' only supports FGAO modules within "
                f"{sorted(_MOE_OFFLOAD_MODULES)}, got {sorted(offload_set - _MOE_OFFLOAD_MODULES)}"
            )
    elif cuda_graph_impl == "transformer_engine" and cg_scope_set:
        missing = {"attn", "moe_router"} - cg_scope_set
        if missing:
            warnings.append(
                f"TE CUDA Graph scope should include {sorted(missing)} when used with FGAO"
            )

    return warnings


@dataclass
class _AdaCodeOffloadState:
    """Lightweight tensor proxy stored inside Megatron's 4-tuple ``state``."""

    entry_id: int
    shape: tuple[int, ...]
    dtype: Any
    _numel: int
    _element_size: int
    _is_pinned: bool

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._element_size

    def size(self) -> tuple[int, ...]:
        return self.shape

    def is_pinned(self) -> bool:
        return self._is_pinned


@dataclass
class _FGAOEntry:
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
    d2h_end_event: Any = None
    pinned_handle: PinnedBufferHandle | None = None
    slot_id: int = 0
    stored_bytes: int = 0
    encoded_by_codec: bool = False
    encode_time_s: float = 0.0
    decode_time_s: float = 0.0
    encode_error: BaseException | None = None
    decode_error: BaseException | None = None
    decode_handle: PinnedBufferHandle | None = None
    decode_wait_d2h_event: Any = None
    restored_gpu_tensor: Any = None
    h2d_staging_handle: PinnedBufferHandle | None = None
    h2d_end_event: Any = None
    native_encode_job_id: int = 0
    native_encode_wait_started: bool = False
    native_decode_job_id: int = 0
    decode_scheduled: bool = False
    decode_started: bool = False
    remaining_unpacks: int = 1
    storage_ref: Any = None
    dedup_key: tuple[Any, ...] | None = None
    is_demand: bool = False
    standalone: bool = False


@dataclass
class _ActiveOffloadCtx:
    handler: Any
    group: Any
    group_key: tuple[int, int, int, int, str]
    pending_flush_entries: list[_FGAOEntry]


@dataclass
class _ActiveReloadCtx:
    handler: Any
    group: Any
    group_key: tuple[int, int, int, int, str]
    entries: list[_FGAOEntry]


class MegatronFGAOAdaCodeAdapter:
    """Drop-in host-store adapter mounted onto Megatron-Core's ``ChunkOffloadHandler`` seam."""

    def __init__(
        self,
        *,
        mode: str = "adacode_deadline",
        selector: str = "contiguous_opt",
        block_shift: int = 10,
        min_elements: int = 1,
        pin_memory: bool = True,
        prefetch_depth: int = 6,
        codec_threads: int = 0,
        staging_budget_bytes: int = 0,
        raw_quota_bytes: int = 0,
        max_inflight_h2d_fraction: float = 0.35,
        min_compression_ratio: float = 1.15,
        deadline_safety_factor: float = 0.80,
        slack_s: float | None = None,
        dedup_storage: bool = True,
        use_nt_stores: bool | None = None,
        nt_store_policy: str | None = None,
        nt_store_llc_bytes: int = 0,
        fgao_module: Any = None,
        device_type: str = "auto",
        _backend: Any = None,
    ) -> None:
        if mode not in FGAO_MODES:
            raise ValueError(f"mode must be one of {FGAO_MODES}, got {mode!r}")
        from ..codecs.native_runtime import normalize_nt_store_policy

        self.mode = mode
        self.selector = selector
        self.block_shift = int(block_shift)
        self.min_elements = max(1, int(min_elements))
        self.pin_memory = bool(pin_memory)
        self.prefetch_depth = max(0, int(prefetch_depth))
        self.codec_threads = int(codec_threads)
        self.staging_budget_bytes = max(0, int(staging_budget_bytes))
        self.raw_quota_bytes = max(0, int(raw_quota_bytes))
        self.max_inflight_h2d_fraction = max(0.0, min(1.0, float(max_inflight_h2d_fraction)))
        self.slack_s = float(slack_s) if slack_s is not None else None
        self.dedup_storage = bool(dedup_storage)
        self.nt_store_policy = normalize_nt_store_policy(nt_store_policy, use_nt_stores)
        self.use_nt_stores = self.nt_store_policy == "on"
        self.nt_store_llc_bytes = max(0, int(nt_store_llc_bytes))
        self._fgao_module = fgao_module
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
        self._d2h_cond = threading.Condition()
        self._reaper_cond = threading.Condition()
        self._tls = threading.local()

        self._groups: dict[tuple[int, int, int, int, str], list[_FGAOEntry]] = {}
        self._entries_by_id: dict[int, _FGAOEntry] = {}
        self._dedup_by_group: dict[
            tuple[int, int, int, int, str], dict[tuple[Any, ...], _FGAOEntry]
        ] = {}
        self._group_pack_counts: dict[tuple[int, int, int, int, str], int] = {}
        self._group_commit_ts: dict[tuple[int, int, int, int, str], float] = {}
        self._chunk_idx_cache: dict[int, int] = {}
        self._group_idx_cache: dict[int, int] = {}
        self._known_streams: list[Any] = []
        self._next_entry_id = 1

        self._inflight_h2d: deque[_FGAOEntry] = deque()
        self._pending_d2h_q: deque[_FGAOEntry] = deque()
        self._d2h_active_count = 0
        self._stop_watcher = False
        self._d2h_watcher: threading.Thread | None = None

        self._inflight_encode_reap_q: deque[_FGAOEntry] = deque()
        self._inflight_encode_by_id: dict[int, _FGAOEntry] = {}
        self._reaper_active_count = 0
        self._stop_reaper = False
        self._encode_reaper: threading.Thread | None = None

        self._decode_pool: PriorityWorkerPool | None = None
        self.host_store: CompressedHostStore | None = None

        self._started = False
        self._shutting_down = False
        self._installed = False
        self._orig_methods: dict[tuple[Any, str], Any] = {}

        self._reset_counters()

    def _reset_counters(self) -> None:
        self._packed_tensors = 0
        self._unpacked_tensors = 0
        self._dedup_hits = 0
        self._dedup_saved_bytes = 0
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
        self._prefetch_requests = 0
        self._prefetch_hits = 0
        self._prefetch_in_progress_hits = 0
        self._prefetch_waits = 0
        self._prefetch_speculative_yields = 0
        self._h2d_pace_syncs = 0
        self._deadline_wait_s = 0.0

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

    def _create_event(self) -> Any:
        backend = self._runtime()
        if self._is_real_cuda_backend():
            return backend.create_event(enable_timing=False)
        return backend.create_event()

    def _remember_stream(self, stream: Any) -> None:
        if stream is None:
            return
        with self._lock:
            if not any(s is stream for s in self._known_streams):
                self._known_streams.append(stream)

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
            decode_workers = max(
                2,
                min(
                    4,
                    self.codec_threads if self.codec_threads > 0 else (os.cpu_count() or 4),
                ),
            )
            self._decode_pool = PriorityWorkerPool(max_workers=decode_workers)
            self._encode_reaper = threading.Thread(
                target=self._encode_reaper_loop,
                name="actc-fgao-encode-reaper",
                daemon=True,
            )
            self._encode_reaper.start()
            self._d2h_watcher = threading.Thread(
                target=self._d2h_watcher_loop,
                name="actc-fgao-d2h-watcher",
                daemon=True,
            )
            self._d2h_watcher.start()
        self._started = True

    def _note_host_locked(self) -> None:
        if self._live_pinned > self._peak_pinned_bytes:
            self._peak_pinned_bytes = self._live_pinned
        if self._live_compressed > self._peak_compressed_bytes:
            self._peak_compressed_bytes = self._live_compressed
        total = self._live_pinned + self._live_compressed
        if total > self._peak_host_bytes:
            self._peak_host_bytes = total

    def _resolve_group_key(self, handler: Any, group: Any) -> tuple[int, int, int, int, str]:
        fgao = self._fgao_module or resolve_megatron_fgao_module()
        mgr = fgao.PipelineOffloadManager.get_instance()
        pp_rank = getattr(mgr, "_pp_rank", 0)
        vp_stage = getattr(handler, "vpp_rank", 0)
        hid = id(handler)
        gid = id(group)
        with self._lock:
            chunk_idx = self._chunk_idx_cache.get(hid)
            if chunk_idx is None:
                cached = getattr(mgr, "_cached_chunks_forward", ())
                for idx, ch in enumerate(cached):
                    if ch is handler:
                        chunk_idx = idx
                        self._chunk_idx_cache[hid] = idx
                        break
                if chunk_idx is None:
                    chunk_idx = len(self._chunk_idx_cache)
                    self._chunk_idx_cache[hid] = chunk_idx

            group_idx = self._group_idx_cache.get(gid)
            if group_idx is None:
                groups = getattr(handler, "offload_groups", ())
                for idx, g in enumerate(groups):
                    if g is group:
                        group_idx = idx
                        self._group_idx_cache[gid] = idx
                        break
                if group_idx is None:
                    group_idx = len(self._group_idx_cache)
                    self._group_idx_cache[gid] = group_idx

        group_name = str(getattr(group, "_name", "default"))
        return (
            int(0 if pp_rank is None else pp_rank),
            int(0 if vp_stage is None else vp_stage),
            int(chunk_idx),
            int(group_idx),
            group_name,
        )

    @staticmethod
    def _speculative_reserve_fraction(rank: int) -> float:
        if rank <= 0:
            return 0.15
        if rank == 1:
            return 0.25
        return 0.40

    def _release_reaped_h2d(self, items: list[_FGAOEntry]) -> None:
        if not items:
            return
        assert self.host_store is not None
        for item in items:
            self.host_store.staging_pool.release(item.h2d_staging_handle)
            item.h2d_staging_handle = None
            item.h2d_end_event = None
            with self._stats_lock:
                self._live_pinned = max(0, self._live_pinned - item.raw_bytes)
                self._note_host_locked()
            if item.encoded_by_codec:
                self.calibration.record_observation(
                    item.site_key,
                    raw_bytes=item.raw_bytes,
                    stored_bytes=item.stored_bytes if item.stored_bytes > 0 else item.raw_bytes,
                    encode_s=item.encode_time_s,
                    decode_s=item.decode_time_s,
                    h2d_s=0.0,
                )

    def _reap_completed_h2d(self, *, wait: bool) -> None:
        assert self.host_store is not None
        backend = self._runtime()
        reaped: list[_FGAOEntry] = []
        with self._reap_lock:
            while self._inflight_h2d:
                item = self._inflight_h2d[0]
                if not wait and item.h2d_end_event is not None and not backend.event_query(item.h2d_end_event):
                    break
                self._inflight_h2d.popleft()
                if wait and item.h2d_end_event is not None:
                    backend.event_synchronize(item.h2d_end_event)
                reaped.append(item)
        self._release_reaped_h2d(reaped)

    def _pace_inflight_h2d(self) -> int:
        if not self._started or self.host_store is None:
            return 0
        self._reap_completed_h2d(wait=False)
        if self.staging_budget_bytes <= 0 or self.max_inflight_h2d_fraction <= 0.0:
            return 0
        backend = self._runtime()
        h2d_cap = int(self.staging_budget_bytes * self.max_inflight_h2d_fraction)
        hard_cap = int(self.staging_budget_bytes * 0.70)
        synced_batches = 0
        while True:
            ev_to_sync: Any = None
            batch: list[_FGAOEntry] = []
            with self._reap_lock:
                if not self._inflight_h2d:
                    break
                inflight_bytes = sum(it.raw_bytes for it in self._inflight_h2d)
                distinct_events = len({id(it.h2d_end_event) for it in self._inflight_h2d})
                if not ((inflight_bytes > h2d_cap and distinct_events >= 2) or inflight_bytes > hard_cap):
                    break
                first = self._inflight_h2d.popleft()
                ev_to_sync = first.h2d_end_event
                batch.append(first)
                if ev_to_sync is not None:
                    while self._inflight_h2d and self._inflight_h2d[0].h2d_end_event is ev_to_sync:
                        batch.append(self._inflight_h2d.popleft())
            if ev_to_sync is not None:
                backend.event_synchronize(ev_to_sync)
            self._release_reaped_h2d(batch)
            with self._stats_lock:
                self._h2d_pace_syncs += 1
            synced_batches += 1
        return synced_batches

    def _on_backpressure(self) -> None:
        self._reap_completed_h2d(wait=False)
        batch: list[_FGAOEntry] = []
        ev_to_sync: Any = None
        with self._reap_lock:
            if self._inflight_h2d:
                first = self._inflight_h2d.popleft()
                ev_to_sync = first.h2d_end_event
                batch.append(first)
                if ev_to_sync is not None:
                    while (
                        self._inflight_h2d
                        and self._inflight_h2d[0].h2d_end_event is ev_to_sync
                    ):
                        batch.append(self._inflight_h2d.popleft())
        if batch:
            backend = self._runtime()
            if ev_to_sync is not None:
                backend.event_synchronize(ev_to_sync)
            self._release_reaped_h2d(batch)

        ctx: _ActiveOffloadCtx | None = getattr(self._tls, "active_offload_ctx", None)
        if ctx is not None and ctx.pending_flush_entries:
            flush_list = list(ctx.pending_flush_entries)
            ctx.pending_flush_entries.clear()
            backend = self._runtime()
            stream = getattr(ctx.handler, "d2h_stream", None)
            d2h_ev = self._create_event()
            if stream is not None:
                backend.record_event(d2h_ev, stream)
            else:
                backend.record_event(
                    d2h_ev,
                    backend.current_stream(getattr(backend, "default_device_type", "cuda")),
                )
            self._enqueue_staging_entries(flush_list, d2h_ev)

    def _has_pending_staging_release(self) -> bool:
        ctx: _ActiveOffloadCtx | None = getattr(self._tls, "active_offload_ctx", None)
        if ctx is not None and ctx.pending_flush_entries:
            return True
        with self._d2h_cond:
            if self._pending_d2h_q or self._d2h_active_count > 0:
                return True
        with self._reaper_cond:
            if (
                self._inflight_encode_by_id
                or self._inflight_encode_reap_q
                or self._reaper_active_count > 0
            ):
                return True
        with self._reap_lock:
            if self._inflight_h2d:
                return True
        return False

    def _enqueue_staging_entries(self, entries: list[_FGAOEntry], d2h_event: Any) -> None:
        if self.mode not in ("adacode_strict", "adacode_deadline"):
            return
        to_queue: list[_FGAOEntry] = []
        for entry in entries:
            with entry.lock:
                if entry.state == "staging_d2h":
                    entry.d2h_end_event = d2h_event
                    to_queue.append(entry)
        if to_queue:
            with self._d2h_cond:
                self._pending_d2h_q.extend(to_queue)
                self._d2h_cond.notify_all()

    def _dedup_key_for_tensor(self, tensor: Any, shape: tuple[int, ...]) -> tuple[Any, ...] | None:
        if not self.dedup_storage or not hasattr(tensor, "untyped_storage"):
            return None
        try:
            st = tensor.untyped_storage()
            if int(st.nbytes()) <= 0:
                return None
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
        handler: Any,
        src_tensor: Any,
        *,
        pin_memory: bool,
        use_cpu_pool: bool,
    ) -> tuple[Any, _AdaCodeOffloadState, bool, Any]:
        self._ensure_started()
        assert self.host_store is not None
        backend = self._runtime()

        ctx: _ActiveOffloadCtx | None = getattr(self._tls, "active_offload_ctx", None)
        standalone = ctx is None
        if ctx is not None:
            group_key = ctx.group_key
        else:
            group_key = (0, int(getattr(handler, "vpp_rank", 0) or 0), 0, id(handler) & 0xFFFF, "direct")

        orig_device = src_tensor.device
        view_meta = None
        copied_contiguous = False
        if not src_tensor.is_contiguous():
            storage = src_tensor.untyped_storage()
            element_size = src_tensor.element_size()
            covered_bytes = src_tensor.numel() * element_size
            min_cov = getattr(handler, "BASE_OFFLOAD_MIN_COVERAGE", 0.5)
            if storage.nbytes() % element_size == 0 and covered_bytes >= min_cov * storage.nbytes():
                view_meta = (
                    tuple(int(s) for s in src_tensor.size()),
                    tuple(int(s) for s in src_tensor.stride()),
                    int(src_tensor.storage_offset()),
                )
                src_tensor = backend.torch.empty(
                    0, dtype=src_tensor.dtype, device=src_tensor.device
                ).set_(storage)
            else:
                src_tensor = src_tensor.contiguous()
                copied_contiguous = True

        self._reap_completed_h2d(wait=False)

        shape = tuple(int(dim) for dim in src_tensor.shape)
        numel = int(src_tensor.numel())
        dtype = src_tensor.dtype
        elem_size = int(src_tensor.element_size())
        raw_bytes = numel * elem_size

        dedup_key = self._dedup_key_for_tensor(src_tensor, shape)
        if dedup_key is not None:
            with self._lock:
                existing = self._dedup_by_group.get(group_key, {}).get(dedup_key)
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
                        proxy = _AdaCodeOffloadState(
                            entry_id=existing.entry_id,
                            shape=shape,
                            dtype=dtype,
                            _numel=numel,
                            _element_size=elem_size,
                            _is_pinned=self.pin_memory and pin_memory,
                        )
                        return (orig_device, proxy, use_cpu_pool, view_meta)

        with self._lock:
            entry_idx = self._next_entry_id
            self._next_entry_id += 1
            group_ordinal = self._group_pack_counts.get(group_key, 0)
            self._group_pack_counts[group_key] = group_ordinal + 1

        pp, vp, mb, layer, mgrp = group_key
        site_key = (pp, vp, mb, layer, f"{mgrp}#{group_ordinal}")

        # Explicit BF16 + even-byte gating; FP32/int64/FP8 route straight to raw_pinned.
        can_encode_dtype = (
            backend.is_bf16(src_tensor)
            and numel >= self.min_elements
            and (raw_bytes % 2 == 0)
        )
        if not can_encode_dtype or self.mode == "raw":
            route = "raw_pinned"
        else:
            lifetime_s = self.calibration.lifetime_for(group_key)
            route = self.admit.decide(
                site_key,
                raw_bytes,
                mode=self.mode,
                slack_s=self.slack_s,
                calibration=self.calibration,
                staging_pool=self.host_store.staging_pool,
                lifetime_s=lifetime_s,
            )

        is_raw_quota = route == "raw_pinned"
        pinned_handle = self.host_store.staging_pool.acquire(
            shape,
            dtype,
            raw_bytes,
            is_raw_quota=is_raw_quota,
            wait_if_full=True,
            on_wait=self._on_backpressure,
            can_progress=self._has_pending_staging_release,
        )

        d2h_stream = getattr(handler, "d2h_stream", None)
        self._remember_stream(d2h_stream)
        backend.copy_async(pinned_handle.tensor, src_tensor)
        if copied_contiguous:
            stream_obj = d2h_stream if d2h_stream is not None else backend.current_stream(orig_device)
            backend.record_stream(src_tensor, stream_obj)
        elif standalone:
            stream_obj = d2h_stream if d2h_stream is not None else backend.current_stream(orig_device)
            backend.record_stream(src_tensor, stream_obj)

        should_compress = route in ("compress", "backpressure_compress") and can_encode_dtype
        # Shape-invariant key_hash so MoE dynamic-token groups share codebook priors across steps.
        key_hash = hash((pp, vp, layer, mgrp, group_ordinal)) & 0xFFFFFFFFFFFFFFFF
        entry = _FGAOEntry(
            entry_id=entry_idx,
            group_key=group_key,
            site_key=site_key,
            shape=shape,
            dtype=dtype,
            device=orig_device,
            numel=numel,
            raw_bytes=raw_bytes,
            key_hash=key_hash,
            route=route,
            lock=threading.Lock(),
            encode_done=threading.Event(),
            decode_done=threading.Event(),
            state="staging_d2h" if should_compress else "raw_only",
            pinned_handle=pinned_handle,
            storage_ref=_make_storage_weakref(src_tensor) if dedup_key is not None else None,
            dedup_key=dedup_key,
            standalone=standalone,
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

        if should_compress:
            if ctx is not None:
                ctx.pending_flush_entries.append(entry)
                if sum(e.raw_bytes for e in ctx.pending_flush_entries) >= 32 * 1024 * 1024:
                    flush_list = list(ctx.pending_flush_entries)
                    ctx.pending_flush_entries.clear()
                    d2h_ev = self._create_event()
                    stream_obj = (
                        d2h_stream
                        if d2h_stream is not None
                        else backend.current_stream(orig_device)
                    )
                    backend.record_event(d2h_ev, stream_obj)
                    self._enqueue_staging_entries(flush_list, d2h_ev)
            else:
                d2h_ev = self._create_event()
                stream_obj = d2h_stream if d2h_stream is not None else backend.current_stream(orig_device)
                backend.record_event(d2h_ev, stream_obj)
                self._enqueue_staging_entries([entry], d2h_ev)

        proxy = _AdaCodeOffloadState(
            entry_id=entry_idx,
            shape=shape,
            dtype=dtype,
            _numel=numel,
            _element_size=elem_size,
            _is_pinned=self.pin_memory and pin_memory,
        )
        return (orig_device, proxy, use_cpu_pool, view_meta)

    def _d2h_watcher_loop(self) -> None:
        backend = self._runtime()
        assert self.host_store is not None
        store = self.host_store.native_store
        assert store is not None
        use_ooo_reaper = hasattr(store, "wait_next_encode")

        while True:
            ready_batch: list[_FGAOEntry] = []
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
                    self._d2h_cond.wait(timeout=0.00005)
                    continue

            if not ready_batch:
                continue

            try:
                for entry in ready_batch:
                    with entry.lock:
                        if entry.state != "staging_d2h":
                            continue
                        if self._shutting_down:
                            entry.state = "cancelled"
                            entry.encode_done.set()
                            continue
                        assert entry.pinned_handle is not None
                        entry.state = "queued"
                        entry.d2h_end_event = None
                        with self._reaper_cond:
                            job_id = store.submit_encode(
                                entry.key_hash,
                                entry.pinned_handle.data_ptr(),
                                entry.numel,
                                score=float(-entry.entry_id),
                            )
                            entry.native_encode_job_id = job_id
                            self._inflight_encode_by_id[job_id] = entry
                            if not use_ooo_reaper:
                                self._inflight_encode_reap_q.append(entry)
                            self._reaper_cond.notify()
            finally:
                with self._d2h_cond:
                    self._d2h_active_count -= len(ready_batch)
                    self._d2h_cond.notify_all()

    def _handle_encode_result(self, entry: _FGAOEntry, res: Any) -> None:
        assert self.host_store is not None
        store = self.host_store.native_store
        assert store is not None

        if res.status == store.STATUS_COMPLETED:
            with entry.lock:
                pinned_h = entry.pinned_handle
                entry.pinned_handle = None
                entry.native_encode_job_id = 0
                entry.slot_id = res.slot_id
                entry.stored_bytes = int(res.stored_bytes)
                entry.encoded_by_codec = True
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

    def _encode_reaper_loop(self) -> None:
        assert self.host_store is not None
        store = self.host_store.native_store
        assert store is not None
        use_ooo_reaper = hasattr(store, "wait_next_encode")

        while True:
            if use_ooo_reaper:
                with self._reaper_cond:
                    while not self._inflight_encode_by_id and not self._stop_reaper:
                        self._reaper_cond.wait()
                    if self._stop_reaper and not self._inflight_encode_by_id:
                        return
                popped = store.wait_next_encode(timeout_s=0.005)
                if popped is None:
                    continue
                job_id, res = popped
                with self._reaper_cond:
                    entry = self._inflight_encode_by_id.pop(job_id, None)
                    if entry is None:
                        continue
                    self._reaper_active_count += 1
                try:
                    self._handle_encode_result(entry, res)
                finally:
                    with self._reaper_cond:
                        self._reaper_active_count -= 1
                        self._reaper_cond.notify_all()
            else:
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
                    with self._reaper_cond:
                        self._inflight_encode_by_id.pop(job_id, None)
                    self._handle_encode_result(entry, res)
                finally:
                    with self._reaper_cond:
                        self._reaper_active_count -= 1
                        self._reaper_cond.notify_all()

    def _run_stage1_decode(
        self,
        entry: _FGAOEntry,
        *,
        priority_tier: int,
        deadline_ms: float,
        speculative_reserve_fraction: float = 0.5,
    ) -> None:
        assert self.host_store is not None
        store = self.host_store.native_store

        with entry.lock:
            if priority_tier == 0:
                entry.is_demand = True
            if entry.decode_done.is_set():
                return
            if entry.decode_started:
                if priority_tier > 0:
                    return
                already_started = True
            elif self._shutting_down:
                entry.state = "cancelled"
                if entry.decode_error is None:
                    entry.decode_error = RuntimeError("FGAO adapter shutting down")
                entry.decode_done.set()
                return
            else:
                entry.decode_started = True
                already_started = False
        if already_started:
            entry.decode_done.wait()
            return

        slot_id = 0
        stored = 0
        dst_handle: PinnedBufferHandle | None = None
        staging_accounted = False
        try:
            allow_bypass = (self.mode == "adacode_deadline") and self.calibration.finalized
            with entry.lock:
                if entry.decode_done.is_set():
                    return
                if self._shutting_down:
                    entry.state = "cancelled"
                    if entry.decode_error is None:
                        entry.decode_error = RuntimeError("FGAO adapter shutting down")
                    entry.decode_done.set()
                    return
                if entry.state == "raw_only" or (allow_bypass and entry.state == "staging_d2h"):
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
                        cancelled_jid = entry.native_encode_job_id
                        entry.native_encode_job_id = 0
                        entry.state = "raw_only"
                        entry.stored_bytes = entry.raw_bytes
                        entry.encode_done.set()
                        entry.decode_handle = entry.pinned_handle
                        entry.pinned_handle = None
                        entry.decode_wait_d2h_event = entry.d2h_end_event
                        entry.d2h_end_event = None
                        entry.decode_done.set()
                        with self._reaper_cond:
                            self._inflight_encode_by_id.pop(cancelled_jid, None)
                            self._reaper_cond.notify_all()
                        with self._stats_lock:
                            self._raw_tensors += 1
                            self._compressed_bytes += entry.raw_bytes
                            self._payload_bytes += entry.raw_bytes
                        return

            entry.encode_done.wait()
            if (not entry.is_demand) and priority_tier > 0:
                self._reap_completed_h2d(wait=False)

            with entry.lock:
                if entry.decode_done.is_set():
                    return
                if self._shutting_down:
                    entry.state = "cancelled"
                    if entry.decode_error is None:
                        entry.decode_error = RuntimeError("FGAO adapter shutting down")
                    entry.decode_done.set()
                    return
                if entry.state == "error":
                    entry.decode_error = entry.encode_error
                    entry.decode_done.set()
                    return
                if entry.state == "cancelled":
                    entry.decode_error = RuntimeError("FGAO entry cancelled before decode")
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
                is_speculative = (not entry.is_demand) and priority_tier > 0
                slot_id = entry.slot_id
                stored = entry.stored_bytes
                entry.slot_id = 0
                tier = 0 if entry.is_demand else priority_tier

            if slot_id == 0:
                entry.decode_done.set()
                return

            assert store is not None
            if self._shutting_down:
                raise RuntimeError("FGAO adapter shutting down")
            if is_speculative:
                dst_handle = self.host_store.staging_pool.try_acquire_speculative(
                    entry.shape,
                    entry.dtype,
                    entry.raw_bytes,
                    reserve_fraction=speculative_reserve_fraction,
                )
                if dst_handle is None:
                    with entry.lock:
                        if not entry.is_demand and not self._shutting_down:
                            entry.slot_id = slot_id
                            slot_id = 0
                            entry.decode_started = False
                            entry.decode_scheduled = False
                            with self._stats_lock:
                                self._prefetch_speculative_yields += 1
                            return
            if dst_handle is None:
                dst_handle = self.host_store.staging_pool.acquire(
                    entry.shape,
                    entry.dtype,
                    entry.raw_bytes,
                    wait_if_full=True,
                    on_wait=self._on_backpressure,
                    can_progress=self._has_pending_staging_release,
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
                raise RuntimeError(f"FGAO decode failed (status={res.status})")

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
            if slot_id != 0 and store is not None:
                store.free_slot(slot_id)
            if dst_handle is not None:
                self.host_store.staging_pool.release(dst_handle)
            with self._stats_lock:
                if staging_accounted:
                    self._live_pinned = max(0, self._live_pinned - entry.raw_bytes)
                if stored > 0:
                    self._live_compressed = max(0, self._live_compressed - stored)
                self._note_host_locked()
            with entry.lock:
                entry.decode_error = exc
                entry.state = "error"
                entry.decode_done.set()

    def _schedule_group_stage1(
        self,
        group_key: tuple[int, int, int, int, str],
        *,
        rank: int = 0,
        deadline_ms: float,
    ) -> None:
        if self.mode == "resident" or self._shutting_down:
            return
        self._ensure_started()
        priority = 1 + max(0, int(rank))
        reserve_fraction = self._speculative_reserve_fraction(rank)
        with self._lock:
            entries = list(self._groups.get(group_key, ()))
        for entry in entries:
            with entry.lock:
                if entry.decode_done.is_set() or entry.decode_started or entry.decode_scheduled:
                    continue
                if self._decode_pool is not None:
                    entry.decode_scheduled = True
            if self._decode_pool is None:
                self._run_stage1_decode(
                    entry,
                    priority_tier=priority,
                    deadline_ms=deadline_ms,
                    speculative_reserve_fraction=reserve_fraction,
                )
            else:
                self._decode_pool.submit(
                    priority,
                    lambda e=entry, dm=deadline_ms, pr=priority, rf=reserve_fraction: self._run_stage1_decode(
                        e,
                        priority_tier=pr,
                        deadline_ms=dm,
                        speculative_reserve_fraction=rf,
                    ),
                )

    def _schedule_lookahead(self, handler: Any, *, skip_top: bool = False) -> None:
        if self.prefetch_depth <= 0 or self.mode not in ("adacode_strict", "adacode_deadline"):
            return
        groups_to_reload = list(getattr(handler, "_groups_to_reload", ()))
        upcoming: list[tuple[Any, Any]] = []
        start_offset = 2 if skip_top else 1
        for idx in range(start_offset, len(groups_to_reload) + 1):
            upcoming.append((handler, groups_to_reload[-idx]))
            if len(upcoming) >= self.prefetch_depth:
                break

        if len(upcoming) < self.prefetch_depth:
            fgao = self._fgao_module or resolve_megatron_fgao_module()
            mgr = fgao.PipelineOffloadManager.get_instance()
            front_chunk = mgr.front_backward_chunk()
            if (
                front_chunk is not None
                and front_chunk is not handler
                and getattr(front_chunk, "_offloaded_group_index", -1)
                == getattr(front_chunk, "_max_group_size", -2)
            ):
                for g in reversed(getattr(front_chunk, "_groups_to_reload", ())):
                    upcoming.append((front_chunk, g))
                    if len(upcoming) >= self.prefetch_depth:
                        break

        for rank, (ch, grp) in enumerate(upcoming):
            gk = self._resolve_group_key(ch, grp)
            self._schedule_group_stage1(gk, rank=rank, deadline_ms=float(rank + 1))

    def _reload_state(
        self,
        handler: Any,
        state: tuple[Any, _AdaCodeOffloadState, bool, Any],
        non_blocking: bool | None = None,
    ) -> Any:
        del non_blocking
        self._ensure_started()
        assert self.host_store is not None
        backend = self._runtime()

        dev, proxy, _use_cpu_pool, view_meta = state
        with self._lock:
            entry = self._entries_by_id.get(proxy.entry_id)
        if entry is None:
            raise RuntimeError(f"Missing FGAO entry {proxy.entry_id}")

        active_reload: _ActiveReloadCtx | None = getattr(self._tls, "active_reload_ctx", None)
        with entry.lock:
            if entry.restored_gpu_tensor is not None:
                gpu_tensor = entry.restored_gpu_tensor
                entry.remaining_unpacks = max(0, entry.remaining_unpacks - 1)
                rem_after = entry.remaining_unpacks
                h2d_ev = entry.h2d_end_event
                with self._stats_lock:
                    self._unpacked_tensors += 1
                if active_reload is None and rem_after == 0:
                    entry.restored_gpu_tensor = None
                    entry.state = "consumed"
                else:
                    rem_after = -1
            else:
                dec_job = entry.native_decode_job_id
                entry.is_demand = True
                rem_after = -2
                h2d_ev = None
        if rem_after >= -1:
            if active_reload is None and h2d_ev is not None:
                backend.wait_event(backend.current_stream(dev), h2d_ev)
            if rem_after == 0:
                with self._lock:
                    self._entries_by_id.pop(entry.entry_id, None)
                with self._reap_lock:
                    self._inflight_h2d.append(entry)
                self._reap_completed_h2d(wait=False)
            if view_meta is not None:
                size, stride, offset = view_meta
                return gpu_tensor.as_strided(size, stride, offset)
            return gpu_tensor

        if dec_job != 0 and self.host_store.native_store is not None:
            self.host_store.native_store.promote_job(dec_job, new_tier=0, deadline_ms=0.0)

        with entry.lock:
            was_ready = entry.decode_done.is_set()
            was_started = entry.decode_started
        if not was_ready:
            wait_t0 = time.perf_counter()
            self._run_stage1_decode(entry, priority_tier=0, deadline_ms=0.0)
            entry.decode_done.wait()
            wait_s = time.perf_counter() - wait_t0
            with self._stats_lock:
                self._prefetch_requests += 1
                self._prefetch_waits += 1
                if was_started:
                    self._prefetch_in_progress_hits += 1
                self._deadline_wait_s += wait_s
        else:
            with self._stats_lock:
                self._prefetch_requests += 1
                self._prefetch_hits += 1

        with entry.lock:
            if entry.decode_error is not None:
                raise entry.decode_error
            if entry.restored_gpu_tensor is not None:
                gpu_tensor = entry.restored_gpu_tensor
                entry.remaining_unpacks = max(0, entry.remaining_unpacks - 1)
                with self._stats_lock:
                    self._unpacked_tensors += 1
                if view_meta is not None:
                    size, stride, offset = view_meta
                    return gpu_tensor.as_strided(size, stride, offset)
                return gpu_tensor
            staging = entry.decode_handle
            wait_d2h_ev = entry.decode_wait_d2h_event
            entry.decode_handle = None
            entry.decode_wait_d2h_event = None

        assert staging is not None
        active_reload: _ActiveReloadCtx | None = getattr(self._tls, "active_reload_ctx", None)
        cur_stream = (
            getattr(handler, "h2d_stream", None)
            if active_reload is not None
            else backend.current_stream(dev)
        )
        if cur_stream is None:
            cur_stream = backend.current_stream(dev)
        self._remember_stream(cur_stream)

        if wait_d2h_ev is not None:
            backend.wait_event(cur_stream, wait_d2h_ev)

        gpu_tensor = backend.empty_device(proxy.shape, proxy.dtype, dev)
        backend.copy_async(gpu_tensor, staging.tensor)
        backend.record_stream(gpu_tensor, cur_stream)

        with entry.lock:
            entry.h2d_staging_handle = staging
            entry.restored_gpu_tensor = gpu_tensor
            entry.remaining_unpacks = max(0, entry.remaining_unpacks - 1)
            entry.state = "restored"

        with self._stats_lock:
            self._cpu_to_gpu_bytes += entry.raw_bytes
            self._unpacked_tensors += 1

        if active_reload is not None:
            active_reload.entries.append(entry)
        else:
            h2d_ev = self._create_event()
            backend.record_event(h2d_ev, cur_stream)
            with entry.lock:
                entry.h2d_end_event = h2d_ev
                rem = entry.remaining_unpacks
                if rem == 0:
                    entry.restored_gpu_tensor = None
                    entry.state = "consumed"
            if rem == 0:
                with self._lock:
                    self._entries_by_id.pop(entry.entry_id, None)
                with self._reap_lock:
                    self._inflight_h2d.append(entry)
                self._reap_completed_h2d(wait=False)

        if view_meta is not None:
            size, stride, offset = view_meta
            return gpu_tensor.as_strided(size, stride, offset)
        return gpu_tensor

    def _retire_group_entries(
        self,
        group_key: tuple[int, int, int, int, str],
        reload_event: Any,
        entries_reloaded: list[_FGAOEntry],
    ) -> None:
        with self._lock:
            entries = self._groups.pop(group_key, [])
            self._dedup_by_group.pop(group_key, None)
            self._group_pack_counts.pop(group_key, None)
            for e in entries:
                self._entries_by_id.pop(e.entry_id, None)

        seen_ids = {e.entry_id for e in entries_reloaded}
        to_reap: list[_FGAOEntry] = []
        for entry in entries_reloaded:
            with entry.lock:
                entry.restored_gpu_tensor = None
                entry.state = "consumed"
                if entry.h2d_staging_handle is not None:
                    entry.h2d_end_event = reload_event
                    to_reap.append(entry)
        for entry in entries:
            if entry.entry_id in seen_ids:
                continue
            with entry.lock:
                entry.restored_gpu_tensor = None
                entry.state = "consumed"
                if entry.h2d_staging_handle is not None:
                    entry.h2d_end_event = reload_event
                    to_reap.append(entry)
                elif entry.decode_handle is not None and self.host_store is not None:
                    self.host_store.staging_pool.release(entry.decode_handle)
                    entry.decode_handle = None
                    with self._stats_lock:
                        self._live_pinned = max(0, self._live_pinned - entry.raw_bytes)
                        self._note_host_locked()
                elif entry.pinned_handle is not None and self.host_store is not None:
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

    def install(self, fgao_module: Any | None = None) -> "MegatronFGAOAdaCodeAdapter":
        """Patch Megatron-Core's ``ChunkOffloadHandler`` host-store seam reversibly."""
        if self._installed:
            return self
        if fgao_module is not None:
            self._fgao_module = fgao_module
        elif self._fgao_module is None:
            self._fgao_module = resolve_megatron_fgao_module()
        fgao = self._fgao_module

        ChunkHandler = fgao.ChunkOffloadHandler
        PipelineMgr = fgao.PipelineOffloadManager
        self._orig_methods = {
            (ChunkHandler, "offload"): ChunkHandler.offload,
            (ChunkHandler, "reload"): ChunkHandler.reload,
            (ChunkHandler, "bulk_offload_group"): ChunkHandler.bulk_offload_group,
            (ChunkHandler, "bulk_reload_group"): ChunkHandler.bulk_reload_group,
            (ChunkHandler, "on_group_commit_backward"): ChunkHandler.on_group_commit_backward,
            (ChunkHandler, "on_group_start_backward"): ChunkHandler.on_group_start_backward,
            (ChunkHandler, "pre_reload_last_layer"): ChunkHandler.pre_reload_last_layer,
            (PipelineMgr, "reset"): PipelineMgr.reset,
        }

        adapter = self
        orig_offload = self._orig_methods[(ChunkHandler, "offload")]
        orig_reload = self._orig_methods[(ChunkHandler, "reload")]
        orig_bulk_offload = self._orig_methods[(ChunkHandler, "bulk_offload_group")]
        orig_bulk_reload = self._orig_methods[(ChunkHandler, "bulk_reload_group")]
        orig_commit_bwd = self._orig_methods[(ChunkHandler, "on_group_commit_backward")]
        orig_start_bwd = self._orig_methods[(ChunkHandler, "on_group_start_backward")]
        orig_pre_reload = self._orig_methods[(ChunkHandler, "pre_reload_last_layer")]
        orig_mgr_reset = self._orig_methods[(PipelineMgr, "reset")]

        def wrapped_offload(handler_self: Any, src_tensor: Any, pin_memory: bool = True, use_cpu_pool: bool = True) -> Any:
            if not adapter._installed:
                return orig_offload(handler_self, src_tensor, pin_memory=pin_memory, use_cpu_pool=use_cpu_pool)
            return adapter._pack_tensor(
                handler_self,
                src_tensor,
                pin_memory=pin_memory,
                use_cpu_pool=use_cpu_pool,
            )

        def wrapped_reload(handler_self: Any, state: Any, non_blocking: Any = None) -> Any:
            if (
                adapter._installed
                and isinstance(state, tuple)
                and len(state) == 4
                and isinstance(state[1], _AdaCodeOffloadState)
            ):
                return adapter._reload_state(handler_self, state, non_blocking=non_blocking)
            return orig_reload(handler_self, state, non_blocking=non_blocking)

        def wrapped_bulk_offload(handler_self: Any, group_to_offload: Any) -> Any:
            adapter._remember_stream(getattr(handler_self, "d2h_stream", None))
            gk = adapter._resolve_group_key(handler_self, group_to_offload)
            ctx = _ActiveOffloadCtx(
                handler=handler_self,
                group=group_to_offload,
                group_key=gk,
                pending_flush_entries=[],
            )
            prev_ctx = getattr(adapter._tls, "active_offload_ctx", None)
            adapter._tls.active_offload_ctx = ctx
            try:
                res = orig_bulk_offload(handler_self, group_to_offload)
            finally:
                adapter._tls.active_offload_ctx = prev_ctx
            adapter._group_commit_ts[gk] = time.perf_counter()
            if ctx.pending_flush_entries:
                adapter._enqueue_staging_entries(
                    ctx.pending_flush_entries,
                    getattr(group_to_offload, "_offload_event", None),
                )
            return res

        def wrapped_bulk_reload(handler_self: Any) -> Any:
            adapter._remember_stream(getattr(handler_self, "h2d_stream", None))
            groups_to_reload = getattr(handler_self, "_groups_to_reload", ())
            if not groups_to_reload:
                return orig_bulk_reload(handler_self)
            adapter._pace_inflight_h2d()
            if getattr(handler_self, "do_offload", True):
                adapter._schedule_lookahead(handler_self, skip_top=True)
            group_to_reload = groups_to_reload[-1]
            gk = adapter._resolve_group_key(handler_self, group_to_reload)
            commit_ts = adapter._group_commit_ts.pop(gk, None)
            if commit_ts is not None:
                adapter.calibration.record_group_lifetime(gk, time.perf_counter() - commit_ts)

            with adapter._lock:
                grp_entries = list(adapter._groups.get(gk, ()))
            for entry in grp_entries:
                with entry.lock:
                    entry.is_demand = True
                    dec_job = entry.native_decode_job_id
                    need_kick = (
                        adapter._decode_pool is not None
                        and not entry.decode_done.is_set()
                        and not entry.decode_started
                        and not entry.decode_scheduled
                    )
                    if need_kick:
                        entry.decode_scheduled = True
                if dec_job != 0 and adapter.host_store and adapter.host_store.native_store:
                    adapter.host_store.native_store.promote_job(dec_job, new_tier=0, deadline_ms=0.0)
                elif need_kick and adapter._decode_pool is not None:
                    adapter._decode_pool.submit(
                        0,
                        lambda e=entry: adapter._run_stage1_decode(
                            e,
                            priority_tier=0,
                            deadline_ms=0.0,
                        ),
                    )

            ctx = _ActiveReloadCtx(
                handler=handler_self,
                group=group_to_reload,
                group_key=gk,
                entries=[],
            )
            prev_ctx = getattr(adapter._tls, "active_reload_ctx", None)
            adapter._tls.active_reload_ctx = ctx
            try:
                res = orig_bulk_reload(handler_self)
            finally:
                adapter._tls.active_reload_ctx = prev_ctx
            adapter._retire_group_entries(
                gk,
                getattr(group_to_reload, "_reload_event", None),
                ctx.entries,
            )
            return res

        def wrapped_on_group_start_backward(handler_self: Any) -> Any:
            res = orig_start_bwd(handler_self)
            if getattr(handler_self, "do_offload", True):
                adapter._schedule_lookahead(handler_self, skip_top=False)
            return res

        def wrapped_pre_reload_last_layer(handler_self: Any) -> Any:
            res = orig_pre_reload(handler_self)
            adapter._schedule_lookahead(handler_self, skip_top=False)
            return res

        def wrapped_on_group_commit_backward(handler_self: Any, name: Any) -> Any:
            res = orig_commit_bwd(handler_self, name)
            if adapter._started and adapter.host_store is not None:
                adapter._pace_inflight_h2d()
            if getattr(handler_self, "do_offload", True):
                adapter._schedule_lookahead(handler_self, skip_top=False)
            return res

        def wrapped_mgr_reset(mgr_self: Any, process_group: Any = None) -> Any:
            was_warmup = bool(getattr(mgr_self, "_is_warmup", False))
            has_fwds = len(getattr(mgr_self, "_cached_chunks_forward", ())) > 0
            adapter._remember_stream(getattr(mgr_self, "_d2h_stream", None))
            adapter._remember_stream(getattr(mgr_self, "_h2d_stream", None))
            adapter.end_step()
            res = orig_mgr_reset(mgr_self, process_group=process_group)
            if was_warmup and has_fwds and not bool(getattr(mgr_self, "_is_warmup", True)):
                adapter.post_warmup_callback()
            return res

        ChunkHandler.offload = wrapped_offload
        ChunkHandler.reload = wrapped_reload
        ChunkHandler.bulk_offload_group = wrapped_bulk_offload
        ChunkHandler.bulk_reload_group = wrapped_bulk_reload
        ChunkHandler.on_group_commit_backward = wrapped_on_group_commit_backward
        ChunkHandler.on_group_start_backward = wrapped_on_group_start_backward
        ChunkHandler.pre_reload_last_layer = wrapped_pre_reload_last_layer
        PipelineMgr.reset = wrapped_mgr_reset
        self._installed = True
        return self

    def uninstall(self) -> None:
        """Restore original Megatron-Core ``ChunkOffloadHandler`` / ``PipelineOffloadManager`` methods."""
        if not self._installed:
            return
        for (cls_obj, attr), orig in self._orig_methods.items():
            setattr(cls_obj, attr, orig)
        self._orig_methods.clear()
        self._installed = False

    def post_warmup_callback(self) -> dict[str, int]:
        return self.calibration.finalize_warmup()

    def end_step(self) -> None:
        """Drain background queues, synchronize streams, and release any unconsumed entries."""
        if not self._started:
            return
        while True:
            with self._d2h_cond:
                while self._pending_d2h_q or self._d2h_active_count > 0:
                    self._d2h_cond.wait(timeout=0.001)
            if self.host_store is not None:
                self.host_store.wait_idle()
            with self._reaper_cond:
                while (
                    self._inflight_encode_by_id
                    or self._inflight_encode_reap_q
                    or self._reaper_active_count > 0
                ):
                    self._reaper_cond.wait(timeout=0.001)
            if self._decode_pool is not None:
                self._decode_pool.wait_idle()
            with self._d2h_cond, self._reaper_cond:
                if (
                    not self._pending_d2h_q
                    and self._d2h_active_count == 0
                    and not self._inflight_encode_by_id
                    and not self._inflight_encode_reap_q
                    and self._reaper_active_count == 0
                ):
                    break

        backend = self._runtime()
        with self._lock:
            streams = list(self._known_streams)
            leftover_keys = list(self._groups.keys())
            self._group_pack_counts.clear()
            self._group_commit_ts.clear()
        for stream in streams:
            backend.stream_synchronize(stream)
        self._reap_completed_h2d(wait=True)
        for gk in leftover_keys:
            self._retire_group_entries(gk, None, [])
        self._reap_completed_h2d(wait=True)

    def reset_measurements(self) -> None:
        self.end_step()
        self.admit.reset()
        self.calibration.reset_lookup_stats()
        with self._stats_lock:
            if self._live_pinned or self._live_compressed:
                raise RuntimeError("cannot reset MegatronFGAOAdaCodeAdapter while host buffers are live")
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
            prefetch_hit_rate = (
                self._prefetch_hits / self._prefetch_requests if self._prefetch_requests else 0.0
            )
            prefetch_effective_hit_rate = (
                (self._prefetch_hits + self._prefetch_in_progress_hits) / self._prefetch_requests
                if self._prefetch_requests
                else 0.0
            )
            return {
                "mode": self.mode,
                "packed_tensors": self._packed_tensors,
                "unpacked_tensors": self._unpacked_tensors,
                "dedup_hits": self._dedup_hits,
                "dedup_saved_bytes": self._dedup_saved_bytes,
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
                "prefetch_depth": self.prefetch_depth,
                "prefetch_requests": self._prefetch_requests,
                "prefetch_hits": self._prefetch_hits,
                "prefetch_in_progress_hits": self._prefetch_in_progress_hits,
                "prefetch_waits": self._prefetch_waits,
                "prefetch_hit_rate": prefetch_hit_rate,
                "prefetch_effective_hit_rate": prefetch_effective_hit_rate,
                "prefetch_speculative_yields": self._prefetch_speculative_yields,
                "h2d_pace_syncs": self._h2d_pace_syncs,
                "deadline_wait_s": self._deadline_wait_s,
                "staging_pool_hits": int(staging.get("hits", 0)),
                "staging_pool_misses": int(staging.get("misses", 0)),
                "staging_backpressure_waits": int(staging.get("backpressure_waits", 0)),
                "arena_peak_committed_bytes": int(native.get("arena_peak_committed_bytes", 0)),
                "arena_peak_payload_bytes": int(native.get("arena_peak_payload_bytes", 0)),
                "arena_overflow_count": int(native.get("arena_overflow_count", 0)),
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
        try:
            self.uninstall()
            if not self._started:
                return
            self._shutting_down = True

            with self._d2h_cond:
                self._stop_watcher = True
                self._d2h_cond.notify_all()
            if self._d2h_watcher is not None:
                self._d2h_watcher.join()
                self._d2h_watcher = None

            with self._lock:
                leftover_map: dict[int, _FGAOEntry] = dict(self._entries_by_id)
                for grp_entries in self._groups.values():
                    for ge in grp_entries:
                        leftover_map.setdefault(ge.entry_id, ge)
            leftover = list(leftover_map.values())
            native_store = self.host_store.native_store if self.host_store is not None else None
            for entry in leftover:
                with entry.lock:
                    if entry.state == "staging_d2h":
                        entry.state = "cancelled"
                        entry.encode_done.set()
                    elif (
                        entry.state == "queued"
                        and entry.native_encode_job_id != 0
                        and not entry.native_encode_wait_started
                        and native_store is not None
                    ):
                        if native_store.cancel_job(entry.native_encode_job_id):
                            cancelled_jid = entry.native_encode_job_id
                            entry.native_encode_job_id = 0
                            entry.state = "cancelled"
                            entry.encode_done.set()
                            with self._reaper_cond:
                                self._inflight_encode_by_id.pop(cancelled_jid, None)
                                self._reaper_cond.notify_all()

            with self._reaper_cond:
                self._stop_reaper = True
                self._reaper_cond.notify_all()
            if self._encode_reaper is not None:
                self._encode_reaper.join()
                self._encode_reaper = None

            if self.host_store is not None:
                self.host_store.wait_idle()

            for entry in leftover:
                with entry.lock:
                    if not entry.encode_done.is_set():
                        entry.state = "cancelled"
                        entry.encode_done.set()
                    if not entry.decode_done.is_set():
                        if entry.decode_error is None:
                            entry.decode_error = RuntimeError("FGAO adapter closed")
                        entry.state = "cancelled"
                        entry.decode_done.set()

            if self._decode_pool is not None:
                self._decode_pool.shutdown(wait=False)
                self._decode_pool = None

            backend = self._runtime()
            with self._lock:
                streams = list(self._known_streams)
                remaining_groups = list(self._groups.keys())
                self._group_pack_counts.clear()
                self._group_commit_ts.clear()
                self._known_streams.clear()
                self._chunk_idx_cache.clear()
                self._group_idx_cache.clear()
            for stream in streams:
                backend.stream_synchronize(stream)
            self._reap_completed_h2d(wait=True)
            for gk in remaining_groups:
                self._retire_group_entries(gk, None, [])
            self._reap_completed_h2d(wait=True)

            if self.host_store is not None:
                self.host_store.close()
                self.host_store = None
            self._started = False
        finally:
            self.uninstall()

    def __enter__(self) -> "MegatronFGAOAdaCodeAdapter":
        self.install()
        self._ensure_started()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


@contextlib.contextmanager
def patch_megatron_fgao(**kwargs: Any):
    """Context manager creating, installing, and cleanly closing :class:`MegatronFGAOAdaCodeAdapter`."""
    adapter = MegatronFGAOAdaCodeAdapter(**kwargs)
    with adapter:
        yield adapter
