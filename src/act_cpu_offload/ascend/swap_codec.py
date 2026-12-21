"""AdaCode host-side window compression adapter for MindSpeed MM SwapCore."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import Enum
import hashlib
import os
import threading
import time
from typing import Any
import warnings

from ..codecs.adacode import ADAC_HEADER_SIZE
from .layout import TensorLayoutDesc


def _resolve_libc_memcmp() -> Any:
    """Resolve native C ``memcmp`` for zero-copy O(N) byte verification."""
    candidates: tuple[Any, ...] = (None,)
    if os.name == "nt":
        candidates = ("msvcrt", "ucrtbase", None)
    for lib_name in candidates:
        try:
            lib = ctypes.CDLL(lib_name)
            fn = lib.memcmp
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            fn.restype = ctypes.c_int
            return fn
        except Exception:
            continue
    return None


_LIBC_MEMCMP = _resolve_libc_memcmp()


class CompressionOutcome(str, Enum):
    """Explicit outcome classification for each SwapCore window compression attempt."""

    COMPRESSED = "compressed"
    FALLBACK_UNSUPPORTED = "fallback_unsupported"
    FALLBACK_INSUFFICIENT_SAVING = "fallback_insufficient_saving"
    FALLBACK_ERROR = "fallback_error"


def resolve_rank_safe_threads(requested: int = 1) -> int:
    """Resolve rank-safe CPU thread count preventing cross-rank CPU oversubscription."""
    req = int(requested)
    if req > 0:
        return req
    local_world = 1
    found_local = False
    for env_key in (
        "LOCAL_WORLD_SIZE",
        "ASCEND_LOCAL_WORLD_SIZE",
        "SLURM_NTASKS_PER_NODE",
        "OMPI_COMM_WORLD_LOCAL_SIZE",
        "PMI_LOCAL_SIZE",
    ):
        raw = os.environ.get(env_key)
        if raw is not None:
            try:
                parsed = int(raw)
                if parsed > 0:
                    local_world = parsed
                    found_local = True
                    break
            except ValueError:
                pass
    if not found_local:
        raw_world = os.environ.get("WORLD_SIZE")
        if raw_world is not None:
            try:
                parsed = int(raw_world)
                if parsed > 0:
                    warnings.warn(
                        f"LOCAL_WORLD_SIZE is unset; falling back to global WORLD_SIZE={parsed} "
                        "for codec_threads sizing. On multi-node runs this may under-allocate threads; "
                        "export LOCAL_WORLD_SIZE or pass an explicit codec_threads.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    local_world = parsed
            except ValueError:
                pass
    cpu_count = os.cpu_count() or 1
    return max(1, min(4, cpu_count // max(1, local_world) // 2))


@dataclass
class SwapCodecConfig:
    """Configuration for :class:`SwapCoreAdaCodeCodec`."""

    enabled: bool = False
    codec_name: str = "adacode"
    selector: str = "contiguous_opt"
    block_shift: int = 10
    storage_mode: str = "cpu_bytes"
    codec_threads: int = 1
    min_tensor_bytes: int = 4096
    min_net_saving_ratio: float = 0.05
    min_net_saving_bytes: int = 0
    sample_stride: int = 32
    prior_recalibrate_interval: int = 16
    prior_outlier_trigger: float = 0.15
    arena_chunk_bytes: int = 16 * 1024 * 1024
    nt_store_policy: str = "auto"
    verify_roundtrip: bool = False

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.codec_name = str(self.codec_name).strip().lower()
        if self.codec_name != "adacode":
            raise ValueError(f"Unsupported codec_name {self.codec_name!r}; expected 'adacode'")
        self.selector = str(self.selector).strip()
        if self.selector not in ("adacode_topk", "contiguous_opt", "zero_aware"):
            raise ValueError(f"Unsupported selector {self.selector!r}")
        self.block_shift = int(self.block_shift)
        if self.block_shift < 3 or self.block_shift > 20:
            raise ValueError(f"block_shift must be in [3, 20], got {self.block_shift}")
        self.storage_mode = str(self.storage_mode).strip().lower()
        if self.storage_mode not in ("cpu_bytes", "native_arena"):
            raise ValueError(
                f"Unsupported storage_mode {self.storage_mode!r}; expected 'cpu_bytes' or 'native_arena'"
            )
        self.codec_threads = int(self.codec_threads)
        self.min_tensor_bytes = max(0, int(self.min_tensor_bytes))
        self.min_net_saving_ratio = float(self.min_net_saving_ratio)
        if not (0.0 <= self.min_net_saving_ratio < 1.0):
            raise ValueError(
                f"min_net_saving_ratio must be in [0.0, 1.0), got {self.min_net_saving_ratio}"
            )
        self.min_net_saving_bytes = max(0, int(self.min_net_saving_bytes))
        self.sample_stride = max(1, int(self.sample_stride))
        self.prior_recalibrate_interval = max(1, int(self.prior_recalibrate_interval))
        self.prior_outlier_trigger = float(self.prior_outlier_trigger)
        self.arena_chunk_bytes = max(1024 * 1024, int(self.arena_chunk_bytes))
        self.nt_store_policy = str(self.nt_store_policy).strip().lower()
        if self.nt_store_policy not in ("auto", "off", "on"):
            raise ValueError(f"Unsupported nt_store_policy {self.nt_store_policy!r}")
        self.verify_roundtrip = bool(self.verify_roundtrip)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SwapCodecConfig":
        """Construct a :class:`SwapCodecConfig` from a YAML/JSON dictionary."""
        if not data:
            return cls()
        raw = dict(data)
        if (
            "cpu_compression" in raw
            and isinstance(raw["cpu_compression"], dict)
            and "enabled" not in raw
        ):
            raw = dict(raw["cpu_compression"])
        if "codec" in raw and "codec_name" not in raw:
            raw["codec_name"] = raw.pop("codec")
        valid_fields = {
            "enabled",
            "codec_name",
            "selector",
            "block_shift",
            "storage_mode",
            "codec_threads",
            "min_tensor_bytes",
            "min_net_saving_ratio",
            "min_net_saving_bytes",
            "sample_stride",
            "prior_recalibrate_interval",
            "prior_outlier_trigger",
            "arena_chunk_bytes",
            "nt_store_policy",
            "verify_roundtrip",
        }
        filtered = {k: v for k, v in raw.items() if k in valid_fields and v is not None}
        return cls(**filtered)


@dataclass
class CompressedBlock:
    """Host-side compressed payload handle without tensor or slab references."""

    raw_window_bytes: int
    compressed_payload_bytes: int
    allocated_bytes: int
    metadata_bytes: int
    nbits: int
    base_exp: int
    num_exceptions: int
    site_key: str
    storage_mode: str
    layout: TensorLayoutDesc | None = None
    payload: bytearray | None = None
    slot_id: int = 0
    released: bool = False


@dataclass
class _SitePriorState:
    prior: Any
    calls_since_fit: int = 0


def _site_key_hash(site_key: str) -> int:
    digest = hashlib.blake2b(site_key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _align_arena_span(payload_bytes: int) -> int:
    # Mirrors SharedArenaPool: align_up(max(1, payload) + kPayloadBias(12), kAlignment(64))
    safe = max(1, int(payload_bytes))
    return ((safe + 12 + 63) // 64) * 64


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolated percentile over a pre-sorted list of floats."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


class SwapCoreAdaCodeCodec:
    """Synchronous AdaCode compressor/decompressor tailored for MindSpeed MM SwapCore."""

    def __init__(self, config: SwapCodecConfig | None = None, *, torch_mod: Any = None) -> None:
        self.config = config or SwapCodecConfig()
        self.codec_threads = resolve_rank_safe_threads(self.config.codec_threads)
        self._torch = torch_mod
        self._lock = threading.Lock()
        self._native_codec: Any = None
        self._store: Any = None
        self._scratch: bytearray | None = None
        self._verify_scratch: bytearray | None = None
        self._site_priors: dict[str, _SitePriorState] = {}

        # Outcome counters
        self._compressed_count = 0
        self._fallback_unsupported_count = 0
        self._fallback_insufficient_saving_count = 0
        self._fallback_error_count = 0
        self._last_error: str | None = None

        # Byte counters (residency + cumulative)
        self._attempted_raw_bytes = 0
        self._compressed_raw_bytes = 0
        self._raw_fallback_bytes = 0
        self._compressed_payload_bytes = 0
        self._allocated_bytes = 0
        self._metadata_bytes = 0
        self._live_allocated_bytes = 0
        self._live_metadata_bytes = 0
        self._peak_allocated_bytes = 0
        self._peak_metadata_bytes = 0
        self._peak_total_bytes = 0
        self._workspace_bytes = 0
        self._peak_workspace_bytes = 0

        # Timing counters
        self._encode_time_s = 0.0
        self._decode_time_s = 0.0
        self._verify_time_s = 0.0
        self._encode_calls = 0
        self._decode_calls = 0
        self._verify_calls = 0

        # Step tracking (step 0 vs steady-state >= 1)
        self._step_idx_auto = 0
        self._prev_step_snapshot: dict[str, float | int] = self._current_step_snapshot()
        self._first_step_summary: dict[str, Any] | None = None
        self._steady_steps: list[dict[str, Any]] = []

    def _get_torch(self) -> Any:
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def _ensure_native_codec(self) -> Any:
        if self._native_codec is None:
            from ..codecs.native_adacode import NativeAdaCodeCodec

            self._native_codec = NativeAdaCodeCodec(
                selector=self.config.selector,
                block_shift=self.config.block_shift,
                threads=self.codec_threads,
            )
        return self._native_codec

    def _ensure_store(self) -> Any:
        if self._store is None:
            from ..codecs.native_runtime import NativeHostStore

            self._store = NativeHostStore(
                num_workers=self.codec_threads,
                arena_chunk_bytes=self.config.arena_chunk_bytes,
                selector=self.config.selector,
                block_shift=self.config.block_shift,
                adjuster_update_interval=self.config.prior_recalibrate_interval,
                outlier_trigger_ratio=self.config.prior_outlier_trigger,
                sample_stride=self.config.sample_stride,
                fallback_on_expansion=True,
                nt_store_policy=self.config.nt_store_policy,
                allow_raw_in_arena=False,
            )
        return self._store

    def _simd_backend(self) -> str:
        if self._native_codec is not None:
            return str(self._native_codec.simd_backend)
        if not self.config.enabled:
            return "disabled"
        try:
            from ..codecs.native_adacode import simd_backend_name

            return simd_backend_name()
        except Exception:
            return "unavailable"

    def _should_use_nt_stores(self, raw_window_bytes: int) -> bool:
        if self.config.nt_store_policy == "on":
            return True
        if self.config.nt_store_policy == "off":
            return False
        return self.codec_threads > 2 and raw_window_bytes >= (4 << 20)

    def _ensure_scratch(self, required_cap: int) -> bytearray:
        if self._scratch is None or len(self._scratch) < required_cap:
            self._scratch = bytearray(required_cap)
            self._workspace_bytes = len(self._scratch)
            if self._workspace_bytes > self._peak_workspace_bytes:
                self._peak_workspace_bytes = self._workspace_bytes
        return self._scratch

    def _ensure_verify_scratch(self, required_cap: int) -> bytearray:
        if self._verify_scratch is None or len(self._verify_scratch) < required_cap:
            self._verify_scratch = bytearray(required_cap)
        return self._verify_scratch

    def _is_bf16_dtype(self, orig_dtype: Any) -> bool:
        torch = self._get_torch()
        if orig_dtype == torch.bfloat16:
            return True
        return str(orig_dtype).split(".")[-1].lower() == "bfloat16"

    def _note_live_locked(self) -> None:
        if self._live_allocated_bytes > self._peak_allocated_bytes:
            self._peak_allocated_bytes = self._live_allocated_bytes
        if self._live_metadata_bytes > self._peak_metadata_bytes:
            self._peak_metadata_bytes = self._live_metadata_bytes
        total = self._live_allocated_bytes + self._live_metadata_bytes
        if total > self._peak_total_bytes:
            self._peak_total_bytes = total

    def _net_saving_ok(
        self,
        *,
        raw_window_bytes: int,
        allocated_bytes: int,
        metadata_bytes: int,
        raw_fallback: bool,
    ) -> bool:
        if raw_fallback:
            return False
        total_cost = allocated_bytes + metadata_bytes
        if total_cost > raw_window_bytes * (1.0 - self.config.min_net_saving_ratio):
            return False
        if (raw_window_bytes - total_cost) < self.config.min_net_saving_bytes:
            return False
        return True

    def _verify_block_roundtrip_locked(
        self,
        *,
        src_ptr: int,
        raw_window_bytes: int,
        num_elements: int,
        payload: bytearray | None,
        slot_id: int,
    ) -> bool:
        vbuf = self._ensure_verify_scratch(raw_window_bytes)
        v_arr = (ctypes.c_uint8 * len(vbuf)).from_buffer(vbuf)
        v_ptr = ctypes.addressof(v_arr)
        try:
            if self.config.storage_mode == "native_arena":
                store = self._ensure_store()
                dec = store.decode_sync(slot_id, v_ptr, num_elements, free_slot=False)
                if dec.status != store.STATUS_COMPLETED or dec.decoded_elements != num_elements:
                    return False
            else:
                assert payload is not None
                codec = self._ensure_native_codec()
                p_arr = (ctypes.c_uint8 * len(payload)).from_buffer(payload)
                try:
                    got = codec.decode_ptr_into(
                        ctypes.addressof(p_arr),
                        len(payload),
                        v_ptr,
                        num_elements,
                        use_nt_stores=False,
                    )
                finally:
                    del p_arr
                if got != num_elements:
                    return False
            if raw_window_bytes == 0:
                return True
            if _LIBC_MEMCMP is not None:
                return int(_LIBC_MEMCMP(src_ptr, v_ptr, raw_window_bytes)) == 0
            expected = ctypes.string_at(src_ptr, raw_window_bytes)
            actual = bytes(vbuf[:raw_window_bytes])
            return expected == actual
        finally:
            del v_arr

    def live_memory_bytes(self) -> int:
        """Return live host memory bytes (allocated + metadata + workspace) in O(1)."""
        with self._lock:
            return int(
                self._live_allocated_bytes + self._live_metadata_bytes + self._workspace_bytes
            )

    def compress_window(
        self,
        pinned_window: Any,
        *,
        orig_dtype: Any,
        site_key: str = "default",
        layout: TensorLayoutDesc | None = None,
    ) -> tuple[CompressionOutcome, CompressedBlock | None]:
        """Compress a synchronized host window if dtype/size/net-saving gates pass."""
        if not self.config.enabled:
            with self._lock:
                self._fallback_unsupported_count += 1
            return CompressionOutcome.FALLBACK_UNSUPPORTED, None

        raw_window_bytes = 0
        try:
            raw_window_bytes = int(pinned_window.numel() * pinned_window.element_size())
        except Exception as exc:
            with self._lock:
                self._fallback_error_count += 1
                if raw_window_bytes > 0:
                    self._raw_fallback_bytes += raw_window_bytes
                self._last_error = f"{type(exc).__name__}: {exc}"
            return CompressionOutcome.FALLBACK_ERROR, None

        if (
            not self._is_bf16_dtype(orig_dtype)
            or raw_window_bytes < self.config.min_tensor_bytes
            or raw_window_bytes <= 0
            or (raw_window_bytes % 2) != 0
        ):
            with self._lock:
                self._fallback_unsupported_count += 1
                if raw_window_bytes > 0:
                    self._raw_fallback_bytes += raw_window_bytes
            return CompressionOutcome.FALLBACK_UNSUPPORTED, None

        num_elements = raw_window_bytes // 2
        metadata_bytes = (layout.estimated_metadata_bytes() if layout is not None else 128) + 64
        slot_id = 0

        with self._lock:
            self._attempted_raw_bytes += raw_window_bytes
            try:
                if getattr(getattr(pinned_window, "device", None), "type", "cpu") != "cpu":
                    raise ValueError("pinned_window must reside on CPU host memory")
                if hasattr(pinned_window, "is_contiguous") and not pinned_window.is_contiguous():
                    raise ValueError("pinned_window must be contiguous")
                src_ptr = int(pinned_window.data_ptr())
                if src_ptr == 0:
                    raise ValueError("pinned_window has null data_ptr")

                t0 = time.perf_counter()
                if self.config.storage_mode == "native_arena":
                    store = self._ensure_store()
                    res = store.encode_sync(_site_key_hash(site_key), src_ptr, num_elements)
                    encode_s = float(res.encode_time_s) or (time.perf_counter() - t0)
                    slot_id = int(res.slot_id)
                    raw_fallback = bool(res.raw_fallback) or slot_id == 0
                    compressed_payload_bytes = int(res.stored_bytes)
                    allocated_bytes = _align_arena_span(compressed_payload_bytes) if slot_id != 0 else 0
                    nbits = int(res.nbits)
                    base_exp = int(res.base_exp)
                    num_exceptions = int(res.num_exceptions)
                    payload_obj: bytearray | None = None
                else:
                    codec = self._ensure_native_codec()
                    required_cap = ADAC_HEADER_SIZE + raw_window_bytes + 64
                    scratch = self._ensure_scratch(required_cap)
                    use_nt = self._should_use_nt_stores(raw_window_bytes)

                    state = self._site_priors.get(site_key)
                    used_cached_prior = state is not None
                    if state is None:
                        prior = codec.fit_prior_sampled(
                            src_ptr,
                            num_elements,
                            sample_stride=self.config.sample_stride,
                        )
                        state = _SitePriorState(prior=prior, calls_since_fit=0)
                        self._site_priors[site_key] = state

                    out_view = (ctypes.c_uint8 * len(scratch)).from_buffer(scratch)
                    try:
                        out_ptr = ctypes.addressof(out_view)
                        written, meta = codec.encode_ptr_into(
                            src_ptr,
                            num_elements,
                            out_ptr,
                            len(scratch),
                            prior=state.prior,
                            use_nt_stores=use_nt,
                        )
                        if used_cached_prior and (bool(meta.raw_fallback) or bool(meta.overflowed) or written == 0):
                            state.prior = codec.fit_prior_sampled(
                                src_ptr,
                                num_elements,
                                sample_stride=self.config.sample_stride,
                            )
                            state.calls_since_fit = 0
                            written, meta = codec.encode_ptr_into(
                                src_ptr,
                                num_elements,
                                out_ptr,
                                len(scratch),
                                prior=state.prior,
                                use_nt_stores=use_nt,
                            )
                    finally:
                        del out_view

                    state.calls_since_fit += 1
                    exc_ratio = float(meta.num_exceptions) / float(num_elements)
                    if (
                        not bool(meta.raw_fallback)
                        and (
                            exc_ratio >= self.config.prior_outlier_trigger
                            or state.calls_since_fit >= self.config.prior_recalibrate_interval
                        )
                    ):
                        state.prior = codec.fit_prior_sampled(
                            src_ptr,
                            num_elements,
                            sample_stride=self.config.sample_stride,
                        )
                        state.calls_since_fit = 0

                    encode_s = time.perf_counter() - t0
                    raw_fallback = bool(meta.raw_fallback) or bool(meta.overflowed) or written == 0
                    compressed_payload_bytes = int(written)
                    allocated_bytes = int(written)
                    nbits = int(meta.nbits)
                    base_exp = int(meta.base_exp)
                    num_exceptions = int(meta.num_exceptions)
                    payload_obj = bytearray(scratch[:written]) if not raw_fallback else None

                self._encode_time_s += encode_s
                self._encode_calls += 1

                if not self._net_saving_ok(
                    raw_window_bytes=raw_window_bytes,
                    allocated_bytes=allocated_bytes,
                    metadata_bytes=metadata_bytes,
                    raw_fallback=raw_fallback,
                ):
                    if slot_id != 0 and self._store is not None:
                        self._store.free_slot(slot_id)
                        slot_id = 0
                    self._fallback_insufficient_saving_count += 1
                    if raw_window_bytes > 0:
                        self._raw_fallback_bytes += raw_window_bytes
                    return CompressionOutcome.FALLBACK_INSUFFICIENT_SAVING, None

                if self.config.verify_roundtrip:
                    vt0 = time.perf_counter()
                    ok = self._verify_block_roundtrip_locked(
                        src_ptr=src_ptr,
                        raw_window_bytes=raw_window_bytes,
                        num_elements=num_elements,
                        payload=payload_obj,
                        slot_id=slot_id,
                    )
                    self._verify_time_s += time.perf_counter() - vt0
                    self._verify_calls += 1
                    if not ok:
                        if slot_id != 0 and self._store is not None:
                            self._store.free_slot(slot_id)
                            slot_id = 0
                        self._fallback_error_count += 1
                        if raw_window_bytes > 0:
                            self._raw_fallback_bytes += raw_window_bytes
                        self._last_error = "verify_roundtrip failed: decoded bytes differ from source"
                        return CompressionOutcome.FALLBACK_ERROR, None

                block = CompressedBlock(
                    raw_window_bytes=raw_window_bytes,
                    compressed_payload_bytes=compressed_payload_bytes,
                    allocated_bytes=allocated_bytes,
                    metadata_bytes=metadata_bytes,
                    nbits=nbits,
                    base_exp=base_exp,
                    num_exceptions=num_exceptions,
                    site_key=site_key,
                    storage_mode=self.config.storage_mode,
                    layout=layout,
                    payload=payload_obj,
                    slot_id=slot_id,
                    released=False,
                )
                self._compressed_count += 1
                self._compressed_raw_bytes += raw_window_bytes
                self._compressed_payload_bytes += compressed_payload_bytes
                self._allocated_bytes += allocated_bytes
                self._metadata_bytes += metadata_bytes
                self._live_allocated_bytes += allocated_bytes
                self._live_metadata_bytes += metadata_bytes
                self._note_live_locked()
                return CompressionOutcome.COMPRESSED, block

            except Exception as exc:
                if slot_id != 0 and self._store is not None:
                    try:
                        self._store.free_slot(slot_id)
                    except Exception:
                        pass
                self._fallback_error_count += 1
                if raw_window_bytes > 0:
                    self._raw_fallback_bytes += raw_window_bytes
                self._last_error = f"{type(exc).__name__}: {exc}"
                return CompressionOutcome.FALLBACK_ERROR, None

    def decompress_into_window(self, block: CompressedBlock, dst_pinned_window: Any) -> int:
        """Decode ``block`` directly into ``dst_pinned_window`` without freeing the block."""
        if block.released:
            raise RuntimeError("Cannot decompress a released CompressedBlock")
        if getattr(getattr(dst_pinned_window, "device", None), "type", "cpu") != "cpu":
            raise ValueError("dst_pinned_window must reside on CPU host memory")
        if hasattr(dst_pinned_window, "is_contiguous") and not dst_pinned_window.is_contiguous():
            raise ValueError("dst_pinned_window must be contiguous")
        dst_bytes = int(dst_pinned_window.numel() * dst_pinned_window.element_size())
        if dst_bytes < block.raw_window_bytes:
            raise ValueError(
                f"dst_pinned_window has {dst_bytes} bytes, expected >= {block.raw_window_bytes}"
            )
        dst_ptr = int(dst_pinned_window.data_ptr())
        num_elements = block.raw_window_bytes // 2

        with self._lock:
            t0 = time.perf_counter()
            if block.storage_mode == "native_arena":
                store = self._ensure_store()
                dec = store.decode_sync(block.slot_id, dst_ptr, num_elements, free_slot=False)
                if dec.status != store.STATUS_COMPLETED:
                    raise RuntimeError(f"NativeHostStore decode_sync failed (status={dec.status})")
                decode_s = float(dec.decode_time_s) or (time.perf_counter() - t0)
            else:
                if block.payload is None:
                    raise RuntimeError("CompressedBlock payload is missing")
                codec = self._ensure_native_codec()
                use_nt = self._should_use_nt_stores(block.raw_window_bytes)
                src_view = (ctypes.c_uint8 * len(block.payload)).from_buffer(block.payload)
                try:
                    codec.decode_ptr_into(
                        ctypes.addressof(src_view),
                        len(block.payload),
                        dst_ptr,
                        num_elements,
                        use_nt_stores=use_nt,
                    )
                finally:
                    del src_view
                decode_s = time.perf_counter() - t0

            self._decode_time_s += decode_s
            self._decode_calls += 1
        return block.raw_window_bytes

    def release_block(self, block: CompressedBlock | None) -> bool:
        """Idempotently release host payload/slot associated with ``block``."""
        if block is None or block.released:
            return False
        with self._lock:
            if block.released:
                return False
            block.released = True
            if block.storage_mode == "native_arena":
                if block.slot_id != 0 and self._store is not None:
                    self._store.free_slot(block.slot_id)
                block.slot_id = 0
            else:
                block.payload = None
            self._live_allocated_bytes = max(0, self._live_allocated_bytes - block.allocated_bytes)
            self._live_metadata_bytes = max(0, self._live_metadata_bytes - block.metadata_bytes)
            self._note_live_locked()
            return True

    def _current_step_snapshot(self) -> dict[str, float | int]:
        return {
            "compressed": self._compressed_count,
            "fallback_unsupported": self._fallback_unsupported_count,
            "fallback_insufficient_saving": self._fallback_insufficient_saving_count,
            "fallback_error": self._fallback_error_count,
            "encode_calls": self._encode_calls,
            "decode_calls": self._decode_calls,
            "verify_calls": self._verify_calls,
            "encode_time_s": self._encode_time_s,
            "decode_time_s": self._decode_time_s,
            "verify_time_s": self._verify_time_s,
            "compressed_raw_bytes": self._compressed_raw_bytes,
            "raw_fallback_bytes": self._raw_fallback_bytes,
            "allocated_bytes": self._allocated_bytes,
            "metadata_bytes": self._metadata_bytes,
        }

    def mark_step_end(self, step_idx: int | None = None) -> dict[str, Any]:
        """Record step-level telemetry distinguishing step 0 (first step) vs steady state."""
        with self._lock:
            effective_step = self._step_idx_auto if step_idx is None else int(step_idx)
            self._step_idx_auto = effective_step + 1
            now = self._current_step_snapshot()
            prev = self._prev_step_snapshot
            step_comp_raw = int(now["compressed_raw_bytes"] - prev["compressed_raw_bytes"])
            step_fb_raw = int(now["raw_fallback_bytes"] - prev["raw_fallback_bytes"])
            step_alloc = int(now["allocated_bytes"] - prev["allocated_bytes"])
            step_meta = int(now["metadata_bytes"] - prev["metadata_bytes"])
            step_total_raw = step_comp_raw + step_fb_raw
            step_stored = step_alloc + step_meta + step_fb_raw
            step_eff_cr = (
                (step_total_raw / step_stored)
                if (step_total_raw > 0 and step_stored > 0)
                else 1.0
            )
            step_eff_rate_pct = (
                (1.0 - step_stored / step_total_raw) * 100.0
                if step_total_raw > 0
                else 0.0
            )
            delta = {
                "compressed": int(now["compressed"] - prev["compressed"]),
                "fallback_unsupported": int(now["fallback_unsupported"] - prev["fallback_unsupported"]),
                "fallback_insufficient_saving": int(
                    now["fallback_insufficient_saving"] - prev["fallback_insufficient_saving"]
                ),
                "fallback_error": int(now["fallback_error"] - prev["fallback_error"]),
                "encode_calls": int(now["encode_calls"] - prev["encode_calls"]),
                "decode_calls": int(now["decode_calls"] - prev["decode_calls"]),
                "verify_calls": int(now["verify_calls"] - prev["verify_calls"]),
                "encode_time_s": float(now["encode_time_s"] - prev["encode_time_s"]),
                "decode_time_s": float(now["decode_time_s"] - prev["decode_time_s"]),
                "verify_time_s": float(now["verify_time_s"] - prev["verify_time_s"]),
                "compressed_raw_bytes": step_comp_raw,
                "raw_fallback_bytes": step_fb_raw,
                "total_raw_bytes": step_total_raw,
                "allocated_bytes": step_alloc,
                "metadata_bytes": step_meta,
                "effective_compression_ratio": step_eff_cr,
                "effective_compression_rate_pct": step_eff_rate_pct,
            }
            self._prev_step_snapshot = now
            is_first = effective_step == 0
            phase = "first_step" if is_first else "steady_state"
            entry = {"step_idx": effective_step, "phase": phase, **delta}
            if is_first and self._first_step_summary is None:
                self._first_step_summary = entry
            elif not is_first:
                self._steady_steps.append(entry)
            return {
                "step_idx": effective_step,
                "phase": phase,
                "is_first_step": is_first,
                "step_delta": delta,
                "first_step": self._first_step_summary,
                "steady_state": self._steady_state_summary_locked(),
            }

    def _steady_state_summary_locked(self) -> dict[str, Any]:
        count = len(self._steady_steps)
        if count == 0:
            return {
                "steps": 0,
                "encode_time_s": 0.0,
                "decode_time_s": 0.0,
                "verify_time_s": 0.0,
                "mean_encode_time_s": 0.0,
                "mean_decode_time_s": 0.0,
                "mean_verify_time_s": 0.0,
                "median_encode_time_s": 0.0,
                "median_decode_time_s": 0.0,
                "median_verify_time_s": 0.0,
                "p95_encode_time_s": 0.0,
                "p95_decode_time_s": 0.0,
                "p95_verify_time_s": 0.0,
                "max_encode_time_s": 0.0,
                "max_decode_time_s": 0.0,
                "max_verify_time_s": 0.0,
                "compressed": 0,
            }
        enc_vals = sorted(float(s["encode_time_s"]) for s in self._steady_steps)
        dec_vals = sorted(float(s["decode_time_s"]) for s in self._steady_steps)
        ver_vals = sorted(float(s.get("verify_time_s", 0.0)) for s in self._steady_steps)
        tot_enc = sum(enc_vals)
        tot_dec = sum(dec_vals)
        tot_ver = sum(ver_vals)
        tot_cmp = sum(int(s["compressed"]) for s in self._steady_steps)
        return {
            "steps": count,
            "encode_time_s": tot_enc,
            "decode_time_s": tot_dec,
            "verify_time_s": tot_ver,
            "mean_encode_time_s": tot_enc / count,
            "mean_decode_time_s": tot_dec / count,
            "mean_verify_time_s": tot_ver / count,
            "median_encode_time_s": _percentile(enc_vals, 50.0),
            "median_decode_time_s": _percentile(dec_vals, 50.0),
            "median_verify_time_s": _percentile(ver_vals, 50.0),
            "p95_encode_time_s": _percentile(enc_vals, 95.0),
            "p95_decode_time_s": _percentile(dec_vals, 95.0),
            "p95_verify_time_s": _percentile(ver_vals, 95.0),
            "max_encode_time_s": enc_vals[-1],
            "max_decode_time_s": dec_vals[-1],
            "max_verify_time_s": ver_vals[-1],
            "compressed": tot_cmp,
        }

    def stats(self) -> dict[str, Any]:
        """Return structured outcome, byte, timing, thread, SIMD, and native arena telemetry."""
        with self._lock:
            total_raw = self._compressed_raw_bytes + self._raw_fallback_bytes
            total_stored = self._allocated_bytes + self._metadata_bytes + self._raw_fallback_bytes
            eff_cr = (
                total_raw / total_stored if (total_raw > 0 and total_stored > 0) else 1.0
            )
            eff_rate_pct = (
                (1.0 - total_stored / total_raw) * 100.0
                if total_raw > 0
                else 0.0
            )
            native_stats = self._store.stats() if self._store is not None else None
            return {
                "enabled": self.config.enabled,
                "codec_name": self.config.codec_name,
                "selector": self.config.selector,
                "storage_mode": self.config.storage_mode,
                "codec_threads": self.codec_threads,
                "simd_backend": self._simd_backend(),
                "outcomes": {
                    CompressionOutcome.COMPRESSED.value: self._compressed_count,
                    CompressionOutcome.FALLBACK_UNSUPPORTED.value: self._fallback_unsupported_count,
                    CompressionOutcome.FALLBACK_INSUFFICIENT_SAVING.value: self._fallback_insufficient_saving_count,
                    CompressionOutcome.FALLBACK_ERROR.value: self._fallback_error_count,
                },
                "bytes": {
                    "attempted_raw_bytes": self._attempted_raw_bytes,
                    "compressed_raw_bytes": self._compressed_raw_bytes,
                    "raw_fallback_bytes": self._raw_fallback_bytes,
                    "total_raw_bytes": total_raw,
                    "compressed_payload_bytes": self._compressed_payload_bytes,
                    "allocated_bytes": self._allocated_bytes,
                    "metadata_bytes": self._metadata_bytes,
                    "live_allocated_bytes": self._live_allocated_bytes,
                    "live_metadata_bytes": self._live_metadata_bytes,
                    "peak_allocated_bytes": self._peak_allocated_bytes,
                    "peak_metadata_bytes": self._peak_metadata_bytes,
                    "peak_total_bytes": self._peak_total_bytes,
                    "workspace_bytes": self._workspace_bytes,
                    "peak_workspace_bytes": self._peak_workspace_bytes,
                    "net_saved_bytes": total_raw - total_stored,
                    "effective_compression_ratio": eff_cr,
                    "effective_compression_rate_pct": eff_rate_pct,
                },
                "timing": {
                    "encode_time_s": self._encode_time_s,
                    "decode_time_s": self._decode_time_s,
                    "verify_time_s": self._verify_time_s,
                    "encode_calls": self._encode_calls,
                    "decode_calls": self._decode_calls,
                    "verify_calls": self._verify_calls,
                },
                "site_prior_count": len(self._site_priors),
                "last_error": self._last_error,
                "first_step": self._first_step_summary,
                "steady_state": self._steady_state_summary_locked(),
                "native_arena": native_stats,
            }

    def close(self) -> None:
        """Release native store, scratch buffers, and cached site priors."""
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None
            self._scratch = None
            self._verify_scratch = None
            self._workspace_bytes = 0
            self._site_priors.clear()


__all__ = [
    "CompressedBlock",
    "CompressionOutcome",
    "SwapCodecConfig",
    "SwapCoreAdaCodeCodec",
    "resolve_rank_safe_threads",
]
