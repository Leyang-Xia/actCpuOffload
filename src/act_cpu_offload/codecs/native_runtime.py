"""ctypes bindings for the C++17 CompressedHostStore & SharedArenaPool runtime."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

from .native_adacode import load_library

_SELECTORS = {"adacode_topk": 0, "contiguous_opt": 1, "zero_aware": 2}
NT_STORE_POLICIES = ("auto", "off", "on")
_NT_STORE_POLICY_IDS = {"off": 0, "on": 1, "auto": 2}
_NT_STORE_POLICY_NAMES = {0: "off", 1: "on", 2: "auto"}
_RUNTIME_BOUND = False


def normalize_nt_store_policy(
    nt_store_policy: str | None = None,
    use_nt_stores: bool | None = None,
) -> str:
    """Resolve ``nt_store_policy`` (``auto``/``off``/``on``) with legacy bool fallback."""
    if nt_store_policy is not None:
        norm = str(nt_store_policy).strip().lower()
        if norm not in NT_STORE_POLICIES:
            raise ValueError(
                f"nt_store_policy must be one of {NT_STORE_POLICIES}, got {nt_store_policy!r}"
            )
        return norm
    if use_nt_stores is not None:
        return "on" if bool(use_nt_stores) else "off"
    return "auto"


class ActrStoreConfig(ctypes.Structure):
    _fields_ = [
        ("num_workers", ctypes.c_size_t),
        ("arena_chunk_bytes", ctypes.c_size_t),
        ("selector", ctypes.c_int),
        ("block_shift", ctypes.c_int),
        ("adjuster_update_interval", ctypes.c_uint32),
        ("outlier_trigger_ratio", ctypes.c_double),
        ("sample_stride", ctypes.c_size_t),
        ("slice_bytes", ctypes.c_size_t),
        ("fallback_on_expansion", ctypes.c_int),
        ("nt_store_policy", ctypes.c_int),
        ("nt_store_llc_bytes", ctypes.c_size_t),
        ("allow_raw_in_arena", ctypes.c_int),
    ]


class ActrEncodeResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int),
        ("slot_id", ctypes.c_uint64),
        ("raw_bytes", ctypes.c_size_t),
        ("stored_bytes", ctypes.c_size_t),
        ("num_exceptions", ctypes.c_uint32),
        ("nbits", ctypes.c_uint8),
        ("base_exp", ctypes.c_uint8),
        ("codebook_version", ctypes.c_uint8),
        ("raw_fallback", ctypes.c_uint8),
        ("encode_time_s", ctypes.c_double),
        ("queue_wait_s", ctypes.c_double),
    ]


class ActrDecodeResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int),
        ("decoded_elements", ctypes.c_size_t),
        ("decode_time_s", ctypes.c_double),
        ("queue_wait_s", ctypes.c_double),
    ]


class ActrStoreStats(ctypes.Structure):
    _fields_ = [
        ("arena_current_committed_bytes", ctypes.c_size_t),
        ("arena_peak_committed_bytes", ctypes.c_size_t),
        ("arena_current_live_span_bytes", ctypes.c_size_t),
        ("arena_peak_live_span_bytes", ctypes.c_size_t),
        ("arena_current_payload_bytes", ctypes.c_size_t),
        ("arena_peak_payload_bytes", ctypes.c_size_t),
        ("arena_alloc_count", ctypes.c_uint64),
        ("arena_free_count", ctypes.c_uint64),
        ("arena_overflow_count", ctypes.c_uint64),
        ("arena_overflow_bytes", ctypes.c_uint64),
        ("encode_jobs", ctypes.c_uint64),
        ("decode_jobs", ctypes.c_uint64),
        ("raw_fallback_jobs", ctypes.c_uint64),
        ("cancelled_jobs", ctypes.c_uint64),
        ("failed_jobs", ctypes.c_uint64),
        ("total_encode_time_s", ctypes.c_double),
        ("total_decode_time_s", ctypes.c_double),
        ("total_encode_queue_wait_s", ctypes.c_double),
        ("total_decode_queue_wait_s", ctypes.c_double),
        ("nt_store_encode_jobs", ctypes.c_uint64),
        ("nt_store_decode_jobs", ctypes.c_uint64),
        ("effective_llc_bytes", ctypes.c_size_t),
        ("nt_store_policy", ctypes.c_int),
    ]


def _load_runtime_library() -> ctypes.CDLL:
    global _RUNTIME_BOUND
    lib = load_library()
    if _RUNTIME_BOUND:
        return lib
    if not hasattr(lib, "actr_store_create"):
        raise RuntimeError(
            "Loaded libact_codec does not expose actr_* runtime symbols; rebuild native/build."
        )
    handle_p = ctypes.c_void_p

    lib.actr_store_create.argtypes = [ctypes.POINTER(ActrStoreConfig)]
    lib.actr_store_create.restype = handle_p
    lib.actr_store_destroy.argtypes = [handle_p]
    lib.actr_store_destroy.restype = None

    lib.actr_encode_sync.argtypes = [
        handle_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
    ]
    lib.actr_encode_sync.restype = ActrEncodeResult

    lib.actr_decode_sync.argtypes = [
        handle_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.actr_decode_sync.restype = ActrDecodeResult

    lib.actr_submit_encode.argtypes = [
        handle_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.c_double,
    ]
    lib.actr_submit_encode.restype = ctypes.c_uint64

    lib.actr_submit_decode.argtypes = [
        handle_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
    ]
    lib.actr_submit_decode.restype = ctypes.c_uint64

    lib.actr_promote_job.argtypes = [handle_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_double]
    lib.actr_promote_job.restype = ctypes.c_int

    lib.actr_cancel_job.argtypes = [handle_p, ctypes.c_uint64]
    lib.actr_cancel_job.restype = ctypes.c_int

    lib.actr_wait_encode.argtypes = [handle_p, ctypes.c_uint64]
    lib.actr_wait_encode.restype = ActrEncodeResult

    lib.actr_store_wait_next_encode.argtypes = [
        handle_p,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ActrEncodeResult),
    ]
    lib.actr_store_wait_next_encode.restype = ctypes.c_int

    lib.actr_wait_decode.argtypes = [handle_p, ctypes.c_uint64]
    lib.actr_wait_decode.restype = ActrDecodeResult

    lib.actr_wait_idle.argtypes = [handle_p]
    lib.actr_wait_idle.restype = None

    lib.actr_free_slot.argtypes = [handle_p, ctypes.c_uint64]
    lib.actr_free_slot.restype = ctypes.c_int

    lib.actr_get_slot_bytes.argtypes = [
        handle_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.actr_get_slot_bytes.restype = ctypes.c_int

    lib.actr_get_stats.argtypes = [handle_p, ctypes.POINTER(ActrStoreStats)]
    lib.actr_get_stats.restype = None

    _RUNTIME_BOUND = True
    return lib


@dataclass(frozen=True)
class NativeEncodeResult:
    status: int
    slot_id: int
    raw_bytes: int
    stored_bytes: int
    num_exceptions: int
    nbits: int
    base_exp: int
    codebook_version: int
    raw_fallback: bool
    encode_time_s: float
    queue_wait_s: float


@dataclass(frozen=True)
class NativeDecodeResult:
    status: int
    decoded_elements: int
    decode_time_s: float
    queue_wait_s: float


def _to_encode_result(raw: ActrEncodeResult) -> NativeEncodeResult:
    return NativeEncodeResult(
        status=int(raw.status),
        slot_id=int(raw.slot_id),
        raw_bytes=int(raw.raw_bytes),
        stored_bytes=int(raw.stored_bytes),
        num_exceptions=int(raw.num_exceptions),
        nbits=int(raw.nbits),
        base_exp=int(raw.base_exp),
        codebook_version=int(raw.codebook_version),
        raw_fallback=bool(raw.raw_fallback),
        encode_time_s=float(raw.encode_time_s),
        queue_wait_s=float(raw.queue_wait_s),
    )


def _to_decode_result(raw: ActrDecodeResult) -> NativeDecodeResult:
    return NativeDecodeResult(
        status=int(raw.status),
        decoded_elements=int(raw.decoded_elements),
        decode_time_s=float(raw.decode_time_s),
        queue_wait_s=float(raw.queue_wait_s),
    )


class NativeHostStore:
    """GIL-free C++17 host store managing SharedArenaPool, priors, and block-range workers."""

    STATUS_QUEUED = 0
    STATUS_RUNNING = 1
    STATUS_COMPLETED = 2
    STATUS_CANCELLED = 3
    STATUS_FAILED = 4

    def __init__(
        self,
        *,
        num_workers: int = 0,
        arena_chunk_bytes: int = 16 * 1024 * 1024,
        selector: str = "contiguous_opt",
        block_shift: int = 10,
        adjuster_update_interval: int = 8,
        outlier_trigger_ratio: float = 0.15,
        sample_stride: int = 32,
        slice_bytes: int = 2 * 1024 * 1024,
        fallback_on_expansion: bool = True,
        nt_store_policy: str | None = None,
        use_nt_stores: bool | None = None,
        nt_store_llc_bytes: int = 0,
        allow_raw_in_arena: bool = True,
    ) -> None:
        if selector not in _SELECTORS:
            raise ValueError(f"Unsupported selector: {selector!r}")
        policy = normalize_nt_store_policy(nt_store_policy, use_nt_stores)
        self.nt_store_policy = policy
        self.use_nt_stores = policy == "on"
        self.nt_store_llc_bytes = max(0, int(nt_store_llc_bytes))
        self._lib = _load_runtime_library()
        cfg = ActrStoreConfig(
            num_workers=max(0, int(num_workers)),
            arena_chunk_bytes=int(arena_chunk_bytes),
            selector=_SELECTORS[selector],
            block_shift=int(block_shift),
            adjuster_update_interval=max(1, int(adjuster_update_interval)),
            outlier_trigger_ratio=float(outlier_trigger_ratio),
            sample_stride=max(1, int(sample_stride)),
            slice_bytes=max(4096, int(slice_bytes)),
            fallback_on_expansion=1 if fallback_on_expansion else 0,
            nt_store_policy=_NT_STORE_POLICY_IDS[policy],
            nt_store_llc_bytes=self.nt_store_llc_bytes,
            allow_raw_in_arena=1 if allow_raw_in_arena else 0,
        )
        self._handle: Any = self._lib.actr_store_create(ctypes.byref(cfg))
        if not self._handle:
            raise RuntimeError("Failed to create NativeHostStore")

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.actr_store_destroy(handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def _require_handle(self) -> Any:
        if not self._handle:
            raise RuntimeError("NativeHostStore is closed")
        return self._handle

    def encode_sync(self, key_hash: int, data_ptr: int, count: int) -> NativeEncodeResult:
        h = self._require_handle()
        n = int(count)
        src = ctypes.cast(int(data_ptr), ctypes.POINTER(ctypes.c_uint16)) if n else None
        raw = self._lib.actr_encode_sync(h, int(key_hash) & 0xFFFFFFFFFFFFFFFF, src, n)
        res = _to_encode_result(raw)
        if res.status == self.STATUS_FAILED:
            raise RuntimeError("NativeHostStore encode_sync failed")
        return res

    def decode_sync(self, slot_id: int, dst_ptr: int, count: int, *, free_slot: bool = True) -> NativeDecodeResult:
        h = self._require_handle()
        n = int(count)
        dst = ctypes.cast(int(dst_ptr), ctypes.POINTER(ctypes.c_uint16)) if n else None
        raw = self._lib.actr_decode_sync(h, int(slot_id), dst, n, 1 if free_slot else 0)
        res = _to_decode_result(raw)
        if res.status == self.STATUS_FAILED:
            raise RuntimeError(f"NativeHostStore decode_sync failed for slot {slot_id}")
        return res

    def submit_encode(self, key_hash: int, data_ptr: int, count: int, *, score: float = 0.0) -> int:
        h = self._require_handle()
        n = int(count)
        src = ctypes.cast(int(data_ptr), ctypes.POINTER(ctypes.c_uint16)) if n else None
        job_id = int(
            self._lib.actr_submit_encode(
                h,
                int(key_hash) & 0xFFFFFFFFFFFFFFFF,
                src,
                n,
                float(score),
            )
        )
        if job_id == 0:
            raise RuntimeError("NativeHostStore submit_encode failed")
        return job_id

    def submit_decode(
        self,
        slot_id: int,
        dst_ptr: int,
        count: int,
        *,
        priority_tier: int = 1,
        deadline_ms: float = 0.0,
        free_slot_on_done: bool = True,
    ) -> int:
        h = self._require_handle()
        n = int(count)
        dst = ctypes.cast(int(dst_ptr), ctypes.POINTER(ctypes.c_uint16)) if n else None
        job_id = int(
            self._lib.actr_submit_decode(
                h,
                int(slot_id),
                dst,
                n,
                int(priority_tier),
                float(deadline_ms),
                1 if free_slot_on_done else 0,
            )
        )
        if job_id == 0:
            raise RuntimeError("NativeHostStore submit_decode failed")
        return job_id

    def promote_job(self, job_id: int, *, new_tier: int = 0, deadline_ms: float = 0.0) -> bool:
        h = self._require_handle()
        return bool(self._lib.actr_promote_job(h, int(job_id), int(new_tier), float(deadline_ms)))

    def cancel_job(self, job_id: int) -> bool:
        h = self._require_handle()
        return bool(self._lib.actr_cancel_job(h, int(job_id)))

    def wait_encode(self, job_id: int) -> NativeEncodeResult:
        h = self._require_handle()
        return _to_encode_result(self._lib.actr_wait_encode(h, int(job_id)))

    def wait_next_encode(self, timeout_s: float = 0.01) -> tuple[int, NativeEncodeResult] | None:
        h = self._require_handle()
        job_id = ctypes.c_uint64(0)
        raw = ActrEncodeResult()
        ok = int(
            self._lib.actr_store_wait_next_encode(
                h,
                float(timeout_s),
                ctypes.byref(job_id),
                ctypes.byref(raw),
            )
        )
        if not ok:
            return None
        return (int(job_id.value), _to_encode_result(raw))

    def wait_decode(self, job_id: int) -> NativeDecodeResult:
        h = self._require_handle()
        return _to_decode_result(self._lib.actr_wait_decode(h, int(job_id)))

    def wait_idle(self) -> None:
        h = self._require_handle()
        self._lib.actr_wait_idle(h)

    def free_slot(self, slot_id: int) -> bool:
        h = self._require_handle()
        return bool(self._lib.actr_free_slot(h, int(slot_id)))

    def stats(self) -> dict[str, Any]:
        h = self._require_handle()
        raw = ActrStoreStats()
        self._lib.actr_get_stats(h, ctypes.byref(raw))
        return {
            "arena_current_committed_bytes": int(raw.arena_current_committed_bytes),
            "arena_peak_committed_bytes": int(raw.arena_peak_committed_bytes),
            "arena_current_live_span_bytes": int(raw.arena_current_live_span_bytes),
            "arena_peak_live_span_bytes": int(raw.arena_peak_live_span_bytes),
            "arena_current_payload_bytes": int(raw.arena_current_payload_bytes),
            "arena_peak_payload_bytes": int(raw.arena_peak_payload_bytes),
            "arena_alloc_count": int(raw.arena_alloc_count),
            "arena_free_count": int(raw.arena_free_count),
            "arena_overflow_count": int(raw.arena_overflow_count),
            "arena_overflow_bytes": int(raw.arena_overflow_bytes),
            "encode_jobs": int(raw.encode_jobs),
            "decode_jobs": int(raw.decode_jobs),
            "raw_fallback_jobs": int(raw.raw_fallback_jobs),
            "cancelled_jobs": int(raw.cancelled_jobs),
            "failed_jobs": int(raw.failed_jobs),
            "total_encode_time_s": float(raw.total_encode_time_s),
            "total_decode_time_s": float(raw.total_decode_time_s),
            "total_encode_queue_wait_s": float(raw.total_encode_queue_wait_s),
            "total_decode_queue_wait_s": float(raw.total_decode_queue_wait_s),
            "nt_store_encode_jobs": int(raw.nt_store_encode_jobs),
            "nt_store_decode_jobs": int(raw.nt_store_decode_jobs),
            "effective_llc_bytes": int(raw.effective_llc_bytes),
            "nt_store_policy": _NT_STORE_POLICY_NAMES.get(int(raw.nt_store_policy), "auto"),
        }
