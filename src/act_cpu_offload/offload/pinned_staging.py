"""Bounded pinned host staging pool with contiguous coalescing arena and slab fallback."""

from __future__ import annotations

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Any, Callable


def _align_up(nbytes: int, align: int) -> int:
    n = int(nbytes)
    if n <= 0:
        return 0
    if align <= 1:
        return n
    return ((n + align - 1) // align) * align


def _bucket_size_bytes(nbytes: int) -> int:
    """Round ``nbytes`` to a 4-sub-power-of-2 bucket so common shapes hit exact slabs."""
    n = int(nbytes)
    if n <= 0:
        return 0
    if n <= 4096:
        return 4096
    k = n.bit_length() - 1
    step = max(4096, 1 << max(0, k - 2))
    return ((n + step - 1) // step) * step


@dataclass
class PinnedBufferHandle:
    """A pooled pinned host buffer view checked out from :class:`PinnedStagingPool`."""

    tensor: Any
    backing: Any
    byte_size: int
    bucket_bytes: int
    is_raw_quota: bool = False
    released: bool = False
    arena_offset: int = -1

    def data_ptr(self) -> int:
        return int(self.tensor.data_ptr())


class PinnedStagingPool:
    """Thread-safe pinned host buffer pool avoiding per-tensor ``cudaHostAlloc`` jitter.

    When ``budget_bytes > 0``, allocates a single contiguous pinned arena on first
    use and serves arbitrary dynamic shapes (e.g. MoE) via 4 KiB-aligned best-fit
    splitting and neighbor coalescing without ever exceeding ``budget_bytes``.
    Unbounded mode (``budget_bytes == 0``) or oversized requests use segregated
    sub-power-of-2 slabs.
    """

    def __init__(
        self,
        backend: Any,
        *,
        pin_memory: bool = True,
        budget_bytes: int = 0,
        raw_quota_bytes: int = 0,
    ) -> None:
        self._backend = backend
        self.pin_memory = bool(pin_memory)
        self.budget_bytes = max(0, int(budget_bytes))
        self.raw_quota_bytes = max(0, int(raw_quota_bytes))
        self._cond = threading.Condition()
        self._free_buckets: dict[int, deque[Any]] = {}
        self._arena_align = (
            4096
            if self.budget_bytes >= 4096
            else (64 if self.budget_bytes >= 64 else 1)
        )
        self._arena_size = (
            _align_up(self.budget_bytes, self._arena_align)
            if self.budget_bytes > 0
            else 0
        )
        self._arena_backing: Any = None
        self._arena_init_in_progress = False
        self._free_spans: list[tuple[int, int]] = (
            [(0, self._arena_size)] if self._arena_size > 0 else []
        )
        self.live_bytes = 0
        self.peak_live_bytes = 0
        self.live_raw_quota_bytes = 0
        self.peak_raw_quota_bytes = 0
        self.cached_bytes = 0
        self.hits = 0
        self.misses = 0
        self.backpressure_waits = 0

    def _torch(self) -> Any:
        return self._backend.torch

    def _arena_req_bytes(self, nbytes: int) -> int:
        return _align_up(max(0, int(nbytes)), self._arena_align)

    def _uses_arena_locked(self, nbytes: int) -> bool:
        if self._arena_size <= 0 or nbytes <= 0:
            return False
        return self._arena_req_bytes(nbytes) <= self._arena_size

    def _find_fit_idx_locked(self, req: int, *, from_high: bool = False) -> int:
        if from_high:
            for idx in range(len(self._free_spans) - 1, -1, -1):
                if self._free_spans[idx][1] >= req:
                    return idx
            return -1
        for idx, (_off, length) in enumerate(self._free_spans):
            if length >= req:
                return idx
        return -1

    def _alloc_span_locked(self, idx: int, req: int, *, from_high: bool = False) -> int:
        off, length = self._free_spans[idx]
        if length == req:
            self._free_spans.pop(idx)
            alloc_off = off
        elif from_high:
            alloc_off = off + length - req
            self._free_spans[idx] = (off, length - req)
        else:
            alloc_off = off
            self._free_spans[idx] = (off + req, length - req)
        self.cached_bytes -= req
        return alloc_off

    def _free_span_locked(self, off: int, length: int) -> None:
        orig_len = length
        idx = bisect_left(self._free_spans, (off, 0))
        if idx > 0:
            prev_off, prev_len = self._free_spans[idx - 1]
            if prev_off + prev_len == off:
                off = prev_off
                length += prev_len
                idx -= 1
                self._free_spans.pop(idx)
        if idx < len(self._free_spans):
            next_off, next_len = self._free_spans[idx]
            if off + length == next_off:
                length += next_len
                self._free_spans.pop(idx)
        self._free_spans.insert(idx, (off, length))
        self.cached_bytes += orig_len

    def _ensure_arena_locked(self, torch: Any) -> bool:
        """Ensure the single contiguous pinned arena exists. Returns True if newly allocated."""
        created = False
        while self._arena_backing is None:
            if self._arena_init_in_progress:
                self._cond.wait()
                continue
            self._arena_init_in_progress = True
            self._cond.release()
            try:
                backing = self._backend.empty_pinned(
                    (self._arena_size,), torch.uint8, self.pin_memory
                )
            except BaseException:
                self._cond.acquire()
                self._arena_init_in_progress = False
                self._cond.notify_all()
                raise
            self._cond.acquire()
            self._arena_backing = backing
            self._free_spans = [(0, self._arena_size)]
            self.cached_bytes = self._arena_size
            self.misses += 1
            self._arena_init_in_progress = False
            self._cond.notify_all()
            created = True
        return created

    def can_acquire(self, nbytes: int) -> bool:
        """Return True when acquiring ``nbytes`` fits within ``budget_bytes`` without blocking."""
        n = max(0, int(nbytes))
        with self._cond:
            if self._arena_size <= 0:
                return True
            if n == 0:
                return True
            req = self._arena_req_bytes(n)
            if req > self._arena_size:
                return self.live_bytes == 0
            return (
                self.live_bytes + req <= self._arena_size
                and self._find_fit_idx_locked(req, from_high=False) >= 0
            )

    def can_acquire_speculative(self, nbytes: int, *, reserve_fraction: float = 0.5) -> bool:
        """Return True when speculative prefetch fits while keeping demand headroom."""
        n = max(0, int(nbytes))
        with self._cond:
            if self._arena_size <= 0:
                return True
            if n == 0:
                return True
            req = self._arena_req_bytes(n)
            spec_limit = int(
                self._arena_size * max(0.0, min(1.0, 1.0 - float(reserve_fraction)))
            )
            if req > spec_limit or self.live_bytes + req > spec_limit:
                return False
            return self._find_fit_idx_locked(req, from_high=True) >= 0

    def try_acquire_speculative(
        self,
        shape: tuple[int, ...],
        dtype: Any,
        byte_size: int,
        *,
        reserve_fraction: float = 0.5,
    ) -> PinnedBufferHandle | None:
        """Atomically acquire a speculative buffer only while demand headroom remains."""
        nbytes = max(0, int(byte_size))
        torch = self._torch()
        if nbytes == 0:
            backing = self._backend.empty_pinned((0,), torch.uint8, self.pin_memory)
            view = backing.view(dtype).reshape(shape)
            return PinnedBufferHandle(
                tensor=view,
                backing=backing,
                byte_size=0,
                bucket_bytes=0,
                is_raw_quota=False,
            )

        if self._arena_size > 0:
            req = self._arena_req_bytes(nbytes)
            with self._cond:
                spec_limit = int(
                    self._arena_size * max(0.0, min(1.0, 1.0 - float(reserve_fraction)))
                )
                if req > spec_limit or self.live_bytes + req > spec_limit:
                    return None
                if self._find_fit_idx_locked(req, from_high=True) < 0:
                    return None
                created = self._ensure_arena_locked(torch)
                if req > spec_limit or self.live_bytes + req > spec_limit:
                    return None
                idx = self._find_fit_idx_locked(req, from_high=True)
                if idx < 0:
                    return None
                off = self._alloc_span_locked(idx, req, from_high=True)
                if not created:
                    self.hits += 1
                self.live_bytes += req
                if self.live_bytes > self.peak_live_bytes:
                    self.peak_live_bytes = self.live_bytes
                backing = self._arena_backing
            view = backing[off : off + nbytes].view(dtype).reshape(shape)
            return PinnedBufferHandle(
                tensor=view,
                backing=backing,
                byte_size=nbytes,
                bucket_bytes=req,
                is_raw_quota=False,
                arena_offset=off,
            )

        bucket = _bucket_size_bytes(nbytes)
        slab: Any = None
        with self._cond:
            free_q = self._free_buckets.get(bucket)
            if free_q:
                slab = free_q.popleft()
                self.cached_bytes -= bucket
                self.hits += 1
            else:
                self.misses += 1
            self.live_bytes += bucket
            if self.live_bytes > self.peak_live_bytes:
                self.peak_live_bytes = self.live_bytes

        if slab is None:
            try:
                slab = self._backend.empty_pinned((bucket,), torch.uint8, self.pin_memory)
            except BaseException:
                with self._cond:
                    self.live_bytes -= bucket
                    self._cond.notify_all()
                raise

        view = slab[:nbytes].view(dtype).reshape(shape)
        return PinnedBufferHandle(
            tensor=view,
            backing=slab,
            byte_size=nbytes,
            bucket_bytes=bucket,
            is_raw_quota=False,
        )

    def can_acquire_raw_quota(self, nbytes: int) -> bool:
        n = max(0, int(nbytes))
        with self._cond:
            req = (
                self._arena_req_bytes(n)
                if self._uses_arena_locked(n)
                else _bucket_size_bytes(n)
            )
            if self.raw_quota_bytes > 0 and self.live_raw_quota_bytes + req > self.raw_quota_bytes:
                return False
            if self._arena_size > 0 and req <= self._arena_size:
                if self.live_bytes + req > self._arena_size:
                    return False
                return self._find_fit_idx_locked(req, from_high=True) >= 0
            if self.budget_bytes > 0 and self.live_bytes + req > self.budget_bytes:
                return False
            return True

    def acquire(
        self,
        shape: tuple[int, ...],
        dtype: Any,
        byte_size: int,
        *,
        is_raw_quota: bool = False,
        wait_if_full: bool = True,
        timeout_s: float | None = 5.0,
        on_wait: Callable[[], None] | None = None,
        can_progress: Callable[[], bool] | None = None,
    ) -> PinnedBufferHandle:
        """Acquire a typed host view backed by the contiguous pinned arena or slab fallback."""
        nbytes = max(0, int(byte_size))
        torch = self._torch()

        if nbytes == 0:
            backing = self._backend.empty_pinned((0,), torch.uint8, self.pin_memory)
            view = backing.view(dtype).reshape(shape)
            return PinnedBufferHandle(
                tensor=view,
                backing=backing,
                byte_size=0,
                bucket_bytes=0,
                is_raw_quota=is_raw_quota,
            )

        req = self._arena_req_bytes(nbytes)
        use_arena = self._arena_size > 0 and req <= self._arena_size
        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, float(timeout_s)))

        if use_arena:
            created_any = False
            with self._cond:
                while True:
                    while (
                        self.live_bytes + req > self._arena_size
                        or self._find_fit_idx_locked(req, from_high=is_raw_quota) < 0
                    ):
                        if not wait_if_full:
                            raise RuntimeError(
                                f"PinnedStagingPool exhausted (live={self.live_bytes}, req={req}, budget={self._arena_size})"
                            )
                        self.backpressure_waits += 1
                        if on_wait is not None:
                            self._cond.release()
                            try:
                                on_wait()
                            finally:
                                self._cond.acquire()
                        if (
                            self.live_bytes + req <= self._arena_size
                            and self._find_fit_idx_locked(req, from_high=is_raw_quota) >= 0
                        ):
                            break
                        if can_progress is not None and not can_progress():
                            break
                        if deadline is not None:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0.0:
                                break
                            wait_slice = min(remaining, 0.001) if on_wait is not None else remaining
                        else:
                            wait_slice = 0.001 if on_wait is not None else None
                        if not self._cond.wait(timeout=wait_slice):
                            if on_wait is None:
                                break
                            if deadline is not None and time.monotonic() >= deadline:
                                break

                    idx = (
                        self._find_fit_idx_locked(req, from_high=is_raw_quota)
                        if self.live_bytes + req <= self._arena_size
                        else -1
                    )
                    if idx < 0:
                        # Timeout/unreleasable/fragmentation fallback to slab so caller never deadlocks.
                        break

                    if self._arena_backing is None:
                        if self._ensure_arena_locked(torch):
                            created_any = True
                        continue

                    off = self._alloc_span_locked(idx, req, from_high=is_raw_quota)
                    if not created_any:
                        self.hits += 1
                    self.live_bytes += req
                    if self.live_bytes > self.peak_live_bytes:
                        self.peak_live_bytes = self.live_bytes
                    if is_raw_quota:
                        self.live_raw_quota_bytes += req
                        if self.live_raw_quota_bytes > self.peak_raw_quota_bytes:
                            self.peak_raw_quota_bytes = self.live_raw_quota_bytes
                    backing = self._arena_backing
                    view = backing[off : off + nbytes].view(dtype).reshape(shape)
                    return PinnedBufferHandle(
                        tensor=view,
                        backing=backing,
                        byte_size=nbytes,
                        bucket_bytes=req,
                        is_raw_quota=is_raw_quota,
                        arena_offset=off,
                    )

        bucket = _bucket_size_bytes(nbytes)
        slab: Any = None
        with self._cond:
            free_q = self._free_buckets.get(bucket)
            if free_q:
                slab = free_q.popleft()
                self.cached_bytes -= bucket
                self.hits += 1
            else:
                self.misses += 1

            self.live_bytes += bucket
            if self.live_bytes > self.peak_live_bytes:
                self.peak_live_bytes = self.live_bytes
            if is_raw_quota:
                self.live_raw_quota_bytes += bucket
                if self.live_raw_quota_bytes > self.peak_raw_quota_bytes:
                    self.peak_raw_quota_bytes = self.live_raw_quota_bytes

        if slab is None:
            try:
                slab = self._backend.empty_pinned((bucket,), torch.uint8, self.pin_memory)
            except BaseException:
                with self._cond:
                    self.live_bytes -= bucket
                    if is_raw_quota:
                        self.live_raw_quota_bytes -= bucket
                    self._cond.notify_all()
                raise

        view = slab[:nbytes].view(dtype).reshape(shape)
        return PinnedBufferHandle(
            tensor=view,
            backing=slab,
            byte_size=nbytes,
            bucket_bytes=bucket,
            is_raw_quota=is_raw_quota,
        )

    def release(self, handle: PinnedBufferHandle | None) -> None:
        """Return a pooled arena span or slab back to the free pool."""
        if handle is None or handle.released:
            return
        handle.released = True
        bucket = handle.bucket_bytes
        slab = handle.backing
        arena_off = handle.arena_offset
        handle.tensor = None
        handle.backing = None
        if bucket == 0:
            return

        with self._cond:
            self.live_bytes -= bucket
            if handle.is_raw_quota:
                self.live_raw_quota_bytes -= bucket
            if arena_off >= 0:
                if slab is self._arena_backing:
                    self._free_span_locked(arena_off, bucket)
            else:
                q = self._free_buckets.get(bucket)
                if q is None:
                    q = deque()
                    self._free_buckets[bucket] = q
                q.append(slab)
                self.cached_bytes += bucket
            self._cond.notify_all()

    def clear(self) -> None:
        """Drop all cached slabs and arena backing (live handles remain valid until released)."""
        with self._cond:
            self._free_buckets.clear()
            self._arena_backing = None
            self._free_spans = [(0, self._arena_size)] if self._arena_size > 0 else []
            self.cached_bytes = 0
            self._cond.notify_all()

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {
                "live_bytes": self.live_bytes,
                "peak_live_bytes": self.peak_live_bytes,
                "live_raw_quota_bytes": self.live_raw_quota_bytes,
                "peak_raw_quota_bytes": self.peak_raw_quota_bytes,
                "cached_bytes": self.cached_bytes,
                "hits": self.hits,
                "misses": self.misses,
                "backpressure_waits": self.backpressure_waits,
            }
