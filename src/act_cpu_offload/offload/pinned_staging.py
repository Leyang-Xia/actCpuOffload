"""Bounded pinned host staging pool with segregated size-class reuse."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Any, Callable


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

    def data_ptr(self) -> int:
        return int(self.tensor.data_ptr())


class PinnedStagingPool:
    """Thread-safe segregated slab pool avoiding per-tensor ``cudaHostAlloc`` jitter.

    Supports both unbounded reuse mode (``budget_bytes == 0``) and bounded
    staging mode (``budget_bytes > 0``) with optional blocking backpressure
    plus an explicit ``raw_quota_bytes`` sub-budget for short-lived raw tensors.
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

    def can_acquire(self, nbytes: int) -> bool:
        """Return True when acquiring ``nbytes`` fits within ``budget_bytes`` without blocking."""
        bucket = _bucket_size_bytes(nbytes)
        with self._cond:
            if self.budget_bytes <= 0:
                return True
            if bucket > self.budget_bytes:
                return self.live_bytes == 0
            return self.live_bytes + bucket <= self.budget_bytes

    def can_acquire_speculative(self, nbytes: int, *, reserve_fraction: float = 0.5) -> bool:
        """Return True when speculative prefetch fits while keeping demand headroom."""
        bucket = _bucket_size_bytes(nbytes)
        with self._cond:
            if self.budget_bytes <= 0:
                return True
            spec_limit = int(
                self.budget_bytes * max(0.0, min(1.0, 1.0 - float(reserve_fraction)))
            )
            if bucket > spec_limit:
                return False
            return self.live_bytes + bucket <= spec_limit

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
        bucket = _bucket_size_bytes(nbytes)
        torch = self._torch()
        if bucket == 0:
            backing = self._backend.empty_pinned((0,), torch.uint8, self.pin_memory)
            view = backing.view(dtype).reshape(shape)
            return PinnedBufferHandle(
                tensor=view,
                backing=backing,
                byte_size=0,
                bucket_bytes=0,
                is_raw_quota=False,
            )

        slab: Any = None
        with self._cond:
            if self.budget_bytes > 0:
                spec_limit = int(
                    self.budget_bytes * max(0.0, min(1.0, 1.0 - float(reserve_fraction)))
                )
                if bucket > spec_limit or self.live_bytes + bucket > spec_limit:
                    return None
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
        bucket = _bucket_size_bytes(nbytes)
        with self._cond:
            if self.raw_quota_bytes > 0 and self.live_raw_quota_bytes + bucket > self.raw_quota_bytes:
                return False
            if self.budget_bytes > 0 and self.live_bytes + bucket > self.budget_bytes:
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
        """Acquire a typed host view backed by a pooled pinned slab."""
        nbytes = max(0, int(byte_size))
        bucket = _bucket_size_bytes(nbytes)
        torch = self._torch()

        if bucket == 0:
            backing = self._backend.empty_pinned((0,), torch.uint8, self.pin_memory)
            view = backing.view(dtype).reshape(shape)
            return PinnedBufferHandle(
                tensor=view,
                backing=backing,
                byte_size=0,
                bucket_bytes=0,
                is_raw_quota=is_raw_quota,
            )

        slab: Any = None
        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, float(timeout_s)))
        with self._cond:
            if self.budget_bytes > 0 and bucket <= self.budget_bytes:
                while self.live_bytes + bucket > self.budget_bytes:
                    if not wait_if_full:
                        raise RuntimeError(
                            f"PinnedStagingPool exhausted (live={self.live_bytes}, req={bucket}, budget={self.budget_bytes})"
                        )
                    self.backpressure_waits += 1
                    if on_wait is not None:
                        self._cond.release()
                        try:
                            on_wait()
                        finally:
                            self._cond.acquire()
                    if self.live_bytes + bucket <= self.budget_bytes:
                        break
                    if can_progress is not None and not can_progress():
                        break
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            break
                        wait_slice = min(remaining, 0.005) if on_wait is not None else remaining
                    else:
                        wait_slice = 0.005 if on_wait is not None else None
                    if not self._cond.wait(timeout=wait_slice):
                        if on_wait is None:
                            break
                        if deadline is not None and time.monotonic() >= deadline:
                            break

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
        """Return a pooled slab back to its segregated free-list."""
        if handle is None or handle.released:
            return
        handle.released = True
        bucket = handle.bucket_bytes
        slab = handle.backing
        handle.tensor = None
        handle.backing = None
        if bucket == 0:
            return

        with self._cond:
            self.live_bytes -= bucket
            if handle.is_raw_quota:
                self.live_raw_quota_bytes -= bucket
            q = self._free_buckets.get(bucket)
            if q is None:
                q = deque()
                self._free_buckets[bucket] = q
            q.append(slab)
            self.cached_bytes += bucket
            self._cond.notify_all()

    def clear(self) -> None:
        """Drop all cached slabs (live handles remain valid until released)."""
        with self._cond:
            self._free_buckets.clear()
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
