"""Thread-safe lifecycle primitives for asynchronous activation offload."""

from __future__ import annotations

import concurrent.futures
from dataclasses import asdict, dataclass
import itertools
import queue
import threading
import time
from typing import Any, Callable

PRIORITY_DEMAND_DECODE = 0
PRIORITY_PREFETCH_DECODE = 1
PRIORITY_ENCODE = 2
_PRIORITY_SHUTDOWN = 99
_PRIORITY_ABORT = -1


@dataclass(frozen=True)
class AsyncPipelineConfig:
    """Bounds and scheduling controls shared by the async runtime."""

    prefetch_depth: int = 2
    codec_threads: int = 0
    max_workers: int = 2

    def __post_init__(self) -> None:
        if self.prefetch_depth < 0:
            raise ValueError("prefetch_depth must be non-negative")
        if self.codec_threads < 0:
            raise ValueError("codec_threads must be non-negative")
        if self.max_workers < 1:
            raise ValueError("max_workers must be positive")


class AsyncHandle:
    """One packed tensor and its background result."""

    def __init__(self, index: int) -> None:
        self.index = int(index)
        self._condition = threading.Condition()
        self._event = threading.Event()
        self._state = "pending"
        self._value: Any = None
        self._error: BaseException | None = None

    @property
    def state(self) -> str:
        with self._condition:
            return self._state

    def is_ready(self) -> bool:
        """Return True once the background operation finished (ready or error)."""
        return self._event.is_set()

    def clear_value(self) -> None:
        """Drop strong reference to the restored payload after consumption."""
        with self._condition:
            self._value = None

    def mark_scheduled(self) -> bool:
        """Mark this handle as scheduled and report whether it changed state."""
        with self._condition:
            if self._state == "pending":
                self._state = "scheduled"
                return True
            return False

    def mark_ready(self, value: Any) -> None:
        with self._condition:
            if self._state in {"ready", "error"}:
                raise RuntimeError(f"handle {self.index} is already completed")
            self._state = "ready"
            self._value = value
            self._event.set()
            self._condition.notify_all()

    def mark_error(self, error: BaseException) -> None:
        with self._condition:
            if self._state in {"ready", "error"}:
                raise RuntimeError(f"handle {self.index} is already completed")
            self._state = "error"
            self._error = error
            self._event.set()
            self._condition.notify_all()

    def wait(self, timeout: float | None = None) -> Any:
        if not self._event.wait(timeout):
            raise TimeoutError(f"timed out waiting for handle {self.index}")
        with self._condition:
            if self._state == "error":
                assert self._error is not None
                raise self._error
            if self._state != "ready":
                raise RuntimeError(f"handle {self.index} completed in state {self._state}")
            return self._value


class PrefetchScheduler:
    """Schedule a requested handle and earlier reverse-order neighbors once."""

    def __init__(self, *, prefetch_depth: int, size: int = 0) -> None:
        if prefetch_depth < 0:
            raise ValueError("prefetch_depth must be non-negative")
        if size < 0:
            raise ValueError("size must be non-negative")
        self.prefetch_depth = int(prefetch_depth)
        self.size = int(size)
        self._handles = [AsyncHandle(index) for index in range(self.size)]
        self._scheduled: set[int] = set()
        self._lock = threading.Lock()

    def register(self) -> AsyncHandle:
        """Append and return a new handle for dynamic pack-order registration."""
        with self._lock:
            index = len(self._handles)
            handle = AsyncHandle(index)
            self._handles.append(handle)
            self.size = len(self._handles)
            return handle

    def handle(self, index: int) -> AsyncHandle:
        with self._lock:
            self._validate_index(index)
            return self._handles[index]

    def request_with_priority(
        self,
        index: int,
        schedule: Callable[[int, bool], None],
    ) -> tuple[AsyncHandle, bool]:
        """Schedule ``index`` and up to ``prefetch_depth`` earlier handles.

        Returns ``(handle, was_already_scheduled)``.  ``schedule(candidate,
        is_demand)`` receives ``True`` only for ``candidate == index``.
        """
        to_schedule: list[tuple[int, bool]] = []
        with self._lock:
            self._validate_index(index)
            was_scheduled = index in self._scheduled
            handle = self._handles[index]
            first = max(0, index - self.prefetch_depth)
            for candidate in range(index, first - 1, -1):
                if candidate in self._scheduled:
                    continue
                self._scheduled.add(candidate)
                self._handles[candidate].mark_scheduled()
                to_schedule.append((candidate, candidate == index))
        for candidate, is_demand in to_schedule:
            schedule(candidate, is_demand)
        return handle, was_scheduled

    def request(self, index: int, schedule: Callable[[int], None]) -> AsyncHandle:
        """Schedule ``index`` and up to ``prefetch_depth`` earlier handles."""
        handle, _ = self.request_with_priority(index, lambda candidate, _is_demand: schedule(candidate))
        return handle

    def reset(self) -> None:
        """Clear all registered handles and scheduling state."""
        with self._lock:
            self._handles.clear()
            self._scheduled.clear()
            self.size = 0

    def _validate_index(self, index: int) -> None:
        if index < 0 or index >= self.size:
            raise IndexError(f"handle index {index} outside [0, {self.size})")


@dataclass
class AsyncTelemetry:
    """Counters specific to asynchronous scheduling and deadline waits."""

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

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["prefetch_hit_rate"] = self.prefetch_hit_rate
        return result


class PriorityWorkerPool:
    """Bounded worker pool that runs lower-priority-number tasks first."""

    def __init__(self, max_workers: int = 2) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        self.max_workers = int(max_workers)
        self._queue: queue.PriorityQueue[
            tuple[
                int,
                int,
                float,
                Callable[[], Any] | None,
                concurrent.futures.Future[Any] | None,
                Callable[[float], None] | None,
            ]
        ] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._closed = False
        self._drop_pending = False
        self._sentinels_sent = False
        self._threads = [
            threading.Thread(target=self._worker_loop, name=f"adacode-async-{idx}", daemon=True)
            for idx in range(self.max_workers)
        ]
        for thread in self._threads:
            thread.start()

    def submit(
        self,
        priority: int,
        fn: Callable[[], Any],
        *,
        on_start: Callable[[float], None] | None = None,
    ) -> concurrent.futures.Future[Any]:
        """Submit ``fn`` at ``priority`` (lower integers execute sooner)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("PriorityWorkerPool is shut down")
            future: concurrent.futures.Future[Any] = concurrent.futures.Future()
            self._queue.put((int(priority), next(self._seq), time.perf_counter(), fn, future, on_start))
            return future

    def wait_idle(self) -> None:
        """Block until all currently queued and running tasks have finished."""
        self._queue.join()

    def shutdown(self, wait: bool = True) -> None:
        """Shut down worker threads cleanly; safe to call multiple times."""
        with self._lock:
            self._closed = True
            if not wait:
                self._drop_pending = True
        if wait:
            self._queue.join()
        with self._lock:
            if not self._sentinels_sent:
                self._sentinels_sent = True
                sentinel_prio = _PRIORITY_SHUTDOWN if wait else _PRIORITY_ABORT
                for _ in self._threads:
                    self._queue.put((sentinel_prio, next(self._seq), time.perf_counter(), None, None, None))
        for thread in self._threads:
            thread.join()

    def _worker_loop(self) -> None:
        while True:
            priority, _seq_id, enqueue_t, fn, future, on_start = self._queue.get()
            try:
                if priority in {_PRIORITY_SHUTDOWN, _PRIORITY_ABORT} or fn is None or future is None:
                    return
                if self._drop_pending:
                    future.cancel()
                    continue
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    if on_start is not None:
                        on_start(time.perf_counter() - enqueue_t)
                    result = fn()
                except BaseException as exc:  # pragma: no branch - propagated to caller
                    future.set_exception(exc)
                else:
                    future.set_result(result)
            finally:
                self._queue.task_done()
