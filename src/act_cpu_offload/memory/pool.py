"""WP3 memory pool models: FixedTensorPool, IndependentCompressedPool, SharedArenaPool, LifoStackPool."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math


def _align_up(size: int, alignment: int) -> int:
    if alignment <= 1:
        return size
    return ((size + alignment - 1) // alignment) * alignment


@dataclass
class PoolStats:
    """Memory capacity, fragmentation, and overflow telemetry for a CPU activation pool."""

    pool_name: str
    peak_committed_bytes: int
    peak_payload_bytes: int
    peak_raw_bytes: int
    current_committed_bytes: int
    current_payload_bytes: int
    internal_waste_bytes: int
    external_fragmentation_ratio: float
    overflow_count: int
    overflow_bytes: int
    alloc_count: int
    free_count: int


class MemoryPool(ABC):
    """Abstract interface for variable-size activation memory allocators."""

    name: str

    def __init__(self) -> None:
        self.current_payload_bytes = 0
        self.current_raw_bytes = 0
        self.peak_payload_bytes = 0
        self.peak_raw_bytes = 0
        self.peak_committed_bytes = 0
        self.alloc_count = 0
        self.free_count = 0
        self.overflow_count = 0
        self.overflow_bytes = 0
        self._live_raw: dict[str, int] = {}
        self._live_payload: dict[str, int] = {}

    def _record_live(self, tensor_id: str, raw_bytes: int, payload_bytes: int) -> None:
        self._live_raw[tensor_id] = raw_bytes
        self._live_payload[tensor_id] = payload_bytes
        self.current_raw_bytes += raw_bytes
        self.current_payload_bytes += payload_bytes
        self.peak_raw_bytes = max(self.peak_raw_bytes, self.current_raw_bytes)
        self.peak_payload_bytes = max(self.peak_payload_bytes, self.current_payload_bytes)
        self.alloc_count += 1

    def _pop_live(self, tensor_id: str) -> tuple[int, int]:
        raw = self._live_raw.pop(tensor_id)
        payload = self._live_payload.pop(tensor_id)
        self.current_raw_bytes -= raw
        self.current_payload_bytes -= payload
        self.free_count += 1
        return raw, payload

    @abstractmethod
    def allocate(
        self,
        tensor_id: str,
        raw_bytes: int,
        compressed_bytes: int,
        predicted_bytes: int | None = None,
    ) -> int:
        """Allocate space for ``tensor_id`` and return committed allocation bytes."""

    @abstractmethod
    def free(self, tensor_id: str) -> int:
        """Release ``tensor_id`` and return freed committed bytes."""

    @abstractmethod
    def stats(self) -> PoolStats:
        """Snapshot current and peak memory telemetry."""


class FixedTensorPool(MemoryPool):
    """As-is fixed-size pool that retains full raw_bytes even after compression."""

    name = "fixed"

    def __init__(self, alignment: int = 4096) -> None:
        super().__init__()
        self.alignment = alignment
        self._allocs: dict[str, int] = {}
        self.current_committed_bytes = 0

    def allocate(
        self,
        tensor_id: str,
        raw_bytes: int,
        compressed_bytes: int,
        predicted_bytes: int | None = None,
    ) -> int:
        del compressed_bytes, predicted_bytes
        committed = _align_up(raw_bytes, self.alignment)
        self._allocs[tensor_id] = committed
        self.current_committed_bytes += committed
        self.peak_committed_bytes = max(self.peak_committed_bytes, self.current_committed_bytes)
        self._record_live(tensor_id, raw_bytes, raw_bytes)
        return committed

    def free(self, tensor_id: str) -> int:
        committed = self._allocs.pop(tensor_id)
        self.current_committed_bytes -= committed
        self._pop_live(tensor_id)
        return committed

    def stats(self) -> PoolStats:
        waste = max(0, self.current_committed_bytes - self.current_payload_bytes)
        return PoolStats(
            pool_name=self.name,
            peak_committed_bytes=self.peak_committed_bytes,
            peak_payload_bytes=self.peak_payload_bytes,
            peak_raw_bytes=self.peak_raw_bytes,
            current_committed_bytes=self.current_committed_bytes,
            current_payload_bytes=self.current_payload_bytes,
            internal_waste_bytes=waste,
            external_fragmentation_ratio=0.0,
            overflow_count=0,
            overflow_bytes=0,
            alloc_count=self.alloc_count,
            free_count=self.free_count,
        )


class IndependentCompressedPool(MemoryPool):
    """Per-tensor compressed allocation with page alignment, metadata, and overflow buffer."""

    name = "independent"

    def __init__(self, alignment: int = 4096, metadata_bytes: int = 64) -> None:
        super().__init__()
        self.alignment = alignment
        self.metadata_bytes = metadata_bytes
        self._allocs: dict[str, int] = {}
        self.current_committed_bytes = 0

    def allocate(
        self,
        tensor_id: str,
        raw_bytes: int,
        compressed_bytes: int,
        predicted_bytes: int | None = None,
    ) -> int:
        reserved = compressed_bytes if predicted_bytes is None else predicted_bytes
        primary = _align_up(reserved + self.metadata_bytes, self.alignment)
        overflow = max(0, compressed_bytes - reserved)
        if overflow > 0:
            self.overflow_count += 1
            self.overflow_bytes += overflow
        committed = primary + _align_up(overflow, self.alignment) if overflow > 0 else primary
        self._allocs[tensor_id] = committed
        self.current_committed_bytes += committed
        self.peak_committed_bytes = max(self.peak_committed_bytes, self.current_committed_bytes)
        self._record_live(tensor_id, raw_bytes, compressed_bytes)
        return committed

    def free(self, tensor_id: str) -> int:
        committed = self._allocs.pop(tensor_id)
        self.current_committed_bytes -= committed
        self._pop_live(tensor_id)
        return committed

    def stats(self) -> PoolStats:
        waste = max(0, self.current_committed_bytes - self.current_payload_bytes)
        return PoolStats(
            pool_name=self.name,
            peak_committed_bytes=self.peak_committed_bytes,
            peak_payload_bytes=self.peak_payload_bytes,
            peak_raw_bytes=self.peak_raw_bytes,
            current_committed_bytes=self.current_committed_bytes,
            current_payload_bytes=self.current_payload_bytes,
            internal_waste_bytes=waste,
            external_fragmentation_ratio=0.0,
            overflow_count=self.overflow_count,
            overflow_bytes=self.overflow_bytes,
            alloc_count=self.alloc_count,
            free_count=self.free_count,
        )


class SharedArenaPool(MemoryPool):
    """Growable shared variable-size arena with coalescing free-list and metadata accounting."""

    name = "arena"

    def __init__(
        self,
        chunk_bytes: int = 128 * 1024 * 1024,
        alignment: int = 64,
        metadata_ratio: float = 0.05,
    ) -> None:
        super().__init__()
        self.chunk_bytes = chunk_bytes
        self.alignment = alignment
        self.metadata_ratio = metadata_ratio
        # Free list represented per chunk as sorted non-overlapping [offset, size] spans.
        self._chunks: list[int] = []
        self._free_spans: list[list[tuple[int, int]]] = []
        self._allocs: dict[str, tuple[int, int, int]] = {}  # tid -> (chunk_idx, offset, span_size)
        self._live_span_bytes = 0
        self.total_committed_bytes = 0

    def _add_chunk(self, min_size: int) -> int:
        csize = max(self.chunk_bytes, _align_up(min_size, self.alignment))
        idx = len(self._chunks)
        self._chunks.append(csize)
        self._free_spans.append([(0, csize)])
        self.total_committed_bytes += csize
        self.peak_committed_bytes = max(self.peak_committed_bytes, self.total_committed_bytes)
        return idx

    def allocate(
        self,
        tensor_id: str,
        raw_bytes: int,
        compressed_bytes: int,
        predicted_bytes: int | None = None,
    ) -> int:
        reserved = compressed_bytes if predicted_bytes is None else predicted_bytes
        if compressed_bytes > reserved:
            overflow = compressed_bytes - reserved
            self.overflow_count += 1
            self.overflow_bytes += overflow
        req_payload = max(compressed_bytes, reserved)
        span_size = _align_up(int(math.ceil(req_payload * (1.0 + self.metadata_ratio))), self.alignment)

        # Best-fit across existing chunks.
        best: tuple[int, int, int] | None = None  # (waste, chunk_idx, span_idx)
        for c_idx, spans in enumerate(self._free_spans):
            for s_idx, (_, ssize) in enumerate(spans):
                if ssize >= span_size:
                    waste = ssize - span_size
                    if best is None or waste < best[0]:
                        best = (waste, c_idx, s_idx)
                        if waste == 0:
                            break
            if best is not None and best[0] == 0:
                break

        if best is None:
            c_idx = self._add_chunk(span_size)
            s_idx = 0
        else:
            _, c_idx, s_idx = best

        off, ssize = self._free_spans[c_idx].pop(s_idx)
        if ssize > span_size:
            self._free_spans[c_idx].insert(s_idx, (off + span_size, ssize - span_size))

        self._allocs[tensor_id] = (c_idx, off, span_size)
        self._live_span_bytes += span_size
        self._record_live(tensor_id, raw_bytes, compressed_bytes)
        return span_size

    def free(self, tensor_id: str) -> int:
        c_idx, off, span_size = self._allocs.pop(tensor_id)
        spans = self._free_spans[c_idx]
        spans.append((off, span_size))
        spans.sort()
        # Coalesce adjacent spans.
        merged: list[tuple[int, int]] = []
        for s_off, s_len in spans:
            if merged and merged[-1][0] + merged[-1][1] == s_off:
                prev_off, prev_len = merged[-1]
                merged[-1] = (prev_off, prev_len + s_len)
            else:
                merged.append((s_off, s_len))
        self._free_spans[c_idx] = merged
        self._live_span_bytes -= span_size
        self._pop_live(tensor_id)
        return span_size

    def stats(self) -> PoolStats:
        total_free = sum(slen for spans in self._free_spans for _, slen in spans)
        largest_free = max((slen for spans in self._free_spans for _, slen in spans), default=0)
        ext_frag = ((total_free - largest_free) / total_free) if total_free > 0 else 0.0
        waste = max(0, self._live_span_bytes - self.current_payload_bytes)
        return PoolStats(
            pool_name=self.name,
            peak_committed_bytes=self.peak_committed_bytes,
            peak_payload_bytes=self.peak_payload_bytes,
            peak_raw_bytes=self.peak_raw_bytes,
            current_committed_bytes=self.total_committed_bytes,
            current_payload_bytes=self.current_payload_bytes,
            internal_waste_bytes=waste,
            external_fragmentation_ratio=ext_frag,
            overflow_count=self.overflow_count,
            overflow_bytes=self.overflow_bytes,
            alloc_count=self.alloc_count,
            free_count=self.free_count,
        )


class LifoStackPool(MemoryPool):
    """Bump-pointer stack pool: O(1) reclaim under LIFO, retains tombstones under 1F1B."""

    name = "lifo_stack"

    def __init__(self, alignment: int = 64, metadata_ratio: float = 0.02) -> None:
        super().__init__()
        self.alignment = alignment
        self.metadata_ratio = metadata_ratio
        self._stack: list[list[Any]] = []  # [tensor_id, span_size, is_alive]
        self._index_by_id: dict[str, int] = {}
        self.top_bytes = 0

    def allocate(
        self,
        tensor_id: str,
        raw_bytes: int,
        compressed_bytes: int,
        predicted_bytes: int | None = None,
    ) -> int:
        reserved = compressed_bytes if predicted_bytes is None else predicted_bytes
        if compressed_bytes > reserved:
            self.overflow_count += 1
            self.overflow_bytes += compressed_bytes - reserved
        req = max(compressed_bytes, reserved)
        span_size = _align_up(int(math.ceil(req * (1.0 + self.metadata_ratio))), self.alignment)
        idx = len(self._stack)
        self._stack.append([tensor_id, span_size, True])
        self._index_by_id[tensor_id] = idx
        self.top_bytes += span_size
        self.peak_committed_bytes = max(self.peak_committed_bytes, self.top_bytes)
        self._record_live(tensor_id, raw_bytes, compressed_bytes)
        return span_size

    def free(self, tensor_id: str) -> int:
        idx = self._index_by_id.pop(tensor_id)
        self._stack[idx][2] = False
        reclaimed = 0
        while self._stack and not self._stack[-1][2]:
            _, span_size, _ = self._stack.pop()
            self.top_bytes -= span_size
            reclaimed += span_size
        self._pop_live(tensor_id)
        return reclaimed

    def stats(self) -> PoolStats:
        dead_tombstone_bytes = sum(span for _, span, alive in self._stack if not alive)
        ext_frag = (dead_tombstone_bytes / self.top_bytes) if self.top_bytes > 0 else 0.0
        waste = max(0, self.top_bytes - self.current_payload_bytes)
        return PoolStats(
            pool_name=self.name,
            peak_committed_bytes=self.peak_committed_bytes,
            peak_payload_bytes=self.peak_payload_bytes,
            peak_raw_bytes=self.peak_raw_bytes,
            current_committed_bytes=self.top_bytes,
            current_payload_bytes=self.current_payload_bytes,
            internal_waste_bytes=waste,
            external_fragmentation_ratio=ext_frag,
            overflow_count=self.overflow_count,
            overflow_bytes=self.overflow_bytes,
            alloc_count=self.alloc_count,
            free_count=self.free_count,
        )


def build_pool(pool_type: str, metadata_ratio: float = 0.05) -> MemoryPool:
    """Factory for WP3 memory pool variants."""
    if pool_type == "fixed":
        return FixedTensorPool()
    if pool_type == "independent":
        return IndependentCompressedPool()
    if pool_type == "arena":
        return SharedArenaPool(metadata_ratio=metadata_ratio)
    if pool_type == "lifo_stack":
        return LifoStackPool(metadata_ratio=min(0.02, metadata_ratio))
    raise ValueError(f"Unsupported pool_type: {pool_type!r}")
