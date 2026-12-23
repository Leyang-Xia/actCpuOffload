"""MindSpeed MM SwapCore + SlabArena + AdaCode executable reference simulation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import threading
from typing import Any, Callable

from ..offload.device_backend import get_process_rss_bytes, resolve_device_backend
from .layout import (
    TensorLayoutDesc,
    compute_storage_window,
    extract_window_u8_view,
    restore_tensor_view,
)
from .swap_codec import CompressionOutcome, SwapCodecConfig, SwapCoreAdaCodeCodec


class SwapState(str, Enum):
    """Six-state SwapCore lifecycle matching MindSpeed MM ``SwapHandle``."""

    HBM_ONLY = "HBM_ONLY"
    D2H_IN_PROGRESS = "D2H_IN_PROGRESS"
    DDR_ONLY = "DDR_ONLY"
    H2D_IN_PROGRESS = "H2D_IN_PROGRESS"
    REPLICATED = "REPLICATED"
    EMPTY = "EMPTY"


def _align_up(nbytes: int, align: int) -> int:
    n = int(nbytes)
    if n <= 0:
        return 0
    if align <= 1:
        return n
    return ((n + align - 1) // align) * align


@dataclass
class SlabSlot:
    """Host buffer slice allocated from :class:`RefSlabArena`."""

    slot_id: int
    slab_id: int
    requested_bytes: int
    aligned_bytes: int
    tensor: Any
    released: bool = False

    def data_ptr(self) -> int:
        return int(self.tensor.data_ptr()) if self.tensor is not None else 0


@dataclass
class _Slab:
    slab_id: int
    buffer: Any
    capacity_bytes: int
    is_huge: bool
    cursor: int = 0
    refcount: int = 0


class RefSlabArena:
    """Reference model of MindSpeed MM ``SlabArena`` (2 GiB bump pool vs on-demand)."""

    def __init__(
        self,
        slab_size_mb: int | float | None = 2048,
        alignment_bytes: int = 512,
        pin_memory: bool = True,
        torch_mod: Any = None,
    ) -> None:
        self.alignment_bytes = max(1, int(alignment_bytes))
        self.pin_memory = bool(pin_memory)
        self._torch = torch_mod
        if slab_size_mb is None:
            self.slab_size_mb: float | None = None
            self.slab_size_bytes: int | None = None
        else:
            mb_val = float(slab_size_mb)
            if mb_val <= 0.0:
                raise ValueError(f"slab_size_mb must be None or > 0, got {slab_size_mb!r}")
            self.slab_size_mb = mb_val
            self.slab_size_bytes = _align_up(
                max(self.alignment_bytes, int(round(mb_val * 1024 * 1024))),
                self.alignment_bytes,
            )

        self._lock = threading.Lock()
        self._next_slab_id = 1
        self._next_slot_id = 1
        self._std_slabs: dict[int, _Slab] = {}
        self._idle_std_slabs: deque[int] = deque()
        self._current_std_slab_id: int | None = None
        self._huge_slabs: dict[int, _Slab] = {}
        self._ondemand_slots: dict[int, int] = {}

        self._active_slot_bytes = 0
        self._total_capacity_bytes = 0
        self._peak_total_capacity_bytes = 0
        self._peak_active_slot_bytes = 0
        self._alloc_count = 0
        self._release_count = 0

    def _get_torch(self) -> Any:
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def _alloc_cpu_u8(self, nbytes: int) -> Any:
        torch = self._get_torch()
        if nbytes <= 0:
            return torch.empty((0,), dtype=torch.uint8, device="cpu")
        if self.pin_memory:
            try:
                return torch.empty((nbytes,), dtype=torch.uint8, device="cpu", pin_memory=True)
            except RuntimeError:
                pass
        return torch.empty((nbytes,), dtype=torch.uint8, device="cpu")

    def _note_peaks_locked(self) -> None:
        if self._active_slot_bytes > self._peak_active_slot_bytes:
            self._peak_active_slot_bytes = self._active_slot_bytes
        if self._total_capacity_bytes > self._peak_total_capacity_bytes:
            self._peak_total_capacity_bytes = self._total_capacity_bytes

    def allocate(self, num_bytes: int) -> SlabSlot:
        """Allocate a host buffer slice of at least ``num_bytes``."""
        req = max(0, int(num_bytes))
        if req == 0:
            buf = self._alloc_cpu_u8(0)
            with self._lock:
                slot_id = self._next_slot_id
                self._next_slot_id += 1
                self._alloc_count += 1
                return SlabSlot(
                    slot_id=slot_id,
                    slab_id=0,
                    requested_bytes=0,
                    aligned_bytes=0,
                    tensor=buf,
                )

        if self.slab_size_bytes is None:
            buf = self._alloc_cpu_u8(req)
            with self._lock:
                slot_id = self._next_slot_id
                self._next_slot_id += 1
                self._ondemand_slots[slot_id] = req
                self._active_slot_bytes += req
                self._total_capacity_bytes += req
                self._alloc_count += 1
                self._note_peaks_locked()
                return SlabSlot(
                    slot_id=slot_id,
                    slab_id=0,
                    requested_bytes=req,
                    aligned_bytes=req,
                    tensor=buf,
                )

        aligned = _align_up(req, self.alignment_bytes)
        if aligned > self.slab_size_bytes:
            buf = self._alloc_cpu_u8(aligned)
            with self._lock:
                slab_id = self._next_slab_id
                self._next_slab_id += 1
                slot_id = self._next_slot_id
                self._next_slot_id += 1
                slab = _Slab(
                    slab_id=slab_id,
                    buffer=buf,
                    capacity_bytes=aligned,
                    is_huge=True,
                    cursor=aligned,
                    refcount=1,
                )
                self._huge_slabs[slab_id] = slab
                self._active_slot_bytes += aligned
                self._total_capacity_bytes += aligned
                self._alloc_count += 1
                self._note_peaks_locked()
                view = buf[:req]
                return SlabSlot(
                    slot_id=slot_id,
                    slab_id=slab_id,
                    requested_bytes=req,
                    aligned_bytes=aligned,
                    tensor=view,
                )

        with self._lock:
            slab: _Slab | None = None
            if self._current_std_slab_id is not None:
                cand = self._std_slabs.get(self._current_std_slab_id)
                if cand is not None and (cand.cursor + aligned) <= cand.capacity_bytes:
                    slab = cand
            if slab is None and self._idle_std_slabs:
                idle_id = self._idle_std_slabs.popleft()
                slab = self._std_slabs[idle_id]
                slab.cursor = 0
                self._current_std_slab_id = idle_id

            if slab is None:
                buf = self._alloc_cpu_u8(self.slab_size_bytes)
                slab_id = self._next_slab_id
                self._next_slab_id += 1
                slab = _Slab(
                    slab_id=slab_id,
                    buffer=buf,
                    capacity_bytes=self.slab_size_bytes,
                    is_huge=False,
                    cursor=0,
                    refcount=0,
                )
                self._std_slabs[slab_id] = slab
                self._current_std_slab_id = slab_id
                self._total_capacity_bytes += self.slab_size_bytes

            offset = slab.cursor
            slab.cursor += aligned
            slab.refcount += 1
            slot_id = self._next_slot_id
            self._next_slot_id += 1
            self._active_slot_bytes += aligned
            self._alloc_count += 1
            self._note_peaks_locked()
            view = slab.buffer[offset : offset + req]
            return SlabSlot(
                slot_id=slot_id,
                slab_id=slab.slab_id,
                requested_bytes=req,
                aligned_bytes=aligned,
                tensor=view,
            )

    def release(self, slot: SlabSlot | None) -> bool:
        """Release ``slot`` idempotently; standard slab holes wait until refcount == 0."""
        if slot is None or slot.released:
            return False
        with self._lock:
            if slot.released:
                return False
            slot.released = True
            slot.tensor = None
            self._release_count += 1

            if slot.aligned_bytes == 0:
                return True

            if self.slab_size_bytes is None:
                sz = self._ondemand_slots.pop(slot.slot_id, slot.aligned_bytes)
                self._active_slot_bytes = max(0, self._active_slot_bytes - sz)
                self._total_capacity_bytes = max(0, self._total_capacity_bytes - sz)
                return True

            self._active_slot_bytes = max(0, self._active_slot_bytes - slot.aligned_bytes)
            slab = self._huge_slabs.get(slot.slab_id)
            if slab is not None:
                slab.refcount = max(0, slab.refcount - 1)
                if slab.refcount == 0:
                    self._huge_slabs.pop(slot.slab_id, None)
                    slab.buffer = None
                    self._total_capacity_bytes = max(0, self._total_capacity_bytes - slab.capacity_bytes)
                return True

            slab = self._std_slabs.get(slot.slab_id)
            if slab is not None:
                slab.refcount = max(0, slab.refcount - 1)
                if slab.refcount == 0:
                    slab.cursor = 0
                    if self._current_std_slab_id == slab.slab_id:
                        self._current_std_slab_id = None
                    if slab.slab_id not in self._idle_std_slabs:
                        self._idle_std_slabs.append(slab.slab_id)
                return True
            return False

    def clear(self) -> None:
        """Free all retained idle/huge/on-demand backing buffers."""
        with self._lock:
            for slab in self._std_slabs.values():
                slab.buffer = None
            for slab in self._huge_slabs.values():
                slab.buffer = None
            self._std_slabs.clear()
            self._idle_std_slabs.clear()
            self._current_std_slab_id = None
            self._huge_slabs.clear()
            self._ondemand_slots.clear()
            self._active_slot_bytes = 0
            self._total_capacity_bytes = 0

    def stats(self) -> dict[str, Any]:
        """Return arena capacity, active residency, and slab count telemetry."""
        with self._lock:
            idle_cnt = sum(1 for slab in self._std_slabs.values() if slab.refcount == 0)
            return {
                "on_demand": self.slab_size_bytes is None,
                "slab_size_mb": self.slab_size_mb,
                "alignment_bytes": self.alignment_bytes,
                "active_slot_bytes": self._active_slot_bytes,
                "total_capacity_bytes": self._total_capacity_bytes,
                "peak_total_capacity_bytes": self._peak_total_capacity_bytes,
                "peak_active_slot_bytes": self._peak_active_slot_bytes,
                "std_slab_count": len(self._std_slabs),
                "idle_std_slab_count": idle_cnt,
                "huge_slab_count": len(self._huge_slabs),
                "alloc_count": self._alloc_count,
                "release_count": self._release_count,
            }


class RefSwapHandle:
    """Reference SwapCore handle enforcing strict ownership invariants and host sync."""

    def __init__(
        self,
        tensor: Any,
        *,
        arena: RefSlabArena,
        codec: SwapCoreAdaCodeCodec | None = None,
        backend: Any = None,
        site_key: str = "default",
        d2h_stream: Any = None,
        h2d_stream: Any = None,
        alignment_bytes: int | None = None,
        enable_timing: bool = True,
        handle_id: int = 0,
        on_state_change: Callable[["RefSwapHandle"], None] | None = None,
    ) -> None:
        self.handle_id = int(handle_id)
        self.arena = arena
        self.codec = codec
        self.backend = backend or resolve_device_backend("auto")
        self.site_key = str(site_key)
        self.enable_timing = bool(enable_timing)
        self._on_state_change = on_state_change

        align = int(alignment_bytes) if alignment_bytes is not None else arena.alignment_bytes
        self.layout, _, _ = compute_storage_window(tensor, alignment_bytes=align)
        self.device = tensor.device
        self._orig_dtype = tensor.dtype
        self._d2h_stream = d2h_stream or self.backend.create_stream(self.device)
        self._h2d_stream = h2d_stream or self.backend.create_stream(self.device)

        self.state = SwapState.HBM_ONLY
        self.device_tensor: Any = tensor
        self.pinned_slot: SlabSlot | None = None
        self.compressed_block: Any = None
        self.h2d_staging_slot: SlabSlot | None = None
        # Phase B background pipeline state.
        self.predecode_staging_slot: SlabSlot | None = None
        self._encode_ticket: Any = None
        self._predecode_ticket: Any = None
        self._encode_abandoned = False
        self.async_encode_submitted_count = 0
        self.predecode_hit_count = 0
        self.predecode_miss_count = 0
        self.d2h_start_event: Any = None
        self.d2h_event: Any = None
        self.h2d_start_event: Any = None
        self.h2d_event: Any = None

        self.d2h_bytes = 0
        self.h2d_bytes = 0
        self.d2h_time_s = 0.0
        self.h2d_time_s = 0.0
        self.re_evict_zero_copy_count = 0
        self.inflight_consume_shortcut_count = 0

        self.check_invariants()
        self._notify()

    def _notify(self) -> None:
        if self._on_state_change is not None:
            self._on_state_change(self)

    def check_invariants(self) -> None:
        """Verify SwapCore ownership invariants across all 6 lifecycle states."""
        if self.pinned_slot is not None and self.compressed_block is not None:
            raise AssertionError("Invariant violated: pinned_slot and compressed_block must never coexist")
        if self.h2d_staging_slot is not None and self.state != SwapState.H2D_IN_PROGRESS:
            raise AssertionError(
                f"Invariant violated: h2d_staging_slot live outside H2D_IN_PROGRESS (state={self.state.value})"
            )
        if self.predecode_staging_slot is not None and (
            self.state != SwapState.DDR_ONLY or self.compressed_block is None
        ):
            raise AssertionError(
                f"Invariant violated: predecode_staging_slot live outside compressed DDR_ONLY (state={self.state.value})"
            )
        if self._encode_ticket is not None and self.pinned_slot is None:
            raise AssertionError("Invariant violated: encode in flight without its pinned source")
        if self.state in (SwapState.DDR_ONLY, SwapState.EMPTY) and self.device_tensor is not None:
            raise AssertionError(f"Invariant violated: device_tensor live in state {self.state.value}")
        if self.state == SwapState.EMPTY:
            if (
                self.pinned_slot is not None
                or self.compressed_block is not None
                or self.h2d_staging_slot is not None
                or self.predecode_staging_slot is not None
                or self._encode_ticket is not None
                or self._predecode_ticket is not None
            ):
                raise AssertionError("Invariant violated: EMPTY handle still owns host resources")

    def _record_d2h_elapsed(self) -> None:
        if self.d2h_start_event is not None and self.d2h_event is not None:
            self.d2h_time_s += self.backend.event_elapsed_s(self.d2h_start_event, self.d2h_event)
        self.d2h_start_event = None
        self.d2h_event = None

    def _record_h2d_elapsed(self) -> None:
        if self.h2d_start_event is not None and self.h2d_event is not None:
            self.h2d_time_s += self.backend.event_elapsed_s(self.h2d_start_event, self.h2d_event)
        self.h2d_start_event = None
        self.h2d_event = None

    def start_d2h(self) -> None:
        """Transition ``HBM_ONLY -> D2H_IN_PROGRESS`` with async copy of the 512B window."""
        if self.state != SwapState.HBM_ONLY:
            raise RuntimeError(f"start_d2h requires HBM_ONLY, got {self.state.value}")
        assert self.device_tensor is not None
        if self.layout.window_bytes == 0:
            self.d2h_start_event = None
            self.d2h_event = None
            self.state = SwapState.D2H_IN_PROGRESS
            self.check_invariants()
            self._notify()
            return

        u8_view = extract_window_u8_view(self.device_tensor, self.layout)
        slot = self.arena.allocate(self.layout.window_bytes)
        compute_stream = self.backend.current_stream(self.device)
        d2h_start = self.backend.create_event(enable_timing=self.enable_timing) if self.enable_timing else None
        d2h_end = self.backend.create_event(enable_timing=self.enable_timing)

        try:
            with self.backend.device_context(self.device):
                self.backend.wait_stream(self._d2h_stream, compute_stream)
                with self.backend.stream_context(self._d2h_stream):
                    if d2h_start is not None:
                        self.backend.record_event(d2h_start, self._d2h_stream)
                    self.backend.copy_async(slot.tensor, u8_view)
                    self.backend.record_event(d2h_end, self._d2h_stream)
                self.backend.record_stream(u8_view, self._d2h_stream)
                self.backend.record_stream(self.device_tensor, self._d2h_stream)
        except BaseException:
            self.arena.release(slot)
            raise

        self.pinned_slot = slot
        self.d2h_start_event = d2h_start
        self.d2h_event = d2h_end
        self.d2h_bytes += self.layout.window_bytes
        self.state = SwapState.D2H_IN_PROGRESS
        self.check_invariants()
        self._notify()

    def _publish_encode_result(self, outcome: Any, block: Any) -> None:
        """Attach a finished background encode, or release it if no longer wanted."""
        if (
            self._encode_abandoned
            or self.state != SwapState.DDR_ONLY
            or self.pinned_slot is None
            or self.compressed_block is not None
        ):
            if block is not None and self.codec is not None:
                self.codec.release_block(block)
            return
        if outcome == CompressionOutcome.COMPRESSED and block is not None:
            slot = self.pinned_slot
            self.pinned_slot = None
            self.compressed_block = block
            self.arena.release(slot)
        elif block is not None and self.codec is not None:
            self.codec.release_block(block)

    def poll_encode(self) -> bool:
        """Publish this handle's background encode if it has completed (non-blocking)."""
        ticket = self._encode_ticket
        if ticket is None or not ticket.done:
            return False
        self._encode_ticket = None
        self._publish_encode_result(ticket.outcome, ticket.block)
        ticket.block = None
        self.check_invariants()
        self._notify()
        return True

    def settle_encode(self) -> None:
        """Wait for this handle's background encode and publish its result."""
        ticket = self._encode_ticket
        if ticket is None:
            return
        self._encode_ticket = None
        outcome, block = self.codec.wait_encode_job(ticket)
        self._publish_encode_result(outcome, block)
        self.check_invariants()
        self._notify()

    @property
    def encode_pending(self) -> bool:
        return self._encode_ticket is not None

    @property
    def predecode_pending(self) -> bool:
        return self._predecode_ticket is not None or self.predecode_staging_slot is not None

    def can_predecode(self) -> bool:
        return bool(
            self.state == SwapState.DDR_ONLY
            and self.compressed_block is not None
            and not self.compressed_block.released
            and self._encode_ticket is None
            and self._predecode_ticket is None
            and self.predecode_staging_slot is None
            and self.codec is not None
            and self.codec.async_decode_enabled
        )

    def start_predecode(self) -> bool:
        """Submit a background decode into a staging slot; the handle stays DDR_ONLY."""
        if not self.can_predecode():
            return False
        staging = self.arena.allocate(self.layout.window_bytes)
        ticket = self.codec.submit_decode_window(self.compressed_block, staging.tensor)
        if ticket is None:
            self.arena.release(staging)
            return False
        self.predecode_staging_slot = staging
        self._predecode_ticket = ticket
        self.check_invariants()
        return True

    def _drop_predecode(self) -> None:
        """Cancel/wait any predecode and release its staging slot."""
        ticket = self._predecode_ticket
        self._predecode_ticket = None
        if ticket is not None and self.codec is not None:
            self.codec.cancel_decode(ticket)
            self.codec.wait_decode_job(ticket, promote=False)
        if self.predecode_staging_slot is not None:
            slot = self.predecode_staging_slot
            self.predecode_staging_slot = None
            self.arena.release(slot)

    def complete_d2h(self) -> bool:
        """Host-synchronize D2H, optionally compress to DDR, drop HBM ref, enter ``DDR_ONLY``."""
        if self.state == SwapState.DDR_ONLY:
            return False
        if self.state != SwapState.D2H_IN_PROGRESS:
            raise RuntimeError(f"complete_d2h requires D2H_IN_PROGRESS, got {self.state.value}")

        # Host sync: the CPU (and any background encoder) may only read the
        # pinned window after the D2H copy has physically completed.
        self.backend.host_synchronize_event(self.d2h_event)
        self._record_d2h_elapsed()
        self.device_tensor = None

        if (
            self.pinned_slot is not None
            and self.codec is not None
            and self.codec.config.enabled
        ):
            if self.codec.async_encode_enabled:
                ticket, outcome, block = self.codec.submit_encode_window(
                    self.pinned_slot.tensor,
                    orig_dtype=self._orig_dtype,
                    site_key=self.site_key,
                    layout=self.layout,
                )
                if ticket is not None:
                    self._encode_ticket = ticket
                    self.async_encode_submitted_count += 1
            else:
                outcome, block = self.codec.compress_window(
                    self.pinned_slot.tensor,
                    orig_dtype=self._orig_dtype,
                    site_key=self.site_key,
                    layout=self.layout,
                )
            if outcome == CompressionOutcome.COMPRESSED and block is not None:
                slot = self.pinned_slot
                self.pinned_slot = None
                self.arena.release(slot)
                self.compressed_block = block

        self.state = SwapState.DDR_ONLY
        self.check_invariants()
        self._notify()
        return True

    def swap_in(self, *, wait: bool = True) -> Any:
        """Restore tensor from DDR to HBM (``DDR_ONLY -> H2D_IN_PROGRESS -> REPLICATED``)."""
        if self.state in (SwapState.HBM_ONLY, SwapState.REPLICATED):
            return self.device_tensor
        if self.state == SwapState.H2D_IN_PROGRESS:
            if wait:
                self.complete_h2d()
            return self.device_tensor
        if self.state == SwapState.D2H_IN_PROGRESS:
            self.complete_d2h()
        if self.state != SwapState.DDR_ONLY:
            raise RuntimeError(f"swap_in requires DDR_ONLY, got {self.state.value}")

        torch = self.backend.torch
        if self.layout.window_bytes == 0:
            empty_dev = self.backend.empty_device((0,), torch.uint8, self.device)
            self.device_tensor = restore_tensor_view(empty_dev, self.layout)
            self.state = SwapState.H2D_IN_PROGRESS
            self.check_invariants()
            self._notify()
            if wait:
                self.complete_h2d()
            return self.device_tensor

        if self._encode_ticket is not None:
            # Early pop while background encode is in flight: the pinned
            # window still holds the original bytes and the encoder only
            # reads it, so H2D straight from pinned_slot (same as the
            # uncompressed path). The late encode result is discarded.
            self._encode_abandoned = True
            ticket = self._encode_ticket
            if ticket.done:
                # Finished but not yet published: drop the result now.
                self._encode_ticket = None
                if ticket.block is not None:
                    self.codec.release_block(ticket.block)
                    ticket.block = None
            elif self.codec.cancel_encode(ticket, discard=True):
                self._encode_ticket = None

        staging_slot: SlabSlot | None = None
        if self.compressed_block is not None:
            if self.codec is None:
                raise RuntimeError("compressed_block present without SwapCoreAdaCodeCodec")
            if self.predecode_staging_slot is not None:
                pre_slot = self.predecode_staging_slot
                pre_ticket = self._predecode_ticket
                self.predecode_staging_slot = None
                self._predecode_ticket = None
                pre_ok = (
                    True
                    if pre_ticket is None
                    else self.codec.wait_decode_job(pre_ticket, promote=True)
                )
                if pre_ok:
                    staging_slot = pre_slot
                    self.predecode_hit_count += 1
                else:
                    self.arena.release(pre_slot)
                    self.predecode_miss_count += 1
            if staging_slot is None:
                staging_slot = self.arena.allocate(self.layout.window_bytes)
                try:
                    self.codec.decompress_into_window(self.compressed_block, staging_slot.tensor)
                except BaseException:
                    self.arena.release(staging_slot)
                    raise
            src_u8 = staging_slot.tensor
            self.h2d_staging_slot = staging_slot
        elif self.pinned_slot is not None:
            src_u8 = self.pinned_slot.tensor
        else:
            raise RuntimeError("DDR_ONLY handle has neither compressed_block nor pinned_slot")

        self.state = SwapState.H2D_IN_PROGRESS
        self.check_invariants()
        self._notify()

        h2d_start = self.backend.create_event(enable_timing=self.enable_timing) if self.enable_timing else None
        h2d_end = self.backend.create_event(enable_timing=self.enable_timing)
        compute_stream = self.backend.current_stream(self.device)
        try:
            with self.backend.device_context(self.device):
                with self.backend.stream_context(self._h2d_stream):
                    flat_dev_u8 = self.backend.empty_device(
                        (self.layout.window_bytes,), torch.uint8, self.device
                    )
                    if h2d_start is not None:
                        self.backend.record_event(h2d_start, self._h2d_stream)
                    self.backend.copy_async(flat_dev_u8, src_u8)
                    self.backend.record_event(h2d_end, self._h2d_stream)
                self.backend.record_stream(flat_dev_u8, self._h2d_stream)
                self.backend.wait_event(compute_stream, h2d_end)
        except BaseException:
            if staging_slot is not None:
                self.h2d_staging_slot = None
                self.arena.release(staging_slot)
            self.state = SwapState.DDR_ONLY
            self.check_invariants()
            self._notify()
            raise

        self.h2d_start_event = h2d_start
        self.h2d_event = h2d_end
        self.h2d_bytes += self.layout.window_bytes
        self.device_tensor = restore_tensor_view(flat_dev_u8, self.layout)
        self.check_invariants()
        self._notify()

        if wait:
            self.complete_h2d()
        return self.device_tensor

    def complete_h2d(self) -> bool:
        """Host-synchronize H2D before releasing transient ``h2d_staging_slot`` -> ``REPLICATED``."""
        if self.state == SwapState.REPLICATED:
            return False
        if self.state != SwapState.H2D_IN_PROGRESS:
            raise RuntimeError(f"complete_h2d requires H2D_IN_PROGRESS, got {self.state.value}")

        self.backend.host_synchronize_event(self.h2d_event)
        self._record_h2d_elapsed()
        if self.h2d_staging_slot is not None:
            slot = self.h2d_staging_slot
            self.h2d_staging_slot = None
            self.arena.release(slot)
        self.state = SwapState.REPLICATED
        self.check_invariants()
        self._notify()
        return True

    def evict_from_replicated(self) -> bool:
        """Zero-copy re-eviction: ``REPLICATED -> DDR_ONLY`` retaining existing host copy."""
        if self.state == SwapState.H2D_IN_PROGRESS:
            self.complete_h2d()
        if self.state != SwapState.REPLICATED:
            raise RuntimeError(
                f"evict_from_replicated requires REPLICATED, got {self.state.value}"
            )
        self.device_tensor = None
        self.state = SwapState.DDR_ONLY
        self.re_evict_zero_copy_count += 1
        self.check_invariants()
        self._notify()
        return True

    def consume(self) -> Any:
        """Return device tensor and release all host buffers, transitioning to ``EMPTY``."""
        if self.state == SwapState.EMPTY:
            raise RuntimeError("Cannot consume an already EMPTY RefSwapHandle")

        if self.state == SwapState.HBM_ONLY:
            dev_t = self.device_tensor
            self.device_tensor = None
            self.state = SwapState.EMPTY
            self.check_invariants()
            self._notify()
            return dev_t

        if self.state == SwapState.D2H_IN_PROGRESS:
            self.backend.host_synchronize_event(self.d2h_event)
            self._record_d2h_elapsed()
            if self.pinned_slot is not None:
                slot = self.pinned_slot
                self.pinned_slot = None
                self.arena.release(slot)
            self.inflight_consume_shortcut_count += 1
            dev_t = self.device_tensor
            self.device_tensor = None
            self.state = SwapState.EMPTY
            self.check_invariants()
            self._notify()
            return dev_t

        if self.state == SwapState.DDR_ONLY:
            self.swap_in(wait=True)
        elif self.state == SwapState.H2D_IN_PROGRESS:
            self.complete_h2d()

        dev_t = self.device_tensor
        self.clear()
        return dev_t

    def clear(self) -> bool:
        """Idempotently release all host/device resources and transition to ``EMPTY``."""
        if self.state == SwapState.EMPTY:
            return False
        if self.d2h_event is not None:
            self.backend.host_synchronize_event(self.d2h_event)
            self._record_d2h_elapsed()
        if self.h2d_event is not None:
            self.backend.host_synchronize_event(self.h2d_event)
            self._record_h2d_elapsed()
        # Drain background jobs before releasing any buffer they may touch.
        if self._encode_ticket is not None:
            ticket = self._encode_ticket
            self._encode_ticket = None
            self._encode_abandoned = True
            if self.codec is not None:
                self.codec.cancel_encode(ticket, discard=True)
                _, late_block = self.codec.wait_encode_job(ticket, discard=True)
                if late_block is not None:
                    self.codec.release_block(late_block)
        self._drop_predecode()
        if self.pinned_slot is not None:
            slot = self.pinned_slot
            self.pinned_slot = None
            self.arena.release(slot)
        if self.h2d_staging_slot is not None:
            slot = self.h2d_staging_slot
            self.h2d_staging_slot = None
            self.arena.release(slot)
        if self.compressed_block is not None:
            blk = self.compressed_block
            self.compressed_block = None
            if self.codec is not None:
                self.codec.release_block(blk)
        self.device_tensor = None
        self.state = SwapState.EMPTY
        self.check_invariants()
        self._notify()
        return True


class RefSwapCache:
    """Reference SwapCore cache coordinating HBM residency, arena slots, and AdaCode codec."""

    def __init__(
        self,
        arena: RefSlabArena,
        *,
        capacity_mb: float = 0.0,
        enable_prefetch: bool = False,
        codec: SwapCoreAdaCodeCodec | None = None,
        backend: Any = None,
        device: Any = None,
        enable_timing: bool = True,
    ) -> None:
        self.arena = arena
        self.capacity_mb = max(0.0, float(capacity_mb))
        self.capacity_bytes = int(round(self.capacity_mb * 1024 * 1024))
        self.enable_prefetch = bool(enable_prefetch)
        self.codec = codec
        self.backend = backend or resolve_device_backend("auto")
        self.device = device
        self.enable_timing = bool(enable_timing)

        self._lock = threading.Lock()
        self._next_handle_id = 1
        self._handles: dict[int, RefSwapHandle] = {}
        self._resident_order: deque[int] = deque()
        self._d2h_streams: dict[str, Any] = {}
        self._h2d_streams: dict[str, Any] = {}

        self._put_count = 0
        self._pop_count = 0
        # Transition graph learned in the first iteration (pop order by put
        # position), used by the B2-b predecode chain from the second on.
        self._put_order: list[RefSwapHandle] = []
        self._handle_to_put_idx: dict[int, int] = {}
        self._pop_put_indices: list[int] = []
        self._transitions: list[int] = []
        self._is_first_iter = True
        self._step_pop_count = 0
        self._predecode_submitted_count = 0
        self._raw_tensor_bytes_total = 0
        self._raw_window_bytes_total = 0

        # Cumulative metrics rolled up as handles transition to EMPTY
        self._retired_d2h_bytes = 0
        self._retired_h2d_bytes = 0
        self._retired_d2h_time_s = 0.0
        self._retired_h2d_time_s = 0.0
        self._retired_re_evict_count = 0
        self._retired_shortcut_count = 0

        self._peak_host_active_bytes = 0
        self._peak_host_committed_bytes = 0
        self._step_end_retained_pinned_bytes = 0
        self._step_end_retained_compressed_bytes = 0
        self._last_step_rss = get_process_rss_bytes()

    def _stream_for(self, cache: dict[str, Any], device: Any) -> Any:
        key = str(device)
        stream = cache.get(key)
        if stream is None:
            stream = self.backend.create_stream(device)
            cache[key] = stream
        return stream

    def _current_host_footprint(self) -> tuple[int, int, int, int]:
        arena_stats = self.arena.stats()
        pinned_active = int(arena_stats["active_slot_bytes"])
        pinned_capacity = int(arena_stats["total_capacity_bytes"])
        if self.codec is not None:
            cstats = self.codec.stats()["bytes"]
            comp_alloc = int(cstats["live_allocated_bytes"])
            comp_meta = int(cstats["live_metadata_bytes"])
            workspace = int(cstats["workspace_bytes"])
        else:
            comp_alloc = 0
            comp_meta = 0
            workspace = 0
        active_total = pinned_active + comp_alloc + comp_meta
        committed_total = pinned_capacity + comp_alloc + comp_meta + workspace
        return active_total, committed_total, pinned_capacity, comp_alloc + comp_meta

    def _sample_host_peaks(self) -> None:
        active_total, committed_total, _, _ = self._current_host_footprint()
        if active_total > self._peak_host_active_bytes:
            self._peak_host_active_bytes = active_total
        if committed_total > self._peak_host_committed_bytes:
            self._peak_host_committed_bytes = committed_total

    def _on_handle_change(self, handle: RefSwapHandle) -> None:
        self._sample_host_peaks()
        if handle.state == SwapState.REPLICATED:
            with self._lock:
                if (
                    handle.handle_id in self._handles
                    and handle.handle_id not in self._resident_order
                ):
                    self._resident_order.append(handle.handle_id)
        if handle.state == SwapState.EMPTY:
            with self._lock:
                removed = self._handles.pop(handle.handle_id, None)
            if removed is not None:
                self._retired_d2h_bytes += removed.d2h_bytes
                self._retired_h2d_bytes += removed.h2d_bytes
                self._retired_d2h_time_s += removed.d2h_time_s
                self._retired_h2d_time_s += removed.h2d_time_s
                self._retired_re_evict_count += removed.re_evict_zero_copy_count
                self._retired_shortcut_count += removed.inflight_consume_shortcut_count

    def _hbm_resident_bytes(self) -> int:
        total = 0
        for h in self._handles.values():
            if h.state in (SwapState.HBM_ONLY, SwapState.REPLICATED):
                total += h.layout.window_bytes
        return total

    def _evict_for_capacity(self, needed_bytes: int) -> None:
        while self._resident_order and (self._hbm_resident_bytes() + needed_bytes) > self.capacity_bytes:
            hid = self._resident_order.popleft()
            h = self._handles.get(hid)
            if h is None:
                continue
            if h.state == SwapState.REPLICATED:
                h.evict_from_replicated()
            elif h.state == SwapState.HBM_ONLY:
                h.start_d2h()
                h.complete_d2h()

    def put(
        self,
        tensor: Any,
        site_key: str = "default",
        *,
        defer_complete_d2h: bool = False,
    ) -> RefSwapHandle:
        """Register and offload ``tensor`` (subject to ``capacity_mb``), returning a handle."""
        if self.device is None:
            self.device = tensor.device
        with self._lock:
            hid = self._next_handle_id
            self._next_handle_id += 1
        d2h_stream = self._stream_for(self._d2h_streams, tensor.device)
        h2d_stream = self._stream_for(self._h2d_streams, tensor.device)
        handle = RefSwapHandle(
            tensor,
            arena=self.arena,
            codec=self.codec,
            backend=self.backend,
            site_key=site_key,
            d2h_stream=d2h_stream,
            h2d_stream=h2d_stream,
            enable_timing=self.enable_timing,
            handle_id=hid,
            on_state_change=self._on_handle_change,
        )
        self._poll_background_encodes()
        with self._lock:
            self._handles[hid] = handle
        self._put_order.append(handle)
        self._handle_to_put_idx[hid] = len(self._put_order) - 1
        self._put_count += 1
        self._raw_tensor_bytes_total += int(tensor.numel() * tensor.element_size())
        self._raw_window_bytes_total += handle.layout.window_bytes

        if self.capacity_bytes <= 0 or handle.layout.window_bytes > self.capacity_bytes:
            handle.start_d2h()
            if not defer_complete_d2h:
                handle.complete_d2h()
        else:
            self._evict_for_capacity(handle.layout.window_bytes)
            self._resident_order.append(hid)

        self._sample_host_peaks()
        return handle

    def _poll_background_encodes(self) -> int:
        """Reap completed background encodes and publish them on their handles."""
        codec = self.codec
        if codec is None or not codec.async_encode_enabled:
            return 0
        reaped = codec.poll_completed_encodes()
        if reaped:
            for h in list(self._handles.values()):
                h.poll_encode()
        return reaped

    def _predecode_chain(self) -> int:
        """B2-b: submit background decodes for up to lookahead future pops.

        Walks the learned transition graph forward from the next pop. Only
        submits decodes (no H2D, no HBM use). Handles that already have a
        predecode are counted but never submitted twice.
        """
        codec = self.codec
        if (
            not self.enable_prefetch
            or self._is_first_iter
            or not self._transitions
            or codec is None
            or not codec.async_decode_enabled
        ):
            return 0
        lookahead = codec.predecode_lookahead
        occupied = 0
        submitted = 0
        step = self._step_pop_count + 1
        while step < len(self._transitions) and occupied < lookahead:
            put_idx = self._transitions[step]
            step += 1
            if not (0 <= put_idx < len(self._put_order)):
                break
            cand = self._put_order[put_idx]
            if cand.handle_id not in self._handles:
                break
            if cand.state != SwapState.DDR_ONLY:
                continue
            if cand.predecode_pending:
                occupied += 1
                continue
            if cand.encode_pending:
                cand.poll_encode()
            if cand.can_predecode() and cand.start_predecode():
                submitted += 1
                occupied += 1
        self._predecode_submitted_count += submitted
        return submitted

    def pop(self, handle: RefSwapHandle) -> Any:
        """Consume ``handle``, restoring its device tensor and freeing host resources."""
        self._poll_background_encodes()
        put_idx = self._handle_to_put_idx.get(handle.handle_id)
        if self._is_first_iter and put_idx is not None:
            self._pop_put_indices.append(put_idx)
        tensor = handle.consume()
        self._step_pop_count += 1
        if self.enable_prefetch and not self._is_first_iter:
            self._poll_background_encodes()
            self._predecode_chain()
        self._pop_count += 1
        self._sample_host_peaks()
        return tensor

    def _finish_iteration_history(self) -> None:
        if self._is_first_iter and len(self._pop_put_indices) >= 2:
            self._transitions = list(self._pop_put_indices)
            self._is_first_iter = False
        self._pop_put_indices.clear()
        self._put_order.clear()
        self._handle_to_put_idx.clear()
        self._step_pop_count = 0

    def drain_background(self) -> dict[str, int]:
        """Cancel unstarted background jobs and wait for running ones."""
        if self.codec is None:
            return {"drained_encodes": 0, "drained_decodes": 0}
        return self.codec.drain(cancel_pending=True)

    def step_end(self, step_idx: int | None = None) -> dict[str, Any]:
        """Drain background jobs, clear unconsumed handles, finalize step metrics, sample RSS."""
        self._finish_iteration_history()
        self.drain_background()
        for h in list(self._handles.values()):
            h.clear()
        self._handles.clear()
        self._resident_order.clear()

        codec_step = self.codec.mark_step_end(step_idx) if self.codec is not None else None
        self._sample_host_peaks()
        _, _, pinned_cap, comp_live = self._current_host_footprint()
        self._step_end_retained_pinned_bytes = pinned_cap
        self._step_end_retained_compressed_bytes = comp_live
        self._last_step_rss = get_process_rss_bytes()
        return {
            "step_idx": step_idx,
            "codec_step": codec_step,
            "pinned_arena": self.arena.stats(),
            "host_total": self.metrics()["host_total"],
            "process_rss": self._last_step_rss,
        }

    def clear(self) -> None:
        """Drain background jobs, then idempotently clear all live swap handles."""
        self._finish_iteration_history()
        self.drain_background()
        for h in list(self._handles.values()):
            h.clear()
        self._handles.clear()
        self._resident_order.clear()
        self._sample_host_peaks()

    def close(self) -> None:
        """Clear live handles, release arena slabs, and close codec."""
        self.clear()
        self.arena.clear()
        if self.codec is not None:
            self.codec.close()

    def metrics(self) -> dict[str, Any]:
        """Return full SwapCore telemetry across compression, arena, host total, timing, and RSS."""
        self._sample_host_peaks()
        live_handles = list(self._handles.values())
        d2h_bytes = self._retired_d2h_bytes + sum(h.d2h_bytes for h in live_handles)
        h2d_bytes = self._retired_h2d_bytes + sum(h.h2d_bytes for h in live_handles)
        d2h_time_s = self._retired_d2h_time_s + sum(h.d2h_time_s for h in live_handles)
        h2d_time_s = self._retired_h2d_time_s + sum(h.h2d_time_s for h in live_handles)
        re_evict = self._retired_re_evict_count + sum(h.re_evict_zero_copy_count for h in live_handles)
        shortcut = self._retired_shortcut_count + sum(
            h.inflight_consume_shortcut_count for h in live_handles
        )

        active_now, committed_now, pinned_cap, comp_live = self._current_host_footprint()
        comp_stats = (
            self.codec.stats()
            if self.codec is not None
            else {
                "enabled": False,
                "codec_name": "none",
                "storage_mode": "none",
                "codec_threads": 1,
                "simd_backend": "disabled",
                "outcomes": {
                    CompressionOutcome.COMPRESSED.value: 0,
                    CompressionOutcome.FALLBACK_UNSUPPORTED.value: 0,
                    CompressionOutcome.FALLBACK_INSUFFICIENT_SAVING.value: 0,
                    CompressionOutcome.FALLBACK_ERROR.value: 0,
                },
                "bytes": {
                    "attempted_raw_bytes": 0,
                    "compressed_raw_bytes": 0,
                    "compressed_payload_bytes": 0,
                    "allocated_bytes": 0,
                    "metadata_bytes": 0,
                    "live_allocated_bytes": 0,
                    "live_metadata_bytes": 0,
                    "peak_allocated_bytes": 0,
                    "peak_metadata_bytes": 0,
                    "peak_total_bytes": 0,
                    "workspace_bytes": 0,
                    "peak_workspace_bytes": 0,
                    "net_saved_bytes": 0,
                    "effective_compression_ratio": 1.0,
                },
                "timing": {
                    "encode_time_s": 0.0,
                    "decode_time_s": 0.0,
                    "encode_calls": 0,
                    "decode_calls": 0,
                },
                "first_step": None,
                "steady_state": {"steps": 0, "encode_time_s": 0.0, "decode_time_s": 0.0},
                "native_arena": None,
            }
        )
        rss_now = get_process_rss_bytes()
        return {
            "capacity_mb": self.capacity_mb,
            "enable_prefetch": self.enable_prefetch,
            "put_count": self._put_count,
            "pop_count": self._pop_count,
            "live_handles": len(live_handles),
            "raw_tensor_bytes_total": self._raw_tensor_bytes_total,
            "raw_window_bytes_total": self._raw_window_bytes_total,
            "compression": comp_stats,
            "pinned_arena": self.arena.stats(),
            "host_total": {
                "current_active_bytes": active_now,
                "peak_active_bytes": self._peak_host_active_bytes,
                "current_committed_bytes": committed_now,
                "peak_committed_bytes": self._peak_host_committed_bytes,
                "peak_bytes": self._peak_host_committed_bytes,
                "step_end_retained_pinned_bytes": self._step_end_retained_pinned_bytes,
                "step_end_retained_compressed_bytes": self._step_end_retained_compressed_bytes,
                "current_pinned_capacity_bytes": pinned_cap,
                "current_compressed_bytes": comp_live,
            },
            "timing": {
                "d2h_time_s": d2h_time_s,
                "h2d_time_s": h2d_time_s,
                "encode_time_s": float(comp_stats["timing"]["encode_time_s"]),
                "decode_time_s": float(comp_stats["timing"]["decode_time_s"]),
                "d2h_bytes": d2h_bytes,
                "h2d_bytes": h2d_bytes,
            },
            "process_rss": rss_now,
            "re_evict_zero_copy_count": re_evict,
            "inflight_consume_shortcut_count": shortcut,
        }


class RefSwapManager:
    """High-level manager orchestrating :class:`RefSwapCache` and step boundaries."""

    def __init__(
        self,
        cache: RefSwapCache | None = None,
        *,
        slab_size_mb: int | float | None = None,
        capacity_mb: float = 0.0,
        enable_prefetch: bool = False,
        codec_config: SwapCodecConfig | None = None,
        backend: Any = None,
        device: Any = None,
        pin_memory: bool = True,
    ) -> None:
        if cache is not None:
            self.cache = cache
            self._owns_resources = False
        else:
            b = backend or resolve_device_backend("auto")
            arena = RefSlabArena(
                slab_size_mb=slab_size_mb,
                pin_memory=pin_memory,
                torch_mod=getattr(b, "torch", None),
            )
            codec = (
                SwapCoreAdaCodeCodec(codec_config, torch_mod=getattr(b, "torch", None))
                if codec_config is not None
                else None
            )
            self.cache = RefSwapCache(
                arena,
                capacity_mb=capacity_mb,
                enable_prefetch=enable_prefetch,
                codec=codec,
                backend=b,
                device=device,
            )
            self._owns_resources = True

    def stash(self, tensor: Any, site_key: str = "default") -> RefSwapHandle:
        return self.cache.put(tensor, site_key=site_key)

    def unstash(self, handle: RefSwapHandle) -> Any:
        return self.cache.pop(handle)

    def offload(self, tensor: Any, site_key: str = "default") -> RefSwapHandle:
        return self.stash(tensor, site_key=site_key)

    def reload(self, handle: RefSwapHandle) -> Any:
        return self.unstash(handle)

    def step_end(self, step_idx: int | None = None) -> dict[str, Any]:
        return self.cache.step_end(step_idx=step_idx)

    def clear(self) -> None:
        self.cache.clear()

    def close(self) -> None:
        if self._owns_resources:
            self.cache.close()
        else:
            self.cache.clear()

    def metrics(self) -> dict[str, Any]:
        return self.cache.metrics()

    def hooks(
        self,
        *,
        model: Any = None,
        exclude_ptrs: set[int] | None = None,
        site_prefix: str = "act",
    ) -> "RefActStashHooks":
        return RefActStashHooks(
            self,
            model=model,
            exclude_ptrs=exclude_ptrs,
            site_prefix=site_prefix,
        )


class RefActStashHooks:
    """Context manager wrapping ``torch.autograd.graph.saved_tensors_hooks`` around SwapCore."""

    def __init__(
        self,
        manager_or_cache: RefSwapManager | RefSwapCache,
        *,
        model: Any = None,
        exclude_ptrs: set[int] | None = None,
        site_prefix: str = "act",
    ) -> None:
        self.manager = (
            manager_or_cache
            if isinstance(manager_or_cache, RefSwapManager)
            else RefSwapManager(cache=manager_or_cache)
        )
        self.model = model
        self._exclude_ptrs: set[int] = set(exclude_ptrs) if exclude_ptrs else set()
        self.site_prefix = str(site_prefix)
        self._pack_idx = 0
        self._ctx: Any = None
        self.skipped_parameters = 0
        self.skipped_non_device = 0

    def _refresh_exclude_ptrs(self) -> None:
        if self.model is None:
            return
        ptrs: set[int] = set()
        for param in self.model.parameters():
            ptrs.add(int(param.untyped_storage().data_ptr()))
        for buf in self.model.buffers():
            ptrs.add(int(buf.untyped_storage().data_ptr()))
        self._exclude_ptrs.update(ptrs)

    def _pack(self, tensor: Any) -> tuple[str, Any]:
        backend = self.manager.cache.backend
        torch = backend.torch
        if not isinstance(tensor, torch.Tensor):
            return ("passthrough", tensor)
        if not backend.is_device_tensor(tensor):
            self.skipped_non_device += 1
            return ("passthrough", tensor)
        if int(tensor.untyped_storage().data_ptr()) in self._exclude_ptrs:
            self.skipped_parameters += 1
            return ("passthrough", tensor)
        site_key = f"{self.site_prefix}#{self._pack_idx}"
        self._pack_idx += 1
        handle = self.manager.stash(tensor, site_key=site_key)
        return ("swap_handle", handle)

    def _unpack(self, packed: tuple[str, Any]) -> Any:
        kind, payload = packed
        if kind == "passthrough":
            return payload
        return self.manager.unstash(payload)

    def reset_pack_index(self) -> None:
        self._pack_idx = 0

    def __enter__(self) -> "RefActStashHooks":
        self._refresh_exclude_ptrs()
        self._pack_idx = 0
        backend = self.manager.cache.backend
        self._ctx = backend.saved_tensors_hooks(self._pack, self._unpack)
        self._ctx.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._ctx is not None:
            self._ctx.__exit__(exc_type, exc, traceback)
            self._ctx = None


__all__ = [
    "RefActStashHooks",
    "RefSlabArena",
    "RefSwapCache",
    "RefSwapHandle",
    "RefSwapManager",
    "SlabSlot",
    "SwapState",
]
