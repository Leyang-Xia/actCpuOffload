"""CUDA saved-tensor offload backed by the lossless AdaCode codec.

Tensors are copied to host memory, optionally encoded by the existing ADAC v1
codec, and decoded on demand during backward.  Accounting keeps four quantities
separate:

* ``gpu_to_cpu_bytes`` / ``cpu_to_gpu_bytes`` are uncompressed copy traffic
* ``header_bytes`` is only the ADAC header stored with a compressed block
* ``payload_bytes`` is the stored body (raw tensor, or codec body without header)
* ``peak_*`` is live host residency, not cumulative traffic and not GPU peak
"""

from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass, field
import sys
import time
from typing import Any

from ..codecs.adacode import ADAC_HEADER_SIZE
from .device_backend import (
    AscendNpuRuntimeBackend,
    CpuRuntimeBackend,
    _normalize_device_type_spec,
    is_npu_available,
    resolve_cuda_preferred_device_type,
    resolve_device_type,
)
from .pinned_staging import PinnedBufferHandle, PinnedStagingPool

MODES = ("resident", "raw", "adacode")


class _SyncPinBackend:
    """Minimal backend adapter allowing :class:`PinnedStagingPool` use in sync offload."""

    def __init__(self, torch_mod: Any) -> None:
        self.torch = torch_mod

    def empty_pinned(self, shape: tuple[int, ...], dtype: Any, pin_memory: bool) -> Any:
        return self.torch.empty(shape, dtype=dtype, device="cpu", pin_memory=pin_memory)


@dataclass
class OffloadStats:
    """Counters and timings collected by :class:`CudaAdaCodeOffload`."""

    packed_tensors: int = 0
    unpacked_tensors: int = 0
    skipped_parameters: int = 0
    skipped_non_cuda: int = 0
    resident_tensors: int = 0
    resident_bytes: int = 0
    raw_tensors: int = 0
    adacode_tensors: int = 0
    raw_fallback_tensors: int = 0
    raw_bytes: int = 0
    compressed_bytes: int = 0
    header_bytes: int = 0
    payload_bytes: int = 0
    gpu_to_cpu_bytes: int = 0
    cpu_to_gpu_bytes: int = 0
    peak_pinned_bytes: int = 0
    peak_compressed_bytes: int = 0
    peak_host_bytes: int = 0
    encode_time_s: float = 0.0
    decode_time_s: float = 0.0
    d2h_time_s: float = 0.0
    h2d_time_s: float = 0.0
    nbits_counts: dict[int, int] = field(default_factory=dict)

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / self.compressed_bytes if self.compressed_bytes else 1.0

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["nbits_counts"] = {str(key): value for key, value in sorted(self.nbits_counts.items())}
        result["compression_ratio"] = self.compression_ratio
        return result


def _bf16_to_u16(tensor: Any) -> array:
    """Copy a CPU BF16 tensor into the codec's uint16 representation."""
    import torch

    values = array("H")
    values.frombytes(tensor.detach().contiguous().view(torch.uint16).numpy().tobytes())
    if sys.byteorder != "little":  # pragma: no cover - CUDA hosts are little endian
        values.byteswap()
    return values


def _u16_to_bf16(values: array, shape: tuple[int, ...], *, device: Any) -> Any:
    """Create a BF16 tensor from decoded uint16 values."""
    import torch

    raw = values.tobytes()
    cpu = torch.frombuffer(bytearray(raw), dtype=torch.uint16).clone()
    return cpu.view(torch.bfloat16).reshape(shape).to(device=device, non_blocking=True)


class CudaAdaCodeOffload:
    """Use ``saved_tensors_hooks`` to offload CUDA activations.

    ``mode='resident'`` keeps saved tensors on GPU.  ``mode='raw'`` is the
    pinned-memory offload baseline.  ``mode='adacode'`` encodes BF16 tensors
    with the C++ AdaCode library and stores other dtypes as raw pinned
    tensors.  Parameter storage is excluded so a GEMM weight is not mistaken
    for an activation.  The hook is synchronous so the host-residency peak is
    reproducible; a later stream overlap path can reuse the same counters.
    """

    def __init__(
        self,
        model: Any,
        *,
        mode: str = "adacode",
        selector: str = "contiguous_opt",
        block_shift: int = 10,
        min_elements: int = 1,
        pin_memory: bool = True,
        record_metadata: bool = False,
        use_native_store: bool = True,
        staging_budget_bytes: int = 0,
        nt_store_policy: str | None = None,
        use_nt_stores: bool | None = None,
        nt_store_llc_bytes: int = 0,
        codec_threads: int = 0,
        device_type: str = "auto",
        _backend: Any = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        from ..codecs.native_runtime import normalize_nt_store_policy

        self.model = model
        self.mode = mode
        self.selector = selector
        self.block_shift = block_shift
        self.min_elements = max(1, int(min_elements))
        self.pin_memory = pin_memory
        self.record_metadata = record_metadata
        self.use_native_store = bool(use_native_store)
        self.staging_budget_bytes = max(0, int(staging_budget_bytes))
        self.nt_store_policy = normalize_nt_store_policy(nt_store_policy, use_nt_stores)
        self.use_nt_stores = self.nt_store_policy == "on"
        self.nt_store_llc_bytes = max(0, int(nt_store_llc_bytes))
        self.codec_threads = int(codec_threads)
        self.device_type = _normalize_device_type_spec(device_type)
        self._backend = _backend
        self.codec: Any = None
        self._store: Any = None
        self._staging_pool: PinnedStagingPool | None = None
        self.stats = OffloadStats()
        self.block_metadata: list[dict[str, Any]] = []
        self._param_ptrs: set[int] = set()
        self._ctx: Any = None
        self._live_pinned = 0
        self._live_compressed = 0
        self._step_pack_idx = 0
        self._live_slots: dict[int, int] = {}
        self._live_raw_handles: dict[int, PinnedBufferHandle] = {}

    def _codec(self) -> Any:
        if self.codec is None:
            from ..codecs.native_adacode import NativeAdaCodeCodec

            self.codec = NativeAdaCodeCodec(selector=self.selector, block_shift=self.block_shift)
        return self.codec

    def _native_store(self) -> Any:
        if self._store is None:
            from ..codecs.native_runtime import NativeHostStore

            self._store = NativeHostStore(
                num_workers=max(1, self.codec_threads) if self.codec_threads > 0 else 1,
                selector=self.selector,
                block_shift=self.block_shift,
                nt_store_policy=self.nt_store_policy,
                nt_store_llc_bytes=self.nt_store_llc_bytes,
            )
        return self._store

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
                from .async_cuda_adacode import _CudaRuntimeBackend

                self._backend = _CudaRuntimeBackend()
        return self._backend

    def _ensure_staging_pool(self) -> PinnedStagingPool:
        if self._staging_pool is None:
            # Sync offload does not move raw buffers asynchronously during forward, so keep slab reuse unbounded.
            self._staging_pool = PinnedStagingPool(
                self._runtime(),
                pin_memory=self.pin_memory,
                budget_bytes=0,
            )
        return self._staging_pool

    def reset_measurements(self) -> None:
        """Clear counters after warmup.  Live host buffers must already be gone."""
        if self._live_pinned or self._live_compressed:
            raise RuntimeError("cannot reset while offloaded activations are still live")
        self.stats = OffloadStats()
        self.block_metadata.clear()
        self._step_pack_idx = 0

    def _note_host(self) -> None:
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

    def _refresh_parameter_ptrs(self) -> None:
        self._param_ptrs = set()
        for parameter in self.model.parameters():
            self._param_ptrs.add(int(parameter.untyped_storage().data_ptr()))
        for buffer in self.model.buffers():
            self._param_ptrs.add(int(buffer.untyped_storage().data_ptr()))

    def _cpu_copy(self, tensor: Any) -> Any:
        backend = self._runtime()
        torch = backend.torch

        source = tensor.detach().contiguous()
        if self.pin_memory:
            target = backend.empty_pinned(tuple(int(d) for d in source.shape), source.dtype, True)
            backend.copy_async(target, source)
            backend.stream_synchronize(backend.current_stream(tensor.device))
            return target
        return source.to(device="cpu")

    def _cpu_copy_pooled(self, tensor: Any) -> PinnedBufferHandle:
        backend = self._runtime()

        pool = self._ensure_staging_pool()
        source = tensor.detach().contiguous()
        raw_bytes = int(source.numel() * source.element_size())
        shape = tuple(int(dim) for dim in source.shape)
        handle = pool.acquire(shape, source.dtype, raw_bytes, wait_if_full=True)
        try:
            handle.tensor.copy_(source, non_blocking=bool(self.pin_memory))
            backend.stream_synchronize(backend.current_stream(tensor.device))
        except BaseException:
            pool.release(handle)
            raise
        return handle

    def _remember_block(self, block: Any, raw_bytes: int) -> None:
        if not self.record_metadata:
            return
        self.block_metadata.append(
            {
                "raw_bytes": raw_bytes,
                "compressed_bytes": block.compressed_bytes,
                "header_bytes": ADAC_HEADER_SIZE,
                "nbits": int(block.metadata.get("nbits", 0)),
                "raw_fallback": bool(block.raw_fallback),
                "num_exceptions": int(block.metadata.get("num_exceptions", 0)),
            }
        )

    def _pack(self, tensor: Any) -> tuple[str, Any]:
        backend = self._runtime()
        torch = backend.torch

        if not isinstance(tensor, torch.Tensor):
            return ("passthrough", tensor)
        if not backend.is_cuda_tensor(tensor):
            self.stats.skipped_non_cuda += 1
            return ("passthrough", tensor)
        ptr = int(tensor.untyped_storage().data_ptr())
        if ptr in self._param_ptrs:
            self.stats.skipped_parameters += 1
            return ("passthrough", tensor)

        raw_bytes = int(tensor.numel() * tensor.element_size())
        if self.mode == "resident":
            self.stats.resident_tensors += 1
            self.stats.resident_bytes += raw_bytes
            return ("passthrough", tensor)

        if self._live_pinned == 0 and self._live_compressed == 0:
            self._step_pack_idx = 0
        site_idx = self._step_pack_idx
        self._step_pack_idx += 1

        self.stats.packed_tensors += 1
        self.stats.raw_bytes += raw_bytes
        self.stats.gpu_to_cpu_bytes += raw_bytes
        d2h_start = time.perf_counter()
        cpu_handle = self._cpu_copy_pooled(tensor)
        self.stats.d2h_time_s += time.perf_counter() - d2h_start
        shape = tuple(int(dim) for dim in tensor.shape)
        numel = int(tensor.numel())

        if (
            self.mode == "adacode"
            and tensor.dtype == torch.bfloat16
            and numel >= self.min_elements
        ):
            pool = self._ensure_staging_pool()
            if self.use_native_store and self.codec is None:
                store = self._native_store()
                key_hash = hash((site_idx, shape)) & 0xFFFFFFFFFFFFFFFF
                self._live_pinned += raw_bytes
                self._note_host()
                try:
                    res = store.encode_sync(key_hash, cpu_handle.data_ptr(), numel)
                except BaseException:
                    pool.release(cpu_handle)
                    self._live_pinned -= raw_bytes
                    self._note_host()
                    raise
                pool.release(cpu_handle)
                self._live_pinned -= raw_bytes
                stored = int(res.stored_bytes)
                self._live_slots[res.slot_id] = stored
                self._live_compressed += stored
                self._note_host()
                header = ADAC_HEADER_SIZE
                self.stats.encode_time_s += res.encode_time_s
                self.stats.adacode_tensors += 1
                self.stats.compressed_bytes += stored
                self.stats.header_bytes += header
                self.stats.payload_bytes += stored - header
                self.stats.nbits_counts[res.nbits] = self.stats.nbits_counts.get(res.nbits, 0) + 1
                if res.raw_fallback:
                    self.stats.raw_fallback_tensors += 1
                if self.record_metadata:
                    self.block_metadata.append(
                        {
                            "raw_bytes": raw_bytes,
                            "compressed_bytes": stored,
                            "header_bytes": header,
                            "nbits": res.nbits,
                            "raw_fallback": res.raw_fallback,
                            "num_exceptions": res.num_exceptions,
                        }
                    )
                return ("adacode_slot", (res.slot_id, shape, tensor.device, stored, numel))

            self._live_pinned += raw_bytes
            self._note_host()
            codec = self._codec()
            encode_start = time.perf_counter()
            try:
                if hasattr(codec, "encode_from_ptr"):
                    block = codec.encode_from_ptr(cpu_handle.data_ptr(), numel)
                else:
                    block = codec.encode(_bf16_to_u16(cpu_handle.tensor))
            except BaseException:
                pool.release(cpu_handle)
                self._live_pinned -= raw_bytes
                self._note_host()
                raise
            self.stats.encode_time_s += time.perf_counter() - encode_start
            pool.release(cpu_handle)
            self._live_pinned -= raw_bytes
            stored = block.compressed_bytes
            self._live_compressed += stored
            self._note_host()
            header = ADAC_HEADER_SIZE
            self.stats.adacode_tensors += 1
            self.stats.compressed_bytes += stored
            self.stats.header_bytes += header
            self.stats.payload_bytes += stored - header
            nbits = int(block.metadata.get("nbits", 0))
            self.stats.nbits_counts[nbits] = self.stats.nbits_counts.get(nbits, 0) + 1
            if block.raw_fallback:
                self.stats.raw_fallback_tensors += 1
            self._remember_block(block, raw_bytes)
            return ("adacode", (block, shape, tensor.device, stored))

        self.stats.raw_tensors += 1
        self.stats.compressed_bytes += raw_bytes
        self.stats.payload_bytes += raw_bytes
        self._live_pinned += raw_bytes
        self._note_host()
        self._live_raw_handles[id(cpu_handle)] = cpu_handle
        return ("raw_handle", (cpu_handle, shape, tensor.device, raw_bytes))

    def _unpack(self, packed: tuple[str, Any]) -> Any:
        backend = self._runtime()
        torch = backend.torch

        kind, payload = packed
        if kind == "passthrough":
            return payload
        self.stats.unpacked_tensors += 1
        if kind == "raw_handle":
            cpu_handle, shape, device, raw_bytes = payload
            pool = self._ensure_staging_pool()
            h2d_start = time.perf_counter()
            result = backend.empty_device(shape, cpu_handle.tensor.dtype, device)
            backend.copy_async(result, cpu_handle.tensor.reshape(shape))
            backend.stream_synchronize(backend.current_stream(device))
            self.stats.h2d_time_s += time.perf_counter() - h2d_start
            self.stats.cpu_to_gpu_bytes += raw_bytes
            self._live_raw_handles.pop(id(cpu_handle), None)
            pool.release(cpu_handle)
            self._live_pinned -= raw_bytes
            self._note_host()
            return result
        if kind == "raw":
            cpu, shape, device, raw_bytes = payload
            h2d_start = time.perf_counter()
            result = backend.empty_device(shape, cpu.dtype, device)
            backend.copy_async(result, cpu.reshape(shape))
            backend.stream_synchronize(backend.current_stream(device))
            self.stats.h2d_time_s += time.perf_counter() - h2d_start
            self.stats.cpu_to_gpu_bytes += raw_bytes
            self._live_pinned -= raw_bytes
            self._note_host()
            return result
        if kind == "adacode_slot":
            slot_id, shape, device, stored, numel = payload
            pool = self._ensure_staging_pool()
            store = self._native_store()
            dst_handle = pool.acquire(shape, torch.bfloat16, int(numel * 2), wait_if_full=True)
            try:
                dec = store.decode_sync(slot_id, dst_handle.data_ptr(), numel, free_slot=True)
                self._live_slots.pop(slot_id, None)
                self.stats.decode_time_s += dec.decode_time_s
                h2d_start = time.perf_counter()
                result = backend.empty_device(shape, torch.bfloat16, device)
                backend.copy_async(result, dst_handle.tensor.reshape(shape))
                backend.stream_synchronize(backend.current_stream(device))
                self.stats.h2d_time_s += time.perf_counter() - h2d_start
            finally:
                pool.release(dst_handle)
            self.stats.cpu_to_gpu_bytes += int(numel * 2)
            self._live_compressed -= stored
            self._note_host()
            return result
        block, shape, device, stored = payload
        decode_start = time.perf_counter()
        values = self._codec().decode(block)
        self.stats.decode_time_s += time.perf_counter() - decode_start
        h2d_start = time.perf_counter()
        cpu_t = torch.frombuffer(bytearray(values.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16).reshape(shape)
        result = backend.empty_device(shape, torch.bfloat16, device)
        backend.copy_async(result, cpu_t)
        backend.stream_synchronize(backend.current_stream(device))
        self.stats.h2d_time_s += time.perf_counter() - h2d_start
        self.stats.cpu_to_gpu_bytes += int(len(values) * 2)
        self._live_compressed -= stored
        self._note_host()
        return result

    def __enter__(self) -> "CudaAdaCodeOffload":
        self._refresh_parameter_ptrs()
        try:
            backend = self._runtime()
        except ImportError as exc:  # pragma: no cover - exercised by CLI guard
            raise RuntimeError("PyTorch is required for CUDA AdaCode offload") from exc
        backend.require_cuda()
        self._ensure_staging_pool()
        if self.use_native_store and self.mode == "adacode" and self.codec is None:
            self._native_store()
        self._ctx = backend.saved_tensors_hooks(self._pack, self._unpack)
        self._ctx.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        try:
            if self._ctx is not None:
                self._ctx.__exit__(exc_type, exc, traceback)
                self._ctx = None
        finally:
            if self._live_raw_handles:
                for handle in list(self._live_raw_handles.values()):
                    nbytes = handle.byte_size
                    if self._staging_pool is not None:
                        self._staging_pool.release(handle)
                    self._live_pinned = max(0, self._live_pinned - nbytes)
                self._live_raw_handles.clear()
            if self._live_slots and self._store is not None:
                for slot_id, stored in list(self._live_slots.items()):
                    self._store.free_slot(slot_id)
                    self._live_compressed = max(0, self._live_compressed - stored)
                self._live_slots.clear()
            if self._store is not None:
                self._store.close()
                self._store = None
            if self._staging_pool is not None:
                self._staging_pool.clear()
                self._staging_pool = None
