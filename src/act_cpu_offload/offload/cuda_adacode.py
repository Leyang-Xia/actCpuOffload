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

MODES = ("resident", "raw", "adacode")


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
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.model = model
        self.mode = mode
        self.selector = selector
        self.block_shift = block_shift
        self.min_elements = max(1, int(min_elements))
        self.pin_memory = pin_memory
        self.record_metadata = record_metadata
        self.codec: Any = None
        self.stats = OffloadStats()
        self.block_metadata: list[dict[str, Any]] = []
        self._param_ptrs: set[int] = set()
        self._ctx: Any = None
        self._live_pinned = 0
        self._live_compressed = 0

    def _codec(self) -> Any:
        if self.codec is None:
            from ..codecs.native_adacode import NativeAdaCodeCodec

            self.codec = NativeAdaCodeCodec(selector=self.selector, block_shift=self.block_shift)
        return self.codec

    def reset_measurements(self) -> None:
        """Clear counters after warmup.  Live host buffers must already be gone."""
        if self._live_pinned or self._live_compressed:
            raise RuntimeError("cannot reset while offloaded activations are still live")
        self.stats = OffloadStats()
        self.block_metadata.clear()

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
        import torch

        source = tensor.detach().contiguous()
        if self.pin_memory:
            target = torch.empty_like(source, device="cpu", pin_memory=True)
            target.copy_(source, non_blocking=True)
            torch.cuda.current_stream(tensor.device).synchronize()
            return target
        return source.to(device="cpu")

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
        import torch

        if not isinstance(tensor, torch.Tensor):
            return ("passthrough", tensor)
        if tensor.device.type != "cuda":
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

        self.stats.packed_tensors += 1
        self.stats.raw_bytes += raw_bytes
        self.stats.gpu_to_cpu_bytes += raw_bytes
        d2h_start = time.perf_counter()
        cpu = self._cpu_copy(tensor)
        self.stats.d2h_time_s += time.perf_counter() - d2h_start
        shape = tuple(int(dim) for dim in tensor.shape)

        if (
            self.mode == "adacode"
            and tensor.dtype == torch.bfloat16
            and tensor.numel() >= self.min_elements
        ):
            self._live_pinned += raw_bytes
            self._note_host()
            values = _bf16_to_u16(cpu)
            encode_start = time.perf_counter()
            block = self._codec().encode(values)
            self.stats.encode_time_s += time.perf_counter() - encode_start
            del cpu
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
        return ("raw", (cpu, shape, tensor.device, raw_bytes))

    def _unpack(self, packed: tuple[str, Any]) -> Any:
        import torch

        kind, payload = packed
        if kind == "passthrough":
            return payload
        self.stats.unpacked_tensors += 1
        if kind == "raw":
            cpu, shape, device, raw_bytes = payload
            h2d_start = time.perf_counter()
            result = cpu.to(device=device, non_blocking=True).reshape(shape)
            torch.cuda.current_stream(device).synchronize()
            self.stats.h2d_time_s += time.perf_counter() - h2d_start
            self.stats.cpu_to_gpu_bytes += raw_bytes
            self._live_pinned -= raw_bytes
            self._note_host()
            return result
        block, shape, device, stored = payload
        decode_start = time.perf_counter()
        values = self._codec().decode(block)
        self.stats.decode_time_s += time.perf_counter() - decode_start
        h2d_start = time.perf_counter()
        result = _u16_to_bf16(values, shape, device=device)
        torch.cuda.current_stream(device).synchronize()
        self.stats.h2d_time_s += time.perf_counter() - h2d_start
        self.stats.cpu_to_gpu_bytes += int(len(values) * 2)
        self._live_compressed -= stored
        self._note_host()
        return result

    def __enter__(self) -> "CudaAdaCodeOffload":
        self._refresh_parameter_ptrs()
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - exercised by CLI guard
            raise RuntimeError("PyTorch is required for CUDA AdaCode offload") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for CudaAdaCodeOffload")
        self._ctx = torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)
        self._ctx.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._ctx is not None:
            self._ctx.__exit__(exc_type, exc, traceback)
            self._ctx = None
