"""CUDA saved-tensor offload backed by the lossless AdaCode codec.

The implementation intentionally keeps the CUDA integration in Python.  It is
useful as an experiment harness and as a correctness reference for a future
CUDA kernel: tensors are copied to host memory, encoded by the existing ADAC
v1 codec, and decoded on demand during backward.
"""

from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass
import sys
import time
from typing import Any

from ..codecs.adacode import AdaCodeCodec


@dataclass
class OffloadStats:
    """Counters and timings collected by :class:`CudaAdaCodeOffload`."""

    packed_tensors: int = 0
    unpacked_tensors: int = 0
    skipped_parameters: int = 0
    skipped_non_cuda: int = 0
    raw_tensors: int = 0
    adacode_tensors: int = 0
    raw_bytes: int = 0
    compressed_bytes: int = 0
    gpu_to_cpu_bytes: int = 0
    cpu_to_gpu_bytes: int = 0
    encode_time_s: float = 0.0
    decode_time_s: float = 0.0
    d2h_time_s: float = 0.0
    h2d_time_s: float = 0.0

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / self.compressed_bytes if self.compressed_bytes else 1.0

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["compression_ratio"] = self.compression_ratio
        return result


def _bf16_to_u16(tensor: Any) -> array:
    """Copy a CPU BF16 tensor into the codec's uint16 representation."""
    import torch

    values = array("H")
    values.frombytes(tensor.contiguous().view(torch.uint16).numpy().tobytes())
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

    ``mode='raw'`` is the baseline.  ``mode='adacode'`` uses the existing
    Python AdaCode implementation for BF16 tensors and stores other dtypes as
    raw pinned tensors.  Parameter storage is excluded so a GEMM weight is not
    mistaken for an activation.  The hook is synchronous by design, which
    makes measurements reproducible and provides a baseline for a later stream
    overlap implementation.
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
    ) -> None:
        if mode not in {"raw", "adacode"}:
            raise ValueError("mode must be 'raw' or 'adacode'")
        self.model = model
        self.mode = mode
        self.min_elements = max(1, int(min_elements))
        self.pin_memory = pin_memory
        self.codec = AdaCodeCodec(selector=selector, block_shift=block_shift)
        self.stats = OffloadStats()
        self._param_ptrs: set[int] = set()
        self._ctx: Any = None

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
        return source.cpu()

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

        self.stats.packed_tensors += 1
        raw_bytes = int(tensor.numel() * tensor.element_size())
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
            values = _bf16_to_u16(cpu)
            encode_start = time.perf_counter()
            block = self.codec.encode(values)
            self.stats.encode_time_s += time.perf_counter() - encode_start
            self.stats.adacode_tensors += 1
            self.stats.compressed_bytes += block.compressed_bytes
            return ("adacode", (block, shape, tensor.device))

        self.stats.raw_tensors += 1
        self.stats.compressed_bytes += raw_bytes
        return ("raw", (cpu, shape, tensor.device))

    def _unpack(self, packed: tuple[str, Any]) -> Any:
        import torch

        kind, payload = packed
        if kind == "passthrough":
            return payload
        self.stats.unpacked_tensors += 1
        if kind == "raw":
            cpu, shape, device = payload
            h2d_start = time.perf_counter()
            result = cpu.to(device=device, non_blocking=True).reshape(shape)
            torch.cuda.current_stream(device).synchronize()
            self.stats.h2d_time_s += time.perf_counter() - h2d_start
            self.stats.cpu_to_gpu_bytes += int(cpu.numel() * cpu.element_size())
            return result
        block, shape, device = payload
        decode_start = time.perf_counter()
        values = self.codec.decode(block)
        self.stats.decode_time_s += time.perf_counter() - decode_start
        h2d_start = time.perf_counter()
        result = _u16_to_bf16(values, shape, device=device)
        torch.cuda.current_stream(device).synchronize()
        self.stats.h2d_time_s += time.perf_counter() - h2d_start
        self.stats.cpu_to_gpu_bytes += int(len(values) * 2)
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
