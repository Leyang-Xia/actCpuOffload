"""Device-agnostic runtime backend helpers supporting Ascend NPU, NVIDIA CUDA, and CPU."""

from __future__ import annotations

import contextlib
import importlib
from pathlib import Path
import resource
import sys
import threading
import time
from typing import Any, Callable
import warnings

_PROC_STATUS_PATH = Path("/proc/self/status")
_VALID_BASE_DEVICES = frozenset({"auto", "npu", "cuda", "cpu"})


def _get_torch(torch_mod: Any = None) -> Any:
    if torch_mod is not None:
        return torch_mod
    try:
        import torch

        return torch
    except ImportError:
        return None


def _normalize_device_type_spec(device_type: str | None) -> str:
    if device_type is None:
        return "auto"
    raw = str(device_type).strip().lower()
    if not raw:
        return "auto"
    base = raw.split(":", 1)[0]
    if base not in _VALID_BASE_DEVICES:
        raise ValueError(
            f"Unsupported device_type {device_type!r}; expected 'auto', 'npu', 'cuda', or 'cpu'"
        )
    if base == "auto" and ":" in raw:
        raise ValueError(f"Unsupported device_type {device_type!r}")
    return base


def _is_cuda_available(torch_mod: Any = None) -> bool:
    tmod = _get_torch(torch_mod)
    if tmod is None:
        return False
    cuda_ns = getattr(tmod, "cuda", None)
    if cuda_ns is None:
        return False
    is_avail = getattr(cuda_ns, "is_available", None)
    if not callable(is_avail):
        return False
    try:
        return bool(is_avail())
    except Exception:
        return False


def is_npu_available(torch_mod: Any = None) -> bool:
    """Safely check whether ``torch_npu`` / ``torch.npu`` is available without raising."""
    tmod = _get_torch(torch_mod)
    if tmod is None:
        return False
    try:
        importlib.import_module("torch_npu")
    except Exception:
        pass
    npu_ns = getattr(tmod, "npu", None)
    if npu_ns is None:
        return False
    is_avail = getattr(npu_ns, "is_available", None)
    if not callable(is_avail):
        return False
    try:
        return bool(is_avail())
    except Exception:
        return False


def resolve_device_type(device_type: str = "auto", torch_mod: Any = None) -> str:
    """Resolve ``device_type`` (``'auto'`` -> ``'npu'`` > ``'cuda'`` > ``'cpu'``)."""
    base = _normalize_device_type_spec(device_type)
    if base != "auto":
        return base
    if is_npu_available(torch_mod):
        return "npu"
    if _is_cuda_available(torch_mod):
        return "cuda"
    return "cpu"


def resolve_cuda_preferred_device_type(
    device_type: str = "auto",
    *,
    model: Any = None,
    npu_probe: Callable[[], bool] | None = None,
    torch_mod: Any = None,
) -> str:
    """Resolve device type for CUDA-first offload classes, inspecting model params first."""
    base = _normalize_device_type_spec(device_type)
    if base != "auto":
        return base
    if model is not None:
        params_fn = getattr(model, "parameters", None)
        if callable(params_fn):
            try:
                for param in params_fn():
                    dev_type = getattr(getattr(param, "device", None), "type", None)
                    if dev_type in ("cuda", "npu"):
                        return str(dev_type)
            except Exception:
                pass
    if _is_cuda_available(torch_mod):
        return "cuda"
    probe = is_npu_available if npu_probe is None else npu_probe
    if probe():
        return "npu"
    return "cuda"


def _parse_proc_status_rss(text: str) -> tuple[int | None, int | None]:
    rss_bytes: int | None = None
    hwm_bytes: int | None = None
    unit_mult = {"kb": 1024, "kib": 1024, "mb": 1024 * 1024, "mib": 1024 * 1024, "b": 1}
    for line in text.splitlines():
        if line.startswith("VmRSS:") or line.startswith("VmHWM:"):
            key, _, rest = line.partition(":")
            parts = rest.strip().split()
            if not parts:
                continue
            try:
                value = int(parts[0])
            except ValueError:
                continue
            unit = parts[1].lower() if len(parts) > 1 else "kb"
            nbytes = max(0, value * unit_mult.get(unit, 1024))
            if key == "VmRSS":
                rss_bytes = nbytes
            else:
                hwm_bytes = nbytes
    return rss_bytes, hwm_bytes


def get_process_rss_bytes() -> dict[str, int]:
    """Return current and peak process RSS in bytes across Linux and macOS."""
    raw_maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rusage_bytes = raw_maxrss if sys.platform == "darwin" else raw_maxrss * 1024
    try:
        if _PROC_STATUS_PATH.is_file():
            text = _PROC_STATUS_PATH.read_text(encoding="utf-8", errors="replace")
            rss_b, hwm_b = _parse_proc_status_rss(text)
            if rss_b is not None or hwm_b is not None:
                resolved_rss = rss_b if rss_b is not None else max(0, rusage_bytes)
                resolved_hwm = hwm_b if hwm_b is not None else max(resolved_rss, rusage_bytes)
                return {"rss_bytes": int(resolved_rss), "hwm_bytes": int(resolved_hwm)}
    except OSError:
        pass
    safe_bytes = max(0, int(rusage_bytes))
    return {"rss_bytes": safe_bytes, "hwm_bytes": safe_bytes}


def _extract_device_type(device: Any, torch_mod: Any = None) -> str:
    if device is None:
        return resolve_device_type("auto", torch_mod=torch_mod)
    if isinstance(device, str):
        return resolve_device_type(device, torch_mod=torch_mod)
    dev_type = getattr(device, "type", None)
    if dev_type is not None:
        return resolve_device_type(str(dev_type), torch_mod=torch_mod)
    return resolve_device_type("auto", torch_mod=torch_mod)


def _query_mem_metric(ns: Any, attr: str, device: Any) -> int:
    fn = getattr(ns, attr, None)
    if not callable(fn):
        return 0
    try:
        if device is None or isinstance(device, str) and device in ("npu", "cuda"):
            return max(0, int(fn()))
        return max(0, int(fn(device)))
    except TypeError:
        try:
            return max(0, int(fn()))
        except Exception:
            return 0
    except Exception:
        return 0


def device_memory_stats(device: Any = None, torch_mod: Any = None) -> dict[str, int]:
    """Return device HBM memory counters for NPU, CUDA, or zeros for CPU."""
    zeros = {
        "allocated_bytes": 0,
        "max_allocated_bytes": 0,
        "reserved_bytes": 0,
        "max_reserved_bytes": 0,
    }
    tmod = _get_torch(torch_mod)
    if tmod is None:
        return zeros
    dev_type = _extract_device_type(device, torch_mod=tmod)
    if dev_type == "cpu":
        return zeros
    if dev_type == "npu":
        if not is_npu_available(tmod):
            return zeros
        ns = getattr(tmod, "npu", None)
    else:
        if not _is_cuda_available(tmod):
            return zeros
        ns = getattr(tmod, "cuda", None)
    if ns is None:
        return zeros
    return {
        "allocated_bytes": _query_mem_metric(ns, "memory_allocated", device),
        "max_allocated_bytes": _query_mem_metric(ns, "max_memory_allocated", device),
        "reserved_bytes": _query_mem_metric(ns, "memory_reserved", device),
        "max_reserved_bytes": _query_mem_metric(ns, "max_memory_reserved", device),
    }


class AscendNpuRuntimeBackend:
    """Thin wrapper around ``torch.npu`` primitives mirroring ``_CudaRuntimeBackend``."""

    default_device_type = "npu"

    def __init__(self, torch_mod: Any = None, *, allow_unpinned_fallback: bool = False) -> None:
        if torch_mod is None:
            import torch

            torch_mod = torch
            try:
                importlib.import_module("torch_npu")
            except Exception:
                pass
        self.torch = torch_mod
        self.allow_unpinned_fallback = bool(allow_unpinned_fallback)
        self.pin_fallback_count = 0

    def require_device(self) -> None:
        if not is_npu_available(self.torch):
            raise RuntimeError("Ascend NPU (torch_npu) is required")

    def require_cuda(self) -> None:
        self.require_device()

    def is_device_tensor(self, tensor: Any) -> bool:
        return isinstance(tensor, self.torch.Tensor) and tensor.device.type == "npu"

    def is_cuda_tensor(self, tensor: Any) -> bool:
        return self.is_device_tensor(tensor)

    def is_bf16(self, tensor: Any) -> bool:
        return tensor.dtype == self.torch.bfloat16

    def current_stream(self, device: Any) -> Any:
        return self.torch.npu.current_stream(device)

    def create_stream(self, device: Any) -> Any:
        return self.torch.npu.Stream(device=device)

    def create_event(self, enable_timing: bool = False) -> Any:
        return self.torch.npu.Event(enable_timing=bool(enable_timing))

    def device_context(self, device: Any) -> Any:
        return self.torch.npu.device(device)

    def stream_context(self, stream: Any) -> Any:
        return self.torch.npu.stream(stream)

    def empty_pinned(self, shape: tuple[int, ...], dtype: Any, pin_memory: bool) -> Any:
        if not pin_memory:
            return self.torch.empty(shape, dtype=dtype, device="cpu", pin_memory=False)
        try:
            return self.torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        except RuntimeError as exc:
            if self.allow_unpinned_fallback:
                self.pin_fallback_count += 1
                warnings.warn(
                    f"Ascend NPU pinned host allocation failed for shape={shape}, dtype={dtype} ({exc}); "
                    "falling back to unpinned CPU memory (DMA will block and pinned metrics are invalid).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return self.torch.empty(shape, dtype=dtype, device="cpu", pin_memory=False)
            raise RuntimeError(
                f"Ascend NPU pinned host allocation failed for shape={shape}, dtype={dtype}: {exc}. "
                "Verify torch.npu.set_device(...) was called, check 'ulimit -l' (memlock) and CANN host "
                "pinned limits, or construct AscendNpuRuntimeBackend(allow_unpinned_fallback=True) for "
                "functional debugging only."
            ) from exc

    def empty_device(self, shape: tuple[int, ...], dtype: Any, device: Any) -> Any:
        return self.torch.empty(shape, dtype=dtype, device=device)

    def copy_async(self, dst: Any, src: Any) -> None:
        dst.copy_(src, non_blocking=True)

    def record_stream(self, tensor: Any, stream: Any) -> None:
        tensor.record_stream(stream)

    def wait_stream(self, dst_stream: Any, src_stream: Any) -> None:
        dst_stream.wait_stream(src_stream)

    def wait_event(self, stream: Any, event: Any) -> None:
        if event is not None:
            stream.wait_event(event)

    def record_event(self, event: Any, stream: Any) -> None:
        event.record(stream)

    def event_query(self, event: Any) -> bool:
        if event is None:
            return True
        return bool(event.query())

    def event_synchronize(self, event: Any) -> None:
        if event is not None:
            event.synchronize()

    def host_synchronize_event(self, event: Any) -> None:
        """Explicit host-side synchronization before touching DMA host buffers."""
        if event is not None:
            event.synchronize()

    def event_elapsed_s(self, start_event: Any, end_event: Any) -> float:
        return max(0.0, float(start_event.elapsed_time(end_event)) / 1000.0)

    def stream_synchronize(self, stream: Any) -> None:
        if stream is not None:
            stream.synchronize()

    def saved_tensors_hooks(self, pack: Any, unpack: Any) -> Any:
        return self.torch.autograd.graph.saved_tensors_hooks(pack, unpack)


class _CpuEvent:
    """Host-clock event emulating CUDA/NPU events for CPU fallback execution."""

    def __init__(self, *, enable_timing: bool = False) -> None:
        self.enable_timing = bool(enable_timing)
        self.timestamp_s: float | None = None
        self._done = threading.Event()

    def record(self, stream: Any = None) -> None:
        del stream
        if self.enable_timing:
            self.timestamp_s = time.perf_counter()
        self._done.set()

    def query(self) -> bool:
        return self._done.is_set()

    def synchronize(self) -> None:
        self._done.set()

    def elapsed_time(self, end_event: "_CpuEvent") -> float:
        if self.timestamp_s is None or end_event.timestamp_s is None:
            return 0.0
        return max(0.0, (end_event.timestamp_s - self.timestamp_s) * 1000.0)


class _CpuStream:
    def __init__(self, name: str = "cpu-stream") -> None:
        self.name = name

    def wait_stream(self, src_stream: Any) -> None:
        del src_stream

    def wait_event(self, event: Any) -> None:
        if event is not None and hasattr(event, "synchronize"):
            event.synchronize()

    def synchronize(self) -> None:
        return None


class CpuRuntimeBackend:
    """CPU emulation backend implementing the same interface for non-NPU/non-CUDA testing."""

    default_device_type = "cpu"

    def __init__(self, torch_mod: Any = None) -> None:
        if torch_mod is None:
            import torch

            torch_mod = torch
        self.torch = torch_mod
        self._stream = _CpuStream("cpu-default")

    def require_device(self) -> None:
        return None

    def require_cuda(self) -> None:
        return None

    def is_device_tensor(self, tensor: Any) -> bool:
        return isinstance(tensor, self.torch.Tensor) and tensor.device.type == "cpu"

    def is_cuda_tensor(self, tensor: Any) -> bool:
        return self.is_device_tensor(tensor)

    def is_bf16(self, tensor: Any) -> bool:
        return tensor.dtype == self.torch.bfloat16

    def current_stream(self, device: Any) -> Any:
        del device
        return self._stream

    def create_stream(self, device: Any) -> Any:
        return _CpuStream(f"cpu-{device}")

    def create_event(self, enable_timing: bool = False) -> Any:
        return _CpuEvent(enable_timing=enable_timing)

    @contextlib.contextmanager
    def device_context(self, device: Any) -> Any:
        del device
        yield

    @contextlib.contextmanager
    def stream_context(self, stream: Any) -> Any:
        del stream
        yield

    def empty_pinned(self, shape: tuple[int, ...], dtype: Any, pin_memory: bool) -> Any:
        if pin_memory:
            try:
                return self.torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
            except RuntimeError:
                pass
        return self.torch.empty(shape, dtype=dtype, device="cpu")

    def empty_device(self, shape: tuple[int, ...], dtype: Any, device: Any) -> Any:
        del device
        return self.torch.empty(shape, dtype=dtype, device="cpu")

    def copy_async(self, dst: Any, src: Any) -> None:
        dst.copy_(src)

    def record_stream(self, tensor: Any, stream: Any) -> None:
        del tensor, stream

    def wait_stream(self, dst_stream: Any, src_stream: Any) -> None:
        del dst_stream, src_stream

    def wait_event(self, stream: Any, event: Any) -> None:
        if event is not None and hasattr(stream, "wait_event"):
            stream.wait_event(event)

    def record_event(self, event: Any, stream: Any) -> None:
        event.record(stream)

    def event_query(self, event: Any) -> bool:
        if event is None:
            return True
        return bool(event.query())

    def event_synchronize(self, event: Any) -> None:
        if event is not None:
            event.synchronize()

    def host_synchronize_event(self, event: Any) -> None:
        if event is not None:
            event.synchronize()

    def event_elapsed_s(self, start_event: Any, end_event: Any) -> float:
        return max(0.0, float(start_event.elapsed_time(end_event)) / 1000.0)

    def stream_synchronize(self, stream: Any) -> None:
        if stream is not None and hasattr(stream, "synchronize"):
            stream.synchronize()

    def saved_tensors_hooks(self, pack: Any, unpack: Any) -> Any:
        return self.torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def resolve_device_backend(device_type: str = "auto", torch_mod: Any = None) -> Any:
    """Resolve and instantiate the matching runtime backend for ``npu``, ``cuda``, or ``cpu``."""
    resolved = resolve_device_type(device_type, torch_mod=torch_mod)
    if resolved == "npu":
        return AscendNpuRuntimeBackend(torch_mod=torch_mod)
    if resolved == "cuda":
        from .async_cuda_adacode import _CudaRuntimeBackend

        return _CudaRuntimeBackend(torch_mod=torch_mod)
    return CpuRuntimeBackend(torch_mod=torch_mod)


__all__ = [
    "AscendNpuRuntimeBackend",
    "CpuRuntimeBackend",
    "device_memory_stats",
    "get_process_rss_bytes",
    "is_npu_available",
    "resolve_device_backend",
    "resolve_device_type",
]
