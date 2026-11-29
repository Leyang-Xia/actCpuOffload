"""Optional PyTorch saved_tensors_hooks recorder for capturing real activation offload traces."""

from __future__ import annotations

from array import array
from pathlib import Path
import time
from typing import Any

from ..analysis.entropy import best_contiguous_range, exponent_histogram, shannon_entropy, zero_ratio
from .schema import ActivationRecord, LifecycleTrace, save_jsonl


class ActivationTraceRecorder:
    """Capture saved autograd activations via ``torch.autograd.graph.saved_tensors_hooks``."""

    def __init__(
        self,
        step: int = 0,
        microbatch_id: int = 0,
        rank: int = 0,
        numa_node: int = 0,
        sample_stride: int = 1,
    ) -> None:
        self.step = step
        self.microbatch_id = microbatch_id
        self.rank = rank
        self.numa_node = numa_node
        self.sample_stride = max(1, int(sample_stride))
        self.records: list[ActivationRecord] = []
        self._counter = 0
        self._start_ns = 0
        self._hook_ctx: Any = None
        self._active_by_id: dict[int, ActivationRecord] = {}

    def _elapsed_ms(self) -> float:
        return (time.perf_counter_ns() - self._start_ns) / 1e6

    def __enter__(self) -> ActivationTraceRecorder:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch is required to use ActivationTraceRecorder. Install with `uv sync --extra trace`."
            ) from exc

        self._start_ns = time.perf_counter_ns()

        def pack_hook(tensor: Any) -> tuple[int, Any]:
            idx = self._counter
            self._counter += 1
            now_ms = self._elapsed_ms()
            if idx % self.sample_stride == 0 and tensor.dtype == torch.bfloat16:
                raw_u16 = array("H")
                raw_bytes_data = tensor.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes()
                raw_u16.frombytes(raw_bytes_data)
                hist = exponent_histogram(raw_u16)
                ent = shannon_entropy(hist)
                _, r7 = best_contiguous_range(hist, width=7)
                zr = zero_ratio(raw_u16)
                nbytes = int(tensor.numel() * tensor.element_size())
                rec = ActivationRecord(
                    tensor_id=f"pt_s{self.step}_mb{self.microbatch_id}_{idx}",
                    step=self.step,
                    layer_idx=idx,
                    op_type="autograd_saved",
                    microbatch_id=self.microbatch_id,
                    rank=self.rank,
                    numa_node=self.numa_node,
                    shape=list(tensor.shape),
                    dtype=str(tensor.dtype),
                    raw_bytes=nbytes,
                    compressed_bytes=nbytes,
                    allocated_bytes=nbytes,
                    t_produce_ms=now_ms,
                    t_offload_ms=now_ms,
                    t_prefetch_ms=now_ms,
                    t_need_ms=now_ms,
                    t_free_ms=now_ms,
                    exp_entropy=ent,
                    range7_coverage=r7,
                    zero_ratio=zr,
                    codebook_version=1,
                )
                self._active_by_id[idx] = rec
                self.records.append(rec)
            return idx, tensor

        def unpack_hook(packed: tuple[int, Any]) -> Any:
            idx, tensor = packed
            now_ms = self._elapsed_ms()
            rec = self._active_by_id.pop(idx, None)
            if rec is not None:
                rec.t_need_ms = now_ms
                rec.t_free_ms = now_ms
                rec.t_prefetch_ms = max(rec.t_offload_ms, now_ms - 1.0)
            return tensor

        self._hook_ctx = torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)
        self._hook_ctx.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._hook_ctx is not None:
            self._hook_ctx.__exit__(exc_type, exc, tb)
            self._hook_ctx = None

    def to_trace(self) -> LifecycleTrace:
        return LifecycleTrace(
            metadata={"source": "pytorch_saved_tensors_hooks", "record_count": len(self.records)},
            records=list(self.records),
        )

    def save(self, path: str | Path) -> Path:
        return save_jsonl(self.to_trace(), path)
