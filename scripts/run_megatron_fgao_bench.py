#!/usr/bin/env python3
"""Benchmark & validation harness mounting AdaCode onto Megatron-Core FGAO."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import types
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_cuda_adacode_offload import (  # noqa: E402
    BF16EmulatedLinear,
    _git_commit,
    _resolve_bf16_compute_mode,
    _resolve_nt_store_policy,
)

BENCH_MODES = ("resident", "fgao_raw", "fgao_adacode_strict", "fgao_adacode_deadline")


def build_simulated_fgao_module(torch_mod: Any, *, use_cuda: bool) -> Any:
    """Build an in-process Megatron-Core 0.20.1 FGAO lifecycle replica (CPU or CUDA)."""

    class _SimEvent:
        def __init__(self) -> None:
            self._ev = torch_mod.cuda.Event() if use_cuda else None
            self.completed = True

        def record(self, stream: Any) -> None:
            if self._ev is not None:
                self._ev.record(stream)
            else:
                self.completed = True

        def query(self) -> bool:
            if self._ev is not None:
                return bool(self._ev.query())
            return self.completed

        def synchronize(self) -> None:
            if self._ev is not None:
                self._ev.synchronize()
            else:
                self.completed = True

    class _SimStream:
        def wait_stream(self, other: Any) -> None:
            del other

        def wait_event(self, ev: Any) -> None:
            del ev

        def synchronize(self) -> None:
            return None

    class _StreamCtx:
        def __init__(self, stream: Any) -> None:
            self._ctx = torch_mod.cuda.stream(stream) if use_cuda else None

        def __enter__(self) -> "_StreamCtx":
            if self._ctx is not None:
                self._ctx.__enter__()
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            if self._ctx is not None:
                self._ctx.__exit__(exc_type, exc, tb)

    def _cur_stream() -> Any:
        return torch_mod.cuda.current_stream() if use_cuda else _SimStream()

    def _new_stream() -> Any:
        return torch_mod.cuda.Stream() if use_cuda else _SimStream()

    def _record_stream(tensor: Any, stream: Any) -> None:
        if use_cuda and hasattr(tensor, "record_stream"):
            tensor.record_stream(stream)

    class OffloadTensorPool:
        def __init__(self, device: str = "cpu", pin_memory: bool = True) -> None:
            self.device = torch_mod.device(device)
            self.pin_memory = bool(pin_memory and use_cuda)
            self._pools: dict[tuple[Any, Any], dict[str, Any]] = {}

        def allocate(self, shape: tuple[int, ...], dtype: Any = None) -> Any:
            if dtype is None:
                dtype = torch_mod.float32
            key = (tuple(shape), dtype)
            pool = self._pools.get(key)
            if pool is None:
                pool = {"free": deque(), "all": [], "allocated_count": 0}
                self._pools[key] = pool
            if pool["free"]:
                t = pool["free"].popleft()
            else:
                t = torch_mod.empty(
                    shape, dtype=dtype, device=self.device, pin_memory=self.pin_memory
                )
                pool["all"].append(t)
            pool["allocated_count"] += 1
            return t

        def free(self, tensor: Any) -> None:
            key = (tuple(tensor.shape), tensor.dtype)
            pool = self._pools.get(key)
            if pool is None or not any(tensor is t for t in pool["all"]):
                raise ValueError(f"Tensor does not belong to pool for {key}")
            pool["free"].append(tensor)
            pool["allocated_count"] -= 1

        def reset(self) -> None:
            for pool in self._pools.values():
                pool["free"].clear()
                pool["free"].extend(pool["all"])
                pool["allocated_count"] = 0

        def clear(self) -> None:
            for pool in self._pools.values():
                pool["free"].clear()
                pool["all"].clear()
            self._pools.clear()

    class OffloadTensorGroup:
        def __init__(self, name: str) -> None:
            self._name = name
            self._tensors: dict[Any, Any] = {}
            self._offload_event = torch_mod.cuda.Event() if use_cuda else _SimEvent()
            self._reload_event = torch_mod.cuda.Event() if use_cuda else _SimEvent()
            self.offload = True
            self.total_offload_bytes = 0
            self.total_tensor_count = 0
            self.duplicate_storage_tensor_count = 0
            self.duplicate_storage_bytes = 0
            self.use_cpu_pool = name not in ("expert_fc1", "moe_act", "fused_group_mlp")

        def push_tensor(self, tag: Any, tensor: Any) -> None:
            self._tensors[tag] = tensor

        def pop_tensor(self, tag: Any) -> Any:
            return self._tensors.pop(tag)

        def record_offload_event(self, stream: Any) -> None:
            self._offload_event.record(stream)

        def wait_offload_event(self, stream: Any) -> None:
            stream.wait_event(self._offload_event)

        def record_reload_event(self, stream: Any) -> None:
            self._reload_event.record(stream)

        def wait_reload_event(self, stream: Any) -> None:
            stream.wait_event(self._reload_event)

        def update_offload_info(self, tensor: Any) -> None:
            self.total_offload_bytes += int(tensor.numel()) * int(tensor.element_size())
            self.total_tensor_count += 1

        def set_duplicate_storage_info(self, count: int, dup_bytes: int) -> None:
            self.duplicate_storage_tensor_count = count
            self.duplicate_storage_bytes = dup_bytes

    class ChunkOffloadHandler:
        BASE_OFFLOAD_MIN_COVERAGE = 0.5

        def __init__(
            self,
            min_offloaded_tensor_size: int,
            cpu_tensor_pool: OffloadTensorPool,
            max_inflight_offloads: int | None = None,
        ) -> None:
            self.do_offload = True
            self.offload_groups: list[OffloadTensorGroup] = []
            self._offloaded_group_index = 0
            self._groups_to_offload: list[OffloadTensorGroup] = []
            self._groups_to_reload: list[OffloadTensorGroup] = []
            self._tensor_count_current_group = 0
            self._max_group_size = 0
            self._reloading_group: list[OffloadTensorGroup] = []
            self.d2h_stream = PipelineOffloadManager.get_instance().d2h_stream
            self.h2d_stream = PipelineOffloadManager.get_instance().h2d_stream
            self.min_offloaded_tensor_size = min_offloaded_tensor_size
            self.cpu_tensor_pool = cpu_tensor_pool
            self.is_warmup = True
            self._max_inflight_offloads = max_inflight_offloads
            self._offload_pending_by_name: dict[str, deque[Any]] = defaultdict(deque)
            self.vpp_rank = 0

        def offload(self, src_tensor: Any, pin_memory: bool = True, use_cpu_pool: bool = True) -> Any:
            view_meta = None
            if not src_tensor.is_contiguous():
                storage = src_tensor.untyped_storage()
                element_size = src_tensor.element_size()
                covered_bytes = src_tensor.numel() * element_size
                if (
                    storage.nbytes() % element_size == 0
                    and covered_bytes >= self.BASE_OFFLOAD_MIN_COVERAGE * storage.nbytes()
                ):
                    view_meta = (src_tensor.size(), src_tensor.stride(), src_tensor.storage_offset())
                    src_tensor = torch_mod.empty(
                        0, dtype=src_tensor.dtype, device=src_tensor.device
                    ).set_(storage)
                else:
                    src_tensor = src_tensor.contiguous()
            if use_cpu_pool:
                cpu_backup = self.cpu_tensor_pool.allocate(src_tensor.shape, dtype=src_tensor.dtype)
            else:
                cpu_backup = torch_mod.empty(
                    src_tensor.shape,
                    dtype=src_tensor.dtype,
                    device="cpu",
                    pin_memory=(pin_memory and use_cuda),
                )
            cpu_backup.copy_(src_tensor, non_blocking=(pin_memory and use_cuda))
            return (src_tensor.device, cpu_backup, use_cpu_pool, view_meta)

        def reload(self, state: Any, non_blocking: Any = None) -> Any:
            dev, cpu_backup, use_cpu_pool, view_meta = state
            if non_blocking is None:
                non_blocking = bool(use_cuda and cpu_backup.is_pinned())
            gpu_tensor = torch_mod.empty(
                cpu_backup.size(), dtype=cpu_backup.dtype, layout=cpu_backup.layout, device=dev
            )
            gpu_tensor.copy_(cpu_backup, non_blocking=non_blocking)
            if use_cpu_pool:
                self.cpu_tensor_pool.free(cpu_backup)
            if view_meta is not None:
                size, stride, offset = view_meta
                gpu_tensor = gpu_tensor.as_strided(size, stride, offset)
            return gpu_tensor

        def reset(self) -> None:
            self._offloaded_group_index = 0
            self._groups_to_offload = []
            self._groups_to_reload = []
            self._tensor_count_current_group = 0
            self._reloading_group = []
            self._offload_pending_by_name.clear()

        def find_group_with_name(
            self, groups: list[OffloadTensorGroup], name: str, start_index: int = 0
        ) -> OffloadTensorGroup | None:
            return next((g for g in groups[start_index:] if g._name == name), None)

        def is_empty_chunk(self, name: str | None = None) -> bool:
            if name is not None:
                return self.find_group_with_name(self.offload_groups, name) is None
            return self._max_group_size == 0

        def finish_all_groups(self, name: str | None = None) -> bool:
            if (
                len(self._groups_to_reload) == 0
                and len(self._groups_to_offload) == 0
                and self._offloaded_group_index > 0
            ):
                return True
            assert name is not None
            return (
                self.find_group_with_name(self.offload_groups, name, self._offloaded_group_index)
                is None
            )

        def find_next_group(self, name: str | None = None) -> OffloadTensorGroup | None:
            assert name is not None
            return self.find_group_with_name(self.offload_groups, name, self._offloaded_group_index)

        @staticmethod
        def _can_manage_tensor_for_offload(tensor: Any) -> bool:
            ok_dev = (tensor.device.type == "cuda") if use_cuda else (tensor.device.type == "cpu")
            return not isinstance(tensor, torch_mod.nn.Parameter) and ok_dev

        def tensor_push(self, tensor: Any) -> Any:
            if not self._can_manage_tensor_for_offload(tensor):
                return tensor
            tag = (self._offloaded_group_index, self._tensor_count_current_group)
            self._tensor_count_current_group += 1
            self.offload_groups[self._offloaded_group_index - 1].push_tensor(tag, tensor)
            return tag

        def tensor_pop(self, tensor_tag: Any) -> Any:
            if isinstance(tensor_tag, torch_mod.Tensor):
                return tensor_tag
            group_id, _idx = tensor_tag
            tensor = self.offload_groups[group_id - 1].pop_tensor(tensor_tag)
            if isinstance(tensor, tuple):
                tensor = self.reload(tensor)
            return tensor

        def tensor_need_offloading_checker(self, tensor: Any) -> bool:
            if not self._can_manage_tensor_for_offload(tensor):
                return False
            if tensor.numel() < self.min_offloaded_tensor_size:
                return False
            if getattr(tensor, "_TE_do_not_offload", False) or getattr(
                tensor, "_do_not_offload", False
            ):
                return False
            return True

        @staticmethod
        def _record_offload_transfer(tensor_on_device: Any, state: Any, storage_records: Any) -> None:
            _, cpu_backup, _, view_meta = state
            storage = tensor_on_device.untyped_storage()
            storage_key = (tensor_on_device.device, storage.data_ptr(), storage.nbytes())
            rec = storage_records[storage_key]
            rec["storage_bytes"] = storage.nbytes()
            rec["transfer_count"] += 1
            rec["full_storage_count"] += int(view_meta is not None)
            rec["transferred_bytes"] += int(cpu_backup.numel()) * int(cpu_backup.element_size())

        @staticmethod
        def _set_duplicate_storage_info(group: Any, storage_records: Any) -> None:
            dup_cnt = 0
            dup_bytes = 0
            for rec in storage_records.values():
                if rec["full_storage_count"] == 0:
                    continue
                extra = rec["transferred_bytes"] - rec["storage_bytes"]
                if extra > 0:
                    dup_cnt += rec["transfer_count"] - 1
                    dup_bytes += extra
            group.set_duplicate_storage_info(dup_cnt, dup_bytes)

        def get_max_deduplicated_groups(self) -> int:
            seen: list[str] = []
            for group in self.offload_groups:
                if group._name not in seen:
                    seen.append(group._name)
            return len(seen)

        def bulk_offload_group(self, group_to_offload: OffloadTensorGroup) -> None:
            with _StreamCtx(self.d2h_stream):
                storage_records = (
                    defaultdict(
                        lambda: {
                            "storage_bytes": 0,
                            "transfer_count": 0,
                            "full_storage_count": 0,
                            "transferred_bytes": 0,
                        }
                    )
                    if self.is_warmup
                    else None
                )
                for tensor_tag, tensor_on_device in list(group_to_offload._tensors.items()):
                    if self.tensor_need_offloading_checker(tensor_on_device):
                        state = self.offload(
                            tensor_on_device, use_cpu_pool=group_to_offload.use_cpu_pool
                        )
                        if self.is_warmup:
                            group_to_offload.update_offload_info(state[1])
                            self._record_offload_transfer(tensor_on_device, state, storage_records)
                        _record_stream(tensor_on_device, self.d2h_stream)
                        group_to_offload.push_tensor(tensor_tag, state)
                if self.is_warmup:
                    self._set_duplicate_storage_info(group_to_offload, storage_records)
                group_to_offload.record_offload_event(self.d2h_stream)

        def bulk_reload_group(self) -> None:
            group_to_reload = self._groups_to_reload[-1]
            with _StreamCtx(self.h2d_stream):
                group_to_reload.wait_offload_event(self.h2d_stream)
                for tensor_tag, state in list(group_to_reload._tensors.items()):
                    if isinstance(state, tuple):
                        recovered = self.reload(state)
                        group_to_reload.push_tensor(tensor_tag, recovered)
                group_to_reload.record_reload_event(self.h2d_stream)
            self._groups_to_reload.pop()
            self._reloading_group.append(group_to_reload)

        def pre_reload_last_layer(self) -> None:
            if len(self._groups_to_reload) > 0:
                self.bulk_reload_group()

        def should_bulk_offload(self, group: OffloadTensorGroup) -> bool:
            if self.is_warmup:
                return True
            if not group.offload:
                return False
            next_bwd = PipelineOffloadManager.get_instance().front_backward_chunk(group._name)
            if next_bwd is not None and next_bwd is self:
                if self.find_next_group(group._name) is None:
                    return False
            return True

        def bulk_offload(self, name: str, forced_released_tensors: list[Any]) -> None:
            group_to_offload = self.find_group_with_name(self._groups_to_offload, name)
            assert group_to_offload is not None
            if self.should_bulk_offload(group_to_offload):
                self._groups_to_reload.append(group_to_offload)
                self.bulk_offload_group(group_to_offload)
                if forced_released_tensors:
                    cur_stream = _cur_stream()
                    for release_tensor in forced_released_tensors:
                        if self.tensor_need_offloading_checker(release_tensor):
                            _record_stream(release_tensor, cur_stream)
                            release_tensor.untyped_storage().resize_(0)
            self._groups_to_offload.remove(group_to_offload)

        def on_group_commit_forward(self, name: str, forced_released_tensors: list[Any]) -> None:
            if not self.do_offload:
                return
            self.d2h_stream.wait_stream(_cur_stream())
            self.bulk_offload(name, forced_released_tensors)

        def bulk_reload(self) -> None:
            if len(self._groups_to_reload) > 0:
                self.bulk_reload_group()
            else:
                next_bwd = PipelineOffloadManager.get_instance().front_backward_chunk()
                if (
                    next_bwd is not None
                    and next_bwd._offloaded_group_index == next_bwd._max_group_size
                ):
                    next_bwd.pre_reload_last_layer()

        def on_group_commit_backward(self, name: str) -> None:
            if not self.do_offload:
                return
            mgr = PipelineOffloadManager.get_instance()
            if mgr.cur_backward_chunk() is not self:
                mgr.pop_backward_chunk(name)
            assert mgr.cur_backward_chunk() is self
            for reloading_group in list(self._reloading_group):
                if reloading_group._name == name:
                    reloading_group.wait_reload_event(_cur_stream())
                    self._reloading_group.remove(reloading_group)
                    break

        def on_group_start_forward(self, name: str) -> None:
            if not self.do_offload:
                return
            self._offloaded_group_index += 1
            if self.is_warmup:
                self.offload_groups.append(OffloadTensorGroup(name))
                self._max_group_size = max(self._max_group_size, self._offloaded_group_index)
            else:
                for group in self.offload_groups[self._offloaded_group_index - 1 :]:
                    if group._name == name:
                        break
                    self._offloaded_group_index += 1
            self._tensor_count_current_group = 0
            self._groups_to_offload.append(self.offload_groups[self._offloaded_group_index - 1])

        def on_group_start_backward(self) -> None:
            if not self.do_offload:
                return
            self.h2d_stream.wait_stream(_cur_stream())
            self.bulk_reload()

    class PipelineOffloadManager:
        OFFLOAD_MGR = None

        @classmethod
        def get_instance(cls) -> "PipelineOffloadManager":
            if cls.OFFLOAD_MGR is None:
                cls.OFFLOAD_MGR = PipelineOffloadManager()
            return cls.OFFLOAD_MGR

        @classmethod
        def reset_instance(cls) -> None:
            cls.OFFLOAD_MGR = None
            cls.OFFLOAD_MGR = PipelineOffloadManager()

        def __init__(self) -> None:
            self._queue: deque[ChunkOffloadHandler] = deque()
            self._stages: list[list[ChunkOffloadHandler]] | None = None
            self._vpp = 1
            self._d2h_stream = _new_stream()
            self._h2d_stream = _new_stream()
            self._cpu_tensor_pool = OffloadTensorPool(device="cpu", pin_memory=use_cuda)
            self._is_warmup = True
            self._cached_chunks_forward: list[ChunkOffloadHandler] = []
            self._cached_chunks_backward: list[ChunkOffloadHandler] = []
            self._cached_chunks_index_backward = 0
            self._cached_chunks_index_forward = 0
            self.do_offload = True
            self._offload_margin = 0
            self._pp_rank = 0
            self._delta_offload_bytes_across_pp_ranks = 0
            self._activation_offload_fraction = 1.0
            self._offload_summary_bytes: dict[str, int] = {}
            self._offload_summary_total_bytes = 0
            self.inside_context = False
            self.reset()
            self._saved_tensors_hooks = torch_mod.autograd.graph.saved_tensors_hooks(
                self.on_save_for_backward, self.on_get_saved_tensor
            )

        @property
        def d2h_stream(self) -> Any:
            return self._d2h_stream

        @property
        def h2d_stream(self) -> Any:
            return self._h2d_stream

        @property
        def cpu_tensor_pool(self) -> OffloadTensorPool:
            return self._cpu_tensor_pool

        @property
        def offload_summary_bytes(self) -> dict[str, int]:
            return self._offload_summary_bytes

        @property
        def offload_summary_total_bytes(self) -> int:
            return self._offload_summary_total_bytes

        def reset(self, process_group: Any = None) -> None:
            del process_group
            self._inside_context = False
            self._cur_forward_chunk = None
            self._cur_backward_chunk = None
            self._cpu_tensor_pool.reset()
            if self._is_warmup and len(self._cached_chunks_forward) > 0:
                self.post_warmup_callback()
            self._cached_chunks_index_backward = 0
            self._cached_chunks_index_forward = 0
            for chunk in self._cached_chunks_forward:
                chunk.reset()

        def flush(self) -> None:
            if self._stages is not None and len(self._stages[0]) == len(self._stages[-1]):
                self._stages[-1] = []
                for chunks in reversed(self._stages):
                    for chunk in chunks:
                        self.push(chunk)
                for i in range(self._vpp):
                    self._stages[i] = []

        def post_warmup_callback(self, process_group: Any = None) -> None:
            del process_group
            self._is_warmup = False
            for chunk in self._cached_chunks_forward:
                chunk.is_warmup = False
                self._offload_margin = max(self._offload_margin, chunk.get_max_deduplicated_groups())
            last_group = {}
            for chunk in reversed(self._cached_chunks_backward):
                for group in chunk.offload_groups:
                    last_group[group._name] = group
            for _name, group in last_group.items():
                if self._offload_margin > 0:
                    group.offload = False
                    self._offload_margin -= 1
                else:
                    break
            total_offload_bytes: dict[str, int] = {}
            for chunk in self._cached_chunks_forward:
                for group in chunk.offload_groups:
                    if group.offload:
                        total_offload_bytes[group._name] = (
                            total_offload_bytes.get(group._name, 0) + group.total_offload_bytes
                        )
                if chunk is self._cached_chunks_backward[0]:
                    break
            self._offload_summary_bytes = dict(total_offload_bytes)
            self._offload_summary_total_bytes = int(sum(total_offload_bytes.values()))

        def push(self, handler: ChunkOffloadHandler) -> None:
            self._queue.append(handler)
            if self._is_warmup:
                self._cached_chunks_backward.append(handler)

        def pop_backward_chunk(self, name: str | None = None) -> None:
            self._cur_backward_chunk = None
            for handler in self._cached_chunks_backward[self._cached_chunks_index_backward :]:
                self._cached_chunks_index_backward += 1
                if not handler.is_empty_chunk(name):
                    self._cur_backward_chunk = handler
                    break
            assert self._cur_backward_chunk is not None

        def front_backward_chunk(self, name: str | None = None) -> ChunkOffloadHandler | None:
            for handler in self._cached_chunks_backward[self._cached_chunks_index_backward :]:
                if not handler.is_empty_chunk(name):
                    return handler
            return None

        def init_model_chunk_offload_handler(
            self,
            pp_rank: int,
            vp_size: int | None,
            vp_stage: int | None,
            min_offloaded_tensor_size: int = 1024 * 1024,
            delta_offload_bytes_across_pp_ranks: int = 0,
            activation_offload_fraction: float = 1.0,
            max_inflight_offloads: int | None = None,
        ) -> None:
            if not self._is_warmup:
                return
            vp = 1 if vp_size is None else vp_size
            if self._stages is None:
                self._vpp = vp
                self._stages = [[] for _ in range(vp)]
            self._delta_offload_bytes_across_pp_ranks = delta_offload_bytes_across_pp_ranks
            self._pp_rank = pp_rank
            self._activation_offload_fraction = activation_offload_fraction
            cur_vpp = 0 if vp_stage is None else vp_stage
            if cur_vpp == self._vpp - 1:
                self.flush()
            cur_chunk = ChunkOffloadHandler(
                min_offloaded_tensor_size,
                self._cpu_tensor_pool,
                max_inflight_offloads=max_inflight_offloads,
            )
            self._stages[cur_vpp].append(cur_chunk)
            if cur_vpp == self._vpp - 1:
                self.push(cur_chunk)
                self.flush()
            self._cur_forward_chunk = cur_chunk
            cur_chunk.vpp_rank = cur_vpp
            self._cached_chunks_forward.append(cur_chunk)

        def pop_forward_chunk(self, name: str | None = None) -> ChunkOffloadHandler | None:
            if not self.do_offload:
                return self._cur_forward_chunk
            while not self._is_warmup and (
                self._cur_forward_chunk is None or self._cur_forward_chunk.finish_all_groups(name)
            ):
                if self._cached_chunks_index_forward >= len(self._cached_chunks_forward):
                    self._cur_forward_chunk = None
                    break
                self._cur_forward_chunk = self._cached_chunks_forward[self._cached_chunks_index_forward]
                self._cached_chunks_index_forward += 1
            return self._cur_forward_chunk

        def cur_forward_chunk(self) -> ChunkOffloadHandler | None:
            return self._cur_forward_chunk

        def cur_backward_chunk(self) -> ChunkOffloadHandler | None:
            return self._cur_backward_chunk

        def mark_not_offload(self, tensor: Any) -> None:
            if tensor is not None:
                tensor._do_not_offload = True

        def __enter__(self) -> None:
            if self._cur_forward_chunk is None or not self._cur_forward_chunk.do_offload:
                return
            self.inside_context = True
            self._saved_tensors_hooks.__enter__()

        def __exit__(self, *args: Any) -> None:
            del args
            if self._cur_forward_chunk is None or not self._cur_forward_chunk.do_offload:
                return
            self.inside_context = False
            self._saved_tensors_hooks.__exit__()

        def on_save_for_backward(self, tensor: Any) -> Any:
            assert self.inside_context
            return self._cur_forward_chunk.tensor_push(tensor)

        def on_get_saved_tensor(self, saved_state: Any) -> Any:
            return self._cur_backward_chunk.tensor_pop(saved_state)

    class FineGrainedOffloadingGroupCommitFunction(torch_mod.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            tensor: Any,
            cur_forward_chunk: ChunkOffloadHandler,
            name: str,
            forced_released_tensors: list[Any],
            delay_offload: bool,
        ) -> Any:
            del delay_offload
            cur_forward_chunk.on_group_commit_forward(name, forced_released_tensors)
            ctx.cpu_offload_handler = cur_forward_chunk
            ctx.name = name
            return tensor

        @staticmethod
        def backward(ctx: Any, *grad_output: Any) -> Any:
            ctx.cpu_offload_handler.on_group_commit_backward(ctx.name)
            return grad_output + (None, None, None, None)

    class FineGrainedOffloadingGroupStartFunction(torch_mod.autograd.Function):
        @staticmethod
        def forward(ctx: Any, tensor: Any, cpu_offload_handler: ChunkOffloadHandler, name: str) -> Any:
            ctx.cpu_offload_handler = cpu_offload_handler
            cpu_offload_handler.on_group_start_forward(name)
            return tensor

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> Any:
            ctx.cpu_offload_handler.on_group_start_backward()
            return grad_output, None, None

    def fine_grained_offloading_group_start(tensor: Any, name: str | None = None) -> Any:
        chunk = PipelineOffloadManager.get_instance().pop_forward_chunk(name=name)
        if chunk is None:
            return tensor
        return FineGrainedOffloadingGroupStartFunction.apply(tensor, chunk, name)

    def fine_grained_offloading_group_offload(
        tensor: Any,
        name: str,
        forced_released_tensors: list[Any] | None = None,
        delay_offload: bool = False,
    ) -> Any:
        if forced_released_tensors is None:
            forced_released_tensors = []
        chunk = PipelineOffloadManager.get_instance().cur_forward_chunk()
        if chunk is None:
            return tensor
        return FineGrainedOffloadingGroupCommitFunction.apply(
            tensor, chunk, name, forced_released_tensors, delay_offload
        )

    mod = types.ModuleType("simulated_megatron_fgao")
    mod.OffloadTensorPool = OffloadTensorPool  # type: ignore[attr-defined]
    mod.OffloadTensorGroup = OffloadTensorGroup  # type: ignore[attr-defined]
    mod.ChunkOffloadHandler = ChunkOffloadHandler  # type: ignore[attr-defined]
    mod.PipelineOffloadManager = PipelineOffloadManager  # type: ignore[attr-defined]
    mod.fine_grained_offloading_group_start = fine_grained_offloading_group_start  # type: ignore[attr-defined]
    mod.fine_grained_offloading_group_offload = fine_grained_offloading_group_offload  # type: ignore[attr-defined]
    return mod


class _CpuSimBackendForFGAO:
    """CPU-compatible backend matching MegatronFGAOAdaCodeAdapter protocol."""

    def __init__(self, torch_mod: Any) -> None:
        self.torch = torch_mod

    def require_cuda(self) -> None:
        return None

    def is_bf16(self, tensor: Any) -> bool:
        return tensor.dtype == self.torch.bfloat16

    def current_stream(self, device: Any) -> Any:
        del device
        return None

    def create_event(self) -> Any:
        return type("_SimEv", (), {"query": lambda s: True, "synchronize": lambda s: None})()

    def empty_pinned(self, shape: tuple[int, ...], dtype: Any, pin_memory: bool) -> Any:
        del pin_memory
        return self.torch.empty(shape, dtype=dtype, device="cpu")

    def empty_device(self, shape: tuple[int, ...], dtype: Any, device: Any) -> Any:
        return self.torch.empty(shape, dtype=dtype, device=device)

    def copy_async(self, dst: Any, src: Any) -> None:
        dst.copy_(src)

    def record_stream(self, tensor: Any, stream: Any) -> None:
        del tensor, stream

    def wait_event(self, stream: Any, event: Any) -> None:
        del stream, event

    def record_event(self, event: Any, stream: Any) -> None:
        del event, stream

    def event_query(self, event: Any) -> bool:
        if event is None:
            return True
        return bool(event.query())

    def event_synchronize(self, event: Any) -> None:
        if event is not None:
            event.synchronize()

    def stream_synchronize(self, stream: Any) -> None:
        del stream


def _init_megatron_distributed(torch_mod: Any) -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29519")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    if not torch_mod.distributed.is_initialized():
        torch_mod.distributed.init_process_group(backend="nccl", rank=0, world_size=1)
    from megatron.core import parallel_state

    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
        )


def _build_fgao_model(
    torch_mod: Any,
    fgao_mod: Any,
    *,
    vocab_size: int,
    hidden_size: int,
    layers: int,
    emulate_bf16_linear: bool,
    include_moe_group: bool,
    device: Any,
) -> Any:
    nn = torch_mod.nn
    linear_cls = BF16EmulatedLinear if emulate_bf16_linear else nn.Linear

    class Block(nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self.idx = idx
            self.attn_norm = nn.LayerNorm(hidden_size)
            self.qkv = linear_cls(hidden_size, hidden_size * 3, bias=False)
            self.attn_proj = linear_cls(hidden_size * 3, hidden_size, bias=False)
            self.mlp_norm = nn.LayerNorm(hidden_size)
            self.up = linear_cls(hidden_size, hidden_size * 4, bias=False)
            self.down = linear_cls(hidden_size * 4, hidden_size, bias=False)
            if include_moe_group:
                self.expert_up = linear_cls(hidden_size, hidden_size * 2, bias=False)
                self.expert_down = linear_cls(hidden_size * 2, hidden_size, bias=False)
            else:
                self.expert_up = None
                self.expert_down = None

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_size)
            self.blocks = nn.ModuleList([Block(i) for i in range(layers)])
            self.head = linear_cls(hidden_size, vocab_size, bias=False)

        def forward(
            self,
            input_ids: Any,
            labels: Any,
            *,
            offload: bool,
            step_idx: int,
        ) -> Any:
            mgr = fgao_mod.PipelineOffloadManager.get_instance()
            grp_start = fgao_mod.fine_grained_offloading_group_start
            grp_offload = fgao_mod.fine_grained_offloading_group_offload

            def run_group(name: str, fn: Any, x: Any) -> Any:
                if not offload:
                    return fn(x)
                x = grp_start(x, name)
                with mgr:
                    x = fn(x)
                return grp_offload(x, name)

            hidden = self.embed(input_ids)
            for block in self.blocks:
                hidden = run_group("attn_norm", block.attn_norm, hidden)
                hidden = run_group(
                    "qkv_linear", lambda x, b=block: b.attn_proj(b.qkv(x)), hidden
                )
                hidden = run_group(
                    "mlp_norm",
                    lambda x, b=block: x + b.down(torch_mod.nn.functional.silu(b.up(b.mlp_norm(x)))),
                    hidden,
                )
                if include_moe_group and block.expert_up is not None and block.expert_down is not None:
                    # Varying token count per step simulates dynamic MoE routing shapes (use_cpu_pool=False).
                    flat_tokens = hidden.shape[0] * hidden.shape[1]
                    factors = (0.5, 0.75, 1.0)
                    keep_tokens = max(1, int(flat_tokens * factors[step_idx % len(factors)]))

                    def moe_fn(x: Any, b: Any = block, k: int = keep_tokens) -> Any:
                        flat = x.reshape(-1, x.shape[-1])
                        routed = flat[:k]
                        acted = torch_mod.nn.functional.silu(b.expert_up(routed))
                        expert_out = b.expert_down(acted)
                        if k < flat.shape[0]:
                            out = torch_mod.cat([flat[:k] + expert_out, flat[k:]], dim=0)
                        else:
                            out = flat + expert_out
                        return out.reshape(x.shape)

                    hidden = run_group("expert_fc1", moe_fn, hidden)
            logits = self.head(hidden)
            return torch_mod.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1)
            )

    return Model().to(device=device, dtype=torch_mod.bfloat16)


def _measure_raw_pool_bytes(mgr: Any) -> int:
    pool = getattr(mgr, "cpu_tensor_pool", None)
    if pool is None:
        return 0
    total = 0
    for bucket in getattr(pool, "_pools", {}).values():
        for tensor in bucket.get("all", ()):
            total += int(tensor.numel()) * int(tensor.element_size())
    return total


class _RawOffloadPeakObserver:
    """Measure live and unpooled pinned offload residency for native ``fgao_raw`` runs."""

    def __init__(self, fgao_mod: Any) -> None:
        self.fgao_mod = fgao_mod
        self._lock = threading.Lock()
        self._orig_offload: Any = None
        self._orig_reload: Any = None
        self.live_unpooled_bytes = 0
        self.peak_unpooled_bytes = 0
        self.live_total_bytes = 0
        self.peak_live_total_bytes = 0

    def __enter__(self) -> "_RawOffloadPeakObserver":
        ChunkHandler = self.fgao_mod.ChunkOffloadHandler
        self._orig_offload = ChunkHandler.offload
        self._orig_reload = ChunkHandler.reload
        orig_offload = self._orig_offload
        orig_reload = self._orig_reload
        observer = self

        def wrapped_offload(
            handler_self: Any,
            src_tensor: Any,
            pin_memory: bool = True,
            use_cpu_pool: bool = True,
        ) -> Any:
            state = orig_offload(
                handler_self,
                src_tensor,
                pin_memory=pin_memory,
                use_cpu_pool=use_cpu_pool,
            )
            if isinstance(state, tuple) and len(state) >= 3 and hasattr(state[1], "numel"):
                nbytes = int(state[1].numel()) * int(state[1].element_size())
                used_pool = bool(state[2])
                with observer._lock:
                    observer.live_total_bytes += nbytes
                    if observer.live_total_bytes > observer.peak_live_total_bytes:
                        observer.peak_live_total_bytes = observer.live_total_bytes
                    if not used_pool:
                        observer.live_unpooled_bytes += nbytes
                        if observer.live_unpooled_bytes > observer.peak_unpooled_bytes:
                            observer.peak_unpooled_bytes = observer.live_unpooled_bytes
            return state

        def wrapped_reload(
            handler_self: Any,
            state: Any,
            non_blocking: Any = None,
        ) -> Any:
            nbytes = 0
            used_pool = True
            if isinstance(state, tuple) and len(state) >= 3 and hasattr(state[1], "numel"):
                nbytes = int(state[1].numel()) * int(state[1].element_size())
                used_pool = bool(state[2])
            try:
                return orig_reload(handler_self, state, non_blocking=non_blocking)
            finally:
                if nbytes > 0:
                    with observer._lock:
                        observer.live_total_bytes = max(0, observer.live_total_bytes - nbytes)
                        if not used_pool:
                            observer.live_unpooled_bytes = max(
                                0, observer.live_unpooled_bytes - nbytes
                            )

        ChunkHandler.offload = wrapped_offload
        ChunkHandler.reload = wrapped_reload
        return self

    def __exit__(self, *args: Any) -> None:
        del args
        ChunkHandler = self.fgao_mod.ChunkOffloadHandler
        if self._orig_offload is not None:
            ChunkHandler.offload = self._orig_offload
            self._orig_offload = None
        if self._orig_reload is not None:
            ChunkHandler.reload = self._orig_reload
            self._orig_reload = None

    def on_step_reset(self) -> None:
        with self._lock:
            self.live_unpooled_bytes = 0
            self.live_total_bytes = 0

    def reset_peaks(self) -> None:
        with self._lock:
            self.peak_unpooled_bytes = self.live_unpooled_bytes
            self.peak_live_total_bytes = self.live_total_bytes


def run_fgao_mode(
    args: argparse.Namespace,
    mode: str,
    *,
    device: Any,
    use_cuda: bool,
    emulate_bf16_linear: bool,
) -> dict[str, Any]:
    import torch
    from act_cpu_offload.offload.megatron_fgao import (
        MegatronFGAOAdaCodeAdapter,
        ensure_nvte_cpu_offload_v1,
        install_te_cpu_offload_stub,
        resolve_megatron_fgao_module,
    )

    if args.backend == "megatron":
        ensure_nvte_cpu_offload_v1()
        install_te_cpu_offload_stub()
        _init_megatron_distributed(torch)
        fgao_mod = resolve_megatron_fgao_module()
        fgao_mod.PipelineOffloadManager.reset_instance()
    else:
        fgao_mod = build_simulated_fgao_module(torch, use_cuda=use_cuda)

    if use_cuda:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    else:
        torch.manual_seed(args.seed)

    model = _build_fgao_model(
        torch,
        fgao_mod,
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        layers=args.layers,
        emulate_bf16_linear=emulate_bf16_linear,
        include_moe_group=bool(args.include_moe_group),
        device=device,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)
    num_mbs = max(1, int(args.microbatches))
    warmup_mbs = (
        int(args.warmup_microbatches)
        if int(args.warmup_microbatches) > 0
        else (min(num_mbs, max(1, num_mbs // 2)) if num_mbs > 1 else 1)
    )
    micro_inputs = [
        torch.randint(args.vocab_size, (args.batch_size, args.seq_len), device=device)
        for _ in range(num_mbs)
    ]
    micro_labels = [
        torch.randint(args.vocab_size, (args.batch_size, args.seq_len), device=device)
        for _ in range(num_mbs)
    ]

    offload = mode != "resident"
    adapter: MegatronFGAOAdaCodeAdapter | None = None
    if mode in ("fgao_adacode_strict", "fgao_adacode_deadline"):
        adapter_mode = "adacode_strict" if mode == "fgao_adacode_strict" else "adacode_deadline"
        nt_store_policy = _resolve_nt_store_policy(args)
        nt_store_llc_bytes = int(max(0.0, float(args.nt_store_llc_mib)) * 1024 * 1024)
        slack_s = float(args.slack_ms) / 1000.0 if float(args.slack_ms) > 0 else None
        adapter = MegatronFGAOAdaCodeAdapter(
            mode=adapter_mode,
            selector=args.selector,
            min_elements=max(1, int(args.min_offloaded_tensor_size)),
            pin_memory=use_cuda and (not args.no_pin_memory),
            prefetch_depth=args.prefetch_depth,
            codec_threads=args.codec_threads,
            staging_budget_bytes=int(max(0.0, args.staging_budget_mib) * 1024 * 1024),
            raw_quota_bytes=int(max(0.0, args.raw_quota_mib) * 1024 * 1024),
            max_inflight_h2d_fraction=float(getattr(args, "max_inflight_h2d_fraction", 0.35)),
            slack_s=slack_s,
            dedup_storage=not args.no_dedup,
            nt_store_policy=nt_store_policy,
            nt_store_llc_bytes=nt_store_llc_bytes,
            fgao_module=fgao_mod,
            _backend=None if use_cuda else _CpuSimBackendForFGAO(torch),
        )

    mgr = fgao_mod.PipelineOffloadManager.get_instance()
    raw_observer = _RawOffloadPeakObserver(fgao_mod) if mode == "fgao_raw" else None
    step_losses: list[float] = []
    step_times: list[float] = []
    stats_snapshot: dict[str, Any] = {}
    raw_pool_bytes = 0
    raw_unpooled_peak_bytes = 0
    raw_live_peak_bytes = 0
    offload_summary_total_bytes = 0

    try:
        if adapter is not None:
            adapter.__enter__()
        if raw_observer is not None:
            raw_observer.__enter__()
        for step in range(args.warmup + args.steps):
            optimizer.zero_grad(set_to_none=True)
            if step == args.warmup:
                if use_cuda:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                if adapter is not None:
                    adapter.reset_measurements()
                if raw_observer is not None:
                    raw_observer.reset_peaks()

            if use_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            mb_losses: dict[int, Any] = {}
            total_loss = 0.0

            def run_fwd(mb_idx: int) -> None:
                nonlocal total_loss
                if offload:
                    mgr.init_model_chunk_offload_handler(
                        0, 1, None, args.min_offloaded_tensor_size, 0, 1.0
                    )
                loss = model(
                    micro_inputs[mb_idx],
                    micro_labels[mb_idx],
                    offload=offload,
                    step_idx=step,
                ) / float(num_mbs)
                mb_losses[mb_idx] = loss
                total_loss += float(loss.detach().float().cpu())

            def run_bwd(mb_idx: int) -> None:
                loss_node = mb_losses.pop(mb_idx)
                loss_node.backward()

            if num_mbs == 1:
                run_fwd(0)
                run_bwd(0)
            else:
                for mb in range(warmup_mbs):
                    run_fwd(mb)
                for fwd_mb in range(warmup_mbs, num_mbs):
                    run_bwd(fwd_mb - warmup_mbs)
                    run_fwd(fwd_mb)
                for bwd_mb in range(num_mbs - warmup_mbs, num_mbs):
                    run_bwd(bwd_mb)

            optimizer.step()
            if use_cuda:
                torch.cuda.synchronize(device)
            if offload:
                mgr.reset()
            if raw_observer is not None:
                raw_observer.on_step_reset()
            elapsed = time.perf_counter() - t0
            if step >= args.warmup:
                step_losses.append(total_loss)
                step_times.append(elapsed)

        if offload:
            offload_summary_total_bytes = int(mgr.offload_summary_total_bytes)
            raw_pool_bytes = _measure_raw_pool_bytes(mgr)
        if raw_observer is not None:
            raw_unpooled_peak_bytes = int(raw_observer.peak_unpooled_bytes)
            raw_live_peak_bytes = int(raw_observer.peak_live_total_bytes)
        if adapter is not None:
            stats_snapshot = adapter.stats()
    finally:
        if raw_observer is not None:
            raw_observer.__exit__(None, None, None)
        if adapter is not None:
            adapter.__exit__(None, None, None)

    gpu_peak = int(torch.cuda.max_memory_allocated(device)) if use_cuda else 0
    if mode == "resident":
        host_peak_bytes = 0
        pinned_peak_bytes = 0
        compression_ratio = 1.0
    elif mode == "fgao_raw":
        host_peak_bytes = max(
            raw_pool_bytes + raw_unpooled_peak_bytes,
            raw_live_peak_bytes,
            offload_summary_total_bytes,
        )
        pinned_peak_bytes = host_peak_bytes
        compression_ratio = 1.0
    else:
        host_peak_bytes = int(stats_snapshot.get("peak_host_bytes", 0))
        pinned_peak_bytes = int(stats_snapshot.get("peak_pinned_bytes", 0))
        compression_ratio = float(stats_snapshot.get("compression_ratio", 1.0))

    return {
        "mode": mode,
        "loss": step_losses[-1],
        "mean_step_s": statistics.fmean(step_times),
        "p50_step_s": statistics.median(step_times),
        "gpu_peak_bytes": gpu_peak,
        "host_peak_bytes": host_peak_bytes,
        "pinned_peak_bytes": pinned_peak_bytes,
        "compression_ratio": compression_ratio,
        "megatron_offload_summary_bytes": offload_summary_total_bytes,
        "megatron_raw_pool_bytes": raw_pool_bytes,
        "megatron_raw_unpooled_peak_bytes": raw_unpooled_peak_bytes,
        "megatron_raw_live_peak_bytes": raw_live_peak_bytes,
        "stats": stats_snapshot,
    }


def _resolve_modes(arg: str) -> list[str]:
    if arg == "all":
        return list(BENCH_MODES)
    modes = [m.strip() for m in arg.split(",") if m.strip()]
    for m in modes:
        if m not in BENCH_MODES:
            raise ValueError(f"Unsupported mode {m!r}; expected one of {BENCH_MODES}")
    return modes


def _run_isolated_modes(modes: list[str], json_out: Path | None) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    raw_argv = sys.argv[1:]
    filtered: list[str] = []
    skip_next = False
    for tok in raw_argv:
        if skip_next:
            skip_next = False
            continue
        if tok in ("--mode", "--json-out"):
            skip_next = True
            continue
        if tok.startswith("--mode=") or tok.startswith("--json-out="):
            continue
        if tok == "--isolate-subprocesses":
            continue
        filtered.append(tok)

    with tempfile.TemporaryDirectory(prefix="fgao_bench_") as tmpdir:
        for mode in modes:
            sub_json = Path(tmpdir) / f"{mode}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                *filtered,
                "--mode",
                mode,
                "--json-out",
                str(sub_json),
            ]
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONPATH"] = f"{SRC}{os.pathsep}{ROOT}" + (
                f"{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
            )
            subprocess.run(cmd, check=True, env=env)
            sub_payload = json.loads(sub_json.read_text(encoding="utf-8"))
            cases.extend(sub_payload["cases"])
    del json_out
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="all")
    parser.add_argument("--backend", choices=("megatron", "simulated"), default="megatron")
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--hidden-size", type=int, default=1536)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--min-offloaded-tensor-size", type=int, default=1048576)
    parser.add_argument("--include-moe-group", action="store_true")
    parser.add_argument("--microbatches", type=int, default=1)
    parser.add_argument("--warmup-microbatches", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--selector", default="contiguous_opt")
    parser.add_argument("--codec-threads", type=int, default=0)
    parser.add_argument("--prefetch-depth", type=int, default=6)
    parser.add_argument("--staging-budget-mib", type=float, default=1536.0)
    parser.add_argument("--raw-quota-mib", type=float, default=256.0)
    parser.add_argument("--max-inflight-h2d-fraction", type=float, default=0.35)
    parser.add_argument("--slack-ms", type=float, default=0.0)
    parser.add_argument(
        "--nt-store-policy",
        choices=("auto", "off", "on"),
        default="auto",
        help="Adaptive NT-store policy ('auto' switches on when working set exceeds LLC and workers > 2).",
    )
    parser.add_argument(
        "--nt-store-llc-mib",
        type=float,
        default=0.0,
        help="Override detected host LLC size (MiB) for nt-store-policy=auto (0 = auto-detect).",
    )
    parser.add_argument("--use-nt-stores", action="store_true")
    parser.add_argument("--no-nt-stores", action="store_true")
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--bf16-fallback", choices=("auto", "native", "emulated"), default="auto")
    parser.add_argument("--isolate-subprocesses", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    import torch

    use_cuda = torch.cuda.is_available()
    if args.backend == "megatron" and not use_cuda:
        raise RuntimeError("CUDA is required for --backend megatron")

    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        emulate_bf16_linear, bf16_mode = _resolve_bf16_compute_mode(torch, device, args.bf16_fallback)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        emulate_bf16_linear = True
        bf16_mode = "emulated_cpu"
        gpu_name = "cpu_simulated"

    modes = _resolve_modes(args.mode)
    if args.isolate_subprocesses and len(modes) > 1:
        cases = _run_isolated_modes(modes, args.json_out)
    else:
        cases = [
            run_fgao_mode(
                args,
                mode,
                device=device,
                use_cuda=use_cuda,
                emulate_bf16_linear=emulate_bf16_linear,
            )
            for mode in modes
        ]

    resident_loss = next(
        (c["loss"] for c in cases if c["mode"] == "resident"),
        cases[0]["loss"],
    )
    nt_store_policy = _resolve_nt_store_policy(args)
    print(
        f"Megatron FGAO Bench (backend={args.backend}, device={gpu_name}, "
        f"L={args.layers}, M={args.microbatches}, bf16={bf16_mode}, nt={nt_store_policy})"
    )
    print(
        f"{'mode':22s} {'step_ms':>9s} {'gpu_mib':>9s} {'host_mib':>9s} "
        f"{'pin_mib':>9s} {'ratio':>7s} {'hit%':>7s} {'dedup':>7s} {'loss_delta':>12s}"
    )
    for case in cases:
        delta = abs(case["loss"] - resident_loss)
        case["loss_delta_vs_resident"] = delta
        gpu_mib = case["gpu_peak_bytes"] / (1024 * 1024)
        host_mib = case["host_peak_bytes"] / (1024 * 1024)
        pin_mib = case["pinned_peak_bytes"] / (1024 * 1024)
        case_stats = case.get("stats", {})
        hit_pct = float(case_stats.get("prefetch_hit_rate", 0.0)) * 100.0
        dedup_hits = int(case_stats.get("dedup_hits", 0))
        print(
            f"{case['mode']:22s} {case['mean_step_s'] * 1000:9.2f} {gpu_mib:9.2f} "
            f"{host_mib:9.2f} {pin_mib:9.2f} {case['compression_ratio']:7.3f} "
            f"{hit_pct:6.1f}% {dedup_hits:7d} {delta:12.6g}"
        )

    payload = {
        "experiment": "megatron_fgao_adacode",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "backend": args.backend,
        "device": gpu_name,
        "bf16_compute_mode": bf16_mode,
        "config": {
            "layers": args.layers,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "hidden_size": args.hidden_size,
            "vocab_size": args.vocab_size,
            "min_offloaded_tensor_size": args.min_offloaded_tensor_size,
            "include_moe_group": bool(args.include_moe_group),
            "microbatches": args.microbatches,
            "warmup_microbatches": args.warmup_microbatches,
            "warmup": args.warmup,
            "steps": args.steps,
            "codec_threads": args.codec_threads,
            "prefetch_depth": args.prefetch_depth,
            "staging_budget_mib": args.staging_budget_mib,
            "raw_quota_mib": args.raw_quota_mib,
            "max_inflight_h2d_fraction": args.max_inflight_h2d_fraction,
            "slack_ms": args.slack_ms,
            "nt_store_policy": nt_store_policy,
            "nt_store_llc_mib": args.nt_store_llc_mib,
            "use_nt_stores": nt_store_policy == "on",
        },
        "cases": cases,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if any(c["mode"] == "resident" for c in cases):
        for case in cases:
            if case["loss_delta_vs_resident"] != 0.0:
                print(f"FAIL: {case['mode']} diverged from resident loss")
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
