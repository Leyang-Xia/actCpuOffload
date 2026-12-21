#!/usr/bin/env python3
"""Standalone Ascend 910B / CUDA / CPU SwapCore + AdaCode gate & A/B benchmark.

Runs up to three suites:
  - Suite A: 6-case SwapCore lossless roundtrip & lifecycle boundary gate.
  - Suite B: Synthetic N-layer x (seq_len, hidden_size) BF16 SwapCore A/B benchmark
             comparing baseline_ondemand, adacode_ondemand, baseline_slab2g,
             adacode_slab2g, and (optionally) adacode_native_arena.
  - Suite C: (when --run-offload-modes is set on npu/cuda) 5-mode offload via
             CudaAdaCodeOffload / AsyncCudaAdaCodeOffload with device_type.

All imports of ``torch`` and ``act_cpu_offload.ascend`` / ``device_backend`` are
performed lazily inside execution helpers so ``--help``, CLI parsing, and pure
summary helpers work in any environment.
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import gc
import inspect
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

BYTES_PER_MIB = float(1024 * 1024)
DEFAULT_OPERATORS = ("rmsnorm", "qkv_proj", "mlp_up", "swiglu", "residual_add")


def bytes_to_mib(num_bytes: int | float) -> float:
    return float(num_bytes) / BYTES_PER_MIB


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (float(pct) / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def summarize_step_timings(all_step_times_s: list[float], warmup: int) -> dict[str, Any]:
    """Split step timings into first-step (cold) vs steady-state statistics."""
    if not all_step_times_s:
        return {
            "first_step_time_s": 0.0,
            "steady_step_times_s": [],
            "steady_step_time_mean_s": 0.0,
            "steady_step_time_p50_s": 0.0,
            "steady_step_time_p95_s": 0.0,
            "all_step_times_s": [],
        }
    first_step = float(all_step_times_s[0])
    if warmup > 0 and len(all_step_times_s) > warmup:
        steady = [float(x) for x in all_step_times_s[warmup:]]
    elif len(all_step_times_s) > 1:
        steady = [float(x) for x in all_step_times_s[1:]]
    else:
        steady = [first_step]
    mean_steady = sum(steady) / len(steady)
    return {
        "first_step_time_s": first_step,
        "steady_step_times_s": steady,
        "steady_step_time_mean_s": mean_steady,
        "steady_step_time_p50_s": percentile(steady, 50.0),
        "steady_step_time_p95_s": percentile(steady, 95.0),
        "all_step_times_s": [float(x) for x in all_step_times_s],
    }


def build_suite_b_configs(storage_mode: str, codec_threads: int) -> list[dict[str, Any]]:
    """Build the ordered Suite B A/B benchmark matrix."""
    if storage_mode not in ("cpu_bytes", "native_arena", "both"):
        raise ValueError(f"Unsupported storage_mode: {storage_mode!r}")
    configs: list[dict[str, Any]] = [
        {
            "name": "baseline_ondemand",
            "slab_size_mb": None,
            "codec_enabled": False,
            "storage_mode": "cpu_bytes",
            "codec_threads": int(codec_threads),
        }
    ]
    if storage_mode in ("cpu_bytes", "both"):
        configs.append(
            {
                "name": "adacode_ondemand",
                "slab_size_mb": None,
                "codec_enabled": True,
                "storage_mode": "cpu_bytes",
                "codec_threads": int(codec_threads),
            }
        )
    configs.append(
        {
            "name": "baseline_slab2g",
            "slab_size_mb": 2048,
            "codec_enabled": False,
            "storage_mode": "cpu_bytes",
            "codec_threads": int(codec_threads),
        }
    )
    if storage_mode in ("cpu_bytes", "both"):
        configs.append(
            {
                "name": "adacode_slab2g",
                "slab_size_mb": 2048,
                "codec_enabled": True,
                "storage_mode": "cpu_bytes",
                "codec_threads": int(codec_threads),
            }
        )
    if storage_mode in ("native_arena", "both"):
        configs.append(
            {
                "name": "adacode_native_arena",
                "slab_size_mb": None,
                "codec_enabled": True,
                "storage_mode": "native_arena",
                "codec_threads": int(codec_threads),
                "arena_chunk_bytes": 16 * 1024 * 1024,
                "nt_store_policy": "auto",
            }
        )
    return configs


def compute_ab_comparison(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute pairwise baseline vs AdaCode A/B deltas for Suite B cases."""
    by_name = {c["name"]: c for c in cases}
    comparisons: dict[str, Any] = {}

    def _compare_pair(base_key: str, comp_key: str) -> dict[str, Any] | None:
        if base_key not in by_name or comp_key not in by_name:
            return None
        base = by_name[base_key]
        comp = by_name[comp_key]
        base_host = float(base["host_total_peak_bytes"])
        comp_host = float(comp["host_total_peak_bytes"])
        base_pinned = float(base["pinned_peak_bytes"])
        comp_pinned = float(comp["pinned_peak_bytes"])
        base_steady = float(base["timing"]["steady_step_time_mean_s"])
        comp_steady = float(comp["timing"]["steady_step_time_mean_s"])
        base_first = float(base["timing"]["first_step_time_s"])
        comp_first = float(comp["timing"]["first_step_time_s"])

        host_saved_bytes = base_host - comp_host
        host_saved_pct = (host_saved_bytes / base_host * 100.0) if base_host > 0 else 0.0
        pinned_saved_bytes = base_pinned - comp_pinned
        steady_overhead_pct = ((comp_steady / base_steady) - 1.0) * 100.0 if base_steady > 0 else 0.0
        first_overhead_pct = ((comp_first / base_first) - 1.0) * 100.0 if base_first > 0 else 0.0
        return {
            "baseline": base_key,
            "compressed": comp_key,
            "host_total_saved_bytes": int(host_saved_bytes),
            "host_total_saved_mib": bytes_to_mib(host_saved_bytes),
            "host_total_saved_pct": host_saved_pct,
            "pinned_peak_saved_bytes": int(pinned_saved_bytes),
            "pinned_peak_saved_mib": bytes_to_mib(pinned_saved_bytes),
            "effective_compression_ratio": float(comp["effective_compression_ratio"]),
            "effective_compression_rate_pct": float(
                comp.get(
                    "effective_compression_rate_pct",
                    (1.0 - 1.0 / float(comp["effective_compression_ratio"])) * 100.0
                    if float(comp["effective_compression_ratio"]) > 0
                    else 0.0,
                )
            ),
            "first_step_overhead_pct": first_overhead_pct,
            "steady_step_overhead_pct": steady_overhead_pct,
            "bit_exact": bool(comp["bit_exact"]),
            "max_abs_diff": float(comp["max_abs_diff"]),
        }

    pairs = (
        ("ondemand_ab", "baseline_ondemand", "adacode_ondemand"),
        ("slab2g_ab", "baseline_slab2g", "adacode_slab2g"),
        ("native_arena_vs_ondemand", "baseline_ondemand", "adacode_native_arena"),
    )
    for label, b_key, c_key in pairs:
        delta = _compare_pair(b_key, c_key)
        if delta is not None:
            comparisons[label] = delta
    return comparisons


class _CpuFakeEvent:
    def __init__(self, completed: bool = False) -> None:
        self.completed = completed
        self.done = threading.Event()
        if completed:
            self.done.set()

    def complete(self) -> None:
        self.completed = True
        self.done.set()


class _CpuFakeStream:
    def __init__(self, name: str = "cpu-stream") -> None:
        self.name = name


class _CpuSimulatedBackend:
    """CPU fallback backend mirroring AscendNpuRuntimeBackend for `--device cpu`."""

    default_device_type = "cpu"

    def __init__(self, torch_mod: Any) -> None:
        self.torch = torch_mod
        self.compute_stream = _CpuFakeStream("cpu-compute")
        self._stream_idx = 0

    def require_device(self) -> None:
        return None

    def require_cuda(self) -> None:
        return None

    def is_device_tensor(self, tensor: Any) -> bool:
        return isinstance(tensor, self.torch.Tensor)

    def is_cuda_tensor(self, tensor: Any) -> bool:
        return isinstance(tensor, self.torch.Tensor)

    def is_bf16(self, tensor: Any) -> bool:
        return tensor.dtype == self.torch.bfloat16

    def current_stream(self, device: Any) -> _CpuFakeStream:
        del device
        return self.compute_stream

    def create_stream(self, device: Any) -> _CpuFakeStream:
        del device
        self._stream_idx += 1
        return _CpuFakeStream(f"cpu-stream-{self._stream_idx}")

    def create_event(self, *, enable_timing: bool = False) -> _CpuFakeEvent:
        del enable_timing
        return _CpuFakeEvent(completed=False)

    @contextlib.contextmanager
    def device_context(self, device: Any) -> Any:
        del device
        yield

    @contextlib.contextmanager
    def stream_context(self, stream: Any) -> Any:
        del stream
        yield

    def empty_pinned(self, shape: tuple[int, ...], dtype: Any, pin_memory: bool = False) -> Any:
        del pin_memory
        return self.torch.empty(shape, dtype=dtype, device="cpu")

    def empty_device(self, shape: tuple[int, ...], dtype: Any, device: Any) -> Any:
        return self.torch.empty(shape, dtype=dtype, device=device)

    def copy_async(self, dst: Any, src: Any) -> None:
        dst.copy_(src)

    def record_stream(self, tensor: Any, stream: Any) -> None:
        del tensor, stream

    def wait_stream(self, dst_stream: Any, src_stream: Any) -> None:
        del dst_stream, src_stream

    def wait_event(self, stream: Any, event: Any) -> None:
        del stream
        if isinstance(event, _CpuFakeEvent):
            event.complete()

    def record_event(self, event: Any, stream: Any) -> None:
        del stream
        if isinstance(event, _CpuFakeEvent):
            event.complete()

    def event_query(self, event: Any) -> bool:
        if isinstance(event, _CpuFakeEvent):
            return bool(event.completed)
        return True

    def event_synchronize(self, event: Any) -> None:
        if isinstance(event, _CpuFakeEvent):
            event.complete()

    def host_synchronize_event(self, event: Any) -> None:
        if isinstance(event, _CpuFakeEvent):
            event.complete()

    def event_elapsed_s(self, start_event: Any, end_event: Any) -> float:
        del start_event, end_event
        return 0.0

    def stream_synchronize(self, stream: Any) -> None:
        del stream

    def saved_tensors_hooks(self, pack: Any, unpack: Any) -> Any:
        return self.torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def _get_backend_and_device(device_arg: str) -> tuple[str, Any, Any, Any]:
    import torch
    from act_cpu_offload.offload.device_backend import (
        resolve_device_backend,
        resolve_device_type,
    )

    device_type = resolve_device_type(device_arg, torch)
    device = torch.device(f"{device_type}:0" if device_type in ("npu", "cuda") else "cpu")

    if device_type == "cpu":
        try:
            backend = resolve_device_backend("cpu", torch)
            if isinstance(backend, type):
                backend = backend()
            if backend is None:
                backend = _CpuSimulatedBackend(torch)
        except Exception:
            backend = _CpuSimulatedBackend(torch)
    else:
        backend = resolve_device_backend(device_type, torch)
        if isinstance(backend, type):
            backend = backend()

    return device_type, device, backend, torch


def _make_bf16_tensor_from_u16(
    torch_mod: Any,
    u16_values: Any,
    shape: tuple[int, ...],
    device: Any,
) -> Any:
    raw = u16_values.tobytes()
    cpu_u16 = torch_mod.frombuffer(bytearray(raw), dtype=torch_mod.uint16).clone()
    return cpu_u16.view(torch_mod.bfloat16).reshape(shape).to(device=device)


def _tensors_bit_equal(torch_mod: Any, a: Any, b: Any) -> tuple[bool, float]:
    a_cpu = a.detach().to("cpu")
    b_cpu = b.detach().to("cpu")
    shape_ok = tuple(a_cpu.shape) == tuple(b_cpu.shape)
    stride_ok = tuple(a_cpu.stride()) == tuple(b_cpu.stride())
    # Compare underlying logical elements via contiguous view for bit-exact uint16 check
    a_u16 = a_cpu.contiguous().view(torch_mod.uint16)
    b_u16 = b_cpu.contiguous().view(torch_mod.uint16)
    bits_ok = bool(torch_mod.equal(a_u16, b_u16))
    if not shape_ok:
        max_abs_diff = float("inf")
    elif a_cpu.numel() == 0 or bits_ok:
        max_abs_diff = 0.0
    else:
        diff_t = (a_cpu.contiguous().float() - b_cpu.contiguous().float()).abs()
        diff_t = diff_t.masked_fill(a_u16 == b_u16, 0.0)
        max_abs_diff = float(diff_t.max().item())
    return (shape_ok and stride_ok and bits_ok), max_abs_diff


def _extract_metric(mapping: dict[str, Any], *paths: tuple[str, ...], default: Any = 0) -> Any:
    for path in paths:
        cur: Any = mapping
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return default


def _build_codec_metrics_summary(codec_stats: dict[str, Any]) -> dict[str, Any]:
    compressed = int(_extract_metric(codec_stats, ("outcomes", "compressed"), ("compressed",), default=0))
    fb_unsup = int(
        _extract_metric(codec_stats, ("outcomes", "fallback_unsupported"), ("fallback_unsupported",), default=0)
    )
    fb_insuff = int(
        _extract_metric(
            codec_stats, ("outcomes", "fallback_insufficient_saving"), ("fallback_insufficient_saving",), default=0
        )
    )
    fb_err = int(_extract_metric(codec_stats, ("outcomes", "fallback_error"), ("fallback_error",), default=0))
    raw_bytes = int(
        _extract_metric(
            codec_stats,
            ("bytes", "compressed_raw_bytes"),
            ("bytes", "raw_window_bytes"),
            ("bytes", "raw_bytes"),
            ("raw_bytes",),
            default=0,
        )
    )
    attempted_raw_bytes = int(
        _extract_metric(
            codec_stats,
            ("bytes", "attempted_raw_bytes"),
            ("raw_bytes",),
            default=raw_bytes,
        )
    )
    alloc_bytes = int(
        _extract_metric(codec_stats, ("bytes", "allocated_bytes"), ("allocated_bytes",), default=0)
    )
    meta_bytes = int(
        _extract_metric(codec_stats, ("bytes", "metadata_bytes"), ("metadata_bytes",), default=0)
    )
    stored_total = alloc_bytes + meta_bytes
    eff_cr = (raw_bytes / stored_total) if (raw_bytes > 0 and stored_total > 0) else 1.0
    eff_rate_pct = (1.0 - stored_total / raw_bytes) * 100.0 if raw_bytes > 0 else 0.0
    return {
        "outcomes": {
            "compressed": compressed,
            "fallback_unsupported": fb_unsup,
            "fallback_insufficient_saving": fb_insuff,
            "fallback_error": fb_err,
        },
        "raw_bytes": raw_bytes,
        "attempted_raw_bytes": attempted_raw_bytes,
        "allocated_bytes": alloc_bytes,
        "metadata_bytes": meta_bytes,
        "effective_stored_bytes": stored_total,
        "effective_compression_ratio": eff_cr,
        "effective_compression_rate_pct": eff_rate_pct,
    }


def run_suite_a(
    *,
    device_type: str,
    device: Any,
    backend: Any,
    torch_mod: Any,
    storage_mode: str,
    codec_threads: int,
) -> dict[str, Any]:
    """Suite A: 6-case SwapCore lossless roundtrip & lifecycle boundary gate."""
    import act_cpu_offload.ascend as ascend_mod
    from act_cpu_offload.ascend import (
        CompressionOutcome,
        RefActStashHooks,
        RefSlabArena,
        RefSwapCache,
        RefSwapManager,
        SwapCodecConfig,
        SwapCoreAdaCodeCodec,
        SwapState,
        compute_storage_window,
        extract_window_u8_view,
        restore_tensor_view,
    )
    from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

    del ascend_mod, CompressionOutcome, RefActStashHooks, RefSwapManager  # verified present in public package

    pin_memory = device_type in ("npu", "cuda")
    effective_mode = "native_arena" if storage_mode == "native_arena" else "cpu_bytes"

    def _new_env() -> tuple[RefSlabArena, SwapCoreAdaCodeCodec, RefSwapCache]:
        arena = RefSlabArena(slab_size_mb=None, alignment_bytes=512, pin_memory=pin_memory, torch_mod=torch_mod)
        cfg = SwapCodecConfig(
            enabled=True,
            codec_name="adacode",
            selector="contiguous_opt",
            block_shift=10,
            storage_mode=effective_mode,
            codec_threads=codec_threads,
            min_tensor_bytes=4096,
            min_net_saving_ratio=0.05,
            verify_roundtrip=True,
        )
        codec = SwapCoreAdaCodeCodec(cfg)
        cache = RefSwapCache(
            arena,
            capacity_mb=0.0,
            enable_prefetch=False,
            codec=codec,
            backend=backend,
            device=device,
        )
        return arena, codec, cache

    results: list[dict[str, Any]] = []

    # Case 1: Contiguous BF16
    arena, codec, cache = _new_env()
    try:
        u16 = generate_synthetic_bf16_tensor("qkv_proj", 128 * 1024, seed=101)
        orig = _make_bf16_tensor_from_u16(torch_mod, u16, (128, 1024), device)
        layout, win_start, win_bytes = compute_storage_window(orig)
        assert win_start % 512 == 0 and win_bytes >= orig.numel() * 2
        handle = cache.put(orig, site_key="suite_a_contiguous")
        if handle.state == SwapState.D2H_IN_PROGRESS:
            handle.complete_d2h()
        restored = cache.pop(handle)
        ok, max_diff = _tensors_bit_equal(torch_mod, orig, restored)
        handle.clear()
        c_summary = _build_codec_metrics_summary(codec.stats())
        passed = ok and c_summary["outcomes"]["compressed"] >= 1 and arena.stats()["active_slot_bytes"] == 0
        results.append(
            {
                "case": "contiguous_bf16",
                "passed": bool(passed),
                "max_abs_diff": max_diff,
                "shape": list(orig.shape),
                "stride": list(orig.stride()),
                "window_byte_offset": layout.window_byte_offset,
                "effective_cr": c_summary["effective_compression_ratio"],
                "effective_compression_rate_pct": c_summary["effective_compression_rate_pct"],
                "outcomes": c_summary["outcomes"],
            }
        )
    finally:
        cache.clear()
        codec.close()

    # Case 2: Strided view (transposed non-contiguous positive stride)
    arena, codec, cache = _new_env()
    try:
        u16 = generate_synthetic_bf16_tensor("mlp_up", 256 * 256, seed=102)
        base = _make_bf16_tensor_from_u16(torch_mod, u16, (256, 256), device)
        strided = base.t()
        assert not strided.is_contiguous()
        layout, win_start, win_bytes = compute_storage_window(strided)
        del win_start, win_bytes
        # Verify restore_tensor_view directly on flat u8 buffer extracted via layout helper
        flat_buf = extract_window_u8_view(strided, layout).clone()
        direct_restored = restore_tensor_view(flat_buf, layout)
        direct_ok, _ = _tensors_bit_equal(torch_mod, strided, direct_restored)
        handle = cache.put(strided, site_key="suite_a_strided")
        if handle.state == SwapState.D2H_IN_PROGRESS:
            handle.complete_d2h()
        restored = cache.pop(handle)
        ok, max_diff = _tensors_bit_equal(torch_mod, strided, restored)
        handle.clear()
        passed = ok and direct_ok and arena.stats()["active_slot_bytes"] == 0
        results.append(
            {
                "case": "strided_view",
                "passed": bool(passed),
                "max_abs_diff": max_diff,
                "shape": list(strided.shape),
                "stride": list(strided.stride()),
                "relative_element_offset": layout.relative_element_offset,
            }
        )
    finally:
        cache.clear()
        codec.close()

    # Case 3: Non-zero storage_offset (unaligned to 512B boundary)
    arena, codec, cache = _new_env()
    try:
        offset_elems = 333
        u16 = generate_synthetic_bf16_tensor("swiglu", 128 * 512 + offset_elems + 64, seed=103)
        base_1d = _make_bf16_tensor_from_u16(torch_mod, u16, (len(u16),), device)
        sliced = base_1d[offset_elems : offset_elems + 128 * 512].view(128, 512)
        assert sliced.storage_offset() == offset_elems
        layout, win_start, _ = compute_storage_window(sliced)
        assert win_start % 512 == 0 and layout.relative_element_offset > 0
        handle = cache.put(sliced, site_key="suite_a_nonzero_offset")
        if handle.state == SwapState.D2H_IN_PROGRESS:
            handle.complete_d2h()
        restored = cache.pop(handle)
        ok, max_diff = _tensors_bit_equal(torch_mod, sliced, restored)
        handle.clear()
        passed = ok and arena.stats()["active_slot_bytes"] == 0
        results.append(
            {
                "case": "nonzero_offset",
                "passed": bool(passed),
                "max_abs_diff": max_diff,
                "storage_offset": offset_elems,
                "window_byte_offset": layout.window_byte_offset,
                "relative_element_offset": layout.relative_element_offset,
            }
        )
    finally:
        cache.clear()
        codec.close()

    # Case 4: Incompressible fallback (lossless raw retention + bit-exact restore)
    arena, codec, cache = _new_env()
    try:
        u16 = generate_synthetic_bf16_tensor("incompressible_noise", 64 * 1024, seed=104)
        noise = _make_bf16_tensor_from_u16(torch_mod, u16, (64, 1024), device)
        handle = cache.put(noise, site_key="suite_a_incompressible")
        if handle.state == SwapState.D2H_IN_PROGRESS:
            handle.complete_d2h()
        restored = cache.pop(handle)
        ok, max_diff = _tensors_bit_equal(torch_mod, noise, restored)
        handle.clear()
        c_summary = _build_codec_metrics_summary(codec.stats())
        passed = (
            ok
            and c_summary["outcomes"]["fallback_insufficient_saving"] >= 1
            and c_summary["outcomes"]["fallback_error"] == 0
            and arena.stats()["active_slot_bytes"] == 0
        )
        results.append(
            {
                "case": "incompressible_fallback",
                "passed": bool(passed),
                "max_abs_diff": max_diff,
                "outcomes": c_summary["outcomes"],
            }
        )
    finally:
        cache.clear()
        codec.close()

    # Case 5: REPLICATED zero-copy re-evict
    arena, codec, cache = _new_env()
    try:
        u16 = generate_synthetic_bf16_tensor("rmsnorm", 64 * 1024, seed=105)
        orig = _make_bf16_tensor_from_u16(torch_mod, u16, (64, 1024), device)
        handle = cache.put(orig, site_key="suite_a_re_evict")
        if handle.state == SwapState.D2H_IN_PROGRESS:
            handle.complete_d2h()
        assert handle.state == SwapState.DDR_ONLY
        restored1 = handle.swap_in(wait=True)
        ok1, max_diff1 = _tensors_bit_equal(torch_mod, orig, restored1)
        state_after_swap_in = handle.state
        comp_before = _build_codec_metrics_summary(codec.stats())["outcomes"]["compressed"]
        re_evict_before = int(cache.metrics().get("re_evict_zero_copy_count", 0))

        handle.evict_from_replicated()
        state_after_evict = handle.state
        comp_after = _build_codec_metrics_summary(codec.stats())["outcomes"]["compressed"]
        re_evict_after = int(cache.metrics().get("re_evict_zero_copy_count", 0))

        restored2 = handle.consume()
        ok2, max_diff2 = _tensors_bit_equal(torch_mod, orig, restored2)
        handle.clear()
        passed = (
            ok1
            and ok2
            and state_after_swap_in == SwapState.REPLICATED
            and state_after_evict == SwapState.DDR_ONLY
            and comp_after == comp_before
            and re_evict_after >= re_evict_before + 1
            and arena.stats()["active_slot_bytes"] == 0
        )
        results.append(
            {
                "case": "replicated_zero_copy_re_evict",
                "passed": bool(passed),
                "max_abs_diff": max(max_diff1, max_diff2),
                "re_evict_zero_copy_count": re_evict_after,
                "compressed_calls_unchanged": comp_after == comp_before,
            }
        )
    finally:
        cache.clear()
        codec.close()

    # Case 6: In-flight consume() shortcut + idempotent clear()
    arena, codec, cache = _new_env()
    try:
        u16 = generate_synthetic_bf16_tensor("residual_add", 64 * 1024, seed=106)
        orig = _make_bf16_tensor_from_u16(torch_mod, u16, (64, 1024), device)
        handle = cache.put(orig, site_key="suite_a_inflight", defer_complete_d2h=True)
        initial_state = handle.state
        shortcut_before = int(cache.metrics().get("inflight_consume_shortcut_count", 0))
        comp_before = _build_codec_metrics_summary(codec.stats())["outcomes"]["compressed"]

        restored = handle.consume()
        ok, max_diff = _tensors_bit_equal(torch_mod, orig, restored)
        shortcut_after = int(cache.metrics().get("inflight_consume_shortcut_count", 0))
        comp_after = _build_codec_metrics_summary(codec.stats())["outcomes"]["compressed"]

        # Idempotent clear() twice
        handle.clear()
        handle.clear()
        state_final = handle.state
        active_after = int(arena.stats()["active_slot_bytes"])
        passed = (
            ok
            and initial_state == SwapState.D2H_IN_PROGRESS
            and shortcut_after >= shortcut_before + 1
            and comp_after == comp_before
            and state_final == SwapState.EMPTY
            and active_after == 0
        )
        results.append(
            {
                "case": "inflight_consume_shortcut_and_idempotent_clear",
                "passed": bool(passed),
                "max_abs_diff": max_diff,
                "initial_state": str(initial_state.value),
                "inflight_consume_shortcut_count": shortcut_after,
                "final_state": str(state_final.value),
                "active_slot_bytes_after_clear": active_after,
            }
        )
    finally:
        cache.clear()
        codec.close()

    all_passed = all(item["passed"] for item in results)
    return {
        "all_passed": all_passed,
        "passed_count": sum(1 for item in results if item["passed"]),
        "total_cases": len(results),
        "cases": results,
    }


def _generate_layer_activations(
    torch_mod: Any,
    *,
    layers: int,
    seq_len: int,
    hidden_size: int,
    device: Any,
    seed: int = 2026,
) -> list[tuple[str, Any, Any]]:
    """Build deterministic realistic BF16 activations quickly via prototype tiling."""
    from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

    num_elems = seq_len * hidden_size
    proto_elems = min(num_elems, 32768)
    prototypes: dict[str, Any] = {}
    for op_idx, op in enumerate(DEFAULT_OPERATORS):
        u16_arr = generate_synthetic_bf16_tensor(op, proto_elems, seed=seed + op_idx)
        cpu_proto = torch_mod.frombuffer(bytearray(u16_arr.tobytes()), dtype=torch_mod.uint16).clone()
        prototypes[op] = cpu_proto

    activations: list[tuple[str, Any, Any]] = []
    for layer_idx in range(layers):
        op = DEFAULT_OPERATORS[layer_idx % len(DEFAULT_OPERATORS)]
        proto = prototypes[op]
        repeats = (num_elems + proto_elems - 1) // proto_elems
        tiled = proto.repeat(repeats)[:num_elems].clone()
        # Inject subtle per-layer variation while keeping BF16 exponent statistics realistic.
        tiled = tiled ^ ((layer_idx * 3) & 0x000F)
        cpu_bf16 = tiled.view(torch_mod.bfloat16).reshape(seq_len, hidden_size)
        dev_bf16 = cpu_bf16.to(device=device) if str(device) != "cpu" else cpu_bf16
        activations.append((f"layer_{layer_idx}_{op}", dev_bf16, tiled.reshape(seq_len, hidden_size)))
    return activations


def _run_suite_b_case(
    cfg_spec: dict[str, Any],
    *,
    activations: list[tuple[str, Any, Any]],
    layers: int,
    seq_len: int,
    hidden_size: int,
    steps: int,
    warmup: int,
    device_type: str,
    device: Any,
    backend: Any,
    torch_mod: Any,
) -> dict[str, Any]:
    from act_cpu_offload.ascend import (
        RefSlabArena,
        RefSwapCache,
        SwapCodecConfig,
        SwapCoreAdaCodeCodec,
        SwapState,
    )
    from act_cpu_offload.offload.device_backend import device_memory_stats, get_process_rss_bytes

    pin_memory = device_type in ("npu", "cuda")
    arena = RefSlabArena(
        slab_size_mb=cfg_spec["slab_size_mb"],
        alignment_bytes=512,
        pin_memory=pin_memory,
        torch_mod=torch_mod,
    )
    codec_cfg = SwapCodecConfig(
        enabled=bool(cfg_spec["codec_enabled"]),
        codec_name="adacode",
        selector="contiguous_opt",
        block_shift=10,
        storage_mode=str(cfg_spec["storage_mode"]),
        codec_threads=int(cfg_spec["codec_threads"]),
        min_tensor_bytes=4096,
        min_net_saving_ratio=0.05,
        arena_chunk_bytes=int(cfg_spec.get("arena_chunk_bytes", 16 * 1024 * 1024)),
        nt_store_policy=str(cfg_spec.get("nt_store_policy", "auto")),
        verify_roundtrip=False,
    )
    codec = SwapCoreAdaCodeCodec(codec_cfg) if cfg_spec["codec_enabled"] else None
    cache = RefSwapCache(
        arena,
        capacity_mb=0.0,
        enable_prefetch=False,
        codec=codec,
        backend=backend,
        device=device,
    )

    rss_start = get_process_rss_bytes()
    rss_peak_bytes = int(rss_start["rss_bytes"])
    max_abs_diff = 0.0
    bit_exact = True
    all_step_times_s: list[float] = []
    step_timeseries: list[dict[str, Any]] = []
    total_steps = warmup + steps
    pinned_step_end_bytes = 0
    pinned_active_step_end_bytes = 0

    try:
        for step_idx in range(total_steps):
            t0 = time.perf_counter()
            handles: list[tuple[Any, Any]] = []

            # Forward stash order: layer 0 -> N-1
            for site_key, dev_tensor, ref_u16 in activations:
                h = cache.put(dev_tensor, site_key=site_key)
                if h.state == SwapState.D2H_IN_PROGRESS:
                    h.complete_d2h()
                handles.append((h, ref_u16))

            cur_metrics = cache.metrics()
            rss_now = get_process_rss_bytes()
            rss_peak_bytes = max(rss_peak_bytes, int(rss_now["rss_bytes"]))
            host_mid = int(
                _extract_metric(
                    cur_metrics,
                    ("host_total", "current_committed_bytes"),
                    ("host_total", "current_active_bytes"),
                    ("host_total", "current_bytes"),
                    ("host_total", "peak_bytes"),
                    default=0,
                )
            )

            # Backward pop order: layer N-1 -> 0
            for h, ref_u16 in reversed(handles):
                restored = cache.pop(h)
                r_cpu = restored.detach().to("cpu")
                r_u16 = r_cpu.contiguous().view(torch_mod.uint16)
                if not bool(torch_mod.equal(r_u16, ref_u16)):
                    bit_exact = False
                    ref_bf16 = ref_u16.view(torch_mod.bfloat16)
                    diff_t = (r_cpu.contiguous().float() - ref_bf16.float()).abs().masked_fill(r_u16 == ref_u16, 0.0)
                    diff = float(diff_t.max().item())
                    if diff > max_abs_diff:
                        max_abs_diff = diff
                h.clear()

            cache.step_end(step_idx)
            if device_type in ("npu", "cuda"):
                backend.stream_synchronize(backend.current_stream(device))

            elapsed = time.perf_counter() - t0
            all_step_times_s.append(elapsed)

            end_arena_stats = arena.stats()
            pinned_step_end_bytes = int(end_arena_stats.get("total_capacity_bytes", 0))
            pinned_active_step_end_bytes = int(end_arena_stats.get("active_slot_bytes", 0))
            rss_step_end = get_process_rss_bytes()
            rss_peak_bytes = max(rss_peak_bytes, int(rss_step_end["rss_bytes"]))

            step_timeseries.append(
                {
                    "step": step_idx,
                    "timestamp_s": time.monotonic(),
                    "step_time_s": elapsed,
                    "host_mid_bytes": host_mid,
                    "pinned_step_end_bytes": pinned_step_end_bytes,
                    "pinned_active_step_end_bytes": pinned_active_step_end_bytes,
                    "rss_bytes": int(rss_step_end["rss_bytes"]),
                }
            )

        metrics = cache.metrics()
        codec_stats = codec.stats() if codec is not None else {}
        arena_stats = arena.stats()
        rss_end = get_process_rss_bytes()
        dev_mem = device_memory_stats(device, torch_mod)
    finally:
        cache.close()
        gc.collect()

    timing = summarize_step_timings(all_step_times_s, warmup)
    total_raw_per_step = layers * seq_len * hidden_size * 2

    if codec is not None:
        c_summary = _build_codec_metrics_summary(codec_stats)
    else:
        c_summary = {
            "outcomes": {
                "compressed": 0,
                "fallback_unsupported": 0,
                "fallback_insufficient_saving": 0,
                "fallback_error": 0,
            },
            "raw_bytes": total_raw_per_step * total_steps,
            "allocated_bytes": total_raw_per_step * total_steps,
            "metadata_bytes": 0,
            "effective_stored_bytes": total_raw_per_step * total_steps,
            "effective_compression_ratio": 1.0,
            "effective_compression_rate_pct": 0.0,
        }

    pinned_peak_bytes = int(
        _extract_metric(
            metrics,
            ("pinned_arena", "peak_total_capacity_bytes"),
            ("pinned_arena", "peak_active_slot_bytes"),
            default=arena_stats.get("peak_total_capacity_bytes", 0),
        )
    )
    pinned_active_peak_bytes = int(
        _extract_metric(
            metrics,
            ("pinned_arena", "peak_active_slot_bytes"),
            default=arena_stats.get("peak_active_slot_bytes", 0),
        )
    )
    host_total_peak_bytes = int(
        _extract_metric(
            metrics,
            ("host_total", "peak_bytes"),
            ("peak_host_bytes",),
            default=max(pinned_peak_bytes, pinned_active_peak_bytes),
        )
    )

    return {
        "name": cfg_spec["name"],
        "slab_size_mb": cfg_spec["slab_size_mb"],
        "codec_enabled": bool(cfg_spec["codec_enabled"]),
        "storage_mode": cfg_spec["storage_mode"],
        "codec_threads": int(cfg_spec["codec_threads"]),
        "layers": layers,
        "seq_len": seq_len,
        "hidden_size": hidden_size,
        "raw_per_step_bytes": total_raw_per_step,
        "bit_exact": bool(bit_exact),
        "max_abs_diff": float(max_abs_diff),
        "effective_compression_ratio": float(c_summary["effective_compression_ratio"]),
        "effective_compression_rate_pct": float(c_summary["effective_compression_rate_pct"]),
        "compression": c_summary,
        "pinned_peak_bytes": pinned_peak_bytes,
        "pinned_peak_mib": bytes_to_mib(pinned_peak_bytes),
        "pinned_active_peak_bytes": pinned_active_peak_bytes,
        "pinned_step_end_bytes": pinned_step_end_bytes,
        "pinned_active_step_end_bytes": pinned_active_step_end_bytes,
        "host_total_peak_bytes": host_total_peak_bytes,
        "host_total_peak_mib": bytes_to_mib(host_total_peak_bytes),
        "process_rss": {
            "start_bytes": int(rss_start["rss_bytes"]),
            "peak_bytes": int(rss_peak_bytes),
            "end_bytes": int(rss_end["rss_bytes"]),
            "delta_peak_bytes": int(rss_peak_bytes - int(rss_start["rss_bytes"])),
            "delta_end_bytes": int(int(rss_end["rss_bytes"]) - int(rss_start["rss_bytes"])),
        },
        "device_memory": dev_mem,
        "timing": timing,
        "step_timeseries": step_timeseries,
        "raw_metrics": metrics,
        "arena_stats": arena_stats,
        "codec_stats": codec_stats,
    }


def run_suite_b(
    *,
    layers: int,
    seq_len: int,
    hidden_size: int,
    steps: int,
    warmup: int,
    storage_mode: str,
    codec_threads: int,
    device_type: str,
    device: Any,
    backend: Any,
    torch_mod: Any,
) -> dict[str, Any]:
    """Suite B: synthetic 36-layer x (seq_len, hidden_size) BF16 SwapCore A/B benchmark."""
    activations = _generate_layer_activations(
        torch_mod,
        layers=layers,
        seq_len=seq_len,
        hidden_size=hidden_size,
        device=device,
    )
    configs = build_suite_b_configs(storage_mode, codec_threads)
    cases: list[dict[str, Any]] = []
    for cfg_spec in configs:
        case_res = _run_suite_b_case(
            cfg_spec,
            activations=activations,
            layers=layers,
            seq_len=seq_len,
            hidden_size=hidden_size,
            steps=steps,
            warmup=warmup,
            device_type=device_type,
            device=device,
            backend=backend,
            torch_mod=torch_mod,
        )
        cases.append(case_res)
    return {
        "layers": layers,
        "seq_len": seq_len,
        "hidden_size": hidden_size,
        "steps": steps,
        "warmup": warmup,
        "cases": cases,
        "comparisons": compute_ab_comparison(cases),
        "all_bit_exact": all(c["bit_exact"] and c["max_abs_diff"] == 0.0 for c in cases),
    }


def run_suite_c(
    *,
    device_type: str,
    device: Any,
    backend: Any,
    torch_mod: Any,
    steps: int,
    warmup: int,
    codec_threads: int,
    layers: int,
    seq_len: int,
    hidden_size: int,
) -> dict[str, Any]:
    """Suite C: 5-mode offload via CudaAdaCodeOffload / AsyncCudaAdaCodeOffload on npu/cuda."""
    if device_type not in ("npu", "cuda"):
        return {
            "skipped": True,
            "reason": f"Suite C requires npu or cuda device, got {device_type!r}",
        }

    from act_cpu_offload.offload import AsyncCudaAdaCodeOffload, CudaAdaCodeOffload
    from act_cpu_offload.offload.device_backend import device_memory_stats, get_process_rss_bytes

    nn = torch_mod.nn
    # Keep Suite C model comfortably sized for single-device execution.
    c_layers = min(layers, 6)
    c_seq = min(seq_len, 256)
    c_hidden = min(hidden_size, 1024)
    vocab_size = 2048

    class SmallDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, c_hidden)
            self.blocks = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "norm": nn.LayerNorm(c_hidden),
                            "q": nn.Linear(c_hidden, c_hidden, bias=False),
                            "k": nn.Linear(c_hidden, c_hidden, bias=False),
                            "v": nn.Linear(c_hidden, c_hidden, bias=False),
                            "up": nn.Linear(c_hidden, c_hidden * 4, bias=False),
                            "down": nn.Linear(c_hidden * 4, c_hidden, bias=False),
                        }
                    )
                    for _ in range(c_layers)
                ]
            )
            self.head = nn.Linear(c_hidden, vocab_size, bias=False)

        def forward(self, input_ids: Any, labels: Any) -> Any:
            h = self.embed(input_ids)
            for blk in self.blocks:
                res = h
                n = blk["norm"](h)
                attn = blk["q"](n) + blk["k"](n) + blk["v"](n)
                mlp = blk["down"](nn.functional.silu(blk["up"](n)))
                h = res + attn + mlp
            logits = self.head(h)
            return nn.functional.cross_entropy(logits.float().reshape(-1, vocab_size), labels.reshape(-1))

    def _supports_kw(cls_obj: Any, kw: str) -> bool:
        try:
            return kw in inspect.signature(cls_obj.__init__).parameters
        except Exception:
            return False

    modes = ("resident", "raw", "async_raw", "adacode", "async_adacode")
    cases: list[dict[str, Any]] = []

    for mode in modes:
        torch_mod.manual_seed(2026)
        model = SmallDecoder().to(device=device, dtype=torch_mod.bfloat16)
        opt = torch_mod.optim.SGD(model.parameters(), lr=1e-4)
        inputs = torch_mod.randint(vocab_size, (2, c_seq), device=device)
        labels = torch_mod.randint(vocab_size, (2, c_seq), device=device)

        is_async = mode in ("async_raw", "async_adacode")
        cls_obj = AsyncCudaAdaCodeOffload if is_async else CudaAdaCodeOffload
        kwargs: dict[str, Any] = {
            "mode": mode,
            "selector": "contiguous_opt",
            "min_elements": 256,
            "pin_memory": True,
            "codec_threads": codec_threads,
        }
        if _supports_kw(cls_obj, "device_type"):
            kwargs["device_type"] = device_type

        losses: list[float] = []
        all_times: list[float] = []
        rss_before = get_process_rss_bytes()

        with cls_obj(model, **kwargs) as offloader:
            for step in range(warmup + steps):
                opt.zero_grad(set_to_none=True)
                if step == warmup and hasattr(offloader, "reset_measurements"):
                    backend.stream_synchronize(backend.current_stream(device))
                    offloader.reset_measurements()
                t0 = time.perf_counter()
                loss = model(inputs, labels)
                loss.backward()
                opt.step()
                backend.stream_synchronize(backend.current_stream(device))
                if is_async and hasattr(offloader, "end_step"):
                    offloader.end_step()
                all_times.append(time.perf_counter() - t0)
                losses.append(float(loss.detach().float().cpu()))
            stats_dict = offloader.stats.as_dict()

        rss_after = get_process_rss_bytes()
        dev_mem = device_memory_stats(device, torch_mod)
        timing = summarize_step_timings(all_times, warmup)
        cases.append(
            {
                "mode": mode,
                "device_type": device_type,
                "loss_start": losses[0],
                "loss_end": losses[-1],
                "losses": losses,
                "timing": timing,
                "offload": stats_dict,
                "device_memory": dev_mem,
                "process_rss_delta_bytes": int(rss_after["rss_bytes"] - rss_before["rss_bytes"]),
            }
        )
        del opt, model
        gc.collect()

    return {
        "skipped": False,
        "device_type": device_type,
        "model_shape": {"layers": c_layers, "seq_len": c_seq, "hidden_size": c_hidden},
        "cases": cases,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ascend 910B / CUDA / CPU standalone SwapCore + AdaCode gate and A/B benchmark."
    )
    parser.add_argument(
        "--device",
        choices=("auto", "npu", "cuda", "cpu"),
        default="auto",
        help="Target device backend (default: auto).",
    )
    parser.add_argument("--layers", type=int, default=36, help="Number of synthetic layers (default: 36).")
    parser.add_argument("--seq-len", type=int, default=1024, help="Sequence length per layer (default: 1024).")
    parser.add_argument("--hidden-size", type=int, default=4096, help="Hidden dimension per layer (default: 4096).")
    parser.add_argument("--steps", type=int, default=3, help="Measured steady-state steps (default: 3).")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup steps including first-step prior fit (default: 1).")
    parser.add_argument(
        "--storage-mode",
        choices=("cpu_bytes", "native_arena", "both"),
        default="cpu_bytes",
        help="AdaCode compressed backing storage mode (default: cpu_bytes).",
    )
    parser.add_argument("--codec-threads", type=int, default=1, help="AdaCode worker threads per rank (default: 1).")
    parser.add_argument(
        "--run-offload-modes",
        action="store_true",
        help="Also run Suite C (5-mode CudaAdaCodeOffload/AsyncCudaAdaCodeOffload) on npu/cuda.",
    )
    parser.add_argument(
        "--output",
        default="npu_standalone_bench.json",
        help="Output JSON report path (default: npu_standalone_bench.json).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.layers < 1 or args.seq_len < 1 or args.hidden_size < 1 or args.steps < 1 or args.warmup < 0:
        raise SystemExit("--layers, --seq-len, --hidden-size, --steps must be >= 1 and --warmup >= 0")

    device_type, device, backend, torch_mod = _get_backend_and_device(args.device)
    pinned_memory_verified: bool | None = None
    pinned_probe_error: str | None = None
    if device_type in ("npu", "cuda"):
        try:
            probe = backend.empty_pinned((16,), torch_mod.uint8, True)
            is_pinned_fn = getattr(probe, "is_pinned", None)
            pinned_memory_verified = bool(is_pinned_fn()) if callable(is_pinned_fn) else None
        except Exception as exc:
            pinned_memory_verified = False
            pinned_probe_error = str(exc)

    try:
        from act_cpu_offload.codecs.native_adacode import simd_backend_name

        simd_backend = simd_backend_name()
    except Exception as exc:
        simd_backend = f"unavailable ({exc})"

    suite_a = run_suite_a(
        device_type=device_type,
        device=device,
        backend=backend,
        torch_mod=torch_mod,
        storage_mode=args.storage_mode,
        codec_threads=args.codec_threads,
    )
    suite_b = run_suite_b(
        layers=args.layers,
        seq_len=args.seq_len,
        hidden_size=args.hidden_size,
        steps=args.steps,
        warmup=args.warmup,
        storage_mode=args.storage_mode,
        codec_threads=args.codec_threads,
        device_type=device_type,
        device=device,
        backend=backend,
        torch_mod=torch_mod,
    )

    payload: dict[str, Any] = {
        "experiment": "ascend_swapcore_standalone_bench",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device_requested": args.device,
        "device_type": device_type,
        "device": str(device),
        "torch_version": str(getattr(torch_mod, "__version__", "unknown")),
        "simd_backend": simd_backend,
        "pinned_memory_verified": pinned_memory_verified,
        "pinned_probe_error": pinned_probe_error,
        "cpu_count": os.cpu_count() or 1,
        "config": {
            "layers": args.layers,
            "seq_len": args.seq_len,
            "hidden_size": args.hidden_size,
            "steps": args.steps,
            "warmup": args.warmup,
            "storage_mode": args.storage_mode,
            "codec_threads": args.codec_threads,
            "run_offload_modes": bool(args.run_offload_modes),
        },
        "suite_a": suite_a,
        "suite_b": suite_b,
    }

    if args.run_offload_modes:
        payload["suite_c"] = run_suite_c(
            device_type=device_type,
            device=device,
            backend=backend,
            torch_mod=torch_mod,
            steps=args.steps,
            warmup=args.warmup,
            codec_threads=args.codec_threads,
            layers=args.layers,
            seq_len=args.seq_len,
            hidden_size=args.hidden_size,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[Suite A] {suite_a['passed_count']}/{suite_a['total_cases']} boundary checks passed "
        f"(device={device_type}, simd={simd_backend})"
    )
    for case in suite_b["cases"]:
        print(
            f"[Suite B] {case['name']:22s}: bit_exact={case['bit_exact']}, "
            f"eff_rate={case['effective_compression_rate_pct']:.2f}%, "
            f"pinned_peak={case['pinned_peak_mib']:.1f} MiB, "
            f"host_peak={case['host_total_peak_mib']:.1f} MiB, "
            f"first={case['timing']['first_step_time_s']*1000:.1f} ms, "
            f"steady={case['timing']['steady_step_time_mean_s']*1000:.1f} ms"
        )
    print(f"Wrote benchmark report to: {out_path}")

    if not suite_a["all_passed"] or not suite_b["all_bit_exact"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
