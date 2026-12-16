#!/usr/bin/env python3
"""Run a local or Colab CUDA activation-offload experiment.

Supports five modes: ``resident``, synchronous ``raw``, ``async_raw``,
synchronous ``adacode``, and ``async_adacode``.  A second pass replays
synthetic operator tensors through the AdaCode offload hook.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALL_MODES = ("resident", "raw", "async_raw", "adacode", "async_adacode")
SYNC_MODES = ("resident", "raw", "adacode")


def resolve_modes(mode: str) -> tuple[str, ...]:
    if mode == "all":
        return ALL_MODES
    if mode == "sync":
        return SYNC_MODES
    if mode == "both":
        return ("raw", "adacode")
    return (mode,)


def _percentile(values: list[float], pct: float) -> float:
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


def _git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    if proc.returncode == 0:
        sha = proc.stdout.strip()
        if sha:
            return sha
    return "unknown"


def _torch() -> Any:
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch with CUDA support is required. Install a CUDA wheel, "
            "then rerun this script."
        ) from exc
    return torch, nn


class _CaptureSaved:
    """Autograd function built lazily so importing this script does not need torch."""

    impl: Any = None

    @classmethod
    def apply(cls, activation: Any, box: list[Any]) -> Any:
        if cls.impl is None:
            torch, _ = _torch()

            class Capture(torch.autograd.Function):
                @staticmethod
                def forward(ctx: Any, tensor: Any, sink: list[Any]) -> Any:
                    ctx.save_for_backward(tensor)
                    ctx.sink = sink
                    return tensor.reshape(-1).float().sum()

                @staticmethod
                def backward(ctx: Any, grad: Any) -> tuple[Any, None]:
                    from act_cpu_offload.offload.cuda_adacode import _bf16_to_u16

                    del grad
                    (tensor,) = ctx.saved_tensors
                    ctx.sink.append(_bf16_to_u16(tensor.detach().to("cpu")))
                    return torch.zeros_like(tensor), None

            cls.impl = Capture
        return cls.impl.apply(activation, box)


class _EmulatedBF16LinearHolder:
    fn_cls: Any = None

    @classmethod
    def get_fn(cls) -> Any:
        if cls.fn_cls is None:
            torch, _ = _torch()

            class EmulatedBF16LinearFn(torch.autograd.Function):
                @staticmethod
                def forward(ctx: Any, input_t: Any, weight_t: Any) -> Any:
                    ctx.save_for_backward(input_t, weight_t)
                    out = torch.nn.functional.linear(input_t.float(), weight_t.float())
                    return out.to(input_t.dtype)

                @staticmethod
                def backward(ctx: Any, grad_output: Any) -> tuple[Any, Any]:
                    input_t, weight_t = ctx.saved_tensors
                    grad_f = grad_output.float()
                    grad_input = (grad_f @ weight_t.float()).to(input_t.dtype)
                    grad_weight = (
                        grad_f.reshape(-1, grad_f.shape[-1]).t()
                        @ input_t.float().reshape(-1, input_t.shape[-1])
                    ).to(weight_t.dtype)
                    return grad_input, grad_weight

            cls.fn_cls = EmulatedBF16LinearFn
        return cls.fn_cls


class BF16EmulatedLinear:
    """Linear layer that stores BF16 weights/activations while executing GEMMs in FP32."""

    def __new__(cls, in_features: int, out_features: int, bias: bool = False) -> Any:
        torch, nn = _torch()
        if bias:
            raise ValueError("BF16EmulatedLinear only supports bias=False")

        class Layer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.empty((out_features, in_features)))
                nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

            def forward(self, x: Any) -> Any:
                return _EmulatedBF16LinearHolder.get_fn().apply(x, self.weight)

        return Layer()


class ToyTransformer:
    """Small decoder-like network that produces saved BF16 tensors."""

    def __new__(
        cls,
        vocab_size: int,
        hidden_size: int,
        layers: int,
        *,
        emulate_bf16_linear: bool = False,
    ) -> Any:
        torch, nn = _torch()
        linear_cls = BF16EmulatedLinear if emulate_bf16_linear else nn.Linear

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(vocab_size, hidden_size)
                self.blocks = nn.ModuleList(
                    [
                        nn.ModuleDict(
                            {
                                "norm": nn.LayerNorm(hidden_size),
                                "q_proj": linear_cls(hidden_size, hidden_size, bias=False),
                                "k_proj": linear_cls(hidden_size, hidden_size, bias=False),
                                "v_proj": linear_cls(hidden_size, hidden_size, bias=False),
                                "up": linear_cls(hidden_size, hidden_size * 4, bias=False),
                                "down": linear_cls(hidden_size * 4, hidden_size, bias=False),
                            }
                        )
                        for _ in range(layers)
                    ]
                )
                self.head = linear_cls(hidden_size, vocab_size, bias=False)

            def forward(self, input_ids: Any, labels: Any) -> Any:
                hidden = self.embed(input_ids)
                for block in self.blocks:
                    residual = hidden
                    normed = block["norm"](hidden)
                    attn = block["q_proj"](normed) + block["k_proj"](normed) + block["v_proj"](normed)
                    mlp = block["down"](torch.nn.functional.silu(block["up"](normed)))
                    hidden = residual + attn + mlp
                logits = self.head(hidden)
                return torch.nn.functional.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                )

        return Model()


def _prepare_runtime(torch: Any) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def _probe_bf16_linear(torch: Any, device: Any) -> bool:
    """Return True if native CUDA BF16 Linear forward+backward executes on ``device``."""
    try:
        model = ToyTransformer(64, 64, 1, emulate_bf16_linear=False).to(device=device, dtype=torch.bfloat16)
        inputs = torch.randint(64, (2, 16), device=device)
        labels = torch.randint(64, (2, 16), device=device)
        loss = model(inputs, labels)
        loss.backward()
        torch.cuda.synchronize(device)
    except RuntimeError:
        return False
    finally:
        torch.cuda.empty_cache()
    return True


def _resolve_bf16_compute_mode(torch: Any, device: Any, policy: str) -> tuple[bool, str]:
    if policy == "native":
        return False, "native"
    if policy == "emulated":
        return True, "emulated"
    if _probe_bf16_linear(torch, device):
        return False, "native"
    return True, "emulated"


def _sync_reset(torch: Any, device: Any, offloader: Any) -> None:
    torch.cuda.synchronize(device)
    offloader.reset_measurements()
    torch.cuda.reset_peak_memory_stats(device)


def _resolve_nt_store_policy(args: Any) -> str:
    if bool(getattr(args, "no_nt_stores", False)):
        return "off"
    if bool(getattr(args, "use_nt_stores", False)):
        return "on"
    from act_cpu_offload.codecs.native_runtime import normalize_nt_store_policy

    return normalize_nt_store_policy(getattr(args, "nt_store_policy", "auto"))


def _resolve_use_nt_stores(args: Any) -> bool:
    return _resolve_nt_store_policy(args) == "on"


def run_case(
    args: argparse.Namespace,
    mode: str,
    *,
    emulate_bf16_linear: bool = False,
    bf16_compute_mode: str = "native",
) -> dict[str, Any]:
    torch, _ = _torch()
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device is available")
    _prepare_runtime(torch)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    model = ToyTransformer(
        args.vocab_size,
        args.hidden_size,
        args.layers,
        emulate_bf16_linear=emulate_bf16_linear,
    ).to(device=device, dtype=torch.bfloat16)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)
    inputs = torch.randint(args.vocab_size, (args.batch_size, args.seq_len), device=device)
    labels = torch.randint(args.vocab_size, (args.batch_size, args.seq_len), device=device)
    from act_cpu_offload.offload import AsyncCudaAdaCodeOffload, CudaAdaCodeOffload

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    losses: list[float] = []
    step_times: list[float] = []

    is_async = mode in ("async_raw", "async_adacode")
    prefetch_depth = int(getattr(args, "prefetch_depth", 2))
    codec_threads = int(getattr(args, "codec_threads", 0))
    max_workers = int(getattr(args, "max_workers", 2))
    bypass_unstarted_encode = not bool(getattr(args, "no_encode_bypass", False))
    dedup_storage = not bool(getattr(args, "no_dedup", False))
    staging_budget_bytes = int(max(0.0, float(getattr(args, "staging_budget_mib", 0.0))) * 1024 * 1024)
    enable_event_timing = bool(getattr(args, "event_timing", False))
    nt_store_policy = _resolve_nt_store_policy(args)
    use_nt_stores = nt_store_policy == "on"
    nt_store_llc_bytes = int(max(0.0, float(getattr(args, "nt_store_llc_mib", 0.0))) * 1024 * 1024)

    if is_async:
        hook_ctx: Any = AsyncCudaAdaCodeOffload(
            model,
            mode=mode,
            selector=args.selector,
            min_elements=args.min_elements,
            pin_memory=not args.no_pin_memory,
            prefetch_depth=prefetch_depth,
            codec_threads=codec_threads,
            max_workers=max_workers,
            bypass_unstarted_encode=bypass_unstarted_encode,
            dedup_storage=dedup_storage,
            staging_budget_bytes=staging_budget_bytes,
            enable_event_timing=enable_event_timing,
            nt_store_policy=nt_store_policy,
            nt_store_llc_bytes=nt_store_llc_bytes,
        )
    else:
        hook_ctx = CudaAdaCodeOffload(
            model,
            mode=mode,
            selector=args.selector,
            min_elements=args.min_elements,
            pin_memory=not args.no_pin_memory,
            staging_budget_bytes=staging_budget_bytes,
            nt_store_policy=nt_store_policy,
            nt_store_llc_bytes=nt_store_llc_bytes,
            codec_threads=codec_threads,
        )

    with hook_ctx as offloader:
        for step in range(args.warmup + args.steps):
            optimizer.zero_grad(set_to_none=True)
            if step == args.warmup:
                _sync_reset(torch, device, offloader)
            start = time.perf_counter()
            loss = model(inputs, labels)
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize(device)
            if is_async:
                offloader.end_step()
            elapsed = time.perf_counter() - start
            if step >= args.warmup:
                losses.append(float(loss.detach().float().cpu()))
                step_times.append(elapsed)
        if offloader.stats.packed_tensors != offloader.stats.unpacked_tensors:
            raise RuntimeError(f"{mode} packed/unpacked mismatch: {offloader.stats.as_dict()}")

    peak_bytes = int(torch.cuda.max_memory_allocated(device))
    result: dict[str, Any] = {
        "mode": mode,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "config": {
            "steps": args.steps,
            "warmup": args.warmup,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "hidden_size": args.hidden_size,
            "layers": args.layers,
            "vocab_size": args.vocab_size,
            "selector": args.selector,
            "min_elements": args.min_elements,
            "pin_memory": not args.no_pin_memory,
            "prefetch_depth": prefetch_depth if is_async else 0,
            "codec_threads": codec_threads if is_async else 0,
            "max_workers": max_workers if is_async else 0,
            "bypass_unstarted_encode": bypass_unstarted_encode if is_async else False,
            "dedup_storage": dedup_storage if is_async else False,
            "staging_budget_mib": (
                float(getattr(args, "staging_budget_mib", 0.0)) if mode == "async_adacode" else 0.0
            ),
            "staging_budget_bytes": (staging_budget_bytes if mode == "async_adacode" else 0),
            "enable_event_timing": enable_event_timing if is_async else False,
            "nt_store_policy": nt_store_policy,
            "nt_store_llc_mib": float(getattr(args, "nt_store_llc_mib", 0.0)),
            "use_nt_stores": use_nt_stores,
            "bf16_compute_mode": bf16_compute_mode,
        },
        "training": {
            "loss_start": losses[0],
            "loss_end": losses[-1],
            "step_time_mean_s": sum(step_times) / len(step_times),
            "step_time_p50_s": _percentile(step_times, 50.0),
            "step_time_p95_s": _percentile(step_times, 95.0),
            "step_times_s": step_times,
            "peak_gpu_allocated_bytes": peak_bytes,
            "peak_gpu_allocated_gib": peak_bytes / (1024**3),
        },
        "offload": offloader.stats.as_dict(),
    }
    if is_async:
        result["prefetch"] = offloader.stats.prefetch_summary()
    del optimizer, model
    torch.cuda.empty_cache()
    return result


def run_operator_replay(args: argparse.Namespace) -> list[dict[str, Any]]:
    torch, _ = _torch()
    from act_cpu_offload.offload import CudaAdaCodeOffload
    from act_cpu_offload.traces.synthetic import SUPPORTED_OPERATORS, generate_synthetic_bf16_tensor

    device = torch.device(args.device)
    rows: list[dict[str, Any]] = []

    class Anchor(torch.nn.Module):
        def forward(self, tensor: Any) -> Any:
            return tensor

    for operator in SUPPORTED_OPERATORS:
        expected = generate_synthetic_bf16_tensor(operator, args.op_elements, seed=args.seed)
        tensor = torch.empty(args.op_elements, device=device, dtype=torch.bfloat16)
        cpu = torch.empty(args.op_elements, dtype=torch.uint16)
        cpu.copy_(torch.frombuffer(bytearray(expected.tobytes()), dtype=torch.uint16).clone())
        tensor.view(torch.uint16).copy_(cpu)
        tensor.requires_grad_(True)
        captured: list[Any] = []
        anchor = Anchor()
        with CudaAdaCodeOffload(
            anchor,
            mode="adacode",
            selector=args.selector,
            min_elements=1,
            pin_memory=not args.no_pin_memory,
            record_metadata=True,
        ) as offloader:
            loss = _CaptureSaved.apply(tensor, captured)
            loss.backward()
            torch.cuda.synchronize(device)
            meta = offloader.block_metadata[0]
            stats = offloader.stats.as_dict()
        bit_exact = len(captured) == 1 and captured[0] == expected
        rows.append(
            {
                "operator": operator,
                "num_elements": args.op_elements,
                "raw_bytes": meta["raw_bytes"],
                "compressed_bytes": meta["compressed_bytes"],
                "header_bytes": meta["header_bytes"],
                "nbits": meta["nbits"],
                "raw_fallback": meta["raw_fallback"],
                "compression_ratio": stats["compression_ratio"],
                "gpu_to_cpu_bytes": stats["gpu_to_cpu_bytes"],
                "bit_exact": bit_exact,
            }
        )
        if not bit_exact:
            raise RuntimeError(f"operator {operator} failed the CUDA AdaCode bit-exact check")
    return rows


def _simd_backend() -> str:
    from act_cpu_offload.codecs.native_adacode import simd_backend_name

    return simd_backend_name()


def _comparison(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_mode = {item["mode"]: item for item in results}
    comparison: dict[str, Any] = {}
    if "raw" in by_mode and "adacode" in by_mode:
        raw = by_mode["raw"]
        compressed = by_mode["adacode"]
        comparison.update(
            {
                "peak_gpu_delta_gib": raw["training"]["peak_gpu_allocated_gib"]
                - compressed["training"]["peak_gpu_allocated_gib"],
                "peak_host_saved_mib": (
                    raw["offload"]["peak_host_bytes"] - compressed["offload"]["peak_host_bytes"]
                )
                / 2**20,
                "adacode_compression_ratio": compressed["offload"]["compression_ratio"],
                "adacode_header_bytes": compressed["offload"]["header_bytes"],
                "raw_header_bytes": raw["offload"]["header_bytes"],
                "step_time_overhead_pct": (
                    compressed["training"]["step_time_mean_s"] / raw["training"]["step_time_mean_s"] - 1.0
                )
                * 100.0,
                "step_time_codec_overhead_pct": (
                    compressed["training"]["step_time_mean_s"] / raw["training"]["step_time_mean_s"] - 1.0
                )
                * 100.0,
                "loss_end_abs_delta": abs(compressed["training"]["loss_end"] - raw["training"]["loss_end"]),
                "loss_end_abs_delta_raw_vs_adacode": abs(
                    compressed["training"]["loss_end"] - raw["training"]["loss_end"]
                ),
            }
        )
    if "resident" in by_mode and "raw" in by_mode:
        resident = by_mode["resident"]
        raw = by_mode["raw"]
        comparison["peak_gpu_offload_saved_mib"] = (
            resident["training"]["peak_gpu_allocated_bytes"] - raw["training"]["peak_gpu_allocated_bytes"]
        ) / 2**20
        comparison["step_time_offload_overhead_pct"] = (
            raw["training"]["step_time_mean_s"] / resident["training"]["step_time_mean_s"] - 1.0
        ) * 100.0

    if "resident" in by_mode and "async_raw" in by_mode:
        resident = by_mode["resident"]
        async_raw = by_mode["async_raw"]
        comparison["async_raw_vs_resident_pct"] = (
            async_raw["training"]["step_time_mean_s"] / resident["training"]["step_time_mean_s"] - 1.0
        ) * 100.0

    if "raw" in by_mode and "async_raw" in by_mode:
        raw = by_mode["raw"]
        async_raw = by_mode["async_raw"]
        comparison["async_raw_vs_raw_pct"] = (
            async_raw["training"]["step_time_mean_s"] / raw["training"]["step_time_mean_s"] - 1.0
        ) * 100.0
        comparison["async_raw_speedup_vs_raw"] = (
            raw["training"]["step_time_mean_s"] / async_raw["training"]["step_time_mean_s"]
        )
        comparison["loss_end_abs_delta_raw_vs_async_raw"] = abs(
            async_raw["training"]["loss_end"] - raw["training"]["loss_end"]
        )

    if "async_raw" in by_mode and "async_adacode" in by_mode:
        async_raw = by_mode["async_raw"]
        async_ada = by_mode["async_adacode"]
        comparison["async_adacode_vs_async_raw_pct"] = (
            async_ada["training"]["step_time_mean_s"] / async_raw["training"]["step_time_mean_s"] - 1.0
        ) * 100.0
        comparison["async_peak_host_saved_mib"] = (
            async_raw["offload"]["peak_host_bytes"] - async_ada["offload"]["peak_host_bytes"]
        ) / 2**20
        comparison["loss_end_abs_delta_async_raw_vs_async_adacode"] = abs(
            async_ada["training"]["loss_end"] - async_raw["training"]["loss_end"]
        )

    if "adacode" in by_mode and "async_adacode" in by_mode:
        ada = by_mode["adacode"]
        async_ada = by_mode["async_adacode"]
        comparison["async_adacode_vs_adacode_pct"] = (
            async_ada["training"]["step_time_mean_s"] / ada["training"]["step_time_mean_s"] - 1.0
        ) * 100.0
        comparison["async_adacode_speedup_vs_adacode"] = (
            ada["training"]["step_time_mean_s"] / async_ada["training"]["step_time_mean_s"]
        )
        comparison["loss_end_abs_delta_adacode_vs_async_adacode"] = abs(
            async_ada["training"]["loss_end"] - ada["training"]["loss_end"]
        )

    if "raw" in by_mode and "async_adacode" in by_mode:
        raw = by_mode["raw"]
        async_ada = by_mode["async_adacode"]
        comparison["async_adacode_vs_raw_pct"] = (
            async_ada["training"]["step_time_mean_s"] / raw["training"]["step_time_mean_s"] - 1.0
        ) * 100.0
        comparison["loss_end_abs_delta_raw_vs_async_adacode"] = abs(
            async_ada["training"]["loss_end"] - raw["training"]["loss_end"]
        )

    if "resident" in by_mode and "async_adacode" in by_mode:
        resident = by_mode["resident"]
        async_ada = by_mode["async_adacode"]
        comparison["async_adacode_vs_resident_pct"] = (
            async_ada["training"]["step_time_mean_s"] / resident["training"]["step_time_mean_s"] - 1.0
        ) * 100.0

    if "async_raw" in by_mode:
        stats = by_mode["async_raw"]["offload"]
        comparison["async_raw_prefetch_hit_rate"] = float(stats.get("prefetch_hit_rate", 0.0))
        comparison["async_raw_deadline_wait_ms"] = float(stats.get("deadline_wait_s", 0.0)) * 1000.0

    if "async_adacode" in by_mode:
        stats = by_mode["async_adacode"]["offload"]
        comparison["async_adacode_prefetch_hit_rate"] = float(stats.get("prefetch_hit_rate", 0.0))
        comparison["async_adacode_deadline_wait_ms"] = float(stats.get("deadline_wait_s", 0.0)) * 1000.0
        comparison["async_adacode_compression_ratio"] = float(stats["compression_ratio"])

    return comparison


def main() -> int:
    parser = argparse.ArgumentParser(description="CUDA GPU AdaCode activation-offload experiment")
    parser.add_argument(
        "--mode",
        choices=("resident", "raw", "async_raw", "adacode", "async_adacode", "both", "sync", "all"),
        default="all",
    )
    parser.add_argument("--output", default="results/cuda_adacode_offload.json")
    parser.add_argument("--html", default="results/cuda_adacode_offload.html")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--selector", choices=("adacode_topk", "contiguous_opt", "zero_aware"), default="contiguous_opt")
    parser.add_argument("--min-elements", type=int, default=256)
    parser.add_argument("--op-elements", type=int, default=262144)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--prefetch-depth", type=int, default=2)
    parser.add_argument("--codec-threads", type=int, default=0)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--no-encode-bypass", action="store_true")
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--staging-budget-mib", type=float, default=0.0)
    parser.add_argument("--event-timing", action="store_true")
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
    parser.add_argument("--bf16-fallback", choices=("auto", "native", "emulated"), default="auto")
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--skip-operators", action="store_true")
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="Deprecated no-op flag retained for CLI compatibility; artifacts write only to --output and --html.",
    )
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0:
        raise SystemExit("--steps must be >= 1 and --warmup must be >= 0")
    if args.prefetch_depth < 0 or args.codec_threads < 0 or args.max_workers < 1:
        raise SystemExit("--prefetch-depth >= 0, --codec-threads >= 0, and --max-workers >= 1 are required")

    modes = resolve_modes(args.mode)

    torch, _ = _torch()
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device is available")
    _prepare_runtime(torch)
    device = torch.device(args.device)
    warm = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    (warm * warm).sum().item()
    torch.cuda.synchronize(device)
    del warm

    emulate_bf16_linear, bf16_compute_mode = _resolve_bf16_compute_mode(torch, device, args.bf16_fallback)

    results = [
        run_case(
            args,
            mode,
            emulate_bf16_linear=emulate_bf16_linear,
            bf16_compute_mode=bf16_compute_mode,
        )
        for mode in modes
    ]
    payload: dict[str, Any] = {
        "experiment": "cuda_adacode_activation_offload",
        "codec_impl": "c++",
        "simd_backend": _simd_backend(),
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "cpu_count": os.cpu_count() or 1,
        "gpu_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "bf16_compute_mode": bf16_compute_mode,
        "selector": args.selector,
        "cases": results,
    }
    comparison = _comparison(results)
    if comparison:
        payload["comparison"] = comparison
    if not args.skip_operators and ("adacode" in modes or "async_adacode" in modes):
        payload["operator_replay"] = run_operator_replay(args)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    from scripts.render_cuda_adacode_report import write_report

    html_path = Path(args.html)
    write_report(payload, html_path)

    for case in results:
        stats = case["offload"]
        extra = ""
        if "prefetch" in case:
            pref = case["prefetch"]
            extra = (
                f", hit={pref['prefetch_hit_rate'] * 100:.1f}%"
                f", wait={pref['deadline_wait_s'] * 1000:.2f} ms"
            )
        print(
            f"{case['mode']}: gpu={case['training']['peak_gpu_allocated_bytes'] / 2**20:.1f} MiB, "
            f"host={stats['peak_host_bytes'] / 2**20:.1f} MiB, "
            f"step={case['training']['step_time_mean_s'] * 1000:.1f} ms "
            f"(p50={case['training']['step_time_p50_s'] * 1000:.1f} ms, "
            f"p95={case['training']['step_time_p95_s'] * 1000:.1f} ms), "
            f"d2h={stats['gpu_to_cpu_bytes'] / 2**20:.1f} MiB, "
            f"stored={stats['compressed_bytes'] / 2**20:.1f} MiB, "
            f"header={stats['header_bytes']} B, "
            f"CR={stats['compression_ratio']:.3f}x, "
            f"loss={case['training']['loss_end']:.4f}{extra}"
        )
    print(f"wrote {output}")
    print(f"wrote {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
