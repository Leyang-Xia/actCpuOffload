#!/usr/bin/env python3
"""Run a local CUDA activation-offload A/B/C experiment.

``resident`` leaves saved tensors on GPU, ``raw`` offloads uncompressed pinned
copies, and ``adacode`` encodes BF16 activations after the D2H copy.  The toy
model keeps this entry point independent of Transformers.  A second pass
replays synthetic operator tensors through the same hook.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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

                    (tensor,) = ctx.saved_tensors
                    ctx.sink.append(_bf16_to_u16(tensor.detach().to("cpu")))
                    return torch.zeros_like(tensor), None

            cls.impl = Capture
        return cls.impl.apply(activation, box)


class ToyTransformer:
    """Small decoder-like network that produces saved BF16 tensors."""

    def __new__(cls, vocab_size: int, hidden_size: int, layers: int) -> Any:
        torch, nn = _torch()

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(vocab_size, hidden_size)
                self.blocks = nn.ModuleList(
                    [
                        nn.ModuleDict(
                            {
                                "norm": nn.LayerNorm(hidden_size),
                                "q_proj": nn.Linear(hidden_size, hidden_size, bias=False),
                                "k_proj": nn.Linear(hidden_size, hidden_size, bias=False),
                                "v_proj": nn.Linear(hidden_size, hidden_size, bias=False),
                                "up": nn.Linear(hidden_size, hidden_size * 4, bias=False),
                                "down": nn.Linear(hidden_size * 4, hidden_size, bias=False),
                            }
                        )
                        for _ in range(layers)
                    ]
                )
                self.head = nn.Linear(hidden_size, vocab_size, bias=False)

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


def _sync_reset(torch: Any, device: Any, offloader: Any) -> None:
    torch.cuda.synchronize(device)
    offloader.reset_measurements()
    torch.cuda.reset_peak_memory_stats(device)


def run_case(args: argparse.Namespace, mode: str) -> dict[str, Any]:
    torch, _ = _torch()
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device is available")
    _prepare_runtime(torch)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    model = ToyTransformer(args.vocab_size, args.hidden_size, args.layers).to(device=device, dtype=torch.bfloat16)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)
    inputs = torch.randint(args.vocab_size, (args.batch_size, args.seq_len), device=device)
    labels = torch.randint(args.vocab_size, (args.batch_size, args.seq_len), device=device)
    from act_cpu_offload.offload import CudaAdaCodeOffload

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    losses: list[float] = []
    step_times: list[float] = []
    with CudaAdaCodeOffload(
        model,
        mode=mode,
        selector=args.selector,
        min_elements=args.min_elements,
        pin_memory=not args.no_pin_memory,
    ) as offloader:
        for step in range(args.warmup + args.steps):
            optimizer.zero_grad(set_to_none=True)
            if step == args.warmup:
                _sync_reset(torch, device, offloader)
            start = time.perf_counter()
            loss = model(inputs, labels)
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            if step >= args.warmup:
                losses.append(float(loss.detach().float().cpu()))
                step_times.append(elapsed)
        if offloader.stats.packed_tensors != offloader.stats.unpacked_tensors:
            raise RuntimeError(f"{mode} packed/unpacked mismatch: {offloader.stats.as_dict()}")

    peak_bytes = int(torch.cuda.max_memory_allocated(device))
    result = {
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
        },
        "training": {
            "loss_start": losses[0],
            "loss_end": losses[-1],
            "step_time_mean_s": sum(step_times) / len(step_times),
            "peak_gpu_allocated_bytes": peak_bytes,
            "peak_gpu_allocated_gib": peak_bytes / (1024**3),
        },
        "offload": offloader.stats.as_dict(),
    }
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
    return comparison


def main() -> int:
    parser = argparse.ArgumentParser(description="CUDA GPU AdaCode activation-offload experiment")
    parser.add_argument("--mode", choices=("resident", "raw", "adacode", "both", "all"), default="all")
    parser.add_argument("--output", default="results/cuda_adacode_offload.json")
    parser.add_argument("--html", default="docs/cuda_adacode_offload.html")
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
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--skip-operators", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0:
        raise SystemExit("--steps must be >= 1 and --warmup must be >= 0")

    if args.mode == "all":
        modes = ("resident", "raw", "adacode")
    elif args.mode == "both":
        modes = ("raw", "adacode")
    else:
        modes = (args.mode,)

    torch, _ = _torch()
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device is available")
    _prepare_runtime(torch)
    device = torch.device(args.device)
    warm = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    (warm @ warm).sum().item()
    torch.cuda.synchronize(device)
    del warm
    results = [run_case(args, mode) for mode in modes]
    payload: dict[str, Any] = {
        "experiment": "cuda_adacode_activation_offload",
        "codec_impl": "c++",
        "simd_backend": _simd_backend(),
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(torch.device(args.device)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "selector": args.selector,
        "cases": results,
    }
    comparison = _comparison(results)
    if comparison:
        payload["comparison"] = comparison
    if not args.skip_operators and "adacode" in modes:
        payload["operator_replay"] = run_operator_replay(args)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    from scripts.render_cuda_adacode_report import write_report

    html_path = Path(args.html)
    write_report(payload, html_path)
    archive = ROOT / "docs" / "cuda_adacode_offload.json"
    if archive.resolve() != output.resolve():
        archive.write_text(output.read_text(encoding="utf-8"), encoding="utf-8")

    for case in results:
        stats = case["offload"]
        print(
            f"{case['mode']}: gpu={case['training']['peak_gpu_allocated_bytes'] / 2**20:.1f} MiB, "
            f"host={stats['peak_host_bytes'] / 2**20:.1f} MiB, "
            f"step={case['training']['step_time_mean_s'] * 1000:.1f} ms, "
            f"d2h={stats['gpu_to_cpu_bytes'] / 2**20:.1f} MiB, "
            f"stored={stats['compressed_bytes'] / 2**20:.1f} MiB, "
            f"header={stats['header_bytes']} B, "
            f"CR={stats['compression_ratio']:.3f}x, "
            f"loss={case['training']['loss_end']:.4f}"
        )
    print(f"wrote {output}")
    print(f"wrote {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
