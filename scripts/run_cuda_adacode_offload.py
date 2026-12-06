#!/usr/bin/env python3
"""Run a local CUDA activation-offload A/B experiment.

The toy model keeps this entry point independent of Transformers and model
downloads.  Replace ``ToyTransformer`` with a project model to reuse the same
``CudaAdaCodeOffload`` hook in a larger experiment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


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


class ToyTransformer:
    """Small decoder-like network that produces realistic saved BF16 tensors."""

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
                loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1))
                return loss

        return Model()


def run_case(args: argparse.Namespace, mode: str) -> dict[str, Any]:
    torch, _ = _torch()
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device is available")
    torch.manual_seed(args.seed)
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
        for _step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            start = time.perf_counter()
            loss = model(inputs, labels)
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize(device)
            losses.append(float(loss.detach().float().cpu()))
            step_times.append(time.perf_counter() - start)

    peak_bytes = int(torch.cuda.max_memory_allocated(device))
    result = {
        "mode": mode,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "config": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "hidden_size": args.hidden_size,
            "layers": args.layers,
            "selector": args.selector,
            "min_elements": args.min_elements,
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


def main() -> int:
    parser = argparse.ArgumentParser(description="CUDA GPU AdaCode activation-offload A/B experiment")
    parser.add_argument("--mode", choices=("raw", "adacode", "both"), default="both")
    parser.add_argument("--output", default="results/cuda_adacode_offload.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--selector", choices=("adacode_topk", "contiguous_opt", "zero_aware"), default="contiguous_opt")
    parser.add_argument("--min-elements", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-pin-memory", action="store_true")
    args = parser.parse_args()

    modes = ("raw", "adacode") if args.mode == "both" else (args.mode,)
    results = [run_case(args, mode) for mode in modes]
    payload: dict[str, Any] = {"experiment": "cuda_adacode_activation_offload", "cases": results}
    if len(results) == 2:
        raw, compressed = results
        payload["comparison"] = {
            "peak_gpu_delta_gib": raw["training"]["peak_gpu_allocated_gib"] - compressed["training"]["peak_gpu_allocated_gib"],
            "step_time_overhead_pct": (compressed["training"]["step_time_mean_s"] / raw["training"]["step_time_mean_s"] - 1.0) * 100.0,
            "loss_end_abs_delta": abs(compressed["training"]["loss_end"] - raw["training"]["loss_end"]),
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    for case in results:
        stats = case["offload"]
        print(
            f"{case['mode']}: peak={case['training']['peak_gpu_allocated_gib']:.3f} GiB, "
            f"step={case['training']['step_time_mean_s']:.3f}s, "
            f"offload={stats['gpu_to_cpu_bytes'] / 2**20:.1f} MiB, "
            f"stored={stats['compressed_bytes'] / 2**20:.1f} MiB, "
            f"CR={stats['compression_ratio']:.3f}x"
        )
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
