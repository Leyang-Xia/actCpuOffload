#!/usr/bin/env python3
"""Drive upstream Megatron-Core fine-grained activation offloading without TE.

Phase 1 of the AdaCode port has to hang a compressed host store on a real
``PipelineOffloadManager`` / ``ChunkOffloadHandler`` lifecycle.  The only
Transformer Engine dependency in that lifecycle is a boolean flag toggled by
``PipelineOffloadManager.__enter__``/``__exit__``, so the lifecycle can be
exercised with a stub module instead of a Transformer Engine source build.

This harness is the baseline half of the seam work: it proves the upstream
lifecycle runs and reports where the host-side store is swapped, so the
compressed-store adapter can later be dropped into the same two methods.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import types
from typing import Any


def _install_te_cpu_offload_stub() -> None:
    """Register a minimal ``megatron.core.extensions.transformer_engine`` stub.

    ``PipelineOffloadManager.__enter__`` imports this module only to flip
    ``CPUOffloadEnabled``; no TE kernel is involved in the offload lifecycle
    itself, so a stub keeps the seam runnable without a TE build.
    """
    import megatron.core.extensions as extensions

    te_pkg = types.ModuleType("megatron.core.extensions.transformer_engine")
    cpu_offload = types.ModuleType("megatron.core.extensions.transformer_engine.cpu_offload")
    cpu_offload.CPUOffloadEnabled = False
    te_pkg.cpu_offload = cpu_offload
    sys.modules[te_pkg.__name__] = te_pkg
    sys.modules[cpu_offload.__name__] = cpu_offload
    extensions.transformer_engine = te_pkg


def _init_distributed() -> None:
    """Bring up a 1-rank process group; FGAO asserts it is initialized."""
    import torch

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl", rank=0, world_size=1)
    from megatron.core import parallel_state

    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1
    )


def _build_model(torch: Any, args: argparse.Namespace, device: Any) -> Any:
    """Toy model whose blocks mirror Megatron's group start/commit placement."""
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self, hidden: int) -> None:
            super().__init__()
            self.attn_norm = nn.LayerNorm(hidden)
            self.qkv = nn.Linear(hidden, hidden * 3, bias=False)
            self.attn_proj = nn.Linear(hidden * 3, hidden, bias=False)
            self.mlp_norm = nn.LayerNorm(hidden)
            self.up = nn.Linear(hidden, hidden * 4, bias=False)
            self.down = nn.Linear(hidden * 4, hidden, bias=False)

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(args.vocab_size, args.hidden_size)
            self.blocks = nn.ModuleList([Block(args.hidden_size) for _ in range(args.layers)])
            self.head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

        def forward(self, input_ids: Any, labels: Any, offload: bool) -> Any:
            from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
                PipelineOffloadManager,
                fine_grained_offloading_group_offload,
                fine_grained_offloading_group_start,
            )

            mgr = PipelineOffloadManager.get_instance()

            def group(name: str, fn: Any, x: Any) -> Any:
                # Same placement as TransformerLayer: group start opens the
                # saved-tensor hooks, commit closes the group and issues D2H.
                if not offload:
                    return fn(x)
                x = fine_grained_offloading_group_start(x, name)
                with mgr:
                    x = fn(x)
                return fine_grained_offloading_group_offload(x, name)

            hidden = self.embed(input_ids)
            for block in self.blocks:
                # Group names repeat across layers exactly as Megatron's
                # per-module offload names do; post_warmup_callback keeps one
                # group per distinct name on GPU as the reload margin.
                hidden = group("attn_norm", block.attn_norm, hidden)
                hidden = group(
                    "qkv_linear", lambda x: block.attn_proj(block.qkv(x)), hidden
                )
                hidden = group(
                    "mlp_norm",
                    lambda x: x + block.down(torch.nn.functional.silu(block.up(block.mlp_norm(x)))),
                    hidden,
                )
            logits = self.head(hidden)
            return torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1)
            )

    return Model().to(device=device, dtype=torch.bfloat16)


def run(args: argparse.Namespace, *, offload: bool) -> dict[str, Any]:
    import torch

    from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
        PipelineOffloadManager,
    )

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = _build_model(torch, args, device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)
    inputs = torch.randint(args.vocab_size, (args.batch_size, args.seq_len), device=device)
    labels = torch.randint(args.vocab_size, (args.batch_size, args.seq_len), device=device)

    mgr = PipelineOffloadManager.get_instance()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    losses: list[float] = []
    step_times: list[float] = []
    for step in range(args.warmup + args.steps):
        optimizer.zero_grad(set_to_none=True)
        if offload:
            mgr.init_model_chunk_offload_handler(
                0, 1, None, args.min_offloaded_tensor_size, 0, 1.0
            )
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        loss = model(inputs, labels, offload)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        if offload:
            # Mirrors schedules.py::_reset_activation_offload at the step boundary.
            mgr.reset()
        if step >= args.warmup:
            losses.append(float(loss.detach().float().cpu()))
            step_times.append(elapsed)

    summary = mgr.offload_summary_bytes if offload else {}
    return {
        "mode": "fgao" if offload else "resident",
        "loss_end": losses[-1] if losses else None,
        "step_time_mean_s": sum(step_times) / max(1, len(step_times)),
        "step_times_s": step_times,
        "gpu_peak_mib": int(torch.cuda.max_memory_allocated(device)) / (1024 * 1024),
        "offload_summary_bytes": dict(summary),
        "offload_total_bytes": mgr.offload_summary_total_bytes if offload else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--min-offloaded-tensor-size", type=int, default=1024)
    parser.add_argument("--mode", choices=("resident", "fgao", "both"), default="both")
    args = parser.parse_args()

    _install_te_cpu_offload_stub()
    _init_distributed()

    results = []
    for offload in ((False, True) if args.mode == "both" else (args.mode == "fgao",)):
        results.append(run(args, offload=offload))

    header = f"{'mode':10s} {'step_ms':>9s} {'gpu_mib':>9s} {'offload_mib':>12s}  loss_end"
    print(header)
    print("-" * len(header))
    for res in results:
        print(
            f"{res['mode']:10s} {res['step_time_mean_s'] * 1000:9.2f} "
            f"{res['gpu_peak_mib']:9.1f} {res['offload_total_bytes'] / 2**20:12.1f}  "
            f"{res['loss_end']}"
        )

    if len(results) == 2:
        delta = abs(results[0]["loss_end"] - results[1]["loss_end"])
        print(f"\nloss_end abs delta resident vs fgao: {delta}")
        if delta > 0.0:
            print("FAIL: offloaded run diverged from resident")
            return 1
        if results[1]["offload_total_bytes"] <= 0:
            print("FAIL: FGAO recorded no offloaded bytes")
            return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
