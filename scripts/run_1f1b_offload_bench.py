"""Single-GPU 1F1B pipeline offload benchmark using Phase 1 ChunkCodecSession."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time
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


class _CpuFakeEvent:
    def __init__(self, *, completed: bool = True) -> None:
        self.completed = completed


class _CpuFakeStream:
    pass


class _NoOpCtx:
    def __enter__(self) -> "_NoOpCtx":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        return None


class _CpuSimulatedCudaBackend:
    """CPU-compatible backend matching the ChunkCodecSession backend protocol for non-CUDA smoke runs."""

    def __init__(self) -> None:
        import torch

        self.torch = torch
        self._stream = _CpuFakeStream()

    def require_cuda(self) -> None:
        return None

    def is_cuda_tensor(self, tensor: Any) -> bool:
        return isinstance(tensor, self.torch.Tensor)

    def is_bf16(self, tensor: Any) -> bool:
        return tensor.dtype == self.torch.bfloat16

    def current_stream(self, device: Any) -> _CpuFakeStream:
        del device
        return self._stream

    def create_stream(self, device: Any) -> _CpuFakeStream:
        del device
        return _CpuFakeStream()

    def create_event(self) -> _CpuFakeEvent:
        return _CpuFakeEvent(completed=True)

    def device_context(self, device: Any) -> _NoOpCtx:
        del device
        return _NoOpCtx()

    def stream_context(self, stream: Any) -> _NoOpCtx:
        del stream
        return _NoOpCtx()

    def empty_pinned(self, shape: tuple[int, ...], dtype: Any, pin_memory: bool) -> Any:
        del pin_memory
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
        del stream, event

    def record_event(self, event: Any, stream: Any) -> None:
        del stream
        event.completed = True

    def event_query(self, event: Any) -> bool:
        return event.completed

    def event_synchronize(self, event: Any) -> None:
        event.completed = True

    def event_elapsed_s(self, start_event: Any, end_event: Any) -> float:
        del start_event, end_event
        return 0.0

    def stream_synchronize(self, stream: Any) -> None:
        del stream

    def saved_tensors_hooks(self, pack: Any, unpack: Any) -> Any:
        return self.torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def _build_pipeline_stages(
    torch: Any,
    *,
    stages: int,
    layers_per_stage: int,
    hidden_size: int,
    vocab_size: int,
    emulate_bf16_linear: bool,
) -> Any:
    import torch.nn as nn

    linear_cls = BF16EmulatedLinear if emulate_bf16_linear else nn.Linear

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(hidden_size)
            self.q_proj = linear_cls(hidden_size, hidden_size, bias=False)
            self.k_proj = linear_cls(hidden_size, hidden_size, bias=False)
            self.v_proj = linear_cls(hidden_size, hidden_size, bias=False)
            self.up = linear_cls(hidden_size, hidden_size * 4, bias=False)
            self.down = linear_cls(hidden_size * 4, hidden_size, bias=False)

        def forward(self, hidden: Any) -> Any:
            normed = self.norm(hidden)
            attn = self.q_proj(normed) + self.k_proj(normed) + self.v_proj(normed)
            mlp = self.down(torch.nn.functional.silu(self.up(normed)))
            return hidden + attn + mlp

    class Stage(nn.Module):
        def __init__(self, *, is_first: bool, is_last: bool) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_size) if is_first else None
            self.blocks = nn.ModuleList([Block() for _ in range(layers_per_stage)])
            self.head = linear_cls(hidden_size, vocab_size, bias=False) if is_last else None

        def forward(self, x: Any, labels: Any = None) -> Any:
            h = self.embed(x) if self.embed is not None else x
            for block in self.blocks:
                h = block(h)
            if self.head is not None:
                logits = self.head(h)
                assert labels is not None
                return torch.nn.functional.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                )
            return h

    return nn.ModuleList(
        [
            Stage(is_first=(idx == 0), is_last=(idx == stages - 1))
            for idx in range(stages)
        ]
    )


def _group_key(stage_idx: int, mb_idx: int) -> tuple[int, int, int, int, str]:
    return (stage_idx, 0, mb_idx, 0, f"stage{stage_idx}")


def run_1f1b_mode(
    args: argparse.Namespace,
    mode: str,
    *,
    device: Any,
    use_cuda: bool,
    emulate_bf16_linear: bool,
) -> dict[str, Any]:
    import torch
    from act_cpu_offload.offload.chunk_session import ChunkCodecSession

    if use_cuda:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    else:
        torch.manual_seed(args.seed)

    stages_mod = _build_pipeline_stages(
        torch,
        stages=args.stages,
        layers_per_stage=args.layers_per_stage,
        hidden_size=args.hidden_size,
        vocab_size=args.vocab_size,
        emulate_bf16_linear=emulate_bf16_linear,
    ).to(device=device, dtype=torch.bfloat16)

    optimizer = torch.optim.SGD(stages_mod.parameters(), lr=args.learning_rate)

    micro_inputs = [
        torch.randint(args.vocab_size, (args.batch_size, args.seq_len), device=device)
        for _ in range(args.microbatches)
    ]
    micro_labels = [
        torch.randint(args.vocab_size, (args.batch_size, args.seq_len), device=device)
        for _ in range(args.microbatches)
    ]

    backend = None if use_cuda else _CpuSimulatedCudaBackend()
    staging_budget_bytes = int(max(0.0, args.staging_budget_mib) * 1024 * 1024)
    raw_quota_bytes = int(max(0.0, args.raw_quota_mib) * 1024 * 1024)

    nt_store_policy = _resolve_nt_store_policy(args)
    nt_store_llc_bytes = int(max(0.0, float(getattr(args, "nt_store_llc_mib", 0.0))) * 1024 * 1024)
    session = ChunkCodecSession(
        mode=mode,
        selector=args.selector,
        min_elements=args.min_elements,
        pin_memory=use_cuda and (not args.no_pin_memory),
        codec_threads=args.codec_threads,
        staging_budget_bytes=staging_budget_bytes,
        raw_quota_bytes=raw_quota_bytes,
        enable_event_timing=args.event_timing,
        nt_store_policy=nt_store_policy,
        nt_store_llc_bytes=nt_store_llc_bytes,
        _backend=backend,
    )
    session.register_module(stages_mod)

    step_losses: list[float] = []
    step_times: list[float] = []
    num_stages = args.stages
    num_mbs = args.microbatches
    warmup_mbs = min(num_mbs, max(1, num_stages - 1))
    slack_s = float(args.slack_ms) / 1000.0 if args.slack_ms > 0 else None

    def run_mb_forward(
        mb_idx: int,
        stage_inputs: dict[tuple[int, int], Any],
        stage_outputs: dict[tuple[int, int], Any],
        mb_losses: dict[int, Any],
    ) -> None:
        cur = micro_inputs[mb_idx]
        for s in range(num_stages):
            gk = _group_key(s, mb_idx)
            inp = cur if s == 0 else cur.detach().requires_grad_(True)
            stage_inputs[(s, mb_idx)] = inp
            with session.capture_forward_group(gk, slack_s=slack_s):
                if s == num_stages - 1:
                    out = stages_mod[s](inp, micro_labels[mb_idx])
                else:
                    out = stages_mod[s](inp)
            stage_outputs[(s, mb_idx)] = out
            cur = out
        mb_losses[mb_idx] = cur / float(num_mbs)

    def run_mb_backward(
        mb_idx: int,
        stage_inputs: dict[tuple[int, int], Any],
        stage_outputs: dict[tuple[int, int], Any],
        mb_losses: dict[int, Any],
        next_bwd_mb: int | None,
    ) -> None:
        if next_bwd_mb is not None:
            session.pre_reload_group(_group_key(num_stages - 1, next_bwd_mb), deadline_ms=1.0)
        grad_out: Any = None
        for s in range(num_stages - 1, -1, -1):
            gk = _group_key(s, mb_idx)
            if s > 0:
                session.pre_reload_group(_group_key(s - 1, mb_idx), deadline_ms=0.5)
            session.bulk_reload_group(gk)
            if s == num_stages - 1:
                loss_node = mb_losses.pop(mb_idx)
                loss_node.backward()
                inp = stage_inputs.pop((s, mb_idx))
                grad_out = inp.grad
            else:
                out = stage_outputs.pop((s, mb_idx))
                inp = stage_inputs.pop((s, mb_idx))
                if s == 0:
                    torch.autograd.backward(out, grad_out)
                else:
                    torch.autograd.backward(out, grad_out)
                    grad_out = inp.grad
            stage_outputs.pop((s, mb_idx), None)
            session.on_group_commit_backward(gk)

    stats: dict[str, Any] | None = None
    try:
        with session:
            for step in range(args.warmup + args.steps):
                optimizer.zero_grad(set_to_none=True)
                if step == args.warmup:
                    if use_cuda:
                        torch.cuda.synchronize(device)
                        torch.cuda.reset_peak_memory_stats(device)
                    if step > 0:
                        session.post_warmup_callback()
                    session.reset_measurements()

                t0 = time.perf_counter()
                stage_inputs: dict[tuple[int, int], Any] = {}
                stage_outputs: dict[tuple[int, int], Any] = {}
                mb_losses: dict[int, Any] = {}
                total_loss = 0.0

                # Warmup forwards keeping warmup_mbs microbatches in flight
                for mb in range(warmup_mbs):
                    run_mb_forward(mb, stage_inputs, stage_outputs, mb_losses)
                    total_loss += float(mb_losses[mb].detach().float().cpu())

                # Steady-state 1F1B (one backward, one forward)
                for fwd_mb in range(warmup_mbs, num_mbs):
                    bwd_mb = fwd_mb - warmup_mbs
                    next_bwd = (bwd_mb + 1) if (bwd_mb + 1 < fwd_mb) else None
                    run_mb_backward(bwd_mb, stage_inputs, stage_outputs, mb_losses, next_bwd)
                    run_mb_forward(fwd_mb, stage_inputs, stage_outputs, mb_losses)
                    total_loss += float(mb_losses[fwd_mb].detach().float().cpu())

                # Cooldown backwards
                for bwd_mb in range(num_mbs - warmup_mbs, num_mbs):
                    next_bwd = (bwd_mb + 1) if (bwd_mb + 1 < num_mbs) else None
                    run_mb_backward(bwd_mb, stage_inputs, stage_outputs, mb_losses, next_bwd)

                optimizer.step()
                if use_cuda:
                    torch.cuda.synchronize(device)
                session.end_step()
                elapsed = time.perf_counter() - t0
                if step >= args.warmup:
                    step_losses.append(total_loss)
                    step_times.append(elapsed)
            # Snapshot runtime counters before the context manager closes the
            # session: __exit__ calls close(), which drops the native arena and
            # staging pool and nulls host_store, so a later stats() call reports
            # zero peak residency and pool reuse telemetry.
            stats = session.stats()
    finally:
        session.close()

    if stats is None:
        raise RuntimeError("ChunkCodecSession ended without a statistics snapshot")
    gpu_peak = int(torch.cuda.max_memory_allocated(device)) if use_cuda else 0
    return {
        "mode": mode,
        "loss": step_losses[-1],
        "mean_step_s": statistics.fmean(step_times),
        "gpu_peak_bytes": gpu_peak,
        "host_peak_bytes": int(stats["peak_host_bytes"]),
        "compression_ratio": float(stats["compression_ratio"]),
        "stats": stats,
    }


def _resolve_modes(arg: str) -> list[str]:
    if arg == "all":
        return ["resident", "raw", "adacode_strict", "adacode_deadline"]
    return [m.strip() for m in arg.split(",") if m.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-GPU 1F1B Phase 1 offload benchmark")
    parser.add_argument("--mode", default="all")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument("--microbatches", type=int, default=8)
    parser.add_argument("--layers-per-stage", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--selector", default="contiguous_opt")
    parser.add_argument("--min-elements", type=int, default=256)
    parser.add_argument("--codec-threads", type=int, default=0)
    parser.add_argument("--staging-budget-mib", type=float, default=128.0)
    parser.add_argument("--raw-quota-mib", type=float, default=64.0)
    parser.add_argument("--slack-ms", type=float, default=2.0)
    parser.add_argument("--bf16-fallback", choices=("auto", "native", "emulated"), default="auto")
    parser.add_argument("--no-pin-memory", action="store_true")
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
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    import torch

    if args.device == "auto":
        use_cuda = torch.cuda.is_available()
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        use_cuda = True
    else:
        use_cuda = False

    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        emulate_bf16_linear, bf16_mode = _resolve_bf16_compute_mode(torch, device, args.bf16_fallback)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        emulate_bf16_linear = True
        bf16_mode = "emulated_cpu"
        gpu_name = "cpu_simulated"

    modes = _resolve_modes(args.mode)
    cases = [
        run_1f1b_mode(
            args,
            mode,
            device=device,
            use_cuda=use_cuda,
            emulate_bf16_linear=emulate_bf16_linear,
        )
        for mode in modes
    ]

    resident_loss = next((c["loss"] for c in cases if c["mode"] == "resident"), cases[0]["loss"])
    print(f"1F1B Benchmark (device={gpu_name}, P={args.stages}, M={args.microbatches}, bf16={bf16_mode})")
    print(
        f"{'mode':18s} {'step_s':>9s} {'gpu_mib':>9s} {'host_mib':>9s} "
        f"{'ratio':>7s} {'loss_delta':>12s} {'dedup':>7s}"
    )
    for case in cases:
        delta = abs(case["loss"] - resident_loss)
        case["loss_delta_vs_resident"] = delta
        gpu_mib = case["gpu_peak_bytes"] / (1024 * 1024)
        host_mib = case["host_peak_bytes"] / (1024 * 1024)
        print(
            f"{case['mode']:18s} {case['mean_step_s']:9.4f} {gpu_mib:9.2f} {host_mib:9.2f} "
            f"{case['compression_ratio']:7.2f} {delta:12.6g} {case['stats']['dedup_hits']:7d}"
        )

    nt_store_policy = _resolve_nt_store_policy(args)
    use_nt_stores = nt_store_policy == "on"
    payload = {
        "experiment": "1f1b_chunk_codec_session",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "device": gpu_name,
        "bf16_compute_mode": bf16_mode,
        "stages": args.stages,
        "microbatches": args.microbatches,
        "config": {
            "layers_per_stage": args.layers_per_stage,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "hidden_size": args.hidden_size,
            "vocab_size": args.vocab_size,
            "warmup": args.warmup,
            "steps": args.steps,
            "codec_threads": args.codec_threads,
            "staging_budget_mib": args.staging_budget_mib,
            "raw_quota_mib": args.raw_quota_mib,
            "slack_ms": args.slack_ms,
            "nt_store_policy": nt_store_policy,
            "nt_store_llc_mib": float(getattr(args, "nt_store_llc_mib", 0.0)),
            "use_nt_stores": use_nt_stores,
            "event_timing": bool(args.event_timing),
        },
        "cases": cases,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
