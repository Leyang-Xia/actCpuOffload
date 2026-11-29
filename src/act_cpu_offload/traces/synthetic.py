"""Deterministic synthetic BF16 activation tensors and LIFO/1F1B lifecycle traces."""

from __future__ import annotations

from array import array
import random

from ..analysis.bf16 import pack_bf16
from .schema import ActivationRecord, LifecycleTrace

SUPPORTED_OPERATORS = (
    "rmsnorm",
    "qkv_proj",
    "mlp_up",
    "swiglu",
    "residual_add",
    "relu_sparse",
    "moe_expert",
    "incompressible_noise",
)


def _sample_discrete(rng: random.Random, weights_and_exps: list[tuple[int, int]]) -> list[int]:
    """Build a 1000-entry lookup table for O(1) deterministic exponent sampling."""
    table: list[int] = []
    for w, exp in weights_and_exps:
        table.extend([exp] * w)
    return table


def generate_synthetic_bf16_tensor(
    op_type: str,
    num_elements: int,
    seed: int = 0,
    step: int = 0,
    jump_at_step: int | None = None,
) -> array:
    """Generate realistic synthetic BF16 uint16 tensor buffers per operator type."""
    if op_type not in SUPPORTED_OPERATORS:
        raise ValueError(f"Unsupported operator {op_type!r}; choose from {SUPPORTED_OPERATORS}")

    rng = random.Random(seed + step * 9973)
    out = array("H", [0]) * num_elements
    if num_elements == 0:
        return out

    if op_type == "incompressible_noise":
        randbits = rng.getrandbits
        for i in range(num_elements):
            out[i] = randbits(16)
        return out

    drift = (step // 6)
    if jump_at_step is not None and step >= jump_at_step:
        drift += 5

    if op_type == "rmsnorm":
        table = _sample_discrete(
            rng,
            [(40, 125 + drift), (180, 126 + drift), (460, 127 + drift), (240, 128 + drift), (65, 129 + drift), (15, 123 + drift)],
        )
    elif op_type == "qkv_proj":
        table = _sample_discrete(
            rng,
            [(20, 123 + drift), (110, 124 + drift), (250, 125 + drift), (330, 126 + drift), (210, 127 + drift), (65, 128 + drift), (15, 130 + drift)],
        )
    elif op_type == "mlp_up":
        table = _sample_discrete(
            rng,
            [(15, 122 + drift), (80, 123 + drift), (185, 124 + drift), (275, 125 + drift), (240, 126 + drift), (140, 127 + drift), (45, 128 + drift), (20, 130 + drift)],
        )
    elif op_type == "swiglu":
        table = _sample_discrete(
            rng,
            [(25, 120 + drift), (75, 122 + drift), (145, 123 + drift), (235, 124 + drift), (250, 125 + drift), (165, 126 + drift), (75, 127 + drift), (30, 129 + drift)],
        )
    elif op_type == "residual_add":
        # Wider 11-exponent span to highlight 4-bit short code crossover (>12.5% q3-q4).
        table = _sample_discrete(
            rng,
            [
                (60, 122 + drift), (95, 123 + drift), (120, 124 + drift), (135, 125 + drift),
                (140, 126 + drift), (135, 127 + drift), (120, 128 + drift), (95, 129 + drift),
                (60, 130 + drift), (25, 131 + drift), (15, 132 + drift),
            ],
        )
    elif op_type == "relu_sparse":
        # Bimodal: 52% exact zero (exp=0, mant=0), 46% concentrated in 124..128, 2% outliers.
        table = _sample_discrete(
            rng,
            [(520, 0), (110, 124 + drift), (160, 125 + drift), (130, 126 + drift), (60, 127 + drift), (12, 130 + drift), (8, 132 + drift)],
        )
    else:  # moe_expert
        # Skewed with upper outlier spike (exp=133) that traps Top-K window selectors.
        table = _sample_discrete(
            rng,
            [(75, 123 + drift), (185, 124 + drift), (310, 125 + drift), (235, 126 + drift), (105, 127 + drift), (55, 133 + drift), (20, 134 + drift), (15, 121 + drift)],
        )

    tlen = len(table)
    randrange = rng.randrange
    for i in range(num_elements):
        exp = table[randrange(tlen)] & 0xFF
        if exp == 0:
            out[i] = 0x0000 if randrange(8) != 0 else 0x8000
        else:
            sign = randrange(2)
            mant = randrange(128)
            out[i] = pack_bf16(sign, exp, mant)
    return out


_OP_PROFILE_CR = {
    "rmsnorm": (1.51, 2.05, 0.992, 0.01),
    "qkv_proj": (1.44, 2.48, 0.975, 0.01),
    "mlp_up": (1.38, 2.86, 0.945, 0.02),
    "swiglu": (1.36, 3.12, 0.910, 0.03),
    "residual_add": (1.32, 3.45, 0.885, 0.01),
}


def generate_lifecycle_trace(
    schedule_mode: str = "1f1b",
    num_layers: int = 12,
    num_microbatches: int = 4,
    step_count: int = 2,
    hidden_size: int = 4096,
    seq_len: int = 4096,
    batch_size: int = 1,
    seed: int = 42,
) -> LifecycleTrace:
    """Generate a synthetic multi-step LIFO or 1F1B activation offload trace."""
    if schedule_mode not in {"lifo", "1f1b"}:
        raise ValueError(f"Unsupported schedule_mode {schedule_mode!r}; expected 'lifo' or '1f1b'")

    rng = random.Random(seed)
    ops = ("rmsnorm", "qkv_proj", "mlp_up", "swiglu", "residual_add")
    elem_count = batch_size * seq_len * hidden_size
    raw_bytes = elem_count * 2
    records: list[ActivationRecord] = []

    fwd_layer_ms = 5.5
    bwd_layer_ms = 11.0
    step_gap_ms = 12.0
    effective_mb = 1 if schedule_mode == "lifo" else num_microbatches
    op_fwd_step = fwd_layer_ms / len(ops)
    op_bwd_step = bwd_layer_ms / len(ops)

    clock_base = 0.0
    for step in range(step_count):
        if schedule_mode == "lifo":
            mb_total_fwd = num_layers * fwd_layer_ms + 2.0
            mb_total_bwd = num_layers * bwd_layer_ms
            for layer in range(num_layers):
                for op_idx, op_type in enumerate(ops):
                    base_cr, exp_ent, r7_cov, z_ratio = _OP_PROFILE_CR[op_type]
                    jitter = rng.uniform(-0.03, 0.03)
                    cr = max(1.02, base_cr + jitter)
                    comp_bytes = int(raw_bytes / cr)
                    t_prod = clock_base + layer * fwd_layer_ms + op_idx * op_fwd_step
                    t_offload = t_prod + 0.15
                    t_need = clock_base + mb_total_fwd + (num_layers - 1 - layer) * bwd_layer_ms + (len(ops) - 1 - op_idx) * op_bwd_step
                    t_prefetch = max(t_offload + 0.2, t_need - 2.0)
                    t_free = t_need + 0.5
                    records.append(
                        ActivationRecord(
                            tensor_id=f"s{step}_mb0_l{layer}_{op_type}",
                            step=step,
                            layer_idx=layer,
                            op_type=op_type,
                            microbatch_id=0,
                            rank=0,
                            numa_node=0,
                            shape=[batch_size, seq_len, hidden_size],
                            dtype="bfloat16",
                            raw_bytes=raw_bytes,
                            compressed_bytes=comp_bytes,
                            allocated_bytes=raw_bytes,
                            t_produce_ms=round(t_prod, 4),
                            t_offload_ms=round(t_offload, 4),
                            t_prefetch_ms=round(t_prefetch, 4),
                            t_need_ms=round(t_need, 4),
                            t_free_ms=round(t_free, 4),
                            exp_entropy=round(exp_ent, 4),
                            range7_coverage=round(r7_cov, 4),
                            zero_ratio=z_ratio,
                            codebook_version=1 + step // 2,
                        )
                    )
            clock_base += mb_total_fwd + mb_total_bwd + step_gap_ms
        else:
            # 1F1B pipeline-parallel style: warmup microbatches stay alive across interleaved fwd/bwd.
            mb_fwd_duration = num_layers * fwd_layer_ms
            mb_bwd_duration = num_layers * bwd_layer_ms
            mb_stagger = mb_fwd_duration
            max_end = 0.0
            for mb in range(effective_mb):
                mb_fwd_start = clock_base + mb * mb_stagger
                # Warmup microbatches stay resident until their sequential backward turns,
                # breaking strict LIFO when mb=0 frees before mb=1..P-1.
                mb_bwd_start = clock_base + effective_mb * mb_fwd_duration + 2.0 + mb * mb_bwd_duration
                for layer in range(num_layers):
                    for op_idx, op_type in enumerate(ops):
                        base_cr, exp_ent, r7_cov, z_ratio = _OP_PROFILE_CR[op_type]
                        # Inject occasional harder-to-compress swiglu/residual tensors.
                        if op_type == "residual_add" and rng.random() < 0.2:
                            cr = rng.uniform(0.95, 1.05)
                        else:
                            cr = max(1.02, base_cr + rng.uniform(-0.04, 0.04))
                        comp_bytes = min(raw_bytes, int(raw_bytes / cr)) if cr >= 1.0 else raw_bytes
                        t_prod = mb_fwd_start + layer * fwd_layer_ms + op_idx * op_fwd_step
                        t_offload = t_prod + 0.15
                        t_need = mb_bwd_start + (num_layers - 1 - layer) * bwd_layer_ms + (len(ops) - 1 - op_idx) * op_bwd_step
                        t_prefetch = max(t_offload + 0.2, t_need - 2.0)
                        t_free = t_need + 0.5
                        max_end = max(max_end, t_free)
                        records.append(
                            ActivationRecord(
                                tensor_id=f"s{step}_mb{mb}_l{layer}_{op_type}",
                                step=step,
                                layer_idx=layer,
                                op_type=op_type,
                                microbatch_id=mb,
                                rank=0,
                                numa_node=0,
                                shape=[batch_size, seq_len, hidden_size],
                                dtype="bfloat16",
                                raw_bytes=raw_bytes,
                                compressed_bytes=comp_bytes,
                                allocated_bytes=raw_bytes,
                                t_produce_ms=round(t_prod, 4),
                                t_offload_ms=round(t_offload, 4),
                                t_prefetch_ms=round(t_prefetch, 4),
                                t_need_ms=round(t_need, 4),
                                t_free_ms=round(t_free, 4),
                                exp_entropy=round(exp_ent, 4),
                                range7_coverage=round(r7_cov, 4),
                                zero_ratio=z_ratio,
                                codebook_version=1 + step // 2,
                            )
                        )
            clock_base = max_end + step_gap_ms

    records.sort(key=lambda r: (r.t_offload_ms, r.layer_idx, r.microbatch_id))
    return LifecycleTrace(
        metadata={
            "schedule_mode": schedule_mode,
            "num_layers": num_layers,
            "num_microbatches": effective_mb,
            "step_count": step_count,
            "hidden_size": hidden_size,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "seed": seed,
            "record_count": len(records),
        },
        records=records,
    )
