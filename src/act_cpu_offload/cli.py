"""Unified CLI entrypoint for AdaCode verification and WP0–WP5 experiments."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Sequence

from .analysis.entropy import (
    analyze_bf16_tensor,
    exponent_histogram,
    historical_codebook_loss,
    ideal_capacity_reduction,
    ideal_exponent_cr,
    shannon_entropy,
)
from .analysis.short_code_model import (
    adacode_topk_select,
    contiguous_opt_select,
    short_code_bits_per_value,
    zero_aware_select,
)
from .analysis.system_model import (
    evaluate_codec_throughput_feasibility,
    evaluate_dram_traffic,
    evaluate_server_memory_savings,
    required_codec_cr_for_target_reduction,
)
from .codecs.adacode import AdaCodeCodec, AdaCodeOnlineAdjuster
from .codecs.base import verify_roundtrip
from .codecs.bitplane import BitPlaneCodec
from .codecs.huffman_exp import HuffmanExpCodec
from .codecs.raw import RawCodec
from .simulator.config import PlatformConfig
from .simulator.engine import run_policy_sweep
from .traces.synthetic import (
    SUPPORTED_OPERATORS,
    generate_lifecycle_trace,
    generate_synthetic_bf16_tensor,
)


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    sep = "-+-".join("-" * w for w in widths)
    lines = [" | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)), sep]
    for row in rows:
        lines.append(" | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
    return "\n".join(lines)


def cmd_adacode(num_elements: int = 65536, seed: int = 42) -> int:
    """Priority #1 AdaCode verification: bit-exactness, selector ablation, and online adjuster."""
    print("=== Priority #1: AdaCode Verification & Selector Ablation ===")
    print(f"Tensor size: {num_elements} BF16 elems ({num_elements * 2 / 1024:.1f} KiB), seed={seed}\n")

    selectors = ("adacode_topk", "contiguous_opt", "zero_aware")
    codecs = {sel: AdaCodeCodec(selector=sel) for sel in selectors}
    huff = HuffmanExpCodec()

    ablation_rows: list[list[str]] = []
    all_exact = True
    for op in SUPPORTED_OPERATORS:
        data = generate_synthetic_bf16_tensor(op, num_elements=num_elements, seed=seed, step=0)
        hist = exponent_histogram(data)
        h_exp = shannon_entropy(hist)
        ideal_cr = ideal_exponent_cr(h_exp)

        row = [op, f"{h_exp:.2f}", f"{ideal_cr:.3f}x"]
        for sel in selectors:
            ok, blk = verify_roundtrip(codecs[sel], data)
            all_exact = all_exact and ok
            nb = blk.metadata.get("nbits", 0)
            tag = "RAW" if blk.raw_fallback else f"{nb}b"
            if blk.metadata.get("zero_aware"):
                tag += "+Z"
            row.append(f"{blk.compression_ratio:.3f}x ({tag})")

        ok_h, h_blk = verify_roundtrip(huff, data)
        all_exact = all_exact and ok_h
        row.append(f"{h_blk.compression_ratio:.3f}x")
        row.append("PASS" if all_exact else "FAIL")
        ablation_rows.append(row)

    print(
        _format_table(
            [
                "Operator",
                "H(E)",
                "IdealCR",
                "adacode_topk",
                "contiguous_opt",
                "zero_aware",
                "ExpHuffman",
                "BitExact",
            ],
            ablation_rows,
        )
    )

    print("\n--- Selector Window Gap Check (adacode_topk vs contiguous_opt vs zero_aware) ---")
    gap_rows: list[list[str]] = []
    for op in ("relu_sparse", "moe_expert", "residual_add"):
        data = generate_synthetic_bf16_tensor(op, num_elements=num_elements, seed=seed, step=0)
        hist = exponent_histogram(data)
        tk = adacode_topk_select(hist)
        co = contiguous_opt_select(hist)
        za = zero_aware_select(hist)
        gap_rows.append(
            [
                op,
                f"[{tk['base_exp']}..{tk['right_exp']}] ({tk['nbits']}b, q={float(tk['exception_rate'])*100:.1f}%)",
                f"[{co['base_exp']}..{co['right_exp']}] ({co['nbits']}b, q={float(co['exception_rate'])*100:.1f}%)",
                f"base={za['base_exp']} ({za['nbits']}b, za={za['zero_aware']}, q={float(za['exception_rate'])*100:.1f}%)",
            ]
        )
    print(_format_table(["Operator", "Official TopK -> Window", "Contiguous Opt", "Zero-Aware Opt"], gap_rows))

    print("\n--- AdaCodeOnlineAdjuster 10-Step Drift & Sudden Shift Test (swiglu, jump@step=5) ---")
    adjuster = AdaCodeOnlineAdjuster(selector="contiguous_opt", update_interval=4, outlier_trigger_ratio=0.15)
    drift_rows: list[list[str]] = []
    for step in range(10):
        tensor = generate_synthetic_bf16_tensor("swiglu", num_elements=16384, seed=seed, step=step, jump_at_step=5)
        blk, info = adjuster.encode_step("layer0.swiglu", tensor)
        decoded = adjuster.decode(blk)
        exact = decoded == tensor
        all_exact = all_exact and exact
        drift_rows.append(
            [
                str(step),
                f"{blk.compression_ratio:.3f}x",
                f"{blk.metadata.get('nbits')}b@{blk.metadata.get('base_exp')}",
                f"{float(info.get('outlier_ratio', 0.0))*100:.1f}%",
                str(info["trigger"]),
                str(info["updated"]),
                f"v{blk.codebook_version}",
                "PASS" if exact else "FAIL",
            ]
        )
    print(
        _format_table(
            ["Step", "CR", "Mode@Base", "Outlier%", "Trigger", "Updated", "Ver", "BitExact"],
            drift_rows,
        )
    )

    if not all_exact:
        print("\nERROR: Bit-exact verification failed!")
        return 1
    print("\nAdaCode verification PASSED: 100% bit-exact across all operators, selectors, and drift steps.")
    return 0


def cmd_wp0(config_path: str | None = None) -> int:
    """WP0 feasibility: server DRAM savings, DRAM traffic amplification, and N-GPU throughput."""
    cfg = None
    if config_path:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))

    dram_list = cfg["server_memory"]["total_dram_gb_list"] if cfg else [256.0, 512.0, 1024.0, 2048.0]
    act_share = cfg["server_memory"]["activation_share"] if cfg else 0.5
    codec_cr = cfg["server_memory"]["codec_cr"] if cfg else 1.45
    staging_gb = cfg["server_memory"]["staging_buffer_gb"] if cfg else 4.0
    overhead = cfg["server_memory"]["pool_overhead_ratio"] if cfg else 0.05

    print("=== WP0.1 Ideal BF16 Exponent Entropy Bounds ===")
    ent_rows = []
    for h in (2.0, 3.0, 4.0, 5.0, 6.0):
        ent_rows.append(
            [
                f"{h:.1f} bits",
                f"{8.0 + h:.1f} bits",
                f"{ideal_exponent_cr(h):.3f}x",
                f"{ideal_capacity_reduction(h) * 100:.2f}%",
            ]
        )
    print(_format_table(["H(E)", "Bits/Val", "Ideal CR", "Cap Reduction"], ent_rows))

    print("\n=== WP0.2 Server Memory Capacity Savings ===")
    mem_rows = []
    for total_dram in dram_list:
        res = evaluate_server_memory_savings(total_dram, act_share, codec_cr, staging_gb, overhead)
        mem_rows.append(
            [
                f"{res.total_dram_gb:.0f} GB",
                f"{res.raw_act_gb:.0f} GB",
                f"{res.compressed_payload_gb:.2f} GB",
                f"{res.total_after_gb:.2f} GB",
                f"{res.saved_gb:.2f} GB",
                f"{res.total_reduction_pct:.2f}%",
                f"{res.activation_only_reduction_pct:.2f}%",
            ]
        )
    print(
        _format_table(
            ["TotalDRAM", "RawAct", "Payload", "AfterDRAM", "Saved", "TotalRed%", "ActRed%"],
            mem_rows,
        )
    )
    req_cr = required_codec_cr_for_target_reduction(128.0, 0.25, staging_gb, overhead)
    print(f"Target check (128 GB raw, 25% act reduction, 4 GB staging, 5% pool): required CR >= {req_cr:.4f}x")

    print("\n=== WP0.3 DRAM Access Traffic Amplification ===")
    traffic_crs = cfg["dram_traffic_crs"] if cfg else [1.2, 1.35, 1.4, 1.45, 1.6, 2.0]
    tr_rows = []
    for cr in traffic_crs:
        tr = evaluate_dram_traffic(cr)
        tr_rows.append(
            [
                f"{cr:.2f}x",
                f"{tr.raw_offload_d:.2f}D",
                f"{tr.cpu_compress_d:.2f}D",
                f"{tr.gpu_compress_d:.2f}D",
                f"{tr.cpu_vs_raw_amplification:.2f}x",
            ]
        )
    print(_format_table(["CodecCR", "RawOffload", "CPU_Compress", "GPU_Compress", "CPU/Raw Amp"], tr_rows))

    print("\n=== WP0.4 8-GPU Host Codec Core & DRAM Bandwidth Feasibility ===")
    tp_cfg = (
        cfg["throughput_sweep"]
        if cfg
        else {
            "num_gpus": 8,
            "offload_gbps_per_gpu_list": [2.0, 5.0, 10.0, 20.0],
            "codec_cr": 1.45,
            "enc_gbps_per_core": 2.5,
            "dec_gbps_per_core": 3.5,
            "available_cores": 32,
            "available_dram_bw_gbps": 320.0,
        }
    )
    tp_rows = []
    for lam in tp_cfg["offload_gbps_per_gpu_list"]:
        res = evaluate_codec_throughput_feasibility(
            num_gpus=tp_cfg["num_gpus"],
            offload_gbps_per_gpu=lam,
            codec_cr=tp_cfg["codec_cr"],
            enc_gbps_per_core=tp_cfg["enc_gbps_per_core"],
            dec_gbps_per_core=tp_cfg["dec_gbps_per_core"],
            available_cores=tp_cfg["available_cores"],
            available_dram_bw_gbps=tp_cfg["available_dram_bw_gbps"],
        )
        tp_rows.append(
            [
                f"{lam:.1f} GB/s",
                f"{res.total_offload_gbps:.1f} GB/s",
                f"{res.total_required_cores:.1f}/{res.available_cores}",
                "YES" if res.core_feasible else "NO",
                f"{res.steady_state_dram_bw_gbps:.1f}/{res.available_dram_bw_gbps:.0f} GB/s",
                "YES" if res.dram_bw_feasible else "NO",
            ]
        )
    print(_format_table(["PerGPU", "TotalOffload", "ReqCores", "CoreOK", "DRAM_BW_Need", "BW_OK"], tp_rows))
    return 0


def cmd_wp1(num_elements: int = 32768, seed: int = 42) -> int:
    """WP1 per-operator statistics, historical KL codebook loss, and trace lifetime summary."""
    print("=== WP1.1 Per-Operator BF16 Statistical Analysis ===")
    ops = ("rmsnorm", "qkv_proj", "mlp_up", "swiglu", "residual_add", "relu_sparse", "moe_expert")
    rows = []
    for op in ops:
        t0 = generate_synthetic_bf16_tensor(op, num_elements, seed=seed, step=0)
        t6 = generate_synthetic_bf16_tensor(op, num_elements, seed=seed, step=6)
        stats0 = analyze_bf16_tensor(t0)
        stats6 = analyze_bf16_tensor(t6)
        h0 = stats0["histogram"]
        h6 = stats6["histogram"]
        # Compare reusing step-0 contiguous 3-bit window on step-6 vs optimal on step-6.
        sel0 = contiguous_opt_select(h0, candidate_nbits=(3,))
        sel6 = contiguous_opt_select(h6, candidate_nbits=(3,))
        base0 = int(sel0["base_exp"])
        total6 = sum(h6)
        cov_hist = sum(h6[base0 : min(256, base0 + 7)]) / total6
        hist_bpv = short_code_bits_per_value(3, 1.0 - cov_hist)
        kl_info = historical_codebook_loss(h6, h0, hist_bpv, float(sel6["bits_per_value"]))
        rows.append(
            [
                op,
                f"{float(stats0['exp_entropy']):.3f}",
                f"{float(stats0['range7_coverage'])*100:.1f}%",
                f"{float(stats0['ideal_cr']):.3f}x",
                f"{float(stats0['zero_ratio'])*100:.1f}%",
                f"{float(stats0['bitplane_compressible_ratio'])*100:.1f}%",
                f"{kl_info['kl_bits']:.4f}",
                f"{kl_info['delta_L_bits']:.4f}",
            ]
        )
    print(
        _format_table(
            ["Operator", "H(E)", "Range7", "IdealCR", "Zero%", "BP_Inv%", "KL(step6||0)", "DeltaL_bits"],
            rows,
        )
    )

    print("\n=== WP1.2 Synthetic 1F1B Trace Lifetime Summary ===")
    trace = generate_lifecycle_trace(schedule_mode="1f1b", num_layers=12, num_microbatches=4, step_count=1, seed=seed)
    by_op: dict[str, list[float]] = defaultdict(list)
    by_op_cr: dict[str, list[float]] = defaultdict(list)
    for rec in trace.records:
        by_op[rec.op_type].append(rec.lifetime_ms)
        by_op_cr[rec.op_type].append(rec.compression_ratio)
    lt_rows = []
    for op, lts in by_op.items():
        crs = by_op_cr[op]
        lt_rows.append(
            [
                op,
                str(len(lts)),
                f"{sum(crs)/len(crs):.3f}x",
                f"{min(lts):.1f} ms",
                f"{sum(lts)/len(lts):.1f} ms",
                f"{max(lts):.1f} ms",
            ]
        )
    print(_format_table(["Operator", "Count", "MeanCR", "MinLife", "MeanLife", "MaxLife"], lt_rows))
    return 0


def cmd_wp2(num_elements: int = 32768, seed: int = 42) -> int:
    """WP2 codec evaluation across AdaCode, ExpHuffman, BitPlane, and Raw."""
    print("=== WP2 Codec Comparison Across Operator Profiles ===")
    codecs = [
        RawCodec(),
        AdaCodeCodec(selector="adacode_topk"),
        AdaCodeCodec(selector="contiguous_opt"),
        AdaCodeCodec(selector="zero_aware"),
        HuffmanExpCodec(),
        BitPlaneCodec(),
    ]
    labels = ["Raw", "AdaCode(TopK)", "AdaCode(Opt)", "AdaCode(Zero)", "ExpHuffman", "BitPlane"]
    rows = []
    all_ok = True
    for op in SUPPORTED_OPERATORS:
        data = generate_synthetic_bf16_tensor(op, num_elements, seed=seed, step=0)
        row = [op]
        for codec in codecs:
            ok, blk = verify_roundtrip(codec, data)
            all_ok = all_ok and ok
            fb = "*" if (blk.raw_fallback and codec.name != "raw") else ""
            row.append(f"{blk.compression_ratio:.3f}x{fb}")
        rows.append(row)
    print(_format_table(["Operator", *labels], rows))
    print("\n(* denotes automatic Raw Fallback triggered; bit-exactness =", "PASS" if all_ok else "FAIL", ")")
    return 0 if all_ok else 1


def cmd_wp4(config_path: str | None = None) -> int:
    """WP4/WP5 discrete-event simulation sweep comparing policies on LIFO & 1F1B traces."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8")) if config_path else None
    schedules = cfg["schedules"] if cfg else ["lifo", "1f1b"]
    tparams = cfg["trace_params"] if cfg else {}
    pdict = cfg["platform"] if cfg else {}
    platform = PlatformConfig(
        num_gpus=int(pdict.get("num_gpus", 8)),
        pcie_d2h_gbps=float(pdict.get("pcie_d2h_gbps", 48.0)),
        pcie_h2d_gbps=float(pdict.get("pcie_h2d_gbps", 48.0)),
        cpu_cores=int(pdict.get("cpu_cores", 8)),
        enc_gbps_per_core=float(pdict.get("enc_gbps_per_core", 2.5)),
        dec_gbps_per_core=float(pdict.get("dec_gbps_per_core", 3.5)),
        dram_bw_gbps=float(pdict.get("dram_bw_gbps", 240.0)),
        staging_budget_bytes=int(float(pdict.get("staging_budget_gb", 4.0)) * (1024**3)),
        pool_metadata_ratio=float(pdict.get("pool_metadata_ratio", 0.05)),
    )

    for sched in schedules:
        trace = generate_lifecycle_trace(schedule_mode=sched, **tparams)
        results = run_policy_sweep(trace, platform)
        print(f"\n=== WP4/WP5 Pareto Sweep ({sched.upper()} schedule, {len(trace.records)} tensors, {platform.cpu_cores} CPU cores) ===")
        rows = []
        for m in results:
            rows.append(
                [
                    m.policy_name,
                    f"{m.peak_dram_bytes / (1024**3):.2f} GiB",
                    f"{m.peak_dram_reduction_pct:.1f}%",
                    f"{m.traffic_amplification:.2f}x",
                    f"{m.compressed_tensors}/{m.compressed_tensors + m.raw_fallback_tensors}",
                    f"{m.deadline_miss_rate * 100:.1f}%",
                    f"{m.p99_deadline_miss_ms:.2f} ms",
                    f"{m.throughput_loss_pct:.2f}%",
                ]
            )
        print(
            _format_table(
                ["Policy", "PeakDRAM", "DRAM_Red%", "TrafficAmp", "Comp/Total", "MissRate", "P99Miss", "TputLoss%"],
                rows,
            )
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="act-offload",
        description="AdaCode verification and WP0-WP5 experiments for CPU activation offload compression.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ada = sub.add_parser("adacode", help="[Priority #1] Run AdaCode bit-exactness, selector ablation, and drift test")
    p_ada.add_argument("--elements", type=int, default=65536)
    p_ada.add_argument("--seed", type=int, default=42)

    p_wp0 = sub.add_parser("wp0", help="Run WP0 system feasibility & DRAM bandwidth models")
    p_wp0.add_argument("--config", type=str, default=None)

    p_wp1 = sub.add_parser("wp1", help="Run WP1 BF16 entropy, KL drift, and 1F1B lifetime stats")
    p_wp1.add_argument("--elements", type=int, default=32768)
    p_wp1.add_argument("--seed", type=int, default=42)

    p_wp2 = sub.add_parser("wp2", help="Run WP2 multi-codec evaluation across operators")
    p_wp2.add_argument("--elements", type=int, default=32768)
    p_wp2.add_argument("--seed", type=int, default=42)

    p_wp4 = sub.add_parser("wp4", help="Run WP4/WP5 scheduling & pool Pareto simulation")
    p_wp4.add_argument("--config", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "adacode":
        return cmd_adacode(num_elements=args.elements, seed=args.seed)
    if args.command == "wp0":
        return cmd_wp0(config_path=args.config)
    if args.command == "wp1":
        return cmd_wp1(num_elements=args.elements, seed=args.seed)
    if args.command == "wp2":
        return cmd_wp2(num_elements=args.elements, seed=args.seed)
    if args.command == "wp4":
        return cmd_wp4(config_path=args.config)
    parser.error(f"Unknown command: {args.command}")
    return 2
