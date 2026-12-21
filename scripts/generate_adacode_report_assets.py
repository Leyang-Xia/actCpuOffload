#!/usr/bin/env python3
"""Generate unified SVG assets and the consolidated AdaCode activation offload report."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BASELINE_0P6B = ROOT / "data/qwen3_0p6b_baseline_summary.json"
LEGACY_0P6B_JSON = ROOT / "results/qwen3_0p6b_activation_adacode_cpu_bf16.json"
EXP_QWEN3_1P7B = ROOT / "results/exp_qwen3_1p7b.json"
EXP_OPT_1P3B = ROOT / "results/exp_opt_1p3b.json"
EXP_GRANITE_MOE = ROOT / "results/exp_granite_moe_1b.json"
EXP_MAMBA_1P4B = ROOT / "results/exp_mamba_1p4b.json"
CROSS_ARCH_SUMMARY = ROOT / "results/cross_arch_summary.json"
NATIVE_BENCH = ROOT / "results/native_bench_9800x3d.json"

DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"
REPORT_PATH = DOCS / "reports" / "activation_adacode_report.md"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def svg_document(width: int, height: int, body: str, title: str) -> str:
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <title>{esc(title)}</title>
  <style>
    .title {{ font: 700 21px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #172033; }}
    .subtitle {{ font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #526078; }}
    .section {{ font: 700 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #1e2a44; }}
    .label {{ font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #25324a; }}
    .small {{ font: 400 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #526078; }}
    .tiny {{ font: 400 10px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #62708a; }}
    .mono {{ font: 500 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #25324a; }}
    .axis {{ stroke: #9aa7ba; stroke-width: 1.2; }}
    .grid {{ stroke: #e5e9f0; stroke-width: 1; }}
  </style>
  {body}
</svg>
'''


def write_svg(name: str, width: int, height: int, body: str, title: str) -> None:
    (ASSETS / name).write_text(svg_document(width, height, body, title), encoding="utf-8")


# ---------------------------------------------------------------------------
# Existing foundational & Qwen3-0.6B SVGs
# ---------------------------------------------------------------------------

def bf16_layout() -> None:
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="40" y="42" class="title">BF16 bit layout used by AdaCode</text>',
        '<text x="40" y="66" class="subtitle">AdaCode keeps sign and mantissa byte-exact and compresses only the exponent field.</text>',
    ]
    x0, y0, h = 80, 120, 76
    widths = [("S", 54, "#f3b562"), ("Exponent", 300, "#78a6d8"), ("Mantissa", 262, "#8bc7a5")]
    x = x0
    for label, width, color in widths:
        body.append(f'<rect x="{x}" y="{y0}" width="{width}" height="{h}" rx="8" fill="{color}" stroke="#ffffff" stroke-width="3"/>')
        body.append(f'<text x="{x + width / 2}" y="{y0 + 33}" text-anchor="middle" class="label">{label}</text>')
        bits_lbl = 1 if label == "S" else (8 if label == "Exponent" else 7)
        body.append(f'<text x="{x + width / 2}" y="{y0 + 57}" text-anchor="middle" class="mono">{bits_lbl} bit{"s" if bits_lbl > 1 else ""}</text>')
        x += width
    body += [
        '<text x="80" y="112" class="small">bit 15</text>',
        '<text x="375" y="112" class="small">bits 14..7</text>',
        '<text x="650" y="112" class="small">bits 6..0</text>',
        '<path d="M107 225 C107 265, 160 275, 220 275" fill="none" stroke="#c27a1a" stroke-width="2" marker-end="url(#arrow)"/>',
        '<path d="M525 225 C525 265, 480 275, 420 275" fill="none" stroke="#2b7a55" stroke-width="2" marker-end="url(#arrow)"/>',
        '<rect x="180" y="278" width="210" height="52" rx="10" fill="#fff3df" stroke="#e0a64b"/>',
        '<text x="285" y="300" text-anchor="middle" class="label">sign_mass stream</text>',
        '<text x="285" y="319" text-anchor="middle" class="small">1 byte per value</text>',
        '<rect x="410" y="278" width="290" height="52" rx="10" fill="#e9f5ee" stroke="#70ad8d"/>',
        '<text x="555" y="300" text-anchor="middle" class="label">exponent short-code stream</text>',
        '<text x="555" y="319" text-anchor="middle" class="small">1..4 bits per value before lane packing</text>',
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#526078"/></marker></defs>',
    ]
    write_svg("adacode_bf16_layout.svg", 860, 370, "\n".join(body), "BF16 bit layout")


def adacode_pipeline() -> None:
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">AdaCode lossless encoding path</text>',
        '<text x="36" y="63" class="subtitle">The exception stream carries the complete exponent for values outside the selected window.</text>',
    ]
    boxes = [
        (40, 105, 150, 74, "BF16 values", "16 bits/value", "#eef2f8"),
        (240, 105, 170, 74, "Split fields", "sign+mantissa | exponent", "#fff3df"),
        (470, 105, 180, 74, "Select window", "base_exp, nbits", "#e7f1fb"),
        (710, 105, 180, 74, "Encode", "code 1..K or 0", "#e9f5ee"),
        (950, 105, 180, 74, "Pack lanes", "8 values → nbits bytes", "#f0eafb"),
    ]
    for x, y, w, h, label, sub, color in boxes:
        body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{color}" stroke="#b5c1d2"/>')
        body.append(f'<text x="{x + w / 2}" y="{y + 31}" text-anchor="middle" class="label">{esc(label)}</text>')
        body.append(f'<text x="{x + w / 2}" y="{y + 53}" text-anchor="middle" class="small">{esc(sub)}</text>')
    for left, right in [(190, 240), (410, 470), (650, 710), (890, 950)]:
        body.append(f'<line x1="{left}" y1="142" x2="{right - 10}" y2="142" stroke="#526078" stroke-width="2" marker-end="url(#arrow)"/>')
    body += [
        '<rect x="155" y="245" width="260" height="82" rx="10" fill="#fff8ed" stroke="#e0a64b"/>',
        '<text x="285" y="272" text-anchor="middle" class="label">sign_mass</text>',
        '<text x="285" y="295" text-anchor="middle" class="small">sign bit + 7 mantissa bits</text>',
        '<text x="285" y="313" text-anchor="middle" class="small">byte-exact and independent</text>',
        '<rect x="470" y="245" width="260" height="82" rx="10" fill="#e9f5ee" stroke="#70ad8d"/>',
        '<text x="600" y="272" text-anchor="middle" class="label">normal code</text>',
        '<text x="600" y="295" text-anchor="middle" class="small">code = exponent − base_exp + 1</text>',
        '<text x="600" y="313" text-anchor="middle" class="small">code 1..2^nbits−1</text>',
        '<rect x="785" y="245" width="260" height="82" rx="10" fill="#fdecec" stroke="#d88b8b"/>',
        '<text x="915" y="272" text-anchor="middle" class="label">exception code 0</text>',
        '<text x="915" y="295" text-anchor="middle" class="small">append full 8-bit exponent</text>',
        '<text x="915" y="313" text-anchor="middle" class="small">block_base indexes parallel decode</text>',
        '<line x1="780" y1="179" x2="600" y2="245" stroke="#70ad8d" stroke-width="2" marker-end="url(#arrow)"/>',
        '<line x1="890" y1="179" x2="915" y2="245" stroke="#d88b8b" stroke-width="2" marker-end="url(#arrow)"/>',
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#526078"/></marker></defs>',
    ]
    write_svg("adacode_pipeline.svg", 1170, 365, "\n".join(body), "AdaCode encoding path")


def theory_chart() -> None:
    width, height = 900, 480
    left, top, chart_w, chart_h = 95, 100, 720, 280
    ks = [1, 2, 3, 4]
    values = [16 / (8 + k) for k in ks]
    q6 = [16 / (8 + k + 8 * 0.06) for k in ks]
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">Theoretical BF16 compression ceiling</text>',
        '<text x="36" y="63" class="subtitle">Header, block metadata and alignment are excluded from this idealized bit budget.</text>',
    ]
    for tick in [1.0, 1.2, 1.4, 1.6, 1.8]:
        y = top + chart_h - (tick - 1.0) / 0.8 * chart_h
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" class="grid"/>')
        body.append(f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" class="small">{tick:.1f}x</text>')
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" class="axis"/>')
    body.append(f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" class="axis"/>')
    group_w = chart_w / len(ks)
    for i, (k, ideal, with_q) in enumerate(zip(ks, values, q6)):
        center = left + group_w * (i + 0.5)
        bar_w = 48
        y = top + chart_h - (ideal - 1.0) / 0.8 * chart_h
        h = top + chart_h - y
        body.append(f'<rect x="{center - bar_w - 4:.1f}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" rx="5" fill="#6b9ed2"/>')
        y2 = top + chart_h - (with_q - 1.0) / 0.8 * chart_h
        h2 = top + chart_h - y2
        body.append(f'<rect x="{center + 4:.1f}" y="{y2:.1f}" width="{bar_w}" height="{h2:.1f}" rx="5" fill="#e7a857"/>')
        body.append(f'<text x="{center}" y="{top + chart_h + 24}" text-anchor="middle" class="label">k={k}</text>')
        body.append(f'<text x="{center - bar_w / 2 - 4}" y="{y - 8:.1f}" text-anchor="middle" class="small">{ideal:.3f}</text>')
        body.append(f'<text x="{center + bar_w / 2 + 4}" y="{y2 - 8:.1f}" text-anchor="middle" class="small">{with_q:.3f}</text>')
    body += [
        '<rect x="130" y="415" width="14" height="14" fill="#6b9ed2"/><text x="152" y="427" class="small">q=0%: 16/(8+k)</text>',
        '<rect x="330" y="415" width="14" height="14" fill="#e7a857"/><text x="352" y="427" class="small">q=6%: 16/(8+k+8q)</text>',
        '<text x="36" y="455" class="small">For k=3, the no-exception ceiling is 1.455x. At q=6%, it falls to 1.394x.</text>',
    ]
    write_svg("adacode_theory.svg", width, height, "\n".join(body), "Theoretical BF16 compression ceiling")


def exponent_window_chart() -> None:
    width, height = 980, 430
    left, top, chart_w, chart_h = 75, 130, 820, 90
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">Contiguous exponent window</text>',
        '<text x="36" y="64" class="subtitle">For k=3, seven consecutive exponent values receive codes 001..111 and code 000 marks escapes.</text>',
        f'<line x1="{left}" y1="{top + chart_h + 18}" x2="{left + chart_w}" y2="{top + chart_h + 18}" class="axis"/>',
    ]
    start, end = 116, 132
    cell = chart_w / (end - start + 1)
    for exp in range(start, end + 1):
        x = left + (exp - start) * cell
        in_window = 120 <= exp <= 126
        color = "#78a6d8" if in_window else "#f3c7c7"
        code = format(exp - 119, "03b") if in_window else "000"
        body.append(f'<rect x="{x:.1f}" y="{top}" width="{cell - 2:.1f}" height="{chart_h}" rx="4" fill="{color}" stroke="#ffffff"/>')
        body.append(f'<text x="{x + cell / 2:.1f}" y="{top + 31}" text-anchor="middle" class="label">{exp}</text>')
        body.append(f'<text x="{x + cell / 2:.1f}" y="{top + 58}" text-anchor="middle" class="mono">{code}</text>')
    body += [
        '<text x="75" y="255" class="small">Outside window</text>',
        '<text x="405" y="255" class="small">Normal continuous window [120, 126]</text>',
        '<text x="75" y="292" class="label">Normal value</text>',
        '<text x="190" y="292" class="small">code = exponent − offset, with offset = 119</text>',
        '<text x="75" y="323" class="label">Exception value</text>',
        '<text x="190" y="323" class="small">code = 000, then append the full 8-bit exponent to the outlier stream</text>',
        '<rect x="75" y="350" width="820" height="42" rx="8" fill="#eef2f8" stroke="#c9d2df"/>',
        '<text x="485" y="377" text-anchor="middle" class="small">The window is an implicit codebook. Only offset, k and the exception stream are required.</text>',
    ]
    write_svg("adacode_exponent_window.svg", width, height, "\n".join(body), "AdaCode contiguous exponent window")


def adaptation_chart() -> None:
    width, height = 1000, 390
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">AdaCode calibration and adaptation</text>',
        '<text x="36" y="64" class="subtitle">Offline calibration supplies a reusable initial window. The online adjuster tracks distribution drift.</text>',
    ]
    boxes = [
        (45, 115, 155, 76, "C4 / calibration", "representative inputs", "#eef2f8"),
        (255, 115, 165, 76, "Exponent histogram", "per layer or group", "#fff3df"),
        (475, 115, 165, 76, "Search L + offset", "minimize bits/value", "#e7f1fb"),
        (695, 115, 175, 76, "Initial codebook", "reuse at runtime", "#e9f5ee"),
        (475, 260, 180, 70, "Online adjuster", "periodic drift check", "#f0eafb"),
        (695, 260, 175, 70, "New codebook version", "future blocks", "#fdecec"),
    ]
    for x, y, w, h, label, sub, color in boxes:
        body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{color}" stroke="#b5c1d2"/>')
        body.append(f'<text x="{x + w / 2}" y="{y + 31}" text-anchor="middle" class="label">{esc(label)}</text>')
        body.append(f'<text x="{x + w / 2}" y="{y + 53}" text-anchor="middle" class="small">{esc(sub)}</text>')
    for x1, y1, x2, y2 in [(200, 153, 245, 153), (420, 153, 465, 153), (640, 153, 685, 153), (782, 196, 565, 255), (655, 295, 685, 295)]:
        body.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#526078" stroke-width="2" marker-end="url(#arrow)"/>')
    body += [
        '<path d="M782 196 C930 205, 930 295, 880 295" fill="none" stroke="#526078" stroke-width="2" stroke-dasharray="6 5" marker-end="url(#arrow)"/>',
        '<text x="900" y="235" class="small">decode stream</text>',
        '<text x="45" y="360" class="small">Hardware note: codebook versioning or region-level parameters avoid rewriting all resident compressed blocks after a drift update.</text>',
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#526078"/></marker></defs>',
    ]
    write_svg("adacode_adaptation.svg", width, height, "\n".join(body), "AdaCode calibration and adaptation")


def qwen06b_operator_chart(base: dict[str, Any]) -> None:
    rows = base["by_operator"]
    width, height = 1120, 700
    left, top, chart_w, chart_h = 260, 95, 750, 510
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">Qwen3-0.6B AdaCode ratio by operator (CPU BF16 baseline)</text>',
        '<text x="36" y="63" class="subtitle">Blue is the measured fixed-window AdaCode ratio. Orange tick is the entropy-only BF16 bound.</text>',
    ]
    maximum = 1.55
    row_h = chart_h / len(rows)
    for i, row in enumerate(rows):
        y = top + i * row_h + row_h / 2
        actual = row.get("adacode_cr", row.get("adacode_compression_ratio_weighted"))
        ideal = 16.0 / (8.0 + row["exp_entropy_bits"])
        body.append(f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" class="small">{esc(row["operator"])}</text>')
        body.append(f'<rect x="{left}" y="{y - 9:.1f}" width="{actual / maximum * chart_w:.1f}" height="18" rx="4" fill="#5f91c6"/>')
        body.append(f'<line x1="{left + ideal / maximum * chart_w:.1f}" y1="{y - 13:.1f}" x2="{left + ideal / maximum * chart_w:.1f}" y2="{y + 13:.1f}" stroke="#db8f36" stroke-width="3"/>')
        body.append(f'<text x="{left + chart_w + 12}" y="{y + 4:.1f}" class="small">{actual:.3f}x</text>')
    for tick in [1.0, 1.2, 1.4, 1.6]:
        x = left + tick / maximum * chart_w
        if x <= left + chart_w + 10:
            body.append(f'<line x1="{x:.1f}" y1="{top - 10}" x2="{x:.1f}" y2="{top + chart_h}" class="grid"/>')
            body.append(f'<text x="{x:.1f}" y="{top + chart_h + 24}" text-anchor="middle" class="small">{tick:.1f}x</text>')
    body += [
        '<rect x="420" y="650" width="14" height="14" fill="#5f91c6"/><text x="442" y="662" class="small">measured AdaCode</text>',
        '<line x1="610" y1="657" x2="630" y2="657" stroke="#db8f36" stroke-width="3"/><text x="640" y="662" class="small">entropy-only bound</text>',
    ]
    write_svg("qwen3_operator_compression.svg", width, height, "\n".join(body), "Qwen3-0.6B operator compression ratios")


def qwen06b_layer_chart(base: dict[str, Any]) -> None:
    rows = base["by_layer"]
    width, height = 1000, 560
    left, top, chart_w, chart_h = 80, 95, 830, 350
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">Qwen3-0.6B layer trends (CPU BF16 baseline)</text>',
        '<text x="36" y="63" class="subtitle">Layer aggregate measured AdaCode ratio across 28 decoder layers.</text>',
    ]
    pts = []
    for i, row in enumerate(rows):
        val = row.get("adacode_cr", row.get("adacode_compression_ratio_weighted"))
        x = left + i / (len(rows) - 1) * chart_w
        y = top + chart_h - (val - 1.3) / 0.2 * chart_h
        pts.append(f"{x:.1f},{y:.1f}")
    for tick in [1.3, 1.4, 1.5]:
        y = top + chart_h - (tick - 1.3) / 0.2 * chart_h
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" class="grid"/>')
        body.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="small">{tick:.1f}x</text>')
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" class="axis"/>')
    body.append(f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" class="axis"/>')
    body.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="#5f91c6" stroke-width="3"/>')
    for i, row in enumerate(rows):
        val = row.get("adacode_cr", row.get("adacode_compression_ratio_weighted"))
        x = left + i / (len(rows) - 1) * chart_w
        y = top + chart_h - (val - 1.3) / 0.2 * chart_h
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#5f91c6"/>')
        if i % 3 == 0 or i == len(rows) - 1:
            body.append(f'<text x="{x:.1f}" y="{top + chart_h + 22}" text-anchor="middle" class="small">{row["layer"]}</text>')
    body += [
        '<line x1="80" y1="468" x2="910" y2="468" stroke="#e5e9f0"/>',
        '<text x="80" y="490" class="small">H(exp) rises from ~2.71 to ~2.99 bit through the middle layers; local cosine peaks at Layer 27 (0.769).</text>',
        '<rect x="80" y="510" width="14" height="14" fill="#5f91c6"/><text x="102" y="522" class="small">AdaCode ratio</text>',
        '<text x="300" y="522" class="small">Full 28-layer data is included in Section 5 of the report.</text>',
    ]
    write_svg("qwen3_layer_trends.svg", width, height, "\n".join(body), "Qwen3-0.6B layer trends")


# ---------------------------------------------------------------------------
# New multi-architecture & saved_tensors_hooks SVG figures
# ---------------------------------------------------------------------------

def offload_operator_memory_breakdown_svg(exps: list[dict[str, Any]]) -> None:
    width, height = 1140, 620
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">Training activation memory breakdown: analytical models vs. RTX 5070 Ti saved_tensors_hooks</text>',
        '<text x="36" y="63" class="subtitle">FlashAttention shifts bytes into MLP/MoE intermediates; real autograd also retains FP32 norms, logits, and scan states.</text>',
    ]

    # Top panel: Analytical per-layer sbh breakdown + Real unique saved activation breakdown (all dtypes)
    bars: list[tuple[str, list[tuple[str, float, str]], str]] = [
        (
            "Classic GPT (s=4096, a=32, h=4096)",
            [
                ("Norms", 4.0 / 194.0, "#7ea8d8"),
                ("Attn Linear", 11.0 / 194.0, "#4e7db3"),
                ("Attn O(s^2) 5as^2b", 160.0 / 194.0, "#d97b7b"),
                ("MLP", 19.0 / 194.0, "#e7a857"),
            ],
            "194 sbh (recompute O(s^2) first)",
        ),
        (
            "Modern FlashAttn+SwiGLU (g=2, a=3)",
            [
                ("Norm+Attn+GQA", 10.03 / 36.03, "#4e7db3"),
                ("SwiGLU MLP", 26.0 / 36.03, "#e7a857"),
            ],
            "36.03 sbh (MLP = 72.2%)",
        ),
    ]

    palette = {
        "norm_bf16": ("Norm (BF16)", "#7ea8d8"),
        "norm_fp32": ("Norm (FP32)", "#b8cde6"),
        "attn": ("Attention (QKV+Core)", "#4e7db3"),
        "mlp": ("MLP / SwiGLU / ReLU", "#e7a857"),
        "moe": ("MoE Experts & Router", "#8bc7a5"),
        "ssm_bf16": ("SSM Scan/Proj (BF16)", "#9b87c9"),
        "ssm_fp32": ("SSM Scan (FP32)", "#d2c7ec"),
        "logits": ("Loss Logits (FP32)", "#c8ced8"),
        "other": ("Residual/Bool/Embed", "#e2b2b2"),
    }

    for exp in exps:
        sv = exp["saved_tensors_summary"]
        total = max(1, sv["unique_activation_bytes"])
        by_cat = {c["op_category"]: c for c in sv["by_category"]}
        norm_u = by_cat.get("norm", {}).get("unique_bytes_all_dtypes", 0)
        norm_b = by_cat.get("norm", {}).get("unique_bf16_bytes", 0)
        norm_f = max(0, norm_u - norm_b)
        attn_u = by_cat.get("attn_qkv_proj", {}).get("unique_bytes_all_dtypes", 0) + by_cat.get("attn_core", {}).get("unique_bytes_all_dtypes", 0) + by_cat.get("attn_out_proj", {}).get("unique_bytes_all_dtypes", 0)
        mlp_u = sum(by_cat.get(k, {}).get("unique_bytes_all_dtypes", 0) for k in ("mlp_gate_up", "mlp_act_fn", "mlp_gate_mul", "mlp_down"))
        moe_u = by_cat.get("moe_experts", {}).get("unique_bytes_all_dtypes", 0) + by_cat.get("moe_router", {}).get("unique_bytes_all_dtypes", 0)
        ssm_u = by_cat.get("ssm_in_proj", {}).get("unique_bytes_all_dtypes", 0) + by_cat.get("ssm_scan_proj", {}).get("unique_bytes_all_dtypes", 0)
        ssm_b = by_cat.get("ssm_in_proj", {}).get("unique_bf16_bytes", 0) + by_cat.get("ssm_scan_proj", {}).get("unique_bf16_bytes", 0)
        ssm_f = max(0, ssm_u - ssm_b)
        logits_u = by_cat.get("loss_logits", {}).get("unique_bytes_all_dtypes", 0)
        used = norm_b + norm_f + attn_u + mlp_u + moe_u + ssm_b + ssm_f + logits_u
        other_u = max(0, total - used)

        segs = []
        for val, key in [
            (norm_b, "norm_bf16"),
            (norm_f, "norm_fp32"),
            (attn_u, "attn"),
            (mlp_u, "mlp"),
            (moe_u, "moe"),
            (ssm_b, "ssm_bf16"),
            (ssm_f, "ssm_fp32"),
            (logits_u, "logits"),
            (other_u, "other"),
        ]:
            if val > 0:
                segs.append((palette[key][0], val / total, palette[key][1]))
        note = f"{total / 1e6:,.0f} MB uniq | BF16 {sv['bf16_share_of_unique_activation'] * 100:.1f}%"
        bars.append((f"{exp['label']} (measured)", segs, note))

    left, top, bar_w, row_h = 250, 110, 620, 62
    for i, (label, segs, note) in enumerate(bars):
        y = top + i * row_h
        if i == 2:
            body.append(f'<line x1="36" y1="{y - 12}" x2="1104" y2="{y - 12}" stroke="#d5dde9" stroke-dasharray="5 4"/>')
        body.append(f'<text x="{left - 12}" y="{y + 23}" text-anchor="end" class="label">{esc(label)}</text>')
        x_cur = float(left)
        for seg_name, frac, color in segs:
            w = frac * bar_w
            body.append(f'<rect x="{x_cur:.1f}" y="{y + 4}" width="{max(1.5, w):.1f}" height="28" fill="{color}" stroke="#ffffff" stroke-width="1"/>')
            if w >= 48:
                body.append(f'<text x="{x_cur + w / 2:.1f}" y="{y + 22}" text-anchor="middle" class="tiny">{frac * 100:.0f}%</text>')
            x_cur += w
        body.append(f'<text x="{left + bar_w + 14}" y="{y + 23}" class="small">{esc(note)}</text>')

    # Legend below
    lx, ly = 48, 515
    legend_items = [
        ("Norm (BF16)", "#7ea8d8"),
        ("Norm (FP32)", "#b8cde6"),
        ("Attention (QKV+Core)", "#4e7db3"),
        ("Attn O(s^2) [Classic]", "#d97b7b"),
        ("MLP / SwiGLU / ReLU", "#e7a857"),
        ("MoE Experts & Router", "#8bc7a5"),
        ("SSM Scan/Proj (BF16)", "#9b87c9"),
        ("SSM Scan (FP32)", "#d2c7ec"),
        ("Loss Logits (FP32)", "#c8ced8"),
        ("Residual/Bool/Embed", "#e2b2b2"),
    ]
    for idx, (lname, lcol) in enumerate(legend_items):
        col = idx % 5
        row = idx // 5
        px = lx + col * 214
        py = ly + row * 26
        body.append(f'<rect x="{px}" y="{py}" width="13" height="13" rx="2" fill="{lcol}"/>')
        body.append(f'<text x="{px + 19}" y="{py + 11}" class="small">{esc(lname)}</text>')
    body.append('<text x="36" y="592" class="small">Takeaway: Recomputing Norm/Elementwise leaves heavy GEMM, MoE expert, or SSM scan tensors for CPU offload.</text>')
    write_svg("offload_operator_memory_breakdown.svg", width, height, "\n".join(body), "Activation memory breakdown by operator")


def cross_arch_adacode_comparison_svg(base: dict[str, Any], exps: list[dict[str, Any]]) -> None:
    width, height = 1140, 560
    left, top, chart_w, chart_h = 80, 105, 1000, 320
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">Cross-architecture lossless compression comparison (RTX 5070 Ti saved_tensors &amp; 0.6B baseline)</text>',
        '<text x="36" y="63" class="subtitle">Byte-weighted CR on real autograd saved BF16 tensors (plus Qwen3-0.6B CPU forward baseline).</text>',
    ]
    groups: list[tuple[str, dict[str, float]]] = [
        (
            "Qwen3-0.6B\n(CPU Fwd)",
            {
                "adacode_topk": base["adacode_topk_cr"],
                "contiguous_opt": base["contiguous_opt_cr"],
                "zero_aware": base["zero_aware_cr"],
                "huffman_exp": 0.0,
                "bitplane": 0.0,
                "ideal": 0.0,
            },
        )
    ]
    for exp in exps:
        mc = exp["saved_tensors_summary"]["multi_codec_byte_weighted_cr"]
        groups.append((f"{exp['label']}\n(GPU Saved)", {
            "adacode_topk": mc["adacode_topk"],
            "contiguous_opt": mc["contiguous_opt"],
            "zero_aware": mc["zero_aware"],
            "huffman_exp": mc["huffman_exp"],
            "bitplane": mc["bitplane"],
            "ideal": mc["ideal_entropy_bound"],
        }))

    y_min, y_max = 1.0, 1.65
    for tick in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]:
        y = top + chart_h - (tick - y_min) / (y_max - y_min) * chart_h
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" class="grid"/>')
        body.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="small">{tick:.1f}x</text>')
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" class="axis"/>')
    body.append(f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" class="axis"/>')

    series = [
        ("adacode_topk", "AdaCode Top-K", "#c77d7d"),
        ("contiguous_opt", "Contiguous Opt", "#5f91c6"),
        ("zero_aware", "Zero-Aware", "#2b7a55"),
        ("huffman_exp", "ExpHuffman", "#e7a857"),
        ("bitplane", "BitPlane", "#9b87c9"),
    ]
    gw = chart_w / len(groups)
    bar_w = 24
    gap = 4
    for gi, (glabel, vals) in enumerate(groups):
        cx = left + gw * (gi + 0.5)
        active = [(k, name, col) for (k, name, col) in series if vals[k] > 0]
        total_w = len(active) * bar_w + (len(active) - 1) * gap
        start_x = cx - total_w / 2
        for si, (k, _name, col) in enumerate(active):
            v = vals[k]
            bx = start_x + si * (bar_w + gap)
            by = top + chart_h - (v - y_min) / (y_max - y_min) * chart_h
            bh = top + chart_h - by
            body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            body.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" class="tiny">{v:.2f}</text>')
        if vals["ideal"] > 0:
            iy = top + chart_h - (vals["ideal"] - y_min) / (y_max - y_min) * chart_h
            body.append(f'<line x1="{start_x - 4:.1f}" y1="{iy:.1f}" x2="{start_x + total_w + 4:.1f}" y2="{iy:.1f}" stroke="#25324a" stroke-width="2" stroke-dasharray="4 3"/>')
            body.append(f'<text x="{start_x + total_w + 6:.1f}" y="{iy + 3:.1f}" class="tiny">H:{vals["ideal"]:.2f}</text>')
        line1, line2 = glabel.split("\n")
        body.append(f'<text x="{cx:.1f}" y="{top + chart_h + 22}" text-anchor="middle" class="label">{esc(line1)}</text>')
        body.append(f'<text x="{cx:.1f}" y="{top + chart_h + 38}" text-anchor="middle" class="small">{esc(line2)}</text>')

    lx = 110
    for idx, (_k, sname, scol) in enumerate(series):
        px = lx + idx * 175
        body.append(f'<rect x="{px}" y="495" width="14" height="14" rx="2" fill="{scol}"/>')
        body.append(f'<text x="{px + 20}" y="506" class="small">{esc(sname)}</text>')
    body.append('<line x1="985" y1="502" x2="1010" y2="502" stroke="#25324a" stroke-width="2" stroke-dasharray="4 3"/><text x="1016" y="506" class="small">Entropy bound</text>')
    body.append('<text x="36" y="538" class="small">Note: On OPT-1.3B (ReLU), adacode_topk drops to 1.214x (24/24 relu_act fallback), whereas contiguous_opt and zero_aware reach 1.456x.</text>')
    write_svg("cross_arch_adacode_comparison.svg", width, height, "\n".join(body), "Cross-architecture compression comparison")


def relu_zero_aware_ablation_svg(opt_exp: dict[str, Any], bench: dict[str, Any]) -> None:
    width, height = 1140, 520
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">OPT-1.3B ReLU bimodal exponent distribution &amp; selector ablation</text>',
        '<text x="36" y="63" class="subtitle">96.32% exact zeros sit at exp=0 (120+ bins away from nonzero peak exp=120..127), breaking Top-K contiguous window selection.</text>',
    ]

    # Left panel: Histogram of OPT mlp_act_fn (saved_tensors)
    mlp_cat = next(c for c in opt_exp["saved_tensors_summary"]["by_category"] if c["op_category"] == "mlp_act_fn")
    hist = mlp_cat["metrics"]["exponent_hist"]
    total = sum(hist)
    bins = [0] + list(range(115, 130))
    lx, ly, lw, lh = 75, 115, 480, 290
    body.append('<text x="75" y="98" class="section">A. OPT-1.3B mlp_act_fn exponent distribution (x-axis break)</text>')
    for tick in [0.0, 0.25, 0.50, 0.75, 1.0]:
        yy = ly + lh - tick * lh
        body.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx + lw}" y2="{yy:.1f}" class="grid"/>')
        body.append(f'<text x="{lx - 8}" y="{yy + 4:.1f}" text-anchor="end" class="small">{tick * 100:.0f}%</text>')
    body.append(f'<line x1="{lx}" y1="{ly}" x2="{lx}" y2="{ly + lh}" class="axis"/>')
    body.append(f'<line x1="{lx}" y1="{ly + lh}" x2="{lx + lw}" y2="{ly + lh}" class="axis"/>')

    bw = lw / len(bins)
    for idx, b in enumerate(bins):
        frac = hist[b] / max(1, total)
        bx = lx + idx * bw + 3
        bh = frac * lh
        by = ly + lh - bh
        col = "#2b7a55" if b == 0 else ("#5f91c6" if 119 <= b <= 126 else "#db8f36")
        body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(6.0, bw - 6):.1f}" height="{max(1.0, bh):.1f}" rx="2" fill="{col}"/>')
        if b == 0 or b in (118, 121, 124, 127):
            body.append(f'<text x="{bx + (bw - 6) / 2:.1f}" y="{ly + lh + 18}" text-anchor="middle" class="tiny">{b}</text>')
        if b == 0:
            body.append(f'<text x="{bx + 26:.1f}" y="{by + 16:.1f}" class="label" fill="#2b7a55">exp=0: {frac * 100:.2f}%</text>')
    # Annotate nonzero tail
    body.append(f'<rect x="{lx + bw + 4:.1f}" y="{ly + lh - 46}" width="{lw - bw - 10:.1f}" height="40" rx="6" fill="#eef4fb" stroke="#9bb8d8"/>')
    nonzero_pct = (1.0 - hist[0] / total) * 100.0
    body.append(f'<text x="{lx + bw + 14:.1f}" y="{ly + lh - 29}" class="small">Nonzero tail (exp 115..129): {nonzero_pct:.2f}%</text>')
    body.append(f'<text x="{lx + bw + 14:.1f}" y="{ly + lh - 13}" class="tiny">adacode_topk picks [120..126], missing 96.3% zeros at exp=0!</text>')
    body.append(f'<text x="{lx + bw:.1f}" y="{ly + lh + 18}" text-anchor="middle" class="tiny">gap</text>')
    body.append(f'<text x="{lx + lw / 2:.1f}" y="{ly + lh + 38}" text-anchor="middle" class="small">BF16 Exponent Bin (e=0 vs e=115..129)</text>')

    # Right panel: Selector CR comparison across OPT relu_act, OPT global saved BF16, and C++ relu_sparse (52% zero)
    rx, ry, rw, rh = 640, 115, 450, 290
    body.append('<text x="640" y="98" class="section">B. Selector CR on bimodal ReLU workloads</text>')
    y_min, y_max = 0.8, 1.85
    for tick in [1.0, 1.2, 1.4, 1.6, 1.8]:
        yy = ry + rh - (tick - y_min) / (y_max - y_min) * rh
        body.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx + rw}" y2="{yy:.1f}" class="grid"/>')
        body.append(f'<text x="{rx - 8}" y="{yy + 4:.1f}" text-anchor="end" class="small">{tick:.1f}x</text>')
    body.append(f'<line x1="{rx}" y1="{ry}" x2="{rx}" y2="{ry + rh}" class="axis"/>')
    body.append(f'<line x1="{rx}" y1="{ry + rh}" x2="{rx + rw}" y2="{ry + rh}" class="axis"/>')

    opt_relu_fwd = next(r for r in opt_exp["by_operator"] if r["operator"] == "relu_act")
    opt_mc = opt_exp["saved_tensors_summary"]["multi_codec_byte_weighted_cr"]
    cpp_relu = {r["selector"]: r["cr"] for r in bench["rows"] if r["workload"] == "relu_sparse"}

    comp_groups = [
        ("OPT relu_act\n(96.3% zero)", opt_relu_fwd["adacode_topk_cr"], opt_relu_fwd["adacode_compression_ratio_weighted"], opt_relu_fwd["zero_aware_cr"]),
        ("OPT Saved BF16\n(all ops)", opt_mc["adacode_topk"], opt_mc["contiguous_opt"], opt_mc["zero_aware"]),
        ("C++ relu_sparse\n(52.0% zero)", cpp_relu["adacode_topk"], cpp_relu["contiguous_opt"], cpp_relu["zero_aware"]),
    ]
    gw = rw / len(comp_groups)
    bw2 = 30
    for gi, (gname, tk, co, za) in enumerate(comp_groups):
        cx = rx + gw * (gi + 0.5)
        for si, (val, col) in enumerate([(tk, "#c77d7d"), (co, "#5f91c6"), (za, "#2b7a55")]):
            bx = cx - 49 + si * 34
            by = ry + rh - (val - y_min) / (y_max - y_min) * rh
            bh = ry + rh - by
            body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw2}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            body.append(f'<text x="{bx + bw2 / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" class="tiny">{val:.3f}</text>')
        l1, l2 = gname.split("\n")
        body.append(f'<text x="{cx:.1f}" y="{ry + rh + 18}" text-anchor="middle" class="label">{esc(l1)}</text>')
        body.append(f'<text x="{cx:.1f}" y="{ry + rh + 34}" text-anchor="middle" class="small">{esc(l2)}</text>')

    body += [
        '<rect x="650" y="472" width="14" height="14" rx="2" fill="#c77d7d"/><text x="670" y="483" class="small">adacode_topk (paper heuristic)</text>',
        '<rect x="855" y="472" width="14" height="14" rx="2" fill="#5f91c6"/><text x="875" y="483" class="small">contiguous_opt</text>',
        '<rect x="985" y="472" width="14" height="14" rx="2" fill="#2b7a55"/><text x="1005" y="483" class="small">zero_aware</text>',
    ]
    write_svg("relu_zero_aware_ablation.svg", width, height, "\n".join(body), "OPT-1.3B ReLU ablation")


def saved_tensors_offload_policies_svg(exps: list[dict[str, Any]]) -> None:
    width, height = 1140, 520
    left, top, chart_w, chart_h = 85, 105, 995, 290
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">Effective AdaCode CR across real framework offload policies</text>',
        '<text x="36" y="63" class="subtitle">Best-selector byte-weighted CR (bars) and % of total unique saved BF16 bytes offloaded (labels above bars).</text>',
    ]
    y_min, y_max = 1.2, 1.50
    for tick in [1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5]:
        y = top + chart_h - (tick - y_min) / (y_max - y_min) * chart_h
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" class="grid"/>')
        body.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="small">{tick:.2f}x</text>')
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" class="axis"/>')
    body.append(f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" class="axis"/>')

    policies = [
        ("all_saved_bf16", "All Saved BF16 (save_on_cpu)", "#5f91c6"),
        ("layer_boundary_only", "Layer Boundary (cpu_ckpt)", "#70ad8d"),
        ("megatron_fine_grained", "Megatron Fine-Grained", "#e7a857"),
        ("selective_recompute_heavy_offload", "SAC + Heavy Offload", "#9b87c9"),
    ]
    gw = chart_w / len(exps)
    bw = 42
    gap = 8
    for gi, exp in enumerate(exps):
        cx = left + gw * (gi + 0.5)
        pmap = {p["policy"]: p for p in exp["offload_policies"]}
        start_x = cx - (len(policies) * bw + (len(policies) - 1) * gap) / 2
        for si, (pkey, _pname, pcol) in enumerate(policies):
            p = pmap[pkey]
            cr = p["best_selector_cr"]
            share = p["share_of_saved_bf16"] * 100.0
            bx = start_x + si * (bw + gap)
            by = top + chart_h - (cr - y_min) / (y_max - y_min) * chart_h
            bh = top + chart_h - by
            body.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="4" fill="{pcol}"/>')
            body.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 18:.1f}" text-anchor="middle" class="tiny">{cr:.3f}x</text>')
            body.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" class="tiny">({share:.1f}%)</text>')
        body.append(f'<text x="{cx:.1f}" y="{top + chart_h + 24}" text-anchor="middle" class="label">{esc(exp["label"])}</text>')

    lx = 60
    for idx, (_pk, pname, pcol) in enumerate(policies):
        px = lx + idx * 265
        body.append(f'<rect x="{px}" y="458" width="14" height="14" rx="2" fill="{pcol}"/>')
        body.append(f'<text x="{px + 20}" y="469" class="small">{esc(pname)}</text>')
    body.append('<text x="36" y="498" class="small">Note: Selective recompute drops easy-to-compress norms/activations, so remaining heavy GEMMs (Qwen3 1.327x, Granite-MoE 1.337x) have slightly lower CR.</text>')
    write_svg("saved_tensors_offload_policies.svg", width, height, "\n".join(body), "Offload policies compression comparison")


def training_drift_and_layers_svg(base: dict[str, Any], exps: list[dict[str, Any]], bench: dict[str, Any]) -> None:
    width, height = 1140, 520
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">Cross-architecture layer depth profiles &amp; multi-step training drift</text>',
        '<text x="36" y="63" class="subtitle">Normalized layer depth AdaCode CR (left) and 6-8 step KL drift vs. Ryzen 7 9800X3D C++17 4T decode throughput (right).</text>',
    ]

    # Left panel: normalized layer depth (0..1)
    lx, ly, lw, lh = 75, 115, 480, 290
    body.append('<text x="75" y="98" class="section">A. AdaCode CR across normalized layer depth</text>')
    y_min, y_max = 1.30, 1.50
    for tick in [1.30, 1.35, 1.40, 1.45, 1.50]:
        yy = ly + lh - (tick - y_min) / (y_max - y_min) * lh
        body.append(f'<line x1="{lx}" y1="{yy:.1f}" x2="{lx + lw}" y2="{yy:.1f}" class="grid"/>')
        body.append(f'<text x="{lx - 8}" y="{yy + 4:.1f}" text-anchor="end" class="small">{tick:.2f}x</text>')
    body.append(f'<line x1="{lx}" y1="{ly}" x2="{lx}" y2="{ly + lh}" class="axis"/>')
    body.append(f'<line x1="{lx}" y1="{ly + lh}" x2="{lx + lw}" y2="{ly + lh}" class="axis"/>')
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xx = lx + frac * lw
        body.append(f'<text x="{xx:.1f}" y="{ly + lh + 18}" text-anchor="middle" class="small">{int(frac * 100)}%</text>')
    body.append(f'<text x="{lx + lw / 2:.1f}" y="{ly + lh + 38}" text-anchor="middle" class="small">Normalized Layer Depth (0% = Input Layer, 100% = Final Layer)</text>')

    curves: list[tuple[str, str, list[tuple[float, float]]]] = [
        (
            "Qwen3-0.6B",
            "#8aa4be",
            [(i / max(1, len(base["by_layer"]) - 1), r["adacode_cr"]) for i, r in enumerate(base["by_layer"])],
        )
    ]
    colors = {"Qwen3-1.7B": "#2b6cb0", "OPT-1.3B": "#2b7a55", "Granite-MoE-1B": "#d97706", "Mamba-1.4B": "#7c3aed"}
    for exp in exps:
        bl = exp["by_layer"]
        pts = [(i / max(1, len(bl) - 1), r["adacode_compression_ratio_weighted"]) for i, r in enumerate(bl)]
        curves.append((exp["label"], colors[exp["label"]], pts))

    for cname, ccol, pts in curves:
        pstr = " ".join(f"{lx + f * lw:.1f},{ly + lh - (v - y_min) / (y_max - y_min) * lh:.1f}" for f, v in pts)
        dash = ' stroke-dasharray="5 3"' if cname == "Qwen3-0.6B" else ""
        body.append(f'<polyline points="{pstr}" fill="none" stroke="{ccol}" stroke-width="2.3"{dash}/>')

    for idx, (cname, ccol, _pts) in enumerate(curves):
        px = 75 + idx * 105
        body.append(f'<line x1="{px}" y1="472" x2="{px + 18}" y2="472" stroke="{ccol}" stroke-width="3"/>')
        body.append(f'<text x="{px + 22}" y="476" class="tiny">{esc(cname)}</text>')

    # Right panel: Multi-step KL drift & Frozen vs Online CR + C++ 9800X3D summary bars
    rx, ry, rw, rh = 640, 115, 450, 155
    body.append('<text x="640" y="98" class="section">B. Multi-step KL drift vs. Step-0 (bits) &amp; Online Adjuster</text>')
    kl_max = 0.005
    for tick in [0.0, 0.0025, 0.005]:
        yy = ry + rh - (tick / kl_max) * rh
        body.append(f'<line x1="{rx}" y1="{yy:.1f}" x2="{rx + rw}" y2="{yy:.1f}" class="grid"/>')
        body.append(f'<text x="{rx - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tiny">{tick:.4f}</text>')
    body.append(f'<line x1="{rx}" y1="{ry}" x2="{rx}" y2="{ry + rh}" class="axis"/>')
    body.append(f'<line x1="{rx}" y1="{ry + rh}" x2="{rx + rw}" y2="{ry + rh}" class="axis"/>')
    for s in range(8):
        xx = rx + s / 7 * rw
        body.append(f'<text x="{xx:.1f}" y="{ry + rh + 15}" text-anchor="middle" class="tiny">s{s}</text>')
    for exp in exps:
        st = exp["drift_analysis"]["steps"]
        pstr = " ".join(
            f"{rx + row['step'] / 7 * rw:.1f},{ry + rh - min(kl_max, row['mean_kl_vs_step0_bits']) / kl_max * rh:.1f}"
            for row in st
        )
        body.append(f'<polyline points="{pstr}" fill="none" stroke="{colors[exp["label"]]}" stroke-width="2.2"/>')
    body.append('<text x="640" y="297" class="tiny">6-8 steps (lr=1e-5): KL&lt;=0.0045b; step diff &lt;=0.0021x (final &lt;=0.0004x).</text>')

    # Lower-right panel: Native C++17 Ryzen 7 9800X3D throughput (Enc_1T vs Dec_1T vs Dec_4T)
    bx0, by0, bw0, bh0 = 640, 340, 450, 110
    body.append('<text x="640" y="325" class="section">C. Ryzen 7 9800X3D C++17 throughput (GB/s, best selector)</text>')
    picks = [
        ("rmsnorm", "contiguous_opt", "RMSNorm (2b)"),
        ("swiglu", "contiguous_opt", "SwiGLU (3b)"),
        ("relu_sparse", "zero_aware", "ReLU+Z (3b)"),
        ("moe_expert", "contiguous_opt", "MoE (3b)"),
    ]
    rmap = {(r["workload"], r["selector"]): r for r in bench["rows"]}
    row_h2 = bh0 / len(picks)
    max_g = 13.0
    for idx, (wl, sel, lbl) in enumerate(picks):
        r = rmap[(wl, sel)]
        yy = by0 + idx * row_h2
        body.append(f'<text x="{bx0 + 95}" y="{yy + 16}" text-anchor="end" class="tiny">{esc(lbl)}</text>')
        bar_left = bx0 + 102
        avail_w = bw0 - 105
        # Show Dec_4T bar + Enc_1T marker
        w4 = r["dec_4t_gbps"] / max_g * avail_w
        w1d = r["dec_1t_gbps"] / max_g * avail_w
        w1e = r["enc_1t_gbps"] / max_g * avail_w
        body.append(f'<rect x="{bar_left}" y="{yy + 4}" width="{w4:.1f}" height="15" rx="3" fill="#5f91c6"/>')
        body.append(f'<rect x="{bar_left}" y="{yy + 4}" width="{w1d:.1f}" height="15" rx="2" fill="#2b6cb0"/>')
        body.append(f'<rect x="{bar_left}" y="{yy + 4}" width="{w1e:.1f}" height="15" rx="2" fill="#e7a857"/>')
        body.append(f'<text x="{bar_left + w4 + 6:.1f}" y="{yy + 15}" class="tiny">E1:{r["enc_1t_gbps"]:.2f} D1:{r["dec_1t_gbps"]:.2f} D4:{r["dec_4t_gbps"]:.2f}</text>')
    body += [
        '<rect x="640" y="472" width="12" height="12" fill="#e7a857"/><text x="656" y="482" class="tiny">Enc 1T</text>',
        '<rect x="715" y="472" width="12" height="12" fill="#2b6cb0"/><text x="731" y="482" class="tiny">Dec 1T</text>',
        '<rect x="790" y="472" width="12" height="12" fill="#5f91c6"/><text x="806" y="482" class="tiny">Dec 4T (GB/s)</text>',
    ]
    write_svg("training_drift_and_layers.svg", width, height, "\n".join(body), "Layer trends, training drift, and CPU throughput")


# ---------------------------------------------------------------------------
# Unified Report Generator
# ---------------------------------------------------------------------------

def md_table(headers: list[str], alignments: list[str], rows: list[list[str]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "|" + "|".join(alignments) + "|"
    body = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def _rate_pct(ratio: float) -> float:
    return (1.0 - 1.0 / ratio) * 100.0 if ratio > 0 else 0.0


def write_unified_report(
    base: dict[str, Any],
    qwen17: dict[str, Any],
    opt13: dict[str, Any],
    granite: dict[str, Any],
    mamba: dict[str, Any],
    bench: dict[str, Any],
) -> None:
    exps = [
        ("Qwen3-1.7B", qwen17),
        ("OPT-1.3B", opt13),
        ("Granite-3.1-1B-A400M", granite),
        ("Mamba-1.4B", mamba),
    ]

    # Executive cross-model table
    exec_rows: list[list[str]] = [
        [
            "Qwen3-0.6B (基线)",
            "Dense SwiGLU + GQA + QK-Norm",
            "CPU BF16 前向",
            "—",
            f"{_rate_pct(1.3728):.2f}%",
            f"{_rate_pct(1.3731):.2f}%",
            f"—（前向 {_rate_pct(1.3731):.2f}%）",
            "—",
            "—",
            "—",
            "—",
            "448/448",
        ]
    ]
    for label, d in exps:
        tr = d["training"]
        fwd = d["forward_hook_summary"]
        sv = d["saved_tensors_summary"]
        mc = sv["multi_codec_byte_weighted_cr"]
        arch_tag = {
            "qwen3": "Dense SwiGLU + GQA",
            "opt": "ReLU + LayerNorm + MHA",
            "granite_moe": "Sparse MoE (32E Top-8)",
            "mamba": "Selective SSM (48L)",
        }[d["arch"]]
        exec_rows.append([
            label,
            arch_tag,
            f"5070 Ti BF16 ({tr['steps']} 步, bs={tr['batch_size']}, seq={tr['seq_len']})",
            f"{tr['peak_vram_gib']:.2f} GiB",
            f"{_rate_pct(fwd['adacode_topk']['compression_ratio']):.2f}%",
            f"{_rate_pct(fwd['contiguous_opt']['compression_ratio']):.2f}%",
            f"{_rate_pct(mc['zero_aware']):.2f}%",
            f"{sv['unique_activation_bytes'] / 1e6:,.1f} MB ({sv['dedup_ratio']:.2f}× 去重)",
            f"{sv['bf16_share_of_unique_activation'] * 100:.1f}%",
            f"{_rate_pct(mc['huffman_exp']):.2f}%",
            f"{_rate_pct(mc['bitplane']):.2f}%",
            f"{fwd['contiguous_opt']['bit_exact_passed']}/{fwd['n_combinations']}",
        ])

    exec_table = md_table(
        [
            "模型",
            "核心架构",
            "运行模式",
            "峰值显存",
            "前向 Top-K",
            "前向 Contig",
            "Saved BF16 AdaCode*",
            "Saved 去重总流量",
            "Saved BF16 占比",
            "ExpHuffman",
            "BitPlane",
            "Bit-Exact",
        ],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        exec_rows,
    )

    # Paper table
    paper_rows = [
        [p["model"], f"{p['compressed_pct']:.2f}%", f"{p['reduction_pct']:.2f}%"]
        for p in base["paper_models"]
    ]
    paper_table = md_table(
        ["论文模型", "原论文 `压后/压前` 占比", "压缩率 `(1 - 压后/压前) × 100%`"],
        ["---", "---:", "---:"],
        paper_rows,
    )

    # Theory table
    theory_rows = [
        [str(k), str(2**k - 1), f"{8 + k:.1f}", f"{(8 - k) / 16 * 100:.2f}%", f"{(8 - k - 8 * 0.06) / 16 * 100:.2f}%"]
        for k in (1, 2, 3, 4)
    ]
    theory_table = md_table(
        ["`k`", "连续 exponent 数", "理想 bits/value", "理想压缩率 (`q=0%`)", "`q=6%` 压缩率"],
        ["---:", "---:", "---:", "---:", "---:"],
        theory_rows,
    )

    # Qwen3-0.6B original tables (exact preservation)
    q06_op_rows = [
        [
            r["operator"],
            f"{r['exp_entropy_bits']:.3f}",
            f"{r['zero_ratio'] * 100:.4f}%",
            f"{r['range7_coverage']:.3f}",
            f"{r['adjacent_cosine_mean']:.3f}",
            f"{r['adjacent_delta_mean']:.3f}",
            f"{_rate_pct(r['adacode_cr']):.1f}%",
            f"{r['mean_nbits']:.3f}",
        ]
        for r in base["by_operator"]
    ]
    q06_op_table = md_table(
        ["Operator", "H(exp)", "Zero", "Range-7", "Adj. cosine", "Adj. delta", "AdaCode 压缩率", "Mean nbits"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        q06_op_rows,
    )

    q06_layer_rows = [
        [
            str(r["layer"]),
            f"{r['exp_entropy_bits']:.3f}",
            f"{r['zero_ratio'] * 100:.4f}%",
            f"{r['adjacent_cosine_mean']:.3f}",
            f"{_rate_pct(r['adacode_cr']):.1f}%",
            f"{r['mean_nbits']:.3f}",
        ]
        for r in base["by_layer"]
    ]
    q06_layer_table = md_table(
        ["Layer", "H(exp)", "Zero", "Adj. cosine", "AdaCode 压缩率", "Mean nbits"],
        ["---:", "---:", "---:", "---:", "---:", "---:"],
        q06_layer_rows,
    )

    # Qwen3-0.6B vs Qwen3-1.7B operator side-by-side table
    q17_op_map = {r["operator"]: r for r in qwen17["by_operator"]}
    q06_q17_rows = []
    for r06 in base["by_operator"]:
        op = r06["operator"]
        r17 = q17_op_map[op]
        q06_q17_rows.append([
            op,
            f"{r06['exp_entropy_bits']:.3f}",
            f"{_rate_pct(r06['adacode_cr']):.1f}%",
            f"{r17['exp_entropy_bits']:.3f}",
            f"{r17['adjacent_cosine_mean']:.3f}",
            f"{_rate_pct(r17['adacode_compression_ratio_weighted']):.1f}%",
            f"{r17['mean_nbits']:.3f}",
        ])
    q06_q17_table = md_table(
        ["Operator", "0.6B H(exp)", "0.6B 压缩率", "1.7B H(exp)", "1.7B Adj. cos", "1.7B 压缩率", "1.7B Mean nbits"],
        ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
        q06_q17_rows,
    )

    # Cross-architecture notable operators table
    def fmt_op_row(model_lbl: str, r: dict[str, Any]) -> list[str]:
        cos = f"{r['adjacent_cosine_mean']:.3f}" if r["adjacent_cosine_mean"] is not None else "—"
        return [
            model_lbl,
            r["operator"],
            f"{r['exp_entropy_bits']:.3f}",
            f"{r['zero_ratio'] * 100:.2f}%",
            f"{r['range7_coverage']:.3f}",
            cos,
            f"{_rate_pct(r['adacode_topk_cr']):.1f}%",
            f"{_rate_pct(r['adacode_compression_ratio_weighted']):.1f}%",
            f"{_rate_pct(r['zero_aware_cr']):.1f}%",
            str(r["raw_fallback_topk"]),
        ]

    opt_map = {r["operator"]: r for r in opt13["by_operator"]}
    gran_map = {r["operator"]: r for r in granite["by_operator"]}
    mamba_map = {r["operator"]: r for r in mamba["by_operator"]}

    cross_op_rows = [
        fmt_op_row("Qwen3-1.7B", q17_op_map["resid_pre"]),
        fmt_op_row("Qwen3-1.7B", q17_op_map["attention_out"]),
        fmt_op_row("Qwen3-1.7B", q17_op_map["k_norm"]),
        fmt_op_row("Qwen3-1.7B", q17_op_map["mlp_act"]),
        fmt_op_row("Qwen3-1.7B", q17_op_map["down_proj"]),
        fmt_op_row("OPT-1.3B", opt_map["resid_pre"]),
        fmt_op_row("OPT-1.3B", opt_map["fc1"]),
        fmt_op_row("OPT-1.3B", opt_map["relu_act"]),
        fmt_op_row("OPT-1.3B", opt_map["fc2"]),
        fmt_op_row("Granite-MoE-1B", gran_map["resid_pre"]),
        fmt_op_row("Granite-MoE-1B", gran_map["moe_router_weights"]),
        fmt_op_row("Granite-MoE-1B", gran_map["moe_gate_pre_act"]),
        fmt_op_row("Granite-MoE-1B", gran_map["moe_act"]),
        fmt_op_row("Granite-MoE-1B", gran_map["moe_experts_out"]),
        fmt_op_row("Mamba-1.4B", mamba_map["resid_pre"]),
        fmt_op_row("Mamba-1.4B", mamba_map["norm"]),
        fmt_op_row("Mamba-1.4B", mamba_map["in_proj"]),
        fmt_op_row("Mamba-1.4B", mamba_map["x_proj"]),
        fmt_op_row("Mamba-1.4B", mamba_map["out_proj"]),
    ]
    cross_op_table = md_table(
        ["模型", "Operator", "H(exp)", "Zero", "Range-7", "Adj. cos", "Top-K 压缩率", "Contig 压缩率", "Zero-Aware 压缩率", "Top-K Fallback"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        cross_op_rows,
    )

    # Saved tensors category table across all 4 trained models
    saved_cat_rows: list[list[str]] = []
    for label, d in exps:
        sv = d["saved_tensors_summary"]
        total_b = max(1, sv["total_unique_bf16_bytes"])
        for c in sv["by_category"]:
            if c["unique_bf16_bytes"] <= 0:
                continue
            m = c["metrics"]
            mc = c["multi_codec"]
            saved_cat_rows.append([
                label,
                c["op_category"],
                f"{c['logical_bytes_all_dtypes'] / 1e6:,.1f} MB",
                f"{c['unique_bytes_all_dtypes'] / 1e6:,.1f} MB",
                f"{c['unique_bf16_bytes'] / 1e6:,.1f} MB",
                f"{c['unique_bf16_bytes'] / total_b * 100:.1f}%",
                f"{m['exp_entropy_bits']:.3f}",
                f"{m['zero_ratio'] * 100:.2f}%",
                f"{_rate_pct(mc['adacode_topk']['compression_ratio']):.1f}%",
                f"{_rate_pct(mc['contiguous_opt']['compression_ratio']):.1f}%",
                f"{_rate_pct(mc['huffman_exp']['compression_ratio']):.1f}%",
                f"{_rate_pct(mc['bitplane']['compression_ratio']):.1f}%",
            ])
    saved_cat_table = md_table(
        ["模型", "Saved 算子类", "逻辑引用(全精度)", "去重占用(全精度)", "去重 BF16", "BF16 占比", "H(exp)", "Zero", "Top-K 压缩率", "Contig/ZA 压缩率", "Huffman", "BitPlane"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        saved_cat_rows,
    )

    # Offload policies table
    policy_names = {
        "all_saved_bf16": "All Saved BF16 (`save_on_cpu`)",
        "layer_boundary_only": "Layer Boundary (`cpu_checkpointing`)",
        "megatron_fine_grained": "Megatron Fine-Grained Submodules",
        "selective_recompute_heavy_offload": "SAC + Heavy Offload",
    }
    policy_rows: list[list[str]] = []
    for label, d in exps:
        for p in d["offload_policies"]:
            policy_rows.append([
                label,
                policy_names[p["policy"]],
                f"{p['unique_bf16_bytes'] / 1e6:,.1f} MB",
                f"{p['share_of_saved_bf16'] * 100:.1f}%",
                f"{_rate_pct(p['adacode_topk_cr']):.2f}%",
                f"{_rate_pct(p['contiguous_opt_cr']):.2f}%",
                f"{_rate_pct(p['zero_aware_cr']):.2f}%",
            ])
    policy_table = md_table(
        ["模型", "框架卸载策略", "目标 BF16 字节", "占全量 BF16", "Top-K 压缩率", "Contig 压缩率", "Zero-Aware 压缩率"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:"],
        policy_rows,
    )

    # Drift summary table
    drift_rows: list[list[str]] = []
    for label, d in exps:
        dr = d["drift_analysis"]
        max_kl = max(s["mean_kl_vs_step0_bits"] for s in dr["steps"])
        drift_rows.append([
            label,
            f"{d['training']['steps']} 步",
            f"{d['training']['loss_start']:.4f} → {d['training']['loss_end']:.4f}",
            f"{max_kl:.5f} bit",
            f"{_rate_pct(dr['steps'][0]['per_step_oracle_cr']):.2f}%",
            f"{_rate_pct(dr['final_frozen_cr']):.2f}%",
            f"{_rate_pct(dr['final_online_cr']):.2f}%",
            f"{_rate_pct(dr['final_oracle_cr']):.2f}%",
            str(dr["total_online_updates"]),
        ])
    drift_table = md_table(
        ["模型", "训练步数", "Loss 变化", "最大 KL 漂移", "Step-0 压缩率", "末步 Frozen", "末步 Online", "末步 Oracle", "在线更新次数"],
        ["---", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---:"],
        drift_rows,
    )

    # C++ benchmark table (selected key rows + traffic amplification)
    bench_rows: list[list[str]] = []
    for r in bench["rows"]:
        traffic_cpu = 4.0 + 2.0 / r["cr"]
        bench_rows.append([
            r["workload"],
            r["selector"],
            r["mode"],
            f"{_rate_pct(r['cr']):.1f}%",
            f"{r['enc_1t_gbps']:.2f}",
            f"{r['dec_1t_gbps']:.2f}",
            f"{r['dec_4t_gbps']:.2f}",
            f"{traffic_cpu:.2f}D ({traffic_cpu / 2.0:.2f}×)",
            "PASS" if r["bit_exact"] else "FAIL",
        ])
    bench_table = md_table(
        ["Workload (8 MiB)", "Selector", "Mode", "压缩率", "Enc 1T (GB/s)", "Dec 1T (GB/s)", "Dec 4T (GB/s)", "CPU DRAM 流量 `(6-2p)D`", "BitExact"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---"],
        bench_rows,
    )

    # Build unified Markdown document
    lines = [
        "# 大模型训练期 GPU→CPU Activation Offload 背景、多架构实测特征与 AdaCode 无损压缩实验报告",
        "",
        "> 本文在原有 `Qwen3-0.6B` CPU BF16 前向采样报告的基础上进行完整拉通整合：从**训练期 GPU→CPU Activation Offload 的真实工程背景与算子粒度**出发，系统推导 **AdaCode 无损压缩原理与 bit-budget 上限**，并基于本地 **NVIDIA GeForce RTX 5070 Ti（16 GiB）** 与 **AMD Ryzen 7 9800X3D** 平台完成 **4 种代表性模型架构（Dense SwiGLU、ReLU+LayerNorm、Sparse MoE、Selective SSM）的真实 BF16 全参训练与 `torch.autograd.graph.saved_tensors_hooks` CPU Offload 实验**，给出跨架构数据特征、选择器消融（`adacode_topk` vs `contiguous_opt` vs `zero_aware`）、多 Codec 对比、框架卸载策略收益与本地 CPU 吞吐/DRAM 带宽闭环结论。",
        "",
        "---",
        "",
        "## 1. 结论摘要与跨架构全景总览",
        "",
        "本报告共覆盖 **5 个模型、4 类架构家族**：既完整保留 `Qwen3-0.6B`（28 层，448 个 `(layer, operator)` 组合，CPU BF16 前向基线），又在本地 RTX 5070 Ti 上执行了 **4 组真实全参数 BF16 训练 + `saved_tensors_hooks` 真实 CPU Offload 实验**（`Qwen3-1.7B`、`OPT-1.3B`、`Granite-3.1-1B-A400M` MoE、`Mamba-1.4B` Selective SSM）。所有前向与反向保存张量采样均完成 **100% Bit-Exact Round-Trip** 验证。",
        "",
        exec_table,
        "",
        "> *注：`Saved BF16 AdaCode*`、`ExpHuffman`、`BitPlane` 列采用各 `saved_tensors_hooks` 算子类别的 16,384 元素池化样本按真实物理去重 BF16 字节加权得出（100% Bit-Exact）；第 7.2 节策略仿真采用 32,768 元素样本（`all_saved_bf16` 对应为 `25.93%` / `31.32%` / `25.89%` / `24.45%`，两者口径差异 $\\le 0.06$ 个百分点）。在所有已测模型上 `contiguous_opt` 与 `zero_aware` 压缩率相等（而在 C++ `relu_sparse` 52% 零值场景下 `zero_aware` 显著领先）。",
        "",
        "### 核心发现速览",
        "",
        "1. **真实训练中 GPU→CPU Offload 的定位高度依赖互联与上下文长度**：在 PCIe Gen4/Gen5 集群上，FlashAttention + 选择性重计算（SAC）+ 序列并行仍是第一防线；但在**超长上下文（32K–1M）**、**流水线 1F1B/ZB 早期 Stage**、**稀疏 MoE**、**GH200/GB200 NVLink-C2C（900 GB/s–1.8 TB/s）** 以及 **16–24 GiB 显存受限微调/RLHF** 五大场景下，Activation Offload 正成为刚需甚至直接替代部分重计算（Poolside 实测 **+6%–13%** 吞吐，MaxText DeepSeek-V3 实测 **+57%**）。",
        "2. **前向采样高估真实卸载压缩率——真实 `saved_tensors_hooks` 必须做字节加权与存储去重**：`Qwen3-0.6B`（`27.17%`）与 `Qwen3-1.7B`（前向 `28.42%`）的等权算子均值明显高于真实物理卸载流量（`Qwen3-1.7B` 16K 池化加权为 **`25.87%`**，32K 全量策略口径为 **`25.93%`**；`Granite-MoE-1B` 前向 `28.83%` → 真实 **`25.84%`**）。原因是真实卸载流量高度集中于 SwiGLU MLP 家族（4 类张量合计占 Qwen3-1.7B BF16 字节的 **63.2%**，其中 `mlp_gate_mul` 与 `mlp_down` 共占 **43.7%**）与 `moe_experts`（占 Granite-MoE BF16 字节的 **79.3%**），这些张量指数熵更高（`3.15–3.44 bit`）。",
        "3. **官方 `adacode_topk` 在 ReLU 双峰分布上严重失效，`contiguous_opt`/`zero_aware` 提升至 31.31%**：在 `OPT-1.3B`（ReLU+LayerNorm）真实训练中，`relu_act`/`mlp_act_fn` 精确零值率高达 **96.28%–96.32%**（占全模型 BF16 卸载字节的 **33.1%**），导致原版论文 `adacode_topk` 在 **24 / 24 层全部触发 Raw Fallback（0.00%）**，全局可卸载 BF16 压缩率跌至 **17.65%**（32K 策略口径 **17.65%**）；而修复窗口选择后的 `contiguous_opt`/`zero_aware` 在 `relu_act` 上达到 **41.66%**（池化 **41.25%**），将全局有效压缩率提升 **+13.67 个百分点**至 **31.31%**（32K 策略口径 **31.32%**，从 17.65% 升至 31.32%；在 52% 零值的 C++ `relu_sparse` 中，`zero_aware` 更是以 **30.02%** 领先 `contiguous_opt` 19.55% 与 `adacode_topk` -0.10%）。",
        "4. **非 Transformer 架构与混合精度暴露出 FP32 隐形流量瓶颈**：在 `Mamba-1.4B` 纯 PyTorch Selective Scan 训练中，83.5% 的唯一保存激活字节为 **FP32 跨时间步扫描隐状态**（40.19 GB / 48.13 GB），BF16 仅占 **16.5%** 且 `ssm_scan_proj` 指数熵达 `4.081 bit`（BF16 压缩率 `24.42%`）；即使在 `Qwen3-1.7B` 中，未融合 `Qwen3RMSNorm` 也保存了占 `norm` 总字节 66.7% 的 FP32 中间态。**Operator 融合与 FP32 压缩/消除必须与 BF16 Codec 协同设计。**",
        "5. **多步漂移稳定且本地 C++17 并行解码可匹配中低速卸载流，但受制于 $(6-2p)D$ DRAM 放大**：6–8 步真实训练内 KL 漂移不超过 **0.00445 bit**，Frozen Step-0 码本与 Oracle 几乎重合；Ryzen 7 9800X3D 上 C++17 单核编码 **1.11–1.92 GB/s**、4 线程并行解码 **5.25–8.48 GB/s**，工程部署必须配合策略级选择性卸载，避免无差别压缩引发 2.7× 主机 DRAM 流量放大。",
        "",
        "### 1.1 AdaCode 论文定位与动态数据压缩动机",
        "",
        "AdaCode 论文题目为 *AdaCode: Adaptive Lossless Compression for BFloat16 KV Cache*（[EMNLP 2026](https://aclanthology.org/2026.emnlp-main.269/)，作者 Changshi Li、Peiyu Liu、Liang Chen、Yuyao Zhai、Jerry Zhijian Yang，开源实现见 [`lichangshiwhu/Adacode`](https://github.com/lichangshiwhu/Adacode)）。论文针对推理期 KV Cache 报告多模型平均压缩后容量为原始的 **71.78%**（`压后 / 压前` 剩余占比），按本仓库唯一口径 `(1 - 压后 / 压前) × 100%` 对应压缩率 **28.22%**，恢复结果 100% bit-exact。",
        "",
        paper_table,
        "",
        "> **口径说明（死限制）**：AdaCode 原论文中的 Compression Ratio 定义为 `压后 / 压前`（剩余占比，越小越好）；本仓库与本文统一使用唯一口径 **`压缩率 = (1 - 压后 / 压前) × 100%`**（越大越好，无压缩为 `0.00%`，膨胀为负值），见 [AGENTS.md](../../AGENTS.md)。",
        "",
        "论文附录指出，不同浮点格式的算术平均无损容量缩减为 **BF16 26.78%**、FP16 7.85%、FP8 E4M3 8.27%、FP8 E5M2 20.01%。BF16 的 exponent 占总位宽的一半（8/16 bit），使得只针对指数域编码即可获得显著无损收益；同时，LongBench 实测 exception rate 约 3%–8%（中位数 <6%），在 3-bit 短码模型下对应 **29.75%–27.25%**，3-bit 在各层配置中占绝对主流。",
        "",
        "自回归推理需要持续追加历史 token 的 KV Cache：",
        "",
        r"$$M_{KV}=2\times B\times T\times N_l\times N_{kv}\times d_h\times s$$",
        "",
        "例如在 32 层、8 KV head、$d_h=128$、$B=1$、BF16（$s=2$）配置下，4K 到 128K 上下文的 KV Cache 从 0.5 GiB 增长至 16 GiB。与静态权重相比，KV Cache 每步生成都动态产生新张量，因此要求极低的在线编码延迟、并行可解码布局与自适应码本机制——这与**训练期 Activation Offload 的动态 `saved_tensors` 卸载与反向预取约束高度相通，但训练态的算子多样性（SwiGLU、ReLU、MoE、SSM）与精度混合更为复杂**。",
        "",
        "| 方案类别 | 代表方法 | 数据精度 | 主要机制 | 在训练 Offload 中的主要代价 |",
        "|---|---|---|---|---|",
        "| 有损量化 | KIVI、HQQ、KVQuant | 有损 | 降低表示精度 | 可能影响梯度方向与收敛稳定性 |",
        "| 通用无损压缩 | ZipNN、DFloat11、Neuzip | bit-exact | 消除统计冗余（Huffman/ANS） | 动态建表、变长位流串行解码延迟高 |",
        "| AdaCode 路线 | BF16 连续指数窗短码 | bit-exact | 连续指数窗口、固定短码、异常流 | 需处理双峰零值、异常流前缀和与版本一致性 |",
        "",
        "---",
        "",
        "## 2. 训练期 GPU→CPU Activation Offload 背景与工程定位",
        "",
        "### 2.1 现实工程边界：PCIe 带宽墙与五大真实应用/增长场景",
        "",
        "在评估 Activation Offload 压缩的价值前，必须先回答一个关键工程问题：**真实大模型训练中，把 GPU Activation Offload 到 CPU 的场景到底多不多？**",
        "",
        "答案是**“分硬件互联与工作负载而定”**：在传统 PCIe 集群上并非无条件默认开启，而在超长上下文、流水线并行、MoE 以及新一代一致性超节点上正快速普及。",
        "",
        "- **为什么常规 PCIe 短序列训练优先用重计算（Activation Checkpointing）？** 以 NVIDIA H100 SXM 为例，其 BF16 稠密算力达 **989 TFLOPS**、HBM3 带宽 **3.35 TB/s**（[NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/)）；而 PCIe Gen5 x16 理论单向带宽仅 **~64 GB/s**（Gen4 x16 仅 **~31.5 GB/s**），存在超过 **50×** 带宽落差。在中等序列长度下，FlashAttention 配合 Selective Activation Checkpointing (SAC) 与 TP/SP/CP 即可把显存压入 HBM，朴素全量 PCIe Offload 反而容易让 GPU 等 H2D 传输。",
        "- **五大真实使用或快速增长的 GPU→CPU Activation Offload 场景：**",
        "",
        "| 场景类别 | 触发机制与痛点 | 代表框架 / 论文 | 公开量化数据 / 工程事实 |",
        "|---|---|---|---|",
        "| **1. 超长上下文训练 (32K–1M)** | FlashAttention 消除 $O(s^2)$ 后，线性激活项 $O(sbh)$ 仍随序列长度线性撑爆单卡 HBM | Megatron-Core、Ulysses ([arXiv:2309.14509](https://arxiv.org/abs/2309.14509))、Ring Attention ([arXiv:2310.01889](https://arxiv.org/abs/2310.01889))、SuperOffload-Ulysses ([arXiv:2509.21271](https://arxiv.org/abs/2509.21271)) | SuperOffload-Ulysses 在 8× GH200 上将 13B 模型上下文推至 **1M token**（较 Ulysses-SP **8×** 扩展） |",
        "| **2. 流水线并行 (1F1B / Interleaved / ZB)** | 第 $i$ 阶段需滞留 $p-i$ 个 in-flight microbatch；Interleaved 1F1B 增加 $\\frac{p-1}{vp}$ 倍；ZB2P 达 2× 1F1B；DualPipe 压至 $PP+1$ | Megatron-Core `PipelineOffloadManager`、PipeOffload ([arXiv:2503.01328](https://arxiv.org/abs/2503.01328))、ZB2P ([arXiv:2401.10241](https://arxiv.org/abs/2401.10241))、DualPipe ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437)) | PipeOffload 实测大多数流水线配置下 **$\\ge 50\\%$ 至 100%** 激活可卸载且吞吐损可忽略，峰值显存降最高 **3/4**，吞吐提升最高 **19%** |",
        "| **3. 稀疏 MoE 训练** | Top-$k$ 路由使 `expert_fc1` / `moe_act` 激活随路由倍数膨胀，而单专家计算密度分摊后重算代价高 | Megatron-Core `--fine-grained-activation-offloading` ([文档](https://docs.nvidia.com/megatron-core/developer-guide/latest/api/core.pipeline_parallel.fine_grained_activation_offload.html)) | 精确对 `expert_fc1`、`moe_act`、`fused_group_mlp` 异步卸载以绕过专家激活显存墙 |",
        "| **4. NVLink-C2C 一致性超节点 (GH200 / GB200)** | 900 GB/s 双向 C2C 带宽（下一代 Vera-Rubin 达 1.8 TB/s）+ 海量主机 LPDDR5X，让**异步卸载比选择性重计算更快** | Poolside GB200 ([Blog](https://poolside.ai/blog/tools-of-the-trade-c2c-activation-offloading-on-grace-blackwell))、NVIDIA MaxText ([Blog](https://developer.nvidia.com/blog/reducing-high-bandwidth-memory-bottlenecks-in-jax-based-llm-training-with-host-offloading/))、SuperOffload ([arXiv:2509.21271](https://arxiv.org/abs/2509.21271)) | Poolside (Qwen3-30B-3A, 4× GB200) 比 SAC 快 **6%–13%**（额外峰值 HBM ~0.5%）；MaxText DeepSeek-V3 671B (128× GB200) 达 **908.2 TFLOP/s/卡**（比重计算 **+57%**） |",
        "| **5. 显存受限微调与 RLHF 后训练** | SFT/GRPO/PPO 在 16–80 GiB 卡上需同卡共存参考模型、Rollout 与梯度的激活缓存 | PyTorch [`save_on_cpu`](https://pytorch.org/docs/stable/generated/torch.autograd.graph.saved_tensors_hooks.html)、`torchtune` `OffloadActivations`、`verl` `enable_activation_offload`、DeepSpeed `cpu_checkpointing` | 使单卡/小集群在不暴跌 batch size 下完成全参 BF16 训练（本实验即在 16 GiB RTX 5070 Ti 上以 **5.3–7.8 GiB** 峰值跑通 1.3B–1.7B 训练） |",
        "",
        "### 2.2 Checkpointing 与 Offloading 的定量权衡：从经典 $34sbh+5as^2b$ 到现代 SwiGLU+FlashAttention",
        "",
        "在传统 Pre-LN Transformer（MHA + GELU MLP + Dropout，16-bit 精度 $N_b=2$，Dropout mask 1 byte/elem）中，[Korthikanti et al. (arXiv:2205.05198, Sec. 4.1)](https://arxiv.org/abs/2205.05198) 给出单层激活内存总公式：",
        "",
        r"$$\text{Memory}_{\text{classic}} = 34\,sbh + 5\,as^2b = sbh\left(34 + 5\frac{as}{h}\right)\;\text{bytes}$$",
        "",
        "其中 LayerNorm 占 $4sbh$，Attention 线性部分+二次注意力矩阵占 $11sbh + 5as^2b$，MLP（$h \\to 4h \\to h$）占 $19sbh$。由于 $5as^2b$ 在长序列下占比超过 70% 且重算 FLOPs 低于 4%，Selective Activation Recomputation (SAC) 优先重算这部分注意力分数。",
        "",
        "然而在现代 LLM（**FlashAttention-2** [[arXiv:2307.08691](https://arxiv.org/abs/2307.08691)] + **GQA** 分组比 $g=N_q/N_{kv}$ + **RMSNorm** + **SwiGLU** $d_{ff}=\\alpha h$ + 无 Dropout）中，激活结构发生根本迁移：",
        "",
        "1. **Attention 二次项消失**：FlashAttention-2 仅保存 $(Q, K, V, O, \\text{LSE})$，经 PyTorch 底层存储去重（`q/k/v_proj` 共享输入，`o_proj` 消费 $O$）后，Attention + 2×RMSNorm 仅占约 $(8 + 4/g + 4/d_h)\\,sbh$（例如 $g=2, d_h=128$ 时约 **$10.03\\,sbh$**）。",
        "2. **SwiGLU MLP 成为绝对主体**：Eager PyTorch 执行 `down_proj(silu(gate_proj(x)) * up_proj(x))` 需保存共享输入（$2sbh$）、`gate_out`（$2\\alpha sbh$）、`silu(gate)`（$2\\alpha sbh$）、`up_out`（$2\\alpha sbh$）和 `down_proj` 输入（$2\\alpha sbh$），合计 **$(2 + 8\\alpha)\\,sbh$**（在 Qwen3 $\\alpha=3$ 下达 **$26.0\\,sbh$**，占单层理论激活 **~72.2%**）。",
        "",
        "![Activation memory breakdown](../assets/offload_operator_memory_breakdown.svg)",
        "",
        "决定一个算子采用 **Recompute** 还是 **Offload**，取决于其**重算算术强度（FLOP/Byte）**：",
        "- **优先 Recompute**：Elementwise/SiLU/ReLU（0.5–4 FLOP/B）、RMSNorm/LayerNorm（2.5–5 FLOP/B）以及非 FA 下的 $QK^T$ Softmax；",
        "- **优先 Offload**：Linear GEMM 输入（`qkv_proj`、`o_proj`、`gate/up`、`down_proj`，重算需 $O(h)$–$O(d_{ff})$ FLOP/B）、MoE 专家中间态（`expert_fc1` / `moe_act`）、超长上下文下的 FlashAttention `core_attn`，以及 Checkpoint 层边界张量（`resid_pre`，仅 $2sbh$/层）。",
        "",
        "### 2.3 Offload 的一般是哪些层（Layer-Level）与哪些 Operator（Submodule-Level）？",
        "",
        "**层级（Layer-Level）策略**围绕反向传播的 **严格 LIFO（后进先出）** 顺序展开：",
        "- **前缀连续层卸载（$0 \\dots N_{\\text{offload}}-1$）**：Megatron-Core `cpu_offloading_num_layers`（[`transformer_config.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/transformer_config.py) 强制 $< N_{\\text{layers}}$）与 Transformer Engine [`get_cpu_offload_context`](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/api/py.html#transformer_engine.pytorch.get_cpu_offload_context) 仅卸载前缀层，保留末尾层在 GPU 上，使反向开始后能立即计算末尾层梯度并掩盖早期层的 H2D 预取延迟。",
        "- **流水线非对称卸载**：在 1F1B 中 Stage 0 持有 $p$ 份 microbatch 而末尾 Stage 仅 1 份，PipeOffload 与 Megatron-Core `PipelineOffloadManager` 对早期 Stage 分配更高卸载比例。",
        "- **混合 Checkpointing + Offload**：DeepSpeed [`cpu_checkpointing`](https://deepspeed.readthedocs.io/en/latest/activation-checkpointing.html) 与 PyTorch [`checkpoint(..., respect_saved_tensors_hooks=True)`](https://pytorch.org/docs/stable/checkpoint.html) 丢弃层内激活，仅将每层入口边界 `resid_pre` 卸载到 CPU。",
        "",
        "**算子级（Operator/Submodule-Level）**主流框架支持如下：",
        "",
        "| 框架 / 系统 | 卸载粒度 | 显式卸载目标与配置 | 异步与重叠机制 |",
        "|---|---|---|---|",
        "| **Megatron-Core** | 粗粒度层级 + **细粒度 Submodule 级** | `--fine-grained-activation-offloading --offload-modules`: `attn_norm`, `qkv_linear`, `core_attn`, `attn_proj`, `mlp_norm`, `expert_fc1`, `moe_act`, `fused_group_mlp`, `gdp_qkv`, `shortcut_post_norm` | [`fine_grained_activation_offload.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/pipeline_parallel/fine_grained_activation_offload.py) 独立 CUDA Stream 异步 D2H/H2D |",
        "| **Transformer Engine** | 连续前 $k$ 层区间 | `get_cpu_offload_context(num_layers, model_layers, offload_activations=True, retain_pinned_cpu_buffers, offload_stream)` | [`cpu_offload.py`](https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/pytorch/cpu_offload.py) Pinned Buffer + 专用 Stream |",
        "| **PyTorch / torchtune / verl / TorchTitan** | `saved_tensors_hooks` 拦截（阈值过滤 + SAC/图 pass） | `save_on_cpu`、`OffloadActivations(min_offload_size, use_pin_memory, use_streams)`、`enable_activation_offload`（注意 FSDP2 `CPUOffloadPolicy` 仅管参数/梯度/优化器，不含激活） | [`_activation_offloading.py`](https://github.com/meta-pytorch/torchtune/blob/main/torchtune/training/_activation_offloading.py) 按 Storage 去重 + 异步流；[TorchTitan `graph_trainer`](https://github.com/pytorch/torchtitan/tree/main/torchtitan/experiments/graph_trainer/README.md) 图级 SAC+Offload |",
        "| **DeepSpeed / SuperOffload** | 层边界 / Superchip 全栈协同 | `activation_checkpointing.cpu_checkpointing`、`partition_activations`；SuperOffload STV + GraceAdam | DeepSpeed 卸载重算边界；SuperOffload 面向 GH200 NVLink-C2C 比传统 ZeRO/FSDP-Offload 快 **2.5×–4×** |",
        "| **JAX / MaxText** | XLA 命名张量策略 | `remat_policy` 为 `decoder_layer_input`、`qkv_proj` 配置 `'offload'` (`pinned_host`) | XLA Latency-Hiding Scheduler 自动隐藏 HBM↔Host 传输 |",
        "",
        "### 2.4 PyTorch `saved_tensors_hooks` 真实机制与存储去重",
        "",
        "仅有前向 Hook 无法反映真实进入卸载队列的数据流，原因在于 PyTorch Autograd（`derivatives.yaml`）在反向图中保存的对象遵循特定规则：",
        "1. **权重剔除**：`MmBackward0` 同时保存激活输入 $X$ 与权重 $W$，必须按参数/Buffer 的 `data_ptr()` 过滤常驻 GPU 权重。",
        "2. **保存输入 vs 保存输出**：线性层保存**输入** $X$；`SiluBackward0`/`GeluBackward0` 保存**输入** `self`；**`ReluBackward0` (`threshold_backward`) 保存激活后输出 `result`**（与后续 `fc2` 输入相同！）；`RMSNorm`/`LayerNorm` 保存输入、归一化缩放方差 `rstd`（eager PyTorch 中常以 **FP32** 保存）；MoE 内部循环（如 `GraniteMoeExperts`）直接调用 `F.linear` 与 `act_fn`，唯有 `saved_tensors_hooks` 能捕获路由切片后的真实专家张量。",
        "3. **物理存储去重**：`q/k/v_proj` 共享同一份输入（**3× 逻辑冗余**），`gate/up_proj` 共享同一份输入（**2× 逻辑冗余**），OPT 中 `ReluBackward0` 与 `fc2` 共享同一份 `relu_out`。若不去重会高估卸载流量 **1.2×–1.6×**。",
        "",
        "---",
        "",
        "## 3. AdaCode 原理与理论压缩上限",
        "",
        "面对动态生成的训练 Activation，需要编解码路径极简、支持无锁多线程并行且 100% Bit-Exact 的专用 BF16 Codec。BF16 每个值由 **1 个 sign bit、8 个 exponent bit 和 7 个 mantissa bit** 组成。AdaCode 将 sign 与 mantissa 合成为 `sign_mass`（固定 1 byte/值），仅对指数部分搜索连续窗口（宽度 $2^k-1$）：窗口内指数用 $k$-bit 短码 `exponent - base_exp + 1` 表示，窗口外指数统一写 `code=0` 并把完整 8-bit exponent 写入 `exception stream`。",
        "",
        "![BF16 layout](../assets/adacode_bf16_layout.svg)",
        "",
        "![AdaCode pipeline](../assets/adacode_pipeline.svg)",
        "",
        "每 8 个值组成一个字节对齐的 Lane（占 $k$ 个 byte），每个 Block（本仓库默认 1,024 元素）保存异常值包含前缀和 `block_base`，使解码阶段可无锁并行定位 `exception stream`。同时，本仓库的 `ADAC v1` 格式增加 **`nbits = 0` Raw Fallback** 机制和 Header 中的 **`codebook_version` 字段**，分别解决高熵不可压缩张量体积膨胀与异步预取版本错配问题。",
        "",
        "![Exponent window](../assets/adacode_exponent_window.svg)",
        "",
        "### 3.1 8 元素编码算例与三个统计洞察",
        "",
        "取 `offset=119`、`k=3`（覆盖连续窗口 `[120, 126]`），输入 exponent 为 `[123, 125, 119, 120, 126, 124, 130, 122]`：",
        "",
        "| index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| exponent | 123 | 125 | 119 | 120 | 126 | 124 | 130 | 122 |",
        "| code | `100` | `110` | `000` | `001` | `111` | `101` | `000` | `011` |",
        "| outlier rank | — | — | 0 | — | — | — | 1 | — |",
        "",
        "主体指数流占 3 byte，异常流保存 `[119, 130]` 共 2 byte，`sign_mass` 流占 8 byte，合计 13 byte（原始 16 byte，不计 header 时压缩率为 **18.75%**，剩余占比 81.25%）。异常值的全局索引由 block 基址与块内前缀和计算：",
        "",
        r"$$Rank_i=\sum_{j=0}^{i-1}\mathbf{1}(c_j=0)$$",
        "",
        "AdaCode 成立依赖三个统计特性：**（1）指数低熵**（sign 与 mantissa 接近均匀，而指数高度集中）；**（2）指数连续性**（可用算术减法取代 256 项 LUT）；**（3）尺度稳定性**（对称连续分布的指数桶概率近似 $P(E=e)\\approx 2[F(2^{e-126})-F(2^{e-127})]$，缩放 $X'=2X$ 仅整体平移直方图）。离线校准提供初始窗口，在线调整器周期检查漂移并在块头携带版本号：",
        "",
        "![Calibration and adaptation](../assets/adacode_adaptation.svg)",
        "",
        "### 3.2 固定短码比特预算、12.5% 切换阈值与信息熵上限",
        "",
        "忽略 header、block metadata 与对齐时，设连续短码位宽为 $k$、窗口外异常比例为 $q=(n-m)/n$，则平均 bits/value 为 $B(k,q)=8+k+8q$，压缩率为：",
        "",
        r"$$R_{ideal}(k)=\frac{8-k}{16}\times 100\%,\qquad R(k,q)=\frac{8-k-8q}{16}\times 100\%,\qquad R_{entropy}=\frac{8-H(E)}{16}\times 100\%$$",
        "",
        "当将短码从 $L$ 增至 $L+1$ 时，只有异常率下降超过 **12.5 个百分点**（$q_L - q_{L+1} > 1/8 = 12.5\\%$）才划算。这一解析阈值直接解释了为何 3-bit 在正常密集分布中占主导，而在 ReLU 96% 零值分布中会切换至 $k=1$（或 `zero_aware` $k=3$）。",
        "",
        theory_table,
        "",
        "![AdaCode theoretical ceiling](../assets/adacode_theory.svg)",
        "",
        "---",
        "",
        "## 4. 实验设计与 RTX 5070 Ti 真机训练平台",
        "",
        "| 实验维度 | 硬件 / 软件 / 采样设计 |",
        "|---|---|",
        "| **GPU 计算节点** | 本地 1× NVIDIA GeForce RTX 5070 Ti（16,303 MiB VRAM），PyTorch `2.13.0+cu130`，Transformers `5.16.1` |",
        "| **CPU 编译平台** | AMD Ryzen 7 9800X3D（8 核心，AVX-512 BF16），22 GiB RAM，GCC 13.3.0 (`-DCMAKE_BUILD_TYPE=Release`) |",
        "| **训练方式** | 全参数 `torch.bfloat16`，`model.train()`，`SGD(lr=1e-5)`（避免额外优化器显存干扰激活测量），真实 16 段多域语料因果语言建模 (`labels=input_ids`, `use_cache=False`) |",
        "| **真机 Offload 与去重** | 通过 `torch.autograd.graph.saved_tensors_hooks` 在前向期间将**所有非参数 GPU 激活真实 D2H 卸载至 CPU**、反向时 H2D 还原；使用 `weakref.finalize` 追踪 `UntypedStorage` 生命周期以防止 CUDA Caching Allocator 地址复用造成的假去重 |",
        "| **5 模型 / 4 架构矩阵** | ① `Qwen3-0.6B`（CPU 前向基线，28L H=1024） ② `Qwen3-1.7B`（Dense SwiGLU+GQA+QK-Norm，28L H=2048，8 步 bs=2 seq=256） ③ `OPT-1.3B`（ReLU+LN+MHA，24L H=2048，8 步 bs=2 seq=256） ④ `Granite-3.1-1B-A400M`（Sparse MoE 32 专家 Top-8，24L H=1024，8 步 bs=2 seq=256） ⑤ `Mamba-1.4B`（Selective SSM，48L d_model=2048，6 步 bs=2 seq=64） |",
        "| **评价指标与验证** | 全部前向采样（每组合上限 32,768）与 `saved_tensors` 池化样本（16,384）均执行 AdaCode 三选择器（`adacode_topk` / `contiguous_opt` / `zero_aware`）、`HuffmanExpCodec` 与 `BitPlaneCodec` 的严格 **uint16 bit-exact round-trip 校验** |",
        "",
        "> **注（关于测试语料与步间 Loss）**：多步训练每步从连续多域技术语料库顺序抽取不同 batch（而非重复单条文本），因此各模型步间 Loss 随语料文本难度波动属正常现象（如 `Qwen3-1.7B` `4.5215→3.9153`、`OPT-1.3B` `4.6125→3.7487`、`Mamba-1.4B` `4.5805→3.7147`、`Granite-MoE` `5.2119→5.8238`），所有 Loss 与梯度均严格有限且真实更新参数。",
        "",
        "---",
        "",
        "## 5. 同族扩尺与前向采样 vs 真机训练对比（`Qwen3-0.6B` → `Qwen3-1.7B`）",
        "",
        "### 5.1 `Qwen3-0.6B` CPU BF16 前向基线（完整保留）",
        "",
        f"原始 `Qwen3-0.6B` 实验覆盖 **28 层、16 类 Operator、448 个 `(layer, operator)` 组合**（总采样 {base['raw_sample_mib']:.2f} MiB，压缩后 {base['compressed_mib']:.2f} MiB，压缩率 **{100.0 - base['compressed_over_raw_pct']:.2f}%**），三选择器结果分别为 `adacode_topk` **{_rate_pct(base['adacode_topk_cr']):.2f}%**、`contiguous_opt` **{_rate_pct(base['contiguous_opt_cr']):.2f}%**、`zero_aware` **{_rate_pct(base['zero_aware_cr']):.2f}%**（448/448 bit-exact，0 Raw Fallback，其中 3-bit 占 {base['nbits_3_count']} 个、4-bit 占 {base['nbits_4_count']} 个）。",
        "",
        "![Qwen3-0.6B operator compression](../assets/qwen3_operator_compression.svg)",
        "",
        q06_op_table,
        "",
        "![Qwen3-0.6B layer trends](../assets/qwen3_layer_trends.svg)",
        "",
        q06_layer_table,
        "",
        "### 5.2 扩尺到 `Qwen3-1.7B` 真机训练：前向节点一致性与字节加权落差",
        "",
        "将模型从 `0.6B`（$H=1024, I=3072$）扩展至 `1.7B`（$H=2048, I=6144$）并在 RTX 5070 Ti 上运行真实 BF16 训练（Peak VRAM **7.78 GiB**）：",
        "",
        q06_q17_table,
        "",
        "- **前向视角的一致性**：`Qwen3-1.7B` 在前向 448 个节点上的总压缩率为 **28.42%**（略高于 0.6B 的 **27.17%**），且算子相对排序保持高度稳定——`k_norm`（`24.9%`）与 `mlp_act`（`25.6%`）依然是最难压缩的算子，而 `attention_out`（`29.3%`）与残差流保持在 `~28.6%` 以上；局部相邻余弦仍无法单独预测压缩率（`k_norm` 在 0.6B/1.7B 上均具有高局部余弦但偏低的可压缩性）。",
        "- **为什么真实 `saved_tensors_hooks` 压缩率从 `28.42%` 降至 `25.87%`？** 前向等权均值中，4 个小张量/残差规范节点与 MLP 节点权重相同；但在真实 `saved_tensors_hooks` 中，**SwiGLU MLP 家族占据去重 BF16 总字节的 63.2%**（其中 `mlp_gate_mul` 单项占 29.2% / `H=3.150 bit` / `24.4%`，`mlp_down` 占 14.6% / `H=3.444 bit` / `23.9%`），加上 `attn_core`（14.6% / `H=3.370 bit` / `24.6%`），直接把真实物理卸载流量加权压缩率拉低至 **25.87%**（16K 池化口径，32K 全量策略口径为 **25.93%**）。此外，未融合的 `Qwen3RMSNorm` 产生大量 FP32 中间张量（`3,333.8 MB` FP32 vs `1,660.9 MB` BF16）。",
        "",
        "---",
        "",
        "## 6. 跨架构激活特征与 AdaCode 压缩效果对比",
        "",
        "![Cross-architecture comparison](../assets/cross_arch_adacode_comparison.svg)",
        "",
        "### 6.1 跨架构核心 Operator 数据特征对照",
        "",
        cross_op_table,
        "",
        "### 6.2 `OPT-1.3B` ReLU 双峰分布与 `adacode_topk` 失效消融",
        "",
        "![OPT-1.3B ReLU ablation](../assets/relu_zero_aware_ablation.svg)",
        "",
        "1. **96.32% 零值峰与逾百个稀疏/空指数桶断崖**：`OPT-1.3B` 在全连接层使用经典 **ReLU**，前向 `relu_act` 零值率高达 **96.28%**（`saved_tensors` `mlp_act_fn` 达 **96.32%**），且精确零值位于 `exp=0`，非零激活集中在 `exp=120..127`，中间 `exp=1..101` 严格为空（`102..119` 仅有极少尾值）。",
        "2. **原版 `adacode_topk` 的结构性缺陷暴露无遗**：`adacode_topk` 按全局频次取 Top-$K$ 并以 `max(topk)` 作为连续窗口右边界（例如 126），导致实际编码窗口落在 `[120, 126]`，**完全遗漏了占比 96.32% 的 `exp=0` 主峰**！结果 `OPT-1.3B` 在 **`relu_act` 的全部 24 层 100% 触发 Raw Fallback（0.00%）**，拖累全模型 `saved_tensors` 有效压缩率跌至 **17.65%**（32K 策略口径 **17.65%**）。",
        "3. **`contiguous_opt` 与 `zero_aware` 的双重优势**：",
        "   - 在 `OPT-1.3B`（96.3% 极端稀疏）上，`contiguous_opt` 通过滑动搜索发现 `k=1` 窗口 `[0, 0]` 即可覆盖 96.3% 元素（仅 3.7% 异常值），达到 **41.7%**（`saved_tensors` 16K 池化 **41.2%**），将全局 BF16 压缩率从 `17.65%` 提升 **+13.67 个百分点**至 **31.31%**（32K 策略口径 **31.32%**）。",
        "   - 在零值率处于中等区间（如 C++ 基准 `relu_sparse` 的 **52.0% 零值 + 48.0% 正态非零主峰**）时，仅靠单一连续窗口 `contiguous_opt`（1b=19.5%）会丢失整片非零峰，唯有 **`zero_aware`（`code=1` 保留给 `exp=0`，剩余码字覆盖非零主峰）能够同时覆盖双峰，达到 30.0%**（`adacode_topk` 在该场景同样崩溃至 `RAW -0.1%`）。",
        "",
        "### 6.3 稀疏 MoE（`Granite-3.1-1B-A400M`）与 Selective SSM（`Mamba-1.4B`）独特规律",
        "",
        "- **Sparse MoE（32 Experts, Top-8）的极化结构**：Router 权重输出（`moe_router_weights`）因 Softmax 高度集中，指数熵仅 **1.455 bit**（Range-7 覆盖率 **1.000**，AdaCode 高达 **35.2%**）；但 Router 张量字节微不足道。相反，经过 Token Permutation 与 Top-8 路由复制后的 **`moe_experts` 占据全模型去重 BF16 激活的 79.3%**（连同 `mlp_act_fn` 共 **89.6%**），其指数熵升至 **3.252 bit**，压缩率降至 **25.1%**——这从真实数据层面解释了为何 Megatron-Core 专门针对 `expert_fc1` / `moe_act` 提供细粒度卸载开关。",
        "- **Selective SSM（Mamba-1.4B）的循环状态与混合精度挑战**：前向节点上看，Mamba 的 `norm`（`29.6%`）、`in_proj`（`29.5%`）、`out_proj`（`28.9%`）均可获得高压缩率；但在未安装融合 CUDA Scan 内核的纯 PyTorch 训练实现中，`MambaMixer` 沿时间步循环展开并把每步状态保存在 `ssm_scan_proj` 中，导致 **83.5% 的唯一保存字节是 FP32（40,185.5 MB）**，且混合在 `ssm_scan_proj` 中的 BF16 张量（`x_proj`/`dt_proj`/输出等跨越极宽尺度）全量直方图指数熵高达 **4.081 bit**（对应理论固定窗上限 **21.4%**、熵上限 **24.5%**，池化采样 AdaCode 实测 `24.2%`）。",
        "",
        "### 6.4 跨架构层深演化特征",
        "",
        "![Layer depth and drift](../assets/training_drift_and_layers.svg)",
        "",
        "所有 4 类架构均呈现**“浅层/首层更易压缩、中深层熵略升后趋稳”**的一致趋势：`Qwen3-0.6B` 第 0–2 层为 `28.2%–28.9%`、中段 L3–26 落于 `26.7%–27.4%`，`Qwen3-1.7B` 第 0–2 层为 `28.6%–28.7%`、后续层稳定在 `28.1%–28.6%`；`OPT-1.3B` 因每层都有 ReLU 96% 零值，整条层曲线抬升至 `~30.1%–31.0%`；`Granite-MoE` 24 层全程平稳在 `28.6%–29.1%`；`Mamba-1.4B` 48 层在 `28.6%–29.6%` 间保持窄带波动。总体上，**算子间差异（`23.7%–41.5%`）依然远大于层间差异（约 `0.5–2.1` 个百分点）**。",
        "",
        "---",
        "",
        "## 7. 真实 `saved_tensors_hooks` 卸载字节分布与框架策略级有效压缩率",
        "",
        "### 7.1 逻辑引用 vs 物理存储去重、精度分布与算子字节明细",
        "",
        "通过对比 `logical_bytes` 与经 `weakref.finalize` 追踪真实物理存储的 `unique_bytes`：",
        "- **`Qwen3-1.7B`**：逻辑保存 `23,255.2 MB`，物理去重后 **`15,495.3 MB`（1.50× 去重）**；其中 BF16 占 **`9,664.7 MB`（62.4%）**，FP32 占 `5,830.5 MB`（37.6%，主要来自 CrossEntropy `loss_logits` `2,489.4 MB` 与 eager RMSNorm `3,333.8 MB`）。",
        "- **`OPT-1.3B`**：逻辑保存 `9,748.2 MB`，物理去重后 **`6,106.0 MB`（1.60× 去重）**；其中 BF16 占 **`4,865.4 MB`（79.7%）**，FP32 占 `837.8 MB`（主要为 `loss_logits`），**Dropout `bool` Mask 占 `402.7 MB`（6.6%，精确印证 Korthikanti 公式中的 1-byte Mask 项）**。",
        "- **`Granite-MoE-1B`**：逻辑保存 `11,791.9 MB`，物理去重后 **`9,534.3 MB`（1.24× 去重）**；BF16 占比高达 **`82.6%`（7,870.6 MB）**，其中 `moe_experts` 独占 **6,243.2 MB（79.3%）**。",
        "- **`Mamba-1.4B`**：逻辑保存 `48,889.6 MB`，去重后 **`48,126.5 MB`（1.02× 去重）**；因纯 PyTorch 循环保存每步 SSM 状态，FP32 占 `40,185.5 MB`（83.5%），BF16 占 **`7,941.0 MB`（16.5%）**。",
        "",
        saved_cat_table,
        "",
        "### 7.2 映射到四种真实框架卸载策略后的有效压缩率",
        "",
        "![Saved tensors offload policies](../assets/saved_tensors_offload_policies.svg)",
        "",
        policy_table,
        "",
        "从策略表可以看出两个关键工程规律：",
        "1. **“重计算简单算子 + 卸载重算子”策略（`SAC + Heavy Offload`）会温和拉低剩余卸载流的压缩率**：在 `Qwen3-1.7B` 上，选择性重计算丢弃了较易压缩的 `norm`（`28.4%`）和 `mlp_act_fn`（`29.0%`），使留给 CPU Offload 的 53.5% 字节压缩率从 `25.93%` 降至 **`24.64%`**；在 `Granite-MoE` 上，留下 81.9% 专家/GEMM 字节压缩率为 **`25.21%`**。",
        "2. **`OPT-1.3B` 中 `ReluBackward0` 与 `fc2` 输入共享的特殊红利**：在 `OPT-1.3B` 中，`ReluBackward0` 已经把 `relu_out`（1,610.6 MB，`41.2%`）保存下来，因此 `fc2` 无需额外空间即可直接复用。如果采用“重计算 `ReLU`、只保 `attn_qkv + fc1` 输入”的策略，卸载量仅剩 16.6%（805.3 MB，`28.75%`）；而若直接卸载 `fc2` 输入 `relu_out` 以避免重计算 `fc1 + ReLU`，则目标卸载字节为 2,415.9 MB（占 BF16 49.7%），有效压缩率高达 **`37.1%`**（32K 样本精确值为 `37.09%`）！",
        "",
        "---",
        "",
        "## 8. 多 Codec 横向对比、多步训练漂移与本地 CPU 吞吐实测",
        "",
        "### 8.1 AdaCode vs `HuffmanExpCodec` vs `BitPlaneCodec` vs 信息熵上限",
        "",
        "基于第 1 节汇总表与第 7 节明细表的横向对照（全部 100% Bit-Exact）：",
        "- **`BitPlaneCodec`（16.2%–27.4%）**：在稠密平滑激活上明显落后于 AdaCode 与 Huffman（Qwen3 `16.2%`、Granite `16.7%`、Mamba `16.6%`），仅在 96.3% 全零的 OPT 上因大量 `ALL_0` 位平面升至 `27.4%`（仍低于 AdaCode `31.3%`）。",
        "- **`AdaCode (contiguous_opt/zero_aware)`（24.4%–31.3%）vs `HuffmanExpCodec`（27.7%–34.0%）**：AdaCode 仅需固定长度算术偏移减法与字节对齐 Lane 打包，在 Qwen3 / Granite / OPT 上仅落后 `HuffmanExpCodec` **约 2.7–3.7 个百分点**（例如 Qwen3 `25.9%` vs Huffman `29.5%` vs 理想熵上限 `30.5%`，距熵上限约 4.6 个百分点），换取了彻底消除变长位流串行依赖与 256 项 Huffman 建表开销的硬件/SIMD 并行性。",
        "",
        "### 8.2 多步训练分布漂移与 `AdaCodeOnlineAdjuster` 跟踪",
        "",
        drift_table,
        "",
        "在 6–8 步真实全参 `SGD` 训练中，各模型相对于 Step-0 指数分布的加权 KL 散度 $D_{\\text{KL}}(Q_t \\| P_0)$ 均保持在 **0.00006 – 0.00445 bit** 的极低水平：全过程所有中间步的 Step-0 冻结码本与 Oracle 最大差值不超过 **0.12 个百分点**，且训练末步差距收敛至 **0.02 个百分点以内**。这意味着在常规小步长微调窗口内，**按 Operator 离线/首步校准的码本可直接跨多步复用**；同时保留 `AdaCodeOnlineAdjuster`（每 $K$ 步周期检查 + 异常率超阈值触发）与块头 `codebook_version` 仍可在长训学习率爬坡或分布突变时提供兜底保护。",
        "",
        "### 8.3 本地 Ryzen 7 9800X3D C++17 吞吐实测与 $(6 - 2p)D$ DRAM 带宽分析",
        "",
        f"在本地 **{bench['cpu_model']}** 上运行 `native/bench/bench_adacode`（{bench['buffer_mib']} MiB 缓冲，{bench['iters']} 次迭代，全 `PASS`）：",
        "",
        bench_table,
        "",
        "将本地实测数据代入本仓库 WP0 流量放大模型（[background_and_algorithm.md](../design/background_and_algorithm.md)）：设压缩率 $p = 1 - C/D$，CPU 侧软件压缩每个大小为 $D$ 的张量会产生 **$(6 - 2p)D$** 的总主机 DRAM 访问流量（D2H 写 $D$ + CPU 编码读 $D$ 写 $(1-p)D$ + CPU 解码读 $(1-p)D$ 写 $D$ + H2D 读 $D$）。",
        "- 以 `swiglu`（`contiguous_opt`, 压缩率 $p=28.3\\%$）为例：单核编码 **1.51 GB/s**、单核解码 **1.97 GB/s**、4 线程并行解码 **7.08 GB/s**；主机 DRAM 总流量放大为 **$5.43D$**（为原始 Offload $2D$ 的 **2.72×**）。",
        "- 以 `relu_sparse`（`zero_aware`, 压缩率 $p=30.0\\%$）为例：4 线程并行解码达 **8.48 GB/s**，对比 `adacode_topk` 回退至 Raw（压缩率 $p=-0.1\\%$）实现了真正的容量缩减与高吞吐。",
        "- **系统启示**：对于单卡 PCIe 异步卸载流（若平均卸载速率在几 GB/s 到十几 GB/s 量级），8 核 Ryzen 7 9800X3D 配合 SIMD 向量化完全可以跟上编解码吞吐；但在多卡高并发或 NVLink-C2C（数百 GB/s）平台上，必须采用 **“仅对长生命周期重算子选择性压缩 + 动态 Raw Fallback + Decode 严格抢占 Encode”**，防止 $(6-2p)D$ 击穿主机内存通道带宽上限。",
        "",
        "---",
        "",
        "## 9. 对 Activation Offload 系统与硬件实现的启示",
        "",
        "1. **用 `contiguous_opt` + `zero_aware` 全面替代原版 `adacode_topk`**：ReLU 等零值双峰算子在真实模型中广泛存在，原版 Top-K 选窗会直接引发 Raw Fallback 崩溃；精确 $O(256)$ 滑动窗口配合 `zero_aware` 在仅增加 1 bit flag 的前提下彻底消除该盲区。",
        "2. **按 Operator 与框架卸载策略联合配置，而非整模型一刀切**：优先对 `mlp_gate_mul`、`mlp_down`、`moe_experts`、`attn_qkv_proj` 与 `attn_core` 等大字节高重算成本算子分配独立码本；对于短生命周期或高熵张量（如未融合的 `ssm_scan_proj`）保留异常率监控与 `nbits=0` Raw Fallback。",
        "3. **先算子融合与低精度状态化，再做无损压缩**：`Qwen3RMSNorm` 与纯 PyTorch `Mamba` Scan 暴露出未融合实现会产生 **37%–83%** 的 FP32 隐形激活流量。生产系统应优先启用融合 RMSNorm/Triton Scan 内核把激活收束至 BF16，再叠加 AdaCode 压缩。",
        "4. **硬件/DMA 压缩路径的天然优势**：若将 AdaCode 从 CPU 软件侧前移至 DMA 引擎或内存控制器（HHA-MC），主机 DRAM 流量从 **$(6-2p)D$** 骤降至 **$2(1-p)D$**（甚至同步压缩 PCIe 流量），不再消耗 CPU 核数；块头 `codebook_version`、`offset`、`nbits` 与 `block_base` 前缀和设计可直接复用。",
        "",
        "---",
        "",
        "## 10. 结论、可复现实验与参考资料",
        "",
        "### 10.1 总结论",
        "1. **场景与卸载对象**：GPU→CPU Activation Offload 在长上下文、流水线早期 Stage、MoE、NVLink-C2C 超节点及显存受限微调场景具有清晰工程价值；卸载目标正从粗粒度整层向 `core_attn`、`attn_proj`、`mlp_fc1/gate/up/down`、`expert_fc1/moe_act` 与 Checkpoint 层边界聚焦。",
        "2. **真实工作点**：在 RTX 5070 Ti 真机全参训练下，物理存储去重后的 BF16 真实激活 AdaCode 压缩率工作在 **24.4%–31.3%**（`Qwen3-1.7B` **25.9%**、`Granite-MoE-1B` **25.8%**、`Mamba-1.4B` **24.4%**、`OPT-1.3B` **`31.3%`**），且 100% 样本通过 uint16 bit-exact 校验。",
        "3. **关键方法论修正**：`saved_tensors_hooks` 字节加权与存储去重修正了前向等权采样的高估偏差；`contiguous_opt` / `zero_aware` 修复了官方 `adacode_topk` 在 ReLU 双峰分布上的崩溃问题。",
        "",
        "### 10.2 可复现实验命令",
        "",
        "```bash",
        "# 1. 运行 Python 单元测试（含真实训练 Profiler 测试）",
        "PYTHONPATH=src python3 -m unittest discover -s tests -v",
        "",
        "# 2. 编译并运行 C++17 原生测试与 Ryzen 7 9800X3D 吞吐基准",
        "cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release && cmake --build native/build -j",
        "ctest --test-dir native/build --output-on-failure",
        "./native/build/bench_adacode",
        "",
        "# 3. 在 RTX 5070 Ti 上顺序运行 4 架构真机 BF16 全参训练评测",
        "PYTHONPATH=src python3 scripts/run_training_activation_adacode.py \\",
        "  --arch qwen3 --model-id Qwen/Qwen3-1.7B --steps 8 --batch-size 2 --seq-len 256 \\",
        "  --output results/exp_qwen3_1p7b.json",
        "",
        "PYTHONPATH=src python3 scripts/run_training_activation_adacode.py \\",
        "  --arch opt --model-id facebook/opt-1.3b --steps 8 --batch-size 2 --seq-len 256 \\",
        "  --output results/exp_opt_1p3b.json",
        "",
        "PYTHONPATH=src python3 scripts/run_training_activation_adacode.py \\",
        "  --arch granite_moe --model-id ibm-granite/granite-3.1-1b-a400m-base --steps 8 --batch-size 2 --seq-len 256 \\",
        "  --output results/exp_granite_moe_1b.json",
        "",
        "PYTHONPATH=src python3 scripts/run_training_activation_adacode.py \\",
        "  --arch mamba --model-id state-spaces/mamba-1.4b-hf --steps 6 --batch-size 2 --seq-len 64 \\",
        "  --output results/exp_mamba_1p4b.json",
        "",
        "# 4. 生成全部 SVG 图表与统一报告",
        "PYTHONPATH=src python3 scripts/generate_adacode_report_assets.py",
        "```",
        "",
        "### 10.3 参考资料与仓库产物",
        "- [AdaCode: Adaptive Lossless Compression for BFloat16 KV Cache (EMNLP 2026)](https://aclanthology.org/2026.emnlp-main.269/) · [GitHub `lichangshiwhu/Adacode`](https://github.com/lichangshiwhu/Adacode)",
        "- Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models* ([arXiv:2205.05198](https://arxiv.org/abs/2205.05198))",
        "- Dao et al., *FlashAttention* ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135)) & *FlashAttention-2* ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691))",
        "- Narayanan et al., *Interleaved 1F1B* ([arXiv:2104.04473](https://arxiv.org/abs/2104.04473)) · Qi et al., *Zero Bubble PP* ([arXiv:2401.10241](https://arxiv.org/abs/2401.10241)) · Wan et al., *PipeOffload* ([arXiv:2503.01328](https://arxiv.org/abs/2503.01328)) · DeepSeek-AI, *DeepSeek-V3 / DualPipe* ([arXiv:2412.19437](https://arxiv.org/abs/2412.19437))",
        "- Jacobs et al., *DeepSpeed-Ulysses* ([arXiv:2309.14509](https://arxiv.org/abs/2309.14509)) · Liu et al., *Ring Attention* ([arXiv:2310.01889](https://arxiv.org/abs/2310.01889)) · Lian et al., *SuperOffload* ([arXiv:2509.21271](https://arxiv.org/abs/2509.21271))",
        "- Poolside, *Tools of the Trade: C2C Activation Offloading on Grace Blackwell* ([poolside.ai](https://poolside.ai/blog/tools-of-the-trade-c2c-activation-offloading-on-grace-blackwell)) · NVIDIA Blog, *Host Offloading in JAX/MaxText* ([developer.nvidia.com](https://developer.nvidia.com/blog/reducing-high-bandwidth-memory-bottlenecks-in-jax-based-llm-training-with-host-offloading/))",
        "- NVIDIA [Megatron-Core Fine-Grained Activation Offloading](https://docs.nvidia.com/megatron-core/developer-guide/latest/api/core.pipeline_parallel.fine_grained_activation_offload.html) ([`fine_grained_activation_offload.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/pipeline_parallel/fine_grained_activation_offload.py)) · [Transformer Engine `get_cpu_offload_context`](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/api/py.html#transformer_engine.pytorch.get_cpu_offload_context)",
        "- PyTorch [`saved_tensors_hooks`](https://pytorch.org/docs/stable/generated/torch.autograd.graph.saved_tensors_hooks.html) · [`checkpoint.html`](https://pytorch.org/docs/stable/checkpoint.html) · [`torchtune` `_activation_offloading.py`](https://github.com/meta-pytorch/torchtune/blob/main/torchtune/training/_activation_offloading.py) · [TorchTitan `graph_trainer`](https://github.com/pytorch/torchtitan/tree/main/torchtitan/experiments/graph_trainer/README.md) · [DeepSpeed Activation Checkpointing](https://deepspeed.readthedocs.io/en/latest/activation-checkpointing.html)",
        "- 仓库内部资料：[研究背景、系统模型与 AdaCode 深度拆解](../design/background_and_algorithm.md)",
        "- 仓库跟踪汇总数据：[`qwen3_0p6b_baseline_summary.json`](../../data/qwen3_0p6b_baseline_summary.json) · [`cross_arch_summary.json`](../../data/cross_arch_summary.json) · [`native_bench_9800x3d.json`](../../data/native_bench_9800x3d.json)（完整逐层逐组合原始明细保存在本地 `results/exp_*.json`，已按 `.gitignore` 规则不入库）",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    base = json.loads((LEGACY_0P6B_JSON if LEGACY_0P6B_JSON.exists() else BASELINE_0P6B).read_text(encoding="utf-8"))
    qwen17 = json.loads(EXP_QWEN3_1P7B.read_text(encoding="utf-8"))
    opt13 = json.loads(EXP_OPT_1P3B.read_text(encoding="utf-8"))
    granite = json.loads(EXP_GRANITE_MOE.read_text(encoding="utf-8"))
    mamba = json.loads(EXP_MAMBA_1P4B.read_text(encoding="utf-8"))
    bench = json.loads(NATIVE_BENCH.read_text(encoding="utf-8"))

    # Foundational & baseline SVGs
    bf16_layout()
    adacode_pipeline()
    exponent_window_chart()
    adaptation_chart()
    theory_chart()
    qwen06b_operator_chart(base)
    qwen06b_layer_chart(base)

    # New cross-architecture & training offload SVGs
    exps_with_labels = [
        {**qwen17, "label": "Qwen3-1.7B"},
        {**opt13, "label": "OPT-1.3B"},
        {**granite, "label": "Granite-MoE-1B"},
        {**mamba, "label": "Mamba-1.4B"},
    ]
    offload_operator_memory_breakdown_svg(exps_with_labels)
    cross_arch_adacode_comparison_svg(base, exps_with_labels)
    relu_zero_aware_ablation_svg(opt13, bench)
    saved_tensors_offload_policies_svg(exps_with_labels)
    training_drift_and_layers_svg(base, exps_with_labels, bench)

    write_unified_report(base, qwen17, opt13, granite, mamba, bench)
    print(f"Wrote unified report: {REPORT_PATH}")
    print(f"Wrote SVG assets under: {ASSETS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
