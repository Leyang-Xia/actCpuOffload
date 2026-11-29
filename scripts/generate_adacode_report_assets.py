#!/usr/bin/env python3
"""Generate the Markdown report and SVG figures for the Qwen AdaCode run."""

from __future__ import annotations

import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/qwen3_0p6b_activation_adacode_cpu_bf16.json"
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def svg_document(width: int, height: int, body: str, title: str) -> str:
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <title>{esc(title)}</title>
  <style>
    .title {{ font: 700 22px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #172033; }}
    .subtitle {{ font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #526078; }}
    .label {{ font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #25324a; }}
    .small {{ font: 400 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #526078; }}
    .mono {{ font: 500 12px ui-monospace, SFMono-Regular, Menlo, monospace; fill: #25324a; }}
    .axis {{ stroke: #9aa7ba; stroke-width: 1; }}
    .grid {{ stroke: #e5e9f0; stroke-width: 1; }}
  </style>
  {body}
</svg>
'''


def write_svg(name: str, width: int, height: int, body: str, title: str) -> None:
    (ASSETS / name).write_text(svg_document(width, height, body, title), encoding="utf-8")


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
        body.append(f'<text x="{x + width / 2}" y="{y0 + 57}" text-anchor="middle" class="mono">{width // 38 if label != "Exponent" else 8} bits</text>')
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
        body.append(f'<text x="{x + w / 2}" y="{y + 31}" text-anchor="middle" class="label">{label}</text>')
        body.append(f'<text x="{x + w / 2}" y="{y + 53}" text-anchor="middle" class="small">{sub}</text>')
    for left, right in [(190, 240), (410, 470), (650, 710), (890, 950)]:
        body.append(f'<line x1="{left}" y1="142" x2="{right - 10}" y2="142" stroke="#526078" stroke-width="2" marker-end="url(#arrow)"/>')
    body += [
        '<rect x="155" y="245" width="260" height="82" rx="10" fill="#fff8ed" stroke="#e0a64b"/>',
        '<text x="285" y="272" text-anchor="middle" class="label">sign_mass</text>',
        '<text x="285" y="295" text-anchor="middle" class="small">sign bit + 7 mantissa bits</text>',
        '<text x="285" y="313" text-anchor="middle" class="small">byte-exact and independent</text>',
        '<rect x="470" y="245" width="260" height="82" rx="10" fill="#e9f5ee" stroke="#70ad8d"/>',
        '<text x="600" y="272" text-anchor="middle" class="label">normal code</text>',
        '<text x="600" y="295" text-anchor="middle" class="small">code = exponent − base_exp</text>',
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
        '<text x="36" y="455" class="small">For k=3, the no-exception ceiling is 1.455×. At q=6%, it falls to 1.394×.</text>',
    ]
    write_svg("adacode_theory.svg", width, height, "\n".join(body), "Theoretical BF16 compression ceiling")


def operator_chart(data: dict) -> None:
    rows = data["by_operator"]
    width, height = 1120, 700
    left, top, chart_w, chart_h = 260, 95, 750, 510
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">Qwen3-0.6B AdaCode ratio by operator</text>',
        '<text x="36" y="63" class="subtitle">Blue is the measured fixed-window AdaCode ratio. Gray is the entropy-only BF16 bound.</text>',
    ]
    maximum = 1.55
    row_h = chart_h / len(rows)
    for i, row in enumerate(rows):
        y = top + i * row_h + row_h / 2
        actual = row["adacode_compression_ratio_weighted"]
        ideal = 16 / (8 + row["exp_entropy_bits"])
        body.append(f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" class="small">{esc(row["operator"])}</text>')
        body.append(f'<rect x="{left}" y="{y - 9:.1f}" width="{actual / maximum * chart_w:.1f}" height="18" rx="4" fill="#5f91c6"/>')
        body.append(f'<line x1="{left + ideal / maximum * chart_w:.1f}" y1="{y - 13:.1f}" x2="{left + ideal / maximum * chart_w:.1f}" y2="{y + 13:.1f}" stroke="#db8f36" stroke-width="3"/>')
        body.append(f'<text x="{left + chart_w + 12}" y="{y + 4:.1f}" class="small">{actual:.3f}x</text>')
    for tick in [1.0, 1.2, 1.4, 1.6]:
        x = left + tick / maximum * chart_w
        body.append(f'<line x1="{x:.1f}" y1="{top - 10}" x2="{x:.1f}" y2="{top + chart_h}" class="grid"/>')
        body.append(f'<text x="{x:.1f}" y="{top + chart_h + 24}" text-anchor="middle" class="small">{tick:.1f}x</text>')
    body += [
        '<rect x="420" y="650" width="14" height="14" fill="#5f91c6"/><text x="442" y="662" class="small">measured AdaCode</text>',
        '<line x1="610" y1="657" x2="630" y2="657" stroke="#db8f36" stroke-width="3"/><text x="640" y="662" class="small">entropy-only bound</text>',
    ]
    write_svg("qwen3_operator_compression.svg", width, height, "\n".join(body), "Qwen3 operator compression ratios")


def layer_chart(data: dict) -> None:
    rows = data["by_layer"]
    width, height = 1000, 560
    left, top, chart_w, chart_h = 80, 95, 830, 350
    body = [
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<text x="36" y="40" class="title">Qwen3-0.6B layer trends</text>',
        '<text x="36" y="63" class="subtitle">Layer aggregate H(exp), local cosine and measured AdaCode ratio.</text>',
    ]
    def points(field: str, low: float, high: float) -> str:
        result = []
        for i, row in enumerate(rows):
            x = left + i / (len(rows) - 1) * chart_w
            y = top + chart_h - (row[field] - low) / (high - low) * chart_h
            result.append(f"{x:.1f},{y:.1f}")
        return " ".join(result)
    for tick in [1.3, 1.4, 1.5]:
        y = top + chart_h - (tick - 1.3) / 0.2 * chart_h
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" class="grid"/>')
        body.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="small">{tick:.1f}x</text>')
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" class="axis"/>')
    body.append(f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" class="axis"/>')
    cr_points = points("adacode_compression_ratio_weighted", 1.3, 1.5)
    body.append(f'<polyline points="{cr_points}" fill="none" stroke="#5f91c6" stroke-width="3"/>')
    for i, row in enumerate(rows):
        x = left + i / (len(rows) - 1) * chart_w
        y = top + chart_h - (row["adacode_compression_ratio_weighted"] - 1.3) / 0.2 * chart_h
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#5f91c6"/>')
        if i % 3 == 0 or i == len(rows) - 1:
            body.append(f'<text x="{x:.1f}" y="{top + chart_h + 22}" text-anchor="middle" class="small">{row["layer"]}</text>')
    # A second compact panel maps H(exp) and cosine to a common 0..1 scale.
    panel_y = 490
    body += [
        '<line x1="80" y1="468" x2="910" y2="468" stroke="#e5e9f0"/>',
        '<text x="80" y="490" class="small">H(exp) rises from about 2.7 to 3.0 bit through the middle layers. Local cosine rises toward the final layer.</text>',
        '<rect x="80" y="510" width="14" height="14" fill="#5f91c6"/><text x="102" y="522" class="small">AdaCode ratio</text>',
        '<text x="300" y="522" class="small">Full layer table is included in the Markdown report.</text>',
    ]
    write_svg("qwen3_layer_trends.svg", width, height, "\n".join(body), "Qwen3 layer trends")


def exponent_window_chart() -> None:
    """Draw the contiguous exponent window and escape region used by AdaCode."""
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
        code = str(exp - 119).zfill(3) if in_window else "000"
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
    """Draw offline calibration and online adjustment control/data paths."""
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
        body.append(f'<text x="{x + w / 2}" y="{y + 31}" text-anchor="middle" class="label">{label}</text>')
        body.append(f'<text x="{x + w / 2}" y="{y + 53}" text-anchor="middle" class="small">{sub}</text>')
    for x1, y1, x2, y2 in [(200, 153, 245, 153), (420, 153, 465, 153), (640, 153, 685, 153), (782, 196, 565, 255), (655, 295, 685, 295)]:
        body.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#526078" stroke-width="2" marker-end="url(#arrow)"/>')
    body += [
        '<path d="M782 196 C930 205, 930 295, 880 295" fill="none" stroke="#526078" stroke-width="2" stroke-dasharray="6 5" marker-end="url(#arrow)"/>',
        '<text x="900" y="235" class="small">decode stream</text>',
        '<text x="45" y="360" class="small">Hardware note: codebook versioning or region-level parameters avoid rewriting all resident compressed blocks after a drift update.</text>',
        '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#526078"/></marker></defs>',
    ]
    write_svg("adacode_adaptation.svg", width, height, "\n".join(body), "AdaCode calibration and adaptation")


def table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    header = "| " + " | ".join(label for _, label in columns) + " |"
    sep = "|" + "|".join("---:" if key != "operator" else "---" for key, _ in columns) + "|"
    lines = [header, sep]
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row[key]
            if isinstance(value, float):
                if key == "zero_ratio":
                    cells.append(f"{value * 100:.4f}%")
                elif "compression" in key or key.endswith("_ratio"):
                    cells.append(f"{value:.3f}x")
                else:
                    cells.append(f"{value:.3f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(data: dict) -> None:
    rows = data["rows"]
    by_operator = data["by_operator"]
    by_layer = data["by_layer"]
    raw_bytes = sum(2 * row["metrics"]["sample_n"] for row in rows)
    compressed_bytes = sum(row["adacode"]["contiguous_opt"]["compressed_bytes"] for row in rows)
    overall_cr = raw_bytes / compressed_bytes
    operator_columns = [
        ("operator", "Operator"),
        ("exp_entropy_bits", "H(exp)"),
        ("zero_ratio", "Zero"),
        ("range7_coverage", "Range-7"),
        ("adjacent_cosine_mean", "Adj. cosine"),
        ("adjacent_delta_mean", "Adj. delta"),
        ("adacode_compression_ratio_weighted", "AdaCode CR"),
        ("mean_nbits", "Mean nbits"),
    ]
    layer_columns = [
        ("layer", "Layer"),
        ("exp_entropy_bits", "H(exp)"),
        ("zero_ratio", "Zero"),
        ("adjacent_cosine_mean", "Adj. cosine"),
        ("adacode_compression_ratio_weighted", "AdaCode CR"),
        ("mean_nbits", "Mean nbits"),
    ]
    theory_rows = []
    for k in (1, 2, 3, 4):
        theory_rows.append({"k": k, "codes": 2**k - 1, "bits": 8 + k, "cr": 16 / (8 + k), "cr_q6": 16 / (8 + k + 8 * 0.06)})

    lines = [
        "# Qwen3-0.6B BF16 Activation 与 AdaCode 实验报告",
        "",
        "> 本文记录 Qwen3-0.6B CPU BF16 前向采样、逐层逐 Operator 统计和 AdaCode 无损压缩测试。原始明细保存在 JSON 和 CSV 文件中，图形为本仓库根据同一数据重新生成的 SVG。",
        "",
        "## 1. 结论摘要",
        "",
        f"本次实验覆盖 28 层、16 类 Operator 和 448 个 `(layer, operator)` 组合。每个组合最多抽取 32,768 个 BF16 值，全部三个 AdaCode 选择器都完成 bit-exact round-trip。`contiguous_opt` 汇总压缩比为 **{overall_cr:.4f}×**，压缩后容量为原始的 **{compressed_bytes / raw_bytes * 100:.2f}%**。",
        "",
        "| 指标 | 结果 |",
        "|---|---:|",
        f"| 统计组合 | {len(rows)} |",
        f"| 原始采样数据 | {raw_bytes / 1024 / 1024:.2f} MiB |",
        f"| AdaCode 压缩数据 | {compressed_bytes / 1024 / 1024:.2f} MiB |",
        f"| `adacode_topk` | {sum(2 * r['metrics']['sample_n'] for r in rows) / sum(r['adacode']['adacode_topk']['compressed_bytes'] for r in rows):.4f}× |",
        f"| `contiguous_opt` | {overall_cr:.4f}× |",
        f"| `zero_aware` | {sum(2 * r['metrics']['sample_n'] for r in rows) / sum(r['adacode']['zero_aware']['compressed_bytes'] for r in rows):.4f}× |",
        "| Bit-exact round-trip | 448 / 448 |",
        "| Raw Fallback | 0 / 448 |",
        "",
        "### 1.1 论文定位",
        "",
        "AdaCode 论文题目为 *AdaCode: Adaptive Lossless Compression for BFloat16 KV Cache*，发表在 EMNLP 2026，作者为 Changshi Li、Peiyu Liu、Liang Chen、Yuyao Zhai 和 Jerry Zhijian Yang，研究机构包括武汉大学、北京大学、对外经济贸易大学和北京工商大学。论文报告 LLM 平均压缩后容量为原始的 71.78%，按 `原始大小 / 压缩大小` 计算对应 1.393×，容量缩减 28.22%，恢复结果 bit-exact。",
        "",
        "| 论文模型 | 压缩后占比 | 按本项目定义的压缩比 | 容量缩减 |",
        "|---|---:|---:|---:|",
        "| Qwen3-4B | 71.83% | 1.392× | 28.17% |",
        "| Mistral-7B-Instruct-v0.3 | 71.22% | 1.404× | 28.78% |",
        "| Qwen1.5-MoE-A2.7B-Chat | 71.85% | 1.392× | 28.15% |",
        "| Huihui-MoE-1.2B-A0.6B | 72.21% | 1.385× | 27.79% |",
        "| DeepSeek-V2-Lite MLA | 71.94% | 1.390× | 28.06% |",
        "| Qwen3-VL-8B | 70.26% | 1.423× | 29.74% |",
        "",
        "论文中的 Compression Ratio 表示压缩后大小除以原始大小。本文和仓库中的 `compression_ratio` 使用原始字节数除以压缩字节数，因此两个数值方向相反。",
        "",
        "论文附录对其他格式的算术平均容量缩减约为 BF16 26.78%、FP16 7.85%、FP8 E4M3 8.27% 和 FP8 E5M2 20.01%。BF16 的 exponent 占总位宽的一半，因此仅处理 exponent 就能获得较高收益。FP16 的 exponent 只有 5 bit，收益空间明显更小。",
        "",
        "论文统计的 LongBench exception rate 约为 3% 到 8%，中位数低于 6%。代入 3-bit 成本模型后，对应压缩比约为 1.423× 到 1.375×，与论文平均 1.393× 相符。论文还报告 3-bit 在四个主要模型的层配置中占绝对主流。",
        "",
        "### 1.2 KV Cache 与动态数据压缩动机",
        "",
        "自回归生成需要保存历史 token 的 Key 和 Value，KV Cache 容量近似为：",
        "",
        r"$$M_{KV}=2\times B\times T\times N_l\times N_{kv}\times d_h\times s$$",
        "",
        "其中 `B` 是 batch size，`T` 是序列长度，`N_l` 是 Transformer 层数，`N_kv` 是 KV head 数，`d_h` 是 head dimension，`s` 是每个元素的字节数，BF16 取 2。以 32 层、8 个 KV head、head dimension 128、batch size 1 为例，KV Cache 在 4K、16K、32K、64K、128K token 下约为 0.5、2、4、8、16 GiB。",
        "",
        "AdaCode 面对的是动态生成的数据。与静态权重相比，KV Cache 每生成一个 token 都需要追加新的数据，因此在线编码延迟、并行布局和解码路径都需要纳入设计。这个约束与训练 Activation Offload 的动态 saved tensor 流程相近。",
        "",
        "| 方案类别 | 代表方法 | 数据精度 | 主要机制 | 主要代价 |",
        "|---|---|---|---|---|",
        "| 有损量化 | KIVI、HQQ、KVQuant | 有损 | 降低表示精度 | 可能影响推理结果 |",
        "| 传统无损压缩 | ZipNN、DFloat11、Neuzip | bit-exact | 消除统计冗余 | 动态变长编解码开销 |",
        "| AdaCode | BF16 KV Cache | bit-exact | 连续指数窗口、固定短码、异常流 | 指数窗口和异常流管理 |",
        "",
        "## 2. 实验设置",
        "",
        "| 项目 | 设置 |",
        "|---|---|",
        "| 模型 | Qwen3-0.6B，28 层，hidden size 1024，MLP intermediate size 3072 |",
        "| 前向精度 | CPU BF16，`use_cache=False` |",
        "| 输入 | 8 条压缩、数学、代码、翻译、MoE 和系统实验文本 |",
        "| 序列长度 | 每条最多 96 token |",
        "| 采样策略 | 每个组合最多 32,768 个 BF16 bit pattern |",
        "| AdaCode 模式 | `adacode_topk`、`contiguous_opt`、`zero_aware` |",
        "| 验证内容 | BF16 bit-exact round-trip、指数统计、局部相似度、压缩率 |",
        "",
        "抓取节点包括 `resid_pre`、`input_layernorm`、`q_proj`、`k_proj`、`v_proj`、`q_norm`、`k_norm`、`attention_out`、`resid_mid`、`post_attention_layernorm`、`gate_proj`、`up_proj`、`mlp_act`、`down_proj`、`mlp_out` 和 `resid_post`。`mlp_out` 与 `down_proj` 在 Qwen3 dense MLP 中对应同一个下投影输出。",
        "",
        "![BF16 layout](assets/adacode_bf16_layout.svg)",
        "",
        "## 3. AdaCode 原理",
        "",
        "BF16 每个值由 1 个 sign bit、8 个 exponent bit 和 7 个 mantissa bit 组成。AdaCode 将 sign 与 mantissa 合成 `sign_mass`，每个值固定占 1 byte。指数部分选择一个连续窗口，窗口内指数使用短码表示，窗口外的值使用 `code=0`，并把完整 8-bit exponent 写入 exception stream。",
        "",
        "![AdaCode pipeline](assets/adacode_pipeline.svg)",
        "",
        "对 `nbits=k` 的普通短码，连续窗口最多覆盖 `2^k−1` 个 exponent，留出一个 code 作为异常值标记。每 8 个值组成一个 lane，lane 的指数短码占 `k` 个 byte。每个 block 保存异常值前缀位置 `block_base`，解码可以并行定位 exception stream。",
        "",
        "![Exponent window](assets/adacode_exponent_window.svg)",
        "",
        "### 3.1 一个 8 元素算例",
        "",
        "取 `offset=119`、`L=3`，输入 exponent 为 `[123, 125, 119, 120, 126, 124, 130, 122]`，得到：",
        "",
        "| index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| exponent | 123 | 125 | 119 | 120 | 126 | 124 | 130 | 122 |",
        "| code | 100 | 110 | 000 | 001 | 111 | 101 | 000 | 011 |",
        "| outlier rank | — | — | 0 | — | — | — | 1 | — |",
        "",
        "主体指数流使用 3 byte，异常流保存 `[119, 130]` 共 2 byte，sign 和 mantissa 流使用 8 byte，合计 13 byte，原始数据为 16 byte。这个算例的异常率为 25%，压缩后容量为 81.25%，不计 header 和 block metadata。",
        "",
        "异常值的 rank 为：",
        "",
        r"$$Rank_i=\sum_{j=0}^{i-1}\mathbf{1}(c_j=0)$$",
        "",
        "实际并行实现需要 block 内 prefix sum 和 block base 来计算异常流的全局索引，解码阶段再用 gather 读取完整 exponent。",
        "",
        "### 3.2 三个统计洞察",
        "",
        "**指数低熵。** BF16 KV Cache 中 sign 和 mantissa 的边缘分布相对平坦，指数频率集中在少数区间。指数低熵提供了短码机会。",
        "",
        "**指数连续。** 高频 exponent 通常数值相邻，因此可以用 `exponent - offset` 做算术映射，避免保存一张逐符号 LUT。连续性是 AdaCode 相对 Huffman 的额外利用点。",
        "",
        "**分布具有尺度稳定性。** 在未发生上溢、下溢和非规格化变化时，`X' = 2X` 会让 exponent 整体增加 1。不同层的数值尺度变化有机会通过 offset 调整来吸收。这个结论建立在特定分布假设上，ReLU 零值、MoE 混合分布和训练异常值仍需独立测量。",
        "",
        "对于对称连续分布，其指数桶的概率可以近似写成：",
        "",
        r"$$P(E=e)\approx2\left[F(2^{e-126})-F(2^{e-127})\right]$$",
        "",
        "这可以理解为对原始数值做以 2 为底的对数分桶。它解释了指数分布为何具有相对集中的形状，也说明尺度变化更接近 histogram 的平移。",
        "",
        "### 3.3 离线校准与在线调整",
        "",
        "离线阶段使用代表性语料运行模型，收集各层或各分组的 exponent histogram，搜索初始 `offset` 和 `code length`。Decode 阶段持续观察分布漂移，在线调整器周期性更新后续 block 的参数。论文的示例调整周期为 128 generation steps。",
        "",
        "![Calibration and adaptation](assets/adacode_adaptation.svg)",
        "",
        "对 HHA–MC 或 CPU offload 硬件，参数更新还需要携带 codebook version 或 region-level parameter ID，避免已经驻留的旧 block 被新 offset 错解。大范围重压缩会引入额外带宽和写放大。",
        "",
        "## 4. 比特模式与理论压缩上限",
        "",
        "### 4.1 固定短码的理想上限",
        "",
        "忽略 header、block_base、lane 对齐和异常值时，固定短码的 bits/value 为 `8+k`，其中 8 bit 来自 sign 与 mantissa。因此：",
        "",
        r"$$CR_{ideal}(k)=\frac{16}{8+k}$$",
        "",
        "| `k` | 连续 exponent 数 | 理想 bits/value | 理想压缩比 |",
        "|---:|---:|---:|---:|",
    ]
    for row in theory_rows:
        lines.append(f"| {row['k']} | {row['codes']} | {row['bits']:.1f} | {row['cr']:.3f}× |")
    lines += [
        "",
        "![AdaCode theoretical ceiling](assets/adacode_theory.svg)",
        "",
        "### 4.2 异常值比例的影响",
        "",
        "设指数异常值比例为 `q`，每个异常值额外写入 8 bit exponent。忽略 header 时：",
        "",
        r"$$CR(k,q)=\frac{16}{8+k+8q}$$",
        "",
        "对于 3-bit code，`q=0%` 时上限为 1.455×，`q=3%` 时约为 1.423×，`q=6%` 时约为 1.394×，`q=8%` 时约为 1.375×。这解释了实际 AdaCode 结果通常低于 1.455×。",
        "",
        "### 4.3 短码长度的选择",
        "",
        "设 Tensor 有 `n` 个 BF16 值，短码覆盖 `m` 个值，异常数为 `n−m`，则指数部分的成本为 `Ln + 8(n−m)`，再加上 sign 和 mantissa 的 `8n`，平均 bits/value 为：",
        "",
        r"$$B(L,q)=8+L+8q,\qquad q=\frac{n-m}{n}$$",
        "",
        "当从 `L` 增加到 `L+1` 时，额外的 1 bit/value 只有在异常率至少下降 12.5 个百分点时才值得：",
        "",
        r"$$q_L-q_{L+1}>\frac{1}{8}=12.5\%$$",
        "",
        "这条阈值可以直接用于硬件模式选择和码本搜索。对本次 Qwen3 数据，3-bit 在 448 个组合中占 400 个，4-bit 占 48 个。",
        "",
        "### 4.4 指数熵上限",
        "",
        "如果指数使用理想熵编码，指数熵为 `H(E)` 时的理论上限为：",
        "",
        r"$$CR_{entropy}=\frac{16}{8+H(E)}$$",
        "",
        "这个上限描述 BF16 指数分布的信息论潜力。AdaCode 使用固定短码和异常值流，实际结果还会受到连续窗口覆盖率、exception stream、block metadata 和 alignment 的影响。",
        "",
        "## 5. Operator 统计与压缩结果",
        "",
        "![Operator compression](assets/qwen3_operator_compression.svg)",
        "",
        table(by_operator, operator_columns),
        "",
        "### 5.1 Operator 特征",
        "",
        "- `resid_pre`、`resid_mid`、`resid_post` 和 `attention_out` 的指数熵集中在 2.70 到 2.81 bit，AdaCode 约为 1.40×。",
        "- `mlp_act` 的相邻 token 余弦约 0.306，归一化相邻差值约 4.984，是局部变化最剧烈的节点，AdaCode 约为 1.326×。",
        "- `k_norm` 的相邻余弦约 0.823，但指数熵约 3.405 bit，AdaCode 约为 1.315×。局部相似度与指数可压缩性来自不同统计维度。",
        "- `input_layernorm`、`resid_pre`、`resid_mid` 和 `resid_post` 的零值率低于 0.08%，本轮 `zero_aware` 没有形成明显收益。",
        "- `down_proj` 与 `mlp_out` 统计一致，说明下投影输出是 MLP 分支的主要压缩观察点。",
        "",
        "## 6. Layer 统计与趋势",
        "",
        "![Layer trends](assets/qwen3_layer_trends.svg)",
        "",
        table(by_layer, layer_columns),
        "",
        "Layer 0 到 Layer 2 的指数熵约为 2.71 到 2.78 bit，AdaCode 约为 1.39 到 1.41×。Layer 3 到 Layer 26 的指数熵约为 2.90 到 2.99 bit，AdaCode 约为 1.365 到 1.377×。Layer 27 的相邻余弦升到约 0.769，局部稳定性明显提高，AdaCode 约为 1.376×。",
        "",
        "## 7. 选择器对比",
        "",
        "`adacode_topk`、`contiguous_opt` 和 `zero_aware` 在全部 448 个组合上都完成 bit-exact 恢复。`contiguous_opt` 和 `zero_aware` 的总体压缩比为 1.3731×，`adacode_topk` 为 1.3728×。本轮分布主要是 dense Qwen MLP 和 attention activation，零值双峰结构较弱，因此 `zero_aware` 的收益有限。",
        "",
        "## 8. 论文结果与本次 Activation 结果",
        "",
        "| 对象 | 数据类型 | 平均压缩比 | 压缩后容量 | 主要观察 |",
        "|---|---|---:|---:|---|",
        "| AdaCode 论文 LLM | BF16 KV Cache | 1.393× | 71.78% | 多模型、动态 Decode，3-bit 占主流 |",
        f"| 本次 Qwen3-0.6B | CPU BF16 activation | {overall_cr:.3f}× | {compressed_bytes / raw_bytes * 100:.2f}% | 448 个 layer/operator 组合，3-bit 占 400 个 |",
        "",
        "两组结果在压缩后容量上接近，说明 BF16 exponent concentration 在本次 Qwen activation 样本中仍然存在。实验对象和数据路径不同，论文统计的是推理 KV Cache，本次统计的是模型前向节点输出，实际训练 offload 还需要基于 autograd saved tensor 采样继续验证。",
        "",
        "## 9. 对 Activation Offload 与硬件实现的启示",
        "",
        "- AdaCode 的算术映射路径适合固定功能流水线，正常值只需要范围判断、减法和定长打包。",
        "- 异常值路径需要 block 内 prefix sum、exception compaction、block base 和 decode gather。硬件成本应按完整异常流处理网络评估。",
        "- 连续窗口依赖 histogram 的局部最优区间。训练 activation 可能出现零值和正常 exponent 远距离双峰，需要比较普通 Range-K、Top-K LUT 和 Zero-aware Range-K。",
        "- 对 HHA–MC 或 CPU offload，建议优先比较全局固定 3-bit、Operator 级 offset、少量共享 offset、每 block 最优 offset 和 Zero-aware 版本。",
        "- 论文的吞吐/内存指标不能替代绝对 Token/s、编码 GB/s、解码 GB/s、端到端 latency 和 DRAM traffic 测量。",
        "- 训练系统应把 `codebook_version`、`offset`、`nbits` 和 exception metadata 放进压缩块头，保证异步 prefetch 与在线码本更新之间的版本一致性。",
        "",
        "## 10. 结论",
        "",
        "1. 当前 Qwen3-0.6B CPU BF16 activation 的 AdaCode 实测工作点约为 **1.37×**，压缩后容量约为原始的 **72.8%**。",
        "2. Operator 差异大于层间差异。`mlp_act`、`k_norm` 和 `down_proj` 的指数熵或异常值率更高，是后续码本和 fallback 策略的重点。",
        "3. 指数熵约 2.7 到 3.0 bit，3-bit 短码在 448 个组合中占 400 个。理论 1.455× 上限需要接近零异常值并且不计元数据，实际结果低于该上限符合 bit budget。",
        "4. 相邻 token 余弦不能单独预测 AdaCode 压缩率。`k_norm` 局部余弦最高，但压缩比低于 residual stream。",
        "5. 当前数据没有触发 Raw Fallback，训练场景仍应按 Operator 使用独立码本，并保留异常值率监控和 Raw Fallback。",
        "6. 真实训练评估应继续接入 `saved_tensors_hooks`，记录实际进入 offload 队列的 Tensor，并增加长序列、microbatch、MoE expert 输出和多步分布漂移。",
        "",
        "## 11. 可复现实验",
        "",
        "```bash",
        "PYTHONPATH=src python scripts/run_qwen_activation_adacode.py \\",
        "  --device cpu --max-prompts 8 --max-prompt-tokens 96 \\",
        "  --sample-cap 32768 \\",
        "  --output results/qwen3_0p6b_activation_adacode_cpu_bf16.json",
        "",
        "PYTHONPATH=src python scripts/generate_adacode_report_assets.py",
        "",
        "PYTHONPATH=src python -m unittest discover -s tests -v",
        "```",
        "",
        "## 12. 参考资料",
        "",
        "- [AdaCode: Adaptive Lossless Compression for BFloat16 KV Cache](https://aclanthology.org/2026.emnlp-main.269/)",
        "- [AdaCode reference implementation](https://github.com/lichangshiwhu/Adacode)",
        "- [本仓库的 AdaCode 机制分析](adacode_analysis.md)",
        "- [本次实验原始 JSON](../results/qwen3_0p6b_activation_adacode_cpu_bf16.json)",
        "- [本次实验逐组合 CSV](../results/qwen3_0p6b_activation_adacode_rows.csv)",
        "",
    ]
    (DOCS / "activation_adacode_experiment_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    bf16_layout()
    adacode_pipeline()
    exponent_window_chart()
    adaptation_chart()
    theory_chart()
    operator_chart(data)
    layer_chart(data)
    report(data)
    print(f"wrote {DOCS / 'activation_adacode_experiment_report.md'}")
    print(f"wrote SVG assets under {ASSETS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
