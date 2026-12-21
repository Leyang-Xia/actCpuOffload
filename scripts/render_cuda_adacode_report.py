#!/usr/bin/env python3
"""Render the CUDA AdaCode offload JSON result as a self-contained HTML page."""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any

MODE_ORDER = ("resident", "raw", "async_raw", "adacode", "async_adacode")
MODE_LABELS = {
    "resident": "驻留 GPU",
    "raw": "原始卸载",
    "async_raw": "异步 Raw",
    "adacode": "AdaCode",
    "async_adacode": "异步 AdaCode",
}
CHART_COLORS = (
    "var(--chart-1, #0f766e)",
    "var(--chart-2, #b45309)",
    "var(--chart-3, #1d4ed8)",
    "var(--chart-4, #be123c)",
    "var(--chart-5, #6d28d9)",
    "var(--chart-6, #0e7490)",
)


def _fmt_mib(num_bytes: float) -> str:
    return f"{num_bytes / 2**20:.1f}"


def _nice_max(value: float) -> float:
    if value <= 0:
        return 1.0
    padded = value * 1.18
    power = 10 ** math.floor(math.log10(padded))
    for step in (1, 2, 2.5, 5, 10):
        ceiling = step * power
        if ceiling + 1e-9 >= padded:
            return float(ceiling)
    return float(10 * power)


def _svg_grouped_bars(
    categories: list[str],
    series: list[tuple[str, list[float]]],
    *,
    y_max: float | None = None,
    height: int = 220,
) -> str:
    width = 640
    left, right, top, bottom = 52, 12, 16, 48
    plot_w = width - left - right
    plot_h = height - top - bottom
    ceiling = y_max if y_max is not None else _nice_max(max((max(values) if values else 0) for _, values in series))
    ceiling = max(ceiling, 1e-9)
    n = max(1, len(categories))
    k = max(1, len(series))
    slot = plot_w / n
    bar_w = min(28.0, slot * 0.72 / k)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" height="{height}" role="img" preserveAspectRatio="xMidYMid meet">',
    ]
    for tick in range(5):
        frac = tick / 4
        y = top + plot_h - frac * plot_h
        label = ceiling * frac
        text = f"{label:.0f}" if ceiling >= 10 else f"{label:.1f}"
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" '
            f'stroke="var(--border, #e7e5e4)" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="var(--muted-foreground, #57534e)" font-size="11">{text}</text>'
        )
    for index, label in enumerate(categories):
        cx = left + slot * index + slot / 2
        group_w = bar_w * k + 4 * (k - 1)
        origin = cx - group_w / 2
        for series_index, (_, values) in enumerate(series):
            value = values[index] if index < len(values) else 0.0
            bar_h = 0 if value <= 0 else plot_h * (value / ceiling)
            x = origin + series_index * (bar_w + 4)
            y = top + plot_h - bar_h
            color = CHART_COLORS[series_index % len(CHART_COLORS)]
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
                f'rx="3" fill="{color}"/>'
            )
            if value >= 100:
                value_text = f"{value:.0f}"
            elif value >= 10:
                value_text = f"{value:.1f}"
            else:
                value_text = f"{value:.2f}"
            label_y = y - 4 if y - 4 > top + 8 else top + plot_h - 4
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{label_y:.1f}" text-anchor="middle" '
                f'fill="var(--muted-foreground, #57534e)" font-size="10">{value_text}</text>'
            )
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 18}" text-anchor="middle" '
            f'fill="var(--foreground, #1c1917)" font-size="12">{html.escape(label)}</text>'
        )
    legend_x = left
    for series_index, (name, _) in enumerate(series):
        color = CHART_COLORS[series_index % len(CHART_COLORS)]
        parts.append(f'<rect x="{legend_x}" y="{height - 12}" width="10" height="10" rx="2" fill="{color}"/>')
        parts.append(
            f'<text x="{legend_x + 14}" y="{height - 3}" fill="var(--muted-foreground, #57534e)" '
            f'font-size="11">{html.escape(name)}</text>'
        )
        legend_x += 14 + 7 * len(name) + 18
    parts.append("</svg>")
    return "".join(parts)


def _svg_horizontal_bars(rows: list[tuple[str, float]], *, height: int | None = None) -> str:
    if not rows:
        return ""
    width = 640
    row_h = 28
    left = 132
    right = 58
    top = 8
    chart_h = height or (top + row_h * len(rows) + 8)
    ceiling = _nice_max(max(max(value, 0.0) for _, value in rows))
    parts = [
        f'<svg viewBox="0 0 {width} {chart_h}" height="{chart_h}" role="img" preserveAspectRatio="xMidYMid meet">',
    ]
    plot_w = width - left - right
    for index, (label, value) in enumerate(rows):
        y = top + index * row_h
        bar_w = 0 if value <= 0 else plot_w * (value / ceiling)
        parts.append(
            f'<text x="{left - 8}" y="{y + 16}" text-anchor="end" '
            f'fill="var(--foreground, #1c1917)" font-size="12">{html.escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{left}" y="{y + 6}" width="{bar_w:.1f}" height="14" rx="3" '
            f'fill="{CHART_COLORS[index % len(CHART_COLORS)]}"/>'
        )
        parts.append(
            f'<text x="{left + bar_w + 6:.1f}" y="{y + 17}" '
            f'fill="var(--muted-foreground, #57534e)" font-size="11">{value:.1f}%</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _case_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(case["mode"]): case for case in payload.get("cases", [])}


def _kpi(label: str, value: str, detail: str) -> str:
    return (
        '<section class="card">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-detail">{html.escape(detail)}</div>'
        "</section>"
    )


def render_html(payload: dict[str, Any]) -> str:
    cases = _case_map(payload)
    order = [mode for mode in MODE_ORDER if mode in cases]
    labels = [MODE_LABELS.get(mode, mode) for mode in order]
    has_async = any(mode in cases for mode in ("async_raw", "async_adacode"))
    comparison = payload.get("comparison") or {}
    operators = payload.get("operator_replay") or []
    gpu = html.escape(str(payload.get("gpu_name", "CUDA")))
    torch_version = html.escape(str(payload.get("torch_version", "")))
    cuda_version = html.escape(str(payload.get("cuda_version", "")))
    selector = html.escape(str(payload.get("selector", "contiguous_opt")))
    codec_impl = html.escape(str(payload.get("codec_impl", "c++")))
    simd_backend = html.escape(str(payload.get("simd_backend", "")))
    git_commit = str(payload.get("git_commit", "")).strip()
    cpu_count = payload.get("cpu_count")
    bf16_mode = str(payload.get("bf16_compute_mode", "")).strip()
    codec_note = f"编解码走 C++ {simd_backend}。" if codec_impl == "c++" else "编解码走 Python。"
    config: dict[str, Any] = {}
    if order:
        config = cases[order[0]].get("config") or {}

    extra_meta = []
    if bf16_mode:
        extra_meta.append(f"bf16 {html.escape(bf16_mode)}")
    if cpu_count:
        extra_meta.append(f"CPU {cpu_count} 核")
    if git_commit:
        extra_meta.append(f"commit {html.escape(git_commit)}")
    extra_meta_text = f" · {' · '.join(extra_meta)}" if extra_meta else ""

    gpu_values = [cases[mode]["training"]["peak_gpu_allocated_bytes"] / 2**20 for mode in order]
    pinned_values = [cases[mode]["offload"]["peak_pinned_bytes"] / 2**20 for mode in order]
    compressed_values = [cases[mode]["offload"]["peak_compressed_bytes"] / 2**20 for mode in order]
    step_values = [cases[mode]["training"]["step_time_mean_s"] * 1000 for mode in order]

    gpu_saved = comparison.get("peak_gpu_offload_saved_mib")
    host_saved = comparison.get("peak_host_saved_mib")
    def _rate_pct(val: float | None) -> float | None:
        if val is None or val <= 0:
            return None
        return (1.0 - 1.0 / float(val)) * 100.0

    ratio = comparison.get("adacode_compression_ratio") or comparison.get("async_adacode_compression_ratio")
    rate_pct = _rate_pct(ratio)
    loss_delta = comparison.get("loss_end_abs_delta_raw_vs_adacode")
    if loss_delta is None:
        loss_delta = comparison.get("loss_end_abs_delta_async_raw_vs_async_adacode")
    kpis = [
        _kpi(
            "GPU 峰值差",
            "—" if gpu_saved is None else f"{gpu_saved:.1f} MiB",
            "驻留 GPU − 原始卸载。正值表示卸载腾出了显存。",
        ),
        _kpi(
            "主机峰值差",
            "—" if host_saved is None else f"{host_saved:.1f} MiB",
            "原始卸载 − AdaCode。正值表示压缩降低了主机驻留。",
        ),
        _kpi(
            "AdaCode 压缩率",
            "—" if rate_pct is None else f"{rate_pct:.1f}%",
            "(1 − 主机存储字节 / 原始激活字节) × 100%，header 算在存储里。",
        ),
        _kpi(
            "末端 loss 绝对差",
            "—" if loss_delta is None else ("0" if loss_delta == 0 else f"{loss_delta:.3e}"),
            "同一随机种子下，原始卸载与 AdaCode 的 loss_end。",
        ),
    ]

    rows = []
    for mode in order:
        case = cases[mode]
        train = case["training"]
        stats = case["offload"]
        p50 = train.get("step_time_p50_s")
        p95 = train.get("step_time_p95_s")
        p50_cell = f"<td>{p50 * 1000:.1f}</td>" if p50 is not None else ("<td>—</td>" if has_async else "")
        p95_cell = f"<td>{p95 * 1000:.1f}</td>" if p95 is not None else ("<td>—</td>" if has_async else "")
        rows.append(
            "<tr>"
            f"<td>{html.escape(MODE_LABELS.get(mode, mode))}</td>"
            f"<td>{train['peak_gpu_allocated_bytes'] / 2**20:.1f}</td>"
            f"<td>{_fmt_mib(stats['peak_host_bytes'])}</td>"
            f"<td>{_fmt_mib(stats['peak_pinned_bytes'])}</td>"
            f"<td>{_fmt_mib(stats['peak_compressed_bytes'])}</td>"
            f"<td>{(_rate_pct(stats['compression_ratio']) or 0.0):.1f}%</td>"
            f"<td>{train['step_time_mean_s'] * 1000:.1f}</td>"
            f"{p50_cell}{p95_cell}"
            f"<td>{train['loss_end']:.4f}</td>"
            "</tr>"
        )

    op_rows = []
    op_bars: list[tuple[str, float]] = []
    exact = 0
    for item in operators:
        if item.get("bit_exact"):
            exact += 1
        op_rate = _rate_pct(float(item["compression_ratio"])) or 0.0
        op_bars.append((str(item["operator"]), op_rate))
        fallback = "是" if item.get("raw_fallback") else "否"
        op_rows.append(
            "<tr>"
            f"<td>{html.escape(str(item['operator']))}</td>"
            f"<td>{item['raw_bytes'] / 1024:.0f}</td>"
            f"<td>{item['compressed_bytes'] / 1024:.1f}</td>"
            f"<td>{item['header_bytes']}</td>"
            f"<td>{item['nbits']}</td>"
            f"<td>{fallback}</td>"
            f"<td>{op_rate:.1f}%</td>"
            f"<td>{'通过' if item.get('bit_exact') else '失败'}</td>"
            "</tr>"
        )

    codec_case = cases.get("adacode") or cases.get("async_adacode")
    nbits = {}
    fallback_count = 0
    ada_count = 0
    raw_count = 0
    if codec_case is not None:
        offload_stats = codec_case["offload"]
        nbits = offload_stats.get("nbits_counts") or {}
        fallback_count = int(offload_stats.get("raw_fallback_tensors", 0))
        ada_count = int(offload_stats.get("adacode_tensors", 0))
        raw_count = int(offload_stats.get("raw_tensors", 0))
    nbits_text = "、".join(f"{bits} bit × {count}" for bits, count in nbits.items()) or "无"

    overhead = comparison.get("step_time_codec_overhead_pct")
    offload_overhead = comparison.get("step_time_offload_overhead_pct")

    def _fmt_overhead(pct: float | None) -> str:
        if pct is None:
            return "—"
        factor = pct / 100.0 + 1.0
        return f"{factor:.0f} 倍" if factor >= 10 else f"{factor:.1f} 倍"

    overhead_text = _fmt_overhead(overhead)
    offload_overhead_text = _fmt_overhead(offload_overhead)
    async_step_note = ""
    if has_async:
        parts: list[str] = []
        if "async_raw_speedup_vs_raw" in comparison:
            parts.append(f"异步 Raw 相对同步 Raw 加速 {comparison['async_raw_speedup_vs_raw']:.2f}×")
        if "async_adacode_speedup_vs_adacode" in comparison:
            parts.append(f"异步 AdaCode 相对同步 AdaCode 加速 {comparison['async_adacode_speedup_vs_adacode']:.2f}×")
        if "async_adacode_vs_raw_pct" in comparison:
            parts.append(f"相对同步 Raw 步时差 {comparison['async_adacode_vs_raw_pct']:+.1f}%")
        if parts:
            async_step_note = " " + "，".join(parts) + "。"

    async_section = ""
    if has_async:
        async_rows = []
        for mode in ("async_raw", "async_adacode"):
            if mode not in cases:
                continue
            case = cases[mode]
            stats = case["offload"]
            train = case["training"]
            speedup = "—"
            if mode == "async_raw" and "async_raw_speedup_vs_raw" in comparison:
                speedup = f"{comparison['async_raw_speedup_vs_raw']:.2f}×"
            elif mode == "async_adacode" and "async_adacode_speedup_vs_adacode" in comparison:
                speedup = f"{comparison['async_adacode_speedup_vs_adacode']:.2f}×"
            async_rows.append(
                "<tr>"
                f"<td>{html.escape(MODE_LABELS[mode])}</td>"
                f"<td>{int(stats.get('prefetch_depth', 0))}</td>"
                f"<td>{int(stats.get('prefetch_requests', 0))}</td>"
                f"<td>{int(stats.get('prefetch_hits', 0))}</td>"
                f"<td>{int(stats.get('prefetch_waits', 0))}</td>"
                f"<td>{float(stats.get('prefetch_hit_rate', 0.0)) * 100:.1f}%</td>"
                f"<td>{float(stats.get('deadline_wait_s', 0.0)) * 1000:.2f}</td>"
                f"<td>{float(stats.get('encode_queue_wait_s', 0.0)) * 1000:.2f}</td>"
                f"<td>{float(stats.get('decode_queue_wait_s', 0.0)) * 1000:.2f}</td>"
                f"<td>{int(stats.get('encode_bypassed_tensors', 0))}</td>"
                f"<td>{float(train.get('step_time_p50_s', train['step_time_mean_s'])) * 1000:.1f}</td>"
                f"<td>{float(train.get('step_time_p95_s', train['step_time_mean_s'])) * 1000:.1f}</td>"
                f"<td>{speedup}</td>"
                "</tr>"
            )
        async_section = f"""
        <section class="card">
          <h2>异步预取与调度遥测</h2>
          <p class="note">反序窗口预取命中、deadline 阻塞等待（ms）、编解码队列等待与相对同步基线加速比。</p>
          <div class="table-wrap"><table>
            <thead>
              <tr>
                <th>模式</th><th>窗口</th><th>请求</th><th>命中</th><th>等待</th><th>命中率</th>
                <th>deadline ms</th><th>encode 排队 ms</th><th>decode 排队 ms</th><th>旁路编码</th>
                <th>p50 ms</th><th>p95 ms</th><th>相对同步加速</th>
              </tr>
            </thead>
            <tbody>{''.join(async_rows)}</tbody>
          </table></div>
        </section>
        """

    operator_section = ""
    if op_rows:
        operator_section = f"""
        <section class="card">
          <h2>算子回放</h2>
          <p class="note">同一条 saved-tensor hook 搬运合成 BF16 激活。D2H 流量等于原始字节，header 只出现在主机存储里。bit-exact {exact}/{len(op_rows)}。</p>
          <div class="ops">{_svg_horizontal_bars(op_bars)}</div>
          <div class="table-wrap"><table>
            <thead><tr><th>算子</th><th>原始 KiB</th><th>存储 KiB</th><th>header B</th><th>nbits</th><th>raw fallback</th><th>压缩率</th><th>往返</th></tr></thead>
            <tbody>{''.join(op_rows)}</tbody>
          </table></div>
        </section>
        """

    p_headers = "<th>p50 ms</th><th>p95 ms</th>" if has_async else ""
    table_title = "三组对照" if len(order) == 3 else f"{len(order)}组对照"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>CUDA AdaCode Activation Offload</title>
  <style>
    html, body {{ margin: 0; background: transparent; }}
    body {{
      color: var(--foreground, #1c1917);
      font-family: var(--font-sans, "Segoe UI", sans-serif);
      font-size: 14px;
      line-height: 1.5;
    }}
    .page {{ display: flex; flex-direction: column; gap: 12px; }}
    h1 {{ font-size: 22px; line-height: 1.25; margin: 0; font-weight: 650; }}
    h2 {{ font-size: 15px; margin: 0 0 8px; font-weight: 650; }}
    p {{ margin: 0; }}
    .sub, .note {{ color: var(--muted-foreground, #57534e); font-size: 12px; }}
    .kpis, .charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
    .card {{
      background: var(--card, #ffffff);
      color: var(--card-foreground, inherit);
      border-radius: var(--radius, 12px);
      padding: 16px;
    }}
    .kpi-label {{ color: var(--muted-foreground, #57534e); font-size: 12px; }}
    .kpi-value {{
      font-family: var(--font-mono, ui-monospace, monospace);
      font-size: 22px;
      margin: 4px 0;
    }}
    .kpi-detail {{ color: var(--muted-foreground, #57534e); font-size: 12px; }}
    .chart {{ height: 220px; }}
    .chart svg, .ops svg {{ width: 100%; display: block; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }}
    th, td {{ text-align: right; padding: 6px 6px; border-bottom: 1px solid var(--border, #e7e5e4); white-space: nowrap; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: var(--muted-foreground, #57534e); font-weight: 600; }}
    @media (max-width: 640px) {{
      .kpis, .charts {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <header>
      <h1>CUDA 上的 AdaCode 激活卸载</h1>
      <p class="sub">{gpu} · PyTorch {torch_version} · CUDA {cuda_version} · codec {codec_impl} {simd_backend} · selector {selector} · batch {config.get("batch_size", "—")} · seq {config.get("seq_len", "—")} · hidden {config.get("hidden_size", "—")} · {config.get("layers", "—")} 层 · 测量 {config.get("steps", "—")} 步{extra_meta_text}</p>
    </header>
    <section class="kpis">{''.join(kpis)}</section>
    <section class="charts">
      <article class="card">
        <h2>GPU 分配峰值</h2>
        <p class="note">max_memory_allocated，单位 MiB。只反映显存，不含主机锁页和压缩块。</p>
        <div class="chart">{_svg_grouped_bars(labels, [("峰值", gpu_values)])}</div>
      </article>
      <article class="card">
        <h2>主机驻留峰值</h2>
        <p class="note">锁页是在途或未压缩副本，压缩块是 AdaCode 存储。两者相加才是主机峰值。</p>
        <div class="chart">{_svg_grouped_bars(labels, [("锁页", pinned_values), ("压缩块", compressed_values)])}</div>
      </article>
      <article class="card">
        <h2>单步耗时</h2>
        <p class="note">预热后同步计时，单位 ms。原始卸载步时是驻留的 {offload_overhead_text}，AdaCode 步时是原始卸载的 {overhead_text}。{codec_note}{async_step_note}</p>
        <div class="chart">{_svg_grouped_bars(labels, [("步时", step_values)])}</div>
      </article>
      <article class="card">
        <h2>计量边界</h2>
        <p class="note">训练步里的 AdaCode 码宽：{html.escape(nbits_text)}。BF16 编码 {ada_count} 个，非 BF16 或不足阈值仍走锁页 {raw_count} 个，raw fallback {fallback_count} 个。</p>
        <p style="margin-top:8px">D2H / H2D 按未压缩激活累计，不把 20 字节 ADAC header 算进搬运。header 只计入主机存储和压缩率分子（压缩率 = (1 − 压后/压前) × 100%）。GPU 峰值来自 caching allocator 的分配高水位，原始卸载和 AdaCode 都会丢掉 saved tensor 的 GPU 引用，所以两组显存应接近，压缩收益在主机侧。</p>
      </article>
    </section>
    <section class="card">
      <h2>{table_title}</h2>
      <p class="note">主机峰值是锁页与压缩块同时在场的最大值。D2H 按步平均后与原始卸载的主机峰值一致，header 不在其中。压缩率 = (1 − 压后/压前) × 100%，压后含 header。</p>
      <div class="table-wrap"><table>
        <thead>
          <tr>
            <th>模式</th><th>GPU MiB</th><th>主机 MiB</th><th>锁页 MiB</th><th>压缩块 MiB</th>
            <th>压缩率</th><th>步时 ms</th>{p_headers}<th>loss</th>
          </tr>
        </thead>
        <tbody>{''.join(rows)}</tbody>
      </table></div>
    </section>
    {async_section}
    {operator_section}
  </main>
</body>
</html>
"""


def write_report(payload: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html(payload), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render a CUDA AdaCode offload HTML report")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    write_report(payload, Path(args.output))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
