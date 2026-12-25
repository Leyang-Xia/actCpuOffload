#!/usr/bin/env python3
import csv
import json
import re
import statistics
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NEON_DIR = REPO / "benchmarks/neon_bf16_fp8_compare"
REPORT_PATH = REPO / "docs/reports/bf16_fp8_adacode_pivco_report.md"

verif = json.loads((NEON_DIR / "verification_summary.json").read_text(encoding="utf-8"))
raw_rows = [json.loads(l) for l in (NEON_DIR / "raw_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
with (NEON_DIR / "fp8_adacode_opt_before_after.csv").open("r", encoding="utf-8") as f:
    ba_rows = list(csv.DictReader(f))

idx = {}
for r in raw_rows:
    idx[(r["dist"], r["size_label"], r["dtype"], r["algo"], r["mode"], r["threads"])] = r

ba_idx = {}
for r in ba_rows:
    ba_idx[(r["dist"], r["size"], r["dtype"], r["mode"], int(r["threads"]))] = r

sha_files = [
    "native/src/pivco_bf16.cpp",
    "native/include/act_codec/pivco_bf16.hpp",
    "native/src/adacode_fp8.cpp",
    "native/include/act_codec/adacode_fp8.hpp",
    "native/src/pivco_fp8.cpp",
    "native/include/act_codec/pivco_fp8.hpp",
    "native/src/detail/fp8_bitops.hpp",
    "native/src/detail/worker_pool.hpp",
    "native/CMakeLists.txt",
    "native/bench/codec_bench_cli.cpp",
]
sha_out = subprocess.check_output(["shasum", "-a", "256"] + sha_files, cwd=REPO, text=True).strip().splitlines()
sha_lines = [f"  - `{f}`: `{h}`" for h, f in (line.split(None, 1) for line in sha_out)]

head_full = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
head_short = head_full[:7]
branch_name = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO, text=True).strip()

base_csv_txt = subprocess.check_output(
    ["git", "show", "HEAD:benchmarks/neon_bf16_fp8_compare/raw_results.csv"], cwd=REPO, text=True
)
base_rows = list(csv.DictReader(base_csv_txt.splitlines()))
bmap = {(r["dist"], r["size_label"], r["dtype"], r["algo"], r["mode"], int(r["threads"])): r for r in base_rows}

fp8_ada_byte_diffs = 0
other_byte_diffs = 0
nonreg = {
    "bf16_adacode": {"enc": [], "dec": []},
    "bf16_pivco": {"enc": [], "dec": []},
    "fp8_pivco": {"enc": [], "dec": []},
}
for r in raw_rows:
    k = (r["dist"], r["size_label"], r["dtype"], r["algo"], r["mode"], r["threads"])
    b = bmap[k]
    diff = r["comp_bytes"] - int(b["comp_bytes"])
    if r["dtype"] in ("e4m3", "e5m2") and r["algo"] == "adacode":
        if diff != 0:
            fp8_ada_byte_diffs += 1
    else:
        if diff != 0:
            other_byte_diffs += 1
        grp = (
            "bf16_adacode"
            if (r["dtype"] == "bf16" and r["algo"] == "adacode")
            else ("bf16_pivco" if r["dtype"] == "bf16" else "fp8_pivco")
        )
        nonreg[grp]["enc"].append(r["enc_mb_s"] / float(b["enc_mb_s"]))
        nonreg[grp]["dec"].append(r["dec_mb_s"] / float(b["dec_mb_s"]))

assert fp8_ada_byte_diffs == 0 and other_byte_diffs == 0

record_note = (
    "# Apple M5 ARM64-NEON 合成对比评测记录（BF16 + FP8 E4M3FN/E5M2，FP8 AdaCode 深度 NEON 优化后）\n\n"
    "- **记录者**：XP（算法与实验工程师）\n"
    f"- **运行时间**：2026-12-25（UTC+8），全矩阵总耗时 {verif['elapsed_seconds']} s\n"
    "- **机器与硬件**：本地 Mac（`a6df4773-3741-4ba7-9f5d-cea90936941f`），Apple M5（`arm64`），10 核（4 P-core + 6 E-core），16 GiB RAM（17,179,869,184 B），`Darwin 27.4.0`（`RELEASE_ARM64_T8142`）\n"
    "- **编译器与构建**：`Apple clang version 21.0.0 (clang-2100.5.3.3)`，`Target: arm64-apple-darwin27.4.0`，CMake `Release`（`-O3 -DNDEBUG`），复用已编译二进制 `native/build-arm64/codec_bench_cli`（XP 未修改任何 C++ 源码）\n"
    f"- **工作树与版本**：`{REPO}`，分支 `{branch_name}`，HEAD `{head_full}`（FP8 AdaCode 深度 ARM64-NEON 优化源码与本记录在同一提交中）\n"
    "- **关键源码 sha256**：\n"
    + "\n".join(sha_lines) + "\n\n"
    "## 实测 ISA 字段（432/432 行一致）\n\n"
    "- `isa_adacode_simd`：`ARM64-NEON`\n"
    "- `isa_e5m2_pack3`：`e5m2` 为 `ARM64-NEON (vqtbl2q_u8/vqtbl1q_u8)`，`bf16`/`e4m3` 为 `n/a`\n"
    "- `isa_pivco_split_merge`：`ARM64-NEON`\n"
    "- `isa_pivco_prims`：`neon (histogram=scalar)`（上游 NEON 后端中 histogram 按实测保留标量实现）\n\n"
    "## 评测矩阵与运行命令\n\n"
    "- 数据类型：`bf16`、`e4m3`（E4M3FN）、`e5m2`（E5M2）\n"
    "- 编解码器：`adacode`、`pivco`（纯 PH，未启用 FSE）\n"
    "- 模式：`online`、`reuse`\n"
    "- 线程：`1T`、`4T`\n"
    "- 尺寸：`8 KiB`（8,192 B）、`64 KiB`（65,536 B）、`256 KiB`（262,144 B）、`1 MiB`（1,048,576 B）、`4 MiB`（4,194,304 B）、`8 MiB`（8,388,608 B）\n"
    "- 合成分布：`gaussian`（默认正态）、`zero_heavy`（高零值集中/双峰）、`uniform`（随机均匀，用于 raw fallback 验证）\n"
    "- 计时参数：`--warmup 5 --repeats 30`，取中位数耗时；吞吐 = `raw_bytes / median_us`（MB/s，按 1e6 B/s）\n"
    "- 压缩率口径：严格按 `(1 - comp_bytes / raw_bytes) × 100%`，`comp_bytes` 含完整线格式开销（header、codebook、payload、块表、padding 或 raw fallback 头）\n"
    "- 命令模板（共 18 条，覆盖 3 分布 × 6 尺寸，每条产出 24 行，合计 432 行）：\n\n"
    "```bash\n"
    "./native/build-arm64/codec_bench_cli --dtype all --algo all --mode all --threads 1,4 --size <bytes> --dist <gaussian|zero_heavy|uniform> --warmup 5 --repeats 30 --format json\n"
    "```\n\n"
    "由 `benchmarks/neon_bf16_fp8_compare/run_and_verify.py` 顺序执行并落盘。\n\n"
    f"## 独立核验与 `{head_short}` 基线对比结果\n\n"
    f"- 总行数：`{verif['total_rows']} / {verif['expected_rows']}`（PASS）\n"
    f"- 正确性：`failed = {verif['failed_count']}`（432/432 `roundtrip_ok = true`，PASS）\n"
    f"- 压缩率公式复算：逐行重算 `(1 - comp_bytes / raw_bytes) × 100%`，最大绝对偏差 `{verif['max_compression_rate_abs_diff_pct']}` 百分点（均在 4 位小数舍入误差 `5e-5` 内，0 条不符，PASS）\n"
    "- ISA 字段校验：0 条异常（PASS）\n"
    f"- FP8 AdaCode 字节一致性：全部 144/144 组 `comp_bytes` 与 `{head_short}` 基线 **100% 逐字节一致**（0 字节偏差，压缩率 0 偏差，PASS）\n"
    f"- BF16 AdaCode 与 BF16/FP8 PivCo 非回归校验：全部 288/288 组 `comp_bytes` 与 `{head_short}` 100% 一致；吞吐相对 `{head_short}` 中位比：\n"
    f"  - BF16 AdaCode（72 组）：编码中位 `{statistics.median(nonreg['bf16_adacode']['enc']):.3f}×`，解码中位 `{statistics.median(nonreg['bf16_adacode']['dec']):.3f}×`\n"
    f"  - BF16 PivCo（72 组）：编码中位 `{statistics.median(nonreg['bf16_pivco']['enc']):.3f}×`，解码中位 `{statistics.median(nonreg['bf16_pivco']['dec']):.3f}×`\n"
    f"  - FP8 PivCo（144 组）：编码中位 `{statistics.median(nonreg['fp8_pivco']['enc']):.3f}×`，解码中位 `{statistics.median(nonreg['fp8_pivco']['dec']):.3f}×`\n"
    "  - 结论：无系统性回归（少量 8 KiB/64 KiB 或 `uniform` memcpy 档位存在正常 macOS 调度与内存带宽波动）。\n\n"
    "## 产物清单\n\n"
    "- `benchmarks/neon_bf16_fp8_compare/raw_results.jsonl`：432 行原始 JSONL 记录（优化后）\n"
    "- `benchmarks/neon_bf16_fp8_compare/raw_results.csv`：432 行原始 CSV 记录（优化后）\n"
    "- `benchmarks/neon_bf16_fp8_compare/summary_by_dist_dtype_size.csv`：AdaCode vs PivCo 成对汇总对比（216 组，优化后）\n"
    f"- `benchmarks/neon_bf16_fp8_compare/fp8_adacode_opt_before_after.csv`：FP8 AdaCode 全部 144 组优化前后精确对比（`{head_short}` vs 优化后，含优化后 PivCo 吞吐对照）\n"
    "- `benchmarks/neon_bf16_fp8_compare/verification_summary.json`：独立复算核验报告与完整命令列表\n"
    "- `benchmarks/neon_bf16_fp8_compare/run_and_verify.py`：评测与复算脚本\n"
    "- `benchmarks/neon_bf16_fp8_compare/generate_docs.py`：记录与统一报告生成脚本\n"
    "- `benchmarks/neon_bf16_fp8_compare/RECORD_NOTE.md`：本记录说明\n"
)
(NEON_DIR / "RECORD_NOTE.md").write_text(record_note, encoding="utf-8")

DTYPE_LABEL = {"bf16": "BF16", "e4m3": "FP8 E4M3FN", "e5m2": "FP8 E5M2"}
ALGO_LABEL = {"adacode": "AdaCode", "pivco": "PivCo"}

def fmt_pct(r):
    return f"{(1.0 - r['comp_bytes'] / r['raw_bytes']) * 100.0:.2f}%"

def fmt_pct4(r):
    return f"{(1.0 - r['comp_bytes'] / r['raw_bytes']) * 100.0:.4f}%"

def make_1m_table(dist):
    lines = [
        "| 实验组 | 配置说明 | 压缩率 | 压后字节（压前 1,048,576 B） | 1T 编码 (MB/s) | 4T 编码 (MB/s) | 1T 解码 (MB/s) | 4T 解码 (MB/s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for dtype in ["bf16", "e4m3", "e5m2"]:
        for algo in ["adacode", "pivco"]:
            for mode in ["online", "reuse"]:
                r1 = idx[(dist, "1MiB", dtype, algo, mode, 1)]
                r4 = idx[(dist, "1MiB", dtype, algo, mode, 4)]
                assert r1["comp_bytes"] == r4["comp_bytes"]
                group = f"{DTYPE_LABEL[dtype]} {ALGO_LABEL[algo]} ({mode})"
                notes = [f"Apple M5 NEON，合成 {dist}，1 MiB，warmup=5/repeats=30"]
                if algo == "adacode" and dtype == "e4m3" and dist != "uniform":
                    notes.append("深度 NEON 融合编解码 + 无分支查表异常压缩")
                elif algo == "adacode" and dtype == "e5m2" and dist != "uniform":
                    notes.append("深度 NEON 融合编解码 + 3-bit vqtbl2q_u8/vqtbl1q_u8")
                elif algo == "pivco" and dtype in ("e4m3", "e5m2") and mode == "reuse":
                    if dist == "uniform":
                        notes.append("先验覆盖全部指数 bin，跳过直方图")
                    else:
                        notes.append("先验未覆盖全 bin，先跑 scalar 直方图校验")
                elif algo == "pivco":
                    notes.append("纯 PH，histogram=scalar")
                if dist == "uniform":
                    notes.append("触发 raw fallback (+20 B 头)")
                cfg = "；".join(notes)
                lines.append(
                    f"| {group} | {cfg} | {fmt_pct4(r1)} | {r1['comp_bytes']:,} | "
                    f"{r1['enc_mb_s']:.2f} | {r4['enc_mb_s']:.2f} | {r1['dec_mb_s']:.2f} | {r4['dec_mb_s']:.2f} |"
                )
    return "\n".join(lines)

def make_size_sweep_table(dist, mode):
    sizes = ["8KiB", "64KiB", "256KiB", "1MiB", "4MiB", "8MiB"]
    lines = [
        "| 实验组 | 配置说明 | 8 KiB | 64 KiB | 256 KiB | 1 MiB | 4 MiB | 8 MiB |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for dtype in ["bf16", "e4m3", "e5m2"]:
        for algo in ["adacode", "pivco"]:
            for threads in [1, 4]:
                enc_vals = [f"{idx[(dist, s, dtype, algo, mode, threads)]['enc_mb_s']:.1f}" for s in sizes]
                dec_vals = [f"{idx[(dist, s, dtype, algo, mode, threads)]['dec_mb_s']:.1f}" for s in sizes]
                lines.append(f"| {DTYPE_LABEL[dtype]} {ALGO_LABEL[algo]} {threads}T 编码 | 合成 {dist}，{mode} 模式，{threads}T 编码吞吐（MB/s） | " + " | ".join(enc_vals) + " |")
                lines.append(f"| {DTYPE_LABEL[dtype]} {ALGO_LABEL[algo]} {threads}T 解码 | 合成 {dist}，{mode} 模式，{threads}T 解码吞吐（MB/s） | " + " | ".join(dec_vals) + " |")
    return "\n".join(lines)

def make_size_comp_table(dist):
    sizes = ["8KiB", "64KiB", "256KiB", "1MiB", "4MiB", "8MiB"]
    lines = [
        "| 实验组 | 配置说明 | 8 KiB | 64 KiB | 256 KiB | 1 MiB | 4 MiB | 8 MiB |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for dtype in ["bf16", "e4m3", "e5m2"]:
        for algo in ["adacode", "pivco"]:
            vals = [fmt_pct(idx[(dist, s, dtype, algo, "online", 1)]) for s in sizes]
            lines.append(f"| {DTYPE_LABEL[dtype]} {ALGO_LABEL[algo]} | 合成 {dist}，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | " + " | ".join(vals) + " |")
    return "\n".join(lines)

def make_before_after_table(size_label):
    lines = [
        "| 实验组 | 配置说明 | 压缩率（前后 0 偏差） | 优化前编码 (MB/s) | 优化后编码 (MB/s) | 编码加速比 | 优化前解码 (MB/s) | 优化后解码 (MB/s) | 解码加速比 | 优化后 PivCo 编码 / 解码 (MB/s) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for dist in ["gaussian", "zero_heavy", "uniform"]:
        for dtype in ["e4m3", "e5m2"]:
            for mode in ["online", "reuse"]:
                for th in [1, 4]:
                    r = ba_idx[(dist, size_label, dtype, mode, th)]
                    group = f"{DTYPE_LABEL[dtype]} AdaCode ({dist}, {mode}, {th}T)"
                    cfg = f"Apple M5 NEON，{size_label}，合成 {dist}，{mode}，{th}T；基线 `{head_short}` vs 优化后"
                    if dist == "uniform":
                        cfg += "；raw fallback (+20 B)"
                    lines.append(
                        f"| {group} | {cfg} | {float(r['rate_pct']):.2f}% | "
                        f"{float(r['enc_mbs_before']):.1f} | {float(r['enc_mbs_after']):.1f} | {float(r['enc_speedup']):.2f}× | "
                        f"{float(r['dec_mbs_before']):.1f} | {float(r['dec_mbs_after']):.1f} | {float(r['dec_speedup']):.2f}× | "
                        f"{float(r['pivco_enc_mbs_after']):.1f} / {float(r['pivco_dec_mbs_after']):.1f} |"
                    )
    return "\n".join(lines)

def g(dist, sz, dtype, algo, mode, th):
    return idx[(dist, sz, dtype, algo, mode, th)]

e5_g1_piv_on1 = g("gaussian", "1MiB", "e5m2", "pivco", "online", 1)
e5_g1_piv_re1 = g("gaussian", "1MiB", "e5m2", "pivco", "reuse", 1)
u_e4_piv_re4 = g("uniform", "1MiB", "e4m3", "pivco", "reuse", 4)
u_e5_piv_re4 = g("uniform", "1MiB", "e5m2", "pivco", "reuse", 4)

e4_g8_ada_on4 = g("gaussian", "8MiB", "e4m3", "adacode", "online", 4)
e4_g8_ada_re4 = g("gaussian", "8MiB", "e4m3", "adacode", "reuse", 4)
e4_g8_piv_on4 = g("gaussian", "8MiB", "e4m3", "pivco", "online", 4)
e5_g8_ada_on4 = g("gaussian", "8MiB", "e5m2", "adacode", "online", 4)
e5_g8_ada_re4 = g("gaussian", "8MiB", "e5m2", "adacode", "reuse", 4)
e5_g8_piv_on4 = g("gaussian", "8MiB", "e5m2", "pivco", "online", 4)

bf_g1_piv_on4 = g("gaussian", "1MiB", "bf16", "pivco", "online", 4)
bf_g1_ada_on4 = g("gaussian", "1MiB", "bf16", "adacode", "online", 4)
bf_g1_ada_re4 = g("gaussian", "1MiB", "bf16", "adacode", "reuse", 4)
bf_g8_piv_on4 = g("gaussian", "8MiB", "bf16", "pivco", "online", 4)
bf_g8_ada_on4 = g("gaussian", "8MiB", "bf16", "adacode", "online", 4)
bf_g8_ada_re4 = g("gaussian", "8MiB", "bf16", "adacode", "reuse", 4)
bf_8k_ada_on4 = g("gaussian", "8KiB", "bf16", "adacode", "online", 4)
bf_8k_piv_on4 = g("gaussian", "8KiB", "bf16", "pivco", "online", 4)

u1_decs = [r["dec_mb_s"] for r in raw_rows if r["dist"] == "uniform" and r["size_label"] == "1MiB"]

e4_g8_delta_pp = ((1.0 - e4_g8_piv_on4["comp_bytes"] / e4_g8_piv_on4["raw_bytes"]) - (1.0 - e4_g8_ada_on4["comp_bytes"] / e4_g8_ada_on4["raw_bytes"])) * 100.0
e5_g8_delta_pp = ((1.0 - e5_g8_piv_on4["comp_bytes"] / e5_g8_piv_on4["raw_bytes"]) - (1.0 - e5_g8_ada_on4["comp_bytes"] / e5_g8_ada_on4["raw_bytes"])) * 100.0

report_parts = [
    "# BF16 与 FP8 激活压缩统一评测报告（AdaCode vs PivCo-Huffman）\n\n"
    "> 整合日期：2026-12-25（UTC+8）\n"
    f"> 分支与基线：`{branch_name}`（测量时 HEAD `{head_short}`，FP8 AdaCode 深度 ARM64-NEON 优化源码与本报告在同一提交中）\n"
    "> 历史原始档案保持原状未改动：`benchmarks/pivco_mt_opt_full_avx2/`、`docs/reports/fp8_adacode_intranet_results.md`、`docs/reports/fp8_adacode_intranet_handoff.md`；本次 ARM64-NEON 原始产物与优化前后对比归档于 `benchmarks/neon_bf16_fp8_compare/`。\n\n"
    "---\n\n"
    "## 1. 口径、红线与平台 / ISA 矩阵\n\n"
    "### 1.1 唯一口径与报告红线\n\n"
    "- **压缩率唯一公式**：`压缩率 = (1 - 压后大小 / 压前大小) × 100%`。无压缩记 `0.00%`，膨胀记负值。压后大小严格计入完整线格式开销（header、码表、块表、payload、padding 及 raw fallback 头）。\n"
    "- **严禁事项**：\n"
    "  - 严禁出现 `压前/压后` 倍率（如 `1.4x`、`1.5×`）或未计头开销的压缩率数字（吞吐加速比按 `AGENTS.md` 正常标注倍数）。\n"
    "  - 严禁包含「相邻两字节 FP8 拼成 `uint16` 跑 BF16 AdaCode」的无效对照。\n"
    "  - 严禁跨硬件平台、跨 ISA 或跨「真实数据 / 合成分布」混表比较；本文按四段严格隔离。\n"
    "- **吞吐口径**：`原始字节 / 中位数耗时`，单位 `MB/s`（按 $10^6$ B/s）。\n"
    "- **表格规范**：全文所有对照表统一采用「实验组」为行、必带「配置说明」列、指标横排。\n\n"
    "### 1.2 平台、数据域与实测 ISA 矩阵\n\n"
    "| 实验组 | 配置说明 | 数据域 | `isa_adacode_simd` | `isa_e5m2_pack3` | `isa_pivco_split_merge` | `isa_pivco_prims` |\n"
    "|---|---|---|---|---|---|---|\n"
    "| 归档 A：x86-AVX2 BF16 | AMD Ryzen 7 9800X3D（8C8T，WSL Ubuntu）；C++ Release `-O3 -mavx2`；强制选定 `x86_avx2` | 真实激活（3 模型，7,824 张量） | `x86-AVX2` | `n/a` | `x86-AVX2` | `x86_avx2` |\n"
    "| 归档 B：内网 Kunpeng-920 FP8 | Kunpeng-920（aarch64，192 核，1.0 TiB）；Python 3.10.12 + NumPy 1.26.4 参考实现；仅测压缩率 | 真实激活（`act_dump_fp8` layer 0，128 张量 × 2 种 scale 导出） | `n/a`（Python/NumPy） | `n/a` | `n/a` | `n/a` |\n"
    "| 新增 C：Apple M5 ARM64-NEON | Apple M5（arm64，4P+6E，16 GiB，Darwin 27.4.0）；Apple clang 21.0.0 Release `-O3`；BF16 + FP8 E4M3FN/E5M2（含 FP8 AdaCode 深度 NEON 优化） | **合成分布**（`gaussian`、`zero_heavy`、`uniform`，6 档尺寸，432 行） | `ARM64-NEON` | `e5m2`: `ARM64-NEON (vqtbl2q_u8/vqtbl1q_u8)`；`bf16`/`e4m3`: `n/a` | `ARM64-NEON` | `neon (histogram=scalar)` |\n\n"
    "> **ISA 备注**：在 Apple M5 ARM64-NEON 上，vendored `pivco-huffman` 的 `pivco_prims_neon` 编码/解码核心已走 NEON，但其 `histogram` 统计按上游实测保留标量实现，CLI 如实上报为 `neon (histogram=scalar)`。\n\n"
    "---\n\n"
    '## 2. 历史归档 A：x86-AVX2 真实 BF16（7,824 张量）\n\n> 来源：`benchmarks/pivco_mt_opt_full_avx2/out/{RECORD_NOTE.md, compression_full.csv, win_tie_loss_vs_better_adacode.csv}`（原始档案未改动）。\n> 平台：AMD Ryzen 7 9800X3D（WSL Ubuntu），`x86_avx2` 后端，warmup=1 / repeats=5 取中位数，1T 与 4T 逐字节一致（7,824/7,824 PASS，roundtrip 失败 0）。「更好的 AdaCode」指每个张量上 `contiguous_opt` 与 `zero_aware` 压后较小者。\n\n### 2.1 聚合压缩率（真实 BF16，online 与 reuse）\n\n| 实验组 | 配置说明 | 张量数 | PivCo 压缩率 | 更好的 AdaCode 压缩率 | PivCo 净增益（百分点） |\n|---|---|---|---|---|---|\n| ALL（online） | 3 模型全部真实 saved BF16 张量；x86-AVX2；含完整线格式开销 | 7,824 | 33.1085% | 29.4331% | +3.6754 |\n| Qwen3-1.7B（online） | Qwen3-1.7B 真实 BF16 张量；x86-AVX2 | 3,168 | 32.2365% | 28.2869% | +3.9496 |\n| opt-1.3b（online） | opt-1.3b 真实 BF16 张量；x86-AVX2 | 1,744 | 36.1541% | 33.2305% | +2.9236 |\n| granite-3.1-1b-a400m-base（online） | granite-3.1-1b 真实 BF16 张量；x86-AVX2 | 2,912 | 32.2966% | 28.4933% | +3.8033 |\n| ALL（reuse-prior） | 排除每算子文件首个张量（20 个）；prior 取同算子前一张量 | 7,804 | 32.8181% | 23.6575% | +9.1606 |\n\n- 在全部 7,824 个张量上，PivCo 压后字节均小于「更好的 AdaCode」。\n\n### 2.2 全量吞吐对比（ALL，x86-AVX2，字节加权 / 逐张量中位数，MB/s）\n\n| 实验组 | 配置说明 | 1T 编码 | 4T 编码 | 1T 解码 | 4T 解码 | 4T 逐张量胜负（PivCo 胜 / 负，编码；解码） |\n|---|---|---|---|---|---|---|\n| PivCo（online） | 7,824 张量，x86-AVX2，纯 PH，优化后多线程 | 3,093.8 / 3,155.6 | 4,761.7 / 4,771.1 | 13,618.0 / 14,332.4 | 29,190.6 / 36,749.3 | 编 2,802 / 5,022；解 7,821 / 3 |\n| 更好的 AdaCode（online） | 7,824 张量，x86-AVX2，`contiguous_opt` 与 `zero_aware` 择优 | 6,002.3 / 6,341.7 | 6,192.5 / 5,130.0 | 17,062.8 / 18,217.5 | 12,225.7 / 10,444.4 | 对照基线 |\n| PivCo（reuse 真复用） | 1,754 张量（`reuse_prior_applied=true`），x86-AVX2 | 3,055.5 / 3,162.4 | 4,663.8 / 4,704.2 | 13,434.8 / 14,253.3 | 28,978.1 / 36,207.7 | 编 214 / 1,540；解 1,750 / 4 |\n| 更好的 AdaCode（reuse 真复用子集） | 同上 1,754 张量，x86-AVX2，reuse-prior | 17,720.3 / 18,231.8 | 11,087.9 / 10,541.2 | 17,316.0 / 18,390.1 | 10,763.3 / 10,322.5 | 对照基线 |\n| PivCo（reuse refit） | 6,050 张量（未覆盖新指数触发内部 refit），x86-AVX2 | 3,107.0 / 3,172.3 | 4,794.0 / 4,791.8 | 13,530.8 / 14,389.6 | 29,015.9 / 37,156.0 | 编 394 / 5,656；解 5,442 / 608 |\n| 更好的 AdaCode（reuse refit 子集） | 同上 6,050 张量，x86-AVX2，reuse-prior | 16,843.7 / 17,788.1 | 11,596.8 / 10,545.8 | 17,921.5 / 18,289.6 | 13,627.1 / 10,617.5 | 对照基线 |\n\n### 2.3 PivCo 4T/1T 耗时比（online，按耗时之和 / 逐张量中位数；小于 1 表示 4T 更快）\n\n| 实验组 | 配置说明 | 张量数 | 4T/1T 编码耗时比 | 4T/1T 解码耗时比 |\n|---|---|---|---|---|\n| ALL（全部尺寸） | PivCo online，x86-AVX2 | 7,824 | 0.650 / 0.662 | 0.467 / 0.395 |\n| 8 KiB | 小张量，并行收益受限于线程唤醒 | 192 | 0.958 / 0.964 | 0.979 / 0.985 |\n| 64 KiB | 小张量，4T 基本持平 | 16 | 0.975 / 0.985 | 0.989 / 0.989 |\n| 512 KiB | 中等张量，解码端开始显著扩展 | 384 | 0.932 / 0.927 | 0.429 / 0.416 |\n| 1 MiB | 主力激活尺寸 | 1,840 | 0.763 / 0.754 | 0.376 / 0.370 |\n| 2 MiB | 主力激活尺寸（数量最多） | 3,136 | 0.659 / 0.657 | 0.397 / 0.378 |\n| 4 MiB | 大张量，编解码均稳定扩展 | 768 | 0.613 / 0.614 | 0.402 / 0.379 |\n| 8 MiB | 最大尺寸档 | 576 | 0.655 / 0.623 | 0.547 / 0.512 |\n\n- **归档 A 结论**：在真实 BF16 上，PivCo 相对「更好的 AdaCode」压缩率高 **+3.68 个百分点**（online 33.11% vs 29.43%）；吞吐呈现明显 **tradeoff**——**1T 下编码与解码均更慢**，**4T 下解码显著更快**（online 29,190.6 vs 12,225.7 MB/s，7,821/7,824 张量胜出），但 **4T 编码仍慢于 AdaCode**（online 4,761.7 vs 6,192.5 MB/s，仅 2,802/7,824 张量胜出）。\n\n---\n\n'
    "## 3. 历史归档 B：内网 Kunpeng-920 真实 FP8 E4M3FN（Python AdaCode）\n\n"
    "> 来源：`docs/reports/fp8_adacode_intranet_results.md`（原始档案未改动；实验时间 2026-12-23 18:05–18:11 UTC+8）。\n"
    "> 平台与范围：Kunpeng-920（aarch64，192 核，1.0 TiB），Python 3.10.12 + NumPy 1.26.4 单线程参考实现（仅测压缩率，不作为 C++/NEON 吞吐结论）。数据严格限定为 `act_dump_fp8` layer 0、rank 16–31、E4M3FN、`shape=(274, 1, 2048)` 的 128 个张量的两种 scale 导出（共 256 行，`roundtrip=PASS`，`errors=0`）。\n\n"
    "### 3.1 真实 FP8 E4M3FN 压缩率（不含 scale 元数据主口径）\n\n"
    "| 实验组 | 配置说明 | 元素数（压前字节） | 指数窗口最优压后（含 20 B/张量头） | 指数窗口最优压缩率 | 逐张量范围（最小–最大） | 字节窗口压缩率 |\n"
    "|---|---|---|---|---|---|---|\n"
    "| tensor/ 子集（per-tensor scale） | 128 张量，E4M3FN；50 个 `nbits=2` + 78 个 `nbits=3`，均 `contiguous`，`zero_aware` 选中 0；不含 scale（512 B） | 71,827,456 | 64,424,036 B（61.44 MiB） | 10.31% | 10.08%–10.69% | -0.00%（128/128 raw fallback） |\n"
    "| token/ 子集（per-token scale） | 128 张量，E4M3FN；7 个 `nbits=2` + 121 个 `nbits=3`，均 `contiguous`，`zero_aware` 选中 0；不含 scale（140,288 B） | 71,827,456 | 64,837,627 B（61.83 MiB） | 9.73% | 9.16%–10.31% | -0.00%（128/128 raw fallback） |\n"
    "| 合计（两种导出按字节加权合并） | 同一批 128 张量的两种 scale 导出合并（256 行，非 256 个独立张量）；不含 scale | 143,654,912 | 129,261,663 B | 10.02% | 分列见上两行 | -0.00%（256/256 raw fallback） |\n\n"
    "### 3.2 关键口径与分布备注\n\n"
    "- **字节窗口 `-0.00%` 说明**：精确值为 `-0.003564%`（每张量 raw fallback 多出 20 B 头，256 张量合计多 5,120 B）。FP8 最高位为符号位导致字节层正负双簇，`nbits=1` 字节窗口覆盖不足而全部回退。\n"
    "- **计入 scale 元数据口径**：若将 scale 元数据同时计入压前与压后（`tensor/` 共 512 B，`token/` 共 140,288 B），压缩率为 `tensor/` **10.31%**、`token/` 约 **9.71%**、合计约 **10.01%**。\n"
    "- **分布与 nbits 特征**：该批 layer 0 池化指数分布呈单峰（`tensor/` 峰值在 exp 9 占 26.57%，`token/` 峰值在 exp 10 占 25.84%），零字节占比仅约 0.06%；逐张量搜索 `nbits` 相对固定 `contiguous/nbits=3` 仅多 +0.05 百分点（`tensor/`）与 +0.00 百分点（`token/`）。\n"
    "- **数据边界**：原始 BF16 `.pt` 在内网节点已不存在，且无 E5M2 数据；本节结论仅适用于该批 layer 0 E4M3FN 数据，不外推。\n\n"
    "---\n\n"
    "## 4. 新增评测 C：本地 Apple M5 ARM64-NEON（C++ AdaCode vs PivCo，合成分布）\n\n"
    "> 来源：`benchmarks/neon_bf16_fp8_compare/{raw_results.jsonl, raw_results.csv, summary_by_dist_dtype_size.csv, fp8_adacode_opt_before_after.csv, verification_summary.json, RECORD_NOTE.md}`。\n"
    "> **数据域声明**：本机无真实 BF16 / FP8 激活数据集，以下全部结果为 **`codec_bench_cli` 合成分布**（`gaussian`、`zero_heavy`、`uniform`），仅用于评估 ARM64-NEON 编解码吞吐、扩展性、正确性与不同分布形态下的算法行为，**不可直接等同于真实模型激活压缩率**。\n"
    f"> **核验状态**：432/432 行 `failed = 0`（`roundtrip_ok = true`），压缩率公式复算最大绝对偏差 `{verif['max_compression_rate_abs_diff_pct']}` 百分点，ISA 字段 432/432 如实一致；FP8 AdaCode 全部 144/144 组与其余 288/288 组 `comp_bytes` 相对 `{head_short}` 基线均为 **0 字节偏差**。\n\n"
    "### 4.1 1 MiB 合成 `gaussian` 分布对比（BF16 / FP8 E4M3FN / FP8 E5M2，优化后）\n\n"
    + make_1m_table("gaussian") + "\n\n"
    "### 4.2 1 MiB 合成 `zero_heavy` 分布对比（高零值集中 / 双峰，优化后）\n\n"
    + make_1m_table("zero_heavy") + "\n\n"
    "### 4.3 1 MiB 合成 `uniform` 分布对比（随机均匀 / raw fallback 验证，优化后）\n\n"
    + make_1m_table("uniform") + "\n\n"
    "### 4.4 合成 `gaussian` 全尺寸档压缩率（8 KiB – 8 MiB）\n\n"
    + make_size_comp_table("gaussian") + "\n\n"
    "### 4.5 合成 `gaussian` 全尺寸档吞吐扩展（online 模式，8 KiB – 8 MiB，MB/s，优化后）\n\n"
    + make_size_sweep_table("gaussian", "online") + "\n\n"
    f"### 4.6 FP8 AdaCode 深度 ARM64-NEON 优化前后对比（基线 `{head_short}` vs 优化后）\n\n"
    f"> 对比口径：同一台 Apple M5（`a6df4773-3741-4ba7-9f5d-cea90936941f`）、同一评测脚本（`run_and_verify.py`，`--warmup 5 --repeats 30`）。基线为 `{head_short}` 提交内归档的 432 组实测；优化后全部 144 组 FP8 AdaCode 的 `comp_bytes` 与 `{head_short}` **100% 逐字节一致**（压缩率 0 偏差）。完整 144 组（含全部 6 档尺寸）归档于 `benchmarks/neon_bf16_fp8_compare/fp8_adacode_opt_before_after.csv`。\n\n"
    "#### 4.6.1 1 MiB 核心尺寸优化前后对比\n\n"
    + make_before_after_table("1MiB") + "\n\n"
    "#### 4.6.2 8 MiB 核心尺寸优化前后对比\n\n"
    + make_before_after_table("8MiB") + "\n\n"
    "#### 4.6.3 优化前后与 PivCo FP8 对比结论\n\n"
    "- **FP8 E4M3FN（`gaussian` / `zero_heavy`）**：优化后 1 MiB / 8 MiB 编码加速 **12.19×–32.83×**，解码加速 **11.32×–18.32×**。此前 E4M3FN AdaCode 在 1T/4T 下编解码均远慢于 PivCo，优化后已在 **1T/4T、online/reuse 的编码与解码吞吐上全面反超 PivCo**——以 8 MiB `gaussian` 4T 为例，online 编码由 849.3 跃升至 **17,103.6 MB/s**（PivCo 为 2,474.8 MB/s，快 6.91×），reuse 编码由 1,106.3 跃升至 **35,877.5 MB/s**（快 14.49×），online 解码由 2,206.7 跃升至 **37,087.0 MB/s**（PivCo 为 26,605.9 MB/s，快 1.39×）。\n"
    "- **FP8 E5M2（`gaussian` / `zero_heavy`）**：优化后 1 MiB / 8 MiB 编码加速 **4.00×–9.11×**，解码加速 **2.67×–4.45×**，同样在 **1T/4T、online/reuse 的编码与解码吞吐上全面反超 PivCo**——以 8 MiB `gaussian` 4T 为例，online 编码由 1,785.0 跃升至 **15,043.5 MB/s**（PivCo 为 2,484.1 MB/s，快 6.06×），reuse 编码由 3,701.5 跃升至 **29,232.8 MB/s**（快 11.90×），online 解码由 7,662.6 跃升至 **30,026.4 MB/s**（PivCo 为 23,577.3 MB/s，快 1.27×）。\n"
    "- **`uniform`（raw fallback）**：online 编码加速 **1.88×–5.34×**，reuse 编码因移除旧逐块异常回退路径加速 **15.26×–30.96×**（8 MiB 4T reuse 达 **20,440.3–22,249.7 MB/s**，高于 PivCo 的 15,689.4–15,903.8 MB/s）；解码为纯 `memcpy` 内存带宽受限路径（1 MiB 约 78.4–82.5 GB/s，8 MiB 约 45.2–67.4 GB/s，波动属正常系统内存带宽抖动）。\n"
    f"- **与 PivCo FP8 的综合 tradeoff 刷新**：深度 NEON 优化后，FP8 领域不再出现「AdaCode 既慢又压得少」的局面，而是形成清晰分工——**FP8 AdaCode 在所有可压缩分布与全部线程/模式下编解码吞吐全面领先**（尤其 4T 编码领先 PivCo 6×–15×），**PivCo FP8 则在压缩率上保持显著优势**（`gaussian` 8 MiB：E4M3FN 高 **+{e4_g8_delta_pp:.2f} 百分点**、E5M2 高 **+{e5_g8_delta_pp:.2f} 百分点**；`zero_heavy` 8 MiB：E4M3FN 高 **+6.97 百分点**、E5M2 高 **+7.68 百分点**）。\n"
    "- **非优化路径非回归**：BF16 AdaCode（72 组）、BF16 PivCo（72 组）与 FP8 PivCo（144 组）全部 288 组 `comp_bytes` 0 偏差，编码/解码相对基线中位吞吐比均为 `0.996×–1.003×`，无回归。\n\n"
    "### 4.7 Apple M5 ARM64-NEON 关键现象与机制说明\n\n"
    f"1. **`pivco_fp8` reuse 与 online 耗时接近的机制说明**：当先验（prior）未覆盖全部 16（E4M3FN）或 32（E5M2）个指数 bin 时（`gaussian`、`zero_heavy` 均属此类），`pivco_fp8` 在 reuse 路径会先执行一遍 scalar 直方图校验以确认无未见符号，避免静默损坏编码流，因此 `pivco_fp8` reuse 与 online 编码耗时接近（如 1 MiB `gaussian` E5M2 1T online {e5_g1_piv_on1['enc_mb_s']:.2f} MB/s vs reuse {e5_g1_piv_re1['enc_mb_s']:.2f} MB/s）。反之，在 `uniform` 分布下先验覆盖了全部指数 bin（`all_symbols_covered=true`），`pivco_fp8` reuse 跳过直方图并直接触发快速路径，4T 编码吞吐跃升至 {u_e4_piv_re4['enc_mb_s']:,.1f}–{u_e5_piv_re4['enc_mb_s']:,.1f} MB/s（1 MiB）。\n"
    f"2. **FP8 AdaCode 深度 ARM64-NEON 优化的机制与效果**：在 `{head_short}` 基线中，E4M3FN 因仅有 4-bit 指数（16 bin），`nbits=2` 在高异常率合成分布下导致 NEON 异常检测几乎每 16 字节必命中，回退到带分支的标量异常循环且每块存在 `std::vector` 堆分配，使 E4M3FN 1T 编/解码仅 414.5 / 582.9 MB/s。本次深度优化在 `adacode_fp8.cpp`、`fp8_bitops.hpp` 与 `worker_pool.hpp` 中实现了融合 NEON 块编解码（`encode_block_fused_neon` / `decode_block_fused_neon`）、基于 256 项预计算表的无分支异常压缩/展开（`kCompactTable` / `kExpandTable` + `neon_exc_masks32`）、全向量化 1/2/3-bit 码字打包解包、并行指数直方图（`compute_exponent_histogram_parallel`）以及线程池 scratch 复用与零拷贝直写，在保持 144/144 组压后字节 100% 不变的前提下，将 8 MiB `gaussian` 4T 编码推升至 E4M3FN {e4_g8_ada_on4['enc_mb_s']:,.1f} MB/s（reuse {e4_g8_ada_re4['enc_mb_s']:,.1f} MB/s）、E5M2 {e5_g8_ada_on4['enc_mb_s']:,.1f} MB/s（reuse {e5_g8_ada_re4['enc_mb_s']:,.1f} MB/s），4T 解码推升至 E4M3FN {e4_g8_ada_on4['dec_mb_s']:,.1f} MB/s、E5M2 {e5_g8_ada_on4['dec_mb_s']:,.1f} MB/s。\n"
    "3. **BF16 与 FP8 的吞吐/压缩率 tradeoff**：\n"
    f"   - **BF16（`gaussian` 1 MiB / 8 MiB）**：与 x86-AVX2 归档 A 的趋势一致——PivCo 压缩率高约 +3.85–3.91 个百分点（33.72% vs 29.81%），4T 解码更快（1 MiB {bf_g1_piv_on4['dec_mb_s']:,.0f} vs {bf_g1_ada_on4['dec_mb_s']:,.0f} MB/s；8 MiB {bf_g8_piv_on4['dec_mb_s']:,.0f} vs {bf_g8_ada_on4['dec_mb_s']:,.0f} MB/s），但 1T 与 4T 编码仍慢于 AdaCode（reuse 下 AdaCode 4T 编码可达 {bf_g1_ada_re4['enc_mb_s']:,.0f}–{bf_g8_ada_re4['enc_mb_s']:,.0f} MB/s）。\n"
    f"   - **FP8 E4M3FN / E5M2（`gaussian` 8 MiB）**：PivCo 压缩率分别高 +{e4_g8_delta_pp:.2f} 与 +{e5_g8_delta_pp:.2f} 个百分点；深度 NEON 优化后，AdaCode 在 1T/4T、online/reuse 的编码与解码吞吐上均全面领先 PivCo（详见 4.6 节）。\n"
    "   - **`zero_heavy` 双峰分布（1 MiB）**：PivCo 在 BF16（33.91% vs 13.55%，+20.36 百分点）、E4M3FN（19.47% vs 12.50%，+6.97 百分点）、E5M2（30.42% vs 22.74%，+7.68 百分点）上压缩率优势进一步扩大，因 Huffman 可同时给零值峰与主分布峰分配短码字，而单窗口 contiguous 难以兼顾。\n"
    f"   - **小张量（8 KiB / 64 KiB）4T 退化**：在 8 KiB 下，BF16 AdaCode 4T 线程调度开销远大于计算时间（4T 编码 {bf_8k_ada_on4['enc_mb_s']:.1f} MB/s），PivCo 因小块自动串行化保持 {bf_8k_piv_on4['enc_mb_s']:,.1f} MB/s；4T 并行增益主要在 `≥ 256 KiB`（解码）与 `≥ 1 MiB`（编码）体现。\n"
    f"   - **`uniform` raw fallback 验证**：全部 3 种 dtype × 2 种 codec 在所有 6 档尺寸上均正确触发 raw fallback（压后 = 压前 + 20 B 头，1 MiB 压缩率 `-0.0019%`，8 MiB `-0.0002%`），解码吞吐接近内存拷贝带宽（1 MiB 约 {min(u1_decs)/1000:.1f}–{max(u1_decs)/1000:.1f} GB/s）。\n\n"
    "---\n\n"
    "## 5. 产物索引与复算核验摘要\n\n"
    "| 实验组 | 配置说明 | 原始产物路径 | 核验状态 |\n"
    "|---|---|---|---|\n"
    "| 归档 A：x86-AVX2 真实 BF16 | Ryzen 7 9800X3D，7,824 张量，原始档案未改动 | `benchmarks/pivco_mt_opt_full_avx2/` | 7,824/7,824 bit-exact，1T/4T 一致，failed=0 |\n"
    "| 归档 B：Kunpeng-920 真实 FP8 | 内网 `act_dump_fp8` Python 参考实现，原始档案未改动 | `docs/reports/fp8_adacode_intranet_results.md` | 256/256 roundtrip PASS，errors=0，字节数复算一致 |\n"
    f"| 新增 C：Apple M5 ARM64-NEON | 合成 3 分布 × 6 尺寸，432 行全矩阵 + 144 组 FP8 AdaCode 优化前后对比（`fp8_adacode_opt_before_after.csv`） | `benchmarks/neon_bf16_fp8_compare/` | 432/432 failed=0，公式最大偏差 `{verif['max_compression_rate_abs_diff_pct']}` pp，相对 `{head_short}` 432/432 字节 0 偏差，ISA 全一致 |\n"
]

REPORT_PATH.write_text("".join(report_parts), encoding="utf-8")
print("Wrote:", NEON_DIR / "RECORD_NOTE.md", "and", REPORT_PATH)

allowed_prohibition = ("严禁", "禁止", "死限制")
forbidden_patterns = [
    ("legacy term 压缩比", re.compile(r"压缩比")),
    ("table header | CR |", re.compile(r"\|\s*CR\s*\|")),
    ("qualified legacy CR label", re.compile(r"\b(AdaCode|Top-K|Contig|Contig/ZA|Zero-Aware|Effective|Step-0|0\.6B|1\.7B)\s+CR\b")),
    ("CR_eff identifier", re.compile(r"\bCR_\{?eff")),
    ("inline CR assignment", re.compile(r"\bCR\s*[=：:]")),
    ("bold CR value", re.compile(r"\bCR\s*\*\*")),
    ("backtick CR multiplier", re.compile(r"\bCR\s*`[0-9]")),
    ("legacy DRAM traffic formula", re.compile(r"\b[45]\s*\+\s*[23]/r\b|\b2/r\b")),
    ("forbidden term 实验臂", re.compile(r"实验臂")),
]

for target in [REPORT_PATH, NEON_DIR / "RECORD_NOTE.md"]:
    text = target.read_text(encoding="utf-8")
    violations = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if any(m in line for m in allowed_prohibition):
            continue
        for label, pat in forbidden_patterns:
            if pat.search(line):
                violations.append(f"{target.name}:{lineno} [{label}]: {line.strip()}")
    assert len(violations) == 0, f"Rule violations in {target}:\n" + "\n".join(violations)

lines_all = REPORT_PATH.read_text(encoding="utf-8").splitlines()
all_tables = []
for i in range(len(lines_all) - 1):
    if lines_all[i].strip().startswith("|") and lines_all[i+1].strip().startswith("|---"):
        all_tables.append((i + 1, lines_all[i].strip()))
bad_tables = [(ln, hdr) for ln, hdr in all_tables if ("实验组" not in hdr or "配置说明" not in hdr)]

print("Total tables in report:", len(all_tables))
print("Bad tables:", bad_tables)
assert len(bad_tables) == 0
print("ALL REPORT CHECKS PASSED!")

