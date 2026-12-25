#!/usr/bin/env python3
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/Users/leyang/Projects/actCpuOffload-pivco")
CLI = REPO / "native/build-arm64/codec_bench_cli"
OUT_DIR = REPO / "benchmarks/neon_bf16_fp8_compare"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DISTS = ["gaussian", "zero_heavy", "uniform"]
SIZES = [
    ("8KiB", 8 * 1024),
    ("64KiB", 64 * 1024),
    ("256KiB", 256 * 1024),
    ("1MiB", 1024 * 1024),
    ("4MiB", 4 * 1024 * 1024),
    ("8MiB", 8 * 1024 * 1024),
]
WARMUP = 5
REPEATS = 30

rows = []
commands = []
t0 = time.time()

for dist in DISTS:
    for size_label, size_bytes in SIZES:
        cmd = [
            str(CLI),
            "--dtype", "all",
            "--algo", "all",
            "--mode", "all",
            "--threads", "1,4",
            "--size", str(size_bytes),
            "--dist", dist,
            "--warmup", str(WARMUP),
            "--repeats", str(REPEATS),
            "--format", "json",
        ]
        commands.append(" ".join(cmd))
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(res.stdout)
        for r in data:
            r_full = {
                "dist": dist,
                "size_label": size_label,
                "size_bytes": size_bytes,
                "warmup": WARMUP,
                "repeats": REPEATS,
                "failed": 0 if r["roundtrip_ok"] else 1,
                **r,
            }
            rows.append(r_full)

elapsed = time.time() - t0

# Save raw JSONL
jsonl_path = OUT_DIR / "raw_results.jsonl"
with jsonl_path.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# Save raw CSV
csv_fields = [
    "dist", "size_label", "size_bytes", "dtype", "algo", "mode", "threads",
    "raw_bytes", "comp_bytes", "compression_ratio_pct",
    "enc_median_us", "enc_mb_s", "dec_median_us", "dec_mb_s",
    "roundtrip_ok", "failed",
    "isa_adacode_simd", "isa_e5m2_pack3", "isa_pivco_split_merge", "isa_pivco_prims",
    "warmup", "repeats",
]
csv_path = OUT_DIR / "raw_results.csv"
with csv_path.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=csv_fields)
    w.writeheader()
    w.writerows(rows)

# Build paired comparison summary CSV (AdaCode vs PivCo)
idx = {}
for r in rows:
    key = (r["dist"], r["size_label"], r["size_bytes"], r["dtype"], r["mode"], r["threads"])
    idx.setdefault(key, {})[r["algo"]] = r

summary_rows = []
for (dist, size_label, size_bytes, dtype, mode, threads), pair in idx.items():
    a = pair["adacode"]
    p = pair["pivco"]
    summary_rows.append({
        "dist": dist,
        "size_label": size_label,
        "size_bytes": size_bytes,
        "dtype": dtype,
        "mode": mode,
        "threads": threads,
        "adacode_comp_bytes": a["comp_bytes"],
        "adacode_comp_rate_pct": round((1.0 - a["comp_bytes"] / a["raw_bytes"]) * 100.0, 4),
        "pivco_comp_bytes": p["comp_bytes"],
        "pivco_comp_rate_pct": round((1.0 - p["comp_bytes"] / p["raw_bytes"]) * 100.0, 4),
        "delta_comp_rate_pp": round(((1.0 - p["comp_bytes"] / p["raw_bytes"]) - (1.0 - a["comp_bytes"] / a["raw_bytes"])) * 100.0, 4),
        "adacode_enc_mb_s": a["enc_mb_s"],
        "pivco_enc_mb_s": p["enc_mb_s"],
        "adacode_dec_mb_s": a["dec_mb_s"],
        "pivco_dec_mb_s": p["dec_mb_s"],
        "adacode_enc_us": a["enc_median_us"],
        "pivco_enc_us": p["enc_median_us"],
        "adacode_dec_us": a["dec_median_us"],
        "pivco_dec_us": p["dec_median_us"],
    })

summary_path = OUT_DIR / "summary_by_dist_dtype_size.csv"
with summary_path.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
    w.writeheader()
    w.writerows(summary_rows)

# Independent verification from raw_results.jsonl
reloaded = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
expected_total = len(DISTS) * len(SIZES) * 3 * 2 * 2 * 2
failed_rows = [r for r in reloaded if (not r["roundtrip_ok"]) or r["failed"] != 0]
max_comp_diff = 0.0
comp_mismatches = []
isa_mismatches = []
isa_seen = {
    "isa_adacode_simd": set(),
    "isa_e5m2_pack3": set(),
    "isa_pivco_split_merge": set(),
    "isa_pivco_prims": set(),
}

for i, r in enumerate(reloaded):
    calc_pct = (1.0 - r["comp_bytes"] / r["raw_bytes"]) * 100.0
    diff = abs(r["compression_ratio_pct"] - calc_pct)
    if diff > max_comp_diff:
        max_comp_diff = diff
    if diff > 1e-4:
        comp_mismatches.append((i, r["dist"], r["size_label"], r["dtype"], r["algo"], r["compression_ratio_pct"], calc_pct, diff))
    for k in isa_seen:
        isa_seen[k].add(r[k])
    if r["isa_adacode_simd"] != "ARM64-NEON":
        isa_mismatches.append((i, "isa_adacode_simd", r["isa_adacode_simd"]))
    if r["isa_pivco_split_merge"] != "ARM64-NEON":
        isa_mismatches.append((i, "isa_pivco_split_merge", r["isa_pivco_split_merge"]))
    if r["isa_pivco_prims"] != "neon (histogram=scalar)":
        isa_mismatches.append((i, "isa_pivco_prims", r["isa_pivco_prims"]))
    expected_pack3 = "ARM64-NEON (vqtbl2q_u8/vqtbl1q_u8)" if r["dtype"] == "e5m2" else "n/a"
    if r["isa_e5m2_pack3"] != expected_pack3:
        isa_mismatches.append((i, "isa_e5m2_pack3", r["dtype"], r["isa_e5m2_pack3"]))

verif = {
    "total_rows": len(reloaded),
    "expected_rows": expected_total,
    "rows_match": len(reloaded) == expected_total,
    "failed_count": len(failed_rows),
    "max_compression_rate_abs_diff_pct": round(max_comp_diff, 8),
    "compression_mismatches": comp_mismatches,
    "isa_mismatches": isa_mismatches,
    "isa_values_seen": {k: sorted(v) for k, v in isa_seen.items()},
    "elapsed_seconds": round(elapsed, 2),
    "commands": commands,
    "all_checks_passed": (
        len(reloaded) == expected_total
        and len(failed_rows) == 0
        and len(comp_mismatches) == 0
        and len(isa_mismatches) == 0
    ),
}
(OUT_DIR / "verification_summary.json").write_text(
    json.dumps(verif, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
print(json.dumps({k: v for k, v in verif.items() if k != "commands"}, indent=2, ensure_ascii=False))
if not verif["all_checks_passed"]:
    sys.exit(1)
