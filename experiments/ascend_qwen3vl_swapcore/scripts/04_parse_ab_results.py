#!/usr/bin/env python3
"""Parse single-rank or multi-rank Ascend SwapCore + AdaCode A/B results.

Accepts baseline and compressed inputs as JSON reports (from
``03_run_npu_standalone_bench.py``, ``run_cuda_adacode_offload.py``, or
MindSpeed MM rank telemetry JSONs) or training ``.log`` / ``.jsonl`` files.
Supports comma-separated paths, glob patterns, directories, or multiple tokens.

Outputs a Markdown summary (``--output-md``) and machine-readable JSON report
(``--output-json``) evaluating:
  1. Bit-exactness, NaN/Inf absence, and loss / grad-norm alignment
  2. Compression outcomes (4-way breakdown) and effective CR using
     ``allocated_bytes + metadata_bytes``
  3. Pinned pool peak & step-end retention
  4. Host total peak (per-rank, same-timestamp sum, sum-of-peaks upper bound)
     and independent process RSS delta
  5. First-step vs steady-state step-time overhead
  6. Overall PASS / WARN / FAIL acceptance status
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import glob
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any

BYTES_PER_MIB = float(1024 * 1024)
RANK_FILE_RE = re.compile(r"rank[_-]?(\d+)", re.IGNORECASE)
INT_TOKEN_RE = re.compile(r"(\d+)")

# Regexes for Megatron / MindSpeed MM training logs
ITER_RE = re.compile(r"\b(?:iteration|iter|step)\s*[:=]?\s*(\d+)(?:\s*/\s*\d+)?", re.IGNORECASE)
LOSS_RE = re.compile(r"\b(?:lm\s+loss|total\s+loss|loss)\s*[:=]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)", re.IGNORECASE)
GRAD_NORM_RE = re.compile(r"\b(?:grad[\s_]+norm)\s*[:=]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)", re.IGNORECASE)
STEP_TIME_MS_RE = re.compile(
    r"(?:elapsed time per iteration \(ms\)|step_time_ms|iter_time_ms)\s*[:=]\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
STEP_TIME_S_RE = re.compile(
    r"\b(?:step_time_s|iter_time_s)\s*[:=]\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
KV_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)=([^\s,;]+)")
JSON_PREFIX_RE = re.compile(r"(?:SWAPCORE_METRICS|ADACODE_METRICS|RANK_METRICS|METRICS)\s*[:=]?\s*(\{.*\})\s*$")


def _natural_sort_key(path: Path) -> list[Any]:
    parts = INT_TOKEN_RE.split(str(path))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def resolve_input_paths(specs: list[str]) -> list[Path]:
    """Expand file paths, comma-separated lists, globs, and directories."""
    tokens: list[str] = []
    for spec in specs:
        for piece in spec.split(","):
            stripped = piece.strip()
            if stripped:
                tokens.append(stripped)

    resolved: list[Path] = []
    seen: set[Path] = set()
    allowed_suffixes = {".json", ".jsonl", ".log", ".txt"}

    for token in tokens:
        p = Path(token).expanduser()
        if any(ch in token for ch in "*?["):
            matches = sorted((Path(m) for m in glob.glob(token, recursive=True)), key=_natural_sort_key)
            candidates = [m for m in matches if m.is_file()]
            if not candidates:
                raise FileNotFoundError(f"Glob pattern matched no files: {token!r}")
        elif p.is_dir():
            candidates = sorted(
                (child for child in p.iterdir() if child.is_file() and child.suffix.lower() in allowed_suffixes),
                key=_natural_sort_key,
            )
            if not candidates:
                raise FileNotFoundError(f"Directory contains no .json/.jsonl/.log/.txt files: {p}")
        elif p.is_file():
            candidates = [p]
        else:
            raise FileNotFoundError(f"Input path does not exist: {token!r}")

        for item in candidates:
            canon = item.resolve()
            if canon not in seen:
                seen.add(canon)
                resolved.append(item)

    return resolved


def _infer_rank(path: Path, fallback_rank: int) -> int:
    m = RANK_FILE_RE.search(path.name)
    if m:
        return int(m.group(1))
    return fallback_rank


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _extract_nested(data: dict[str, Any], *paths: tuple[str, ...], default: Any = None) -> Any:
    for path in paths:
        cur: Any = data
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return default


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


@dataclass
class RankRecord:
    rank: int
    source_path: str
    bit_exact: bool | None = None
    max_abs_diff: float | None = None
    losses: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    compressed_count: int = 0
    fallback_unsupported: int = 0
    fallback_insufficient_saving: int = 0
    fallback_error: int = 0
    raw_bytes: int = 0
    allocated_bytes: int = 0
    metadata_bytes: int = 0
    raw_fallback_bytes: int = 0
    pinned_peak_bytes: int = 0
    pinned_active_peak_bytes: int = 0
    pinned_step_end_bytes: int = 0
    pinned_active_step_end_bytes: int = 0
    host_total_peak_bytes: int = 0
    native_arena_committed_peak_bytes: int = 0
    rss_start_bytes: int | None = None
    rss_peak_bytes: int | None = None
    rss_end_bytes: int | None = None
    rss_delta_bytes: int | None = None
    first_step_time_s: float | None = None
    steady_step_times_s: list[float] = field(default_factory=list)
    all_step_times_s: list[float] = field(default_factory=list)
    host_timeseries: list[dict[str, Any]] = field(default_factory=list)

    @property
    def effective_stored_bytes(self) -> int:
        return int(self.allocated_bytes + self.metadata_bytes + self.raw_fallback_bytes)

    @property
    def effective_cr(self) -> float:
        stored = self.effective_stored_bytes
        if stored <= 0 or self.raw_bytes <= 0:
            return 1.0
        return float(self.raw_bytes) / float(stored)

    @property
    def effective_compression_rate_pct(self) -> float:
        if self.raw_bytes <= 0:
            return 0.0
        return (1.0 - float(self.effective_stored_bytes) / float(self.raw_bytes)) * 100.0

    @property
    def steady_mean_s(self) -> float | None:
        if self.steady_step_times_s:
            return sum(self.steady_step_times_s) / len(self.steady_step_times_s)
        if len(self.all_step_times_s) > 1:
            tail = self.all_step_times_s[1:]
            return sum(tail) / len(tail)
        if self.all_step_times_s:
            return self.all_step_times_s[0]
        return None


def _select_case_from_bundle(bundle: dict[str, Any], role: str, explicit_case: str | None) -> dict[str, Any]:
    if "suite_b" in bundle and isinstance(bundle["suite_b"], dict):
        cases = bundle["suite_b"].get("cases", [])
    elif "cases" in bundle and isinstance(bundle["cases"], list):
        cases = bundle["cases"]
    else:
        return bundle

    if not cases:
        return bundle

    by_name = {str(c.get("name", c.get("mode", ""))): c for c in cases if isinstance(c, dict)}
    if explicit_case and explicit_case != "auto":
        if explicit_case not in by_name:
            raise ValueError(f"Case {explicit_case!r} not found in cases {sorted(by_name)}")
        selected = dict(by_name[explicit_case])
    else:
        prefs = (
            ("baseline_ondemand", "baseline_slab2g", "raw", "async_raw", "resident")
            if role == "baseline"
            else ("adacode_ondemand", "adacode_slab2g", "adacode_native_arena", "adacode", "async_adacode")
        )
        selected = None
        for key in prefs:
            if key in by_name:
                selected = dict(by_name[key])
                break
        if selected is None:
            for c in cases:
                if role == "baseline" and not c.get("codec_enabled", False):
                    selected = dict(c)
                    break
                if role == "compressed" and c.get("codec_enabled", False):
                    selected = dict(c)
                    break
        if selected is None:
            selected = dict(cases[0] if role == "baseline" else cases[-1])

    if "rank" not in selected and "rank" in bundle:
        selected["rank"] = bundle["rank"]
    return selected


def _populate_record_from_dict(rec: RankRecord, data: dict[str, Any]) -> None:
    if "rank" in data and data["rank"] is not None:
        rec.rank = _safe_int(data["rank"], rec.rank)

    if "bit_exact" in data and data["bit_exact"] is not None:
        bval = bool(data["bit_exact"])
        rec.bit_exact = bval if rec.bit_exact is None else (rec.bit_exact and bval)

    diff = _safe_float(_extract_nested(data, ("max_abs_diff",), ("correctness", "max_abs_diff")))
    if diff is not None:
        rec.max_abs_diff = diff if rec.max_abs_diff is None else max(rec.max_abs_diff, diff)

    losses = _extract_nested(data, ("losses",), ("training", "losses"))
    if isinstance(losses, list):
        for x in losses:
            fx = _safe_float(x)
            if fx is not None:
                rec.losses.append(fx)
    else:
        for key in ("loss_start", "loss_end", "final_loss", "loss"):
            v = _safe_float(_extract_nested(data, (key,), ("training", key)))
            if v is not None:
                rec.losses.append(v)

    grad_norms = _extract_nested(data, ("grad_norms",), ("training", "grad_norms"))
    if isinstance(grad_norms, list):
        for x in grad_norms:
            fx = _safe_float(x)
            if fx is not None:
                rec.grad_norms.append(fx)
    else:
        for key in ("grad_norm_start", "grad_norm_end", "final_grad_norm", "grad_norm"):
            v = _safe_float(_extract_nested(data, (key,), ("training", key)))
            if v is not None:
                rec.grad_norms.append(v)

    # Compression outcomes & bytes
    comp_cnt = _extract_nested(
        data,
        ("compression", "outcomes", "compressed"),
        ("outcomes", "compressed"),
        ("compressed_count",),
        ("offload", "adacode_tensors"),
    )
    if comp_cnt is not None:
        rec.compressed_count = _safe_int(comp_cnt)

    fb_unsup = _extract_nested(
        data,
        ("compression", "outcomes", "fallback_unsupported"),
        ("outcomes", "fallback_unsupported"),
        ("fallback_unsupported",),
    )
    if fb_unsup is not None:
        rec.fallback_unsupported = _safe_int(fb_unsup)

    fb_insuff = _extract_nested(
        data,
        ("compression", "outcomes", "fallback_insufficient_saving"),
        ("outcomes", "fallback_insufficient_saving"),
        ("fallback_insufficient_saving",),
        ("offload", "raw_fallback_tensors"),
    )
    if fb_insuff is not None:
        rec.fallback_insufficient_saving = _safe_int(fb_insuff)

    fb_err = _extract_nested(
        data,
        ("compression", "outcomes", "fallback_error"),
        ("outcomes", "fallback_error"),
        ("fallback_error",),
    )
    if fb_err is not None:
        rec.fallback_error = _safe_int(fb_err)

    raw_candidates = (
        ("compression", "raw_bytes"),
        ("compression", "bytes", "total_raw_bytes"),
        ("compression", "bytes", "compressed_raw_bytes"),
        ("compression", "bytes", "attempted_raw_bytes"),
        ("compression", "bytes", "raw_window_bytes"),
        ("compression", "bytes", "raw_bytes"),
        ("raw_window_bytes_total",),
        ("raw_tensor_bytes_total",),
        ("raw_bytes",),
        ("offload", "raw_bytes"),
    )
    raw_b = None
    for path in raw_candidates:
        val = _extract_nested(data, path)
        if val is not None:
            iv = _safe_int(val)
            if iv > 0:
                raw_b = iv
                break
            if raw_b is None:
                raw_b = iv
    if raw_b is not None:
        rec.raw_bytes = raw_b

    alloc_b = _extract_nested(
        data,
        ("compression", "allocated_bytes"),
        ("compression", "bytes", "allocated_bytes"),
        ("allocated_bytes",),
        ("compressed_allocated_bytes",),
        ("offload", "compressed_bytes"),
    )
    if alloc_b is not None:
        rec.allocated_bytes = _safe_int(alloc_b)

    meta_b = _extract_nested(
        data,
        ("compression", "metadata_bytes"),
        ("compression", "bytes", "metadata_bytes"),
        ("metadata_bytes",),
        ("offload", "header_bytes"),
    )
    if meta_b is not None:
        rec.metadata_bytes = _safe_int(meta_b)

    fb_b = _extract_nested(
        data,
        ("compression", "raw_fallback_bytes"),
        ("compression", "bytes", "raw_fallback_bytes"),
        ("raw_fallback_bytes",),
    )
    if fb_b is not None:
        rec.raw_fallback_bytes = _safe_int(fb_b)

    na_committed = _extract_nested(
        data,
        ("native_arena_committed_peak_bytes",),
        ("compression", "native_arena", "arena_peak_committed_bytes"),
    )
    if na_committed is not None:
        rec.native_arena_committed_peak_bytes = max(
            rec.native_arena_committed_peak_bytes, _safe_int(na_committed)
        )

    # Pinned pool metrics
    p_peak = _extract_nested(
        data,
        ("pinned_peak_bytes",),
        ("pinned_arena", "peak_total_capacity_bytes"),
        ("raw_metrics", "pinned_arena", "peak_total_capacity_bytes"),
        ("offload", "peak_pinned_bytes"),
    )
    if p_peak is not None:
        rec.pinned_peak_bytes = max(rec.pinned_peak_bytes, _safe_int(p_peak))

    p_active_peak = _extract_nested(
        data,
        ("pinned_active_peak_bytes",),
        ("pinned_arena", "peak_active_slot_bytes"),
        ("raw_metrics", "pinned_arena", "peak_active_slot_bytes"),
    )
    if p_active_peak is not None:
        rec.pinned_active_peak_bytes = max(rec.pinned_active_peak_bytes, _safe_int(p_active_peak))

    p_end = _extract_nested(
        data,
        ("pinned_step_end_bytes",),
        ("pinned_step_end_retained_bytes",),
        ("host_total", "step_end_retained_pinned_bytes"),
        ("raw_metrics", "host_total", "step_end_retained_pinned_bytes"),
        ("pinned_arena", "total_capacity_bytes"),
        ("raw_metrics", "pinned_arena", "total_capacity_bytes"),
    )
    if p_end is not None:
        rec.pinned_step_end_bytes = _safe_int(p_end)

    p_active_end = _extract_nested(
        data,
        ("pinned_active_step_end_bytes",),
        ("pinned_arena", "active_slot_bytes"),
        ("raw_metrics", "pinned_arena", "active_slot_bytes"),
    )
    if p_active_end is not None:
        rec.pinned_active_step_end_bytes = _safe_int(p_active_end)

    # Host total peak
    h_peak = _extract_nested(
        data,
        ("host_total_peak_bytes",),
        ("host_total", "peak_bytes"),
        ("raw_metrics", "host_total", "peak_bytes"),
        ("offload", "peak_host_bytes"),
    )
    if h_peak is not None:
        rec.host_total_peak_bytes = max(rec.host_total_peak_bytes, _safe_int(h_peak))

    # Process RSS
    rss_start = _extract_nested(data, ("process_rss", "start_bytes"), ("rss_start_bytes",))
    if rss_start is not None:
        rec.rss_start_bytes = _safe_int(rss_start)
    rss_peak = _extract_nested(data, ("process_rss", "peak_bytes"), ("rss_peak_bytes",), ("process_rss", "hwm_bytes"))
    if rss_peak is not None:
        rec.rss_peak_bytes = max(rec.rss_peak_bytes or 0, _safe_int(rss_peak))
    rss_end = _extract_nested(data, ("process_rss", "end_bytes"), ("rss_end_bytes",), ("process_rss", "rss_bytes"))
    if rss_end is not None:
        rec.rss_end_bytes = _safe_int(rss_end)
    rss_delta = _extract_nested(data, ("process_rss", "delta_peak_bytes"), ("rss_delta_bytes",), ("process_rss_delta_bytes",))
    if rss_delta is not None:
        rec.rss_delta_bytes = _safe_int(rss_delta)

    # Timings
    first_t = _extract_nested(data, ("timing", "first_step_time_s"), ("first_step_time_s",))
    if first_t is not None:
        rec.first_step_time_s = _safe_float(first_t)
    steady_ts = _extract_nested(data, ("timing", "steady_step_times_s"), ("steady_step_times_s",))
    if isinstance(steady_ts, list):
        rec.steady_step_times_s = [float(x) for x in steady_ts if _safe_float(x) is not None]
    all_ts = _extract_nested(data, ("timing", "all_step_times_s"), ("step_times_s",), ("training", "step_times_s"))
    if isinstance(all_ts, list):
        rec.all_step_times_s = [float(x) for x in all_ts if _safe_float(x) is not None]
    if rec.first_step_time_s is None and rec.all_step_times_s:
        rec.first_step_time_s = rec.all_step_times_s[0]
    if not rec.steady_step_times_s:
        steady_mean = _extract_nested(data, ("timing", "steady_step_time_mean_s"), ("steady_step_time_mean_s",), ("training", "step_time_mean_s"))
        if steady_mean is not None and _safe_float(steady_mean) is not None:
            rec.steady_step_times_s = [float(steady_mean)]

    # Host timeseries
    ts = _extract_nested(data, ("host_timeseries",), ("timeseries",), ("step_timeseries",))
    if isinstance(ts, list):
        for pt in ts:
            if not isinstance(pt, dict):
                continue
            hb = _extract_nested(pt, ("host_bytes",), ("host_total_bytes",), ("host_mid_bytes",))
            if hb is None:
                continue
            hb_int = _safe_int(hb)
            entry: dict[str, Any] = {"host_bytes": hb_int}
            if "timestamp_s" in pt and _safe_float(pt["timestamp_s"]) is not None:
                entry["timestamp_s"] = float(pt["timestamp_s"])
            if "step" in pt and pt["step"] is not None:
                entry["step"] = _safe_int(pt["step"])
            rec.host_timeseries.append(entry)
            rec.host_total_peak_bytes = max(rec.host_total_peak_bytes, hb_int)


def parse_rank_file(path: Path, *, role: str, explicit_case: str | None, fallback_rank: int) -> RankRecord:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    rec = RankRecord(rank=_infer_rank(path, fallback_rank), source_path=str(path))

    # Attempt whole-file JSON first
    if text.startswith("{") or text.startswith("["):
        try:
            loaded = json.loads(text)
            if isinstance(loaded, dict):
                selected = _select_case_from_bundle(loaded, role, explicit_case)
                _populate_record_from_dict(rec, selected)
                return rec
            if isinstance(loaded, list):
                for item in loaded:
                    if isinstance(item, dict):
                        _populate_record_from_dict(rec, item)
                return rec
        except json.JSONDecodeError:
            pass

    # Line-by-line log / JSONL parsing
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        # Embedded JSON
        json_blob: str | None = None
        if stripped.startswith("{") and stripped.endswith("}"):
            json_blob = stripped
        else:
            jm = JSON_PREFIX_RE.search(stripped)
            if jm:
                json_blob = jm.group(1)
        if json_blob is not None:
            try:
                obj = json.loads(json_blob)
                if isinstance(obj, dict):
                    _populate_record_from_dict(rec, obj)
                    continue
            except json.JSONDecodeError:
                pass

        # Megatron / MindSpeed MM log metrics
        lm = LOSS_RE.search(stripped)
        if lm:
            val = _safe_float(lm.group(1))
            if val is not None:
                rec.losses.append(val)
        gm = GRAD_NORM_RE.search(stripped)
        if gm:
            val = _safe_float(gm.group(1))
            if val is not None:
                rec.grad_norms.append(val)
        tm_ms = STEP_TIME_MS_RE.search(stripped)
        if tm_ms:
            val = _safe_float(tm_ms.group(1))
            if val is not None:
                rec.all_step_times_s.append(val / 1000.0)
        else:
            tm_s = STEP_TIME_S_RE.search(stripped)
            if tm_s:
                val = _safe_float(tm_s.group(1))
                if val is not None:
                    rec.all_step_times_s.append(val)

        # Key=value telemetry tokens
        kv_pairs = dict(KV_RE.findall(stripped))
        if kv_pairs:
            if "rank" in kv_pairs:
                rec.rank = _safe_int(kv_pairs["rank"], rec.rank)
            if "max_abs_diff" in kv_pairs:
                dv = _safe_float(kv_pairs["max_abs_diff"])
                if dv is not None:
                    rec.max_abs_diff = dv if rec.max_abs_diff is None else max(rec.max_abs_diff, dv)
            if "bit_exact" in kv_pairs:
                bv = kv_pairs["bit_exact"].lower() in ("true", "1", "yes")
                rec.bit_exact = bv if rec.bit_exact is None else (rec.bit_exact and bv)
            for attr, key in (
                ("compressed_count", "compressed"),
                ("fallback_unsupported", "fallback_unsupported"),
                ("fallback_insufficient_saving", "fallback_insufficient_saving"),
                ("fallback_error", "fallback_error"),
                ("raw_bytes", "raw_bytes"),
                ("allocated_bytes", "allocated_bytes"),
                ("metadata_bytes", "metadata_bytes"),
                ("pinned_step_end_bytes", "pinned_step_end_bytes"),
                ("pinned_active_step_end_bytes", "pinned_active_step_end_bytes"),
            ):
                if key in kv_pairs:
                    setattr(rec, attr, _safe_int(kv_pairs[key], getattr(rec, attr)))
            if "pinned_peak_bytes" in kv_pairs:
                rec.pinned_peak_bytes = max(rec.pinned_peak_bytes, _safe_int(kv_pairs["pinned_peak_bytes"]))
            if "host_total_peak_bytes" in kv_pairs:
                rec.host_total_peak_bytes = max(rec.host_total_peak_bytes, _safe_int(kv_pairs["host_total_peak_bytes"]))
            if "rss_bytes" in kv_pairs:
                rv = _safe_int(kv_pairs["rss_bytes"])
                if rec.rss_start_bytes is None:
                    rec.rss_start_bytes = rv
                rec.rss_peak_bytes = max(rec.rss_peak_bytes or 0, rv)
                rec.rss_end_bytes = rv
            if "rss_start_bytes" in kv_pairs:
                rec.rss_start_bytes = _safe_int(kv_pairs["rss_start_bytes"])
            if "rss_peak_bytes" in kv_pairs:
                rec.rss_peak_bytes = max(rec.rss_peak_bytes or 0, _safe_int(kv_pairs["rss_peak_bytes"]))
            if "rss_end_bytes" in kv_pairs:
                rec.rss_end_bytes = _safe_int(kv_pairs["rss_end_bytes"])
            if "host_bytes" in kv_pairs:
                hb = _safe_int(kv_pairs["host_bytes"])
                pt: dict[str, Any] = {"host_bytes": hb}
                if "timestamp_s" in kv_pairs and _safe_float(kv_pairs["timestamp_s"]) is not None:
                    pt["timestamp_s"] = float(kv_pairs["timestamp_s"])
                elif "t_s" in kv_pairs and _safe_float(kv_pairs["t_s"]) is not None:
                    pt["timestamp_s"] = float(kv_pairs["t_s"])
                im = ITER_RE.search(stripped)
                if im:
                    pt["step"] = int(im.group(1))
                rec.host_timeseries.append(pt)
                rec.host_total_peak_bytes = max(rec.host_total_peak_bytes, hb)

    if rec.first_step_time_s is None and rec.all_step_times_s:
        rec.first_step_time_s = rec.all_step_times_s[0]
    if not rec.steady_step_times_s and len(rec.all_step_times_s) > 1:
        rec.steady_step_times_s = list(rec.all_step_times_s[1:])
    elif not rec.steady_step_times_s and rec.all_step_times_s:
        rec.steady_step_times_s = list(rec.all_step_times_s)

    return rec


def _compute_same_timestamp_sum_peak(ranks: list[RankRecord]) -> tuple[int | None, bool]:
    """Compute max simultaneous host sum across ranks from aligned or jittered timeseries."""
    ranks_with_ts = [r for r in ranks if r.host_timeseries]
    if len(ranks_with_ts) != len(ranks) or not ranks_with_ts:
        if len(ranks) == 1:
            return ranks[0].host_total_peak_bytes, False
        return None, False
    if any(r.host_total_peak_bytes > 0 for r in ranks) and not any(
        pt["host_bytes"] > 0 for r in ranks_with_ts for pt in r.host_timeseries
    ):
        if len(ranks) == 1:
            return ranks[0].host_total_peak_bytes, False
        return None, False

    has_ts = all("timestamp_s" in pt for r in ranks_with_ts for pt in r.host_timeseries)
    axis_key = "timestamp_s" if has_ts else ("step" if all("step" in pt for r in ranks_with_ts for pt in r.host_timeseries) else None)
    if axis_key is None:
        return None, False

    # Build sorted timeline per rank with zero-order hold across union of timestamps
    all_points: set[float] = set()
    rank_series: list[list[tuple[float, int]]] = []
    for r in ranks_with_ts:
        pts = sorted(((float(pt[axis_key]), int(pt["host_bytes"])) for pt in r.host_timeseries), key=lambda x: x[0])
        rank_series.append(pts)
        for t, _ in pts:
            all_points.add(t)

    sorted_t = sorted(all_points)
    indices = [0] * len(rank_series)
    current_vals = [0] * len(rank_series)
    max_sum = 0

    for t in sorted_t:
        total_at_t = 0
        for r_idx, series in enumerate(rank_series):
            idx = indices[r_idx]
            while idx < len(series) and series[idx][0] <= t:
                current_vals[r_idx] = series[idx][1]
                idx += 1
            indices[r_idx] = idx
            total_at_t += current_vals[r_idx]
        if total_at_t > max_sum:
            max_sum = total_at_t

    upper_bound = sum(r.host_total_peak_bytes for r in ranks)
    return min(max_sum, upper_bound), True


def summarize_group(ranks: list[RankRecord]) -> dict[str, Any]:
    per_rank_host_peaks = [r.host_total_peak_bytes for r in ranks]
    upper_bound = sum(per_rank_host_peaks)
    same_ts_sum, ts_available = _compute_same_timestamp_sum_peak(ranks)

    rss_deltas: list[int] = []
    rss_peaks: list[int] = []
    rss_end_deltas: list[int] = []
    for r in ranks:
        if r.rss_delta_bytes is not None:
            rss_deltas.append(r.rss_delta_bytes)
        elif r.rss_peak_bytes is not None and r.rss_start_bytes is not None:
            rss_deltas.append(r.rss_peak_bytes - r.rss_start_bytes)
        if r.rss_peak_bytes is not None:
            rss_peaks.append(r.rss_peak_bytes)
        if r.rss_end_bytes is not None and r.rss_start_bytes is not None:
            rss_end_deltas.append(r.rss_end_bytes - r.rss_start_bytes)

    first_steps = [r.first_step_time_s for r in ranks if r.first_step_time_s is not None]
    steady_means = [r.steady_mean_s for r in ranks if r.steady_mean_s is not None]
    all_steady_samples = [t for r in ranks for t in r.steady_step_times_s]

    raw_total = sum(r.raw_bytes for r in ranks)
    alloc_total = sum(r.allocated_bytes for r in ranks)
    meta_total = sum(r.metadata_bytes for r in ranks)
    raw_fallback_total = sum(r.raw_fallback_bytes for r in ranks)
    stored_total = alloc_total + meta_total + raw_fallback_total
    eff_cr = (raw_total / stored_total) if (raw_total > 0 and stored_total > 0) else 1.0
    eff_rate_pct = (1.0 - stored_total / raw_total) * 100.0 if raw_total > 0 else 0.0

    comp_cnt = sum(r.compressed_count for r in ranks)
    fb_unsup = sum(r.fallback_unsupported for r in ranks)
    fb_insuff = sum(r.fallback_insufficient_saving for r in ranks)
    fb_err = sum(r.fallback_error for r in ranks)
    total_outcomes = comp_cnt + fb_unsup + fb_insuff + fb_err

    losses_end = [r.losses[-1] for r in ranks if r.losses]
    grad_norms_end = [r.grad_norms[-1] for r in ranks if r.grad_norms]

    return {
        "num_ranks": len(ranks),
        "ranks": [r.rank for r in ranks],
        "correctness": {
            "bit_exact_values": [r.bit_exact for r in ranks if r.bit_exact is not None],
            "max_abs_diff_values": [r.max_abs_diff for r in ranks if r.max_abs_diff is not None],
            "loss_end_mean": (sum(losses_end) / len(losses_end)) if losses_end else None,
            "grad_norm_end_mean": (sum(grad_norms_end) / len(grad_norms_end)) if grad_norms_end else None,
            "all_losses": [r.losses for r in ranks],
            "all_grad_norms": [r.grad_norms for r in ranks],
        },
        "compression": {
            "outcomes": {
                "compressed": comp_cnt,
                "fallback_unsupported": fb_unsup,
                "fallback_insufficient_saving": fb_insuff,
                "fallback_error": fb_err,
                "total": total_outcomes,
            },
            "raw_bytes": raw_total,
            "allocated_bytes": alloc_total,
            "metadata_bytes": meta_total,
            "raw_fallback_bytes": raw_fallback_total,
            "effective_stored_bytes": stored_total,
            "effective_compression_ratio": eff_cr,
            "effective_compression_rate_pct": eff_rate_pct,
            "fallback_rate": ((fb_unsup + fb_insuff + fb_err) / total_outcomes) if total_outcomes > 0 else 0.0,
        },
        "pinned_pool": {
            "peak_per_rank_bytes": [r.pinned_peak_bytes for r in ranks],
            "peak_sum_bytes": sum(r.pinned_peak_bytes for r in ranks),
            "peak_max_bytes": max((r.pinned_peak_bytes for r in ranks), default=0),
            "active_peak_max_bytes": max((r.pinned_active_peak_bytes for r in ranks), default=0),
            "step_end_retained_sum_bytes": sum(r.pinned_step_end_bytes for r in ranks),
            "step_end_retained_max_bytes": max((r.pinned_step_end_bytes for r in ranks), default=0),
            "active_step_end_sum_bytes": sum(r.pinned_active_step_end_bytes for r in ranks),
        },
        "host_total": {
            "per_rank_peak_bytes": per_rank_host_peaks,
            "per_rank_peak_min_bytes": min(per_rank_host_peaks, default=0),
            "per_rank_peak_median_bytes": int(statistics.median(per_rank_host_peaks)) if per_rank_host_peaks else 0,
            "per_rank_peak_max_bytes": max(per_rank_host_peaks, default=0),
            "same_timestamp_sum_peak_bytes": same_ts_sum,
            "sum_of_peaks_upper_bound_bytes": upper_bound,
            "native_arena_committed_peak_sum_bytes": sum(
                r.native_arena_committed_peak_bytes for r in ranks
            ),
            "timeseries_available": ts_available,
        },
        "process_rss": {
            "peak_sum_bytes": sum(rss_peaks) if rss_peaks else None,
            "peak_max_bytes": max(rss_peaks) if rss_peaks else None,
            "delta_peak_sum_bytes": sum(rss_deltas) if rss_deltas else None,
            "delta_peak_max_bytes": max(rss_deltas) if rss_deltas else None,
            "delta_end_max_bytes": max(rss_end_deltas) if rss_end_deltas else None,
        },
        "timing": {
            "first_step_mean_s": (sum(first_steps) / len(first_steps)) if first_steps else None,
            "steady_step_mean_s": (sum(steady_means) / len(steady_means)) if steady_means else None,
            "steady_step_p50_s": _percentile(all_steady_samples, 50.0) if all_steady_samples else None,
            "steady_step_p95_s": _percentile(all_steady_samples, 95.0) if all_steady_samples else None,
        },
        "per_rank": [
            {
                "rank": r.rank,
                "source_path": r.source_path,
                "bit_exact": r.bit_exact,
                "max_abs_diff": r.max_abs_diff,
                "loss_end": r.losses[-1] if r.losses else None,
                "grad_norm_end": r.grad_norms[-1] if r.grad_norms else None,
                "effective_cr": r.effective_cr,
                "effective_compression_rate_pct": r.effective_compression_rate_pct,
                "pinned_peak_bytes": r.pinned_peak_bytes,
                "pinned_step_end_bytes": r.pinned_step_end_bytes,
                "pinned_active_step_end_bytes": r.pinned_active_step_end_bytes,
                "host_total_peak_bytes": r.host_total_peak_bytes,
                "rss_delta_bytes": r.rss_delta_bytes
                if r.rss_delta_bytes is not None
                else (r.rss_peak_bytes - r.rss_start_bytes if r.rss_peak_bytes is not None and r.rss_start_bytes is not None else None),
                "first_step_time_s": r.first_step_time_s,
                "steady_step_mean_s": r.steady_mean_s,
            }
            for r in ranks
        ],
    }


def evaluate_ab_results(
    baseline_ranks: list[RankRecord],
    compressed_ranks: list[RankRecord],
    *,
    non_deterministic: bool = False,
) -> dict[str, Any]:
    base = summarize_group(baseline_ranks)
    comp = summarize_group(compressed_ranks)
    reasons: list[dict[str, str]] = []

    def _add_reason(gate: str, status: str, msg: str) -> None:
        reasons.append({"gate": gate, "status": status, "message": msg})

    # 1. Correctness gate
    bit_exact_vals = comp["correctness"]["bit_exact_values"]
    max_diffs = comp["correctness"]["max_abs_diff_values"]
    bit_exact_all = all(bit_exact_vals) if bit_exact_vals else None
    max_abs_diff = max(max_diffs) if max_diffs else None

    all_nums = (
        [x for seq in base["correctness"]["all_losses"] for x in seq]
        + [x for seq in comp["correctness"]["all_losses"] for x in seq]
        + [x for seq in base["correctness"]["all_grad_norms"] for x in seq]
        + [x for seq in comp["correctness"]["all_grad_norms"] for x in seq]
    )
    has_nan_or_inf = any(not math.isfinite(x) for x in all_nums)

    base_loss = base["correctness"]["loss_end_mean"]
    comp_loss = comp["correctness"]["loss_end_mean"]
    loss_abs_diff = abs(comp_loss - base_loss) if (base_loss is not None and comp_loss is not None) else None
    loss_rel_diff = (loss_abs_diff / max(1.0, abs(base_loss))) if (loss_abs_diff is not None and base_loss is not None) else None

    base_gn = base["correctness"]["grad_norm_end_mean"]
    comp_gn = comp["correctness"]["grad_norm_end_mean"]
    gn_abs_diff = abs(comp_gn - base_gn) if (base_gn is not None and comp_gn is not None) else None
    gn_rel_diff = (gn_abs_diff / max(1.0, abs(base_gn))) if (gn_abs_diff is not None and base_gn is not None) else None

    correctness_status = "PASS"
    if has_nan_or_inf:
        correctness_status = "FAIL"
        _add_reason("correctness", "FAIL", "Detected NaN or Inf in loss / grad_norm.")
    if bit_exact_all is False or (max_abs_diff is not None and max_abs_diff > 0.0):
        correctness_status = "FAIL"
        _add_reason("correctness", "FAIL", f"Non-bit-exact restoration detected (bit_exact={bit_exact_all}, max_abs_diff={max_abs_diff}).")
    if loss_rel_diff is not None and loss_rel_diff > 1e-2:
        if non_deterministic:
            if correctness_status != "FAIL":
                correctness_status = "WARN"
            _add_reason(
                "correctness",
                "WARN",
                f"Final loss difference {loss_rel_diff:.4%} (>1.0%) in non-deterministic mode; verify numerical fidelity with a deterministic A/B pair.",
            )
        else:
            correctness_status = "FAIL"
            _add_reason("correctness", "FAIL", f"Final loss divergence {loss_rel_diff:.4%} exceeds 1.0% tolerance.")
    elif loss_rel_diff is not None and loss_rel_diff > 1e-4 and correctness_status != "FAIL":
        correctness_status = "WARN"
        _add_reason("correctness", "WARN", f"Minor final loss difference {loss_rel_diff:.4%} (>0.01%, <=1.0%).")
    if gn_rel_diff is not None and gn_rel_diff > 5e-2:
        if non_deterministic:
            if correctness_status != "FAIL":
                correctness_status = "WARN"
            _add_reason(
                "correctness",
                "WARN",
                f"Final grad_norm difference {gn_rel_diff:.4%} (>5.0%) in non-deterministic mode (often amplified in tiny-loss saturation tail); verify fidelity with a deterministic A/B pair.",
            )
        else:
            correctness_status = "FAIL"
            _add_reason("correctness", "FAIL", f"Final grad_norm divergence {gn_rel_diff:.4%} exceeds 5.0% tolerance.")
    elif gn_rel_diff is not None and gn_rel_diff > 1e-3 and correctness_status == "PASS":
        correctness_status = "WARN"
        _add_reason("correctness", "WARN", f"Minor final grad_norm difference {gn_rel_diff:.4%}.")
    if correctness_status == "PASS":
        _add_reason("correctness", "PASS", "Bit-exact / numerical alignment verified.")

    # 2. Compression gate
    c_comp = comp["compression"]
    eff_cr = float(c_comp["effective_compression_ratio"])
    eff_rate_pct = float(c_comp["effective_compression_rate_pct"])
    fb_err = int(c_comp["outcomes"]["fallback_error"])
    comp_cnt = int(c_comp["outcomes"]["compressed"])
    fb_rate = float(c_comp["fallback_rate"])

    compression_status = "PASS"
    if fb_err > 0:
        compression_status = "FAIL"
        _add_reason("compression", "FAIL", f"Codec reported {fb_err} fallback_error events.")
    elif comp_cnt == 0 and c_comp["raw_bytes"] > 0:
        compression_status = "FAIL"
        _add_reason("compression", "FAIL", "Zero tensors were compressed (compressed_count == 0).")
    elif eff_rate_pct <= 0.0 and c_comp["raw_bytes"] > 0:
        compression_status = "FAIL"
        _add_reason(
            "compression",
            "FAIL",
            f"Effective compression rate {eff_rate_pct:.2f}% <= 0.00% (no net saving or expansion).",
        )
    elif eff_rate_pct < (1.0 - 1.0 / 1.15) * 100.0 and c_comp["raw_bytes"] > 0:
        compression_status = "WARN"
        _add_reason(
            "compression",
            "WARN",
            f"Effective compression rate {eff_rate_pct:.2f}% is modest (< 13.04%).",
        )
    if fb_rate > 0.25 and compression_status == "PASS":
        compression_status = "WARN"
        _add_reason("compression", "WARN", f"Fallback rate {fb_rate:.1%} exceeds 25%.")
    if compression_status == "PASS":
        _add_reason("compression", "PASS", f"Effective compression rate={eff_rate_pct:.2f}% with 0 codec errors.")

    # 3. Memory & Pinned Pool Retention gate
    base_host_ub = int(base["host_total"]["sum_of_peaks_upper_bound_bytes"])
    comp_host_ub = int(comp["host_total"]["sum_of_peaks_upper_bound_bytes"])
    host_saved_ub = base_host_ub - comp_host_ub
    host_saved_pct = (host_saved_ub / base_host_ub * 100.0) if base_host_ub > 0 else 0.0

    base_same_ts = base["host_total"]["same_timestamp_sum_peak_bytes"]
    comp_same_ts = comp["host_total"]["same_timestamp_sum_peak_bytes"]
    same_ts_saved_bytes = (
        (base_same_ts - comp_same_ts) if (base_same_ts is not None and comp_same_ts is not None) else None
    )

    comp_active_end = int(comp["pinned_pool"]["active_step_end_sum_bytes"])
    comp_retained_end = int(comp["pinned_pool"]["step_end_retained_sum_bytes"])
    comp_pinned_peak = int(comp["pinned_pool"]["peak_sum_bytes"])

    memory_status = "PASS"
    if comp_active_end > 0:
        memory_status = "FAIL"
        _add_reason("memory", "FAIL", f"Step-end active pinned slot leak: {comp_active_end} bytes still active.")
    elif base_host_ub > 0 and comp_host_ub > base_host_ub * 1.05:
        memory_status = "FAIL"
        _add_reason(
            "memory",
            "FAIL",
            f"Compressed host peak ({comp_host_ub / BYTES_PER_MIB:.1f} MiB) exceeded baseline ({base_host_ub / BYTES_PER_MIB:.1f} MiB) by >5%.",
        )
    elif comp_retained_end > 0 and comp_pinned_peak > 0:
        memory_status = "WARN"
        _add_reason(
            "memory",
            "WARN",
            f"Pinned arena retains {comp_retained_end / BYTES_PER_MIB:.1f} MiB idle slab capacity at step end (2 GiB slab-retention effect); host saving={host_saved_pct:.1f}%.",
        )
    elif base_host_ub > 0 and host_saved_pct < 5.0:
        memory_status = "WARN"
        _add_reason("memory", "WARN", f"Host peak reduction ({host_saved_pct:.1f}%) is below 5.0% target.")
    else:
        _add_reason("memory", "PASS", f"Host peak reduced by {host_saved_pct:.1f}% with 0 step-end pinned retention.")

    # 4. Step-Time Overhead gate (steady state separated from first step)
    base_first = base["timing"]["first_step_mean_s"]
    comp_first = comp["timing"]["first_step_mean_s"]
    first_overhead_pct = (
        ((comp_first / base_first) - 1.0) * 100.0
        if (base_first is not None and comp_first is not None and base_first > 0)
        else None
    )

    base_steady = base["timing"]["steady_step_mean_s"]
    comp_steady = comp["timing"]["steady_step_mean_s"]
    steady_overhead_pct = (
        ((comp_steady / base_steady) - 1.0) * 100.0
        if (base_steady is not None and comp_steady is not None and base_steady > 0)
        else None
    )

    base_p50 = base["timing"]["steady_step_p50_s"]
    comp_p50 = comp["timing"]["steady_step_p50_s"]
    steady_p50_overhead_pct = (
        ((comp_p50 / base_p50) - 1.0) * 100.0
        if (base_p50 is not None and comp_p50 is not None and base_p50 > 0)
        else None
    )

    timing_status = "PASS"
    if steady_overhead_pct is not None:
        if steady_overhead_pct > 50.0:
            timing_status = "FAIL"
            _add_reason("timing", "FAIL", f"Steady-state step overhead {steady_overhead_pct:+.1f}% exceeds 50% limit.")
        elif steady_overhead_pct > 20.0:
            timing_status = "WARN"
            _add_reason("timing", "WARN", f"Steady-state step overhead {steady_overhead_pct:+.1f}% is between 20% and 50%.")
        else:
            _add_reason("timing", "PASS", f"Steady-state step overhead {steady_overhead_pct:+.1f}% within <=20% budget.")
    else:
        _add_reason("timing", "PASS", "Step timings not present; timing gate neutral.")

    statuses = [correctness_status, compression_status, memory_status, timing_status]
    if "FAIL" in statuses:
        overall_status = "FAIL"
    elif "WARN" in statuses:
        overall_status = "WARN"
    else:
        overall_status = "PASS"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "acceptance_status": overall_status,
        "non_deterministic": bool(non_deterministic),
        "gates": {
            "correctness": correctness_status,
            "compression": compression_status,
            "memory": memory_status,
            "timing": timing_status,
        },
        "reasons": reasons,
        "baseline": base,
        "compressed": comp,
        "comparison": {
            "correctness": {
                "bit_exact_all": bit_exact_all,
                "max_abs_diff_max": max_abs_diff,
                "has_nan_or_inf": has_nan_or_inf,
                "loss_end_abs_diff": loss_abs_diff,
                "loss_end_rel_diff": loss_rel_diff,
                "grad_norm_end_abs_diff": gn_abs_diff,
                "grad_norm_end_rel_diff": gn_rel_diff,
            },
            "compression": {
                "outcomes": c_comp["outcomes"],
                "raw_bytes": c_comp["raw_bytes"],
                "allocated_bytes": c_comp["allocated_bytes"],
                "metadata_bytes": c_comp["metadata_bytes"],
                "raw_fallback_bytes": c_comp["raw_fallback_bytes"],
                "effective_stored_bytes": c_comp["effective_stored_bytes"],
                "effective_compression_ratio": eff_cr,
                "effective_compression_rate_pct": eff_rate_pct,
                "fallback_rate": fb_rate,
            },
            "memory": {
                "baseline_pinned_peak_bytes": base["pinned_pool"]["peak_sum_bytes"],
                "compressed_pinned_peak_bytes": comp_pinned_peak,
                "pinned_peak_saved_bytes": int(base["pinned_pool"]["peak_sum_bytes"] - comp_pinned_peak),
                "compressed_pinned_step_end_retained_bytes": comp_retained_end,
                "compressed_pinned_active_step_end_bytes": comp_active_end,
                "baseline_host_sum_of_peaks_bytes": base_host_ub,
                "compressed_host_sum_of_peaks_bytes": comp_host_ub,
                "host_sum_of_peaks_saved_bytes": host_saved_ub,
                "host_sum_of_peaks_saved_pct": host_saved_pct,
                "baseline_host_same_timestamp_sum_bytes": base_same_ts,
                "compressed_host_same_timestamp_sum_bytes": comp_same_ts,
                "host_same_timestamp_saved_bytes": same_ts_saved_bytes,
                "compressed_native_arena_committed_peak_bytes": comp["host_total"]["native_arena_committed_peak_sum_bytes"],
                "baseline_rss_delta_sum_bytes": base["process_rss"]["delta_peak_sum_bytes"],
                "compressed_rss_delta_sum_bytes": comp["process_rss"]["delta_peak_sum_bytes"],
            },
            "timing": {
                "baseline_first_step_mean_s": base_first,
                "compressed_first_step_mean_s": comp_first,
                "first_step_overhead_pct": first_overhead_pct,
                "baseline_steady_step_mean_s": base_steady,
                "compressed_steady_step_mean_s": comp_steady,
                "steady_step_overhead_pct": steady_overhead_pct,
                "baseline_steady_p50_s": base["timing"]["steady_step_p50_s"],
                "baseline_steady_p95_s": base["timing"]["steady_step_p95_s"],
                "compressed_steady_p50_s": comp["timing"]["steady_step_p50_s"],
                "compressed_steady_p95_s": comp["timing"]["steady_step_p95_s"],
                "steady_step_p50_overhead_pct": steady_p50_overhead_pct,
            },
        },
    }


def _fmt_mib(num_bytes: int | float | None) -> str:
    if num_bytes is None:
        return "N/A"
    return f"{float(num_bytes) / BYTES_PER_MIB:.2f} MiB"


def _fmt_ms(seconds: float | None) -> str:
    if seconds is None:
        return "N/A"
    return f"{seconds * 1000.0:.2f} ms"


def _fmt_pct(pct: float | None) -> str:
    if pct is None:
        return "N/A"
    return f"{pct:+.2f}%"


def render_markdown(report: dict[str, Any]) -> str:
    cmp = report["comparison"]
    base = report["baseline"]
    comp = report["compressed"]
    gates = report["gates"]

    lines = [
        f"# Ascend SwapCore + AdaCode A/B Evaluation Report (`{report['acceptance_status']}`)",
        "",
        f"- **Generated (UTC)**: `{report['timestamp_utc']}`",
        f"- **Ranks**: baseline={base['num_ranks']} (`{base['ranks']}`), compressed={comp['num_ranks']} (`{comp['ranks']}`)",
        *(
            ["- **Comparison Mode**: `non-deterministic` (NaN/Inf and `bit_exact=False` remain hard FAIL; end-of-run loss/grad_norm drift downgraded to WARN)"]
            if report.get("non_deterministic")
            else []
        ),
        f"- **Acceptance Gates**: Correctness=`{gates['correctness']}`, Compression=`{gates['compression']}`, Memory=`{gates['memory']}`, Timing=`{gates['timing']}`",
        "",
        "## Gate Decisions",
        "",
    ]
    for r in report["reasons"]:
        lines.append(f"- **[{r['status']}] {r['gate']}**: {r['message']}")

    corr = cmp["correctness"]
    c_comp = cmp["compression"]
    mem = cmp["memory"]
    tim = cmp["timing"]

    lines.extend(
        [
            "",
            "## 1. Correctness & Numerical Alignment",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Bit-exact (all ranks) | `{corr['bit_exact_all']}` |",
            f"| Max abs diff | `{corr['max_abs_diff_max']}` |",
            f"| NaN / Inf detected | `{corr['has_nan_or_inf']}` |",
            f"| Loss end abs / rel diff | `{corr['loss_end_abs_diff']}` / `{corr['loss_end_rel_diff']}` |",
            f"| Grad-norm end abs / rel diff | `{corr['grad_norm_end_abs_diff']}` / `{corr['grad_norm_end_rel_diff']}` |",
            "",
            "## 2. Compression Outcomes & Effective Compression Rate",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Outcomes (`compressed` / `unsup` / `insuff` / `error`) | `{c_comp['outcomes']['compressed']}` / `{c_comp['outcomes']['fallback_unsupported']}` / `{c_comp['outcomes']['fallback_insufficient_saving']}` / `{c_comp['outcomes']['fallback_error']}` |",
            f"| Raw bytes | {_fmt_mib(c_comp['raw_bytes'])} (`{c_comp['raw_bytes']}` B) |",
            f"| Stored (`allocated + metadata`) | {_fmt_mib(c_comp['effective_stored_bytes'])} (`{c_comp['allocated_bytes']}` + `{c_comp['metadata_bytes']}` B) |",
            f"| Effective compression rate ((1 - compressed/raw) × 100%) | **{c_comp['effective_compression_rate_pct']:.2f}%** |",
            f"| Fallback rate | `{c_comp['fallback_rate']:.2%}` |",
            "",
            "## 3. Host Total, Pinned Pool & Process RSS Memory",
            "",
            "> **Metric Contract**: Cross-group memory comparison MUST use **Host peak** (`host_total_peak_bytes`). `pinned_peak_bytes` only reflects DMA staging slab capacity (not compressed DDR storage).",
            "",
            "| Metric | Baseline | AdaCode | Delta / Saving |",
            "|---|---:|---:|---:|",
            f"| Pinned pool peak (sum across ranks) | {_fmt_mib(mem['baseline_pinned_peak_bytes'])} | {_fmt_mib(mem['compressed_pinned_peak_bytes'])} | {_fmt_mib(mem['pinned_peak_saved_bytes'])} |",
            f"| Pinned step-end retained (idle / active) | {_fmt_mib(base['pinned_pool']['step_end_retained_sum_bytes'])} / {_fmt_mib(base['pinned_pool']['active_step_end_sum_bytes'])} | {_fmt_mib(mem['compressed_pinned_step_end_retained_bytes'])} / {_fmt_mib(mem['compressed_pinned_active_step_end_bytes'])} | - |",
            f"| Host peak (sum-of-peaks upper bound) | {_fmt_mib(mem['baseline_host_sum_of_peaks_bytes'])} | {_fmt_mib(mem['compressed_host_sum_of_peaks_bytes'])} | {_fmt_mib(mem['host_sum_of_peaks_saved_bytes'])} ({mem['host_sum_of_peaks_saved_pct']:.2f}% saved) |",
            f"| Host peak (same-timestamp sum) | {_fmt_mib(mem['baseline_host_same_timestamp_sum_bytes'])} | {_fmt_mib(mem['compressed_host_same_timestamp_sum_bytes'])} | {_fmt_mib(mem['host_same_timestamp_saved_bytes'])} |",
            f"| Host per-rank peak (min / median / max) | {_fmt_mib(base['host_total']['per_rank_peak_min_bytes'])} / {_fmt_mib(base['host_total']['per_rank_peak_median_bytes'])} / {_fmt_mib(base['host_total']['per_rank_peak_max_bytes'])} | {_fmt_mib(comp['host_total']['per_rank_peak_min_bytes'])} / {_fmt_mib(comp['host_total']['per_rank_peak_median_bytes'])} / {_fmt_mib(comp['host_total']['per_rank_peak_max_bytes'])} | - |",
            *(
                [
                    f"| Native arena committed peak (sum across ranks, lazy-paged) | - | {_fmt_mib(mem['compressed_native_arena_committed_peak_bytes'])} | - |"
                ]
                if mem.get("compressed_native_arena_committed_peak_bytes", 0) > 0
                else []
            ),
            f"| Process RSS delta sum | {_fmt_mib(mem['baseline_rss_delta_sum_bytes'])} | {_fmt_mib(mem['compressed_rss_delta_sum_bytes'])} | - |",
            "",
            "## 4. First-Step vs Steady-State Step Time",
            "",
            "| Phase | Baseline | AdaCode | Overhead |",
            "|---|---:|---:|---:|",
            f"| First step (cold prior/slab) | {_fmt_ms(tim['baseline_first_step_mean_s'])} | {_fmt_ms(tim['compressed_first_step_mean_s'])} | {_fmt_pct(tim['first_step_overhead_pct'])} |",
            f"| Steady-state step mean | {_fmt_ms(tim['baseline_steady_step_mean_s'])} | {_fmt_ms(tim['compressed_steady_step_mean_s'])} | {_fmt_pct(tim['steady_step_overhead_pct'])} |",
            f"| Steady-state p50 / p95 | {_fmt_ms(tim['baseline_steady_p50_s'])} / {_fmt_ms(tim['baseline_steady_p95_s'])} | {_fmt_ms(tim['compressed_steady_p50_s'])} / {_fmt_ms(tim['compressed_steady_p95_s'])} | {_fmt_pct(tim['steady_step_p50_overhead_pct'])} |",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse single-rank or multi-rank Ascend SwapCore + AdaCode A/B JSON/log results."
    )
    parser.add_argument(
        "--baseline",
        nargs="+",
        required=True,
        help="Baseline JSON/log path(s), comma-separated paths, glob, or directory.",
    )
    parser.add_argument(
        "--compressed",
        nargs="+",
        required=True,
        help="Compressed AdaCode JSON/log path(s), comma-separated paths, glob, or directory.",
    )
    parser.add_argument(
        "--baseline-case",
        default="auto",
        help="Case name to select when passing standalone bench bundles (default: auto).",
    )
    parser.add_argument(
        "--compressed-case",
        default="auto",
        help="Case name to select when passing standalone bench bundles (default: auto).",
    )
    parser.add_argument("--output-md", default="ab_report.md", help="Output Markdown report path.")
    parser.add_argument("--output-json", default="ab_report.json", help="Output JSON report path.")
    parser.add_argument(
        "--non-deterministic",
        action="store_true",
        help="Downgrade end-of-run loss/grad_norm relative drift from FAIL to WARN for non-deterministic production runs (NaN/Inf and bit_exact=False still FAIL).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if acceptance_status is FAIL.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base_paths = resolve_input_paths(args.baseline)
    comp_paths = resolve_input_paths(args.compressed)

    baseline_ranks = [
        parse_rank_file(p, role="baseline", explicit_case=args.baseline_case, fallback_rank=idx)
        for idx, p in enumerate(base_paths)
    ]
    compressed_ranks = [
        parse_rank_file(p, role="compressed", explicit_case=args.compressed_case, fallback_rank=idx)
        for idx, p in enumerate(comp_paths)
    ]

    report = evaluate_ab_results(
        baseline_ranks,
        compressed_ranks,
        non_deterministic=bool(args.non_deterministic),
    )
    md_text = render_markdown(report)

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")

    print(
        f"A/B Acceptance Status: {report['acceptance_status']} "
        f"(gates={report['gates']}, eff_rate={report['comparison']['compression']['effective_compression_rate_pct']:.2f}%)"
    )
    print(f"Wrote Markdown: {out_md}")
    print(f"Wrote JSON:     {out_json}")

    if args.strict and report["acceptance_status"] == "FAIL":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
