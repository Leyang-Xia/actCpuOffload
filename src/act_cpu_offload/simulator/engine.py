"""Discrete-event simulation engine modeling CPU codec contention, deadlines, and pools."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Sequence

from ..memory.pool import build_pool
from ..memory.predictor import QuantilePredictor
from ..traces.schema import ActivationRecord, LifecycleTrace
from .config import PlatformConfig, PolicyConfig, SimulationMetrics


def compute_compression_score(
    raw_bytes: int,
    compressed_bytes: int,
    lifetime_ms: float,
    enc_ms: float,
    dec_ms: float,
) -> float:
    """Heuristic priority score: ((D_i - C_i) * Lifetime_i) / (T_enc + T_dec)."""
    saved = max(0, raw_bytes - compressed_bytes)
    codec_cost = enc_ms + dec_ms
    if saved <= 0 or lifetime_ms <= 0.0 or codec_cost <= 0.0:
        return 0.0
    return (saved * lifetime_ms) / codec_cost


@dataclass
class _TensorState:
    rec: ActivationRecord
    stored_compressed: bool = False
    stored_bytes: int = 0
    in_staging: bool = False
    in_pool: bool = False
    staging_bytes: int = 0
    enc_ms: float = 0.0
    dec_ms: float = 0.0
    h2d_ms: float = 0.0
    score: float = 0.0
    ready_ms: float = 0.0
    encoded_done: bool = False


def _gbps_to_ms(nbytes: int, gbps: float) -> float:
    if nbytes <= 0 or gbps <= 0.0:
        return 0.0
    # 1 GB/s = 1e9 B/s = 1e6 B/ms
    return nbytes / (gbps * 1e6)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def simulate_trace(
    trace: LifecycleTrace,
    platform: PlatformConfig,
    policy: PolicyConfig,
    *,
    baseline_peak_dram_bytes: int | None = None,
    baseline_dram_traffic_bytes: int | None = None,
    baseline_makespan_ms: float | None = None,
) -> SimulationMetrics:
    """Run an event-driven simulation of activation offload, compression, prefetch, and decode."""
    valid_modes = {
        "raw_offload",
        "fixed_pool_compress",
        "always_compress_fifo",
        "always_compress_decode_prio",
        "score_deadline_aware",
    }
    if policy.mode not in valid_modes:
        raise ValueError(f"Unsupported policy mode {policy.mode!r}")

    records = sorted(trace.records, key=lambda r: (r.t_offload_ms, r.tensor_id))
    if not records:
        return SimulationMetrics(
            policy_name=policy.name,
            peak_dram_bytes=0,
            peak_pool_bytes=0,
            peak_staging_bytes=0,
            peak_dram_reduction_pct=0.0,
            dram_traffic_bytes=0,
            traffic_amplification=1.0,
            compressed_tensors=0,
            raw_fallback_tensors=0,
            deadline_miss_count=0,
            deadline_miss_rate=0.0,
            p99_deadline_miss_ms=0.0,
            total_backward_stall_ms=0.0,
            makespan_ms=0.0,
            throughput_loss_pct=0.0,
        )

    pool = build_pool(policy.pool_type, metadata_ratio=platform.pool_metadata_ratio)
    predictor = QuantilePredictor(window_size=16, quantile=0.99, safety_margin=0.02)

    # Bandwidth contention scaling when total offload/reload traffic challenges DRAM channels.
    total_raw_bytes = sum(r.raw_bytes for r in records)
    span_ms = max(1.0, max(r.t_free_ms for r in records) - min(r.t_offload_ms for r in records))
    avg_offload_gbps = (total_raw_bytes / 1e6) / span_ms
    est_traffic_factor = 2.0 if policy.mode == "raw_offload" else 5.4
    bw_pressure = (avg_offload_gbps * est_traffic_factor) / max(1.0, platform.dram_bw_gbps)
    bw_slowdown = max(1.0, bw_pressure)

    eff_enc_gbps = platform.enc_gbps_per_core / bw_slowdown
    eff_dec_gbps = platform.dec_gbps_per_core / bw_slowdown

    states: dict[str, _TensorState] = {}
    for rec in records:
        enc_ms = _gbps_to_ms(rec.raw_bytes, eff_enc_gbps)
        dec_ms = _gbps_to_ms(rec.raw_bytes, eff_dec_gbps)
        h2d_ms = _gbps_to_ms(rec.raw_bytes, platform.pcie_h2d_gbps)
        score = compute_compression_score(rec.raw_bytes, rec.compressed_bytes, rec.lifetime_ms, enc_ms, dec_ms)
        states[rec.tensor_id] = _TensorState(
            rec=rec,
            enc_ms=enc_ms,
            dec_ms=dec_ms,
            h2d_ms=h2d_ms,
            score=score,
        )

    # Discrete event heap: (time_ms, seq, event_type, tensor_id)
    events: list[tuple[float, int, str, str]] = []
    seq = 0

    def push_event(t_ms: float, etype: str, tid: str) -> None:
        nonlocal seq
        heapq.heappush(events, (t_ms, seq, etype, tid))
        seq += 1

    d2h_cursor_ms = 0.0
    for rec in records:
        d2h_dur = _gbps_to_ms(rec.raw_bytes, platform.pcie_d2h_gbps)
        start_d2h = max(rec.t_offload_ms, d2h_cursor_ms)
        d2h_done = start_d2h + d2h_dur
        d2h_cursor_ms = d2h_done
        push_event(d2h_done, "d2h_done", rec.tensor_id)

        # Schedule prefetch trigger so H2D/decode aims to complete before t_need_ms.
        st = states[rec.tensor_id]
        lead = policy.prefetch_lead_ms + st.h2d_ms + (0.0 if policy.mode == "raw_offload" else st.dec_ms)
        t_prefetch = max(d2h_done, rec.t_need_ms - lead)
        push_event(t_prefetch, "prefetch", rec.tensor_id)

    # CPU worker queues:
    # decode_q: (priority_key, seq, tid)
    # encode_q: (priority_key, seq, tid)
    decode_q: list[tuple[float, int, str]] = []
    encode_q: list[tuple[float, int, str]] = []
    q_seq = 0
    busy_cores = 0

    current_staging_bytes = 0
    peak_staging_bytes = 0
    peak_dram_bytes = 0
    dram_traffic_bytes = 0
    compressed_tensors = 0
    raw_fallback_tensors = 0

    deadline_misses_ms: list[float] = []
    stall_intervals: list[tuple[float, float]] = []
    deadline_miss_count = 0
    total_stall_ms = 0.0
    max_finish_ms = 0.0

    def update_dram_peaks() -> None:
        nonlocal peak_dram_bytes, peak_staging_bytes
        peak_staging_bytes = max(peak_staging_bytes, current_staging_bytes)
        total_now = pool.stats().current_committed_bytes + current_staging_bytes
        peak_dram_bytes = max(peak_dram_bytes, total_now)

    def admit_as_raw(st: _TensorState) -> None:
        nonlocal raw_fallback_tensors, dram_traffic_bytes
        rec = st.rec
        st.stored_compressed = False
        st.stored_bytes = rec.raw_bytes
        st.encoded_done = True
        raw_fallback_tensors += 1
        dram_traffic_bytes += 2 * rec.raw_bytes
        pool.allocate(rec.tensor_id, rec.raw_bytes, rec.raw_bytes, predicted_bytes=rec.raw_bytes)
        st.in_pool = True

    def try_dispatch(now_ms: float) -> None:
        nonlocal busy_cores
        while busy_cores < platform.cpu_cores and (decode_q or encode_q):
            # Drop stale encode entries already cancelled by early prefetch.
            while encode_q:
                _, _, cand_tid = encode_q[0]
                cand_st = states[cand_tid]
                if cand_st.encoded_done or not cand_st.in_staging:
                    heapq.heappop(encode_q)
                else:
                    break
            if not decode_q and not encode_q:
                break

            if policy.mode == "always_compress_fifo":
                # Strict FIFO between queued encode and decode tasks.
                take_decode = False
                if decode_q and encode_q:
                    take_decode = decode_q[0][0] <= encode_q[0][0]
                elif decode_q:
                    take_decode = True
                if take_decode:
                    _, _, tid = heapq.heappop(decode_q)
                    st = states[tid]
                    busy_cores += 1
                    push_event(now_ms + st.dec_ms, "dec_done", tid)
                else:
                    _, _, tid = heapq.heappop(encode_q)
                    st = states[tid]
                    busy_cores += 1
                    push_event(now_ms + st.enc_ms, "enc_done", tid)
            else:
                # Decode-over-Encode strict priority (EDF for decode, score/FIFO for encode).
                if decode_q:
                    _, _, tid = heapq.heappop(decode_q)
                    st = states[tid]
                    busy_cores += 1
                    push_event(now_ms + st.dec_ms, "dec_done", tid)
                else:
                    _, _, tid = heapq.heappop(encode_q)
                    st = states[tid]
                    busy_cores += 1
                    push_event(now_ms + st.enc_ms, "enc_done", tid)

    def should_compress_on_admit(st: _TensorState, now_ms: float) -> bool:
        nonlocal current_staging_bytes
        rec = st.rec
        if policy.mode == "raw_offload":
            return False
        if rec.compression_ratio < 1.01:
            return False
        if policy.mode in {"fixed_pool_compress", "always_compress_fifo", "always_compress_decode_prio"}:
            return True

        # score_deadline_aware checks CR, lifetime ratio, score, staging headroom & queue backlog.
        if rec.compression_ratio < policy.min_cr:
            return False
        codec_time = st.enc_ms + st.dec_ms
        if rec.lifetime_ms < policy.min_lifetime_ratio * codec_time:
            return False
        if st.score < policy.score_threshold:
            return False
        if policy.enable_dynamic_raw_fallback:
            if current_staging_bytes + rec.raw_bytes > platform.staging_budget_bytes:
                return False
            est_queue_wait = (len(encode_q) * st.enc_ms) / max(1, platform.cpu_cores)
            if now_ms + est_queue_wait + codec_time + st.h2d_ms > rec.t_need_ms:
                return False
        return True

    h2d_cursor_ms = 0.0

    while events:
        now_ms, _, etype, tid = heapq.heappop(events)
        st = states[tid]
        rec = st.rec

        if etype == "d2h_done":
            if should_compress_on_admit(st, now_ms):
                st.in_staging = True
                st.staging_bytes = rec.raw_bytes
                current_staging_bytes += rec.raw_bytes
                q_seq += 1
                if policy.mode == "score_deadline_aware":
                    # Max-score priority via negative score.
                    heapq.heappush(encode_q, (-st.score, q_seq, tid))
                else:
                    heapq.heappush(encode_q, (now_ms, q_seq, tid))
                try_dispatch(now_ms)
            else:
                admit_as_raw(st)
            update_dram_peaks()

        elif etype == "enc_done":
            busy_cores -= 1
            if st.in_staging:
                current_staging_bytes -= st.staging_bytes
                st.in_staging = False
                st.staging_bytes = 0
                st.encoded_done = True
                st.stored_compressed = True
                st.stored_bytes = rec.compressed_bytes
                compressed_tensors += 1
                dram_traffic_bytes += 4 * rec.raw_bytes + 2 * rec.compressed_bytes

                pred = predictor.predict(rec.partition_key, rec.raw_bytes)
                predictor.observe(rec.partition_key, rec.compressed_bytes, predicted_bytes=pred)
                # Staging-to-arena commit knows exact post-encode size rec.compressed_bytes.
                pool.allocate(rec.tensor_id, rec.raw_bytes, rec.compressed_bytes, predicted_bytes=rec.compressed_bytes)
                st.in_pool = True
            update_dram_peaks()
            try_dispatch(now_ms)

        elif etype == "prefetch":
            if st.in_staging and not st.encoded_done:
                # Prefetch arrived before encoding started/finished -> cancel pending compress and use raw directly.
                current_staging_bytes -= st.staging_bytes
                st.in_staging = False
                st.staging_bytes = 0
                admit_as_raw(st)
                update_dram_peaks()

            if st.stored_compressed:
                q_seq += 1
                prio = now_ms if policy.mode == "always_compress_fifo" else rec.t_need_ms
                heapq.heappush(decode_q, (prio, q_seq, tid))
                try_dispatch(now_ms)
            else:
                h2d_start = max(now_ms, h2d_cursor_ms)
                h2d_done = h2d_start + st.h2d_ms
                h2d_cursor_ms = h2d_done
                push_event(h2d_done, "h2d_done", tid)

        elif etype == "dec_done":
            busy_cores -= 1
            h2d_start = max(now_ms, h2d_cursor_ms)
            h2d_done = h2d_start + st.h2d_ms
            h2d_cursor_ms = h2d_done
            push_event(h2d_done, "h2d_done", tid)
            try_dispatch(now_ms)

        elif etype == "h2d_done":
            st.ready_ms = now_ms
            miss = max(0.0, now_ms - rec.t_need_ms)
            deadline_misses_ms.append(miss)
            if miss > 1e-6:
                deadline_miss_count += 1
                total_stall_ms += miss
                stall_intervals.append((rec.t_need_ms, now_ms))
            free_time = max(now_ms, rec.t_free_ms + miss)
            push_event(free_time, "free", tid)

        elif etype == "free":
            if st.in_pool:
                pool.free(rec.tensor_id)
                st.in_pool = False
            max_finish_ms = max(max_finish_ms, now_ms)

    # Merge overlapping stall intervals to estimate non-overlapped backward wall-time stall.
    merged_stall_ms = 0.0
    if stall_intervals:
        stall_intervals.sort()
        cur_s, cur_e = stall_intervals[0]
        for s_t, e_t in stall_intervals[1:]:
            if s_t <= cur_e:
                cur_e = max(cur_e, e_t)
            else:
                merged_stall_ms += cur_e - cur_s
                cur_s, cur_e = s_t, e_t
        merged_stall_ms += cur_e - cur_s

    effective_makespan = max(max_finish_ms, (baseline_makespan_ms or max_finish_ms) + merged_stall_ms)

    pstats = pool.stats()
    base_dram = baseline_peak_dram_bytes if baseline_peak_dram_bytes else peak_dram_bytes
    base_traffic = baseline_dram_traffic_bytes if baseline_dram_traffic_bytes else max(1, dram_traffic_bytes)
    base_makespan = baseline_makespan_ms if baseline_makespan_ms else max(1.0, effective_makespan)

    peak_red_pct = ((base_dram - peak_dram_bytes) / base_dram * 100.0) if base_dram > 0 else 0.0
    traffic_amp = dram_traffic_bytes / base_traffic if base_traffic > 0 else 1.0
    tp_loss_pct = ((effective_makespan - base_makespan) / base_makespan * 100.0) if base_makespan > 0 else 0.0

    return SimulationMetrics(
        policy_name=policy.name,
        peak_dram_bytes=peak_dram_bytes,
        peak_pool_bytes=pstats.peak_committed_bytes,
        peak_staging_bytes=peak_staging_bytes,
        peak_dram_reduction_pct=peak_red_pct,
        dram_traffic_bytes=dram_traffic_bytes,
        traffic_amplification=traffic_amp,
        compressed_tensors=compressed_tensors,
        raw_fallback_tensors=raw_fallback_tensors,
        deadline_miss_count=deadline_miss_count,
        deadline_miss_rate=deadline_miss_count / len(records),
        p99_deadline_miss_ms=_percentile(deadline_misses_ms, 0.99),
        total_backward_stall_ms=total_stall_ms,
        makespan_ms=effective_makespan,
        throughput_loss_pct=tp_loss_pct,
    )


def run_policy_sweep(
    trace: LifecycleTrace,
    platform: PlatformConfig,
    policies: Sequence[PolicyConfig] | None = None,
) -> list[SimulationMetrics]:
    """Evaluate default or custom scheduling/pool policies against the raw_offload baseline."""
    if policies is None:
        policies = [
            PolicyConfig(name="raw_offload", mode="raw_offload", pool_type="fixed"),
            PolicyConfig(name="fixed_pool_compress", mode="fixed_pool_compress", pool_type="fixed"),
            PolicyConfig(name="always_compress_fifo", mode="always_compress_fifo", pool_type="arena"),
            PolicyConfig(name="always_compress_decode_prio", mode="always_compress_decode_prio", pool_type="arena"),
            PolicyConfig(name="score_deadline_aware", mode="score_deadline_aware", pool_type="arena"),
        ]

    results: list[SimulationMetrics] = []
    baseline: SimulationMetrics | None = None
    for pol in policies:
        if baseline is None:
            res = simulate_trace(trace, platform, pol)
            baseline = res
        else:
            res = simulate_trace(
                trace,
                platform,
                pol,
                baseline_peak_dram_bytes=baseline.peak_dram_bytes,
                baseline_dram_traffic_bytes=baseline.dram_traffic_bytes,
                baseline_makespan_ms=baseline.makespan_ms,
            )
        results.append(res)
    return results
