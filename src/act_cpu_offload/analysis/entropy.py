"""Entropy, contiguous coverage, historical codebook KL loss, and bit-plane statistics."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def exponent_histogram(u16_values: Iterable[int]) -> list[int]:
    """Build a 256-bin histogram of BF16 exponent fields."""
    hist = [0] * 256
    for v in u16_values:
        hist[(v >> 7) & 0xFF] += 1
    return hist


def shannon_entropy(counts: Sequence[int]) -> float:
    """Compute Shannon entropy H(X) in bits/symbol from frequency counts."""
    total = sum(counts)
    if total <= 0:
        return 0.0
    entropy = 0.0
    inv_total = 1.0 / total
    for c in counts:
        if c > 0:
            p = c * inv_total
            entropy -= p * math.log2(p)
    return entropy


def ideal_exponent_cr(exp_entropy_bits: float) -> float:
    """Ideal BF16 compression ratio when only the 8-bit exponent is entropy coded."""
    denom = 8.0 + float(exp_entropy_bits)
    if denom <= 0.0:
        return 2.0
    return 16.0 / denom


def ideal_capacity_reduction(exp_entropy_bits: float) -> float:
    """Fractional capacity reduction (0..1) corresponding to ideal exponent coding."""
    return 1.0 - (8.0 + float(exp_entropy_bits)) / 16.0


def top_k_coverage(counts: Sequence[int], k: int) -> float:
    """Return fraction of total elements covered by the k most frequent symbols."""
    total = sum(counts)
    if total <= 0 or k <= 0:
        return 0.0
    if k >= len(counts):
        return 1.0
    top_sum = sum(sorted(counts, reverse=True)[:k])
    return top_sum / total


def best_contiguous_range(
    counts: Sequence[int],
    width: int,
    min_exp: int = 0,
) -> tuple[int, float]:
    """Find contiguous window [base, base + width - 1] in [min_exp, 255] maximizing coverage."""
    n = len(counts)
    total = sum(counts)
    if total <= 0 or width <= 0 or min_exp >= n:
        return min(min_exp, max(0, n - 1)), 0.0
    usable = n - min_exp
    if width >= usable:
        return min_exp, sum(counts[min_exp:]) / total

    window_sum = sum(counts[min_exp : min_exp + width])
    best_base = min_exp
    best_sum = window_sum
    for base in range(min_exp + 1, n - width + 1):
        window_sum += counts[base + width - 1] - counts[base - 1]
        if window_sum > best_sum:
            best_sum = window_sum
            best_base = base
    return best_base, best_sum / total


def zero_ratio(u16_values: Sequence[int]) -> float:
    """Return fraction of exact +0.0 or -0.0 BF16 elements."""
    n = len(u16_values)
    if n == 0:
        return 0.0
    zeros = 0
    for v in u16_values:
        if (v & 0x7FFF) == 0:
            zeros += 1
    return zeros / n


def kl_divergence(
    q_counts: Sequence[int],
    p_counts: Sequence[int],
    smoothing: float = 1e-12,
) -> float:
    """Compute D_KL(Q || P) in bits with Laplace/epsilon smoothing for numerical stability."""
    if len(q_counts) != len(p_counts):
        raise ValueError("q_counts and p_counts must have identical length")
    q_total = sum(q_counts)
    p_total = sum(p_counts)
    if q_total <= 0 or p_total <= 0:
        return 0.0

    # Normalize P with tiny smoothing only on bins where Q > 0 and P == 0.
    p_denom = p_total + smoothing * len(p_counts)
    div = 0.0
    for q_c, p_c in zip(q_counts, p_counts):
        if q_c > 0:
            q_prob = q_c / q_total
            p_prob = (p_c + smoothing) / p_denom
            div += q_prob * math.log2(q_prob / p_prob)
    return max(0.0, div)


def historical_codebook_loss(
    q_counts: Sequence[int],
    p_counts: Sequence[int],
    historical_bits_per_val: float,
    optimal_bits_per_val: float,
) -> dict[str, float]:
    """Quantify distribution drift between current distribution Q and prior P."""
    h_q = shannon_entropy(q_counts)
    kl_bits = kl_divergence(q_counts, p_counts)
    delta_l = float(historical_bits_per_val) - float(optimal_bits_per_val)
    rel_pct = (delta_l / optimal_bits_per_val * 100.0) if optimal_bits_per_val > 0 else 0.0
    return {
        "H_Q": h_q,
        "kl_bits": kl_bits,
        "historical_bits_per_val": float(historical_bits_per_val),
        "optimal_bits_per_val": float(optimal_bits_per_val),
        "delta_L_bits": delta_l,
        "relative_overhead_pct": rel_pct,
    }


def bitplane_invariance_stats(u16_values: Sequence[int], chunk_size: int = 64) -> dict[str, float | int]:
    """Measure local bit-plane redundancy across fixed-size chunks (ALL_0, ALL_1, EQ_PREV, INV_PREV, RAW)."""
    n = len(u16_values)
    counts = {"all_0": 0, "all_1": 0, "eq_prev": 0, "inv_prev": 0, "raw": 0}
    if n == 0:
        return {**counts, "total_planes": 0, "compressible_plane_ratio": 0.0}

    for start in range(0, n, chunk_size):
        chunk = u16_values[start : min(start + chunk_size, n)]
        m = len(chunk)
        all_ones_mask = (1 << m) - 1
        prev_plane = None
        for bit in range(15, -1, -1):
            plane = 0
            for idx, val in enumerate(chunk):
                if (val >> bit) & 1:
                    plane |= 1 << idx
            if plane == 0:
                counts["all_0"] += 1
            elif plane == all_ones_mask:
                counts["all_1"] += 1
            elif prev_plane is not None and plane == prev_plane:
                counts["eq_prev"] += 1
            elif prev_plane is not None and plane == (prev_plane ^ all_ones_mask):
                counts["inv_prev"] += 1
            else:
                counts["raw"] += 1
            prev_plane = plane

    total_planes = sum(counts.values())
    compressible = total_planes - counts["raw"]
    return {
        **counts,
        "total_planes": total_planes,
        "compressible_plane_ratio": compressible / total_planes if total_planes else 0.0,
    }


def analyze_bf16_tensor(u16_values: Sequence[int]) -> dict[str, object]:
    """Compute comprehensive WP1 statistical summary for a BF16 uint16 tensor."""
    hist = exponent_histogram(u16_values)
    h_exp = shannon_entropy(hist)
    base7, cov7 = best_contiguous_range(hist, width=7)
    base15, cov15 = best_contiguous_range(hist, width=15)
    bp = bitplane_invariance_stats(u16_values)
    return {
        "num_elements": len(u16_values),
        "raw_bytes": len(u16_values) * 2,
        "exp_entropy": h_exp,
        "ideal_cr": ideal_exponent_cr(h_exp),
        "ideal_reduction": ideal_capacity_reduction(h_exp),
        "top7_coverage": top_k_coverage(hist, 7),
        "range7_base": base7,
        "range7_coverage": cov7,
        "range15_base": base15,
        "range15_coverage": cov15,
        "zero_ratio": zero_ratio(u16_values),
        "bitplane_compressible_ratio": bp["compressible_plane_ratio"],
        "histogram": hist,
    }
