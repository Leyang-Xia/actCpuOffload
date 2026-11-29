"""Analytical models for fixed short-code compression and AdaCode window selection."""

from __future__ import annotations

from typing import Sequence

from .entropy import best_contiguous_range


def short_code_bits_per_value(code_bits: int, exception_rate: float) -> float:
    """Theoretical bits/value for k-bit exponent short code + 8-bit exception stream."""
    return (8.0 + float(code_bits)) + 8.0 * float(exception_rate)


def short_code_cr(code_bits: int, exception_rate: float) -> float:
    """Theoretical compression ratio for fixed short code ignoring header/alignment."""
    return 16.0 / short_code_bits_per_value(code_bits, exception_rate)


def should_prefer_4bit_over_3bit(q3: float, q4: float) -> bool:
    """Return True when 4-bit mode beats 3-bit mode in average bits/value: q3 - q4 > 0.125."""
    return (float(q3) - float(q4)) > 0.125


def adacode_topk_select(
    counts: Sequence[int],
    candidate_nbits: Sequence[int] = (2, 3, 4),
) -> dict[str, object]:
    """Reproduce official AdaCode (`analysis_best_bits`) selection and evaluate actual contiguous window.

    Official AdaCode scores non-contiguous Top-K bins (K = 2^nbits - 1) and sets
    ``right = max(topk)``, while runtime encodes the contiguous interval ``(left, right]``.
    """
    total = sum(counts)
    if total <= 0:
        return {
            "selector": "adacode_topk",
            "nbits": 3,
            "base_exp": 123,
            "right_exp": 129,
            "zero_aware": False,
            "topk_exception_rate": 0.0,
            "exception_rate": 0.0,
            "bits_per_value": 11.0,
            "theoretical_cr": 16.0 / 11.0,
        }

    indexed = sorted(enumerate(counts), key=lambda x: (x[1], x[0]), reverse=True)
    best_mem = total * 8
    best_nbits = candidate_nbits[0]
    best_right = 129
    best_topk_q = 1.0

    for nbits in candidate_nbits:
        width = (1 << nbits) - 1
        topk = [(idx, c) for idx, c in indexed[:width] if c > 0]
        kept = sum(c for _, c in topk)
        outliers = total - kept
        mem_bits = total * nbits + outliers * 8
        if mem_bits < best_mem:
            best_mem = mem_bits
            best_nbits = nbits
            best_right = max((idx for idx, _ in topk), default=0)
            best_topk_q = outliers / total

    width = (1 << best_nbits) - 1
    # Clamp so contiguous interval [base_exp, base_exp + width - 1] stays inside [0, 255].
    right_exp = max(width - 1, best_right)
    base_exp = right_exp - width + 1
    actual_kept = sum(counts[base_exp : base_exp + width])
    actual_q = 1.0 - (actual_kept / total)
    bpv = short_code_bits_per_value(best_nbits, actual_q)

    return {
        "selector": "adacode_topk",
        "nbits": best_nbits,
        "base_exp": base_exp,
        "right_exp": right_exp,
        "zero_aware": False,
        "topk_exception_rate": best_topk_q,
        "exception_rate": actual_q,
        "bits_per_value": bpv,
        "theoretical_cr": 16.0 / bpv,
    }


def contiguous_opt_select(
    counts: Sequence[int],
    candidate_nbits: Sequence[int] = (1, 2, 3, 4),
) -> dict[str, object]:
    """Exact O(256) contiguous sliding-window selector minimizing theoretical bits/value."""
    total = sum(counts)
    if total <= 0:
        return {
            "selector": "contiguous_opt",
            "nbits": 3,
            "base_exp": 123,
            "right_exp": 129,
            "zero_aware": False,
            "exception_rate": 0.0,
            "bits_per_value": 11.0,
            "theoretical_cr": 16.0 / 11.0,
        }

    best: dict[str, object] | None = None
    for nbits in candidate_nbits:
        width = (1 << nbits) - 1
        if width <= 0:
            continue
        base_exp, cov = best_contiguous_range(counts, width=width, min_exp=0)
        q = 1.0 - cov
        bpv = short_code_bits_per_value(nbits, q)
        if best is None or bpv < float(best["bits_per_value"]):
            best = {
                "selector": "contiguous_opt",
                "nbits": nbits,
                "base_exp": base_exp,
                "right_exp": base_exp + width - 1,
                "zero_aware": False,
                "exception_rate": q,
                "bits_per_value": bpv,
                "theoretical_cr": 16.0 / bpv,
            }
    assert best is not None
    return best


def zero_aware_select(
    counts: Sequence[int],
    candidate_nbits: Sequence[int] = (2, 3, 4),
    allow_fallback_to_contiguous: bool = True,
) -> dict[str, object]:
    """Selector reserving code=1 for exp=0 and mapping remaining 2^k-2 codes to exp>=1."""
    total = sum(counts)
    if total <= 0:
        return {
            "selector": "zero_aware",
            "nbits": 3,
            "base_exp": 123,
            "right_exp": 128,
            "zero_aware": True,
            "exception_rate": 0.0,
            "bits_per_value": 11.0,
            "theoretical_cr": 16.0 / 11.0,
        }

    zero_frac = counts[0] / total
    best_za: dict[str, object] | None = None
    for nbits in candidate_nbits:
        if nbits < 2:
            continue
        nonzero_width = (1 << nbits) - 2
        base_exp, nonzero_cov = best_contiguous_range(counts, width=nonzero_width, min_exp=1)
        cov = min(1.0, zero_frac + nonzero_cov)
        q = max(0.0, 1.0 - cov)
        bpv = short_code_bits_per_value(nbits, q)
        if best_za is None or bpv < float(best_za["bits_per_value"]):
            best_za = {
                "selector": "zero_aware",
                "nbits": nbits,
                "base_exp": base_exp,
                "right_exp": base_exp + nonzero_width - 1,
                "zero_aware": True,
                "exception_rate": q,
                "bits_per_value": bpv,
                "theoretical_cr": 16.0 / bpv,
            }

    if allow_fallback_to_contiguous or best_za is None:
        std = contiguous_opt_select(counts, candidate_nbits=candidate_nbits if best_za is None else (1, *candidate_nbits))
        if best_za is None or float(std["bits_per_value"]) <= float(best_za["bits_per_value"]):
            return {**std, "selector": "zero_aware"}

    return best_za


def evaluate_short_code_modes(counts: Sequence[int]) -> dict[str, object]:
    """Evaluate per-width contiguous short codes (k=1..4) and compare all 3 selectors."""
    per_width: dict[int, dict[str, float | int]] = {}
    for k in (1, 2, 3, 4):
        width = (1 << k) - 1
        base, cov = best_contiguous_range(counts, width=width)
        q = 1.0 - cov
        bpv = short_code_bits_per_value(k, q)
        per_width[k] = {
            "nbits": k,
            "width": width,
            "base_exp": base,
            "coverage": cov,
            "exception_rate": q,
            "bits_per_value": bpv,
            "theoretical_cr": 16.0 / bpv,
        }

    q3 = float(per_width[3]["exception_rate"])
    q4 = float(per_width[4]["exception_rate"])
    return {
        "per_width": per_width,
        "prefer_4bit_over_3bit": should_prefer_4bit_over_3bit(q3, q4),
        "adacode_topk": adacode_topk_select(counts),
        "contiguous_opt": contiguous_opt_select(counts),
        "zero_aware_only": zero_aware_select(counts, allow_fallback_to_contiguous=False),
        "zero_aware": zero_aware_select(counts, allow_fallback_to_contiguous=True),
    }
