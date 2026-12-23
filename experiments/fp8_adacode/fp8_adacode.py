"""Simple FP8 adaptation of AdaCode (NumPy-accelerated, wire-compatible).

Keep the AdaCode idea: a contiguous short-code window, code 0 as the exception
sentinel, 8-element lanes, block exception prefix sums, and raw fallback.

Change for FP8: do not treat the whole byte as the coded symbol. Store the
sign+mantissa bits raw, and apply the exponent window to the FP8 exponent
(4 bits for E4M3, 5 bits for E5M2). Exception exponents are stored at that
exponent width, because the sign+mantissa bits are already in the payload.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"ADF8"
VERSION = 1
# magic, version, format, mode, nbits, flags, base_exp, block_shift, n, exc_count
HEADER_FMT = "<4sBBBBBBHII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
FLAG_ZERO_AWARE = 0x01

FORMATS = {
    "e4m3": {"id": 1, "exp_shift": 3, "exp_bits": 4, "payload_bits": 4},
    "e5m2": {"id": 2, "exp_shift": 2, "exp_bits": 5, "payload_bits": 3},
}
FORMAT_BY_ID = {v["id"]: k for k, v in FORMATS.items()}

MODE_EXP = 1
MODE_BYTE = 2
MODE_RAW = 0


def _pack_bits_np(values: np.ndarray, width: int) -> bytes:
    n = int(values.size)
    if width <= 0 or n == 0:
        return b""
    if width == 8:
        return np.ascontiguousarray(values, dtype=np.uint8).tobytes()
    if width == 4:
        v = np.ascontiguousarray(values, dtype=np.uint8) & 0x0F
        if n & 1:
            v = np.concatenate((v, np.zeros(1, dtype=np.uint8)))
        pairs = v.reshape(-1, 2)
        return ((pairs[:, 0] << 4) | pairs[:, 1]).tobytes()
    # General 1..7 bit big-endian packing in 8-value (= width-byte) groups.
    total_bytes = (n * width + 7) // 8
    num_groups = (n + 7) // 8
    pad = num_groups * 8 - n
    v = np.ascontiguousarray(values, dtype=np.uint64) & np.uint64((1 << width) - 1)
    if pad:
        v = np.concatenate((v, np.zeros(pad, dtype=np.uint64)))
    groups = v.reshape(num_groups, 8)
    shifts = (np.arange(7, -1, -1, dtype=np.uint64) * np.uint64(width))
    packed = np.bitwise_or.reduce(groups << shifts, axis=1)
    out = np.empty((num_groups, width), dtype=np.uint8)
    for b in range(width):
        out[:, b] = (packed >> np.uint64(8 * (width - 1 - b))) & np.uint64(0xFF)
    return out.ravel()[:total_bytes].tobytes()


def _unpack_bits_np(data: bytes, width: int, count: int) -> np.ndarray:
    if width <= 0 or count == 0:
        return np.empty(0, dtype=np.uint8)
    total_bytes = (count * width + 7) // 8
    if len(data) < total_bytes:
        raise ValueError("truncated bit stream")
    if width == 8:
        return np.frombuffer(data, dtype=np.uint8, count=count).copy()
    if width == 4:
        b = np.frombuffer(data, dtype=np.uint8, count=total_bytes)
        out = np.empty(total_bytes * 2, dtype=np.uint8)
        out[0::2] = (b >> 4) & 0x0F
        out[1::2] = b & 0x0F
        return out[:count]
    num_groups = (count + 7) // 8
    need_bytes = num_groups * width
    buf = np.zeros(need_bytes, dtype=np.uint8)
    buf[:total_bytes] = np.frombuffer(data, dtype=np.uint8, count=total_bytes)
    byte_groups = buf.reshape(num_groups, width).astype(np.uint64)
    packed = np.zeros(num_groups, dtype=np.uint64)
    for b in range(width):
        packed |= byte_groups[:, b] << np.uint64(8 * (width - 1 - b))
    shifts = (np.arange(7, -1, -1, dtype=np.uint64) * np.uint64(width))
    mask = np.uint64((1 << width) - 1)
    vals = ((packed[:, None] >> shifts[None, :]) & mask).astype(np.uint8)
    return vals.ravel()[:count]


def _lane_pack_np(codes: np.ndarray, nbits: int) -> bytes:
    n = int(codes.size)
    lanes = (n + 7) // 8
    if lanes == 0 or nbits <= 0:
        return b""
    pad = lanes * 8 - n
    v = np.ascontiguousarray(codes, dtype=np.uint64) & np.uint64((1 << nbits) - 1)
    if pad:
        v = np.concatenate((v, np.zeros(pad, dtype=np.uint64)))
    groups = v.reshape(lanes, 8)
    shifts = (np.arange(7, -1, -1, dtype=np.uint64) * np.uint64(nbits))
    packed = np.bitwise_or.reduce(groups << shifts, axis=1)
    out = np.empty((lanes, nbits), dtype=np.uint8)
    for b in range(nbits):
        out[:, b] = (packed >> np.uint64(8 * (nbits - 1 - b))) & np.uint64(0xFF)
    return out.tobytes()


def _lane_unpack_np(data: bytes, nbits: int, n: int) -> np.ndarray:
    lanes = (n + 7) // 8
    if lanes == 0 or nbits <= 0:
        return np.empty(0, dtype=np.uint8)
    need = lanes * nbits
    if len(data) < need:
        raise ValueError("truncated lane stream")
    byte_groups = np.frombuffer(data, dtype=np.uint8, count=need).reshape(lanes, nbits).astype(np.uint64)
    packed = np.zeros(lanes, dtype=np.uint64)
    for b in range(nbits):
        packed |= byte_groups[:, b] << np.uint64(8 * (nbits - 1 - b))
    shifts = (np.arange(7, -1, -1, dtype=np.uint64) * np.uint64(nbits))
    mask = np.uint64((1 << nbits) - 1)
    vals = ((packed[:, None] >> shifts[None, :]) & mask).astype(np.uint8)
    return vals.ravel()[:n]


def _best_window(counts: list[int], width: int, min_exp: int = 0) -> tuple[int, int]:
    n = len(counts)
    if width <= 0:
        return min_exp, 0
    if width >= n - min_exp:
        return min_exp, sum(counts[min_exp:])
    window = sum(counts[min_exp : min_exp + width])
    best_base = min_exp
    best = window
    for base in range(min_exp + 1, n - width + 1):
        window += counts[base + width - 1] - counts[base - 1]
        if window > best:
            best = window
            best_base = base
    return best_base, best


@dataclass
class FP8Encoded:
    payload: bytes
    raw_bytes: int
    metadata: dict

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / len(self.payload)


def _split_np(data: bytes, fmt: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    spec = FORMATS[fmt]
    raw = np.frombuffer(data, dtype=np.uint8)
    shift = spec["exp_shift"]
    exp_mask = (1 << spec["exp_bits"]) - 1
    mant_bits = shift
    mant_mask = (1 << mant_bits) - 1
    sign = (raw >> 7) & 1
    exps = (raw >> shift) & exp_mask
    mant = raw & mant_mask
    payloads = (sign << mant_bits) | mant
    return raw, exps, payloads


def _join_np(exps: np.ndarray, payloads: np.ndarray, fmt: str) -> np.ndarray:
    spec = FORMATS[fmt]
    shift = spec["exp_shift"]
    mant_bits = shift
    mant_mask = (1 << mant_bits) - 1
    exp_mask = (1 << spec["exp_bits"]) - 1
    sign = (payloads >> mant_bits) & 1
    mant = payloads & mant_mask
    return ((sign << 7) | ((exps & exp_mask) << shift) | mant).astype(np.uint8)


def _encode_raw(data: bytes, fmt: str) -> FP8Encoded:
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        FORMATS[fmt]["id"],
        MODE_RAW,
        0,
        0,
        0,
        10,
        len(data),
        0,
    )
    return FP8Encoded(header + data, len(data), {"mode": "raw", "nbits": 0, "fallback": True})


def _build_lut(symbol_bins: int, nbits: int, base: int, zero_aware: bool) -> np.ndarray:
    lut = np.zeros(symbol_bins, dtype=np.uint8)
    if zero_aware:
        lut[0] = 1
        width = (1 << nbits) - 2
        end = min(symbol_bins, base + width)
        for e in range(max(1, base), end):
            lut[e] = 2 + (e - base)
    else:
        width = (1 << nbits) - 1
        end = min(symbol_bins, base + width)
        for e in range(max(0, base), end):
            lut[e] = 1 + (e - base)
    return lut


def _encode_symbols(
    data: bytes,
    fmt: str,
    symbols: np.ndarray,
    payloads: np.ndarray | None,
    symbol_bits: int,
    payload_bits: int,
    mode: int,
    selector: str,
    block_shift: int = 10,
) -> FP8Encoded:
    if selector not in {"contiguous", "zero_aware", "both"}:
        raise ValueError(f"Unsupported selector: {selector!r}")
    n = len(data)
    if n == 0:
        return _encode_raw(data, fmt)
    bins = 1 << symbol_bits
    hist = np.bincount(symbols, minlength=bins).tolist()
    candidates: list[tuple[int, int, bool]] = []
    if selector in {"contiguous", "both"}:
        for nbits in (1, 2, 3, 4):
            width = (1 << nbits) - 1
            base, _ = _best_window(hist, width, 0)
            candidates.append((nbits, base, False))
    if selector in {"zero_aware", "both"}:
        for nbits in (2, 3, 4):
            width = (1 << nbits) - 2
            base, _ = _best_window(hist, width, 1)
            candidates.append((nbits, base, True))

    block_size = 1 << block_shift
    num_blocks = (n + block_size - 1) // block_size
    payload_len = (n * payload_bits + 7) // 8 if payloads is not None else 0
    num_lanes = (n + 7) // 8
    bb_len = num_blocks * 4

    # Score every candidate using exact wire byte count (identical to full encode).
    best_choice: tuple[int, int, int, bool, np.ndarray, int] | None = None
    for nbits, base, zero_aware in candidates:
        lut = _build_lut(bins, nbits, base, zero_aware)
        covered = sum(hist[e] for e in range(bins) if lut[e] != 0)
        num_exc = n - covered
        exc_len = (num_exc * symbol_bits + 7) // 8
        total_len = HEADER_SIZE + payload_len + num_lanes * nbits + bb_len + exc_len
        if best_choice is None or total_len < best_choice[0]:
            best_choice = (total_len, nbits, base, zero_aware, lut, num_exc)

    assert best_choice is not None
    total_len, nbits, base, zero_aware, lut, num_exc = best_choice

    best_meta = {
        "mode": "exponent" if mode == MODE_EXP else "byte",
        "selector": "zero_aware" if zero_aware else "contiguous",
        "nbits": nbits,
        "base_exp": base,
        "zero_aware": zero_aware,
        "num_exceptions": num_exc,
        "outlier_ratio": num_exc / n,
        "fallback": False,
    }
    if total_len >= n:
        raw = _encode_raw(data, fmt)
        raw.metadata["fallback"] = True
        raw.metadata["rejected_mode"] = best_meta
        return raw

    codes = lut[symbols]
    is_exc = codes == 0
    exceptions = symbols[is_exc]
    cum_exc = np.cumsum(is_exc, dtype=np.uint32)
    block_ends = np.minimum(np.arange(1, num_blocks + 1, dtype=np.int64) * block_size, n) - 1
    block_base = cum_exc[block_ends]

    payload_stream = _pack_bits_np(payloads, payload_bits) if payloads is not None else b""
    lanes = _lane_pack_np(codes, nbits)
    exc_stream = _pack_bits_np(exceptions, symbol_bits)
    bb = block_base.astype("<u4").tobytes()
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        FORMATS[fmt]["id"],
        mode,
        nbits,
        FLAG_ZERO_AWARE if zero_aware else 0,
        base & 0xFF,
        block_shift,
        n,
        int(exceptions.size),
    )
    blob = b"".join((header, payload_stream, lanes, bb, exc_stream))
    assert len(blob) == total_len
    return FP8Encoded(blob, n, best_meta)


def encode_fp8(data: bytes, fmt: str, mode: str = "exponent", selector: str = "both") -> FP8Encoded:
    if fmt not in FORMATS:
        raise ValueError(fmt)
    raw, exps, payloads = _split_np(data, fmt)
    if mode == "exponent":
        spec = FORMATS[fmt]
        return _encode_symbols(
            data, fmt, exps, payloads, spec["exp_bits"], spec["payload_bits"], MODE_EXP, selector
        )
    if mode == "byte":
        return _encode_symbols(data, fmt, raw, None, 8, 0, MODE_BYTE, selector)
    raise ValueError(mode)


def decode_fp8(payload: bytes) -> tuple[bytes, str]:
    if len(payload) < HEADER_SIZE:
        raise ValueError("truncated header")
    magic, version, fmt_id, mode, nbits, flags, base, block_shift, n, num_exc = struct.unpack(
        HEADER_FMT, payload[:HEADER_SIZE]
    )
    if magic != MAGIC or version != VERSION:
        raise ValueError("bad header")
    fmt = FORMAT_BY_ID[fmt_id]
    if mode == MODE_RAW or nbits == 0:
        raw = payload[HEADER_SIZE:]
        if len(raw) != n:
            raise ValueError("raw length mismatch")
        return raw, fmt
    spec = FORMATS[fmt]
    zero_aware = bool(flags & FLAG_ZERO_AWARE)
    if mode == MODE_EXP:
        symbol_bits = spec["exp_bits"]
        payload_bits = spec["payload_bits"]
    elif mode == MODE_BYTE:
        symbol_bits = 8
        payload_bits = 0
    else:
        raise ValueError(mode)
    pos = HEADER_SIZE
    payload_len = (n * payload_bits + 7) // 8
    payload_stream = payload[pos : pos + payload_len]
    pos += payload_len
    lanes = (n + 7) // 8
    lane_len = lanes * nbits
    lane_stream = payload[pos : pos + lane_len]
    pos += lane_len
    num_blocks = (n + (1 << block_shift) - 1) // (1 << block_shift)
    pos += num_blocks * 4
    exc_len = (num_exc * symbol_bits + 7) // 8
    exc_stream = payload[pos : pos + exc_len]
    codes = _lane_unpack_np(lane_stream, nbits, n)
    exceptions = _unpack_bits_np(exc_stream, symbol_bits, num_exc)
    payloads = _unpack_bits_np(payload_stream, payload_bits, n) if payload_bits else None
    code_space = 1 << nbits
    inv = np.zeros(code_space, dtype=np.uint8)
    if zero_aware:
        inv[1] = 0
        for c in range(2, code_space):
            inv[c] = (base + c - 2) & 0xFF
    else:
        for c in range(1, code_space):
            inv[c] = (base + c - 1) & 0xFF
    is_exc = codes == 0
    if int(np.count_nonzero(is_exc)) != num_exc:
        raise ValueError("exception count mismatch")
    syms = inv[codes]
    syms[is_exc] = exceptions
    if mode == MODE_BYTE:
        return syms.tobytes(), fmt
    assert payloads is not None
    out = _join_np(syms, payloads, fmt)
    return out.tobytes(), fmt
