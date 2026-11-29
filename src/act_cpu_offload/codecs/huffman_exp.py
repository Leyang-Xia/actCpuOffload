"""Canonical Huffman BF16 exponent codec with historical codebook reuse and escape symbol."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import heapq
import struct
from typing import Any, Sequence

from ..analysis.bf16 import bytes_to_u16_array, u16_array_to_bytes
from ..analysis.entropy import exponent_histogram
from .base import Codec, EncodedBlock

AHUF_MAGIC = b"AHUF"
AHUF_VERSION = 1
AHUF_HEADER_FMT = "<4sBBBBIH"
AHUF_HEADER_SIZE = struct.calcsize(AHUF_HEADER_FMT)
ESCAPE_SYMBOL = 256


@dataclass(frozen=True)
class ExpHuffmanCodebook:
    """Canonical Huffman table over BF16 exponents 0..255 plus ESCAPE=256."""

    code_lengths: dict[int, int]
    version: int = 1

    def build_encode_lut(self) -> tuple[dict[int, tuple[int, int]], tuple[int, int]]:
        """Return ({symbol: (code_lsb, bit_len)}, escape_entry) using canonical codes."""
        # Sort by (bit_length, symbol) to assign canonical codes.
        items = sorted(self.code_lengths.items(), key=lambda kv: (kv[1], kv[0]))
        enc: dict[int, tuple[int, int]] = {}
        code = 0
        prev_len = 0
        for sym, blen in items:
            if blen <= 0:
                continue
            code <<= blen - prev_len
            # Reverse bit order so LSB-first bitstream matches canonical prefix decoding.
            rev = 0
            tmp = code
            for _ in range(blen):
                rev = (rev << 1) | (tmp & 1)
                tmp >>= 1
            enc[sym] = (rev, blen)
            code += 1
            prev_len = blen
        return enc, enc[ESCAPE_SYMBOL]

    def build_decode_tree(self) -> list[list[int]]:
        """Build flat binary trie: node = [left_or_neg_sym, right_or_neg_sym]."""
        items = sorted(self.code_lengths.items(), key=lambda kv: (kv[1], kv[0]))
        nodes: list[list[int]] = [[-1, -1]]
        code = 0
        prev_len = 0
        for sym, blen in items:
            if blen <= 0:
                continue
            code <<= blen - prev_len
            cur = 0
            for shift in range(blen - 1, -1, -1):
                bit = (code >> shift) & 1
                if shift == 0:
                    nodes[cur][bit] = -(sym + 1)  # negative encodes leaf symbol
                else:
                    nxt = nodes[cur][bit]
                    if nxt == -1:
                        nxt = len(nodes)
                        nodes.append([-1, -1])
                        nodes[cur][bit] = nxt
                    cur = nxt
            code += 1
            prev_len = blen
        return nodes


def _build_canonical_lengths(freq_map: dict[int, int]) -> dict[int, int]:
    """Compute bounded Huffman code lengths (max 15 bits) via package-merge / length capping."""
    # Ensure ESCAPE_SYMBOL is always present with count >= 1 so >= 2 symbols exist.
    weights = {sym: cnt for sym, cnt in freq_map.items() if cnt > 0}
    weights[ESCAPE_SYMBOL] = max(1, weights.get(ESCAPE_SYMBOL, 0))
    if len(weights) == 1:  # pragma: no cover
        sym = next(iter(weights))
        return {sym: 1}

    heap: list[tuple[int, int, Any]] = []
    uid = 0
    for sym, w in sorted(weights.items()):
        heapq.heappush(heap, (w, uid, sym))
        uid += 1

    while len(heap) > 1:
        w1, _, left = heapq.heappop(heap)
        w2, _, right = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, uid, (left, right)))
        uid += 1

    lengths: dict[int, int] = {}

    def walk(node: Any, depth: int) -> None:
        if isinstance(node, int):
            lengths[node] = max(1, depth)
            return
        walk(node[0], depth + 1)
        walk(node[1], depth + 1)

    walk(heap[0][2], 0)

    # Enforce Kraft-valid max length <= 15 if skew produced deeper trees.
    max_len = 15
    if max(lengths.values()) > max_len:
        # Clamp and rebalance using Kraft sum <= 2^max_len.
        for sym in lengths:
            if lengths[sym] > max_len:
                lengths[sym] = max_len
        budget = 1 << max_len
        kraft = sum(1 << (max_len - l) for l in lengths.values())
        ordered = sorted(lengths.keys(), key=lambda s: (lengths[s], -weights.get(s, 0)))
        idx = 0
        while kraft > budget:
            sym = ordered[idx % len(ordered)]
            if lengths[sym] < max_len:
                old = lengths[sym]
                lengths[sym] = old + 1
                kraft -= (1 << (max_len - old)) - (1 << (max_len - old - 1))
            idx += 1
        # Tighten excess slack if any.
        for sym in sorted(lengths.keys(), key=lambda s: (-weights.get(s, 0), s)):
            while lengths[sym] > 1:
                old = lengths[sym]
                diff = (1 << (max_len - (old - 1))) - (1 << (max_len - old))
                if kraft + diff <= budget:
                    lengths[sym] = old - 1
                    kraft += diff
                else:
                    break
    return lengths


class HuffmanExpCodec(Codec):
    """Entropy-coding BF16 baseline using canonical Huffman over exponents + escape."""

    name = "huffman_exp"

    def __init__(self, fallback_on_expansion: bool = True) -> None:
        self.fallback_on_expansion = fallback_on_expansion

    def fit_prior(self, u16_values: Sequence[int] | array, codebook_version: int = 1) -> ExpHuffmanCodebook:
        """Fit a canonical Huffman codebook (including ESCAPE=256) from BF16 values."""
        hist = exponent_histogram(u16_values)
        freq_map = {exp: c for exp, c in enumerate(hist) if c > 0}
        freq_map[ESCAPE_SYMBOL] = 1
        lengths = _build_canonical_lengths(freq_map)
        return ExpHuffmanCodebook(code_lengths=lengths, version=int(codebook_version) & 0xFF)

    def _encode_raw(self, arr: array, version: int, raw_fallback: bool) -> EncodedBlock:
        n = len(arr)
        header = struct.pack(AHUF_HEADER_FMT, AHUF_MAGIC, AHUF_VERSION, 1, version & 0xFF, 0, n, 0)
        return EncodedBlock(
            codec_name=self.name,
            payload=header + u16_array_to_bytes(arr),
            raw_bytes=n * 2,
            num_elements=n,
            codebook_version=version & 0xFF,
            raw_fallback=raw_fallback,
            metadata={"mode": "raw", "escape_count": 0},
        )

    def encode(
        self,
        u16_values: Sequence[int] | array,
        *,
        prior: ExpHuffmanCodebook | None = None,
    ) -> EncodedBlock:
        arr = u16_values if isinstance(u16_values, array) and u16_values.typecode == "H" else array("H", u16_values)
        n = len(arr)
        if n == 0:
            cb_ver = prior.version if prior is not None else 1
            return self._encode_raw(arr, cb_ver, raw_fallback=False)

        if prior is None:
            prior = self.fit_prior(arr, codebook_version=1)

        enc_lut, esc_code = prior.build_encode_lut()
        sign_mass = bytearray(n)
        bitstream = bytearray()
        acc = 0
        acc_bits = 0
        esc_count = 0

        for i, val in enumerate(arr):
            sign_mass[i] = ((val >> 8) & 0x80) | (val & 0x7F)
            exp = (val >> 7) & 0xFF
            entry = enc_lut.get(exp)
            if entry is not None:
                code_bits, blen = entry
                acc |= code_bits << acc_bits
                acc_bits += blen
            else:
                esc_bits, esc_len = esc_code
                acc |= (esc_bits | (exp << esc_len)) << acc_bits
                acc_bits += esc_len + 8
                esc_count += 1
            while acc_bits >= 8:
                bitstream.append(acc & 0xFF)
                acc >>= 8
                acc_bits -= 8

        if acc_bits > 0:
            bitstream.append(acc & 0xFF)

        table_items = sorted(prior.code_lengths.items())
        table_bytes = bytearray()
        for sym, blen in table_items:
            table_bytes.extend(struct.pack("<HB", sym, blen))

        total_len = AHUF_HEADER_SIZE + len(table_bytes) + n + len(bitstream)
        if self.fallback_on_expansion and total_len >= n * 2:
            return self._encode_raw(arr, prior.version, raw_fallback=True)

        header = struct.pack(
            AHUF_HEADER_FMT,
            AHUF_MAGIC,
            AHUF_VERSION,
            0,  # not raw
            prior.version & 0xFF,
            0,
            n,
            len(table_items),
        )
        payload = b"".join((header, bytes(table_bytes), bytes(sign_mass), bytes(bitstream)))
        return EncodedBlock(
            codec_name=self.name,
            payload=payload,
            raw_bytes=n * 2,
            num_elements=n,
            codebook_version=prior.version & 0xFF,
            raw_fallback=False,
            metadata={"mode": "huffman", "escape_count": esc_count, "num_symbols": len(table_items)},
        )

    def decode(self, block: EncodedBlock | bytes) -> array:
        payload = block.payload if isinstance(block, EncodedBlock) else block
        if len(payload) < AHUF_HEADER_SIZE:
            raise ValueError("Truncated AHUF payload")
        magic, version, raw_flag, cb_ver, _res, n, num_entries = struct.unpack(
            AHUF_HEADER_FMT, payload[:AHUF_HEADER_SIZE]
        )
        if magic != AHUF_MAGIC or version != AHUF_VERSION:
            raise ValueError(f"Invalid AHUF header: {magic!r} v{version}")
        if n == 0:
            return array("H")
        if raw_flag:
            return bytes_to_u16_array(payload[AHUF_HEADER_SIZE:])

        pos = AHUF_HEADER_SIZE
        code_lengths: dict[int, int] = {}
        for _ in range(num_entries):
            sym, blen = struct.unpack("<HB", payload[pos : pos + 3])
            code_lengths[sym] = blen
            pos += 3

        sign_mass = payload[pos : pos + n]
        pos += n
        bitstream = payload[pos:]
        codebook = ExpHuffmanCodebook(code_lengths=code_lengths, version=cb_ver)
        tree = codebook.build_decode_tree()

        out = array("H", [0]) * n
        byte_idx = 0
        bit_pos = 0
        b_len = len(bitstream)

        def next_bit() -> int:
            nonlocal byte_idx, bit_pos
            if byte_idx >= b_len:
                raise ValueError("Unexpected end of AHUF bitstream")
            bit = (bitstream[byte_idx] >> bit_pos) & 1
            bit_pos += 1
            if bit_pos == 8:
                bit_pos = 0
                byte_idx += 1
            return bit

        for i in range(n):
            cur = 0
            while True:
                nxt = tree[cur][next_bit()]
                if nxt < 0:
                    sym = -nxt - 1
                    break
                cur = nxt
            if sym == ESCAPE_SYMBOL:
                exp = 0
                for shift in range(8):
                    exp |= next_bit() << shift
            else:
                exp = sym
            sm = sign_mass[i]
            out[i] = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
        return out
