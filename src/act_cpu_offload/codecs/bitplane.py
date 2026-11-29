"""Chunked local Bit-Plane BF16 lossless codec (PlaneZip/IBP style baseline)."""

from __future__ import annotations

from array import array
import struct
from typing import Any, Sequence

from ..analysis.bf16 import bytes_to_u16_array, u16_array_to_bytes
from .base import Codec, EncodedBlock

ABTP_MAGIC = b"ABTP"
ABTP_VERSION = 1
ABTP_HEADER_FMT = "<4sBBBBI"
ABTP_HEADER_SIZE = struct.calcsize(ABTP_HEADER_FMT)

TAG_ALL_0 = 0
TAG_ALL_1 = 1
TAG_EQ_PREV = 2
TAG_INV_PREV = 3
TAG_RAW = 4


class BitPlaneCodec(Codec):
    """Chunked 16-bitplane codec exploiting all-0, all-1, and adjacent-plane invariance."""

    name = "bitplane"

    def __init__(self, chunk_size: int = 64, fallback_on_expansion: bool = True) -> None:
        if chunk_size <= 0 or chunk_size > 255:
            raise ValueError(f"chunk_size must be in 1..255, got {chunk_size}")
        self.chunk_size = chunk_size
        self.fallback_on_expansion = fallback_on_expansion

    def _encode_raw(self, arr: array, raw_fallback: bool) -> EncodedBlock:
        n = len(arr)
        header = struct.pack(ABTP_HEADER_FMT, ABTP_MAGIC, ABTP_VERSION, 1, self.chunk_size, 0, n)
        return EncodedBlock(
            codec_name=self.name,
            payload=header + u16_array_to_bytes(arr),
            raw_bytes=n * 2,
            num_elements=n,
            codebook_version=0,
            raw_fallback=raw_fallback,
            metadata={"mode": "raw", "chunk_size": self.chunk_size},
        )

    def encode(self, u16_values: Sequence[int] | array, *, prior: Any = None) -> EncodedBlock:
        del prior
        arr = u16_values if isinstance(u16_values, array) and u16_values.typecode == "H" else array("H", u16_values)
        n = len(arr)
        if n == 0:
            return self._encode_raw(arr, raw_fallback=False)

        body = bytearray()
        tag_counts = {TAG_ALL_0: 0, TAG_ALL_1: 0, TAG_EQ_PREV: 0, TAG_INV_PREV: 0, TAG_RAW: 0}

        for start in range(0, n, self.chunk_size):
            m = min(self.chunk_size, n - start)
            chunk = arr[start : start + m]
            all_ones = (1 << m) - 1
            plane_bytes_len = (m + 7) // 8

            tags_packed = 0
            raw_planes = bytearray()
            prev_plane = None

            for p_idx, bit in enumerate(range(15, -1, -1)):
                plane = 0
                for i, val in enumerate(chunk):
                    if (val >> bit) & 1:
                        plane |= 1 << i

                if plane == 0:
                    tag = TAG_ALL_0
                elif plane == all_ones:
                    tag = TAG_ALL_1
                elif prev_plane is not None and plane == prev_plane:
                    tag = TAG_EQ_PREV
                elif prev_plane is not None and plane == (prev_plane ^ all_ones):
                    tag = TAG_INV_PREV
                else:
                    tag = TAG_RAW
                    raw_planes.extend(plane.to_bytes(plane_bytes_len, "little"))

                tag_counts[tag] += 1
                tags_packed |= tag << (p_idx * 3)
                prev_plane = plane

            body.extend(tags_packed.to_bytes(6, "little"))
            body.extend(raw_planes)

        total_len = ABTP_HEADER_SIZE + len(body)
        if self.fallback_on_expansion and total_len >= n * 2:
            return self._encode_raw(arr, raw_fallback=True)

        header = struct.pack(ABTP_HEADER_FMT, ABTP_MAGIC, ABTP_VERSION, 0, self.chunk_size, 0, n)
        return EncodedBlock(
            codec_name=self.name,
            payload=header + bytes(body),
            raw_bytes=n * 2,
            num_elements=n,
            codebook_version=0,
            raw_fallback=False,
            metadata={"mode": "bitplane", "chunk_size": self.chunk_size, "tag_counts": tag_counts},
        )

    def decode(self, block: EncodedBlock | bytes) -> array:
        payload = block.payload if isinstance(block, EncodedBlock) else block
        if len(payload) < ABTP_HEADER_SIZE:
            raise ValueError("Truncated ABTP payload")
        magic, version, raw_flag, chunk_size, _res, n = struct.unpack(ABTP_HEADER_FMT, payload[:ABTP_HEADER_SIZE])
        if magic != ABTP_MAGIC or version != ABTP_VERSION:
            raise ValueError(f"Invalid ABTP header: {magic!r} v{version}")
        if n == 0:
            return array("H")
        if raw_flag:
            return bytes_to_u16_array(payload[ABTP_HEADER_SIZE:])

        out = array("H", [0]) * n
        pos = ABTP_HEADER_SIZE

        for start in range(0, n, chunk_size):
            m = min(chunk_size, n - start)
            all_ones = (1 << m) - 1
            plane_bytes_len = (m + 7) // 8
            tags_packed = int.from_bytes(payload[pos : pos + 6], "little")
            pos += 6

            prev_plane = 0
            for p_idx, bit in enumerate(range(15, -1, -1)):
                tag = (tags_packed >> (p_idx * 3)) & 0x7
                if tag == TAG_ALL_0:
                    plane = 0
                elif tag == TAG_ALL_1:
                    plane = all_ones
                elif tag == TAG_EQ_PREV:
                    plane = prev_plane
                elif tag == TAG_INV_PREV:
                    plane = prev_plane ^ all_ones
                elif tag == TAG_RAW:
                    plane = int.from_bytes(payload[pos : pos + plane_bytes_len], "little")
                    pos += plane_bytes_len
                else:
                    raise ValueError(f"Invalid bitplane tag {tag}")

                if plane:
                    bit_val = 1 << bit
                    for i in range(m):
                        if (plane >> i) & 1:
                            out[start + i] |= bit_val
                prev_plane = plane

        if pos != len(payload):
            raise ValueError(f"ABTP trailing bytes mismatch: parsed {pos} of {len(payload)}")
        return out
