"""Uncompressed raw passthrough codec baseline."""

from __future__ import annotations

from array import array
from typing import Any, Sequence

from ..analysis.bf16 import bytes_to_u16_array, u16_array_to_bytes
from .base import Codec, EncodedBlock


class RawCodec(Codec):
    """Zero-overhead raw BF16 baseline."""

    name = "raw"

    def encode(self, u16_values: Sequence[int] | array, *, prior: Any = None) -> EncodedBlock:
        del prior
        arr = u16_values if isinstance(u16_values, array) and u16_values.typecode == "H" else array("H", u16_values)
        payload = u16_array_to_bytes(arr)
        return EncodedBlock(
            codec_name=self.name,
            payload=payload,
            raw_bytes=len(payload),
            num_elements=len(arr),
            codebook_version=0,
            raw_fallback=True,
        )

    def decode(self, block: EncodedBlock | bytes) -> array:
        payload = block.payload if isinstance(block, EncodedBlock) else block
        return bytes_to_u16_array(payload)
