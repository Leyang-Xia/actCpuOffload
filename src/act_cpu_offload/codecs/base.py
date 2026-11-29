"""Base abstractions and bit-exact roundtrip validation for lossless BF16 codecs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from array import array
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class EncodedBlock:
    """Serialized compressed payload and metadata for a BF16 tensor."""

    codec_name: str
    payload: bytes
    raw_bytes: int
    num_elements: int
    codebook_version: int = 0
    raw_fallback: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def compressed_bytes(self) -> int:
        return len(self.payload)

    @property
    def compression_ratio(self) -> float:
        if self.raw_bytes <= 0 or len(self.payload) <= 0:
            return 1.0
        return self.raw_bytes / len(self.payload)

    @property
    def bits_per_value(self) -> float:
        if self.num_elements <= 0:
            return 0.0
        return (len(self.payload) * 8.0) / self.num_elements


class Codec(ABC):
    """Abstract base class for bit-exact BF16 codecs."""

    name: str

    @abstractmethod
    def encode(self, u16_values: Sequence[int] | array, *, prior: Any = None) -> EncodedBlock:
        """Compress uint16 BF16 values into an EncodedBlock."""

    @abstractmethod
    def decode(self, block: EncodedBlock | bytes) -> array:
        """Decompress an EncodedBlock or serialized payload back to uint16 array('H')."""


def verify_roundtrip(
    codec: Codec,
    u16_values: Sequence[int] | array,
    *,
    prior: Any = None,
) -> tuple[bool, EncodedBlock]:
    """Encode and decode ``u16_values`` and assert exact uint16 bit identity."""
    expected = u16_values if isinstance(u16_values, array) and u16_values.typecode == "H" else array("H", u16_values)
    block = codec.encode(expected, prior=prior)
    decoded = codec.decode(block)
    return (decoded == expected), block
