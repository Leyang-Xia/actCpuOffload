"""Bit-exact BFloat16 helpers operating on uint16 bit patterns."""

from __future__ import annotations

from array import array
import struct
import sys


def float_to_bf16_u16(value: float) -> int:
    """Convert a Python float (IEEE-754 float32) to BF16 uint16 using round-to-nearest-even."""
    u32 = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    # Preserve NaNs and force quiet NaN bit so payload never collapses into Inf.
    if (u32 & 0x7F800000) == 0x7F800000 and (u32 & 0x007FFFFF) != 0:
        return ((u32 >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


def bf16_u16_to_float(u16: int) -> float:
    """Convert a BF16 uint16 bit pattern back to Python float."""
    u32 = (int(u16) & 0xFFFF) << 16
    return struct.unpack("<f", struct.pack("<I", u32))[0]


def unpack_bf16(u16: int) -> tuple[int, int, int]:
    """Return (sign, exponent, mantissa) for a BF16 uint16 value."""
    val = int(u16) & 0xFFFF
    return (val >> 15) & 1, (val >> 7) & 0xFF, val & 0x7F


def pack_bf16(sign: int, exp: int, mant: int) -> int:
    """Pack (sign, exponent, mantissa) into a 16-bit BF16 uint16."""
    return ((int(sign) & 1) << 15) | ((int(exp) & 0xFF) << 7) | (int(mant) & 0x7F)


def is_zero_u16(u16: int) -> bool:
    """Return True for both +0.0 (0x0000) and -0.0 (0x8000)."""
    return (int(u16) & 0x7FFF) == 0


def is_subnormal_u16(u16: int) -> bool:
    """Return True for non-zero BF16 subnormal values."""
    val = int(u16) & 0xFFFF
    return (val & 0x7F80) == 0 and (val & 0x007F) != 0


def is_inf_u16(u16: int) -> bool:
    """Return True for +Inf and -Inf."""
    return (int(u16) & 0x7FFF) == 0x7F80


def is_nan_u16(u16: int) -> bool:
    """Return True for any BF16 NaN bit pattern."""
    val = int(u16) & 0xFFFF
    return (val & 0x7F80) == 0x7F80 and (val & 0x007F) != 0


def u16_array_to_bytes(values: array | list[int] | tuple[int, ...]) -> bytes:
    """Serialize uint16 BF16 elements into little-endian raw bytes."""
    arr = values if isinstance(values, array) and values.typecode == "H" else array("H", values)
    if sys.byteorder != "little":
        arr = array("H", arr)
        arr.byteswap()
    return arr.tobytes()


def bytes_to_u16_array(data: bytes) -> array:
    """Deserialize little-endian raw bytes into an array('H')."""
    if len(data) % 2 != 0:
        raise ValueError(f"BF16 byte buffer length must be even, got {len(data)}")
    arr = array("H")
    arr.frombytes(data)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr
