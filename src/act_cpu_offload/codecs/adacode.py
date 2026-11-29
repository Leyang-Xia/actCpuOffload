"""AdaCode (ADAC v1) BF16 lossless codec with selector ablation and online adjuster.

Implements the official AdaCode (`lichangshiwhu/Adacode`) encoding primitives:
  - code == 0 outlier sentinel
  - 8-element byte-aligned big-endian lane packing (nbits in {1, 2, 3, 4})
  - sign+mantissa byte stream
  - block_base uint32 inclusive prefix sums for lock-free parallel decoding

And extends AdaCode for CPU Activation Offload training with:
  - Exact O(256) contiguous window selector (`contiguous_opt`) & bimodal `zero_aware`
  - Automatic Raw Fallback (`nbits == 0`) preventing expansion on high-entropy tensors
  - Self-describing ADAC v1 headers carrying `codebook_version`
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import struct
from typing import Any, Sequence

from ..analysis.bf16 import bytes_to_u16_array, u16_array_to_bytes
from ..analysis.entropy import exponent_histogram
from ..analysis.short_code_model import (
    adacode_topk_select,
    contiguous_opt_select,
    zero_aware_select,
)
from .base import Codec, EncodedBlock

ADAC_MAGIC = b"ADAC"
ADAC_VERSION = 1
ADAC_HEADER_FMT = "<4sBBBBBBHII"
ADAC_HEADER_SIZE = struct.calcsize(ADAC_HEADER_FMT)
FLAG_ZERO_AWARE = 0x01


@dataclass(frozen=True)
class AdaCodePrior:
    """Reusable exponent-range coding parameters for AdaCode."""

    nbits: int
    base_exp: int
    zero_aware: bool = False
    codebook_version: int = 1
    selector: str = "contiguous_opt"


def _select_params(
    hist: Sequence[int],
    selector: str,
    fixed_nbits: int | None = None,
) -> dict[str, Any]:
    candidates = (fixed_nbits,) if fixed_nbits is not None else None
    if selector == "adacode_topk":
        return adacode_topk_select(hist, candidate_nbits=candidates or (2, 3, 4))
    if selector == "contiguous_opt":
        return contiguous_opt_select(hist, candidate_nbits=candidates or (1, 2, 3, 4))
    if selector == "zero_aware":
        return zero_aware_select(
            hist,
            candidate_nbits=candidates or (2, 3, 4),
            allow_fallback_to_contiguous=(fixed_nbits is None),
        )
    raise ValueError(f"Unsupported AdaCode selector {selector!r}")


class AdaCodeCodec(Codec):
    """Bit-exact AdaCode BF16 codec emitting and decoding the cross-language ADAC v1 format."""

    name = "adacode"

    def __init__(
        self,
        selector: str = "contiguous_opt",
        fixed_nbits: int | None = None,
        block_shift: int = 10,
        fallback_on_expansion: bool = True,
    ) -> None:
        if selector not in {"adacode_topk", "contiguous_opt", "zero_aware"}:
            raise ValueError(f"Unsupported selector: {selector!r}")
        if fixed_nbits is not None and fixed_nbits not in {1, 2, 3, 4}:
            raise ValueError(f"fixed_nbits must be None or in {{1,2,3,4}}, got {fixed_nbits}")
        if block_shift < 3 or block_shift > 20:
            raise ValueError(f"block_shift must be in [3, 20], got {block_shift}")
        self.selector = selector
        self.fixed_nbits = fixed_nbits
        self.block_shift = block_shift
        self.fallback_on_expansion = fallback_on_expansion

    def fit_prior(self, u16_values: Sequence[int] | array, codebook_version: int = 1) -> AdaCodePrior:
        """Fit reusable AdaCode parameters from a sample BF16 tensor."""
        hist = exponent_histogram(u16_values)
        choice = _select_params(hist, self.selector, self.fixed_nbits)
        return AdaCodePrior(
            nbits=int(choice["nbits"]),
            base_exp=int(choice["base_exp"]),
            zero_aware=bool(choice["zero_aware"]),
            codebook_version=int(codebook_version) & 0xFF,
            selector=self.selector,
        )

    def _encode_raw_block(self, arr: array, codebook_version: int, raw_fallback: bool) -> EncodedBlock:
        n = len(arr)
        header = struct.pack(
            ADAC_HEADER_FMT,
            ADAC_MAGIC,
            ADAC_VERSION,
            0,  # nbits=0 -> RAW mode
            0,
            0,
            codebook_version & 0xFF,
            self.block_shift,
            0,
            n,
            0,
        )
        payload = header + u16_array_to_bytes(arr)
        return EncodedBlock(
            codec_name=self.name,
            payload=payload,
            raw_bytes=n * 2,
            num_elements=n,
            codebook_version=codebook_version & 0xFF,
            raw_fallback=raw_fallback,
            metadata={"selector": self.selector, "nbits": 0, "base_exp": 0, "zero_aware": False, "num_exceptions": 0},
        )

    def encode(self, u16_values: Sequence[int] | array, *, prior: AdaCodePrior | None = None) -> EncodedBlock:
        arr = u16_values if isinstance(u16_values, array) and u16_values.typecode == "H" else array("H", u16_values)
        n = len(arr)
        if n == 0:
            cb_ver = prior.codebook_version if prior is not None else 1
            return self._encode_raw_block(arr, cb_ver, raw_fallback=False)

        if prior is None:
            prior = self.fit_prior(arr, codebook_version=1)

        nbits = prior.nbits
        base_exp = prior.base_exp
        zero_aware = prior.zero_aware and nbits >= 2
        cb_ver = prior.codebook_version & 0xFF
        flags = FLAG_ZERO_AWARE if zero_aware else 0

        block_size = 1 << self.block_shift
        num_blocks = (n + block_size - 1) // block_size
        num_lanes = (n + 7) // 8

        sign_mass = bytearray(n)
        exp_data = bytearray(num_lanes * nbits)
        invalid_exp = bytearray()
        block_base = array("I", [0]) * num_blocks

        # Precompute lookup table mapping 256 exponents -> code in [0, 2^nbits - 1].
        lut = [0] * 256
        if zero_aware:
            lut[0] = 1
            width = (1 << nbits) - 2
            end_exp = min(256, base_exp + width)
            for e in range(max(1, base_exp), end_exp):
                lut[e] = 2 + (e - base_exp)
        else:
            width = (1 << nbits) - 1
            end_exp = min(256, base_exp + width)
            for e in range(max(0, base_exp), end_exp):
                lut[e] = 1 + (e - base_exp)

        exc_count = 0
        block_idx = 0
        block_end = min(block_size, n)

        # Process 8 elements per byte-aligned lane.
        for lane_idx in range(num_lanes):
            base_i = lane_idx * 8
            lane_end = min(base_i + 8, n)
            packed = 0
            for inner in range(lane_end - base_i):
                i = base_i + inner
                val = arr[i]
                sign_mass[i] = ((val >> 8) & 0x80) | (val & 0x7F)
                exp = (val >> 7) & 0xFF
                code = lut[exp]
                if code == 0:
                    invalid_exp.append(exp)
                    exc_count += 1
                else:
                    packed |= code << ((7 - inner) * nbits)
                if i + 1 == block_end:
                    block_base[block_idx] = exc_count
                    block_idx += 1
                    block_end = min(block_end + block_size, n)

            out_off = lane_idx * nbits
            for b in range(nbits):
                exp_data[out_off + b] = (packed >> (8 * (nbits - 1 - b))) & 0xFF

        total_compressed = ADAC_HEADER_SIZE + n + len(exp_data) + (num_blocks * 4) + exc_count
        if self.fallback_on_expansion and total_compressed >= (n * 2):
            return self._encode_raw_block(arr, cb_ver, raw_fallback=True)

        header = struct.pack(
            ADAC_HEADER_FMT,
            ADAC_MAGIC,
            ADAC_VERSION,
            nbits,
            flags,
            base_exp & 0xFF,
            cb_ver,
            self.block_shift,
            0,
            n,
            exc_count,
        )
        bb_bytes = block_base.tobytes()
        if array("I").itemsize != 4:  # pragma: no cover
            raise RuntimeError("Unexpected uint32 itemsize")
        import sys

        if sys.byteorder != "little":  # pragma: no cover
            bb_copy = array("I", block_base)
            bb_copy.byteswap()
            bb_bytes = bb_copy.tobytes()

        payload = b"".join((header, bytes(sign_mass), bytes(exp_data), bb_bytes, bytes(invalid_exp)))
        return EncodedBlock(
            codec_name=self.name,
            payload=payload,
            raw_bytes=n * 2,
            num_elements=n,
            codebook_version=cb_ver,
            raw_fallback=False,
            metadata={
                "selector": self.selector,
                "nbits": nbits,
                "base_exp": base_exp,
                "zero_aware": zero_aware,
                "num_exceptions": exc_count,
                "outlier_ratio": exc_count / n,
                "block_shift": self.block_shift,
                "num_blocks": num_blocks,
            },
        )

    def decode(self, block: EncodedBlock | bytes) -> array:
        payload = block.payload if isinstance(block, EncodedBlock) else block
        if len(payload) < ADAC_HEADER_SIZE:
            raise ValueError(f"Truncated ADAC payload: {len(payload)} bytes")
        magic, version, nbits, flags, base_exp, _cb_ver, block_shift, _res, n, num_exc = struct.unpack(
            ADAC_HEADER_FMT, payload[:ADAC_HEADER_SIZE]
        )
        if magic != ADAC_MAGIC or version != ADAC_VERSION:
            raise ValueError(f"Invalid ADAC header: magic={magic!r}, version={version}")
        if n == 0:
            return array("H")
        if nbits == 0:
            raw_slice = payload[ADAC_HEADER_SIZE:]
            if len(raw_slice) != n * 2:
                raise ValueError(f"ADAC raw payload length mismatch: expected {n * 2}, got {len(raw_slice)}")
            return bytes_to_u16_array(raw_slice)
        if nbits not in {1, 2, 3, 4}:
            raise ValueError(f"Unsupported ADAC nbits={nbits}")

        zero_aware = bool(flags & FLAG_ZERO_AWARE)
        block_size = 1 << block_shift
        num_blocks = (n + block_size - 1) // block_size
        num_lanes = (n + 7) // 8

        pos = ADAC_HEADER_SIZE
        sign_mass = payload[pos : pos + n]
        pos += n
        exp_len = num_lanes * nbits
        exp_data = payload[pos : pos + exp_len]
        pos += exp_len
        bb_len = num_blocks * 4
        pos += bb_len  # block_base unused in single-thread sequential Python decode
        invalid_exp = payload[pos : pos + num_exc]
        if len(sign_mass) != n or len(exp_data) != exp_len or len(invalid_exp) != num_exc:
            raise ValueError("Truncated ADAC body streams")

        # Build inverse code -> exponent LUT for fast decoding (code=0 handled specially).
        code_space = 1 << nbits
        code_lut = [0] * code_space
        if zero_aware:
            code_lut[1] = 0
            for c in range(2, code_space):
                code_lut[c] = (base_exp + c - 2) & 0xFF
        else:
            for c in range(1, code_space):
                code_lut[c] = (base_exp + c - 1) & 0xFF

        mask = code_space - 1
        out = array("H", [0]) * n
        exc_cursor = 0

        for lane_idx in range(num_lanes):
            in_off = lane_idx * nbits
            packed = 0
            for b in range(nbits):
                packed = (packed << 8) | exp_data[in_off + b]
            base_i = lane_idx * 8
            lane_end = min(base_i + 8, n)
            for inner in range(lane_end - base_i):
                i = base_i + inner
                code = (packed >> ((7 - inner) * nbits)) & mask
                if code == 0:
                    exp = invalid_exp[exc_cursor]
                    exc_cursor += 1
                else:
                    exp = code_lut[code]
                sm = sign_mass[i]
                out[i] = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)

        if exc_cursor != num_exc:
            raise ValueError(f"Decoded exception count mismatch: {exc_cursor} != {num_exc}")
        return out


@dataclass
class _AdjusterState:
    prior: AdaCodePrior
    step_count: int = 0
    proposals: int = 0
    effective_updates: int = 0


class AdaCodeOnlineAdjuster:
    """Tracks per-operator AdaCode priors across training steps and adapts on drift."""

    def __init__(
        self,
        selector: str = "contiguous_opt",
        update_interval: int = 4,
        outlier_trigger_ratio: float = 0.15,
        block_shift: int = 10,
        fallback_on_expansion: bool = True,
    ) -> None:
        self.codec = AdaCodeCodec(
            selector=selector,
            block_shift=block_shift,
            fallback_on_expansion=fallback_on_expansion,
        )
        self.update_interval = max(1, int(update_interval))
        self.outlier_trigger_ratio = float(outlier_trigger_ratio)
        self._states: dict[str, _AdjusterState] = {}

    def get_state(self, key: str) -> dict[str, Any] | None:
        st = self._states.get(key)
        if st is None:
            return None
        return {
            "nbits": st.prior.nbits,
            "base_exp": st.prior.base_exp,
            "zero_aware": st.prior.zero_aware,
            "codebook_version": st.prior.codebook_version,
            "step_count": st.step_count,
            "proposals": st.proposals,
            "effective_updates": st.effective_updates,
        }

    def encode_step(self, key: str, u16_values: Sequence[int] | array) -> tuple[EncodedBlock, dict[str, Any]]:
        """Encode one step for ``key``, reusing cached prior and updating on interval or spike."""
        st = self._states.get(key)
        if st is None:
            prior = self.codec.fit_prior(u16_values, codebook_version=1)
            st = _AdjusterState(prior=prior, step_count=0, proposals=1, effective_updates=1)
            self._states[key] = st
            block = self.codec.encode(u16_values, prior=st.prior)
            st.step_count += 1
            return block, {"recalibrated": True, "updated": True, "trigger": "init"}

        block = self.codec.encode(u16_values, prior=st.prior)
        st.step_count += 1

        outlier_ratio = float(block.metadata.get("outlier_ratio", 0.0))
        periodic_due = (st.step_count % self.update_interval) == 0
        spike_due = block.raw_fallback or (outlier_ratio > self.outlier_trigger_ratio)

        updated = False
        recalibrated = False
        trigger = "none"
        if periodic_due or spike_due:
            recalibrated = True
            trigger = "spike" if spike_due else "periodic"
            st.proposals += 1
            candidate = self.codec.fit_prior(u16_values, codebook_version=(st.prior.codebook_version + 1) & 0xFF)
            if (
                candidate.nbits != st.prior.nbits
                or candidate.base_exp != st.prior.base_exp
                or candidate.zero_aware != st.prior.zero_aware
            ):
                st.prior = candidate
                st.effective_updates += 1
                updated = True

        return block, {
            "recalibrated": recalibrated,
            "updated": updated,
            "trigger": trigger,
            "outlier_ratio": outlier_ratio,
            "codebook_version": st.prior.codebook_version,
        }

    def decode(self, block: EncodedBlock | bytes) -> array:
        return self.codec.decode(block)
