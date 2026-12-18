"""ctypes bridge to the C++ AdaCode library in ``native/src/adacode.cpp``."""

from __future__ import annotations

from array import array
import ctypes
import os
from pathlib import Path
import struct
import sys
from typing import Sequence

from .adacode import ADAC_HEADER_FMT, ADAC_HEADER_SIZE, ADAC_MAGIC
from .base import EncodedBlock

_SELECTORS = {"adacode_topk": 0, "contiguous_opt": 1, "zero_aware": 2}
_LIB: ctypes.CDLL | None = None
_LIB_NAMES = ("libact_codec.so", "libact_codec.dylib")


class ActcPrior(ctypes.Structure):
    """C-ABI mirror of ``ActcPrior`` in ``native/src/adacode_capi.cpp``."""

    _fields_ = [
        ("nbits", ctypes.c_uint8),
        ("base_exp", ctypes.c_uint8),
        ("zero_aware", ctypes.c_uint8),
        ("codebook_version", ctypes.c_uint8),
    ]


class ActcEncodeMeta(ctypes.Structure):
    """C-ABI mirror of ``ActcEncodeMeta`` in ``native/src/adacode_capi.cpp``."""

    _fields_ = [
        ("written_bytes", ctypes.c_size_t),
        ("num_exceptions", ctypes.c_uint32),
        ("nbits", ctypes.c_uint8),
        ("base_exp", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("codebook_version", ctypes.c_uint8),
        ("raw_fallback", ctypes.c_uint8),
        ("overflowed", ctypes.c_uint8),
    ]


def _candidate_libraries() -> list[Path]:
    candidates: list[Path] = []
    env_val = os.environ.get("ACT_CODEC_LIB_PATH", "").strip()
    if env_val:
        env_path = Path(env_val).expanduser()
        if env_path.is_dir():
            for name in _LIB_NAMES:
                candidates.append(env_path / name)
        else:
            candidates.append(env_path)

    here = Path(__file__).resolve()
    for base in (here.parent, here.parents[1]):
        for name in _LIB_NAMES:
            candidates.append(base / name)

    if len(here.parents) > 3:
        build = here.parents[3] / "native" / "build"
        for subdir in (build, build / "Release"):
            for name in _LIB_NAMES:
                candidates.append(subdir / name)

    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        if path not in seen:
            seen.add(path)
            deduped.append(path)
    return deduped


def reset_library_cache() -> None:
    """Clear the cached shared-library handle and runtime C-ABI binding flag."""
    global _LIB
    _LIB = None
    runtime_mod = sys.modules.get("act_cpu_offload.codecs.native_runtime")
    if runtime_mod is not None and hasattr(runtime_mod, "_RUNTIME_BOUND"):
        runtime_mod._RUNTIME_BOUND = False


def load_library() -> ctypes.CDLL:
    """Load the shared AdaCode library, building nothing implicitly."""
    global _LIB
    if _LIB is not None:
        return _LIB
    candidates = _candidate_libraries()
    for path in candidates:
        if path.is_file():
            lib = ctypes.CDLL(str(path))
            break
    else:
        searched = ", ".join(str(path) for path in candidates)
        raise OSError(
            "C++ AdaCode library was not found. Build it with: "
            "cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release && "
            "cmake --build native/build -j --target act_codec_shared "
            "(or set ACT_CODEC_LIB_PATH). "
            f"Looked in {searched}"
        )
    lib.actc_simd_backend.argtypes = []
    lib.actc_simd_backend.restype = ctypes.c_char_p
    lib.actc_encode.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.actc_encode.restype = ctypes.c_size_t
    lib.actc_decode.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.actc_decode.restype = ctypes.c_size_t
    if hasattr(lib, "actc_fit_prior_sampled"):
        lib.actc_fit_prior_sampled.argtypes = [
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint8,
            ctypes.c_size_t,
        ]
        lib.actc_fit_prior_sampled.restype = ActcPrior
    if hasattr(lib, "actc_encode_with_prior"):
        lib.actc_encode_with_prior.argtypes = [
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ActcPrior),
            ctypes.c_int,
            ctypes.POINTER(ActcEncodeMeta),
        ]
        lib.actc_encode_with_prior.restype = ctypes.c_size_t
    if hasattr(lib, "actc_decode_ex"):
        lib.actc_decode_ex.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.actc_decode_ex.restype = ctypes.c_size_t
    _LIB = lib
    return lib


def simd_backend_name() -> str:
    raw = load_library().actc_simd_backend()
    return raw.decode() if raw else "unknown"


class NativeAdaCodeCodec:
    """AdaCode codec whose encode and decode run in the C++ library."""

    name = "adacode-cpp"

    def __init__(
        self,
        selector: str = "contiguous_opt",
        block_shift: int = 10,
        threads: int = 0,
    ) -> None:
        if selector not in _SELECTORS:
            raise ValueError(f"Unsupported selector: {selector!r}")
        if block_shift < 3 or block_shift > 20:
            raise ValueError(f"block_shift must be in [3, 20], got {block_shift}")
        self.selector = selector
        self.block_shift = block_shift
        self.threads = threads
        self._lib = load_library()
        self.simd_backend = simd_backend_name()

    def _parse_encoded_block(self, payload: bytes, count: int) -> EncodedBlock:
        magic, _version, nbits, _flags, base_exp, cb_ver, block_shift, _pad, elements, exceptions = struct.unpack(
            ADAC_HEADER_FMT, payload[:ADAC_HEADER_SIZE]
        )
        if magic != ADAC_MAGIC:
            raise RuntimeError("C++ AdaCode encode did not emit an ADAC header")
        return EncodedBlock(
            codec_name=self.name,
            payload=payload,
            raw_bytes=count * 2,
            num_elements=count,
            codebook_version=int(cb_ver),
            raw_fallback=int(nbits) == 0,
            metadata={
                "selector": self.selector,
                "nbits": int(nbits),
                "base_exp": int(base_exp),
                "num_exceptions": int(exceptions),
                "block_shift": int(block_shift),
                "num_elements": int(elements),
                "simd_backend": self.simd_backend,
            },
        )

    def encode(self, u16_values: Sequence[int] | array, *, prior: object = None) -> EncodedBlock:
        del prior  # The C++ entry fits its own prior from this buffer.
        values = u16_values if isinstance(u16_values, array) and u16_values.typecode == "H" else array("H", u16_values)
        count = len(values)
        capacity = ADAC_HEADER_SIZE + count * 2
        encoded = bytearray(capacity)
        written = int(
            self._lib.actc_encode(
                (ctypes.c_uint16 * count).from_buffer(values) if count else None,
                count,
                (ctypes.c_uint8 * capacity).from_buffer(encoded),
                capacity,
                _SELECTORS[self.selector],
                self.block_shift,
                self.threads,
            )
        )
        if written < ADAC_HEADER_SIZE:
            raise RuntimeError("C++ AdaCode encode returned a short payload")
        return self._parse_encoded_block(bytes(encoded[:written]), count)

    def encode_from_ptr(self, data_ptr: int, count: int) -> EncodedBlock:
        """Encode contiguous uint16/BF16 host memory without intermediate Python array copies."""
        if sys.byteorder != "little":  # pragma: no cover - CUDA hosts are little endian
            raise RuntimeError("encode_from_ptr requires little-endian host memory")
        count = int(count)
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        capacity = ADAC_HEADER_SIZE + count * 2
        encoded = bytearray(capacity)
        src_ptr = ctypes.cast(int(data_ptr), ctypes.POINTER(ctypes.c_uint16)) if count else None
        dst_buf = (ctypes.c_uint8 * capacity).from_buffer(encoded)
        written = int(
            self._lib.actc_encode(
                src_ptr,
                count,
                dst_buf,
                capacity,
                _SELECTORS[self.selector],
                self.block_shift,
                self.threads,
            )
        )
        if written < ADAC_HEADER_SIZE:
            raise RuntimeError("C++ AdaCode encode returned a short payload")
        return self._parse_encoded_block(bytes(encoded[:written]), count)

    def decode(self, block: EncodedBlock | bytes) -> array:
        payload = block.payload if isinstance(block, EncodedBlock) else block
        if len(payload) < ADAC_HEADER_SIZE:
            raise RuntimeError("ADAC payload is shorter than the header")
        count = struct.unpack_from("<I", payload, 12)[0]
        decoded = array("H", [0]) * count
        source = bytearray(payload)
        got = int(
            self._lib.actc_decode(
                (ctypes.c_uint8 * len(source)).from_buffer(source),
                len(source),
                (ctypes.c_uint16 * count).from_buffer(decoded) if count else None,
                count,
                self.threads,
            )
        )
        if got != count:
            raise RuntimeError(f"C++ AdaCode decode returned {got} values, expected {count}")
        return decoded

    def decode_into_ptr(self, block: EncodedBlock | bytes, out_ptr: int, count: int) -> int:
        """Decode an ADAC block directly into preallocated uint16/BF16 host memory."""
        if sys.byteorder != "little":  # pragma: no cover - CUDA hosts are little endian
            raise RuntimeError("decode_into_ptr requires little-endian host memory")
        payload = block.payload if isinstance(block, EncodedBlock) else block
        if len(payload) < ADAC_HEADER_SIZE:
            raise RuntimeError("ADAC payload is shorter than the header")
        expected_count = int(struct.unpack_from("<I", payload, 12)[0])
        count = int(count)
        if expected_count != count:
            raise RuntimeError(f"ADAC payload element count {expected_count} does not match expected {count}")
        if count == 0:
            return 0
        payload_ref = ctypes.c_char_p(payload)
        src_ptr = ctypes.cast(payload_ref, ctypes.POINTER(ctypes.c_uint8))
        dst_ptr = ctypes.cast(int(out_ptr), ctypes.POINTER(ctypes.c_uint16))
        got = int(self._lib.actc_decode(src_ptr, len(payload), dst_ptr, count, self.threads))
        del payload_ref
        if got != count:
            raise RuntimeError(f"C++ AdaCode decode returned {got} values, expected {count}")
        return got

    def fit_prior_sampled(
        self,
        data_ptr: int,
        count: int,
        *,
        sample_stride: int = 32,
        codebook_version: int = 1,
    ) -> ActcPrior:
        """Fit a reusable ``ActcPrior`` using strided cache-line sampling."""
        src_ptr = ctypes.cast(int(data_ptr), ctypes.POINTER(ctypes.c_uint16)) if count else None
        return self._lib.actc_fit_prior_sampled(
            src_ptr,
            int(count),
            _SELECTORS[self.selector],
            0,
            int(codebook_version) & 0xFF,
            int(sample_stride),
        )

    def encode_ptr_into(
        self,
        data_ptr: int,
        count: int,
        out_ptr: int,
        out_cap: int,
        *,
        prior: ActcPrior | None = None,
        use_nt_stores: bool = False,
    ) -> tuple[int, ActcEncodeMeta]:
        """Zero-copy 1-pass encode directly into a preallocated host buffer."""
        count = int(count)
        src_ptr = ctypes.cast(int(data_ptr), ctypes.POINTER(ctypes.c_uint16)) if count else None
        dst_ptr = ctypes.cast(int(out_ptr), ctypes.POINTER(ctypes.c_uint8))
        prior_ptr = ctypes.byref(prior) if prior is not None else None
        meta = ActcEncodeMeta()
        written = int(
            self._lib.actc_encode_with_prior(
                src_ptr,
                count,
                dst_ptr,
                int(out_cap),
                _SELECTORS[self.selector],
                self.block_shift,
                self.threads,
                prior_ptr,
                1 if use_nt_stores else 0,
                ctypes.byref(meta),
            )
        )
        return written, meta

    def decode_ptr_into(
        self,
        in_ptr: int,
        in_size: int,
        out_ptr: int,
        count: int,
        *,
        use_nt_stores: bool = False,
    ) -> int:
        """Zero-copy decode directly from an address pointer into preallocated host memory."""
        count = int(count)
        if count == 0:
            return 0
        src_ptr = ctypes.cast(int(in_ptr), ctypes.POINTER(ctypes.c_uint8))
        dst_ptr = ctypes.cast(int(out_ptr), ctypes.POINTER(ctypes.c_uint16))
        got = int(
            self._lib.actc_decode_ex(
                src_ptr,
                int(in_size),
                dst_ptr,
                count,
                self.threads,
                1 if use_nt_stores else 0,
            )
        )
        if got != count:
            raise RuntimeError(f"C++ AdaCode decode returned {got} values, expected {count}")
        return got
