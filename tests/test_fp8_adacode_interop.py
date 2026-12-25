#!/usr/bin/env python3
"""C++ <-> Python ADF8 v1 bit-exact interoperability tests."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "fp8_adacode"))
import fp8_adacode  # noqa: E402


def find_driver() -> Path:
    env_bin = os.environ.get("TEST_FP8_CODECS_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.exists():
            return p
    for rel in ("native/build-arm64/test_fp8_codecs", "native/build/test_fp8_codecs"):
        p = REPO_ROOT / rel
        if p.exists():
            return p
    raise FileNotFoundError("test_fp8_codecs binary not found; build native targets first")


def make_concentrated(n: int, fmt: str, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    if n == 0:
        return b""
    sign = rng.integers(0, 2, size=n, dtype=np.uint8)
    r = rng.integers(0, 256, size=n, dtype=np.uint8)
    if fmt == "e4m3":
        exp = np.where(r < 170, 7, np.where(r < 215, 6, np.where(r < 240, 8, np.where(r < 250, 0, rng.integers(0, 16, size=n))))).astype(np.uint8)
        mant = rng.integers(0, 8, size=n, dtype=np.uint8)
        return ((sign << 7) | ((exp & 0x0F) << 3) | mant).tobytes()
    else:
        exp = np.where(r < 170, 15, np.where(r < 215, 14, np.where(r < 240, 16, np.where(r < 250, 0, rng.integers(0, 32, size=n))))).astype(np.uint8)
        mant = rng.integers(0, 4, size=n, dtype=np.uint8)
        return ((sign << 7) | ((exp & 0x1F) << 2) | mant).tobytes()


def make_uniform(n: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()


def run_interop() -> None:
    driver = find_driver()
    cases = 0
    lengths = [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 1023, 1024, 1025, 16385]
    selectors = ["contiguous", "zero_aware", "both"]

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_bin = tdp / "in.bin"
        cpp_1t = tdp / "cpp_1t.adf8"
        cpp_4t = tdp / "cpp_4t.adf8"
        py_adf = tdp / "py.adf8"
        out_1t = tdp / "out_1t.bin"
        out_4t = tdp / "out_4t.bin"

        for fmt in ("e4m3", "e5m2"):
            # 1) All 256 byte values + concentrated across all lengths and selectors
            datasets = [("all256", bytes(range(256)))]
            for n in lengths:
                datasets.append((f"conc_{n}", make_concentrated(n, fmt, 100 + n)))
            for n in (64, 4096):
                datasets.append((f"rand_{n}", make_uniform(n, 500 + n)))

            for name, raw in datasets:
                in_bin.write_bytes(raw)
                for sel in selectors:
                    # C++ 1T & 4T encode -> Python decode
                    subprocess.run([str(driver), "--interop-encode", fmt, sel, str(in_bin), str(cpp_1t), "1"], check=True)
                    subprocess.run([str(driver), "--interop-encode", fmt, sel, str(in_bin), str(cpp_4t), "4"], check=True)
                    b1 = cpp_1t.read_bytes()
                    b4 = cpp_4t.read_bytes()
                    assert b1 == b4, f"1T != 4T for {fmt}/{name}/{sel}"
                    dec_py, dec_fmt = fp8_adacode.decode_fp8(b1)
                    assert dec_fmt == fmt, f"fmt mismatch: {dec_fmt} != {fmt}"
                    assert dec_py == raw, f"C++->Py mismatch for {fmt}/{name}/{sel}"

                    # Python encode (exponent mode) -> C++ 1T & 4T decode
                    enc_py = fp8_adacode.encode_fp8(raw, fmt, mode="exponent", selector=sel)
                    py_adf.write_bytes(enc_py.payload)
                    subprocess.run([str(driver), "--interop-decode", str(py_adf), str(out_1t), "1"], check=True)
                    subprocess.run([str(driver), "--interop-decode", str(py_adf), str(out_4t), "4"], check=True)
                    assert out_1t.read_bytes() == raw, f"Py->C++ 1T mismatch for {fmt}/{name}/{sel}"
                    assert out_4t.read_bytes() == raw, f"Py->C++ 4T mismatch for {fmt}/{name}/{sel}"
                    cases += 1

    print(f"PASS: C++ <-> Python ADF8 v1 interop verified across {cases} cases (both directions, 1T & 4T)!")


if __name__ == "__main__":
    run_interop()
