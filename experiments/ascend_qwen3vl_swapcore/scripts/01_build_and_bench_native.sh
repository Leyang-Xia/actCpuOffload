#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="./ascend_native_out"
MARCH_NATIVE=0

usage() {
  cat <<'EOF'
Usage: 01_build_and_bench_native.sh [--output-dir <dir>] [--march-native] [--help]

Configures and builds the C++17 AdaCode library and benchmarks in native/build
(Release), verifies actc_simd_backend, runs ctest, runs bench_phase0, runs the
Python unit test suite, and stores all logs and a summary in --output-dir.

Options:
  --output-dir <dir>   Output directory (default: ./ascend_native_out)
  --march-native       Pass -DACT_CODEC_ENABLE_MARCH_NATIVE=ON to CMake
  -h, --help           Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir)
      if [[ $# -lt 2 ]]; then
        echo "Error: --output-dir requires an argument" >&2
        exit 2
      fi
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --output-dir=*)
      OUTPUT_DIR="${1#*=}"
      shift
      ;;
    --march-native)
      MARCH_NATIVE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR_ABS="$(cd "${OUTPUT_DIR}" && pwd)"

cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

ARCH="$(uname -m 2>/dev/null || echo unknown)"
JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

CMAKE_LOG="${OUTPUT_DIR_ABS}/cmake_configure.log"
BUILD_LOG="${OUTPUT_DIR_ABS}/cmake_build.log"
CTEST_LOG="${OUTPUT_DIR_ABS}/ctest.log"
BENCH_LOG="${OUTPUT_DIR_ABS}/bench_phase0.txt"
UNITTEST_LOG="${OUTPUT_DIR_ABS}/unittest.log"
SUMMARY_TXT="${OUTPUT_DIR_ABS}/native_build_summary.txt"
SUMMARY_JSON="${OUTPUT_DIR_ABS}/native_build_summary.json"

CMAKE_ARGS=(-S native -B native/build -DCMAKE_BUILD_TYPE=Release)
if [[ "${MARCH_NATIVE}" -eq 1 ]]; then
  CMAKE_ARGS+=(-DACT_CODEC_ENABLE_MARCH_NATIVE=ON)
fi

echo "[1/5] Configuring native/build (arch=${ARCH}, march_native=${MARCH_NATIVE})..."
cmake "${CMAKE_ARGS[@]}" 2>&1 | tee "${CMAKE_LOG}"

echo "[2/5] Building native targets (-j ${JOBS})..."
cmake --build native/build -j "${JOBS}" --target \
  act_codec_shared test_adacode test_runtime bench_phase0 bench_adacode bench_compare \
  2>&1 | tee "${BUILD_LOG}"

echo "[3/5] Checking actc_simd_backend via Python..."
SIMD_BACKEND="$(
  PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}" "${PYTHON_BIN}" - <<'PY'
from act_cpu_offload.codecs.native_adacode import load_library, simd_backend_name

lib = load_library()
raw = lib.actc_simd_backend()
raw_name = raw.decode() if raw else "unknown"
api_name = simd_backend_name()
assert raw_name == api_name, f"Mismatch between raw actc_simd_backend ({raw_name}) and simd_backend_name ({api_name})"
print(api_name)
PY
)"
echo "Detected actc_simd_backend: ${SIMD_BACKEND}"

SIMD_WARNING=""
if [[ "${ARCH}" == "aarch64" || "${ARCH}" == "arm64" ]] && [[ "${SIMD_BACKEND}" != "ARM64-NEON" ]]; then
  SIMD_WARNING="WARNING: host arch is ${ARCH}, expected actc_simd_backend=ARM64-NEON but got ${SIMD_BACKEND}"
  echo "${SIMD_WARNING}" >&2
fi

echo "[4/5] Running CTest and bench_phase0..."
CTEST_STATUS=0
set +e
ctest --test-dir native/build --output-on-failure 2>&1 | tee "${CTEST_LOG}"
CTEST_STATUS=${PIPESTATUS[0]}
set -e

BENCH_STATUS=0
set +e
./native/build/bench_phase0 2>&1 | tee "${BENCH_LOG}"
BENCH_STATUS=${PIPESTATUS[0]}
set -e

echo "[5/5] Running Python unit tests..."
UNITTEST_STATUS=0
set +e
PYTHONPATH="${REPO_ROOT}/src" "${PYTHON_BIN}" -m unittest discover -s tests -q 2>&1 | tee "${UNITTEST_LOG}"
UNITTEST_STATUS=${PIPESTATUS[0]}
set -e

REPO_ROOT_ENV="${REPO_ROOT}" \
OUTPUT_DIR_ENV="${OUTPUT_DIR_ABS}" \
ARCH_ENV="${ARCH}" \
MARCH_NATIVE_ENV="${MARCH_NATIVE}" \
SIMD_BACKEND_ENV="${SIMD_BACKEND}" \
SIMD_WARNING_ENV="${SIMD_WARNING}" \
CTEST_STATUS_ENV="${CTEST_STATUS}" \
BENCH_STATUS_ENV="${BENCH_STATUS}" \
UNITTEST_STATUS_ENV="${UNITTEST_STATUS}" \
"${PYTHON_BIN}" - <<'PY'
import json
import os
from datetime import datetime, timezone
from pathlib import Path

out_dir = Path(os.environ["OUTPUT_DIR_ENV"])
summary = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "repo_root": os.environ["REPO_ROOT_ENV"],
    "arch": os.environ["ARCH_ENV"],
    "march_native": bool(int(os.environ["MARCH_NATIVE_ENV"])),
    "simd_backend": os.environ["SIMD_BACKEND_ENV"],
    "simd_warning": os.environ["SIMD_WARNING_ENV"] or None,
    "ctest_returncode": int(os.environ["CTEST_STATUS_ENV"]),
    "bench_phase0_returncode": int(os.environ["BENCH_STATUS_ENV"]),
    "unittest_returncode": int(os.environ["UNITTEST_STATUS_ENV"]),
    "all_passed": (
        int(os.environ["CTEST_STATUS_ENV"]) == 0
        and int(os.environ["BENCH_STATUS_ENV"]) == 0
        and int(os.environ["UNITTEST_STATUS_ENV"]) == 0
    ),
    "artifacts": {
        "cmake_configure_log": str(out_dir / "cmake_configure.log"),
        "cmake_build_log": str(out_dir / "cmake_build.log"),
        "ctest_log": str(out_dir / "ctest.log"),
        "bench_phase0": str(out_dir / "bench_phase0.txt"),
        "unittest_log": str(out_dir / "unittest.log"),
    },
}

(out_dir / "native_build_summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)

lines = [
    "=== Native Build & Bench Summary ===",
    f"Timestamp (UTC): {summary['timestamp_utc']}",
    f"Architecture:    {summary['arch']}",
    f"march=native:    {summary['march_native']}",
    f"SIMD Backend:    {summary['simd_backend']}",
    f"SIMD Warning:    {summary['simd_warning'] or 'none'}",
    f"CTest rc:        {summary['ctest_returncode']}",
    f"bench_phase0 rc: {summary['bench_phase0_returncode']}",
    f"unittest rc:     {summary['unittest_returncode']}",
    f"All Passed:      {summary['all_passed']}",
    "",
    "Artifacts:",
]
for k, v in summary["artifacts"].items():
    lines.append(f"  - {k}: {v}")

(out_dir / "native_build_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

cat "${SUMMARY_TXT}"

if [[ "${CTEST_STATUS}" -ne 0 ]] || [[ "${BENCH_STATUS}" -ne 0 ]] || [[ "${UNITTEST_STATUS}" -ne 0 ]]; then
  exit 1
fi
