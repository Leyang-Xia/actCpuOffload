#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="./ascend_preflight_out"

usage() {
  cat <<'EOF'
Usage: 00_preflight_env.sh [--output-dir <dir>] [--help]

Safely probes OS/kernel, CPU/NUMA/cache, RAM, ulimit -l (memlock), toolchain
(g++/cmake), Ascend NPU/CANN environment, and Python/torch/torch_npu/mindspeed_mm
paths without failing on missing optional tools or macOS hosts.

Options:
  --output-dir <dir>   Output directory (default: ./ascend_preflight_out)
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
TXT_REPORT="${OUTPUT_DIR_ABS}/preflight_report.txt"
JSON_REPORT="${OUTPUT_DIR_ABS}/preflight_report.json"

PYTHON_BIN=""
if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
fi

{
  echo "========================================================================"
  echo "Ascend 910B + Kunpeng ARM64 SwapCore Preflight Report"
  echo "Timestamp (UTC): $(date -u +"%Y-%m-%dT%H:%M:%SZ" 2>/dev/null || date)"
  echo "Repo Root:       ${REPO_ROOT}"
  echo "Output Dir:      ${OUTPUT_DIR_ABS}"
  echo "========================================================================"
  echo ""

  echo "[1] OS & Kernel"
  echo "uname -a: $(uname -a 2>/dev/null || echo 'unavailable')"
  echo "uname -m: $(uname -m 2>/dev/null || echo 'unavailable')"
  if [[ -r /etc/os-release ]]; then
    echo "--- /etc/os-release ---"
    cat /etc/os-release || true
  elif command -v sw_vers >/dev/null 2>&1; then
    echo "--- sw_vers ---"
    sw_vers || true
  fi
  echo ""

  echo "[2] CPU, NUMA & Cache"
  if command -v lscpu >/dev/null 2>&1; then
    echo "--- lscpu ---"
    lscpu || echo "lscpu failed"
  else
    echo "lscpu: not found"
    if command -v sysctl >/dev/null 2>&1; then
      echo "macOS sysctl CPU:"
      sysctl -n machdep.cpu.brand_string hw.ncpu hw.physicalcpu hw.logicalcpu 2>/dev/null || true
    elif [[ -r /proc/cpuinfo ]]; then
      grep -E '^(processor|model name|CPU architecture|Hardware)' /proc/cpuinfo 2>/dev/null | head -n 32 || true
    fi
  fi
  echo ""
  if command -v numactl >/dev/null 2>&1; then
    echo "--- numactl --hardware ---"
    numactl --hardware 2>&1 || echo "numactl --hardware unavailable in current container"
  else
    echo "numactl: not found"
  fi
  echo ""
  if [[ -d /sys/devices/system/cpu/cpu0/cache ]]; then
    echo "--- /sys/devices/system/cpu/cpu0/cache ---"
    for idx_dir in /sys/devices/system/cpu/cpu0/cache/index*; do
      if [[ -d "${idx_dir}" ]]; then
        idx_name="$(basename "${idx_dir}")"
        lvl="$(cat "${idx_dir}/level" 2>/dev/null || echo '?')"
        ctype="$(cat "${idx_dir}/type" 2>/dev/null || echo '?')"
        csize="$(cat "${idx_dir}/size" 2>/dev/null || echo '?')"
        cline="$(cat "${idx_dir}/coherency_line_size" 2>/dev/null || echo '?')"
        echo "  ${idx_name}: level=${lvl} type=${ctype} size=${csize} line=${cline}B"
      fi
    done
  else
    echo "/sys/devices/system/cpu/cpu0/cache: unavailable (non-Linux or virtualized sysfs)"
  fi
  echo ""

  echo "[3] Memory & Limits (ulimit -l / memlock)"
  if command -v free >/dev/null 2>&1; then
    echo "--- free -h ---"
    free -h || true
  elif [[ -r /proc/meminfo ]]; then
    grep -E '^(MemTotal|MemFree|MemAvailable):' /proc/meminfo 2>/dev/null || true
  elif command -v sysctl >/dev/null 2>&1; then
    mem_bytes="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
    echo "hw.memsize: ${mem_bytes} bytes"
  fi
  echo "ulimit -l (max locked memory): $(ulimit -l 2>/dev/null || echo 'unavailable')"
  echo "--- ulimit -a ---"
  ulimit -a 2>/dev/null || true
  echo ""

  echo "[4] Native Build Toolchain"
  if command -v g++ >/dev/null 2>&1; then
    echo "g++: $(g++ --version 2>/dev/null | head -n 1 || echo 'unavailable')"
  else
    echo "g++: not found"
  fi
  if command -v cmake >/dev/null 2>&1; then
    echo "cmake: $(cmake --version 2>/dev/null | head -n 1 || echo 'unavailable')"
  else
    echo "cmake: not found"
  fi
  if command -v ldd >/dev/null 2>&1; then
    echo "ldd: $(ldd --version 2>/dev/null | head -n 1 || echo 'unavailable')"
  fi
  echo ""

  echo "[5] Ascend NPU & CANN Environment"
  echo "ASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME:-<unset>}"
  echo "ASCEND_OPP_PATH=${ASCEND_OPP_PATH:-<unset>}"
  echo "ASCEND_AICPU_PATH=${ASCEND_AICPU_PATH:-<unset>}"
  echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<unset>}"
  echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-<unset>}"
  echo "ACT_CODEC_LIB_PATH=${ACT_CODEC_LIB_PATH:-<unset>}"
  echo "LOCAL_WORLD_SIZE=${LOCAL_WORLD_SIZE:-<unset>} WORLD_SIZE=${WORLD_SIZE:-<unset>} RANK=${RANK:-<unset>}"
  if command -v npu-smi >/dev/null 2>&1; then
    echo "--- npu-smi info ---"
    npu-smi info 2>&1 || echo "npu-smi info failed"
  else
    echo "npu-smi: not found"
  fi
  echo ""

  echo "[6] Python & ML Packages"
  if [[ -n "${PYTHON_BIN}" ]]; then
    echo "python: ${PYTHON_BIN} ($(${PYTHON_BIN} --version 2>&1 || true))"
    REPO_ROOT_ENV="${REPO_ROOT}" "${PYTHON_BIN}" - <<'PY' || true
import importlib
import importlib.util
import os
import sys
from pathlib import Path

repo_root = Path(os.environ["REPO_ROOT_ENV"])
src_dir = str(repo_root / "src")
added_src = False
if importlib.util.find_spec("act_cpu_offload") is None and src_dir not in sys.path:
    sys.path.insert(0, src_dir)
    added_src = True

for mod_name in ("torch", "torch_npu", "mindspeed_mm", "act_cpu_offload"):
    try:
        mod = importlib.import_module(mod_name)
        ver = getattr(mod, "__version__", "unknown")
        loc = getattr(mod, "__file__", "namespace/unknown")
        extra = ""
        if mod_name == "torch":
            cuda_ok = bool(getattr(getattr(mod, "cuda", None), "is_available", lambda: False)())
            npu_mod = getattr(mod, "npu", None)
            npu_ok = bool(npu_mod.is_available()) if npu_mod is not None and hasattr(npu_mod, "is_available") else False
            extra = f" cuda_available={cuda_ok} npu_available={npu_ok}"
        if mod_name == "act_cpu_offload" and added_src:
            extra = " (imported via repo src/ fallback)"
        print(f"  {mod_name}: version={ver} __file__={loc}{extra}")
    except Exception as exc:
        print(f"  {mod_name}: NOT AVAILABLE ({type(exc).__name__}: {exc})")
PY
  else
    echo "python3/python: not found"
  fi
} > "${TXT_REPORT}"

if [[ -n "${PYTHON_BIN}" ]]; then
  REPO_ROOT_ENV="${REPO_ROOT}" JSON_OUT_ENV="${JSON_REPORT}" "${PYTHON_BIN}" - <<'PY'
import importlib
import importlib.util
import json
import os
import platform
import resource
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def run_cmd(args: list[str], timeout_s: float = 10.0) -> dict:
    exe = shutil.which(args[0])
    if exe is None:
        return {"available": False, "returncode": None, "stdout": "", "stderr": ""}
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout_s, check=False)
        return {
            "available": True,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:
        return {"available": True, "returncode": -1, "stdout": "", "stderr": str(exc)}


def read_text_safe(path: Path) -> str | None:
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    return None


def read_cpu_cache_info() -> list[dict]:
    cache_root = Path("/sys/devices/system/cpu/cpu0/cache")
    if not cache_root.is_dir():
        return []
    entries = []
    for idx_dir in sorted(cache_root.glob("index*")):
        if not idx_dir.is_dir():
            continue
        entries.append(
            {
                "index": idx_dir.name,
                "level": read_text_safe(idx_dir / "level"),
                "type": read_text_safe(idx_dir / "type"),
                "size": read_text_safe(idx_dir / "size"),
                "coherency_line_size": read_text_safe(idx_dir / "coherency_line_size"),
            }
        )
    return entries


def read_memory_info() -> dict:
    free_h = run_cmd(["free", "-h"])
    mem_total_bytes = None
    mem_available_bytes = None
    meminfo = read_text_safe(Path("/proc/meminfo"))
    if meminfo:
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    mem_total_bytes = int(parts[1]) * 1024
            elif line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    mem_available_bytes = int(parts[1]) * 1024
    elif sys.platform == "darwin":
        res = run_cmd(["sysctl", "-n", "hw.memsize"])
        if res["returncode"] == 0 and res["stdout"].isdigit():
            mem_total_bytes = int(res["stdout"])

    try:
        soft_l, hard_l = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        memlock = {
            "soft": "unlimited" if soft_l == resource.RLIM_INFINITY else soft_l,
            "hard": "unlimited" if hard_l == resource.RLIM_INFINITY else hard_l,
        }
    except Exception:
        memlock = {"soft": "unknown", "hard": "unknown"}

    return {
        "ram_total_bytes": mem_total_bytes,
        "ram_available_bytes": mem_available_bytes,
        "free_h": free_h["stdout"] if free_h["available"] else None,
        "memlock_ulimit": memlock,
    }


def probe_packages(repo_root: Path) -> dict:
    src_dir = str(repo_root / "src")
    act_source = "site-packages"
    if importlib.util.find_spec("act_cpu_offload") is None and src_dir not in sys.path:
        sys.path.insert(0, src_dir)
        act_source = "repo_src"

    out = {}
    for name in ("torch", "torch_npu", "mindspeed_mm", "act_cpu_offload"):
        info: dict = {"installed": False, "version": None, "file": None, "error": None}
        try:
            mod = importlib.import_module(name)
            info["installed"] = True
            info["version"] = str(getattr(mod, "__version__", "unknown"))
            info["file"] = getattr(mod, "__file__", None)
            if name == "torch":
                cuda_mod = getattr(mod, "cuda", None)
                info["cuda_available"] = bool(cuda_mod.is_available()) if cuda_mod is not None and hasattr(cuda_mod, "is_available") else False
                npu_mod = getattr(mod, "npu", None)
                info["npu_available"] = bool(npu_mod.is_available()) if npu_mod is not None and hasattr(npu_mod, "is_available") else False
                if info["npu_available"] and hasattr(npu_mod, "device_count"):
                    try:
                        info["npu_count"] = int(npu_mod.device_count())
                    except Exception:
                        info["npu_count"] = None
            elif name == "mindspeed_mm" and info["file"]:
                pkg_parent = Path(info["file"]).resolve().parent.parent
                git_res = run_cmd(["git", "-C", str(pkg_parent), "rev-parse", "HEAD"])
                info["git_commit"] = git_res["stdout"] if git_res["returncode"] == 0 else None
            elif name == "act_cpu_offload":
                info["import_source"] = act_source
                try:
                    from act_cpu_offload.codecs.native_adacode import simd_backend_name

                    info["simd_backend"] = simd_backend_name()
                except Exception as exc:
                    info["simd_backend"] = None
                    info["simd_probe_error"] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            info["error"] = f"{type(exc).__name__}: {exc}"
        out[name] = info
    return out


repo_root = Path(os.environ["REPO_ROOT_ENV"])
json_out = Path(os.environ["JSON_OUT_ENV"])

lscpu_res = run_cmd(["lscpu"])
numa_res = run_cmd(["numactl", "--hardware"])
npu_smi_res = run_cmd(["npu-smi", "info"])
gxx_res = run_cmd(["g++", "--version"])
cmake_res = run_cmd(["cmake", "--version"])
ldd_res = run_cmd(["ldd", "--version"])

cpu_model = None
if lscpu_res["available"] and lscpu_res["stdout"]:
    for line in lscpu_res["stdout"].splitlines():
        if line.lower().startswith("model name:"):
            cpu_model = line.split(":", 1)[1].strip()
            break
if cpu_model is None and sys.platform == "darwin":
    brand = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    if brand["returncode"] == 0 and brand["stdout"]:
        cpu_model = brand["stdout"]

report = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "hostname": socket.gethostname(),
    "repo_root": str(repo_root),
    "os": {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "os_release": read_text_safe(Path("/etc/os-release")),
    },
    "cpu": {
        "machine": platform.machine(),
        "cpu_count_os": os.cpu_count(),
        "model": cpu_model,
        "lscpu_available": lscpu_res["available"],
        "lscpu_raw": lscpu_res["stdout"] if lscpu_res["available"] else None,
        "numa_available": numa_res["available"],
        "numa_hardware": numa_res["stdout"] if numa_res["available"] else None,
        "cache_info": read_cpu_cache_info(),
    },
    "memory": read_memory_info(),
    "toolchain": {
        "gxx_available": gxx_res["available"],
        "gxx_version": gxx_res["stdout"].splitlines()[0] if gxx_res["stdout"] else None,
        "cmake_available": cmake_res["available"],
        "cmake_version": cmake_res["stdout"].splitlines()[0] if cmake_res["stdout"] else None,
        "glibc_version": ldd_res["stdout"].splitlines()[0] if ldd_res["stdout"] else None,
    },
    "ascend": {
        "npu_smi_available": npu_smi_res["available"],
        "npu_smi_returncode": npu_smi_res["returncode"],
        "npu_smi_info": npu_smi_res["stdout"] if npu_smi_res["available"] else None,
        "env": {
            "ASCEND_TOOLKIT_HOME": os.environ.get("ASCEND_TOOLKIT_HOME"),
            "ASCEND_OPP_PATH": os.environ.get("ASCEND_OPP_PATH"),
            "ASCEND_AICPU_PATH": os.environ.get("ASCEND_AICPU_PATH"),
            "ASCEND_HOME_PATH": os.environ.get("ASCEND_HOME_PATH"),
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
            "ACT_CODEC_LIB_PATH": os.environ.get("ACT_CODEC_LIB_PATH"),
            "LOCAL_WORLD_SIZE": os.environ.get("LOCAL_WORLD_SIZE"),
            "WORLD_SIZE": os.environ.get("WORLD_SIZE"),
            "RANK": os.environ.get("RANK"),
        },
    },
    "python": {
        "executable": sys.executable,
        "version": platform.python_version(),
        "packages": probe_packages(repo_root),
    },
}

json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY
fi

echo "Preflight report written:"
echo "  TXT : ${TXT_REPORT}"
echo "  JSON: ${JSON_REPORT}"
