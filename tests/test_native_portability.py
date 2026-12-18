"""Portability tests for Kunpeng ARM64 / Linux Ascend CANN + Python 3.10+ packaging."""

from __future__ import annotations

from array import array
import ctypes
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

from act_cpu_offload import cli
from act_cpu_offload.codecs import native_adacode
from act_cpu_offload.codecs.native_adacode import (
    ADAC_HEADER_SIZE,
    ActcPrior,
    NativeAdaCodeCodec,
    _candidate_libraries,
    load_library,
    reset_library_cache,
    simd_backend_name,
)
from act_cpu_offload.simulator.config import PlatformConfig, PolicyConfig
from act_cpu_offload.simulator.engine import simulate_trace
from act_cpu_offload.traces.synthetic import generate_lifecycle_trace, generate_synthetic_bf16_tensor

REPO_ROOT = Path(__file__).resolve().parents[1]


def _read_requires_python(pyproject_path: Path) -> str:
    text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:
        match = re.search(r'(?m)^requires-python\s*=\s*"([^"]+)"\s*$', text)
        if not match:
            raise AssertionError("requires-python not found in pyproject.toml")
        return match.group(1)
    data = tomllib.loads(text)
    return str(data["project"]["requires-python"])


class TestNativePortability(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_env = os.environ.get("ACT_CODEC_LIB_PATH")
        os.environ.pop("ACT_CODEC_LIB_PATH", None)
        reset_library_cache()

    def tearDown(self) -> None:
        if self._orig_env is None:
            os.environ.pop("ACT_CODEC_LIB_PATH", None)
        else:
            os.environ["ACT_CODEC_LIB_PATH"] = self._orig_env
        reset_library_cache()

    def test_candidate_libraries_env_and_fallback_order(self) -> None:
        here = Path(native_adacode.__file__).resolve()
        expected_fallback = [
            here.parent / "libact_codec.so",
            here.parent / "libact_codec.dylib",
            here.parents[1] / "libact_codec.so",
            here.parents[1] / "libact_codec.dylib",
            REPO_ROOT / "native" / "build" / "libact_codec.so",
            REPO_ROOT / "native" / "build" / "libact_codec.dylib",
            REPO_ROOT / "native" / "build" / "Release" / "libact_codec.so",
            REPO_ROOT / "native" / "build" / "Release" / "libact_codec.dylib",
        ]
        self.assertEqual(_candidate_libraries(), expected_fallback)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_dir = Path(tmpdir)
            os.environ["ACT_CODEC_LIB_PATH"] = str(tmp_dir)
            dir_candidates = _candidate_libraries()
            self.assertEqual(
                dir_candidates[:2],
                [tmp_dir / "libact_codec.so", tmp_dir / "libact_codec.dylib"],
            )
            self.assertEqual(dir_candidates[2:], expected_fallback)

            custom_file = tmp_dir / "custom_adacode.so"
            os.environ["ACT_CODEC_LIB_PATH"] = str(custom_file)
            file_candidates = _candidate_libraries()
            self.assertEqual(file_candidates[0], custom_file)
            self.assertEqual(file_candidates[1:], expected_fallback)

    def test_act_codec_lib_path_load_and_reset_library_cache(self) -> None:
        base_lib = load_library()
        orig_lib_path = Path(base_lib._name).resolve()
        self.assertTrue(orig_lib_path.is_file())

        import act_cpu_offload.codecs.native_runtime as native_runtime
        from act_cpu_offload.codecs.native_runtime import NativeHostStore

        store = NativeHostStore(num_workers=1)
        try:
            self.assertTrue(native_runtime._RUNTIME_BOUND)
        finally:
            store.close()

        reset_library_cache()
        self.assertIsNone(native_adacode._LIB)
        self.assertFalse(native_runtime._RUNTIME_BOUND)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_dir = Path(tmpdir)

            # 1) File path override via ACT_CODEC_LIB_PATH
            file_override = tmp_dir / f"custom_lib{orig_lib_path.suffix}"
            shutil.copy2(orig_lib_path, file_override)
            os.environ["ACT_CODEC_LIB_PATH"] = str(file_override)
            reset_library_cache()
            loaded_file = load_library()
            self.assertEqual(Path(loaded_file._name).resolve(), file_override.resolve())
            backend = simd_backend_name()
            self.assertIn(backend, {"ARM64-NEON", "x86-AVX2", "x86-SSSE3", "Scalar"})

            # Verify NativeAdaCodeCodec zero-copy methods and NativeHostStore after cache reset.
            codec = NativeAdaCodeCodec(selector="contiguous_opt", block_shift=10, threads=1)
            self.assertEqual(codec.simd_backend, backend)
            src = generate_synthetic_bf16_tensor("rmsnorm", 4096, seed=7)
            src_arr = (ctypes.c_uint16 * len(src)).from_buffer(src)
            src_ptr = ctypes.addressof(src_arr)
            prior = codec.fit_prior_sampled(src_ptr, len(src), sample_stride=32, codebook_version=2)
            self.assertIsInstance(prior, ActcPrior)

            out_cap = ADAC_HEADER_SIZE + len(src) * 2
            enc_buf = (ctypes.c_uint8 * out_cap)()
            written, meta = codec.encode_ptr_into(
                src_ptr,
                len(src),
                ctypes.addressof(enc_buf),
                out_cap,
                prior=prior,
            )
            self.assertGreaterEqual(written, ADAC_HEADER_SIZE)
            self.assertEqual(meta.overflowed, 0)

            dec_buf = array("H", [0]) * len(src)
            dec_arr = (ctypes.c_uint16 * len(src)).from_buffer(dec_buf)
            got = codec.decode_ptr_into(
                ctypes.addressof(enc_buf),
                written,
                ctypes.addressof(dec_arr),
                len(src),
            )
            self.assertEqual(got, len(src))
            self.assertEqual(dec_buf, src)

            rebound_store = NativeHostStore(num_workers=1)
            try:
                self.assertTrue(native_runtime._RUNTIME_BOUND)
            finally:
                rebound_store.close()

            # 2) Directory path override via ACT_CODEC_LIB_PATH
            dir_override = tmp_dir / "lib_dir"
            dir_override.mkdir()
            copied_in_dir = dir_override / orig_lib_path.name
            shutil.copy2(orig_lib_path, copied_in_dir)
            os.environ["ACT_CODEC_LIB_PATH"] = str(dir_override)
            reset_library_cache()
            self.assertFalse(native_runtime._RUNTIME_BOUND)
            loaded_dir = load_library()
            self.assertEqual(Path(loaded_dir._name).resolve(), copied_in_dir.resolve())
            self.assertEqual(simd_backend_name(), backend)

    def test_reset_library_cache_when_runtime_not_imported(self) -> None:
        saved = sys.modules.pop("act_cpu_offload.codecs.native_runtime", None)
        try:
            reset_library_cache()
            self.assertIsNone(native_adacode._LIB)
        finally:
            if saved is not None:
                sys.modules["act_cpu_offload.codecs.native_runtime"] = saved

    def test_kunpeng_910b_platform_config_schema_and_simulator_loader(self) -> None:
        h100_path = REPO_ROOT / "configs" / "platforms" / "h100_8gpu_host.json"
        kunpeng_path = REPO_ROOT / "configs" / "platforms" / "kunpeng_910b_8npu_host.json"
        self.assertTrue(kunpeng_path.is_file())

        h100_cfg = json.loads(h100_path.read_text(encoding="utf-8"))
        kunpeng_cfg = json.loads(kunpeng_path.read_text(encoding="utf-8"))

        self.assertEqual(set(kunpeng_cfg.keys()), set(h100_cfg.keys()))
        self.assertEqual(kunpeng_cfg["name"], "kunpeng920_ascend910b_8npu")
        self.assertEqual(kunpeng_cfg["num_gpus"], 8)
        self.assertEqual(kunpeng_cfg["pcie_d2h_gbps"], 24.0)
        self.assertEqual(kunpeng_cfg["pcie_h2d_gbps"], 24.0)
        self.assertEqual(kunpeng_cfg["cpu_cores"], 128)
        self.assertEqual(kunpeng_cfg["enc_gbps_per_core"], 1.8)
        self.assertEqual(kunpeng_cfg["dec_gbps_per_core"], 2.5)
        self.assertEqual(kunpeng_cfg["dram_capacity_gb"], 1024.0)
        self.assertEqual(kunpeng_cfg["dram_bw_gbps"], 300.0)
        self.assertEqual(kunpeng_cfg["staging_budget_gb"], 4.0)
        self.assertEqual(kunpeng_cfg["pool_metadata_ratio"], 0.05)

        platform = PlatformConfig(
            num_gpus=int(kunpeng_cfg["num_gpus"]),
            pcie_d2h_gbps=float(kunpeng_cfg["pcie_d2h_gbps"]),
            pcie_h2d_gbps=float(kunpeng_cfg["pcie_h2d_gbps"]),
            cpu_cores=int(kunpeng_cfg["cpu_cores"]),
            enc_gbps_per_core=float(kunpeng_cfg["enc_gbps_per_core"]),
            dec_gbps_per_core=float(kunpeng_cfg["dec_gbps_per_core"]),
            dram_bw_gbps=float(kunpeng_cfg["dram_bw_gbps"]),
            staging_budget_bytes=int(float(kunpeng_cfg["staging_budget_gb"]) * (1024**3)),
            pool_metadata_ratio=float(kunpeng_cfg["pool_metadata_ratio"]),
        )
        trace = generate_lifecycle_trace(
            schedule_mode="1f1b",
            num_layers=4,
            num_microbatches=2,
            step_count=1,
            hidden_size=1024,
            seq_len=1024,
            seed=42,
        )
        metrics = simulate_trace(
            trace,
            platform,
            PolicyConfig(name="kunpeng_check", mode="score_deadline_aware", pool_type="arena"),
        )
        self.assertGreater(metrics.peak_dram_bytes, 0)
        self.assertGreater(metrics.makespan_ms, 0.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            wp4_cfg_path = Path(tmpdir) / "wp4_kunpeng.json"
            wp4_cfg_path.write_text(
                json.dumps(
                    {
                        "schedules": ["1f1b"],
                        "trace_params": {
                            "num_layers": 2,
                            "num_microbatches": 2,
                            "step_count": 1,
                            "hidden_size": 1024,
                            "seq_len": 1024,
                            "seed": 3,
                        },
                        "platform": kunpeng_cfg,
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.cmd_wp4(str(wp4_cfg_path))
            self.assertEqual(rc, 0)
            self.assertIn("128 CPU cores", buf.getvalue())

    def test_pyproject_requires_python_310(self) -> None:
        req = _read_requires_python(REPO_ROOT / "pyproject.toml")
        self.assertEqual(req, ">=3.10")

    def test_cmake_march_native_option_contract(self) -> None:
        cmake_text = (REPO_ROOT / "native" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("ACT_CODEC_ENABLE_MARCH_NATIVE", cmake_text)
        self.assertIn("-mcpu=native", cmake_text)
        self.assertIn("-march=native", cmake_text)


if __name__ == "__main__":
    unittest.main()
