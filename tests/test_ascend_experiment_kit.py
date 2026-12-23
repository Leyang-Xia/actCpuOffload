"""Self-contained tests for experiments/ascend_qwen3vl_swapcore (no skips)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
KIT_DIR = ROOT / "experiments" / "ascend_qwen3vl_swapcore"
CONFIG_DIR = KIT_DIR / "configs"
SCRIPT_DIR = KIT_DIR / "scripts"


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if val in ("null", "Null", "NULL", "~"):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False
    if val == "[]":
        return []
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Pure-stdlib YAML subset parser for nested mappings + scalar values."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.strip()
        if stripped.startswith("- "):
            # Block-sequence item: attach to the most recent key that opened
            # an empty mapping (a key whose value is a list).
            # The key that opened the list sits one level up: its value is the
            # empty mapping pushed for "key:" with no inline value (or the list
            # created by an earlier item).
            holder = None
            if len(stack) >= 2 and isinstance(stack[-1][1], (dict, list)):
                owner = stack[-2][1]
                for k in reversed(list(owner)):
                    if owner[k] is stack[-1][1]:
                        holder = (owner, k)
                        break
            if holder is None:
                raise ValueError(f"List item without a parent key at line {lineno}: {raw_line!r}")
            owner, k = holder
            if isinstance(owner[k], dict) and not owner[k]:
                owner[k] = []
                stack[-1] = (stack[-1][0], owner[k])
            if not isinstance(owner[k], list):
                raise ValueError(f"List item under non-list key at line {lineno}: {raw_line!r}")
            owner[k].append(_parse_yaml_scalar(stripped[2:].strip()))
            continue
        if ":" not in stripped:
            raise ValueError(f"Invalid YAML mapping line {lineno}: {raw_line!r}")
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()

        while stack and indent <= stack[-1][0]:
            stack.pop()
        if not stack:
            raise ValueError(f"Indentation error at line {lineno}: {raw_line!r}")

        parent = stack[-1][1]
        if rest == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_yaml_scalar(rest)

    return root


class TestShellScripts(unittest.TestCase):
    def test_shell_scripts_executable_and_bash_syntax(self) -> None:
        for name in ("00_preflight_env.sh", "01_build_and_bench_native.sh"):
            script = SCRIPT_DIR / name
            self.assertTrue(script.is_file(), f"Missing script {script}")
            mode = script.stat().st_mode
            self.assertTrue(bool(mode & stat.S_IXUSR), f"{script} missing owner executable bit")
            self.assertTrue(os.access(script, os.X_OK), f"{script} is not executable")

            proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"bash -n failed on {script}: {proc.stderr}")

    def test_preflight_env_runs_safely_and_writes_reports(self) -> None:
        script = SCRIPT_DIR / "00_preflight_env.sh"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "preflight_out"
            proc = subprocess.run(
                [str(script), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"00_preflight_env.sh failed:\n{proc.stdout}\n{proc.stderr}")
            txt_path = out_dir / "preflight_report.txt"
            json_path = out_dir / "preflight_report.json"
            self.assertTrue(txt_path.is_file())
            self.assertTrue(json_path.is_file())

            txt_content = txt_path.read_text(encoding="utf-8")
            self.assertIn("ulimit -l", txt_content)
            self.assertIn("ASCEND_TOOLKIT_HOME", txt_content)

            payload = json.loads(json_path.read_text(encoding="utf-8"))
            for key in ("os", "cpu", "memory", "toolchain", "ascend", "python"):
                self.assertIn(key, payload)
            self.assertIn("memlock_ulimit", payload["memory"])
            for pkg in ("torch", "torch_npu", "mindspeed_mm", "act_cpu_offload"):
                self.assertIn(pkg, payload["python"]["packages"])

    def test_build_and_bench_native_help(self) -> None:
        script = SCRIPT_DIR / "01_build_and_bench_native.sh"
        proc = subprocess.run([str(script), "--help"], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--output-dir", proc.stdout)
        self.assertIn("--march-native", proc.stdout)


class TestYamlOverlays(unittest.TestCase):
    OVERLAY_NAMES = (
        "qwen3vl_8b_stash_baseline_ondemand.overlay.yaml",
        "qwen3vl_8b_stash_adacode_ondemand.overlay.yaml",
        "qwen3vl_8b_stash_adacode_slab2g.overlay.yaml",
        "qwen3vl_8b_stash_adacode_native_arena.overlay.yaml",
    )

    def _load_overlay(self, filename: str) -> dict[str, Any]:
        path = CONFIG_DIR / filename
        self.assertTrue(path.is_file(), f"Missing YAML overlay: {path}")
        text = path.read_text(encoding="utf-8")
        parsed_stdlib = _parse_simple_yaml(text)
        try:
            import yaml  # type: ignore

            parsed_pyyaml = yaml.safe_load(text)
            self.assertEqual(parsed_stdlib, parsed_pyyaml, f"Stdlib vs PyYAML mismatch in {filename}")
        except ImportError:
            pass
        return parsed_stdlib

    def test_common_controlled_variable_fields(self) -> None:
        for fname in self.OVERLAY_NAMES:
            data = self._load_overlay(fname)
            self.assertIs(data["parallel"]["fsdp_plan"]["cpu_offload"], False, fname)
            self.assertEqual(data["training"]["optimizer"], "adamw", fname)

            feat = data["features"]
            self.assertIs(feat["enable_activation_offload"], True, fname)
            self.assertEqual(feat["recompute_plan"]["op_replay_scopes"], [], fname)
            self.assertEqual(feat["activation_offload_plan"]["impl"], "stash", fname)
            self.assertIsNone(feat["activation_offload_plan"]["quantizer"], fname)

            plan = feat["swap_plan"]
            self.assertEqual(plan["capacity_mb"], 0, fname)
            self.assertIs(plan["enable_prefetch"], False, fname)
            self.assertEqual(plan["cpu_arena_pool_policy"], "standard", fname)
            self.assertEqual(plan["cpu_arena_preallocate_slabs"], 0, fname)
            self.assertIs(plan["pin_memory"], True, fname)
            self.assertIn("cpu_arena_slab_size_mb", plan, fname)
            self.assertIn("cpu_compression", plan, fname)

    def test_specific_overlay_variants(self) -> None:
        base = self._load_overlay("qwen3vl_8b_stash_baseline_ondemand.overlay.yaml")["features"]["swap_plan"]
        self.assertIsNone(base["cpu_arena_slab_size_mb"])
        self.assertIs(base["cpu_compression"]["enabled"], False)

        ada_od = self._load_overlay("qwen3vl_8b_stash_adacode_ondemand.overlay.yaml")["features"]["swap_plan"]
        self.assertIsNone(ada_od["cpu_arena_slab_size_mb"])
        self.assertIs(ada_od["cpu_compression"]["enabled"], True)
        self.assertEqual(ada_od["cpu_compression"]["codec"], "adacode")
        self.assertEqual(ada_od["cpu_compression"]["storage_mode"], "cpu_bytes")
        self.assertEqual(ada_od["cpu_compression"]["codec_threads"], 1)
        self.assertEqual(ada_od["cpu_compression"]["selector"], "contiguous_opt")
        self.assertEqual(ada_od["cpu_compression"]["block_shift"], 10)
        self.assertEqual(ada_od["cpu_compression"]["min_tensor_bytes"], 4096)
        self.assertAlmostEqual(ada_od["cpu_compression"]["min_net_saving_ratio"], 0.05)

        slab2g = self._load_overlay("qwen3vl_8b_stash_adacode_slab2g.overlay.yaml")["features"]["swap_plan"]
        self.assertEqual(slab2g["cpu_arena_slab_size_mb"], 2048)
        self.assertIs(slab2g["cpu_compression"]["enabled"], True)
        self.assertEqual(slab2g["cpu_compression"]["storage_mode"], "cpu_bytes")

        native = self._load_overlay("qwen3vl_8b_stash_adacode_native_arena.overlay.yaml")["features"]["swap_plan"]
        self.assertIsNone(native["cpu_arena_slab_size_mb"])
        self.assertIs(native["cpu_compression"]["enabled"], True)
        self.assertEqual(native["cpu_compression"]["storage_mode"], "native_arena")
        self.assertEqual(native["cpu_compression"]["arena_chunk_bytes"], 16777216)
        self.assertEqual(native["cpu_compression"]["nt_store_policy"], "auto")


class TestInspectMindSpeedMM(unittest.TestCase):
    def _create_mock_mindspeed_mm(self, root: Path) -> None:
        mem_dir = root / "mindspeed_mm" / "fsdp" / "features" / "memory"
        feat_dir = root / "mindspeed_mm" / "fsdp" / "features"
        ut_dir = root / "tests" / "ut_fsdp" / "features" / "memory"
        mem_dir.mkdir(parents=True, exist_ok=True)
        ut_dir.mkdir(parents=True, exist_ok=True)

        (root / "mindspeed_mm" / "__init__.py").write_text("__version__ = '0.0.mock'\n", encoding="utf-8")
        (mem_dir / "swap_core.py").write_text(
            """from enum import Enum

class SwapState(str, Enum):
    HBM_ONLY = "HBM_ONLY"
    D2H_IN_PROGRESS = "D2H_IN_PROGRESS"
    DDR_ONLY = "DDR_ONLY"
    H2D_IN_PROGRESS = "H2D_IN_PROGRESS"
    REPLICATED = "REPLICATED"
    EMPTY = "EMPTY"

class SwapHandle:
    def __init__(self, tensor_id: int, arena=None):
        self.state = SwapState.HBM_ONLY

    def _wait_d2h(self, non_blocking: bool = False) -> None:
        pass

    def swap_in(self, stream=None) -> None:
        pass

    def consume(self):
        pass

    def clear(self) -> None:
        pass
""",
            encoding="utf-8",
        )
        (mem_dir / "slab_arena.py").write_text(
            """class SlabArena:
    def __init__(self, slab_size_mb: int | None = 2048, alignment_bytes: int = 512, pin_memory: bool = True):
        self.slab_size_mb = slab_size_mb

    def allocate(self, nbytes: int):
        pass

    def free(self, slot) -> None:
        pass
""",
            encoding="utf-8",
        )
        (mem_dir / "swap_manager.py").write_text(
            """class SwapManager:
    def __init__(self, capacity_mb: float = 0.0, enable_prefetch: bool = False):
        pass

    def offload(self, tensor):
        pass
""",
            encoding="utf-8",
        )
        (mem_dir / "act_stash.py").write_text(
            """class ActStashHooks:
    def __init__(self, manager):
        self.manager = manager

    def stash(self, tensor):
        pass
""",
            encoding="utf-8",
        )
        (feat_dir / "feature_args.py").write_text(
            """class ActivationOffloadPlan:
    impl: str = "stash"
    capacity_mb: int = 0
    enable_prefetch: bool = False
    cpu_arena_slab_size_mb: int | None = 2048
""",
            encoding="utf-8",
        )
        (feat_dir / "apply_features.py").write_text(
            """def apply_activation_offload(model, plan):
    return model
""",
            encoding="utf-8",
        )
        for ut_name in ("test_swap_core.py", "test_slab_preallocation.py", "test_act_stash.py"):
            (ut_dir / ut_name).write_text(
                "import unittest\n\nclass TestMock(unittest.TestCase):\n    def test_ok(self):\n        pass\n",
                encoding="utf-8",
            )

    def test_inspect_mock_mindspeed_mm_end_to_end(self) -> None:
        script = SCRIPT_DIR / "02_inspect_mindspeed_mm.py"
        with tempfile.TemporaryDirectory() as tmp:
            mock_root = Path(tmp) / "MindSpeed-MM"
            self._create_mock_mindspeed_mm(mock_root)
            out_json = Path(tmp) / "audit.json"

            proc = subprocess.run(
                [sys.executable, str(script), "--repo-root", str(mock_root), "--output", str(out_json)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"02_inspect_mindspeed_mm.py failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(out_json.is_file())
            self.assertIn("SlabArena.__init__", proc.stdout)

            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["found_source_count"], 6)
            self.assertEqual(report["found_test_count"], 3)

            states = {s["name"]: s["value"] for s in report["highlights"]["swap_handle_states"]}
            for state_name in ("HBM_ONLY", "D2H_IN_PROGRESS", "DDR_ONLY", "H2D_IN_PROGRESS", "REPLICATED", "EMPTY"):
                self.assertEqual(states.get(state_name), state_name)

            slab_inits = report["highlights"]["slab_arena_init"]
            self.assertEqual(len(slab_inits), 1)
            param_names = [p["name"] for p in slab_inits[0]["parameters"]]
            self.assertEqual(param_names, ["self", "slab_size_mb", "alignment_bytes", "pin_memory"])

            key_methods = {(m["file"], m["class"], m["method"]) for m in report["highlights"]["key_methods"]}
            for method_name in ("_wait_d2h", "consume", "clear", "swap_in"):
                self.assertIn(("swap_core.py", "SwapHandle", method_name), key_methods)

            wiring_names = {w["name"] for w in report["highlights"]["feature_wiring"]}
            self.assertIn("ActivationOffloadPlan", wiring_names)
            self.assertIn("apply_activation_offload", wiring_names)

    def test_inspect_stdout_and_missing_repo_fails_cleanly(self) -> None:
        script = SCRIPT_DIR / "02_inspect_mindspeed_mm.py"
        with tempfile.TemporaryDirectory() as tmp:
            mock_root = Path(tmp) / "MindSpeed-MM"
            self._create_mock_mindspeed_mm(mock_root)
            ok_proc = subprocess.run(
                [sys.executable, str(script), "--repo-root", str(mock_root)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0)
            parsed = json.loads(ok_proc.stdout)
            self.assertEqual(parsed["status"], "ok")

            missing_out = Path(tmp) / "missing.json"
            bad_proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--repo-root",
                    str(Path(tmp) / "does_not_exist"),
                    "--output",
                    str(missing_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(bad_proc.returncode, 0)
            self.assertNotIn("Traceback", bad_proc.stderr)
            diag = json.loads(missing_out.read_text(encoding="utf-8"))
            self.assertEqual(diag["status"], "not_found")


class TestStandaloneBenchCliAndHelpers(unittest.TestCase):
    def test_cli_help_works_without_ascend_package(self) -> None:
        script = SCRIPT_DIR / "03_run_npu_standalone_bench.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in (
            "--device",
            "--layers",
            "--seq-len",
            "--hidden-size",
            "--steps",
            "--warmup",
            "--storage-mode",
            "--codec-threads",
            "--run-offload-modes",
            "--output",
        ):
            self.assertIn(flag, proc.stdout)

    def test_pure_helpers_and_lazy_import(self) -> None:
        script_path = SCRIPT_DIR / "03_run_npu_standalone_bench.py"
        probe_code = f"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("bench_03_isolated", {str(script_path)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
for forbidden in ("torch", "act_cpu_offload.ascend", "act_cpu_offload.offload.device_backend"):
    assert forbidden not in sys.modules, f"{{forbidden}} eagerly imported!"
args = mod.parse_args(["--device", "cpu", "--layers", "4"])
assert args.device == "cpu" and args.layers == 4
for forbidden in ("torch", "act_cpu_offload.ascend", "act_cpu_offload.offload.device_backend"):
    assert forbidden not in sys.modules, f"{{forbidden}} imported during parse_args!"
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src") + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Isolated lazy-import check failed:\n{proc.stdout}\n{proc.stderr}")

        mod = _load_module_from_path(
            "bench_03_helper_test",
            script_path,
        )

        args = mod.parse_args(
            [
                "--device",
                "cpu",
                "--layers",
                "4",
                "--seq-len",
                "128",
                "--hidden-size",
                "256",
                "--steps",
                "2",
                "--warmup",
                "1",
                "--storage-mode",
                "both",
                "--codec-threads",
                "2",
                "--run-offload-modes",
                "--output",
                "out.json",
            ]
        )
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.layers, 4)
        self.assertEqual(args.storage_mode, "both")
        self.assertTrue(args.run_offload_modes)

        configs_both = mod.build_suite_b_configs("both", 2)
        self.assertEqual(
            [c["name"] for c in configs_both],
            [
                "baseline_ondemand",
                "adacode_ondemand",
                "baseline_slab2g",
                "adacode_slab2g",
                "adacode_native_arena",
            ],
        )
        configs_cpu = mod.build_suite_b_configs("cpu_bytes", 1)
        self.assertEqual(len(configs_cpu), 4)
        configs_arena = mod.build_suite_b_configs("native_arena", 1)
        self.assertEqual([c["name"] for c in configs_arena], ["baseline_ondemand", "baseline_slab2g", "adacode_native_arena"])

        timing = mod.summarize_step_timings([2.0, 1.0, 1.2, 1.1], warmup=1)
        self.assertEqual(timing["first_step_time_s"], 2.0)
        self.assertEqual(timing["steady_step_times_s"], [1.0, 1.2, 1.1])
        self.assertAlmostEqual(timing["steady_step_time_mean_s"], 1.1)

        fake_cases = [
            {
                "name": "baseline_ondemand",
                "host_total_peak_bytes": 1000,
                "pinned_peak_bytes": 1000,
                "effective_compression_ratio": 1.0,
                "bit_exact": True,
                "max_abs_diff": 0.0,
                "timing": {"first_step_time_s": 1.0, "steady_step_time_mean_s": 1.0},
            },
            {
                "name": "adacode_ondemand",
                "host_total_peak_bytes": 600,
                "pinned_peak_bytes": 100,
                "effective_compression_ratio": 1.6667,
                "bit_exact": True,
                "max_abs_diff": 0.0,
                "timing": {"first_step_time_s": 1.3, "steady_step_time_mean_s": 1.1},
            },
        ]
        cmp = mod.compute_ab_comparison(fake_cases)
        self.assertIn("ondemand_ab", cmp)
        self.assertEqual(cmp["ondemand_ab"]["host_total_saved_bytes"], 400)
        self.assertAlmostEqual(cmp["ondemand_ab"]["host_total_saved_pct"], 40.0)
        self.assertAlmostEqual(cmp["ondemand_ab"]["steady_step_overhead_pct"], 10.0)

    def test_standalone_bench_cpu_end_to_end_and_parse_ab(self) -> None:
        bench_script = SCRIPT_DIR / "03_run_npu_standalone_bench.py"
        parse_script = SCRIPT_DIR / "04_parse_ab_results.py"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src") + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bench_json = tmp_dir / "bench_cpu.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(bench_script),
                    "--device",
                    "cpu",
                    "--layers",
                    "8",
                    "--seq-len",
                    "128",
                    "--hidden-size",
                    "512",
                    "--steps",
                    "2",
                    "--warmup",
                    "1",
                    "--storage-mode",
                    "both",
                    "--codec-threads",
                    "1",
                    "--output",
                    str(bench_json),
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"03_run_npu_standalone_bench.py failed:\n{proc.stdout}\n{proc.stderr}")
            data = json.loads(bench_json.read_text(encoding="utf-8"))
            self.assertIn("pinned_memory_verified", data)
            self.assertIn("pinned_probe_error", data)
            self.assertIsNone(data["pinned_memory_verified"])
            self.assertTrue(data["suite_a"]["all_passed"])
            self.assertEqual(data["suite_a"]["passed_count"], 6)
            self.assertTrue(data["suite_b"]["all_bit_exact"])

            by_name = {c["name"]: c for c in data["suite_b"]["cases"]}
            self.assertLess(
                by_name["adacode_ondemand"]["pinned_peak_bytes"],
                by_name["baseline_ondemand"]["pinned_peak_bytes"],
            )
            self.assertGreater(by_name["adacode_ondemand"]["effective_compression_ratio"], 1.2)
            self.assertGreater(by_name["adacode_ondemand"]["effective_compression_rate_pct"], 16.0)
            self.assertEqual(by_name["adacode_slab2g"]["pinned_step_end_bytes"], 2048 * 1024 * 1024)
            self.assertEqual(by_name["adacode_ondemand"]["pinned_step_end_bytes"], 0)
            self.assertGreater(by_name["adacode_native_arena"]["effective_compression_ratio"], 1.2)
            self.assertGreater(by_name["adacode_native_arena"]["effective_compression_rate_pct"], 16.0)

            # Verify 04_parse_ab_results.py parses the real bench_cpu.json bundle cleanly
            rep_json = tmp_dir / "slab2g_ab.json"
            rep_md = tmp_dir / "slab2g_ab.md"
            p_proc = subprocess.run(
                [
                    sys.executable,
                    str(parse_script),
                    "--baseline",
                    str(bench_json),
                    "--compressed",
                    str(bench_json),
                    "--baseline-case",
                    "baseline_slab2g",
                    "--compressed-case",
                    "adacode_slab2g",
                    "--output-md",
                    str(rep_md),
                    "--output-json",
                    str(rep_json),
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(p_proc.returncode, 0, p_proc.stderr)
            parsed = json.loads(rep_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["gates"]["correctness"], "PASS")
            self.assertEqual(parsed["gates"]["compression"], "PASS")
            self.assertEqual(parsed["gates"]["memory"], "WARN")
            self.assertGreater(parsed["comparison"]["compression"]["effective_compression_ratio"], 1.2)
            self.assertGreater(parsed["comparison"]["compression"]["effective_compression_rate_pct"], 16.0)


class TestParseAbResults(unittest.TestCase):
    def _run_parser(
        self,
        baseline_arg: str,
        compressed_arg: str,
        out_dir: Path,
        extra_args: list[str] | None = None,
    ) -> tuple[dict[str, Any], str]:
        script = SCRIPT_DIR / "04_parse_ab_results.py"
        out_md = out_dir / "ab_report.md"
        out_json = out_dir / "ab_report.json"
        cmd = [
            sys.executable,
            str(script),
            "--baseline",
            baseline_arg,
            "--compressed",
            compressed_arg,
            "--output-md",
            str(out_md),
            "--output-json",
            str(out_json),
        ]
        if extra_args:
            cmd.extend(extra_args)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, f"04_parse_ab_results.py failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertTrue(out_json.is_file())
        self.assertTrue(out_md.is_file())
        return json.loads(out_json.read_text(encoding="utf-8")), out_md.read_text(encoding="utf-8")

    def _make_rank_json(
        self,
        *,
        rank: int = 0,
        bit_exact: bool = True,
        max_abs_diff: float = 0.0,
        losses: list[float] | None = None,
        grad_norms: list[float] | None = None,
        compressed: int = 36,
        fallback_unsupported: int = 0,
        fallback_insufficient_saving: int = 0,
        fallback_error: int = 0,
        raw_bytes: int = 300_000_000,
        allocated_bytes: int = 190_000_000,
        metadata_bytes: int = 1_000_000,
        pinned_peak_bytes: int = 300_000_000,
        pinned_step_end_bytes: int = 0,
        pinned_active_step_end_bytes: int = 0,
        host_total_peak_bytes: int = 300_000_000,
        rss_start_bytes: int = 500_000_000,
        rss_peak_bytes: int = 800_000_000,
        rss_end_bytes: int = 510_000_000,
        first_step_time_s: float = 1.5,
        steady_step_times_s: list[float] | None = None,
        host_timeseries: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return {
            "rank": rank,
            "bit_exact": bit_exact,
            "max_abs_diff": max_abs_diff,
            "losses": losses if losses is not None else [2.5, 2.3, 2.1],
            "grad_norms": grad_norms if grad_norms is not None else [1.2, 1.1, 1.0],
            "compression": {
                "outcomes": {
                    "compressed": compressed,
                    "fallback_unsupported": fallback_unsupported,
                    "fallback_insufficient_saving": fallback_insufficient_saving,
                    "fallback_error": fallback_error,
                },
                "raw_bytes": raw_bytes,
                "allocated_bytes": allocated_bytes,
                "metadata_bytes": metadata_bytes,
            },
            "pinned_peak_bytes": pinned_peak_bytes,
            "pinned_step_end_bytes": pinned_step_end_bytes,
            "pinned_active_step_end_bytes": pinned_active_step_end_bytes,
            "host_total_peak_bytes": host_total_peak_bytes,
            "process_rss": {
                "start_bytes": rss_start_bytes,
                "peak_bytes": rss_peak_bytes,
                "end_bytes": rss_end_bytes,
            },
            "timing": {
                "first_step_time_s": first_step_time_s,
                "steady_step_times_s": steady_step_times_s if steady_step_times_s is not None else [1.0, 1.0],
            },
            "host_timeseries": host_timeseries or [],
        }

    def test_single_rank_pass_warn_fail_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_json = tmp_dir / "base.json"
            base_json.write_text(
                json.dumps(
                    self._make_rank_json(
                        compressed=0,
                        allocated_bytes=300_000_000,
                        metadata_bytes=0,
                        pinned_peak_bytes=300_000_000,
                        host_total_peak_bytes=300_000_000,
                        rss_peak_bytes=820_000_000,
                        first_step_time_s=1.2,
                        steady_step_times_s=[1.0, 1.0],
                    )
                ),
                encoding="utf-8",
            )

            # 1. PASS
            pass_json = tmp_dir / "comp_pass.json"
            pass_json.write_text(
                json.dumps(
                    self._make_rank_json(
                        allocated_bytes=195_000_000,
                        metadata_bytes=5_000_000,
                        pinned_peak_bytes=16_000_000,
                        host_total_peak_bytes=210_000_000,
                        rss_peak_bytes=720_000_000,
                        first_step_time_s=1.5,
                        steady_step_times_s=[1.08, 1.08],
                    )
                ),
                encoding="utf-8",
            )
            rep_pass, md_pass = self._run_parser(str(base_json), str(pass_json), tmp_dir / "out_pass")
            self.assertEqual(rep_pass["acceptance_status"], "PASS")
            self.assertAlmostEqual(rep_pass["comparison"]["compression"]["effective_compression_ratio"], 1.5)
            self.assertAlmostEqual(
                rep_pass["comparison"]["compression"]["effective_compression_rate_pct"],
                (1.0 - 200_000_000 / 300_000_000) * 100.0,
            )
            self.assertAlmostEqual(rep_pass["comparison"]["timing"]["first_step_overhead_pct"], 25.0)
            self.assertAlmostEqual(rep_pass["comparison"]["timing"]["steady_step_overhead_pct"], 8.0)
            self.assertIn("PASS", md_pass)
            self.assertIn("Effective compression rate", md_pass)
            self.assertIn("33.33%", md_pass)
            self.assertNotIn("Effective CR", md_pass)
            self.assertIn("Metric Contract", md_pass)
            self.assertIn("host_total_peak_bytes", md_pass)
            self.assertNotIn("Native arena committed peak", md_pass)

            # 1b. Native arena committed + raw_fallback_bytes + steady p50/p95 overhead
            na_payload = self._make_rank_json(
                raw_bytes=400_000_000,
                allocated_bytes=195_000_000,
                metadata_bytes=5_000_000,
                pinned_peak_bytes=16_000_000,
                host_total_peak_bytes=210_000_000,
                rss_peak_bytes=720_000_000,
                first_step_time_s=1.5,
                steady_step_times_s=[1.05, 1.07, 1.25],
            )
            na_payload["compression"]["raw_fallback_bytes"] = 100_000_000
            na_payload["compression"]["native_arena"] = {"arena_peak_committed_bytes": 64 * 1024 * 1024}
            na_json = tmp_dir / "comp_na.json"
            na_json.write_text(json.dumps(na_payload), encoding="utf-8")
            rep_na, md_na = self._run_parser(str(base_json), str(na_json), tmp_dir / "out_na")
            self.assertEqual(rep_na["comparison"]["compression"]["raw_fallback_bytes"], 100_000_000)
            self.assertAlmostEqual(
                rep_na["comparison"]["compression"]["effective_compression_rate_pct"],
                (1.0 - 300_000_000 / 400_000_000) * 100.0,
                places=5,
            )
            self.assertEqual(
                rep_na["comparison"]["memory"]["compressed_native_arena_committed_peak_bytes"],
                64 * 1024 * 1024,
            )
            self.assertAlmostEqual(rep_na["comparison"]["timing"]["baseline_steady_p95_s"], 1.0, places=5)
            self.assertAlmostEqual(rep_na["comparison"]["timing"]["steady_step_p50_overhead_pct"], 7.0, places=5)
            self.assertIn("Native arena committed peak", md_na)
            self.assertIn("64.00 MiB", md_na)
            self.assertIn("+7.00%", md_na)

            # 2. WARN (slab2g idle retention + 25% steady overhead)
            warn_json = tmp_dir / "comp_warn.json"
            warn_json.write_text(
                json.dumps(
                    self._make_rank_json(
                        allocated_bytes=195_000_000,
                        metadata_bytes=5_000_000,
                        pinned_peak_bytes=2_147_483_648,
                        pinned_step_end_bytes=2_147_483_648,
                        pinned_active_step_end_bytes=0,
                        host_total_peak_bytes=300_000_000,
                        first_step_time_s=1.8,
                        steady_step_times_s=[1.25, 1.25],
                    )
                ),
                encoding="utf-8",
            )
            rep_warn, _ = self._run_parser(str(base_json), str(warn_json), tmp_dir / "out_warn")
            self.assertEqual(rep_warn["acceptance_status"], "WARN")
            self.assertEqual(rep_warn["gates"]["memory"], "WARN")
            self.assertEqual(rep_warn["gates"]["timing"], "WARN")

            # 3. FAIL cases: non-bit-exact, fallback_error, active pinned leak, loss divergence
            fail_variants = [
                ("non_bit_exact", {"bit_exact": False, "max_abs_diff": 0.125}),
                ("fallback_error", {"fallback_error": 2}),
                ("active_leak", {"pinned_active_step_end_bytes": 4096}),
                ("loss_divergence", {"losses": [2.5, 2.9, 3.8]}),
            ]
            for label, overrides in fail_variants:
                f_json = tmp_dir / f"comp_fail_{label}.json"
                f_json.write_text(json.dumps(self._make_rank_json(**overrides)), encoding="utf-8")
                rep_fail, _ = self._run_parser(str(base_json), str(f_json), tmp_dir / f"out_fail_{label}")
                self.assertEqual(rep_fail["acceptance_status"], "FAIL", f"Expected FAIL for {label}")

            # 4. --non-deterministic downgrades loss/grad_norm drift to WARN, keeps NaN & bit_exact=False as FAIL
            nd_drift_json = tmp_dir / "comp_nd_drift.json"
            nd_drift_json.write_text(
                json.dumps(
                    self._make_rank_json(
                        allocated_bytes=195_000_000,
                        metadata_bytes=5_000_000,
                        pinned_peak_bytes=16_000_000,
                        host_total_peak_bytes=210_000_000,
                        losses=[2.5, 2.3, 2.35],
                        grad_norms=[1.2, 1.1, 1.18],
                        first_step_time_s=1.5,
                        steady_step_times_s=[1.05, 1.05],
                    )
                ),
                encoding="utf-8",
            )
            rep_nd_strict, _ = self._run_parser(str(base_json), str(nd_drift_json), tmp_dir / "out_nd_strict")
            self.assertEqual(rep_nd_strict["gates"]["correctness"], "FAIL")

            rep_nd_warn, md_nd_warn = self._run_parser(
                str(base_json),
                str(nd_drift_json),
                tmp_dir / "out_nd_warn",
                extra_args=["--non-deterministic"],
            )
            self.assertTrue(rep_nd_warn["non_deterministic"])
            self.assertEqual(rep_nd_warn["gates"]["correctness"], "WARN")
            self.assertEqual(rep_nd_warn["acceptance_status"], "WARN")
            self.assertIn("non-deterministic", md_nd_warn)

            nd_nan_json = tmp_dir / "comp_nd_nan.json"
            nd_nan_json.write_text(
                json.dumps(self._make_rank_json(losses=[2.5, float("nan")])),
                encoding="utf-8",
            )
            rep_nd_nan, _ = self._run_parser(
                str(base_json),
                str(nd_nan_json),
                tmp_dir / "out_nd_nan",
                extra_args=["--non-deterministic"],
            )
            self.assertEqual(rep_nd_nan["gates"]["correctness"], "FAIL")

            nd_bit_json = tmp_dir / "comp_nd_bit.json"
            nd_bit_json.write_text(
                json.dumps(self._make_rank_json(bit_exact=False, max_abs_diff=0.0625)),
                encoding="utf-8",
            )
            rep_nd_bit, _ = self._run_parser(
                str(base_json),
                str(nd_bit_json),
                tmp_dir / "out_nd_bit",
                extra_args=["--non-deterministic"],
            )
            self.assertEqual(rep_nd_bit["gates"]["correctness"], "FAIL")

    def test_eight_rank_directory_comma_glob_and_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_dir = tmp_dir / "baseline_8r"
            comp_dir = tmp_dir / "compressed_8r"
            base_dir.mkdir()
            comp_dir.mkdir()

            base_files: list[str] = []
            comp_files: list[str] = []

            # Mix JSON rank files and Megatron/MindSpeed-MM .log rank files across 8 ranks
            for r in range(8):
                # Staggered peak timestamps so same-timestamp sum < sum-of-peaks upper bound:
                # Ranks 0..3 peak at t=1.0 (300 MB), drop to 150 MB at t=2.0.
                # Ranks 4..7 are 150 MB at t=1.0, peak at t=2.0 (300 MB).
                # Sum-of-peaks upper bound = 8 * 300 MB = 2400 MB
                # Same-timestamp sum peak = 4 * 300 + 4 * 150 = 1800 MB!
                if r < 4:
                    b_ts = [{"timestamp_s": 1.0, "host_bytes": 300_000_000}, {"timestamp_s": 2.0, "host_bytes": 150_000_000}]
                    c_ts = [{"timestamp_s": 1.0, "host_bytes": 180_000_000}, {"timestamp_s": 2.0, "host_bytes": 90_000_000}]
                else:
                    b_ts = [{"timestamp_s": 1.0, "host_bytes": 150_000_000}, {"timestamp_s": 2.0, "host_bytes": 300_000_000}]
                    c_ts = [{"timestamp_s": 1.0, "host_bytes": 90_000_000}, {"timestamp_s": 2.0, "host_bytes": 180_000_000}]

                if r % 2 == 0:
                    bf = base_dir / f"rank_{r}.json"
                    bf.write_text(
                        json.dumps(
                            self._make_rank_json(
                                rank=r,
                                compressed=0,
                                allocated_bytes=300_000_000,
                                metadata_bytes=0,
                                host_total_peak_bytes=300_000_000,
                                first_step_time_s=1.2,
                                steady_step_times_s=[1.0, 1.0],
                                host_timeseries=b_ts,
                            )
                        ),
                        encoding="utf-8",
                    )
                    cf = comp_dir / f"rank_{r}.json"
                    cf.write_text(
                        json.dumps(
                            self._make_rank_json(
                                rank=r,
                                compressed=36,
                                allocated_bytes=180_000_000,
                                metadata_bytes=2_000_000,
                                pinned_peak_bytes=16_000_000,
                                host_total_peak_bytes=180_000_000,
                                rss_peak_bytes=700_000_000,
                                first_step_time_s=1.6,
                                steady_step_times_s=[1.06, 1.06],
                                host_timeseries=c_ts,
                            )
                        ),
                        encoding="utf-8",
                    )
                else:
                    # Synthetic MindSpeed MM training log format
                    bf = base_dir / f"rank_{r}.log"
                    bf.write_text(
                        "\n".join(
                            [
                                f"iteration 1/3 | lm loss: 2.5000E+00 | grad norm: 1.200 | elapsed time per iteration (ms): 1200.0 | host_bytes={b_ts[0]['host_bytes']} timestamp_s=1.0",
                                f"iteration 2/3 | lm loss: 2.3000E+00 | grad norm: 1.100 | elapsed time per iteration (ms): 1000.0 | host_bytes={b_ts[1]['host_bytes']} timestamp_s=2.0",
                                f"iteration 3/3 | lm loss: 2.1000E+00 | grad norm: 1.000 | elapsed time per iteration (ms): 1000.0",
                                f"SWAPCORE_METRICS: {json.dumps({'rank': r, 'raw_bytes': 300_000_000, 'allocated_bytes': 300_000_000, 'metadata_bytes': 0, 'pinned_peak_bytes': 300_000_000, 'host_total_peak_bytes': 300_000_000, 'rss_start_bytes': 500_000_000, 'rss_peak_bytes': 800_000_000})}",
                            ]
                        ),
                        encoding="utf-8",
                    )
                    cf = comp_dir / f"rank_{r}.log"
                    cf.write_text(
                        "\n".join(
                            [
                                f"iteration 1/3 | lm loss: 2.5000E+00 | grad norm: 1.200 | elapsed time per iteration (ms): 1600.0 | host_bytes={c_ts[0]['host_bytes']} timestamp_s=1.0",
                                f"iteration 2/3 | lm loss: 2.3000E+00 | grad norm: 1.100 | elapsed time per iteration (ms): 1060.0 | host_bytes={c_ts[1]['host_bytes']} timestamp_s=2.0",
                                f"iteration 3/3 | lm loss: 2.1000E+00 | grad norm: 1.000 | elapsed time per iteration (ms): 1060.0",
                                f"SWAPCORE_METRICS: {json.dumps({'rank': r, 'bit_exact': True, 'max_abs_diff': 0.0, 'compressed_count': 36, 'raw_bytes': 300_000_000, 'allocated_bytes': 180_000_000, 'metadata_bytes': 2_000_000, 'pinned_peak_bytes': 16_000_000, 'pinned_step_end_bytes': 0, 'pinned_active_step_end_bytes': 0, 'host_total_peak_bytes': 180_000_000, 'rss_start_bytes': 500_000_000, 'rss_peak_bytes': 700_000_000})}",
                            ]
                        ),
                        encoding="utf-8",
                    )
                base_files.append(str(bf))
                comp_files.append(str(cf))

            # Directory input mode
            rep_dir, _ = self._run_parser(str(base_dir), str(comp_dir), tmp_dir / "out_dir")
            self.assertEqual(rep_dir["acceptance_status"], "PASS")
            self.assertEqual(rep_dir["baseline"]["num_ranks"], 8)
            self.assertEqual(rep_dir["compressed"]["num_ranks"], 8)
            self.assertEqual(rep_dir["baseline"]["host_total"]["sum_of_peaks_upper_bound_bytes"], 2_400_000_000)
            self.assertEqual(rep_dir["baseline"]["host_total"]["same_timestamp_sum_peak_bytes"], 1_800_000_000)
            self.assertEqual(rep_dir["compressed"]["host_total"]["sum_of_peaks_upper_bound_bytes"], 1_440_000_000)
            self.assertEqual(rep_dir["compressed"]["host_total"]["same_timestamp_sum_peak_bytes"], 1_080_000_000)
            self.assertAlmostEqual(rep_dir["comparison"]["timing"]["first_step_overhead_pct"], 33.3333333, places=3)
            self.assertAlmostEqual(rep_dir["comparison"]["timing"]["steady_step_overhead_pct"], 6.0, places=3)

            # Comma-separated & glob modes
            rep_comma, _ = self._run_parser(",".join(base_files), str(comp_dir / "rank_*"), tmp_dir / "out_glob")
            self.assertEqual(rep_comma["acceptance_status"], "PASS")
            self.assertEqual(rep_comma["baseline"]["num_ranks"], 8)
            self.assertEqual(rep_comma["compressed"]["num_ranks"], 8)

    def test_parses_standalone_bench_bundle_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bundle = {
                "experiment": "ascend_swapcore_standalone_bench",
                "suite_b": {
                    "cases": [
                        {
                            "name": "baseline_ondemand",
                            "codec_enabled": False,
                            "bit_exact": True,
                            "max_abs_diff": 0.0,
                            "compression": {
                                "outcomes": {"compressed": 0, "fallback_unsupported": 0, "fallback_insufficient_saving": 0, "fallback_error": 0},
                                "raw_bytes": 300_000_000,
                                "allocated_bytes": 300_000_000,
                                "metadata_bytes": 0,
                            },
                            "pinned_peak_bytes": 300_000_000,
                            "pinned_step_end_bytes": 0,
                            "pinned_active_step_end_bytes": 0,
                            "host_total_peak_bytes": 300_000_000,
                            "process_rss": {"start_bytes": 400_000_000, "peak_bytes": 750_000_000, "end_bytes": 410_000_000, "delta_peak_bytes": 350_000_000},
                            "timing": {"first_step_time_s": 1.1, "steady_step_times_s": [1.0, 1.0]},
                        },
                        {
                            "name": "adacode_ondemand",
                            "codec_enabled": True,
                            "bit_exact": True,
                            "max_abs_diff": 0.0,
                            "compression": {
                                "outcomes": {"compressed": 108, "fallback_unsupported": 0, "fallback_insufficient_saving": 0, "fallback_error": 0},
                                "raw_bytes": 300_000_000,
                                "allocated_bytes": 195_000_000,
                                "metadata_bytes": 5_000_000,
                            },
                            "pinned_peak_bytes": 16_000_000,
                            "pinned_step_end_bytes": 0,
                            "pinned_active_step_end_bytes": 0,
                            "host_total_peak_bytes": 211_000_000,
                            "process_rss": {"start_bytes": 400_000_000, "peak_bytes": 650_000_000, "end_bytes": 410_000_000, "delta_peak_bytes": 250_000_000},
                            "timing": {"first_step_time_s": 1.4, "steady_step_times_s": [1.05, 1.05]},
                        },
                    ]
                },
            }
            bundle_path = tmp_dir / "npu_standalone_bench.json"
            bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
            rep, _ = self._run_parser(str(bundle_path), str(bundle_path), tmp_dir / "out_bundle")
            self.assertEqual(rep["acceptance_status"], "PASS")
            self.assertAlmostEqual(rep["comparison"]["compression"]["effective_compression_ratio"], 1.5)
            self.assertAlmostEqual(
                rep["comparison"]["compression"]["effective_compression_rate_pct"],
                (1.0 - 200_000_000 / 300_000_000) * 100.0,
            )
            self.assertAlmostEqual(rep["comparison"]["timing"]["steady_step_overhead_pct"], 5.0)


class TestMindSpeedMMPatchKit(unittest.TestCase):
    PATCH_DIR = KIT_DIR / "mindspeed_mm_patch"
    APPLY_SCRIPT = PATCH_DIR / "apply_to_mindspeed_mm.py"
    MANIFEST_FILE = PATCH_DIR / "manifest.json"
    PATCH_FILE = PATCH_DIR / "mindspeed_mm_swapcore_adacode.patch"

    def test_manifest_and_patch_integrity(self) -> None:
        import hashlib

        self.assertTrue(self.MANIFEST_FILE.is_file())
        self.assertTrue(self.PATCH_FILE.is_file())
        self.assertTrue(self.APPLY_SCRIPT.is_file())
        self.assertTrue(bool(self.APPLY_SCRIPT.stat().st_mode & stat.S_IXUSR))

        manifest = json.loads(self.MANIFEST_FILE.read_text(encoding="utf-8"))
        self.assertEqual(manifest["upstream_commit"], "2b5ed5484eee3578e917ce5002d69461e9c3dc43")
        actual_sha = hashlib.sha256(self.PATCH_FILE.read_bytes()).hexdigest()
        self.assertEqual(manifest["patch_sha256"], actual_sha)
        self.assertEqual(len(manifest["files"]), 6)

        proc = subprocess.run(
            [sys.executable, str(self.APPLY_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in ("--status", "--check", "--apply", "--revert", "--merge-config"):
            self.assertIn(flag, proc.stdout)

    def test_status_detects_mismatch_on_mock_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mock_root = Path(tmp) / "MindSpeed-MM"
            (mock_root / "mindspeed_mm" / "fsdp" / "params").mkdir(parents=True)
            (mock_root / "mindspeed_mm" / "fsdp" / "params" / "feature_args.py").write_text("# drifted\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(self.APPLY_SCRIPT), "--mindspeed-mm-root", str(mock_root), "--status", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            report = json.loads(proc.stdout)
            self.assertEqual(report["status"], "BASE_MISMATCH")

    def test_merge_config_preserves_base_and_applies_all_overlays(self) -> None:
        import yaml  # type: ignore

        base_yaml_text = """parallel:
  tensor_parallel_size: 1
  fully_shard_parallel_size: auto
  fsdp_plan:
    apply_modules:
      - model.language_model.layers.{*}
    param_dtype: bf16
training:
  micro_batch_size: 1
  optimizer: adamw_swap
features:
  recompute: true
  recompute_plan:
    apply_modules:
      - model.language_model.layers.{*}
  enable_activation_offload: false
  activation_offload_plan:
    apply_modules:
      - model.language_model.layers.{*}
"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_path = tmp_dir / "base.yaml"
            base_path.write_text(base_yaml_text, encoding="utf-8")

            for overlay_name in TestYamlOverlays.OVERLAY_NAMES:
                out_path = tmp_dir / f"merged_{overlay_name}"
                overlay_path = CONFIG_DIR / overlay_name
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(self.APPLY_SCRIPT),
                        "--merge-config",
                        "--base-yaml",
                        str(base_path),
                        "--overlay-yaml",
                        str(overlay_path),
                        "--output-yaml",
                        str(out_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                merged = yaml.safe_load(out_path.read_text(encoding="utf-8"))
                self.assertEqual(merged["parallel"]["fsdp_plan"]["apply_modules"], ["model.language_model.layers.{*}"])
                self.assertIs(merged["parallel"]["fsdp_plan"]["cpu_offload"], False)
                self.assertEqual(merged["training"]["optimizer"], "adamw")
                self.assertIs(merged["features"]["enable_activation_offload"], True)
                self.assertEqual(merged["features"]["activation_offload_plan"]["impl"], "stash")
                self.assertIsNone(merged["features"]["activation_offload_plan"]["quantizer"])
                self.assertEqual(merged["features"]["activation_offload_plan"]["apply_modules"], ["model.language_model.layers.{*}"])
                self.assertEqual(merged["features"]["swap_plan"]["capacity_mb"], 0)
                self.assertIs(merged["features"]["swap_plan"]["enable_prefetch"], False)
                self.assertEqual(merged["features"]["recompute_plan"]["op_replay_scopes"], [])


# Upstream examples/qwen3vl/qwen3vl_8B_config_v1.yaml at 2b5ed54 (sha256
# 54e4f65c75cdee2e243dcb4f237ca13021f482aff9fed9937ea3d1cd62b33103), reduced to
# the sections that matter for the B1 merge check.
UPSTREAM_QWEN3VL_8B_BASE = """parallel:
  fsdp_plan:
    apply_modules:
      - model.language_model.embed_tokens
      - model.visual
      - model.visual.deepstack_merger_list.{*}
      - model.visual.blocks.{*}
      - model.visual.merger
      - model.language_model
      - model.language_model.layers.{*}
      - lm_head
    param_dtype: bf16
model:
  model_id: qwen3_vl
  freeze:
    - model.visual
features:
  recompute: true
  recompute_plan:
    apply_modules:
      - model.visual.blocks.{*}
      - model.language_model.layers.{*}
  enable_activation_offload: true
  activation_offload_plan:
    apply_modules:
     - model.visual.blocks.{*}
     - model.language_model.layers.{*}
training:
  optimizer: adamw_swap
"""


class TestB1FrozenVisualApplyModules(unittest.TestCase):
    """B1: overlays drop frozen model.visual.blocks.{*} from both plans."""

    APPLY_SCRIPT = KIT_DIR / "mindspeed_mm_patch" / "apply_to_mindspeed_mm.py"
    LANG = ["model.language_model.layers.{*}"]

    def _merge(self, base_text: str, overlay_name: str) -> dict[str, Any]:
        import yaml  # type: ignore

        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "base.yaml"
            out_path = Path(tmp) / "merged.yaml"
            base_path.write_text(base_text, encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(self.APPLY_SCRIPT),
                    "--merge-config",
                    "--base-yaml",
                    str(base_path),
                    "--overlay-yaml",
                    str(CONFIG_DIR / overlay_name),
                    "--output-yaml",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return yaml.safe_load(out_path.read_text(encoding="utf-8"))

    def test_overlays_declare_language_only_apply_modules(self) -> None:
        import yaml  # type: ignore

        for fname in TestYamlOverlays.OVERLAY_NAMES:
            feat = yaml.safe_load((CONFIG_DIR / fname).read_text(encoding="utf-8"))["features"]
            self.assertEqual(feat["activation_offload_plan"]["apply_modules"], self.LANG, fname)
            self.assertEqual(feat["recompute_plan"]["apply_modules"], self.LANG, fname)
            self.assertEqual(feat["recompute_plan"]["op_replay_scopes"], [], fname)

    def test_merge_replaces_lists_and_drops_visual_blocks(self) -> None:
        base = UPSTREAM_QWEN3VL_8B_BASE
        for fname in TestYamlOverlays.OVERLAY_NAMES:
            merged = self._merge(base, fname)
            feat = merged["features"]
            self.assertEqual(feat["activation_offload_plan"]["apply_modules"], self.LANG, fname)
            self.assertEqual(feat["recompute_plan"]["apply_modules"], self.LANG, fname)
            self.assertNotIn("model.visual.blocks.{*}", feat["activation_offload_plan"]["apply_modules"], fname)
            self.assertNotIn("model.visual.blocks.{*}", feat["recompute_plan"]["apply_modules"], fname)
            self.assertEqual(feat["recompute_plan"]["op_replay_scopes"], [], fname)
            self.assertIs(feat["recompute"], True, fname)
            # freeze and FSDP sharding lists are untouched by the overlay
            self.assertEqual(merged["model"]["freeze"], ["model.visual"], fname)
            self.assertIn("model.visual.blocks.{*}", merged["parallel"]["fsdp_plan"]["apply_modules"], fname)

    def test_merge_replaces_rather_than_appends_lists(self) -> None:
        # Add a sentinel entry to both base lists that no overlay contains. If
        # the merge appended or unioned lists, the sentinel would survive.
        nl = chr(10)
        lang = "      - model.language_model.layers.{*}" + nl
        lines = UPSTREAM_QWEN3VL_8B_BASE.splitlines(keepends=True)
        out: list[str] = []
        inserted = 0
        section = None
        for line in lines:
            stripped = line.strip()
            if stripped in ("recompute_plan:", "activation_offload_plan:"):
                section = stripped
            if line.strip() == lang.strip() and section in ("recompute_plan:", "activation_offload_plan:"):
                out.append(line)
                out.append("      - model.extra.sentinel.{*}" + nl)
                inserted += 1
                section = None
                continue
            out.append(line)
        base = "".join(out)
        self.assertEqual(inserted, 2)
        self.assertEqual(base.count("model.extra.sentinel.{*}"), 2)
        for fname in TestYamlOverlays.OVERLAY_NAMES:
            merged = self._merge(base, fname)
            feat = merged["features"]
            self.assertEqual(feat["activation_offload_plan"]["apply_modules"], self.LANG, fname)
            self.assertEqual(feat["recompute_plan"]["apply_modules"], self.LANG, fname)


if __name__ == "__main__":
    unittest.main()
