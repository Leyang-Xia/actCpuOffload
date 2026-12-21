#!/usr/bin/env python3
"""Sync, verify, apply, revert, and config-merge MindSpeed-MM SwapCore AdaCode patch.

Usage examples:
  # Check current patch status against manifest.json SHA-256 checksums
  python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
      --mindspeed-mm-root /workspace/MindSpeed-MM --status

  # Dry-run git apply check
  python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
      --mindspeed-mm-root /workspace/MindSpeed-MM --check

  # Apply cleanly on a dedicated branch and run all 4 SwapCore unit test suites
  python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
      --mindspeed-mm-root /workspace/MindSpeed-MM \
      --apply --create-branch feat/swapcore-adacode-compression --run-tests

  # Revert cleanly back to upstream snapshot
  python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
      --mindspeed-mm-root /workspace/MindSpeed-MM --revert

  # Deep-merge a MindSpeed-MM base YAML with a controlled-variable overlay YAML
  python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
      --merge-config \
      --base-yaml /workspace/MindSpeed-MM/examples/qwen3vl/qwen3vl_8B_config_v1.yaml \
      --overlay-yaml experiments/ascend_qwen3vl_swapcore/configs/qwen3vl_8b_stash_adacode_ondemand.overlay.yaml \
      --output-yaml ./configs_merged/qwen3vl_8b_adacode_ondemand.yaml
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

PATCH_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = PATCH_DIR / "manifest.json"
REPO_ROOT = PATCH_DIR.parents[2]
UT_REL_PATHS = (
    "tests/ut_fsdp/features/memory/test_swap_core.py",
    "tests/ut_fsdp/features/memory/test_slab_preallocation.py",
    "tests/ut_fsdp/features/memory/test_act_stash.py",
    "tests/ut_fsdp/features/memory/test_swap_core_adacode.py",
)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> tuple[dict[str, Any], Path]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    patch_path = manifest_path.parent / manifest["patch_file"]
    if not patch_path.is_file():
        raise FileNotFoundError(f"Patch file not found: {patch_path}")
    actual_sha = _sha256_file(patch_path)
    expected_sha = manifest.get("patch_sha256")
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(
            f"Patch SHA-256 mismatch for {patch_path}: expected {expected_sha}, got {actual_sha}"
        )
    return manifest, patch_path


def inspect_status(mm_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    file_states: list[dict[str, Any]] = []
    all_base = True
    all_patched = True
    any_missing_base = False
    any_patched = False
    any_unknown = False

    for entry in manifest["files"]:
        rel = entry["path"]
        action = entry["action"]
        target = mm_root / rel
        cur_sha = _sha256_file(target)
        base_sha = entry.get("base_sha256")
        patched_sha = entry.get("patched_sha256")

        if action == "add":
            if cur_sha is None:
                state = "UNPATCHED"
                all_patched = False
            elif cur_sha == patched_sha:
                state = "PATCHED"
                all_base = False
                any_patched = True
            else:
                state = "DRIFTED"
                all_base = False
                all_patched = False
                any_unknown = True
        else:
            if cur_sha is None:
                state = "MISSING"
                all_base = False
                all_patched = False
                any_missing_base = True
            elif cur_sha == base_sha:
                state = "UNPATCHED"
                all_patched = False
            elif cur_sha == patched_sha:
                state = "PATCHED"
                all_base = False
                any_patched = True
            else:
                state = "DRIFTED"
                all_base = False
                all_patched = False
                any_unknown = True

        file_states.append(
            {
                "path": rel,
                "action": action,
                "state": state,
                "current_sha256": cur_sha,
                "base_sha256": base_sha,
                "patched_sha256": patched_sha,
            }
        )

    if all_patched:
        overall = "PATCHED_EXACT"
    elif all_base:
        overall = "UNPATCHED_EXACT"
    elif any_missing_base or (any_unknown and not any_patched):
        overall = "BASE_MISMATCH"
    else:
        overall = "PARTIAL_OR_DRIFTED"

    head_commit = None
    if (mm_root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(mm_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            head_commit = proc.stdout.strip()

    return {
        "mindspeed_mm_root": str(mm_root),
        "upstream_commit": manifest["upstream_commit"],
        "repo_head_commit": head_commit,
        "status": overall,
        "files": file_states,
    }


def _run_git_apply(mm_root: Path, patch_path: Path, extra_args: list[str]) -> subprocess.CompletedProcess[str]:
    cmd = ["git", "-C", str(mm_root), "apply", *extra_args, str(patch_path)]
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _check_branch_and_create(mm_root: Path, branch_name: str) -> None:
    if not (mm_root / ".git").exists():
        raise RuntimeError(f"--create-branch requires a git repository at {mm_root}")
    cur = subprocess.run(
        ["git", "-C", str(mm_root), "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if cur.returncode == 0 and cur.stdout.strip() == branch_name:
        print(f"[info] Already on branch {branch_name}")
        return
    exists = subprocess.run(
        ["git", "-C", str(mm_root), "show-ref", "--verify", "--quiet", f"refs/heads/{branch_name}"],
        check=False,
    )
    cmd = (
        ["git", "-C", str(mm_root), "checkout", branch_name]
        if exists.returncode == 0
        else ["git", "-C", str(mm_root), "checkout", "-b", branch_name]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to switch/create branch {branch_name!r}: {proc.stderr.strip()}")
    print(f"[ok] Active branch: {branch_name}")


def _py_compile_targets(mm_root: Path, manifest: dict[str, Any]) -> None:
    paths = [str(mm_root / entry["path"]) for entry in manifest["files"]]
    proc = subprocess.run(
        [sys.executable, "-m", "py_compile", *paths],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"py_compile failed:\n{proc.stderr or proc.stdout}")
    print(f"[ok] py_compile passed for {len(paths)} files")


def _verify_act_cpu_offload_import(env: dict[str, str]) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import act_cpu_offload.ascend.swap_codec as sc; print(sc.__file__)",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Failed to import act_cpu_offload.ascend.swap_codec. "
            "Install via `pip install --no-deps -e .` or add src/ to PYTHONPATH.\n"
            f"{proc.stderr or proc.stdout}"
        )
    print(f"[ok] act_cpu_offload import verified: {proc.stdout.strip()}")


def _run_ut_suites(mm_root: Path) -> None:
    env = dict(os.environ)
    env["NON_MEGATRON"] = "true"
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [str(mm_root), str(REPO_ROOT / "src")]
    if existing_pp:
        pp_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    _verify_act_cpu_offload_import(env)

    test_files = [str(mm_root / rel) for rel in UT_REL_PATHS]
    missing = [p for p in test_files if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing expected UT file(s): {missing}")

    cmd = [sys.executable, "-m", "pytest", *test_files, "-v"]
    print(f"[run] {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env, cwd=str(mm_root), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pytest failed with exit code {proc.returncode}")
    print("[ok] All 4 MindSpeed-MM SwapCore UT suites passed")


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in overlay.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def merge_yaml_configs(base_yaml: Path, overlay_yaml: Path, output_yaml: Path) -> None:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PyYAML is required for --merge-config (pip install pyyaml)") from exc

    if not base_yaml.is_file():
        raise FileNotFoundError(f"Base YAML not found: {base_yaml}")
    if not overlay_yaml.is_file():
        raise FileNotFoundError(f"Overlay YAML not found: {overlay_yaml}")

    base_data = yaml.safe_load(base_yaml.read_text(encoding="utf-8")) or {}
    overlay_data = yaml.safe_load(overlay_yaml.read_text(encoding="utf-8")) or {}
    if not isinstance(base_data, dict) or not isinstance(overlay_data, dict):
        raise ValueError("Both base YAML and overlay YAML must be mappings at top level")

    merged = _deep_merge(base_data, overlay_data)
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Merged from:\n"
        f"#   base:    {base_yaml}\n"
        f"#   overlay: {overlay_yaml}\n"
    )
    output_yaml.write_text(
        header + yaml.safe_dump(merged, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"[ok] Wrote merged config to {output_yaml}")


def _print_status_report(report: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, indent=2))
        return
    print(f"MindSpeed-MM root: {report['mindspeed_mm_root']}")
    print(f"Upstream commit:   {report['upstream_commit']}")
    print(f"Repo HEAD commit:  {report['repo_head_commit'] or 'N/A (not a git repo)'}")
    print(f"Status:            {report['status']}")
    for entry in report["files"]:
        print(f"  - [{entry['state']:9s}] ({entry['action']:6s}) {entry['path']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync, check, apply, revert, and merge MindSpeed-MM SwapCore AdaCode patch."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--status", action="store_true", help="Inspect SHA-256 patch state of MindSpeed-MM")
    mode.add_argument("--check", action="store_true", help="Verify checksums and dry-run git apply --check")
    mode.add_argument("--apply", action="store_true", help="Apply patch idempotently and run py_compile")
    mode.add_argument("--revert", action="store_true", help="Revert patch cleanly back to upstream base")
    mode.add_argument("--merge-config", action="store_true", help="Deep-merge base YAML with an overlay YAML")

    parser.add_argument("--mindspeed-mm-root", type=Path, help="Path to MindSpeed-MM repository root")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH, help="Path to manifest.json")
    parser.add_argument("--create-branch", type=str, default=None, help="Create/checkout git branch before --apply")
    parser.add_argument("--allow-drift", action="store_true", help="Allow 3-way apply when base file hashes differ")
    parser.add_argument("--run-tests", action="store_true", help="Run all 4 SwapCore pytest suites after --apply")
    parser.add_argument("--json", action="store_true", help="Emit JSON output for --status")

    parser.add_argument("--base-yaml", type=Path, help="Base MindSpeed-MM YAML for --merge-config")
    parser.add_argument("--overlay-yaml", type=Path, help="Overlay YAML for --merge-config")
    parser.add_argument("--output-yaml", type=Path, help="Output merged YAML path for --merge-config")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.merge_config:
        if not args.base_yaml or not args.overlay_yaml or not args.output_yaml:
            parser.error("--merge-config requires --base-yaml, --overlay-yaml, and --output-yaml")
        try:
            merge_yaml_configs(args.base_yaml, args.overlay_yaml, args.output_yaml)
            return 0
        except Exception as exc:
            print(f"[error] {exc}", file=sys.stderr)
            return 1

    if not args.mindspeed_mm_root:
        parser.error("--mindspeed-mm-root is required for --status/--check/--apply/--revert")

    mm_root = args.mindspeed_mm_root.expanduser().resolve()
    if not mm_root.is_dir():
        print(f"[error] MindSpeed-MM root directory does not exist: {mm_root}", file=sys.stderr)
        return 1

    try:
        manifest, patch_path = load_manifest(args.manifest.expanduser().resolve())
        report = inspect_status(mm_root, manifest)

        if args.status:
            _print_status_report(report, as_json=args.json)
            return 0

        if args.check:
            _print_status_report(report, as_json=args.json)
            if report["status"] == "PATCHED_EXACT":
                print("[ok] Already cleanly patched.")
                return 0
            if report["status"] != "UNPATCHED_EXACT" and not args.allow_drift:
                print(
                    f"[error] Refusing check on status={report['status']}; "
                    "reset to baseline commit or pass --allow-drift.",
                    file=sys.stderr,
                )
                return 2
            check_args = ["--check", "--3way"] if args.allow_drift else ["--check"]
            proc = _run_git_apply(mm_root, patch_path, check_args)
            if proc.returncode != 0:
                print(f"[error] git apply --check failed:\n{proc.stderr or proc.stdout}", file=sys.stderr)
                return 1
            print("[ok] git apply --check passed cleanly.")
            return 0

        if args.apply:
            if report["status"] == "PATCHED_EXACT":
                print("[ok] Already PATCHED_EXACT (idempotent skip).")
                _py_compile_targets(mm_root, manifest)
                if args.run_tests:
                    _run_ut_suites(mm_root)
                return 0
            if report["status"] != "UNPATCHED_EXACT" and not args.allow_drift:
                _print_status_report(report, as_json=False)
                print(
                    f"[error] Refusing apply on status={report['status']}; "
                    "reset MindSpeed-MM to baseline commit "
                    f"{manifest['upstream_commit']} or pass --allow-drift.",
                    file=sys.stderr,
                )
                return 2
            if args.create_branch:
                _check_branch_and_create(mm_root, args.create_branch)
            apply_args = ["--3way"] if args.allow_drift else []
            proc = _run_git_apply(mm_root, patch_path, apply_args)
            if proc.returncode != 0:
                print(f"[error] git apply failed:\n{proc.stderr or proc.stdout}", file=sys.stderr)
                return 1
            post_report = inspect_status(mm_root, manifest)
            if not args.allow_drift and post_report["status"] != "PATCHED_EXACT":
                _print_status_report(post_report, as_json=False)
                print("[error] Post-apply SHA-256 verification did not reach PATCHED_EXACT.", file=sys.stderr)
                return 1
            print(f"[ok] Applied {patch_path.name} -> status={post_report['status']}")
            _py_compile_targets(mm_root, manifest)
            if args.run_tests:
                _run_ut_suites(mm_root)
            return 0

        if args.revert:
            if report["status"] == "UNPATCHED_EXACT":
                print("[ok] Already UNPATCHED_EXACT (idempotent skip).")
                return 0
            proc = _run_git_apply(mm_root, patch_path, ["-R"])
            if proc.returncode != 0:
                print(f"[error] git apply -R failed:\n{proc.stderr or proc.stdout}", file=sys.stderr)
                return 1
            post_report = inspect_status(mm_root, manifest)
            if post_report["status"] != "UNPATCHED_EXACT":
                _print_status_report(post_report, as_json=False)
                print("[error] Post-revert SHA-256 verification did not reach UNPATCHED_EXACT.", file=sys.stderr)
                return 1
            print("[ok] Reverted cleanly -> status=UNPATCHED_EXACT")
            return 0

    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
