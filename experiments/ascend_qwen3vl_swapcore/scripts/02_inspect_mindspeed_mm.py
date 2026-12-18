#!/usr/bin/env python3
"""AST inspector for MindSpeed MM SwapCore, SlabArena, ActStash, and Feature wiring.

Locates SwapCore source and unit-test files inside a MindSpeed-MM checkout (via
``--repo-root``) or an installed ``mindspeed_mm`` package, extracts exact class
names, method signatures, line ranges, ``SwapHandle``/``SwapState`` values, and
``SlabArena.__init__`` parameters via Python ``ast``, and writes a structured JSON
audit report.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

TARGET_SOURCE_FILES = (
    "swap_core.py",
    "slab_arena.py",
    "swap_manager.py",
    "act_stash.py",
    "apply_features.py",
    "feature_args.py",
)

TARGET_TEST_FILES = (
    "tests/ut_fsdp/features/memory/test_swap_core.py",
    "tests/ut_fsdp/features/memory/test_slab_preallocation.py",
    "tests/ut_fsdp/features/memory/test_act_stash.py",
)

KEY_METHOD_NAMES = (
    "__init__",
    "_wait_d2h",
    "wait_d2h",
    "consume",
    "clear",
    "swap_in",
    "swap_out",
    "evict",
    "evict_from_replicated",
    "put",
    "pop",
    "offload",
    "stash",
    "allocate",
    "free",
    "release",
)

STATE_NAME_TOKENS = (
    "HBM",
    "D2H",
    "DDR",
    "H2D",
    "REPLICATED",
    "EMPTY",
    "STATE",
    "SWAP",
)


def _unparse_opt(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    try:
        return ast.unparse(node)
    except Exception:
        return repr(node)


def _literal_or_unparse(node: ast.AST | None) -> Any:
    if node is None:
        return None
    try:
        return ast.literal_eval(node)
    except Exception:
        return _unparse_opt(node)


def _extract_parameters(args: ast.arguments) -> list[dict[str, Any]]:
    params: list[dict[str, Any]] = []

    pos_all = list(args.posonlyargs) + list(args.args)
    num_pos = len(pos_all)
    num_defaults = len(args.defaults)
    default_offset = num_pos - num_defaults

    for idx, arg in enumerate(pos_all):
        kind = "positional_only" if idx < len(args.posonlyargs) else "positional_or_keyword"
        default_node = args.defaults[idx - default_offset] if idx >= default_offset else None
        params.append(
            {
                "name": arg.arg,
                "kind": kind,
                "annotation": _unparse_opt(arg.annotation),
                "default": _unparse_opt(default_node),
            }
        )

    if args.vararg is not None:
        params.append(
            {
                "name": args.vararg.arg,
                "kind": "var_positional",
                "annotation": _unparse_opt(args.vararg.annotation),
                "default": None,
            }
        )

    for arg, default_node in zip(args.kwonlyargs, args.kw_defaults):
        params.append(
            {
                "name": arg.arg,
                "kind": "keyword_only",
                "annotation": _unparse_opt(arg.annotation),
                "default": _unparse_opt(default_node),
            }
        )

    if args.kwarg is not None:
        params.append(
            {
                "name": args.kwarg.arg,
                "kind": "var_keyword",
                "annotation": _unparse_opt(args.kwarg.annotation),
                "default": None,
            }
        )

    return params


def _format_signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    params = _extract_parameters(fn.args)
    parts: list[str] = []
    seen_posonly = any(p["kind"] == "positional_only" for p in params)
    added_posonly_slash = False
    added_kw_star = False

    for param in params:
        kind = param["kind"]
        if seen_posonly and not added_posonly_slash and kind != "positional_only":
            parts.append("/")
            added_posonly_slash = True
        if kind == "keyword_only" and not added_kw_star:
            if not any(p["kind"] == "var_positional" for p in params):
                parts.append("*")
            added_kw_star = True

        name = param["name"]
        if kind == "var_positional":
            name = f"*{name}"
        elif kind == "var_keyword":
            name = f"**{name}"

        seg = name
        if param["annotation"] is not None:
            seg += f": {param['annotation']}"
        if param["default"] is not None:
            sep = " = " if param["annotation"] is not None else "="
            seg += f"{sep}{param['default']}"
        parts.append(seg)

    if seen_posonly and not added_posonly_slash:
        parts.append("/")

    prefix = "async def " if isinstance(fn, ast.AsyncFunctionDef) else "def "
    sig = f"{prefix}{fn.name}({', '.join(parts)})"
    ret = _unparse_opt(fn.returns)
    if ret is not None:
        sig += f" -> {ret}"
    return sig


def _extract_function_info(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Any]:
    return {
        "name": fn.name,
        "lineno": fn.lineno,
        "end_lineno": getattr(fn, "end_lineno", fn.lineno),
        "is_async": isinstance(fn, ast.AsyncFunctionDef),
        "decorators": [_unparse_opt(d) for d in fn.decorator_list],
        "parameters": _extract_parameters(fn.args),
        "returns": _unparse_opt(fn.returns),
        "signature": _format_signature(fn),
    }


def _extract_class_attributes(cls: ast.ClassDef) -> list[dict[str, Any]]:
    attrs: list[dict[str, Any]] = []
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign):
            val = _literal_or_unparse(stmt.value)
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    attrs.append(
                        {
                            "name": target.id,
                            "value": val,
                            "annotation": None,
                            "lineno": stmt.lineno,
                        }
                    )
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            attrs.append(
                {
                    "name": stmt.target.id,
                    "value": _literal_or_unparse(stmt.value),
                    "annotation": _unparse_opt(stmt.annotation),
                    "lineno": stmt.lineno,
                }
            )
    return attrs


def _extract_class_info(cls: ast.ClassDef) -> dict[str, Any]:
    methods: list[dict[str, Any]] = []
    nested_classes: list[dict[str, Any]] = []
    for stmt in cls.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods.append(_extract_function_info(stmt))
        elif isinstance(stmt, ast.ClassDef):
            nested_classes.append(_extract_class_info(stmt))
    return {
        "name": cls.name,
        "bases": [_unparse_opt(b) for b in cls.bases],
        "lineno": cls.lineno,
        "end_lineno": getattr(cls, "end_lineno", cls.lineno),
        "decorators": [_unparse_opt(d) for d in cls.decorator_list],
        "attributes": _extract_class_attributes(cls),
        "methods": methods,
        "nested_classes": nested_classes,
    }


def inspect_python_file(path: Path, rel_root: Path) -> dict[str, Any]:
    source = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=str(path))
    functions: list[dict[str, Any]] = []
    classes: list[dict[str, Any]] = []
    module_constants: list[dict[str, Any]] = []

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(_extract_function_info(stmt))
        elif isinstance(stmt, ast.ClassDef):
            classes.append(_extract_class_info(stmt))
        elif isinstance(stmt, ast.Assign):
            val = _literal_or_unparse(stmt.value)
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    module_constants.append(
                        {"name": target.id, "value": val, "annotation": None, "lineno": stmt.lineno}
                    )
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            module_constants.append(
                {
                    "name": stmt.target.id,
                    "value": _literal_or_unparse(stmt.value),
                    "annotation": _unparse_opt(stmt.annotation),
                    "lineno": stmt.lineno,
                }
            )

    try:
        rel_path = str(path.resolve().relative_to(rel_root.resolve()))
    except ValueError:
        rel_path = str(path)

    return {
        "found": True,
        "path": str(path),
        "relative_path": rel_path,
        "line_count": len(source.splitlines()),
        "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "classes": classes,
        "functions": functions,
        "module_constants": module_constants,
    }


def _rank_candidate_path(path: Path) -> tuple[int, int, str]:
    parts = path.parts
    score = 0
    if "fsdp" in parts:
        score -= 4
    if "features" in parts:
        score -= 3
    if "memory" in parts:
        score -= 2
    if "tests" in parts or "ut_fsdp" in parts:
        score += 10
    return (score, len(parts), str(path))


def discover_roots(repo_root_arg: str | None) -> tuple[Path | None, Path | None, list[str]]:
    searched: list[str] = []
    if repo_root_arg:
        raw = Path(repo_root_arg).expanduser()
        searched.append(str(raw))
        if not raw.exists():
            return None, None, searched
        resolved = raw.resolve()
        if (resolved / "mindspeed_mm").is_dir():
            return resolved, resolved / "mindspeed_mm", searched
        if resolved.name == "mindspeed_mm" and resolved.is_dir():
            return resolved.parent, resolved, searched
        # Search up to depth 2 for mindspeed_mm package directory
        for child in sorted(resolved.glob("**/mindspeed_mm")):
            if child.is_dir() and len(child.relative_to(resolved).parts) <= 3:
                return resolved, child, searched
        return resolved, resolved, searched

    spec = importlib.util.find_spec("mindspeed_mm")
    if spec is None:
        searched.append("importlib.util.find_spec('mindspeed_mm') -> None")
        return None, None, searched

    pkg_root: Path | None = None
    if spec.submodule_search_locations:
        loc = next(iter(spec.submodule_search_locations), None)
        if loc:
            pkg_root = Path(loc).resolve()
    elif spec.origin:
        pkg_root = Path(spec.origin).resolve().parent

    if pkg_root is None or not pkg_root.exists():
        searched.append(f"mindspeed_mm spec location missing ({pkg_root})")
        return None, None, searched

    searched.append(str(pkg_root))
    return pkg_root.parent, pkg_root, searched


def locate_target_files(repo_root: Path, pkg_root: Path) -> tuple[dict[str, Path | None], dict[str, Path | None]]:
    search_bases: list[Path] = []
    for base in (pkg_root, repo_root):
        if base.is_dir() and base not in search_bases:
            search_bases.append(base)

    sources: dict[str, Path | None] = {}
    for fname in TARGET_SOURCE_FILES:
        matches: list[Path] = []
        for base in search_bases:
            for candidate in base.rglob(fname):
                if candidate.is_file() and candidate not in matches:
                    matches.append(candidate)
        if matches:
            matches.sort(key=_rank_candidate_path)
            sources[fname] = matches[0]
        else:
            sources[fname] = None

    tests: dict[str, Path | None] = {}
    for rel_test in TARGET_TEST_FILES:
        direct = repo_root / rel_test
        if direct.is_file():
            tests[rel_test] = direct
            continue
        test_name = Path(rel_test).name
        matches = [p for p in repo_root.rglob(test_name) if p.is_file()]
        if matches:
            matches.sort(key=_rank_candidate_path)
            tests[rel_test] = matches[0]
        else:
            tests[rel_test] = None

    return sources, tests


def _extract_highlights(source_reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    swap_handle_states: list[dict[str, Any]] = []
    slab_arena_init: list[dict[str, Any]] = []
    key_methods: list[dict[str, Any]] = []
    feature_wiring: list[dict[str, Any]] = []

    def _visit_class(fname: str, cls: dict[str, Any], prefix: str = "") -> None:
        qual = f"{prefix}{cls['name']}"
        cls_upper = cls["name"].upper()
        base_str = " ".join(b or "" for b in cls.get("bases", []))
        is_state_container = (
            "ENUM" in base_str.upper()
            or "STATE" in cls_upper
            or "STATUS" in cls_upper
            or "SWAPHANDLE" in cls_upper
        )
        for attr in cls.get("attributes", []):
            name_up = attr["name"].upper()
            if is_state_container and (
                "ENUM" in base_str.upper()
                or "STATE" in cls_upper
                or any(tok in name_up for tok in STATE_NAME_TOKENS)
            ):
                swap_handle_states.append(
                    {
                        "file": fname,
                        "container": qual,
                        "name": attr["name"],
                        "value": attr["value"],
                        "annotation": attr["annotation"],
                        "lineno": attr["lineno"],
                    }
                )
        if fname == "slab_arena.py" and ("slabarena" in cls["name"].lower() or "arena" in cls["name"].lower()):
            for method in cls.get("methods", []):
                if method["name"] == "__init__":
                    slab_arena_init.append(
                        {
                            "file": fname,
                            "class": qual,
                            "lineno": method["lineno"],
                            "end_lineno": method["end_lineno"],
                            "signature": method["signature"],
                            "parameters": method["parameters"],
                        }
                    )
        for method in cls.get("methods", []):
            if method["name"] in KEY_METHOD_NAMES:
                key_methods.append(
                    {
                        "file": fname,
                        "class": qual,
                        "method": method["name"],
                        "lineno": method["lineno"],
                        "end_lineno": method["end_lineno"],
                        "signature": method["signature"],
                    }
                )
        if fname in ("feature_args.py", "apply_features.py"):
            tokens = ("offload", "swap", "stash", "slab", "activation", "compress", "prefetch")
            if any(tok in cls["name"].lower() for tok in tokens):
                feature_wiring.append(
                    {
                        "file": fname,
                        "kind": "class",
                        "name": qual,
                        "lineno": cls["lineno"],
                        "end_lineno": cls["end_lineno"],
                        "attributes": cls.get("attributes", []),
                    }
                )
            for attr in cls.get("attributes", []):
                if any(tok in attr["name"].lower() for tok in tokens) and not any(
                    tok in cls["name"].lower() for tok in tokens
                ):
                    feature_wiring.append(
                        {
                            "file": fname,
                            "kind": "attribute",
                            "name": f"{qual}.{attr['name']}",
                            "lineno": attr["lineno"],
                            "value": attr["value"],
                            "annotation": attr["annotation"],
                        }
                    )
        for nested in cls.get("nested_classes", []):
            _visit_class(fname, nested, prefix=f"{qual}.")

    for fname, rep in source_reports.items():
        if not rep.get("found"):
            continue
        for cls in rep.get("classes", []):
            _visit_class(fname, cls)
        for fn in rep.get("functions", []):
            if fn["name"] in KEY_METHOD_NAMES:
                key_methods.append(
                    {
                        "file": fname,
                        "class": None,
                        "method": fn["name"],
                        "lineno": fn["lineno"],
                        "end_lineno": fn["end_lineno"],
                        "signature": fn["signature"],
                    }
                )
            if fname in ("feature_args.py", "apply_features.py"):
                tokens = ("offload", "swap", "stash", "activation", "apply")
                if any(tok in fn["name"].lower() for tok in tokens):
                    feature_wiring.append(
                        {
                            "file": fname,
                            "kind": "function",
                            "name": fn["name"],
                            "lineno": fn["lineno"],
                            "end_lineno": fn["end_lineno"],
                            "signature": fn["signature"],
                        }
                    )
        if fname == "swap_core.py":
            for const in rep.get("module_constants", []):
                name_up = const["name"].upper()
                if any(tok in name_up for tok in STATE_NAME_TOKENS):
                    swap_handle_states.append(
                        {
                            "file": fname,
                            "container": "<module>",
                            "name": const["name"],
                            "value": const["value"],
                            "annotation": const["annotation"],
                            "lineno": const["lineno"],
                        }
                    )

    return {
        "swap_handle_states": swap_handle_states,
        "slab_arena_init": slab_arena_init,
        "key_methods": key_methods,
        "feature_wiring": feature_wiring,
    }


def inspect_mindspeed_mm(repo_root_arg: str | None) -> tuple[dict[str, Any], int]:
    repo_root, pkg_root, searched = discover_roots(repo_root_arg)
    if repo_root is None or pkg_root is None:
        return (
            {
                "status": "not_found",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "error": "Unable to locate MindSpeed MM repository or installed mindspeed_mm package.",
                "searched": searched,
                "hint": "Pass --repo-root /path/to/MindSpeed-MM or install mindspeed_mm in the active Python environment.",
            },
            2,
        )

    sources_map, tests_map = locate_target_files(repo_root, pkg_root)
    found_sources = sum(1 for p in sources_map.values() if p is not None)
    if found_sources == 0:
        return (
            {
                "status": "not_found",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "repo_root": str(repo_root),
                "package_root": str(pkg_root),
                "error": "Located root directory but none of the expected SwapCore/Feature files were found.",
                "expected_files": list(TARGET_SOURCE_FILES),
                "searched": searched,
            },
            2,
        )

    source_reports: dict[str, dict[str, Any]] = {}
    for fname, path in sources_map.items():
        if path is None:
            source_reports[fname] = {"found": False, "path": None}
        else:
            source_reports[fname] = inspect_python_file(path, repo_root)

    test_reports: dict[str, dict[str, Any]] = {}
    for rel_test, path in tests_map.items():
        if path is None:
            test_reports[rel_test] = {"found": False, "path": None}
        else:
            info = inspect_python_file(path, repo_root)
            test_reports[rel_test] = {
                "found": True,
                "path": info["path"],
                "relative_path": info["relative_path"],
                "line_count": info["line_count"],
                "test_classes": [
                    {
                        "name": c["name"],
                        "lineno": c["lineno"],
                        "test_methods": [m["name"] for m in c["methods"] if m["name"].startswith("test")],
                    }
                    for c in info["classes"]
                ],
                "test_functions": [f["name"] for f in info["functions"] if f["name"].startswith("test")],
            }

    highlights = _extract_highlights(source_reports)
    report = {
        "status": "ok",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(repo_root),
        "package_root": str(pkg_root),
        "found_source_count": found_sources,
        "expected_source_count": len(TARGET_SOURCE_FILES),
        "found_test_count": sum(1 for t in test_reports.values() if t["found"]),
        "expected_test_count": len(TARGET_TEST_FILES),
        "sources": source_reports,
        "tests": test_reports,
        "highlights": highlights,
    }
    return report, 0


def format_summary(report: dict[str, Any]) -> str:
    if report.get("status") != "ok":
        return (
            f"[mindspeed_mm audit] FAILED ({report.get('status')}): {report.get('error')}\n"
            f"  searched: {report.get('searched')}"
        )

    lines = [
        "=== MindSpeed MM SwapCore AST Audit ===",
        f"Repo Root:    {report['repo_root']}",
        f"Package Root: {report['package_root']}",
        f"Sources:      {report['found_source_count']}/{report['expected_source_count']} located",
        f"UT Files:     {report['found_test_count']}/{report['expected_test_count']} located",
        "",
        "Located Source Files:",
    ]
    for fname, info in report["sources"].items():
        if info.get("found"):
            cls_names = ", ".join(c["name"] for c in info["classes"]) or "<none>"
            lines.append(f"  [OK] {fname:18s} -> {info['relative_path']} ({info['line_count']} lines; classes: {cls_names})")
        else:
            lines.append(f"  [MISSING] {fname}")

    lines.append("")
    lines.append("Located Unit Tests:")
    for tname, info in report["tests"].items():
        if info.get("found"):
            lines.append(f"  [OK] {tname} ({info['line_count']} lines)")
        else:
            lines.append(f"  [MISSING] {tname}")

    hl = report["highlights"]
    lines.append("")
    lines.append("SwapHandle / SwapState Definitions:")
    if hl["swap_handle_states"]:
        for st in hl["swap_handle_states"]:
            lines.append(f"  L{st['lineno']}: {st['container']}.{st['name']} = {st['value']!r}")
    else:
        lines.append("  (none detected)")

    lines.append("")
    lines.append("SlabArena.__init__:")
    if hl["slab_arena_init"]:
        for item in hl["slab_arena_init"]:
            lines.append(f"  {item['file']}:L{item['lineno']}-{item['end_lineno']} {item['class']}: {item['signature']}")
    else:
        lines.append("  (none detected)")

    lines.append("")
    lines.append("Key SwapCore Methods (_wait_d2h / consume / clear / swap_in / etc.):")
    for km in hl["key_methods"]:
        owner = f"{km['class']}." if km["class"] else ""
        lines.append(f"  {km['file']}:L{km['lineno']}-{km['end_lineno']} {owner}{km['signature']}")

    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect MindSpeed MM SwapCore/SlabArena/ActStash/Feature AST signatures."
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Path to MindSpeed-MM checkout (optional; auto-discovers installed mindspeed_mm if omitted).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write JSON audit report to this path (writes JSON to stdout if omitted).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report, exit_code = inspect_mindspeed_mm(args.repo_root)
    payload_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    summary_text = format_summary(report)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload_text, encoding="utf-8")
        print(summary_text)
        print(f"\nAudit JSON written to: {out_path}")
    else:
        print(summary_text, file=sys.stderr)
        sys.stdout.write(payload_text)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
