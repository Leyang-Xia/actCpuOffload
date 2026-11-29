#!/usr/bin/env python3
"""Run WP2 codec evaluation comparing AdaCode variants, ExpHuffman, BitPlane, and Raw."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from act_cpu_offload.cli import cmd_wp2  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(cmd_wp2())
