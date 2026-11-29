#!/usr/bin/env python3
"""[Priority #1] Verify AdaCode bit-exactness, selector ablation, and online adjuster."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from act_cpu_offload.cli import cmd_adacode  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(cmd_adacode())
