#!/usr/bin/env python3
"""Run WP1 BF16 operator entropy, KL codebook drift, and 1F1B lifecycle analysis."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from act_cpu_offload.cli import cmd_wp1  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(cmd_wp1())
