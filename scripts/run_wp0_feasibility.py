#!/usr/bin/env python3
"""Run WP0 server memory, DRAM traffic amplification, and 8-GPU throughput feasibility models."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from act_cpu_offload.cli import cmd_wp0  # noqa: E402

if __name__ == "__main__":
    cfg = ROOT / "configs" / "experiments" / "wp0_feasibility.json"
    raise SystemExit(cmd_wp0(str(cfg) if cfg.exists() else None))
