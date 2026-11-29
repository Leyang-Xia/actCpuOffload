#!/usr/bin/env python3
"""Run WP4/WP5 discrete-event simulation sweep over LIFO and 1F1B traces."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from act_cpu_offload.cli import cmd_wp4  # noqa: E402

if __name__ == "__main__":
    cfg = ROOT / "configs" / "experiments" / "wp4_1f1b_sim.json"
    raise SystemExit(cmd_wp4(str(cfg) if cfg.exists() else None))
