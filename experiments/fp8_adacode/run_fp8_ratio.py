"""Synthetic FP8 AdaCode compression-rate entry (kept for compatibility).

Delegates to run_fp8_intranet.py --synthetic, so the printed table and the JSON
summary use the percentage definition from AGENTS.md:

    压缩率 = (1 - 压后大小 / 压前大小) × 100%

Extra arguments are passed through, e.g. --output-json PATH, --n, --seed.
Unlike the earlier version, this entry does not overwrite fp8_ratio_results.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_fp8_intranet import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["--synthetic", *sys.argv[1:]]))
