"""Regression test enforcing the repository-wide hard constraint on compression rate reporting.

Canonical formula (see AGENTS.md):
    compression_rate_pct = (1 - compressed_bytes / raw_bytes) * 100%
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

# Explicitly permitted lines that state the prohibition itself (negative examples).
_ALLOWED_PROHIBITION_MARKERS = (
    "严禁",
    "禁止",
    "死限制",
)

_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("legacy term 压缩比", re.compile(r"压缩比")),
    ("table header | CR |", re.compile(r"\|\s*CR\s*\|")),
    ("qualified legacy CR label", re.compile(r"\b(AdaCode|Top-K|Contig|Contig/ZA|Zero-Aware|Effective|Step-0|0\.6B|1\.7B)\s+CR\b")),
    ("CR_eff identifier", re.compile(r"\bCR_\{?eff")),
    ("inline CR assignment", re.compile(r"\bCR\s*[=：:]")),
    ("bold CR value", re.compile(r"\bCR\s*\*\*")),
    ("backtick CR multiplier", re.compile(r"\bCR\s*`[0-9]")),
    ("legacy DRAM traffic formula (4+2/r or 5+3/r or 2/r)", re.compile(r"\b[45]\s*\+\s*[23]/r\b|\b2/r\b")),
)


class TestDocCompressionMetricRule(unittest.TestCase):
    def test_hard_constraint_documented(self) -> None:
        agents_md = REPO_ROOT / "AGENTS.md"
        self.assertTrue(agents_md.is_file(), "Missing AGENTS.md at repo root.")
        agents_text = agents_md.read_text(encoding="utf-8")
        self.assertIn("1 -", agents_text)
        self.assertIn("100\\%", agents_text)
        self.assertIn("压后大小", agents_text)
        self.assertIn("压前大小", agents_text)
        self.assertIn("allocated_bytes + metadata_bytes + raw_fallback_bytes", agents_text)

        proto_md = REPO_ROOT / "docs/ascend/deepseek_handoff_and_feedback_protocol.md"
        self.assertTrue(proto_md.is_file())
        proto_text = proto_md.read_text(encoding="utf-8")
        self.assertIn("死限制：压缩率唯一口径", proto_text)
        self.assertIn("(1 - 压后大小 / 压前大小) × 100%", proto_text)

    def test_no_legacy_compression_ratio_terms_in_docs(self) -> None:
        md_files = (
            [REPO_ROOT / "README.md"]
            + sorted((REPO_ROOT / "docs").rglob("*.md"))
            + sorted((REPO_ROOT / "experiments").rglob("*.md"))
        )
        violations: list[str] = []
        for path in md_files:
            rel = path.relative_to(REPO_ROOT)
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if any(marker in line for marker in _ALLOWED_PROHIBITION_MARKERS):
                    continue
                for label, pattern in _FORBIDDEN_PATTERNS:
                    if pattern.search(line):
                        violations.append(f"{rel}:{lineno}: [{label}] {line.strip()}")
        self.assertEqual(
            violations,
            [],
            "Found legacy compression-ratio wording violating AGENTS.md:\n" + "\n".join(violations),
        )


if __name__ == "__main__":
    unittest.main()
