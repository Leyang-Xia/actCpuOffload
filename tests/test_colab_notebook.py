"""Structure validation tests for the Phase 0/1 Colab notebook and evaluation report."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TestColabNotebook(unittest.TestCase):
    def test_phase0_colab_notebook_structure(self) -> None:
        nb_path = ROOT / "notebooks" / "phase0_adacode_colab.ipynb"
        self.assertTrue(nb_path.is_file(), f"missing notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 6)

        code_sources: list[str] = []
        for cell in cells:
            self.assertIn("cell_type", cell)
            self.assertIn("source", cell)
            src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
            if cell["cell_type"] == "code":
                self.assertIn("execution_count", cell)
                self.assertIn("outputs", cell)
                code_sources.append(src)

        joined_code = "\n".join(code_sources)
        for snippet in (
            "torch.cuda.get_device_name",
            "cmake -S native -B native/build",
            "test_runtime",
            "bench_phase0",
            "unittest discover -s tests",
            "scripts/run_cuda_adacode_offload.py",
            "scripts/run_1f1b_offload_bench.py",
            "--bf16-fallback auto",
            "--output results/phase0_cuda_offload.json",
            "--html results/phase0_cuda_offload.html",
            "results/phase1_1f1b_bench.json",
            "files.download",
        ):
            self.assertIn(snippet, joined_code, f"missing phase0 notebook snippet: {snippet}")

    def test_evaluation_report_documents_notebook_and_benchmarks(self) -> None:
        doc_path = ROOT / "docs" / "reports" / "phase0_phase1_evaluation.md"
        self.assertTrue(doc_path.is_file(), f"missing evaluation report: {doc_path}")
        text = doc_path.read_text(encoding="utf-8")
        for snippet in (
            "notebooks/phase0_adacode_colab.ipynb",
            "scripts/run_cuda_adacode_offload.py",
            "scripts/run_1f1b_offload_bench.py",
        ):
            self.assertIn(snippet, text, f"missing evaluation report reference: {snippet}")


if __name__ == "__main__":
    unittest.main()
