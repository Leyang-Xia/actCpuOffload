"""Structure validation tests for the Colab T4 async offload notebook and runbook."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TestColabNotebook(unittest.TestCase):
    def test_notebook_structure_and_required_cells(self) -> None:
        nb_path = ROOT / "notebooks" / "async_adacode_colab_t4.ipynb"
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
        required_snippets = [
            "torch.cuda.get_device_name",
            "cmake -S native -B native/build",
            "act_codec_shared",
            "unittest discover -s tests",
            "scripts/run_cuda_adacode_offload.py",
            "--mode all",
            "--prefetch-depth",
            "--bf16-fallback auto",
            "results/async_adacode_colab_t4.json",
            "results/async_adacode_colab_t4.html",
            "files.download",
        ]
        for snippet in required_snippets:
            self.assertIn(snippet, joined_code, f"missing notebook snippet: {snippet}")

    def test_runbook_exists_and_documents_t4_command(self) -> None:
        doc_path = ROOT / "docs" / "async_adacode_colab.md"
        self.assertTrue(doc_path.is_file(), f"missing runbook: {doc_path}")
        text = doc_path.read_text(encoding="utf-8")
        self.assertIn("T4", text)
        self.assertIn("scripts/run_cuda_adacode_offload.py", text)
        self.assertIn("results/async_adacode_colab_t4.json", text)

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


if __name__ == "__main__":
    unittest.main()
