"""Tests for the CUDA offload harness that do not require a GPU."""

import unittest

from act_cpu_offload.offload import CudaAdaCodeOffload, OffloadStats


class TestCudaOffloadSupport(unittest.TestCase):
    def test_stats_ratio_and_serialization(self) -> None:
        stats = OffloadStats(raw_bytes=200, compressed_bytes=125)
        self.assertEqual(stats.compression_ratio, 1.6)
        self.assertEqual(stats.as_dict()["compression_ratio"], 1.6)

    def test_mode_validation_happens_without_torch(self) -> None:
        with self.assertRaises(ValueError):
            CudaAdaCodeOffload(object(), mode="invalid")


if __name__ == "__main__":
    unittest.main()
