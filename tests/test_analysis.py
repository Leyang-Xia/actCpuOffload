"""Unit tests for WP0/WP1 BF16, entropy, short-code, and system analytical models."""

from array import array
import math
import unittest

from act_cpu_offload.analysis.bf16 import (
    bf16_u16_to_float,
    bytes_to_u16_array,
    float_to_bf16_u16,
    is_inf_u16,
    is_nan_u16,
    is_subnormal_u16,
    is_zero_u16,
    pack_bf16,
    u16_array_to_bytes,
    unpack_bf16,
)
from act_cpu_offload.analysis.entropy import (
    best_contiguous_range,
    exponent_histogram,
    historical_codebook_loss,
    ideal_capacity_reduction,
    ideal_exponent_cr,
    kl_divergence,
    shannon_entropy,
)
from act_cpu_offload.analysis.short_code_model import (
    adacode_topk_select,
    contiguous_opt_select,
    short_code_bits_per_value,
    short_code_cr,
    should_prefer_4bit_over_3bit,
    zero_aware_select,
)
from act_cpu_offload.analysis.system_model import (
    evaluate_codec_throughput_feasibility,
    evaluate_dram_traffic,
    evaluate_server_memory_savings,
    required_codec_cr_for_target_reduction,
)
from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor


class TestAnalysisModels(unittest.TestCase):
    def test_bf16_helpers_and_special_values(self) -> None:
        self.assertTrue(is_zero_u16(0x0000))
        self.assertTrue(is_zero_u16(0x8000))
        self.assertTrue(is_subnormal_u16(0x0001))
        self.assertTrue(is_subnormal_u16(0x807F))
        self.assertTrue(is_inf_u16(0x7F80))
        self.assertTrue(is_inf_u16(0xFF80))
        self.assertTrue(is_nan_u16(0x7FC0))
        self.assertTrue(is_nan_u16(0xFFFF))

        u16_one = float_to_bf16_u16(1.0)
        self.assertEqual(u16_one, 0x3F80)
        self.assertAlmostEqual(bf16_u16_to_float(u16_one), 1.0)
        self.assertEqual(unpack_bf16(u16_one), (0, 127, 0))
        self.assertEqual(pack_bf16(0, 127, 0), 0x3F80)

        arr = array("H", [0x0000, 0x8000, 0x3F80, 0x7FC1])
        self.assertEqual(bytes_to_u16_array(u16_array_to_bytes(arr)), arr)

    def test_report_ideal_cr_and_short_code_crossover(self) -> None:
        self.assertAlmostEqual(ideal_exponent_cr(2.0), 1.600, places=3)
        self.assertAlmostEqual(ideal_exponent_cr(3.0), 1.4545, places=3)
        self.assertAlmostEqual(ideal_capacity_reduction(3.0), 0.3125, places=4)
        self.assertAlmostEqual(short_code_bits_per_value(3, 0.0), 11.0)
        self.assertAlmostEqual(short_code_cr(3, 0.0), 16.0 / 11.0, places=5)
        self.assertFalse(should_prefer_4bit_over_3bit(0.20, 0.08))  # diff = 0.12 <= 0.125
        self.assertTrue(should_prefer_4bit_over_3bit(0.20, 0.07))   # diff = 0.13 > 0.125

    def test_report_system_and_traffic_numbers(self) -> None:
        mem = evaluate_server_memory_savings(512.0, 0.50, 1.45, 4.0, 0.05)
        self.assertAlmostEqual(mem.saved_gb, 66.62, places=2)
        self.assertAlmostEqual(mem.total_reduction_pct, 13.01, places=2)

        req_cr = required_codec_cr_for_target_reduction(128.0, 0.25, 4.0, 0.05)
        self.assertAlmostEqual(req_cr, 1.4609, places=3)

        tr = evaluate_dram_traffic(1.4)
        self.assertAlmostEqual(tr.raw_offload_d, 2.0, places=4)
        self.assertAlmostEqual(tr.cpu_compress_d, 5.4286, places=3)
        self.assertAlmostEqual(tr.gpu_compress_d, 1.4286, places=3)
        self.assertAlmostEqual(tr.cpu_vs_raw_amplification, 2.7143, places=3)

        tp_ok = evaluate_codec_throughput_feasibility(8, 2.0, 1.45, 2.5, 3.5, 32, 320.0)
        self.assertTrue(tp_ok.core_feasible)
        self.assertTrue(tp_ok.dram_bw_feasible)
        tp_over = evaluate_codec_throughput_feasibility(8, 20.0, 1.45, 2.5, 3.5, 32, 320.0)
        self.assertFalse(tp_over.core_feasible)
        self.assertFalse(tp_over.dram_bw_feasible)

    def test_contiguous_opt_and_zero_aware_beat_adacode_topk_on_skewed_and_bimodal(self) -> None:
        # Skewed MoE-like histogram: cluster in 124..127 plus high outlier spike at 133.
        moe = generate_synthetic_bf16_tensor("moe_expert", 32768, seed=7)
        hist_moe = exponent_histogram(moe)
        tk_moe = adacode_topk_select(hist_moe)
        opt_moe = contiguous_opt_select(hist_moe)
        self.assertGreaterEqual(float(opt_moe["theoretical_cr"]), float(tk_moe["theoretical_cr"]))

        # Bimodal ReLU sparse histogram: ~52% exp=0, ~46% exp=124..127.
        relu = generate_synthetic_bf16_tensor("relu_sparse", 32768, seed=7)
        hist_relu = exponent_histogram(relu)
        tk_relu = adacode_topk_select(hist_relu)
        za_relu = zero_aware_select(hist_relu, allow_fallback_to_contiguous=False)
        self.assertGreater(float(za_relu["theoretical_cr"]), float(tk_relu["theoretical_cr"]) + 0.15)

    def test_kl_divergence_and_historical_loss(self) -> None:
        p = [0] * 256
        q = [0] * 256
        p[126] = 500
        p[127] = 500
        q[126] = 500
        q[127] = 500
        self.assertAlmostEqual(kl_divergence(q, p), 0.0, places=9)
        self.assertAlmostEqual(shannon_entropy(p), 1.0, places=6)

        q[126] = 100
        q[127] = 900
        info = historical_codebook_loss(q, p, 11.2, 11.0)
        self.assertGreater(info["kl_bits"], 0.1)
        self.assertAlmostEqual(info["delta_L_bits"], 0.2, places=6)

        base, cov = best_contiguous_range(p, width=2)
        self.assertEqual(base, 126)
        self.assertTrue(math.isclose(cov, 1.0))


if __name__ == "__main__":
    unittest.main()
