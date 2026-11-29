"""Dedicated unit tests for Priority #1 AdaCode codec, ADAC v1 wire format, and OnlineAdjuster."""

from array import array
import random
import struct
import unittest

from act_cpu_offload.codecs.adacode import (
    ADAC_HEADER_FMT,
    ADAC_HEADER_SIZE,
    ADAC_MAGIC,
    AdaCodeCodec,
    AdaCodeOnlineAdjuster,
    AdaCodePrior,
)
from act_cpu_offload.codecs.base import verify_roundtrip
from act_cpu_offload.traces.synthetic import SUPPORTED_OPERATORS, generate_synthetic_bf16_tensor


class TestAdaCode(unittest.TestCase):
    def test_all_65536_patterns_across_all_modes_and_selectors(self) -> None:
        all_u16 = array("H", range(65536))
        for sel in ("adacode_topk", "contiguous_opt", "zero_aware"):
            for nbits in (1, 2, 3, 4):
                codec = AdaCodeCodec(selector=sel, fixed_nbits=nbits, fallback_on_expansion=False)
                ok, _ = verify_roundtrip(codec, all_u16)
                self.assertTrue(ok, f"Failed roundtrip for selector={sel}, nbits={nbits}")

    def test_special_values_and_odd_lengths(self) -> None:
        specials = array(
            "H",
            [
                0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F,
                0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x7FFF, 0xFFFF,
                0x3F80, 0xBF80, 0x3F00, 0xBF00,
            ],
        )
        for nbits in (1, 2, 3, 4):
            codec = AdaCodeCodec(fixed_nbits=nbits, fallback_on_expansion=False)
            ok, _ = verify_roundtrip(codec, specials)
            self.assertTrue(ok)

        for length in (0, 1, 3, 7, 8, 9, 15, 16, 17, 1023, 1024, 1025):
            buf = generate_synthetic_bf16_tensor("rmsnorm", length, seed=11 + length)
            codec = AdaCodeCodec(selector="contiguous_opt", fallback_on_expansion=False)
            ok, blk = verify_roundtrip(codec, buf)
            self.assertTrue(ok, f"Failed for length={length}")
            self.assertEqual(blk.num_elements, length)

    def test_adac_v1_header_and_block_base_invariants(self) -> None:
        buf = generate_synthetic_bf16_tensor("qkv_proj", 2500, seed=5)
        codec = AdaCodeCodec(selector="contiguous_opt", block_shift=10)
        ok, blk = verify_roundtrip(codec, buf)
        self.assertTrue(ok)
        self.assertFalse(blk.raw_fallback)

        magic, ver, nbits, flags, base_exp, cb_ver, bshift, res, n, num_exc = struct.unpack(
            ADAC_HEADER_FMT, blk.payload[:ADAC_HEADER_SIZE]
        )
        self.assertEqual(magic, ADAC_MAGIC)
        self.assertEqual(ver, 1)
        self.assertIn(nbits, (1, 2, 3, 4))
        self.assertEqual(flags, 0)
        self.assertEqual(cb_ver, 1)
        self.assertEqual(bshift, 10)
        self.assertEqual(res, 0)
        self.assertEqual(n, 2500)

        num_lanes = (n + 7) // 8
        num_blocks = (n + 1024 - 1) // 1024
        bb_start = ADAC_HEADER_SIZE + n + num_lanes * nbits
        bb_bytes = blk.payload[bb_start : bb_start + num_blocks * 4]
        bb = array("I")
        bb.frombytes(bb_bytes)
        self.assertEqual(len(bb), num_blocks)
        self.assertEqual(bb[-1], num_exc)
        self.assertTrue(all(bb[i] <= bb[i + 1] for i in range(len(bb) - 1)))
        self.assertEqual(len(blk.payload), bb_start + num_blocks * 4 + num_exc)

    def test_raw_fallback_on_incompressible_noise(self) -> None:
        rng = random.Random(12345)
        noise = array("H", [rng.getrandbits(16) for _ in range(8192)])
        codec = AdaCodeCodec(selector="contiguous_opt", fallback_on_expansion=True)
        ok, blk = verify_roundtrip(codec, noise)
        self.assertTrue(ok)
        self.assertTrue(blk.raw_fallback)
        self.assertEqual(blk.metadata["nbits"], 0)
        self.assertEqual(len(blk.payload), ADAC_HEADER_SIZE + len(noise) * 2)

    def test_online_adjuster_adapts_on_distribution_jump(self) -> None:
        adj = AdaCodeOnlineAdjuster(selector="contiguous_opt", update_interval=4, outlier_trigger_ratio=0.15)
        versions_seen: list[int] = []
        spike_triggered = False
        for step in range(8):
            buf = generate_synthetic_bf16_tensor("swiglu", 8192, seed=99, step=step, jump_at_step=5)
            blk, info = adj.encode_step("layer0.swiglu", buf)
            self.assertEqual(adj.decode(blk), buf)
            versions_seen.append(blk.codebook_version)
            if step == 5 and info["trigger"] == "spike":
                spike_triggered = True
        self.assertTrue(spike_triggered)
        self.assertGreater(versions_seen[-1], versions_seen[0])

    def test_zero_aware_beats_topk_on_relu_sparse_actual_bytes(self) -> None:
        relu = generate_synthetic_bf16_tensor("relu_sparse", 32768, seed=42)
        c_topk = AdaCodeCodec(selector="adacode_topk")
        c_zero = AdaCodeCodec(selector="zero_aware")
        ok_tk, b_tk = verify_roundtrip(c_topk, relu)
        ok_zr, b_zr = verify_roundtrip(c_zero, relu)
        self.assertTrue(ok_tk and ok_zr)
        self.assertGreater(b_zr.compression_ratio, b_tk.compression_ratio + 0.15)

    def test_all_synthetic_operators_roundtrip_with_prior(self) -> None:
        codec = AdaCodeCodec(selector="contiguous_opt")
        for op in SUPPORTED_OPERATORS:
            buf0 = generate_synthetic_bf16_tensor(op, 4096, seed=1, step=0)
            buf1 = generate_synthetic_bf16_tensor(op, 4096, seed=1, step=6)
            prior: AdaCodePrior = codec.fit_prior(buf0, codebook_version=3)
            ok, _ = verify_roundtrip(codec, buf1, prior=prior)
            self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
