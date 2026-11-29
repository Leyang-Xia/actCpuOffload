"""Unit tests for all WP2 BF16 lossless codecs (Raw, AdaCode, HuffmanExp, BitPlane)."""

from array import array
import random
import unittest

from act_cpu_offload.codecs.adacode import AdaCodeCodec
from act_cpu_offload.codecs.base import verify_roundtrip
from act_cpu_offload.codecs.bitplane import BitPlaneCodec
from act_cpu_offload.codecs.huffman_exp import HuffmanExpCodec
from act_cpu_offload.codecs.raw import RawCodec
from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor


class TestCodecs(unittest.TestCase):
    def test_all_codecs_special_values_and_boundary_lengths(self) -> None:
        specials = [0x0000, 0x8000, 0x0001, 0x807F, 0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x3F80]
        codecs = [
            RawCodec(),
            AdaCodeCodec(selector="contiguous_opt", fallback_on_expansion=False),
            HuffmanExpCodec(fallback_on_expansion=False),
            BitPlaneCodec(chunk_size=64, fallback_on_expansion=False),
        ]
        for codec in codecs:
            for length in (0, 1, 7, 63, 64, 65):
                buf = array("H", (specials * ((length // len(specials)) + 1))[:length])
                ok, _ = verify_roundtrip(codec, buf)
                self.assertTrue(ok, f"{codec.name} failed on length={length}")

    def test_narrow_activation_compression_ratios(self) -> None:
        rms = generate_synthetic_bf16_tensor("rmsnorm", 16384, seed=42)
        for codec in (AdaCodeCodec(selector="contiguous_opt"), HuffmanExpCodec()):
            ok, blk = verify_roundtrip(codec, rms)
            self.assertTrue(ok)
            self.assertGreater(blk.compression_ratio, 1.30)

        bp = BitPlaneCodec()
        ok_bp, blk_bp = verify_roundtrip(bp, generate_synthetic_bf16_tensor("relu_sparse", 16384, seed=42))
        self.assertTrue(ok_bp)
        self.assertGreater(blk_bp.compression_ratio, 1.20)

    def test_huffman_historical_prior_with_unseen_symbols(self) -> None:
        huff = HuffmanExpCodec(fallback_on_expansion=False)
        t0 = array("H", [0x3F80, 0x3F81, 0x3F00, 0x3F01] * 256)  # exponents 127, 126
        prior = huff.fit_prior(t0, codebook_version=5)
        # Future tensor introduces unseen exponents (e.g. 135, 140, 0, 255).
        t1 = array("H", [0x3F80, 0x4380, 0x4605, 0x0000, 0xFFFF] * 200)
        ok, blk = verify_roundtrip(huff, t1, prior=prior)
        self.assertTrue(ok)
        self.assertEqual(blk.codebook_version, 5)
        self.assertGreater(blk.metadata["escape_count"], 0)

    def test_raw_fallback_prevents_expansion_on_noise(self) -> None:
        rng = random.Random(2026)
        noise = array("H", [rng.getrandbits(16) for _ in range(4096)])
        for codec in (AdaCodeCodec(), HuffmanExpCodec(), BitPlaneCodec()):
            ok, blk = verify_roundtrip(codec, noise)
            self.assertTrue(ok)
            self.assertTrue(blk.raw_fallback)


if __name__ == "__main__":
    unittest.main()
