"""Tests for the CUDA offload harness."""

import unittest

from act_cpu_offload.offload import CudaAdaCodeOffload, OffloadStats


class TestCudaOffloadSupport(unittest.TestCase):
    def test_stats_ratio_excludes_nothing_but_uses_stored_bytes(self) -> None:
        stats = OffloadStats(raw_bytes=200, compressed_bytes=125, header_bytes=20, payload_bytes=105)
        self.assertEqual(stats.compression_ratio, 1.6)
        payload = stats.as_dict()
        self.assertEqual(payload["compression_ratio"], 1.6)
        self.assertEqual(payload["header_bytes"], 20)
        self.assertEqual(payload["payload_bytes"], 105)
        self.assertEqual(payload["nbits_counts"], {})

    def test_mode_validation_happens_without_torch(self) -> None:
        with self.assertRaises(ValueError):
            CudaAdaCodeOffload(object(), mode="invalid")
        offload = CudaAdaCodeOffload(object(), mode="resident")
        self.assertEqual(offload.mode, "resident")

    def test_host_peak_tracks_residency_not_cumulative_traffic(self) -> None:
        offload = CudaAdaCodeOffload(object(), mode="adacode")
        offload._live_pinned = 1000
        offload._live_compressed = 400
        offload._note_host()
        offload._live_pinned = 64
        offload._note_host()
        offload._live_pinned = 0
        offload._live_compressed = 0
        offload._note_host()
        self.assertEqual(offload.stats.peak_pinned_bytes, 1000)
        self.assertEqual(offload.stats.peak_compressed_bytes, 400)
        self.assertEqual(offload.stats.peak_host_bytes, 1400)
        self.assertEqual(offload.stats.gpu_to_cpu_bytes, 0)

    def test_reset_refuses_live_host_buffers(self) -> None:
        offload = CudaAdaCodeOffload(object(), mode="raw")
        offload._live_pinned = 8
        with self.assertRaises(RuntimeError):
            offload.reset_measurements()
        offload._live_pinned = 0
        offload.stats.packed_tensors = 3
        offload.reset_measurements()
        self.assertEqual(offload.stats.packed_tensors, 0)


class TestNativeAdaCode(unittest.TestCase):
    def test_cpp_codec_roundtrip_matches_values(self) -> None:
        from act_cpu_offload.codecs.adacode import AdaCodeCodec
        from act_cpu_offload.codecs.native_adacode import NativeAdaCodeCodec
        from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

        try:
            native = NativeAdaCodeCodec(selector="contiguous_opt")
        except OSError:
            self.skipTest("C++ AdaCode library is not built")
        python = AdaCodeCodec(selector="contiguous_opt")
        values = generate_synthetic_bf16_tensor("qkv_proj", 8192, seed=7)
        block = native.encode(values)
        self.assertEqual(native.decode(block), values)
        self.assertGreater(block.compression_ratio, 1.2)
        self.assertEqual(block.raw_fallback, python.encode(values).raw_fallback)
        self.assertIn(native.simd_backend, {"ARM64-NEON", "x86-AVX2", "x86-SSSE3", "Scalar"})

    def test_cpp_codec_zero_copy_ptr_roundtrip_and_multithreaded(self) -> None:
        import concurrent.futures
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from act_cpu_offload.codecs.native_adacode import NativeAdaCodeCodec
        from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor

        try:
            native = NativeAdaCodeCodec(selector="contiguous_opt", threads=2)
        except OSError:
            self.skipTest("C++ AdaCode library is not built")

        values = generate_synthetic_bf16_tensor("qkv_proj", 8192, seed=19)
        src = torch.frombuffer(bytearray(values.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16)
        block_ptr = native.encode_from_ptr(src.data_ptr(), src.numel())
        block_arr = native.encode(values)
        self.assertEqual(block_ptr.payload, block_arr.payload)

        dst = torch.empty_like(src)
        got = native.decode_into_ptr(block_ptr, dst.data_ptr(), dst.numel())
        self.assertEqual(got, src.numel())
        self.assertTrue(torch.equal(dst.view(torch.uint16), src.view(torch.uint16)))

        def worker(worker_seed: int) -> None:
            for step in range(8):
                vec = generate_synthetic_bf16_tensor("swiglu", 8192, seed=worker_seed * 31 + step)
                t_in = torch.frombuffer(bytearray(vec.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16)
                t_out = torch.empty_like(t_in)
                blk = native.encode_from_ptr(t_in.data_ptr(), t_in.numel())
                native.decode_into_ptr(blk, t_out.data_ptr(), t_out.numel())
                if not torch.equal(t_out.view(torch.uint16), t_in.view(torch.uint16)):
                    raise AssertionError(f"mismatch for seed={worker_seed}, step={step}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(worker, idx) for idx in range(4)]
            for fut in futures:
                fut.result()


class TestCudaOffloadRoundtrip(unittest.TestCase):
    def test_adacode_matches_raw_and_keeps_header_out_of_d2h(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")

        torch.manual_seed(2026)
        device = torch.device("cuda")

        class Net(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = torch.nn.Linear(32, 32, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.silu(self.lin(x)).sum()

        def once(mode: str) -> tuple[float, OffloadStats]:
            torch.manual_seed(2026)
            model = Net().to(device=device, dtype=torch.bfloat16)
            opt = torch.optim.SGD(model.parameters(), lr=1e-3)
            x = torch.randn(8, 32, device=device, dtype=torch.bfloat16)
            with CudaAdaCodeOffload(model, mode=mode, min_elements=1, pin_memory=True) as hook:
                opt.zero_grad(set_to_none=True)
                loss = model(x)
                loss.backward()
                opt.step()
                torch.cuda.synchronize(device)
                value = float(loss.detach().float().cpu())
                stats = hook.stats
            self.assertEqual(stats.packed_tensors, stats.unpacked_tensors)
            return value, stats

        raw_loss, raw = once("raw")
        ada_loss, ada = once("adacode")
        self.assertEqual(raw_loss, ada_loss)
        self.assertEqual(raw.header_bytes, 0)
        self.assertGreater(ada.header_bytes, 0)
        self.assertEqual(ada.compressed_bytes, ada.header_bytes + ada.payload_bytes)
        self.assertEqual(raw.gpu_to_cpu_bytes, raw.raw_bytes)
        self.assertEqual(ada.gpu_to_cpu_bytes, ada.raw_bytes)
        self.assertLess(ada.header_bytes, ada.gpu_to_cpu_bytes)
        self.assertGreater(ada.peak_host_bytes, 0)
        self.assertLessEqual(ada.peak_host_bytes, raw.peak_host_bytes)
        self.assertEqual(raw.cpu_to_gpu_bytes, raw.gpu_to_cpu_bytes)


if __name__ == "__main__":
    unittest.main()
