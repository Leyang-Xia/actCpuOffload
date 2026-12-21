"""Comprehensive unit and boundary tests for Ascend SwapCore + AdaCode runtime."""

from __future__ import annotations

import os
from typing import Any
import unittest
from unittest import mock
import warnings

import torch

from act_cpu_offload.ascend import (
    CompressedBlock,
    CompressionOutcome,
    RefActStashHooks,
    RefSlabArena,
    RefSwapCache,
    RefSwapHandle,
    RefSwapManager,
    SwapCodecConfig,
    SwapCoreAdaCodeCodec,
    SwapState,
    TensorLayoutDesc,
    compute_storage_window,
    extract_window_u8_view,
    resolve_rank_safe_threads,
    restore_tensor_view,
)
from act_cpu_offload.offload.device_backend import CpuRuntimeBackend
from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor


def _bf16_tensor(op: str, numel: int, *, seed: int = 1, shape: tuple[int, ...] | None = None) -> torch.Tensor:
    raw = generate_synthetic_bf16_tensor(op, numel, seed=seed)
    t = torch.frombuffer(bytearray(raw.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16)
    return t.reshape(shape) if shape is not None else t


class _SpyCpuBackend(CpuRuntimeBackend):
    """CPU backend recording host_synchronize_event calls to assert DMA sync ordering."""

    def __init__(self) -> None:
        super().__init__(torch_mod=torch)
        self.events_log: list[str] = []

    def host_synchronize_event(self, event: Any) -> None:
        self.events_log.append("host_synchronize_event")
        super().host_synchronize_event(event)


class TestAscendLayout(unittest.TestCase):
    def test_pure_value_descriptor_and_roundtrip_views(self) -> None:
        # 1) Contiguous BF16
        t_contig = _bf16_tensor("qkv_proj", 4096, seed=10, shape=(64, 64))
        layout, win_start, win_bytes = compute_storage_window(t_contig)
        self.assertIsInstance(layout, TensorLayoutDesc)
        self.assertEqual(win_start, 0)
        self.assertEqual(win_bytes, 8192)
        self.assertEqual(layout.relative_element_offset, 0)
        self.assertGreater(layout.estimated_metadata_bytes(), 0)
        self.assertEqual(layout.resolve_dtype(torch), torch.bfloat16)
        self.assertEqual(layout.resolve_device(torch), torch.device("cpu"))
        as_dict = layout.as_dict()
        self.assertEqual(as_dict["shape"], (64, 64))
        self.assertEqual(as_dict["stride"], (64, 1))
        for val in as_dict.values():
            self.assertNotIsInstance(val, torch.Tensor)
            self.assertNotIsInstance(val, torch.UntypedStorage)

        u8 = extract_window_u8_view(t_contig, layout)
        self.assertEqual(u8.dtype, torch.uint8)
        self.assertEqual(u8.numel(), win_bytes)
        self.assertEqual(u8.data_ptr(), t_contig.untyped_storage().data_ptr() + win_start)
        restored = restore_tensor_view(u8.clone(), layout)
        self.assertTrue(torch.equal(restored.view(torch.uint16), t_contig.view(torch.uint16)))

        # 2) Strided / transposed view
        t_strided = t_contig[:48, 8:56].transpose(0, 1)
        l_strided, ws_s, wb_s = compute_storage_window(t_strided)
        self.assertEqual(ws_s % 512, 0)
        self.assertGreaterEqual(wb_s, 512)
        u8_s = extract_window_u8_view(t_strided, l_strided)
        r_strided = restore_tensor_view(u8_s.clone(), l_strided)
        self.assertEqual(r_strided.shape, t_strided.shape)
        self.assertEqual(r_strided.stride(), t_strided.stride())
        self.assertEqual(r_strided.storage_offset(), l_strided.relative_element_offset)
        self.assertTrue(
            torch.equal(
                r_strided.contiguous().view(torch.uint16),
                t_strided.contiguous().view(torch.uint16),
            )
        )

        # 3) Non-zero storage_offset well into storage (> 512B boundary)
        base_1d = _bf16_tensor("mlp_up", 4096, seed=11)
        t_off = base_1d[1300:3500]  # byte offset 2600 -> win_start=2560, rel_off=20
        l_off, ws_o, wb_o = compute_storage_window(t_off)
        self.assertEqual(ws_o, 2560)
        self.assertEqual(l_off.relative_element_offset, 20)
        self.assertLess(wb_o, base_1d.untyped_storage().nbytes())
        u8_o = extract_window_u8_view(t_off, l_off)
        r_off = restore_tensor_view(u8_o.clone(), l_off)
        self.assertEqual(r_off.shape, t_off.shape)
        self.assertEqual(r_off.stride(), t_off.stride())
        self.assertEqual(r_off.storage_offset(), 20)
        self.assertTrue(torch.equal(r_off.view(torch.uint16), t_off.view(torch.uint16)))
        # Also test restore_tensor_view when input buffer itself has non-zero storage_offset
        r_off_direct = restore_tensor_view(u8_o, l_off)
        self.assertTrue(torch.equal(r_off_direct.view(torch.uint16), t_off.view(torch.uint16)))

        # 4) Expand (stride 0) & zero-element tensor
        t_exp = base_1d[:64].reshape(1, 64).expand(16, 64)
        l_exp, _, wb_exp = compute_storage_window(t_exp)
        self.assertEqual(wb_exp, 512)
        r_exp = restore_tensor_view(extract_window_u8_view(t_exp, l_exp).clone(), l_exp)
        self.assertEqual(r_exp.shape, t_exp.shape)
        self.assertEqual(r_exp.stride(), (0, 1))
        self.assertTrue(torch.equal(r_exp.contiguous().view(torch.uint16), t_exp.contiguous().view(torch.uint16)))

        t_zero = torch.empty(0, 8, dtype=torch.bfloat16)
        l_zero, ws_z, wb_z = compute_storage_window(t_zero)
        self.assertEqual((ws_z, wb_z), (0, 0))
        r_zero = restore_tensor_view(extract_window_u8_view(t_zero, l_zero), l_zero)
        self.assertEqual(r_zero.shape, (0, 8))
        self.assertEqual(r_zero.dtype, torch.bfloat16)


class TestSwapCodec(unittest.TestCase):
    def test_rank_safe_threads_and_config_from_dict(self) -> None:
        self.assertEqual(resolve_rank_safe_threads(3), 3)
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in {
                "LOCAL_WORLD_SIZE",
                "ASCEND_LOCAL_WORLD_SIZE",
                "SLURM_NTASKS_PER_NODE",
                "OMPI_COMM_WORLD_LOCAL_SIZE",
                "PMI_LOCAL_SIZE",
                "WORLD_SIZE",
            }
        }
        with (
            mock.patch.dict(os.environ, {**clean_env, "LOCAL_WORLD_SIZE": "8"}, clear=True),
            mock.patch("os.cpu_count", return_value=128),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            self.assertEqual(resolve_rank_safe_threads(0), 4)
            self.assertEqual(len(caught), 0)

        for local_var in ("ASCEND_LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE"):
            with (
                mock.patch.dict(os.environ, {**clean_env, local_var: "8"}, clear=True),
                mock.patch("os.cpu_count", return_value=128),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                self.assertEqual(resolve_rank_safe_threads(0), 4)
                self.assertEqual(len(caught), 0)

        with (
            mock.patch.dict(os.environ, {**clean_env, "LOCAL_WORLD_SIZE": "8", "WORLD_SIZE": "64"}, clear=True),
            mock.patch("os.cpu_count", return_value=128),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            self.assertEqual(resolve_rank_safe_threads(0), 4)
            self.assertEqual(len(caught), 0)

        with (
            mock.patch.dict(os.environ, {**clean_env, "WORLD_SIZE": "8"}, clear=True),
            mock.patch("os.cpu_count", return_value=128),
            self.assertWarns(RuntimeWarning),
        ):
            self.assertEqual(resolve_rank_safe_threads(0), 4)

        with (
            mock.patch.dict(os.environ, {**clean_env, "LOCAL_WORLD_SIZE": "8"}, clear=True),
            mock.patch("os.cpu_count", return_value=16),
        ):
            self.assertEqual(resolve_rank_safe_threads(0), 1)

        cfg = SwapCodecConfig.from_dict(
            {
                "cpu_compression": {
                    "enabled": True,
                    "codec": "adacode",
                    "storage_mode": "native_arena",
                    "codec_threads": 2,
                    "min_tensor_bytes": 4096,
                    "min_net_saving_ratio": 0.05,
                }
            }
        )
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.codec_name, "adacode")
        self.assertEqual(cfg.storage_mode, "native_arena")
        self.assertEqual(cfg.codec_threads, 2)

    def test_codec_cpu_bytes_and_native_arena_outcomes_prior_scratch_and_steps(self) -> None:
        for storage_mode in ("cpu_bytes", "native_arena"):
            with self.subTest(storage_mode=storage_mode):
                cfg = SwapCodecConfig(
                    enabled=True,
                    storage_mode=storage_mode,
                    codec_threads=1,
                    min_tensor_bytes=4096,
                    min_net_saving_ratio=0.05,
                    prior_recalibrate_interval=2,
                    verify_roundtrip=True,
                )
                codec = SwapCoreAdaCodeCodec(cfg, torch_mod=torch)
                try:
                    t_bf16 = _bf16_tensor("qkv_proj", 8192, seed=42)
                    layout, _, _ = compute_storage_window(t_bf16)
                    u8_src = extract_window_u8_view(t_bf16, layout).clone()

                    # Step 0 compress + prior reuse + recalibrate at interval=2
                    out1, blk1 = codec.compress_window(
                        u8_src, orig_dtype=torch.bfloat16, site_key="layer0", layout=layout
                    )
                    self.assertEqual(out1, CompressionOutcome.COMPRESSED)
                    self.assertIsNotNone(blk1)
                    assert blk1 is not None
                    self.assertLess(blk1.allocated_bytes + blk1.metadata_bytes, blk1.raw_window_bytes)

                    dst1 = torch.empty_like(u8_src)
                    written = codec.decompress_into_window(blk1, dst1)
                    self.assertEqual(written, blk1.raw_window_bytes)
                    self.assertTrue(torch.equal(dst1, u8_src))
                    step0 = codec.mark_step_end(0)
                    self.assertTrue(step0["is_first_step"])
                    self.assertEqual(step0["phase"], "first_step")

                    # Step 1 & 2: scratch reused without growth for same size; steady-state tracked
                    out2, blk2 = codec.compress_window(
                        u8_src, orig_dtype=torch.bfloat16, site_key="layer0", layout=layout
                    )
                    self.assertEqual(out2, CompressionOutcome.COMPRESSED)
                    assert blk2 is not None
                    step1 = codec.mark_step_end(1)
                    self.assertFalse(step1["is_first_step"])
                    self.assertEqual(step1["phase"], "steady_state")

                    # Unsupported: FP32 & small BF16
                    fp32_u8 = torch.randn(2048, dtype=torch.float32).untyped_storage()
                    fp32_view = torch.empty(0, dtype=torch.uint8).set_(fp32_u8, 0, (8192,), (1,))
                    out_fp32, blk_fp32 = codec.compress_window(
                        fp32_view, orig_dtype=torch.float32, site_key="fp32"
                    )
                    self.assertEqual(out_fp32, CompressionOutcome.FALLBACK_UNSUPPORTED)
                    self.assertIsNone(blk_fp32)

                    small_u8 = torch.empty(1024, dtype=torch.uint8)
                    out_small, _ = codec.compress_window(
                        small_u8, orig_dtype=torch.bfloat16, site_key="small"
                    )
                    self.assertEqual(out_small, CompressionOutcome.FALLBACK_UNSUPPORTED)

                    # Incompressible noise -> FALLBACK_INSUFFICIENT_SAVING
                    noise = _bf16_tensor("incompressible_noise", 8192, seed=99)
                    noise_l, _, _ = compute_storage_window(noise)
                    noise_u8 = extract_window_u8_view(noise, noise_l).clone()
                    out_noise, blk_noise = codec.compress_window(
                        noise_u8, orig_dtype=torch.bfloat16, site_key="noise", layout=noise_l
                    )
                    self.assertEqual(out_noise, CompressionOutcome.FALLBACK_INSUFFICIENT_SAVING)
                    self.assertIsNone(blk_noise)

                    # Error handling: pass non-CPU / invalid window
                    with mock.patch.object(u8_src, "data_ptr", return_value=0):
                        out_err, blk_err = codec.compress_window(
                            u8_src, orig_dtype=torch.bfloat16, site_key="err", layout=layout
                        )
                    self.assertEqual(out_err, CompressionOutcome.FALLBACK_ERROR)
                    self.assertIsNone(blk_err)

                    # Release idempotency + O(1) live_memory_bytes check
                    b_before = codec.stats()["bytes"]
                    expected_live_before = (
                        b_before["live_allocated_bytes"]
                        + b_before["live_metadata_bytes"]
                        + b_before["workspace_bytes"]
                    )
                    self.assertEqual(codec.live_memory_bytes(), expected_live_before)
                    self.assertGreater(expected_live_before, 0)

                    self.assertTrue(codec.release_block(blk1))
                    self.assertFalse(codec.release_block(blk1))
                    self.assertTrue(codec.release_block(blk2))

                    st = codec.stats()
                    expected_live_after = (
                        st["bytes"]["live_allocated_bytes"]
                        + st["bytes"]["live_metadata_bytes"]
                        + st["bytes"]["workspace_bytes"]
                    )
                    self.assertEqual(codec.live_memory_bytes(), expected_live_after)
                    self.assertEqual(st["storage_mode"], storage_mode)
                    self.assertEqual(st["outcomes"]["compressed"], 2)
                    self.assertEqual(st["outcomes"]["fallback_unsupported"], 2)
                    self.assertEqual(st["outcomes"]["fallback_insufficient_saving"], 1)
                    self.assertEqual(st["outcomes"]["fallback_error"], 1)
                    self.assertIsNotNone(st["last_error"])
                    self.assertEqual(st["bytes"]["live_allocated_bytes"], 0)
                    # Verify raw_fallback_bytes & total_raw_bytes accounting (unsupported + insuff + error)
                    self.assertEqual(st["bytes"]["raw_fallback_bytes"], 8192 + 1024 + 16384 + 16384)
                    self.assertEqual(
                        st["bytes"]["total_raw_bytes"],
                        st["bytes"]["compressed_raw_bytes"] + st["bytes"]["raw_fallback_bytes"],
                    )
                    expected_stored = (
                        st["bytes"]["allocated_bytes"]
                        + st["bytes"]["metadata_bytes"]
                        + st["bytes"]["raw_fallback_bytes"]
                    )
                    expected_rate_pct = (
                        1.0 - expected_stored / st["bytes"]["total_raw_bytes"]
                    ) * 100.0
                    self.assertAlmostEqual(
                        st["bytes"]["effective_compression_rate_pct"], expected_rate_pct, places=6
                    )
                    self.assertIn("raw_fallback_bytes", step1["step_delta"])
                    self.assertIn("total_raw_bytes", step1["step_delta"])
                    self.assertIn("effective_compression_rate_pct", step1["step_delta"])
                    self.assertGreater(step1["step_delta"]["effective_compression_rate_pct"], 0.0)
                    # Verify verify_roundtrip timing & call counters are explicitly instrumented
                    self.assertEqual(st["timing"]["verify_calls"], 2)
                    self.assertGreater(st["timing"]["verify_time_s"], 0.0)
                    self.assertEqual(step0["step_delta"]["verify_calls"], 1)
                    self.assertEqual(step1["step_delta"]["verify_calls"], 1)
                    self.assertGreater(step1["step_delta"]["verify_time_s"], 0.0)
                    self.assertGreater(st["steady_state"]["median_verify_time_s"], 0.0)
                    self.assertGreaterEqual(
                        st["steady_state"]["max_verify_time_s"],
                        st["steady_state"]["median_verify_time_s"],
                    )
                    if storage_mode == "cpu_bytes":
                        self.assertGreater(st["bytes"]["workspace_bytes"], 0)
                        self.assertEqual(
                            st["bytes"]["workspace_bytes"], st["bytes"]["peak_workspace_bytes"]
                        )
                    else:
                        self.assertIsNotNone(st["native_arena"])
                        self.assertEqual(st["native_arena"]["arena_current_payload_bytes"], 0)
                finally:
                    codec.close()

    def test_steady_state_robust_timing_and_fallback_step_delta(self) -> None:
        codec = SwapCoreAdaCodeCodec(
            SwapCodecConfig(enabled=True, storage_mode="cpu_bytes", min_tensor_bytes=4096),
            torch_mod=torch,
        )
        try:
            # Step 0 (first_step, excluded from steady_state)
            codec._compressed_count += 1
            codec._compressed_raw_bytes += 10000
            codec._allocated_bytes += 6000
            codec._metadata_bytes += 500
            codec._encode_time_s += 0.500
            codec._decode_time_s += 0.100
            codec.mark_step_end(0)

            # Steady steps 1..4 with a huge outlier spike at step 3
            enc_deltas = [0.030, 0.032, 0.700, 0.031]
            dec_deltas = [0.020, 0.022, 0.200, 0.021]
            step_res = None
            for idx, (de, dd) in enumerate(zip(enc_deltas, dec_deltas), start=1):
                codec._compressed_count += 1
                codec._compressed_raw_bytes += 10000
                codec._allocated_bytes += 6000
                codec._metadata_bytes += 500
                if idx == 4:
                    codec._fallback_insufficient_saving_count += 1
                    codec._raw_fallback_bytes += 10000
                codec._encode_time_s += de
                codec._decode_time_s += dd
                step_res = codec.mark_step_end(idx)

            assert step_res is not None
            # Step 4 delta includes fallback in denominator & numerator
            d4 = step_res["step_delta"]
            self.assertEqual(d4["total_raw_bytes"], 20000)
            self.assertEqual(d4["raw_fallback_bytes"], 10000)
            self.assertAlmostEqual(
                d4["effective_compression_rate_pct"],
                (1.0 - (6000 + 500 + 10000) / 20000) * 100.0,
                places=6,
            )

            ss = step_res["steady_state"]
            self.assertEqual(ss["steps"], 4)
            self.assertAlmostEqual(ss["mean_encode_time_s"], sum(enc_deltas) / 4.0, places=6)
            self.assertAlmostEqual(ss["median_encode_time_s"], 0.0315, places=6)
            self.assertAlmostEqual(ss["max_encode_time_s"], 0.700, places=6)
            self.assertGreater(ss["p95_encode_time_s"], ss["median_encode_time_s"])
            self.assertLessEqual(ss["p95_encode_time_s"], ss["max_encode_time_s"])
            self.assertAlmostEqual(ss["median_decode_time_s"], 0.0215, places=6)
            self.assertAlmostEqual(ss["max_decode_time_s"], 0.200, places=6)
            self.assertEqual(ss["verify_time_s"], 0.0)
            self.assertEqual(ss["median_verify_time_s"], 0.0)
        finally:
            codec.close()

    def test_verify_roundtrip_zero_copy_detects_mismatch(self) -> None:
        codec = SwapCoreAdaCodeCodec(
            SwapCodecConfig(
                enabled=True,
                storage_mode="cpu_bytes",
                min_tensor_bytes=4096,
                verify_roundtrip=True,
            ),
            torch_mod=torch,
        )
        try:
            t_bf16 = _bf16_tensor("qkv_proj", 8192, seed=43)
            layout, _, _ = compute_storage_window(t_bf16)
            u8_src = extract_window_u8_view(t_bf16, layout).clone()

            # Force decode to corrupt one byte inside vbuf and confirm zero-copy check rejects it
            native = codec._ensure_native_codec()
            orig_decode = native.decode_ptr_into

            def corrupt_decode(src_ptr: int, src_len: int, dst_ptr: int, count: int, **kw: Any) -> int:
                got = orig_decode(src_ptr, src_len, dst_ptr, count, **kw)
                import ctypes

                byte0 = (ctypes.c_uint8 * 1).from_address(dst_ptr)
                byte0[0] ^= 0xFF
                return got

            with mock.patch.object(native, "decode_ptr_into", side_effect=corrupt_decode):
                out, blk = codec.compress_window(
                    u8_src, orig_dtype=torch.bfloat16, site_key="corrupt", layout=layout
                )
            self.assertEqual(out, CompressionOutcome.FALLBACK_ERROR)
            self.assertIsNone(blk)
            st = codec.stats()
            self.assertEqual(st["outcomes"]["fallback_error"], 1)
            self.assertEqual(st["timing"]["verify_calls"], 1)
            self.assertGreater(st["timing"]["verify_time_s"], 0.0)
            self.assertIn("verify_roundtrip failed", st["last_error"] or "")

            # Also test last-byte corruption detection
            def corrupt_last_byte(src_ptr: int, src_len: int, dst_ptr: int, count: int, **kw: Any) -> int:
                got = orig_decode(src_ptr, src_len, dst_ptr, count, **kw)
                import ctypes

                last_b = (ctypes.c_uint8 * 1).from_address(dst_ptr + count * 2 - 1)
                last_b[0] ^= 0x01
                return got

            with mock.patch.object(native, "decode_ptr_into", side_effect=corrupt_last_byte):
                out_last, blk_last = codec.compress_window(
                    u8_src, orig_dtype=torch.bfloat16, site_key="corrupt_last", layout=layout
                )
            self.assertEqual(out_last, CompressionOutcome.FALLBACK_ERROR)
            self.assertIsNone(blk_last)
        finally:
            codec.close()

    def test_verify_roundtrip_large_window_native_memcmp_speed(self) -> None:
        """Guard against 470x regression (e.g., CPython memoryview '<B' vs 'B' slow path)."""
        codec = SwapCoreAdaCodeCodec(
            SwapCodecConfig(
                enabled=True,
                storage_mode="native_arena",
                codec_threads=1,
                min_tensor_bytes=4096,
                verify_roundtrip=True,
            ),
            torch_mod=torch,
        )
        try:
            # 16 MiB BF16 window: native memcmp verify completes in milliseconds,
            # whereas Python element-by-element memoryview comparison takes >6 seconds.
            proto = _bf16_tensor("qkv_proj", 32768, seed=71)
            large_bf16 = proto.repeat(256).contiguous()  # 8,388,608 BF16 elements = 16 MiB
            layout, _, win_bytes = compute_storage_window(large_bf16)
            self.assertEqual(win_bytes, 16 * 1024 * 1024)
            u8_src = extract_window_u8_view(large_bf16, layout).contiguous()

            out, blk = codec.compress_window(
                u8_src, orig_dtype=torch.bfloat16, site_key="large_16m", layout=layout
            )
            self.assertEqual(out, CompressionOutcome.COMPRESSED)
            self.assertIsNotNone(blk)
            st = codec.stats()
            self.assertEqual(st["timing"]["verify_calls"], 1)
            self.assertGreater(st["timing"]["verify_time_s"], 0.0)
            self.assertLess(
                st["timing"]["verify_time_s"],
                1.0,
                f"verify_roundtrip on 16 MiB took {st['timing']['verify_time_s']:.3f}s (expected <1.0s via native memcmp)",
            )
            codec.release_block(blk)
        finally:
            codec.close()


class TestRefSlabArena(unittest.TestCase):
    def test_ondemand_vs_slab_pool_refcount_and_huge_slab(self) -> None:
        # On-demand frees immediately
        ondemand = RefSlabArena(slab_size_mb=None, pin_memory=False, torch_mod=torch)
        s1 = ondemand.allocate(16384)
        s2 = ondemand.allocate(8192)
        self.assertEqual(ondemand.stats()["total_capacity_bytes"], 16384 + 8192)
        self.assertEqual(ondemand.stats()["std_slab_count"], 0)
        self.assertTrue(ondemand.release(s1))
        self.assertFalse(ondemand.release(s1))
        self.assertEqual(ondemand.stats()["total_capacity_bytes"], 8192)
        ondemand.release(s2)
        self.assertEqual(ondemand.stats()["total_capacity_bytes"], 0)

        # Standard slab pool (1 MiB) + bump allocation + non-reuse while refcount > 0 + idle retention + huge slab
        pool = RefSlabArena(slab_size_mb=1, alignment_bytes=512, pin_memory=False, torch_mod=torch)
        a = pool.allocate(600 * 1024)
        b = pool.allocate(400 * 1024)
        self.assertEqual(pool.stats()["std_slab_count"], 1)
        self.assertEqual(pool.stats()["idle_std_slab_count"], 0)

        # Release a -> slab 1 still has b (refcount=1), so c (500 KiB) CANNOT reuse hole in slab 1 -> allocates slab 2!
        pool.release(a)
        c = pool.allocate(500 * 1024)
        self.assertEqual(pool.stats()["std_slab_count"], 2)
        self.assertEqual(pool.stats()["total_capacity_bytes"], 2 * 1024 * 1024)

        # Release b -> slab 1 refcount hits 0 and becomes idle (retained!)
        pool.release(b)
        self.assertEqual(pool.stats()["idle_std_slab_count"], 1)
        self.assertEqual(pool.stats()["total_capacity_bytes"], 2 * 1024 * 1024)

        # Huge slab (> 1 MiB) is freed immediately on release
        huge = pool.allocate(2 * 1024 * 1024)
        self.assertEqual(pool.stats()["huge_slab_count"], 1)
        pool.release(huge)
        self.assertEqual(pool.stats()["huge_slab_count"], 0)
        self.assertEqual(pool.stats()["total_capacity_bytes"], 2 * 1024 * 1024)

        pool.release(c)
        self.assertEqual(pool.stats()["idle_std_slab_count"], 2)
        self.assertEqual(pool.stats()["active_slot_bytes"], 0)
        self.assertEqual(pool.stats()["total_capacity_bytes"], 2 * 1024 * 1024)
        pool.clear()


class TestSwapCoreBoundaryCases(unittest.TestCase):
    def _run_six_boundaries(self, storage_mode: str, slab_size_mb: int | float | None) -> None:
        backend = _SpyCpuBackend()
        arena = RefSlabArena(slab_size_mb=slab_size_mb, pin_memory=False, torch_mod=torch)
        codec = SwapCoreAdaCodeCodec(
            SwapCodecConfig(
                enabled=True,
                storage_mode=storage_mode,
                codec_threads=1,
                min_tensor_bytes=4096,
                min_net_saving_ratio=0.05,
                verify_roundtrip=True,
            ),
            torch_mod=torch,
        )
        cache = RefSwapCache(arena, capacity_mb=0.0, enable_prefetch=False, codec=codec, backend=backend)

        try:
            # 1) Contiguous BF16
            t1 = _bf16_tensor("qkv_proj", 8192, seed=1, shape=(64, 128))
            h1 = cache.put(t1, site_key="case1")
            self.assertEqual(h1.state, SwapState.DDR_ONLY)
            self.assertIsNone(h1.pinned_slot)
            self.assertIsNotNone(h1.compressed_block)
            r1 = cache.pop(h1)
            self.assertEqual(h1.state, SwapState.EMPTY)
            self.assertTrue(torch.equal(r1.view(torch.uint16), t1.view(torch.uint16)))

            # 2) Strided / transposed BF16 view
            t2_base = _bf16_tensor("mlp_up", 16384, seed=2, shape=(128, 128))
            t2 = t2_base[:96, 16:112].transpose(0, 1)
            h2 = cache.put(t2, site_key="case2")
            self.assertEqual(h2.state, SwapState.DDR_ONLY)
            r2 = cache.pop(h2)
            self.assertEqual(r2.shape, t2.shape)
            self.assertEqual(r2.stride(), t2.stride())
            self.assertTrue(
                torch.equal(r2.contiguous().view(torch.uint16), t2.contiguous().view(torch.uint16))
            )

            # 3) Non-zero storage_offset view
            t3_base = _bf16_tensor("rmsnorm", 16384, seed=3)
            t3 = t3_base[2100:10292]  # byte offset 4200 -> win_start=4096, rel_off=52
            h3 = cache.put(t3, site_key="case3")
            self.assertEqual(h3.layout.window_byte_offset, 4096)
            self.assertEqual(h3.layout.relative_element_offset, 52)
            r3 = cache.pop(h3)
            self.assertEqual(r3.storage_offset(), 52)
            self.assertTrue(torch.equal(r3.view(torch.uint16), t3.view(torch.uint16)))

            # 4) Incompressible noise + unsupported dtype fallback (raw pinned fallback)
            t4_noise = _bf16_tensor("incompressible_noise", 8192, seed=4)
            t4_fp32 = torch.randn(1024, dtype=torch.float32)
            h4a = cache.put(t4_noise, site_key="case4_noise")
            h4b = cache.put(t4_fp32, site_key="case4_fp32")
            self.assertEqual(h4a.state, SwapState.DDR_ONLY)
            self.assertIsNotNone(h4a.pinned_slot)
            self.assertIsNone(h4a.compressed_block)
            self.assertEqual(h4b.state, SwapState.DDR_ONLY)
            self.assertIsNotNone(h4b.pinned_slot)
            self.assertIsNone(h4b.compressed_block)
            self.assertTrue(torch.equal(cache.pop(h4a).view(torch.uint16), t4_noise.view(torch.uint16)))
            self.assertTrue(torch.equal(cache.pop(h4b), t4_fp32))

            # 5) REPLICATED zero-copy re-evict + transient H2D staging coexistence
            t5 = _bf16_tensor("swiglu", 8192, seed=5)
            h5 = cache.put(t5, site_key="case5")
            self.assertEqual(h5.state, SwapState.DDR_ONLY)
            h5.swap_in(wait=False)
            self.assertEqual(h5.state, SwapState.H2D_IN_PROGRESS)
            self.assertIsNotNone(h5.h2d_staging_slot)
            self.assertIsNotNone(h5.compressed_block)
            self.assertIsNone(h5.pinned_slot)
            sync_before_complete = len(backend.events_log)
            h5.complete_h2d()
            self.assertGreater(len(backend.events_log), sync_before_complete)
            self.assertEqual(h5.state, SwapState.REPLICATED)
            self.assertIsNone(h5.h2d_staging_slot)
            self.assertIsNotNone(h5.compressed_block)

            d2h_before = h5.d2h_bytes
            h5.evict_from_replicated()
            self.assertEqual(h5.state, SwapState.DDR_ONLY)
            self.assertEqual(h5.d2h_bytes, d2h_before)
            self.assertEqual(h5.re_evict_zero_copy_count, 1)
            self.assertIsNotNone(h5.compressed_block)
            r5 = cache.pop(h5)
            self.assertTrue(torch.equal(r5.view(torch.uint16), t5.view(torch.uint16)))

            # 6) In-flight consume() shortcut + idempotent clear()
            t6 = _bf16_tensor("qkv_proj", 8192, seed=6)
            h6 = cache.put(t6, site_key="case6", defer_complete_d2h=True)
            self.assertEqual(h6.state, SwapState.D2H_IN_PROGRESS)
            self.assertIsNotNone(h6.pinned_slot)
            self.assertIsNone(h6.compressed_block)
            enc_calls_before = codec.stats()["timing"]["encode_calls"]
            sync_before_shortcut = len(backend.events_log)
            r6 = cache.pop(h6)
            self.assertGreater(len(backend.events_log), sync_before_shortcut)
            self.assertEqual(codec.stats()["timing"]["encode_calls"], enc_calls_before)
            self.assertEqual(h6.state, SwapState.EMPTY)
            self.assertEqual(h6.h2d_bytes, 0)
            self.assertEqual(h6.inflight_consume_shortcut_count, 1)
            self.assertTrue(torch.equal(r6.view(torch.uint16), t6.view(torch.uint16)))
            self.assertFalse(h6.clear())
            self.assertFalse(h6.clear())

            step_summary = cache.step_end(0)
            m = cache.metrics()
            self.assertEqual(m["re_evict_zero_copy_count"], 1)
            self.assertEqual(m["inflight_consume_shortcut_count"], 1)
            self.assertEqual(m["live_handles"], 0)
            self.assertEqual(m["pinned_arena"]["active_slot_bytes"], 0)
            if slab_size_mb is None:
                self.assertEqual(step_summary["host_total"]["step_end_retained_pinned_bytes"], 0)
            else:
                self.assertGreater(step_summary["host_total"]["step_end_retained_pinned_bytes"], 0)
            self.assertGreater(m["process_rss"]["rss_bytes"], 0)
        finally:
            cache.close()

    def test_six_boundary_cases_across_modes_and_arenas(self) -> None:
        self._run_six_boundaries("cpu_bytes", None)
        self._run_six_boundaries("native_arena", None)
        self._run_six_boundaries("cpu_bytes", 1)

    def test_host_sync_precedes_cpu_compression(self) -> None:
        backend = _SpyCpuBackend()
        arena = RefSlabArena(slab_size_mb=None, pin_memory=False, torch_mod=torch)
        codec = SwapCoreAdaCodeCodec(
            SwapCodecConfig(enabled=True, storage_mode="cpu_bytes", min_tensor_bytes=4096),
            torch_mod=torch,
        )
        t = _bf16_tensor("qkv_proj", 4096, seed=77)
        h = RefSwapHandle(t, arena=arena, codec=codec, backend=backend)
        order: list[str] = []

        orig_sync = backend.host_synchronize_event
        orig_comp = codec.compress_window

        def wrapped_sync(ev: Any) -> None:
            order.append("sync")
            orig_sync(ev)

        def wrapped_comp(*args: Any, **kwargs: Any) -> Any:
            order.append("compress")
            return orig_comp(*args, **kwargs)

        with (
            mock.patch.object(backend, "host_synchronize_event", side_effect=wrapped_sync),
            mock.patch.object(codec, "compress_window", side_effect=wrapped_comp),
        ):
            h.start_d2h()
            h.complete_d2h()
        self.assertEqual(order, ["sync", "compress"])
        h.clear()
        codec.close()

    def test_capacity_eviction_and_autograd_hooks_parity(self) -> None:
        def run_training(with_hooks: bool) -> tuple[float, list[torch.Tensor], dict[str, Any]]:
            torch.manual_seed(2026)

            class SmallMLP(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.w1 = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16) * 0.02)
                    self.w2 = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16) * 0.02)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    h = torch.nn.functional.silu(x @ self.w1)
                    out = torch.nn.functional.silu(h @ self.w2)
                    return out.float().sum()

            model = SmallMLP()
            x = torch.randn(64, 64, dtype=torch.bfloat16)
            mgr: RefSwapManager | None = None
            if with_hooks:
                mgr = RefSwapManager(
                    slab_size_mb=None,
                    capacity_mb=0.0,
                    codec_config=SwapCodecConfig(
                        enabled=True,
                        storage_mode="cpu_bytes",
                        min_tensor_bytes=4096,
                        min_net_saving_ratio=0.05,
                    ),
                    backend=CpuRuntimeBackend(torch_mod=torch),
                    pin_memory=False,
                )
            try:
                if mgr is not None:
                    with mgr.hooks(model=model):
                        loss = model(x)
                    loss.backward()
                    mgr.step_end(0)
                    metrics = mgr.metrics()
                else:
                    loss = model(x)
                    loss.backward()
                    metrics = {}
                grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
                return float(loss.detach().float()), grads, metrics
            finally:
                if mgr is not None:
                    mgr.close()

        base_loss, base_grads, _ = run_training(False)
        hook_loss, hook_grads, hook_metrics = run_training(True)
        self.assertEqual(base_loss, hook_loss)
        for g0, g1 in zip(base_grads, hook_grads):
            self.assertTrue(torch.equal(g0.view(torch.uint16), g1.view(torch.uint16)))
        self.assertGreater(hook_metrics["put_count"], 0)
        self.assertEqual(hook_metrics["put_count"], hook_metrics["pop_count"])
        self.assertGreater(hook_metrics["compression"]["outcomes"]["compressed"], 0)

    def test_capacity_cache_eviction_and_slab_vs_ondemand_retention(self) -> None:
        backend = CpuRuntimeBackend(torch_mod=torch)
        # Capacity ~ 20 KiB: each 16 KiB tensor triggers eviction of older resident/replicated handles
        arena_od = RefSlabArena(slab_size_mb=None, pin_memory=False, torch_mod=torch)
        codec_od = SwapCoreAdaCodeCodec(
            SwapCodecConfig(enabled=True, storage_mode="cpu_bytes", min_tensor_bytes=4096),
            torch_mod=torch,
        )
        cache = RefSwapCache(arena_od, capacity_mb=20.0 / 1024.0, codec=codec_od, backend=backend)
        try:
            t_a = _bf16_tensor("qkv_proj", 8192, seed=101)  # 16 KiB
            t_b = _bf16_tensor("mlp_up", 8192, seed=102)    # 16 KiB
            h_a = cache.put(t_a, site_key="layerA")
            self.assertEqual(h_a.state, SwapState.HBM_ONLY)
            h_b = cache.put(t_b, site_key="layerB")
            self.assertEqual(h_a.state, SwapState.DDR_ONLY)
            self.assertEqual(h_b.state, SwapState.HBM_ONLY)

            # Swap h_a back in (REPLICATED), then insert t_c -> zero-copy re-evict of h_a!
            h_a.swap_in(wait=True)
            self.assertEqual(h_a.state, SwapState.REPLICATED)
            t_c = _bf16_tensor("swiglu", 8192, seed=103)
            h_c = cache.put(t_c, site_key="layerC")
            self.assertEqual(h_a.state, SwapState.DDR_ONLY)
            self.assertEqual(h_a.re_evict_zero_copy_count, 1)
            self.assertEqual(h_b.state, SwapState.DDR_ONLY)
            self.assertEqual(h_c.state, SwapState.HBM_ONLY)

            self.assertTrue(torch.equal(cache.pop(h_c).view(torch.uint16), t_c.view(torch.uint16)))
            self.assertTrue(torch.equal(cache.pop(h_b).view(torch.uint16), t_b.view(torch.uint16)))
            self.assertTrue(torch.equal(cache.pop(h_a).view(torch.uint16), t_a.view(torch.uint16)))
            s_od = cache.step_end(0)
            self.assertEqual(s_od["host_total"]["step_end_retained_pinned_bytes"], 0)
        finally:
            cache.close()

        # Compare against pooled slab (1 MiB representing 2048 MiB pool behavior)
        arena_pool = RefSlabArena(slab_size_mb=1, pin_memory=False, torch_mod=torch)
        codec_pool = SwapCoreAdaCodeCodec(
            SwapCodecConfig(enabled=True, storage_mode="cpu_bytes", min_tensor_bytes=4096),
            torch_mod=torch,
        )
        mgr_pool = RefSwapManager(
            RefSwapCache(arena_pool, capacity_mb=0.0, codec=codec_pool, backend=backend)
        )
        try:
            handles = [
                mgr_pool.stash(_bf16_tensor("qkv_proj", 8192, seed=200 + i), site_key=f"L{i}")
                for i in range(4)
            ]
            for h in reversed(handles):
                mgr_pool.unstash(h)
            s_pool = mgr_pool.step_end(0)
            self.assertEqual(s_pool["pinned_arena"]["std_slab_count"], 1)
            self.assertEqual(s_pool["pinned_arena"]["idle_std_slab_count"], 1)
            self.assertEqual(s_pool["host_total"]["step_end_retained_pinned_bytes"], 1024 * 1024)
        finally:
            mgr_pool.close()


if __name__ == "__main__":
    unittest.main()
