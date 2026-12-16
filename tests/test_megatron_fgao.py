"""Unit and contract tests for Phase 1 Megatron-Core FGAO AdaCode integration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
from typing import Any
import unittest
from unittest import mock


class TestMegatronFGAOAdapter(unittest.TestCase):
    def _require_torch_and_runtime(self) -> Any:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        from act_cpu_offload.codecs.native_runtime import NativeHostStore

        try:
            s = NativeHostStore(num_workers=1)
            s.close()
        except OSError:
            self.skipTest("C++ AdaCode runtime is not built")
        return torch

    def test_fgao_autograd_loss_grad_parity_margin_and_zero_pool_allocs(self) -> None:
        torch = self._require_torch_and_runtime()
        from act_cpu_offload.offload.megatron_fgao import MegatronFGAOAdaCodeAdapter
        from scripts.run_megatron_fgao_bench import (
            _CpuSimBackendForFGAO,
            _build_fgao_model,
            _measure_raw_pool_bytes,
            build_simulated_fgao_module,
        )

        def run_once(mode: str) -> dict[str, Any]:
            torch.manual_seed(777)
            fgao_mod = build_simulated_fgao_module(torch, use_cuda=False)
            model = _build_fgao_model(
                torch,
                fgao_mod,
                vocab_size=64,
                hidden_size=32,
                layers=3,
                emulate_bf16_linear=True,
                include_moe_group=False,
                device=torch.device("cpu"),
            )
            opt = torch.optim.SGD(model.parameters(), lr=1e-2)
            inputs = torch.randint(64, (2, 16))
            labels = torch.randint(64, (2, 16))

            offload = mode != "resident"
            mgr = fgao_mod.PipelineOffloadManager.get_instance()
            orig_offload = fgao_mod.ChunkOffloadHandler.offload
            orig_reload = fgao_mod.ChunkOffloadHandler.reload

            adapter = None
            if mode in ("fgao_adacode_strict", "fgao_adacode_deadline"):
                adapter_mode = (
                    "adacode_strict" if mode == "fgao_adacode_strict" else "adacode_deadline"
                )
                adapter = MegatronFGAOAdaCodeAdapter(
                    mode=adapter_mode,
                    min_elements=128,
                    pin_memory=False,
                    prefetch_depth=2,
                    codec_threads=2,
                    staging_budget_bytes=8 * 1024 * 1024,
                    raw_quota_bytes=2 * 1024 * 1024,
                    fgao_module=fgao_mod,
                    _backend=_CpuSimBackendForFGAO(torch),
                )

            losses: list[float] = []
            steady_packed = 0
            try:
                if adapter is not None:
                    adapter.__enter__()
                    self.assertIsNot(fgao_mod.ChunkOffloadHandler.offload, orig_offload)
                for step in range(3):
                    opt.zero_grad(set_to_none=True)
                    if step == 1 and adapter is not None:
                        adapter.reset_measurements()
                    if offload:
                        mgr.init_model_chunk_offload_handler(0, 1, None, 128, 0, 1.0)
                    loss = model(inputs, labels, offload=offload, step_idx=step)
                    loss.backward()
                    opt.step()
                    if offload:
                        mgr.reset()
                        if adapter is not None:
                            self.assertEqual(adapter._live_pinned, 0)
                            self.assertEqual(adapter._live_compressed, 0)
                    losses.append(float(loss.detach().float()))
                    if step >= 1 and adapter is not None:
                        steady_packed = adapter.stats()["packed_tensors"]

                grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
                pool_bytes = _measure_raw_pool_bytes(mgr)
                pool_len = len(mgr.cpu_tensor_pool._pools)
                summary_total = int(mgr.offload_summary_total_bytes) if offload else 0
                stats = adapter.stats() if adapter is not None else {}
                margin_disabled = (
                    sum(
                        1
                        for ch in mgr._cached_chunks_forward
                        for g in ch.offload_groups
                        if not g.offload
                    )
                    if offload
                    else 0
                )
            finally:
                if adapter is not None:
                    adapter.__exit__(None, None, None)

            self.assertIs(fgao_mod.ChunkOffloadHandler.offload, orig_offload)
            self.assertIs(fgao_mod.ChunkOffloadHandler.reload, orig_reload)
            if adapter is not None:
                self.assertEqual(adapter._live_pinned, 0)
                self.assertEqual(adapter._live_compressed, 0)

            return {
                "losses": losses,
                "grads": grads,
                "pool_bytes": pool_bytes,
                "pool_len": pool_len,
                "summary_total": summary_total,
                "stats": stats,
                "margin_disabled": margin_disabled,
                "steady_packed": steady_packed,
            }

        res = run_once("resident")
        raw = run_once("fgao_raw")
        strict = run_once("fgao_adacode_strict")
        deadline = run_once("fgao_adacode_deadline")

        self.assertEqual(raw["losses"], res["losses"])
        self.assertEqual(strict["losses"], res["losses"])
        self.assertEqual(deadline["losses"], res["losses"])
        for g_res, g_raw, g_st, g_dl in zip(
            res["grads"], raw["grads"], strict["grads"], deadline["grads"]
        ):
            self.assertTrue(torch.equal(g_res, g_raw))
            self.assertTrue(torch.equal(g_res, g_st))
            self.assertTrue(torch.equal(g_res, g_dl))

        self.assertGreater(raw["summary_total"], 0)
        self.assertGreater(raw["pool_bytes"], 0)
        for ada in (strict, deadline):
            st = ada["stats"]
            self.assertGreater(ada["summary_total"], 0)
            self.assertGreater(ada["margin_disabled"], 0)
            self.assertEqual(ada["pool_len"], 0)
            self.assertEqual(ada["pool_bytes"], 0)
            self.assertEqual(st["packed_tensors"], st["unpacked_tensors"])
            self.assertGreater(st["adacode_tensors"], 0)
            self.assertGreater(st["compression_ratio"], 1.0)
            self.assertTrue(st["calibration_finalized"])
        self.assertGreater(deadline["stats"]["calibration_hits"], 0)

    def test_1f1b_multimicrobatch_prefetch_and_tight_slack_three_way_admission(self) -> None:
        torch = self._require_torch_and_runtime()
        from act_cpu_offload.offload.megatron_fgao import MegatronFGAOAdaCodeAdapter
        from scripts.run_megatron_fgao_bench import (
            _CpuSimBackendForFGAO,
            _build_fgao_model,
            build_simulated_fgao_module,
        )

        def run_1f1b(mode: str, *, slack_s: float | None, raw_quota_bytes: int) -> dict[str, Any]:
            torch.manual_seed(999)
            fgao_mod = build_simulated_fgao_module(torch, use_cuda=False)
            model = _build_fgao_model(
                torch,
                fgao_mod,
                vocab_size=64,
                hidden_size=32,
                layers=3,
                emulate_bf16_linear=True,
                include_moe_group=False,
                device=torch.device("cpu"),
            )
            opt = torch.optim.SGD(model.parameters(), lr=1e-2)
            num_mbs = 4
            warmup_mbs = 2
            micro_in = [torch.randint(64, (2, 16)) for _ in range(num_mbs)]
            micro_lbl = [torch.randint(64, (2, 16)) for _ in range(num_mbs)]

            offload = mode != "resident"
            mgr = fgao_mod.PipelineOffloadManager.get_instance()
            adapter = None
            if offload:
                adapter = MegatronFGAOAdaCodeAdapter(
                    mode=mode,
                    min_elements=128,
                    pin_memory=False,
                    prefetch_depth=3,
                    codec_threads=2,
                    staging_budget_bytes=8 * 1024 * 1024,
                    raw_quota_bytes=raw_quota_bytes,
                    slack_s=slack_s,
                    fgao_module=fgao_mod,
                    _backend=_CpuSimBackendForFGAO(torch),
                )

            losses: list[float] = []
            with adapter if adapter is not None else _null_ctx():
                for step in range(2):
                    opt.zero_grad(set_to_none=True)
                    if step == 1 and adapter is not None:
                        adapter.reset_measurements()
                    mb_losses = {}
                    total = 0.0

                    def fwd(mb: int) -> None:
                        nonlocal total
                        if offload:
                            mgr.init_model_chunk_offload_handler(0, 1, None, 128, 0, 1.0)
                        l = model(micro_in[mb], micro_lbl[mb], offload=offload, step_idx=step) / num_mbs
                        mb_losses[mb] = l
                        total += float(l.detach().float())

                    def bwd(mb: int) -> None:
                        mb_losses.pop(mb).backward()

                    for mb in range(warmup_mbs):
                        fwd(mb)
                    for fmb in range(warmup_mbs, num_mbs):
                        bwd(fmb - warmup_mbs)
                        fwd(fmb)
                    for bmb in range(num_mbs - warmup_mbs, num_mbs):
                        bwd(bmb)
                    opt.step()
                    if offload:
                        mgr.reset()
                    losses.append(total)

                stats = adapter.stats() if adapter is not None else {}
                cal_life = (
                    adapter.calibration.lifetime_for((0, 0, 0, 0, "attn_norm"))
                    if adapter is not None
                    else None
                )
            return {"losses": losses, "stats": stats, "cal_life": cal_life}

        res = run_1f1b("resident", slack_s=None, raw_quota_bytes=0)
        normal = run_1f1b("adacode_deadline", slack_s=None, raw_quota_bytes=2 * 1024 * 1024)
        tight = run_1f1b("adacode_deadline", slack_s=1e-7, raw_quota_bytes=4096)

        self.assertEqual(normal["losses"], res["losses"])
        self.assertEqual(tight["losses"], res["losses"])
        nst = normal["stats"]
        self.assertGreater(nst["prefetch_hits"], 0)
        self.assertGreater(nst["calibration_hits"], 0)
        self.assertEqual(nst["calibration_misses"], 0)
        self.assertIsNotNone(normal["cal_life"])
        self.assertGreaterEqual(normal["cal_life"], 0.0)

        tst = tight["stats"]
        self.assertGreater(tst["admit_raw_pinned_count"], 0)
        self.assertGreater(tst["admit_backpressure_compress_count"], 0)

    def test_views_non_bf16_moe_dedup_forced_release_direct_pop_and_backpressure(self) -> None:
        torch = self._require_torch_and_runtime()
        from act_cpu_offload.offload.megatron_fgao import MegatronFGAOAdaCodeAdapter
        from act_cpu_offload.traces.synthetic import generate_synthetic_bf16_tensor
        from scripts.run_megatron_fgao_bench import (
            _CpuSimBackendForFGAO,
            build_simulated_fgao_module,
        )

        fgao_mod = build_simulated_fgao_module(torch, use_cuda=False)
        mgr = fgao_mod.PipelineOffloadManager.get_instance()

        def make_bf16(op: str, n: int, seed: int) -> Any:
            raw = generate_synthetic_bf16_tensor(op, n, seed=seed)
            return torch.frombuffer(bytearray(raw.tobytes()), dtype=torch.uint16).clone().view(torch.bfloat16)

        with MegatronFGAOAdaCodeAdapter(
            mode="adacode_deadline",
            min_elements=64,
            pin_memory=False,
            prefetch_depth=2,
            codec_threads=2,
            staging_budget_bytes=64 * 1024,  # 64 KiB budget -> exercises mid-group flush
            raw_quota_bytes=16 * 1024,
            fgao_module=fgao_mod,
            _backend=_CpuSimBackendForFGAO(torch),
        ) as adapter:
            # Step 0 warmup: views (>=0.5 and <0.5), non-BF16, intra-group dedup, forced release, MoE group.
            mgr.init_model_chunk_offload_handler(0, 1, None, 64, 0, 1.0)
            chunk = mgr.cur_forward_chunk()

            # 1) Dense group with views, non-BF16, dedup, and forced_released_tensors
            base = make_bf16("qkv_proj", 4096, seed=1).reshape(64, 64)
            high_cov_view = base[:48].transpose(0, 1)  # >= 0.5 coverage, non-contiguous
            low_cov_view = base[::4]  # 0.25 < 0.5 coverage, non-contiguous
            fp32_t = torch.randn(128, dtype=torch.float32)
            int64_t = torch.arange(128, dtype=torch.int64)
            dup_a = make_bf16("rmsnorm", 2048, seed=2)
            dup_b = dup_a  # exact duplicate within same group
            forced_t = make_bf16("swiglu", 2048, seed=3)

            high_cov_expected = high_cov_view.clone()
            low_cov_expected = low_cov_view.clone()
            dup_expected = dup_a.clone()
            forced_expected = forced_t.clone()

            chunk.on_group_start_forward("qkv_linear")
            with mgr:
                tags_g1 = [
                    mgr.on_save_for_backward(high_cov_view),
                    mgr.on_save_for_backward(low_cov_view),
                    mgr.on_save_for_backward(fp32_t),
                    mgr.on_save_for_backward(int64_t),
                    mgr.on_save_for_backward(dup_a),
                    mgr.on_save_for_backward(dup_b),
                    mgr.on_save_for_backward(forced_t),
                ]
            chunk.on_group_commit_forward("qkv_linear", [forced_t])
            # forced_released_tensors must have its storage resized to 0 immediately.
            self.assertEqual(forced_t.untyped_storage().nbytes(), 0)

            # 2) Tight mid-group backpressure group (4 x 24 KiB = 96 KiB > 64 KiB budget)
            bp_tensors = [make_bf16("mlp_up", 12288, seed=10 + i) for i in range(4)]
            bp_expected = [t.clone() for t in bp_tensors]
            chunk.on_group_start_forward("mlp_norm")
            with mgr:
                tags_bp = [mgr.on_save_for_backward(t) for t in bp_tensors]
            chunk.on_group_commit_forward("mlp_norm", [])

            # 3) MoE dynamic-shape group (use_cpu_pool=False)
            moe_t0 = make_bf16("moe_expert", 2048, seed=20)
            moe_t0_exp = moe_t0.clone()
            chunk.on_group_start_forward("expert_fc1")
            with mgr:
                tag_moe0 = mgr.on_save_for_backward(moe_t0)
            chunk.on_group_commit_forward("expert_fc1", [])

            # Backward pass (reverse group order)
            chunk.on_group_start_backward()
            got_moe0 = chunk.tensor_pop(tag_moe0)
            chunk.on_group_commit_backward("expert_fc1")
            self.assertTrue(torch.equal(got_moe0.view(torch.uint16), moe_t0_exp.view(torch.uint16)))

            chunk.on_group_start_backward()
            got_bp = [chunk.tensor_pop(tag) for tag in tags_bp]
            chunk.on_group_commit_backward("mlp_norm")
            for got, exp in zip(got_bp, bp_expected):
                self.assertTrue(torch.equal(got.view(torch.uint16), exp.view(torch.uint16)))

            chunk.on_group_start_backward()
            got_g1 = [chunk.tensor_pop(tag) for tag in tags_g1]
            chunk.on_group_commit_backward("qkv_linear")
            self.assertTrue(torch.equal(got_g1[0].view(torch.uint16), high_cov_expected.view(torch.uint16)))
            self.assertTrue(torch.equal(got_g1[1].view(torch.uint16), low_cov_expected.view(torch.uint16)))
            self.assertTrue(torch.equal(got_g1[2], fp32_t))
            self.assertTrue(torch.equal(got_g1[3], int64_t))
            self.assertTrue(torch.equal(got_g1[4].view(torch.uint16), dup_expected.view(torch.uint16)))
            self.assertTrue(torch.equal(got_g1[5].view(torch.uint16), dup_expected.view(torch.uint16)))
            self.assertTrue(torch.equal(got_g1[6].view(torch.uint16), forced_expected.view(torch.uint16)))

            mgr.reset()
            st = adapter.stats()
            self.assertGreaterEqual(st["dedup_hits"], 1)
            self.assertGreaterEqual(st["raw_tensors"], 2)  # fp32 + int64 routed raw
            self.assertGreaterEqual(st["staging_backpressure_waits"], 1)

            # Step 1: MoE group with DIFFERENT token count reuses shape-invariant prior cleanly!
            moe_t1 = make_bf16("moe_expert", 3072, seed=21)
            moe_t1_exp = moe_t1.clone()
            grp = chunk.offload_groups[0]
            # Also test direct handler.offload + tensor_pop fallback (with dedup) outside bulk_reload_group.
            s_a = chunk.offload(moe_t1, use_cpu_pool=grp.use_cpu_pool)
            s_b = chunk.offload(moe_t1, use_cpu_pool=grp.use_cpu_pool)
            r_a = chunk.reload(s_a)
            r_b = chunk.reload(s_b)
            self.assertTrue(torch.equal(r_a.view(torch.uint16), moe_t1_exp.view(torch.uint16)))
            self.assertTrue(torch.equal(r_b.view(torch.uint16), moe_t1_exp.view(torch.uint16)))
            adapter.end_step()
            self.assertEqual(adapter._live_pinned, 0)
            self.assertEqual(adapter._live_compressed, 0)

    def test_compatibility_validation_stub_and_env(self) -> None:
        from act_cpu_offload.offload.megatron_fgao import (
            ensure_nvte_cpu_offload_v1,
            install_te_cpu_offload_stub,
            validate_fgao_compatibility,
        )

        # Env helper
        prev_env = os.environ.get("NVTE_CPU_OFFLOAD_V1")
        try:
            os.environ.pop("NVTE_CPU_OFFLOAD_V1", None)
            warns = validate_fgao_compatibility(
                offload_modules=("core_attn", "qkv_linear"),
                recompute_modules=("core_attn", "layernorm"),
                te_installed=True,
            )
            self.assertEqual(len(warns), 2)
            self.assertEqual(ensure_nvte_cpu_offload_v1(), "1")
            self.assertEqual(os.environ.get("NVTE_CPU_OFFLOAD_V1"), "1")
        finally:
            if prev_env is None:
                os.environ.pop("NVTE_CPU_OFFLOAD_V1", None)
            else:
                os.environ["NVTE_CPU_OFFLOAD_V1"] = prev_env

        # SAC hard conflicts
        with self.assertRaises(ValueError):
            validate_fgao_compatibility(offload_modules=("qkv_linear",), recompute_modules=("mhc",))
        with self.assertRaises(ValueError):
            validate_fgao_compatibility(
                offload_modules=("expert_fc1",), recompute_modules=("moe",)
            )
        with self.assertRaises(ValueError):
            validate_fgao_compatibility(
                offload_modules=("gdp_qkv",), recompute_modules=("gdp_in_proj",)
            )
        with self.assertRaises(ValueError):
            validate_fgao_compatibility(
                offload_modules=("qkv_linear",),
                recompute_granularity="full",
                overlap_moe_expert_parallel_comm=True,
            )

        # CUDA Graph rules
        fake_torch_no_pr = types.SimpleNamespace(
            autograd=types.SimpleNamespace(graph=types.SimpleNamespace())
        )
        with self.assertRaises(ValueError):
            validate_fgao_compatibility(
                offload_modules=("qkv_linear",),
                cuda_graph_impl="full_iteration",
                torch_module=fake_torch_no_pr,
            )
        fake_torch_with_pr = types.SimpleNamespace(
            autograd=types.SimpleNamespace(
                graph=types.SimpleNamespace(set_override_stale_capture_stream=lambda *a: None)
            )
        )
        self.assertEqual(
            validate_fgao_compatibility(
                offload_modules=("qkv_linear",),
                cuda_graph_impl="full_iteration",
                torch_module=fake_torch_with_pr,
            ),
            [],
        )
        with self.assertRaises(ValueError):
            validate_fgao_compatibility(
                offload_modules=("qkv_linear",),
                cuda_graph_impl="local",
            )
        with self.assertRaises(ValueError):
            validate_fgao_compatibility(
                offload_modules=("expert_fc1",),
                cuda_graph_impl="local",
                cuda_graph_modules=("moe",),
            )
        self.assertEqual(
            validate_fgao_compatibility(
                offload_modules=("expert_fc1", "moe_act"),
                cuda_graph_impl="local",
                cuda_graph_modules=("attn",),
            ),
            [],
        )
        te_cg_warns = validate_fgao_compatibility(
            offload_modules=("qkv_linear",),
            cuda_graph_impl="transformer_engine",
            cuda_graph_scope=("attn",),
        )
        self.assertEqual(len(te_cg_warns), 1)

        # Stub installer test (isolated sys.modules patch)
        m_root = types.ModuleType("megatron")
        m_core = types.ModuleType("megatron.core")
        m_ext = types.ModuleType("megatron.core.extensions")
        m_root.core = m_core  # type: ignore[attr-defined]
        m_core.extensions = m_ext  # type: ignore[attr-defined]
        keys_to_clean = (
            "megatron",
            "megatron.core",
            "megatron.core.extensions",
            "megatron.core.extensions.transformer_engine",
            "megatron.core.extensions.transformer_engine.cpu_offload",
        )
        saved = {k: sys.modules.get(k) for k in keys_to_clean}
        try:
            for k in keys_to_clean:
                sys.modules.pop(k, None)
            sys.modules["megatron"] = m_root
            sys.modules["megatron.core"] = m_core
            sys.modules["megatron.core.extensions"] = m_ext
            self.assertTrue(install_te_cpu_offload_stub())
            self.assertFalse(
                sys.modules["megatron.core.extensions.transformer_engine.cpu_offload"].CPUOffloadEnabled
            )
            # Second call is idempotent and sees existing stub.
            self.assertFalse(install_te_cpu_offload_stub())
        finally:
            for k, val in saved.items():
                if val is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = val

    def test_simulated_bench_cli_m1_and_m3_with_moe_group(self) -> None:
        self._require_torch_and_runtime()
        from scripts.run_megatron_fgao_bench import main as bench_main

        with tempfile.TemporaryDirectory() as tmpdir:
            out_m1 = Path(tmpdir) / "m1.json"
            out_m3 = Path(tmpdir) / "m3_moe.json"

            with mock.patch.object(
                sys,
                "argv",
                [
                    "run_megatron_fgao_bench.py",
                    "--backend",
                    "simulated",
                    "--mode",
                    "all",
                    "--layers",
                    "3",
                    "--batch-size",
                    "2",
                    "--seq-len",
                    "16",
                    "--hidden-size",
                    "32",
                    "--vocab-size",
                    "64",
                    "--min-offloaded-tensor-size",
                    "128",
                    "--microbatches",
                    "1",
                    "--warmup",
                    "1",
                    "--steps",
                    "2",
                    "--staging-budget-mib",
                    "8",
                    "--raw-quota-mib",
                    "2",
                    "--json-out",
                    str(out_m1),
                ],
            ):
                self.assertEqual(bench_main(), 0)
            p1 = json.loads(out_m1.read_text(encoding="utf-8"))
            self.assertEqual(len(p1["cases"]), 4)
            for c in p1["cases"]:
                self.assertEqual(c["loss_delta_vs_resident"], 0.0)
            raw_case_m1 = next(c for c in p1["cases"] if c["mode"] == "fgao_raw")
            self.assertEqual(raw_case_m1["megatron_raw_unpooled_peak_bytes"], 0)

            with mock.patch.object(
                sys,
                "argv",
                [
                    "run_megatron_fgao_bench.py",
                    "--backend",
                    "simulated",
                    "--mode",
                    "all",
                    "--layers",
                    "3",
                    "--batch-size",
                    "2",
                    "--seq-len",
                    "16",
                    "--hidden-size",
                    "32",
                    "--vocab-size",
                    "64",
                    "--min-offloaded-tensor-size",
                    "128",
                    "--include-moe-group",
                    "--microbatches",
                    "3",
                    "--warmup",
                    "1",
                    "--steps",
                    "2",
                    "--staging-budget-mib",
                    "8",
                    "--raw-quota-mib",
                    "2",
                    "--json-out",
                    str(out_m3),
                ],
            ):
                self.assertEqual(bench_main(), 0)
            p3 = json.loads(out_m3.read_text(encoding="utf-8"))
            self.assertEqual(len(p3["cases"]), 4)
            for c in p3["cases"]:
                self.assertEqual(c["loss_delta_vs_resident"], 0.0)
            raw_case_m3 = next(c for c in p3["cases"] if c["mode"] == "fgao_raw")
            self.assertGreater(raw_case_m3["megatron_raw_unpooled_peak_bytes"], 0)
            self.assertGreaterEqual(
                raw_case_m3["host_peak_bytes"],
                raw_case_m3["megatron_raw_pool_bytes"] + raw_case_m3["megatron_raw_unpooled_peak_bytes"],
            )

    def test_cuda_runtime_backend_none_event_safety(self) -> None:
        from act_cpu_offload.offload.async_cuda_adacode import _CudaRuntimeBackend

        backend = _CudaRuntimeBackend.__new__(_CudaRuntimeBackend)
        self.assertTrue(backend.event_query(None))
        backend.event_synchronize(None)
        backend.wait_event(object(), None)

    def test_stage1_exception_and_midstep_close_never_deadlock(self) -> None:
        torch = self._require_torch_and_runtime()
        from act_cpu_offload.offload.megatron_fgao import MegatronFGAOAdaCodeAdapter
        from scripts.run_megatron_fgao_bench import (
            _CpuSimBackendForFGAO,
            build_simulated_fgao_module,
        )

        fgao_mod = build_simulated_fgao_module(torch, use_cuda=False)
        mgr = fgao_mod.PipelineOffloadManager.get_instance()
        adapter = MegatronFGAOAdaCodeAdapter(
            mode="adacode_strict",
            min_elements=1,
            pin_memory=False,
            prefetch_depth=3,
            codec_threads=2,
            staging_budget_bytes=8 * 1024 * 1024,
            raw_quota_bytes=1 * 1024 * 1024,
            fgao_module=fgao_mod,
            _backend=_CpuSimBackendForFGAO(torch),
        )
        with adapter:
            mgr.init_model_chunk_offload_handler(0, 1, None, 1, 0, 1.0)
            chunk = mgr._cached_chunks_forward[0]
            with mgr:
                chunk.on_group_start_forward("attn_norm")
                x0 = torch.randn(4, 256, dtype=torch.bfloat16)
                x1 = torch.randn(4, 256, dtype=torch.bfloat16)
                chunk.tensor_push(x0)
                chunk.tensor_push(x1)
            chunk.on_group_commit_forward("attn_norm", [])

            with adapter._lock:
                gk = next(iter(adapter._groups.keys()))
                entries = list(adapter._groups[gk])
            self.assertEqual(len(entries), 2)

            # Duplicate _schedule_group_stage1 calls must mark decode_scheduled once and not deadlock.
            adapter._schedule_group_stage1(gk, deadline_ms=1.0)
            adapter._schedule_group_stage1(gk, deadline_ms=1.0)
            for e in entries:
                e.decode_done.wait(timeout=5.0)
                self.assertTrue(e.decode_done.is_set())
                self.assertTrue(e.decode_scheduled)

            # An unexpected error before staging_pool.acquire must still set decode_error & decode_done.
            with mgr:
                chunk.on_group_start_forward("qkv_linear")
                x2 = torch.randn(4, 256, dtype=torch.bfloat16)
                chunk.tensor_push(x2)
            chunk.on_group_commit_forward("qkv_linear", [])
            with adapter._lock:
                gk2 = [k for k in adapter._groups.keys() if k != gk][0]
                e2 = adapter._groups[gk2][0]

            assert adapter.host_store is not None
            with mock.patch.object(
                adapter.host_store.staging_pool,
                "try_acquire_speculative",
                side_effect=RuntimeError("boom_in_stage1"),
            ):
                adapter._run_stage1_decode(e2, priority_tier=1, deadline_ms=1.0)
            self.assertTrue(e2.decode_done.is_set())
            self.assertIsInstance(e2.decode_error, RuntimeError)

            # Mid-step close while another group is still in flight must complete promptly without deadlock.
            with mgr:
                chunk.on_group_start_forward("mlp_norm")
                x3 = torch.randn(4, 256, dtype=torch.bfloat16)
                chunk.tensor_push(x3)
            chunk.on_group_commit_forward("mlp_norm", [])
            with adapter._lock:
                gk3 = [k for k in adapter._groups.keys() if k not in (gk, gk2)][0]
            adapter._schedule_group_stage1(gk3, deadline_ms=1.0)

            t_done = threading.Event()
            t = threading.Thread(target=lambda: (adapter.close(), t_done.set()), daemon=True)
            t.start()
            self.assertTrue(t_done.wait(timeout=5.0), "adapter.close() deadlocked mid-step")

    def test_speculative_staging_headroom_prevents_backpressure_starvation(self) -> None:
        torch = self._require_torch_and_runtime()
        from act_cpu_offload.offload.pinned_staging import PinnedStagingPool
        from scripts.run_megatron_fgao_bench import _CpuSimBackendForFGAO, run_fgao_mode

        pool = PinnedStagingPool(
            _CpuSimBackendForFGAO(torch),
            pin_memory=False,
            budget_bytes=1024 * 1024,
            raw_quota_bytes=256 * 1024,
        )
        self.assertTrue(pool.can_acquire_speculative(256 * 1024))
        self.assertFalse(pool.can_acquire_speculative(768 * 1024))
        self.assertIsNone(pool.try_acquire_speculative((1, 1024), torch.bfloat16, 768 * 1024))
        h = pool.acquire((64, 1024), torch.bfloat16, 128 * 1024)
        self.assertTrue(pool.can_acquire_speculative(256 * 1024))
        self.assertFalse(pool.can_acquire_speculative(512 * 1024))
        h2 = pool.try_acquire_speculative((128, 1024), torch.bfloat16, 256 * 1024)
        self.assertIsNotNone(h2)
        self.assertIsNone(pool.try_acquire_speculative((128, 1024), torch.bfloat16, 256 * 1024))
        pool.release(h2)
        pool.release(h)

        # Tight staging budget smaller than step offload with prefetch_depth=3 must not hit 5s timeouts.
        base_args = dict(
            backend="simulated",
            layers=8,
            batch_size=4,
            seq_len=64,
            hidden_size=128,
            vocab_size=64,
            min_offloaded_tensor_size=256,
            include_moe_group=False,
            microbatches=1,
            warmup_microbatches=0,
            warmup=1,
            steps=2,
            learning_rate=1e-3,
            seed=303,
            selector="contiguous_opt",
            codec_threads=2,
            prefetch_depth=3,
            staging_budget_mib=0.5,
            raw_quota_mib=0.125,
            max_inflight_h2d_fraction=0.35,
            slack_ms=0.0,
            nt_store_policy="auto",
            nt_store_llc_mib=0.0,
            use_nt_stores=False,
            no_nt_stores=False,
            no_dedup=False,
            no_pin_memory=True,
        )
        res_base = run_fgao_mode(
            argparse.Namespace(**base_args),
            "resident",
            device=torch.device("cpu"),
            use_cuda=False,
            emulate_bf16_linear=True,
        )
        t0 = time.perf_counter()
        res_strict = run_fgao_mode(
            argparse.Namespace(**base_args),
            "fgao_adacode_strict",
            device=torch.device("cpu"),
            use_cuda=False,
            emulate_bf16_linear=True,
        )
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 10.0)
        self.assertEqual(abs(res_strict["loss"] - res_base["loss"]), 0.0)
        self.assertLessEqual(res_strict["pinned_peak_bytes"], int(1.0 * 1024 * 1024))
        st = res_strict["stats"]
        self.assertEqual(st["prefetch_hits"] + st["prefetch_waits"], st["prefetch_requests"])
        self.assertLessEqual(st["prefetch_in_progress_hits"], st["prefetch_waits"])
        self.assertGreaterEqual(st["prefetch_effective_hit_rate"], st["prefetch_hit_rate"])
        self.assertGreaterEqual(st["prefetch_speculative_yields"], 0)
        self.assertGreaterEqual(st["h2d_pace_syncs"], 0)

    def test_tiered_speculative_headroom_and_priority_ordering(self) -> None:
        torch = self._require_torch_and_runtime()
        from act_cpu_offload.offload.megatron_fgao import MegatronFGAOAdaCodeAdapter
        from scripts.run_megatron_fgao_bench import (
            _CpuSimBackendForFGAO,
            build_simulated_fgao_module,
        )

        self.assertAlmostEqual(MegatronFGAOAdaCodeAdapter._speculative_reserve_fraction(0), 0.15)
        self.assertAlmostEqual(MegatronFGAOAdaCodeAdapter._speculative_reserve_fraction(1), 0.25)
        self.assertAlmostEqual(MegatronFGAOAdaCodeAdapter._speculative_reserve_fraction(2), 0.40)
        self.assertAlmostEqual(MegatronFGAOAdaCodeAdapter._speculative_reserve_fraction(5), 0.40)

        fgao_mod = build_simulated_fgao_module(torch, use_cuda=False)
        adapter = MegatronFGAOAdaCodeAdapter(
            mode="adacode_strict",
            min_elements=1,
            pin_memory=False,
            prefetch_depth=6,
            codec_threads=1,
            staging_budget_bytes=4 * 1024 * 1024,
            fgao_module=fgao_mod,
            _backend=_CpuSimBackendForFGAO(torch),
        )
        self.assertEqual(adapter.prefetch_depth, 6)
        self.assertAlmostEqual(adapter.max_inflight_h2d_fraction, 0.35)
        with adapter:
            mgr = fgao_mod.PipelineOffloadManager.get_instance()
            mgr.init_model_chunk_offload_handler(0, 1, None, 1, 0, 1.0)
            chunk = mgr._cached_chunks_forward[0]
            for name in ("attn_norm", "qkv_linear", "mlp_norm"):
                with mgr:
                    chunk.on_group_start_forward(name)
                    chunk.tensor_push(torch.randn(2, 256, dtype=torch.bfloat16))
                chunk.on_group_commit_forward(name, [])

            with adapter._lock:
                gkeys = list(adapter._groups.keys())
            self.assertEqual(len(gkeys), 3)

            submitted_prios: list[int] = []
            seen_reserves: list[float] = []
            orig_submit = adapter._decode_pool.submit  # type: ignore[union-attr]
            orig_run = adapter._run_stage1_decode

            def spy_submit(priority: int, fn: Any, **kw: Any) -> Any:
                submitted_prios.append(int(priority))
                return orig_submit(priority, fn, **kw)

            def spy_run(entry: Any, **kw: Any) -> Any:
                seen_reserves.append(float(kw.get("speculative_reserve_fraction", 0.5)))
                return orig_run(entry, **kw)

            with mock.patch.object(adapter._decode_pool, "submit", side_effect=spy_submit):
                with mock.patch.object(adapter, "_run_stage1_decode", side_effect=spy_run):
                    for rank, gk in enumerate(reversed(gkeys)):
                        adapter._schedule_group_stage1(gk, rank=rank, deadline_ms=float(rank + 1))
                    adapter._decode_pool.wait_idle()  # type: ignore[union-attr]

            self.assertEqual(submitted_prios, [1, 2, 3])
            self.assertEqual(sorted(seen_reserves), [0.15, 0.25, 0.40])

    def test_inflight_h2d_pacing_caps_backlog_and_keeps_single_group_async(self) -> None:
        torch = self._require_torch_and_runtime()
        from act_cpu_offload.offload.megatron_fgao import MegatronFGAOAdaCodeAdapter, _FGAOEntry
        from scripts.run_megatron_fgao_bench import (
            _CpuSimBackendForFGAO,
            build_simulated_fgao_module,
        )

        fgao_mod = build_simulated_fgao_module(torch, use_cuda=False)
        adapter = MegatronFGAOAdaCodeAdapter(
            mode="adacode_strict",
            min_elements=1,
            pin_memory=False,
            prefetch_depth=6,
            codec_threads=1,
            staging_budget_bytes=1024 * 1024,
            max_inflight_h2d_fraction=0.35,
            fgao_module=fgao_mod,
            _backend=_CpuSimBackendForFGAO(torch),
        )
        with adapter:
            assert adapter.host_store is not None
            ev1 = types.SimpleNamespace(synced=False, query=lambda: False, synchronize=lambda: setattr(ev1, "synced", True))
            ev2 = types.SimpleNamespace(synced=False, query=lambda: False, synchronize=lambda: setattr(ev2, "synced", True))

            def make_h2d_entry(eid: int, raw_bytes: int, ev: Any) -> _FGAOEntry:
                h = adapter.host_store.staging_pool.acquire((raw_bytes // 2,), torch.bfloat16, raw_bytes)
                return _FGAOEntry(
                    entry_id=eid,
                    group_key=(0, 0, 0, 0, f"g{eid}"),
                    site_key=(0, 0, 0, 0, f"g{eid}#0"),
                    shape=(raw_bytes // 2,),
                    dtype=torch.bfloat16,
                    device=torch.device("cpu"),
                    numel=raw_bytes // 2,
                    raw_bytes=raw_bytes,
                    key_hash=eid,
                    route="compress",
                    lock=threading.Lock(),
                    encode_done=threading.Event(),
                    decode_done=threading.Event(),
                    state="consumed",
                    h2d_staging_handle=h,
                    h2d_end_event=ev,
                )

            # Single event group above 35% cap (400 KiB <= 70% hard cap) stays async.
            e1 = make_h2d_entry(1, 400 * 1024, ev1)
            with adapter._reap_lock:
                adapter._inflight_h2d.append(e1)
            self.assertEqual(adapter._pace_inflight_h2d(), 0)
            self.assertFalse(ev1.synced)
            self.assertEqual(adapter.stats()["h2d_pace_syncs"], 0)

            # Adding a second distinct event group pushes > 35% with 2 events -> syncs ev1 once.
            e2 = make_h2d_entry(2, 200 * 1024, ev2)
            with adapter._reap_lock:
                adapter._inflight_h2d.append(e2)
            self.assertEqual(adapter._pace_inflight_h2d(), 1)
            self.assertTrue(ev1.synced)
            self.assertFalse(ev2.synced)
            self.assertEqual(adapter.stats()["h2d_pace_syncs"], 1)
            with adapter._reap_lock:
                self.assertEqual(len(adapter._inflight_h2d), 1)
                self.assertIs(adapter._inflight_h2d[0], e2)

            # Drain remaining entry cleanly before context exit.
            ev2.query = lambda: True
            adapter._reap_completed_h2d(wait=True)

    def test_prefetch_in_progress_hit_and_speculative_yield_telemetry(self) -> None:
        torch = self._require_torch_and_runtime()
        from act_cpu_offload.offload.megatron_fgao import MegatronFGAOAdaCodeAdapter, _AdaCodeOffloadState
        from scripts.run_megatron_fgao_bench import (
            _CpuSimBackendForFGAO,
            build_simulated_fgao_module,
        )

        fgao_mod = build_simulated_fgao_module(torch, use_cuda=False)
        adapter = MegatronFGAOAdaCodeAdapter(
            mode="adacode_strict",
            min_elements=1,
            pin_memory=False,
            prefetch_depth=6,
            codec_threads=1,
            staging_budget_bytes=4 * 1024 * 1024,
            fgao_module=fgao_mod,
            _backend=_CpuSimBackendForFGAO(torch),
        )
        with adapter:
            mgr = fgao_mod.PipelineOffloadManager.get_instance()
            mgr.init_model_chunk_offload_handler(0, 1, None, 1, 0, 1.0)
            chunk = mgr._cached_chunks_forward[0]
            with mgr:
                chunk.on_group_start_forward("attn_norm")
                t = torch.randn(4, 256, dtype=torch.bfloat16)
                state = chunk.offload(t)
            chunk.on_group_commit_forward("attn_norm", [])

            proxy: _AdaCodeOffloadState = state[1]
            with adapter._lock:
                entry = adapter._entries_by_id[proxy.entry_id]
            entry.encode_done.wait(timeout=5.0)
            # Simulate an already-started speculative decode still finishing in background.
            with entry.lock:
                entry.decode_started = True
            threading.Timer(0.02, entry.decode_done.set).start()
            # Provide dummy decode_handle so _reload_state finishes cleanly.
            assert adapter.host_store is not None
            entry.decode_handle = adapter.host_store.staging_pool.acquire(t.shape, t.dtype, entry.raw_bytes)
            out = chunk.reload(state)
            self.assertEqual(tuple(out.shape), tuple(t.shape))
            adapter.end_step()
            st = adapter.stats()
            self.assertEqual(st["prefetch_requests"], 1)
            self.assertEqual(st["prefetch_hits"], 0)
            self.assertEqual(st["prefetch_in_progress_hits"], 1)
            self.assertEqual(st["prefetch_waits"], 1)
            self.assertAlmostEqual(st["prefetch_hit_rate"], 0.0)
            self.assertAlmostEqual(st["prefetch_effective_hit_rate"], 1.0)


class _null_ctx:
    def __enter__(self) -> "_null_ctx":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


if __name__ == "__main__":
    unittest.main()
