"""Unit tests for the real training activation profiler (weight exclusion, dedup, policies, drift)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


@unittest.skipUnless(
    HAS_TORCH and HAS_NUMPY and HAS_TRANSFORMERS,
    "PyTorch, NumPy, and transformers are required for training profiler tests",
)
class TestTrainingProfiler(unittest.TestCase):
    def test_saved_tensors_weight_exclusion_dedup_and_offload(self) -> None:
        from run_training_activation_adacode import (
            SavedTensorOffloadProfiler,
            classify_module_path,
            compute_multistep_drift,
        )

        class TinyBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.input_layernorm = nn.LayerNorm(32)
                self.q_proj = nn.Linear(32, 32, bias=False)
                self.k_proj = nn.Linear(32, 32, bias=False)
                self.v_proj = nn.Linear(32, 32, bias=False)
                self.fc1 = nn.Linear(32, 64, bias=False)
                self.act_fn = nn.ReLU()
                self.fc2 = nn.Linear(64, 32, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.input_layernorm(x)
                # Shared input h saved logically 3 times by q/k/v_proj -> deduplicated!
                attn = self.q_proj(h) + self.k_proj(h) + self.v_proj(h)
                m = self.fc2(self.act_fn(self.fc1(attn)))
                return x + m

        torch.manual_seed(0)
        model = TinyBlock().to(dtype=torch.bfloat16)
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        profiler = SavedTensorOffloadProfiler(model, arch="opt", sample_cap=4096, offload_to_cpu=False)
        profiler.install_stack_hooks()
        try:
            for step in range(3):
                opt.zero_grad(set_to_none=True)
                x = torch.randn(2, 16, 32, dtype=torch.bfloat16)
                profiler.begin_step(step)
                with profiler:
                    y = model(x)
                    loss = y.float().pow(2).mean()
                    loss.backward()
                opt.step()
                profiler.end_step()
        finally:
            profiler.remove_stack_hooks()

        # Weights must be skipped rather than treated as activation offload traffic.
        self.assertGreater(profiler.skipped_param_bytes, 0)
        # q_proj/k_proj/v_proj share input h, and ReLU output is shared with fc2 input -> logical > unique.
        self.assertGreater(profiler.logical_saved_bytes, profiler.unique_activation_bytes)
        self.assertIn("attn_qkv_proj", profiler.cat_unique_bytes_all_dtypes)
        # ReluBackward0 saves ReLU output before fc2 (mlp_down) saves the same storage.
        self.assertIn("mlp_act_fn", profiler.cat_unique_bytes_all_dtypes)
        self.assertIn("mlp_down", profiler.cat_logical_bytes_all_dtypes)

        # Verify module path categorization.
        self.assertEqual(classify_module_path("model.layers.3.self_attn.q_proj", "Linear", "qwen3"), (3, "attn_qkv_proj"))
        self.assertEqual(
            classify_module_path("model.layers.5.block_sparse_moe.experts", "GraniteMoeExperts", "granite_moe"),
            (5, "moe_experts"),
        )
        self.assertEqual(
            classify_module_path("backbone.layers.2.mixer.conv1d", "Conv1d", "mamba"),
            (2, "ssm_conv1d"),
        )

        # Verify drift calculation runs cleanly and preserves exact bit-level round-trip.
        weights = {k: agg.total_bytes for k, agg in profiler.cat_aggs.items()}
        drift = compute_multistep_drift(profiler, steps=3, cat_weights=weights)
        self.assertEqual(len(drift["steps"]), 3)
        self.assertAlmostEqual(drift["steps"][0]["mean_kl_vs_step0_bits"], 0.0, places=9)

    def test_multi_layer_no_false_address_reuse_dedup(self) -> None:
        from run_training_activation_adacode import SavedTensorOffloadProfiler

        class TwoLayerNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([nn.Linear(64, 64, bias=False) for _ in range(4)])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.layers:
                    x = torch.relu(layer(x))
                return x

        model = TwoLayerNet().to(dtype=torch.bfloat16)
        profiler = SavedTensorOffloadProfiler(model, arch="opt", sample_cap=4096, offload_to_cpu=False)
        profiler.install_stack_hooks()
        try:
            x = torch.randn(2, 16, 64, dtype=torch.bfloat16)
            profiler.begin_step(0)
            with profiler:
                y = model(x)
                y.float().sum().backward()
            profiler.end_step()
        finally:
            profiler.remove_stack_hooks()

        # 4 Linear inputs + 4 ReLU outputs = 8 distinct tensors of shape (2, 16, 64) = 8 * 4096 bytes.
        # Notice ReLU outputs are shared by ReLU and the NEXT Linear, so unique == 5 * 4096 = 20480 bytes!
        self.assertEqual(profiler.unique_activation_bytes, 5 * 2 * 16 * 64 * 2)
        self.assertGreater(profiler.logical_saved_bytes, profiler.unique_activation_bytes)


if __name__ == "__main__":
    unittest.main()
