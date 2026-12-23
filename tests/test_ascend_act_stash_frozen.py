"""B1 frozen-module guard for MindSpeed-MM ActStash (CPU only, no NPU).

Runs the patched mindspeed_mm/fsdp/features/memory/act_stash.py from a
MindSpeed-MM tree given by ACT_STASH_MM_ROOT (default /tmp/tur3_b1/mm).
Skipped when that tree is absent.

CPU stand-in: ActStash only stashes npu/cuda tensors (_stashable). These tests
replace only that device check so CPU tensors are stashed; the cache is a
recording fake that counts put/pop and returns the stored tensor.
"""
import importlib
import os
import sys
import types
import unittest
from pathlib import Path

import torch
import torch.nn as nn

MM_ROOT = Path(os.environ.get("ACT_STASH_MM_ROOT", "/tmp/tur3_b1/mm"))
ACT_STASH = MM_ROOT / "mindspeed_mm/fsdp/features/memory/act_stash.py"


def _load_mm():
    for name, sub in [("mindspeed_mm", "mindspeed_mm"),
                      ("mindspeed_mm.fsdp", "mindspeed_mm/fsdp"),
                      ("mindspeed_mm.fsdp.features", "mindspeed_mm/fsdp/features"),
                      ("mindspeed_mm.fsdp.features.memory", "mindspeed_mm/fsdp/features/memory"),
                      ("mindspeed_mm.fsdp.utils", "mindspeed_mm/fsdp/utils"),
                      ("mindspeed_mm.fsdp.params", "mindspeed_mm/fsdp/params")]:
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(MM_ROOT / sub)]
            m.__package__ = name
            sys.modules[name] = m
    a = importlib.import_module("mindspeed_mm.fsdp.features.memory.act_stash")
    r = importlib.import_module("mindspeed_mm.fsdp.features.memory.recompute")
    return a, r


class RecordingCache:
    def __init__(self):
        self.puts = 0
        self.pops = 0
        self.live = {}
        self.put_requires_grad = []

    def put(self, t, quantizer=None):
        self.puts += 1
        h = ("h", self.puts)
        self.live[h] = t
        self.put_requires_grad.append(bool(t.requires_grad))
        return h

    def pop(self, h):
        self.pops += 1
        return self.live.pop(h)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(8, 8)
        self.act = nn.GELU()
        self.l2 = nn.Linear(8, 8)

    def forward(self, x, mask=None):
        y = self.l2(self.act(self.l1(x)))
        return y if mask is None else y * mask


class NoParamScale(nn.Module):
    def forward(self, x):
        return x * 2.0 + x.sin()


@unittest.skipUnless(ACT_STASH.is_file(), f"MindSpeed-MM tree not found at {MM_ROOT}")
class TestActStashFrozenGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.A, cls.R = _load_mm()
        cls._orig_stashable = staticmethod(cls.A._stashable)
        cls.A._stashable = lambda t: (
            t.layout == torch.strided
            and t.untyped_storage().size() > 0
            and not isinstance(t, nn.Parameter)
            and not isinstance(t._base, nn.Parameter)
        )

    @classmethod
    def tearDownClass(cls):
        cls.A._stashable = cls._orig_stashable

    def setUp(self):
        os.environ.pop("ACT_STASH_SKIP_FROZEN_MODULES", None)

    def tearDown(self):
        os.environ.pop("ACT_STASH_SKIP_FROZEN_MODULES", None)

    def _build(self, frozen=False, partial=False, ckpt=False, flatten=False, module_cls=Block):
        torch.manual_seed(0)
        mod = module_cls()
        if frozen:
            for p in mod.parameters():
                p.requires_grad_(False)
        if partial:
            mod.l1.weight.requires_grad_(False)
        if ckpt:
            mod.forward = self.R.recompute_wrapper(mod.forward, False, flatten_inputs=flatten)
        cache = RecordingCache()
        self.A.apply_act_stash_modules(nn.Sequential(mod), ["0"], cache)
        return mod, nn.Linear(8, 2), cache

    def _step(self, mod, head, x, mask=None):
        out = mod(x, mask=mask) if mask is not None else mod(x)
        return head(out).sum()

    # --- frozen module no longer puts -------------------------------------
    def test_frozen_module_checkpoint_boundary_no_longer_puts(self):
        mod, head, cache = self._build(frozen=True, ckpt=True)
        loss = self._step(mod, head, torch.randn(4, 8))
        self.assertEqual(cache.puts, 0)
        loss.backward()
        self.assertEqual(cache.pops, 0)
        self.assertEqual(len(cache.live), 0)

    def test_frozen_module_guard_matches_baseline_outputs_and_grads(self):
        results = {}
        for flag in ("0", "1"):
            os.environ["ACT_STASH_SKIP_FROZEN_MODULES"] = flag
            torch.manual_seed(1)
            vis, _, vcache = self._build(frozen=True, ckpt=True)
            lm, head, lcache = self._build(frozen=False, ckpt=True)
            x = torch.randn(4, 8)
            out = lm(vis(x))
            loss = head(out).sum()
            loss.backward()
            results[flag] = (out.detach().clone(), head.weight.grad.clone(), lm.l1.weight.grad.clone(),
                             vcache.puts, vcache.pops, lcache.puts, lcache.pops)
        off, on = results["0"], results["1"]
        self.assertTrue(torch.equal(off[0], on[0]))
        self.assertTrue(torch.equal(off[1], on[1]))
        self.assertTrue(torch.equal(off[2], on[2]))
        # baseline: frozen visual block puts its boundary input and never pops it
        self.assertEqual((off[3], off[4]), (1, 0))
        self.assertEqual((on[3], on[4]), (0, 0))
        # trainable block unchanged
        self.assertEqual((off[5], off[6]), (on[5], on[6]))
        self.assertGreater(on[5], 0)

    def test_switch_off_restores_previous_put(self):
        os.environ["ACT_STASH_SKIP_FROZEN_MODULES"] = "0"
        mod, head, cache = self._build(frozen=True, ckpt=True)
        self._step(mod, head, torch.randn(4, 8)).backward()
        self.assertEqual((cache.puts, cache.pops), (1, 0))

    # --- trainable layers still put and pop on backward -------------------
    def test_trainable_layer_puts_and_pops(self):
        for ckpt in (False, True):
            for in_rg in (False, True):
                with self.subTest(ckpt=ckpt, in_rg=in_rg):
                    mod, head, cache = self._build(frozen=False, ckpt=ckpt)
                    loss = self._step(mod, head, torch.randn(4, 8, requires_grad=in_rg))
                    self.assertGreater(cache.puts, 0)
                    loss.backward()
                    self.assertEqual(cache.pops, cache.puts)
                    self.assertEqual(len(cache.live), 0)
                    self.assertIsNotNone(mod.l1.weight.grad)

    def test_partially_frozen_module_still_puts_and_pops(self):
        for ckpt in (False, True):
            with self.subTest(ckpt=ckpt):
                mod, head, cache = self._build(partial=True, ckpt=ckpt)
                loss = self._step(mod, head, torch.randn(4, 8))
                self.assertGreater(cache.puts, 0)
                loss.backward()
                self.assertEqual(cache.pops, cache.puts)

    # --- checkpoint boundary requires_grad=False, module not fully frozen --
    def test_checkpoint_boundary_norg_tensor_in_trainable_module_is_put_and_popped(self):
        for flatten in (False, True):
            with self.subTest(flatten=flatten):
                mod, head, cache = self._build(frozen=False, ckpt=True, flatten=flatten)
                x = torch.randn(4, 8)
                self.assertFalse(x.requires_grad)
                loss = self._step(mod, head, x)
                self.assertGreaterEqual(cache.puts, 1)
                self.assertIn(False, cache.put_requires_grad)
                loss.backward()
                self.assertEqual(cache.pops, cache.puts)

    def test_checkpoint_boundary_norg_tensor_in_partially_frozen_module_is_put_and_popped(self):
        mod, head, cache = self._build(partial=True, ckpt=True)
        loss = self._step(mod, head, torch.randn(4, 8))
        self.assertEqual(cache.puts, 1)
        self.assertEqual(cache.put_requires_grad, [False])
        loss.backward()
        self.assertEqual(cache.pops, 1)

    def test_norg_saved_tensors_in_trainable_module_without_checkpoint_still_put(self):
        mod, head, cache = self._build(frozen=False, ckpt=False)
        loss = self._step(mod, head, torch.randn(4, 8), mask=torch.ones(4, 8))
        self.assertIn(False, cache.put_requires_grad)
        n = cache.puts
        loss.backward()
        self.assertEqual(cache.pops, n)

    # --- fully frozen module whose inputs need grad: backward unpacks ------
    def test_frozen_module_with_grad_requiring_input_still_puts_and_pops(self):
        for ckpt in (False, True):
            with self.subTest(ckpt=ckpt):
                mod, head, cache = self._build(frozen=True, ckpt=ckpt)
                x = torch.randn(4, 8, requires_grad=True)
                loss = self._step(mod, head, x)
                self.assertGreater(cache.puts, 0)
                loss.backward()
                self.assertEqual(cache.pops, cache.puts)
                self.assertIsNotNone(x.grad)

    def test_frozen_module_with_grad_requiring_kwarg_still_puts_and_pops(self):
        for flatten in (False, True):
            with self.subTest(flatten=flatten):
                mod, head, cache = self._build(frozen=True, ckpt=True, flatten=flatten)
                mask = torch.rand(4, 8, requires_grad=True)
                loss = self._step(mod, head, torch.randn(4, 8), mask=mask)
                self.assertGreater(cache.puts, 0)
                loss.backward()
                self.assertEqual(cache.pops, cache.puts)

    def test_frozen_module_feeding_trainable_module_through_grad_input(self):
        # frozen block sits after a trainable producer: its input requires grad,
        # so its saved tensors are needed for the producer's backward.
        producer = nn.Linear(8, 8)
        mod, head, cache = self._build(frozen=True, ckpt=False)
        loss = head(mod(producer(torch.randn(4, 8)))).sum()
        self.assertGreater(cache.puts, 0)
        loss.backward()
        self.assertEqual(cache.pops, cache.puts)
        self.assertIsNotNone(producer.weight.grad)

    def test_module_without_parameters_is_not_treated_as_frozen(self):
        mod, head, cache = self._build(module_cls=NoParamScale)
        loss = self._step(mod, head, torch.randn(4, 8, requires_grad=True))
        self.assertGreater(cache.puts, 0)
        loss.backward()
        self.assertEqual(cache.pops, cache.puts)


if __name__ == "__main__":
    unittest.main()
