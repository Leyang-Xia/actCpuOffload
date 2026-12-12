#!/usr/bin/env python3
"""Real full-parameter BF16 GPU training profiler & multi-codec AdaCode evaluator.

Captures both:
  1. Architecture-aligned forward module activations (comparable to Qwen3-0.6B baseline).
  2. Real PyTorch autograd `saved_tensors_hooks` with weight exclusion,
     storage deduplication, actual CUDA->CPU->CUDA activation offloading,
     multi-codec evaluation (AdaCode variants, ExpHuffman, BitPlane),
     framework offload-policy simulation, and multi-step distribution drift.
"""

from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass, field
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
import weakref

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForCausalLM,
    AutoModelForImageClassification,
    AutoTokenizer,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from act_cpu_offload.analysis.entropy import (
    best_contiguous_range,
    kl_divergence,
    shannon_entropy,
)
from act_cpu_offload.codecs.adacode import AdaCodeCodec, AdaCodeOnlineAdjuster
from act_cpu_offload.codecs.base import verify_roundtrip
from act_cpu_offload.codecs.bitplane import BitPlaneCodec
from act_cpu_offload.codecs.huffman_exp import HuffmanExpCodec


TRAINING_CORPUS = [
    (
        "Activation offloading shifts intermediate forward tensors from GPU HBM to host CPU DRAM "
        "using torch.autograd.graph.saved_tensors_hooks. Because matrix multiplications save input "
        "activations to compute weight gradients during backpropagation, linear projection inputs and "
        "gated MLP intermediates dominate activation memory in long-context Transformer training."
    ),
    (
        "In Megatron-Core fine-grained activation offloading, specific submodules such as core_attn, "
        "attn_proj, expert_fc1, and moe_act can be asynchronously transferred over PCIe or NVLink-C2C "
        "while lightweight normalizations and elementwise SiLU or GELU kernels are recomputed."
    ),
    (
        "AdaCode splits each 16-bit BFloat16 number into a 1-byte sign-plus-mantissa stream and an "
        "8-bit exponent field. A contiguous exponent window of width 2^k - 1 is mapped to k-bit "
        "short codes while code zero flags out-of-window outliers written to an exception stream."
    ),
    (
        "def streaming_histogram(values, num_bins=256):\n"
        "    counts = [0] * num_bins\n"
        "    for item in values:\n"
        "        bucket = (int(item) >> 7) & 0xFF\n"
        "        counts[bucket] += 1\n"
        "    total = sum(counts)\n"
        "    return [c / total for c in counts] if total else counts\n"
    ),
    (
        "Let x in R^{B x S x H} denote the residual stream entering a pre-norm decoder block. "
        "Applying RMSNorm scales each token vector by the reciprocal root-mean-square across the "
        "hidden dimension before projecting queries, keys, and values for rotary position encoding."
    ),
    (
        "When ReLU activations follow a dense feed-forward expansion, exact zeros often account for "
        "fifty to ninety percent of elements. Their exponent bin e=0 sits over one hundred steps away "
        "from normal magnitudes around e=124..128, breaking naive Top-K contiguous window selection."
    ),
    (
        "Sparse Mixture-of-Experts routing dispatches each token to top-k experts out of E candidates. "
        "Grouped linear projections and SiLU gating produce heterogeneous exponent tails across "
        "active experts, requiring per-operator codebooks and raw fallback safeguards."
    ),
    (
        "Selective state space models such as Mamba replace quadratic self-attention with depthwise "
        "causal 1D convolutions and input-dependent selective scans over recurrent latent states. "
        "Residual streams often remain in FP32 while mixer projections compute in BFloat16."
    ),
    (
        "Pipeline parallelism under 1F1B and interleaved schedules holds up to p in-flight microbatches "
        "on early stages. Offloading prefix layers or checkpoint boundaries balances stage memory "
        "without starving backward execution because layers are consumed in strict LIFO order."
    ),
    (
        "大模型训练中，CPU 侧软件压缩会带来 (4 + 2/r)D 的主机内存流量放大，其中 r 为无损压缩比。"
        "因此必须结合生命周期感知调度、Decode 优先于 Encode 的抢占策略以及动态 Raw Fallback，"
        "确保在节省服务器 DRAM 容量的同时避免触发反向预取超时。"
    ),
    (
        "FlashAttention-2 avoids materializing the quadratic N x N attention probability matrix in HBM "
        "by recomputing scaled dot-product tiles inside on-chip SRAM during backward, saving only Q, K, "
        "V, O, and the log-sum-exp vector LSE across sequence length."
    ),
    (
        "For symmetric continuous distributions X, the BFloat16 exponent bucket probability satisfies "
        "P(E=e) approx 2*(F(2^(e-126)) - F(2^(e-127))). Scaling X by two shifts the exponent histogram "
        "right by one bin without altering its concentration shape or Shannon entropy."
    ),
    (
        "class LifoArenaAllocator:\n"
        "    def __init__(self, capacity_bytes: int):\n"
        "        self.capacity = capacity_bytes\n"
        "        self.stack = []\n"
        "        self.used = 0\n"
        "    def push(self, nbytes: int) -> int:\n"
        "        if self.used + nbytes > self.capacity:\n"
        "            raise MemoryError('arena overflow')\n"
        "        off = self.used\n"
        "        self.used += nbytes\n"
        "        self.stack.append((off, nbytes))\n"
        "        return off\n"
    ),
    (
        "Proof sketch: Suppose two linear projections q_proj and k_proj consume the exact same normalized "
        "tensor X. PyTorch autograd registers two saved-tensor references pointing to identical storage "
        "(data_ptr, offset, numel), so deduplicating by underlying storage cuts D2H traffic."
    ),
    (
        "During multi-step SGD or AdamW optimization, parameter updates gradually shift activation scales "
        "and outlier frequencies. Periodic histogram recalibration coupled with spike-triggered updates "
        "prevents stale priors from inflating exception streams across training steps."
    ),
    (
        "Hardware memory controllers and DMA offload engines require self-describing block headers with "
        "codebook_version, base_exp, nbits, and block_base prefix sums so parallel worker threads can "
        "decode independent 1024-element blocks without global synchronization."
    ),
]


def first_tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            t = first_tensor(item)
            if t is not None:
                return t
    return None


def tensor_to_bf16_u16_cpu(value: torch.Tensor) -> tuple[np.ndarray, tuple[int, ...]]:
    tensor = value.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    bits = tensor.view(torch.uint16).numpy().astype(np.uint16, copy=False)
    return bits, tuple(int(x) for x in tensor.shape)


_DTYPE_EXT = {
    "bfloat16": "bf16",
    "float32": "f32",
    "float16": "f16",
    "float64": "f64",
    "bool": "bool",
    "int8": "i8",
    "uint8": "u8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "uint16": "u16",
    "uint32": "u32",
    "uint64": "u64",
}


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._+-]+", "_", name.strip())
    return cleaned or "unknown"


def model_dump_dirname(model_id: str) -> str:
    return _safe_name(model_id.split("/")[-1])


def _export_tensor(tensor: torch.Tensor) -> tuple[np.ndarray, str, str]:
    """Copy one activation to a little-endian numpy array plus a storage tag."""
    dtype = str(tensor.dtype).replace("torch.", "")
    cpu = tensor.detach()
    if cpu.device.type != "cpu":
        cpu = cpu.to("cpu")
    cpu = cpu.contiguous()
    if cpu.dtype == torch.bfloat16:
        return cpu.view(torch.uint16).numpy(), dtype, "uint16_le_bitpattern"
    return cpu.numpy(), dtype, "native_le"


class ActivationDumper:
    """Stream unique activations to per-operator files under one model directory."""

    def __init__(self, root: Path, *, model_id: str, arch: str) -> None:
        self.root = root
        self.model_id = model_id
        self.arch = arch
        self.root.mkdir(parents=True, exist_ok=True)
        self.nbytes = 0
        self._handles: dict[str, Any] = {}
        self._indexes: dict[str, Any] = {}
        self._meta: dict[str, dict[str, Any]] = {}
        self._closed = False

    def append_forward_bf16(
        self,
        operator: str,
        layer: int,
        bits: np.ndarray,
        shape: tuple[int, ...],
        step: int,
    ) -> None:
        self._append(
            split="forward",
            operator=operator,
            layer=layer,
            step=step,
            array=np.asarray(bits, dtype=np.uint16),
            dtype="bfloat16",
            storage="uint16_le_bitpattern",
            shape=shape,
        )

    def append_saved(self, operator: str, tensor: torch.Tensor, step: int) -> None:
        if tensor.numel() == 0:
            return
        array, dtype, storage = _export_tensor(tensor)
        self._append(
            split="saved",
            operator=operator,
            layer=None,
            step=step,
            array=array,
            dtype=dtype,
            storage=storage,
            shape=tuple(int(x) for x in tensor.shape),
        )

    def _append(
        self,
        *,
        split: str,
        operator: str,
        layer: int | None,
        step: int,
        array: np.ndarray,
        dtype: str,
        storage: str,
        shape: tuple[int, ...],
    ) -> None:
        if array.size == 0:
            return
        ext = _DTYPE_EXT.get(dtype, _safe_name(dtype))
        op = _safe_name(operator)
        if split == "forward":
            rel = f"forward/{op}/layer_{int(layer):02d}.{ext}"
        else:
            rel = f"saved/{op}.{ext}"
        handle, index, meta = self._open(rel, split, op, layer, dtype, storage)
        raw = np.ascontiguousarray(array).tobytes()
        offset = meta["nbytes"]
        handle.write(raw)
        meta["hasher"].update(raw)
        meta["nbytes"] = offset + len(raw)
        meta["tensors"] += 1
        self.nbytes += len(raw)
        index.write(json.dumps({
            "step": int(step),
            "layer": None if layer is None else int(layer),
            "operator": op,
            "split": split,
            "dtype": dtype,
            "storage": storage,
            "shape": [int(x) for x in shape],
            "offset": int(offset),
            "nbytes": len(raw),
        }, ensure_ascii=False) + "\n")

    def _open(
        self,
        rel: str,
        split: str,
        operator: str,
        layer: int | None,
        dtype: str,
        storage: str,
    ) -> tuple[Any, Any, dict[str, Any]]:
        handle = self._handles.get(rel)
        if handle is not None:
            return handle, self._indexes[rel], self._meta[rel]
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("wb", buffering=8 * 1024 * 1024)
        index = Path(str(path) + ".index.jsonl").open("w", encoding="utf-8")
        meta = {
            "path": rel,
            "split": split,
            "operator": operator,
            "layer": layer,
            "dtype": dtype,
            "storage": storage,
            "nbytes": 0,
            "tensors": 0,
            "hasher": hashlib.sha256(),
        }
        self._handles[rel] = handle
        self._indexes[rel] = index
        self._meta[rel] = meta
        return handle, index, meta

    def finish(self, extra: dict[str, Any]) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("ActivationDumper.finish() called twice")
        self._closed = True
        for handle in self._handles.values():
            handle.close()
        for index in self._indexes.values():
            index.close()
        files = []
        for meta in self._meta.values():
            files.append({
                "path": meta["path"],
                "index": meta["path"] + ".index.jsonl",
                "split": meta["split"],
                "operator": meta["operator"],
                "layer": meta["layer"],
                "dtype": meta["dtype"],
                "storage": meta["storage"],
                "nbytes": meta["nbytes"],
                "tensors": meta["tensors"],
                "sha256": meta["hasher"].hexdigest(),
            })
        files.sort(key=lambda item: item["path"])
        manifest = {
            "model_id": self.model_id,
            "arch": self.arch,
            **extra,
            "format": {
                "bfloat16": "raw little-endian uint16 bit patterns, one concatenated stream per file",
                "other_dtypes": "raw little-endian values in the recorded dtype",
                "index": "JSONL, one record per tensor, byte offset into the sibling data file",
                "forward": "module outputs cast to BF16, captured on the same steps as the report",
                "saved": "unique autograd saved tensors after weight exclusion and storage dedup, original dtype",
            },
            "nbytes": self.nbytes,
            "files": files,
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        self._handles.clear()
        self._indexes.clear()
        return manifest


def _reservoir_merge(existing: np.ndarray, incoming: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    """Keep a bounded representative uint16 sample up to `cap` elements."""
    if cap <= 0 or incoming.size == 0:
        return existing
    if existing.size == 0 and incoming.size <= cap:
        return incoming.copy()
    if existing.size < cap:
        take = min(cap - existing.size, incoming.size)
        if incoming.size > take:
            idx = np.linspace(0, incoming.size - 1, num=take, dtype=np.int64)
            picked = incoming[idx]
        else:
            picked = incoming
        return np.concatenate((existing, picked))
    # Replace a small fraction deterministically via strided sub-sampling to include later calls/steps.
    replace_n = min(max(64, cap // 16), incoming.size, cap)
    dst_idx = rng.integers(0, cap, size=replace_n)
    src_idx = np.linspace(0, incoming.size - 1, num=replace_n, dtype=np.int64)
    out = existing.copy()
    out[dst_idx] = incoming[src_idx]
    return out


@dataclass
class Aggregate:
    """Streaming BF16 statistics for one (layer, operator) or saved-tensor category."""

    sample_cap: int
    seed: int = 2026
    sample: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.uint16))
    n_values: int = 0
    total_bytes: int = 0
    sum_value: float = 0.0
    sum_square: float = 0.0
    sum_abs: float = 0.0
    max_abs: float = 0.0
    zero_count: int = 0
    exponent_hist: np.ndarray = field(default_factory=lambda: np.zeros(256, dtype=np.int64))
    local_cos_sum: float = 0.0
    local_cos_count: int = 0
    local_delta_sum: float = 0.0
    local_delta_count: int = 0
    calls: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def update(self, bits: np.ndarray, shape: tuple[int, ...], *, compute_local_sim: bool = True) -> None:
        flat_bits = np.asarray(bits, dtype=np.uint16).reshape(-1)
        if flat_bits.size == 0:
            return
        self.calls += 1
        self.n_values += int(flat_bits.size)
        self.total_bytes += int(flat_bits.size) * 2
        values = (flat_bits.astype(np.uint32) << 16).view(np.float32)
        finite_mask = np.isfinite(values)
        if np.any(finite_mask):
            fvals = values[finite_mask]
            self.sum_value += float(fvals.sum(dtype=np.float64))
            self.sum_square += float(np.square(fvals, dtype=np.float64).sum(dtype=np.float64))
            abs_vals = np.abs(fvals)
            self.sum_abs += float(abs_vals.sum(dtype=np.float64))
            self.max_abs = max(self.max_abs, float(abs_vals.max()))
        self.zero_count += int(((flat_bits & 0x7FFF) == 0).sum())
        self.exponent_hist += np.bincount((flat_bits >> 7) & 0xFF, minlength=256)

        if compute_local_sim and len(shape) >= 2:
            # Handle 2D (tokens, dim) or >=3D (batch, seq, ...) uniformly.
            if len(shape) == 2 and shape[0] > 1:
                rows = values.reshape(1, shape[0], shape[1])
            elif len(shape) >= 3 and shape[1] > 1:
                rows = values.reshape(shape[0], shape[1], -1)
            else:
                rows = None
            if rows is not None and rows.shape[1] > 1:
                left = rows[:, :-1, :].reshape(-1, rows.shape[-1]).astype(np.float32)
                right = rows[:, 1:, :].reshape(-1, rows.shape[-1]).astype(np.float32)
                left_norm = np.linalg.norm(left, axis=1)
                right_norm = np.linalg.norm(right, axis=1)
                valid = (left_norm > 1e-12) & (right_norm > 1e-12) & np.isfinite(left_norm) & np.isfinite(right_norm)
                if np.any(valid):
                    cosine = np.sum(left[valid] * right[valid], axis=1) / (left_norm[valid] * right_norm[valid])
                    self.local_cos_sum += float(cosine.sum(dtype=np.float64))
                    self.local_cos_count += int(cosine.size)
                delta_ok = np.isfinite(left_norm) & np.isfinite(right_norm)
                if np.any(delta_ok):
                    delta = np.linalg.norm(right[delta_ok] - left[delta_ok], axis=1) / np.maximum(
                        left_norm[delta_ok], 1e-12
                    )
                    self.local_delta_sum += float(delta.sum(dtype=np.float64))
                    self.local_delta_count += int(delta.size)

        self.sample = _reservoir_merge(self.sample, flat_bits, self.sample_cap, self._rng)

    def summary(self) -> dict[str, Any]:
        if self.n_values == 0:
            return {"n_values": 0, "sample_n": 0, "total_bytes": 0}
        total = float(self.n_values)
        hist = self.exponent_hist.tolist()
        entropy = shannon_entropy(hist)
        base7, cov7 = best_contiguous_range(hist, width=7)
        base15, cov15 = best_contiguous_range(hist, width=15)
        mean = self.sum_value / total
        variance = max(0.0, self.sum_square / total - mean * mean)
        return {
            "n_values": self.n_values,
            "total_bytes": self.total_bytes,
            "sample_n": int(self.sample.size),
            "calls": self.calls,
            "mean": mean,
            "std": variance**0.5,
            "mean_abs": self.sum_abs / total,
            "max_abs": self.max_abs,
            "zero_ratio": self.zero_count / total,
            "exp_entropy_bits": entropy,
            "exp_effective_bins": 2.0**entropy,
            "ideal_entropy_cr": 16.0 / (8.0 + entropy) if (8.0 + entropy) > 0 else 2.0,
            "range7_base": int(base7),
            "range7_coverage": cov7,
            "range15_base": int(base15),
            "range15_coverage": cov15,
            "adjacent_cosine_mean": self.local_cos_sum / self.local_cos_count if self.local_cos_count else None,
            "adjacent_delta_mean": self.local_delta_sum / self.local_delta_count if self.local_delta_count else None,
            "exponent_hist": hist,
        }


def evaluate_adacode(bits: np.ndarray) -> dict[str, Any]:
    values = array("H", bits.astype(np.uint16, copy=False).tolist())
    raw_bytes = int(values.itemsize * len(values))
    result: dict[str, Any] = {"raw_bytes": raw_bytes}
    for selector in ("adacode_topk", "contiguous_opt", "zero_aware"):
        codec = AdaCodeCodec(selector=selector)
        ok, block = verify_roundtrip(codec, values)
        if not ok:
            raise RuntimeError(f"Bit-exact roundtrip FAILED for selector={selector} on len={len(values)}")
        result[selector] = {
            "bit_exact": bool(ok),
            "compressed_bytes": len(block.payload),
            "compressed_over_raw": len(block.payload) / max(1, raw_bytes),
            "compression_ratio": block.compression_ratio,
            "raw_fallback": block.raw_fallback,
            "nbits": block.metadata.get("nbits"),
            "base_exp": block.metadata.get("base_exp"),
            "outlier_ratio": block.metadata.get("outlier_ratio", 0.0),
            "zero_aware": block.metadata.get("zero_aware", False),
        }
    return result


def evaluate_all_codecs(bits: np.ndarray, max_elements: int = 16384) -> dict[str, Any]:
    """Compare AdaCode (3 selectors), HuffmanExpCodec, and BitPlaneCodec with strict bit-exact verification."""
    if bits.size > max_elements:
        idx = np.linspace(0, bits.size - 1, num=max_elements, dtype=np.int64)
        sub = bits[idx]
    else:
        sub = bits
    values = array("H", sub.astype(np.uint16, copy=False).tolist())
    raw_bytes = len(values) * 2
    out: dict[str, Any] = {"sample_n": len(values), "raw_bytes": raw_bytes}
    codecs: list[tuple[str, Any]] = [
        ("adacode_topk", AdaCodeCodec(selector="adacode_topk")),
        ("contiguous_opt", AdaCodeCodec(selector="contiguous_opt")),
        ("zero_aware", AdaCodeCodec(selector="zero_aware")),
        ("huffman_exp", HuffmanExpCodec()),
        ("bitplane", BitPlaneCodec(chunk_size=64)),
    ]
    for cname, codec in codecs:
        ok, blk = verify_roundtrip(codec, values)
        if not ok:
            raise RuntimeError(f"Multi-codec bit-exact verification FAILED for {cname}")
        out[cname] = {
            "bit_exact": bool(ok),
            "compressed_bytes": len(blk.payload),
            "compression_ratio": blk.compression_ratio,
            "compressed_over_raw": len(blk.payload) / max(1, raw_bytes),
            "raw_fallback": blk.raw_fallback,
            "metadata": blk.metadata,
        }
    return out


def classify_module_path(mod_path: str, mod_class: str, arch: str) -> tuple[int | None, str]:
    """Map an active PyTorch module path + class to (layer_idx, canonical_op_category)."""
    layer_idx: int | None = None
    parts = mod_path.split(".")
    for i, part in enumerate(parts):
        if part in ("layers", "layer") and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer_idx = int(parts[i + 1])
            break

    leaf = parts[-1] if parts else ""
    cls_l = mod_class.lower()

    if mod_path == "":
        return None, "loss_logits"

    if any(k in mod_path for k in ("embed_tokens", "embed_positions", "lm_head", "embeddings", "classifier")):
        return layer_idx, "embed_lm_head"

    if leaf in ("input_layernorm", "post_attention_layernorm", "self_attn_layer_norm", "final_layer_norm", "norm", "layernorm_before", "layernorm_after", "norm_f", "ln_f", "layernorm") or "rmsnorm" in cls_l or "layernorm" in cls_l:
        return layer_idx, "norm"

    if arch == "mamba" and ("mixer" in mod_path or "mamba" in cls_l):
        if leaf == "in_proj":
            return layer_idx, "ssm_in_proj"
        if leaf in ("conv1d", "act"):
            return layer_idx, "ssm_conv1d"
        if leaf in ("x_proj", "dt_proj", "out_proj"):
            return layer_idx, "ssm_scan_proj"
        return layer_idx, "ssm_scan_proj"

    if "block_sparse_moe" in mod_path or "moe" in cls_l:
        if leaf == "router":
            return layer_idx, "moe_router"
        if leaf == "act_fn":
            return layer_idx, "mlp_act_fn"
        return layer_idx, "moe_experts"

    if leaf in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "query", "key", "value"):
        return layer_idx, "attn_qkv_proj"
    if leaf in ("o_proj", "out_proj") or ("attention.output.dense" in mod_path):
        return layer_idx, "attn_out_proj"
    if leaf in ("self_attn", "attention") or "attention" in leaf:
        return layer_idx, "attn_core"

    if leaf in ("gate_proj", "up_proj", "fc1") or ("intermediate.dense" in mod_path):
        return layer_idx, "mlp_gate_up"
    if leaf in ("act_fn", "activation_fn", "intermediate_act_fn"):
        return layer_idx, "mlp_act_fn"
    if leaf == "mlp":
        return layer_idx, "mlp_gate_mul"
    if leaf in ("down_proj", "fc2") or ("output.dense" in mod_path and "attention" not in mod_path):
        return layer_idx, "mlp_down"

    return layer_idx, "layer_residual_other"


def collect_param_storage_ptrs(model: torch.nn.Module) -> set[int]:
    """Collect underlying storage data_ptrs of all parameters and buffers to exclude them as weights."""
    ptrs: set[int] = set()
    for p in model.parameters():
        ptrs.add(int(p.untyped_storage().data_ptr()))
    for b in model.buffers():
        ptrs.add(int(b.untyped_storage().data_ptr()))
    return ptrs


class SavedTensorOffloadProfiler:
    """Real `saved_tensors_hooks` CPU offloader + per-operator storage-deduplicated profiler."""

    def __init__(
        self,
        model: torch.nn.Module,
        arch: str,
        *,
        sample_cap: int = 32768,
        offload_to_cpu: bool = True,
        dumper: ActivationDumper | None = None,
    ) -> None:
        self.model = model
        self.arch = arch
        self.sample_cap = sample_cap
        self.offload_to_cpu = offload_to_cpu
        self.dumper = dumper

        self.param_ptrs: set[int] = set()
        self.module_stack: list[tuple[str, str]] = []
        self._stack_handles: list[Any] = []
        self._hook_ctx: Any = None

        self.current_step: int = 0
        self._next_storage_uid: int = 1
        self._live_storages: dict[int, tuple[int, weakref.ref[Any], weakref.finalize]] = {}
        self.seen_slice_keys: set[tuple[int, int, int, int]] = set()
        self.seen_storage_uids: set[int] = set()

        # Global step-aggregated counters
        self.logical_saved_count = 0
        self.logical_saved_bytes = 0
        self.skipped_param_count = 0
        self.skipped_param_bytes = 0
        self.unique_activation_count = 0
        self.unique_activation_bytes = 0
        self.unique_storage_bytes = 0
        self.dtype_unique_bytes: dict[str, int] = {}
        self.offloaded_cpu_bytes = 0
        self.reloaded_gpu_bytes = 0

        self.cat_unique_bytes_all_dtypes: dict[str, int] = {}
        self.cat_logical_bytes_all_dtypes: dict[str, int] = {}
        self.slice_categories: dict[tuple[int, int, int, int], set[str]] = {}
        self.slice_bf16_bytes: dict[tuple[int, int, int, int], int] = {}
        self.cat_aggs: dict[str, Aggregate] = {}
        self.step_cat_hists: dict[int, dict[str, np.ndarray]] = {}
        self.step_cat_samples: dict[int, dict[str, np.ndarray]] = {}
        self.step_summary: list[dict[str, Any]] = []
        self._cur_step_stats: dict[str, int] = {}

    def install_stack_hooks(self) -> None:
        self.remove_stack_hooks()
        for name, mod in self.model.named_modules():
            cls_name = type(mod).__name__

            def pre_h(_m: torch.nn.Module, _args: tuple[Any, ...], n: str = name, c: str = cls_name) -> None:
                self.module_stack.append((n, c))

            def post_h(_m: torch.nn.Module, _args: tuple[Any, ...], _out: Any) -> None:
                if self.module_stack:
                    self.module_stack.pop()

            self._stack_handles.append(mod.register_forward_pre_hook(pre_h))
            self._stack_handles.append(mod.register_forward_hook(post_h))

    def remove_stack_hooks(self) -> None:
        for h in self._stack_handles:
            h.remove()
        self._stack_handles.clear()
        self.module_stack.clear()

    def _on_storage_freed(self, ptr: int, uid: int) -> None:
        entry = self._live_storages.get(ptr)
        if entry is not None and entry[0] == uid:
            self._live_storages.pop(ptr, None)

    def begin_step(self, step: int) -> None:
        self.current_step = step
        self.param_ptrs = collect_param_storage_ptrs(self.model)
        for _uid, _ref, fin in self._live_storages.values():
            fin.detach()
        self._live_storages.clear()
        self.seen_slice_keys.clear()
        self.seen_storage_uids.clear()
        self.slice_categories.clear()
        self.slice_bf16_bytes.clear()
        self.module_stack.clear()
        self.step_cat_hists.setdefault(step, {})
        self.step_cat_samples.setdefault(step, {})
        self._cur_step_stats = {
            "logical_bytes": 0,
            "unique_bytes": 0,
            "unique_bf16_bytes": 0,
            "skipped_param_bytes": 0,
            "logical_count": 0,
            "unique_count": 0,
        }

    def end_step(self) -> None:
        for _uid, _ref, fin in self._live_storages.values():
            fin.detach()
        self._live_storages.clear()
        self.module_stack.clear()
        self.step_summary.append({"step": self.current_step, **self._cur_step_stats})

    def _active_category(self) -> tuple[int | None, str]:
        if not self.module_stack:
            return None, "layer_residual_other"
        mod_path, mod_class = self.module_stack[-1]
        return classify_module_path(mod_path, mod_class, self.arch)

    def __enter__(self) -> SavedTensorOffloadProfiler:
        def pack_hook(tensor: torch.Tensor) -> tuple[str, Any, Any]:
            if not isinstance(tensor, torch.Tensor):
                return ("raw", tensor, None)
            st = tensor.untyped_storage()
            ptr = int(st.data_ptr())
            nbytes = int(tensor.numel() * tensor.element_size())
            if ptr in self.param_ptrs:
                self.skipped_param_count += 1
                self.skipped_param_bytes += nbytes
                self._cur_step_stats["skipped_param_bytes"] += nbytes
                return ("param", tensor, None)

            entry = self._live_storages.get(ptr)
            if entry is not None and entry[1]() is st:
                storage_uid = entry[0]
            else:
                if entry is not None:
                    entry[2].detach()
                storage_uid = self._next_storage_uid
                self._next_storage_uid += 1
                fin = weakref.finalize(st, self._on_storage_freed, ptr, storage_uid)
                self._live_storages[ptr] = (storage_uid, weakref.ref(st), fin)

            _, cat = self._active_category()
            self.logical_saved_count += 1
            self.logical_saved_bytes += nbytes
            self.cat_logical_bytes_all_dtypes[cat] = self.cat_logical_bytes_all_dtypes.get(cat, 0) + nbytes
            self._cur_step_stats["logical_bytes"] += nbytes
            self._cur_step_stats["logical_count"] += 1

            slice_key = (storage_uid, int(tensor.storage_offset()), int(tensor.numel()), int(tensor.element_size()))
            self.slice_categories.setdefault(slice_key, set()).add(cat)
            if tensor.dtype == torch.bfloat16:
                self.slice_bf16_bytes[slice_key] = nbytes
            is_unique_slice = slice_key not in self.seen_slice_keys
            if is_unique_slice:
                self.seen_slice_keys.add(slice_key)
                self.unique_activation_count += 1
                self.unique_activation_bytes += nbytes
                self._cur_step_stats["unique_bytes"] += nbytes
                self._cur_step_stats["unique_count"] += 1
                dname = str(tensor.dtype).replace("torch.", "")
                self.dtype_unique_bytes[dname] = self.dtype_unique_bytes.get(dname, 0) + nbytes
                self.cat_unique_bytes_all_dtypes[cat] = self.cat_unique_bytes_all_dtypes.get(cat, 0) + nbytes

            if storage_uid not in self.seen_storage_uids:
                self.seen_storage_uids.add(storage_uid)
                self.unique_storage_bytes += int(st.nbytes())

            orig_dev = tensor.device
            if self.offload_to_cpu and orig_dev.type == "cuda":
                cpu_tensor = tensor.detach().to("cpu")
                self.offloaded_cpu_bytes += nbytes
                if is_unique_slice and self.dumper is not None and tensor.dtype != torch.bfloat16:
                    self.dumper.append_saved(cat, cpu_tensor, self.current_step)
                if is_unique_slice and tensor.dtype == torch.bfloat16:
                    self._record_unique_bf16(cat, cpu_tensor)
                return ("offloaded", cpu_tensor, orig_dev)

            if is_unique_slice and self.dumper is not None and tensor.dtype != torch.bfloat16:
                self.dumper.append_saved(cat, tensor, self.current_step)
            if is_unique_slice and tensor.dtype == torch.bfloat16:
                self._record_unique_bf16(cat, tensor)
            return ("kept", tensor, orig_dev)

        def unpack_hook(packed: tuple[str, Any, Any]) -> Any:
            kind, payload, orig_dev = packed
            if kind == "offloaded":
                self.reloaded_gpu_bytes += int(payload.numel() * payload.element_size())
                return payload.to(orig_dev)
            return payload

        self._hook_ctx = torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)
        self._hook_ctx.__enter__()
        return self

    def _record_unique_bf16(self, cat: str, cpu_or_dev_tensor: torch.Tensor) -> None:
        if self.dumper is not None:
            self.dumper.append_saved(cat, cpu_or_dev_tensor, self.current_step)
        bits, shape = tensor_to_bf16_u16_cpu(cpu_or_dev_tensor)
        self._cur_step_stats["unique_bf16_bytes"] += int(bits.size) * 2
        agg = self.cat_aggs.get(cat)
        if agg is None:
            agg = Aggregate(sample_cap=self.sample_cap, seed=100 + len(self.cat_aggs))
            self.cat_aggs[cat] = agg
        agg.update(bits, shape, compute_local_sim=False)

        flat = bits.reshape(-1)
        hist = np.bincount((flat >> 7) & 0xFF, minlength=256)
        step_hists = self.step_cat_hists[self.current_step]
        if cat in step_hists:
            step_hists[cat] += hist
        else:
            step_hists[cat] = hist.astype(np.int64)

        step_samples = self.step_cat_samples[self.current_step]
        cur_sample = step_samples.get(cat, np.empty(0, dtype=np.uint16))
        step_samples[cat] = _reservoir_merge(cur_sample, flat, 8192, agg._rng)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._hook_ctx is not None:
            self._hook_ctx.__exit__(exc_type, exc, tb)
            self._hook_ctx = None


def attach_forward_hooks(
    model: torch.nn.Module,
    arch: str,
    aggs: dict[str, Aggregate],
    sample_cap: int,
    enabled_flag: list[bool],
    dumper: ActivationDumper | None = None,
    step_holder: list[int] | None = None,
) -> list[Any]:
    """Attach architecture-specific forward activation hooks mirroring Qwen3-0.6B style."""
    handles: list[Any] = []

    def capture(key: str, val: Any) -> None:
        if not enabled_flag[0]:
            return
        t = first_tensor(val)
        if t is None or not t.is_floating_point():
            return
        bits, shape = tensor_to_bf16_u16_cpu(t)
        if dumper is not None:
            layer_name, op_name = key.split(".", 1)
            dumper.append_forward_bf16(
                op_name,
                int(layer_name.split("_")[1]),
                bits,
                shape,
                step_holder[0] if step_holder else 0,
            )
        agg = aggs.get(key)
        if agg is None:
            agg = Aggregate(sample_cap=sample_cap, seed=777 + len(aggs))
            aggs[key] = agg
        agg.update(bits, shape, compute_local_sim=True)

    if arch == "qwen3":
        for idx, layer in enumerate(model.model.layers):
            handles.append(layer.register_forward_pre_hook(lambda _m, a, i=idx: capture(f"layer_{i:02d}.resid_pre", a)))
            handles.append(layer.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.resid_post", o)))
            for name in ("input_layernorm", "post_attention_layernorm"):
                sub = getattr(layer, name)
                handles.append(sub.register_forward_hook(lambda _m, _a, o, i=idx, op=name: capture(f"layer_{i:02d}.{op}", o)))
            handles.append(
                layer.post_attention_layernorm.register_forward_pre_hook(
                    lambda _m, a, i=idx: capture(f"layer_{i:02d}.resid_mid", a)
                )
            )
            attn = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm"):
                sub = getattr(attn, name)
                handles.append(sub.register_forward_hook(lambda _m, _a, o, i=idx, op=name: capture(f"layer_{i:02d}.{op}", o)))
            handles.append(attn.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.attention_out", o)))
            mlp = layer.mlp
            for name in ("gate_proj", "up_proj"):
                handles.append(
                    getattr(mlp, name).register_forward_hook(
                        lambda _m, _a, o, i=idx, op=name: capture(f"layer_{i:02d}.{op}", o)
                    )
                )
            handles.append(mlp.down_proj.register_forward_pre_hook(lambda _m, a, i=idx: capture(f"layer_{i:02d}.mlp_act", a)))
            handles.append(mlp.down_proj.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.down_proj", o)))
            handles.append(mlp.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.mlp_out", o)))

    elif arch == "opt":
        for idx, layer in enumerate(model.model.decoder.layers):
            handles.append(layer.register_forward_pre_hook(lambda _m, a, i=idx: capture(f"layer_{i:02d}.resid_pre", a)))
            handles.append(layer.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.resid_post", o)))
            handles.append(
                layer.self_attn_layer_norm.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.self_attn_layer_norm", o)
                )
            )
            attn = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj"):
                handles.append(
                    getattr(attn, name).register_forward_hook(
                        lambda _m, _a, o, i=idx, op=name: capture(f"layer_{i:02d}.{op}", o)
                    )
                )
            handles.append(attn.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.attention_out", o)))
            handles.append(
                layer.final_layer_norm.register_forward_pre_hook(
                    lambda _m, a, i=idx: capture(f"layer_{i:02d}.resid_mid", a)
                )
            )
            handles.append(
                layer.final_layer_norm.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.final_layer_norm", o)
                )
            )
            handles.append(layer.fc1.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.fc1", o)))
            handles.append(layer.fc2.register_forward_pre_hook(lambda _m, a, i=idx: capture(f"layer_{i:02d}.relu_act", a)))
            handles.append(layer.fc2.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.fc2", o)))

    elif arch == "granite_moe":
        for idx, layer in enumerate(model.model.layers):
            handles.append(layer.register_forward_pre_hook(lambda _m, a, i=idx: capture(f"layer_{i:02d}.resid_pre", a)))
            handles.append(layer.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.resid_post", o)))
            handles.append(
                layer.input_layernorm.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.input_layernorm", o)
                )
            )
            handles.append(
                layer.post_attention_layernorm.register_forward_pre_hook(
                    lambda _m, a, i=idx: capture(f"layer_{i:02d}.resid_mid", a)
                )
            )
            handles.append(
                layer.post_attention_layernorm.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.post_attention_layernorm", o)
                )
            )
            attn = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj"):
                handles.append(
                    getattr(attn, name).register_forward_hook(
                        lambda _m, _a, o, i=idx, op=name: capture(f"layer_{i:02d}.{op}", o)
                    )
                )
            handles.append(attn.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.attention_out", o)))
            moe = layer.block_sparse_moe
            handles.append(
                moe.router.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.moe_router_weights", o[1] if isinstance(o, tuple) and len(o) > 1 else o)
                )
            )
            handles.append(
                moe.experts.register_forward_pre_hook(
                    lambda _m, a, i=idx: capture(f"layer_{i:02d}.moe_experts_in", a)
                )
            )
            if hasattr(moe.experts, "act_fn"):
                handles.append(
                    moe.experts.act_fn.register_forward_pre_hook(
                        lambda _m, a, i=idx: capture(f"layer_{i:02d}.moe_gate_pre_act", a)
                    )
                )
                handles.append(
                    moe.experts.act_fn.register_forward_hook(
                        lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.moe_act", o)
                    )
                )
            handles.append(
                moe.experts.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.moe_experts_out", o)
                )
            )

    elif arch == "mamba":
        for idx, layer in enumerate(model.backbone.layers):
            handles.append(layer.register_forward_pre_hook(lambda _m, a, i=idx: capture(f"layer_{i:02d}.resid_pre", a)))
            handles.append(layer.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.resid_post", o)))
            handles.append(layer.norm.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.norm", o)))
            mixer = layer.mixer
            for name in ("in_proj", "conv1d", "act", "x_proj", "dt_proj", "out_proj"):
                sub = getattr(mixer, name)
                handles.append(
                    sub.register_forward_hook(
                        lambda _m, _a, o, i=idx, op=name: capture(f"layer_{i:02d}.{op}", o)
                    )
                )
            handles.append(mixer.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.mixer_out", o)))

    elif arch == "vit":
        for idx, layer in enumerate(model.vit.encoder.layer):
            handles.append(layer.register_forward_pre_hook(lambda _m, a, i=idx: capture(f"layer_{i:02d}.resid_pre", a)))
            handles.append(layer.register_forward_hook(lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.resid_post", o)))
            handles.append(
                layer.layernorm_before.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.layernorm_before", o)
                )
            )
            handles.append(
                layer.layernorm_after.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.layernorm_after", o)
                )
            )
            handles.append(
                layer.attention.attention.query.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.q_proj", o)
                )
            )
            handles.append(
                layer.attention.attention.key.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.k_proj", o)
                )
            )
            handles.append(
                layer.attention.attention.value.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.v_proj", o)
                )
            )
            handles.append(
                layer.attention.output.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.attention_out", o)
                )
            )
            handles.append(
                layer.intermediate.dense.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.fc1", o)
                )
            )
            handles.append(
                layer.output.dense.register_forward_pre_hook(
                    lambda _m, a, i=idx: capture(f"layer_{i:02d}.gelu_act", a)
                )
            )
            handles.append(
                layer.output.dense.register_forward_hook(
                    lambda _m, _a, o, i=idx: capture(f"layer_{i:02d}.fc2", o)
                )
            )
    else:
        raise ValueError(f"Unsupported arch={arch!r}")

    return handles


def aggregate_forward_rows(rows: list[dict[str, Any]], field_name: str) -> list[dict[str, Any]]:
    grouped: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row[field_name], []).append(row)
    out: list[dict[str, Any]] = []
    for group, items in sorted(grouped.items()):
        valid = [r for r in items if r["metrics"].get("n_values", 0) > 0]
        if not valid:
            continue
        weights = np.asarray([r["metrics"]["n_values"] for r in valid], dtype=np.float64)
        sample_total = float(sum(r["metrics"].get("sample_n", 0) for r in valid))

        def weighted(name: str) -> float | None:
            vals = [r["metrics"].get(name) for r in valid]
            if any(v is None for v in vals):
                return None
            return float(np.average(np.asarray(vals, dtype=np.float64), weights=weights))

        def sel_cr(sel: str) -> float:
            c_sum = sum(r["adacode"][sel]["compressed_bytes"] for r in valid)
            return float((2.0 * sample_total) / max(1, c_sum))

        out.append({
            field_name: group,
            "n_keys": len(valid),
            "n_values": int(weights.sum()),
            "exp_entropy_bits": weighted("exp_entropy_bits"),
            "zero_ratio": weighted("zero_ratio"),
            "range7_coverage": weighted("range7_coverage"),
            "adjacent_cosine_mean": weighted("adjacent_cosine_mean"),
            "adjacent_delta_mean": weighted("adjacent_delta_mean"),
            "adacode_sample_n": int(sample_total),
            "adacode_topk_cr": sel_cr("adacode_topk"),
            "adacode_compression_ratio_weighted": sel_cr("contiguous_opt"),
            "zero_aware_cr": sel_cr("zero_aware"),
            "raw_fallback_keys": int(sum(1 for r in valid if r["adacode"]["contiguous_opt"]["raw_fallback"])),
            "raw_fallback_topk": int(sum(1 for r in valid if r["adacode"]["adacode_topk"]["raw_fallback"])),
            "raw_fallback_zero_aware": int(sum(1 for r in valid if r["adacode"]["zero_aware"]["raw_fallback"])),
            "mean_nbits": float(np.average([r["adacode"]["contiguous_opt"]["nbits"] for r in valid], weights=weights)),
            "mean_nbits_zero_aware": float(np.average([r["adacode"]["zero_aware"]["nbits"] for r in valid], weights=weights)),
        })
    return out


def compute_offload_policies(
    saved_by_cat: dict[str, dict[str, Any]],
    forward_by_op: list[dict[str, Any]],
    *,
    num_layers: int,
    hidden_size: int,
    tokens_per_step: int,
    steps: int,
) -> list[dict[str, Any]]:
    """Simulate real framework offload policies weighted by unique saved BF16 bytes."""
    total_unique_bf16 = sum(v["unique_bf16_bytes"] for v in saved_by_cat.values())

    def summarize_cats(name: str, desc: str, cats: set[str]) -> dict[str, Any]:
        selected = [saved_by_cat[c] for c in sorted(cats) if c in saved_by_cat and saved_by_cat[c]["unique_bf16_bytes"] > 0]
        raw_b = sum(item["unique_bf16_bytes"] for item in selected)
        if raw_b <= 0:
            return {
                "policy": name,
                "description": desc,
                "categories": sorted(cats),
                "unique_bf16_bytes": 0,
                "share_of_saved_bf16": 0.0,
                "adacode_topk_cr": 1.0,
                "contiguous_opt_cr": 1.0,
                "zero_aware_cr": 1.0,
            }
        res: dict[str, Any] = {
            "policy": name,
            "description": desc,
            "categories": [s["op_category"] for s in selected],
            "unique_bf16_bytes": int(raw_b),
            "share_of_saved_bf16": raw_b / max(1, total_unique_bf16),
        }
        for sel in ("adacode_topk", "contiguous_opt", "zero_aware"):
            est_comp = sum(item["unique_bf16_bytes"] / item["adacode"][sel]["compression_ratio"] for item in selected)
            res[f"{sel}_cr"] = raw_b / max(1e-9, est_comp)
        res["best_selector_cr"] = max(res["adacode_topk_cr"], res["contiguous_opt_cr"], res["zero_aware_cr"])
        return res

    all_cats = set(saved_by_cat.keys())
    megatron_cats = all_cats - {"embed_lm_head", "loss_logits", "layer_residual_other"}
    heavy_offload_cats = {
        "attn_qkv_proj",
        "attn_out_proj",
        "mlp_gate_up",
        "mlp_gate_mul",
        "mlp_down",
        "moe_experts",
        "ssm_in_proj",
        "ssm_scan_proj",
    }
    # For ReLU (e.g., OPT), ReluBackward0 saves the output tensor (`mlp_act_fn`), which is the exact
    # same storage consumed as input by `mlp_down` (`fc2`), leaving `mlp_down` with 0 first-owner bytes.
    if (
        saved_by_cat.get("mlp_down", {}).get("unique_bf16_bytes", 0) == 0
        and saved_by_cat.get("mlp_down", {}).get("logical_bytes_all_dtypes", 0) > 0
        and saved_by_cat.get("mlp_act_fn", {}).get("unique_bf16_bytes", 0) > 0
    ):
        heavy_offload_cats.add("mlp_act_fn")

    resid_row = next((r for r in forward_by_op if r["operator"] == "resid_pre"), None)
    boundary_bytes = num_layers * tokens_per_step * hidden_size * 2 * steps
    if resid_row is not None:
        layer_boundary_policy = {
            "policy": "layer_boundary_only",
            "description": "DeepSpeed cpu_checkpointing: offload only layer boundary inputs (resid_pre); recompute intra-layer",
            "categories": ["resid_pre"],
            "unique_bf16_bytes": int(boundary_bytes),
            "share_of_saved_bf16": boundary_bytes / max(1, total_unique_bf16),
            "adacode_topk_cr": resid_row["adacode_topk_cr"],
            "contiguous_opt_cr": resid_row["adacode_compression_ratio_weighted"],
            "zero_aware_cr": resid_row["zero_aware_cr"],
            "best_selector_cr": max(
                resid_row["adacode_topk_cr"],
                resid_row["adacode_compression_ratio_weighted"],
                resid_row["zero_aware_cr"],
            ),
        }
    else:
        layer_boundary_policy = summarize_cats(
            "layer_boundary_only",
            "Layer boundary inputs only",
            {"layer_residual_other"},
        )

    return [
        summarize_cats(
            "all_saved_bf16",
            "PyTorch save_on_cpu: offload all unique autograd-saved BF16 activation storages",
            all_cats,
        ),
        layer_boundary_policy,
        summarize_cats(
            "megatron_fine_grained",
            "Megatron-Core fine-grained offload: transformer submodule activations (norm/attn/mlp/moe/ssm)",
            megatron_cats,
        ),
        summarize_cats(
            "selective_recompute_heavy_offload",
            "Hybrid SAC + offload: recompute cheap norms/elementwise/core_attn, offload heavy GEMM/MoE/SSM inputs",
            heavy_offload_cats,
        ),
    ]


def compute_multistep_drift(
    profiler: SavedTensorOffloadProfiler,
    steps: int,
    cat_weights: dict[str, int],
) -> dict[str, Any]:
    """Compare Frozen Step-0, AdaCodeOnlineAdjuster, and Per-Step Oracle across training steps."""
    cats = [c for c, w in sorted(cat_weights.items(), key=lambda x: -x[1]) if w > 0 and c in profiler.step_cat_samples.get(0, {})]
    per_step: list[dict[str, Any]] = []

    frozen_codecs: dict[str, tuple[AdaCodeCodec, Any]] = {}
    adjusters: dict[str, AdaCodeOnlineAdjuster] = {}
    oracle_codec = AdaCodeCodec(selector="zero_aware")

    for c in cats:
        s0 = profiler.step_cat_samples[0][c]
        arr0 = array("H", s0.tolist())
        codec0 = AdaCodeCodec(selector="zero_aware")
        prior0 = codec0.fit_prior(arr0, codebook_version=1)
        frozen_codecs[c] = (codec0, prior0)
        adjusters[c] = AdaCodeOnlineAdjuster(selector="zero_aware", update_interval=3, outlier_trigger_ratio=0.15)

    for step in range(steps):
        raw_sum = 0
        frozen_comp = 0
        online_comp = 0
        oracle_comp = 0
        kl_weighted = 0.0
        kl_weight_sum = 0
        updates = 0
        spikes = 0

        for c in cats:
            s_t = profiler.step_cat_samples.get(step, {}).get(c)
            if s_t is None or s_t.size == 0:
                continue
            arr_t = array("H", s_t.tolist())
            raw_b = len(arr_t) * 2
            raw_sum += raw_b

            c0, p0 = frozen_codecs[c]
            ok_f, blk_f = verify_roundtrip(c0, arr_t, prior=p0)
            if not ok_f:
                raise RuntimeError(f"Frozen drift roundtrip failed step={step} cat={c}")
            frozen_comp += len(blk_f.payload)

            blk_on, info = adjusters[c].encode_step(c, arr_t)
            if adjusters[c].decode(blk_on) != arr_t:
                raise RuntimeError(f"Online adjuster roundtrip failed step={step} cat={c}")
            online_comp += len(blk_on.payload)
            if info.get("updated"):
                updates += 1
            if info.get("trigger") == "spike":
                spikes += 1

            ok_o, blk_o = verify_roundtrip(oracle_codec, arr_t)
            if not ok_o:
                raise RuntimeError(f"Oracle drift roundtrip failed step={step} cat={c}")
            oracle_comp += len(blk_o.payload)

            h0 = profiler.step_cat_hists[0][c].tolist()
            ht = profiler.step_cat_hists[step][c].tolist()
            kl = kl_divergence(ht, h0)
            kl_weighted += kl * raw_b
            kl_weight_sum += raw_b

        per_step.append({
            "step": step,
            "raw_sample_bytes": raw_sum,
            "frozen_step0_cr": raw_sum / max(1, frozen_comp),
            "online_adjuster_cr": raw_sum / max(1, online_comp),
            "per_step_oracle_cr": raw_sum / max(1, oracle_comp),
            "mean_kl_vs_step0_bits": kl_weighted / max(1, kl_weight_sum),
            "online_updates": updates,
            "online_spikes": spikes,
        })

    return {
        "categories_tracked": cats,
        "steps": per_step,
        "final_frozen_cr": per_step[-1]["frozen_step0_cr"] if per_step else 1.0,
        "final_online_cr": per_step[-1]["online_adjuster_cr"] if per_step else 1.0,
        "final_oracle_cr": per_step[-1]["per_step_oracle_cr"] if per_step else 1.0,
        "total_online_updates": sum(s["online_updates"] for s in per_step),
    }


def make_text_batches(tokenizer: Any, steps: int, batch_size: int, seq_len: int) -> list[dict[str, torch.Tensor]]:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    joined = "\n\n".join(TRAINING_CORPUS)
    ids = tokenizer(joined, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    needed = steps * batch_size * seq_len
    if ids.numel() < needed:
        reps = (needed + ids.numel() - 1) // ids.numel()
        ids = ids.repeat(reps)
    ids = ids[:needed].view(steps, batch_size, seq_len)
    batches: list[dict[str, torch.Tensor]] = []
    for s in range(steps):
        inp = ids[s]
        batches.append({
            "input_ids": inp,
            "attention_mask": torch.ones_like(inp),
            "labels": inp.clone(),
        })
    return batches


def make_vit_batches(processor: Any, steps: int, batch_size: int, seed: int = 42) -> list[dict[str, torch.Tensor]]:
    size = getattr(processor, "size", {"height": 224, "width": 224})
    h = int(size.get("height", 224))
    w = int(size.get("width", 224))
    gen = torch.Generator().manual_seed(seed)
    batches: list[dict[str, torch.Tensor]] = []
    for _ in range(steps):
        # Smooth structured natural-like gradients + texture patches
        gx = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(batch_size, 3, h, w)
        gy = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(batch_size, 3, h, w)
        noise = torch.randn((batch_size, 3, h, w), generator=gen) * 0.35
        pixel_values = (0.5 * torch.sin(3.0 * gx) + 0.5 * torch.cos(3.0 * gy) + noise).to(torch.bfloat16)
        labels = torch.randint(0, 1000, (batch_size,), generator=gen)
        batches.append({"pixel_values": pixel_values, "labels": labels})
    return batches


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for run_training_activation_adacode.py")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(2026)

    t_load0 = time.perf_counter()
    config = AutoConfig.from_pretrained(args.model_id)
    if args.arch == "vit":
        processor = AutoImageProcessor.from_pretrained(args.model_id)
        model = AutoModelForImageClassification.from_pretrained(args.model_id, dtype=torch.bfloat16)
        batches = make_vit_batches(processor, args.steps, args.batch_size)
        tokens_per_step = args.batch_size * 197
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16)
        batches = make_text_batches(tokenizer, args.steps, args.batch_size, args.seq_len)
        tokens_per_step = args.batch_size * args.seq_len

    model.to(device)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-5)
    load_sec = time.perf_counter() - t_load0

    param_count = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    forward_aggs: dict[str, Aggregate] = {}
    forward_capture_enabled = [False]
    step_holder = [0]
    dumper: ActivationDumper | None = None
    if getattr(args, "dump_dir", None):
        dumper = ActivationDumper(
            Path(args.dump_dir) / model_dump_dirname(args.model_id),
            model_id=args.model_id,
            arch=args.arch,
        )
    fwd_handles = attach_forward_hooks(
        model,
        args.arch,
        forward_aggs,
        args.sample_cap,
        forward_capture_enabled,
        dumper,
        step_holder,
    )

    profiler = SavedTensorOffloadProfiler(
        model,
        args.arch,
        sample_cap=args.sample_cap,
        offload_to_cpu=True,
        dumper=dumper,
    )
    profiler.install_stack_hooks()

    training_steps: list[dict[str, Any]] = []
    capture_steps = {0, max(0, args.steps - 1)}
    completed = False
    dump_manifest: dict[str, Any] | None = None

    try:
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            batch = {k: v.to(device) for k, v in batches[step].items()}
            step_holder[0] = step
            forward_capture_enabled[0] = step in capture_steps
            profiler.begin_step(step)
            t0 = time.perf_counter()
            with profiler:
                if args.arch == "vit":
                    out = model(**batch)
                else:
                    out = model(**batch, use_cache=False)
                loss = out.loss
                loss_val = float(loss.detach().float().item())
                if not np.isfinite(loss_val):
                    raise RuntimeError(f"Non-finite loss at step {step}: {loss_val}")
                loss.backward()
            optimizer.step()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            profiler.end_step()
            training_steps.append({
                "step": step,
                "loss": loss_val,
                "step_time_s": dt,
                **profiler.step_summary[-1],
            })
            if dumper is not None:
                print(
                    f"  step {step} dumped {dumper.nbytes / 1e9:.2f} GB cumulative in {dt:.1f}s",
                    flush=True,
                )
        completed = True
    finally:
        profiler.remove_stack_hooks()
        for h in fwd_handles:
            h.remove()
        if dumper is not None and not dumper._closed:
            dump_manifest = dumper.finish({
                "complete": completed,
                "gpu_name": torch.cuda.get_device_name(device),
                "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)),
                "steps": args.steps,
                "batch_size": args.batch_size,
                "seq_len": args.seq_len if args.arch != "vit" else 197,
                "capture_steps": sorted(capture_steps),
                "training_steps": training_steps,
                "recapture_note": (
                    "Original GPU runs stored histograms only. This directory is a fresh capture "
                    "with the same script, corpus, seed (torch.manual_seed(2026)), and hyperparameters."
                ),
            })

    if getattr(args, "dump_only", False):
        peak_vram_bytes = int(torch.cuda.max_memory_allocated(device))
        gpu_name = torch.cuda.get_device_name(device)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        summary = {
            "dump_only": True,
            "model_id": args.model_id,
            "arch": args.arch,
            "gpu_name": gpu_name,
            "peak_vram_bytes": peak_vram_bytes,
            "dump_dir": None if dumper is None else str(dumper.root),
            "nbytes": 0 if dump_manifest is None else dump_manifest["nbytes"],
            "n_files": 0 if dump_manifest is None else len(dump_manifest["files"]),
            "complete": completed,
            "training_steps": training_steps,
        }
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        del model, optimizer, batches
        gc.collect()
        torch.cuda.empty_cache()
        return summary

    peak_vram_bytes = int(torch.cuda.max_memory_allocated(device))
    gpu_name = torch.cuda.get_device_name(device)

    # Evaluate forward rows
    forward_rows: list[dict[str, Any]] = []
    for key, agg in sorted(forward_aggs.items()):
        layer_str, op = key.split(".", 1)
        metrics = agg.summary()
        ada = evaluate_adacode(agg.sample) if agg.sample.size else {}
        forward_rows.append({
            "key": key,
            "layer": int(layer_str.split("_")[1]),
            "operator": op,
            "metrics": metrics,
            "adacode": ada,
        })

    by_operator = aggregate_forward_rows(forward_rows, "operator")
    by_layer = aggregate_forward_rows(forward_rows, "layer")

    fwd_raw_bytes = sum(2 * r["metrics"]["sample_n"] for r in forward_rows)
    fwd_summary: dict[str, Any] = {
        "n_combinations": len(forward_rows),
        "raw_sample_bytes": fwd_raw_bytes,
    }
    for sel in ("adacode_topk", "contiguous_opt", "zero_aware"):
        c_bytes = sum(r["adacode"][sel]["compressed_bytes"] for r in forward_rows)
        exact_cnt = sum(1 for r in forward_rows if r["adacode"][sel]["bit_exact"])
        fb_cnt = sum(1 for r in forward_rows if r["adacode"][sel]["raw_fallback"])
        fwd_summary[sel] = {
            "compressed_bytes": c_bytes,
            "compression_ratio": fwd_raw_bytes / max(1, c_bytes),
            "compressed_over_raw_pct": (c_bytes / max(1, fwd_raw_bytes)) * 100.0,
            "bit_exact_passed": exact_cnt,
            "raw_fallback_count": fb_cnt,
        }

    # Evaluate saved_tensors_hooks categories (unique BF16 + multi-codec)
    saved_by_cat: dict[str, dict[str, Any]] = {}
    all_saved_pooled_samples: list[np.ndarray] = []
    for cat in sorted(profiler.cat_unique_bytes_all_dtypes.keys()):
        agg = profiler.cat_aggs.get(cat)
        metrics = agg.summary() if agg is not None else {"n_values": 0, "sample_n": 0, "total_bytes": 0}
        ada = evaluate_adacode(agg.sample) if (agg is not None and agg.sample.size) else {}
        multicodec = evaluate_all_codecs(agg.sample, max_elements=args.codec_sample_cap) if (agg is not None and agg.sample.size) else {}
        unique_bf16_b = metrics.get("total_bytes", 0)
        if agg is not None and agg.sample.size:
            all_saved_pooled_samples.append(agg.sample)
        saved_by_cat[cat] = {
            "op_category": cat,
            "logical_bytes_all_dtypes": profiler.cat_logical_bytes_all_dtypes.get(cat, 0),
            "unique_bytes_all_dtypes": profiler.cat_unique_bytes_all_dtypes.get(cat, 0),
            "unique_bf16_bytes": unique_bf16_b,
            "metrics": metrics,
            "adacode": ada,
            "multi_codec": multicodec,
        }

    # Global pooled multi-codec comparison weighted by unique BF16 bytes across categories
    total_unique_bf16 = sum(v["unique_bf16_bytes"] for v in saved_by_cat.values())
    codec_weighted_cr: dict[str, float] = {}
    for cname in ("adacode_topk", "contiguous_opt", "zero_aware", "huffman_exp", "bitplane"):
        denom = 0.0
        numer = 0.0
        for item in saved_by_cat.values():
            ub = item["unique_bf16_bytes"]
            mc = item.get("multi_codec", {})
            if ub > 0 and cname in mc:
                numer += ub
                denom += ub / mc[cname]["compression_ratio"]
        codec_weighted_cr[cname] = numer / max(1e-9, denom)

    # Ideal entropy bound weighted over unique BF16 bytes
    ent_numer = 0.0
    ent_denom = 0.0
    for item in saved_by_cat.values():
        ub = item["unique_bf16_bytes"]
        if ub > 0 and item["metrics"].get("ideal_entropy_cr"):
            ent_numer += ub
            ent_denom += ub / item["metrics"]["ideal_entropy_cr"]
    codec_weighted_cr["ideal_entropy_bound"] = ent_numer / max(1e-9, ent_denom)

    num_layers = int(getattr(config, "num_hidden_layers", getattr(config, "n_layer", 0)))
    hidden_size = int(getattr(config, "hidden_size", getattr(config, "d_model", 0)))
    inter_size = int(getattr(config, "intermediate_size", getattr(config, "ffn_dim", getattr(config, "d_inner", 0))))

    offload_policies = compute_offload_policies(
        saved_by_cat,
        by_operator,
        num_layers=num_layers,
        hidden_size=hidden_size,
        tokens_per_step=tokens_per_step,
        steps=args.steps,
    )

    cat_bf16_weights = {c: v["unique_bf16_bytes"] for c, v in saved_by_cat.items()}
    drift_analysis = compute_multistep_drift(profiler, args.steps, cat_bf16_weights)

    result = {
        "arch": args.arch,
        "model_id": args.model_id,
        "model_type": getattr(config, "model_type", args.arch),
        "gpu_name": gpu_name,
        "load_time_s": load_sec,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "num_attention_heads": getattr(config, "num_attention_heads", None),
        "num_key_value_heads": getattr(config, "num_key_value_heads", None),
        "activation_function": getattr(config, "hidden_act", getattr(config, "activation_function", None)),
        "num_local_experts": getattr(config, "num_local_experts", None),
        "num_experts_per_tok": getattr(config, "num_experts_per_tok", None),
        "state_size": getattr(config, "state_size", None),
        "residual_in_fp32": getattr(config, "residual_in_fp32", None),
        "param_count": int(param_count),
        "param_bytes": int(param_bytes),
        "training": {
            "dtype": "bfloat16",
            "optimizer": "SGD(lr=1e-5)",
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len if args.arch != "vit" else 197,
            "tokens_per_step": tokens_per_step,
            "peak_vram_bytes": peak_vram_bytes,
            "peak_vram_gib": peak_vram_bytes / (1024**3),
            "step_logs": training_steps,
            "loss_start": training_steps[0]["loss"],
            "loss_end": training_steps[-1]["loss"],
        },
        "forward_hook_summary": fwd_summary,
        "by_operator": by_operator,
        "by_layer": by_layer,
        "saved_tensors_summary": {
            "logical_saved_count": profiler.logical_saved_count,
            "logical_saved_bytes": profiler.logical_saved_bytes,
            "skipped_param_count": profiler.skipped_param_count,
            "skipped_param_bytes": profiler.skipped_param_bytes,
            "unique_activation_count": profiler.unique_activation_count,
            "unique_activation_bytes": profiler.unique_activation_bytes,
            "unique_storage_bytes": profiler.unique_storage_bytes,
            "dedup_ratio": profiler.logical_saved_bytes / max(1, profiler.unique_activation_bytes),
            "offloaded_cpu_bytes": profiler.offloaded_cpu_bytes,
            "reloaded_gpu_bytes": profiler.reloaded_gpu_bytes,
            "dtype_unique_bytes": profiler.dtype_unique_bytes,
            "total_unique_bf16_bytes": total_unique_bf16,
            "bf16_share_of_unique_activation": total_unique_bf16 / max(1, profiler.unique_activation_bytes),
            "by_category": list(saved_by_cat.values()),
            "multi_codec_byte_weighted_cr": codec_weighted_cr,
        },
        "offload_policies": offload_policies,
        "drift_analysis": drift_analysis,
        "forward_rows": forward_rows,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # Release GPU memory explicitly
    del model, optimizer, batches
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run real BF16 GPU training activation profiling & AdaCode eval.")
    parser.add_argument("--arch", required=True, choices=("qwen3", "opt", "granite_moe", "mamba", "vit"))
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--sample-cap", type=int, default=32768)
    parser.add_argument("--codec-sample-cap", type=int, default=16384)
    parser.add_argument("--dump-dir", default=None, help="Write per-operator activation files under this directory.")
    parser.add_argument("--dump-only", action="store_true", help="Skip codec evaluation after dumping activations.")
    args = parser.parse_args()
    if args.dump_only and not args.dump_dir:
        parser.error("--dump-only requires --dump-dir")

    res = run_experiment(args)
    if args.dump_only:
        print(
            f"[{res['arch']}] {res['model_id']} dumped {res['nbytes'] / 1e9:.2f} GB "
            f"in {res['n_files']} files -> {res['dump_dir']}"
        )
        return 0
    fwd = res["forward_hook_summary"]
    sv = res["saved_tensors_summary"]
    mc = sv["multi_codec_byte_weighted_cr"]
    print(f"[{res['arch']}] {res['model_id']} | Peak VRAM: {res['training']['peak_vram_gib']:.2f} GiB | Loss: {res['training']['loss_start']:.4f} -> {res['training']['loss_end']:.4f}")
    print(
        f"  Forward ({fwd['n_combinations']} keys): topk={fwd['adacode_topk']['compression_ratio']:.4f}x, "
        f"contig={fwd['contiguous_opt']['compression_ratio']:.4f}x, zero_aware={fwd['zero_aware']['compression_ratio']:.4f}x "
        f"(bit_exact={fwd['contiguous_opt']['bit_exact_passed']}/{fwd['n_combinations']})"
    )
    print(
        f"  SavedTensors: logical={sv['logical_saved_bytes']/1e6:.1f} MB, unique={sv['unique_activation_bytes']/1e6:.1f} MB "
        f"(dedup={sv['dedup_ratio']:.2f}x), skipped_params={sv['skipped_param_bytes']/1e6:.1f} MB, BF16_share={sv['bf16_share_of_unique_activation']*100:.1f}%"
    )
    print(
        f"  SavedTensors Weighted CR: topk={mc['adacode_topk']:.4f}x, contig={mc['contiguous_opt']:.4f}x, "
        f"zero_aware={mc['zero_aware']:.4f}x, huffman={mc['huffman_exp']:.4f}x, bitplane={mc['bitplane']:.4f}x, ideal={mc['ideal_entropy_bound']:.4f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
