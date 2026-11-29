#!/usr/bin/env python3
"""Capture Qwen3 layer/operator activations and evaluate BF16 AdaCode."""

from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from act_cpu_offload.analysis.entropy import best_contiguous_range, shannon_entropy
from act_cpu_offload.codecs.adacode import AdaCodeCodec
from act_cpu_offload.codecs.base import verify_roundtrip


PROMPTS = [
    "Explain how exponent concentration affects lossless BF16 activation compression.",
    "Derive a short proof that a residual connection preserves tensor shape.",
    "Write a Python function that computes a streaming histogram of float values.",
    "Compare attention and gated MLPs in a decoder-only transformer.",
    "Solve this scheduling problem and show the intermediate reasoning steps.",
    "Translate the following technical sentence into Chinese and preserve the symbols.",
    "What causes outliers in mixture-of-experts activations and how can they be measured?",
    "Design an experiment for testing CPU activation offload under a fixed memory budget.",
]


def first_tensor(value: Any) -> torch.Tensor | None:
    """Return the first tensor from a module output."""
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            tensor = first_tensor(item)
            if tensor is not None:
                return tensor
    return None


def tensor_to_bf16_bits(value: torch.Tensor) -> tuple[np.ndarray, tuple[int, ...]]:
    """Convert a floating tensor to exact BF16 uint16 bit patterns on CPU."""
    tensor = value.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    bits = tensor.view(torch.uint16).numpy().astype(np.uint16, copy=False)
    return bits, tuple(int(x) for x in tensor.shape)


@dataclass
class Aggregate:
    """Streaming statistics for one layer/operator activation."""

    sample_cap: int
    sample: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.uint16))
    n_values: int = 0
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
    norm_sample: list[float] = field(default_factory=list)
    calls: int = 0

    def update(self, bits: np.ndarray, shape: tuple[int, ...]) -> None:
        flat_bits = np.asarray(bits, dtype=np.uint16).reshape(-1)
        if flat_bits.size == 0:
            return
        self.calls += 1
        values = (flat_bits.astype(np.uint32) << 16).view(np.float32)
        self.n_values += int(values.size)
        self.sum_value += float(values.sum(dtype=np.float64))
        self.sum_square += float(np.square(values, dtype=np.float64).sum(dtype=np.float64))
        self.sum_abs += float(np.abs(values).sum(dtype=np.float64))
        self.max_abs = max(self.max_abs, float(np.abs(values).max()))
        self.zero_count += int(((flat_bits & 0x7FFF) == 0).sum())
        self.exponent_hist += np.bincount((flat_bits >> 7) & 0xFF, minlength=256)

        if len(shape) >= 2:
            rows = values.reshape(shape[0], shape[1], -1)
            if rows.shape[1] > 1:
                left = rows[:, :-1, :].reshape(-1, rows.shape[-1]).astype(np.float32)
                right = rows[:, 1:, :].reshape(-1, rows.shape[-1]).astype(np.float32)
                left_norm = np.linalg.norm(left, axis=1)
                right_norm = np.linalg.norm(right, axis=1)
                valid = (left_norm > 1e-12) & (right_norm > 1e-12)
                if np.any(valid):
                    cosine = np.sum(left[valid] * right[valid], axis=1) / (left_norm[valid] * right_norm[valid])
                    self.local_cos_sum += float(cosine.sum(dtype=np.float64))
                    self.local_cos_count += int(cosine.size)
                delta = np.linalg.norm(right - left, axis=1) / np.maximum(left_norm, 1e-12)
                self.local_delta_sum += float(delta.sum(dtype=np.float64))
                self.local_delta_count += int(delta.size)
                norms = np.linalg.norm(rows, axis=2).reshape(-1)
                self.norm_sample.extend(norms[: min(4096, norms.size)].astype(np.float64).tolist())

        if self.sample.size < self.sample_cap:
            remaining = self.sample_cap - self.sample.size
            stride = max(1, flat_bits.size // max(1, remaining))
            picked = flat_bits[::stride][:remaining]
            self.sample = np.concatenate((self.sample, picked))

    def summary(self) -> dict[str, Any]:
        if self.n_values == 0:
            return {"n_values": 0, "sample_n": 0}
        total = float(self.n_values)
        hist = self.exponent_hist.tolist()
        entropy = shannon_entropy(hist)
        base, coverage = best_contiguous_range(hist, width=7)
        norm = np.asarray(self.norm_sample, dtype=np.float64)
        mean = self.sum_value / total
        variance = max(0.0, self.sum_square / total - mean * mean)
        return {
            "n_values": self.n_values,
            "sample_n": int(self.sample.size),
            "calls": self.calls,
            "mean": mean,
            "std": variance**0.5,
            "mean_abs": self.sum_abs / total,
            "max_abs": self.max_abs,
            "zero_ratio": self.zero_count / total,
            "exp_entropy_bits": entropy,
            "exp_effective_bins": 2.0**entropy,
            "range7_base": int(base),
            "range7_coverage": coverage,
            "norm_p50": float(np.quantile(norm, 0.50)) if norm.size else 0.0,
            "norm_p95": float(np.quantile(norm, 0.95)) if norm.size else 0.0,
            "norm_p99": float(np.quantile(norm, 0.99)) if norm.size else 0.0,
            "adjacent_cosine_mean": self.local_cos_sum / self.local_cos_count if self.local_cos_count else None,
            "adjacent_delta_mean": self.local_delta_sum / self.local_delta_count if self.local_delta_count else None,
            "exponent_hist": hist,
        }


def add_capture(
    aggregates: dict[str, Aggregate],
    key: str,
    value: torch.Tensor | None,
    sample_cap: int,
) -> None:
    if value is None or not value.is_floating_point():
        return
    bits, shape = tensor_to_bf16_bits(value)
    agg = aggregates.setdefault(key, Aggregate(sample_cap=sample_cap))
    agg.update(bits, shape)


def evaluate_adacode(bits: np.ndarray) -> dict[str, Any]:
    values = array("H", bits.astype(np.uint16, copy=False).tolist())
    result: dict[str, Any] = {"raw_bytes": int(values.itemsize * len(values))}
    for selector in ("adacode_topk", "contiguous_opt", "zero_aware"):
        codec = AdaCodeCodec(selector=selector)
        ok, block = verify_roundtrip(codec, values)
        result[selector] = {
            "bit_exact": bool(ok),
            "compressed_bytes": len(block.payload),
            "compressed_over_raw": len(block.payload) / max(1, len(values) * 2),
            "compression_ratio": block.compression_ratio,
            "raw_fallback": block.raw_fallback,
            "nbits": block.metadata.get("nbits"),
            "base_exp": block.metadata.get("base_exp"),
            "outlier_ratio": block.metadata.get("outlier_ratio"),
            "zero_aware": block.metadata.get("zero_aware"),
        }
    return result


def build_hooks(model: torch.nn.Module, aggregates: dict[str, Aggregate], sample_cap: int) -> list[Any]:
    handles: list[Any] = []
    layers = model.model.layers
    for layer_idx, layer in enumerate(layers):
        prefix = f"layer_{layer_idx:02d}"

        def pre_layer(module: torch.nn.Module, args: tuple[Any, ...], idx: int = layer_idx) -> None:
            add_capture(aggregates, f"layer_{idx:02d}.resid_pre", first_tensor(args), sample_cap)

        def post_layer(module: torch.nn.Module, args: tuple[Any, ...], idx: int = layer_idx) -> None:
            add_capture(aggregates, f"layer_{idx:02d}.resid_post", first_tensor(args), sample_cap)

        def post_layer_output(module: torch.nn.Module, args: tuple[Any, ...], output: Any, idx: int = layer_idx) -> None:
            add_capture(aggregates, f"layer_{idx:02d}.resid_post", first_tensor(output), sample_cap)

        handles.append(layer.register_forward_pre_hook(pre_layer))
        handles.append(layer.register_forward_hook(post_layer_output))

        for name in ("input_layernorm", "post_attention_layernorm"):
            submodule = getattr(layer, name)

            def norm_hook(module: torch.nn.Module, args: tuple[Any, ...], output: Any, idx: int = layer_idx, op: str = name) -> None:
                add_capture(aggregates, f"layer_{idx:02d}.{op}", first_tensor(output), sample_cap)

            handles.append(submodule.register_forward_hook(norm_hook))

            if name == "post_attention_layernorm":
                def resid_mid_hook(module: torch.nn.Module, args: tuple[Any, ...], idx: int = layer_idx) -> None:
                    add_capture(aggregates, f"layer_{idx:02d}.resid_mid", first_tensor(args), sample_cap)

                handles.append(submodule.register_forward_pre_hook(resid_mid_hook))

        attn = layer.self_attn
        for name in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm"):
            submodule = getattr(attn, name)

            def attn_part_hook(module: torch.nn.Module, args: tuple[Any, ...], output: Any, idx: int = layer_idx, op: str = name) -> None:
                add_capture(aggregates, f"layer_{idx:02d}.{op}", first_tensor(output), sample_cap)

            handles.append(submodule.register_forward_hook(attn_part_hook))

        def attn_hook(module: torch.nn.Module, args: tuple[Any, ...], output: Any, idx: int = layer_idx) -> None:
            add_capture(aggregates, f"layer_{idx:02d}.attention_out", first_tensor(output), sample_cap)

        handles.append(attn.register_forward_hook(attn_hook))

        mlp = layer.mlp
        for name in ("gate_proj", "up_proj"):
            submodule = getattr(mlp, name)

            def mlp_part_hook(module: torch.nn.Module, args: tuple[Any, ...], output: Any, idx: int = layer_idx, op: str = name) -> None:
                add_capture(aggregates, f"layer_{idx:02d}.{op}", first_tensor(output), sample_cap)

            handles.append(submodule.register_forward_hook(mlp_part_hook))

        def mlp_act_hook(module: torch.nn.Module, args: tuple[Any, ...], idx: int = layer_idx) -> None:
            add_capture(aggregates, f"layer_{idx:02d}.mlp_act", first_tensor(args), sample_cap)

        handles.append(mlp.down_proj.register_forward_pre_hook(mlp_act_hook))

        def mlp_out_hook(module: torch.nn.Module, args: tuple[Any, ...], output: Any, idx: int = layer_idx) -> None:
            add_capture(aggregates, f"layer_{idx:02d}.mlp_out", first_tensor(output), sample_cap)

        handles.append(mlp.register_forward_hook(mlp_out_hook))

        def down_hook(module: torch.nn.Module, args: tuple[Any, ...], output: Any, idx: int = layer_idx) -> None:
            add_capture(aggregates, f"layer_{idx:02d}.down_proj", first_tensor(output), sample_cap)

        handles.append(mlp.down_proj.register_forward_hook(down_hook))

    return handles


def aggregate_rows(rows: list[dict[str, Any]], field_name: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row[field_name], []).append(row)
    output: list[dict[str, Any]] = []
    for group, items in sorted(grouped.items()):
        valid = [item for item in items if item["metrics"].get("n_values", 0) > 0]
        if not valid:
            continue
        weights = np.asarray([item["metrics"]["n_values"] for item in valid], dtype=np.float64)
        total = float(weights.sum())
        sample_total = float(sum(item["metrics"].get("sample_n", 0) for item in valid))

        def weighted(name: str) -> float | None:
            vals = [item["metrics"].get(name) for item in valid]
            if any(value is None for value in vals):
                return None
            return float(np.average(np.asarray(vals, dtype=np.float64), weights=weights))

        ada = [item["adacode"]["contiguous_opt"] for item in valid]
        output.append({
            field_name: group,
            "n_keys": len(valid),
            "n_values": int(total),
            "exp_entropy_bits": weighted("exp_entropy_bits"),
            "zero_ratio": weighted("zero_ratio"),
            "range7_coverage": weighted("range7_coverage"),
            "adjacent_cosine_mean": weighted("adjacent_cosine_mean"),
            "adjacent_delta_mean": weighted("adjacent_delta_mean"),
            "adacode_sample_n": int(sample_total),
            "adacode_compression_ratio_weighted": float(2.0 * sample_total / sum(item["adacode"]["contiguous_opt"]["compressed_bytes"] for item in valid)),
            "adacode_compressed_over_raw_weighted": float(sum(item["adacode"]["contiguous_opt"]["compressed_bytes"] for item in valid) / (2.0 * sample_total)),
            "raw_fallback_keys": int(sum(1 for item in valid if item["adacode"]["contiguous_opt"]["raw_fallback"])),
            "mean_nbits": float(np.average([entry["nbits"] for entry in ada], weights=weights)),
        })
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/tmp/qwen3-0.6b")
    parser.add_argument("--output", default="results/qwen3_0p6b_activation_adacode.json")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    parser.add_argument("--max-prompts", type=int, default=len(PROMPTS))
    parser.add_argument("--max-prompt-tokens", type=int, default=96)
    parser.add_argument("--sample-cap", type=int, default=32768)
    args = parser.parse_args()

    device = "mps" if args.device == "auto" and torch.backends.mps.is_available() else args.device
    if device == "auto":
        device = "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    forward_dtype = torch.bfloat16 if device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=forward_dtype)
    model.eval().to(device)

    aggregates: dict[str, Aggregate] = {}
    handles = build_hooks(model, aggregates, args.sample_cap)
    used_prompts = PROMPTS[: max(1, min(args.max_prompts, len(PROMPTS)))]
    with torch.inference_mode():
        for prompt in used_prompts:
            encoded = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_prompt_tokens,
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            model(**encoded, use_cache=False)
    for handle in handles:
        handle.remove()

    rows: list[dict[str, Any]] = []
    for key, agg in sorted(aggregates.items()):
        layer_name, op = key.split(".", 1)
        metrics = agg.summary()
        adacode = evaluate_adacode(agg.sample) if agg.sample.size else {}
        rows.append({
            "key": key,
            "layer": int(layer_name.split("_")[1]),
            "operator": op,
            "metrics": metrics,
            "adacode": adacode,
        })

    result = {
        "model_dir": str(args.model_dir),
        "model_type": model.config.model_type,
        "num_layers": int(model.config.num_hidden_layers),
        "hidden_size": int(model.config.hidden_size),
        "intermediate_size": int(model.config.intermediate_size),
        "device": device,
        "dtype_for_forward": str(forward_dtype).replace("torch.", ""),
        "activation_analysis_dtype": "bfloat16",
        "prompts": used_prompts,
        "sample_cap_per_key": args.sample_cap,
        "rows": rows,
        "by_operator": aggregate_rows(rows, "operator"),
        "by_layer": aggregate_rows(rows, "layer"),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {output}")
    print(f"Captured {len(rows)} layer/operator keys on {len(used_prompts)} prompts")
    print("operator | n_keys | H(exp) | zero | adj_cos | AdaCode CR | raw-fallback")
    for row in result["by_operator"]:
        print(
            f"{row['operator']} | {row['n_keys']} | {row['exp_entropy_bits']:.3f} | "
            f"{row['zero_ratio']:.4f} | {row['adjacent_cosine_mean']!s} | "
            f"{row['adacode_compression_ratio_weighted']:.3f}x | {row['raw_fallback_keys']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
