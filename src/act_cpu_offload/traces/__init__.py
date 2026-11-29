"""WP1 activation trace schema, synthetic generator, and PyTorch capture hooks."""

from .pytorch_hook import ActivationTraceRecorder
from .schema import ActivationRecord, LifecycleTrace, load_jsonl, save_jsonl
from .synthetic import generate_lifecycle_trace, generate_synthetic_bf16_tensor

__all__ = [
    "ActivationRecord",
    "ActivationTraceRecorder",
    "LifecycleTrace",
    "generate_lifecycle_trace",
    "generate_synthetic_bf16_tensor",
    "load_jsonl",
    "save_jsonl",
]
