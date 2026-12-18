"""Ascend NPU MindSpeed MM SwapCore + AdaCode reference runtime package."""

from __future__ import annotations

from .layout import (
    TensorLayoutDesc,
    compute_storage_window,
    extract_window_u8_view,
    restore_tensor_view,
)
from .swap_codec import (
    CompressedBlock,
    CompressionOutcome,
    SwapCodecConfig,
    SwapCoreAdaCodeCodec,
    resolve_rank_safe_threads,
)
from .swap_core_sim import (
    RefActStashHooks,
    RefSlabArena,
    RefSwapCache,
    RefSwapHandle,
    RefSwapManager,
    SlabSlot,
    SwapState,
)

__all__ = [
    "CompressedBlock",
    "CompressionOutcome",
    "RefActStashHooks",
    "RefSlabArena",
    "RefSwapCache",
    "RefSwapHandle",
    "RefSwapManager",
    "SlabSlot",
    "SwapCodecConfig",
    "SwapCoreAdaCodeCodec",
    "SwapState",
    "TensorLayoutDesc",
    "compute_storage_window",
    "extract_window_u8_view",
    "resolve_rank_safe_threads",
    "restore_tensor_view",
]
