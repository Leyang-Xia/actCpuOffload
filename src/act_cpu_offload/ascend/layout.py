"""Pure-value storage window layout descriptors and zero-copy view helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TensorLayoutDesc:
    """Pure-value tensor view metadata holding zero tensor, storage, or slab references."""

    device_type: str
    device_index: int | None
    dtype_name: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    element_size: int
    window_bytes: int
    window_byte_offset: int
    relative_element_offset: int
    alignment_bytes: int = 512

    def resolve_dtype(self, torch_mod: Any = None) -> Any:
        """Resolve ``self.dtype_name`` against ``torch``."""
        if torch_mod is None:
            import torch as torch_mod
        name = str(self.dtype_name).split(".")[-1]
        dtype = getattr(torch_mod, name, None)
        if dtype is None:
            raise ValueError(f"Unsupported torch dtype {self.dtype_name!r}")
        return dtype

    def resolve_device(self, torch_mod: Any = None) -> Any:
        """Resolve ``(device_type, device_index)`` into a ``torch.device``."""
        if torch_mod is None:
            import torch as torch_mod
        if self.device_type == "cpu" or self.device_index is None:
            return torch_mod.device(self.device_type)
        return torch_mod.device(f"{self.device_type}:{int(self.device_index)}")

    def estimated_metadata_bytes(self) -> int:
        """Return deterministic estimated host metadata footprint in bytes."""
        return (
            128
            + 16 * len(self.shape)
            + 16 * len(self.stride)
            + len(self.device_type)
            + len(self.dtype_name)
        )

    def as_dict(self) -> dict[str, Any]:
        """Serialize descriptor fields to a JSON-safe dictionary."""
        return asdict(self)


def compute_storage_window(
    tensor: Any,
    *,
    alignment_bytes: int = 512,
) -> tuple[TensorLayoutDesc, int, int]:
    """Compute an aligned ``[win_start_byte, win_end_byte)`` window covering all reachable elements."""
    align = int(alignment_bytes)
    if align <= 0:
        raise ValueError(f"alignment_bytes must be positive, got {alignment_bytes}")

    shape = tuple(int(dim) for dim in tensor.shape)
    stride = tuple(int(st) for st in tensor.stride())
    if any(st < 0 for st in stride):
        raise ValueError(f"Negative strides are not supported, got {stride}")

    element_size = int(tensor.element_size())
    if element_size <= 0:
        raise ValueError(f"Invalid element_size={element_size}")

    dev = tensor.device
    device_type = str(dev.type)
    device_index = int(dev.index) if getattr(dev, "index", None) is not None else None
    dtype_name = str(tensor.dtype).split(".")[-1]
    numel = int(tensor.numel())

    if numel == 0:
        layout = TensorLayoutDesc(
            device_type=device_type,
            device_index=device_index,
            dtype_name=dtype_name,
            shape=shape,
            stride=stride,
            element_size=element_size,
            window_bytes=0,
            window_byte_offset=0,
            relative_element_offset=0,
            alignment_bytes=align,
        )
        return layout, 0, 0

    storage_offset = int(tensor.storage_offset())
    if storage_offset < 0:
        raise ValueError(f"Negative storage_offset is not supported, got {storage_offset}")

    max_elem = storage_offset + sum((dim - 1) * st for dim, st in zip(shape, stride))
    min_byte = storage_offset * element_size
    max_byte_excl = (max_elem + 1) * element_size

    win_start_byte = (min_byte // align) * align
    aligned_end = ((max_byte_excl + align - 1) // align) * align

    storage_nbytes = int(tensor.untyped_storage().nbytes())
    if aligned_end <= storage_nbytes:
        win_end_byte = aligned_end
    else:
        clamped_aligned = win_start_byte + ((storage_nbytes - win_start_byte) // element_size) * element_size
        win_end_byte = max(max_byte_excl, clamped_aligned)
        if win_end_byte > storage_nbytes:
            win_end_byte = storage_nbytes

    win_bytes = win_end_byte - win_start_byte
    byte_delta = min_byte - win_start_byte
    assert byte_delta >= 0 and (byte_delta % element_size) == 0, (
        f"Window start {win_start_byte} is not element-aligned for offset {storage_offset} "
        f"and element_size {element_size}"
    )
    relative_element_offset = byte_delta // element_size

    layout = TensorLayoutDesc(
        device_type=device_type,
        device_index=device_index,
        dtype_name=dtype_name,
        shape=shape,
        stride=stride,
        element_size=element_size,
        window_bytes=win_bytes,
        window_byte_offset=win_start_byte,
        relative_element_offset=relative_element_offset,
        alignment_bytes=align,
    )
    return layout, win_start_byte, win_bytes


def extract_window_u8_view(tensor: Any, layout: TensorLayoutDesc) -> Any:
    """Create a zero-copy 1D ``uint8`` tensor view of ``tensor``'s storage window."""
    import torch

    storage = tensor.untyped_storage()
    if layout.window_bytes == 0:
        return torch.empty(0, dtype=torch.uint8, device=tensor.device)
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage,
        layout.window_byte_offset,
        (layout.window_bytes,),
        (1,),
    )


def restore_tensor_view(flat_u8_device_buf: Any, layout: TensorLayoutDesc) -> Any:
    """Reconstruct a tensor with exact shape, stride, and offset from a 1D ``uint8`` window."""
    import torch

    if flat_u8_device_buf.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 buffer, got {flat_u8_device_buf.dtype}")
    if flat_u8_device_buf.ndim != 1:
        raise ValueError(f"Expected 1D buffer, got shape {tuple(flat_u8_device_buf.shape)}")
    if int(flat_u8_device_buf.numel()) < layout.window_bytes:
        raise ValueError(
            f"Buffer has {int(flat_u8_device_buf.numel())} bytes, expected >= {layout.window_bytes}"
        )

    dtype = layout.resolve_dtype(torch)
    if layout.window_bytes == 0:
        base = flat_u8_device_buf[:0].view(dtype)
        return base.as_strided(layout.shape, layout.stride, base.storage_offset())

    window_u8 = flat_u8_device_buf[: layout.window_bytes]
    typed = window_u8.view(dtype)
    return typed.as_strided(
        layout.shape,
        layout.stride,
        int(typed.storage_offset()) + layout.relative_element_offset,
    )


__all__ = [
    "TensorLayoutDesc",
    "compute_storage_window",
    "extract_window_u8_view",
    "restore_tensor_view",
]
