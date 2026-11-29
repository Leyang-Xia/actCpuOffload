"""JSONL schema for WP1 activation statistics and lifecycle traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class ActivationRecord:
    """Single saved/offloaded activation tensor observation."""

    tensor_id: str
    step: int
    layer_idx: int
    op_type: str
    microbatch_id: int
    rank: int
    numa_node: int
    shape: list[int]
    dtype: str
    raw_bytes: int
    compressed_bytes: int
    allocated_bytes: int
    t_produce_ms: float
    t_offload_ms: float
    t_prefetch_ms: float
    t_need_ms: float
    t_free_ms: float
    exp_entropy: float
    range7_coverage: float
    zero_ratio: float
    codebook_version: int = 1

    @property
    def lifetime_ms(self) -> float:
        return max(0.0, self.t_need_ms - self.t_offload_ms)

    @property
    def compression_ratio(self) -> float:
        return (self.raw_bytes / self.compressed_bytes) if self.compressed_bytes > 0 else 1.0

    @property
    def partition_key(self) -> tuple[int, str]:
        return (self.layer_idx, self.op_type)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActivationRecord:
        return cls(**data)


@dataclass
class LifecycleTrace:
    """Collection of ActivationRecords plus capture/simulation metadata."""

    metadata: dict[str, Any] = field(default_factory=dict)
    records: list[ActivationRecord] = field(default_factory=list)


def save_jsonl(trace: LifecycleTrace, path: str | Path) -> Path:
    """Persist LifecycleTrace as JSON Lines (line 0 = metadata, lines 1..N = records)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"_type": "metadata", **trace.metadata}) + "\n")
        for rec in trace.records:
            fh.write(json.dumps({"_type": "record", **rec.to_dict()}) + "\n")
    return out_path


def load_jsonl(path: str | Path) -> LifecycleTrace:
    """Load LifecycleTrace from a JSON Lines file."""
    in_path = Path(path)
    metadata: dict[str, Any] = {}
    records: list[ActivationRecord] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rec_type = obj.pop("_type", "record")
            if rec_type == "metadata":
                metadata = obj
            else:
                records.append(ActivationRecord.from_dict(obj))
    return LifecycleTrace(metadata=metadata, records=records)
