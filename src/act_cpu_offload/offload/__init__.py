"""Runtime activation offload integrations."""

from .async_cuda_adacode import ASYNC_MODES, AsyncCudaAdaCodeOffload, AsyncOffloadStats
from .async_pipeline import (
    PRIORITY_DEMAND_DECODE,
    PRIORITY_ENCODE,
    PRIORITY_PREFETCH_DECODE,
    AsyncHandle,
    AsyncPipelineConfig,
    AsyncTelemetry,
    PrefetchScheduler,
    PriorityWorkerPool,
)
from .chunk_session import (
    CHUNK_MODES,
    ChunkCodecSession,
    CompressedHostStore,
    DeadlineAdmitController,
    WarmupCalibrationTable,
)
from .cuda_adacode import CudaAdaCodeOffload, OffloadStats
from .device_backend import (
    AscendNpuRuntimeBackend,
    device_memory_stats,
    get_process_rss_bytes,
    is_npu_available,
    resolve_device_backend,
    resolve_device_type,
)
from .megatron_fgao import (
    FGAO_MODES,
    MegatronFGAOAdaCodeAdapter,
    ensure_nvte_cpu_offload_v1,
    install_te_cpu_offload_stub,
    patch_megatron_fgao,
    resolve_megatron_fgao_module,
    validate_fgao_compatibility,
)
from .pinned_staging import PinnedBufferHandle, PinnedStagingPool

__all__ = [
    "ASYNC_MODES",
    "AscendNpuRuntimeBackend",
    "AsyncCudaAdaCodeOffload",
    "AsyncHandle",
    "AsyncOffloadStats",
    "AsyncPipelineConfig",
    "AsyncTelemetry",
    "CHUNK_MODES",
    "ChunkCodecSession",
    "CompressedHostStore",
    "CudaAdaCodeOffload",
    "DeadlineAdmitController",
    "FGAO_MODES",
    "MegatronFGAOAdaCodeAdapter",
    "OffloadStats",
    "PRIORITY_DEMAND_DECODE",
    "PRIORITY_ENCODE",
    "PRIORITY_PREFETCH_DECODE",
    "PinnedBufferHandle",
    "PinnedStagingPool",
    "PrefetchScheduler",
    "PriorityWorkerPool",
    "WarmupCalibrationTable",
    "device_memory_stats",
    "ensure_nvte_cpu_offload_v1",
    "get_process_rss_bytes",
    "install_te_cpu_offload_stub",
    "is_npu_available",
    "patch_megatron_fgao",
    "resolve_device_backend",
    "resolve_device_type",
    "resolve_megatron_fgao_module",
    "validate_fgao_compatibility",
]
