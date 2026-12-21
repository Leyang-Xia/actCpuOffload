# 昇腾 910B + 鲲鹏 ARM64 MindSpeed MM SwapCore 迁移架构设计

> **核心定位**：本文档定义 `actCpuOffload` 从原 **x86/CUDA/Megatron-Core FGAO** 路径向 **Kunpeng 920 ARM64-NEON + 8× Ascend 910B CANN (`torch_npu`) + MindSpeed MM FSDP2 SwapCore** 迁移的技术架构、模块边界、四文件最小侵入接线蓝图、六态机与内存所有权不变量，以及 Phase A → Phase B 演进路线。
>
> **数据口径声明**：截至本次迁移文档编写时，仓库尚未完成昇腾 910B 真机训练测量。文中出现的 Qwen3-VL 8B 张量尺寸（`36` 语言层 × `1024` × `4096` × `2 B` = `8 MiB/层` = `288 MiB/rank` = `2.25 GiB / 8 ranks`）与平台建模 JSON（[kunpeng_910b_8npu_host.json](../../configs/platforms/kunpeng_910b_8npu_host.json)）均属**设计容量估算与建模假设参数**，所有实测性能以 Stage 1–3 真机运行输出为准。

---

## 1. 硬件与软件栈迁移总图

### 1.1 原架构与昇腾目标栈对比

| 维度 | 原路径（x86 / CUDA / Megatron FGAO） | 目标路径（Kunpeng ARM64 / 910B / MindSpeed MM） |
|---|---|---|
| **Host CPU 与 SIMD** | x86_64（`x86-AVX2` / `x86-SSSE3`） | Kunpeng 920 ARM64（`ARM64-NEON`，可选 `-mcpu=native`） |
| **加速卡与运行时** | NVIDIA GPU + CUDA PyTorch（`torch.cuda`） | 8× Ascend 910B + CANN + `torch_npu`（`torch.npu`） |
| **设备后端抽象** | `_CudaRuntimeBackend` 硬编码 CUDA 原语 | [device_backend.py](../../src/act_cpu_offload/offload/device_backend.py) 统一 `AscendNpuRuntimeBackend` 与 `_CudaRuntimeBackend` |
| **训练框架与卸载钩子** | Megatron-Core FGAO（[megatron_fgao.py](../../src/act_cpu_offload/offload/megatron_fgao.py)）及 `saved_tensors_hooks` | MindSpeed MM FSDP2（`NON_MEGATRON=true`）`act_stash` + `SwapCore`（`feature_args.py` / `swap_manager.py` / `slab_arena.py` / `swap_core.py`） |
| **主机存储组织** | `PinnedStagingPool` + C++ `SharedArenaPool`（`NativeHostStore`） | Phase A：`RefSlabArena`（`null` 按需 / `2048` MiB 标准块）+ `cpu_bytes`；Phase B：兼容切入 `native_arena` |
| **平台容量建模配置** | [h100_8gpu_host.json](../../configs/platforms/h100_8gpu_host.json) | [kunpeng_910b_8npu_host.json](../../configs/platforms/kunpeng_910b_8npu_host.json)（`kunpeng920_ascend910b_8npu`：8 NPUs, 128 cores, 1024 GiB DRAM，设计建模参数） |

### 1.2 昇腾端到端数据面与控制面总图

```mermaid
flowchart LR
    subgraph NPU["Ascend 910B NPU 侧 (torch_npu)"]
        F["前向保存激活 (BF16 / Strided / Non-zero Offset)"]
        W["compute_storage_window (512B 对齐窗口) + extract_window_u8_view"]
        D2H["D2H DMA Stream (copy_async + record_event)"]
        H2D["H2D DMA Stream + restore_tensor_view (as_strided)"]
        F --> W --> D2H
    end

    subgraph SYNC["主机同步与状态机控制 (SwapHandle)"]
        ST["SwapState: HBM_ONLY -> D2H_IN_PROGRESS -> DDR_ONLY -> H2D_IN_PROGRESS -> REPLICATED -> EMPTY"]
        HS["host_synchronize_event (必须主机阻塞等待 DMA 完成)"]
        D2H --> HS --> ST
    end

    subgraph HOST["Kunpeng 920 ARM64 Host 内存与编解码"]
        ARENA["RefSlabArena (slab_size_mb: null 按需 | 2048 标准块)"]
        CODEC["SwapCoreAdaCodeCodec (ARM64-NEON, resolve_rank_safe_threads)"]
        GATE{"净节省准入判定 (allocated + meta <= raw * (1 - ratio))"}
        CPU_BYTES["CompressedBlock (cpu_bytes 模式: Python bytearray + 复用 scratch)"]
        NAT_ARENA["CompressedBlock (native_arena 模式: NativeHostStore / SharedArenaPool)"]
        FB["回退路径 (fallback_unsupported / insufficient_saving / error)"]
        ST --> ARENA --> CODEC --> GATE
        GATE -- "通过" --> CPU_BYTES
        GATE -- "通过" --> NAT_ARENA
        GATE -- "未通过" --> FB
    end

    CPU_BYTES --> H2D_STAGE["h2d_staging_slot 瞬态锁页缓冲"]
    NAT_ARENA --> H2D_STAGE
    FB --> H2D_STAGE
    H2D_STAGE --> H2D --> H2D_REL["host_synchronize_event 后释放 h2d_staging_slot"]
```

### 1.3 Qwen3-VL 8B 容量设计与主机平台建模基准

为在进入真机实验前对齐内存与带宽量级，本迁移工程采用以下**理论估算值（非真机实测）**：

- **语言模型激活参考切片（设计估算）**：按 `36` 个语言层、单层输出截面 `1024 × 4096 × 2 B`（BF16）估算：
  - 单层窗口约 `8 MiB`（`8,388,608 B`）；
  - 单 rank 36 层合计约 `288 MiB/rank`；
  - 8 卡合计激活参考截面约 `2.25 GiB / 8 ranks`（实际训练随序列长度、Micro-Batch、Vision Encoder 与重计算策略按比例变化）。
- **主机硬件建模档案（[kunpeng_910b_8npu_host.json](../../configs/platforms/kunpeng_910b_8npu_host.json)）**：
  - `name`: `"kunpeng920_ascend910b_8npu"`
  - `num_gpus`: `8`（沿用平台 JSON Schema 字段表达 8 NPU）
  - `cpu_cores`: `128`，`dram_capacity_gb`: `1024.0`，`dram_bw_gbps`: `300.0`
  - `pcie_d2h_gbps`: `24.0`，`pcie_h2d_gbps`: `24.0`
  - `enc_gbps_per_core`: `1.8`，`dec_gbps_per_core`: `2.5`
  - `staging_budget_gb`: `4.0`，`pool_metadata_ratio`: `0.05`

---

## 2. 仓库现有可复用资产与本次新增模块矩阵

### 2.1 现有可复用底层资产（无需重写位流或调度器）

| 现有文件 | 核心符号与机制 | 在昇腾迁移中的复用方式 |
|---|---|---|
| [native/include/act_codec/adacode.hpp](../../native/include/act_codec/adacode.hpp)<br>[native/src/adacode.cpp](../../native/src/adacode.cpp) | ADAC v1 帧格式、`__aarch64__` 下的 `ACT_CODEC_USE_NEON`（`<arm_neon.h>`）、`simd_backend_name()` 返回 `"ARM64-NEON"`、`fit_prior_sampled` / 1-Pass 编码 | 直接在 Kunpeng 920 ARM64 编译为 `"ARM64-NEON"` 原生库，保持 100% Bit-Exact 与 ADAC v1 线格式一致 |
| [native/src/adacode_capi.cpp](../../native/src/adacode_capi.cpp) | `actc_simd_backend`、`actc_fit_prior_sampled`、`actc_encode_with_prior`、`actc_decode_ex` | 通过 `NativeAdaCodeCodec.encode_ptr_into` / `decode_ptr_into` 零拷贝指针调用 |
| [native/include/act_codec/runtime.hpp](../../native/include/act_codec/runtime.hpp)<br>[native/src/runtime.cpp](../../native/src/runtime.cpp)<br>[native_runtime.py](../../src/act_cpu_offload/codecs/native_runtime.py) | C++17 `SharedArenaPool`、`NativeHostStore`（`encode_sync`、`decode_sync`、`free_slot`、`stats`） | 支撑 `SwapCodecConfig.storage_mode == "native_arena"`，实现 C++ 侧分块压缩池与 Arena 统计 |
| [pinned_staging.py](../../src/act_cpu_offload/offload/pinned_staging.py)<br>[async_pipeline.py](../../src/act_cpu_offload/offload/async_pipeline.py)<br>[chunk_session.py](../../src/act_cpu_offload/offload/chunk_session.py) | `PinnedStagingPool`、`PriorityWorkerPool`、`CompressedHostStore` | 供独立 5 模式基准与后续 Phase B 异步流水线复用 |

### 2.2 本次昇腾迁移新增与更新模块矩阵

| 类别 | 文件路径 | 新增 / 更新的关键符号与契约 |
|---|---|---|
| **Native 与打包可移植性** | [native/CMakeLists.txt](../../native/CMakeLists.txt) | 新增 `ACT_CODEC_ENABLE_MARCH_NATIVE` 选项（默认 `OFF`；开启且非 MSVC 时对 ARM64 注入 `-mcpu=native`，对 x86_64 注入 `-march=native`） |
| **Native 与打包可移植性** | [native_adacode.py](../../src/act_cpu_offload/codecs/native_adacode.py) | 优先检查 `ACT_CODEC_LIB_PATH`（支持目录或 `.so`/`.dylib` 文件路径）；新增 `reset_library_cache()` 同步重置 `_LIB` 与 `native_runtime._RUNTIME_BOUND`；保留 `NativeAdaCodeCodec`（含 `fit_prior_sampled`、`encode_ptr_into`、`decode_ptr_into`） |
| **Native 与打包可移植性** | [pyproject.toml](../../pyproject.toml) | 下调 `requires-python = ">=3.10"`，适配常见昇腾 CANN 容器 Python 3.10 环境 |
| **Native 与打包可移植性** | [kunpeng_910b_8npu_host.json](../../configs/platforms/kunpeng_910b_8npu_host.json) | 新增 Kunpeng 920 + 8× Ascend 910B 主机平台参数档案（`kunpeng920_ascend910b_8npu`） |
| **设备后端抽象** | [device_backend.py](../../src/act_cpu_offload/offload/device_backend.py) | `is_npu_available`、`resolve_device_type`、`resolve_device_backend`、`AscendNpuRuntimeBackend`（含显式 `host_synchronize_event`）、`device_memory_stats`、`get_process_rss_bytes` |
| **现有 Offload 兼容升级** | [cuda_adacode.py](../../src/act_cpu_offload/offload/cuda_adacode.py)<br>[async_cuda_adacode.py](../../src/act_cpu_offload/offload/async_cuda_adacode.py)<br>[megatron_fgao.py](../../src/act_cpu_offload/offload/megatron_fgao.py)<br>[offload/\_\_init\_\_.py](../../src/act_cpu_offload/offload/__init__.py) | `CudaAdaCodeOffload` 与 `AsyncCudaAdaCodeOffload` 支持 `device_type="auto"\|"npu"\|"cuda"`；`_CudaRuntimeBackend` 对称补充 `default_device_type = "cuda"` 与 `host_synchronize_event`；`MegatronFGAOAdaCodeAdapter` 改用 `getattr(backend, "default_device_type", "cuda")` |
| **Ascend SwapCore 参考运行时** | [ascend/layout.py](../../src/act_cpu_offload/ascend/layout.py) | `TensorLayoutDesc`、`compute_storage_window`（512B 对齐）、`extract_window_u8_view`、`restore_tensor_view` |
| **Ascend SwapCore 参考运行时** | [ascend/swap_codec.py](../../src/act_cpu_offload/ascend/swap_codec.py) | `CompressionOutcome`、`resolve_rank_safe_threads`、`SwapCodecConfig`、`CompressedBlock`、`SwapCoreAdaCodeCodec`（`compress_window`、`decompress_into_window`、`release_block`、`mark_step_end`、`stats`、`close`） |
| **Ascend SwapCore 参考运行时** | [ascend/swap_core_sim.py](../../src/act_cpu_offload/ascend/swap_core_sim.py)<br>[ascend/\_\_init\_\_.py](../../src/act_cpu_offload/ascend/__init__.py) | `SwapState`、`RefSlabArena`（`slab_size_mb=None` vs `2048`）、`RefSwapHandle`、`RefSwapCache`、`RefSwapManager`、`RefActStashHooks` |
| **昇腾实验套件** | [experiments/ascend_qwen3vl_swapcore/](../../experiments/ascend_qwen3vl_swapcore/README.md) | 4 份 A/B 配置 overlay YAML + 5 个阶段化验证/巡检/基准/解析脚本（`00`–`04`） |

---

## 3. MindSpeed MM SwapCore 四文件最小侵入改造蓝图

### 3.1 为何采用双仓隔离 + AST 巡检对齐，而非整仓 Fork 或死板行号 Patch？

- **双仓隔离与补丁同步套件**：不要把 `MindSpeed-MM` 整仓 vendor/fork 进 `actCpuOffload`。我们已针对与内网快照完全一致的上游提交 `MindSpeed-MM@2b5ed5484eee3578e917ce5002d69461e9c3dc43` 直接完成四文件集成与新增 UT，并封装进 [mindspeed_mm_patch/](../../experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py)（含 `mindspeed_mm_swapcore_adacode.patch`、`manifest.json` SHA-256 清单与一键 `--status`/`--check`/`--apply`/`--revert`/`--merge-config` 工具）。内网无需再手工编辑四文件，只需同步执行即可；版本漂移时可通过 `--allow-drift`（3-way）或上报 `--status` 处理。
- **AST 巡检优先**：内网容器中的 `MindSpeed-MM` 往往来自特定分支、镜像快照或补丁基线，其 `swap_core.py`、`slab_arena.py`、`swap_manager.py`、`act_stash.py`、`apply_features.py` 与 `feature_args.py` 的代码行号、枚举命名与辅助函数签名极易存在微调。如果直接依赖固定行号的 `git apply` 补丁：

1. 一旦上下文差 1–2 行，补丁直接冲突甚至错位插进错误分支；
2. 难以第一时间发现目标版本里 `SwapHandle` 状态集合、`_wait_d2h` 是否仅做设备流同步、或 `SlabArena` 与 `SwapPlanConfig` 的真实默认定义。

因此，本方案强制采用 **“先 AST 巡检、再按精确符号接线”** 的工程范式：先运行 [02_inspect_mindspeed_mm.py](../../experiments/ascend_qwen3vl_swapcore/scripts/02_inspect_mindspeed_mm.py)（使用 Python `ast` 解析上述 6 个源码文件及 `tests/ut_fsdp/features/memory/{test_swap_core.py,test_slab_preallocation.py,test_act_stash.py}`），导出精确类/方法签名、起止行号与 `SwapHandle` 状态枚举后再对齐接线，同时在 [swap_core_sim.py](../../src/act_cpu_offload/ascend/swap_core_sim.py) 中提供完整可执行参考实现作为行为对照基线。

> **内网 Stage 2.1 AST 审计实证摘要（已与真实上传快照对齐）**：
> - `feature_args.py`：`SwapPlanConfig`（L26–97）默认 `capacity_mb=1024.0`、`enable_prefetch=True`、`cpu_arena_slab_size_mb: Optional[float] = 2048.0`，且上游已内建有损 `quantizer` 管线（`SwapHandle.quantizer/meta`、`QuantizerPlan`）与 transition-graph chain prefetch（说明 Phase B 异步化重点是“编解码与预解码异步”，而非从零搭预取）；
> - `slab_arena.py`：`_DMA_ALIGN=512`，DDR 中间层为 frozen `TensorBuffer`（`slab_slice`、`restored`、`store_from`、`prepare_landing`、`load_into`），底层签名是 `SlabArena.__init__(slab_size_bytes: int = 50_000_000)`（L174）；`None` 按需模式在配置层，由 `SwapManager.get_cache()`（L67–77）映射到 `SlabArena.on_demand()`；
> - `swap_manager.py`：步末入口为 `SwapManager.step_end() -> cache.clear()`（L101–104）；
> - `swap_core.py`：`SwapState` 六态完备，`_wait_d2h`（L203–222）确认为纯设备流同步（`event.wait(stream)`），无主机同步。

### 3.2 四文件最小侵入改造与 `swap_core_sim.py` 对照表

| MindSpeed MM 目标文件 | 最小侵入改造职责（已对齐 Stage 2.1 真实 API） | 参考实现对照（[ascend/](../../src/act_cpu_offload/ascend/__init__.py)） | 关键检查点与强制约束（Stage 2.2） |
|---|---|---|---|
| **`feature_args.py`** | 在 `SwapPlanConfig` 新增 `CpuCompressionConfig`（默认 `None`/关闭），并保留 `cpu_arena_slab_size_mb: Optional[float] = 2048.0`；YAML 层级必须放在 **`features.swap_plan.cpu_compression`**（与 `activation_offload_plan` 同级！） | `SwapCodecConfig.from_dict()` | `FeatureArguments` 校验拒绝 `cpu_compression.enabled=True` 与有损 `activation_offload_plan.quantizer` 或 `op_replay_scopes[*].quantizer` 共存；对默认 `capacity_mb=1024.0` / `enable_prefetch=True` 发告警 |
| **`swap_manager.py`** | 在 `get_cache()` 懒加载 `SwapCoreAdaCodeCodec` 并注入 `SwapCache(codec=...)`，保留 `cpu_arena_slab_size_mb=None` → `SlabArena.on_demand()` | `RefSwapManager` / `RefSwapCache` | `step_end()` 严格按 **`cache.clear()` → `codec.mark_step_end()` → 输出 `SWAPCORE_METRICS: {...}` JSON** 顺序执行；`close()` 幂等释放 |
| **`slab_arena.py`** | 保留 `SlabArena.__init__(slab_size_bytes=...)` 签名；新增纯值 `TensorBufferLayout`、`TensorBuffer.extract_layout()`、`SlabArena.allocate_for_layout()` 以及 `peak_total_capacity`/`peak_active_used` | `RefSlabArena` + `TensorLayoutDesc` | **严禁**保留 `TensorBuffer` / `TensorBuffer.restored` 引用（防 `on_demand()` 锁页引用泄漏）；**严禁**将压缩后 DDR 字节混记进 `SlabArena.stats()`（双账本严格分离） |
| **`swap_core.py`** | 保持 `swap_out()` 异步进入 `D2H_IN_PROGRESS`；在 **`_wait_d2h(compress=True)`** 中补 `_host_sync_event(_d2h_event)` 后调用 `compress_window()` 并立即 `_free_cpu_buf()`；`swap_in()` / `_wait_h2d()` 走临时 `_h2d_staging_buf` + `_host_sync_event(_h2d_event)` 释槽并保留 `_compressed_block`；补齐 `get()`、`consume()`/`clear()`（`compress=False` + 同步）与异常回滚 | `RefSwapHandle` + `layout.py` + `swap_codec.py` | 调用 `compress_window(slab_slice, orig_dtype=layout.dtype, ...)` 显式传原激活 dtype（`slab_slice` 已保留原 dtype）；`codec=None` 时零额外 `_host_sync_event` 调用以 100% 兼容上游 `_SpyEvent` |

---

## 4. 核心工程设计细节与必避深坑

### 4.1 `SwapHandle` 六态机转换表 & 资源所有权不变量

[swap_core_sim.py](../../src/act_cpu_offload/ascend/swap_core_sim.py) 定义的 `SwapState` 六个状态严格对应激活张量在 NPU HBM 与 Host DDR 之间的完整生命周期：

```mermaid
stateDiagram-v2
    [*] --> HBM_ONLY : put 初始化
    HBM_ONLY --> D2H_IN_PROGRESS : 发起 copy_async D2H 到 pinned_slot
    D2H_IN_PROGRESS --> DDR_ONLY : complete_d2h 主机同步 + 压缩释放 pinned_slot + 丢弃 NPU 引用
    D2H_IN_PROGRESS --> EMPTY : consume 命中在途 D2H 快捷路径
    DDR_ONLY --> H2D_IN_PROGRESS : swap_in 解压到 h2d_staging_slot 并异步 H2D
    H2D_IN_PROGRESS --> REPLICATED : 主机同步释放 h2d_staging_slot 并保留 compressed_block
    REPLICATED --> DDR_ONLY : evict_from_replicated 无拷贝再驱逐
    REPLICATED --> EMPTY : consume 交付张量并清理
    HBM_ONLY --> EMPTY : clear 幂等清理
    DDR_ONLY --> EMPTY : clear 幂等清理
    H2D_IN_PROGRESS --> EMPTY : clear 等待或回收后幂等清理
    EMPTY --> [*]
```

#### 六态转换与资源所有权全表

| 当前状态 | 触发操作 | 关键同步与编解码动作 | 下一状态 | NPU 引用 | `pinned_slot` | `compressed_block` | `h2d_staging_slot` |
|---|---|---|---|---|---|---|---|
| `HBM_ONLY` | 发起卸载 D2H | `compute_storage_window` → 分配 `pinned_slot` → D2H `copy_async` + `record_event` | `D2H_IN_PROGRESS` | 持有 | **持有** | 无 | 无 |
| `D2H_IN_PROGRESS` | `complete_d2h()` | **`host_synchronize_event(d2h_event)`** → `compress_window()` → 立即释放 `pinned_slot` → 丢弃 NPU 引用 | `DDR_ONLY` | 无 | **已释放** | **持有**（若成功；否则回退保留未压缩槽） | 无 |
| `D2H_IN_PROGRESS` | `consume()`（在途快捷路径） | **`host_synchronize_event(d2h_event)`** → 释放 `pinned_slot` → **跳过压缩与 H2D** 直接返回/交付 | `EMPTY` | 交付消费 | **已释放** | 无 | 无 |
| `DDR_ONLY` | `swap_in()` | 分配 `h2d_staging_slot` → `decompress_into_window()` → 分配目标设备缓冲 → H2D `copy_async` + `record_event` | `H2D_IN_PROGRESS` | 写入中 | 无 | **持有**（瞬态共存） | **持有**（瞬态共存） |
| `H2D_IN_PROGRESS` | 完成 H2D / 到达 `REPLICATED` | **`host_synchronize_event(h2d_event)`** → 释放 `h2d_staging_slot` → `restore_tensor_view()` | `REPLICATED` | **持有** | 无 | **保留**（供再驱逐） | **已释放** |
| `REPLICATED` | `evict_from_replicated()` | 直接丢弃 NPU 张量引用，**零 D2H、零 CPU 重编码** | `DDR_ONLY` | 无 | 无 | **保留** | 无 |
| `REPLICATED` / `HBM_ONLY` / `DDR_ONLY` | `consume()` / `pop()` | 消费张量后幂等清理剩余 Host 资源 | `EMPTY` | 交付消费 | 已释放 | 已释放（`release_block`） | 已释放 |
| 任意状态 | `clear()` | 幂等同步并释放所有尚存 `pinned_slot` / `h2d_staging_slot` / `compressed_block` | `EMPTY` | 无 | 无 | 无 | 无 |

> **1. 压缩率口径（死限制）**：本文件与全仓库统一使用 **$\text{压缩率} = (1 - \text{压后大小} / \text{压前大小}) \times 100\%$**（无压缩记 `0.00%`，膨胀记负值；见 [AGENTS.md](../../AGENTS.md)）。
> **2. 资源所有权铁律（Ownership Invariants）**：
> 1. **原始锁页槽位 `pinned_slot` 与压缩块 `compressed_block` 绝不共存**：压缩成功返回 `CompressedBlock` 的同一临界区（或紧随其后）必须立即归还 `pinned_slot`；若允许两者同时存活，峰值 Host 内存不降反升（$(2 - p)D$）。
> 2. **仅 `H2D_IN_PROGRESS` 阶段允许 `h2d_staging_slot` 与 `compressed_block` 瞬态共存**：必须在 H2D DMA 完成并经主机侧同步后立刻释放 `h2d_staging_slot`，保留 `compressed_block` 以支持后续可能的 `REPLICATED -> DDR_ONLY` 无拷贝再驱逐；直到 `consume()` 或 `clear()` 才调用 `release_block()` 释放 `compressed_block`。

---

### 4.2 纯值 `TensorLayoutDesc` 与 512B 对齐存储窗口切片/恢复

真实训练激活（如 QKV Split、Transpose View、Slice）常具有非连续 `stride` 或非零 `storage_offset`。直接对 `tensor` 指针做平面拷贝会漏元素、越界或破坏共享存储视图。为此，[layout.py](../../src/act_cpu_offload/ascend/layout.py) 采用以下纯值窗口机制：

1. **`TensorLayoutDesc` 纯值不可变不变量**：
   - 使用 `@dataclass(frozen=True)`，仅保存纯标量/元组元数据：`device_type`、`device_index`、`dtype_name`、`shape`、`stride`、`element_size`、`window_bytes`、`window_byte_offset`、`relative_element_offset`、`alignment_bytes = 512`；
   - 提供 `resolve_dtype()`、`resolve_device()`、`estimated_metadata_bytes()`、`as_dict()`；
   - **严禁持有原始 `Tensor`、`untyped_storage()` 或 `Slab` 引用**，否则原张量 HBM 显存永远无法随释放回收。
2. **`compute_storage_window(tensor, *, alignment_bytes=512)`**：
   - 按 `storage_offset` 与正步长计算张量所有可达元素的最小/最大字节跨度，向外对齐至 512B 边界 `[win_start_byte, win_end_byte)`（兼容连续 BF16、strided/transposed view、非零 `storage_offset` 与零元素张量）；
   - 计算 `relative_element_offset = (tensor.storage_offset() * element_size - win_start_byte) // element_size`，并断言整除性（对齐字节 `512` 为 `element_size=2` 的整数倍，保障绝对字节对齐可无损换算为元素偏移）。
3. **零拷贝提取与视图还原**：
   - 打包侧：`extract_window_u8_view(tensor, layout)` 返回 `tensor.untyped_storage()[layout.window_byte_offset : layout.window_byte_offset + layout.window_bytes]` 的 1D `uint8` 视图，经 D2H 拷贝至 512B 对齐 `pinned_slot`；
   - 恢复侧：H2D 将还原后的窗口字节拷入 NPU `flat_u8_device_buf` 后，`restore_tensor_view(flat_u8_device_buf, layout)` 将 `uint8` 视图解释为目标 `dtype` 并调用 `.as_strided(layout.shape, layout.stride, layout.relative_element_offset)`，100% 精确还原形状、步长、偏移与数值。

---

### 4.3 致命陷阱：主机侧同步 (`host_synchronize_event`) vs 设备流同步 (`_wait_d2h` / `stream.wait_event`)

这是跨设备卸载接入 CPU 压缩时最隐蔽、最致命的正确性陷阱：

- **设备流同步（`stream.wait_event(ev)`）不阻塞 CPU**：在 MindSpeed MM 或 PyTorch NPU/CUDA 中，诸如 `stream.wait_event(d2h_event)`（以及部分原语里仅面向设备流排队的 `_wait_d2h` 语义）只是在**设备端命令队列**插入依赖栅栏；CPU 主线程调用后**立刻返回**，此时 NPU DMA 引擎可能尚未把半个字节写入 Host `pinned_slot`！
- **CPU 编码前必须强制主机同步**：AdaCode 是在 Host CPU 上逐字节读取 `pinned_slot` 计算指数直方图与编码位流的，因此在 `compress_window()` 读取 `pinned_slot` 之前，**必须执行 `backend.host_synchronize_event(d2h_event)`（底层即 `event.synchronize()`）**，确保 DMA 写入已对 Host CPU 内存一致性域完全可见。
- **H2D 释放 `h2d_staging_slot` 前同样必须主机同步**：解压完成后 `copy_async(device_buf, h2d_staging_slot)` 只是把拷贝请求塞进 H2D Stream。若不记录 `h2d_event` 并经过 `backend.host_synchronize_event(h2d_event)` 就立即归还 `h2d_staging_slot`，下一层压缩或解压会瞬间覆写正在被 DMA 读取的锁页内存，导致不可预测的静默激活损坏。
- 为杜绝接口歧义，[device_backend.py](../../src/act_cpu_offload/offload/device_backend.py) 中的 `AscendNpuRuntimeBackend` 与 [async_cuda_adacode.py](../../src/act_cpu_offload/offload/async_cuda_adacode.py) 中的 `_CudaRuntimeBackend` 均显式提供 `host_synchronize_event(event)`，专门标识“阻塞等待 DMA 对 Host 侧安全可见/可释放”。

---

### 4.4 `capacity_mb: 0`、`enable_prefetch: false`、`cpu_arena_slab_size_mb: null` vs `2048 MiB` 整块归零复用陷阱

在 A/B 验证阶段（详见 [qwen3vl_8b_experiment_handbook.md](qwen3vl_8b_experiment_handbook.md)），配置策略有严格的因果剥离考虑：

1. **首轮为何强制 `capacity_mb: 0`、`enable_prefetch: false`、`cpu_arena_slab_size_mb: null`**：
   - `capacity_mb: 0`：强制所有可控激活真实进入卸载路径，不被 HBM 缓存命中配额掩盖压缩效果；
   - `enable_prefetch: false`：Phase A 先做同步穿刺定界，剥离异步预取时机波动，测出纯压缩收益与同步延迟上界；
   - `cpu_arena_slab_size_mb: null`：让 `RefSlabArena`（及 MindSpeed MM `SlabArena`）走**按需分配即释**模式，确保 `pinned_arena` 实时反映压缩释放后的真实工作集峰值，不被固定预分配大块遮蔽。
2. **默认 `2048 MiB` 标准块的“整块归零复用陷阱”（Exp 3 专测对象）**：
   - 在 `RefSlabArena(slab_size_mb=2048)`（与 MindSpeed MM 默认 2 GiB slab 设计一致）中，小/中张量通过 512B 对齐 bump 指针切分 2048 MiB 标准块（`std_slab`），释放时**仅递减该 slab 的引用计数（refcount）**——**在整块 slab 的 refcount 归零之前，中间释放留下的空洞绝不复用**；
   - 仅当整块 slab refcount 归零时，该标准 slab 才保留为可复用的空闲块（`idle_std_slab_count`）；而超过 `slab_size_bytes` 的巨型块（`huge_slab_count`）则在释放时立即归还系统；
   - **陷阱后果**：如果在 `D2H_IN_PROGRESS` / `H2D_IN_PROGRESS` 或回退逻辑中存在极少数生命周期较长的槽位未能及时释放，即便总活跃载荷仅剩几 MiB，也会把整个 `2048 MiB` slab 钉死无法归零复用，迫使后续分配继续申请新的 `2048 MiB` slab，导致主机 `total_capacity_bytes` 呈台阶式暴涨、掩盖甚至吞噬压缩省下的全部 DRAM！因此 Exp 3 专门使用 `qwen3vl_8b_stash_adacode_slab2g.overlay.yaml` 对比定位该效应。

---

### 4.5 `REPLICATED` 无拷贝再驱逐、`consume()` 在途直用与幂等 `clear()`

- **`REPLICATED` 无拷贝再驱逐（`evict_from_replicated`）**：当启用重复使用或重计算场景下某激活已被换入 NPU（状态 `REPLICATED`），若再次遇到 HBM 压力需驱逐该激活，由于 Host 侧仍保留着未释放的 `compressed_block`，状态机直接丢弃 NPU 端张量引用并切回 `DDR_ONLY`，**零 D2H 拷贝、零 CPU 编码**（计入 `re_evict_zero_copy_count`）。
- **`consume()` 命中在途 D2H 直用快捷路径**：当某层刚刚启动 D2H 卸载（尚处于 `D2H_IN_PROGRESS`）、随即在反向传播初期或相邻算子被 `consume()` 时，`RefSwapHandle.consume()` 直接等待 D2H 事件完成并立刻释放 `pinned_slot`，**彻底跳过 CPU 压缩与随后的 H2D 流程**（计入 `inflight_consume_shortcut_count`），避免“刚压缩完立刻解压”的纯浪费。
- **幂等 `clear()` 与 `release_block()`**：训练异常中断、梯度检查点重跑或步末统一清理都可能对同一个句柄重复触发 `clear()`，或多次触发 `SwapCoreAdaCodeCodec.release_block(block)`。二者均保证状态布尔守卫（如 `block.released` / `state == EMPTY`）下的严格幂等性，不重复释放槽位或二次递减引用计数。

---

### 4.6 四类压缩结果计数与基于实际分配字节的净节省准入

[swap_codec.py](../../src/act_cpu_offload/ascend/swap_codec.py) 将每次 `compress_window()` 调用划分为严格互斥的 4 类结果（`CompressionOutcome`）：

1. **`compressed`**：成功编码且通过净节省准入；
2. **`fallback_unsupported`**：输入非 `torch.bfloat16`、字节数小于 `min_tensor_bytes`（默认 `4096`）、或字节数为奇数；
3. **`fallback_insufficient_saving`**：底层触发 `raw_fallback`（`nbits == 0`），或压缩后未能达到净节省门槛；
4. **`fallback_error`**：编解码/指针/校验过程捕获异常，安全释放临时槽位、记录 `last_error` 并回退未压缩路径，绝不使训练崩溃。

**净节省准入判定公式**（严禁仅用裸 payload 长度欺骗准入）：

$$\neg \text{raw\_fallback} \;\land\; (\text{allocated\_bytes} + \text{metadata\_bytes}) \le \text{raw\_window\_bytes} \times (1 - \text{min\_net\_saving\_ratio}) \;\land\; (\text{raw\_window\_bytes} - \text{allocated\_bytes} - \text{metadata\_bytes}) \ge \text{min\_net\_saving\_bytes}$$

其中默认 `min_net_saving_ratio = 0.05`（至少净省 5%）、`min_net_saving_bytes = 0`；未达标时立刻调用底层释放（`free_slot` / 丢弃 `payload`）并返回 `(CompressionOutcome.FALLBACK_INSUFFICIENT_SAVING, None)`。在整网有效压缩率汇报（[04_parse_ab_results.py](../../experiments/ascend_qwen3vl_swapcore/scripts/04_parse_ab_results.py)）中，有效压缩率唯一定义为 $\left(1 - \frac{\text{allocated\_bytes} + \text{metadata\_bytes} + \text{raw\_fallback\_bytes}}{\text{raw\_bytes}}\right) \times 100\%$（无压缩为 `0.00%`，膨胀为负百分比；**压后分子必须计入 `allocated_bytes + metadata_bytes` 与回退未压缩字节之和**）。

---

### 4.7 Kunpeng 8 卡并发 `codec_threads`、`ACT_CODEC_LIB_PATH`、`glibc/libstdc++` ABI 与 Python 3.10+

1. **8 卡核数隔离（`resolve_rank_safe_threads`）**：在单机 8 卡 Kunpeng 920 上，若 8 个训练进程各自启动过多编码线程会立刻发生严重核争抢与 NUMA 跨节点带宽抖动。`resolve_rank_safe_threads(requested)` 规定：当显式配置 `requested > 0`（如 Phase A 强制 `codec_threads: 1`）时直接采用该值；当 `requested <= 0` 时读取 `LOCAL_WORLD_SIZE` / `WORLD_SIZE` 与 `os.cpu_count()`，按 `max(1, min(4, cpu_count // max(1, local_world_size) // 2))` 自动限流。
2. **`ACT_CODEC_LIB_PATH` 与缓存重置**：[native_adacode.py](../../src/act_cpu_offload/codecs/native_adacode.py) 在 `_candidate_libraries()` 首位检查 `ACT_CODEC_LIB_PATH`（支持指定目录或 `.so`/`.dylib` 文件绝对路径），其后依次回退至包同级目录与 `native/build/`；配合 `reset_library_cache()` 可清理 `_LIB` 与 `native_runtime._RUNTIME_BOUND` 状态。
3. **`glibc` / `libstdc++` ABI 注意事项**：**严禁将在其他发行版或宿主机直接编译的 `libact_codec.so` 盲目拷入 CANN 容器使用**，不同发行版间的 `GLIBCXX_*` 或 `GLIBC_*` 符号版本差异会导致 `ctypes.CDLL` 静默加载失败。必须在目标隔离 `dev` 容器内运行 [01_build_and_bench_native.sh](../../experiments/ascend_qwen3vl_swapcore/scripts/01_build_and_bench_native.sh) 就地编译。
4. **Python >= 3.10 兼容与无依赖安装**：[pyproject.toml](../../pyproject.toml) 已将 `requires-python` 放宽至 `">=3.10"`，且核心运行时不强制依赖第三方科学计算包，在 CANN 容器中执行 `pip install --no-deps -e .` 即可快速挂载而不破坏容器既有 `torch` / `torch_npu` 版本。

---

## 5. 两阶段演进路线：Phase A → Phase B

| 演进阶段 | 核心配置与路径 | 验证重点 | 进入下一阶段的门禁 |
|---|---|---|---|
| **Phase A（当前落地）：同步穿刺 `cpu_bytes`** | `storage_mode: cpu_bytes`<br>`codec_threads: 1`<br>`capacity_mb: 0`<br>`enable_prefetch: false`<br>`cpu_arena_slab_size_mb: null`（Exp 1/2）与 `2048`（Exp 3） | 1) 100% Bit-Exact（`max_abs_diff == 0.0`）与 Loss/Grad-Norm 对齐；<br>2) 实测真实 Qwen3-VL 8B 激活在 `ARM64-NEON` 下的净压缩率与 4 类结果分布；<br>3) 定量测量 `null` vs `2048` 主机峰值与同步步时增量 | 由 [04_parse_ab_results.py](../../experiments/ascend_qwen3vl_swapcore/scripts/04_parse_ab_results.py) 评估达到 Go/No-Go 标准（见 [实验手册 Stage 4](qwen3vl_8b_experiment_handbook.md)） |
| **Phase B（后续演进）：`native_arena` + 异步流水线预解码** | `storage_mode: native_arena`（`arena_chunk_bytes: 16777216`, `nt_store_policy: auto`）+<br>跨层/跨微批次两段式异步预解码（`enable_prefetch: true`） | 1) 消除 `cpu_bytes` 模式下 Python `bytearray` 分配/清零/切片与 GIL 串行；<br>2) 用 C++ `SharedArenaPool` 抑制碎片与大块归零滞留；<br>3) 后台提前解码至 `h2d_staging_slot`，将 CPU 编解码掩盖进前/反向计算与通信窗口 | 实测有效 DRAM 缩减达标且端到端稳态步时接近或优于未压缩异步基线 |

---

## 6. 关联文档

- 实操手册：[Qwen3-VL 8B MindSpeed MM SwapCore 实验手册（Stage 0–4）](qwen3vl_8b_experiment_handbook.md)
- 内网协作：[内网 DeepSeek 任务指令与标准化反馈协议](deepseek_handoff_and_feedback_protocol.md)
- 原生算法与 CUDA 参考架构：[背景与 AdaCode 算法分析](../design/background_and_algorithm.md) · [Megatron-Core FGAO 融合设计](../design/megatron_adacode_integration.md)
