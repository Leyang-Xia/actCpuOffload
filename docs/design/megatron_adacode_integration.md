# Megatron-Core 细粒度激活卸载与 actCpuOffload (AdaCode) 融合技术设计文档

> **核心结论速览**：正面回答「是否引入 Megatron 并融合 actCpuOffload」——采用 **「内核提速先行 + 通用压缩存储抽象 + 首选接入 Megatron-Core FGAO」** 的三步走战略。
> 1. **必须先修内核再集成**：在当前 9800X3D + RTX 5070 Ti S2 基线（[phase0_phase1_evaluation.md](../reports/phase0_phase1_evaluation.md) 与 [s2_5070ti_baseline.json:293-377](../benchmarks/s2_5070ti_baseline.json#L293-L377)）中，端到端编码有效吞吐仅 **`0.266–0.281 GB/s/core`**（比 1×5070 Ti 全量流水隐藏需求低 **19×–30×**），直接套壳任何分布式框架都会被 CPU 严重阻塞；必须先在 Phase 0 消除 Python GIL 分配拷贝、C API `std::vector` 页错误与 `prior=nullptr` 2-Pass、`tls_scratch` 膨胀、`WorkerPool::call_mtx_` 全局锁、x86 RFO 写分配放大以及未去重/无池化损耗。
> 2. **用通用存储抽象解耦单卡开发与重型框架**：将宿主压缩池改造为框架无关的 `CompressedHostStore` / `ChunkCodecSession` 后端，单卡日常迭代不被分布式进程组和 Transformer Engine 源码构建绑死，同时可轻量适配 TE `cpu_offload` 与 TorchTitan `ActivationStore`。
> 3. **系统评测主战场锚定 Megatron-Core FGAO**：利用 `megatron/core/activation_policy/offload/` 原生 1F1B/VPP 微批次交错调度与 `OffloadTensorGroup` 语义边界，**不重写 1F1B 调度器**，仅在 `on_group_commit_forward` / `bulk_offload_group`（接缝 A：D2H 事件就绪解耦后按块分片提交编码）与 `pre_reload_last_layer` / `bulk_reload_group`（接缝 B：**两段式解耦预取**——Stage 1 后台纯 CPU 预解码至 `PinnedStagingPool`，Stage 2 主线程原生 `resize_()` + H2D + `_reload_event`）两处最小化接缝接入零拷贝、无 GIL 的 C++ AdaCode 引擎与 Deadline-Aware 调度器。

---

## 1. 战略评估与框架选型结论

### 1.1 正面回答：是否引入 Megatron 并融合 actCpuOffload？

答案是 **「系统评测主战场必须接入 Megatron-Core，但工程实施绝不能直接套壳现有的 `AsyncCudaAdaCodeOffload`」**。原因来自正反两方面的客观边界：

1. **停留在当前纯 PyTorch `saved_tensors_hooks` 路线无法验证真实系统收益**
   - **缺乏跨微批次长期驻留窗口（`lifetime_ms`）**：在单卡无流水线（或本仓库 [run_cuda_adacode_offload.py](../../scripts/run_cuda_adacode_offload.py) 的 `ToyTransformer`）训练中，前向刚结束就立刻进入反向，激活消费严格呈 LIFO。对于最后几层或高吞吐短步时场景，留给 CPU 异步压缩并再解压的窗口极短，收益有限。
   - **缺失算子语义边界与线性逆序假设失效**：当前 [PrefetchScheduler](../../src/act_cpu_offload/offload/async_pipeline.py#L100-L169) 在 `request_with_priority` 中硬编码线性逆序 `range(index, index - d - 1, -1)`（[async_pipeline.py:143-149](../../src/act_cpu_offload/offload/async_pipeline.py#L143-L149)），一旦进入 Megatron 1F1B（`mb=0` 反向插在 `mb=1..P-1` 前向之后、`mb=P` 前向之前）、交错式 VPP 或 Selective Recomputation，线性索引假设彻底崩塌。
   - **误捕获与静态图不兼容**：通用 `saved_tensors_hooks` 难以优雅过滤重计算中间输出和工作区临时张量，且动态调用 `torch.empty(..., pin_memory=True)`（[async_cuda_adacode.py:577](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L577)）直接破坏 CUDA Graph 地址稳定性。
2. **Megatron 1F1B / VPP / MoE 是激活压缩最契合的主战场**
   - 在 $P$ 级流水线并行 1F1B 中，Stage $0$ 需跨越 $P$ 个微批次生命周期（Interleaved VPP 再放大，早期 Stage 与晚期 Stage 存在显著非对称滞留）；稀疏 MoE（如 `TEGroupedMLP`）的 `expert_fc1` / `moe_act` 激活随 Top-$k$ 路由膨胀且重算代价高，正是 AdaCode 在 [activation_adacode_report.md](../reports/activation_adacode_report.md#L16) 实测取得 **`25.8%–31.3%`** 压缩率（`Granite-MoE-1B` / `Qwen3-1.7B` / `OPT-1.3B`）的高价值载荷。
   - 同时，必须避免“重型框架耦合拖慢算法与 C++ 内核迭代”：在当前硬件（WSL2 22.87 GiB RAM + RTX 5070 Ti `sm_120` + CUDA 12.8）下直接把完整 Megatron+TE 作为唯一开发底座，会因源码编译时间、1-GPU 无多微批次堆叠和驱动锁页上限严重降低开发效率。

---

### 1.2 四条激活卸载技术路线横向对比

结合上游源码核查与本仓库现有实现，下表从架构粒度、分布式调度、显存释放、去重能力、锁页生命周期、CUDA Graphs 与重计算协同等维度对四套方案做严格对比：

| 对比维度 | Megatron-Core Fine-Grained Activation Offloading (FGAO) | Transformer Engine 层级 `cpu_offload`（v1 / v2） | TorchTitan `ActivationStore` (+ FSDP2) | 当前本仓库 PyTorch `saved_tensors_hooks` |
|---|---|---|---|---|
| **核心上游路径 / 实现** | `megatron/core/activation_policy/offload/{fine_grained_activation_offload.py,pinned_activation_buffer.py}`（`pipeline_parallel/` 下为兼容 shim） | `transformer_engine/pytorch/{cpu_offload_v1.py,cpu_offload.py}`（TE >= 2.10 默认 v2） | `torchtitan/distributed/{activation_remat.py,activation_store.py}`（依赖外部 `torch_remat`）；FSDP2 `CPUOffloadPolicy` 仅管参数/梯度/优化器 | [async_cuda_adacode.py](../../src/act_cpu_offload/offload/async_cuda_adacode.py) / [cuda_adacode.py](../../src/act_cpu_offload/offload/cuda_adacode.py) |
| **卸载粒度与选择机制** | **Submodule 级细粒度**：`--offload-modules`（`attn_norm`, `qkv_linear`, `core_attn`, `attn_proj`, `mlp_norm`, `expert_fc1`, `moe_act`, `fused_group_mlp`, `fused_moe_op`, `gdp_qkv`, `shortcut_post_norm`）、`min_offloaded_tensor_size`（默认 `1048576` 元素）、`activation_offload_fraction`、`delta_offload_bytes_across_pp_ranks` | **整 Transformer 层级**：前缀连续 `num_layers < model_layers`；256k-elem 阈值；v2 `DefaultOffloadSynchronizer` 禁止卸载最后一层 | **Region / Block 级**：借助 `torch_remat` 注解（`offload_block_input`, `offload_regions`, per-block `BlockRematOverride`） | **全局 Hook 级**：按 `data_ptr` 排除模型参数/buffer，按 `numel >= min_elements` 过滤后全量进入卸载 |
| **PP / 1F1B / VPP 原生支持** | **原生完备**：`PipelineOffloadManager` 按 `(pp_rank, vp_size, vp_stage)` 管理 `_stages`，`flush()` 按 `reversed(_stages)` 压入 `_cached_chunks_backward`，每微批次对应 `ChunkOffloadHandler`，`schedules.py` 末尾调 `_reset_activation_offload` | **原生不支持 PP/1F1B**：`DefaultOffloadSynchronizer` 在 `num_of_fwds` 复位时清空 `layer_states`（MCore 在 `pp > 1` 直接禁用），需用 `ManualOffloadSynchronizer` 自建 PP 调度 | **可运行但边缘未充分优化**：组挂接在 autograd graph 上支持 PP，但 stage 末 block 缺乏调度边界重叠（torchtitan#6022） | **无 PP/1F1B 感知**：单层全局计数索引，`PrefetchScheduler` 逆序假设在 1F1B 多微批次交错下失效 |
| **GPU 显存释放机制** | 激进原地释放：`forced_released_tensors` 直接调用 `untyped_storage().resize_(0)` + `record_stream(_d2h_stream)` | 等待 `finish_offload_event` 后丢弃 Python 引用（`fwd_gpu_tensor_group = TensorGroup()`）；v1 对 FP8 存储依赖 `needs_force_clear` | 显式流序丢弃：block `i+1` post-forward 等待 `copy_done_event` 后置 `device_parts = None`（不用 `record_stream`），检查 `nbytes()` 防外部 resize | 依赖 `record_stream(d2h_stream)` 后随 Python `_pack` 局部变量析构释放（非连续张量 `.contiguous()` 会临时多占一份 GPU 副本） |
| **存储去重与 View 处理** | view 覆盖率 $\ge 0.5$（`BASE_OFFLOAD_MIN_COVERAGE`）时搬运 flat storage + `(size, stride, offset)` 元数据，否则 `.contiguous()`；**组内不做跨张量去重**（仅告警；`core_attn` 拒绝共享存储的 packed QKV view） | v2 `TensorGroupProcessor` 按 `id(tensor)` 去重并用 `offload_base_tensor=True`（`_base`）合并 view；否则要求 contiguous | **去重最强**：全量 save 与 view 按 `StorageWeakRef` 合并为单次整 storage D2H/H2D，恢复时执行 `as_strided` | **当前缺失**：未按 `StorageWeakRef` / `untyped_storage()` 去重（S2 浪费 `24.3%` / `2.50 GiB/step`） |
| **主机锁页内存生命周期** | 双模式：`buffer_size_gib == 0` 时 `OffloadTensorPool` 按 `(shape, dtype)` 复用（MoE 动态组 `use_cpu_pool=False` 直落缓存分配器易膨胀）；`> 0` 时 `PinnedActivationBuffer` 单次 `cudaHostAlloc` 256B 对齐 bump 分配且 `_live == 0` 才归零 | v2 `retain_pinned_cpu_buffers=True` 固定形状与地址（动态 shape 触发 `ValueError`）；v1 每步反复 `torch.empty(..., pin_memory=True)` 易抖动/泄露 | `_PinnedBufferPool` 按 2 的幂次桶缓存 `uint8` 锁页块并通过 `reload_event` 排序复用（兼容 MoE 动态 shape，上限 2× 桶内碎片，不收缩） | 每张量 `torch.empty(..., pin_memory=True)`，无池化；`async_raw` 跨 step 延迟释放导致 S2 分配器严重退化 |
| **CUDA Graphs 与重计算兼容性** | 支持 TE CG（`>= 2.14.0`）、部分 MoE `local` CG、`full_iteration` CG（需 PyTorch PR #180090）；与 `CheckpointWithoutOutput`（`layernorm`/`moe_act`/`shared_experts`）互补，对互斥项有配置校验 | 仅静态 shape TE CG（需 `retain_pinned_cpu_buffers=True`，且 `FusedAttention` CG 仍跳过）；MCore 禁止与任何 `recompute_granularity` 混用 | 需单图包裹 offload+reload（否则多微批次破坏 `_PinnedBufferPool`）；需 `offload(remat(block))` 嵌套；原生含 `Float8Blockwise128Quantizer`（`SM>=89`） | **均不兼容**：动态 Python hooks + 动态分配锁页块无法捕获进 CUDA Graph；无重计算边界识别 |
| **生态锁定与单卡轻量开发成本** | **高**：强绑定 Megatron `TransformerLayer` / `GPTModel`、`torch.distributed` 与 `transformer_impl="transformer_engine"` | **中低**：`get_cpu_offload_context` 可单独包裹普通 PyTorch 层，但仍需安装 TE（WSL2 CUDA 12.8 需源码编译 TE >= 2.14.0） | **中高**：要求 `torch_remat` 与模型代码显式插入 `torch_remat.region` 注解 | **极低**：纯 PyTorch + 自研 C++ `libact_codec.so`，单卡即开即用 |

---

### 1.3 战略路线结论：**“内核提速先行 + 通用压缩存储抽象 + 首选接入 Megatron-Core FGAO”**

基于上述评估，确立本项目的三段式工程演进结论：

1. **内核提速先行（Zero-Framework-Dependency）**：无论最终挂载在 Megatron-Core、TE 还是 TorchTitan 之下，CPU 编解码吞吐、DRAM 流量放大 $(6-2p)D$ 与锁页缓冲复用都是决定端到端步时的共同下界。因此 **Phase 0 必须在本仓库零分布式依赖下彻底解决 5 层内核与包装瓶颈**，并在 9800X3D + RTX 5070 Ti S2 基准上实证单核有效速率与端到端步时达标，再进入框架集成。
2. **构建通用压缩存储抽象（`CompressedHostStore` / `ChunkCodecSession`）**：不把 AdaCode 逻辑硬编码写死在 Megatron 的内部类里，而是将本仓库重构为面向**张量组/块（Group/Chunk）生命周期**的通用压缩存储后端，核心包含 C++ 无 GIL 优先级线程池、有界 `PinnedStagingPool`、带真实物理内存的 `SharedArenaPool`、按 `(stage, group, op)` 键控的 `NativeAdjusterTable` 与 Deadline-Aware 准入控制器。该抽象对 Megatron `ChunkOffloadHandler`、TE `TensorGroup` 与 TorchTitan `ActivationStore` 均可提供薄适配器（Adapter）。
3. **系统评测首选接入 Megatron-Core FGAO**：在大规模系统级评测阶段，以 Megatron-Core FGAO 作为首要宿主，复用其成熟的 `PipelineOffloadManager`、1F1B/VPP 调度生命周期、`OffloadTensorGroup` 粒度控制、参数排除与重计算/CUDA Graph 协同校验；同时在单卡日常验证中保留 **独立 1F1B 调度模拟垫片**，保证核心调度与内存池语义不被重型分布式编译与部署门槛拖慢。

---

## 2. 前置瓶颈与吞吐预算分析（基于本地 9800X3D + RTX 5070 Ti 实测与代码审计）

### 2.1 为何直接套壳 Megatron 在当前 `0.266–0.281 GB/s/core` 下仍会被 CPU 阻塞？

对比 C++ 内核微基准与 [phase0_phase1_evaluation.md](../reports/phase0_phase1_evaluation.md) 的 Section 6 复测数据，存在一个极为惊人的吞吐鸿沟：C++ 内核微基准在 Apple M5 8 MiB 上高达 **`13.48–22.41 GB/s`（1T）**，但在本地 9800X3D（8 逻辑核 `x86-AVX2`）+ RTX 5070 Ti 的 S2 端到端异步训练中，实际每核编码速率却跌至 **`0.266–0.281 GB/s/core`**。

#### 实测数据精确对照

1. **S2 端到端异步训练基线**（`ToyTransformer`：`batch=16, seq=1024, hidden=1536, layers=16, vocab=4096`，详见 [phase0_phase1_evaluation.md](../reports/phase0_phase1_evaluation.md) 与 [s2_5070ti_baseline.json](../benchmarks/s2_5070ti_baseline.json)）：
   - **载荷构成**：每步打包 `150` 个张量，总计 `10,546.3 MiB`（`10.30 GiB`，`11.06 GB`；5 步累计 `55,292,723,220 B`）。其中 `113` 个 BF16 张量（`>= 256` 元素）合计 **`9.80 GiB/step`**（`10,032 MiB` = `10.52 GB/step`，5 步共 `52.60 GB`），由 **81 × 48 MiB + 32 × 192 MiB** 构成；按 `untyped_storage().data_ptr()` 去重后唯一激活驻留仅 **`7.80 GiB/step`**（冗余重复 `2.50 GiB/step`，占 `24.3%`；去重后 BF16 唯一载荷约 `7.55 GiB/step` = `8.10 GB/step`）。*（注：[phase0_phase1_evaluation.md](../reports/phase0_phase1_evaluation.md) 曾引用精确 `untyped_storage` 核对前的早期粗算值 `~28.6% / ~2.9 GiB`，本文统一以精确统计 `24.3% / 2.50 GiB` 为准；正式接入则须改用 `StorageWeakRef` + exact view 键以防指针复用误判，详见第 2.2 节与第 3.3 节。）*
   - **步时与计时拆解**：`resident` 均值 **`0.491 s/step`**，`raw`（同步）均值 **`0.924 s/step`**；而优化并发拓扑后的 `async_adacode (8×1, d=2..4)` 均值仍高达 **`9.07–9.74 s/step`**（严格版 `8×1, d=2` 为 `9.336 s`；默认版 `d=4` 为 `9.069 s`；默认版 `d=2` 为 `9.744 s`）。
   - 在严格版 `8×1, d=2`（[phase0_phase1_evaluation.md](../reports/phase0_phase1_evaluation.md)）的 5 步累计统计中：`encode_time_s = 186.94 s`（折合 `37.39` core-s/step → $52.60\text{ GB} / 186.94\text{ s} =$ **`0.281 GB/s/core`**），`encode_queue_wait_s = 118.7 s`，`decode_queue_wait_s = 0.8 s`，`deadline_wait_s = 11.76 s`；在已归档默认版 `8×1, d=2`（[s2_5070ti_baseline.json:348-364](../benchmarks/s2_5070ti_baseline.json#L348-L364)）中：`encode_time_s = 197.93 s`（**`0.266 GB/s/core`**），`decode_time_s = 27.54 s`（**`1.91 GB/s/core`**），`encode_queue_wait_s = 152.76 s`，`deadline_wait_s = 12.71 s`。
2. **微基准与 9800X3D 实测探针对照**：
   - **Apple M5 8 MiB 预分配缓存 `prior`（1-Pass）**（[cpp_simd_optimization_report.md:128-160](../reports/cpp_simd_optimization_report.md#L128-L160)、[bench_compare.cpp:140-230](../../native/bench/bench_compare.cpp#L140-L230)）：单核编码 **`13.48–22.41 GB/s`**（4T **`28.35–44.06 GB/s`**），单核解码 **`17.08–23.21 GB/s`**（4T **`35.52–51.16 GB/s`**）；仅仅把 `prior` 设为 `nullptr` 改为 2-Pass `Fit+Enc 1T`，单核吞吐即暴跌 **3.1×–6.0×** 至 **`3.68–4.88 GB/s`**。（注：[native_bench_9800x3d.json](../../data/native_bench_9800x3d.json) 与 [activation_adacode_report.md:412-430](../reports/activation_adacode_report.md#L412-L430) 中记录的 `1.10–1.92 GB/s` 属于提交 `b759b07` 引入 256-bit AVX2 之前的旧标量实现数据。）
   - **本地 9800X3D（`x86-AVX2`, `-O3 -mavx2`）针对现行 `native/build/libact_codec.so` 的直测探针**：
     - **8 MiB 1T**：直调 `actc_encode`（预分配）= **`5.50 GB/s`**，`encode_from_ptr` = **`3.20 GB/s`**，`decode_into_ptr` = **`5.58 GB/s`**。
     - **48 MiB（1T → 8T 锁页）**：`prealloc actc_encode` = `3.00 GB/s` (1T) → **`8.45 GB/s` 聚合（`1.11 GB/s/core` 8T）**；`encode_from_ptr` = `1.07–1.22 GB/s` (1T) → **`1.41–1.80 GB/s` 聚合（`0.38–0.62 GB/s/core` 8T）**；`decode_into_ptr` = `3.74 GB/s` (1T) → **`7.13 GB/s` 聚合（`0.94 GB/s/core` 8T）**。
     - **192 MiB 8T 锁页**：`prealloc actc_encode` = **`8.54 GB/s` 聚合（`1.15 GB/s/core`）** vs `encode_from_ptr` = **`1.63 GB/s` 聚合（`0.53 GB/s/core`）**。
     - *注：上述 `prealloc actc_encode` 虽已绕过 Python `bytearray`/`bytes`，但仍走 `adacode_capi.cpp` 的 `prior=nullptr` 2-Pass 扫描与瞬态 `std::vector` 分配拷贝，故 `8.45–8.54 GB/s` 远非纯 1-Pass 零拷贝的真正 DDR5 天花板。*

可见，即便 Megatron 拥有完美的 1F1B 多微批次流式重叠调度，若不先拆掉 Python/CAPI/内存子系统的 5 层枷锁，**`0.266–0.281 GB/s/core`**（哪怕提升到 `encode_from_ptr` 的 `0.53 GB/s/core`）在 8 核上聚合也仅 **1.6–2.2 GB/s**，远低于任何现代 GPU 的有效卸载流量，最终必然沦为比计算还慢 **18×** 的串行瓶颈。

---

### 2.2 五层端到端瓶颈精准排名（附 `file:line` 根因定位）

以下按对 9800X3D S2 端到端吞吐恶化的贡献度从高到低排名：

1. **Rank #1：GIL 串行化的 `bytearray(capacity)` + `bytes(encoded[:written])` 分配与拷贝**（[native_adacode.py:148-165](../../src/act_cpu_offload/codecs/native_adacode.py#L148-L165)）
   - `encode_from_ptr` 在进入 C++ 之前，先在 Python 持有 GIL 下执行 `encoded = bytearray(capacity)`（48–192 MiB），触发内核 `mmap` 与逐页零填充（实测耗时 **`11.7 ms` @ 48 MiB**、**`41.4 ms` @ 192 MiB**）；C++ 返回后再在持有 GIL 下执行 `bytes(encoded[:written])` 切片并整块拷贝 `~34–138 MiB`（实测耗时 **`7.3 ms` @ 48 MiB**、**`65.3 ms` @ 192 MiB**）。
   - **量化后果**：单张量耗时中约 **~62%** 被全局解释器锁（GIL）强行串行化，8 个 Python worker 的聚合编码速率死死卡在 **`~1.6 GB/s`** 上限；同时 [async_cuda_adacode.py:390-392](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L390-L392) 的 `encode_elapsed` 把各 worker 阻塞等待 GIL 的时间全部计入单线程累加，导致 5 步 `encode_time_s` 随并发 worker 数反常膨胀（1T 同步 `54.8 s` → `2×1` `68.9 s` → `4×1` `123.3 s` → `8×1` `186.9–197.9 s`）。
   - *附带基线缺陷*：同步路径 [cuda_adacode.py:65-83](../../src/act_cpu_offload/offload/cuda_adacode.py#L65-L83) 与 [cuda_adacode.py:216-266](../../src/act_cpu_offload/offload/cuda_adacode.py#L216-L266) 甚至未接入 `*_ptr` 零拷贝接口，每张量走 `_bf16_to_u16` / `_u16_to_bf16` 的 `array("H")` 与可分页 H2D 拷贝，直接造成 S2 同步 `adacode` `h2d_time_s = 34.44 s`（[s2_5070ti_baseline.json:285](../benchmarks/s2_5070ti_baseline.json#L285)）。

2. **Rank #2：C API 瞬态 `std::vector`（`mmap`/page-fault）+ 冗余 `memcpy` + 硬编码 `prior = nullptr` + `tls_scratch` 驻留**（[adacode_capi.cpp:40-49](../../native/src/adacode_capi.cpp#L40-L49)、[adacode_capi.cpp:61-72](../../native/src/adacode_capi.cpp#L61-L72)、[adacode.cpp:1546-1581](../../native/src/adacode.cpp#L1546-L1581)、[adacode.cpp:1668](../../native/src/adacode.cpp#L1668)、[native_adacode.py:121](../../src/act_cpu_offload/codecs/native_adacode.py#L121)）
   - `actc_encode` 每次调用都在栈上新建 `std::vector<uint8_t> encoded`（[adacode_capi.cpp:40](../../native/src/adacode_capi.cpp#L40)），大块触发 `mmap` 与 4 KiB 缺页清零（`out.resize(fixed_size)` 在 [adacode.cpp:1660](../../native/src/adacode.cpp#L1660) 与 [adacode.cpp:1794](../../native/src/adacode.cpp#L1794)），编码后再 `std::memcpy(out, encoded.data(), ...)` 到 Python 的 `bytearray` 中，随即 `munmap` 销毁；`actc_decode` 同样新建/缺页/拷贝 `std::vector<uint16_t> decoded`（[adacode_capi.cpp:61-70](../../native/src/adacode_capi.cpp#L61-L70)），把 48 MiB 1T 解码压低至 `3.74 GB/s`。此外，`tls_scratch().ensure(n + 32)`（[adacode.cpp:1668](../../native/src/adacode.cpp#L1668)）会在每个 worker 线程永久保留最大张量的异常暂存区（192 MiB 张量即占约 `~100 MiB/thread`、8 核隐性驻留 `~800 MiB`）且在末尾增加一次 `memcpy`（[adacode.cpp:1710](../../native/src/adacode.cpp#L1710)）。
   - 同时 `actc_encode` 在 [adacode_capi.cpp:42](../../native/src/adacode_capi.cpp#L42) 硬编码传入 `prior = nullptr`（且 `NativeAdaCodeCodec.encode` 在 [native_adacode.py:121](../../src/act_cpu_offload/codecs/native_adacode.py#L121) 直接 `del prior`；`encode_from_ptr` 在 [native_adacode.py:141](../../src/act_cpu_offload/codecs/native_adacode.py#L141) 亦无 `prior` 参数），强制每个张量每次都执行全量标量 `compute_exponent_histogram` 2-Pass 扫描（[adacode.cpp:1614](../../native/src/adacode.cpp#L1614)），仅这一项就造成 **3.1×–6.0×** 的内核吞吐损失。

3. **Rank #3：Cache-busting 工作集 + x86 Write-Allocate (RFO) 真实 DRAM 流量放大 + 无池化 `cudaHostAlloc`**（[async_cuda_adacode.py:489](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L489)、[async_cuda_adacode.py:577](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L577)、[background_and_algorithm.md](background_and_algorithm.md)）
   - S2 中单个张量达 `48–192 MiB`，8 个工作线程各自并发独立编码不同大张量时同时持有 **`~1.5–4 GiB`** 活跃工作集，彻底击穿 9800X3D 的 L2（每核 1 MiB、合计 8 MiB）与 96 MiB 共享 L3 缓存。
   - **真实 DRAM 流量放大（修正理想模型）**：设压缩率 $p = 1 - C/D$，理想单次无冗余写模型记为 $(6-2p)D \approx 5.43D$（[background_and_algorithm.md](background_and_algorithm.md)），但在 x86 上对击穿 L3 的冷张量使用普通写（而非 Non-Temporal Streaming Store）会触发 **Write-Allocate（RFO，Read-For-Ownership）**——写 1B 目标内存先读回 1B 缓存行，导致单遍编码写 $(1-p)D$ 消耗 $(3 - 2p)D$、单遍解码写 $D$ 消耗 $(3 - p)D$，加上 D2H 写入 $D$（注：若驱动经 PCIe DMA 写分配进 LLC 则与无 RFO 接近，否则主机端另计）与 H2D 读取 $D$，实际主机侧读写总流量升至 **`(8 - 3p)D ≈ 7.15D`**（较理想 `5.43D` 高出 **+31.7%**）；再叠加当前 `bytearray` 清零、`std::vector` 分配/拷贝与 `bytes` 切片后，现状端到端真实 DRAM 流量高达 **`~9–12D`**。并发期间每张量调用 `torch.empty(..., pin_memory=True)` 进一步放大 `cudaHostAlloc` 与 WSL2 `mmap_lock` 锁争用。因此 Phase 0 必须结合 **Non-Temporal Streaming Store（`_mm256_stream_si256`）** 与 **2–4 MiB L3 友好分块协同** 控制 RFO。

4. **Rank #4：`WorkerPool::call_mtx_` 全局串行锁、优先级反转与失效的早停剪枝**（[adacode.cpp:140-146](../../native/src/adacode.cpp#L140-L146)、[adacode.cpp:203](../../native/src/adacode.cpp#L203)、[adacode.cpp:218-221](../../native/src/adacode.cpp#L218-L221)、[adacode.cpp:1805-1806](../../native/src/adacode.cpp#L1805-L1806)、[async_cuda_adacode.py:206-208](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L206-L208)）
   - 当未显式限制 `--codec-threads 1` 时（`codec_threads=0` 默认解析为 `cpu_total // max_workers >= 2`），所有并发 `encode_parallel`/`decode_parallel`（见 [adacode.cpp:1744](../../native/src/adacode.cpp#L1744)、[adacode.cpp:1979](../../native/src/adacode.cpp#L1979)）都会争抢单实例静态 `WorkerPool` 内的 `std::recursive_mutex call_mtx_`。这不仅造成 S2 `2×0`/`2×4`/`2×8` 下 `encode_queue_wait_s` 高达 **`3212.1–3441.5 s`**（[phase0_phase1_evaluation.md](../reports/phase0_phase1_evaluation.md)），更破坏调度器优先级：高优 `PRIORITY_DEMAND_DECODE = 0` 任务在池外被持有 `call_mtx_` 的 `PRIORITY_ENCODE = 2` 阻塞，形成**优先级反转**。
   - 此外，`encode_parallel` 在 [adacode.cpp:1827](../../native/src/adacode.cpp#L1827) 传入 `std::numeric_limits<size_t>::max()`，屏蔽了分块 `max_allowed_exc` 早停机制，不可压缩或高异常张量必须扫完整个并行分片才能在末尾触发 raw fallback；且恢复多线程早停时**必须引入共享 `std::atomic<size_t>` 全局异常计数累加**，不能由各切片线程各自按局部配额独立判限。

5. **Rank #5：缺失安全去重（须用 `StorageWeakRef`）+ 600 个计时 CUDA Event/step 与步间句柄泄漏**（[async_cuda_adacode.py:556-630](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L556-L630)）
   - 未对非参数激活去重，导致 S2 每步多传输并编解码 **`2.50 GiB`** 重复数据（`10.30 GiB` 打包 vs `7.80 GiB` 唯一，浪费 **`24.3%`**）。注意：**正式集成不可直接用裸 `untyped_storage().data_ptr()` 作跨时间去重键**——由于 GPU 显存释放（`resize_(0)` 或 `record_stream` 析构）后 `CUDACachingAllocator` 会在同一步/同 chunk 后续层立刻复分配相同虚拟地址，且 `chunk`/`split` 视图共享存储但 `storage_offset`/`stride` 不同，直接按 `data_ptr()` 缓存会导致新激活静默复用旧主存快照而损坏梯度；必须使用 **`StorageWeakRef`（`c10::weak_intrusive_ptr<StorageImpl>`）+ exact view 键** 并显式门控 `dtype == torch.bfloat16`。
   - 此外 `_pack`（[async_cuda_adacode.py:578-579](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L578-L579)）与 `_enqueue_h2d`（[async_cuda_adacode.py:363-364](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L363-L364)）每张量各创建 2 个 `torch.cuda.Event(enable_timing=True)`（[async_cuda_adacode.py:87](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L87)），150 张量/step 产生 **`600` 个计时事件/step** 的驱动同步负担，且 [async_cuda_adacode.py:572](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L572) 的 `.contiguous()` 对非连续 view 会额外产生 GPU 副本。

---

### 2.3 补充诊断：为什么 `async_raw` 在 S2 下反而慢于同步 `raw`（`3.000 s` vs `0.924 s`）？

在 S0（`19.4 ms` vs `24.8 ms`）和 S1（`87.1 ms` vs `159.8 ms`）中 `async_raw` 均显著领先同步 `raw`，但在 S2 下 `async_raw` 均值却倒退至 `3.000 s`（[s2_5070ti_baseline.json:166-224](../benchmarks/s2_5070ti_baseline.json#L166-L224)）。逐项核查遥测与源码可排除 PCIe 带宽与预取失败，并修正此前关于“跨步滞留 `10.30 GiB` 锁页”的不精确推论：

- **非传输与预取问题**：5 步累计 `d2h_time_s = 2.629 s`、`h2d_time_s = 2.370 s`（合计传输时间仅 **`1.00 s/step`**），`prefetch_hit_rate = 87.3%`，`deadline_wait_s = 0.087 ms`。
- **代码核查纠正与真实退化机制**：5 步步时呈明显退化序列 **`[1.922, 2.167, 2.741, 4.425, 3.744] s`**。对照训练循环（[run_cuda_adacode_offload.py:322](../../scripts/run_cuda_adacode_offload.py#L322) 每步末均执行 `torch.cuda.synchronize(device)`）与 [async_cuda_adacode.py:562](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L562)（下一步首个 `_pack` 即执行 `_reap_completed_h2d(wait=False)`），`_inflight_h2d_releases` 实际上**不会跨 step 长期滞留 `10.30 GiB` 锁页数据**。真正的退化源于三处代码事实（其中 `empty_pinned()` 耗时在现有 stats 中尚未单独埋点）：
  1. **步内跨流乱序释放破坏 `CUDACachingHostAllocator` LIFO 复用**：同步 `raw` 在 `_unpack` 结束当场归还锁页，以严格 LIFO 次序高频命中 `CUDACachingHostAllocator` 缓存；而 `async_raw` 在 `_d2h_stream` 分配、经 `prefetch_depth=2` 延迟后跨 `_h2d_stream` 回收，破坏 LIFO 块匹配，在 WSL2 **`16.50 GiB` 锁页硬上限**（[phase0_phase1_evaluation.md](../reports/phase0_phase1_evaluation.md)）边缘引发 `CUDACachingHostAllocator` 回收抖动与 `cudaHostAlloc` / WDDM 页表映射开销；
  2. **未埋点的每步 `600` 个 `enable_timing=True` CUDA Event 驱动开销**；
  3. **源码实查发现的真实步间资源泄漏**：`self._records`（[async_cuda_adacode.py:606](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L606)）与 `self._scheduler._handles`（[async_cuda_adacode.py:590](../../src/act_cpu_offload/offload/async_cuda_adacode.py#L590)）在常规训练循环步间从未清理（仅在 `reset_measurements()` 或 `__exit__()` 清空），导致每一步在内存中**永久泄漏 `150` 条 `_TensorRecord` 及其持有的 `300` 个计时 `cudaEvent_t`（`d2h_start_event`/`d2h_end_event`）**，驱动事件池随步数线性膨胀。

#### 2.3.1 本机复核实测：上述三条归因均不成立，退化由**无界活跃锁页驻留**触发

P0-4 的步尾 `_reap_completed_h2d(wait=True)` 与 `_records` 清理已通过 `end_step()` 接入训练循环（[run_cuda_adacode_offload.py:335](../../scripts/run_cuda_adacode_offload.py#L335)），但 S2 `async_raw` 仍然退化，且**比修复前更差**：`steps=3` 均值 `4.222 s`（步时 `[3.605, 1.770, 7.292] s`），`steps=6` 均值 `13.692 s`（步时 `[4.196, 24.710, 2.716, 7.112, 27.321, 16.096] s`，p95 `26.669 s`）。因此退化**不是**步间事件/记录泄漏所致。逐项隔离实测（同一台 5070 Ti / WSL2）：

| 假设 | 隔离实验 | 实测结果 | 判定 |
|---|---|---|---|
| 锁页 DMA 带宽不足 | 2 GiB 锁页、64 MiB × 32 次 D2H | 默认流 `49.4–49.6 GB/s`，旁路流 `52.8 GB/s` | **排除** |
| slab 数量 / 首触惩罚 | 1 块 vs 32 块独立锁页 slab；首次 vs 二次写入 | 两者无差异；首触 `21.3 GB/s` vs 二次 `48.3 GB/s`（仅 2×） | **排除** |
| 旁路流本身 | 同一份数据走默认流与 `_d2h_stream` | `49.4` vs `52.8 GB/s`（旁路流更快） | **排除** |
| 宿主内存压力 | 坏跑期间每 0.5 s 采样 `free` 与 `/proc/pressure/memory` | 可用内存稳定 `9.7 GiB`，PSI `avg10 ≤ 0.30`，swap 未动用 | **排除** |
| 锁页池分配器抖动 | `PinnedStagingPool` 命中率 | `hits=606 / misses=101`，**misses 全部落在预热步** | **排除** |
| 控制面 per-record 开销 | 90 记录/步、24 MiB 总锁页 | 步时 `31–65 ms` 平稳 | **排除** |
| 锁页体积本身 | 同步 `raw` 峰值锁页 `10546.3 MiB` | 步时 `0.945 s` 平稳（p50 `0.9465` / p95 `0.9473`） | **排除** |

**真实变量是活跃锁页驻留量**：同一配置在 `4 GiB` 活跃锁页（`batch=8`）下完全健康——步时 `[0.261, 0.260, 0.261, 0.260] s`，开启 `--event-timing` 后 GPU 侧 `d2h_time_s = 0.299 s` / `h2d_time_s = 0.292 s`（折合 **52 GB/s**）；而 `8 GiB` 活跃锁页（`batch=16`）下退化为 `4–27 s` 的无规律震荡。阈值落在 `4 GiB` 与 `8 GiB` 之间，且**同步路径不受影响**。

**推论（有界池是性能前提，而非仅内存口径）**：`async_adacode` 在同一 S2 配置下仅驻留 `1489.5 MiB` 锁页即达 `0.827 s/step`（[s2_5070ti_phase0_rerun.json](../benchmarks/s2_5070ti_phase0_rerun.json)），正是因为其锁页 staging 在编码完成后立即归还 arena，不等反向 H2D。

**但有界预算无法直接套用到 `async_raw`**：该模式下锁页缓冲**就是**存储本身，仅在反向 H2D 完成后才释放（`_reap_completed_h2d`），前向期间不存在任何可回收的 H2D，故 `PinnedStagingPool` 的 D2H 背压只能空转到 `acquire(timeout_s=5.0)` 超时。实测把 `--staging-budget-mib` 施加于 `async_raw` 后，即使在总锁页仅 `24 MiB` 的极小规模上也会挂死（`> 90 s` 无输出）。这是语义层面的不兼容，**不是**调参问题。

---

### 2.4 1×RTX 5070 Ti 与 8×H100 的 `GB/s` 与 DRAM 带宽预算（含 RFO 修正与 Phase 0 门槛）

依据本仓库带宽与核数可行性模型（[system_model.py:111-167](../../src/act_cpu_offload/analysis/system_model.py#L111-L167)、[background_and_algorithm.md](background_and_algorithm.md)），设 $N$ 张 GPU 卡、每卡平均卸载流率为 $\lambda$（GB/s）、压缩率 $p = 1 - C/D$（S2 实测 $p \approx 28.3\%$，WP0 目标 $p \approx 31.0\%$）：

- **稳态总 DRAM 带宽需求**：
  - **理想无 Write-Allocate（开启 NT Streaming Store / L3 分块驻留）**：$BW_{\text{dram, NT}} = (6 - 2p)\cdot N\lambda \approx 5.43\,N\lambda$（$p=28.3\%$）或 $5.38\,N\lambda$（$p=31.0\%$）；
  - **x86 冷写入 RFO 修正（普通 AVX2 store 击穿 L3）**：$BW_{\text{dram, RFO}} = (8 - 3p)\cdot N\lambda \approx 7.15\,N\lambda$（$p=28.3\%$）或 $7.07\,N\lambda$（$p=31.0\%$），比理想模型高出 **~31.5%**；
- **稳态核心数约束（编/解并行共享 $C_{\text{avail}}$ 核）**：$C_{\text{req}} = \frac{N\lambda}{b_{\text{enc}}} + \frac{N\lambda}{b_{\text{dec}}} \le C_{\text{avail}}$。

| 目标平台 | 硬件供给能力 | 卸载工作点（$\lambda$） | 稳态并发编/解需求 | 单核最低速率要求 | 稳态 DRAM 带宽需求（NT/L3 理想 vs RFO 常规写） | 工程可行性判断与约束 |
|---|---|---|---|---|---|---|
| **1× RTX 5070 Ti**（WSL2 9800X3D） | 8 逻辑核（`x86-AVX2`），双通道 DDR5 实际可持续带宽 ~65–85 GB/s | **S2 全量未去重**（$10.52\text{ GB} / 0.491\text{ s}$ → $\lambda = 21.4\text{ GB/s}$） | `21.4 GB/s` 编 + `21.4 GB/s` 解 | **$\ge 5.35\text{ GB/s/core}$**（19× 于现状 `0.281`；若单微批次 LIFO 需在 ~0.16 s 前向排空则需 **~8.1 GB/s/core**） | **`116.3 GB/s`**（NT） / **`153.0 GB/s`**（RFO） | **不可全量硬扛**：DRAM 需求超出双通道 DDR5，且单卡无多微批次长期窗口 |
| **1× RTX 5070 Ti**（去重+选择性） | 同上 | **S2 去重（16.5 GB/s）+ 选择性卸载**（控 $\lambda_{\text{comp}} \le 8\text{–}10\text{ GB/s}$） | `8–10 GB/s` 编 + `8–10 GB/s` 解 | **`2.5–3.0 GB/s/core`**（9×–11× 于现状） | **`43.4–54.3 GB/s`**（NT） / `57.2–71.5 GB/s`（RFO） | **可达标**：在 Phase 0 消除 GIL/拷贝/2-Pass 并启用 NT Store/L3 分块后，8 核与 DDR5 均可覆盖 |
| **8× H100**（PCIe Gen5 x16 节点） | 双路 DDR5 服务器（~400–600 GB/s 实测，通常 64–128 核，每 4 卡 NUMA 约 200–300 GB/s） | **打满 PCIe 带宽**（$\lambda = 20\text{–}40\text{ GB/s/GPU}$） | `160–320 GB/s` 编 + `160–320 GB/s` 解 | — | **`869–1,738 GB/s`**（NT） / `1,144–2,288 GB/s`（RFO） | **物理不可行**：击穿双路 DDR5 带宽墙，**必须采用选择性卸载** |
| **8× H100**（Megatron 选择性卸载） | 同上（对照 [wp0_feasibility.json:19](../../configs/experiments/wp0_feasibility.json#L19)） | **Megatron 选择性卸载**（$\lambda = 5\text{–}10\text{ GB/s/GPU}$） | **`40–80 GB/s` 编 + `40–80 GB/s` 解**（每 4 卡 Socket 各 `20–40 GB/s`） | **`~5–6 GB/s/core`**（占用 **~15–30 核**，18×–21× 于现状） | **`215–430 GB/s`**（NT，$p=31.0\%$） / **`283–566 GB/s`**（RFO） | **黄金工作区**：启用 NT Store + NUMA 绑定后双路 DDR5 可稳态隐藏；若无 NT Store 在 10 GB/s/GPU 下 RFO 将逼近 `570 GB/s` 饱和红线 |

**Phase 0 必须先完成的 P0 / P1 优化项**：
- **P0-1（消除 GIL 拷贝、CAPI 瞬态内存与 `tls_scratch` 驻留）**：新增直接读写目标地址指针的 C++/Extension API（直接写入 `SharedArenaPool` 预留块或调用方预分配缓冲区），彻底删除 `bytearray(capacity)`、`bytes(encoded[:written])` 和 C API 内部临时 `std::vector` 分配/拷贝；单线程编码直接把异常流写至 `out + fixed_size`（仅超余量时溢出），移除 `tls_scratch().ensure(n + 32)` 隐性内存滞留与末尾 `memcpy`。
- **P0-2（1-Pass `Prior*` 复用与采样拟合）**：C API 透传不可变 `Prior*` 快照；将 `compute_exponent_histogram` 改造为仅在冷启动/周期重校准触发的 **1%–5% 等距抽样直方图**（`fit_prior_sampled`），消除 3.1×–6.0× 2-Pass 损失。
- **P0-3（统一 Block-Range 抢占式 C++ 池 + NT Store + 早停修复）**：彻底取消 `WorkerPool::call_mtx_` 全局串行锁；将大张量拆分为 **2–4 MiB block-range 子任务** 投入统一的无 GIL C++ 优先级线程池，实现 `<1 ms` 粒度的 `DEMAND_DECODE` 抢占 `ENCODE`、多核合解大张量与 `<96 MiB` L3 缓存驻留；在冷写入大块场景引入 **Non-Temporal Streaming Store（`_mm256_stream_si256`）** 规避 RFO，并用共享 `std::atomic<size_t>` 全局异常计数恢复 `encode_parallel` 的 `max_allowed_exc` 早停剪枝。
- **P0-4（有界 Slab `PinnedStagingPool` + 实内存 `SharedArenaPool` + 步尾 Evict/Reap）**：在单块预注册锁页区内构建可即时回收的 slab/TLSF 槽位池替代逐张量 `cudaHostAlloc`；在 `step` 边界主动完成 `_reap_completed_h2d(wait=True)` 并**清理已完成 `_records` / `_handles` / `cudaEvent_t`**，根除 `async_raw` S2 退化与步间事件泄漏。
- **P1-1（`StorageWeakRef` + Exact View 安全去重）**：在入队层按 `(StorageWeakRef, storage_offset, size, stride, dtype)` 建立引用计数并门控 `dtype == bfloat16`，安全削减 S2 `24.3%`（`2.50 GiB/step`）冗余搬运与编解码，避免 GPU 虚拟地址复用引发静默数据损坏。
- **P1-2（Group 级非计时 CUDA Event）**：将 `enable_timing=True` 改为按 `OffloadTensorGroup` 粒度发射非计时事件 `Event(enable_timing=False)`，把每步 `600` 个计时事件开销压低一个数量级。

---

## 3. Megatron-Core 融合架构与精确接入点设计

### 3.1 分层架构与双边接缝总览

```mermaid
flowchart TB
    subgraph MCore["Megatron-Core 调度与自动求导层 (不重写 1F1B 调度器)"]
        SCHED["schedules.py 1F1B / VPP 调度与 _reset_activation_offload"]
        IFACE["FineGrainedActivationOffloadingInterface (off_interface)"]
        MGR["PipelineOffloadManager (_d2h_stream / _h2d_stream / _stages)"]
        HANDLER["ChunkOffloadHandler (每微批次 / Chunk 生命周期)"]
        GROUP["OffloadTensorGroup (_tensors / _offload_event / _reload_event)"]
        SCHED --> IFACE
        IFACE --> MGR
        MGR --> HANDLER
        HANDLER --> GROUP
    end

    subgraph Seam["最小侵入接缝适配器 (Minimal Adapter Seam)"]
        SEAM_A["接缝 A: bulk_offload_group 与 on_group_commit_forward 之后"]
        SEAM_B["接缝 B-Stage2: 主线程 bulk_reload_group 原生 resize + H2D (d_h2d=1)"]
        GROUP -->|"D2H 发射并记录 (_offload_event)"| SEAM_A
        SEAM_B -->|"H2D 发射与等待 (_reload_event)"| GROUP
    end

    subgraph Store["通用压缩主机存储后端 (CompressedHostStore / ChunkCodecSession)"]
        DEDUP["StorageWeakRef + Exact View 去重与 BF16 门控"]
        ADMIT["DeadlineAdmitController (评分与 3 路背压分流)"]
        WAITQ["pending_d2h 就绪桥 (HostCallback / Watcher 异步转入)"]
        QPOOL["C++ 统一 Block-Range 优先级池 (2-4 MiB 切片, 亚毫秒级抢占, EDF 提级)"]
        ADJ["NativeAdjusterTable (pp/vp/layer_id/group/op_role 绑定 Prior)"]
        STAGE["PinnedStagingPool (单锁页区内建 Slab/TLSF + raw_pinned_quota)"]
        ARENA["SharedArenaPool + QuantilePredictor (Q_0.99 exc_ratio 预留与 TLSF 实内存池)"]
        SEAM_A --> DEDUP
        DEDUP --> ADMIT
        ADMIT -->|"高价值且满足死线"| WAITQ
        WAITQ -->|"D2H 事件就绪后入堆"| QPOOL
        ADMIT -->|"短生命期或低压缩率：留有界 raw_pinned_quota"| STAGE
        ADMIT -->|"Staging 满：D2H 背压等待或留 GPU"| SEAM_A
        QPOOL --> ADJ
        QPOOL <-->|"零拷贝读写"| STAGE
        QPOOL <-->|"1-Pass 直写与解码"| ARENA
        GROUP -.->|"接缝 B-Stage1: 提前 d_dec=2..4 组预解码 (或取消 queued 编码)"| QPOOL
        SEAM_B -->|"等待 Stage1 CPU 解码完成标志"| STAGE
    end

    subgraph Engine["C++17 SIMD 编解码引擎 (libact_codec)"]
        SIMD["1-Pass AVX2 / NEON / SSSE3 + NT Store + 1%-5% 采样直方图"]
        QPOOL <-->|"无 GIL 指针直调"| SIMD
    end
```

---

### 3.2 真实上游路径、类与方法映射（基于 Megatron-Core 上游源码核查）

在最新 Megatron-Core 上游中，Fine-Grained Activation Offloading（FGAO）核心源码位于 `megatron/core/activation_policy/offload/`（原 `megatron/core/pipeline_parallel/` 下的同名文件已改为兼容导入 shim）。**注意：本机实际安装的 PyPI `megatron-core==0.20.1` 尚未做该迁移**——FGAO 仍在 `megatron/core/pipeline_parallel/fine_grained_activation_offload.py`，且**不存在** `megatron.core.activation_policy` 包（实测 `ModuleNotFoundError`）。下文凡引用路径者均以 0.20.1 的 `pipeline_parallel/` 为准，`activation_policy/offload/` 仅作为后续上游版本的兼容说明。

1. **核心文件路径**
   - `megatron/core/pipeline_parallel/fine_grained_activation_offload.py`（0.20.1 实际路径；更新版上游迁至 `megatron/core/activation_policy/offload/`）
   - `megatron/core/pipeline_parallel/pinned_activation_buffer.py`
2. **核心类与生命周期入口**
   - **`PipelineOffloadManager`（全局单例）**：负责 `get_instance()`、`reset_instance()`、`init_model_chunk_offload_handler(...)`、`flush()`、`reset(process_group)`、`post_warmup_callback(process_group)`、`pop_forward_chunk(name)`、`pop_backward_chunk(name)`、`front_backward_chunk(name)`、`push_offload_groups` / `flush_delayed_groups`，并在 `__enter__`/`__exit__` 内进入 `saved_tensors_hooks(on_save_for_backward, on_get_saved_tensor)` 同时设置 `mcore.extensions.transformer_engine.cpu_offload.CPUOffloadEnabled`，拥有独立的 `_d2h_stream` 与 `_h2d_stream`。
   - **`ChunkOffloadHandler`（按 microbatch / model chunk 实例化）**：提供 `tensor_push`、`tensor_pop`、`on_group_start_forward`、`on_group_commit_forward`、`bulk_offload`、`bulk_offload_group`、`should_bulk_offload`、`on_group_start_backward`、`on_group_commit_backward`、`bulk_reload`、`bulk_reload_group`、`pre_reload_last_layer`、`offload`、`reload`。其中当 view 覆盖率 $\ge 0.5$（`BASE_OFFLOAD_MIN_COVERAGE`）时直接搬运 flat `untyped_storage()` + `(size, stride, offset)`，更小的非连续切片则调 `.contiguous()`。
   - **`OffloadTensorGroup`**：按模块语义分组保存 `_tensors`、`_offload_event`、`_reload_event`、`is_offload_margin` 与 `use_cpu_pool`（当 `buffer_size_gib == 0` 时，MoE 变长组 `expert_fc1`、`moe_act`、`fused_group_mlp`、`fused_moe_op` 的 `use_cpu_pool=False`）。
   - **Autograd 与模块包裹**：`FineGrainedOffloadingGroupStartFunction` / `FineGrainedOffloadingGroupCommitFunction`（支持 `delay_offload` 与 `mgr.defer_group_commits`，并在前向 commit 后对 `forced_released_tensors` 执行 `untyped_storage().resize_(0)`，在反向 commit 时等待 `_reload_event`），由 `FineGrainedActivationOffloadingInterface`（`off_interface`）部署在 `TransformerLayer`（`attn_norm`, `mlp_norm`）、`SelfAttention`（`qkv_linear`, `core_attn`, `attn_proj`）与 `TEGroupedMLP`（`expert_fc1`, `moe_act`, `fused_group_mlp`, `fused_moe_op`）。
   - **1F1B / VPP 与 Warmup 钩子**：`GPTModel.forward()` / `build_schedule_plan()` 经 `preprocess_for_fine_grained_offloading()` 初始化 chunk handler 并执行 `mark_not_offload(param)`；VPP 下 `_stages[cur_vpp_rank]` 在 `cur_vpp_rank == vp_size - 1` 时通过 `flush()` 按 `reversed(_stages)` 顺序压入 `_cached_chunks_backward`；`schedules.py` 在 `forward_backward_{no_pipelining,pipelining_without_interleaving,pipelining_with_interleaving}` 末尾统一调用 `_reset_activation_offload(pg_collection)` → `off_interface.reset(process_group=pg_collection.tp_dp_cp)`，并在第 1 步结束的 `post_warmup_callback()` 中标记每类模块的最后一组为 `is_offload_margin=True`（留在 GPU）、应用 `delta_offload_bytes_across_pp_ranks` 与 `activation_offload_fraction`，以及打印汇总表 `print_offload_summary_table`（依赖 `torch.distributed.is_initialized()`）。
   - **关键 CLI / `TransformerConfig` 参数**：`--fine-grained-activation-offloading`、`--offload-modules`、`--min-offloaded-tensor-size`（默认 `1048576`）、`--activation-offload-fraction`（默认 `1.0`）、`--delta-offload-bytes-across-pp-ranks`（默认 `0`）、`--delay-offload-until-cuda-graph`、`--fine-grained-offloading-max-inflight-offloads`、`--fine-grained-offloading-buffer-size-gib`（`> 0` 时启用 `PinnedActivationBuffer` 整块 `cudaHostAlloc`，否则使用 `(shape, dtype)` 键控的 `OffloadTensorPool`）。

---

### 3.3 侵入最小化挂接设计：两处精确接缝 + 框架无关压缩后端

本设计**严禁重写或分叉 Megatron `schedules.py` 的 1F1B / VPP 调度器**。所有跨微批次排序（`pop_forward_chunk` / `pop_backward_chunk` / `front_backward_chunk` / `reversed(_stages)`）均由原生 `PipelineOffloadManager` 驱动；本仓库将其宿主侧静态内存池替换为统一的 **`CompressedHostStore` / `ChunkCodecSession`** 后端，仅在 `ChunkOffloadHandler` 的两个生命周期边界切入：

1. **接缝 A（D2H 发射之后：安全去重、事件就绪解耦与分片压缩）——挂接于 `bulk_offload_group` / `on_group_commit_forward`**
   - **原生行为**：`on_group_commit_forward`（或启用 `delay_offload` 时在 `cudaGraphLaunch` 之后由 `flush_delayed_groups()` 触发）调用 `bulk_offload_group`，在 `_d2h_stream` 上分配锁页内存、发起 `copy_(non_blocking=True)`、记录组级 `_offload_event`，并对 `forced_released_tensors` 执行 `untyped_storage().resize_(0)`。
   - **融合改造**：
     - **Slab/TLSF 有界锁页（禁用原生 Bump 语义）**：Megatron 原生 `PinnedActivationBuffer` 是仅在 `_live == 0` 时归零的单调 bump 分配器，在 1F1B 稳态跨微批次永久非零驻留场景下无法局部归还。因此 `PinnedStagingPool` 在单块预申请的 `cudaHostAlloc` / `PinnedActivationBuffer` 区域内部自建可即时回收的 **slab / TLSF 自由链表分配器**，按精确字节申请 D2H 槽位；
     - **安全去重与 BF16 门控**：禁用裸 `data_ptr()` 键（防止 `resize_(0)` 释放后 `CUDACachingAllocator` 在同 step 复用虚拟地址引发静默梯度损坏，或 `chunk`/`split` 视图碰撞），改用 **`(StorageWeakRef, storage_offset, size, stride, dtype)`**（或全量 `StorageWeakRef` + `as_strided` 恢复）递增引用计数跳过重复 D2H 与压缩；入队前显式校验 **`dtype == torch.bfloat16`** 且 storage 字节为偶数，自动放行 FP32（LSE/router logits）、int64（routing map）与 TE FP8 `QuantizedTensor` 为 Raw；
     - **事件就绪解耦（禁止 Worker 内同步等 GPU 事件）**：为防止 8 个编码 worker 齐齐阻塞在 `cudaEventSynchronize(_offload_event)` 上导致高优 `DEMAND_DECODE` 饿死（优先级反转）、空转烧核或未设 `cudaSetDevice` 默认命中 GPU 0，接缝 A 将队列拆为 **`pending_d2h` 与 `ready_encode`**：D2H 发射后通过 `_d2h_stream` 上的 `cudaLaunchHostFunc` 回调（或单轻线程 `cudaEventQuery` 轮询器）在 `_offload_event` 就绪后才把任务投入 C++ 优先级堆，worker 线程永不阻塞在 CUDA 事件上；
     - **三路准入与背压分流**：
       1. *高价值且满足死线*：`QuantilePredictor` 按 $Q_{0.99}(\text{exc\_ratio})$ 在 **`SharedArenaPool`** 预留紧凑变长槽位，C++ 1-Pass 引擎按 2–4 MiB block-range 并行从锁页 staging 编码直写 Arena（溢出按契约切分或重分配），**编码完成即刻释放 `PinnedStagingPool` slab 槽位**；
       2. *短生命期/低收益组*（cooldown 末微批次、低压缩率组）：留在 `PinnedStagingPool` 内设独立上限的 **`raw_pinned_quota`** 分区直至 H2D（真 `2D` 带宽，零多余拷贝）；
       3. *Staging 高水位/编码积压*：**严禁把“锁页满”回退成“继续长留锁页”**（会锁死池子），也不默认往可分页 `SharedArenaPool` 做主机拷贝（会产生 `6D` 流量放大或同步可分页 H2D），而是触发 **D2H 背压**（复用 `--fine-grained-offloading-max-inflight-offloads` 等待最老编码释放 slab，或显存余量充足时直接跳过卸载留 GPU）；仅在防宿主 OOM 兜底时才启用显式计费的可分页 Raw 溢写。

2. **接缝 B（两段式解耦预取与无竞态 H2D）——挂接于 `pre_reload_last_layer` / `on_group_start_backward` / `bulk_reload_group`**
   - **原生行为**：`pre_reload_last_layer`（当前微批次第一组反向进入前触发预重载）以及每组反向入口 `on_group_start_backward` → `bulk_reload_group` 直接把锁页张量拷回 GPU 并记录 `_reload_event`，随后 `on_group_commit_backward` 等待 `_reload_event`。此外 `PipelineOffloadManager.front_backward_chunk` 可窥视下一个即将进入反向的微批次句柄。
   - **两段式解耦预取（2-Stage Split Prefetch，彻底规避线程竞态与显存膨胀）**：
     - **Stage 1（后台 C++ 线程池纯 CPU 预解码，提前 $d_{\text{dec}} = 2\text{–}4$ 组，跨 `front_backward_chunk` / `vp_stage` 边界前瞻）**：仅负责将压缩数据从 `SharedArenaPool` 解码回 `PinnedStagingPool` 锁页槽位，**绝不在后台线程调用 PyTorch `StorageImpl::resize_()`、发起 CUDA H2D 或记录 `_reload_event`**（规避多线程 `resize_()` 不安全、`wait_event` 先于 `cudaEventRecord` 发生时的静默 no-op 数据竞态，以及深度 H2D 提前占用 GPU 显存）。到达预解码窗口时按 3 种状态处理：
       1. **`queued`（仍在排队未开编）**：若距离 `t_need_est` 不足或已在需求前沿，原子设为 `bypassed` 撤销编码队列任务，直接保留 staging 内现成原始锁页块标记“CPU 就绪”；
       2. **`encoding`（正在执行分块编码）**：原子撤销尚未领走的剩余分片或等待正在执行的最后几个 2–4 MiB block 切片退出（`<1 ms`）；若尚未全部落盘且 staging 仍在则直接回退保留 raw；
       3. **`encoded`（已驻留 `SharedArenaPool`）**：按 **`PRIORITY_DEMAND_DECODE (0) > PRIORITY_PREFETCH_DECODE (1)`** 将 2–4 MiB block-range 解码任务投入统一 C++ 优先级池（支持原地从 tier=1 提级为 tier=0），解码写入 `PinnedStagingPool` 槽位并立即释放 `SharedArenaPool` 槽位，随后置位 CPU 解码完成信号；
     - **Stage 2（主线程原生 H2D 发射，维持 Megatron 原生 $d_{\text{h2d}} = 1$ 组提前量）**：当主线程执行 `pre_reload_last_layer` 或 `on_group_start_backward` → `bulk_reload_group` 时，主线程先等待 Stage 1 的 CPU 解码完成信号（预取命中时 0 等待），随后**完全由主线程执行 Megatron 原生的 `untyped_storage().resize_(nbytes)` + `_h2d_stream.copy_(non_blocking=True)` + `record(_reload_event)`**，使 `on_group_commit_backward` 的 `compute_stream.wait_event(_reload_event)` 严格保持主线程先后顺序。
   - **及时回收**：在每个 `on_group_commit_backward` / `_reset_activation_offload`（`schedules.py` step 边界）触发 `_reap_completed_h2d` 回收锁页 slab 并清理已消费记录与事件。

> **轻量化跨框架兼容**：由于 `CompressedHostStore` / `ChunkCodecSession` 只消费 `(group_key, tensor_ptrs, d2h_event, h2d_stream, t_need_hint)`，后续仅需约 150–200 行薄适配器即可对接 **TE v2 `TensorGroup`**（挂入 `TensorGroupProcessor` / `ManualOffloadSynchronizer`）或 **TorchTitan `ActivationStore`**（挂入 `_pack` 的 `StorageWeakRef` 组与 `_reload_group(i)`）。

> **接缝面经源码核查比原设计更小**：真正承载宿主侧存储的只有 `ChunkOffloadHandler.offload(src_tensor, pin_memory, use_cpu_pool)`（分配 CPU 备份并 `copy_(non_blocking=True)`）与 `ChunkOffloadHandler.reload(state, non_blocking)`（分配 GPU 张量、`copy_` 回传、归还 CPU 池）两个方法。组级 `_offload_event` / `_reload_event` 的记录与等待、`bulk_offload_group` / `bulk_reload_group` 的流编排、以及 1F1B/VPP 的微批次交错顺序全部可保持原生不动。因此适配器只需替换这两个方法，外加在 `on_group_start_backward` / `pre_reload_last_layer` 处触发 Stage 1 纯 CPU 预解码，无需触碰 `schedules.py`。

---

### 3.4 关键协同约束与现有模块改造方案

#### 1. `NVTE_CPU_OFFLOAD_V1=1` 与参数/权重精确排除
- **上游强制依赖（`megatron/training/arguments.py:1828-1830`）**：`PipelineOffloadManager.__enter__` 仅设置 `mcore.extensions.transformer_engine.cpu_offload.CPUOffloadEnabled = True`（对应 TE `cpu_offload_v1.py` 全局标志），并未激活 TE v2 的 `OFFLOAD_SYNCHRONIZER`。若使用 TE >= 2.10 且未导出 **`NVTE_CPU_OFFLOAD_V1=1`**，TE 算子（`linear.py:517,698`）会判定 `is_cpu_offload_enabled() == False` 并跳过 `mark_not_offload(weight, weightmat, bias)`，导致 FGAO 误将物化或量化后的权重张量卸载进 CPU，不仅污染存储统计更严重拖慢训练。
- **双保险过滤**：启动脚本强制检查并设置 `NVTE_CPU_OFFLOAD_V1=1`；同时 `CompressedHostStore` 保留与 `mark_not_offload` 及本地参数/buffer `data_ptr()` 集合的协同校验，防止非激活张量误入编解码队列。

#### 2. `AdaCodeOnlineAdjuster` 绑定与低开销重拟合
- **现状缺陷**：[adacode.py:326-404](../../src/act_cpu_offload/codecs/adacode.py#L326-L404) 绑定了纯 Python `AdaCodeCodec`（337 行），仅接收 `array("H")`、非线程安全（`_states`），且在周期重校准触发时先用旧码本编码完当前张量（371 行）再跑一遍全量直方图 `fit_prior`（385 行），产生 2 倍乃至 3 倍扫描开销。
- **改造方案（`NativeAdjusterTable`）**：
  - 状态表下沉至 C++ 原生层，**key 绑定五元组 `(pp_stage, vp_stage, layer_id, module_group, op_role)`**（对应 Megatron 真实的 `layer_id`、`core_attn`, `attn_proj`, `expert_fc1` 等组名及组内张量序号）。因为同 Stage 内浅层与深层的激活指数中心 (`base_exp`) 存在明显层间分布差异，必须按 `layer_id` 隔离码本；对于动态路由 token 数的 MoE 组（`expert_fc1`, `moe_act`），同一五元组跨步共享分布码本，不绑定固定 `shape`。
  - **不可变 `Prior` 快照 + 抽样/异步更新**：worker 线程读取共享的只读 `PriorSnapshot` 直接走 **1-Pass** 热路径；仅在 Step 0 冷启动、每 `update_interval` 步或监测到 `raw_fallback` / `outlier_ratio` 突增时，使用 **1%–5% 等距抽样（strided sampling）** 构建 `hist[256]` 并原子替换下一周期的 `PriorSnapshot`（递增 Header `codebook_version`），完全不阻塞当前热路径编码。结合 [activation_adacode_report.md:402-410](../reports/activation_adacode_report.md#L402-L410) 已验证的多步 KL 漂移极低特性（6–8 步 $\le 0.00445\text{ bit}$），`update_interval` 可安全设为 `8–16` 步。

#### 3. 与 Selective Recomputation（SAC）协同约束
依据 Megatron-Core 源码约束（`transformer_config.py:3585-3786,5008`、`checkpointing.py:113,363,684`、`attention.py:1813,1836`、`experts.py:1230`），融合系统必须在配置校验期强制执行以下兼容/互斥矩阵：

| 重计算模块 (`recompute_modules`) | 与 FGAO + AdaCode 协同行为 | 约束处理方式 |
|---|---|---|
| `layernorm` | **互补可共存**：`CheckpointWithoutOutput` 在输出上标记 `_mcore_checkpoint_without_output`，`is_checkpoint_without_output_tensor` 阻止 FGAO 拷贝/释放重算输出，而 `_InputStash` 保留的输入交由 FGAO 卸载压缩 | 正常开启；`CompressedHostStore` 尊重 `_mcore_checkpoint_without_output` 跳过标记 |
| `moe_act` / `shared_experts` | **互补可共存**：`moe_act` commit 位于 `linear_fc2` 之后，因此 `fc1_output` 在 `moe_act` 重算前重载解码，紧随 `fc2` 消费 | 正常开启；注意如 [activation_adacode_report.md:388](../reports/activation_adacode_report.md#L388) 所示，省去低熵 `norm`/`act` 后剩余重算子的 AdaCode 压缩率会温和收敛到 `~24.8%–25.9%` |
| `mhc` | **硬冲突**：mHC 钩子在反向 chunk 初始化之前触发，抛出 `NotImplementedError` | 启动配置校验直接拒绝 |
| `moe` | **硬互斥**：禁止同时开启 `{expert_fc1, moe_act, fused_group_mlp, fused_moe_op}` 卸载 | 配置校验互斥拦截 |
| `gdp_in_proj` | **硬互斥**：禁止同时开启 `gdp_qkv` 卸载 | 配置校验互斥拦截 |
| `core_attn` | **静默失效陷阱**：进入 `_checkpointed_attention_forward` 后会跳过 `core_attn_manager`（`core_attn` 卸载不生效）；且 `core_attn` 卸载本身拒绝共享存储的 packed Q/K/V view | 配置校验显式警告/互斥拦截，防止无效参数组合 |
| `recompute_granularity="full"` + `overlap_moe_expert_parallel_comm` | **硬冲突**：`transformer_config.py:5008` 直接拒绝开启 FGAO | 配置校验互斥拦截 |

#### 4. 与 CUDA Graphs（CG）兼容方案
针对 Megatron-Core 三种 CUDA Graph 实现，分别采取差异化兼容策略：
1. **TE CUDA Graphs（`cuda_graph_impl="transformer_engine"`）——首选支持**：
   - 依赖条件：`torch >= 2.9.0`、`transformer_engine >= 2.14.0`、`cuda_graph_warmup_steps > 0`、`cuda_graph_scope` 必须包含 `attn` 与 `moe_router`（跨图边界时 `attn_norm`/`mlp_norm` 自动禁用，`mlp_norm` 仅在 dense 全层捕获生效；禁用 `cuda_graph_pair_hybrid_layers`）。
   - **静态地址与图外压缩协同机制（破除“按在途微批次静态保留”的内存悖论）**：`TECudaGraphHelper` 在 warmup 期屏蔽卸载；正式进入捕获后，`TECudaGraphOffloadingInterface` 通过 `_cuda_graph_stream` + `cuda_graph_event(external=True)` 与 `_d2h_stream`/`_h2d_stream` 同步（反向通过 `TECudaGraphBackwardReloadSyncFunction` 同步）。注意两点硬约束：
     1. **严禁为每个在途 `(mb, layer, group)` 分配互不重叠的 `graph_reserved_bytes`**：若在锁页静态保留区给每个在途微批次都预留 `100%` 原始激活槽位，再压缩存入 `SharedArenaPool` 只会让主机内存不降反升至 $(2-p)D$！正确融合拓扑有两条路径：
        - **路径 i（推荐）：开启 `--delay-offload-until-cuda-graph`**，使 D2H 移出 CUDA Graph、在 `cudaGraphLaunch` 后的 `flush_delayed_groups()` 中走动态 `PinnedStagingPool` slab 提交（顺带复用 MoE EP All-to-All host 间隙），反向重放前若 H2D 也走图外或静态槽位复用即可完全解放压缩主存收益；
        - **路径 ii（图内静态地址跨微批次槽位复用）**：对每层仅在 `PinnedActivationBuffer` 的 `graph_reserved_bytes` 预留固定 $K$ 组 **Ping-Pong 静态复用槽位**（按 `mb % K` 复用，而非每微批次独享），且**前向 D2H 槽位与反向 H2D 槽位物理隔离**，配合严格**槽位所有权栅栏**：发射第 `mb=k` 轮前向 `cudaGraphLaunch` 前 CPU 侧必须确认 `mb=k-K` 的旧槽位已编码落盘进 `SharedArenaPool`；
     2. **`external=True` 事件方向纠正**：`cudaEvent(external=True)` 仅用于 **GPU 流之间同步**（`_cuda_graph_stream` ↔ `_d2h_stream`/`_h2d_stream`），CPU 后台解码线程**无法**直接 signal 一个 `cudaEvent_t` 让 GPU 图等待。因此当图内包含 H2D 读取静态锁页槽位时，必须在主机侧发起该反向层 `cudaGraphLaunch` 之前**由 CPU 显式等待对应 Stage 1 CPU 解码完成**（或采用 `cuStreamWaitValue32` 设备等待标志），才能确保图外压缩/解压与图内静态地址拷贝无竞态协同。
2. **Local CG（`cuda_graph_impl="local"`）——受限支持**：
   - 仅当 `offload_modules <= {expert_fc1, moe_act, fused_group_mlp, fused_moe_op}` 且 `moe` 不在 `cuda_graph_modules` 中时允许；全层或 token-drop `moe` CG 与 `mhc` CG 均拒绝 FGAO。
3. **Full-iteration CG（`cuda_graph_impl="full_iteration"`）——本地环境当前不可用**：
   - 上游虽支持（需 `--fine-grained-offloading-max-inflight-offloads >= 0` 以显式主线 `wait_event` 替代 `record_stream`），但 `FullCudaGraphWrapper`（`full_cuda_graph.py:320-328`）硬依赖 PyTorch PR #180090 新增的 `torch.autograd.graph.set_override_stale_capture_stream`。**已在本地 `PyTorch 2.11.0+cu128` 实测确认该 API 缺失**，故在当前 PyTorch 2.11 环境下显式禁用 `full_iteration` CG 组合，待升级至包含该 PR 的 PyTorch 版本后再开放。

#### 5. 将 `memory/` 与 `simulator/engine.py` 真正落地到 1F1B 精确 `t_need` 窗口
当前本仓库的 [pool.py:194-369](../../src/act_cpu_offload/memory/pool.py#L194-L369)、[predictor.py:56-100](../../src/act_cpu_offload/memory/predictor.py#L56-L100) 与 [engine.py:16-29](../../src/act_cpu_offload/simulator/engine.py#L16-L29)（以及 [engine.py:235-259](../../src/act_cpu_offload/simulator/engine.py#L235-L259)）仍停留在“纯整型记账与先知 Trace 离线仿真”阶段，融合 Megatron 1F1B 必须完成三项实质化工程落地：

1. **实内存 `SharedArenaPool` + 自建 Slab `PinnedStagingPool` + `exc_ratio` 预测与溢出契约**：
   - [pool.py:194-304](../../src/act_cpu_offload/memory/pool.py#L194-L304) 的 `SharedArenaPool` 仅维护 `(chunk_idx, offset, span_size)` 元组、无真实后备页、无互斥锁且 best-fit 遍历复杂度为 $O(N)$；`LifoStackPool`（[pool.py:307-369](../../src/act_cpu_offload/memory/pool.py#L307-L369)）在 1F1B 下因非 LIFO 交错释放会滞留大量死区 tombstone。
   - **落地设计**：在 C++ 中以真实 `aligned_alloc`/`mmap` 大块（如 64–128 MiB chunk，支持按 NUMA `mbind`）构建线程安全分桶/TLSF 级 **`SharedArenaPool`**（$O(1)$–$O(\log N)$ 分配与相邻块合并），专门存放可分页的压缩 `ADAC v1` 载荷；同时单独配置有界 **`PinnedStagingPool`**（固定配额如 1–2 GiB，在单块 `cudaHostAlloc` 或 Megatron `--fine-grained-offloading-buffer-size-gib` 预分配区内部运行**可即时局部释放的 slab/TLSF 自由链表**，而非直接调用只能 `_live == 0` 才归零的 `PinnedActivationBuffer` bump 分配器），内部再划出有上限的 `raw_pinned_quota` 子池服务短寿命组，高水位则触发 D2H 背压。
   - **改造 `QuantilePredictor` 按异常比例 `exc_ratio` 预测（解决 MoE 变长问题）**：当前 [predictor.py:56-100](../../src/act_cpu_offload/memory/predictor.py#L56-L100) 预测绝对 `actual_compressed_bytes`，在 MoE 每步动态 token 数下会完全失效。事实上 `ADAC v1` 的固定头部与底长 $\text{fixed\_size} = 20 + n + \lceil n/8 \rceil \cdot \text{nbits} + 4 \cdot \text{num\_blocks}$ 在编码前已 **100% 精确已知**，真正呈随机分布的仅是异常值数量。因此 C++ `QuantilePredictor` 改为按五元组 key 跟踪经验 **`exc_ratio = num_exceptions / n`** 的滚动 $Q_{0.99}$ 分位数，向 `SharedArenaPool` 预留 `slot_cap = fixed_size + ceil(Q_0.99(exc_ratio) * n * (1 + margin))`，在 `nbits` 切换与 MoE token 跳变时均可立即精确预留且单次直写、并直接把异常流写往 `out + fixed_size`（彻底消掉 `tls_scratch().ensure(n + 32)` 的 8 核 ~800 MiB 隐性内存膨胀与末尾 `memcpy`）。
   - **显式定义 `ADAC v1` 溢出与 Raw Fallback 契约（含 32-bit 上限防护）**：鉴于现有 `decode_parallel`（[adacode.cpp:1936-1939](../../native/src/adacode.cpp#L1936-L1939)）要求单块连续内存，设计明确两种二选一处理：(a) 扩展 C++ 解码端支持两段式输入 `(primary_buf, exc_overflow_buf)`，在 `invalid_exp` 写满 `slot_cap - fixed_size` 后把尾部溢出直接落入小型 overflow 槽位（零重拷贝）；(b) 对 `<1%` 偶发溢出重新申请一次紧凑整块并拷贝，同时更新 $Q_{0.99}(\text{exc\_ratio})$。若编码中触发 `fallback_on_expansion`（[adacode.cpp:1687-1696](../../native/src/adacode.cpp#L1687-L1696)），直接释放压缩槽位并把原始锁页数据走 `raw_pinned_quota` 或直接透传，不往小槽位塞 `2n + 20` 字节。此外对 `Header.num_elements`（`uint32_t`，见 [adacode.hpp:34](../../native/include/act_codec/adacode.hpp#L34) 与 [adacode.cpp:1705](../../native/src/adacode.cpp#L1705)）添加超 `4 Gi` 元素上限检查与自动分片，避免长序列平铺 storage 静默截断。
2. **用在线 Warmup Profiler 替代先知 `ActivationRecord` 字段**：
   - [engine.py:16-29](../../src/act_cpu_offload/simulator/engine.py#L16-L29) 的 `compute_compression_score`（$\text{Score}_i = \frac{(D_i - C_i)\cdot \text{Lifetime}_i}{T_{\text{enc}} + T_{\text{dec}}}$）与 [engine.py:235-259](../../src/act_cpu_offload/simulator/engine.py#L235-L259) 的 `should_compress_on_admit`（压缩率门限、`lifetime >= 2*(enc+dec)`、staging 预算上限、队列排空死线检查）假设已知 `ActivationRecord.{compressed_bytes, t_need_ms, lifetime_ms}`。
   - **落地设计**：依托 Megatron 原生的 **Step 1 Warmup 阶段**（配合 `post_warmup_callback()`），按 **`(pp_stage, vp_stage, mb_idx, layer_id, module_group)`** 在线测量并建立滚动标定表（`layer_id` 不可省，因为同 Stage 下 Layer 0 存活整趟前反向而末层寿命趋近于 0 ms）：
     - 实际 `lifetime_ms`（从前向 `on_group_commit_forward` 到反向 `on_group_start_backward` 的真实墙钟差）；
     - 滚动压缩率（`(1 - compressed_bytes / raw_bytes) × 100%`）与实测单核/分片 `enc_ms` / `dec_ms`；
     - 在每个新前向 group 提交时推算绝对死线 `t_need_est = now_ms + lifetime_ms[key]`。
     - **1F1B 差异化效应自然显现**：在 `PP=P` 稳态下，早期微批次（如 `mb=0`）与浅层组历经最大窗口、`lifetime_ms` 最大、`Score` 最高，几乎全部准入压缩；而在 cooldown 末尾微批次、最后几层或队列积压临近死线（`now + est_queue_wait + enc + dec + h2d > t_need_est`）时，`should_compress_on_admit` 将该组路由至有界 `raw_pinned_quota` 锁页直存，保障端到端步时不受反拖；若整个 `PinnedStagingPool` 接近高水位，则走 D2H 背压保护。
3. **统一 Block-Range 抢占式 C++ 优先队列取代 `PrefetchScheduler`**：
   - 将 [async_pipeline.py:194-279](../../src/act_cpu_offload/offload/async_pipeline.py#L194-L279) 迁至无 GIL C++ 线程池，取代只能线性逆序索引的 `PrefetchScheduler`（[async_pipeline.py:100-169](../../src/act_cpu_offload/offload/async_pipeline.py#L100-L169)），并将任务粒度从“整张量（48–192 MiB）”拆细为 **2–4 MiB block-range 切片**，排序键采用三元组 **`(priority_tier, sub_key, seq)`**：
     - `tier=0 (DEMAND_DECODE)` 与 `tier=1 (PREFETCH_DECODE)` 内按 `t_need_est` 升序（**EDF 最早死线优先**）；
     - `tier=2 (ENCODE)` 内按 `-score` 升序（**高压缩收益/长寿命优先**）；
     - **真抢占 + L3 缓存驻留 + 原地提级**：一方面维护任务槽位句柄表支持 Stage 1 预取解码未领走切片从 `tier=1` 原地提级为 `tier=0`；另一方面因单片编解码耗时 `< 0.5–1 ms`、活跃工作集仅 `~16–32 MiB < 96 MiB L3`，正在运行的低优 `ENCODE` 不会锁死线程 10–30 ms，高优 `DEMAND_DECODE` 可在毫秒级切片边界即时抢占全部核并行合解单一需求张量，彻底消除原 Python `PriorityQueue` 无法动态提级与大张量尾部阻塞的问题。

---

## 4. 分阶段落地路线与实验评测方案

### 4.1 Phase 0：本仓库零框架依赖内核重构与 S2 复测（先决条件）

**目标**：在不引入 Megatron/TE 任何依赖的前提下，彻底击穿第 2 节定位的 5 层瓶颈，在本地 9800X3D + RTX 5070 Ti S2 上验证纯编解码与流式调度达到设计吞吐下限。

1. **核心改造清单（对应 P0 / P1）**
   - **P0-1**：在 `native/` 暴露支持**调用方传入输出指针 + 预备缓冲容量**及传入 `const Prior*` 的 C++/C-ABI 接口（或纯 C++17 `pybind11`/`nanobind` 扩展），彻底删除 `encode_from_ptr` 内的 `bytearray(capacity)` / `bytes(encoded[:written])` 及 `adacode_capi.cpp` 内部的 `std::vector` 瞬态分配与拷贝；单线程编码将 `invalid_exp` 直接写入 `out + fixed_size`（仅溢出槽位余量时落入小型 overflow 块），消除 `tls_scratch().ensure(n + 32)`（[adacode.cpp:1668](../../native/src/adacode.cpp#L1668)）约 `~100 MiB/thread` 隐性滞留与末尾 `memcpy`；为 `Header.num_elements`（`uint32_t`，见 [adacode.hpp:34](../../native/include/act_codec/adacode.hpp#L34) 与 [adacode.cpp:1705](../../native/src/adacode.cpp#L1705)）添加超 `4 Gi` 元素上限检查与自动分片保护。
   - **P0-2**：实现 C++ `NativeAdjusterTable`（key 为 `(pp_stage, vp_stage, layer_id, module_group, op_role)`），仅在冷启动/周期重拟合时对大张量执行 **1%–5% 等距采样** 构建 `hist[256]`，常态编码严格 1-Pass 传入缓存 `Prior*`。
   - **P0-3**：取消 `WorkerPool::call_mtx_` 全局串行锁，重构为按 **2–4 MiB block-range 切片** 投递的统一无 GIL C++ 优先级线程池（`<1 ms` 粒度的 `DEMAND_DECODE` 抢占 `ENCODE`、多核合解大张量与 `<96 MiB` L3 驻留）；对击穿 L3 的冷写大块启用 **Non-Temporal Streaming Store（`_mm256_stream_si256`）** 消除 RFO 放大，并通过共享 `std::atomic<size_t>` 全局异常计数恢复 `encode_parallel` 的 `max_allowed_exc` 早停剪枝。
   - **P0-4**：构建带真实物理后备内存的 `SharedArenaPool`、预测 $Q_{0.99}(\text{exc\_ratio})$ 的 `QuantilePredictor`（附带溢出重分配或两段式解码与 raw-fallback 释放契约）、内置 Slab/TLSF 回收的有界 `PinnedStagingPool`（独立 `raw_pinned_quota` + D2H 背压），并在 `step` 边界主动执行 `_reap_completed_h2d(wait=True)` 及清理已消费 `_records` / `_handles` / `cudaEvent_t`，根除 `async_raw` S2 退化与步间事件泄漏。
   - **P1-1 & P1-2**：实现 `(StorageWeakRef, storage_offset, size, stride, dtype)` 安全去重与 `dtype == torch.bfloat16` 门控；将每张量 4 个 `Event(enable_timing=True)` 降为组级非计时 CUDA Event。
2. **S2 复测验证方案与达标门槛**
   - 沿用 [phase0_phase1_evaluation.md](../reports/phase0_phase1_evaluation.md) 的 S2 配置（`batch=16, seq=1024, hidden=1536, layers=16`，独立子进程规避 WSL2 跨模式 `CUDACachingHostAllocator` 滞留）及 S3-A `L=24` 边界验证。
   - **Phase 0 准出硬门槛**：
     1. **数值与完备性**：全模式 `loss_end` 与 `resident` 绝对差 **`0.0`**，`packed_tensors == unpacked_tensors`。
     2. **S2 性能对照基线改用有界路径（门槛重写）**：~~消除 `async_raw` 退化：S2 `async_raw` 步时从 `3.000 s` 压回 `<= 0.95–1.05 s/step`~~ —— 经 §2.3.1 实测，该门槛**不可达且归因错误**：`async_raw` 的锁页缓冲即存储、仅在反向 H2D 后释放，无界驻留是其固有语义，无法套用有界预算（施加后极小规模即挂死）。改为以下可验证口径：
        - **`async_raw` 基线仅在活跃锁页 `<= 4 GiB` 的规模上有效**（`batch=8` 实测 `0.261 s/step` 平稳）；S2 及以上规模**不再以 `async_raw` 作为性能基线**，报告中须显式标注该限制。
        - **S2 对照基线改用**：同步 `raw`（`0.945–0.990 s/step`，锁页 `10546.3 MiB`）与有界 `async_adacode`（收口前 `eb373bf` `0.827 s/step`；收口后 `6ebc4c0` `warmup=2, steps=5` 同口径下默认非 NT `0.972 s/step`、开启 `--use-nt-stores` **`0.775 s/step`**，锁页 `1490.1 MiB`）。
        - **新增硬门槛**：`async_adacode` 的活跃锁页驻留须保持有界（`peak_pinned_bytes <= staging_budget`），因为在本平台上无界驻留是性能退化源而非仅内存口径。
     3. **内核微基准与 S2 去重端到端 Pareto 双档门槛（拆开纯内核速率与端到端策略权衡）**：
        - **3a（纯内核 1-Pass 零拷贝微基准）**：9800X3D 8 核对 48/192 MiB 载荷走 1-Pass 零拷贝（含 NT Store / L3 分块）聚合有效编码速率由 `~1.6 GB/s` 跃升至 **`>= 20–24 GB/s`**（单核有效速率从 `0.266–0.281 GB/s/core` 提升至 **`>= 2.5–3.5 GB/s/core`**，提升 **9×–13×**）。
        - **3b（S2 去重后 7.55 GiB BF16 端到端 Pareto 双档）**：
          - *全压缩保压缩率档（`Strict-Compress`）*：保持 **`~28.1%`** 压缩率与 **`~24%+`** 主机内存节省，步时从 `9.07–9.74 s` 压降至受 8 核双通道 DDR5（`~65–85 GB/s`）物理带宽约束的 **`~1.5–2.5 s/step`**；
          - *Deadline 旁路保步时档（`Deadline-Aware`）*：通过控制器动态限流将压缩载荷控制在 DDR5 预算内、短寿命/溢出流走 `raw_pinned_quota`，将端到端步时压降至趋近 **`raw`/`async_raw` 量级（`~1.0–1.5 s/step`）**，同时保持显著可测的主机峰值与锁页节省，形成清晰 Pareto 前沿。
3. **Phase 0 收口终验总结（`6ebc4c0`，全项达标 ✅）**
   - **工程交付与正确性闭环**：P0-1..P0-4 与 P1-1..P1-2 全量合入并在跨平台完成终验。本地 9800X3D + RTX 5070 Ti（`6ebc4c0`）下 `./native/build/test_adacode`（`x86-AVX2`）、`./native/build/test_runtime` 与 `unittest` **`63/63`**（0 跳过）全过；`c1506d9` 亦在 Colab T4（`64/64`）与 Apple M5（`ARM64-NEON`）全过。全模式满足 `loss_delta == 0.0`、`packed_tensors == unpacked_tensors`、`8/8` 算子回放 `bit_exact=true`。
   - **纯内核微基准超越 Gate 3a**：默认关闭多线程劣化项 `use_nt_stores` 并收敛 `16 MiB` Arena 分块后，9800X3D `48 MiB 8T` `ZeroCopy_1P` 达 **`62.88 GB/s`**、`Dec_1P` 达 **`83.27 GB/s`**、`Store_Sync` 从旧 NT 基线 `29.76 GB/s` 跃升至 **`40.97 GB/s`（`+37.7%`）**；`192 MiB`（击穿 `96 MiB` L3）8T `Store_Sync` 达 **`25.87 GB/s`**（`3.23 GB/s/core`）、`ZeroCopy_NT` 达 **`31.18 GB/s`**，`9/9` 行 `BitExact = PASS`。
   - **S2 同口径闭环与双红线守恒**：在 `warmup=2, steps=5` 同口径独立子进程终验中，S2 `async_adacode` 默认非 NT 达 **`972.3 ms/step`**（快于同口径 `raw` **`989.6 ms/step`**），显式开启 `--use-nt-stores` 消除 `> LLC` 写分配 RFO 后进一步压至 **`775.3 ms/step`**（**`-21.7%`** vs `raw`，较早期 `9744.0 ms` 提速 **`12.6×`**）；GPU 峰值显存压低 **`75.6%–76.1%`**（`9330.6 → 2229.7–2277.2 MiB`）、`peak_host_bytes` 降至 **`6049.1 MiB`**（`-42.6%` vs `raw`）、`peak_pinned_bytes` 恒定收敛于 **`1490.1 MiB <= 1536 MiB`**，`arena_peak_committed_bytes` 从 `eb373bf` `7372.0 MiB` 骤降至 **`5553.0 MiB`（`-24.7%` / `-1819 MiB`，冗余仅 `+2.1%`，`0` 溢出）**。
   - **流入 Phase 1 的关键物理认知（LLC 工作集 NT-Store 交叉规律）**：`<= 48 MiB`（`<= 96 MiB` L3 驻留）及低核数（`<= 2 vCPU`）场景普通写性能显著更优（`+31%–38%`），而 `>= 192 MiB` / `> LLC` 大流式载荷（如 S2 `7.80 GiB/step`）开启 NT Store 可消除 DRAM RFO，带来端到端 **`-20.3%`** 步时缩减与 **`-31.8%`** 解码提速。详细实测归档见 [phase0_phase1_evaluation.md](../reports/phase0_phase1_evaluation.md)。

---

### 4.2 Phase 1：单卡 `TP=1, PP=1` 原型与 1F1B 生命周期仿真 vs 真实接入

Phase 1 在本地 **RTX 5070 Ti（`sm_120`, `16,303 MiB` 总显存 / `~12.3 GiB` 空闲显存）+ PyTorch `2.11.0+cu128` + CUDA `12.8` + WSL2（`22.87 GiB` RAM / `16.50 GiB` 锁页硬边界 / `8` 逻辑核）** 上完成从接缝验证到单卡真实 Megatron 烟雾跑通。

#### 1. 本地 `sm_120` + WSL2 部署与运行硬约束清单（基于 Megatron-Core/TE 上游源码与实机核查）
- **单卡仍需初始化分布式环境**：尽管 `TP=1, PP=1` 下 `forward_backward_no_pipelining` 只逐微批次前向-反向，但 `PipelineOffloadManager.post_warmup_callback()` 中的 `print_offload_summary_table`（`line 77`）与 `pg_collection.pp.rank()` 硬性要求 **`torch.distributed.is_initialized() == True`**，单卡启动必须先初始化 1-rank 进程组并调用 `initialize_model_parallel(1, 1)`。
- **必配环境变量**：必须导出 **`NVTE_CPU_OFFLOAD_V1=1`**（`arguments.py:1828-1830`），否则 TE 算子跳过 `mark_not_offload` 导致权重被误卸载。
- **PyPI 依赖冲突与 `sm_120` 源码构建陷阱**：
  - PyPI 上的 `megatron-core==0.20.1`（`[te]` extra）与 `transformer-engine-torch >= 2.14.0` 硬编码依赖 `transformer_engine_cu13` 且 `transformer_engine_torch` 仅提供 sdist；而 PyPI 最后一版 `cu12` 轮子（`2.13.0`）低于 FGAO + TE CUDA Graphs 所要求的 `>= 2.14.0`。
  - **正确装法**：安装 `megatron-core` 时**不带 `[te]`**（核心仅依赖 `torch>=2.6.0, numpy, packaging`），并针对本机 `CUDA 12.8` 从源码编译 `TransformerEngine`：`NVTE_RELEASE_BUILD=0` 配合 `--no-build-isolation`，必须设置 **`NVTE_CUDA_ARCHS=120`**、**`NVTE_WITH_NCCL_EP=0`**（跳过 NCCL EP 子模块并规避 `libcuda.so.1` 链接报错 `#3381`），并严格限制 **`MAX_JOBS=2` 或 `3`**（默认 8 核并发编译 `nvcc` 模板必然在 `22.87 GiB` 宿主机触发 RAM OOM 杀进程）。
  - **实测结论：接缝验证本身不需要 TE，上述源码编译可推迟到真实 TE 算子接入阶段**。FGAO 生命周期中唯一的 TE 依赖是 `PipelineOffloadManager.__enter__`/`__exit__` 里对 `megatron.core.extensions.transformer_engine.cpu_offload.CPUOffloadEnabled` 布尔标志的翻转（`megatron/core/pipeline_parallel/fine_grained_activation_offload.py` 的 `__enter__`/`__exit__`，0.20.1 约在第 840 / 854 行），桩掉该模块即可驱动真实的 `PipelineOffloadManager` / `ChunkOffloadHandler`。已由 [scripts/run_megatron_fgao_seam_smoke.py](../../scripts/run_megatron_fgao_seam_smoke.py) 在 `6ebc4c0` 复验通过（`batch=4, seq=512, hidden=1024, layers=8`）：`resident` `20.86 ms` / `836.6 MiB` vs `fgao` `34.93 ms` / `576.4 MiB`，稳态卸载 `616.2 MiB/step`，`loss_end` 绝对差 **`0.0`**（`PASS`）。
  - **建模陷阱**：`post_warmup_callback` 的 reload margin 取自 `get_max_deduplicated_groups()`，即**不同组名的个数**，并为每个组名保留最后一组在 GPU。若每个 layer 使用互不相同的组名，margin 会等于组总数导致**全部留在 GPU、稳态零卸载**；必须与 Megatron 一致，让少量模块名（`attn_norm` / `qkv_linear` / `mlp_norm` 等）跨层重复。
- **`sm_120` 运行时与 WSL2 WDDM 锁页规避**：
  - **规避 TE `#3299`**：RTX 5070 Ti（`sm_120`）每 block 仅 100 KB 共享内存（低于数据中心 `sm_100`），TE 的 `is_supported_by_CC_100()` 在 FP32 输入下调度 `cast_gated_tma` 会报 `CUDA error: invalid argument`——本地训练**必须全程运行 `bf16`/`fp16`**。
  - **单卡不可用项**：`fused_moe_op` 卸载依赖 `moe_megakernel_backend="te"`，而后者硬要求 `EP >= 2`（`transformer_config.py:2011`），单卡无法验证该具体 op（可用普通 `TEGroupedMLP` 的 `expert_fc1`/`moe_act`/`fused_group_mlp` 替代）。
  - **规避 WSL2 WDDM 锁页膨胀**：WSL2 下 `cudaHostAlloc` 经过 `/dev/dxg` + Hyper-V VMBus + Windows WDDM，页锁定额度与分配延迟均比裸机 Linux 更严苛；`use_cpu_pool=False` 的 MoE 变长张量按 2 的幂次分配极易触及 `cudaErrorMemoryAllocation`。必须开启 **`--fine-grained-offloading-buffer-size-gib`**（建议设为 **`2.0–4.0` GiB**，利用 `.venv` 已就绪的 `cuda-bindings 12.9.7` 预申请单块对齐缓冲），并在该预注册区内部运行 `PinnedStagingPool` 的 **slab / TLSF 局部回收分配器**（禁用仅 `_live == 0` 归零的原生 bump 语义）守住宿主机内存边界。
  - **小层数 `is_offload_margin` 口径**：`post_warmup_callback()` 会将 `--offload-modules` 中每类模块的最后一个组设为 `is_offload_margin=True`（留在 GPU），因此单卡跑 4–8 层小模型时约有 `12.5%–25%` 的组不会产生卸载流量，属于正常机制而非 Hook 漏抓。

#### 2. 工程性价比对比：「独立单卡 1F1B microbatch 模拟测试」vs「本地真装 Megatron-Core + TE」

| 评估维度 | 方案 I：独立单卡 1F1B 调度垫片 (`ChunkOffloadHandler` Mock) | 方案 II：本地真装 Megatron-Core + 源码编译 TE (`TP=1, PP=1`) |
|---|---|---|
| **环境构建成本** | **极低（< 0.5 天）**：零新 C++/CUDA 外部编译，直接基于 `.venv`（PyTorch `2.11.0+cu128`）构建模拟 $P$ 级 1F1B / VPP 微批次队列并复用 `OffloadTensorGroup` / `ChunkOffloadHandler` 接口契约 | **中高（1–2 天）**：需源码编译 TE `>= 2.14.0`（`MAX_JOBS=2/3`, `NVTE_CUDA_ARCHS=120`, `NVTE_WITH_NCCL_EP=0`），并调通 1-rank `torch.distributed` 与 Megatron `GPTModel` 配置 |
| **1F1B 多微批次覆盖度** | **高（核心优势）**：单卡上即可构造 $P=4, M=8\text{–}16$ 交错微批次流、重放真实长 `lifetime_ms`、压测 `SharedArenaPool` 在非 LIFO 交错释放下的碎片与 `PinnedStagingPool` 死线旁路 | **低（结构性盲区）**：`TP=1, PP=1` 走 `forward_backward_no_pipelining`，逐个 `fwd(mb_i) -> bwd(mb_i)` 立即消费，**无法产生跨微批次激活堆叠**，测不出 1F1B 真实 `t_need` 分布 |
| **框架边界真实性** | **中等**：无法自动暴露上游 `NVTE_CPU_OFFLOAD_V1=1`、`CheckpointWithoutOutput`、TE FP8 物化权重过滤或 `TECudaGraphHelper` 的隐蔽耦合错误 | **极高（不可替代）**：真实验证 Megatron Autograd `GroupStart/Commit`、`mark_not_offload`、Selective Recomputation 互斥与 TE CG `external=True` 事件桥 |
| **WSL2 `22.87 GiB` 风险** | 可精确把模型与微批次张量控制在 `~4–10 GiB` 内，安全可靠 | 编译阶段（`nvcc`）与大负载运行阶段均贴近 RAM / 锁页红线，需严格把控并发数与 `--fine-grained-offloading-buffer-size-gib` |
| **综合推荐定位** | **高频主测路径（验证调度、池碎片、EDF 与死线策略）** | **接缝合规与兼容性烟雾验证路径（验证 Hooks、TE、SAC、TE CG）** |

> **工程结论**：两者**互补而非二选一**——先用**方案 I** 在单卡上跑通 1F1B/VPP 多微批次交错调度与 `SharedArenaPool`/`DeadlineAdmitController` 闭环，同时并行以低风险配置编译并运行**方案 II** 做 2–4 层小模型（`bf16`, `NVTE_CPU_OFFLOAD_V1=1`）接缝烟雾测试，把多卡昂贵机时留给 Phase 2 真实分布式评测。

#### 3. Phase 1 调整后执行计划（基于 Phase 0 终验结论）

结合 Phase 0 终验数据与单卡 1F1B 实测，Phase 1 的基座已完成验证，后续工作按以下两条精准主线推进：

- **已完成基座**：
  - **方案 I 单卡 1F1B（`ChunkCodecSession`, `P=4, M=8`）已在 Colab T4（`c1506d9`）与本地 9800X3D + RTX 5070 Ti（`6ebc4c0`）双平台闭合**：跨步校准均实现 **`528/528 (100%)`** 命中、`arena_peak_committed_bytes` 降至 **`96.00 MiB`**，紧死线（`slack=0.05 ms, raw_quota=8 MiB`）下双平台均真机实证三路准入分流（5070 Ti `(C:247, R:22, BP:259)`、T4 `(C:0, R:34, BP:494)`），且全程 `loss_delta == 0.0`；
  - **免 TE 的 `megatron-core==0.20.1` FGAO 接缝冒烟**（[scripts/run_megatron_fgao_seam_smoke.py](../../scripts/run_megatron_fgao_seam_smoke.py)）已复验通过，确认无须先重编 TE 即可直接驱动真实 `PipelineOffloadManager` / `ChunkOffloadHandler`。
- **P1-A（主线）：将 `ChunkCodecSession` 挂载至真实 `Megatron-Core 0.20.1` FGAO 双方法接缝（免 TE 先行 + 大张量实测）**：
  1. 严格遵循 §3.3 最小接缝面：仅替换 `ChunkOffloadHandler.offload` 与 `ChunkOffloadHandler.reload`，并在 `on_group_start_backward` / `pre_reload_last_layer` 触发 Stage 1 纯 CPU 预解码，不触碰 `schedules.py`；已实现于 [megatron_fgao.py](../../src/act_cpu_offload/offload/megatron_fgao.py)（含 `MegatronFGAOAdaCodeAdapter`、`patch_megatron_fgao`、`validate_fgao_compatibility`、`install_te_cpu_offload_stub` 与 `ensure_nvte_cpu_offload_v1`）；
  2. 已沿用免 TE 的 `CPUOffloadEnabled` 桩驱动真实 `PipelineOffloadManager` 构建**大张量基准**（[run_megatron_fgao_bench.py](../../scripts/run_megatron_fgao_bench.py)，每组 `>= 1M` 元素，贴近 S1/S2 规模，规避小垫片 `bs=4, hidden=512` 32 次微小 chunk 放大 Python 固定调度开销的问题），系统对比 `resident`、`Native FGAO Raw` 与 `FGAO + AdaCode (strict / deadline)` 的 `loss_delta == 0.0`、显存/主存/锁页峰值及端到端步时收益。**现已在 Google Colab `Tesla T4` 与本地 `AMD Ryzen 7 9800X3D + RTX 5070 Ti`（真实 `megatron-core==0.20.1`）双平台完成全尺寸闭环与三轮迭代优化**：
     - 完成 **R2 + R3 系统工程优化**：单一连续 4 KiB 对齐双端合并 `PinnedStagingPool`（需求缓冲低端增长、推测与 `raw_quota` 缓冲高端增长，`staging_pool_misses: 44–93 → 1`、`0` Arena 溢出）、C++ `SliceScratch` 复用池 + `2 MiB` 切片 + `wait_next_encode` 乱序完成队列、`_decode_pool` 限流至 4 线程、32 MiB 组内早期 D2H flush、Warmup 校准表防毒化修复（`100%` 校准命中）以及 `_RawOffloadPeakObserver` 补齐 MoE `use_cpu_pool=False` 非池化锁页观测；全量回归 **`76/76` Python 单测（0 跳过）** + `test_adacode` / `test_runtime`（含 Test 5）全过；
     - **RTX 5070 Ti 实测核心指标**（完整对比与 8 核 Roofline 归因见 [phase0_phase1_evaluation.md §4.5](../reports/phase0_phase1_evaluation.md#L281-L355)）：Dense S2（`16L, H=1536, M=1`）GPU **`-64.3%`**、Host **`-28.2%`**、锁页 **`-77.3%`**；MoE+1F1B（`8L, M=4, staging=768 MiB`）步时较 R1 降 **`-22.6% ~ -26.5%`**、相对修正 `fgao_raw`（`5058.00 MiB`）Host **`-28.4%`** / 锁页 **`-84.9%`**；Large MoE+1F1B（`10L, M=6, wmbs=3, staging=1024 MiB`）GPU **`-74.3%`**（`9255.74 → 2374.24–2375.11 MiB`）、相对修正 `fgao_raw`（`9552.00 MiB`）Host **`-28.4%`**（`6842.83 MiB`） / 锁页 **`-89.3%`**（`1020–1023 MiB`），`fgao_adacode_deadline` 处于 8 核 Roofline `0.96×–1.14×` 区间且全模式 **`loss_delta == 0.0`**：
     ```bash
     cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
     cmake --build native/build -j --target act_codec_shared test_adacode test_runtime bench_phase0
     ./native/build/test_adacode && ./native/build/test_runtime
     PYTHONPATH=src python3 -m unittest discover -s tests -v

     # 免 TE 驱动真实 Megatron-Core 0.20.1 FGAO 大张量基准（独立子进程隔离 WDDM/HostAllocator）
     PYTHONPATH=src python3 scripts/run_megatron_fgao_bench.py \
       --backend megatron --mode all --isolate-subprocesses \
       --layers 16 --batch-size 8 --seq-len 1024 --hidden-size 1536 \
       --min-offloaded-tensor-size 1048576 --warmup 2 --steps 5 \
       --staging-budget-mib 1536 --raw-quota-mib 256 --prefetch-depth 6 \
       --max-inflight-h2d-fraction 0.35 --nt-store-policy auto --bf16-fallback native \
       --json-out docs/benchmarks/phase1_wsl_5070ti_megatron_fgao_dense_auto.json
     ```
  3. 后续在配备 `TE >= 2.14.0` 的节点按需执行真实 TE 源码构建（本地 WSL2 可用 `NVTE_CUDA_ARCHS=120`, `NVTE_WITH_NCCL_EP=0`, `MAX_JOBS=2/3`, `NVTE_CPU_OFFLOAD_V1=1`），补齐真实 TE 算子、Selective Recomputation（SAC）互斥校验与 TE CUDA Graph 兼容性验证。
- **P1-B（运行时同步优化，已全平台实证 ✅）：将 `use_nt_stores` 升级为尺寸/工作集自适应路由（`nt_store_policy`）**：
  - Phase 0 与 Phase 1 双平台终验证实：在 2 vCPU T4 上 `auto` 自动保留常规写回避劣化；在 9800X3D（`96 MiB` L3, `8` 核）上，`S2 nt=auto`（`750.90 ms, p50=729.21 ms`）同时击败 `off`（`-19.9%`）与 `on`（`-5.6%`），Megatron Dense S2 `auto` 较 `off` 提速 **`-13.6% / -15.0%`**（并保留 `--nt-store-policy on` 用于已知纯流式场景的手动微调）。
  - 已在 C++ `HostStoreConfig` / `CompressedHostStore`（[runtime.hpp](../../native/include/act_codec/runtime.hpp)、[runtime.cpp](../../native/src/runtime.cpp)）、[native_runtime.py](../../src/act_cpu_offload/codecs/native_runtime.py) 与各 Python 运行时/CLI 中完成 `nt_store_policy ∈ {auto, off, on}`（结合单张量尺寸 `>= 4 MiB`、活跃 Arena 工作集越过自适应检测 LLC 与 `effective_workers > 2` 门槛）全量落地。

---

### 4.3 Phase 2：多卡真实 1F1B/VPP + Llama / Qwen / MoE 系统级评测矩阵

在多卡服务器（如 4×/8× GPU PCIe Gen5 / NVLink 节点，含双路多核 CPU 与充足 Host DRAM）部署集成后，开展系统级对比评测：

1. **对照基线与配置组**
   - **Baseline-1（Native FGAO Raw, Pool Mode）**：Megatron 原生 `--fine-grained-activation-offloading`（`buffer_size_gib=0`）。
   - **Baseline-2（Native FGAO Raw, Fixed Buffer）**：Megatron 原生 FGAO + `--fine-grained-offloading-buffer-size-gib`（固定锁页大池）。
   - **Baseline-3（SAC + FGAO Raw）**：Megatron Selective Recomputation（`layernorm`, `moe_act`）+ FGAO Raw。
   - **Ours-Strict（Megatron-AdaCode Strict Compress）**：全选定模块压缩，关闭动态旁路（检验峰值 Host DRAM 极限降幅）。
   - **Ours-Deadline（Megatron-AdaCode `score_deadline_aware`）**：启用 `SharedArenaPool` + $Q_{0.99}$ 预留 + 有界 `PinnedStagingPool` + `1F1B t_need` 在线旁路与 EDF 解码提级（主力生产配置）。
2. **模型、并行负载矩阵与多 Rank 部署约束**
   - **Dense Llama / Qwen 系列（7B–32B 级代表性拓扑）**：`TP=1..4, PP=2..4, VPP=1..4`，扫描上下文长度 `S ∈ {4K, 16K, 32K, 64K}` 与 `activation_offload_fraction ∈ {0.5, 1.0}`，验证 1F1B Stage 0 与 VPP 下长 `lifetime` 压缩效益。
   - **Sparse MoE（如 Qwen-MoE / Mixtral 拓扑，`TEGroupedMLP`）**：重点覆盖动态 token 分布下的 `expert_fc1`, `moe_act`, `fused_group_mlp`（开启 `EP >= 2` 后补充 `fused_moe_op` 与 `--delay-offload-until-cuda-graph`），对比原生 `use_cpu_pool=False` 锁页膨胀与 `SharedArenaPool` 稳定表现。
   - **TE CUDA Graph 组合验证**：在满足 `TE >= 2.14.0` 节点上开启 Dense/MoE TE CG + `Ours-Deadline`，核验图内零重捕获与稳态无误差。
   - **多卡多进程 NUMA、非对称配额与 FP8 适用边界**：
     - **每 Rank 线程池配额与 NUMA 绑定**：禁止沿用 [adacode.cpp:219](../../native/src/adacode.cpp#L219) 按 `hardware_concurrency()` 建池导致 8 个 Megatron rank 进程 8× 线程超订；每 rank 工作线程数严格配置为 `cores_per_socket / gpus_per_socket - reserve(NCCL/PyTorch/dataloader)`，并按 `LOCAL_RANK` 将 C++ 池线程与 `SharedArenaPool`/`PinnedStagingPool` 物理页绑定到对应 GPU 直连的 PCIe NUMA Socket（`pthread_setaffinity_np` + `mbind`），防止跨 Socket 访存带宽腰斩；
     - **按 `pp_rank` 非对称主机配额**：在 1F1B 下早期 Stage 滞留微批次数是末 Stage 的 $P$ 倍，`SharedArenaPool` 与 `raw_pinned_quota` 上限须按 `pp_rank` 非对称切分；
     - **FP8 混合精度适用边界**：AdaCode 专为 BF16 的 8-bit 指数域设计，主战场是 BF16 混合精度激活；在 `--fp8-format hybrid/e4m3` 训练下，TE 线性层已直接保存 1-byte FP8 张量，接缝 A 将其跳过编码留作 Raw，仅对仍以 BF16 保存的 `core_attn`/`norm`/残差/BF16 MoE 激活启用压缩。
3. **核心评测指标与验收门槛**
   - **Host DRAM 峰值与锁页峰值（按模型架构指数熵边界分层验收）**：依据 [system_model.py:92-108](../../src/act_cpu_offload/analysis/system_model.py#L92-L108) 与 [background_and_algorithm.md](background_and_algorithm.md)（计入 5% 池开销与 staging 后净降 `25%` 需约 `压缩率 >= 31.5%`）及 [activation_adacode_report.md:373-388](../reports/activation_adacode_report.md#L373-L388)（SwiGLU `24.6%–25.9%`、MoE `25.2%–25.9%`、ReLU `31.3%–37.1%`）：
     - **Dense SwiGLU（Llama/Qwen）与 Sparse MoE**：`peak_host_bytes` 相比 Native FGAO Raw 净缩减 **`>= 18%–22%`**（`Ours-Strict`）与 **`>= 15%–20%`**（`Ours-Deadline`，计入 staging、碎片与非 BF16 张量后）；
     - **ReLU / 高稀疏模型（如 OPT 类结构）**：`peak_host_bytes` 净缩减 **`>= 25%–30%`**；
     - **共性锁页收敛指标**：所有架构下 `peak_pinned_bytes` 相比 Native FGAO Raw（pool 模式）暴降 **`>= 70%–85%`**，且恒定收敛于预设 `PinnedStagingPool` 配额（MoE 场景无跨步增长）。
   - **有效 DRAM 带宽放大率**：实测 CPU 内存总线流量受 `score_deadline_aware` 门限与 NT Store 控制，不因盲目压缩导致带宽打穿内存通道，总体控制在预设 $(6-2p)D$ 预算内。
   - **步时重叠率与端到端吞吐损失**：相较于 Baseline-2/3，`Ours-Deadline` 在目标 $\lambda = 5\text{–}10\text{ GB/s/GPU}$ 工作区实现 **`>= 85%–95%` 后台解码预取命中率**，端到端训练步时损失控制在 **$\le 2\%$**（[background_and_algorithm.md](background_and_algorithm.md) 既定目标）。
   - **容量换规模净收益（同等 Host DRAM 预算）**：在固定主机内存上限（如每节点受限内存预算）下，量化展示 Megatron-AdaCode 相较 Raw FGAO 可额外承载的**最大微批次数 $M$**、**最大序列长度 $S$** 或 **减少重计算后带来的端到端步时净加速**。

---

## 5. 关键架构风险与待用户拍板的设计决策

### 5.1 关键架构风险矩阵

| 风险类别 | 触发场景与技术根因 | 工程缓解措施 |
|---|---|---|
| **1. 主机 DRAM 通道饱和与 RFO 放大风险** | 8×GPU 高并发卸载下 x86 RFO 将实际流量推至 $(8-3p)D \approx 7.15D$（10 GB/s/GPU 逼近 `570 GB/s`），叠加 8 进程线程超订或跨 Socket 访存拖慢 `decode` 反噬 GPU 步时 | 启用自适应 `nt_store_policy=auto`（`> LLC` 大张量/大工作集自动切换 **Non-Temporal Streaming Store**，小块保持常规写避开 WC 争用）与 2–4 MiB L3 分块把流量压回 $(6-2p)D$；严格启用 `DeadlineAdmitController` 控 $\lambda_{\text{compress}}$；统一线程池以 `<1 ms` 切片级 `DEMAND_DECODE > PREFETCH_DECODE > ENCODE` 抢占保护反向；按 `cores_per_socket / gpus_per_socket - reserve` 建池并绑定 GPU 同侧 NUMA（`pthread_setaffinity_np` + `mbind`） |
| **2. MoE 动态 Shape 与 `PinnedActivationBuffer` 冲突** | MoE 路由导致每步 `expert_fc1`/`moe_act` 长度跳变：`OffloadTensorPool` 不缓存该组导致内存涨，原生 `PinnedActivationBuffer` `_live == 0` 才归零的 bump 机制在 1F1B 稳态无法局部归还 | 压缩载荷存于支持变长合并的 `SharedArenaPool`；`PinnedStagingPool` 已升级为单一连续 4 KiB 对齐**双端地址有序首适应合并锁页 Arena**（短寿命 D2H 需求由低端分配，长寿命推测/`raw_quota` 由高端分配，`misses == 1`、`0` 溢出已在 RTX 5070 Ti WSL2 动态 `0.5×/0.75×/1.0×` MoE 实证）；`QuantilePredictor` 按 **shape 无关的 `exc_ratio`** 预测 $Q_{0.99}$ 预留；`NativeAdjusterTable` 按 `(pp, vp, layer_id, group, op_role)` 键控 |
| **3. CUDA Graph 与 PyTorch 版本演进限制** | `full_iteration` CG 依赖 PyTorch `set_override_stale_capture_stream`（PyTorch 2.11 缺失）；TE CG 要求静态锁页地址且 CPU 不能 signal `cudaEvent_t` | 运行时检测 API 存在性自动屏蔽 `full_iteration` CG；TE CG 优先走 `--delay-offload-until-cuda-graph`，若图内使用静态锁页则采用**跨微批次 Ping-Pong 槽位复用** + **D2H/H2D 槽位隔离** + **`cudaGraphLaunch` 前 CPU 等待解/编码完成的栅栏** |
| **4. 压缩率漂移、FP8 边界与 32-bit 长度溢出** | 不同模型/层分布差异大（SwiGLU `24.8%–25.9%` vs ReLU `31.5%–37.1%` vs FP8/高熵张量）；`Header.num_elements` 为 `uint32_t` | 接缝 A 严格门控 `dtype == torch.bfloat16`（FP8 线性输入自动走 Raw 零浪费）；保持 C++ `nbits=0` 膨胀即退回与 `score_deadline_aware`；保留 `codebook_version` 与周期 1%–5% 采样校准；对超 `uint32_t` 平铺张量强制校验并自动分片 |

---

### 5.2 四项待用户拍板的设计决策

进入 Phase 0/1 编码实施前，需用户对以下 4 项关键架构权衡做出拍板：

1. **决策一：Phase 1 本地 RTX 5070 Ti 环境的验证路径选择**
   - **选项 A（推荐）：先垫片仿真闭环，并尽早跑轻量小模型真装烟雾** — Phase 0 完成后，先在单卡用独立 1F1B/VPP 多微批次调度垫片（Mock `ChunkOffloadHandler` / `OffloadTensorGroup`）跑满交错调度、`SharedArenaPool` 与死线旁路回归，同时尽早按 `MAX_JOBS=2/3` 源码编译 TE+Megatron 做 2–4 层 `bf16` 接缝兼容性烟雾测试（及早锁死 `NVTE_CPU_OFFLOAD_V1=1` 与 `ChunkOffloadHandler` 真实签名，防止垫片契约与上游漂移）。
   - **选项 B：直接全力转向本地源码编译真装 Megatron-Core + TE** — 立即投入构建完整 Megatron 环境作为所有集成开发底座。
   - **权衡建议**：因单卡 `TP=1, PP=1` 原生 Megatron 走 `no_pipelining` 不会堆叠微批次，且 WSL2 源码编译 TE 耗时并受 `22.87 GiB` RAM 约束，**强烈推荐选项 A**，用垫片快速打磨调度核心，再用真装验证接口合法性，多卡机器就位后直接进入 Phase 2。

2. **决策二：在线异步压缩与调度的默认运行策略**
   - **选项 A（推荐）：默认严格 Deadline 保步时（`score_deadline_aware`）** — 只要队列积压或剩余 `lifetime_ms` 预测无法在 `t_need_est` 前完成编解码，短寿命组走有界 `raw_pinned_quota` 锁页直存，高水位积压走 D2H 背压，确保端到端训练吞吐损失 $\le 2\%$。
   - **选项 B：默认强保主机内存压缩率（类似 `--no-encode-bypass`）** — 强制对所有符合压缩率阈值的张量执行压缩，即使偶尔错过 `t_need` 引发少量反向等待也在所不惜。
   - **权衡建议**：训练系统首要硬指标通常是训练吞吐（Token/s），突发步时毛刺在分布式同步时会通过 AllReduce 放大到全部 GPU，**推荐默认选项 A**，同时保留命令行 `--strict-compress` 开关服务于极端主机内存受限场景。

3. **决策三：C++ 运行时与 Python/PyTorch 绑定层演进方式**
   - **选项 A（推荐）：纯 C++17 `pybind11`/`nanobind` 扩展（不链接 `libtorch`，配合两段式解耦预取）** — 在“两段式解耦预取”下，PyTorch `Tensor` 创建、`untyped_storage().resize_()` 与 `copy_()`/`_reload_event` 全部留在 Python 主线程；C++ 扩展层仅通过裸 `data_ptr()` 与原始 `cudaStream_t` / `cudaEvent_t` 句柄（可选轻依赖 `cudart`）驱动 `SharedArenaPool`、`PinnedStagingPool`、`NativeAdjusterTable` 与统一 block-range 线程池。完全消除跨边界 GIL 争夺的同时，彻底避开 `torch.utils.cpp_extension` 链接 `libtorch` 带来的 CXX11 ABI、GCC/`nvcc` 版本耦合与重编译成本。
   - **选项 B：继续扩展纯 C-ABI `libact_codec.so` + `ctypes` / Cython** — 维持最小纯 C 共享库接口，继续由 Python 层管理全部事件与队列调度。
   - **权衡建议**：**Phase 0 可用选项 B 快速完成无 GIL 指针接口补丁并在 S2 验证内核极限**；面向 Phase 1/2 Megatron 融合，**最终推荐切向不依赖 `libtorch` 的选项 A**，兼得零 GIL 调度性能与零 PyTorch ABI 构建负担。

4. **决策四：Megatron 主机锁页池与压缩存储池的协同方式**
   - **选项 A（推荐）：固定小配额 Slab `PinnedStagingPool` + 可分页 `SharedArenaPool` 分离架构** — 仅保留 `1–2 GiB`（或 `--fine-grained-offloading-buffer-size-gib` 切出的）锁页区间，在内部运行可即时回收的 **Slab/TLSF 自由链表** 专做 D2H/H2D 周转与有限 `raw_pinned_quota`，压缩后的 `ADAC v1` 载荷全部落入可分页的 `SharedArenaPool`（`malloc`/`mmap` 实内存）；在 WSL2（`16.50 GiB` 锁页 ceiling）和容器化/受限锁页配额节点上最安全，且能使 `peak_pinned_bytes` 相比 Raw FGAO 暴降 70%–85%。
   - **选项 B：直接将整块 Megatron `PinnedActivationBuffer` 改为全锁页压缩池** — 所有压缩载荷与 raw staging 共享同一块大 `cudaHostAlloc` 区域（仅当在 Bare-metal Linux 大锁页节点上时可评估，仍需替换其 `_live == 0` bump 分配器为 TLSF 才可回收复用）。
   - **权衡建议**：**推荐默认采用选项 A**，因为“只让活跃 DMA 窗口锁页、大量长寿命冷压缩块驻留普通物理 DRAM”才符合服务器内存分层经济学；在裸机多卡大内存节点开启 TE CUDA Graph 时，遵循第 3.4.4 节“跨微批次 Ping-Pong 静态槽位复用 + D2H/H2D 隔离 + `cudaGraphLaunch` 前 CPU 所有权栅栏”映射至 `PinnedActivationBuffer` 的 `graph_reserved_bytes` 区间，既保静态地址又避免 $(2-p)D$ 内存膨胀。
