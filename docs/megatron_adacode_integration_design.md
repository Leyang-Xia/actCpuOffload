# Megatron-Core 细粒度激活卸载与 actCpuOffload (AdaCode) 融合技术设计文档

> **核心结论速览**：正面回答「是否引入 Megatron 并融合 actCpuOffload」——采用 **「内核提速先行 + 通用压缩存储抽象 + 首选接入 Megatron-Core FGAO」** 的三步走战略。
> 1. **必须先修内核再集成**：在当前 9800X3D + RTX 5070 Ti S2 基线（[5070ti_s2_w8_t1.json](../results/5070ti_s2_w8_t1.json)）中，端到端编码有效吞吐仅 **`0.281 GB/s/core`**（比 1×5070 Ti 全量流水隐藏需求低 **19×–29×**），直接套壳任何分布式框架都会被 CPU 严重阻塞；必须先在 Phase 0 消除 Python GIL 分配拷贝、C API `std::vector` 页错误与 `prior=nullptr` 2-Pass、`WorkerPool::call_mtx_` 全局锁与未去重/无池化损耗。
> 2. **用通用存储抽象解耦单卡开发与重型框架**：将宿主压缩池改造为框架无关的 `CompressedHostStore` / `ChunkCodecSession` 后端，单卡日常迭代不被分布式进程组和 Transformer Engine 源码构建绑死，同时可轻量适配 TE `cpu_offload` 与 TorchTitan `ActivationStore`。
> 3. **系统评测主战场锚定 Megatron-Core FGAO**：利用 `megatron/core/activation_policy/offload/` 原生 1F1B/VPP 微批次交错调度与 `OffloadTensorGroup` 语义边界，**不重写 1F1B 调度器**，仅在 `on_group_commit_forward` / `bulk_offload_group`（D2H 之后）与 `pre_reload_last_layer` / `bulk_reload_group`（H2D 之前）两处最小化接缝接入零拷贝、无 GIL 的 C++ AdaCode 引擎与 Deadline-Aware 调度器。

---

## 1. 战略评估与框架选型结论

### 1.1 正面回答：是否引入 Megatron 并融合 actCpuOffload？

答案是 **「系统评测主战场必须接入 Megatron-Core，但工程实施绝不能直接套壳现有的 `AsyncCudaAdaCodeOffload`」**。原因来自正反两方面的客观边界：

1. **停留在当前纯 PyTorch `saved_tensors_hooks` 路线无法验证真实系统收益**
   - **缺乏跨微批次长期驻留窗口（`lifetime_ms`）**：在单卡无流水线（或本仓库 [run_cuda_adacode_offload.py](../scripts/run_cuda_adacode_offload.py) 的 `ToyTransformer`）训练中，前向刚结束就立刻进入反向，激活消费严格呈 LIFO。对于最后几层或高吞吐短步时场景，留给 CPU 异步压缩并再解压的窗口极短，收益有限。
   - **缺失算子语义边界与线性逆序假设失效**：当前 [PrefetchScheduler](../src/act_cpu_offload/offload/async_pipeline.py#L100-L169) 在 `request_with_priority` 中硬编码线性逆序 `range(index, index - d - 1, -1)`（[async_pipeline.py:143-149](../src/act_cpu_offload/offload/async_pipeline.py#L143-L149)），一旦进入 Megatron 1F1B（`mb=0` 反向插在 `mb=1..P-1` 前向之后、`mb=P` 前向之前）、交错式 VPP 或 Selective Recomputation，线性索引假设彻底崩塌。
   - **误捕获与静态图不兼容**：通用 `saved_tensors_hooks` 难以优雅过滤重计算中间输出和工作区临时张量，且动态调用 `torch.empty(..., pin_memory=True)`（[async_cuda_adacode.py:577](../src/act_cpu_offload/offload/async_cuda_adacode.py#L577)）直接破坏 CUDA Graph 地址稳定性。
2. **Megatron 1F1B / VPP / MoE 是激活压缩最契合的主战场**
   - 在 $P$ 级流水线并行 1F1B 中，Stage $0$ 需跨越 $P$ 个微批次生命周期（Interleaved VPP 再放大，早期 Stage 与晚期 Stage 存在显著非对称滞留）；稀疏 MoE（如 `TEGroupedMLP`）的 `expert_fc1` / `moe_act` 激活随 Top-$k$ 路由膨胀且重算代价高，正是 AdaCode 在 [activation_adacode_experiment_report.md](activation_adacode_experiment_report.md#L16) 实测取得 **`1.3485×`–`1.4559×`** 压缩比（`Granite-MoE-1B` / `Qwen3-1.7B` / `OPT-1.3B`）的高价值载荷。
   - 同时，必须避免“重型框架耦合拖慢算法与 C++ 内核迭代”：在当前硬件（WSL2 22.87 GiB RAM + RTX 5070 Ti `sm_120` + CUDA 12.8）下直接把完整 Megatron+TE 作为唯一开发底座，会因源码编译时间、1-GPU 无多微批次堆叠和驱动锁页上限严重降低开发效率。

---

### 1.2 四条激活卸载技术路线横向对比

结合上游源码核查与本仓库现有实现，下表从架构粒度、分布式调度、显存释放、去重能力、锁页生命周期、CUDA Graphs 与重计算协同等维度对四套方案做严格对比：

| 对比维度 | Megatron-Core Fine-Grained Activation Offloading (FGAO) | Transformer Engine 层级 `cpu_offload`（v1 / v2） | TorchTitan `ActivationStore` (+ FSDP2) | 当前本仓库 PyTorch `saved_tensors_hooks` |
|---|---|---|---|---|
| **核心上游路径 / 实现** | `megatron/core/activation_policy/offload/{fine_grained_activation_offload.py,pinned_activation_buffer.py}`（`pipeline_parallel/` 下为兼容 shim） | `transformer_engine/pytorch/{cpu_offload_v1.py,cpu_offload.py}`（TE >= 2.10 默认 v2） | `torchtitan/distributed/{activation_remat.py,activation_store.py}`（依赖外部 `torch_remat`）；FSDP2 `CPUOffloadPolicy` 仅管参数/梯度/优化器 | [async_cuda_adacode.py](../src/act_cpu_offload/offload/async_cuda_adacode.py) / [cuda_adacode.py](../src/act_cpu_offload/offload/cuda_adacode.py) |
| **卸载粒度与选择机制** | **Submodule 级细粒度**：`--offload-modules`（`attn_norm`, `qkv_linear`, `core_attn`, `attn_proj`, `mlp_norm`, `expert_fc1`, `moe_act`, `fused_group_mlp`, `fused_moe_op`, `gdp_qkv`, `shortcut_post_norm`）、`min_offloaded_tensor_size`（默认 `1048576` 元素）、`activation_offload_fraction`、`delta_offload_bytes_across_pp_ranks` | **整 Transformer 层级**：前缀连续 `num_layers < model_layers`；256k-elem 阈值；v2 `DefaultOffloadSynchronizer` 禁止卸载最后一层 | **Region / Block 级**：借助 `torch_remat` 注解（`offload_block_input`, `offload_regions`, per-block `BlockRematOverride`） | **全局 Hook 级**：按 `data_ptr` 排除模型参数/buffer，按 `numel >= min_elements` 过滤后全量进入卸载 |
| **PP / 1F1B / VPP 原生支持** | **原生完备**：`PipelineOffloadManager` 按 `(pp_rank, vp_size, vp_stage)` 管理 `_stages`，`flush()` 按 `reversed(_stages)` 压入 `_cached_chunks_backward`，每微批次对应 `ChunkOffloadHandler`，`schedules.py` 末尾调 `_reset_activation_offload` | **原生不支持 PP/1F1B**：`DefaultOffloadSynchronizer` 在 `num_of_fwds` 复位时清空 `layer_states`（MCore 在 `pp > 1` 直接禁用），需用 `ManualOffloadSynchronizer` 自建 PP 调度 | **可运行但边缘未充分优化**：组挂接在 autograd graph 上支持 PP，但 stage 末 block 缺乏调度边界重叠（torchtitan#6022） | **无 PP/1F1B 感知**：单层全局计数索引，`PrefetchScheduler` 逆序假设在 1F1B 多微批次交错下失效 |
| **GPU 显存释放机制** | 激进原地释放：`forced_released_tensors` 直接调用 `untyped_storage().resize_(0)` + `record_stream(_d2h_stream)` | 等待 `finish_offload_event` 后丢弃 Python 引用（`fwd_gpu_tensor_group = TensorGroup()`）；v1 对 FP8 存储依赖 `needs_force_clear` | 显式流序丢弃：block `i+1` post-forward 等待 `copy_done_event` 后置 `device_parts = None`（不用 `record_stream`），检查 `nbytes()` 防外部 resize | 依赖 `record_stream(d2h_stream)` 后随 Python `_pack` 局部变量析构释放（非连续张量 `.contiguous()` 会临时多占一份 GPU 副本） |
| **存储去重与 View 处理** | view 覆盖率 $\ge 0.5$（`BASE_OFFLOAD_MIN_COVERAGE`）时搬运 flat storage + `(size, stride, offset)` 元数据，否则 `.contiguous()`；**组内不做跨张量去重**（仅告警；`core_attn` 拒绝共享存储的 packed QKV view） | v2 `TensorGroupProcessor` 按 `id(tensor)` 去重并用 `offload_base_tensor=True`（`_base`）合并 view；否则要求 contiguous | **去重最强**：全量 save 与 view 按 `StorageWeakRef` 合并为单次整 storage D2H/H2D，恢复时执行 `as_strided` | **当前缺失**：未按 `untyped_storage().data_ptr()` 去重（S2 浪费 `24.3%` / `2.50 GiB/step`） |
| **主机锁页内存生命周期** | 双模式：`buffer_size_gib == 0` 时 `OffloadTensorPool` 按 `(shape, dtype)` 复用（MoE 动态组 `use_cpu_pool=False` 直落缓存分配器易膨胀）；`> 0` 时 `PinnedActivationBuffer` 单次 `cudaHostAlloc` 256B 对齐 bump 分配且 `_live == 0` 才归零 | v2 `retain_pinned_cpu_buffers=True` 固定形状与地址（动态 shape 触发 `ValueError`）；v1 每步反复 `torch.empty(..., pin_memory=True)` 易抖动/泄露 | `_PinnedBufferPool` 按 2 的幂次桶缓存 `uint8` 锁页块并通过 `reload_event` 排序复用（兼容 MoE 动态 shape，上限 2× 桶内碎片，不收缩） | 每张量 `torch.empty(..., pin_memory=True)`，无池化；`async_raw` 跨 step 延迟释放导致 S2 分配器严重退化 |
| **CUDA Graphs 与重计算兼容性** | 支持 TE CG（`>= 2.14.0`）、部分 MoE `local` CG、`full_iteration` CG（需 PyTorch PR #180090）；与 `CheckpointWithoutOutput`（`layernorm`/`moe_act`/`shared_experts`）互补，对互斥项有配置校验 | 仅静态 shape TE CG（需 `retain_pinned_cpu_buffers=True`，且 `FusedAttention` CG 仍跳过）；MCore 禁止与任何 `recompute_granularity` 混用 | 需单图包裹 offload+reload（否则多微批次破坏 `_PinnedBufferPool`）；需 `offload(remat(block))` 嵌套；原生含 `Float8Blockwise128Quantizer`（`SM>=89`） | **均不兼容**：动态 Python hooks + 动态分配锁页块无法捕获进 CUDA Graph；无重计算边界识别 |
| **生态锁定与单卡轻量开发成本** | **高**：强绑定 Megatron `TransformerLayer` / `GPTModel`、`torch.distributed` 与 `transformer_impl="transformer_engine"` | **中低**：`get_cpu_offload_context` 可单独包裹普通 PyTorch 层，但仍需安装 TE（WSL2 CUDA 12.8 需源码编译 TE >= 2.14.0） | **中高**：要求 `torch_remat` 与模型代码显式插入 `torch_remat.region` 注解 | **极低**：纯 PyTorch + 自研 C++ `libact_codec.so`，单卡即开即用 |

---

### 1.3 战略路线结论：**“内核提速先行 + 通用压缩存储抽象 + 首选接入 Megatron-Core FGAO”**

基于上述评估，确立本项目的三段式工程演进结论：

1. **内核提速先行（Zero-Framework-Dependency）**：无论最终挂载在 Megatron-Core、TE 还是 TorchTitan 之下，CPU 编解码吞吐、DRAM 流量放大 $(4+2/r)D$ 与锁页缓冲复用都是决定端到端步时的共同下界。因此 **Phase 0 必须在本仓库零分布式依赖下彻底解决 5 层内核与包装瓶颈**，并在 9800X3D + RTX 5070 Ti S2 基准上实证单核有效速率与端到端步时达标，再进入框架集成。
2. **构建通用压缩存储抽象（`CompressedHostStore` / `ChunkCodecSession`）**：不把 AdaCode 逻辑硬编码写死在 Megatron 的内部类里，而是将本仓库重构为面向**张量组/块（Group/Chunk）生命周期**的通用压缩存储后端，核心包含 C++ 无 GIL 优先级线程池、有界 `PinnedStagingPool`、带真实物理内存的 `SharedArenaPool`、按 `(stage, group, op)` 键控的 `NativeAdjusterTable` 与 Deadline-Aware 准入控制器。该抽象对 Megatron `ChunkOffloadHandler`、TE `TensorGroup` 与 TorchTitan `ActivationStore` 均可提供薄适配器（Adapter）。
3. **系统评测首选接入 Megatron-Core FGAO**：在大规模系统级评测阶段，以 Megatron-Core FGAO 作为首要宿主，复用其成熟的 `PipelineOffloadManager`、1F1B/VPP 调度生命周期、`OffloadTensorGroup` 粒度控制、参数排除与重计算/CUDA Graph 协同校验；同时在单卡日常验证中保留 **独立 1F1B 调度模拟垫片**，保证核心调度与内存池语义不被重型分布式编译与部署门槛拖慢。

---

## 2. 前置瓶颈与吞吐预算分析（基于 `#4` 与 9800X3D + RTX 5070 Ti 实测）

### 2.1 为何直接套壳 Megatron 在当前 `0.281 GB/s/core` 下仍会被 CPU 阻塞？

在局部审计（`#4`）与 Section 6 复测数据（[async_adacode_experiment_report.md](async_adacode_experiment_report.md#L259-L373)）之间，存在一个极为惊人的吞吐鸿沟：C++ 内核微基准在 Apple M5 8 MiB 上高达 **`13.48–22.41 GB/s`（1T）**，但在本地 9800X3D（8 逻辑核 `x86-AVX2`）+ RTX 5070 Ti 的 S2 端到端异步训练中，实际每核编码速率却跌至 **`0.281 GB/s/core`**。

#### 实测数据精确对照

1. **S2 端到端异步训练基线**（`ToyTransformer`：`batch=16, seq=1024, hidden=1536, layers=16, vocab=4096`，详见 [5070ti_s2_w8_t1.json](../results/5070ti_s2_w8_t1.json) 与 [async_adacode_5070ti_s2.json](async_adacode_5070ti_s2.json)）：
   - **载荷构成**：每步打包 `150` 个张量，总计 `10,546.3 MiB`（`10.30 GiB`，`11.06 GB`；5 步累计 `55,292,723,220 B`）。其中 `113` 个 BF16 张量（`>= 256` 元素）合计 **`9.80 GiB/step`**（`10,032 MiB` = `10.52 GB/step`，5 步共 `52.60 GB`），由 **81 × 48 MiB + 32 × 192 MiB** 构成；按 `untyped_storage().data_ptr()` 去重后唯一激活驻留仅 **`7.80 GiB/step`**（冗余重复 `2.50 GiB/step`，占 `24.3%`）。
   - **步时与计时拆解**：`resident` 均值 **`0.491 s/step`**，`raw`（同步）均值 **`0.924 s/step`**；而优化并发拓扑后的 `async_adacode (8×1, d=2..4)` 均值仍高达 **`9.07–9.74 s/step`**（`w8_t1` `d=2` 严格版 `9.336 s`；`d=4` 默认版 `9.069 s`；`d=2` 默认版 `9.744 s`）。
   - 在 [5070ti_s2_w8_t1.json:70-83](../results/5070ti_s2_w8_t1.json#L70-L83) 的 5 步累计统计中：`encode_time_s = 186.94 s`（折合 `37.39 s` core-s/step → $52.60\text{ GB} / 186.94\text{ s} =$ **`0.281 GB/s/core`**），`decode_time_s = 25.39 s`（**`2.07 GB/s/core`**），`encode_queue_wait_s = 118.70 s`，`deadline_wait_s = 11.76 s`。
2. **微基准与 9800X3D 实测探针对照**：
   - **Apple M5 8 MiB 预分配缓存 `prior`（1-Pass）**（[adacode_cpp_optimization_report.md:128-160](adacode_cpp_optimization_report.md#L128-L160)、[bench_compare.cpp:140-230](../native/bench/bench_compare.cpp#L140-L230)）：单核编码 **`13.48–22.41 GB/s`**（4T **`28.35–44.06 GB/s`**），单核解码 **`17.08–23.21 GB/s`**（4T **`35.52–51.16 GB/s`**）；仅仅把 `prior` 设为 `nullptr` 改为 2-Pass `Fit+Enc 1T`，单核吞吐即暴跌 **3.1×–6.0×** 至 **`3.68–4.88 GB/s`**。（注：[native_bench_9800x3d.txt](../results/native_bench_9800x3d.txt) 记录的 `1.10–1.92 GB/s` 属于提交 `b759b07` 引入 256-bit AVX2 之前的旧标量实现数据。）
   - **本地 9800X3D（`x86-AVX2`, `-O3 -mavx2`）针对现行 `native/build/libact_codec.so` 的直测探针（`#4`）**：
     - **8 MiB 1T**：直调 `actc_encode`（预分配）= **`5.50 GB/s`**，`encode_from_ptr` = **`3.20 GB/s`**，`decode_into_ptr` = **`5.58 GB/s`**。
     - **48 MiB（1T → 8T 锁页）**：`prealloc actc_encode` = `3.00 GB/s` (1T) → **`8.45 GB/s` 聚合（`1.11 GB/s/core` 8T）**；`encode_from_ptr` = `1.07–1.22 GB/s` (1T) → **`1.41–1.80 GB/s` 聚合（`0.38–0.62 GB/s/core` 8T）**；`decode_into_ptr` = `3.74 GB/s` (1T) → **`7.13 GB/s` 聚合（`0.94 GB/s/core` 8T）**。
     - **192 MiB 8T 锁页**：`prealloc actc_encode` = **`8.54 GB/s` 聚合（`1.15 GB/s/core`）** vs `encode_from_ptr` = **`1.63 GB/s` 聚合（`0.53 GB/s/core`）**。

可见，即便 Megatron 拥有完美的 1F1B 多微批次流式重叠调度，若不先拆掉 Python/CAPI/内存子系统的 5 层枷锁，**`0.281 GB/s/core`**（哪怕提升到 `encode_from_ptr` 的 `0.53 GB/s/core`）在 8 核上聚合也仅 **1.6–2.2 GB/s**，远低于任何现代 GPU 的有效卸载流量，最终必然沦为比计算还慢 **18×** 的串行瓶颈。

---

### 2.2 五层端到端瓶颈精准排名（附 `file:line` 根因定位）

以下按对 9800X3D S2 端到端吞吐恶化的贡献度从高到低排名：

1. **Rank #1：GIL 串行化的 `bytearray(capacity)` + `bytes(encoded[:written])` 分配与拷贝**（[native_adacode.py:148-165](../src/act_cpu_offload/codecs/native_adacode.py#L148-L165)）
   - `encode_from_ptr` 在进入 C++ 之前，先在 Python 持有 GIL 下执行 `encoded = bytearray(capacity)`（48–192 MiB），触发内核 `mmap` 与逐页零填充（实测耗时 **`11.7 ms` @ 48 MiB**、**`41.4 ms` @ 192 MiB**）；C++ 返回后再在持有 GIL 下执行 `bytes(encoded[:written])` 切片并整块拷贝 `~34–138 MiB`（实测耗时 **`7.3 ms` @ 48 MiB**、**`65.3 ms` @ 192 MiB**）。
   - **量化后果**：单张量耗时中约 **~62%** 被全局解释器锁（GIL）强行串行化，8 个 Python worker 的聚合编码速率死死卡在 **`~1.6 GB/s`** 上限；同时 [async_cuda_adacode.py:390-392](../src/act_cpu_offload/offload/async_cuda_adacode.py#L390-L392) 的 `encode_elapsed` 把各 worker 阻塞等待 GIL 的时间全部计入单线程累加，导致 5 步 `encode_time_s` 随并发 worker 数反常膨胀（1T 同步 `54.8 s` → `2×1` `68.9 s` → `4×1` `123.3 s` → `8×1` `186.9 s`）。
   - *附带基线缺陷*：同步路径 [cuda_adacode.py:65-83](../src/act_cpu_offload/offload/cuda_adacode.py#L65-L83) 与 [cuda_adacode.py:216-266](../src/act_cpu_offload/offload/cuda_adacode.py#L216-L266) 甚至未接入 `*_ptr` 零拷贝接口，每张量走 `_bf16_to_u16` / `_u16_to_bf16` 的 `array("H")` 与可分页 H2D 拷贝，直接造成 S2 同步 `adacode` `h2d_time_s = 34.44 s`（[async_adacode_5070ti_s2.json:285](async_adacode_5070ti_s2.json#L285)）。

2. **Rank #2：C API 瞬态 `std::vector`（`mmap`/page-fault）+ 冗余 `memcpy` + 硬编码 `prior = nullptr`**（[adacode_capi.cpp:40-49](../native/src/adacode_capi.cpp#L40-L49)、[adacode_capi.cpp:61-72](../native/src/adacode_capi.cpp#L61-L72)、[adacode.cpp:1546-1581](../native/src/adacode.cpp#L1546-L1581)、[native_adacode.py:121](../src/act_cpu_offload/codecs/native_adacode.py#L121)）
   - `actc_encode` 每次调用都在栈上新建 `std::vector<uint8_t> encoded`（[adacode_capi.cpp:40](../native/src/adacode_capi.cpp#L40)），大块触发 `mmap` 与 4 KiB 缺页清零（`out.resize(fixed_size)` 在 [adacode.cpp:1660](../native/src/adacode.cpp#L1660) 与 [adacode.cpp:1794](../native/src/adacode.cpp#L1794)），编码后再 `std::memcpy(out, encoded.data(), ...)` 到 Python 的 `bytearray` 中，随即 `munmap` 销毁；`actc_decode` 同样新建/缺页/拷贝 `std::vector<uint16_t> decoded`（[adacode_capi.cpp:61-70](../native/src/adacode_capi.cpp#L61-L70)），把 48 MiB 1T 解码压低至 `3.74 GB/s`。
   - 同时 `actc_encode` 在 [adacode_capi.cpp:42](../native/src/adacode_capi.cpp#L42) 硬编码传入 `prior = nullptr`（且 `NativeAdaCodeCodec.encode` 在 [native_adacode.py:121](../src/act_cpu_offload/codecs/native_adacode.py#L121) 直接 `del prior`；`encode_from_ptr` 在 [native_adacode.py:141](../src/act_cpu_offload/codecs/native_adacode.py#L141) 亦无 `prior` 参数），强制每个张量每次都执行全量标量 `compute_exponent_histogram` 2-Pass 扫描（[adacode.cpp:1614](../native/src/adacode.cpp#L1614)），仅这一项就造成 **3.1×–6.0×** 的内核吞吐损失。

3. **Rank #3：Cache-busting 张量工作集 + ~8–10D 实际 DRAM 流量 + 无池化 `cudaHostAlloc`**（[async_cuda_adacode.py:489](../src/act_cpu_offload/offload/async_cuda_adacode.py#L489)、[async_cuda_adacode.py:577](../src/act_cpu_offload/offload/async_cuda_adacode.py#L577)、[architecture_comparison.md:22-35](architecture_comparison.md#L22-L35)）
   - S2 中单个张量达 `48–192 MiB`，8 个工作线程并发持有 **`~1.5–4 GiB`** 活跃工作集，彻底击穿 9800X3D 的 L2（每核 1 MiB、合计 8 MiB）与 96 MiB 共享 L3 缓存。
   - 理论上单次读写不冗余时的 CPU 软件压缩 DRAM 流量已为 $(4+2/r)D \approx 5.43D$；叠加上述 `bytearray` 清零（+1D）、`std::vector` 分配与 `memcpy`（+2D）以及 `bytes` 切片拷贝（+1D）后，**真实 DRAM 流量被推高至 `~8–10D`（约 `85–105 GB/step`）**。这使得即便完全绕开 GIL，8 核直调 `prealloc actc_encode` 在 48/192 MiB 下也会在 **`~8.45–8.54 GB/s` 聚合速率**撞上双通道 DDR5 物理带宽墙；并发期间每张量调用 `torch.empty(..., pin_memory=True)` 进一步放大 `cudaHostAlloc` 与 WSL2 `mmap_lock` 锁争用。

4. **Rank #4：`WorkerPool::call_mtx_` 全局串行锁、优先级反转与失效的早停剪枝**（[adacode.cpp:140-146](../native/src/adacode.cpp#L140-L146)、[adacode.cpp:203](../native/src/adacode.cpp#L203)、[adacode.cpp:218-221](../native/src/adacode.cpp#L218-L221)、[adacode.cpp:1805-1806](../native/src/adacode.cpp#L1805-L1806)、[async_cuda_adacode.py:206-208](../src/act_cpu_offload/offload/async_cuda_adacode.py#L206-L208)）
   - 当未显式限制 `--codec-threads 1` 时（`codec_threads=0` 默认解析为 `cpu_total // max_workers >= 2`），所有并发 `encode_parallel`/`decode_parallel`（见 [adacode.cpp:1744](../native/src/adacode.cpp#L1744)、[adacode.cpp:1979](../native/src/adacode.cpp#L1979)）都会争抢单实例静态 `WorkerPool` 内的 `std::recursive_mutex call_mtx_`。这不仅造成 S2 `2×0`/`2×4`/`2×8` 下 `encode_queue_wait_s` 高达 **`3212.1–3441.5 s`**（[5070ti_s2_w2_t0.json:82](../results/5070ti_s2_w2_t0.json#L82)、[5070ti_s2_w2_t4.json:82](../results/5070ti_s2_w2_t4.json#L82)、[5070ti_s2_w2_t8.json:82](../results/5070ti_s2_w2_t8.json#L82)），更破坏调度器优先级：高优 `PRIORITY_DEMAND_DECODE = 0` 任务在池外被持有 `call_mtx_` 的 `PRIORITY_ENCODE = 2` 阻塞，形成**优先级反转**。
   - 此外，`encode_parallel` 在 [adacode.cpp:1827](../native/src/adacode.cpp#L1827) 传入 `std::numeric_limits<size_t>::max()`，屏蔽了分块 `max_allowed_exc` 早停机制，不可压缩或高异常张量必须扫完整个并行分片才能在末尾触发 raw fallback。

5. **Rank #5：缺失 `untyped_storage().data_ptr()` 去重 + 600 个计时 CUDA Event/step**（[async_cuda_adacode.py:556-630](../src/act_cpu_offload/offload/async_cuda_adacode.py#L556-L630)）
   - 未对非参数激活按存储指针引用计数去重，导致 S2 每步多传输并编解码 **`2.50 GiB`** 重复数据（`10.30 GiB` 打包 vs `7.80 GiB` 唯一，浪费 **`24.3%`**）；此外 `_pack`（[async_cuda_adacode.py:578-579](../src/act_cpu_offload/offload/async_cuda_adacode.py#L578-L579)）与 `_enqueue_h2d`（[async_cuda_adacode.py:363-364](../src/act_cpu_offload/offload/async_cuda_adacode.py#L363-L364)）每张量各创建 2 个 `torch.cuda.Event(enable_timing=True)`（[async_cuda_adacode.py:87](../src/act_cpu_offload/offload/async_cuda_adacode.py#L87)），150 张量/step 产生 **`600` 个计时事件/step** 的驱动同步负担，且 [async_cuda_adacode.py:572](../src/act_cpu_offload/offload/async_cuda_adacode.py#L572) 的 `.contiguous()` 对非连续 view 会额外产生 GPU 副本。

---

### 2.3 补充诊断：为什么 `async_raw` 在 S2 下反而慢于同步 `raw`（`3.000 s` vs `0.924 s`）？

在 S0（`19.4 ms` vs `24.8 ms`）和 S1（`87.1 ms` vs `159.8 ms`）中 `async_raw` 均显著领先同步 `raw`，但在 S2 下 `async_raw` 均值却倒退至 `3.000 s`（[async_adacode_5070ti_s2.json:166-224](async_adacode_5070ti_s2.json#L166-L224)）。逐项核查遥测即可排除 PCIe 带宽与预取失败：

- **非传输与预取问题**：5 步累计 `d2h_time_s = 2.629 s`、`h2d_time_s = 2.370 s`（合计传输时间仅 **`1.00 s/step`**），`prefetch_hit_rate = 87.3%`，`deadline_wait_s = 0.087 ms`。
- **真实退化机制**：5 步步时呈明显跨步累积恶化序列 **`[1.922, 2.167, 2.741, 4.425, 3.744] s`**。根因在于：
  1. `_inflight_h2d_releases`（[async_cuda_adacode.py:315-332](../src/act_cpu_offload/offload/async_cuda_adacode.py#L315-L332)、[async_cuda_adacode.py:657-658](../src/act_cpu_offload/offload/async_cuda_adacode.py#L657-L658)）在 `_unpack` 返回后继续持有锁页缓冲直到后续 `_pack`/`_unpack` 轮询到 `h2d_end_event.query()` 为止，且训练循环（[run_cuda_adacode_offload.py:318-323](../scripts/run_cuda_adacode_offload.py#L318-L323)）在 `optimizer.step()` 后未触发强制 reap；
  2. 对比同步 `raw` 在 `_unpack` 结束当场释放、以严格 LIFO 次序高频命中 `CUDACachingHostAllocator` 缓存池，`async_raw` 跨 `prefetch_depth=2` 和跨 step 滞留了高达 `10.30 GiB` 的锁页张量，在 WSL2 **`16.50 GiB` 锁页硬上限**（[async_adacode_experiment_report.md:274-275](async_adacode_experiment_report.md#L274-L275)）边缘反复触发分配器回收抖动与新 `cudaHostAlloc` 页表映射，外加每步 `600` 个 `enable_timing=True` CUDA Event 的驱动处理开销。

---

### 2.4 1×RTX 5070 Ti 与 8×H100 的 `GB/s` 与 DRAM 带宽预算（含 Phase 0 门槛）

依据本仓库带宽与核数可行性模型（[system_model.py:111-167](../src/act_cpu_offload/analysis/system_model.py#L111-L167)、[architecture_comparison.md:22-45](architecture_comparison.md#L22-L45)），设 $N$ 张 GPU 卡、每卡平均卸载流率为 $\lambda$（GB/s）、压缩比 $r = D/C$（S2 实测 $r \approx 1.394\times$，WP0 目标 $r \approx 1.45\times$）：

- **稳态总 DRAM 带宽需求**：$BW_{\text{dram}} = (4 + 2/r)\cdot N \cdot \lambda \approx 5.43\,N\lambda$（$r=1.394$）或 $5.38\,N\lambda$（$r=1.45$）；
- **稳态核心数约束（编/解并行共享 $C_{\text{avail}}$ 核）**：$C_{\text{req}} = \frac{N\lambda}{b_{\text{enc}}} + \frac{N\lambda}{b_{\text{dec}}} \le C_{\text{avail}}$。

| 目标平台 | 硬件供给能力 | 卸载工作点（$\lambda$） | 稳态并发编/解需求 | 单核最低速率要求 | 稳态 DRAM 带宽需求 $BW_{\text{dram}}$ | 工程可行性判断与约束 |
|---|---|---|---|---|---|---|
| **1× RTX 5070 Ti**（WSL2 9800X3D） | 8 逻辑核（`x86-AVX2`），双通道 DDR5 实际可持续带宽 ~65–85 GB/s | **S2 全量未去重**（$10.52\text{ GB} / 0.491\text{ s}$ → $\lambda = 21.4\text{ GB/s}$） | `21.4 GB/s` 编 + `21.4 GB/s` 解 | **$\ge 5.35\text{ GB/s/core}$**（19× 于现状 `0.281`；若单微批次 LIFO 需在 ~0.16 s 前向排空则需 **~8.1 GB/s/core**，29×） | **`116.3 GB/s`** | **不可全量硬扛**：DRAM 需求超出双通道 DDR5，且单卡无多微批次长期窗口 |
| **1× RTX 5070 Ti**（去重+选择性） | 同上 | **S2 `data_ptr` 去重（16.5 GB/s）+ 选择性卸载**（控 $\lambda \le 10\text{–}12\text{ GB/s}$） | `10–12 GB/s` 编 + `10–12 GB/s` 解 | **`2.5–3.0 GB/s/core`**（9×–11× 于现状） | **`54.3–65.2 GB/s`** | **可达标**：在 Phase 0 消除 GIL/拷贝/2-Pass 后，8 核与 DDR5 均可覆盖 |
| **8× H100**（PCIe Gen5 x16 节点） | 双路 DDR5 服务器（~400–600 GB/s 实测，通常 64–128 核，每 4 卡 NUMA 约 200–300 GB/s） | **打满 PCIe 带宽**（$\lambda = 20\text{–}40\text{ GB/s/GPU}$） | `160–320 GB/s` 编 + `160–320 GB/s` 解 | — | **`869–1,738 GB/s`** | **物理不可行**：击穿双路 DDR5 带宽墙，**必须采用选择性卸载** |
| **8× H100**（Megatron 选择性卸载） | 同上（对照 [wp0_feasibility.json:19](../configs/experiments/wp0_feasibility.json#L19)） | **Megatron 选择性卸载**（$\lambda = 5\text{–}10\text{ GB/s/GPU}$） | **`40–80 GB/s` 编 + `40–80 GB/s` 解**（每 4 卡 Socket 各 `20–40 GB/s`） | **`~5–6 GB/s/core`**（占用 **~15–30 核**，18×–21× 于现状） | **`217–434 GB/s`**（$r=1.394\text{–}1.45$） | **黄金工作区**：双路 DDR5 与服务器多核均可充分隐藏，需依赖 Phase 0 纯 1-Pass 零拷贝内核 |

**Phase 0 必须先完成的 P0 / P1 优化项**：
- **P0-1（消除 GIL 拷贝与 CAPI 瞬态内存）**：新增直接读写目标地址指针的 C++/Extension API（直接写入 `SharedArenaPool` 预留块或调用方预分配缓冲区），彻底删除 `bytearray(capacity)`、`bytes(encoded[:written])` 和 C API 内部临时 `std::vector` 分配/拷贝。
- **P0-2（1-Pass `Prior*` 复用与采样拟合）**：C API 透传不可变 `Prior*` 快照；将 `compute_exponent_histogram` 改造为仅在冷启动/周期重校准触发的 **1%–5% 等距抽样直方图**（`fit_prior_sampled`），消除 3.1×–6.0× 2-Pass 损失。
- **P0-3（无全局锁 C++ 优先级线程池）**：彻底取消 `WorkerPool::call_mtx_` 全局串行锁；将 `PriorityWorkerPool` 下沉至无 GIL C++ 线程池，恢复 `encode_parallel` 的 `max_allowed_exc` 早停剪枝。
- **P0-4（有界 `PinnedStagingPool` + 实内存 `SharedArenaPool` + 步尾 Reap）**：以预注册固定锁页池替代逐张量 `cudaHostAlloc`，并在 `step` 边界（如 `optimizer.step()` 前后）主动完成 H2D 回收，消除 `async_raw` S2 退化与 WSL2 锁页膨胀。
- **P1-1（存储指针 `data_ptr()` 去重）**：在组/张量入队层按 `untyped_storage().data_ptr()` 建立引用计数，削减 S2 `24.3%`（`2.50 GiB/step`）冗余搬运与编解码。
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
        SEAM_B["接缝 B: pre_reload_last_layer 与 bulk_reload_group 之前"]
        GROUP -->|"D2H 完成提交 (_offload_event)"| SEAM_A
        SEAM_B -->|"H2D 发射与等待 (_reload_event)"| GROUP
    end

    subgraph Store["通用压缩主机存储后端 (CompressedHostStore / ChunkCodecSession)"]
        DEDUP["data_ptr 引用计数去重与 View 元数据表"]
        ADMIT["DeadlineAdmitController (compute_compression_score 与 1F1B t_need 标定)"]
        QPOOL["C++ 无 GIL PriorityWorkerPool (EDF 抢占与动态提级)"]
        ADJ["NativeAdjusterTable (按 pp_stage / vp_stage / module_group / op 绑定 Prior)"]
        STAGE["PinnedStagingPool (有界锁页池与 H2D 事件回收)"]
        ARENA["SharedArenaPool + QuantilePredictor (Q_0.99 预留与 TLSF 实内存池)"]
        SEAM_A --> DEDUP
        DEDUP --> ADMIT
        ADMIT -->|"高价值且满足死线"| QPOOL
        ADMIT -->|"短生命期或锁页满 -> Raw 旁路"| STAGE
        QPOOL --> ADJ
        QPOOL <-->|"零拷贝读写"| STAGE
        QPOOL <-->|"1-Pass 直写与解码"| ARENA
        SEAM_B -->|"触发预取或原子取消排队编码"| QPOOL
        SEAM_B -->|"未编码直通 Raw H2D"| STAGE
    end

    subgraph Engine["C++17 SIMD 编解码引擎 (libact_codec)"]
        SIMD["1-Pass AVX2 / NEON / SSSE3 编解码与 1%-5% 采样直方图"]
        QPOOL <-->|"无 GIL 指针直调"| SIMD
    end
```

---

### 3.2 真实上游路径、类与方法映射（基于 `#5` 核查）

在最新 Megatron-Core 上游中，Fine-Grained Activation Offloading（FGAO）核心源码位于 `megatron/core/activation_policy/offload/`（原 `megatron/core/pipeline_parallel/` 下的同名文件已改为兼容导入 shim）：

1. **核心文件路径**
   - `megatron/core/activation_policy/offload/fine_grained_activation_offload.py`（及 `megatron/core/pipeline_parallel/fine_grained_activation_offload.py` shim）
   - `megatron/core/activation_policy/offload/pinned_activation_buffer.py`（及 `megatron/core/pipeline_parallel/pinned_activation_buffer.py` shim）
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

1. **接缝 A（D2H 完成之后：Encode 与 Staging 回收）——挂接于 `bulk_offload_group` / `on_group_commit_forward`**
   - **原生行为**：`on_group_commit_forward`（或启用 `delay_offload` 时在 `cudaGraphLaunch` 之后由 `flush_delayed_groups()` 触发）调用 `bulk_offload_group`，在 `_d2h_stream` 上分配锁页内存、发起 `copy_(non_blocking=True)`、记录组级 `_offload_event`，并对 `forced_released_tensors` 执行 `untyped_storage().resize_(0)`。
   - **融合改造**：
     - D2H 目标缓冲区不再向无上限增长的 `OffloadTensorPool` 或 `CUDACachingHostAllocator` 申请，而是从有界 **`PinnedStagingPool`**（或预划分的 `PinnedActivationBuffer` staging 窗口）获取精确字节槽位；
     - 若组内张量指针（`untyped_storage().data_ptr()`）已存在于本 chunk/step 活跃表（含 `BASE_OFFLOAD_MIN_COVERAGE = 0.5` 下的整 storage 视图），直接递增引用计数并复用现有句柄，跳过 D2H 与压缩；
     - 完成 D2H 入队并记录组级 `_offload_event` 后，立即把 `(group_id, tensor_entries, _offload_event, t_need_hint)` 提交给 `ChunkCodecSession`。
     - C++ 后台线程池在 `_offload_event` 就绪后，经 `DeadlineAdmitController` 判定：若值得压缩且满足死线，则通过 `QuantilePredictor`（$Q_{0.99}$）在 **`SharedArenaPool`** 申请紧凑可变长槽位，由无锁 C++ 1-Pass 内核直接从锁页 staging 编码写入 arena 槽位（仅溢出极小概率情况申请 overflow chunk），**编码完成即刻归还 `PinnedStagingPool` 槽位**；若被判定旁路为 Raw，则直接将 raw 字节转移/保留至主机存储并释放 staging 锁页配额（或在可控上限内保留至 H2D）。

2. **接缝 B（H2D 发射之前：反向预取与 EDF 解码）——挂接于 `pre_reload_last_layer` / `on_group_start_backward` / `bulk_reload_group`**
   - **原生行为**：`pre_reload_last_layer`（当前微批次第一组反向进入前触发预重载）以及每组反向入口 `on_group_start_backward` → `bulk_reload_group` 直接把锁页张量拷回 GPU 并记录 `_reload_event`，随后 `on_group_commit_backward` 等待 `_reload_event`。此外 `PipelineOffloadManager.front_backward_chunk` 可窥视下一个即将进入反向的微批次句柄。
   - **融合改造**：
     - 将反向预取窗口绑定到 **`OffloadTensorGroup` 序列 + 跨 microbatch `front_backward_chunk` 前瞻**，而非静态全局 pack 索引。当反向接近当前微批次末尾组时，自动顺延预取下一个即将出队的 `front_backward_chunk` 尾部组，解决 1F1B 下 microbatch 切换瞬间的预取断档。
     - 当组请求到达接缝 B 时，先查表处理 3 种状态：
       1. **仍在排队未开编（`queued`）**：若当前离 `t_need` 不足，立即原子将状态设为 `bypassed`（撤销编码任务），直接复用尚在 staging 中的原始锁页块在 `_h2d_stream` 发射 H2D，零 CPU 解码开销；
       2. **正在编码（`encoding`）**：原子提升其下游唤醒优先级或短暂等待编码退出，避免重复读取损坏；
       3. **已压缩驻留 `SharedArenaPool`（`encoded`）**：按 **`PRIORITY_DEMAND_DECODE (0) > PRIORITY_PREFETCH_DECODE (1)`** 入队（支持已入队预取任务的动态提级），从 `PinnedStagingPool` 领取缓冲并执行零拷贝 `decode_into_ptr` → 释放 `SharedArenaPool` 槽位 → 在 `_h2d_stream` 发起 H2D 并记录 `_reload_event`。
     - 在每个 `on_group_commit_backward` / `_reset_activation_offload`（`schedules.py` step 边界）触发无阻塞与步尾阻塞 `_reap_completed_h2d`，确保 H2D staging 锁页在事件完成后立刻回流进池。

> **轻量化跨框架兼容**：由于 `CompressedHostStore` / `ChunkCodecSession` 只消费 `(group_key, tensor_ptrs, d2h_event, h2d_stream, t_need_hint)`，后续仅需约 150–200 行薄适配器即可对接 **TE v2 `TensorGroup`**（挂入 `TensorGroupProcessor` / `ManualOffloadSynchronizer`）或 **TorchTitan `ActivationStore`**（挂入 `_pack` 的 `StorageWeakRef` 组与 `_reload_group(i)`）。

---

### 3.4 关键协同约束与现有模块改造方案

#### 1. `NVTE_CPU_OFFLOAD_V1=1` 与参数/权重精确排除
- **上游强制依赖（`megatron/training/arguments.py:1828-1830`）**：`PipelineOffloadManager.__enter__` 仅设置 `mcore.extensions.transformer_engine.cpu_offload.CPUOffloadEnabled = True`（对应 TE `cpu_offload_v1.py` 全局标志），并未激活 TE v2 的 `OFFLOAD_SYNCHRONIZER`。若使用 TE >= 2.10 且未导出 **`NVTE_CPU_OFFLOAD_V1=1`**，TE 算子（`linear.py:517,698`）会判定 `is_cpu_offload_enabled() == False` 并跳过 `mark_not_offload(weight, weightmat, bias)`，导致 FGAO 误将物化或量化后的权重张量卸载进 CPU，不仅污染存储统计更严重拖慢训练。
- **双保险过滤**：启动脚本强制检查并设置 `NVTE_CPU_OFFLOAD_V1=1`；同时 `CompressedHostStore` 保留与 `mark_not_offload` 及本地参数/buffer `data_ptr()` 集合的协同校验，防止非激活张量误入编解码队列。

#### 2. `AdaCodeOnlineAdjuster` 绑定与低开销重拟合
- **现状缺陷**：[adacode.py:326-404](../src/act_cpu_offload/codecs/adacode.py#L326-L404) 绑定了纯 Python `AdaCodeCodec`（337 行），仅接收 `array("H")`、非线程安全（`_states`），且在周期重校准触发时先用旧码本编码完当前张量（371 行）再跑一遍全量直方图 `fit_prior`（385 行），产生 2 倍乃至 3 倍扫描开销。
- **改造方案（`NativeAdjusterTable`）**：
  - 状态表下沉至 C++ 原生层，**key 绑定四元组 `(pp_stage, vp_stage, module_group, op_role)`**（对应 Megatron 真实的 `core_attn`, `attn_proj`, `expert_fc1` 等组名及组内张量序号）。对于动态路由 token 数的 MoE 组（`expert_fc1`, `moe_act`），同一 `(pp_stage, vp_stage, module_group, op_role)` 共享分布码本，不绑定固定 `shape`。
  - **不可变 `Prior` 快照 + 抽样/异步更新**：worker 线程读取共享的只读 `PriorSnapshot` 直接走 **1-Pass** 热路径；仅在 Step 0 冷启动、每 `update_interval` 步或监测到 `raw_fallback` / `outlier_ratio` 突增时，使用 **1%–5% 等距抽样（strided sampling）** 构建 `hist[256]` 并原子替换下一周期的 `PriorSnapshot`（递增 Header `codebook_version`），完全不阻塞当前热路径编码。结合 [activation_adacode_experiment_report.md:402-410](activation_adacode_experiment_report.md#L402-L410) 已验证的多步 KL 漂移极低特性（6–8 步 $\le 0.00445\text{ bit}$），`update_interval` 可安全设为 `8–16` 步。

#### 3. 与 Selective Recomputation（SAC）协同约束
依据 Megatron-Core 源码约束（`transformer_config.py:3585-3786,5008`、`checkpointing.py:113,363,684`、`attention.py:1813,1836`、`experts.py:1230`），融合系统必须在配置校验期强制执行以下兼容/互斥矩阵：

| 重计算模块 (`recompute_modules`) | 与 FGAO + AdaCode 协同行为 | 约束处理方式 |
|---|---|---|
| `layernorm` | **互补可共存**：`CheckpointWithoutOutput` 在输出上标记 `_mcore_checkpoint_without_output`，`is_checkpoint_without_output_tensor` 阻止 FGAO 拷贝/释放重算输出，而 `_InputStash` 保留的输入交由 FGAO 卸载压缩 | 正常开启；`CompressedHostStore` 尊重 `_mcore_checkpoint_without_output` 跳过标记 |
| `moe_act` / `shared_experts` | **互补可共存**：`moe_act` commit 位于 `linear_fc2` 之后，因此 `fc1_output` 在 `moe_act` 重算前重载解码，紧随 `fc2` 消费 | 正常开启；注意如 [activation_adacode_experiment_report.md:388](activation_adacode_experiment_report.md#L388) 所示，省去低熵 `norm`/`act` 后剩余重算子的 AdaCode CR 会温和收敛到 `~1.33×–1.35×` |
| `mhc` | **硬冲突**：mHC 钩子在反向 chunk 初始化之前触发，抛出 `NotImplementedError` | 启动配置校验直接拒绝 |
| `moe` | **硬互斥**：禁止同时开启 `{expert_fc1, moe_act, fused_group_mlp, fused_moe_op}` 卸载 | 配置校验互斥拦截 |
| `gdp_in_proj` | **硬互斥**：禁止同时开启 `gdp_qkv` 卸载 | 配置校验互斥拦截 |
| `core_attn` | **静默失效陷阱**：进入 `_checkpointed_attention_forward` 后会跳过 `core_attn_manager`（`core_attn` 卸载不生效）；且 `core_attn` 卸载本身拒绝共享存储的 packed Q/K/V view | 配置校验显式警告/互斥拦截，防止无效参数组合 |
| `recompute_granularity="full"` + `overlap_moe_expert_parallel_comm` | **硬冲突**：`transformer_config.py:5008` 直接拒绝开启 FGAO | 配置校验互斥拦截 |

#### 4. 与 CUDA Graphs（CG）兼容方案
针对 Megatron-Core 三种 CUDA Graph 实现，分别采取差异化兼容策略：
1. **TE CUDA Graphs（`cuda_graph_impl="transformer_engine"`）——首选支持**：
   - 依赖条件：`torch >= 2.9.0`、`transformer_engine >= 2.14.0`、`cuda_graph_warmup_steps > 0`、`cuda_graph_scope` 必须包含 `attn` 与 `moe_router`（跨图边界时 `attn_norm`/`mlp_norm` 自动禁用，`mlp_norm` 仅在 dense 全层捕获生效；禁用 `cuda_graph_pair_hybrid_layers`）。
   - **静态地址与图外压缩协同机制**：`TECudaGraphHelper` 在 warmup 期屏蔽卸载；正式进入捕获后，`TECudaGraphOffloadingInterface` 通过 `_cuda_graph_stream` + `cuda_graph_event(external=True)` 与 `_d2h_stream`/`_h2d_stream` 同步（反向通过 `TECudaGraphBackwardReloadSyncFunction` 同步）。由于 **CUDA Graph 仅捕获 GPU 流与静态锁页地址区间**，必须要求 D2H/H2D 地址锚定在 `PinnedActivationBuffer` 的互不重叠静态保留区（`graph_reserved_bytes`，或 TE 层级 `retain_pinned_cpu_buffers=True` 固定槽位）；而 **AdaCode CPU 编码、写入 `SharedArenaPool`、以及 H2D 前的解码写回 staging 槽位全部发生在图外部的宿主异步回调中**——只要在 `--delay-offload-until-cuda-graph` 下于 `cudaGraphLaunch` 后的 `flush_delayed_groups()` 触发提交（还能顺带利用 MoE EP All-to-All 的 host 同步间隙），并在重放前通过 `external=True` 事件确保 H2D staging 数据已就绪，即可实现 **对 CUDA Graph 拓扑零侵入的压缩存储**。
2. **Local CG（`cuda_graph_impl="local"`）——受限支持**：
   - 仅当 `offload_modules <= {expert_fc1, moe_act, fused_group_mlp, fused_moe_op}` 且 `moe` 不在 `cuda_graph_modules` 中时允许；全层或 token-drop `moe` CG 与 `mhc` CG 均拒绝 FGAO。
3. **Full-iteration CG（`cuda_graph_impl="full_iteration"`）——本地环境当前不可用**：
   - 上游虽支持（需 `--fine-grained-offloading-max-inflight-offloads >= 0` 以显式主线 `wait_event` 替代 `record_stream`），但 `FullCudaGraphWrapper`（`full_cuda_graph.py:320-328`）硬依赖 PyTorch PR #180090 新增的 `torch.autograd.graph.set_override_stale_capture_stream`。**已在本地 `PyTorch 2.11.0+cu128` 实测确认该 API 缺失**，故在当前 PyTorch 2.11 环境下显式禁用 `full_iteration` CG 组合，待升级至包含该 PR 的 PyTorch 版本后再开放。

#### 5. 将 `memory/` 与 `simulator/engine.py` 真正落地到 1F1B 精确 `t_need` 窗口
当前本仓库的 [pool.py:194-369](../src/act_cpu_offload/memory/pool.py#L194-L369)、[predictor.py:56-100](../src/act_cpu_offload/memory/predictor.py#L56-L100) 与 [engine.py:16-29](../src/act_cpu_offload/simulator/engine.py#L16-L29)（以及 [engine.py:235-259](../src/act_cpu_offload/simulator/engine.py#L235-L259)）仍停留在“纯整型记账与先知 Trace 离线仿真”阶段，融合 Megatron 1F1B 必须完成三项实质化工程落地：

1. **实内存 `SharedArenaPool` + 有界 `PinnedStagingPool`**：
   - [pool.py:194-304](../src/act_cpu_offload/memory/pool.py#L194-L304) 的 `SharedArenaPool` 仅维护 `(chunk_idx, offset, span_size)` 元组、无真实后备页、无互斥锁且 best-fit 遍历复杂度为 $O(N)$；`LifoStackPool`（[pool.py:307-369](../src/act_cpu_offload/memory/pool.py#L307-L369)）在 1F1B 下因非 LIFO 交错释放会滞留大量死区 tombstone。
   - **落地设计**：在 C++ 中以真实 `aligned_alloc`/`mmap` 大块（如 64–128 MiB chunk）构建线程安全分桶/TLSF 级 **`SharedArenaPool`**（$O(1)$–$O(\log N)$ 分配与相邻块合并），专门存放可分页的压缩 `ADAC v1` 载荷；同时单独配置有界 **`PinnedStagingPool`**（固定配额如 1–2 GiB，分尺寸桶/环形槽，专供 D2H/H2D DMA 瞬间周转与 Raw 旁路，严格受 `h2d_end_event` 完成回收控制）。对于启用了 Megatron `--fine-grained-offloading-buffer-size-gib` 的路径，可直接从该预分配区切出固定 staging 段以防止 WDDM 锁页超限。
   - 复用加锁后的 **`QuantilePredictor`**（$Q_{0.99}$ 滚动分位数）按 `(pp_stage, vp_stage, module_group, op_role)` 在编码前向 `SharedArenaPool` 预留精确字节槽位（加 2%–5% 元数据余量），使 C++ 内核**单次直写目标 Arena 槽位**而无中间副本；仅当实测压缩长度偶然超过 $Q_{0.99}$ 预测时才写入备用 overflow 块并即时更新历史窗口。
2. **用在线 Warmup Profiler 替代先知 `ActivationRecord` 字段**：
   - [engine.py:16-29](../src/act_cpu_offload/simulator/engine.py#L16-L29) 的 `compute_compression_score`（$\text{Score}_i = \frac{(D_i - C_i)\cdot \text{Lifetime}_i}{T_{\text{enc}} + T_{\text{dec}}}$）与 [engine.py:235-259](../src/act_cpu_offload/simulator/engine.py#L235-L259) 的 `should_compress_on_admit`（CR 门限、`lifetime >= 2*(enc+dec)`、staging 预算上限、队列排空死线检查）假设已知 `ActivationRecord.{compressed_bytes, t_need_ms, lifetime_ms}`。
   - **落地设计**：依托 Megatron 原生的 **Step 1 Warmup 阶段**（配合 `post_warmup_callback()`），按 `(pp_stage, vp_stage, mb_idx, module_group)` 在线测量并建立滚动标定表：
     - 实际 `lifetime_ms`（从前向 `on_group_commit_forward` 到反向 `on_group_start_backward` 的真实墙钟差）；
     - 滚动 `CR`（`raw_bytes / compressed_bytes`）与实测单核 `enc_ms` / `dec_ms`；
     - 在每个新前向 group 提交时推算绝对死线 `t_need_est = now_ms + lifetime_ms[key]`。
     - **1F1B 差异化效应自然显现**：在 `PP=P` 稳态下，早期微批次（如 `mb=0`）历经 $P$ 个微批次窗口、`lifetime_ms` 最大、`Score` 最高，几乎全部准入压缩；而在 cooldown 末尾微批次或队列积压临近死线（`now + est_queue_wait + enc + dec + h2d > t_need_est`）或 `PinnedStagingPool` 接近高水位时，`should_compress_on_admit` 自动拒绝低收益/短寿命组直接退化为 Raw 存放，保障端到端步时不受反拖。
3. **C++ 动态提级元组优先队列取代 `PrefetchScheduler`**：
   - 将 [async_pipeline.py:194-279](../src/act_cpu_offload/offload/async_pipeline.py#L194-L279) 迁至无 GIL C++ 线程池，取代只能线性逆序索引的 `PrefetchScheduler`（[async_pipeline.py:100-169](../src/act_cpu_offload/offload/async_pipeline.py#L100-L169)），队列排序键升级为三元组 **`(priority_tier, sub_key, seq)`**：
     - `tier=0 (DEMAND_DECODE)` 与 `tier=1 (PREFETCH_DECODE)` 内按 `t_need_est` 升序（**EDF 最早死线优先**）；
     - `tier=2 (ENCODE)` 内按 `-score` 升序（**高压缩收益/长寿命优先**）；
     - 且维护任务槽位句柄表，当某预取解码任务尚未被 worker 领走而反向主线已触达需求点时，支持原地将 `tier=1` 提级为 `tier=0`，彻底解决原 Python `PriorityQueue` 无法动态提级的问题（`#4`）。

---

## 4. 分阶段落地路线与实验评测方案

### 4.1 Phase 0：本仓库零框架依赖内核重构与 S2 复测（先决条件）

**目标**：在不引入 Megatron/TE 任何依赖的前提下，彻底击穿第 2 节定位的 5 层瓶颈，在本地 9800X3D + RTX 5070 Ti S2 上验证纯编解码与流式调度达到设计吞吐下限。

1. **核心改造清单（对应 P0 / P1）**
   - **P0-1**：在 `native/` 暴露支持**调用方传入输出指针 + 预备缓冲容量**及传入 `const Prior*` 的 C++/C-ABI 接口（或直接基于 `pybind11`/`torch::extension`），彻底删除 `encode_from_ptr` 内的 `bytearray(capacity)` / `bytes(encoded[:written])` 及 `adacode_capi.cpp` 内部的 `std::vector` 瞬态分配与拷贝。
   - **P0-2**：实现 C++ `NativeAdjusterTable`，仅在冷启动/周期重拟合时对大张量执行 **1%–5% 等距采样** 构建 `hist[256]`，常态编码严格 1-Pass 传入缓存 `Prior*`。
   - **P0-3**：重构 `WorkerPool` 去除 `call_mtx_` 全局串行锁，改为 C++ 无 GIL 优先级调度器（支持 EDF 解码提级），并恢复 `encode_parallel` 的分块 `max_allowed_exc` 早停。
   - **P0-4**：构建带真实物理后备内存的 `SharedArenaPool`、`QuantilePredictor`（$Q_{0.99}$ 原地预留）、有界 `PinnedStagingPool`（固定锁页上限 + 事后事件及时释放），并在 `step` 结束调用主动 `_reap_completed_h2d(wait=True)` 根除 `async_raw` S2 退化。
   - **P1-1 & P1-2**：实现 `untyped_storage().data_ptr()` 引用计数去重；将每张量 4 个 `Event(enable_timing=True)` 降为组级非计时 CUDA Event。
2. **S2 复测验证方案与达标门槛**
   - 沿用 [async_adacode_experiment_report.md:171-225](async_adacode_experiment_report.md#L171-L225) 的 S2 配置（`batch=16, seq=1024, hidden=1536, layers=16`，独立子进程规避 WSL2 跨模式 `CUDACachingHostAllocator` 滞留）及 S3-A `L=24` 边界验证。
   - **Phase 0 准出硬门槛**：
     1. **数值与完备性**：全模式 `loss_end` 与 `resident` 绝对差 **`0.0`**，`packed_tensors == unpacked_tensors`。
     2. **消除 `async_raw` 退化**：S2 `async_raw` 步时从 `3.000 s` 压回 **`<= 0.95–1.05 s/step`**（逼近或优于同步 `raw` `0.924 s`）。
     3. **释放多核有效编码吞吐与步时收敛**：S2 去重后 BF16 唯一流量为 `7.55 GiB`（`8.10 GB/step`），9800X3D 8 核聚合有效编码率由 `~1.6 GB/s` 跃升至 **`>= 20–24 GB/s`**（单核有效速率从 `0.281 GB/s/core` 提升至 **`>= 2.5–3.5 GB/s/core`**，提升 **9×–12×**）；配合选择性卸载将有效 DRAM 带宽控在双通道 DDR5（`~65–85 GB/s`）上限内，端到端 `async_adacode` 步时从 `9.07–9.74 s` 压降至趋近 **`raw`/`async_raw` 量级（~1.0–1.5 s/step）**，同时保持 **`~1.39×`** 压缩比与 `~24%+` 主机内存节省。

---

### 4.2 Phase 1：单卡 `TP=1, PP=1` 原型与 1F1B 生命周期仿真 vs 真实接入

Phase 1 在本地 **RTX 5070 Ti（`sm_120`, `16,303 MiB` 总显存 / `~12.3 GiB` 空闲显存）+ PyTorch `2.11.0+cu128` + CUDA `12.8` + WSL2（`22.87 GiB` RAM / `16.50 GiB` 锁页硬边界 / `8` 逻辑核）** 上完成从接缝验证到单卡真实 Megatron 烟雾跑通。

#### 1. 本地 `sm_120` + WSL2 部署与运行硬约束清单（基于 `#5` 实机核查）
- **单卡仍需初始化分布式环境**：尽管 `TP=1, PP=1` 下 `forward_backward_no_pipelining` 只逐微批次前向-反向，但 `PipelineOffloadManager.post_warmup_callback()` 中的 `print_offload_summary_table`（`line 77`）与 `pg_collection.pp.rank()` 硬性要求 **`torch.distributed.is_initialized() == True`**，单卡启动必须先初始化 1-rank 进程组并调用 `initialize_model_parallel(1, 1)`。
- **必配环境变量**：必须导出 **`NVTE_CPU_OFFLOAD_V1=1`**（`arguments.py:1828-1830`），否则 TE 算子跳过 `mark_not_offload` 导致权重被误卸载。
- **PyPI 依赖冲突与 `sm_120` 源码构建陷阱**：
  - PyPI 上的 `megatron-core==0.20.1`（`[te]` extra）与 `transformer-engine-torch >= 2.14.0` 硬编码依赖 `transformer_engine_cu13` 且 `transformer_engine_torch` 仅提供 sdist；而 PyPI 最后一版 `cu12` 轮子（`2.13.0`）低于 FGAO + TE CUDA Graphs 所要求的 `>= 2.14.0`。
  - **正确装法**：安装 `megatron-core` 时**不带 `[te]`**（核心仅依赖 `torch>=2.6.0, numpy, packaging`），并针对本机 `CUDA 12.8` 从源码编译 `TransformerEngine`：`NVTE_RELEASE_BUILD=0` 配合 `--no-build-isolation`，必须设置 **`NVTE_CUDA_ARCHS=120`**、**`NVTE_WITH_NCCL_EP=0`**（跳过 NCCL EP 子模块并规避 `libcuda.so.1` 链接报错 `#3381`），并严格限制 **`MAX_JOBS=2` 或 `3`**（默认 8 核并发编译 `nvcc` 模板必然在 `22.87 GiB` 宿主机触发 RAM OOM 杀进程）。
- **`sm_120` 运行时与 WSL2 WDDM 锁页规避**：
  - **规避 TE `#3299`**：RTX 5070 Ti（`sm_120`）每 block 仅 100 KB 共享内存（低于数据中心 `sm_100`），TE 的 `is_supported_by_CC_100()` 在 FP32 输入下调度 `cast_gated_tma` 会报 `CUDA error: invalid argument`——本地训练**必须全程运行 `bf16`/`fp16`**。
  - **单卡不可用项**：`fused_moe_op` 卸载依赖 `moe_megakernel_backend="te"`，而后者硬要求 `EP >= 2`（`transformer_config.py:2011`），单卡无法验证该具体 op（可用普通 `TEGroupedMLP` 的 `expert_fc1`/`moe_act`/`fused_group_mlp` 替代）。
  - **规避 WSL2 WDDM 锁页膨胀**：WSL2 下 `cudaHostAlloc` 经过 `/dev/dxg` + Hyper-V VMBus + Windows WDDM，页锁定额度与分配延迟均比裸机 Linux 更严苛；`use_cpu_pool=False` 的 MoE 变长张量按 2 的幂次分配极易触及 `cudaErrorMemoryAllocation`。必须开启 **`--fine-grained-offloading-buffer-size-gib`**（建议设为 **`2.0–4.0` GiB**，利用 `.venv` 已就绪的 `cuda-bindings 12.9.7` 预申请单块对齐缓冲），配合本设计的有界 `PinnedStagingPool` 守住宿主机内存边界。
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

---

### 4.3 Phase 2：多卡真实 1F1B/VPP + Llama / Qwen / MoE 系统级评测矩阵

在多卡服务器（如 4×/8× GPU PCIe Gen5 / NVLink 节点，含双路多核 CPU 与充足 Host DRAM）部署集成后，开展系统级对比评测：

1. **对照基线与配置组**
   - **Baseline-1（Native FGAO Raw, Pool Mode）**：Megatron 原生 `--fine-grained-activation-offloading`（`buffer_size_gib=0`）。
   - **Baseline-2（Native FGAO Raw, Fixed Buffer）**：Megatron 原生 FGAO + `--fine-grained-offloading-buffer-size-gib`（固定锁页大池）。
   - **Baseline-3（SAC + FGAO Raw）**：Megatron Selective Recomputation（`layernorm`, `moe_act`）+ FGAO Raw。
   - **Ours-Strict（Megatron-AdaCode Strict CR）**：全选定模块压缩，关闭动态旁路（检验峰值 Host DRAM 极限降幅）。
   - **Ours-Deadline（Megatron-AdaCode `score_deadline_aware`）**：启用 `SharedArenaPool` + $Q_{0.99}$ 预留 + 有界 `PinnedStagingPool` + `1F1B t_need` 在线旁路与 EDF 解码提级（主力生产配置）。
2. **模型与并行负载矩阵**
   - **Dense Llama / Qwen 系列（7B–32B 级代表性拓扑）**：`TP=1..4, PP=2..4, VPP=1..4`，扫描上下文长度 `S ∈ {4K, 16K, 32K, 64K}` 与 `activation_offload_fraction ∈ {0.5, 1.0}`，验证 1F1B Stage 0 与 VPP 下长 `lifetime` 压缩效益。
   - **Sparse MoE（如 Qwen-MoE / Mixtral 拓扑，`TEGroupedMLP`）**：重点覆盖动态 token 分布下的 `expert_fc1`, `moe_act`, `fused_group_mlp`（开启 `EP >= 2` 后补充 `fused_moe_op` 与 `--delay-offload-until-cuda-graph`），对比原生 `use_cpu_pool=False` 锁页膨胀与 `SharedArenaPool` 稳定表现。
   - **TE CUDA Graph 组合验证**：在满足 `TE >= 2.14.0` 节点上开启 Dense/MoE TE CG + `Ours-Deadline`，核验图内零重捕获与稳态无误差。
3. **核心评测指标与验收门槛**
   - **Host DRAM 峰值与锁页峰值**：`peak_host_bytes` 相比 Native FGAO Raw 缩减 **$\ge 25\%$**（典型可达 `~25%–30%` 整体激活主存下降），且 `peak_pinned_bytes` 恒定收敛于预设 `PinnedStagingPool` 配额（MoE 场景无跨步增长）。
   - **有效 DRAM 带宽放大率**：实测 CPU 内存总线流量受 `score_deadline_aware` 门限约束，不因盲目压缩导致带宽打穿内存通道，总体控制在预设 $(4+2/r)D$ 预算内。
   - **步时重叠率与端到端吞吐损失**：相较于 Baseline-2/3，在目标 $\lambda = 5\text{–}10\text{ GB/s/GPU}$ 工作区实现 **`>= 85%–95%` 后台解码预取命中率**，端到端训练步时损失控制在 **$\le 2\%$**（[research_plan.md:12](research_plan.md#L12) 既定目标）。
   - **容量换规模净收益（同等 Host DRAM 预算）**：在固定主机内存上限（如每节点受限内存预算）下，量化展示 Megatron-AdaCode 相较 Raw FGAO 可额外承载的**最大微批次数 $M$**、**最大序列长度 $S$** 或 **减少重计算后带来的端到端步时净加速**。

---

## 5. 关键架构风险与待用户拍板的设计决策

### 5.1 关键架构风险矩阵

| 风险类别 | 触发场景与技术根因 | 工程缓解措施 |
|---|---|---|
| **1. 主机 DRAM 通道饱和风险** | 8×GPU 高并发卸载下 $(4+2/r)D$ 放大导致编码/解码核与 H2D/D2H 争抢 DDR5 通道，拖慢 `decode` 反噬 GPU 步时 | 严格启用 `DeadlineAdmitController` 控制 $\lambda_{\text{compress}}$ 总预算；以 `DEMAND_DECODE > PREFETCH_DECODE > ENCODE` 保护反向临界路径；在 NUMA 节点间绑定本地 CPU 线程池与本地内存分配 |
| **2. MoE 动态 Shape 与 `PinnedActivationBuffer` 冲突** | MoE 路由导致每步 `expert_fc1`/`moe_act` 长度跳变：`OffloadTensorPool` 不缓存该组导致内存涨，固定 buffer 易碎片或不够用 | 压缩数据存于支持变长合并的 `SharedArenaPool`；`PinnedStagingPool` 采用固定大小分块槽位（超过单槽阈值时切块流式 D2H/H2D）；`NativeAdjusterTable` 按 `(pp, vp, group, op)` 键控而不依赖固定 shape |
| **3. CUDA Graph 与 PyTorch 版本演进限制** | `full_iteration` CG 依赖 PyTorch `set_override_stale_capture_stream`（PyTorch 2.11 缺失）；TE CG 要求静态锁页地址 | 运行时检测 API 存在性自动屏蔽 `full_iteration` CG；TE CG 下将 D2H/H2D 锚定于 `PinnedActivationBuffer` 静态区间，把压缩/解压全部置入图外宿主回调 |
| **4. 压缩率与步时双目标漂移** | 不同模型/层分布差异大（Dense SwiGLU `1.35×` vs ReLU `1.46×` vs 高熵中间态 `< 1.05×`） | 保持 C++ `nbits=0` 膨胀即退回（最大 +20B）与 `score_deadline_aware` 运行时旁路开关；保留 `codebook_version` 与周期 1%–5% 采样校准确保长训不失真 |

---

### 5.2 四项待用户拍板的设计决策

进入 Phase 0/1 编码实施前，需用户对以下 4 项关键架构权衡做出拍板：

1. **决策一：Phase 1 本地 RTX 5070 Ti 环境的验证路径选择**
   - **选项 A（推荐）：先垫片仿真闭环，再轻量烟雾真装** — Phase 0 完成后，先在单卡用独立 1F1B/VPP 多微批次调度垫片（Mock `ChunkOffloadHandler` / `OffloadTensorGroup`）跑满交错调度、`SharedArenaPool` 与死线旁路回归，同时并行按 `MAX_JOBS=2/3` 源码编译 TE+Megatron 做 2–4 层 `bf16` 接缝兼容性烟雾测试。
   - **选项 B：直接全力转向本地源码编译真装 Megatron-Core + TE** — 立即投入构建完整 Megatron 环境作为所有集成开发底座。
   - **权衡建议**：因单卡 `TP=1, PP=1` 原生 Megatron 走 `no_pipelining` 不会堆叠微批次，且 WSL2 源码编译 TE 耗时并受 `22.87 GiB` RAM 约束，**强烈推荐选项 A**，用垫片快速打磨调度核心，再用真装验证接口合法性，多卡机器就位后直接进入 Phase 2。

2. **决策二：在线异步压缩与调度的默认运行策略**
   - **选项 A（推荐）：默认严格 Deadline 保步时（`score_deadline_aware`）** — 只要队列积压或剩余 `lifetime_ms` 预测无法在 `t_need` 前完成编解码，自动旁路为 Raw 驻留，确保端到端训练吞吐损失 $\le 2\%$。
   - **选项 B：默认强保主机内存压缩比（类似 `--no-encode-bypass`）** — 强制对所有符合 `CR` 阈值的张量执行压缩，即使偶尔错过 `t_need` 引发少量反向等待也在所不惜。
   - **权衡建议**：训练系统首要硬指标通常是训练吞吐（Token/s），突发步时毛刺在分布式同步时会通过 AllReduce 放大到全部 GPU，**推荐默认选项 A**，同时保留命令行 `--strict-compress` 开关服务于极端主机内存受限场景。

3. **决策三：C++ 运行时与 Python/PyTorch 绑定层演进方式**
   - **选项 A（推荐）：升级为 `pybind11` / PyTorch C++ Extension（`torch.utils.cpp_extension`）** — 在 C++ 层直接持握 `at::Tensor`、`c10::cuda::CUDAStream`、`at::cuda::CUDAEvent`、`PriorityWorkerPool` 与 `SharedArenaPool` 会话，完全消除跨语言边界的 GIL 争夺与事件轮询开销，天然适配 Megatron `ChunkOffloadHandler` 批量提交。
   - **选项 B：继续扩展纯 C-ABI `libact_codec.so` + `ctypes` / Cython** — 维持零 PyTorch C++ 编译依赖的纯 C 接口（新增带 `Prior*`、目标指针与 Pool 句柄的 C 函数），继续由 Python 层管理 CUDA Event 与线程同步。
   - **权衡建议**：**Phase 0 可用选项 B 快速完成无 GIL 指针接口补丁并在 S2 验证内核极限**；面向 Phase 1/2 Megatron 融合，**最终推荐切向选项 A**，以彻底消除 Python 对象创建、锁和 CUDA Event 轮询对毫秒级 1F1B 调度的干扰。

4. **决策四：Megatron 主机锁页池与压缩存储池的协同方式**
   - **选项 A（推荐）：固定小配额 `PinnedStagingPool` + 可分页 `SharedArenaPool` 分离架构** — 仅保留 `1–2 GiB` 锁页缓冲专做 D2H/H2D 周转，压缩后的 `ADAC v1` 载荷全部落入可分页的 `SharedArenaPool`（`malloc`/`mmap` 实内存）；虽然在主机端需要写入可分页池，但在 WSL2（`16.50 GiB` 锁页 ceiling）和容器化/受限锁页配额节点上最安全，且能使 `peak_pinned_bytes` 相比 Raw FGAO 暴降 70%–85%。
   - **选项 B：直接复用并改造 Megatron `PinnedActivationBuffer` 为全锁页压缩池** — 所有压缩载荷与 raw staging 共享同一块大 `cudaHostAlloc` 区域（在 Bare-metal Linux H100 服务器上，若直接把 `SharedArenaPool` 置于锁页区，对偶尔 Raw 旁路的张量可免去一次 staging→arena 主机拷贝）。
   - **权衡建议**：**推荐默认采用选项 A**，因为“只让活跃 DMA 窗口锁页、大量长寿命冷压缩块驻留普通物理 DRAM”才符合服务器内存分层经济学；在裸机多卡大内存节点开启 TE CUDA Graph 时，可将 Graph 所需的静态 staging 槽位直接映射至 `PinnedActivationBuffer` 的 `graph_reserved_bytes` 区间，兼顾两者优势。
