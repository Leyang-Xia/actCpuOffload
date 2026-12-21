# 研究背景、系统模型与 AdaCode 无损压缩算法分析

> 主线定义：**面向大模型训练 Activation Offload 的高吞吐无损压缩与生命周期感知内存管理技术**。  
> 本文统一整合原研究规划（WP0–WP5）、四路径系统对比与 DRAM 带宽模型、WP1 Trace 规范、AdaCode 机制深度拆解与批判性文献笔记。

---

## 1. 研究主线、定量目标与工作包（WP0–WP5）

### 1.1 初步定量研究目标

| 指标 | 初步目标 | 说明 |
|---|---|---|
| 数据正确性 | **100% Bit-exact** | 精确保留 `+0.0`、`-0.0`、Subnormal、`±Inf`、NaN Payload 与共享 Storage 语义 |
| Codec 压缩率 | **$\ge 31.0\%$** | 按唯一口径 $(1 - \text{压后}/\text{压前})\times 100\%$；若 128 GB Activation + 4 GB Staging + 5% 池开销要达到 25% 峰值缩减，需约 $\ge 31.5\%$ |
| Activation 峰值 DRAM 缩减 | **$\ge 25\%$** | 以实际分配峰值（含 Arena 碎片、Overflow 与 Staging Buffer）衡量 |
| 端到端训练吞吐损失 | **$\le 2\%$** | 在控制 Decode Deadline Miss 与 DRAM 带宽竞争的前提下 |
| 压缩膨胀保护 | **强制 Raw Fallback** | 不可压缩或生命期过短张量直接保存 Raw，避免容量反增（负压缩率）与 CPU 算力浪费 |

### 1.2 工作包分解（WP0–WP5）

- **WP0 — 场景价值与系统瓶颈建模**：对比 GPU SW / DMA HW / CPU SW / MC HW 四条路径；建立服务器内存收益模型、CPU DRAM 流量放大模型 $(6 - 2p)D$（$p = 1 - C/D$）与多卡 Codec 核心/带宽可行性预算。
- **WP1 — 真实 Activation 数据统计与生命周期 Trace**：优先通过 `saved_tensors_hooks` 与 Offload 模块捕获真正被卸载张量的 `H(E)`、Range-7、零值率、相邻相关性、历史码本 $D_{\text{KL}}(Q\|P)$ / $\Delta L$ 与生产/卸载/Prefetch/消费/释放时间戳。
- **WP2 — 高吞吐 CPU 无损 Codec（Priority #1：AdaCode）**：实现并对比 `Raw`、`AdaCode`（`adacode_topk` / `contiguous_opt` / `zero_aware` + `OnlineAdjuster` + C++17 多线程并行解码）、`ExpHuffman`（含历史码本与 Escape）和 `BitPlane/IBP`。
- **WP3 — 压缩感知变长内存管理**：按 `FixedTensorPool` → `IndependentCompressedPool` → `SharedArenaPool` → `LifoStackPool` 演进，结合 $Q_{0.99}$ 历史分位数预测预留空间与 Overflow 管理。
- **WP4 — 压缩感知异步调度**：结合 $\text{MemorySaved}_i = D_i - C_i$、$\text{Lifetime}_i$ 与 $\text{CodecCost}_i$ 计算优先级 $\text{Score}_i$，实行 **Decode 严格高于 Encode 的 EDF 优先级** 与动态 Raw Fallback。
- **WP5 — 端到端 Pareto 评估**：比较固定配置下的实际内存缩减/吞吐损失，以及固定内存容量下的更大 Batch / 更长序列 / 更少重计算净收益。

### 1.3 来自报告审阅的 P0 / P1 / P2 补充清单

- **P0**：真实训练 CPU 内存构成与成本、四条压缩路径论证、CPU 核数与 DRAM 带宽预算、现代 LLM 实测 Trace、与 LCT / PlaneZip / AdaCode 的精确差异论证。
- **P1**：理论压缩率上限 $\frac{8 - H(E)}{16}\times 100\%$、历史码本 $D_{\text{KL}}(Q\|P)$ 与 $\Delta L$、$Q_{0.99}$ 分位数预分配与 Overflow、Deadline 与动态 Raw Fallback 调度、DIMM 通道带宽与服务器 TCO 分析。
- **P2**：统一线程/NUMA/Chunk/Cache 公平对比基准、特殊浮点值与 `codebook_version` 生命周期正确性。

---

## 2. WP0：系统架构对比、DRAM 带宽模型与多卡可行性约束

### 2.1 四条压缩技术路径对比

| 维度 | 方案 A：GPU 软件压缩 | 方案 B：DMA 硬件压缩 | 方案 C：CPU 软件压缩（本研究） | 方案 D：内存控制器 (MC) 压缩 |
|---|---|---|---|---|
| CPU DRAM 容量收益 | 有 | 有 | 有 | 有 |
| GPU–CPU PCIe 流量缩减 | 有 | 有 | **无** | 通常无 |
| 占用 GPU SM 算力 | **是** | 否 | 否 | 否 |
| CPU 编解码与访存开销 | 无 | 无 | **有** | 无 |
| 无需改动硬件 | 是 | 否 | **是** | 否 |
| 软件语义/生命周期感知 | 高 | 低 | **高** | 极低（透明块粒度） |

#### CPU 侧压缩成立的四个前提
1. CPU DRAM 容量确实是训练系统瓶颈或主要 BOM 成本来源；
2. GPU SM 算力紧张，不宜承担额外压缩/解压 Kernel；
3. CPU 拥有足够剩余核心与 DRAM 带宽；
4. 编解码延迟可以被前向/反向计算与 PCIe 流水隐藏。

### 2.2 CPU DRAM 访问流量放大模型

设单个被卸载 Activation 原始大小为 $D$，压后大小为 $C$，Codec 压缩率为 $p = 1 - C/D$（即 $C = (1 - p)D$；忽略 Cache 命中与 Write-Allocate 细微修正；关于 x86 冷写入 RFO 修正至 $(8 - 3p)D$ 及 NT Store 取舍详见 [Megatron-Core 融合技术设计文档](megatron_adacode_integration.md)）：

| 阶段 | 原始 Offload | CPU 压缩 Offload | GPU 压缩 Offload |
|---|---|---|---|
| D2H 写入 DRAM | $D$ | $D$ | $(1 - p)D$ |
| CPU 编码读 + 写 | $0$ | $D + (1 - p)D$ | $0$ |
| CPU 解码读 + 写 | $0$ | $(1 - p)D + D$ | $0$ |
| H2D 读取 DRAM | $D$ | $D$ | $(1 - p)D$ |
| **DRAM 总流量** | **$2D$** | **$(6 - 2p)D$** | **$2(1 - p)D$** |

- 当 $p = 28.6\%$（压后为压前的 $71.4\%$）时，CPU 压缩的 DRAM 流量为 $5.43D$，相比原始 Offload ($2D$) **放大至 $2.71\times$**；而 GPU 压缩仅为 $1.43D$。
- 这决定了：**不可无差别压缩所有 Activation**，必须同时关注 DRAM 通道带宽预算（注意：减少服务器内存条数量以节省容量时，不能同步牺牲过多 DRAM 通道导致带宽不足）。

### 2.3 多卡吞吐可行性约束

设单 Socket 服务 $N$ 张加速卡，每卡平均卸载速率为 $\lambda$ (GB/s)：
- 稳态 CPU 编码总吞吐需求：$B_{\text{enc}} \ge N \cdot \lambda$
- 稳态 CPU 解码总吞吐需求：$B_{\text{dec}} \ge N \cdot \lambda$
- 稳态 DRAM 带宽需求：$BW_{\text{dram}} \ge (6 - 2p) \cdot N \cdot \lambda$
- 核心数约束：$\frac{N\lambda}{b_{\text{enc}}} + \frac{N\lambda}{b_{\text{dec}}} \le C_{\text{avail}}$

可通过 `PYTHONPATH=src python3 -m act_cpu_offload wp0 --config configs/experiments/wp0_feasibility.json` 对上述公式进行参数扫描验证。

---

## 3. WP1：Activation 统计与生命周期 Trace 规范

### 3.1 为什么不能只抓 Module Forward Hook？

训练框架（PyTorch Autograd、Megatron Core、TorchTitan）在启用重计算（Activation Checkpointing）或选择性 Offload 时，**并不会保存或卸载每一个算子的输出**。
- 第一阶段探测应使用 `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)`（见 [`pytorch_hook.py`](../../src/act_cpu_offload/traces/pytorch_hook.py)）；
- 第二阶段应直接接入实际 Offload 管理器，仅统计真正进入 D2H 卸载队列的 Tensor。

### 3.2 JSONL Trace 记录字段 (`ActivationRecord`)

Trace 文件以 JSON Lines 存储，第一行为全局 Metadata，后续每行对应一个被卸载 Tensor 实例：

| 类别 | 字段 | 说明 |
|---|---|---|
| 身份与拓扑 | `tensor_id`, `step`, `layer_idx`, `op_type`, `microbatch_id`, `rank`, `numa_node` | 定位算子来源、Pipeline Micro-batch 与 NUMA 归属 |
| 形状与容量 | `shape`, `dtype`, `raw_bytes`, `compressed_bytes`, `allocated_bytes` | 区分原始大小、压缩载荷与内存池实际占用 |
| 分布与可压缩性 | `exp_entropy`, `range7_coverage`, `zero_ratio`, `codebook_version` | 衡量理论压缩率上限 $\frac{8 - H(E)}{16}\times 100\%$ 与码本版本 |
| 生命周期时间戳 | `t_produce_ms`, `t_offload_ms`, `t_prefetch_ms`, `t_need_ms`, `t_free_ms` | 评估实际驻留时间 `t_need_ms - t_offload_ms` 与释放顺序（LIFO vs 1F1B） |

---

## 4. AdaCode 深度拆解、验证协议与 CPU 适配分析

> 参考文献：Changshi Li et al., *"AdaCode: Adaptive Lossless Compression for BFloat16 KV Cache"*, EMNLP 2026 ([ACL Anthology](https://aclanthology.org/2026.emnlp-main.269/) / [GitHub `lichangshiwhu/Adacode`](https://github.com/lichangshiwhu/Adacode))。

### 4.1 为什么先看并验证 AdaCode？

在 CPU 侧无损压缩 Activation Offload 的三条核心编码路线（熵编码 Huffman / 固定短码 + 异常值 / 局部 Bit-Plane）中，**AdaCode** 代表了目前工程落地性最高、最适合 SIMD 与多核并行的**固定短码 + 异常值分离**路线：

1. **核心编码路径极简**：正常值仅需整数减法 $code = (\exp - left)$ 与定长位打包；无需维护或遍历 256 项 Huffman 码表，避免了变长码流拼接导致的标量依赖。
2. **原生面向 BF16 指数集中特性**：保留 Sign (1 bit) + Mantissa (7 bits) 合成为 1 个字节 `sign_mass`，仅对 Exponent (8 bits) 做范围压缩，天然保证 **100% Bit-exact**（包括 `-0.0`、Subnormal、`±Inf`、任意 NaN Payload）。
3. **自带可并行解码结构**：通过每个 block 记录异常值起始偏移 `block_base`（或 `tile_invalid_base`），解码端无需串行扫描前缀，可直接按 block 分片做 CPU 多线程/SIMD 并行解码。

### 4.2 官方 AdaCode（`float11` / `CompressorBitMap`）实现细节还原

通过审查 `lichangshiwhu/Adacode` 源码（`compress_bitmap_merge.py`、`compress_tiled_kv.py`、`float_cache_utils.py`、`best_bit_analysis_kv_cache.py`），其实际工作机制如下：

#### 1) 哨兵编码与区间定义
- 候选短码位宽 `nbits ∈ {1, 2, 3, 4}`（在线调整器在 `{2, 3, 4}` 中搜索）。
- **`code == 0` 保留为异常值（Outlier / Invalid）哨兵**。
- 可压缩的连续指数区间为半开区间 $(left, right]$，其中：
  $$left = right - 2^{\text{nbits}} + 1, \quad \text{覆盖 } 2^{\text{nbits}} - 1 \text{ 个连续指数}$$
- 编码规则：
  - 若 $left < \exp \le right$：$\text{code} = \exp - left \in \{1, \dots, 2^{\text{nbits}} - 1\}$；
  - 否则：$\text{code} = 0$，并将完整 8-bit $\exp$ 顺序写入异常值流 `invalid_exp`。

#### 2) 8-Element Byte-Aligned Lane Packing（GPU/SIMD 友好的字节对齐打包）
- 每 **8 个连续元素**组成一个 Lane（占据恰好 $\text{nbits}$ 个字节）：
  - `nbits = 1` → 1 字节/8 元素
  - `nbits = 2` → 2 字节/8 元素
  - `nbits = 3` → 3 字节/8 元素（24-bit 大端打包，`shift = (7 - inner) * 3`）
  - `nbits = 4` → 4 字节/8 元素
- `sign_mass` 流独立存放为 `uint8[N]`：`((u16 >> 8) & 0x80) | (u16 & 0x7F)`。
- 优势：不存在跨多字节任意 bit 偏移读取问题，解码时每个 Lane 的字节偏移固定为 `lane_idx * nbits`。

#### 3) 分块异常值前缀和 `block_base`
- 按固定 Block 大小（本仓库默认 `block_shift = 10`，即 1024 元素/块）统计每个 Block 内的 `code == 0` 异常值数量，构建 `uint32` 包含前缀和 `block_base`（第 $b$ 个 Block 的异常值结束位置，前一 Block 为起始偏移）。
- 这使解码任意 Block $b$ 变成完全独立的纯本地操作，从而可实现无锁多线程并行解码（见 [`native/src/adacode.cpp`](../../native/src/adacode.cpp) `decode_parallel`）。

#### 4) 离线校准 + 轻量级在线参数调整器
- 离线阶段在代理数据集（如 C4）上统计各层指数直方图，初始化每层 `(right, nbits)`。
- 运行时每隔一定步数收集指数直方图，在线程后台评估新的 `(right, nbits)` 并更新后续 Block 的压缩参数。

### 4.3 从 KV-Cache 推理迁移到 CPU Activation Offload 训练的关键改进

#### 差异 A：`Top-K` 启发式选窗 vs 精确连续滑动窗口 (`adacode_topk` vs `contiguous_opt`)
- **官方实现**：`float_cache_utils.py:analysis_best_bits` 先按频率降序取 **非连续 Top-$K$**（$K = 2^{\text{nbits}} - 1$）个指数，然后取 `right = max(topk)`。
- **发现的问题**：官方运行时实际压缩的是**连续区间** $(right - (2^{\text{nbits}} - 1), right]$，而非 Top-$K$ 集合。当训练 Activation 存在双峰或远端异常峰（例如 `ReLU` 产生大量 `exp = 0`，主峰在 `exp = 124..128`；或少数通道产生较大激活 `exp = 135`）时，Top-$K$ 可能包含离群高/低指数，导致 `max(topk)` 偏移，连续窗口漏掉大量主峰元素。
- **验证方法**：在 [`short_code_model.py`](../../src/act_cpu_offload/analysis/short_code_model.py) 与 `python3 -m act_cpu_offload adacode` 中同时实现官方 `adacode_topk` 与 $O(256)$ 精确滑动窗口 `contiguous_opt`，在 `relu_sparse`、`moe_expert` 等分布上直接对比两者实际压缩率。

#### 差异 B：双峰零值场景 (`zero_aware`)
- 对于 `ReLU` 等存在大量精确零值（`exp = 0`）且非零主峰在 `exp ≈ 124..128` 的 Activation，`exp = 0` 与主峰之间相隔 > 100 个指数，任何单一连续窗口都无法同时覆盖两者。
- **改进设计**：在 `nbits >= 2` 时提供可选模式 `zero_aware`（`flags & 0x01`）：`code = 0` 仍为异常值哨兵，`code = 1` 专门映射 `exp == 0`，剩余 `2^nbits - 2` 个码字用于非零连续区间 `[base_exp, base_exp + 2^nbits - 3]`。

#### 差异 C：最坏情况不可压缩数据的 Raw Fallback
- 官方 AdaCode 若遇到高熵张量（如异常值比例 > 50%），`sign_mass(1B) + exp_data(nbits/8 B) + invalid_exp(q B)` 会导致体积**膨胀**（最坏压缩率可达 `-50% ~ -100%`）。
- 我们的 `ADAC` v1 格式支持 `nbits = 0` **Raw Fallback**：一旦编码体积 $\ge$ 原始大小（或包含 header 后膨胀），立即回退至 `nbits = 0` 直接保存原始 BF16，将最坏额外开销严格锁定为 20 字节 Header。

#### 差异 D：训练时 Codebook Versioning 与 CPU 内存带宽约束
- 训练过程中前向写入、反向异步读取，若在线调整器中途更新参数，已压缩但尚未解压的张量必须携带 `codebook_version` 与自身参数头（`ADAC` Header 自描述 `(nbits, flags, base_exp, codebook_version)`，天然消除版本错配风险）。
- 同时需要验证 C++17 单线程与多核并行编解码吞吐（GB/s）能否匹配多卡 Offload 速率而不触及 CPU DRAM 带宽上限。

### 4.4 第一步验证操作指南

```bash
# 1. 运行 Python 端 AdaCode 全面验证（位精确性 + 三种选窗策略消融 + 在线漂移调整）
PYTHONPATH=src python3 -m act_cpu_offload adacode

# 2. 运行 WP0–WP5 模型与仿真
PYTHONPATH=src python3 -m act_cpu_offload wp0 --config configs/experiments/wp0_feasibility.json
PYTHONPATH=src python3 -m act_cpu_offload wp1
PYTHONPATH=src python3 -m act_cpu_offload wp2
PYTHONPATH=src python3 -m act_cpu_offload wp4 --config configs/experiments/wp4_1f1b_sim.json

# 3. 运行 Python 单元测试
PYTHONPATH=src python3 -m unittest tests.test_adacode tests.test_analysis -v

# 4. 编译并运行 C++17 原生单元测试与单/多线程吞吐基准
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release && cmake --build native/build -j
ctest --test-dir native/build --output-on-failure
./native/build/bench_adacode
```

---

## 5. 批判性文献调研笔记

### 5.1 AdaCode (EMNLP 2026, `lichangshiwhu/Adacode`) — **[Priority #1]**
- **定位**：BFloat16 KV Cache 推理无损压缩（在仓库中对应 `float11`）。
- **核心机制**：`code=0` 作为异常值哨兵，`(left, right]` 连续指数映射至 `1..2^nbits-1`，8 元素字节对齐 Lane Packing，`tile_invalid_base` 前缀和支撑并行解码，离线 C4 校准 + 后台在线调整。
- **需注意的细节与迁移缺口**：
  1. `analysis_best_bits` 用非连续 Top-$K$ 选参数、`max(topk)` 定右边界，与运行时连续窗口存在不一致性，在多峰训练激活上可能次优；
  2. 原实现为 GPU Triton Kernel，面向推理 KV Append，未处理不可压缩张量的 Raw Fallback 与训练双向流水的 Decode Deadline 调度。

### 5.2 SplitZip
- **定位**：Prefill-Decode 分离式 LLM 推理服务中的 KV Cache 网络传输加速。
- **核心机制**：离线校准 Top-16 指数码本映射为 4-bit 短码，异常指数进入稀疏逃逸流，GPU 高吞吐编解码。
- **对比**：SplitZip 偏重静态 Top-16 查表 + GPU 解码；AdaCode 更强调连续偏移减法与在线自适应调整。

### 5.3 LCT (Lossless Compression for Training)
- **核心贡献**：不仅包含中心平移与有限变长指数编码，还完整实现了**动态变长压缩张量分配/释放、Shared OverflowBuffer 与 PyTorch Autograd 集成**，在 NanoGPT 上报告峰值显存降低 24.6%、训练时间增加 7.2%。
- **启示**：如果只是将“共享码本 + 变长内存池”从 GPU 照搬到 CPU，创新性不足；CPU 侧研究必须突出 **NUMA 感知、DRAM 带宽受限调度、DMA Staging 与 Backward Deadline**。

### 5.4 PlaneZip
- **核心机制**：128-byte 块级 Bit-Plane 重组，在全零、Delta Bit-Plane、标准 Bit-Plane 与 Zero-Masked Bit-Plane 间自适应切换。
- **文献核查注意**：
  1. 原文部分实验基于小 Batch Size CPU 训练迭代与精度转换得到的 BF16；
  2. 系统级加速多基于 Trace-driven Simulation；
  3. GPT-2 报告 **49.2%** 压缩率中包含大量高压缩的 Attention 概率/Dropout/Mask 张量，排除后剩余激活约 **31.5%**。在现代 FlashAttention 训练中不能直接套用 **41.5%** 几何平均值作为预期。

### 5.5 ZipNN / NeuralZip / ZipCCL
- 作为无损浮点压缩的熵编码（Huffman / ANS）基线，具有最高理论压缩率逼近度，但在 CPU 上需警惕变长位流串行解码与在线码本构建开销。

### 5.6 现有训练框架支持
- **Megatron Core**：支持 Submodule 粒度 Offload 决策与异步 D2H/H2D；
- **TorchTitan**：支持计算图级 Prefetch 调度；
- **Transformer Engine**：支持 Activation Offload 与 Pinned Memory 缓冲管理。
