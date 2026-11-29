# Priority #1：AdaCode 深度拆解、验证协议与 CPU Activation Offload 适配分析

> 参考文献：Changshi Li et al., *"AdaCode: Adaptive Lossless Compression for BFloat16 KV Cache"*, EMNLP 2026 ([ACL Anthology](https://aclanthology.org/2026.emnlp-main.269/) / [GitHub `lichangshiwhu/Adacode`](https://github.com/lichangshiwhu/Adacode))。

---

## 1. 为什么先看并验证 AdaCode？

在 CPU 侧无损压缩 Activation Offload 的三条核心编码路线（熵编码 Huffman / 固定短码 + 异常值 / 局部 Bit-Plane）中，**AdaCode** 代表了目前工程落地性最高、最适合 SIMD 与多核并行的**固定短码 + 异常值分离**路线：

1. **核心编码路径极简**：正常值仅需整数减法 $code = (\exp - left)$ 与定长位打包；无需维护或遍历 256 项 Huffman 码表，避免了变长码流拼接导致的标量依赖。
2. **原生面向 BF16 指数集中特性**：保留 Sign (1 bit) + Mantissa (7 bits) 合成为 1 个字节 `sign_mass`，仅对 Exponent (8 bits) 做范围压缩，天然保证 **100% Bit-exact**（包括 `-0.0`、Subnormal、`±Inf`、任意 NaN Payload）。
3. **自带可并行解码结构**：通过每个 block 记录异常值起始偏移 `block_base`（或 `tile_invalid_base`），解码端无需串行扫描前缀，可直接按 block 分片做 CPU 多线程/SIMD 并行解码。

---

## 2. 官方 AdaCode（`float11` / `CompressorBitMap`）实现细节还原

通过审查 `lichangshiwhu/Adacode` 源码（`compress_bitmap_merge.py`、`compress_tiled_kv.py`、`float_cache_utils.py`、`best_bit_analysis_kv_cache.py`），其实际工作机制如下：

### 2.1 哨兵编码与区间定义
- 候选短码位宽 `nbits ∈ {1, 2, 3, 4}`（在线调整器在 `{2, 3, 4}` 中搜索）。
- **`code == 0` 保留为异常值（Outlier / Invalid）哨兵**。
- 可压缩的连续指数区间为半开区间 $(left, right]$，其中：
  $$left = right - 2^{\text{nbits}} + 1, \quad \text{覆盖 } 2^{\text{nbits}} - 1 \text{ 个连续指数}$$
- 编码规则：
  - 若 $left < \exp \le right$：$\text{code} = \exp - left \in \{1, \dots, 2^{\text{nbits}} - 1\}$；
  - 否则：$\text{code} = 0$，并将完整 8-bit $\exp$ 顺序写入异常值流 `invalid_exp`。

### 2.2 8-Element Byte-Aligned Lane Packing（GPU/SIMD 友好的字节对齐打包）
- 每 **8 个连续元素**组成一个 Lane（占据恰好 $\text{nbits}$ 个字节）：
  - `nbits = 1` → 1 字节/8 元素
  - `nbits = 2` → 2 字节/8 元素
  - `nbits = 3` → 3 字节/8 元素（24-bit 大端打包，`shift = (7 - inner) * 3`）
  - `nbits = 4` → 4 字节/8 元素
- `sign_mass` 流独立存放为 `uint8[N]`：`((u16 >> 8) & 0x80) | (u16 & 0x7F)`。
- 优势：不存在跨多字节任意 bit 偏移读取问题，解码时每个 Lane 的字节偏移固定为 `lane_idx * nbits`。

### 2.3 分块异常值前缀和 `block_base`
- 按固定 Block 大小（本仓库默认 `block_shift = 10`，即 1024 元素/块）统计每个 Block 内的 `code == 0` 异常值数量，构建 `uint32` 包含前缀和 `block_base`（第 $b$ 个 Block 的异常值结束位置，前一 Block 为起始偏移）。
- 这使解码任意 Block $b$ 变成完全独立的纯本地操作，从而可实现无锁多线程并行解码（见 [`native/src/adacode.cpp`](../native/src/adacode.cpp) `decode_parallel`）。

### 2.4 离线校准 + 轻量级在线参数调整器
- 离线阶段在代理数据集（如 C4）上统计各层指数直方图，初始化每层 `(right, nbits)`。
- 运行时每隔一定步数收集指数直方图，在线程后台评估新的 `(right, nbits)` 并更新后续 Block 的压缩参数。

---

## 3. 我们发现的关键问题与改进假设（待验证项）

将官方 AdaCode 从 **GPU KV-Cache 推理** 迁移到 **CPU Activation Offload 训练**，必须先验证以下四个关键差异：

### 差异 A：`Top-K` 启发式选窗 vs 精确连续滑动窗口 (`adacode_topk` vs `contiguous_opt`)
- **官方实现**：`float_cache_utils.py:analysis_best_bits` 先按频率降序取 **非连续 Top-$K$**（$K = 2^{\text{nbits}} - 1$）个指数，然后取 `right = max(topk)`。
- **潜在问题**：官方运行时实际压缩的是**连续区间** $(right - (2^{\text{nbits}} - 1), right]$，而非 Top-$K$ 集合！当训练 Activation 存在双峰或远端异常峰（例如 `ReLU` 产生大量 `exp = 0`，主峰在 `exp = 124..128`；或少数通道产生较大激活 `exp = 135`）时，Top-$K$ 可能包含一个离群高/低指数，导致 `max(topk)` 偏移，连续窗口反而漏掉大量主峰元素！
- **验证方法**：在 `short_code_model.py` 与 `run_adacode_verify.py` 中同时实现官方 `adacode_topk` 与 $O(256)$ 精确滑动窗口 `contiguous_opt`，在 `relu_sparse`、`moe_expert` 等分布上直接对比两者实际压缩比。

### 差异 B：双峰零值场景 (`zero_aware`)
- 对于 `ReLU` 等存在大量精确零值（`exp = 0`）且非零主峰在 `exp ≈ 124..128` 的 Activation，`exp = 0` 与主峰之间相隔 > 100 个指数，任何单一连续窗口都无法同时覆盖两者。
- **改进设计**：在 `nbits >= 2` 时提供可选模式 `zero_aware`（`flags & 0x01`）：`code = 0` 仍为异常值哨兵，`code = 1` 专门映射 `exp == 0`，剩余 `2^nbits - 2` 个码字用于非零连续区间 `[base_exp, base_exp + 2^nbits - 3]`。`run_adacode_verify.py` 将量化其相比 `contiguous_opt` 在 `relu_sparse` 与平滑分布上的收益与代价。

### 差异 C：最坏情况不可压缩数据的 Raw Fallback
- 官方 AdaCode 若遇到高熵张量（如异常值比例 > 50%），`sign_mass(1B) + exp_data(nbits/8 B) + invalid_exp(q B)` 会导致体积**膨胀**（最坏接近 `1.5× ~ 2×`）。
- 我们的 `ADAC` v1 格式支持 `nbits = 0` **Raw Fallback**：一旦编码体积 $\ge$ 原始大小（或包含 header 后膨胀），立即回退至 `nbits = 0` 直接保存原始 BF16，将最坏额外开销严格锁定为 20 字节 Header。

### 差异 D：训练时 Codebook Versioning 与 CPU 内存带宽约束
- 训练过程中前向写入、反向异步读取，若在线调整器中途更新参数，已压缩但尚未解压的张量必须携带 `codebook_version` 与自身参数头（`ADAC` Header 自描述 `(nbits, flags, base_exp, codebook_version)`，天然消除版本错配风险）。
- 同时需要验证 C++17 单线程与多核并行编解码吞吐（GB/s）能否匹配多卡 Offload 速率而不触及 CPU DRAM 带宽上限。

---

## 4. 第一步验证操作指南

```bash
# 1. 运行 Python 端 AdaCode 全面验证（位精确性 + 三种选窗策略消融 + 在线漂移调整）
python3 scripts/run_adacode_verify.py

# 2. 运行 Python 单元测试
PYTHONPATH=src python3 -m unittest tests.test_adacode tests.test_analysis -v

# 3. 编译并运行 C++17 原生单元测试与单/多线程吞吐基准
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bench_adacode
```
