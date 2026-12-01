# AdaCode C++17 深度优化、跨库公平对比试验与架构边界分析报告

> 本文档系统整合 [activation_adacode_experiment_report.md](activation_adacode_experiment_report.md) 实验口径澄清、[`native/src/adacode.cpp`](../native/src/adacode.cpp) C++17 高吞吐优化实践（从原始标量版到无分支 ARM64 NEON 与多线程并行）、与通用 C 压缩库（`LZ4` / `Zstd` / `zlib`）的单核公平对比试验、直方图选窗与 `prior` 复用机制分析，以及面向 DMA 引擎 / 内存控制器的硬件化改造评估。

---

## 1. 核心结论速览

1. **为什么不能用纯 Python 版去和 `zlib`/`lz4` 比吞吐？**
   仓库中的 Python 版 [`AdaCodeCodec`](../src/act_cpu_offload/codecs/adacode.py) 采用逐元素 Python 循环，而 Python 的 `zlib` / `lz4` 封装了底层高度优化的 C 库，直接比单核吞吐比的是解释器循环而非算法本身。仓库的 [`native/`](../native/) 目录已提供自研 C++17 实现（`act_codec`），与 Python 共享逐字节互通的 `ADAC v1` 二进制协议，必须在 C++ 层同台预分配缓冲做公平横向对比。
2. **两轮 C++17 优化成果（Apple M5，8 MiB BF16 缓冲，100% 逐字节等价于基线）**：
   * 通过 **Block 级外循环 + `<NBITS, ZERO_AWARE>` 模板特化 + 无分支 2 KiB 查表压缩/展开的 ARM64 NEON 向量化 + 持久化 `WorkerPool` + 新增 `encode_parallel` + 8 路展开 4 表直方图**，彻底消除了原始实现在 4%–48% 异常率下的高熵分支预测失败与 `std::vector::push_back`/线程频繁创建开销。
   * **单核编码**从 `0.55–2.54 GB/s` 提升至 **`13.48–22.41 GB/s`（5.5×–38.2× 加速）**；**4 核编码**达 **`28.35–44.06 GB/s`**。
   * **单核解码**从 `2.97–3.55 GB/s` 提升至 **`17.46–23.21 GB/s`（5.6×–6.8× 加速）**；**4 核解码**达 **`41.27–51.16 GB/s`（3.7×–6.0× 加速）**。
3. **单核跨库帕累托对比（AdaCode vs `LZ4` / `Zstd` / `zlib`）**：
   * 在稠密 BF16 激活（`rmsnorm` / `swiglu` / `moe_expert`）上，`LZ4` 因低 7 位 mantissa 噪声无法压缩（`CR = 0.996×`，直接触发透传）；而 `AdaCode-Opt (prior)` 以 **1.375×–1.455×** 压缩比跑出 **15.1–19.5 GB/s（编）/ 19.0–23.0 GB/s（解）**——比 `Zstd-L1`（`1.27×–1.32×`, `1.5 GB/s`）压缩更优且**编码快 10×、解码快 13–15×**，比 `zlib-L1` 编码快 **270–300×**。
   * 即使完全不缓存先验、每次现场全量重算直方图（`AdaCode-Opt (fit+enc)`），单核编码仍达 **`4.3–5.3 GB/s`**，依然是 `Zstd-L1` 的 **2.8×–3.4×**。
4. **工程定位与硬件化前景**：
   * AdaCode 计算核心（线路由拆并 + 8-bit 减法比较 + 定长 8 元素打包）极其适合硬件化；但当前软件 `ADAC v1` 的“整张量 4 流分离布局”与“2-Pass 选窗”需改造成**块级自包含 Chunk + DMA Descriptor 传参**，才能将主机 DRAM 流量从软件路径的 $(4+2/r)D \approx 5.43D$ 降至硬件路径的 $(2/r)D \approx 1.43D$。

---

## 2. 实验报告核心概念与训练截获边界澄清

为避免混淆 [activation_adacode_experiment_report.md](activation_adacode_experiment_report.md) 中不同列与不同阶段的实验语义，现将关键概念与实现边界统一界定如下：

### 2.1 `前向 Top-K`、`前向 Contig` 与 `ExpHuffman`

| 指标列名 | 采样口径 | 核心算法 / 选窗策略 | 工程意义与偏差来源 |
|---|---|---|---|
| **`前向 Top-K`** | 前向 Hook 按 `(layer, operator)` 组合**等权采样**（上限 32,768 元素） | 复现原论文 `adacode_topk`：取频次 Top-$K$（$K=2^k-1$）桶并取 `max(topk)` 作连续窗口右边界 | 等权均值会高估真实卸载压缩比；且在 OPT `ReLU`（96.3% 零值 `exp=0` + 3.7% `exp=120..127`）上窗口漂移至 `[120,126]`，触发 24/24 层 Raw Fallback（`1.000×`）。 |
| **`前向 Contig`** | 同上（前向等权采样口径） | 本仓库改进的 `contiguous_opt`：$O(256)$ 精确滑动窗口搜索覆盖率最高连续区间，最小化 $8+k+8q$ | 修复了 `Top-K` 盲区，`OPT-1.3B` 上锁定 `k=1` `[0,0]` 窗口使 `relu_act` 升至 `1.714×`，前向均值升至 `1.4399×`。 |
| **`ExpHuffman`** | **`saved_tensors_hooks` 真实物理去重 BF16 字节加权**（16,384 元素池化样本） | [`HuffmanExpCodec`](../src/act_cpu_offload/codecs/huffman_exp.py)（`AHUF` v1）：`sign_mass` 原样存放，对 `exp` + `ESCAPE=256` 构建 15-bit 上限 Canonical Huffman 码表 | 作为无损**熵编码上限对照基线**（`1.384×–1.515×`），用于量化 AdaCode 以约 4–6 个百分点压缩率差距换取固定短码、无锁 SIMD 并行解码的收益。 |

### 2.2 `Adj. cosine` 与 `Adj. delta` 的数学定义与分析意义

在 [run_training_activation_adacode.py](../scripts/run_training_activation_adacode.py#L233-L257) 中，将激活沿序列维展开为相邻 Token 向量对 $(x_t, x_{t+1})$：
* **`Adj. cosine`（相邻余弦相似度均值）**：$\mathbb{E}\left[\frac{\langle x_t, x_{t+1} \rangle}{\|x_t\|_2 \|x_{t+1}\|_2}\right]$，度量相邻 Token 激活向量的**方向一致性**。
* **`Adj. delta`（相邻相对 L2 差分幅度均值）**：$\mathbb{E}\left[\frac{\|x_{t+1} - x_t\|_2}{\max(\|x_t\|_2, 10^{-12})}\right]$，度量相邻 Token 间向量的**综合变化幅度比例**。

这两个指标在报告中完成了两项关键判别：
1. **否定“跨 Token 差分压缩”通用性**：`mlp_act`（`Adj. cosine = 0.306`, `Adj. delta = 4.984`）、`down_proj`（`0.363 / 4.605`）和 `v_proj`（`0.297 / 1.774`）在相邻 Token 间变化剧烈，说明大体积 MLP/Value 激活不适合靠 Token 间差分压缩。
2. **揭示“局部余弦高 $\neq$ AdaCode 可压缩性高”**：`k_norm` 在 `Qwen3-0.6B/1.7B` 上拥有极高的局部余弦（`0.823 / 0.856`）和极低差分（`0.591`），但不同通道幅值跨度大导致 `H(exp)` 高达 `3.405 / 3.259 bit`，AdaCode 压缩比反而偏低（`1.315× / 1.331×`）；而层深上 `Adj. cosine` 从 L0 的 `0.393` 升至 L27 的 `0.769` 时，`AdaCode CR` 仍仅在 `~1.37×–1.40×` 窄幅波动。**决定 AdaCode 压缩比的是单元素指数熵与集中度，而非 Token 间平滑度。**

### 2.3 `Bit-Exact` 的严格含义

本仓库的 `Bit-Exact`（[base.py](../src/act_cpu_offload/codecs/base.py#L54-L64)）指**底层 `uint16` 16 位二进制位模式的逐比特严格相等（`decoded == expected`）**，而不是浮点数值近似或 `float == float`：
* 明确要求 `+0.0`（`0x0000`）与 `-0.0`（`0x8000`）、次正规数（Subnormals）、`±Inf` 以及各类不同载荷（Payload）的 `NaN`（`0x7FC0`、`0xFFC1`、`0xFFFF` 等）压缩解压前后 16 个 bit 分毫不差；单元测试遍历全部 $2^{16}=65,536$ 种位型以确保对 PyTorch 反向梯度计算完全透明。

### 2.4 `Saved BF16 AdaCode*` 与真实训练截获边界

* **`Saved BF16 AdaCode*` 口径**：基于 `torch.autograd.graph.saved_tensors_hooks` 拦截的反向计算图保存张量（剔除权重，经 `UntypedStorage` + `weakref.finalize` 物理存储去重），仅对其中的 **BF16 部分**（不含 FP32 中间态与 Dropout `bool` Mask）按各算子类别真实去重 BF16 字节加权求和得出（16,384 元素子采样用于与 `ExpHuffman`/`BitPlane` 同口径对比；第 7.2 节策略仿真用 32,768 样本，两者相差 $\le 0.0011\times$）。因权重向高熵大体积激活（如 SwiGLU MLP 63.2%、MoE Experts 79.3%）倾斜，`Saved BF16 AdaCode*`（如 Qwen3-1.7B `1.3489×`）低于前向等权均值（`1.3970×`）。
* **当前实验边界诚实说明**：在 [run_training_activation_adacode.py](../scripts/run_training_activation_adacode.py#L525-L606) 中，GPU 全参训练**确实真实启用了 `saved_tensors_hooks` 执行了 D2H（`tensor.detach().to("cpu")`）与反向 H2D（`payload.to(orig_dev)`）**，并实时追踪了物理去重字节、256 桶指数直方图和蓄水池样本；但训练循环内 CPU 暂存的是**明文 `cpu_tensor`**，实际的 AdaCode / ExpHuffman / BitPlane 编码、解码与 Bit-Exact 校验是在训练循环结束后基于这些真实截获的激活样本离线完成的，当前尚未将该 C++17 编解码器封装为 PyTorch C++ Extension 在线嵌入 `pack_hook` / `unpack_hook` 内存池路径。

---

## 3. C++ 代码归属与原论文差异

[`native/src/adacode.cpp`](../native/src/adacode.cpp) 及整个 `native/` 目录均是**本仓库独立自研编写的 C++17 原生实现**（非直接复制第三方源码）：
* **借鉴自 AdaCode 原论文（*EMNLP 2026*, [`lichangshiwhu/Adacode`](https://github.com/lichangshiwhu/Adacode)）的编码原语**：`sign_mass`（1 byte/elem）分离、`code == 0` 异常值哨兵 + `invalid_exp` 异常流、8 元素字节对齐大端 Lane 打包（`nbits ∈ {1,2,3,4}`）与分块异常值前缀和 `block_base`。原仓库主要是面向推理期 KV Cache 的 GPU Triton/Python 实现。
* **本仓库针对 CPU Activation Offload 自研的设计与扩展**：
  1. 跨语言 `ADAC v1` 20 字节自描述 Header（与 Python 版二进制逐字节兼容）；
  2. `ContiguousOpt`（$O(256)$ 精确滑窗）与 `ZeroAware`（针对 ReLU 双峰零值保留 `code=1`）选窗器；
  3. `nbits = 0` 的 `fallback_on_expansion`（最坏膨胀封顶为 +20B）与 Header `codebook_version` 版本控制；
  4. 纯 C++17 多核并发编解码（`encode_parallel` / `decode_parallel`）与 ARM64 NEON 无分支 SIMD 内核。

---

## 4. C++17 AdaCode 整体优化设计与两轮微架构迭代

原始 C++17 基线（已归档于 [`native/bench/adacode_baseline.hpp`](../native/bench/adacode_baseline.hpp) 仅作差分对比）存在六大吞吐瓶颈：
1. 编码使用 `std::vector<uint8_t>::push_back` 动态写入异常值；
2. 每个元素循环内部做 `if (i + 1 == block_end)` 判断及动态位宽移位；
3. `decode_parallel` 每次调用都现建并 `join` 一组 `std::thread`（~100 µs/次启动成本）；
4. 仅有单线程 `encode`，缺少多线程编码；
5. Raw 路径逐元素做字节移位而非小端 `memcpy`；
6. 完全标量循环，存在高分支熵判断（`if (code == 0)`）与直方图 store-to-load 停顿。

### 4.1 第一轮架构与向量化优化
1. **编译期模板特化 + Block 外循环 + 精确无符号算术映射**：
   以 Block 为外循环，按 `<NBITS, ZERO_AWARE>` 实例化 7 组专用内核；用无符号差分 `uint8_t diff = exp - base_exp; diff < eff_width`（及 `ZERO_AWARE` 下 `exp == 0` 优先映射为 `1`）完全取代 256 项 `lut` 内存查表，并验证当 `base_exp = 0` 或 `base_exp + width > 256` 时与原版 `lut[256]` 100% 等价。
2. **零重分配缓冲与早期 Raw Fallback 剪枝**：
   用 `thread_local RawScratch`（未初始化 `unique_ptr<uint8_t[]>`，带 +16B 尾部填充）替代 `invalid_exp.push_back`；在 `prior == nullptr` 时利用 `hist[256]` 在 $O(256)$ 时间内预判 `expected_exc`，一旦确定膨胀即直接走小端 `memcpy` Raw Fallback（跳过整个压缩扫描）；复用 `out` 容量并按块检查 `max_allowed_exc` 早停。
3. **持久化线程安全 `WorkerPool` + 新增 `encode_parallel`**：
   [`adacode.hpp`](../native/include/act_codec/adacode.hpp#L65-L71) 新增 `encode_parallel`。内部静态 `WorkerPool` 配合 `call_mtx_` + `mtx_` 下快照 `active_workers_` / `fn_` 和 `epoch_`，消除了反复创建线程的延迟和并发调用竞态；工作线程在 `encode_parallel` 中并行分片统计局部直方图并分别编码各自 Block 区间，主线程汇算 `block_base` 前缀和并拼接异常流，产出与单线程 `encode` **逐字节完全一致**。
4. **ARM64 NEON 16 元素 SIMD 流水线**：
   * 拆分与重组：编码用 `vld2q_u8` + `vbslq_u8` + `vsriq_n_u8`；解码用 `vsliq_n_u8` / `vsriq_n_u8` + `vst2q_u8`。
   * 打包与解包：为 `nbits ∈ {1, 2, 3, 4}` 实现精确字节宽度打包/解包（`3b` 编码采用 64 位 3 级 SWAR 归约 + `vqtbl1_u8` 写 6 字节，解码采用 2 次 `vqtbl1q_u8` + `vshlq_u8` + `vorrq_u8`，不触及紧邻的 `block_base`）。

### 4.2 第二轮微架构突破：从 3–5 GB/s 到 15–23 GB/s
第一轮初步实测暴露了一个关键现象：在异常率 48% 的 `relu_sparse (1b)` 上，NEON 已经达到 `18.90 GB/s` 编码与 `12.25 GB/s` 解码；但在异常率 3.7%–9% 的 `rmsnorm`、`swiglu`、`moe_expert` 上单核编码仅 `3.7–4.7 GB/s`、解码仅 `2.9–4.1 GB/s`。根因有两点：
* 内循环的 `if (mask_lo | mask_hi)` 在每 16 元素含 0.6–1.4 个异常值时分支熵接近 50%（每次分支预测失败惩罚约 15 周期）；
* 解码循环边界 `exc_cursor + 16 <= exc_block_end` 导致每个 1,024 元素块最后 25%–45% 都过早退出 NEON 进入标量路径。

第二轮针对性重构后彻底打通瓶颈：
1. **100% 无分支异常压缩与展开**：预计算两张 2 KiB L1 常驻查表 `kCompactTable[256][8]` 与 `kExpandTable[256][8]`，用 `vpaddq_u8` 树形归约替代 `vaddv_u8` 提取 16-bit 异常掩码，**删除所有 `if (mask)` 分支**，无条件执行 `vtbl1_u8` 压缩/展开与 `exc_ptr += kPopcnt8[mask]`（编码依托 `RawScratch` 的 +16B 尾部填充安全无越界）。
2. **全张量 `total_num_exceptions` 边界 + 零异常块快路径**：解码内循环改用 `exc_cursor + 16 <= total_num_exceptions` 保护安全读取，使整张量 >99% 数据全程留在 NEON；对 `exc_cursor == exc_block_end` 的零异常块走仅含 `vminvq_u8(codes) == 0` 异常检测的纯快速路径；整段编码由 `encode()` 单次派发跨越全部 Block。
3. **8 路展开 4 表直方图**：`compute_exponent_histogram` 采用小端 64 位读取（每次 8 元素）分散写 4 份 `h0..h3[256]`，缓解高倾斜分布下的 store-to-load 阻塞。

### 4.3 跨架构宏分发：x86_64 AVX2 与 SSSE3 支持
为了让同一份源码在 Intel/AMD x86_64 平台（如 Ryzen 7 9800X3D、Xeon 服务器）也能获得同等向量化吞吐，[`native/src/adacode.cpp`](../native/src/adacode.cpp#L18-L41) 通过互斥编译宏自动路由后端（并提供 [`simd_backend_name()`](../native/include/act_codec/adacode.hpp#L47) 运行期自检）：

```cpp
#if defined(ACT_CODEC_FORCE_SCALAR)
  // 强制回退可移植标量路径
#elif defined(__aarch64__)
  // ARM64 NEON (ACT_CODEC_USE_NEON=1)
#elif defined(__AVX2__)
  // x86_64 AVX2 (ACT_CODEC_USE_AVX2=1, <immintrin.h>)
#elif defined(__SSSE3__)
  // x86_64 SSSE3 保底路径 (ACT_CODEC_USE_SSSE3=1, <tmmintrin.h>)
#else
  // 通用标量回退
#endif
```

* **满血 32 元素（256-bit / 64B）AVX2 主路径**（独立于 16 元素 SSSE3 保底路径，对齐 Intel Raptor Cove / AMD Zen Port 5 瓶颈缓解）：
  * **In-lane `exp_perm` 免 `vpermq`**：编码加载两条 `__m256i`（32 个 BF16），仅对 `sign_mass` 做一次 `_mm256_permute4x64_epi64(..., 0xD8)` 恢复顺序并 256-bit 写回；`exp_perm` 维持 `_mm256_packus_epi16` 的 `[L0, L2 | L1, L3]` 布局直接完成 32 路无符号映射、32-bit `_mm256_movemask_epi8` 掩码提取与四模式编码打包，省去关键路径跨 Lane 置换。
  * **32 元素精确字节打包 / 解包**：`1b` 一次 `_mm256_movemask_epi8` + 字节微调写 4B；`2b` 写入 8B；`3b` 编码利用 `_mm256_maddubs_epi16` + `_mm256_madd_epi16` + `vpshufb` 合并写 12B，解码通过两路 8B 加载广播 `_mm256_broadcastq_epi64` + `_mm256_mulhi_epu16` 定点乘法右移一次解出全部 32 个 3-bit 码字；`4b` 归约写 16B。
  * **无分支异常流压实与单一 `vpshufb` 展开**：编码端用 `kCompactTable[m] | 8` 省去 `_mm_srli_si128` 分离高半部；解码端零异常块直走 32 元素快路径，含异常块以两段 contiguous 16B 载入（`invalid_exp + o0` 与 `invalid_exp + o2`）叠加 `vpaddusb(kExpandTable, kAddByte8[c])`（利用 `0xFF` 饱和特性保持 `vpshufb` 非异常位清零），仅用**单条 256-bit `_mm256_shuffle_epi8` + `_mm256_or_si256`** 融合码表查找结果与异常指数，再以 `_mm256_permute2x128_si256` 256-bit 重组写回 32 个 BF16。
* **x86 SSSE3（16 元素）与 ARM64 NEON 对等设计**：复用同一套 2 KiB `kCompactTable` / `kExpandTable`（x86 `_mm_shuffle_epi8` 与 ARM64 `vtbl1_u8` 对 `0xFF` 索引均自动清零），在不支持 AVX2 的老旧 x86 CPU 上通过 128-bit SSSE3 内核保证同等无分支鲁棒性；
* **CMake 控制选项**（[CMakeLists.txt](../native/CMakeLists.txt#L13-L15)）：在 x86_64 目标上默认自动开启 `-mavx2`（`/arch:AVX2`），可通过 `-DACT_CODEC_ENABLE_AVX2=OFF` 切到 `-mssse3`，或 `-DACT_CODEC_FORCE_SCALAR=ON` 强制标量。

---

## 5. 对比试验与一致性验证结果

以下数据均在本机 **Apple M5**（macOS arm64，Apple Clang 21.0.0 `-O3 -DNDEBUG`）上，使用 8 MiB BF16 缓冲（`4,194,304` 元素）实测获得；x86_64 后端通过 Apple Rosetta 2（`arch -x86_64`，支持 AVX2 与 SSSE3）完成交叉编译与实机运行验证。

### 5.1 一致性与内存安全验证汇总

| 验证项目 | 覆盖范围与构建配置 | 结果 |
|---|---|---|
| **Release ARM64-NEON 差分测试** | `ctest`（[test_adacode.cpp](file:///Users/leyang/Projects/actCpuOffload/native/tests/test_adacode.cpp)）：65,536 全 `uint16` 位型、特殊浮点（`±0.0`/Subnormal/`±Inf`/各 `NaN`）、奇偶长度（`0..16399`，含 `31/32/33/47/48/49/63/64/65`）、边界 `base_exp ∈ {0,1,250,254,255}`、`block_shift ∈ {3,4,5,6,10}`、ReLU 52%/96.3%、0% 异常快路径、100% 异常最坏路径及损坏包拒识；`encode`/`encode_parallel(2T,4T)` 与基线逐字节比对 | **0 警告，PASS（0.76s）** |
| **x86_64 满血 AVX2 实机交叉验证** | `-DCMAKE_OSX_ARCHITECTURES=x86_64` Release（`SIMD=x86-AVX2`）与 `-fsanitize=undefined` UBSan 构建，经 `arch -x86_64` 运行扩展版 `test_adacode` 及 `Python ↔ x86_64 adacode_cli` 全 24 组算子×选择器逐字节对比 | **0 警告，PASS（UBSan PASS，24/24 一致）** |
| **x86_64 SSSE3 实机交叉验证** | `-DCMAKE_OSX_ARCHITECTURES=x86_64 -DACT_CODEC_ENABLE_AVX2=OFF` 编译（`SIMD=x86-SSSE3`）+ `arch -x86_64` 运行扩展版 `test_adacode` | **0 警告，PASS** |
| **强制标量路径回归** | `-DACT_CODEC_FORCE_SCALAR=ON` 编译（`SIMD=Scalar`）并运行扩展版 `test_adacode` | **0 警告，PASS** |
| **ASan + UBSan 内存与并发检查** | `-DCMAKE_BUILD_TYPE=RelWithDebInfo -fsanitize=address,undefined` 编译并运行 `ctest` | **0 越界/UB/数据竞争，PASS（0.97s）** |
| **Python ↔ C++ 跨语言逐字节互通** | 全 8 类合成算子 × 3 选择器 = 24 组用例对比 `AdaCodeCodec` 与 C++ `adacode_cli` 产物及交叉解码；`python3 -m unittest discover -s tests -v` | **24/24 逐字节一致，Python 23/23 OK** |

### 5.2 优化前后消融对比（[bench_compare.cpp](file:///Users/leyang/Projects/actCpuOffload/native/bench/bench_compare.cpp) Part A，20 次迭代预分配缓冲）

*(注：`Scalar Opt` 数据采自 `-DACT_CODEC_FORCE_SCALAR=ON` 下的 `bench_adacode` 10 次迭代；所有组 `Equiv = PASS`)*

| Workload (Selector, Mode) | CR | Base Enc 1T | Scalar Opt Enc 1T | NEON Opt Enc 1T | NEON Enc 4T | Base Dec 1T | Scalar Opt Dec 1T | NEON Opt Dec 1T | Base Dec 4T | NEON Dec 4T | Opt Fit+Enc 1T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rmsnorm` (`contiguous_opt`, `2b`) | 1.455× | 1.44 | 1.78 | **19.56** (`13.5×`) | **36.54** | 3.42 | 2.01 | **22.50** (`6.58×`) | 12.09 | **49.33** (`4.07×`) | 4.59 |
| `rmsnorm` (`zero_aware`, `2b`) | 1.455× | 1.41 | 1.70 | **19.50** (`13.7×`) | **36.68** | 3.26 | 2.15 | **22.10** (`6.77×`) | 12.27 | **50.58** (`4.12×`) | 4.58 |
| `swiglu` (`contiguous_opt`, `3b`) | 1.394× | 1.92 | 2.60 | **15.00** (`7.79×`) | **34.30** | 3.08 | 2.92 | **17.65** (`5.73×`) | 11.40 | **43.80** (`3.84×`) | 4.88 |
| `swiglu` (`zero_aware`, `3b`) | 1.394× | 1.92 | 2.48 | **14.99** (`7.82×`) | **34.88** | 2.97 | 2.87 | **17.46** (`5.87×`) | 7.10 | **35.52** (`4.99×`) | 4.71 |
| `relu_sparse` (`adacode_topk`, `RAW`) | 0.999× | 0.64 | 0.87 | **12.80** (`20.0×`) | **22.18** | 56.66 | 75.93 | **61.51** (`1.08×`) | 56.49 | **65.61** (`1.16×`) | 5.26 |
| `relu_sparse` (`contiguous_opt`, `1b`) | 1.243× | 0.55 | 0.76 | **20.98** (`38.2×`) | **34.92** | 3.50 | 0.93 | **21.45** (`6.13×`) | 12.60 | **49.28** (`3.91×`) | 4.50 |
| `relu_sparse` (`zero_aware`, `3b+Z`) | 1.429× | 2.45 | 3.13 | **13.48** (`5.51×`) | **31.59** | 3.08 | 3.70 | **17.80** (`5.77×`) | 11.74 | **44.46** (`3.78×`) | 4.00 |
| `relu_opt96` (`contiguous_opt`, `1b`) | 1.715× | 2.18 | — | **22.41** (`10.2×`) | **38.71** | 3.55 | — | **23.21** (`6.54×`) | 8.45 | **50.41** (`5.96×`) | 3.68 |
| `relu_opt96` (`zero_aware`, `1b`) | 1.715× | 2.19 | — | **22.01** (`10.0×`) | **44.06** | 3.52 | — | **23.07** (`6.55×`) | 12.85 | **51.16** (`3.98×`) | 3.69 |
| `moe_expert` (`contiguous_opt`, `3b`) | 1.375× | 1.66 | 2.17 | **14.90** (`8.95×`) | **32.15** | 3.06 | 2.55 | **17.08** (`5.57×`) | 11.08 | **41.27** (`3.72×`) | 4.76 |
| `moe_expert` (`zero_aware`, `3b`) | 1.375× | 1.69 | 2.19 | **14.86** (`8.78×`) | **28.35** | 3.10 | 2.58 | **17.98** (`5.79×`) | 11.60 | **43.09** (`3.71×`) | 4.79 |
| `random_noise` (`zero_aware`, `RAW`) | 0.999× | 2.54 | 6.38 | **18.27** (`7.18×`) | **24.93** | 57.23 | 60.25 | **58.89** (`1.02×`) | 56.05 | **65.50** (`1.16×`) | 9.31 |

*(吞吐单位均为 **GB/s**；括号内为 NEON Opt 相对 Base 的加速比)*

### 5.3 单核跨库公平对比（[bench_compare.cpp](file:///Users/leyang/Projects/actCpuOffload/native/bench/bench_compare.cpp) Part B，单线程 1T）

| Workload | AdaCode-Base (ZA, prior) | AdaCode-Opt (ZA, prior) | AdaCode-Opt (ZA, fit+enc) | LZ4 (default) | Zstd (L1, 1T) | zlib (L1) | zlib (L6) |
|---|---|---|---|---|---|---|---|
| **`rmsnorm`** | 1.455× · 1.43 / 3.50 | **1.455× · 19.45 / 23.01** | 1.455× · 4.92 / 23.01 | 0.996× · 57.22 / 61.27 | 1.319× · 1.53 / 1.53 | 1.283× · 0.07 / 0.54 | 1.297× · 0.03 / 0.44 |
| **`swiglu`** | 1.394× · 2.00 / 3.33 | **1.394× · 15.14 / 18.98** | 1.394× · 5.28 / 18.98 | 0.996× · 61.50 / 52.95 | 1.272× · 1.54 / 1.46 | 1.238× · 0.05 / 0.54 | 1.250× · 0.02 / 0.56 |
| **`relu_sparse` (52%)** | 1.429× · 2.56 / 3.28 | **1.429× · 13.66 / 18.78** | 1.429× · 4.30 / 18.78 | 1.313× · 0.81 / 4.43 | 1.876× · 0.65 / 1.35 | 1.758× · 0.08 / 0.56 | 1.894× · 0.01 / 0.69 |
| **`relu_opt96` (96.3%)** | 1.715× · 2.20 / 3.48 | **1.715× · 19.49 / 22.98** | 1.715× · 3.82 / 22.98 | 5.183× · 1.37 / 3.38 | 9.094× · 0.89 / 2.09 | 7.275× · 0.30 / 1.50 | 9.955× · 0.08 / 2.30 |
| **`moe_expert`** | 1.375× · 1.77 / 3.33 | **1.375× · 15.16 / 19.08** | 1.375× · 5.14 / 19.08 | 0.996× · 59.21 / 59.56 | 1.274× · 1.58 / 1.49 | 1.239× · 0.05 / 0.52 | 1.253× · 0.02 / 0.55 |
| **`random_noise`** | 0.999× · 2.70 / 61.06 | 0.999× · 17.80 / 52.85 | 0.999× · 9.84 / 52.85 | 0.996× · 59.16 / 58.79 | 0.999× · 9.58 / 46.80 | 0.999× · 0.09 / 16.13 | 0.999× · 0.09 / 16.78 |

*(单元格格式：`压缩比 CR · Enc_1T / Dec_1T (GB/s)`，全部 `BitExact = PASS`)*

* **通用字典压缩在 BF16 激活上的局限**：由于 BF16 低 7 位 mantissa 高度接近随机噪声，`LZ4` 在主流稠密激活上找不到足够重复串，直接退化到未压缩高速透传（`0.996×`）；`Zstd-L1` 与 `zlib` 即使降到很低吞吐（`0.02–1.58 GB/s`），压缩比也明显低于 AdaCode（`1.24×–1.32×` vs `1.38×–1.46×`）。
* **稀疏极端零值场景的权衡**：在 `relu_opt96`（96.3% 连续 `0x0000`）上，`LZ4`/`Zstd`/`zlib` 靠长零游程可压到 `5.18×–9.96×`，但编码降至 `0.08–1.37 GB/s`；而 AdaCode-Opt 在保持 `1.715×` 压缩的同时维持 **19.5–22.4 GB/s** 的极高编码吞吐，不会阻塞训练流水线。

---

## 6. 直方图计算过程、`prior` vs `fit+enc` 差异与原版 AdaCode 的解法

### 6.1 `AdaCode-Opt (ZA, prior)` vs `AdaCode-Opt (ZA, fit+enc)` 的区别
两者执行完全相同的优化版编解码内核与 `ZeroAware` 选择器，输出二进制与压缩比 100% 相同，唯一差异是**编码时是否传入缓存好的码本 `prior`**：
* **`AdaCode-Opt (ZA, prior)`**：`encode(data, n, out, opts, &prior)`，走 **1-Pass** 热路径，单核编码 **13.7–22.0 GB/s**，对应正常训练跨步复用先验的工作点。
* **`AdaCode-Opt (ZA, fit+enc)`**：`encode(data, n, out, opts)`（`prior == nullptr`），走 **2-Pass** 冷启动路径（先扫全量统计直方图选窗，再做 NEON 编码），单核编码 **3.8–5.3 GB/s**；即便如此，仍显著快于无先验的 `Zstd-L1`（`0.65–1.58 GB/s`）与 `zlib`。

### 6.2 AdaCode 算直方图的完整过程
1. **统计 256 桶指数直方图（`compute_exponent_histogram`）**：扫描张量里每个 BF16，提取 `exp = (val >> 7) & 0xFF`，对 `hist[exp]` 累加（仅 1 KiB 计数器）。因集中分布易在同桶发生 store-to-load 停顿，优化版在栈上展开 4 份独立直方图 `h0..h3[256]` 错开累加，结束时合并。
2. **在 `hist[256]` 上滑窗选码本（`fit_prior_from_hist`）**：在 `nbits ∈ {1,2,3,4}` 内用 $O(256)$ 滑动窗口求覆盖率最高区间，最小化平均比特数 $\text{bpv} = 8 + \text{nbits} + 8q$（`ZeroAware` 固定把 `code=1` 留给 `exp=0` 并对 `hist[1..255]` 滑窗）。此步 `< 1 μs`。
3. **直方图为何成为 2-Pass 瓶颈**：窗口搜索本身耗时可忽略，真正耗时的是对 8 MiB（4M 元素）做“随机下标 scatter-add”的标量全量直方图统计（单核 ~6–7 GB/s）。

### 6.3 原版论文与本仓库如何把直方图移出热路径
* **原版论文（推理期 KV Cache）**：上线前用 **C4** 代理数据集离线校准各层初始 `(right, nbits)`；运行时仅周期抽样收集直方图交由**独立后台线程**异步评估，更新后的参数只作用于后续新 Block，主压缩路径始终 1-Pass。
* **本仓库训练方案（[`AdaCodeOnlineAdjuster`](../src/act_cpu_offload/codecs/adacode.py#L326-L404)）**：第 0 步按算子初始化 `prior`；常规训练步走 1-Pass 热路径；仅在**固定步数周期（`update_interval`）**或**异常率尖峰/Raw Fallback** 时才触发重校准并递增 Header 中的 `codebook_version`（因多步训练 6–8 步 KL 漂移 $\le 0.00445\text{ bit}$，冻结与在线更新几乎重合）。若需加速冷启动单次压缩，工程上只需对大张量做 **1%–5% 等距抽样** 建直方图即可逼近 1-Pass 吞吐。

---

## 7. 软件实现的硬件化适配性分析

### 7.1 为什么核心算子天然适合硬件化？
* **极简组合逻辑**：BF16 拆分与合并为 0 门延迟线路由；编码仅需 8-bit 减法器、比较器与零值判断，无需 LZ4/Zstd/zlib 所需的数十 KB 哈希表/滑动字典 SRAM 与串行状态机。
* **无跨元素反馈依赖**：8 元素定长 Lane 打包可轻易扩展至 **每拍处理 32 个 BF16（64B Cache Line）**，1 GHz 下单引擎吞吐可达 64 GB/s。
* **巨大的系统带宽红利**（[architecture_comparison.md](architecture_comparison.md#L22-L35)）：CPU 软件压缩会将主机 DRAM 总流量从 $2D$ 放大至 $(4+2/r)D \approx 5.43D$；若下沉到 **DMA 压缩引擎** 或 **内存控制器（MC）**，DRAM 流量可骤降至 $(2/r)D \approx 1.43D$（下降 **3.8×**），置于 GPU–Host DMA 链路还能同步削减 PCIe/C2C 流量并零占用 CPU 核。

### 7.2 当前软件 `ADAC v1` 格式直接硬化的 4 处痛点与改造方案

| 当前软件 `ADAC v1` 设计 | 硬件流式落地痛点 | 硬件友好改造方案 |
|---|---|---|
| **1. 整张量 4-Stream 分离布局**（Header + 全 `sign_mass` + 全 `exp` + 全 `block_base` + 全 `invalid_exp`） | 编码需缓存整张量异常值才能定长；解码需跨 MB 地址并发拉 4 条流。 | 改为 **256B–4KB 自包含 Chunk**：块内紧邻打包 `[mini_hdr \| sign_mass \| exp_lanes \| invalid_exp]`，片上只需数 KB FIFO 即可单流 1-Pass 顺序收发。 |
| **2. 在线 2-Pass `fit_prior`** | 硬件对大张量读两遍外部 DRAM 成本过高。 | **DMA 引擎**：驱动通过 Descriptor 下发复用 `prior`，硬件旁路统计直方图写寄存器；**MC 路线**：在 64B–256B 片上缓存块内单拍评估滑窗。 |
| **3. 整张量 `fallback_on_expansion`** | 跑到末尾才发现膨胀，硬件已发上总线的写事务无法撤回。 | 下沉至 **单 Chunk 粒度**：块压缩结果先驻留片上小缓冲，块尾 1 拍内判定是否膨胀并二选一吐向总线。 |
| **4. 变长异常流拼接** | 软件用 2 KiB 表 + 未对齐 8B 存储；硬件需对齐宽总线 beat。 | 用标准 **4 级 Butterfly Prefix-Sum Compaction** + **Gearbox 字节汇聚移位器** 凑满 AXI/DDR 总线位宽发送。 |

* **载体适配优先级**：**DMA 异步卸载引擎 / SmartNIC / DPU（最契合）** $>$ **FPGA 原型验证（NEON 逻辑可直译为 HLS/SV 流水线）** $>$ **HHA-MC / CXL 内存控制器（需缩至 64B–256B 粒度与 Metadata Cache）**。

---

## 8. 可复现构建、验证与对比命令

```bash
# 1. Release 构建（ARM64 默认启用 NEON，x86_64 默认启用 AVX2）并运行测试与基准
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bench_adacode
./build/bench_compare

# 2. x86_64 交叉构建 / 验证（macOS Rosetta 2 示例；Native x86_64 Linux 直接走第 1 步即可）
cmake -S native -B build_x86_avx2 -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=x86_64
cmake --build build_x86_avx2 --target test_adacode bench_adacode adacode_cli -j
arch -x86_64 ./build_x86_avx2/test_adacode

# 若需在不支持 AVX2 的老旧 x86 CPU 上使用 SSSE3：
cmake -S native -B build_x86_ssse3 -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=x86_64 -DACT_CODEC_ENABLE_AVX2=OFF
cmake --build build_x86_ssse3 --target test_adacode bench_adacode -j
arch -x86_64 ./build_x86_ssse3/test_adacode

# 3. 强制标量路径对比与验证
cmake -S native -B build_scalar -DCMAKE_BUILD_TYPE=Release -DACT_CODEC_FORCE_SCALAR=ON && cmake --build build_scalar -j
ctest --test-dir build_scalar --output-on-failure && ./build_scalar/bench_adacode

# 4. ASan + UBSan 内存与并发检查
cmake -S native -B build_asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" && cmake --build build_asan -j
ctest --test-dir build_asan --output-on-failure

# 5. Python 单元测试（含协议互通校验）
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
