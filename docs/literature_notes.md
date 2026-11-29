# 批判性文献调研笔记

## 1. AdaCode (EMNLP 2026, `lichangshiwhu/Adacode`) — **[Priority #1]**
- **定位**：BFloat16 KV Cache 推理无损压缩（在仓库中对应 `float11`）。
- **核心机制**：`code=0` 作为异常值哨兵，`(left, right]` 连续指数映射至 `1..2^nbits-1`，8 元素字节对齐 Lane Packing，`tile_invalid_base` 前缀和支撑并行解码，离线 C4 校准 + 后台在线调整。
- **需注意的细节与迁移缺口**：
  1. `analysis_best_bits` 用非连续 Top-$K$ 选参数、`max(topk)` 定右边界，与运行时连续窗口存在不一致性，在多峰训练激活上可能次优；
  2. 原实现为 GPU Triton Kernel，面向推理 KV Append，未处理不可压缩张量的 Raw Fallback 与训练双向流水的 Decode Deadline 调度。

## 2. SplitZip
- **定位**：Prefill-Decode 分离式 LLM 推理服务中的 KV Cache 网络传输加速。
- **核心机制**：离线校准 Top-16 指数码本映射为 4-bit 短码，异常指数进入稀疏逃逸流，GPU 高吞吐编解码。
- **对比**：SplitZip 偏重静态 Top-16 查表 + GPU 解码；AdaCode 更强调连续偏移减法与在线自适应调整。

## 3. LCT (Lossless Compression for Training)
- **核心贡献**：不仅包含中心平移与有限变长指数编码，还完整实现了**动态变长压缩张量分配/释放、Shared OverflowBuffer 与 PyTorch Autograd 集成**，在 NanoGPT 上报告峰值显存降低 24.6%、训练时间增加 7.2%。
- **启示**：如果只是将“共享码本 + 变长内存池”从 GPU 照搬到 CPU，创新性不足；CPU 侧研究必须突出 **NUMA 感知、DRAM 带宽受限调度、DMA Staging 与 Backward Deadline**。

## 4. PlaneZip
- **核心机制**：128-byte 块级 Bit-Plane 重组，在全零、Delta Bit-Plane、标准 Bit-Plane 与 Zero-Masked Bit-Plane 间自适应切换。
- **文献核查注意**：
  1. 原文部分实验基于小 Batch Size CPU 训练迭代与精度转换得到的 BF16；
  2. 系统级加速多基于 Trace-driven Simulation；
  3. GPT-2 报告 1.97× 压缩率中包含大量高压缩的 Attention 概率/Dropout/Mask 张量，排除后剩余激活约 **1.46×**。在现代 FlashAttention 训练中不能直接套用 1.71× 几何平均值作为预期。

## 5. ZipNN / NeuralZip / ZipCCL
- 作为无损浮点压缩的熵编码（Huffman / ANS）基线，具有最高理论压缩率逼近度，但在 CPU 上需警惕变长位流串行解码与在线码本构建开销。

## 6. 现有训练框架支持
- **Megatron Core**：支持 Submodule 粒度 Offload 决策与异步 D2H/H2D；
- **TorchTitan**：支持计算图级 Prefetch 调度；
- **Transformer Engine**：支持 Activation Offload 与 Pinned Memory 缓冲管理。
