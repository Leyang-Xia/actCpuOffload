# 研究主线与工作包规划（WP0–WP5）

> 主线定义：**面向大模型训练 Activation Offload 的高吞吐无损压缩与生命周期感知内存管理技术**

## 一、初步定量研究目标（待真实平台 Trace 验证）

| 指标 | 初步目标 | 说明 |
|---|---|---|
| 数据正确性 | **100% Bit-exact** | 精确保留 `+0.0`、`-0.0`、Subnormal、`±Inf`、NaN Payload 与共享 Storage 语义 |
| Codec 压缩比 | **$\ge 1.45\times$** | 若 128 GB Activation + 4 GB Staging + 5% 池开销要达到 25% 峰值缩减，需约 $\ge 1.46\times$ |
| Activation 峰值 DRAM 缩减 | **$\ge 25\%$** | 以实际分配峰值（含 Arena 碎片、Overflow 与 Staging Buffer）衡量 |
| 端到端训练吞吐损失 | **$\le 2\%$** | 在控制 Decode Deadline Miss 与 DRAM 带宽竞争的前提下 |
| 压缩膨胀保护 | **强制 Raw Fallback** | 不可压缩或生命期过短张量直接保存 Raw，避免容量反增与 CPU 算力浪费 |

---

## 二、工作包分解（WP0–WP5）

- **WP0 — 场景价值与系统瓶颈建模**：对比 GPU SW / DMA HW / CPU SW / MC HW 四条路径；建立服务器内存收益模型、CPU DRAM 流量放大模型 $(4 + 2/r)D$ 与多卡 Codec 核心/带宽可行性预算。
- **WP1 — 真实 Activation 数据统计与生命周期 Trace**：优先通过 `saved_tensors_hooks` 与 Offload 模块捕获真正被卸载张量的 `H(E)`、Range-7、零值率、相邻相关性、历史码本 $D_{\text{KL}}(Q\|P)$ / $\Delta L$ 与生产/卸载/Prefetch/消费/释放时间戳。
- **WP2 — 高吞吐 CPU 无损 Codec（Priority #1：AdaCode）**：实现并对比 `Raw`、`AdaCode`（`adacode_topk` / `contiguous_opt` / `zero_aware` + `OnlineAdjuster` + C++17 多线程并行解码）、`ExpHuffman`（含历史码本与 Escape）和 `BitPlane/IBP`。
- **WP3 — 压缩感知变长内存管理**：按 `FixedTensorPool` → `IndependentCompressedPool` → `SharedArenaPool` → `LifoStackPool` 演进，结合 $Q_{0.99}$ 历史分位数预测预留空间与 Overflow 管理。
- **WP4 — 压缩感知异步调度**：结合 $\text{MemorySaved}_i = D_i - C_i$、$\text{Lifetime}_i$ 与 $\text{CodecCost}_i$ 计算优先级 $\text{Score}_i$，实行 **Decode 严格高于 Encode 的 EDF 优先级** 与动态 Raw Fallback。
- **WP5 — 端到端 Pareto 评估**：比较固定配置下的实际内存缩减/吞吐损失，以及固定内存容量下的更大 Batch / 更长序列 / 更少重计算净收益。

---

## 三、来自报告审阅的 P0 / P1 / P2 补充清单

- **P0**：真实训练 CPU 内存构成与成本、四条压缩路径论证、CPU 核数与 DRAM 带宽预算、现代 LLM 实测 Trace、与 LCT / PlaneZip / AdaCode 的精确差异论证。
- **P1**：理论压缩上限 $16 / (8 + H(E))$、历史码本 $D_{\text{KL}}(Q\|P)$ 与 $\Delta L$、$Q_{0.99}$ 分位数预分配与 Overflow、Deadline 与动态 Raw Fallback 调度、DIMM 通道带宽与服务器 TCO 分析。
- **P2**：统一线程/NUMA/Chunk/Cache 公平对比基准、特殊浮点值与 `codebook_version` 生命周期正确性。
