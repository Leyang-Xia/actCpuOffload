# actCpuOffload

面向大模型训练 **Activation Offload** 的 **CPU 侧高吞吐无损压缩与生命周期感知内存管理**研究仓库（覆盖 WP0–WP5 全链路分析、算法原型、内存池建模、离散事件调度模拟与 C++17 原生基准）。

> **Priority #1 研究与验证入口：AdaCode**
> 本仓库将 **AdaCode**（*EMNLP 2026: AdaCode: Adaptive Lossless Compression for BFloat16 KV Cache*, [`lichangshiwhu/Adacode`](https://github.com/lichangshiwhu/Adacode)）作为第一个重点剖析、复现和验证的基准算法，深入检验其固定短码、8-element byte-aligned lane packing、并行 `block_base` 前缀和、在线参数调整器及其官方 `Top-K` 区间选择在训练 Activation 分布下的表现与改进空间。

---

## 核心研究问题

1. **Activation 能否被有效无损压缩？**（BF16 指数信息熵 $H(E)$、算子分布差异、历史码本稳定性 $D_{\text{KL}}(Q\|P)$）
2. **能否在 CPU 上高速完成无损编解码？**（AdaCode / Contiguous Short Code / Huffman / BitPlane 的压缩率、SIMD 与多核并行吞吐、Raw Fallback）
3. **压缩后能否真正降低服务器 DRAM 需求与系统代价？**（DRAM 流量放大 $(4 + 2/r)D$、变长 Arena / LIFO 内存池、$Q_{0.99}$ 预分配、生命周期与 Backward Deadline 感知调度）

## CUDA + GPU AdaCode Offload 实验（同步与异步预取）

`scripts/run_cuda_adacode_offload.py` 支持五组对照：`resident` 把 saved tensor 留在 GPU，`raw` / `async_raw` 卸载成锁页副本，`adacode` / `async_adacode` 在 D2H 之后用 C++ AdaCode v1 编码与反向预取解码。toy Transformer 不依赖 Transformers；同一条 hook 还会回放合成算子激活，检查 bit-exact。

```bash
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build -j --target act_codec_shared test_adacode
# 需要安装带 CUDA 的 PyTorch，并在有 NVIDIA GPU 的环境执行
PYTHONPATH=src python3 scripts/run_cuda_adacode_offload.py \
  --mode all \
  --steps 5 --warmup 2 --batch-size 4 --seq-len 256 \
  --hidden-size 768 --layers 6 \
  --prefetch-depth 2 --bf16-fallback auto \
  --output results/async_adacode_colab_t4.json \
  --html docs/async_adacode_colab_t4.html
```

JSON 和 HTML 把四类数分开：GPU `max_memory_allocated`、未压缩 D2H/H2D 流量、ADAC header、主机驻留峰值（锁页与压缩块），并在异步模式下额外统计预取命中率、`deadline_wait_s`、排队等待与编码旁路数量。

- 同步三模式本地 RTX 5070 Ti 归档页面：[docs/cuda_adacode_offload.html](docs/cuda_adacode_offload.html)
- 异步五模式与大激活实测报告（Colab T4 & 9800X3D + RTX 5070 Ti）：[docs/async_adacode_experiment_report.md](docs/async_adacode_experiment_report.md)（T4 页面：[docs/async_adacode_colab_t4.html](docs/async_adacode_colab_t4.html)，5070 Ti S0 页面：[docs/async_adacode_5070ti_s0.html](docs/async_adacode_5070ti_s0.html)，5070 Ti S2 大激活页面：[docs/async_adacode_5070ti_s2.html](docs/async_adacode_5070ti_s2.html)，Colab 复现指南：[docs/async_adacode_colab.md](docs/async_adacode_colab.md)，Notebook：[notebooks/async_adacode_colab_t4.ipynb](notebooks/async_adacode_colab_t4.ipynb)）
- **Phase 0（C++17 HostStore + 2-Stage 异步预取 + 去重）与 Phase 1（1F1B `ChunkCodecSession`）Colab T4 实测报告**：[docs/phase0_phase1_colab_t4_report.md](docs/phase0_phase1_colab_t4_report.md)（T4 交互报告：[docs/phase0_colab_t4_cuda_offload.html](docs/phase0_colab_t4_cuda_offload.html)，Colab Notebook：[notebooks/phase0_adacode_colab.ipynb](notebooks/phase0_adacode_colab.ipynb)）

---

## 仓库结构（对应 WP0–WP5）

```text
actCpuOffload/
├── docs/
│   ├── activation_adacode_experiment_report.md  # 4 架构 GPU 真机训练卸载与 AdaCode 综合实验报告
│   ├── async_adacode_experiment_report.md       # Colab T4 异步 AdaCode 预取五模式实测报告与根因剖析
│   ├── phase0_phase1_colab_t4_report.md         # Phase 0 C++17 HostStore + Phase 1 1F1B Colab T4 实测报告
│   ├── megatron_adacode_integration_design.md   # Megatron-Core 细粒度卸载 + AdaCode 融合设计与 Phase 0-3 路线图
│   ├── async_adacode_colab.md                   # Colab T4 复现手册（配套 notebooks/async_adacode_colab_t4.ipynb）
│   ├── adacode_cpp_optimization_report.md       # C++17 AdaCode 优化、LZ4/Zstd/zlib 对比与硬件化分析
│   ├── adacode_analysis.md         # [Priority #1] AdaCode 机制拆解、算法缺口与 CPU 适配分析
│   ├── research_plan.md            # WP0–WP5 研究主线、量化目标与 P0/P1/P2 审查清单
│   ├── architecture_comparison.md  # WP0: GPU/DMA/CPU/MC 四路径对比、带宽放大与服务器 TCO 模型
│   ├── trace_schema.md             # WP1: Activation 统计与生命周期 Trace JSONL 规范及采集方法
│   └── literature_notes.md         # AdaCode / SplitZip / ZipNN / LCT / PlaneZip / IBP 批判性笔记
├── configs/
│   ├── platforms/h100_8gpu_host.json
│   └── experiments/
│       ├── adacode_verify.json     # AdaCode 消融与在线调整实验配置
│       ├── wp0_feasibility.json
│       └── wp4_1f1b_sim.json
├── src/act_cpu_offload/
│   ├── analysis/                   # WP0 & WP1: BF16 位级工具、熵/KL/位平面、短码模型、系统容量与带宽模型
│   ├── traces/                     # WP1: JSONL Trace Schema、合成算子/1F1B 生成器、PyTorch saved_tensors_hooks
│   ├── codecs/                     # WP2: AdaCode (ADAC v1 + OnlineAdjuster)、ExpHuffman、BitPlane、Raw
│   ├── memory/                     # WP3: FixedPool / IndependentPool / SharedArena / LifoStack + Q0.99 预测器
│   ├── simulator/                  # WP4/WP5: 离散事件调度器 (FIFO / Decode-Prio / Score+Deadline-Aware)
│   └── cli.py                      # 统一命令行入口 `python3 -m act_cpu_offload`
├── scripts/
│   ├── run_adacode_verify.py       # [Step 1] AdaCode 优先验证脚本（位精确性、选择器消融、漂移自适应）
│   ├── run_wp0_feasibility.py      # WP0: 服务器内存收益、DRAM 流量放大与 8 卡吞吐可行性
│   ├── run_wp1_trace_analysis.py   # WP1: 算子级指数熵、Range-7、历史码本 KL 损失与生命周期统计
│   ├── run_wp2_codec_eval.py       # WP2: AdaCode vs ExpHuffman vs BitPlane vs Raw 对比评估
│   └── run_wp4_simulation.py       # WP4/WP5: LIFO 与 1F1B 下各调度/内存池策略的 Pareto 前沿对比
├── native/                         # C++17 原生 AdaCode 编解码器（与 Python 共享 ADAC v1 二进制格式）
│   ├── include/act_codec/adacode.hpp
│   ├── src/adacode.cpp             # 宏分发 ARM64-NEON / x86-AVX2 / x86-SSSE3 / Scalar，支持持久化线程池 encode_parallel & decode_parallel
│   ├── tests/test_adacode.cpp      # 覆盖 65536 uint16、特殊浮点、边界 prior、损坏包与基线逐字节等价校验
│   └── bench/
│       ├── adacode_baseline.hpp    # 原始 C++17 标量基线（用于差分测试与吞吐消融对比）
│       ├── bench_adacode.cpp       # 单线程/多线程 GB/s 吞吐微基准 + 选择器消融
│       └── bench_compare.cpp       # Baseline vs Optimized 消融与单核对比 LZ4 / Zstd / zlib
├── tests/                          # Python 零依赖单元测试（stdlib unittest）
├── data/                           # Trace 存放目录（data/raw/ 已 gitignore）
└── results/                        # 实验输出目录
```

---

## 快速开始（纯 Python 3.11+ 标准库即可运行）

核心模块与单元测试**不强制依赖任何第三方 Python 包**，可直接运行：

### 1. [Priority #1] 运行 AdaCode 优先验证

```bash
# Python 算法与在线调整器验证（位精确性、adacode_topk vs contiguous_opt vs zero_aware、10-step 漂移）
python3 scripts/run_adacode_verify.py

# 构建并运行 C++17 原生 AdaCode 测试、多线程基准及跨库对比（LZ4 / Zstd / zlib）
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/bench_adacode
./build/bench_compare
```

### 2. 运行全部单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 3. 运行 WP0–WP5 全链路脚本或 CLI

```bash
python3 scripts/run_wp0_feasibility.py
python3 scripts/run_wp1_trace_analysis.py
python3 scripts/run_wp2_codec_eval.py
python3 scripts/run_wp4_simulation.py

# 或通过模块 CLI：
PYTHONPATH=src python3 -m act_cpu_offload --help
```

### 4. 可选依赖安装（用于真实 PyTorch Trace 采集或画图）

```bash
uv sync --extra trace --extra scientific
```
