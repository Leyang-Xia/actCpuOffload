# actCpuOffload

面向大模型训练 **Activation Offload** 的 **Bit-Exact BF16 无损压缩（AdaCode）**、**C++17 零拷贝主机存储引擎** 与 **生命周期感知异步流水线（面向 Megatron-Core 1F1B/FGAO）** 研究与工程仓库。

> **硬性口径声明**：本仓库所有文档、报告、图表与汇总输出中的**压缩率**一律采用唯一口径 **$(1 - \text{压后大小} / \text{压前大小}) \times 100\%$**（无压缩为 `0.00%`，膨胀为负百分比；有效压缩率压后大小含元数据与回退原始字节）。严禁使用 `压前 / 压后` 倍率或“压缩比”表述，详见 [AGENTS.md](AGENTS.md)。

---

## 核心结果速览

| 维度 | 硬件与实验配置 | 关键实测指标 | 详情与归档 |
|---|---|---|---|
| **C++17 SIMD 编解码 & HostStore** | Ryzen 9800X3D (`x86-AVX2`, 8T, 48/192 MiB)<br>Apple M5 (`ARM64-NEON`, 48/192 MiB)<br>Colab Xeon (`x86-AVX2`, 2 vCPU) | 9800X3D (48 MiB)：`ZeroCopy_1P` **`62.88 GB/s`**、`Dec_1P` **`83.27 GB/s`**、`Store_Sync` **`40.97 GB/s`**（`+37.7%`）；192 MiB 8T `Store_Sync` **`25.87 GB/s`** / `ZeroCopy_NT` **`31.18 GB/s`**<br>Apple M5：`Dec_1P` 8T **`66.10 GB/s`**、`192 MiB` 4T 编码 **`36.60 GB/s`**<br>Colab T4：`Store_Sync` 非 NT 提速 **`+31%–33%`**（`5.39–5.88 GB/s`） | [phase0_phase1_evaluation.md](docs/reports/phase0_phase1_evaluation.md)<br>[cpp_simd_optimization_report.md](docs/reports/cpp_simd_optimization_report.md) |
| **大激活异步卸载（S2）** | RTX 5070 Ti + 9800X3D<br>`16L, B=16, S=1024, H=1536` (`6ebc4c0`, `steps=5`) | 步时从旧基线 **`9.744 s` → `0.972 s`**（默认）/ **`0.775 s`**（`--use-nt-stores`，**`12.6×`** 提速，快于同口径 `raw` `0.990 s` **`-21.7%`**）<br>GPU 显存 **`-75.6%–76.1%`**（`9330.6 → 2229.7–2277.2 MiB`）、Arena 提交 **`5553.0 MiB`**（`-24.7%`）、锁页 **`1490.1 MiB`**（vs `raw` `10546.3 MiB`）、压缩率 **`28.7%`** | [s2_5070ti_phase0_rerun.json](docs/benchmarks/s2_5070ti_phase0_rerun.json)<br>[s2_5070ti_phase0_rerun_nt.json](docs/benchmarks/s2_5070ti_phase0_rerun_nt.json)<br>[s2_5070ti_baseline.json](docs/benchmarks/s2_5070ti_baseline.json) |
| **突破 16 GB 显存悬崖（S3-A）** | RTX 5070 Ti WSL2（`16.50 GiB` 锁页上限）<br>`24L, B=8, S=1024, H=3072` | `resident` 溢出 WDDM（`16.41 GiB`, `4.56 s/step`），`raw` 锁页卡死 `>300 s`<br>`async_adacode` 拉回物理显存 **`10138.9 MiB`**（`-39.7%`），锁页仅 `raw` 的 `15.4%`、`loss_delta = 0.0` | [phase0_phase1_evaluation.md](docs/reports/phase0_phase1_evaluation.md) |
| **4 架构真机 BF16 训练** | RTX 5070 Ti 全参训练 `saved_tensors_hooks` | 物理存储去重后真实压缩率 **`24.4%–31.3%`**：`OPT-1.3B` **`31.3%`**、`Qwen3-1.7B` **`25.9%`**、`Granite-MoE-1B` **`25.8%`**、`Mamba-1.4B` **`24.4%`**，100% Bit-Exact | [activation_adacode_report.md](docs/reports/activation_adacode_report.md) |
| **Phase 1 1F1B & Megatron FGAO** | Colab T4 (`c1506d9`) &<br>RTX 5070 Ti (`6ebc4c0`, `P=4, M=8`) | 双平台 1F1B 跨步校准均命中 **`528/528 (100%)`**、`Arena` 降至 **`96.00 MiB`**，5070 Ti 紧死线触发三路准入 `(C:247, R:22, BP:259)`、`loss_delta = 0.0`<br>Megatron-Core `0.20.1` FGAO 冒烟：`836.6 → 576.4 MiB`，`loss_delta = 0.0` | [phase1_colab_t4_1f1b.json](docs/benchmarks/phase1_colab_t4_1f1b.json)<br>[phase1_wsl_5070ti_1f1b.json](docs/benchmarks/phase1_wsl_5070ti_1f1b.json)<br>[megatron_adacode_integration.md](docs/design/megatron_adacode_integration.md) |

---

## 文档导航

| 类别 | 文档 | 说明 |
|---|---|---|
| **架构与算法设计** | [docs/design/background_and_algorithm.md](docs/design/background_and_algorithm.md) | WP0–WP5 研究主线、CPU DRAM 流量模型 $(6-2p)D$、Trace 规范、AdaCode 算法拆解与文献对比 |
| **架构与算法设计** | [docs/design/megatron_adacode_integration.md](docs/design/megatron_adacode_integration.md) | Megatron-Core FGAO 融合设计、5 层瓶颈剖析、`async_raw` 退化归因及 Phase 0–2 落地路线图 |
| **综合实验报告** | [docs/reports/phase0_phase1_evaluation.md](docs/reports/phase0_phase1_evaluation.md) | Phase 0 C++17 主机引擎、跨硬件 5 模式、S2/S3-A 大激活、Phase 1 1F1B 与 Megatron 冒烟综合报告 |
| **综合实验报告** | [docs/reports/activation_adacode_report.md](docs/reports/activation_adacode_report.md) | 4 架构（Qwen3 / OPT / Granite-MoE / Mamba）真机 BF16 训练激活特征与压缩率分析（含 12 张 SVG） |
| **综合实验报告** | [docs/reports/cpp_simd_optimization_report.md](docs/reports/cpp_simd_optimization_report.md) | C++17 `ARM64-NEON` / `x86-AVX2` / `SSSE3` 优化历程、与 LZ4 / Zstd / zlib 公平对比及硬件化分析 |
| **实验原始归档** | [docs/benchmarks/](docs/benchmarks/) | Colab T4 与 RTX 5070 Ti 的 `bench_phase0` 文本、5 模式 JSON/HTML（[T4 页面](docs/benchmarks/phase0_colab_t4_cuda_offload.html) / [5070 Ti 页面](docs/benchmarks/phase0_wsl_5070ti_cuda_offload.html)）、S2 与 1F1B JSON |
| **昇腾迁移与架构** | [docs/ascend/migration_architecture.md](docs/ascend/migration_architecture.md) | Kunpeng ARM64 + 8× Ascend 910B MindSpeed MM SwapCore 迁移架构、六态机不变量与四文件改造蓝图 |
| **昇腾实验手册** | [docs/ascend/qwen3vl_8b_experiment_handbook.md](docs/ascend/qwen3vl_8b_experiment_handbook.md) | Qwen3-VL 8B Stage 0–4 全流程实操手册、A/B 控制变量矩阵、Go/No-Go 门禁与 7 条排障指南 |
| **昇腾 910B 实测报告** | [docs/ascend/ascend_910b_swapcore_experiment_report.md](docs/ascend/ascend_910b_swapcore_experiment_report.md) | Qwen3-VL-8B 真权重 4 卡 910B 实测报告（Stage 3 + Sync #2/#3：确定性四门禁全 PASS、`cap128` 甜点区宿主 `-24.59%` / 步时 `-10.9%` 及 Phase B 规划） |
| **内网协作协议** | [docs/ascend/deepseek_handoff_and_feedback_protocol.md](docs/ascend/deepseek_handoff_and_feedback_protocol.md) | 可直接复制发给内网 DeepSeek 的《任务指令与操作红线》、增量同步日志（`Sync #1–#4`）及反馈报告模板 |
| **昇腾试验套件** | [experiments/ascend_qwen3vl_swapcore/README.md](experiments/ascend_qwen3vl_swapcore/README.md) | 昇腾 Qwen3-VL 8B SwapCore 独立门禁脚本（`00`–`04`）与 4 份 A/B overlay 配置集 |

---

## 仓库结构

```text
actCpuOffload/
├── docs/
│   ├── ascend/
│   │   ├── migration_architecture.md                 # Kunpeng ARM64 + 910B MindSpeed MM SwapCore 迁移架构与蓝图
│   │   ├── qwen3vl_8b_experiment_handbook.md         # Qwen3-VL 8B Stage 0–4 实验手册、Go/No-Go 与排障指南
│   │   ├── ascend_910b_swapcore_experiment_report.md # 昇腾 910B Qwen3-VL-8B Stage 3 + Sync #2 实测实验报告
│   │   └── deepseek_handoff_and_feedback_protocol.md # 内网 DeepSeek 操作红线、增量同步日志与标准化反馈模板
│   ├── design/
│   │   ├── background_and_algorithm.md       # 研究主线、DRAM 模型、Trace 规范、AdaCode 拆解与文献笔记
│   │   └── megatron_adacode_integration.md   # Megatron-Core FGAO 融合设计、瓶颈定位与 Phase 0–2 路线图
│   ├── reports/
│   │   ├── phase0_phase1_evaluation.md       # Phase 0/1 跨平台实测与 S2/S3-A 大激活综合评测报告
│   │   ├── activation_adacode_report.md      # 4 架构 GPU 真机训练激活卸载与 AdaCode 综合报告
│   │   └── cpp_simd_optimization_report.md   # C++17 SIMD 优化、跨库对比与 DMA/MC 硬件化分析
│   ├── benchmarks/                           # 归档基准输出（T4/5070Ti Phase 0/1 JSON、HTML 与 bench_phase0）
│   └── assets/                               # 报告配套 SVG 图表（由 scripts/generate_adacode_report_assets.py 生成）
├── native/                                   # C++17 原生 AdaCode 编解码器与零拷贝 HostStore 运行时
│   ├── CMakeLists.txt
│   ├── include/act_codec/{adacode.hpp,runtime.hpp}
│   ├── src/{adacode.cpp,adacode_capi.cpp,runtime.cpp}
│   ├── bench/{adacode_baseline.hpp,adacode_cli.cpp,bench_adacode.cpp,bench_compare.cpp,bench_phase0.cpp}
│   └── tests/{test_adacode.cpp,test_runtime.cpp}
├── src/act_cpu_offload/                      # Python 包与 CLI (`python3 -m act_cpu_offload`)
│   ├── analysis/                             # WP0 & WP1: BF16 位级工具、熵/KL、短码与系统吞吐模型
│   ├── codecs/                               # WP2: AdaCode (ADAC v1)、ExpHuffman、BitPlane、Raw 及 C++ ctypes 桥接
│   ├── memory/                               # WP3: Fixed/Independent/SharedArena/LIFO 内存池与 Q0.99 预测器
│   ├── offload/                              # 设备抽象 (device_backend)、CUDA/NPU 卸载、PinnedStagingPool 与 FGAO 适配器
│   ├── ascend/                               # MindSpeed MM SwapCore 参考运行时 (layout / swap_codec / swap_core_sim)
│   ├── simulator/                            # WP4/WP5: LIFO / 1F1B 离散事件调度仿真器
│   ├── traces/                               # JSONL Trace Schema、合成分布与 saved_tensors_hooks 采集器
│   └── cli.py                                # 统一命令行入口（adacode / wp0 / wp1 / wp2 / wp4）
├── scripts/
│   ├── run_cuda_adacode_offload.py           # 5 模式（resident/raw/async_raw/adacode/async_adacode）CUDA 基准
│   ├── run_1f1b_offload_bench.py             # 单卡 1F1B 非 LIFO 流水线与三路准入基准
│   ├── run_megatron_fgao_seam_smoke.py       # 免 TE 的 Megatron-Core 0.20.1 FGAO 接缝冒烟测试
│   ├── run_training_activation_adacode.py    # 真实 HuggingFace 模型全参 BF16 训练激活剖析脚本
│   ├── render_cuda_adacode_report.py         # CUDA 卸载 JSON → 独立交互 HTML 渲染器
│   └── generate_adacode_report_assets.py     # 生成 docs/assets/*.svg 与 activation_adacode_report.md
├── experiments/
│   └── ascend_qwen3vl_swapcore/              # 昇腾 910B Qwen3-VL 8B SwapCore overlay 配置与 00–04 验证脚本
├── notebooks/
│   └── phase0_adacode_colab.ipynb            # Google Colab (T4/L4/A100) 一键编译、测试与 Phase 0/1 复现 Notebook
├── tests/                                    # stdlib unittest 单元测试与回归套件
├── configs/                                  # 平台与实验参数 JSON（adacode_verify / wp0 / wp4 / h100_8gpu_host / kunpeng_910b_8npu_host）
├── data/                                     # 轻量汇总 JSON（data/raw/ 已 gitignore）
└── results/                                  # 本地运行输出目录（已 gitignore，仅保留 .gitkeep）
```

---

## 快速开始

### 1. 构建并运行 C++17 原生测试与微基准

```bash
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build -j --target act_codec_shared test_adacode test_runtime bench_phase0 bench_adacode bench_compare
ctest --test-dir native/build --output-on-failure
./native/build/bench_phase0
```

### 2. 运行 Python 单元测试（核心模块仅依赖 Python 3.11+ 标准库）

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 3. 运行 AdaCode 验证与 WP0–WP5 命令行分析

```bash
PYTHONPATH=src python3 -m act_cpu_offload adacode
PYTHONPATH=src python3 -m act_cpu_offload wp0 --config configs/experiments/wp0_feasibility.json
PYTHONPATH=src python3 -m act_cpu_offload wp1
PYTHONPATH=src python3 -m act_cpu_offload wp2
PYTHONPATH=src python3 -m act_cpu_offload wp4 --config configs/experiments/wp4_1f1b_sim.json
```

### 4. 运行 CUDA 5 模式卸载、1F1B 流水线与 Megatron FGAO 冒烟（需要 NVIDIA GPU + CUDA PyTorch）

```bash
# 五模式 CUDA 卸载基准（resident / raw / async_raw / adacode / async_adacode）
PYTHONPATH=src python3 scripts/run_cuda_adacode_offload.py \
  --mode all --layers 12 --batch-size 8 --seq-len 256 --hidden-size 1024 \
  --warmup 1 --steps 3 --prefetch-depth 2 --staging-budget-mib 256 --bf16-fallback auto \
  --output results/phase0_cuda_offload.json --html results/phase0_cuda_offload.html

# Phase 1 方案 I：单卡 1F1B 非 LIFO 与紧死线三路准入基准
PYTHONPATH=src python3 scripts/run_1f1b_offload_bench.py \
  --mode all --stages 4 --microbatches 8 --layers-per-stage 2 \
  --batch-size 4 --seq-len 128 --hidden-size 512 --warmup 1 --steps 2 \
  --staging-budget-mib 128 --raw-quota-mib 8 --slack-ms 0.05 --bf16-fallback auto \
  --json-out results/phase1_1f1b_tight_slack.json

# Megatron-Core FGAO 免 TE 接缝冒烟（需已安装 megatron-core）
PYTHONPATH=src python3 scripts/run_megatron_fgao_seam_smoke.py
```

可选依赖（用于真实模型 Trace 采集或画图）：`uv sync --extra trace --extra scientific`。

---

## 昇腾 910B + 鲲鹏 ARM64 迁移与 MindSpeed MM SwapCore 试验

> **交付范围边界（Phase A）**：本分支提供 **Kunpeng ARM64-NEON 原生可移植层、NPU 设备抽象、可执行 SwapCore 参考运行时（`src/act_cpu_offload/ascend/`）、已对齐 `MindSpeed-MM@2b5ed54` 的四文件接线补丁与一键同步工具（`experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/`）、真实 Schema 对齐的 overlay 配置与内网交接手册**；本地 macOS 已跑通 4 套 MindSpeed-MM UT（`61 passed, 33 skipped, 0 failed`），**尚无昇腾 910B 真机训练实测数字**（`288 MiB/rank`、`2.25 GiB / 8 ranks` 等为设计容量估算，真机测试与 A/B 指标将在内网 Stage 1–4 完成）。

面向 **Kunpeng 920 (`ARM64-NEON`) + 8× Ascend 910B CANN (`torch_npu`) + MindSpeed MM FSDP2 (`NON_MEGATRON=true`)** 的激活无损压缩迁移路线已经落地在 `pyproject.toml`（已兼容 `Python >= 3.10`）、`native/CMakeLists.txt`（新增 `ACT_CODEC_ENABLE_MARCH_NATIVE`）、`src/act_cpu_offload/offload/device_backend.py`、`src/act_cpu_offload/ascend/` 与 [experiments/ascend_qwen3vl_swapcore/](experiments/ascend_qwen3vl_swapcore/README.md)。

- **架构与四文件改造蓝图**：[docs/ascend/migration_architecture.md](docs/ascend/migration_architecture.md)
- **Stage 0–4 全流程实验手册**：[docs/ascend/qwen3vl_8b_experiment_handbook.md](docs/ascend/qwen3vl_8b_experiment_handbook.md)
- **内网 DeepSeek 协作与反馈模板**：[docs/ascend/deepseek_handoff_and_feedback_protocol.md](docs/ascend/deepseek_handoff_and_feedback_protocol.md)
- **平台建模配置（设计参数，非真机实测）**：[configs/platforms/kunpeng_910b_8npu_host.json](configs/platforms/kunpeng_910b_8npu_host.json)

### 昇腾独立门禁与工具链速查

```bash
# 1. 容器内环境指纹探测（Stage 1）
bash experiments/ascend_qwen3vl_swapcore/scripts/00_preflight_env.sh --output-dir results/ascend_preflight

# 2. 原生 C++17 ARM64-NEON 编译与测试（支持 ACT_CODEC_LIB_PATH 显式指定 .so）
bash experiments/ascend_qwen3vl_swapcore/scripts/01_build_and_bench_native.sh \
  --output-dir results/ascend_native --march-native

# 3. 昇腾 NPU SwapCore 6 项边界门禁 + 36 层合成穿刺（设计容量估算截面：8 MiB/层 = 288 MiB/rank）
PYTHONPATH=src python3 experiments/ascend_qwen3vl_swapcore/scripts/03_run_npu_standalone_bench.py \
  --device npu --layers 36 --seq-len 1024 --hidden-size 4096 \
  --steps 3 --warmup 1 --storage-mode both --codec-threads 1 \
  --run-offload-modes --output results/npu_standalone_bench.json

# 4. MindSpeed MM AST 源码巡检 + 一键应用四文件接线补丁并跑通 4 套 UT
python3 experiments/ascend_qwen3vl_swapcore/scripts/02_inspect_mindspeed_mm.py \
  --repo-root /path/to/MindSpeed-MM --output results/mindspeed_mm_audit.json
python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
  --mindspeed-mm-root /path/to/MindSpeed-MM --apply --create-branch feat/swapcore-adacode-compression --run-tests

# 5. A/B 控制变量结果解析与 Phase B Go/No-Go 汇总
PYTHONPATH=src python3 experiments/ascend_qwen3vl_swapcore/scripts/04_parse_ab_results.py \
  --baseline results/baseline_ondemand --compressed results/adacode_ondemand \
  --output-md results/ab_summary.md --output-json results/ab_summary.json
```
