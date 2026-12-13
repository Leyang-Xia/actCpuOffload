# Phase 0 C++17 主机引擎 + Phase 1 1F1B 与大激活综合评测报告

> **核心结论速览**：
> 1. **C++17 Zero-Copy 内核与 HostStore 跨平台全面达标**：关闭多线程劣化项 `use_nt_stores` 默认开关并将 `SharedArenaPool` 默认分块收敛为 `16 MiB` + 采样冷预留后，9800X3D（`x86-AVX2` 8 核）48 MiB `ZeroCopy_1P` 达 **`66.54 GB/s`**、`Dec_1P` 达 **`86.07 GB/s`**（单核 `17.09–20.50 GB/s`）；Apple M5（`ARM64-NEON`）`192 MiB` 4T 编码达 **`36.60 GB/s`**、8T 解压 **`66.10 GB/s`**（48 MiB）；Colab T4（2 vCPU）`Store_Sync` 在关闭 NT 后提速 **`+31%–33%`**（`5.39–5.88 GB/s`）。
> 2. **S2 大激活（`16L, B=16, S=1024, H=1536`）端到端加速 `11.8×` 并守住锁页红线**：Phase 0 异步引擎将 S2 `async_adacode` 步时从早期的 **`9.744 s`** 压降至 **`0.827 s`**（反超同步 `raw` `0.924–0.945 s`），同时将 GPU 峰值显存压低 **`75.6%`**（`9330.6 → 2277.7 MiB`）、压缩比 **`1.403×`**、锁页驻留 **`1489.5 MiB`**（对比 `raw` `10546.3 MiB`）。在 S3-A `L=24` 16 GB 物理显存越界悬崖上，`raw --pin-memory` 因逼近 WSL2 `16.50 GiB` 上限挂死，唯有 `async_adacode` 将显存拉回物理显存内（`16802.2 → 10138.9 MiB`）且全程 `loss_delta == 0.0`。
> 3. **Colab T4 闭合 Phase 0 收口修复并实证 Phase 1 1F1B 三路准入**：在收口提交 `c1506d9` 上，T4 5 模式 `async_adacode` 编码耗时再降 **`34.4%`**、`arena_peak_committed_bytes` 暴降 **`41.1%`**（`448.00 → 264.00 MiB`）；Phase 1 `P=4, M=8` 1F1B 校准表实现 **`528 / 528`（`100%`）跨步命中**，并在紧死线探测（`slack=0.05 ms, raw_quota=8 MiB`）下真机实证 `(compress: 0, raw_pinned: 34, backpressure_compress: 494)` 三路分流，`loss_delta == 0.0`。
> 4. **Megatron-Core FGAO 免 TE 接缝冒烟跑通**：[`run_megatron_fgao_seam_smoke.py`](../../scripts/run_megatron_fgao_seam_smoke.py) 已脱离 TransformerEngine 源码编译直接驱动真实 `PipelineOffloadManager` / `ChunkOffloadHandler`（`resident 836.6 MiB → fgao 576.4 MiB`，`loss_delta == 0.0`）。

---

## 1. 测试版本口径、Phase 0 收口修复与正确性校验

### 1.1 软硬件环境与版本归属说明

为避免跨版本数字混淆，本文显式区分 **Phase 0 收口后（`c1506d9`）** 与 **收口前基线（`eb373bf` / `521198c`）** 的实测来源：

| 平台 | 代码版本 | GPU / 驱动 / PyTorch | 主机 CPU / 内存 / SIMD | 对应章节与归档 |
|---|---|---|---|---|
| **Google Colab `Tesla T4`** | **`c1506d9`（收口后）** | Tesla T4 (`15,360 MiB`, `580.82.07`), `PyTorch 2.14.1+cu130`, `bf16=native` | Intel Xeon 2.00 GHz, **2 vCPU**, `x86-AVX2` | §2.1, §3.1, §4.1 |
| **本地 Apple M5** | **`c1506d9`（收口后）** | 无 NVIDIA GPU（仅 CPU/Python 回归） | Apple M5, **10 核**, `ARM64-NEON` | §2.1 |
| **本地 WSL2 `RTX 5070 Ti`** | `eb373bf` / `521198c`（**收口前，待按 §5 复跑终验**） | RTX 5070 Ti (`16,303 MiB`, `620.73.02`), `PyTorch 2.11.0+cu128`, `bf16=native` | AMD Ryzen 7 9800X3D（WSL2 **8 逻辑核**）, `22.87 GiB` RAM（锁页上限 `16.50 GiB`）, `x86-AVX2` | §2.2, §3.1, §3.2, §4.2, §4.3 |

### 1.2 Phase 0 收口修复清单（相对 `eb373bf` / `5674fec`）

1. **默认关闭多线程劣化项 `use_nt_stores`**：`bench_phase0` 实测证实 `_mm256_stream_si256` 在 9800X3D 8T 下因 Write-Combining 缓冲争用导致编码慢 `41%`、解码慢 **`2.93×`**，在 2 vCPU T4 上亦降低吞吐。`HostStoreConfig`、`NativeHostStore`、`CudaAdaCodeOffload`、`AsyncCudaAdaCodeOffload` 与 `ChunkCodecSession` 默认均已改为 `use_nt_stores=False`（保留 `--use-nt-stores` 显式开关用于单线程冷写或 NUMA 实验）。
2. **优化 `SharedArenaPool` 物理内存提交膨胀**：`fit_prior_sampled` 返回采样估计异常比例 `out_sampled_exc_ratio` 为 `ExcRatioQuantilePredictor` 注入冷启动种子（消除首步 `n/3` 过度预留）；默认 chunk 从 `64 MiB` 降为 `16 MiB`，超过 `chunk_bytes/2` 的大张量按 `1 MiB` 粒度精确对齐，并在扩展前回收完全空闲旧 chunk（`evict_empty_chunks_locked`）；`bench_phase0` 补齐 `192 MiB` 点位。
3. **修复异步编码优先级反转与并发竞态**：
   - 将 [`async_cuda_adacode.py`](../../src/act_cpu_offload/offload/async_cuda_adacode.py) 提交编码的 `score` 从 `float(rec.index)` 改为 `float(-rec.index)`（匹配 C++ `sub_key = -score` 升序规则），确保老张量优先编码以匹配 FIFO `_encode_reaper_loop` 释放锁页；
   - 在 `AsyncCudaAdaCodeOffload` 与 [`chunk_session.py`](../../src/act_cpu_offload/offload/chunk_session.py) 中将 `encode_done.set()` 严格后移到 `_release_pinned_handle()` 与 `_stats_lock` 更新之后，消除 Stage 1 解码提前扣减计数导致负溢出的竞态。
4. **修复 `ChunkCodecSession` 跨步校准与统计归口**：
   - 将 `WarmupCalibrationTable` 的 `site_key` 从跨步单调递增 `_next_entry_id` 改为组内局部序号 **`group_ordinal`**（`(pp, vp, mb, layer, f"{mgrp}#{group_ordinal}")`），并新增 `calibration_hits` / `calibration_misses` 遥测；
   - 在 `reset_measurements()` 中同步重置 `DeadlineAdmitController` 与查找计数，并在 `close()` 清空 `host_store` 前快照统计指标；补全 [`run_cuda_adacode_offload.py`](../../scripts/run_cuda_adacode_offload.py) 与 [`run_1f1b_offload_bench.py`](../../scripts/run_1f1b_offload_bench.py) 的 JSON `config` 复现字段。

### 1.3 正确性与不变量校验汇总

- **Colab `Tesla T4`（`c1506d9`）**：`./native/build/test_adacode`（`x86-AVX2`，含与基线逐字节等价校验）与 `./native/build/test_runtime` 全过；`PYTHONPATH=src python3 -m unittest discover -s tests -v` **`64/64` 通过（`6.470 s`，0 跳过）**。
- **本地 Apple M5（`c1506d9`）**：`test_adacode`（`ARM64-NEON`）与 `test_runtime` 全过；`unittest` `64` 项中 `62` 项通过（2 项 CUDA 测试按设计跳过），加跑 300 轮高频并发竞态压测全过。
- **全实验不变量**：T4 与 5070 Ti 全部模式均满足 `packed_tensors == unpacked_tensors`（5 模式小负载 `342/342`、S2 `750/750`、1F1B `1248/1248`）、8 类合成算子回放 `8/8 bit_exact=true`（`rmsnorm 1.456×`、`qkv_proj 1.435×`、`mlp_up 1.430×`、`swiglu 1.395×`、`moe_expert 1.376×`、`residual_add 1.330×`、`relu_sparse 1.244×`、`incompressible_noise 1.000×`），且同规模全部模式 **`loss_delta_vs_resident == 0.0`**。

---

## 2. Phase 0 C++17 Zero-Copy 内核与 HostStore 微基准（`bench_phase0`）

### 2.1 收口后实测：Colab `x86-AVX2`（2 vCPU）与 Apple M5 `ARM64-NEON`（10 核）

原始 T4 输出归档于 [phase0_colab_t4_bench.txt](../benchmarks/phase0_colab_t4_bench.txt)（`Store_Sync` 采用默认 `use_nt_stores = false`、`arena_chunk_bytes = 16 MiB`）：

| 平台 | Size (MiB) | Threads | CAPI_2Pass | ZeroCopy_1P | ZeroCopy_NT | Dec_1P | Dec_NT | Store_Sync | BitExact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Colab T4** (`x86-AVX2`, 2 vCPU) | 8 | 1 | 1.82 GB/s | 5.16 GB/s | **5.25 GB/s** | **5.60 GB/s** | 5.28 GB/s | 5.02 GB/s | PASS |
| **Colab T4** (`x86-AVX2`, 2 vCPU) | 8 | 2 | 2.34 GB/s | 5.75 GB/s | 4.59 GB/s | **7.83 GB/s** | 5.31 GB/s | **5.88 GB/s** | PASS |
| **Colab T4** (`x86-AVX2`, 2 vCPU) | 48 | 1 | 1.97 GB/s | 4.20 GB/s | 4.66 GB/s | **5.97 GB/s** | 5.21 GB/s | 4.31 GB/s | PASS |
| **Colab T4** (`x86-AVX2`, 2 vCPU) | 48 | 2 | 2.26 GB/s | **5.82 GB/s** | 4.41 GB/s | **5.40 GB/s** | 5.37 GB/s | **5.39 GB/s** | PASS |
| **Colab T4** (`x86-AVX2`, 2 vCPU) | 192 | 1 | 1.94 GB/s | 4.12 GB/s | 4.50 GB/s | **5.84 GB/s** | 5.04 GB/s | 4.47 GB/s | PASS |
| **Colab T4** (`x86-AVX2`, 2 vCPU) | 192 | 2 | 2.17 GB/s | 5.18 GB/s | 4.09 GB/s | **7.30 GB/s** | 5.29 GB/s | **5.29 GB/s** | PASS |
| **Apple M5** (`ARM64-NEON`) | 8 | 1 | 4.49 GB/s | **14.17 GB/s** | 13.78 GB/s | 17.77 GB/s | **18.49 GB/s** | 13.81 GB/s | PASS |
| **Apple M5** (`ARM64-NEON`) | 8 | 4 / 8 | 14.53 / 16.32 | **34.47** / 33.35 | 30.45 / 33.68 | 51.51 / 48.71 | **51.62 / 53.98** | **34.77 / 36.75** | PASS |
| **Apple M5** (`ARM64-NEON`) | 48 | 1 | 5.05 GB/s | 15.10 GB/s | **15.26 GB/s** | 18.77 GB/s | **19.06 GB/s** | 15.15 GB/s | PASS |
| **Apple M5** (`ARM64-NEON`) | 48 | 4 / 8 | 15.65 / 16.81 | **37.75 / 31.41** | 37.17 / 31.09 | 51.60 / **66.10** | **60.05** / 58.96 | 34.66 / **34.34** | PASS |
| **Apple M5** (`ARM64-NEON`) | 192 | 1 | 5.30 GB/s | **15.49 GB/s** | 15.46 GB/s | **19.03 GB/s** | 18.86 GB/s | 15.42 GB/s | PASS |
| **Apple M5** (`ARM64-NEON`) | 192 | 4 / 8 | 15.40 / 17.30 | 36.60 / 30.68 | **36.88 / 31.96** | 52.47 / 56.64 | **56.02 / 58.12** | **35.61 / 35.36** | PASS |

- **默认关闭 NT Store 使 T4 2T `Store_Sync` 跃升 `+31%–33%`**：从旧版开 NT 时的 `4.41 / 4.11 GB/s`（8 / 48 MiB）提升至 **`5.88 / 5.39 GB/s`**，基本追平裸指针 `ZeroCopy_1P`。

### 2.2 9800X3D（`x86-AVX2`, 8 逻辑核）微基准（归档于 [phase0_wsl_5070ti_bench.txt](../benchmarks/phase0_wsl_5070ti_bench.txt)，`eb373bf`）

| Size (MiB) | Threads | CAPI_2Pass | ZeroCopy_1P | ZeroCopy_NT | Dec_1P | Dec_NT | Store_Sync（旧 NT=true） | BitExact |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8 | 1 | 5.91 GB/s | 18.15 GB/s | **18.93 GB/s** | **20.50 GB/s** | 17.96 GB/s | 17.79 GB/s | PASS |
| 8 | 4 | 14.35 GB/s | **36.19 GB/s** | 24.45 GB/s | 37.92 GB/s | 25.81 GB/s | 24.49 GB/s | PASS |
| 8 | 8 | 18.18 GB/s | **41.95 GB/s** | 30.09 GB/s | 45.32 GB/s | 25.38 GB/s | 24.29 GB/s | PASS |
| 48 | 1 | 6.17 GB/s | 17.09 GB/s | **18.56 GB/s** | 18.59 GB/s | **20.04 GB/s** | 17.83 GB/s | PASS |
| 48 | 4 | 18.32 GB/s | **48.30 GB/s** | 30.62 GB/s | 58.41 GB/s | 28.05 GB/s | 29.50 GB/s | PASS |
| 48 | 8 | 30.63 GB/s | **66.54 GB/s** | 39.08 GB/s | **86.07 GB/s** | 29.36 GB/s | 29.76 GB/s | PASS |

- **单核达 `17.09–20.50 GB/s`**（超出设计文档 `2.5–3.0 GB/s/core` 门槛 **`6×`**），8 核聚合编码 **`66.54 GB/s`**、解码 **`86.07 GB/s`**（触及双通道 DDR5 `65–85 GB/s` 带宽上限）。
- **NT Store 多线程严重劣化的直接证据**：8T / 48 MiB 下，`ZeroCopy_NT`（`39.08`）比 `ZeroCopy_1P`（`66.54`）慢 `41%`，`Dec_NT`（`29.36`）比 `Dec_1P`（`86.07`）慢 **`2.93×`**，也拖累旧默认 `Store_Sync` 卡在 `29.76 GB/s`。这正是本轮将 `use_nt_stores` 默认改为 `False` 的直接原因（`192 MiB` 溢出 96 MiB L3 的新点位待 5070 Ti 复测补齐）。

---

## 3. 五模式 CUDA 激活卸载实测与大激活扩展性

### 3.1 小模型跨硬件严格对照（`12L, B=8, S=256, H=1024, vocab=4096`，`warmup=1, steps=3, d=2, budget=256 MiB`）

#### A. Colab `Tesla T4`（`c1506d9` 收口后，归档于 [phase0_colab_t4_cuda_offload.json](../benchmarks/phase0_colab_t4_cuda_offload.json) / [HTML](../benchmarks/phase0_colab_t4_cuda_offload.html)）

| Mode | Step Mean (ms) | p50 / p95 (ms) | 相对 `resident` | GPU Peak (MiB) | Host Peak (MiB) | Pinned / Comp Peak (MiB) | D2H / Stored (MiB) | CR | 预取命中 / Deadline Wait | Arena Payload / Committed (MiB) |
|---|---:|---:|---:|---:|---:|---|---|---:|---|---|
| `resident` | 626.4 | 626.5 / 626.9 | 1.000× | 876.5 | 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 1.000× | — | — |
| `raw` | 697.2 | 694.2 / 706.1 | +11.30% | 606.4 | 692.2 | 692.2 / 0.0 | 2076.7 / 2076.7 | 1.000× | — | — |
| `async_raw` | **640.8** | 639.6 / 642.9 | **+2.30%** | 610.4 | 516.2 | 516.2 / 0.0 | **1548.7 / 1548.7** | 1.000× | **80.5%** / 0.12 ms | — |
| `adacode` | 838.2 | 836.5 / 841.6 | +33.81% | 606.4 | 505.7 | 64.2 / 441.5 | 2076.7 / 1517.1 | **1.369×** | — | — |
| `async_adacode` | **649.1** | 648.8 / 649.8 | **+3.63%** | **606.4** | **453.3** | 252.2 / 227.9 | **1548.7 / 1262.6** | 1.227× | **55.4%** / 140.60 ms | **230.70 / 264.00** (0 ov) |

- **收口修复前后 T4 `async_adacode` 对比（vs `5674fec`）**：`encode_time_s` 降 **`34.4%`**（`365.0 → 239.4 ms`）、`decode_time_s` 降 **`8.4%`**（`211.2 → 193.4 ms`）、`prefetch_hit_rate` 升 **`+5.6 pp`**（`49.8% → 55.4%`）、`deadline_wait` 降 **`11.6%`**（`159.03 → 140.60 ms`）、`staging_backpressure_waits` 降 **`16.0%`**（`106 → 89`）、**`arena_peak_committed_bytes` 骤降 `41.1%`（`448.00 → 264.00 MiB`，提交冗余从 `+28%` 压至 `+14.4%`）**。
- **去重收益**：`StorageWeakRef` 去重在 `async_raw` 与 `async_adacode` 中稳定免除 **`111` 次重复保存 / `528.0 MiB`（`25.4%`）** D2H 流量。

#### B. RTX 5070 Ti（`eb373bf` 收口前，归档于 [phase0_wsl_5070ti_cuda_offload.json](../benchmarks/phase0_wsl_5070ti_cuda_offload.json) / [HTML](../benchmarks/phase0_wsl_5070ti_cuda_offload.html)）与跨硬件外推边界

| Mode | Step Mean (ms) | p50 / p95 (ms) | 相对 `resident` | GPU Peak (MiB) | Host Peak (MiB) | Pinned / Comp Peak (MiB) | CR | 预取命中 / Deadline Wait | Enc / Dec CPU (ms) |
|---|---:|---:|---:|---:|---:|---|---:|---|---|
| `resident` | **28.1** | 24.7 / 34.0 | 1.000× | 876.5 | 0.0 | 0.0 / 0.0 | 1.000× | — | 0.0 / 0.0 |
| `raw` | 87.0 | 86.8 / 95.2 | +209.6% | 606.4 | 692.2 | 692.2 / 0.0 | 1.000× | — | 0.0 / 0.0 |
| `async_raw` | **39.5** | 44.6 / 44.6 | **+40.6%** | 610.4 | 516.2 | 516.2 / 0.0 | 1.000× | **80.5%** / 0.05 ms | 0.0 / 0.0 |
| `adacode` | 152.0 | 150.0 / 157.9 | +440.9% | 606.4 | 505.7 | 64.2 / 441.5 | **1.369×** | — | 114.7 / 99.1 |
| `async_adacode` | **75.6** | 74.4 / 79.3 | **+169.0%** | 610.4 | **421.3** | 236.2 / 340.4 | **1.372×** | **66.7%** / 43.69 ms | 119.9 / 85.9 |

- **外推边界结论**：5070 Ti 在小模型上 `resident` 比 T4 快 **`22.3×`**（`28.1 ms` vs `626.4 ms`），而 PCIe/DDR5 绝对带宽未放大，因此**T4 上「步时逼近全驻留（`+3.63%`）」不可外推到小玩具负载的高端 GPU**（暴露为 `+169.0%`）；但在高算力卡上，8 核主机彻底消化了前向编码积压（旁路从 T4 `47–50` 次降至 **`3`** 次、`BP waits` 从 `89–106` 降至 **`3`**、`CR` 回升至 **`1.372×`**），且异步相对同步的加速比从 `1.29×–1.35×` 放大到 **`2.01×`**。因此**高端卡必须用 S2/S3 等显存主导负载而非小模型来评估价值**。

---

### 3.2 RTX 5070 Ti 大激活规模梯度（S1 / S2 / S3-A）与 Phase 0 跃升

#### WSL2 宿主内存边界与独立子进程测量方案
- 在 `22.87 GiB` WSL2 环境下实测 `pin_memory=True` 硬上限为 **`16.50 GiB`**（`17.00 GiB` 触发内核级 OOM）。
- 由于 PyTorch `CUDACachingHostAllocator` 在释放张量后不会因 `torch.cuda.empty_cache()` 归还锁页物理页，**S2 与 S3-A 全部采用单模式独立子进程运行**，确保主机锁页与 GPU allocator 跨模式完全隔离。

#### A. S1 与 S2（`16, 1024, 1536, 16`，单步未去重 `10,546.3 MiB = 10.30 GiB`，去重后 `7.80 GiB`）基线 vs Phase 0 复测

| 实验规模与阶段 | 模式 / 配置 | Step Mean (ms) | GPU Peak (MiB) | 显存降幅 | Host Peak (MiB) | Pinned Peak (MiB) | CR | 预取命中 / 旁路 | 归档数据 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **S1** (`8, 1024, 768, 12`, `521198c`) | `resident` / `raw` / `async_raw` | 54.6 / 159.8 / 87.1 | 2019.8 / 570.7 / 630.7 | **-71.7%** | 0 / 2140.9 / 2140.9 | 0 / 2140.9 / 2140.9 | 1.000× | — / 86.8% | — |
| **S1**（旧同步 / 异步 `4×1`） | `adacode` / `async_adacode` | 3514.1 / 981.8 | 570.7 / 630.7 | -71.7% / -68.8% | 1581.4 / 2030.3 | 256.9 / 1788.8 | 1.354× / 1.249× | 62.8% / 96 bp | — |
| **S2 旧基线**（`521198c`） | `resident` | 490.9 | 9330.6 | — | 0.0 | 0.0 | 1.000× | — | [s2_5070ti_baseline.json](../benchmarks/s2_5070ti_baseline.json) |
| **S2 旧基线**（`521198c`） | `raw`（同步） | **924.0** | **2230.2** | **-76.1%** | 10546.3 | 10546.3 | 1.000× | — | [s2_5070ti_baseline.json](../benchmarks/s2_5070ti_baseline.json) |
| **S2 旧基线**（`521198c`） | `async_raw` (`4×1, d=2`) | 2999.8 *(退化)* | 2328.2 | -75.0% | 10546.3 | 10546.3 | 1.000× | 87.3% / 0 | [s2_5070ti_baseline.json](../benchmarks/s2_5070ti_baseline.json) |
| **S2 旧基线**（`521198c`） | `adacode`（同步） | 31540.6 | 2230.2 | -76.1% | 7567.0 | 514.3 | 1.394× | — | [s2_5070ti_baseline.json](../benchmarks/s2_5070ti_baseline.json) |
| **S2 旧基线**（`521198c`） | `async_adacode` (`8×1, d=2`) | **9744.0** | 2277.7 | -75.6% | 7999.0 (`-24.2%`) | 2450.1 | **1.394×** | 64.3% / 0 | [s2_5070ti_baseline.json](../benchmarks/s2_5070ti_baseline.json) |
| **S2 Phase 0**（`eb373bf`, `steps=3`） | **`async_adacode` (`4×8`, 有界 `1536 MiB`)** | **827.0** (`11.8×`↑) | **2277.7** | **-75.6%** | **6125.8** (`-41.9%` vs raw) | **1489.5** | **1.403×** | **52.8%** / **0** | [s2_5070ti_phase0_rerun.json](../benchmarks/s2_5070ti_phase0_rerun.json) |

- **Phase 0 击穿性能瓶颈**：消除 Python GIL `bytearray/bytes` 拷贝、2-Pass `prior=nullptr` 扫描并引入 `SharedArenaPool`、`PinnedStagingPool` 与 `StorageWeakRef` 去重（免除 **`2.50 GiB/step`** 重复流量）后，S2 `async_adacode` 从 **`9.744 s` 暴降至 `0.827 s/step`（提速 `11.8×`）**，已快于同步 `raw`（`0.924–0.945 s`），锁页仅为旧 `raw` 的 `14.1%`（`1489.5 MiB` vs `10546.3 MiB`）。
  - *待闭合项*：该 `eb373bf` S2 复测尚跑在收口前的 64 MiB Arena 与默认 NT 配置下（逻辑 `arena_peak_payload_bytes = 5537.5 MiB`，物理 `arena_peak_committed_bytes = 7372.0 MiB`，`BP waits = 284`），且缺少同配置 `resident`/`raw` 对照；收口 `c1506d9` 已修复上述三项，待按 §5 在 5070 Ti 补跑同口径闭环。
- **为何不用 `async_raw` 作 S2 基线**：经 [megatron_adacode_integration.md §2.3.1](../design/megatron_adacode_integration.md) 的 8 项隔离实验实证，WSL2 下当**活跃锁页驻留**跨越 `4 GiB`（`batch=8` 平稳 `0.261 s/step`）与 `8 GiB`（`batch=16` 震荡 `4–27 s`）阈值时，`async_raw` 会触发严重退化，且因其锁页缓冲本身即存储介质、无法施加有界 staging 预算（强加会直接超时挂死），故 S2 及以上以同步 `raw` + 有界 `async_adacode` 为对照基准。
- **并发拓扑与预取 Pareto 关键规律（`521198c` S2 消融）**：
  - 旧路径中 `2×1 / 2×4 / 2×8` 因 `WorkerPool::call_mtx_` 锁争用导致 `encode_queue_wait_s` 达 `3212–3737 s`、锁页 `9826–10114 MiB`；无锁 `8×1` 将排队降至 `118.7 s`（`-31.5×`）、锁页降至 `2242.3 MiB`（`-4.51×`）；
  - 在 `8×1` 下扫描 `prefetch_depth ∈ {0, 1, 2, 4}`，预取命中率由 `0.0%` 升至 `67.5%`，`deadline_wait_s` 下降 `52.7%`（`21.91 → 10.36 s`），步时从 `11507 ms` 降至 `9069 ms`（GPU 峰值仅温和上升 `192 MiB`）。

#### B. S3-A：突破 16 GB 物理显存悬崖（`batch=8, seq=1024, hidden=3072`，`steps=3, warmup=1`）

| 模式 / 配置 | 显存是否越物理上限 (`16,303 MiB`) | Step Mean (ms) | GPU Peak (MiB) | 显存节省 (vs `resident L=24`) | Host Peak (MiB) | Pinned Peak (MiB) | CR | 预取命中率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `resident` (`L=22` 参考) | 否 (`15.08 GiB`) | 1357.7 | 15446.0 | — | 0.0 | 0.0 | 1.000× | — |
| `resident` (`L=24`) | **是（WDDM 溢出 `16.41 GiB`）** | 4559.5 *(悬崖暴跌 `3.36×`)* | 16802.2 | — | 0.0 | 0.0 | 1.000× | — |
| `raw` (`L=24`, `pin_memory=True`) | — | **超时停滞（`>300 s`）** | — | — | 需 `15281.6` | 需 `15281.6` | — | — |
| `raw --no-pin-memory` (`L=24`) | 否 | 7974.3 | 10090.9 | -6.55 GiB (-39.9%) | 15281.6（可分页） | 0.0 | 1.000× | — |
| `async_adacode` (`L=24`, `8×1, d=2`, `521198c`) | **否** | 15192.6 | **10138.9** | **-6.51 GiB (-39.7%)** | **11318.2** | **2353.3 (`15.4%` of raw)** | **1.412×** | 65.3% |

- **双边界实证**：`L=22 → L=24` 层数仅增 `9.1%`，`resident` 溢出至 WDDM 共享内存导致步时暴涨 `3.36×`（`1.36 → 4.56 s`）；`raw` 锁页在 WSL2 `16.50 GiB` 上限卡死；唯有 `async_adacode` 同时守住 GPU 与主机锁页双边界（且全程 `loss_delta == 0.0`）。

---

## 4. Phase 1 方案 I（1F1B 非 LIFO）与 Megatron-Core FGAO 接缝冒烟

### 4.1 Colab T4 收口后实测（`c1506d9`：`P=4, M=8, layers_per_stage=2, B=4, S=128, H=512, warmup=1, steps=2, budget=128 MiB`）

常规档（`--raw-quota-mib 64 --slack-ms 2.0`，归档于 [phase1_colab_t4_1f1b.json](../benchmarks/phase1_colab_t4_1f1b.json)）与紧死线压测档（`--raw-quota-mib 8 --slack-ms 0.05`）结果如下：

| 压测档位 | Mode | Step Mean (ms) | GPU Peak (MiB) | Host Peak (MiB) | Arena Payload / Committed (MiB) | Staging Hits | CR | Dedup Hits | Cal Hits / Misses | Admit `(C / R / BP)` | Loss Δ |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| **常规 (`slack=2.0`)** | `resident` | 219.6 | 239.94 | 0.00 | 0.00 / 0.00 | 0 | 1.000× | 0 | 0 / 0 | 0 / 0 / 0 | 0.0 |
| **常规 (`slack=2.0`)** | `raw` | **299.3** (`-23.7%` vs `5674fec`) | 130.36 | 127.62 | 0.00 / 0.00 | 1113 | 1.000× | 400 | 0 / 0 | 0 / 0 / 0 | **0.0** |
| **常规 (`slack=2.0`)** | `adacode_strict` | **404.9** (`-11.4%`) | 130.36 | 104.85 | **84.75 / 96.00** | 1978 | **1.394×** | 400 | 0 / 0 | 528 / 0 / 0 | **0.0** |
| **常规 (`slack=2.0`)** | `adacode_deadline` | **397.4** (`-7.9%`) | 130.36 | **103.58** | **84.75 / 96.00** | 1978 | **1.394×** | 400 | **528 / 0 (100%)** | **528 / 0 / 0** | **0.0** |
| **紧死线 (`slack=0.05`)** | `resident` | 219.5 | 239.94 | 0.00 | 0.00 / 0.00 | 0 | 1.000× | 0 | 0 / 0 | 0 / 0 / 0 | 0.0 |
| **紧死线 (`slack=0.05`)** | `adacode_deadline` | 478.7 | **130.36** | **104.68** | 85.45 / 96.00 | — | **1.369×** | 400 | **528 / 0 (100%)** | **0 / 34 / 494** | **0.0** |

- **校准与统计修复闭环**：修复 `site_key` 为 `group_ordinal` 并同步 `admit.reset()` 后，`adacode_deadline` 跨步查找 **528 / 528（`100%`）命中**，且 `admit` 总数严格等于 2 个测量步的 `528`；`16 MiB` Arena chunk 使 `96.00 MiB` 物理提交即可承载 `84.75 MiB` 载荷（冗余仅 `+13.3%`）。
- **三路准入真机实证**：在 `slack = 0.05 ms`、`raw_quota = 8 MiB` 极限约束下，系统率先将 **`34` 个张量路由至 `raw_pinned`** 直存区，配额写满后其余 **`494` 个张量路由至 `backpressure_compress`**，全程 `loss_delta == 0.0`。

### 4.2 RTX 5070 Ti 1F1B 对照（`eb373bf` 收口前，归档于 [phase1_wsl_5070ti_1f1b.json](../benchmarks/phase1_wsl_5070ti_1f1b.json)）

| Mode | 5070 Ti Step (ms) | T4 (`5674fec`) Step (ms) | GPU Peak (MiB) | Host Peak (MiB) | Arena Payload / Committed (MiB) | CR | Dedup Hits | Admit `(C / R / BP)` | Loss Δ |
|---|---:|---:|---:|---:|---|---:|---:|---|---:|
| `resident` | **92.6** | 211.6 | 239.94 | 0.00 | 0.00 / 0.00 | 1.000× | 0 | 0 / 0 / 0 | 0.0 |
| `raw` | **177.7** | 392.2 | 130.36 | 127.62 | 0.00 / 0.00 | 1.000× | 400 | 0 / 0 / 0 | **0.0** |
| `adacode_strict` | **345.3** | 456.8 | 130.36 | 103.63 | 81.66 / 128.00 | **1.393×** | 400 | 792 / 0 / 0* | **0.0** |
| `adacode_deadline` | 354.0 | 431.3 | 130.36 | 103.63 | 81.30 / 128.00 | **1.393×** | 400 | 792 / 0 / 0* | **0.0** |

> *注：5070 Ti 上表数据采集于 `c1506d9` 之前——其 `admit=792/0/0` 混入了 1 个 warmup 步（`264` 次）且受旧 `site_key` 未命中影响；`128.00 MiB` 提交对应旧 `64 MiB` 默认 chunk（现已降为 `16 MiB`）。此外 `bs=4, hidden=512` 在 `P=4×M=8` 下产生 32 次微小的 chunk boundary，软件固定调度开销占比被放大，属于小模型垫片边界，而非平台算力问题。*

### 4.3 Megatron-Core `0.20.1` 免 TE FGAO 接缝冒烟验证

如 [megatron_adacode_integration.md §4.2](../design/megatron_adacode_integration.md) 所记录，`megatron-core==0.20.1` 的 FGAO 模块在 `pipeline_parallel/` 暴露且唯一 TE 依赖仅为 `CPUOffloadEnabled` 布尔翻转。[`run_megatron_fgao_seam_smoke.py`](../../scripts/run_megatron_fgao_seam_smoke.py) 已在 5070 Ti 上免 TE 源码编译直接驱动真实 `PipelineOffloadManager` / `ChunkOffloadHandler`：
- 负载（`batch=4, seq=512, hidden=1024, layers=8`）：`resident` `19.31 ms` / `836.6 MiB` vs `fgao` `34.01 ms` / `576.4 MiB`，稳态卸载 `616.2 MiB/step`，`loss_end` 绝对差 **`0.0`**，直接扫清 Phase 1 接缝接入的环境阻力。

---

## 5. 复现入口与本地 RTX 5070 Ti 终验命令

- **Colab T4 一键复现**：直接运行 [`notebooks/phase0_adacode_colab.ipynb`](../../notebooks/phase0_adacode_colab.ipynb)（内置 `bench_phase0`、`run_cuda_adacode_offload.py` 五模式与 `run_1f1b_offload_bench.py` 1F1B）。
- **本地 9800X3D + RTX 5070 Ti 终验（验证 `c1506d9` 收口优化并补齐 S2/192 MiB 闭环）**：

```bash
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build -j --target act_codec_shared test_adacode test_runtime bench_phase0
./native/build/test_adacode && ./native/build/test_runtime
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 1) C++ 内核微基准（含 192 MiB L3 溢出点与非 NT Store_Sync）
./native/build/bench_phase0 | tee docs/benchmarks/phase0_wsl_5070ti_bench.txt

# 2) S2 大激活（16L B=16 S=1024 H=1536）同口径对照：按模式独立子进程跑 resident / raw / async_adacode
for m in resident raw async_adacode; do
  PYTHONPATH=src python3 scripts/run_cuda_adacode_offload.py \
    --mode "$m" --layers 16 --batch-size 16 --seq-len 1024 --hidden-size 1536 \
    --warmup 2 --steps 5 --prefetch-depth 2 --max-workers 4 --codec-threads 8 \
    --no-encode-bypass --staging-budget-mib 1536 --bf16-fallback native \
    --output "results/s2_5070ti_${m}.json" --html "results/s2_5070ti_${m}.html" --no-archive
done

# 3) Phase 1 1F1B 紧死线三路准入确认
PYTHONPATH=src python3 scripts/run_1f1b_offload_bench.py \
  --mode all --stages 4 --microbatches 8 --layers-per-stage 2 \
  --batch-size 4 --seq-len 128 --hidden-size 512 --warmup 1 --steps 2 \
  --staging-budget-mib 128 --raw-quota-mib 8 --slack-ms 0.05 --bf16-fallback native \
  --json-out results/phase1_wsl_5070ti_1f1b_tight_slack.json
```
