# Phase 0 C++17 主机引擎 + Phase 1 1F1B 方案 Colab Tesla T4 实测报告

> **实验结论速览（Google Colab `Tesla T4` / Phase 0 收口版，相对基线 `5674fec` 复测更新）**：
> 1. **C++17 Zero-Copy 内核与非 NT 默认路径提速显著**：关闭多线程劣化项 `use_nt_stores` 默认开关并将 Arena 默认 chunk 收敛为 `16 MiB` + 采样冷预留后，Colab `x86-AVX2`（2 vCPU Intel Xeon @ 2.00 GHz）上 `ZeroCopy_1P` 相对旧 2-Pass C-ABI 最高提速 **`2.84×`**（8 MiB / 1T `1.82 → 5.16 GB/s`）、48 MiB / 2T 达 **`5.82 GB/s`（`2.58×`）**，`Dec_1P` 达 **`7.83 GB/s`**；完整带池同步链路 `Store_Sync` 在 2T 下从 `4.11–4.41 GB/s` 跃升至 **`5.39–5.88 GB/s`（`+31%–33%`）**，新增 `192 MiB` 溢L3点位稳定维持 `5.18–5.29 GB/s`。在本地 Apple M5（`ARM64-NEON`）上，48 MiB / 1T `ZeroCopy_1P` 达 **`15.10 GB/s`（`2.99×` 于 `CAPI_2Pass`）**，8T 解压达 `66.10 GB/s`，`192 MiB` 4T 编码达 **`36.60 GB/s`**。
> 2. **`async_adacode` 维持全驻留近邻步时（`+3.63%`）、`0.0 MiB` 额外显存膨胀，且 Arena 物理提交峰值暴降 `41.1%`**：在 12 层（`bs=8, seq=256, hidden=1024, bf16=native`）负载下：
>    - `async_adacode` 单步耗时 **`649.1 ms`**（较同步 `adacode` `838.2 ms` 提速 **`1.291× / -22.6%`**，快于同步 `raw` `697.2 ms` **`-6.89%`**，相对全驻留 `resident` `626.4 ms` 仅多 `+3.63%`）；
>    - 禁用 NT 默认与修正编码优先级（老张量优先匹配 FIFO reaper）后，编码 CPU 时间减少 **`34.4%`**（`365.0 → 239.4 ms`）、预取命中率从 `49.8%` 升至 **`55.4%`**、`deadline_wait` 从 `159.03 ms` 降至 **`140.60 ms`**、`staging_backpressure_waits` 从 `106` 降至 **`89`**；
>    - 采样冷预留 + `16 MiB` 分片 + 空 chunk 回收使 `SharedArenaPool` 零溢出且 **`arena_peak_committed_bytes` 从 `448.00 MiB` 骤降至 `264.00 MiB`（`-41.1%`，池化提交冗余压至仅 `+14.4%`）**；GPU 峰值稳定 **`606.4 MiB`**（`-270.1 MiB / -30.8%`）、Host 峰值 **`453.3 MiB`**（`-34.5%` vs `raw`）。
> 3. **Phase 1 方案 I（`P=4, M=8` 1F1B 非 LIFO 流水线）全面闭环并真机实证三路准入**：
>    - 常规档（`slack=2.0 ms`）`raw` / `adacode_strict` / `adacode_deadline` 步时较旧版分别缩短 **`-23.7%` / `-11.4%` / `-7.9%`**（`299.3 / 404.9 / 397.4 ms`），GPU 显存从 `239.94 MiB` 降至 **`130.36 MiB`（`-45.7%`）**，`SharedArenaPool` 峰值提交仅 **`96.00 MiB`**（payload `84.75 MiB`），`adacode_deadline` 跨步校准命中率 **`528 / 528`（`100.0%`）**，`loss_delta == 0.0`；
>    - **紧死线压测档（`slack=0.05 ms, raw_quota=8 MiB`）**：在真实 CUDA T4 上首次完整触发三路准入——校准表命中 **`528 / 528`**，其中 **`34` 个张量路由至 `raw_pinned`** 直存锁页配额区、配额满后其余 **`494` 个张量路由至 `backpressure_compress`**，`loss_delta == 0.0`。
> 4. **全量真机单元测试 0 跳过通过**：C++ `test_adacode`、`test_runtime`（含新增的 `16 MiB` chunk/空 chunk 回收与冷预留单测）与 Python **`64/64` 测试（耗时 `6.470 s`）** 在真实 CUDA T4 环境下全部通过。

---

## 1. 实验背景与 Phase 0 收口修复内容

继 `5674fec` 首轮 T4 实测与后续 5070 Ti 对比审查后，本轮在进入 Megatron-Core Phase 1 正式接缝前完成了 Phase 0 的全部收口优化与 Bug 修复（相对 `f088758` 增量落地）：

1. **C++17 内核与 `SharedArenaPool` 物理提交膨胀收口**：
   - **默认关闭 `use_nt_stores`**：此前 `bench_phase0` 实测证实 `_mm256_stream_si256` 在多核下会因 WC buffer 争用导致解码倒退高达 `2.93×`（5070 Ti 8T）、在 2 vCPU T4 上亦降低吞吐，现将 `HostStoreConfig`、`NativeHostStore`、`CudaAdaCodeOffload`、`AsyncCudaAdaCodeOffload` 与 `ChunkCodecSession` 默认全部改为 `use_nt_stores=False`（保留 `--use-nt-stores` 显式开关用于单线程冷写或 NUMA 实验）。
   - **16 MiB 分块 + 精确大块 + 空 chunk 回收 + 冷采样种子预留**：`fit_prior_sampled` 返回采样估计异常比例 `out_sampled_exc_ratio` 为 `ExcRatioQuantilePredictor` 注入冷启动种子，消除首步按 `n/3` 异常预留的空间浪费；`SharedArenaPool` 默认 chunk 从 `64 MiB` 降为 `16 MiB`，超过 `chunk_bytes/2` 的大张量按 `1 MiB` 粒度精确对齐，并在扩展前回收完全空闲旧 chunk（`evict_empty_chunks_locked`）。
   - **`bench_phase0` 新增 `192 MiB` 点位**：补齐超越 9800X3D `96 MiB` L3 缓存的工作集测量，并使 `Store_Sync` 按默认非 NT 路径运行。
2. **异步编码优先级反转与状态通知竞态修复**：
   - 修复 `AsyncCudaAdaCodeOffload` 提交编码时传 `score=float(rec.index)` 导致的优先级反转（C++ 队列按 `sub_key = -score` 升序执行，导致新张量抢占老张量并阻塞 FIFO reaper 释放锁页），改为 **`score=float(-rec.index)`**；
   - 修复压测发现的并发竞态：在 `AsyncCudaAdaCodeOffload` 与 `ChunkCodecSession` 中将 `encode_done.set()` 严格后移到 `_release_pinned_handle` 与 `_stats_lock`（`_live_pinned` / `_live_compressed`）更新之后，杜绝 Stage 1 解码提前扣减 `_live_compressed` 导致计数负溢出的风险。
3. **`ChunkCodecSession` 跨步校准、`admit` 计数与统计快照修复**：
   - 修复 `site_key` 使用跨步单调递增 `_next_entry_id` 导致 `WarmupCalibrationTable` 跨步命中率恒为 `0%` 的缺陷，改为组内局部序号 **`group_ordinal`**（`(pp, vp, mb, layer, f"{mgrp}#{group_ordinal}")`），并新增 `calibration_hits` / `calibration_misses` 遥测；
   - 在 `reset_measurements()` 中同步重置 `DeadlineAdmitController` 与查找计数，确保 `admit_*` 严格对齐测量步；同时纳入 `eff6f3e` 统计快照修复，在退出上下文前采集 `host_store.stats()`；
   - 在 `run_cuda_adacode_offload.py` 与 `run_1f1b_offload_bench.py` 的 JSON `config` 中补全 `staging_budget_mib`、`use_nt_stores`、`dedup_storage`、`enable_event_timing` 等复现开关。

---

## 2. 实验环境与正确性校验

| 维度 | Colab 实测环境 | 本地对照环境（C++ 微基准） |
|---|---|---|
| 代码版本 | `f088758` + Phase 0 收口修复（本地工作区打包同步） | 同左 |
| GPU | NVIDIA `Tesla T4`（`15,360 MiB`，Driver `580.82.07`） | Apple M5（无 NVIDIA GPU，仅 C++/Python CPU 回归） |
| CPU | Intel Xeon @ 2.00 GHz，**2 vCPU**（1 物理核 × 2 HT） | Apple M5，10 核 CPU |
| SIMD 后端 | `x86-AVX2`（VM 支持 AVX2 / AVX-512） | `ARM64-NEON` |
| CUDA / PyTorch | `PyTorch 2.14.1+cu130` / `CUDA 13.0` | `PyTorch 2.15.0`（CPU） |
| BF16 执行路径 | `bf16_compute_mode = native`（PyTorch 2.14 探测通过） | — |

### 2.1 全量正确性与不变量校验

- `./native/build/test_adacode`：**`ALL TESTS PASSED (SIMD=x86-AVX2, byte-for-byte baseline equivalence)`**
- `./native/build/test_runtime`：**`ALL TESTS PASSED`**
- `PYTHONPATH=src python3 -m unittest discover -s tests -v`：**`Ran 64 tests in 6.470s — OK`（0 跳过、0 失败，包含真实 CUDA 同步/异步卸载与新增优先级、1F1B 跨步三路准入、CLI schema 回归测试）**
- 本地 macOS Apple M5：64 项中 62 项通过（2 项真实 CUDA 用例按设计跳过），外加 300 轮高频并发竞态压测全过。
- 五模式训练与四模式 1F1B（含 tight-slack 探测）所有卸载分支均满足 `packed_tensors == unpacked_tensors` 且 `loss_delta_vs_resident == 0.0`。

---

## 3. Phase 0 C++17 内核与 HostStore 微基准（`bench_phase0`）

原始 T4 输出归档于 [phase0_colab_t4_bench.txt](phase0_colab_t4_bench.txt)。`Store_Sync` 使用默认配置（`use_nt_stores = false`、`arena_chunk_bytes = 16 MiB`、冷采样预留）：

### 3.1 Colab `x86-AVX2`（Intel Xeon 2 vCPU）

| Size (MiB) | Threads | CAPI_2Pass | ZeroCopy_1P | ZeroCopy_NT | Dec_1P | Dec_NT | Store_Sync | BitExact |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8 | 1 | 1.82 GB/s | 5.16 GB/s | **5.25 GB/s** | **5.60 GB/s** | 5.28 GB/s | 5.02 GB/s | PASS |
| 8 | 2 | 2.34 GB/s | 5.75 GB/s | 4.59 GB/s | **7.83 GB/s** | 5.31 GB/s | **5.88 GB/s** | PASS |
| 48 | 1 | 1.97 GB/s | 4.20 GB/s | 4.66 GB/s | **5.97 GB/s** | 5.21 GB/s | 4.31 GB/s | PASS |
| 48 | 2 | 2.26 GB/s | **5.82 GB/s** | 4.41 GB/s | **5.40 GB/s** | 5.37 GB/s | **5.39 GB/s** | PASS |
| 192 | 1 | 1.94 GB/s | 4.12 GB/s | 4.50 GB/s | **5.84 GB/s** | 5.04 GB/s | 4.47 GB/s | PASS |
| 192 | 2 | 2.17 GB/s | 5.18 GB/s | 4.09 GB/s | **7.30 GB/s** | 5.29 GB/s | **5.29 GB/s** | PASS |

- **默认关闭 `NT` 后 `Store_Sync` 在 2 线程上大幅提速**：与 `5674fec`（`Store_Sync` 开 NT：`4.41` / `4.11 GB/s`）相比，8 MiB / 2T 升至 **`5.88 GB/s`（`+33.3%`）**、48 MiB / 2T 升至 **`5.39 GB/s`（`+31.1%`）**，基本追平裸指针 `ZeroCopy_1P`（`5.75` / `5.82 GB/s`），池化与预测器开销几乎不可见。
- **192 MiB 大负载稳健**：即使扩至 `192 MiB`，`ZeroCopy_1P` 仍保持 `5.18 GB/s`（2T）、`Dec_1P` 达 `7.30 GB/s`、`Store_Sync` 达 `5.29 GB/s`（`100%` BitExact）。

### 3.2 本地对照：`ARM64-NEON`（Apple M5, `hw_threads=10`）

| Size (MiB) | Threads | CAPI_2Pass | ZeroCopy_1P | ZeroCopy_NT | Dec_1P | Dec_NT | Store_Sync | BitExact |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8 | 1 | 4.49 GB/s | **14.17 GB/s** | 13.78 GB/s | 17.77 GB/s | **18.49 GB/s** | 13.81 GB/s | PASS |
| 8 | 4 | 14.53 GB/s | **34.47 GB/s** | 30.45 GB/s | 51.51 GB/s | **51.62 GB/s** | **34.77 GB/s** | PASS |
| 8 | 8 | 16.32 GB/s | 33.35 GB/s | 33.68 GB/s | 48.71 GB/s | **53.98 GB/s** | **36.75 GB/s** | PASS |
| 48 | 1 | 5.05 GB/s | 15.10 GB/s | **15.26 GB/s** | 18.77 GB/s | **19.06 GB/s** | 15.15 GB/s | PASS |
| 48 | 4 | 15.65 GB/s | **37.75 GB/s** | 37.17 GB/s | 51.60 GB/s | **60.05 GB/s** | 34.66 GB/s | PASS |
| 48 | 8 | 16.81 GB/s | **31.41 GB/s** | 31.09 GB/s | **66.10 GB/s** | 58.96 GB/s | **34.34 GB/s** | PASS |
| 192 | 1 | 5.30 GB/s | **15.49 GB/s** | 15.46 GB/s | **19.03 GB/s** | 18.86 GB/s | 15.42 GB/s | PASS |
| 192 | 4 | 15.40 GB/s | 36.60 GB/s | **36.88 GB/s** | 52.47 GB/s | **56.02 GB/s** | **35.61 GB/s** | PASS |
| 192 | 8 | 17.30 GB/s | 30.68 GB/s | **31.96 GB/s** | 56.64 GB/s | **58.12 GB/s** | **35.36 GB/s** | PASS |

---

## 4. Phase 0 五模式 CUDA 激活卸载实测与基线对比

负载保持严格一致：`ToyTransformer(layers=12, batch_size=8, seq_len=256, hidden_size=1024, vocab_size=4096, bf16=native)`，`warmup=1`，测量 `steps=3`，`prefetch_depth=2`，`--staging-budget-mib 256`（归档于 [phase0_colab_t4_cuda_offload.json](phase0_colab_t4_cuda_offload.json) 与 [phase0_colab_t4_cuda_offload.html](phase0_colab_t4_cuda_offload.html)）。

### 4.1 五模式端到端总表（本轮收口版）

| Mode | Step Mean (ms) | p50 / p95 (ms) | 相对 `resident` | 相对同步加速 | GPU Peak (MiB) | Host Peak (MiB) | Pinned / Comp Peak (MiB) | D2H Total (MiB) | Stored Total (MiB) | CR | 末端 Loss |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `resident` | 626.4 | 626.5 / 626.9 | 1.000× | — | 876.5 | 0.0 | 0.0 / 0.0 | 0.0 | 0.0 | 1.000× | 10.606411 |
| `raw`（同步） | 697.2 | 694.2 / 706.1 | +11.30% | 1.00× | 606.4 | 692.2 | 692.2 / 0.0 | 2076.7 | 2076.7 | 1.000× | 10.606411 |
| `async_raw` | **640.8** | 639.6 / 642.9 | **+2.30%** | **1.088×** | 610.4 | 516.2 | 516.2 / 0.0 | **1548.7** | 1548.7 | 1.000× | 10.606411 |
| `adacode`（同步） | 838.2 | 836.5 / 841.6 | +33.81% | 1.00× | 606.4 | 505.7 | 64.2 / 441.5 | 2076.7 | 1517.1 | **1.369×** | 10.606411 |
| `async_adacode` | **649.1** | 648.8 / 649.8 | **+3.63%** | **1.291×** | **606.4** | **453.3** | 252.2 / 227.9 | **1548.7** | **1262.6** | 1.227× | 10.606411 |

### 4.2 调度与内存遥测拆解及前后轮对比（vs `5674fec`）

| Mode | Packed / Unpacked | Dedup Hits (免除流量) | Staging Pool Hits / Misses | BP Waits | H2D Overlap Hits | Prefetch Hit Rate | Deadline Wait (ms) | Arena Payload / Committed Peak (MiB) | Encode Bypass | Enc / Dec CPU 时间 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `raw` | 342 / 342 | 0 | — | 0 | 0 | — | 0.0 | — | 0 | 0.0 / 0.0 |
| `async_raw` | 342 / 342 | **111** (`528.0 MiB`) | 231 / 77 (`75.0%`) | 0 | **150** | **80.5%** | **0.12** | — | 0 | 0.0 / 0.0 |
| `adacode` | 342 / 342 | 0 | — | 0 | 0 | — | 0.0 | — | 0 | 408.1 / 320.6 |
| `async_adacode` | 342 / 342 | **111** (`528.0 MiB`) | **385 / 54 (`87.7%`)** | **89** | **88** | **55.4%** | **140.60** | **230.70 / 264.00** (0 overflows) | 50 | **239.4 / 193.4** |

**收口修复前后对照（`async_adacode`，同负载 Colab T4）**：

| 指标 | 修改前（`5674fec`） | 修改后（本轮） | 变化与根因 |
|---|---:|---:|---|
| 同步 `adacode` Enc / Dec 时间 (ms) | 422.1 / 390.6 | **408.1 / 320.6** | 解码 **`-17.9%`**（关闭 NT Store 避免 WC flush） |
| 异步 `async_adacode` Enc / Dec 时间 (ms) | 365.0 / 211.2 | **239.4 / 193.4** | 编码 **`-34.4%`**、解码 **`-8.4%`**（非 NT + 老张量优先调度） |
| `prefetch_hit_rate` | 49.8% (`115/231`) | **55.4% (`128/231`)** | **`+5.6 pp`**，H2D 重叠命中 `79 → 88` |
| `deadline_wait` (ms) | 159.03 | **140.60** | **`-11.6%`** |
| `staging_backpressure_waits` | 106 | **89** | **`-16.0%`**（优先释放老编码槽位，缓解 FIFO reaper 阻塞） |
| `arena_peak_payload_bytes` (MiB) | 350.17 | **230.70** | **`-34.1%`**（冷采样种子消除首次过度预留） |
| **`arena_peak_committed_bytes` (MiB)** | 448.00 | **264.00** | **`-41.1%`**（`16 MiB` 分片 + 精确大块 + 空 chunk 回收，提交冗余仅 `+14.4%`） |
| 相对 `resident` 开销 | +3.51% (`615.3 vs 594.5`) | **+3.63% (`649.1 vs 626.4`)** | 两次 VM 基础算力差 ~5%，均保持快于同步 `raw`（`-6.89%`） |

> 注：本轮 JSON `config` 中已完整记录 `staging_budget_mib=256.0`、`use_nt_stores=false`、`dedup_storage=true`、`enable_event_timing=false`，可独立核验。

---

## 5. Phase 1 方案 I：单卡 1F1B 非 LIFO 流水线实测与紧死线三路准入验证

通过 [run_1f1b_offload_bench.py](../scripts/run_1f1b_offload_bench.py) 构造 4 阶段、8 微批次（`layers_per_stage=2, batch_size=4, seq_len=128, hidden_size=512, warmup=1, steps=2, staging_budget_mib=128`）真 Autograd 非 LIFO 调度验证：

### 5.1 常规基线（`--raw-quota-mib 64 --slack-ms 2.0`，归档于 [phase1_colab_t4_1f1b.json](phase1_colab_t4_1f1b.json)）

| Mode | Step Mean (ms) | 相对 `5674fec` | GPU Peak (MiB) | Host Peak (MiB) | Arena Payload / Committed (MiB) | Staging Hits | CR | Dedup Hits | Admit `(C / R / BP)` | Cal Hits / Misses | Loss Δ |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| `resident` | 219.6 | +3.8% | 239.94 | 0.00 | 0.00 / 0.00 | 0 | 1.000× | 0 | 0 / 0 / 0 | 0 / 0 | 0.0 |
| `raw` | **299.3** | **-23.7%** | 130.36 | 127.62 | 0.00 / 0.00 | **1113** | 1.000× | 400 | 0 / 0 / 0 | 0 / 0 | **0.0** |
| `adacode_strict` | **404.9** | **-11.4%** | 130.36 | 104.85 | **84.75 / 96.00** | **1978** | **1.394×** | 400 | **528 / 0 / 0** | 0 / 0 | **0.0** |
| `adacode_deadline` | **397.4** | **-7.9%** | 130.36 | **103.58** | **84.75 / 96.00** | **1978** | **1.394×** | 400 | **528 / 0 / 0** | **528 / 0 (100%)** | **0.0** |

- **统计与校准修复闭环**：修复 `site_key`（改用组内序号 `group_ordinal`）与 `reset_measurements()` 后，`adacode_deadline` 跨步查找 **528 / 528 全部命中（0 misses）**；`admit` 计数严格对齐 2 个测量步（`528`，不再混入 warmup 步的 264 次）；`arena_peak_payload_bytes` 与 `staging_pool_hits` 已正常快照输出（`84.75 MiB` / `1978`）。
- **物理提交收窄**：`16 MiB` Arena chunk 使 `96.00 MiB` 物理提交即承载 `84.75 MiB` 压缩峰值（冗余仅 `+13.3%`，远低于 5070 Ti 之前 64 MiB chunk 下的 `128 MiB / +56.7%`）。

### 5.2 紧死线三路准入真机实证（`--mode resident,adacode_deadline --raw-quota-mib 8 --slack-ms 0.05`）

为验证修复后的 `WarmupCalibrationTable` 与 `DeadlineAdmitController` 在真实 CUDA 上确实触发三路分流，在 T4 上加跑紧死线压测档（其余模型与步数参数同上）：

| Mode | Step Mean (ms) | GPU Peak (MiB) | Host Peak (MiB) | Pinned / Comp Peak (MiB) | Arena Payload / Committed (MiB) | CR | Cal Hits / Misses | Admit `(C / R / BP)` | Loss Δ |
|---|---:|---:|---:|---|---|---:|---|---|---:|
| `resident` | 219.5 | 239.94 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 1.000× | 0 / 0 | 0 / 0 / 0 | 0.0 |
| `adacode_deadline` | 478.7 | **130.36** | **104.68** | 44.62 / 77.36 | 85.45 / 96.00 | **1.369×** | **528 / 0 (100%)** | **0 / 34 / 494** | **0.0** |

- **实证结论**：在 `slack = 0.05 ms` 约束下，全部 528 个可编码张量均命中 warmup 校准表；系统按预测还原时间率先将 **`34` 个张量路由至 `raw_pinned`** 直存区（填满 `8 MiB` 配额边界），随后对其余 **`494` 个张量触发 `backpressure_compress`** 回退压缩落盘，全程保持 `loss_delta == 0.0` 与 `packed == unpacked == 1248`。

---

## 6. 收尾闭环状态与本地 5070 Ti 复测清单

### 6.1 `5674fec` 报告遗留项已全部关闭

1. ~~Notebook 末格读取字段名~~：已在 `eff6f3e` 修正 [phase0_adacode_colab.ipynb](../notebooks/phase0_adacode_colab.ipynb)。
2. ~~`ChunkCodecSession.close()` 统计快照顺序~~：已在 `eff6f3e` 修正 [run_1f1b_offload_bench.py](../scripts/run_1f1b_offload_bench.py)，并同步修复 `admit` 重置与 `site_key` 跨步未命中缺陷。
3. **本轮验证新增关闭项**：默认关闭多线程劣化的 `use_nt_stores`、修复 `AsyncCudaAdaCodeOffload` 编码优先级方向与 `encode_done.set()` 并发竞态、实现 `SharedArenaPool` 采样冷预留 + 空 chunk 回收。

### 6.2 本地 9800X3D + RTX 5070 Ti 终验建议命令

本地更新代码并重新编译 C++（`cmake --build native/build -j --target act_codec_shared test_adacode test_runtime bench_phase0`）后，可按以下三条命令一次性完成 5070 Ti Phase 0 最终闭环验收：

```bash
# 1) C++ 内核微基准（含 192 MiB L3 溢出点与非 NT Store_Sync）
./native/build/bench_phase0 | tee docs/phase0_wsl_5070ti_bench.txt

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
