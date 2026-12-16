# Phase 0 C++17 主机引擎 + Phase 1 1F1B 与大激活综合评测报告

> **核心结论速览**：
> 1. **C++17 Zero-Copy 内核与 HostStore 跨平台全面达标**：在收口提交 `6ebc4c0` 上默认关闭多线程劣化项 `use_nt_stores` 并将 `SharedArenaPool` 默认分块收敛为 `16 MiB` + 采样冷预留后，9800X3D（`x86-AVX2` 8 核）48 MiB `ZeroCopy_1P` 达 **`62.88 GB/s`**、`Dec_1P` 达 **`83.27 GB/s`**（单核 `15.55–18.41 GB/s`），`Store_Sync` 从旧 NT 基线 `29.76 GB/s` 跃升至 **`40.97 GB/s`（`+37.7%`）**，新增 `192 MiB` L3 溢出点 8T `Store_Sync` 达 **`25.87 GB/s`**（`ZeroCopy_NT` **`31.18 GB/s`**）；Apple M5（`ARM64-NEON`）`192 MiB` 4T 编码达 **`36.60 GB/s`**、8T 解压 **`66.10 GB/s`**（48 MiB）；Colab T4（2 vCPU）`Store_Sync` 在关闭 NT 后提速 **`+31%–33%`**（`5.39–5.88 GB/s`）。
> 2. **S2 大激活（`16L, B=16, S=1024, H=1536`）端到端加速 `10.0×–12.6×` 并守住锁页与 Arena 双红线**：在 `6ebc4c0` 同口径（`warmup=2, steps=5`）独立子进程终验中，`async_adacode` 默认非 NT 达 **`0.972 s/step`**（快于同口径 `raw` **`0.990 s/step`**，`10.0×` 于旧 `9.744 s`），显式开启 `--use-nt-stores` 消除 `>96 MiB L3` 写分配 RFO 后进一步压至 **`0.775 s/step`**（**`12.6×`** 于旧基线、反超 `raw` **`-21.7%`**），同时将 GPU 峰值显存压低 **`75.6%–76.1%`**（`9330.6 → 2229.7–2277.2 MiB`）、`arena_peak_committed_bytes` 骤降 **`-24.7%`**（`7372.0 → 5553.0 MiB`，冗余仅 `+2.1%`）、锁页驻留 **`1490.1 MiB`**（对比 `raw` `10546.3 MiB`）、压缩比 **`1.403×`**。在 S3-A `L=24` 16 GB 物理显存越界悬崖上，`raw --pin-memory` 因逼近 WSL2 `16.50 GiB` 上限挂死，唯有 `async_adacode` 将显存拉回物理显存内（`16802.2 → 10138.9 MiB`）且全程 `loss_delta == 0.0`。
> 3. **Colab T4 与本地 9800X3D + RTX 5070 Ti 双平台实证 Phase 1 1F1B 100% 校准命中与三路准入**：在收口提交 `6ebc4c0` 上，5070 Ti 1F1B（`P=4, M=8`）跨步校准同样实现 **`528 / 528`（`100%`）命中**、`arena_peak_committed_bytes` 从 `128.00 MiB` 降至 **`96.00 MiB`（`-25.0%`）**，并在紧死线（`slack=0.05 ms, raw_quota=8 MiB`）下真机实证 `(compress: 247, raw_pinned: 22, backpressure_compress: 259)` 完整三路分流（`loss_delta == 0.0`），与 Colab T4（`c1506d9`）形成跨硬件闭环。
> 4. **Megatron-Core FGAO 免 TE 接缝冒烟跑通**：[`run_megatron_fgao_seam_smoke.py`](../../scripts/run_megatron_fgao_seam_smoke.py) 已脱离 TransformerEngine 源码编译直接驱动真实 `PipelineOffloadManager` / `ChunkOffloadHandler`（`6ebc4c0` 复验：`resident 836.6 MiB → fgao 576.4 MiB`，`loss_delta == 0.0`，`PASS`），Phase 0 准出全项达标、可正式推进 Phase 1。
> 5. **Phase 1 P1-A（真实 `Megatron-Core 0.20.1` FGAO 双方法接缝）+ P1-B（自适应 `nt_store_policy`）+ 预取与 H2D 限深优化在 Colab T4 实机闭合**：[`MegatronFGAOAdaCodeAdapter`](../../src/act_cpu_offload/offload/megatron_fgao.py) 以可逆补丁挂载真实 `ChunkOffloadHandler`（不修改 `schedules.py`、无需源码编译 TE）；C++17 运行时将 `use_nt_stores` 升级为三态 `nt_store_policy ∈ {auto, off, on}`（结合 `detect_host_llc_bytes()` 自动识别 T4 `38.5 MiB` L3 / M5 `16 MiB` L2 与 `effective_workers > 2` 门槛，在 2 vCPU T4 上自动回避 NT 劣化并保留 `on` 手动路由能力）。完成 `prefetch_depth=6`、分层 speculative headroom（`0.15/0.25/0.40`）与 `_pace_inflight_h2d(0.35)` 优化后，Colab T4 实测真实 `megatron-core==0.20.1`：**Dense（`L=12, B=8, S=512, H=1024, M=1`）** 预取命中率由 `11.6%–18.7%` 跃升至 **`88.2%–100.0%`（有效命中率 `100.0%`）**，`deadline_wait` 骤降 **`83.7%–100.0%`**（`0.358 s` / **`0.000 s`**），GPU 峰值 `-56.2%`（`2009.16 → 880.56 MiB`）、Host 峰值 `-27.6%`（`1776.00 → 1285.12 MiB`）、锁页峰值 **`-71.2%`（`1776.00 → 512.00 MiB`）**、CR `1.428×` / `1.296×`；**MoE + 1F1B（`L=6, B=4, S=512, H=1024, M=4`）** 预取命中率由 `18.9%–29.8%` 跃升至 **`85.2%–85.3%`（有效命中率 `99.6%–99.7%`）**，`deadline_wait` 下降 **`85.0% / 88.2%`**，锁页峰值 `-51.5%`（`1056.00 → 512.00 MiB`），CR `1.430×` / `1.417×`，`fgao_adacode_strict` 步时逼近原生 FGAO（`2147.29 ms` vs `2114.22 ms`，仅 **`+1.56%`**），全实验 `0` Arena 溢出且 `loss_delta == 0.0`。
> 6. **本地 9800X3D + RTX 5070 Ti（WSL2, `megatron-core==0.20.1`）全尺寸 Phase 1 闭环与三轮迭代优化完成**：经过三轮实机剖面优化——双端合并连续锁页 Arena（`staging_pool_misses: 44–93 → 1`、`arena_overflow_count = 0`）、C++ `SliceScratch` 复用池 + `2 MiB` 切片 + `wait_next_encode` 乱序收割、`_decode_pool` 限流至 4 线程、32 MiB 组内早期 D2H flush 与同事件批量 H2D 释放、Warmup 校准防毒化（`100%` 命中）以及 `_RawOffloadPeakObserver` 补齐 MoE `use_cpu_pool=False` 非池化锁页计量——在 **RTX 5070 Ti** 达成全规模验证：① **S2 `nt_store_policy=auto`**（`750.90 ms, p50=729.21 ms`）相比 `off`（`937.06 ms, p50=949.70 ms`）提速 **`-19.9%`**（p50 `-23.2%`）并优于 `on`（`795.04 ms`）；② **Megatron Dense S2（`16L, B=8, S=1024, H=1536, M=1`）** GPU 峰值 **`-64.3%`**（`7234.56 → 2583.86–2584.36 MiB`）、Host 峰值 **`-28.2%`**（`6768.00 → 4861.89 MiB`）、锁页 **`-77.3%`**（`6768.00 → 1536.00 MiB`），`nt=auto` 较 `nt=off` 快 **`-13.6% / -15.0%`**（`673.43 / 588.97 ms` vs `779.27 / 692.75 ms`）；③ **MoE+1F1B（`8L, M=4, wmbs=2, staging=768 MiB`）** 步时较 R1 下降 **`-26.5% / -22.6%`**（`1399.65 / 1203.38 → 1028.34 / 931.50 ms`, p50 `890.53 ms`），对比修正后真实 `fgao_raw`（`3888.00` 池化 + `1170.00` 非池化 = **`5058.00 MiB`**，同活峰值 `4815.00 MiB`）实现 Host **`-27.4% / -28.4%`** 与锁页 **`-84.9%`**（`762.00–765.00 MiB`）；④ **大规模 MoE+1F1B（`10L, M=6, wmbs=3, staging=1024 MiB`）** GPU 峰值 **`-74.3%`**（`9255.74 → 2374.24–2375.11 MiB`），对比修正后真实 `fgao_raw`（`7290.00` 池化 + `2262.00` 非池化 = **`9552.00 MiB`**，同活峰值 `9309.00 MiB`）实现 Host **`-28.4%`**（`6842.83 MiB`）与锁页 **`-89.3%`**（`1020.00–1023.00 MiB`），`fgao_adacode_deadline` 步时落在 8 核编解码屋顶线 **`0.96×–1.14×`** 区间，全程 **`loss_delta == 0.0`**。

---

## 1. 测试版本口径、Phase 0 收口修复与正确性校验

### 1.1 软硬件环境与版本归属说明

为避免跨版本数字混淆，本文显式区分 **Phase 0 收口后（`c1506d9` / `6ebc4c0`）**、**Phase 1 P1-A / P1-B（`megatron-core==0.20.1` + 自适应 NT-Store 与预取优化）** 与 **收口前历史基线（`eb373bf` / `521198c`）** 的实测来源：

| 平台 | 代码版本 | GPU / 驱动 / PyTorch | 主机 CPU / 内存 / SIMD | 对应章节与归档 |
|---|---|---|---|---|
| **Google Colab `Tesla T4`** | **`c1506d9`（Phase 0 收口）+ Phase 1 P1-A/P1-B** | Tesla T4 (`15,360 MiB`, `sm_75`, `580.82.07`), `PyTorch 2.14.1+cu130`, `megatron-core==0.20.1`, `bf16=native` | Intel Xeon 2.00 GHz, **2 vCPU**, `38.5 MiB` L3, `12 GiB` Host RAM, `x86-AVX2` | §2.1, §3.1, §4.1, §4.4 |
| **本地 Apple M5** | **`c1506d9`（Phase 0 收口）+ Phase 1 P1-A/P1-B** | 无 NVIDIA GPU（仅 CPU/Python 回归与 `simulated` 生命周期） | Apple M5, **10 核**, `16 MiB` L2, `ARM64-NEON` | §1.3, §2.1 |
| **本地 WSL2 `RTX 5070 Ti`** | **`6ebc4c0`（Phase 0 收口）+ Phase 1 R2/R3 迭代优化终验完成**（S3-A 沿用 `521198c`） | RTX 5070 Ti (`16,303 MiB`, `621.24`), `PyTorch 2.11.0+cu128`, `megatron-core==0.20.1`, `bf16=native` | AMD Ryzen 7 9800X3D（WSL2 **8 逻辑核**）, `96 MiB` L3, `22 GiB` RAM（`6 GiB` Swap，锁页上限 `16.50 GiB`）, `x86-AVX2` | §2.2, §3.1, §3.2, §4.2, §4.3, **§4.5** |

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

- **本地 9800X3D + RTX 5070 Ti（`6ebc4c0` Phase 0 → Phase 1 R2/R3 终验）**：
  - Phase 0（`6ebc4c0`）：`./native/build/test_adacode`、`./native/build/test_runtime` 全过；`unittest` **`63/63` 通过（`3.836 s`，0 跳过）**；
  - Phase 1（R2/R3 终验，含 `SliceScratch` 复用池、`wait_next_encode` 乱序收割、双端合并锁页 Arena 与 `_RawOffloadPeakObserver`）：`./native/build/test_adacode`（`x86-AVX2`，含逐字节等价校验）与 `./native/build/test_runtime`（新增 Test 5 覆盖 `SliceScratch` 池、`wait_next_encode` 与 `cancel_job`）全过；`bench_phase0`（`hw_threads=8, llc_mib=96`，[phase1_wsl_5070ti_bench_phase0.txt](../benchmarks/phase1_wsl_5070ti_bench_phase0.txt)）`9/9` 行 `BitExact=PASS`；`PYTHONPATH=src results/wsl5070/env/bin/python -m unittest discover -s tests -v` **`76/76` 全部通过（0 跳过）**；真实 `megatron-core==0.20.1` 全尺寸 Dense S2（`825/825`）、MoE+1F1B `8L M=4`（`1488/1488`）与 Large MoE+1F1B `10L M=6`（`2832/2832`）均满足 `packed_tensors == unpacked_tensors`、`arena_overflow_count == 0`、`staging_pool_misses == 1` 与 **`loss_delta_vs_resident == 0.0`**。
- **Colab `Tesla T4`（Phase 0 `c1506d9` → Phase 1 P1-A/P1-B 终验）**：
  - Phase 0（`c1506d9`）：`test_adacode`、`test_runtime` 与 `unittest` **`64/64` 通过（`6.470 s`，0 跳过）**；
  - Phase 1（P1-A/P1-B + 预取优化）：`test_adacode`（`x86-AVX2`）、`test_runtime`（含 `detect_host_llc_bytes()` 与 `NtStorePolicy::Auto` 路由）与 `bench_phase0`（`hw_threads=2, llc_mib=38`，6/6 `BitExact=PASS`，归档于 [phase1_colab_t4_bench_phase0.txt](../benchmarks/phase1_colab_t4_bench_phase0.txt)）全过；`PYTHONPATH=src python3 -m unittest discover -s tests -v` 扩展至 **`74/74` 全部通过（`29.785 s`，0 跳过）**；免 TE 接缝冒烟 `run_megatron_fgao_seam_smoke.py`（`L=8, B=4, S=512, H=1024`）在 T4 上实测 `resident 561.05 ms / 836.6 MiB` vs `fgao 569.51 ms / 576.4 MiB`（`616.2 MiB` offloaded，`loss_delta == 0.0`，`PASS`）。
- **本地 Apple M5（Phase 0 `c1506d9` → Phase 1 P1-A/P1-B 终验）**：
  - Phase 1：`test_adacode`（`ARM64-NEON`）、`test_runtime` 与 `bench_phase0`（`hw_threads=10, llc_mib=16`，9/9 `BitExact=PASS`）全过；`unittest` `74` 项中 **`72` 项通过（2 项 CUDA 用例按设计跳过）**，其中紧 staging 复现（`L=12, B=4, S=128, H=256, staging=1 MiB`）`1.921 s` 完成、命中率 `72.7%`、`loss_delta == 0.0`。
- **全实验不变量**：T4 与 5070 Ti 全部模式均满足 `packed_tensors == unpacked_tensors`（Phase 0 5 模式小负载 `342/342`、S2 `750/750`、1F1B `1248/1248`；Phase 1 Megatron FGAO Dense `363/363`、MoE+1F1B `736/736`）、8 类合成算子回放 `8/8 bit_exact=true`（`rmsnorm 1.456×`、`qkv_proj 1.435×`、`mlp_up 1.430×`、`swiglu 1.395×`、`moe_expert 1.376×`、`residual_add 1.330×`、`relu_sparse 1.244×`、`incompressible_noise 1.000×`），且同规模全部模式 **`loss_delta_vs_resident == 0.0`**。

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

### 2.2 9800X3D（`x86-AVX2`, 8 逻辑核）收口后微基准（归档于 [phase0_wsl_5070ti_bench.txt](../benchmarks/phase0_wsl_5070ti_bench.txt)，`6ebc4c0`）

| Size (MiB) | Threads | CAPI_2Pass | ZeroCopy_1P | ZeroCopy_NT | Dec_1P | Dec_NT | Store_Sync（非 NT） | BitExact |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8 | 1 | 5.56 GB/s | 17.01 GB/s | **17.20 GB/s** | 18.41 GB/s | **19.92 GB/s** | 17.42 GB/s | PASS |
| 8 | 4 | 12.70 GB/s | **33.36 GB/s** | 23.10 GB/s | **33.55 GB/s** | 22.93 GB/s | **32.48 GB/s** | PASS |
| 8 | 8 | 16.98 GB/s | **39.04 GB/s** | 28.09 GB/s | **44.09 GB/s** | 23.81 GB/s | **30.45 GB/s** | PASS |
| 48 | 1 | 5.77 GB/s | 15.55 GB/s | **17.26 GB/s** | 17.44 GB/s | **19.71 GB/s** | 16.23 GB/s | PASS |
| 48 | 4 | 18.24 GB/s | **44.99 GB/s** | 28.22 GB/s | **51.99 GB/s** | 26.88 GB/s | **40.10 GB/s** | PASS |
| 48 | 8 | 29.60 GB/s | **62.88 GB/s** | 37.42 GB/s | **83.27 GB/s** | 28.35 GB/s | **40.97 GB/s** | PASS |
| 192 | 1 | 5.62 GB/s | 14.54 GB/s | **15.95 GB/s** | 16.25 GB/s | **19.41 GB/s** | 15.08 GB/s | PASS |
| 192 | 4 | 14.76 GB/s | 25.72 GB/s | **27.97 GB/s** | 23.14 GB/s | **26.00 GB/s** | 26.51 GB/s | PASS |
| 192 | 8 | 18.57 GB/s | 26.25 GB/s | **31.18 GB/s** | 24.29 GB/s | **25.76 GB/s** | 25.87 GB/s | PASS |

- **全面超越 Phase 0 Gate 3a 门槛**：单核达 `14.54–18.41 GB/s`（超出设计文档 `2.5–3.5 GB/s/core` 门槛 **`4×–6×`**），48 MiB 8 核聚合编码 **`62.88 GB/s`**、解码 **`83.27 GB/s`**（触及双通道 DDR5 `65–85 GB/s` 带宽上限），在 `192 MiB`（击穿 9800X3D `96 MiB` L3 缓存）下 8T `Store_Sync` 仍达 **`25.87 GB/s`**（`3.23 GB/s/core`）、`ZeroCopy_1P` 达 **`26.25 GB/s`**（超过 Gate 3a `>= 20–24 GB/s` 门槛）。
- **LLC 驻留与溢出场景下的 NT Store 交叉规律**：
  - **L3 驻留区（`8 / 48 MiB <= 96 MiB` L3）**：多线程 NT Store 因 Write-Combining 缓冲争用严重劣化（48 MiB 8T 下 `ZeroCopy_NT` `37.42` vs `ZeroCopy_1P` `62.88 GB/s`，`Dec_NT` `28.35` vs `Dec_1P` `83.27 GB/s`）；将 `use_nt_stores` 默认改为 `False` 后，`Store_Sync` 在 48 MiB 4T/8T 分别从旧版 `29.50 / 29.76 GB/s` 跃升至 **`40.10 / 40.97 GB/s`（`+35.9% / +37.7%`）**；
  - **L3 溢出区（`192 MiB > 96 MiB` L3）**：常规写入无法留在 L3、触发 x86 DRAM Write-Allocate (RFO)，`ZeroCopy_NT`（`31.18 GB/s`）与 `Dec_NT`（`25.76 GB/s`）反而反超 `ZeroCopy_1P`（`26.25 GB/s`）与 `Dec_1P`（`24.29 GB/s`），为 §3.2 S2 流式大张量开启 `--use-nt-stores` 提供了直接物理依据。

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

#### B. RTX 5070 Ti（`6ebc4c0` 收口后终验，归档于 [phase0_wsl_5070ti_cuda_offload.json](../benchmarks/phase0_wsl_5070ti_cuda_offload.json) / [HTML](../benchmarks/phase0_wsl_5070ti_cuda_offload.html)）与跨硬件外推边界

| Mode | Step Mean (ms) | p50 / p95 (ms) | 相对 `resident` | GPU Peak (MiB) | Host Peak (MiB) | Pinned / Comp Peak (MiB) | CR | 预取命中 / Deadline Wait | Enc / Dec CPU (ms) |
|---|---:|---:|---:|---:|---:|---|---:|---|---|
| `resident` | **29.2** | 31.2 / 31.6 | 1.000× | 876.5 | 0.0 | 0.0 / 0.0 | 1.000× | — | 0.0 / 0.0 |
| `raw` | 92.9 | 92.7 / 96.6 | +218.3% | 606.4 | 692.2 | 692.2 / 0.0 | 1.000× | — | 0.0 / 0.0 |
| `async_raw` | **53.1** | 49.0 / 60.3 | **+81.8%** | 610.4 | 516.2 | 516.2 / 0.0 | 1.000× | **80.5%** / 0.05 ms | 0.0 / 0.0 |
| `adacode` | 198.3 | 197.0 / 209.1 | +579.2% | 606.4 | 505.7 | 64.2 / 441.5 | **1.369×** | — | 156.0 / 119.4 |
| `async_adacode` | **87.7** | 85.7 / 92.2 | **+200.4%** | 610.4 | **414.1** | 172.2 / 337.6 | **1.375×** | **61.0%** / 56.07 ms | 116.9 / 104.4 |

- **收口优化在 5070 Ti 小模型上的直接收益（vs `eb373bf`）**：`async_adacode` 满足 `peak_pinned_bytes = 172.2 MiB <= 256 MiB`（较收口前 `236.2 MiB` 下降 **`27.1%`**）、`arena_peak_committed_bytes` 从 **`448.00 MiB` 降至 `380.00 MiB`（`-15.2%`，0 溢出）**、`peak_host_bytes` 降至 `414.1 MiB`、`staging_backpressure_waits` 从 `3` 降为 **`0`**、`dedup` 稳定免除 `111` 次重复保存，且相比同步 `adacode` 提速 **`2.26×`**（快于同步 `raw` `92.9 ms`）。
- **外推边界结论**：5070 Ti 在小模型上 `resident` 比 T4 快 **`21.5×`**（`29.2 ms` vs `626.4 ms`），而 PCIe/DDR5 绝对带宽未放大，因此**T4 上「步时逼近全驻留（`+3.63%`）」不可外推到小玩具负载的高端 GPU**；但在高算力卡上，8 核主机消化了绝大部分前向编码积压（旁路从 T4 `47–50` 次降至 **`4`** 次、`BP waits` 降至 **`0`**、`CR` 回升至 **`1.375×`**）。因此**高端卡必须用 S2/S3 等显存主导负载而非小模型来评估价值**。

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
| **S2 Phase 0（`eb373bf`, `steps=3`）** | `async_adacode` (`4×8`, 有界 `1536 MiB`, 旧默认 `nt=true`) | 827.0 (`11.8×`↑) | 2277.7 | -75.6% | 6125.8 (`-41.9%` vs raw) | 1489.5 | 1.403× | 52.8% / 284 bp | [s2_5070ti_baseline.json](../benchmarks/s2_5070ti_baseline.json) |
| **S2 终验同口径（`6ebc4c0`, `warmup=2, steps=5`）** | `resident` | **517.6** | 9330.6 | — | 0.0 | 0.0 | 1.000× | — | [s2_5070ti_phase0_rerun.json](../benchmarks/s2_5070ti_phase0_rerun.json) |
| **S2 终验同口径（`6ebc4c0`, `warmup=2, steps=5`）** | `raw`（同步） | **989.6** | 2230.2 | **-76.1%** | 10546.3 | 10546.3 | 1.000× | — | [s2_5070ti_phase0_rerun.json](../benchmarks/s2_5070ti_phase0_rerun.json) |
| **S2 终验同口径（`6ebc4c0`, `warmup=2, steps=5`）** | **`async_adacode`（默认 `nt=false`, 有界 `1536 MiB`）** | **972.3** (`10.0×`↑, `-1.8%` vs raw) | **2229.7** | **-76.1%** | **6049.1** (`-42.6%` vs raw) | **1490.1** (`<=1536`) | **1.403×** | **42.8%** / 531 bp (0 bypass) | [s2_5070ti_phase0_rerun.json](../benchmarks/s2_5070ti_phase0_rerun.json) |
| **S2 终验对照（`6ebc4c0`, `warmup=2, steps=5`）** | **`async_adacode`（`--use-nt-stores`, 有界 `1536 MiB`）** | **775.3** (`12.6×`↑, **`-21.7%` vs raw**) | **2277.2** | **-75.6%** | **6049.1** (`-42.6%` vs raw) | **1490.1** (`<=1536`) | **1.403×** | **44.6%** / 439 bp (0 bypass) | [s2_5070ti_phase0_rerun_nt.json](../benchmarks/s2_5070ti_phase0_rerun_nt.json) |

- **Phase 0 收口与同口径终验闭环**：
  - 消除 Python GIL 拷贝、2-Pass `prior=nullptr` 扫描并引入 `SharedArenaPool`、`PinnedStagingPool` 与 `StorageWeakRef` 去重（5 步免除 `12800.0 MiB` = **`2.50 GiB/step`** 重复流量）后，同口径 `6ebc4c0` S2 `async_adacode` 的 `arena_peak_committed_bytes` 从收口前 `eb373bf` 的 **`7372.0 MiB` 骤降至 `5553.0 MiB`（`-24.7%` / `-1819 MiB`，`payload=5437.5 MiB` 冗余仅 `+2.1%`，`0` 溢出）**，`peak_host_bytes` 稳定降至 **`6049.1 MiB`**（`-42.6%` vs `raw` `10546.3 MiB`），`peak_pinned_bytes` 严格守在 **`1490.1 MiB <= 1536 MiB`**（`raw` 的 `14.1%`），且每步编码时间从 `1.527 s/step` 降至 **`0.437–0.567 s/step`**。
  - **LLC 溢出场景的 `--use-nt-stores` 性能收益与后续自适应**：S2 每步流式读写 `7.80 GiB`（包含 `48 MiB` 与 `192 MiB` 张量），远超 9800X3D `96 MiB` L3 缓存。默认 `nt=false` 时 5 步均值 **`972.3 ms/step`**（已快于同口径 `raw` `989.6 ms/step`）；在同提交同参数下仅打开 `--use-nt-stores` 消除 DRAM RFO 写分配后，`decode_time_s` 下降 `31.8%`（`3.088 → 2.105 s`）、`encode_time_s` 下降 `22.9%`（`2.835 → 2.185 s`），端到端步时进一步降至 **`775.3 ms/step`**（`p50=782.1 / p95=789.2 ms`，比同口径 `raw` 快 **`21.7%`**、比旧基线 `9744.0 ms` 提速 **`12.6×`**）。由于小/中张量（`<=48 MiB`）更适合普通写而 `>LLC` 大张量适合 NT Store，后续 Phase 1/2 可将 `use_nt_stores` 升级为按工作集/张量尺寸自动切换。
  - **编码队列统计口径说明**：收口修复 `score = -rec.index` 将编码调度从 LIFO 切为最老先出（FIFO），因此 `encode_queue_wait_s` 从旧 LIFO 抢占导致的假低值（`0.187 s`）显式反映为排队等待（`18.662 s` / `13.698 s`），而实际每步纯编码耗时反而下降了 **`2.7×–3.5×`**。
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

### 4.2 RTX 5070 Ti 收口后 1F1B 终验（`6ebc4c0`：`P=4, M=8, layers_per_stage=2, B=4, S=128, H=512, warmup=1, steps=2, budget=128 MiB`）

常规档（`--raw-quota-mib 64 --slack-ms 2.0`，归档于 [phase1_wsl_5070ti_1f1b.json](../benchmarks/phase1_wsl_5070ti_1f1b.json)）与紧死线三路准入终验档（`--raw-quota-mib 8 --slack-ms 0.05`，本地 `results/phase1_wsl_5070ti_1f1b_tight_slack.json`）结果如下：

| 压测档位 | Mode | Step Mean (ms) | GPU Peak (MiB) | Host Peak (MiB) | Arena Payload / Committed (MiB) | CR | Dedup Hits | Cal Hits / Misses | Admit `(C / R / BP)` | Loss Δ |
|---|---|---:|---:|---:|---|---:|---:|---|---|---:|
| **常规 (`slack=2.0`)** | `resident` | **142.9** | 239.94 | 0.00 | 0.00 / 0.00 | 1.000× | 0 | 0 / 0 | 0 / 0 / 0 | 0.0 |
| **常规 (`slack=2.0`)** | `raw` | **200.4** | 130.36 | 127.62 | 0.00 / 0.00 | 1.000× | 400 | 0 / 0 | 0 / 0 / 0 | **0.0** |
| **常规 (`slack=2.0`)** | `adacode_strict` | **373.5** | 130.36 | **103.59** | **81.23 / 96.00** | **1.394×** | 400 | 0 / 0 | **528 / 0 / 0** | **0.0** |
| **常规 (`slack=2.0`)** | `adacode_deadline` | **390.6** | 130.36 | **103.59** | **84.40 / 96.00** | **1.394×** | 400 | **528 / 0 (100%)** | **528 / 0 / 0** | **0.0** |
| **紧死线 (`slack=0.05`)** | `resident` | 141.5 | 239.94 | 0.00 | 0.00 / 0.00 | 1.000× | 0 | 0 / 0 | 0 / 0 / 0 | 0.0 |
| **紧死线 (`slack=0.05`)** | `raw` | 207.0 | 130.36 | 127.62 | 0.00 / 0.00 | 1.000× | 400 | 0 / 0 | 0 / 0 / 0 | **0.0** |
| **紧死线 (`slack=0.05`)** | `adacode_strict` | 353.9 | 130.36 | 103.58 | 83.00 / 96.00 | **1.394×** | 400 | 0 / 0 | 528 / 0 / 0 | **0.0** |
| **紧死线 (`slack=0.05`)** | `adacode_deadline` | 393.8 | **130.36** | **104.63** | **81.58 / 96.00** | **1.372×** | 400 | **528 / 0 (100%)** | **247 / 22 / 259** | **0.0** |

- **跨步校准与内存提交收口完全闭合**：在 9800X3D + RTX 5070 Ti 上，`adacode_deadline` 跨步查找同样达到 **528 / 528（`100%`）命中**、`admit` 总数严格等于 `528`（消除收口前 `eb373bf` 混入 warmup 的 `792` 计数偏差），`arena_peak_committed_bytes` 从 `128.00 MiB` 降至 **`96.00 MiB`（`-25.0%`）**。
- **9800X3D 真机三路准入实证**：即便 9800X3D 编解码仅耗时 `~42–46 ms`（较 T4 快 ~`4×–5×`），在 `slack = 0.05 ms, raw_quota = 8 MiB` 紧约束下依然精确触发了全部三条准入路径——**`247` 个张量压缩、`22` 个张量路由至 `raw_pinned`、`259` 个张量在 `raw_quota` 写满后走 `backpressure_compress`**，且 `loss_delta == 0.0`。此外 `bs=4, hidden=512` 在 `P=4×M=8` 下产生 32 次微小的 chunk boundary，软件固定调度开销占比被放大，属于小模型垫片边界；Phase 1 下一步将挂载至 Megatron 真实大张量（`>= 1M` 元素）进一步验证真实收益。

### 4.3 Megatron-Core `0.20.1` 免 TE FGAO 接缝冒烟验证

如 [megatron_adacode_integration.md §4.2](../design/megatron_adacode_integration.md) 所记录，`megatron-core==0.20.1` 的 FGAO 模块在 `pipeline_parallel/` 暴露且唯一 TE 依赖仅为 `CPUOffloadEnabled` 布尔翻转。[`run_megatron_fgao_seam_smoke.py`](../../scripts/run_megatron_fgao_seam_smoke.py) 已在 5070 Ti（`6ebc4c0` 复验）与 Colab T4（Phase 1 复验）免 TE 源码编译直接驱动真实 `PipelineOffloadManager` / `ChunkOffloadHandler`：
- 负载（`batch=4, seq=512, hidden=1024, layers=8`）：
  - **RTX 5070 Ti**：`resident` `20.86 ms` / `836.6 MiB` vs `fgao` `34.93 ms` / `576.4 MiB`，稳态卸载 `616.2 MiB/step`，`loss_end` 绝对差 **`0.0`**（`PASS`）；
  - **Colab T4**：`resident` `561.05 ms` / `836.6 MiB` vs `fgao` `569.51 ms` / `576.4 MiB`，稳态卸载 `616.2 MiB/step`，`loss_end` 绝对差 **`0.0`**（`PASS`），直接扫清 Phase 1 接缝接入的环境阻力。

### 4.4 Phase 1 P1-A / P1-B：真实 `Megatron-Core 0.20.1` FGAO + AdaCode 实机验证、自适应 NT-Store 与预取/H2D 限深优化

Phase 1 已完成 [`MegatronFGAOAdaCodeAdapter`](../../src/act_cpu_offload/offload/megatron_fgao.py)（P1-A）与 C++/Python 自适应 `nt_store_policy`（P1-B）及基准脚本 [`run_megatron_fgao_bench.py`](../../scripts/run_megatron_fgao_bench.py)，并在 **Google Colab `Tesla T4`（`megatron-core==0.20.1`, `PyTorch 2.14.1+cu130`, 2 vCPU Xeon 2.00 GHz, `38.5 MiB` L3, `12 GiB` Host RAM）** 上通过真实 CUDA + Megatron FGAO 实测与预取优化闭环。

#### A. P1-B 自适应 `nt_store_policy`（`auto` / `off` / `on`）与 LLC 自动探测验证

1. **机制设计**：在 C++17 运行时（[runtime.hpp](../../native/include/act_codec/runtime.hpp) / [runtime.cpp](../../native/src/runtime.cpp)）中引入三态枚举 `NtStorePolicy`（`Off=0`、`On=1`、`Auto=2`，默认 `Auto`）、跨平台 LLC 探测 `detect_host_llc_bytes()`（macOS `sysctlbyname` / Linux `/sys/devices/system/cpu/cpu0/cache/index*` + `_SC_LEVEL3_CACHE_SIZE` / `64 MiB` 回退）、无锁活跃工作集跟踪 `SharedArenaPool::current_live_span_bytes()` 以及决策函数 `resolve_nt_store_decision()`——**仅当 `effective_workers > 2`、`tensor_raw_bytes >= 4 MiB` 且单张量或 `live_working_set_bytes` 越过主存 LLC 阈值时** 在 `auto` 模式下启用 Non-Temporal Streaming Store；统计结果通过 `nt_store_encode_jobs`、`nt_store_decode_jobs`、`effective_llc_bytes` 透传至 Python CLI。
2. **Colab T4 `bench_phase0` 复测（[phase1_colab_t4_bench_phase0.txt](../benchmarks/phase1_colab_t4_bench_phase0.txt)，`SIMD=x86-AVX2, hw_threads=2, llc_mib=38`）**：
   - `8 MiB`（1T / 2T）：`ZeroCopy_1P` **`4.38 / 5.59`** vs `ZeroCopy_NT` `4.58 / 4.22 GB/s`，`Dec_1P` **`5.51 / 7.01`** vs `Dec_NT` `5.21 / 5.08 GB/s`，`Store_Sync` `4.51 / 5.26 GB/s`，`BitExact=PASS`；
   - `48 MiB`（1T / 2T）：`ZeroCopy_1P` **`4.04 / 4.85`** vs `ZeroCopy_NT` `4.07 / 3.87 GB/s`，`Dec_1P` **`5.40 / 6.87`** vs `Dec_NT` `4.96 / 5.04 GB/s`，`Store_Sync` `3.76 / 4.79 GB/s`，`BitExact=PASS`；
   - `192 MiB`（1T / 2T）：`ZeroCopy_1P` **`3.88 / 4.62`** vs `ZeroCopy_NT` `4.16 / 3.47 GB/s`，`Dec_1P` **`5.33 / 6.75`** vs `Dec_NT` `4.89 / 4.92 GB/s`，`Store_Sync` `3.89 / 4.81 GB/s`，`BitExact=PASS`。
3. **真实 Megatron 下的 `auto` vs `on` 对照**：在 Dense（`L=12, B=8, S=512, H=1024`）真机运行中，`detect_host_llc_bytes()` 准确识别出 T4 宿主 L3 **`effective_llc_bytes = 40370176`（`38.5 MiB`）**。`nt_store_policy=auto` 因 `hw_threads=2 <= 2` 正确保持常规缓存写（`nt_store_encode_jobs = 0, nt_store_decode_jobs = 0`，`fgao_adacode_strict` 步时 `1665.83 ms`）；而显式强制 `--nt-store-policy on`（归档于 [phase1_colab_t4_megatron_fgao_nt_on.json](../benchmarks/phase1_colab_t4_megatron_fgao_nt_on.json)，`steps=2`）将全部 **`374 / 374`** 编解码作业路由至 NT Store，`fgao_adacode_strict` 步时增至 `1676.42 ms`——证明 `auto` 策略在低核数平台上成功回避了 NT 退化，同时在 `>2` 核、`>LLC` 流式场景（如 9800X3D S2）可按需自动启用 NT 加速。

#### B. 真实 CUDA 与紧暂存并发可靠性修复 + 预取与 H2D 限深优化

首轮 Colab T4 真机压测与优化共定位并解决两类核心工程问题：
1. **4 项真机 CUDA / 紧暂存并发缺陷修复**：
   - `async_cuda_adacode.py` 与 `megatron_fgao.py` 中对 `event is None` 的 `event_query(None)` 防护，防止事件未记录前轮询报错；
   - `_run_stage1_decode`（`megatron_fgao.py`）覆盖完整 `try/except` 保护、增加 `decode_scheduled` 去重，并让推测预解码（`wait=False`）遇到并发已调度条目时立即返回而不阻塞等待 `decode_done`；
   - `close()` 调整线程池与 CUDA 事件收割/释放顺序，消除停机释放竞态；
   - [`PinnedStagingPool.acquire`](../../src/act_cpu_offload/offload/pinned_staging.py) 引入原子 `try_acquire_speculative()` 与 `can_progress` 早退分支，防止紧 staging 预算下的假死等与 5s 超时风暴。
2. **预取命中率优化（`11.6%–29.8% → 85.2%–100.0%`）**：
   - **根因诊断**：优化前 `prefetch_depth=3` 虽将前瞻深度限定为 `3` 组，但 `PinnedStagingPool` 对推测分配施加固定 `50%` 上限，而反向传播阶段已有 `3–4` 层的异步 H2D 在途拷贝长期占用锁页暂存池，导致 CPU 侧前瞻分配频频因超配额退让（`yield`）而退化为同步按需等待。
   - **5 项联合改进**（`megatron_fgao.py` / `run_megatron_fgao_bench.py`）：
     1. 将默认 `prefetch_depth` 由 `3` 提升至 **`6`**（约覆盖 Dense `2` 层共 `6` 个 FGAO 组）；
     2. 在 `_speculative_reserve_fraction(rank)` 实现分级推测配额：最高优先组（`rank <= 0`）仅保留 **`15%`** 硬余量（可用高达 `85%` 暂存池），`rank == 1` 保留 **`25%`**，`rank >= 2` 保留 **`40%`**；
     3. 在 `_decode_pool` 为不同前瞻距离设置区分优先级 **`1 + rank`**，保证最近即将被消费的组优先完成 CPU 解码；
     4. 引入入口限流 `_pace_inflight_h2d()`：软上限 `max_inflight_h2d_fraction = 0.35`（硬上限 `0.70`），保持单事件异步重叠的同时，当 `>= 2` 个不同 CUDA 事件的在途 H2D 总字节超出 `35%` 阈值时同步收割最老批次以立即归还锁页暂存槽位；
     5. 在 `bulk_reload_group` 进行限流收割并调用原生 `orig_bulk_reload` 前补发一次非阻塞 `skip_top=True` 前瞻预取，并新增 `prefetch_in_progress_hits`、`prefetch_effective_hit_rate`、`prefetch_speculative_yields`、`h2d_pace_syncs` 四项精细遥测。

#### C. Colab T4 真实 `megatron-core==0.20.1` 双场景前后实测对照

1. **Dense 场景（`L=12, B=8, S=512, H=1024, M=1, min_offloaded=1 MiB, warmup=1, steps=3, staging=512 MiB, raw_quota=128 MiB, nt=auto`）**：
   优化前归档于 [phase1_colab_t4_megatron_fgao_auto.json](../benchmarks/phase1_colab_t4_megatron_fgao_auto.json)（`d=3`），优化后归档于 [phase1_colab_t4_megatron_fgao_auto_opt.json](../benchmarks/phase1_colab_t4_megatron_fgao_auto_opt.json)（`d=6, h2d_cap=0.35`）：

| 版本 / 配置 | Mode | Step Mean (ms) | GPU Peak (MiB) | Host Peak (MiB) | Pinned Peak (MiB) | Arena Pay / Com (MiB) | CR | 预取命中 (Hits / Eff) | Deadline Wait | Pace / BP | Cal Hits & Admit `(C/R/BP)` | Loss Δ |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|---|---:|
| **对照基线** | `resident` | 1559.07 | 2009.16 | 0.00 | 0.00 | — | 1.000× | — | — | — | — | 0.0 |
| **对照基线** | `fgao_raw` | 1591.31 | **880.56** (`-56.2%`) | 1776.00 | 1776.00 | — | 1.000× | — | — | — | — | **0.0** |
| **优化前 (`d=3`)** | `fgao_adacode_strict` | 1665.83 | 880.56 | **1285.12** (`-27.6%`) | **512.00** (`-71.2%`) | 1204.89 / 1305.00 (0 ov) | **1.428×** | 11.6% (42/363) / — | 2.192 s | 0 / 430 | `0/0` · `(363/0/0)` | **0.0** |
| **优化前 (`d=3`)** | `fgao_adacode_deadline` | 1645.33 | 880.56 | 1320.53 (`-25.6%`) | **512.00** (`-71.2%`) | 969.52 / 1042.00 (0 ov) | 1.315× | 18.7% (68/363) / — | 2.076 s | 0 / 447 | `363/363` · `(312/32/19)` (`raw=71`) | **0.0** |
| **优化后 (`d=6`)** | `resident` | 1560.03 | 2009.16 | 0.00 | 0.00 | — | 1.000× | — | — | — | — | 0.0 |
| **优化后 (`d=6`)** | `fgao_raw` | 1598.89 | 880.56 | 1776.00 | 1776.00 | — | 1.000× | — | — | — | — | **0.0** |
| **优化后 (`d=6`)** | **`fgao_adacode_strict`** | **1637.22** (`+2.4%` vs raw) | **880.56** (`-56.2%`) | **1285.12** (`-27.6%`) | **512.00** (`-71.2%`) | 1205.02 / 1305.00 (0 ov) | **1.428×** | **88.2%** (320/363) / **100.0%** (`ip=43`) | **0.358 s (`-83.7%`)** | 57 / 375 | `0/0` · `(363/0/0)` | **0.0** |
| **优化后 (`d=6`)** | **`fgao_adacode_deadline`** | 1652.17 (`+3.3%` vs raw) | **880.56** (`-56.2%`) | **1285.12** (`-27.6%`) | **512.00** (`-71.2%`) | 969.47 / 1042.00 (0 ov) | 1.296× | **100.0%** (363/363) / **100.0%** (`ip=0`) | **0.000 s (`-100.0%`)** | 60 / 432 | **`363/363`** · `(311/36/16)` (`raw=82`) | **0.0** |

2. **MoE + 1F1B 场景（`L=6, B=4, S=512, H=1024, M=4, warmup_mbs=2, --include-moe-group, min_offloaded=512 KiB, warmup=1, steps=2, staging=512 MiB, raw_quota=128 MiB, nt=auto`）**：
   优化前归档于 [phase1_colab_t4_megatron_fgao_moe_1f1b.json](../benchmarks/phase1_colab_t4_megatron_fgao_moe_1f1b.json)（`d=3`），优化后归档于 [phase1_colab_t4_megatron_fgao_moe_1f1b_opt.json](../benchmarks/phase1_colab_t4_megatron_fgao_moe_1f1b_opt.json)（`d=6, h2d_cap=0.35`）：

| 版本 / 配置 | Mode | Step Mean (ms) | GPU Peak (MiB) | Host Peak (MiB) | Pinned Peak (MiB) | Arena Pay / Com (MiB) | CR | 预取命中 (Hits / Eff) | Deadline Wait | Pace / BP | Cal Hits & Admit `(C/R/BP)` | Loss Δ |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---|---|---:|
| **对照基线** | `resident` | 2107.38 | 1576.85 | 0.00 | 0.00 | — | 1.000× | — | — | — | — | 0.0 |
| **对照基线** | `fgao_raw` | 2141.36 | **732.85** (`-53.5%`) | 1056.00 | 1056.00 | — | 1.000× | — | — | — | — | **0.0** |
| **优化前 (`d=3`)** | `fgao_adacode_strict` | 2215.61 | 732.85 | 1044.93 | **512.00** (`-51.5%`) | 780.31 / 867.00 (0 ov) | **1.430×** | 18.9% (139/736) / — | 1.292 s | 0 / 147 | `0/0` · `(736/0/0)` | **0.0** |
| **优化前 (`d=3`)** | `fgao_adacode_deadline` | 2242.10 | 732.85 | 1045.59 | **512.00** (`-51.5%`) | 714.59 / 824.00 (0 ov) | 1.384× | 29.8% (219/736) / — | 1.561 s | 0 / 170 | `736/736` · `(736/0/0)` (`raw=56`) | **0.0** |
| **优化后 (`d=6`)** | `resident` | 2079.89 | 1576.85 | 0.00 | 0.00 | — | 1.000× | — | — | — | — | 0.0 |
| **优化后 (`d=6`)** | `fgao_raw` | 2114.22 | 732.85 | 1056.00 | 1056.00 | — | 1.000× | — | — | — | — | **0.0** |
| **优化后 (`d=6`)** | **`fgao_adacode_strict`** | **2147.29** (`+1.56%` vs raw) | **732.85** (`-53.5%`) | 1046.20 | **512.00** (`-51.5%`) | 814.02 / 909.00 (0 ov) | **1.430×** | **85.2%** (627/736) / **99.7%** (`ip=107`) | **0.194 s (`-85.0%`)** | 128 / 154 | `0/0` · `(736/0/0)` | **0.0** |
| **优化后 (`d=6`)** | **`fgao_adacode_deadline`** | 2182.81 (`+3.24%` vs raw) | **732.85** (`-53.5%`) | 1046.20 | **512.00** (`-51.5%`) | 818.17 / 906.00 (0 ov) | **1.417×** | **85.3%** (628/736) / **99.6%** (`ip=105`) | **0.184 s (`-88.2%`)** | 129 / 178 | **`736/736`** · `(716/16/4)` (`raw=17`) | **0.0** |

3. **硬件边界与外推小结**：
   - **12 GiB Host RAM / 0 Swap 边界**：Colab 标准 T4 实例仅有 `12 GiB` Host RAM 与 `2 vCPU`；S2 规模（`L=16, B=8, S=1024, H=1536`）下的原生 `fgao_raw` 因需 `~7.4 GiB` 锁页缓冲触发宿主 OOM `SIGKILL`，因此 T4 采用 `L=12, H=1024`（Dense）与 `L=6, M=4, H=1024`（MoE+1F1B）做真实 `megatron-core==0.20.1` 闭环验证，而全尺寸 `L=16, H=1536` 与大规模 1F1B 已在本地 9800X3D + RTX 5070 Ti 补齐（见 §4.5）。
   - **MoE+1F1B 的 Host Peak 口径特征**：在 Colab T4 `M=4, L=6` 原归档中，原生 `fgao_raw` 仅统计 `OffloadTensorPool` 的 `1056.00 MiB`（未包含 `expert_fc1` 的 `use_cpu_pool=False` 非池化锁页）；在 §4.5 中我们已在 `run_megatron_fgao_bench.py` 新增 `_RawOffloadPeakObserver` 补齐真实非池化峰值计量，并在更高激活基数（Dense S2 `16L`、MoE `8L M=4`、`10L M=6`）上实证 **Host 峰值净降 `27.4%–28.4%`**、**锁页峰值暴降 `77.3%–89.3%`**。

---

### 4.5 本地 9800X3D + RTX 5070 Ti Phase 1 大张量实测、三轮迭代优化与 Roofline 归因

#### A. WSL2 宿主内存隔离规范与 MoE `fgao_raw` 非池化锁页口径修正

1. **WSL2 宿主内存安全规范（规避 `CUDACachingHostAllocator` OOM）**：在 `22 GiB` WSL2 + `6 GiB` Swap（内核锁页上限 `16.50 GiB`）环境下，PyTorch `CUDACachingHostAllocator` 会在进程生命周期内滞留已释放的 `pin_memory` 物理页。R1 初期多模式同进程连续运行大负载曾触发 WSL2 内核 OOM；将全部 S2 与 Megatron FGAO 基准切换为 **`--isolate-subprocesses` 单模式短命子进程隔离**并在跑前严格门控 `host_avail >= 16 GiB`、`gpu_free >= 11.5 GiB` 后，全部实测期间宿主机可用内存稳定维持在 **`~21 GiB`**（Zero-OOM）。
2. **`fgao_raw` MoE 非池化锁页口径修正（`_RawOffloadPeakObserver`）**：Megatron-Core `ChunkOffloadHandler.offload` 对动态形变的 `expert_fc1` / `moe_act` / `fused_group_mlp` 组传入 `use_cpu_pool=False`，直接向 PyTorch 申请非池化锁页缓冲而不经过 `mgr.cpu_tensor_pool`。此前 `_measure_raw_pool_bytes(mgr)` 只遍历了 `cpu_tensor_pool._pools`，低估了 MoE+1F1B 原生 `fgao_raw` 的实际宿主机与锁页开销（如 `8L, M=4` 仅报 `3888.00 MiB`、`10L, M=6` 仅报 `7290.00 MiB`）。在 [`run_megatron_fgao_bench.py`](../../scripts/run_megatron_fgao_bench.py) 中新增可逆观测器 `_RawOffloadPeakObserver` 同步跟踪实时在途总锁页及非池化（`not used_pool`）峰值后，实机测得：
   - **`8L, M=4` MoE+1F1B**（[phase1_wsl_5070ti_megatron_fgao_moe_1f1b_raw_true.json](../benchmarks/phase1_wsl_5070ti_megatron_fgao_moe_1f1b_raw_true.json)）：池化池 `3888.00 MiB` + 非池化 `expert_fc1` 峰值 **`1170.00 MiB`** = **`5058.00 MiB`**（同时刻在途瞬时峰值 `megatron_raw_live_peak_bytes = 4815.00 MiB`）；
   - **`10L, M=6` Large MoE+1F1B**（[phase1_wsl_5070ti_megatron_fgao_moe_1f1b_large_raw_true.json](../benchmarks/phase1_wsl_5070ti_megatron_fgao_moe_1f1b_large_raw_true.json)）：池化池 `7290.00 MiB` + 非池化 `expert_fc1` 峰值 **`2262.00 MiB`** = **`9552.00 MiB`**（同时刻在途瞬时峰值 `9309.00 MiB`）。

#### B. R1 → R2 → R3 三轮迭代优化清单与 `bench_phase0` 复测

针对 R1 实机剖析暴露出的四大瓶颈——① 分桶锁页池频繁缺失（`staging_pool_misses = 44–93/run`，每次穿透 WSL2 `cudaHostAlloc`）；② C++ 每切片 `new uint8_t[]` 与 4 MiB 粗粒度切片导致解码 L2/L3 抖动；③ FIFO 编码收割与 `decode_pool=2` / 串行组重建导致预取命中率停留在 `55.3%–72.7%`；④ R2 初期开启提前取消与并发提速导致 `WarmupCalibrationTable` 记录未编码旁路条目（`CR=1.0`）触发校准毒化——在 R2 与 R3 完成以下闭环改造：

- **R2（锁页 Arena、C++ 切片池、乱序收割与校准修复）**：
  1. **单一连续 4 KiB 对齐最佳适应合并锁页 Arena**（[`PinnedStagingPool`](../../src/act_cpu_offload/offload/pinned_staging.py)）：在有界预算模式下仅执行一次 `cudaHostAlloc`（`misses = 1`），保留独立超时/溢出 slab 旁路防死锁；
  2. **C++ 运行时零瞬态分配与乱序完成队列**（[runtime.hpp](../../native/include/act_codec/runtime.hpp) / [runtime.cpp](../../native/src/runtime.cpp) / [native_runtime.py](../../src/act_cpu_offload/codecs/native_runtime.py)）：默认 `slice_bytes` 由 `4 MiB` 调优至 **`2 MiB`**（经 12–96 MiB 微基准验证编码峰值 `40.56 GB/s`），新增可复用 `SliceScratch` 缓冲池（上限 64 块）消除切片堆分配，并在 `CompressedHostStore` 暴露 `wait_next_encode` / `actr_store_wait_next_encode` 乱序完成队列（安全排除 `cancel_job` 快速路径）；
  3. **Megatron 适配器并发流水优化与校准修复**（[`megatron_fgao.py`](../../src/act_cpu_offload/offload/megatron_fgao.py)）：将 `_encode_reaper_loop` 切换为 `_inflight_encode_by_id` + `wait_next_encode` 乱序收割；在 `wrapped_bulk_reload` 对组内全部待重载张量并发提前投递 Stage 1 解码；将 `_d2h_watcher_loop` 轮询收敛至 `50 µs` 并对同一 `h2d_end_event` 批量解锁；在 `_pack_tensor` 增加 `32 MiB` 组内早期 D2H flush；为 `_FGAOEntry` 引入 `encoded_by_codec` 标志并将 `allow_bypass` 门控于 `self.calibration.finalized`，根除 warmup 阶段未编码回落毒化后续步骤校准表的缺陷。
- **R3（双端锁页隔离与解码线程池收敛）**：
  1. **双端地址有序首适应隔离（Dual-Ended Coalescing Arena）**：针对 R2 MoE 剖面观测到的低地址短寿命 D2H 缓冲与长寿命推测/直存缓冲交错造成每步 `38–63` 次碎片等待，将 `_find_fit_idx_locked` / `_alloc_span_locked` 升级为 **需求缓冲从低端 `0` 向上生长（`from_high=False`）、推测预解码与 `raw_quota` 缓冲从高端 `arena_size` 向下生长（`from_high=True`）**，并将 `acquire()` 背压切片由 `5 ms` 收紧至 **`1 ms`**；
  2. **收敛 `_decode_pool` 至 `4` 线程**：避免 8 个 Python 解码调度器与 8 核 C++ `CompressedHostStore` 编码工作线程过度并发抢占 L3 与 DDR5 带宽。

R2 后 9800X3D（`x86-AVX2, hw_threads=8, llc_mib=96`）`bench_phase0` 复测归档于 [phase1_wsl_5070ti_bench_phase0.txt](../benchmarks/phase1_wsl_5070ti_bench_phase0.txt)：`48 MiB 8T` `ZeroCopy_1P = 56.35 GB/s`、`Dec_1P = 53.53 GB/s`、`Store_Sync = 40.62 GB/s`；`192 MiB 8T`（越过 `96 MiB` L3）`ZeroCopy_NT = 30.72 GB/s` vs `ZeroCopy_1P = 26.70 GB/s`，`Store_Sync` 达 **`27.58 GB/s`**（相对 Phase 0 `6ebc4c0` 的 `25.87 GB/s` 提升 `+6.6%`），全部 `9/9` 行 **`BitExact = PASS`**。

#### C. P1-B 自适应 `nt_store_policy`（`auto` / `off` / `on`）在 9800X3D 三场景实测对照

| 场景与规模 | 策略 / 轮次 | Mode | Step Mean (ms) | p50 (ms) | GPU Peak (MiB) | Host Peak (MiB) | Pinned Peak (MiB) | CR | 命中率 (Eff%) | DL Wait / Enc / Dec (s) | Misses / Ov | NT Jobs `(Enc/Dec)` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **B1: S2（`16L, B=16, S=1024, H=1536`）** | `auto` (R1) | `async_adacode` | 807.03 | 795.12 | 2277.18 | 6125.76 | 1490.12 | 1.403× | 52.3% / — | 1.846 / 2.654 / 2.649 | 49 / 0 | — |
| **B1: S2（`7.80 GiB/step` 去重后）** | **`auto` (R3)** | `async_adacode` | **750.90** (`-19.9%` vs off) | **729.21** (`-23.2%` vs off) | **2229.18** | **5992.87** | **1488.88** | **1.403×** | 42.0% / — | **1.710 / 2.247 / 1.896** | **1 / 0** | [archive](../benchmarks/phase1_wsl_5070ti_s2_nt_auto.json) |
| **B1: S2** | `off` (R3) | `async_adacode` | 937.06 | 949.70 | 2229.18 | 6125.76 | 1490.12 | 1.403× | 38.0% / — | 2.335 / 2.601 / 2.670 | 1 / 0 | [archive](../benchmarks/phase1_wsl_5070ti_s2_nt_off.json) |
| **B1: S2** | `on` (R3) | `async_adacode` | 795.04 | 809.38 | 2277.18 | 5992.87 | 1489.25 | 1.403× | 46.7% / — | 1.845 / 2.423 / 2.107 | 1 / 0 | [archive](../benchmarks/phase1_wsl_5070ti_s2_nt_on.json) |
| **B2: Megatron Dense S2（`16L, M=1, B=8`）** | `auto` (R3) | `strict` / `deadline` | 673.43 / **588.97** | 669.22 / **593.39** | 2584.36 / 2583.86 | 4904.99 / **4861.89** | 1534.50 / 1536.00 | 1.426× / 1.362× | 73.1%(99.9%) / 62.1%(98.7%) | 1.029 / 0.829 dl | **1 / 0** | `(1138/1161)` / `(1029/1050)` |
| **B2: Megatron Dense S2** | `off` (R3) | `strict` / `deadline` | 779.27 / 692.75 | 786.42 / 687.13 | 2584.36 / 2584.36 | 4861.89 / 4903.30 | 1536.00 / 1530.00 | 1.426× / 1.323× | 45.1%(100%) / 48.6%(100%) | 1.794 / 1.335 dl | 1 / 0 | `(0/0)` / `(0/0)` |
| **B2: Megatron Dense S2** | `on` (R3) | `strict` / `deadline` | **630.50** / **570.26** | **630.76** / **569.86** | 2583.86 / 2584.36 | 4890.65 / 4890.64 | 1534.50 / 1536.00 | 1.426× / 1.342× | 57.7%(100%) / 70.3%(99.9%) | 1.171 / **0.743** dl | 1 / 0 | `(1166/1166)` / `(1038/1038)` |
| **B3: Megatron MoE+1F1B（`8L, M=4`, R2）** | `auto` / `off` / `on` (R2) | `deadline` | 936.22 / 1061.11 / **916.92** | 893.72 / 1049.67 / 933.33 | 1971.19 | 3885.23 / 3929.31 / 3878.12 | 1530 / 1533 / 1524 | 1.399 / 1.364 / 1.377 | 85.6% / 74.8% / 82.2% | 0.631 / 0.931 / 0.596 dl | 1 / 0 | `(2352/2376)` / `(0/0)` / `(2330/2330)` |

- **策略收益分析**：9800X3D（`effective_llc_bytes = 100663296 = 96 MiB`、`hw_threads = 8 > 2`）上，B1 S2 `nt=auto` **同时击败 `off`（`-19.9%` 均值 / `-23.2%` p50）与 `on`（`-5.6%` 均值 / `-9.9%` p50）**，验证了仅当大工作集越过 LLC 时启用 NT Store 的交叉判据。B2 Dense S2 中，`auto` 相比 `off` 步时下降 **`-13.6%`（`strict`）/ `-15.0%`（`deadline`）**；而 Dense 中约 `11%` 的中等张量（`attn_norm`, `12 MiB`）处于总压缩作业以外或小尺寸常规写区（`1138/1166` NT 路由），强制 `nt=on`（`1166/1166`）可将此类连续流式写进一步免除 RFO，使 `on` 略快于 `auto`（`570.26 ms` vs `588.97 ms`、`p50 569.86 vs 593.39 ms`）。

#### D. 真实 `megatron-core==0.20.1` Dense S2、MoE+1F1B 与大规模 MoE+1F1B 全量对照（R1 → R2 → R3）

| 实验场景与规模 | 轮次 / 配置 (`staging / raw_q`) | Mode | Step Mean / p50 (ms) | GPU Peak (MiB) | Host Peak (MiB) *(相对 `raw`)* | Pinned Peak (MiB) *(相对 `raw`)* | Arena Pay / Com (MiB) | CR | 命中率 (Hits / Eff%) | DL Wait / Pace / BP | Admit `(C/R/BP)` · Misses · Loss Δ | 归档 JSON |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **B2 Dense S2** (`16L, M=1, B=8, S=1024, H=1536`) | R3 (`1536 / 256`) | `resident` | 325.03 / 323.73 | 7234.56 | 0.00 | 0.00 | — | 1.000× | — | — | 0 | [dense_auto](../benchmarks/phase1_wsl_5070ti_megatron_fgao_dense_auto.json) |
| **B2 Dense S2** (`6.20 GiB/step`) | R3 (`1536 / 256`) | `fgao_raw` | **328.99** / 338.70 | **2585.36** (`-64.3%`) | 6768.00 | 6768.00 | — | 1.000× | — | — | **0** | [dense_auto](../benchmarks/phase1_wsl_5070ti_megatron_fgao_dense_auto.json) |
| **B2 Dense S2** (`nt=auto`) | R1 (`1536 / 256`) | `strict` / `deadline` | 653.95 / 628.16 | 2583.86 / 2584.36 | 4890.65 / 4890.65 | 1482.00 / 1482.00 | 4747.42 / 4912.00 | 1.426× / 1.364× | 55.3%(99.8%) / 55.5%(97.0%) | 1.156s / 0.808s | (825/0/0)·(790/24/11) · **44 miss** · 0 | — |
| **B2 Dense S2** (`nt=auto`) | R2 (`1536 / 256`) | `strict` / `deadline` | 667.44 / **580.30** | 2584.86 / 2584.36 | 4890.65 / 4897.80 | 1536.00 / 1536.00 | 4747.42 / 4912.00 | 1.426× / 1.342× | 65.2%(100%) / 64.1%(100%) | 1.104s / 0.757s | (825/0/0)·(825/0/0) · **1 miss** · 0 | — |
| **B2 Dense S2** (`nt=auto`) | **R3 (`1536 / 256`)** | **`strict` / `deadline`** | 673.43 / **588.97** *(p50 669.22/593.39)* | **2584.36 / 2583.86 (`-64.3%`)** | 4904.99 / **4861.89 (`-28.2%`)** | **1534.50 / 1536.00 (`-77.3%`)** | **4747.42 / 4912.00 (0 ov)** | **1.426×** / 1.362× | **73.1%(99.9%)** / 62.1%(98.7%) | 1.029s(30/1348) / 0.829s(21/1430) | (825/0/0) · `cal 825/825` · **1 miss · 0** | [dense_auto](../benchmarks/phase1_wsl_5070ti_megatron_fgao_dense_auto.json) |
| **B2 Dense S2** (`nt=on`) | **R3 (`1536 / 256`)** | **`strict` / `deadline`** | **630.50 / 570.26** *(p50 630.76/569.86)* | 2583.86 / 2584.36 | 4890.65 / 4890.64 (`-27.7%`) | 1534.50 / 1536.00 (`-77.3%`) | 4746.67-4747.42 / 4912.00 | **1.426×** / 1.342× | 57.7%(100%) / **70.3%(99.9%)** | 1.171s / **0.743s** | (825/0/0) · **1 miss · 0** | [dense_on](../benchmarks/phase1_wsl_5070ti_megatron_fgao_dense_on.json) |
| **B3 MoE+1F1B** (`8L, M=4, wmbs=2, B=4`) | R3 | `resident` | 415.02 / 419.30 | 5491.19 | 0.00 | 0.00 | — | 1.000× | — | — | 0 | [moe_auto](../benchmarks/phase1_wsl_5070ti_megatron_fgao_moe_1f1b_auto.json) |
| **B3 MoE+1F1B** (`仅统计池` vs **`修正真实峰`**) | R3 (`1536`) | `fgao_raw` | 448.70 / 460.56 *(p50 458.90)* | **1971.69** (`-64.1%`) | 3888.00 *(池化)* → **`5058.00`** *(+1170 非池化)* | 3888.00 → **`5058.00`** *(瞬时活峰 4815.00)* | — | 1.000× | — | — | **0** | [moe_raw_true](../benchmarks/phase1_wsl_5070ti_megatron_fgao_moe_1f1b_raw_true.json) |
| **B3 MoE+1F1B** (`nt=auto`) | R1 (`1536 / 256`) | `strict` / `deadline` | 1399.65 / 1203.38 | 1971.19 | 3754.15 / 3721.70 | 1293.00 / 1233.00 | 3079.04/3298 · 3254.24/3443 | 1.428× / 1.428× | 72.6%(99.9%) / 72.7%(99.9%) | 1.087s / 0.719s | (1488/0/0) · **93 / 90 miss** · 0 | — |
| **B3 MoE+1F1B** (`nt=auto`) | R2 (`1536 / 256`) | `strict` / `deadline` | **1013.25 / 936.22** *(p50 984.59/893.72)* | 1971.19 | 3896.12 / 3885.23 | 1530.00 / 1530.00 | 2810.86/2966 · 2769.05/2988 | 1.428× / 1.399× | 84.8%(99.7%) / **85.6%(99.7%)** | 0.699s / 0.631s | (1488/0/0) · **1 miss · 0** | — |
| **B3 MoE+1F1B** (`nt=auto`) | **R3 (`1536 / 256`)** | `strict` / `deadline` | 1048.83 / 939.95 | 1971.19 / 1972.06 | 3887.97 / 3859.96 (`-23.1%/-23.7%`) | 1530.00 / 1530.00 (`-69.8%`) | 2816.14/2986 · 2756.54/2986 | 1.428× / 1.400× | 76.0%(99.5%) / 71.5%(99.6%) | 0.937s / 0.792s | (1488/0/0) · `cal 1488/1488` · **1 miss · 0** | [moe_auto](../benchmarks/phase1_wsl_5070ti_megatron_fgao_moe_1f1b_auto.json) |
| **B3 MoE+1F1B** (`nt=auto`, **收紧暂存**) | **R3 (`768 / 128`)** | **`strict` / `deadline`** | **1028.34 / 931.50** *(p50 1027.03/**890.53**)* | **1971.19 / 1972.06 (`-64.1%`)** | **3670.57 (`-27.4%`) / 3619.13 (`-28.4%`)** | **762.00 / 765.00 (`-84.9%`)** | 3148.40/3321 · 3064.34/3279 | **1.428× / 1.424×** | **85.3%(99.9%)** / 74.4%(99.7%) | **0.568s** / 0.693s | (1488/0/0) · `cal 1488/1488` · **1 miss · 0** | [moe_b768](../benchmarks/phase1_wsl_5070ti_megatron_fgao_moe_1f1b_b768.json) |
| **B4 Large MoE+1F1B** (`10L, M=6, wmbs=3, B=4`) | R3 | `resident` | 770.00 / 763.71 | **9255.74** | 0.00 | 0.00 | — | 1.000× | — | — | 0 | [moe_large](../benchmarks/phase1_wsl_5070ti_megatron_fgao_moe_1f1b_large.json) |
| **B4 Large MoE+1F1B** (`仅统计池` vs **`修正真实峰`**) | R3 (`1024 / 192`) | `fgao_raw` | 864.22 / 874.68 *(p50 878.99)* | **2375.61–2376.11** (`-74.3%`) | 7290.00 *(池化)* → **`9552.00`** *(+2262 非池化)* | 7290.00 → **`9552.00`** *(瞬时活峰 9309.00)* | — | 1.000× | — | — | **0** | [moe_large_raw](../benchmarks/phase1_wsl_5070ti_megatron_fgao_moe_1f1b_large_raw_true.json) |
| **B4 Large MoE+1F1B** (`17.63 GiB/step`) | **R3 (`1024 / 192`)** | **`strict` / `deadline`** | 1993.66 / **1807.53** *(p50 2080.23/1835.79)* | **2374.24 / 2375.11 (`-74.3%`)** | **6844.06 (`-28.3%`) / 6842.83 (`-28.4%`)** | **1020.00 / 1023.00 (`-89.3%`)** | 6242.04/6606 · 6210.48/6666 (0 ov) | **1.428× / 1.428×** | **80.6%(99.8%) / 78.6%(99.9%)** | 1.218s(8/2217) / 1.243s(10/2255) | (2832/0/0) · `cal 2832/2832` · **1 miss · 0** | [moe_large](../benchmarks/phase1_wsl_5070ti_megatron_fgao_moe_1f1b_large.json) |

> **关键发现**：① 在 **B3 MoE+1F1B** 中将暂存预算由 `1536 MiB` 收紧至 **`768 MiB`（`raw_quota=128 MiB`）** 后，不仅锁页与宿主机峰值同时创下最低（`762–765 MiB`, Host `3619.13 MiB`），连带端到端步时（`931.50 ms`, `p50=890.53 ms`）与 `deadline_wait`（`strict 0.568 s`）均反超 `1536 MiB` 档，验证了「适度收紧活跃锁页窗口反而迫使更多编码更早排空，腾出 L3/DDR5 给反向预解码」的双赢效应；② R3 将 `acquire()` 背压切分为 `1 ms` 切片后 `bp` 计数表观增大（如 B2 `661 → 1348`），反映的是更低延迟的唤醒频率而非阻塞时长增长，实际 `deadline_wait`（B2 `strict 1.104 → 1.029 s`；B3 `s768 strict 0.568 s`）与 `decode_time_s` 反而显著改善。

#### E. 9800X3D 8 核编解码 Roofline 归因与 Phase 2 外推结论

单张 RTX 5070 Ti 在高计算强度大模型上的训练计算极快（Dense `325.03 ms`、MoE `415.02 ms`、Large MoE `770.00 ms`），对应的主机每步卸载流吞吐高达 **`6.20–17.63 GiB/step`（`19.1–24.6 GB/s` 持续入站）**。以 R2 `bench_phase0` 实测 9800X3D 8 核聚合编解码极限（`48 MiB 8T`: `Store_Sync = 40.62 GB/s`, `Dec_1P = 53.53 GB/s`）为屋顶线参考：

| 负载 | 每步总卸载量 | `resident` GPU 计算 (ms) | `fgao_raw` 步时 (ms) | 8 核理论最小编解码总耗时 `enc + dec` | 串行 `resident + codec_roof` 理论下界 | 实测 `fgao_adacode_deadline` (ms) | 实测相对屋顶下界比值 |
|---|---|---|---|---:|---:|---:|---:|
| **B2 Dense S2 (`16L, M=1`)** | `6345.00 MiB` (`6.20 GiB` = `6.65 GB`) | `325.03` | `328.99` | `163.8 + 124.3` = **`288.1 ms`** | `613.1 ms` | `588.97` (`nt=auto`) / **`570.26`** (`nt=on`) | **`0.96×` / `0.93×`** *(前后台部分重叠)* |
| **B3 MoE+1F1B (`8L, M=4, s768`)** | `9486.00 MiB` (`9.26 GiB` = `9.95 GB`) | `415.02` | `460.56` | `244.9 + 185.8` = **`430.7 ms`** | `845.7 ms` | **`931.50`** *(p50 `890.53`)* | **`1.10×`** *(p50 `1.05×`)* |
| **B4 Large MoE+1F1B (`10L, M=6`)** | `18054.00 MiB` (`17.63 GiB` = `18.93 GB`) | `770.00` | `874.68` | `466.1 + 353.7` = **`819.7 ms`** | `1589.7 ms` | **`1807.53`** *(p50 `1835.79`)* | **`1.14×`** |

*(注：JSON 中 `stats.encode_time_s` / `stats.decode_time_s` 累加了并发提交的多个 C++ 作业墙钟持续时间之和——如 B2 单步约 `486.8 + 432.3 ms`——因多线程共享 8 核执行，其算术和高于系统实测端到端增幅 `245–264 ms`。)*

**结论与 Phase 2 外推**：本地单卡 9800X3D 仅 8 个逻辑核且只有双通道 DDR5，但在单步 20–24 GB/s 极端卸载压测下，`fgao_adacode_deadline` 已贴近 **`0.93×–1.14×` 8 核编解码屋顶线**；而在双路多核服务器（每 GPU 分配 16–24 核、多通道 DDR5 内存与 NUMA 就近绑定，对应 Phase 2 设计目标工作区 $\lambda = 5\text{–}10\text{ GB/s/GPU}$）上，CPU 编解码吞吐余量将高于 PCIe Gen5 / NVLink H2D/D2H 流量，从而兑现 **$\le 2\%$ 步时开销** 与 **`27%–30%+` 净 Host DRAM 压缩、`-85%` 锁页收敛** 的系统级目标。

---

## 5. 复现入口与本地 RTX 5070 Ti / Colab T4 终验命令

- **Colab T4 一键复现**：直接运行 [`notebooks/phase0_adacode_colab.ipynb`](../../notebooks/phase0_adacode_colab.ipynb)（内置 `bench_phase0`、`run_cuda_adacode_offload.py` 五模式与 `run_1f1b_offload_bench.py` 1F1B）。
- **本地 9800X3D + RTX 5070 Ti / Colab T4 终验命令**：

```bash
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release
cmake --build native/build -j --target act_codec_shared test_adacode test_runtime bench_phase0
./native/build/test_adacode && ./native/build/test_runtime
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 1) C++ 内核微基准（含 192 MiB L3 溢出点与非 NT Store_Sync）
./native/build/bench_phase0 | tee docs/benchmarks/phase0_wsl_5070ti_bench.txt

# 2) S2 大激活（16L B=16 S=1024 H=1536）同口径对照：按模式独立子进程跑 resident / raw / async_adacode
# （注：在 9800X3D 等 >96 MiB L3 的大张量流式卸载场景，--nt-store-policy auto 或 --use-nt-stores 可消除写分配 RFO，步时 0.972 s → 0.775 s）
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

# 4) Phase 1 Colab T4 (12 GiB RAM 安全尺度) 真实 Megatron-Core 0.20.1 Dense 与 MoE+1F1B 复现
PYTHONPATH=src python3 scripts/run_megatron_fgao_bench.py \
  --backend megatron --mode all --isolate-subprocesses \
  --layers 12 --batch-size 8 --seq-len 512 --hidden-size 1024 \
  --min-offloaded-tensor-size 1048576 --warmup 1 --steps 3 \
  --staging-budget-mib 512 --raw-quota-mib 128 --prefetch-depth 6 \
  --max-inflight-h2d-fraction 0.35 --nt-store-policy auto --bf16-fallback native \
  --json-out results/phase1_colab_t4_megatron_fgao_auto_opt.json

PYTHONPATH=src python3 scripts/run_megatron_fgao_bench.py \
  --backend megatron --mode all --isolate-subprocesses \
  --layers 6 --batch-size 4 --seq-len 512 --hidden-size 1024 \
  --microbatches 4 --warmup-microbatches 2 --include-moe-group \
  --min-offloaded-tensor-size 524288 --warmup 1 --steps 2 \
  --staging-budget-mib 512 --raw-quota-mib 128 --prefetch-depth 6 \
  --max-inflight-h2d-fraction 0.35 --nt-store-policy auto --bf16-fallback native \
  --json-out results/phase1_colab_t4_megatron_fgao_moe_1f1b_opt.json

# 5) Phase 1 RTX 5070 Ti 全尺度 S2 / Dense / MoE+1F1B 实测（单模式独立子进程隔离 WSL2 宿主内存）
for pol in auto off on; do
  PYTHONPATH=src python3 scripts/run_cuda_adacode_offload.py \
    --mode async_adacode --layers 16 --batch-size 16 --seq-len 1024 --hidden-size 1536 \
    --warmup 2 --steps 5 --prefetch-depth 2 --max-workers 4 --codec-threads 8 \
    --no-encode-bypass --staging-budget-mib 1536 --bf16-fallback native \
    --nt-store-policy "$pol" --skip-operators \
    --output "docs/benchmarks/phase1_wsl_5070ti_s2_nt_${pol}.json" --no-archive
done

# Dense S2 (16L, M=1, B=8)
PYTHONPATH=src python3 scripts/run_megatron_fgao_bench.py \
  --backend megatron --mode all --isolate-subprocesses \
  --layers 16 --batch-size 8 --seq-len 1024 --hidden-size 1536 \
  --min-offloaded-tensor-size 1048576 --warmup 2 --steps 5 \
  --staging-budget-mib 1536 --raw-quota-mib 256 --prefetch-depth 6 \
  --max-inflight-h2d-fraction 0.35 --nt-store-policy auto --bf16-fallback native \
  --json-out docs/benchmarks/phase1_wsl_5070ti_megatron_fgao_dense_auto.json

# MoE + 1F1B (8L, M=4, wmbs=2, staging=768 MiB) + 修正版真实 fgao_raw 测量
PYTHONPATH=src python3 scripts/run_megatron_fgao_bench.py \
  --backend megatron --mode fgao_adacode_strict,fgao_adacode_deadline --isolate-subprocesses \
  --layers 8 --batch-size 4 --seq-len 1024 --hidden-size 1536 \
  --microbatches 4 --warmup-microbatches 2 --include-moe-group \
  --min-offloaded-tensor-size 1048576 --warmup 2 --steps 3 \
  --staging-budget-mib 768 --raw-quota-mib 128 --prefetch-depth 6 \
  --max-inflight-h2d-fraction 0.35 --nt-store-policy auto --bf16-fallback native \
  --json-out docs/benchmarks/phase1_wsl_5070ti_megatron_fgao_moe_1f1b_b768.json

# Large MoE + 1F1B (10L, M=6, wmbs=3, staging=1024 MiB) + fgao_raw 真实峰值
PYTHONPATH=src python3 scripts/run_megatron_fgao_bench.py \
  --backend megatron --mode all --isolate-subprocesses \
  --layers 10 --batch-size 4 --seq-len 1024 --hidden-size 1536 \
  --microbatches 6 --warmup-microbatches 3 --include-moe-group \
  --min-offloaded-tensor-size 1048576 --warmup 2 --steps 3 \
  --staging-budget-mib 1024 --raw-quota-mib 192 --prefetch-depth 6 \
  --max-inflight-h2d-fraction 0.35 --nt-store-policy auto --bf16-fallback native \
  --json-out docs/benchmarks/phase1_wsl_5070ti_megatron_fgao_moe_1f1b_large.json
```
