# Phase 0 C++17 主机引擎 + Phase 1 1F1B 方案 WSL2 RTX 5070 Ti 对比实测报告

> **对照对象**：[phase0_phase1_colab_t4_report.md](phase0_phase1_colab_t4_report.md)（Google Colab `Tesla T4` / 2 vCPU / commit `5674fec`）。
> 本报告在本地 **9800X3D + RTX 5070 Ti（WSL2）** 上以**完全相同的负载与脚本参数**复跑三项实验，产出可直接对照的数据。代码版本 `eb373bf` + 本地未提交的统计快照修复（见 §6.2）。
>
> **实验结论速览**：
> 1. **内核吞吐随核数与主频放大 `3.5×–3.8×`（单线程）至 `11.7×`（解码峰值）**：单线程 `ZeroCopy_1P` 从 T4 的 `5.12 / 4.47 GB/s`（8 / 48 MiB）升至 `18.15 / 17.09 GB/s`（**`3.55×` / `3.82×`**）；`Dec_1P` 峰值 `86.07 GB/s`（48 MiB / 8T），为 T4 峰值 `7.71 GB/s` 的 **`11.2×`**。
> 2. **五模式在两台机器上的显存/主机内存口径完全一致，但相对时间代价被 GPU 加速反向放大**：`resident` 从 `594.5 ms` 降到 `28.1 ms`（**`21.2×`**），而 PCIe/DDR5 传输带宽未变，导致 `async_adacode` 相对 `resident` 的额外开销从 T4 的 **`+3.51%`** 升至 **`+169.0%`**（`75.6 ms`）。这是本轮最重要的对照结论：**T4 上被计算掩盖的卸载开销，在 5070 Ti 上完全暴露**。
> 3. **8 核主机显著改善编码积压消化**：`async_adacode` 编码旁路从 T4 的 `47` 次降至 **`3`** 次，`staging_backpressure_waits` 从 `106` 降至 **`3`**，`deadline_wait` 从 `159.03 ms` 降至 **`43.69 ms`**，压缩比从 `1.230×` 升至 **`1.372×`**，预取命中率从 `49.8%` 升至 **`66.7%`**。
> 4. **1F1B 非 LIFO 流水线数值口径与 T4 逐项吻合**（GPU `239.94 → 130.36 MiB`、Host `127.62 → 103.64 MiB`、CR `1.393×`、去重 `400`、准入 `792 / 0 / 0`），但绝对步时仅快 `1.22×–2.29×`——该负载被 32 次 chunk boundary 的软件固定开销主导，GPU 算力优势无法体现。
> 5. **本轮顺带闭合了 T4 报告 §6.2 遗留项 2**：`ChunkCodecSession` 统计快照顺序修复后，1F1B 的 `arena_peak_payload_bytes` 与 `staging_pool_hits` 不再归零（本次分别为 `81.66 MiB` / `1978`）。

---

## 1. 实验目的与对照口径

T4 报告 §6.3 的下一步计划第 1 条即为「在本地多核 CUDA 主机（9800X3D + RTX 5070 Ti）复测」。本轮严格按 T4 报告的三项实验复跑，不改负载、不改脚本参数，唯一变量是硬件：

| 维度 | Colab T4（T4 报告） | 本地 WSL2（本报告） |
|---|---|---|
| 代码版本 | `5674fec` | `eb373bf` + 本地未提交统计修复 |
| GPU | NVIDIA `Tesla T4`（`15,360 MiB`） | NVIDIA `GeForce RTX 5070 Ti`（`16,303 MiB`） |
| CPU | Intel Xeon @ 2.00 GHz，**2 vCPU**（1 物理核 × 2 HT） | AMD 9800X3D，**8 逻辑核** |
| 内存 | — | `22 GiB` WSL2（锁页实测上限 `16.50 GiB`） |
| SIMD 后端 | `x86-AVX2` | `x86-AVX2` |
| CUDA / PyTorch | `PyTorch 2.14.1+cu130` / `CUDA 13.0` | `PyTorch 2.11.0+cu128` / `CUDA 12.8` |
| BF16 执行路径 | `bf16_compute_mode = native` | `bf16_compute_mode = native` |

### 1.1 正确性与不变量校验

- `PYTHONPATH=src <venv>/bin/python -m unittest discover -s tests`（本机 `.venv` 缺 `transformers`，本次使用补齐依赖的独立虚拟环境）：**`Ran 62 tests — OK`**（0 失败、0 跳过）
- 五模式与四模式 1F1B 全部满足 `packed_tensors == unpacked_tensors`（五模式 `342 / 342`；1F1B `1248 / 1248`），且所有卸载模式 `loss_end` 与 `resident` 绝对差 **`0.0`**。
- 1F1B `loss_delta_vs_resident` 四模式均为 `0.0`；五模式 `loss_end` 均为 `10.606456756591797`。

---

## 2. Phase 0 C++17 内核与 HostStore 微基准（`bench_phase0`）

### 2.1 本机 `x86-AVX2`（9800X3D，8 逻辑核）

原始输出归档于 [phase0_wsl_5070ti_bench.txt](phase0_wsl_5070ti_bench.txt)。

| Size (MiB) | Threads | CAPI_2Pass | ZeroCopy_1P | ZeroCopy_NT | Dec_1P | Dec_NT | Store_Sync | BitExact |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8 | 1 | 5.91 GB/s | 18.15 GB/s | **18.93 GB/s** | **20.50 GB/s** | 17.96 GB/s | 17.79 GB/s | PASS |
| 8 | 4 | 14.35 GB/s | **36.19 GB/s** | 24.45 GB/s | 37.92 GB/s | 25.81 GB/s | 24.49 GB/s | PASS |
| 8 | 8 | 18.18 GB/s | **41.95 GB/s** | 30.09 GB/s | 45.32 GB/s | 25.38 GB/s | 24.29 GB/s | PASS |
| 48 | 1 | 6.17 GB/s | 17.09 GB/s | **18.56 GB/s** | 18.59 GB/s | **20.04 GB/s** | 17.83 GB/s | PASS |
| 48 | 4 | 18.32 GB/s | **48.30 GB/s** | 30.62 GB/s | 58.41 GB/s | 28.05 GB/s | 29.50 GB/s | PASS |
| 48 | 8 | 30.63 GB/s | **66.54 GB/s** | 39.08 GB/s | **86.07 GB/s** | 29.36 GB/s | 29.76 GB/s | PASS |

### 2.2 与 T4 逐行对照（单位 GB/s，括号为本机 / T4 倍数）

| Size / Threads | `ZeroCopy_1P` | `Dec_1P` | `CAPI_2Pass` |
|---|---:|---:|---:|
| 8 MiB / 1T | 18.15 / 5.12（**3.55×**） | 20.50 / 6.11（**3.36×**） | 5.91 / 2.06（2.87×） |
| 48 MiB / 1T | 17.09 / 4.47（**3.82×**） | 18.59 / 5.86（**3.17×**） | 6.17 / 1.82（3.39×） |
| 峰值（本机 48 MiB / 8T vs T4 48 MiB / 2T） | 66.54 / 5.38（**12.4×**） | 86.07 / 7.35（**11.7×**） | 30.63 / 2.20（13.9×） |

关键发现：

1. **单核速率提升 `3.2×–3.8×`**：9800X3D 的高主频与大 L3 使单线程 `ZeroCopy_1P` 达 `17–18 GB/s`，已超过 T4 双线程峰值（`5.38–6.07 GB/s`）的 **`3×`**。这直接支撑设计文档 §2.4 对「单核最低 `2.5–3.0 GB/s/core`」的可达性判断——本机单核实测已是该门槛的 **`6×`**。
2. **NT Store 的收益方向与线程数强相关**（与 T4 报告 §3.1 的结论一致但更细）：**单线程**下 NT 在 8 / 48 MiB 分别略优于普通 store（`18.93` vs `18.15`、`18.56` vs `17.09`），但**多线程下 NT 显著落后**（8T / 48 MiB：`39.08` vs `66.54`，慢 `41%`）。原因与 T4 报告一致——NT 绕过 L1/L2 写 WC 缓冲并 `sfence`，多线程并发时 WC buffer 争用与 flush 反而抵消收益。**NT 只应在单线程大块冷写、或多 NUMA 高带宽场景启用，不应作为多线程默认路径**。
3. **8 核聚合效率**：`ZeroCopy_1P` 48 MiB 从 1T `17.09` 到 8T `66.54` 为 `3.89×`（非 8×），`Dec_1P` 从 `18.59` 到 `86.07` 为 `4.63×`。受双通道 DDR5 带宽约束，与设计文档 §2.4 的 `65–85 GB/s` 实测带宽区间吻合（`Dec_1P` 8T `86.07 GB/s` 已触及该上限）。

---

## 3. Phase 0 五模式 CUDA 激活卸载实测与对比

负载与 T4 报告 §4 完全一致：`ToyTransformer(layers=12, batch_size=8, seq_len=256, hidden_size=1024, vocab_size=4096, bf16=native)`，`warmup=1`，`steps=3`，`prefetch_depth=2`，`--staging-budget-mib 256`。归档于 [phase0_wsl_5070ti_cuda_offload.json](phase0_wsl_5070ti_cuda_offload.json) / [phase0_wsl_5070ti_cuda_offload.html](phase0_wsl_5070ti_cuda_offload.html)。

### 3.1 五模式端到端总表（本机）

| Mode | Step Mean (ms) | p50 / p95 (ms) | 相对 `resident` | 相对同步加速 | GPU Peak (MiB) | Host Peak (MiB) | Pinned / Comp Peak (MiB) | D2H Total (MiB) | Stored Total (MiB) | CR | 末端 Loss |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `resident` | **28.1** | 24.7 / 34.0 | 1.000× | — | 876.5 | 0.0 | 0.0 / 0.0 | 0.0 | 0.0 | 1.000× | 10.606457 |
| `raw`（同步） | 87.0 | 86.8 / 95.2 | +209.6% | 1.00× | 606.4 | 692.2 | 692.2 / 0.0 | 2076.7 | 2076.7 | 1.000× | 10.606457 |
| `async_raw` | **39.5** | 44.6 / 44.6 | **+40.6%** | **2.203×** | 610.4 | 516.2 | 516.2 / 0.0 | **1548.7** | 1548.7 | 1.000× | 10.606457 |
| `adacode`（同步） | 152.0 | 150.0 / 157.9 | +440.9% | 1.00× | 606.4 | 505.7 | 64.2 / 441.5 | 2076.7 | 1517.1 | **1.369×** | 10.606457 |
| `async_adacode` | **75.6** | 74.4 / 79.3 | **+169.0%** | **2.011×** | 610.4 | **421.3** | 236.2 / 340.4 | **1548.7** | **1128.6** | **1.372×** | 10.606457 |

### 3.2 与 T4 的直接对照

| Mode | T4 Step (ms) | 本机 Step (ms) | 绝对加速 | T4 相对 `resident` | 本机相对 `resident` | T4 GPU / Host (MiB) | 本机 GPU / Host (MiB) |
|---|---:|---:|---:|---:|---:|---|---|
| `resident` | 594.5 | 28.1 | **21.2×** | 1.000× | 1.000× | 876.5 / 0.0 | 876.5 / 0.0 |
| `raw` | 672.3 | 87.0 | 7.73× | +13.10% | **+209.6%** | 606.4 / 692.2 | 606.4 / 692.2 |
| `async_raw` | 608.8 | 39.5 | 15.4× | +2.41% | **+40.6%** | 610.4 / 516.2 | 610.4 / 516.2 |
| `adacode` | 828.5 | 152.0 | 5.45× | +39.36% | **+440.9%** | 606.4 / 505.7 | 606.4 / 505.7 |
| `async_adacode` | 615.3 | 75.6 | 8.14× | **+3.51%** | **+169.0%** | 606.4 / 453.3 | 610.4 / **421.3** |

**内存口径逐项吻合，验证了负载与实现的一致性**：GPU 峰值（`876.5` / `606.4` / `610.4`）、Host 峰值（`692.2` / `516.2` / `505.7`）、D2H 总量（`2076.7` / `1548.7`）、去重命中（`111` 次 / `528.0 MiB`）、打包张量数（`342`）全部与 T4 一致。唯一差异是 `async_adacode` 的 Host 峰值从 `453.3` 进一步降到 **`421.3 MiB`**，与其更低的编码旁路一致。

**核心对照结论：GPU 越快，卸载的相对时间代价越高。** `resident` 提速 `21.2×`，但卸载路径的传输部分（PCIe + DDR5）没有提速，于是：

- `async_adacode` 相对 `resident` 的额外开销从 `+3.51%`（`+20.8 ms`）放大到 `+169.0%`（`+47.5 ms`）。**绝对增量只多了 `26.7 ms`**，但分母从 `594.5 ms` 缩到 `28.1 ms`。
- 这意味着 T4 报告中「`async_adacode` 步时逼近全驻留基线（仅 `+3.51%`）」这一结论**不可外推到高算力 GPU**。在 5070 Ti 这类卡上，卸载的收益必须用**显存节省**而非**步时**来衡量。
- 但**异步相对同步的加速比反而扩大**：`async_adacode` / `adacode` 从 `1.346×` 升至 **`2.011×`**，`async_raw` / `raw` 从 `1.104×` 升至 **`2.203×`**。异步流水线在高算力下更重要。

### 3.3 调度与内存遥测拆解（本机）

| Mode | Packed / Unpacked | Dedup Hits (免除流量) | Staging Pool Hits / Misses | BP Waits | H2D Overlap Hits | Prefetch Hit Rate | Deadline Wait (ms) | Arena Payload / Committed Peak (MiB) | Encode Bypass | Enc / Dec CPU 时间 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `raw` | 342 / 342 | 0 | — | 0 | 0 | — | 0.0 | — | 0 | 0.0 / 0.0 |
| `async_raw` | 342 / 342 | **111** (`528.0 MiB`) | 231 / 77 (`75.0%`) | 0 | **150** | **80.5%** | **0.05** | — | 0 | 0.0 / 0.0 |
| `adacode` | 342 / 342 | 0 | — | 0 | 0 | — | 0.0 | — | 0 | 115.0 / 99.0 |
| `async_adacode` | 342 / 342 | **111** (`528.0 MiB`) | **449 / 52 (`89.6%`)** | **3** | **100** | **66.7%** | **43.69** | **343.42 / 448.00** (0 overflows) | **3** | 120.0 / 86.0 |

与 T4 对照，8 核主机在**编码积压消化**上的改善是全面的：

| 指标 | T4（2 vCPU） | 本机（8 核） | 方向 |
|---|---:|---:|---|
| 编码旁路次数 | 47 | **3** | 积压基本消失 |
| `staging_backpressure_waits` | 106 | **3** | 背压几乎不再触发 |
| `deadline_wait` (ms) | 159.03 | **43.69** | `-72.5%` |
| 压缩比 | 1.230× | **1.372×** | 旁路减少 → CR 回升 |
| 预取命中率 | 49.8% | **66.7%** | 预解码更早完成 |
| Staging 池命中率 | 88.4% (404/53) | **89.6%** (449/52) | 略升 |
| 锁页峰值 (MiB) | 252.2 | **236.2** | 均严格低于 `256 MiB` 预算 |
| Arena 溢出 | 0 | **0** | 一致 |

**这正是 T4 报告 §4.2 第 3 条的预期**（「若在 `8/12 vCPU` 环境运行将进一步减少 `159.03 ms` 的 `deadline_wait` 与 `47` 次编码旁路」）——本轮实测证实了这一点。

### 3.4 `async_raw` 在本配置下健康，与 §2.3.1 阈值结论一致

本轮 `async_raw` 峰值锁页 `516.2 MiB`，步时 `39.5 ms` 平稳（p50 `44.6` / p95 `44.6`），**未出现退化**。这与 [megatron_adacode_integration_design.md §2.3.1](megatron_adacode_integration_design.md) 的结论一致：退化阈值在 `4 GiB` 与 `8 GiB` 活跃锁页之间，本配置远低于该区间。S2 配置（`batch=16`，`7986 MiB` 锁页）下才退化到 `4–27 s`。

---

## 4. Phase 1 方案 I：单卡 1F1B 非 LIFO 流水线实测（`P=4, M=8`）

配置与 T4 报告 §5 完全一致（脚本默认参数）：`stages=4, microbatches=8, layers_per_stage=2, batch_size=4, seq_len=128, hidden_size=512, warmup=1, steps=2, staging_budget_mib=128, raw_quota_mib=64, slack_ms=2.0`。归档于 [phase1_wsl_5070ti_1f1b.json](phase1_wsl_5070ti_1f1b.json)。

| Mode | 本机 Step (ms) | T4 Step (ms) | 绝对加速 | GPU Peak (MiB) | Host Peak (MiB) | CR | Dedup Hits | Admit `(C / R / BP)` | Loss Δ vs Resident |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `resident` | **92.6** | 211.6 | 2.29× | 239.94 | 0.00 | 1.000× | 0 | 0 / 0 / 0 | 0.0 |
| `raw` | **177.7** | 392.2 | 2.21× | 130.36 | 127.62 | 1.000× | 400 | 0 / 0 / 0 | **0.0** |
| `adacode_strict` | **345.3** | 456.8 | 1.32× | 130.36 | **103.64** | **1.393×** | 400 | 792 / 0 / 0 | **0.0** |
| `adacode_deadline` | 354.0 | 431.3 | 1.22× | 130.36 | **103.64** | **1.393×** | 400 | 792 / 0 / 0 | **0.0** |

结论与分析：

- **数值口径与 T4 逐项完全吻合**：GPU `239.94 → 130.36 MiB`（`-45.7%`）、Host `127.62 → 103.64 MiB`（`-18.8%`）、CR `1.393×`、去重 `400`、准入 `792 / 0 / 0`、打包 `1248 / 1248`。确定性负载在两台机器上给出一致的内存与调度行为。
- **绝对步时仅快 `1.22×–2.29×`，远低于五模式的 `5.5×–21.2×`**：与 T4 报告 §5 的分析一致——该模型每 microbatch 仅 `bs=4, hidden=512`，单 microbatch 计算极短，而 `P=4 × M=8 = 32` 次 chunk boundary 触发频繁 `saved_tensors_hooks` / `bulk_reload_group` 调度与 PCIe 小块传输，**软件固定开销占比被放大**，GPU 算力优势无法体现。**这是 1F1B 验证垫片的固有局限，不是 5070 Ti 的问题。**
- **`adacode_deadline` 在本机反而略慢于 `adacode_strict`（`354.0` vs `345.3`）**，与 T4 上相反（`431.3` vs `456.8`）。两者准入行为完全相同（`792 / 0 / 0`，`--slack-ms 2.0` 下校准表全部判 `compress`），差异仅来自 deadline 路径的调度开销，在计算更快的本机上无法被掩盖。

---

## 5. 两份报告的结论差异与外推边界

| T4 报告结论 | 本机 5070 Ti 复核 | 是否可外推 |
|---|---|---|
| `async_adacode` 步时逼近 `resident`（仅 `+3.51%`） | **`+169.0%`**，不成立 | ❌ **不可外推**：该结论依赖 T4 的低算力把传输开销摊薄 |
| 异步相对同步加速 `1.346×` | **`2.011×`**，方向一致且更强 | ✅ 可外推，且高算力下异步收益更大 |
| `StorageWeakRef` 去重免除 `25.4%` D2H | `528.0 / 2076.7 = 25.4%`，完全一致 | ✅ 确定性行为 |
| Staging 池复用 `88.4%` | **`89.6%`** | ✅ |
| 8/12 vCPU 将减少 `deadline_wait` 与旁路 | 旁路 `47 → 3`，`deadline_wait` `159.03 → 43.69 ms` | ✅ **已证实** |
| NT Store 在低主频少核下劣于普通 store | 单线程略优、多线程显著劣（`41%`） | ⚠️ 需按线程数分档 |
| 1F1B 步时高于 `resident` 因软件固定开销 | 同样成立，且相对差距更大 | ✅ |

---

## 6. 本轮修复与遗留项

### 6.1 相对 T4 报告 §6.2 的收尾

T4 报告 §6.2 第 2 条记录：`run_1f1b_offload_bench.py` 在退出 `with session:`（即 `session.close()` 清空 `self.host_store`）之后才读 `session.stats()`，导致 `arena_peak_payload_bytes` 与 `staging_pool_hits` 显示为 `0`。**本轮已修复**：快照移入 `with` 块内、紧接步循环之后。修复后本轮 1F1B 正常报出 `arena_peak_payload_bytes = 81.66 MiB` / `staging_pool_hits = 1978`（`adacode_strict`）。

T4 报告 §6.2 第 1 条（notebook 末格字段名）同样已在本轮修复：`case["mean_step_s"]` / `case["gpu_peak_allocated_bytes"]` 改为 `case["training"]["step_time_mean_s"]` / `case["training"]["peak_gpu_allocated_bytes"]`。

### 6.2 与设计文档的衔接

- [megatron_adacode_integration_design.md §2.3.1](megatron_adacode_integration_design.md) 的 `async_raw` 退化归因修正（本配置锁页 `516.2 MiB` 健康、S2 配置 `7986 MiB` 退化）与本轮数据互为印证。
- [megatron_adacode_integration_design.md §4.2](megatron_adacode_integration_design.md) 已记录：megatron-core `0.20.1` 的 FGAO 位于 `pipeline_parallel/`（非 `activation_policy/offload/`），且接缝验证**不需要 TE**——已由 [run_megatron_fgao_seam_smoke.py](../scripts/run_megatron_fgao_seam_smoke.py) 验证（`resident` `836.6 MiB` → `fgao` `576.4 MiB`，卸载 `616.2 MiB/step`，`loss_end` 差 `0.0`）。

### 6.3 下一步

1. 本轮五模式与 1F1B 均为小负载（锁页峰值 `≤ 692 MiB`）。在 5070 Ti 上要评估卸载的真实价值，需要在**显存受限**而非**步时受限**的规模下测量——即让 `resident` 逼近 16 GB 物理显存边界，使卸载的收益体现为「能否跑起来」而非「跑多快」。
2. Phase 1 接缝已可脱离 TE 验证，下一步是把 `ChunkCodecSession` / `CompressedHostStore` 接入 `ChunkOffloadHandler.offload()` / `reload()` 两个方法（见设计文档 §3.3 的接缝面修正）。
