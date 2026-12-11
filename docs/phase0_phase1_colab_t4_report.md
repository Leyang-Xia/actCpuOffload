# Phase 0 C++17 主机引擎 + Phase 1 1F1B 方案 Colab Tesla T4 实测报告

> **实验结论速览（Google Colab `Tesla T4` / commit `5674fec`）**：
> 1. **C++17 Zero-Copy 内核吞吐最高提升 `3.37×`**：在 Colab `x86-AVX2`（2 vCPU Intel Xeon @ 2.00 GHz）上，`ZeroCopy_1P` 相对旧 2-Pass C-ABI 从 `1.80 → 6.07 GB/s`（`8 MiB / 2T`，`3.37×`）、从 `1.82 → 4.47 GB/s`（`48 MiB / 1T`，`2.46×`）；解压 `Dec_1P` 达 `7.35–7.71 GB/s`。在本地 Apple M5（`ARM64-NEON`）上，48 MiB / 1T 从 `4.83 → 15.13 GB/s`（`3.13×`），4T 解压 `Dec_NT` 达 `60.75 GB/s`（8T 达 `70.31 GB/s`）。
> 2. **`async_adacode` 步时逼近全驻留基线（仅 `+3.51%`），并保持 `0.0 MiB` 额外显存膨胀**：在 12 层（`bs=8, seq=256, hidden=1024, bf16=native`）负载下，即便主机仅 **2 vCPU**：
>    - `async_adacode` 单步耗时 **`615.3 ms`**（较同步 `adacode` `828.5 ms` 提速 **`1.346× / -25.7%`**，甚至快于同步 `raw` `672.3 ms` `-8.48%`，相对全驻留 `resident` `594.5 ms` 仅多 `+20.8 ms` / `+3.51%`）；
>    - GPU 显存峰值与同步 `raw` / `adacode` 完全持平（`876.5 → 606.4 MiB`，节省 **`270.1 MiB / -30.8%`**），彻底消除异步预取下的显存反弹；
>    - `StorageWeakRef` 去重单步免除 **`528.0 MiB` D2H 流量（`-25.4%`，111 hits）**；`PinnedStagingPool` 复用命中率 **`88.4%`（404 hits / 53 misses）**；`SharedArenaPool` 零溢出分配（payload 峰值 `350.17 MiB` / committed `448.0 MiB`），整机 Host 峰值压降至 **`453.3 MiB`**（较同步 `raw` `692.2 MiB` 节省 **`34.5%`**）。
> 3. **Phase 1 方案 I（`P=4, M=8` 1F1B 非 LIFO 流水线）零误差通过**：`raw` / `adacode_strict` / `adacode_deadline` 三种卸载模式与 `resident` 末端 loss 差值均为 **`0.0`**，GPU 显存从 `239.94 MiB` 降至 **`130.36 MiB`（`-45.7%`）**，`adacode_strict` 与 `adacode_deadline` 实现 **`1.393×`** 主机压缩比与 **`400` 次去重命中**。
> 4. **全量真机单元测试 0 跳过通过**：C++ `test_adacode`、`test_runtime` 与 Python **`62/62` 测试（耗时 `7.057 s`）** 在真实 CUDA T4 环境下全部通过。

---

## 1. 实验背景与升级内容

相对上一阶段基线（见 [async_adacode_experiment_report.md](async_adacode_experiment_report.md)，commit `6867728`），本次实测对应 [megatron_adacode_integration_design.md](megatron_adacode_integration_design.md) 中 **Phase 0（工程底座全面升级）** 与 **Phase 1 方案 I（1F1B Chunk / Schedule Shim 独立验证）** 的首轮端到端落地：

1. **C++17 Zero-Copy 内核与并行调度**：消除旧 C-ABI 每次编码内部 `std::vector` + 2-Pass 直方图开销，新增采样指数直方图/Prior 拟合（`fit_prior_sampled`）、直接写目标指针（`encode_into` / `decode_into`）、多租户 `ParallelExecutor` 与全局原子早停。
2. **原生 `CompressedHostStore` 与物理内存池**：在 C++17 侧实现 64B 对齐 `SharedArenaPool`（payload `+12B` 偏置保证 ADAC body 32B 对齐、$O(\log N)$ coalescing 与 `shrink_tail`）、`ExcRatioQuantilePredictor` 及 2 MiB 分片优先级调度队列（支持 `promote_job` 与原子 `cancel_job`）。
3. **Python Async/Sync 运行时闭环优化**：
   - 安全去重：`(data_ptr, storage_offset, shape, stride, dtype, _version)` 键结合 `StorageWeakRef` 校验，消除 `torch.Tensor` 同存储多消费者的重复 D2H/编码与悬空地址误命中风险；
   - 分桶 `PinnedStagingPool`：4-sub-power-of-2 分桶复用 + 可配暂存预算反压；
   - 事件就绪解耦与两段式拆分预取：`actc-d2h-watcher` + `actc-encode-reaper` 解耦 CUDA D2H 查询与工作线程；Stage 1 纯后台 CPU 解码、Stage 2 主线程按需/1-ahead 重叠 H2D；默认关闭事件硬件计时以降低同步开销。
4. **Phase 1 `ChunkCodecSession` 1F1B 验证垫片**：围绕 `(pp_stage, vp_stage, mb_idx, layer_id, module_group)` 管理非 LIFO 激活生命周期，内置 `WarmupCalibrationTable` 与三路准入控制（`compress` / `raw_pinned` / `backpressure_compress`）。

---

## 2. 实验环境、GPU 分配情况与正确性校验

### 2.1 Colab GPU 探测与运行环境

实测通过本地 `colab` CLI 依优先级 `H100 → A100 → L4 → T4` 探测可用算力：
- `H100`：服务端拒绝（账号无 `H100` 配额/权限）；
- `A100`：首次分配返回 `503 Service Unavailable`，实验结束前再次 35s 超时探测仍无空闲资源；
- `L4`：两次分别在 50s、35s 窗口内超时未获分配（均已及时清理）；
- **`Tesla T4`**：成功分配并执行完整验证流程，实验结束后已释放全部 VM（`Active assignments: 0`）。

| 维度 | Colab 实测环境 | 本地对照环境（C++ 微基准） |
|---|---|---|
| 代码版本 | `5674fec`（分支 `feat/cuda-adacode-offload`） | 同右 |
| GPU | NVIDIA `Tesla T4`（`15,360 MiB`，Driver `580.82.07`） | Apple M5（无 NVIDIA GPU，仅 C++/CPU 仿真） |
| CPU | Intel Xeon @ 2.00 GHz，**2 vCPU**（1 物理核 × 2 HT） | Apple M5，10 核 CPU |
| SIMD 后端 | `x86-AVX2`（VM 支持 AVX2 / AVX-512） | `ARM64-NEON` |
| CUDA / PyTorch | `PyTorch 2.14.1+cu130` / `CUDA 13.0` | — |
| BF16 执行路径 | `bf16_compute_mode = native`（PyTorch 2.14 探测通过） | — |

### 2.2 全量正确性与不变量校验

- `./native/build/test_adacode`：**`ALL TESTS PASSED (SIMD=x86-AVX2, byte-for-byte baseline equivalence)`**
- `./native/build/test_runtime`：**`ALL TESTS PASSED`**
- `PYTHONPATH=src python3 -m unittest discover -s tests -v`：**`Ran 62 tests in 7.057s — OK`（0 跳过、0 失败，包含真实 CUDA 同步与异步回归用例）**
- 五模式训练与四模式 1F1B 所有卸载分支均满足 `packed_tensors == unpacked_tensors` 且 `loss_delta == 0.0`。

---

## 3. Phase 0 C++17 内核与 HostStore 微基准（`bench_phase0`）

对比旧 2-Pass C-ABI（`CAPI_2Pass`）、单遍零拷贝写入（`ZeroCopy_1P` / `ZeroCopy_NT`）、零拷贝解码（`Dec_1P` / `Dec_NT`）以及经 `SharedArenaPool` + predictor + adjuster 完整同步链路（`Store_Sync`）：

### 3.1 Colab `x86-AVX2`（Intel Xeon 2 vCPU）

| Size (MiB) | Threads | CAPI_2Pass | ZeroCopy_1P | ZeroCopy_NT | Dec_1P | Dec_NT | Store_Sync | BitExact |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8 | 1 | 2.06 GB/s | 5.12 GB/s | 4.76 GB/s | 6.11 GB/s | 5.30 GB/s | 5.06 GB/s | PASS |
| 8 | 2 | 1.80 GB/s | **6.07 GB/s** | 4.54 GB/s | **7.71 GB/s** | 5.36 GB/s | 4.41 GB/s | PASS |
| 48 | 1 | 1.82 GB/s | 4.47 GB/s | 4.40 GB/s | 5.86 GB/s | 5.11 GB/s | 4.31 GB/s | PASS |
| 48 | 2 | 2.20 GB/s | **5.38 GB/s** | 4.33 GB/s | **7.35 GB/s** | 5.25 GB/s | 4.11 GB/s | PASS |

- **单编排去开销立竿见影**：单线程下 `ZeroCopy_1P` 相对 `CAPI_2Pass` 在 8 MiB / 48 MiB 分别提速 **`2.49×`** 与 **`2.46×`**（`Store_Sync` 带 `SharedArenaPool` + 在线分位数预测也维持 `4.31–5.06 GB/s`，仅损失 `~2–4%`）；2 线程下 8 MiB `ZeroCopy_1P` 达 **`6.07 GB/s`（`3.37×`）**，`Dec_1P` 达 **`7.71 GB/s`**。
- **为什么在 2 vCPU 虚拟化 Xeon 上 `Dec_NT` / `ZeroCopy_NT` 低于普通 store**：NT store（`_mm256_stream_si256`）绕过 L1/L2 直接写入 WC（Write-Combining）缓冲并执行 `sfence`，在单物理核 2 超线程共享 L1/L2 且仅 1 个内存通道的低主频云主机小规模/中规模写下，`sfence` 与 WC buffer flush 反而削弱单核流式缓存写命中率；`NT` 主要针对高带宽多 NUMA/多核（8–64 核）大张量（数十 MiB 以上）RFO 内存墙场景。

### 3.2 本地对照：`ARM64-NEON`（Apple M5, `hw_threads=10`）

| Size (MiB) | Threads | CAPI_2Pass | ZeroCopy_1P | ZeroCopy_NT | Dec_1P | Dec_NT | Store_Sync | BitExact |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8 | 1 | 5.29 GB/s | 15.49 GB/s | 15.57 GB/s | 19.09 GB/s | 18.98 GB/s | 15.49 GB/s | PASS |
| 8 | 4 | 14.86 GB/s | **36.19 GB/s** | 34.60 GB/s | 47.55 GB/s | **49.85 GB/s** | 35.52 GB/s | PASS |
| 8 | 8 | 16.57 GB/s | 31.61 GB/s | 31.50 GB/s | 51.67 GB/s | 51.30 GB/s | 35.85 GB/s | PASS |
| 48 | 1 | 4.83 GB/s | 14.95 GB/s | **15.13 GB/s** | 18.51 GB/s | 18.85 GB/s | **15.13 GB/s** | PASS |
| 48 | 4 | 16.44 GB/s | **38.14 GB/s** | **38.14 GB/s** | 53.78 GB/s | **60.75 GB/s** | 36.55 GB/s | PASS |
| 48 | 8 | 17.57 GB/s | 32.92 GB/s | 32.81 GB/s | 68.94 GB/s | **70.31 GB/s** | 36.21 GB/s | PASS |

---

## 4. Phase 0 五模式 CUDA 激活卸载实测与对比

本轮在 T4 上采用更大规模测试载荷：`ToyTransformer(layers=12, batch_size=8, seq_len=256, hidden_size=1024, vocab_size=4096, bf16=native)`，`warmup=1`，测量 `steps=3`，`prefetch_depth=2`，`--staging-budget-mib 256`（归档于 [phase0_colab_t4_cuda_offload.json](phase0_colab_t4_cuda_offload.json) 与 [phase0_colab_t4_cuda_offload.html](phase0_colab_t4_cuda_offload.html)）。

### 4.1 五模式端到端总表

| Mode | Step Mean (ms) | p50 / p95 (ms) | 相对 `resident` | 相对同步加速 | GPU Peak (MiB) | Host Peak (MiB) | Pinned / Comp Peak (MiB) | D2H Total (MiB) | Stored Total (MiB) | CR | 末端 Loss |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `resident` | 594.5 | 593.5 / 597.5 | 1.000× | — | 876.5 | 0.0 | 0.0 / 0.0 | 0.0 | 0.0 | 1.000× | 10.606411 |
| `raw`（同步） | 672.3 | 672.5 / 673.3 | +13.10% | 1.00× | 606.4 | 692.2 | 692.2 / 0.0 | 2076.7 | 2076.7 | 1.000× | 10.606411 |
| `async_raw` | **608.8** | 608.8 / 609.2 | **+2.41%** | **1.104×** | 610.4 | 516.2 | 516.2 / 0.0 | **1548.7** | 1548.7 | 1.000× | 10.606411 |
| `adacode`（同步） | 828.5 | 815.6 / 852.0 | +39.36% | 1.00× | 606.4 | 505.7 | 64.2 / 441.5 | 2076.7 | 1517.1 | **1.369×** | 10.606411 |
| `async_adacode` | **615.3** | 614.1 / 618.8 | **+3.51%** | **1.346×** | **606.4** | **453.3** | 252.2 / 230.7 | **1548.7** | **1259.0** | 1.230× | 10.606411 |

### 4.2 Phase 0 新特性调度与内存遥测拆解

| Mode | Packed / Unpacked | Dedup Hits (免除流量) | Staging Pool Hits / Misses | BP Waits | H2D Overlap Hits | Prefetch Hit Rate | Deadline Wait (ms) | Arena Payload / Committed Peak (MiB) | Encode Bypass | Enc / Dec CPU 时间 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `raw` | 342 / 342 | 0 | — | 0 | 0 | — | 0.0 | — | 0 | 0.0 / 0.0 |
| `async_raw` | 342 / 342 | **111** (`528.0 MiB`) | 231 / 77 (`75.0%`) | 0 | **150** | **80.5%** | **0.11** | — | 0 | 0.0 / 0.0 |
| `adacode` | 342 / 342 | 0 | — | 0 | 0 | — | 0.0 | — | 0 | 422.1 / 390.6 |
| `async_adacode` | 342 / 342 | **111** (`528.0 MiB`) | **404 / 53 (`88.4%`)** | 106 | **79** | 49.8% | 159.03 | **350.17 / 448.00** (0 overflows) | 47 | 365.0 / 211.2 |

关键发现：
1. **端到端时间代价大幅收敛**：虽然本轮主机仍是 **2 vCPU** 瓶颈且激活体量相比上轮 T4 实验（`6L B=4 H=768`, `150.6 MiB/step`）扩大至 **`4.6×`（`692.2 MiB/step`）**，`async_adacode` 相对 `resident` 额外耗时从上轮（commit `6867728`）的 **`+102.8%`**（`85.7 → 173.9 ms`）骤降至 **`+3.51%`**（`594.5 → 615.3 ms`），较同步 `adacode`（`828.5 ms`）加速 **`1.346×`（`-25.7%`）**，且比同步 `raw`（`672.3 ms`）还快 **`8.48%`**。
2. **`StorageWeakRef` 去重消除 `25.4%` D2H/H2D 与编码负荷**：3 步累计 `342` 次保存张量中精准识别 `111` 次同存储复算张量（如 LayerNorm 输出馈给 Q/K/V 及 MLP Up），D2H 总流量从 `2076.7 MiB` 直接降到 `1548.7 MiB`，同时保持 `loss_end` 绝对差 **`0.0`**。
3. **`PinnedStagingPool` 有效约束锁页峰值**：在 `--staging-budget-mib 256` 约束下，`async_adacode` 的 `peak_pinned_bytes` 严格控在 **`252.2 MiB`**（对比上轮无界 `async_adacode` 锁页峰值占比从 `125.1 / 150.6 = 83.1%` 压低至 `252.2 / 692.2 = 36.4%`），缓存桶复用命中率达 **`88.4%`（`404 / 457`）**；`106` 次 `staging_backpressure_waits` 说明反压逻辑已实打实介入，若在 `8/12 vCPU` 环境运行将进一步减少 `159.03 ms` 的 `deadline_wait` 与 `47` 次编码旁路。
4. **`SharedArenaPool` 零溢出分配**：`arena_overflow_count == 0`，峰值 payload `350.17 MiB`、committed `448.00 MiB`，结合 `pinned` 错峰使整机 Host 峰值较同步 `raw` 下降 **`34.5%`**（`692.2 → 453.3 MiB`）。
5. **GPU 显存零膨胀**：`async_adacode` 峰值 `606.4 MiB` 与同步 `raw` / `adacode` 完全一致（相比 `resident` `876.5 MiB` 省 **`270.1 MiB / -30.8%`**）。

> **说明**：两轮 T4 测量的负载规模不同（`6867728` 为 `6L, B=4, H=768`、`resident=85.7 ms`；`5674fec` 为 `12L, B=8, H=1024`、`resident=594.5 ms`），绝对步时随计算强度同步提升，这里主要观察的是各模式相对 `resident` 与 `raw` 的相对开销比例及去重/内存控制收益。

---

## 5. Phase 1 方案 I：单卡 1F1B 非 LIFO 流水线实测（`P=4, M=8`）

通过 [run_1f1b_offload_bench.py](../scripts/run_1f1b_offload_bench.py) 构造 4 阶段、8 微批次（Warmup 3 个微批次驻留，稳态 `1F1B`，Cooldown 收尾）的真 PyTorch Autograd 非 LIFO 调度验证，负载：`layers_per_stage=2, batch_size=4, seq_len=128, hidden_size=512, warmup=1, steps=2, staging_budget_mib=128, raw_quota_mib=64, slack_ms=2.0`（数据归档于 [phase1_colab_t4_1f1b.json](phase1_colab_t4_1f1b.json)）：

| Mode | Step Mean (ms) | GPU Peak (MiB) | Host Peak (MiB) | CR | Dedup Hits | Admit `(C / R / BP)` | Loss Δ vs Resident |
|---|---:|---:|---:|---:|---:|---|---:|
| `resident` | 211.6 | 239.94 | 0.00 | 1.000× | 0 | 0 / 0 / 0 | 0.0 |
| `raw` | 392.2 | 130.36 | 127.62 | 1.000× | 400 | 0 / 0 / 0 | **0.0** |
| `adacode_strict` | 456.8 | 130.36 | **103.64** | **1.393×** | 400 | 792 / 0 / 0 | **0.0** |
| `adacode_deadline` | **431.3** | 130.36 | 104.31 | **1.393×** | 400 | 792 / 0 / 0 | **0.0** |

结论与分析：
- **非 LIFO 调度下零误差与高显存削减**：所有模式 `loss_delta == 0.0`，GPU 显存从 `239.94 MiB` 压降至 **`130.36 MiB`（`-45.7%`）**；`ChunkCodecSession` 捕获了 `400` 次去重命中并将 Host 峰值从 `127.62 MiB` 降至 `103.64 MiB`（`-18.8%`）。
- **为何 T4 上 1F1B 绝对步时高于 `resident`（`211.6 → 392.2–456.8 ms`）**：该验证模型每 microbatch 仅 `bs=4, hidden=512`（总权重仅 ~25M，单 microbatch 前/反向计算极短约数毫秒），而 32 次 chunk boundary（`P=4 × M=8`）触发频繁 `saved_tensors_hooks`、`bulk_reload_group` 调度与 PCIe 小块传输，暴露在 2 vCPU 下形成软件固定开销占比放大；后续需在更大计算/通信比及高核数主机验证。
- **`adacode_deadline` 本轮准入行为**：在 `--slack-ms 2.0` 下，由于 `hidden=512` 单张量估算解码+H2D耗时小于阈值（`2.0 × 0.8 = 1.6 ms`），校准表均判定为 `compress`（`792 / 0 / 0`），同时允许阶段内紧边界旁路让步时较 `adacode_strict` 减少 `25.5 ms`。

---

## 6. 实机验证暴露的问题、已合入修复与后续收尾项

### 6.1 本次验证过程中发现并已修复提交的问题（commit `5674fec`）

1. **`raw` / `async_raw` 模式下 `PinnedStagingPool` 误卡死（实机挂起 >300s 根因）**：
   - 初次在 T4 执行 `--mode all --staging-budget-mib 256` 时，进程在 `raw` / `async_raw` 阶段因前向累计激活（`692.2 MiB`）超过 `256 MiB`，后续每次 `PinnedStagingPool.acquire()` 触发 `futex_wait_queue` 阻塞直至 5s 超时（`~300s`）。
   - 修复：在 [cuda_adacode.py](../src/act_cpu_offload/offload/cuda_adacode.py)、[async_cuda_adacode.py](../src/act_cpu_offload/offload/async_cuda_adacode.py) 与 [chunk_session.py](../src/act_cpu_offload/offload/chunk_session.py) 中，仅对具备异步压缩/释放闭环的模式启用 `budget_bytes`，对持久驻留锁页的 `raw` / `async_raw` 保持 `budget_bytes=0`（只复用分桶、不做阻塞限流），并已在 [test_cuda_offload.py](../tests/test_cuda_offload.py) 增补回归用例。
2. **[phase0_adacode_colab.ipynb](../notebooks/phase0_adacode_colab.ipynb) CLI 参数笔误**：将调用 `scripts/run_cuda_adacode_offload.py` 的 `--json-out` / `--html-out` 修正为脚本实际支持的 `--output` / `--html`。

### 6.2 待顺手补齐的展示/统计细节（不影响正确性）

1. **Notebook 末格读取字段名**：[phase0_adacode_colab.ipynb](../notebooks/phase0_adacode_colab.ipynb) 结果打印单元目前引用顶层 `case["mean_step_s"]` 与 `case["gpu_peak_allocated_bytes"]`，实际 `phase0_colab_t4_cuda_offload.json` 中它们位于 `case["training"]["step_time_mean_s"]` 与 `case["training"]["peak_gpu_allocated_bytes"]`。
2. **`ChunkCodecSession.close()` 统计缓存顺序**：[run_1f1b_offload_bench.py](../scripts/run_1f1b_offload_bench.py) 在退出 `with session:`（执行 `session.close()` 清空 `self.host_store`）之后再读取 `session.stats()`，导致 [phase1_colab_t4_1f1b.json](phase1_colab_t4_1f1b.json) 中 `arena_peak_payload_bytes` 与 `staging_pool_hits` 显示为 `0`（可在 `close()` 内先快照一次 `host_store.stats()` 缓存）。

### 6.3 下一步验证计划

1. 在 Colab `L4`（8 vCPU）/`A100`（12 vCPU）或本地多核 CUDA 主机（9800X3D + RTX 5070 Ti）复测大激活工作负载（`L=24, B=16, S=512, H=2048`）与 `--slack-ms` 压力档，验证多核吞吐下 `adacode_deadline` 三路准入触发比例及 `NT stores` 收益。
2. 若多核 + 大激活实测达标，按 [megatron_adacode_integration_design.md](megatron_adacode_integration_design.md) 进入 Phase 2（Megatron-Core `fine_grained_activation_offloading` 原型接入与 TE Custom-op slot 复用测试）。
