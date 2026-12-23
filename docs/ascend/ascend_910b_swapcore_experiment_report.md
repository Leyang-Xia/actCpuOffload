# 昇腾 910B + 鲲鹏 ARM64 MindSpeed MM SwapCore AdaCode 实测实验报告（Stage 3 + Sync #2 + Sync #3 + Sync #4）

> **口径声明**：本文严格执行 [AGENTS.md](../../AGENTS.md) 的唯一压缩率口径 **$\left(1 - \frac{\text{压后大小}}{\text{压前大小}}\right) \times 100\%$**（压后大小计入 `allocated_bytes + metadata_bytes + raw_fallback_bytes`，无压缩 `0.00%`，膨胀记负值）；跨组主机内存对比唯一使用 **`host_total_peak_bytes`**（`pinned_peak_bytes` 仅反映 DMA 暂存槽，不可替代宿主总内存）；受同机 vLLM 租户 CPU 抖动影响，所有步时结论仅采用**同窗口相邻对照**。
>
> **文档分工**：本文只归档实测结果和据此得到的结论。给内网执行的同步步骤、操作红线和回传要求写在 [deepseek_handoff_and_feedback_protocol.md](deepseek_handoff_and_feedback_protocol.md)。
>
> **状态总评**：**Phase A 全部门禁完整闭环（四门禁全 PASS，正式 GO to Phase B）**。在 Qwen3-VL-8B 真权重 4 卡 FSDP2（`NON_MEGATRON=true`）训练中，工作集由 `46.69 MiB/rank`（`cutoff_len=1024`）放量 24 倍至 **`1133.44 MiB/rank`**（`cutoff_len=4096`）后：
> 1. **确定性去校验四门禁全 PASS（Sync #3 T1）**：`deter_native`（`verify_roundtrip=false`）10/10 步 loss 与 grad_norm 逐行完全一致，有效压缩率 **`28.64%`**，宿主总峰值降幅 **`-25.87%`**（`1133.44 → 840.16 MiB`），且同窗口稳态 p50 **`3.333 s`**（`ct1`）/ **`3.060 s`**（`ct2`）全面追平并优于确定性基线 **`3.361 s`**，彻底闭环 Sync #2 的 `+1.86 s` 缺口；
> 2. **异步容量甜点区锁定（Sync #3 T2）**：推荐默认配置 **`native_arena + capacity_mb=128 + enable_prefetch=true + codec_threads=2`**，使 **`88.0%`** 卸载量进入压缩、有效压缩率 **`28.54%`**、宿主峰值 **`854.69 MiB`**（`-24.59%`，仅比 `cap0` 多 `+14.5 MiB / +1.73%`，且复现运行逐字节一致），同窗口稳态步时 p50 **`2.752–2.761 s`**（相对 `baseline_cap128` `3.088 s` 提速 **`-10.6%` 至 `-10.9%`**）。

---

## 1. 实验环境、软件栈与补丁验收

| 维度 | 实测配置 |
|---|---|
| **硬件平台** | Kunpeng ARM64（192 核）+ Ascend 910B（本次使用 4 卡 FSDP：`chips 4,5,6,7`；`0–3` 卡被同机 vLLM 占用） |
| **模型与权重** | `Qwen3-VL-8B` 真实 HuggingFace 权重（17 文件 sha256 校验通过，`load_format: hf`，`36` 层 × `4096`） |
| **框架与分支** | `MindSpeed-MM@2b5ed5484eee3578e917ce5002d69461e9c3dc43` + `actCpuOffload` 补丁套件 **Patch v2**（sha256 `64053ac7e4fdccdf...`） |
| **原生编解码后端** | C++17 `ARM64-NEON`，`selector: contiguous_opt`，`block_shift: 10`，`min_tensor_bytes: 4096`，`min_net_saving_ratio: 0.05` |
| **控制变量隔离** | `NON_MEGATRON=true`、`OMP_NUM_THREADS=1`、`parallel.fsdp_plan.cpu_offload: false`、`training.optimizer: adamw`、`op_replay_scopes: []`、`quantizer: null`、`micro_batch=1` |
| **Patch v2 真机 UT** | 4 套 SwapCore UT（`test_swap_core.py` / `test_slab_preallocation.py` / `test_act_stash.py` / `test_swap_core_adacode.py`）：**`96 passed / 1 skipped / 0 failed`（18.90 s）**；`ConfigManager` 零配置警告 |

---

## 2. 阶段一实测：Stage 3 轻量载荷穿刺（`cutoff_len=1024`，`46.69 MiB/rank`）

统一条件：4 卡 FSDP、8 条合成样本、6 步、`micro_batch=1`、`capacity_mb=0`、`enable_prefetch=false`、`codec_threads=1`。

### 2.1 压缩率与无损保真度

| 指标 | 实测值 | 说明 |
|---|---:|---|
| 每 rank 每步 stashes / pops | `63 put` / `36 pop` | 其中 `27` 个 stash 当步从未读回（在 `step_end()` 释放） |
| 每 rank 每步压缩字节 | `46.69 MiB → 33.30 MiB` | 元数据 `3.3 KiB/步`（累计 `0.30 MiB`） |
| **端到端有效压缩率** | **`28.62%`** | `cpu_bytes` / `slab2g` / `native_arena` 三组一致（超 `>= 20.0%` 门禁） |
| 独立 CPU 微基准压缩率（63 块） | **`29.16%`** | 63/63 块逐字节 roundtrip 通过 |
| 压缩结果分布 | `1512/1512 compressed` | `fallback_unsupported / insufficient_saving / error = 0 / 0 / 0` |
| 确定性保真（6 步） | **逐位一致（6/6 步）** | `deter_baseline_1/2` 与 `deter_adacode_verify` 从 `4.459684 / 108.429` 至 `0.0788583 / 15.359` 逐位一致 |
| 非确定性基线噪声基准 | 最高 `3.9%/步` | 两次完全相同的基线自跑即存在最高 `3.9%` 抖动，基线 vs 压缩 `1.8%–3.2%` 落在噪声内 |

### 2.2 宿主内存峰值与稳态步时（Stage 3，每 rank）

| 实验组 | 配置说明 | `pinned_peak` (MiB) | 压缩存储 (MiB) | **`host_total_peak` (MiB)** | 宿主峰值降幅 | 进程 RSS (MiB) | 稳态步时中位数 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline` / `baseline_rep` | 无压缩，`slab=null`（按需），非确定性（含重复对照） | 46.69 | 0.00 | **46.69** | — | 2543 | 1673 / 1703 |
| `adacode_ondemand` | 压缩开，`storage=cpu_bytes`，`slab=null`，`ct=1` | 0.88 | 33.33 | **34.20** | **`-26.75%`** | 2585 | 1663 |
| `adacode_slab2g` | 压缩开，`storage=cpu_bytes`，`slab=2048 MiB`（预分配池），`ct=1` | 2048.00 | 33.32 | 2082.20 | `+4359.6%`（池滞留） | 2575 | 1706 |
| `adacode_native_arena` | 压缩开，`storage=native_arena`（16 MiB 块），`slab=null`，`ct=1` | 0.88 | 33.33 | **33.33** | **`-28.61%`** | 2564 | 1702 |
| `deter_baseline_1` / `_2` | 无压缩，`slab=null`，确定性模式（两次复现对照） | 46.69 | 0.00 | 46.69 | — | — | 1513 / 1509 |
| `deter_adacode_verify` | 压缩开，`storage=cpu_bytes`，`slab=null`，`ct=1`，确定性 + `verify_roundtrip=true` | 0.88 | 33.33 | 34.20 | `-26.75%` | — | 1637 |

- `adacode_ondemand`（`34.20 MiB`）与 `adacode_native_arena`（`33.33 MiB`）的 `0.87 MiB` 差值源自 `cpu_bytes` 模式常驻复用的编码 scratch 缓冲（`workspace_bytes`）。
- Pinned 峰值 `46.69 → 0.88 MiB`（降幅 `98.12%`）仅反映 DMA 暂存解耦，**不可替代**宿主总内存降幅。

---

## 3. 阶段二实测：Sync #2 长序列 24× 放量（`cutoff_len=4096`，`1133.44 MiB/rank`）

统一条件：4 卡 FSDP（`chips 4–7`）、实际样本长度 **3856 tokens**、16 条合成样本、10 步、`micro_batch=1`、`capacity_mb=0`（除 `cap1024` 组外）、Patch v2 运行。

### 3.1 压缩率与无损保真度

| 指标 | 实测值 | 结论 |
|---|---:|---|
| 确定性 10 步 loss & grad_norm | `5.424102 / 462.292 → ...` **逐行完全一致** | **PASS（100% 数值等价）** |
| 确定性 `verify_roundtrip` | **2520 / 2520 块零错误**（10 步 × 4 卡 × 63 块） | **PASS（逐块无损）** |
| 压缩结果分布 | `compressed=2520`，`unsup / insuff / error = 0 / 0 / 0` | 零回退、零错误 |
| 每步 4 卡总字节 | `4491.0 MiB → 3205.9 MiB`（含元数据 `51.8 KiB`） | 单卡工作集 **`1133.44 MiB`**（Stage 3 的 24×） |
| **有效压缩率** | 逐步 **`28.61%–28.66%`**（生命周期 **`28.64%`**） | `ct2`: `28.63%–28.66%`；`ct4`: `28.64%–28.66%`；`cap1024`: **`28.74%`** |

> 非确定性组 10 步后在 16 条合成样本上过拟合至 `loss ≈ 0.001455`（`grad_norm: 0.902 vs 1.079`，相对差 `17.7%`），该漂移源于饱和区极小值的非确定性放大而非压缩误差（`04_parse_ab_results.py` 已增补 `--non-deterministic` 模式区分该场景）。

### 3.2 主机内存峰值对比（每 rank，MiB；跨组唯一主口径 `host_total_peak_bytes`）

| 实验组 | 配置说明 | `pinned_peak` | 步末滞留 | **`host_total_peak`** | 相对基线降幅 | 压缩存储峰 | `workspace` | `native_arena` committed 峰 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` / `baseline_rep` | 无压缩，`slab=null`，`cap=0`，`prefetch=false`（含重复对照） | 1133.44 | 0.00 | **1133.44** | — | 0.0 | 0.0 | — |
| `adacode_ondemand` (`ct1`) | 压缩开，`storage=cpu_bytes`，`slab=null`，`cap=0`，`ct=1` | 31.06 | 0.00 | **871.20** | **`-23.13%`** | 809.1 | 31.1 | — |
| `adacode_native` (`ct1`) | 压缩开，`storage=native_arena`，`slab=null`，`cap=0`，`ct=1` | 31.06 | 0.00 | **840.16** | **`-25.87%`** | 809.1 | 0.0 | **848.0** |
| `native_ct2` / `native_ct4` | 压缩开，`storage=native_arena`，`slab=null`，`cap=0`，`ct=2` / `4` | 31.06 | 0.00 | **840.16** | **`-25.87%`** | 809.1 | 0.0 | **848.0** |
| `baseline_cap1024` | 无压缩，`slab=null`，`cap=1024 MiB`，`prefetch=true` | 1133.44 | 0.00 | 1133.44 | — | 0.0 | 0.0 | — |
| `native_cap1024` | 压缩开，`storage=native_arena`，`slab=null`，`cap=1024 MiB`，`prefetch=true`，`ct=1` | 1054.80 | 0.00 | **1106.70** | `-2.36%` | 99.4 | 0.0 | 116.0 |

关键观察：
1. `adacode_native` 的 `native_arena_committed_peak_bytes` 为 **`848.0 MiB`**，仅比实时峰值 **`840.16 MiB`** 高 **`0.9%`**，证明 `16 MiB` 分块的 C++ `SharedArenaPool` 在千 MiB 级工作集下几乎零内部碎片与零过提交。
2. 全部实验组步末 pinned 滞留均为 **`0.00 MiB`**，无任何句柄或槽位泄漏。
3. Pinned 峰值从 `1133.44 MiB` 降至 `31.06 MiB`（降幅 `97.26%`），仅代表 DMA 暂存槽解耦，不替代宿主总降幅 `25.87%`。

### 3.3 端到端步时与 `codec_threads` 扩展性（rank 0，秒）

| 实验组 | 配置说明 | 首步（冷启动） | **稳态 p50** | 稳态 mean | p95 / max | 相对 `baseline` p50 | 相对 `baseline_rep` p50 |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 无压缩，`slab=null`，`cap=0`，`prefetch=false`，非确定性 | 5.841 | **3.886** | 3.651 | 4.687 | — | — |
| `baseline_rep` | 同 `baseline`（重复运行，测基线自身抖动） | 5.554 | **3.521** | 3.493 | 4.406 | — | — |
| `adacode_ondemand` (`ct1`) | 压缩开，`storage=cpu_bytes`，`slab=null`，`cap=0`，`ct=1` | 7.324 | **3.491** | 3.660 | 4.747 | `-10.2%` | `-0.9%` |
| `adacode_native` (`ct1`) | 压缩开，`storage=native_arena`，`slab=null`，`cap=0`，`ct=1` | 6.918 | **3.245** | 3.343 | 4.306 | **`-16.5%`** | **`-7.8%`** |
| `native_ct2` | 压缩开，`storage=native_arena`，`slab=null`，`cap=0`，`ct=2` | 7.765 | **3.075** | 3.298 | 4.821 | **`-20.9%`** | **`-12.7%`** |
| `native_ct4` | 压缩开，`storage=native_arena`，`slab=null`，`cap=0`，`ct=4` | 7.022 | **2.853** | 3.071 | 4.477 | **`-26.6%`** | **`-19.0%`** |
| `baseline_cap1024` | 无压缩，`slab=null`，`cap=1024 MiB`，`prefetch=true` | 5.608 | **3.037** | 3.299 | 4.852 | `-21.8%` | `-13.7%` |
| `native_cap1024` | 压缩开，`storage=native_arena`，`slab=null`，`cap=1024 MiB`，`prefetch=true`，`ct=1` | 6.394 | **2.820** | 3.003 | 5.426 | **`-27.4%`** | **`-19.9%`** |
| `deter_native + verify` | 压缩开，`storage=native_arena`，`cap=0`，`ct=1`，确定性 + `verify_roundtrip=true` | 10.879 | 6.382 | 6.523 | 7.530 | — | — |

### 3.4 Codec 稳态纯编解码耗时拆解（单 rank，秒）

| 实验组 | 配置说明 | Encode p50 / mean / p95 / max | Decode p50 / mean / p95 / max | 相对 `ct1` p50 降幅（Enc / Dec） |
|---|---|---|---|---|
| `adacode_ondemand` (`ct1`) | `storage=cpu_bytes`，`cap=0`，`ct=1` | `0.653 / 0.659 / 0.674 / 0.675` | `0.812 / 0.813 / 0.825 / 0.826` | — |
| `adacode_native` (`ct1`) | `storage=native_arena`，`cap=0`，`ct=1` | `0.729 / 0.730 / 0.739 / 0.742` | `0.650 / 0.651 / 0.665 / 0.667` | 基准 |
| `native_ct2` | `storage=native_arena`，`cap=0`，`ct=2` | `0.513 / 0.514 / 0.550 / 0.554` | `0.402 / 0.412 / 0.469 / 0.485` | **`-29.6%` / `-38.2%`** |
| `native_ct4` | `storage=native_arena`，`cap=0`，`ct=4` | `0.407 / 0.404 / 0.439 / 0.440` | `0.304 / 0.307 / 0.331 / 0.333` | **`-44.2%` / `-53.2%`** |
| `native_cap1024` | `storage=native_arena`，`cap=1024 MiB`，`prefetch=true`，`ct=1` | `0.075 / 0.078 / 0.093 / 0.095` | `0.055 / 0.064 / 0.078 / 0.080` | 仅约 10% 载荷进入压缩 |

---

## 4. 阶段三实测：Sync #3 确定性去校验闭环与 `capacity_mb=128/256` 甜点区验证

统一条件：`actCpuOffload@4b1d562`（本地 28/28 UT 通过）、`MindSpeed-MM` 维持 Patch v2（5 文件均 `PATCHED`），4 卡 FSDP（`chips 4–7`，`0–3` 卡持续被同机 vLLM 各占约 `30.25 GiB` 显存并持续占用宿主 CPU），`cutoff_len=4096`（`3856 tokens`）、10 步、`micro_batch=1`。

### 4.1 确定性去校验闭环（Task T1）与官方门禁结果

| 实验组 | 配置说明 | 首步 Loss / Grad | 末步 Loss / Grad | 有效压缩率 | 稳态步时 p50 (s) | 官方 `04_parse_ab_results` 判定 |
|---|---|---|---|---:|---:|---|
| `T1 baseline` | 无压缩，`slab=null`，`cap=0`，`prefetch=false`，确定性 | `5.424102 / 462.292` | `1.123470e-3 / 0.724` | `0.00%` | 3.361 | 基线（同窗口） |
| `T1 baseline_rep` | 同 `T1 baseline`（跨时段重复，用于量化租户 CPU 抖动） | `5.424102 / 462.292` | `1.123470e-3 / 0.724` | `0.00%` | 4.431 | 基线复现（`+32%` 噪声） |
| `T1 native_nv_ct1` | 压缩开，`storage=native_arena`，`cap=0`，`ct=1`，确定性，`verify_roundtrip=false` | `5.424102 / 462.292` | `1.123470e-3 / 0.724` | **`28.64%`** | **3.333**（`-0.8%`） | **四门禁全 PASS** |
| `T1 native_nv_ct2` | 压缩开，`storage=native_arena`，`cap=0`，`ct=2`，确定性，`verify_roundtrip=false` | `5.424102 / 462.292` | `1.123470e-3 / 0.724` | **`28.64%`** | **3.060**（`-9.0%`） | **四门禁全 PASS** |

- 关闭 `verify_roundtrip` 后，10 步确定性 loss 与 grad_norm 依然**逐行完全一致**，而 Sync #2 中确定性组多出的整段 `+1.86 s` 耗时彻底消失（`ct1` p50 `3.333 s` vs 同窗口基线 `3.361 s`），正式实证了 §5.1 的根因定位。

### 4.2 `capacity_mb=128 / 256` 压缩覆盖率与主机内存对比（Task T2，每 rank，MiB）

| 实验组 | 配置说明 | 进入压缩 raw / 占比 | 压缩块数 / 回退 | 有效压缩率（末步 / 生命周期） | `pinned_peak` | **`host_total_peak`** | 相对基线降幅 | `native_arena` committed 峰 | 压缩存储峰 | 进程 RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (`cap0`) | 无压缩，`slab=null`，`cap=0`，`prefetch=false` | `0 / 0.0%` | `0 / 0` | `0.00%` | 1133.44 | **1133.44** | — | — | 0.0 | 3484.2 |
| `native_cap0` (`T1`) | 压缩开，`storage=native_arena`，`cap=0`，`prefetch=false`，`ct=1/2` | `1120.0 / 98.8%` | `2520 / 0` | `28.66% / 28.64%` | 31.06 | **840.16** | **`-25.87%`** | 848.0 | 809.1 | 4412.1 |
| `native_cap128`（含 `rep`） | 压缩开，`storage=native_arena`，`cap=128 MiB`，`prefetch=true`，`ct=2` | **`997.2 / 88.0%`** | `2360 / 0` | **`28.56% / 28.54%`** | 158.88 | **854.69** | **`-24.59%`** | 760.0 | 721.4 | 3812.8 |
| `native_cap256` | 压缩开，`storage=native_arena`，`cap=256 MiB`，`prefetch=true`，`ct=2` | `874.5 / 77.1%` | `2200 / 0` | `28.52% / 28.50%` | 286.88 | **890.24** | **`-21.46%`** | 668.0 | 632.9 | 3648.9 |

- **内存甜点区结论**：`native_cap128` 让 **`88.0%`** 卸载工作集进入压缩，有效压缩率 **`28.54%`**、`0` 回退、步末滞留 `0`，`host_total_peak` 仅比 `cap0` 多 **`+14.5 MiB`（`+1.73%`）**；重复组 `native_cap128_rep` 的四项内存峰值与首跑**逐字节完全一致**（`854.69 / 158.88 / 760.00 / 721.36 MiB`）。`cap256` 则比 `cap0` 多 `+50.1 MiB`（`+5.96%`），进入压缩的占比降至 `77.1%`。
- **RSS 观测**：`native_arena` 下进程 RSS（`cap0: 4412.1 → cap128: 3812.8 → cap256: 3648.9 MiB`）随 `native_arena_committed_peak`（`848 → 760 → 668 MiB`）同步下降，但仍略高于 `baseline`（`3484.2 MiB`），指向 C++ `posix_memalign` 分配的 16 MiB 块常驻 glibc 堆且不归还 OS，以及双侧缓冲（pinned 缓存 + arena 池）叠加效应，留待 Phase B 大载荷穿刺进一步剖析。

### 4.3 端到端步时与 Codec 稳态拆解（Sync #3，rank 0，秒）

| 实验组 | 配置说明 | 首步 | **稳态 p50** | 稳态 mean | p95 / max | Encode（p50 / mean / p95 / max） | Decode（p50 / mean / p95 / max） | 同窗口相对基线 |
|---|---|---:|---:|---:|---:|---|---|---|
| `T1 baseline` | 无压缩，`cap=0`，`prefetch=false`，确定性 | 5.271 | 3.361 | 3.373 | 4.650 | — | — | 确定性基准 |
| `T1 baseline_rep` | 同 `T1 baseline`（跨时段复现） | 6.404 | 4.431 | 3.972 | 4.919 | — | — | `+32%` 环境抖动 |
| `T1 native_nv_ct1` | `native_arena`，`cap=0`，`ct=1`，确定性，`verify=false` | 7.729 | **3.333** | 3.533 | 5.263 | `0.750 / 0.779 / 0.958 / 1.000` | `0.725 / 0.713 / 0.770 / 0.772` | p50 `-0.8%`（PASS） |
| `T1 native_nv_ct2` | `native_arena`，`cap=0`，`ct=2`，确定性，`verify=false` | 7.467 | **3.060** | 3.242 | 4.484 | `0.513 / 0.527 / 0.610 / 0.628` | `0.491 / 0.486 / 0.549 / 0.576` | p50 `-9.0%`（PASS） |
| `T2 baseline_cap128` | 无压缩，`cap=128 MiB`，`prefetch=true`，非确定性 | 5.762 | 3.088 | 3.324 | 5.490 | — | — | `cap128` 基准 |
| `T2 native_cap128` | `native_arena`，`cap=128 MiB`，`prefetch=true`，`ct=2`，非确定性 | 6.961 | **2.752** | 2.943 | 4.154 | `0.574 / 0.577 / 0.657 / 0.679` | `0.417 / 0.433 / 0.493 / 0.498` | p50 **`-10.9%`** / mean **`-11.4%`** |
| `T2 native_cap128_rep` | 同 `T2 native_cap128`（相邻复现对，验证稳定性） | 6.415 | **2.761** | 2.946 | 4.154 | `0.651 / 0.639 / 0.694 / 0.699` | `0.490 / 0.494 / 0.533 / 0.541` | p50 **`-10.6%`**（与首跑差 `9 ms`） |
| `T2 baseline_cap256` | 无压缩，`cap=256 MiB`，`prefetch=true`，非确定性 | 5.867 | 3.607 | 3.521 | 4.693 | — | — | `cap256` 基准 |
| `T2 native_cap256` | `native_arena`，`cap=256 MiB`，`prefetch=true`，`ct=2`，非确定性 | 6.639 | **2.630** | 2.783 | 3.747 | `0.461 / 0.461 / 0.509 / 0.528` | `0.343 / 0.352 / 0.405 / 0.422` | mean **`-21.0%`**（WARN 仅因非确定性尾漂移） |

- 官方 `04_parse_ab_results.py --non-deterministic` 对 `cap128` / `cap256` 压缩、内存、步时三门禁全 **PASS**，`correctness` 按预期仅报 `WARN`（无 NaN/Inf）。
- **推荐默认生产配置**：**`storage_mode: native_arena` + `capacity_mb: 128` + `enable_prefetch: true` + `codec_threads: 2` + `cpu_arena_slab_size_mb: null`**（兼得 `-24.59%` 宿主峰值缩减与 `-10.6%` 至 `-11.4%` 同窗口步时加速）。

### 4.4 故障插曲定界：`verify_roundtrip` 零拷贝 `memoryview` 470× 回退与修复
- Sync #3 `verify_roundtrip=true` 冒烟时，4 个 rank 在 `710 s` 内未完成首步（CPU 持续 `115–119%`），`py-spy` 定位至 `swap_codec.py` 的 `memoryview(src_arr) == memoryview(vbuf)[:n]`。
- **根因**：`ctypes.c_uint8 * N` 导出的缓冲格式串为 `'<B'`，而 `bytearray` 为 `'B'`；格式串不等导致 CPython 放弃 C `memcmp` 快路径、退化为逐字节 Python 循环（同解释器 64 MiB 复现：`24.902 s` vs `bytes` `0.053 s`，**慢约 470×**；且实测即使 `.cast('B')` 在 CPython 仍走慢路径耗时 `127.75 ms`）。
- **修复**：已改用原生 **`libc.memcmp(src_ptr, v_ptr, raw_window_bytes)`**（经 `ctypes.CDLL(None)` 解析，Windows 回退 `msvcrt`，异常回退 `bytes`；本地 64 MiB 实测 **`1.66 ms` / `38.5 GB/s`**，较 `memoryview` 快 ~15,000×、较 2× `bytes` 拷贝快 8×），并在 `tests/test_ascend_swapcore.py` 增补 16 MiB 耗时上限回归测试（`< 1.0 s`）及首/尾字节篡改检测，彻底杜绝此类回退。

---

## 5. 五项核心工程根因总结

### 5.1 确定性 + `verify_roundtrip` 多出 `+1.86 s`（已实证闭环）
- 在早期 [swap_codec.py](../../src/act_cpu_offload/ascend/swap_codec.py) 中，`self._encode_time_s += encode_s` 在 `if self.config.verify_roundtrip:` **之前**结算，导致校验耗时未计入 `encode_time_s` 或 `decode_time_s`。
- 实际每 rank 每步 `_verify_block_roundtrip_locked()` 的 63 块全量解码（`~1.14 s`）+ 2× Python `bytes` 拷贝比对（`~0.7 s`）≈ `1.84 s`，与 Sync #2 缺失的 `+1.86 s` 完全吻合；Sync #3 T1 关校验后该缺口完全消失（`3.333 s` vs `3.361 s`）。现已单独统计 `verify_time_s` / `verify_calls` 并切换为原生 `libc.memcmp`。

### 5.2 `capacity_mb` 比例对压缩覆盖率的决定性影响
- 当 `keep_rate=0` 时，`SwapCache` 仅在 `hbm_bytes > capacity_mb` 时才触发 `_wait_oldest_d2h()` 进入压缩；未超上限的句柄滞留在 `D2H_IN_PROGRESS` 直到反向 `consume()` 走快捷路径跳过压缩。
- 四档容量梯度在 `1133.44 MiB/rank` 负载下呈现完美单调规律：`cap=0`（`98.8%` 压缩，宿主 `-25.87%`）→ **`cap=128`（`88.0%` 压缩，宿主 `-24.59%`，步时 `-10.9%`）** → `cap=256`（`77.1%` 压缩，宿主 `-21.46%`）→ `cap=1024`（仅 `~10%` 压缩，宿主 `-2.36%`）。异步窗口取工作集 **`10%–15%`** 效果最优。

### 5.3 为何 `adacode_native` 在 `capacity_mb=0` 与 `cap128` 下均反超未压缩基线
- `baseline_ondemand` 每步并发持有 `1133.44 MiB` 锁页槽；`adacode_native` 将锁页工作集压至 `31.06 MiB`（`cap0`，`-97.26%`）或 `158.88 MiB`（`cap128`，`-85.98%`），高频命中 PyTorch `CachingHostAllocator` 的 L3 热块，配合预提交复用的 `16 MiB` `SharedArenaPool`（零 `malloc`/缺页开销），省下的主机锁页与冷页触碰开销大于 `ARM64-NEON` 编解码耗时。

### 5.4 `63 put / 36 pop` 暴露的 42.9% 冗余编码空间
- 每步 63 个被 `ActStash` 卸载并压缩的激活张量中，有 **27 个（`42.9%`）在反向从未被 `pop()` 读回**，直到 `step_end()` 随 `cache.clear()` 丢弃。这解释了 Stage 3 微基准与真机解码耗时差异，也是下一阶段（Workstream B1）最高性价比的优化靶点。

### 5.5 共享宿主机噪声与同窗口相邻对照规范
- Sync #3 实测同配置 `baseline_deter` 跨时段两次运行 p50 相差 `+32%`（`3.361 s` vs `4.431 s`），源于同机 `0–3` 卡 vLLM 进程（每卡 ~30 GiB）的突发 CPU 抢占；而相邻对照 `cap128` 与 `cap128_rep` p50 仅差 `9 ms`、内存峰值逐字节一致。后续所有性能评估须严格执行**同窗口相邻配对**。

---

## 6. Sync #4 实测：`libc.memcmp` 校验冒烟、27 个未消费句柄画像与 `micro_batch=2` 大载荷

执行时间 `2026-12-23 15:33–15:56`，节点 `61.47.17.66`，4 卡 FSDP（chip 4–7）。`actCpuOffload` 为 `ea5eff5`（含 `libc.memcmp` 修复），MindSpeed-MM 仍为 Patch v2，未改动。三套 UT 为 11 + 16 + 2 = 29 passed、0 failed。本地 Phase B 提交 `fefe4f3` 不在这次上机代码里。

### 6.1 T1：确定性 `verify_roundtrip=true`，2 步

首跑在第一步 D2H 同步处失败：chip 4 报 `open so failed`、`errcode:11002`，随后 `aclrtSynchronizeEvent` 返回 `507018`，栈在 `_host_sync_event`，尚未进入压缩或校验。原样重试后 2/2 步完成，8 条 `SWAPCORE_METRICS`，无报错。这次首跑失败按瞬时设备故障记录，不作为代码问题；若再次出现，再查 `slog` 和设备状态。

| 实验组 | 配置说明 | step 0 verify (s) | step 1 verify (s) | calls/步 | encode (s) | decode (s) |
|---|---|---:|---:|---:|---|---|
| `rank 0` | 确定性，`verify_roundtrip=true`，2 步 | 0.747 | 0.846 | 63 | 0.524–0.580 | 0.435–0.504 |
| `rank 1` | 同上 | 0.860 | 0.921 | 63 | 0.595–0.739 | 0.426–0.473 |
| `rank 2` | 同上 | 0.820 | 0.950 | 63 | 0.604–0.642 | 0.402–0.438 |
| `rank 3` | 同上 | 0.744 | 0.758 | 63 | 0.525–0.620 | 0.450–0.617 |

`verify_time_s` 为 0.744–0.950 s/步，每步 63 次。相对 `4b1d562` 上首步超过 11 分钟仍未完成，`libc.memcmp` 修复有效。校验仍有成本，报告估计相对 verify=off 的 ct2 约多 0.9–1.4 s/步。步时 step1 为 7.756 s，step2 为 4.404 s。loss 为 `5.424102 → 1.693649`，grad 为 `462.292 → 375.106`。step1 loss 与 Sync #3 确定性基线逐位一致。

### 6.2 T2：27 个未消费句柄的来源和字节

外挂探针不改仓库源码。rank0、1 步，报告称 2 步结果一致：

```text
put=63 pop=36 live=27  live=15.19 MiB = 1.53% of step raw (995.2 MiB)
x27  shape=(256,1152) bf16  requires_grad=False  grad_fn=NoneType  state=DDR_ONLY
origin: modeling_qwen3_vl.py:1203:get_image_features <- modeling_qwen3_vl.py:838:forward
```

27 个未消费句柄全部是 `[256, 1152]` bf16，每个 `256×1152×2 = 0.5625 MiB`，合计 15.19 MiB。它们来自冻结的 Vision Encoder（`get_image_features`，`requires_grad=False`）。15.19 / 1133.44 = 1.34%，这是相对完整工作集；15.19 / 995.2 = 1.53%，这是相对进入压缩的 raw。调用次数占比 27/63 = 42.9%，不能当成字节占比。

因此 §5.4 和后面 §7.2 里按 42.9% 调用次数估计的 B1 收益不成立。过滤这 27 次 put 可以少做 27 次 encode/D2H，并少占 15.19 MiB，但字节上限大约是 1–2%，不是 35%–43% 的编码时间。本地 B1 已经按这个前提，把 overlay 的 offload 和 recompute 范围收成语言模型层；该代码尚未在 910B 上验证。

### 6.3 T3：`micro_batch=2` 相邻对照

T3 没有用 `cutoff_len=8192`。collator 为 `padding=True`，现有样本约 3856 token，只加大 cutoff 不会增加工作集。实际使用协议允许的 fallback：`cutoff_len=4096 + micro_batch=2`。基线 `host_total_peak` 为 2266.88 MiB，正好是 Sync #2 基线 1133.44 MiB 的两倍，约 2.21 GiB/rank，没有进入原先设想的 2.5–4.5 GiB。

配置为推荐默认：`native_arena + capacity_mb=128 + enable_prefetch=true + codec_threads=2 + verify_roundtrip=false`，对照 `baseline_cap128`。

| 实验组 | 配置说明 | 首步 Loss | 末步 Loss | 首步 Grad | 末步 Grad | 判定 |
|---|---|---:|---:|---:|---:|---|
| `baseline_cap128` (mb2) | 无压缩，`cap=128 MiB`，`prefetch=true`，`micro_batch=2` | 5.584309 | 6.634959e-4 | 424.553 | 0.505 | 基线（同窗口） |
| `native_cap128` (mb2) | 压缩开，`native_arena`，`cap=128 MiB`，`prefetch=true`，`ct=2`，`verify_roundtrip=false`，`micro_batch=2` | 5.584308 | 8.224404e-4 | 424.644 | 0.605 | 首步 loss 差 `1e-6`；末步解析器口径 loss `0.0159%`、grad `10.0%`，WARN |

解析器的相对差是 `abs(diff) / max(1, abs(baseline))`。末步 loss 和 grad 都小于 1，所以 0.0159% 和 10.0% 等于绝对差 0.0001589 和 0.100。若按各自基线值计算普通相对差，末步 loss 约为 24.0%，末步 grad 约为 19.8%。首步几乎一致。末步处于很小的 loss 尾部，且这组是非确定性运行，解析器因此给出 WARN，而不是 FAIL。这不能单独证明压缩路径改了数值，也不能当成末步已经对齐。

压缩与主机内存，单 rank，MiB，主口径 `host_total_peak_bytes`：

| 实验组 | 配置说明 | 进入压缩 raw / 占比 | 压后（alloc+meta+fallback） | 压缩块数 / 回退 | 有效压缩率（末步 / 生命周期） | `put / pop` | `pinned_peak` | **`host_total_peak`** | 相对基线降幅 | `native_arena` committed 峰 | 压缩存储峰 | 步末 pinned 滞留 | RSS 峰值 / RSS delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_cap128` (mb2) | 无压缩，`cap=128 MiB`，`prefetch=true`，`micro_batch=2` | `0 / 0.0%` | — | `0 / 0` | `0.00%` | — | 2266.88 | **2266.88** | — | — | — | 0 | 2933.8 / 1473.67 |
| `native_cap128` (mb2) | 压缩开，`native_arena`，`cap=128 MiB`，`prefetch=true`，`ct=2`，`verify_roundtrip=false`，`micro_batch=2` | `2130.9 / 94.5%` | 1520.9 | `610 / 0` | **`28.63% / 28.60%`** | `63 / 36` | 189.75 | **1673.21** | **`-26.19%`** | 1575.00 | 1530.68 | 0 | 4662.8 / 2459.31 |

RSS 差额没有反转，而且比 mb1 更大。报告写 mb1 时 delta 差为 +148 MiB，mb2 时为 +986 MiB。`host_total_peak` 仍是跨组主口径。RSS 偏高的原因这次没有定位，不据此改分配器。

端到端步时与 Codec 稳态拆解（rank 0，秒）：

| 实验组 | 配置说明 | 首步 | **稳态 p50** | 稳态 mean | p95 / max | Encode（median / mean / p95 / max） | Decode（median / mean / p95 / max） | 同窗口相对基线 |
|---|---|---:|---:|---:|---:|---|---|---|
| `baseline_cap128` (mb2) | 无压缩，`cap=128 MiB`，`prefetch=true`，`micro_batch=2` | 6.525 | 4.704 | 4.998 | 6.631 / 6.631 | — | — | `mb2` 基准 |
| `native_cap128` (mb2) | 压缩开，`native_arena`，`cap=128 MiB`，`prefetch=true`，`ct=2`，`verify_roundtrip=false`，`micro_batch=2` | 8.039 | **4.266** | 4.384 | 5.270 / 5.270 | `1.023 / 1.054 / 1.217 / 1.257` | `0.780 / 0.775 / 0.809 / 0.813` | 首步 `+23.2%`；p50 **`-9.31%`**，mean **`-12.3%`** |

`swap_stats`：`put 63 / pop 36 / hbm_hit 36 / ddr_load 0 / prefetch_issued 34`。36 次 pop 都是 HBM 命中。首步变慢，稳态才快于基线。

解析器合并 `run.log` 时仍只保留单 rank 记录，本轮 baseline 为 rank1、native 为 rank2。表中的主机内存按单 rank 理解。全 rank 汇总在服务器产物 `s4_parse/s4_summary.txt`。

### 6.4 对 Phase B 的含义

- Sync #4 的三项摸底都已回传：校验修复可用，27 个未消费句柄来自冻结视觉编码器且只占约 1.34% 字节，`micro_batch=2` 下宿主峰值仍降 26.19%，稳态 p50 降 9.31%。
- B1 仍然值得做，因为它去掉无用的 27 次调用，但不要再预期 35%–43% 的编码时间下降。
- 下一步是在 910B 上验证已经 push 的 Phase B 代码中的 B1 和后台流水。执行步骤只写在交接文档的 Sync #5，本节只保留实测结论。RSS 继续只采样，不改分配器。

---

## 7. 适用边界与下一步演进规划（Phase B 路线图）

### 7.1 当前 Phase A 适用边界
- 硬件规模为单机 4 卡 FSDP（`0–3` 卡长期被 vLLM 占用，8 卡扩展待空闲时补测）；
- 载荷规模已验证至 `cutoff_len=4096`（`1133.44 MiB/rank`），尚未打到单卡 `2.5–4.5 GiB` 以上的宿主 DRAM/pinned 悬崖区间；
- 训练步数为 10 步合成样本（已严格证明逐位无损与吞吐收益，50–100 步真实语料长跑收敛留待 Phase B 收口验证）。

### 7.2 下一步分阶段规划（Sync #4 快速摸底 → Phase B 三条主线）

| 阶段 / 工作流 | 核心目标 | 具体实施内容 | 预期收益与验收指标 |
|---|---|---|---|
| **Sync #4（轻量前置，约 10 分钟，不改 MindSpeed-MM 补丁）** | 修复验收 + 靶点摸底 | ① 拉取 `libc.memcmp` 修复，跑 2 步 `verify_roundtrip=true` 冒烟确认 `verify_time_s` 正常；<br>② 统计并输出每步 **27/63 未被 `pop()` 的 stash 位点**（shape / dtype / `put_idx` / 对应模块），查明来源；<br>③ 在 `native_cap128 (ct2)` 下探针 **`cutoff_len=8192`**（或 `micro_batch=2`）将单卡卸载推至 `2.5–4.5 GiB`，观察高载荷下 `host_total_peak` 与 `process_rss` 走势 | ① 2 步校验正常完赛且 `verify_time_s` 落入 `~1.1–1.3 s/步`；<br>② 明确 27 个冗余 stash 是否来自冻结/无梯度分支；<br>③ 摸清大载荷真实 DRAM 与 RSS 曲线 |
| **Phase B — Workstream B1（高 ROI 优先）** | 消除 42.9% 冗余卸载与编码 | 基于 Sync #4 位点画像，利用 `SwapCache` 首步轨迹学习（或 `ActStash` 钩子过滤）识别整个反向永不消费的张量位点，跳过无用卸载与编码（仅在不影响反向正确性且确定性 10/10 一致前提下启用） | 单步编码耗时再降 **`~35%–43%`**（`~0.20–0.25 s/步`），同步缩减 D2H 流量与宿主压缩占用 |
| **Phase B — Workstream B2（核心架构升级）** | 真异步两段流水线（释放 C++ 无 GIL 线程池） | 接入 `NativeHostStore` 已内建的异步 API（`submit_encode` / `submit_decode`）：<br>• **B2-a 异步后台编码**：对已完成 D2H 的 `D2H_IN_PROGRESS` 句柄异步提交 C++ 编码，编码完成后立即释放 pinned `_cpu_buf`，让 `~0.55 s` 编码与前向计算重叠并压低 `cap128` 锁页峰值；<br>• **B2-b 预取链异步预解码（2-Stage Prefetch）**：在 `SwapCache._prefetch_chain()` 提前 1–2 个节点触发 `submit_decode` 写入 `h2d_staging_buf`，等 `swap_in()` 到达直接发起 H2D，将 `~0.45 s` 解码移出反向关键路径 | 在 `cap128` 下进一步压低步时（目标较同步版再降 **`0.4–0.8 s/步`**）且确定性/无损与步末零滞留不变量 100% 保持 |
| **Phase B — Workstream B3（规模与稳定性验收）** | 大载荷 / 8 卡 / 长跑收敛收口 | ① 8 卡空闲时用推荐默认配置（`native_arena + cap128 + prefetch + ct2`）跑 8 卡 `cutoff_len=4096/8192`；<br>② 对比 `native_arena` vs `baseline` 的 RSS 差额（排查 `posix_memalign` chunk 回收/归还策略，必要时评估按步释放空闲 chunk）；<br>③ 真实语料 50–100 步长跑，验证 RSS 跨步平稳无爬坡 | 8 卡同时点聚合内存与进程 RSS 稳定无泄漏，产出可直接合入上游的 `MindSpeed-MM` Phase B 补丁包 |


### 7.3 本地 Phase B 代码进展（2026-12-23，尚未上机）

本节只记录本地代码和 CPU 测试。910B 上还没有验证这些改动，因此不写步时、宿主内存或 RSS 的收益。上面 7.2 的 Sync #4 计划保持原文，没有改写。Sync #4 的实测结果在前面第 6 节。

**B2 后台流水。** 已接入 `NativeHostStore` 的 `submit_encode` / `submit_decode`。

- B2-a：D2H 完成后在后台编码，编码完成后再释放 pinned 缓冲。`swap_in` 若遇到已经完成但尚未回收的编码，会先回收再发布压缩结果，避免把这份结果丢掉。
- B2-b：在预取链上提前 1–2 个节点预解码。预解码不提前释放仍需保留的压缩块。
- 开关默认关闭：`async_encode=false`，`async_decode=false`，`predecode_lookahead=2`（允许 0 到 8）。异步路径只用于 `storage_mode=native_arena`；B2-b 还要求 `enable_prefetch=true`，并从第二次迭代开始。

**B1 冻结视觉块。** 每步 63 次 put、36 次 pop，其中 27 个 stash 直到 `step_end()` 才释放。这 27 个对应 Qwen3-VL-8B 中冻结的 27 个 ViT block；另外 36 个对应语言模型层。块数占比不是字节占比。7.2 里按块数比例估计的编码时间下降，不能当作 B1 的预期收益。Sync #4 的位点统计不再作为 B1 的前置条件，但该段操作说明未改。

- 四个实验 overlay 都把 `features.activation_offload_plan.apply_modules` 和 `features.recompute_plan.apply_modules` 设为仅 `model.language_model.layers.{*}`。合并时列表是整体替换，不会留下上游的 `model.visual.blocks.{*}`。`model.freeze: [model.visual]` 不变。
- 这个配置结论的前提是 `model.visual` 保持冻结，且视觉输入不需要梯度。若以后解冻 visual，或视觉输入需要梯度，就不能再按这个前提去掉 visual 的 offload 和 recompute。
- 代码侧在 `act_stash.py` 增加模块级保护，默认开启。只有同时满足这些条件才跳过该次 forward 的 put：正在记录梯度、开关未关闭、模块至少有一个参数且全部冻结、forward 输入中没有需要梯度的 tensor。它不是看到单个 tensor 的 `requires_grad=False` 就跳过。可训练模块、部分冻结模块，以及输入仍需要梯度的全冻结模块，仍会 put。环境变量 `ACT_STASH_SKIP_FROZEN_MODULES=0`（或 `false` / `off` / `no`）可关闭该保护。

**RSS。** 只做了分析，没有改分配器，也没有在步末做 trim。现有数据还不能把 retained arena chunk 定为 RSS 偏高的主因。等服务器空闲后，再在同一时刻采样 committed、live span 和 RSS。

**本地验证。** 五文件 CPU 测试为 56 passed、2 subtests passed。冻结模块保护测试为 12 passed、12 subtests passed。针对已打补丁 `swap_core.py` 的路径检查五项通过。这些都不是 910B、真实 FSDP2 或 Qwen3-VL-8B 端到端结果。

**之后一起验证。** Sync #4 已在服务器完成，实测结果见第 6 节。Phase B 代码已经 push。下一步按交接文档 Sync #5 在 910B 上验证后台流水、B1 和 RSS，然后进入 B3。本文只记录结果，不写上机操作步骤。

---

## 附录：配置参数与英文术语统一说明

下表汇总正文各实验组「配置说明」及指标列中出现的英文参数、缩写与字段，按「参数 / 缩写 → 完整配置键或来源 → 含义」统一对照。

| 参数 / 缩写 | 完整配置键或来源 | 含义与取值说明 |
|---|---|---|
| `cutoff_len` | `training.cutoff_len` | 单样本最大序列长度；本报告实测 `1024`（Stage 3，`46.69 MiB/rank`）与 `4096`（Sync #2，实际样本 `3856 tokens`，`1133.44 MiB/rank`） |
| `micro_batch=1` | `training.micro_batch_size` | 每卡每步的微批大小；本轮固定为 `1` |
| `NON_MEGATRON=true` | 环境变量 / 框架开关 | 走 MindSpeed-MM FSDP2 路径（非 Megatron 路径），启用 `ActStash` + `SwapCore` |
| `OMP_NUM_THREADS=1` | 环境变量 | CPU OpenMP 线程数；固定为 `1`，避免与同机进程争抢 ARM64 核 |
| `parallel.fsdp_plan.cpu_offload: false` | `parallel.fsdp_plan.cpu_offload` | 关闭 FSDP2 对参数/梯度的 CPU 卸载，隔离变量，只保留激活卸载 |
| `training.optimizer: adamw` | `training.optimizer` | 使用普通 AdamW，关闭优化器状态 host offload，避免混入其他卸载开销 |
| `op_replay_scopes: []` | `features.recompute_plan.op_replay_scopes` | 显式关闭 `OpReplay` 选择性激活缓存；本轮 SwapCore 只卸载 `ActStash`（`actstash` 租户） |
| `quantizer: null` | `features.activation_offload_plan.quantizer` | 关闭设备侧有损量化，保证压缩链路为纯 CPU 无损路径 |
| `load_format: hf` | `model.load_format` | 以 HuggingFace 权重格式加载 Qwen3-VL-8B 真权重（17 文件 sha256 校验通过） |
| `slab=null` | `features.swap_plan.cpu_arena_slab_size_mb: null` | 不预分配 pinned slab 池，按需申请 DMA 暂存槽并在编码后释放（on-demand staging） |
| `slab=2048 MiB` / `slab2g` | `features.swap_plan.cpu_arena_slab_size_mb: 2048` | 预分配 2 GiB pinned slab 池的对照组；池容量常驻导致 `pinned_peak` 达 `2048 MiB`，仅用于验证预分配行为，不用于跨组内存对比 |
| `cap=0` / `cap=128` / `cap=256` / `cap=1024 MiB` | `features.swap_plan.capacity_mb` | HBM 侧驻留缓存容量上限；`0` 表示全部经 DDR 读并解码；`128 MiB` 为实测甜点区（`88.0%` 压缩，宿主 `-24.59%`，步时 `-10.9%`）；`1024 MiB` 占工作集 `90%` 仅约 `10%` 进入压缩 |
| `nv` (`verify_roundtrip=false`) | 实验组缩写 / `cpu_compression.verify_roundtrip` | `nv` = no-verify，关闭逐块解码回环校验；生产与测速必须为 `false` |
| `libc.memcmp` | C 标准库原生字节比较 | `verify_roundtrip=true` 使用的零拷贝校验原语（替代曾退化 470× 的 CPython `memoryview` 格式不匹配比较） |
| `prefetch=false` / `true` | `features.swap_plan.enable_prefetch` | 是否开启反向预取；主矩阵用 `false` 做存储模式隔离，`cap1024` 组用 `true` 测试异步重叠 |
| `ct=1` / `ct=2` / `ct=4` | `features.swap_plan.cpu_compression.codec_threads` | 单 rank 的 AdaCode 编解码线程数；`ct` 为表格内缩写，实测 `1 → 2 → 4` 线程可降低编码/解码耗时并缩短步时 |
| `storage=cpu_bytes` | `features.swap_plan.cpu_compression.storage_mode: cpu_bytes` | 压缩块存放在普通 host `bytearray`；该模式常驻复用编码 scratch（`workspace_bytes`，`4096` 负载约 `31.1 MiB`，`1024` 负载约 `0.88 MiB`） |
| `storage=native_arena` | `features.swap_plan.cpu_compression.storage_mode: native_arena` | 压缩块直接写入 C++ `SharedArenaPool`（`16 MiB` 分块，`arena_chunk_bytes: 16777216`），无 `cpu_bytes` 的 scratch 常驻 |
| `verify_roundtrip=true` | `features.swap_plan.cpu_compression.verify_roundtrip` | 调试校验开关：每块编码后立即解码并与源字节逐字节比对；`deter_native + verify` 组开启，其余组关闭；Sync #3 起校验耗时单独记为 `verify_time_s` / `verify_calls` |
| `selector: contiguous_opt` | `features.swap_plan.cpu_compression.selector` | 连续指数窗口块选择器（AdaCode 无损 BF16 编码器的分块策略） |
| `block_shift: 10` | `features.swap_plan.cpu_compression.block_shift` | 分块粒度 `2^10 = 1024` 个元素 |
| `min_tensor_bytes: 4096` | `features.swap_plan.cpu_compression.min_tensor_bytes` | 小于 `4 KiB` 的张量绕过压缩直接原样存储 |
| `min_net_saving_ratio: 0.05` | `features.swap_plan.cpu_compression.min_net_saving_ratio` | 扣除元数据后净节省需 `>= 5%` 才采用压缩结果，否则回退原始字节 |
| `compressed` | `codec.step_delta` 结果计数 | 压缩成功的块数；本轮全部成功（`1512/1512` 与 `2520/2520`） |
| `fallback_unsupported` | `codec.step_delta` 结果计数 | 编码器不支持该数据分布而回退原始字节的块数；本轮为 `0` |
| `insufficient_saving` | `codec.step_delta` 结果计数 | 净节省不足 `min_net_saving_ratio` 而回退原始字节的块数；本轮为 `0` |
| `error` | `codec.step_delta` 结果计数 | 编解码或校验出错的块数；本轮为 `0` |
| `stashes / pops`、`put / pop` | `SwapCache` / `ActStash` 调用计数 | `stash`（`put`）把激活从设备卸载到主机侧暂存，`pop` 在反向需要时读回；每步 `63 put` / `36 pop`，即 `27` 个 stash 当步未被读回 |
| `pinned` | CUDA/NPU 页锁定主机内存 | 用于 DMA 异步传输的锁页内存；`pinned_peak` / `pinned_peak_bytes` 仅统计 `SlabArena` 暂存槽峰值，不含压缩存储 |
| `host_total_peak` / `host_total_peak_bytes` | 遥测字段 | 宿主总内存峰值 = slab/pinned arena 峰值 + 压缩存储峰值；**跨组内存对比唯一主口径** |
| `pinned_peak` / `pinned_peak_bytes` | 遥测字段 | 仅 slab arena 的 pinned 容量/占用峰值；降幅 `97%+` 只反映 DMA 暂存槽解耦，不能替代宿主总内存降幅 |
| `workspace` / `workspace_bytes` | 遥测字段 | `cpu_bytes` 模式复用的编码 scratch 缓冲峰值；`native_arena` 模式为 `0` |
| `native_arena committed 峰` | `native_arena_committed_peak_bytes` | C++ `SharedArenaPool` 已提交（committed）内存峰值；`adacode_native` 实测 `848.0 MiB`，仅比 live 峰值高 `0.9%` |
| `p50 / mean / p95 / max` | 统计字段 | 稳态步时或编解码耗时的中位数 / 均值 / 95 分位 / 最大值；本报告以 `p50` 为主比较口径，`p95`/`max` 用于观察尾部抖动 |
| `RSS` | `process_rss` | 进程常驻内存（resident set size）；受预分配与按需缺页影响，不能用于验证 pinned 占用 |
| `HBM` / `DDR` | 硬件存储层级 | `HBM` 为 NPU 高带宽显存，`DDR` 为主机内存；`capacity_mb=0` 时每次 `pop` 都走 DDR 读 + 解码 |
| `DMA` | 硬件传输机制 | 设备与主机之间的直接内存访问；pinned 暂存槽用于 D2H/H2D 异步拷贝 |
| `D2H` / `H2D` | 传输方向 | `D2H` = device-to-host（卸载写回主机），`H2D` = host-to-device（反向读回设备） |
| `D2H_IN_PROGRESS` | `SwapHandle` 状态 | D2H 拷贝进行中的句柄状态；此状态仍持有未压缩 pinned `_cpu_buf`，直到触发压缩或 `consume()` 走快捷路径 |
| `keep_rate=0` | `SwapCache` 配置 | HBM 驻留保持比例；为 `0` 时不在 HBM 保留副本，配合 `capacity_mb` 控制驻留上限 |
| `hbm_bytes` | `SwapCache` 内部计数 | 当前驻留在 HBM 缓存中的字节数；超过 `capacity_mb` 才触发最旧 D2H 句柄压缩并释放锁页槽 |
| `step_end()` / `cache.clear()` | 训练步生命周期钩子 | 每步结束清理当步 stash 缓存；步末 pinned 滞留应为 `0`（本轮全部为 `0.00 MiB`） |
| `ActStash` | `mindspeed_mm/fsdp/features/memory/act_stash.py` | MindSpeed-MM FSDP2 激活卸载租户（`tenant="actstash"`），本轮 SwapCore 唯一实际卸载来源 |
| `SwapCore` / `SwapCache` | `swap_core.py` / `swap_manager.py` | 卸载核心：管理 `SwapHandle` 生命周期、HBM 容量、预取、压缩与 DMA 暂存槽 |
| `SharedArenaPool` | C++ `native_runtime` | `native_arena` 存储模式使用的分块内存池，按 `16 MiB` 块提交并复用 |
| `CachingHostAllocator` | PyTorch 主机分配器 | 复用锁页主机块的分配器；`adacode_native` 低 `pinned_peak` 下可持续命中其 L3 热块 |
| `L3` | CPU 缓存层级 | 三级缓存；复用小块 pinned 暂存槽时解码数据更易命中缓存 |
| `ARM64-NEON` / `C++17` | 编解码后端 | 鲲鹏 ARM64 上的 NEON SIMD 指令集与 C++17 原生扩展后端 |
| `Patch v2` / `sha256` | 补丁包 `manifest.json` | MindSpeed-MM 集成补丁第二版及其校验摘要（`64053ac7e4fdccdf...`）；内网通过 `apply_to_mindspeed_mm.py --apply` 应用 |
| `UT` / `ConfigManager` | MindSpeed-MM 测试与配置框架 | `UT` 指 4 套 SwapCore 单元测试；`ConfigManager` 为 YAML 配置解析与校验入口（Patch v2 下零警告） |
| `FSDP` | 训练并行框架 | Fully Sharded Data Parallel；本轮为 4 卡 FSDP2（`chips 4–7`） |
| `Stage 3` / `Sync #2` / `Sync #3` / `Sync #4` | 实验阶段与交接批次 | `Stage 3` 为 `cutoff_len=1024` 轻量穿刺；`Sync #2` 为 `cutoff_len=4096` 24× 放量实测；`Sync #3` 为关校验闭环与 `cap128/256` 甜点区验证；`Sync #4` 为 `libc.memcmp` 冒烟、27/63 冗余 stash 定位与 `cutoff_len=8192` 大载荷摸底 |
| `Phase A` / `Phase B` | 项目推进阶段 | `Phase A` 为核心机制可行性与无损保真门禁（已通过）；`Phase B` 为后台异步压缩与预取链异步预解码优化阶段 |
| `baseline_rep` | 实验组标签 | `baseline` 的重复运行对照，用于量化非确定性模式下基线自身步时/loss 抖动 |
| `adacode_*` / `native_*` | 实验组标签 | `adacode` 表示开启 AdaCode CPU 压缩；`native` 是 `storage=native_arena` 的表格缩写，`native_ct2/ct4` 为对应线程数变体 |
