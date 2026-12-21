# 昇腾 910B + 鲲鹏 ARM64 MindSpeed MM SwapCore AdaCode 实测实验报告（Stage 3 + Sync #2）

> **口径声明**：本文严格执行 [AGENTS.md](../../AGENTS.md) 的唯一压缩率口径 **$\left(1 - \frac{\text{压后大小}}{\text{压前大小}}\right) \times 100\%$**（压后大小计入 `allocated_bytes + metadata_bytes + raw_fallback_bytes`，无压缩 `0.00%`，膨胀记负值）；跨组主机内存对比唯一使用 **`host_total_peak_bytes`**（`pinned_peak_bytes` 仅反映 DMA 暂存槽，不可替代宿主总内存）。
>
> **状态总评**：**Phase A 全部核心门禁通过（GO to Phase B）**。在 Qwen3-VL-8B 真权重 4 卡 FSDP2（`NON_MEGATRON=true`）训练中，工作集由 `46.69 MiB/rank`（`cutoff_len=1024`）放量 24 倍至 **`1133.44 MiB/rank`**（`cutoff_len=4096`）后，AdaCode 保持 **100% 逐位无损（10/10 步确定性完全一致、2520/2520 块逐字节校验零错误、零回退）**、稳定 **`28.64%`** 有效压缩率与 **`25.87%`** 宿主总峰值降幅，且 `native_arena` 在 `capacity_mb=0` 下稳态步时 p50 **全面反超未压缩按需基线**（`3.245 → 2.853 s` vs 基线 `3.521–3.886 s`）。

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

## 4. 四项核心工程根因分析

### 4.1 确定性 + `verify_roundtrip` 多出 `+1.86 s` 的确切根因（已修复）
- 在旧版 [swap_codec.py](../../src/act_cpu_offload/ascend/swap_codec.py) 中，`self._encode_time_s += encode_s` 在 `if self.config.verify_roundtrip:` **之前**结算，导致校验耗时完全未出现在 `encode_time_s` 或 `decode_time_s` 中（因此实测 `encode` 显示 `0.702 s` vs `0.729 s`，曾被误判为校验开销可忽略）。
- 实际每 rank 每步 `_verify_block_roundtrip_locked()` 执行了：**全部 63 块解码**（按 36 块耗时 `0.650 s` 推算约 `1.14 s`）+ **2× 全量 Python `bytes` 堆拷贝与比对**（`2 × 1133 MiB = 2.27 GiB/rank/步`，约 `0.7 s`）≈ **`1.84 s`**，与 `deter_native + verify` 相对 `deter_baseline` 多出的 `+3.19 s - 1.33 s = +1.86 s` 严丝合缝。
- **已落地修复**：`swap_codec.py` 现已单独统计 `verify_time_s` / `verify_calls`（入 `timing`、`step_delta`、`steady_state`），并将逐字节比对改为零拷贝 `memoryview` 比较。

### 4.2 `native_cap1024` 仅省 `2.36%` 宿主内存的机制原因
- 当 `capacity_mb=1024`、`keep_rate=0` 时，`SwapCache` 仅在 `hbm_bytes > 1024 MiB` 时才会调用 `_wait_oldest_d2h()` 触发 `_compress_cpu_buf()` 释放锁页槽。
- 本负载每 rank 总卸载量仅 `1133.44 MiB`，因此 `~1024 MiB`（约 `90%`）滞留在 `D2H_IN_PROGRESS` 拿着未压缩 pinned `_cpu_buf` 直至反向 `consume()` 走快捷路径跳过压缩，仅超出的 `1133.44 - 1024 ≈ 109.44 MiB/rank`（4 卡 ≈ `438 MiB`，实测 `~440 MiB`）进入压缩。
- **工程启示**：异步容量窗口 `capacity_mb` 应取卸载工作集的 **`10%–25%`**（本负载下 **`128–256 MiB`**），才能兼得异步重叠与真实 Host 内存收益；同时 Phase B 应支持后台主动压缩已完成的 `D2H_IN_PROGRESS` 槽位。

### 4.3 为何 `adacode_native` 在 `capacity_mb=0` 下步时反超 `baseline_ondemand`
- `baseline_ondemand` 每步并发持有 `1133.44 MiB` 锁页槽；`adacode_native` 将锁页工作集压至 **`31.06 MiB`**（降幅 `97.26%`，持续复用 PyTorch `CachingHostAllocator` 的 L3 热块），且压缩数据写入预提交复用的 `16 MiB` `SharedArenaPool`（`848 MiB` committed，零 `malloc`/缺页开销）。
- 省下的主机锁页管理与冷页触碰开销抵消并超过了 `ARM64-NEON` 编解码耗时；在 `ct4` 下（`2.853 s`）已基本追平 `native_cap1024`（`2.820 s`），却同时省下了 `1 GiB/rank` HBM 与 `267 MiB/rank` Host DRAM。

### 4.4 `63 put / 36 pop` 暴露的 43% 冗余编码空间
- 每步 63 个被 `ActStash` 卸载并压缩的激活张量中，有 **27 个（`42.9%`）在反向从未被 `pop()` 读回**，直到 `step_end()` 随 `cache.clear()` 丢弃。
- 这不仅彻底解释了 Stage 3 微基准（63 块 `79.4 ms`）与真机（36 块 `22.8 ms`）的解码口径差异，也指出后续若能在 `ActStash` 侧过滤掉无反向消费的 stash 位点，可立省约 `43%` 编码耗时与 D2H 流量。

---

## 5. 适用边界与 Phase B 推进路线

- **当前实测边界**：单机 4 卡 FSDP（`0–3` 卡被同机 vLLM 占用，尚待 8 卡空闲后复验 8 卡扩展）、10 步合成长序列样本（验证无损与吞吐，长跑收敛留待真实语料）、`capacity_mb=128/256` 甜点区待 Sync #3 补测。
- **Sync #3 轻量收口**（详见 [deepseek_handoff_and_feedback_protocol.md](deepseek_handoff_and_feedback_protocol.md) 第 4 部分 `Sync #3`）：
  1. 关 `verify_roundtrip` 复跑 `deter_native`，实证 `+1.86 s` 消失；同时实测 `verify_time_s` 新字段；
  2. 补测 `capacity_mb=128` / `256` + `enable_prefetch=true`（`codec_threads=2`），定位异步重叠 + 省内存甜点区；
  3. 8 卡空闲时补跑 8 卡 `cutoff_len=4096`（`codec_threads=2`）；否则以现有 4 卡证据直接启动 **Phase B（后台异步压缩已完成 D2H 槽 + 预取链异步预解码）**。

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
| `cap=0` / `cap=1024 MiB` | `features.swap_plan.capacity_mb` | HBM 侧驻留缓存容量上限；`0` 表示不留 HBM 缓存、每次 `pop` 都从 DDR 读并解码；`1024 MiB` 表示最多把 1 GiB 激活留在 HBM（配合 `prefetch`），仅超出部分进入压缩 |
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
| `Stage 3` / `Sync #2` / `Sync #3` | 实验阶段与交接批次 | `Stage 3` 为 `cutoff_len=1024` 轻量穿刺；`Sync #2` 为 `cutoff_len=4096` 24× 放量实测；`Sync #3` 为后续关校验复验与 `capacity_mb=128/256` 甜点区测试 |
| `Phase A` / `Phase B` | 项目推进阶段 | `Phase A` 为核心机制可行性与无损保真门禁（已通过）；`Phase B` 为后台异步压缩与预取链异步预解码优化阶段 |
| `baseline_rep` | 实验组标签 | `baseline` 的重复运行对照，用于量化非确定性模式下基线自身步时/loss 抖动 |
| `adacode_*` / `native_*` | 实验组标签 | `adacode` 表示开启 AdaCode CPU 压缩；`native` 是 `storage=native_arena` 的表格缩写，`native_ct2/ct4` 为对应线程数变体 |
