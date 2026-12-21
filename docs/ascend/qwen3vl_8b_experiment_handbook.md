# Qwen3-VL 8B MindSpeed MM SwapCore 昇腾 910B 实验手册（Stage 0–4）

> **用途**：本手册面向昇腾 910B + Kunpeng 920 ARM64 服务器实操，提供从**原基线容器取证 → 独立 NPU 门禁 → MindSpeed MM 四文件接线 → 控制变量 A/B 试验矩阵 → 结果解析与 Phase B 准入判定**的全流程操作指南。
>
> **严禁编造指标声明**：本手册中除显式标注为**容量设计估算值**的参数外（如合成基准截面：`36` 语言层 × `1024` × `4096` × `2 B` = `8 MiB/层` = `288 MiB/rank` = `2.25 GiB / 8 ranks`），不预设任何昇腾 910B 或鲲鹏实测数值。所有试验指标均须以 Stage 1–4 工具链实际运行输出为准。

---

## 实验总体推进路线（Stage 0 → Stage 4）

```mermaid
flowchart TD
    S0["Stage 0: 原基线容器取证 -> 隔离 dev 容器 + 双包可编辑安装"]
    S1["Stage 1: 无框架昇腾独立门禁 (00_preflight -> 01_native ARM64-NEON -> 03_npu_bench)"]
    S2["Stage 2: 02_inspect AST 巡检 -> MindSpeed MM 四文件接线 -> UT 与 NON_MEGATRON=true 基线短跑"]
    S3["Stage 3: 严格控制变量 A/B 矩阵 (Exp 1 单卡按需 / Exp 2 8卡按需 / Exp 3 2048 MiB 池 / Exp 4 可选 native_arena)"]
    S4["Stage 4: 04_parse_ab_results 汇总四类指标 -> Phase B 量化 Go/No-Go 判定"]
    S0 --> S1 --> S2 --> S3 --> S4
```

配套工具与配置目录位于 [experiments/ascend_qwen3vl_swapcore/](../../experiments/ascend_qwen3vl_swapcore/README.md)。

---

## Stage 0：原基线容器取证与隔离 Dev 容器启动

**核心原则**：**绝对禁止直接修改正在或已经跑通 Qwen3-VL 8B 基线的原容器**。必须先完成只读取证，再以同一镜像拉起隔离 `dev` 容器。

### 0.1 对已跑通基线容器做只读取证

在宿主机执行以下命令，完整记录原容器启动参数、临时文件变更与 `mindspeed_mm` 实际代码位置：

```bash
# 1. 记录基线容器镜像、挂载卷、设备映射、环境变量、shm-size 与 ulimit
docker inspect <baseline_container> > baseline_container_inspect.json

# 2. 检查原容器内是否有未写入镜像的临时改动（如热修补丁或现场 pip 安装）
docker diff <baseline_container> > baseline_container_diff.txt

# 3. 只读确认容器内 mindspeed_mm 真实加载路径与 git 提交版本
docker exec <baseline_container> python3 -c "
import mindspeed_mm, torch, torch_npu
print('torch:', torch.__version__, 'torch_npu:', torch_npu.__version__)
print('mindspeed_mm:', mindspeed_mm.__file__)
"
docker exec <baseline_container> bash -lc "cd <mindspeed_mm_repo_dir> && git rev-parse HEAD && git status -s"
```

### 0.2 启动隔离 Dev 容器（双仓库同时挂载）

基于 `baseline_container_inspect.json` 提取的同款镜像、NPU 设备（`/dev/davinci*`、`/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc` 等）、CANN 驱动挂载与 `--shm-size` / `--ulimit memlock=-1:-1` 参数，启动新的 `dev` 容器并同时挂载两份工作副本：

- `<host_mindspeed_mm_dev_dir>` → 容器内工作路径（例如 `/workspace/MindSpeed-MM`）
- `<host_act_cpu_offload_dir>` → 容器内工作路径（例如 `/workspace/actCpuOffload`）

> 建议：宿主机预先将原容器内的 `MindSpeed-MM`（含其当时 `git diff` 若有）完整克隆/复制到独立的 `<host_mindspeed_mm_dev_dir>` 并切出新工作分支，确保原目录与原容器零污染。

### 0.3 双包可编辑安装与导入路径验证

进入隔离 `dev` 容器，先加载 CANN 环境（以容器实际路径为准，例如 `source /usr/local/Ascend/ascend-toolkit/set_env.sh`），随后执行无依赖可编辑安装并校验：

```bash
# 1. 检查 8 张 Ascend 910B 状态
npu-smi info

# 2. 双包 --no-deps 可编辑安装（避免覆写容器内 torch / torch_npu；pyproject.toml 已兼容 Python >= 3.10）
cd /workspace/actCpuOffload && pip install --no-deps -e .
cd /workspace/MindSpeed-MM && pip install --no-deps -e .

# 3. 校验 Python 实际加载路径与 NPU 可用性
python3 -c "
import torch, torch_npu, mindspeed_mm, act_cpu_offload
from act_cpu_offload.offload.device_backend import is_npu_available, resolve_device_type
print('torch_npu:', torch_npu.__version__)
print('mindspeed_mm.__file__:', mindspeed_mm.__file__)
print('act_cpu_offload.__file__:', act_cpu_offload.__file__)
print('is_npu_available:', is_npu_available(), 'resolved:', resolve_device_type('auto'))
"
```

**Stage 0 过关标志**：`npu-smi info` 显示 NPU 显存空闲且健康；`mindspeed_mm.__file__` 与 `act_cpu_offload.__file__` 均精确指向 `/workspace/...` 挂载目录（而非旧的 `site-packages` 副本）；`is_npu_available()` 为 `True` 且 `resolve_device_type("auto") == "npu"`。

---

## Stage 1：无框架依赖的昇腾端独立门禁

在动任何一行 `MindSpeed-MM` 代码前，必须先通过 `actCpuOffload` 自带的昇腾端三道独立门禁，证明 **环境指纹、Kunpeng ARM64-NEON 原生编译、`torch_npu` 拷贝/同步与 SwapCore 参考状态机** 全部 100% 正常。

### 1.1 环境指纹探测（`00_preflight_env.sh`）

```bash
bash experiments/ascend_qwen3vl_swapcore/scripts/00_preflight_env.sh \
  --output-dir ./results/stage1_preflight
```

脚本会安全探测并生成 `./results/stage1_preflight/preflight_report.txt` 与 `preflight_report.json`，重点核查：
- `uname -m` 为 `aarch64`；CPU 核心数、NUMA 拓扑（`lscpu`、`numactl --hardware`）与 Cache 拓扑；
- `free -h` 系统内存充裕度与 `ulimit -l`（若 `memlock` 过低需调整容器启动参数）；
- `g++`、`cmake` 版本，CANN 环境变量（`ASCEND_TOOLKIT_HOME` / `ASCEND_OPP_PATH`），`npu-smi info`；
- Python 版本（`>= 3.10`）、`torch`、`torch_npu`、`mindspeed_mm` 版本及其 `__file__`。

### 1.2 构建 C++17 原生库并校验 `ARM64-NEON`（`01_build_and_bench_native.sh`）

```bash
bash experiments/ascend_qwen3vl_swapcore/scripts/01_build_and_bench_native.sh \
  --output-dir ./results/stage1_native \
  --march-native
```

- `--march-native` 会向 CMake 传入 `-DACT_CODEC_ENABLE_MARCH_NATIVE=ON`，在 Kunpeng 920 (`aarch64`) 下自动启用 `-mcpu=native` 调优；
- 核对输出：
  1. `actc_simd_backend` **必须输出 `ARM64-NEON`**（若出现 `Scalar` 或非 NEON 告警则立即停步排查编译宏）；
  2. `ctest --test-dir native/build --output-on-failure` 全部通过；
  3. `./native/build/bench_phase0` 正常输出微基准吞吐；
  4. `PYTHONPATH=src python3 -m unittest discover -s tests -q` 全部通过。
- （可选校验）若后续部署需显式指定 `.so` 路径，可验证 `ACT_CODEC_LIB_PATH=/workspace/actCpuOffload/native/build/libact_codec.so` 能被 `native_adacode.py` 正常加载。

### 1.3 NPU 独立 SwapCore 门禁与 36 层合成穿刺（`03_run_npu_standalone_bench.py`）

执行合成穿刺门禁（默认尺寸 `36 × 1024 × 4096 × BF16` 即前述**设计估算容量截面**：`8 MiB/层`、`288 MiB/rank`）：

```bash
PYTHONPATH=src python3 experiments/ascend_qwen3vl_swapcore/scripts/03_run_npu_standalone_bench.py \
  --device npu \
  --layers 36 \
  --seq-len 1024 \
  --hidden-size 4096 \
  --steps 3 \
  --warmup 1 \
  --storage-mode both \
  --codec-threads 1 \
  --run-offload-modes \
  --output ./results/stage1_npu_bench.json
```

**Stage 1 过关标志（缺一不可）**：
1. **Suite A（6 项边界测试门禁）全部 PASS**：
   - 连续 BF16 张量无损往返；
   - 非连续 strided / transposed view 还原（shape / stride / 数值一致）；
   - 非零 `storage_offset` 512B 对齐窗口切片与 `as_strided` 还原；
   - 不可压缩张量精确触发 `fallback_insufficient_saving` / `fallback_unsupported`；
   - `REPLICATED` 状态无拷贝再驱逐（`evict_from_replicated` -> `DDR_ONLY`）；
   - 在途 D2H 命中 `consume()` 快捷路径跳过压缩与 H2D + 幂等 `clear()`。
2. **Suite B（36 层合成穿刺）在 `cpu_bytes` 与 `native_arena` 下均保持 `max_abs_diff == 0.0`**，且完整记录 `baseline_ondemand`、`adacode_ondemand`、`baseline_slab2g`、`adacode_slab2g`、`adacode_native_arena` 的压缩率（`(1 - 压后/压前) × 100%`）、锁页峰值、进程 RSS 与首步/稳态步时。
3. **Suite C（`--run-offload-modes`）** 在 `device_type="npu"` 下通过 `CudaAdaCodeOffload` / `AsyncCudaAdaCodeOffload` 5 模式无报错完成。

---

## Stage 2：MindSpeed MM 源码巡检、四文件接线与基线短跑

### 2.1 AST 源码精确巡检（`02_inspect_mindspeed_mm.py`）

在修改任何 MindSpeed MM 代码之前，执行 AST 巡检提取目标仓库真实行号与符号签名：

```bash
python3 experiments/ascend_qwen3vl_swapcore/scripts/02_inspect_mindspeed_mm.py \
  --repo-root /workspace/MindSpeed-MM \
  --output ./results/stage2_mindspeed_mm_audit.json
```

核对 `stage2_mindspeed_mm_audit.json` 输出中定位到的以下核心文件与符号：
- 源码文件：`swap_core.py`、`slab_arena.py`、`swap_manager.py`、`act_stash.py`、`apply_features.py`、`feature_args.py`；
- 单元测试文件：`tests/ut_fsdp/features/memory/test_swap_core.py`、`tests/ut_fsdp/features/memory/test_slab_preallocation.py`、`tests/ut_fsdp/features/memory/test_act_stash.py`；
- 关键结构：确认 `SwapHandle` 状态名与枚举值、`SlabArena.__init__` 参数（特别是 `slab_size_mb` 支持 `None`）、`_wait_d2h` 是否仅做设备流同步以及 `consume` / `clear` / `swap_in` 方法边界。

### 2.2 一键应用四文件接线补丁与 UT 验证（`apply_to_mindspeed_mm.py`）

四文件改造（`feature_args.py`、`slab_arena.py`、`swap_core.py`、`swap_manager.py`）与新增单测 `tests/ut_fsdp/features/memory/test_swap_core_adacode.py` 已针对 `MindSpeed-MM@2b5ed5484eee3578e917ce5002d69461e9c3dc43` 直接实现并打包于 [experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/](../../experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py)（设计契约见 [migration_architecture.md](migration_architecture.md) 第 3–4 节）。

### 2.3 一键校验、运行 MindSpeed-MM 4 套 UT 与 `NON_MEGATRON=true` 基线短跑

```bash
# 1. 检查 MindSpeed-MM SHA-256 状态（预期 UNPATCHED_EXACT）
python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
  --mindspeed-mm-root /workspace/MindSpeed-MM --status

# 2. 在独立分支一键应用补丁、py_compile 并跑通全部 4 套 SwapCore UT（含昇腾上的 test_act_stash.py）
python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
  --mindspeed-mm-root /workspace/MindSpeed-MM \
  --apply --create-branch feat/swapcore-adacode-compression --run-tests

# 3. 深合并真实 Schema 的基线配置（注意 swap_plan 与 activation_offload_plan 同级！）
python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
  --merge-config \
  --base-yaml /workspace/MindSpeed-MM/examples/qwen3vl/qwen3vl_8B_config_v1.yaml \
  --overlay-yaml experiments/ascend_qwen3vl_swapcore/configs/qwen3vl_8b_stash_baseline_ondemand.overlay.yaml \
  --output-yaml ./configs_merged/qwen3vl_8b_baseline_ondemand.yaml

# 4. 关闭压缩跑通 Qwen3-VL 8B 短步基线（务必设置 NON_MEGATRON=true）
export NON_MEGATRON=true
# <使用基线训练启动命令，配置文件选用 ./configs_merged/qwen3vl_8b_baseline_ondemand.yaml>
```

**Stage 2 过关标志**：UT 全绿；`NON_MEGATRON=true` 下 Qwen3-VL 8B 走通 FSDP2 `act_stash` + `SwapCore` 短步基线（例如 warmup + 3–5 步），Loss / Grad-Norm 正常输出且进程干净退出。

---

## Stage 3：严格控制变量 A/B 试验矩阵

### 3.1 强制控制变量隔离规则（违反即试验无效）

在以下全部 4 组 A/B 实验中，**必须通过 `apply_to_mindspeed_mm.py --merge-config` 将 overlay 合并到真实基线配置，显式关闭所有混杂特性**（注意 `features.swap_plan` 与 `features.activation_offload_plan` 是同级节点，因 `BaseArguments` 默认 `extra='allow'` 写错层级会被静默忽略）：
- **FSDP2 `CPUOffloadPolicy`**（`parallel.fsdp_plan.cpu_offload: false`）：必须关闭；
- **`AdamWSwap`**（`training.optimizer: adamw`）：必须关闭；
- **`OpReplay`**（`features.recompute_plan.op_replay_scopes: []`）：必须关闭；
- **设备侧载荷量化**（`features.activation_offload_plan.quantizer: null`）：必须关闭；
- 统一固定：`NON_MEGATRON=true`、`features.enable_activation_offload: true`、`impl: stash`、`features.swap_plan.capacity_mb: 0`、`features.swap_plan.enable_prefetch: false`、`codec_threads: 1`、相同数据加载顺序/随机种子/Global Batch/Micro-Batch/序列长度。

### 3.2 四份标准 Overlay 配置对照

配置模板位于 `experiments/ascend_qwen3vl_swapcore/configs/`：

| Overlay 文件名 | `cpu_arena_slab_size_mb` | `cpu_compression.enabled` | `storage_mode` | 核心变量与实验目的 |
|---|---|---|---|---|
| [qwen3vl_8b_stash_baseline_ondemand.overlay.yaml](../../experiments/ascend_qwen3vl_swapcore/configs/qwen3vl_8b_stash_baseline_ondemand.overlay.yaml) | `null` | `false` | — | **按需对照组**：无压缩、无预分配池、无缓存保留，裸测激活按需卸载峰值 |
| [qwen3vl_8b_stash_adacode_ondemand.overlay.yaml](../../experiments/ascend_qwen3vl_swapcore/configs/qwen3vl_8b_stash_adacode_ondemand.overlay.yaml) | `null` | `true` | `cpu_bytes` | **核心实验组（Phase A）**：`codec: adacode`, `codec_threads: 1`, `selector: contiguous_opt`, `block_shift: 10`, `min_tensor_bytes: 4096`, `min_net_saving_ratio: 0.05` |
| [qwen3vl_8b_stash_adacode_slab2g.overlay.yaml](../../experiments/ascend_qwen3vl_swapcore/configs/qwen3vl_8b_stash_adacode_slab2g.overlay.yaml) | `2048` | `true` | `cpu_bytes` | **默认池滞留对照**：定量评估 `2048 MiB` 标准 slab 整块归零复用对主机峰值的掩盖/碎片影响 |
| [qwen3vl_8b_stash_adacode_native_arena.overlay.yaml](../../experiments/ascend_qwen3vl_swapcore/configs/qwen3vl_8b_stash_adacode_native_arena.overlay.yaml) | `null` | `true` | `native_arena` | **可选零拷贝池探针**：开启 `arena_chunk_bytes: 16777216`, `nt_store_policy: auto`，对比 C++ `SharedArenaPool` 与 `cpu_bytes` |

### 3.3 A/B 试验矩阵执行顺序

| 试验编号 | 卡数 | 对比组（Baseline vs Treatment） | 试验目的 |
|---|---|---|---|
| **Exp 1：单卡按需对照** | `1 NPU` | `baseline_ondemand` vs `adacode_ondemand` | 排除多卡通信噪声，验证端到端 Loss / Grad-Norm 一致性、净压缩率、`fallback_*` 分布与真实激活主机峰值缩减 |
| **Exp 2：8 卡按需扩展** | `8 NPUs` | `baseline_ondemand` vs `adacode_ondemand` | 在 `codec_threads: 1` 核数隔离下检验 8 卡聚合内存（同时点 vs 上界和）、8 进程 RSS 增量与多卡扩展效率 |
| **Exp 3：8 卡 2048 MiB 默认池对照** | `8 NPUs` | 2048 MiB 基线（仅改 `cpu_arena_slab_size_mb: 2048`）vs `adacode_slab2g`（并横向对比 Exp 2） | 量化默认 2 GiB slab 整块归零复用陷阱与 `idle_std_slab_count` / `active_slot_bytes` 差额 |
| **Exp 4（可选）：`native_arena` / 长序列探针** | `1 或 8 NPUs` | `adacode_ondemand` vs `adacode_native_arena`（或放大序列长度） | 验证 `NativeHostStore` (`SharedArenaPool`) 对 `cpu_bytes` 的 RSS 抑制与高压缩载荷收益放大效应 |

> 提示：每组试验均需保存**完整的每 rank 训练日志与 SwapCore 步末 JSON 指标**（至少包含 warmup 步 + 连续多个稳态训练步），不要覆盖旧实验目录。

---

## Stage 4：结果解析、Go/No-Go 判定与常见故障排查

### 4.1 运行结果汇总解析器（`04_parse_ab_results.py`）

```bash
PYTHONPATH=src python3 experiments/ascend_qwen3vl_swapcore/scripts/04_parse_ab_results.py \
  --baseline ./results/exp2_baseline_8npu/ \
  --compressed ./results/exp2_adacode_8npu/ \
  --output-md ./results/exp2_ab_summary.md \
  --output-json ./results/exp2_ab_summary.json
```

`--baseline` 与 `--compressed` 均支持单文件（JSON 或 Log）、逗号分隔多 rank 文件、通配符或目录。

### 4.2 四大类核心评估指标体系

| 指标大类 | 具体核查字段与口径 | 工程解读要点 |
|---|---|---|
| **1. 正确性与数值对齐** | 独立门禁 `max_abs_diff`；端到端每步 `loss`、`grad_norm` 差值 | 独立门禁须严格 `0.0`；真实训练 Loss / Grad-Norm 须对齐基线（并记录 NPU 算子非确定性范围） |
| **2. 压缩分布与有效压缩率** | 四类结果计数：`compressed`、`fallback_unsupported`、`fallback_insufficient_saving`、`fallback_error`；**有效压缩率** | **有效压缩率必须按 `(1 - (allocated_bytes + metadata_bytes + uncompressed_fallback_bytes) / raw_bytes) × 100%` 计算**（无压缩记 `0.00%`，膨胀记负值），严禁剔除回退张量或元数据虚报 |
| **3. 主机内存与进程 RSS** | `pinned_arena` 峰值与步末滞留（`active_slot_bytes` / `idle_std_slab_count`）；Host 总驻留；`get_process_rss_bytes()`（`rss_bytes` / `hwm_bytes`） | 多卡必须区分 **单 rank 峰值**、**8 卡同时点聚合（`same_timestamp_sum`）** 与 **各 rank 峰值之和上界（`sum_of_peaks`）**，并用独立进程 RSS 验证无隐性泄漏 |
| **4. 步时分期拆解** | **首步（Step 0）** vs **稳态步（Step >= 1）**步时；同步编解码增量时间占比 | 必须剥离 Step 0 图编译/算子缓存/先验冷启动开销，以稳态步均值/中位数衡量真实吞吐影响 |

### 4.3 进入 Phase B（异步预解码 + `native_arena` 优化）的量化 Go/No-Go 判定

对照 [04_parse_ab_results.py](../../experiments/ascend_qwen3vl_swapcore/scripts/04_parse_ab_results.py) 生成的 `PASS` / `WARN` / `FAIL` 状态及下列工程准入门槛决定是否启动 Phase B：

| 判定维度 | **GO（可推进 Phase B）** | **CONDITIONAL / WARN（先调参再决定）** | **NO-GO / FAIL（立即停步排查）** |
|---|---|---|---|
| **数值正确性** | `fallback_error == 0`，独立门禁 `max_abs_diff == 0.0`，训练 Loss/Grad-Norm 与基线高度对齐 | Loss 有轻微漂移但基线自身存在同量级非确定性（需固定确定性开关复验） | 出现任何 `NaN` / Loss 飞逸 / `max_abs_diff > 0` / `fallback_error > 0` |
| **压缩收益与净节省** | 有效压缩率达到可观正收益（建议整网有效压缩率 $\ge 20.0\%$，`compressed` 占比高，且按需模式下主机峰值明显下降） | 有效压缩率在 $7.4\%\text{–}20.0\%$（需复核 `min_tensor_bytes`、`selector` 与 `fallback_insufficient_saving` 占比） | 有效压缩率 $\le 4.8\%$ 或几乎全量回退（说明当前模型/配置下激活熵分布或张量粒度不适配） |
| **内存与句柄卫生** | 步末 `active_slot_bytes == 0`，进程 RSS 跨步平稳不漂移；8 卡 `same_timestamp_sum` 明确低于对照组 | 仅在 `2048 MiB` slab 模式下出现空洞滞留（可优先靠 `native_arena` / 更小 chunk 解决） | 跨步 RSS 持续爬坡泄漏，或压缩后 Host 内存峰值反超基线 |
| **步时与异步掩盖潜力** | 稳态步同步编解码新增耗时处于可被多线程 + 2-Stage 异步预解码掩盖的区间（`native_arena` 下无 GIL 阻塞） | 单核 `cpu_bytes` 耗时偏高，但对比 `native_arena` 探针有明确降本空间 | `ARM64-NEON` 未生效或同步编解码单核开销过大且无法靠线程扩展改善 |

### 4.4 7 条昇腾实操常见故障排查手册

| # | 现象与报错特征 | 常见根因 | 排查与修复动作 |
|---|---|---|---|
| **1** | `actc_simd_backend` 输出 `Scalar` 或非 `ARM64-NEON` | 容器并非 aarch64、CMake 缓存了错误平台选项、或被定义了 `ACT_CODEC_FORCE_SCALAR=ON` | 检查 `uname -m` 与 `native/build/CMakeCache.txt`；删除 `native/build` 重新运行 `01_build_and_bench_native.sh --march-native` |
| **2** | 加载 `libact_codec.so` 报 `OSError` 或 `GLIBCXX_3.4.xx not found` | 拷贝了宿主机/其他镜像编译的 `.so`（ABI 不匹配），或 editable 路径未指向当前 `.so` | 绝对禁止跨容器拷 `.so`；在当前容器内重新编译 `native/build`，或设置 `export ACT_CODEC_LIB_PATH=/abs/path/to/libact_codec.so` 并调用 `reset_library_cache()` |
| **3** | `is_npu_available()` 返回 `False` 或 `torch_npu` 导入异常 | 未 `source` CANN `set_env.sh`、容器启动漏挂 `/dev/davinci*`、或 `ASCEND_RT_VISIBLE_DEVICES` 指定了无效卡号 | 先跑 `npu-smi info` 与 `00_preflight_env.sh`，核对 `ASCEND_TOOLKIT_HOME` 与容器 `--device` 参数 |
| **4** | 训练出现 `NaN`、Loss 暴涨或 `verify_roundtrip` 失败 | 1) 仅做 `_wait_d2h` 流等待而漏掉 `host_synchronize_event` 导致编码读到未落盘脏数据；2) H2D 未同步即释放 `h2d_staging_slot`；3) 非零 `storage_offset` / `stride` 未走 `restore_tensor_view` | 开启 `SwapCodecConfig(verify_roundtrip=True)` 与 `03_run_npu_standalone_bench.py` 定位到具体张量布局，逐项核对 `swap_core.py` 两处主机同步栅栏 |
| **5** | 8 卡运行时 CPU 跑满 100% 且编解码时间随卡数非线性暴涨 | 未设置 `codec_threads: 1`（或底层线程未按 `resolve_rank_safe_threads` 限流），触发 8 进程 × 多线程核争抢与跨 NUMA 迁移 | 确认 YAML `codec_threads: 1`，检查 `OMP_NUM_THREADS=1` 及 NUMA 绑核配置 |
| **6** | 分配 pinned 内存报错（`RuntimeError` / 极慢降级） | 容器默认 `ulimit -l`（memlock）过小或 `--shm-size` 不足 | 检查 `preflight_report.json` 中 `ulimit -l`；启动容器时加 `--ulimit memlock=-1:-1` 与充足 `--shm-size` |
| **7** | Exp 3（`2048 MiB` slab）主机占用居高不下，看不出压缩收益 | 少数长寿句柄或未 `clear()` 句柄钉死了整块 `2048 MiB` 标准 slab（refcount 未归零导致空洞无法复用），或误开启了 FSDP2 `CPUOffloadPolicy` / `AdamWSwap` | 核对 `RefSlabArena` / `SlabArena` 统计中的 `active_slot_bytes` vs `total_capacity_bytes`、`idle_std_slab_count`；再次核对是否已彻底关闭无关 offload 特性 |
