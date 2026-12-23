# 内网 DeepSeek 协作交接指令与标准化反馈协议

> **使用说明**：当试验必须在内网隔离的昇腾 910B + Kunpeng ARM64 服务器上由内网 DeepSeek 辅助执行时，按以下两步操作：
> 1. **派发任务**：复制本文第 1 部分的 **《任务指令与操作红线》** 发给内网 DeepSeek；
> 2. **回传诊断**：要求内网 DeepSeek 每完成一个 Stage 或遇到任何阻塞时，严格按照第 2 部分的 **《运行阶段与异常反馈报告模板》** 输出报告，再将完整报告粘贴回本架构对话中进行根因定位或补丁生成。
>
> **文档分工**：本文只写给内网执行的任务指令、操作红线、回传模板和各次 `Sync #N` 的执行说明。实测数字和结论归档在 [ascend_910b_swapcore_experiment_report.md](ascend_910b_swapcore_experiment_report.md)，不在本文重复保存回传结果。
>
> **最新同步入口**：后续每次增量同步与新测试任务统一追加在文末 **「第 4 部分：增量同步与测试任务日志」**，请内网 DeepSeek 每次直接阅读最新一条 `Sync #N`（**当前最新：`Sync #5`（2026-12-23 / 上机验证 Phase B 的 B1 与后台流水）**）。

---

## 第 1 部分：可直接复制发给内网 DeepSeek 的《任务指令与操作红线》

以下整段内容可直接复制发送给内网 DeepSeek：

````markdown
你正在一台 Kunpeng 920 ARM64 + 8× Ascend 910B（CANN + `torch_npu`）内网服务器上执行 `actCpuOffload` × `MindSpeed-MM` SwapCore 激活无损压缩（AdaCode）集成与 Qwen3-VL 8B A/B 验证任务。

### 一、核心目标
在绝不破坏原基线容器的前提下，按 **Stage 0 → Stage 1 → Stage 2 → Stage 3 → Stage 4** 严格顺序完成：
1. 隔离 dev 容器搭建与双包可编辑安装；
2. 无框架依赖的 `ARM64-NEON` 原生编译及昇腾 NPU SwapCore 独立门禁；
3. `MindSpeed-MM` AST 巡检，并使用 `actCpuOffload` 随附的补丁同步工具 `apply_to_mindspeed_mm.py` **一键应用**已按真实源码（`2b5ed5484eee3578e917ce5002d69461e9c3dc43`）实现并验证的四文件接线 + 新增压缩单测；
4. `NON_MEGATRON=true` 下使用 `--merge-config` 合并真实 schema 配置，跑通 Qwen3-VL 8B 基线与 AdaCode 控制变量 A/B 试验；
5. 使用 `04_parse_ab_results.py` 汇总四类指标并输出结构化反馈报告。

### 二、严格执行阶梯（严禁跳步）
- **Stage 0（容器取证与隔离环境）**：
  - 对已跑通基线的原容器仅做只读 `docker inspect` / `docker diff` / 检查 `mindspeed_mm.__file__` 与 `git rev-parse HEAD`。
  - 使用同一镜像拉起隔离 `dev` 容器，同时挂载独立副本 `MindSpeed-MM` 与 `actCpuOffload`（保留 NPU 设备节点、`--shm-size` 与 `--ulimit memlock=-1:-1`）。
  - 在 `dev` 容器内加载 CANN 环境，分别在两仓库执行 `pip install --no-deps -e .`（`actCpuOffload` 的 `pyproject.toml` 已兼容 `Python >= 3.10`），确认 `npu-smi info` 与导入路径均指向挂载目录。
- **Stage 1（独立昇腾门禁，未全部 PASS 前不得动 MindSpeed-MM）**：
  1. `bash experiments/ascend_qwen3vl_swapcore/scripts/00_preflight_env.sh --output-dir <dir>`
  2. `bash experiments/ascend_qwen3vl_swapcore/scripts/01_build_and_bench_native.sh --output-dir <dir> [--march-native]`（确认 `actc_simd_backend` 为 `ARM64-NEON`，且 `ctest`、`bench_phase0`、`unittest` 全绿）
  3. `PYTHONPATH=src python3 experiments/ascend_qwen3vl_swapcore/scripts/03_run_npu_standalone_bench.py --device npu --layers 36 --seq-len 1024 --hidden-size 4096 --steps 3 --warmup 1 --storage-mode both --codec-threads 1 --run-offload-modes --output <dir>/npu_standalone_bench.json`（确认 Suite A 6 项边界测试全部 PASS，Suite B `max_abs_diff == 0.0`）
- **Stage 2（MindSpeed-MM 巡检、一键同步补丁与短基线）**：
  1. **双仓隔离原则**：严禁把 `MindSpeed-MM` 整仓 vendor/拷贝进 `actCpuOffload`。四文件集成与新增 UT 已在架构侧针对精确上游提交 `2b5ed5484eee3578e917ce5002d69461e9c3dc43` 直接完成并通过本地单测，封装在 `experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/`（含 `mindspeed_mm_swapcore_adacode.patch`、`manifest.json`、`apply_to_mindspeed_mm.py`）。
  2. `python3 experiments/ascend_qwen3vl_swapcore/scripts/02_inspect_mindspeed_mm.py --repo-root <mindspeed_mm_root> --output <dir>/mindspeed_mm_audit.json`
  3. **已对齐的内网真实 API 与 YAML Schema（Stage 2.1 AST 审计 + 上游源码实证）**：
     - **`swap_plan` 是 `activation_offload_plan` 的同级字段**（并非嵌套在内！）；由于 `BaseArguments` 默认 `extra='allow'`，错位字段会被静默忽略！必须按真实 Schema 配置：`parallel.fsdp_plan.cpu_offload: false`、`training.optimizer: adamw`、`features.enable_activation_offload: true`、`features.recompute_plan.op_replay_scopes: []`、`features.activation_offload_plan: {impl: stash, quantizer: null}`、`features.swap_plan: {capacity_mb: 0, enable_prefetch: false, cpu_arena_slab_size_mb: null|2048, cpu_compression: {...}}`；
     - `feature_args.py`：`SwapPlanConfig` 默认 `capacity_mb=1024.0`、`enable_prefetch=True`、`cpu_arena_slab_size_mb: Optional[float] = 2048.0`，且存在有损 `quantizer` 管线；补丁已内置 `CpuCompressionConfig`、`FeatureArguments` 互斥校验（开启压缩时禁开有损 `quantizer`）及默认参数告警；
     - `slab_arena.py`：保留 `SlabArena.__init__(slab_size_bytes: int = 50_000_000)` 签名与纯 pinned 账本，新增纯值 `TensorBufferLayout`、`TensorBuffer.extract_layout()`、`SlabArena.allocate_for_layout()` 与 `peak_total_capacity`/`peak_active_used`；
     - `swap_core.py`：保持 `swap_out()` 异步，在 `_wait_d2h(compress=True)` 中补 `_host_sync_event(_d2h_event)` 后压缩并立即 `_free_cpu_buf()`；`swap_in()` / `_wait_h2d()` 走临时 `_h2d_staging_buf` + `_host_sync_event(_h2d_event)` 释槽并保留 `_compressed_block`；补齐 `get()` 压缩态解压、`consume()`/`clear()` 在途 `compress=False` + 同步释槽与异常回滚；
     - `swap_manager.py`：在 `get_cache()` 懒加载 `SwapCoreAdaCodeCodec`；`step_end()` 严格按 `cache.clear()` → `codec.mark_step_end()` → 输出 `SWAPCORE_METRICS: {...}` JSON 顺序执行；`close()` 幂等释放。
  4. **一键检查、应用并运行全部 4 套 UT（不再手工编写补丁）**：
     - 先查状态：`python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py --mindspeed-mm-root <mindspeed_mm_root> --status`
     - 应用并测试：`python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py --mindspeed-mm-root <mindspeed_mm_root> --apply --create-branch feat/swapcore-adacode-compression --run-tests`
     - 如需检查差异或回滚，可使用 `--check` / `--revert`（补丁含 `tests/ut_fsdp/features/memory/test_swap_core_adacode.py`）。
  5. **使用 `--merge-config` 生成真实训练配置**并设置 `NON_MEGATRON=true`，跑通关闭压缩的 Qwen3-VL 8B 短步基线：
     - `python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py --merge-config --base-yaml <mindspeed_mm_root>/examples/qwen3vl/qwen3vl_8B_config_v1.yaml --overlay-yaml experiments/ascend_qwen3vl_swapcore/configs/qwen3vl_8b_stash_baseline_ondemand.overlay.yaml --output-yaml ./configs_merged/qwen3vl_8b_baseline_ondemand.yaml`
- **Stage 3（严格控制变量 A/B 试验矩阵）**：
  - 使用 `apply_to_mindspeed_mm.py --merge-config` 将 `experiments/ascend_qwen3vl_swapcore/configs/` 下的 4 份 overlay YAML 合并到 `examples/qwen3vl/qwen3vl_8B_config_v1.yaml`，依次执行 Exp 1（单卡按需对照）、Exp 2（8 卡按需对照）、Exp 3（8 卡 2048 MiB 默认池对照）、Exp 4（可选 `native_arena` / 长序列探针）。
  - 确认合并后生效配置中 `parallel.fsdp_plan.cpu_offload: false`、`training.optimizer: adamw`、`features.recompute_plan.op_replay_scopes: []`、`features.activation_offload_plan.quantizer: null`、`features.swap_plan.capacity_mb: 0`、`features.swap_plan.enable_prefetch: false`、`codec_threads: 1`、`NON_MEGATRON=true`。
- **Stage 4（结果汇总与上报）**：
  - 运行 `PYTHONPATH=src python3 experiments/ascend_qwen3vl_swapcore/scripts/04_parse_ab_results.py --baseline <base> --compressed <comp> --output-md <md> --output-json <json>`，并严格按《运行阶段与异常反馈报告模板》输出完整汇报。

### 三、九条绝对操作红线（违者立即停止并报错）
1. **禁止修改原容器**：严禁向正在/曾经跑通基线的原容器执行 `pip install`、改源码或重启。
2. **禁止伪造或补全任何指标**：所有耗时、压缩率、显存/DRAM、RSS、Loss 数字必须来自命令原始输出；未测出的项必须写 `N/A`，禁止估算或美化。
3. **禁止跳过门禁**：Stage 1 未全绿前禁止修改 `MindSpeed-MM`；Stage 2 未跑通 `NON_MEGATRON=true` 基线前禁止启动 Stage 3 压缩对照。
4. **禁止跨容器拷贝 `libact_codec.so`**：必须在当前 `dev` 容器内用本地工具链重新编译，避免 `glibc` / `libstdc++` ABI 不兼容；如需显式定位库文件，使用 `ACT_CODEC_LIB_PATH`。
5. **禁止猜测行号修改 MindSpeed-MM**：改代码前必须先运行 `02_inspect_mindspeed_mm.py` 并把真实符号与行号贴入报告。
6. **禁止混杂实验变量**：严禁在未说明的情况下同时改动 `CPUOffloadPolicy`、`AdamWSwap`、`OpReplay`、设备侧量化、`capacity_mb` 或 `codec_threads`。
7. **禁止吞异常或篡改测试断言**：遇到报错或测试失败时，保留完整 Traceback 原文并立刻停止，按反馈模板上报。
8. **禁止整仓混入 `MindSpeed-MM`**：保持双仓分离，仅通过 `experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py` 在独立 `MindSpeed-MM` 仓库的 `feat/swapcore-adacode-compression` 分支同步应用补丁（若内网版本有漂移，须先上报 `--status` 输出与 `git diff`，禁止自行盲改四文件后忽略 `manifest.json` 校验）。
9. **死限制：压缩率唯一口径**：所有文档、报告、图表与反馈表格里的压缩率，**一律**使用 **`(1 - 压后大小 / 压前大小) × 100%`**（无压缩记 `0.00%`，膨胀记负百分比；有效压缩率压后大小必须计入 `allocated_bytes + metadata_bytes + raw_fallback_bytes`）。严禁使用 `压前 / 压后` 倍率（如 `1.35×`、`CR = 1.40x`、`压缩比`）或把剩余占比 `压后 / 压前`（如 `71.78%`）称作压缩率。详情见仓库根目录 [AGENTS.md](../../AGENTS.md)。

### 四、必须保留并归档的产物清单
- `baseline_container_inspect.json` 与 `baseline_container_diff.txt`
- `preflight_report.txt` 与 `preflight_report.json`
- `01_build_and_bench_native.sh` 完整构建、SIMD 检查、`ctest`、`bench_phase0`、`unittest` 输出
- `npu_standalone_bench.json`
- `mindspeed_mm_audit.json` 与 `apply_to_mindspeed_mm.py --status` / `--apply --run-tests` 完整输出（如发生漂移需附带 `--3way` 或人工冲突报告）
- 每个实验（Stage 2 基线、Exp 1–4）的完整命令行、**合并后的生效配置 YAML**、每 rank 训练日志（含 `SWAPCORE_METRICS:` JSON 行）
- `04_parse_ab_results.py` 输出的 `.md` 与 `.json` 汇总报告
````

---

## 第 1.5 部分：Stage 2.2 一键同步指令（可直接复制回复内网 DeepSeek）

我们已经**直接针对上游精确匹配内网快照的提交 `MindSpeed-MM@2b5ed5484eee3578e917ce5002d69461e9c3dc43` 完成了全部四文件集成 + 新增压缩单测**，并打包了带 SHA-256 校验与 YAML 合并功能的一键同步工具（本地 macOS 已跑通 4 套 UT 共 61 passed / 33 skipped / 0 failed，昇腾 910B 真机需在内网复验 `test_act_stash.py` 与端到端训练）。整段可直接复制回复内网 DeepSeek：

````markdown
Stage 2.1 AST 审计质量很高！我们已直接基于与你服务器完全一致的 `MindSpeed-MM` 提交 `2b5ed5484eee3578e917ce5002d69461e9c3dc43` **完成并测试了四文件集成补丁与新增 UT**，请**停止手写 Stage 2.2 补丁**，改用随 `actCpuOffload` 分支 `feat/ascend-mindspeed-mm-swapcore` 下发的一键同步工具直接应用与验证。

### 本次补丁已内置的 5 项审计修正 + 1 项关键 YAML Schema 修正
1. **压缩落点在 `_wait_d2h(compress=True)`**：`swap_out()` 保持异步进入 `D2H_IN_PROGRESS`；`_wait_d2h()` 保留设备流等待并在 `codec` 启用时补 `_host_sync_event(_d2h_event)` 后压缩并立即释放 `_cpu_buf`；`consume()`/`clear()` 命中在途 D2H 时传 `compress=False` 并做主机同步释槽。
2. **纯值布局 `TensorBufferLayout`（防锁页引用泄漏）**：`slab_arena.py` 保留 `SlabArena.__init__(slab_size_bytes=...)` 不变，新增零引用 `TensorBufferLayout`、`TensorBuffer.extract_layout()`、`SlabArena.allocate_for_layout()`（512B 对齐），压缩成功后立即 `arena.free(_cpu_buf)` 且 `_cpu_buf = None`。
3. **双账本严格分离**：`SlabArena.stats()` 只记录 pinned 内存（并补 `peak_total_capacity` / `peak_active_used`）；压缩后 DDR 字节（`allocated_bytes` / `metadata_bytes` / `workspace_bytes`）仅由 `SwapCoreAdaCodeCodec.stats()` 记录并在 `SwapCache` / `SwapManager` 汇总。
4. **完整 H2D / `get()` / 回滚语义**：`swap_in()` 申请临时 `_h2d_staging_buf` 解压并在异常时安全回滚；`_wait_h2d()` 执行 `_host_sync_event(_h2d_event)` 后释槽并保留 `_compressed_block`（确保 `REPLICATED -> DDR_ONLY` 零拷贝再驱逐）；`get()` 支持压缩态 `DDR_ONLY` 解压；`clear()` 全状态幂等。
5. **`orig_dtype` 防踩坑 + `step_end()` 顺序 + `quantizer` 互斥校验**：`compress_window` 显式传 `orig_dtype=layout.dtype`；`SwapManager.step_end()` 严格按 `cache.clear()` → `codec.mark_step_end()` → 输出 `SWAPCORE_METRICS: {...}` JSON 顺序执行（可直接被 `04_parse_ab_results.py` 解析）；`FeatureArguments` 拒绝同时开启 `cpu_compression.enabled=True` 与有损 `activation_offload_plan.quantizer` / `op_replay_scopes[*].quantizer`，并对默认 `capacity_mb=1024.0` / `enable_prefetch=True` 发告警。
6. **关键 YAML Schema 修正（务必用 `--merge-config`）**：真实 `FeatureArguments` 中 **`swap_plan` 是 `activation_offload_plan` 的同级节点**，并非嵌套在内！因为 `BaseArguments` 默认 `extra='allow'`，写错层级会被静默忽略！仓库内 `experiments/ascend_qwen3vl_swapcore/configs/*.overlay.yaml` 已全部修正为真实 Schema（`parallel.fsdp_plan.cpu_offload: false`、`training.optimizer: adamw`、`features.enable_activation_offload: true`、`features.recompute_plan.op_replay_scopes: []`、`features.activation_offload_plan.{impl: stash, quantizer: null}`、`features.swap_plan.{...}`）。

### 请按以下 5 步执行
```bash
# 1. 回退 MindSpeed-MM 上未完成的 Stage 2.2 手工草稿到干净的上传基线快照
cd /workspace/MindSpeed-MM
git checkout -- mindspeed_mm/fsdp/params/feature_args.py \
                mindspeed_mm/fsdp/features/memory/slab_arena.py \
                mindspeed_mm/fsdp/features/memory/swap_core.py \
                mindspeed_mm/fsdp/features/memory/swap_manager.py

# 2. 同步最新 actCpuOffload（feat/ascend-mindspeed-mm-swapcore）并确认 --status 为 UNPATCHED_EXACT
cd /workspace/actCpuOffload
python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
  --mindspeed-mm-root /workspace/MindSpeed-MM --status

# 3. 一键建分支、应用补丁、校验 SHA-256、py_compile 并跑全部 4 套 SwapCore UT（含昇腾上的 test_act_stash.py）
python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
  --mindspeed-mm-root /workspace/MindSpeed-MM \
  --apply --create-branch feat/swapcore-adacode-compression --run-tests

# 4. 合并真实 Schema 的基线与实验配置 YAML（以 baseline_ondemand 与 adacode_ondemand 为例）
mkdir -p ./configs_merged
for name in baseline_ondemand adacode_ondemand adacode_slab2g adacode_native_arena; do
  python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
    --merge-config \
    --base-yaml /workspace/MindSpeed-MM/examples/qwen3vl/qwen3vl_8B_config_v1.yaml \
    --overlay-yaml experiments/ascend_qwen3vl_swapcore/configs/qwen3vl_8b_stash_${name}.overlay.yaml \
    --output-yaml ./configs_merged/qwen3vl_8b_${name}.yaml
done

# 5. 设置 NON_MEGATRON=true，用 ./configs_merged/qwen3vl_8b_baseline_ondemand.yaml 跑短步基线，
#    通过后继续 Stage 3（Exp 1–4）与 Stage 4（04_parse_ab_results.py）
```

> 若第 2 步 `--status` 返回 `BASE_MISMATCH` 或 `PARTIAL_OR_DRIFTED`（而非 `UNPATCHED_EXACT`），请立即停止并按第 2 部分反馈模板贴出 `--status --json` 输出，不要强行覆盖或手改。

完成后请按第 2 部分模板回传 4 套 UT 在昇腾 910B 上的真实结果（尤其是 `test_act_stash.py`）与 Stage 2.3 基线短跑日志。
````

---

## 第 2 部分：标准化《运行阶段与异常反馈报告模板》

要求内网 DeepSeek 在**每个 Stage 结束或发生异常中断时**，严格按以下格式逐项填写（未执行的阶段/未采集到的指标统一填 `N/A`，禁止删减栏目）：

````markdown
# 昇腾 910B MindSpeed MM SwapCore 运行反馈报告

## 1. 阶段状态总览
- **当前 Stage 与步骤**：例如 `Stage 1 / Step 1.3` 或 `Stage 3 / Exp 2`
- **当前状态**：`SUCCESS` | `BLOCKED` | `FAILED` | `PARTIAL`
- **执行时间与节点标识**：`<YYYY-MM-DD HH:MM> / <hostname>`

## 2. 完整可执行复现命令（含环境变量）
```bash
# 原样粘贴实际执行的环境变量与完整命令（包括 CANN set_env.sh、NON_MEGATRON、ACT_CODEC_LIB_PATH、ASCEND_RT_VISIBLE_DEVICES 等）
```

## 3. 环境指纹与源码巡检摘要
### 3.1 `preflight_report.json` 关键字段（Stage 0/1 必填）
- **OS / Kernel / Arch**：`<例如 Linux ... aarch64>`
- **CPU 型号 / 核数 / NUMA 节点**：`<lscpu / numactl 摘要>`
- **系统可用内存 & `ulimit -l` (memlock)**：`<free -h / ulimit -l 原文>`
- **编译器 & CMake**：`<g++ --version / cmake --version>`
- **CANN & NPU**：`ASCEND_TOOLKIT_HOME=<...>`；`npu-smi info` 卡数与健康状态摘要
- **Python & 关键包版本/路径**：
  - `python`: `<version>`
  - `torch`: `<version>` (`<__file__>`)
  - `torch_npu`: `<version>` (`<__file__>`)
  - `mindspeed_mm`: `<git HEAD>` (`<__file__>`)
  - `act_cpu_offload`: `<git HEAD>` (`<__file__>`)
- **`actc_simd_backend`**：`<必须为 ARM64-NEON 或贴出实际值>`

### 3.2 `mindspeed_mm_audit.json` 关键字段（Stage 2+ 必填）
- **`swap_core.py` 路径与关键类/方法行号**：`SwapHandle` (L`?`-`?`), `_wait_d2h` (L`?`), `_wait_h2d` (L`?`), `swap_in` (L`?`), `consume` (L`?`), `clear` (L`?`), `get` (L`?`), 状态集合 `[...]`
- **`slab_arena.py` 路径与签名**：`_DMA_ALIGN` (L`?`), `SlabArena.__init__` (L`?`, 参数 `[...]`), `SlabArena.on_demand()` 路径, `TensorBuffer` (`slab_slice` / `restored` / 纯值 `to_layout_desc()` 改造点)
- **`swap_manager.py` / `feature_args.py` / `act_stash.py` / `apply_features.py` 路径与行号**：`SwapManager.get_cache()` 与 `SwapManager.step_end() -> cache.clear()` 挂钩位置
- **`SwapPlanConfig` 实际生效值核验**：`capacity_mb=<必须为 0 或说明原因>`, `enable_prefetch=<必须为 false 或说明原因>`, `cpu_arena_slab_size_mb=<null / 2048>`, `quantizer=<已禁用>`
- **MindSpeed-MM 补丁同步状态与分支**：分支名 `<例如 feat/swapcore-adacode-compression>`、`apply_to_mindspeed_mm.py --status` 状态（`UNPATCHED_EXACT` / `PATCHED_EXACT` / `PARTIAL_OR_DRIFTED` / `BASE_MISMATCH`）
- **已通过的 UT 清单**：`test_swap_core.py` / `test_slab_preallocation.py` / `test_act_stash.py` / `test_swap_core_adacode.py`（贴出实际 `passed/failed/skipped` 计数）

## 4. 原始报错 Traceback / 关键运行 Logs（原文粘贴，严禁删改）
```text
<粘贴完整 Traceback 或训练/基准日志最后 50–150 行，以及 04_parse_ab_results.py 原始终端输出；若无报错贴出关键 PASS/完成摘要段落>
```

## 5. 四类核心指标汇总表（未运行/未获得项一律填 N/A，严禁估算）

### 5.1 正确性与数值一致性
| 指标项 | Baseline | Treatment (AdaCode) | 差值 / 判定 |
|---|---|---|---|
| 独立门禁 `max_abs_diff` | `N/A` | `<值或 N/A>` | `<PASS/FAIL/N/A>` |
| 端到端 Loss（Step 0 / 末步） | `<值或 N/A>` | `<值或 N/A>` | `<delta 或 N/A>` |
| 端到端 Grad-Norm（Step 0 / 末步） | `<值或 N/A>` | `<值或 N/A>` | `<delta 或 N/A>` |

### 5.2 压缩结果分布与有效压缩率（仅 Treatment，统一口径 `(1 - 压后 / 压前) × 100%`）
| 指标项 | 实测值（或 N/A） |
|---|---|
| `compressed` 次数 / 字节占比 | `<...>` |
| `fallback_unsupported` 次数 | `<...>` |
| `fallback_insufficient_saving` 次数 | `<...>` |
| `fallback_error` 次数 & `last_error` | `<...>` |
| 裸 Payload 压缩率 vs **有效压缩率（`(1 - (allocated_bytes + metadata_bytes + raw_fallback_bytes) / raw_bytes) × 100%`，膨胀记负值）** | `<...%>` |

### 5.3 主机内存峰值、滞留与独立进程 RSS（跨组比较唯一口径：`host_total_peak_bytes`）
| 指标项 | Baseline | Treatment (AdaCode) | 差值 |
|---|---|---|---|
| `pinned_arena` 峰值 (`peak_total_capacity_bytes` / `peak_active_slot_bytes`，仅 DMA 暂存，不可单独作跨组节省结论) | `<...>` | `<...>` | `<...>` |
| 步末 `pinned_arena` 滞留（`active_slot_bytes` / `idle_std_slab_count`） | `<...>` | `<...>` | `<...>` |
| Host 总驻留：单 rank 峰值（`host_total_peak_bytes`，**跨组唯一主口径**） | `<...>` | `<...>` | `<...>` |
| Host 总驻留：当步峰值（`host_step_peak_bytes`）/ 压缩与 workspace 峰值 | `<...>` | `<...>` | `<...>` |
| `native_arena` committed 峰值（`native_arena_committed_peak_bytes`，Linux 按需缺页） | `N/A` | `<...>` | `<...>` |
| Host 总驻留：多卡同时点聚合 (`same_timestamp_sum`) | `<...>` | `<...>` | `<...>` |
| Host 总驻留：各 rank 峰值之和上界 (`sum_of_peaks`) | `<...>` | `<...>` | `<...>` |
| 独立进程 RSS / HWM (`get_process_rss_bytes`) | `<...>` | `<...>` | `<...>` |

### 5.4 端到端步时拆解（严格区分首步与稳态步）
| 指标项 | Baseline | Treatment (AdaCode) | 增量 / 占比 |
|---|---|---|---|
| 首步（Step 0）步时 (`s`) | `<...>` | `<...>` | `<...>` |
| 稳态步（Step >= 1）中位数 / 均值 / p95 / max 步时 (`s`) | `<...>` | `<...>` | `<...>` |
| Codec 稳态 `encode` / `decode` 中位数、均值、p95、max (`s`) | `N/A` | `<...>` | `<...>` |
| 同步编解码 / D2H / H2D 分项耗时 (`s`) | `<...>` | `<...>` | `<...>` |
| `04_parse_ab_results.py` 综合判定 | — | — | `<PASS / WARN / FAIL / N/A>` |

## 6. 已验证排除的原因与当前精确卡点
- **已验证通过 / 已排除的假设**：
  1. `<例如：已核实 actc_simd_backend == ARM64-NEON，ctest 与 03_run_npu_standalone_bench.py Suite A/B 均 PASS>`
  2. `<例如：已确认 NON_MEGATRON=true 且关闭了 CPUOffloadPolicy / AdamWSwap / OpReplay>`
- **当前唯一精确卡点（或下一步拟执行动作）**：
  - `<明确描述卡在哪个文件/函数/参数/报错，需要外部架构侧提供什么诊断或补丁>`
````

---

## 第 3 部分：相关参照文档

- 架构与不变量契约：[migration_architecture.md](migration_architecture.md)
- 五阶段操作步骤与排障手册：[qwen3vl_8b_experiment_handbook.md](qwen3vl_8b_experiment_handbook.md)
- 昇腾 910B 实测综合实验报告（Stage 3 + Sync #2 + Sync #3）：[ascend_910b_swapcore_experiment_report.md](ascend_910b_swapcore_experiment_report.md)
- 昇腾试验脚本与配置文件集：[experiments/ascend_qwen3vl_swapcore/](../../experiments/ascend_qwen3vl_swapcore/README.md)

---

## 第 4 部分：增量同步与测试任务日志（每次同步请内网 DeepSeek 直接阅读最新一条）

### Sync #1（历史记录）

- Stage 2.2 四文件集成与 Patch v1 首次下发指令已归档于上文 **第 1.5 部分**。

### Sync #2（2026-12-21）：Stage 3 验收结论、Patch v2（6 项修复）同步与下一阶段测试任务

以下整段可直接作为内网 DeepSeek 的本轮执行说明：

````markdown
#### 1. Stage 2.3 + Stage 3 验收结论与统一口径（红线 #9）
- **阶段判定：Phase A 核心可行性门禁通过（条件 GO）**。确定性模式下 6/6 步 loss 与 grad_norm 逐位一致，`verify_roundtrip` 1512/1512 块零错误零回退，步末零残留，非确定性生产配置稳态步时落入噪声区间。
- **统一压缩率口径（死限制：`(1 - 压后大小 / 压前大小) × 100%`，禁止使用倍率或旧术语）**：
  - 端到端有效压缩率（含元数据 `3.3 KiB/步`）：**`28.62%`**（`46.69 → 33.30 MiB`，三种存储模式一致，超过 `>= 20.0%` 门禁）；独立 CPU 微基准压缩率 **`29.16%`**。
  - **宿主总内存峰值降幅（跨组唯一主口径 `host_total_peak_bytes`）**：`adacode_ondemand` 为 **`26.75%`**（`46.69 → 34.20 MiB`），`adacode_native_arena` 为 **`28.61%`**（`46.69 → 33.33 MiB`）。
  - Pinned 独立降幅 `98.12%`（`46.69 → 0.88 MiB`）仅反映 DMA 暂存槽解耦，**不可替代宿主总内存降幅**；`adacode_ondemand` 与 `adacode_native_arena` 的 `0.87 MiB` 差值源自 `cpu_bytes` 模式常驻复用的编码缓冲 `self._scratch`（`workspace_bytes`）。
  - `adacode_native_arena` 后续须同时汇报按需缺页预留量 `native_arena_committed_peak_bytes`。

#### 2. 对报告 §7「需要你定的事」的明确裁决
1. **`adacode_deter_noverify`**：**不必专门阻塞等卡补跑**（无损与开销归因已闭环）；仅当 0–3 卡恰好空闲时可顺手补跑 2.5 分钟收口（见 Task T4）。
2. **6 项补丁/遥测/单测问题**：**不要在内网 `MindSpeed-MM` 侧直接改代码或提 PR**，继续保持 `actCpuOffload` 为唯一修改源；本轮已全部在 `actCpuOffload` 修复并重新打包为 **Patch v2**（`mindspeed_mm_swapcore_adacode.patch`，`77,759 B`，sha256 `64053ac7e4fdccdf...`）。
3. **启动前设备占用核查**：鉴于 `npu_owners.json` 与 `npu-smi` 可能陈旧，启动分布式训练前先确认目标卡无他人的 vLLM 进程及 `HCCL` 端口冲突。

#### 3. Patch v2 内置的 6 项修复摘要
1. **在途水位线采样 + `native_arena` committed 透出（Issue #1）**：`SwapHandle` 在 `D2H_IN_PROGRESS`、压缩释放后与 `H2D_IN_PROGRESS`（`compressed_block` + `h2d_staging_buf` 瞬态共存）三处通知 `SwapCache._record_host_watermark()`（走 O(1) `codec.live_memory_bytes()`）；`SWAPCORE_METRICS` 新增 `host_step_peak_bytes`、`compressed_peak_bytes`、`workspace_peak_bytes`、`native_arena_committed_bytes` 与 `native_arena_committed_peak_bytes`；`04_parse_ab_results.py` 增补 Metric Contract 声明与 `Native arena committed peak` 行。
2. **顶层压缩率契约对称（Issue #2）**：`enabled=True` 与 `enabled=False` 双分支统一在 `compression` 顶层输出 `effective_compression_rate_pct`（主口径）与 `effective_compression_ratio`（兼容旧键）。
3. **累计量与单步量显式拆分 + `raw_fallback_bytes` 入账（Issue #3）**：`codec` 新增 `raw_fallback_bytes` 与 `total_raw_bytes` 并将回退字节严格计入有效压缩率压后分子；`step_delta` 新增 `raw_fallback_bytes`、`total_raw_bytes`、`effective_compression_rate_pct`；`SWAPCORE_METRICS.compression` 保留旧键兼容，同时新增显式 `*_cumulative` 与单步 `step_raw_bytes` / `step_allocated_bytes` / `step_metadata_bytes` / `step_raw_fallback_bytes` / `step_effective_compression_rate_pct`。
4. **稳态耗时抗离群统计（Issue #4）**：`codec_step.steady_state` 在保留 `mean_*` 兼容键的同时新增 `median_encode_time_s` / `median_decode_time_s`、`p95_*` 与 `max_*`；`04_parse_ab_results.py` 输出 `baseline_steady_p95_s` 与 `steady_step_p50_overhead_pct`。
5. **消除 `'cpu_compression' is not a BaseArguments subclass` 警告（Issue #5）**：根因为 `Optional[CpuCompressionConfig]` 是 `Union` 导致 `config_manager.py` 的 `isinstance(..., type)` 为 `False`；改为 `cpu_compression: CpuCompressionConfig = field(default_factory=CpuCompressionConfig)` 并配 `mode='before'` 兼容 YAML `null`，实测 `ConfigManager` 处理 `verify_roundtrip: true` 与 `cpu_compression: null` 均零警告。
6. **裁定并修复非 pinned 512B 对齐断言（Issue #6）**：Linux 下 `pin_memory=False` 仅保 64B 基址对齐，`allocate_for_layout` 保证槽内偏移 `byte_start % 512 == 0`（生产 `pin_memory=True` 页对齐故 24/24 通过）；单测已改为断言 `byte_start % _DMA_ALIGN == 0` 与相对基址偏移一致，并补充 pooled arena 下 `byte_start > 0` 用例。

#### 4. Patch v1 → Patch v2 安全升级步骤（严禁直接用 v2 的 `--revert` 回退 v1）
> **重要警告**：Patch v2 的 hunk 与 Patch v1 不同，**禁止在已应用 Patch v1 的工作树上执行新 `--revert`**（`git apply -R` 会失败）。必须先将 `/workspace/MindSpeed-MM` 彻底重置回基线快照提交 `2b5ed5484eee3578e917ce5002d69461e9c3dc43` 再应用 Patch v2。

```bash
# 1. 拉取最新 actCpuOffload（feat/ascend-mindspeed-mm-swapcore）并确认包含 Sync #2 与 Patch v2
cd /workspace/actCpuOffload
git pull --ff-only origin feat/ascend-mindspeed-mm-swapcore

# 2. 将 MindSpeed-MM 彻底回退至基线快照（如 Patch v1 已提交到分支，请改用 git reset --hard <baseline_commit>）
cd /workspace/MindSpeed-MM
git checkout -- mindspeed_mm/fsdp/params/feature_args.py \
                mindspeed_mm/fsdp/features/memory/slab_arena.py \
                mindspeed_mm/fsdp/features/memory/swap_core.py \
                mindspeed_mm/fsdp/features/memory/swap_manager.py
rm -f tests/ut_fsdp/features/memory/test_swap_core_adacode.py

# 3. 确认状态为 UNPATCHED_EXACT
cd /workspace/actCpuOffload
python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
  --mindspeed-mm-root /workspace/MindSpeed-MM --status

# 4. 应用 Patch v2、py_compile 并跑全部 4 套 SwapCore UT（重点确认 test_allocate_for_layout_restores_strided_and_unaligned_offset 通过）
python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
  --mindspeed-mm-root /workspace/MindSpeed-MM \
  --apply --create-branch feat/swapcore-adacode-compression --run-tests
```

升级验收检查项：
- 4 套 UT 全部 `0 failed`（含 `test_allocate_for_layout_restores_strided_and_unaligned_offset`）；
- 带 `verify_roundtrip: true` 启动时，日志中**不再出现** `Failed to register YAML field ... 'cpu_compression'` 警告；
- `SWAPCORE_METRICS` JSON 中包含 `effective_compression_rate_pct`、`*_cumulative`、`step_*`、`host_step_peak_bytes`、`native_arena_committed_peak_bytes` 以及 `codec_step.steady_state.{median,p95,max}_*`。

#### 5. 下一阶段测试任务清单（按优先级执行）
- **Task T1（无需等 NPU，约 2 分钟）— 既有日志复核与 `iter4` 尖峰初查**：
  1. 检查已有 Stage 3 `summary.json` / `run.log` 中 `codec_step.step_delta.decode_calls` 是否确为 `63`（并核查 `bench_codec_verify.py` 解码目标缓冲是否存在首次缺页/额外拷贝导致 `79.4 ms` vs 真机 `22.8 ms` 差距）；
  2. 结合 `iter4` 尖峰现象，初步排查是否由 Python GC、dataloader 周期边界或同机 vLLM 进程抢核触发（后续放量时可跑 `8–10` 步观察尖峰是否周期出现，并记录 `gc.get_count()` 或 `OMP_NUM_THREADS` / CPU 负载）。
- **Task T2（主线高价值试验 — 8 卡 + 长序列放量；若 8 卡不可用可先 4 卡）**：
  - 将每卡卸载工作集从 `46.69 MiB` 拉升至数百 MiB–GiB 级：**`cutoff_len=4096`**（若显存允许再测 **`cutoff_len=8192`**），固定 `micro_batch=1`、`8–10` 步、`capacity_mb: 0`、`enable_prefetch: false`、`codec_threads: 1`、`quantizer: null`、`NON_MEGATRON=true`；
  - 对比三组：`baseline_ondemand` vs `adacode_ondemand` vs `adacode_native_arena`；
  - 必采字段：`host_total_peak_bytes`、`host_step_peak_bytes`、`compressed_peak_bytes`、`workspace_peak_bytes`、`native_arena_committed_peak_bytes`、`process_rss`、`step_effective_compression_rate_pct`、`codec_step.steady_state.{median,mean,p95,max}_{encode,decode}_time_s`、`fallback_*` 分布，并用 `04_parse_ab_results.py` 产出 `.md` 与 `.json`。
- **Task T3（Phase B 摸底，在 T2 完成后执行）**：
  1. 在 `adacode_native_arena` 上扫描 `codec_threads` = `1` / `2` / `4`（留意多进程 CPU 争抢与 Kunpeng NUMA 带宽）；
  2. 开启上游异步缓存与预取（`capacity_mb > 0` + `enable_prefetch: true`），对比 `baseline` vs `adacode_native_arena` 的 HBM 命中、DDR 读取延迟与稳态步时中位数。
- **Task T4（可选，低优先级）**：
  - 仅当 `0–3` 卡恰好空闲时顺手补跑 `adacode_deter_noverify`（约 2.5 分钟），完成端到端校验开销拆解收口；否则跳过。

#### 6. 回传格式要求
- 请严格按本文 **第 2 部分《运行阶段与异常反馈报告模板》** 回传结果；
- 所有压缩率必须按 **`(1 - 压后大小 / 压前大小) × 100%`** 上报（遵守红线 #9 与 `AGENTS.md`）；
- 跨组内存对比唯一使用 **`host_total_peak_bytes`**（同时单独列出 `native_arena_committed_peak_bytes` 与 `pinned_peak_bytes`）；
- 稳态步时与编解码耗时须同时报告 **中位数（p50）**、**均值**、**p95** 与 **max**。
````

### Sync #3（2026-12-21）：4096 放量结果验收、1.86 s 缺口与 `cap1024` 根因闭环及轻量收口任务

以下整段可直接作为内网 DeepSeek 的本轮执行说明：

````markdown
#### 1. Sync #2 验收结论与正式归档
- **Phase A 全面过关（GO to Phase B）**：Patch v2 在真机上 4 套 UT **`96 passed / 1 skipped / 0 failed`**、配置警告清零；`cutoff_len=4096`（`1133.44 MiB/rank`，24× 放量）下有效压缩率 **`28.64%`**、宿主总峰值降幅 **`25.87%`**（`adacode_native`: `1133.44 → 840.16 MiB`，`native_arena` committed `848.0 MiB` 仅高 `0.9%`）、确定性 10/10 步逐行一致、`2520/2520` 块零错误零回退，且 `adacode_native`（`ct1/ct2/ct4`）稳态 p50 **`3.245 → 3.075 → 2.853 s`** 全面反超未压缩基线（`3.521–3.886 s`）。
- Stage 3 + Sync #2 全部实测结果已正式归档至 `docs/ascend/ascend_910b_swapcore_experiment_report.md`。

#### 2. 三个源码级根因闭环（直接解答 Sync #2 遗留疑点）
1. **「确定性 + 压缩多出 `+1.86 s`」已完全破案（无需再定向 profile 重叠问题，同时收回 T1.3「校验开销可忽略」结论）**：
   - 核对 `src/act_cpu_offload/ascend/swap_codec.py`：`self._encode_time_s` 在 `if self.config.verify_roundtrip:` **之前**即已结算，所以 `encode_time_s`（`0.702 s`）从未包含校验耗时！
   - 缺失的 **`+1.86 s`** 正是未入账的 `_verify_block_roundtrip_locked()`：63 块全量解码（约 `1.14 s`）+ 旧代码每步 `2 × 1133 MiB = 2.27 GiB/rank` Python `bytes` 堆拷贝与比对（约 `0.7 s`）≈ `1.84 s`。
2. **`native_cap1024` 仅省 `2.36%` 主机内存的根因**：
   - `capacity_mb=1024` 占了每 rank 总卸载量 `1133.44 MiB` 的 `90%`。在 `SwapCache`（`keep_rate=0`）中，未超硬上限的 `~1024 MiB` 留在 `D2H_IN_PROGRESS` 持有未压缩 pinned `_cpu_buf` 直至反向 `consume()` 走快捷路径跳过压缩，仅超出的 `109.44 MiB/rank`（4 卡 ≈ `438 MiB`，与实测 `~440 MiB` 一致）真正进入压缩。
   - 合理测试异步容量管理 + 压缩时，`capacity_mb` 应取卸载工作集的 **`10%–25%`**（即 **`128–256 MiB`**）。
3. **`04_parse_ab_results.py` 生产组 correctness=FAIL 根因**：
   - 非确定性 10 步过拟合到 `loss ≈ 1e-3` 后，饱和尾部的极小 `grad_norm` 相对差被噪声放大。现已新增 `--non-deterministic` 参数，在保持 `NaN/Inf` 与 `bit_exact=False` 为硬 `FAIL` 的前提下，将非确定性末步漂移降级为 `WARN`。

#### 3. 本轮代码小修与一键同步（无需重打 MindSpeed-MM 补丁！）
- 本轮仅修改了 `actCpuOffload` 内的 Python 文件（`MindSpeed-MM` 补丁 **Patch v2 未变动**，不要重跑 `apply_to_mindspeed_mm.py`）：
  1. `src/act_cpu_offload/ascend/swap_codec.py`：新增 `verify_time_s` / `verify_calls` 独立计时（入 `timing`、`step_delta` 与 `steady_state.{mean,median,p95,max}_verify_time_s`）；`_verify_block_roundtrip_locked()` 改用零拷贝 `memoryview` 替代 2× `bytes` 拷贝；
  2. `experiments/ascend_qwen3vl_swapcore/scripts/04_parse_ab_results.py`：新增 `--non-deterministic` 选项。
- 同步命令（因为 `actCpuOffload` 是 `-e .` 可编辑安装，拉取即生效）：
```bash
cd /workspace/actCpuOffload
git pull --ff-only origin feat/ascend-mindspeed-mm-swapcore
PYTHONPATH=src $PY -m unittest tests/test_ascend_swapcore.py tests/test_ascend_experiment_kit.py tests/test_doc_compression_metric_rule.py -q
```

#### 4. Sync #3 轻量收口测试任务（按优先级排序）
- **Task T1（约 5 分钟，高优先级）— 实证 `+1.86 s` 消失 & `verify_time_s` 验收**：
  1. 在 4 卡 `cutoff_len=4096` 确定性模式下，将 `deter_native` 的 `verify_roundtrip` 设为 **`false`** 跑一轮（`codec_threads=1` 和/或 `codec_threads=2`），确认稳态步时直接回落并与 `deter_baseline` 对齐，且 10 步 loss / grad_norm 仍逐行一致；
  2. 可选顺手跑 2 步 `verify_roundtrip: true` 冒烟，确认 `SWAPCORE_METRICS` 中 `codec_step.step_delta.verify_time_s` 与零拷贝优化后的校验耗时下降幅度。
- **Task T2（约 10 分钟，高优先级）— `capacity_mb=128` / `256` + `enable_prefetch=true` 甜点区验证**：
  - 固定 `cutoff_len=4096`、`codec_threads=2`、`verify_roundtrip=false`，对比：
    - `baseline_cap128` vs `adacode_native_cap128`
    - `baseline_cap256` vs `adacode_native_cap256`
  - 重点采集 `host_total_peak_bytes`、`pinned_peak_bytes`、`native_arena_committed_peak_bytes`、`step_raw_bytes`（验证大部分张量确实进入了压缩）、`step_effective_compression_rate_pct` 与稳态 p50 / mean 步时。
  - 生产 A/B 汇总时使用 `04_parse_ab_results.py --non-deterministic`，确定性保真对保持默认严格模式。
- **Task T3（条件执行，等 8 卡空闲时）— 8 卡 `cutoff_len=4096` 扩展复验**：
  - 若 `0–3` 卡释放，用 `codec_threads=2` 跑 8 卡 `baseline_ondemand` vs `adacode_native` vs `adacode_native_cap256`；若短期仍仅 4 卡可用，完成 T1 + T2 后即可直接回传，准备进入 Phase B。

#### 5. 回传要求
- 仍按第 2 部分模板回传，严格遵守红线 #9（压缩率唯一公式 `(1 - 压后大小 / 压前大小) × 100%`）、跨组内存用 `host_total_peak_bytes`，步时同时报 p50 / mean / p95 / max。
````

### Sync #4（2026-12-21）：Phase A 全绿收口、`verify_roundtrip` 470× 回退修复与 Phase B 前置摸底

以下整段可直接作为内网 DeepSeek 的本轮执行说明：

````markdown
#### 1. Sync #3 验收结论：Phase A 正式全绿收口
- **T1（确定性去校验）四门禁全 PASS**：`deter_native nv ct1/ct2` 10/10 步 loss / grad_norm 逐行一致、有效压缩率 **`28.64%`**、宿主峰值 **`-25.87%`**（`1133.44 → 840.16 MiB`）、同窗口 p50 **`3.333 s`（`ct1`）/ `3.060 s`（`ct2`）** 追平并优于基线 `3.361 s`，彻底闭环 Sync #2 遗留的 `+1.86 s` 缺口。
- **T2（异步容量甜点区）锁定默认配置**：**`native_arena + capacity_mb=128 + enable_prefetch=true + codec_threads=2`** 让 `88.0%` 卸载进入压缩、有效压缩率 **`28.54%`**、宿主峰值 **`854.69 MiB`**（`-24.59%`，仅比 `cap0` 多 `+14.5 MiB`，重复运行四项内存峰值逐字节一致）、同窗口 p50 **`2.752–2.761 s`**（相对 `baseline_cap128` `3.088 s` 提速 `-10.6%` 至 `-10.9%`）。
- Stage 3 + Sync #2 + Sync #3 全部实测与 Phase B 路线图已归档至 `docs/ascend/ascend_910b_swapcore_experiment_report.md`（同步规范：报告与表格一律用「实验组」而非「实验臂」，且每组附带「配置说明」）。

#### 2. `verify_roundtrip` 470× 回退修复（无需重打 MindSpeed-MM 补丁！）
- **精准定位致谢**：你侧抓出的 `memoryview(ctypes '<B') == memoryview(bytearray 'B')` 格式串不匹配导致 CPython 放弃 `memcmp` 快路径、退化 470×（64 MiB `24.902 s`）非常精准（本地进一步实测发现即使 `.cast('B')` 仍耗时 `127.75 ms`）。
- **已修复**：`src/act_cpu_offload/ascend/swap_codec.py` 已改用原生 **`libc.memcmp(src_ptr, v_ptr, raw_window_bytes)`**（本地 64 MiB 实测 **`1.66 ms` / `38.5 GB/s`**），并在 `tests/test_ascend_swapcore.py` 新增 16 MiB 耗时上限回归单测（`< 1.0 s`）及首/尾字节篡改拦截单测。
- **同步命令（MindSpeed-MM Patch v2 无需改动）**：
```bash
cd /workspace/actCpuOffload
git pull --ff-only origin feat/ascend-mindspeed-mm-swapcore
PYTHONPATH=src $PY -m unittest tests/test_ascend_swapcore.py tests/test_ascend_experiment_kit.py tests/test_doc_compression_metric_rule.py -v
```

#### 3. Sync #4 前置摸底任务（为 Phase B 提供精确输入，全在 4 卡执行）
- **Task T1（约 3 分钟，高优先级）— `libc.memcmp` 2 步校验冒烟**：
  - 用 `deter_native`（`ct1` 或 `ct2`，`cutoff_len=4096`，仅跑 `train_iters=2` 或 `3` 步）开启 `verify_roundtrip: true`，确认首步正常完成不卡死，并采集 `SWAPCORE_METRICS` 中的 `codec_step.step_delta.verify_time_s`、`verify_calls` 与 `steady_state.median_verify_time_s`。
- **Task T2（约 5 分钟，最高架构价值）— 定位每步 `27/63` 未被 `pop()` 消费的 Stash 来源**：
  - 现有数据表明每步 `63 put` 仅有 `36 pop`（**42.9% 的压缩与卸载在反向从未被读回**）。
  - 请在只读诊断脚本或临时环境变量钩子下（**严禁改动仓库已提交源码**，可通过外部 wrapper 包装 `SwapCache.put` / `SwapCache.clear` 打点）记录 1 步内那 **27 个在 `clear()` 时仍留在 `cache.handles` 的未消费句柄**的：`put_idx`、`shape`、`dtype`、`nbytes`、累计字节占总 `1133 MiB` 的比例，以及尽可能通过栈帧/模块名判断其来源（例如是否来自冻结的 Vision Encoder、非梯度路径或重复保存视图）。
  - 该画像将直接决定 **Phase B Workstream B1（过滤冗余卸载/延迟压缩）** 能立刻白捡多少编码时间与宿主 DRAM。
- **Task T3（约 10 分钟，高载荷压力摸底）— `cutoff_len=8192`（或 `micro_batch=2`）大载荷探针**：
  - 在 4 卡空闲芯片上用推荐默认配置（`native_arena + capacity_mb=128 + enable_prefetch=true + codec_threads=2 + verify_roundtrip=false`）对比相邻组 **`baseline_cap128`** vs **`native_cap128`**，将单卡卸载工作集推至 **`2.5–4.5 GiB/rank`**（若 `cutoff_len=8192` 触发 NPU HBM OOM，改用 `cutoff_len=4096` + `micro_batch=2` 或 `cutoff_len=6144`）。
  - 重点记录：有效压缩率、`host_total_peak_bytes`、`pinned_peak_bytes`、`native_arena_committed_peak_bytes`、`process_rss`（对比大载荷下 `native_arena` 与 `baseline` 的 RSS 差额是否反转！）以及同窗口相邻对的稳态 p50 / mean 步时。

#### 4. 回传要求
- 按第 2 部分模板回传，遵守红线 #9（唯一压缩率口径 `(1 - 压后大小 / 压前大小) × 100%`）、统一称「实验组」并附「配置说明」、跨组内存用 `host_total_peak_bytes`，步时严格采用**同窗口相邻配对**并同时报 p50 / mean / p95 / max。
````


### 本地 Phase B 代码进展（2026-12-23）

上面的 Sync #4 执行说明保持原文，没有改写。下面只记录当时的本地代码状态，不构成新的上机步骤。这些代码后来已经随 Phase B 一起 push。下一步执行说明见 Sync #5。

- B2-a 后台编码和 B2-b 预取预解码已在本地实现。`async_encode` 和 `async_decode` 默认关闭，`predecode_lookahead` 默认为 2。已经完成但尚未回收的后台编码，会在 `swap_in` 时先回收，不再丢弃压缩结果。
- B1 已在本地完成。四个 overlay 的 offload 和 recompute 范围都只保留 `model.language_model.layers.{*}`。`act_stash.py` 的保护按模块判断：模块全冻结，且该次 forward 的输入都不需要梯度时，才跳过 put。前提是 `model.visual` 保持冻结，且视觉输入不需要梯度。
- 每步 27 个未 pop 的 stash 按冻结 ViT block 处理。块数占比不是字节占比，不能把旧的编码时间比例估计当作收益。
- RSS 只分析，未改分配器。
- 本地 CPU 测试：五文件 56 passed、2 subtests passed；冻结模块保护测试 12 passed、12 subtests passed；已打补丁路径检查五项通过。910B 尚未验证，不报告步时或内存收益。
- 这些改动当时只在本地提交。Sync #4 反馈之后已经 push，服务器按 Sync #5 拉取。


### Sync #5（2026-12-23）：上机验证本地 Phase B 的 B1 与后台流水

以下整段可直接作为内网执行说明。本地 Phase B 代码在提交 `fefe4f3` 之后随本次文档一起 push。它改了 MindSpeed-MM 补丁：新增 `act_stash.py`，补丁文件从 5 个变为 6 个。不能在已经打了 Patch v2 的树上直接再打一次。

````markdown
#### 1. 同步代码并重打补丁

```bash
source /home/x00956174/env312-mm.sh
cd /home/x00956174/actCpuOffload
git pull --ff-only origin feat/ascend-mindspeed-mm-swapcore
git rev-parse HEAD
git log -1 --oneline
```

确认 HEAD 包含 `fefe4f3`，以及其后的文档提交。Sync #4 的实测结果只看 `docs/ascend/ascend_910b_swapcore_experiment_report.md` 第 6 节，本文不重复归档。

先把 MindSpeed-MM 回到未打补丁的上游快照 `2b5ed5484eee3578e917ce5002d69461e9c3dc43`。当前服务器是 Patch v2。新补丁的 `--revert` 是按新补丁反向应用的，不能用来撤掉 Patch v2。若 Patch v2 已提交，用 `git reset --hard 2b5ed5484eee3578e917ce5002d69461e9c3dc43` 回到该快照；若只是工作区改动，用 `git checkout --` 恢复被改文件，并去掉 Patch v2 新增的测试文件。不要在已修改文件上叠加新补丁。

```bash
cd /home/x00956174/actCpuOffload
python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
  --mindspeed-mm-root <MindSpeed-MM 根目录> --status
# 确认 UNPATCHED_EXACT 之后再 apply
python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
  --mindspeed-mm-root <MindSpeed-MM 根目录> --apply --run-tests
python3 experiments/ascend_qwen3vl_swapcore/mindspeed_mm_patch/apply_to_mindspeed_mm.py \
  --mindspeed-mm-root <MindSpeed-MM 根目录> --status
```

期望状态为 `PATCHED_EXACT`，并且 6 个文件都是 `PATCHED`，其中包括 `mindspeed_mm/fsdp/features/memory/act_stash.py`。manifest 中的 patch sha256 应为 `8b0d20afc4d9f916ea47b16b905e863a5717a0107747d881cc94f3764cdeb95c`。

然后跑仓库 UT：

```bash
$PY tests/test_ascend_swapcore.py
$PY tests/test_ascend_experiment_kit.py
$PY tests/test_doc_compression_metric_rule.py
$PY tests/test_ascend_swapcore_async.py
ACT_STASH_MM_ROOT=<已打新补丁的 MindSpeed-MM 根目录> $PY tests/test_ascend_act_stash_frozen.py
```

重新合并四个 overlay。B1 已经把 `recompute_plan.apply_modules` 和 `activation_offload_plan.apply_modules` 收成仅 `model.language_model.layers.{*}`。

#### 2. 实验顺序

全部在 chip 4–7、`cutoff_len=4096`、`micro_batch=1`。推荐存储配置仍是 `native_arena + capacity_mb=128 + enable_prefetch=true + codec_threads=2 + verify_roundtrip=false`。`async_encode` 和 `async_decode` 默认关闭。异步开关写在 `features.swap_plan.cpu_compression` 下。

同窗口相邻对照。步时同时报首步和稳态 p50 / mean / p95 / max。跨组内存只用 `host_total_peak_bytes`。压缩率只用 `(1 - 压后 / 压前) × 100%`。

- **T1，B1 与默认同步路径。** 用新 overlay 跑确定性 10 步，`async_encode=false`，`async_decode=false`。记录每步 `put` / `pop`。若 B1 生效，put 应从 63 降到 36，pop 仍为 36，不应再有 27 个留到 `step_end()` 的视觉 stash。loss 和 grad 应与 Sync #3 确定性结果对齐：首步 `5.424102 / 462.292`。同时记录有效压缩率、`host_total_peak`、pinned、committed 和 RSS。不要把省下的字节预期成 42.9%。Sync #4 测到这 27 个句柄只有 15.19 MiB。
- **T2，B2-a。** 在 T1 同一配置上只打开 `async_encode=true`，与紧挨着的 T1 同步组比较。确认编码完成后才释放 pinned，步末 pinned 滞留为 0，已经完成但尚未回收的编码不会被丢掉。记录异步提交、完成、丢弃计数，以及 loss / grad。
- **T3，B2-b。** 保持 `enable_prefetch=true`，打开 `async_decode=true`，`predecode_lookahead=2`。与紧挨着的同步组比较。预解码不能提前释放仍需保留的压缩块。记录预解码命中和回退。
- **T4，RSS 只采样。** 在上述运行中同时记录 `process_rss`、`native_arena_committed_peak` 和能拿到的 live span。不要改分配器，不要加步末 trim。

若某一步失败，保留原始日志并停止后续开关组合，不要改仓库源码来绕过。

#### 3. 回传

按第 2 部分模板回传。写明实际 HEAD、补丁状态、6 个文件是否都是 `PATCHED`、每组的 `put` / `pop`、正确性、压缩率、`host_total_peak` 和步时。解析器若给出小于 1 的末步 loss / grad 百分比，请同时给出两个原始值和绝对差。
````
