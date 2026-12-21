# 内网 DeepSeek 协作交接指令与标准化反馈协议

> **使用说明**：当试验必须在内网隔离的昇腾 910B + Kunpeng ARM64 服务器上由内网 DeepSeek 辅助执行时，按以下两步操作：
> 1. **派发任务**：复制本文第 1 部分的 **《任务指令与操作红线》** 发给内网 DeepSeek；
> 2. **回传诊断**：要求内网 DeepSeek 每完成一个 Stage 或遇到任何阻塞时，严格按照第 2 部分的 **《运行阶段与异常反馈报告模板》** 输出报告，再将完整报告粘贴回本架构对话中进行根因定位或补丁生成。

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

### 5.3 主机内存峰值、滞留与独立进程 RSS
| 指标项 | Baseline | Treatment (AdaCode) | 差值 |
|---|---|---|---|
| `pinned_arena` 峰值 (`peak_total_capacity_bytes` / `peak_active_slot_bytes`) | `<...>` | `<...>` | `<...>` |
| 步末 `pinned_arena` 滞留（`active_slot_bytes` / `idle_std_slab_count`） | `<...>` | `<...>` | `<...>` |
| Host 总驻留：单 rank 峰值 | `<...>` | `<...>` | `<...>` |
| Host 总驻留：多卡同时点聚合 (`same_timestamp_sum`) | `<...>` | `<...>` | `<...>` |
| Host 总驻留：各 rank 峰值之和上界 (`sum_of_peaks`) | `<...>` | `<...>` | `<...>` |
| 独立进程 RSS / HWM (`get_process_rss_bytes`) | `<...>` | `<...>` | `<...>` |

### 5.4 端到端步时拆解（严格区分首步与稳态步）
| 指标项 | Baseline | Treatment (AdaCode) | 增量 / 占比 |
|---|---|---|---|
| 首步（Step 0）步时 (`s`) | `<...>` | `<...>` | `<...>` |
| 稳态步（Step >= 1）均值 / 中位数步时 (`s`) | `<...>` | `<...>` | `<...>` |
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
- 昇腾试验脚本与配置文件集：[experiments/ascend_qwen3vl_swapcore/](../../experiments/ascend_qwen3vl_swapcore/README.md)
