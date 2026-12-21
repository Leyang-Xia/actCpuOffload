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
3. `MindSpeed-MM` AST 巡检与四文件最小侵入接线（`feature_args.py`、`swap_manager.py`、`slab_arena.py`、`swap_core.py`）；
4. `NON_MEGATRON=true` 下 Qwen3-VL 8B 基线与 AdaCode 控制变量 A/B 试验；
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
- **Stage 2（MindSpeed-MM 巡检、接线与短基线）**：
  1. **双仓隔离与补丁归档约定**：严禁把 `MindSpeed-MM` 整仓 vendor/拷贝进 `actCpuOffload`。在隔离的 `MindSpeed-MM` 独立 git 仓库上从上传基线快照切出分支 `feat/swapcore-adacode-compression` 实施改动；Stage 2.2 与 Stage 3 验证通过后，将纯净的四文件 `git diff` 补丁导出归档回 `actCpuOffload/experiments/ascend_qwen3vl_swapcore/patches/`。
  2. `python3 experiments/ascend_qwen3vl_swapcore/scripts/02_inspect_mindspeed_mm.py --repo-root <mindspeed_mm_root> --output <dir>/mindspeed_mm_audit.json`
  3. **已对齐的内网真实 API（Stage 2.1 AST 审计实证）**：
     - `feature_args.py`：`SwapPlanConfig`（L26–97）默认 `capacity_mb=1024.0`、`enable_prefetch=True`、`cpu_arena_slab_size_mb: Optional[float] = 2048.0`，且存在有损 `quantizer` 管线（`SwapHandle.quantizer/meta`、`QuantizerPlan`）；Phase A 必须显式设 `capacity_mb=0`、`enable_prefetch=false`、禁用 `quantizer`；
     - `slab_arena.py`：`_DMA_ALIGN=512`，DDR 中间层为 `TensorBuffer`（`slab_slice`、`restored`、`store_from`、`prepare_landing`、`load_into`），底层签名 `SlabArena.__init__(slab_size_bytes: int = 50_000_000)`（L174）；`None` 按需语义在配置层，由 `SwapManager.get_cache()`（L67–77）映射到 `SlabArena.on_demand()`；
     - `swap_manager.py`：步末入口为 `SwapManager.step_end() -> cache.clear()`（L101–104）；
     - `swap_core.py`：`_wait_d2h`（L203–222）已确认仅执行设备流 `event.wait(stream)`，不做主机同步。
  4. 严格对照 `mindspeed_mm_audit.json` 真实类/方法/行号、`docs/ascend/migration_architecture.md` 与本文 **第 1.5 部分《Stage 2.2 四文件接线审计纠偏》** 完成四文件改造，严禁盲套行号补丁；务必落实 `_wait_d2h` 压缩落点、D2H/H2D 主机同步（`host_synchronize_event` / `event.synchronize()`）、纯值布局描述（禁留 `TensorBuffer.restored` 引用）、`SlabArena` 与 codec 独立记账、以及 `orig_dtype` 与净节省准入。
  5. 跑通 `tests/ut_fsdp/features/memory/{test_swap_core.py,test_slab_preallocation.py,test_act_stash.py}` 与新增压缩单测。
  6. 设置 `NON_MEGATRON=true`，跑通关闭压缩的 Qwen3-VL 8B 短步基线。
- **Stage 3（严格控制变量 A/B 试验矩阵）**：
  - 使用 `experiments/ascend_qwen3vl_swapcore/configs/` 下的 4 份 overlay YAML 依次执行 Exp 1（单卡按需对照）、Exp 2（8 卡按需对照）、Exp 3（8 卡 2048 MiB 默认池对照）、Exp 4（可选 `native_arena` / 长序列探针）。
  - 确认全程显式关闭 FSDP2 `CPUOffloadPolicy`、`AdamWSwap`、`OpReplay` 及设备端载荷量化，固定 `NON_MEGATRON=true`、`capacity_mb: 0`、`enable_prefetch: false`、`codec_threads: 1`。
- **Stage 4（结果汇总与上报）**：
  - 运行 `PYTHONPATH=src python3 experiments/ascend_qwen3vl_swapcore/scripts/04_parse_ab_results.py --baseline <base> --compressed <comp> --output-md <md> --output-json <json>`，并严格按《运行阶段与异常反馈报告模板》输出完整汇报。

### 三、七条绝对操作红线（违者立即停止并报错）
1. **禁止修改原容器**：严禁向正在/曾经跑通基线的原容器执行 `pip install`、改源码或重启。
2. **禁止伪造或补全任何指标**：所有耗时、压缩比、显存/DRAM、RSS、Loss 数字必须来自命令原始输出；未测出的项必须写 `N/A`，禁止估算或美化。
3. **禁止跳过门禁**：Stage 1 未全绿前禁止修改 `MindSpeed-MM`；Stage 2 未跑通 `NON_MEGATRON=true` 基线前禁止启动 Stage 3 压缩对照。
4. **禁止跨容器拷贝 `libact_codec.so`**：必须在当前 `dev` 容器内用本地工具链重新编译，避免 `glibc` / `libstdc++` ABI 不兼容；如需显式定位库文件，使用 `ACT_CODEC_LIB_PATH`。
5. **禁止猜测行号修改 MindSpeed-MM**：改代码前必须先运行 `02_inspect_mindspeed_mm.py` 并把真实符号与行号贴入报告。
6. **禁止混杂实验变量**：严禁在未说明的情况下同时改动 `CPUOffloadPolicy`、`AdamWSwap`、`OpReplay`、设备侧量化、`capacity_mb` 或 `codec_threads`。
7. **禁止吞异常或篡改测试断言**：遇到报错或测试失败时，保留完整 Traceback 原文并立刻停止，按反馈模板上报。

8. **禁止整仓混入 `MindSpeed-MM`**：保持双仓分离，改动仅落在独立 `MindSpeed-MM` 仓库的 `feat/swapcore-adacode-compression` 分支，验证后导出四文件 `git diff` 归档到 `actCpuOffload/experiments/ascend_qwen3vl_swapcore/patches/`。

### 四、必须保留并归档的产物清单
- `baseline_container_inspect.json` 与 `baseline_container_diff.txt`
- `preflight_report.txt` 与 `preflight_report.json`
- `01_build_and_bench_native.sh` 完整构建、SIMD 检查、`ctest`、`bench_phase0`、`unittest` 输出
- `npu_standalone_bench.json`
- `mindspeed_mm_audit.json` 与 `MindSpeed-MM` 改造的完整 `git diff`（归档至 `experiments/ascend_qwen3vl_swapcore/patches/`）
- 每个实验（Stage 2 基线、Exp 1–4）的完整命令行、生效配置 YAML、每 rank 训练日志与 SwapCore 指标 JSON
- `04_parse_ab_results.py` 输出的 `.md` 与 `.json` 汇总报告
````

---

## 第 1.5 部分：Stage 2.2 四文件接线审计纠偏（可直接回复内网 DeepSeek）

针对 Stage 2.1 AST 审计反馈，以下 **5 项修正** 必须在 Stage 2.2 补丁落地与合入前逐条落实，整段可直接复制回复内网 DeepSeek：

````markdown
Stage 2.1 AST 审计质量很高，6 处 API 差异定位准确，双仓基线（`MindSpeed-MM` 独立仓库分支 `feat/swapcore-adacode-compression`，不要 vendor 进 `actCpuOffload`）方案正确。

但在动手写四文件补丁时，请务必按以下 **5 项强制修正** 调整原 Stage 2.2 计划，避免隐性性能退化、锁页泄漏和静默回退：

1. **压缩落点必须放 `_wait_d2h()`（`D2H_IN_PROGRESS -> DDR_ONLY`），严禁写在 `swap_out()` 末尾**
   - `swap_out()` 必须保持异步提交 D2H 并进入 `D2H_IN_PROGRESS`；不要在 `swap_out()` 末尾强行同步压缩。
   - 在 `_wait_d2h(compress: bool = True)` 中保留原设备流等待，并增加 `host_synchronize_event(_d2h_event)` 后再调用 `codec.compress_window(...)`（失败/未达标则保留 `_cpu_buf`，成功则提交 `_compressed_block` 并释放 `_cpu_buf`）。
   - `consume()` / `clear()` 命中 `D2H_IN_PROGRESS` 时必须传 `compress=False`（仅等待 DMA 并释放 `_cpu_buf`，跳过压缩与 H2D）；在 `capacity_mb=0` 时，由 `SwapCache` 既有的 `_trim() -> _wait_for_hard_limit() -> _wait_oldest_d2h()` 自然立即触发压缩。

2. **`slab_arena.py` 必须抽出纯值布局描述，严禁保留 `TensorBuffer` 或 `TensorBuffer.restored` 引用**
   - `TensorBuffer.restored` 是指向锁页 `slab_slice` 的 CPU 视图；一旦留在 `SwapHandle._window_meta` 中，即便调用 `arena.free(_cpu_buf)`，`on_demand()` / 巨块锁页存储也会因引用计数不为零而**永不释放**。
   - 请新增纯值导出方法 `to_layout_desc()`（仅含 `dtype`、`device`、`shape`、`stride`、`window_bytes`、`relative_element_offset` 等纯标量/元组，或直接复用 `act_cpu_offload.ascend.layout.TensorLayoutDesc`）及按纯值布局重申 512B 对齐临时 `TensorBuffer` 的方法；压缩成功后必须执行 `arena.free(_cpu_buf)` 且 `self._cpu_buf = None`。

3. **严禁把压缩后字节混记进 `SlabArena.allocated_bytes`**
   - `SlabArena` 只负责 **CPU 锁页内存（Pinned Arena）** 的账本（`active_slot_bytes`、`peak_active_slot_bytes`、`total_capacity`、`allocated_bytes`）；释放 `_cpu_buf` 后锁页活跃量归零即可。
   - 压缩后的普通 DDR 占用（`allocated_bytes`、`compressed_payload_bytes`、`metadata_bytes`、`workspace_bytes`）必须独立由 `SwapCoreAdaCodeCodec.stats()` 记账，再在 `SwapCache` / `SwapManager` 侧合并输出，绝不可混写污染 `SlabArena` 口径。

4. **补齐 `swap_in()` / `_wait_h2d()` / `get()` / 异常回滚完整语义**
   - `swap_in()`：申请临时 `_h2d_staging_slot`（512B 对齐、尺寸 = window 字节数）→ `decompress_into_window()` → `prepare_landing()` + `load_into()`（或 `as_strided` 还原）→ 保持 `H2D_IN_PROGRESS`。
   - `_wait_h2d()`：保留设备流等待，并显式执行 `host_synchronize_event(_h2d_event)` 后再释放 `_h2d_staging_slot`；同时保留 `_compressed_block`，确保 `REPLICATED -> DDR_ONLY` 走零拷贝再驱逐。
   - `clear()` 命中 `H2D_IN_PROGRESS` 时亦须先 `host_synchronize_event(_h2d_event)` 再释槽，严禁 DMA 在途提前回收。
   - 检查 `SwapHandle.get()`：在压缩态 `DDR_ONLY` 下绝不能解引用已置 `None` 的 `_cpu_buf.restored`。
   - 解码或 H2D 提交抛出异常时，按 DMA 是否已提交安全回收 `_h2d_staging_slot` 并保留 `_compressed_block` 供清理。

5. **`orig_dtype` 防踩坑 + `step_end()` 顺序 + `quantizer`/默认参数强校验**
   - 调用 `codec.compress_window(slab_slice, orig_dtype=..., ...)` 时，**`orig_dtype` 必须传原激活张量 dtype（如 `torch.bfloat16`），严禁误传 `slab_slice.dtype`**（若 `slab_slice` 是 `torch.uint8` 视图，会导致 **100% `fallback_unsupported`**）。
   - `SwapManager.step_end()` 严格按 `cache.clear()` → `codec.mark_step_end()` → 打印 `SWAPCORE_METRICS: {...}` JSON 的顺序执行，确保输出可直接被 `04_parse_ab_results.py` 解析。
   - 在 `feature_args.py` / `swap_manager.py` 中：当 `cpu_compression.enabled=True` 时显式校验并拒绝同时开启有损 `quantizer`（`QuantizerPlan` / `SwapHandle.quantizer`）；若处于 Phase A 验证却遗留了上游默认 `capacity_mb=1024.0` 或 `enable_prefetch=True`，发出强告警或拒止保护。

完成四文件补丁并通过三套既有 UT + 新增压缩单测后，请按第 2 部分模板回传，并把纯净的四文件 `git diff` 归档保存（后续放入 `actCpuOffload/experiments/ascend_qwen3vl_swapcore/patches/`）。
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
- **MindSpeed-MM 分支与导出补丁路径**：分支名 `<例如 feat/swapcore-adacode-compression>`、`git diff` 归档路径 `<例如 experiments/ascend_qwen3vl_swapcore/patches/mindspeed_mm_swapcore_adacode.patch>`
- **已通过的 UT 清单**：`test_swap_core.py` / `test_slab_preallocation.py` / `test_act_stash.py` / 新增单测（贴出实际 `passed/failed` 计数）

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

### 5.2 压缩结果分布与有效压缩比（仅 Treatment）
| 指标项 | 实测值（或 N/A） |
|---|---|
| `compressed` 次数 / 字节占比 | `<...>` |
| `fallback_unsupported` 次数 | `<...>` |
| `fallback_insufficient_saving` 次数 | `<...>` |
| `fallback_error` 次数 & `last_error` | `<...>` |
| 裸 Payload CR vs **有效 CR（含 `allocated_bytes + metadata_bytes` 与回退字节）** | `<...>` |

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
