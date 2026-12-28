# BF16 / FP8 AdaCode 与 PivCo-Huffman 鲲鹏-920 微架构瓶颈分析交接

> **使用说明**：本文件用于在内网鲲鹏-920（aarch64，ARM64-NEON）上，用一键采集脚本 `scripts/profile_kunpeng_microarch.sh` 分析 C++ 实现的 AdaCode 与 PivCo-Huffman（BF16、FP8 E4M3FN、FP8 E5M2）的微架构瓶颈，并据此确定后续优化方向。
> 1. **执行任务**：按第 1 部分的准备步骤构建并自检，再运行第 2 部分的采集命令；
> 2. **分析结果**：按第 3 部分逐项对照脚本输出，判断瓶颈并归纳优化方向；
> 3. **回传结果**：只回传文字，按第 4 部分的回传模板填写，并复制粘贴完整采集打印的 `SUMMARY.txt` 全文。
>
> 本文只涉及合成 `gaussian` 分布上的微架构计数、吞吐、NUMA 绑核对照与反汇编统计，不涉及训练接入、步时或显存/内存测量。鲲鹏结论以实际采集到的数据和机器为准。

---

## 第 1 部分：准备与执行

### 一、目标与分析问题

在鲲鹏-920 上采集 AdaCode 与 PivCo 的微架构数据，回答以下问题：

1. **每字节开销**：各实验组每处理 1 字节原始输入需要多少 cycles 和指令（cycles/byte、instr/byte），IPC 处于什么水平；AdaCode 与 PivCo、BF16 与 FP8、online 与 reuse 之间的差距主要来自指令数多，还是来自每条指令的等待。
2. **缓存**：L1d 与 LLC 的 load 缺失率在哪些实验组偏高，1 MiB 与 8 MiB 之间是否有明显变化。
3. **分支**：分支预测失败率在哪些实验组偏高，是否与数据相关的分支或标量循环有关。
4. **多线程**：4T 相对 1T 的 cycles/byte、IPC、上下文切换与 CPU 迁移如何变化，4T 的扩展是否受线程调度或同步影响。
5. **NUMA 与绑核**：8 MiB 4T 在默认调度与同 NUMA 节点绑核之间的吞吐差异，是否存在跨 NUMA 访存带来的损失。
6. **汇编**：热点函数及其内层循环是否充分使用 NEON 向量指令，内层循环中是否存在栈相对访存（可能的寄存器溢出）。

对比维度以脚本实际支持的范围为准，见第 2 部分「二、脚本采集范围」。

### 二、代码版本

- 分支：`feat/codec-bf16-fp8-pivco`。
- 需要的版本：包含按架构区分的小张量并行阈值（`native/src/detail/parallel_threshold.hpp`，Linux / 鲲鹏-920 默认 `32 KiB`，Apple Silicon 为 `64 KiB`）与一键采集脚本 `scripts/profile_kunpeng_microarch.sh` 的最新提交。拉取后以 `git rev-parse HEAD` 的实际值为准，并原样回传。
- 不要改用 `feat/ascend-mindspeed-mm-swapcore` 或其他分支。

```bash
git fetch origin feat/codec-bf16-fp8-pivco
git checkout feat/codec-bf16-fp8-pivco
git pull --ff-only origin feat/codec-bf16-fp8-pivco
git rev-parse HEAD
git status --porcelain
ls scripts/profile_kunpeng_microarch.sh native/src/detail/parallel_threshold.hpp
```

如果内网不能直接访问 GitHub，用已经包含该脚本的仓库副本，并在回传里写明实际 HEAD。

如果当前版本是 `3bb0371`，且上面的 `git pull --ff-only` 失败，原因是该提交已被修订。确认没有需要保留的本地改动后，执行 `git fetch origin feat/codec-bf16-fp8-pivco`，再执行 `git reset --keep FETCH_HEAD` 切换到修订后的版本。

### 三、口径与输入约定

- 压缩率唯一公式：`压缩率 = (1 - 压后大小 / 压前大小) × 100%`。压后大小是编码器输出的完整字节数，包含 header、码表、块表、payload、padding 和 raw fallback 头。无压缩为 `0.00%`，膨胀记负值。本次分析以吞吐和微架构计数为主；如需引用压缩率，按 `raw_bytes` 与 `comp_bytes` 用上述公式计算，不使用压前/压后倍率。
- 吞吐 = `原始字节 / 中位数耗时`，单位 `MB/s`，按 `10^6` B/s，取 `codec_bench_cli` 输出的 `enc_mb_s` 与 `dec_mb_s`。加速比只用于吞吐或耗时。
- 脚本只使用 `codec_bench_cli` 生成的合成 `gaussian` 分布，不读取真实激活文件。本文的微架构结论只适用于合成 `gaussian`，不要外推为真实激活的结论。
- `online`：每次编码前统计直方图并现场确定编码参数或码表。`reuse`：复用已经算好的编码参数或码表，跳过重新统计和建表。
- 线程：脚本只测 `1` 和 `4`。
- `codec_bench_cli` 的 `--size` 只接受纯字节数（源码用 `std::stoull` 解析）。`--size 8K` 不会报错，但会被解析为 `8` 字节，必须写 `8192` 这样的字节数。脚本内部已按字节数传参。

### 四、环境确认与构建

所有命令都在仓库根目录执行。

**Step 0：确认架构、编译器和工具**

```bash
git rev-parse HEAD
git status --porcelain
uname -m
lscpu
numactl -H
cmake --version
c++ --version
nproc
perf --version
cat /proc/sys/kernel/perf_event_paranoid
```

预期 `uname -m` 为 `aarch64`。如果不是 aarch64，停止并回传，不要改编译选项去模拟 NEON。`perf`、`numactl` 不存在时不必安装，脚本会自动降级（见第 2 部分「三、权限与降级」）。

**Step 1：构建**

```bash
cmake -S native -B native/build-kunpeng -DCMAKE_BUILD_TYPE=Release
cmake --build native/build-kunpeng -j"$(nproc)"
```

- 不要打开 `ACT_CODEC_FORCE_SCALAR`。
- 脚本默认读取 `native/build-kunpeng/codec_bench_cli`。
- 调试符号：脚本不要求额外的调试符号。Release 构建保留符号表，`objdump -d -C` 与 `perf report` 可以按函数名定位；如需在 `perf annotate` 中看到源码行，可改用 `-DCMAKE_BUILD_TYPE=RelWithDebInfo`，但这会改变优化级别，吞吐不能与 Release 结果直接比较，回传时写明构建类型。不要对二进制执行 `strip`。

**Step 2：正确性自检**

```bash
ctest --test-dir native/build-kunpeng --output-on-failure
TEST_FP8_CODECS_BIN=$PWD/native/build-kunpeng/test_fp8_codecs python3 tests/test_fp8_adacode_interop.py
```

互操作脚本默认只查找 `native/build-arm64` 与 `native/build` 下的 `test_fp8_codecs`，鲲鹏构建目录是 `native/build-kunpeng`，因此用 `TEST_FP8_CODECS_BIN` 显式指定。

抽查 ISA 与 roundtrip：

```bash
./native/build-kunpeng/codec_bench_cli \
  --dtype all --algo all --mode all --threads 1,4 \
  --size 1048576 --dist gaussian \
  --warmup 5 --repeats 30 --format csv
```

预期：

- `isa_adacode_simd` 为 `ARM64-NEON`
- `e5m2` 的 `isa_e5m2_pack3` 为 `ARM64-NEON (vqtbl2q_u8/vqtbl1q_u8)`；`bf16` 与 `e4m3` 为 `n/a`
- `isa_pivco_split_merge` 为 `ARM64-NEON`
- `isa_pivco_prims` 为 `neon (histogram=scalar)`
- 全部 `roundtrip_ok=true`

预期 `ctest` 与互操作测试全部通过。如果 ISA 落成 `Scalar`，说明没有编进 NEON，停止并回传编译输出。任何失败都以文字形式回传完整报错输出，不要修改编码器绕过。

### 五、操作红线

1. 不要修改 `native/src/`、`native/include/`、`native/third_party/pivco_huffman/`、`native/bench/codec_bench_cli.cpp` 或 `scripts/profile_kunpeng_microarch.sh`。失败时以文字形式复制粘贴原始报错输出并回传。
2. 不要修改或覆盖 `benchmarks/neon_bf16_fp8_compare/`、`benchmarks/pivco_mt_opt_full_avx2/`、`docs/reports/fp8_adacode_intranet_results.md`、`docs/reports/fp8_adacode_intranet_handoff.md`。
3. 压缩率一律按 `压缩率 = (1 - 压后大小 / 压前大小) × 100%` 报告，不要换算成倍率。
4. 不要把合成 `gaussian` 的微架构结论当作真实激活的结论，也不要把其他平台的结果与鲲鹏结果放进同一张表。
5. 对照表用「实验组」作行，带「配置说明」列，指标横排。
6. 只回传文字内容，不回传文件、附件或压缩包。
7. 回传时写明 PivCo 的核心熵编解码是官方原版纯 PH（vendor 自 `MarcinZukowski/pivco-huffman`，`PIVCO_FSE=OFF`），外围字节拆分与合并、容器、raw fallback 和 `WorkerPool` 是本仓库的适配层。

---

## 第 2 部分：微架构采集

### 一、采集命令

先做快速冒烟，确认脚本能跑通并生成产物：

```bash
bash scripts/profile_kunpeng_microarch.sh --quick
```

`--quick` 设置 `warmup=1`、`repeats=2`，Part A 只跑 1 MiB，并跳过 Part C 的 `perf record`。冒烟结果只用于确认流程，不用于瓶颈判断。

再做完整采集（默认读取 `native/build-kunpeng/codec_bench_cli`，输出到 `benchmarks/kunpeng_microarch_out/`，结束时在终端打印 `SUMMARY.txt`）：

```bash
bash scripts/profile_kunpeng_microarch.sh
```

显式指定目录的等价写法：

```bash
bash scripts/profile_kunpeng_microarch.sh --build-dir native/build-kunpeng --out-dir benchmarks/kunpeng_microarch_out
```

其他参数：

- `--warmup N`（默认 2）、`--repeats N`（默认 8）：覆盖 `codec_bench_cli` 的计时参数。增大 `repeats` 可以降低进程启动、合成数据生成等固定开销在 perf 计数中的占比。
- `--skip-record`：只跳过 Part C 的 `perf record`，Part C 改用静态反汇编。
- `--parse-perf FILE`：解析单个 `perf stat -x,` 输出文件并打印 JSON，用于检查解析是否正常。
- `-h` 或 `--help`：打印用法。
- 同名环境变量 `BUILD_DIR`、`OUT_DIR`、`WARMUP`、`REPEATS` 也可设置这些参数。

`benchmarks/kunpeng_microarch_out/` 是采集产物目录，仅供在鲲鹏上本地查看和复制文字，不回传该目录，也不需要纳入版本管理。

### 二、脚本采集范围

| 实验组 | 配置说明 | 采集内容 | 输出位置 |
|---|---|---|---|
| Part A 计数与计时 | 合成 gaussian；1 MiB 与 8 MiB（`--quick` 只跑 1 MiB）；BF16 / E4M3FN / E5M2 × AdaCode / PivCo × online / reuse × 1T / 4T；完整采集共 48 组 | `perf stat` 计数与 `codec_bench_cli` 吞吐 | `SUMMARY.txt` 的 Part A 段、`part_a_summary.md`、`part_a_summary.csv`、`part_a/` |
| Part B NUMA 绑核 | 合成 gaussian；8 MiB；4T；BF16 / E4M3FN × AdaCode / PivCo × online / reuse；默认调度与一种绑核方式对照 | `codec_bench_cli` 吞吐及绑核相对默认的吞吐比 | `SUMMARY.txt` 的 Part B 段、`part_b_summary.md`、`part_b/` |
| Part C 热点与反汇编 | 合成 gaussian；8 MiB；1T；online；BF16 AdaCode、E4M3FN AdaCode、E4M3FN PivCo | `perf record` / `perf report` 热点、`perf annotate` 或静态反汇编的指令统计 | `SUMMARY.txt` 的 Part C 段、`part_c/` |

说明：

- Part B 不含 E5M2，也不采集 perf 计数。绑核方式优先 `numactl --cpunodebind=0 --membind=0`；`numactl` 不可用时退回 `taskset -c 0-3`；两者都不可用时 Part B 记为跳过。
- Part C 不含 BF16 PivCo、E5M2 和 reuse。`perf record` 可用时，对每个标签取 `perf report` 中占比最高的 2 个符号做 `perf annotate` 并统计；不可用或被跳过时，对预设符号做静态反汇编：BF16 AdaCode 为 `compute_exponent_histogram`，E4M3FN AdaCode 为 `encode_block_fused` 与 `adacode_fp8` 的 `decode_impl`，E4M3FN PivCo 为 `pivco_fp8` 的 `encode_impl` 与 `decode_impl`。
- 脚本不支持 `--input`，因此不能直接对真实激活文件采集。

### 三、权限与降级

脚本启动时自动探测 `perf`、`/proc/sys/kernel/perf_event_paranoid`、`numactl`、`taskset` 和反汇编工具，权限受限时自动降级，不会中途退出：

| 实验组 | 配置说明 | 脚本行为 | 对分析的影响 |
|---|---|---|---|
| perf 完整模式 | `perf stat` 能采集内核态与用户态事件 | `mode=full`，事件不带后缀 | 计数包含内核态开销 |
| perf 用户态模式 | 完整事件不可用，`:u` 事件可用 | `mode=user`，事件带 `:u`；`perf record` 使用 `-e cycles:u` | 计数只含用户态，不含内核态 |
| 无 perf | 没有 `perf`，或事件均不可用 | `mode=none`，只做计时与反汇编 | Part A 的 perf 指标为 `N/A`，Part C 走静态反汇编 |
| 单个事件不可用 | 某个事件探测失败 | 该事件标记 `unavailable`，其余事件照常采集 | 对应列为 `N/A` |
| 无绑核工具 | `numactl` 与 `taskset` 都不可用 | Part B 跳过 | 无法判断 NUMA 影响 |

`context-switches` 与 `cpu-migrations` 是软件事件，始终不带 `:u` 后缀。回传时写明 `SUMMARY.txt` 头部的 `perf: present=... paranoid=... mode=...` 与各事件状态。

### 四、计数口径

- `codec_bench_cli` 没有只编码或只解码的开关。一次调用（单个 dtype / algo / mode / threads）先做 `warmup` 次编码加解码，再做 `repeats` 次编码，再做 `repeats` 次解码。因此 perf 覆盖的编解码调用数为 `2 × (warmup + repeats)`，`bytes_processed = 2 × (warmup + repeats) × raw_bytes`。
- `cycles/byte` 与 `instr/byte` 以 `bytes_processed` 为分母，是**编码与解码合并**后的每字节开销，不能拆成单独的编码或解码开销。编码与解码的差异要结合 `enc MB/s` 与 `dec MB/s` 判断。
- perf 计数覆盖整个进程，包含进程启动、合成数据生成，以及 reuse 模式下的参数准备；`repeats` 越大，这部分固定开销的占比越小。
- `IPC = instructions / cycles`；`L1d miss % = L1-dcache-load-misses / L1-dcache-loads`；`LLC miss % = LLC-load-misses / LLC-loads`；`branch miss % = branch-misses / branches`。
- 4T 的 perf 计数是进程内所有线程的合计。
- `enc MB/s` 与 `dec MB/s` 是 `codec_bench_cli` 自身的中位数吞吐。脚本默认的 `warmup=2`、`repeats=8` 与常规基准的 `--warmup 5 --repeats 30` 不同，微架构采集中的吞吐只用于本次采集内部对照。

---

## 第 3 部分：瓶颈判断与优化方向

以下判断都是**分析建议**：以同一张表内实验组之间的相对比较为依据，不设固定阈值。给出结论时写明比较的是哪两个实验组、哪个指标更高或更低。

### 一、cycles/byte 与 IPC（Part A）

- **采集什么**：`cycles/byte`、`instr/byte`、`IPC`，以及 `enc MB/s`、`dec MB/s`。
- **如何判断**：
  - 同一 dtype、模式、线程数下比较 AdaCode 与 PivCo。若一方 `cycles/byte` 更高，再看是 `instr/byte` 更高（执行的指令更多），还是 `IPC` 更低（指令更多时间在等待，例如访存、分支或依赖）。
  - 同一算法下比较 online 与 reuse。两者 `cycles/byte` 的差距反映直方图统计与建表在合并计数中的占比；reuse 的解码路径与 online 相同，因此差距主要来自编码侧。
  - 比较 1 MiB 与 8 MiB 的同一实验组。若 8 MiB 的 `cycles/byte` 明显更高，结合 LLC miss % 判断是否与缓存容量有关。
  - `IPC` 低且 `L1d miss %`、`LLC miss %` 或 `branch miss %` 同时偏高时，优先按对应小节继续定位。
- **优化方向**：`instr/byte` 偏高的一侧，优先减少每字节的指令数，例如合并遍历、减少中间缓冲的读写、把标量循环改为向量化；`IPC` 偏低的一侧，优先减少访存等待、分支失败或循环内依赖。

### 二、L1d 与 LLC 缓存缺失（Part A）

- **采集什么**：`L1d miss %`、`LLC miss %`。
- **如何判断**：
  - `L1d miss %` 偏高说明数据在 L1d 中的局部性较差，常见于多次遍历输入、拆分后的字节流或中间缓冲。
  - `LLC miss %` 偏高说明较多访问落到 LLC 之外。比较 1 MiB 与 8 MiB：若 8 MiB 的 `LLC miss %` 明显高于 1 MiB，说明工作集超出缓存后受内存访问影响更大。
  - 缓存缺失率偏高且 `IPC` 偏低时，访存更可能是主要瓶颈。
- **优化方向**：减少对同一数据的重复遍历；让拆分、编码、合并尽量在同一块数据仍在缓存时完成；对大输入考虑分块处理，使工作集留在缓存内；检查中间缓冲的大小与访问顺序。

### 三、分支预测失败（Part A）

- **采集什么**：`branch miss %`。
- **如何判断**：
  - 比较 AdaCode 与 PivCo、BF16 与 FP8、online 与 reuse。`branch miss %` 偏高的实验组，结合 Part C 热点函数中的内层循环，看是否存在依赖数据的条件分支（例如异常值处理、变长码判断、逐符号分支）。
  - `branch miss %` 偏高且 `IPC` 偏低时，分支失败更可能是主要瓶颈之一。
- **优化方向**：把数据相关分支改为无分支的选择或查表；把异常值处理移出主循环，单独处理；对可预测的循环结构保持简单。

### 四、1T 与 4T（Part A）

- **采集什么**：同一 dtype、算法、模式、尺寸下 1T 与 4T 的 `enc MB/s`、`dec MB/s`、`cycles/byte`、`IPC`、`ctx-switch`、`cpu-migr`。
- **如何判断**：
  - 用 4T 与 1T 的吞吐比较扩展情况（吞吐加速比只用于吞吐）。
  - 4T 的 `cycles/byte` 是所有线程合计的 cycles 除以字节数。若 4T 的 `cycles/byte` 明显高于 1T，而吞吐提升有限，说明并行带来了额外的 cycles 开销，例如线程唤醒、等待或同步。
  - `ctx-switch` 或 `cpu-migr` 在 4T 明显高于 1T 时，说明线程调度或迁移较多；`cpu-migr` 较多时结合 Part B 判断是否跨 NUMA。
- **优化方向**：减少每次调用的线程唤醒与汇合次数；让分段粒度更均匀，减少线程间等待；必要时固定线程与内存的 NUMA 位置。

### 五、NUMA 与绑核（Part B）

- **采集什么**：8 MiB 4T 下默认调度与绑核方式的 `enc MB/s`、`dec MB/s`，以及绑核相对默认的吞吐比。
- **如何判断**：
  - 绑核后吞吐明显高于默认调度，说明默认调度下存在跨 NUMA 访存或线程迁移的损失。
  - 绑核后吞吐与默认调度接近，说明 NUMA 放置不是主要瓶颈。
  - 绑核后吞吐低于默认调度时，先确认绑核方式（`numactl-node0` 或 `taskset-0-3`）与节点负载，再重复采集。
  - 结合 `environment.txt` 中的 `numactl -H` 输出确认 NUMA 节点与 CPU 的对应关系，并结合 Part A 4T 的 `cpu-migr`。
- **优化方向**：在调用侧把编解码线程与输入、输出缓冲绑定到同一 NUMA 节点；首次分配缓冲的线程与后续使用线程保持在同一节点；必要时按 NUMA 节点划分并行任务。

### 六、汇编中的向量化与寄存器溢出（Part C）

- **采集什么**：`perf report` 热点（可用时），以及 `spill_scan.txt` 中每个符号整体和最多 3 个最大内层循环的统计：`insns`、`neon`、`scalar`、`mem`、`stack([sp]/[x29])`、`(ldp/stp=...)`，循环行另有 `branches`。
- **如何判断**：
  - **向量化**：看内层循环的 `neon` 与 `scalar` 占比。内层循环几乎全是 `scalar` 时，该循环没有向量化，是向量化优化的候选；`neon` 占比较高时，重点转向访存与依赖。
  - **寄存器溢出**：看内层循环中的 `stack([sp]/[x29])`。内层循环里出现栈相对访存，可能是寄存器溢出，也可能是有意放在栈上的数据；函数入口和出口的保存与恢复也会产生栈相对的 `ldp/stp`，因此以**内层循环**内的计数为准。脚本注明：直方图放在栈上的计数表属于有意的栈访问，不一定是寄存器溢出。需要确认时，在鲲鹏上本地打开 `part_c/` 下对应的 `annotate` 或 `disasm` 文件，查看这些栈访问是否位于循环体内、是否在反复读写同一变量；如有必要，只复制粘贴相关的少量汇编指令。
  - **访存密度**：内层循环的 `mem` 相对 `insns` 偏高时，说明循环以访存为主，结合 Part A 的缓存缺失率判断。
- **优化方向**：对标量内层循环做 NEON 向量化；对内层循环中的溢出，减少同时活跃的变量、拆分过大的循环体或调整内联，降低寄存器压力；对访存密集的循环，减少重复加载与存储。

### 七、从瓶颈到优化方向的归纳

回传时按实验组归纳，每个结论写明依据的指标和对照的实验组：

| 实验组 | 配置说明 | 主要依据 | 可能的瓶颈 | 优化方向 |
|---|---|---|---|---|
| 指令数偏多 | Part A，同一对照下 cycles/byte 与 instr/byte 同时偏高 | cycles/byte、instr/byte | 每字节执行指令多 | 合并遍历、减少中间缓冲读写、向量化 |
| 等待偏多 | Part A，cycles/byte 偏高而 IPC 偏低 | IPC 及缓存、分支指标 | 访存、分支或依赖导致等待 | 按缓存、分支小节继续定位 |
| 缓存局部性差 | Part A，L1d 或 LLC miss % 偏高 | L1d miss %、LLC miss %，1 MiB 与 8 MiB 对比 | 重复遍历或工作集超出缓存 | 减少重复遍历、分块、调整缓冲布局 |
| 分支失败偏多 | Part A，branch miss % 偏高 | branch miss %，Part C 内层循环 branches | 数据相关分支 | 无分支选择、异常值移出主循环 |
| 并行开销偏大 | Part A，4T 相对 1T 吞吐提升有限且 cycles/byte 上升 | 4T/1T 吞吐、cycles/byte、ctx-switch、cpu-migr | 唤醒、同步、迁移 | 减少唤醒与汇合、均衡分段 |
| NUMA 放置不佳 | Part B，绑核后吞吐明显高于默认 | 绑核/默认吞吐比、cpu-migr | 跨 NUMA 访存 | 线程与缓冲绑定同一 NUMA 节点 |
| 标量内层循环 | Part C，内层循环 neon 占比低 | neon、scalar | 未向量化 | NEON 向量化 |
| 内层循环栈访问 | Part C，内层循环 stack 计数偏高 | stack([sp]/[x29])，核对反汇编 | 可能的寄存器溢出 | 降低寄存器压力、拆分循环体 |

### 八、可选：小张量并行阈值确认

鲲鹏-920 默认并行阈值为 `32 KiB`：输入 `< 32 KiB` 走单线程，`>= 32 KiB` 才并行；该默认值对应用户实测的 4T 交叉点 16–32 KiB。Apple Silicon 为 `64 KiB`。如需再次确认，可用以下命令覆盖边界尺寸 `8 KiB / 16 KiB / 32 KiB / 64 KiB`，`--size` 必须写字节数：

```bash
for size in 8192 16384 32768 65536; do
  ./native/build-kunpeng/codec_bench_cli \
    --dtype all --algo all --mode all --threads 1,4 \
    --size "$size" --dist gaussian \
    --warmup 5 --repeats 30 --format csv
done
```

此项为可选项，不影响微架构采集主线。

---

## 第 4 部分：回传模板

只回传文字，不回传文件、附件或压缩包。完整采集结束后，在仓库根目录执行下面的命令，将打印出的全部文字复制到下方模板：

```bash
cat benchmarks/kunpeng_microarch_out/SUMMARY.txt
echo "--- NUMA ---"
if command -v numactl >/dev/null 2>&1; then
  numactl -H
else
  echo "numactl: N/A"
fi
```

`SUMMARY.txt` 已包含 Part A 的全部指标、Part B 的 NUMA 对照和 Part C 的热点与反汇编统计，因此不需要重复粘贴 `part_a_summary.md`、`part_a_summary.csv`、`part_b_summary.md` 或 `part_c/spill_scan.txt`。请使用完整采集的结果，不要使用 `--quick` 的结果。文字过长时，按行分成多段并标明顺序，不要删减数据。

请逐项填写；未执行或无法获取的项填 `N/A`，不要删减栏目。

````markdown
# 鲲鹏-920 AdaCode 与 PivCo 微架构瓶颈分析回传

## 1. 状态
- 当前状态：SUCCESS | BLOCKED | FAILED | PARTIAL
- 执行时间与节点：<YYYY-MM-DD HH:MM> / <hostname>

## 2. 代码与环境
- 分支：<...>
- git HEAD：<git rev-parse HEAD>
- git status --porcelain 输出：<原文>
- uname -m：<...>
- CPU 型号、核数、内存：<...>
- NUMA 节点数：<...>
- cmake / 编译器版本：<...>
- 构建目录与构建命令（含构建类型）：<...>

## 3. 正确性自检
- ctest：PASS | FAIL，<通过数/总数>
- tests/test_fp8_adacode_interop.py：PASS | FAIL
- ISA：isa_adacode_simd=<...>；isa_e5m2_pack3=<...>；isa_pivco_split_merge=<...>；isa_pivco_prims=<...>
- roundtrip：PASS | FAIL

## 4. 实际执行的采集命令
```bash
# <原样粘贴实际执行的命令>
```

## 5. 采集状态
- perf：present=<...>；paranoid=<...>；mode=<full | user | none>
- perf 事件状态：<SUMMARY.txt 头部 events 原文>
- numactl / taskset 是否可用，Part B 绑核方式：<numactl-node0 | taskset-0-3 | 跳过>
- Part C 方式：perf record + annotate | 静态反汇编

## 6. 采集结果
```text
<粘贴上面命令打印的全部文字：完整采集的 SUMMARY.txt（含起止分隔行）及 NUMA 信息>
```

## 7. 瓶颈判断与优化方向
- 按第 3 部分逐项填写，每条结论写明依据的指标和对照的实验组。

| 实验组 | 配置说明 | 主要依据 | 观察到的现象 | 判断的瓶颈 | 建议的优化方向 |
|---|---|---|---|---|---|
| <dtype> <algo> <size> <mode> <threads> | 鲲鹏-920 ARM64-NEON，合成 gaussian，<...> | <指标> | <相对比较结果> | <...> | <...> |

- cycles/byte 与 IPC：<...>
- L1d / LLC 缓存缺失：<...>
- 分支预测失败：<...>
- 1T 与 4T：<...>
- NUMA 与绑核：<...>
- 向量化与寄存器溢出：<...>

## 8. 可选：小张量并行阈值确认
- 是否执行：是 | 否
- 结果：<复制粘贴终端输出的 CSV 文字>

## 9. 异常与问题
- <没有则填 无；有异常时复制粘贴相关报错文字，包括 run.log 中的相关内容>
````
