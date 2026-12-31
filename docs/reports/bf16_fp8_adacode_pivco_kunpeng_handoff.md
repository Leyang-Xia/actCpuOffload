# BF16 / FP8 AdaCode、PivCo-Huffman 与 FSE 鲲鹏-920 单核纯编解码选型与微架构分析交接

> **目标环境硬约束自检（每次使用前先确认）**
> - 目标机器：内网鲲鹏-920（aarch64，ARM64-NEON，4 socket × 48 = 192 核，8 NUMA 节点）。
> - **内网鲲鹏仅支持纯文本回传，严禁回传文件、附件或压缩包。** 回传内容只能是复制粘贴的文字：按第 4 部分回传模板整理的精简结果（状态、正确性自检、一张 8 MiB 1T 核心结果表（含 AdaCode / PivCo / FSE 三方与压缩率）、PivCo 与 FSE 编码 Top-5 热点占比、Part D 的 6 组 online decode Top-5 self% 及第 1 热点要点、本轮重点观察项数值与异常），不粘贴 `SUMMARY.txt` 全文。
> - 采集产物目录 `benchmarks/kunpeng_microarch_out/` 只在鲲鹏本地生成和查看，不要求带回。

> **使用说明**：本文件用于在鲲鹏-920 上，用一键采集脚本 `scripts/profile_kunpeng_microarch.sh` 分析 C++ 实现的 AdaCode、PivCo-Huffman 与独立标准 FSE（BF16、FP8 E4M3FN，可选 FP8 E5M2）在**单核（1T）**下的**纯编码 / 纯解码**吞吐、压缩率与微架构瓶颈，完成 AdaCode / PivCo / FSE 三方选型对照，并据此确定后续优化方向。
> 1. **执行任务**：按第 1 部分构建并自检，再运行第 2 部分的采集命令；
> 2. **分析结果**：按第 3 部分逐项对照脚本输出，判断瓶颈并归纳优化方向；
> 3. **回传结果**：只回传文字，按第 4 部分的精简回传模板填写，整份回传控制在约 150–180 行以内，只给结论和数据。
>
> 本文只涉及 1T 纯编解码分相的微架构计数、吞吐与热点汇编统计，不涉及训练接入、步时或显存/内存测量。鲲鹏结论以实际采集到的数据和机器为准。

---

## 第 1 部分：准备与执行

### 一、目标与分析问题

**本次聚焦：单核（1T）纯编解码分相 + 离线输入。**

- 脚本默认只跑 1T，并对每个实验组分别以 `--phase encode` 与 `--phase decode` 调用 `codec_bench_cli`，编码与解码的 perf 计数相互独立，不再是编解码合并计数。
- 所有 perf 进程都通过 `codec_bench_cli --input` 读取**事先准备好的离线输入文件**，并带 `--no-verify`。输入文件在任何 perf 运行之前一次性准备并缓存到输出目录的 `inputs/` 下，perf 进程内不再在线生成随机数（不运行 `mt19937` / `log`），也不执行 roundtrip 比对。
- BF16 AdaCode 的 1T / 小张量路径已修复误建线程池的问题：`encode_parallel` / `decode_parallel` 先判断串行回退，再获取进程级 `WorkerPool`，因此 1T 调用不会拉起按 `hardware_concurrency()` 创建的常驻线程（鲲鹏上为 191 个）。

**两类输入，数据域严格分开：**

| 实验组 | 配置说明 | 输入来源 | 数据域 |
|---|---|---|---|
| FP8 E4M3 | `--fp8-input "$FP8_ROOT"/act_dump_fp8/act_dump_fp8/tensor`，例如鲲鹏服务器上已有的真实 `act_dump_fp8` 目录 | 传入的真实 FP8 E4M3 激活数据，脚本在 perf 前一次性拼接 / 截断并缓存 | 真实激活数据 |
| FP8 E4M3（回退） | 未传 `--fp8-input` | 脚本在 perf 前离线生成的固定种子 E4M3 `gaussian` 文件，`SUMMARY.txt` 中标记 `smoke/fallback, not real activations` | 离线合成数据，只用于冒烟 |
| BF16 | `--bf16-input <BF16 文件>`；未传时由脚本在 perf 前一次性离线生成并缓存固定种子 BF16 `gaussian` 文件 | 离线 BF16 二进制文件 | 离线合成数据（除非显式传入真实 BF16 文件） |
| FP8 E5M2（可选） | `--include-e5m2` | 脚本离线生成的固定种子 E5M2 `gaussian` 文件 | 离线合成数据 |

真实 FP8 E4M3 激活与离线合成的 BF16 输入属于不同数据域，分析时分别下结论，不把两者的差异直接归因于 dtype。

**需要回答的分析问题：**

1. **encode vs decode**：同一 dtype、算法、模式下，纯编码与纯解码的 cycles/byte、instr/byte、IPC 各是多少，差距来自指令数还是等待。
2. **online vs reuse**：同一算法、dtype、phase 下，online 与 reuse 的编码 cycles/byte 差值，用于隔离直方图统计与建表的开销。
3. **AdaCode vs PivCo**：同一 dtype、模式、phase 下两者的每字节开销与缓存、分支指标差异。
4. **缓存与分支**：L1d 与 LLC 的 load 缺失率、分支预测失败率在哪些实验组偏高，1 MiB 与 8 MiB 之间是否有明显变化。
5. **热点汇编**：Part C 按采样占比排序的逐行热点落在哪些指令和循环，是否充分使用 NEON，是否存在栈相对访存（可能的寄存器溢出）。
6. **重点：PivCo 编码（BF16 与 FP8）**。PivCo-Huffman 压缩率高、解码也快，后续重点从微架构上优化 PivCo 的编码。需要分别看清 PivCo 编码开销落在哪一段：
   - 直方图统计：运行时 ISA 输出中 `isa_pivco_prims` 标注 `histogram=scalar`；用 PivCo encode 的 online 与 reuse 差值隔离直方图统计与建表开销；
   - 字节拆分与外围适配层：`native/src/pivco_bf16.cpp` / `native/src/pivco_fp8.cpp` 中的 `encode_impl`、`split_bf16_range` / `split_e4m3_range` / `split_e5m2_range` 等；
   - 核心 NEON 编码函数：`slot_enc_init_neon`、`part_full_neon`、`merge_vec_vec_neon`（位于 `native/third_party/pivco_huffman/src/prims/`，已核对二进制中存在这三个独立符号）。

7. **三方选型：AdaCode / PivCo / FSE**：同一数据域、1T、8 MiB 下，FSE 相对 PivCo 与 AdaCode 的压缩率差（百分点）以及 encode / decode 吞吐比各是多少；重点看真实 FP8 E4M3 激活（tensor / token）上 FSE 相对 PivCo 的压缩率增量与编解码吞吐差距，离线 BF16 单独对照。FSE 编码热点落在哪些符号。

对比维度以脚本实际支持的范围为准，见第 2 部分「三、脚本采集范围」。

### 二、代码版本

- 分支：`feat/codec-selection-bench`（选型基线分支，自 `7d49c1b` 分出）。
- 需要的版本：`feat/codec-selection-bench` 上包含下述独立标准 FSE 接入的版本。该分支保留 1T 纯编解码分相采集（`codec_bench_cli` 支持 `--phase`、`--no-verify`、`--input`，`scripts/profile_kunpeng_microarch.sh` 支持 `--fp8-input` / `--bf16-input`）、BF16 AdaCode 1T 路径不误建线程池修复，以及 `00fd45e` 的 P0-1、P0-2 优化。拉取后以 `git rev-parse HEAD` 的实际值为准，并原样回传。
- 不要改用其他分支。

**本轮新增：独立标准 FSE 选型基线**

- `native/third_party/fse/`：vendor 自 `Cyan4973/FiniteStateEntropy` v0.9.0，上游文件原样保留；编译时通过 `-include fse_symbols.h` 给全部 37 个导出全局符号加 `act_` 前缀，独立静态库 `act_fse_vendor`。
- `native/src/fse_codecs.cpp`、`native/include/act_codec/fse_codec.hpp`、`native/src/detail/fse_preprocess.hpp`：FSE 编解码适配层，与 `pivco_bf16.cpp` / `pivco_fp8.cpp` 相互独立，零耦合 `pivco_huffman`。
- `codec_bench_cli` 新增 `--algo fse`，以及仅对 `--algo fse` 生效的 `--fse-table-log <5..12>` 与 `--fse-external-prior`（仅 `--mode reuse`）。默认 `tableLog`：E4M3=9、E5M2=9、BF16=10。采集脚本不传这两个 FSE 选项，因此使用默认 `tableLog`，reuse 模式的压缩流仍内联 NCount 描述符。
- `scripts/profile_kunpeng_microarch.sh` 新增 `--include-fse`，在 Part A 与 Part C 中追加 FSE 实验组。
- 用途：AdaCode / PivCo / FSE 三方公平选型，重点观察真实 FP8 E4M3 激活上 FSE 相对 PivCo 的压缩率增量及编解码吞吐差距。

**分支中已包含的 `00fd45e` 优化（相对 `0dc1efe`）：**

- **P0-1（E4M3 拆分 64B 展开 + `init_neon` 按 `sym_to_rank` 元数据免扫块）**：
  - `native/src/detail/fp8_bitops.hpp`：`split_e4m3_range` 在 NEON 路径下改为每轮处理 64B，payload 用 `bsl` 提取，再用 `uzp1` / `uzp2` 与 `sli` 打包；输入和输出指针带 `__restrict` 约束（GCC / Clang 下为 `__restrict__`），要求互不重叠。剩余数据依次处理 32B、16B 的 NEON 尾部和标量尾部。`native/src/pivco_fp8.cpp` 与 `native/src/adacode_fp8.cpp` 共用此拆分（PivCo 由 `encode_impl` 中的 `encode_range` lambda 调用；AdaCode 的 NEON 主路径只在块尾剩余数据上调用）。
  - `native/third_party/pivco_huffman/src/prims/neon.h`：`slot_enc_init_neon` 调用的 `init_neon` 去掉每块入口对最大符号 `max_sym` 的扫描。`n >= 16` 时改为检查码表 `sym_to_rank`（函数内参数名 `s2r`）：
    - `sym_to_rank[32..255]` 有非零值：走原 4 轮路径；
    - `sym_to_rank[32..255]` 全为 0，且 `sym_to_rank[16..31]` 有非零值：每 16 个符号用一次 `vqtbl2q_u8`；
    - 两个区间全为 0：每 16 个符号用一次 `vqtbl1q_u8`。
  - `vqtbl2` 与 4 轮路径分别改用 `vld1q_u8_x2` 和 `vld1q_u8_x4` 加载查表，此前 GCC 12 反汇编确认为 0 spill（鲲鹏上以实际编译器构建的汇编为准）；`n < 16` 的块直接走标量映射。各路径输出均为 `sym_to_rank[sym[i]]`，P0-1 的 E4M3 拆分结果与编码输出相对 `0dc1efe` 逐字节不变。
- **P0-2（BF16 12 桶窄窗 NEON 直方图 + 越界标量回退）**：`native/src/pivco_bf16.cpp` 中，`compute_exponent_histogram` 在小端 NEON 平台上新增 12 桶窄窗快路径：
  - `n >= 8192` 个 BF16 元素时，先从输入中分散采样 1024 个元素，选出覆盖最多的连续 12 个指数值作为窗口；每 16 个元素用 `cmeq` + `sub` 累计窗口内计数，窗口外元素先压缩收集，再由标量逐个补记。
  - `n < 8192` 或采样越界率超过 5% 时，整体回退到原来的标量直方图（`n >= 8192` 为 8 路 `uint32_t`）；快路径处理中若某个分块越界率超过 25% 且仍有后续完整向量，剩余部分转为标量处理。直方图结果与原标量实现一致。这些阈值为待鲲鹏验证的默认值，是否走快路径取决于实际输入。
  - 完整保留 `prior_covers_slice` 的 ARMv8.2 NEON 256-bit 位图路径，用于 reuse 编码前检查任意非连续指数集合的 prior 覆盖情况。`codec_bench_cli` 的 `isa_pivco_prims` 仍固定显示 `neon (histogram=scalar)`，不能据此判断 BF16 直方图是否走了 NEON 快路径。
- **鲲鹏侧在 `git pull` 后必须完整重编**：本轮新增了 FSE 源文件、`native/cmake/fse.cmake` 与 `native/CMakeLists.txt` 改动，须按「四、环境确认与构建」Step 1 重新执行 `cmake -S native -B native/build-kunpeng` 并加 `--clean-first` 完整重编 `native/build-kunpeng`，再运行 Step 2 的 `ctest`，确认 4/4 全部通过后才执行 profiling 脚本。

```bash
git fetch origin feat/codec-selection-bench
git checkout feat/codec-selection-bench
git pull --ff-only origin feat/codec-selection-bench
git rev-parse HEAD
git status --porcelain
ls scripts/profile_kunpeng_microarch.sh
./native/build-kunpeng/codec_bench_cli --help 2>/dev/null | grep -- '--phase' || echo "rebuild needed"
./native/build-kunpeng/codec_bench_cli --help 2>/dev/null | grep -- 'fse' || echo "rebuild needed (FSE)"
```

如果内网不能直接访问 GitHub，用已经包含上述改动的仓库副本，并在回传里写明实际 HEAD。脚本启动时会检查 `codec_bench_cli --help` 是否包含 `--phase`；加 `--include-fse` 时还会检查其是否包含 `fse`。任一检查不通过都会报错退出，此时需要按 Step 1 重新配置并构建。

### 三、口径与输入约定

- 压缩率唯一公式：`压缩率 = (1 - 压后大小 / 压前大小) × 100%`。压后大小是编码器输出的完整字节数，包含 header、码表、块表、payload、padding 和 raw fallback 头。无压缩为 `0.00%`，膨胀记负值。本次选型以压缩率、吞吐和微架构计数为主。`part_a_summary.md` 不输出压缩率；压缩率取 Part A 各次调用的 `codec_bench_cli` CSV 输出（`<out-dir>/part_a/<tag>.cli.csv`）中的 `compression_ratio_pct`，该列由 `raw_bytes` 与 `comp_bytes` 按上述公式计算，不使用压前/压后倍率。
- 吞吐 = `原始字节 / 中位数耗时`，单位 `MB/s`，按 `10^6` B/s，取 `codec_bench_cli` 输出的 `enc_mb_s` 与 `dec_mb_s`。加速比只用于吞吐或耗时。
- `online`：每次编码前统计直方图并现场确定编码参数或码表。`reuse`：复用已经算好的编码参数或码表，跳过重新统计和建表。
- 线程：脚本默认只测 `1`；加 `--include-4t` 时同时测 `4`。
- `codec_bench_cli` 的 `--input` 只接受单个原始二进制文件，且要求同时指定单个 `--dtype`；`--size` 只接受纯字节数（源码用 `std::stoull` 解析），`--size 8K` 不会报错但会被解析为 `8` 字节。显式给出 `--size` 且文件更大时，只取文件前 `--size` 字节；文件小于 `--size` 时使用整个文件。脚本内部负责把目录输入整理成单个缓存文件，并按字节数传参。
- `--phase encode`：只计时编码。`--phase decode`：先在计时循环外编码一次以得到压缩流，再只计时解码。`--phase both`（CLI 默认）：编码与解码都计时。
- `--no-verify`：跳过解码结果与原始输入的逐字节比对，解码是否成功仍会检查。因此脚本输出中 `roundtrip=true` 只表示解码返回成功，不代表已做逐字节比对；正确性以 Step 2 的自检为准。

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
# 将 FP8_ROOT 换成服务器上 act_dump_fp8 所在的实际目录
FP8_ROOT="<内网数据根目录>"
ls -d "$FP8_ROOT"/act_dump_fp8
```

预期 `uname -m` 为 `aarch64`。如果不是 aarch64，停止并回传，不要改编译选项去模拟 NEON。`perf`、`numactl` 不存在时不必安装，脚本会自动降级（见第 2 部分「四、权限与降级」）。最后一行用于确认真实 FP8 E4M3 激活目录的实际路径，路径以服务器实际为准。

**Step 1：构建**

```bash
cmake -S native -B native/build-kunpeng -DCMAKE_BUILD_TYPE=Release
cmake --build native/build-kunpeng --clean-first -j"$(nproc)"
```

- 本轮新增了 FSE 源文件与构建规则。拉取本轮代码后，即使 `native/build-kunpeng` 已存在，也要先重新执行 `cmake -S native -B native/build-kunpeng -DCMAKE_BUILD_TYPE=Release` 以纳入新增源文件，再按上面的命令用 `--clean-first` 先清理再完整重编，确保 FSE 与既有优化都编入。完整重编后先执行 Step 2 的 `ctest`，确认全部通过再运行 `scripts/profile_kunpeng_microarch.sh`。
- 不要打开 `ACT_CODEC_FORCE_SCALAR`。
- 脚本默认读取 `native/build-kunpeng/codec_bench_cli`。
- 调试符号：脚本不要求额外的调试符号。Release 构建保留符号表，`objdump -d -C` 与 `perf report` 可以按函数名定位；如需在 `perf annotate` 中看到源码行，可改用 `-DCMAKE_BUILD_TYPE=RelWithDebInfo`，但这会改变优化级别，吞吐不能与 Release 结果直接比较，回传时写明构建类型。不要对二进制执行 `strip`。

**Step 2：正确性自检**

```bash
ctest --test-dir native/build-kunpeng --output-on-failure
TEST_FP8_CODECS_BIN=$PWD/native/build-kunpeng/test_fp8_codecs python3 tests/test_fp8_adacode_interop.py
```

预期 `ctest` 为 4/4 通过，测试目标为 `test_adacode`、`test_pivco_bf16`、`test_fp8_codecs` 与新增的 `test_fse_codecs`。

互操作脚本默认只查找 `native/build-arm64` 与 `native/build` 下的 `test_fp8_codecs`，鲲鹏构建目录是 `native/build-kunpeng`，因此用 `TEST_FP8_CODECS_BIN` 显式指定。

抽查 ISA 与 roundtrip，并对 1T 的 encode / decode 分相做冒烟（不带 `--no-verify`，确认分相路径的 roundtrip）。`codec_bench_cli` 支持 `--algo adacode,pivco,fse`；默认 `--algo all` 仍只跑 `adacode,pivco`，因此下面第一条命令不会输出 FSE 行，FSE 由第二条循环中的 `--algo fse` 覆盖：

```bash
./native/build-kunpeng/codec_bench_cli \
  --dtype all --algo all --mode all --threads 1 \
  --size 1048576 --dist gaussian \
  --warmup 5 --repeats 30 --format csv

for dt in bf16 e4m3; do
  for algo in adacode pivco fse; do
    for phase in encode decode; do
      ./native/build-kunpeng/codec_bench_cli \
        --dtype "$dt" --algo "$algo" --mode online --threads 1 \
        --size 1048576 --dist gaussian --phase "$phase" \
        --warmup 2 --repeats 5 --format csv
    done
  done
done
```

预期：

- `isa_adacode_simd` 为 `ARM64-NEON`
- `e5m2` 的 `isa_e5m2_pack3` 为 `ARM64-NEON (vqtbl2q_u8/vqtbl1q_u8)`；`bf16` 与 `e4m3` 为 `n/a`
- `isa_pivco_split_merge` 为 `ARM64-NEON`
- `isa_pivco_prims` 为 `neon (histogram=scalar)`
- 全部 `roundtrip_ok=true`

预期 `ctest`（4/4）与互操作测试全部通过；`ctest` 未全部通过时不要运行 profiling 脚本。如果 ISA 落成 `Scalar`，说明没有编进 NEON，停止并回传编译输出。任何失败都以文字形式回传完整报错输出，不要修改编码器绕过。

### 五、操作红线

1. 不要修改 `native/src/`、`native/include/`、`native/third_party/pivco_huffman/`、`native/third_party/fse/`、`native/bench/codec_bench_cli.cpp` 或 `scripts/profile_kunpeng_microarch.sh`。失败时以文字形式复制粘贴原始报错输出并回传。
2. 不要修改或覆盖 `benchmarks/neon_bf16_fp8_compare/`、`benchmarks/pivco_mt_opt_full_avx2/`、`docs/reports/fp8_adacode_intranet_results.md`、`docs/reports/fp8_adacode_intranet_handoff.md`。
3. 压缩率一律按 `压缩率 = (1 - 压后大小 / 压前大小) × 100%` 报告，不要换算成倍率。
4. 不要把离线合成输入的微架构结论当作真实激活的结论；真实 FP8 E4M3 激活与离线合成 BF16 分开下结论；不要把其他平台的结果与鲲鹏结果放进同一张表。
5. 对照表用「实验组」作行，带「配置说明」列，指标横排。
6. 只回传文字内容，不回传文件、附件或压缩包。
7. 分析时注意 PivCo 的核心熵编解码是纯 PH（vendor 自 `MarcinZukowski/pivco-huffman`，`PIVCO_FSE=OFF`，含 `neon.h` 中 `slot_enc_init_neon` 的特化），外围字节拆分与合并、容器、raw fallback 和 `WorkerPool` 是本仓库的适配层。

---

## 第 2 部分：微架构采集

### 一、采集命令

先做快速冒烟，确认脚本能跑通并生成产物：

```bash
numactl --cpunodebind=0 --membind=0 bash scripts/profile_kunpeng_microarch.sh --quick --include-fse
```

`--quick` 设置 `warmup=1`、`repeats=5`，Part A 只跑 1 MiB，并跳过 Part C 的 `perf record`（Part C 改走静态反汇编）。冒烟结果只用于确认流程，不用于瓶颈判断。

再做完整采集。推荐传入真实 FP8 E4M3 激活目录（把 `FP8_ROOT` 换成服务器上的实际路径；`tensor` 与 `token` 是不同数据域，建议分别采集，用 `--out-dir` 分开输出）：

```bash
FP8_ROOT="<内网数据根目录>"
numactl --cpunodebind=0 --membind=0 bash scripts/profile_kunpeng_microarch.sh \
  --build-dir native/build-kunpeng \
  --fp8-input "$FP8_ROOT"/act_dump_fp8/act_dump_fp8/tensor \
  --include-fse \
  --out-dir benchmarks/kunpeng_microarch_out_tensor

numactl --cpunodebind=0 --membind=0 bash scripts/profile_kunpeng_microarch.sh \
  --build-dir native/build-kunpeng \
  --fp8-input "$FP8_ROOT"/act_dump_fp8/act_dump_fp8/token \
  --include-fse \
  --out-dir benchmarks/kunpeng_microarch_out_token
```

如果已有离线 BF16 二进制文件，可同时传入：

```bash
FP8_ROOT="<内网数据根目录>"
BF16_FILE="<离线 BF16 文件路径>"
numactl --cpunodebind=0 --membind=0 bash scripts/profile_kunpeng_microarch.sh \
  --build-dir native/build-kunpeng \
  --fp8-input "$FP8_ROOT"/act_dump_fp8/act_dump_fp8/tensor \
  --bf16-input "$BF16_FILE" \
  --include-fse
```

`--include-fse` 让 Part A 追加 BF16 / E4M3 × FSE × online / reuse × encode / decode，并让 Part C 追加 8 个 FSE 标签；不加时脚本行为与上一轮相同，只跑 AdaCode / PivCo。三方选型必须加 `--include-fse`。

如需一并观察 E5M2，在上述完整采集命令末尾加 `--include-e5m2`，Part A 会追加 E5M2 的 AdaCode / PivCo online / reuse 吞吐；同时加 `--include-fse` 时也追加 E5M2 FSE。

不传 `--fp8-input` 时脚本会离线生成 E4M3 合成输入，只适合冒烟，不作为真实激活结论。脚本结束时在终端打印 `SUMMARY.txt`。

采集命令统一在脚本前加 `numactl --cpunodebind=0 --membind=0`。脚本没有单独的 node0 绑定参数：`--include-numa` 只打开 Part B 的 4T 绑核对照，不能代替这次 1T 采集的 node0 绑定。外层已经绑定 node0 时，Part B 的默认调度一侧也会继承该绑定，因此不要用这次外层绑定下的 Part B 判断未绑定与绑定的差异。

可选扩展参数（不影响 1T 主线）：

```bash
FP8_ROOT="<内网数据根目录>"
numactl --cpunodebind=0 --membind=0 bash scripts/profile_kunpeng_microarch.sh --fp8-input "$FP8_ROOT"/act_dump_fp8/act_dump_fp8/tensor --include-fse --include-e5m2
numactl --cpunodebind=0 --membind=0 bash scripts/profile_kunpeng_microarch.sh --fp8-input "$FP8_ROOT"/act_dump_fp8/act_dump_fp8/tensor --include-fse --include-4t
numactl --cpunodebind=0 --membind=0 bash scripts/profile_kunpeng_microarch.sh --fp8-input "$FP8_ROOT"/act_dump_fp8/act_dump_fp8/tensor --include-fse --include-numa
```

**Decoder 热点补采（Part D）**

只补采 decode 热点时，在仓库根目录执行下面这一条命令（先把 `FP8_ROOT` 换成服务器上的实际路径）。它只运行 Part D，跳过 Part A / B / C，不需要重跑完整采集：

```bash
FP8_ROOT="<内网数据根目录>"; numactl --cpunodebind=0 --membind=0 bash scripts/profile_kunpeng_microarch.sh --decode-only --build-dir native/build-kunpeng --fp8-input "$FP8_ROOT"/act_dump_fp8/act_dump_fp8/tensor --fp8-input "$FP8_ROOT"/act_dump_fp8/act_dump_fp8/token --out-dir benchmarks/kunpeng_microarch_out_decode
```

需要全量联跑时，在原有 tensor、token 两次完整采集命令中各加 `--include-decode`。下面保留 `--include-fse` 的三方对比，并在每次采集末尾追加 Part D：

```bash
FP8_ROOT="<内网数据根目录>"
numactl --cpunodebind=0 --membind=0 bash scripts/profile_kunpeng_microarch.sh \
  --build-dir native/build-kunpeng \
  --fp8-input "$FP8_ROOT"/act_dump_fp8/act_dump_fp8/tensor \
  --include-fse \
  --include-decode \
  --out-dir benchmarks/kunpeng_microarch_out_tensor

numactl --cpunodebind=0 --membind=0 bash scripts/profile_kunpeng_microarch.sh \
  --build-dir native/build-kunpeng \
  --fp8-input "$FP8_ROOT"/act_dump_fp8/act_dump_fp8/token \
  --include-fse \
  --include-decode \
  --out-dir benchmarks/kunpeng_microarch_out_token
```

- 上面的单独补采命令一次覆盖 AdaCode / PivCo × BF16 / E4M3 per-tensor / E4M3 per-token 共 6 组 online decode。分开联跑时，每次只包含 BF16 和该次传入的一个 FP8 数据域，共 4 组；合并两次的结果得到 6 组，BF16 取 tensor 次采集。
- 只有 `--decode-only` 或 `--include-decode` 支持重复传入 `--fp8-input`；不带这两个选项时传入多个会报错退出。传入多个时，脚本按每个路径判断名称：路径含 `tensor` 记为 `E4M3_per_tensor`，否则含 `token` 记为 `E4M3_per_token`（不区分大小写），两者都不含则记为 `E4M3_input<序号>`。
- 也可以只传一个同时含 `tensor/` 与 `token/` 子目录的父目录，配合 `--decode-only` 使用，例如 `--decode-only --fp8-input "$FP8_ROOT"/act_dump_fp8/act_dump_fp8`，Part D 会按相对路径拆成两个数据域。**全量联跑不要传父目录**：父目录在 Part A / C 中会把 tensor 与 token 拼成同一个输入。全量联跑若重复传入多个 `--fp8-input`，Part A / C 只使用最后一个；因此全量联跑推荐上面分开的两条命令。
- `--bin FILE` 可直接指定可执行的 `codec_bench_cli`，优先于 `--build-dir`；例如把 `--build-dir native/build-kunpeng` 换成 `--bin native/build-kunpeng/codec_bench_cli`。
- 上一轮使用了离线 BF16 文件时，补采命令末尾加 `--bf16-input "$BF16_FILE"`，保持输入一致。正式补采不加 `--quick` 或 `--skip-record`：`--quick` 会把 Part D 改为 1 MiB，且两者都会让 Part D 跳过 `perf record`，降级为没有采样占比的静态反汇编。
- Part D 只采集 AdaCode / PivCo 的 1T online decode；`--include-fse`、`--include-e5m2`、`--include-4t` 不会扩展 Part D。单独补采只需 `--decode-only`，不必同时加 `--include-decode`。

参数一览：

| 实验组 | 配置说明 | 默认值 | 作用 |
|---|---|---|---|
| `--build-dir DIR` | 构建目录，也可用环境变量 `BUILD_DIR` | `native/build-kunpeng` | 查找 `codec_bench_cli` |
| `--out-dir DIR` | 输出目录，也可用环境变量 `OUT_DIR` | `benchmarks/kunpeng_microarch_out` | 存放 `SUMMARY.txt`、`inputs/` 与各 Part 产物 |
| `--warmup N` | 也可用环境变量 `WARMUP` | `2` | 传给 `codec_bench_cli --warmup` |
| `--repeats N` | 也可用环境变量 `REPEATS` | `50` | 传给 `codec_bench_cli --repeats` |
| `--quick` | 冒烟 | 关闭 | `warmup=1`、`repeats=5`，Part A 只跑 1 MiB，跳过 `perf record` |
| `--skip-record` | 跳过采样 | 关闭 | 只跳过 Part C 的 `perf record`，Part C 改用静态反汇编 |
| `--bf16-input FILE` | BF16 原始二进制文件 | 空 | 为空时离线生成固定种子 BF16 `gaussian` 8 MiB 文件 |
| `--fp8-input FILE\|DIR` | E4M3 原始二进制文件，或含 `*.fp8` 的目录 | 空 | 为空时离线生成固定种子 E4M3 `gaussian` 8 MiB 文件（仅冒烟） |
| `--include-e5m2` | 可选 | 关闭 | 追加离线生成的 E5M2 输入 |
| `--include-4t` | 可选 | 关闭 | Part A 同时跑 4T |
| `--include-numa` | 可选 | 关闭 | 运行 Part B NUMA / 绑核对照（4T，8 MiB） |
| `--include-fse` | 可选，也可用环境变量 `INCLUDE_FSE=1` | 关闭 | Part A 追加 FSE（BF16 / E4M3 × online / reuse × encode / decode）；Part C 追加 8 个 FSE 标签；`--include-numa` 时 Part B 也包含 FSE |
| `--bin FILE` | 直接指定 `codec_bench_cli` 的可执行路径 | 空 | 优先于 `--build-dir` 查找 |
| `--include-decode` | 可选，全量联跑 | 关闭 | 保留默认采集，末尾追加 Part D decode 热点 |
| `--decode-only` | 可选，单独补采 | 关闭 | 只运行 Part D，跳过 Part A / B / C |
| `--parse-perf FILE` | 自检 | 无 | 解析单个 `perf stat -x,` 输出并打印 JSON |
| `-h` / `--help` | 用法 | 无 | 打印用法 |

`benchmarks/kunpeng_microarch_out*/` 是采集产物目录，仅供在鲲鹏上本地查看和复制文字，不回传该目录，也不需要纳入版本管理。

### 二、输入准备机制

输入在任何 perf 运行之前一次性准备，写入 `<out-dir>/inputs/`，来源写入 `SUMMARY.txt` 头部的 `bf16_input=`、`fp8_input=`（以及可选的 `e5m2_input=`）：

- **`--bf16-input FILE`**：必须是文件，否则报错退出。复制文件前最多 8 MiB 到 `inputs/bf16_from_file.bin`，长度为奇数时去掉最后一个字节。未传时生成 `inputs/bf16_offline_gaussian_8mib.bin`（固定种子 `gaussian`，8 MiB）。
- **`--fp8-input FILE`**：复制文件前最多 8 MiB 到 `inputs/e4m3_from_file.bin`。
- **`--fp8-input DIR`**：递归收集目录下所有 `*.fp8` 文件，按完整路径排序后依次拼接，最多 8 MiB，写入 `inputs/e4m3_from_dir.bin`。如果传入的目录同时包含 `tensor/` 与 `token/`，两者会被拼进同一个输入，因此 Part A / C 建议分别传入 `tensor` 与 `token` 子目录；Part D 会把这一父目录拆成 tensor 与 token 两个数据域分别采样。
- **未传 `--fp8-input`**：生成 `inputs/e4m3_offline_gaussian_8mib.bin`，标记为 `smoke/fallback, not real activations`。
- 缓存文件小于 8 MiB 时不会补齐。`codec_bench_cli` 在文件小于 `--size` 时使用整个文件，因此 1 MiB 与 8 MiB 两档的实际 `raw_bytes` 可能相同或都小于标称尺寸；以 Part A「配置说明」列中 `bytes=<次数>x<raw_bytes>` 的 `raw_bytes` 为准。回传模板第 4 项抄录 `bf16_input=` 与 `fp8_input=` 两行，用于确认输入来源和实际字节数。

### 三、脚本采集范围

| 实验组 | 配置说明 | 采集内容 | 输出位置 |
|---|---|---|---|
| Part A 计数与计时（默认） | 离线输入；1 MiB 与 8 MiB（`--quick` 只跑 1 MiB）；BF16 / E4M3 × AdaCode / PivCo × online / reuse × 1T × encode / decode；默认共 32 组 | `perf stat` 计数、脚本墙钟 `elapsed s` 与 `codec_bench_cli` 分相吞吐 | `SUMMARY.txt` 的 Part A 段、`part_a_summary.md`、`part_a_summary.csv`、`part_a/` |
| Part A FSE 扩展 | `--include-fse` 追加 BF16 / E4M3 × FSE × online / reuse × 1T × encode / decode，每个尺寸追加 8 组，两个尺寸共追加 16 组，合计 48 组 | 同上；压缩率不在 Part A 表中，取 `<out-dir>/part_a/<tag>.cli.csv` 的 `compression_ratio_pct` | 同上，另有 `part_a/<tag>.cli.csv` |
| Part A 其他可选扩展 | `--include-e5m2` 追加 E5M2；`--include-4t` 追加 4T | 同上 | 同上 |
| Part B NUMA 绑核（默认跳过） | 仅 `--include-numa` 时运行；8 MiB；4T；`--phase both`；BF16 / E4M3 × AdaCode / PivCo（`--include-fse` 时加 FSE）× online / reuse；默认调度与一种绑核方式对照 | `codec_bench_cli` 吞吐及绑核相对默认的吞吐比 | `SUMMARY.txt` 的 Part B 段、`part_b_summary.md`、`part_b/` |
| Part C 热点与反汇编 | 离线输入；8 MiB；1T；BF16 AdaCode、E4M3 AdaCode、E4M3 PivCo、BF16 PivCo 的 online encode 与 online decode，加上 BF16 PivCo、E4M3 PivCo 的 reuse encode，共 10 个标签；`--include-fse` 时追加 BF16 FSE、E4M3 FSE 的 online / reuse × encode / decode，共 18 个标签 | `perf record` / `perf report` 热点、按采样占比排序的 `perf annotate` 逐行热点，或静态反汇编的指令统计 | `SUMMARY.txt` 的 Part C 段、`part_c/` |
| Part D decode 热点（默认跳过） | node0 绑定；`--decode-only` 或 `--include-decode`；8 MiB、1T、online、`--phase decode`；AdaCode / PivCo × BF16 / E4M3 per-tensor / E4M3 per-token，共 6 组 | `perf report` 的 codec Top-5 self%，以及这些符号的 `perf annotate` 热点指令和循环；或静态反汇编 | `SUMMARY.txt` 的 Part D 段、`part_d/` |

说明：

- Part A 每次调用都带 `--input <缓存文件> --phase <encode|decode> --no-verify`。
- Part B 默认跳过，`SUMMARY.txt` 中写 `skipped: pass --include-numa ...`。运行时绑核方式优先 `numactl --cpunodebind=0 --membind=0`；`numactl` 不可用时退回 `taskset -c 0-3`；两者都不可用时 Part B 记为跳过。Part B 不含 E5M2，不采集 perf 计数，且使用 `--phase both`、不做 `--no-verify`。
- Part C 的 10 个标签：`BF16_AdaCode_online_encode`、`BF16_AdaCode_online_decode`、`E4M3FN_AdaCode_online_encode`、`E4M3FN_AdaCode_online_decode`、`E4M3FN_PivCo_online_encode`、`E4M3FN_PivCo_online_decode`、`BF16_PivCo_online_encode`、`BF16_PivCo_online_decode`、`BF16_PivCo_reuse_encode`、`E4M3FN_PivCo_reuse_encode`。reuse 标签只跑 encode，便于用 online 与 reuse 对照隔离不含直方图统计的 PivCo 编码热点。`--include-fse` 追加的 8 个 FSE 标签：`BF16_FSE_online_encode`、`BF16_FSE_online_decode`、`BF16_FSE_reuse_encode`、`BF16_FSE_reuse_decode`、`E4M3FN_FSE_online_encode`、`E4M3FN_FSE_online_decode`、`E4M3FN_FSE_reuse_encode`、`E4M3FN_FSE_reuse_decode`；FSE 的 reuse 标签同时跑 encode 与 decode。Part C 不含 E5M2、AdaCode reuse 和 4T。`perf record` 可用且未使用 `--quick` / `--skip-record` 时，对每个标签：
  1. `perf report --stdio --no-children --percent-limit 0.5`，在 `SUMMARY.txt` 中列出前 14 行；
  2. 过滤掉 `main`、`mt19937`、libc / libstdc++、内核、`memcpy`、内存分配、`std::`、pthread 等非 codec 符号，只保留符号名匹配 `act_codec::`、`act_FSE_`、`slot_enc_`、`part_full_`、`merge_vec_`、`pivco`、`huff` 的符号，按 self 采样占比取前 3 个；
  3. 对这 3 个符号做 `perf annotate`，输出该符号的指令数、采样占比合计、NEON / 访存 / 栈相对访存条数，再按采样占比从高到低列出最多 8 条热点指令（`hot insn`），以及按循环内采样占比合计排序的最多 3 个内层循环（`hot loop`，含 `insns`、`neon`、`scalar`、`mem`、`stack([sp]/[x29])`）。
- `perf record` 不可用或被跳过时，Part C 对预设符号做静态反汇编：BF16 AdaCode encode 为 `compute_exponent_histogram` 与 `encode`，BF16 AdaCode decode 为 `decode_parallel` 与 `dispatch_decode_block_range`，E4M3 AdaCode encode 为 `encode_block_fused`，E4M3 AdaCode decode 为 `adacode_fp8` 的 `decode_impl`，BF16 PivCo online encode 为 `pivco_bf16` 的 `compute_exponent_histogram` 与 `encode_impl`，BF16 PivCo decode 为 `pivco_bf16` 的 `decode_impl`，BF16 PivCo reuse encode 为 `pivco_bf16` 的 `encode_impl` 加 `slot_enc_init_neon`、`part_full_neon`、`merge_vec_vec_neon`，E4M3 PivCo online encode 为 `pivco_fp8` 的 `encode_impl`，E4M3 PivCo decode 为 `pivco_fp8` 的 `decode_impl`，E4M3 PivCo reuse encode 为 `pivco_fp8` 的 `encode_impl` 加 `slot_enc_init_neon`、`part_full_neon`、`merge_vec_vec_neon`。FSE 标签的静态反汇编：encode 为 `fse_codec::.*encode_impl` 与 `act_FSE_compress_usingCTable`，decode 为 `fse_codec::.*decode_impl` 与 `act_FSE_decompress_usingDTable`；`fse_codec::.*encode_impl` / `decode_impl` 会匹配到 BF16 与 FP8 的多个 `*_encode_impl` / `*_decode_impl` 符号，按实际符号名区分。静态反汇编按符号整体和最多 3 个最大内层循环统计，没有采样占比；三个 PivCo NEON 编码函数只在两个 PivCo reuse encode 标签中单独列出。
- Part C 的热点与汇编统计全部写入 `SUMMARY.txt`，只在鲲鹏本地查看；回传只按第 4 部分模板给出 PivCo 与 FSE encode 标签的 Top-5 热点占比，不粘贴逐行汇编。
- Part D 的 6 个标签按采集顺序为：`BF16_AdaCode_online_decode`、`E4M3_per_tensor_AdaCode_online_decode`、`E4M3_per_token_AdaCode_online_decode`、`BF16_PivCo_online_decode`、`E4M3_per_tensor_PivCo_online_decode`、`E4M3_per_token_PivCo_online_decode`。命名与 Part C 不同（Part C 的 FP8 标签以 `E4M3FN_` 开头）。未传 `--fp8-input` 或只传一个无法识别数据域的输入时，每类算法只生成一个 `E4M3_<算法>_online_decode` 标签。
- Part D 每组运行 `--mode online --threads 1 --size 8388608 --phase decode --no-verify`，并用 `perf report --stdio --no-children --percent-limit 0.3` 统计 self%。`SUMMARY.txt` 中每组的 `perf report (self %, >=0.3%)` 段是原始前 12 行；过滤后的 codec Top-5 写在 `<out-dir>/part_d/<标签>.topsyms.txt`，每行为 `<self 百分比><制表符><符号>`。每组第 1 热点函数的指令与循环看 `<out-dir>/part_d/decode_scan.txt` 中该组 `annotate#1` 的 `hot insn` 与 `hot loop`。降级为静态反汇编时没有采样占比，Top-5 填 `N/A`。

### 四、权限与降级

脚本启动时自动探测 `perf`、`/proc/sys/kernel/perf_event_paranoid`、`numactl`、`taskset` 和反汇编工具，权限受限时自动降级，不会中途退出：

| 实验组 | 配置说明 | 脚本行为 | 对分析的影响 |
|---|---|---|---|
| perf 完整模式 | `perf stat` 能采集内核态与用户态事件 | `mode=full`，事件不带后缀 | 计数包含内核态开销 |
| perf 用户态模式 | 完整事件不可用，`:u` 事件可用 | `mode=user`，事件带 `:u`；`perf record` 使用 `-e cycles:u` | 计数只含用户态，不含内核态 |
| 无 perf | 没有 `perf`，或事件均不可用 | `mode=none`，只做计时与反汇编 | Part A 的 perf 指标为 `N/A`，Part C 走静态反汇编 |
| 单个事件不可用 | 某个事件探测失败 | 该事件标记 `unavailable`，其余事件照常采集 | 对应列为 `N/A` |
| 分支事件回退 | `branches` 或 `branch-misses` 不可用 | 分别改用 `br_retired` 或 `br_mis_pred`，成功时标记 `ok(fallback)` | `branch miss %` 按实际命中的事件计算 |
| 无绑核工具 | `numactl` 与 `taskset` 都不可用 | `--include-numa` 时 Part B 跳过 | 无法判断 NUMA 影响 |

`context-switches` 与 `cpu-migrations` 是软件事件，始终不带 `:u` 后缀。`elapsed s` 是脚本在每次调用前后用 `python3 time.perf_counter()` 测得的墙钟时间，不依赖 perf 的 elapsed 行。回传模板第 4 项写明 `perf mode` 与分支事件实际命中的是 `branches` / `branch-misses` 还是 `br_retired` / `br_mis_pred`；事件状态异常时在异常中简短写明。

### 五、计数口径

- `phase=encode` 或 `phase=decode`：该 phase 共执行 `warmup + repeats` 次调用，`bytes_processed = (warmup + repeats) × raw_bytes`。默认 `warmup=2`、`repeats=50`，即 `52 × raw_bytes`。
- `phase=decode` 会在计时循环外额外编码一次以得到压缩流，这一次编码的开销包含在 perf 计数中，但不计入分母，占比约为 `1 / (warmup + repeats)`，默认参数下小于 `2%`。因此 decode 行的 cycles/byte 会略偏高，比较 encode 与 decode 时留意这一点。
- `phase=both`（仅 Part B 使用）：`bytes_processed = 2 × (warmup + repeats) × raw_bytes`。
- `cycles/byte` 与 `instr/byte` 以 `bytes_processed` 为分母，encode 行与 decode 行分别是纯编码、纯解码的每字节开销。
- perf 计数覆盖整个进程，包含进程启动、读取离线输入文件，以及 reuse 模式下的参数准备；`repeats` 越大，这部分固定开销的占比越小。
- `IPC = instructions / cycles`；`L1d miss % = L1-dcache-load-misses / L1-dcache-loads`；`LLC miss % = LLC-load-misses / LLC-loads`；`branch miss % = branch-misses / branches`（或回退事件 `br_mis_pred / br_retired`）。
- `enc MB/s` 与 `dec MB/s` 是 `codec_bench_cli` 自身的中位数吞吐；encode 行的 `dec MB/s` 与 decode 行的 `enc MB/s` 显示为 `-`。脚本默认的 `warmup=2`、`repeats=50` 与常规基准的 `--warmup 5 --repeats 30` 不同，微架构采集中的吞吐只用于本次采集内部对照。
- Part A「配置说明」列固定写 `offline input`，不区分真实与合成输入；输入来源以 `SUMMARY.txt` 头部的 `bf16_input=` / `fp8_input=` 为准。

---

## 第 3 部分：瓶颈判断与优化方向

以下判断都是**分析建议**：以同一张表内实验组之间的相对比较为依据，不设固定阈值。给出结论时写明比较的是哪两个实验组、哪个指标更高或更低。所有比较都在同一 phase、同一数据域内进行。

### 一、encode vs decode（Part A）

- **采集什么**：同一 dtype、算法、模式、尺寸下，`encode` 行与 `decode` 行的 `cycles/byte`、`instr/byte`、`IPC`，以及 `enc MB/s`、`dec MB/s`。
- **如何判断**：
  - 若 encode 的 `cycles/byte` 明显高于 decode，再看是 `instr/byte` 更高（编码执行的指令更多），还是 `IPC` 更低（编码更多时间在等待）。
  - encode 的 `IPC` 偏低且 `L1d miss %`、`LLC miss %` 或 `branch miss %` 同时偏高时，按第三、四小节继续定位。
  - decode 行含一次未计入分母的预编码，差距很小时不要据此下结论。
- **优化方向**：编码侧 `instr/byte` 偏高时，优先减少编码每字节的指令数，例如合并遍历、减少中间缓冲读写、向量化；`IPC` 偏低时，优先减少访存等待、分支失败或循环内依赖。

### 二、online vs reuse（Part A）

- **采集什么**：同一 dtype、算法、尺寸下，encode 行的 online 与 reuse 的 `cycles/byte`、`instr/byte`、`enc MB/s`。
- **如何判断**：
  - reuse 跳过重新统计直方图和建表，因此 encode 的 online 与 reuse 差值可以直接隔离直方图统计与建表的开销。
  - 解码路径不依赖 online / reuse，decode 行两者应接近；若 decode 行差异明显，先检查是否有机器负载波动。
- **优化方向**：online 与 reuse 的编码差距较大时，优先优化直方图统计与建表；差距较小时，编码瓶颈在直方图之后的编码主体。

### 三、AdaCode vs PivCo，以及 BF16 与 E4M3（Part A）

- **采集什么**：同一 dtype、模式、尺寸、phase 下 AdaCode 与 PivCo 的 `cycles/byte`、`instr/byte`、`IPC`、缓存与分支指标。
- **如何判断**：
  - 若一方 `cycles/byte` 更高，再区分是 `instr/byte` 更高还是 `IPC` 更低。
  - 比较 1 MiB 与 8 MiB 的同一实验组。若 8 MiB 的 `cycles/byte` 明显更高，结合 LLC miss % 判断是否与缓存容量有关。
  - BF16 输入为离线合成数据，E4M3 在传入 `--fp8-input` 时为真实激活数据，两者数据域不同。BF16 与 E4M3 的差异只能作为参考，不能直接归因于 dtype；E4M3 为回退合成输入时，在结论中注明。
- **优化方向**：按 cycles/byte 差距的来源（指令数或等待）选择减少指令或减少等待的方向。

### 四、L1d 与 LLC 缓存缺失（Part A）

- **采集什么**：`L1d miss %`、`LLC miss %`。
- **如何判断**：
  - `L1d miss %` 偏高说明数据在 L1d 中的局部性较差，常见于多次遍历输入、拆分后的字节流或中间缓冲。
  - `LLC miss %` 偏高说明较多访问落到 LLC 之外。比较 1 MiB 与 8 MiB：若 8 MiB 的 `LLC miss %` 明显高于 1 MiB，说明工作集超出缓存后受内存访问影响更大。
  - 缓存缺失率偏高且 `IPC` 偏低时，访存更可能是主要瓶颈。
- **优化方向**：减少对同一数据的重复遍历；让拆分、编码、合并尽量在同一块数据仍在缓存时完成；对大输入考虑分块处理，使工作集留在缓存内；检查中间缓冲的大小与访问顺序。

### 五、分支预测失败（Part A）

- **采集什么**：`branch miss %`，以及头部记录的分支事件实际名称。
- **如何判断**：
  - 在同一 phase 下比较 AdaCode 与 PivCo、online 与 reuse、encode 与 decode。`branch miss %` 偏高的实验组，结合 Part C 热点指令与热点循环，看是否存在依赖数据的条件分支（例如异常值处理、变长码判断、逐符号分支）。
  - `branch miss %` 偏高且 `IPC` 偏低时，分支失败更可能是主要瓶颈之一。
- **优化方向**：把数据相关分支改为无分支的选择或查表；把异常值处理移出主循环，单独处理；对可预测的循环结构保持简单。

### 六、重点：PivCo 编码（BF16 与 FP8）

后续优化重点是 PivCo 的编码。按以下三段拆解 PivCo encode 的开销：

| 实验组 | 配置说明 | 主要依据 | 观察内容 | 优化方向 |
|---|---|---|---|---|
| PivCo 直方图统计与建表 | Part A，PivCo encode 行，online 与 reuse 对照，BF16 与 E4M3 分别看 | online 与 reuse 的 encode `cycles/byte`、`instr/byte` 差值 | `isa_pivco_prims` 固定显示 `neon (histogram=scalar)`。BF16 已改用 12 桶窄窗 NEON 快路径，越界或小尺寸回退到 8 路标量；E4M3/E5M2 仍为标量直方图。该固定字符串不能用来判断 BF16 是否走了 NEON 快路径。差值越大，直方图统计与建表占比越高 | 直方图向量化、减少直方图的多次遍历与合并 |
| PivCo 字节拆分与外围适配层 | Part C，`BF16_PivCo_online_encode`、`E4M3FN_PivCo_online_encode` 及对应的 reuse encode 标签 | `pivco_fp8` `encode_impl` 及其调用的拆分函数的采样占比与热点指令 | `native/src/pivco_fp8.cpp` / `native/src/pivco_bf16.cpp` 中 `encode_impl`、`split_e4m3_range` / `split_e5m2_range` / `split_bf16_range` 的开销 | 合并拆分与后续编码的遍历、减少中间缓冲读写 |
| PivCo 核心 NEON 编码 | Part C，BF16 与 E4M3 的 PivCo online encode 与 reuse encode 标签；静态反汇编回退时看 reuse encode 标签 | `slot_enc_init_neon`、`part_full_neon`、`merge_vec_vec_neon` 的 self 采样占比与 `hot insn` / `hot loop` | 核心 PH 编码原语的热点指令、NEON 利用情况、访存与栈相对访存 | 针对热点指令减少访存、分支或依赖 |

- **直方图**：PivCo encode 的 online 行包含直方图统计与建表，reuse 行复用已有参数。两者 encode `cycles/byte` 的差值就是直方图统计与建表的每字节开销估计。BF16 与 E4M3 分别计算。
- **字节拆分与外围适配层**：Part C 的 BF16 / E4M3 PivCo encode 标签中，若 `pivco_bf16` / `pivco_fp8` 的 `encode_impl` 或拆分相关符号进入前 3 个 codec 热点，查看其 `hot insn` 与 `hot loop`，判断拆分是否以标量访存为主。
- **核心 NEON 编码函数**：`slot_enc_init_neon`、`part_full_neon`、`merge_vec_vec_neon` 在二进制中是独立的本地符号，且符号名匹配 Part C 的 codec 过滤规则。`perf record` 可用时，如果它们进入该标签 self 采样占比前 3 的 codec 符号，`SUMMARY.txt` 会给出其 annotate 逐行热点；如果没有进入前 3，说明在该标签中它们的 self 占比低于列出的符号，此时以前 3 个符号为准。
- **online 与 reuse 对照**：reuse encode 跳过直方图统计与建表，因此对比同一 dtype 的 PivCo online encode 与 reuse encode 标签，可以看出直方图统计与建表相关符号在 online 编码中的占比；reuse encode 标签中的热点更集中在字节拆分、外围适配层和核心 NEON 编码函数。
- **静态反汇编回退**：`perf record` 不可用或被跳过时，`BF16_PivCo_reuse_encode` 与 `E4M3FN_PivCo_reuse_encode` 会单独列出 `slot_enc_init_neon`、`part_full_neon`、`merge_vec_vec_neon` 的指令统计，可据此查看这三个函数的 NEON、访存与栈相对访存条数；online encode 标签的静态回退不单独列出这三个函数。

**本轮鲲鹏三方选型重点观察项（AdaCode / PivCo / FSE，`--include-fse`）：**

| 实验组 | 配置说明 | 对照对象 | 本轮重点观察 |
|---|---|---|---|
| E4M3 FSE vs PivCo（选型重点） | 鲲鹏-920 ARM64-NEON，1T，8 MiB，真实 E4M3 激活 tensor / token；Part A FSE 与 PivCo 行，压缩率取 `part_a/*.cli.csv` | 同次采集的 E4M3 PivCo | FSE 相对 PivCo 的压缩率差（百分点，online 与 reuse 分别看）；online / reuse encode 与 decode 的吞吐比（FSE MB/s ÷ PivCo MB/s，`×`）以及 cycles/byte、instr/byte 差异 |
| E4M3 FSE vs AdaCode | 同上，Part A FSE 与 AdaCode 行 | 同次采集的 E4M3 AdaCode | 压缩率差（百分点）与 encode / decode 吞吐比 |
| BF16 FSE vs PivCo / AdaCode | 鲲鹏-920 ARM64-NEON，1T，8 MiB，离线 BF16 输入；Part A 行 | 同次采集的 BF16 PivCo 与 AdaCode | 压缩率差（百分点）与 encode / decode 吞吐比；BF16 为离线合成数据，与真实 E4M3 分开下结论 |
| FSE 编码热点 | Part C `BF16_FSE_online_encode`、`BF16_FSE_reuse_encode`、`E4M3FN_FSE_online_encode`、`E4M3FN_FSE_reuse_encode` | 同 dtype 的 PivCo encode 标签 Top-5 | FSE encode 标签 Top-5 self 采样占比，区分 `fse_codec` 适配层（拆分、直方图、建表）与 `act_FSE_*` 标准 FSE 内核 |

- 压缩率一律按 `压缩率 = (1 - 压后大小 / 压前大小) × 100%`，压后大小含全部开销；压缩率差用百分点表示，不用倍率。吞吐比只用于 MB/s。
- FSE 默认 `tableLog` 为 E4M3=9、E5M2=9、BF16=10，reuse 模式默认仍内联 NCount 描述符；同一实验组 online 与 reuse 的压缩率应一致，不一致时在异常中写明。
- 参考：对照基线为 `00fd45e` 鲲鹏 node0 绑定（`numactl --cpunodebind=0 --membind=0`）1T、8 MiB 回传。E4M3 PivCo online encode 为 848.6 / 820.8 MB/s（tensor / token），BF16 PivCo online encode 为 1,146.4 MB/s，BF16 AdaCode online encode 为 1,162.8 MB/s（两者基本持平）；这些是 AdaCode / PivCo 的对照基线，FSE 没有鲲鹏历史基线，以本次同次采集的三方结果为准。

### 七、热点汇编中的向量化与寄存器溢出（Part C）

- **采集什么**：`perf report` 热点（可用时），过滤非 codec 符号后按 self 采样占比排序的前 3 个 codec 符号，以及它们的 `hot insn`（按采样占比排序的最多 8 条指令）和 `hot loop`（按循环采样占比排序的最多 3 个内层循环）。静态反汇编回退时为预设符号整体和最多 3 个最大内层循环的统计。
- **如何判断**：
  - **热点定位**：先看 `hot insn` 中采样占比最高的指令属于哪个符号、是计算、访存还是分支，再看 `hot loop` 中采样占比最高的循环。encode 与 decode 标签分开看。
  - **向量化**：看热点循环的 `neon` 与 `scalar` 占比。热点循环几乎全是 `scalar` 时，该循环没有向量化，是向量化优化的候选；`neon` 占比较高时，重点转向访存与依赖。
  - **寄存器溢出**：看热点循环中的 `stack([sp]/[x29])`。循环里出现栈相对访存，可能是寄存器溢出，也可能是有意放在栈上的数据；函数入口和出口的保存与恢复也会产生栈相对的 `ldp/stp`，因此以**内层循环**内的计数为准。脚本注明：直方图放在栈上的计数表属于有意的栈访问，不一定是寄存器溢出。需要确认时，在鲲鹏上本地打开 `part_c/` 下对应的 `annotate` 或 `disasm` 文件，查看这些栈访问是否位于循环体内、是否在反复读写同一变量；确认结果不要求回传。如确有异常，在回传模板的异常一项中用一句话写明。
  - **访存密度**：热点循环的 `mem` 相对 `insns` 偏高时，说明循环以访存为主，结合 Part A 同一 phase 的缓存缺失率判断。
- **优化方向**：对标量热点循环做 NEON 向量化；对热点循环中的溢出，减少同时活跃的变量、拆分过大的循环体或调整内联，降低寄存器压力；对访存密集的循环，减少重复加载与存储。

### 八、从瓶颈到优化方向的归纳

分析时按实验组归纳，每个结论写明依据的指标和对照的实验组（由我们这边完成，不要求鲲鹏回传归纳结论）：

| 实验组 | 配置说明 | 主要依据 | 可能的瓶颈 | 优化方向 |
|---|---|---|---|---|
| 指令数偏多 | Part A，同一 phase 的对照下 cycles/byte 与 instr/byte 同时偏高 | cycles/byte、instr/byte | 每字节执行指令多 | 合并遍历、减少中间缓冲读写、向量化 |
| 等待偏多 | Part A，同一 phase 下 cycles/byte 偏高而 IPC 偏低 | IPC 及缓存、分支指标 | 访存、分支或依赖导致等待 | 按缓存、分支小节继续定位 |
| 直方图开销偏大 | Part A，PivCo encode 的 online 明显高于 reuse | online 与 reuse 的 encode cycles/byte 差值 | 标量直方图统计与建表 | 直方图向量化、减少遍历 |
| 缓存局部性差 | Part A，L1d 或 LLC miss % 偏高 | L1d miss %、LLC miss %，1 MiB 与 8 MiB 对比 | 重复遍历或工作集超出缓存 | 减少重复遍历、分块、调整缓冲布局 |
| 分支失败偏多 | Part A，branch miss % 偏高 | branch miss %，Part C 热点循环 | 数据相关分支 | 无分支选择、异常值移出主循环 |
| 标量热点循环 | Part C，热点循环 neon 占比低 | neon、scalar | 未向量化 | NEON 向量化 |
| 热点循环栈访问 | Part C，热点循环 stack 计数偏高 | stack([sp]/[x29])，核对反汇编 | 可能的寄存器溢出 | 降低寄存器压力、拆分循环体 |

### 九、可选：4T、NUMA 与小张量并行阈值

以下内容不属于本次 1T 主线，只在需要时执行：

- `--include-4t`：Part A 追加 4T 分相结果，可比较 4T 相对 1T 的吞吐、cycles/byte、`ctx-switch` 与 `cpu-migr`。
- `--include-numa`：运行 Part B，比较 8 MiB 4T 默认调度与同 NUMA 绑核的吞吐。
- 鲲鹏-920 默认并行阈值为 `32 KiB`：输入 `< 32 KiB` 走单线程，`>= 32 KiB` 才并行；Apple Silicon 为 `64 KiB`。如需确认，可用 `--size 8192 / 16384 / 32768 / 65536` 对 `--threads 1,4` 做简短对照，`--size` 必须写字节数。

---

## 第 4 部分：回传模板

**内网仅支持纯文本粘贴，禁止回传文件、附件、日志或压缩包。** 全量采集仍按第 1、2 部分完整执行（tensor 与 token 分别采集），只补采 decode 时执行第 2 部分的 `--decode-only` 命令；回传只按下方模板整理文字，不粘贴 `SUMMARY.txt` 全文、1 MiB 全量行、逐行汇编或 `git status` 列表。

**篇幅与内容要求：**

- 整份回传控制在约 150–180 行以内，一屏到几屏可读。
- 只给结论和数据，不做长篇分析；瓶颈判断与优化方向由我们这边按第 3 部分完成。
- 未执行或无法获取的项填 `N/A`。请使用完整采集的结果，不要使用 `--quick` 的结果。
- 只做 Part D 补采时，只回传模板第 1 项状态、`NUMA 绑定` 一行、第 7 项 Part D 6 组 online decode 的 Top-5 self% 与每组第 1 热点函数的关键指令 / 循环要点，以及异常。每组只写一行，不粘贴逐行汇编。

**提取命令（可选）：** 在仓库根目录执行，终端打印的文字可直接填入模板第 4、5、6 项。命令只读取鲲鹏本地的 `SUMMARY.txt`，不生成需要回传的文件。

```bash
T=benchmarks/kunpeng_microarch_out_tensor
K=benchmarks/kunpeng_microarch_out_token

for d in "$T" "$K"; do
  echo "--- $d/SUMMARY.txt"
  [ -f "$d/SUMMARY.txt" ] || { echo "N/A（未采集）"; continue; }
  grep -E '^(perf:|bf16_input=|fp8_input=)' "$d/SUMMARY.txt"
  grep -q 'static disassembly fallback' "$d/SUMMARY.txt" && echo "Part C: static disassembly fallback" || echo "Part C: perf record"
done

echo "| 实验组 | 配置说明 | enc/dec MB/s | 压缩率 (%) | cycles/byte | instr/byte | IPC | L1d miss % | LLC miss % | branch miss % |"
echo "|---|---|---|---|---|---|---|---|---|---|"
core() {
  awk -F'|' -v dom="$2" -v keep="$3" -v dir="$1" '
    function trim(s) { gsub(/^[ \t]+|[ \t]+$/, "", s); return s }
    /^fp8_input=/ { smoke = ($0 ~ /smoke\/fallback/) }
    /^\| (BF16|E4M3) / && $2 ~ / 8 MiB / && $2 ~ / 1T / {
      g = trim($2)
      if (keep == "e4m3" && g !~ /^E4M3/) next
      split(g, w, " ")
      dt = tolower(w[1]); al = tolower(w[2]); mode = w[5]; phase = w[7]
      csv = dir "/part_a/" dt "_" al "_" mode "_1T_8388608_" phase ".cli.csv"
      cr = "N/A"
      if ((getline line < csv) > 0 && (getline line < csv) > 0) {
        split(line, c, ",")
        if (c[5] + 0 > 0) cr = sprintf("%.2f", (1 - c[6] / c[5]) * 100)
      }
      close(csv)
      mb = (phase == "encode") ? trim($4) : trim($5)
      d = (dt == "bf16") ? "离线 BF16" : ((smoke ? "离线合成 " : "真实 ") dom)
      printf "| %s | 鲲鹏-920 ARM64-NEON，1T，%s | %s | %s | %s | %s | %s | %s | %s | %s |\n", g, d, mb, cr, trim($8), trim($9), trim($7), trim($10), trim($11), trim($12)
    }' "$1/SUMMARY.txt"
}
[ -f "$T/SUMMARY.txt" ] && core "$T" "E4M3 tensor" all
[ -f "$K/SUMMARY.txt" ] && core "$K" "E4M3 token" e4m3

top5() {
  awk -v keep="$2" '
    /^--- / {
      lab = $2; sub(/:$/, "", lab)
      piv = (lab ~ /(PivCo|FSE)_.*_encode$/) && !(keep == "e4m3" && lab !~ /^E4M3/)
      on = piv && ($0 ~ /: perf report/)
      if (on) { print "[" lab "]"; n = 0 }
      if (piv && $0 ~ /static disassembly fallback/) print "[" lab "] N/A（静态反汇编，无采样占比）"
      next
    }
    on && /^[ \t]*[0-9.]+%/ { if (n < 5) { n++; sub(/^[ \t]+/, ""); print } }
  ' "$1/SUMMARY.txt"
}
echo "--- tensor 次采集"
if [ -f "$T/SUMMARY.txt" ]; then top5 "$T" all; else echo "N/A（未采集）"; fi
echo "--- token 次采集"
if [ -f "$K/SUMMARY.txt" ]; then top5 "$K" e4m3; else echo "N/A（未采集）"; fi
```

说明：

- 核心结果表取 Part A 中 8 MiB、1T 的行，包含 `--include-fse` 追加的 FSE 行；`enc/dec MB/s` 在 encode 行取 `enc MB/s`，在 decode 行取 `dec MB/s`。`压缩率 (%)` 不在 Part A 表中：提取命令按实验组名拼出 `<out-dir>/part_a/<dtype>_<algo>_<mode>_1T_8388608_<phase>.cli.csv`，读取其中的 `raw_bytes` 与 `comp_bytes`，按 `压缩率 = (1 - 压后大小 / 压前大小) × 100%` 计算并保留两位小数（与该文件的 `compression_ratio_pct` 一致）；手工填写时直接抄 `compression_ratio_pct` 并保留两位小数。BF16 行取 tensor 次采集的结果；若 token 次采集的 BF16 行与之差异明显，在异常中写明。
- 若某次 `fp8_input=` 标记 `smoke/fallback, not real activations`，提取命令会自动把对应行的配置说明写为「离线合成 E4M3 tensor / token」，手工填写时同样改写；若 Part A「配置说明」列中 `bytes=<次数>x<raw_bytes>` 的 `raw_bytes` 小于 8388608，在配置说明中补写实际字节数。
- Top-5 取 `SUMMARY.txt` 中 Part C 各 PivCo 与 FSE encode 标签 `perf report (self %, >=0.5%)` 段按 self 采样占比排列的前 5 行，原样保留占比与符号名。该段是 `perf report` 原始输出的前 14 行，可能含 `memcpy` 等非 codec 符号，照抄即可。静态反汇编回退没有采样占比，对应标签填 `N/A`。
- 若只采集了一次，只对存在的那份 `SUMMARY.txt` 执行，缺失的数据域填 `N/A`。

**Part D 提取命令（可选）：** 终端只打印 6 组的 codec Top-5 self%，以及每组第 1 热点函数的第 1 条 `hot insn` 和第 1 个 `hot loop`，据此填写模板第 7 项。默认先读单独补采的 `benchmarks/kunpeng_microarch_out_decode`，再读用 `--include-decode` 分开联跑的 tensor、token 结果；每组取第一个含有该组数据的结果。若先后采集过多次，可修改命令中的目录参数，使其只读取要用的结果。

```bash
python3 - benchmarks/kunpeng_microarch_out_decode benchmarks/kunpeng_microarch_out_tensor benchmarks/kunpeng_microarch_out_token <<'PY'
import re, sys
from pathlib import Path

labels = [
    "BF16_AdaCode_online_decode",
    "E4M3_per_tensor_AdaCode_online_decode",
    "E4M3_per_token_AdaCode_online_decode",
    "BF16_PivCo_online_decode",
    "E4M3_per_tensor_PivCo_online_decode",
    "E4M3_per_token_PivCo_online_decode"
]

def read(p):
    return p.read_text(errors="replace") if p.is_file() else ""

for lab in labels:
    result = None
    for d in map(Path, sys.argv[1:]):
        s = read(d / "SUMMARY.txt")
        if "[Part D]" not in s:
            continue
        s = s.split("[Part D]", 1)[1]
        if ("--- " + lab + ": perf record unavailable or skipped; static disassembly fallback") in s:
            result = "- " + lab + "：N/A（静态反汇编，无采样占比）"
            break
        if ("--- " + lab + ": perf report (self %, >=0.3%) ---") in s:
            top = []
            for line in read(d / "part_d" / (lab + ".topsyms.txt")).splitlines():
                if "\t" in line:
                    pct, sym = line.split("\t", 1)
                    top.append(pct + "% " + sym)
            scan = read(d / "part_d" / "decode_scan.txt").splitlines()
            notes = []
            for kind in ("hot insn", "hot loop"):
                for line in scan:
                    if line.startswith(lab + " annotate#1 ") and (" | " + kind) in line:
                        notes.append(re.sub(r"\s+", " ", line.split(" | ", 1)[1]))
                        break
            result = "- " + lab + "：" + ("；".join(top[:5]) or "N/A") + " | 第 1 热点：" + ("；".join(notes) or "N/A")
            break
    print(result or ("- " + lab + "：N/A（未采集）"))
PY
```

````markdown
# 鲲鹏-920 AdaCode / PivCo / FSE 单核纯编解码选型与微架构回传（精简）

1. 状态：<SUCCESS | BLOCKED | FAILED | PARTIAL>；git HEAD：<git rev-parse HEAD>；构建：<Release，--clean-first 完整重编 | 其他构建类型>
2. 正确性自检：ctest <PASS | FAIL，通过数/4，含 test_fse_codecs>；FP8 interop <PASS | FAIL>；逐字节 roundtrip <PASS | FAIL>
3. 环境：<同上轮 | 差异：...>
4. 采集状态：perf mode=<full | user | none>；分支事件=<branches / branch-misses | br_retired / br_mis_pred | unavailable>；Part C=<perf record | 静态反汇编>；bf16_input=<原文>；fp8_input tensor=<原文>；fp8_input token=<原文>
NUMA 绑定：<numactl --cpunodebind=0 --membind=0 | 未绑定 | 其他>

5. 核心结果（8 MiB，1T）

| 实验组 | 配置说明 | enc/dec MB/s | 压缩率 (%) | cycles/byte | instr/byte | IPC | L1d miss % | LLC miss % | branch miss % |
|---|---|---|---|---|---|---|---|---|---|
| BF16 AdaCode 8 MiB online 1T encode | 鲲鹏-920 ARM64-NEON，1T，离线 BF16 | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| BF16 AdaCode 8 MiB online 1T decode | 鲲鹏-920 ARM64-NEON，1T，离线 BF16 | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| BF16 AdaCode 8 MiB reuse 1T encode | 鲲鹏-920 ARM64-NEON，1T，离线 BF16 | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| BF16 AdaCode 8 MiB reuse 1T decode | 鲲鹏-920 ARM64-NEON，1T，离线 BF16 | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| BF16 PivCo 8 MiB online 1T encode | 鲲鹏-920 ARM64-NEON，1T，离线 BF16 | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| BF16 PivCo 8 MiB online 1T decode | 鲲鹏-920 ARM64-NEON，1T，离线 BF16 | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| BF16 PivCo 8 MiB reuse 1T encode | 鲲鹏-920 ARM64-NEON，1T，离线 BF16 | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| BF16 PivCo 8 MiB reuse 1T decode | 鲲鹏-920 ARM64-NEON，1T，离线 BF16 | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| BF16 FSE 8 MiB online 1T encode | 鲲鹏-920 ARM64-NEON，1T，离线 BF16 | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| BF16 FSE 8 MiB online 1T decode | 鲲鹏-920 ARM64-NEON，1T，离线 BF16 | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| BF16 FSE 8 MiB reuse 1T encode | 鲲鹏-920 ARM64-NEON，1T，离线 BF16 | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| BF16 FSE 8 MiB reuse 1T decode | 鲲鹏-920 ARM64-NEON，1T，离线 BF16 | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 AdaCode 8 MiB online 1T encode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 tensor | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 AdaCode 8 MiB online 1T decode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 tensor | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 AdaCode 8 MiB reuse 1T encode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 tensor | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 AdaCode 8 MiB reuse 1T decode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 tensor | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 PivCo 8 MiB online 1T encode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 tensor | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 PivCo 8 MiB online 1T decode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 tensor | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 PivCo 8 MiB reuse 1T encode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 tensor | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 PivCo 8 MiB reuse 1T decode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 tensor | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 FSE 8 MiB online 1T encode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 tensor | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 FSE 8 MiB online 1T decode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 tensor | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 FSE 8 MiB reuse 1T encode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 tensor | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 FSE 8 MiB reuse 1T decode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 tensor | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 AdaCode 8 MiB online 1T encode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 token | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 AdaCode 8 MiB online 1T decode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 token | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 AdaCode 8 MiB reuse 1T encode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 token | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 AdaCode 8 MiB reuse 1T decode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 token | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 PivCo 8 MiB online 1T encode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 token | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 PivCo 8 MiB online 1T decode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 token | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 PivCo 8 MiB reuse 1T encode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 token | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 PivCo 8 MiB reuse 1T decode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 token | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 FSE 8 MiB online 1T encode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 token | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 FSE 8 MiB online 1T decode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 token | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 FSE 8 MiB reuse 1T encode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 token | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |
| E4M3 FSE 8 MiB reuse 1T decode | 鲲鹏-920 ARM64-NEON，1T，真实 E4M3 token | <...> | <...> | <...> | <...> | <...> | <...> | <...> | <...> |

6. PivCo 与 FSE 编码 Top-5 热点（Part C self 采样占比）
- BF16_PivCo_online_encode：<占比 符号>；<...>；<...>；<...>；<...>
- BF16_PivCo_reuse_encode：<占比 符号>；<...>；<...>；<...>；<...>
- E4M3FN_PivCo_online_encode（tensor）：<占比 符号>；<...>；<...>；<...>；<...>
- E4M3FN_PivCo_reuse_encode（tensor）：<占比 符号>；<...>；<...>；<...>；<...>
- E4M3FN_PivCo_online_encode（token）：<占比 符号>；<...>；<...>；<...>；<...>
- E4M3FN_PivCo_reuse_encode（token）：<占比 符号>；<...>；<...>；<...>；<...>
- BF16_FSE_online_encode：<占比 符号>；<...>；<...>；<...>；<...>
- BF16_FSE_reuse_encode：<占比 符号>；<...>；<...>；<...>；<...>
- E4M3FN_FSE_online_encode（tensor）：<占比 符号>；<...>；<...>；<...>；<...>
- E4M3FN_FSE_reuse_encode（tensor）：<占比 符号>；<...>；<...>；<...>；<...>
- E4M3FN_FSE_online_encode（token）：<占比 符号>；<...>；<...>；<...>；<...>
- E4M3FN_FSE_reuse_encode（token）：<占比 符号>；<...>；<...>；<...>；<...>

7. Part D decode 精简回传（8 MiB，1T，node0 绑定；codec Top-5 self% 与第 1 热点函数要点）
- BF16_AdaCode_online_decode：<self% 符号>；<self% 符号>；<self% 符号>；<self% 符号>；<self% 符号> | 第 1 热点：<关键指令 / 循环要点>
- E4M3_per_tensor_AdaCode_online_decode：<self% 符号>；<self% 符号>；<self% 符号>；<self% 符号>；<self% 符号> | 第 1 热点：<关键指令 / 循环要点>
- E4M3_per_token_AdaCode_online_decode：<self% 符号>；<self% 符号>；<self% 符号>；<self% 符号>；<self% 符号> | 第 1 热点：<关键指令 / 循环要点>
- BF16_PivCo_online_decode：<self% 符号>；<self% 符号>；<self% 符号>；<self% 符号>；<self% 符号> | 第 1 热点：<关键指令 / 循环要点>
- E4M3_per_tensor_PivCo_online_decode：<self% 符号>；<self% 符号>；<self% 符号>；<self% 符号>；<self% 符号> | 第 1 热点：<关键指令 / 循环要点>
- E4M3_per_token_PivCo_online_decode：<self% 符号>；<self% 符号>；<self% 符号>；<self% 符号>；<self% 符号> | 第 1 热点：<关键指令 / 循环要点>

8. 本轮重点观察项（对照第 3 部分「六」三方选型表，只填数值；压缩率差单位为百分点）
- E4M3 tensor：压缩率 (%) AdaCode / PivCo / FSE <...> / <...> / <...>；FSE−PivCo <...>，FSE−AdaCode <...>
- E4M3 tensor：online enc MB/s AdaCode / PivCo / FSE <...> / <...> / <...>，FSE/PivCo <...> ×；reuse enc MB/s <...> / <...> / <...>，FSE/PivCo <...> ×；decode MB/s（online 行）<...> / <...> / <...>，FSE/PivCo <...> ×
- E4M3 token：压缩率 (%) AdaCode / PivCo / FSE <...> / <...> / <...>；FSE−PivCo <...>，FSE−AdaCode <...>
- E4M3 token：online enc MB/s AdaCode / PivCo / FSE <...> / <...> / <...>，FSE/PivCo <...> ×；reuse enc MB/s <...> / <...> / <...>，FSE/PivCo <...> ×；decode MB/s（online 行）<...> / <...> / <...>，FSE/PivCo <...> ×
- BF16（离线）：压缩率 (%) AdaCode / PivCo / FSE <...> / <...> / <...>；FSE−PivCo <...>，FSE−AdaCode <...>
- BF16（离线）：online enc MB/s AdaCode / PivCo / FSE <...> / <...> / <...>，FSE/PivCo <...> ×；reuse enc MB/s <...> / <...> / <...>，FSE/PivCo <...> ×；decode MB/s（online 行）<...> / <...> / <...>，FSE/PivCo <...> ×
- FSE encode cycles/byte 与 instr/byte（online encode）：BF16 <... / ...>；E4M3 tensor <... / ...>；E4M3 token <... / ...>；同组 PivCo <...>

9. 异常：<无 | 简短报错文字>
````
