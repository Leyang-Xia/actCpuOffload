# BF16 / FP8 AdaCode 与 PivCo-Huffman 鲲鹏对比交接

> **使用说明**：本文件用于把当前 C++ 编解码对比交给内网，在鲲鹏上复测。
> 1. **执行任务**：按第 1 部分的目标与执行步骤运行；
> 2. **回传结果**：按第 3 部分的回传模板填写，连同原始 CSV / JSON 一起回传。
>
> 本文测量的是 C++ 实现的压缩率和编解码吞吐，覆盖 BF16、FP8 E4M3FN、FP8 E5M2，以及 AdaCode 与 PivCo-Huffman。不涉及训练接入、步时或显存/内存测量。
>
> 本地 Apple M5 上的数字只来自合成分布，不是真实激活。鲲鹏结论以你们实际跑到的数据和机器为准。

---

## 第 1 部分：任务指令与操作红线

### 一、目标

在鲲鹏（aarch64，ARM64-NEON）上，用与本地 Apple M5 **同一套 C++ 代码、同一套命令口径**，回答三件事：

1. 合成分布上，优化后的 FP8 AdaCode 相对同机 PivCo-Huffman 的压缩率和吞吐是什么关系；BF16 两侧一并测，便于和 M5 合成结果对照，但不要和 M5 的吞吐数字混在一张表里下结论。
2. 如果内网仍有上次的真实 FP8 E4M3 激活（`act_dump_fp8`），在这些真实文件上同时测 AdaCode 和 PivCo 的压缩率与吞吐。上次鲲鹏只测了 Python 版 FP8 AdaCode 的压缩率，没有测 C++ 吞吐，也没有测 PivCo。
3. 核对优化后的 FP8 AdaCode 线格式没有改变压缩结果：同一输入上，压缩率只由 `comp_bytes` 和 `raw_bytes` 决定。

前次鲲鹏运行：`4d341bf` 暴露 BF16 AdaCode 旧 `WorkerPool` 每次 `run()` 调用 `notify_all`、唤醒全部常驻线程（鲲鹏上 191 个）导致 BF16 4T 退化；`1c9d25e` 复测确认该退化已由按 slot `notify_one` 修复关闭。本次复测目标是 `feat/codec-bf16-fp8-pivco` 最新提交，它在上述修复与 FP8 AdaCode 深度 ARM64-NEON 优化之外，新增 PivCo BF16/FP8 多线程优化；需确认优化后 PivCo 在鲲鹏上的 1T/4T 吞吐变化，以及 `comp_bytes` 与前次一致。本次鲲鹏复测同时覆盖最新的 BF16 AdaCode 编码优化（含 online 路径）与 PivCo 多线程优化。

对比口径需要事先写明：

- PivCo-Huffman 的核心熵编解码是原封未动的官方源码，vendor 自 `MarcinZukowski/pivco-huffman` 提交 `16b48fcfcbd5cd71d945eb48e2702eec398bb36b`，编译关闭 FSE（`PIVCO_FSE=OFF`），走纯 PH。外围的 BF16/FP8 字节拆分与合并、容器、raw fallback 和 `WorkerPool` 是本仓库的适配层。
- ARM64 上官方 NEON 原语覆盖核心编解码，直方图仍是上游的标量实现。CLI 应如实上报 `isa_pivco_prims` 为 `neon (histogram=scalar)`。
- PivCo 的核心熵编解码仍是纯 PH 官方实现；本轮 PivCo 多线程优化改的是本仓库的 BF16/FP8 PivCo 适配层（`native/src/pivco_bf16.cpp`、`native/src/pivco_fp8.cpp`）中的并行路径。回传时写明这一点。

### 二、代码版本

- 分支：`feat/codec-bf16-fp8-pivco`。
- 优化前的已推送基线是 `69c0cc2`。前次鲲鹏运行的 HEAD 是 `4d341bf68f30631aaaa6dcb5410575700de2ae53`，该次运行已暴露 BF16 AdaCode 旧线程池 `notify_all` 导致 4T 退化。
- 上次鲲鹏复测的 HEAD 是 `1c9d25ee6cdcc2db536cb0321d9331e2148f5b3a`。本次要测的是 `feat/codec-bf16-fp8-pivco` 最新提交，包含 PivCo BF16/FP8 多线程优化，并保留 FP8 AdaCode 深度 ARM64-NEON 优化与 BF16 AdaCode `WorkerPool` 按 slot `notify_one` 修复。拉取后以 `git rev-parse HEAD` 的实际值为准，并原样回传。
- 不要改用 `feat/ascend-mindspeed-mm-swapcore` 或其他分支。

```bash
git fetch origin feat/codec-bf16-fp8-pivco
git checkout feat/codec-bf16-fp8-pivco
git pull --ff-only origin feat/codec-bf16-fp8-pivco
git rev-parse HEAD
git status --porcelain
```

如果内网不能直接访问 GitHub，用已经包含该提交的仓库副本，并在回传里写明实际 HEAD。

### 三、方法说明

- **AdaCode**：利用浮点指数集中的先验，对指数做短码窗口编码；窗口外的异常单独保存。BF16 实现是 `native/src/adacode.cpp`，FP8 实现是 `native/src/adacode_fp8.cpp`。FP8 的符号和尾数作为 payload 原样保存，窗口只编码指数。
- **PivCo-Huffman**：把拆分后的字节当作 8-bit 符号做 Huffman 编码。压缩率通常更高，编码更重。
- **`online`**：每次编码前统计直方图并现场确定编码参数或码表。
- **`reuse`**：复用已经算好的编码参数或码表，跳过重新统计和建表，直接编码。解码仍按包头里的参数进行，所以同一输入上 `online` 与 `reuse` 的解码应接近。
- 线程：与本地 M5 矩阵一致，只测 `1` 和 `4`。鲲鹏核数更多，不要自行改成更多线程后和 4T 结果混报；如需加测其他线程数，单独成表并写明线程数。

### 四、压缩率与吞吐口径

- 压缩率唯一公式：`压缩率 = (1 - 压后大小 / 压前大小) × 100%`。
- 无压缩为 `0.00%`，压后比压前大为膨胀，记负值。
- 压后大小是编码器输出的完整字节数，包含 header、码表、块表、payload、padding 和 raw fallback 头。
- 不要使用压前/压后倍率，也不要把压后/压前的剩余占比称作压缩率。CSV 里的字段名 `compression_ratio_pct` 实际存放的是上述百分比，回传时仍称为压缩率，并用 `raw_bytes`、`comp_bytes` 复算。
- 吞吐 = `原始字节 / 中位数耗时`，单位 `MB/s`，按 `10^6` B/s。加速比只用于吞吐或耗时，不用于压缩率。
- 计时参数与本地归档一致：`--warmup 5 --repeats 30`，取中位数。

### 五、输入约定

合成数据由 `codec_bench_cli` 自己生成，分布为：

| `--dist` | 含义 |
|---|---|
| `gaussian` | 默认正态 |
| `zero_heavy` | 高零值集中 / 双峰 |
| `uniform` | 随机均匀，用于确认 raw fallback |

真实文件用 `--input <path>`。该选项要求同时指定单个 `--dtype`（`bf16`、`e4m3` 或 `e5m2`），不能用 `--dtype all`。

| `--dtype` | `--input` 文件内容 |
|---|---|
| `bf16` | 无文件头的原始 BF16 字节，小端，每元素 2 字节。文件字节数必须是 2 的倍数 |
| `e4m3` | 无文件头的原始 E4M3（`float8_e4m3fn`）字节，每元素 1 字节 |
| `e5m2` | 无文件头的原始 E5M2 字节，每元素 1 字节 |

上次内网真实 FP8 数据的约定（来自已归档的回传，本次若目录仍在则沿用）：

- 目录：`<内网数据根目录>/act_dump_fp8/act_dump_fp8/tensor` 与 `<内网数据根目录>/act_dump_fp8/act_dump_fp8/token`。
- 内容：e4m3fn 原始小端字节，无文件头，C 顺序，后缀 `.fp8`。
- 范围：layer 0、rank 16–31，`shape=(274,1,2048)`，每个文件 `numel=561152`，每个子集 128 个张量。
- `tensor/` 是 per-tensor scale 导出，`token/` 是 per-token scale 导出。两者是同一批 128 个张量的两种量化导出，不是两组独立样本。
- 只读取 `.fp8` 数据文件。同目录的 `.json` 是元数据，不要当作激活字节送进 `--input`。
- 运行前确认目录里的 `.fp8` 全部是 E4M3。`--dtype` 填错不会必然报错，但结果无效。
- 不要把 BF16 文件按 `e4m3` 读取，也不要把 E5M2 文件按 `e4m3` 读取。

`codec_bench_cli` 一次只接受一个 `--input` 文件。多个真实张量要逐个文件运行，不要把多个文件拼成一个再测，除非回传里写明拼接规则。

### 六、执行步骤

所有命令都在仓库根目录执行。鲲鹏结果写到 `results/kunpeng_bf16_fp8_compare/`，**不要写入或覆盖** `benchmarks/neon_bf16_fp8_compare/`。后者是 Apple M5 的归档；`benchmarks/neon_bf16_fp8_compare/run_and_verify.py` 会覆盖该目录，鲲鹏上不要运行这个脚本。

**Step 0：确认代码版本、架构和编译器**

```bash
git rev-parse HEAD
git status --porcelain
uname -m
lscpu
cmake --version
c++ --version
nproc
```

预期 `uname -m` 为 `aarch64`。如果不是 aarch64，停止并回传，不要改编译选项去模拟 NEON。

**Step 1：构建**

```bash
cmake -S native -B native/build-kunpeng -DCMAKE_BUILD_TYPE=Release
cmake --build native/build-kunpeng -j"$(nproc)"
```

不要打开 `ACT_CODEC_FORCE_SCALAR`。

**Step 2：正确性自检**

```bash
ctest --test-dir native/build-kunpeng --output-on-failure
TEST_FP8_CODECS_BIN=$PWD/native/build-kunpeng/test_fp8_codecs python3 tests/test_fp8_adacode_interop.py
```

互操作脚本默认只查找 `native/build-arm64` 与 `native/build` 下的 `test_fp8_codecs`，鲲鹏构建目录是 `native/build-kunpeng`，因此用 `TEST_FP8_CODECS_BIN` 显式指定。

预期 `ctest` 全部通过，互操作测试全部通过。失败时保留完整输出并回传，不要修改编码器绕过。

**Step 3：合成数据，与 M5 相同的 432 组矩阵**

```bash
mkdir -p results/kunpeng_bf16_fp8_compare/synth
for dist in gaussian zero_heavy uniform; do
  for size in 8192 65536 262144 1048576 4194304 8388608; do
    ./native/build-kunpeng/codec_bench_cli \
      --dtype all --algo all --mode all --threads 1,4 \
      --size "$size" --dist "$dist" \
      --warmup 5 --repeats 30 --format csv \
      > "results/kunpeng_bf16_fp8_compare/synth/${dist}_${size}.csv"
  done
done
```

每条命令产出 24 行数据（不含表头）：3 种 dtype × 2 种算法 × 2 种模式 × 2 种线程。18 条命令合计 432 行。

抽查 ISA：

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

如果 ISA 落成 `Scalar`，说明没有编进 NEON，停止并回传编译输出，不要继续报吞吐。

**Step 4：真实 FP8 激活（目录存在时必做）**

先确认目录和格式，再逐文件测量。`tensor/` 与 `token/` 分开输出。

```bash
mkdir -p results/kunpeng_bf16_fp8_compare/real_e4m3_tensor
mkdir -p results/kunpeng_bf16_fp8_compare/real_e4m3_token

# 运行前人工确认：下面列出的应是 .fp8 数据文件，且元数据标明 e4m3fn
ls <内网数据根目录>/act_dump_fp8/act_dump_fp8/tensor
ls <内网数据根目录>/act_dump_fp8/act_dump_fp8/token

for f in <内网数据根目录>/act_dump_fp8/act_dump_fp8/tensor/*.fp8; do
  base=$(basename "$f" .fp8)
  ./native/build-kunpeng/codec_bench_cli \
    --input "$f" --dtype e4m3 --algo all --mode all --threads 1,4 \
    --warmup 5 --repeats 30 --format csv \
    > "results/kunpeng_bf16_fp8_compare/real_e4m3_tensor/${base}.csv"
done

for f in <内网数据根目录>/act_dump_fp8/act_dump_fp8/token/*.fp8; do
  base=$(basename "$f" .fp8)
  ./native/build-kunpeng/codec_bench_cli \
    --input "$f" --dtype e4m3 --algo all --mode all --threads 1,4 \
    --warmup 5 --repeats 30 --format csv \
    > "results/kunpeng_bf16_fp8_compare/real_e4m3_token/${base}.csv"
done
```

每个文件的 CSV 含 8 行：2 种算法 × 2 种模式 × 2 种线程。128 个文件则每个子集 1024 行。

如果真实目录不存在，Step 4 记为未执行，并在回传中写明原因。不要用合成数据冒充真实激活。

如果内网另有 BF16 或 E5M2 真实激活，可以按同样方式加测，但必须单独指定正确的 `--dtype`，并单独成表。

**Step 5：检查输出**

- 每一行都有 `roundtrip_ok`。出现 `false` 时保留该文件和完整输出并回传。
- 用 `raw_bytes` 和 `comp_bytes` 复算 `压缩率 = (1 - comp_bytes / raw_bytes) × 100%`，与 `compression_ratio_pct` 对照。
- 合成 `uniform` 应走 raw fallback：压后为压前加固定头开销，压缩率为很小的负值。
- 记录机器型号、核数、内存、编译器版本和是否绑核。不要把鲲鹏吞吐和 Apple M5 吞吐放进同一张对比表后直接说谁更快；跨平台只比较压缩率是否一致，吞吐各自在本机内比较 AdaCode 与 PivCo。

### 七、操作红线

1. 不要修改 `native/src/`、`native/include/`、`native/third_party/pivco_huffman/` 或 `native/bench/codec_bench_cli.cpp`。失败时保留原始输出并回传。
2. 不要修改或覆盖 `benchmarks/neon_bf16_fp8_compare/`、`benchmarks/pivco_mt_opt_full_avx2/`、`docs/reports/fp8_adacode_intranet_results.md`、`docs/reports/fp8_adacode_intranet_handoff.md`。
3. 压缩率一律按 `压缩率 = (1 - 压后大小 / 压前大小) × 100%` 报告，不要换算成倍率。
4. 不要把本地 M5 合成结果当作真实激活的结论，也不要把鲲鹏合成结果当作真实激活的结论。
5. 不要为了得到更好的压缩率或吞吐而丢弃文件、截断 tensor 或只挑部分 tensor。如需抽样，写明抽样规则。
6. 真实 FP8 输入必须确认是 E4M3 还是 E5M2。按目录收集文件时只取 `.fp8`，并先确认这些文件的格式一致。
7. 对照表用「实验组」作行，带「配置说明」列，指标横排。不要把合成分布、真实 FP8、BF16 真实数据混在同一张表里。
8. 不要加入「相邻两个 FP8 字节拼成 `uint16` 再跑 BF16 AdaCode」的对照。
9. 回传时写明 PivCo 是官方原版纯 PH，AdaCode FP8 是本轮深度优化后的实现。

---

## 第 2 部分：本地 Apple M5 合成结果（仅供环境自检对照）

数据：`codec_bench_cli` 生成的合成分布，Apple M5（arm64），`--warmup 5 --repeats 30`。**这是合成数据，不是真实激活，也不是鲲鹏实测。** 鲲鹏的绝对吞吐不必等于下表；同一合成输入上的压缩率应一致，因为线格式不随机器改变。吞吐只用来看数量级和相对关系是否离谱。

下表压缩率按 `压缩率 = (1 - 压后大小 / 压前大小) × 100%`。吞吐单位为 `MB/s`。

### 2.1 1 MiB 合成 `gaussian`

| 实验组 | 配置说明 | 压缩率 | AdaCode 编码 (MB/s) | PivCo 编码 (MB/s) | AdaCode 解码 (MB/s) | PivCo 解码 (MB/s) |
|---|---|---|---|---|---|---|
| BF16 online 1T | Apple M5 NEON，合成 gaussian，1 MiB，online，1T | 29.81% | 4885.14 | 3174.70 | 17911.67 | 17561.73 |
| BF16 online 4T | Apple M5 NEON，合成 gaussian，1 MiB，online，4T | 29.81% | 8308.32 | 4465.19 | 22753.83 | 37815.14 |
| BF16 reuse 1T | Apple M5 NEON，合成 gaussian，1 MiB，reuse，1T | 29.81% | 14372.32 | 3260.66 | 17937.10 | 17610.99 |
| BF16 reuse 4T | Apple M5 NEON，合成 gaussian，1 MiB，reuse，4T | 29.81% | 20954.13 | 4552.43 | 22712.92 | 37986.38 |
| FP8 E4M3FN online 1T | Apple M5 NEON，合成 gaussian，1 MiB，online，1T，FP8 AdaCode 优化后 | 12.44% | 5087.6 | 1764.5 | 10677.1 | 8476.2 |
| FP8 E4M3FN online 4T | Apple M5 NEON，合成 gaussian，1 MiB，online，4T，FP8 AdaCode 优化后 | 12.44% | 12700.3 | 2428.7 | 25837.5 | 20936.8 |
| FP8 E4M3FN reuse 1T | Apple M5 NEON，合成 gaussian，1 MiB，reuse，1T，FP8 AdaCode 优化后 | 12.44% | 11066.8 | 1762.9 | 10835.7 | 8487.6 |
| FP8 E4M3FN reuse 4T | Apple M5 NEON，合成 gaussian，1 MiB，reuse，4T，FP8 AdaCode 优化后 | 12.44% | 25317.8 | 2434.4 | 26242.0 | 21769.6 |
| FP8 E5M2 online 1T | Apple M5 NEON，合成 gaussian，1 MiB，online，1T，FP8 AdaCode 优化后 | 23.03% | 4403.9 | 1779.6 | 8264.6 | 7746.9 |
| FP8 E5M2 online 4T | Apple M5 NEON，合成 gaussian，1 MiB，online，4T，FP8 AdaCode 优化后 | 23.03% | 11823.3 | 2444.7 | 22201.7 | 19007.5 |
| FP8 E5M2 reuse 1T | Apple M5 NEON，合成 gaussian，1 MiB，reuse，1T，FP8 AdaCode 优化后 | 23.03% | 8397.0 | 1774.0 | 8444.9 | 7739.8 |
| FP8 E5M2 reuse 4T | Apple M5 NEON，合成 gaussian，1 MiB，reuse，4T，FP8 AdaCode 优化后 | 23.03% | 22764.2 | 2447.4 | 22182.2 | 19079.2 |

上表「压缩率」列是该行 AdaCode 的压缩率。同一 1 MiB 合成 gaussian 上，BF16 的 PivCo 压缩率为 33.72%，FP8 E4M3FN 的 PivCo 压缩率为 17.88%，FP8 E5M2 的 PivCo 压缩率为 29.99%。这些数字由归档 CSV 的 `raw_bytes` 和 `comp_bytes` 按 `压缩率 = (1 - 压后大小 / 压前大小) × 100%` 复算，并与 `docs/reports/bf16_fp8_adacode_pivco_report.md` 第 4 节一致。

### 2.2 上次鲲鹏真实 FP8 压缩率（Python AdaCode，仅压缩率）

来源：`docs/reports/fp8_adacode_intranet_results.md`。节点为 Kunpeng-920 / aarch64 / 192 核。实现是 Python 参考实现，不是本次 C++ NEON 实现，也没有 PivCo 对照。只用于核对真实 E4M3 压缩率的数量级。

| 实验组 | 配置说明 | 元素数 | FP8 指数窗口最优压缩率 |
|---|---|---|---|
| tensor/ 子集 | 原始 E4M3，per-tensor scale 导出，128 张量，按字节加权，不含 scale | 71,827,456 | 10.31% |
| token/ 子集 | 原始 E4M3，per-token scale 导出，128 张量，按字节加权，不含 scale | 71,827,456 | 9.73% |

C++ AdaCode 与当时 Python 实现若线格式一致，同一文件的压缩率应接近；若不一致，回传两边的 `comp_bytes`，不要改代码去对齐。

---

## 第 3 部分：回传模板

请逐项填写；未执行或无法获取的项填 `N/A`，不要删减栏目。

````markdown
# BF16 / FP8 AdaCode 与 PivCo-Huffman 鲲鹏对比回传

## 1. 状态
- 当前状态：SUCCESS | BLOCKED | FAILED | PARTIAL
- 执行时间与节点：<YYYY-MM-DD HH:MM> / <hostname>

## 2. 代码与环境
- 分支：<...>
- git HEAD：<git rev-parse HEAD>
- git status --porcelain 输出：<原文>
- uname -m：<...>
- CPU 型号、核数、内存：<...>
- NUMA 节点数，以及是否绑核：<...>
- cmake / 编译器版本：<...>
- 构建目录与构建命令：<...>

## 3. 实际执行命令
```bash
<原样粘贴实际执行的命令>
```

## 4. 正确性自检
- ctest：PASS | FAIL，<通过数/总数>
- python3 tests/test_fp8_adacode_interop.py：PASS | FAIL
- ISA：isa_adacode_simd=<...>；isa_e5m2_pack3=<...>；isa_pivco_split_merge=<...>；isa_pivco_prims=<...>

## 5. 合成数据结果
- 行数：<应为 432>
- roundtrip：PASS | FAIL
- 原始 CSV 目录：results/kunpeng_bf16_fp8_compare/synth/

| 实验组 | 配置说明 | 压缩率 | AdaCode 编码 (MB/s) | PivCo 编码 (MB/s) | AdaCode 解码 (MB/s) | PivCo 解码 (MB/s) |
|---|---|---|---|---|---|---|
| <dtype> <dist> <size> <mode> <threads> | 鲲鹏 ARM64-NEON，<dist>，<size>，<mode>，<threads> | <..%> | <...> | <...> | <...> | <...> |

至少给出 1 MiB 与 8 MiB 的 gaussian、zero_heavy、uniform，覆盖 bf16 / e4m3 / e5m2、online / reuse、1T / 4T。其余尺寸可以只附 CSV。

## 6. 真实激活结果
- 是否执行：是 | 否，原因：<...>
- 数据目录：<...>
- 文件数、dtype、shape、每个文件元素数：<...>
- tensor/ 与 token/ 是否分开：<...>
- roundtrip：PASS | FAIL

| 实验组 | 配置说明 | 文件数 | 元素数 | AdaCode 压缩率 | PivCo 压缩率 | AdaCode 编码 (MB/s) | PivCo 编码 (MB/s) | AdaCode 解码 (MB/s) | PivCo 解码 (MB/s) |
|---|---|---|---|---|---|---|---|---|---|
| <tensor 或 token> <mode> <threads> | 鲲鹏，真实 E4M3，<scale 模式>，<mode>，<threads>；压缩率按字节加权 | <...> | <...> | <..%> | <..%> | <...> | <...> | <...> | <...> |

按字节加权的压缩率 = `(1 - 各文件 comp_bytes 之和 / 各文件 raw_bytes 之和) × 100%`。吞吐如做汇总，写明是按字节加权还是逐文件中位数，不要混用。

## 7. 与本地对照时的差异
- 同一合成输入上，压缩率是否与第 2 部分一致：<...>
- 真实 E4M3 的 AdaCode 压缩率与上次 Python 结果（tensor/ 10.31%，token/ 9.73%）是否接近：<...>
- 其他差异：<...>

## 8. 异常与问题
- <没有则填 无>
````
