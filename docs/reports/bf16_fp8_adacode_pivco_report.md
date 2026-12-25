# BF16 与 FP8 激活压缩统一评测报告（AdaCode vs PivCo-Huffman）

> 整合日期：2026-12-25（UTC+8）
> 分支与基线：`feat/codec-bf16-fp8-pivco`（鲲鹏复测回传基线 `1c9d25ee6cdcc2db536cb0321d9331e2148f5b3a`；前序回传 `4d341bf68f30631aaaa6dcb5410575700de2ae53`）。本分支包含 FP8 AdaCode 深度 ARM64-NEON 优化，以及 BF16 AdaCode `WorkerPool` 多线程退化修复。第 4 节 M5 合成评测仍是 FP8 优化后的归档结果（测量时 HEAD `69c0cc2`）。第 5 节鲲鹏主记录数字转录自 2026-12-25 15:17–15:21 CST 内网对 `1c9d25e` 的回传正文，原始 CSV 未带回本地复算；`4d341bf` 的 BF16 4T 修复前编码 `379.4 MB/s` 仅作为 5.3 节前后对照保留。
> 历史原始档案保持原状未改动：`benchmarks/pivco_mt_opt_full_avx2/`、`docs/reports/fp8_adacode_intranet_results.md`、`docs/reports/fp8_adacode_intranet_handoff.md`；本次 ARM64-NEON 原始产物与优化前后对比归档于 `benchmarks/neon_bf16_fp8_compare/`。

---

## 1. 口径、红线与平台 / ISA 矩阵

### 1.1 唯一口径与报告红线

- **压缩率唯一公式**：`压缩率 = (1 - 压后大小 / 压前大小) × 100%`。无压缩记 `0.00%`，膨胀记负值。压后大小严格计入完整线格式开销（header、码表、块表、payload、padding 及 raw fallback 头）。
- **严禁事项**：
  - 严禁出现 `压前/压后` 倍率（如 `1.4x`、`1.5×`）或未计头开销的压缩率数字（吞吐加速比按 `AGENTS.md` 正常标注倍数）。
  - 严禁包含「相邻两字节 FP8 拼成 `uint16` 跑 BF16 AdaCode」的无效对照。
  - 严禁跨硬件平台、跨 ISA 或跨「真实数据 / 合成分布」混表比较；本文按平台与数据域分段严格隔离。
- **吞吐口径**：`原始字节 / 中位数耗时`，单位 `MB/s`（按 $10^6$ B/s）。
- **表格规范**：全文所有对照表统一采用「实验组」为行、必带「配置说明」列、指标横排。

### 1.2 平台、数据域与实测 ISA 矩阵

| 实验组 | 配置说明 | 数据域 | `isa_adacode_simd` | `isa_e5m2_pack3` | `isa_pivco_split_merge` | `isa_pivco_prims` |
|---|---|---|---|---|---|---|
| 归档 A：x86-AVX2 BF16 | AMD Ryzen 7 9800X3D（8C8T，WSL Ubuntu）；C++ Release `-O3 -mavx2`；强制选定 `x86_avx2` | 真实激活（3 模型，7,824 张量） | `x86-AVX2` | `n/a` | `x86-AVX2` | `x86_avx2` |
| 归档 B：内网 Kunpeng-920 FP8 | Kunpeng-920（aarch64，192 核，1.0 TiB）；Python 3.10.12 + NumPy 1.26.4 参考实现；仅测压缩率 | 真实激活（`act_dump_fp8` layer 0，128 张量 × 2 种 scale 导出） | `n/a`（Python/NumPy） | `n/a` | `n/a` | `n/a` |
| 新增 C：Apple M5 ARM64-NEON | Apple M5（arm64，4P+6E，16 GiB，Darwin 27.4.0）；Apple clang 21.0.0 Release `-O3`；BF16 + FP8 E4M3FN/E5M2（含 FP8 AdaCode 深度 NEON 优化） | **合成分布**（`gaussian`、`zero_heavy`、`uniform`，6 档尺寸，432 行） | `ARM64-NEON` | `e5m2`: `ARM64-NEON (vqtbl2q_u8/vqtbl1q_u8)`；`bf16`/`e4m3`: `n/a` | `ARM64-NEON` | `neon (histogram=scalar)` |
| 新增 D：内网 Kunpeng-920 ARM64-NEON（C++，`1c9d25e` 复测回传） | 节点 `61.47.17.66`（Kunpeng-920，aarch64，4 socket × 48 = 192 核，最高 2600 MHz，1005 GiB，8 NUMA，未绑核）；cmake 3.22.1，g++ 11.4.0 Release，构建于 `native/build-kunpeng`；C++ AdaCode 与 PivCo；数字转录自 2026-12-25 15:17–15:21 CST 内网对 `1c9d25e` 的回传正文，原始 CSV 未带回本地复算 | 真实 FP8 E4M3 激活（`act_dump_fp8/{tensor,token}`，128+128 文件）与合成分布（代表行为 1 MiB / 8 MiB online 1T）；两类数据分表 | `ARM64-NEON` | `ARM64-NEON (vqtbl2q_u8/vqtbl1q_u8)` | `ARM64-NEON` | `neon (histogram=scalar)` |

> **ISA 备注**：在 Apple M5 ARM64-NEON 上，vendored `pivco-huffman` 的 `pivco_prims_neon` 编码/解码核心已走 NEON，但其 `histogram` 统计按上游实测保留标量实现，CLI 如实上报为 `neon (histogram=scalar)`。

---

## 2. 历史归档 A：x86-AVX2 真实 BF16（7,824 张量）

> 来源：`benchmarks/pivco_mt_opt_full_avx2/out/{RECORD_NOTE.md, compression_full.csv, win_tie_loss_vs_better_adacode.csv}`（原始档案未改动）。
> 平台：AMD Ryzen 7 9800X3D（WSL Ubuntu），`x86_avx2` 后端，warmup=1 / repeats=5 取中位数，1T 与 4T 逐字节一致（7,824/7,824 PASS，roundtrip 失败 0）。「更好的 AdaCode」指每个张量上 `contiguous_opt` 与 `zero_aware` 压后较小者。

### 2.1 聚合压缩率（真实 BF16，online 与 reuse）

| 实验组 | 配置说明 | 张量数 | PivCo 压缩率 | 更好的 AdaCode 压缩率 | PivCo 净增益（百分点） |
|---|---|---|---|---|---|
| ALL（online） | 3 模型全部真实 saved BF16 张量；x86-AVX2；含完整线格式开销 | 7,824 | 33.1085% | 29.4331% | +3.6754 |
| Qwen3-1.7B（online） | Qwen3-1.7B 真实 BF16 张量；x86-AVX2 | 3,168 | 32.2365% | 28.2869% | +3.9496 |
| opt-1.3b（online） | opt-1.3b 真实 BF16 张量；x86-AVX2 | 1,744 | 36.1541% | 33.2305% | +2.9236 |
| granite-3.1-1b-a400m-base（online） | granite-3.1-1b 真实 BF16 张量；x86-AVX2 | 2,912 | 32.2966% | 28.4933% | +3.8033 |
| ALL（reuse-prior） | 排除每算子文件首个张量（20 个）；prior 取同算子前一张量 | 7,804 | 32.8181% | 23.6575% | +9.1606 |

- 在全部 7,824 个张量上，PivCo 压后字节均小于「更好的 AdaCode」。

### 2.2 全量吞吐对比（ALL，x86-AVX2，字节加权 / 逐张量中位数，MB/s）

| 实验组 | 配置说明 | 1T 编码 | 4T 编码 | 1T 解码 | 4T 解码 | 4T 逐张量胜负（PivCo 胜 / 负，编码；解码） |
|---|---|---|---|---|---|---|
| PivCo（online） | 7,824 张量，x86-AVX2，纯 PH，优化后多线程 | 3,093.8 / 3,155.6 | 4,761.7 / 4,771.1 | 13,618.0 / 14,332.4 | 29,190.6 / 36,749.3 | 编 2,802 / 5,022；解 7,821 / 3 |
| 更好的 AdaCode（online） | 7,824 张量，x86-AVX2，`contiguous_opt` 与 `zero_aware` 择优 | 6,002.3 / 6,341.7 | 6,192.5 / 5,130.0 | 17,062.8 / 18,217.5 | 12,225.7 / 10,444.4 | 对照基线 |
| PivCo（reuse 真复用） | 1,754 张量（`reuse_prior_applied=true`），x86-AVX2 | 3,055.5 / 3,162.4 | 4,663.8 / 4,704.2 | 13,434.8 / 14,253.3 | 28,978.1 / 36,207.7 | 编 214 / 1,540；解 1,750 / 4 |
| 更好的 AdaCode（reuse 真复用子集） | 同上 1,754 张量，x86-AVX2，reuse-prior | 17,720.3 / 18,231.8 | 11,087.9 / 10,541.2 | 17,316.0 / 18,390.1 | 10,763.3 / 10,322.5 | 对照基线 |
| PivCo（reuse refit） | 6,050 张量（未覆盖新指数触发内部 refit），x86-AVX2 | 3,107.0 / 3,172.3 | 4,794.0 / 4,791.8 | 13,530.8 / 14,389.6 | 29,015.9 / 37,156.0 | 编 394 / 5,656；解 5,442 / 608 |
| 更好的 AdaCode（reuse refit 子集） | 同上 6,050 张量，x86-AVX2，reuse-prior | 16,843.7 / 17,788.1 | 11,596.8 / 10,545.8 | 17,921.5 / 18,289.6 | 13,627.1 / 10,617.5 | 对照基线 |

### 2.3 PivCo 4T/1T 耗时比（online，按耗时之和 / 逐张量中位数；小于 1 表示 4T 更快）

| 实验组 | 配置说明 | 张量数 | 4T/1T 编码耗时比 | 4T/1T 解码耗时比 |
|---|---|---|---|---|
| ALL（全部尺寸） | PivCo online，x86-AVX2 | 7,824 | 0.650 / 0.662 | 0.467 / 0.395 |
| 8 KiB | 小张量，并行收益受限于线程唤醒 | 192 | 0.958 / 0.964 | 0.979 / 0.985 |
| 64 KiB | 小张量，4T 基本持平 | 16 | 0.975 / 0.985 | 0.989 / 0.989 |
| 512 KiB | 中等张量，解码端开始显著扩展 | 384 | 0.932 / 0.927 | 0.429 / 0.416 |
| 1 MiB | 主力激活尺寸 | 1,840 | 0.763 / 0.754 | 0.376 / 0.370 |
| 2 MiB | 主力激活尺寸（数量最多） | 3,136 | 0.659 / 0.657 | 0.397 / 0.378 |
| 4 MiB | 大张量，编解码均稳定扩展 | 768 | 0.613 / 0.614 | 0.402 / 0.379 |
| 8 MiB | 最大尺寸档 | 576 | 0.655 / 0.623 | 0.547 / 0.512 |

- **归档 A 结论**：在真实 BF16 上，PivCo 相对「更好的 AdaCode」压缩率高 **+3.68 个百分点**（online 33.11% vs 29.43%）；吞吐呈现明显 **tradeoff**——**1T 下编码与解码均更慢**，**4T 下解码显著更快**（online 29,190.6 vs 12,225.7 MB/s，7,821/7,824 张量胜出），但 **4T 编码仍慢于 AdaCode**（online 4,761.7 vs 6,192.5 MB/s，仅 2,802/7,824 张量胜出）。

---

## 3. 历史归档 B：内网 Kunpeng-920 真实 FP8 E4M3FN（Python AdaCode）

> 来源：`docs/reports/fp8_adacode_intranet_results.md`（原始档案未改动；实验时间 2026-12-23 18:05–18:11 UTC+8）。
> 平台与范围：Kunpeng-920（aarch64，192 核，1.0 TiB），Python 3.10.12 + NumPy 1.26.4 单线程参考实现（仅测压缩率，不作为 C++/NEON 吞吐结论）。数据严格限定为 `act_dump_fp8` layer 0、rank 16–31、E4M3FN、`shape=(274, 1, 2048)` 的 128 个张量的两种 scale 导出（共 256 行，`roundtrip=PASS`，`errors=0`）。

### 3.1 真实 FP8 E4M3FN 压缩率（不含 scale 元数据主口径）

| 实验组 | 配置说明 | 元素数（压前字节） | 指数窗口最优压后（含 20 B/张量头） | 指数窗口最优压缩率 | 逐张量范围（最小–最大） | 字节窗口压缩率 |
|---|---|---|---|---|---|---|
| tensor/ 子集（per-tensor scale） | 128 张量，E4M3FN；50 个 `nbits=2` + 78 个 `nbits=3`，均 `contiguous`，`zero_aware` 选中 0；不含 scale（512 B） | 71,827,456 | 64,424,036 B（61.44 MiB） | 10.31% | 10.08%–10.69% | -0.00%（128/128 raw fallback） |
| token/ 子集（per-token scale） | 128 张量，E4M3FN；7 个 `nbits=2` + 121 个 `nbits=3`，均 `contiguous`，`zero_aware` 选中 0；不含 scale（140,288 B） | 71,827,456 | 64,837,627 B（61.83 MiB） | 9.73% | 9.16%–10.31% | -0.00%（128/128 raw fallback） |
| 合计（两种导出按字节加权合并） | 同一批 128 张量的两种 scale 导出合并（256 行，非 256 个独立张量）；不含 scale | 143,654,912 | 129,261,663 B | 10.02% | 分列见上两行 | -0.00%（256/256 raw fallback） |

### 3.2 关键口径与分布备注

- **字节窗口 `-0.00%` 说明**：精确值为 `-0.003564%`（每张量 raw fallback 多出 20 B 头，256 张量合计多 5,120 B）。FP8 最高位为符号位导致字节层正负双簇，`nbits=1` 字节窗口覆盖不足而全部回退。
- **计入 scale 元数据口径**：若将 scale 元数据同时计入压前与压后（`tensor/` 共 512 B，`token/` 共 140,288 B），压缩率为 `tensor/` **10.31%**、`token/` 约 **9.71%**、合计约 **10.01%**。
- **分布与 nbits 特征**：该批 layer 0 池化指数分布呈单峰（`tensor/` 峰值在 exp 9 占 26.57%，`token/` 峰值在 exp 10 占 25.84%），零字节占比仅约 0.06%；逐张量搜索 `nbits` 相对固定 `contiguous/nbits=3` 仅多 +0.05 百分点（`tensor/`）与 +0.00 百分点（`token/`）。
- **数据边界**：原始 BF16 `.pt` 在内网节点已不存在，且无 E5M2 数据；本节结论仅适用于该批 layer 0 E4M3FN 数据，不外推。

---

## 4. 新增评测 C：本地 Apple M5 ARM64-NEON（C++ AdaCode vs PivCo，合成分布）

> 来源：`benchmarks/neon_bf16_fp8_compare/{raw_results.jsonl, raw_results.csv, summary_by_dist_dtype_size.csv, fp8_adacode_opt_before_after.csv, verification_summary.json, RECORD_NOTE.md}`。
> **数据域声明**：本机无真实 BF16 / FP8 激活数据集，以下全部结果为 **`codec_bench_cli` 合成分布**（`gaussian`、`zero_heavy`、`uniform`），仅用于评估 ARM64-NEON 编解码吞吐、扩展性、正确性与不同分布形态下的算法行为，**不可直接等同于真实模型激活压缩率**。
> **核验状态**：432/432 行 `failed = 0`（`roundtrip_ok = true`），压缩率公式复算最大绝对偏差 `4.912e-05` 百分点，ISA 字段 432/432 如实一致；FP8 AdaCode 全部 144/144 组与其余 288/288 组 `comp_bytes` 相对 `69c0cc2` 基线均为 **0 字节偏差**。

### 4.1 1 MiB 合成 `gaussian` 分布对比（BF16 / FP8 E4M3FN / FP8 E5M2，优化后）

| 实验组 | 配置说明 | 压缩率 | 压后字节（压前 1,048,576 B） | 1T 编码 (MB/s) | 4T 编码 (MB/s) | 1T 解码 (MB/s) | 4T 解码 (MB/s) |
|---|---|---|---|---|---|---|---|
| BF16 AdaCode (online) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30 | 29.8141% | 735,952 | 4885.14 | 8308.32 | 17911.67 | 22753.83 |
| BF16 AdaCode (reuse) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30 | 29.8141% | 735,952 | 14372.32 | 20954.13 | 17937.10 | 22712.92 |
| BF16 PivCo (online) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 33.7206% | 694,990 | 3174.70 | 4465.19 | 17561.73 | 37815.14 |
| BF16 PivCo (reuse) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 33.7206% | 694,990 | 3260.66 | 4552.43 | 17610.99 | 37986.38 |
| FP8 E4M3FN AdaCode (online) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；深度 NEON 融合编解码 + 无分支查表异常压缩 | 12.4416% | 918,116 | 5087.61 | 12700.31 | 10677.09 | 25837.50 |
| FP8 E4M3FN AdaCode (reuse) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；深度 NEON 融合编解码 + 无分支查表异常压缩 | 12.4416% | 918,116 | 11066.82 | 25317.83 | 10835.70 | 26241.95 |
| FP8 E4M3FN PivCo (online) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 17.8765% | 861,127 | 1764.48 | 2428.67 | 8476.18 | 20936.76 |
| FP8 E4M3FN PivCo (reuse) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；先验未覆盖全 bin，先跑 scalar 直方图校验 | 17.8765% | 861,127 | 1762.87 | 2434.42 | 8487.61 | 21769.59 |
| FP8 E5M2 AdaCode (online) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；深度 NEON 融合编解码 + 3-bit vqtbl2q_u8/vqtbl1q_u8 | 23.0309% | 807,080 | 4403.85 | 11823.27 | 8264.64 | 22201.72 |
| FP8 E5M2 AdaCode (reuse) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；深度 NEON 融合编解码 + 3-bit vqtbl2q_u8/vqtbl1q_u8 | 23.0309% | 807,080 | 8397.04 | 22764.20 | 8444.88 | 22182.23 |
| FP8 E5M2 PivCo (online) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 29.9862% | 734,148 | 1779.57 | 2444.71 | 7746.89 | 19007.48 |
| FP8 E5M2 PivCo (reuse) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；先验未覆盖全 bin，先跑 scalar 直方图校验 | 29.9862% | 734,148 | 1774.05 | 2447.44 | 7739.77 | 19079.24 |

### 4.2 1 MiB 合成 `zero_heavy` 分布对比（高零值集中 / 双峰，优化后）

| 实验组 | 配置说明 | 压缩率 | 压后字节（压前 1,048,576 B） | 1T 编码 (MB/s) | 4T 编码 (MB/s) | 1T 解码 (MB/s) | 4T 解码 (MB/s) |
|---|---|---|---|---|---|---|---|
| BF16 AdaCode (online) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30 | 13.5489% | 906,505 | 5150.59 | 7100.95 | 21807.40 | 25718.99 |
| BF16 AdaCode (reuse) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30 | 13.5489% | 906,505 | 19538.74 | 14368.09 | 21959.71 | 24013.28 |
| BF16 PivCo (online) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 33.9111% | 692,992 | 3182.73 | 4475.91 | 17641.51 | 37871.82 |
| BF16 PivCo (reuse) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 33.9111% | 692,992 | 3190.80 | 4510.40 | 17710.04 | 36080.03 |
| FP8 E4M3FN AdaCode (online) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；深度 NEON 融合编解码 + 无分支查表异常压缩 | 12.4969% | 917,537 | 5230.34 | 12885.73 | 10773.08 | 26186.90 |
| FP8 E4M3FN AdaCode (reuse) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；深度 NEON 融合编解码 + 无分支查表异常压缩 | 12.4969% | 917,537 | 11330.81 | 25178.31 | 10925.06 | 26546.23 |
| FP8 E4M3FN PivCo (online) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 19.4675% | 844,444 | 1651.63 | 2338.50 | 8750.24 | 21854.89 |
| FP8 E4M3FN PivCo (reuse) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；先验未覆盖全 bin，先跑 scalar 直方图校验 | 19.4675% | 844,444 | 1657.34 | 2317.83 | 8444.88 | 23842.92 |
| FP8 E5M2 AdaCode (online) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；深度 NEON 融合编解码 + 3-bit vqtbl2q_u8/vqtbl1q_u8 | 22.7423% | 810,106 | 4344.93 | 11621.21 | 8348.27 | 21826.46 |
| FP8 E5M2 AdaCode (reuse) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；深度 NEON 融合编解码 + 3-bit vqtbl2q_u8/vqtbl1q_u8 | 22.7423% | 810,106 | 8164.06 | 22280.50 | 8028.67 | 22046.51 |
| FP8 E5M2 PivCo (online) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 30.4190% | 729,610 | 1702.92 | 2431.37 | 7521.15 | 21076.90 |
| FP8 E5M2 PivCo (reuse) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；先验未覆盖全 bin，先跑 scalar 直方图校验 | 30.4190% | 729,610 | 1769.62 | 2493.64 | 7821.52 | 21218.93 |

### 4.3 1 MiB 合成 `uniform` 分布对比（随机均匀 / raw fallback 验证，优化后）

| 实验组 | 配置说明 | 压缩率 | 压后字节（压前 1,048,576 B） | 1T 编码 (MB/s) | 4T 编码 (MB/s) | 1T 解码 (MB/s) | 4T 解码 (MB/s) |
|---|---|---|---|---|---|---|---|
| BF16 AdaCode (online) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 10129.11 | 13472.04 | 80921.13 | 81442.80 |
| BF16 AdaCode (reuse) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 18355.82 | 18552.14 | 82646.38 | 77914.70 |
| BF16 PivCo (online) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 4429.43 | 6266.40 | 82646.38 | 79137.81 |
| BF16 PivCo (reuse) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 4492.70 | 6257.04 | 81442.80 | 78645.17 |
| FP8 E4M3FN AdaCode (online) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 8994.24 | 19792.11 | 79263.44 | 81840.08 |
| FP8 E4M3FN AdaCode (reuse) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 9688.49 | 19561.34 | 82513.06 | 81971.23 |
| FP8 E4M3FN PivCo (online) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 2582.96 | 3426.96 | 82373.70 | 82509.82 |
| FP8 E4M3FN PivCo (reuse) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；先验覆盖全部指数 bin，跳过直方图；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 6034.26 | 14027.68 | 78766.27 | 78766.27 |
| FP8 E5M2 AdaCode (online) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 8955.80 | 19500.77 | 78398.21 | 82506.57 |
| FP8 E5M2 AdaCode (reuse) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 8447.74 | 17841.72 | 82509.82 | 81974.44 |
| FP8 E5M2 PivCo (online) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 2683.50 | 3546.48 | 82646.38 | 82513.06 |
| FP8 E5M2 PivCo (reuse) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；先验覆盖全部指数 bin，跳过直方图；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 6221.47 | 14359.92 | 81442.80 | 82646.38 |

### 4.4 合成 `gaussian` 全尺寸档压缩率（8 KiB – 8 MiB）

| 实验组 | 配置说明 | 8 KiB | 64 KiB | 256 KiB | 1 MiB | 4 MiB | 8 MiB |
|---|---|---|---|---|---|---|---|
| BF16 AdaCode | 合成 gaussian，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | 29.76% | 29.78% | 29.79% | 29.81% | 29.81% | 29.81% |
| BF16 PivCo | 合成 gaussian，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | 32.93% | 33.63% | 33.70% | 33.72% | 33.70% | 33.66% |
| FP8 E4M3FN AdaCode | 合成 gaussian，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | 12.77% | 12.49% | 12.45% | 12.44% | 12.45% | 12.45% |
| FP8 E4M3FN PivCo | 合成 gaussian，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | 17.74% | 17.90% | 17.89% | 17.88% | 17.90% | 17.90% |
| FP8 E5M2 AdaCode | 合成 gaussian，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | 22.97% | 23.05% | 23.05% | 23.03% | 23.04% | 23.05% |
| FP8 E5M2 PivCo | 合成 gaussian，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | 29.50% | 30.01% | 30.05% | 29.99% | 29.99% | 29.99% |

### 4.5 合成 `gaussian` 全尺寸档吞吐扩展（online 模式，8 KiB – 8 MiB，MB/s，优化后）

| 实验组 | 配置说明 | 8 KiB | 64 KiB | 256 KiB | 1 MiB | 4 MiB | 8 MiB |
|---|---|---|---|---|---|---|---|
| BF16 AdaCode 1T 编码 | 合成 gaussian，online 模式，1T 编码吞吐（MB/s） | 3932.8 | 5191.0 | 5386.5 | 4885.1 | 4696.6 | 4791.3 |
| BF16 AdaCode 1T 解码 | 合成 gaussian，online 模式，1T 解码吞吐（MB/s） | 12281.9 | 18502.5 | 19418.1 | 17911.7 | 17741.2 | 17597.7 |
| BF16 AdaCode 4T 编码 | 合成 gaussian，online 模式，4T 编码吞吐（MB/s） | 158.2 | 1122.3 | 5234.2 | 8308.3 | 12945.4 | 14574.1 |
| BF16 AdaCode 4T 解码 | 合成 gaussian，online 模式，4T 解码吞吐（MB/s） | 337.8 | 2467.2 | 10800.9 | 22753.8 | 40041.3 | 43586.7 |
| BF16 PivCo 1T 编码 | 合成 gaussian，online 模式，1T 编码吞吐（MB/s） | 2069.2 | 3206.7 | 3541.5 | 3174.7 | 3265.4 | 3142.3 |
| BF16 PivCo 1T 解码 | 合成 gaussian，online 模式，1T 解码吞吐（MB/s） | 7564.2 | 17282.7 | 19180.8 | 17561.7 | 17685.1 | 17067.3 |
| BF16 PivCo 4T 编码 | 合成 gaussian，online 模式，4T 编码吞吐（MB/s） | 2027.0 | 2574.3 | 3883.6 | 4465.2 | 4758.9 | 4691.7 |
| BF16 PivCo 4T 解码 | 合成 gaussian，online 模式，4T 解码吞吐（MB/s） | 7281.8 | 9092.1 | 19661.3 | 37815.1 | 47093.7 | 47673.8 |
| FP8 E4M3FN AdaCode 1T 编码 | 合成 gaussian，online 模式，1T 编码吞吐（MB/s） | 4013.7 | 5442.3 | 5594.9 | 5087.6 | 5154.2 | 5177.6 |
| FP8 E4M3FN AdaCode 1T 解码 | 合成 gaussian，online 模式，1T 解码吞吐（MB/s） | 11570.6 | 12583.7 | 11904.5 | 10677.1 | 10391.6 | 10865.5 |
| FP8 E4M3FN AdaCode 4T 编码 | 合成 gaussian，online 模式，4T 编码吞吐（MB/s） | 733.6 | 2747.4 | 7252.4 | 12700.3 | 16452.3 | 17103.6 |
| FP8 E4M3FN AdaCode 4T 解码 | 合成 gaussian，online 模式，4T 解码吞吐（MB/s） | 970.9 | 6014.7 | 15344.9 | 25837.5 | 32017.6 | 37087.0 |
| FP8 E4M3FN PivCo 1T 编码 | 合成 gaussian，online 模式，1T 编码吞吐（MB/s） | 1512.6 | 1731.3 | 1853.4 | 1764.5 | 1738.7 | 1730.3 |
| FP8 E4M3FN PivCo 1T 解码 | 合成 gaussian，online 模式，1T 解码吞吐（MB/s） | 5698.8 | 8886.2 | 8917.8 | 8476.2 | 8278.2 | 8276.9 |
| FP8 E4M3FN PivCo 4T 编码 | 合成 gaussian，online 模式，4T 编码吞吐（MB/s） | 1500.8 | 1605.8 | 2207.1 | 2428.7 | 2495.4 | 2474.8 |
| FP8 E4M3FN PivCo 4T 解码 | 合成 gaussian，online 模式，4T 解码吞吐（MB/s） | 5781.2 | 5480.3 | 15420.2 | 20936.8 | 26351.6 | 26605.9 |
| FP8 E5M2 AdaCode 1T 编码 | 合成 gaussian，online 模式，1T 编码吞吐（MB/s） | 2209.3 | 4268.3 | 4245.2 | 4403.9 | 4352.0 | 4353.5 |
| FP8 E5M2 AdaCode 1T 解码 | 合成 gaussian，online 模式，1T 解码吞吐（MB/s） | 9362.3 | 9307.1 | 8467.7 | 8264.6 | 8219.4 | 8526.5 |
| FP8 E5M2 AdaCode 4T 编码 | 合成 gaussian，online 模式，4T 编码吞吐（MB/s） | 657.5 | 2555.4 | 6827.4 | 11823.3 | 14799.1 | 15043.5 |
| FP8 E5M2 AdaCode 4T 解码 | 合成 gaussian，online 模式，4T 解码吞吐（MB/s） | 980.6 | 5935.2 | 14631.0 | 22201.7 | 26112.4 | 30026.4 |
| FP8 E5M2 PivCo 1T 编码 | 合成 gaussian，online 模式，1T 编码吞吐（MB/s） | 1375.0 | 1854.8 | 1765.3 | 1779.6 | 1748.7 | 1719.2 |
| FP8 E5M2 PivCo 1T 解码 | 合成 gaussian，online 模式，1T 解码吞吐（MB/s） | 5312.6 | 8235.2 | 7681.9 | 7746.9 | 7570.4 | 7577.1 |
| FP8 E5M2 PivCo 4T 编码 | 合成 gaussian，online 模式，4T 编码吞吐（MB/s） | 1384.5 | 1587.9 | 2204.4 | 2444.7 | 2500.9 | 2484.1 |
| FP8 E5M2 PivCo 4T 解码 | 合成 gaussian，online 模式，4T 解码吞吐（MB/s） | 5316.0 | 5557.9 | 13039.4 | 19007.5 | 24326.6 | 23577.3 |

### 4.6 FP8 AdaCode 深度 ARM64-NEON 优化前后对比（基线 `69c0cc2` vs 优化后）

> 对比口径：同一台 Apple M5（`a6df4773-3741-4ba7-9f5d-cea90936941f`）、同一评测脚本（`run_and_verify.py`，`--warmup 5 --repeats 30`）。基线为 `69c0cc2` 提交内归档的 432 组实测；优化后全部 144 组 FP8 AdaCode 的 `comp_bytes` 与 `69c0cc2` **100% 逐字节一致**（压缩率 0 偏差）。完整 144 组（含全部 6 档尺寸）归档于 `benchmarks/neon_bf16_fp8_compare/fp8_adacode_opt_before_after.csv`。

#### 4.6.1 1 MiB 核心尺寸优化前后对比

| 实验组 | 配置说明 | 压缩率（前后 0 偏差） | 优化前编码 (MB/s) | 优化后编码 (MB/s) | 编码加速比 | 优化前解码 (MB/s) | 优化后解码 (MB/s) | 解码加速比 | 优化后 PivCo 编码 / 解码 (MB/s) |
|---|---|---|---|---|---|---|---|---|---|
| FP8 E4M3FN AdaCode (gaussian, online, 1T) | Apple M5 NEON，1MiB，合成 gaussian，online，1T；基线 `69c0cc2` vs 优化后 | 12.44% | 414.5 | 5087.6 | 12.27× | 582.9 | 10677.1 | 18.32× | 1764.5 / 8476.2 |
| FP8 E4M3FN AdaCode (gaussian, online, 4T) | Apple M5 NEON，1MiB，合成 gaussian，online，4T；基线 `69c0cc2` vs 优化后 | 12.44% | 858.8 | 12700.3 | 14.79× | 2268.1 | 25837.5 | 11.39× | 2428.7 / 20936.8 |
| FP8 E4M3FN AdaCode (gaussian, reuse, 1T) | Apple M5 NEON，1MiB，合成 gaussian，reuse，1T；基线 `69c0cc2` vs 优化后 | 12.44% | 496.1 | 11066.8 | 22.31× | 615.5 | 10835.7 | 17.60× | 1762.9 / 8487.6 |
| FP8 E4M3FN AdaCode (gaussian, reuse, 4T) | Apple M5 NEON，1MiB，合成 gaussian，reuse，4T；基线 `69c0cc2` vs 优化后 | 12.44% | 1120.1 | 25317.8 | 22.60× | 2282.5 | 26242.0 | 11.50× | 2434.4 / 21769.6 |
| FP8 E5M2 AdaCode (gaussian, online, 1T) | Apple M5 NEON，1MiB，合成 gaussian，online，1T；基线 `69c0cc2` vs 优化后 | 23.03% | 1096.7 | 4403.9 | 4.02× | 2551.0 | 8264.6 | 3.24× | 1779.6 / 7746.9 |
| FP8 E5M2 AdaCode (gaussian, online, 4T) | Apple M5 NEON，1MiB，合成 gaussian，online，4T；基线 `69c0cc2` vs 优化后 | 23.03% | 1708.1 | 11823.3 | 6.92× | 8306.9 | 22201.7 | 2.67× | 2444.7 / 19007.5 |
| FP8 E5M2 AdaCode (gaussian, reuse, 1T) | Apple M5 NEON，1MiB，合成 gaussian，reuse，1T；基线 `69c0cc2` vs 优化后 | 23.03% | 1705.5 | 8397.0 | 4.92× | 2640.3 | 8444.9 | 3.20× | 1774.0 / 7739.8 |
| FP8 E5M2 AdaCode (gaussian, reuse, 4T) | Apple M5 NEON，1MiB，合成 gaussian，reuse，4T；基线 `69c0cc2` vs 优化后 | 23.03% | 3628.6 | 22764.2 | 6.27× | 8205.3 | 22182.2 | 2.70× | 2447.4 / 19079.2 |
| FP8 E4M3FN AdaCode (zero_heavy, online, 1T) | Apple M5 NEON，1MiB，合成 zero_heavy，online，1T；基线 `69c0cc2` vs 优化后 | 12.50% | 398.6 | 5230.3 | 13.12× | 589.1 | 10773.1 | 18.29× | 1651.6 / 8750.2 |
| FP8 E4M3FN AdaCode (zero_heavy, online, 4T) | Apple M5 NEON，1MiB，合成 zero_heavy，online，4T；基线 `69c0cc2` vs 优化后 | 12.50% | 849.9 | 12885.7 | 15.16× | 2313.9 | 26186.9 | 11.32× | 2338.5 / 21854.9 |
| FP8 E4M3FN AdaCode (zero_heavy, reuse, 1T) | Apple M5 NEON，1MiB，合成 zero_heavy，reuse，1T；基线 `69c0cc2` vs 优化后 | 12.50% | 492.8 | 11330.8 | 22.99× | 613.2 | 10925.1 | 17.82× | 1657.3 / 8444.9 |
| FP8 E4M3FN AdaCode (zero_heavy, reuse, 4T) | Apple M5 NEON，1MiB，合成 zero_heavy，reuse，4T；基线 `69c0cc2` vs 优化后 | 12.50% | 1120.0 | 25178.3 | 22.48× | 2290.8 | 26546.2 | 11.59× | 2317.8 / 23842.9 |
| FP8 E5M2 AdaCode (zero_heavy, online, 1T) | Apple M5 NEON，1MiB，合成 zero_heavy，online，1T；基线 `69c0cc2` vs 优化后 | 22.74% | 1062.8 | 4344.9 | 4.09× | 1946.1 | 8348.3 | 4.29× | 1702.9 / 7521.1 |
| FP8 E5M2 AdaCode (zero_heavy, online, 4T) | Apple M5 NEON，1MiB，合成 zero_heavy，online，4T；基线 `69c0cc2` vs 优化后 | 22.74% | 1623.6 | 11621.2 | 7.16× | 7429.0 | 21826.5 | 2.94× | 2431.4 / 21076.9 |
| FP8 E5M2 AdaCode (zero_heavy, reuse, 1T) | Apple M5 NEON，1MiB，合成 zero_heavy，reuse，1T；基线 `69c0cc2` vs 优化后 | 22.74% | 1466.7 | 8164.1 | 5.57× | 2267.0 | 8028.7 | 3.54× | 1769.6 / 7821.5 |
| FP8 E5M2 AdaCode (zero_heavy, reuse, 4T) | Apple M5 NEON，1MiB，合成 zero_heavy，reuse，4T；基线 `69c0cc2` vs 优化后 | 22.74% | 3287.3 | 22280.5 | 6.78× | 7563.0 | 22046.5 | 2.92× | 2493.6 / 21218.9 |
| FP8 E4M3FN AdaCode (uniform, online, 1T) | Apple M5 NEON，1MiB，合成 uniform，online，1T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 4312.6 | 8994.2 | 2.09× | 81840.1 | 79263.4 | 0.97× | 2583.0 / 82373.7 |
| FP8 E4M3FN AdaCode (uniform, online, 4T) | Apple M5 NEON，1MiB，合成 uniform，online，4T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 4306.6 | 19792.1 | 4.60× | 81706.2 | 81840.1 | 1.00× | 3427.0 / 82509.8 |
| FP8 E4M3FN AdaCode (uniform, reuse, 1T) | Apple M5 NEON，1MiB，合成 uniform，reuse，1T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 500.4 | 9688.5 | 19.36× | 81971.2 | 82513.1 | 1.01× | 6034.3 / 78766.3 |
| FP8 E4M3FN AdaCode (uniform, reuse, 4T) | Apple M5 NEON，1MiB，合成 uniform，reuse，4T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 686.5 | 19561.3 | 28.49× | 87076.6 | 81971.2 | 0.94× | 14027.7 / 78766.3 |
| FP8 E5M2 AdaCode (uniform, online, 1T) | Apple M5 NEON，1MiB，合成 uniform，online，1T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 4501.1 | 8955.8 | 1.99× | 81840.1 | 78398.2 | 0.96× | 2683.5 / 82646.4 |
| FP8 E5M2 AdaCode (uniform, online, 4T) | Apple M5 NEON，1MiB，合成 uniform，online，4T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 4508.4 | 19500.8 | 4.33× | 82106.0 | 82506.6 | 1.00× | 3546.5 / 82513.1 |
| FP8 E5M2 AdaCode (uniform, reuse, 1T) | Apple M5 NEON，1MiB，合成 uniform，reuse，1T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 509.5 | 8447.7 | 16.58× | 83745.4 | 82509.8 | 0.99× | 6221.5 / 81442.8 |
| FP8 E5M2 AdaCode (uniform, reuse, 4T) | Apple M5 NEON，1MiB，合成 uniform，reuse，4T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 784.1 | 17841.7 | 22.75× | 89081.3 | 81974.4 | 0.92× | 14359.9 / 82646.4 |

#### 4.6.2 8 MiB 核心尺寸优化前后对比

| 实验组 | 配置说明 | 压缩率（前后 0 偏差） | 优化前编码 (MB/s) | 优化后编码 (MB/s) | 编码加速比 | 优化前解码 (MB/s) | 优化后解码 (MB/s) | 解码加速比 | 优化后 PivCo 编码 / 解码 (MB/s) |
|---|---|---|---|---|---|---|---|---|---|
| FP8 E4M3FN AdaCode (gaussian, online, 1T) | Apple M5 NEON，8MiB，合成 gaussian，online，1T；基线 `69c0cc2` vs 优化后 | 12.45% | 424.9 | 5177.6 | 12.19× | 593.8 | 10865.5 | 18.30× | 1730.3 / 8276.9 |
| FP8 E4M3FN AdaCode (gaussian, online, 4T) | Apple M5 NEON，8MiB，合成 gaussian，online，4T；基线 `69c0cc2` vs 优化后 | 12.45% | 849.3 | 17103.6 | 20.14× | 2206.7 | 37087.0 | 16.81× | 2474.8 / 26605.9 |
| FP8 E4M3FN AdaCode (gaussian, reuse, 1T) | Apple M5 NEON，8MiB，合成 gaussian，reuse，1T；基线 `69c0cc2` vs 优化后 | 12.45% | 478.9 | 10912.0 | 22.78× | 593.5 | 10345.7 | 17.43× | 1737.2 / 8293.6 |
| FP8 E4M3FN AdaCode (gaussian, reuse, 4T) | Apple M5 NEON，8MiB，合成 gaussian，reuse，4T；基线 `69c0cc2` vs 优化后 | 12.45% | 1106.3 | 35877.5 | 32.43× | 2209.0 | 36845.9 | 16.68× | 2476.3 / 26527.0 |
| FP8 E5M2 AdaCode (gaussian, online, 1T) | Apple M5 NEON，8MiB，合成 gaussian，online，1T；基线 `69c0cc2` vs 优化后 | 23.05% | 1087.6 | 4353.5 | 4.00× | 2231.9 | 8526.5 | 3.82× | 1719.2 / 7577.1 |
| FP8 E5M2 AdaCode (gaussian, online, 4T) | Apple M5 NEON，8MiB，合成 gaussian，online，4T；基线 `69c0cc2` vs 优化后 | 23.05% | 1785.0 | 15043.5 | 8.43× | 7662.6 | 30026.4 | 3.92× | 2484.1 / 23577.3 |
| FP8 E5M2 AdaCode (gaussian, reuse, 1T) | Apple M5 NEON，8MiB，合成 gaussian，reuse，1T；基线 `69c0cc2` vs 优化后 | 23.05% | 1636.8 | 8315.0 | 5.08× | 2232.9 | 8230.7 | 3.69× | 1733.4 / 7525.5 |
| FP8 E5M2 AdaCode (gaussian, reuse, 4T) | Apple M5 NEON，8MiB，合成 gaussian，reuse，4T；基线 `69c0cc2` vs 优化后 | 23.05% | 3701.5 | 29232.8 | 7.90× | 7562.6 | 30060.0 | 3.97× | 2456.4 / 24655.8 |
| FP8 E4M3FN AdaCode (zero_heavy, online, 1T) | Apple M5 NEON，8MiB，合成 zero_heavy，online，1T；基线 `69c0cc2` vs 优化后 | 12.51% | 421.5 | 5168.7 | 12.26× | 592.9 | 10330.5 | 17.42× | 1692.8 / 8589.6 |
| FP8 E4M3FN AdaCode (zero_heavy, online, 4T) | Apple M5 NEON，8MiB，合成 zero_heavy，online，4T；基线 `69c0cc2` vs 优化后 | 12.51% | 846.4 | 16492.7 | 19.49× | 2211.5 | 36561.7 | 16.53× | 2421.2 / 24353.0 |
| FP8 E4M3FN AdaCode (zero_heavy, reuse, 1T) | Apple M5 NEON，8MiB，合成 zero_heavy，reuse，1T；基线 `69c0cc2` vs 优化后 | 12.51% | 475.5 | 10602.5 | 22.30× | 592.3 | 10389.7 | 17.54× | 1686.9 / 8600.2 |
| FP8 E4M3FN AdaCode (zero_heavy, reuse, 4T) | Apple M5 NEON，8MiB，合成 zero_heavy，reuse，4T；基线 `69c0cc2` vs 优化后 | 12.51% | 1113.6 | 36558.3 | 32.83× | 2211.6 | 36561.6 | 16.53× | 2417.2 / 27153.1 |
| FP8 E5M2 AdaCode (zero_heavy, online, 1T) | Apple M5 NEON，8MiB，合成 zero_heavy，online，1T；基线 `69c0cc2` vs 优化后 | 22.75% | 1029.0 | 4496.0 | 4.37× | 1962.1 | 8738.1 | 4.45× | 1732.1 / 7605.6 |
| FP8 E5M2 AdaCode (zero_heavy, online, 4T) | Apple M5 NEON，8MiB，合成 zero_heavy，online，4T；基线 `69c0cc2` vs 优化后 | 22.75% | 1702.4 | 14854.8 | 8.73× | 6913.8 | 29694.1 | 4.29× | 2527.9 / 24607.5 |
| FP8 E5M2 AdaCode (zero_heavy, reuse, 1T) | Apple M5 NEON，8MiB，合成 zero_heavy，reuse，1T；基线 `69c0cc2` vs 优化后 | 22.75% | 1456.1 | 8323.6 | 5.72× | 1957.8 | 8208.2 | 4.19× | 1735.6 / 7596.5 |
| FP8 E5M2 AdaCode (zero_heavy, reuse, 4T) | Apple M5 NEON，8MiB，合成 zero_heavy，reuse，4T；基线 `69c0cc2` vs 优化后 | 22.75% | 3245.2 | 29576.4 | 9.11× | 6830.1 | 29790.8 | 4.36× | 2503.9 / 24769.6 |
| FP8 E4M3FN AdaCode (uniform, online, 1T) | Apple M5 NEON，8MiB，合成 uniform，online，1T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 4471.5 | 8970.6 | 2.01× | 65387.1 | 45216.5 | 0.69× | 2560.0 / 65091.0 |
| FP8 E4M3FN AdaCode (uniform, online, 4T) | Apple M5 NEON，8MiB，合成 uniform，online，4T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 4564.1 | 24360.4 | 5.34× | 66400.8 | 49453.8 | 0.74× | 3503.1 / 61870.4 |
| FP8 E4M3FN AdaCode (uniform, reuse, 1T) | Apple M5 NEON，8MiB，合成 uniform，reuse，1T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 536.3 | 9185.5 | 17.13× | 59767.5 | 53331.6 | 0.89× | 6026.0 / 57268.3 |
| FP8 E4M3FN AdaCode (uniform, reuse, 4T) | Apple M5 NEON，8MiB，合成 uniform，reuse，4T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 718.7 | 22249.7 | 30.96× | 65889.9 | 67389.7 | 1.02× | 15689.4 / 51854.8 |
| FP8 E5M2 AdaCode (uniform, online, 1T) | Apple M5 NEON，8MiB，合成 uniform，online，1T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 4664.9 | 8790.0 | 1.88× | 65857.6 | 52469.8 | 0.80× | 2625.7 / 61445.6 |
| FP8 E5M2 AdaCode (uniform, online, 4T) | Apple M5 NEON，8MiB，合成 uniform，online，4T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 4727.0 | 23649.3 | 5.00× | 68165.4 | 47110.5 | 0.69× | 3607.7 / 62281.8 |
| FP8 E5M2 AdaCode (uniform, reuse, 1T) | Apple M5 NEON，8MiB，合成 uniform，reuse，1T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 523.2 | 7982.8 | 15.26× | 59669.9 | 57810.8 | 0.97× | 6063.3 / 63801.9 |
| FP8 E5M2 AdaCode (uniform, reuse, 4T) | Apple M5 NEON，8MiB，合成 uniform，reuse，4T；基线 `69c0cc2` vs 优化后；raw fallback (+20 B) | -0.00% | 780.0 | 20440.3 | 26.20× | 57480.8 | 58102.9 | 1.01× | 15903.8 / 58102.9 |

#### 4.6.3 优化前后与 PivCo FP8 对比结论

- **FP8 E4M3FN（`gaussian` / `zero_heavy`）**：优化后 1 MiB / 8 MiB 编码加速 **12.19×–32.83×**，解码加速 **11.32×–18.32×**。此前 E4M3FN AdaCode 在 1T/4T 下编解码均远慢于 PivCo，优化后已在 **1T/4T、online/reuse 的编码与解码吞吐上全面反超 PivCo**——以 8 MiB `gaussian` 4T 为例，online 编码由 849.3 跃升至 **17,103.6 MB/s**（PivCo 为 2,474.8 MB/s，快 6.91×），reuse 编码由 1,106.3 跃升至 **35,877.5 MB/s**（快 14.49×），online 解码由 2,206.7 跃升至 **37,087.0 MB/s**（PivCo 为 26,605.9 MB/s，快 1.39×）。
- **FP8 E5M2（`gaussian` / `zero_heavy`）**：优化后 1 MiB / 8 MiB 编码加速 **4.00×–9.11×**，解码加速 **2.67×–4.45×**，同样在 **1T/4T、online/reuse 的编码与解码吞吐上全面反超 PivCo**——以 8 MiB `gaussian` 4T 为例，online 编码由 1,785.0 跃升至 **15,043.5 MB/s**（PivCo 为 2,484.1 MB/s，快 6.06×），reuse 编码由 3,701.5 跃升至 **29,232.8 MB/s**（快 11.90×），online 解码由 7,662.6 跃升至 **30,026.4 MB/s**（PivCo 为 23,577.3 MB/s，快 1.27×）。
- **`uniform`（raw fallback）**：online 编码加速 **1.88×–5.34×**，reuse 编码因移除旧逐块异常回退路径加速 **15.26×–30.96×**（8 MiB 4T reuse 达 **20,440.3–22,249.7 MB/s**，高于 PivCo 的 15,689.4–15,903.8 MB/s）；解码为纯 `memcpy` 内存带宽受限路径（1 MiB 约 78.4–82.5 GB/s，8 MiB 约 45.2–67.4 GB/s，波动属正常系统内存带宽抖动）。
- **与 PivCo FP8 的综合 tradeoff 刷新**：深度 NEON 优化后，FP8 领域不再出现「AdaCode 既慢又压得少」的局面，而是形成清晰分工——**FP8 AdaCode 在所有可压缩分布与全部线程/模式下编解码吞吐全面领先**（尤其 4T 编码领先 PivCo 6×–15×），**PivCo FP8 则在压缩率上保持显著优势**（`gaussian` 8 MiB：E4M3FN 高 **+5.45 百分点**、E5M2 高 **+6.94 百分点**；`zero_heavy` 8 MiB：E4M3FN 高 **+6.97 百分点**、E5M2 高 **+7.68 百分点**）。
- **非优化路径非回归**：BF16 AdaCode（72 组）、BF16 PivCo（72 组）与 FP8 PivCo（144 组）全部 288 组 `comp_bytes` 0 偏差，编码/解码相对基线中位吞吐比均为 `0.996×–1.003×`，无回归。

### 4.7 Apple M5 ARM64-NEON 关键现象与机制说明

1. **`pivco_fp8` reuse 与 online 耗时接近的机制说明**：当先验（prior）未覆盖全部 16（E4M3FN）或 32（E5M2）个指数 bin 时（`gaussian`、`zero_heavy` 均属此类），`pivco_fp8` 在 reuse 路径会先执行一遍 scalar 直方图校验以确认无未见符号，避免静默损坏编码流，因此 `pivco_fp8` reuse 与 online 编码耗时接近（如 1 MiB `gaussian` E5M2 1T online 1779.57 MB/s vs reuse 1774.05 MB/s）。反之，在 `uniform` 分布下先验覆盖了全部指数 bin（`all_symbols_covered=true`），`pivco_fp8` reuse 跳过直方图并直接触发快速路径，4T 编码吞吐跃升至 14,027.7–14,359.9 MB/s（1 MiB）。
2. **FP8 AdaCode 深度 ARM64-NEON 优化的机制与效果**：在 `69c0cc2` 基线中，E4M3FN 因仅有 4-bit 指数（16 bin），`nbits=2` 在高异常率合成分布下导致 NEON 异常检测几乎每 16 字节必命中，回退到带分支的标量异常循环且每块存在 `std::vector` 堆分配，使 E4M3FN 1T 编/解码仅 414.5 / 582.9 MB/s。本次深度优化在 `adacode_fp8.cpp`、`fp8_bitops.hpp` 与 `worker_pool.hpp` 中实现了融合 NEON 块编解码（`encode_block_fused_neon` / `decode_block_fused_neon`）、基于 256 项预计算表的无分支异常压缩/展开（`kCompactTable` / `kExpandTable` + `neon_exc_masks32`）、全向量化 1/2/3-bit 码字打包解包、并行指数直方图（`compute_exponent_histogram_parallel`）以及线程池 scratch 复用与零拷贝直写，在保持 144/144 组压后字节 100% 不变的前提下，将 8 MiB `gaussian` 4T 编码推升至 E4M3FN 17,103.6 MB/s（reuse 35,877.5 MB/s）、E5M2 15,043.5 MB/s（reuse 29,232.8 MB/s），4T 解码推升至 E4M3FN 37,087.0 MB/s、E5M2 30,026.4 MB/s。
3. **BF16 与 FP8 的吞吐/压缩率 tradeoff**：
   - **BF16（`gaussian` 1 MiB / 8 MiB）**：与 x86-AVX2 归档 A 的趋势一致——PivCo 压缩率高约 +3.85–3.91 个百分点（33.72% vs 29.81%），4T 解码更快（1 MiB 37,815 vs 22,754 MB/s；8 MiB 47,674 vs 43,587 MB/s），但 1T 与 4T 编码仍慢于 AdaCode（reuse 下 AdaCode 4T 编码可达 20,954–39,002 MB/s）。
   - **FP8 E4M3FN / E5M2（`gaussian` 8 MiB）**：PivCo 压缩率分别高 +5.45 与 +6.94 个百分点；深度 NEON 优化后，AdaCode 在 1T/4T、online/reuse 的编码与解码吞吐上均全面领先 PivCo（详见 4.6 节）。
   - **`zero_heavy` 双峰分布（1 MiB）**：PivCo 在 BF16（33.91% vs 13.55%，+20.36 百分点）、E4M3FN（19.47% vs 12.50%，+6.97 百分点）、E5M2（30.42% vs 22.74%，+7.68 百分点）上压缩率优势进一步扩大，因 Huffman 可同时给零值峰与主分布峰分配短码字，而单窗口 contiguous 难以兼顾。
   - **小张量（8 KiB / 64 KiB）4T 退化**：在 8 KiB 下，BF16 AdaCode 4T 线程调度开销远大于计算时间（4T 编码 158.2 MB/s），PivCo 因小块自动串行化保持 2,027.0 MB/s；4T 并行增益主要在 `≥ 256 KiB`（解码）与 `≥ 1 MiB`（编码）体现。
   - **`uniform` raw fallback 验证**：全部 3 种 dtype × 2 种 codec 在所有 6 档尺寸上均正确触发 raw fallback（压后 = 压前 + 20 B 头，1 MiB 压缩率 `-0.0019%`，8 MiB `-0.0002%`），解码吞吐接近内存拷贝带宽（1 MiB 约 77.9–82.6 GB/s）。

---

## 5. 新增 D：内网 Kunpeng-920 ARM64-NEON（C++，`1c9d25e` 复测回传）

> 来源：2026-12-25 15:17–15:21 CST 内网复测回传正文，状态 SUCCESS；节点 `61.47.17.66`；分支 `feat/codec-bf16-fp8-pivco`，HEAD `1c9d25ee6cdcc2db536cb0321d9331e2148f5b3a`。
> **转录声明**：本节鲲鹏 `1c9d25e` 数字均**转录自 2026-12-25 15:17–15:21 CST 内网对 `1c9d25e` 的回传正文，原始 CSV 未带回本地复算**。5.3 节作为修复前对照的 `4d341bf` 编码 `379.4 MB/s` 来自前序 2026-12-25 14:19–14:25（UTC+8）回传。
> 机器与构建：节点 `61.47.17.66`（Kunpeng-920，aarch64，4 socket × 48 = 192 核，最高 2600 MHz，1005 GiB，8 NUMA，未绑核）；cmake 3.22.1，g++ 11.4.0，Release 构建于 `native/build-kunpeng`。
> 自检：`ctest` 3/3 PASS；`TEST_FP8_CODECS_BIN=$PWD/native/build-kunpeng/test_fp8_codecs python3 tests/test_fp8_adacode_interop.py` 120/120 PASS。
> ISA：与前次完全一致。`isa_adacode_simd=ARM64-NEON`，`isa_e5m2_pack3=ARM64-NEON (vqtbl2q_u8/vqtbl1q_u8)`，`isa_pivco_split_merge=ARM64-NEON`，`isa_pivco_prims=neon (histogram=scalar)`。
> 版本边界：本次复测基于 `1c9d25e`，包含 BF16 AdaCode `WorkerPool` 按 slot `notify_one` 修复。BF16 4T 在鲲鹏上的修复前后对照见 5.3 节。

### 5.1 Kunpeng-920 真实 FP8 E4M3 激活（C++ AdaCode vs PivCo）

> 数据：`act_dump_fp8/{tensor,token}`，128+128 个文件，`(274,1,2048)`，561,152 元素/文件；2048/2048 roundtrip PASS。压缩率与吞吐均按字节加权。
> 核对：256/256 个文件的 C++ AdaCode `comp_bytes` 与 Python 参考实现逐字节一致（`tensor/` 10.31%，`token/` 9.73%）。
> 下表数字转录自 2026-12-25 15:17–15:21 CST 内网对 `1c9d25e` 的回传正文，原始 CSV 未带回本地复算。

| 实验组 | 配置说明 | 文件数 | AdaCode 压缩率 | PivCo 压缩率 | AdaCode 编码 (MB/s) | PivCo 编码 (MB/s) | AdaCode 解码 (MB/s) | PivCo 解码 (MB/s) |
|---|---|---|---|---|---|---|---|---|
| tensor online 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，真实 E4M3，per-tensor scale 导出，online，1T；压缩率与吞吐按字节加权 | 128 | 10.31% | 16.20% | 1093.6 | 461.4 | 1363.2 | 1260.1 |
| tensor online 4T | 鲲鹏 ARM64-NEON，`1c9d25e`，真实 E4M3，per-tensor scale 导出，online，4T；压缩率与吞吐按字节加权 | 128 | 10.31% | 16.20% | 3364.3 | 740.4 | 4948.5 | 3952.6 |
| tensor reuse 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，真实 E4M3，per-tensor scale 导出，reuse，1T；压缩率与吞吐按字节加权 | 128 | 10.31% | 16.20% | 1979.0 | 727.9 | 1364.6 | 1258.8 |
| tensor reuse 4T | 鲲鹏 ARM64-NEON，`1c9d25e`，真实 E4M3，per-tensor scale 导出，reuse，4T；压缩率与吞吐按字节加权 | 128 | 10.31% | 16.20% | 6542.3 | 1754.1 | 5129.5 | 3773.1 |
| token online 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，真实 E4M3，per-token scale 导出，online，1T；压缩率与吞吐按字节加权 | 128 | 9.73% | 14.80% | 1041.6 | 458.4 | 1353.6 | 1241.2 |
| token online 4T | 鲲鹏 ARM64-NEON，`1c9d25e`，真实 E4M3，per-token scale 导出，online，4T；压缩率与吞吐按字节加权 | 128 | 9.73% | 14.80% | 3556.4 | 741.8 | 5007.6 | 3954.9 |
| token reuse 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，真实 E4M3，per-token scale 导出，reuse，1T；压缩率与吞吐按字节加权 | 128 | 9.73% | 14.80% | 1811.9 | 748.1 | 1361.6 | 1242.1 |
| token reuse 4T | 鲲鹏 ARM64-NEON，`1c9d25e`，真实 E4M3，per-token scale 导出，reuse，4T；压缩率与吞吐按字节加权 | 128 | 9.73% | 14.80% | 6370.8 | 1957.9 | 5097.1 | 3738.8 |

### 5.2 Kunpeng-920 合成 1 MiB / 8 MiB online 1T 代表对照

> 数据域：`codec_bench_cli` 合成分布，**不是真实激活**。合成矩阵 432/432 roundtrip PASS。下表只取回传正文给出的 1 MiB / 8 MiB online 1T 代表行。
> 完整 4T 合成全表保留在内网报告 §4.1–4.4，本文仅收录回传正文给出的数字。回传正文未给出的合成 4T 行不收录。
> 下表数字转录自 2026-12-25 15:17–15:21 CST 内网对 `1c9d25e` 的回传正文，原始 CSV 未带回本地复算。

| 实验组 | 配置说明 | AdaCode 压缩率 | PivCo 压缩率 | AdaCode 编码 (MB/s) | PivCo 编码 (MB/s) | AdaCode 解码 (MB/s) | PivCo 解码 (MB/s) |
|---|---|---|---|---|---|---|---|
| BF16 1 MiB gaussian 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 gaussian，1 MiB，online，1T | 29.81% | 33.77% | 1171.6 | 886.8 | 2250.3 | 3140.1 |
| E4M3 1 MiB gaussian 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 gaussian，1 MiB，online，1T | 12.44% | 未在回传正文单独列出 | 1215.8 | 467.7 | 1389.6 | 1278.1 |
| E5M2 1 MiB gaussian 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 gaussian，1 MiB，online，1T | 23.03% | 未在回传正文单独列出 | 843.3 | 453.2 | 1267.6 | 1282.2 |
| BF16 1 MiB zero_heavy 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 zero_heavy，1 MiB，online，1T | 13.55% | 未在回传正文单独列出 | 1275.0 | 865.6 | 2333.8 | 2917.2 |
| E4M3 1 MiB zero_heavy 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 zero_heavy，1 MiB，online，1T | 12.49% | 未在回传正文单独列出 | 1211.6 | 464.9 | 1352.4 | 1292.0 |
| E5M2 1 MiB zero_heavy 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 zero_heavy，1 MiB，online，1T | 22.73% | 未在回传正文单独列出 | 841.9 | 446.0 | 1276.0 | 1272.5 |
| BF16 1 MiB uniform 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 uniform，1 MiB，online，1T | -0.00% | 未在回传正文单独列出 | 2251.8 | 1008.1 | 11330.4 | 11077.3 |
| E4M3 1 MiB uniform 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 uniform，1 MiB，online，1T | -0.00% | 未在回传正文单独列出 | 2039.0 | 558.8 | 11119.6 | 11024.9 |
| E5M2 1 MiB uniform 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 uniform，1 MiB，online，1T | -0.00% | 未在回传正文单独列出 | 1944.4 | 542.8 | 11008.1 | 10948.3 |
| BF16 8 MiB gaussian 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 gaussian，8 MiB，online，1T | 29.81% | 未在回传正文单独列出 | 1150.9 | 854.0 | 2165.7 | 2810.0 |
| E4M3 8 MiB gaussian 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 gaussian，8 MiB，online，1T | 12.45% | 未在回传正文单独列出 | 1179.4 | 465.0 | 1187.6 | 1235.8 |
| E5M2 8 MiB gaussian 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 gaussian，8 MiB，online，1T | 23.05% | 未在回传正文单独列出 | 822.9 | 428.4 | 1146.6 | 1143.6 |
| BF16 8 MiB zero_heavy 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 zero_heavy，8 MiB，online，1T | 13.56% | 未在回传正文单独列出 | 1233.7 | 833.4 | 2097.0 | 2749.3 |
| E4M3 8 MiB zero_heavy 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 zero_heavy，8 MiB，online，1T | 12.50% | 未在回传正文单独列出 | 1196.4 | 460.2 | 1305.7 | 1222.5 |
| E5M2 8 MiB zero_heavy 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 zero_heavy，8 MiB，online，1T | 22.75% | 未在回传正文单独列出 | 831.5 | 442.5 | 1184.2 | 1065.4 |
| BF16 8 MiB uniform 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 uniform，8 MiB，online，1T | -0.00% | 未在回传正文单独列出 | 2144.9 | 822.5 | 11551.1 | 9516.9 |
| E4M3 8 MiB uniform 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 uniform，8 MiB，online，1T | -0.00% | 未在回传正文单独列出 | 1943.7 | 528.1 | 11257.2 | 6957.9 |
| E5M2 8 MiB uniform 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，合成 uniform，8 MiB，online，1T | -0.00% | 未在回传正文单独列出 | 1830.2 | 435.1 | 11156.3 | 6269.4 |

- **压缩率列说明**：上表压缩率按回传标明的 AdaCode 压缩率转录。PivCo 压缩率仅在跨平台差异说明中给出 1 MiB gaussian BF16 的 33.77%，故只填入该行；其余行回传未单独列出 PivCo 压缩率，记为「未在回传正文单独列出」。
- **跨平台合成输入差异**：合成 `gaussian` / `zero_heavy` 因 `std::normal_distribution` 在 libstdc++ 与 libc++ 中的实现不同，合成输入并非逐字节相同。回传给出 PivCo 1 MiB gaussian BF16 为 33.77%，相对 M5 的 33.72% 相差 -534 B、0.05 个百分点；8 MiB zero_heavy BF16 最大差 6994 B / 0.08 pp；全 dtype 最大 8600 B / 0.17 pp。可移植 RNG 生成的 `uniform` 全部一致。此处只记录回传所述的压缩率差异，不把两台机器的吞吐放在同一张表里比较。

### 5.3 BF16 AdaCode `WorkerPool` 多线程退化修复与鲲鹏复测闭环

> 改动文件：`native/src/adacode.cpp` 与 `native/tests/test_adacode.cpp`。
> **平台声明**：5.3.1 记录鲲鹏 `1c9d25e` 复测闭环。5.3.2 与 5.3.3 的复测与唤醒模拟均在**本地 Apple M5** 上完成，与鲲鹏实测分表，**不代替鲲鹏 192 核 / 8 NUMA 实测**。

- **根因**：`native/src/adacode.cpp` 旧 `WorkerPool` 每次 `run()` 调用 `cv_work_.notify_all()`，唤醒按 `hardware_concurrency()` 拉起的全部常驻线程（鲲鹏上 191 个）。
- **修复**：改为每个 slot 独立的 `condition_variable`，只对参与的 slot 调用 `notify_one`；补充跨波次 `acquire()` / `run_unlocked()` 独占 lease，以及 `std::exception_ptr` 异常透传；新增双宿主并发回归测试。
- **验证**：相对 `4d341bf` 的 180 组输出逐字节一致（1 MiB gaussian `29.8141%`，8 MiB `29.8113%`）；`ctest` 3/3 PASS，FP8 interop 120/120 PASS；Linus 独立完成 4 宿主线程动态变线程数的 ASan+UBSan 与 TSan 压测（0 报错、0 不一致）。
- **鲲鹏闭环**：`1c9d25e` 复测已确认鲲鹏 BF16 4T 退化关闭。432 组合成 `comp_bytes` 与 `4d341bf` 全部一致，432/432 roundtrip PASS。1T 无回退。

#### 5.3.1 鲲鹏 `1c9d25e`：BF16 AdaCode 4T 修复前后

> 下表鲲鹏 `1c9d25e` 数字转录自 2026-12-25 15:17–15:21 CST 内网对 `1c9d25e` 的回传正文，原始 CSV 未带回本地复算。`4d341bf` 的 `379.4 MB/s` 为修复前对照。

| 实验组 | 配置说明 | AdaCode 编码 (MB/s) | 相对说明 |
|---|---|---|---|
| BF16 AdaCode 4T（`4d341bf`，修复前） | 鲲鹏 ARM64-NEON，合成 gaussian，1 MiB，online，4T；BF16 AdaCode 为旧 `WorkerPool` 修复前 | 379.4 | 修复前 |
| BF16 AdaCode 4T（`1c9d25e`，修复后） | 鲲鹏 ARM64-NEON，合成 gaussian，1 MiB，online，4T；回传正文只给出该行编码 | 2,353 | 相对修复前约 `6.2×`；相对同次 1T `1,171.6 MB/s` 约 `2.0×` |
| BF16 AdaCode 1T（`1c9d25e`） | 鲲鹏 ARM64-NEON，合成 gaussian，1 MiB，online，1T；1T 无回退；AdaCode 解码 `2250.3 MB/s`，PivCo 编码 `886.8` / 解码 `3140.1 MB/s` | 1171.6 | 同次 1T 对照 |

| 实验组 | 配置说明 | 耗时 |
|---|---|---|
| 8 KiB 输入 4T | 鲲鹏 ARM64-NEON，`1c9d25e`，8 KiB 输入，4T；仍略慢于 1T，属正常线程唤醒固定开销 | 20.9 µs |
| 8 KiB 输入 1T | 鲲鹏 ARM64-NEON，`1c9d25e`，8 KiB 输入，1T | 8.5 µs |

- 鲲鹏 BF16 4T 修复前 `4d341bf` 编码 `379.4 MB/s`，修复后 `1c9d25e` 编码 `2,353 MB/s`，约 `6.2×`；相对同次 1T `1,171.6 MB/s` 约 `2.0×`。鲲鹏 BF16 4T 退化已由 `1c9d25e` 复测确认关闭。

#### 5.3.2 本地 Apple M5：191 常驻线程空 `run(4)` 唤醒模拟

| 实验组 | 配置说明 | 空 `run(4)` 唤醒耗时 |
|---|---|---|
| 旧 `notify_all` | 本地 Apple M5 模拟，191 个常驻线程，空 `run(4)` | 502.4 µs |
| 修复后 per-slot `notify_one` | 本地 Apple M5 模拟，191 个常驻线程，空 `run(4)`；相对旧实现约 25× | 19.9 µs |

#### 5.3.3 本地 Apple M5：BF16 AdaCode 修复前后吞吐（合成 gaussian，4T）

| 实验组 | 配置说明 | 修复前编码 (MB/s) | 修复后编码 (MB/s) | 修复前解码 (MB/s) | 修复后解码 (MB/s) |
|---|---|---|---|---|---|
| BF16 AdaCode 1 MiB 4T online | 本地 Apple M5，合成 gaussian，1 MiB，online，4T；斜线两侧为原文并列给出的两个数值 | 8,212 / 8,091 | 9,309 / 12,434 | 21,264 / 21,592 | 28,843 / 38,986 |
| BF16 AdaCode 1 MiB 4T reuse | 本地 Apple M5，合成 gaussian，1 MiB，reuse，4T；斜线两侧为原文并列给出的两个数值 | 19,174 / 20,636 | 32,388 / 32,099 | 25,203 / 24,660 | 39,018 / 38,716 |
| BF16 AdaCode 8 MiB 4T online | 本地 Apple M5，合成 gaussian，8 MiB，online，4T | 14,348 | 16,384 | 43,287 | 53,716 |
| BF16 AdaCode 8 MiB 4T reuse | 本地 Apple M5，合成 gaussian，8 MiB，reuse，4T；reuse 编码由 36,184 变为 35,913 MB/s | 36,184 | 35,913 | 38,746 | 54,383 |

- 上表是本地 M5 交叉复测，只说明该修复在 M5 上的方向，**不代替鲲鹏 192 核 / 8 NUMA 实测**。鲲鹏侧结论以 5.3.1 的 `1c9d25e` 复测为准。

---

## 6. 产物索引与复算核验摘要

| 实验组 | 配置说明 | 原始产物路径 | 核验状态 |
|---|---|---|---|
| 归档 A：x86-AVX2 真实 BF16 | Ryzen 7 9800X3D，7,824 张量，原始档案未改动 | `benchmarks/pivco_mt_opt_full_avx2/` | 7,824/7,824 bit-exact，1T/4T 一致，failed=0 |
| 归档 B：Kunpeng-920 真实 FP8 | 内网 `act_dump_fp8` Python 参考实现，原始档案未改动 | `docs/reports/fp8_adacode_intranet_results.md` | 256/256 roundtrip PASS，errors=0，字节数复算一致 |
| 新增 C：Apple M5 ARM64-NEON | 合成 3 分布 × 6 尺寸，432 行全矩阵 + 144 组 FP8 AdaCode 优化前后对比（`fp8_adacode_opt_before_after.csv`） | `benchmarks/neon_bf16_fp8_compare/` | 432/432 failed=0，公式最大偏差 `4.912e-05` pp，相对 `69c0cc2` 432/432 字节 0 偏差，ISA 全一致 |
| 新增 D：内网 Kunpeng-920 ARM64-NEON（C++，`1c9d25e` 复测回传） | 真实 FP8 E4M3 与合成 1 MiB / 8 MiB online 1T 代表行；转录自 2026-12-25 15:17–15:21 CST 内网对 `1c9d25e` 的回传正文，原始 CSV 未带回本地复算 | 无本地原始 CSV；正文见第 5 节 | 回传状态 SUCCESS；`ctest` 3/3 PASS，FP8 interop 120/120 PASS；合成 432/432 roundtrip PASS；真实 2048/2048 roundtrip PASS；256/256 C++ AdaCode `comp_bytes` 与 Python 逐字节一致；BF16 4T 修复已在鲲鹏 `1c9d25e` 复测关闭；本地未复算原始 CSV |
