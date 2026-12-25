# BF16 与 FP8 激活压缩统一评测报告（AdaCode vs PivCo-Huffman）

> 整合日期：2026-12-25（UTC+8）
> 分支与基线：`feat/pivco-huffman-bf16`（HEAD `3978425`，含 FP8 C++ ARM64-NEON 未提交源码，未 commit/push）
> 历史原始档案保持原状未改动：`benchmarks/pivco_mt_opt_full_avx2/`、`docs/reports/fp8_adacode_intranet_results.md`、`docs/reports/fp8_adacode_intranet_handoff.md`；本次新增 ARM64-NEON 原始产物归档于 `benchmarks/neon_bf16_fp8_compare/`。

---

## 1. 口径、红线与平台 / ISA 矩阵

### 1.1 唯一口径与报告红线

- **压缩率唯一公式**：`压缩率 = (1 - 压后大小 / 压前大小) × 100%`。无压缩记 `0.00%`，膨胀记负值。压后大小严格计入完整线格式开销（header、码表、块表、payload、padding 及 raw fallback 头）。
- **严禁事项**：
  - 严禁出现 `压前/压后` 倍率（如 `1.4x`、`1.5×`）或未计头开销的压缩率数字。
  - 严禁包含「相邻两字节 FP8 拼成 `uint16` 跑 BF16 AdaCode」的无效对照。
  - 严禁跨硬件平台、跨 ISA 或跨「真实数据 / 合成分布」混表比较；本文按四段严格隔离。
- **吞吐口径**：`原始字节 / 中位数耗时`，单位 `MB/s`（按 $10^6$ B/s）。
- **表格规范**：全文所有对照表统一采用「实验组」为行、必带「配置说明」列、指标横排。

### 1.2 平台、数据域与实测 ISA 矩阵

| 实验组 | 配置说明 | 数据域 | `isa_adacode_simd` | `isa_e5m2_pack3` | `isa_pivco_split_merge` | `isa_pivco_prims` |
|---|---|---|---|---|---|---|
| 归档 A：x86-AVX2 BF16 | AMD Ryzen 7 9800X3D（8C8T，WSL Ubuntu）；C++ Release `-O3 -mavx2`；强制选定 `x86_avx2` | 真实激活（3 模型，7,824 张量） | `x86-AVX2` | `n/a` | `x86-AVX2` | `x86_avx2` |
| 归档 B：内网 Kunpeng-920 FP8 | Kunpeng-920（aarch64，192 核，1.0 TiB）；Python 3.10.12 + NumPy 1.26.4 参考实现；仅测压缩率 | 真实激活（`act_dump_fp8` layer 0，128 张量 × 2 种 scale 导出） | `n/a`（Python/NumPy） | `n/a` | `n/a` | `n/a` |
| 新增 C：Apple M5 ARM64-NEON | Apple M5（arm64，4P+6E，16 GiB，Darwin 27.4.0）；Apple clang 21.0.0 Release `-O3`；BF16 + FP8 E4M3FN/E5M2 | **合成分布**（`gaussian`、`zero_heavy`、`uniform`，6 档尺寸，432 行） | `ARM64-NEON` | `e5m2`: `ARM64-NEON (vqtbl2q_u8/vqtbl1q_u8)`；`bf16`/`e4m3`: `n/a` | `ARM64-NEON` | `neon (histogram=scalar)` |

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

> 来源：`benchmarks/neon_bf16_fp8_compare/{raw_results.jsonl, raw_results.csv, summary_by_dist_dtype_size.csv, verification_summary.json, RECORD_NOTE.md}`。
> **数据域声明**：本机无真实 BF16 / FP8 激活数据集，以下全部结果为 **`codec_bench_cli` 合成分布**（`gaussian`、`zero_heavy`、`uniform`），仅用于评估 ARM64-NEON 编解码吞吐、扩展性、正确性与不同分布形态下的算法行为，**不可直接等同于真实模型激活压缩率**。
> **核验状态**：432/432 行 `failed = 0`（`roundtrip_ok = true`），压缩率公式复算最大绝对偏差 `4.912e-05` 百分点，ISA 字段 432/432 如实一致。

### 4.1 1 MiB 合成 `gaussian` 分布对比（BF16 / FP8 E4M3FN / FP8 E5M2）

| 实验组 | 配置说明 | 压缩率 | 压后字节（压前 1,048,576 B） | 1T 编码 (MB/s) | 4T 编码 (MB/s) | 1T 解码 (MB/s) | 4T 解码 (MB/s) |
|---|---|---|---|---|---|---|---|
| BF16 AdaCode (online) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30 | 29.8141% | 735,952 | 4889.41 | 8611.05 | 17482.39 | 23109.11 |
| BF16 AdaCode (reuse) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30 | 29.8141% | 735,952 | 14311.03 | 20644.51 | 17722.46 | 22621.05 |
| BF16 PivCo (online) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 33.7206% | 694,990 | 3256.87 | 4551.60 | 18157.16 | 36578.45 |
| BF16 PivCo (reuse) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 33.7206% | 694,990 | 3275.53 | 4567.71 | 17524.75 | 36684.66 |
| FP8 E4M3FN AdaCode (online) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；高异常率触发标量异常循环 | 12.4416% | 918,116 | 414.48 | 858.81 | 582.87 | 2268.11 |
| FP8 E4M3FN AdaCode (reuse) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；高异常率触发标量异常循环 | 12.4416% | 918,116 | 496.06 | 1120.12 | 615.54 | 2282.51 |
| FP8 E4M3FN PivCo (online) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 17.8765% | 861,127 | 1912.30 | 2411.44 | 9154.51 | 19500.77 |
| FP8 E4M3FN PivCo (reuse) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；先验未覆盖全 bin，先跑 scalar 直方图校验 | 17.8765% | 861,127 | 1767.20 | 2425.15 | 8499.10 | 21059.13 |
| FP8 E5M2 AdaCode (online) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；3-bit payload 走 NEON vqtbl2q_u8/vqtbl1q_u8 | 23.0309% | 807,080 | 1096.67 | 1708.13 | 2551.02 | 8306.93 |
| FP8 E5M2 AdaCode (reuse) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；3-bit payload 走 NEON vqtbl2q_u8/vqtbl1q_u8 | 23.0309% | 807,080 | 1705.46 | 3628.55 | 2640.28 | 8205.33 |
| FP8 E5M2 PivCo (online) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 29.9862% | 734,148 | 1830.51 | 2446.37 | 8056.95 | 19050.64 |
| FP8 E5M2 PivCo (reuse) | Apple M5 NEON，合成 gaussian，1 MiB，warmup=5/repeats=30；先验未覆盖全 bin，先跑 scalar 直方图校验 | 29.9862% | 734,148 | 1778.82 | 2449.35 | 7762.40 | 18878.97 |

### 4.2 1 MiB 合成 `zero_heavy` 分布对比（高零值集中 / 双峰）

| 实验组 | 配置说明 | 压缩率 | 压后字节（压前 1,048,576 B） | 1T 编码 (MB/s) | 4T 编码 (MB/s) | 1T 解码 (MB/s) | 4T 解码 (MB/s) |
|---|---|---|---|---|---|---|---|
| BF16 AdaCode (online) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30 | 13.5489% | 906,505 | 5145.34 | 7158.52 | 21978.81 | 24047.70 |
| BF16 AdaCode (reuse) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30 | 13.5489% | 906,505 | 19500.77 | 14488.00 | 21998.41 | 27946.75 |
| BF16 PivCo (online) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 33.9111% | 692,992 | 3173.90 | 4503.95 | 18416.26 | 37393.72 |
| BF16 PivCo (reuse) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 33.9111% | 692,992 | 3194.84 | 4529.08 | 17784.83 | 35848.75 |
| FP8 E4M3FN AdaCode (online) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；高异常率触发标量异常循环 | 12.4969% | 917,537 | 398.64 | 849.85 | 589.14 | 2313.88 |
| FP8 E4M3FN AdaCode (reuse) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；高异常率触发标量异常循环 | 12.4969% | 917,537 | 492.76 | 1120.05 | 613.21 | 2290.82 |
| FP8 E4M3FN PivCo (online) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 19.4675% | 844,444 | 1855.89 | 2362.99 | 9437.79 | 21059.13 |
| FP8 E4M3FN PivCo (reuse) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；先验未覆盖全 bin，先跑 scalar 直方图校验 | 19.4675% | 844,444 | 1723.39 | 2373.24 | 8774.69 | 21500.21 |
| FP8 E5M2 AdaCode (online) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；3-bit payload 走 NEON vqtbl2q_u8/vqtbl1q_u8 | 22.7423% | 810,106 | 1062.75 | 1623.60 | 1946.09 | 7429.04 |
| FP8 E5M2 AdaCode (reuse) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；3-bit payload 走 NEON vqtbl2q_u8/vqtbl1q_u8 | 22.7423% | 810,106 | 1466.67 | 3287.29 | 2266.99 | 7563.00 |
| FP8 E5M2 PivCo (online) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar | 30.4190% | 729,610 | 1864.41 | 2478.66 | 8337.18 | 19057.91 |
| FP8 E5M2 PivCo (reuse) | Apple M5 NEON，合成 zero_heavy，1 MiB，warmup=5/repeats=30；先验未覆盖全 bin，先跑 scalar 直方图校验 | 30.4190% | 729,610 | 1767.39 | 2492.53 | 7842.28 | 19569.19 |

### 4.3 1 MiB 合成 `uniform` 分布对比（随机均匀 / raw fallback 验证）

| 实验组 | 配置说明 | 压缩率 | 压后字节（压前 1,048,576 B） | 1T 编码 (MB/s) | 4T 编码 (MB/s) | 1T 解码 (MB/s) | 4T 解码 (MB/s) |
|---|---|---|---|---|---|---|---|
| BF16 AdaCode (online) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 10151.67 | 18857.92 | 81709.34 | 78518.55 |
| BF16 AdaCode (reuse) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 18111.37 | 17107.88 | 82646.38 | 82109.24 |
| BF16 PivCo (online) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 4437.64 | 6090.48 | 82373.70 | 79137.81 |
| BF16 PivCo (reuse) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 4487.88 | 6209.18 | 79012.58 | 79012.58 |
| FP8 E4M3FN AdaCode (online) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 4312.55 | 4306.64 | 81840.08 | 81706.16 |
| FP8 E4M3FN AdaCode (reuse) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 500.42 | 686.55 | 81971.23 | 87076.57 |
| FP8 E4M3FN PivCo (online) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 2769.28 | 3438.66 | 85021.97 | 78890.72 |
| FP8 E4M3FN PivCo (reuse) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；先验覆盖全部指数 bin，跳过直方图；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 6080.18 | 14142.14 | 78521.49 | 79015.56 |
| FP8 E5M2 AdaCode (online) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；3-bit payload 走 NEON vqtbl2q_u8/vqtbl1q_u8；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 4501.14 | 4508.39 | 81840.08 | 82106.02 |
| FP8 E5M2 AdaCode (reuse) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；3-bit payload 走 NEON vqtbl2q_u8/vqtbl1q_u8；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 509.50 | 784.10 | 83745.39 | 89081.30 |
| FP8 E5M2 PivCo (online) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；纯 PH，histogram=scalar；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 2884.17 | 3502.79 | 85160.07 | 79137.81 |
| FP8 E5M2 PivCo (reuse) | Apple M5 NEON，合成 uniform，1 MiB，warmup=5/repeats=30；先验覆盖全部指数 bin，跳过直方图；触发 raw fallback (+20 B 头) | -0.0019% | 1,048,596 | 6209.18 | 14471.40 | 78890.72 | 78766.27 |

### 4.4 合成 `gaussian` 全尺寸档压缩率（8 KiB – 8 MiB）

| 实验组 | 配置说明 | 8 KiB | 64 KiB | 256 KiB | 1 MiB | 4 MiB | 8 MiB |
|---|---|---|---|---|---|---|---|
| BF16 AdaCode | 合成 gaussian，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | 29.76% | 29.78% | 29.79% | 29.81% | 29.81% | 29.81% |
| BF16 PivCo | 合成 gaussian，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | 32.93% | 33.63% | 33.70% | 33.72% | 33.70% | 33.66% |
| FP8 E4M3FN AdaCode | 合成 gaussian，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | 12.77% | 12.49% | 12.45% | 12.44% | 12.45% | 12.45% |
| FP8 E4M3FN PivCo | 合成 gaussian，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | 17.74% | 17.90% | 17.89% | 17.88% | 17.90% | 17.90% |
| FP8 E5M2 AdaCode | 合成 gaussian，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | 22.97% | 23.05% | 23.05% | 23.03% | 23.04% | 23.05% |
| FP8 E5M2 PivCo | 合成 gaussian，online/reuse 与 1T/4T 压后字节一致，含完整线格式开销 | 29.50% | 30.01% | 30.05% | 29.99% | 29.99% | 29.99% |

### 4.5 合成 `gaussian` 全尺寸档吞吐扩展（online 模式，8 KiB – 8 MiB，MB/s）

| 实验组 | 配置说明 | 8 KiB | 64 KiB | 256 KiB | 1 MiB | 4 MiB | 8 MiB |
|---|---|---|---|---|---|---|---|
| BF16 AdaCode 1T 编码 | 合成 gaussian，online 模式，1T 编码吞吐（MB/s） | 3855.1 | 5242.9 | 5329.4 | 4889.4 | 4878.5 | 4677.7 |
| BF16 AdaCode 1T 解码 | 合成 gaussian，online 模式，1T 解码吞吐（MB/s） | 11570.6 | 18946.5 | 19122.7 | 17482.4 | 17680.4 | 17287.2 |
| BF16 AdaCode 4T 编码 | 合成 gaussian，online 模式，4T 编码吞吐（MB/s） | 176.8 | 1686.7 | 4190.1 | 8611.0 | 12768.9 | 14660.6 |
| BF16 AdaCode 4T 解码 | 合成 gaussian，online 模式，4T 解码吞吐（MB/s） | 346.4 | 3566.5 | 9518.1 | 23109.1 | 34983.0 | 43881.2 |
| BF16 PivCo 1T 编码 | 合成 gaussian，online 模式，1T 编码吞吐（MB/s） | 1771.2 | 3158.4 | 3553.5 | 3256.9 | 3304.4 | 3155.2 |
| BF16 PivCo 1T 解码 | 合成 gaussian，online 模式，1T 解码吞吐（MB/s） | 7022.7 | 17097.8 | 19122.0 | 18157.2 | 17717.7 | 17094.9 |
| BF16 PivCo 4T 编码 | 合成 gaussian，online 模式，4T 编码吞吐（MB/s） | 1787.1 | 2545.1 | 3998.3 | 4551.6 | 4808.4 | 4748.2 |
| BF16 PivCo 4T 解码 | 合成 gaussian，online 模式，4T 解码吞吐（MB/s） | 7019.7 | 8524.5 | 18396.7 | 36578.4 | 46165.3 | 47544.4 |
| FP8 E4M3FN AdaCode 1T 编码 | 合成 gaussian，online 模式，1T 编码吞吐（MB/s） | 983.1 | 695.0 | 450.8 | 414.5 | 415.0 | 424.9 |
| FP8 E4M3FN AdaCode 1T 解码 | 合成 gaussian，online 模式，1T 解码吞吐（MB/s） | 1771.2 | 940.7 | 618.0 | 582.9 | 594.2 | 593.8 |
| FP8 E4M3FN AdaCode 4T 编码 | 合成 gaussian，online 模式，4T 编码吞吐（MB/s） | 464.8 | 816.9 | 835.0 | 858.8 | 854.1 | 849.3 |
| FP8 E4M3FN AdaCode 4T 解码 | 合成 gaussian，online 模式，4T 解码吞吐（MB/s） | 949.8 | 2530.8 | 2492.2 | 2268.1 | 2211.5 | 2206.7 |
| FP8 E4M3FN PivCo 1T 编码 | 合成 gaussian，online 模式，1T 编码吞吐（MB/s） | 1500.9 | 1833.2 | 1938.2 | 1912.3 | 1894.5 | 1869.5 |
| FP8 E4M3FN PivCo 1T 解码 | 合成 gaussian，online 模式，1T 解码吞吐（MB/s） | 5781.2 | 8987.4 | 9059.0 | 9154.5 | 9033.4 | 8956.2 |
| FP8 E4M3FN PivCo 4T 编码 | 合成 gaussian，online 模式，4T 编码吞吐（MB/s） | 1478.4 | 1743.7 | 2201.7 | 2411.4 | 2458.4 | 2468.5 |
| FP8 E4M3FN PivCo 4T 解码 | 合成 gaussian，online 模式，4T 解码吞吐（MB/s） | 5618.7 | 5442.3 | 12633.5 | 19500.8 | 23069.4 | 26356.8 |
| FP8 E5M2 AdaCode 1T 编码 | 合成 gaussian，online 模式，1T 编码吞吐（MB/s） | 1598.4 | 1636.7 | 1407.6 | 1096.7 | 1032.2 | 1087.6 |
| FP8 E5M2 AdaCode 1T 解码 | 合成 gaussian，online 模式，1T 解码吞吐（MB/s） | 4469.2 | 4239.6 | 3761.7 | 2551.0 | 2124.1 | 2231.9 |
| FP8 E5M2 AdaCode 4T 编码 | 合成 gaussian，online 模式，4T 编码吞吐（MB/s） | 551.5 | 1415.7 | 1744.2 | 1708.1 | 1766.9 | 1785.0 |
| FP8 E5M2 AdaCode 4T 解码 | 合成 gaussian，online 模式，4T 解码吞吐（MB/s） | 871.9 | 5537.9 | 8726.1 | 8306.9 | 8104.9 | 7662.6 |
| FP8 E5M2 PivCo 1T 编码 | 合成 gaussian，online 模式，1T 编码吞吐（MB/s） | 1384.6 | 1857.0 | 1840.2 | 1830.5 | 1886.2 | 1867.2 |
| FP8 E5M2 PivCo 1T 解码 | 合成 gaussian，online 模式，1T 解码吞吐（MB/s） | 5312.6 | 8235.2 | 7994.1 | 8056.9 | 8244.7 | 8133.6 |
| FP8 E5M2 PivCo 4T 编码 | 合成 gaussian，online 模式，4T 编码吞吐（MB/s） | 1414.4 | 1582.4 | 2257.8 | 2446.4 | 2501.0 | 2458.3 |
| FP8 E5M2 PivCo 4T 解码 | 合成 gaussian，online 模式，4T 解码吞吐（MB/s） | 5316.0 | 5688.4 | 13301.1 | 19050.6 | 24221.2 | 24407.7 |

### 4.6 Apple M5 ARM64-NEON 关键现象与机制说明

1. **`pivco_fp8` reuse 与 online 耗时接近的机制说明**：当先验（prior）未覆盖全部 16（E4M3FN）或 32（E5M2）个指数 bin 时（`gaussian`、`zero_heavy` 均属此类），`pivco_fp8` 在 reuse 路径会先执行一遍 scalar 直方图校验以确认无未见符号，避免静默损坏编码流，因此 `pivco_fp8` reuse 与 online 编码耗时接近（如 1 MiB `gaussian` E5M2 1T online 1,830.51 MB/s vs reuse 1,778.82 MB/s）。反之，在 `uniform` 分布下先验覆盖了全部指数 bin（`all_symbols_covered=true`），`pivco_fp8` reuse 跳过直方图并直接触发快速路径，4T 编码吞吐跃升至 14,142–14,471 MB/s（1 MiB）。
2. **E4M3FN AdaCode 在高异常率合成分布下吞吐偏低的根因**：E4M3FN 仅有 4-bit 指数（16 bin），在 `gaussian` / `zero_heavy` 分布下最优 `nbits=2` 仅覆盖 3 个 bin，异常率偏高，使 `adacode_fp8` 的 NEON 异常检测（`vmaxvq_u8(is_exc) != 0`）几乎每 16 字节必命中，回退到带分支的标量异常收集与逐异常解码循环，且每块（1024 元素）存在 `std::vector` 堆分配。因此在 1 MiB `gaussian` 下 E4M3FN AdaCode 1T 编/解码仅为 414.48 / 582.87 MB/s，而 PivCo-Huffman 查表路径达到 1,912.30 / 9,154.51 MB/s（4T 解码 19,500.77 MB/s，8 MiB 达 26,356.81 MB/s），且压缩率高 +5.43 个百分点（17.88% vs 12.44%）。
3. **BF16 与 E5M2 的吞吐/压缩率 tradeoff**：
   - **BF16（`gaussian` 1 MiB / 8 MiB）**：与 x86-AVX2 归档 A 的趋势一致——PivCo 压缩率高约 +3.85–3.91 个百分点（33.72% vs 29.81%），4T 解码更快（1 MiB 36,578 vs 23,109 MB/s；8 MiB 47,544 vs 43,881 MB/s），但 1T 与 4T 编码仍慢于 AdaCode（尤其在 reuse 下 AdaCode 4T 编码可达 20,645–39,627 MB/s）。
   - **E5M2（`gaussian` 1 MiB）**：PivCo 压缩率高 +6.96 个百分点（29.99% vs 23.03%）；online 模式下 PivCo 编解码双向更快（1T 编 1,831 vs 1,097 MB/s，4T 解 19,051 vs 8,307 MB/s）；reuse 模式下 AdaCode 4T 编码反超（3,629 vs 2,449 MB/s），PivCo 4T 解码仍保持显著优势（18,879 vs 8,205 MB/s）。
   - **`zero_heavy` 双峰分布（1 MiB）**：PivCo 在 BF16（33.91% vs 13.55%，+20.36 百分点）、E4M3FN（19.47% vs 12.50%，+6.97 百分点）、E5M2（30.42% vs 22.74%，+7.68 百分点）上压缩率优势进一步扩大，因 Huffman 可同时给零值峰与主分布峰分配短码字，而单窗口 contiguous 难以兼顾。
   - **小张量（8 KiB / 64 KiB）4T 退化**：在 8 KiB 下，AdaCode 4T 线程调度开销远大于计算时间（BF16 4T 编码降至 176.8 MB/s），PivCo 因小块自动串行化保持 1,787 MB/s；4T 并行增益主要在 `≥ 256 KiB`（解码）与 `≥ 1 MiB`（编码）体现。
   - **`uniform` raw fallback 验证**：全部 3 种 dtype × 2 种 codec 在所有 6 档尺寸上均正确触发 raw fallback（压后 = 压前 + 20 B 头，1 MiB 压缩率 `-0.0019%`，8 MiB `-0.0002%`），解码吞吐接近内存拷贝带宽（1 MiB 约 78.5–89.1 GB/s）。

---

## 5. 产物索引与复算核验摘要

| 实验组 | 配置说明 | 原始产物路径 | 核验状态 |
|---|---|---|---|
| 归档 A：x86-AVX2 真实 BF16 | Ryzen 7 9800X3D，7,824 张量，原始档案未改动 | `benchmarks/pivco_mt_opt_full_avx2/` | 7,824/7,824 bit-exact，1T/4T 一致，failed=0 |
| 归档 B：Kunpeng-920 真实 FP8 | 内网 `act_dump_fp8` Python 参考实现，原始档案未改动 | `docs/reports/fp8_adacode_intranet_results.md` | 256/256 roundtrip PASS，errors=0，字节数复算一致 |
| 新增 C：Apple M5 ARM64-NEON | 合成 3 分布 × 6 尺寸，432 行全矩阵 | `benchmarks/neon_bf16_fp8_compare/` | 432/432 failed=0，公式最大偏差 `4.912e-05` pp，ISA 全一致 |
