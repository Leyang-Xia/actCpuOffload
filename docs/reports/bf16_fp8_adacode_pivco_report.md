# BF16 与 FP8 激活压缩评测报告（AdaCode vs PivCo-Huffman）

> 口径：压缩率 = (1 - 压后大小 / 压前大小) × 100%，压后大小含完整线格式开销（header、码表、块表、payload、padding、raw fallback 头）；吞吐为 原始字节 / 中位数耗时（MB/s，按 10^6 B/s），× 只用于吞吐加速比。各平台与真实/合成数据域分节隔离。鲲鹏-920 与 Apple M5 分表展示。
> 版本：分支 feat/codec-bf16-fp8-pivco，HEAD `00fd45e`。鲲鹏-920 最新数字为 `00fd45e` 绑定 node0（`numactl --cpunodebind=0 --membind=0`）的 1T、8 MiB 回传；Apple M5 数字为 2026-12-30 09:40（UTC+8）`00fd45e` 同批次 432 组实测。

## 核心结论与选型建议

1. **核心权衡：PivCo 压缩率更高，AdaCode 在多数代表档吞吐更高。** M5 合成 gaussian 上，PivCo 压缩率领先 BF16 +3.85～+3.91、E4M3FN +5.43～+5.45、E5M2 +6.94～+6.96 个百分点。M5 的 1 MiB / 8 MiB 代表档（gaussian 与 zero_heavy）上，AdaCode 编码均高于 PivCo；解码仅 gaussian 1 MiB E5M2 reuse 4T 例外（AdaCode 15,882.5 vs PivCo 16,267.5 MB/s）。
2. **鲲鹏-920（`00fd45e`，node0 绑定，1T，8 MiB）**：离线 BF16 上，PivCo online 编码 1,146.4 MB/s，AdaCode online 编码 1,162.8 MB/s，基本持平；此前“BF16 PivCo online 超过 AdaCode”是未绑核时跨会话波动把 AdaCode 拉低到 1,030.2 MB/s 造成的。PivCo online 解码 2,814.1 MB/s，高于 AdaCode 的 2,128.0 MB/s。真实 E4M3 上，AdaCode online 编码 1,008.6 / 998.2 MB/s（tensor / token），高于 PivCo 的 848.6 / 820.8 MB/s。相对同会话 `0dc1efe`（双方均绑定 node0，10 轮中位数），PivCo 编码变化为：E4M3 +12.8%（online）/ +19.7%（reuse），BF16 +10.2% / +0.3%，E5M2 +3.3% / +5.2%。上述鲲鹏数字均转录自内网回传正文，原始 CSV 未带回本地复算。
3. **Apple M5（2026-12-30 09:40 UTC+8，`00fd45e` 同批次 432 组）**：432/432 `roundtrip_ok=true`，`failed=0`；432/432 `comp_bytes` 与更新前归档（2026-12-26 15:13）一致。相对该归档，1 MiB / 8 MiB 非 uniform 代表档的 1T 编码中位变化：AdaCode 0.988×，PivCo 1.174×；同范围 4T 编码中位变化：AdaCode 0.778×，PivCo 0.873×。4T 下降在随后一次完整复跑中仍然存在。8 KiB 4T 上，BF16 AdaCode gaussian online 解码由 929.6 升至 12,281.9 MB/s，与同档 1T 的 11,570.6 MB/s 接近。
4. **选型建议**：
   - 编码/解码耗时敏感、频繁重编码、以 reuse 复用先验为主，或真实 FP8 激活：选 **AdaCode**。鲲鹏 `00fd45e` 真实 E4M3 的 online 编码仍是 AdaCode 更高。
   - 存储或传输容量优先、编码只做一次且可离线、能接受更低编码吞吐：选 **PivCo**，尤其是 BF16 高零值分布（M5 zero_heavy 上 PivCo 压缩率高约 20.3 个百分点）。鲲鹏离线 BF16 的 `00fd45e` node0 绑定 1T 上，online 编码 PivCo 1,146.4 与 AdaCode 1,162.8 MB/s 基本持平，解码仍是 PivCo 更高（2,814.1 vs 2,128.0 MB/s），选型需按平台和数据域分开看。
   - 8 KiB 级小输入 4T（M5 合成 gaussian）：BF16、E4M3FN、E5M2 的 AdaCode 编码与解码均高于同档 PivCo。BF16 gaussian online 4T 编码 4,273.3 vs 2,069.2 MB/s，解码 12,281.9 vs 7,281.8 MB/s。

**鲲鹏-920 核心结论表**（`00fd45e`，node0 绑定，1T，8 MiB；转录自内网回传正文，原始 CSV 未带回本地复算）

| 实验组 | 配置说明 | online 编码 (MB/s) | online 解码 (MB/s) | reuse 编码 (MB/s) | reuse 解码 (MB/s) |
|---|---|---|---|---|---|
| BF16 AdaCode | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 BF16，8 MiB，1T | 1,162.8 | 2,128.0 | 2,067.3 | 2,177.3 |
| BF16 PivCo（tensor 轮） | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 BF16，8 MiB，1T，tensor 轮 | 1,146.4 | 2,814.1 | 1,405.0 | 2,817.3 |
| BF16 PivCo（token 轮） | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 BF16，8 MiB，1T，token 轮；本轮只给出 PivCo 编码 | 1,115.4 | — | 1,371.3 | — |
| E4M3 AdaCode（tensor） | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3 激活，per-tensor scale，8 MiB，1T | 1,008.6 | 1,304.9 | 1,779.3 | 1,268.2 |
| E4M3 AdaCode（token） | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3 激活，per-token scale，8 MiB，1T | 998.2 | 1,204.2 | 1,783.6 | 1,309.8 |
| E4M3 PivCo（tensor） | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3 激活，per-tensor scale，8 MiB，1T | 848.6 | 1,235.3 | 1,311.2 | 1,144.4 |
| E4M3 PivCo（token） | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3 激活，per-token scale，8 MiB，1T | 820.8 | 1,180.3 | 1,237.7 | 1,175.7 |
| E5M2 PivCo（tensor 轮） | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 gaussian E5M2，8 MiB，1T，tensor 轮 | 712.1 | — | 945.5 | — |
| E5M2 PivCo（token 轮） | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 gaussian E5M2，8 MiB，1T，token 轮 | 717.4 | — | 941.8 | — |

**Apple M5 核心结论表**（`00fd45e`，合成 gaussian，8 MiB，online，1T）

| 实验组 | 配置说明 | AdaCode 压缩率 | PivCo 压缩率 | AdaCode 编码 (MB/s) | PivCo 编码 (MB/s) | AdaCode 解码 (MB/s) | PivCo 解码 (MB/s) |
|---|---|---|---|---|---|---|---|
| BF16 gaussian online 1T | Apple M5 ARM64-NEON，`00fd45e`，合成 gaussian，8 MiB，online，1T | 29.81% | 33.66% | 6,529.1 | 4,767.2 | 17,737.3 | 16,359.4 |
| E4M3FN gaussian online 1T | Apple M5 ARM64-NEON，`00fd45e`，合成 gaussian，8 MiB，online，1T | 12.45% | 17.90% | 5,176.9 | 3,539.5 | 10,359.0 | 8,099.2 |
| E5M2 gaussian online 1T | Apple M5 ARM64-NEON，`00fd45e`，合成 gaussian，8 MiB，online，1T | 23.05% | 29.99% | 4,213.4 | 3,096.2 | 8,193.0 | 7,503.1 |

**x86-AVX2 历史核心结论表**（真实 BF16，历史档案）

| 实验组 | 配置说明 | AdaCode 压缩率 | PivCo 压缩率 | AdaCode 编码 (MB/s) | PivCo 编码 (MB/s) | AdaCode 解码 (MB/s) | PivCo 解码 (MB/s) |
|---|---|---|---|---|---|---|---|
| x86 真实 BF16 online（历史） | Ryzen 7 9800X3D x86-AVX2，真实 BF16 7,824 张量，online；吞吐为字节加权；AdaCode 为更好的 AdaCode | 29.4331% | 33.1085% | 6,002.3 | 3,093.8 | 17,062.8 | 13,618.0 |

---

## 1. 鲲鹏-920 ARM64-NEON 实测（`00fd45e`，node0 绑定，1T，8 MiB）

> 本节 `00fd45e` 数字均绑定 node0（`numactl --cpunodebind=0 --membind=0`），转录自内网回传正文，原始 CSV 未带回本地复算。本轮只采集 1T、8 MiB。BF16 为离线 BF16，E4M3 为真实激活，E5M2 为离线 gaussian；三者数据域分开，不跨数据域比较。回传未给出本轮压缩率，本节不补写压缩率。

### 1.1 离线 BF16（8 MiB，1T）

| 实验组 | 配置说明 | 编码 (MB/s) | 解码 (MB/s) | 编码 cycles/byte | 编码 instr/byte | 编码 IPC | 解码 cycles/byte |
|---|---|---|---|---|---|---|---|
| BF16 AdaCode online | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 BF16，8 MiB，online，1T | 1,162.8 | 2,128.0 | 2.313 | 4.545 | 1.96 | 1.372 |
| BF16 AdaCode reuse | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 BF16，8 MiB，reuse，1T | 2,067.3 | 2,177.3 | 1.358 | 1.938 | 1.43 | 1.331 |
| BF16 PivCo online（tensor 轮） | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 BF16，8 MiB，online，1T，tensor 轮 | 1,146.4 | 2,814.1 | 2.361 | 4.016 | 1.70 | 1.081 |
| BF16 PivCo online（token 轮） | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 BF16，8 MiB，online，1T，token 轮；本轮只给出编码 | 1,115.4 | — | 2.406 | 4.026 | — | — |
| BF16 PivCo reuse（tensor 轮） | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 BF16，8 MiB，reuse，1T，tensor 轮 | 1,405.0 | 2,817.3 | 1.951 | 3.316 | 1.70 | 1.081 |
| BF16 PivCo reuse（token 轮） | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 BF16，8 MiB，reuse，1T，token 轮；本轮只给出编码 | 1,371.3 | — | — | — | — | — |

PivCo 编码热点（Part C self 采样占比）：

| 实验组 | 配置说明 | 热点 1 | 热点 2 | 热点 3 | 热点 4 | 热点 5 |
|---|---|---|---|---|---|---|
| BF16 PivCo online encode | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 BF16，8 MiB，online，1T | `compute_exponent_histogram` 30.17% | `slot_enc_init_neon` 22.86% | `part_full_neon` 12.16% | `encode_impl lambda#2` 11.74% | `slot_enc_partition_right_neon` 9.64% |
| BF16 PivCo reuse encode | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 BF16，8 MiB，reuse，1T | `slot_enc_init_neon` 28.89% | `prior_covers_slice` 15.36% | `lambda#2` 13.36% | `part_full_neon` 13.13% | `partition_right` 12.76% |

### 1.2 真实 FP8 E4M3 激活（8 MiB，1T）

> 真实激活数据。tensor / token 为两种 scale 导出。

| 实验组 | 配置说明 | 编码 (MB/s) | 解码 (MB/s) | 编码 cycles/byte | 编码 instr/byte | 编码 IPC |
|---|---|---|---|---|---|---|
| E4M3 AdaCode online tensor | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-tensor scale，online，1T，8 MiB | 1,008.6 | 1,304.9 | 2.658 | 5.928 | 2.23 |
| E4M3 AdaCode online token | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-token scale，online，1T，8 MiB | 998.2 | 1,204.2 | 2.687 | 5.903 | 2.20 |
| E4M3 AdaCode reuse tensor | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-tensor scale，reuse，1T，8 MiB | 1,779.3 | 1,268.2 | 1.561 | 3.229 | 2.07 |
| E4M3 AdaCode reuse token | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-token scale，reuse，1T，8 MiB | 1,783.6 | 1,309.8 | 1.552 | 3.199 | 2.06 |
| E4M3 PivCo online tensor | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-tensor scale，online，1T，8 MiB | 848.6 | 1,235.3 | 3.137 | 7.286 | 2.32 |
| E4M3 PivCo online token | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-token scale，online，1T，8 MiB | 820.8 | 1,180.3 | 3.247 | 7.523 | 2.32 |
| E4M3 PivCo reuse tensor | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-tensor scale，reuse，1T，8 MiB | 1,311.2 | 1,144.4 | 2.079 | 4.586 | 2.21 |
| E4M3 PivCo reuse token | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-token scale，reuse，1T，8 MiB | 1,237.7 | 1,175.7 | 2.197 | 4.821 | 2.19 |

| 实验组 | 配置说明 | 热点 1 | 热点 2 | 热点 3 | 热点 4 | 热点 5 |
|---|---|---|---|---|---|---|
| E4M3 PivCo online encode tensor | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-tensor scale，online encode，1T，8 MiB | `compute_exponent_histogram` 34.49% | `part_full_neon` 19.65% | `partition_right` 13.28% | `lambda#2` 11.70% | `slot_enc_init_neon` 4.46% |
| E4M3 PivCo online encode token | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-token scale，online encode，1T，8 MiB | `compute_exponent_histogram` 33.19% | `part_full_neon` 23.05% | `lambda#2` 11.79% | `partition_right` 9.28% | `partition_none` 4.75% |
| E4M3 PivCo reuse encode tensor | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-tensor scale，reuse encode，1T，8 MiB | `part_full_neon` 30.65% | `partition_right` 19.18% | `lambda#2` 17.14% | `slot_enc_init_neon` 6.04% | libc 4.57% |
| E4M3 PivCo reuse encode token | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-token scale，reuse encode，1T，8 MiB | `part_full_neon` 38.18% | `lambda#2` 15.44% | `partition_right` 13.68% | `partition_none` 8.12% | `slot_enc_init_neon` 5.35% |

### 1.3 离线 gaussian E5M2（8 MiB，1T）

> 离线合成 gaussian，不是真实激活。tensor 轮 / token 轮是两次采集。回传只给出 PivCo 编码。

| 实验组 | 配置说明 | online 编码 (MB/s) | reuse 编码 (MB/s) |
|---|---|---|---|
| E5M2 PivCo tensor 轮 | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 gaussian E5M2，8 MiB，1T，tensor 轮 | 712.1 | 945.5 |
| E5M2 PivCo token 轮 | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 gaussian E5M2，8 MiB，1T，token 轮 | 717.4 | 941.8 |

### 1.4 同会话 A/B（`00fd45e` vs `0dc1efe`，node0 绑定，1T）

| 实验组 | 配置说明 | 8 MiB online 编码变化 | 8 MiB reuse 编码变化 | 1 MiB online 编码变化 | 1 MiB reuse 编码变化 |
|---|---|---|---|---|---|
| E4M3 PivCo | 鲲鹏-920 ARM64-NEON，同会话 A/B，node0 绑定，10 轮中位数，1T，`00fd45e` 相对 `0dc1efe` | +12.8% | +19.7% | +13.3% | +16.5% |
| BF16 PivCo | 鲲鹏-920 ARM64-NEON，同会话 A/B，node0 绑定，10 轮中位数，离线 BF16，1T，`00fd45e` 相对 `0dc1efe` | +10.2% | +0.3% | +8.9% | +0.3% |
| E5M2 PivCo | 鲲鹏-920 ARM64-NEON，同会话 A/B，node0 绑定，10 轮中位数，离线 gaussian，1T，`00fd45e` 相对 `0dc1efe` | +3.3% | +5.2% | +3.8% | +4.7% |

### NUMA 影响（8 MiB，1T，10 轮中位数）

| 实验组 | 配置说明 | 相对 node0 绑定的变化 |
|---|---|---|
| 不绑定 | 鲲鹏-920 ARM64-NEON，`00fd45e`，8 MiB，1T，不绑定相对 `numactl --cpunodebind=0 --membind=0` | −0.6…0.0% |
| 跨节点 | 鲲鹏-920 ARM64-NEON，`00fd45e`，8 MiB，1T，CPU 在 node0、内存在 node4，相对 node0 绑定 | encode −0.7…−2.6%；decode −6.1% |

- 绑定 node0 后：L1d miss 1.27–4.11%，LLC miss 2.82–8.72%（未绑定轮次的 LLC 18–21% 离群值消失），branch miss 0.18–2.56%；cpu-migrations 为 0；context-switch 大多为 0–14，最大 109。
- BF16 12 桶阈值仍是原型默认值。BF16 token 轮：PivCo online 编码 1,115.4 MB/s（instr/byte 4.026，cycles/byte 2.406，`compute_exponent_histogram` 30.48%）；PivCo reuse 编码 1,371.3 MB/s（`prior_covers_slice` 15.81%）。

### 解码侧微架构分析（Part D）

> 来源：鲲鹏-920 `105bc09`，1T，online，`--phase decode`，8 MiB，node0 绑定（`numactl --cpunodebind=0 --membind=0`），只跑 `--decode-only`。perf 5.15.224，paranoid=4。数字转录自内网纯文本回传，原始 perf 数据未带回本地复算。热点占比来自本轮同一次 perf record。
> 数据域：BF16 为离线 gaussian 8 MiB；E4M3 为真实 `act_dump_fp8`，tensor / token 分开采集。BF16 与 E4M3 的差异不归因于 dtype。
> Top-5 中标注「预编码」的条目是计时循环外的一次性预编码，占比均 <2%，不属于解码路径。
> 下表 Part A 计数（cycles/byte、instr/byte、IPC、L1d / LLC / branch miss）以及对照用的 online 解码 MB/s，均来自同机 `00fd45e` node0 绑定轮次。本轮 Part D 的 decode MB/s 相对该轮有会话漂移，不跨会话比较本轮漂移后的 decode MB/s，也不据此比较 AdaCode 与 PivCo 的解码吞吐。

六组 online decode Top-5 self%：

| 实验组 | 配置说明 | 热点 1 | 热点 2 | 热点 3 | 热点 4 | 热点 5 |
|---|---|---|---|---|---|---|
| BF16 AdaCode online decode | 鲲鹏-920 ARM64-NEON，`105bc09`，node0 绑定，离线 gaussian BF16，8 MiB，online，1T，Part D | `dispatch_decode_block_range` 90.68% | `dispatch_encode_block_range` 1.70%（预编码） | `compute_exponent_histogram` 1.40%（预编码） | — | — |
| E4M3 AdaCode online decode tensor | 鲲鹏-920 ARM64-NEON，`105bc09`，node0 绑定，真实 E4M3，per-tensor scale，8 MiB，online，1T，Part D | `decode_block_fused_neon<E4M3FN,3>` 92.92% | `encode_block_fused` 1.45%（预编码） | `compute_exponent_histogram` 0.94%（预编码） | `decode_impl` 0.69% | — |
| E4M3 AdaCode online decode token | 鲲鹏-920 ARM64-NEON，`105bc09`，node0 绑定，真实 E4M3，per-token scale，8 MiB，online，1T，Part D | `decode_block_fused_neon<E4M3FN,3>` 93.91% | `encode_block_fused` 1.22%（预编码） | `compute_exponent_histogram` 0.95%（预编码） | `decode_impl` 0.37% | — |
| BF16 PivCo online decode | 鲲鹏-920 ARM64-NEON，`105bc09`，node0 绑定，离线 gaussian BF16，8 MiB，online，1T，Part D | `pivco_bf16::decode_impl` 32.82% | `merge_vec_vec_neon` 21.57% | `merge_cst_vec_neon` 18.85% | `merge_cst_cst_neon` 8.14% | `compute_exponent_histogram` 1.47%（预编码） |
| E4M3 PivCo online decode tensor | 鲲鹏-920 ARM64-NEON，`105bc09`，node0 绑定，真实 E4M3，per-tensor scale，8 MiB，online，1T，Part D | `pivco_fp8::decode_impl::<lambda>` 45.14% | `merge_vec_vec_neon` 22.24% | `merge_cst_vec_neon` 13.15% | `vert512_merge_neon` 5.10% | `merge_cst_cst_neon` 2.88% |
| E4M3 PivCo online decode token | 鲲鹏-920 ARM64-NEON，`105bc09`，node0 绑定，真实 E4M3，per-token scale，8 MiB，online，1T，Part D | `pivco_fp8::decode_impl::<lambda>` 41.52% | `merge_vec_vec_neon` 26.09% | `merge_cst_cst_neon` 12.64% | `merge_cst_vec_neon` 8.37% | `compute_exponent_histogram` 0.92%（预编码） |

回传未列出的 Top-5 位置记为 —。BF16 PivCo 的 merge 三项合计 48.56%；E4M3 PivCo tensor 的 merge 四项合计 43.37%，token 的 merge 三项合计 47.10%。tensor 有 `vert512_merge_neon` 5.10%，token 的 `merge_cst_cst_neon` 为 12.64%、tensor 为 2.88%，这是同一真实 E4M3 数据域内 tensor / token 的 PH 树节点构成差异。

热点函数与内层循环指令构成（循环列为 指令 / NEON / 标量 / 访存 / 栈）：

| 实验组 | 配置说明 | 第 1 热点指令 | 热点指令 self% | 内层循环 指令/NEON/标量/访存/栈 | 循环采样占比 | 热点函数整体 指令/NEON/访存/栈 |
|---|---|---|---|---|---|---|
| BF16 AdaCode online decode | 鲲鹏-920 ARM64-NEON，`105bc09`，node0 绑定，离线 gaussian BF16，8 MiB，online，1T，Part D | `ldr d1,[x21,x24,lsl #3]` | 45.71% | 55/33/22/13/0 | 99.80% | `dispatch_decode_block_range` 1294/197/286/41 |
| E4M3 AdaCode online decode tensor | 鲲鹏-920 ARM64-NEON，`105bc09`，node0 绑定，真实 E4M3，per-tensor scale，8 MiB，online，1T，Part D | `ldrb w0,[x5,w0,uxtw]` | 46.34% | 93/63/30/23/0 | 94.95% | `decode_block_fused_neon` 494/151/115/23 |
| E4M3 AdaCode online decode token | 鲲鹏-920 ARM64-NEON，`105bc09`，node0 绑定，真实 E4M3，per-token scale，8 MiB，online，1T，Part D | `ldrb w0,[x5,w0,uxtw]` | 37.03% | 93/63/30/23/0 | 95.78% | `decode_block_fused_neon` 494/151/115/23 |
| BF16 PivCo online decode | 鲲鹏-920 ARM64-NEON，`105bc09`，node0 绑定，离线 gaussian BF16，8 MiB，online，1T，Part D | `ldr q3,[x6,x0]` | 74.38% | 13/8/5/2/0 | 99.17% | `pivco_bf16::decode_impl` 1437/68/438/244 |
| E4M3 PivCo online decode tensor | 鲲鹏-920 ARM64-NEON，`105bc09`，node0 绑定，真实 E4M3，per-tensor scale，8 MiB，online，1T，Part D | `ldr d1,[x4,x1]` | 50.87% | 23/17/6/3/0 | 99.29% | `pivco_fp8::decode_impl::<lambda>` 777/154/159/20 |
| E4M3 PivCo online decode token | 鲲鹏-920 ARM64-NEON，`105bc09`，node0 绑定，真实 E4M3，per-token scale，8 MiB，online，1T，Part D | `ldr d1,[x4,x1]` | 50.60% | 23/17/6/3/0 | 99.57% | `pivco_fp8::decode_impl::<lambda>` 777/154/159/20 |

- BF16 AdaCode 的 `ldr d1` 是 `kExpandTable` 的数据相关表载入。E4M3 AdaCode 的 `ldrb` 是 `kPopcnt8[mask]` 标量 popcount 查表；token 的下一条热点是 `ldr d19` 7.54%。
- BF16 PivCo 的 `ldr q3` 是 `merge_bf16_range` 读取 `exp_buf`。E4M3 PivCo 的 `ldr d1` 是 `join_e4m3_range` 读取 packed payload；token 的下一条热点是 `mov d3,v1.d[0]` 14.48%。
- 六组热点内层循环的栈访问均为 0。函数整体的栈计数来自 prologue / epilogue / setup，不是内层循环 spill。六组热点循环都以 NEON 为主。

同机 `00fd45e` node0 绑定轮次的 online decode Part A 计数：

| 实验组 | 配置说明 | online 解码 (MB/s) | 解码 cycles/byte | 解码 instr/byte | 解码 IPC | L1d miss | LLC miss | branch miss |
|---|---|---|---|---|---|---|---|---|
| BF16 AdaCode online decode | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 gaussian BF16，8 MiB，online，1T | 2,128.0 | 1.372 | 1.903 | 1.39 | 1.30% | 7.22% | 0.21% |
| BF16 PivCo online decode | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，离线 gaussian BF16，8 MiB，online，1T | 2,814.1 | 1.081 | 1.867 | 1.73 | 3.64% | 8.72% | 0.90% |
| E4M3 AdaCode online decode tensor | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-tensor scale，8 MiB，online，1T | 1,304.9 | 2.135 | 3.308 | 1.55 | 2.32% | 5.54% | 2.56% |
| E4M3 PivCo online decode tensor | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-tensor scale，8 MiB，online，1T | 1,235.3 | 2.268 | 4.148 | 1.83 | 3.37% | 7.69% | 1.22% |
| E4M3 AdaCode online decode token | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-token scale，8 MiB，online，1T | 1,204.2 | 2.296 | 3.289 | 1.43 | 2.30% | 5.36% | 2.55% |
| E4M3 PivCo online decode token | 鲲鹏-920 ARM64-NEON，`00fd45e`，node0 绑定，真实 E4M3，per-token scale，8 MiB，online，1T | 1,180.3 | 2.359 | 4.595 | 1.95 | 3.14% | 7.02% | 1.29% |

六组 L1d miss 为 1.30–3.64%，LLC miss 为 5.36–8.72%。load 附近的停顿更符合 load-use 延迟，而不是 cache miss。

**微架构归因**

- **perf 采样 skid**：本轮没有 ARM SPE。cycles 采样记录的是中断被取到时的 PC，可能落在停顿指令本身、其后若干条，或最老未退休指令，方向和距离不确定。因此 BF16 PivCo 的 `ldr q3`（74.38%）和 E4M3 PivCo 的 `ldr d1`（50.87% / 50.60%）占比高，不能据此断定该 load 在等待前一条指令。这两条 load 的地址都来自循环归纳变量，没有地址依赖停顿。E4M3 token PivCo 中 `ldr d1` 的下一条 `mov d3,v1.d[0]` 只占 14.48%，也不支持采样系统性落到下一条消费者。
- **BF16 AdaCode**：`kExpandTable` 链为 `cmeq → addp×3 → umov → ldr → tbl`，只在迭代内串行。循环携带状态只有 `exc_cursor`，`kExpandTable` 的结果只进入本迭代的 `tbl` / `bsl` / `st2`，OoO 可以跨迭代重叠这条链。45.71% 说明该 load 附近有停顿，但不能推出它位于循环携带关键路径。同机 `00fd45e` 上，BF16 AdaCode 与 BF16 PivCo 的解码 instr/byte 为 1.903 与 1.867，IPC 为 1.39 与 1.73，cycles/byte 为 1.372 与 1.081。指令数接近，差距来自 IPC。IPC 差距是事实，把它归到这条链上仍是推断。
- **E4M3 AdaCode**：4 次 `kPopcnt8` 的 `ldrb` 只依赖本迭代 mask，彼此独立，可以并行发出。真正串行、并进入循环携带 `exc_pos` 的，是随后 4 条 `add`。这些 popcount 结果还用于本迭代的异常数据 load，因此也在迭代内链上，但不是 4 次串行 load。branch miss 为 2.56%（tensor）/ 2.55%（token），是六组最高；同数据域 PivCo 为 1.22% / 1.29%。
- **PivCo BF16**：`pivco_decode` 先写完整块 32,768 个元素并返回，之后 `merge_bf16_range` 才从 `i=0` 开始读 `exp_buf`。这段间隔远超 store buffer，读到的是 L1 或 L2 中的数据，不是刚写入就读回。`exp_buf` 为 32 KiB，merge 同时流式读 `sign_mass` 并写输出，工作集可超过 64 KiB L1d，部分行可能落到 L2；L1d miss 3.64% 表明多数仍命中。无论命中 L1 还是 L2，成本都是整块 `exp_buf` 多一次写入再读取的往返。融合的动机是消去这次整块往返。E4M3 的 `ldr d1` 读的是 `payload_packed`，来自压缩流、在编码期写入，同样与写后立即读回无关。

**解码优化空间**（按优先级，均要求 100% bit-exact；收益为指令与依赖链推断，需鲲鹏 A/B 确认）

| 实验组 | 配置说明 | 优先级 | 改动 | 规模 | 预估解码收益 | 风险 |
|---|---|---|---|---|---|---|
| E4M3 AdaCode decode | 鲲鹏-920 ARM64-NEON，解码优化候选，真实 E4M3，100% bit-exact | 1 | 用 NEON `cnt` 加向量前缀，替代 4×`kPopcnt8` `ldrb` 与串行 `add` | 本仓 `adacode_fp8.cpp`，约 20–40 行 | +3–8% | 低；先做小原型，确认 `cnt` 结果取到 GPR 的代价 |
| PivCo BF16 decode | 鲲鹏-920 ARM64-NEON，解码优化候选，离线 gaussian BF16，100% bit-exact | 2 | 融合 PH 根 merge 与 `merge_bf16_range`，消去整块 `exp_buf` 读写往返 | vendored `neon.h` 或本仓，约 150–300 行 | +5–12% | 需覆盖全部根节点形态，并保持尾部语义 |
| PivCo E4M3 decode | 鲲鹏-920 ARM64-NEON，解码优化候选，真实 E4M3，100% bit-exact | 3 | 先将 `join_e4m3_range` 展开到每次 16B payload / 32 元素，后续再做 join 与 PH 解码融合 | 展开在本仓 `fp8_bitops.hpp`，约 30 行 | 展开 +2–5%；融合 +4–10% | 展开为低风险，适合先做；`adacode_fp8` 尾部也调用 `join_e4m3_range` |

不建议投入：

- BF16 AdaCode 无异常快路径：`adacode.cpp:1427–1438` 已有该路径。
- `exp_buf` 预取：顺序访问已由硬件预取覆盖，预估收益约 0。
- 把 `kExpandTable` 并入 `vqtbl`：该表为 256×8 = 2 KiB，单条 `vqtbl` 只能查 16–64 B，不能直接替代。
- BF16 mask 软件流水：mask 与 `exc_cursor` 无关，OoO 已可跨迭代重叠，收益不确定，并增加寄存器压力。

BF16 AdaCode 的 IPC 差距真实，但上述 BF16 AdaCode 方向的预期收益低或不确定。宜先用 PMU 事件或热点前后指令的样本分布确认停顿来源，再决定是否投入。


> 以下 `1c9d25e` 表格仅作历史 4T 参考。`00fd45e` 本轮鲲鹏只采集 1T 8 MiB，不与下表混在同一张表。
> 节点 61.47.17.66（Kunpeng-920，aarch64，4 socket × 48 = 192 核，最高 2600 MHz，1005 GiB，8 NUMA，未绑核）；cmake 3.22.1，g++ 11.4.0，Release 构建于 native/build-kunpeng。
> 历史数字均转录自 2026-12-25 15:17–15:21 CST 内网对 `1c9d25e` 的回传正文，原始 CSV 未带回本地复算。

### 1.5 历史 `1c9d25e` 4T 参考（`00fd45e` 本轮仅采集 1T 8 MiB）

#### 历史真实 FP8 E4M3 激活（`1c9d25e`）

> act_dump_fp8/{tensor,token}，128+128 个文件，(274,1,2048)，561,152 元素/文件；2048/2048 roundtrip PASS；压缩率与吞吐均按字节加权；256/256 个文件的 C++ AdaCode comp_bytes 与 Python 参考实现逐字节一致。

| 实验组 | 配置说明 | 文件数 | AdaCode 压缩率 | PivCo 压缩率 | AdaCode 编码 (MB/s) | PivCo 编码 (MB/s) | AdaCode 解码 (MB/s) | PivCo 解码 (MB/s) |
|---|---|---|---|---|---|---|---|---|
| tensor online 1T | 鲲鹏 ARM64-NEON，1c9d25e，真实 E4M3，per-tensor scale，online，1T | 128 | 10.31% | 16.20% | 1,093.6 | 461.4 | 1,363.2 | 1,260.1 |
| tensor online 4T | 鲲鹏 ARM64-NEON，1c9d25e，真实 E4M3，per-tensor scale，online，4T | 128 | 10.31% | 16.20% | 3,364.3 | 740.4 | 4,948.5 | 3,952.6 |
| tensor reuse 1T | 鲲鹏 ARM64-NEON，1c9d25e，真实 E4M3，per-tensor scale，reuse，1T | 128 | 10.31% | 16.20% | 1,979.0 | 727.9 | 1,364.6 | 1,258.8 |
| tensor reuse 4T | 鲲鹏 ARM64-NEON，1c9d25e，真实 E4M3，per-tensor scale，reuse，4T | 128 | 10.31% | 16.20% | 6,542.3 | 1,754.1 | 5,129.5 | 3,773.1 |
| token online 1T | 鲲鹏 ARM64-NEON，1c9d25e，真实 E4M3，per-token scale，online，1T | 128 | 9.73% | 14.80% | 1,041.6 | 458.4 | 1,353.6 | 1,241.2 |
| token online 4T | 鲲鹏 ARM64-NEON，1c9d25e，真实 E4M3，per-token scale，online，4T | 128 | 9.73% | 14.80% | 3,556.4 | 741.8 | 5,007.6 | 3,954.9 |
| token reuse 1T | 鲲鹏 ARM64-NEON，1c9d25e，真实 E4M3，per-token scale，reuse，1T | 128 | 9.73% | 14.80% | 1,811.9 | 748.1 | 1,361.6 | 1,242.1 |
| token reuse 4T | 鲲鹏 ARM64-NEON，1c9d25e，真实 E4M3，per-token scale，reuse，4T | 128 | 9.73% | 14.80% | 6,370.8 | 1,957.9 | 5,097.1 | 3,738.8 |

#### 历史合成代表档（`1c9d25e`，1 MiB / 8 MiB，gaussian 与 zero_heavy，online 1T）

> 合成分布，不是真实激活；合成矩阵 432/432 roundtrip PASS。只收录回传正文给出的 online 1T 行；完整 4T 合成全表保留在内网报告 §4.1–4.4。压缩率列为回传标明的 AdaCode 压缩率；PivCo 压缩率仅 BF16 1 MiB gaussian 在回传中给出（33.77%）。

| 实验组 | 配置说明 | AdaCode 压缩率 | AdaCode 编码 (MB/s) | PivCo 编码 (MB/s) | AdaCode 解码 (MB/s) | PivCo 解码 (MB/s) |
|---|---|---|---|---|---|---|
| BF16 1 MiB gaussian 1T | 鲲鹏 ARM64-NEON，1c9d25e，合成 gaussian，1 MiB，online，1T；PivCo 压缩率 33.77% | 29.81% | 1,171.6 | 886.8 | 2,250.3 | 3,140.1 |
| E4M3 1 MiB gaussian 1T | 鲲鹏 ARM64-NEON，1c9d25e，合成 gaussian，1 MiB，online，1T | 12.44% | 1,215.8 | 467.7 | 1,389.6 | 1,278.1 |
| E5M2 1 MiB gaussian 1T | 鲲鹏 ARM64-NEON，1c9d25e，合成 gaussian，1 MiB，online，1T | 23.03% | 843.3 | 453.2 | 1,267.6 | 1,282.2 |
| BF16 1 MiB zero_heavy 1T | 鲲鹏 ARM64-NEON，1c9d25e，合成 zero_heavy，1 MiB，online，1T | 13.55% | 1,275.0 | 865.6 | 2,333.8 | 2,917.2 |
| E4M3 1 MiB zero_heavy 1T | 鲲鹏 ARM64-NEON，1c9d25e，合成 zero_heavy，1 MiB，online，1T | 12.49% | 1,211.6 | 464.9 | 1,352.4 | 1,292.0 |
| E5M2 1 MiB zero_heavy 1T | 鲲鹏 ARM64-NEON，1c9d25e，合成 zero_heavy，1 MiB，online，1T | 22.73% | 841.9 | 446.0 | 1,276.0 | 1,272.5 |
| BF16 8 MiB gaussian 1T | 鲲鹏 ARM64-NEON，1c9d25e，合成 gaussian，8 MiB，online，1T | 29.81% | 1,150.9 | 854.0 | 2,165.7 | 2,810.0 |
| E4M3 8 MiB gaussian 1T | 鲲鹏 ARM64-NEON，1c9d25e，合成 gaussian，8 MiB，online，1T | 12.45% | 1,179.4 | 465.0 | 1,187.6 | 1,235.8 |
| E5M2 8 MiB gaussian 1T | 鲲鹏 ARM64-NEON，1c9d25e，合成 gaussian，8 MiB，online，1T | 23.05% | 822.9 | 428.4 | 1,146.6 | 1,143.6 |
| BF16 8 MiB zero_heavy 1T | 鲲鹏 ARM64-NEON，1c9d25e，合成 zero_heavy，8 MiB，online，1T | 13.56% | 1,233.7 | 833.4 | 2,097.0 | 2,749.3 |
| E4M3 8 MiB zero_heavy 1T | 鲲鹏 ARM64-NEON，1c9d25e，合成 zero_heavy，8 MiB，online，1T | 12.50% | 1,196.4 | 460.2 | 1,305.7 | 1,222.5 |
| E5M2 8 MiB zero_heavy 1T | 鲲鹏 ARM64-NEON，1c9d25e，合成 zero_heavy，8 MiB，online，1T | 22.75% | 831.5 | 442.5 | 1,184.2 | 1,065.4 |

- uniform 在 1 MiB / 8 MiB、三种 dtype 上两侧压缩率均为 -0.00%（raw fallback）。
- 跨平台合成输入差异：gaussian / zero_heavy 因 std::normal_distribution 在 libstdc++ 与 libc++ 实现不同，输入非逐字节相同；PivCo 1 MiB gaussian BF16 为 33.77% vs M5 33.72%（-534 B，0.05 个百分点），全 dtype 最大差 8600 B / 0.17 个百分点；uniform 全部一致。

#### 历史 BF16 AdaCode 4T 退化修复闭环（`1c9d25e`）

> 根因：旧 WorkerPool 每次 run() 调用 notify_all，唤醒全部常驻线程（鲲鹏上 191 个）；修复为每 slot 独立条件变量、只对参与 slot notify_one。

| 实验组 | 配置说明 | AdaCode 编码 (MB/s) | 相对说明 |
|---|---|---|---|
| BF16 AdaCode 4T（4d341bf，修复前） | 鲲鹏 ARM64-NEON，合成 gaussian，1 MiB，online，4T；前序 2026-12-25 14:19–14:25 CST 回传 | 379.4 | 修复前 |
| BF16 AdaCode 4T（1c9d25e，修复后） | 鲲鹏 ARM64-NEON，合成 gaussian，1 MiB，online，4T；1c9d25e 回传 | 2,353 | 相对修复前约 6.2×；相对同次 1T 1,171.6 MB/s 约 2.0× |
| BF16 AdaCode 1T（1c9d25e） | 鲲鹏 ARM64-NEON，合成 gaussian，1 MiB，online，1T；1T 无回退 | 1,171.6 | 同次 1T 对照 |

- 432 组合成 comp_bytes 与 4d341bf 全部一致。8 KiB 输入 4T 仍略慢于 1T（20.9 vs 8.5 µs），属正常线程唤醒固定开销。鲲鹏 BF16 4T 退化已由 1c9d25e 复测确认关闭。

---

## 2. Apple M5 ARM64-NEON 最新同批次合成实测（`00fd45e`）

> 来源：benchmarks/neon_bf16_fp8_compare/，2026-12-30 09:40:40–09:40:49（UTC+8）同批次运行，HEAD `00fd45e`。Apple M5，Apple clang 21.0.0 Release，warmup=5 / repeats=30。二进制 `native/build-arm64/codec_bench_cli` 的 mtime 为 2026-12-29 15:49:09，晚于最新相关源码 `neon.h` 的 2026-12-29 15:48:52；`cmake --build native/build-arm64 -- -n` 显示目标已是最新，未重编。`ctest` 3/3 通过。
> 数据域：全部为合成分布，不是真实激活。核验：432/432 roundtrip_ok=true，failed=0；公式复算最大偏差 4.912e-05 个百分点；432/432 comp_bytes 与更新前归档一致；ISA 全部为 ARM64-NEON。

### 2.1 代表档对照（1 MiB / 8 MiB，gaussian 与 zero_heavy）

| 实验组 | 配置说明 | AdaCode 压缩率 | PivCo 压缩率 | PivCo 领先 (百分点) | AdaCode 编码 (MB/s) | PivCo 编码 (MB/s) | 编码 AdaCode/PivCo | AdaCode 解码 (MB/s) | PivCo 解码 (MB/s) |
|---|---|---|---|---|---|---|---|---|---|
| BF16 1MiB gaussian online 1T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，1T | 29.81% | 33.72% | +3.91 | 6,365.5 | 5,200.6 | 1.22× | 17,797.7 | 17,561.4 |
| BF16 1MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，4T | 29.81% | 33.72% | +3.91 | 11,978.0 | 10,092.6 | 1.19× | 35,369.9 | 32,284.2 |
| BF16 1MiB gaussian reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，reuse，1T | 29.81% | 33.72% | +3.91 | 14,372.2 | 7,169.8 | 2.00× | 17,722.5 | 17,543.4 |
| BF16 1MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，reuse，4T | 29.81% | 33.72% | +3.91 | 21,426.8 | 13,414.6 | 1.60× | 33,531.9 | 28,959.8 |
| E4M3FN 1MiB gaussian online 1T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，1T | 12.44% | 17.88% | +5.43 | 5,166.5 | 3,707.4 | 1.39× | 10,870.8 | 8,474.8 |
| E4M3FN 1MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，4T | 12.44% | 17.88% | +5.43 | 10,271.8 | 7,081.0 | 1.45× | 22,682.0 | 14,492.3 |
| E4M3FN 1MiB gaussian reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，reuse，1T | 12.44% | 17.88% | +5.43 | 10,686.1 | 5,230.4 | 2.04× | 10,362.8 | 8,181.4 |
| E4M3FN 1MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，reuse，4T | 12.44% | 17.88% | +5.43 | 26,800.7 | 8,487.6 | 3.16× | 22,290.5 | 12,833.2 |
| E5M2 1MiB gaussian online 1T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，1T | 23.03% | 29.99% | +6.96 | 4,238.1 | 3,165.9 | 1.34× | 8,075.0 | 7,737.4 |
| E5M2 1MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，4T | 23.03% | 29.99% | +6.96 | 9,348.4 | 6,435.4 | 1.45× | 13,869.2 | 12,345.3 |
| E5M2 1MiB gaussian reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，reuse，1T | 23.03% | 29.99% | +6.96 | 8,084.1 | 4,592.3 | 1.76× | 8,077.6 | 7,460.9 |
| E5M2 1MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，reuse，4T | 23.03% | 29.99% | +6.96 | 17,494.6 | 7,694.8 | 2.27× | 15,882.5 | 16,267.5 |
| BF16 8MiB gaussian online 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，1T | 29.81% | 33.66% | +3.85 | 6,529.1 | 4,767.2 | 1.37× | 17,737.3 | 16,359.4 |
| BF16 8MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，4T | 29.81% | 33.66% | +3.85 | 15,514.1 | 12,794.4 | 1.21× | 37,610.0 | 36,469.0 |
| BF16 8MiB gaussian reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，reuse，1T | 29.81% | 33.66% | +3.85 | 13,736.3 | 6,520.8 | 2.11× | 17,105.1 | 16,474.5 |
| BF16 8MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，reuse，4T | 29.81% | 33.66% | +3.85 | 33,990.7 | 16,631.0 | 2.04× | 40,269.2 | 37,515.4 |
| E4M3FN 8MiB gaussian online 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，1T | 12.45% | 17.90% | +5.45 | 5,176.9 | 3,539.5 | 1.46× | 10,359.0 | 8,099.2 |
| E4M3FN 8MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，4T | 12.45% | 17.90% | +5.45 | 13,271.4 | 9,107.1 | 1.46× | 26,579.5 | 20,042.5 |
| E4M3FN 8MiB gaussian reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，reuse，1T | 12.45% | 17.90% | +5.45 | 10,530.5 | 5,115.0 | 2.06× | 10,041.5 | 7,963.7 |
| E4M3FN 8MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，reuse，4T | 12.45% | 17.90% | +5.45 | 27,989.2 | 12,782.6 | 2.19× | 26,343.1 | 20,060.5 |
| E5M2 8MiB gaussian online 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，1T | 23.05% | 29.99% | +6.94 | 4,213.4 | 3,096.2 | 1.36× | 8,193.0 | 7,503.1 |
| E5M2 8MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，4T | 23.05% | 29.99% | +6.94 | 11,870.0 | 8,369.2 | 1.42× | 21,653.9 | 18,131.0 |
| E5M2 8MiB gaussian reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，reuse，1T | 23.05% | 29.99% | +6.94 | 8,019.5 | 4,377.0 | 1.83× | 7,907.6 | 7,239.4 |
| E5M2 8MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，reuse，4T | 23.05% | 29.99% | +6.94 | 22,211.7 | 11,247.0 | 1.97× | 21,683.0 | 18,146.5 |
| BF16 1MiB zero_heavy online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，online，1T | 13.55% | 33.91% | +20.36 | 7,389.7 | 3,395.1 | 2.18× | 21,183.3 | 17,050.0 |
| BF16 1MiB zero_heavy online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，online，4T | 13.55% | 33.91% | +20.36 | 12,826.6 | 7,262.9 | 1.77× | 44,581.4 | 31,011.5 |
| BF16 1MiB zero_heavy reuse 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，reuse，1T | 13.55% | 33.91% | +20.36 | 18,759.6 | 6,428.9 | 2.92× | 21,174.6 | 17,119.6 |
| BF16 1MiB zero_heavy reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，reuse，4T | 13.55% | 33.91% | +20.36 | 27,235.7 | 11,870.6 | 2.29× | 41,665.6 | 34,450.1 |
| E4M3FN 1MiB zero_heavy online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，online，1T | 12.50% | 19.47% | +6.97 | 4,909.9 | 3,482.7 | 1.41× | 10,455.3 | 8,412.4 |
| E4M3FN 1MiB zero_heavy online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，online，4T | 12.50% | 19.47% | +6.97 | 10,263.4 | 7,553.9 | 1.36× | 25,653.2 | 18,137.5 |
| E4M3FN 1MiB zero_heavy reuse 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，reuse，1T | 12.50% | 19.47% | +6.97 | 10,692.9 | 5,047.3 | 2.12× | 10,384.0 | 8,446.4 |
| E4M3FN 1MiB zero_heavy reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，reuse，4T | 12.50% | 19.47% | +6.97 | 17,302.1 | 9,710.9 | 1.78× | 23,194.2 | 16,545.6 |
| E5M2 1MiB zero_heavy online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，online，1T | 22.74% | 30.42% | +7.68 | 4,337.8 | 3,050.6 | 1.42× | 8,390.0 | 7,532.4 |
| E5M2 1MiB zero_heavy online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，online，4T | 22.74% | 30.42% | +7.68 | 9,312.0 | 6,423.1 | 1.45× | 17,697.5 | 17,055.8 |
| E5M2 1MiB zero_heavy reuse 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，reuse，1T | 22.74% | 30.42% | +7.68 | 8,152.2 | 4,376.7 | 1.86× | 8,356.6 | 7,538.1 |
| E5M2 1MiB zero_heavy reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，reuse，4T | 22.74% | 30.42% | +7.68 | 15,359.0 | 9,065.5 | 1.69× | 18,059.4 | 14,351.8 |
| BF16 8MiB zero_heavy online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，8 MiB，online，1T | 13.56% | 33.89% | +20.33 | 7,385.8 | 3,366.1 | 2.19× | 21,594.6 | 17,257.5 |
| BF16 8MiB zero_heavy online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8 MiB，online，4T | 13.56% | 33.89% | +20.33 | 17,135.6 | 9,653.6 | 1.78× | 51,982.2 | 41,061.9 |
| BF16 8MiB zero_heavy reuse 1T | Apple M5 ARM64-NEON，合成 zero_heavy，8 MiB，reuse，1T | 13.56% | 33.89% | +20.33 | 18,347.5 | 6,343.1 | 2.89× | 20,648.9 | 16,932.4 |
| BF16 8MiB zero_heavy reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8 MiB，reuse，4T | 13.56% | 33.89% | +20.33 | 38,854.9 | 16,470.4 | 2.36× | 52,531.4 | 41,982.4 |
| E4M3FN 8MiB zero_heavy online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，8 MiB，online，1T | 12.51% | 19.49% | +6.98 | 5,161.4 | 3,529.2 | 1.46× | 10,411.2 | 8,620.3 |
| E4M3FN 8MiB zero_heavy online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8 MiB，online，4T | 12.51% | 19.49% | +6.98 | 11,736.4 | 9,058.2 | 1.30× | 22,841.7 | 20,647.8 |
| E4M3FN 8MiB zero_heavy reuse 1T | Apple M5 ARM64-NEON，合成 zero_heavy，8 MiB，reuse，1T | 12.51% | 19.49% | +6.98 | 10,522.8 | 4,942.9 | 2.13× | 10,069.1 | 8,332.0 |
| E4M3FN 8MiB zero_heavy reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8 MiB，reuse，4T | 12.51% | 19.49% | +6.98 | 24,367.8 | 12,342.6 | 1.97× | 23,754.0 | 20,708.3 |
| E5M2 8MiB zero_heavy online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，8 MiB，online，1T | 22.75% | 30.43% | +7.68 | 4,307.5 | 2,937.7 | 1.47× | 8,255.1 | 7,633.1 |
| E5M2 8MiB zero_heavy online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8 MiB，online，4T | 22.75% | 30.43% | +7.68 | 11,301.3 | 7,831.4 | 1.44× | 21,594.6 | 18,499.2 |
| E5M2 8MiB zero_heavy reuse 1T | Apple M5 ARM64-NEON，合成 zero_heavy，8 MiB，reuse，1T | 22.75% | 30.43% | +7.68 | 8,017.6 | 4,168.0 | 1.92× | 7,926.6 | 7,363.4 |
| E5M2 8MiB zero_heavy reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8 MiB，reuse，4T | 22.75% | 30.43% | +7.68 | 23,960.3 | 10,605.9 | 2.26× | 21,608.5 | 18,202.3 |

- uniform：三种 dtype、全部尺寸与模式下两侧均触发 raw fallback，压缩率为很小的负值（1 MiB 为 -0.0019%，8 MiB 为 -0.0002%），解码为 memcpy 路径。
- 完整 432 组明细见 benchmarks/neon_bf16_fp8_compare/raw_results.csv。

### 2.2 PivCo 多线程优化前后（0f13c10 归档 → `00fd45e`，gaussian 4T）

| 实验组 | 配置说明 | 优化前编码 (MB/s) | 优化后编码 (MB/s) | 编码加速比 | 优化前解码 (MB/s) | 优化后解码 (MB/s) | 解码变化 |
|---|---|---|---|---|---|---|---|
| BF16 1MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，4T；PivCo `0f13c10` 归档 → `00fd45e` 同批次 | 4,465.2 | 10,092.6 | 2.26× | 37,815.1 | 32,284.2 | 0.85× |
| BF16 1MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，reuse，4T；PivCo `0f13c10` 归档 → `00fd45e` 同批次 | 4,552.4 | 13,414.6 | 2.95× | 37,986.4 | 28,959.8 | 0.76× |
| E4M3FN 1MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，4T；PivCo `0f13c10` 归档 → `00fd45e` 同批次 | 2,428.7 | 7,081.0 | 2.92× | 20,936.8 | 14,492.3 | 0.69× |
| E4M3FN 1MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，reuse，4T；PivCo `0f13c10` 归档 → `00fd45e` 同批次 | 2,434.4 | 8,487.6 | 3.49× | 21,769.6 | 12,833.2 | 0.59× |
| E5M2 1MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，4T；PivCo `0f13c10` 归档 → `00fd45e` 同批次 | 2,444.7 | 6,435.4 | 2.63× | 19,007.5 | 12,345.3 | 0.65× |
| E5M2 1MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，reuse，4T；PivCo `0f13c10` 归档 → `00fd45e` 同批次 | 2,447.4 | 7,694.8 | 3.14× | 19,079.2 | 16,267.5 | 0.85× |
| BF16 8MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，4T；PivCo `0f13c10` 归档 → `00fd45e` 同批次 | 4,691.7 | 12,794.4 | 2.73× | 47,673.8 | 36,469.0 | 0.76× |
| BF16 8MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，reuse，4T；PivCo `0f13c10` 归档 → `00fd45e` 同批次 | 4,733.9 | 16,631.0 | 3.51× | 47,493.8 | 37,515.4 | 0.79× |
| E4M3FN 8MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，4T；PivCo `0f13c10` 归档 → `00fd45e` 同批次 | 2,474.8 | 9,107.1 | 3.68× | 26,605.9 | 20,042.5 | 0.75× |
| E4M3FN 8MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，reuse，4T；PivCo `0f13c10` 归档 → `00fd45e` 同批次 | 2,476.3 | 12,782.6 | 5.16× | 26,527.0 | 20,060.5 | 0.76× |
| E5M2 8MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，4T；PivCo `0f13c10` 归档 → `00fd45e` 同批次 | 2,484.1 | 8,369.2 | 3.37× | 23,577.3 | 18,131.0 | 0.77× |
| E5M2 8MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，reuse，4T；PivCo `0f13c10` 归档 → `00fd45e` 同批次 | 2,456.4 | 11,247.0 | 4.58× | 24,655.8 | 18,146.5 | 0.74× |

- `0f13c10` 的 M5 归档早于 `1c9d25e` 的 BF16 WorkerPool 修复。`pivco_mt_opt_before_after.csv` 仍保存 PivCo `0f13c10` → `7bcbb8c` 的历史前后对比，本表的「优化后」列改用本次 `00fd45e` 同批次 `raw_results.csv`。
- 相对更新前归档（2026-12-26 15:13），1 MiB / 8 MiB、gaussian 与 zero_heavy 的 1T 编码中位变化为 AdaCode 0.988×、PivCo 1.174×；同范围 4T 编码中位变化为 AdaCode 0.778×、PivCo 0.873×，4T 解码中位变化为 AdaCode 0.745×、PivCo 0.760×。
- 8 KiB 合成 gaussian 输入 4T：BF16 AdaCode online 编码 4,273.3 vs PivCo 2,069.2 MB/s，解码 12,281.9 vs 7,281.8 MB/s；E4M3FN online 4T 编码 3,855.1 vs 2,069.2 MB/s，解码 7,861.8 vs 5,618.7 MB/s；E5M2 online 4T 编码 2,137.2 vs 1,495.0 MB/s，解码 8,933.5 vs 5,171.7 MB/s。更新前归档中，BF16 gaussian online 4T 解码为 AdaCode 929.6 vs PivCo 7,019.7 MB/s。

---

## 3. 历史参考摘要

### 3.1 x86-AVX2 真实 BF16（7,824 张量）

> 来源：benchmarks/pivco_mt_opt_full_avx2/（原始档案未改动）。AMD Ryzen 7 9800X3D（WSL Ubuntu），x86_avx2；7,824/7,824 bit-exact。「更好的 AdaCode」为每个张量上 contiguous_opt 与 zero_aware 压后较小者。吞吐为字节加权，单位 MB/s。

| 实验组 | 配置说明 | 张量数 | 压缩率 | 1T 编码 | 4T 编码 | 1T 解码 | 4T 解码 |
|---|---|---|---|---|---|---|---|
| PivCo（online） | x86-AVX2，真实 BF16，3 模型全部张量，online，纯 PH | 7,824 | 33.1085% | 3,093.8 | 4,761.7 | 13,618.0 | 29,190.6 |
| 更好的 AdaCode（online） | x86-AVX2，真实 BF16，3 模型全部张量，online | 7,824 | 29.4331% | 6,002.3 | 6,192.5 | 17,062.8 | 12,225.7 |
| PivCo（reuse-prior） | x86-AVX2，真实 BF16，排除每算子首个张量，reuse-prior | 7,804 | 32.8181% | — | — | — | — |
| 更好的 AdaCode（reuse-prior） | x86-AVX2，真实 BF16，排除每算子首个张量，reuse-prior | 7,804 | 23.6575% | — | — | — | — |

### 3.2 内网鲲鹏真实 FP8 E4M3FN（Python AdaCode 参考，仅压缩率）

> 来源：docs/reports/fp8_adacode_intranet_results.md（原始档案未改动）。Kunpeng-920，Python 3.10.12 + NumPy 1.26.4 参考实现，不含 scale 元数据；256/256 roundtrip PASS。

| 实验组 | 配置说明 | 元素数 | 指数窗口最优压缩率 |
|---|---|---|---|
| tensor/ 子集 | 鲲鹏 Python 参考，真实 E4M3FN，per-tensor scale，128 张量，按字节加权 | 71,827,456 | 10.31% |
| token/ 子集 | 鲲鹏 Python 参考，真实 E4M3FN，per-token scale，128 张量，按字节加权 | 71,827,456 | 9.73% |
| 合计 | 鲲鹏 Python 参考，同一批 128 张量的两种 scale 导出合并，按字节加权 | 143,654,912 | 10.02% |

---

## 4. 产物与复现索引

**Apple M5 产物**

| 实验组 | 配置说明 | 路径 |
|---|---|---|
| M5 最新同批次 | Apple M5 ARM64-NEON，合成 432 组，`00fd45e`，2026-12-30 09:40（UTC+8）；含 RECORD_NOTE.md。`pivco_mt_opt_before_after.csv` 仍是 PivCo `0f13c10` → `7bcbb8c` 的历史前后对比，未改 | benchmarks/neon_bf16_fp8_compare/ |

**鲲鹏-920 产物**

| 实验组 | 配置说明 | 路径 |
|---|---|---|
| 鲲鹏 `00fd45e` 回传 | 鲲鹏-920 ARM64-NEON，node0 绑定，1T，8 MiB；转录自内网回传正文，原始 CSV 未带回本地复算 | 本文第 1.1–1.4 节及 NUMA 影响小节 |
| 鲲鹏 `1c9d25e` 历史回传 | 鲲鹏-920 ARM64-NEON，真实 E4M3 与合成代表档；转录自 2026-12-25 15:17–15:21 CST 内网对 `1c9d25e` 的回传正文，原始 CSV 未带回本地复算。历史 `1c9d25e` 4T 参考（`00fd45e` 本轮仅采集 1T 8 MiB） | 本文第 1.5 节 |
| 鲲鹏 Python FP8 历史档案 | 真实 E4M3FN，Python 参考实现 | docs/reports/fp8_adacode_intranet_results.md |
| 鲲鹏复测交接 | 鲲鹏-920 单核纯编解码微架构采集与精简纯文本回传步骤，对照基线为 `00fd45e` node0 绑定 | docs/reports/bf16_fp8_adacode_pivco_kunpeng_handoff.md |

**x86-AVX2 产物**

| 实验组 | 配置说明 | 路径 |
|---|---|---|
| x86-AVX2 历史档案 | Ryzen 7 9800X3D，真实 BF16 7,824 张量 | benchmarks/pivco_mt_opt_full_avx2/ |

M5 复现：python3 benchmarks/neon_bf16_fp8_compare/run_and_verify.py（使用 native/build-arm64/codec_bench_cli）。
