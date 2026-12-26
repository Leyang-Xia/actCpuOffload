# BF16 与 FP8 激活压缩评测报告（AdaCode vs PivCo-Huffman）

> 口径：压缩率 = (1 - 压后大小 / 压前大小) × 100%，压后大小含完整线格式开销（header、码表、块表、payload、padding、raw fallback 头）；吞吐为 原始字节 / 中位数耗时（MB/s，按 10^6 B/s），× 只用于吞吐加速比。各平台与真实/合成数据域分节隔离。
> 版本：分支 feat/codec-bf16-fp8-pivco，含 FP8 AdaCode 深度 ARM64-NEON 优化、BF16 AdaCode WorkerPool 多线程退化修复、PivCo BF16/FP8 多线程优化，以及最新 BF16 AdaCode 编码优化。鲲鹏数字为 1c9d25e（PivCo 多线程优化与最新 BF16 AdaCode 编码优化之前）；M5 数字为 2026-12-26 15:13（UTC+8）同批次实测。

## 核心结论与选型建议

1. **核心权衡：PivCo 压缩率更高，AdaCode 吞吐更高。** 鲲鹏真实 FP8 E4M3 上，PivCo 压缩率 tensor 16.20% vs AdaCode 10.31%（+5.89 个百分点），token 14.80% vs 9.73%（+5.07 个百分点）；M5 合成 gaussian 上 PivCo 领先 BF16 +3.85～+3.91、E4M3FN +5.43～+5.45、E5M2 +6.94～+6.96 个百分点。在 1 MiB / 8 MiB 代表档（gaussian 与 zero_heavy）上，AdaCode 的编码吞吐均高于 PivCo；解码吞吐除 gaussian 8 MiB BF16 online 1T（AdaCode 17,053.6 vs PivCo 17,167.0 MB/s）外均高于 PivCo。
2. **鲲鹏-920（1c9d25e，PivCo 多线程优化前）**：真实 E4M3 上 AdaCode 编码全面快于 PivCo，例如 tensor online 4T 编码 3,364.3 vs 740.4 MB/s、解码 4,948.5 vs 3,952.6 MB/s。BF16 AdaCode 4T 退化已修复并闭环：1 MiB gaussian online 4T 编码由 4d341bf 的 379.4 MB/s 恢复到 2,353 MB/s（约 6.2×）。
3. **Apple M5（2026-12-26 15:13 UTC+8 同批次 432 组，含 PivCo 多线程优化与最新 BF16 AdaCode 编码优化）**：BF16 AdaCode 相对 7bcbb8c 归档，gaussian online 编码提升：1 MiB 1T 4,840.5 → 6,534.9 MB/s（1.35×），1 MiB 4T 12,836.4 → 15,256.6 MB/s（1.19×）；8 MiB 1T 4,690.7 → 6,264.1 MB/s（1.34×），8 MiB 4T 17,072.4 → 22,936.7 MB/s（1.34×）。PivCo 4T 编码仍明显高于 0f13c10 归档，gaussian 4T 编码为优化前的 2.37×～4.13×（online）与 3.39×～5.46×（reuse）。同批次 online 4T 编码上，AdaCode 相对 PivCo：BF16 gaussian 1.44×～1.67×，FP8 gaussian 1.50×～1.68×；1 MiB / 8 MiB 代表档 reuse 4T 编码上 AdaCode 领先约 1.93×～2.74×。432/432 comp_bytes 与 7bcbb8c 一致。PivCo 多线程优化与最新 BF16 AdaCode 编码优化尚未在鲲鹏复测。
4. **选型建议**：
   - 编码/解码耗时敏感、频繁重编码、以 reuse 复用先验为主，或 FP8 激活：选 **AdaCode**。
   - 存储或传输容量优先、编码只做一次且可离线、能接受更低编码吞吐：选 **PivCo**，尤其是 BF16 高零值分布（zero_heavy 上 PivCo 压缩率高约 20.3 个百分点）。
   - 8 KiB 级小输入 4T（M5 合成）：BF16 编码已是 AdaCode 更快（gaussian online 4T 4,054.4 vs 1,985.9 MB/s），但 BF16 解码仍是 PivCo 更快（同档 929.6 vs 7,019.7 MB/s）；gaussian 与 zero_heavy 上，FP8 E4M3FN/E5M2 的编码与解码仍是 PivCo 更快。小张量场景需单独评估。

**核心结论总览表**（仅作决策总览；每行在「配置说明」中标明平台与数据域，不跨平台、不跨数据域混算）

| 实验组 | 配置说明 | AdaCode 压缩率 | PivCo 压缩率 | AdaCode 编码 (MB/s) | PivCo 编码 (MB/s) | AdaCode 解码 (MB/s) | PivCo 解码 (MB/s) |
|---|---|---|---|---|---|---|---|
| 鲲鹏真实 E4M3 tensor online 4T | 鲲鹏-920 ARM64-NEON，1c9d25e，真实 FP8 E4M3，per-tensor scale，online，4T；按字节加权 | 10.31% | 16.20% | 3,364.3 | 740.4 | 4,948.5 | 3,952.6 |
| 鲲鹏真实 E4M3 token online 4T | 鲲鹏-920 ARM64-NEON，1c9d25e，真实 FP8 E4M3，per-token scale，online，4T；按字节加权 | 9.73% | 14.80% | 3,556.4 | 741.8 | 5,007.6 | 3,954.9 |
| 鲲鹏 BF16 合成 4T 修复后 | 鲲鹏-920 ARM64-NEON，1c9d25e，合成 gaussian，1 MiB，online，4T；BF16 AdaCode 编码，修复前 379.4 MB/s | — | — | 2,353 | — | — | — |
| M5 BF16 合成 online 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，4T；PivCo 多线程优化与最新 BF16 AdaCode 编码优化后同批次 | 29.81% | 33.72% | 15,256.6 | 10,578.3 | 38,716.4 | 34,711.9 |
| M5 E4M3FN 合成 online 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，4T；PivCo 多线程优化与最新 BF16 AdaCode 编码优化后同批次 | 12.44% | 17.88% | 12,885.8 | 7,712.5 | 26,644.4 | 21,601.6 |
| M5 E5M2 合成 online 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，4T；PivCo 多线程优化与最新 BF16 AdaCode 编码优化后同批次 | 23.03% | 29.99% | 11,826.0 | 7,485.4 | 23,045.6 | 20,303.1 |
| x86 真实 BF16 online（历史） | Ryzen 7 9800X3D x86-AVX2，真实 BF16 7,824 张量，online；吞吐为字节加权 | 29.4331% | 33.1085% | 6,002.3 | 3,093.8 | 17,062.8 | 13,618.0 |

---

## 1. 鲲鹏-920 ARM64-NEON 实测（1c9d25e）

> 节点 61.47.17.66（Kunpeng-920，aarch64，4 socket × 48 = 192 核，最高 2600 MHz，1005 GiB，8 NUMA，未绑核）；cmake 3.22.1，g++ 11.4.0，Release 构建于 native/build-kunpeng。ctest 3/3 PASS；TEST_FP8_CODECS_BIN=$PWD/native/build-kunpeng/test_fp8_codecs python3 tests/test_fp8_adacode_interop.py 120/120 PASS。ISA：ARM64-NEON，e5m2 pack3 为 vqtbl2q_u8/vqtbl1q_u8，pivco_prims 为 neon (histogram=scalar)。
> 本节鲲鹏 1c9d25e 数字均转录自 2026-12-25 15:17–15:21 CST 内网对 1c9d25e 的回传正文，原始 CSV 未带回本地复算。该版本不含本轮 PivCo 多线程优化。

### 1.1 真实 FP8 E4M3 激活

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

### 1.2 合成代表档（1 MiB / 8 MiB，gaussian 与 zero_heavy，online 1T）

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

### 1.3 BF16 AdaCode 4T 退化修复闭环

> 根因：旧 WorkerPool 每次 run() 调用 notify_all，唤醒全部常驻线程（鲲鹏上 191 个）；修复为每 slot 独立条件变量、只对参与 slot notify_one。

| 实验组 | 配置说明 | AdaCode 编码 (MB/s) | 相对说明 |
|---|---|---|---|
| BF16 AdaCode 4T（4d341bf，修复前） | 鲲鹏 ARM64-NEON，合成 gaussian，1 MiB，online，4T；前序 2026-12-25 14:19–14:25 CST 回传 | 379.4 | 修复前 |
| BF16 AdaCode 4T（1c9d25e，修复后） | 鲲鹏 ARM64-NEON，合成 gaussian，1 MiB，online，4T；1c9d25e 回传 | 2,353 | 相对修复前约 6.2×；相对同次 1T 1,171.6 MB/s 约 2.0× |
| BF16 AdaCode 1T（1c9d25e） | 鲲鹏 ARM64-NEON，合成 gaussian，1 MiB，online，1T；1T 无回退 | 1,171.6 | 同次 1T 对照 |

- 432 组合成 comp_bytes 与 4d341bf 全部一致。8 KiB 输入 4T 仍略慢于 1T（20.9 vs 8.5 µs），属正常线程唤醒固定开销。鲲鹏 BF16 4T 退化已由 1c9d25e 复测确认关闭。

---

## 2. Apple M5 ARM64-NEON 最新同批次合成实测（最新 AdaCode vs 多线程优化后 PivCo）

> 来源：benchmarks/neon_bf16_fp8_compare/，2026-12-26 15:13（UTC+8）同批次运行，二进制含 FP8 AdaCode NEON 优化、BF16 WorkerPool 修复、PivCo 多线程优化与最新 BF16 AdaCode 编码优化。Apple M5，Apple clang 21.0.0 Release，warmup=5 / repeats=30。
> 数据域：全部为合成分布，不是真实激活。核验：432/432 roundtrip_ok=true，failed=0；公式复算最大偏差 4.912e-05 个百分点；432/432 comp_bytes 与 7bcbb8c 一致；ISA 全部为 ARM64-NEON。

### 2.1 代表档对照（1 MiB / 8 MiB，gaussian 与 zero_heavy）

| 实验组 | 配置说明 | AdaCode 压缩率 | PivCo 压缩率 | PivCo 领先 (百分点) | AdaCode 编码 (MB/s) | PivCo 编码 (MB/s) | 编码 AdaCode/PivCo | AdaCode 解码 (MB/s) | PivCo 解码 (MB/s) |
|---|---|---|---|---|---|---|---|---|---|
| BF16 1MiB gaussian online 1T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，online，1T | 29.81% | 33.72% | +3.91 | 6,534.9 | 3,882.4 | 1.68× | 17,829.1 | 16,754.7 |
| BF16 1MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，online，4T | 29.81% | 33.72% | +3.91 | 15,256.6 | 10,578.3 | 1.44× | 38,716.4 | 34,711.9 |
| BF16 1MiB gaussian reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，reuse，1T | 29.81% | 33.72% | +3.91 | 14,372.2 | 7,110.0 | 2.02× | 17,937.2 | 16,822.0 |
| BF16 1MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，reuse，4T | 29.81% | 33.72% | +3.91 | 32,534.7 | 15,429.8 | 2.11× | 39,321.1 | 34,663.7 |
| E4M3FN 1MiB gaussian online 1T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，online，1T | 12.44% | 17.88% | +5.43 | 5,246.7 | 2,972.8 | 1.76× | 10,722.6 | 8,487.6 |
| E4M3FN 1MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，online，4T | 12.44% | 17.88% | +5.43 | 12,885.8 | 7,712.5 | 1.67× | 26,644.4 | 21,601.6 |
| E4M3FN 1MiB gaussian reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，reuse，1T | 12.44% | 17.88% | +5.43 | 11,330.9 | 3,984.1 | 2.84× | 10,720.3 | 8,186.6 |
| E4M3FN 1MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，reuse，4T | 12.44% | 17.88% | +5.43 | 24,855.1 | 9,776.9 | 2.54× | 26,462.5 | 21,564.5 |
| E5M2 1MiB gaussian online 1T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，online，1T | 23.03% | 29.99% | +6.96 | 4,226.0 | 2,850.2 | 1.48× | 8,377.4 | 7,735.0 |
| E5M2 1MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，online，4T | 23.03% | 29.99% | +6.96 | 11,826.0 | 7,485.4 | 1.58× | 23,045.6 | 20,303.1 |
| E5M2 1MiB gaussian reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，reuse，1T | 23.03% | 29.99% | +6.96 | 8,177.4 | 3,781.5 | 2.16× | 8,309.7 | 7,474.3 |
| E5M2 1MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，reuse，4T | 23.03% | 29.99% | +6.96 | 22,590.6 | 9,625.5 | 2.35× | 23,377.5 | 20,501.8 |
| BF16 8MiB gaussian online 1T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，online，1T | 29.81% | 33.66% | +3.85 | 6,264.1 | 3,793.7 | 1.65× | 17,053.6 | 17,167.0 |
| BF16 8MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，online，4T | 29.81% | 33.66% | +3.85 | 22,936.7 | 13,703.6 | 1.67× | 61,054.5 | 53,395.2 |
| BF16 8MiB gaussian reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，reuse，1T | 29.81% | 33.66% | +3.85 | 14,218.5 | 6,641.8 | 2.14× | 17,668.8 | 16,420.1 |
| BF16 8MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，reuse，4T | 29.81% | 33.66% | +3.85 | 49,326.6 | 22,361.0 | 2.21× | 61,567.8 | 53,895.4 |
| E4M3FN 8MiB gaussian online 1T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，online，1T | 12.45% | 17.90% | +5.45 | 5,240.5 | 3,033.9 | 1.73× | 10,990.0 | 8,312.2 |
| E4M3FN 8MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，online，4T | 12.45% | 17.90% | +5.45 | 17,130.5 | 10,219.9 | 1.68× | 36,638.1 | 26,363.7 |
| E4M3FN 8MiB gaussian reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，reuse，1T | 12.45% | 17.90% | +5.45 | 10,911.4 | 3,966.1 | 2.75× | 10,363.5 | 8,057.7 |
| E4M3FN 8MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，reuse，4T | 12.45% | 17.90% | +5.45 | 36,634.8 | 13,508.2 | 2.71× | 36,565.0 | 26,422.6 |
| E5M2 8MiB gaussian online 1T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，online，1T | 23.05% | 29.99% | +6.94 | 4,374.3 | 2,812.8 | 1.56× | 8,205.4 | 7,532.6 |
| E5M2 8MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，online，4T | 23.05% | 29.99% | +6.94 | 14,853.1 | 9,904.4 | 1.50× | 29,939.3 | 24,313.3 |
| E5M2 8MiB gaussian reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，reuse，1T | 23.05% | 29.99% | +6.94 | 8,328.2 | 3,692.3 | 2.26× | 8,209.9 | 7,298.0 |
| E5M2 8MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，reuse，4T | 23.05% | 29.99% | +6.94 | 29,694.2 | 12,838.5 | 2.31× | 29,881.5 | 24,303.1 |
| BF16 1MiB zero_heavy online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1MiB，online，1T | 13.55% | 33.91% | +20.36 | 7,367.0 | 3,383.2 | 2.18× | 21,237.0 | 17,073.1 |
| BF16 1MiB zero_heavy online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1MiB，online，4T | 13.55% | 33.91% | +20.36 | 14,230.0 | 9,718.4 | 1.46× | 44,112.5 | 36,366.0 |
| BF16 1MiB zero_heavy reuse 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1MiB，reuse，1T | 13.55% | 33.91% | +20.36 | 18,579.4 | 6,405.2 | 2.90× | 21,156.6 | 17,143.1 |
| BF16 1MiB zero_heavy reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1MiB，reuse，4T | 13.55% | 33.91% | +20.36 | 28,777.4 | 14,877.9 | 1.93× | 43,881.7 | 36,157.8 |
| E4M3FN 1MiB zero_heavy online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1MiB，online，1T | 12.50% | 19.47% | +6.97 | 5,232.5 | 2,973.6 | 1.76× | 10,828.6 | 8,773.2 |
| E4M3FN 1MiB zero_heavy online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1MiB，online，4T | 12.50% | 19.47% | +6.97 | 12,694.0 | 7,660.8 | 1.66× | 26,011.2 | 21,931.0 |
| E4M3FN 1MiB zero_heavy reuse 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1MiB，reuse，1T | 12.50% | 19.47% | +6.97 | 10,932.1 | 3,875.8 | 2.82× | 10,589.4 | 8,452.0 |
| E4M3FN 1MiB zero_heavy reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1MiB，reuse，4T | 12.50% | 19.47% | +6.97 | 25,394.2 | 9,621.8 | 2.64× | 28,149.7 | 21,050.2 |
| E5M2 1MiB zero_heavy online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1MiB，online，1T | 22.74% | 30.42% | +7.68 | 4,310.3 | 2,663.6 | 1.62× | 8,333.0 | 7,813.1 |
| E5M2 1MiB zero_heavy online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1MiB，online，4T | 22.74% | 30.42% | +7.68 | 11,528.1 | 7,311.4 | 1.58× | 23,258.3 | 20,401.9 |
| E5M2 1MiB zero_heavy reuse 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1MiB，reuse，1T | 22.74% | 30.42% | +7.68 | 8,094.5 | 3,630.4 | 2.23× | 8,182.7 | 7,546.0 |
| E5M2 1MiB zero_heavy reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1MiB，reuse，4T | 22.74% | 30.42% | +7.68 | 22,702.8 | 9,383.2 | 2.42× | 23,585.5 | 20,435.1 |
| BF16 8MiB zero_heavy online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，8MiB，online，1T | 13.56% | 33.89% | +20.33 | 7,524.4 | 3,390.4 | 2.22× | 21,596.9 | 17,171.4 |
| BF16 8MiB zero_heavy online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8MiB，online，4T | 13.56% | 33.89% | +20.33 | 23,101.2 | 12,368.0 | 1.87× | 68,304.2 | 55,195.7 |
| BF16 8MiB zero_heavy reuse 1T | Apple M5 ARM64-NEON，合成 zero_heavy，8MiB，reuse，1T | 13.56% | 33.89% | +20.33 | 18,477.1 | 6,485.8 | 2.85× | 20,848.8 | 17,837.8 |
| BF16 8MiB zero_heavy reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8MiB，reuse，4T | 13.56% | 33.89% | +20.33 | 48,285.6 | 21,610.8 | 2.23× | 68,641.5 | 48,776.9 |
| E4M3FN 8MiB zero_heavy online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，8MiB，online，1T | 12.51% | 19.49% | +6.98 | 5,161.4 | 2,971.0 | 1.74× | 10,387.8 | 8,605.4 |
| E4M3FN 8MiB zero_heavy online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8MiB，online，4T | 12.51% | 19.49% | +6.98 | 16,650.3 | 10,207.2 | 1.63× | 36,327.4 | 27,116.5 |
| E4M3FN 8MiB zero_heavy reuse 1T | Apple M5 ARM64-NEON，合成 zero_heavy，8MiB，reuse，1T | 12.51% | 19.49% | +6.98 | 10,572.2 | 3,840.4 | 2.75× | 9,997.9 | 8,641.0 |
| E4M3FN 8MiB zero_heavy reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8MiB，reuse，4T | 12.51% | 19.49% | +6.98 | 36,416.1 | 13,304.2 | 2.74× | 36,505.3 | 27,241.3 |
| E5M2 8MiB zero_heavy online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，8MiB，online，1T | 22.75% | 30.43% | +7.68 | 4,294.4 | 2,687.5 | 1.60× | 8,196.3 | 7,622.3 |
| E5M2 8MiB zero_heavy online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8MiB，online，4T | 22.75% | 30.43% | +7.68 | 14,470.4 | 9,479.5 | 1.53× | 29,628.6 | 24,529.6 |
| E5M2 8MiB zero_heavy reuse 1T | Apple M5 ARM64-NEON，合成 zero_heavy，8MiB，reuse，1T | 22.75% | 30.43% | +7.68 | 8,329.3 | 3,539.1 | 2.35× | 8,186.5 | 7,423.1 |
| E5M2 8MiB zero_heavy reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8MiB，reuse，4T | 22.75% | 30.43% | +7.68 | 29,222.2 | 12,458.3 | 2.35× | 29,657.0 | 24,589.5 |

- uniform：三种 dtype、全部尺寸与模式下两侧均触发 raw fallback，压缩率为很小的负值（1 MiB 为 -0.0019%，8 MiB 为 -0.0002%），解码为 memcpy 路径。
- 完整 432 组明细见 benchmarks/neon_bf16_fp8_compare/raw_results.csv。

### 2.2 PivCo 多线程优化前后（0f13c10 归档 → 本次，gaussian 4T）

| 实验组 | 配置说明 | 优化前编码 (MB/s) | 优化后编码 (MB/s) | 编码加速比 | 优化前解码 (MB/s) | 优化后解码 (MB/s) | 解码变化 |
|---|---|---|---|---|---|---|---|
| BF16 1MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，online，4T；PivCo `0f13c10` 归档 → 本次同批次 | 4,465.2 | 10,578.3 | 2.37× | 37,815.1 | 34,711.9 | 0.92× |
| BF16 1MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，reuse，4T；PivCo `0f13c10` 归档 → 本次同批次 | 4,552.4 | 15,429.8 | 3.39× | 37,986.4 | 34,663.7 | 0.91× |
| E4M3FN 1MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，online，4T；PivCo `0f13c10` 归档 → 本次同批次 | 2,428.7 | 7,712.5 | 3.18× | 20,936.8 | 21,601.6 | 1.03× |
| E4M3FN 1MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，reuse，4T；PivCo `0f13c10` 归档 → 本次同批次 | 2,434.4 | 9,776.9 | 4.02× | 21,769.6 | 21,564.5 | 0.99× |
| E5M2 1MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，online，4T；PivCo `0f13c10` 归档 → 本次同批次 | 2,444.7 | 7,485.4 | 3.06× | 19,007.5 | 20,303.1 | 1.07× |
| E5M2 1MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1MiB，reuse，4T；PivCo `0f13c10` 归档 → 本次同批次 | 2,447.4 | 9,625.5 | 3.93× | 19,079.2 | 20,501.8 | 1.07× |
| BF16 8MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，online，4T；PivCo `0f13c10` 归档 → 本次同批次 | 4,691.7 | 13,703.6 | 2.92× | 47,673.8 | 53,395.2 | 1.12× |
| BF16 8MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，reuse，4T；PivCo `0f13c10` 归档 → 本次同批次 | 4,733.9 | 22,361.0 | 4.72× | 47,493.8 | 53,895.4 | 1.13× |
| E4M3FN 8MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，online，4T；PivCo `0f13c10` 归档 → 本次同批次 | 2,474.8 | 10,219.9 | 4.13× | 26,605.9 | 26,363.7 | 0.99× |
| E4M3FN 8MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，reuse，4T；PivCo `0f13c10` 归档 → 本次同批次 | 2,476.3 | 13,508.2 | 5.46× | 26,527.0 | 26,422.6 | 1.00× |
| E5M2 8MiB gaussian online 4T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，online，4T；PivCo `0f13c10` 归档 → 本次同批次 | 2,484.1 | 9,904.4 | 3.99× | 23,577.3 | 24,313.3 | 1.03× |
| E5M2 8MiB gaussian reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8MiB，reuse，4T；PivCo `0f13c10` 归档 → 本次同批次 | 2,456.4 | 12,838.5 | 5.23× | 24,655.8 | 24,303.1 | 0.99× |

- 0f13c10 的 M5 归档早于 1c9d25e 的 BF16 WorkerPool 修复，因此该归档中的 BF16 AdaCode 4T 低于本次；本次 AdaCode 与优化后 PivCo 为同一批次测量，2.1 节的对比不受影响。
- 相对 7bcbb8c 归档，BF16 AdaCode gaussian online 编码：1 MiB 1T 4,840.5 → 6,534.9 MB/s，4T 12,836.4 → 15,256.6 MB/s；8 MiB 1T 4,690.7 → 6,264.1 MB/s，4T 17,072.4 → 22,936.7 MB/s。BF16 reuse 1T 基本不变；BF16 reuse 4T 多数档接近不变，但 zero_heavy 256 KiB 与 1 MiB 编码分别约为 7bcbb8c 的 1.52× 与 1.48×。FP8 AdaCode 与 PivCo 各组相对 7bcbb8c 的中位变化约 1.00×，无系统性回归。
- 8 KiB 合成输入 4T：BF16 编码已是 AdaCode 快于 PivCo（gaussian online 4T 编码 4,054.4 vs 1,985.9 MB/s，AdaCode/PivCo 为 2.04×；7bcbb8c 归档中该档 AdaCode 为 411.3 MB/s），但 BF16 解码仍是 PivCo 更快（同档 929.6 vs 7,019.7 MB/s）。FP8 E4M3FN/E5M2 的 8 KiB 4T 编码仍是 PivCo 更快（gaussian online 4T 编码 AdaCode/PivCo 分别为 0.41× 与 0.48×）。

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

| 实验组 | 配置说明 | 路径 |
|---|---|---|
| M5 最新同批次 | Apple M5 ARM64-NEON，合成 432 组，PivCo 多线程优化与最新 BF16 AdaCode 编码优化后；含前后对比 pivco_mt_opt_before_after.csv 与 RECORD_NOTE.md | benchmarks/neon_bf16_fp8_compare/ |
| 鲲鹏 1c9d25e 回传 | 鲲鹏-920 ARM64-NEON，真实 E4M3 与合成代表档；转录自 2026-12-25 15:17–15:21 CST 内网对 1c9d25e 的回传正文，原始 CSV 未带回本地复算 | 本文第 1 节 |
| x86-AVX2 历史档案 | Ryzen 7 9800X3D，真实 BF16 7,824 张量 | benchmarks/pivco_mt_opt_full_avx2/ |
| 鲲鹏 Python FP8 历史档案 | 真实 E4M3FN，Python 参考实现 | docs/reports/fp8_adacode_intranet_results.md |
| 鲲鹏复测交接 | 含本轮 PivCo 多线程优化的鲲鹏复测步骤 | docs/reports/bf16_fp8_adacode_pivco_kunpeng_handoff.md |

M5 复现：python3 benchmarks/neon_bf16_fp8_compare/run_and_verify.py（使用 native/build-arm64/codec_bench_cli）。
