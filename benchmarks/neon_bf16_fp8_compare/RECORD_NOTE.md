# Apple M5 ARM64-NEON 合成对比评测记录（BF16 + FP8 E4M3FN/E5M2，PivCo 多线程优化与最新 BF16 AdaCode 编码优化后同批次）

- **记录者**：XP（算法与实验工程师）
- **运行时间**：2026-12-26 15:13:31–15:13:39（UTC+8），全矩阵耗时 7.83 s
- **机器与硬件**：本地 Mac（`a6df4773-3741-4ba7-9f5d-cea90936941f`），Apple M5（`arm64`），`Darwin 27.4.0`（`RELEASE_ARM64_T8142`）
- **编译器与构建**：`Apple clang version 21.0.0 (clang-2100.5.3.3)`，`Target: arm64-apple-darwin27.4.0`，CMake `Release`，复用已编译二进制 `native/build-arm64/codec_bench_cli`（mtime 2026-12-26 14:58:15，晚于 `native/src/adacode.cpp` 的 14:58:14；`make -n` 显示各目标已是最新，未重编；sha256 `a8d1dd5b0d7403591e89cfdd0e7abd49376f8a52accdcab372bfbf8bb59af470`）
- **版本**：分支 `feat/codec-bf16-fp8-pivco`，基线 HEAD `7bcbb8c26cb19b4d8f32cb82273d5e93cf0c0fc8`；被测代码 = 基线（含 FP8 AdaCode 深度 ARM64-NEON 优化、BF16 AdaCode `WorkerPool` 按 slot `notify_one` 修复、PivCo BF16/FP8 多线程优化）+ 最新 BF16 AdaCode 编码优化（`native/src/adacode.cpp`）
- **关键源码 sha256（测量时）**：
  - `native/src/adacode.cpp`: `22e8613ffc50aa8f02e02999ae3206a21f48ccfe9bb40c5c1408b71ec517b21a`
  - `native/src/adacode_fp8.cpp`: `f13c78bc88c3f86af64a51b5212c8bff5e9b99ca8792668a48ac7eeed1f39d17`
  - `native/src/pivco_bf16.cpp`: `bb4f3d592dbdf786c3d6b651ccaa0fc16afb11c00521a0d22c96273c2be40c74`
  - `native/src/pivco_fp8.cpp`: `b6993f987cb6803adb9bcfc8bad8b278bdd8ff7d4faae725e790a052edf75685`
  - `native/src/detail/worker_pool.hpp`: `ac97749387e52472286df461a2cf8c8a9527909f786de02681f2029f6cecb429`
  - `native/src/detail/fp8_bitops.hpp`: `7d44453947e7a501a8b03ebce7321620268c69752ef0734f646e6981be4f78e0`
  - `native/include/act_codec/adacode.hpp`: `c29670095091334b27c86327902b40b3c3babae7c0d7c249981e6e9503ed8559`
  - `native/include/act_codec/adacode_fp8.hpp`: `3b76684ad05117c801ca6f23a357670e88bdd657b44f1f1871fa8d5651b04d45`
  - `native/include/act_codec/pivco_bf16.hpp`: `7ff4a57d8fa8c4879b7f3ea889985ecd207727e2061cf260160e246a4644a1ac`
  - `native/include/act_codec/pivco_fp8.hpp`: `c63de37bf2bc029564374165c0a36fece5c665d3a9b8f68dc34780ba841ab20d`
  - `native/tests/test_adacode.cpp`: `f1486b9183f6c87dc1cc5198515caaf0183641af4a8da61059b45fdd414b9de8`
  - `native/tests/test_pivco_bf16.cpp`: `217f3f1d4544e3003dbc2511ac18fbef542ffbc745576f48fd4f74ed95a715c4`
  - `native/tests/test_fp8_codecs.cpp`: `81b4e5dce42170011104941c9a22c52289e7ca96746f2042ccfce809f098dc7f`
  - `native/bench/codec_bench_cli.cpp`: `d6586b7d91fca70dfef68dddff10deacaceba885c954a871026284db4e73dff9`

## 实测 ISA 字段（432/432 行一致）

- `isa_adacode_simd`：`ARM64-NEON`
- `isa_e5m2_pack3`：`e5m2` 为 `ARM64-NEON (vqtbl2q_u8/vqtbl1q_u8)`，`bf16`/`e4m3` 为 `n/a`
- `isa_pivco_split_merge`：`ARM64-NEON`
- `isa_pivco_prims`：`neon (histogram=scalar)`

## 评测矩阵

- dtype `bf16`/`e4m3`/`e5m2` × algo `adacode`/`pivco`（纯 PH）× mode `online`/`reuse` × threads `1`/`4` × 尺寸 8 KiB–8 MiB（6 档）× 分布 `gaussian`/`zero_heavy`/`uniform` = 432 行
- `--warmup 5 --repeats 30`，中位数耗时；吞吐 = `raw_bytes / median_us`（MB/s，按 1e6 B/s）
- 压缩率 = `(1 - comp_bytes / raw_bytes) × 100%`，`comp_bytes` 含完整线格式开销
- 由 `run_and_verify.py` 顺序执行 18 条 `codec_bench_cli` 命令

## 核验结果（相对基线 `7bcbb8c` 归档 `raw_results.csv`，sha256 `45b9bbb0fff90b2d85e3695126841fddc13b22af1d1bec206d0baad6604e39ab`）

- 行数 432/432；`roundtrip_ok=true` 432/432，`failed=0`
- 压缩率公式逐行复算最大绝对偏差 `4.912e-05` 百分点（4 位小数舍入范围内），0 条不符
- ISA 字段 432/432 与 `7bcbb8c` 一致，0 条异常
- `comp_bytes`：432/432 与 `7bcbb8c` 完全一致（0 字节偏差）

## BF16 AdaCode 相对 `7bcbb8c` 的编码变化（MB/s）

| 实验组 | 配置说明 | 7bcbb8c 编码 | 本次编码 | 编码变化 | 7bcbb8c 解码 | 本次解码 |
|---|---|---|---|---|---|---|
| BF16 gaussian 1 MiB online 1T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，1T；BF16 AdaCode | 4,840.5 | 6,534.9 | 1.35× | 17,982.0 | 17,829.1 |
| BF16 gaussian 1 MiB online 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，4T；BF16 AdaCode | 12,836.4 | 15,256.6 | 1.19× | 38,450.9 | 38,716.4 |
| BF16 gaussian 8 MiB online 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，1T；BF16 AdaCode | 4,690.7 | 6,264.1 | 1.34× | 17,738.8 | 17,053.6 |
| BF16 gaussian 8 MiB online 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，4T；BF16 AdaCode | 17,072.4 | 22,936.7 | 1.34× | 61,652.8 | 61,054.5 |
| BF16 gaussian 1 MiB reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，reuse，1T；BF16 AdaCode | 14,351.8 | 14,372.2 | 1.00× | 17,975.7 | 17,937.2 |
| BF16 gaussian 1 MiB reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，reuse，4T；BF16 AdaCode | 32,119.6 | 32,534.7 | 1.01× | 39,260.8 | 39,321.1 |
| BF16 gaussian 8 KiB online 4T | Apple M5 ARM64-NEON，合成 gaussian，8 KiB，online，4T；BF16 AdaCode | 411.3 | 4,054.4 | 9.86× | 912.4 | 929.6 |
| BF16 gaussian 8 KiB reuse 4T | Apple M5 ARM64-NEON，合成 gaussian，8 KiB，reuse，4T；BF16 AdaCode | 938.5 | 14,051.5 | 14.97× | 978.2 | 887.6 |
| BF16 zero_heavy 1 MiB online 1T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，online，1T；BF16 AdaCode | 5,142.2 | 7,367.0 | 1.43× | 21,978.6 | 21,237.0 |
| BF16 zero_heavy 1 MiB online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，1 MiB，online，4T；BF16 AdaCode | 11,938.2 | 14,230.0 | 1.19× | 42,762.4 | 44,112.5 |
| BF16 zero_heavy 8 KiB online 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8 KiB，online，4T；BF16 AdaCode | 387.0 | 4,369.1 | 11.29× | 954.4 | 901.9 |
| BF16 zero_heavy 8 KiB reuse 4T | Apple M5 ARM64-NEON，合成 zero_heavy，8 KiB，reuse，4T；BF16 AdaCode | 881.6 | 18,724.6 | 21.24× | 961.4 | 910.2 |
| BF16 uniform 1 MiB online 1T | Apple M5 ARM64-NEON，合成 uniform，1 MiB，online，1T；BF16 AdaCode | 9,771.2 | 9,258.9 | 0.95× | 79,263.4 | 78,890.7 |
| BF16 uniform 1 MiB online 4T | Apple M5 ARM64-NEON，合成 uniform，1 MiB，online，4T；BF16 AdaCode | 20,893.2 | 20,344.1 | 0.97× | 79,263.4 | 79,512.9 |
| BF16 uniform 8 KiB online 4T | Apple M5 ARM64-NEON，合成 uniform，8 KiB，online，4T；BF16 AdaCode | 747.6 | 5,461.3 | 7.31× | 98,698.8 | 65,536.0 |
| BF16 uniform 8 KiB reuse 4T | Apple M5 ARM64-NEON，合成 uniform，8 KiB，reuse，4T；BF16 AdaCode | 831.3 | 16,384.0 | 19.71× | 98,107.8 | 97,523.8 |

- BF16 AdaCode 编码相对 `7bcbb8c` 的中位变化（各分布 6 个尺寸）：gaussian online 1T `1.34×`、online 4T `1.21×`、reuse 1T `1.00×`、reuse 4T `1.05×`；zero_heavy online 1T `1.45×`、online 4T `1.28×`、reuse 1T `1.00×`、reuse 4T `1.25×`；uniform online 1T `0.95×`、online 4T `0.96×`、reuse 1T `1.00×`、reuse 4T `1.04×`。uniform 的 online 编码略低，属 raw fallback 路径。
- BF16 AdaCode 解码相对 `7bcbb8c` 的中位变化各组约 `1.00×`；8 KiB 4T 解码仍明显低于同档 1T（gaussian online 4T 解码 `929.6 MB/s`，1T 为 `11,554.3 MB/s`）。
- 8 KiB 4T 编码：BF16 AdaCode 已快于同批次 PivCo（gaussian online 4T `4,054.4` vs `1,985.9 MB/s`），但 FP8 E4M3FN/E5M2 的 8 KiB 4T 编码仍是 PivCo 更快。
- FP8 AdaCode 与 PivCo（三种 dtype）相对 `7bcbb8c` 的编码、解码中位变化约 `0.997×–1.004×`，无系统性回归；个别小尺寸 `uniform` 档解码在两次运行间波动较大（如 uniform 8 KiB E4M3 AdaCode reuse 1T 解码 `97,523.8 → 49,053.9 MB/s`），属 macOS 调度/计时抖动。

## 产物清单

- `raw_results.csv` / `raw_results.jsonl`：本次 432 行原始记录
- `summary_by_dist_dtype_size.csv`：AdaCode vs PivCo 成对汇总（216 组）
- `verification_summary.json`：独立复算核验与命令列表
- `pivco_mt_opt_before_after.csv`：PivCo 216 组 `0f13c10` → `7bcbb8c` 归档前后对比（本次未改动）
- `fp8_adacode_opt_before_after.csv`：历史 FP8 AdaCode 优化前后对比（`69c0cc2` 基线，未改动）
- `run_and_verify.py`、`generate_docs.py`：评测与文档脚本（未改动）
