# Apple M5 ARM64-NEON 合成对比评测记录（BF16 + FP8 E4M3FN/E5M2，PivCo 多线程优化后同批次）

- **记录者**：XP（算法与实验工程师）
- **运行时间**：2026-12-25 17:19（UTC+8）首轮，随后同条件复跑一轮；本目录归档为第二轮，全矩阵耗时 8.0 s
- **机器与硬件**：本地 Mac（`a6df4773-3741-4ba7-9f5d-cea90936941f`），Apple M5（`arm64`），10 核（4 P-core + 6 E-core），16 GiB RAM（17,179,869,184 B），`Darwin 27.4.0`（`RELEASE_ARM64_T8142`）
- **编译器与构建**：`Apple clang version 21.0.0 (clang-2100.5.3.3)`，`Target: arm64-apple-darwin27.4.0`，CMake `Release`（`-O3 -DNDEBUG`），复用已编译二进制 `native/build-arm64/codec_bench_cli`（`make -n` 确认无需重编；sha256 `2d7c6fd1a52e9cd9966a532d6ba611cd04af5e1a9294bf16637ce822a90926fc`）
- **版本**：分支 `feat/codec-bf16-fp8-pivco`，基线 HEAD `0f13c10117d213892b5b7d9c7b06edb95f28fed9`；被测代码 = 基线（含 FP8 AdaCode 深度 ARM64-NEON 优化与 BF16 AdaCode `WorkerPool` 按 slot `notify_one` 修复）+ PivCo BF16/FP8 多线程优化（`native/src/pivco_bf16.cpp`、`native/src/pivco_fp8.cpp` 及对应测试）
- **关键源码 sha256（测量时）**：
  - `native/src/pivco_bf16.cpp`: `bb4f3d592dbdf786c3d6b651ccaa0fc16afb11c00521a0d22c96273c2be40c74`
  - `native/src/pivco_fp8.cpp`: `b6993f987cb6803adb9bcfc8bad8b278bdd8ff7d4faae725e790a052edf75685`
  - `native/tests/test_pivco_bf16.cpp`: `217f3f1d4544e3003dbc2511ac18fbef542ffbc745576f48fd4f74ed95a715c4`
  - `native/tests/test_fp8_codecs.cpp`: `81b4e5dce42170011104941c9a22c52289e7ca96746f2042ccfce809f098dc7f`
  - `native/src/adacode.cpp`: `5604a33e515d79c987d077d2f550fda9e53e1448f4aadfe246bb93b782efc08a`
  - `native/src/adacode_fp8.cpp`: `f13c78bc88c3f86af64a51b5212c8bff5e9b99ca8792668a48ac7eeed1f39d17`
  - `native/src/detail/worker_pool.hpp`: `ac97749387e52472286df461a2cf8c8a9527909f786de02681f2029f6cecb429`
  - `native/src/detail/fp8_bitops.hpp`: `7d44453947e7a501a8b03ebce7321620268c69752ef0734f646e6981be4f78e0`
  - `native/include/act_codec/pivco_bf16.hpp`: `7ff4a57d8fa8c4879b7f3ea889985ecd207727e2061cf260160e246a4644a1ac`
  - `native/include/act_codec/pivco_fp8.hpp`: `c63de37bf2bc029564374165c0a36fece5c665d3a9b8f68dc34780ba841ab20d`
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

## 核验结果（相对基线 `0f13c10` 归档 `raw_results.csv`，sha256 `7a59bb95bd2762bae067b01dfcc57f21b008b4274179daa78c11e3f6ac2b1b1b`）

- 行数 432/432；`roundtrip_ok=true` 432/432，`failed=0`
- 压缩率公式逐行复算最大绝对偏差 `4.912e-05` 百分点（4 位小数舍入范围内），0 条不符
- ISA 字段 0 条异常
- `comp_bytes`：432/432 与 `0f13c10` 完全一致（0 字节偏差），两轮复跑之间也一致
- PivCo 编码相对 `0f13c10` 提升（216 组，中位）：BF16 1T online `1.12×` / reuse `2.05×`，4T online `1.72×` / reuse `2.68×`；E4M3 1T online `1.63×` / reuse `2.20×`，4T online `2.61×` / reuse `1.93×`；E5M2 1T online `1.46×` / reuse `2.03×`，4T online `2.46×` / reuse `1.91×`。PivCo 解码中位比 `0.97×–1.02×`，基本不变
- AdaCode：FP8 与 BF16 1T 中位比约 `0.99×–1.01×`；BF16 4T 相对 `0f13c10` 归档明显上升（编码中位 online `1.57×`、reuse `1.60×`），因为 `0f13c10` 的 M5 归档早于 `1c9d25e` 的 BF16 `WorkerPool` 修复
- 个别小尺寸或 `uniform` 档位吞吐在两轮之间波动较大（如 gaussian 256 KiB E5M2 AdaCode reuse 4T 编码、zero_heavy 64 KiB E5M2 AdaCode online 4T 解码），属 macOS 调度/带宽抖动，未表现为系统性回归

## 产物清单

- `raw_results.csv` / `raw_results.jsonl`：本次 432 行原始记录
- `summary_by_dist_dtype_size.csv`：AdaCode vs PivCo 成对汇总（216 组）
- `verification_summary.json`：独立复算核验与命令列表
- `pivco_mt_opt_before_after.csv`：PivCo 216 组 `0f13c10` → 本次前后对比
- `fp8_adacode_opt_before_after.csv`：历史 FP8 AdaCode 优化前后对比（`69c0cc2` 基线，未改动）
- `run_and_verify.py`、`generate_docs.py`：评测与文档脚本（未改动）
