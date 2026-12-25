# Apple M5 ARM64-NEON 合成对比评测记录（BF16 + FP8 E4M3FN/E5M2，FP8 AdaCode 深度 NEON 优化后）

- **记录者**：XP（算法与实验工程师）
- **运行时间**：2026-12-25（UTC+8），全矩阵总耗时 11.28 s
- **机器与硬件**：本地 Mac（`a6df4773-3741-4ba7-9f5d-cea90936941f`），Apple M5（`arm64`），10 核（4 P-core + 6 E-core），16 GiB RAM（17,179,869,184 B），`Darwin 27.4.0`（`RELEASE_ARM64_T8142`）
- **编译器与构建**：`Apple clang version 21.0.0 (clang-2100.5.3.3)`，`Target: arm64-apple-darwin27.4.0`，CMake `Release`（`-O3 -DNDEBUG`），复用已编译二进制 `native/build-arm64/codec_bench_cli`（XP 未修改任何 C++ 源码）
- **工作树与版本**：`/Users/leyang/Projects/actCpuOffload-fp8-opt`，分支 `feat/codec-bf16-fp8-pivco`，测量时 HEAD `69c0cc296533c8c7a7ca4e4b3da050b1c744b8bd`（FP8 AdaCode 深度 ARM64-NEON 优化源码与本记录在同一提交中）
- **关键源码 sha256**：
  - `native/src/pivco_bf16.cpp`: `d91ea32dd23243a6ed644445bceaf1f776baae9b11baea8b37cd5890ac07554d`
  - `native/include/act_codec/pivco_bf16.hpp`: `7ff4a57d8fa8c4879b7f3ea889985ecd207727e2061cf260160e246a4644a1ac`
  - `native/src/adacode_fp8.cpp`: `f13c78bc88c3f86af64a51b5212c8bff5e9b99ca8792668a48ac7eeed1f39d17`
  - `native/include/act_codec/adacode_fp8.hpp`: `3b76684ad05117c801ca6f23a357670e88bdd657b44f1f1871fa8d5651b04d45`
  - `native/src/pivco_fp8.cpp`: `9208dd4b176bb05a183f09fbaad9f7cbc0def2b2a622b4f063ef38a27c0856c2`
  - `native/include/act_codec/pivco_fp8.hpp`: `c63de37bf2bc029564374165c0a36fece5c665d3a9b8f68dc34780ba841ab20d`
  - `native/src/detail/fp8_bitops.hpp`: `7d44453947e7a501a8b03ebce7321620268c69752ef0734f646e6981be4f78e0`
  - `native/src/detail/worker_pool.hpp`: `ac97749387e52472286df461a2cf8c8a9527909f786de02681f2029f6cecb429`
  - `native/CMakeLists.txt`: `30b99958e0544202c98fab80ff875cacd08cd0cf1dd55a44fd034e4142838f32`
  - `native/bench/codec_bench_cli.cpp`: `d6586b7d91fca70dfef68dddff10deacaceba885c954a871026284db4e73dff9`

## 实测 ISA 字段（432/432 行一致）

- `isa_adacode_simd`：`ARM64-NEON`
- `isa_e5m2_pack3`：`e5m2` 为 `ARM64-NEON (vqtbl2q_u8/vqtbl1q_u8)`，`bf16`/`e4m3` 为 `n/a`
- `isa_pivco_split_merge`：`ARM64-NEON`
- `isa_pivco_prims`：`neon (histogram=scalar)`（上游 NEON 后端中 histogram 按实测保留标量实现）

## 评测矩阵与运行命令

- 数据类型：`bf16`、`e4m3`（E4M3FN）、`e5m2`（E5M2）
- 编解码器：`adacode`、`pivco`（纯 PH，未启用 FSE）
- 模式：`online`、`reuse`
- 线程：`1T`、`4T`
- 尺寸：`8 KiB`（8,192 B）、`64 KiB`（65,536 B）、`256 KiB`（262,144 B）、`1 MiB`（1,048,576 B）、`4 MiB`（4,194,304 B）、`8 MiB`（8,388,608 B）
- 合成分布：`gaussian`（默认正态）、`zero_heavy`（高零值集中/双峰）、`uniform`（随机均匀，用于 raw fallback 验证）
- 计时参数：`--warmup 5 --repeats 30`，取中位数耗时；吞吐 = `raw_bytes / median_us`（MB/s，按 1e6 B/s）
- 压缩率口径：严格按 `(1 - comp_bytes / raw_bytes) × 100%`，`comp_bytes` 含完整线格式开销（header、codebook、payload、块表、padding 或 raw fallback 头）
- 命令模板（共 18 条，覆盖 3 分布 × 6 尺寸，每条产出 24 行，合计 432 行）：

```bash
./native/build-arm64/codec_bench_cli --dtype all --algo all --mode all --threads 1,4 --size <bytes> --dist <gaussian|zero_heavy|uniform> --warmup 5 --repeats 30 --format json
```

由 `benchmarks/neon_bf16_fp8_compare/run_and_verify.py` 顺序执行并落盘。

## 独立核验与 `69c0cc2` 基线对比结果

- 总行数：`432 / 432`（PASS）
- 正确性：`failed = 0`（432/432 `roundtrip_ok = true`，PASS）
- 压缩率公式复算：逐行重算 `(1 - comp_bytes / raw_bytes) × 100%`，最大绝对偏差 `4.912e-05` 百分点（均在 4 位小数舍入误差 `5e-5` 内，0 条不符，PASS）
- ISA 字段校验：0 条异常（PASS）
- FP8 AdaCode 字节一致性：全部 144/144 组 `comp_bytes` 与 `69c0cc2` 基线 **100% 逐字节一致**（0 字节偏差，压缩率 0 偏差，PASS）
- BF16 AdaCode 与 BF16/FP8 PivCo 非回归校验：全部 288/288 组 `comp_bytes` 与 `69c0cc2` 100% 一致；吞吐相对 `69c0cc2` 中位比：
  - BF16 AdaCode（72 组）：编码中位 `1.000×`，解码中位 `1.000×`
  - BF16 PivCo（72 组）：编码中位 `1.002×`，解码中位 `1.001×`
  - FP8 PivCo（144 组）：编码中位 `0.996×`，解码中位 `0.998×`
  - 结论：无系统性回归（少量 8 KiB/64 KiB 或 `uniform` memcpy 档位存在正常 macOS 调度与内存带宽波动）。

## 产物清单

- `benchmarks/neon_bf16_fp8_compare/raw_results.jsonl`：432 行原始 JSONL 记录（优化后）
- `benchmarks/neon_bf16_fp8_compare/raw_results.csv`：432 行原始 CSV 记录（优化后）
- `benchmarks/neon_bf16_fp8_compare/summary_by_dist_dtype_size.csv`：AdaCode vs PivCo 成对汇总对比（216 组，优化后）
- `benchmarks/neon_bf16_fp8_compare/fp8_adacode_opt_before_after.csv`：FP8 AdaCode 全部 144 组优化前后精确对比（`69c0cc2` vs 优化后，含优化后 PivCo 吞吐对照）
- `benchmarks/neon_bf16_fp8_compare/verification_summary.json`：独立复算核验报告与完整命令列表
- `benchmarks/neon_bf16_fp8_compare/run_and_verify.py`：评测与复算脚本
- `benchmarks/neon_bf16_fp8_compare/generate_docs.py`：记录与统一报告生成脚本
- `benchmarks/neon_bf16_fp8_compare/RECORD_NOTE.md`：本记录说明
