# Apple M5 ARM64-NEON 合成对比评测记录（BF16 + FP8 E4M3FN/E5M2，`00fd45e` 同批次）

- **记录者**：XP（算法与实验工程师）
- **运行时间**：2026-12-30 09:40:40–09:40:49（UTC+8），全矩阵耗时 8.10 s
- **机器与硬件**：本地 Mac（`a6df4773-3741-4ba7-9f5d-cea90936941f`），Apple M5（`arm64`），`Darwin 27.4.0`（`RELEASE_ARM64_T8142`）
- **编译器与构建**：`Apple clang version 21.0.0 (clang-2100.5.3.3)`，`Target: arm64-apple-darwin27.4.0`，CMake `Release`，复用已编译二进制 `native/build-arm64/codec_bench_cli`（mtime 2026-12-29 15:49:09，晚于 `native/third_party/pivco_huffman/src/prims/neon.h` 的 2026-12-29 15:48:52；`cmake --build native/build-arm64 -- -n` 显示各目标已是最新，未重编；sha256 `3692e265f3840339bda146b91cb8b383f8b0c2aed86ae66677f330a986c92f39`）。`ctest --test-dir native/build-arm64` 3/3 通过
- **版本**：分支 `feat/codec-bf16-fp8-pivco`，HEAD `00fd45ea5ff6e7129cd140a44a3271b8ec3991d0`。源码与 HEAD 无差异
- **关键源码 sha256（测量时）**：
  - `native/src/adacode.cpp`: `824d8abad9e50fdb72a1a1c3423d3fe1ab8c985daa46379410a4539828edf00c`
  - `native/src/adacode_fp8.cpp`: `34426c67e89f0386c5a72f78aa1e81a363ebdbaff4f2da6a60ccca24f0746a91`
  - `native/src/pivco_bf16.cpp`: `64cc72e1f80eeb25636482a3494d15660d6b860c1ead76211c665b61ab863b4a`
  - `native/src/pivco_fp8.cpp`: `c22ed62567527d7b15c0c04131e77d3f14d42fb04ccbb64b2f29dac7916cace9`
  - `native/src/detail/worker_pool.hpp`: `ac97749387e52472286df461a2cf8c8a9527909f786de02681f2029f6cecb429`
  - `native/src/detail/fp8_bitops.hpp`: `ec0fac57773f04cf2d9841c2d34892abc623602eac0d26eb7e4cbb3b7b7e22c2`
  - `native/src/detail/parallel_threshold.hpp`: `de45a9bd3713a9889642d466697e7e7a4eca70dc5166db78a73d3aa52a8bf8d2`
  - `native/third_party/pivco_huffman/src/prims/neon.h`: `ae95876a6d0bbdaca6b83518b608367470d8283172eed1ec4335eabb8c79fdf1`
  - `native/include/act_codec/adacode.hpp`: `c29670095091334b27c86327902b40b3c3babae7c0d7c249981e6e9503ed8559`
  - `native/include/act_codec/adacode_fp8.hpp`: `3b76684ad05117c801ca6f23a357670e88bdd657b44f1f1871fa8d5651b04d45`
  - `native/include/act_codec/pivco_bf16.hpp`: `7ff4a57d8fa8c4879b7f3ea889985ecd207727e2061cf260160e246a4644a1ac`
  - `native/include/act_codec/pivco_fp8.hpp`: `c63de37bf2bc029564374165c0a36fece5c665d3a9b8f68dc34780ba841ab20d`
  - `native/tests/test_adacode.cpp`: `f1486b9183f6c87dc1cc5198515caaf0183641af4a8da61059b45fdd414b9de8`
  - `native/tests/test_pivco_bf16.cpp`: `55d6589d9c4b1fd4beb5a69942affbb8d526846c4052efb0c132f147084afc99`
  - `native/tests/test_fp8_codecs.cpp`: `cda1768a9fe7c83b8c3a9313d5e21c845935cb5dde7c01dfc48cb84333742ac0`
  - `native/bench/codec_bench_cli.cpp`: `ed017b66ef0b925505cb1e1602973f0994fa95b6248243b129cd102868f22fdd`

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
- 数据域：全部为合成分布，不是真实激活

## 核验结果（相对更新前归档 `raw_results.csv`，sha256 `4822fc2bb8a886555891fdb80d4a63ace6c0e1da1a1abb4335a519da7aca20e5`，备份于 `/tmp/m5_pre_00fd45e_raw.csv`）

- 行数 432/432；`roundtrip_ok=true` 432/432，`failed=0`
- 压缩率公式逐行复算最大绝对偏差 `4.912e-05` 百分点（4 位小数舍入范围内），0 条不符
- ISA 字段 432/432 与更新前归档一致，0 条异常
- `comp_bytes`：432/432 与更新前归档完全一致（0 字节偏差）
- 随后于 2026-12-30 09:41:16–09:41:24（UTC+8）完整复跑一次，432/432 roundtrip 通过，`comp_bytes` 仍为 0 偏差；4T 吞吐仍低于更新前归档。归档保留第一次运行

## 相对更新前归档的代表档变化（gaussian，MB/s）

| 实验组 | 配置说明 | 更新前编码 | 本次编码 | 编码变化 | 更新前解码 | 本次解码 |
|---|---|---|---|---|---|---|
| BF16 gaussian 1 MiB online 1T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，1T；BF16 AdaCode | 6,534.9 | 6,365.5 | 0.97× | 17,829.1 | 17,797.7 |
| BF16 gaussian 1 MiB online 4T | Apple M5 ARM64-NEON，合成 gaussian，1 MiB，online，4T；BF16 AdaCode | 15,256.6 | 11,978.0 | 0.79× | 38,716.4 | 35,369.9 |
| BF16 gaussian 8 MiB online 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，1T；BF16 AdaCode | 6,264.1 | 6,529.1 | 1.04× | 17,053.6 | 17,737.3 |
| BF16 gaussian 8 MiB online 4T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，4T；BF16 AdaCode | 22,936.7 | 15,514.1 | 0.68× | 61,054.5 | 37,610.0 |
| BF16 gaussian 8 MiB online 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，1T；BF16 PivCo | 3,793.7 | 4,767.2 | 1.26× | 17,167.0 | 16,359.4 |
| BF16 gaussian 8 MiB reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，reuse，1T；BF16 PivCo | 6,641.8 | 6,520.8 | 0.98× | 16,420.1 | 16,474.5 |
| E4M3FN gaussian 8 MiB online 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，1T；E4M3FN PivCo | 3,033.9 | 3,539.5 | 1.17× | 8,312.2 | 8,099.2 |
| E4M3FN gaussian 8 MiB reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，reuse，1T；E4M3FN PivCo | 3,966.1 | 5,115.0 | 1.29× | 8,057.7 | 7,963.7 |
| E5M2 gaussian 8 MiB online 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，online，1T；E5M2 PivCo | 2,812.8 | 3,096.2 | 1.10× | 7,532.6 | 7,503.1 |
| E5M2 gaussian 8 MiB reuse 1T | Apple M5 ARM64-NEON，合成 gaussian，8 MiB，reuse，1T；E5M2 PivCo | 3,692.3 | 4,377.0 | 1.19× | 7,298.0 | 7,239.4 |
| BF16 gaussian 8 KiB online 4T | Apple M5 ARM64-NEON，合成 gaussian，8 KiB，online，4T；BF16 AdaCode | 4,054.4 | 4,273.3 | 1.05× | 929.6 | 12,281.9 |
| E4M3FN gaussian 8 KiB online 4T | Apple M5 ARM64-NEON，合成 gaussian，8 KiB，online，4T；E4M3FN AdaCode | 728.2 | 3,855.1 | 5.29× | 975.8 | 7,861.8 |
| E5M2 gaussian 8 KiB online 4T | Apple M5 ARM64-NEON，合成 gaussian，8 KiB，online，4T；E5M2 AdaCode | 639.4 | 2,137.2 | 3.34× | 901.9 | 8,933.5 |

- 1 MiB / 8 MiB、gaussian 与 zero_heavy：1T 编码中位变化 AdaCode 0.988×、PivCo 1.174×；4T 编码中位变化 AdaCode 0.778×、PivCo 0.873×；4T 解码中位变化 AdaCode 0.745×、PivCo 0.760×。
- 8 KiB 4T：BF16 AdaCode gaussian online 解码 929.6 → 12,281.9 MB/s，与同档 1T 解码 11,570.6 MB/s 接近。E4M3FN / E5M2 AdaCode 的 8 KiB 4T 编码也升至与同档 1T 相同或接近。

## 产物清单

- `raw_results.csv` / `raw_results.jsonl`：本次 432 行原始记录
- `summary_by_dist_dtype_size.csv`：AdaCode vs PivCo 成对汇总（216 组）
- `verification_summary.json`：独立复算核验与命令列表
- `pivco_mt_opt_before_after.csv`：PivCo 216 组 `0f13c10` → `7bcbb8c` 归档前后对比（本次未改动；其中 `*_latest` 列不是 `00fd45e`）
- `fp8_adacode_opt_before_after.csv`：历史 FP8 AdaCode 优化前后对比（`69c0cc2` 基线，未改动）
- `run_and_verify.py`、`generate_docs.py`：评测与文档脚本（未改动）
