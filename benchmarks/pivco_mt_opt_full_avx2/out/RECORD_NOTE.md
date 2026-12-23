# PivCo 优化后全量测量记录：x86_avx2，7824 个 saved BF16 tensor

- 记录者：XP。运行时间 2026-12-24 00:05:47 至 00:15:06 CST。未 commit，未 push。
- 机器：Leyang Windows 上的 WSL Ubuntu，AMD Ryzen 7 9800X3D，8 核 8 线程。
- 工作树：/home/leyang/projects/actCpuOffload-pivco，分支 feat/pivco-huffman-bf16，HEAD b759b07。
- 源码哈希（构建前、运行前、每个模型前、运行后均核对，全部一致）：
  - native/src/pivco_bf16.cpp ae10c903c3411489661884afbecf2f29c8c9a718520c8bccc349784657cdfcb4
  - native/include/act_codec/pivco_bf16.hpp 7ff4a57d8fa8c4879b7f3ea889985ecd207727e2061cf260160e246a4644a1ac
  - 其余源码哈希见 meta/source_hashes_before_build.txt 和 meta/hashes_*.txt。
- 构建：在本目录 build/ 内用 cmake Release 从当前工作树源码构建 libact_codec.a 和 libpivco_huffman.a，再用 g++ -O3 -DNDEBUG -mavx2 编译 harness（命令见 meta/harness_compile_cmd.txt）。没有使用优化前 snapshot 的库，也没有改动工作树的 cmake-build-release。
- harness：src/compare_saved_tensors_mt_opt_full_avx2.cpp，由上次 x86_avx2 抽样 harness 改写而来（抽样副本见 src/compare_saved_tensors_avx2_sample.copied.cpp）。改动：只接受后端名 x86_avx2，sample 路径必须是 "-"，拒绝覆盖已有输出，并在计时区间之外增加 1T 与 4T 输出一致性检查。
- ISA：启动时调用 select_pivco_prims_backend("x86_avx2")，默认后端是 avx512_zen45，选择后为 x86_avx2；选择失败或名字不符即退出。每行记录 isa_bf16_simd=x86-AVX2、isa_pivco_prims=x86_avx2、isa_adacode_simd=x86-AVX2，7824 行全部如此。
- 数据：/home/leyang/projects/actCpuOffload/data/raw/gpu_activation_datasets/<model>/saved/*.bf16.index.jsonl，按 offset/nbytes 切分单个 tensor，排除 .bool/.i64/.i32/.u64。行数：Qwen3-1.7B 3168，opt-1.3b 1744，granite-3.1-1b-a400m-base 2912，合计 7824。
- 口径：warmup=1，repeats=5，取中位数；固定 1 线程和 4 线程（1T 用 encode/decode，4T 用 encode_parallel/decode_parallel 且 num_threads=4）；online 与 reuse-prior 分开，encode 与 decode 分开。reuse 的 prior 取同一 operator 文件中的前一个 tensor，prior 的 fit 不计入 reuse encode 时间。每个 operator 文件的首个 tensor 没有 reuse，共 20 个，已排除。PivCo reuse 分为真正复用（reuse_prior_applied=true，1754 个）和内部 refit（6050 个）。
- 吞吐：原始字节 / 中位时间，单位 MB/s（1e6 字节）。同时给出按原始字节加权的值和逐 tensor 吞吐的中位数。
- 压缩率：(1 - 压后大小 / 压前大小) × 100%。更好的 AdaCode 指每个 tensor 上 contiguous_opt 与 zero_aware 压后较小的那个。没有加入 FP8 拼 uint16 的 naive 对比。

## 正确性
- roundtrip bit-exact：PivCo、contiguous_opt、zero_aware 的 online 与 reuse 失败数均为 0。
- 1T 与 4T 输出一致：三个 codec 的 online/reuse 编码字节 1T 与 4T 相同，且与计时时的编码一致；同一编码分别用 1T 和 4T 解码，结果相同且 bit-exact。失败数 0/7824。见每行的 identity_1t_4t 字段。
- 压后字节与优化前全量 jsonl（benchmarks/pivco_vs_adacode/*.jsonl，avx512_zen45）逐 tensor 对比：PivCo、contiguous_opt、zero_aware 的 comp_bytes 和 reuse_comp_bytes 均为 7824/7824 一致，reuse_measured 与 reuse_prior_applied 也全部一致。
- 与优化前 x86_avx2 抽样（snapshot results/pivco_avx2_xp/raw，144 个 tensor）对比：三个 codec 的 comp_bytes 和 reuse_comp_bytes 均为 144/144 一致。

## 压缩率（online）
| 范围 | PivCo | 更好的 AdaCode |
|---|---|---|
| ALL 7824 | 33.1085% | 29.4331% |
| Qwen3-1.7B | 32.2365% | 28.2869% |
| opt-1.3b | 36.1541% | 33.2305% |
| granite | 32.2966% | 28.4933% |

reuse：PivCo 32.8181%，更好的 AdaCode 23.6575%。7824 个 tensor 上 PivCo 压后都小于更好的 AdaCode。

## 吞吐（ALL，MB/s，字节加权 / 逐 tensor 中位数）
| 组 | 方向 | 线程 | 优化后 PivCo x86_avx2 | 更好的 AdaCode（本次运行） | 优化前 PivCo avx512_zen45（上次全量） |
|---|---|---|---|---|---|
| online | encode | 1T | 3093.8 / 3155.6 | 6002.3 / 6341.7 | 4230.0 / 4646.8 |
| online | encode | 4T | 4761.7 / 4771.1 | 6192.5 / 5130.0 | 2929.7 / 3405.8 |
| online | decode | 1T | 13618.0 / 14332.4 | 17062.8 / 18217.5 | 18742.3 / 21145.0 |
| online | decode | 4T | 29190.6 / 36749.3 | 12225.7 / 10444.4 | 7933.7 / 8649.6 |
| reuse 真复用 | encode | 1T | 3055.5 / 3162.4 | 17720.3 / 18231.8 | 4153.1 / 4644.0 |
| reuse 真复用 | encode | 4T | 4663.8 / 4704.2 | 11087.9 / 10541.2 | 3164.7 / 3251.4 |
| reuse 真复用 | decode | 1T | 13434.8 / 14253.3 | 17316.0 / 18390.1 | 18649.8 / 21235.9 |
| reuse 真复用 | decode | 4T | 28978.1 / 36207.7 | 10763.3 / 10322.5 | 7449.9 / 8411.1 |
| reuse refit | encode | 1T | 3107.0 / 3172.3 | 16843.7 / 17788.1 | 4267.7 / 4662.8 |
| reuse refit | encode | 4T | 4794.0 / 4791.8 | 11596.8 / 10545.8 | 3363.2 / 3494.3 |
| reuse refit | decode | 1T | 13530.8 / 14389.6 | 17921.5 / 18289.6 | 18604.7 / 21031.5 |
| reuse refit | decode | 4T | 29015.9 / 37156.0 | 13627.1 / 10617.5 | 7890.4 / 8541.7 |

注意：优化前全量是 avx512_zen45，ISA 与本次不同，而且是另一次运行，所以只能作为参考。同一 ISA 的优化前后对比见 out/preopt_avx2_sample_compare.txt：在优化前 x86_avx2 抽样的 144 个 tensor 上，优化后 PivCo 在各组都更快，其中 online 4T decode 为 27660.7 对 11214.9（字节加权）。同一批 tensor 上 AdaCode 本次也比抽样时快约 3% 到 6%，说明两次运行的机器状态不完全相同。

与更好的 AdaCode 相比：1T 下 encode 和 decode 都更慢；4T 下 decode 更快（online 7821/7824 个 tensor 更快），encode 仍更慢（online 2802/7824 个更快）。逐 tensor 胜负见 out/win_tie_loss_vs_better_adacode.csv。

## 4T/1T 耗时比（online，PivCo，按耗时之和 / 逐 tensor 中位数；小于 1 表示 4T 更快）
| 大小 | n | encode 优化后 | decode 优化后 | encode 优化前 zen45 | decode 优化前 zen45 |
|---|---|---|---|---|---|
| 全部 | 7824 | 0.650 / 0.662 | 0.467 / 0.395 | 1.444 / 1.274 | 2.362 / 2.436 |
| 8KiB | 192 | 0.958 / 0.964 | 0.979 / 0.985 | 0.933 / 0.938 | 0.945 / 0.950 |
| 32KiB | 16 | 0.974 / 0.986 | 0.971 / 0.981 | 0.805 / 0.961 | 0.981 / 0.986 |
| 64KiB | 16 | 0.975 / 0.985 | 0.989 / 0.989 | 0.969 / 0.981 | 0.996 / 0.996 |
| 512KiB | 384 | 0.932 / 0.927 | 0.429 / 0.416 | 3.077 / 3.088 | 11.810 / 11.638 |
| 1MiB | 1840 | 0.763 / 0.754 | 0.376 / 0.370 | 2.292 / 1.830 | 5.492 / 5.502 |
| 2MiB | 3136 | 0.659 / 0.657 | 0.397 / 0.378 | 1.940 / 1.252 | 3.423 / 2.452 |
| 4MiB | 768 | 0.613 / 0.614 | 0.402 / 0.379 | 0.958 / 0.947 | 1.598 / 1.560 |
| 6MiB | 896 | 0.607 / 0.606 | 0.533 / 0.532 | 1.334 / 1.071 | 1.712 / 1.201 |
| 8MiB | 576 | 0.655 / 0.623 | 0.547 / 0.512 | 0.918 / 0.864 | 1.076 / 0.981 |

reuse 各组以及 AdaCode 的比值见 out/ratio_4t_1t_by_size.csv。

## 文件
- raw/{Qwen3-1.7B,opt-1.3b,granite-3.1-1b-a400m-base}.mt_opt_avx2.jsonl：原始逐 tensor 记录
- logs/run_full.log：运行日志，含哈希核对、后端选择和 DONE 行
- out/SUMMARY_full.txt、checks_full.json、compression_full.csv、throughput_summary_full.csv、throughput_vs_better_adacode_full.csv、win_tie_loss_vs_better_adacode.csv、ratio_4t_1t_by_size.csv、tensor_level_full.csv、preopt_avx2_sample_compare.txt
- run_full_mt_opt_avx2.sh：运行脚本，运行前后核对哈希
- src/analyze_full_mt_opt_avx2.py：汇总脚本
- benchmarks/pivco_mt_baseline/ 没有触碰。
