#pragma once

#include <cstddef>

// Small-tensor parallel cutoff, in input bytes, shared by adacode.cpp, adacode_fp8.cpp,
// pivco_bf16.cpp and pivco_fp8.cpp (encode_parallel / decode_parallel and the parallel
// histogram / reuse-validation paths). Below this size the WorkerPool wake/join cost
// (~10-20 us on Apple M5, ~15-25 us per-slot notify_one on Kunpeng-920) exceeds the work
// saved by 4 threads.
//   - Apple Silicon (M5): 64 KiB. Forced-4T paths only overtake 1T at ~128-256 KiB, and
//     8-32 KiB runs several times (decode: >10x) slower than 1T.
//   - Linux / Kunpeng-920 and others: 32 KiB. Kunpeng-920 single-core throughput is
//     ~1/4-1/6 of M5 and its measured 4T crossover lies between 16 and 32 KiB, so inputs
//     < 32 KiB (8/16 KiB) stay serial and >= 32 KiB (32/64 KiB) may run in parallel.
// Override at compile time with -DACT_CODEC_PARALLEL_MIN_BYTES=<bytes>.
// BF16 compares n * sizeof(uint16_t); FP8 compares n (elements = bytes).
#if defined(ACT_CODEC_PARALLEL_MIN_BYTES)
constexpr std::size_t kParallelMinInputBytes =
    static_cast<std::size_t>(ACT_CODEC_PARALLEL_MIN_BYTES);
#elif defined(__APPLE__) && defined(__aarch64__)
constexpr std::size_t kParallelMinInputBytes = 64u * 1024u;
#else
constexpr std::size_t kParallelMinInputBytes = 32u * 1024u;
#endif
