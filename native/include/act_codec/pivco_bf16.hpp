#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace act_codec {
namespace pivco_bf16 {

constexpr uint8_t kWireVersion = 1;
// x86 default matches official PIVCO_BLOCK_SIZE (32768); Apple arm64 uses 16384.
#if defined(__APPLE__) && defined(__aarch64__)
constexpr uint32_t kDefaultBlockSize = 16384;
#else
constexpr uint32_t kDefaultBlockSize = 32768;
#endif
// Hard wire limit equals PIVCO_WIRE_MAX_N. Encode also respects compile-time PIVCO_BLOCK_SIZE.
constexpr uint32_t kMaxBlockSize = 65535;
constexpr uint8_t kFlagRawFallback = 1u << 0;
constexpr uint8_t kFlagSingleSymbol = 1u << 1;

struct Prior {
    uint8_t code_lens[256] = {};
    uint16_t num_symbols = 0;
    uint8_t single_exp = 0;
    uint8_t codebook_version = 1;
};

struct Header {
    uint8_t version = kWireVersion;
    uint8_t flags = 0;
    uint8_t codebook_version = 1;
    uint8_t single_exp = 0;
    uint32_t num_elements = 0;
    uint32_t block_size = kDefaultBlockSize;
    uint32_t num_blocks = 0;
    uint16_t num_code_entries = 0;

    bool raw_fallback() const { return (flags & kFlagRawFallback) != 0; }
    bool single_symbol() const { return (flags & kFlagSingleSymbol) != 0; }
};

struct EncodeOptions {
    uint32_t block_size = kDefaultBlockSize;  // 0 -> kDefaultBlockSize; clamped to [1, 65535]
    bool fallback_on_expansion = true;
    uint8_t codebook_version = 1;
};

// Return active BF16 split/merge SIMD backend name
// ("x86-AVX512", "x86-AVX2", "x86-SSSE3", "ARM64-NEON", or "Scalar").
const char* bf16_simd_backend_name();

// Return active PivCo-Huffman primitive table name (e.g., "avx512", "x86_avx2", "scalar").
const char* pivco_prims_backend_name();

// Select a compiled PivCo-Huffman primitive backend by name (nullptr restores startup default).
bool select_pivco_prims_backend(const char* name);

// Build 256-bin BF16 exponent histogram.
void compute_exponent_histogram(const uint16_t* data, size_t n, uint32_t hist[256]);

// Fit length-limited PivCo-Huffman code lengths on BF16 exponents.
Prior fit_prior(const uint16_t* data, size_t n, uint8_t codebook_version = 1);

// Encode BF16 uint16 buffer into PBF1 v1 wire format
// (sign+mantissa verbatim, PivCo-Huffman only on 8-bit exponents).
void encode(
    const uint16_t* data,
    size_t n,
    std::vector<uint8_t>& out,
    const EncodeOptions& opts = EncodeOptions{},
    const Prior* prior = nullptr);

void encode_parallel(
    const uint16_t* data,
    size_t n,
    std::vector<uint8_t>& out,
    size_t num_threads = 0,
    const EncodeOptions& opts = EncodeOptions{},
    const Prior* prior = nullptr);

bool decode(
    const uint8_t* in,
    size_t in_size,
    std::vector<uint16_t>& out,
    Header* out_header = nullptr);

bool decode_parallel(
    const uint8_t* in,
    size_t in_size,
    std::vector<uint16_t>& out,
    size_t num_threads = 0,
    Header* out_header = nullptr);

// Unified compression rate: (1 - compressed_bytes / original_bytes) * 100%.
inline double compression_rate_percent(size_t original_bytes, size_t compressed_bytes) {
    if (original_bytes == 0) {
        return 0.0;
    }
    return (1.0 - static_cast<double>(compressed_bytes) / static_cast<double>(original_bytes)) * 100.0;
}

// MT segment profiling (opaque). out[0..9]: hist, prior/table, thread_create,
// parallel_wall, serial_block_wall, block_cpu, block_alloc, pivco_codec, split/merge, concat.
// meta: num_blocks, workers, calls.
uint64_t mt_pool_empty_run(size_t workers, int warmup, int repeats);
uint64_t mt_pool_empty_run_sized(size_t permanent_threads, size_t request_workers, int warmup, int repeats);
size_t mt_pool_resident_threads();
void set_mt_segment_profile(void* profile);
void* mt_segment_profile_create();
void mt_segment_profile_reset(void* profile);
void mt_segment_profile_destroy(void* profile);
void mt_segment_profile_read(const void* profile, uint64_t out[12], uint32_t meta[3]);

}  // namespace pivco_bf16
}  // namespace act_codec
