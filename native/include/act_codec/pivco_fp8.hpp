#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace act_codec {
namespace pivco_fp8 {

constexpr uint8_t kWireVersion = 1;
#if defined(__APPLE__) && defined(__aarch64__)
constexpr uint32_t kDefaultBlockSize = 16384;
#else
constexpr uint32_t kDefaultBlockSize = 32768;
#endif
// Hard wire limit <= PIVCO_WIRE_MAX_N (65535); multiple of 8 for E5M2 3-bit payload block alignment.
constexpr uint32_t kMaxBlockSize = 65528;
constexpr uint8_t kFlagRawFallback = 1u << 0;
constexpr uint8_t kFlagSingleSymbol = 1u << 1;

enum class Format : uint8_t {
    E4M3FN = 1,
    E5M2 = 2,
};

struct Prior {
    Format format = Format::E4M3FN;
    uint8_t code_lens[32] = {};
    uint16_t num_symbols = 0;
    uint8_t single_exp = 0;
    uint8_t codebook_version = 1;
    bool all_symbols_covered = false;
};

struct Header {
    uint8_t version = kWireVersion;
    Format format = Format::E4M3FN;
    uint8_t flags = 0;
    uint8_t single_exp = 0;
    uint32_t num_elements = 0;
    uint32_t block_size = kDefaultBlockSize;
    uint32_t num_blocks = 0;
};

struct EncodeOptions {
    uint32_t block_size = kDefaultBlockSize;
    bool fallback_on_expansion = true;
    uint8_t codebook_version = 1;
};

const char* fp8_simd_backend_name();
const char* e5m2_pack3_backend_name();
const char* pivco_prims_backend_name();
bool select_pivco_prims_backend(const char* name);

void compute_exponent_histogram(const uint8_t* data, size_t n, Format fmt, uint32_t hist[32]);

Prior fit_prior(
    const uint8_t* data,
    size_t n,
    Format fmt,
    uint8_t codebook_version = 1);

void encode(
    const uint8_t* data,
    size_t n,
    Format fmt,
    std::vector<uint8_t>& out,
    const EncodeOptions& opts = EncodeOptions{},
    const Prior* prior = nullptr);

void encode_parallel(
    const uint8_t* data,
    size_t n,
    Format fmt,
    std::vector<uint8_t>& out,
    size_t num_threads = 0,
    const EncodeOptions& opts = EncodeOptions{},
    const Prior* prior = nullptr);

bool decode(
    const uint8_t* in,
    size_t in_size,
    std::vector<uint8_t>& out,
    Header* out_header = nullptr);

bool decode_parallel(
    const uint8_t* in,
    size_t in_size,
    std::vector<uint8_t>& out,
    size_t num_threads = 0,
    Header* out_header = nullptr);

}  // namespace pivco_fp8
}  // namespace act_codec
