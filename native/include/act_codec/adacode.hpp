#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace act_codec {

constexpr uint8_t kAdacMagic[4] = {'A', 'D', 'A', 'C'};
constexpr uint8_t kAdacVersion = 1;
constexpr size_t kAdacHeaderSize = 20;
constexpr uint8_t kFlagZeroAware = 0x01;

enum class Selector : uint8_t {
    AdacodeTopK = 0,
    ContiguousOpt = 1,
    ZeroAware = 2,
};

struct Prior {
    uint8_t nbits = 3;
    uint8_t base_exp = 123;
    bool zero_aware = false;
    uint8_t codebook_version = 1;
};

struct Header {
    uint8_t version = kAdacVersion;
    uint8_t nbits = 0;  // 0 = raw fallback, 1..4 = packed exponent short codes
    uint8_t flags = 0;
    uint8_t base_exp = 0;
    uint8_t codebook_version = 1;
    uint8_t block_shift = 10;
    uint32_t num_elements = 0;
    uint32_t num_exceptions = 0;
};

struct EncodeOptions {
    Selector selector = Selector::ContiguousOpt;
    uint8_t fixed_nbits = 0;  // 0 = auto, or 1..4
    uint8_t block_shift = 10;
    bool fallback_on_expansion = true;
    uint8_t codebook_version = 1;
};

// Return active SIMD backend name ("ARM64-NEON", "x86-AVX2", "x86-SSSE3", or "Scalar").
const char* simd_backend_name();

// Build 256-bin BF16 exponent histogram.
void compute_exponent_histogram(const uint16_t* data, size_t n, uint32_t hist[256]);

// Select AdaCode parameters using the chosen selector policy.
Prior fit_prior(
    const uint16_t* data,
    size_t n,
    Selector selector = Selector::ContiguousOpt,
    uint8_t fixed_nbits = 0,
    uint8_t codebook_version = 1);

// Encode BF16 uint16 buffer into cross-language ADAC v1 wire format.
void encode(
    const uint16_t* data,
    size_t n,
    std::vector<uint8_t>& out,
    const EncodeOptions& opts = EncodeOptions{},
    const Prior* prior = nullptr);

// Encode BF16 uint16 buffer in parallel across blocks into identical ADAC v1 wire format.
// num_threads == 0 selects std::thread::hardware_concurrency().
void encode_parallel(
    const uint16_t* data,
    size_t n,
    std::vector<uint8_t>& out,
    size_t num_threads = 0,
    const EncodeOptions& opts = EncodeOptions{},
    const Prior* prior = nullptr);

// Decode ADAC v1 payload on a single thread. Returns false if header/payload is invalid.
bool decode(
    const uint8_t* in,
    size_t in_size,
    std::vector<uint16_t>& out,
    Header* out_header = nullptr);

// Decode ADAC v1 payload in parallel across blocks using block_base prefix sums.
// num_threads == 0 selects std::thread::hardware_concurrency().
bool decode_parallel(
    const uint8_t* in,
    size_t in_size,
    std::vector<uint16_t>& out,
    size_t num_threads = 0,
    Header* out_header = nullptr);

}  // namespace act_codec
