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

struct EncodeResult {
    size_t written_bytes = 0;
    uint32_t num_exceptions = 0;
    uint8_t nbits = 0;
    uint8_t base_exp = 0;
    uint8_t flags = 0;
    uint8_t codebook_version = 1;
    bool raw_fallback = false;
    bool overflowed = false;
};

// Return active SIMD backend name ("ARM64-NEON", "x86-AVX2", "x86-SSSE3", or "Scalar").
const char* simd_backend_name();

// Deterministic fixed-size byte count (header + sign_mass + exp_lanes + block_base).
size_t encoded_fixed_size(size_t n, uint8_t nbits, uint8_t block_shift = 10);

// Upper bound byte count for ADAC v1 (raw fallback payload + header).
size_t encoded_max_size(size_t n);

// Build 256-bin BF16 exponent histogram.
void compute_exponent_histogram(const uint16_t* data, size_t n, uint32_t hist[256]);

// Build 256-bin BF16 exponent histogram by strided cache-line sampling; returns sampled element count.
size_t compute_exponent_histogram_sampled(
    const uint16_t* data,
    size_t n,
    uint32_t hist[256],
    size_t sample_stride = 32);

// Select AdaCode parameters using the chosen selector policy.
Prior fit_prior(
    const uint16_t* data,
    size_t n,
    Selector selector = Selector::ContiguousOpt,
    uint8_t fixed_nbits = 0,
    uint8_t codebook_version = 1);

// Select AdaCode parameters from a sampled exponent histogram.
Prior fit_prior_sampled(
    const uint16_t* data,
    size_t n,
    Selector selector = Selector::ContiguousOpt,
    uint8_t fixed_nbits = 0,
    uint8_t codebook_version = 1,
    size_t sample_stride = 32,
    double* out_sampled_exc_ratio = nullptr);

// Zero-copy encode directly into a caller-provided buffer of capacity out_cap.
// Sets result.overflowed = true without writing past out + out_cap if out_cap is insufficient.
EncodeResult encode_into(
    const uint16_t* data,
    size_t n,
    uint8_t* out,
    size_t out_cap,
    const EncodeOptions& opts = EncodeOptions{},
    const Prior* prior = nullptr,
    size_t num_threads = 1,
    bool use_nt_stores = false);

// Zero-copy decode directly into a caller-provided uint16 buffer of element capacity out_cap.
bool decode_into(
    const uint8_t* in,
    size_t in_size,
    uint16_t* out,
    size_t out_cap,
    size_t num_threads = 1,
    Header* out_header = nullptr,
    bool use_nt_stores = false);

// Execute block-range encode/decode helpers usable by the runtime pool without re-fitting priors.
size_t max_hardware_threads();
void write_adac_header(uint8_t* dst, const Header& h);
bool parse_adac_header(const uint8_t* src, size_t in_size, Header& h);
void build_decode_lut(const Header& h, uint8_t code_lut[16]);
bool encode_raw_into(
    const uint16_t* data,
    size_t n,
    uint8_t codebook_version,
    uint8_t block_shift,
    uint8_t* out,
    size_t out_cap);
bool encode_block_slice(
    uint8_t nbits,
    bool zero_aware,
    const uint16_t* data,
    size_t n,
    size_t b_start,
    size_t b_end,
    size_t block_size,
    uint8_t base_exp,
    uint8_t* sign_mass,
    uint8_t* exp_data,
    uint8_t* exc_out_base,
    uint8_t* block_base_ptr,
    uint32_t* local_block_exc,
    uint32_t exc_base_offset,
    size_t max_allowed_exc,
    uint32_t& out_exc_count,
    bool use_nt_stores = false);
bool decode_block_slice(
    size_t b_start,
    size_t b_end,
    size_t n,
    size_t block_size,
    size_t total_num_exceptions,
    uint8_t nbits,
    const uint8_t code_lut[16],
    const uint8_t* sign_mass,
    const uint8_t* exp_data,
    const uint8_t* block_base_ptr,
    const uint8_t* invalid_exp,
    uint16_t* out,
    bool use_nt_stores = false);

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
