#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace act_codec {
namespace adacode_fp8 {

constexpr uint8_t kWireVersion = 1;
constexpr uint8_t kModeRaw = 0;
constexpr uint8_t kModeExp = 1;
constexpr uint8_t kModeByte = 2;  // decode-only compatibility; excluded from default search
constexpr uint8_t kFlagZeroAware = 1u << 0;

enum class Format : uint8_t {
    E4M3FN = 1,
    E5M2 = 2,
};

enum class Selector : uint8_t {
    Contiguous = 0,
    ZeroAware = 1,
    Both = 2,
};

struct Prior {
    Format format = Format::E4M3FN;
    uint8_t nbits = 0;
    uint8_t base_exp = 0;
    bool zero_aware = false;
    bool valid = false;
    uint8_t codebook_version = 1;
};

struct Header {
    uint8_t version = kWireVersion;
    Format format = Format::E4M3FN;
    uint8_t mode = kModeRaw;
    uint8_t nbits = 0;
    uint8_t flags = 0;
    uint8_t base_exp = 0;
    uint16_t block_shift = 10;
    uint32_t num_elements = 0;
    uint32_t num_exceptions = 0;
};

struct EncodeOptions {
    Selector selector = Selector::Both;
    uint8_t fixed_nbits = 0;  // 0 = auto; E4M3FN: 1..3, E5M2: 1..4
    uint16_t block_shift = 10;
    bool fallback_on_expansion = true;
    uint8_t codebook_version = 1;
};

const char* simd_backend_name();
const char* e5m2_pack3_backend_name();

void compute_exponent_histogram(const uint8_t* data, size_t n, Format fmt, uint32_t hist[32]);

Prior fit_prior(
    const uint8_t* data,
    size_t n,
    Format fmt,
    Selector selector = Selector::Both,
    uint8_t fixed_nbits = 0,
    uint16_t block_shift = 10,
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

}  // namespace adacode_fp8
}  // namespace act_codec
