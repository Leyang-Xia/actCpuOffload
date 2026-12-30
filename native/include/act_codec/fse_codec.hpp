#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace act_codec {
namespace fse_codec {

constexpr uint8_t kWireVersion = 1;
#if defined(__APPLE__) && defined(__aarch64__)
constexpr uint32_t kDefaultBlockSize = 16384;
#else
constexpr uint32_t kDefaultBlockSize = 32768;
#endif
constexpr uint32_t kMaxBf16BlockSize = 65535;
constexpr uint32_t kMaxFp8BlockSize = 65528;

constexpr uint8_t kFlagRawFallback = 1u << 0;
constexpr uint8_t kFlagSingleSymbol = 1u << 1;
constexpr uint8_t kFlagExternalPrior = 1u << 2;

enum class Format : uint8_t {
    BF16 = 0,
    E4M3FN = 1,
    E5M2 = 2,
};

struct PriorData;
struct Prior {
    std::shared_ptr<const PriorData> impl;
    explicit operator bool() const { return impl != nullptr; }
};

struct Header {
    uint8_t version = kWireVersion;
    Format format = Format::BF16;
    uint8_t flags = 0;
    uint8_t single_exp = 0;
    uint32_t num_elements = 0;
    uint32_t block_size = 0;
    uint32_t num_blocks = 0;

    bool raw_fallback() const { return (flags & kFlagRawFallback) != 0; }
    bool single_symbol() const { return (flags & kFlagSingleSymbol) != 0; }
    bool external_prior() const { return (flags & kFlagExternalPrior) != 0; }
};

struct EncodeOptions {
    uint32_t block_size = 0;          // 0 = platform default matching PivCo
    bool fallback_on_expansion = true;
    uint8_t table_log = 0;            // 0 = default adaptive; 5..12 = explicit
    bool external_prior = false;      // supplementary experiment only
};

Prior fit_prior(const uint16_t* data, size_t n, uint8_t table_log = 0);
Prior fit_prior(const uint8_t* data, size_t n, Format fmt, uint8_t table_log = 0);

void encode(const uint16_t* data, size_t n, std::vector<uint8_t>& out,
            const EncodeOptions& opts = {}, const Prior* prior = nullptr);
void encode(const uint8_t* data, size_t n, Format fmt, std::vector<uint8_t>& out,
            const EncodeOptions& opts = {}, const Prior* prior = nullptr);

void encode_parallel(const uint16_t* data, size_t n, std::vector<uint8_t>& out,
                     size_t num_threads = 0, const EncodeOptions& opts = {},
                     const Prior* prior = nullptr);
void encode_parallel(const uint8_t* data, size_t n, Format fmt, std::vector<uint8_t>& out,
                     size_t num_threads = 0, const EncodeOptions& opts = {},
                     const Prior* prior = nullptr);

bool decode(const uint8_t* in, size_t in_size, std::vector<uint16_t>& out,
            Header* out_header = nullptr, const Prior* prior = nullptr);
bool decode(const uint8_t* in, size_t in_size, std::vector<uint8_t>& out,
            Header* out_header = nullptr, const Prior* prior = nullptr);
bool decode_parallel(const uint8_t* in, size_t in_size, std::vector<uint16_t>& out,
                     size_t num_threads = 0, Header* out_header = nullptr,
                     const Prior* prior = nullptr);
bool decode_parallel(const uint8_t* in, size_t in_size, std::vector<uint8_t>& out,
                     size_t num_threads = 0, Header* out_header = nullptr,
                     const Prior* prior = nullptr);

}  // namespace fse_codec
}  // namespace act_codec
