#pragma once

// Exact unmodified copy of the original C++17 AdaCode implementation preserved
// solely for differential correctness testing and before/after benchmarking.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

namespace act_codec_baseline {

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
    uint8_t nbits = 0;
    uint8_t flags = 0;
    uint8_t base_exp = 0;
    uint8_t codebook_version = 1;
    uint8_t block_shift = 10;
    uint32_t num_elements = 0;
    uint32_t num_exceptions = 0;
};

struct EncodeOptions {
    Selector selector = Selector::ContiguousOpt;
    uint8_t fixed_nbits = 0;
    uint8_t block_shift = 10;
    bool fallback_on_expansion = true;
    uint8_t codebook_version = 1;
};

namespace detail {

inline void write_u16_le(uint8_t* dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFF);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

inline void write_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFF);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
}

inline uint16_t read_u16_le(const uint8_t* src) {
    return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* src) {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline std::pair<uint8_t, uint64_t> best_contiguous_window(const uint32_t hist[256], uint32_t width, uint32_t min_exp) {
    if (width == 0 || min_exp >= 256) {
        return {static_cast<uint8_t>(std::min<uint32_t>(min_exp, 255)), 0};
    }
    const uint32_t usable = 256 - min_exp;
    if (width >= usable) {
        uint64_t total = 0;
        for (uint32_t i = min_exp; i < 256; ++i) {
            total += hist[i];
        }
        return {static_cast<uint8_t>(min_exp), total};
    }

    uint64_t window_sum = 0;
    for (uint32_t i = min_exp; i < min_exp + width; ++i) {
        window_sum += hist[i];
    }
    uint32_t best_base = min_exp;
    uint64_t best_sum = window_sum;
    for (uint32_t base = min_exp + 1; base <= 256 - width; ++base) {
        window_sum += hist[base + width - 1];
        window_sum -= hist[base - 1];
        if (window_sum > best_sum) {
            best_sum = window_sum;
            best_base = base;
        }
    }
    return {static_cast<uint8_t>(best_base), best_sum};
}

inline void write_header(uint8_t* dst, const Header& h) {
    std::memcpy(dst, kAdacMagic, 4);
    dst[4] = h.version;
    dst[5] = h.nbits;
    dst[6] = h.flags;
    dst[7] = h.base_exp;
    dst[8] = h.codebook_version;
    dst[9] = h.block_shift;
    write_u16_le(dst + 10, 0);
    write_u32_le(dst + 12, h.num_elements);
    write_u32_le(dst + 16, h.num_exceptions);
}

inline bool parse_header(const uint8_t* src, size_t in_size, Header& h) {
    if (in_size < kAdacHeaderSize) {
        return false;
    }
    if (std::memcmp(src, kAdacMagic, 4) != 0) {
        return false;
    }
    h.version = src[4];
    if (h.version != kAdacVersion) {
        return false;
    }
    h.nbits = src[5];
    h.flags = src[6];
    h.base_exp = src[7];
    h.codebook_version = src[8];
    h.block_shift = src[9];
    h.num_elements = read_u32_le(src + 12);
    h.num_exceptions = read_u32_le(src + 16);
    return true;
}

inline void encode_raw_payload(const uint16_t* data, size_t n, uint8_t codebook_version, uint8_t block_shift, std::vector<uint8_t>& out) {
    out.resize(kAdacHeaderSize + n * 2);
    Header h;
    h.nbits = 0;
    h.flags = 0;
    h.base_exp = 0;
    h.codebook_version = codebook_version;
    h.block_shift = block_shift;
    h.num_elements = static_cast<uint32_t>(n);
    h.num_exceptions = 0;
    write_header(out.data(), h);
    uint8_t* body = out.data() + kAdacHeaderSize;
    for (size_t i = 0; i < n; ++i) {
        write_u16_le(body + i * 2, data[i]);
    }
}

inline void decode_block_range(
    size_t b_start,
    size_t b_end,
    size_t n,
    size_t block_size,
    uint8_t nbits,
    const uint8_t code_lut[16],
    const uint8_t* sign_mass,
    const uint8_t* exp_data,
    const uint8_t* block_base_ptr,
    const uint8_t* invalid_exp,
    uint16_t* out) {
    const uint32_t mask = (1u << nbits) - 1u;
    for (size_t b = b_start; b < b_end; ++b) {
        const size_t elem_start = b * block_size;
        const size_t elem_end = std::min(n, elem_start + block_size);
        size_t exc_cursor = (b == 0) ? 0u : static_cast<size_t>(read_u32_le(block_base_ptr + (b - 1) * 4));

        for (size_t i_base = elem_start; i_base < elem_end; i_base += 8) {
            const size_t lane_idx = i_base >> 3;
            const uint8_t* lane_ptr = exp_data + lane_idx * nbits;
            uint32_t packed = 0;
            for (uint8_t byte_i = 0; byte_i < nbits; ++byte_i) {
                packed = (packed << 8) | static_cast<uint32_t>(lane_ptr[byte_i]);
            }
            const size_t count = std::min<size_t>(8, elem_end - i_base);
            for (size_t inner = 0; inner < count; ++inner) {
                const uint32_t code = (packed >> ((7u - inner) * nbits)) & mask;
                const uint8_t exp = (code == 0u) ? invalid_exp[exc_cursor++] : code_lut[code];
                const uint8_t sm = sign_mass[i_base + inner];
                out[i_base + inner] = static_cast<uint16_t>(
                    ((static_cast<uint16_t>(sm) & 0x80u) << 8) |
                    (static_cast<uint16_t>(exp) << 7) |
                    (static_cast<uint16_t>(sm) & 0x7Fu));
            }
        }
    }
}

}  // namespace detail

inline void compute_exponent_histogram(const uint16_t* data, size_t n, uint32_t hist[256]) {
    std::fill(hist, hist + 256, 0u);
    for (size_t i = 0; i < n; ++i) {
        hist[(data[i] >> 7) & 0xFFu] += 1;
    }
}

inline Prior fit_prior(
    const uint16_t* data,
    size_t n,
    Selector selector = Selector::ContiguousOpt,
    uint8_t fixed_nbits = 0,
    uint8_t codebook_version = 1) {
    Prior p;
    p.codebook_version = codebook_version;
    if (n == 0) {
        p.nbits = (fixed_nbits >= 1 && fixed_nbits <= 4) ? fixed_nbits : 3;
        p.base_exp = 123;
        p.zero_aware = false;
        return p;
    }

    uint32_t hist[256];
    compute_exponent_histogram(data, n, hist);
    const uint64_t total = static_cast<uint64_t>(n);

    if (selector == Selector::AdacodeTopK) {
        std::array<std::pair<uint32_t, uint32_t>, 256> ranked;
        for (uint32_t e = 0; e < 256; ++e) {
            ranked[e] = {hist[e], e};
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second > b.second;
        });

        std::array<uint8_t, 3> cands = {2, 3, 4};
        uint64_t best_mem = total * 8ull;
        uint8_t best_nb = (fixed_nbits >= 1 && fixed_nbits <= 4) ? fixed_nbits : 2;
        uint32_t best_right = 129;

        for (uint8_t nb : cands) {
            if (fixed_nbits != 0 && nb != fixed_nbits) continue;
            const uint32_t width = (1u << nb) - 1u;
            uint64_t kept = 0;
            uint32_t max_idx = 0;
            for (uint32_t k = 0; k < width; ++k) {
                if (ranked[k].first > 0) {
                    kept += ranked[k].first;
                    max_idx = std::max(max_idx, ranked[k].second);
                }
            }
            const uint64_t outliers = total - kept;
            const uint64_t mem = total * nb + outliers * 8ull;
            if (fixed_nbits != 0 || mem < best_mem) {
                best_mem = mem;
                best_nb = nb;
                best_right = max_idx;
            }
        }
        const uint32_t width = (1u << best_nb) - 1u;
        const uint32_t clamped_right = std::max(width - 1u, best_right);
        p.nbits = best_nb;
        p.base_exp = static_cast<uint8_t>(clamped_right - width + 1u);
        p.zero_aware = false;
        return p;
    }

    double best_bpv = std::numeric_limits<double>::infinity();
    Prior best_std;
    best_std.codebook_version = codebook_version;
    for (uint8_t nb = 1; nb <= 4; ++nb) {
        if (fixed_nbits != 0 && nb != fixed_nbits) continue;
        const uint32_t width = (1u << nb) - 1u;
        auto [base_exp, kept] = detail::best_contiguous_window(hist, width, 0);
        const double q = 1.0 - static_cast<double>(kept) / static_cast<double>(total);
        const double bpv = static_cast<double>(8 + nb) + 8.0 * q;
        if (bpv < best_bpv) {
            best_bpv = bpv;
            best_std.nbits = nb;
            best_std.base_exp = base_exp;
            best_std.zero_aware = false;
        }
    }

    if (selector == Selector::ContiguousOpt) {
        return best_std;
    }

    double best_za_bpv = std::numeric_limits<double>::infinity();
    Prior best_za;
    best_za.codebook_version = codebook_version;
    for (uint8_t nb = 2; nb <= 4; ++nb) {
        if (fixed_nbits != 0 && nb != fixed_nbits) continue;
        const uint32_t nz_width = (1u << nb) - 2u;
        auto [base_exp, nz_kept] = detail::best_contiguous_window(hist, nz_width, 1);
        const uint64_t kept = static_cast<uint64_t>(hist[0]) + nz_kept;
        const double q = 1.0 - static_cast<double>(kept) / static_cast<double>(total);
        const double bpv = static_cast<double>(8 + nb) + 8.0 * q;
        if (bpv < best_za_bpv) {
            best_za_bpv = bpv;
            best_za.nbits = nb;
            best_za.base_exp = base_exp;
            best_za.zero_aware = true;
        }
    }

    if (!std::isfinite(best_za_bpv) || (fixed_nbits == 0 && best_bpv <= best_za_bpv)) {
        return best_std;
    }
    return best_za;
}

inline void encode(
    const uint16_t* data,
    size_t n,
    std::vector<uint8_t>& out,
    const EncodeOptions& opts = EncodeOptions{},
    const Prior* prior = nullptr) {
    const uint8_t bshift = std::max<uint8_t>(3, std::min<uint8_t>(20, opts.block_shift));
    if (n == 0) {
        const uint8_t cb_ver = prior ? prior->codebook_version : opts.codebook_version;
        detail::encode_raw_payload(data, 0, cb_ver, bshift, out);
        return;
    }

    Prior active = prior
        ? *prior
        : fit_prior(data, n, opts.selector, opts.fixed_nbits, opts.codebook_version);

    const uint8_t nbits = active.nbits;
    if (nbits < 1 || nbits > 4) {
        detail::encode_raw_payload(data, n, active.codebook_version, bshift, out);
        return;
    }
    const bool zero_aware = active.zero_aware && (nbits >= 2);
    const uint8_t base_exp = active.base_exp;
    const uint8_t cb_ver = active.codebook_version;
    const uint8_t flags = zero_aware ? kFlagZeroAware : 0;

    uint8_t lut[256] = {0};
    if (zero_aware) {
        lut[0] = 1;
        const uint32_t width = (1u << nbits) - 2u;
        const uint32_t end_e = std::min<uint32_t>(256u, static_cast<uint32_t>(base_exp) + width);
        for (uint32_t e = std::max<uint32_t>(1u, base_exp); e < end_e; ++e) {
            lut[e] = static_cast<uint8_t>(2u + (e - base_exp));
        }
    } else {
        const uint32_t width = (1u << nbits) - 1u;
        const uint32_t end_e = std::min<uint32_t>(256u, static_cast<uint32_t>(base_exp) + width);
        for (uint32_t e = static_cast<uint32_t>(base_exp); e < end_e; ++e) {
            lut[e] = static_cast<uint8_t>(1u + (e - base_exp));
        }
    }

    const size_t block_size = size_t{1} << bshift;
    const size_t num_blocks = (n + block_size - 1) / block_size;
    const size_t num_lanes = (n + 7) / 8;
    const size_t exp_bytes = num_lanes * nbits;
    const size_t bb_bytes = num_blocks * 4;

    out.resize(kAdacHeaderSize + n + exp_bytes + bb_bytes);
    uint8_t* sign_mass = out.data() + kAdacHeaderSize;
    uint8_t* exp_data = sign_mass + n;
    uint8_t* block_base_ptr = exp_data + exp_bytes;

    std::vector<uint8_t> invalid_exp;
    invalid_exp.reserve(n / 16);

    uint32_t exc_count = 0;
    size_t block_idx = 0;
    size_t block_end = std::min(block_size, n);

    for (size_t lane_idx = 0; lane_idx < num_lanes; ++lane_idx) {
        const size_t base_i = lane_idx * 8;
        const size_t lane_count = std::min<size_t>(8, n - base_i);
        uint32_t packed = 0;
        for (size_t inner = 0; inner < lane_count; ++inner) {
            const size_t i = base_i + inner;
            const uint16_t val = data[i];
            sign_mass[i] = static_cast<uint8_t>(((val >> 8) & 0x80u) | (val & 0x7Fu));
            const uint8_t exp = static_cast<uint8_t>((val >> 7) & 0xFFu);
            const uint8_t code = lut[exp];
            if (code == 0) {
                invalid_exp.push_back(exp);
                ++exc_count;
            } else {
                packed |= static_cast<uint32_t>(code) << ((7u - inner) * nbits);
            }
            if (i + 1 == block_end) {
                detail::write_u32_le(block_base_ptr + block_idx * 4, exc_count);
                ++block_idx;
                block_end = std::min(block_end + block_size, n);
            }
        }
        uint8_t* out_lane = exp_data + lane_idx * nbits;
        for (uint8_t b = 0; b < nbits; ++b) {
            out_lane[b] = static_cast<uint8_t>((packed >> (8u * (nbits - 1u - b))) & 0xFFu);
        }
    }

    const size_t total_len = kAdacHeaderSize + n + exp_bytes + bb_bytes + invalid_exp.size();
    if (opts.fallback_on_expansion && total_len >= n * 2) {
        detail::encode_raw_payload(data, n, cb_ver, bshift, out);
        return;
    }

    Header h;
    h.nbits = nbits;
    h.flags = flags;
    h.base_exp = base_exp;
    h.codebook_version = cb_ver;
    h.block_shift = bshift;
    h.num_elements = static_cast<uint32_t>(n);
    h.num_exceptions = exc_count;
    detail::write_header(out.data(), h);

    out.resize(total_len);
    if (!invalid_exp.empty()) {
        std::memcpy(out.data() + kAdacHeaderSize + n + exp_bytes + bb_bytes, invalid_exp.data(), invalid_exp.size());
    }
}

inline bool decode_parallel(
    const uint8_t* in,
    size_t in_size,
    std::vector<uint16_t>& out,
    size_t num_threads = 0,
    Header* out_header = nullptr) {
    Header h;
    if (!detail::parse_header(in, in_size, h)) {
        return false;
    }
    if (out_header) {
        *out_header = h;
    }
    const size_t n = h.num_elements;
    out.resize(n);
    if (n == 0) {
        return true;
    }

    if (h.nbits == 0) {
        if (in_size != kAdacHeaderSize + n * 2) {
            return false;
        }
        const uint8_t* raw_ptr = in + kAdacHeaderSize;
        for (size_t i = 0; i < n; ++i) {
            out[i] = detail::read_u16_le(raw_ptr + i * 2);
        }
        return true;
    }

    if (h.nbits > 4 || h.block_shift < 3 || h.block_shift > 20) {
        return false;
    }

    const size_t block_size = size_t{1} << h.block_shift;
    const size_t num_blocks = (n + block_size - 1) / block_size;
    const size_t num_lanes = (n + 7) / 8;
    const size_t exp_bytes = num_lanes * h.nbits;
    const size_t bb_bytes = num_blocks * 4;
    const size_t expected_size = kAdacHeaderSize + n + exp_bytes + bb_bytes + h.num_exceptions;
    if (in_size != expected_size) {
        return false;
    }

    const uint8_t* sign_mass = in + kAdacHeaderSize;
    const uint8_t* exp_data = sign_mass + n;
    const uint8_t* block_base_ptr = exp_data + exp_bytes;
    const uint8_t* invalid_exp = block_base_ptr + bb_bytes;

    uint32_t prev_exc = 0;
    for (size_t b = 0; b < num_blocks; ++b) {
        const uint32_t cur_exc = detail::read_u32_le(block_base_ptr + b * 4);
        if (cur_exc < prev_exc || cur_exc > h.num_exceptions) {
            return false;
        }
        prev_exc = cur_exc;
    }
    if (prev_exc != h.num_exceptions) {
        return false;
    }

    uint8_t code_lut[16] = {0};
    const bool zero_aware = (h.flags & kFlagZeroAware) != 0;
    const uint32_t code_space = 1u << h.nbits;
    if (zero_aware) {
        code_lut[1] = 0;
        for (uint32_t c = 2; c < code_space; ++c) {
            code_lut[c] = static_cast<uint8_t>((h.base_exp + c - 2u) & 0xFFu);
        }
    } else {
        for (uint32_t c = 1; c < code_space; ++c) {
            code_lut[c] = static_cast<uint8_t>((h.base_exp + c - 1u) & 0xFFu);
        }
    }

    if (num_threads == 0) {
        num_threads = std::max<size_t>(1, std::thread::hardware_concurrency());
    }
    const size_t workers = std::min(num_threads, num_blocks);
    if (workers <= 1 || n < 4096) {
        detail::decode_block_range(0, num_blocks, n, block_size, h.nbits, code_lut, sign_mass, exp_data, block_base_ptr, invalid_exp, out.data());
        return true;
    }

    std::vector<std::thread> threads;
    threads.reserve(workers - 1);
    for (size_t t = 1; t < workers; ++t) {
        const size_t b0 = (num_blocks * t) / workers;
        const size_t b1 = (num_blocks * (t + 1)) / workers;
        threads.emplace_back(
            detail::decode_block_range,
            b0,
            b1,
            n,
            block_size,
            h.nbits,
            code_lut,
            sign_mass,
            exp_data,
            block_base_ptr,
            invalid_exp,
            out.data());
    }
    detail::decode_block_range(0, num_blocks / workers, n, block_size, h.nbits, code_lut, sign_mass, exp_data, block_base_ptr, invalid_exp, out.data());
    for (auto& th : threads) {
        th.join();
    }
    return true;
}

inline bool decode(
    const uint8_t* in,
    size_t in_size,
    std::vector<uint16_t>& out,
    Header* out_header = nullptr) {
    return decode_parallel(in, in_size, out, 1, out_header);
}

}  // namespace act_codec_baseline
