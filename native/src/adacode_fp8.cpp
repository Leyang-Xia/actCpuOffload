#include "act_codec/adacode_fp8.hpp"

#include "detail/fp8_bitops.hpp"
#include "detail/worker_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace act_codec {
namespace adacode_fp8 {
namespace {

// Small-tensor parallel cutoff, in input bytes. Below 64 KiB the WorkerPool wake/join
// cost (~10-20 us on Apple M5, ~15-25 us per-slot notify_one on Kunpeng-920) exceeds the
// work saved by 4 threads: on M5 the forced-4T paths only overtake 1T at ~128-256 KiB, and
// 8-32 KiB runs several times (decode: >10x) slower than 1T. Kunpeng-920 single-core
// throughput is ~1/4-1/6 of M5, so its crossover in bytes is ~3-5x smaller; 64 KiB keeps
// 64-128 KiB eligible for 4T there while sending < 64 KiB (8/16/32 KiB) to the serial path.
// FP8: n is in elements = bytes.
constexpr size_t kParallelMinInputBytes = 64u * 1024u;

constexpr char kMagic[4] = {'A', 'D', 'F', '8'};
constexpr size_t kHeaderSize = 20;

struct FormatSpec {
    uint8_t id;
    uint8_t exp_shift;
    uint8_t exp_bits;
    uint8_t payload_bits;
    uint8_t num_bins;
    uint8_t max_nbits;
};

inline FormatSpec get_spec(Format fmt) {
    if (fmt == Format::E4M3FN) {
        return {1, 3, 4, 4, 16, 3};
    }
    return {2, 2, 5, 3, 32, 4};
}

inline void write_u16_le(uint8_t* dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void write_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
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

inline uint16_t normalize_block_shift(uint16_t bs) {
    if (bs < 3) return 10;
    if (bs > 20) return 20;
    return bs;
}

inline void write_header(uint8_t* dst, Format fmt, uint8_t mode, uint8_t nbits, uint8_t flags,
                         uint8_t base_exp, uint16_t block_shift, uint32_t n, uint32_t num_exc) {
    std::memcpy(dst, kMagic, 4);
    dst[4] = kWireVersion;
    dst[5] = static_cast<uint8_t>(fmt);
    dst[6] = mode;
    dst[7] = nbits;
    dst[8] = flags;
    dst[9] = base_exp;
    write_u16_le(dst + 10, block_shift);
    write_u32_le(dst + 12, n);
    write_u32_le(dst + 16, num_exc);
}

inline void write_raw_fallback(const uint8_t* data, size_t n, Format fmt, uint16_t block_shift,
                               std::vector<uint8_t>& out) {
    out.resize(kHeaderSize + n);
    write_header(out.data(), fmt, kModeRaw, 0, 0, 0, block_shift, static_cast<uint32_t>(n), 0);
    if (n > 0) std::memcpy(out.data() + kHeaderSize, data, n);
}

inline void build_lut(uint8_t num_bins, uint8_t nbits, uint8_t base, bool zero_aware, uint8_t lut[32]) {
    std::memset(lut, 0, 32);
    if (zero_aware) {
        lut[0] = 1;
        const uint32_t width = (1u << nbits) - 2u;
        const uint32_t end = std::min<uint32_t>(num_bins, static_cast<uint32_t>(base) + width);
        for (uint32_t e = std::max<uint32_t>(1u, base); e < end; ++e) {
            lut[e] = static_cast<uint8_t>(2u + (e - base));
        }
    } else {
        const uint32_t width = (1u << nbits) - 1u;
        const uint32_t end = std::min<uint32_t>(num_bins, static_cast<uint32_t>(base) + width);
        for (uint32_t e = base; e < end; ++e) {
            lut[e] = static_cast<uint8_t>(1u + (e - base));
        }
    }
}

inline void build_inv_lut(uint8_t nbits, uint8_t base, bool zero_aware, uint8_t inv[16]) {
    std::memset(inv, 0, 16);
    const uint32_t code_space = 1u << nbits;
    if (zero_aware) {
        if (code_space > 1) inv[1] = 0;
        for (uint32_t c = 2; c < code_space; ++c) {
            inv[c] = static_cast<uint8_t>((static_cast<uint32_t>(base) + c - 2u) & 0xFFu);
        }
    } else {
        for (uint32_t c = 1; c < code_space; ++c) {
            inv[c] = static_cast<uint8_t>((static_cast<uint32_t>(base) + c - 1u) & 0xFFu);
        }
    }
}

inline void best_window(const uint32_t* counts, uint32_t num_bins, uint32_t width, uint32_t min_exp,
                        uint8_t& best_base, uint64_t& best_sum) {
    best_base = static_cast<uint8_t>(min_exp);
    best_sum = 0;
    if (width == 0 || min_exp >= num_bins) return;
    const uint32_t max_base = (num_bins > width) ? (num_bins - width) : min_exp;
    uint64_t cur = 0;
    const uint32_t init_end = std::min(num_bins, min_exp + width);
    for (uint32_t e = min_exp; e < init_end; ++e) cur += counts[e];
    best_sum = cur;
    best_base = static_cast<uint8_t>(min_exp);
    for (uint32_t b = min_exp + 1; b <= max_base; ++b) {
        cur = cur - counts[b - 1] + counts[b + width - 1];
        if (cur > best_sum) {
            best_sum = cur;
            best_base = static_cast<uint8_t>(b);
        }
    }
}

Prior fit_prior_from_hist(const uint32_t hist[32], size_t n, Format fmt, Selector selector,
                          uint8_t fixed_nbits, uint16_t block_shift, uint8_t codebook_version,
                          size_t* out_best_total = nullptr) {
    Prior p;
    p.format = fmt;
    p.codebook_version = codebook_version;
    if (n == 0) return p;

    const FormatSpec spec = get_spec(fmt);
    const uint16_t bs = normalize_block_shift(block_shift);
    const size_t block_size = size_t{1} << bs;
    const size_t num_blocks = (n + block_size - 1u) / block_size;
    const size_t payload_len = detail::fp8_payload_bytes(n, spec.payload_bits);
    const size_t num_lanes = (n + 7u) / 8u;
    const size_t bb_len = num_blocks * 4u;

    bool have_best = false;
    size_t best_total = std::numeric_limits<size_t>::max();

    auto eval_candidate = [&](uint8_t nbits, bool zero_aware) {
        if (nbits < 1 || nbits > spec.max_nbits) return;
        if (zero_aware && nbits < 2) return;
        const uint32_t width = zero_aware ? ((1u << nbits) - 2u) : ((1u << nbits) - 1u);
        const uint32_t min_exp = zero_aware ? 1u : 0u;
        uint8_t base = 0;
        uint64_t win_sum = 0;
        best_window(hist, spec.num_bins, width, min_exp, base, win_sum);
        uint8_t lut[32];
        build_lut(spec.num_bins, nbits, base, zero_aware, lut);
        uint64_t covered = 0;
        for (uint32_t e = 0; e < spec.num_bins; ++e) {
            if (lut[e] != 0) covered += hist[e];
        }
        const size_t num_exc = n - static_cast<size_t>(covered);
        const size_t exc_len = (num_exc * static_cast<size_t>(spec.exp_bits) + 7u) / 8u;
        const size_t total_len = kHeaderSize + payload_len + num_lanes * nbits + bb_len + exc_len;
        if (!have_best || total_len < best_total) {
            have_best = true;
            best_total = total_len;
            p.nbits = nbits;
            p.base_exp = base;
            p.zero_aware = zero_aware;
            p.valid = true;
        }
    };

    if (fixed_nbits != 0) {
        const uint8_t nb = std::min(fixed_nbits, spec.max_nbits);
        if (selector == Selector::Contiguous || selector == Selector::Both) {
            eval_candidate(nb, false);
        }
        if (selector == Selector::ZeroAware || selector == Selector::Both) {
            eval_candidate(nb, true);
        }
    } else {
        if (selector == Selector::Contiguous || selector == Selector::Both) {
            for (uint8_t nb = 1; nb <= spec.max_nbits; ++nb) eval_candidate(nb, false);
        }
        if (selector == Selector::ZeroAware || selector == Selector::Both) {
            for (uint8_t nb = 2; nb <= spec.max_nbits; ++nb) eval_candidate(nb, true);
        }
    }
    if (out_best_total) *out_best_total = best_total;
    return p;
}

#if ACT_CODEC_FP8_USE_NEON

constexpr std::array<uint8_t, 256> make_popcnt8() {
    std::array<uint8_t, 256> t{};
    for (uint32_t m = 0; m < 256; ++m) {
        uint8_t c = 0;
        for (uint32_t b = 0; b < 8; ++b) {
            c += static_cast<uint8_t>((m >> b) & 1u);
        }
        t[m] = c;
    }
    return t;
}

constexpr std::array<std::array<uint8_t, 8>, 256> make_compact_table() {
    std::array<std::array<uint8_t, 8>, 256> t{};
    for (uint32_t m = 0; m < 256; ++m) {
        uint32_t k = 0;
        for (uint32_t j = 0; j < 8; ++j) {
            if ((m >> j) & 1u) {
                t[m][k++] = static_cast<uint8_t>(j);
            }
        }
    }
    return t;
}

constexpr std::array<std::array<uint8_t, 8>, 256> make_expand_table() {
    std::array<std::array<uint8_t, 8>, 256> t{};
    for (uint32_t m = 0; m < 256; ++m) {
        uint8_t k = 0;
        for (uint32_t j = 0; j < 8; ++j) {
            if ((m >> j) & 1u) {
                t[m][j] = k++;
            } else {
                t[m][j] = 0xFFu;
            }
        }
    }
    return t;
}

alignas(64) constexpr auto kPopcnt8 = make_popcnt8();
alignas(64) constexpr auto kCompactTable = make_compact_table();
alignas(64) constexpr auto kExpandTable = make_expand_table();

alignas(16) constexpr uint8_t kBitWeights16[16] = {
    1, 2, 4, 8, 16, 32, 64, 128,
    1, 2, 4, 8, 16, 32, 64, 128,
};

alignas(16) constexpr int8_t kShift1Enc[16] = {
    7, 6, 5, 4, 3, 2, 1, 0,
    7, 6, 5, 4, 3, 2, 1, 0,
};

alignas(16) constexpr int8_t kShift2Enc[16] = {
    6, 4, 2, 0, 6, 4, 2, 0,
    6, 4, 2, 0, 6, 4, 2, 0,
};

alignas(16) constexpr uint8_t kPack3Idx0[16] = {
    0, 2, 5, 8, 10, 13, 16, 18, 21, 24, 26, 29, 255, 255, 255, 255,
};
alignas(16) constexpr uint8_t kPack3Idx1[16] = {
    1, 3, 6, 9, 11, 14, 17, 19, 22, 25, 27, 30, 255, 255, 255, 255,
};
alignas(16) constexpr uint8_t kPack3Idx2[16] = {
    2, 4, 7, 10, 12, 15, 18, 20, 23, 26, 28, 31, 255, 255, 255, 255,
};
alignas(16) constexpr uint8_t kPack3Idx3[16] = {
    255, 5, 255, 255, 13, 255, 255, 21, 255, 255, 29, 255, 255, 255, 255, 255,
};
alignas(16) constexpr int8_t kPack3Sh0[16] = {
    5, 7, 6, 5, 7, 6, 5, 7, 6, 5, 7, 6, 0, 0, 0, 0,
};
alignas(16) constexpr int8_t kPack3Sh1[16] = {
    2, 4, 3, 2, 4, 3, 2, 4, 3, 2, 4, 3, 0, 0, 0, 0,
};
alignas(16) constexpr int8_t kPack3Sh2[16] = {
    -1, 1, 0, -1, 1, 0, -1, 1, 0, -1, 1, 0, 0, 0, 0, 0,
};

alignas(16) constexpr uint8_t kUnpack1Idx0[16] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
};
alignas(16) constexpr uint8_t kUnpack1Idx1[16] = {
    2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
};
alignas(16) constexpr int8_t kUnpack1Sh[16] = {
    -7, -6, -5, -4, -3, -2, -1, 0, -7, -6, -5, -4, -3, -2, -1, 0,
};

alignas(16) constexpr uint8_t kUnpack2Idx0[16] = {
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
};
alignas(16) constexpr uint8_t kUnpack2Idx1[16] = {
    4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7,
};
alignas(16) constexpr int8_t kUnpack2Sh[16] = {
    -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2, 0,
};

alignas(16) constexpr uint8_t kUnpack3IdxLo0[16] = {
    0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5,
};
alignas(16) constexpr uint8_t kUnpack3IdxHi0[16] = {
    255, 255, 1, 255, 255, 2, 255, 255, 255, 255, 4, 255, 255, 5, 255, 255,
};
alignas(16) constexpr uint8_t kUnpack3IdxLo1[16] = {
    6, 6, 6, 7, 7, 7, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11,
};
alignas(16) constexpr uint8_t kUnpack3IdxHi1[16] = {
    255, 255, 7, 255, 255, 8, 255, 255, 255, 255, 10, 255, 255, 11, 255, 255,
};
alignas(16) constexpr int8_t kUnpack3ShLo[16] = {
    -5, -2, 1, -4, -1, 2, -3, 0, -5, -2, 1, -4, -1, 2, -3, 0,
};
alignas(16) constexpr int8_t kUnpack3ShHi[16] = {
    0, 0, -7, 0, 0, -6, 0, 0, 0, 0, -7, 0, 0, -6, 0, 0,
};

inline uint32_t neon_exc_masks32(uint8x16_t is_exc0, uint8x16_t is_exc1, uint8x16_t bit_w) {
    const uint8x16_t b0 = vandq_u8(is_exc0, bit_w);
    const uint8x16_t b1 = vandq_u8(is_exc1, bit_w);
    const uint8x16_t p1 = vpaddq_u8(b0, b1);
    const uint8x16_t p2 = vpaddq_u8(p1, p1);
    const uint8x16_t p3 = vpaddq_u8(p2, p2);
    return vgetq_lane_u32(vreinterpretq_u32_u8(p3), 0);
}

inline void pack3_32_neon(uint8x16_t a, uint8x16_t b, uint8_t* dst) {
    const uint8x16x2_t pair = {{a, b}};
    const uint8x16_t t0 = vshlq_u8(vqtbl2q_u8(pair, vld1q_u8(kPack3Idx0)), vld1q_s8(kPack3Sh0));
    const uint8x16_t t1 = vshlq_u8(vqtbl2q_u8(pair, vld1q_u8(kPack3Idx1)), vld1q_s8(kPack3Sh1));
    const uint8x16_t t2 = vshlq_u8(vqtbl2q_u8(pair, vld1q_u8(kPack3Idx2)), vld1q_s8(kPack3Sh2));
    const uint8x16_t t3 = vshrq_n_u8(vqtbl2q_u8(pair, vld1q_u8(kPack3Idx3)), 2);
    const uint8x16_t res = vorrq_u8(vorrq_u8(t0, t1), vorrq_u8(t2, t3));
    const uint64_t lo = vgetq_lane_u64(vreinterpretq_u64_u8(res), 0);
    const uint32_t hi = vgetq_lane_u32(vreinterpretq_u32_u8(res), 2);
    std::memcpy(dst, &lo, 8);
    std::memcpy(dst + 8, &hi, 4);
}

inline void unpack3_32_neon(const uint8_t* src, uint8x16_t& out0, uint8x16_t& out1) {
    uint64_t lo = 0;
    uint32_t hi = 0;
    std::memcpy(&lo, src, 8);
    std::memcpy(&hi, src + 8, 4);
    const uint8x16_t raw = vcombine_u8(vcreate_u8(lo), vcreate_u8(static_cast<uint64_t>(hi)));
    const int8x16_t sh_lo = vld1q_s8(kUnpack3ShLo);
    const int8x16_t sh_hi = vld1q_s8(kUnpack3ShHi);
    const uint8x16_t mask07 = vdupq_n_u8(0x07u);
    out0 = vandq_u8(
        vorrq_u8(vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(kUnpack3IdxLo0)), sh_lo),
                 vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(kUnpack3IdxHi0)), sh_hi)),
        mask07);
    out1 = vandq_u8(
        vorrq_u8(vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(kUnpack3IdxLo1)), sh_lo),
                 vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(kUnpack3IdxHi1)), sh_hi)),
        mask07);
}

template <int NBITS>
inline void pack_codes32_neon(uint8x16_t c0, uint8x16_t c1, uint8_t* dst) {
    if constexpr (NBITS == 1) {
        const int8x16_t sh = vld1q_s8(kShift1Enc);
        const uint8x16_t b0 = vshlq_u8(c0, sh);
        const uint8x16_t b1 = vshlq_u8(c1, sh);
        const uint8x16_t p1 = vpaddq_u8(b0, b1);
        const uint8x16_t p2 = vpaddq_u8(p1, p1);
        const uint8x16_t p3 = vpaddq_u8(p2, p2);
        const uint32_t out4 = vgetq_lane_u32(vreinterpretq_u32_u8(p3), 0);
        std::memcpy(dst, &out4, 4);
    } else if constexpr (NBITS == 2) {
        const int8x16_t sh = vld1q_s8(kShift2Enc);
        const uint8x16_t s0 = vshlq_u8(c0, sh);
        const uint8x16_t s1 = vshlq_u8(c1, sh);
        const uint8x16_t p1 = vpaddq_u8(s0, s1);
        const uint8x16_t p2 = vpaddq_u8(p1, p1);
        vst1_u8(dst, vget_low_u8(p2));
    } else if constexpr (NBITS == 3) {
        pack3_32_neon(c0, c1, dst);
    } else if constexpr (NBITS == 4) {
        const uint8x16_t even = vuzp1q_u8(c0, c1);
        const uint8x16_t odd = vuzp2q_u8(c0, c1);
        vst1q_u8(dst, vsliq_n_u8(odd, even, 4));
    }
}

template <int NBITS>
inline void unpack_codes32_neon(const uint8_t* src, uint8x16_t& c0, uint8x16_t& c1) {
    if constexpr (NBITS == 1) {
        uint32_t w = 0;
        std::memcpy(&w, src, 4);
        const uint8x16_t raw = vreinterpretq_u8_u32(vdupq_n_u32(w));
        const int8x16_t sh = vld1q_s8(kUnpack1Sh);
        const uint8x16_t mask01 = vdupq_n_u8(0x01u);
        c0 = vandq_u8(vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(kUnpack1Idx0)), sh), mask01);
        c1 = vandq_u8(vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(kUnpack1Idx1)), sh), mask01);
    } else if constexpr (NBITS == 2) {
        const uint8x8_t raw8 = vld1_u8(src);
        const uint8x16_t raw = vcombine_u8(raw8, raw8);
        const int8x16_t sh = vld1q_s8(kUnpack2Sh);
        const uint8x16_t mask03 = vdupq_n_u8(0x03u);
        c0 = vandq_u8(vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(kUnpack2Idx0)), sh), mask03);
        c1 = vandq_u8(vshlq_u8(vqtbl1q_u8(raw, vld1q_u8(kUnpack2Idx1)), sh), mask03);
    } else if constexpr (NBITS == 3) {
        unpack3_32_neon(src, c0, c1);
    } else if constexpr (NBITS == 4) {
        const uint8x16_t pk = vld1q_u8(src);
        const uint8x16_t hi = vshrq_n_u8(pk, 4);
        const uint8x16_t lo = vandq_u8(pk, vdupq_n_u8(0x0Fu));
        c0 = vzip1q_u8(hi, lo);
        c1 = vzip2q_u8(hi, lo);
    }
}

template <Format FMT, int NBITS>
size_t encode_block_fused_neon(const uint8_t* src, size_t len, const uint8_t lut[32],
                               uint8_t* payload_dst, uint8_t* lane_dst, uint8_t* exc_dst) {
    uint8_t* exc_ptr = exc_dst;
    size_t i = 0;

    const uint8x16_t v_bit_w = vld1q_u8(kBitWeights16);

    if constexpr (FMT == Format::E4M3FN) {
        const uint8x16_t vlut = vld1q_u8(lut);
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t mask07 = vdupq_n_u8(0x07u);
        for (; i + 32 <= len; i += 32) {
            const uint8x16_t v0 = vld1q_u8(src + i);
            const uint8x16_t v1 = vld1q_u8(src + i + 16);

            const uint8x16_t e0 = vandq_u8(vshrq_n_u8(v0, 3), mask0f);
            const uint8x16_t e1 = vandq_u8(vshrq_n_u8(v1, 3), mask0f);

            const uint8x16_t p0 = vbslq_u8(mask07, v0, vshrq_n_u8(v0, 4));
            const uint8x16_t p1 = vbslq_u8(mask07, v1, vshrq_n_u8(v1, 4));
            const uint8x16_t even = vuzp1q_u8(p0, p1);
            const uint8x16_t odd = vuzp2q_u8(p0, p1);
            vst1q_u8(payload_dst + (i >> 1), vsliq_n_u8(odd, even, 4));

            const uint8x16_t c0 = vqtbl1q_u8(vlut, e0);
            const uint8x16_t c1 = vqtbl1q_u8(vlut, e1);
            pack_codes32_neon<NBITS>(c0, c1, lane_dst + (i >> 3) * NBITS);

            const uint32_t masks = neon_exc_masks32(vceqzq_u8(c0), vceqzq_u8(c1), v_bit_w);
            const uint32_t m0 = masks & 0xFFu;
            const uint32_t m1 = (masks >> 8) & 0xFFu;
            const uint32_t m2 = (masks >> 16) & 0xFFu;
            const uint32_t m3 = masks >> 24;

            const uint32_t n0 = kPopcnt8[m0];
            const uint32_t n1 = kPopcnt8[m1];
            const uint32_t n2 = kPopcnt8[m2];
            const uint32_t n3 = kPopcnt8[m3];

            vst1_u8(exc_ptr, vtbl1_u8(vget_low_u8(e0), vld1_u8(kCompactTable[m0].data())));
            exc_ptr += n0;
            vst1_u8(exc_ptr, vtbl1_u8(vget_high_u8(e0), vld1_u8(kCompactTable[m1].data())));
            exc_ptr += n1;
            vst1_u8(exc_ptr, vtbl1_u8(vget_low_u8(e1), vld1_u8(kCompactTable[m2].data())));
            exc_ptr += n2;
            vst1_u8(exc_ptr, vtbl1_u8(vget_high_u8(e1), vld1_u8(kCompactTable[m3].data())));
            exc_ptr += n3;
        }
    } else {
        const uint8x16x2_t vlut = {{vld1q_u8(lut), vld1q_u8(lut + 16)}};
        const uint8x16_t mask1f = vdupq_n_u8(0x1Fu);
        const uint8x16_t mask03 = vdupq_n_u8(0x03u);
        for (; i + 32 <= len; i += 32) {
            const uint8x16_t v0 = vld1q_u8(src + i);
            const uint8x16_t v1 = vld1q_u8(src + i + 16);

            const uint8x16_t e0 = vandq_u8(vshrq_n_u8(v0, 2), mask1f);
            const uint8x16_t e1 = vandq_u8(vshrq_n_u8(v1, 2), mask1f);

            const uint8x16_t p0 = vbslq_u8(mask03, v0, vshrq_n_u8(v0, 5));
            const uint8x16_t p1 = vbslq_u8(mask03, v1, vshrq_n_u8(v1, 5));
            pack3_32_neon(p0, p1, payload_dst + (i >> 3) * 3u);

            const uint8x16_t c0 = vqtbl2q_u8(vlut, e0);
            const uint8x16_t c1 = vqtbl2q_u8(vlut, e1);
            pack_codes32_neon<NBITS>(c0, c1, lane_dst + (i >> 3) * NBITS);

            const uint32_t masks = neon_exc_masks32(vceqzq_u8(c0), vceqzq_u8(c1), v_bit_w);
            const uint32_t m0 = masks & 0xFFu;
            const uint32_t m1 = (masks >> 8) & 0xFFu;
            const uint32_t m2 = (masks >> 16) & 0xFFu;
            const uint32_t m3 = masks >> 24;

            const uint32_t n0 = kPopcnt8[m0];
            const uint32_t n1 = kPopcnt8[m1];
            const uint32_t n2 = kPopcnt8[m2];
            const uint32_t n3 = kPopcnt8[m3];

            vst1_u8(exc_ptr, vtbl1_u8(vget_low_u8(e0), vld1_u8(kCompactTable[m0].data())));
            exc_ptr += n0;
            vst1_u8(exc_ptr, vtbl1_u8(vget_high_u8(e0), vld1_u8(kCompactTable[m1].data())));
            exc_ptr += n1;
            vst1_u8(exc_ptr, vtbl1_u8(vget_low_u8(e1), vld1_u8(kCompactTable[m2].data())));
            exc_ptr += n2;
            vst1_u8(exc_ptr, vtbl1_u8(vget_high_u8(e1), vld1_u8(kCompactTable[m3].data())));
            exc_ptr += n3;
        }
    }

    if (i < len) {
        const size_t rem = len - i;
        uint8_t tail_exp[32];
        uint8_t tail_codes[32];
        if constexpr (FMT == Format::E4M3FN) {
            detail::split_e4m3_range(src + i, rem, tail_exp, payload_dst + (i >> 1));
        } else {
            detail::split_e5m2_range(src + i, rem, tail_exp, payload_dst + (i >> 3) * 3u);
        }
        for (size_t k = 0; k < rem; ++k) {
            const uint8_t c = lut[tail_exp[k]];
            tail_codes[k] = c;
            if (c == 0) *exc_ptr++ = tail_exp[k];
        }
        detail::lane_pack_range(tail_codes, rem, static_cast<uint8_t>(NBITS), lane_dst + (i >> 3) * NBITS);
    }

    return static_cast<size_t>(exc_ptr - exc_dst);
}

inline size_t encode_block_fused(Format fmt, uint8_t nbits, const uint8_t* src, size_t len,
                                 const uint8_t lut[32], uint8_t* payload_dst, uint8_t* lane_dst,
                                 uint8_t* exc_dst) {
    if (fmt == Format::E4M3FN) {
        switch (nbits) {
            case 1: return encode_block_fused_neon<Format::E4M3FN, 1>(src, len, lut, payload_dst, lane_dst, exc_dst);
            case 2: return encode_block_fused_neon<Format::E4M3FN, 2>(src, len, lut, payload_dst, lane_dst, exc_dst);
            case 3: return encode_block_fused_neon<Format::E4M3FN, 3>(src, len, lut, payload_dst, lane_dst, exc_dst);
            default: break;
        }
    } else {
        switch (nbits) {
            case 1: return encode_block_fused_neon<Format::E5M2, 1>(src, len, lut, payload_dst, lane_dst, exc_dst);
            case 2: return encode_block_fused_neon<Format::E5M2, 2>(src, len, lut, payload_dst, lane_dst, exc_dst);
            case 3: return encode_block_fused_neon<Format::E5M2, 3>(src, len, lut, payload_dst, lane_dst, exc_dst);
            case 4: return encode_block_fused_neon<Format::E5M2, 4>(src, len, lut, payload_dst, lane_dst, exc_dst);
            default: break;
        }
    }
    return 0;
}

template <Format FMT, int NBITS>
bool decode_block_fused_neon(const uint8_t* payload_src, const uint8_t* lane_src,
                             const uint8_t* exc_ptr, size_t exc_len, uint32_t exc_start,
                             uint32_t exc_end, const uint8_t inv[16], size_t len,
                             uint8_t* out_dst, detail::WorkerScratch& scratch) {
    const uint32_t exc_count = exc_end - exc_start;
    const uint8x16_t vinv = vld1q_u8(inv);
    const uint8x16_t mask80 = vdupq_n_u8(0x80u);
    size_t i = 0;

    if (exc_count == 0) {
        if constexpr (FMT == Format::E4M3FN) {
            const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
            const uint8x16_t mask07 = vdupq_n_u8(0x07u);
            for (; i + 32 <= len; i += 32) {
                uint8x16_t c0, c1;
                unpack_codes32_neon<NBITS>(lane_src + (i >> 3) * NBITS, c0, c1);
                if (vminvq_u8(vminq_u8(c0, c1)) == 0) return false;
                const uint8x16_t e0 = vqtbl1q_u8(vinv, c0);
                const uint8x16_t e1 = vqtbl1q_u8(vinv, c1);

                const uint8x16_t pk = vld1q_u8(payload_src + (i >> 1));
                const uint8x16_t hi = vshrq_n_u8(pk, 4);
                const uint8x16_t lo = vandq_u8(pk, mask0f);
                const uint8x16_t p0 = vzip1q_u8(hi, lo);
                const uint8x16_t p1 = vzip2q_u8(hi, lo);

                const uint8x16_t r0 = vbslq_u8(mask80, vshlq_n_u8(p0, 4), vsliq_n_u8(vandq_u8(p0, mask07), e0, 3));
                const uint8x16_t r1 = vbslq_u8(mask80, vshlq_n_u8(p1, 4), vsliq_n_u8(vandq_u8(p1, mask07), e1, 3));
                vst1q_u8(out_dst + i, r0);
                vst1q_u8(out_dst + i + 16, r1);
            }
        } else {
            const uint8x16_t mask03 = vdupq_n_u8(0x03u);
            for (; i + 32 <= len; i += 32) {
                uint8x16_t c0, c1;
                unpack_codes32_neon<NBITS>(lane_src + (i >> 3) * NBITS, c0, c1);
                if (vminvq_u8(vminq_u8(c0, c1)) == 0) return false;
                const uint8x16_t e0 = vqtbl1q_u8(vinv, c0);
                const uint8x16_t e1 = vqtbl1q_u8(vinv, c1);

                uint8x16_t p0, p1;
                unpack3_32_neon(payload_src + (i >> 3) * 3u, p0, p1);

                const uint8x16_t r0 = vbslq_u8(mask80, vshlq_n_u8(p0, 5), vsliq_n_u8(vandq_u8(p0, mask03), e0, 2));
                const uint8x16_t r1 = vbslq_u8(mask80, vshlq_n_u8(p1, 5), vsliq_n_u8(vandq_u8(p1, mask03), e1, 2));
                vst1q_u8(out_dst + i, r0);
                vst1q_u8(out_dst + i + 16, r1);
            }
        }

        if (i < len) {
            const size_t rem = len - i;
            uint8_t tail_codes[32];
            uint8_t tail_exp[32];
            detail::lane_unpack_range(lane_src + (i >> 3) * NBITS, rem, static_cast<uint8_t>(NBITS), tail_codes);
            for (size_t k = 0; k < rem; ++k) {
                if (tail_codes[k] == 0) return false;
                tail_exp[k] = inv[tail_codes[k]];
            }
            if constexpr (FMT == Format::E4M3FN) {
                detail::join_e4m3_range(tail_exp, payload_src + (i >> 1), rem, out_dst + i);
            } else {
                detail::join_e5m2_range(tail_exp, payload_src + (i >> 3) * 3u, rem, out_dst + i);
            }
        }
        return true;
    }

    alignas(16) uint8_t stack_exc[1024 + 32];
    uint8_t* block_exc = stack_exc;
    if (len > 1024) {
        if (scratch.exp_buf.size() < len + 32) scratch.exp_buf.resize(len + 32);
        block_exc = scratch.exp_buf.data();
    }
    const uint8_t exp_bits = (FMT == Format::E4M3FN) ? 4u : 5u;
    if (exc_count > len) return false;
    detail::unpack_bits_msb_range(exc_ptr, exc_len, exc_start, exc_count, exp_bits, block_exc);
    std::memset(block_exc + exc_count, 0, 32);

    const uint8x16_t v_bit_w = vld1q_u8(kBitWeights16);
    uint32_t exc_pos = 0;

    if constexpr (FMT == Format::E4M3FN) {
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        const uint8x16_t mask07 = vdupq_n_u8(0x07u);
        for (; i + 32 <= len; i += 32) {
            uint8x16_t c0, c1;
            unpack_codes32_neon<NBITS>(lane_src + (i >> 3) * NBITS, c0, c1);
            uint8x16_t e0 = vqtbl1q_u8(vinv, c0);
            uint8x16_t e1 = vqtbl1q_u8(vinv, c1);

            const uint32_t masks = neon_exc_masks32(vceqzq_u8(c0), vceqzq_u8(c1), v_bit_w);
            const uint32_t m0 = masks & 0xFFu;
            const uint32_t m1 = (masks >> 8) & 0xFFu;
            const uint32_t m2 = (masks >> 16) & 0xFFu;
            const uint32_t m3 = masks >> 24;

            const uint32_t o0 = exc_pos;
            const uint32_t o1 = o0 + kPopcnt8[m0];
            const uint32_t o2 = o1 + kPopcnt8[m1];
            const uint32_t o3 = o2 + kPopcnt8[m2];
            exc_pos = o3 + kPopcnt8[m3];
            if (exc_pos > exc_count) return false;

            const uint8x8_t x0 = vtbl1_u8(vld1_u8(block_exc + o0), vld1_u8(kExpandTable[m0].data()));
            const uint8x8_t x1 = vtbl1_u8(vld1_u8(block_exc + o1), vld1_u8(kExpandTable[m1].data()));
            const uint8x8_t x2 = vtbl1_u8(vld1_u8(block_exc + o2), vld1_u8(kExpandTable[m2].data()));
            const uint8x8_t x3 = vtbl1_u8(vld1_u8(block_exc + o3), vld1_u8(kExpandTable[m3].data()));

            e0 = vorrq_u8(e0, vcombine_u8(x0, x1));
            e1 = vorrq_u8(e1, vcombine_u8(x2, x3));

            const uint8x16_t pk = vld1q_u8(payload_src + (i >> 1));
            const uint8x16_t hi = vshrq_n_u8(pk, 4);
            const uint8x16_t lo = vandq_u8(pk, mask0f);
            const uint8x16_t p0 = vzip1q_u8(hi, lo);
            const uint8x16_t p1 = vzip2q_u8(hi, lo);

            const uint8x16_t r0 = vbslq_u8(mask80, vshlq_n_u8(p0, 4), vsliq_n_u8(vandq_u8(p0, mask07), e0, 3));
            const uint8x16_t r1 = vbslq_u8(mask80, vshlq_n_u8(p1, 4), vsliq_n_u8(vandq_u8(p1, mask07), e1, 3));
            vst1q_u8(out_dst + i, r0);
            vst1q_u8(out_dst + i + 16, r1);
        }
    } else {
        const uint8x16_t mask03 = vdupq_n_u8(0x03u);
        for (; i + 32 <= len; i += 32) {
            uint8x16_t c0, c1;
            unpack_codes32_neon<NBITS>(lane_src + (i >> 3) * NBITS, c0, c1);
            uint8x16_t e0 = vqtbl1q_u8(vinv, c0);
            uint8x16_t e1 = vqtbl1q_u8(vinv, c1);

            const uint32_t masks = neon_exc_masks32(vceqzq_u8(c0), vceqzq_u8(c1), v_bit_w);
            const uint32_t m0 = masks & 0xFFu;
            const uint32_t m1 = (masks >> 8) & 0xFFu;
            const uint32_t m2 = (masks >> 16) & 0xFFu;
            const uint32_t m3 = masks >> 24;

            const uint32_t o0 = exc_pos;
            const uint32_t o1 = o0 + kPopcnt8[m0];
            const uint32_t o2 = o1 + kPopcnt8[m1];
            const uint32_t o3 = o2 + kPopcnt8[m2];
            exc_pos = o3 + kPopcnt8[m3];
            if (exc_pos > exc_count) return false;

            const uint8x8_t x0 = vtbl1_u8(vld1_u8(block_exc + o0), vld1_u8(kExpandTable[m0].data()));
            const uint8x8_t x1 = vtbl1_u8(vld1_u8(block_exc + o1), vld1_u8(kExpandTable[m1].data()));
            const uint8x8_t x2 = vtbl1_u8(vld1_u8(block_exc + o2), vld1_u8(kExpandTable[m2].data()));
            const uint8x8_t x3 = vtbl1_u8(vld1_u8(block_exc + o3), vld1_u8(kExpandTable[m3].data()));

            e0 = vorrq_u8(e0, vcombine_u8(x0, x1));
            e1 = vorrq_u8(e1, vcombine_u8(x2, x3));

            uint8x16_t p0, p1;
            unpack3_32_neon(payload_src + (i >> 3) * 3u, p0, p1);

            const uint8x16_t r0 = vbslq_u8(mask80, vshlq_n_u8(p0, 5), vsliq_n_u8(vandq_u8(p0, mask03), e0, 2));
            const uint8x16_t r1 = vbslq_u8(mask80, vshlq_n_u8(p1, 5), vsliq_n_u8(vandq_u8(p1, mask03), e1, 2));
            vst1q_u8(out_dst + i, r0);
            vst1q_u8(out_dst + i + 16, r1);
        }
    }

    if (i < len) {
        const size_t rem = len - i;
        uint8_t tail_codes[32];
        uint8_t tail_exp[32];
        detail::lane_unpack_range(lane_src + (i >> 3) * NBITS, rem, static_cast<uint8_t>(NBITS), tail_codes);
        for (size_t k = 0; k < rem; ++k) {
            const uint8_t c = tail_codes[k];
            if (c == 0) {
                if (exc_pos >= exc_count) return false;
                tail_exp[k] = block_exc[exc_pos++];
            } else {
                tail_exp[k] = inv[c];
            }
        }
        if constexpr (FMT == Format::E4M3FN) {
            detail::join_e4m3_range(tail_exp, payload_src + (i >> 1), rem, out_dst + i);
        } else {
            detail::join_e5m2_range(tail_exp, payload_src + (i >> 3) * 3u, rem, out_dst + i);
        }
    }

    return exc_pos == exc_count;
}

inline bool decode_block_fused(Format fmt, uint8_t nbits, const uint8_t* payload_src,
                               const uint8_t* lane_src, const uint8_t* exc_ptr, size_t exc_len,
                               uint32_t exc_start, uint32_t exc_end, const uint8_t inv[16],
                               size_t len, uint8_t* out_dst, detail::WorkerScratch& scratch) {
    if (fmt == Format::E4M3FN) {
        switch (nbits) {
            case 1: return decode_block_fused_neon<Format::E4M3FN, 1>(payload_src, lane_src, exc_ptr, exc_len, exc_start, exc_end, inv, len, out_dst, scratch);
            case 2: return decode_block_fused_neon<Format::E4M3FN, 2>(payload_src, lane_src, exc_ptr, exc_len, exc_start, exc_end, inv, len, out_dst, scratch);
            case 3: return decode_block_fused_neon<Format::E4M3FN, 3>(payload_src, lane_src, exc_ptr, exc_len, exc_start, exc_end, inv, len, out_dst, scratch);
            default: break;
        }
    } else {
        switch (nbits) {
            case 1: return decode_block_fused_neon<Format::E5M2, 1>(payload_src, lane_src, exc_ptr, exc_len, exc_start, exc_end, inv, len, out_dst, scratch);
            case 2: return decode_block_fused_neon<Format::E5M2, 2>(payload_src, lane_src, exc_ptr, exc_len, exc_start, exc_end, inv, len, out_dst, scratch);
            case 3: return decode_block_fused_neon<Format::E5M2, 3>(payload_src, lane_src, exc_ptr, exc_len, exc_start, exc_end, inv, len, out_dst, scratch);
            case 4: return decode_block_fused_neon<Format::E5M2, 4>(payload_src, lane_src, exc_ptr, exc_len, exc_start, exc_end, inv, len, out_dst, scratch);
            default: break;
        }
    }
    return false;
}

#else

inline size_t encode_block_fused(Format fmt, uint8_t nbits, const uint8_t* src, size_t len,
                                 const uint8_t lut[32], uint8_t* payload_dst, uint8_t* lane_dst,
                                 uint8_t* exc_dst) {
    detail::WorkerScratch& scratch = detail::tls_worker_scratch();
    if (scratch.exp_buf.size() < len) scratch.exp_buf.resize(len);
    if (scratch.block_buf.size() < len) scratch.block_buf.resize(len);
    if (fmt == Format::E4M3FN) {
        detail::split_e4m3_range(src, len, scratch.exp_buf.data(), payload_dst);
    } else {
        detail::split_e5m2_range(src, len, scratch.exp_buf.data(), payload_dst);
    }
    size_t exc_cnt = 0;
    for (size_t i = 0; i < len; ++i) {
        const uint8_t c = lut[scratch.exp_buf[i]];
        scratch.block_buf[i] = c;
        if (c == 0) exc_dst[exc_cnt++] = scratch.exp_buf[i];
    }
    detail::lane_pack_range(scratch.block_buf.data(), len, nbits, lane_dst);
    return exc_cnt;
}

inline bool decode_block_fused(Format fmt, uint8_t nbits, const uint8_t* payload_src,
                               const uint8_t* lane_src, const uint8_t* exc_ptr, size_t exc_len,
                               uint32_t exc_start, uint32_t exc_end, const uint8_t inv[16],
                               size_t len, uint8_t* out_dst, detail::WorkerScratch& scratch) {
    if (scratch.block_buf.size() < len) scratch.block_buf.resize(len);
    if (scratch.exp_buf.size() < len) scratch.exp_buf.resize(len);
    uint8_t* codes = scratch.block_buf.data();
    uint8_t* syms = scratch.exp_buf.data();
    detail::lane_unpack_range(lane_src, len, nbits, codes);
    uint32_t exc_cur = exc_start;
    const uint8_t exp_bits = (fmt == Format::E4M3FN) ? 4u : 5u;
    for (size_t i = 0; i < len; ++i) {
        const uint8_t c = codes[i];
        if (c == 0) {
            if (exc_cur >= exc_end) return false;
            syms[i] = detail::read_packed_bit_value(exc_ptr, exc_len, exc_cur++, exp_bits);
        } else {
            syms[i] = inv[c];
        }
    }
    if (exc_cur != exc_end) return false;
    if (fmt == Format::E4M3FN) {
        detail::join_e4m3_range(syms, payload_src, len, out_dst);
    } else {
        detail::join_e5m2_range(syms, payload_src, len, out_dst);
    }
    return true;
}

#endif

void compute_exponent_histogram_parallel(const uint8_t* data, size_t n, Format fmt,
                                         size_t num_threads, uint32_t hist[32]) {
    if (num_threads <= 1 || n < kParallelMinInputBytes) {
        compute_exponent_histogram(data, n, fmt, hist);
        return;
    }
    detail::WorkerPool& pool = detail::get_worker_pool();
    const size_t workers = std::min(num_threads, pool.max_workers());
    if (workers <= 1) {
        compute_exponent_histogram(data, n, fmt, hist);
        return;
    }
    struct alignas(64) LocalHist {
        uint32_t bins[32];
    };
    LocalHist stack_locals[16];
    std::vector<LocalHist> heap_locals;
    LocalHist* locals = stack_locals;
    if (workers > 16) {
        heap_locals.resize(workers);
        locals = heap_locals.data();
    }
    pool.run(workers, [&](size_t tid, detail::WorkerScratch& /*scratch*/) {
        const size_t i0 = (n * tid) / workers;
        const size_t i1 = (n * (tid + 1)) / workers;
        compute_exponent_histogram(data + i0, i1 - i0, fmt, locals[tid].bins);
    });
    std::memset(hist, 0, sizeof(uint32_t) * 32);
    const size_t nbins = (fmt == Format::E4M3FN) ? 16u : 32u;
    for (size_t t = 0; t < workers; ++t) {
        for (size_t b = 0; b < nbins; ++b) {
            hist[b] += locals[t].bins[b];
        }
    }
}

void encode_impl(const uint8_t* data, size_t n, Format fmt, std::vector<uint8_t>& out,
                 size_t num_threads, const EncodeOptions& opts, const Prior* prior) {
    const uint16_t bs = normalize_block_shift(opts.block_shift);
    if (n == 0 || !data || n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        write_raw_fallback(data, n, fmt, bs, out);
        return;
    }

    size_t resolved_threads = num_threads;
    if (resolved_threads == 0) {
        resolved_threads = std::max<size_t>(1, std::thread::hardware_concurrency());
    }

    const FormatSpec spec = get_spec(fmt);
    Prior active_prior;
    bool known_total_size = false;
    size_t est_total = std::numeric_limits<size_t>::max();
    if (prior && prior->valid && prior->format == fmt &&
        prior->nbits >= 1 && prior->nbits <= spec.max_nbits &&
        !(prior->zero_aware && prior->nbits < 2)) {
        active_prior = *prior;
    } else {
        uint32_t hist[32];
        compute_exponent_histogram_parallel(data, n, fmt, resolved_threads, hist);
        active_prior = fit_prior_from_hist(hist, n, fmt, opts.selector, opts.fixed_nbits, bs,
                                           opts.codebook_version, &est_total);
        if (opts.fallback_on_expansion && est_total >= kHeaderSize + n) {
            write_raw_fallback(data, n, fmt, bs, out);
            return;
        }
        known_total_size = true;
    }

    if (!active_prior.valid) {
        write_raw_fallback(data, n, fmt, bs, out);
        return;
    }

    uint8_t lut[32];
    build_lut(spec.num_bins, active_prior.nbits, active_prior.base_exp, active_prior.zero_aware, lut);

    const size_t block_size = size_t{1} << bs;
    const uint32_t num_blocks = static_cast<uint32_t>((n + block_size - 1u) / block_size);
    const size_t payload_len = detail::fp8_payload_bytes(n, spec.payload_bits);
    const size_t num_lanes = (n + 7u) / 8u;
    const size_t lane_len = num_lanes * static_cast<size_t>(active_prior.nbits);
    const size_t bb_len = static_cast<size_t>(num_blocks) * 4u;
    const size_t fixed_prefix_len = kHeaderSize + payload_len + lane_len + bb_len;

    if (opts.fallback_on_expansion && fixed_prefix_len >= kHeaderSize + n) {
        write_raw_fallback(data, n, fmt, bs, out);
        return;
    }

    // Reserve/size final output buffer once so payload and lane write directly into out (zero-copy)
    // and avoid shrink-then-grow zero-fill in reuse mode.
    if (known_total_size) {
        out.resize(est_total);
    } else {
        const size_t max_reserve = opts.fallback_on_expansion
                                       ? (kHeaderSize + n)
                                       : (fixed_prefix_len + (n * static_cast<size_t>(spec.exp_bits) + 7u) / 8u);
        if (out.capacity() < max_reserve) out.reserve(max_reserve);
        if (out.size() < fixed_prefix_len) out.resize(fixed_prefix_len);
    }

    uint8_t* payload_out = out.data() + kHeaderSize;
    uint8_t* lane_out = payload_out + payload_len;

    size_t workers = std::min<size_t>(resolved_threads, num_blocks);
    if (n < kParallelMinInputBytes) workers = 1;  // small tensor: serial encode
    uint32_t stack_counts[2048];
    std::vector<uint32_t> heap_counts;
    uint32_t* block_exc_counts = stack_counts;
    if (num_blocks > 2048) {
        heap_counts.resize(num_blocks);
        block_exc_counts = heap_counts.data();
    }

    if (workers <= 1) {
        detail::WorkerScratch& scratch = detail::tls_worker_scratch();
        if (scratch.exc_buf.size() < n + 32u) scratch.exc_buf.resize(n + 32u);
        uint8_t* exc_base = scratch.exc_buf.data();
        size_t total_exc = 0;

        for (uint32_t b = 0; b < num_blocks; ++b) {
            const size_t start = static_cast<size_t>(b) * block_size;
            const size_t len = std::min<size_t>(block_size, n - start);
            const size_t payload_off = (start * static_cast<size_t>(spec.payload_bits)) / 8u;
            const size_t lane_off = (start >> 3) * static_cast<size_t>(active_prior.nbits);
            const size_t cnt = encode_block_fused(
                fmt, active_prior.nbits, data + start, len, lut,
                payload_out + payload_off, lane_out + lane_off, exc_base + total_exc);
            total_exc += cnt;
            block_exc_counts[b] = static_cast<uint32_t>(cnt);
        }

        const size_t exc_len = (total_exc * static_cast<size_t>(spec.exp_bits) + 7u) / 8u;
        const size_t total_size = fixed_prefix_len + exc_len;
        if (opts.fallback_on_expansion && total_size >= kHeaderSize + n) {
            write_raw_fallback(data, n, fmt, bs, out);
            return;
        }
        if (out.size() != total_size) out.resize(total_size);

        const uint8_t flags = active_prior.zero_aware ? kFlagZeroAware : 0u;
        write_header(out.data(), fmt, kModeExp, active_prior.nbits, flags, active_prior.base_exp, bs,
                     static_cast<uint32_t>(n), static_cast<uint32_t>(total_exc));
        uint8_t* bb_out = out.data() + kHeaderSize + payload_len + lane_len;
        uint32_t cum = 0;
        for (uint32_t b = 0; b < num_blocks; ++b) {
            cum += block_exc_counts[b];
            write_u32_le(bb_out + static_cast<size_t>(b) * 4u, cum);
        }
        if (exc_len > 0) {
            detail::pack_bits_msb(exc_base, total_exc, spec.exp_bits, out.data() + fixed_prefix_len);
        }
        return;
    }

    detail::WorkerPool& pool = detail::get_worker_pool();
    workers = std::min(workers, pool.max_workers());

    // Hold the pool lease from wave 1 until exception packing and seam stitching
    // finish, so pointers into pool WorkerScratch::exc_buf cannot be invalidated
    // by another host thread using the shared pool.
    auto lease = pool.acquire();

    uint8_t* stack_w_ptrs[16] = {};
    size_t stack_w_cnts[16] = {};
    size_t stack_w_gs[17] = {};
    std::vector<uint8_t*> heap_w_ptrs;
    std::vector<size_t> heap_w_cnts;
    std::vector<size_t> heap_w_gs;
    uint8_t** worker_exc_ptrs = stack_w_ptrs;
    size_t* worker_exc_counts = stack_w_cnts;
    size_t* worker_global_start = stack_w_gs;
    if (workers > 16) {
        heap_w_ptrs.assign(workers, nullptr);
        heap_w_cnts.assign(workers, 0);
        heap_w_gs.assign(workers + 1, 0);
        worker_exc_ptrs = heap_w_ptrs.data();
        worker_exc_counts = heap_w_cnts.data();
        worker_global_start = heap_w_gs.data();
    }

    pool.run_unlocked(lease, workers, [&](size_t tid, detail::WorkerScratch& scratch) {
        const uint32_t b0 = static_cast<uint32_t>((static_cast<size_t>(num_blocks) * tid) / workers);
        const uint32_t b1 = static_cast<uint32_t>((static_cast<size_t>(num_blocks) * (tid + 1)) / workers);
        if (b0 >= b1) return;
        const size_t slice_start = static_cast<size_t>(b0) * block_size;
        const size_t slice_end = std::min<size_t>(static_cast<size_t>(b1) * block_size, n);
        const size_t slice_elems = slice_end - slice_start;
        if (scratch.exc_buf.size() < slice_elems + 32u) {
            scratch.exc_buf.resize(slice_elems + 32u);
        }
        uint8_t* w_exc = scratch.exc_buf.data();
        size_t w_cnt = 0;
        for (uint32_t b = b0; b < b1; ++b) {
            const size_t start = static_cast<size_t>(b) * block_size;
            const size_t len = std::min<size_t>(block_size, n - start);
            const size_t payload_off = (start * static_cast<size_t>(spec.payload_bits)) / 8u;
            const size_t lane_off = (start >> 3) * static_cast<size_t>(active_prior.nbits);
            const size_t cnt = encode_block_fused(
                fmt, active_prior.nbits, data + start, len, lut,
                payload_out + payload_off, lane_out + lane_off, w_exc + w_cnt);
            w_cnt += cnt;
            block_exc_counts[b] = static_cast<uint32_t>(cnt);
        }
        worker_exc_ptrs[tid] = w_exc;
        worker_exc_counts[tid] = w_cnt;
    });

    worker_global_start[0] = 0;
    for (size_t t = 0; t < workers; ++t) {
        worker_global_start[t + 1] = worker_global_start[t] + worker_exc_counts[t];
    }
    const size_t total_exc = worker_global_start[workers];
    const size_t exc_len = (total_exc * static_cast<size_t>(spec.exp_bits) + 7u) / 8u;
    const size_t total_size = fixed_prefix_len + exc_len;

    if (opts.fallback_on_expansion && total_size >= kHeaderSize + n) {
        write_raw_fallback(data, n, fmt, bs, out);
        return;
    }
    if (out.size() != total_size) out.resize(total_size);

    const uint8_t flags = active_prior.zero_aware ? kFlagZeroAware : 0u;
    write_header(out.data(), fmt, kModeExp, active_prior.nbits, flags, active_prior.base_exp, bs,
                 static_cast<uint32_t>(n), static_cast<uint32_t>(total_exc));
    uint8_t* bb_out = out.data() + kHeaderSize + payload_len + lane_len;
    uint32_t cum = 0;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        cum += block_exc_counts[b];
        write_u32_le(bb_out + static_cast<size_t>(b) * 4u, cum);
    }

    if (exc_len == 0) return;

    uint8_t* exc_out = out.data() + fixed_prefix_len;
    const size_t G = (spec.exp_bits == 4) ? 2u : 8u;
    const size_t group_bytes = (spec.exp_bits == 4) ? 1u : 5u;

    // Only dispatch a second parallel wave when exception packing is large enough to amortize sync.
    if (total_exc >= 524288u) {
        pool.run_unlocked(lease, workers, [&](size_t tid, detail::WorkerScratch& /*scratch*/) {
            const size_t gs = worker_global_start[tid];
            const size_t ge = worker_global_start[tid + 1];
            const size_t as = ((gs + G - 1u) / G) * G;
            const size_t ae = (ge / G) * G;
            if (as < ae) {
                detail::pack_bits_msb(
                    worker_exc_ptrs[tid] + (as - gs),
                    ae - as,
                    spec.exp_bits,
                    exc_out + (as / G) * group_bytes);
            }
        });
    } else {
        for (size_t tid = 0; tid < workers; ++tid) {
            const size_t gs = worker_global_start[tid];
            const size_t ge = worker_global_start[tid + 1];
            const size_t as = ((gs + G - 1u) / G) * G;
            const size_t ae = (ge / G) * G;
            if (as < ae) {
                detail::pack_bits_msb(
                    worker_exc_ptrs[tid] + (as - gs),
                    ae - as,
                    spec.exp_bits,
                    exc_out + (as / G) * group_bytes);
            }
        }
    }

    auto read_global_exc = [&](size_t gidx) -> uint8_t {
        size_t t = 0;
        while (t + 1 < workers && gidx >= worker_global_start[t + 1]) ++t;
        return worker_exc_ptrs[t][gidx - worker_global_start[t]];
    };

    size_t last_seam_group = std::numeric_limits<size_t>::max();
    auto pack_seam_group = [&](size_t grp) {
        if (grp == last_seam_group) return;
        last_seam_group = grp;
        const size_t base_idx = grp * G;
        if (base_idx >= total_exc) return;
        const size_t cnt = std::min<size_t>(G, total_exc - base_idx);
        uint8_t tmp[8];
        for (size_t k = 0; k < cnt; ++k) tmp[k] = read_global_exc(base_idx + k);
        detail::pack_bits_msb(tmp, cnt, spec.exp_bits, exc_out + grp * group_bytes);
    };

    for (size_t t = 0; t < workers; ++t) {
        if ((worker_global_start[t] % G) != 0) {
            pack_seam_group(worker_global_start[t] / G);
        }
    }
    if ((total_exc % G) != 0) {
        pack_seam_group(total_exc / G);
    }
}

bool decode_impl(const uint8_t* in, size_t in_size, std::vector<uint8_t>& out,
                 size_t num_threads, Header* out_header) {
    if (!in || in_size < kHeaderSize) return false;
    if (std::memcmp(in, kMagic, 4) != 0) return false;

    Header hdr;
    hdr.version = in[4];
    const uint8_t fmt_id = in[5];
    if (fmt_id == 1) hdr.format = Format::E4M3FN;
    else if (fmt_id == 2) hdr.format = Format::E5M2;
    else return false;
    hdr.mode = in[6];
    hdr.nbits = in[7];
    hdr.flags = in[8];
    hdr.base_exp = in[9];
    hdr.block_shift = read_u16_le(in + 10);
    hdr.num_elements = read_u32_le(in + 12);
    hdr.num_exceptions = read_u32_le(in + 16);

    if (hdr.version != kWireVersion) return false;
    if (out_header) *out_header = hdr;

    const size_t n = hdr.num_elements;
    if (hdr.mode == kModeRaw || hdr.nbits == 0) {
        if (in_size != kHeaderSize + n) return false;
        out.resize(n);
        if (n > 0) std::memcpy(out.data(), in + kHeaderSize, n);
        return true;
    }

    if (hdr.mode != kModeExp && hdr.mode != kModeByte) return false;
    if (hdr.nbits < 1 || hdr.nbits > 4) return false;
    if (hdr.block_shift < 3 || hdr.block_shift > 20) return false;

    const FormatSpec spec = get_spec(hdr.format);
    if (hdr.mode == kModeExp && hdr.nbits > spec.max_nbits) return false;
    const bool zero_aware = (hdr.flags & kFlagZeroAware) != 0;
    const uint8_t symbol_bits = (hdr.mode == kModeExp) ? spec.exp_bits : 8u;
    const uint8_t payload_bits = (hdr.mode == kModeExp) ? spec.payload_bits : 0u;

    const size_t payload_len = detail::fp8_payload_bytes(n, payload_bits);
    const size_t num_lanes = (n + 7u) / 8u;
    const size_t lane_len = num_lanes * static_cast<size_t>(hdr.nbits);
    const size_t block_size = size_t{1} << hdr.block_shift;
    const uint32_t num_blocks = static_cast<uint32_t>((n + block_size - 1u) / block_size);
    const size_t bb_len = static_cast<size_t>(num_blocks) * 4u;
    const size_t exc_len = (static_cast<size_t>(hdr.num_exceptions) * static_cast<size_t>(symbol_bits) + 7u) / 8u;

    if (in_size < kHeaderSize + payload_len + lane_len + bb_len + exc_len) return false;

    const uint8_t* payload_ptr = in + kHeaderSize;
    const uint8_t* lane_ptr = payload_ptr + payload_len;
    const uint8_t* bb_ptr = lane_ptr + lane_len;
    const uint8_t* exc_ptr = bb_ptr + bb_len;

    uint32_t stack_bb[2048];
    std::vector<uint32_t> heap_bb;
    uint32_t* block_base = stack_bb;
    if (num_blocks > 2048) {
        heap_bb.resize(num_blocks);
        block_base = heap_bb.data();
    }
    uint32_t prev_bb = 0;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const uint32_t cur = read_u32_le(bb_ptr + static_cast<size_t>(b) * 4u);
        if (cur < prev_bb || cur > hdr.num_exceptions) return false;
        block_base[b] = cur;
        prev_bb = cur;
    }
    if (num_blocks > 0 && block_base[num_blocks - 1] != hdr.num_exceptions) return false;

    uint8_t inv[16];
    build_inv_lut(hdr.nbits, hdr.base_exp, zero_aware, inv);

    out.resize(n);
    if (n == 0) return true;

    size_t workers = num_threads;
    if (workers == 0) workers = std::max<size_t>(1, std::thread::hardware_concurrency());
    workers = std::min<size_t>(workers, num_blocks);
    if (n < kParallelMinInputBytes) workers = 1;  // small tensor: serial decode

    std::atomic<bool> failed{false};

    auto decode_one_block = [&](uint32_t b, detail::WorkerScratch& scratch) -> bool {
        const size_t start = static_cast<size_t>(b) * block_size;
        const size_t len = std::min<size_t>(block_size, n - start);
        const size_t lane_off = (start >> 3) * static_cast<size_t>(hdr.nbits);
        const uint32_t exc_start = (b == 0) ? 0u : block_base[b - 1];
        const uint32_t exc_end = block_base[b];

        if (hdr.mode == kModeExp) {
            const size_t payload_off = (start * static_cast<size_t>(spec.payload_bits)) / 8u;
            return decode_block_fused(hdr.format, hdr.nbits, payload_ptr + payload_off,
                                      lane_ptr + lane_off, exc_ptr, exc_len, exc_start, exc_end,
                                      inv, len, out.data() + start, scratch);
        }

        if (scratch.block_buf.size() < len) scratch.block_buf.resize(len);
        uint8_t* codes = scratch.block_buf.data();
        uint8_t* syms = out.data() + start;
        detail::lane_unpack_range(lane_ptr + lane_off, len, hdr.nbits, codes);
        uint32_t exc_cur = exc_start;
        for (size_t i = 0; i < len; ++i) {
            const uint8_t c = codes[i];
            if (c == 0) {
                if (exc_cur >= exc_end) return false;
                syms[i] = exc_ptr[exc_cur++];
            } else {
                syms[i] = inv[c];
            }
        }
        return exc_cur == exc_end;
    };

    if (workers <= 1) {
        detail::WorkerScratch& local_scratch = detail::tls_worker_scratch();
        for (uint32_t b = 0; b < num_blocks; ++b) {
            if (!decode_one_block(b, local_scratch)) return false;
        }
        return true;
    }

    detail::WorkerPool& pool = detail::get_worker_pool();
    workers = std::min(workers, pool.max_workers());
    pool.run(workers, [&](size_t tid, detail::WorkerScratch& scratch) {
        const uint32_t b0 = static_cast<uint32_t>((static_cast<size_t>(num_blocks) * tid) / workers);
        const uint32_t b1 = static_cast<uint32_t>((static_cast<size_t>(num_blocks) * (tid + 1)) / workers);
        for (uint32_t b = b0; b < b1; ++b) {
            if (failed.load(std::memory_order_relaxed)) break;
            if (!decode_one_block(b, scratch)) {
                failed.store(true, std::memory_order_relaxed);
                break;
            }
        }
    });
    return !failed.load(std::memory_order_relaxed);
}

}  // namespace

const char* simd_backend_name() { return detail::fp8_simd_backend_name(); }
const char* e5m2_pack3_backend_name() { return detail::fp8_e5m2_pack3_backend_name(); }

void compute_exponent_histogram(const uint8_t* data, size_t n, Format fmt, uint32_t hist[32]) {
    std::memset(hist, 0, sizeof(uint32_t) * 32);
    if (!data || n == 0) return;
    if (fmt == Format::E4M3FN) {
        if (n >= 4096) {
            // 2-byte pair histogram (256 bins x 8 ways = 8 KiB, L1d resident):
            // halves L1 RMW traffic via 64-bit SWAR pair extraction and eliminates
            // back-to-back store-forwarding stalls on skewed distributions.
            uint32_t h0[256] = {0}, h1[256] = {0}, h2[256] = {0}, h3[256] = {0};
            uint32_t h4[256] = {0}, h5[256] = {0}, h6[256] = {0}, h7[256] = {0};
            size_t i = 0;
            for (; i + 16 <= n; i += 16) {
                uint64_t w0, w1;
                std::memcpy(&w0, data + i, 8);
                std::memcpy(&w1, data + i + 8, 8);
                const uint64_t e0 = (w0 >> 3) & 0x0F0F0F0F0F0F0F0FULL;
                const uint64_t p0 = e0 | (e0 >> 4);
                const uint64_t e1 = (w1 >> 3) & 0x0F0F0F0F0F0F0F0FULL;
                const uint64_t p1 = e1 | (e1 >> 4);
                ++h0[p0 & 0xFFu];
                ++h1[(p0 >> 16) & 0xFFu];
                ++h2[(p0 >> 32) & 0xFFu];
                ++h3[(p0 >> 48) & 0xFFu];
                ++h4[p1 & 0xFFu];
                ++h5[(p1 >> 16) & 0xFFu];
                ++h6[(p1 >> 32) & 0xFFu];
                ++h7[(p1 >> 48) & 0xFFu];
            }
            for (; i < n; ++i) ++hist[(data[i] >> 3) & 0x0Fu];
            for (size_t k = 0; k < 256; ++k) {
                const uint32_t c = h0[k] + h1[k] + h2[k] + h3[k] +
                                   h4[k] + h5[k] + h6[k] + h7[k];
                hist[k & 0x0Fu] += c;
                hist[k >> 4] += c;
            }
            return;
        }
        uint32_t h0[16] = {0}, h1[16] = {0}, h2[16] = {0}, h3[16] = {0};
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t w;
            std::memcpy(&w, data + i, 8);
            ++h0[(w >> 3) & 0x0Fu];
            ++h1[(w >> 11) & 0x0Fu];
            ++h2[(w >> 19) & 0x0Fu];
            ++h3[(w >> 27) & 0x0Fu];
            ++h0[(w >> 35) & 0x0Fu];
            ++h1[(w >> 43) & 0x0Fu];
            ++h2[(w >> 51) & 0x0Fu];
            ++h3[(w >> 59) & 0x0Fu];
        }
        for (; i < n; ++i) ++h0[(data[i] >> 3) & 0x0Fu];
        for (size_t k = 0; k < 16; ++k) hist[k] = h0[k] + h1[k] + h2[k] + h3[k];
    } else {
        if (n >= 8192) {
            // 2-byte pair histogram (1024 bins x 4 ways = 16 KiB, L1d resident)
            uint32_t h0[1024] = {0}, h1[1024] = {0}, h2[1024] = {0}, h3[1024] = {0};
            size_t i = 0;
            for (; i + 16 <= n; i += 16) {
                uint64_t w0, w1;
                std::memcpy(&w0, data + i, 8);
                std::memcpy(&w1, data + i + 8, 8);
                const uint64_t e0 = (w0 >> 2) & 0x1F1F1F1F1F1F1F1FULL;
                const uint64_t p0 = (e0 & 0x001F001F001F001FULL) | ((e0 >> 3) & 0x03E003E003E003E0ULL);
                const uint64_t e1 = (w1 >> 2) & 0x1F1F1F1F1F1F1F1FULL;
                const uint64_t p1 = (e1 & 0x001F001F001F001FULL) | ((e1 >> 3) & 0x03E003E003E003E0ULL);
                ++h0[p0 & 0x3FFu];
                ++h1[(p0 >> 16) & 0x3FFu];
                ++h2[(p0 >> 32) & 0x3FFu];
                ++h3[(p0 >> 48) & 0x3FFu];
                ++h0[p1 & 0x3FFu];
                ++h1[(p1 >> 16) & 0x3FFu];
                ++h2[(p1 >> 32) & 0x3FFu];
                ++h3[(p1 >> 48) & 0x3FFu];
            }
            for (; i < n; ++i) ++hist[(data[i] >> 2) & 0x1Fu];
            for (size_t k = 0; k < 1024; ++k) {
                const uint32_t c = h0[k] + h1[k] + h2[k] + h3[k];
                hist[k & 0x1Fu] += c;
                hist[k >> 5] += c;
            }
            return;
        }
        uint32_t h0[32] = {0}, h1[32] = {0}, h2[32] = {0}, h3[32] = {0};
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t w;
            std::memcpy(&w, data + i, 8);
            ++h0[(w >> 2) & 0x1Fu];
            ++h1[(w >> 10) & 0x1Fu];
            ++h2[(w >> 18) & 0x1Fu];
            ++h3[(w >> 26) & 0x1Fu];
            ++h0[(w >> 34) & 0x1Fu];
            ++h1[(w >> 42) & 0x1Fu];
            ++h2[(w >> 50) & 0x1Fu];
            ++h3[(w >> 58) & 0x1Fu];
        }
        for (; i < n; ++i) ++h0[(data[i] >> 2) & 0x1Fu];
        for (size_t k = 0; k < 32; ++k) hist[k] = h0[k] + h1[k] + h2[k] + h3[k];
    }
}

Prior fit_prior(const uint8_t* data, size_t n, Format fmt, Selector selector,
                uint8_t fixed_nbits, uint16_t block_shift, uint8_t codebook_version) {
    uint32_t hist[32];
    compute_exponent_histogram(data, n, fmt, hist);
    return fit_prior_from_hist(hist, n, fmt, selector, fixed_nbits, block_shift, codebook_version);
}

void encode(const uint8_t* data, size_t n, Format fmt, std::vector<uint8_t>& out,
            const EncodeOptions& opts, const Prior* prior) {
    encode_impl(data, n, fmt, out, 1, opts, prior);
}

void encode_parallel(const uint8_t* data, size_t n, Format fmt, std::vector<uint8_t>& out,
                     size_t num_threads, const EncodeOptions& opts, const Prior* prior) {
    encode_impl(data, n, fmt, out, num_threads, opts, prior);
}

bool decode(const uint8_t* in, size_t in_size, std::vector<uint8_t>& out, Header* out_header) {
    return decode_impl(in, in_size, out, 1, out_header);
}

bool decode_parallel(const uint8_t* in, size_t in_size, std::vector<uint8_t>& out,
                     size_t num_threads, Header* out_header) {
    return decode_impl(in, in_size, out, num_threads, out_header);
}

}  // namespace adacode_fp8
}  // namespace act_codec
