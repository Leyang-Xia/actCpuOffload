#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(ACT_CODEC_FORCE_SCALAR)
#define ACT_CODEC_FP8_USE_NEON 0
#elif defined(__aarch64__) || defined(_M_ARM64)
#define ACT_CODEC_FP8_USE_NEON 1
#include <arm_neon.h>
#else
#define ACT_CODEC_FP8_USE_NEON 0
#endif

namespace act_codec {
namespace detail {

inline const char* fp8_simd_backend_name() {
#if ACT_CODEC_FP8_USE_NEON
    return "ARM64-NEON";
#else
    return "Scalar";
#endif
}

inline const char* fp8_e5m2_pack3_backend_name() {
#if ACT_CODEC_FP8_USE_NEON
    return "ARM64-NEON (vqtbl2q_u8/vqtbl1q_u8)";
#else
    return "Scalar-SWAR";
#endif
}

inline size_t fp8_payload_bytes(size_t n, uint8_t payload_bits) {
    return (n * static_cast<size_t>(payload_bits) + 7u) / 8u;
}

// E4M3FN: 1 sign (bit 7) + 4 exp (bits 6..3) + 3 mantissa (bits 2..0)
//   exp     = (b >> 3) & 0x0F
//   payload = ((b >> 4) & 0x08) | (b & 0x07)   (4-bit nibble, big-endian pairs)
// src, exp_out and payload_packed_out must not overlap.
#if defined(_MSC_VER)
#define ACT_CODEC_FP8_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define ACT_CODEC_FP8_RESTRICT __restrict__
#else
#define ACT_CODEC_FP8_RESTRICT
#endif

#if ACT_CODEC_FP8_USE_NEON
// exp = (v >> 3) & 0x0F
inline uint8x16_t e4m3_exp_neon(uint8x16_t v) {
    return vandq_u8(vshrq_n_u8(v, 3), vdupq_n_u8(0x0Fu));
}
// payload nibble = ((v >> 4) & 0x08) | (v & 0x07)
inline uint8x16_t e4m3_pay_neon(uint8x16_t v) {
    return vbslq_u8(vdupq_n_u8(0x08u), vshrq_n_u8(v, 4), vandq_u8(v, vdupq_n_u8(0x07u)));
}
// 32 payload nibbles -> 16 bytes: high nibble from the even element, low from the odd.
inline uint8x16_t e4m3_pack32_neon(uint8x16_t p0, uint8x16_t p1) {
    return vsliq_n_u8(vuzp2q_u8(p0, p1), vuzp1q_u8(p0, p1), 4);
}
#endif

inline void split_e4m3_range(const uint8_t* ACT_CODEC_FP8_RESTRICT src, size_t n,
                             uint8_t* ACT_CODEC_FP8_RESTRICT exp_out,
                             uint8_t* ACT_CODEC_FP8_RESTRICT payload_packed_out) {
    size_t i = 0;
#if ACT_CODEC_FP8_USE_NEON
    const size_t n64 = n & ~static_cast<size_t>(63u);
    if (n64 != 0) {
        const uint8_t* ACT_CODEC_FP8_RESTRICT q = src;
        uint8_t* ACT_CODEC_FP8_RESTRICT e = exp_out;
        uint8_t* ACT_CODEC_FP8_RESTRICT p = payload_packed_out;
        const uint8_t* const end = src + n64;
        for (; q < end; q += 64, e += 64, p += 32) {
            const uint8x16_t v0 = vld1q_u8(q);
            const uint8x16_t v1 = vld1q_u8(q + 16);
            const uint8x16_t v2 = vld1q_u8(q + 32);
            const uint8x16_t v3 = vld1q_u8(q + 48);
            vst1q_u8(e, e4m3_exp_neon(v0));
            vst1q_u8(e + 16, e4m3_exp_neon(v1));
            vst1q_u8(e + 32, e4m3_exp_neon(v2));
            vst1q_u8(e + 48, e4m3_exp_neon(v3));
            vst1q_u8(p, e4m3_pack32_neon(e4m3_pay_neon(v0), e4m3_pay_neon(v1)));
            vst1q_u8(p + 16, e4m3_pack32_neon(e4m3_pay_neon(v2), e4m3_pay_neon(v3)));
        }
        i = n64;
    }
    // Tail: keep vector paths for 32B/16B remainders (AdaCode NEON calls with < 32 B).
    if (i + 32 <= n) {
        const uint8x16_t v0 = vld1q_u8(src + i);
        const uint8x16_t v1 = vld1q_u8(src + i + 16);
        vst1q_u8(exp_out + i, e4m3_exp_neon(v0));
        vst1q_u8(exp_out + i + 16, e4m3_exp_neon(v1));
        vst1q_u8(payload_packed_out + (i >> 1), e4m3_pack32_neon(e4m3_pay_neon(v0), e4m3_pay_neon(v1)));
        i += 32;
    }
    if (i + 16 <= n) {
        const uint8x16_t v = vld1q_u8(src + i);
        vst1q_u8(exp_out + i, e4m3_exp_neon(v));
        const uint8x16_t p = e4m3_pay_neon(v);
        vst1_u8(payload_packed_out + (i >> 1), vget_low_u8(e4m3_pack32_neon(p, p)));
        i += 16;
    }
#endif
    for (; i + 2 <= n; i += 2) {
        const uint8_t b0 = src[i];
        const uint8_t b1 = src[i + 1];
        exp_out[i] = static_cast<uint8_t>((b0 >> 3) & 0x0Fu);
        exp_out[i + 1] = static_cast<uint8_t>((b1 >> 3) & 0x0Fu);
        const uint8_t p0 = static_cast<uint8_t>(((b0 >> 4) & 0x08u) | (b0 & 0x07u));
        const uint8_t p1 = static_cast<uint8_t>(((b1 >> 4) & 0x08u) | (b1 & 0x07u));
        payload_packed_out[i >> 1] = static_cast<uint8_t>((p0 << 4) | p1);
    }
    if (i < n) {
        const uint8_t b0 = src[i];
        exp_out[i] = static_cast<uint8_t>((b0 >> 3) & 0x0Fu);
        const uint8_t p0 = static_cast<uint8_t>(((b0 >> 4) & 0x08u) | (b0 & 0x07u));
        payload_packed_out[i >> 1] = static_cast<uint8_t>(p0 << 4);
    }
}

#undef ACT_CODEC_FP8_RESTRICT

inline void extract_e4m3_payload_range(const uint8_t* src, size_t n, uint8_t* payload_packed_out) {
    size_t i = 0;
#if ACT_CODEC_FP8_USE_NEON
    const uint8x16_t mask08 = vdupq_n_u8(0x08u);
    const uint8x16_t mask07 = vdupq_n_u8(0x07u);
    for (; i + 16 <= n; i += 16) {
        const uint8x16_t v = vld1q_u8(src + i);
        const uint8x16_t p = vorrq_u8(vandq_u8(vshrq_n_u8(v, 4), mask08), vandq_u8(v, mask07));
        const uint8x16_t even = vuzp1q_u8(p, p);
        const uint8x16_t odd = vuzp2q_u8(p, p);
        const uint8x8_t packed = vorr_u8(vshl_n_u8(vget_low_u8(even), 4), vget_low_u8(odd));
        vst1_u8(payload_packed_out + (i >> 1), packed);
    }
#endif
    for (; i + 2 <= n; i += 2) {
        const uint8_t b0 = src[i];
        const uint8_t b1 = src[i + 1];
        const uint8_t p0 = static_cast<uint8_t>(((b0 >> 4) & 0x08u) | (b0 & 0x07u));
        const uint8_t p1 = static_cast<uint8_t>(((b1 >> 4) & 0x08u) | (b1 & 0x07u));
        payload_packed_out[i >> 1] = static_cast<uint8_t>((p0 << 4) | p1);
    }
    if (i < n) {
        const uint8_t b0 = src[i];
        const uint8_t p0 = static_cast<uint8_t>(((b0 >> 4) & 0x08u) | (b0 & 0x07u));
        payload_packed_out[i >> 1] = static_cast<uint8_t>(p0 << 4);
    }
}

inline void join_e4m3_range(const uint8_t* exp_in, const uint8_t* payload_packed_in, size_t n, uint8_t* dst) {
    size_t i = 0;
#if ACT_CODEC_FP8_USE_NEON
    const uint8x8_t mask0f_8 = vdup_n_u8(0x0Fu);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t mask08 = vdupq_n_u8(0x08u);
    const uint8x16_t mask07 = vdupq_n_u8(0x07u);
    for (; i + 16 <= n; i += 16) {
        const uint8x8_t pk = vld1_u8(payload_packed_in + (i >> 1));
        const uint8x8_t hi = vshr_n_u8(pk, 4);
        const uint8x8_t lo = vand_u8(pk, mask0f_8);
        const uint8x16_t p = vzip1q_u8(vcombine_u8(hi, hi), vcombine_u8(lo, lo));
        const uint8x16_t sign = vshlq_n_u8(vandq_u8(p, mask08), 4);
        const uint8x16_t mant = vandq_u8(p, mask07);
        const uint8x16_t exp = vshlq_n_u8(vandq_u8(vld1q_u8(exp_in + i), mask0f), 3);
        vst1q_u8(dst + i, vorrq_u8(vorrq_u8(sign, exp), mant));
    }
#endif
    for (; i + 2 <= n; i += 2) {
        const uint8_t pk = payload_packed_in[i >> 1];
        const uint8_t p0 = static_cast<uint8_t>((pk >> 4) & 0x0Fu);
        const uint8_t p1 = static_cast<uint8_t>(pk & 0x0Fu);
        dst[i] = static_cast<uint8_t>(((p0 & 0x08u) << 4) | ((exp_in[i] & 0x0Fu) << 3) | (p0 & 0x07u));
        dst[i + 1] = static_cast<uint8_t>(((p1 & 0x08u) << 4) | ((exp_in[i + 1] & 0x0Fu) << 3) | (p1 & 0x07u));
    }
    if (i < n) {
        const uint8_t p0 = static_cast<uint8_t>((payload_packed_in[i >> 1] >> 4) & 0x0Fu);
        dst[i] = static_cast<uint8_t>(((p0 & 0x08u) << 4) | ((exp_in[i] & 0x0Fu) << 3) | (p0 & 0x07u));
    }
}

inline void join_e4m3_const_exp(uint8_t const_exp, const uint8_t* payload_packed_in, size_t n, uint8_t* dst) {
    const uint8_t exp_shifted = static_cast<uint8_t>((const_exp & 0x0Fu) << 3);
    size_t i = 0;
#if ACT_CODEC_FP8_USE_NEON
    const uint8x8_t mask0f_8 = vdup_n_u8(0x0Fu);
    const uint8x16_t mask08 = vdupq_n_u8(0x08u);
    const uint8x16_t mask07 = vdupq_n_u8(0x07u);
    const uint8x16_t vexp = vdupq_n_u8(exp_shifted);
    for (; i + 16 <= n; i += 16) {
        const uint8x8_t pk = vld1_u8(payload_packed_in + (i >> 1));
        const uint8x8_t hi = vshr_n_u8(pk, 4);
        const uint8x8_t lo = vand_u8(pk, mask0f_8);
        const uint8x16_t p = vzip1q_u8(vcombine_u8(hi, hi), vcombine_u8(lo, lo));
        const uint8x16_t sign = vshlq_n_u8(vandq_u8(p, mask08), 4);
        const uint8x16_t mant = vandq_u8(p, mask07);
        vst1q_u8(dst + i, vorrq_u8(vorrq_u8(sign, vexp), mant));
    }
#endif
    for (; i + 2 <= n; i += 2) {
        const uint8_t pk = payload_packed_in[i >> 1];
        const uint8_t p0 = static_cast<uint8_t>((pk >> 4) & 0x0Fu);
        const uint8_t p1 = static_cast<uint8_t>(pk & 0x0Fu);
        dst[i] = static_cast<uint8_t>(((p0 & 0x08u) << 4) | exp_shifted | (p0 & 0x07u));
        dst[i + 1] = static_cast<uint8_t>(((p1 & 0x08u) << 4) | exp_shifted | (p1 & 0x07u));
    }
    if (i < n) {
        const uint8_t p0 = static_cast<uint8_t>((payload_packed_in[i >> 1] >> 4) & 0x0Fu);
        dst[i] = static_cast<uint8_t>(((p0 & 0x08u) << 4) | exp_shifted | (p0 & 0x07u));
    }
}

// E5M2: 1 sign (bit 7) + 5 exp (bits 6..2) + 2 mantissa (bits 1..0)
//   exp     = (b >> 2) & 0x1F
//   payload = ((b >> 5) & 0x04) | (b & 0x03)   (3-bit compact, 8 elems -> 3 B)
inline void split_e5m2_range(const uint8_t* src, size_t n, uint8_t* exp_out, uint8_t* payload_packed_out) {
    const size_t total_out_bytes = (n * 3u + 7u) / 8u;
    size_t i = 0;
    size_t o = 0;
#if ACT_CODEC_FP8_USE_NEON
    static constexpr uint8_t kIdx0[16] = {0, 2, 5, 8, 10, 13, 16, 18, 21, 24, 26, 29, 255, 255, 255, 255};
    static constexpr uint8_t kIdx1[16] = {1, 3, 6, 9, 11, 14, 17, 19, 22, 25, 27, 30, 255, 255, 255, 255};
    static constexpr uint8_t kIdx2[16] = {2, 4, 7, 10, 12, 15, 18, 20, 23, 26, 28, 31, 255, 255, 255, 255};
    static constexpr uint8_t kIdx3[16] = {255, 5, 255, 255, 13, 255, 255, 21, 255, 255, 29, 255, 255, 255, 255, 255};
    static constexpr int8_t kSh0[16]   = {5, 7, 6, 5, 7, 6, 5, 7, 6, 5, 7, 6, 0, 0, 0, 0};
    static constexpr int8_t kSh1[16]   = {2, 4, 3, 2, 4, 3, 2, 4, 3, 2, 4, 3, 0, 0, 0, 0};
    static constexpr int8_t kSh2[16]   = {-1, 1, 0, -1, 1, 0, -1, 1, 0, -1, 1, 0, 0, 0, 0, 0};
    const uint8x16_t mask1f = vdupq_n_u8(0x1Fu);
    const uint8x16_t mask04 = vdupq_n_u8(0x04u);
    const uint8x16_t mask03 = vdupq_n_u8(0x03u);
    const uint8x16_t vi0 = vld1q_u8(kIdx0), vi1 = vld1q_u8(kIdx1), vi2 = vld1q_u8(kIdx2), vi3 = vld1q_u8(kIdx3);
    const int8x16_t vs0 = vld1q_s8(kSh0), vs1 = vld1q_s8(kSh1), vs2 = vld1q_s8(kSh2);
    for (; i + 32 <= n && o + 16 <= total_out_bytes; i += 32, o += 12) {
        const uint8x16_t v0 = vld1q_u8(src + i);
        const uint8x16_t v1 = vld1q_u8(src + i + 16);
        vst1q_u8(exp_out + i, vandq_u8(vshrq_n_u8(v0, 2), mask1f));
        vst1q_u8(exp_out + i + 16, vandq_u8(vshrq_n_u8(v1, 2), mask1f));
        uint8x16x2_t p;
        p.val[0] = vorrq_u8(vandq_u8(vshrq_n_u8(v0, 5), mask04), vandq_u8(v0, mask03));
        p.val[1] = vorrq_u8(vandq_u8(vshrq_n_u8(v1, 5), mask04), vandq_u8(v1, mask03));
        const uint8x16_t t0 = vshlq_u8(vqtbl2q_u8(p, vi0), vs0);
        const uint8x16_t t1 = vshlq_u8(vqtbl2q_u8(p, vi1), vs1);
        const uint8x16_t t2 = vshlq_u8(vqtbl2q_u8(p, vi2), vs2);
        const uint8x16_t t3 = vshrq_n_u8(vqtbl2q_u8(p, vi3), 2);
        vst1q_u8(payload_packed_out + o, vorrq_u8(vorrq_u8(t0, t1), vorrq_u8(t2, t3)));
    }
#endif
    for (; i + 8 <= n; i += 8, o += 3) {
        uint32_t acc = 0;
        for (size_t k = 0; k < 8; ++k) {
            const uint8_t b = src[i + k];
            exp_out[i + k] = static_cast<uint8_t>((b >> 2) & 0x1Fu);
            const uint32_t pk = static_cast<uint32_t>(((b >> 5) & 0x04u) | (b & 0x03u));
            acc |= pk << (21u - 3u * static_cast<uint32_t>(k));
        }
        payload_packed_out[o + 0] = static_cast<uint8_t>((acc >> 16) & 0xFFu);
        payload_packed_out[o + 1] = static_cast<uint8_t>((acc >> 8) & 0xFFu);
        payload_packed_out[o + 2] = static_cast<uint8_t>(acc & 0xFFu);
    }
    if (i < n) {
        uint32_t acc = 0;
        const size_t rem = n - i;
        for (size_t k = 0; k < rem; ++k) {
            const uint8_t b = src[i + k];
            exp_out[i + k] = static_cast<uint8_t>((b >> 2) & 0x1Fu);
            const uint32_t pk = static_cast<uint32_t>(((b >> 5) & 0x04u) | (b & 0x03u));
            acc |= pk << (21u - 3u * static_cast<uint32_t>(k));
        }
        const uint8_t tmp[3] = {
            static_cast<uint8_t>((acc >> 16) & 0xFFu),
            static_cast<uint8_t>((acc >> 8) & 0xFFu),
            static_cast<uint8_t>(acc & 0xFFu)
        };
        const size_t tail_bytes = total_out_bytes - o;
        for (size_t b = 0; b < tail_bytes; ++b) {
            payload_packed_out[o + b] = tmp[b];
        }
    }
}

inline void extract_e5m2_payload_range(const uint8_t* src, size_t n, uint8_t* payload_packed_out) {
    const size_t total_out_bytes = (n * 3u + 7u) / 8u;
    size_t i = 0;
    size_t o = 0;
#if ACT_CODEC_FP8_USE_NEON
    static constexpr uint8_t kIdx0[16] = {0, 2, 5, 8, 10, 13, 16, 18, 21, 24, 26, 29, 255, 255, 255, 255};
    static constexpr uint8_t kIdx1[16] = {1, 3, 6, 9, 11, 14, 17, 19, 22, 25, 27, 30, 255, 255, 255, 255};
    static constexpr uint8_t kIdx2[16] = {2, 4, 7, 10, 12, 15, 18, 20, 23, 26, 28, 31, 255, 255, 255, 255};
    static constexpr uint8_t kIdx3[16] = {255, 5, 255, 255, 13, 255, 255, 21, 255, 255, 29, 255, 255, 255, 255, 255};
    static constexpr int8_t kSh0[16]   = {5, 7, 6, 5, 7, 6, 5, 7, 6, 5, 7, 6, 0, 0, 0, 0};
    static constexpr int8_t kSh1[16]   = {2, 4, 3, 2, 4, 3, 2, 4, 3, 2, 4, 3, 0, 0, 0, 0};
    static constexpr int8_t kSh2[16]   = {-1, 1, 0, -1, 1, 0, -1, 1, 0, -1, 1, 0, 0, 0, 0, 0};
    const uint8x16_t mask04 = vdupq_n_u8(0x04u);
    const uint8x16_t mask03 = vdupq_n_u8(0x03u);
    const uint8x16_t vi0 = vld1q_u8(kIdx0), vi1 = vld1q_u8(kIdx1), vi2 = vld1q_u8(kIdx2), vi3 = vld1q_u8(kIdx3);
    const int8x16_t vs0 = vld1q_s8(kSh0), vs1 = vld1q_s8(kSh1), vs2 = vld1q_s8(kSh2);
    for (; i + 32 <= n && o + 16 <= total_out_bytes; i += 32, o += 12) {
        const uint8x16_t v0 = vld1q_u8(src + i);
        const uint8x16_t v1 = vld1q_u8(src + i + 16);
        uint8x16x2_t p;
        p.val[0] = vorrq_u8(vandq_u8(vshrq_n_u8(v0, 5), mask04), vandq_u8(v0, mask03));
        p.val[1] = vorrq_u8(vandq_u8(vshrq_n_u8(v1, 5), mask04), vandq_u8(v1, mask03));
        const uint8x16_t t0 = vshlq_u8(vqtbl2q_u8(p, vi0), vs0);
        const uint8x16_t t1 = vshlq_u8(vqtbl2q_u8(p, vi1), vs1);
        const uint8x16_t t2 = vshlq_u8(vqtbl2q_u8(p, vi2), vs2);
        const uint8x16_t t3 = vshrq_n_u8(vqtbl2q_u8(p, vi3), 2);
        vst1q_u8(payload_packed_out + o, vorrq_u8(vorrq_u8(t0, t1), vorrq_u8(t2, t3)));
    }
#endif
    for (; i + 8 <= n; i += 8, o += 3) {
        uint32_t acc = 0;
        for (size_t k = 0; k < 8; ++k) {
            const uint8_t b = src[i + k];
            const uint32_t pk = static_cast<uint32_t>(((b >> 5) & 0x04u) | (b & 0x03u));
            acc |= pk << (21u - 3u * static_cast<uint32_t>(k));
        }
        payload_packed_out[o + 0] = static_cast<uint8_t>((acc >> 16) & 0xFFu);
        payload_packed_out[o + 1] = static_cast<uint8_t>((acc >> 8) & 0xFFu);
        payload_packed_out[o + 2] = static_cast<uint8_t>(acc & 0xFFu);
    }
    if (i < n) {
        uint32_t acc = 0;
        const size_t rem = n - i;
        for (size_t k = 0; k < rem; ++k) {
            const uint8_t b = src[i + k];
            const uint32_t pk = static_cast<uint32_t>(((b >> 5) & 0x04u) | (b & 0x03u));
            acc |= pk << (21u - 3u * static_cast<uint32_t>(k));
        }
        const uint8_t tmp[3] = {
            static_cast<uint8_t>((acc >> 16) & 0xFFu),
            static_cast<uint8_t>((acc >> 8) & 0xFFu),
            static_cast<uint8_t>(acc & 0xFFu)
        };
        const size_t tail_bytes = total_out_bytes - o;
        for (size_t b = 0; b < tail_bytes; ++b) {
            payload_packed_out[o + b] = tmp[b];
        }
    }
}

inline void join_e5m2_range(const uint8_t* exp_in, const uint8_t* payload_packed_in, size_t n, uint8_t* dst) {
    const size_t in_bytes = (n * 3u + 7u) / 8u;
    size_t i = 0;
    size_t o = 0;
#if ACT_CODEC_FP8_USE_NEON
    static constexpr uint8_t kIdxLo[16] = {0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5};
    static constexpr uint8_t kIdxHi[16] = {255, 255, 1, 255, 255, 2, 255, 255, 255, 255, 4, 255, 255, 5, 255, 255};
    static constexpr int8_t kShLo[16]   = {-5, -2, 1, -4, -1, 2, -3, 0, -5, -2, 1, -4, -1, 2, -3, 0};
    static constexpr int8_t kShHi[16]   = {0, 0, -7, 0, 0, -6, 0, 0, 0, 0, -7, 0, 0, -6, 0, 0};
    const uint8x16_t vlo_i = vld1q_u8(kIdxLo), vhi_i = vld1q_u8(kIdxHi);
    const int8x16_t vlo_s = vld1q_s8(kShLo), vhi_s = vld1q_s8(kShHi);
    const uint8x16_t mask04 = vdupq_n_u8(0x04u);
    const uint8x16_t mask03 = vdupq_n_u8(0x03u);
    const uint8x16_t mask1f = vdupq_n_u8(0x1Fu);
    for (; o + 16 <= n && i + 16 <= in_bytes; i += 6, o += 16) {
        const uint8x16_t src = vld1q_u8(payload_packed_in + i);
        const uint8x16_t lo = vshlq_u8(vqtbl1q_u8(src, vlo_i), vlo_s);
        const uint8x16_t hi = vshlq_u8(vqtbl1q_u8(src, vhi_i), vhi_s);
        const uint8x16_t p = vorrq_u8(lo, hi);
        const uint8x16_t sign = vshlq_n_u8(vandq_u8(p, mask04), 5);
        const uint8x16_t mant = vandq_u8(p, mask03);
        const uint8x16_t exp = vshlq_n_u8(vandq_u8(vld1q_u8(exp_in + o), mask1f), 2);
        vst1q_u8(dst + o, vorrq_u8(vorrq_u8(sign, exp), mant));
    }
#endif
    for (; o + 8 <= n; i += 3, o += 8) {
        const uint32_t acc = (static_cast<uint32_t>(payload_packed_in[i + 0]) << 16) |
                             (static_cast<uint32_t>(payload_packed_in[i + 1]) << 8) |
                             static_cast<uint32_t>(payload_packed_in[i + 2]);
        for (size_t k = 0; k < 8; ++k) {
            const uint8_t pk = static_cast<uint8_t>((acc >> (21u - 3u * static_cast<uint32_t>(k))) & 0x07u);
            dst[o + k] = static_cast<uint8_t>(((pk & 0x04u) << 5) | ((exp_in[o + k] & 0x1Fu) << 2) | (pk & 0x03u));
        }
    }
    if (o < n) {
        uint8_t tmp[3] = {0, 0, 0};
        const size_t rem_bytes = in_bytes - i;
        for (size_t b = 0; b < rem_bytes; ++b) tmp[b] = payload_packed_in[i + b];
        const uint32_t acc = (static_cast<uint32_t>(tmp[0]) << 16) |
                             (static_cast<uint32_t>(tmp[1]) << 8) |
                             static_cast<uint32_t>(tmp[2]);
        const size_t rem = n - o;
        for (size_t k = 0; k < rem; ++k) {
            const uint8_t pk = static_cast<uint8_t>((acc >> (21u - 3u * static_cast<uint32_t>(k))) & 0x07u);
            dst[o + k] = static_cast<uint8_t>(((pk & 0x04u) << 5) | ((exp_in[o + k] & 0x1Fu) << 2) | (pk & 0x03u));
        }
    }
}

inline void join_e5m2_const_exp(uint8_t const_exp, const uint8_t* payload_packed_in, size_t n, uint8_t* dst) {
    const uint8_t exp_shifted = static_cast<uint8_t>((const_exp & 0x1Fu) << 2);
    const size_t in_bytes = (n * 3u + 7u) / 8u;
    size_t i = 0;
    size_t o = 0;
#if ACT_CODEC_FP8_USE_NEON
    static constexpr uint8_t kIdxLo[16] = {0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5};
    static constexpr uint8_t kIdxHi[16] = {255, 255, 1, 255, 255, 2, 255, 255, 255, 255, 4, 255, 255, 5, 255, 255};
    static constexpr int8_t kShLo[16]   = {-5, -2, 1, -4, -1, 2, -3, 0, -5, -2, 1, -4, -1, 2, -3, 0};
    static constexpr int8_t kShHi[16]   = {0, 0, -7, 0, 0, -6, 0, 0, 0, 0, -7, 0, 0, -6, 0, 0};
    const uint8x16_t vlo_i = vld1q_u8(kIdxLo), vhi_i = vld1q_u8(kIdxHi);
    const int8x16_t vlo_s = vld1q_s8(kShLo), vhi_s = vld1q_s8(kShHi);
    const uint8x16_t mask04 = vdupq_n_u8(0x04u);
    const uint8x16_t mask03 = vdupq_n_u8(0x03u);
    const uint8x16_t vexp = vdupq_n_u8(exp_shifted);
    for (; o + 16 <= n && i + 16 <= in_bytes; i += 6, o += 16) {
        const uint8x16_t src = vld1q_u8(payload_packed_in + i);
        const uint8x16_t lo = vshlq_u8(vqtbl1q_u8(src, vlo_i), vlo_s);
        const uint8x16_t hi = vshlq_u8(vqtbl1q_u8(src, vhi_i), vhi_s);
        const uint8x16_t p = vorrq_u8(lo, hi);
        const uint8x16_t sign = vshlq_n_u8(vandq_u8(p, mask04), 5);
        const uint8x16_t mant = vandq_u8(p, mask03);
        vst1q_u8(dst + o, vorrq_u8(vorrq_u8(sign, vexp), mant));
    }
#endif
    for (; o + 8 <= n; i += 3, o += 8) {
        const uint32_t acc = (static_cast<uint32_t>(payload_packed_in[i + 0]) << 16) |
                             (static_cast<uint32_t>(payload_packed_in[i + 1]) << 8) |
                             static_cast<uint32_t>(payload_packed_in[i + 2]);
        for (size_t k = 0; k < 8; ++k) {
            const uint8_t pk = static_cast<uint8_t>((acc >> (21u - 3u * static_cast<uint32_t>(k))) & 0x07u);
            dst[o + k] = static_cast<uint8_t>(((pk & 0x04u) << 5) | exp_shifted | (pk & 0x03u));
        }
    }
    if (o < n) {
        uint8_t tmp[3] = {0, 0, 0};
        const size_t rem_bytes = in_bytes - i;
        for (size_t b = 0; b < rem_bytes; ++b) tmp[b] = payload_packed_in[i + b];
        const uint32_t acc = (static_cast<uint32_t>(tmp[0]) << 16) |
                             (static_cast<uint32_t>(tmp[1]) << 8) |
                             static_cast<uint32_t>(tmp[2]);
        const size_t rem = n - o;
        for (size_t k = 0; k < rem; ++k) {
            const uint8_t pk = static_cast<uint8_t>((acc >> (21u - 3u * static_cast<uint32_t>(k))) & 0x07u);
            dst[o + k] = static_cast<uint8_t>(((pk & 0x04u) << 5) | exp_shifted | (pk & 0x03u));
        }
    }
}

// Lane pack/unpack (8-element big-endian lanes, nbits in 1..4)
inline void lane_pack_range(const uint8_t* codes, size_t n, uint8_t nbits, uint8_t* out) {
    if (n == 0 || nbits == 0) return;
    const size_t num_lanes = (n + 7u) / 8u;
    const size_t total_out_bytes = num_lanes * static_cast<size_t>(nbits);
    size_t i = 0;
    size_t o = 0;

    if (nbits == 1) {
#if ACT_CODEC_FP8_USE_NEON
        static constexpr uint8_t kBitWeights[16] = {128, 64, 32, 16, 8, 4, 2, 1, 128, 64, 32, 16, 8, 4, 2, 1};
        const uint8x16_t w = vld1q_u8(kBitWeights);
        const uint8x16_t mask1 = vdupq_n_u8(1u);
        for (; i + 16 <= n; i += 16, o += 2) {
            const uint8x16_t c = vandq_u8(vld1q_u8(codes + i), mask1);
            const uint8x16_t m = vmulq_u8(c, w);
            out[o + 0] = vaddv_u8(vget_low_u8(m));
            out[o + 1] = vaddv_u8(vget_high_u8(m));
        }
#endif
        for (; i + 8 <= n; i += 8, o += 1) {
            out[o] = static_cast<uint8_t>(
                ((codes[i + 0] & 1u) << 7) | ((codes[i + 1] & 1u) << 6) |
                ((codes[i + 2] & 1u) << 5) | ((codes[i + 3] & 1u) << 4) |
                ((codes[i + 4] & 1u) << 3) | ((codes[i + 5] & 1u) << 2) |
                ((codes[i + 6] & 1u) << 1) |  (codes[i + 7] & 1u));
        }
        if (i < n) {
            uint8_t acc = 0;
            for (size_t k = 0; i + k < n; ++k) {
                acc |= static_cast<uint8_t>((codes[i + k] & 1u) << (7u - k));
            }
            out[o] = acc;
        }
        return;
    }

    if (nbits == 2) {
#if ACT_CODEC_FP8_USE_NEON
        const uint8x16_t mask3 = vdupq_n_u8(3u);
        for (; i + 16 <= n; i += 16, o += 4) {
            const uint8x16_t c = vandq_u8(vld1q_u8(codes + i), mask3);
            const uint8x16_t e0 = vuzp1q_u8(c, c);
            const uint8x16_t e1 = vuzp2q_u8(c, c);
            const uint8x8_t p01 = vorr_u8(vshl_n_u8(vget_low_u8(e0), 2), vget_low_u8(e1));
            const uint8x8_t a = vuzp1_u8(p01, p01);
            const uint8x8_t b = vuzp2_u8(p01, p01);
            const uint8x8_t packed = vorr_u8(vshl_n_u8(a, 4), b);
            uint32_t lane4 = vget_lane_u32(vreinterpret_u32_u8(packed), 0);
            std::memcpy(out + o, &lane4, 4);
        }
#endif
        for (; i + 8 <= n; i += 8, o += 2) {
            out[o + 0] = static_cast<uint8_t>(((codes[i + 0] & 3u) << 6) | ((codes[i + 1] & 3u) << 4) |
                                              ((codes[i + 2] & 3u) << 2) |  (codes[i + 3] & 3u));
            out[o + 1] = static_cast<uint8_t>(((codes[i + 4] & 3u) << 6) | ((codes[i + 5] & 3u) << 4) |
                                              ((codes[i + 6] & 3u) << 2) |  (codes[i + 7] & 3u));
        }
        if (i < n) {
            uint16_t acc = 0;
            for (size_t k = 0; i + k < n; ++k) {
                acc |= static_cast<uint16_t>((codes[i + k] & 3u) << (14u - 2u * k));
            }
            out[o + 0] = static_cast<uint8_t>((acc >> 8) & 0xFFu);
            out[o + 1] = static_cast<uint8_t>(acc & 0xFFu);
        }
        return;
    }

    if (nbits == 3) {
#if ACT_CODEC_FP8_USE_NEON
        static constexpr uint8_t kIdx0[16] = {0, 2, 5, 8, 10, 13, 16, 18, 21, 24, 26, 29, 255, 255, 255, 255};
        static constexpr uint8_t kIdx1[16] = {1, 3, 6, 9, 11, 14, 17, 19, 22, 25, 27, 30, 255, 255, 255, 255};
        static constexpr uint8_t kIdx2[16] = {2, 4, 7, 10, 12, 15, 18, 20, 23, 26, 28, 31, 255, 255, 255, 255};
        static constexpr uint8_t kIdx3[16] = {255, 5, 255, 255, 13, 255, 255, 21, 255, 255, 29, 255, 255, 255, 255, 255};
        static constexpr int8_t kSh0[16]   = {5, 7, 6, 5, 7, 6, 5, 7, 6, 5, 7, 6, 0, 0, 0, 0};
        static constexpr int8_t kSh1[16]   = {2, 4, 3, 2, 4, 3, 2, 4, 3, 2, 4, 3, 0, 0, 0, 0};
        static constexpr int8_t kSh2[16]   = {-1, 1, 0, -1, 1, 0, -1, 1, 0, -1, 1, 0, 0, 0, 0, 0};
        const uint8x16_t mask7 = vdupq_n_u8(7u);
        const uint8x16_t vi0 = vld1q_u8(kIdx0), vi1 = vld1q_u8(kIdx1), vi2 = vld1q_u8(kIdx2), vi3 = vld1q_u8(kIdx3);
        const int8x16_t vs0 = vld1q_s8(kSh0), vs1 = vld1q_s8(kSh1), vs2 = vld1q_s8(kSh2);
        for (; i + 32 <= n && o + 16 <= total_out_bytes; i += 32, o += 12) {
            uint8x16x2_t c;
            c.val[0] = vandq_u8(vld1q_u8(codes + i), mask7);
            c.val[1] = vandq_u8(vld1q_u8(codes + i + 16), mask7);
            const uint8x16_t t0 = vshlq_u8(vqtbl2q_u8(c, vi0), vs0);
            const uint8x16_t t1 = vshlq_u8(vqtbl2q_u8(c, vi1), vs1);
            const uint8x16_t t2 = vshlq_u8(vqtbl2q_u8(c, vi2), vs2);
            const uint8x16_t t3 = vshrq_n_u8(vqtbl2q_u8(c, vi3), 2);
            vst1q_u8(out + o, vorrq_u8(vorrq_u8(t0, t1), vorrq_u8(t2, t3)));
        }
#endif
        for (; i + 8 <= n; i += 8, o += 3) {
            const uint32_t acc = (static_cast<uint32_t>(codes[i + 0] & 7u) << 21) |
                                 (static_cast<uint32_t>(codes[i + 1] & 7u) << 18) |
                                 (static_cast<uint32_t>(codes[i + 2] & 7u) << 15) |
                                 (static_cast<uint32_t>(codes[i + 3] & 7u) << 12) |
                                 (static_cast<uint32_t>(codes[i + 4] & 7u) <<  9) |
                                 (static_cast<uint32_t>(codes[i + 5] & 7u) <<  6) |
                                 (static_cast<uint32_t>(codes[i + 6] & 7u) <<  3) |
                                  static_cast<uint32_t>(codes[i + 7] & 7u);
            out[o + 0] = static_cast<uint8_t>((acc >> 16) & 0xFFu);
            out[o + 1] = static_cast<uint8_t>((acc >> 8) & 0xFFu);
            out[o + 2] = static_cast<uint8_t>(acc & 0xFFu);
        }
        if (i < n) {
            uint32_t acc = 0;
            for (size_t k = 0; i + k < n; ++k) {
                acc |= static_cast<uint32_t>(codes[i + k] & 7u) << (21u - 3u * static_cast<uint32_t>(k));
            }
            out[o + 0] = static_cast<uint8_t>((acc >> 16) & 0xFFu);
            out[o + 1] = static_cast<uint8_t>((acc >> 8) & 0xFFu);
            out[o + 2] = static_cast<uint8_t>(acc & 0xFFu);
        }
        return;
    }

    // nbits == 4
#if ACT_CODEC_FP8_USE_NEON
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    for (; i + 16 <= n; i += 16, o += 8) {
        const uint8x16_t c = vandq_u8(vld1q_u8(codes + i), mask0f);
        const uint8x16_t even = vuzp1q_u8(c, c);
        const uint8x16_t odd = vuzp2q_u8(c, c);
        const uint8x8_t packed = vorr_u8(vshl_n_u8(vget_low_u8(even), 4), vget_low_u8(odd));
        vst1_u8(out + o, packed);
    }
#endif
    for (; i + 8 <= n; i += 8, o += 4) {
        out[o + 0] = static_cast<uint8_t>(((codes[i + 0] & 0x0Fu) << 4) | (codes[i + 1] & 0x0Fu));
        out[o + 1] = static_cast<uint8_t>(((codes[i + 2] & 0x0Fu) << 4) | (codes[i + 3] & 0x0Fu));
        out[o + 2] = static_cast<uint8_t>(((codes[i + 4] & 0x0Fu) << 4) | (codes[i + 5] & 0x0Fu));
        out[o + 3] = static_cast<uint8_t>(((codes[i + 6] & 0x0Fu) << 4) | (codes[i + 7] & 0x0Fu));
    }
    if (i < n) {
        uint8_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (size_t k = 0; i + k < n; ++k) tmp[k] = static_cast<uint8_t>(codes[i + k] & 0x0Fu);
        out[o + 0] = static_cast<uint8_t>((tmp[0] << 4) | tmp[1]);
        out[o + 1] = static_cast<uint8_t>((tmp[2] << 4) | tmp[3]);
        out[o + 2] = static_cast<uint8_t>((tmp[4] << 4) | tmp[5]);
        out[o + 3] = static_cast<uint8_t>((tmp[6] << 4) | tmp[7]);
    }
}

inline void lane_unpack_range(const uint8_t* in, size_t n, uint8_t nbits, uint8_t* codes) {
    if (n == 0 || nbits == 0) return;
    const size_t num_lanes = (n + 7u) / 8u;
    const size_t in_bytes = num_lanes * static_cast<size_t>(nbits);
    size_t i = 0;
    size_t o = 0;

    if (nbits == 1) {
#if ACT_CODEC_FP8_USE_NEON
        static constexpr uint8_t kIdx[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
        static constexpr int8_t kSh[16]   = {-7, -6, -5, -4, -3, -2, -1, 0, -7, -6, -5, -4, -3, -2, -1, 0};
        const uint8x16_t vi = vld1q_u8(kIdx);
        const int8x16_t vs = vld1q_s8(kSh);
        const uint8x16_t mask1 = vdupq_n_u8(1u);
        for (; o + 16 <= n && i + 16 <= in_bytes; i += 2, o += 16) {
            const uint8x16_t src = vld1q_u8(in + i);
            vst1q_u8(codes + o, vandq_u8(vshlq_u8(vqtbl1q_u8(src, vi), vs), mask1));
        }
#endif
        for (; o + 8 <= n; i += 1, o += 8) {
            const uint8_t b = in[i];
            codes[o + 0] = static_cast<uint8_t>((b >> 7) & 1u);
            codes[o + 1] = static_cast<uint8_t>((b >> 6) & 1u);
            codes[o + 2] = static_cast<uint8_t>((b >> 5) & 1u);
            codes[o + 3] = static_cast<uint8_t>((b >> 4) & 1u);
            codes[o + 4] = static_cast<uint8_t>((b >> 3) & 1u);
            codes[o + 5] = static_cast<uint8_t>((b >> 2) & 1u);
            codes[o + 6] = static_cast<uint8_t>((b >> 1) & 1u);
            codes[o + 7] = static_cast<uint8_t>( b       & 1u);
        }
        if (o < n) {
            const uint8_t b = in[i];
            for (size_t k = 0; o + k < n; ++k) {
                codes[o + k] = static_cast<uint8_t>((b >> (7u - k)) & 1u);
            }
        }
        return;
    }

    if (nbits == 2) {
#if ACT_CODEC_FP8_USE_NEON
        static constexpr uint8_t kIdx[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
        static constexpr int8_t kSh[16]   = {-6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2, 0};
        const uint8x16_t vi = vld1q_u8(kIdx);
        const int8x16_t vs = vld1q_s8(kSh);
        const uint8x16_t mask3 = vdupq_n_u8(3u);
        for (; o + 16 <= n && i + 16 <= in_bytes; i += 4, o += 16) {
            const uint8x16_t src = vld1q_u8(in + i);
            vst1q_u8(codes + o, vandq_u8(vshlq_u8(vqtbl1q_u8(src, vi), vs), mask3));
        }
#endif
        for (; o + 8 <= n; i += 2, o += 8) {
            const uint8_t b0 = in[i + 0];
            const uint8_t b1 = in[i + 1];
            codes[o + 0] = static_cast<uint8_t>((b0 >> 6) & 3u);
            codes[o + 1] = static_cast<uint8_t>((b0 >> 4) & 3u);
            codes[o + 2] = static_cast<uint8_t>((b0 >> 2) & 3u);
            codes[o + 3] = static_cast<uint8_t>( b0       & 3u);
            codes[o + 4] = static_cast<uint8_t>((b1 >> 6) & 3u);
            codes[o + 5] = static_cast<uint8_t>((b1 >> 4) & 3u);
            codes[o + 6] = static_cast<uint8_t>((b1 >> 2) & 3u);
            codes[o + 7] = static_cast<uint8_t>( b1       & 3u);
        }
        if (o < n) {
            const uint16_t acc = (static_cast<uint16_t>(in[i + 0]) << 8) | static_cast<uint16_t>(in[i + 1]);
            for (size_t k = 0; o + k < n; ++k) {
                codes[o + k] = static_cast<uint8_t>((acc >> (14u - 2u * k)) & 3u);
            }
        }
        return;
    }

    if (nbits == 3) {
#if ACT_CODEC_FP8_USE_NEON
        static constexpr uint8_t kIdxLo[16] = {0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5};
        static constexpr uint8_t kIdxHi[16] = {255, 255, 1, 255, 255, 2, 255, 255, 255, 255, 4, 255, 255, 5, 255, 255};
        static constexpr int8_t kShLo[16]   = {-5, -2, 1, -4, -1, 2, -3, 0, -5, -2, 1, -4, -1, 2, -3, 0};
        static constexpr int8_t kShHi[16]   = {0, 0, -7, 0, 0, -6, 0, 0, 0, 0, -7, 0, 0, -6, 0, 0};
        const uint8x16_t vlo_i = vld1q_u8(kIdxLo), vhi_i = vld1q_u8(kIdxHi);
        const int8x16_t vlo_s = vld1q_s8(kShLo), vhi_s = vld1q_s8(kShHi);
        const uint8x16_t mask7 = vdupq_n_u8(7u);
        for (; o + 16 <= n && i + 16 <= in_bytes; i += 6, o += 16) {
            const uint8x16_t src = vld1q_u8(in + i);
            const uint8x16_t lo = vshlq_u8(vqtbl1q_u8(src, vlo_i), vlo_s);
            const uint8x16_t hi = vshlq_u8(vqtbl1q_u8(src, vhi_i), vhi_s);
            vst1q_u8(codes + o, vandq_u8(vorrq_u8(lo, hi), mask7));
        }
#endif
        for (; o + 8 <= n; i += 3, o += 8) {
            const uint32_t acc = (static_cast<uint32_t>(in[i + 0]) << 16) |
                                 (static_cast<uint32_t>(in[i + 1]) << 8) |
                                  static_cast<uint32_t>(in[i + 2]);
            codes[o + 0] = static_cast<uint8_t>((acc >> 21) & 7u);
            codes[o + 1] = static_cast<uint8_t>((acc >> 18) & 7u);
            codes[o + 2] = static_cast<uint8_t>((acc >> 15) & 7u);
            codes[o + 3] = static_cast<uint8_t>((acc >> 12) & 7u);
            codes[o + 4] = static_cast<uint8_t>((acc >>  9) & 7u);
            codes[o + 5] = static_cast<uint8_t>((acc >>  6) & 7u);
            codes[o + 6] = static_cast<uint8_t>((acc >>  3) & 7u);
            codes[o + 7] = static_cast<uint8_t>( acc        & 7u);
        }
        if (o < n) {
            const uint32_t acc = (static_cast<uint32_t>(in[i + 0]) << 16) |
                                 (static_cast<uint32_t>(in[i + 1]) << 8) |
                                  static_cast<uint32_t>(in[i + 2]);
            for (size_t k = 0; o + k < n; ++k) {
                codes[o + k] = static_cast<uint8_t>((acc >> (21u - 3u * static_cast<uint32_t>(k))) & 7u);
            }
        }
        return;
    }

    // nbits == 4
#if ACT_CODEC_FP8_USE_NEON
    const uint8x8_t mask0f_8 = vdup_n_u8(0x0Fu);
    for (; o + 16 <= n; i += 8, o += 16) {
        const uint8x8_t pk = vld1_u8(in + i);
        const uint8x8_t hi = vshr_n_u8(pk, 4);
        const uint8x8_t lo = vand_u8(pk, mask0f_8);
        vst1q_u8(codes + o, vzip1q_u8(vcombine_u8(hi, hi), vcombine_u8(lo, lo)));
    }
#endif
    for (; o + 8 <= n; i += 4, o += 8) {
        codes[o + 0] = static_cast<uint8_t>((in[i + 0] >> 4) & 0x0Fu);
        codes[o + 1] = static_cast<uint8_t>( in[i + 0]       & 0x0Fu);
        codes[o + 2] = static_cast<uint8_t>((in[i + 1] >> 4) & 0x0Fu);
        codes[o + 3] = static_cast<uint8_t>( in[i + 1]       & 0x0Fu);
        codes[o + 4] = static_cast<uint8_t>((in[i + 2] >> 4) & 0x0Fu);
        codes[o + 5] = static_cast<uint8_t>( in[i + 2]       & 0x0Fu);
        codes[o + 6] = static_cast<uint8_t>((in[i + 3] >> 4) & 0x0Fu);
        codes[o + 7] = static_cast<uint8_t>( in[i + 3]       & 0x0Fu);
    }
    if (o < n) {
        for (size_t k = 0; o + k < n; ++k) {
            const uint8_t b = in[i + (k >> 1)];
            codes[o + k] = static_cast<uint8_t>((k & 1u) ? (b & 0x0Fu) : ((b >> 4) & 0x0Fu));
        }
    }
}

// Bit-packed exception stream helpers (width = 4 or 5 bits, MSB-first)
// Bit-packed exception stream helpers (width = 4, 5, or 8 bits, MSB-first)
inline void pack_bits_msb(const uint8_t* values, size_t n, uint8_t width, uint8_t* out) {
    if (n == 0 || width == 0) return;
    if (width == 8) {
        std::memcpy(out, values, n);
        return;
    }
    if (width == 4) {
        size_t i = 0;
#if ACT_CODEC_FP8_USE_NEON
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        for (; i + 32 <= n; i += 32) {
            const uint8x16_t a = vandq_u8(vld1q_u8(values + i), mask0f);
            const uint8x16_t b = vandq_u8(vld1q_u8(values + i + 16), mask0f);
            const uint8x16_t even = vuzp1q_u8(a, b);
            const uint8x16_t odd = vuzp2q_u8(a, b);
            vst1q_u8(out + (i >> 1), vsliq_n_u8(odd, even, 4));
        }
        for (; i + 16 <= n; i += 16) {
            const uint8x16_t a = vandq_u8(vld1q_u8(values + i), mask0f);
            const uint8x16_t even = vuzp1q_u8(a, a);
            const uint8x16_t odd = vuzp2q_u8(a, a);
            vst1_u8(out + (i >> 1), vsli_n_u8(vget_low_u8(odd), vget_low_u8(even), 4));
        }
#endif
        for (; i + 2 <= n; i += 2) {
            out[i >> 1] = static_cast<uint8_t>(((values[i] & 0x0Fu) << 4) | (values[i + 1] & 0x0Fu));
        }
        if (i < n) {
            out[i >> 1] = static_cast<uint8_t>((values[i] & 0x0Fu) << 4);
        }
        return;
    }
    const size_t total_bytes = (n * static_cast<size_t>(width) + 7u) / 8u;
    size_t i = 0;
    size_t o = 0;
#if ACT_CODEC_FP8_USE_NEON
    if (width == 5) {
        static constexpr uint8_t kIdx0[16] = {0, 1, 3, 4, 6, 8, 9, 11, 12, 14, 255, 255, 255, 255, 255, 255};
        static constexpr uint8_t kIdx1[16] = {1, 2, 4, 5, 7, 9, 10, 12, 13, 15, 255, 255, 255, 255, 255, 255};
        static constexpr uint8_t kIdx2[16] = {255, 3, 255, 6, 255, 255, 11, 255, 14, 255, 255, 255, 255, 255, 255, 255};
        static constexpr int8_t kSh0[16]   = {3, 6, 4, 7, 5, 3, 6, 4, 7, 5, 0, 0, 0, 0, 0, 0};
        static constexpr int8_t kSh1[16]   = {-2, 1, -1, 2, 0, -2, 1, -1, 2, 0, 0, 0, 0, 0, 0, 0};
        static constexpr int8_t kSh2[16]   = {0, -4, 0, -3, 0, 0, -4, 0, -3, 0, 0, 0, 0, 0, 0, 0};
        const uint8x16_t vIdx0 = vld1q_u8(kIdx0);
        const uint8x16_t vIdx1 = vld1q_u8(kIdx1);
        const uint8x16_t vIdx2 = vld1q_u8(kIdx2);
        const int8x16_t vSh0 = vld1q_s8(kSh0);
        const int8x16_t vSh1 = vld1q_s8(kSh1);
        const int8x16_t vSh2 = vld1q_s8(kSh2);
        const uint8x16_t mask1f = vdupq_n_u8(0x1Fu);
        for (; i + 16 <= n; i += 16, o += 10) {
            const uint8x16_t v = vandq_u8(vld1q_u8(values + i), mask1f);
            const uint8x16_t t0 = vshlq_u8(vqtbl1q_u8(v, vIdx0), vSh0);
            const uint8x16_t t1 = vshlq_u8(vqtbl1q_u8(v, vIdx1), vSh1);
            const uint8x16_t t2 = vshlq_u8(vqtbl1q_u8(v, vIdx2), vSh2);
            const uint8x16_t res = vorrq_u8(vorrq_u8(t0, t1), t2);
            const uint64_t lo = vgetq_lane_u64(vreinterpretq_u64_u8(res), 0);
            const uint16_t hi = vgetq_lane_u16(vreinterpretq_u16_u8(res), 4);
            std::memcpy(out + o, &lo, 8);
            std::memcpy(out + o + 8, &hi, 2);
        }
    }
#endif
    const uint64_t mask = (1ULL << width) - 1ULL;
    for (; i + 8 <= n; i += 8, o += width) {
        uint64_t acc = 0;
        for (size_t k = 0; k < 8; ++k) {
            acc |= (static_cast<uint64_t>(values[i + k]) & mask) << (static_cast<uint64_t>(7u - k) * width);
        }
        for (size_t b = 0; b < width; ++b) {
            out[o + b] = static_cast<uint8_t>((acc >> (8u * (width - 1u - b))) & 0xFFu);
        }
    }
    if (i < n) {
        uint64_t acc = 0;
        const size_t rem = n - i;
        for (size_t k = 0; k < rem; ++k) {
            acc |= (static_cast<uint64_t>(values[i + k]) & mask) << (static_cast<uint64_t>(7u - k) * width);
        }
        const size_t tail_bytes = total_bytes - o;
        for (size_t b = 0; b < tail_bytes; ++b) {
            out[o + b] = static_cast<uint8_t>((acc >> (8u * (width - 1u - b))) & 0xFFu);
        }
    }
}

inline uint8_t read_packed_bit_value(const uint8_t* in, size_t in_bytes, size_t idx, uint8_t width) {
    if (width == 8) return in[idx];
    if (width == 4) {
        const uint8_t b = in[idx >> 1];
        return static_cast<uint8_t>((idx & 1u) ? (b & 0x0Fu) : ((b >> 4) & 0x0Fu));
    }
    const size_t bit_pos = idx * static_cast<size_t>(width);
    const size_t byte_pos = bit_pos >> 3;
    const uint32_t bit_off = static_cast<uint32_t>(bit_pos & 7u);
    uint32_t w = static_cast<uint32_t>(in[byte_pos]) << 8;
    if (byte_pos + 1 < in_bytes) {
        w |= static_cast<uint32_t>(in[byte_pos + 1]);
    }
    const uint32_t shift = 16u - bit_off - static_cast<uint32_t>(width);
    return static_cast<uint8_t>((w >> shift) & ((1u << width) - 1u));
}

inline void unpack_bits_msb_range(const uint8_t* in, size_t in_bytes, size_t start_idx, size_t count,
                                  uint8_t width, uint8_t* out) {
    if (count == 0) return;
    if (width == 8) {
        std::memcpy(out, in + start_idx, count);
        return;
    }
    if (width == 4) {
        size_t idx = start_idx;
        size_t rem = count;
        uint8_t* dst = out;
        if (idx & 1u) {
            *dst++ = static_cast<uint8_t>(in[idx >> 1] & 0x0Fu);
            ++idx;
            --rem;
        }
        const uint8_t* p = in + (idx >> 1);
#if ACT_CODEC_FP8_USE_NEON
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        while (rem >= 32) {
            const uint8x16_t pk = vld1q_u8(p);
            const uint8x16_t hi = vshrq_n_u8(pk, 4);
            const uint8x16_t lo = vandq_u8(pk, mask0f);
            vst1q_u8(dst, vzip1q_u8(hi, lo));
            vst1q_u8(dst + 16, vzip2q_u8(hi, lo));
            p += 16;
            dst += 32;
            rem -= 32;
        }
        if (rem >= 16) {
            const uint8x8_t pk = vld1_u8(p);
            const uint8x8_t hi = vshr_n_u8(pk, 4);
            const uint8x8_t lo = vand_u8(pk, vget_low_u8(mask0f));
            vst1q_u8(dst, vzip1q_u8(vcombine_u8(hi, hi), vcombine_u8(lo, lo)));
            p += 8;
            dst += 16;
            rem -= 16;
        }
#endif
        while (rem >= 2) {
            const uint8_t b = *p++;
            dst[0] = static_cast<uint8_t>((b >> 4) & 0x0Fu);
            dst[1] = static_cast<uint8_t>(b & 0x0Fu);
            dst += 2;
            rem -= 2;
        }
        if (rem > 0) {
            *dst = static_cast<uint8_t>((*p >> 4) & 0x0Fu);
        }
        return;
    }
    if (width == 5) {
        size_t idx = start_idx;
        size_t rem = count;
        uint8_t* dst = out;
        while ((idx & 7u) != 0 && rem > 0) {
            *dst++ = read_packed_bit_value(in, in_bytes, idx++, 5);
            --rem;
        }
        const uint8_t* p = in + (idx >> 3) * 5u;
        const uint8_t* in_end = in + in_bytes;
#if ACT_CODEC_FP8_USE_NEON
        static constexpr uint8_t kIdxLo[16] = {0, 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 6, 7, 8, 8, 9};
        static constexpr uint8_t kIdxHi[16] = {255, 1, 255, 2, 3, 255, 4, 255, 255, 6, 255, 7, 8, 255, 9, 255};
        static constexpr int8_t kShLo[16]   = {-3, 2, -1, 4, 1, -2, 3, 0, -3, 2, -1, 4, 1, -2, 3, 0};
        static constexpr int8_t kShHi[16]   = {0, -6, 0, -4, -7, 0, -5, 0, 0, -6, 0, -4, -7, 0, -5, 0};
        const uint8x16_t vIdxLo = vld1q_u8(kIdxLo);
        const uint8x16_t vIdxHi = vld1q_u8(kIdxHi);
        const int8x16_t vShLo = vld1q_s8(kShLo);
        const int8x16_t vShHi = vld1q_s8(kShHi);
        const uint8x16_t mask1f = vdupq_n_u8(0x1Fu);
        while (rem >= 16) {
            uint8x16_t b;
            if (p + 16 <= in_end) {
                b = vld1q_u8(p);
            } else {
                uint64_t lo = 0;
                uint16_t hi = 0;
                std::memcpy(&lo, p, 8);
                std::memcpy(&hi, p + 8, 2);
                b = vcombine_u8(vcreate_u8(lo), vcreate_u8(static_cast<uint64_t>(hi)));
            }
            const uint8x16_t t0 = vshlq_u8(vqtbl1q_u8(b, vIdxLo), vShLo);
            const uint8x16_t t1 = vshlq_u8(vqtbl1q_u8(b, vIdxHi), vShHi);
            vst1q_u8(dst, vandq_u8(vorrq_u8(t0, t1), mask1f));
            p += 10;
            dst += 16;
            idx += 16;
            rem -= 16;
        }
#endif
        while (rem >= 8) {
            const uint64_t acc = (static_cast<uint64_t>(p[0]) << 32) |
                                 (static_cast<uint64_t>(p[1]) << 24) |
                                 (static_cast<uint64_t>(p[2]) << 16) |
                                 (static_cast<uint64_t>(p[3]) << 8) |
                                  static_cast<uint64_t>(p[4]);
            dst[0] = static_cast<uint8_t>((acc >> 35) & 0x1Fu);
            dst[1] = static_cast<uint8_t>((acc >> 30) & 0x1Fu);
            dst[2] = static_cast<uint8_t>((acc >> 25) & 0x1Fu);
            dst[3] = static_cast<uint8_t>((acc >> 20) & 0x1Fu);
            dst[4] = static_cast<uint8_t>((acc >> 15) & 0x1Fu);
            dst[5] = static_cast<uint8_t>((acc >> 10) & 0x1Fu);
            dst[6] = static_cast<uint8_t>((acc >> 5)  & 0x1Fu);
            dst[7] = static_cast<uint8_t>( acc        & 0x1Fu);
            p += 5;
            dst += 8;
            idx += 8;
            rem -= 8;
        }
        while (rem > 0) {
            *dst++ = read_packed_bit_value(in, in_bytes, idx++, 5);
            --rem;
        }
        return;
    }
    for (size_t k = 0; k < count; ++k) {
        out[k] = read_packed_bit_value(in, in_bytes, start_idx + k, width);
    }
}

}  // namespace detail
}  // namespace act_codec
