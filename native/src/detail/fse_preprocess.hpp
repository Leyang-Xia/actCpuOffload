#pragma once

// Decoupled BF16 split/merge, BF16/FP8 histogram, and prior-coverage kernels
// copied from feat/codec-selection-bench @ 7d49c1b so the FSE selection baseline
// stays completely independent of pivco_bf16.cpp / pivco_fp8.cpp.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(ACT_CODEC_FORCE_SCALAR)
#define ACT_CODEC_FSE_USE_AVX512 0
#define ACT_CODEC_FSE_USE_AVX2 0
#define ACT_CODEC_FSE_USE_SSSE3 0
#define ACT_CODEC_FSE_USE_NEON 0
#elif defined(__AVX512BW__)
#define ACT_CODEC_FSE_USE_AVX512 1
#define ACT_CODEC_FSE_USE_AVX2 1
#define ACT_CODEC_FSE_USE_SSSE3 0
#define ACT_CODEC_FSE_USE_NEON 0
#include <immintrin.h>
#elif defined(__AVX2__)
#define ACT_CODEC_FSE_USE_AVX512 0
#define ACT_CODEC_FSE_USE_AVX2 1
#define ACT_CODEC_FSE_USE_SSSE3 0
#define ACT_CODEC_FSE_USE_NEON 0
#include <immintrin.h>
#elif defined(__SSSE3__)
#define ACT_CODEC_FSE_USE_AVX512 0
#define ACT_CODEC_FSE_USE_AVX2 0
#define ACT_CODEC_FSE_USE_SSSE3 1
#define ACT_CODEC_FSE_USE_NEON 0
#include <tmmintrin.h>
#elif defined(__aarch64__) || defined(__ARM_NEON)
#define ACT_CODEC_FSE_USE_AVX512 0
#define ACT_CODEC_FSE_USE_AVX2 0
#define ACT_CODEC_FSE_USE_SSSE3 0
#define ACT_CODEC_FSE_USE_NEON 1
#include <arm_neon.h>
#else
#define ACT_CODEC_FSE_USE_AVX512 0
#define ACT_CODEC_FSE_USE_AVX2 0
#define ACT_CODEC_FSE_USE_SSSE3 0
#define ACT_CODEC_FSE_USE_NEON 0
#endif

#if (defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)) || \
    defined(__aarch64__) || defined(__x86_64__) || defined(_M_X64) || defined(_M_ARM64) || defined(__i386__)
#define ACT_CODEC_FSE_LITTLE_ENDIAN 1
#else
#define ACT_CODEC_FSE_LITTLE_ENDIAN 0
#endif

namespace act_codec {
namespace fse_detail {

inline void split_bf16_range(const uint16_t* data, size_t n, uint8_t* sign_mass, uint8_t* exp_out) {
    size_t i = 0;
#if ACT_CODEC_FSE_USE_AVX512
    for (; i + 32 <= n; i += 32) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
        const __m512i lo7 = _mm512_and_si512(v, _mm512_set1_epi16(0x007F));
        const __m512i sign = _mm512_and_si512(v, _mm512_set1_epi16(static_cast<short>(0x8000)));
        const __m512i sm16 = _mm512_or_si512(lo7, _mm512_srli_epi16(sign, 8));
        const __m512i exp16 = _mm512_and_si512(_mm512_srli_epi16(v, 7), _mm512_set1_epi16(0x00FF));
        const __m256i sm = _mm512_cvtepi16_epi8(sm16);
        const __m256i exp = _mm512_cvtepi16_epi8(exp16);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(sign_mass + i), sm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(exp_out + i), exp);
    }
#endif
#if ACT_CODEC_FSE_USE_AVX2
    for (; i + 16 <= n; i += 16) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        const __m256i lo7 = _mm256_and_si256(v, _mm256_set1_epi16(0x007F));
        const __m256i sign = _mm256_and_si256(v, _mm256_set1_epi16(static_cast<short>(0x8000)));
        const __m256i sm16 = _mm256_or_si256(lo7, _mm256_srli_epi16(sign, 8));
        const __m256i exp16 = _mm256_and_si256(_mm256_srli_epi16(v, 7), _mm256_set1_epi16(0x00FF));
        // Pack 16-bit lanes to 8-bit (signed saturating pack is fine: values are 0..255).
        const __m128i sm_lo = _mm_packus_epi16(_mm256_castsi256_si128(sm16), _mm256_extracti128_si256(sm16, 1));
        const __m128i exp_lo = _mm_packus_epi16(_mm256_castsi256_si128(exp16), _mm256_extracti128_si256(exp16, 1));
        // packus on 256-bit lanes pairs within 128-bit halves; reorder with permute.
        // Using two 128-bit packs above already produces correct lane order for 16 elements.
        _mm_storeu_si128(reinterpret_cast<__m128i*>(sign_mass + i), sm_lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(exp_out + i), exp_lo);
    }
#endif
#if ACT_CODEC_FSE_USE_NEON
    const uint8x16_t v_sign_mask = vdupq_n_u8(0x80u);
    for (; i + 16 <= n; i += 16) {
        const uint8x16x2_t raw = vld2q_u8(reinterpret_cast<const uint8_t*>(data + i));
        const uint8x16_t sm = vbslq_u8(v_sign_mask, raw.val[1], raw.val[0]);
        const uint8x16_t exp = vsriq_n_u8(vshlq_n_u8(raw.val[1], 1), raw.val[0], 7);
        vst1q_u8(sign_mass + i, sm);
        vst1q_u8(exp_out + i, exp);
    }
#endif
    for (; i < n; ++i) {
        const uint16_t v = data[i];
        sign_mass[i] = static_cast<uint8_t>(((v >> 8) & 0x80u) | (v & 0x7Fu));
        exp_out[i] = static_cast<uint8_t>((v >> 7) & 0xFFu);
    }
}

inline void extract_sign_mass_range(const uint16_t* data, size_t n, uint8_t* sign_mass) {
    size_t i = 0;
#if ACT_CODEC_FSE_USE_AVX512
    for (; i + 32 <= n; i += 32) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
        const __m512i lo7 = _mm512_and_si512(v, _mm512_set1_epi16(0x007F));
        const __m512i sign = _mm512_and_si512(v, _mm512_set1_epi16(static_cast<short>(0x8000)));
        const __m512i sm16 = _mm512_or_si512(lo7, _mm512_srli_epi16(sign, 8));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(sign_mass + i), _mm512_cvtepi16_epi8(sm16));
    }
#endif
#if ACT_CODEC_FSE_USE_AVX2
    for (; i + 16 <= n; i += 16) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        const __m256i lo7 = _mm256_and_si256(v, _mm256_set1_epi16(0x007F));
        const __m256i sign = _mm256_and_si256(v, _mm256_set1_epi16(static_cast<short>(0x8000)));
        const __m256i sm16 = _mm256_or_si256(lo7, _mm256_srli_epi16(sign, 8));
        const __m128i sm = _mm_packus_epi16(_mm256_castsi256_si128(sm16), _mm256_extracti128_si256(sm16, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(sign_mass + i), sm);
    }
#endif
#if ACT_CODEC_FSE_USE_NEON
    const uint8x16_t v_sign_mask = vdupq_n_u8(0x80u);
    for (; i + 16 <= n; i += 16) {
        const uint8x16x2_t raw = vld2q_u8(reinterpret_cast<const uint8_t*>(data + i));
        vst1q_u8(sign_mass + i, vbslq_u8(v_sign_mask, raw.val[1], raw.val[0]));
    }
#endif
    for (; i < n; ++i) {
        const uint16_t v = data[i];
        sign_mass[i] = static_cast<uint8_t>(((v >> 8) & 0x80u) | (v & 0x7Fu));
    }
}

inline void merge_bf16_range(const uint8_t* sign_mass, const uint8_t* exp_in, size_t n, uint16_t* out) {
    size_t i = 0;
#if ACT_CODEC_FSE_USE_AVX512
    for (; i + 32 <= n; i += 32) {
        const __m256i sm8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sign_mass + i));
        const __m256i exp8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(exp_in + i));
        const __m512i sm16 = _mm512_cvtepu8_epi16(sm8);
        const __m512i exp16 = _mm512_cvtepu8_epi16(exp8);
        const __m512i mant = _mm512_and_si512(sm16, _mm512_set1_epi16(0x007F));
        const __m512i sign = _mm512_slli_epi16(_mm512_and_si512(sm16, _mm512_set1_epi16(0x0080)), 8);
        const __m512i exp_shifted = _mm512_slli_epi16(exp16, 7);
        _mm512_storeu_si512(reinterpret_cast<void*>(out + i),
                            _mm512_or_si512(sign, _mm512_or_si512(exp_shifted, mant)));
    }
#endif
#if ACT_CODEC_FSE_USE_AVX2
    for (; i + 16 <= n; i += 16) {
        const __m128i sm8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sign_mass + i));
        const __m128i exp8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(exp_in + i));
        const __m256i sm16 = _mm256_cvtepu8_epi16(sm8);
        const __m256i exp16 = _mm256_cvtepu8_epi16(exp8);
        const __m256i mant = _mm256_and_si256(sm16, _mm256_set1_epi16(0x007F));
        const __m256i sign = _mm256_slli_epi16(_mm256_and_si256(sm16, _mm256_set1_epi16(0x0080)), 8);
        const __m256i exp_shifted = _mm256_slli_epi16(exp16, 7);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i),
                            _mm256_or_si256(sign, _mm256_or_si256(exp_shifted, mant)));
    }
#endif
#if ACT_CODEC_FSE_USE_NEON
    for (; i + 16 <= n; i += 16) {
        const uint8x16_t sm = vld1q_u8(sign_mass + i);
        const uint8x16_t exp = vld1q_u8(exp_in + i);
        uint8x16x2_t res;
        res.val[0] = vsliq_n_u8(sm, exp, 7);
        res.val[1] = vsriq_n_u8(sm, exp, 1);
        vst2q_u8(reinterpret_cast<uint8_t*>(out + i), res);
    }
#endif
    for (; i < n; ++i) {
        const uint16_t sm = sign_mass[i];
        const uint16_t exp = exp_in[i];
        out[i] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (exp << 7) | (sm & 0x7Fu));
    }
}

inline void merge_bf16_const_exp(const uint8_t* sign_mass, uint8_t const_exp, size_t n, uint16_t* out) {
    size_t i = 0;
#if ACT_CODEC_FSE_USE_AVX512
    const __m512i v_exp = _mm512_set1_epi16(static_cast<int>(const_exp));
    for (; i + 32 <= n; i += 32) {
        const __m256i sm8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sign_mass + i));
        const __m512i sm16 = _mm512_cvtepu8_epi16(sm8);
        const __m512i mant = _mm512_and_si512(sm16, _mm512_set1_epi16(0x007F));
        const __m512i sign = _mm512_slli_epi16(_mm512_and_si512(sm16, _mm512_set1_epi16(0x0080)), 8);
        const __m512i exp_shifted = _mm512_slli_epi16(v_exp, 7);
        _mm512_storeu_si512(reinterpret_cast<void*>(out + i),
                            _mm512_or_si512(sign, _mm512_or_si512(exp_shifted, mant)));
    }
#endif
#if ACT_CODEC_FSE_USE_AVX2
    const __m256i v_exp = _mm256_set1_epi16(static_cast<int>(const_exp));
    for (; i + 16 <= n; i += 16) {
        const __m128i sm8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sign_mass + i));
        const __m256i sm16 = _mm256_cvtepu8_epi16(sm8);
        const __m256i mant = _mm256_and_si256(sm16, _mm256_set1_epi16(0x007F));
        const __m256i sign = _mm256_slli_epi16(_mm256_and_si256(sm16, _mm256_set1_epi16(0x0080)), 8);
        const __m256i exp_shifted = _mm256_slli_epi16(v_exp, 7);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i),
                            _mm256_or_si256(sign, _mm256_or_si256(exp_shifted, mant)));
    }
#endif
#if ACT_CODEC_FSE_USE_NEON
    const uint8x16_t v_exp = vdupq_n_u8(const_exp);
    for (; i + 16 <= n; i += 16) {
        const uint8x16_t sm = vld1q_u8(sign_mass + i);
        uint8x16x2_t res;
        res.val[0] = vsliq_n_u8(sm, v_exp, 7);
        res.val[1] = vsriq_n_u8(sm, v_exp, 1);
        vst2q_u8(reinterpret_cast<uint8_t*>(out + i), res);
    }
#endif
    const uint16_t exp_shifted = static_cast<uint16_t>(const_exp) << 7;
    for (; i < n; ++i) {
        const uint16_t sm = sign_mass[i];
        out[i] = static_cast<uint16_t>(((sm & 0x80u) << 8) | exp_shifted | (sm & 0x7Fu));
    }
}


struct Bf16RangeCheck {
    bool use_range = false;
    bool allow_zero = false;
    uint8_t lo = 0;
    uint8_t span = 0;
};

inline Bf16RangeCheck analyze_bf16_covered_range(const uint8_t uncovered[256]) {
    Bf16RangeCheck rc;
    int first = -1;
    int last = -1;
    for (int s = 1; s < 256; ++s) {
        if (uncovered[s] == 0) {
            if (first < 0) first = s;
            last = s;
        }
    }
    if (first < 0) return rc;
    for (int s = first; s <= last; ++s) {
        if (uncovered[s] != 0) return rc;
    }
    rc.use_range = true;
    rc.allow_zero = (uncovered[0] == 0);
    rc.lo = static_cast<uint8_t>(first);
    rc.span = static_cast<uint8_t>(last - first);
    return rc;
}

#if ACT_CODEC_FSE_USE_NEON
inline uint8x16_t bf16_exponents_16(const uint16_t* p) {
    return vcombine_u8(vmovn_u16(vshrq_n_u16(vld1q_u16(p), 7)),
                       vmovn_u16(vshrq_n_u16(vld1q_u16(p + 8), 7)));
}

// 0xFF in lanes whose exponent bit is set in the 32-byte uncovered bitmap.
inline uint8x16_t bitmap_uncovered_lanes(uint8x16x2_t bitmap, uint8x16_t bit_lut,
                                         uint8x16_t exp) {
    const uint8x16_t byte_idx = vshrq_n_u8(exp, 3);
    const uint8x16_t bit_idx = vandq_u8(exp, vdupq_n_u8(7));
    const uint8x16_t bm_byte = vqtbl2q_u8(bitmap, byte_idx);
    const uint8x16_t bit_mask = vqtbl1q_u8(bit_lut, bit_idx);
    return vtstq_u8(bm_byte, bit_mask);
}
#endif

inline bool prior_covers_bf16_slice(const uint16_t* data, size_t n, const uint8_t uncovered[256],
                        const Bf16RangeCheck& rc) {
    size_t i = 0;
#if ACT_CODEC_FSE_USE_NEON
    if (!rc.use_range) {
        // Arbitrary (possibly non-contiguous) covered set: 256-bit bitmap + TBL.
        alignas(16) uint8_t bm[32] = {};
        for (int s = 0; s < 256; ++s) {
            if (uncovered[s] != 0) {
                bm[s >> 3] = static_cast<uint8_t>(bm[s >> 3] | static_cast<uint8_t>(1u << (s & 7)));
            }
        }
        uint8x16x2_t bitmap;
        bitmap.val[0] = vld1q_u8(bm);
        bitmap.val[1] = vld1q_u8(bm + 16);
        alignas(16) static const uint8_t kBitMask8[16] = {
            1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0};
        const uint8x16_t bit_lut = vld1q_u8(kBitMask8);
        while (i + 64u <= n) {
            const size_t chunk_end = std::min(n & ~size_t(63), i + 2048u);
            uint8x16_t acc = vdupq_n_u8(0);
            for (; i < chunk_end; i += 64u) {
                const uint8x16_t b0 = bitmap_uncovered_lanes(bitmap, bit_lut, bf16_exponents_16(data + i));
                const uint8x16_t b1 = bitmap_uncovered_lanes(bitmap, bit_lut, bf16_exponents_16(data + i + 16));
                const uint8x16_t b2 = bitmap_uncovered_lanes(bitmap, bit_lut, bf16_exponents_16(data + i + 32));
                const uint8x16_t b3 = bitmap_uncovered_lanes(bitmap, bit_lut, bf16_exponents_16(data + i + 48));
                acc = vorrq_u8(acc, vorrq_u8(vorrq_u8(b0, b1), vorrq_u8(b2, b3)));
            }
            if (vmaxvq_u8(acc) != 0) return false;
        }
        uint8x16_t tail_acc = vdupq_n_u8(0);
        for (; i + 16u <= n; i += 16u) {
            tail_acc = vorrq_u8(tail_acc, bitmap_uncovered_lanes(bitmap, bit_lut, bf16_exponents_16(data + i)));
        }
        if (vmaxvq_u8(tail_acc) != 0) return false;
    } else if (rc.use_range) {
        const uint8x16_t vlo = vdupq_n_u8(rc.lo);
        const uint8x16_t vspan = vdupq_n_u8(rc.span);
        if (rc.allow_zero) {
            while (i + 32u <= n) {
                const size_t chunk_end = std::min(n & ~size_t(31), i + 2048u);
                uint8x16_t acc = vdupq_n_u8(0);
                for (; i < chunk_end; i += 32u) {
                    const uint8x16_t e0 = vcombine_u8(
                        vmovn_u16(vshrq_n_u16(vld1q_u16(data + i + 0), 7)),
                        vmovn_u16(vshrq_n_u16(vld1q_u16(data + i + 8), 7)));
                    const uint8x16_t e1 = vcombine_u8(
                        vmovn_u16(vshrq_n_u16(vld1q_u16(data + i + 16), 7)),
                        vmovn_u16(vshrq_n_u16(vld1q_u16(data + i + 24), 7)));
                    const uint8x16_t b0 = vbicq_u8(vcgtq_u8(vsubq_u8(e0, vlo), vspan), vceqzq_u8(e0));
                    const uint8x16_t b1 = vbicq_u8(vcgtq_u8(vsubq_u8(e1, vlo), vspan), vceqzq_u8(e1));
                    acc = vorrq_u8(acc, vorrq_u8(b0, b1));
                }
                if (vmaxvq_u8(acc) != 0) return false;
            }
        } else {
            while (i + 32u <= n) {
                const size_t chunk_end = std::min(n & ~size_t(31), i + 2048u);
                uint8x16_t acc = vdupq_n_u8(0);
                for (; i < chunk_end; i += 32u) {
                    const uint8x16_t e0 = vcombine_u8(
                        vmovn_u16(vshrq_n_u16(vld1q_u16(data + i + 0), 7)),
                        vmovn_u16(vshrq_n_u16(vld1q_u16(data + i + 8), 7)));
                    const uint8x16_t e1 = vcombine_u8(
                        vmovn_u16(vshrq_n_u16(vld1q_u16(data + i + 16), 7)),
                        vmovn_u16(vshrq_n_u16(vld1q_u16(data + i + 24), 7)));
                    const uint8x16_t b0 = vcgtq_u8(vsubq_u8(e0, vlo), vspan);
                    const uint8x16_t b1 = vcgtq_u8(vsubq_u8(e1, vlo), vspan);
                    acc = vorrq_u8(acc, vorrq_u8(b0, b1));
                }
                if (vmaxvq_u8(acc) != 0) return false;
            }
        }
    }
#else
    (void)rc;
#endif
#if ACT_CODEC_FSE_LITTLE_ENDIAN
    while (i + 8 <= n) {
        const size_t chunk_end = std::min(n & ~size_t(7), i + 2048u);
        uint32_t bad0 = 0, bad1 = 0, bad2 = 0, bad3 = 0;
        for (; i < chunk_end; i += 8) {
            uint64_t w0, w1;
            std::memcpy(&w0, data + i, 8);
            std::memcpy(&w1, data + i + 4, 8);
            bad0 |= uncovered[(w0 >> 7) & 0xFFu];
            bad1 |= uncovered[(w0 >> 23) & 0xFFu];
            bad2 |= uncovered[(w0 >> 39) & 0xFFu];
            bad3 |= uncovered[(w0 >> 55) & 0xFFu];
            bad0 |= uncovered[(w1 >> 7) & 0xFFu];
            bad1 |= uncovered[(w1 >> 23) & 0xFFu];
            bad2 |= uncovered[(w1 >> 39) & 0xFFu];
            bad3 |= uncovered[(w1 >> 55) & 0xFFu];
        }
        if ((bad0 | bad1 | bad2 | bad3) != 0) return false;
    }
#endif
    for (; i < n; ++i) {
        if (uncovered[(data[i] >> 7) & 0xFFu] != 0) return false;
    }
    return true;
}

// Scalar reference histogram (8-way independent uint32_t counters for large inputs).
inline void compute_bf16_exponent_histogram_scalar(const uint16_t* data, size_t n, uint32_t hist[256]) {
    std::memset(hist, 0, sizeof(uint32_t) * 256);
    if (!data || n == 0) return;
    if (n < 512u) {
        for (size_t i = 0; i < n; ++i) ++hist[(data[i] >> 7) & 0xFFu];
        return;
    }
#if ACT_CODEC_FSE_LITTLE_ENDIAN
    if (n >= 8192u) {
        uint32_t h0[256] = {}, h1[256] = {}, h2[256] = {}, h3[256] = {};
        uint32_t h4[256] = {}, h5[256] = {}, h6[256] = {}, h7[256] = {};
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t w0, w1;
            std::memcpy(&w0, data + i, 8);
            std::memcpy(&w1, data + i + 4, 8);
            ++h0[(w0 >> 7) & 0xFFu];
            ++h1[(w0 >> 23) & 0xFFu];
            ++h2[(w0 >> 39) & 0xFFu];
            ++h3[(w0 >> 55) & 0xFFu];
            ++h4[(w1 >> 7) & 0xFFu];
            ++h5[(w1 >> 23) & 0xFFu];
            ++h6[(w1 >> 39) & 0xFFu];
            ++h7[(w1 >> 55) & 0xFFu];
        }
        for (; i < n; ++i) ++h0[(data[i] >> 7) & 0xFFu];
        for (size_t b = 0; b < 256; ++b) {
            hist[b] = h0[b] + h1[b] + h2[b] + h3[b] + h4[b] + h5[b] + h6[b] + h7[b];
        }
        return;
    }
    {
        uint32_t h0[256] = {}, h1[256] = {}, h2[256] = {}, h3[256] = {};
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            uint64_t w;
            std::memcpy(&w, data + i, 8);
            ++h0[(w >> 7) & 0xFFu];
            ++h1[(w >> 23) & 0xFFu];
            ++h2[(w >> 39) & 0xFFu];
            ++h3[(w >> 55) & 0xFFu];
        }
        for (; i < n; ++i) ++h0[(data[i] >> 7) & 0xFFu];
        for (size_t b = 0; b < 256; ++b) hist[b] = h0[b] + h1[b] + h2[b] + h3[b];
        return;
    }
#else
    uint32_t h0[256] = {}, h1[256] = {}, h2[256] = {}, h3[256] = {};
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        ++h0[(data[i] >> 7) & 0xFFu];
        ++h1[(data[i + 1] >> 7) & 0xFFu];
        ++h2[(data[i + 2] >> 7) & 0xFFu];
        ++h3[(data[i + 3] >> 7) & 0xFFu];
    }
    for (; i < n; ++i) ++h0[(data[i] >> 7) & 0xFFu];
    for (size_t b = 0; b < 256; ++b) hist[b] = h0[b] + h1[b] + h2[b] + h3[b];
#endif
}


#if ACT_CODEC_FSE_USE_NEON && ACT_CODEC_FSE_LITTLE_ENDIAN
// BF16 exponent histogram: 12-bin narrow window counted with NEON cmeq + sub,
// out-of-window elements compacted and counted with scalar adds.
// All tunables below are provisional (prototype values from Apple M5; pending a
// Kunpeng-920 sweep). Override any of them with -DACT_CODEC_BF16_HIST_<NAME>=<value>.
#if defined(__APPLE__)
// Apple arm64 (provisional).
#define ACT_CODEC_BF16_HIST_DEF_MIN_ELEMS 8192
#define ACT_CODEC_BF16_HIST_DEF_SAMPLE_ELEMS 1024
#define ACT_CODEC_BF16_HIST_DEF_MAX_OUTLIER_PCT 5
#define ACT_CODEC_BF16_HIST_DEF_ABORT_OUTLIER_PCT 25
#define ACT_CODEC_BF16_HIST_DEF_FLUSH_VECS 192
#else
// Kunpeng-920 and other AArch64 (provisional, untested on target).
#define ACT_CODEC_BF16_HIST_DEF_MIN_ELEMS 8192
#define ACT_CODEC_BF16_HIST_DEF_SAMPLE_ELEMS 1024
#define ACT_CODEC_BF16_HIST_DEF_MAX_OUTLIER_PCT 5
#define ACT_CODEC_BF16_HIST_DEF_ABORT_OUTLIER_PCT 25
#define ACT_CODEC_BF16_HIST_DEF_FLUSH_VECS 192
#endif
// Minimum input elements for the NEON window path.
#ifndef ACT_CODEC_BF16_HIST_MIN_ELEMS
#define ACT_CODEC_BF16_HIST_MIN_ELEMS ACT_CODEC_BF16_HIST_DEF_MIN_ELEMS
#endif
// Elements sampled (8 slices spread over the input) to pick the window.
#ifndef ACT_CODEC_BF16_HIST_SAMPLE_ELEMS
#define ACT_CODEC_BF16_HIST_SAMPLE_ELEMS ACT_CODEC_BF16_HIST_DEF_SAMPLE_ELEMS
#endif
// Sampled out-of-window percentage above which the scalar path is used.
#ifndef ACT_CODEC_BF16_HIST_MAX_OUTLIER_PCT
#define ACT_CODEC_BF16_HIST_MAX_OUTLIER_PCT ACT_CODEC_BF16_HIST_DEF_MAX_OUTLIER_PCT
#endif
// Observed out-of-window percentage of one flush block above which the rest of
// the input is handed to the scalar path (guards against an unrepresentative sample).
#ifndef ACT_CODEC_BF16_HIST_ABORT_OUTLIER_PCT
#define ACT_CODEC_BF16_HIST_ABORT_OUTLIER_PCT ACT_CODEC_BF16_HIST_DEF_ABORT_OUTLIER_PCT
#endif
// 16-element vectors per u8 accumulation block. Each lane gains at most 1 per
// vector, so this must stay <= 255.
#ifndef ACT_CODEC_BF16_HIST_FLUSH_VECS
#define ACT_CODEC_BF16_HIST_FLUSH_VECS ACT_CODEC_BF16_HIST_DEF_FLUSH_VECS
#endif

namespace {

constexpr uint32_t kHistWin = 12;
constexpr size_t kHistMinElems = static_cast<size_t>(ACT_CODEC_BF16_HIST_MIN_ELEMS);
constexpr size_t kHistSampleElems = static_cast<size_t>(ACT_CODEC_BF16_HIST_SAMPLE_ELEMS);
constexpr uint32_t kHistMaxOutlierPct = static_cast<uint32_t>(ACT_CODEC_BF16_HIST_MAX_OUTLIER_PCT);
constexpr uint32_t kHistAbortOutlierPct = static_cast<uint32_t>(ACT_CODEC_BF16_HIST_ABORT_OUTLIER_PCT);
constexpr size_t kHistFlushVecs = static_cast<size_t>(ACT_CODEC_BF16_HIST_FLUSH_VECS);
static_assert(kHistFlushVecs >= 2 && kHistFlushVecs <= 255, "u8 histogram accumulator would overflow");
static_assert(kHistSampleElems >= 64 && kHistSampleElems % 8 == 0, "sample size must be a multiple of 8");
static_assert(kHistMaxOutlierPct <= 100 && kHistAbortOutlierPct <= 100, "percentages must be <= 100");

struct HistCompactTables {
    uint8_t idx[256][8];
    uint8_t pop[256];
};
constexpr HistCompactTables make_hist_compact_tables() {
    HistCompactTables t{};
    for (uint32_t m = 0; m < 256; ++m) {
        uint8_t k = 0;
        for (uint8_t j = 0; j < 8; ++j) {
            if ((m >> j) & 1u) t.idx[m][k++] = j;
        }
        t.pop[m] = k;
    }
    return t;
}
alignas(64) constexpr HistCompactTables kHistCompact = make_hist_compact_tables();
alignas(16) constexpr uint8_t kHistBitWeights[16] = {
    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
};

inline uint8x16_t hist_load16(const uint16_t* p) {
    return vshrn_high_n_u16(vshrn_n_u16(vld1q_u16(p), 7), vld1q_u16(p + 8), 7);
}

inline uint8_t* hist_compact8(uint8_t* out, uint8x8_t v, uint32_t m) {
    vst1_u8(out, vtbl1_u8(v, vld1_u8(kHistCompact.idx[m])));
    return out + kHistCompact.pop[m];
}

// Counts into the zeroed hist[] and returns how many leading elements were
// counted: 0 when the window does not fit, n on full success, or a prefix when a
// block showed too many outliers.
size_t hist_window12_neon(const uint16_t* data, size_t n, uint32_t hist[256]) {
    constexpr size_t kSlices = 8;
    constexpr size_t kSlice = kHistSampleElems / kSlices;
    uint32_t s0[256] = {}, s1[256] = {};
    for (size_t s = 0; s < kSlices; ++s) {
        const uint16_t* p = data + (n - kSlice) / (kSlices - 1) * s;
        size_t j = 0;
        for (; j + 2 <= kSlice; j += 2) {
            ++s0[(p[j] >> 7) & 0xFFu];
            ++s1[(p[j + 1] >> 7) & 0xFFu];
        }
        if (j < kSlice) ++s0[(p[j] >> 7) & 0xFFu];
    }
    uint32_t sample[256];
    for (uint32_t b = 0; b < 256; ++b) sample[b] = s0[b] + s1[b];

    uint32_t cover = 0;
    for (uint32_t k = 0; k < kHistWin; ++k) cover += sample[k];
    uint32_t best = cover, lo = 0;
    for (uint32_t k = kHistWin; k < 256; ++k) {
        cover += sample[k];
        cover -= sample[k - kHistWin];
        if (cover > best) { best = cover; lo = k - kHistWin + 1; }
    }
    if (static_cast<uint64_t>(kHistSampleElems - best) * 100u >
        static_cast<uint64_t>(kHistSampleElems) * kHistMaxOutlierPct) {
        return 0;
    }

    const uint8x16_t vlo = vdupq_n_u8(static_cast<uint8_t>(lo));
    const uint8x16_t vlast = vdupq_n_u8(static_cast<uint8_t>(kHistWin - 1));
    const uint8x16_t c0 = vdupq_n_u8(0), c1 = vdupq_n_u8(1), c2 = vdupq_n_u8(2), c3 = vdupq_n_u8(3);
    const uint8x16_t c4 = vdupq_n_u8(4), c5 = vdupq_n_u8(5), c6 = vdupq_n_u8(6), c7 = vdupq_n_u8(7);
    const uint8x16_t c8 = vdupq_n_u8(8);
    const uint8x16_t bw = vld1q_u8(kHistBitWeights);

    alignas(16) uint8_t outliers[kHistFlushVecs * 16 + 8];
    uint32_t total[kHistWin] = {};
    uint32_t o0[256] = {}, o1[256] = {};
    const size_t nvec = n / 16;
    size_t s = 0;
#define ACT_CODEC_HIST_ACC(a, v, c) a = vsubq_u8(a, vceqq_u8(v, c))
#define ACT_CODEC_HIST_ACC12(r)                                                     \
    do {                                                                            \
        const uint8x16_t hi_ = vsubq_u8((r), c8);                                   \
        ACT_CODEC_HIST_ACC(a0, (r), c0);  ACT_CODEC_HIST_ACC(a1, (r), c1);          \
        ACT_CODEC_HIST_ACC(a2, (r), c2);  ACT_CODEC_HIST_ACC(a3, (r), c3);          \
        ACT_CODEC_HIST_ACC(a4, (r), c4);  ACT_CODEC_HIST_ACC(a5, (r), c5);          \
        ACT_CODEC_HIST_ACC(a6, (r), c6);  ACT_CODEC_HIST_ACC(a7, (r), c7);          \
        ACT_CODEC_HIST_ACC(a8, hi_, c0);  ACT_CODEC_HIST_ACC(a9, hi_, c1);          \
        ACT_CODEC_HIST_ACC(a10, hi_, c2); ACT_CODEC_HIST_ACC(a11, hi_, c3);         \
    } while (0)
    while (s < nvec) {
        const size_t e = std::min(nvec, s + kHistFlushVecs);
        uint8x16_t a0 = c0, a1 = c0, a2 = c0, a3 = c0, a4 = c0, a5 = c0;
        uint8x16_t a6 = c0, a7 = c0, a8 = c0, a9 = c0, a10 = c0, a11 = c0;
        uint8_t* op = outliers;
        size_t v = s;
        for (; v + 2 <= e; v += 2) {
            const uint16_t* p = data + v * 16;
            const uint8x16_t x0 = hist_load16(p), x1 = hist_load16(p + 16);
            const uint8x16_t r0 = vsubq_u8(x0, vlo), r1 = vsubq_u8(x1, vlo);
            ACT_CODEC_HIST_ACC12(r0);
            ACT_CODEC_HIST_ACC12(r1);
            if (__builtin_expect(vmaxvq_u8(vmaxq_u8(r0, r1)) >= kHistWin, 0)) {
                const uint8x16_t m0 = vandq_u8(vcgtq_u8(r0, vlast), bw);
                const uint8x16_t m1 = vandq_u8(vcgtq_u8(r1, vlast), bw);
                const uint8x16_t q1 = vpaddq_u8(m0, m1);
                const uint8x16_t q2 = vpaddq_u8(q1, q1);
                const uint8x16_t q3 = vpaddq_u8(q2, q2);
                const uint32_t masks = vgetq_lane_u32(vreinterpretq_u32_u8(q3), 0);
                op = hist_compact8(op, vget_low_u8(x0), masks & 0xFFu);
                op = hist_compact8(op, vget_high_u8(x0), (masks >> 8) & 0xFFu);
                op = hist_compact8(op, vget_low_u8(x1), (masks >> 16) & 0xFFu);
                op = hist_compact8(op, vget_high_u8(x1), masks >> 24);
            }
        }
        if (v < e) {
            const uint8x16_t x = hist_load16(data + v * 16);
            const uint8x16_t r = vsubq_u8(x, vlo);
            ACT_CODEC_HIST_ACC12(r);
            const uint8x16_t m = vandq_u8(vcgtq_u8(r, vlast), bw);
            op = hist_compact8(op, vget_low_u8(x), vaddv_u8(vget_low_u8(m)));
            op = hist_compact8(op, vget_high_u8(x), vaddv_u8(vget_high_u8(m)));
        }
        const uint8x16_t acc[kHistWin] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11};
        for (uint32_t k = 0; k < kHistWin; ++k) total[k] += vaddlvq_u8(acc[k]);
        const size_t nout = static_cast<size_t>(op - outliers);
        size_t x = 0;
        for (; x + 2 <= nout; x += 2) {
            ++o0[outliers[x]];
            ++o1[outliers[x + 1]];
        }
        if (x < nout) ++o0[outliers[x]];
        const size_t block = (e - s) * 16;
        s = e;
        if (static_cast<uint64_t>(nout) * 100u > static_cast<uint64_t>(block) * kHistAbortOutlierPct &&
            s < nvec) {
            break;
        }
    }
#undef ACT_CODEC_HIST_ACC12
#undef ACT_CODEC_HIST_ACC
    for (uint32_t b = 0; b < 256; ++b) hist[b] = o0[b] + o1[b];
    for (uint32_t k = 0; k < kHistWin; ++k) hist[lo + k] += total[k];
    if (s < nvec) return s * 16;
    for (size_t i = nvec * 16; i < n; ++i) ++hist[(data[i] >> 7) & 0xFFu];
    return n;
}

}  // namespace
#endif

inline void compute_bf16_exponent_histogram(const uint16_t* data, size_t n, uint32_t hist[256]) {
#if ACT_CODEC_FSE_USE_NEON && ACT_CODEC_FSE_LITTLE_ENDIAN
    if (data && n >= kHistMinElems && n >= kHistSampleElems) {
        const size_t done = hist_window12_neon(data, n, hist);
        if (done == n) return;
        if (done != 0) {
            uint32_t rest[256];
            compute_bf16_exponent_histogram_scalar(data + done, n - done, rest);
            for (uint32_t b = 0; b < 256; ++b) hist[b] += rest[b];
            return;
        }
    }
#endif
    compute_bf16_exponent_histogram_scalar(data, n, hist);
}


inline bool prior_covers_fp8_slice(const uint8_t* data, size_t n, bool is_e4m3, const uint8_t uncovered[32]) {
    size_t i = 0;
#if ACT_CODEC_FSE_USE_NEON
    if (is_e4m3) {
        const uint8x16_t lut = vld1q_u8(uncovered);
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        while (i + 64u <= n) {
            const size_t chunk_end = std::min(n & ~size_t(63), i + 4096u);
            uint8x16_t acc = vdupq_n_u8(0);
            for (; i < chunk_end; i += 64u) {
                const uint8x16_t e0 = vandq_u8(vshrq_n_u8(vld1q_u8(data + i + 0), 3), mask0f);
                const uint8x16_t e1 = vandq_u8(vshrq_n_u8(vld1q_u8(data + i + 16), 3), mask0f);
                const uint8x16_t e2 = vandq_u8(vshrq_n_u8(vld1q_u8(data + i + 32), 3), mask0f);
                const uint8x16_t e3 = vandq_u8(vshrq_n_u8(vld1q_u8(data + i + 48), 3), mask0f);
                acc = vorrq_u8(acc, vqtbl1q_u8(lut, e0));
                acc = vorrq_u8(acc, vqtbl1q_u8(lut, e1));
                acc = vorrq_u8(acc, vqtbl1q_u8(lut, e2));
                acc = vorrq_u8(acc, vqtbl1q_u8(lut, e3));
            }
            if (vmaxvq_u8(acc) != 0) return false;
        }
        uint8x16_t tail_acc = vdupq_n_u8(0);
        for (; i + 16u <= n; i += 16u) {
            const uint8x16_t e = vandq_u8(vshrq_n_u8(vld1q_u8(data + i), 3), mask0f);
            tail_acc = vorrq_u8(tail_acc, vqtbl1q_u8(lut, e));
        }
        if (vmaxvq_u8(tail_acc) != 0) return false;
    } else {
        uint8x16x2_t lut2;
        lut2.val[0] = vld1q_u8(uncovered);
        lut2.val[1] = vld1q_u8(uncovered + 16);
        const uint8x16_t mask1f = vdupq_n_u8(0x1Fu);
        while (i + 64u <= n) {
            const size_t chunk_end = std::min(n & ~size_t(63), i + 4096u);
            uint8x16_t acc = vdupq_n_u8(0);
            for (; i < chunk_end; i += 64u) {
                const uint8x16_t e0 = vandq_u8(vshrq_n_u8(vld1q_u8(data + i + 0), 2), mask1f);
                const uint8x16_t e1 = vandq_u8(vshrq_n_u8(vld1q_u8(data + i + 16), 2), mask1f);
                const uint8x16_t e2 = vandq_u8(vshrq_n_u8(vld1q_u8(data + i + 32), 2), mask1f);
                const uint8x16_t e3 = vandq_u8(vshrq_n_u8(vld1q_u8(data + i + 48), 2), mask1f);
                acc = vorrq_u8(acc, vqtbl2q_u8(lut2, e0));
                acc = vorrq_u8(acc, vqtbl2q_u8(lut2, e1));
                acc = vorrq_u8(acc, vqtbl2q_u8(lut2, e2));
                acc = vorrq_u8(acc, vqtbl2q_u8(lut2, e3));
            }
            if (vmaxvq_u8(acc) != 0) return false;
        }
        uint8x16_t tail_acc = vdupq_n_u8(0);
        for (; i + 16u <= n; i += 16u) {
            const uint8x16_t e = vandq_u8(vshrq_n_u8(vld1q_u8(data + i), 2), mask1f);
            tail_acc = vorrq_u8(tail_acc, vqtbl2q_u8(lut2, e));
        }
        if (vmaxvq_u8(tail_acc) != 0) return false;
    }
#endif
    if (is_e4m3) {
        while (i + 8u <= n) {
            const size_t chunk_end = std::min(n & ~size_t(7), i + 4096u);
            uint32_t bad = 0;
            for (; i < chunk_end; i += 8u) {
                uint64_t w;
                std::memcpy(&w, data + i, 8);
                bad |= uncovered[(w >> 3) & 0x0Fu];
                bad |= uncovered[(w >> 11) & 0x0Fu];
                bad |= uncovered[(w >> 19) & 0x0Fu];
                bad |= uncovered[(w >> 27) & 0x0Fu];
                bad |= uncovered[(w >> 35) & 0x0Fu];
                bad |= uncovered[(w >> 43) & 0x0Fu];
                bad |= uncovered[(w >> 51) & 0x0Fu];
                bad |= uncovered[(w >> 59) & 0x0Fu];
            }
            if (bad != 0) return false;
        }
        for (; i < n; ++i) {
            if (uncovered[(data[i] >> 3) & 0x0Fu] != 0) return false;
        }
    } else {
        while (i + 8u <= n) {
            const size_t chunk_end = std::min(n & ~size_t(7), i + 4096u);
            uint32_t bad = 0;
            for (; i < chunk_end; i += 8u) {
                uint64_t w;
                std::memcpy(&w, data + i, 8);
                bad |= uncovered[(w >> 2) & 0x1Fu];
                bad |= uncovered[(w >> 10) & 0x1Fu];
                bad |= uncovered[(w >> 18) & 0x1Fu];
                bad |= uncovered[(w >> 26) & 0x1Fu];
                bad |= uncovered[(w >> 34) & 0x1Fu];
                bad |= uncovered[(w >> 42) & 0x1Fu];
                bad |= uncovered[(w >> 50) & 0x1Fu];
                bad |= uncovered[(w >> 58) & 0x1Fu];
            }
            if (bad != 0) return false;
        }
        for (; i < n; ++i) {
            if (uncovered[(data[i] >> 2) & 0x1Fu] != 0) return false;
        }
    }
    return true;
}


inline void compute_fp8_exponent_histogram(const uint8_t* data, size_t n, bool is_e4m3, uint32_t hist[32]) {
    std::memset(hist, 0, sizeof(uint32_t) * 32);
    if (!data || n == 0) return;
    if (is_e4m3) {
        if (n >= 4096u) {
            // 2-byte pair histogram (256 bins x 8 ways = 8 KiB, L1d resident)
            uint32_t h0[256] = {0}, h1[256] = {0}, h2[256] = {0}, h3[256] = {0};
            uint32_t h4[256] = {0}, h5[256] = {0}, h6[256] = {0}, h7[256] = {0};
            size_t i = 0;
            for (; i + 16u <= n; i += 16u) {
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
        for (; i + 8u <= n; i += 8u) {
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
        if (n >= 16384u) {
            // 2-byte pair histogram (1024 bins x 4 ways = 16 KiB, L1d resident)
            uint32_t h0[1024] = {0}, h1[1024] = {0}, h2[1024] = {0}, h3[1024] = {0};
            size_t i = 0;
            for (; i + 16u <= n; i += 16u) {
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
        for (; i + 8u <= n; i += 8u) {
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


}  // namespace fse_detail
}  // namespace act_codec
