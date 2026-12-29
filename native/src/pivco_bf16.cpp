#include "act_codec/pivco_bf16.hpp"
#include "detail/worker_pool.hpp"

#include "pivco_huffman.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <chrono>
#include <mutex>
#include <functional>
#include <condition_variable>
#include <thread>
#include <vector>
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#include <immintrin.h> /* _mm_pause */
#endif

extern "C" {
const char* pivco_prims_name(void);
int pivco_prims_select(const char* name);
}

#if defined(ACT_CODEC_FORCE_SCALAR)
#define ACT_CODEC_USE_AVX512 0
#define ACT_CODEC_USE_AVX2 0
#define ACT_CODEC_USE_SSSE3 0
#define ACT_CODEC_USE_NEON 0
#elif defined(__AVX512BW__)
#define ACT_CODEC_USE_AVX512 1
#define ACT_CODEC_USE_AVX2 1
#define ACT_CODEC_USE_SSSE3 0
#define ACT_CODEC_USE_NEON 0
#include <immintrin.h>
#elif defined(__AVX2__)
#define ACT_CODEC_USE_AVX512 0
#define ACT_CODEC_USE_AVX2 1
#define ACT_CODEC_USE_SSSE3 0
#define ACT_CODEC_USE_NEON 0
#include <immintrin.h>
#elif defined(__SSSE3__)
#define ACT_CODEC_USE_AVX512 0
#define ACT_CODEC_USE_AVX2 0
#define ACT_CODEC_USE_SSSE3 1
#define ACT_CODEC_USE_NEON 0
#include <tmmintrin.h>
#elif defined(__aarch64__)
#define ACT_CODEC_USE_AVX512 0
#define ACT_CODEC_USE_AVX2 0
#define ACT_CODEC_USE_SSSE3 0
#define ACT_CODEC_USE_NEON 1
#include <arm_neon.h>
#else
#define ACT_CODEC_USE_AVX512 0
#define ACT_CODEC_USE_AVX2 0
#define ACT_CODEC_USE_SSSE3 0
#define ACT_CODEC_USE_NEON 0
#endif

#if (defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)) || \
    defined(__aarch64__) || defined(__x86_64__) || defined(_M_X64) || defined(_M_ARM64) || defined(__i386__)
#define ACT_CODEC_LITTLE_ENDIAN 1
#else
#define ACT_CODEC_LITTLE_ENDIAN 0
#endif

namespace act_codec {
namespace pivco_bf16 {
namespace {

#include "detail/parallel_threshold.hpp"
// Compared against n * sizeof(uint16_t).

constexpr char kMagic[4] = {'P', 'B', 'F', '1'};
constexpr size_t kHeaderSize = 20;

inline void write_u16_le(uint8_t* dst, uint16_t v) {
#if ACT_CODEC_LITTLE_ENDIAN
    std::memcpy(dst, &v, 2);
#else
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
#endif
}

inline void write_u32_le(uint8_t* dst, uint32_t v) {
#if ACT_CODEC_LITTLE_ENDIAN
    std::memcpy(dst, &v, 4);
#else
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
#endif
}

inline uint16_t read_u16_le(const uint8_t* src) {
#if ACT_CODEC_LITTLE_ENDIAN
    uint16_t v = 0;
    std::memcpy(&v, src, 2);
    return v;
#else
    return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
#endif
}

inline uint32_t read_u32_le(const uint8_t* src) {
#if ACT_CODEC_LITTLE_ENDIAN
    uint32_t v = 0;
    std::memcpy(&v, src, 4);
    return v;
#else
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
#endif
}

inline uint32_t normalize_block_size(uint32_t requested) {
    // Respect both the PBF1 wire max and the compile-time PivCo single-block cap.
    const uint32_t pivco_cap = static_cast<uint32_t>(PIVCO_BLOCK_SIZE);
    const uint32_t hard_cap = std::min(kMaxBlockSize, pivco_cap);
    if (requested == 0) return std::min(kDefaultBlockSize, hard_cap);
    return std::min(requested, hard_cap);
}

inline pivco_cfg_t make_pivco_cfg() {
    pivco_cfg_t cfg = pivco_cfg_default;
    cfg.tree_mode = PIVCO_TREE_MODE_OPTIMIZED;
    cfg.effort = PIVCO_EFFORT_PLAIN;
    cfg.fse_enabled = 0;
    cfg.fse_static_enabled = 0;
    cfg.flat_layout = PIVCO_FLAT_VERTICAL;
    cfg.krt = 0;
    return cfg;
}

struct EncoderDeleter {
    void operator()(pivco_encoder_t* e) const { if (e) pivco_encoder_free(e); }
};
struct DecoderDeleter {
    void operator()(pivco_decoder_t* d) const { if (d) pivco_decoder_free(d); }
};


struct MtSegmentProfile {
    // Additive across calls when sink stays set; also stores last-call snapshots.
    uint64_t hist_ns = 0;
    uint64_t prior_or_table_ns = 0;
    uint64_t thread_create_ns = 0;   // std::thread construction only
    uint64_t parallel_wall_ns = 0;   // spawn..join wall (includes work + join wait)
    uint64_t serial_block_wall_ns = 0;
    uint64_t block_cpu_ns = 0;       // sum of per-block wall across workers
    uint64_t block_alloc_ns = 0;     // sum of per-block output buffer alloc/resize
    uint64_t pivco_codec_ns = 0;     // sum of pivco_encode / pivco_decode
    uint64_t split_or_merge_ns = 0;  // sum of split_bf16 / merge_bf16
    uint64_t concat_ns = 0;
    uint32_t num_blocks = 0;
    uint32_t workers = 0;
    uint32_t calls = 0;
};

thread_local MtSegmentProfile* g_mt_profile = nullptr;

inline uint64_t steady_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

pivco_encoder_t* tls_encoder() {
    thread_local std::unique_ptr<pivco_encoder_t, EncoderDeleter> enc(pivco_encoder_create());
    return enc.get();
}
pivco_decoder_t* tls_decoder() {
    thread_local std::unique_ptr<pivco_decoder_t, DecoderDeleter> dec(pivco_decoder_create());
    return dec.get();
}


using detail::WorkerScratch;
using detail::tls_worker_scratch;
using detail::WorkerPool;
using detail::get_worker_pool;

void split_bf16_range(const uint16_t* data, size_t n, uint8_t* sign_mass, uint8_t* exp_out) {
    size_t i = 0;
#if ACT_CODEC_USE_AVX512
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
#if ACT_CODEC_USE_AVX2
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
#if ACT_CODEC_USE_NEON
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

void extract_sign_mass_range(const uint16_t* data, size_t n, uint8_t* sign_mass) {
    size_t i = 0;
#if ACT_CODEC_USE_AVX512
    for (; i + 32 <= n; i += 32) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
        const __m512i lo7 = _mm512_and_si512(v, _mm512_set1_epi16(0x007F));
        const __m512i sign = _mm512_and_si512(v, _mm512_set1_epi16(static_cast<short>(0x8000)));
        const __m512i sm16 = _mm512_or_si512(lo7, _mm512_srli_epi16(sign, 8));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(sign_mass + i), _mm512_cvtepi16_epi8(sm16));
    }
#endif
#if ACT_CODEC_USE_AVX2
    for (; i + 16 <= n; i += 16) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        const __m256i lo7 = _mm256_and_si256(v, _mm256_set1_epi16(0x007F));
        const __m256i sign = _mm256_and_si256(v, _mm256_set1_epi16(static_cast<short>(0x8000)));
        const __m256i sm16 = _mm256_or_si256(lo7, _mm256_srli_epi16(sign, 8));
        const __m128i sm = _mm_packus_epi16(_mm256_castsi256_si128(sm16), _mm256_extracti128_si256(sm16, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(sign_mass + i), sm);
    }
#endif
#if ACT_CODEC_USE_NEON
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

void merge_bf16_range(const uint8_t* sign_mass, const uint8_t* exp_in, size_t n, uint16_t* out) {
    size_t i = 0;
#if ACT_CODEC_USE_AVX512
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
#if ACT_CODEC_USE_AVX2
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
#if ACT_CODEC_USE_NEON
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

void merge_bf16_const_exp(const uint8_t* sign_mass, uint8_t const_exp, size_t n, uint16_t* out) {
    size_t i = 0;
#if ACT_CODEC_USE_AVX512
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
#if ACT_CODEC_USE_AVX2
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
#if ACT_CODEC_USE_NEON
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

void write_header(uint8_t* dst, uint8_t flags, uint8_t codebook_version, uint8_t single_exp,
                  uint32_t num_elements, uint32_t block_size, uint32_t num_blocks) {
    std::memcpy(dst, kMagic, 4);
    dst[4] = kWireVersion;
    dst[5] = flags;
    dst[6] = codebook_version;
    dst[7] = single_exp;
    write_u32_le(dst + 8, num_elements);
    write_u32_le(dst + 12, block_size);
    write_u32_le(dst + 16, num_blocks);
}

void write_raw_fallback(const uint16_t* data, size_t n, uint8_t codebook_version,
                        uint32_t block_size, std::vector<uint8_t>& out) {
    out.resize(kHeaderSize + n * 2);
    write_header(out.data(), kFlagRawFallback, codebook_version, 0,
                 static_cast<uint32_t>(n), block_size, 0);
    uint8_t* payload = out.data() + kHeaderSize;
#if ACT_CODEC_LITTLE_ENDIAN
    if (n > 0) std::memcpy(payload, data, n * 2);
#else
    for (size_t i = 0; i < n; ++i) write_u16_le(payload + i * 2, data[i]);
#endif
}

bool prior_covers_histogram(const Prior& p, const uint32_t hist[256]) {
    if (p.num_symbols == 0) return false;
    if (p.num_symbols == 1) {
        for (size_t s = 0; s < 256; ++s) {
            if (hist[s] > 0 && static_cast<uint8_t>(s) != p.single_exp) return false;
        }
        return true;
    }
    for (size_t s = 0; s < 256; ++s) {
        if (hist[s] > 0 && p.code_lens[s] == 0) return false;
    }
    return true;
}

bool prior_covers_all_256(const Prior& p) {
    if (p.num_symbols < 256) return false;
    for (size_t s = 0; s < 256; ++s) {
        if (p.code_lens[s] == 0) return false;
    }
    return true;
}

struct Bf16RangeCheck {
    bool use_range = false;
    bool allow_zero = false;
    uint8_t lo = 0;
    uint8_t span = 0;
};

Bf16RangeCheck analyze_bf16_covered_range(const uint8_t uncovered[256]) {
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

#if ACT_CODEC_USE_NEON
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

bool prior_covers_slice(const uint16_t* data, size_t n, const uint8_t uncovered[256],
                        const Bf16RangeCheck& rc) {
    size_t i = 0;
#if ACT_CODEC_USE_NEON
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
#if ACT_CODEC_LITTLE_ENDIAN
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

bool prior_covers_data_parallel(const uint16_t* data, size_t n, const Prior& p,
                                size_t requested_workers, WorkerPool* pool,
                                std::unique_lock<std::mutex>* lease) {
    if (p.num_symbols == 0) return false;
    if (prior_covers_all_256(p)) return true;

    uint8_t uncovered[256];
    if (p.num_symbols == 1) {
        std::memset(uncovered, 1, 256);
        uncovered[p.single_exp] = 0;
    } else {
        for (size_t s = 0; s < 256; ++s) {
            uncovered[s] = (p.code_lens[s] == 0) ? 1u : 0u;
        }
    }
    const Bf16RangeCheck rc = analyze_bf16_covered_range(uncovered);

    if (requested_workers <= 1 || n * sizeof(uint16_t) < kParallelMinInputBytes || !pool || !lease) {
        return prior_covers_slice(data, n, uncovered, rc);
    }
    const size_t workers = std::min(requested_workers, pool->max_workers());
    if (workers <= 1) {
        return prior_covers_slice(data, n, uncovered, rc);
    }

    std::atomic<bool> ok{true};
    pool->run_unlocked(*lease, workers, [&](size_t tid, WorkerScratch&) {
        const size_t s0 = (n * tid) / workers;
        const size_t s1 = (n * (tid + 1)) / workers;
        if (!ok.load(std::memory_order_relaxed)) return;
        if (!prior_covers_slice(data + s0, s1 - s0, uncovered, rc)) {
            ok.store(false, std::memory_order_relaxed);
        }
    });
    return ok.load(std::memory_order_relaxed);
}

void compute_exponent_histogram_parallel(const uint16_t* data, size_t n, uint32_t hist[256],
                                         size_t requested_workers, WorkerPool* pool,
                                         std::unique_lock<std::mutex>* lease) {
    if (requested_workers <= 1 || n * sizeof(uint16_t) < kParallelMinInputBytes || !pool || !lease) {
        compute_exponent_histogram(data, n, hist);
        return;
    }
    const size_t workers = std::min(requested_workers, pool->max_workers());
    if (workers <= 1) {
        compute_exponent_histogram(data, n, hist);
        return;
    }
    struct alignas(64) LocalHist {
        uint32_t bins[256];
    };
    LocalHist stack_locals[16];
    std::vector<LocalHist> heap_locals;
    LocalHist* locals = stack_locals;
    if (workers > 16) {
        heap_locals.resize(workers);
        locals = heap_locals.data();
    }
    pool->run_unlocked(*lease, workers, [&](size_t tid, WorkerScratch&) {
        const size_t s0 = (n * tid) / workers;
        const size_t s1 = (n * (tid + 1)) / workers;
        compute_exponent_histogram(data + s0, s1 - s0, locals[tid].bins);
    });
    std::memcpy(hist, locals[0].bins, sizeof(uint32_t) * 256);
    for (size_t w = 1; w < workers; ++w) {
        for (size_t b = 0; b < 256; ++b) {
            hist[b] += locals[w].bins[b];
        }
    }
}

Prior fit_prior_from_histogram(const uint32_t hist[256], uint8_t codebook_version) {
    Prior p;
    p.codebook_version = codebook_version;
    uint64_t freq[256] = {};
    uint16_t used = 0;
    uint8_t last_sym = 0;
    for (size_t s = 0; s < 256; ++s) {
        freq[s] = hist[s];
        if (hist[s] > 0) { ++used; last_sym = static_cast<uint8_t>(s); }
    }
    p.num_symbols = used;
    if (used == 0) return p;
    if (used == 1) {
        p.single_exp = last_sym;
        p.code_lens[last_sym] = 1;
        return p;
    }
    const pivco_cfg_t cfg = make_pivco_cfg();
    pivco_table_t table{};
    if (pivco_build_table(&cfg, freq, &table) != PIVCO_OK) {
        p.num_symbols = 0;
        return p;
    }
    std::memcpy(p.code_lens, table.code_len, 256);
    return p;
}

void encode_impl(const uint16_t* data, size_t n, std::vector<uint8_t>& out, size_t num_threads,
                 const EncodeOptions& opts, const Prior* prior) {
    MtSegmentProfile* prof = g_mt_profile;
    const uint32_t block_size = normalize_block_size(opts.block_size);
    if (n == 0) {
        out.resize(kHeaderSize);
        write_header(out.data(), 0, opts.codebook_version, 0, 0, block_size, 0);
        return;
    }
    if (n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        out.clear();
        return;
    }

    size_t requested_workers = num_threads;
    if (requested_workers == 0) requested_workers = std::max<size_t>(1, std::thread::hardware_concurrency());

    // Acquire a single cross-wave pool lease lazily only when multiple workers will run.
    WorkerPool* pool_ptr = nullptr;
    std::unique_lock<std::mutex> lease;
    auto ensure_lease = [&]() -> WorkerPool& {
        if (!pool_ptr) {
            pool_ptr = &get_worker_pool();
            lease = pool_ptr->acquire();
        }
        return *pool_ptr;
    };

    uint64_t t0 = prof ? steady_ns() : 0;
    Prior active_prior;
    bool prior_ok = false;
    if (prior != nullptr && prior->num_symbols > 0) {
        if (prior_covers_all_256(*prior)) {
            prior_ok = true;
        } else {
            if (requested_workers > 1 && n * sizeof(uint16_t) >= kParallelMinInputBytes) ensure_lease();
            prior_ok = prior_covers_data_parallel(data, n, *prior, requested_workers, pool_ptr,
                                                  pool_ptr ? &lease : nullptr);
        }
    }
    if (prior_ok) {
        if (prof) prof->hist_ns += steady_ns() - t0;
        t0 = prof ? steady_ns() : 0;
        active_prior = *prior;
        if (prof) prof->prior_or_table_ns += steady_ns() - t0;
    } else {
        uint32_t hist[256];
        if (requested_workers > 1 && n * sizeof(uint16_t) >= kParallelMinInputBytes) ensure_lease();
        compute_exponent_histogram_parallel(data, n, hist, requested_workers, pool_ptr,
                                            pool_ptr ? &lease : nullptr);
        if (prof) prof->hist_ns += steady_ns() - t0;

        t0 = prof ? steady_ns() : 0;
        if (prior != nullptr && prior_covers_histogram(*prior, hist)) {
            active_prior = *prior;
        } else {
            active_prior = fit_prior_from_histogram(hist, opts.codebook_version);
        }
        if (prof) prof->prior_or_table_ns += steady_ns() - t0;
    }

    if (active_prior.num_symbols == 0) {
        write_raw_fallback(data, n, opts.codebook_version, block_size, out);
        return;
    }

    if (active_prior.num_symbols == 1) {
        const size_t compressed_size = kHeaderSize + n;
        if (opts.fallback_on_expansion && compressed_size >= kHeaderSize + n * 2) {
            write_raw_fallback(data, n, opts.codebook_version, block_size, out);
            return;
        }
        out.resize(compressed_size);
        write_header(out.data(), kFlagSingleSymbol, active_prior.codebook_version,
                     active_prior.single_exp, static_cast<uint32_t>(n), block_size, 0);
        extract_sign_mass_range(data, n, out.data() + kHeaderSize);
        return;
    }

    t0 = prof ? steady_ns() : 0;
    const pivco_cfg_t cfg = make_pivco_cfg();
    pivco_table_t table{};
    if (pivco_build_codec_table(&cfg, active_prior.code_lens, &table) != PIVCO_OK) {
        write_raw_fallback(data, n, opts.codebook_version, block_size, out);
        return;
    }

    uint8_t codebook_buf[2 + 256 * 2];
    uint16_t num_entries = 0;
    size_t cb_pos = 2;
    for (size_t s = 0; s < 256; ++s) {
        if (active_prior.code_lens[s] > 0) {
            ++num_entries;
            codebook_buf[cb_pos++] = static_cast<uint8_t>(s);
            codebook_buf[cb_pos++] = active_prior.code_lens[s];
        }
    }
    write_u16_le(codebook_buf, num_entries);
    const size_t codebook_len = cb_pos;
    if (prof) prof->prior_or_table_ns += steady_ns() - t0;

    const uint32_t num_blocks = static_cast<uint32_t>((n + block_size - 1) / block_size);
    const size_t sign_mass_offset = kHeaderSize + codebook_len;
    const size_t block_table_offset = sign_mass_offset + n;
    const size_t block_table_bytes = static_cast<size_t>(num_blocks) * 4u;
    const size_t blocks_data_offset = block_table_offset + block_table_bytes;

    // Reserve enough capacity so the final resize(total_size) avoids reallocating/copying sign_mass.
    const size_t reserve_hint = opts.fallback_on_expansion
                                    ? std::max(blocks_data_offset, kHeaderSize + n * 2u)
                                    : (blocks_data_offset + n);
    if (out.capacity() < reserve_hint) out.reserve(reserve_hint);
    out.resize(blocks_data_offset);
    uint8_t* sign_mass_dst = out.data() + sign_mass_offset;

    uint32_t stack_block_lens[512];
    std::vector<uint32_t> heap_block_lens;
    uint32_t* block_lens = stack_block_lens;
    if (num_blocks > 512u) {
        heap_block_lens.resize(num_blocks);
        block_lens = heap_block_lens.data();
    }

    size_t workers = std::min<size_t>(requested_workers, num_blocks);
    if (n * sizeof(uint16_t) < kParallelMinInputBytes) workers = 1;  // small tensor: serial block encode
    if (workers > 1) {
        WorkerPool& pool = ensure_lease();
        workers = std::min(workers, pool.max_workers());
    }
    if (prof) {
        prof->num_blocks = num_blocks;
        prof->workers = static_cast<uint32_t>(workers);
        ++prof->calls;
    }

    std::atomic<bool> failed{false};
    std::atomic<uint64_t> sum_block_cpu_ns{0};
    std::atomic<uint64_t> sum_alloc_ns{0};
    std::atomic<uint64_t> sum_pivco_ns{0};
    std::atomic<uint64_t> sum_split_ns{0};

    const uint8_t* stack_worker_ptrs[32] = {};
    size_t stack_worker_bytes[32] = {};
    size_t stack_worker_dst_off[32] = {};
    std::vector<const uint8_t*> heap_worker_ptrs;
    std::vector<size_t> heap_worker_bytes;
    std::vector<size_t> heap_worker_dst_off;
    const uint8_t** worker_ptrs = stack_worker_ptrs;
    size_t* worker_bytes = stack_worker_bytes;
    size_t* worker_dst_off = stack_worker_dst_off;
    if (workers > 32u) {
        heap_worker_ptrs.assign(workers, nullptr);
        heap_worker_bytes.assign(workers, 0);
        heap_worker_dst_off.assign(workers, 0);
        worker_ptrs = heap_worker_ptrs.data();
        worker_bytes = heap_worker_bytes.data();
        worker_dst_off = heap_worker_dst_off.data();
    }

    auto encode_range = [&](size_t tid, uint32_t b0, uint32_t b1, WorkerScratch& scratch) {
        pivco_encoder_t* enc = tls_encoder();
        if (!enc) {
            failed.store(true, std::memory_order_relaxed);
            return;
        }
        const size_t max_blk_len = std::min<size_t>(block_size, n);
        const size_t out_cap = std::max<size_t>(max_blk_len * 2u + 4096u,
                                                static_cast<size_t>(PIVCO_MAX_ENCODED_SIZE));
        if (scratch.exp_buf.size() < max_blk_len) scratch.exp_buf.resize(max_blk_len);

        const size_t num_local = static_cast<size_t>(b1 - b0);
        const size_t est_bytes = num_local * (max_blk_len / 2u + 256u) + out_cap;
        const uint64_t a_init = prof ? steady_ns() : 0;
        if (scratch.exc_buf.size() < est_bytes) scratch.exc_buf.resize(est_bytes);
        if (prof) sum_alloc_ns.fetch_add(steady_ns() - a_init, std::memory_order_relaxed);

        size_t cur_off = 0;
        for (uint32_t b = b0; b < b1; ++b) {
            if (failed.load(std::memory_order_relaxed)) return;
            const uint64_t b_t0 = prof ? steady_ns() : 0;
            const size_t start = static_cast<size_t>(b) * block_size;
            const size_t len = std::min<size_t>(block_size, n - start);

            const uint64_t s0 = prof ? steady_ns() : 0;
            split_bf16_range(data + start, len, sign_mass_dst + start, scratch.exp_buf.data());
            if (prof) sum_split_ns.fetch_add(steady_ns() - s0, std::memory_order_relaxed);

            const size_t blk_cap = std::max<size_t>(len * 2u + 4096u,
                                                    static_cast<size_t>(PIVCO_MAX_ENCODED_SIZE));
            if (scratch.exc_buf.size() < cur_off + blk_cap) {
                const uint64_t a0 = prof ? steady_ns() : 0;
                scratch.exc_buf.resize(std::max(cur_off + blk_cap, scratch.exc_buf.size() * 2u));
                if (prof) sum_alloc_ns.fetch_add(steady_ns() - a0, std::memory_order_relaxed);
            }

            size_t block_out_len = 0;
            const uint64_t p0 = prof ? steady_ns() : 0;
            const int rc = pivco_encode(enc, &table, scratch.exp_buf.data(), len,
                                        scratch.exc_buf.data() + cur_off, &block_out_len);
            if (prof) sum_pivco_ns.fetch_add(steady_ns() - p0, std::memory_order_relaxed);
            if (rc != PIVCO_OK || block_out_len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            block_lens[b] = static_cast<uint32_t>(block_out_len);
            cur_off += block_out_len;
            if (prof) sum_block_cpu_ns.fetch_add(steady_ns() - b_t0, std::memory_order_relaxed);
        }
        worker_ptrs[tid] = scratch.exc_buf.data();
        worker_bytes[tid] = cur_off;
    };

    if (workers <= 1) {
        const uint64_t wall0 = prof ? steady_ns() : 0;
        WorkerScratch& local_scratch = tls_worker_scratch();
        encode_range(0, 0, num_blocks, local_scratch);
        if (prof) prof->serial_block_wall_ns += steady_ns() - wall0;
    } else {
        const uint64_t wall0 = prof ? steady_ns() : 0;
        pool_ptr->run_unlocked(lease, workers, [&](size_t tid, WorkerScratch& scratch) {
            const uint32_t b0 = static_cast<uint32_t>((static_cast<size_t>(num_blocks) * tid) / workers);
            const uint32_t b1 = static_cast<uint32_t>((static_cast<size_t>(num_blocks) * (tid + 1)) / workers);
            encode_range(tid, b0, b1, scratch);
        });
        if (prof) {
            prof->thread_create_ns += 0;
            prof->parallel_wall_ns += steady_ns() - wall0;
        }
    }
    if (prof) {
        prof->block_cpu_ns += sum_block_cpu_ns.load(std::memory_order_relaxed);
        prof->block_alloc_ns += sum_alloc_ns.load(std::memory_order_relaxed);
        prof->pivco_codec_ns += sum_pivco_ns.load(std::memory_order_relaxed);
        prof->split_or_merge_ns += sum_split_ns.load(std::memory_order_relaxed);
    }

    if (failed.load(std::memory_order_relaxed)) {
        write_raw_fallback(data, n, opts.codebook_version, block_size, out);
        return;
    }

    const uint64_t c0 = prof ? steady_ns() : 0;
    size_t blocks_total_bytes = 0;
    for (size_t w = 0; w < workers; ++w) {
        worker_dst_off[w] = blocks_total_bytes;
        blocks_total_bytes += worker_bytes[w];
    }
    const size_t total_size = blocks_data_offset + blocks_total_bytes;

    if (opts.fallback_on_expansion && total_size >= kHeaderSize + n * 2u) {
        write_raw_fallback(data, n, opts.codebook_version, block_size, out);
        return;
    }

    out.resize(total_size);
    write_header(out.data(), 0, active_prior.codebook_version, 0,
                 static_cast<uint32_t>(n), block_size, num_blocks);
    std::memcpy(out.data() + kHeaderSize, codebook_buf, codebook_len);
    uint8_t* bt_dst = out.data() + block_table_offset;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        write_u32_le(bt_dst + static_cast<size_t>(b) * 4u, block_lens[b]);
    }

    uint8_t* blocks_dst = out.data() + blocks_data_offset;
    if (workers > 1 && blocks_total_bytes >= 262144u) {
        pool_ptr->run_unlocked(lease, workers, [&](size_t tid, WorkerScratch&) {
            if (worker_bytes[tid] > 0) {
                std::memcpy(blocks_dst + worker_dst_off[tid], worker_ptrs[tid], worker_bytes[tid]);
            }
        });
    } else {
        for (size_t w = 0; w < workers; ++w) {
            if (worker_bytes[w] > 0) {
                std::memcpy(blocks_dst + worker_dst_off[w], worker_ptrs[w], worker_bytes[w]);
            }
        }
    }
    if (prof) prof->concat_ns += steady_ns() - c0;
}

bool decode_impl(const uint8_t* in, size_t in_size, std::vector<uint16_t>& out,
                 size_t num_threads, Header* out_header) {
    if (!in || in_size < kHeaderSize) return false;
    if (std::memcmp(in, kMagic, 4) != 0) return false;

    Header hdr;
    hdr.version = in[4];
    hdr.flags = in[5];
    hdr.codebook_version = in[6];
    hdr.single_exp = in[7];
    hdr.num_elements = read_u32_le(in + 8);
    hdr.block_size = read_u32_le(in + 12);
    hdr.num_blocks = read_u32_le(in + 16);

    if (hdr.version != kWireVersion) return false;
    if ((hdr.flags & ~(kFlagRawFallback | kFlagSingleSymbol)) != 0) return false;
    if (hdr.raw_fallback() && hdr.single_symbol()) return false;

    const size_t n = hdr.num_elements;
    if (n == 0) {
        if (in_size != kHeaderSize) return false;
        out.clear();
        if (out_header) *out_header = hdr;
        return true;
    }

    if (hdr.raw_fallback()) {
        if (in_size != kHeaderSize + n * 2) return false;
        out.resize(n);
        const uint8_t* payload = in + kHeaderSize;
#if ACT_CODEC_LITTLE_ENDIAN
        std::memcpy(out.data(), payload, n * 2);
#else
        for (size_t i = 0; i < n; ++i) out[i] = read_u16_le(payload + i * 2);
#endif
        if (out_header) *out_header = hdr;
        return true;
    }

    if (hdr.single_symbol()) {
        if (in_size != kHeaderSize + n) return false;
        out.resize(n);
        merge_bf16_const_exp(in + kHeaderSize, hdr.single_exp, n, out.data());
        if (out_header) *out_header = hdr;
        return true;
    }

    if (hdr.block_size == 0 || hdr.block_size > kMaxBlockSize) return false;
    const uint64_t expected_blocks = (static_cast<uint64_t>(n) + hdr.block_size - 1) / hdr.block_size;
    if (hdr.num_blocks != expected_blocks) return false;

    size_t pos = kHeaderSize;
    if (pos + 2 > in_size) return false;
    const uint16_t num_entries = read_u16_le(in + pos);
    pos += 2;
    hdr.num_code_entries = num_entries;
    if (num_entries < 2 || num_entries > 256) return false;
    if (pos + static_cast<size_t>(num_entries) * 2 > in_size) return false;

    uint8_t code_lens[256] = {};
    for (uint16_t e = 0; e < num_entries; ++e) {
        const uint8_t sym = in[pos++];
        const uint8_t len = in[pos++];
        if (len == 0 || len > PIVCO_MAX_CODE_LEN || code_lens[sym] != 0) return false;
        code_lens[sym] = len;
    }

    if (pos + n > in_size) return false;
    const uint8_t* sign_mass = in + pos;
    pos += n;

    const size_t block_table_bytes = static_cast<size_t>(hdr.num_blocks) * 4;
    if (pos + block_table_bytes > in_size) return false;

    size_t stack_offsets[512];
    uint32_t stack_lens[512];
    std::vector<size_t> heap_offsets;
    std::vector<uint32_t> heap_lens;
    size_t* block_offsets = stack_offsets;
    uint32_t* block_lens = stack_lens;
    if (hdr.num_blocks > 512u) {
        heap_offsets.resize(hdr.num_blocks);
        heap_lens.resize(hdr.num_blocks);
        block_offsets = heap_offsets.data();
        block_lens = heap_lens.data();
    }

    size_t cursor = pos + block_table_bytes;
    for (uint32_t b = 0; b < hdr.num_blocks; ++b) {
        const uint32_t blen = read_u32_le(in + pos + static_cast<size_t>(b) * 4);
        if (blen == 0 || cursor > in_size || blen > in_size - cursor) return false;
        block_offsets[b] = cursor;
        block_lens[b] = blen;
        cursor += blen;
    }
    if (cursor != in_size) return false;

    const pivco_cfg_t cfg = make_pivco_cfg();
    pivco_table_t table{};
    if (pivco_build_codec_table(&cfg, code_lens, &table) != PIVCO_OK) return false;

    out.resize(n);
    size_t workers = num_threads;
    if (workers == 0) workers = std::max<size_t>(1, std::thread::hardware_concurrency());
    workers = std::min<size_t>(workers, static_cast<size_t>(hdr.num_blocks));
    if (static_cast<size_t>(hdr.num_elements) * sizeof(uint16_t) < kParallelMinInputBytes) {
        workers = 1;  // small tensor: serial block decode
    }

    std::atomic<bool> failed{false};
    std::atomic<uint64_t> sum_block_cpu_ns{0};
    std::atomic<uint64_t> sum_pivco_ns{0};
    std::atomic<uint64_t> sum_merge_ns{0};
    MtSegmentProfile* prof = g_mt_profile;

    auto decode_block_into = [&](uint32_t b, WorkerScratch& scratch) {
        const uint64_t b0 = prof ? steady_ns() : 0;
        const size_t start = static_cast<size_t>(b) * hdr.block_size;
        const size_t expected_len = std::min<size_t>(hdr.block_size, n - start);
        const uint8_t* block_in = in + block_offsets[b];
        const size_t block_in_len = block_lens[b];
        if (block_in_len < 2) { failed.store(true, std::memory_order_relaxed); return; }
        const uint16_t wire_n = read_u16_le(block_in);
        if (wire_n != expected_len) { failed.store(true, std::memory_order_relaxed); return; }
        pivco_decoder_t* dec = tls_decoder();
        if (!dec) { failed.store(true, std::memory_order_relaxed); return; }
        if (scratch.exp_buf.size() < expected_len + 64) scratch.exp_buf.resize(expected_len + 64);
        size_t consumed = 0;
        const uint64_t p0 = prof ? steady_ns() : 0;
        const int rc = pivco_decode(dec, &table, block_in, block_in_len, scratch.exp_buf.data(), &consumed);
        if (prof) sum_pivco_ns.fetch_add(steady_ns() - p0, std::memory_order_relaxed);
        if (rc != PIVCO_OK || consumed != block_in_len) {
            failed.store(true, std::memory_order_relaxed);
            return;
        }
        const uint64_t m0 = prof ? steady_ns() : 0;
        merge_bf16_range(sign_mass + start, scratch.exp_buf.data(), expected_len, out.data() + start);
        if (prof) sum_merge_ns.fetch_add(steady_ns() - m0, std::memory_order_relaxed);
        if (prof) sum_block_cpu_ns.fetch_add(steady_ns() - b0, std::memory_order_relaxed);
    };

    if (workers <= 1) {
        if (prof) {
            prof->num_blocks = hdr.num_blocks;
            prof->workers = 1;
            ++prof->calls;
        }
        const uint64_t wall0 = prof ? steady_ns() : 0;
        WorkerScratch& local_scratch = tls_worker_scratch();
        for (uint32_t b = 0; b < hdr.num_blocks; ++b) {
            decode_block_into(b, local_scratch);
            if (failed.load(std::memory_order_relaxed)) break;
        }
        if (prof) prof->serial_block_wall_ns += steady_ns() - wall0;
    } else {
        WorkerPool& pool = get_worker_pool();
        workers = std::min(workers, pool.max_workers());
        if (prof) {
            prof->num_blocks = hdr.num_blocks;
            prof->workers = static_cast<uint32_t>(workers);
            ++prof->calls;
        }
        const uint64_t wall0 = prof ? steady_ns() : 0;
        pool.run(workers, [&](size_t tid, WorkerScratch& scratch) {
            const uint32_t b0 = static_cast<uint32_t>((static_cast<size_t>(hdr.num_blocks) * tid) / workers);
            const uint32_t b1 = static_cast<uint32_t>((static_cast<size_t>(hdr.num_blocks) * (tid + 1)) / workers);
            for (uint32_t b = b0; b < b1; ++b) {
                if (failed.load(std::memory_order_relaxed)) break;
                decode_block_into(b, scratch);
            }
        });
        if (prof) {
            prof->thread_create_ns += 0;
            prof->parallel_wall_ns += steady_ns() - wall0;
        }
    }
    if (prof) {
        prof->block_cpu_ns += sum_block_cpu_ns.load(std::memory_order_relaxed);
        prof->pivco_codec_ns += sum_pivco_ns.load(std::memory_order_relaxed);
        prof->split_or_merge_ns += sum_merge_ns.load(std::memory_order_relaxed);
    }

    if (failed.load(std::memory_order_relaxed)) {
        out.clear();
        return false;
    }
    if (out_header) *out_header = hdr;
    return true;
}

}  // namespace

const char* bf16_simd_backend_name() {
#if ACT_CODEC_USE_AVX512
    return "x86-AVX512";
#elif ACT_CODEC_USE_AVX2
    return "x86-AVX2";
#elif ACT_CODEC_USE_SSSE3
    return "x86-SSSE3";
#elif ACT_CODEC_USE_NEON
    return "ARM64-NEON";
#else
    return "Scalar";
#endif
}

const char* pivco_prims_backend_name() { return pivco_prims_name(); }

bool select_pivco_prims_backend(const char* name) { return pivco_prims_select(name) == 0; }

namespace {

// Scalar reference histogram (8-way independent uint32_t counters for large inputs).
void compute_exponent_histogram_scalar(const uint16_t* data, size_t n, uint32_t hist[256]) {
    std::memset(hist, 0, sizeof(uint32_t) * 256);
    if (!data || n == 0) return;
    if (n < 512u) {
        for (size_t i = 0; i < n; ++i) ++hist[(data[i] >> 7) & 0xFFu];
        return;
    }
#if ACT_CODEC_LITTLE_ENDIAN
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

}  // namespace

#if ACT_CODEC_USE_NEON && ACT_CODEC_LITTLE_ENDIAN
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

void compute_exponent_histogram(const uint16_t* data, size_t n, uint32_t hist[256]) {
#if ACT_CODEC_USE_NEON && ACT_CODEC_LITTLE_ENDIAN
    if (data && n >= kHistMinElems && n >= kHistSampleElems) {
        const size_t done = hist_window12_neon(data, n, hist);
        if (done == n) return;
        if (done != 0) {
            uint32_t rest[256];
            compute_exponent_histogram_scalar(data + done, n - done, rest);
            for (uint32_t b = 0; b < 256; ++b) hist[b] += rest[b];
            return;
        }
    }
#endif
    compute_exponent_histogram_scalar(data, n, hist);
}

Prior fit_prior(const uint16_t* data, size_t n, uint8_t codebook_version) {
    uint32_t hist[256];
    compute_exponent_histogram(data, n, hist);
    return fit_prior_from_histogram(hist, codebook_version);
}

void encode(const uint16_t* data, size_t n, std::vector<uint8_t>& out,
            const EncodeOptions& opts, const Prior* prior) {
    encode_impl(data, n, out, 1, opts, prior);
}

void encode_parallel(const uint16_t* data, size_t n, std::vector<uint8_t>& out, size_t num_threads,
                     const EncodeOptions& opts, const Prior* prior) {
    encode_impl(data, n, out, num_threads, opts, prior);
}

bool decode(const uint8_t* in, size_t in_size, std::vector<uint16_t>& out, Header* out_header) {
    return decode_impl(in, in_size, out, 1, out_header);
}

bool decode_parallel(const uint8_t* in, size_t in_size, std::vector<uint16_t>& out,
                     size_t num_threads, Header* out_header) {
    return decode_impl(in, in_size, out, num_threads, out_header);
}


// Optional MT segment profiling sink (nullptr disables). Not thread-safe across concurrent encode callers.
// Diagnostic: median wall time of an empty pool dispatch (wake + join of resident workers).
uint64_t mt_pool_empty_run(size_t workers, int warmup, int repeats) {
    WorkerPool& pool = get_worker_pool();
    std::vector<uint64_t> t;
    for (int r = 0; r < warmup + repeats; ++r) {
        const uint64_t a = steady_ns();
        pool.run(workers, [](size_t, WorkerScratch&) {});
        const uint64_t b = steady_ns();
        if (r >= warmup) t.push_back(b - a);
    }
    if (t.empty()) return 0;
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// Diagnostic only: empty dispatch on a temporary pool with exactly permanent_threads
// resident workers (max_workers = permanent_threads + 1). Does not replace the process pool.
uint64_t mt_pool_empty_run_sized(size_t permanent_threads, size_t request_workers,
                                 int warmup, int repeats) {
    if (permanent_threads == 0) permanent_threads = 1;
    WorkerPool pool(permanent_threads);
    // Warm the pool threads once before timed loops.
    pool.run(std::min(request_workers, pool.max_workers()), [](size_t, WorkerScratch&) {});
    std::vector<uint64_t> t;
    for (int r = 0; r < warmup + repeats; ++r) {
        const uint64_t a = steady_ns();
        pool.run(std::min(request_workers, pool.max_workers()), [](size_t, WorkerScratch&) {});
        const uint64_t b = steady_ns();
        if (r >= warmup) t.push_back(b - a);
    }
    if (t.empty()) return 0;
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

size_t mt_pool_resident_threads() {
    return get_worker_pool().resident_threads();
}


void set_mt_segment_profile(void* profile) {
    g_mt_profile = reinterpret_cast<MtSegmentProfile*>(profile);
}
void* mt_segment_profile_create() { return new MtSegmentProfile(); }
void mt_segment_profile_reset(void* profile) {
    if (profile) *reinterpret_cast<MtSegmentProfile*>(profile) = MtSegmentProfile{};
}
void mt_segment_profile_destroy(void* profile) { delete reinterpret_cast<MtSegmentProfile*>(profile); }
void mt_segment_profile_read(const void* profile, uint64_t out[12], uint32_t meta[3]) {
    const auto* p = reinterpret_cast<const MtSegmentProfile*>(profile);
    if (!p) return;
    out[0] = p->hist_ns; out[1] = p->prior_or_table_ns; out[2] = p->thread_create_ns;
    out[3] = p->parallel_wall_ns; out[4] = p->serial_block_wall_ns; out[5] = p->block_cpu_ns;
    out[6] = p->block_alloc_ns; out[7] = p->pivco_codec_ns; out[8] = p->split_or_merge_ns;
    out[9] = p->concat_ns; out[10] = 0; out[11] = 0;
    meta[0] = p->num_blocks; meta[1] = p->workers; meta[2] = p->calls;
}


}  // namespace pivco_bf16
}  // namespace act_codec
