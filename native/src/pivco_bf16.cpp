#include "act_codec/pivco_bf16.hpp"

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


struct WorkerScratch {
    std::vector<uint8_t> block_buf;
    std::vector<uint8_t> exp_buf;
};

WorkerScratch& tls_worker_scratch() {
    thread_local WorkerScratch s;
    return s;
}

inline void cpu_pause() {
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

class WorkerPool {
   public:
    explicit WorkerPool(size_t max_threads)
        : slots_(std::make_unique<WorkerSlot[]>(max_threads)) {
        threads_.reserve(max_threads);
        for (size_t i = 0; i < max_threads; ++i) {
            threads_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++epoch_;
        }
        // Wake every resident slot on shutdown.
        for (size_t i = 0; i < threads_.size(); ++i) slots_[i].cv.notify_one();
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
    }

    // Caller participates as worker 0; permanent threads are workers 1..N.
    size_t max_workers() const { return threads_.size() + 1; }
    size_t resident_threads() const { return threads_.size(); }

    template <typename Fn>
    void run(size_t requested_workers, Fn&& fn) {
        std::lock_guard<std::mutex> call_lk(call_mtx_);
        const size_t workers = std::min(requested_workers, threads_.size() + 1);
        std::function<void(size_t, WorkerScratch&)> wrapped(std::forward<Fn>(fn));
        const size_t active = workers - 1;  // permanent threads to wake
        remaining_.store(active, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            active_workers_ = active;
            fn_ = &wrapped;
            ++epoch_;
        }
        // Wake ONLY the slots that will participate (0..active-1). Do not notify_all.
        for (size_t i = 0; i < active; ++i) {
            slots_[i].cv.notify_one();
        }

        wrapped(0, caller_scratch_);

        if (remaining_.load(std::memory_order_acquire) != 0) {
            std::unique_lock<std::mutex> dlk(done_mtx_);
            // Short spin on the completion wait as well.
            for (int i = 0; i < 64 && remaining_.load(std::memory_order_acquire) != 0; ++i) {
                dlk.unlock();
                for (int j = 0; j < 32; ++j) cpu_pause();
                dlk.lock();
            }
            cv_done_.wait(dlk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            active_workers_ = 0;
            fn_ = nullptr;
        }
    }

   private:
    struct alignas(64) WorkerSlot {
        WorkerScratch scratch;
        std::condition_variable cv;
    };

    void worker_loop(size_t slot_idx) {
        uint64_t seen_epoch = 0;
        const size_t tid = slot_idx + 1;
        for (;;) {
            bool participate = false;
            const std::function<void(size_t, WorkerScratch&)>* local_fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                auto pred = [&]() { return stop_ || epoch_ != seen_epoch; };
                // Short spin before sleeping: helps short 4T jobs avoid a full futex wait.
                bool ready = false;
                for (int i = 0; i < 64; ++i) {
                    if (pred()) { ready = true; break; }
                    lk.unlock();
                    for (int j = 0; j < 32; ++j) cpu_pause();
                    lk.lock();
                }
                if (!ready) {
                    slots_[slot_idx].cv.wait(lk, pred);
                }
                if (stop_) return;
                seen_epoch = epoch_;
                participate = (tid <= active_workers_) && (fn_ != nullptr);
                local_fn = fn_;
            }
            if (participate) {
                (*local_fn)(tid, slots_[slot_idx].scratch);
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> dlk(done_mtx_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::mutex call_mtx_;
    std::mutex mtx_;
    std::mutex done_mtx_;
    std::condition_variable cv_done_;
    std::atomic<size_t> remaining_{0};
    uint64_t epoch_ = 0;
    size_t active_workers_ = 0;
    bool stop_ = false;
    const std::function<void(size_t, WorkerScratch&)>* fn_ = nullptr;
    WorkerScratch caller_scratch_;
    std::unique_ptr<WorkerSlot[]> slots_;
    std::vector<std::thread> threads_;
};

WorkerPool& get_worker_pool() {
    static WorkerPool pool(std::max<size_t>(1, std::thread::hardware_concurrency()));
    return pool;
}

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

    uint64_t t0 = prof ? steady_ns() : 0;
    uint32_t hist[256];
    compute_exponent_histogram(data, n, hist);
    if (prof) prof->hist_ns += steady_ns() - t0;

    t0 = prof ? steady_ns() : 0;
    Prior active_prior;
    if (prior != nullptr && prior_covers_histogram(*prior, hist)) {
        active_prior = *prior;
    } else {
        active_prior = fit_prior_from_histogram(hist, opts.codebook_version);
    }
    if (prof) prof->prior_or_table_ns += steady_ns() - t0;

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

    uint16_t num_entries = 0;
    for (size_t s = 0; s < 256; ++s) if (active_prior.code_lens[s] > 0) ++num_entries;
    std::vector<uint8_t> codebook_bytes(2 + static_cast<size_t>(num_entries) * 2);
    write_u16_le(codebook_bytes.data(), num_entries);
    size_t cb_pos = 2;
    for (size_t s = 0; s < 256; ++s) {
        if (active_prior.code_lens[s] > 0) {
            codebook_bytes[cb_pos++] = static_cast<uint8_t>(s);
            codebook_bytes[cb_pos++] = active_prior.code_lens[s];
        }
    }
    if (prof) prof->prior_or_table_ns += steady_ns() - t0;

    const uint32_t num_blocks = static_cast<uint32_t>((n + block_size - 1) / block_size);
    std::vector<uint8_t> sign_mass(n);
    std::vector<uint8_t> exps(n);
    std::vector<std::vector<uint8_t>> encoded_blocks(num_blocks);

    size_t workers = num_threads;
    if (workers == 0) workers = std::max<size_t>(1, std::thread::hardware_concurrency());
    workers = std::min<size_t>(workers, num_blocks);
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

    // Cap workers by resident pool; single-block / workers==1 never constructs std::thread.
    WorkerPool& pool = get_worker_pool();
    workers = std::min(workers, pool.max_workers());
    if (prof) prof->workers = static_cast<uint32_t>(workers);

    auto encode_block_into = [&](uint32_t b, WorkerScratch& scratch) {
        const uint64_t b0 = prof ? steady_ns() : 0;
        const size_t start = static_cast<size_t>(b) * block_size;
        const size_t len = std::min<size_t>(block_size, n - start);
        const uint64_t s0 = prof ? steady_ns() : 0;
        split_bf16_range(data + start, len, sign_mass.data() + start, exps.data() + start);
        if (prof) sum_split_ns.fetch_add(steady_ns() - s0, std::memory_order_relaxed);
        pivco_encoder_t* enc = tls_encoder();
        if (!enc) { failed.store(true, std::memory_order_relaxed); return; }
        const size_t out_cap = std::max<size_t>(len * 2 + 4096, static_cast<size_t>(PIVCO_MAX_ENCODED_SIZE));
        const uint64_t a0 = prof ? steady_ns() : 0;
        if (scratch.block_buf.size() < out_cap) scratch.block_buf.resize(out_cap);
        if (prof) sum_alloc_ns.fetch_add(steady_ns() - a0, std::memory_order_relaxed);
        size_t block_out_len = 0;
        const uint64_t p0 = prof ? steady_ns() : 0;
        const int rc = pivco_encode(enc, &table, exps.data() + start, len, scratch.block_buf.data(), &block_out_len);
        if (prof) sum_pivco_ns.fetch_add(steady_ns() - p0, std::memory_order_relaxed);
        if (rc != PIVCO_OK || block_out_len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            failed.store(true, std::memory_order_relaxed);
            return;
        }
        encoded_blocks[b].assign(scratch.block_buf.data(), scratch.block_buf.data() + block_out_len);
        if (prof) sum_block_cpu_ns.fetch_add(steady_ns() - b0, std::memory_order_relaxed);
    };

    if (workers <= 1) {
        const uint64_t wall0 = prof ? steady_ns() : 0;
        WorkerScratch& local_scratch = tls_worker_scratch();
        for (uint32_t b = 0; b < num_blocks; ++b) {
            encode_block_into(b, local_scratch);
            if (failed.load(std::memory_order_relaxed)) break;
        }
        if (prof) prof->serial_block_wall_ns += steady_ns() - wall0;
    } else {
        std::atomic<uint32_t> next_block{0};
        const uint64_t wall0 = prof ? steady_ns() : 0;
        pool.run(workers, [&](size_t /*tid*/, WorkerScratch& scratch) {
            while (!failed.load(std::memory_order_relaxed)) {
                const uint32_t b = next_block.fetch_add(1, std::memory_order_relaxed);
                if (b >= num_blocks) break;
                encode_block_into(b, scratch);
            }
        });
        if (prof) {
            // No per-call std::thread create; pool wait is included in parallel_wall.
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
    for (uint32_t b = 0; b < num_blocks; ++b) blocks_total_bytes += encoded_blocks[b].size();
    const size_t block_table_bytes = static_cast<size_t>(num_blocks) * 4;
    const size_t total_size = kHeaderSize + codebook_bytes.size() + n + block_table_bytes + blocks_total_bytes;

    if (opts.fallback_on_expansion && total_size >= kHeaderSize + n * 2) {
        write_raw_fallback(data, n, opts.codebook_version, block_size, out);
        return;
    }

    out.resize(total_size);
    write_header(out.data(), 0, active_prior.codebook_version, 0,
                 static_cast<uint32_t>(n), block_size, num_blocks);
    size_t pos = kHeaderSize;
    std::memcpy(out.data() + pos, codebook_bytes.data(), codebook_bytes.size());
    pos += codebook_bytes.size();
    std::memcpy(out.data() + pos, sign_mass.data(), n);
    pos += n;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        write_u32_le(out.data() + pos, static_cast<uint32_t>(encoded_blocks[b].size()));
        pos += 4;
    }
    for (uint32_t b = 0; b < num_blocks; ++b) {
        if (!encoded_blocks[b].empty()) {
            std::memcpy(out.data() + pos, encoded_blocks[b].data(), encoded_blocks[b].size());
            pos += encoded_blocks[b].size();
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

    std::vector<size_t> block_offsets(hdr.num_blocks);
    std::vector<uint32_t> block_lens(hdr.num_blocks);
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

    std::atomic<bool> failed{false};
    std::atomic<uint64_t> sum_block_cpu_ns{0};
    std::atomic<uint64_t> sum_pivco_ns{0};
    std::atomic<uint64_t> sum_merge_ns{0};
    MtSegmentProfile* prof = g_mt_profile;
    WorkerPool& pool = get_worker_pool();
    workers = std::min(workers, pool.max_workers());
    if (prof) {
        prof->num_blocks = hdr.num_blocks;
        prof->workers = static_cast<uint32_t>(workers);
        ++prof->calls;
    }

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
        const uint64_t wall0 = prof ? steady_ns() : 0;
        WorkerScratch& local_scratch = tls_worker_scratch();
        for (uint32_t b = 0; b < hdr.num_blocks; ++b) {
            decode_block_into(b, local_scratch);
            if (failed.load(std::memory_order_relaxed)) break;
        }
        if (prof) prof->serial_block_wall_ns += steady_ns() - wall0;
    } else {
        std::atomic<uint32_t> next_block{0};
        const uint64_t wall0 = prof ? steady_ns() : 0;
        pool.run(workers, [&](size_t /*tid*/, WorkerScratch& scratch) {
            while (!failed.load(std::memory_order_relaxed)) {
                const uint32_t b = next_block.fetch_add(1, std::memory_order_relaxed);
                if (b >= hdr.num_blocks) break;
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

void compute_exponent_histogram(const uint16_t* data, size_t n, uint32_t hist[256]) {
    std::memset(hist, 0, sizeof(uint32_t) * 256);
    if (!data || n == 0) return;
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
