#include "act_codec/adacode.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

#if defined(ACT_CODEC_FORCE_SCALAR)
#define ACT_CODEC_USE_NEON 0
#define ACT_CODEC_USE_AVX2 0
#define ACT_CODEC_USE_SSSE3 0
#elif defined(__aarch64__)
#define ACT_CODEC_USE_NEON 1
#define ACT_CODEC_USE_AVX2 0
#define ACT_CODEC_USE_SSSE3 0
#include <arm_neon.h>
#elif defined(__AVX2__)
#define ACT_CODEC_USE_NEON 0
#define ACT_CODEC_USE_AVX2 1
#define ACT_CODEC_USE_SSSE3 0
#include <immintrin.h>
#elif defined(__SSSE3__)
#define ACT_CODEC_USE_NEON 0
#define ACT_CODEC_USE_AVX2 0
#define ACT_CODEC_USE_SSSE3 1
#include <tmmintrin.h>
#else
#define ACT_CODEC_USE_NEON 0
#define ACT_CODEC_USE_AVX2 0
#define ACT_CODEC_USE_SSSE3 0
#endif

#define ACT_CODEC_USE_X86_SIMD (ACT_CODEC_USE_AVX2 || ACT_CODEC_USE_SSSE3)

#if (defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)) || \
    defined(__aarch64__) || defined(__x86_64__) || defined(_M_X64) || defined(_M_ARM64) || defined(__i386__)
#define ACT_CODEC_LITTLE_ENDIAN 1
#else
#define ACT_CODEC_LITTLE_ENDIAN 0
#endif

namespace act_codec {

namespace {

inline void write_u16_le(uint8_t* dst, uint16_t v) {
#if ACT_CODEC_LITTLE_ENDIAN
    std::memcpy(dst, &v, 2);
#else
    dst[0] = static_cast<uint8_t>(v & 0xFF);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
#endif
}

inline void write_u32_le(uint8_t* dst, uint32_t v) {
#if ACT_CODEC_LITTLE_ENDIAN
    std::memcpy(dst, &v, 4);
#else
    dst[0] = static_cast<uint8_t>(v & 0xFF);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
#endif
}

#if !ACT_CODEC_LITTLE_ENDIAN
inline uint16_t read_u16_le(const uint8_t* src) {
    return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
}
#endif

inline uint32_t read_u32_le(const uint8_t* src) {
#if ACT_CODEC_LITTLE_ENDIAN
    uint32_t v;
    std::memcpy(&v, src, 4);
    return v;
#else
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
#endif
}

class ParallelExecutor {
   public:
    struct Job {
        std::function<void(size_t item_idx)> fn;
        size_t total_items = 0;
        size_t max_helpers = 0;
        std::atomic<size_t> next_item{0};
        std::atomic<size_t> in_flight{0};
        std::mutex done_mtx;
        std::condition_variable done_cv;
    };

    explicit ParallelExecutor(size_t max_threads) {
        threads_.reserve(max_threads);
        for (size_t i = 0; i < max_threads; ++i) {
            threads_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~ParallelExecutor() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& th : threads_) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    size_t max_workers() const { return threads_.size() + 1; }

    template <typename Fn>
    void run_items(size_t requested_workers, size_t num_items, Fn&& fn) {
        if (num_items == 0) {
            return;
        }
        const size_t workers = std::min(requested_workers, threads_.size() + 1);
        if (num_items == 1 || workers <= 1 || threads_.empty()) {
            for (size_t i = 0; i < num_items; ++i) {
                fn(i);
            }
            return;
        }

        Job job;
        job.fn = std::forward<Fn>(fn);
        job.total_items = num_items;
        job.max_helpers = workers - 1;

        {
            std::lock_guard<std::mutex> lk(mtx_);
            jobs_.push_back(&job);
        }
        cv_.notify_all();

        for (;;) {
            const size_t idx = job.next_item.fetch_add(1, std::memory_order_relaxed);
            if (idx >= num_items) {
                break;
            }
            job.fn(idx);
        }

        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = std::find(jobs_.begin(), jobs_.end(), &job);
            if (it != jobs_.end()) {
                jobs_.erase(it);
            }
        }
        std::unique_lock<std::mutex> dlk(job.done_mtx);
        job.done_cv.wait(dlk, [&]() {
            return job.in_flight.load(std::memory_order_acquire) == 0;
        });
    }

   private:
    void worker_loop() {
        for (;;) {
            Job* job = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [&]() {
                    if (stop_) {
                        return true;
                    }
                    for (Job* j : jobs_) {
                        if (j->next_item.load(std::memory_order_relaxed) < j->total_items &&
                            j->in_flight.load(std::memory_order_relaxed) < j->max_helpers) {
                            return true;
                        }
                    }
                    return false;
                });
                if (stop_) {
                    return;
                }
                for (Job* j : jobs_) {
                    if (j->next_item.load(std::memory_order_relaxed) < j->total_items &&
                        j->in_flight.load(std::memory_order_relaxed) < j->max_helpers) {
                        job = j;
                        job->in_flight.fetch_add(1, std::memory_order_acq_rel);
                        break;
                    }
                }
            }
            if (job != nullptr) {
                for (;;) {
                    const size_t idx = job->next_item.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= job->total_items) {
                        break;
                    }
                    job->fn(idx);
                }
                std::lock_guard<std::mutex> dlk(job->done_mtx);
                if (job->in_flight.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    job->done_cv.notify_one();
                }
            }
        }
    }

    std::mutex mtx_;
    std::condition_variable cv_;
    std::vector<Job*> jobs_;
    bool stop_ = false;
    std::vector<std::thread> threads_;
};

ParallelExecutor& get_worker_pool() {
    static ParallelExecutor pool(std::max<size_t>(1, std::thread::hardware_concurrency()));
    return pool;
}

#if ACT_CODEC_USE_NEON || ACT_CODEC_USE_X86_SIMD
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

#endif

#if ACT_CODEC_USE_NEON || ACT_CODEC_USE_SSSE3
alignas(16) constexpr uint8_t kMsbBitWeights[16] = {
    128, 64, 32, 16, 8, 4, 2, 1,
    128, 64, 32, 16, 8, 4, 2, 1,
};
alignas(16) constexpr uint8_t kDup1Idx[16] = {
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1,
};
#endif

#if ACT_CODEC_USE_NEON
alignas(16) constexpr uint8_t kLsbBitWeights[16] = {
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
alignas(16) constexpr int8_t kShift4Enc[16] = {
    4, 0, 4, 0, 4, 0, 4, 0,
    4, 0, 4, 0, 4, 0, 4, 0,
};
alignas(16) constexpr uint8_t kPack3Idx[8] = {2, 1, 0, 10, 9, 8, 0, 0};

alignas(16) constexpr uint8_t kDup2Idx[16] = {
    0, 0, 0, 0, 1, 1, 1, 1,
    2, 2, 2, 2, 3, 3, 3, 3,
};
alignas(16) constexpr int8_t kShift2Dec[16] = {
    -6, -4, -2, 0, -6, -4, -2, 0,
    -6, -4, -2, 0, -6, -4, -2, 0,
};
alignas(16) constexpr uint8_t kUnpack3HiIdx[16] = {
    0, 0, 0, 1, 1, 1, 2, 2,
    3, 3, 3, 4, 4, 4, 5, 5,
};
alignas(16) constexpr uint8_t kUnpack3LoIdx[16] = {
    6, 6, 1, 6, 6, 2, 6, 6,
    6, 6, 4, 6, 6, 5, 6, 6,
};
alignas(16) constexpr int8_t kUnpack3HiShift[16] = {
    -5, -2, 1, -4, -1, 2, -3, 0,
    -5, -2, 1, -4, -1, 2, -3, 0,
};
alignas(16) constexpr int8_t kUnpack3LoShift[16] = {
    0, 0, -7, 0, 0, -6, 0, 0,
    0, 0, -7, 0, 0, -6, 0, 0,
};
#endif

#if ACT_CODEC_USE_AVX2
alignas(32) constexpr uint8_t kMsbBitWeights256[32] = {
    128, 64, 32, 16, 8, 4, 2, 1,
    128, 64, 32, 16, 8, 4, 2, 1,
    128, 64, 32, 16, 8, 4, 2, 1,
    128, 64, 32, 16, 8, 4, 2, 1,
};
alignas(32) constexpr uint8_t kDup1Idx256[32] = {
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3,
};
alignas(32) constexpr int8_t kRev8Idx256[32] = {
    7, 6, 5, 4, 3, 2, 1, 0,
    15, 14, 13, 12, 11, 10, 9, 8,
    7, 6, 5, 4, 3, 2, 1, 0,
    15, 14, 13, 12, 11, 10, 9, 8,
};
alignas(32) constexpr int8_t kMul2A256[32] = {
    4, 1, 4, 1, 4, 1, 4, 1,
    4, 1, 4, 1, 4, 1, 4, 1,
    4, 1, 4, 1, 4, 1, 4, 1,
    4, 1, 4, 1, 4, 1, 4, 1,
};
alignas(32) constexpr int16_t kMul2B256[16] = {
    16, 1, 16, 1, 16, 1, 16, 1,
    16, 1, 16, 1, 16, 1, 16, 1,
};
alignas(32) constexpr int8_t kPack2Idx256[32] = {
    0, 4, 8, 12, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1,
    0, 4, 8, 12, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1,
};
alignas(32) constexpr int8_t kMul3A256[32] = {
    8, 1, 8, 1, 8, 1, 8, 1,
    8, 1, 8, 1, 8, 1, 8, 1,
    8, 1, 8, 1, 8, 1, 8, 1,
    8, 1, 8, 1, 8, 1, 8, 1,
};
alignas(32) constexpr int16_t kMul3B256[16] = {
    64, 1, 64, 1, 64, 1, 64, 1,
    64, 1, 64, 1, 64, 1, 64, 1,
};
alignas(32) constexpr int8_t kPack3Idx256[32] = {
    2, 1, 0, 10, 9, 8, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1,
    2, 1, 0, 10, 9, 8, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1,
};
alignas(32) constexpr int8_t kMul4A256[32] = {
    16, 1, 16, 1, 16, 1, 16, 1,
    16, 1, 16, 1, 16, 1, 16, 1,
    16, 1, 16, 1, 16, 1, 16, 1,
    16, 1, 16, 1, 16, 1, 16, 1,
};
alignas(32) constexpr int8_t kUnpack3Shuf256[32] = {
    1, 0, 1, 0, 1, 0, 2, 1, 2, 1, 2, 1, 2, 1, -1, 2,
    4, 3, 4, 3, 4, 3, 5, 4, 5, 4, 5, 4, 5, 4, -1, 5,
};
alignas(32) constexpr int8_t kUnpack3Shuf256Hi[32] = {
    3, 2, 3, 2, 3, 2, 4, 3, 4, 3, 4, 3, 4, 3, -1, 4,
    6, 5, 6, 5, 6, 5, 7, 6, 7, 6, 7, 6, 7, 6, -1, 7,
};
alignas(32) constexpr uint16_t kUnpack3Mul256[16] = {
    8, 64, 512, 16, 128, 1024, 8192, 256,
    8, 64, 512, 16, 128, 1024, 8192, 256,
};
alignas(64) constexpr uint8_t kAddByte8[9][8] = {
    {0, 0, 0, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 1, 1},
    {2, 2, 2, 2, 2, 2, 2, 2},
    {3, 3, 3, 3, 3, 3, 3, 3},
    {4, 4, 4, 4, 4, 4, 4, 4},
    {5, 5, 5, 5, 5, 5, 5, 5},
    {6, 6, 6, 6, 6, 6, 6, 6},
    {7, 7, 7, 7, 7, 7, 7, 7},
    {8, 8, 8, 8, 8, 8, 8, 8},
};
#elif ACT_CODEC_USE_SSSE3
alignas(16) constexpr int8_t kRev8Idx[16] = {
    7, 6, 5, 4, 3, 2, 1, 0,
    15, 14, 13, 12, 11, 10, 9, 8,
};
alignas(16) constexpr int8_t kMul2A[16] = {
    4, 1, 4, 1, 4, 1, 4, 1,
    4, 1, 4, 1, 4, 1, 4, 1,
};
alignas(16) constexpr int16_t kMul2B[8] = {
    16, 1, 16, 1, 16, 1, 16, 1,
};
alignas(16) constexpr int8_t kPack2Idx[16] = {
    0, 4, 8, 12, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1,
};
alignas(16) constexpr int8_t kMul3A[16] = {
    8, 1, 8, 1, 8, 1, 8, 1,
    8, 1, 8, 1, 8, 1, 8, 1,
};
alignas(16) constexpr int16_t kMul3B[8] = {
    64, 1, 64, 1, 64, 1, 64, 1,
};
alignas(16) constexpr int8_t kPack3IdxX86[16] = {
    2, 1, 0, 10, 9, 8, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1,
};
alignas(16) constexpr int8_t kMul4A[16] = {
    16, 1, 16, 1, 16, 1, 16, 1,
    16, 1, 16, 1, 16, 1, 16, 1,
};
alignas(16) constexpr int8_t kUnpack3ShufLo[16] = {
    1, 0, 1, 0, 1, 0, 2, 1, 2, 1, 2, 1, 2, 1, 6, 2,
};
alignas(16) constexpr int8_t kUnpack3ShufHi[16] = {
    4, 3, 4, 3, 4, 3, 5, 4, 5, 4, 5, 4, 5, 4, 6, 5,
};
alignas(16) constexpr uint16_t kUnpack3Mul128[8] = {
    8, 64, 512, 16, 128, 1024, 8192, 256,
};
#endif

std::pair<uint8_t, uint64_t> best_contiguous_window(const uint32_t hist[256], uint32_t width, uint32_t min_exp) {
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

Prior fit_prior_from_hist(
    const uint32_t hist[256],
    size_t n,
    Selector selector,
    uint8_t fixed_nbits,
    uint8_t codebook_version) {
    Prior p;
    p.codebook_version = codebook_version;
    if (n == 0) {
        p.nbits = (fixed_nbits >= 1 && fixed_nbits <= 4) ? fixed_nbits : 3;
        p.base_exp = 123;
        p.zero_aware = false;
        return p;
    }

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

        constexpr std::array<uint8_t, 3> cands = {2, 3, 4};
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
        auto [base_exp, kept] = best_contiguous_window(hist, width, 0);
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
        auto [base_exp, nz_kept] = best_contiguous_window(hist, nz_width, 1);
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

size_t estimate_exceptions_from_hist(const uint32_t hist[256], size_t n, uint8_t nbits, uint8_t base_exp, bool zero_aware) {
    uint64_t kept = 0;
    if (zero_aware) {
        kept += hist[0];
        const uint32_t width = (1u << nbits) - 2u;
        const uint32_t end_e = std::min<uint32_t>(256u, static_cast<uint32_t>(base_exp) + width);
        for (uint32_t e = std::max<uint32_t>(1u, base_exp); e < end_e; ++e) {
            kept += hist[e];
        }
    } else {
        const uint32_t width = (1u << nbits) - 1u;
        const uint32_t end_e = std::min<uint32_t>(256u, static_cast<uint32_t>(base_exp) + width);
        for (uint32_t e = static_cast<uint32_t>(base_exp); e < end_e; ++e) {
            kept += hist[e];
        }
    }
    return n - static_cast<size_t>(kept);
}

void write_header(uint8_t* dst, const Header& h) {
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

bool parse_header(const uint8_t* src, size_t in_size, Header& h) {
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

void encode_raw_payload(const uint16_t* data, size_t n, uint8_t codebook_version, uint8_t block_shift, std::vector<uint8_t>& out) {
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
    if (n > 0) {
#if ACT_CODEC_LITTLE_ENDIAN
        std::memcpy(body, data, n * 2);
#else
        for (size_t i = 0; i < n; ++i) {
            write_u16_le(body + i * 2, data[i]);
        }
#endif
    }
}

template <int NBITS, bool ZERO_AWARE>
inline uint8_t map_exp_scalar(uint8_t exp, uint8_t base_exp, uint8_t eff_width) {
    const uint8_t diff = static_cast<uint8_t>(exp - base_exp);
    if constexpr (ZERO_AWARE) {
        if (exp == 0u) {
            return 1u;
        }
        return (diff < eff_width) ? static_cast<uint8_t>(diff + 2u) : 0u;
    } else {
        return (diff < eff_width) ? static_cast<uint8_t>(diff + 1u) : 0u;
    }
}

template <int NBITS>
inline void write_lane_scalar(uint8_t* out_lane, uint32_t packed) {
    if constexpr (NBITS == 1) {
        out_lane[0] = static_cast<uint8_t>(packed & 0xFFu);
    } else if constexpr (NBITS == 2) {
        out_lane[0] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
        out_lane[1] = static_cast<uint8_t>(packed & 0xFFu);
    } else if constexpr (NBITS == 3) {
        out_lane[0] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
        out_lane[1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
        out_lane[2] = static_cast<uint8_t>(packed & 0xFFu);
    } else {
        out_lane[0] = static_cast<uint8_t>((packed >> 24) & 0xFFu);
        out_lane[1] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
        out_lane[2] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
        out_lane[3] = static_cast<uint8_t>(packed & 0xFFu);
    }
}

template <int NBITS>
inline uint32_t read_lane_scalar(const uint8_t* lane_ptr) {
    if constexpr (NBITS == 1) {
        return static_cast<uint32_t>(lane_ptr[0]);
    } else if constexpr (NBITS == 2) {
        return (static_cast<uint32_t>(lane_ptr[0]) << 8) |
               static_cast<uint32_t>(lane_ptr[1]);
    } else if constexpr (NBITS == 3) {
        return (static_cast<uint32_t>(lane_ptr[0]) << 16) |
               (static_cast<uint32_t>(lane_ptr[1]) << 8) |
               static_cast<uint32_t>(lane_ptr[2]);
    } else {
        return (static_cast<uint32_t>(lane_ptr[0]) << 24) |
               (static_cast<uint32_t>(lane_ptr[1]) << 16) |
               (static_cast<uint32_t>(lane_ptr[2]) << 8) |
               static_cast<uint32_t>(lane_ptr[3]);
    }
}

#if ACT_CODEC_USE_NEON
inline uint16_t neon_exc_masks(uint8x16_t is_exc, uint8x16_t bit_w) {
    const uint8x16_t bits = vandq_u8(is_exc, bit_w);
    const uint8x16_t p1 = vpaddq_u8(bits, bits);
    const uint8x16_t p2 = vpaddq_u8(p1, p1);
    const uint8x16_t p3 = vpaddq_u8(p2, p2);
    return vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0);
}

template <int NBITS>
inline void pack_codes16_neon(uint8x16_t codes, uint8_t* exp_out) {
    if constexpr (NBITS == 1) {
        const uint8x16_t bits = vshlq_u8(codes, vld1q_s8(kShift1Enc));
        exp_out[0] = vaddv_u8(vget_low_u8(bits));
        exp_out[1] = vaddv_u8(vget_high_u8(bits));
    } else if constexpr (NBITS == 2) {
        const uint8x16_t s = vshlq_u8(codes, vld1q_s8(kShift2Enc));
        const uint8x16_t p1 = vpaddq_u8(s, s);
        const uint8x16_t p2 = vpaddq_u8(p1, p1);
        const uint32_t out4 = vgetq_lane_u32(vreinterpretq_u32_u8(p2), 0);
        std::memcpy(exp_out, &out4, 4);
    } else if constexpr (NBITS == 3) {
        const uint64x2_t bw = vreinterpretq_u64_u8(vrev64q_u8(codes));
        const uint64x2_t p = vorrq_u64(
            vandq_u64(vshrq_n_u64(bw, 5), vdupq_n_u64(0x0038003800380038ULL)),
            vandq_u64(bw, vdupq_n_u64(0x0007000700070007ULL)));
        const uint64x2_t q = vorrq_u64(
            vandq_u64(vshrq_n_u64(p, 10), vdupq_n_u64(0x00000FC000000FC0ULL)),
            vandq_u64(p, vdupq_n_u64(0x0000003F0000003FULL)));
        const uint64x2_t pk = vorrq_u64(
            vshrq_n_u64(q, 20),
            vandq_u64(q, vdupq_n_u64(0x0000000000000FFFULL)));
        const uint8x8_t out6 = vqtbl1_u8(vreinterpretq_u8_u64(pk), vld1_u8(kPack3Idx));
        const uint32_t w0 = vget_lane_u32(vreinterpret_u32_u8(out6), 0);
        const uint16_t w1 = vget_lane_u16(vreinterpret_u16_u8(out6), 2);
        std::memcpy(exp_out, &w0, 4);
        std::memcpy(exp_out + 4, &w1, 2);
    } else {
        const uint8x16_t s = vshlq_u8(codes, vld1q_s8(kShift4Enc));
        const uint8x16_t p = vpaddq_u8(s, s);
        vst1_u8(exp_out, vget_low_u8(p));
    }
}

template <int NBITS>
inline uint8x16_t unpack_codes16_neon(const uint8_t* exp_ptr) {
    if constexpr (NBITS == 1) {
        uint16_t raw16;
        std::memcpy(&raw16, exp_ptr, 2);
        const uint8x16_t dup = vqtbl1q_u8(
            vreinterpretq_u8_u16(vdupq_n_u16(raw16)),
            vld1q_u8(kDup1Idx));
        return vshrq_n_u8(vtstq_u8(dup, vld1q_u8(kMsbBitWeights)), 7);
    } else if constexpr (NBITS == 2) {
        uint32_t raw32;
        std::memcpy(&raw32, exp_ptr, 4);
        const uint8x16_t dup = vqtbl1q_u8(
            vreinterpretq_u8_u32(vdupq_n_u32(raw32)),
            vld1q_u8(kDup2Idx));
        return vandq_u8(vshlq_u8(dup, vld1q_s8(kShift2Dec)), vdupq_n_u8(0x03u));
    } else if constexpr (NBITS == 3) {
        uint32_t w0;
        uint16_t w1;
        std::memcpy(&w0, exp_ptr, 4);
        std::memcpy(&w1, exp_ptr + 4, 2);
        const uint64_t raw64 = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
        const uint8x16_t raw = vreinterpretq_u8_u64(vdupq_n_u64(raw64));
        const uint8x16_t hi_bytes = vqtbl1q_u8(raw, vld1q_u8(kUnpack3HiIdx));
        const uint8x16_t lo_bytes = vqtbl1q_u8(raw, vld1q_u8(kUnpack3LoIdx));
        const uint8x16_t p1 = vshlq_u8(hi_bytes, vld1q_s8(kUnpack3HiShift));
        const uint8x16_t p2 = vshlq_u8(lo_bytes, vld1q_s8(kUnpack3LoShift));
        return vandq_u8(vorrq_u8(p1, p2), vdupq_n_u8(0x07u));
    } else {
        const uint8x8_t v = vld1_u8(exp_ptr);
        const uint8x8_t hi = vshr_n_u8(v, 4);
        const uint8x8_t lo = vand_u8(v, vdup_n_u8(0x0Fu));
        return vcombine_u8(vzip1_u8(hi, lo), vzip2_u8(hi, lo));
    }
}
#elif ACT_CODEC_USE_AVX2
inline __m256i combine_128_avx2(__m128i lo, __m128i hi) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

inline void split_bf16_32_avx2(const uint16_t* ptr, __m256i& sm, __m256i& exp_perm) {
    const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 16));
    const __m256i m80 = _mm256_set1_epi16(0x0080);
    const __m256i m7f = _mm256_set1_epi16(0x007F);
    const __m256i mff = _mm256_set1_epi16(0x00FF);
    const __m256i sm16_0 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v0, 8), m80), _mm256_and_si256(v0, m7f));
    const __m256i sm16_1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v1, 8), m80), _mm256_and_si256(v1, m7f));
    const __m256i ex16_0 = _mm256_and_si256(_mm256_srli_epi16(v0, 7), mff);
    const __m256i ex16_1 = _mm256_and_si256(_mm256_srli_epi16(v1, 7), mff);
    sm = _mm256_permute4x64_epi64(_mm256_packus_epi16(sm16_0, sm16_1), 0xD8);
    // Keep in-lane layout [L0(0..7), L2(16..23) | L1(8..15), L3(24..31)] to avoid an extra vpermq.
    exp_perm = _mm256_packus_epi16(ex16_0, ex16_1);
}

template <int NBITS>
inline void pack_codes32_avx2(__m256i codes_perm, uint8_t* exp_out) {
    if constexpr (NBITS == 1) {
        const __m256i rev = _mm256_shuffle_epi8(
            codes_perm, _mm256_load_si256(reinterpret_cast<const __m256i*>(kRev8Idx256)));
        const __m256i shifted = _mm256_slli_epi16(rev, 7);
        const uint32_t raw = static_cast<uint32_t>(_mm256_movemask_epi8(shifted));
        const uint32_t out4 = (raw & 0xFF0000FFu) |
                              ((raw & 0x00FF0000u) >> 8) |
                              ((raw & 0x0000FF00u) << 8);
        std::memcpy(exp_out, &out4, 4);
    } else if constexpr (NBITS == 2) {
        const __m256i t1 = _mm256_maddubs_epi16(
            codes_perm, _mm256_load_si256(reinterpret_cast<const __m256i*>(kMul2A256)));
        const __m256i t2 = _mm256_madd_epi16(
            t1, _mm256_load_si256(reinterpret_cast<const __m256i*>(kMul2B256)));
        const __m256i shuf = _mm256_shuffle_epi8(
            t2, _mm256_load_si256(reinterpret_cast<const __m256i*>(kPack2Idx256)));
        const uint32_t w02 = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(shuf)));
        const uint32_t w13 = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_extracti128_si256(shuf, 1)));
        const uint64_t out8 = static_cast<uint64_t>(w02 & 0xFFFFu) |
                              (static_cast<uint64_t>(w13 & 0xFFFFu) << 16) |
                              (static_cast<uint64_t>(w02 >> 16) << 32) |
                              (static_cast<uint64_t>(w13 >> 16) << 48);
        std::memcpy(exp_out, &out8, 8);
    } else if constexpr (NBITS == 3) {
        const __m256i t1 = _mm256_maddubs_epi16(
            codes_perm, _mm256_load_si256(reinterpret_cast<const __m256i*>(kMul3A256)));
        const __m256i t2 = _mm256_madd_epi16(
            t1, _mm256_load_si256(reinterpret_cast<const __m256i*>(kMul3B256)));
        const __m256i pk = _mm256_or_si256(_mm256_slli_epi64(t2, 12), _mm256_srli_epi64(t2, 32));
        const __m256i shuf = _mm256_shuffle_epi8(
            pk, _mm256_load_si256(reinterpret_cast<const __m256i*>(kPack3Idx256)));
        const uint64_t p02 = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm256_castsi256_si128(shuf)));
        const uint64_t p13 = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm256_extracti128_si256(shuf, 1)));
        const uint64_t l0 = p02 & 0xFFFFFFULL;
        const uint64_t l2 = (p02 >> 24) & 0xFFFFFFULL;
        const uint64_t l1 = p13 & 0xFFFFFFULL;
        const uint64_t l3 = (p13 >> 24) & 0xFFFFFFULL;
        const uint64_t out_lo8 = l0 | (l1 << 24) | (l2 << 48);
        const uint32_t out_hi4 = static_cast<uint32_t>((l2 >> 16) | (l3 << 8));
        std::memcpy(exp_out, &out_lo8, 8);
        std::memcpy(exp_out + 8, &out_hi4, 4);
    } else {
        const __m256i t1 = _mm256_maddubs_epi16(
            codes_perm, _mm256_load_si256(reinterpret_cast<const __m256i*>(kMul4A256)));
        const __m128i p = _mm_packus_epi16(
            _mm256_castsi256_si128(t1), _mm256_extracti128_si256(t1, 1));
        const __m128i res = _mm_shuffle_epi32(p, _MM_SHUFFLE(3, 1, 2, 0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(exp_out), res);
    }
}

template <int NBITS>
inline __m256i unpack_codes32_avx2(const uint8_t* exp_ptr) {
    if constexpr (NBITS == 1) {
        uint32_t raw32;
        std::memcpy(&raw32, exp_ptr, 4);
        const __m256i dup = _mm256_shuffle_epi8(
            _mm256_set1_epi32(static_cast<int>(raw32)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(kDup1Idx256)));
        const __m256i msb_w = _mm256_load_si256(reinterpret_cast<const __m256i*>(kMsbBitWeights256));
        return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(dup, msb_w), msb_w), _mm256_set1_epi8(1));
    } else if constexpr (NBITS == 2) {
        uint32_t lo32;
        uint32_t hi32;
        std::memcpy(&lo32, exp_ptr, 4);
        std::memcpy(&hi32, exp_ptr + 4, 4);
        const __m256i v = combine_128_avx2(
            _mm_cvtsi32_si128(static_cast<int>(lo32)),
            _mm_cvtsi32_si128(static_cast<int>(hi32)));
        const __m256i m3 = _mm256_set1_epi8(0x03);
        const __m256i g0 = _mm256_and_si256(_mm256_srli_epi16(v, 6), m3);
        const __m256i g1 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m3);
        const __m256i g2 = _mm256_and_si256(_mm256_srli_epi16(v, 2), m3);
        const __m256i g3 = _mm256_and_si256(v, m3);
        return _mm256_unpacklo_epi16(_mm256_unpacklo_epi8(g0, g1), _mm256_unpacklo_epi8(g2, g3));
    } else if constexpr (NBITS == 3) {
        const __m256i raw0 = _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(exp_ptr)));
        const __m256i raw1 = _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(exp_ptr + 4)));
        const __m256i mul256 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kUnpack3Mul256));
        const __m256i seven16 = _mm256_set1_epi16(7);
        const __m256i m0 = _mm256_and_si256(
            _mm256_mulhi_epu16(
                _mm256_shuffle_epi8(raw0, _mm256_load_si256(reinterpret_cast<const __m256i*>(kUnpack3Shuf256))),
                mul256),
            seven16);
        const __m256i m1 = _mm256_and_si256(
            _mm256_mulhi_epu16(
                _mm256_shuffle_epi8(raw1, _mm256_load_si256(reinterpret_cast<const __m256i*>(kUnpack3Shuf256Hi))),
                mul256),
            seven16);
        return _mm256_permute4x64_epi64(_mm256_packus_epi16(m0, m1), 0xD8);
    } else {
        const __m256i v = combine_128_avx2(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(exp_ptr)),
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(exp_ptr + 8)));
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);
        const __m256i lo = _mm256_and_si256(v, m0f);
        return _mm256_unpacklo_epi8(hi, lo);
    }
}

template <bool NT = false>
inline void reassemble_bf16_32_avx2(__m256i sm, __m256i exp, uint16_t* out_ptr) {
    const __m256i m7f = _mm256_set1_epi8(0x7F);
    const __m256i m80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i lo_b = _mm256_or_si256(_mm256_and_si256(sm, m7f), _mm256_and_si256(_mm256_slli_epi16(exp, 7), m80));
    const __m256i hi_b = _mm256_or_si256(_mm256_and_si256(sm, m80), _mm256_and_si256(_mm256_srli_epi16(exp, 1), m7f));
    const __m256i u_lo = _mm256_unpacklo_epi8(lo_b, hi_b);
    const __m256i u_hi = _mm256_unpackhi_epi8(lo_b, hi_b);
    const __m256i r0 = _mm256_permute2x128_si256(u_lo, u_hi, 0x20);
    const __m256i r1 = _mm256_permute2x128_si256(u_lo, u_hi, 0x31);
    if constexpr (NT) {
        _mm256_stream_si256(reinterpret_cast<__m256i*>(out_ptr), r0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(out_ptr + 16), r1);
    } else {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_ptr), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_ptr + 16), r1);
    }
}
#elif ACT_CODEC_USE_SSSE3
inline void split_bf16_16_ssse3(const uint16_t* ptr, __m128i& sm, __m128i& exp) {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + 8));
    const __m128i m80 = _mm_set1_epi16(0x0080);
    const __m128i m7f = _mm_set1_epi16(0x007F);
    const __m128i mff = _mm_set1_epi16(0x00FF);
    const __m128i sm0 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(v0, 8), m80), _mm_and_si128(v0, m7f));
    const __m128i sm1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(v1, 8), m80), _mm_and_si128(v1, m7f));
    const __m128i ex0 = _mm_and_si128(_mm_srli_epi16(v0, 7), mff);
    const __m128i ex1 = _mm_and_si128(_mm_srli_epi16(v1, 7), mff);
    sm = _mm_packus_epi16(sm0, sm1);
    exp = _mm_packus_epi16(ex0, ex1);
}

template <int NBITS>
inline void pack_codes16_ssse3(__m128i codes, uint8_t* exp_out) {
    if constexpr (NBITS == 1) {
        const __m128i rev = _mm_shuffle_epi8(codes, _mm_load_si128(reinterpret_cast<const __m128i*>(kRev8Idx)));
        const __m128i shifted = _mm_slli_epi16(rev, 7);
        const uint16_t out2 = static_cast<uint16_t>(_mm_movemask_epi8(shifted));
        std::memcpy(exp_out, &out2, 2);
    } else if constexpr (NBITS == 2) {
        const __m128i t1 = _mm_maddubs_epi16(codes, _mm_load_si128(reinterpret_cast<const __m128i*>(kMul2A)));
        const __m128i t2 = _mm_madd_epi16(t1, _mm_load_si128(reinterpret_cast<const __m128i*>(kMul2B)));
        const __m128i shuf = _mm_shuffle_epi8(t2, _mm_load_si128(reinterpret_cast<const __m128i*>(kPack2Idx)));
        const uint32_t out4 = static_cast<uint32_t>(_mm_cvtsi128_si32(shuf));
        std::memcpy(exp_out, &out4, 4);
    } else if constexpr (NBITS == 3) {
        const __m128i t1 = _mm_maddubs_epi16(codes, _mm_load_si128(reinterpret_cast<const __m128i*>(kMul3A)));
        const __m128i t2 = _mm_madd_epi16(t1, _mm_load_si128(reinterpret_cast<const __m128i*>(kMul3B)));
        const __m128i pk = _mm_or_si128(_mm_slli_epi64(t2, 12), _mm_srli_epi64(t2, 32));
        const __m128i shuf = _mm_shuffle_epi8(pk, _mm_load_si128(reinterpret_cast<const __m128i*>(kPack3IdxX86)));
        const uint64_t out6 = static_cast<uint64_t>(_mm_cvtsi128_si64(shuf));
        std::memcpy(exp_out, &out6, 6);
    } else {
        const __m128i t1 = _mm_maddubs_epi16(codes, _mm_load_si128(reinterpret_cast<const __m128i*>(kMul4A)));
        const __m128i packed = _mm_packus_epi16(t1, t1);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(exp_out), packed);
    }
}

template <int NBITS>
inline __m128i unpack_codes16_ssse3(const uint8_t* exp_ptr) {
    if constexpr (NBITS == 1) {
        uint16_t raw16;
        std::memcpy(&raw16, exp_ptr, 2);
        const __m128i dup = _mm_shuffle_epi8(
            _mm_cvtsi32_si128(static_cast<int>(raw16)),
            _mm_load_si128(reinterpret_cast<const __m128i*>(kDup1Idx)));
        const __m128i msb_w = _mm_load_si128(reinterpret_cast<const __m128i*>(kMsbBitWeights));
        return _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(dup, msb_w), msb_w), _mm_set1_epi8(1));
    } else if constexpr (NBITS == 2) {
        uint32_t raw32;
        std::memcpy(&raw32, exp_ptr, 4);
        const __m128i v = _mm_cvtsi32_si128(static_cast<int>(raw32));
        const __m128i m3 = _mm_set1_epi8(0x03);
        const __m128i g0 = _mm_and_si128(_mm_srli_epi16(v, 6), m3);
        const __m128i g1 = _mm_and_si128(_mm_srli_epi16(v, 4), m3);
        const __m128i g2 = _mm_and_si128(_mm_srli_epi16(v, 2), m3);
        const __m128i g3 = _mm_and_si128(v, m3);
        return _mm_unpacklo_epi16(_mm_unpacklo_epi8(g0, g1), _mm_unpacklo_epi8(g2, g3));
    } else if constexpr (NBITS == 3) {
        uint32_t w0;
        uint16_t w1;
        std::memcpy(&w0, exp_ptr, 4);
        std::memcpy(&w1, exp_ptr + 4, 2);
        const uint64_t raw64 = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
        const __m128i raw128 = _mm_cvtsi64_si128(static_cast<int64_t>(raw64));
        const __m128i mul128 = _mm_load_si128(reinterpret_cast<const __m128i*>(kUnpack3Mul128));
        const __m128i seven16 = _mm_set1_epi16(7);
        const __m128i w_lo = _mm_and_si128(
            _mm_mulhi_epu16(_mm_shuffle_epi8(raw128, _mm_load_si128(reinterpret_cast<const __m128i*>(kUnpack3ShufLo))), mul128),
            seven16);
        const __m128i w_hi = _mm_and_si128(
            _mm_mulhi_epu16(_mm_shuffle_epi8(raw128, _mm_load_si128(reinterpret_cast<const __m128i*>(kUnpack3ShufHi))), mul128),
            seven16);
        return _mm_packus_epi16(w_lo, w_hi);
    } else {
        const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(exp_ptr));
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), m0f);
        const __m128i lo = _mm_and_si128(v, m0f);
        return _mm_unpacklo_epi8(hi, lo);
    }
}

inline void reassemble_bf16_16_ssse3(__m128i sm, __m128i exp, uint16_t* out_ptr) {
    const __m128i m7f = _mm_set1_epi8(0x7F);
    const __m128i m80 = _mm_set1_epi8(static_cast<char>(0x80));
    const __m128i lo_b = _mm_or_si128(_mm_and_si128(sm, m7f), _mm_and_si128(_mm_slli_epi16(exp, 7), m80));
    const __m128i hi_b = _mm_or_si128(_mm_and_si128(sm, m80), _mm_and_si128(_mm_srli_epi16(exp, 1), m7f));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out_ptr), _mm_unpacklo_epi8(lo_b, hi_b));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out_ptr + 8), _mm_unpackhi_epi8(lo_b, hi_b));
}
#endif

template <int NBITS, bool ZERO_AWARE, bool NT_STORES = false>
bool encode_block_range_impl(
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
    std::atomic<size_t>* shared_exc_counter = nullptr,
    const std::atomic<bool>* external_abort = nullptr) {
    constexpr uint32_t kWidth = ZERO_AWARE ? ((1u << NBITS) - 2u) : ((1u << NBITS) - 1u);
    const uint32_t eff_width_u32 = std::min<uint32_t>(kWidth, 256u - static_cast<uint32_t>(base_exp));
    const uint8_t eff_width = static_cast<uint8_t>(eff_width_u32);

    uint8_t* exc_ptr = exc_out_base;

#if ACT_CODEC_USE_NEON
    const uint8x16_t v_sign_mask = vdupq_n_u8(0x80u);
    const uint8x16_t v_base = vdupq_n_u8(base_exp);
    const uint8x16_t v_eff_width = vdupq_n_u8(eff_width);
    const uint8x16_t v_one = vdupq_n_u8(1u);
    [[maybe_unused]] const uint8x16_t v_two = vdupq_n_u8(2u);
    const uint8x16_t v_bit_w = vld1q_u8(kLsbBitWeights);
#elif ACT_CODEC_USE_AVX2
    const __m256i v_base = _mm256_set1_epi8(static_cast<char>(base_exp));
    const __m256i v_eff_m1 = _mm256_set1_epi8(static_cast<char>(eff_width - 1u));
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_one = _mm256_set1_epi8(1);
    [[maybe_unused]] const __m256i v_two = _mm256_set1_epi8(2);
    const __m128i v_eight128 = _mm_set1_epi8(8);
#elif ACT_CODEC_USE_SSSE3
    const __m128i v_base = _mm_set1_epi8(static_cast<char>(base_exp));
    const __m128i v_eff_m1 = _mm_set1_epi8(static_cast<char>(eff_width - 1u));
    const __m128i v_zero = _mm_setzero_si128();
    const __m128i v_one = _mm_set1_epi8(1);
    [[maybe_unused]] const __m128i v_two = _mm_set1_epi8(2);
#endif

    for (size_t b = b_start; b < b_end; ++b) {
        if (external_abort != nullptr && external_abort->load(std::memory_order_relaxed)) {
            out_exc_count = static_cast<uint32_t>(exc_ptr - exc_out_base);
            return false;
        }
        const uint32_t prev_exc = static_cast<uint32_t>(exc_ptr - exc_out_base);
        const size_t elem_start = b * block_size;
        const size_t elem_end = std::min(n, elem_start + block_size);
        size_t i = elem_start;

#if ACT_CODEC_USE_NEON
        for (; i + 16 <= elem_end; i += 16) {
            const uint8x16x2_t raw = vld2q_u8(reinterpret_cast<const uint8_t*>(data + i));
            const uint8x16_t lo = raw.val[0];
            const uint8x16_t hi = raw.val[1];

            const uint8x16_t sm = vbslq_u8(v_sign_mask, hi, lo);
            vst1q_u8(sign_mass + i, sm);

            const uint8x16_t exp = vsriq_n_u8(vshlq_n_u8(hi, 1), lo, 7);
            const uint8x16_t diff = vsubq_u8(exp, v_base);
            uint8x16_t codes;
            if constexpr (ZERO_AWARE) {
                const uint8x16_t is_zero = vceqzq_u8(exp);
                const uint8x16_t in_nz = vbicq_u8(vcltq_u8(diff, v_eff_width), is_zero);
                const uint8x16_t nz_code = vandq_u8(vaddq_u8(diff, v_two), in_nz);
                codes = vbslq_u8(is_zero, v_one, nz_code);
            } else {
                const uint8x16_t in_win = vcltq_u8(diff, v_eff_width);
                codes = vandq_u8(vaddq_u8(diff, v_one), in_win);
            }

            pack_codes16_neon<NBITS>(codes, exp_data + (i >> 3) * NBITS);

            const uint8x16_t is_exc = vceqzq_u8(codes);
            const uint16_t masks = neon_exc_masks(is_exc, v_bit_w);
            const uint32_t mask_lo = masks & 0xFFu;
            const uint32_t mask_hi = masks >> 8;
            const uint8x8_t packed_lo = vtbl1_u8(vget_low_u8(exp), vld1_u8(kCompactTable[mask_lo].data()));
            vst1_u8(exc_ptr, packed_lo);
            exc_ptr += kPopcnt8[mask_lo];
            const uint8x8_t packed_hi = vtbl1_u8(vget_high_u8(exp), vld1_u8(kCompactTable[mask_hi].data()));
            vst1_u8(exc_ptr, packed_hi);
            exc_ptr += kPopcnt8[mask_hi];
        }
#elif ACT_CODEC_USE_AVX2
        for (; i + 32 <= elem_end; i += 32) {
            __m256i sm, exp_perm;
            split_bf16_32_avx2(data + i, sm, exp_perm);
            if constexpr (NT_STORES) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(sign_mass + i), sm);
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(sign_mass + i), sm);
            }

            const __m256i diff = _mm256_sub_epi8(exp_perm, v_base);
            const __m256i in_win = _mm256_cmpeq_epi8(_mm256_subs_epu8(diff, v_eff_m1), v_zero);
            __m256i codes_perm;
            if constexpr (ZERO_AWARE) {
                const __m256i is_zero = _mm256_cmpeq_epi8(exp_perm, v_zero);
                const __m256i in_nz = _mm256_andnot_si256(is_zero, in_win);
                const __m256i nz_code = _mm256_and_si256(_mm256_add_epi8(diff, v_two), in_nz);
                codes_perm = _mm256_or_si256(_mm256_and_si256(is_zero, v_one), nz_code);
            } else {
                codes_perm = _mm256_and_si256(_mm256_add_epi8(diff, v_one), in_win);
            }

            pack_codes32_avx2<NBITS>(codes_perm, exp_data + (i >> 3) * NBITS);

            const uint32_t masks = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(codes_perm, v_zero)));
            // exp_perm / codes_perm layout is [L0(0..7), L2(16..23) | L1(8..15), L3(24..31)].
            const uint32_t m0 = masks & 0xFFu;
            const uint32_t m2 = (masks >> 8) & 0xFFu;
            const uint32_t m1 = (masks >> 16) & 0xFFu;
            const uint32_t m3 = masks >> 24;
            const __m128i e_lo = _mm256_castsi256_si128(exp_perm);
            const __m128i e_hi = _mm256_extracti128_si256(exp_perm, 1);

            const __m128i p0 = _mm_shuffle_epi8(
                e_lo, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kCompactTable[m0].data())));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(exc_ptr), p0);
            exc_ptr += kPopcnt8[m0];

            const __m128i p1 = _mm_shuffle_epi8(
                e_hi, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kCompactTable[m1].data())));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(exc_ptr), p1);
            exc_ptr += kPopcnt8[m1];

            const __m128i p2 = _mm_shuffle_epi8(
                e_lo, _mm_or_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(kCompactTable[m2].data())), v_eight128));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(exc_ptr), p2);
            exc_ptr += kPopcnt8[m2];

            const __m128i p3 = _mm_shuffle_epi8(
                e_hi, _mm_or_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(kCompactTable[m3].data())), v_eight128));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(exc_ptr), p3);
            exc_ptr += kPopcnt8[m3];
        }
#elif ACT_CODEC_USE_SSSE3
        for (; i + 16 <= elem_end; i += 16) {
            __m128i sm, exp;
            split_bf16_16_ssse3(data + i, sm, exp);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(sign_mass + i), sm);

            const __m128i diff = _mm_sub_epi8(exp, v_base);
            const __m128i in_win = _mm_cmpeq_epi8(_mm_subs_epu8(diff, v_eff_m1), v_zero);
            __m128i codes;
            if constexpr (ZERO_AWARE) {
                const __m128i is_zero = _mm_cmpeq_epi8(exp, v_zero);
                const __m128i in_nz = _mm_andnot_si128(is_zero, in_win);
                const __m128i nz_code = _mm_and_si128(_mm_add_epi8(diff, v_two), in_nz);
                codes = _mm_or_si128(_mm_and_si128(is_zero, v_one), nz_code);
            } else {
                codes = _mm_and_si128(_mm_add_epi8(diff, v_one), in_win);
            }

            pack_codes16_ssse3<NBITS>(codes, exp_data + (i >> 3) * NBITS);

            const uint32_t masks = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(codes, v_zero)));
            const uint32_t mask_lo = masks & 0xFFu;
            const uint32_t mask_hi = (masks >> 8) & 0xFFu;
            const __m128i packed_lo = _mm_shuffle_epi8(
                exp, _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kCompactTable[mask_lo].data())));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(exc_ptr), packed_lo);
            exc_ptr += kPopcnt8[mask_lo];
            const __m128i packed_hi = _mm_shuffle_epi8(
                _mm_srli_si128(exp, 8), _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kCompactTable[mask_hi].data())));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(exc_ptr), packed_hi);
            exc_ptr += kPopcnt8[mask_hi];
        }
#endif

        // Full 8-element lane scalar loop.
        for (; i + 8 <= elem_end; i += 8) {
            uint32_t packed = 0;
            for (size_t inner = 0; inner < 8; ++inner) {
                const uint16_t val = data[i + inner];
                sign_mass[i + inner] = static_cast<uint8_t>(((val >> 8) & 0x80u) | (val & 0x7Fu));
                const uint8_t exp = static_cast<uint8_t>((val >> 7) & 0xFFu);
                const uint8_t code = map_exp_scalar<NBITS, ZERO_AWARE>(exp, base_exp, eff_width);
                if (code == 0u) {
                    *exc_ptr++ = exp;
                } else {
                    packed |= static_cast<uint32_t>(code) << ((7u - inner) * static_cast<uint32_t>(NBITS));
                }
            }
            write_lane_scalar<NBITS>(exp_data + (i >> 3) * NBITS, packed);
        }

        // Partial tail lane (1..7 elements, only possible on final block).
        if (i < elem_end) {
            const size_t lane_count = elem_end - i;
            uint32_t packed = 0;
            for (size_t inner = 0; inner < lane_count; ++inner) {
                const uint16_t val = data[i + inner];
                sign_mass[i + inner] = static_cast<uint8_t>(((val >> 8) & 0x80u) | (val & 0x7Fu));
                const uint8_t exp = static_cast<uint8_t>((val >> 7) & 0xFFu);
                const uint8_t code = map_exp_scalar<NBITS, ZERO_AWARE>(exp, base_exp, eff_width);
                if (code == 0u) {
                    *exc_ptr++ = exp;
                } else {
                    packed |= static_cast<uint32_t>(code) << ((7u - inner) * static_cast<uint32_t>(NBITS));
                }
            }
            write_lane_scalar<NBITS>(exp_data + (i >> 3) * NBITS, packed);
        }

        const uint32_t exc_so_far = static_cast<uint32_t>(exc_ptr - exc_out_base);
        if (block_base_ptr != nullptr) {
            write_u32_le(block_base_ptr + b * 4, exc_base_offset + exc_so_far);
        }
        if (local_block_exc != nullptr) {
            local_block_exc[b - b_start] = exc_so_far;
        }
        if (shared_exc_counter != nullptr) {
            if (max_allowed_exc != std::numeric_limits<size_t>::max()) {
                const uint32_t blk_exc = exc_so_far - prev_exc;
                if (shared_exc_counter->fetch_add(blk_exc, std::memory_order_relaxed) + blk_exc > max_allowed_exc) {
                    out_exc_count = exc_so_far;
                    return false;
                }
            }
        } else if (exc_so_far > max_allowed_exc) {
            out_exc_count = exc_so_far;
            return false;
        }
    }

#if ACT_CODEC_USE_AVX2
    if constexpr (NT_STORES) {
        _mm_sfence();
    }
#endif
    out_exc_count = static_cast<uint32_t>(exc_ptr - exc_out_base);
    return true;
}

template <bool NT_STORES>
bool dispatch_encode_block_range_nt(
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
    std::atomic<size_t>* shared_exc_counter,
    const std::atomic<bool>* external_abort) {
    if (zero_aware) {
        switch (nbits) {
            case 2:
                return encode_block_range_impl<2, true, NT_STORES>(
                    data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                    exc_out_base, block_base_ptr, local_block_exc, exc_base_offset,
                    max_allowed_exc, out_exc_count, shared_exc_counter, external_abort);
            case 3:
                return encode_block_range_impl<3, true, NT_STORES>(
                    data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                    exc_out_base, block_base_ptr, local_block_exc, exc_base_offset,
                    max_allowed_exc, out_exc_count, shared_exc_counter, external_abort);
            case 4:
                return encode_block_range_impl<4, true, NT_STORES>(
                    data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                    exc_out_base, block_base_ptr, local_block_exc, exc_base_offset,
                    max_allowed_exc, out_exc_count, shared_exc_counter, external_abort);
            default:
                break;
        }
    }
    switch (nbits) {
        case 1:
            return encode_block_range_impl<1, false, NT_STORES>(
                data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                exc_out_base, block_base_ptr, local_block_exc, exc_base_offset,
                max_allowed_exc, out_exc_count, shared_exc_counter, external_abort);
        case 2:
            return encode_block_range_impl<2, false, NT_STORES>(
                data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                exc_out_base, block_base_ptr, local_block_exc, exc_base_offset,
                max_allowed_exc, out_exc_count, shared_exc_counter, external_abort);
        case 3:
            return encode_block_range_impl<3, false, NT_STORES>(
                data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                exc_out_base, block_base_ptr, local_block_exc, exc_base_offset,
                max_allowed_exc, out_exc_count, shared_exc_counter, external_abort);
        case 4:
            return encode_block_range_impl<4, false, NT_STORES>(
                data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                exc_out_base, block_base_ptr, local_block_exc, exc_base_offset,
                max_allowed_exc, out_exc_count, shared_exc_counter, external_abort);
        default:
            out_exc_count = 0;
            return false;
    }
}

bool dispatch_encode_block_range(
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
    bool use_nt_stores,
    std::atomic<size_t>* shared_exc_counter = nullptr,
    const std::atomic<bool>* external_abort = nullptr) {
#if ACT_CODEC_USE_AVX2
    const bool can_nt = use_nt_stores &&
                        (n >= (size_t{2} << 20)) &&
                        ((reinterpret_cast<std::uintptr_t>(sign_mass) & 31u) == 0) &&
                        ((block_size & 31u) == 0);
    if (can_nt) {
        return dispatch_encode_block_range_nt<true>(
            nbits, zero_aware, data, n, b_start, b_end, block_size, base_exp,
            sign_mass, exp_data, exc_out_base, block_base_ptr, local_block_exc,
            exc_base_offset, max_allowed_exc, out_exc_count, shared_exc_counter, external_abort);
    }
#else
    (void)use_nt_stores;
#endif
    return dispatch_encode_block_range_nt<false>(
        nbits, zero_aware, data, n, b_start, b_end, block_size, base_exp,
        sign_mass, exp_data, exc_out_base, block_base_ptr, local_block_exc,
        exc_base_offset, max_allowed_exc, out_exc_count, shared_exc_counter, external_abort);
}

template <int NBITS, bool NT_STORES = false>
bool decode_block_range_impl(
    size_t b_start,
    size_t b_end,
    size_t n,
    size_t block_size,
    size_t total_num_exceptions,
    const uint8_t code_lut[16],
    const uint8_t* sign_mass,
    const uint8_t* exp_data,
    const uint8_t* block_base_ptr,
    const uint8_t* invalid_exp,
    uint16_t* out) {
    constexpr uint32_t kMask = (1u << NBITS) - 1u;
    (void)total_num_exceptions;

#if ACT_CODEC_USE_NEON
    const uint8x16_t v_code_lut = vld1q_u8(code_lut);
    const uint8x16_t v_bit_w = vld1q_u8(kLsbBitWeights);
#elif ACT_CODEC_USE_AVX2
    const __m256i v_code_lut = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_lut)));
    const __m256i v_zero = _mm256_setzero_si256();
#elif ACT_CODEC_USE_SSSE3
    const __m128i v_code_lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code_lut));
    const __m128i v_zero = _mm_setzero_si128();
#endif

    for (size_t b = b_start; b < b_end; ++b) {
        const size_t elem_start = b * block_size;
        const size_t elem_end = std::min(n, elem_start + block_size);
        size_t exc_cursor = (b == 0) ? 0u : static_cast<size_t>(read_u32_le(block_base_ptr + (b - 1) * 4));
        const size_t exc_block_end = static_cast<size_t>(read_u32_le(block_base_ptr + b * 4));
        size_t i = elem_start;

#if ACT_CODEC_USE_NEON
        if (exc_cursor == exc_block_end) {
            for (; i + 16 <= elem_end; i += 16) {
                const uint8x16_t codes = unpack_codes16_neon<NBITS>(exp_data + (i >> 3) * NBITS);
                if (vminvq_u8(codes) == 0u) {
                    return false;
                }
                const uint8x16_t exp = vqtbl1q_u8(v_code_lut, codes);
                const uint8x16_t sm = vld1q_u8(sign_mass + i);
                uint8x16x2_t res;
                res.val[0] = vsliq_n_u8(sm, exp, 7);
                res.val[1] = vsriq_n_u8(sm, exp, 1);
                vst2q_u8(reinterpret_cast<uint8_t*>(out + i), res);
            }
        } else {
            for (; i + 16 <= elem_end && exc_cursor + 16 <= total_num_exceptions; i += 16) {
                const uint8x16_t codes = unpack_codes16_neon<NBITS>(exp_data + (i >> 3) * NBITS);
                uint8x16_t exp = vqtbl1q_u8(v_code_lut, codes);
                const uint8x16_t is_exc = vceqzq_u8(codes);
                const uint16_t masks = neon_exc_masks(is_exc, v_bit_w);
                const uint32_t mask_lo = masks & 0xFFu;
                const uint32_t mask_hi = masks >> 8;
                const uint8x8_t exc_lo = vtbl1_u8(vld1_u8(invalid_exp + exc_cursor), vld1_u8(kExpandTable[mask_lo].data()));
                exc_cursor += kPopcnt8[mask_lo];
                const uint8x8_t exc_hi = vtbl1_u8(vld1_u8(invalid_exp + exc_cursor), vld1_u8(kExpandTable[mask_hi].data()));
                exc_cursor += kPopcnt8[mask_hi];
                exp = vbslq_u8(is_exc, vcombine_u8(exc_lo, exc_hi), exp);

                const uint8x16_t sm = vld1q_u8(sign_mass + i);
                uint8x16x2_t res;
                res.val[0] = vsliq_n_u8(sm, exp, 7);
                res.val[1] = vsriq_n_u8(sm, exp, 1);
                vst2q_u8(reinterpret_cast<uint8_t*>(out + i), res);
            }
        }
#elif ACT_CODEC_USE_AVX2
        if (exc_cursor == exc_block_end) {
            for (; i + 32 <= elem_end; i += 32) {
                const __m256i codes = unpack_codes32_avx2<NBITS>(exp_data + (i >> 3) * NBITS);
                if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(codes, v_zero)) != 0) {
                    return false;
                }
                const __m256i exp = _mm256_shuffle_epi8(v_code_lut, codes);
                const __m256i sm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sign_mass + i));
                reassemble_bf16_32_avx2<NT_STORES>(sm, exp, out + i);
            }
        } else {
            for (; i + 32 <= elem_end && exc_cursor + 32 <= total_num_exceptions; i += 32) {
                const __m256i codes = unpack_codes32_avx2<NBITS>(exp_data + (i >> 3) * NBITS);
                const __m256i base_exp_v = _mm256_shuffle_epi8(v_code_lut, codes);
                const uint32_t masks = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(codes, v_zero)));
                const uint32_t m0 = masks & 0xFFu;
                const uint32_t m1 = (masks >> 8) & 0xFFu;
                const uint32_t m2 = (masks >> 16) & 0xFFu;
                const uint32_t m3 = masks >> 24;
                const uint32_t c0 = kPopcnt8[m0];
                const uint32_t c1 = kPopcnt8[m1];
                const uint32_t c2 = kPopcnt8[m2];
                const uint32_t c3 = kPopcnt8[m3];
                const size_t o0 = exc_cursor;
                const size_t o2 = o0 + c0 + c1;
                exc_cursor = o2 + c2 + c3;

                const __m256i raw_all = combine_128_avx2(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(invalid_exp + o0)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(invalid_exp + o2)));
                const __m128i idx01 = _mm_unpacklo_epi64(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kExpandTable[m0].data())),
                    _mm_adds_epu8(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kExpandTable[m1].data())),
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kAddByte8[c0]))));
                const __m128i idx23 = _mm_unpacklo_epi64(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kExpandTable[m2].data())),
                    _mm_adds_epu8(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kExpandTable[m3].data())),
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kAddByte8[c2]))));
                const __m256i exc_vals = _mm256_shuffle_epi8(raw_all, combine_128_avx2(idx01, idx23));
                // code_lut[0] == 0 and kExpandTable uses 0xFF (zero output on vpshufb), so OR merges cleanly.
                const __m256i exp = _mm256_or_si256(base_exp_v, exc_vals);

                const __m256i sm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sign_mass + i));
                reassemble_bf16_32_avx2<NT_STORES>(sm, exp, out + i);
            }
        }
#elif ACT_CODEC_USE_SSSE3
        if (exc_cursor == exc_block_end) {
            for (; i + 16 <= elem_end; i += 16) {
                const __m128i codes = unpack_codes16_ssse3<NBITS>(exp_data + (i >> 3) * NBITS);
                if (_mm_movemask_epi8(_mm_cmpeq_epi8(codes, v_zero)) != 0) {
                    return false;
                }
                const __m128i exp = _mm_shuffle_epi8(v_code_lut, codes);
                const __m128i sm = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sign_mass + i));
                reassemble_bf16_16_ssse3(sm, exp, out + i);
            }
        } else {
            for (; i + 16 <= elem_end && exc_cursor + 16 <= total_num_exceptions; i += 16) {
                const __m128i codes = unpack_codes16_ssse3<NBITS>(exp_data + (i >> 3) * NBITS);
                __m128i exp = _mm_shuffle_epi8(v_code_lut, codes);
                const __m128i is_exc = _mm_cmpeq_epi8(codes, v_zero);
                const uint32_t masks = static_cast<uint32_t>(_mm_movemask_epi8(is_exc));
                const uint32_t mask_lo = masks & 0xFFu;
                const uint32_t mask_hi = (masks >> 8) & 0xFFu;
                const __m128i exc_lo = _mm_shuffle_epi8(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(invalid_exp + exc_cursor)),
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kExpandTable[mask_lo].data())));
                exc_cursor += kPopcnt8[mask_lo];
                const __m128i exc_hi = _mm_shuffle_epi8(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(invalid_exp + exc_cursor)),
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(kExpandTable[mask_hi].data())));
                exc_cursor += kPopcnt8[mask_hi];
                const __m128i exc_vals = _mm_unpacklo_epi64(exc_lo, exc_hi);
                exp = _mm_or_si128(_mm_and_si128(is_exc, exc_vals), _mm_andnot_si128(is_exc, exp));

                const __m128i sm = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sign_mass + i));
                reassemble_bf16_16_ssse3(sm, exp, out + i);
            }
        }
#endif

        // Full 8-element lane scalar loop.
        for (; i + 8 <= elem_end; i += 8) {
            const uint32_t packed = read_lane_scalar<NBITS>(exp_data + (i >> 3) * NBITS);
            for (size_t inner = 0; inner < 8; ++inner) {
                const uint32_t code = (packed >> ((7u - inner) * static_cast<uint32_t>(NBITS))) & kMask;
                uint8_t exp;
                if (code == 0u) {
                    if (exc_cursor >= exc_block_end) {
                        return false;
                    }
                    exp = invalid_exp[exc_cursor++];
                } else {
                    exp = code_lut[code];
                }
                const uint8_t sm = sign_mass[i + inner];
                out[i + inner] = static_cast<uint16_t>(
                    ((static_cast<uint16_t>(sm) & 0x80u) << 8) |
                    (static_cast<uint16_t>(exp) << 7) |
                    (static_cast<uint16_t>(sm) & 0x7Fu));
            }
        }

        // Partial tail lane (1..7 elements, only possible on final block).
        if (i < elem_end) {
            const size_t count = elem_end - i;
            const uint32_t packed = read_lane_scalar<NBITS>(exp_data + (i >> 3) * NBITS);
            for (size_t inner = 0; inner < count; ++inner) {
                const uint32_t code = (packed >> ((7u - inner) * static_cast<uint32_t>(NBITS))) & kMask;
                uint8_t exp;
                if (code == 0u) {
                    if (exc_cursor >= exc_block_end) {
                        return false;
                    }
                    exp = invalid_exp[exc_cursor++];
                } else {
                    exp = code_lut[code];
                }
                const uint8_t sm = sign_mass[i + inner];
                out[i + inner] = static_cast<uint16_t>(
                    ((static_cast<uint16_t>(sm) & 0x80u) << 8) |
                    (static_cast<uint16_t>(exp) << 7) |
                    (static_cast<uint16_t>(sm) & 0x7Fu));
            }
        }

        if (exc_cursor != exc_block_end) {
            return false;
        }
    }
#if ACT_CODEC_USE_AVX2
    if constexpr (NT_STORES) {
        _mm_sfence();
    }
#endif
    return true;
}

template <bool NT_STORES>
bool dispatch_decode_block_range_nt(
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
    uint16_t* out) {
    switch (nbits) {
        case 1:
            return decode_block_range_impl<1, NT_STORES>(
                b_start, b_end, n, block_size, total_num_exceptions, code_lut, sign_mass, exp_data, block_base_ptr, invalid_exp, out);
        case 2:
            return decode_block_range_impl<2, NT_STORES>(
                b_start, b_end, n, block_size, total_num_exceptions, code_lut, sign_mass, exp_data, block_base_ptr, invalid_exp, out);
        case 3:
            return decode_block_range_impl<3, NT_STORES>(
                b_start, b_end, n, block_size, total_num_exceptions, code_lut, sign_mass, exp_data, block_base_ptr, invalid_exp, out);
        case 4:
            return decode_block_range_impl<4, NT_STORES>(
                b_start, b_end, n, block_size, total_num_exceptions, code_lut, sign_mass, exp_data, block_base_ptr, invalid_exp, out);
        default:
            return false;
    }
}

bool dispatch_decode_block_range(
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
    bool use_nt_stores) {
#if ACT_CODEC_USE_AVX2
    const bool can_nt = use_nt_stores &&
                        (n >= (size_t{2} << 20)) &&
                        ((reinterpret_cast<std::uintptr_t>(out) & 31u) == 0) &&
                        ((block_size & 15u) == 0);
    if (can_nt) {
        return dispatch_decode_block_range_nt<true>(
            b_start, b_end, n, block_size, total_num_exceptions, nbits, code_lut,
            sign_mass, exp_data, block_base_ptr, invalid_exp, out);
    }
#else
    (void)use_nt_stores;
#endif
    return dispatch_decode_block_range_nt<false>(
        b_start, b_end, n, block_size, total_num_exceptions, nbits, code_lut,
        sign_mass, exp_data, block_base_ptr, invalid_exp, out);
}

}  // namespace

const char* simd_backend_name() {
#if ACT_CODEC_USE_NEON
    return "ARM64-NEON";
#elif ACT_CODEC_USE_AVX2
    return "x86-AVX2";
#elif ACT_CODEC_USE_SSSE3
    return "x86-SSSE3";
#else
    return "Scalar";
#endif
}

size_t max_hardware_threads() {
    return std::max<size_t>(1, std::thread::hardware_concurrency());
}

size_t encoded_fixed_size(size_t n, uint8_t nbits, uint8_t block_shift) {
    if (nbits == 0) {
        return kAdacHeaderSize + n * 2;
    }
    const uint8_t bshift = std::max<uint8_t>(3, std::min<uint8_t>(20, block_shift));
    const size_t block_size = size_t{1} << bshift;
    const size_t num_blocks = (n + block_size - 1) / block_size;
    const size_t num_lanes = (n + 7) / 8;
    return kAdacHeaderSize + n + num_lanes * nbits + num_blocks * 4;
}

size_t encoded_max_size(size_t n) {
    return kAdacHeaderSize + n * 2;
}

void write_adac_header(uint8_t* dst, const Header& h) {
    write_header(dst, h);
}

bool parse_adac_header(const uint8_t* src, size_t in_size, Header& h) {
    return parse_header(src, in_size, h);
}

void build_decode_lut(const Header& h, uint8_t code_lut[16]) {
    std::fill(code_lut, code_lut + 16, uint8_t{0});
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
}

bool encode_raw_into(
    const uint16_t* data,
    size_t n,
    uint8_t codebook_version,
    uint8_t block_shift,
    uint8_t* out,
    size_t out_cap) {
    if (n > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    const size_t need = kAdacHeaderSize + n * 2;
    if (out == nullptr || out_cap < need || (n > 0 && data == nullptr)) {
        return false;
    }
    Header h;
    h.nbits = 0;
    h.flags = 0;
    h.base_exp = 0;
    h.codebook_version = codebook_version;
    h.block_shift = std::max<uint8_t>(3, std::min<uint8_t>(20, block_shift));
    h.num_elements = static_cast<uint32_t>(n);
    h.num_exceptions = 0;
    write_header(out, h);
    uint8_t* body = out + kAdacHeaderSize;
    if (n > 0) {
#if ACT_CODEC_LITTLE_ENDIAN
        std::memcpy(body, data, n * 2);
#else
        for (size_t i = 0; i < n; ++i) {
            write_u16_le(body + i * 2, data[i]);
        }
#endif
    }
    return true;
}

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
    bool use_nt_stores) {
    return dispatch_encode_block_range(
        nbits, zero_aware, data, n, b_start, b_end, block_size, base_exp,
        sign_mass, exp_data, exc_out_base, block_base_ptr, local_block_exc,
        exc_base_offset, max_allowed_exc, out_exc_count, use_nt_stores);
}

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
    bool use_nt_stores) {
    return dispatch_decode_block_range(
        b_start, b_end, n, block_size, total_num_exceptions, nbits, code_lut,
        sign_mass, exp_data, block_base_ptr, invalid_exp, out, use_nt_stores);
}

void compute_exponent_histogram(const uint16_t* data, size_t n, uint32_t hist[256]) {
    uint32_t h0[256] = {0};
    uint32_t h1[256] = {0};
    uint32_t h2[256] = {0};
    uint32_t h3[256] = {0};

    size_t i = 0;
#if ACT_CODEC_LITTLE_ENDIAN
    for (; i + 8 <= n; i += 8) {
        uint64_t w0, w1;
        std::memcpy(&w0, data + i, 8);
        std::memcpy(&w1, data + i + 4, 8);
        h0[(w0 >> 7) & 0xFFu] += 1;
        h1[(w0 >> 23) & 0xFFu] += 1;
        h2[(w0 >> 39) & 0xFFu] += 1;
        h3[(w0 >> 55) & 0xFFu] += 1;
        h0[(w1 >> 7) & 0xFFu] += 1;
        h1[(w1 >> 23) & 0xFFu] += 1;
        h2[(w1 >> 39) & 0xFFu] += 1;
        h3[(w1 >> 55) & 0xFFu] += 1;
    }
#else
    for (; i + 4 <= n; i += 4) {
        h0[(data[i] >> 7) & 0xFFu] += 1;
        h1[(data[i + 1] >> 7) & 0xFFu] += 1;
        h2[(data[i + 2] >> 7) & 0xFFu] += 1;
        h3[(data[i + 3] >> 7) & 0xFFu] += 1;
    }
#endif
    for (; i < n; ++i) {
        h0[(data[i] >> 7) & 0xFFu] += 1;
    }
    for (size_t e = 0; e < 256; ++e) {
        hist[e] = h0[e] + h1[e] + h2[e] + h3[e];
    }
}

size_t compute_exponent_histogram_sampled(
    const uint16_t* data,
    size_t n,
    uint32_t hist[256],
    size_t sample_stride) {
    if (n == 0 || data == nullptr) {
        std::fill(hist, hist + 256, 0u);
        return 0;
    }
    if (n <= 65536 || sample_stride <= 1) {
        compute_exponent_histogram(data, n, hist);
        return n;
    }

    uint32_t h0[256] = {0};
    uint32_t h1[256] = {0};
    uint32_t h2[256] = {0};
    uint32_t h3[256] = {0};
    size_t sampled = 0;
    const size_t step = size_t{32} * sample_stride;

    for (size_t base = 0; base < n; base += step) {
        const size_t chunk = std::min<size_t>(32, n - base);
        const uint16_t* p = data + base;
        size_t i = 0;
#if ACT_CODEC_LITTLE_ENDIAN
        for (; i + 8 <= chunk; i += 8) {
            uint64_t w0, w1;
            std::memcpy(&w0, p + i, 8);
            std::memcpy(&w1, p + i + 4, 8);
            h0[(w0 >> 7) & 0xFFu] += 1;
            h1[(w0 >> 23) & 0xFFu] += 1;
            h2[(w0 >> 39) & 0xFFu] += 1;
            h3[(w0 >> 55) & 0xFFu] += 1;
            h0[(w1 >> 7) & 0xFFu] += 1;
            h1[(w1 >> 23) & 0xFFu] += 1;
            h2[(w1 >> 39) & 0xFFu] += 1;
            h3[(w1 >> 55) & 0xFFu] += 1;
        }
#else
        for (; i + 4 <= chunk; i += 4) {
            h0[(p[i] >> 7) & 0xFFu] += 1;
            h1[(p[i + 1] >> 7) & 0xFFu] += 1;
            h2[(p[i + 2] >> 7) & 0xFFu] += 1;
            h3[(p[i + 3] >> 7) & 0xFFu] += 1;
        }
#endif
        for (; i < chunk; ++i) {
            h0[(p[i] >> 7) & 0xFFu] += 1;
        }
        sampled += chunk;
    }

    for (size_t e = 0; e < 256; ++e) {
        hist[e] = h0[e] + h1[e] + h2[e] + h3[e];
    }
    return sampled;
}

Prior fit_prior(
    const uint16_t* data,
    size_t n,
    Selector selector,
    uint8_t fixed_nbits,
    uint8_t codebook_version) {
    if (n == 0) {
        return fit_prior_from_hist(nullptr, 0, selector, fixed_nbits, codebook_version);
    }
    uint32_t hist[256];
    compute_exponent_histogram(data, n, hist);
    return fit_prior_from_hist(hist, n, selector, fixed_nbits, codebook_version);
}

Prior fit_prior_sampled(
    const uint16_t* data,
    size_t n,
    Selector selector,
    uint8_t fixed_nbits,
    uint8_t codebook_version,
    size_t sample_stride,
    double* out_sampled_exc_ratio) {
    if (n == 0) {
        if (out_sampled_exc_ratio != nullptr) {
            *out_sampled_exc_ratio = -1.0;
        }
        return fit_prior_from_hist(nullptr, 0, selector, fixed_nbits, codebook_version);
    }
    uint32_t hist[256];
    const size_t sampled = compute_exponent_histogram_sampled(data, n, hist, sample_stride);
    const Prior p = fit_prior_from_hist(hist, sampled, selector, fixed_nbits, codebook_version);
    if (out_sampled_exc_ratio != nullptr) {
        if (sampled == 0 || p.nbits < 1 || p.nbits > 4) {
            *out_sampled_exc_ratio = -1.0;
        } else {
            const size_t est_exc = estimate_exceptions_from_hist(
                hist, sampled, p.nbits, p.base_exp, p.zero_aware);
            *out_sampled_exc_ratio = static_cast<double>(est_exc) / static_cast<double>(sampled);
        }
    }
    return p;
}

EncodeResult encode_into(
    const uint16_t* data,
    size_t n,
    uint8_t* out,
    size_t out_cap,
    const EncodeOptions& opts,
    const Prior* prior,
    size_t num_threads,
    bool use_nt_stores) {
    const uint8_t bshift = std::max<uint8_t>(3, std::min<uint8_t>(20, opts.block_shift));

    auto finish_raw = [&](uint8_t cb_ver) -> EncodeResult {
        EncodeResult res;
        res.codebook_version = cb_ver;
        res.raw_fallback = true;
        const size_t need = kAdacHeaderSize + n * 2;
        if (!encode_raw_into(data, n, cb_ver, bshift, out, out_cap)) {
            res.overflowed = true;
            return res;
        }
        res.written_bytes = need;
        return res;
    };

    if (n > std::numeric_limits<uint32_t>::max()) {
        EncodeResult res;
        res.codebook_version = prior ? prior->codebook_version : opts.codebook_version;
        res.overflowed = true;
        return res;
    }
    if ((n > 0 && data == nullptr) || (out == nullptr && out_cap > 0)) {
        EncodeResult res;
        res.codebook_version = prior ? prior->codebook_version : opts.codebook_version;
        res.overflowed = true;
        return res;
    }
    if (n == 0) {
        return finish_raw(prior ? prior->codebook_version : opts.codebook_version);
    }

    if (num_threads == 0) {
        num_threads = max_hardware_threads();
    }
    const size_t block_size = size_t{1} << bshift;
    const size_t num_blocks = (n + block_size - 1) / block_size;
    ParallelExecutor& pool = get_worker_pool();
    const size_t workers = std::min({num_threads, num_blocks, pool.max_workers()});

    Prior active;
    size_t expected_exc = 0;
    const bool has_hist = (prior == nullptr);
    if (has_hist) {
        uint32_t hist[256];
        if (workers <= 1 || n < 4096) {
            compute_exponent_histogram(data, n, hist);
        } else {
            std::vector<std::array<uint32_t, 256>> local_hists(workers);
            pool.run_items(workers, workers, [&](size_t tid) {
                const size_t i0 = (n * tid) / workers;
                const size_t i1 = (n * (tid + 1)) / workers;
                compute_exponent_histogram(data + i0, i1 - i0, local_hists[tid].data());
            });
            std::fill(hist, hist + 256, 0u);
            for (size_t t = 0; t < workers; ++t) {
                for (size_t e = 0; e < 256; ++e) {
                    hist[e] += local_hists[t][e];
                }
            }
        }
        active = fit_prior_from_hist(hist, n, opts.selector, opts.fixed_nbits, opts.codebook_version);
        if (active.nbits >= 1 && active.nbits <= 4) {
            const bool za = active.zero_aware && (active.nbits >= 2);
            expected_exc = estimate_exceptions_from_hist(hist, n, active.nbits, active.base_exp, za);
        }
    } else {
        active = *prior;
    }

    const uint8_t nbits = active.nbits;
    if (nbits < 1 || nbits > 4) {
        return finish_raw(active.codebook_version);
    }
    const bool zero_aware = active.zero_aware && (nbits >= 2);
    const uint8_t base_exp = active.base_exp;
    const uint8_t cb_ver = active.codebook_version;
    const uint8_t flags = zero_aware ? kFlagZeroAware : 0;

    const size_t num_lanes = (n + 7) / 8;
    const size_t exp_bytes = num_lanes * nbits;
    const size_t bb_bytes = num_blocks * 4;
    const size_t fixed_size = kAdacHeaderSize + n + exp_bytes + bb_bytes;

    if (opts.fallback_on_expansion && fixed_size >= n * 2) {
        return finish_raw(cb_ver);
    }

    if (has_hist) {
        if (opts.fallback_on_expansion && (fixed_size + expected_exc >= n * 2)) {
            return finish_raw(cb_ver);
        }
    }

    if (out == nullptr || out_cap < fixed_size || (has_hist && out_cap < fixed_size + expected_exc)) {
        EncodeResult ov;
        ov.nbits = nbits;
        ov.base_exp = base_exp;
        ov.flags = flags;
        ov.codebook_version = cb_ver;
        ov.overflowed = true;
        return ov;
    }

    const size_t max_allowed_exc = (opts.fallback_on_expansion && (n * 2 > fixed_size))
        ? (n * 2 - fixed_size - 1)
        : std::numeric_limits<size_t>::max();

    uint8_t* sign_mass = out + kAdacHeaderSize;
    uint8_t* exp_data = sign_mass + n;
    uint8_t* block_base_ptr = exp_data + exp_bytes;

    if (workers <= 1 || n < 4096) {
        const size_t out_avail_exc = out_cap - fixed_size;
        size_t b = 0;
        uint32_t exc_so_far = 0;
        std::array<uint8_t, 4096 + 32> stack_tail_buf;
        std::unique_ptr<uint8_t[]> heap_tail_buf;

        while (b < num_blocks) {
            const size_t rem_cap = (out_avail_exc >= exc_so_far) ? (out_avail_exc - exc_so_far) : 0;
            const size_t safe_blocks = (rem_cap >= 32) ? ((rem_cap - 32) / block_size) : 0;
            if (safe_blocks > 0) {
                const size_t b_end = std::min(num_blocks, b + safe_blocks);
                const size_t rem_allowed = (max_allowed_exc == std::numeric_limits<size_t>::max())
                    ? std::numeric_limits<size_t>::max()
                    : ((max_allowed_exc >= exc_so_far) ? (max_allowed_exc - exc_so_far) : 0);
                uint32_t batch_exc = 0;
                const bool ok = dispatch_encode_block_range(
                    nbits, zero_aware, data, n, b, b_end, block_size, base_exp,
                    sign_mass, exp_data, out + fixed_size + exc_so_far,
                    block_base_ptr, nullptr, exc_so_far, rem_allowed, batch_exc, use_nt_stores);
                exc_so_far += batch_exc;
                if (!ok || exc_so_far > max_allowed_exc) {
                    return finish_raw(cb_ver);
                }
                b = b_end;
            } else {
                uint8_t* tail_ptr = stack_tail_buf.data();
                if (block_size + 32 > stack_tail_buf.size()) {
                    if (!heap_tail_buf) {
                        heap_tail_buf.reset(new uint8_t[block_size + 32]);
                    }
                    tail_ptr = heap_tail_buf.get();
                }
                const size_t rem_allowed = (max_allowed_exc == std::numeric_limits<size_t>::max())
                    ? std::numeric_limits<size_t>::max()
                    : ((max_allowed_exc >= exc_so_far) ? (max_allowed_exc - exc_so_far) : 0);
                uint32_t blk_exc = 0;
                const bool ok = dispatch_encode_block_range(
                    nbits, zero_aware, data, n, b, b + 1, block_size, base_exp,
                    sign_mass, exp_data, tail_ptr,
                    block_base_ptr, nullptr, exc_so_far, rem_allowed, blk_exc, use_nt_stores);
                if (!ok || (static_cast<size_t>(exc_so_far) + blk_exc) > max_allowed_exc) {
                    return finish_raw(cb_ver);
                }
                if (static_cast<size_t>(exc_so_far) + blk_exc > out_avail_exc) {
                    EncodeResult ov;
                    ov.nbits = nbits;
                    ov.base_exp = base_exp;
                    ov.flags = flags;
                    ov.codebook_version = cb_ver;
                    ov.num_exceptions = exc_so_far + blk_exc;
                    ov.overflowed = true;
                    return ov;
                }
                if (blk_exc > 0) {
                    std::memcpy(out + fixed_size + exc_so_far, tail_ptr, blk_exc);
                }
                exc_so_far += blk_exc;
                ++b;
            }
        }

        const size_t total_len = fixed_size + exc_so_far;
        if (opts.fallback_on_expansion && total_len >= n * 2) {
            return finish_raw(cb_ver);
        }

        Header h;
        h.nbits = nbits;
        h.flags = flags;
        h.base_exp = base_exp;
        h.codebook_version = cb_ver;
        h.block_shift = bshift;
        h.num_elements = static_cast<uint32_t>(n);
        h.num_exceptions = exc_so_far;
        write_header(out, h);

        EncodeResult res;
        res.written_bytes = total_len;
        res.num_exceptions = exc_so_far;
        res.nbits = nbits;
        res.base_exp = base_exp;
        res.flags = flags;
        res.codebook_version = cb_ver;
        return res;
    }

    std::vector<uint32_t> local_block_exc(num_blocks);
    std::vector<std::unique_ptr<uint8_t[]>> worker_exc_bufs(workers);
    std::vector<uint32_t> worker_exc_counts(workers, 0);
    std::atomic<size_t> global_exc{0};
    std::atomic<bool> aborted{false};

    pool.run_items(workers, workers, [&](size_t tid) {
        const size_t b0 = (num_blocks * tid) / workers;
        const size_t b1 = (num_blocks * (tid + 1)) / workers;
        const size_t elem0 = b0 * block_size;
        const size_t elem1 = std::min(n, b1 * block_size);
        worker_exc_bufs[tid].reset(new uint8_t[(elem1 - elem0) + 32]);
        uint32_t w_exc = 0;
        const bool ok = dispatch_encode_block_range(
            nbits,
            zero_aware,
            data,
            n,
            b0,
            b1,
            block_size,
            base_exp,
            sign_mass,
            exp_data,
            worker_exc_bufs[tid].get(),
            nullptr,
            local_block_exc.data() + b0,
            0,
            max_allowed_exc,
            w_exc,
            use_nt_stores,
            &global_exc,
            &aborted);
        if (!ok) {
            aborted.store(true, std::memory_order_relaxed);
        }
        worker_exc_counts[tid] = w_exc;
    });

    if (aborted.load(std::memory_order_acquire)) {
        return finish_raw(cb_ver);
    }

    std::vector<size_t> worker_exc_offsets(workers, 0);
    size_t running_exc = 0;
    for (size_t t = 0; t < workers; ++t) {
        const size_t b0 = (num_blocks * t) / workers;
        const size_t b1 = (num_blocks * (t + 1)) / workers;
        worker_exc_offsets[t] = running_exc;
        for (size_t b = b0; b < b1; ++b) {
            write_u32_le(block_base_ptr + b * 4, static_cast<uint32_t>(running_exc + local_block_exc[b]));
        }
        running_exc += worker_exc_counts[t];
    }

    const size_t total_len = fixed_size + running_exc;
    if (opts.fallback_on_expansion && total_len >= n * 2) {
        return finish_raw(cb_ver);
    }
    if (total_len > out_cap) {
        EncodeResult ov;
        ov.nbits = nbits;
        ov.base_exp = base_exp;
        ov.flags = flags;
        ov.codebook_version = cb_ver;
        ov.num_exceptions = static_cast<uint32_t>(running_exc);
        ov.overflowed = true;
        return ov;
    }

    Header h;
    h.nbits = nbits;
    h.flags = flags;
    h.base_exp = base_exp;
    h.codebook_version = cb_ver;
    h.block_shift = bshift;
    h.num_elements = static_cast<uint32_t>(n);
    h.num_exceptions = static_cast<uint32_t>(running_exc);
    write_header(out, h);

    if (running_exc > 0) {
        uint8_t* exc_dst = out + fixed_size;
        if (running_exc >= 262144) {
            pool.run_items(workers, workers, [&](size_t tid) {
                if (worker_exc_counts[tid] > 0) {
                    std::memcpy(exc_dst + worker_exc_offsets[tid], worker_exc_bufs[tid].get(), worker_exc_counts[tid]);
                }
            });
        } else {
            for (size_t t = 0; t < workers; ++t) {
                if (worker_exc_counts[t] > 0) {
                    std::memcpy(exc_dst + worker_exc_offsets[t], worker_exc_bufs[t].get(), worker_exc_counts[t]);
                }
            }
        }
    }

    EncodeResult res;
    res.written_bytes = total_len;
    res.num_exceptions = static_cast<uint32_t>(running_exc);
    res.nbits = nbits;
    res.base_exp = base_exp;
    res.flags = flags;
    res.codebook_version = cb_ver;
    return res;
}

void encode(
    const uint16_t* data,
    size_t n,
    std::vector<uint8_t>& out,
    const EncodeOptions& opts,
    const Prior* prior) {
    encode_parallel(data, n, out, 1, opts, prior);
}

void encode_parallel(
    const uint16_t* data,
    size_t n,
    std::vector<uint8_t>& out,
    size_t num_threads,
    const EncodeOptions& opts,
    const Prior* prior) {
    const uint8_t bshift = std::max<uint8_t>(3, std::min<uint8_t>(20, opts.block_shift));
    if (n == 0) {
        const uint8_t cb_ver = prior ? prior->codebook_version : opts.codebook_version;
        encode_raw_payload(data, 0, cb_ver, bshift, out);
        return;
    }

    if (num_threads == 0) {
        num_threads = max_hardware_threads();
    }
    const size_t block_size = size_t{1} << bshift;
    const size_t num_blocks = (n + block_size - 1) / block_size;
    ParallelExecutor& pool = get_worker_pool();
    const size_t workers = std::min({num_threads, num_blocks, pool.max_workers()});

    Prior active;
    size_t hist_exc = 0;
    const bool has_hist = (prior == nullptr);
    if (has_hist) {
        uint32_t hist[256];
        if (workers <= 1 || n < 4096) {
            compute_exponent_histogram(data, n, hist);
        } else {
            std::vector<std::array<uint32_t, 256>> local_hists(workers);
            pool.run_items(workers, workers, [&](size_t tid) {
                const size_t i0 = (n * tid) / workers;
                const size_t i1 = (n * (tid + 1)) / workers;
                compute_exponent_histogram(data + i0, i1 - i0, local_hists[tid].data());
            });
            std::fill(hist, hist + 256, 0u);
            for (size_t t = 0; t < workers; ++t) {
                for (size_t e = 0; e < 256; ++e) {
                    hist[e] += local_hists[t][e];
                }
            }
        }
        active = fit_prior_from_hist(hist, n, opts.selector, opts.fixed_nbits, opts.codebook_version);
        if (active.nbits >= 1 && active.nbits <= 4) {
            const bool za = active.zero_aware && (active.nbits >= 2);
            hist_exc = estimate_exceptions_from_hist(hist, n, active.nbits, active.base_exp, za);
        }
    } else {
        active = *prior;
    }

    if (active.nbits < 1 || active.nbits > 4) {
        encode_raw_payload(data, n, active.codebook_version, bshift, out);
        return;
    }

    const size_t fixed_size = encoded_fixed_size(n, active.nbits, bshift);
    if (opts.fallback_on_expansion && fixed_size >= n * 2) {
        encode_raw_payload(data, n, active.codebook_version, bshift, out);
        return;
    }

    size_t target_size = 0;
    if (has_hist) {
        if (opts.fallback_on_expansion && fixed_size + hist_exc >= n * 2) {
            encode_raw_payload(data, n, active.codebook_version, bshift, out);
            return;
        }
        target_size = fixed_size + hist_exc;
    } else {
        target_size = std::min(encoded_max_size(n), fixed_size + std::max<size_t>(4096, n / 4));
    }

    out.resize(target_size);
    EncodeResult res = encode_into(data, n, out.data(), out.size(), opts, &active, num_threads, false);
    if (res.overflowed) {
        const size_t worst_case = opts.fallback_on_expansion ? encoded_max_size(n) : (fixed_size + n);
        out.resize(std::max(worst_case, encoded_max_size(n)));
        res = encode_into(data, n, out.data(), out.size(), opts, &active, num_threads, false);
    }
    out.resize(res.written_bytes);
}

bool decode_into(
    const uint8_t* in,
    size_t in_size,
    uint16_t* out,
    size_t out_cap,
    size_t num_threads,
    Header* out_header,
    bool use_nt_stores) {
    Header h;
    if (!parse_header(in, in_size, h)) {
        return false;
    }
    if (out_header) {
        *out_header = h;
    }
    const size_t n = h.num_elements;
    if (n > out_cap) {
        return false;
    }
    if (n == 0) {
        return true;
    }
    if (out == nullptr) {
        return false;
    }

    if (h.nbits == 0) {
        if (in_size != kAdacHeaderSize + n * 2) {
            return false;
        }
        const uint8_t* raw_ptr = in + kAdacHeaderSize;
#if ACT_CODEC_LITTLE_ENDIAN
        std::memcpy(out, raw_ptr, n * 2);
#else
        for (size_t i = 0; i < n; ++i) {
            out[i] = read_u16_le(raw_ptr + i * 2);
        }
#endif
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

    // Validate block_base monotonic bounds to guarantee thread-safe outlier reads.
    uint32_t prev_exc = 0;
    for (size_t b = 0; b < num_blocks; ++b) {
        const uint32_t cur_exc = read_u32_le(block_base_ptr + b * 4);
        if (cur_exc < prev_exc || cur_exc > h.num_exceptions) {
            return false;
        }
        prev_exc = cur_exc;
    }
    if (prev_exc != h.num_exceptions) {
        return false;
    }

    uint8_t code_lut[16];
    build_decode_lut(h, code_lut);

    if (num_threads == 0) {
        num_threads = max_hardware_threads();
    }
    ParallelExecutor& pool = get_worker_pool();
    const size_t workers = std::min({num_threads, num_blocks, pool.max_workers()});
    if (workers <= 1 || n < 4096) {
        return dispatch_decode_block_range(
            0, num_blocks, n, block_size, h.num_exceptions, h.nbits, code_lut,
            sign_mass, exp_data, block_base_ptr, invalid_exp, out, use_nt_stores);
    }

    std::atomic<bool> all_ok{true};
    pool.run_items(workers, workers, [&](size_t tid) {
        const size_t b0 = (num_blocks * tid) / workers;
        const size_t b1 = (num_blocks * (tid + 1)) / workers;
        if (!dispatch_decode_block_range(
                b0, b1, n, block_size, h.num_exceptions, h.nbits, code_lut,
                sign_mass, exp_data, block_base_ptr, invalid_exp, out, use_nt_stores)) {
            all_ok.store(false, std::memory_order_relaxed);
        }
    });
    return all_ok.load(std::memory_order_acquire);
}

bool decode(
    const uint8_t* in,
    size_t in_size,
    std::vector<uint16_t>& out,
    Header* out_header) {
    return decode_parallel(in, in_size, out, 1, out_header);
}

bool decode_parallel(
    const uint8_t* in,
    size_t in_size,
    std::vector<uint16_t>& out,
    size_t num_threads,
    Header* out_header) {
    Header h;
    if (!parse_header(in, in_size, h)) {
        return false;
    }
    out.resize(h.num_elements);
    return decode_into(in, in_size, out.data(), out.size(), num_threads, out_header, false);
}

}  // namespace act_codec
