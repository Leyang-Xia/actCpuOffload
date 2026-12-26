#include "act_codec/adacode.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#include <immintrin.h> /* _mm_pause */
#endif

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
// Small-tensor parallel cutoff, in input bytes. Below 64 KiB the WorkerPool wake/join
// cost (~10-20 us on Apple M5, ~15-25 us per-slot notify_one on Kunpeng-920) exceeds the
// work saved by 4 threads: on M5 the forced-4T paths only overtake 1T at ~128-256 KiB, and
// 8-32 KiB runs several times (decode: >10x) slower than 1T. Kunpeng-920 single-core
// throughput is ~1/4-1/6 of M5, so its crossover in bytes is ~3-5x smaller; 64 KiB keeps
// 64-128 KiB eligible for 4T there while sending < 64 KiB (8/16/32 KiB) to the serial path.
// Compared against n * sizeof(uint16_t).
constexpr size_t kParallelMinInputBytes = 64u * 1024u;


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

struct RawScratch {
    std::unique_ptr<uint8_t[]> ptr;
    size_t cap = 0;

    uint8_t* ensure(size_t need) {
        if (need > cap) {
            size_t next_cap = std::max(need, cap ? cap * 2 : size_t{4096});
            ptr.reset(new uint8_t[next_cap]);
            cap = next_cap;
        }
        return ptr.get();
    }
};

RawScratch& tls_scratch() {
    thread_local RawScratch s;
    return s;
}

inline void cpu_pause() {
#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

class WorkerPool {
   public:
    explicit WorkerPool(size_t max_threads)
        : slots_(std::make_unique<WorkerSlot[]>(std::max<size_t>(1, max_threads))) {
        const size_t n = std::max<size_t>(1, max_threads);
        threads_.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            threads_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++epoch_;
        }
        for (size_t i = 0; i < threads_.size(); ++i) {
            slots_[i].cv.notify_one();
        }
        for (auto& th : threads_) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    size_t max_workers() const { return threads_.size() + 1; }
    size_t resident_threads() const { return threads_.size(); }

    // Cross-wave exclusive lease over caller_scratch_ / slots_[i].scratch.
    // Hold across every wave that stores or dereferences RawScratch pointers.
    std::unique_lock<std::mutex> acquire() {
        return std::unique_lock<std::mutex>(call_mtx_);
    }

    template <typename Fn>
    void run(size_t requested_workers, Fn&& fn) {
        auto lease = acquire();
        run_unlocked(lease, requested_workers, std::forward<Fn>(fn));
    }

    template <typename Fn>
    void run_unlocked(std::unique_lock<std::mutex>& lease, size_t requested_workers, Fn&& fn) {
        if (!lease.owns_lock() || lease.mutex() != &call_mtx_) {
            throw std::logic_error("WorkerPool::run_unlocked requires an owned pool lease");
        }
        const size_t workers = std::max<size_t>(1, std::min(requested_workers, threads_.size() + 1));
        {
            std::lock_guard<std::mutex> elk(exc_mtx_);
            exc_ = nullptr;
        }
        if (workers == 1) {
            fn(0, caller_scratch_);
            return;
        }
        std::function<void(size_t, RawScratch&)> wrapped(std::forward<Fn>(fn));
        const size_t active = workers - 1;
        remaining_.store(active, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            active_workers_ = active;
            fn_ = &wrapped;
            ++epoch_;
        }
        {
            struct RunGuard {
                WorkerPool* self;
                ~RunGuard() {
                    if (self->remaining_.load(std::memory_order_acquire) != 0) {
                        std::unique_lock<std::mutex> dlk(self->done_mtx_);
                        for (int i = 0; i < 64 && self->remaining_.load(std::memory_order_acquire) != 0; ++i) {
                            dlk.unlock();
                            for (int j = 0; j < 32; ++j) cpu_pause();
                            dlk.lock();
                        }
                        self->cv_done_.wait(dlk, [&]() {
                            return self->remaining_.load(std::memory_order_acquire) == 0;
                        });
                    }
                    std::lock_guard<std::mutex> lk(self->mtx_);
                    self->active_workers_ = 0;
                    self->fn_ = nullptr;
                }
            } guard{this};

            // Wake only the slots that participate in this wave.
            for (size_t i = 0; i < active; ++i) {
                slots_[i].cv.notify_one();
            }

            try {
                wrapped(0, caller_scratch_);
            } catch (...) {
                capture_exception();
            }
        }  // RunGuard

        std::exception_ptr captured;
        {
            std::lock_guard<std::mutex> elk(exc_mtx_);
            captured = exc_;
            exc_ = nullptr;
        }
        if (captured) {
            std::rethrow_exception(captured);
        }
    }

   private:
    struct alignas(64) WorkerSlot {
        RawScratch scratch;
        std::condition_variable cv;
    };

    void worker_loop(size_t slot_idx) {
        uint64_t seen_epoch = 0;
        const size_t tid = slot_idx + 1;
        for (;;) {
            bool participate = false;
            const std::function<void(size_t, RawScratch&)>* local_fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                auto pred = [&]() { return stop_ || epoch_ != seen_epoch; };
                bool ready = false;
                for (int i = 0; i < 64; ++i) {
                    if (pred()) {
                        ready = true;
                        break;
                    }
                    lk.unlock();
                    for (int j = 0; j < 32; ++j) cpu_pause();
                    lk.lock();
                }
                if (!ready) {
                    slots_[slot_idx].cv.wait(lk, pred);
                }
                if (stop_) {
                    return;
                }
                seen_epoch = epoch_;
                participate = (tid <= active_workers_) && (fn_ != nullptr);
                local_fn = fn_;
            }
            if (participate) {
                try {
                    (*local_fn)(tid, slots_[slot_idx].scratch);
                } catch (...) {
                    // Keep remaining_ accounting intact; surface first failure to caller.
                    capture_exception();
                }
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> dlk(done_mtx_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    void capture_exception() {
        std::lock_guard<std::mutex> elk(exc_mtx_);
        if (!exc_) {
            exc_ = std::current_exception();
        }
    }

    std::mutex call_mtx_;
    std::mutex exc_mtx_;
    std::exception_ptr exc_;
    std::mutex mtx_;
    std::mutex done_mtx_;
    std::condition_variable cv_done_;
    std::atomic<size_t> remaining_{0};
    uint64_t epoch_ = 0;
    size_t active_workers_ = 0;
    bool stop_ = false;
    const std::function<void(size_t, RawScratch&)>* fn_ = nullptr;
    RawScratch caller_scratch_;
    std::unique_ptr<WorkerSlot[]> slots_;
    std::vector<std::thread> threads_;
};

WorkerPool& get_worker_pool() {
    static WorkerPool pool(std::max<size_t>(1, std::thread::hardware_concurrency()));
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

inline void reassemble_bf16_32_avx2(__m256i sm, __m256i exp, uint16_t* out_ptr) {
    const __m256i m7f = _mm256_set1_epi8(0x7F);
    const __m256i m80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i lo_b = _mm256_or_si256(_mm256_and_si256(sm, m7f), _mm256_and_si256(_mm256_slli_epi16(exp, 7), m80));
    const __m256i hi_b = _mm256_or_si256(_mm256_and_si256(sm, m80), _mm256_and_si256(_mm256_srli_epi16(exp, 1), m7f));
    const __m256i u_lo = _mm256_unpacklo_epi8(lo_b, hi_b);
    const __m256i u_hi = _mm256_unpackhi_epi8(lo_b, hi_b);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_ptr), _mm256_permute2x128_si256(u_lo, u_hi, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_ptr + 16), _mm256_permute2x128_si256(u_lo, u_hi, 0x31));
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

template <int NBITS, bool ZERO_AWARE>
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
    size_t max_allowed_exc,
    uint32_t& out_exc_count) {
    constexpr uint32_t kWidth = ZERO_AWARE ? ((1u << NBITS) - 2u) : ((1u << NBITS) - 1u);
    const uint32_t eff_width_u32 = std::min<uint32_t>(kWidth, 256u - static_cast<uint32_t>(base_exp));
    const uint8_t eff_width = static_cast<uint8_t>(eff_width_u32);

    uint8_t* exc_ptr = exc_out_base;

#if ACT_CODEC_USE_NEON
    const uint8x16_t v_sign_mask = vdupq_n_u8(0x80u);
    const uint8x16_t v_base = vdupq_n_u8(base_exp);
    const uint8x16_t v_eff_width = vdupq_n_u8(eff_width);
    const uint8x16_t v_one = vdupq_n_u8(1u);
    const uint8x16_t v_two = vdupq_n_u8(2u);
    const uint8x16_t v_bit_w = vld1q_u8(kLsbBitWeights);
#elif ACT_CODEC_USE_AVX2
    const __m256i v_base = _mm256_set1_epi8(static_cast<char>(base_exp));
    const __m256i v_eff_m1 = _mm256_set1_epi8(static_cast<char>(eff_width - 1u));
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_one = _mm256_set1_epi8(1);
    const __m256i v_two = _mm256_set1_epi8(2);
    const __m128i v_eight128 = _mm_set1_epi8(8);
#elif ACT_CODEC_USE_SSSE3
    const __m128i v_base = _mm_set1_epi8(static_cast<char>(base_exp));
    const __m128i v_eff_m1 = _mm_set1_epi8(static_cast<char>(eff_width - 1u));
    const __m128i v_zero = _mm_setzero_si128();
    const __m128i v_one = _mm_set1_epi8(1);
    const __m128i v_two = _mm_set1_epi8(2);
#endif

    for (size_t b = b_start; b < b_end; ++b) {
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
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(sign_mass + i), sm);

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
            write_u32_le(block_base_ptr + b * 4, exc_so_far);
        }
        if (local_block_exc != nullptr) {
            local_block_exc[b - b_start] = exc_so_far;
        }
        if (exc_so_far > max_allowed_exc) {
            out_exc_count = exc_so_far;
            return false;
        }
    }

    out_exc_count = static_cast<uint32_t>(exc_ptr - exc_out_base);
    return true;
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
    size_t max_allowed_exc,
    uint32_t& out_exc_count) {
    if (zero_aware) {
        switch (nbits) {
            case 2:
                return encode_block_range_impl<2, true>(
                    data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                    exc_out_base, block_base_ptr, local_block_exc, max_allowed_exc, out_exc_count);
            case 3:
                return encode_block_range_impl<3, true>(
                    data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                    exc_out_base, block_base_ptr, local_block_exc, max_allowed_exc, out_exc_count);
            case 4:
                return encode_block_range_impl<4, true>(
                    data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                    exc_out_base, block_base_ptr, local_block_exc, max_allowed_exc, out_exc_count);
            default:
                break;
        }
    }
    switch (nbits) {
        case 1:
            return encode_block_range_impl<1, false>(
                data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                exc_out_base, block_base_ptr, local_block_exc, max_allowed_exc, out_exc_count);
        case 2:
            return encode_block_range_impl<2, false>(
                data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                exc_out_base, block_base_ptr, local_block_exc, max_allowed_exc, out_exc_count);
        case 3:
            return encode_block_range_impl<3, false>(
                data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                exc_out_base, block_base_ptr, local_block_exc, max_allowed_exc, out_exc_count);
        case 4:
            return encode_block_range_impl<4, false>(
                data, n, b_start, b_end, block_size, base_exp, sign_mass, exp_data,
                exc_out_base, block_base_ptr, local_block_exc, max_allowed_exc, out_exc_count);
        default:
            out_exc_count = 0;
            return false;
    }
}

template <int NBITS>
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
                reassemble_bf16_32_avx2(sm, exp, out + i);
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
                reassemble_bf16_32_avx2(sm, exp, out + i);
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
    return true;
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
    uint16_t* out) {
    switch (nbits) {
        case 1:
            return decode_block_range_impl<1>(
                b_start, b_end, n, block_size, total_num_exceptions, code_lut, sign_mass, exp_data, block_base_ptr, invalid_exp, out);
        case 2:
            return decode_block_range_impl<2>(
                b_start, b_end, n, block_size, total_num_exceptions, code_lut, sign_mass, exp_data, block_base_ptr, invalid_exp, out);
        case 3:
            return decode_block_range_impl<3>(
                b_start, b_end, n, block_size, total_num_exceptions, code_lut, sign_mass, exp_data, block_base_ptr, invalid_exp, out);
        case 4:
            return decode_block_range_impl<4>(
                b_start, b_end, n, block_size, total_num_exceptions, code_lut, sign_mass, exp_data, block_base_ptr, invalid_exp, out);
        default:
            return false;
    }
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

void compute_exponent_histogram(const uint16_t* data, size_t n, uint32_t hist[256]) {
    if (n < 256) {
        std::memset(hist, 0, 256 * sizeof(uint32_t));
        for (size_t i = 0; i < n; ++i) {
            hist[(data[i] >> 7) & 0xFFu] += 1;
        }
        return;
    }

#if ACT_CODEC_LITTLE_ENDIAN
    if (n < 16384) {
        // Tier 1 (< 32 KiB): 16-way interleaved uint16_t (8 KiB stack, 32 B/bin).
        // Avoids 4 KiB aliasing and store-to-load forwarding stalls while keeping
        // zeroing overhead low for small tensors (e.g. 8 KiB).
        alignas(64) uint16_t h[256][16] = {};
        size_t i = 0;
        for (; i + 16 <= n; i += 16) {
            uint64_t w0, w1, w2, w3;
            std::memcpy(&w0, data + i, 8);
            std::memcpy(&w1, data + i + 4, 8);
            std::memcpy(&w2, data + i + 8, 8);
            std::memcpy(&w3, data + i + 12, 8);
            ++h[(w0 >> 7) & 0xFFu][0];   ++h[(w0 >> 23) & 0xFFu][1];
            ++h[(w0 >> 39) & 0xFFu][2];  ++h[(w0 >> 55) & 0xFFu][3];
            ++h[(w1 >> 7) & 0xFFu][4];   ++h[(w1 >> 23) & 0xFFu][5];
            ++h[(w1 >> 39) & 0xFFu][6];  ++h[(w1 >> 55) & 0xFFu][7];
            ++h[(w2 >> 7) & 0xFFu][8];   ++h[(w2 >> 23) & 0xFFu][9];
            ++h[(w2 >> 39) & 0xFFu][10]; ++h[(w2 >> 55) & 0xFFu][11];
            ++h[(w3 >> 7) & 0xFFu][12];  ++h[(w3 >> 23) & 0xFFu][13];
            ++h[(w3 >> 39) & 0xFFu][14]; ++h[(w3 >> 55) & 0xFFu][15];
        }
        for (; i < n; ++i) {
            ++h[(data[i] >> 7) & 0xFFu][0];
        }
        for (size_t b = 0; b < 256; ++b) {
            uint32_t s = 0;
            for (size_t k = 0; k < 16; ++k) {
                s += h[b][k];
            }
            hist[b] = s;
        }
        return;
    }

    // Tier 2 (>= 32 KiB): 32-way interleaved uint16_t (16 KiB stack, 1 full 64 B cache line/bin).
    // Chunked at 32 * 65500 elements (~4 MiB) so each uint16_t lane is guaranteed <= 65531 < 65535.
    constexpr size_t kChunk = 32u * 65500u;
    size_t pos = 0;
    while (pos < n) {
        const size_t end = std::min(n, pos + kChunk);
        alignas(64) uint16_t h[256][32] = {};
        size_t i = pos;
        for (; i + 32 <= end; i += 32) {
            uint64_t w0, w1, w2, w3, w4, w5, w6, w7;
            std::memcpy(&w0, data + i, 8);      std::memcpy(&w1, data + i + 4, 8);
            std::memcpy(&w2, data + i + 8, 8);  std::memcpy(&w3, data + i + 12, 8);
            std::memcpy(&w4, data + i + 16, 8); std::memcpy(&w5, data + i + 20, 8);
            std::memcpy(&w6, data + i + 24, 8); std::memcpy(&w7, data + i + 28, 8);
            ++h[(w0 >> 7) & 0xFFu][0];   ++h[(w0 >> 23) & 0xFFu][1];
            ++h[(w0 >> 39) & 0xFFu][2];  ++h[(w0 >> 55) & 0xFFu][3];
            ++h[(w1 >> 7) & 0xFFu][4];   ++h[(w1 >> 23) & 0xFFu][5];
            ++h[(w1 >> 39) & 0xFFu][6];  ++h[(w1 >> 55) & 0xFFu][7];
            ++h[(w2 >> 7) & 0xFFu][8];   ++h[(w2 >> 23) & 0xFFu][9];
            ++h[(w2 >> 39) & 0xFFu][10]; ++h[(w2 >> 55) & 0xFFu][11];
            ++h[(w3 >> 7) & 0xFFu][12];  ++h[(w3 >> 23) & 0xFFu][13];
            ++h[(w3 >> 39) & 0xFFu][14]; ++h[(w3 >> 55) & 0xFFu][15];
            ++h[(w4 >> 7) & 0xFFu][16];  ++h[(w4 >> 23) & 0xFFu][17];
            ++h[(w4 >> 39) & 0xFFu][18]; ++h[(w4 >> 55) & 0xFFu][19];
            ++h[(w5 >> 7) & 0xFFu][20];  ++h[(w5 >> 23) & 0xFFu][21];
            ++h[(w5 >> 39) & 0xFFu][22]; ++h[(w5 >> 55) & 0xFFu][23];
            ++h[(w6 >> 7) & 0xFFu][24];  ++h[(w6 >> 23) & 0xFFu][25];
            ++h[(w6 >> 39) & 0xFFu][26]; ++h[(w6 >> 55) & 0xFFu][27];
            ++h[(w7 >> 7) & 0xFFu][28];  ++h[(w7 >> 23) & 0xFFu][29];
            ++h[(w7 >> 39) & 0xFFu][30]; ++h[(w7 >> 55) & 0xFFu][31];
        }
        for (; i < end; ++i) {
            ++h[(data[i] >> 7) & 0xFFu][0];
        }
        if (pos == 0) {
            for (size_t b = 0; b < 256; ++b) {
                uint32_t s = 0;
                for (size_t k = 0; k < 32; ++k) {
                    s += h[b][k];
                }
                hist[b] = s;
            }
        } else {
            for (size_t b = 0; b < 256; ++b) {
                uint32_t s = 0;
                for (size_t k = 0; k < 32; ++k) {
                    s += h[b][k];
                }
                hist[b] += s;
            }
        }
        pos = end;
    }
#else
    alignas(64) uint32_t h[256][8] = {};
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        ++h[(data[i] >> 7) & 0xFFu][0];
        ++h[(data[i + 1] >> 7) & 0xFFu][1];
        ++h[(data[i + 2] >> 7) & 0xFFu][2];
        ++h[(data[i + 3] >> 7) & 0xFFu][3];
        ++h[(data[i + 4] >> 7) & 0xFFu][4];
        ++h[(data[i + 5] >> 7) & 0xFFu][5];
        ++h[(data[i + 6] >> 7) & 0xFFu][6];
        ++h[(data[i + 7] >> 7) & 0xFFu][7];
    }
    for (; i < n; ++i) {
        ++h[(data[i] >> 7) & 0xFFu][0];
    }
    for (size_t b = 0; b < 256; ++b) {
        hist[b] = h[b][0] + h[b][1] + h[b][2] + h[b][3]
                + h[b][4] + h[b][5] + h[b][6] + h[b][7];
    }
#endif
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

void encode(
    const uint16_t* data,
    size_t n,
    std::vector<uint8_t>& out,
    const EncodeOptions& opts,
    const Prior* prior) {
    const uint8_t bshift = std::max<uint8_t>(3, std::min<uint8_t>(20, opts.block_shift));
    if (n == 0) {
        const uint8_t cb_ver = prior ? prior->codebook_version : opts.codebook_version;
        encode_raw_payload(data, 0, cb_ver, bshift, out);
        return;
    }

    Prior active;
    uint32_t hist[256];
    const bool has_hist = (prior == nullptr);
    if (has_hist) {
        compute_exponent_histogram(data, n, hist);
        active = fit_prior_from_hist(hist, n, opts.selector, opts.fixed_nbits, opts.codebook_version);
    } else {
        active = *prior;
    }

    const uint8_t nbits = active.nbits;
    if (nbits < 1 || nbits > 4) {
        encode_raw_payload(data, n, active.codebook_version, bshift, out);
        return;
    }
    const bool zero_aware = active.zero_aware && (nbits >= 2);
    const uint8_t base_exp = active.base_exp;
    const uint8_t cb_ver = active.codebook_version;
    const uint8_t flags = zero_aware ? kFlagZeroAware : 0;

    const size_t block_size = size_t{1} << bshift;
    const size_t num_blocks = (n + block_size - 1) / block_size;
    const size_t num_lanes = (n + 7) / 8;
    const size_t exp_bytes = num_lanes * nbits;
    const size_t bb_bytes = num_blocks * 4;
    const size_t fixed_size = kAdacHeaderSize + n + exp_bytes + bb_bytes;

    if (opts.fallback_on_expansion && fixed_size >= n * 2) {
        encode_raw_payload(data, n, cb_ver, bshift, out);
        return;
    }

    size_t expected_exc = 0;
    if (has_hist) {
        expected_exc = estimate_exceptions_from_hist(hist, n, nbits, base_exp, zero_aware);
        if (opts.fallback_on_expansion && (fixed_size + expected_exc >= n * 2)) {
            encode_raw_payload(data, n, cb_ver, bshift, out);
            return;
        }
    }

    const size_t max_allowed_exc = (opts.fallback_on_expansion && (n * 2 > fixed_size))
        ? (n * 2 - fixed_size - 1)
        : std::numeric_limits<size_t>::max();

    uint8_t* exc_buf = nullptr;
    if (has_hist) {
        // Exact exception count is known from the full histogram; write exceptions
        // directly into out with 16 bytes of SIMD tail slop to avoid tls_scratch()
        // and the trailing memcpy.
        const size_t exact_with_slop = fixed_size + expected_exc + 16;
        if (out.size() < exact_with_slop) {
            out.resize(exact_with_slop);
        }
        exc_buf = out.data() + fixed_size;
    } else {
        const size_t exc_reserve = n / 8;
        if (out.capacity() < fixed_size + exc_reserve) {
            out.reserve(fixed_size + exc_reserve);
        }
        if (out.size() < fixed_size) {
            out.resize(fixed_size);
        }
        RawScratch& scratch = tls_scratch();
        exc_buf = scratch.ensure(n + 32);
    }

    uint8_t* sign_mass = out.data() + kAdacHeaderSize;
    uint8_t* exp_data = sign_mass + n;
    uint8_t* block_base_ptr = exp_data + exp_bytes;

    uint32_t exc_count = 0;
    const bool ok = dispatch_encode_block_range(
        nbits,
        zero_aware,
        data,
        n,
        0,
        num_blocks,
        block_size,
        base_exp,
        sign_mass,
        exp_data,
        exc_buf,
        block_base_ptr,
        nullptr,
        max_allowed_exc,
        exc_count);
    if (!ok || exc_count > max_allowed_exc) {
        encode_raw_payload(data, n, cb_ver, bshift, out);
        return;
    }

    const size_t total_len = fixed_size + exc_count;
    if (opts.fallback_on_expansion && total_len >= n * 2) {
        encode_raw_payload(data, n, cb_ver, bshift, out);
        return;
    }

    out.resize(total_len);
    Header h;
    h.nbits = nbits;
    h.flags = flags;
    h.base_exp = base_exp;
    h.codebook_version = cb_ver;
    h.block_shift = bshift;
    h.num_elements = static_cast<uint32_t>(n);
    h.num_exceptions = exc_count;
    write_header(out.data(), h);

    if (!has_hist && exc_count > 0) {
        std::memcpy(out.data() + fixed_size, exc_buf, exc_count);
    }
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
        encode(data, n, out, opts, prior);
        return;
    }

    if (num_threads == 0) {
        num_threads = std::max<size_t>(1, std::thread::hardware_concurrency());
    }
    const size_t block_size = size_t{1} << bshift;
    const size_t num_blocks = (n + block_size - 1) / block_size;
    WorkerPool& pool = get_worker_pool();
    const size_t workers = std::min({num_threads, num_blocks, pool.max_workers()});
    // n is in BF16 elements (2 bytes each).
    if (workers <= 1 || n * sizeof(uint16_t) < kParallelMinInputBytes) {
        encode(data, n, out, opts, prior);
        return;
    }

    // Hold the pool lease for the full multi-wave encode so RawScratch exception
    // buffers cannot be overwritten by a concurrent encode_parallel host.
    auto pool_lease = pool.acquire();

    Prior active;
    uint32_t hist[256];
    const bool has_hist = (prior == nullptr);
    if (has_hist) {
        alignas(64) uint32_t stack_hists[16][256];
        std::vector<std::array<uint32_t, 256>> heap_hists;
        uint32_t* hist_ptrs_stack[64];
        std::vector<uint32_t*> hist_ptrs_heap;
        uint32_t** hist_ptrs = hist_ptrs_stack;
        if (workers <= 16) {
            for (size_t t = 0; t < workers; ++t) hist_ptrs[t] = stack_hists[t];
        } else {
            heap_hists.resize(workers);
            if (workers > 64) {
                hist_ptrs_heap.resize(workers);
                hist_ptrs = hist_ptrs_heap.data();
            }
            for (size_t t = 0; t < workers; ++t) hist_ptrs[t] = heap_hists[t].data();
        }
        pool.run_unlocked(pool_lease, workers, [&](size_t tid, RawScratch&) {
            const size_t i0 = (n * tid) / workers;
            const size_t i1 = (n * (tid + 1)) / workers;
            compute_exponent_histogram(data + i0, i1 - i0, hist_ptrs[tid]);
        });
        std::memcpy(hist, hist_ptrs[0], 256 * sizeof(uint32_t));
        for (size_t t = 1; t < workers; ++t) {
            const uint32_t* src_h = hist_ptrs[t];
            for (size_t e = 0; e < 256; ++e) {
                hist[e] += src_h[e];
            }
        }
        active = fit_prior_from_hist(hist, n, opts.selector, opts.fixed_nbits, opts.codebook_version);
    } else {
        active = *prior;
    }

    const uint8_t nbits = active.nbits;
    if (nbits < 1 || nbits > 4) {
        encode_raw_payload(data, n, active.codebook_version, bshift, out);
        return;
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
        encode_raw_payload(data, n, cb_ver, bshift, out);
        return;
    }

    size_t expected_exc = 0;
    if (has_hist) {
        expected_exc = estimate_exceptions_from_hist(hist, n, nbits, base_exp, zero_aware);
        if (opts.fallback_on_expansion && (fixed_size + expected_exc >= n * 2)) {
            encode_raw_payload(data, n, cb_ver, bshift, out);
            return;
        }
    }

    const size_t exc_reserve = has_hist ? expected_exc : (n / 8);
    if (out.capacity() < fixed_size + exc_reserve) {
        out.reserve(fixed_size + exc_reserve);
    }
    if (out.size() < fixed_size) {
        out.resize(fixed_size);
    }

    uint8_t* sign_mass = out.data() + kAdacHeaderSize;
    uint8_t* exp_data = sign_mass + n;
    uint8_t* block_base_ptr = exp_data + exp_bytes;

    uint32_t stack_block_exc[1024];
    std::vector<uint32_t> heap_block_exc;
    uint32_t* local_block_exc_ptr = stack_block_exc;
    if (num_blocks > 1024) {
        heap_block_exc.resize(num_blocks);
        local_block_exc_ptr = heap_block_exc.data();
    }

    const uint8_t* stack_exc_ptrs[64];
    uint32_t stack_exc_counts[64];
    size_t stack_exc_offsets[64];
    std::vector<const uint8_t*> heap_exc_ptrs;
    std::vector<uint32_t> heap_exc_counts;
    std::vector<size_t> heap_exc_offsets;
    const uint8_t** worker_exc_ptrs = stack_exc_ptrs;
    uint32_t* worker_exc_counts = stack_exc_counts;
    size_t* worker_exc_offsets = stack_exc_offsets;
    if (workers > 64) {
        heap_exc_ptrs.assign(workers, nullptr);
        heap_exc_counts.assign(workers, 0);
        heap_exc_offsets.assign(workers, 0);
        worker_exc_ptrs = heap_exc_ptrs.data();
        worker_exc_counts = heap_exc_counts.data();
        worker_exc_offsets = heap_exc_offsets.data();
    } else {
        for (size_t t = 0; t < workers; ++t) {
            worker_exc_ptrs[t] = nullptr;
            worker_exc_counts[t] = 0;
            worker_exc_offsets[t] = 0;
        }
    }

    pool.run_unlocked(pool_lease, workers, [&](size_t tid, RawScratch& scratch) {
        const size_t b0 = (num_blocks * tid) / workers;
        const size_t b1 = (num_blocks * (tid + 1)) / workers;
        const size_t elem0 = b0 * block_size;
        const size_t elem1 = std::min(n, b1 * block_size);
        uint8_t* exc_buf = scratch.ensure((elem1 - elem0) + 32);
        uint32_t w_exc = 0;
        dispatch_encode_block_range(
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
            exc_buf,
            nullptr,
            local_block_exc_ptr + b0,
            std::numeric_limits<size_t>::max(),
            w_exc);
        worker_exc_ptrs[tid] = exc_buf;
        worker_exc_counts[tid] = w_exc;
    });
    size_t running_exc = 0;
    for (size_t t = 0; t < workers; ++t) {
        const size_t b0 = (num_blocks * t) / workers;
        const size_t b1 = (num_blocks * (t + 1)) / workers;
        worker_exc_offsets[t] = running_exc;
        for (size_t b = b0; b < b1; ++b) {
            write_u32_le(block_base_ptr + b * 4, static_cast<uint32_t>(running_exc + local_block_exc_ptr[b]));
        }
        running_exc += worker_exc_counts[t];
    }

    const size_t total_len = fixed_size + running_exc;
    if (opts.fallback_on_expansion && total_len >= n * 2) {
        encode_raw_payload(data, n, cb_ver, bshift, out);
        return;
    }

    out.resize(total_len);
    Header h;
    h.nbits = nbits;
    h.flags = flags;
    h.base_exp = base_exp;
    h.codebook_version = cb_ver;
    h.block_shift = bshift;
    h.num_elements = static_cast<uint32_t>(n);
    h.num_exceptions = static_cast<uint32_t>(running_exc);
    write_header(out.data(), h);

    if (running_exc > 0) {
        uint8_t* exc_dst = out.data() + fixed_size;
        if (running_exc >= 262144) {
            pool.run_unlocked(pool_lease, workers, [&](size_t tid, RawScratch&) {
                if (worker_exc_counts[tid] > 0) {
                    std::memcpy(exc_dst + worker_exc_offsets[tid], worker_exc_ptrs[tid], worker_exc_counts[tid]);
                }
            });
        } else {
            for (size_t t = 0; t < workers; ++t) {
                if (worker_exc_counts[t] > 0) {
                    std::memcpy(exc_dst + worker_exc_offsets[t], worker_exc_ptrs[t], worker_exc_counts[t]);
                }
            }
        }
    }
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
#if ACT_CODEC_LITTLE_ENDIAN
        std::memcpy(out.data(), raw_ptr, n * 2);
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
    WorkerPool& pool = get_worker_pool();
    const size_t workers = std::min({num_threads, num_blocks, pool.max_workers()});
    // n is in BF16 elements (2 bytes each).
    if (workers <= 1 || n * sizeof(uint16_t) < kParallelMinInputBytes) {
        return dispatch_decode_block_range(
            0, num_blocks, n, block_size, h.num_exceptions, h.nbits, code_lut, sign_mass, exp_data, block_base_ptr, invalid_exp, out.data());
    }

    std::atomic<bool> all_ok{true};
    pool.run(workers, [&](size_t tid, RawScratch&) {
        const size_t b0 = (num_blocks * tid) / workers;
        const size_t b1 = (num_blocks * (tid + 1)) / workers;
        if (!dispatch_decode_block_range(
                b0, b1, n, block_size, h.num_exceptions, h.nbits, code_lut, sign_mass, exp_data, block_base_ptr, invalid_exp, out.data())) {
            all_ok.store(false, std::memory_order_relaxed);
        }
    });
    return all_ok.load(std::memory_order_acquire);
}

}  // namespace act_codec
