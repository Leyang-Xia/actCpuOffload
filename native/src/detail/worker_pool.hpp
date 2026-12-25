#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#include <immintrin.h> /* _mm_pause */
#endif

namespace act_codec {
namespace detail {

struct WorkerScratch {
    std::vector<uint8_t> block_buf;
    std::vector<uint8_t> exp_buf;
};

inline WorkerScratch& tls_worker_scratch() {
    thread_local WorkerScratch s;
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
        for (size_t i = 0; i < threads_.size(); ++i) slots_[i].cv.notify_one();
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
    }

    size_t max_workers() const { return threads_.size() + 1; }
    size_t resident_threads() const { return threads_.size(); }

    template <typename Fn>
    void run(size_t requested_workers, Fn&& fn) {
        std::lock_guard<std::mutex> call_lk(call_mtx_);
        const size_t workers = std::min(requested_workers, threads_.size() + 1);
        std::function<void(size_t, WorkerScratch&)> wrapped(std::forward<Fn>(fn));
        const size_t active = workers - 1;
        remaining_.store(active, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            active_workers_ = active;
            fn_ = &wrapped;
            ++epoch_;
        }
        for (size_t i = 0; i < active; ++i) {
            slots_[i].cv.notify_one();
        }

        wrapped(0, caller_scratch_);

        if (remaining_.load(std::memory_order_acquire) != 0) {
            std::unique_lock<std::mutex> dlk(done_mtx_);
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

inline WorkerPool& get_worker_pool() {
    static WorkerPool pool(std::max<size_t>(1, std::thread::hardware_concurrency()));
    return pool;
}

}  // namespace detail
}  // namespace act_codec
