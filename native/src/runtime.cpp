#include "act_codec/runtime.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <new>
#include <string>
#include <utility>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <fstream>
#include <unistd.h>
#endif

namespace act_codec {
namespace runtime {

namespace {

uint64_t steady_now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

Selector parse_selector_int(int s) {
    if (s == 0) return Selector::AdacodeTopK;
    if (s == 2) return Selector::ZeroAware;
    return Selector::ContiguousOpt;
}

}  // namespace

size_t detect_host_llc_bytes() {
    uint64_t best = 0;
#if defined(__APPLE__)
    const char* keys[] = {"hw.l3cachesize", "hw.perflevel0.l2cachesize", "hw.l2cachesize"};
    for (const char* key : keys) {
        size_t len = 0;
        if (sysctlbyname(key, nullptr, &len, nullptr, 0) != 0) continue;
        uint64_t val = 0;
        if (len == sizeof(uint64_t)) {
            if (sysctlbyname(key, &val, &len, nullptr, 0) == 0 && len == sizeof(uint64_t) && val > best) {
                best = val;
            }
        } else if (len == sizeof(uint32_t)) {
            uint32_t v32 = 0;
            if (sysctlbyname(key, &v32, &len, nullptr, 0) == 0 && len == sizeof(uint32_t) && v32 > best) {
                best = static_cast<uint64_t>(v32);
            }
        }
    }
#elif defined(__linux__)
    int highest_level = -1;
    for (int idx = 0; idx < 8; ++idx) {
        const std::string base = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx);
        std::ifstream lf(base + "/level");
        std::ifstream sf(base + "/size");
        int level = 0;
        std::string size_str;
        if (!(lf >> level) || !(sf >> size_str) || size_str.empty()) {
            continue;
        }
        uint64_t mult = 1;
        const char tail = static_cast<char>(std::toupper(static_cast<unsigned char>(size_str.back())));
        if (tail == 'K') {
            mult = 1024ULL;
            size_str.pop_back();
        } else if (tail == 'M') {
            mult = 1024ULL * 1024ULL;
            size_str.pop_back();
        } else if (tail == 'G') {
            mult = 1024ULL * 1024ULL * 1024ULL;
            size_str.pop_back();
        }
        if (size_str.empty()) continue;
        char* endp = nullptr;
        const unsigned long long raw_num = std::strtoull(size_str.c_str(), &endp, 10);
        if (endp == size_str.c_str() || *endp != '\0') continue;
        const uint64_t bytes = static_cast<uint64_t>(raw_num) * mult;
        if (level > highest_level) {
            highest_level = level;
            best = bytes;
        } else if (level == highest_level && bytes > best) {
            best = bytes;
        }
    }
#ifdef _SC_LEVEL3_CACHE_SIZE
    if (best == 0) {
        const long sc = sysconf(_SC_LEVEL3_CACHE_SIZE);
        if (sc > 0) {
            best = static_cast<uint64_t>(sc);
        }
    }
#endif
#endif
    constexpr uint64_t kMinLlc = uint64_t{1} << 20;
    constexpr uint64_t kDefaultLlc = uint64_t{64} << 20;
    constexpr uint64_t kMaxLlc = uint64_t{4} << 30;
    if (best < kMinLlc) {
        return static_cast<size_t>(kDefaultLlc);
    }
    return static_cast<size_t>(std::min<uint64_t>(best, kMaxLlc));
}

bool resolve_nt_store_decision(
    NtStorePolicy policy,
    size_t tensor_raw_bytes,
    size_t live_working_set_bytes,
    size_t llc_bytes,
    size_t effective_workers) {
    if (policy == NtStorePolicy::Off) return false;
    if (policy == NtStorePolicy::On) return true;
    return (effective_workers > 2) &&
           (tensor_raw_bytes >= (size_t{4} << 20)) &&
           (tensor_raw_bytes > llc_bytes || live_working_set_bytes > llc_bytes);
}

// ============================================================================
// SharedArenaPool
// ============================================================================

SharedArenaPool::SharedArenaPool(size_t chunk_bytes)
    : chunk_bytes_(std::max<size_t>(align_up(chunk_bytes, kAlignment), size_t{1024} * 1024)) {}

SharedArenaPool::~SharedArenaPool() {
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto& c : chunks_) {
        if (c.base != nullptr) {
            std::free(c.base);
            c.base = nullptr;
            c.size = 0;
        }
    }
    chunks_.clear();
    free_by_off_.clear();
    free_by_size_.clear();
    slots_.clear();
    current_live_span_bytes_ = 0;
    current_live_span_atomic_.store(0, std::memory_order_relaxed);
}

void SharedArenaPool::insert_free_span_locked(uint32_t chunk_idx, size_t off, size_t len) {
    if (len == 0) return;
    free_by_off_[chunk_idx][off] = len;
    free_by_size_.emplace(len, pack_loc(chunk_idx, off));
}

void SharedArenaPool::erase_free_span_locked(uint32_t chunk_idx, size_t off, size_t len) {
    free_by_off_[chunk_idx].erase(off);
    free_by_size_.erase({len, pack_loc(chunk_idx, off)});
}

void SharedArenaPool::coalesce_and_insert_locked(uint32_t chunk_idx, size_t off, size_t len) {
    if (len == 0) return;
    auto& mp = free_by_off_[chunk_idx];
    auto next_it = mp.lower_bound(off);
    if (next_it != mp.begin()) {
        auto prev_it = std::prev(next_it);
        if (prev_it->first + prev_it->second == off) {
            off = prev_it->first;
            len += prev_it->second;
            free_by_size_.erase({prev_it->second, pack_loc(chunk_idx, prev_it->first)});
            mp.erase(prev_it);
        }
    }
    if (next_it != mp.end() && off + len == next_it->first) {
        len += next_it->second;
        free_by_size_.erase({next_it->second, pack_loc(chunk_idx, next_it->first)});
        mp.erase(next_it);
    }
    insert_free_span_locked(chunk_idx, off, len);
}

size_t SharedArenaPool::evict_empty_chunks_locked(size_t target_bytes) {
    std::vector<std::pair<size_t, uint32_t>> empty_chunks;
    for (uint32_t i = 0; i < static_cast<uint32_t>(chunks_.size()); ++i) {
        if (chunks_[i].base == nullptr) continue;
        const auto& mp = free_by_off_[i];
        if (mp.size() == 1) {
            const auto it = mp.begin();
            if (it->first == 0 && it->second == chunks_[i].size) {
                empty_chunks.emplace_back(chunks_[i].size, i);
            }
        }
    }
    std::sort(empty_chunks.begin(), empty_chunks.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    size_t reclaimed = 0;
    for (const auto& item : empty_chunks) {
        if (reclaimed >= target_bytes) break;
        const size_t sz = item.first;
        const uint32_t idx = item.second;
        erase_free_span_locked(idx, 0, sz);
        std::free(chunks_[idx].base);
        chunks_[idx].base = nullptr;
        chunks_[idx].size = 0;
        current_committed_bytes_ -= sz;
        reclaimed += sz;
    }
    return reclaimed;
}

uint32_t SharedArenaPool::add_chunk_locked(size_t min_span_size) {
    const size_t large_granularity = std::min<size_t>(chunk_bytes_, size_t{1024} * 1024);
    const size_t csize = (min_span_size <= chunk_bytes_ / 2)
        ? chunk_bytes_
        : align_up(min_span_size, large_granularity);
    void* raw = nullptr;
    if (posix_memalign(&raw, kAlignment, csize) != 0 || raw == nullptr) {
        return std::numeric_limits<uint32_t>::max();
    }
    uint32_t idx = std::numeric_limits<uint32_t>::max();
    for (uint32_t i = 0; i < static_cast<uint32_t>(chunks_.size()); ++i) {
        if (chunks_[i].base == nullptr) {
            idx = i;
            break;
        }
    }
    if (idx != std::numeric_limits<uint32_t>::max()) {
        chunks_[idx] = Chunk{static_cast<uint8_t*>(raw), csize};
        free_by_off_[idx].clear();
    } else {
        idx = static_cast<uint32_t>(chunks_.size());
        chunks_.push_back(Chunk{static_cast<uint8_t*>(raw), csize});
        free_by_off_.emplace_back();
    }
    insert_free_span_locked(idx, 0, csize);
    current_committed_bytes_ += csize;
    peak_committed_bytes_ = std::max(peak_committed_bytes_, current_committed_bytes_);
    return idx;
}

uint64_t SharedArenaPool::allocate(size_t payload_cap, uint8_t** out_ptr, size_t* out_cap) {
    if (out_ptr == nullptr) return 0;
    const size_t safe_cap = std::max<size_t>(1, payload_cap);
    const size_t req_span = align_up(safe_cap + kPayloadBias, kAlignment);

    std::lock_guard<std::mutex> lk(mtx_);
    auto it = free_by_size_.lower_bound({req_span, 0});
    uint32_t cidx = 0;
    size_t off = 0;
    size_t ssize = 0;

    if (it == free_by_size_.end()) {
        evict_empty_chunks_locked(req_span);
        cidx = add_chunk_locked(req_span);
        if (cidx == std::numeric_limits<uint32_t>::max()) {
            *out_ptr = nullptr;
            if (out_cap) *out_cap = 0;
            return 0;
        }
        off = 0;
        ssize = chunks_[cidx].size;
        erase_free_span_locked(cidx, off, ssize);
    } else {
        ssize = it->first;
        cidx = static_cast<uint32_t>(it->second >> 40);
        off = static_cast<size_t>(it->second & ((uint64_t{1} << 40) - 1));
        erase_free_span_locked(cidx, off, ssize);
    }

    if (ssize >= req_span + kAlignment) {
        insert_free_span_locked(cidx, off + req_span, ssize - req_span);
        ssize = req_span;
    }

    const uint64_t slot_id = next_slot_id_++;
    slots_.emplace(slot_id, Slot{cidx, off, ssize, payload_cap});

    current_live_span_bytes_ += ssize;
    current_live_span_atomic_.store(current_live_span_bytes_, std::memory_order_relaxed);
    peak_live_span_bytes_ = std::max(peak_live_span_bytes_, current_live_span_bytes_);
    current_payload_bytes_ += payload_cap;
    peak_payload_bytes_ = std::max(peak_payload_bytes_, current_payload_bytes_);
    ++alloc_count_;

    *out_ptr = chunks_[cidx].base + off + kPayloadBias;
    if (out_cap) {
        *out_cap = ssize - kPayloadBias;
    }
    return slot_id;
}

void SharedArenaPool::shrink_tail(uint64_t slot_id, size_t actual_payload_bytes) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) return;
    Slot& slot = it->second;

    current_payload_bytes_ = (current_payload_bytes_ >= slot.payload_bytes)
        ? (current_payload_bytes_ - slot.payload_bytes + actual_payload_bytes)
        : actual_payload_bytes;
    slot.payload_bytes = actual_payload_bytes;
    peak_payload_bytes_ = std::max(peak_payload_bytes_, current_payload_bytes_);

    const size_t keep_span = align_up(std::max<size_t>(1, actual_payload_bytes) + kPayloadBias, kAlignment);
    if (keep_span < slot.span_size) {
        const size_t freed = slot.span_size - keep_span;
        const size_t tail_off = slot.span_off + keep_span;
        slot.span_size = keep_span;
        current_live_span_bytes_ -= freed;
        current_live_span_atomic_.store(current_live_span_bytes_, std::memory_order_relaxed);
        coalesce_and_insert_locked(slot.chunk_idx, tail_off, freed);
    }
}

bool SharedArenaPool::get(uint64_t slot_id, const uint8_t** out_ptr, size_t* out_payload_bytes) const {
    if (out_ptr == nullptr || out_payload_bytes == nullptr) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) return false;
    const Slot& slot = it->second;
    *out_ptr = chunks_[slot.chunk_idx].base + slot.span_off + kPayloadBias;
    *out_payload_bytes = slot.payload_bytes;
    return true;
}

bool SharedArenaPool::free(uint64_t slot_id) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = slots_.find(slot_id);
    if (it == slots_.end()) return false;
    const Slot slot = it->second;
    slots_.erase(it);

    current_live_span_bytes_ -= slot.span_size;
    current_live_span_atomic_.store(current_live_span_bytes_, std::memory_order_relaxed);
    current_payload_bytes_ -= slot.payload_bytes;
    ++free_count_;

    coalesce_and_insert_locked(slot.chunk_idx, slot.span_off, slot.span_size);
    return true;
}

void SharedArenaPool::record_overflow(size_t extra_bytes) {
    std::lock_guard<std::mutex> lk(mtx_);
    ++overflow_count_;
    overflow_bytes_ += extra_bytes;
}

ArenaStats SharedArenaPool::stats() const {
    std::lock_guard<std::mutex> lk(mtx_);
    size_t total_free = 0;
    size_t largest_free = 0;
    if (!free_by_size_.empty()) {
        largest_free = free_by_size_.rbegin()->first;
        for (const auto& kv : free_by_size_) {
            total_free += kv.first;
        }
    }
    ArenaStats s;
    s.current_committed_bytes = current_committed_bytes_;
    s.peak_committed_bytes = peak_committed_bytes_;
    s.current_live_span_bytes = current_live_span_bytes_;
    s.peak_live_span_bytes = peak_live_span_bytes_;
    s.current_payload_bytes = current_payload_bytes_;
    s.peak_payload_bytes = peak_payload_bytes_;
    s.internal_waste_bytes = (current_live_span_bytes_ > current_payload_bytes_)
        ? (current_live_span_bytes_ - current_payload_bytes_)
        : 0;
    s.external_fragmentation_ratio = (total_free > 0)
        ? (static_cast<double>(total_free - largest_free) / static_cast<double>(total_free))
        : 0.0;
    s.alloc_count = alloc_count_;
    s.free_count = free_count_;
    s.overflow_count = overflow_count_;
    s.overflow_bytes = overflow_bytes_;
    return s;
}

// ============================================================================
// ExcRatioQuantilePredictor
// ============================================================================

ExcRatioQuantilePredictor::ExcRatioQuantilePredictor(
    size_t window_size,
    double quantile,
    double safety_margin)
    : window_size_(std::max<size_t>(1, window_size)),
      quantile_(std::max(0.0, std::min(1.0, quantile))),
      safety_margin_(std::max(0.0, safety_margin)) {}

size_t ExcRatioQuantilePredictor::predict_bytes(
    uint64_t key_hash,
    size_t n,
    uint8_t nbits,
    uint8_t block_shift) const {
    const size_t fixed = encoded_fixed_size(n, nbits, block_shift);
    const size_t max_bytes = encoded_max_size(n);
    if (nbits == 0 || n == 0) {
        return max_bytes;
    }

    std::array<double, 64> local{};
    size_t count = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = table_.find(key_hash);
        if (it == table_.end()) {
            const size_t cold_exc = std::max<size_t>(4096, n / 3);
            return std::min(max_bytes, fixed + cold_exc);
        }
        const History& h = it->second;
        if (h.count == 0) {
            if (h.cold_seed >= 0.0) {
                const double seed_ratio = std::min(1.0, h.cold_seed + 0.015);
                const size_t pred_exc = static_cast<size_t>(
                    std::ceil(seed_ratio * static_cast<double>(n) * (1.0 + safety_margin_))) + 64;
                return std::min(max_bytes, fixed + pred_exc);
            }
            const size_t cold_exc = std::max<size_t>(4096, n / 3);
            return std::min(max_bytes, fixed + cold_exc);
        }
        count = std::min(h.count, local.size());
        for (size_t i = 0; i < count; ++i) {
            local[i] = h.ring[i];
        }
    }

    std::sort(local.begin(), local.begin() + static_cast<std::ptrdiff_t>(count));
    const size_t ceil_rank = static_cast<size_t>(std::ceil(quantile_ * static_cast<double>(count)));
    const size_t idx = std::min(count - 1, (ceil_rank > 0) ? (ceil_rank - 1) : size_t{0});
    const double q_ratio = local[idx];
    const size_t pred_exc = static_cast<size_t>(
        std::ceil(q_ratio * static_cast<double>(n) * (1.0 + safety_margin_))) + 64;
    return std::min(max_bytes, fixed + pred_exc);
}

void ExcRatioQuantilePredictor::seed_if_empty(uint64_t key_hash, double exc_ratio) {
    if (exc_ratio < 0.0) return;
    const double clamped = std::max(0.0, std::min(1.0, exc_ratio));
    std::lock_guard<std::mutex> lk(mtx_);
    History& h = table_[key_hash];
    if (h.count == 0 && h.cold_seed < 0.0) {
        h.cold_seed = clamped;
    }
}

void ExcRatioQuantilePredictor::observe(uint64_t key_hash, double exc_ratio) {
    const double clamped = std::max(0.0, std::min(1.0, exc_ratio));
    std::lock_guard<std::mutex> lk(mtx_);
    History& h = table_[key_hash];
    if (h.ring.empty()) {
        h.ring.resize(window_size_, 0.0);
    }
    h.ring[h.head] = clamped;
    h.head = (h.head + 1) % window_size_;
    if (h.count < window_size_) {
        ++h.count;
    }
}

// ============================================================================
// NativeAdjusterTable
// ============================================================================

NativeAdjusterTable::NativeAdjusterTable(
    Selector selector,
    uint8_t block_shift,
    uint32_t update_interval,
    double outlier_trigger_ratio,
    size_t sample_stride)
    : selector_(selector),
      block_shift_(std::max<uint8_t>(3, std::min<uint8_t>(20, block_shift))),
      update_interval_(std::max<uint32_t>(1, update_interval)),
      outlier_trigger_ratio_(outlier_trigger_ratio),
      sample_stride_(std::max<size_t>(1, sample_stride)) {}

Prior NativeAdjusterTable::get_or_fit(
    uint64_t key_hash,
    const uint16_t* data,
    size_t n,
    double* out_sampled_exc_ratio) {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = entries_.find(key_hash);
        if (it != entries_.end()) {
            if (out_sampled_exc_ratio) *out_sampled_exc_ratio = it->second.sampled_exc_ratio;
            return it->second.prior;
        }
    }

    double sampled_exc = -1.0;
    const Prior fitted = fit_prior_sampled(data, n, selector_, 0, 1, sample_stride_, &sampled_exc);

    std::lock_guard<std::mutex> lk(mtx_);
    auto it = entries_.emplace(key_hash, Entry{fitted, 0, 1, 1, sampled_exc}).first;
    if (out_sampled_exc_ratio) *out_sampled_exc_ratio = it->second.sampled_exc_ratio;
    return it->second.prior;
}

void NativeAdjusterTable::maybe_recalibrate(
    uint64_t key_hash,
    const uint16_t* data,
    size_t n,
    double observed_exc_ratio,
    bool raw_fallback) {
    uint8_t cur_cb_ver = 1;
    bool should_fit = false;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = entries_.find(key_hash);
        if (it == entries_.end()) return;
        Entry& e = it->second;
        ++e.step_count;
        const bool periodic_due = (e.step_count % update_interval_) == 0;
        const bool spike_due = raw_fallback || (observed_exc_ratio > outlier_trigger_ratio_);
        if (!periodic_due && !spike_due) {
            return;
        }
        ++e.proposals;
        cur_cb_ver = e.prior.codebook_version;
        should_fit = true;
    }

    if (!should_fit || n == 0 || data == nullptr) return;
    const uint8_t next_ver = static_cast<uint8_t>((cur_cb_ver + 1u) & 0xFFu);
    const Prior cand = fit_prior_sampled(data, n, selector_, 0, next_ver, sample_stride_);

    std::lock_guard<std::mutex> lk(mtx_);
    auto it = entries_.find(key_hash);
    if (it == entries_.end()) return;
    Entry& e = it->second;
    if (cand.nbits != e.prior.nbits ||
        cand.base_exp != e.prior.base_exp ||
        cand.zero_aware != e.prior.zero_aware) {
        e.prior = cand;
        ++e.effective_updates;
    }
}

// ============================================================================
// CompressedHostStore
// ============================================================================

CompressedHostStore::CompressedHostStore(const HostStoreConfig& config)
    : config_(config),
      effective_llc_bytes_(
          (config.nt_store_llc_bytes > 0) ? config.nt_store_llc_bytes : detect_host_llc_bytes()),
      arena_(config.arena_chunk_bytes),
      predictor_(16, 0.99, 0.03),
      adjuster_(
          config.selector,
          config.block_shift,
          config.adjuster_update_interval,
          config.outlier_trigger_ratio,
          config.sample_stride) {
    const size_t hw = max_hardware_threads();
    const size_t n_workers = (config_.num_workers > 0)
        ? config_.num_workers
        : std::min<size_t>(8, std::max<size_t>(1, hw));
    threads_.reserve(n_workers);
    for (size_t i = 0; i < n_workers; ++i) {
        threads_.emplace_back([this]() { worker_loop(); });
    }
}

CompressedHostStore::~CompressedHostStore() {
    wait_idle();
    {
        std::lock_guard<std::mutex> lk(jobs_mtx_);
        stop_ = true;
    }
    jobs_cv_.notify_all();
    completed_encode_cv_.notify_all();
    for (auto& th : threads_) {
        if (th.joinable()) {
            th.join();
        }
    }
    {
        std::lock_guard<std::mutex> slk(scratch_mtx_);
        scratch_free_.clear();
    }
}

CompressedHostStore::SliceScratch CompressedHostStore::acquire_slice_scratch(size_t min_bytes) {
    const size_t aligned = (min_bytes + 4095u) & ~size_t{4095u};
    const size_t req = std::max<size_t>(min_bytes, aligned);
    {
        std::lock_guard<std::mutex> lk(scratch_mtx_);
        size_t best_idx = std::numeric_limits<size_t>::max();
        size_t best_cap = std::numeric_limits<size_t>::max();
        for (size_t i = 0; i < scratch_free_.size(); ++i) {
            if (scratch_free_[i].cap >= min_bytes && scratch_free_[i].cap < best_cap) {
                best_idx = i;
                best_cap = scratch_free_[i].cap;
                if (best_cap == req) {
                    break;
                }
            }
        }
        if (best_idx != std::numeric_limits<size_t>::max()) {
            SliceScratch buf = std::move(scratch_free_[best_idx]);
            if (best_idx + 1 < scratch_free_.size()) {
                scratch_free_[best_idx] = std::move(scratch_free_.back());
            }
            scratch_free_.pop_back();
            return buf;
        }
        if (scratch_free_.size() >= kMaxCachedScratchBufs / 2) {
            // Evict the smallest stale scratch buffer so pool converges to active slice size.
            size_t small_idx = 0;
            for (size_t i = 1; i < scratch_free_.size(); ++i) {
                if (scratch_free_[i].cap < scratch_free_[small_idx].cap) {
                    small_idx = i;
                }
            }
            if (small_idx + 1 < scratch_free_.size()) {
                scratch_free_[small_idx] = std::move(scratch_free_.back());
            }
            scratch_free_.pop_back();
        }
    }
    SliceScratch fresh;
    fresh.cap = req;
    fresh.data.reset(new uint8_t[req]);
    return fresh;
}

void CompressedHostStore::release_slice_scratch(std::vector<SliceScratch>& bufs) {
    if (bufs.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(scratch_mtx_);
        for (auto& b : bufs) {
            if (b.data && scratch_free_.size() < kMaxCachedScratchBufs) {
                scratch_free_.push_back(std::move(b));
            }
        }
    }
    bufs.clear();
}

bool CompressedHostStore::should_use_nt_stores(size_t tensor_raw_bytes) const {
    const size_t live = arena_.current_live_span_bytes();
    const size_t working_set = (live > std::numeric_limits<size_t>::max() - tensor_raw_bytes)
        ? std::numeric_limits<size_t>::max()
        : (live + tensor_raw_bytes);
    const size_t effective_workers = std::min(threads_.size(), std::max<size_t>(1, max_hardware_threads()));
    return resolve_nt_store_decision(
        config_.nt_store_policy,
        tensor_raw_bytes,
        working_set,
        effective_llc_bytes_,
        effective_workers);
}

EncodeJobResult CompressedHostStore::encode_sync(uint64_t key_hash, const uint16_t* data, size_t n) {
    const uint64_t t0 = steady_now_ns();
    EncodeJobResult res;
    res.raw_bytes = n * sizeof(uint16_t);

    if (n > std::numeric_limits<uint32_t>::max()) {
        res.status = JobStatus::Failed;
        return res;
    }

    const bool use_nt = should_use_nt_stores(res.raw_bytes);
    const uint8_t bshift = adjuster_.block_shift();
    EncodeOptions opts;
    opts.selector = adjuster_.selector();
    opts.block_shift = bshift;
    opts.fallback_on_expansion = config_.fallback_on_expansion;

    double sampled_exc = -1.0;
    const Prior active = adjuster_.get_or_fit(key_hash, data, n, &sampled_exc);
    opts.codebook_version = active.codebook_version;
    if (sampled_exc >= 0.0 && active.nbits >= 1 && active.nbits <= 4) {
        predictor_.seed_if_empty(key_hash, sampled_exc);
    }

    size_t target_cap = (active.nbits >= 1 && active.nbits <= 4)
        ? predictor_.predict_bytes(key_hash, n, active.nbits, bshift)
        : encoded_max_size(n);

    uint8_t* out_ptr = nullptr;
    size_t out_cap = 0;
    uint64_t slot_id = arena_.allocate(target_cap, &out_ptr, &out_cap);
    if (slot_id == 0) {
        res.status = JobStatus::Failed;
        return res;
    }

    const size_t threads = (n >= (size_t{2} << 20)) ? std::min<size_t>(threads_.size(), 4) : 1;
    EncodeResult enc = encode_into(
        data, n, out_ptr, out_cap, opts, &active, threads, use_nt);

    if (enc.overflowed) {
        arena_.free(slot_id);
        slot_id = 0;
        if (enc.raw_fallback && !config_.allow_raw_in_arena) {
            res.status = JobStatus::Completed;
            res.slot_id = 0;
            res.stored_bytes = n * 2;
            res.raw_fallback = true;
            res.nbits = 0;
            res.codebook_version = active.codebook_version;
        } else {
            const size_t worst_case = opts.fallback_on_expansion
                ? encoded_max_size(n)
                : (encoded_fixed_size(n, active.nbits, bshift) + n);
            arena_.record_overflow((worst_case > target_cap) ? (worst_case - target_cap) : 0);
            slot_id = arena_.allocate(worst_case, &out_ptr, &out_cap);
            if (slot_id == 0) {
                res.status = JobStatus::Failed;
                return res;
            }
            enc = encode_into(
                data, n, out_ptr, out_cap, opts, &active, threads, use_nt);
            if (enc.overflowed) {
                arena_.free(slot_id);
                res.status = JobStatus::Failed;
                return res;
            }
        }
    }

    if (slot_id != 0) {
        if (enc.raw_fallback && !config_.allow_raw_in_arena) {
            arena_.free(slot_id);
            slot_id = 0;
            res.stored_bytes = n * 2;
        } else {
            arena_.shrink_tail(slot_id, enc.written_bytes);
            res.stored_bytes = enc.written_bytes;
        }
    }

    const double elapsed_s = static_cast<double>(steady_now_ns() - t0) / 1e9;
    const double exc_ratio = (n > 0) ? (static_cast<double>(enc.num_exceptions) / static_cast<double>(n)) : 0.0;
    if (!enc.raw_fallback && enc.nbits >= 1 && enc.nbits <= 4) {
        predictor_.observe(key_hash, exc_ratio);
    }
    adjuster_.maybe_recalibrate(key_hash, data, n, exc_ratio, enc.raw_fallback);

    res.status = JobStatus::Completed;
    res.slot_id = slot_id;
    res.num_exceptions = enc.num_exceptions;
    res.nbits = enc.nbits;
    res.base_exp = enc.base_exp;
    res.codebook_version = enc.codebook_version;
    res.raw_fallback = enc.raw_fallback;
    res.encode_time_s = elapsed_s;

    {
        std::lock_guard<std::mutex> lk(stats_mtx_);
        ++stats_.encode_jobs;
        if (use_nt) ++stats_.nt_store_encode_jobs;
        if (enc.raw_fallback) ++stats_.raw_fallback_jobs;
        stats_.total_encode_time_s += elapsed_s;
    }
    return res;
}

DecodeJobResult CompressedHostStore::decode_sync(
    uint64_t slot_id,
    uint16_t* dst,
    size_t dst_cap,
    bool free_slot) {
    const uint64_t t0 = steady_now_ns();
    DecodeJobResult res;
    const uint8_t* in_ptr = nullptr;
    size_t in_bytes = 0;
    if (!arena_.get(slot_id, &in_ptr, &in_bytes)) {
        res.status = JobStatus::Failed;
        return res;
    }
    Header hdr;
    size_t raw_bytes = in_bytes;
    if (parse_adac_header(in_ptr, in_bytes, hdr)) {
        raw_bytes = static_cast<size_t>(hdr.num_elements) * sizeof(uint16_t);
    }
    const bool use_nt = should_use_nt_stores(raw_bytes);
    const size_t threads = (in_bytes >= (size_t{4} << 20)) ? std::min<size_t>(threads_.size(), 4) : 1;
    const bool ok = decode_into(in_ptr, in_bytes, dst, dst_cap, threads, &hdr, use_nt);
    if (free_slot) {
        arena_.free(slot_id);
    }
    const double elapsed_s = static_cast<double>(steady_now_ns() - t0) / 1e9;
    if (!ok) {
        res.status = JobStatus::Failed;
        return res;
    }
    res.status = JobStatus::Completed;
    res.decoded_elements = hdr.num_elements;
    res.decode_time_s = elapsed_s;
    {
        std::lock_guard<std::mutex> lk(stats_mtx_);
        ++stats_.decode_jobs;
        if (use_nt) ++stats_.nt_store_decode_jobs;
        stats_.total_decode_time_s += elapsed_s;
    }
    return res;
}

uint64_t CompressedHostStore::submit_encode(
    uint64_t key_hash,
    const uint16_t* data,
    size_t n,
    double score) {
    auto job = std::make_shared<Job>();
    job->is_encode = true;
    job->priority_tier = static_cast<int>(JobPriorityTier::Encode);
    job->sub_key = -score;  // Higher score -> smaller sub_key -> runs sooner
    job->key_hash = key_hash;
    job->src_data = data;
    job->num_elements = n;
    job->block_size = size_t{1} << adjuster_.block_shift();
    job->num_blocks = (n > 0) ? ((n + job->block_size - 1) / job->block_size) : 0;
    const size_t slice_elems = std::max<size_t>(job->block_size, config_.slice_bytes / sizeof(uint16_t));
    job->slice_blocks = std::max<size_t>(1, slice_elems / job->block_size);
    job->total_slices = std::max<size_t>(1, (job->num_blocks + job->slice_blocks - 1) / job->slice_blocks);
    job->enqueue_ns = steady_now_ns();
    job->enc_result.raw_bytes = n * sizeof(uint16_t);

    uint64_t jid = 0;
    {
        std::lock_guard<std::mutex> lk(jobs_mtx_);
        jid = next_job_id_++;
        job->id = jid;
        job->seq = next_seq_++;
        active_jobs_.push_back(job);
        job_map_.emplace(jid, job);
        ++pending_or_running_jobs_;
    }
    jobs_cv_.notify_all();
    return jid;
}

uint64_t CompressedHostStore::submit_decode(
    uint64_t slot_id,
    uint16_t* dst,
    size_t dst_cap,
    JobPriorityTier tier,
    double deadline_ms,
    bool free_slot_on_done) {
    auto job = std::make_shared<Job>();
    job->is_encode = false;
    job->priority_tier = static_cast<int>(tier);
    job->sub_key = deadline_ms;  // Earlier deadline -> smaller sub_key -> runs sooner (EDF)
    job->slot_id = slot_id;
    job->dst_data = dst;
    job->dst_cap = dst_cap;
    job->free_slot_on_done = free_slot_on_done;
    job->enqueue_ns = steady_now_ns();

    const uint8_t* in_ptr = nullptr;
    size_t in_bytes = 0;
    size_t approx_blocks = 1;
    if (arena_.get(slot_id, &in_ptr, &in_bytes)) {
        Header hdr;
        if (parse_adac_header(in_ptr, in_bytes, hdr) && hdr.nbits >= 1 && hdr.nbits <= 4 && hdr.num_elements > 0) {
            const size_t bsize = size_t{1} << std::max<uint8_t>(3, std::min<uint8_t>(20, hdr.block_shift));
            approx_blocks = (hdr.num_elements + bsize - 1) / bsize;
            const size_t slice_elems = std::max<size_t>(bsize, config_.slice_bytes / sizeof(uint16_t));
            job->slice_blocks = std::max<size_t>(1, slice_elems / bsize);
        }
    }
    job->total_slices = std::max<size_t>(1, (approx_blocks + job->slice_blocks - 1) / job->slice_blocks);

    uint64_t jid = 0;
    {
        std::lock_guard<std::mutex> lk(jobs_mtx_);
        jid = next_job_id_++;
        job->id = jid;
        job->seq = next_seq_++;
        active_jobs_.push_back(job);
        job_map_.emplace(jid, job);
        ++pending_or_running_jobs_;
    }
    jobs_cv_.notify_all();
    return jid;
}

bool CompressedHostStore::promote_job(uint64_t job_id, JobPriorityTier new_tier, double deadline_ms) {
    std::lock_guard<std::mutex> lk(jobs_mtx_);
    auto it = job_map_.find(job_id);
    if (it == job_map_.end()) return false;
    const auto& job = it->second;
    const JobStatus st = job->status.load(std::memory_order_acquire);
    if (st == JobStatus::Completed || st == JobStatus::Cancelled || st == JobStatus::Failed) {
        return false;
    }
    job->priority_tier = std::min(job->priority_tier, static_cast<int>(new_tier));
    job->sub_key = deadline_ms;
    jobs_cv_.notify_all();
    return true;
}

bool CompressedHostStore::cancel_job(uint64_t job_id) {
    std::shared_ptr<Job> job;
    {
        std::lock_guard<std::mutex> lk(jobs_mtx_);
        auto it = job_map_.find(job_id);
        if (it == job_map_.end()) return false;
        job = it->second;
        const JobStatus st = job->status.load(std::memory_order_acquire);
        if (st == JobStatus::Completed || st == JobStatus::Cancelled || st == JobStatus::Failed) {
            return false;
        }
        // Fast path: unstarted job -> claim all slices immediately so no worker touches it.
        size_t expected = 0;
        if (job->next_slice.compare_exchange_strong(expected, job->total_slices, std::memory_order_acq_rel)) {
            job->cancel_requested.store(true, std::memory_order_release);
            job->status.store(JobStatus::Cancelled, std::memory_order_release);
            if (job->is_encode) {
                job->enc_result.status = JobStatus::Cancelled;
            } else {
                job->dec_result.status = JobStatus::Cancelled;
            }
            active_jobs_.erase(
                std::remove(active_jobs_.begin(), active_jobs_.end(), job),
                active_jobs_.end());
            --pending_or_running_jobs_;
            if (pending_or_running_jobs_ == 0) {
                idle_cv_.notify_all();
            }
            {
                std::lock_guard<std::mutex> dlk(job->done_mtx);
                job->done = true;
            }
            job->done_cv.notify_all();
            {
                std::lock_guard<std::mutex> slk(stats_mtx_);
                ++stats_.cancelled_jobs;
            }
            job_map_.erase(it);
            return true;
        }
        // Already running: mark cancel_requested so remaining unclaimed slices skip.
        job->cancel_requested.store(true, std::memory_order_release);
    }
    return false;
}

std::shared_ptr<CompressedHostStore::Job> CompressedHostStore::pick_next_job_locked() {
    std::shared_ptr<Job> best;
    for (const auto& j : active_jobs_) {
        if (j->cancel_requested.load(std::memory_order_relaxed)) {
            if (j->next_slice.load(std::memory_order_relaxed) >= j->total_slices) {
                continue;
            }
        }
        if (j->next_slice.load(std::memory_order_relaxed) >= j->total_slices) {
            continue;
        }
        if (!best) {
            best = j;
        } else if (j->priority_tier != best->priority_tier) {
            if (j->priority_tier < best->priority_tier) best = j;
        } else if (j->sub_key != best->sub_key) {
            if (j->sub_key < best->sub_key) best = j;
        } else if (j->seq < best->seq) {
            best = j;
        }
    }
    return best;
}

void CompressedHostStore::worker_loop() {
    for (;;) {
        std::shared_ptr<Job> job;
        size_t slice_idx = 0;
        {
            std::unique_lock<std::mutex> lk(jobs_mtx_);
            for (;;) {
                if (stop_) return;
                job = pick_next_job_locked();
                if (job) {
                    const size_t cand = job->next_slice.fetch_add(1, std::memory_order_acq_rel);
                    if (cand < job->total_slices) {
                        slice_idx = cand;
                        JobStatus expected = JobStatus::Queued;
                        job->status.compare_exchange_strong(
                            expected, JobStatus::Running, std::memory_order_acq_rel);
                        bool sr = false;
                        if (job->start_recorded.compare_exchange_strong(sr, true, std::memory_order_acq_rel)) {
                            job->start_ns = steady_now_ns();
                        }
                        break;
                    }
                    // All slices were just claimed by another worker; remove from active_jobs_.
                    active_jobs_.erase(
                        std::remove(active_jobs_.begin(), active_jobs_.end(), job),
                        active_jobs_.end());
                    job.reset();
                    continue;
                }
                jobs_cv_.wait(lk, [&]() {
                    return stop_ || pick_next_job_locked() != nullptr;
                });
            }
        }

        execute_slice(job, slice_idx);
    }
}

void CompressedHostStore::mark_job_done(const std::shared_ptr<Job>& job) {
    {
        std::lock_guard<std::mutex> dlk(job->done_mtx);
        job->done = true;
    }
    job->done_cv.notify_all();
    {
        std::lock_guard<std::mutex> lk(jobs_mtx_);
        active_jobs_.erase(
            std::remove(active_jobs_.begin(), active_jobs_.end(), job),
            active_jobs_.end());
        if (pending_or_running_jobs_ > 0) {
            --pending_or_running_jobs_;
        }
        if (job->is_encode) {
            completed_encode_ids_.push_back(job->id);
            if (completed_encode_ids_.size() > 8192) {
                while (!completed_encode_ids_.empty() &&
                       job_map_.find(completed_encode_ids_.front()) == job_map_.end()) {
                    completed_encode_ids_.pop_front();
                }
            }
            completed_encode_cv_.notify_one();
        }
        if (pending_or_running_jobs_ == 0) {
            idle_cv_.notify_all();
        }
    }
}

void CompressedHostStore::init_encode_job(const std::shared_ptr<Job>& job) {
    const size_t n = job->num_elements;
    const uint8_t bshift = adjuster_.block_shift();

    if (n > std::numeric_limits<uint32_t>::max() || (n > 0 && job->src_data == nullptr)) {
        job->init_ok.store(false, std::memory_order_release);
        return;
    }

    if (n == 0) {
        job->direct_raw = true;
        job->active_prior.nbits = 0;
        job->active_prior.codebook_version = 1;
        return;
    }

    double sampled_exc = -1.0;
    job->active_prior = adjuster_.get_or_fit(job->key_hash, job->src_data, n, &sampled_exc);
    const uint8_t nbits = job->active_prior.nbits;
    if (nbits < 1 || nbits > 4) {
        job->direct_raw = true;
        return;
    }
    if (sampled_exc >= 0.0) {
        predictor_.seed_if_empty(job->key_hash, sampled_exc);
    }

    job->fixed_size = encoded_fixed_size(n, nbits, bshift);
    if (config_.fallback_on_expansion && job->fixed_size >= n * 2) {
        job->direct_raw = true;
        return;
    }

    job->max_allowed_exc = (config_.fallback_on_expansion && (n * 2 > job->fixed_size))
        ? (n * 2 - job->fixed_size - 1)
        : std::numeric_limits<size_t>::max();

    job->use_nt = should_use_nt_stores(n * sizeof(uint16_t));
    job->pred_bytes = predictor_.predict_bytes(job->key_hash, n, nbits, bshift);
    size_t out_cap = 0;
    job->slot_id = arena_.allocate(job->pred_bytes, &job->arena_out_ptr, &out_cap);
    if (job->slot_id == 0 || job->arena_out_ptr == nullptr) {
        job->init_ok.store(false, std::memory_order_release);
        return;
    }
    job->pred_bytes = out_cap;

    if (job->total_slices > 1) {
        job->local_block_exc.resize(job->num_blocks, 0);
        job->slice_exc_bufs.resize(job->total_slices);
        job->slice_exc_counts.resize(job->total_slices, 0);
    }
}

void CompressedHostStore::finalize_encode_job(const std::shared_ptr<Job>& job) {
    const size_t n = job->num_elements;
    const uint8_t bshift = adjuster_.block_shift();
    const double q_wait_s = (job->start_ns >= job->enqueue_ns)
        ? (static_cast<double>(job->start_ns - job->enqueue_ns) / 1e9)
        : 0.0;
    const double enc_elapsed_s = static_cast<double>(steady_now_ns() - job->start_ns) / 1e9;

    auto release_slot_if_live = [&]() {
        if (job->slot_id != 0) {
            arena_.free(job->slot_id);
            job->slot_id = 0;
        }
        release_slice_scratch(job->slice_exc_bufs);
        job->local_block_exc.clear();
    };

    if (job->cancel_requested.load(std::memory_order_acquire)) {
        release_slot_if_live();
        job->enc_result.status = JobStatus::Cancelled;
        job->status.store(JobStatus::Cancelled, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            ++stats_.cancelled_jobs;
        }
        mark_job_done(job);
        return;
    }

    if (!job->init_ok.load(std::memory_order_acquire)) {
        release_slot_if_live();
        job->enc_result.status = JobStatus::Failed;
        job->status.store(JobStatus::Failed, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            ++stats_.failed_jobs;
        }
        mark_job_done(job);
        return;
    }

    auto emit_raw_fallback = [&](uint8_t cb_ver) -> bool {
        if (!config_.allow_raw_in_arena && n > 0) {
            release_slot_if_live();
            job->enc_result.slot_id = 0;
            job->enc_result.stored_bytes = n * 2;
            job->enc_result.num_exceptions = 0;
            job->enc_result.nbits = 0;
            job->enc_result.base_exp = 0;
            job->enc_result.codebook_version = cb_ver;
            job->enc_result.raw_fallback = true;
            return true;
        }
        const size_t raw_total = encoded_max_size(n);
        if (job->slot_id == 0 || job->pred_bytes < raw_total) {
            release_slot_if_live();
            size_t cap = 0;
            uint8_t* ptr = nullptr;
            job->slot_id = arena_.allocate(raw_total, &ptr, &cap);
            if (job->slot_id == 0) return false;
            job->arena_out_ptr = ptr;
        }
        if (!encode_raw_into(job->src_data, n, cb_ver, bshift, job->arena_out_ptr, raw_total)) {
            return false;
        }
        arena_.shrink_tail(job->slot_id, raw_total);
        job->enc_result.slot_id = job->slot_id;
        job->enc_result.stored_bytes = raw_total;
        job->enc_result.num_exceptions = 0;
        job->enc_result.nbits = 0;
        job->enc_result.base_exp = 0;
        job->enc_result.codebook_version = cb_ver;
        job->enc_result.raw_fallback = true;
        return true;
    };

    if (job->direct_raw) {
        if (!emit_raw_fallback(job->active_prior.codebook_version)) {
            release_slot_if_live();
            job->enc_result.status = JobStatus::Failed;
            job->status.store(JobStatus::Failed, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(stats_mtx_);
                ++stats_.failed_jobs;
            }
            mark_job_done(job);
            return;
        }
        adjuster_.maybe_recalibrate(job->key_hash, job->src_data, n, 1.0, true);
        job->enc_result.status = JobStatus::Completed;
        job->enc_result.encode_time_s = enc_elapsed_s;
        job->enc_result.queue_wait_s = q_wait_s;
        job->status.store(JobStatus::Completed, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            ++stats_.encode_jobs;
            ++stats_.raw_fallback_jobs;
            stats_.total_encode_time_s += enc_elapsed_s;
            stats_.total_encode_queue_wait_s += q_wait_s;
        }
        mark_job_done(job);
        return;
    }

    if (job->total_slices == 1) {
        // Single-slice path already executed encode_into inside execute_slice;
        // check job->enc_result which slice 0 populated!
        if (job->enc_result.status == JobStatus::Failed) {
            release_slot_if_live();
            job->status.store(JobStatus::Failed, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(stats_mtx_);
                ++stats_.failed_jobs;
            }
            mark_job_done(job);
            return;
        }
        const double exc_ratio = (n > 0)
            ? (static_cast<double>(job->enc_result.num_exceptions) / static_cast<double>(n))
            : 0.0;
        if (!job->enc_result.raw_fallback && job->enc_result.nbits >= 1 && job->enc_result.nbits <= 4) {
            predictor_.observe(job->key_hash, exc_ratio);
        }
        adjuster_.maybe_recalibrate(job->key_hash, job->src_data, n, exc_ratio, job->enc_result.raw_fallback);
        job->enc_result.encode_time_s = enc_elapsed_s;
        job->enc_result.queue_wait_s = q_wait_s;
        job->status.store(JobStatus::Completed, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            ++stats_.encode_jobs;
            if (job->use_nt) ++stats_.nt_store_encode_jobs;
            if (job->enc_result.raw_fallback) ++stats_.raw_fallback_jobs;
            stats_.total_encode_time_s += enc_elapsed_s;
            stats_.total_encode_queue_wait_s += q_wait_s;
        }
        mark_job_done(job);
        return;
    }

    // Multi-slice merge.
    const uint8_t nbits = job->active_prior.nbits;
    const bool zero_aware = job->active_prior.zero_aware && (nbits >= 2);
    const uint8_t base_exp = job->active_prior.base_exp;
    const uint8_t cb_ver = job->active_prior.codebook_version;
    const uint8_t flags = zero_aware ? kFlagZeroAware : 0;

    if (job->aborted.load(std::memory_order_acquire)) {
        if (!emit_raw_fallback(cb_ver)) {
            release_slot_if_live();
            job->enc_result.status = JobStatus::Failed;
            job->status.store(JobStatus::Failed, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(stats_mtx_);
                ++stats_.failed_jobs;
            }
            mark_job_done(job);
            return;
        }
        adjuster_.maybe_recalibrate(job->key_hash, job->src_data, n, 1.0, true);
        job->enc_result.status = JobStatus::Completed;
        job->enc_result.encode_time_s = enc_elapsed_s;
        job->enc_result.queue_wait_s = q_wait_s;
        job->status.store(JobStatus::Completed, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            ++stats_.encode_jobs;
            if (job->use_nt) ++stats_.nt_store_encode_jobs;
            ++stats_.raw_fallback_jobs;
            stats_.total_encode_time_s += enc_elapsed_s;
            stats_.total_encode_queue_wait_s += q_wait_s;
        }
        mark_job_done(job);
        return;
    }

    const size_t num_lanes = (n + 7) / 8;
    const size_t exp_bytes = num_lanes * nbits;
    uint8_t* block_base_ptr = job->arena_out_ptr + kAdacHeaderSize + n + exp_bytes;

    std::vector<size_t> slice_offsets(job->total_slices, 0);
    size_t running_exc = 0;
    for (size_t s = 0; s < job->total_slices; ++s) {
        const size_t b0 = s * job->slice_blocks;
        const size_t b1 = std::min(job->num_blocks, b0 + job->slice_blocks);
        slice_offsets[s] = running_exc;
        for (size_t b = b0; b < b1; ++b) {
            const uint32_t v = static_cast<uint32_t>(running_exc + job->local_block_exc[b]);
            block_base_ptr[b * 4 + 0] = static_cast<uint8_t>(v & 0xFFu);
            block_base_ptr[b * 4 + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
            block_base_ptr[b * 4 + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
            block_base_ptr[b * 4 + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
        }
        running_exc += job->slice_exc_counts[s];
    }

    const size_t total_len = job->fixed_size + running_exc;
    if (config_.fallback_on_expansion && total_len >= n * 2) {
        if (!emit_raw_fallback(cb_ver)) {
            release_slot_if_live();
            job->enc_result.status = JobStatus::Failed;
            job->status.store(JobStatus::Failed, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(stats_mtx_);
                ++stats_.failed_jobs;
            }
            mark_job_done(job);
            return;
        }
        adjuster_.maybe_recalibrate(job->key_hash, job->src_data, n, 1.0, true);
        job->enc_result.status = JobStatus::Completed;
        job->enc_result.encode_time_s = enc_elapsed_s;
        job->enc_result.queue_wait_s = q_wait_s;
        job->status.store(JobStatus::Completed, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            ++stats_.encode_jobs;
            if (job->use_nt) ++stats_.nt_store_encode_jobs;
            ++stats_.raw_fallback_jobs;
            stats_.total_encode_time_s += enc_elapsed_s;
            stats_.total_encode_queue_wait_s += q_wait_s;
        }
        mark_job_done(job);
        return;
    }

    if (total_len > job->pred_bytes) {
        // Rare prediction overflow: copy already-encoded fixed region + slices into exact slot (no re-encode).
        arena_.record_overflow(total_len - job->pred_bytes);
        uint8_t* new_ptr = nullptr;
        size_t new_cap = 0;
        const uint64_t new_slot = arena_.allocate(total_len, &new_ptr, &new_cap);
        if (new_slot == 0) {
            release_slot_if_live();
            job->enc_result.status = JobStatus::Failed;
            job->status.store(JobStatus::Failed, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(stats_mtx_);
                ++stats_.failed_jobs;
            }
            mark_job_done(job);
            return;
        }
        std::memcpy(new_ptr + kAdacHeaderSize, job->arena_out_ptr + kAdacHeaderSize, job->fixed_size - kAdacHeaderSize);
        arena_.free(job->slot_id);
        job->slot_id = new_slot;
        job->arena_out_ptr = new_ptr;
    }

    Header h;
    h.nbits = nbits;
    h.flags = flags;
    h.base_exp = base_exp;
    h.codebook_version = cb_ver;
    h.block_shift = bshift;
    h.num_elements = static_cast<uint32_t>(n);
    h.num_exceptions = static_cast<uint32_t>(running_exc);
    write_adac_header(job->arena_out_ptr, h);

    if (running_exc > 0) {
        uint8_t* exc_dst = job->arena_out_ptr + job->fixed_size;
        for (size_t s = 0; s < job->total_slices; ++s) {
            if (job->slice_exc_counts[s] > 0) {
                std::memcpy(exc_dst + slice_offsets[s], job->slice_exc_bufs[s].data.get(), job->slice_exc_counts[s]);
            }
        }
    }
    arena_.shrink_tail(job->slot_id, total_len);
    release_slice_scratch(job->slice_exc_bufs);
    job->local_block_exc.clear();

    const double exc_ratio = (n > 0) ? (static_cast<double>(running_exc) / static_cast<double>(n)) : 0.0;
    predictor_.observe(job->key_hash, exc_ratio);
    adjuster_.maybe_recalibrate(job->key_hash, job->src_data, n, exc_ratio, false);

    job->enc_result.status = JobStatus::Completed;
    job->enc_result.slot_id = job->slot_id;
    job->enc_result.stored_bytes = total_len;
    job->enc_result.num_exceptions = static_cast<uint32_t>(running_exc);
    job->enc_result.nbits = nbits;
    job->enc_result.base_exp = base_exp;
    job->enc_result.codebook_version = cb_ver;
    job->enc_result.raw_fallback = false;
    job->enc_result.encode_time_s = enc_elapsed_s;
    job->enc_result.queue_wait_s = q_wait_s;
    job->status.store(JobStatus::Completed, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lk(stats_mtx_);
        ++stats_.encode_jobs;
        if (job->use_nt) ++stats_.nt_store_encode_jobs;
        stats_.total_encode_time_s += enc_elapsed_s;
        stats_.total_encode_queue_wait_s += q_wait_s;
    }
    mark_job_done(job);
}

void CompressedHostStore::init_decode_job(const std::shared_ptr<Job>& job) {
    const uint8_t* in_ptr = nullptr;
    size_t in_bytes = 0;
    if (!arena_.get(job->slot_id, &in_ptr, &in_bytes)) {
        job->init_ok.store(false, std::memory_order_release);
        return;
    }
    Header& h = job->dec_header;
    if (!parse_adac_header(in_ptr, in_bytes, h) || h.num_elements > job->dst_cap) {
        job->init_ok.store(false, std::memory_order_release);
        return;
    }
    const size_t n = h.num_elements;
    job->num_elements = n;
    if (n == 0) {
        job->direct_raw = true;
        return;
    }
    if (job->dst_data == nullptr) {
        job->init_ok.store(false, std::memory_order_release);
        return;
    }
    if (h.nbits == 0) {
        if (in_bytes != kAdacHeaderSize + n * 2) {
            job->init_ok.store(false, std::memory_order_release);
            return;
        }
        job->direct_raw = true;
        job->dec_sign_mass = in_ptr + kAdacHeaderSize;
        return;
    }
    if (h.nbits > 4 || h.block_shift < 3 || h.block_shift > 20) {
        job->init_ok.store(false, std::memory_order_release);
        return;
    }
    job->use_nt = should_use_nt_stores(n * sizeof(uint16_t));
    const size_t block_size = size_t{1} << h.block_shift;
    const size_t num_blocks = (n + block_size - 1) / block_size;
    const size_t num_lanes = (n + 7) / 8;
    const size_t exp_bytes = num_lanes * h.nbits;
    const size_t bb_bytes = num_blocks * 4;
    const size_t expected_size = kAdacHeaderSize + n + exp_bytes + bb_bytes + h.num_exceptions;
    if (in_bytes != expected_size) {
        job->init_ok.store(false, std::memory_order_release);
        return;
    }

    job->block_size = block_size;
    job->num_blocks = num_blocks;
    job->dec_sign_mass = in_ptr + kAdacHeaderSize;
    job->dec_exp_data = job->dec_sign_mass + n;
    job->dec_block_base = job->dec_exp_data + exp_bytes;
    job->dec_invalid_exp = job->dec_block_base + bb_bytes;

    uint32_t prev_exc = 0;
    for (size_t b = 0; b < num_blocks; ++b) {
        const uint8_t* p = job->dec_block_base + b * 4;
        const uint32_t cur = static_cast<uint32_t>(p[0]) |
                             (static_cast<uint32_t>(p[1]) << 8) |
                             (static_cast<uint32_t>(p[2]) << 16) |
                             (static_cast<uint32_t>(p[3]) << 24);
        if (cur < prev_exc || cur > h.num_exceptions) {
            job->init_ok.store(false, std::memory_order_release);
            return;
        }
        prev_exc = cur;
    }
    if (prev_exc != h.num_exceptions) {
        job->init_ok.store(false, std::memory_order_release);
        return;
    }
    build_decode_lut(h, job->code_lut);
}

void CompressedHostStore::finalize_decode_job(const std::shared_ptr<Job>& job) {
    const double q_wait_s = (job->start_ns >= job->enqueue_ns)
        ? (static_cast<double>(job->start_ns - job->enqueue_ns) / 1e9)
        : 0.0;
    const double dec_elapsed_s = static_cast<double>(steady_now_ns() - job->start_ns) / 1e9;

    if (job->free_slot_on_done && job->slot_id != 0) {
        arena_.free(job->slot_id);
        job->slot_id = 0;
    }

    if (job->cancel_requested.load(std::memory_order_acquire)) {
        job->dec_result.status = JobStatus::Cancelled;
        job->status.store(JobStatus::Cancelled, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            ++stats_.cancelled_jobs;
        }
        mark_job_done(job);
        return;
    }

    if (!job->init_ok.load(std::memory_order_acquire) || job->aborted.load(std::memory_order_acquire)) {
        job->dec_result.status = JobStatus::Failed;
        job->status.store(JobStatus::Failed, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(stats_mtx_);
            ++stats_.failed_jobs;
        }
        mark_job_done(job);
        return;
    }

    job->dec_result.status = JobStatus::Completed;
    job->dec_result.decoded_elements = job->num_elements;
    job->dec_result.decode_time_s = dec_elapsed_s;
    job->dec_result.queue_wait_s = q_wait_s;
    job->status.store(JobStatus::Completed, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lk(stats_mtx_);
        ++stats_.decode_jobs;
        if (!job->direct_raw && job->use_nt) ++stats_.nt_store_decode_jobs;
        stats_.total_decode_time_s += dec_elapsed_s;
        stats_.total_decode_queue_wait_s += q_wait_s;
    }
    mark_job_done(job);
}

void CompressedHostStore::execute_slice(const std::shared_ptr<Job>& job, size_t slice_idx) {
    if (job->is_encode) {
        std::call_once(job->init_flag, [this, &job]() { init_encode_job(job); });
        if (job->init_ok.load(std::memory_order_acquire) &&
            !job->cancel_requested.load(std::memory_order_acquire) &&
            !job->direct_raw) {
            if (job->total_slices == 1) {
                EncodeOptions opts;
                opts.selector = adjuster_.selector();
                opts.block_shift = adjuster_.block_shift();
                opts.fallback_on_expansion = config_.fallback_on_expansion;
                opts.codebook_version = job->active_prior.codebook_version;

                EncodeResult enc = encode_into(
                    job->src_data,
                    job->num_elements,
                    job->arena_out_ptr,
                    job->pred_bytes,
                    opts,
                    &job->active_prior,
                    1,
                    job->use_nt);

                if (enc.overflowed) {
                    arena_.free(job->slot_id);
                    job->slot_id = 0;
                    if (enc.raw_fallback && !config_.allow_raw_in_arena) {
                        job->enc_result.slot_id = 0;
                        job->enc_result.stored_bytes = job->num_elements * 2;
                        job->enc_result.raw_fallback = true;
                        job->enc_result.nbits = 0;
                        job->enc_result.codebook_version = job->active_prior.codebook_version;
                        job->enc_result.status = JobStatus::Completed;
                    } else {
                        const size_t worst_case = opts.fallback_on_expansion
                            ? encoded_max_size(job->num_elements)
                            : (job->fixed_size + job->num_elements);
                        arena_.record_overflow((worst_case > job->pred_bytes) ? (worst_case - job->pred_bytes) : 0);
                        uint8_t* ptr = nullptr;
                        size_t cap = 0;
                        job->slot_id = arena_.allocate(worst_case, &ptr, &cap);
                        if (job->slot_id == 0) {
                            job->enc_result.status = JobStatus::Failed;
                        } else {
                            job->arena_out_ptr = ptr;
                            enc = encode_into(
                                job->src_data,
                                job->num_elements,
                                ptr,
                                cap,
                                opts,
                                &job->active_prior,
                                1,
                                job->use_nt);
                            if (enc.overflowed) {
                                job->enc_result.status = JobStatus::Failed;
                            }
                        }
                    }
                }
                if (job->slot_id != 0 && !enc.overflowed) {
                    if (enc.raw_fallback && !config_.allow_raw_in_arena) {
                        arena_.free(job->slot_id);
                        job->slot_id = 0;
                        job->enc_result.stored_bytes = job->num_elements * 2;
                    } else {
                        arena_.shrink_tail(job->slot_id, enc.written_bytes);
                        job->enc_result.stored_bytes = enc.written_bytes;
                    }
                    job->enc_result.slot_id = job->slot_id;
                    job->enc_result.num_exceptions = enc.num_exceptions;
                    job->enc_result.nbits = enc.nbits;
                    job->enc_result.base_exp = enc.base_exp;
                    job->enc_result.codebook_version = enc.codebook_version;
                    job->enc_result.raw_fallback = enc.raw_fallback;
                    job->enc_result.status = JobStatus::Completed;
                }
            } else if (!job->aborted.load(std::memory_order_acquire)) {
                const size_t b0 = slice_idx * job->slice_blocks;
                const size_t b1 = std::min(job->num_blocks, b0 + job->slice_blocks);
                if (b0 < b1) {
                    const size_t elem0 = b0 * job->block_size;
                    const size_t elem1 = std::min(job->num_elements, b1 * job->block_size);
                    job->slice_exc_bufs[slice_idx] = acquire_slice_scratch((elem1 - elem0) + 32);

                    const uint8_t nbits = job->active_prior.nbits;
                    const bool zero_aware = job->active_prior.zero_aware && (nbits >= 2);
                    const size_t num_lanes = (job->num_elements + 7) / 8;
                    uint8_t* sign_mass = job->arena_out_ptr + kAdacHeaderSize;
                    uint8_t* exp_data = sign_mass + job->num_elements;

                    const size_t cur_g = job->global_exc.load(std::memory_order_relaxed);
                    if (cur_g > job->max_allowed_exc) {
                        job->aborted.store(true, std::memory_order_release);
                    } else {
                        const size_t rem_allowed = (job->max_allowed_exc == std::numeric_limits<size_t>::max())
                            ? std::numeric_limits<size_t>::max()
                            : (job->max_allowed_exc - cur_g);
                        uint32_t s_exc = 0;
                        const bool ok = encode_block_slice(
                            nbits,
                            zero_aware,
                            job->src_data,
                            job->num_elements,
                            b0,
                            b1,
                            job->block_size,
                            job->active_prior.base_exp,
                            sign_mass,
                            exp_data,
                            job->slice_exc_bufs[slice_idx].data.get(),
                            nullptr,
                            job->local_block_exc.data() + b0,
                            0,
                            rem_allowed,
                            s_exc,
                            job->use_nt);
                        job->slice_exc_counts[slice_idx] = s_exc;
                        const size_t prev_g = job->global_exc.fetch_add(s_exc, std::memory_order_relaxed);
                        if (!ok || (job->max_allowed_exc != std::numeric_limits<size_t>::max() &&
                                    prev_g + s_exc > job->max_allowed_exc)) {
                            job->aborted.store(true, std::memory_order_release);
                        }
                        (void)num_lanes;
                    }
                }
            }
        }
        if (job->finished_slices.fetch_add(1, std::memory_order_acq_rel) + 1 == job->total_slices) {
            finalize_encode_job(job);
        }
        return;
    }

    // Decode slice
    std::call_once(job->init_flag, [this, &job]() { init_decode_job(job); });
    if (job->init_ok.load(std::memory_order_acquire) &&
        !job->cancel_requested.load(std::memory_order_acquire)) {
        if (job->direct_raw) {
            if (slice_idx == 0 && job->num_elements > 0) {
                std::memcpy(job->dst_data, job->dec_sign_mass, job->num_elements * 2);
            }
        } else if (!job->aborted.load(std::memory_order_acquire)) {
            const size_t b0 = slice_idx * job->slice_blocks;
            const size_t b1 = std::min(job->num_blocks, b0 + job->slice_blocks);
            if (b0 < b1) {
                const bool ok = decode_block_slice(
                    b0,
                    b1,
                    job->num_elements,
                    job->block_size,
                    job->dec_header.num_exceptions,
                    job->dec_header.nbits,
                    job->code_lut,
                    job->dec_sign_mass,
                    job->dec_exp_data,
                    job->dec_block_base,
                    job->dec_invalid_exp,
                    job->dst_data,
                    job->use_nt);
                if (!ok) {
                    job->aborted.store(true, std::memory_order_release);
                }
            }
        }
    }
    if (job->finished_slices.fetch_add(1, std::memory_order_acq_rel) + 1 == job->total_slices) {
        finalize_decode_job(job);
    }
}

EncodeJobResult CompressedHostStore::wait_encode(uint64_t job_id) {
    std::shared_ptr<Job> job;
    {
        std::lock_guard<std::mutex> lk(jobs_mtx_);
        auto it = job_map_.find(job_id);
        if (it == job_map_.end()) {
            EncodeJobResult missing;
            missing.status = JobStatus::Failed;
            return missing;
        }
        job = it->second;
    }
    {
        std::unique_lock<std::mutex> dlk(job->done_mtx);
        job->done_cv.wait(dlk, [&]() { return job->done; });
    }
    EncodeJobResult res = job->enc_result;
    {
        std::lock_guard<std::mutex> lk(jobs_mtx_);
        job_map_.erase(job_id);
    }
    return res;
}

bool CompressedHostStore::wait_next_encode(
    uint64_t* out_job_id,
    EncodeJobResult* out_result,
    double timeout_s) {
    const auto deadline = (timeout_s > 0.0)
        ? (std::chrono::steady_clock::now() +
           std::chrono::duration_cast<std::chrono::steady_clock::duration>(
               std::chrono::duration<double>(timeout_s)))
        : std::chrono::steady_clock::time_point{};

    std::unique_lock<std::mutex> lk(jobs_mtx_);
    for (;;) {
        while (!completed_encode_ids_.empty()) {
            const uint64_t jid = completed_encode_ids_.front();
            completed_encode_ids_.pop_front();
            auto it = job_map_.find(jid);
            if (it == job_map_.end()) {
                continue;
            }
            const auto job = it->second;
            job_map_.erase(it);
            if (out_job_id != nullptr) {
                *out_job_id = jid;
            }
            if (out_result != nullptr) {
                *out_result = job->enc_result;
            }
            return true;
        }
        if (stop_ || timeout_s == 0.0) {
            return false;
        }
        if (timeout_s < 0.0) {
            completed_encode_cv_.wait(lk, [&]() {
                return stop_ || !completed_encode_ids_.empty();
            });
        } else {
            if (!completed_encode_cv_.wait_until(lk, deadline, [&]() {
                    return stop_ || !completed_encode_ids_.empty();
                })) {
                if (completed_encode_ids_.empty()) {
                    return false;
                }
            }
        }
    }
}

DecodeJobResult CompressedHostStore::wait_decode(uint64_t job_id) {
    std::shared_ptr<Job> job;
    {
        std::lock_guard<std::mutex> lk(jobs_mtx_);
        auto it = job_map_.find(job_id);
        if (it == job_map_.end()) {
            DecodeJobResult missing;
            missing.status = JobStatus::Failed;
            return missing;
        }
        job = it->second;
    }
    {
        std::unique_lock<std::mutex> dlk(job->done_mtx);
        job->done_cv.wait(dlk, [&]() { return job->done; });
    }
    DecodeJobResult res = job->dec_result;
    {
        std::lock_guard<std::mutex> lk(jobs_mtx_);
        job_map_.erase(job_id);
    }
    return res;
}

void CompressedHostStore::wait_idle() {
    std::unique_lock<std::mutex> lk(jobs_mtx_);
    idle_cv_.wait(lk, [&]() { return pending_or_running_jobs_ == 0; });
}

StoreRuntimeStats CompressedHostStore::stats() const {
    StoreRuntimeStats s;
    {
        std::lock_guard<std::mutex> lk(stats_mtx_);
        s = stats_;
    }
    s.arena = arena_.stats();
    s.effective_llc_bytes = effective_llc_bytes_;
    s.nt_store_policy = config_.nt_store_policy;
    return s;
}

}  // namespace runtime
}  // namespace act_codec

// ============================================================================
// C-ABI Wrapper
// ============================================================================

struct ActrStoreHandle {
    std::unique_ptr<act_codec::runtime::CompressedHostStore> store;
};

namespace {

ActrEncodeResult to_c_enc(const act_codec::runtime::EncodeJobResult& r) {
    ActrEncodeResult out{};
    out.status = static_cast<int>(r.status);
    out.slot_id = r.slot_id;
    out.raw_bytes = r.raw_bytes;
    out.stored_bytes = r.stored_bytes;
    out.num_exceptions = r.num_exceptions;
    out.nbits = r.nbits;
    out.base_exp = r.base_exp;
    out.codebook_version = r.codebook_version;
    out.raw_fallback = r.raw_fallback ? 1 : 0;
    out.encode_time_s = r.encode_time_s;
    out.queue_wait_s = r.queue_wait_s;
    return out;
}

ActrDecodeResult to_c_dec(const act_codec::runtime::DecodeJobResult& r) {
    ActrDecodeResult out{};
    out.status = static_cast<int>(r.status);
    out.decoded_elements = r.decoded_elements;
    out.decode_time_s = r.decode_time_s;
    out.queue_wait_s = r.queue_wait_s;
    return out;
}

}  // namespace

extern "C" {

ActrStoreHandle* actr_store_create(const ActrStoreConfig* cfg) {
    act_codec::runtime::HostStoreConfig hc;
    if (cfg != nullptr) {
        hc.num_workers = cfg->num_workers;
        if (cfg->arena_chunk_bytes > 0) {
            hc.arena_chunk_bytes = cfg->arena_chunk_bytes;
        }
        hc.selector = act_codec::runtime::parse_selector_int(cfg->selector);
        if (cfg->block_shift >= 3 && cfg->block_shift <= 20) {
            hc.block_shift = static_cast<uint8_t>(cfg->block_shift);
        }
        if (cfg->adjuster_update_interval > 0) {
            hc.adjuster_update_interval = cfg->adjuster_update_interval;
        }
        if (cfg->outlier_trigger_ratio > 0.0) {
            hc.outlier_trigger_ratio = cfg->outlier_trigger_ratio;
        }
        if (cfg->sample_stride > 0) {
            hc.sample_stride = cfg->sample_stride;
        }
        if (cfg->slice_bytes > 0) {
            hc.slice_bytes = cfg->slice_bytes;
        }
        hc.fallback_on_expansion = (cfg->fallback_on_expansion != 0);
        if (cfg->nt_store_policy == 0) {
            hc.nt_store_policy = act_codec::runtime::NtStorePolicy::Off;
        } else if (cfg->nt_store_policy == 1) {
            hc.nt_store_policy = act_codec::runtime::NtStorePolicy::On;
        } else {
            hc.nt_store_policy = act_codec::runtime::NtStorePolicy::Auto;
        }
        hc.nt_store_llc_bytes = cfg->nt_store_llc_bytes;
        hc.allow_raw_in_arena = (cfg->allow_raw_in_arena != 0);
    }
    auto* handle = new ActrStoreHandle();
    handle->store = std::make_unique<act_codec::runtime::CompressedHostStore>(hc);
    return handle;
}

void actr_store_destroy(ActrStoreHandle* store) {
    delete store;
}

ActrEncodeResult actr_encode_sync(
    ActrStoreHandle* store,
    uint64_t key_hash,
    const uint16_t* data,
    size_t n) {
    if (store == nullptr || !store->store) {
        ActrEncodeResult fail{};
        fail.status = 4;
        return fail;
    }
    return to_c_enc(store->store->encode_sync(key_hash, data, n));
}

ActrDecodeResult actr_decode_sync(
    ActrStoreHandle* store,
    uint64_t slot_id,
    uint16_t* dst,
    size_t dst_cap,
    int free_slot) {
    if (store == nullptr || !store->store) {
        ActrDecodeResult fail{};
        fail.status = 4;
        return fail;
    }
    return to_c_dec(store->store->decode_sync(slot_id, dst, dst_cap, free_slot != 0));
}

uint64_t actr_submit_encode(
    ActrStoreHandle* store,
    uint64_t key_hash,
    const uint16_t* data,
    size_t n,
    double score) {
    if (store == nullptr || !store->store) return 0;
    return store->store->submit_encode(key_hash, data, n, score);
}

uint64_t actr_submit_decode(
    ActrStoreHandle* store,
    uint64_t slot_id,
    uint16_t* dst,
    size_t dst_cap,
    int priority_tier,
    double deadline_ms,
    int free_slot_on_done) {
    if (store == nullptr || !store->store) return 0;
    const auto tier = (priority_tier <= 0)
        ? act_codec::runtime::JobPriorityTier::DemandDecode
        : act_codec::runtime::JobPriorityTier::PrefetchDecode;
    return store->store->submit_decode(
        slot_id, dst, dst_cap, tier, deadline_ms, free_slot_on_done != 0);
}

int actr_promote_job(ActrStoreHandle* store, uint64_t job_id, int new_tier, double deadline_ms) {
    if (store == nullptr || !store->store) return 0;
    const auto tier = (new_tier <= 0)
        ? act_codec::runtime::JobPriorityTier::DemandDecode
        : act_codec::runtime::JobPriorityTier::PrefetchDecode;
    return store->store->promote_job(job_id, tier, deadline_ms) ? 1 : 0;
}

int actr_cancel_job(ActrStoreHandle* store, uint64_t job_id) {
    if (store == nullptr || !store->store) return 0;
    return store->store->cancel_job(job_id) ? 1 : 0;
}

ActrEncodeResult actr_wait_encode(ActrStoreHandle* store, uint64_t job_id) {
    if (store == nullptr || !store->store) {
        ActrEncodeResult fail{};
        fail.status = 4;
        return fail;
    }
    return to_c_enc(store->store->wait_encode(job_id));
}

int actr_store_wait_next_encode(
    ActrStoreHandle* store,
    double timeout_s,
    uint64_t* out_job_id,
    ActrEncodeResult* out_result) {
    if (store == nullptr || !store->store) {
        return 0;
    }
    uint64_t jid = 0;
    act_codec::runtime::EncodeJobResult res;
    if (!store->store->wait_next_encode(&jid, &res, timeout_s)) {
        return 0;
    }
    if (out_job_id != nullptr) {
        *out_job_id = jid;
    }
    if (out_result != nullptr) {
        *out_result = to_c_enc(res);
    }
    return 1;
}

ActrDecodeResult actr_wait_decode(ActrStoreHandle* store, uint64_t job_id) {
    if (store == nullptr || !store->store) {
        ActrDecodeResult fail{};
        fail.status = 4;
        return fail;
    }
    return to_c_dec(store->store->wait_decode(job_id));
}

void actr_wait_idle(ActrStoreHandle* store) {
    if (store != nullptr && store->store) {
        store->store->wait_idle();
    }
}

int actr_free_slot(ActrStoreHandle* store, uint64_t slot_id) {
    if (store == nullptr || !store->store) return 0;
    return store->store->free_slot(slot_id) ? 1 : 0;
}

int actr_get_slot_bytes(ActrStoreHandle* store, uint64_t slot_id, const uint8_t** out_ptr, size_t* out_bytes) {
    if (store == nullptr || !store->store) return 0;
    return store->store->get_slot(slot_id, out_ptr, out_bytes) ? 1 : 0;
}

void actr_get_stats(ActrStoreHandle* store, ActrStoreStats* out_stats) {
    if (out_stats == nullptr) return;
    *out_stats = ActrStoreStats{};
    if (store == nullptr || !store->store) return;
    const auto s = store->store->stats();
    out_stats->arena_current_committed_bytes = s.arena.current_committed_bytes;
    out_stats->arena_peak_committed_bytes = s.arena.peak_committed_bytes;
    out_stats->arena_current_live_span_bytes = s.arena.current_live_span_bytes;
    out_stats->arena_peak_live_span_bytes = s.arena.peak_live_span_bytes;
    out_stats->arena_current_payload_bytes = s.arena.current_payload_bytes;
    out_stats->arena_peak_payload_bytes = s.arena.peak_payload_bytes;
    out_stats->arena_alloc_count = s.arena.alloc_count;
    out_stats->arena_free_count = s.arena.free_count;
    out_stats->arena_overflow_count = s.arena.overflow_count;
    out_stats->arena_overflow_bytes = s.arena.overflow_bytes;
    out_stats->encode_jobs = s.encode_jobs;
    out_stats->decode_jobs = s.decode_jobs;
    out_stats->raw_fallback_jobs = s.raw_fallback_jobs;
    out_stats->cancelled_jobs = s.cancelled_jobs;
    out_stats->failed_jobs = s.failed_jobs;
    out_stats->total_encode_time_s = s.total_encode_time_s;
    out_stats->total_decode_time_s = s.total_decode_time_s;
    out_stats->total_encode_queue_wait_s = s.total_encode_queue_wait_s;
    out_stats->total_decode_queue_wait_s = s.total_decode_queue_wait_s;
    out_stats->nt_store_encode_jobs = s.nt_store_encode_jobs;
    out_stats->nt_store_decode_jobs = s.nt_store_decode_jobs;
    out_stats->effective_llc_bytes = s.effective_llc_bytes;
    out_stats->nt_store_policy = static_cast<int>(s.nt_store_policy);
}

}  // extern "C"
