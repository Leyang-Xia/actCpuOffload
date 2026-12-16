#pragma once

#include "act_codec/adacode.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

namespace act_codec {
namespace runtime {

struct ArenaStats {
    size_t current_committed_bytes = 0;
    size_t peak_committed_bytes = 0;
    size_t current_live_span_bytes = 0;
    size_t peak_live_span_bytes = 0;
    size_t current_payload_bytes = 0;
    size_t peak_payload_bytes = 0;
    size_t internal_waste_bytes = 0;
    double external_fragmentation_ratio = 0.0;
    uint64_t alloc_count = 0;
    uint64_t free_count = 0;
    uint64_t overflow_count = 0;
    uint64_t overflow_bytes = 0;
};

// Thread-safe physical memory pool backed by 64B-aligned chunks with O(log N)
// best-fit allocation, neighbor coalescing, and tail-shrinking.
// Offsets payload pointers by +12 bytes from 64B-aligned span bases so that
// ADAC v1 sign_mass (payload + 20) sits on a 32-byte AVX2 NT-store boundary.
class SharedArenaPool {
   public:
    static constexpr size_t kAlignment = 64;
    static constexpr size_t kPayloadBias = 12;  // 12 + kAdacHeaderSize(20) == 32

    explicit SharedArenaPool(size_t chunk_bytes = 16u * 1024u * 1024u);
    ~SharedArenaPool();

    SharedArenaPool(const SharedArenaPool&) = delete;
    SharedArenaPool& operator=(const SharedArenaPool&) = delete;

    // Allocate a slot capable of holding at least payload_cap bytes.
    // Returns slot_id (> 0) and writes out_ptr / out_cap. Returns 0 on failure.
    uint64_t allocate(size_t payload_cap, uint8_t** out_ptr, size_t* out_cap = nullptr);

    // Shrink an existing slot down to actual_payload_bytes, returning unused tail.
    void shrink_tail(uint64_t slot_id, size_t actual_payload_bytes);

    // Look up a live slot pointer and payload size. Returns false if invalid.
    bool get(uint64_t slot_id, const uint8_t** out_ptr, size_t* out_payload_bytes) const;

    // Free a slot and coalesce adjacent free spans.
    bool free(uint64_t slot_id);

    // Lock-free estimate of currently live span bytes across all chunks.
    size_t current_live_span_bytes() const {
        return current_live_span_atomic_.load(std::memory_order_relaxed);
    }

    // Record a prediction overflow event for telemetry.
    void record_overflow(size_t extra_bytes);

    ArenaStats stats() const;

   private:
    struct Chunk {
        uint8_t* base = nullptr;
        size_t size = 0;
    };

    struct Slot {
        uint32_t chunk_idx = 0;
        size_t span_off = 0;
        size_t span_size = 0;
        size_t payload_bytes = 0;
    };

    static size_t align_up(size_t v, size_t a) {
        return ((v + a - 1) / a) * a;
    }

    static uint64_t pack_loc(uint32_t chunk_idx, size_t off) {
        return (static_cast<uint64_t>(chunk_idx) << 40) | (static_cast<uint64_t>(off) & ((uint64_t{1} << 40) - 1));
    }

    uint32_t add_chunk_locked(size_t min_span_size);
    size_t evict_empty_chunks_locked(size_t target_bytes);
    void insert_free_span_locked(uint32_t chunk_idx, size_t off, size_t len);
    void erase_free_span_locked(uint32_t chunk_idx, size_t off, size_t len);
    void coalesce_and_insert_locked(uint32_t chunk_idx, size_t off, size_t len);

    const size_t chunk_bytes_;
    mutable std::mutex mtx_;
    std::vector<Chunk> chunks_;
    std::vector<std::map<size_t, size_t>> free_by_off_;
    std::set<std::pair<size_t, uint64_t>> free_by_size_;
    std::unordered_map<uint64_t, Slot> slots_;
    uint64_t next_slot_id_ = 1;

    size_t current_committed_bytes_ = 0;
    size_t peak_committed_bytes_ = 0;
    size_t current_live_span_bytes_ = 0;
    std::atomic<size_t> current_live_span_atomic_{0};
    size_t peak_live_span_bytes_ = 0;
    size_t current_payload_bytes_ = 0;
    size_t peak_payload_bytes_ = 0;
    uint64_t alloc_count_ = 0;
    uint64_t free_count_ = 0;
    uint64_t overflow_count_ = 0;
    uint64_t overflow_bytes_ = 0;
};

// Shape-invariant rolling empirical Q_q predictor of exception ratio (exc / n).
class ExcRatioQuantilePredictor {
   public:
    explicit ExcRatioQuantilePredictor(
        size_t window_size = 16,
        double quantile = 0.99,
        double safety_margin = 0.03);

    size_t predict_bytes(uint64_t key_hash, size_t n, uint8_t nbits, uint8_t block_shift) const;
    void seed_if_empty(uint64_t key_hash, double exc_ratio);
    void observe(uint64_t key_hash, double exc_ratio);

   private:
    struct History {
        std::vector<double> ring;
        size_t count = 0;
        size_t head = 0;
        double cold_seed = -1.0;
    };

    const size_t window_size_;
    const double quantile_;
    const double safety_margin_;
    mutable std::mutex mtx_;
    std::unordered_map<uint64_t, History> table_;
};

// Thread-safe per-(stage, layer, group, op_role) codebook adjuster using sampled histograms.
class NativeAdjusterTable {
   public:
    explicit NativeAdjusterTable(
        Selector selector = Selector::ContiguousOpt,
        uint8_t block_shift = 10,
        uint32_t update_interval = 8,
        double outlier_trigger_ratio = 0.15,
        size_t sample_stride = 32);

    Prior get_or_fit(
        uint64_t key_hash,
        const uint16_t* data,
        size_t n,
        double* out_sampled_exc_ratio = nullptr);

    void maybe_recalibrate(
        uint64_t key_hash,
        const uint16_t* data,
        size_t n,
        double observed_exc_ratio,
        bool raw_fallback);

    Selector selector() const { return selector_; }
    uint8_t block_shift() const { return block_shift_; }

   private:
    struct Entry {
        Prior prior;
        uint64_t step_count = 0;
        uint64_t proposals = 0;
        uint64_t effective_updates = 0;
        double sampled_exc_ratio = -1.0;
    };

    const Selector selector_;
    const uint8_t block_shift_;
    const uint32_t update_interval_;
    const double outlier_trigger_ratio_;
    const size_t sample_stride_;
    mutable std::mutex mtx_;
    std::unordered_map<uint64_t, Entry> entries_;
};

enum class NtStorePolicy : int {
    Off = 0,
    On = 1,
    Auto = 2,
};

// Detect host Last-Level Cache (LLC) capacity in bytes (fallback 64 MiB).
size_t detect_host_llc_bytes();

// Decide whether to emit non-temporal streaming stores for a transfer.
bool resolve_nt_store_decision(
    NtStorePolicy policy,
    size_t tensor_raw_bytes,
    size_t live_working_set_bytes,
    size_t llc_bytes,
    size_t effective_workers);

struct HostStoreConfig {
    size_t num_workers = 0;  // 0 -> auto (clamped <= 8)
    size_t arena_chunk_bytes = 16u * 1024u * 1024u;
    Selector selector = Selector::ContiguousOpt;
    uint8_t block_shift = 10;
    uint32_t adjuster_update_interval = 8;
    double outlier_trigger_ratio = 0.15;
    size_t sample_stride = 32;
    size_t slice_bytes = size_t{2} * 1024u * 1024u;  // 2 MiB slice granularity
    bool fallback_on_expansion = true;
    NtStorePolicy nt_store_policy = NtStorePolicy::Auto;
    size_t nt_store_llc_bytes = 0;  // 0 = auto-detect host LLC (fallback 64 MiB)
    bool allow_raw_in_arena = true;
};

enum class JobPriorityTier : int {
    DemandDecode = 0,
    PrefetchDecode = 1,
    Encode = 2,
};

enum class JobStatus : int {
    Queued = 0,
    Running = 1,
    Completed = 2,
    Cancelled = 3,
    Failed = 4,
};

struct EncodeJobResult {
    JobStatus status = JobStatus::Completed;
    uint64_t slot_id = 0;
    size_t raw_bytes = 0;
    size_t stored_bytes = 0;
    uint32_t num_exceptions = 0;
    uint8_t nbits = 0;
    uint8_t base_exp = 0;
    uint8_t codebook_version = 1;
    bool raw_fallback = false;
    double encode_time_s = 0.0;
    double queue_wait_s = 0.0;
};

struct DecodeJobResult {
    JobStatus status = JobStatus::Completed;
    size_t decoded_elements = 0;
    double decode_time_s = 0.0;
    double queue_wait_s = 0.0;
};

struct StoreRuntimeStats {
    ArenaStats arena;
    uint64_t encode_jobs = 0;
    uint64_t decode_jobs = 0;
    uint64_t raw_fallback_jobs = 0;
    uint64_t cancelled_jobs = 0;
    uint64_t failed_jobs = 0;
    double total_encode_time_s = 0.0;
    double total_decode_time_s = 0.0;
    double total_encode_queue_wait_s = 0.0;
    double total_decode_queue_wait_s = 0.0;
    uint64_t nt_store_encode_jobs = 0;
    uint64_t nt_store_decode_jobs = 0;
    size_t effective_llc_bytes = 0;
    NtStorePolicy nt_store_policy = NtStorePolicy::Auto;
};

// Unified block-range preemptive C++ host store combining SharedArenaPool,
// NativeAdjusterTable, ExcRatioQuantilePredictor, and priority slice scheduling.
class CompressedHostStore {
   public:
    explicit CompressedHostStore(const HostStoreConfig& config = HostStoreConfig{});
    ~CompressedHostStore();

    CompressedHostStore(const CompressedHostStore&) = delete;
    CompressedHostStore& operator=(const CompressedHostStore&) = delete;

    // Synchronous encode/decode (zero Python/vector overhead, stores in arena or decodes out).
    EncodeJobResult encode_sync(uint64_t key_hash, const uint16_t* data, size_t n);
    DecodeJobResult decode_sync(uint64_t slot_id, uint16_t* dst, size_t dst_cap, bool free_slot = true);

    // Asynchronous block-range jobs scheduled by (priority_tier, sub_key, seq).
    uint64_t submit_encode(
        uint64_t key_hash,
        const uint16_t* data,
        size_t n,
        double score = 0.0);

    uint64_t submit_decode(
        uint64_t slot_id,
        uint16_t* dst,
        size_t dst_cap,
        JobPriorityTier tier = JobPriorityTier::PrefetchDecode,
        double deadline_ms = 0.0,
        bool free_slot_on_done = true);

    bool promote_job(uint64_t job_id, JobPriorityTier new_tier = JobPriorityTier::DemandDecode, double deadline_ms = 0.0);
    bool cancel_job(uint64_t job_id);

    EncodeJobResult wait_encode(uint64_t job_id);
    bool wait_next_encode(uint64_t* out_job_id, EncodeJobResult* out_result, double timeout_s = 0.01);
    DecodeJobResult wait_decode(uint64_t job_id);
    void wait_idle();

    bool free_slot(uint64_t slot_id) { return arena_.free(slot_id); }
    bool get_slot(uint64_t slot_id, const uint8_t** out_ptr, size_t* out_bytes) const {
        return arena_.get(slot_id, out_ptr, out_bytes);
    }
    bool should_use_nt_stores(size_t tensor_raw_bytes) const;
    size_t effective_llc_bytes() const { return effective_llc_bytes_; }
    StoreRuntimeStats stats() const;
    size_t num_workers() const { return threads_.size(); }

   private:
    struct SliceScratch {
        std::unique_ptr<uint8_t[]> data;
        size_t cap = 0;
    };

    struct Job {
        uint64_t id = 0;
        bool is_encode = true;
        int priority_tier = 2;
        double sub_key = 0.0;  // deadline_ms (decode) or -score (encode)
        uint64_t seq = 0;
        uint64_t key_hash = 0;
        const uint16_t* src_data = nullptr;
        uint16_t* dst_data = nullptr;
        size_t num_elements = 0;
        size_t dst_cap = 0;
        uint64_t slot_id = 0;
        bool free_slot_on_done = true;

        std::atomic<JobStatus> status{JobStatus::Queued};
        std::atomic<bool> cancel_requested{false};
        std::atomic<bool> aborted{false};
        std::once_flag init_flag;

        size_t block_size = 1024;
        size_t num_blocks = 0;
        size_t slice_blocks = 1024;
        size_t total_slices = 0;
        std::atomic<size_t> next_slice{0};
        std::atomic<size_t> finished_slices{0};

        // Encode shared state
        Prior active_prior;
        bool direct_raw = false;
        bool use_nt = false;
        size_t fixed_size = 0;
        size_t pred_bytes = 0;
        size_t max_allowed_exc = 0;
        uint8_t* arena_out_ptr = nullptr;
        uint8_t code_lut[16] = {0};
        Header dec_header;
        const uint8_t* dec_sign_mass = nullptr;
        const uint8_t* dec_exp_data = nullptr;
        const uint8_t* dec_block_base = nullptr;
        const uint8_t* dec_invalid_exp = nullptr;

        std::vector<uint32_t> local_block_exc;
        std::vector<SliceScratch> slice_exc_bufs;
        std::vector<uint32_t> slice_exc_counts;
        std::atomic<size_t> global_exc{0};

        uint64_t enqueue_ns = 0;
        uint64_t start_ns = 0;
        std::atomic<bool> start_recorded{false};
        std::atomic<bool> init_ok{true};

        EncodeJobResult enc_result;
        DecodeJobResult dec_result;
        std::mutex done_mtx;
        std::condition_variable done_cv;
        bool done = false;
    };

    void worker_loop();
    std::shared_ptr<Job> pick_next_job_locked();
    void execute_slice(const std::shared_ptr<Job>& job, size_t slice_idx);
    void init_encode_job(const std::shared_ptr<Job>& job);
    void finalize_encode_job(const std::shared_ptr<Job>& job);
    void init_decode_job(const std::shared_ptr<Job>& job);
    void finalize_decode_job(const std::shared_ptr<Job>& job);
    void mark_job_done(const std::shared_ptr<Job>& job);
    SliceScratch acquire_slice_scratch(size_t min_bytes);
    void release_slice_scratch(std::vector<SliceScratch>& bufs);

    static constexpr size_t kMaxCachedScratchBufs = 64;

    const HostStoreConfig config_;
    size_t effective_llc_bytes_ = 0;
    SharedArenaPool arena_;
    ExcRatioQuantilePredictor predictor_;
    NativeAdjusterTable adjuster_;

    mutable std::mutex jobs_mtx_;
    std::condition_variable jobs_cv_;
    std::condition_variable idle_cv_;
    std::condition_variable completed_encode_cv_;
    std::vector<std::shared_ptr<Job>> active_jobs_;
    std::unordered_map<uint64_t, std::shared_ptr<Job>> job_map_;
    std::deque<uint64_t> completed_encode_ids_;
    uint64_t next_job_id_ = 1;
    uint64_t next_seq_ = 1;
    size_t pending_or_running_jobs_ = 0;
    bool stop_ = false;
    std::vector<std::thread> threads_;

    std::mutex scratch_mtx_;
    std::vector<SliceScratch> scratch_free_;

    mutable std::mutex stats_mtx_;
    StoreRuntimeStats stats_;
};

}  // namespace runtime
}  // namespace act_codec

extern "C" {

struct ActrStoreConfig {
    size_t num_workers;
    size_t arena_chunk_bytes;
    int selector;
    int block_shift;
    uint32_t adjuster_update_interval;
    double outlier_trigger_ratio;
    size_t sample_stride;
    size_t slice_bytes;
    int fallback_on_expansion;
    int nt_store_policy;  // 0=Off, 1=On, 2=Auto
    size_t nt_store_llc_bytes;
    int allow_raw_in_arena;
};

struct ActrEncodeResult {
    int status;  // 0=Queued,1=Running,2=Completed,3=Cancelled,4=Failed
    uint64_t slot_id;
    size_t raw_bytes;
    size_t stored_bytes;
    uint32_t num_exceptions;
    uint8_t nbits;
    uint8_t base_exp;
    uint8_t codebook_version;
    uint8_t raw_fallback;
    double encode_time_s;
    double queue_wait_s;
};

struct ActrDecodeResult {
    int status;
    size_t decoded_elements;
    double decode_time_s;
    double queue_wait_s;
};

struct ActrStoreStats {
    size_t arena_current_committed_bytes;
    size_t arena_peak_committed_bytes;
    size_t arena_current_live_span_bytes;
    size_t arena_peak_live_span_bytes;
    size_t arena_current_payload_bytes;
    size_t arena_peak_payload_bytes;
    uint64_t arena_alloc_count;
    uint64_t arena_free_count;
    uint64_t arena_overflow_count;
    uint64_t arena_overflow_bytes;
    uint64_t encode_jobs;
    uint64_t decode_jobs;
    uint64_t raw_fallback_jobs;
    uint64_t cancelled_jobs;
    uint64_t failed_jobs;
    double total_encode_time_s;
    double total_decode_time_s;
    double total_encode_queue_wait_s;
    double total_decode_queue_wait_s;
    uint64_t nt_store_encode_jobs;
    uint64_t nt_store_decode_jobs;
    size_t effective_llc_bytes;
    int nt_store_policy;
};

typedef struct ActrStoreHandle ActrStoreHandle;

ActrStoreHandle* actr_store_create(const ActrStoreConfig* cfg);
void actr_store_destroy(ActrStoreHandle* store);

ActrEncodeResult actr_encode_sync(
    ActrStoreHandle* store,
    uint64_t key_hash,
    const uint16_t* data,
    size_t n);

ActrDecodeResult actr_decode_sync(
    ActrStoreHandle* store,
    uint64_t slot_id,
    uint16_t* dst,
    size_t dst_cap,
    int free_slot);

uint64_t actr_submit_encode(
    ActrStoreHandle* store,
    uint64_t key_hash,
    const uint16_t* data,
    size_t n,
    double score);

uint64_t actr_submit_decode(
    ActrStoreHandle* store,
    uint64_t slot_id,
    uint16_t* dst,
    size_t dst_cap,
    int priority_tier,
    double deadline_ms,
    int free_slot_on_done);

int actr_promote_job(ActrStoreHandle* store, uint64_t job_id, int new_tier, double deadline_ms);
int actr_cancel_job(ActrStoreHandle* store, uint64_t job_id);
ActrEncodeResult actr_wait_encode(ActrStoreHandle* store, uint64_t job_id);
int actr_store_wait_next_encode(
    ActrStoreHandle* store,
    double timeout_s,
    uint64_t* out_job_id,
    ActrEncodeResult* out_result);
ActrDecodeResult actr_wait_decode(ActrStoreHandle* store, uint64_t job_id);
void actr_wait_idle(ActrStoreHandle* store);
int actr_free_slot(ActrStoreHandle* store, uint64_t slot_id);
int actr_get_slot_bytes(ActrStoreHandle* store, uint64_t slot_id, const uint8_t** out_ptr, size_t* out_bytes);
void actr_get_stats(ActrStoreHandle* store, ActrStoreStats* out_stats);

}  // extern "C"
