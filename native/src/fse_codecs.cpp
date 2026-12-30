#include "act_codec/fse_codec.hpp"

#include "detail/fp8_bitops.hpp"
#include "detail/fse_preprocess.hpp"
#include "detail/worker_pool.hpp"

#define FSE_STATIC_LINKING_ONLY
#include "fse.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace act_codec {
namespace fse_codec {

namespace {

#include "detail/parallel_threshold.hpp"

constexpr char kMagic[4] = {'F', 'S', 'E', '1'};
constexpr size_t kHeaderSize = 20;
constexpr uint32_t kBlockLiteralFlag = 0x80000000u;
constexpr uint32_t kBlockLenMask = 0x7FFFFFFFu;

struct AlignedU32Buffer {
    uint32_t* ptr = nullptr;
    size_t count = 0;

    AlignedU32Buffer() = default;
    explicit AlignedU32Buffer(size_t n) : count(n) {
        if (n > 0) {
            ptr = static_cast<uint32_t*>(
                ::operator new(n * sizeof(uint32_t), std::align_val_t{64}));
            std::memset(ptr, 0, n * sizeof(uint32_t));
        }
    }
    ~AlignedU32Buffer() { reset(); }
    AlignedU32Buffer(const AlignedU32Buffer&) = delete;
    AlignedU32Buffer& operator=(const AlignedU32Buffer&) = delete;
    AlignedU32Buffer(AlignedU32Buffer&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    AlignedU32Buffer& operator=(AlignedU32Buffer&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }
    void reset() noexcept {
        if (ptr != nullptr) {
            ::operator delete(ptr, std::align_val_t{64});
            ptr = nullptr;
            count = 0;
        }
    }
    FSE_CTable* as_ctable() noexcept { return reinterpret_cast<FSE_CTable*>(ptr); }
    const FSE_CTable* as_ctable() const noexcept { return reinterpret_cast<const FSE_CTable*>(ptr); }
    FSE_DTable* as_dtable() noexcept { return reinterpret_cast<FSE_DTable*>(ptr); }
    const FSE_DTable* as_dtable() const noexcept { return reinterpret_cast<const FSE_DTable*>(ptr); }
};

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

inline void write_u64_le(uint8_t* dst, uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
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

inline uint64_t read_u64_le(const uint8_t* src) {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8u);
    }
    return v;
}

inline bool is_valid_fp8_format(Format fmt) {
    return fmt == Format::E4M3FN || fmt == Format::E5M2;
}

inline bool is_valid_table_log_option(uint8_t tl) {
    return tl == 0 || (tl >= FSE_MIN_TABLELOG && tl <= FSE_MAX_TABLELOG);
}

inline uint16_t format_num_bins(Format fmt) {
    if (fmt == Format::BF16) return 256;
    if (fmt == Format::E4M3FN) return 16;
    return 32;
}

inline uint8_t format_default_table_log(Format fmt) {
    if (fmt == Format::BF16) return 10;
    return 9;  // E4M3FN = 9, E5M2 = 9
}

inline uint8_t format_payload_bits(Format fmt) {
    if (fmt == Format::BF16) return 8;
    if (fmt == Format::E4M3FN) return 4;
    return 3;
}

inline uint32_t normalize_bf16_block_size(uint32_t requested) {
    if (requested == 0) return kDefaultBlockSize;
    return std::min<uint32_t>(requested, kMaxBf16BlockSize);
}

inline uint32_t normalize_fp8_block_size(uint32_t requested) {
    if (requested == 0) return std::min(kDefaultBlockSize, kMaxFp8BlockSize);
    uint32_t bs = std::min(requested, kMaxFp8BlockSize);
    bs = ((bs + 7u) / 8u) * 8u;
    if (bs > kMaxFp8BlockSize) bs = kMaxFp8BlockSize;
    if (bs < 8u) bs = 8u;
    return bs;
}

inline uint32_t highbit32(uint32_t v) {
    uint32_t r = 0;
    while (v >>= 1u) ++r;
    return r;
}

inline uint8_t min_allowed_table_log(size_t total, uint32_t max_symbol) {
    const uint32_t min_src = (total > 0) ? (highbit32(static_cast<uint32_t>(total)) + 1u) : 5u;
    const uint32_t min_sym = (max_symbol == 0) ? 2u : (highbit32(max_symbol) + 2u);
    uint32_t m = std::min(min_src, min_sym);
    if (m < FSE_MIN_TABLELOG) m = FSE_MIN_TABLELOG;
    if (m > FSE_MAX_TABLELOG) m = FSE_MAX_TABLELOG;
    return static_cast<uint8_t>(m);
}

inline uint8_t choose_table_log(Format fmt, size_t total, uint32_t max_symbol,
                                uint8_t requested_table_log) {
    const uint8_t min_tl = min_allowed_table_log(total, max_symbol);
    if (requested_table_log != 0) {
        return std::max<uint8_t>(requested_table_log, min_tl);
    }
    const uint8_t cap = format_default_table_log(fmt);
    if (total <= 4) {
        return std::max<uint8_t>(min_tl, FSE_MIN_TABLELOG);
    }
    const unsigned opt = FSE_optimalTableLog(cap, total, max_symbol);
    return static_cast<uint8_t>(std::max<unsigned>(opt, min_tl));
}

inline uint64_t compute_table_id(Format fmt, uint8_t table_log, uint8_t max_symbol,
                                 const int16_t norm[256]) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint8_t b) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint8_t>(fmt));
    mix(table_log);
    mix(max_symbol);
    for (uint32_t s = 0; s <= max_symbol; ++s) {
        const uint16_t u = static_cast<uint16_t>(norm[s]);
        mix(static_cast<uint8_t>(u & 0xFFu));
        mix(static_cast<uint8_t>((u >> 8) & 0xFFu));
    }
    return h;
}

inline void write_header(uint8_t* dst, Format fmt, uint8_t flags, uint8_t single_exp,
                         uint32_t num_elements, uint32_t block_size, uint32_t num_blocks) {
    std::memcpy(dst, kMagic, 4);
    dst[4] = kWireVersion;
    dst[5] = static_cast<uint8_t>(fmt);
    dst[6] = flags;
    dst[7] = single_exp;
    write_u32_le(dst + 8, num_elements);
    write_u32_le(dst + 12, block_size);
    write_u32_le(dst + 16, num_blocks);
}

inline bool parse_header(const uint8_t* in, size_t in_size, Format expected_kind, Header& hdr) {
    if (!in || in_size < kHeaderSize) return false;
    if (std::memcmp(in, kMagic, 4) != 0) return false;
    if (in[4] != kWireVersion) return false;
    const uint8_t fmt_raw = in[5];
    if (fmt_raw > 2) return false;
    hdr.version = in[4];
    hdr.format = static_cast<Format>(fmt_raw);
    if (expected_kind == Format::BF16) {
        if (hdr.format != Format::BF16) return false;
    } else {
        if (!is_valid_fp8_format(hdr.format)) return false;
    }
    hdr.flags = in[6];
    if ((hdr.flags & ~0x07u) != 0) return false;
    // flags bit0 (raw), bit1 (single), bit2 (external) are mutually exclusive.
    if ((hdr.flags & static_cast<uint8_t>(hdr.flags - 1u)) != 0) return false;
    hdr.single_exp = in[7];
    hdr.num_elements = read_u32_le(in + 8);
    hdr.block_size = read_u32_le(in + 12);
    hdr.num_blocks = read_u32_le(in + 16);
    return true;
}

struct BuiltModel {
    bool valid = false;
    uint16_t num_symbols = 0;
    uint8_t max_symbol = 0;
    uint8_t single_exp = 0;
    uint8_t table_log = 0;
    int16_t norm[256] = {};
    AlignedU32Buffer ctable;
    AlignedU32Buffer dtable;
    std::vector<uint8_t> ncount_bytes;
    uint64_t table_id = 0;
};

BuiltModel build_model_from_hist(Format fmt, const uint32_t* hist, uint16_t num_bins,
                                 size_t total, uint8_t requested_table_log, bool build_dtable) {
    BuiltModel m;
    if (total == 0) return m;

    unsigned count[256] = {};
    uint16_t distinct = 0;
    uint8_t single = 0;
    uint8_t max_sym = 0;
    for (uint16_t s = 0; s < num_bins; ++s) {
        if (hist[s] > 0) {
            count[s] = hist[s];
            ++distinct;
            single = static_cast<uint8_t>(s);
            max_sym = static_cast<uint8_t>(s);
        }
    }
    if (distinct == 0) return m;
    m.num_symbols = distinct;
    m.max_symbol = max_sym;
    if (distinct == 1) {
        m.valid = true;
        m.single_exp = single;
        return m;
    }
    if (total <= 2) {
        // n==2 with 2 distinct symbols -> caller writes raw fallback directly.
        return m;
    }

    const uint8_t tl = choose_table_log(fmt, total, max_sym, requested_table_log);
    short norm_tmp[256] = {};
    const size_t nres = FSE_normalizeCount(norm_tmp, tl, count, total, max_sym);
    if (FSE_isError(nres) || nres == 0) return m;

    // Verify support preservation and exact sum == 2^tl.
    uint32_t sum = 0;
    for (uint32_t s = 0; s <= max_sym; ++s) {
        if (count[s] == 0) {
            if (norm_tmp[s] != 0) return m;
        } else {
            if (norm_tmp[s] == 0) return m;
            sum += (norm_tmp[s] < 0) ? 1u : static_cast<uint32_t>(norm_tmp[s]);
        }
        m.norm[s] = static_cast<int16_t>(norm_tmp[s]);
    }
    if (sum != (1u << tl)) return m;

    const size_t ct_u32 = FSE_CTABLE_SIZE_U32(tl, max_sym);
    m.ctable = AlignedU32Buffer(ct_u32);
    if (FSE_isError(FSE_buildCTable(m.ctable.as_ctable(), norm_tmp, max_sym, tl))) {
        m.ctable.reset();
        return m;
    }

    if (build_dtable) {
        const size_t dt_u32 = FSE_DTABLE_SIZE_U32(tl);
        m.dtable = AlignedU32Buffer(dt_u32);
        if (FSE_isError(FSE_buildDTable(m.dtable.as_dtable(), norm_tmp, max_sym, tl))) {
            m.ctable.reset();
            m.dtable.reset();
            return m;
        }
    }

    const size_t nb = FSE_NCountWriteBound(max_sym, tl);
    m.ncount_bytes.resize(nb);
    const size_t nw = FSE_writeNCount(m.ncount_bytes.data(), nb, norm_tmp, max_sym, tl);
    if (FSE_isError(nw) || nw == 0 || nw > std::numeric_limits<uint16_t>::max()) {
        m.ctable.reset();
        m.dtable.reset();
        m.ncount_bytes.clear();
        return m;
    }
    m.ncount_bytes.resize(nw);
    m.table_log = tl;
    m.table_id = compute_table_id(fmt, tl, max_sym, m.norm);
    m.valid = true;
    return m;
}

inline void write_bf16_raw_fallback(const uint16_t* data, size_t n, uint32_t block_size,
                                    std::vector<uint8_t>& out) {
    const size_t raw_bytes = n * sizeof(uint16_t);
    out.resize(kHeaderSize + raw_bytes);
    write_header(out.data(), Format::BF16, kFlagRawFallback, 0,
                 static_cast<uint32_t>(n), block_size, 0);
    if (raw_bytes > 0) std::memcpy(out.data() + kHeaderSize, data, raw_bytes);
}

inline void write_fp8_raw_fallback(const uint8_t* data, size_t n, Format fmt, uint32_t block_size,
                                   std::vector<uint8_t>& out) {
    out.resize(kHeaderSize + n);
    write_header(out.data(), fmt, kFlagRawFallback, 0,
                 static_cast<uint32_t>(n), block_size, 0);
    if (n > 0) std::memcpy(out.data() + kHeaderSize, data, n);
}

inline bool prior_covers_hist(const uint8_t uncovered[256], const uint32_t* hist, uint16_t num_bins) {
    for (uint16_t s = 0; s < num_bins; ++s) {
        if (hist[s] > 0 && uncovered[s] != 0) return false;
    }
    return true;
}

void compute_bf16_hist_parallel(const uint16_t* data, size_t n, uint32_t hist[256],
                                size_t requested_workers, detail::WorkerPool* pool,
                                std::unique_lock<std::mutex>* lease) {
    if (requested_workers <= 1 || n * sizeof(uint16_t) < kParallelMinInputBytes || !pool || !lease) {
        fse_detail::compute_bf16_exponent_histogram(data, n, hist);
        return;
    }
    const size_t workers = std::min(requested_workers, pool->max_workers());
    if (workers <= 1) {
        fse_detail::compute_bf16_exponent_histogram(data, n, hist);
        return;
    }
    std::vector<uint32_t> locals(workers * 256u, 0u);
    pool->run_unlocked(*lease, workers, [&](size_t tid, detail::WorkerScratch&) {
        const size_t s0 = (n * tid) / workers;
        const size_t s1 = (n * (tid + 1)) / workers;
        fse_detail::compute_bf16_exponent_histogram(data + s0, s1 - s0, locals.data() + tid * 256u);
    });
    std::memset(hist, 0, sizeof(uint32_t) * 256u);
    for (size_t t = 0; t < workers; ++t) {
        const uint32_t* lh = locals.data() + t * 256u;
        for (size_t s = 0; s < 256; ++s) hist[s] += lh[s];
    }
}

void compute_fp8_hist_parallel(const uint8_t* data, size_t n, bool is_e4m3, uint32_t hist[32],
                               size_t requested_workers, detail::WorkerPool* pool,
                               std::unique_lock<std::mutex>* lease) {
    if (requested_workers <= 1 || n < kParallelMinInputBytes || !pool || !lease) {
        fse_detail::compute_fp8_exponent_histogram(data, n, is_e4m3, hist);
        return;
    }
    const size_t workers = std::min(requested_workers, pool->max_workers());
    if (workers <= 1) {
        fse_detail::compute_fp8_exponent_histogram(data, n, is_e4m3, hist);
        return;
    }
    std::vector<uint32_t> locals(workers * 32u, 0u);
    pool->run_unlocked(*lease, workers, [&](size_t tid, detail::WorkerScratch&) {
        const size_t s0 = (n * tid) / workers;
        const size_t s1 = (n * (tid + 1)) / workers;
        fse_detail::compute_fp8_exponent_histogram(data + s0, s1 - s0, is_e4m3, locals.data() + tid * 32u);
    });
    std::memset(hist, 0, sizeof(uint32_t) * 32u);
    for (size_t t = 0; t < workers; ++t) {
        const uint32_t* lh = locals.data() + t * 32u;
        for (size_t s = 0; s < 32; ++s) hist[s] += lh[s];
    }
}

}  // namespace

struct PriorData {
    Format format = Format::BF16;
    uint16_t num_symbols = 0;
    uint8_t max_symbol = 0;
    uint8_t single_exp = 0;
    uint8_t table_log = 0;
    int16_t norm[256] = {};
    uint8_t uncovered[256] = {};
    fse_detail::Bf16RangeCheck bf16_rc = {};
    bool all_covered = false;
    AlignedU32Buffer ctable;
    AlignedU32Buffer dtable;
    std::vector<uint8_t> ncount_bytes;
    uint64_t table_id = 0;
};

namespace {

std::shared_ptr<const PriorData> make_prior_from_hist(Format fmt, const uint32_t* hist,
                                                      uint16_t num_bins, size_t n,
                                                      uint8_t table_log) {
    if (n == 0 || !is_valid_table_log_option(table_log)) return nullptr;
    BuiltModel m = build_model_from_hist(fmt, hist, num_bins, n, table_log, /*build_dtable=*/true);
    if (!m.valid) return nullptr;

    auto pd = std::make_shared<PriorData>();
    pd->format = fmt;
    pd->num_symbols = m.num_symbols;
    pd->max_symbol = m.max_symbol;
    pd->single_exp = m.single_exp;
    pd->table_log = m.table_log;
    std::memcpy(pd->norm, m.norm, sizeof(pd->norm));
    std::memset(pd->uncovered, 1, sizeof(pd->uncovered));
    if (m.num_symbols == 1) {
        pd->uncovered[m.single_exp] = 0;
        pd->all_covered = false;
    } else {
        uint16_t cov = 0;
        for (uint16_t s = 0; s < num_bins; ++s) {
            if (m.norm[s] != 0) {
                pd->uncovered[s] = 0;
                ++cov;
            }
        }
        pd->all_covered = (cov == num_bins);
    }
    if (fmt == Format::BF16) {
        pd->bf16_rc = fse_detail::analyze_bf16_covered_range(pd->uncovered);
    }
    pd->ctable = std::move(m.ctable);
    pd->dtable = std::move(m.dtable);
    pd->ncount_bytes = std::move(m.ncount_bytes);
    pd->table_id = m.table_id;
    return pd;
}

bool prior_covers_bf16_data(const uint16_t* data, size_t n, const PriorData& pd,
                            size_t requested_workers, detail::WorkerPool* pool,
                            std::unique_lock<std::mutex>* lease) {
    if (pd.num_symbols == 0) return false;
    if (pd.all_covered) return true;
    if (requested_workers <= 1 || n * sizeof(uint16_t) < kParallelMinInputBytes || !pool || !lease) {
        return fse_detail::prior_covers_bf16_slice(data, n, pd.uncovered, pd.bf16_rc);
    }
    const size_t workers = std::min(requested_workers, pool->max_workers());
    if (workers <= 1) {
        return fse_detail::prior_covers_bf16_slice(data, n, pd.uncovered, pd.bf16_rc);
    }
    std::atomic<bool> ok{true};
    pool->run_unlocked(*lease, workers, [&](size_t tid, detail::WorkerScratch&) {
        const size_t s0 = (n * tid) / workers;
        const size_t s1 = (n * (tid + 1)) / workers;
        if (!ok.load(std::memory_order_relaxed)) return;
        if (!fse_detail::prior_covers_bf16_slice(data + s0, s1 - s0, pd.uncovered, pd.bf16_rc)) {
            ok.store(false, std::memory_order_relaxed);
        }
    });
    return ok.load(std::memory_order_relaxed);
}

bool prior_covers_fp8_data(const uint8_t* data, size_t n, bool is_e4m3, const PriorData& pd,
                           size_t requested_workers, detail::WorkerPool* pool,
                           std::unique_lock<std::mutex>* lease) {
    if (pd.num_symbols == 0) return false;
    if (pd.all_covered) return true;
    if (requested_workers <= 1 || n < kParallelMinInputBytes || !pool || !lease) {
        return fse_detail::prior_covers_fp8_slice(data, n, is_e4m3, pd.uncovered);
    }
    const size_t workers = std::min(requested_workers, pool->max_workers());
    if (workers <= 1) {
        return fse_detail::prior_covers_fp8_slice(data, n, is_e4m3, pd.uncovered);
    }
    std::atomic<bool> ok{true};
    pool->run_unlocked(*lease, workers, [&](size_t tid, detail::WorkerScratch&) {
        const size_t s0 = (n * tid) / workers;
        const size_t s1 = (n * (tid + 1)) / workers;
        if (!ok.load(std::memory_order_relaxed)) return;
        if (!fse_detail::prior_covers_fp8_slice(data + s0, s1 - s0, is_e4m3, pd.uncovered)) {
            ok.store(false, std::memory_order_relaxed);
        }
    });
    return ok.load(std::memory_order_relaxed);
}

// Named encode_impl / decode_impl so profile_kunpeng_microarch.sh static disasm matches cleanly.
void bf16_encode_impl(const uint16_t* data, size_t n, std::vector<uint8_t>& out,
                      size_t requested_workers, const EncodeOptions& opts, const Prior* prior) {
    if (!is_valid_table_log_option(opts.table_log) ||
        n > std::numeric_limits<uint32_t>::max() ||
        (n > 0 && data == nullptr)) {
        out.clear();
        return;
    }
    const uint32_t block_size = normalize_bf16_block_size(opts.block_size);
    if (n == 0) {
        out.resize(kHeaderSize);
        write_header(out.data(), Format::BF16, 0, 0, 0, block_size, 0);
        return;
    }

    const bool use_pool = (requested_workers > 1 && n * sizeof(uint16_t) >= kParallelMinInputBytes);
    detail::WorkerPool* pool = use_pool ? &detail::get_worker_pool() : nullptr;
    std::unique_lock<std::mutex> lease;
    if (pool) lease = pool->acquire();
    const size_t eff_workers = pool ? std::min(requested_workers, pool->max_workers()) : 1u;

    bool use_prior = false;
    const PriorData* pd = (prior && prior->impl && prior->impl->format == Format::BF16 &&
                           prior->impl->num_symbols > 0)
                              ? prior->impl.get()
                              : nullptr;
    uint32_t hist[256] = {};
    bool have_hist = false;

    if (pd != nullptr) {
        if (prior_covers_bf16_data(data, n, *pd, eff_workers, pool, pool ? &lease : nullptr)) {
            use_prior = true;
        } else {
            compute_bf16_hist_parallel(data, n, hist, eff_workers, pool, pool ? &lease : nullptr);
            have_hist = true;
            if (prior_covers_hist(pd->uncovered, hist, 256)) {
                use_prior = true;
            }
        }
    }

    BuiltModel online_model;
    uint16_t num_symbols = 0;
    uint8_t single_exp = 0;
    const FSE_CTable* ctable = nullptr;
    const uint8_t* ncount_ptr = nullptr;
    size_t ncount_len = 0;
    uint64_t table_id = 0;
    bool use_external = false;

    if (use_prior) {
        num_symbols = pd->num_symbols;
        single_exp = pd->single_exp;
        if (num_symbols > 1) {
            ctable = pd->ctable.as_ctable();
            ncount_ptr = pd->ncount_bytes.data();
            ncount_len = pd->ncount_bytes.size();
            table_id = pd->table_id;
            use_external = opts.external_prior;
        }
    } else {
        if (!have_hist) {
            compute_bf16_hist_parallel(data, n, hist, eff_workers, pool, pool ? &lease : nullptr);
        }
        online_model = build_model_from_hist(Format::BF16, hist, 256, n, opts.table_log,
                                             /*build_dtable=*/false);
        if (!online_model.valid) {
            write_bf16_raw_fallback(data, n, block_size, out);
            return;
        }
        num_symbols = online_model.num_symbols;
        single_exp = online_model.single_exp;
        if (num_symbols > 1) {
            ctable = online_model.ctable.as_ctable();
            ncount_ptr = online_model.ncount_bytes.data();
            ncount_len = online_model.ncount_bytes.size();
        }
    }

    if (num_symbols == 1) {
        out.resize(kHeaderSize + n);
        write_header(out.data(), Format::BF16, kFlagSingleSymbol, single_exp,
                     static_cast<uint32_t>(n), block_size, 0);
        uint8_t* pay = out.data() + kHeaderSize;
        if (eff_workers <= 1) {
            fse_detail::extract_sign_mass_range(data, n, pay);
        } else {
            pool->run_unlocked(lease, eff_workers, [&](size_t tid, detail::WorkerScratch&) {
                const size_t s0 = (n * tid) / eff_workers;
                const size_t s1 = (n * (tid + 1)) / eff_workers;
                fse_detail::extract_sign_mass_range(data + s0, s1 - s0, pay + s0);
            });
        }
        return;
    }

    const uint32_t num_blocks = static_cast<uint32_t>((n + block_size - 1u) / block_size);
    const size_t desc_bytes = use_external ? 8u : (2u + ncount_len);
    const size_t payload_offset = kHeaderSize + desc_bytes;
    const size_t btable_offset = payload_offset + n;
    const size_t blocks_offset = btable_offset + static_cast<size_t>(num_blocks) * 4u;
    const size_t max_blk_bound = FSE_BLOCKBOUND(static_cast<size_t>(block_size));

    if (eff_workers <= 1 || num_blocks <= 1) {
        auto& scratch = detail::tls_worker_scratch();
        if (scratch.exp_buf.size() < block_size) scratch.exp_buf.resize(block_size);

        out.reserve(blocks_offset + static_cast<size_t>(num_blocks) * max_blk_bound);
        out.resize(blocks_offset);
        std::vector<uint32_t> entries(num_blocks, 0u);

        for (uint32_t b = 0; b < num_blocks; ++b) {
            const size_t start = static_cast<size_t>(b) * block_size;
            const size_t len = std::min<size_t>(block_size, n - start);
            fse_detail::split_bf16_range(data + start, len, out.data() + payload_offset + start,
                                         scratch.exp_buf.data());
            if (len <= 2) {
                const size_t cur = out.size();
                out.resize(cur + len);
                std::memcpy(out.data() + cur, scratch.exp_buf.data(), len);
                entries[b] = kBlockLiteralFlag | static_cast<uint32_t>(len);
            } else {
                const size_t cur = out.size();
                const size_t cap = FSE_BLOCKBOUND(len);
                out.resize(cur + cap);
                const size_t csz = FSE_compress_usingCTable(
                    out.data() + cur, cap, scratch.exp_buf.data(), len, ctable);
                if (FSE_isError(csz) || csz == 0 || csz > kBlockLenMask) {
                    write_bf16_raw_fallback(data, n, block_size, out);
                    return;
                }
                out.resize(cur + csz);
                entries[b] = static_cast<uint32_t>(csz);
            }
        }

        if (opts.fallback_on_expansion && out.size() >= kHeaderSize + n * sizeof(uint16_t)) {
            write_bf16_raw_fallback(data, n, block_size, out);
            return;
        }

        const uint8_t flags = use_external ? kFlagExternalPrior : 0u;
        write_header(out.data(), Format::BF16, flags, 0,
                     static_cast<uint32_t>(n), block_size, num_blocks);
        if (use_external) {
            write_u64_le(out.data() + kHeaderSize, table_id);
        } else {
            write_u16_le(out.data() + kHeaderSize, static_cast<uint16_t>(ncount_len));
            std::memcpy(out.data() + kHeaderSize + 2u, ncount_ptr, ncount_len);
        }
        for (uint32_t b = 0; b < num_blocks; ++b) {
            write_u32_le(out.data() + btable_offset + static_cast<size_t>(b) * 4u, entries[b]);
        }
        return;
    }

    // Parallel multi-block encode: each worker encodes a contiguous range of blocks
    // into its own scratch.block_buf, then copies into the exact deterministic layout.
    const size_t workers = std::min<size_t>(eff_workers, num_blocks);
    out.resize(blocks_offset);
    uint8_t* pay = out.data() + payload_offset;

    std::vector<uint32_t> entries(num_blocks, 0u);
    std::vector<size_t> worker_bytes(workers, 0u);
    std::vector<const uint8_t*> worker_ptrs(workers, nullptr);
    std::atomic<bool> failed{false};

    pool->run_unlocked(lease, workers, [&](size_t tid, detail::WorkerScratch& sc) {
        const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(num_blocks) * tid) / workers);
        const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(num_blocks) * (tid + 1)) / workers);
        if (sc.exp_buf.size() < block_size) sc.exp_buf.resize(block_size);
        const size_t max_w_bytes = static_cast<size_t>(b1 - b0) * max_blk_bound;
        if (sc.block_buf.size() < max_w_bytes) sc.block_buf.resize(max_w_bytes);

        size_t wpos = 0;
        for (uint32_t b = b0; b < b1; ++b) {
            if (failed.load(std::memory_order_relaxed)) return;
            const size_t start = static_cast<size_t>(b) * block_size;
            const size_t len = std::min<size_t>(block_size, n - start);
            fse_detail::split_bf16_range(data + start, len, pay + start, sc.exp_buf.data());
            if (len <= 2) {
                std::memcpy(sc.block_buf.data() + wpos, sc.exp_buf.data(), len);
                wpos += len;
                entries[b] = kBlockLiteralFlag | static_cast<uint32_t>(len);
            } else {
                const size_t cap = FSE_BLOCKBOUND(len);
                const size_t csz = FSE_compress_usingCTable(
                    sc.block_buf.data() + wpos, cap, sc.exp_buf.data(), len, ctable);
                if (FSE_isError(csz) || csz == 0 || csz > kBlockLenMask) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                wpos += csz;
                entries[b] = static_cast<uint32_t>(csz);
            }
        }
        worker_bytes[tid] = wpos;
        worker_ptrs[tid] = sc.block_buf.data();
    });

    if (failed.load(std::memory_order_relaxed)) {
        write_bf16_raw_fallback(data, n, block_size, out);
        return;
    }

    size_t total_blocks_bytes = 0;
    for (size_t t = 0; t < workers; ++t) total_blocks_bytes += worker_bytes[t];
    const size_t total_size = blocks_offset + total_blocks_bytes;

    if (opts.fallback_on_expansion && total_size >= kHeaderSize + n * sizeof(uint16_t)) {
        write_bf16_raw_fallback(data, n, block_size, out);
        return;
    }

    out.resize(total_size);
    const uint8_t flags = use_external ? kFlagExternalPrior : 0u;
    write_header(out.data(), Format::BF16, flags, 0,
                 static_cast<uint32_t>(n), block_size, num_blocks);
    if (use_external) {
        write_u64_le(out.data() + kHeaderSize, table_id);
    } else {
        write_u16_le(out.data() + kHeaderSize, static_cast<uint16_t>(ncount_len));
        std::memcpy(out.data() + kHeaderSize + 2u, ncount_ptr, ncount_len);
    }
    for (uint32_t b = 0; b < num_blocks; ++b) {
        write_u32_le(out.data() + btable_offset + static_cast<size_t>(b) * 4u, entries[b]);
    }
    size_t dst_off = blocks_offset;
    for (size_t t = 0; t < workers; ++t) {
        if (worker_bytes[t] > 0) {
            std::memcpy(out.data() + dst_off, worker_ptrs[t], worker_bytes[t]);
            dst_off += worker_bytes[t];
        }
    }
}

void fp8_encode_impl(const uint8_t* data, size_t n, Format fmt, std::vector<uint8_t>& out,
                     size_t requested_workers, const EncodeOptions& opts, const Prior* prior) {
    if (!is_valid_fp8_format(fmt) ||
        !is_valid_table_log_option(opts.table_log) ||
        n > std::numeric_limits<uint32_t>::max() ||
        (n > 0 && data == nullptr)) {
        out.clear();
        return;
    }
    const bool is_e4m3 = (fmt == Format::E4M3FN);
    const uint16_t num_bins = format_num_bins(fmt);
    const uint8_t payload_bits = format_payload_bits(fmt);
    const uint32_t block_size = normalize_fp8_block_size(opts.block_size);

    if (n == 0) {
        out.resize(kHeaderSize);
        write_header(out.data(), fmt, 0, 0, 0, block_size, 0);
        return;
    }

    const bool use_pool = (requested_workers > 1 && n >= kParallelMinInputBytes);
    detail::WorkerPool* pool = use_pool ? &detail::get_worker_pool() : nullptr;
    std::unique_lock<std::mutex> lease;
    if (pool) lease = pool->acquire();
    const size_t eff_workers = pool ? std::min(requested_workers, pool->max_workers()) : 1u;

    bool use_prior = false;
    const PriorData* pd = (prior && prior->impl && prior->impl->format == fmt &&
                           prior->impl->num_symbols > 0)
                              ? prior->impl.get()
                              : nullptr;
    uint32_t hist[32] = {};
    bool have_hist = false;

    if (pd != nullptr) {
        if (prior_covers_fp8_data(data, n, is_e4m3, *pd, eff_workers, pool, pool ? &lease : nullptr)) {
            use_prior = true;
        } else {
            compute_fp8_hist_parallel(data, n, is_e4m3, hist, eff_workers, pool, pool ? &lease : nullptr);
            have_hist = true;
            if (prior_covers_hist(pd->uncovered, hist, num_bins)) {
                use_prior = true;
            }
        }
    }

    BuiltModel online_model;
    uint16_t num_symbols = 0;
    uint8_t single_exp = 0;
    const FSE_CTable* ctable = nullptr;
    const uint8_t* ncount_ptr = nullptr;
    size_t ncount_len = 0;
    uint64_t table_id = 0;
    bool use_external = false;

    if (use_prior) {
        num_symbols = pd->num_symbols;
        single_exp = pd->single_exp;
        if (num_symbols > 1) {
            ctable = pd->ctable.as_ctable();
            ncount_ptr = pd->ncount_bytes.data();
            ncount_len = pd->ncount_bytes.size();
            table_id = pd->table_id;
            use_external = opts.external_prior;
        }
    } else {
        if (!have_hist) {
            compute_fp8_hist_parallel(data, n, is_e4m3, hist, eff_workers, pool, pool ? &lease : nullptr);
        }
        online_model = build_model_from_hist(fmt, hist, num_bins, n, opts.table_log,
                                             /*build_dtable=*/false);
        if (!online_model.valid) {
            write_fp8_raw_fallback(data, n, fmt, block_size, out);
            return;
        }
        num_symbols = online_model.num_symbols;
        single_exp = online_model.single_exp;
        if (num_symbols > 1) {
            ctable = online_model.ctable.as_ctable();
            ncount_ptr = online_model.ncount_bytes.data();
            ncount_len = online_model.ncount_bytes.size();
        }
    }

    const size_t pay_bytes = detail::fp8_payload_bytes(n, payload_bits);

    if (num_symbols == 1) {
        out.resize(kHeaderSize + pay_bytes);
        write_header(out.data(), fmt, kFlagSingleSymbol, single_exp,
                     static_cast<uint32_t>(n), block_size, 0);
        uint8_t* pay = out.data() + kHeaderSize;
        if (eff_workers <= 1) {
            if (is_e4m3) detail::extract_e4m3_payload_range(data, n, pay);
            else detail::extract_e5m2_payload_range(data, n, pay);
        } else {
            const size_t total_groups = (n + 7u) / 8u;
            pool->run_unlocked(lease, eff_workers, [&](size_t tid, detail::WorkerScratch&) {
                const size_t g0 = (total_groups * tid) / eff_workers;
                const size_t g1 = (total_groups * (tid + 1)) / eff_workers;
                const size_t s0 = std::min(g0 * 8u, n);
                const size_t s1 = std::min(g1 * 8u, n);
                if (s1 <= s0) return;
                const size_t p_off = (s0 / 8u) * payload_bits;
                if (is_e4m3) detail::extract_e4m3_payload_range(data + s0, s1 - s0, pay + p_off);
                else detail::extract_e5m2_payload_range(data + s0, s1 - s0, pay + p_off);
            });
        }
        return;
    }

    const uint32_t num_blocks = static_cast<uint32_t>((n + block_size - 1u) / block_size);
    const size_t desc_bytes = use_external ? 8u : (2u + ncount_len);
    const size_t payload_offset = kHeaderSize + desc_bytes;
    const size_t btable_offset = payload_offset + pay_bytes;
    const size_t blocks_offset = btable_offset + static_cast<size_t>(num_blocks) * 4u;
    const size_t max_blk_bound = FSE_BLOCKBOUND(static_cast<size_t>(block_size));

    if (eff_workers <= 1 || num_blocks <= 1) {
        auto& scratch = detail::tls_worker_scratch();
        if (scratch.exp_buf.size() < block_size) scratch.exp_buf.resize(block_size);

        out.reserve(blocks_offset + static_cast<size_t>(num_blocks) * max_blk_bound);
        out.resize(blocks_offset);
        std::vector<uint32_t> entries(num_blocks, 0u);

        for (uint32_t b = 0; b < num_blocks; ++b) {
            const size_t start = static_cast<size_t>(b) * block_size;
            const size_t len = std::min<size_t>(block_size, n - start);
            const size_t p_off = (start / 8u) * payload_bits;
            uint8_t* pay_dst = out.data() + payload_offset + p_off;
            if (is_e4m3) detail::split_e4m3_range(data + start, len, scratch.exp_buf.data(), pay_dst);
            else detail::split_e5m2_range(data + start, len, scratch.exp_buf.data(), pay_dst);

            if (len <= 2) {
                const size_t cur = out.size();
                out.resize(cur + len);
                std::memcpy(out.data() + cur, scratch.exp_buf.data(), len);
                entries[b] = kBlockLiteralFlag | static_cast<uint32_t>(len);
            } else {
                const size_t cur = out.size();
                const size_t cap = FSE_BLOCKBOUND(len);
                out.resize(cur + cap);
                const size_t csz = FSE_compress_usingCTable(
                    out.data() + cur, cap, scratch.exp_buf.data(), len, ctable);
                if (FSE_isError(csz) || csz == 0 || csz > kBlockLenMask) {
                    write_fp8_raw_fallback(data, n, fmt, block_size, out);
                    return;
                }
                out.resize(cur + csz);
                entries[b] = static_cast<uint32_t>(csz);
            }
        }

        if (opts.fallback_on_expansion && out.size() >= kHeaderSize + n) {
            write_fp8_raw_fallback(data, n, fmt, block_size, out);
            return;
        }

        const uint8_t flags = use_external ? kFlagExternalPrior : 0u;
        write_header(out.data(), fmt, flags, 0,
                     static_cast<uint32_t>(n), block_size, num_blocks);
        if (use_external) {
            write_u64_le(out.data() + kHeaderSize, table_id);
        } else {
            write_u16_le(out.data() + kHeaderSize, static_cast<uint16_t>(ncount_len));
            std::memcpy(out.data() + kHeaderSize + 2u, ncount_ptr, ncount_len);
        }
        for (uint32_t b = 0; b < num_blocks; ++b) {
            write_u32_le(out.data() + btable_offset + static_cast<size_t>(b) * 4u, entries[b]);
        }
        return;
    }

    const size_t workers = std::min<size_t>(eff_workers, num_blocks);
    out.resize(blocks_offset);
    uint8_t* pay = out.data() + payload_offset;

    std::vector<uint32_t> entries(num_blocks, 0u);
    std::vector<size_t> worker_bytes(workers, 0u);
    std::vector<const uint8_t*> worker_ptrs(workers, nullptr);
    std::atomic<bool> failed{false};

    pool->run_unlocked(lease, workers, [&](size_t tid, detail::WorkerScratch& sc) {
        const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(num_blocks) * tid) / workers);
        const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(num_blocks) * (tid + 1)) / workers);
        if (sc.exp_buf.size() < block_size) sc.exp_buf.resize(block_size);
        const size_t max_w_bytes = static_cast<size_t>(b1 - b0) * max_blk_bound;
        if (sc.block_buf.size() < max_w_bytes) sc.block_buf.resize(max_w_bytes);

        size_t wpos = 0;
        for (uint32_t b = b0; b < b1; ++b) {
            if (failed.load(std::memory_order_relaxed)) return;
            const size_t start = static_cast<size_t>(b) * block_size;
            const size_t len = std::min<size_t>(block_size, n - start);
            const size_t p_off = (start / 8u) * payload_bits;
            if (is_e4m3) detail::split_e4m3_range(data + start, len, sc.exp_buf.data(), pay + p_off);
            else detail::split_e5m2_range(data + start, len, sc.exp_buf.data(), pay + p_off);

            if (len <= 2) {
                std::memcpy(sc.block_buf.data() + wpos, sc.exp_buf.data(), len);
                wpos += len;
                entries[b] = kBlockLiteralFlag | static_cast<uint32_t>(len);
            } else {
                const size_t cap = FSE_BLOCKBOUND(len);
                const size_t csz = FSE_compress_usingCTable(
                    sc.block_buf.data() + wpos, cap, sc.exp_buf.data(), len, ctable);
                if (FSE_isError(csz) || csz == 0 || csz > kBlockLenMask) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                wpos += csz;
                entries[b] = static_cast<uint32_t>(csz);
            }
        }
        worker_bytes[tid] = wpos;
        worker_ptrs[tid] = sc.block_buf.data();
    });

    if (failed.load(std::memory_order_relaxed)) {
        write_fp8_raw_fallback(data, n, fmt, block_size, out);
        return;
    }

    size_t total_blocks_bytes = 0;
    for (size_t t = 0; t < workers; ++t) total_blocks_bytes += worker_bytes[t];
    const size_t total_size = blocks_offset + total_blocks_bytes;

    if (opts.fallback_on_expansion && total_size >= kHeaderSize + n) {
        write_fp8_raw_fallback(data, n, fmt, block_size, out);
        return;
    }

    out.resize(total_size);
    const uint8_t flags = use_external ? kFlagExternalPrior : 0u;
    write_header(out.data(), fmt, flags, 0,
                 static_cast<uint32_t>(n), block_size, num_blocks);
    if (use_external) {
        write_u64_le(out.data() + kHeaderSize, table_id);
    } else {
        write_u16_le(out.data() + kHeaderSize, static_cast<uint16_t>(ncount_len));
        std::memcpy(out.data() + kHeaderSize + 2u, ncount_ptr, ncount_len);
    }
    for (uint32_t b = 0; b < num_blocks; ++b) {
        write_u32_le(out.data() + btable_offset + static_cast<size_t>(b) * 4u, entries[b]);
    }
    size_t dst_off = blocks_offset;
    for (size_t t = 0; t < workers; ++t) {
        if (worker_bytes[t] > 0) {
            std::memcpy(out.data() + dst_off, worker_ptrs[t], worker_bytes[t]);
            dst_off += worker_bytes[t];
        }
    }
}

bool prepare_dtable(const uint8_t* in, size_t in_size, const Header& hdr, const Prior* prior,
                    size_t& desc_end, const FSE_DTable*& dtable_out, AlignedU32Buffer& local_dt) {
    const uint16_t num_bins = format_num_bins(hdr.format);
    const unsigned max_bin = static_cast<unsigned>(num_bins - 1u);

    if (hdr.external_prior()) {
        if (in_size < kHeaderSize + 8u) return false;
        const uint64_t tid = read_u64_le(in + kHeaderSize);
        if (!prior || !prior->impl || prior->impl->format != hdr.format ||
            prior->impl->num_symbols <= 1 || prior->impl->table_id != tid ||
            prior->impl->dtable.ptr == nullptr) {
            return false;
        }
        dtable_out = prior->impl->dtable.as_dtable();
        desc_end = kHeaderSize + 8u;
        return true;
    }

    if (in_size < kHeaderSize + 2u) return false;
    const uint16_t ncount_len = read_u16_le(in + kHeaderSize);
    if (ncount_len == 0 || in_size - (kHeaderSize + 2u) < ncount_len) return false;
    const uint8_t* ncount_ptr = in + kHeaderSize + 2u;
    desc_end = kHeaderSize + 2u + ncount_len;

    if (prior && prior->impl && prior->impl->format == hdr.format &&
        prior->impl->num_symbols > 1 && prior->impl->dtable.ptr != nullptr &&
        prior->impl->ncount_bytes.size() == ncount_len &&
        std::memcmp(prior->impl->ncount_bytes.data(), ncount_ptr, ncount_len) == 0) {
        dtable_out = prior->impl->dtable.as_dtable();
        return true;
    }

    short norm[256] = {};
    unsigned max_sv = max_bin;
    unsigned table_log = 0;
    // Upstream FSE_readNCount checks (ip < iend - 5) on long zero-runs and assumes
    // compressed payload follows the header. Copy the descriptor and append 8 zero
    // bytes: FSE_readNCount legally reads into this trailing zero padding, but never
    // past the padded buffer or into the input bytes following the descriptor.
    // The returned consumed length must still equal the exact ncount_len.
    uint8_t ncount_stack[FSE_NCOUNTBOUND + 8];
    std::vector<uint8_t> ncount_heap;
    uint8_t* ncount_buf = ncount_stack;
    if (ncount_len > FSE_NCOUNTBOUND) {
        ncount_heap.assign(ncount_len + 8u, 0u);
        ncount_buf = ncount_heap.data();
    } else {
        std::memset(ncount_stack + ncount_len, 0, 8u);
    }
    std::memcpy(ncount_buf, ncount_ptr, ncount_len);
    const size_t consumed = FSE_readNCount(norm, &max_sv, &table_log, ncount_buf, ncount_len + 8u);
    if (FSE_isError(consumed) || consumed != ncount_len) return false;
    if (table_log < FSE_MIN_TABLELOG || table_log > FSE_MAX_TABLELOG) return false;
    if (max_sv > max_bin) return false;

    uint32_t sum = 0;
    for (unsigned s = 0; s <= max_sv; ++s) {
        sum += (norm[s] < 0) ? 1u : static_cast<uint32_t>(norm[s]);
    }
    if (sum != (1u << table_log)) return false;

    local_dt = AlignedU32Buffer(FSE_DTABLE_SIZE_U32(table_log));
    if (FSE_isError(FSE_buildDTable(local_dt.as_dtable(), norm, max_sv, table_log))) {
        local_dt.reset();
        return false;
    }
    dtable_out = local_dt.as_dtable();
    return true;
}

bool bf16_decode_impl(const uint8_t* in, size_t in_size, std::vector<uint16_t>& out,
                      size_t requested_workers, Header* out_header, const Prior* prior) {
    Header hdr;
    if (!parse_header(in, in_size, Format::BF16, hdr)) return false;

    const size_t n = hdr.num_elements;
    if (n == 0) {
        if (hdr.flags != 0 || hdr.num_blocks != 0 || in_size != kHeaderSize) return false;
        out.clear();
        if (out_header) *out_header = hdr;
        return true;
    }

    if (hdr.raw_fallback()) {
        const size_t raw_bytes = n * sizeof(uint16_t);
        if (hdr.num_blocks != 0 || in_size != kHeaderSize + raw_bytes) return false;
        out.resize(n);
        std::memcpy(out.data(), in + kHeaderSize, raw_bytes);
        if (out_header) *out_header = hdr;
        return true;
    }

    if (hdr.single_symbol()) {
        if (hdr.num_blocks != 0 || in_size != kHeaderSize + n) return false;
        out.resize(n);
        const uint8_t* pay = in + kHeaderSize;
        if (requested_workers <= 1 || n * sizeof(uint16_t) < kParallelMinInputBytes) {
            fse_detail::merge_bf16_const_exp(pay, hdr.single_exp, n, out.data());
        } else {
            auto& pool = detail::get_worker_pool();
            auto lease = pool.acquire();
            const size_t workers = std::min(requested_workers, pool.max_workers());
            pool.run_unlocked(lease, workers, [&](size_t tid, detail::WorkerScratch&) {
                const size_t s0 = (n * tid) / workers;
                const size_t s1 = (n * (tid + 1)) / workers;
                fse_detail::merge_bf16_const_exp(pay + s0, hdr.single_exp, s1 - s0, out.data() + s0);
            });
        }
        if (out_header) *out_header = hdr;
        return true;
    }

    if (hdr.block_size == 0 || hdr.block_size > kMaxBf16BlockSize) return false;
    const uint64_t expected_blocks =
        (static_cast<uint64_t>(n) + hdr.block_size - 1u) / hdr.block_size;
    if (hdr.num_blocks != expected_blocks) return false;

    size_t desc_end = 0;
    const FSE_DTable* dtable = nullptr;
    AlignedU32Buffer local_dt;
    if (!prepare_dtable(in, in_size, hdr, prior, desc_end, dtable, local_dt)) return false;

    const size_t payload_offset = desc_end;
    if (in_size < payload_offset || in_size - payload_offset < n) return false;
    const size_t btable_offset = payload_offset + n;
    const uint64_t btable_bytes = static_cast<uint64_t>(hdr.num_blocks) * 4u;
    if (in_size - btable_offset < btable_bytes) return false;
    const size_t blocks_offset = btable_offset + static_cast<size_t>(btable_bytes);

    std::vector<uint32_t> entries(hdr.num_blocks);
    std::vector<size_t> blk_offsets(hdr.num_blocks);
    uint64_t cur_off = blocks_offset;
    for (uint32_t b = 0; b < hdr.num_blocks; ++b) {
        const uint32_t e = read_u32_le(in + btable_offset + static_cast<size_t>(b) * 4u);
        const bool is_lit = (e & kBlockLiteralFlag) != 0;
        const uint32_t blen = e & kBlockLenMask;
        const size_t start = static_cast<size_t>(b) * hdr.block_size;
        const size_t elems = std::min<size_t>(hdr.block_size, n - start);
        if (is_lit) {
            if (blen != elems || (blen != 1 && blen != 2)) return false;
        } else {
            if (blen == 0 || elems < 3) return false;
        }
        if (cur_off > in_size || in_size - cur_off < blen) return false;
        entries[b] = e;
        blk_offsets[b] = static_cast<size_t>(cur_off);
        cur_off += blen;
    }
    if (cur_off != in_size) return false;

    out.resize(n);
    const uint8_t* pay = in + payload_offset;

    auto decode_block = [&](uint32_t b, std::vector<uint8_t>& exp_buf) -> bool {
        const size_t start = static_cast<size_t>(b) * hdr.block_size;
        const size_t elems = std::min<size_t>(hdr.block_size, n - start);
        const uint32_t e = entries[b];
        const bool is_lit = (e & kBlockLiteralFlag) != 0;
        const uint32_t blen = e & kBlockLenMask;
        const uint8_t* bptr = in + blk_offsets[b];
        if (is_lit) {
            fse_detail::merge_bf16_range(pay + start, bptr, elems, out.data() + start);
            return true;
        }
        const size_t dec_n = FSE_decompress_usingDTable(exp_buf.data(), elems, bptr, blen, dtable);
        if (FSE_isError(dec_n) || dec_n != elems) return false;
        fse_detail::merge_bf16_range(pay + start, exp_buf.data(), elems, out.data() + start);
        return true;
    };

    if (requested_workers <= 1 || hdr.num_blocks <= 1 || n * sizeof(uint16_t) < kParallelMinInputBytes) {
        auto& sc = detail::tls_worker_scratch();
        if (sc.exp_buf.size() < hdr.block_size) sc.exp_buf.resize(hdr.block_size);
        for (uint32_t b = 0; b < hdr.num_blocks; ++b) {
            if (!decode_block(b, sc.exp_buf)) return false;
        }
    } else {
        auto& pool = detail::get_worker_pool();
        auto lease = pool.acquire();
        const size_t workers = std::min<size_t>(std::min(requested_workers, pool.max_workers()), hdr.num_blocks);
        std::atomic<bool> ok{true};
        pool.run_unlocked(lease, workers, [&](size_t tid, detail::WorkerScratch& sc) {
            if (sc.exp_buf.size() < hdr.block_size) sc.exp_buf.resize(hdr.block_size);
            const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(hdr.num_blocks) * tid) / workers);
            const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(hdr.num_blocks) * (tid + 1)) / workers);
            for (uint32_t b = b0; b < b1; ++b) {
                if (!ok.load(std::memory_order_relaxed)) return;
                if (!decode_block(b, sc.exp_buf)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        });
        if (!ok.load(std::memory_order_relaxed)) return false;
    }

    if (out_header) *out_header = hdr;
    return true;
}

bool fp8_decode_impl(const uint8_t* in, size_t in_size, std::vector<uint8_t>& out,
                     size_t requested_workers, Header* out_header, const Prior* prior) {
    Header hdr;
    if (!parse_header(in, in_size, Format::E4M3FN, hdr)) return false;

    const bool is_e4m3 = (hdr.format == Format::E4M3FN);
    const uint16_t num_bins = format_num_bins(hdr.format);
    const uint8_t payload_bits = format_payload_bits(hdr.format);
    const size_t n = hdr.num_elements;

    if (n == 0) {
        if (hdr.flags != 0 || hdr.num_blocks != 0 || in_size != kHeaderSize) return false;
        out.clear();
        if (out_header) *out_header = hdr;
        return true;
    }

    if (hdr.raw_fallback()) {
        if (hdr.num_blocks != 0 || in_size != kHeaderSize + n) return false;
        out.resize(n);
        std::memcpy(out.data(), in + kHeaderSize, n);
        if (out_header) *out_header = hdr;
        return true;
    }

    const size_t pay_bytes = detail::fp8_payload_bytes(n, payload_bits);

    if (hdr.single_symbol()) {
        if (hdr.num_blocks != 0 || hdr.single_exp >= num_bins || in_size != kHeaderSize + pay_bytes) {
            return false;
        }
        out.resize(n);
        const uint8_t* pay = in + kHeaderSize;
        if (requested_workers <= 1 || n < kParallelMinInputBytes) {
            if (is_e4m3) detail::join_e4m3_const_exp(hdr.single_exp, pay, n, out.data());
            else detail::join_e5m2_const_exp(hdr.single_exp, pay, n, out.data());
        } else {
            auto& pool = detail::get_worker_pool();
            auto lease = pool.acquire();
            const size_t workers = std::min(requested_workers, pool.max_workers());
            const size_t total_groups = (n + 7u) / 8u;
            pool.run_unlocked(lease, workers, [&](size_t tid, detail::WorkerScratch&) {
                const size_t g0 = (total_groups * tid) / workers;
                const size_t g1 = (total_groups * (tid + 1)) / workers;
                const size_t s0 = std::min(g0 * 8u, n);
                const size_t s1 = std::min(g1 * 8u, n);
                if (s1 <= s0) return;
                const size_t p_off = (s0 / 8u) * payload_bits;
                if (is_e4m3) detail::join_e4m3_const_exp(hdr.single_exp, pay + p_off, s1 - s0, out.data() + s0);
                else detail::join_e5m2_const_exp(hdr.single_exp, pay + p_off, s1 - s0, out.data() + s0);
            });
        }
        if (out_header) *out_header = hdr;
        return true;
    }

    if (hdr.block_size < 8u || hdr.block_size > kMaxFp8BlockSize || (hdr.block_size & 7u) != 0) {
        return false;
    }
    const uint64_t expected_blocks =
        (static_cast<uint64_t>(n) + hdr.block_size - 1u) / hdr.block_size;
    if (hdr.num_blocks != expected_blocks) return false;

    size_t desc_end = 0;
    const FSE_DTable* dtable = nullptr;
    AlignedU32Buffer local_dt;
    if (!prepare_dtable(in, in_size, hdr, prior, desc_end, dtable, local_dt)) return false;

    const size_t payload_offset = desc_end;
    if (in_size < payload_offset || in_size - payload_offset < pay_bytes) return false;
    const size_t btable_offset = payload_offset + pay_bytes;
    const uint64_t btable_bytes = static_cast<uint64_t>(hdr.num_blocks) * 4u;
    if (in_size - btable_offset < btable_bytes) return false;
    const size_t blocks_offset = btable_offset + static_cast<size_t>(btable_bytes);

    std::vector<uint32_t> entries(hdr.num_blocks);
    std::vector<size_t> blk_offsets(hdr.num_blocks);
    uint64_t cur_off = blocks_offset;
    for (uint32_t b = 0; b < hdr.num_blocks; ++b) {
        const uint32_t e = read_u32_le(in + btable_offset + static_cast<size_t>(b) * 4u);
        const bool is_lit = (e & kBlockLiteralFlag) != 0;
        const uint32_t blen = e & kBlockLenMask;
        const size_t start = static_cast<size_t>(b) * hdr.block_size;
        const size_t elems = std::min<size_t>(hdr.block_size, n - start);
        if (is_lit) {
            if (blen != elems || (blen != 1 && blen != 2)) return false;
        } else {
            if (blen == 0 || elems < 3) return false;
        }
        if (cur_off > in_size || in_size - cur_off < blen) return false;
        entries[b] = e;
        blk_offsets[b] = static_cast<size_t>(cur_off);
        cur_off += blen;
    }
    if (cur_off != in_size) return false;

    out.resize(n);
    const uint8_t* pay = in + payload_offset;

    auto decode_block = [&](uint32_t b, std::vector<uint8_t>& exp_buf) -> bool {
        const size_t start = static_cast<size_t>(b) * hdr.block_size;
        const size_t elems = std::min<size_t>(hdr.block_size, n - start);
        const size_t p_off = (start / 8u) * payload_bits;
        const uint32_t e = entries[b];
        const bool is_lit = (e & kBlockLiteralFlag) != 0;
        const uint32_t blen = e & kBlockLenMask;
        const uint8_t* bptr = in + blk_offsets[b];
        if (is_lit) {
            for (size_t j = 0; j < elems; ++j) {
                if (bptr[j] >= num_bins) return false;
            }
            if (is_e4m3) detail::join_e4m3_range(bptr, pay + p_off, elems, out.data() + start);
            else detail::join_e5m2_range(bptr, pay + p_off, elems, out.data() + start);
            return true;
        }
        const size_t dec_n = FSE_decompress_usingDTable(exp_buf.data(), elems, bptr, blen, dtable);
        if (FSE_isError(dec_n) || dec_n != elems) return false;
        if (is_e4m3) detail::join_e4m3_range(exp_buf.data(), pay + p_off, elems, out.data() + start);
        else detail::join_e5m2_range(exp_buf.data(), pay + p_off, elems, out.data() + start);
        return true;
    };

    if (requested_workers <= 1 || hdr.num_blocks <= 1 || n < kParallelMinInputBytes) {
        auto& sc = detail::tls_worker_scratch();
        if (sc.exp_buf.size() < hdr.block_size) sc.exp_buf.resize(hdr.block_size);
        for (uint32_t b = 0; b < hdr.num_blocks; ++b) {
            if (!decode_block(b, sc.exp_buf)) return false;
        }
    } else {
        auto& pool = detail::get_worker_pool();
        auto lease = pool.acquire();
        const size_t workers = std::min<size_t>(std::min(requested_workers, pool.max_workers()), hdr.num_blocks);
        std::atomic<bool> ok{true};
        pool.run_unlocked(lease, workers, [&](size_t tid, detail::WorkerScratch& sc) {
            if (sc.exp_buf.size() < hdr.block_size) sc.exp_buf.resize(hdr.block_size);
            const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(hdr.num_blocks) * tid) / workers);
            const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(hdr.num_blocks) * (tid + 1)) / workers);
            for (uint32_t b = b0; b < b1; ++b) {
                if (!ok.load(std::memory_order_relaxed)) return;
                if (!decode_block(b, sc.exp_buf)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        });
        if (!ok.load(std::memory_order_relaxed)) return false;
    }

    if (out_header) *out_header = hdr;
    return true;
}

}  // namespace

Prior fit_prior(const uint16_t* data, size_t n, uint8_t table_log) {
    Prior p;
    if (!data || n == 0 || !is_valid_table_log_option(table_log)) return p;
    uint32_t hist[256];
    fse_detail::compute_bf16_exponent_histogram(data, n, hist);
    p.impl = make_prior_from_hist(Format::BF16, hist, 256, n, table_log);
    return p;
}

Prior fit_prior(const uint8_t* data, size_t n, Format fmt, uint8_t table_log) {
    Prior p;
    if (!data || n == 0 || !is_valid_fp8_format(fmt) || !is_valid_table_log_option(table_log)) {
        return p;
    }
    uint32_t hist[32];
    fse_detail::compute_fp8_exponent_histogram(data, n, fmt == Format::E4M3FN, hist);
    p.impl = make_prior_from_hist(fmt, hist, format_num_bins(fmt), n, table_log);
    return p;
}

void encode(const uint16_t* data, size_t n, std::vector<uint8_t>& out,
            const EncodeOptions& opts, const Prior* prior) {
    bf16_encode_impl(data, n, out, 1u, opts, prior);
}

void encode(const uint8_t* data, size_t n, Format fmt, std::vector<uint8_t>& out,
            const EncodeOptions& opts, const Prior* prior) {
    fp8_encode_impl(data, n, fmt, out, 1u, opts, prior);
}

void encode_parallel(const uint16_t* data, size_t n, std::vector<uint8_t>& out,
                     size_t num_threads, const EncodeOptions& opts, const Prior* prior) {
    const size_t w = (num_threads == 0) ? detail::get_worker_pool().max_workers() : num_threads;
    bf16_encode_impl(data, n, out, w, opts, prior);
}

void encode_parallel(const uint8_t* data, size_t n, Format fmt, std::vector<uint8_t>& out,
                     size_t num_threads, const EncodeOptions& opts, const Prior* prior) {
    const size_t w = (num_threads == 0) ? detail::get_worker_pool().max_workers() : num_threads;
    fp8_encode_impl(data, n, fmt, out, w, opts, prior);
}

bool decode(const uint8_t* in, size_t in_size, std::vector<uint16_t>& out,
            Header* out_header, const Prior* prior) {
    return bf16_decode_impl(in, in_size, out, 1u, out_header, prior);
}

bool decode(const uint8_t* in, size_t in_size, std::vector<uint8_t>& out,
            Header* out_header, const Prior* prior) {
    return fp8_decode_impl(in, in_size, out, 1u, out_header, prior);
}

bool decode_parallel(const uint8_t* in, size_t in_size, std::vector<uint16_t>& out,
                     size_t num_threads, Header* out_header, const Prior* prior) {
    const size_t w = (num_threads == 0) ? detail::get_worker_pool().max_workers() : num_threads;
    return bf16_decode_impl(in, in_size, out, w, out_header, prior);
}

bool decode_parallel(const uint8_t* in, size_t in_size, std::vector<uint8_t>& out,
                     size_t num_threads, Header* out_header, const Prior* prior) {
    const size_t w = (num_threads == 0) ? detail::get_worker_pool().max_workers() : num_threads;
    return fp8_decode_impl(in, in_size, out, w, out_header, prior);
}

}  // namespace fse_codec
}  // namespace act_codec
