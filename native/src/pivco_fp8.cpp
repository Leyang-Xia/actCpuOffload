#include "act_codec/pivco_fp8.hpp"

#include "detail/fp8_bitops.hpp"
#include "detail/worker_pool.hpp"
#include "pivco_huffman.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if !defined(ACT_CODEC_FORCE_SCALAR) && defined(__aarch64__)
#include <arm_neon.h>
#define ACT_CODEC_PIVCO_FP8_USE_NEON 1
#else
#define ACT_CODEC_PIVCO_FP8_USE_NEON 0
#endif

extern "C" {
const char* pivco_prims_name(void);
int pivco_prims_select(const char* name);
}

namespace act_codec {
namespace pivco_fp8 {
namespace {

// Small-tensor parallel cutoff, in input bytes. Below 64 KiB the WorkerPool wake/join
// cost (~10-20 us on Apple M5, ~15-25 us per-slot notify_one on Kunpeng-920) exceeds the
// work saved by 4 threads: on M5 the forced-4T paths only overtake 1T at ~128-256 KiB, and
// 8-32 KiB runs several times (decode: >10x) slower than 1T. Kunpeng-920 single-core
// throughput is ~1/4-1/6 of M5, so its crossover in bytes is ~3-5x smaller; 64 KiB keeps
// 64-128 KiB eligible for 4T there while sending < 64 KiB (8/16/32 KiB) to the serial path.
// FP8: n is in elements = bytes.
constexpr size_t kParallelMinInputBytes = 64u * 1024u;

constexpr char kMagic[4] = {'P', 'F', '8', '1'};
constexpr size_t kHeaderSize = 20;

struct FormatSpec {
    uint8_t num_bins;
    uint8_t payload_bits;
};

inline FormatSpec get_spec(Format fmt) {
    if (fmt == Format::E4M3FN) return {16, 4};
    return {32, 3};
}

inline void write_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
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

inline uint32_t normalize_block_size(uint32_t requested) {
    const uint32_t pivco_cap = static_cast<uint32_t>(PIVCO_BLOCK_SIZE);
    const uint32_t hard_cap = (std::min(kMaxBlockSize, pivco_cap) / 8u) * 8u;
    if (requested == 0) return std::min(kDefaultBlockSize, hard_cap);
    uint32_t bs = std::min(requested, hard_cap);
    bs = ((bs + 7u) / 8u) * 8u;
    if (bs > hard_cap) bs = hard_cap;
    if (bs < 8u) bs = 8u;
    return bs;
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

pivco_encoder_t* tls_encoder() {
    thread_local std::unique_ptr<pivco_encoder_t, EncoderDeleter> enc(pivco_encoder_create());
    return enc.get();
}
pivco_decoder_t* tls_decoder() {
    thread_local std::unique_ptr<pivco_decoder_t, DecoderDeleter> dec(pivco_decoder_create());
    return dec.get();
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

inline void write_raw_fallback(const uint8_t* data, size_t n, Format fmt, uint32_t block_size,
                               std::vector<uint8_t>& out) {
    out.resize(kHeaderSize + n);
    write_header(out.data(), fmt, kFlagRawFallback, 0, static_cast<uint32_t>(n), block_size, 0);
    if (n > 0) std::memcpy(out.data() + kHeaderSize, data, n);
}

bool prior_covers_histogram(const Prior& p, const uint32_t hist[32], uint8_t num_bins) {
    if (p.num_symbols == 0) return false;
    if (p.num_symbols == 1) {
        for (uint8_t s = 0; s < num_bins; ++s) {
            if (hist[s] > 0 && s != p.single_exp) return false;
        }
        return true;
    }
    for (uint8_t s = 0; s < num_bins; ++s) {
        if (hist[s] > 0 && p.code_lens[s] == 0) return false;
    }
    return true;
}

bool prior_covers_all_bins(const Prior& p, uint8_t num_bins) {
    if (p.num_symbols < num_bins) return false;
    for (uint8_t s = 0; s < num_bins; ++s) {
        if (p.code_lens[s] == 0) return false;
    }
    return true;
}

bool prior_covers_slice(const uint8_t* data, size_t n, Format fmt, const uint8_t uncovered[32]) {
    size_t i = 0;
#if ACT_CODEC_PIVCO_FP8_USE_NEON
    if (fmt == Format::E4M3FN) {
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
    if (fmt == Format::E4M3FN) {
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

bool prior_covers_data_parallel(const uint8_t* data, size_t n, Format fmt, const Prior& p,
                                uint8_t num_bins, size_t requested_workers,
                                detail::WorkerPool* pool,
                                std::unique_lock<std::mutex>* lease) {
    if (p.num_symbols == 0) return false;
    if (p.num_symbols > 1 && (p.all_symbols_covered || prior_covers_all_bins(p, num_bins))) {
        if (prior_covers_all_bins(p, num_bins)) return true;
    }

    uint8_t uncovered[32];
    std::memset(uncovered, 1, 32);
    if (p.num_symbols == 1) {
        if (p.single_exp < num_bins) uncovered[p.single_exp] = 0;
    } else {
        for (uint8_t s = 0; s < num_bins; ++s) {
            uncovered[s] = (p.code_lens[s] == 0) ? 1u : 0u;
        }
    }

    if (requested_workers <= 1 || n < kParallelMinInputBytes || !pool || !lease) {
        return prior_covers_slice(data, n, fmt, uncovered);
    }
    const size_t workers = std::min(requested_workers, pool->max_workers());
    if (workers <= 1) {
        return prior_covers_slice(data, n, fmt, uncovered);
    }

    std::atomic<bool> ok{true};
    pool->run_unlocked(*lease, workers, [&](size_t tid, detail::WorkerScratch&) {
        const size_t s0 = (n * tid) / workers;
        const size_t s1 = (n * (tid + 1)) / workers;
        if (!ok.load(std::memory_order_relaxed)) return;
        if (!prior_covers_slice(data + s0, s1 - s0, fmt, uncovered)) {
            ok.store(false, std::memory_order_relaxed);
        }
    });
    return ok.load(std::memory_order_relaxed);
}

void compute_exponent_histogram_parallel(const uint8_t* data, size_t n, Format fmt,
                                         uint32_t hist[32], size_t requested_workers,
                                         detail::WorkerPool* pool,
                                         std::unique_lock<std::mutex>* lease) {
    if (requested_workers <= 1 || n < kParallelMinInputBytes || !pool || !lease) {
        compute_exponent_histogram(data, n, fmt, hist);
        return;
    }
    const size_t workers = std::min(requested_workers, pool->max_workers());
    if (workers <= 1) {
        compute_exponent_histogram(data, n, fmt, hist);
        return;
    }
    struct alignas(64) LocalHist {
        uint32_t bins[32];
    };
    LocalHist stack_locals[16];
    std::vector<LocalHist> heap_locals;
    LocalHist* locals = stack_locals;
    if (workers > 16u) {
        heap_locals.resize(workers);
        locals = heap_locals.data();
    }
    pool->run_unlocked(*lease, workers, [&](size_t tid, detail::WorkerScratch&) {
        const size_t s0 = (n * tid) / workers;
        const size_t s1 = (n * (tid + 1)) / workers;
        compute_exponent_histogram(data + s0, s1 - s0, fmt, locals[tid].bins);
    });
    std::memcpy(hist, locals[0].bins, sizeof(uint32_t) * 32);
    for (size_t w = 1; w < workers; ++w) {
        for (size_t b = 0; b < 32; ++b) {
            hist[b] += locals[w].bins[b];
        }
    }
}

Prior fit_prior_from_histogram(const uint32_t hist[32], Format fmt, uint8_t codebook_version) {
    Prior p;
    p.format = fmt;
    p.codebook_version = codebook_version;
    const uint8_t num_bins = get_spec(fmt).num_bins;
    uint64_t freq[256] = {};
    uint16_t used = 0;
    uint8_t last_sym = 0;
    for (uint8_t s = 0; s < num_bins; ++s) {
        freq[s] = hist[s];
        if (hist[s] > 0) { ++used; last_sym = s; }
    }
    p.num_symbols = used;
    if (used == 0) return p;
    if (used == 1) {
        p.single_exp = last_sym;
        p.code_lens[last_sym] = 1;
        p.all_symbols_covered = false;
        return p;
    }
    const pivco_cfg_t cfg = make_pivco_cfg();
    pivco_table_t table{};
    if (pivco_build_table(&cfg, freq, &table) != PIVCO_OK) {
        p.num_symbols = 0;
        return p;
    }
    std::memcpy(p.code_lens, table.code_len, num_bins);
    p.all_symbols_covered = (used == num_bins);
    return p;
}

void encode_impl(const uint8_t* data, size_t n, Format fmt, std::vector<uint8_t>& out,
                 size_t num_threads, const EncodeOptions& opts, const Prior* prior) {
    const uint32_t block_size = normalize_block_size(opts.block_size);
    if (n == 0) {
        out.resize(kHeaderSize);
        write_header(out.data(), fmt, 0, 0, 0, block_size, 0);
        return;
    }
    if (!data || n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        out.clear();
        return;
    }

    const FormatSpec spec = get_spec(fmt);
    size_t requested_workers = num_threads;
    if (requested_workers == 0) requested_workers = std::max<size_t>(1, std::thread::hardware_concurrency());

    detail::WorkerPool* pool_ptr = nullptr;
    std::unique_lock<std::mutex> lease;
    auto ensure_lease = [&]() -> detail::WorkerPool& {
        if (!pool_ptr) {
            pool_ptr = &detail::get_worker_pool();
            lease = pool_ptr->acquire();
        }
        return *pool_ptr;
    };

    Prior active_prior;
    bool prior_ok = false;
    if (prior != nullptr && prior->format == fmt && prior->num_symbols > 0) {
        if (prior->num_symbols > 1 && prior->all_symbols_covered &&
            prior_covers_all_bins(*prior, spec.num_bins)) {
            prior_ok = true;
        } else {
            if (requested_workers > 1 && n >= kParallelMinInputBytes) ensure_lease();
            prior_ok = prior_covers_data_parallel(data, n, fmt, *prior, spec.num_bins,
                                                  requested_workers, pool_ptr,
                                                  pool_ptr ? &lease : nullptr);
        }
    }

    if (prior_ok) {
        active_prior = *prior;
    } else {
        uint32_t hist[32];
        if (requested_workers > 1 && n >= kParallelMinInputBytes) ensure_lease();
        compute_exponent_histogram_parallel(data, n, fmt, hist, requested_workers, pool_ptr,
                                            pool_ptr ? &lease : nullptr);
        if (prior != nullptr && prior->format == fmt && prior_covers_histogram(*prior, hist, spec.num_bins)) {
            active_prior = *prior;
        } else {
            active_prior = fit_prior_from_histogram(hist, fmt, opts.codebook_version);
        }
    }

    if (active_prior.num_symbols == 0) {
        write_raw_fallback(data, n, fmt, block_size, out);
        return;
    }

    const size_t payload_len = detail::fp8_payload_bytes(n, spec.payload_bits);

    // Single-symbol fast path: no Huffman codebook or exponent blocks needed.
    if (active_prior.num_symbols == 1) {
        const size_t total_size = kHeaderSize + payload_len;
        if (opts.fallback_on_expansion && total_size >= kHeaderSize + n) {
            write_raw_fallback(data, n, fmt, block_size, out);
            return;
        }
        out.resize(total_size);
        write_header(out.data(), fmt, kFlagSingleSymbol, active_prior.single_exp,
                     static_cast<uint32_t>(n), block_size, 0);
        if (fmt == Format::E4M3FN) {
            detail::extract_e4m3_payload_range(data, n, out.data() + kHeaderSize);
        } else {
            detail::extract_e5m2_payload_range(data, n, out.data() + kHeaderSize);
        }
        return;
    }

    uint8_t full_code_lens[256] = {};
    std::memcpy(full_code_lens, active_prior.code_lens, spec.num_bins);
    const pivco_cfg_t cfg = make_pivco_cfg();
    pivco_table_t table{};
    if (pivco_build_codec_table(&cfg, full_code_lens, &table) != PIVCO_OK) {
        write_raw_fallback(data, n, fmt, block_size, out);
        return;
    }

    const uint32_t num_blocks = static_cast<uint32_t>((n + block_size - 1u) / block_size);
    const size_t codebook_bytes = spec.num_bins;
    const size_t payload_offset = kHeaderSize + codebook_bytes;
    const size_t block_table_offset = payload_offset + payload_len;
    const size_t block_table_bytes = static_cast<size_t>(num_blocks) * 4u;
    const size_t blocks_data_offset = block_table_offset + block_table_bytes;

    const size_t reserve_hint = opts.fallback_on_expansion
                                    ? std::max(blocks_data_offset, kHeaderSize + n)
                                    : (blocks_data_offset + n);
    if (out.capacity() < reserve_hint) out.reserve(reserve_hint);
    out.resize(blocks_data_offset);
    uint8_t* payload_dst = out.data() + payload_offset;

    uint32_t stack_block_lens[512];
    std::vector<uint32_t> heap_block_lens;
    uint32_t* block_lens = stack_block_lens;
    if (num_blocks > 512u) {
        heap_block_lens.resize(num_blocks);
        block_lens = heap_block_lens.data();
    }

    size_t workers = std::min<size_t>(requested_workers, num_blocks);
    if (n < kParallelMinInputBytes) workers = 1;  // small tensor: serial block encode
    if (workers > 1) {
        detail::WorkerPool& pool = ensure_lease();
        workers = std::min(workers, pool.max_workers());
    }

    std::atomic<bool> failed{false};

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

    auto encode_range = [&](size_t tid, uint32_t b0, uint32_t b1, detail::WorkerScratch& scratch) {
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
        if (scratch.exc_buf.size() < est_bytes) scratch.exc_buf.resize(est_bytes);

        size_t cur_off = 0;
        for (uint32_t b = b0; b < b1; ++b) {
            if (failed.load(std::memory_order_relaxed)) return;
            const size_t start = static_cast<size_t>(b) * block_size;
            const size_t len = std::min<size_t>(block_size, n - start);
            const size_t payload_off = (start * static_cast<size_t>(spec.payload_bits)) / 8u;
            if (fmt == Format::E4M3FN) {
                detail::split_e4m3_range(data + start, len, scratch.exp_buf.data(), payload_dst + payload_off);
            } else {
                detail::split_e5m2_range(data + start, len, scratch.exp_buf.data(), payload_dst + payload_off);
            }
            const size_t blk_cap = std::max<size_t>(len * 2u + 4096u,
                                                    static_cast<size_t>(PIVCO_MAX_ENCODED_SIZE));
            if (scratch.exc_buf.size() < cur_off + blk_cap) {
                scratch.exc_buf.resize(std::max(cur_off + blk_cap, scratch.exc_buf.size() * 2u));
            }
            size_t block_out_len = 0;
            const int rc = pivco_encode(enc, &table, scratch.exp_buf.data(), len,
                                        scratch.exc_buf.data() + cur_off, &block_out_len);
            if (rc != PIVCO_OK || block_out_len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            block_lens[b] = static_cast<uint32_t>(block_out_len);
            cur_off += block_out_len;
        }
        worker_ptrs[tid] = scratch.exc_buf.data();
        worker_bytes[tid] = cur_off;
    };

    if (workers <= 1) {
        detail::WorkerScratch& local_scratch = detail::tls_worker_scratch();
        encode_range(0, 0, num_blocks, local_scratch);
    } else {
        pool_ptr->run_unlocked(lease, workers, [&](size_t tid, detail::WorkerScratch& scratch) {
            const uint32_t b0 = static_cast<uint32_t>((static_cast<size_t>(num_blocks) * tid) / workers);
            const uint32_t b1 = static_cast<uint32_t>((static_cast<size_t>(num_blocks) * (tid + 1)) / workers);
            encode_range(tid, b0, b1, scratch);
        });
    }

    if (failed.load(std::memory_order_relaxed)) {
        write_raw_fallback(data, n, fmt, block_size, out);
        return;
    }

    size_t blocks_total_bytes = 0;
    for (size_t w = 0; w < workers; ++w) {
        worker_dst_off[w] = blocks_total_bytes;
        blocks_total_bytes += worker_bytes[w];
    }
    const size_t total_size = blocks_data_offset + blocks_total_bytes;

    if (opts.fallback_on_expansion && total_size >= kHeaderSize + n) {
        write_raw_fallback(data, n, fmt, block_size, out);
        return;
    }

    out.resize(total_size);
    write_header(out.data(), fmt, 0, 0, static_cast<uint32_t>(n), block_size, num_blocks);
    std::memcpy(out.data() + kHeaderSize, active_prior.code_lens, codebook_bytes);
    uint8_t* bt_dst = out.data() + block_table_offset;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        write_u32_le(bt_dst + static_cast<size_t>(b) * 4u, block_lens[b]);
    }

    uint8_t* blocks_dst = out.data() + blocks_data_offset;
    if (workers > 1 && blocks_total_bytes >= 262144u) {
        pool_ptr->run_unlocked(lease, workers, [&](size_t tid, detail::WorkerScratch&) {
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
}

bool decode_impl(const uint8_t* in, size_t in_size, std::vector<uint8_t>& out,
                 size_t num_threads, Header* out_header) {
    if (!in || in_size < kHeaderSize) return false;
    if (std::memcmp(in, kMagic, 4) != 0) return false;

    Header hdr;
    hdr.version = in[4];
    const uint8_t fmt_id = in[5];
    if (fmt_id == 1) hdr.format = Format::E4M3FN;
    else if (fmt_id == 2) hdr.format = Format::E5M2;
    else return false;
    hdr.flags = in[6];
    hdr.single_exp = in[7];
    hdr.num_elements = read_u32_le(in + 8);
    hdr.block_size = read_u32_le(in + 12);
    hdr.num_blocks = read_u32_le(in + 16);

    if (hdr.version != kWireVersion) return false;
    if ((hdr.flags & ~(kFlagRawFallback | kFlagSingleSymbol)) != 0) return false;
    if (out_header) *out_header = hdr;

    const size_t n = hdr.num_elements;
    if (n == 0) {
        out.clear();
        return true;
    }

    if (hdr.flags & kFlagRawFallback) {
        if (in_size != kHeaderSize + n) return false;
        out.resize(n);
        std::memcpy(out.data(), in + kHeaderSize, n);
        return true;
    }

    const FormatSpec spec = get_spec(hdr.format);
    const size_t payload_len = detail::fp8_payload_bytes(n, spec.payload_bits);

    if (hdr.flags & kFlagSingleSymbol) {
        if (in_size != kHeaderSize + payload_len) return false;
        out.resize(n);
        if (hdr.format == Format::E4M3FN) {
            detail::join_e4m3_const_exp(hdr.single_exp, in + kHeaderSize, n, out.data());
        } else {
            detail::join_e5m2_const_exp(hdr.single_exp, in + kHeaderSize, n, out.data());
        }
        return true;
    }

    if (hdr.block_size == 0 || hdr.block_size > kMaxBlockSize || (hdr.block_size % 8u) != 0) return false;
    const uint32_t expected_blocks = static_cast<uint32_t>((n + hdr.block_size - 1u) / hdr.block_size);
    if (hdr.num_blocks != expected_blocks) return false;

    size_t pos = kHeaderSize;
    if (in_size < pos + spec.num_bins + payload_len + static_cast<size_t>(hdr.num_blocks) * 4u) return false;

    uint8_t full_code_lens[256] = {};
    std::memcpy(full_code_lens, in + pos, spec.num_bins);
    pos += spec.num_bins;

    const pivco_cfg_t cfg = make_pivco_cfg();
    pivco_table_t table{};
    if (pivco_build_codec_table(&cfg, full_code_lens, &table) != PIVCO_OK) return false;

    const uint8_t* payload_ptr = in + pos;
    pos += payload_len;

    uint32_t stack_lens[512];
    size_t stack_offsets[512];
    std::vector<uint32_t> heap_lens;
    std::vector<size_t> heap_offsets;
    uint32_t* block_lens = stack_lens;
    size_t* block_offsets = stack_offsets;
    if (hdr.num_blocks > 512u) {
        heap_lens.resize(hdr.num_blocks);
        heap_offsets.resize(hdr.num_blocks);
        block_lens = heap_lens.data();
        block_offsets = heap_offsets.data();
    }

    size_t data_pos = pos + static_cast<size_t>(hdr.num_blocks) * 4u;
    for (uint32_t b = 0; b < hdr.num_blocks; ++b) {
        block_lens[b] = read_u32_le(in + pos + static_cast<size_t>(b) * 4u);
        block_offsets[b] = data_pos;
        if (block_lens[b] > in_size - data_pos) return false;
        data_pos += block_lens[b];
    }
    if (data_pos != in_size) return false;

    out.resize(n);

    size_t workers = num_threads;
    if (workers == 0) workers = std::max<size_t>(1, std::thread::hardware_concurrency());
    workers = std::min<size_t>(workers, hdr.num_blocks);
    if (hdr.num_elements < kParallelMinInputBytes) workers = 1;  // small tensor: serial block decode

    std::atomic<bool> failed{false};

    auto decode_block_into = [&](uint32_t b, detail::WorkerScratch& scratch) {
        const size_t start = static_cast<size_t>(b) * hdr.block_size;
        const size_t expected_len = std::min<size_t>(hdr.block_size, n - start);
        const uint8_t* block_in = in + block_offsets[b];
        const size_t block_in_len = block_lens[b];
        if (block_in_len < 2) { failed.store(true, std::memory_order_relaxed); return; }
        const uint16_t wire_n = read_u16_le(block_in);
        if (wire_n != expected_len) { failed.store(true, std::memory_order_relaxed); return; }
        pivco_decoder_t* dec = tls_decoder();
        if (!dec) { failed.store(true, std::memory_order_relaxed); return; }
        if (scratch.exp_buf.size() < expected_len + 64u) scratch.exp_buf.resize(expected_len + 64u);
        size_t consumed = 0;
        const int rc = pivco_decode(dec, &table, block_in, block_in_len, scratch.exp_buf.data(), &consumed);
        if (rc != PIVCO_OK || consumed != block_in_len) {
            failed.store(true, std::memory_order_relaxed);
            return;
        }
        const size_t payload_off = (start * static_cast<size_t>(spec.payload_bits)) / 8u;
        if (hdr.format == Format::E4M3FN) {
            detail::join_e4m3_range(scratch.exp_buf.data(), payload_ptr + payload_off, expected_len, out.data() + start);
        } else {
            detail::join_e5m2_range(scratch.exp_buf.data(), payload_ptr + payload_off, expected_len, out.data() + start);
        }
    };

    if (workers <= 1) {
        detail::WorkerScratch& local_scratch = detail::tls_worker_scratch();
        for (uint32_t b = 0; b < hdr.num_blocks; ++b) {
            decode_block_into(b, local_scratch);
            if (failed.load(std::memory_order_relaxed)) break;
        }
    } else {
        detail::WorkerPool& pool = detail::get_worker_pool();
        workers = std::min(workers, pool.max_workers());
        pool.run(workers, [&](size_t tid, detail::WorkerScratch& scratch) {
            const uint32_t b0 = static_cast<uint32_t>((static_cast<size_t>(hdr.num_blocks) * tid) / workers);
            const uint32_t b1 = static_cast<uint32_t>((static_cast<size_t>(hdr.num_blocks) * (tid + 1)) / workers);
            for (uint32_t b = b0; b < b1; ++b) {
                if (failed.load(std::memory_order_relaxed)) break;
                decode_block_into(b, scratch);
            }
        });
    }
    return !failed.load(std::memory_order_relaxed);
}

}  // namespace

const char* fp8_simd_backend_name() { return detail::fp8_simd_backend_name(); }
const char* e5m2_pack3_backend_name() { return detail::fp8_e5m2_pack3_backend_name(); }
const char* pivco_prims_backend_name() { return pivco_prims_name(); }
bool select_pivco_prims_backend(const char* name) { return pivco_prims_select(name) == 0; }

void compute_exponent_histogram(const uint8_t* data, size_t n, Format fmt, uint32_t hist[32]) {
    std::memset(hist, 0, sizeof(uint32_t) * 32);
    if (!data || n == 0) return;
    if (fmt == Format::E4M3FN) {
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

Prior fit_prior(const uint8_t* data, size_t n, Format fmt, uint8_t codebook_version) {
    uint32_t hist[32];
    compute_exponent_histogram(data, n, fmt, hist);
    return fit_prior_from_histogram(hist, fmt, codebook_version);
}

void encode(const uint8_t* data, size_t n, Format fmt, std::vector<uint8_t>& out,
            const EncodeOptions& opts, const Prior* prior) {
    encode_impl(data, n, fmt, out, 1, opts, prior);
}

void encode_parallel(const uint8_t* data, size_t n, Format fmt, std::vector<uint8_t>& out,
                     size_t num_threads, const EncodeOptions& opts, const Prior* prior) {
    encode_impl(data, n, fmt, out, num_threads, opts, prior);
}

bool decode(const uint8_t* in, size_t in_size, std::vector<uint8_t>& out, Header* out_header) {
    return decode_impl(in, in_size, out, 1, out_header);
}

bool decode_parallel(const uint8_t* in, size_t in_size, std::vector<uint8_t>& out,
                     size_t num_threads, Header* out_header) {
    return decode_impl(in, in_size, out, num_threads, out_header);
}

}  // namespace pivco_fp8
}  // namespace act_codec
