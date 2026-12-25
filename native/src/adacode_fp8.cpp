#include "act_codec/adacode_fp8.hpp"

#include "detail/fp8_bitops.hpp"
#include "detail/worker_pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace act_codec {
namespace adacode_fp8 {
namespace {

constexpr char kMagic[4] = {'A', 'D', 'F', '8'};
constexpr size_t kHeaderSize = 20;

struct FormatSpec {
    uint8_t id;
    uint8_t exp_shift;
    uint8_t exp_bits;
    uint8_t payload_bits;
    uint8_t num_bins;
    uint8_t max_nbits;
};

inline FormatSpec get_spec(Format fmt) {
    if (fmt == Format::E4M3FN) {
        return {1, 3, 4, 4, 16, 3};
    }
    return {2, 2, 5, 3, 32, 4};
}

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

inline uint16_t read_u16_le(const uint8_t* src) {
    return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* src) {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline uint16_t normalize_block_shift(uint16_t bs) {
    if (bs < 3) return 10;
    if (bs > 20) return 20;
    return bs;
}

inline void write_header(uint8_t* dst, Format fmt, uint8_t mode, uint8_t nbits, uint8_t flags,
                         uint8_t base_exp, uint16_t block_shift, uint32_t n, uint32_t num_exc) {
    std::memcpy(dst, kMagic, 4);
    dst[4] = kWireVersion;
    dst[5] = static_cast<uint8_t>(fmt);
    dst[6] = mode;
    dst[7] = nbits;
    dst[8] = flags;
    dst[9] = base_exp;
    write_u16_le(dst + 10, block_shift);
    write_u32_le(dst + 12, n);
    write_u32_le(dst + 16, num_exc);
}

inline void write_raw_fallback(const uint8_t* data, size_t n, Format fmt, uint16_t block_shift,
                               std::vector<uint8_t>& out) {
    out.resize(kHeaderSize + n);
    write_header(out.data(), fmt, kModeRaw, 0, 0, 0, block_shift, static_cast<uint32_t>(n), 0);
    if (n > 0) std::memcpy(out.data() + kHeaderSize, data, n);
}

inline void build_lut(uint8_t num_bins, uint8_t nbits, uint8_t base, bool zero_aware, uint8_t lut[32]) {
    std::memset(lut, 0, 32);
    if (zero_aware) {
        lut[0] = 1;
        const uint32_t width = (1u << nbits) - 2u;
        const uint32_t end = std::min<uint32_t>(num_bins, static_cast<uint32_t>(base) + width);
        for (uint32_t e = std::max<uint32_t>(1u, base); e < end; ++e) {
            lut[e] = static_cast<uint8_t>(2u + (e - base));
        }
    } else {
        const uint32_t width = (1u << nbits) - 1u;
        const uint32_t end = std::min<uint32_t>(num_bins, static_cast<uint32_t>(base) + width);
        for (uint32_t e = base; e < end; ++e) {
            lut[e] = static_cast<uint8_t>(1u + (e - base));
        }
    }
}

inline void build_inv_lut(uint8_t nbits, uint8_t base, bool zero_aware, uint8_t inv[16]) {
    std::memset(inv, 0, 16);
    const uint32_t code_space = 1u << nbits;
    if (zero_aware) {
        if (code_space > 1) inv[1] = 0;
        for (uint32_t c = 2; c < code_space; ++c) {
            inv[c] = static_cast<uint8_t>((static_cast<uint32_t>(base) + c - 2u) & 0xFFu);
        }
    } else {
        for (uint32_t c = 1; c < code_space; ++c) {
            inv[c] = static_cast<uint8_t>((static_cast<uint32_t>(base) + c - 1u) & 0xFFu);
        }
    }
}

inline void best_window(const uint32_t* counts, uint32_t num_bins, uint32_t width, uint32_t min_exp,
                        uint8_t& best_base_out, uint64_t& best_sum_out) {
    if (width == 0 || min_exp >= num_bins) {
        best_base_out = static_cast<uint8_t>(min_exp);
        best_sum_out = 0;
        return;
    }
    if (width >= num_bins - min_exp) {
        uint64_t s = 0;
        for (uint32_t i = min_exp; i < num_bins; ++i) s += counts[i];
        best_base_out = static_cast<uint8_t>(min_exp);
        best_sum_out = s;
        return;
    }
    uint64_t window = 0;
    for (uint32_t i = min_exp; i < min_exp + width; ++i) window += counts[i];
    uint32_t best_base = min_exp;
    uint64_t best = window;
    for (uint32_t base = min_exp + 1; base <= num_bins - width; ++base) {
        window = window + static_cast<uint64_t>(counts[base + width - 1]) - static_cast<uint64_t>(counts[base - 1]);
        if (window > best) {
            best = window;
            best_base = base;
        }
    }
    best_base_out = static_cast<uint8_t>(best_base);
    best_sum_out = best;
}

Prior fit_prior_from_hist(const uint32_t hist[32], size_t n, Format fmt, Selector selector,
                          uint8_t fixed_nbits, uint16_t block_shift, uint8_t codebook_version,
                          size_t* out_best_total = nullptr) {
    Prior p;
    p.format = fmt;
    p.codebook_version = codebook_version;
    if (n == 0) return p;

    const FormatSpec spec = get_spec(fmt);
    const uint16_t bs = normalize_block_shift(block_shift);
    const size_t block_size = size_t{1} << bs;
    const size_t num_blocks = (n + block_size - 1u) / block_size;
    const size_t payload_len = detail::fp8_payload_bytes(n, spec.payload_bits);
    const size_t num_lanes = (n + 7u) / 8u;
    const size_t bb_len = num_blocks * 4u;

    bool have_best = false;
    size_t best_total = std::numeric_limits<size_t>::max();

    auto eval_candidate = [&](uint8_t nbits, bool zero_aware) {
        if (nbits < 1 || nbits > spec.max_nbits) return;
        if (zero_aware && nbits < 2) return;
        const uint32_t width = zero_aware ? ((1u << nbits) - 2u) : ((1u << nbits) - 1u);
        const uint32_t min_exp = zero_aware ? 1u : 0u;
        uint8_t base = 0;
        uint64_t win_sum = 0;
        best_window(hist, spec.num_bins, width, min_exp, base, win_sum);
        uint8_t lut[32];
        build_lut(spec.num_bins, nbits, base, zero_aware, lut);
        uint64_t covered = 0;
        for (uint32_t e = 0; e < spec.num_bins; ++e) {
            if (lut[e] != 0) covered += hist[e];
        }
        const size_t num_exc = n - static_cast<size_t>(covered);
        const size_t exc_len = (num_exc * static_cast<size_t>(spec.exp_bits) + 7u) / 8u;
        const size_t total_len = kHeaderSize + payload_len + num_lanes * nbits + bb_len + exc_len;
        if (!have_best || total_len < best_total) {
            have_best = true;
            best_total = total_len;
            p.nbits = nbits;
            p.base_exp = base;
            p.zero_aware = zero_aware;
            p.valid = true;
        }
    };

    if (fixed_nbits != 0) {
        const uint8_t nb = std::min(fixed_nbits, spec.max_nbits);
        if (selector == Selector::Contiguous || selector == Selector::Both) {
            eval_candidate(nb, false);
        }
        if (selector == Selector::ZeroAware || selector == Selector::Both) {
            eval_candidate(nb, true);
        }
    } else {
        if (selector == Selector::Contiguous || selector == Selector::Both) {
            for (uint8_t nb = 1; nb <= spec.max_nbits; ++nb) eval_candidate(nb, false);
        }
        if (selector == Selector::ZeroAware || selector == Selector::Both) {
            for (uint8_t nb = 2; nb <= spec.max_nbits; ++nb) eval_candidate(nb, true);
        }
    }
    if (out_best_total) *out_best_total = best_total;
    return p;
}

// Encode exponents into codes via LUT and gather exceptions.
void map_exps_and_gather_exc(const uint8_t* exps, size_t len, Format fmt, const uint8_t lut[32],
                             uint8_t* codes, std::vector<uint8_t>& block_excs) {
    block_excs.clear();
    size_t i = 0;
#if ACT_CODEC_FP8_USE_NEON
    const uint8x16_t zero = vdupq_n_u8(0);
    if (fmt == Format::E4M3FN) {
        const uint8x16_t vlut = vld1q_u8(lut);
        for (; i + 16 <= len; i += 16) {
            const uint8x16_t e = vld1q_u8(exps + i);
            const uint8x16_t c = vqtbl1q_u8(vlut, e);
            vst1q_u8(codes + i, c);
            const uint8x16_t is_exc = vceqq_u8(c, zero);
            if (vmaxvq_u8(is_exc) != 0) {
                for (size_t k = 0; k < 16; ++k) {
                    if (codes[i + k] == 0) block_excs.push_back(exps[i + k]);
                }
            }
        }
    } else {
        uint8x16x2_t vlut;
        vlut.val[0] = vld1q_u8(lut);
        vlut.val[1] = vld1q_u8(lut + 16);
        for (; i + 16 <= len; i += 16) {
            const uint8x16_t e = vld1q_u8(exps + i);
            const uint8x16_t c = vqtbl2q_u8(vlut, e);
            vst1q_u8(codes + i, c);
            const uint8x16_t is_exc = vceqq_u8(c, zero);
            if (vmaxvq_u8(is_exc) != 0) {
                for (size_t k = 0; k < 16; ++k) {
                    if (codes[i + k] == 0) block_excs.push_back(exps[i + k]);
                }
            }
        }
    }
#else
    (void)fmt;
#endif
    for (; i < len; ++i) {
        const uint8_t c = lut[exps[i]];
        codes[i] = c;
        if (c == 0) block_excs.push_back(exps[i]);
    }
}

void encode_impl(const uint8_t* data, size_t n, Format fmt, std::vector<uint8_t>& out,
                 size_t num_threads, const EncodeOptions& opts, const Prior* prior) {
    const uint16_t bs = normalize_block_shift(opts.block_shift);
    if (n == 0 || !data || n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        write_raw_fallback(data, n, fmt, bs, out);
        return;
    }

    const FormatSpec spec = get_spec(fmt);
    Prior active_prior;
    if (prior && prior->valid && prior->format == fmt &&
        prior->nbits >= 1 && prior->nbits <= spec.max_nbits &&
        !(prior->zero_aware && prior->nbits < 2)) {
        active_prior = *prior;
    } else {
        uint32_t hist[32];
        compute_exponent_histogram(data, n, fmt, hist);
        size_t est_total = std::numeric_limits<size_t>::max();
        active_prior = fit_prior_from_hist(hist, n, fmt, opts.selector, opts.fixed_nbits, bs, opts.codebook_version, &est_total);
        if (opts.fallback_on_expansion && est_total >= kHeaderSize + n) {
            write_raw_fallback(data, n, fmt, bs, out);
            return;
        }
    }

    if (!active_prior.valid) {
        write_raw_fallback(data, n, fmt, bs, out);
        return;
    }

    uint8_t lut[32];
    build_lut(spec.num_bins, active_prior.nbits, active_prior.base_exp, active_prior.zero_aware, lut);

    const size_t block_size = size_t{1} << bs;
    const uint32_t num_blocks = static_cast<uint32_t>((n + block_size - 1u) / block_size);
    const size_t payload_len = detail::fp8_payload_bytes(n, spec.payload_bits);
    const size_t num_lanes = (n + 7u) / 8u;
    const size_t lane_len = num_lanes * static_cast<size_t>(active_prior.nbits);
    const size_t bb_len = static_cast<size_t>(num_blocks) * 4u;

    std::vector<uint8_t> payload_stream(payload_len);
    std::vector<uint8_t> lane_stream(lane_len);
    std::vector<std::vector<uint8_t>> block_excs(num_blocks);

    size_t workers = num_threads;
    if (workers == 0) workers = std::max<size_t>(1, std::thread::hardware_concurrency());
    workers = std::min<size_t>(workers, num_blocks);

    auto encode_block = [&](uint32_t b, detail::WorkerScratch& scratch) {
        const size_t start = static_cast<size_t>(b) * block_size;
        const size_t len = std::min<size_t>(block_size, n - start);
        if (scratch.exp_buf.size() < len) scratch.exp_buf.resize(len);
        if (scratch.block_buf.size() < len) scratch.block_buf.resize(len);
        const size_t payload_off = (start * static_cast<size_t>(spec.payload_bits)) / 8u;
        const size_t lane_off = (start / 8u) * static_cast<size_t>(active_prior.nbits);
        if (fmt == Format::E4M3FN) {
            detail::split_e4m3_range(data + start, len, scratch.exp_buf.data(), payload_stream.data() + payload_off);
        } else {
            detail::split_e5m2_range(data + start, len, scratch.exp_buf.data(), payload_stream.data() + payload_off);
        }
        map_exps_and_gather_exc(scratch.exp_buf.data(), len, fmt, lut, scratch.block_buf.data(), block_excs[b]);
        detail::lane_pack_range(scratch.block_buf.data(), len, active_prior.nbits, lane_stream.data() + lane_off);
    };

    if (workers <= 1) {
        detail::WorkerScratch& local_scratch = detail::tls_worker_scratch();
        for (uint32_t b = 0; b < num_blocks; ++b) {
            encode_block(b, local_scratch);
        }
    } else {
        detail::WorkerPool& pool = detail::get_worker_pool();
        workers = std::min(workers, pool.max_workers());
        std::atomic<uint32_t> next_block{0};
        pool.run(workers, [&](size_t /*tid*/, detail::WorkerScratch& scratch) {
            for (;;) {
                const uint32_t b = next_block.fetch_add(1, std::memory_order_relaxed);
                if (b >= num_blocks) break;
                encode_block(b, scratch);
            }
        });
    }

    size_t total_exc = 0;
    for (uint32_t b = 0; b < num_blocks; ++b) total_exc += block_excs[b].size();
    const size_t exc_len = (total_exc * static_cast<size_t>(spec.exp_bits) + 7u) / 8u;
    const size_t total_size = kHeaderSize + payload_len + lane_len + bb_len + exc_len;

    if (opts.fallback_on_expansion && total_size >= kHeaderSize + n) {
        write_raw_fallback(data, n, fmt, bs, out);
        return;
    }

    std::vector<uint8_t> all_excs;
    all_excs.reserve(total_exc);
    for (uint32_t b = 0; b < num_blocks; ++b) {
        all_excs.insert(all_excs.end(), block_excs[b].begin(), block_excs[b].end());
    }

    out.resize(total_size);
    const uint8_t flags = active_prior.zero_aware ? kFlagZeroAware : 0u;
    write_header(out.data(), fmt, kModeExp, active_prior.nbits, flags, active_prior.base_exp, bs,
                 static_cast<uint32_t>(n), static_cast<uint32_t>(total_exc));
    size_t pos = kHeaderSize;
    if (payload_len > 0) {
        std::memcpy(out.data() + pos, payload_stream.data(), payload_len);
        pos += payload_len;
    }
    if (lane_len > 0) {
        std::memcpy(out.data() + pos, lane_stream.data(), lane_len);
        pos += lane_len;
    }
    uint32_t cum = 0;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        cum += static_cast<uint32_t>(block_excs[b].size());
        write_u32_le(out.data() + pos, cum);
        pos += 4;
    }
    if (exc_len > 0) {
        detail::pack_bits_msb(all_excs.data(), total_exc, spec.exp_bits, out.data() + pos);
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
    hdr.mode = in[6];
    hdr.nbits = in[7];
    hdr.flags = in[8];
    hdr.base_exp = in[9];
    hdr.block_shift = read_u16_le(in + 10);
    hdr.num_elements = read_u32_le(in + 12);
    hdr.num_exceptions = read_u32_le(in + 16);

    if (hdr.version != kWireVersion) return false;
    if (out_header) *out_header = hdr;

    const size_t n = hdr.num_elements;
    if (hdr.mode == kModeRaw || hdr.nbits == 0) {
        if (in_size != kHeaderSize + n) return false;
        out.resize(n);
        if (n > 0) std::memcpy(out.data(), in + kHeaderSize, n);
        return true;
    }

    if (hdr.mode != kModeExp && hdr.mode != kModeByte) return false;
    if (hdr.nbits < 1 || hdr.nbits > 4) return false;
    if (hdr.block_shift < 3 || hdr.block_shift > 20) return false;

    const FormatSpec spec = get_spec(hdr.format);
    const bool zero_aware = (hdr.flags & kFlagZeroAware) != 0;
    const uint8_t symbol_bits = (hdr.mode == kModeExp) ? spec.exp_bits : 8u;
    const uint8_t payload_bits = (hdr.mode == kModeExp) ? spec.payload_bits : 0u;

    const size_t payload_len = detail::fp8_payload_bytes(n, payload_bits);
    const size_t num_lanes = (n + 7u) / 8u;
    const size_t lane_len = num_lanes * static_cast<size_t>(hdr.nbits);
    const size_t block_size = size_t{1} << hdr.block_shift;
    const uint32_t num_blocks = static_cast<uint32_t>((n + block_size - 1u) / block_size);
    const size_t bb_len = static_cast<size_t>(num_blocks) * 4u;
    const size_t exc_len = (static_cast<size_t>(hdr.num_exceptions) * static_cast<size_t>(symbol_bits) + 7u) / 8u;

    if (in_size < kHeaderSize + payload_len + lane_len + bb_len + exc_len) return false;

    const uint8_t* payload_ptr = in + kHeaderSize;
    const uint8_t* lane_ptr = payload_ptr + payload_len;
    const uint8_t* bb_ptr = lane_ptr + lane_len;
    const uint8_t* exc_ptr = bb_ptr + bb_len;

    std::vector<uint32_t> block_base(num_blocks);
    uint32_t prev_bb = 0;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const uint32_t cur = read_u32_le(bb_ptr + static_cast<size_t>(b) * 4u);
        if (cur < prev_bb || cur > hdr.num_exceptions) return false;
        block_base[b] = cur;
        prev_bb = cur;
    }
    if (num_blocks > 0 && block_base[num_blocks - 1] != hdr.num_exceptions) return false;

    uint8_t inv[16];
    build_inv_lut(hdr.nbits, hdr.base_exp, zero_aware, inv);

    out.resize(n);
    if (n == 0) return true;

    size_t workers = num_threads;
    if (workers == 0) workers = std::max<size_t>(1, std::thread::hardware_concurrency());
    workers = std::min<size_t>(workers, num_blocks);

    std::atomic<bool> failed{false};

    auto decode_block = [&](uint32_t b, detail::WorkerScratch& scratch) {
        const size_t start = static_cast<size_t>(b) * block_size;
        const size_t len = std::min<size_t>(block_size, n - start);
        const size_t lane_off = (start / 8u) * static_cast<size_t>(hdr.nbits);
        const uint32_t exc_start = (b == 0) ? 0u : block_base[b - 1];
        const uint32_t exc_end = block_base[b];

        if (scratch.block_buf.size() < len) scratch.block_buf.resize(len);
        if (scratch.exp_buf.size() < len) scratch.exp_buf.resize(len);
        uint8_t* codes = scratch.block_buf.data();
        uint8_t* syms = (hdr.mode == kModeByte) ? (out.data() + start) : scratch.exp_buf.data();

        detail::lane_unpack_range(lane_ptr + lane_off, len, hdr.nbits, codes);

        uint32_t exc_cur = exc_start;
        size_t i = 0;
#if ACT_CODEC_FP8_USE_NEON
        const uint8x16_t vinv = vld1q_u8(inv);
        const uint8x16_t zero = vdupq_n_u8(0);
        for (; i + 16 <= len; i += 16) {
            const uint8x16_t c = vld1q_u8(codes + i);
            const uint8x16_t s = vqtbl1q_u8(vinv, c);
            vst1q_u8(syms + i, s);
            const uint8x16_t is_exc = vceqq_u8(c, zero);
            if (vmaxvq_u8(is_exc) != 0) {
                for (size_t k = 0; k < 16; ++k) {
                    if (codes[i + k] == 0) {
                        if (exc_cur >= exc_end) { failed.store(true, std::memory_order_relaxed); return; }
                        syms[i + k] = detail::read_packed_bit_value(exc_ptr, exc_len, exc_cur++, symbol_bits);
                    }
                }
            }
        }
#endif
        for (; i < len; ++i) {
            const uint8_t c = codes[i];
            if (c == 0) {
                if (exc_cur >= exc_end) { failed.store(true, std::memory_order_relaxed); return; }
                syms[i] = detail::read_packed_bit_value(exc_ptr, exc_len, exc_cur++, symbol_bits);
            } else {
                syms[i] = inv[c];
            }
        }
        if (exc_cur != exc_end) {
            failed.store(true, std::memory_order_relaxed);
            return;
        }

        if (hdr.mode == kModeExp) {
            const size_t payload_off = (start * static_cast<size_t>(spec.payload_bits)) / 8u;
            if (hdr.format == Format::E4M3FN) {
                detail::join_e4m3_range(syms, payload_ptr + payload_off, len, out.data() + start);
            } else {
                detail::join_e5m2_range(syms, payload_ptr + payload_off, len, out.data() + start);
            }
        }
    };

    if (workers <= 1) {
        detail::WorkerScratch& local_scratch = detail::tls_worker_scratch();
        for (uint32_t b = 0; b < num_blocks; ++b) {
            decode_block(b, local_scratch);
            if (failed.load(std::memory_order_relaxed)) return false;
        }
    } else {
        detail::WorkerPool& pool = detail::get_worker_pool();
        workers = std::min(workers, pool.max_workers());
        std::atomic<uint32_t> next_block{0};
        pool.run(workers, [&](size_t /*tid*/, detail::WorkerScratch& scratch) {
            while (!failed.load(std::memory_order_relaxed)) {
                const uint32_t b = next_block.fetch_add(1, std::memory_order_relaxed);
                if (b >= num_blocks) break;
                decode_block(b, scratch);
            }
        });
    }
    return !failed.load(std::memory_order_relaxed);
}

}  // namespace

const char* simd_backend_name() { return detail::fp8_simd_backend_name(); }
const char* e5m2_pack3_backend_name() { return detail::fp8_e5m2_pack3_backend_name(); }

void compute_exponent_histogram(const uint8_t* data, size_t n, Format fmt, uint32_t hist[32]) {
    std::memset(hist, 0, sizeof(uint32_t) * 32);
    if (!data || n == 0) return;
    if (fmt == Format::E4M3FN) {
        uint32_t h0[16] = {0}, h1[16] = {0}, h2[16] = {0}, h3[16] = {0};
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            ++h0[(data[i + 0] >> 3) & 0x0Fu];
            ++h1[(data[i + 1] >> 3) & 0x0Fu];
            ++h2[(data[i + 2] >> 3) & 0x0Fu];
            ++h3[(data[i + 3] >> 3) & 0x0Fu];
        }
        for (; i < n; ++i) ++h0[(data[i] >> 3) & 0x0Fu];
        for (size_t k = 0; k < 16; ++k) hist[k] = h0[k] + h1[k] + h2[k] + h3[k];
    } else {
        uint32_t h0[32] = {0}, h1[32] = {0}, h2[32] = {0}, h3[32] = {0};
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            ++h0[(data[i + 0] >> 2) & 0x1Fu];
            ++h1[(data[i + 1] >> 2) & 0x1Fu];
            ++h2[(data[i + 2] >> 2) & 0x1Fu];
            ++h3[(data[i + 3] >> 2) & 0x1Fu];
        }
        for (; i < n; ++i) ++h0[(data[i] >> 2) & 0x1Fu];
        for (size_t k = 0; k < 32; ++k) hist[k] = h0[k] + h1[k] + h2[k] + h3[k];
    }
}

Prior fit_prior(const uint8_t* data, size_t n, Format fmt, Selector selector,
                uint8_t fixed_nbits, uint16_t block_shift, uint8_t codebook_version) {
    uint32_t hist[32];
    compute_exponent_histogram(data, n, fmt, hist);
    return fit_prior_from_hist(hist, n, fmt, selector, fixed_nbits, block_shift, codebook_version);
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

}  // namespace adacode_fp8
}  // namespace act_codec
