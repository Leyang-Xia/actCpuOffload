#include "act_codec/pivco_fp8.hpp"

#include "detail/fp8_bitops.hpp"
#include "detail/worker_pool.hpp"
#include "pivco_huffman.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

extern "C" {
const char* pivco_prims_name(void);
int pivco_prims_select(const char* name);
}

namespace act_codec {
namespace pivco_fp8 {
namespace {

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
    Prior active_prior;
    if (prior != nullptr && prior->format == fmt && prior->num_symbols > 1 && prior->all_symbols_covered) {
        active_prior = *prior;
    } else {
        uint32_t hist[32];
        compute_exponent_histogram(data, n, fmt, hist);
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
    std::vector<uint8_t> payload_stream(payload_len);
    std::vector<std::vector<uint8_t>> encoded_blocks(num_blocks);

    size_t workers = num_threads;
    if (workers == 0) workers = std::max<size_t>(1, std::thread::hardware_concurrency());
    workers = std::min<size_t>(workers, num_blocks);

    std::atomic<bool> failed{false};

    auto encode_block_into = [&](uint32_t b, detail::WorkerScratch& scratch) {
        const size_t start = static_cast<size_t>(b) * block_size;
        const size_t len = std::min<size_t>(block_size, n - start);
        const size_t payload_off = (start * static_cast<size_t>(spec.payload_bits)) / 8u;
        if (scratch.exp_buf.size() < len) scratch.exp_buf.resize(len);
        if (fmt == Format::E4M3FN) {
            detail::split_e4m3_range(data + start, len, scratch.exp_buf.data(), payload_stream.data() + payload_off);
        } else {
            detail::split_e5m2_range(data + start, len, scratch.exp_buf.data(), payload_stream.data() + payload_off);
        }
        pivco_encoder_t* enc = tls_encoder();
        if (!enc) { failed.store(true, std::memory_order_relaxed); return; }
        const size_t out_cap = std::max<size_t>(len * 2u + 4096u, static_cast<size_t>(PIVCO_MAX_ENCODED_SIZE));
        if (scratch.block_buf.size() < out_cap) scratch.block_buf.resize(out_cap);
        size_t block_out_len = 0;
        const int rc = pivco_encode(enc, &table, scratch.exp_buf.data(), len, scratch.block_buf.data(), &block_out_len);
        if (rc != PIVCO_OK || block_out_len > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            failed.store(true, std::memory_order_relaxed);
            return;
        }
        encoded_blocks[b].assign(scratch.block_buf.data(), scratch.block_buf.data() + block_out_len);
    };

    if (workers <= 1) {
        detail::WorkerScratch& local_scratch = detail::tls_worker_scratch();
        for (uint32_t b = 0; b < num_blocks; ++b) {
            encode_block_into(b, local_scratch);
            if (failed.load(std::memory_order_relaxed)) break;
        }
    } else {
        detail::WorkerPool& pool = detail::get_worker_pool();
        workers = std::min(workers, pool.max_workers());
        std::atomic<uint32_t> next_block{0};
        pool.run(workers, [&](size_t /*tid*/, detail::WorkerScratch& scratch) {
            while (!failed.load(std::memory_order_relaxed)) {
                const uint32_t b = next_block.fetch_add(1, std::memory_order_relaxed);
                if (b >= num_blocks) break;
                encode_block_into(b, scratch);
            }
        });
    }

    if (failed.load(std::memory_order_relaxed)) {
        write_raw_fallback(data, n, fmt, block_size, out);
        return;
    }

    size_t blocks_total_bytes = 0;
    for (uint32_t b = 0; b < num_blocks; ++b) blocks_total_bytes += encoded_blocks[b].size();
    const size_t codebook_bytes = spec.num_bins;
    const size_t block_table_bytes = static_cast<size_t>(num_blocks) * 4u;
    const size_t total_size = kHeaderSize + codebook_bytes + payload_len + block_table_bytes + blocks_total_bytes;

    if (opts.fallback_on_expansion && total_size >= kHeaderSize + n) {
        write_raw_fallback(data, n, fmt, block_size, out);
        return;
    }

    out.resize(total_size);
    write_header(out.data(), fmt, 0, 0, static_cast<uint32_t>(n), block_size, num_blocks);
    size_t pos = kHeaderSize;
    std::memcpy(out.data() + pos, active_prior.code_lens, codebook_bytes);
    pos += codebook_bytes;
    if (payload_len > 0) {
        std::memcpy(out.data() + pos, payload_stream.data(), payload_len);
        pos += payload_len;
    }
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

    std::vector<uint32_t> block_lens(hdr.num_blocks);
    std::vector<size_t> block_offsets(hdr.num_blocks);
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
        std::atomic<uint32_t> next_block{0};
        pool.run(workers, [&](size_t /*tid*/, detail::WorkerScratch& scratch) {
            while (!failed.load(std::memory_order_relaxed)) {
                const uint32_t b = next_block.fetch_add(1, std::memory_order_relaxed);
                if (b >= hdr.num_blocks) break;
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
