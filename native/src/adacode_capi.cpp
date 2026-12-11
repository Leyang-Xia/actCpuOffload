#include "act_codec/adacode.hpp"

#include <cstddef>
#include <cstdint>

namespace {

act_codec::Selector parse_selector(int selector) {
    if (selector == 0) {
        return act_codec::Selector::AdacodeTopK;
    }
    if (selector == 2) {
        return act_codec::Selector::ZeroAware;
    }
    return act_codec::Selector::ContiguousOpt;
}

uint8_t clamp_block_shift(int block_shift) {
    if (block_shift < 3) {
        return 3;
    }
    if (block_shift > 20) {
        return 20;
    }
    return static_cast<uint8_t>(block_shift);
}

}  // namespace

extern "C" {

struct ActcPrior {
    uint8_t nbits;
    uint8_t base_exp;
    uint8_t zero_aware;
    uint8_t codebook_version;
};

struct ActcEncodeMeta {
    size_t written_bytes;
    uint32_t num_exceptions;
    uint8_t nbits;
    uint8_t base_exp;
    uint8_t flags;
    uint8_t codebook_version;
    uint8_t raw_fallback;
    uint8_t overflowed;
};

const char* actc_simd_backend(void) {
    return act_codec::simd_backend_name();
}

ActcPrior actc_fit_prior_sampled(
    const uint16_t* data,
    size_t n,
    int selector,
    int fixed_nbits,
    uint8_t codebook_version,
    size_t sample_stride) {
    const uint8_t fixed = (fixed_nbits >= 1 && fixed_nbits <= 4)
        ? static_cast<uint8_t>(fixed_nbits)
        : uint8_t{0};
    const act_codec::Prior p = act_codec::fit_prior_sampled(
        data,
        n,
        parse_selector(selector),
        fixed,
        codebook_version,
        sample_stride);
    ActcPrior out;
    out.nbits = p.nbits;
    out.base_exp = p.base_exp;
    out.zero_aware = p.zero_aware ? 1 : 0;
    out.codebook_version = p.codebook_version;
    return out;
}

size_t actc_encode_with_prior(
    const uint16_t* data,
    size_t n,
    uint8_t* out,
    size_t out_cap,
    int selector,
    int block_shift,
    int num_threads,
    const ActcPrior* prior,
    int use_nt_stores,
    ActcEncodeMeta* out_meta) {
    if (out_meta != nullptr) {
        *out_meta = ActcEncodeMeta{};
    }
    if (out == nullptr || (n > 0 && data == nullptr)) {
        if (out_meta != nullptr) {
            out_meta->overflowed = 1;
        }
        return 0;
    }
    act_codec::EncodeOptions opts;
    opts.selector = parse_selector(selector);
    opts.block_shift = clamp_block_shift(block_shift);

    act_codec::Prior cpp_prior;
    const act_codec::Prior* prior_ptr = nullptr;
    if (prior != nullptr) {
        cpp_prior.nbits = prior->nbits;
        cpp_prior.base_exp = prior->base_exp;
        cpp_prior.zero_aware = prior->zero_aware != 0;
        cpp_prior.codebook_version = prior->codebook_version;
        opts.codebook_version = prior->codebook_version;
        prior_ptr = &cpp_prior;
    }

    const size_t threads = num_threads < 0 ? 0 : static_cast<size_t>(num_threads);
    const act_codec::EncodeResult res = act_codec::encode_into(
        data,
        n,
        out,
        out_cap,
        opts,
        prior_ptr,
        threads,
        use_nt_stores != 0);

    if (out_meta != nullptr) {
        out_meta->written_bytes = res.written_bytes;
        out_meta->num_exceptions = res.num_exceptions;
        out_meta->nbits = res.nbits;
        out_meta->base_exp = res.base_exp;
        out_meta->flags = res.flags;
        out_meta->codebook_version = res.codebook_version;
        out_meta->raw_fallback = res.raw_fallback ? 1 : 0;
        out_meta->overflowed = res.overflowed ? 1 : 0;
    }
    return res.overflowed ? 0 : res.written_bytes;
}

size_t actc_encode(
    const uint16_t* data,
    size_t n,
    uint8_t* out,
    size_t out_cap,
    int selector,
    int block_shift,
    int num_threads) {
    return actc_encode_with_prior(
        data,
        n,
        out,
        out_cap,
        selector,
        block_shift,
        num_threads,
        nullptr,
        0,
        nullptr);
}

size_t actc_decode_ex(
    const uint8_t* in,
    size_t in_size,
    uint16_t* out,
    size_t out_cap,
    int num_threads,
    int use_nt_stores) {
    if (in == nullptr || out == nullptr) {
        return 0;
    }
    act_codec::Header hdr;
    const size_t threads = num_threads < 0 ? 0 : static_cast<size_t>(num_threads);
    if (!act_codec::decode_into(
            in,
            in_size,
            out,
            out_cap,
            threads,
            &hdr,
            use_nt_stores != 0)) {
        return 0;
    }
    return hdr.num_elements;
}

size_t actc_decode(
    const uint8_t* in,
    size_t in_size,
    uint16_t* out,
    size_t out_cap,
    int num_threads) {
    return actc_decode_ex(in, in_size, out, out_cap, num_threads, 0);
}

}  // extern "C"
