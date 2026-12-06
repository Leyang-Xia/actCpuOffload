#include "act_codec/adacode.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {

const char* actc_simd_backend(void) {
    return act_codec::simd_backend_name();
}

size_t actc_encode(
    const uint16_t* data,
    size_t n,
    uint8_t* out,
    size_t out_cap,
    int selector,
    int block_shift,
    int num_threads) {
    if (out == nullptr || (n > 0 && data == nullptr)) {
        return 0;
    }
    act_codec::EncodeOptions opts;
    if (selector == 0) {
        opts.selector = act_codec::Selector::AdacodeTopK;
    } else if (selector == 2) {
        opts.selector = act_codec::Selector::ZeroAware;
    } else {
        opts.selector = act_codec::Selector::ContiguousOpt;
    }
    if (block_shift < 3) {
        block_shift = 3;
    } else if (block_shift > 20) {
        block_shift = 20;
    }
    opts.block_shift = static_cast<uint8_t>(block_shift);

    std::vector<uint8_t> encoded;
    const size_t threads = num_threads < 0 ? 0 : static_cast<size_t>(num_threads);
    act_codec::encode_parallel(data, n, encoded, threads, opts, nullptr);
    if (encoded.size() > out_cap) {
        return 0;
    }
    if (!encoded.empty()) {
        std::memcpy(out, encoded.data(), encoded.size());
    }
    return encoded.size();
}

size_t actc_decode(
    const uint8_t* in,
    size_t in_size,
    uint16_t* out,
    size_t out_cap,
    int num_threads) {
    if (in == nullptr || out == nullptr) {
        return 0;
    }
    std::vector<uint16_t> decoded;
    const size_t threads = num_threads < 0 ? 0 : static_cast<size_t>(num_threads);
    if (!act_codec::decode_parallel(in, in_size, decoded, threads, nullptr)) {
        return 0;
    }
    if (decoded.size() > out_cap) {
        return 0;
    }
    if (!decoded.empty()) {
        std::memcpy(out, decoded.data(), decoded.size() * sizeof(uint16_t));
    }
    return decoded.size();
}

}  // extern "C"
