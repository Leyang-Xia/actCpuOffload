#include "act_codec/adacode.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#define REQUIRE(cond)                                                                         \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__ << ": " #cond  \
                      << "\n";                                                                \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

std::vector<uint16_t> make_narrow_bf16(size_t n, uint8_t center_exp, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = rng() % 1000;
        uint8_t exp = center_exp;
        if (r < 40) exp = center_exp - 2;
        else if (r < 220) exp = center_exp - 1;
        else if (r < 680) exp = center_exp;
        else if (r < 920) exp = center_exp + 1;
        else if (r < 985) exp = center_exp + 2;
        else exp = center_exp + 6;  // rare outlier
        const uint16_t sign = static_cast<uint16_t>(rng() & 1u);
        const uint16_t mant = static_cast<uint16_t>(rng() & 0x7Fu);
        out[i] = static_cast<uint16_t>((sign << 15) | (static_cast<uint16_t>(exp) << 7) | mant);
    }
    return out;
}

void assert_roundtrip(const std::vector<uint16_t>& input, const act_codec::EncodeOptions& opts, const act_codec::Prior* prior = nullptr) {
    std::vector<uint8_t> encoded;
    act_codec::encode(input.data(), input.size(), encoded, opts, prior);

    std::vector<uint16_t> decoded_st;
    act_codec::Header hdr_st;
    REQUIRE(act_codec::decode(encoded.data(), encoded.size(), decoded_st, &hdr_st));
    REQUIRE(decoded_st == input);

    for (size_t threads : {size_t{2}, size_t{4}}) {
        std::vector<uint16_t> decoded_mt;
        act_codec::Header hdr_mt;
        REQUIRE(act_codec::decode_parallel(encoded.data(), encoded.size(), decoded_mt, threads, &hdr_mt));
        REQUIRE(decoded_mt == input);
        REQUIRE(hdr_mt.nbits == hdr_st.nbits);
        REQUIRE(hdr_mt.num_exceptions == hdr_st.num_exceptions);
    }
}

}  // namespace

int main() {
    // 1. All 65,536 possible BF16 bit patterns across modes and selectors.
    std::vector<uint16_t> all_u16(65536);
    for (uint32_t i = 0; i < 65536; ++i) {
        all_u16[i] = static_cast<uint16_t>(i);
    }
    for (auto sel : {act_codec::Selector::AdacodeTopK, act_codec::Selector::ContiguousOpt, act_codec::Selector::ZeroAware}) {
        act_codec::EncodeOptions opts;
        opts.selector = sel;
        opts.fallback_on_expansion = false;
        for (uint8_t nb = 1; nb <= 4; ++nb) {
            opts.fixed_nbits = nb;
            assert_roundtrip(all_u16, opts);
        }
        opts.fixed_nbits = 0;
        opts.fallback_on_expansion = true;
        assert_roundtrip(all_u16, opts);
    }

    // 2. Special BF16 values (+0.0, -0.0, subnormals, +-Inf, distinct NaN payloads).
    std::vector<uint16_t> specials = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F,
        0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x7FFF, 0xFFFF,
        0x3F80, 0xBF80, 0x3F00, 0xBF00,
    };
    for (uint8_t nb = 1; nb <= 4; ++nb) {
        act_codec::EncodeOptions opts;
        opts.fixed_nbits = nb;
        opts.fallback_on_expansion = false;
        assert_roundtrip(specials, opts);
    }

    // 3. Odd and boundary lengths around 8-element lanes and 1024-element blocks.
    for (size_t len : {size_t{0}, size_t{1}, size_t{3}, size_t{7}, size_t{8}, size_t{9}, size_t{15}, size_t{16}, size_t{17}, size_t{1023}, size_t{1024}, size_t{1025}, size_t{4097}}) {
        auto buf = make_narrow_bf16(len, 127, static_cast<uint32_t>(len + 17));
        act_codec::EncodeOptions opts;
        opts.selector = act_codec::Selector::ContiguousOpt;
        assert_roundtrip(buf, opts);
    }

    // 4. Historical prior reuse under distribution shift (with many unseen exceptions).
    auto step0 = make_narrow_bf16(16384, 125, 101);
    auto step_shifted = make_narrow_bf16(16384, 134, 202);
    auto prior = act_codec::fit_prior(step0.data(), step0.size(), act_codec::Selector::ContiguousOpt, 0, 7);
    act_codec::EncodeOptions reuse_opts;
    reuse_opts.fallback_on_expansion = false;
    assert_roundtrip(step_shifted, reuse_opts, &prior);

    // 5. Incompressible random buffer triggers Raw Fallback (nbits == 0).
    std::mt19937 rng(999);
    std::vector<uint16_t> noise(16384);
    for (auto& v : noise) {
        v = static_cast<uint16_t>(rng() & 0xFFFFu);
    }
    std::vector<uint8_t> noise_enc;
    act_codec::encode(noise.data(), noise.size(), noise_enc);
    std::vector<uint16_t> noise_dec;
    act_codec::Header noise_hdr;
    REQUIRE(act_codec::decode_parallel(noise_enc.data(), noise_enc.size(), noise_dec, 4, &noise_hdr));
    REQUIRE(noise_hdr.nbits == 0);
    REQUIRE(noise_dec == noise);

    // 6. Parallel decode on multi-block compressed buffer.
    auto big = make_narrow_bf16(262144, 127, 777);
    act_codec::EncodeOptions big_opts;
    big_opts.selector = act_codec::Selector::ContiguousOpt;
    assert_roundtrip(big, big_opts);

    std::cout << "test_adacode: ALL TESTS PASSED\n";
    return 0;
}
