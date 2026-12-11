#include "act_codec/adacode.hpp"
#include "../bench/adacode_baseline.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <thread>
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

act_codec_baseline::Selector to_base_selector(act_codec::Selector s) {
    switch (s) {
        case act_codec::Selector::AdacodeTopK: return act_codec_baseline::Selector::AdacodeTopK;
        case act_codec::Selector::ContiguousOpt: return act_codec_baseline::Selector::ContiguousOpt;
        case act_codec::Selector::ZeroAware: return act_codec_baseline::Selector::ZeroAware;
    }
    return act_codec_baseline::Selector::ContiguousOpt;
}

std::vector<uint16_t> make_narrow_bf16(size_t n, uint8_t center_exp, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = rng() % 1000;
        uint8_t exp = center_exp;
        if (r < 40) exp = static_cast<uint8_t>(center_exp - 2);
        else if (r < 220) exp = static_cast<uint8_t>(center_exp - 1);
        else if (r < 680) exp = center_exp;
        else if (r < 920) exp = static_cast<uint8_t>(center_exp + 1);
        else if (r < 985) exp = static_cast<uint8_t>(center_exp + 2);
        else exp = static_cast<uint8_t>(center_exp + 6);
        const uint16_t sign = static_cast<uint16_t>(rng() & 1u);
        const uint16_t mant = static_cast<uint16_t>(rng() & 0x7Fu);
        out[i] = static_cast<uint16_t>((sign << 15) | (static_cast<uint16_t>(exp) << 7) | mant);
    }
    return out;
}

std::vector<uint16_t> make_relu_bf16(size_t n, uint32_t zero_permille, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = rng() % 1000;
        if (r < zero_permille) {
            out[i] = (r % 11 == 0) ? 0x8000u : 0x0000u;
            continue;
        }
        const uint8_t exp = static_cast<uint8_t>(122 + (r % 6));
        const uint16_t mant = static_cast<uint16_t>(rng() & 0x7Fu);
        out[i] = static_cast<uint16_t>((static_cast<uint16_t>(exp) << 7) | mant);
    }
    return out;
}

void assert_roundtrip_and_equiv(
    const std::vector<uint16_t>& input,
    const act_codec::EncodeOptions& opts,
    const act_codec::Prior* prior = nullptr) {
    act_codec_baseline::EncodeOptions bopts;
    bopts.selector = to_base_selector(opts.selector);
    bopts.fixed_nbits = opts.fixed_nbits;
    bopts.block_shift = opts.block_shift;
    bopts.fallback_on_expansion = opts.fallback_on_expansion;
    bopts.codebook_version = opts.codebook_version;

    act_codec_baseline::Prior bprior;
    const act_codec_baseline::Prior* bprior_ptr = nullptr;
    if (prior != nullptr) {
        bprior.nbits = prior->nbits;
        bprior.base_exp = prior->base_exp;
        bprior.zero_aware = prior->zero_aware;
        bprior.codebook_version = prior->codebook_version;
        bprior_ptr = &bprior;
    }

    std::vector<uint8_t> encoded_base;
    act_codec_baseline::encode(input.data(), input.size(), encoded_base, bopts, bprior_ptr);

    std::vector<uint8_t> encoded;
    act_codec::encode(input.data(), input.size(), encoded, opts, prior);
    REQUIRE(encoded == encoded_base);

    for (size_t threads : {size_t{2}, size_t{4}}) {
        std::vector<uint8_t> encoded_mt;
        act_codec::encode_parallel(input.data(), input.size(), encoded_mt, threads, opts, prior);
        REQUIRE(encoded_mt == encoded_base);
    }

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
            assert_roundtrip_and_equiv(all_u16, opts);
        }
        opts.fixed_nbits = 0;
        opts.fallback_on_expansion = true;
        assert_roundtrip_and_equiv(all_u16, opts);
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
        assert_roundtrip_and_equiv(specials, opts);
    }

    // 3. Odd and boundary lengths around 8-element lanes, 16/32/64-element SIMD chunks, and blocks.
    for (size_t len : {size_t{0}, size_t{1}, size_t{3}, size_t{7}, size_t{8}, size_t{9}, size_t{15}, size_t{16}, size_t{17}, size_t{31}, size_t{32}, size_t{33}, size_t{47}, size_t{48}, size_t{49}, size_t{63}, size_t{64}, size_t{65}, size_t{1023}, size_t{1024}, size_t{1025}, size_t{4097}, size_t{16399}}) {
        auto buf = make_narrow_bf16(len, 127, static_cast<uint32_t>(len + 17));
        act_codec::EncodeOptions opts;
        opts.selector = act_codec::Selector::ContiguousOpt;
        assert_roundtrip_and_equiv(buf, opts);
    }

    // 4. Degenerate base_exp boundary priors (0, 1, 250, 254, 255) & small block_shift (3, 4, 5, 6).
    for (uint8_t bshift : {uint8_t{3}, uint8_t{4}, uint8_t{5}, uint8_t{6}, uint8_t{10}}) {
        for (uint8_t base_exp : {uint8_t{0}, uint8_t{1}, uint8_t{250}, uint8_t{254}, uint8_t{255}}) {
            for (bool za : {false, true}) {
                for (uint8_t nb = 1; nb <= 4; ++nb) {
                    act_codec::Prior p;
                    p.nbits = nb;
                    p.base_exp = base_exp;
                    p.zero_aware = za;
                    p.codebook_version = 3;
                    act_codec::EncodeOptions opts;
                    opts.block_shift = bshift;
                    opts.fallback_on_expansion = false;
                    assert_roundtrip_and_equiv(all_u16, opts, &p);
                }
            }
        }
    }

    // 5. ReLU sparse bimodal distributions (52% zero and 96.3% zero) across all selectors.
    for (uint32_t zperm : {520u, 963u}) {
        auto relu = make_relu_bf16(32777, zperm, 42 + zperm);
        for (auto sel : {act_codec::Selector::AdacodeTopK, act_codec::Selector::ContiguousOpt, act_codec::Selector::ZeroAware}) {
            act_codec::EncodeOptions opts;
            opts.selector = sel;
            assert_roundtrip_and_equiv(relu, opts);
        }
    }

    // 6. Historical prior reuse under distribution shift (with many unseen exceptions + expansion abort).
    auto step0 = make_narrow_bf16(16384, 125, 101);
    auto step_shifted = make_narrow_bf16(16384, 134, 202);
    auto prior = act_codec::fit_prior(step0.data(), step0.size(), act_codec::Selector::ContiguousOpt, 0, 7);
    act_codec::EncodeOptions reuse_opts;
    reuse_opts.fallback_on_expansion = false;
    assert_roundtrip_and_equiv(step_shifted, reuse_opts, &prior);
    reuse_opts.fallback_on_expansion = true;
    assert_roundtrip_and_equiv(step_shifted, reuse_opts, &prior);

    // 7. Incompressible random buffer triggers Raw Fallback (nbits == 0).
    std::mt19937 rng(999);
    std::vector<uint16_t> noise(16384);
    for (auto& v : noise) {
        v = static_cast<uint16_t>(rng() & 0xFFFFu);
    }
    act_codec::EncodeOptions noise_opts;
    assert_roundtrip_and_equiv(noise, noise_opts);
    std::vector<uint8_t> noise_enc;
    act_codec::encode(noise.data(), noise.size(), noise_enc);
    std::vector<uint16_t> noise_dec;
    act_codec::Header noise_hdr;
    REQUIRE(act_codec::decode_parallel(noise_enc.data(), noise_enc.size(), noise_dec, 4, &noise_hdr));
    REQUIRE(noise_hdr.nbits == 0);
    REQUIRE(noise_dec == noise);

    // 8. Multi-block compressed buffer & reused output vector across shrinking/growing calls.
    auto big = make_narrow_bf16(262144, 127, 777);
    act_codec::EncodeOptions big_opts;
    big_opts.selector = act_codec::Selector::ContiguousOpt;
    assert_roundtrip_and_equiv(big, big_opts);

    std::vector<uint8_t> reused_enc;
    std::vector<uint16_t> reused_dec;
    act_codec::encode(big.data(), big.size(), reused_enc, big_opts);
    REQUIRE(act_codec::decode(reused_enc.data(), reused_enc.size(), reused_dec));
    REQUIRE(reused_dec == big);
    act_codec::encode(specials.data(), specials.size(), reused_enc, reuse_opts);
    REQUIRE(act_codec::decode(reused_enc.data(), reused_enc.size(), reused_dec));
    REQUIRE(reused_dec == specials);
    act_codec::encode(big.data(), big.size(), reused_enc, big_opts);
    REQUIRE(act_codec::decode(reused_enc.data(), reused_enc.size(), reused_dec));
    REQUIRE(reused_dec == big);

    // 9. Corrupted / truncated payloads fail cleanly without crash.
    std::vector<uint16_t> bad_out;
    REQUIRE(!act_codec::decode(reused_enc.data(), 8, bad_out));
    REQUIRE(!act_codec::decode(reused_enc.data(), reused_enc.size() - 1, bad_out));
    auto bad_hdr = reused_enc;
    bad_hdr[0] = 'X';
    REQUIRE(!act_codec::decode(bad_hdr.data(), bad_hdr.size(), bad_out));

    // 10. Zero-exception fast path (including invalid code=0 injection) & 100%-exception worst case.
    constexpr size_t kZeroExcN = 4097;
    std::vector<uint16_t> zero_exc_single(kZeroExcN);
    std::vector<uint16_t> zero_exc_dual(kZeroExcN);
    for (size_t i = 0; i < kZeroExcN; ++i) {
        const uint16_t sm = static_cast<uint16_t>(((i & 1u) << 15) | ((i * 13u) & 0x7Fu));
        zero_exc_single[i] = static_cast<uint16_t>(sm | (uint16_t{127} << 7));
        const uint16_t exp = static_cast<uint16_t>((i % 2 == 0) ? 126u : 127u);
        zero_exc_dual[i] = static_cast<uint16_t>(sm | (exp << 7));
    }
    for (bool za : {false, true}) {
        for (uint8_t nb = 1; nb <= 4; ++nb) {
            if (za && nb < 2) continue;
            const auto& zbuf = (nb == 1) ? zero_exc_single : zero_exc_dual;
            act_codec::Prior p;
            p.nbits = nb;
            p.base_exp = (nb == 1) ? 127 : 126;
            p.zero_aware = za;
            act_codec::EncodeOptions opts;
            opts.fallback_on_expansion = false;
            assert_roundtrip_and_equiv(zbuf, opts, &p);

            std::vector<uint8_t> enc;
            act_codec::encode(zbuf.data(), zbuf.size(), enc, opts, &p);
            std::vector<uint16_t> dec;
            act_codec::Header hdr;
            REQUIRE(act_codec::decode(enc.data(), enc.size(), dec, &hdr));
            REQUIRE(hdr.num_exceptions == 0);

            // Corrupt first packed exponent byte to 0 (injects code=0 in a 0-exception block).
            enc[act_codec::kAdacHeaderSize + kZeroExcN] = 0;
            REQUIRE(!act_codec::decode(enc.data(), enc.size(), bad_out));
            REQUIRE(!act_codec::decode_parallel(enc.data(), enc.size(), bad_out, 2));
        }
    }

    constexpr size_t kAllExcN = 1025;
    std::vector<uint16_t> all_exc_buf(kAllExcN);
    for (size_t i = 0; i < kAllExcN; ++i) {
        const uint16_t sm = static_cast<uint16_t>(((i & 1u) << 15) | ((i * 7u) & 0x7Fu));
        all_exc_buf[i] = static_cast<uint16_t>(sm | (uint16_t{200} << 7));
    }
    for (bool za : {false, true}) {
        for (uint8_t nb = 1; nb <= 4; ++nb) {
            if (za && nb < 2) continue;
            act_codec::Prior p;
            p.nbits = nb;
            p.base_exp = 100;
            p.zero_aware = za;
            act_codec::EncodeOptions opts;
            opts.fallback_on_expansion = false;
            assert_roundtrip_and_equiv(all_exc_buf, opts, &p);

            std::vector<uint8_t> enc;
            act_codec::encode(all_exc_buf.data(), all_exc_buf.size(), enc, opts, &p);
            std::vector<uint16_t> dec;
            act_codec::Header hdr;
            REQUIRE(act_codec::decode(enc.data(), enc.size(), dec, &hdr));
            REQUIRE(hdr.num_exceptions == kAllExcN);
        }
    }

    {
        constexpr size_t kConcurrentThreads = 4;
        constexpr size_t kConcurrentIters = 16;
        constexpr size_t kConcurrentN = 8192;
        std::atomic<bool> ok{true};
        std::vector<std::thread> threads;
        threads.reserve(kConcurrentThreads);
        for (size_t t = 0; t < kConcurrentThreads; ++t) {
            threads.emplace_back([t, &ok]() {
                for (size_t iter = 0; iter < kConcurrentIters; ++iter) {
                    const uint32_t seed = static_cast<uint32_t>(1000u + t * 100u + iter);
                    const auto src = make_narrow_bf16(kConcurrentN, static_cast<uint8_t>(125 + (t % 3)), seed);
                    act_codec::EncodeOptions opts;
                    opts.selector = act_codec::Selector::ContiguousOpt;
                    std::vector<uint8_t> enc;
                    act_codec::encode_parallel(src.data(), src.size(), enc, 2, opts, nullptr);
                    std::vector<uint16_t> dec;
                    if (!act_codec::decode_parallel(enc.data(), enc.size(), dec, 2, nullptr) || dec != src) {
                        ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        REQUIRE(ok.load(std::memory_order_acquire));
    }

    // 11. Phase 0 direct-pointer zero-copy encode_into / decode_into, sampled prior, and bounds safety.
    {
        constexpr size_t kLargeN = 262144;
        const auto buf = make_narrow_bf16(kLargeN, 126, 4242);
        const auto full_prior = act_codec::fit_prior(buf.data(), buf.size(), act_codec::Selector::ContiguousOpt);
        const auto sampled_prior = act_codec::fit_prior_sampled(
            buf.data(), buf.size(), act_codec::Selector::ContiguousOpt, 0, 1, 32);
        REQUIRE(sampled_prior.nbits == full_prior.nbits);
        REQUIRE(std::abs(static_cast<int>(sampled_prior.base_exp) - static_cast<int>(full_prior.base_exp)) <= 1);

        std::vector<uint8_t> vec_enc;
        act_codec::EncodeOptions opts;
        opts.selector = act_codec::Selector::ContiguousOpt;
        act_codec::encode(buf.data(), buf.size(), vec_enc, opts, &full_prior);

        std::vector<uint8_t> direct_enc(act_codec::encoded_max_size(buf.size()));
        const auto er = act_codec::encode_into(
            buf.data(), buf.size(), direct_enc.data(), direct_enc.size(), opts, &full_prior, 1, true);
        REQUIRE(!er.overflowed);
        REQUIRE(!er.raw_fallback);
        REQUIRE(er.written_bytes == vec_enc.size());
        direct_enc.resize(er.written_bytes);
        REQUIRE(direct_enc == vec_enc);

        // Tight capacity just 1 byte short must report overflowed without touching past capacity.
        std::vector<uint8_t> tight_enc(vec_enc.size() - 1, 0xAA);
        const auto ov = act_codec::encode_into(
            buf.data(), buf.size(), tight_enc.data(), tight_enc.size(), opts, &full_prior, 1, false);
        REQUIRE(ov.overflowed);
        REQUIRE(!ov.raw_fallback);

        // Direct decode_into matches bit-exact for both 1T and MT + NT stores.
        for (size_t thr : {size_t{1}, size_t{4}}) {
            std::vector<uint16_t> direct_dec(kLargeN, 0);
            act_codec::Header hdr;
            REQUIRE(act_codec::decode_into(
                direct_enc.data(), direct_enc.size(), direct_dec.data(), direct_dec.size(), thr, &hdr, true));
            REQUIRE(direct_dec == buf);
            REQUIRE(hdr.num_elements == kLargeN);
        }

        // n > UINT32_MAX must cleanly reject with overflowed=true (never silent truncate).
        const auto huge = act_codec::encode_into(
            buf.data(), size_t{1} << 33, direct_enc.data(), direct_enc.size(), opts, &full_prior, 1, false);
        REQUIRE(huge.overflowed);

        // Multi-threaded early-stop on incompressible noise produces identical RAW payload as baseline.
        std::mt19937 rng2(555);
        std::vector<uint16_t> big_noise(131072);
        for (auto& v : big_noise) v = static_cast<uint16_t>(rng2() & 0xFFFFu);
        std::vector<uint8_t> noise_base, noise_mt;
        act_codec_baseline::encode(big_noise.data(), big_noise.size(), noise_base);
        act_codec::encode_parallel(big_noise.data(), big_noise.size(), noise_mt, 4);
        REQUIRE(noise_mt == noise_base);
    }

    std::cout << "test_adacode: ALL TESTS PASSED (SIMD=" << act_codec::simd_backend_name()
              << ", byte-for-byte baseline equivalence)\n";
    return 0;
}
