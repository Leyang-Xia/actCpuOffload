#include "act_codec/adacode.hpp"
#include "act_codec/adacode_fp8.hpp"
#include "act_codec/fse_codec.hpp"
#include "act_codec/pivco_bf16.hpp"
#include "act_codec/pivco_fp8.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace act_codec::fse_codec;

int g_failures = 0;

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond << "\n";   \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

uint64_t fnv1a_bytes(const std::vector<uint8_t>& v) {
    uint64_t h = 14695981039346656037ULL;
    for (uint8_t b : v) {
        h ^= b;
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<uint16_t> make_bf16_gaussian(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 0.5f);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        float v = norm(rng);
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        out[i] = static_cast<uint16_t>(bits >> 16);
    }
    return out;
}

std::vector<uint8_t> make_fp8_gaussian(size_t n, Format fmt, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> norm(0.0, 0.5);
    const bool is_e4 = (fmt == Format::E4M3FN);
    const int bias = is_e4 ? 7 : 15;
    const int max_exp = is_e4 ? 15 : 30;
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        double v = norm(rng);
        uint8_t sign = (v < 0.0) ? 1u : 0u;
        double av = std::fabs(v);
        uint8_t exp = 0, mant = 0;
        if (av > 0.0) {
            int e2 = 0;
            double frac = std::frexp(av, &e2);
            int be = (e2 - 1) + bias;
            if (be <= 0) {
                exp = 0;
                mant = static_cast<uint8_t>(rng() & (is_e4 ? 7u : 3u));
            } else if (be >= max_exp) {
                exp = static_cast<uint8_t>(max_exp);
                mant = is_e4 ? 6u : 3u;
            } else {
                exp = static_cast<uint8_t>(be);
                double m = (frac * 2.0 - 1.0) * (is_e4 ? 8.0 : 4.0);
                mant = static_cast<uint8_t>(std::min<int>(is_e4 ? 7 : 3, static_cast<int>(m)));
            }
        }
        out[i] = is_e4 ? static_cast<uint8_t>((sign << 7) | ((exp & 0x0Fu) << 3) | (mant & 0x07u))
                       : static_cast<uint8_t>((sign << 7) | ((exp & 0x1Fu) << 2) | (mant & 0x03u));
    }
    return out;
}

void verify_bf16_roundtrip(const std::vector<uint16_t>& data, const EncodeOptions& opts,
                           const Prior* prior = nullptr) {
    std::vector<uint8_t> enc1, enc4;
    encode(data.data(), data.size(), enc1, opts, prior);
    encode_parallel(data.data(), data.size(), enc4, 4, opts, prior);
    CHECK(enc1 == enc4);

    std::vector<uint16_t> dec1, dec4;
    Header h1, h4;
    CHECK(decode(enc1.data(), enc1.size(), dec1, &h1, prior));
    CHECK(decode_parallel(enc4.data(), enc4.size(), dec4, 4, &h4, prior));
    CHECK(dec1 == data);
    CHECK(dec4 == data);
    CHECK(h1.num_elements == data.size());
    CHECK(h1.format == Format::BF16);

    if (!h1.external_prior()) {
        std::vector<uint16_t> dec_noprior;
        CHECK(decode(enc1.data(), enc1.size(), dec_noprior, nullptr, nullptr));
        CHECK(dec_noprior == data);
    }
}

void verify_fp8_roundtrip(const std::vector<uint8_t>& data, Format fmt, const EncodeOptions& opts,
                          const Prior* prior = nullptr) {
    std::vector<uint8_t> enc1, enc4;
    encode(data.data(), data.size(), fmt, enc1, opts, prior);
    encode_parallel(data.data(), data.size(), fmt, enc4, 4, opts, prior);
    CHECK(enc1 == enc4);

    std::vector<uint8_t> dec1, dec4;
    Header h1, h4;
    CHECK(decode(enc1.data(), enc1.size(), dec1, &h1, prior));
    CHECK(decode_parallel(enc4.data(), enc4.size(), dec4, 4, &h4, prior));
    CHECK(dec1 == data);
    CHECK(dec4 == data);
    CHECK(h1.num_elements == data.size());
    CHECK(h1.format == fmt);

    if (!h1.external_prior()) {
        std::vector<uint8_t> dec_noprior;
        CHECK(decode(enc1.data(), enc1.size(), dec_noprior, nullptr, nullptr));
        CHECK(dec_noprior == data);
    }
}

void test_boundary_lengths_and_block_sizes() {
    const size_t lengths[] = {
        0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65,
        1023, 16383, 16384, 16385, 32767, 32768, 32769, 131083
    };
    const uint32_t block_sizes[] = {0, 1, 7, 8, 65535};

    for (size_t len : lengths) {
        auto bf = make_bf16_gaussian(len, static_cast<uint32_t>(100 + len));
        auto e4 = make_fp8_gaussian(len, Format::E4M3FN, static_cast<uint32_t>(200 + len));
        auto e5 = make_fp8_gaussian(len, Format::E5M2, static_cast<uint32_t>(300 + len));

        EncodeOptions opts;
        verify_bf16_roundtrip(bf, opts);
        verify_fp8_roundtrip(e4, Format::E4M3FN, opts);
        verify_fp8_roundtrip(e5, Format::E5M2, opts);

        if (len >= 3) {
            Prior p_bf = fit_prior(bf.data(), bf.size());
            Prior p_e4 = fit_prior(e4.data(), e4.size(), Format::E4M3FN);
            Prior p_e5 = fit_prior(e5.data(), e5.size(), Format::E5M2);
            verify_bf16_roundtrip(bf, opts, &p_bf);
            verify_fp8_roundtrip(e4, Format::E4M3FN, opts, &p_e4);
            verify_fp8_roundtrip(e5, Format::E5M2, opts, &p_e5);
        }
    }

    // Custom block sizes on non-trivial lengths including tail len=1 and len=2
    for (uint32_t bs : block_sizes) {
        EncodeOptions opts;
        opts.block_size = bs;
        opts.fallback_on_expansion = false;  // exercise literal tail blocks even if expanded
        for (size_t len : {size_t(17), size_t(65), size_t(1025), size_t(1026)}) {
            auto bf = make_bf16_gaussian(len, 400 + bs + static_cast<uint32_t>(len));
            auto e4 = make_fp8_gaussian(len, Format::E4M3FN, 500 + bs + static_cast<uint32_t>(len));
            auto e5 = make_fp8_gaussian(len, Format::E5M2, 600 + bs + static_cast<uint32_t>(len));
            verify_bf16_roundtrip(bf, opts);
            verify_fp8_roundtrip(e4, Format::E4M3FN, opts);
            verify_fp8_roundtrip(e5, Format::E5M2, opts);
        }
    }
}

void test_distributions_and_special_bits() {
    const size_t n = 40000;
    EncodeOptions opts;

    // 1. All-zero
    {
        std::vector<uint16_t> bf(n, 0);
        std::vector<uint8_t> e4(n, 0), e5(n, 0);
        std::vector<uint8_t> enc;
        Header h;
        encode(bf.data(), n, enc, opts);
        std::vector<uint16_t> dec;
        CHECK(decode(enc.data(), enc.size(), dec, &h) && dec == bf && h.single_symbol());
        verify_bf16_roundtrip(bf, opts);
        verify_fp8_roundtrip(e4, Format::E4M3FN, opts);
        verify_fp8_roundtrip(e5, Format::E5M2, opts);
    }

    // 2. Single non-zero exponent with varying sign/mantissa + NaN/Inf bit patterns
    {
        std::vector<uint16_t> bf(n);
        std::vector<uint8_t> e4(n), e5(n);
        for (size_t i = 0; i < n; ++i) {
            bf[i] = static_cast<uint16_t>((0xFFu << 7) | ((i & 1u) << 15) | (i & 0x7Fu));  // Inf/NaN
            e4[i] = static_cast<uint8_t>((0x0Fu << 3) | ((i & 1u) << 7) | (i & 0x07u));  // E4M3 max/NaN
            e5[i] = static_cast<uint8_t>((0x1Fu << 2) | ((i & 1u) << 7) | (i & 0x03u));  // E5M2 Inf/NaN
        }
        verify_bf16_roundtrip(bf, opts);
        verify_fp8_roundtrip(e4, Format::E4M3FN, opts);
        verify_fp8_roundtrip(e5, Format::E5M2, opts);
    }

    // 3. Extremely skewed (low-freq -1 symbols)
    {
        std::vector<uint16_t> bf(n, static_cast<uint16_t>(127u << 7));
        bf[0] = static_cast<uint16_t>(10u << 7);
        bf[n - 1] = static_cast<uint16_t>(250u << 7);
        Prior p = fit_prior(bf.data(), n);
        CHECK(static_cast<bool>(p));
        verify_bf16_roundtrip(bf, opts, &p);

        std::vector<uint8_t> e4(n, static_cast<uint8_t>(7u << 3));
        e4[0] = static_cast<uint8_t>(0u << 3);
        e4[n - 1] = static_cast<uint8_t>(15u << 3);
        Prior pe4 = fit_prior(e4.data(), n, Format::E4M3FN);
        CHECK(static_cast<bool>(pe4));
        verify_fp8_roundtrip(e4, Format::E4M3FN, opts, &pe4);
    }

    // 4. Uniform random -> raw fallback when fallback_on_expansion=true, compressed when false
    {
        std::mt19937 rng(999);
        std::vector<uint16_t> bf(n);
        std::vector<uint8_t> e4(n), e5(n);
        for (size_t i = 0; i < n; ++i) {
            bf[i] = static_cast<uint16_t>(rng() & 0xFFFFu);
            e4[i] = static_cast<uint8_t>(rng() & 0xFFu);
            e5[i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        std::vector<uint8_t> enc;
        Header h;
        encode(bf.data(), n, enc, opts);
        std::vector<uint16_t> dec;
        CHECK(decode(enc.data(), enc.size(), dec, &h) && dec == bf && h.raw_fallback());

        EncodeOptions no_fb = opts;
        no_fb.fallback_on_expansion = false;
        verify_bf16_roundtrip(bf, no_fb);
        verify_fp8_roundtrip(e4, Format::E4M3FN, no_fb);
        verify_fp8_roundtrip(e5, Format::E5M2, no_fb);
    }

    // 5. All exponents present (256 for BF16, 16 for E4M3, 32 for E5M2) -> all_covered fast path
    {
        std::vector<uint16_t> bf(n);
        std::vector<uint8_t> e4(n), e5(n);
        for (size_t i = 0; i < n; ++i) {
            uint8_t eb = (i < 256) ? static_cast<uint8_t>(i) : static_cast<uint8_t>(127);
            bf[i] = static_cast<uint16_t>((uint16_t(eb) << 7) | (i & 0x7Fu));
            uint8_t ee4 = (i < 16) ? static_cast<uint8_t>(i) : 7u;
            e4[i] = static_cast<uint8_t>((ee4 << 3) | (i & 7u));
            uint8_t ee5 = (i < 32) ? static_cast<uint8_t>(i) : 15u;
            e5[i] = static_cast<uint8_t>((ee5 << 2) | (i & 3u));
        }
        Prior p_bf = fit_prior(bf.data(), n);
        Prior p_e4 = fit_prior(e4.data(), n, Format::E4M3FN);
        Prior p_e5 = fit_prior(e5.data(), n, Format::E5M2);
        verify_bf16_roundtrip(bf, opts, &p_bf);
        verify_fp8_roundtrip(e4, Format::E4M3FN, opts, &p_e4);
        verify_fp8_roundtrip(e5, Format::E5M2, opts, &p_e5);
    }
}

void test_prior_semantics_and_external_prior() {
    const size_t n = 40000;
    EncodeOptions opts;

    // Cross-distribution prior: unseen symbol triggers fallback to online (byte-exact with online)
    {
        std::vector<uint16_t> train(n), test_in(n);
        for (size_t i = 0; i < n; ++i) {
            uint8_t e = static_cast<uint8_t>(120 + (i % 5));
            train[i] = static_cast<uint16_t>((uint16_t(e) << 7) | (i & 0x7Fu));
            test_in[i] = train[i];
        }
        test_in[n / 2] = static_cast<uint16_t>((200u << 7) | 3u);  // unseen exp=200

        Prior p = fit_prior(train.data(), n);
        std::vector<uint8_t> enc_online, enc_reuse;
        encode(test_in.data(), n, enc_online, opts, nullptr);
        encode(test_in.data(), n, enc_reuse, opts, &p);
        CHECK(enc_online == enc_reuse);

        // External prior on unseen symbol also falls back to inline online and decodes without prior
        EncodeOptions ext_opts = opts;
        ext_opts.external_prior = true;
        std::vector<uint8_t> enc_ext_fb;
        encode(test_in.data(), n, enc_ext_fb, ext_opts, &p);
        CHECK(enc_ext_fb == enc_online);
        std::vector<uint16_t> dec;
        Header h;
        CHECK(decode(enc_ext_fb.data(), enc_ext_fb.size(), dec, &h, nullptr));
        CHECK(!h.external_prior() && dec == test_in);
    }

    // External prior hit, missing prior, wrong prior, format mismatch, empty prior
    {
        auto bf = make_bf16_gaussian(n, 777);
        auto e4 = make_fp8_gaussian(n, Format::E4M3FN, 778);
        auto e5 = make_fp8_gaussian(n, Format::E5M2, 779);

        Prior p_bf = fit_prior(bf.data(), n);
        Prior p_bf2 = fit_prior(make_bf16_gaussian(n, 888).data(), n);
        Prior p_e4 = fit_prior(e4.data(), n, Format::E4M3FN);
        Prior p_e5 = fit_prior(e5.data(), n, Format::E5M2);
        Prior p_empty;

        // Format mismatch and empty prior fall back cleanly to online
        std::vector<uint8_t> enc_on, enc_mm, enc_em;
        encode(e4.data(), n, Format::E4M3FN, enc_on, opts, nullptr);
        encode(e4.data(), n, Format::E4M3FN, enc_mm, opts, &p_e5);
        encode(e4.data(), n, Format::E4M3FN, enc_em, opts, &p_empty);
        CHECK(enc_on == enc_mm);
        CHECK(enc_on == enc_em);

        // External prior hit
        EncodeOptions ext = opts;
        ext.external_prior = true;
        std::vector<uint8_t> enc_inl, enc_ext;
        encode(bf.data(), n, enc_inl, opts, &p_bf);
        encode(bf.data(), n, enc_ext, ext, &p_bf);
        CHECK(enc_ext.size() < enc_inl.size());

        std::vector<uint16_t> dec;
        Header h;
        CHECK(decode(enc_ext.data(), enc_ext.size(), dec, &h, &p_bf) && h.external_prior() && dec == bf);
        CHECK(!decode(enc_ext.data(), enc_ext.size(), dec, nullptr, nullptr));
        CHECK(!decode(enc_ext.data(), enc_ext.size(), dec, nullptr, &p_empty));
        CHECK(!decode(enc_ext.data(), enc_ext.size(), dec, nullptr, &p_e4));
        CHECK(!decode(enc_ext.data(), enc_ext.size(), dec, nullptr, &p_bf2));

        // Inline reuse stream decoded with wrong prior still succeeds (falls back to inline NCount)
        CHECK(decode(enc_inl.data(), enc_inl.size(), dec, nullptr, &p_bf2) && dec == bf);
    }
}

void test_table_log_overrides() {
    auto bf = make_bf16_gaussian(32768, 1234);
    auto e4 = make_fp8_gaussian(32768, Format::E4M3FN, 1235);

    for (uint8_t tl = 5; tl <= 12; ++tl) {
        EncodeOptions opts;
        opts.table_log = tl;
        Prior pb = fit_prior(bf.data(), bf.size(), tl);
        Prior pe = fit_prior(e4.data(), e4.size(), Format::E4M3FN, tl);
        CHECK(static_cast<bool>(pb));
        CHECK(static_cast<bool>(pe));
        verify_bf16_roundtrip(bf, opts, &pb);
        verify_fp8_roundtrip(e4, Format::E4M3FN, opts, &pe);
    }

    // Invalid table_log clears output / returns empty prior
    for (uint8_t bad_tl : {uint8_t(1), uint8_t(4), uint8_t(13), uint8_t(255)}) {
        EncodeOptions opts;
        opts.table_log = bad_tl;
        std::vector<uint8_t> out = {1, 2, 3};
        encode(bf.data(), bf.size(), out, opts);
        CHECK(out.empty());
        CHECK(!static_cast<bool>(fit_prior(bf.data(), bf.size(), bad_tl)));
    }
}

void test_corrupt_streams() {
    auto bf = make_bf16_gaussian(4096, 4321);
    auto e4 = make_fp8_gaussian(4096, Format::E4M3FN, 4322);
    std::vector<uint8_t> enc_bf, enc_e4;
    encode(bf.data(), bf.size(), enc_bf);
    encode(e4.data(), e4.size(), Format::E4M3FN, enc_e4);

    std::vector<uint16_t> dec_bf;
    std::vector<uint8_t> dec_fp8;

    // Wrong overload
    CHECK(!decode(enc_bf.data(), enc_bf.size(), dec_fp8));
    CHECK(!decode(enc_e4.data(), enc_e4.size(), dec_bf));

    // Truncations
    for (size_t trunc : {size_t(0), size_t(1), size_t(19), size_t(20), size_t(21), enc_bf.size() - 1}) {
        CHECK(!decode(enc_bf.data(), trunc, dec_bf));
    }

    // Trailing byte
    {
        auto bad = enc_bf;
        bad.push_back(0);
        CHECK(!decode(bad.data(), bad.size(), dec_bf));
    }

    // Bad magic / version / flags
    {
        auto bad = enc_bf;
        bad[0] = 'X';
        CHECK(!decode(bad.data(), bad.size(), dec_bf));
    }
    {
        auto bad = enc_bf;
        bad[4] = 2;
        CHECK(!decode(bad.data(), bad.size(), dec_bf));
    }
    for (uint8_t bad_flags : {uint8_t(3), uint8_t(5), uint8_t(6), uint8_t(7), uint8_t(8), uint8_t(0xFF)}) {
        auto bad = enc_bf;
        bad[6] = bad_flags;
        CHECK(!decode(bad.data(), bad.size(), dec_bf));
    }

    // Corrupt ncount_len == 0 and corrupt NCount bytes
    {
        auto bad = enc_bf;
        bad[20] = 0;
        bad[21] = 0;
        CHECK(!decode(bad.data(), bad.size(), dec_bf));
    }
    {
        auto bad = enc_bf;
        bad[22] ^= 0xFFu;
        bad[23] ^= 0xFFu;
        CHECK(!decode(bad.data(), bad.size(), dec_bf));
    }

    // Oversized block_size
    {
        auto bad = enc_bf;
        bad[12] = 0; bad[13] = 0; bad[14] = 1; bad[15] = 0;  // 65536 > 65535
        CHECK(!decode(bad.data(), bad.size(), dec_bf));
    }

    // Out-of-range FP8 literal exponent (>= 16 for E4M3)
    {
        EncodeOptions opts;
        opts.block_size = 8;
        opts.fallback_on_expansion = false;
        auto e4_9 = make_fp8_gaussian(9, Format::E4M3FN, 555);
        std::vector<uint8_t> enc;
        encode(e4_9.data(), e4_9.size(), Format::E4M3FN, enc, opts);
        // Last byte is the 1-element literal exponent of block 1
        enc.back() = 16;  // invalid E4M3 exponent
        CHECK(!decode(enc.data(), enc.size(), dec_fp8));
    }
}

void test_three_codecs_coexist() {
    auto bf = make_bf16_gaussian(32768, 2026);
    auto e4 = make_fp8_gaussian(32768, Format::E4M3FN, 2027);

    std::vector<uint8_t> enc_ada, enc_piv, enc_fse;
    std::vector<uint16_t> dec_ada, dec_piv, dec_fse;

    act_codec::encode(bf.data(), bf.size(), enc_ada);
    CHECK(act_codec::decode(enc_ada.data(), enc_ada.size(), dec_ada) && dec_ada == bf);

    act_codec::pivco_bf16::encode(bf.data(), bf.size(), enc_piv);
    CHECK(act_codec::pivco_bf16::decode(enc_piv.data(), enc_piv.size(), dec_piv) && dec_piv == bf);

    act_codec::fse_codec::encode(bf.data(), bf.size(), enc_fse);
    CHECK(act_codec::fse_codec::decode(enc_fse.data(), enc_fse.size(), dec_fse) && dec_fse == bf);

    std::vector<uint8_t> enc_e4_a, enc_e4_p, enc_e4_f;
    std::vector<uint8_t> dec_e4_a, dec_e4_p, dec_e4_f;
    act_codec::adacode_fp8::encode(e4.data(), e4.size(), act_codec::adacode_fp8::Format::E4M3FN, enc_e4_a);
    CHECK(act_codec::adacode_fp8::decode(enc_e4_a.data(), enc_e4_a.size(), dec_e4_a) && dec_e4_a == e4);

    act_codec::pivco_fp8::encode(e4.data(), e4.size(), act_codec::pivco_fp8::Format::E4M3FN, enc_e4_p);
    CHECK(act_codec::pivco_fp8::decode(enc_e4_p.data(), enc_e4_p.size(), dec_e4_p) && dec_e4_p == e4);

    act_codec::fse_codec::encode(e4.data(), e4.size(), Format::E4M3FN, enc_e4_f);
    CHECK(act_codec::fse_codec::decode(enc_e4_f.data(), enc_e4_f.size(), dec_e4_f) && dec_e4_f == e4);
}

void dump_determinism_hashes() {
    auto bf = make_bf16_gaussian(65537, 31415);
    auto e4 = make_fp8_gaussian(65537, Format::E4M3FN, 31416);
    auto e5 = make_fp8_gaussian(65537, Format::E5M2, 31417);
    std::vector<uint8_t> enc;
    encode(bf.data(), bf.size(), enc);
    std::cout << "HASH_BF16=" << enc.size() << ":" << std::hex << fnv1a_bytes(enc) << std::dec << "\n";
    encode(e4.data(), e4.size(), Format::E4M3FN, enc);
    std::cout << "HASH_E4M3=" << enc.size() << ":" << std::hex << fnv1a_bytes(enc) << std::dec << "\n";
    encode(e5.data(), e5.size(), Format::E5M2, enc);
    std::cout << "HASH_E5M2=" << enc.size() << ":" << std::hex << fnv1a_bytes(enc) << std::dec << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--dump-hashes") {
        dump_determinism_hashes();
        return 0;
    }
    test_boundary_lengths_and_block_sizes();
    test_distributions_and_special_bits();
    test_prior_semantics_and_external_prior();
    test_table_log_overrides();
    test_corrupt_streams();
    test_three_codecs_coexist();

    if (g_failures > 0) {
        std::cerr << "test_fse_codecs FAILED with " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "test_fse_codecs PASSED\n";
    return 0;
}
