#include "act_codec/pivco_bf16.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <atomic>
#include <thread>
#include <vector>

#define REQUIRE(cond) \
    do { \
        if (!(cond)) { \
            std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
            std::exit(1); \
        } \
    } while (0)

namespace {
using namespace act_codec::pivco_bf16;

void check_roundtrip(const std::vector<uint16_t>& input,
                     const EncodeOptions& opts = EncodeOptions{},
                     const Prior* prior = nullptr,
                     size_t threads = 1) {
    std::vector<uint8_t> encoded;
    if (threads <= 1) encode(input.data(), input.size(), encoded, opts, prior);
    else encode_parallel(input.data(), input.size(), encoded, threads, opts, prior);
    REQUIRE(!encoded.empty());
    std::vector<uint16_t> decoded;
    Header hdr{};
    bool ok = (threads <= 1)
                  ? decode(encoded.data(), encoded.size(), decoded, &hdr)
                  : decode_parallel(encoded.data(), encoded.size(), decoded, threads, &hdr);
    REQUIRE(ok);
    REQUIRE(hdr.num_elements == input.size());
    REQUIRE(decoded == input);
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
        } else {
            const uint8_t exp = static_cast<uint8_t>(124 + (rng() % 7));
            const uint16_t mant = static_cast<uint16_t>(rng() & 0x7Fu);
            out[i] = static_cast<uint16_t>((static_cast<uint16_t>(exp) << 7) | mant);
        }
    }
    return out;
}

void test_empty_and_tiny() {
    check_roundtrip({});
    for (size_t n : {size_t{1}, size_t{2}, size_t{3}, size_t{7}, size_t{15}, size_t{16}, size_t{17},
                     size_t{31}, size_t{32}, size_t{33}}) {
        auto data = make_narrow_bf16(n, 127, static_cast<uint32_t>(100 + n));
        EncodeOptions opts_fb; opts_fb.fallback_on_expansion = true;
        check_roundtrip(data, opts_fb);
        EncodeOptions opts_nofb; opts_nofb.fallback_on_expansion = false;
        check_roundtrip(data, opts_nofb);
    }
}

void test_all_65536_bf16_patterns() {
    std::vector<uint16_t> all(65536);
    for (uint32_t i = 0; i < 65536; ++i) all[i] = static_cast<uint16_t>(i);
    EncodeOptions opts_nofb; opts_nofb.fallback_on_expansion = false; opts_nofb.block_size = 16384;
    check_roundtrip(all, opts_nofb, nullptr, 1);
    check_roundtrip(all, opts_nofb, nullptr, 4);
    EncodeOptions opts_fb; opts_fb.fallback_on_expansion = true;
    check_roundtrip(all, opts_fb, nullptr, 1);
}

void test_special_bf16_values() {
    const std::vector<uint16_t> specials = {
        0x0000u, 0x8000u, 0x0001u, 0x007Fu, 0x8001u, 0x807Fu, 0x0080u, 0x8080u,
        0x3F80u, 0xBF80u, 0x7F7Fu, 0xFF7Fu, 0x7F80u, 0xFF80u, 0x7F81u, 0x7FC0u,
        0x7FFFu, 0xFF81u, 0xFFC0u, 0xFFFFu};
    std::vector<uint16_t> buf;
    buf.reserve(specials.size() * 257 + 13);
    for (size_t r = 0; r < 257; ++r) buf.insert(buf.end(), specials.begin(), specials.end());
    for (size_t i = 0; i < 13; ++i) buf.push_back(specials[i]);
    EncodeOptions opts; opts.fallback_on_expansion = false; opts.block_size = 1024;
    check_roundtrip(buf, opts, nullptr, 1);
    check_roundtrip(buf, opts, nullptr, 4);
}

void test_single_symbol_fast_path() {
    std::vector<uint16_t> subnormals(4099);
    for (size_t i = 0; i < subnormals.size(); ++i) {
        subnormals[i] = static_cast<uint16_t>(((i & 1u) << 15) | (i & 0x7Fu));
    }
    std::vector<uint8_t> enc;
    encode(subnormals.data(), subnormals.size(), enc);
    std::vector<uint16_t> dec;
    Header hdr{};
    REQUIRE(decode(enc.data(), enc.size(), dec, &hdr));
    REQUIRE(hdr.single_symbol());
    REQUIRE(hdr.single_exp == 0);
    REQUIRE(dec == subnormals);
    REQUIRE(compression_rate_percent(subnormals.size() * 2, enc.size()) > 49.0);

    std::vector<uint16_t> inf_nan(2051);
    for (size_t i = 0; i < inf_nan.size(); ++i) {
        inf_nan[i] = static_cast<uint16_t>(((i & 1u) << 15) | (0xFFu << 7) | (i & 0x7Fu));
    }
    encode(inf_nan.data(), inf_nan.size(), enc);
    REQUIRE(decode(enc.data(), enc.size(), dec, &hdr));
    REQUIRE(hdr.single_symbol());
    REQUIRE(hdr.single_exp == 0xFFu);
    REQUIRE(dec == inf_nan);
}

void test_parallel_and_block_sizes() {
    auto data = make_relu_bf16(70003, 500, 42);
    for (uint32_t bs : {uint32_t{64}, uint32_t{1024}, uint32_t{16384}, uint32_t{65535}}) {
        EncodeOptions opts; opts.block_size = bs; opts.fallback_on_expansion = false;
        std::vector<uint8_t> enc_st, enc_mt;
        encode(data.data(), data.size(), enc_st, opts);
        encode_parallel(data.data(), data.size(), enc_mt, 4, opts);
        REQUIRE(enc_st == enc_mt);
        std::vector<uint16_t> dec_st, dec_mt;
        REQUIRE(decode(enc_st.data(), enc_st.size(), dec_st));
        REQUIRE(decode_parallel(enc_mt.data(), enc_mt.size(), dec_mt, 4));
        REQUIRE(dec_st == data);
        REQUIRE(dec_mt == data);
    }
}

void test_prior_and_stale_prior() {
    auto train = make_narrow_bf16(32768, 127, 7);
    Prior p = fit_prior(train.data(), train.size());
    REQUIRE(p.num_symbols >= 2);
    check_roundtrip(train, EncodeOptions{}, &p, 1);
    auto shifted = train;
    shifted[0] = 0x7F80u;
    shifted[shifted.size() - 1] = 0xFF81u;
    check_roundtrip(shifted, EncodeOptions{}, &p, 1);
}

void test_simd_vs_scalar_consistency() {
    const std::string startup_backend = pivco_prims_backend_name();
    auto data = make_narrow_bf16(50005, 126, 2026);
    EncodeOptions opts; opts.fallback_on_expansion = false; opts.block_size = 16384;
    std::vector<uint8_t> enc_default;
    encode(data.data(), data.size(), enc_default, opts);

    REQUIRE(select_pivco_prims_backend("scalar"));
    REQUIRE(std::string(pivco_prims_backend_name()) == "scalar");
    std::vector<uint8_t> enc_scalar;
    encode(data.data(), data.size(), enc_scalar, opts);
    REQUIRE(enc_default == enc_scalar);

    std::vector<uint16_t> dec_by_scalar;
    REQUIRE(decode(enc_default.data(), enc_default.size(), dec_by_scalar));
    REQUIRE(dec_by_scalar == data);

    REQUIRE(select_pivco_prims_backend(nullptr));
    REQUIRE(std::string(pivco_prims_backend_name()) == startup_backend);
    std::vector<uint16_t> dec_by_default;
    REQUIRE(decode(enc_scalar.data(), enc_scalar.size(), dec_by_default));
    REQUIRE(dec_by_default == data);
}

void test_corrupt_inputs_rejected() {
    auto data = make_narrow_bf16(4096, 127, 99);
    std::vector<uint8_t> enc;
    EncodeOptions opts; opts.fallback_on_expansion = false;
    encode(data.data(), data.size(), enc, opts);
    std::vector<uint16_t> out;
    REQUIRE(!decode(nullptr, 0, out));
    REQUIRE(!decode(enc.data(), 10, out));
    auto bad_magic = enc; bad_magic[0] = 'X';
    REQUIRE(!decode(bad_magic.data(), bad_magic.size(), out));
    auto bad_ver = enc; bad_ver[4] = 99;
    REQUIRE(!decode(bad_ver.data(), bad_ver.size(), out));
    auto bad_flags = enc; bad_flags[5] = 0xFF;
    REQUIRE(!decode(bad_flags.data(), bad_flags.size(), out));
    REQUIRE(!decode(enc.data(), enc.size() - 1, out));
    auto trailing = enc; trailing.push_back(0xAA);
    REQUIRE(!decode(trailing.data(), trailing.size(), out));
}


void test_concurrent_host_threads() {
    auto d0 = make_narrow_bf16(262144 + 13, 126, 7001);
    auto d1 = make_narrow_bf16(300000 + 7, 124, 7002);
    Prior p0 = fit_prior(d0.data(), d0.size(), 1);
    // Stale prior missing an exponent present in d1 (force unseen-symbol fallback)
    auto d1_stale = d1;
    d1_stale[d1_stale.size() / 2] = 0x7F80u;
    Prior p1 = fit_prior(d1.data(), d1.size(), 1);

    std::vector<uint8_t> ref0_online, ref0_reuse, ref1_online, ref1_stale;
    encode(d0.data(), d0.size(), ref0_online, EncodeOptions{}, nullptr);
    encode(d0.data(), d0.size(), ref0_reuse, EncodeOptions{}, &p0);
    encode(d1.data(), d1.size(), ref1_online, EncodeOptions{}, nullptr);
    encode(d1_stale.data(), d1_stale.size(), ref1_stale, EncodeOptions{}, &p1);
    REQUIRE(ref0_online == ref0_reuse);

    std::atomic<int> failures{0};
    auto worker = [&](int id) {
        std::vector<uint8_t> enc;
        std::vector<uint16_t> dec;
        for (int iter = 0; iter < 16; ++iter) {
            if (id == 0) {
                const bool use_prior = (iter & 1) != 0;
                encode_parallel(d0.data(), d0.size(), enc, 4, EncodeOptions{}, use_prior ? &p0 : nullptr);
                if (enc != (use_prior ? ref0_reuse : ref0_online)) { failures.fetch_add(1); return; }
                if (!decode_parallel(enc.data(), enc.size(), dec, 4) || dec != d0) { failures.fetch_add(1); return; }
            } else {
                const bool use_stale = (iter & 1) != 0;
                const auto& cur = use_stale ? d1_stale : d1;
                encode_parallel(cur.data(), cur.size(), enc, 4, EncodeOptions{}, use_stale ? &p1 : nullptr);
                if (enc != (use_stale ? ref1_stale : ref1_online)) { failures.fetch_add(1); return; }
                if (!decode_parallel(enc.data(), enc.size(), dec, 4) || dec != cur) { failures.fetch_add(1); return; }
            }
        }
    };
    std::thread th0(worker, 0);
    std::thread th1(worker, 1);
    th0.join();
    th1.join();
    REQUIRE(failures.load() == 0);
    std::cout << "concurrent pivco_bf16 host threads test passed\n";
}


void test_noncontiguous_prior_coverage() {
    const uint8_t covered[] = {0, 2, 5, 127, 129, 255};
    std::vector<uint16_t> train;
    for (int rep = 0; rep < 32; ++rep) {
        for (uint8_t e : covered) {
            train.push_back(static_cast<uint16_t>((static_cast<uint16_t>(e) << 7) | (rep & 0x7F)));
        }
    }
    Prior p = fit_prior(train.data(), train.size());
    int present = 0;
    for (int s = 0; s < 256; ++s) {
        if (p.code_lens[s] != 0) ++present;
    }
    REQUIRE(present == 6);
    REQUIRE(p.code_lens[1] == 0 && p.code_lens[3] == 0 && p.code_lens[128] == 0);

    const size_t sizes[] = {1, 15, 16, 17, 63, 64, 65, 1000, 4096, 70000};
    for (size_t n : sizes) {
        std::vector<uint16_t> data(n);
        for (size_t i = 0; i < n; ++i) {
            const uint8_t e = covered[i % 6];
            data[i] = static_cast<uint16_t>((static_cast<uint16_t>(e) << 7) | (i & 0x7F));
        }
        Prior self = fit_prior(data.data(), data.size());
        std::vector<uint8_t> online, reuse1, reuse4;
        encode(data.data(), n, online);
        encode(data.data(), n, reuse1, EncodeOptions{}, &self);
        encode_parallel(data.data(), n, reuse4, 4, EncodeOptions{}, &self);
        REQUIRE(reuse1 == online);
        REQUIRE(reuse4 == online);
        check_roundtrip(data, EncodeOptions{}, &p, 1);
        check_roundtrip(data, EncodeOptions{}, &p, 4);

        std::vector<uint8_t> custom1, custom4;
        encode(data.data(), n, custom1, EncodeOptions{}, &p);
        encode_parallel(data.data(), n, custom4, 4, EncodeOptions{}, &p);
        REQUIRE(custom1 == custom4);

        const size_t positions[] = {0, n / 2, n - 1};
        for (size_t pos : positions) {
            auto bad = data;
            bad[pos] = static_cast<uint16_t>(3u << 7);  // exponent 3 is not covered
            std::vector<uint8_t> on2, re1, re4;
            encode(bad.data(), n, on2);
            encode(bad.data(), n, re1, EncodeOptions{}, &p);
            encode_parallel(bad.data(), n, re4, 4, EncodeOptions{}, &p);
            REQUIRE(re1 == on2);
            REQUIRE(re4 == on2);
            check_roundtrip(bad, EncodeOptions{}, &p, 1);
            check_roundtrip(bad, EncodeOptions{}, &p, 4);
        }
    }

    // Single-symbol prior whose only covered exponent is 0 (non-range path).
    std::vector<uint16_t> zeros(65, 0);
    Prior pz = fit_prior(zeros.data(), zeros.size());
    REQUIRE(pz.num_symbols == 1);
    check_roundtrip(zeros, EncodeOptions{}, &pz, 1);
    zeros[64] = static_cast<uint16_t>(5u << 7);
    std::vector<uint8_t> onz, rez;
    encode(zeros.data(), zeros.size(), onz);
    encode(zeros.data(), zeros.size(), rez, EncodeOptions{}, &pz);
    REQUIRE(rez == onz);
    check_roundtrip(zeros, EncodeOptions{}, &pz, 1);
    std::cout << "noncontiguous prior coverage test passed\n";
}


void test_enc_init_max_sym_boundaries() {
    const std::string startup = pivco_prims_backend_name();
    const size_t sizes[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024, 16384 + 17, 32768 + 33};
    const uint8_t maxes[] = {0, 15, 16, 31, 32, 255};
    EncodeOptions opts;
    opts.fallback_on_expansion = false;

    auto make = [](size_t n, uint8_t max_sym, int place) {
        std::vector<uint16_t> data(n);
        for (size_t i = 0; i < n; ++i) {
            uint8_t e = 0;
            if (max_sym != 0) {
                e = static_cast<uint8_t>((i * 3u + 1u) % (static_cast<unsigned>(max_sym) + 1u));
                if (e == max_sym) e = static_cast<uint8_t>(max_sym - 1u);
            }
            data[i] = static_cast<uint16_t>((static_cast<uint16_t>(e) << 7) | static_cast<uint16_t>(i & 0x7Fu));
        }
        if (n > 0 && max_sym != 0) {
            size_t pos = 0;
            if (place == 1) pos = n / 2;
            else if (place == 2) pos = n - 1;
            data[pos] = static_cast<uint16_t>((static_cast<uint16_t>(max_sym) << 7) | 0x15u);
            // Keep a second exponent so the single-symbol fast path is not taken,
            // except when max_sym == 0.
            if (n > 1) {
                const size_t other = (pos == 0) ? 1 : 0;
                data[other] = static_cast<uint16_t>(static_cast<uint16_t>(max_sym > 0 ? 0 : 1) << 7);
            }
        }
        return data;
    };

    for (uint8_t mx : maxes) {
        for (size_t n : sizes) {
            for (int place = 0; place < 3; ++place) {
                if (n == 0 && place != 0) continue;
                auto data = make(n, mx, place);
                REQUIRE(select_pivco_prims_backend(nullptr));
                std::vector<uint8_t> neon1, neon4, reuse1, reuse4;
                encode(data.data(), n, neon1, opts);
                encode_parallel(data.data(), n, neon4, 4, opts);
                REQUIRE(neon1 == neon4);
                Prior prior = fit_prior(data.data(), n);
                encode(data.data(), n, reuse1, opts, &prior);
                encode_parallel(data.data(), n, reuse4, 4, opts, &prior);
                REQUIRE(reuse1 == neon1);
                REQUIRE(reuse4 == neon1);

                REQUIRE(select_pivco_prims_backend("scalar"));
                std::vector<uint8_t> scalar1, scalar_reuse;
                encode(data.data(), n, scalar1, opts);
                encode(data.data(), n, scalar_reuse, opts, &prior);
                REQUIRE(scalar1 == neon1);
                REQUIRE(scalar_reuse == neon1);
                REQUIRE(select_pivco_prims_backend(nullptr));

                if (n == 0) {
                    std::vector<uint16_t> dec;
                    REQUIRE(decode(neon1.data(), neon1.size(), dec));
                    REQUIRE(dec.empty());
                } else {
                    check_roundtrip(data, opts, nullptr, 1);
                    check_roundtrip(data, opts, &prior, 4);
                }
            }
        }
    }
    REQUIRE(std::string(pivco_prims_backend_name()) == startup);
    std::cout << "enc_init max_sym boundary test passed\n";
}

std::vector<uint16_t> make_exps(size_t n, uint32_t seed, const std::function<uint8_t(size_t, std::mt19937&)>& f) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t e = f(i, rng);
        const uint32_t r = rng();
        out[i] = static_cast<uint16_t>((r & 0x8000u) | (static_cast<uint16_t>(e) << 7) | (r & 0x7Fu));
    }
    return out;
}

void check_histogram_exact(const std::vector<uint16_t>& data) {
    uint32_t ref[256] = {}, got[256];
    for (uint16_t v : data) ++ref[(v >> 7) & 0xFFu];
    std::memset(got, 0xFF, sizeof(got));
    compute_exponent_histogram(data.data(), data.size(), got);
    REQUIRE(std::memcmp(ref, got, sizeof(ref)) == 0);
}

// Histogram equals the scalar reference; the codebook fitted from it equals the
// online codebook; SIMD prims equal scalar prims; decode roundtrips.
void check_histogram_and_encode(const std::vector<uint16_t>& data, bool threads = false) {
    check_histogram_exact(data);
    EncodeOptions opts;
    opts.fallback_on_expansion = false;
    const Prior prior = fit_prior(data.data(), data.size());
    std::vector<uint8_t> a, ar, b, br;
    encode(data.data(), data.size(), a, opts);
    encode(data.data(), data.size(), ar, opts, &prior);
    REQUIRE(a == ar);
    if (threads) {
        std::vector<uint8_t> a4;
        encode_parallel(data.data(), data.size(), a4, 4, opts);
        REQUIRE(a4 == a);
    }
    REQUIRE(select_pivco_prims_backend("scalar"));
    encode(data.data(), data.size(), b, opts);
    encode(data.data(), data.size(), br, opts, &prior);
    REQUIRE(select_pivco_prims_backend(nullptr));
    REQUIRE(a == b && ar == br);
    std::vector<uint16_t> dec;
    REQUIRE(decode(a.data(), a.size(), dec));
    REQUIRE(dec == data);
}

void test_histogram_window_boundaries() {
    auto narrow = [](size_t, std::mt19937& r) -> uint8_t {
        const uint32_t x = r();
        if (x % 500 == 0) return static_cast<uint8_t>(x >> 8);
        return static_cast<uint8_t>(120 + ((x >> 10) % 12));
    };
    auto uniform = [](size_t, std::mt19937& r) -> uint8_t { return static_cast<uint8_t>(r()); };

    using Gen = std::function<uint8_t(size_t, std::mt19937&)>;
    std::vector<Gen> gens = {narrow, uniform};
    for (uint32_t base : {0u, 1u, 100u, 244u}) {
        gens.push_back([base](size_t i, std::mt19937& r) -> uint8_t {
            if (i % 211 == 7) return static_cast<uint8_t>(base == 0 ? 255 : base - 1);
            if (i % 307 == 11) return static_cast<uint8_t>(base + 12);
            return static_cast<uint8_t>(base + r() % 12);
        });
    }
    // Window shift / dense outliers part-way through: mid-stream fallback.
    for (size_t cut : {size_t{2048}, size_t{6000}, size_t{20000}, size_t{60000}}) {
        gens.push_back([cut](size_t i, std::mt19937& r) -> uint8_t {
            return i >= cut ? static_cast<uint8_t>(r()) : static_cast<uint8_t>(125 + r() % 6);
        });
        gens.push_back([cut](size_t i, std::mt19937& r) -> uint8_t {
            return static_cast<uint8_t>((i >= cut && i < cut + 5000 ? 60 : 125) + r() % 8);
        });
    }
    // 13-wide and moderate outlier rates around the fallback threshold.
    for (uint32_t pct : {2u, 4u, 5u, 6u, 10u, 20u, 30u}) {
        gens.push_back([pct](size_t, std::mt19937& r) -> uint8_t {
            return r() % 100 < pct ? static_cast<uint8_t>(r()) : static_cast<uint8_t>(110 + r() % 12);
        });
    }
    // Outlier placed in every tail position and lane.
    gens.push_back([](size_t i, std::mt19937& r) -> uint8_t {
        return (i % 97) == (i / 97) % 32 ? uint8_t{0} : static_cast<uint8_t>(127 - r() % 3);
    });

    uint32_t seed = 1;
    for (const auto& g : gens) {
        for (size_t n : {size_t{8191}, size_t{8192}, size_t{8193}, size_t{8208}, size_t{8224},
                         size_t{9216}, size_t{9217}, size_t{12288 + 16}, size_t{40000}, size_t{100003}}) {
            check_histogram_exact(make_exps(n, seed++, g));
        }
        check_histogram_and_encode(make_exps(100003, seed++, g), true);
    }

    // Unaligned start offsets.
    {
        const auto big = make_exps(50000, 99, narrow);
        for (size_t off = 1; off < 9; ++off) {
            uint32_t ref[256] = {}, got[256];
            const size_t len = big.size() - off;
            for (size_t i = 0; i < len; ++i) ++ref[(big[off + i] >> 7) & 0xFFu];
            compute_exponent_histogram(big.data() + off, len, got);
            REQUIRE(std::memcmp(ref, got, sizeof(ref)) == 0);
        }
    }

    // All tail lengths, both below and above the NEON threshold.
    for (size_t t = 0; t <= 129; ++t) {
        check_histogram_and_encode(make_exps(t, seed++, narrow));
        for (size_t base : {size_t{8192}, size_t{18432}, size_t{36864}}) {
            for (uint8_t last : {uint8_t{0}, uint8_t{125}, uint8_t{255}}) {
                auto d = make_exps(base + t, seed++, narrow);
                d.back() = static_cast<uint16_t>(last << 7);
                check_histogram_exact(d);
            }
        }
        check_histogram_and_encode(make_exps(8192 + t, seed++, narrow));
    }
    for (size_t n : {size_t{1023}, size_t{1024}, size_t{1025}, size_t{511}, size_t{512}, size_t{513}}) {
        check_histogram_and_encode(make_exps(n, seed++, narrow));
        check_histogram_and_encode(make_exps(n, seed++, uniform));
    }

    // Single-bin saturation: > 255 within one lane, > 65535 overall.
    for (uint8_t e : {uint8_t{0}, uint8_t{11}, uint8_t{12}, uint8_t{127}, uint8_t{244}, uint8_t{255}}) {
        for (size_t n : {size_t{4096}, size_t{8192}, size_t{9216}, size_t{12288}, size_t{12289},
                         size_t{16383}, size_t{65535}, size_t{65536}, size_t{65537}, size_t{70000},
                         size_t{200001}}) {
            std::vector<uint16_t> d(n, static_cast<uint16_t>(0x8040u | (e << 7)));
            check_histogram_exact(d);
            d[n / 2 + 3] = static_cast<uint16_t>((e ^ 1u) << 7);
            check_histogram_exact(d);
        }
        std::vector<uint16_t> d(70000, static_cast<uint16_t>(0x0011u | (e << 7)));
        check_histogram_and_encode(d, true);
        d.back() = static_cast<uint16_t>((e ^ 2u) << 7);
        check_histogram_and_encode(d, true);
    }

    // zero_heavy fallback and 1 MiB / 8 MiB gaussian-like, zero_heavy, uniform.
    for (size_t bytes : {size_t{1} << 20, size_t{8} << 20}) {
        const size_t n = bytes / 2;
        std::mt19937 rng(static_cast<uint32_t>(bytes));
        std::normal_distribution<float> g(0.0f, 0.5f);
        std::vector<uint16_t> gauss(n);
        for (auto& v : gauss) {
            const float f = g(rng);
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            v = static_cast<uint16_t>(bits >> 16);
        }
        check_histogram_and_encode(gauss, true);
        check_histogram_and_encode(make_relu_bf16(n, 500, 7), true);
        check_histogram_and_encode(make_relu_bf16(n, 970, 8));
        check_histogram_and_encode(make_exps(n, 9, uniform));
    }
    for (uint32_t z : {0u, 30u, 60u, 200u, 500u, 800u, 950u, 990u, 1000u}) {
        check_histogram_and_encode(make_relu_bf16(70001, z, 100 + z), true);
    }
    uint32_t h[256];
    std::memset(h, 0xFF, sizeof(h));
    compute_exponent_histogram(nullptr, 100000, h);
    for (uint32_t v : h) REQUIRE(v == 0);
    std::cout << "histogram window boundary test passed\n";
}

void test_compression_rate_formula() {
    REQUIRE(std::fabs(compression_rate_percent(0, 0) - 0.0) < 1e-12);
    REQUIRE(std::fabs(compression_rate_percent(1000, 625) - 37.5) < 1e-12);
    REQUIRE(std::fabs(compression_rate_percent(1000, 1000) - 0.0) < 1e-12);
}

}  // namespace

int main() {
    std::cout << "test_pivco_bf16: bf16_simd=" << bf16_simd_backend_name()
              << " pivco_prims=" << pivco_prims_backend_name() << "\n";
    test_empty_and_tiny();
    test_all_65536_bf16_patterns();
    test_special_bf16_values();
    test_single_symbol_fast_path();
    test_parallel_and_block_sizes();
    test_prior_and_stale_prior();
    test_noncontiguous_prior_coverage();
    test_enc_init_max_sym_boundaries();
    test_histogram_window_boundaries();
    test_simd_vs_scalar_consistency();
    test_corrupt_inputs_rejected();
    test_compression_rate_formula();
    test_concurrent_host_threads();
    std::cout << "All test_pivco_bf16 checks passed.\n";
    return 0;
}
