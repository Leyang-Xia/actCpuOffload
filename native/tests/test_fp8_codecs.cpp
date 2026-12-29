#include "act_codec/adacode.hpp"
#include "act_codec/adacode_fp8.hpp"
#include "act_codec/pivco_bf16.hpp"
#include "act_codec/pivco_fp8.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <atomic>
#include <vector>

#define REQUIRE(cond) \
    do { \
        if (!(cond)) { \
            std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
            std::exit(1); \
        } \
    } while (0)

namespace {

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamsize sz = in.tellg();
    if (sz < 0) return false;
    in.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0 && !in.read(reinterpret_cast<char*>(out.data()), sz)) return false;
    return true;
}

bool write_file(const std::string& path, const std::vector<uint8_t>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    if (!data.empty() && !out.write(reinterpret_cast<const char*>(data.data()),
                                    static_cast<std::streamsize>(data.size()))) return false;
    return true;
}

std::vector<uint8_t> make_concentrated_fp8(size_t n, act_codec::adacode_fp8::Format fmt, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> data(n);
    const bool is_e4m3 = (fmt == act_codec::adacode_fp8::Format::E4M3FN);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = rng();
        const uint8_t sign = static_cast<uint8_t>((r >> 31) & 1u);
        uint8_t exp = 0;
        const uint32_t p = r & 0xFFu;
        if (p < 180) exp = is_e4m3 ? 7 : 15;
        else if (p < 220) exp = is_e4m3 ? 6 : 14;
        else if (p < 245) exp = is_e4m3 ? 8 : 16;
        else if (p < 252) exp = 0;
        else exp = static_cast<uint8_t>((r >> 8) & (is_e4m3 ? 0x0Fu : 0x1Fu));
        if (is_e4m3) {
            const uint8_t mant = static_cast<uint8_t>((r >> 16) & 0x07u);
            data[i] = static_cast<uint8_t>((sign << 7) | ((exp & 0x0Fu) << 3) | mant);
        } else {
            const uint8_t mant = static_cast<uint8_t>((r >> 16) & 0x03u);
            data[i] = static_cast<uint8_t>((sign << 7) | ((exp & 0x1Fu) << 2) | mant);
        }
    }
    return data;
}

std::vector<uint8_t> make_uniform_bytes(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> data(n);
    for (size_t i = 0; i < n; ++i) data[i] = static_cast<uint8_t>(rng() & 0xFFu);
    return data;
}

void check_adacode_fp8_roundtrip(const std::vector<uint8_t>& input,
                                 act_codec::adacode_fp8::Format fmt,
                                 const act_codec::adacode_fp8::EncodeOptions& opts =
                                     act_codec::adacode_fp8::EncodeOptions{},
                                 const act_codec::adacode_fp8::Prior* prior = nullptr) {
    using namespace act_codec::adacode_fp8;
    std::vector<uint8_t> enc1, enc4, dec1, dec4;
    Header h1, h4;
    encode(input.data(), input.size(), fmt, enc1, opts, prior);
    encode_parallel(input.data(), input.size(), fmt, enc4, 4, opts, prior);
    REQUIRE(enc1 == enc4);
    REQUIRE(decode(enc1.data(), enc1.size(), dec1, &h1));
    REQUIRE(decode_parallel(enc4.data(), enc4.size(), dec4, 4, &h4));
    REQUIRE(h1.mode != kModeByte);
    REQUIRE(dec1 == input);
    REQUIRE(dec4 == input);
}

void check_pivco_fp8_roundtrip(const std::vector<uint8_t>& input,
                               act_codec::pivco_fp8::Format fmt,
                               const act_codec::pivco_fp8::EncodeOptions& opts =
                                   act_codec::pivco_fp8::EncodeOptions{},
                               const act_codec::pivco_fp8::Prior* prior = nullptr) {
    using namespace act_codec::pivco_fp8;
    std::vector<uint8_t> enc1, enc4, dec1, dec4;
    Header h1, h4;
    encode(input.data(), input.size(), fmt, enc1, opts, prior);
    encode_parallel(input.data(), input.size(), fmt, enc4, 4, opts, prior);
    REQUIRE(enc1 == enc4);
    REQUIRE(decode(enc1.data(), enc1.size(), dec1, &h1));
    REQUIRE(decode_parallel(enc4.data(), enc4.size(), dec4, 4, &h4));
    REQUIRE(dec1 == input);
    REQUIRE(dec4 == input);
}

void test_bf16_sanity() {
    std::mt19937 rng(123);
    std::vector<uint16_t> bf16(50000);
    for (size_t i = 0; i < bf16.size(); ++i) {
        const uint8_t exp = static_cast<uint8_t>(125 + (rng() % 5));
        const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
        const uint16_t mant = static_cast<uint16_t>(rng() & 0x7Fu);
        bf16[i] = static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 7) | mant);
    }
    std::vector<uint8_t> a1, a4, p1, p4;
    std::vector<uint16_t> da1, da4, dp1, dp4;
    act_codec::encode(bf16.data(), bf16.size(), a1);
    act_codec::encode_parallel(bf16.data(), bf16.size(), a4, 4);
    REQUIRE(a1 == a4);
    REQUIRE(act_codec::decode(a1.data(), a1.size(), da1));
    REQUIRE(act_codec::decode_parallel(a4.data(), a4.size(), da4, 4));
    REQUIRE(da1 == bf16 && da4 == bf16);

    act_codec::pivco_bf16::encode(bf16.data(), bf16.size(), p1);
    act_codec::pivco_bf16::encode_parallel(bf16.data(), bf16.size(), p4, 4);
    REQUIRE(p1 == p4);
    REQUIRE(act_codec::pivco_bf16::decode(p1.data(), p1.size(), dp1));
    REQUIRE(act_codec::pivco_bf16::decode_parallel(p4.data(), p4.size(), dp4, 4));
    REQUIRE(dp1 == bf16 && dp4 == bf16);
}

void test_all_byte_values_and_tails() {
    std::vector<uint8_t> all256(256);
    for (size_t i = 0; i < 256; ++i) all256[i] = static_cast<uint8_t>(i);
    check_adacode_fp8_roundtrip(all256, act_codec::adacode_fp8::Format::E4M3FN);
    check_adacode_fp8_roundtrip(all256, act_codec::adacode_fp8::Format::E5M2);
    check_pivco_fp8_roundtrip(all256, act_codec::pivco_fp8::Format::E4M3FN);
    check_pivco_fp8_roundtrip(all256, act_codec::pivco_fp8::Format::E5M2);

    const size_t lengths[] = {
        0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65,
        1023, 1024, 1025, 16383, 16384, 16385, 40000
    };
    for (size_t n : lengths) {
        const auto e4 = make_concentrated_fp8(n, act_codec::adacode_fp8::Format::E4M3FN, 1000u + static_cast<uint32_t>(n));
        const auto e5 = make_concentrated_fp8(n, act_codec::adacode_fp8::Format::E5M2, 2000u + static_cast<uint32_t>(n));
        check_adacode_fp8_roundtrip(e4, act_codec::adacode_fp8::Format::E4M3FN);
        check_adacode_fp8_roundtrip(e5, act_codec::adacode_fp8::Format::E5M2);
        check_pivco_fp8_roundtrip(e4, act_codec::pivco_fp8::Format::E4M3FN);
        check_pivco_fp8_roundtrip(e5, act_codec::pivco_fp8::Format::E5M2);
    }
}

void test_single_symbol_and_raw_fallback() {
    // Single-symbol fast path (same exponent, varying sign+mantissa)
    for (int f = 0; f < 2; ++f) {
        const bool is_e4 = (f == 0);
        std::vector<uint8_t> single(20000);
        for (size_t i = 0; i < single.size(); ++i) {
            const uint8_t sign = static_cast<uint8_t>(i & 1u);
            if (is_e4) {
                single[i] = static_cast<uint8_t>((sign << 7) | (7u << 3) | (i & 7u));
            } else {
                single[i] = static_cast<uint8_t>((sign << 7) | (15u << 2) | (i & 3u));
            }
        }
        const auto pfmt = is_e4 ? act_codec::pivco_fp8::Format::E4M3FN : act_codec::pivco_fp8::Format::E5M2;
        const auto afmt = is_e4 ? act_codec::adacode_fp8::Format::E4M3FN : act_codec::adacode_fp8::Format::E5M2;
        std::vector<uint8_t> enc, dec;
        act_codec::pivco_fp8::Header ph;
        act_codec::pivco_fp8::encode(single.data(), single.size(), pfmt, enc);
        REQUIRE(act_codec::pivco_fp8::decode(enc.data(), enc.size(), dec, &ph));
        REQUIRE((ph.flags & act_codec::pivco_fp8::kFlagSingleSymbol) != 0);
        REQUIRE(dec == single);
        check_pivco_fp8_roundtrip(single, pfmt);
        check_adacode_fp8_roundtrip(single, afmt);
    }

    // Raw fallback on incompressible uniform random bytes
    const auto rnd = make_uniform_bytes(65536, 999);
    for (int f = 0; f < 2; ++f) {
        const bool is_e4 = (f == 0);
        const auto pfmt = is_e4 ? act_codec::pivco_fp8::Format::E4M3FN : act_codec::pivco_fp8::Format::E5M2;
        const auto afmt = is_e4 ? act_codec::adacode_fp8::Format::E4M3FN : act_codec::adacode_fp8::Format::E5M2;
        std::vector<uint8_t> enc, dec;
        act_codec::pivco_fp8::Header ph;
        act_codec::pivco_fp8::encode(rnd.data(), rnd.size(), pfmt, enc);
        REQUIRE(act_codec::pivco_fp8::decode(enc.data(), enc.size(), dec, &ph));
        REQUIRE((ph.flags & act_codec::pivco_fp8::kFlagRawFallback) != 0);
        REQUIRE(dec == rnd);

        act_codec::adacode_fp8::Header ah;
        act_codec::adacode_fp8::encode(rnd.data(), rnd.size(), afmt, enc);
        REQUIRE(act_codec::adacode_fp8::decode(enc.data(), enc.size(), dec, &ah));
        REQUIRE(ah.mode == act_codec::adacode_fp8::kModeRaw);
        REQUIRE(dec == rnd);
    }
}

void test_selectors_and_reuse_prior() {
    for (int f = 0; f < 2; ++f) {
        const bool is_e4 = (f == 0);
        const auto afmt = is_e4 ? act_codec::adacode_fp8::Format::E4M3FN : act_codec::adacode_fp8::Format::E5M2;
        const auto pfmt = is_e4 ? act_codec::pivco_fp8::Format::E4M3FN : act_codec::pivco_fp8::Format::E5M2;
        const auto train = make_concentrated_fp8(65536, afmt, 42 + f);
        const auto test_same = make_concentrated_fp8(65536, afmt, 142 + f);
        // Tensor with unseen exponents to test safe prior fallback
        auto test_unseen = test_same;
        for (size_t i = 0; i < 256; ++i) test_unseen[i] = static_cast<uint8_t>(i);

        // AdaCode FP8 selectors & fixed nbits
        const act_codec::adacode_fp8::Selector sels[] = {
            act_codec::adacode_fp8::Selector::Contiguous,
            act_codec::adacode_fp8::Selector::ZeroAware,
            act_codec::adacode_fp8::Selector::Both,
        };
        for (auto sel : sels) {
            act_codec::adacode_fp8::EncodeOptions opts;
            opts.selector = sel;
            opts.fallback_on_expansion = false;
            check_adacode_fp8_roundtrip(train, afmt, opts);
            const auto prior = act_codec::adacode_fp8::fit_prior(train.data(), train.size(), afmt, sel);
            check_adacode_fp8_roundtrip(test_same, afmt, opts, &prior);
            check_adacode_fp8_roundtrip(test_unseen, afmt, opts, &prior);
        }
        const uint8_t max_nb = is_e4 ? 3 : 4;
        for (uint8_t nb = 1; nb <= max_nb; ++nb) {
            act_codec::adacode_fp8::EncodeOptions opts;
            opts.selector = act_codec::adacode_fp8::Selector::Contiguous;
            opts.fixed_nbits = nb;
            opts.fallback_on_expansion = false;
            check_adacode_fp8_roundtrip(test_same, afmt, opts);
        }

        // PivCo FP8 reuse-prior (both matching & unseen symbols)
        const auto pprior = act_codec::pivco_fp8::fit_prior(train.data(), train.size(), pfmt);
        check_pivco_fp8_roundtrip(test_same, pfmt, act_codec::pivco_fp8::EncodeOptions{}, &pprior);
        check_pivco_fp8_roundtrip(test_unseen, pfmt, act_codec::pivco_fp8::EncodeOptions{}, &pprior);
    }
}

}  // namespace


void test_concurrent_encode_parallel_hosts() {
    using namespace act_codec::adacode_fp8;
    struct Case {
        Format fmt;
        size_t n;
        bool uniform;
        bool reuse;
        bool no_fallback;
    };
    const Case cases[] = {
        {Format::E4M3FN, 1048576, false, false, false},
        {Format::E5M2, 1048576, false, false, false},
        {Format::E4M3FN, 2097152, true, false, true},
        {Format::E5M2, 2097152, true, true, true},
        {Format::E4M3FN, 1572864, false, true, false},
        {Format::E5M2, 1048576, false, true, false},
    };

    struct Prepared {
        Case c;
        std::vector<uint8_t> data;
        std::vector<uint8_t> baseline;
        Prior prior;
        EncodeOptions opts;
    };
    std::vector<Prepared> prepared;
    for (const Case& c : cases) {
        Prepared p;
        p.c = c;
        p.data = c.uniform ? make_uniform_bytes(c.n, 4242u + static_cast<uint32_t>(c.n))
                           : make_concentrated_fp8(c.n, c.fmt, 777u + static_cast<uint32_t>(c.n));
        p.opts = EncodeOptions{};
        if (c.no_fallback) p.opts.fallback_on_expansion = false;
        p.prior = fit_prior(p.data.data(), p.data.size(), c.fmt);
        const Prior* pp = c.reuse ? &p.prior : nullptr;
        encode(p.data.data(), p.data.size(), c.fmt, p.baseline, p.opts, pp);
        prepared.push_back(std::move(p));
    }

    std::atomic<int> mismatches{0};
    std::atomic<int> roundtrip_fail{0};
    auto worker = [&](int host) {
        for (int round = 0; round < 12; ++round) {
            for (size_t i = 0; i < prepared.size(); ++i) {
                const Prepared& p = prepared[(i + static_cast<size_t>(host)) % prepared.size()];
                const Prior* pp = p.c.reuse ? &p.prior : nullptr;
                std::vector<uint8_t> comp, dec;
                encode_parallel(p.data.data(), p.data.size(), p.c.fmt, comp, 4, p.opts, pp);
                if (comp != p.baseline) mismatches.fetch_add(1, std::memory_order_relaxed);
                const bool ok = decode_parallel(comp.data(), comp.size(), dec, 4);
                if (!ok || dec != p.data) roundtrip_fail.fetch_add(1, std::memory_order_relaxed);
            }
        }
    };
    std::thread t0(worker, 0);
    std::thread t1(worker, 1);
    t0.join();
    t1.join();
    REQUIRE(mismatches.load() == 0);
    REQUIRE(roundtrip_fail.load() == 0);
    std::cout << "concurrent dual-host encode_parallel regression passed\n";
}


void test_concurrent_pivco_fp8_hosts() {
    using namespace act_codec::pivco_fp8;
    std::mt19937 rng0(9101), rng1(9102);
    const size_t n0 = 524288 + 19;
    const size_t n1 = 524288 + 27;
    std::vector<uint8_t> d_e4(n0), d_e5(n1);
    for (size_t i = 0; i < n0; ++i) {
        const uint8_t exp = static_cast<uint8_t>(4u + (rng0() % 6u));
        d_e4[i] = static_cast<uint8_t>(((rng0() & 1u) << 7) | (exp << 3) | (rng0() & 7u));
    }
    for (size_t i = 0; i < n1; ++i) {
        const uint8_t exp = static_cast<uint8_t>(10u + (rng1() % 10u));
        d_e5[i] = static_cast<uint8_t>(((rng1() & 1u) << 7) | (exp << 2) | (rng1() & 3u));
    }
    Prior p_e4 = fit_prior(d_e4.data(), d_e4.size(), Format::E4M3FN, 1);
    Prior p_e5 = fit_prior(d_e5.data(), d_e5.size(), Format::E5M2, 1);
    auto d_e5_stale = d_e5;
    d_e5_stale[d_e5_stale.size() / 2] = static_cast<uint8_t>(30u << 2);  // unseen exponent 30

    std::vector<uint8_t> ref_e4_on, ref_e4_re, ref_e5_on, ref_e5_stale;
    encode(d_e4.data(), d_e4.size(), Format::E4M3FN, ref_e4_on, EncodeOptions{}, nullptr);
    encode(d_e4.data(), d_e4.size(), Format::E4M3FN, ref_e4_re, EncodeOptions{}, &p_e4);
    encode(d_e5.data(), d_e5.size(), Format::E5M2, ref_e5_on, EncodeOptions{}, nullptr);
    encode(d_e5_stale.data(), d_e5_stale.size(), Format::E5M2, ref_e5_stale, EncodeOptions{}, &p_e5);
    REQUIRE(ref_e4_on == ref_e4_re);

    std::atomic<int> failures{0};
    auto worker = [&](int id) {
        std::vector<uint8_t> enc, dec;
        for (int iter = 0; iter < 16; ++iter) {
            if (id == 0) {
                const bool use_prior = (iter & 1) != 0;
                encode_parallel(d_e4.data(), d_e4.size(), Format::E4M3FN, enc, 4, EncodeOptions{},
                                use_prior ? &p_e4 : nullptr);
                if (enc != (use_prior ? ref_e4_re : ref_e4_on)) { failures.fetch_add(1); return; }
                if (!decode_parallel(enc.data(), enc.size(), dec, 4) || dec != d_e4) { failures.fetch_add(1); return; }
            } else {
                const bool use_stale = (iter & 1) != 0;
                const auto& cur = use_stale ? d_e5_stale : d_e5;
                encode_parallel(cur.data(), cur.size(), Format::E5M2, enc, 4, EncodeOptions{},
                                use_stale ? &p_e5 : nullptr);
                if (enc != (use_stale ? ref_e5_stale : ref_e5_on)) { failures.fetch_add(1); return; }
                if (!decode_parallel(enc.data(), enc.size(), dec, 4) || dec != cur) { failures.fetch_add(1); return; }
            }
        }
    };
    std::thread th0(worker, 0);
    std::thread th1(worker, 1);
    th0.join();
    th1.join();
    REQUIRE(failures.load() == 0);
    std::cout << "concurrent pivco_fp8 host threads test passed\n";
}

void test_corrupted_exception_bounds() {
    using namespace act_codec::adacode_fp8;
    for (Format fmt : {Format::E4M3FN, Format::E5M2}) {
        const bool is_e4 = (fmt == Format::E4M3FN);
        auto data = make_concentrated_fp8(8192, fmt, is_e4 ? 11u : 22u);
        std::vector<uint8_t> comp;
        encode(data.data(), data.size(), fmt, comp);
        REQUIRE(comp.size() > 20);
        REQUIRE(comp[6] == kModeExp);
        const uint8_t nbits = comp[7];
        const uint32_t n = static_cast<uint32_t>(comp[12]) |
                           (static_cast<uint32_t>(comp[13]) << 8) |
                           (static_cast<uint32_t>(comp[14]) << 16) |
                           (static_cast<uint32_t>(comp[15]) << 24);
        const uint32_t num_exc = static_cast<uint32_t>(comp[16]) |
                                 (static_cast<uint32_t>(comp[17]) << 8) |
                                 (static_cast<uint32_t>(comp[18]) << 16) |
                                 (static_cast<uint32_t>(comp[19]) << 24);
        REQUIRE(n == data.size());
        const uint8_t payload_bits = is_e4 ? 4u : 3u;
        const size_t payload_len = (static_cast<size_t>(n) * payload_bits + 7u) / 8u;
        const size_t lane_len = ((static_cast<size_t>(n) + 7u) / 8u) * nbits;
        REQUIRE(comp.size() >= 20 + payload_len + lane_len);
        std::vector<uint8_t> corrupted = comp;
        std::memset(corrupted.data() + 20 + payload_len, 0, lane_len);

        std::vector<uint8_t> dec;
        const bool ok1 = decode(corrupted.data(), corrupted.size(), dec);
        const bool ok4 = decode_parallel(corrupted.data(), corrupted.size(), dec, 4);
        REQUIRE(!ok1);
        REQUIRE(!ok4);

        // Zero-exception fast path: single-symbol stream, then force lane codes to 0.
        std::vector<uint8_t> single(4096, is_e4 ? 0x38u : 0x3Cu);
        std::vector<uint8_t> scomp;
        encode(single.data(), single.size(), fmt, scomp);
        if (scomp.size() > 20 && scomp[6] == kModeExp) {
            const uint8_t snbits = scomp[7];
            const size_t spay = (single.size() * payload_bits + 7u) / 8u;
            const size_t slane = ((single.size() + 7u) / 8u) * snbits;
            if (scomp.size() >= 20 + spay + slane) {
                std::memset(scomp.data() + 20 + spay, 0, slane);
                REQUIRE(!decode(scomp.data(), scomp.size(), dec));
                REQUIRE(!decode_parallel(scomp.data(), scomp.size(), dec, 4));
            }
        }
        (void)num_exc;
    }
    std::cout << "corrupted ADF8 exception bounds checks passed\n";
}


void test_pivco_fp8_enc_init_max_sym() {
    using namespace act_codec::pivco_fp8;
    const std::string startup = pivco_prims_backend_name();
    const size_t sizes[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1024, 16384 + 17};
    struct Case { Format fmt; uint8_t max_exp; };
    const Case cases[] = {
        {Format::E4M3FN, 0}, {Format::E4M3FN, 15},
        {Format::E5M2, 0}, {Format::E5M2, 15}, {Format::E5M2, 16}, {Format::E5M2, 31},
    };
    EncodeOptions opts;
    opts.fallback_on_expansion = false;

    auto pack = [](Format fmt, uint8_t exp, uint8_t sign, uint8_t mant) -> uint8_t {
        if (fmt == Format::E4M3FN) {
            return static_cast<uint8_t>((sign << 7) | ((exp & 0x0Fu) << 3) | (mant & 0x07u));
        }
        return static_cast<uint8_t>((sign << 7) | ((exp & 0x1Fu) << 2) | (mant & 0x03u));
    };

    for (const Case& c : cases) {
        for (size_t n : sizes) {
            for (int place = 0; place < 3; ++place) {
                if (n == 0 && place != 0) continue;
                std::vector<uint8_t> data(n);
                for (size_t i = 0; i < n; ++i) {
                    uint8_t e = 0;
                    if (c.max_exp != 0) {
                        e = static_cast<uint8_t>((i * 5u + 1u) % (static_cast<unsigned>(c.max_exp) + 1u));
                        if (e == c.max_exp) e = static_cast<uint8_t>(c.max_exp - 1u);
                    }
                    data[i] = pack(c.fmt, e, static_cast<uint8_t>(i & 1u), static_cast<uint8_t>(i & 3u));
                }
                if (n > 0 && c.max_exp != 0) {
                    size_t pos = place == 0 ? 0 : (place == 1 ? n / 2 : n - 1);
                    data[pos] = pack(c.fmt, c.max_exp, 1, 1);
                    if (n > 1) {
                        const size_t other = pos == 0 ? 1 : 0;
                        data[other] = pack(c.fmt, 0, 0, 0);
                    }
                }
                REQUIRE(select_pivco_prims_backend(nullptr));
                std::vector<uint8_t> neon1, neon4, reuse1, reuse4;
                encode(data.data(), n, c.fmt, neon1, opts);
                encode_parallel(data.data(), n, c.fmt, neon4, 4, opts);
                REQUIRE(neon1 == neon4);
                Prior prior = fit_prior(data.data(), n, c.fmt);
                encode(data.data(), n, c.fmt, reuse1, opts, &prior);
                encode_parallel(data.data(), n, c.fmt, reuse4, 4, opts, &prior);
                REQUIRE(reuse1 == neon1);
                REQUIRE(reuse4 == neon1);

                REQUIRE(select_pivco_prims_backend("scalar"));
                std::vector<uint8_t> scalar1;
                encode(data.data(), n, c.fmt, scalar1, opts);
                REQUIRE(scalar1 == neon1);
                REQUIRE(select_pivco_prims_backend(nullptr));

                std::vector<uint8_t> dec;
                REQUIRE(decode(neon1.data(), neon1.size(), dec));
                REQUIRE(dec == data);
                std::vector<uint8_t> dec4;
                REQUIRE(decode_parallel(neon4.data(), neon4.size(), dec4, 4));
                REQUIRE(dec4 == data);
            }
        }
    }
    REQUIRE(std::string(pivco_prims_backend_name()) == startup);
    std::cout << "pivco fp8 enc_init max_sym boundary test passed\n";
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--interop-encode") {
        if (argc < 6) return 2;
        const std::string fmt_s = argv[2];
        const std::string sel_s = argv[3];
        const std::string in_path = argv[4];
        const std::string out_path = argv[5];
        const size_t threads = (argc >= 7) ? static_cast<size_t>(std::stoul(argv[6])) : 1;
        std::vector<uint8_t> raw, enc;
        if (!read_file(in_path, raw)) return 3;
        const auto fmt = (fmt_s == "e4m3") ? act_codec::adacode_fp8::Format::E4M3FN
                                           : act_codec::adacode_fp8::Format::E5M2;
        act_codec::adacode_fp8::EncodeOptions opts;
        if (sel_s == "contiguous") opts.selector = act_codec::adacode_fp8::Selector::Contiguous;
        else if (sel_s == "zero_aware") opts.selector = act_codec::adacode_fp8::Selector::ZeroAware;
        else opts.selector = act_codec::adacode_fp8::Selector::Both;
        if (threads <= 1) act_codec::adacode_fp8::encode(raw.data(), raw.size(), fmt, enc, opts);
        else act_codec::adacode_fp8::encode_parallel(raw.data(), raw.size(), fmt, enc, threads, opts);
        if (!write_file(out_path, enc)) return 4;
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--interop-decode") {
        if (argc < 4) return 2;
        const std::string in_path = argv[2];
        const std::string out_path = argv[3];
        const size_t threads = (argc >= 5) ? static_cast<size_t>(std::stoul(argv[4])) : 1;
        std::vector<uint8_t> enc, dec;
        if (!read_file(in_path, enc)) return 3;
        const bool ok = (threads <= 1) ? act_codec::adacode_fp8::decode(enc.data(), enc.size(), dec)
                                       : act_codec::adacode_fp8::decode_parallel(enc.data(), enc.size(), dec, threads);
        if (!ok) return 5;
        if (!write_file(out_path, dec)) return 4;
        return 0;
    }

    std::cout << "isa_adacode_bf16_simd=" << act_codec::simd_backend_name() << "\n";
    std::cout << "isa_adacode_fp8_simd=" << act_codec::adacode_fp8::simd_backend_name() << "\n";
    std::cout << "isa_e5m2_pack3=" << act_codec::adacode_fp8::e5m2_pack3_backend_name() << "\n";
    std::cout << "isa_pivco_bf16_split_merge=" << act_codec::pivco_bf16::bf16_simd_backend_name() << "\n";
    std::cout << "isa_pivco_fp8_split_merge=" << act_codec::pivco_fp8::fp8_simd_backend_name() << "\n";
    std::cout << "isa_pivco_prims=" << act_codec::pivco_fp8::pivco_prims_backend_name()
              << " (histogram=scalar)\n";

    test_bf16_sanity();
    test_pivco_fp8_enc_init_max_sym();
    test_all_byte_values_and_tails();
    test_single_symbol_and_raw_fallback();
    test_selectors_and_reuse_prior();
    test_concurrent_encode_parallel_hosts();
    test_concurrent_pivco_fp8_hosts();
    test_corrupted_exception_bounds();

    std::cout << "All BF16 + FP8 (E4M3FN & E5M2) AdaCode/PivCo tests passed!\n";
    return 0;
}
