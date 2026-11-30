#include "act_codec/adacode.hpp"
#include "adacode_baseline.hpp"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef ACT_CODEC_HAS_ZLIB
#include <zlib.h>
#endif

#ifdef ACT_CODEC_HAS_LZ4
#include <lz4.h>
#endif

#ifdef ACT_CODEC_HAS_ZSTD
#include <zstd.h>
#endif

namespace {

struct Workload {
    std::string name;
    std::vector<uint16_t> data;
};

uint16_t pack_bf16(uint16_t sign, uint16_t exp, uint16_t mant) {
    return static_cast<uint16_t>(((sign & 1u) << 15) | ((exp & 0xFFu) << 7) | (mant & 0x7Fu));
}

Workload make_workload(const std::string& name, size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> buf(n);
    if (name == "random_noise") {
        for (size_t i = 0; i < n; ++i) buf[i] = static_cast<uint16_t>(rng() & 0xFFFFu);
        return {name, std::move(buf)};
    }
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = rng() % 1000;
        uint16_t exp = 127;
        if (name == "rmsnorm") {
            if (r < 40) exp = 125;
            else if (r < 220) exp = 126;
            else if (r < 680) exp = 127;
            else if (r < 920) exp = 128;
            else if (r < 985) exp = 129;
            else exp = 123;
        } else if (name == "swiglu") {
            if (r < 25) exp = 120;
            else if (r < 100) exp = 122;
            else if (r < 245) exp = 123;
            else if (r < 480) exp = 124;
            else if (r < 730) exp = 125;
            else if (r < 895) exp = 126;
            else if (r < 970) exp = 127;
            else exp = 129;
        } else if (name == "relu_sparse") {
            if (r < 520) {
                buf[i] = (r % 8 == 0) ? 0x8000u : 0x0000u;
                continue;
            }
            if (r < 630) exp = 124;
            else if (r < 790) exp = 125;
            else if (r < 920) exp = 126;
            else if (r < 980) exp = 127;
            else exp = 131;
        } else if (name == "relu_opt96") {
            if (r < 963) {
                buf[i] = (r % 19 == 0) ? 0x8000u : 0x0000u;
                continue;
            }
            if (r < 972) exp = 122;
            else if (r < 982) exp = 123;
            else if (r < 991) exp = 124;
            else if (r < 997) exp = 125;
            else exp = 126;
        } else {  // moe_expert
            if (r < 75) exp = 123;
            else if (r < 260) exp = 124;
            else if (r < 570) exp = 125;
            else if (r < 805) exp = 126;
            else if (r < 910) exp = 127;
            else if (r < 965) exp = 133;
            else if (r < 985) exp = 134;
            else exp = 121;
        }
        buf[i] = pack_bf16(rng() & 1u, exp, rng() & 0x7Fu);
    }
    return {name, std::move(buf)};
}

std::string selector_name(act_codec::Selector s) {
    switch (s) {
        case act_codec::Selector::AdacodeTopK: return "adacode_topk";
        case act_codec::Selector::ContiguousOpt: return "contiguous_opt";
        case act_codec::Selector::ZeroAware: return "zero_aware";
    }
    return "unknown";
}

act_codec_baseline::Selector to_base_selector(act_codec::Selector s) {
    switch (s) {
        case act_codec::Selector::AdacodeTopK: return act_codec_baseline::Selector::AdacodeTopK;
        case act_codec::Selector::ContiguousOpt: return act_codec_baseline::Selector::ContiguousOpt;
        case act_codec::Selector::ZeroAware: return act_codec_baseline::Selector::ZeroAware;
    }
    return act_codec_baseline::Selector::ContiguousOpt;
}

template <typename Fn>
double bench_gbps(double raw_gb, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        fn();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    return (raw_gb * iters) / sec;
}

struct CompareRow {
    std::string codec;
    double cr;
    double enc_gbps;
    double dec_gbps;
    bool exact;
};

}  // namespace

int main() {
    constexpr size_t kElements = 4u * 1024u * 1024u;  // 8 MiB BF16 buffer
    constexpr int kWarmup = 3;
    constexpr int kIters = 20;
    const size_t raw_bytes = kElements * 2ull;
    const double raw_gb = static_cast<double>(raw_bytes) / 1e9;

    std::vector<Workload> workloads;
    for (const std::string& name : {"rmsnorm", "swiglu", "relu_sparse", "relu_opt96", "moe_expert", "random_noise"}) {
        workloads.push_back(make_workload(name, kElements, 42));
    }

    std::cout << "=== Part A: Baseline C++17 vs Optimized C++17 (8 MiB, " << kIters << " iters, preallocated, SIMD="
              << act_codec::simd_backend_name() << ") ===\n";
    std::cout << std::left << std::setw(13) << "Workload"
              << std::setw(15) << "Selector"
              << std::setw(6) << "Mode"
              << std::setw(8) << "CR"
              << std::setw(10) << "BaseE1T"
              << std::setw(10) << "OptE1T"
              << std::setw(8) << "SpdE1T"
              << std::setw(10) << "OptE4T"
              << std::setw(10) << "BaseD1T"
              << std::setw(10) << "OptD1T"
              << std::setw(8) << "SpdD1T"
              << std::setw(10) << "BaseD4T"
              << std::setw(10) << "OptD4T"
              << std::setw(8) << "SpdD4T"
              << std::setw(10) << "FitE1T"
              << "Equiv\n";
    std::cout << std::string(156, '-') << "\n";

    std::vector<uint8_t> enc_base, enc_opt, enc_opt4;
    std::vector<uint16_t> dec_base, dec_opt;

    for (const auto& wl : workloads) {
        for (auto sel : {act_codec::Selector::AdacodeTopK, act_codec::Selector::ContiguousOpt, act_codec::Selector::ZeroAware}) {
            const auto bsel = to_base_selector(sel);
            const auto prior = act_codec::fit_prior(wl.data.data(), wl.data.size(), sel);
            const auto bprior = act_codec_baseline::fit_prior(wl.data.data(), wl.data.size(), bsel);
            act_codec::EncodeOptions opts;
            opts.selector = sel;
            act_codec_baseline::EncodeOptions bopts;
            bopts.selector = bsel;

            act_codec_baseline::encode(wl.data.data(), wl.data.size(), enc_base, bopts, &bprior);
            act_codec::encode(wl.data.data(), wl.data.size(), enc_opt, opts, &prior);
            act_codec::encode_parallel(wl.data.data(), wl.data.size(), enc_opt4, 4, opts, &prior);

            act_codec_baseline::Header bhdr;
            act_codec::Header hdr;
            const bool dec_ok_b = act_codec_baseline::decode(enc_base.data(), enc_base.size(), dec_base, &bhdr);
            const bool dec_ok_o = act_codec::decode(enc_opt.data(), enc_opt.size(), dec_opt, &hdr);

            // Also verify online fit+encode byte-equivalence.
            std::vector<uint8_t> enc_fit_b, enc_fit_o, enc_fit_4;
            act_codec_baseline::encode(wl.data.data(), wl.data.size(), enc_fit_b, bopts);
            act_codec::encode(wl.data.data(), wl.data.size(), enc_fit_o, opts);
            act_codec::encode_parallel(wl.data.data(), wl.data.size(), enc_fit_4, 4, opts);

            const bool equiv =
                (enc_opt == enc_base) &&
                (enc_opt4 == enc_base) &&
                (enc_fit_o == enc_fit_b) &&
                (enc_fit_4 == enc_fit_b) &&
                dec_ok_b && dec_ok_o &&
                (dec_base == wl.data) && (dec_opt == wl.data);

            const double base_e1 = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec_baseline::encode(wl.data.data(), wl.data.size(), enc_base, bopts, &bprior);
            });
            const double opt_e1 = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec::encode(wl.data.data(), wl.data.size(), enc_opt, opts, &prior);
            });
            const double opt_e4 = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec::encode_parallel(wl.data.data(), wl.data.size(), enc_opt4, 4, opts, &prior);
            });
            const double base_d1 = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec_baseline::decode(enc_base.data(), enc_base.size(), dec_base, &bhdr);
            });
            const double opt_d1 = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec::decode(enc_opt.data(), enc_opt.size(), dec_opt, &hdr);
            });
            const double base_d4 = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec_baseline::decode_parallel(enc_base.data(), enc_base.size(), dec_base, 4, &bhdr);
            });
            const double opt_d4 = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec::decode_parallel(enc_opt.data(), enc_opt.size(), dec_opt, 4, &hdr);
            });
            const double opt_fit_e1 = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec::encode(wl.data.data(), wl.data.size(), enc_opt, opts);
            });

            const double cr = static_cast<double>(raw_bytes) / static_cast<double>(enc_opt.size());
            std::string mode = (hdr.nbits == 0) ? "RAW" : (std::to_string(hdr.nbits) + "b" + ((hdr.flags & act_codec::kFlagZeroAware) ? "+Z" : ""));

            std::cout << std::left << std::setw(13) << wl.name
                      << std::setw(15) << selector_name(sel)
                      << std::setw(6) << mode
                      << std::setw(8) << (std::to_string(cr).substr(0, 5) + "x")
                      << std::fixed << std::setprecision(2)
                      << std::setw(10) << base_e1
                      << std::setw(10) << opt_e1
                      << std::setw(8) << (std::to_string(opt_e1 / base_e1).substr(0, 4) + "x")
                      << std::setw(10) << opt_e4
                      << std::setw(10) << base_d1
                      << std::setw(10) << opt_d1
                      << std::setw(8) << (std::to_string(opt_d1 / base_d1).substr(0, 4) + "x")
                      << std::setw(10) << base_d4
                      << std::setw(10) << opt_d4
                      << std::setw(8) << (std::to_string(opt_d4 / base_d4).substr(0, 4) + "x")
                      << std::setw(10) << opt_fit_e1
                      << (equiv ? "PASS" : "FAIL") << "\n";
            if (!equiv) {
                std::cerr << "Equivalence failure on " << wl.name << " / " << selector_name(sel) << "\n";
                return 1;
            }
        }
    }

    std::cout << "\n=== Part B: Single-Core Fair Comparison vs LZ4 / Zstd / zlib (8 MiB BF16, " << kIters << " iters, 1T) ===\n";
    std::cout << std::left << std::setw(14) << "Workload"
              << std::setw(26) << "Codec"
              << std::setw(10) << "CR"
              << std::setw(14) << "Enc_1T(GB/s)"
              << std::setw(14) << "Dec_1T(GB/s)"
              << "BitExact\n";
    std::cout << std::string(86, '-') << "\n";

#ifdef ACT_CODEC_HAS_LZ4
    std::vector<char> lz4_comp(static_cast<size_t>(LZ4_compressBound(static_cast<int>(raw_bytes))));
    std::vector<uint8_t> lz4_dec(raw_bytes);
#endif
#ifdef ACT_CODEC_HAS_ZSTD
    std::vector<uint8_t> zstd_comp(ZSTD_compressBound(raw_bytes));
    std::vector<uint8_t> zstd_dec(raw_bytes);
    ZSTD_CCtx* zstd_cctx = ZSTD_createCCtx();
    ZSTD_DCtx* zstd_dctx = ZSTD_createDCtx();
#endif
#ifdef ACT_CODEC_HAS_ZLIB
    std::vector<Bytef> zlib_comp(compressBound(static_cast<uLong>(raw_bytes)));
    std::vector<uint8_t> zlib_dec(raw_bytes);
#endif

    for (const auto& wl : workloads) {
        const uint8_t* raw_u8 = reinterpret_cast<const uint8_t*>(wl.data.data());
        std::vector<CompareRow> rows;

        // AdaCode ZeroAware (Baseline, Opt Cached Prior, Opt Online Fit+Enc)
        {
            const auto sel = act_codec::Selector::ZeroAware;
            const auto bsel = to_base_selector(sel);
            const auto prior = act_codec::fit_prior(wl.data.data(), wl.data.size(), sel);
            const auto bprior = act_codec_baseline::fit_prior(wl.data.data(), wl.data.size(), bsel);
            act_codec::EncodeOptions opts;
            opts.selector = sel;
            act_codec_baseline::EncodeOptions bopts;
            bopts.selector = bsel;

            act_codec_baseline::encode(wl.data.data(), wl.data.size(), enc_base, bopts, &bprior);
            act_codec_baseline::decode(enc_base.data(), enc_base.size(), dec_base);
            const double be = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec_baseline::encode(wl.data.data(), wl.data.size(), enc_base, bopts, &bprior);
            });
            const double bd = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec_baseline::decode(enc_base.data(), enc_base.size(), dec_base);
            });
            rows.push_back({"AdaCode-Base(ZA,prior)", static_cast<double>(raw_bytes) / enc_base.size(), be, bd, dec_base == wl.data});

            act_codec::encode(wl.data.data(), wl.data.size(), enc_opt, opts, &prior);
            act_codec::decode(enc_opt.data(), enc_opt.size(), dec_opt);
            const double oe = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec::encode(wl.data.data(), wl.data.size(), enc_opt, opts, &prior);
            });
            const double od = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec::decode(enc_opt.data(), enc_opt.size(), dec_opt);
            });
            rows.push_back({"AdaCode-Opt(ZA,prior)", static_cast<double>(raw_bytes) / enc_opt.size(), oe, od, dec_opt == wl.data});

            const double ofe = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                act_codec::encode(wl.data.data(), wl.data.size(), enc_opt, opts);
            });
            act_codec::encode(wl.data.data(), wl.data.size(), enc_opt, opts);
            act_codec::decode(enc_opt.data(), enc_opt.size(), dec_opt);
            rows.push_back({"AdaCode-Opt(ZA,fit+enc)", static_cast<double>(raw_bytes) / enc_opt.size(), ofe, od, dec_opt == wl.data});
        }

#ifdef ACT_CODEC_HAS_LZ4
        {
            int csz = 0;
            const double le = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                csz = LZ4_compress_default(reinterpret_cast<const char*>(raw_u8), lz4_comp.data(), static_cast<int>(raw_bytes), static_cast<int>(lz4_comp.size()));
            });
            int dsz = 0;
            const double ld = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                dsz = LZ4_decompress_safe(lz4_comp.data(), reinterpret_cast<char*>(lz4_dec.data()), csz, static_cast<int>(raw_bytes));
            });
            const bool ok = (csz > 0) && (dsz == static_cast<int>(raw_bytes)) && (std::memcmp(lz4_dec.data(), raw_u8, raw_bytes) == 0);
            rows.push_back({"LZ4 (default)", static_cast<double>(raw_bytes) / static_cast<double>(csz), le, ld, ok});
        }
#endif

#ifdef ACT_CODEC_HAS_ZSTD
        {
            size_t csz = 0;
            const double ze = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                csz = ZSTD_compressCCtx(zstd_cctx, zstd_comp.data(), zstd_comp.size(), raw_u8, raw_bytes, 1);
            });
            size_t dsz = 0;
            const double zd = bench_gbps(raw_gb, kWarmup, kIters, [&]() {
                dsz = ZSTD_decompressDCtx(zstd_dctx, zstd_dec.data(), raw_bytes, zstd_comp.data(), csz);
            });
            const bool ok = !ZSTD_isError(csz) && !ZSTD_isError(dsz) && (dsz == raw_bytes) && (std::memcmp(zstd_dec.data(), raw_u8, raw_bytes) == 0);
            rows.push_back({"Zstd (L1, 1T)", static_cast<double>(raw_bytes) / static_cast<double>(csz), ze, zd, ok});
        }
#endif

#ifdef ACT_CODEC_HAS_ZLIB
        for (int lvl : {1, 6}) {
            uLongf csz = static_cast<uLongf>(zlib_comp.size());
            const int z_iters = (lvl == 6) ? 4 : 8;
            const double ze = bench_gbps(raw_gb, 1, z_iters, [&]() {
                csz = static_cast<uLongf>(zlib_comp.size());
                compress2(zlib_comp.data(), &csz, reinterpret_cast<const Bytef*>(raw_u8), static_cast<uLong>(raw_bytes), lvl);
            });
            uLongf dsz = static_cast<uLongf>(raw_bytes);
            const double zd = bench_gbps(raw_gb, 1, z_iters, [&]() {
                dsz = static_cast<uLongf>(raw_bytes);
                uncompress(zlib_dec.data(), &dsz, zlib_comp.data(), csz);
            });
            const bool ok = (dsz == raw_bytes) && (std::memcmp(zlib_dec.data(), raw_u8, raw_bytes) == 0);
            rows.push_back({"zlib (L" + std::to_string(lvl) + ")", static_cast<double>(raw_bytes) / static_cast<double>(csz), ze, zd, ok});
        }
#endif

        for (const auto& r : rows) {
            std::cout << std::left << std::setw(14) << wl.name
                      << std::setw(26) << r.codec
                      << std::fixed
                      << std::setw(10) << (std::to_string(r.cr).substr(0, 5) + "x")
                      << std::setw(14) << std::setprecision(2) << r.enc_gbps
                      << std::setw(14) << std::setprecision(2) << r.dec_gbps
                      << (r.exact ? "PASS" : "FAIL") << "\n";
            if (!r.exact) return 1;
        }
        std::cout << std::string(86, '-') << "\n";
    }

#ifdef ACT_CODEC_HAS_ZSTD
    ZSTD_freeCCtx(zstd_cctx);
    ZSTD_freeDCtx(zstd_dctx);
#endif
    return 0;
}
