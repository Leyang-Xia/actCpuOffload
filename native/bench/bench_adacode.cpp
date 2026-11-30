#include "act_codec/adacode.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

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

}  // namespace

int main() {
    constexpr size_t kElements = 4u * 1024u * 1024u;  // 8 MiB per buffer
    constexpr int kIters = 10;
    const double raw_gb = static_cast<double>(kElements * 2ull) / 1e9;

    std::vector<Workload> workloads;
    for (const std::string& name : {"rmsnorm", "swiglu", "relu_sparse", "moe_expert", "random_noise"}) {
        workloads.push_back(make_workload(name, kElements, 42));
    }

    std::cout << "=== Native C++17 AdaCode Benchmark (" << (kElements * 2 / (1024 * 1024)) << " MiB buffers, " << kIters
              << " iters, SIMD=" << act_codec::simd_backend_name() << ") ===\n";
    std::cout << std::left << std::setw(14) << "Workload"
              << std::setw(16) << "Selector"
              << std::setw(8) << "Mode"
              << std::setw(10) << "CR"
              << std::setw(13) << "Enc_1T(GB/s)"
              << std::setw(13) << "Enc_4T(GB/s)"
              << std::setw(13) << "Dec_1T(GB/s)"
              << std::setw(13) << "Dec_4T(GB/s)"
              << "BitExact\n";
    std::cout << std::string(109, '-') << "\n";

    for (const auto& wl : workloads) {
        for (auto sel : {act_codec::Selector::AdacodeTopK, act_codec::Selector::ContiguousOpt, act_codec::Selector::ZeroAware}) {
            act_codec::EncodeOptions opts;
            opts.selector = sel;
            const auto prior = act_codec::fit_prior(wl.data.data(), wl.data.size(), sel);

            std::vector<uint8_t> encoded;
            act_codec::encode(wl.data.data(), wl.data.size(), encoded, opts, &prior);

            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                act_codec::encode(wl.data.data(), wl.data.size(), encoded, opts, &prior);
            }
            auto t1 = std::chrono::steady_clock::now();
            const double enc_sec = std::chrono::duration<double>(t1 - t0).count();
            const double enc_gbps = (raw_gb * kIters) / enc_sec;

            act_codec::encode_parallel(wl.data.data(), wl.data.size(), encoded, 4, opts, &prior);
            auto t1p0 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                act_codec::encode_parallel(wl.data.data(), wl.data.size(), encoded, 4, opts, &prior);
            }
            auto t1p1 = std::chrono::steady_clock::now();
            const double enc4_sec = std::chrono::duration<double>(t1p1 - t1p0).count();
            const double enc4_gbps = (raw_gb * kIters) / enc4_sec;

            std::vector<uint16_t> decoded;
            act_codec::Header hdr;
            act_codec::decode(encoded.data(), encoded.size(), decoded, &hdr);
            auto t2 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                act_codec::decode(encoded.data(), encoded.size(), decoded, &hdr);
            }
            auto t3 = std::chrono::steady_clock::now();
            const double dec1_sec = std::chrono::duration<double>(t3 - t2).count();
            const double dec1_gbps = (raw_gb * kIters) / dec1_sec;

            act_codec::decode_parallel(encoded.data(), encoded.size(), decoded, 4, &hdr);
            auto t4 = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                act_codec::decode_parallel(encoded.data(), encoded.size(), decoded, 4, &hdr);
            }
            auto t5 = std::chrono::steady_clock::now();
            const double dec4_sec = std::chrono::duration<double>(t5 - t4).count();
            const double dec4_gbps = (raw_gb * kIters) / dec4_sec;

            const bool exact = (decoded == wl.data);
            const double cr = static_cast<double>(wl.data.size() * 2ull) / static_cast<double>(encoded.size());
            std::string mode = (hdr.nbits == 0) ? "RAW" : (std::to_string(hdr.nbits) + "b" + ((hdr.flags & act_codec::kFlagZeroAware) ? "+Z" : ""));

            std::cout << std::left << std::setw(14) << wl.name
                      << std::setw(16) << selector_name(sel)
                      << std::setw(8) << mode
                      << std::setw(10) << (std::to_string(cr).substr(0, 5) + "x")
                      << std::setw(13) << std::fixed << std::setprecision(2) << enc_gbps
                      << std::setw(13) << std::fixed << std::setprecision(2) << enc4_gbps
                      << std::setw(13) << std::fixed << std::setprecision(2) << dec1_gbps
                      << std::setw(13) << std::fixed << std::setprecision(2) << dec4_gbps
                      << (exact ? "PASS" : "FAIL") << "\n";
            if (!exact) return 1;
        }
    }
    return 0;
}
