#include "act_codec/adacode.hpp"
#include "act_codec/runtime.hpp"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

extern "C" {
size_t actc_encode(
    const uint16_t* data,
    size_t n,
    uint8_t* out,
    size_t out_cap,
    int selector,
    int block_shift,
    int num_threads);
size_t actc_decode(
    const uint8_t* in,
    size_t in_size,
    uint16_t* out,
    size_t out_cap,
    int num_threads);
}

namespace {

std::vector<uint16_t> make_swiglu_bf16(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> buf(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = rng() % 1000;
        uint16_t exp = 124;
        if (r < 25) exp = 120;
        else if (r < 100) exp = 122;
        else if (r < 245) exp = 123;
        else if (r < 480) exp = 124;
        else if (r < 730) exp = 125;
        else if (r < 895) exp = 126;
        else if (r < 970) exp = 127;
        else exp = 129;
        buf[i] = static_cast<uint16_t>(((rng() & 1u) << 15) | (exp << 7) | (rng() & 0x7Fu));
    }
    return buf;
}

template <typename Fn>
double bench_gbps(double raw_gb, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    return (raw_gb * iters) / sec;
}

}  // namespace

int main() {
    using namespace act_codec::runtime;

    std::cout << "=== Phase 0 Kernel & HostStore Microbenchmark (SIMD="
              << act_codec::simd_backend_name() << ", hw_threads="
              << act_codec::max_hardware_threads() << ", llc_mib="
              << (detect_host_llc_bytes() / (1024u * 1024u)) << ") ===\n";
    std::cout << std::left << std::setw(10) << "Size_MiB"
              << std::setw(10) << "Threads"
              << std::setw(14) << "CAPI_2Pass"
              << std::setw(14) << "ZeroCopy_1P"
              << std::setw(14) << "ZeroCopy_NT"
              << std::setw(14) << "Dec_1P"
              << std::setw(14) << "Dec_NT"
              << std::setw(14) << "Store_Sync"
              << "BitExact\n";
    std::cout << std::string(110, '-') << "\n";

    for (size_t mib : {size_t{8}, size_t{48}, size_t{192}}) {
        const size_t n = (mib * 1024u * 1024u) / 2u;
        const double raw_gb = static_cast<double>(n * 2u) / 1e9;
        const int iters = (mib == 8) ? 16 : ((mib == 48) ? 6 : 3);
        const int warmup = (mib >= 192) ? 1 : 2;

        auto src = make_swiglu_bf16(n, 42 + static_cast<uint32_t>(mib));
        const auto prior = act_codec::fit_prior_sampled(
            src.data(), n, act_codec::Selector::ContiguousOpt, 0, 1, 32);
        act_codec::EncodeOptions opts;
        opts.selector = act_codec::Selector::ContiguousOpt;

        // Allocate 64B + 12B biased buffer so sign_mass (out + 20) is 32B aligned for NT stores.
        std::vector<uint8_t> raw_backing(act_codec::encoded_max_size(n) + 128, 0);
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(raw_backing.data());
        const uintptr_t aligned64 = (base_addr + 63u) & ~uintptr_t{63u};
        uint8_t* enc_buf = reinterpret_cast<uint8_t*>(aligned64 + 12u);
        const size_t enc_cap = act_codec::encoded_max_size(n);

        std::vector<uint16_t> dec_backing(n + 32, 0);
        const uintptr_t dec_addr = reinterpret_cast<uintptr_t>(dec_backing.data());
        uint16_t* dec_buf = reinterpret_cast<uint16_t*>((dec_addr + 31u) & ~uintptr_t{31u});

        std::vector<size_t> thread_list = {1};
        const size_t hw = act_codec::max_hardware_threads();
        if (hw >= 2 && hw < 4) thread_list.push_back(hw);
        if (hw >= 4) thread_list.push_back(4);
        if (hw >= 8) thread_list.push_back(8);
        if (hw >= 12) thread_list.push_back(12);

        for (size_t thr : thread_list) {
            const double capi_gbps = bench_gbps(raw_gb, warmup, iters, [&]() {
                actc_encode(src.data(), n, enc_buf, enc_cap, 1, 10, static_cast<int>(thr));
            });
            const double zc_gbps = bench_gbps(raw_gb, warmup, iters, [&]() {
                act_codec::encode_into(src.data(), n, enc_buf, enc_cap, opts, &prior, thr, false);
            });
            const double nt_gbps = bench_gbps(raw_gb, warmup, iters, [&]() {
                act_codec::encode_into(src.data(), n, enc_buf, enc_cap, opts, &prior, thr, true);
            });
            const auto enc_res = act_codec::encode_into(src.data(), n, enc_buf, enc_cap, opts, &prior, thr, true);
            const double dec_gbps = bench_gbps(raw_gb, warmup, iters, [&]() {
                act_codec::decode_into(enc_buf, enc_res.written_bytes, dec_buf, n, thr, nullptr, false);
            });
            const double dec_nt_gbps = bench_gbps(raw_gb, warmup, iters, [&]() {
                act_codec::decode_into(enc_buf, enc_res.written_bytes, dec_buf, n, thr, nullptr, true);
            });
            const bool exact = (std::memcmp(dec_buf, src.data(), n * 2) == 0);

            HostStoreConfig scfg;
            scfg.num_workers = thr;
            scfg.arena_chunk_bytes = 16u * 1024u * 1024u;
            CompressedHostStore store(scfg);
            // Warmup cold prior
            auto warm = store.encode_sync(1, src.data(), n);
            store.free_slot(warm.slot_id);
            const double store_gbps = bench_gbps(raw_gb, 1, iters, [&]() {
                auto r = store.encode_sync(1, src.data(), n);
                store.free_slot(r.slot_id);
            });

            std::cout << std::left << std::setw(10) << mib
                      << std::setw(10) << thr
                      << std::fixed << std::setprecision(2)
                      << std::setw(14) << capi_gbps
                      << std::setw(14) << zc_gbps
                      << std::setw(14) << nt_gbps
                      << std::setw(14) << dec_gbps
                      << std::setw(14) << dec_nt_gbps
                      << std::setw(14) << store_gbps
                      << (exact ? "PASS" : "FAIL") << "\n";
            if (!exact) return 1;
        }
    }
    return 0;
}
