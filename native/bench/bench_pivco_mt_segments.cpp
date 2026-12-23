#include "act_codec/pivco_bf16.hpp"

#include <atomic>
#include <algorithm>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace act_codec::pivco_bf16;

static uint64_t median_u64(std::vector<uint64_t> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static std::vector<uint16_t> load_bf16_slice(const std::string& bin, uint64_t offset, size_t nbytes) {
    std::ifstream in(bin, std::ios::binary);
    if (!in) throw std::runtime_error("open failed: " + bin);
    in.seekg(static_cast<std::streamoff>(offset));
    std::vector<uint16_t> vals(nbytes / 2);
    in.read(reinterpret_cast<char*>(vals.data()), static_cast<std::streamsize>(nbytes));
    if (!in) throw std::runtime_error("read failed");
    return vals;
}

struct Agg {
    uint64_t hist=0, prior=0, create=0, par_wall=0, serial=0, cpu=0, alloc=0, pivco=0, split=0, concat=0;
    uint32_t blocks=0, workers=0, n=0;
};

static void add_read(void* prof, Agg& a) {
    uint64_t out[12]={}; uint32_t meta[3]={};
    mt_segment_profile_read(prof, out, meta);
    a.hist+=out[0]; a.prior+=out[1]; a.create+=out[2]; a.par_wall+=out[3]; a.serial+=out[4];
    a.cpu+=out[5]; a.alloc+=out[6]; a.pivco+=out[7]; a.split+=out[8]; a.concat+=out[9];
    a.blocks=meta[0]; a.workers=meta[1]; a.n++;
}

static void print_agg(const char* tag, const Agg& a, size_t orig_bytes) {
    if (a.n==0) return;
    const double inv = 1.0 / a.n;
    std::printf("%s calls=%u blocks=%u workers=%u orig_bytes=%zu\n", tag, a.n, a.blocks, a.workers, orig_bytes);
    std::printf("  hist_ns=%.0f prior_table_ns=%.0f thread_create_ns=%.0f\n", a.hist*inv, a.prior*inv, a.create*inv);
    std::printf("  parallel_wall_ns=%.0f serial_block_wall_ns=%.0f block_cpu_sum_ns=%.0f\n", a.par_wall*inv, a.serial*inv, a.cpu*inv);
    std::printf("  block_alloc_ns=%.0f pivco_codec_ns=%.0f split_or_merge_ns=%.0f concat_ns=%.0f\n", a.alloc*inv, a.pivco*inv, a.split*inv, a.concat*inv);
    const double total = (a.hist+a.prior+a.par_wall+a.serial+a.concat)*inv;
    // Note: parallel_wall already includes create+work+join; serial used for 1T.
    std::printf("  approx_accounted_wall_ns=%.0f (hist+prior+par_or_serial+concat)\n", total);
}

int main(int argc, char** argv) {
    std::printf("bf16_simd=%s pivco_prims=%s\n", bf16_simd_backend_name(), pivco_prims_backend_name());
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s <bin> <offset> <nbytes> <repeats>\n", argv[0]);
        return 2;
    }
    const std::string bin = argv[1];
    const uint64_t offset = std::strtoull(argv[2], nullptr, 10);
    const size_t nbytes = static_cast<size_t>(std::strtoull(argv[3], nullptr, 10));
    const int repeats = std::atoi(argv[4]);
    auto vals = load_bf16_slice(bin, offset, nbytes);
    EncodeOptions opts;
    std::vector<uint8_t> enc;
    std::vector<uint16_t> dec;

    // warmup without profile
    encode_parallel(vals.data(), vals.size(), enc, 1, opts);
    encode_parallel(vals.data(), vals.size(), enc, 4, opts);

    void* prof = mt_segment_profile_create();
    for (int threads : {1, 4}) {
        Agg enc_a{}, dec_a{};
        std::vector<uint64_t> enc_total, dec_total;
        for (int r = 0; r < repeats; ++r) {
            mt_segment_profile_reset(prof);
            set_mt_segment_profile(prof);
            const auto t0 = std::chrono::steady_clock::now();
            encode_parallel(vals.data(), vals.size(), enc, static_cast<size_t>(threads), opts);
            const auto t1 = std::chrono::steady_clock::now();
            set_mt_segment_profile(nullptr);
            add_read(prof, enc_a);
            enc_total.push_back(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1-t0).count()));

            mt_segment_profile_reset(prof);
            set_mt_segment_profile(prof);
            const auto d0 = std::chrono::steady_clock::now();
            if (!decode_parallel(enc.data(), enc.size(), dec, static_cast<size_t>(threads))) {
                std::fprintf(stderr, "decode failed\n");
                return 1;
            }
            const auto d1 = std::chrono::steady_clock::now();
            set_mt_segment_profile(nullptr);
            add_read(prof, dec_a);
            dec_total.push_back(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(d1-d0).count()));
        }
        std::printf("\n=== threads=%d comp_bytes=%zu median_enc_ns=%llu median_dec_ns=%llu ===\n",
                    threads, enc.size(),
                    (unsigned long long)median_u64(enc_total),
                    (unsigned long long)median_u64(dec_total));
        print_agg("ENCODE", enc_a, nbytes);
        print_agg("DECODE", dec_a, nbytes);
        // empty thread create baseline
        std::vector<uint64_t> creates;
        for (int r = 0; r < repeats; ++r) {
            const auto c0 = std::chrono::steady_clock::now();
            std::vector<std::thread> ths;
            ths.reserve(static_cast<size_t>(threads));
            std::atomic<int> sink{0};
            for (int t = 0; t < threads; ++t) ths.emplace_back([&]{ sink.fetch_add(1); });
            for (auto& th : ths) th.join();
            const auto c1 = std::chrono::steady_clock::now();
            creates.push_back(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(c1-c0).count()));
            (void)sink.load();
        }
        std::printf("EMPTY_std_thread_create_join_median_ns=%llu (threads=%d)\n",
                    (unsigned long long)median_u64(creates), threads);
    }
    mt_segment_profile_destroy(prof);
    return 0;
}
