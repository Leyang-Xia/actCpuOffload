// Small-sample PivCo BF16 timing + payload dump. warmup=1, repeats=5, median.
#include "act_codec/pivco_bf16.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace act_codec::pivco_bf16;


static inline uint64_t now_ns() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}
static uint64_t median_of(std::vector<uint64_t> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
static std::vector<uint16_t> load_slice(const std::string& bin, uint64_t offset, size_t nbytes) {
    std::ifstream in(bin, std::ios::binary);
    if (!in) throw std::runtime_error("open " + bin);
    std::vector<uint16_t> v(nbytes / 2);
    in.seekg(static_cast<std::streamoff>(offset));
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(nbytes));
    if (!in) throw std::runtime_error("read " + bin);
    return v;
}
static void dump(const std::string& path, const std::vector<uint8_t>& b) {
    std::ofstream o(path, std::ios::binary);
    o.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
}
static bool bitexact(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t nbytes) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), nbytes) == 0;
}

struct Sample {
    const char* tag;
    const char* rel;
    int ti;
    uint64_t off;
    size_t nbytes;
    int prev_ti;
    uint64_t prev_off;
    size_t prev_nbytes;
};

template <typename F>
static uint64_t time_median(F&& f) {
    f();  // warmup=1
    std::vector<uint64_t> t;
    for (int r = 0; r < 5; ++r) {
        const uint64_t a = now_ns();
        f();
        t.push_back(now_ns() - a);
    }
    return median_of(t);
}

#ifdef HAVE_PROFILE
static const char* kSegNames[10] = {"hist", "prior_table", "thread_create", "parallel_wall", "serial_block_wall",
                                    "block_cpu_sum", "block_alloc_sum", "pivco_codec_sum", "split_merge_sum", "concat"};
static void segments(const char* tag, const char* mode, const char* op, int threads,
                     const std::vector<uint16_t>& vals, const Prior* prior, const std::vector<uint8_t>& payload) {
    void* prof = mt_segment_profile_create();
    std::vector<uint64_t> seg[10];
    std::vector<uint64_t> total;
    uint32_t meta_last[3] = {};
    std::vector<uint8_t> enc;
    std::vector<uint16_t> dec;
    auto once = [&](bool record) {
        mt_segment_profile_reset(prof);
        set_mt_segment_profile(prof);
        const uint64_t a = now_ns();
        if (std::strcmp(op, "enc") == 0)
            encode_parallel(vals.data(), vals.size(), enc, static_cast<size_t>(threads), EncodeOptions{}, prior);
        else
            (void)decode_parallel(payload.data(), payload.size(), dec, static_cast<size_t>(threads));
        const uint64_t b = now_ns();
        set_mt_segment_profile(nullptr);
        if (record) {
            uint64_t out[12] = {}; uint32_t meta[3] = {};
            mt_segment_profile_read(prof, out, meta);
            for (int i = 0; i < 10; ++i) seg[i].push_back(out[i]);
            for (int i = 0; i < 3; ++i) meta_last[i] = meta[i];
            total.push_back(b - a);
        }
    };
    once(false);
    for (int r = 0; r < 5; ++r) once(true);
    std::printf("SEG,%s,%s,%s,%dT,blocks=%u,workers=%u,total_ns=%llu", tag, mode, op, threads,
                meta_last[0], meta_last[1], (unsigned long long)median_of(total));
    for (int i = 0; i < 10; ++i) std::printf(",%s=%llu", kSegNames[i], (unsigned long long)median_of(seg[i]));
    std::printf("\n");
    mt_segment_profile_destroy(prof);
}
#endif

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <label> <outdir>\n", argv[0]); return 2; }
    const std::string label = argv[1];
    const std::string outdir = argv[2];
    std::printf("ISA,%s,bf16_simd=%s,pivco_prims=%s\n", label.c_str(), bf16_simd_backend_name(), pivco_prims_backend_name());
#ifdef HAVE_PROFILE
    std::printf("POOL_META,%s,resident=%zu,max_workers=%zu\n", label.c_str(),
                mt_pool_resident_threads(), mt_pool_resident_threads() + 1);
    (void)mt_pool_empty_run(4, 2, 2);
    std::printf("EMPTY_DEFAULT_POOL,%s,request=4,median_ns=%llu\n", label.c_str(),
                (unsigned long long)mt_pool_empty_run(4, 1, 5));
    std::printf("EMPTY_DEFAULT_POOL,%s,request=2,median_ns=%llu\n", label.c_str(),
                (unsigned long long)mt_pool_empty_run(2, 1, 5));
    std::printf("EMPTY_SIZED_POOL,%s,permanent=3,request=4,median_ns=%llu\n", label.c_str(),
                (unsigned long long)mt_pool_empty_run_sized(3, 4, 1, 5));
#endif
    const std::string raw = "/home/leyang/projects/actCpuOffload/data/raw/gpu_activation_datasets/";
    const Sample samples[] = {
        {"8KiB_1block", "granite-3.1-1b-a400m-base/saved/moe_experts.bf16", 10, 24182784ull, 8192, 9, 19988480ull, 4194304},
        {"512KiB", "granite-3.1-1b-a400m-base/saved/moe_experts.bf16", 2, 65536ull, 524288, 1, 32768ull, 32768},
        {"1MiB", "granite-3.1-1b-a400m-base/saved/attn_qkv_proj.bf16", 1, 1048576ull, 1048576, 0, 0ull, 1048576},
        {"2MiB", "opt-1.3b/saved/attn_core.bf16", 1, 2097152ull, 2097152, 0, 0ull, 2097152},
        {"4MiB", "granite-3.1-1b-a400m-base/saved/mlp_act_fn.bf16", 1, 4194304ull, 4194304, 0, 0ull, 4194304},
    };
    EncodeOptions opts;
    for (const auto& s : samples) {
        const auto vals = load_slice(raw + s.rel, s.off, s.nbytes);
        const auto prev = load_slice(raw + s.rel, s.prev_off, s.prev_nbytes);
        const Prior prior = fit_prior(prev.data(), prev.size());  // built before timing, not included
        uint32_t hist[256];
        compute_exponent_histogram(vals.data(), vals.size(), hist);
        bool covers = prior.num_symbols >= 2;
        for (int e = 0; e < 256 && covers; ++e) if (hist[e] > 0 && prior.code_lens[e] == 0) covers = false;

        std::vector<uint8_t> on1, on4, ru1, ru4;
        encode(vals.data(), vals.size(), on1, opts);
        encode_parallel(vals.data(), vals.size(), on4, 4, opts);
        encode_parallel(vals.data(), vals.size(), ru1, 1, opts, &prior);
        encode_parallel(vals.data(), vals.size(), ru4, 4, opts, &prior);
        const std::string base = outdir + "/" + label + "_" + s.tag;
        dump(base + "_online1t.bin", on1);
        dump(base + "_online4t.bin", on4);
        dump(base + "_reuse1t.bin", ru1);
        dump(base + "_reuse4t.bin", ru4);

        std::vector<uint16_t> d;
        const bool rt_on1 = decode(on1.data(), on1.size(), d) && bitexact(d, vals, s.nbytes);
        const bool rt_on4 = decode_parallel(on4.data(), on4.size(), d, 4) && bitexact(d, vals, s.nbytes);
        const bool rt_ru1 = decode(ru1.data(), ru1.size(), d) && bitexact(d, vals, s.nbytes);
        const bool rt_ru4 = decode_parallel(ru4.data(), ru4.size(), d, 4) && bitexact(d, vals, s.nbytes);
        const bool same_on = on1 == on4;
        const bool same_ru = ru1 == ru4;
        const uint32_t nb = static_cast<uint32_t>((vals.size() + 32767) / 32768);
        std::printf("CHECK,%s,%s,ti=%d,prev_ti=%d,orig=%zu,blocks=%u,online_bytes=%zu,reuse_bytes=%zu,reuse_prior_covers=%d,"
                    "online_1t_eq_4t=%d,reuse_1t_eq_4t=%d,rt_online_1t=%d,rt_online_4t=%d,rt_reuse_1t=%d,rt_reuse_4t=%d\n",
                    label.c_str(), s.tag, s.ti, s.prev_ti, s.nbytes, nb, on1.size(), ru1.size(), covers ? 1 : 0,
                    same_on ? 1 : 0, same_ru ? 1 : 0, rt_on1 ? 1 : 0, rt_on4 ? 1 : 0, rt_ru1 ? 1 : 0, rt_ru4 ? 1 : 0);

        std::vector<uint8_t> enc;
        std::vector<uint16_t> dec;
        for (int th : {1, 4}) {
            const uint64_t oe = time_median([&] { encode_parallel(vals.data(), vals.size(), enc, static_cast<size_t>(th), opts); });
            const uint64_t od = time_median([&] { (void)decode_parallel(on1.data(), on1.size(), dec, static_cast<size_t>(th)); });
            const uint64_t re = time_median([&] { encode_parallel(vals.data(), vals.size(), enc, static_cast<size_t>(th), opts, &prior); });
            const uint64_t rd = time_median([&] { (void)decode_parallel(ru1.data(), ru1.size(), dec, static_cast<size_t>(th)); });
            auto mbps = [&](uint64_t ns) { return static_cast<double>(s.nbytes) * 1e3 / static_cast<double>(ns); };
            std::printf("TIME,%s,%s,%dT,online_enc_ns=%llu,online_dec_ns=%llu,reuse_enc_ns=%llu,reuse_dec_ns=%llu,"
                        "online_enc_MBps=%.1f,online_dec_MBps=%.1f,reuse_enc_MBps=%.1f,reuse_dec_MBps=%.1f\n",
                        label.c_str(), s.tag, th, (unsigned long long)oe, (unsigned long long)od,
                        (unsigned long long)re, (unsigned long long)rd, mbps(oe), mbps(od), mbps(re), mbps(rd));
        }
#ifdef HAVE_PROFILE
        for (int th : {1, 4}) {
            segments(s.tag, "online", "enc", th, vals, nullptr, on1);
            segments(s.tag, "online", "dec", th, vals, nullptr, on1);
            segments(s.tag, "reuse", "enc", th, vals, &prior, ru1);
            segments(s.tag, "reuse", "dec", th, vals, &prior, ru1);
        }
#endif
    }
#ifdef HAVE_PROFILE
    std::printf("POOL_EMPTY,%s,workers=4,median_ns=%llu\n", label.c_str(), (unsigned long long)mt_pool_empty_run(4, 1, 5));
    std::printf("POOL_EMPTY,%s,workers=2,median_ns=%llu\n", label.c_str(), (unsigned long long)mt_pool_empty_run(2, 1, 5));
#endif
    return 0;
}
