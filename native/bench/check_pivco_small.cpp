#include "act_codec/pivco_bf16.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace act_codec::pivco_bf16;
static uint64_t fnv1a64(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
static std::vector<uint16_t> load_slice(const std::string& bin, uint64_t offset, size_t nbytes) {
    std::ifstream in(bin, std::ios::binary);
    std::vector<uint16_t> vals(nbytes / 2);
    in.seekg(static_cast<std::streamoff>(offset));
    in.read(reinterpret_cast<char*>(vals.data()), static_cast<std::streamsize>(nbytes));
    if (!in) throw std::runtime_error("read failed");
    return vals;
}
struct Case { const char* tag; const char* bin; uint64_t offset; size_t nbytes; };
int main() {
    std::printf("bf16_simd=%s pivco_prims=%s\n", bf16_simd_backend_name(), pivco_prims_backend_name());
    const char* raw = "/home/leyang/projects/actCpuOffload/data/raw/gpu_activation_datasets";
    Case cases[] = {
        {"8KiB_1block", "/granite-3.1-1b-a400m-base/saved/moe_experts.bf16", 24182784ull, 8192ull},
        {"512KiB", "/granite-3.1-1b-a400m-base/saved/moe_experts.bf16", 65536ull, 524288ull},
        {"1MiB", "/granite-3.1-1b-a400m-base/saved/attn_qkv_proj.bf16", 0ull, 1048576ull},
        {"2MiB", "/opt-1.3b/saved/attn_core.bf16", 0ull, 2097152ull},
        {"4MiB", "/granite-3.1-1b-a400m-base/saved/moe_experts.bf16", 0ull, 4194304ull},
    };
    EncodeOptions opts;
    int fail = 0;
    for (const auto& c : cases) {
        std::string bin = std::string(raw) + c.bin;
        auto vals = load_slice(bin, c.offset, c.nbytes);
        std::vector<uint8_t> enc1, enc4;
        encode(vals.data(), vals.size(), enc1, opts);
        encode_parallel(vals.data(), vals.size(), enc4, 4, opts);
        const bool same = enc1.size() == enc4.size() &&
                          std::memcmp(enc1.data(), enc4.data(), enc1.size()) == 0;
        std::vector<uint16_t> dec1, dec4;
        const bool rt1 = decode(enc1.data(), enc1.size(), dec1) &&
                         dec1.size() == vals.size() &&
                         std::memcmp(dec1.data(), vals.data(), c.nbytes) == 0;
        const bool rt4 = decode_parallel(enc4.data(), enc4.size(), dec4, 4) &&
                         dec4.size() == vals.size() &&
                         std::memcmp(dec4.data(), vals.data(), c.nbytes) == 0;
        const uint64_t h = fnv1a64(enc1.data(), enc1.size());
        std::printf("%s orig=%zu comp=%zu fnv=%llu same_1t_4t=%d rt1=%d rt4=%d\n",
                    c.tag, c.nbytes, enc1.size(), (unsigned long long)h,
                    same ? 1 : 0, rt1 ? 1 : 0, rt4 ? 1 : 0);
        if (!same || !rt1 || !rt4) ++fail;
    }
    std::printf(fail ? "CHECK_FAIL\n" : "CHECK_OK\n");
    return fail ? 1 : 0;
}
