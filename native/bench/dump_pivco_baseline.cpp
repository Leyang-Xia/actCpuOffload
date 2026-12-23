#include "act_codec/pivco_bf16.hpp"

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include <sstream>

using namespace act_codec::pivco_bf16;

// FNV-1a 64
static uint64_t fnv1a64(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <index.jsonl> <bin> <out.jsonl> [max_tensors]\n", argv[0]);
        return 2;
    }
    const std::string index_path = argv[1];
    const std::string bin_path = argv[2];
    const std::string out_path = argv[3];
    const int max_n = argc > 4 ? std::atoi(argv[4]) : -1;

    std::ifstream idx(index_path);
    std::ofstream out(out_path);
    std::ifstream bin(bin_path, std::ios::binary);
    if (!idx || !out || !bin) { std::fprintf(stderr, "open failed\n"); return 1; }

    EncodeOptions opts;
    std::string line;
    int ti = 0, ok = 0;
    std::printf("bf16_simd=%s pivco_prims=%s\n", bf16_simd_backend_name(), pivco_prims_backend_name());
    while (std::getline(idx, line)) {
        if (line.empty()) continue;
        if (max_n >= 0 && ti >= max_n) break;
        // minimal JSON field scrape: "offset": N, "nbytes" or derive from shape — index uses offset; nbytes via orig in compare.
        // Our saved index typically has offset and we need nbytes. Parse crudely.
        auto find_num = [&](const char* key) -> int64_t {
            auto pos = line.find(key);
            if (pos == std::string::npos) return -1;
            pos = line.find(':', pos);
            if (pos == std::string::npos) return -1;
            ++pos;
            while (pos < line.size() && (line[pos]==' '||line[pos]=='\t')) ++pos;
            return std::strtoll(line.c_str()+pos, nullptr, 10);
        };
        int64_t offset = find_num("\"offset\"");
        int64_t nbytes = find_num("\"nbytes\"");
        if (nbytes < 0) {
            // try numel*2 from shape product if present — fallback skip
            // Many indexes store only offset; nbytes may be absent. Try "byte_length" or compute later.
            nbytes = find_num("\"byte_length\"");
        }
        if (offset < 0) { ++ti; continue; }
        if (nbytes <= 0) { ++ti; continue; }
        // dtype filter: skip non-bf16 lines if tagged
        if (line.find("bool") != std::string::npos && line.find("bfloat16") == std::string::npos) { ++ti; continue; }
        if (line.find("\"dtype\": \"bool\"") != std::string::npos) { ++ti; continue; }
        if (line.find("int64") != std::string::npos || line.find("int32") != std::string::npos || line.find("uint64") != std::string::npos) {
            if (line.find("bfloat16") == std::string::npos) { ++ti; continue; }
        }

        std::vector<uint16_t> vals(static_cast<size_t>(nbytes) / 2);
        bin.seekg(static_cast<std::streamoff>(offset));
        bin.read(reinterpret_cast<char*>(vals.data()), nbytes);
        if (!bin) { std::fprintf(stderr, "read fail ti=%d\n", ti); return 1; }

        std::vector<uint8_t> enc1, enc4;
        encode(vals.data(), vals.size(), enc1, opts);
        encode_parallel(vals.data(), vals.size(), enc4, 4, opts);
        const bool same = enc1.size()==enc4.size() && std::memcmp(enc1.data(), enc4.data(), enc1.size())==0;
        std::vector<uint16_t> dec;
        const bool rt = decode(enc1.data(), enc1.size(), dec) && dec.size()==vals.size() &&
                        std::memcmp(dec.data(), vals.data(), nbytes)==0;
        out << "{\"tensor_index\":" << ti
            << ",\"offset\":" << offset
            << ",\"orig_bytes\":" << nbytes
            << ",\"comp_bytes\":" << enc1.size()
            << ",\"fnv1a64\":" << fnv1a64(enc1.data(), enc1.size())
            << ",\"enc1_eq_enc4\":" << (same? "true":"false")
            << ",\"roundtrip_ok\":" << (rt? "true":"false")
            << "}\n";
        ++ok; ++ti;
        if ((ok % 200) == 0) std::fprintf(stderr, "dumped %d\n", ok);
    }
    std::fprintf(stderr, "done ok=%d\n", ok);
    return 0;
}
