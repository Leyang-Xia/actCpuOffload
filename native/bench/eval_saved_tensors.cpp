#include "act_codec/pivco_bf16.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct TensorRec {
    std::string name;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    std::string dtype;
    std::string shape;
};

// Minimal JSONL field extractors (no external JSON dependency).
bool extract_u64(const std::string& line, const char* key, uint64_t& out) {
    const std::string pat = std::string("\"") + key + "\":";
    auto pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < line.size() && (line[pos] == ' ')) ++pos;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(line.c_str() + pos, &end, 10);
    if (end == line.c_str() + pos) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool extract_str(const std::string& line, const char* key, std::string& out) {
    const std::string pat = std::string("\"") + key + "\":\"";
    auto pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    auto end = line.find('"', pos);
    if (end == std::string::npos) return false;
    out = line.substr(pos, end - pos);
    return true;
}

bool load_index(const std::string& path, std::vector<TensorRec>& out) {
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    size_t idx = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        TensorRec r;
        r.name = path + "#" + std::to_string(idx++);
        if (!extract_u64(line, "offset", r.offset)) continue;
        if (!extract_u64(line, "nbytes", r.nbytes)) continue;
        extract_str(line, "dtype", r.dtype);
        // Keep raw shape substring if present for logging.
        auto sp = line.find("\"shape\"");
        if (sp != std::string::npos) r.shape = line.substr(sp, std::min<size_t>(80, line.size() - sp));
        out.push_back(std::move(r));
    }
    return true;
}

bool read_tensor_u16(const std::string& bin_path, const TensorRec& rec, std::vector<uint16_t>& out) {
    if (rec.nbytes % 2 != 0) return false;
    std::ifstream in(bin_path, std::ios::binary);
    if (!in) return false;
    in.seekg(static_cast<std::streamoff>(rec.offset), std::ios::beg);
    if (!in) return false;
    const size_t n = static_cast<size_t>(rec.nbytes / 2);
    out.resize(n);
    if (n > 0 && !in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(rec.nbytes))) {
        return false;
    }
    return true;
}

struct Stats {
    size_t files = 0;
    size_t tensors = 0;
    size_t passed = 0;
    size_t failed = 0;
    size_t skipped = 0;
    uint64_t orig_bytes = 0;
    uint64_t comp_bytes = 0;
    size_t special_tensors = 0;
};

bool has_special(const std::vector<uint16_t>& v) {
    for (uint16_t x : v) {
        const uint8_t exp = static_cast<uint8_t>((x >> 7) & 0xFF);
        const uint8_t mant = static_cast<uint8_t>(x & 0x7F);
        if (exp == 0) return true;           // ±0 / subnormal
        if (exp == 0xFF) return true;        // Inf / NaN
        (void)mant;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: eval_saved_tensors <model_saved_dir> [max_tensors_per_file]\n"
                  << "  Scans *.bf16 + *.bf16.index.jsonl only; skips .bool/.i64/.i32/.u64.\n";
        return 2;
    }
    const std::string saved_dir = argv[1];
    const size_t max_per_file = (argc >= 3) ? static_cast<size_t>(std::stoull(argv[2])) : 0;

    std::cout << "bf16_simd=" << act_codec::pivco_bf16::bf16_simd_backend_name()
              << " pivco_prims=" << act_codec::pivco_bf16::pivco_prims_backend_name()
              << " default_block=" << act_codec::pivco_bf16::kDefaultBlockSize
              << "\n";

    // Enumerate .bf16.index.jsonl via /bin/ls through popen for portability.
    std::string cmd = "ls -1 " + saved_dir + "/*.bf16.index.jsonl 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) {
        std::cerr << "Failed to list index files\n";
        return 1;
    }
    Stats st;
    char buf[4096];
    while (fgets(buf, sizeof(buf), pipe)) {
        std::string index_path(buf);
        while (!index_path.empty() && (index_path.back() == '\n' || index_path.back() == '\r')) {
            index_path.pop_back();
        }
        if (index_path.empty()) continue;
        // Skip non-bf16 by filename.
        if (index_path.find(".bf16.index.jsonl") == std::string::npos) {
            ++st.skipped;
            continue;
        }
        if (index_path.find(".bool.") != std::string::npos ||
            index_path.find(".i64.") != std::string::npos ||
            index_path.find(".i32.") != std::string::npos ||
            index_path.find(".u64.") != std::string::npos) {
            ++st.skipped;
            continue;
        }

        std::string bin_path = index_path;
        const std::string suffix = ".index.jsonl";
        if (bin_path.size() > suffix.size() &&
            bin_path.compare(bin_path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            bin_path.resize(bin_path.size() - suffix.size());
        }

        std::vector<TensorRec> recs;
        if (!load_index(index_path, recs)) {
            std::cerr << "Failed to read index " << index_path << "\n";
            return 1;
        }
        ++st.files;

        size_t n_take = recs.size();
        if (max_per_file > 0 && n_take > max_per_file) n_take = max_per_file;

        for (size_t i = 0; i < n_take; ++i) {
            const auto& rec = recs[i];
            ++st.tensors;
            std::vector<uint16_t> vals;
            if (!read_tensor_u16(bin_path, rec, vals)) {
                std::cerr << "FAIL read " << bin_path << " offset=" << rec.offset
                          << " nbytes=" << rec.nbytes << "\n";
                ++st.failed;
                continue;
            }
            if (has_special(vals)) ++st.special_tensors;

            act_codec::pivco_bf16::EncodeOptions opts;
            opts.fallback_on_expansion = true;

            std::vector<uint8_t> enc1, enc4;
            act_codec::pivco_bf16::encode(vals.data(), vals.size(), enc1, opts);
            act_codec::pivco_bf16::encode_parallel(vals.data(), vals.size(), enc4, 4, opts);
            if (enc1 != enc4) {
                std::cerr << "FAIL 1T vs 4T encode mismatch " << bin_path
                          << " tensor#" << i << " nbytes=" << rec.nbytes << "\n";
                ++st.failed;
                continue;
            }

            std::vector<uint16_t> dec1, dec4;
            act_codec::pivco_bf16::Header h1{}, h4{};
            const bool ok1 = act_codec::pivco_bf16::decode(enc1.data(), enc1.size(), dec1, &h1);
            const bool ok4 = act_codec::pivco_bf16::decode_parallel(enc4.data(), enc4.size(), dec4, 4, &h4);
            if (!ok1 || !ok4 || dec1 != vals || dec4 != vals) {
                std::cerr << "FAIL roundtrip " << bin_path << " tensor#" << i
                          << " nbytes=" << rec.nbytes << " ok1=" << ok1 << " ok4=" << ok4 << "\n";
                ++st.failed;
                continue;
            }

            // Cross-block path: force smaller blocks when tensor is large enough.
            if (vals.size() > 4096) {
                opts.block_size = 1024;
                std::vector<uint8_t> encb;
                act_codec::pivco_bf16::encode(vals.data(), vals.size(), encb, opts);
                std::vector<uint16_t> decb;
                if (!act_codec::pivco_bf16::decode(encb.data(), encb.size(), decb) || decb != vals) {
                    std::cerr << "FAIL cross-block roundtrip " << bin_path << " tensor#" << i << "\n";
                    ++st.failed;
                    continue;
                }
            }

            st.orig_bytes += rec.nbytes;
            st.comp_bytes += enc1.size();
            ++st.passed;
        }
    }
    pclose(pipe);

    const double rate = act_codec::pivco_bf16::compression_rate_percent(st.orig_bytes, st.comp_bytes);
    std::cout << "files=" << st.files
              << " tensors=" << st.tensors
              << " passed=" << st.passed
              << " failed=" << st.failed
              << " skipped_non_bf16_paths=" << st.skipped
              << " tensors_with_special_exp=" << st.special_tensors
              << " orig_bytes=" << st.orig_bytes
              << " comp_bytes=" << st.comp_bytes
              << " comp_rate_pct=" << rate
              << "\n";
    return st.failed == 0 ? 0 : 1;
}
