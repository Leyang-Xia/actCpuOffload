#include "act_codec/adacode.hpp"
#include "act_codec/pivco_bf16.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <set>
#include <utility>

namespace {

using Clock = std::chrono::steady_clock;

struct TensorRec {
    size_t index = 0;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    int64_t step = -1;
    std::string layer;
    std::string shape;
    std::string dtype;
    std::string operator_name;
};

bool extract_u64(const std::string& line, const char* key, uint64_t& out) {
    const std::string pat = std::string("\"") + key + "\":";
    auto pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < line.size() && line[pos] == ' ') ++pos;
    char* end = nullptr;
    unsigned long long v = std::strtoull(line.c_str() + pos, &end, 10);
    if (end == line.c_str() + pos) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool extract_i64(const std::string& line, const char* key, int64_t& out) {
    const std::string pat = std::string("\"") + key + "\":";
    auto pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < line.size() && line[pos] == ' ') ++pos;
    if (pos < line.size() && line[pos] == 'n') {
        out = -1;
        return true;
    }
    char* end = nullptr;
    long long v = std::strtoll(line.c_str() + pos, &end, 10);
    if (end == line.c_str() + pos) return false;
    out = static_cast<int64_t>(v);
    return true;
}

bool extract_str(const std::string& line, const char* key, std::string& out) {
    const std::string pat = std::string("\"") + key + "\":";
    auto pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < line.size() && line[pos] == ' ') ++pos;
    if (pos >= line.size() || line[pos] != '"') return false;
    ++pos;
    auto end = line.find('"', pos);
    if (end == std::string::npos) return false;
    out = line.substr(pos, end - pos);
    return true;
}

bool extract_raw_field(const std::string& line, const char* key, std::string& out) {
    const std::string pat = std::string("\"") + key + "\":";
    auto pos = line.find(pat);
    if (pos == std::string::npos) return false;
    pos += pat.size();
    while (pos < line.size() && line[pos] == ' ') ++pos;
    if (pos >= line.size()) return false;
    if (line[pos] == '"') {
        auto end = line.find('"', pos + 1);
        if (end == std::string::npos) return false;
        out = line.substr(pos, end - pos + 1);
        return true;
    }
    if (line[pos] == '[') {
        int depth = 0;
        size_t i = pos;
        for (; i < line.size(); ++i) {
            if (line[i] == '[') ++depth;
            else if (line[i] == ']') {
                --depth;
                if (depth == 0) {
                    out = line.substr(pos, i - pos + 1);
                    return true;
                }
            }
        }
        return false;
    }
    if (line.compare(pos, 4, "null") == 0) {
        out = "null";
        return true;
    }
    size_t i = pos;
    while (i < line.size() && line[i] != ',' && line[i] != '}') ++i;
    out = line.substr(pos, i - pos);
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
        r.index = idx++;
        if (!extract_u64(line, "offset", r.offset)) continue;
        if (!extract_u64(line, "nbytes", r.nbytes)) continue;
        extract_i64(line, "step", r.step);
        extract_str(line, "dtype", r.dtype);
        extract_str(line, "operator", r.operator_name);
        extract_raw_field(line, "layer", r.layer);
        extract_raw_field(line, "shape", r.shape);
        out.push_back(std::move(r));
    }
    return true;
}

bool read_tensor_u16(std::ifstream& bin, uint64_t file_size, const TensorRec& rec,
                     std::vector<uint16_t>& out) {
    if (rec.nbytes % 2 != 0) return false;
    if (rec.offset > file_size || rec.nbytes > file_size - rec.offset) return false;
    bin.clear();
    bin.seekg(static_cast<std::streamoff>(rec.offset), std::ios::beg);
    if (!bin) return false;
    const size_t n = static_cast<size_t>(rec.nbytes / 2);
    out.resize(n);
    if (n == 0) return true;
    return static_cast<bool>(
        bin.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(rec.nbytes)));
}

uint64_t file_size_of(std::ifstream& in) {
    in.clear();
    in.seekg(0, std::ios::end);
    const auto sz = in.tellg();
    in.seekg(0, std::ios::beg);
    return sz < 0 ? 0 : static_cast<uint64_t>(sz);
}

template <typename Fn>
int64_t median_ns(Fn&& fn, int warmup, int repeats) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<int64_t> samples;
    samples.reserve(static_cast<size_t>(repeats));
    for (int i = 0; i < repeats; ++i) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        samples.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\' || c == '"') {
            o.push_back('\\');
            o.push_back(c);
        } else if (c == '\n') {
            o += "\\n";
        } else {
            o.push_back(c);
        }
    }
    return o;
}

bool pivco_prior_covers(const act_codec::pivco_bf16::Prior& p, const uint16_t* data, size_t n) {
    uint32_t hist[256];
    act_codec::pivco_bf16::compute_exponent_histogram(data, n, hist);
    if (p.num_symbols == 0) return false;
    if (p.num_symbols == 1) {
        for (size_t s = 0; s < 256; ++s) {
            if (hist[s] > 0 && static_cast<uint8_t>(s) != p.single_exp) return false;
        }
        return true;
    }
    for (size_t s = 0; s < 256; ++s) {
        if (hist[s] > 0 && p.code_lens[s] == 0) return false;
    }
    return true;
}

struct TimingRow {
    int64_t enc_1t_ns = -1;
    int64_t enc_4t_ns = -1;
    int64_t dec_1t_ns = -1;
    int64_t dec_4t_ns = -1;
    int64_t reuse_enc_1t_ns = -1;
    int64_t reuse_enc_4t_ns = -1;
    int64_t reuse_dec_1t_ns = -1;
    int64_t reuse_dec_4t_ns = -1;
    int64_t reuse_comp_bytes = -1;
    size_t comp_bytes = 0;
    bool reuse_roundtrip_ok = false;
    bool roundtrip_ok = false;
    bool reuse_prior_applied = false;
    bool reuse_measured = false;
    int64_t reuse_src_index = -1;
};

struct IdentRow {
    bool online_enc_1t4t_identical = false;
    bool online_dec_1t4t_identical = false;
    bool online_dec4_roundtrip_ok = false;
    bool reuse_checked = false;
    bool reuse_enc_1t4t_identical = false;
    bool reuse_dec_1t4t_identical = false;
    bool reuse_dec4_roundtrip_ok = false;
    bool all_ok() const {
        if (!(online_enc_1t4t_identical && online_dec_1t4t_identical && online_dec4_roundtrip_ok))
            return false;
        if (reuse_checked &&
            !(reuse_enc_1t4t_identical && reuse_dec_1t4t_identical && reuse_dec4_roundtrip_ok))
            return false;
        return true;
    }
};

void emit_ident_json(std::ostream& os, const char* name, const IdentRow& r) {
    auto b = [](bool v) { return v ? "true" : "false"; };
    os << '"' << name << "\":{"
       << "\"online_enc_1t4t_identical\":" << b(r.online_enc_1t4t_identical) << ','
       << "\"online_dec_1t4t_identical\":" << b(r.online_dec_1t4t_identical) << ','
       << "\"online_dec4_roundtrip_ok\":" << b(r.online_dec4_roundtrip_ok) << ','
       << "\"reuse_checked\":" << b(r.reuse_checked) << ',';
    if (r.reuse_checked) {
        os << "\"reuse_enc_1t4t_identical\":" << b(r.reuse_enc_1t4t_identical) << ','
           << "\"reuse_dec_1t4t_identical\":" << b(r.reuse_dec_1t4t_identical) << ','
           << "\"reuse_dec4_roundtrip_ok\":" << b(r.reuse_dec4_roundtrip_ok) << ',';
    } else {
        os << "\"reuse_enc_1t4t_identical\":null,"
           << "\"reuse_dec_1t4t_identical\":null,"
           << "\"reuse_dec4_roundtrip_ok\":null,";
    }
    os << "\"all_ok\":" << b(r.all_ok()) << '}';
}

void emit_codec_json(std::ostream& os, const char* name, const TimingRow& r) {
    os << '"' << name << "\":{"
       << "\"comp_bytes\":" << r.comp_bytes << ','
       << "\"roundtrip_ok\":" << (r.roundtrip_ok ? "true" : "false") << ','
       << "\"online_enc_ns_1t\":" << r.enc_1t_ns << ','
       << "\"online_enc_ns_4t\":" << r.enc_4t_ns << ','
       << "\"online_dec_ns_1t\":" << r.dec_1t_ns << ','
       << "\"online_dec_ns_4t\":" << r.dec_4t_ns << ','
       << "\"reuse_measured\":" << (r.reuse_measured ? "true" : "false") << ','
       << "\"reuse_prior_applied\":" << (r.reuse_prior_applied ? "true" : "false") << ','
       << "\"reuse_prior_source_tensor_index\":" << r.reuse_src_index << ','
       << "\"reuse_enc_ns_1t\":" << r.reuse_enc_1t_ns << ','
       << "\"reuse_enc_ns_4t\":" << r.reuse_enc_4t_ns << ','
       << "\"reuse_comp_bytes\":" << r.reuse_comp_bytes << ','
       << "\"reuse_dec_ns_1t\":" << r.reuse_dec_1t_ns << ','
       << "\"reuse_dec_ns_4t\":" << r.reuse_dec_4t_ns << ','
       << "\"reuse_roundtrip_ok\":" << (r.reuse_roundtrip_ok ? "true" : "false")
       << '}';
}

}  // namespace

int main(int argc, char** argv) {
    // XP full-run harness (optimized PivCo, PivCo prims fixed to x86_avx2).
    // Derived from compare_saved_tensors_avx2_sample.cpp; protocol unchanged; sample path must be "-".
    // Adds untimed 1T-vs-4T output-identity checks recorded per codec.
    if (argc < 6) {
        std::cerr << "Usage: compare_saved_tensors_mt_opt_full_avx2 <model_name> <saved_dir> <out_jsonl> "
                     "x86_avx2 - [warmup=1] [repeats=5]\n";
        return 2;
    }

    const std::string model = argv[1];
    const std::string saved_dir = argv[2];
    const std::string out_path = argv[3];
    const std::string backend = argv[4];
    if (backend != "x86_avx2") {
        std::cerr << "FATAL this harness only accepts backend x86_avx2, got " << backend << "\n";
        return 3;
    }
    if (std::string(argv[5]) != "-") {
        std::cerr << "FATAL full run requires sample path '-'\n";
        return 3;
    }
    {
        std::ifstream probe(out_path);
        if (probe.good()) {
            std::cerr << "FATAL output already exists, refusing to overwrite " << out_path << "\n";
            return 3;
        }
    }
    const std::string sample_path = argv[5];
    const int warmup = (argc >= 7) ? std::atoi(argv[6]) : 1;
    const int repeats = (argc >= 8) ? std::atoi(argv[7]) : 5;
    const size_t max_tensors = 0;

    const char* isa_before = act_codec::pivco_bf16::pivco_prims_backend_name();
    if (!act_codec::pivco_bf16::select_pivco_prims_backend(backend.c_str())) {
        std::cerr << "FATAL select_pivco_prims_backend(\"" << backend << "\") failed\n";
        return 3;
    }
    {
        const char* now = act_codec::pivco_bf16::pivco_prims_backend_name();
        if (backend != now) {
            std::cerr << "FATAL requested backend " << backend << " but active is " << now << "\n";
            return 3;
        }
    }
    std::cerr << "backend_select requested=" << backend << " before=" << isa_before
              << " after=" << act_codec::pivco_bf16::pivco_prims_backend_name() << "\n";

    const bool use_sample = sample_path != "-";
    std::set<std::pair<std::string, size_t>> sample;
    if (use_sample) {
        std::ifstream sf(sample_path);
        if (!sf) { std::cerr << "FATAL cannot open sample " << sample_path << "\n"; return 3; }
        std::string sl;
        while (std::getline(sf, sl)) {
            if (!sl.empty() && sl.back() == '\r') sl.pop_back();
            if (sl.empty()) continue;
            std::vector<std::string> f;
            size_t st = 0;
            while (true) {
                size_t t = sl.find('\t', st);
                f.push_back(sl.substr(st, t == std::string::npos ? std::string::npos : t - st));
                if (t == std::string::npos) break;
                st = t + 1;
            }
            if (f.size() < 3 || f[0] == "model") continue;
            if (f[0] != model) continue;
            sample.insert({f[1], static_cast<size_t>(std::strtoull(f[2].c_str(), nullptr, 10))});
        }
        std::cerr << "sample entries for model=" << model << ": " << sample.size() << "\n";
        if (sample.empty()) { std::cerr << "FATAL empty sample\n"; return 3; }
    }
    size_t sample_found = 0;
    if (warmup < 0 || repeats < 1) return 2;

    std::ofstream out(out_path);
    if (!out) {
        std::cerr << "Failed to open output " << out_path << "\n";
        return 1;
    }

    const char* isa_bf16 = act_codec::pivco_bf16::bf16_simd_backend_name();
    const char* isa_pivco = act_codec::pivco_bf16::pivco_prims_backend_name();
    (void)max_tensors;
    const char* isa_ada = act_codec::simd_backend_name();
    std::cerr << "compare_saved_tensors model=" << model << " bf16_simd=" << isa_bf16
              << " pivco_prims=" << isa_pivco << " adacode_simd=" << isa_ada
              << " warmup=" << warmup << " repeats=" << repeats << "\n";

    std::string cmd = "ls -1 " + saved_dir + "/*.bf16.index.jsonl 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return 1;

    size_t measured = 0;
    size_t failed = 0;
    size_t ident_failed = 0;
    char linebuf[4096];
    while (fgets(linebuf, sizeof(linebuf), pipe)) {
        std::string index_path(linebuf);
        while (!index_path.empty() && (index_path.back() == '\n' || index_path.back() == '\r'))
            index_path.pop_back();
        if (index_path.empty()) continue;
        if (index_path.find(".bf16.index.jsonl") == std::string::npos) continue;
        if (index_path.find(".bool.") != std::string::npos ||
            index_path.find(".i64.") != std::string::npos ||
            index_path.find(".i32.") != std::string::npos ||
            index_path.find(".u64.") != std::string::npos)
            continue;

        std::string bin_path = index_path;
        const std::string suffix = ".index.jsonl";
        if (bin_path.size() > suffix.size() &&
            bin_path.compare(bin_path.size() - suffix.size(), suffix.size(), suffix) == 0)
            bin_path.resize(bin_path.size() - suffix.size());

        std::vector<TensorRec> recs;
        if (!load_index(index_path, recs)) return 1;
        std::ifstream bin(bin_path, std::ios::binary);
        if (!bin) return 1;
        const uint64_t fsz = file_size_of(bin);

        std::string op_from_file = bin_path;
        {
            auto slash = op_from_file.find_last_of('/');
            if (slash != std::string::npos) op_from_file = op_from_file.substr(slash + 1);
            auto dot = op_from_file.find('.');
            if (dot != std::string::npos) op_from_file.resize(dot);
        }

        act_codec::pivco_bf16::Prior prev_pivco{};
        act_codec::Prior prev_ada_c{};
        act_codec::Prior prev_ada_z{};
        bool have_prev_pivco = false, have_prev_ada_c = false, have_prev_ada_z = false;
        size_t prev_pivco_idx = 0, prev_ada_c_idx = 0, prev_ada_z_idx = 0;

        for (const auto& rec : recs) {
            if (max_tensors > 0 && measured >= max_tensors) break;
            std::vector<uint16_t> vals;
            if (!read_tensor_u16(bin, fsz, rec, vals)) {
                std::cerr << "FAIL read " << bin_path << " idx=" << rec.index << "\n";
                ++failed;
                continue;
            }
            const std::string op = rec.operator_name.empty() ? op_from_file : rec.operator_name;
            TimingRow pivco_row, ada_c_row, ada_z_row;
            IdentRow pivco_id, ada_c_id, ada_z_id;
            std::vector<uint8_t> pivco_online_enc, pivco_reuse_enc;
            std::vector<uint8_t> ada_c_online_enc, ada_c_reuse_enc;
            std::vector<uint8_t> ada_z_online_enc, ada_z_reuse_enc;
            const bool selected = !use_sample || sample.count({bin_path, rec.index}) > 0;
            if (selected) ++sample_found;

            // PivCo
            if (selected) {
                act_codec::pivco_bf16::EncodeOptions opts;
                std::vector<uint8_t> enc;
                std::vector<uint16_t> dec;
                auto enc1 = [&] {
                    enc.clear();
                    act_codec::pivco_bf16::encode(vals.data(), vals.size(), enc, opts, nullptr);
                };
                auto enc4 = [&] {
                    enc.clear();
                    act_codec::pivco_bf16::encode_parallel(vals.data(), vals.size(), enc, 4, opts,
                                                           nullptr);
                };
                pivco_row.enc_1t_ns = median_ns(enc1, warmup, repeats);
                pivco_row.enc_4t_ns = median_ns(enc4, warmup, repeats);
                enc1();
                pivco_row.comp_bytes = enc.size();
                pivco_online_enc = enc;
                auto dec1 = [&] {
                    dec.clear();
                    (void)act_codec::pivco_bf16::decode(enc.data(), enc.size(), dec);
                };
                auto dec4 = [&] {
                    dec.clear();
                    (void)act_codec::pivco_bf16::decode_parallel(enc.data(), enc.size(), dec, 4);
                };
                pivco_row.dec_1t_ns = median_ns(dec1, warmup, repeats);
                pivco_row.dec_4t_ns = median_ns(dec4, warmup, repeats);
                dec1();
                pivco_row.roundtrip_ok = (dec == vals);

                if (have_prev_pivco) {
                    pivco_row.reuse_measured = true;
                    pivco_row.reuse_src_index = static_cast<int64_t>(prev_pivco_idx);
                    pivco_row.reuse_prior_applied =
                        pivco_prior_covers(prev_pivco, vals.data(), vals.size());
                    const act_codec::pivco_bf16::Prior* p = &prev_pivco;
                    auto r1 = [&] {
                        enc.clear();
                        act_codec::pivco_bf16::encode(vals.data(), vals.size(), enc, opts, p);
                    };
                    auto r4 = [&] {
                        enc.clear();
                        act_codec::pivco_bf16::encode_parallel(vals.data(), vals.size(), enc, 4,
                                                               opts, p);
                    };
                    pivco_row.reuse_enc_1t_ns = median_ns(r1, warmup, repeats);
                    pivco_row.reuse_enc_4t_ns = median_ns(r4, warmup, repeats);
                    r1();
                    pivco_row.reuse_comp_bytes = static_cast<int64_t>(enc.size());
                    std::vector<uint8_t> reuse_enc = enc;
                    pivco_reuse_enc = reuse_enc;
                    auto rd1 = [&] {
                        dec.clear();
                        (void)act_codec::pivco_bf16::decode(reuse_enc.data(), reuse_enc.size(), dec);
                    };
                    auto rd4 = [&] {
                        dec.clear();
                        (void)act_codec::pivco_bf16::decode_parallel(reuse_enc.data(), reuse_enc.size(), dec, 4);
                    };
                    pivco_row.reuse_dec_1t_ns = median_ns(rd1, warmup, repeats);
                    pivco_row.reuse_dec_4t_ns = median_ns(rd4, warmup, repeats);
                    rd1();
                    pivco_row.reuse_roundtrip_ok = (dec == vals);
                }
            }
            const bool chk_have_prev_pivco = have_prev_pivco;
            const act_codec::pivco_bf16::Prior prev_pivco_for_check = prev_pivco;
            (void)chk_have_prev_pivco;
            // prior of this tensor becomes the prior for the next tensor in the file,
            // whether or not this tensor is sampled
            prev_pivco = act_codec::pivco_bf16::fit_prior(vals.data(), vals.size());
            have_prev_pivco = true;
            prev_pivco_idx = rec.index;

            // AdaCode contiguous_opt
            if (selected) {
                act_codec::EncodeOptions opts;
                opts.selector = act_codec::Selector::ContiguousOpt;
                std::vector<uint8_t> enc;
                std::vector<uint16_t> dec;
                auto enc1 = [&] {
                    enc.clear();
                    act_codec::encode(vals.data(), vals.size(), enc, opts, nullptr);
                };
                auto enc4 = [&] {
                    enc.clear();
                    act_codec::encode_parallel(vals.data(), vals.size(), enc, 4, opts, nullptr);
                };
                ada_c_row.enc_1t_ns = median_ns(enc1, warmup, repeats);
                ada_c_row.enc_4t_ns = median_ns(enc4, warmup, repeats);
                enc1();
                ada_c_row.comp_bytes = enc.size();
                ada_c_online_enc = enc;
                auto dec1 = [&] {
                    dec.clear();
                    (void)act_codec::decode(enc.data(), enc.size(), dec);
                };
                auto dec4 = [&] {
                    dec.clear();
                    (void)act_codec::decode_parallel(enc.data(), enc.size(), dec, 4);
                };
                ada_c_row.dec_1t_ns = median_ns(dec1, warmup, repeats);
                ada_c_row.dec_4t_ns = median_ns(dec4, warmup, repeats);
                dec1();
                ada_c_row.roundtrip_ok = (dec == vals);
                if (have_prev_ada_c) {
                    ada_c_row.reuse_measured = true;
                    ada_c_row.reuse_prior_applied = true;
                    ada_c_row.reuse_src_index = static_cast<int64_t>(prev_ada_c_idx);
                    const act_codec::Prior* p = &prev_ada_c;
                    auto r1 = [&] {
                        enc.clear();
                        act_codec::encode(vals.data(), vals.size(), enc, opts, p);
                    };
                    auto r4 = [&] {
                        enc.clear();
                        act_codec::encode_parallel(vals.data(), vals.size(), enc, 4, opts, p);
                    };
                    ada_c_row.reuse_enc_1t_ns = median_ns(r1, warmup, repeats);
                    ada_c_row.reuse_enc_4t_ns = median_ns(r4, warmup, repeats);
                    r1();
                    ada_c_row.reuse_comp_bytes = static_cast<int64_t>(enc.size());
                    std::vector<uint8_t> reuse_enc = enc;
                    ada_c_reuse_enc = reuse_enc;
                    auto rd1 = [&] {
                        dec.clear();
                        (void)act_codec::decode(reuse_enc.data(), reuse_enc.size(), dec);
                    };
                    auto rd4 = [&] {
                        dec.clear();
                        (void)act_codec::decode_parallel(reuse_enc.data(), reuse_enc.size(), dec, 4);
                    };
                    ada_c_row.reuse_dec_1t_ns = median_ns(rd1, warmup, repeats);
                    ada_c_row.reuse_dec_4t_ns = median_ns(rd4, warmup, repeats);
                    rd1();
                    ada_c_row.reuse_roundtrip_ok = (dec == vals);
                }
            }
            const act_codec::Prior prev_ada_c_for_check = prev_ada_c;
            prev_ada_c = act_codec::fit_prior(vals.data(), vals.size(),
                                              act_codec::Selector::ContiguousOpt);
            have_prev_ada_c = true;
            prev_ada_c_idx = rec.index;

            // AdaCode zero_aware
            if (selected) {
                act_codec::EncodeOptions opts;
                opts.selector = act_codec::Selector::ZeroAware;
                std::vector<uint8_t> enc;
                std::vector<uint16_t> dec;
                auto enc1 = [&] {
                    enc.clear();
                    act_codec::encode(vals.data(), vals.size(), enc, opts, nullptr);
                };
                auto enc4 = [&] {
                    enc.clear();
                    act_codec::encode_parallel(vals.data(), vals.size(), enc, 4, opts, nullptr);
                };
                ada_z_row.enc_1t_ns = median_ns(enc1, warmup, repeats);
                ada_z_row.enc_4t_ns = median_ns(enc4, warmup, repeats);
                enc1();
                ada_z_row.comp_bytes = enc.size();
                ada_z_online_enc = enc;
                auto dec1 = [&] {
                    dec.clear();
                    (void)act_codec::decode(enc.data(), enc.size(), dec);
                };
                auto dec4 = [&] {
                    dec.clear();
                    (void)act_codec::decode_parallel(enc.data(), enc.size(), dec, 4);
                };
                ada_z_row.dec_1t_ns = median_ns(dec1, warmup, repeats);
                ada_z_row.dec_4t_ns = median_ns(dec4, warmup, repeats);
                dec1();
                ada_z_row.roundtrip_ok = (dec == vals);
                if (have_prev_ada_z) {
                    ada_z_row.reuse_measured = true;
                    ada_z_row.reuse_prior_applied = true;
                    ada_z_row.reuse_src_index = static_cast<int64_t>(prev_ada_z_idx);
                    const act_codec::Prior* p = &prev_ada_z;
                    auto r1 = [&] {
                        enc.clear();
                        act_codec::encode(vals.data(), vals.size(), enc, opts, p);
                    };
                    auto r4 = [&] {
                        enc.clear();
                        act_codec::encode_parallel(vals.data(), vals.size(), enc, 4, opts, p);
                    };
                    ada_z_row.reuse_enc_1t_ns = median_ns(r1, warmup, repeats);
                    ada_z_row.reuse_enc_4t_ns = median_ns(r4, warmup, repeats);
                    r1();
                    ada_z_row.reuse_comp_bytes = static_cast<int64_t>(enc.size());
                    std::vector<uint8_t> reuse_enc = enc;
                    ada_z_reuse_enc = reuse_enc;
                    auto rd1 = [&] {
                        dec.clear();
                        (void)act_codec::decode(reuse_enc.data(), reuse_enc.size(), dec);
                    };
                    auto rd4 = [&] {
                        dec.clear();
                        (void)act_codec::decode_parallel(reuse_enc.data(), reuse_enc.size(), dec, 4);
                    };
                    ada_z_row.reuse_dec_1t_ns = median_ns(rd1, warmup, repeats);
                    ada_z_row.reuse_dec_4t_ns = median_ns(rd4, warmup, repeats);
                    rd1();
                    ada_z_row.reuse_roundtrip_ok = (dec == vals);
                }
            }
            const act_codec::Prior prev_ada_z_for_check = prev_ada_z;
            prev_ada_z =
                act_codec::fit_prior(vals.data(), vals.size(), act_codec::Selector::ZeroAware);
            have_prev_ada_z = true;
            prev_ada_z_idx = rec.index;


            // Untimed 1T-vs-4T output identity checks (outside all timed regions).
            if (selected) {
                {
                    act_codec::pivco_bf16::EncodeOptions opts;
                    std::vector<uint8_t> e1, e4;
                    std::vector<uint16_t> d1, d4;
                    act_codec::pivco_bf16::encode(vals.data(), vals.size(), e1, opts, nullptr);
                    act_codec::pivco_bf16::encode_parallel(vals.data(), vals.size(), e4, 4, opts, nullptr);
                    pivco_id.online_enc_1t4t_identical = (e1 == e4) && (e1 == pivco_online_enc);
                    const bool ok1 = act_codec::pivco_bf16::decode(e1.data(), e1.size(), d1);
                    const bool ok4 = act_codec::pivco_bf16::decode_parallel(e1.data(), e1.size(), d4, 4);
                    pivco_id.online_dec_1t4t_identical = ok1 && ok4 && (d1 == d4);
                    pivco_id.online_dec4_roundtrip_ok = ok4 && (d4 == vals);
                    if (pivco_row.reuse_measured) {
                        pivco_id.reuse_checked = true;
                        const act_codec::pivco_bf16::Prior* p = &prev_pivco_for_check;
                        e1.clear(); e4.clear();
                        act_codec::pivco_bf16::encode(vals.data(), vals.size(), e1, opts, p);
                        act_codec::pivco_bf16::encode_parallel(vals.data(), vals.size(), e4, 4, opts, p);
                        pivco_id.reuse_enc_1t4t_identical = (e1 == e4) && (e1 == pivco_reuse_enc);
                        d1.clear(); d4.clear();
                        const bool rok1 = act_codec::pivco_bf16::decode(e1.data(), e1.size(), d1);
                        const bool rok4 = act_codec::pivco_bf16::decode_parallel(e1.data(), e1.size(), d4, 4);
                        pivco_id.reuse_dec_1t4t_identical = rok1 && rok4 && (d1 == d4);
                        pivco_id.reuse_dec4_roundtrip_ok = rok4 && (d4 == vals);
                    }
                }
                for (int which = 0; which < 2; ++which) {
                    IdentRow& id = which == 0 ? ada_c_id : ada_z_id;
                    const TimingRow& row = which == 0 ? ada_c_row : ada_z_row;
                    const std::vector<uint8_t>& on_enc = which == 0 ? ada_c_online_enc : ada_z_online_enc;
                    const std::vector<uint8_t>& ru_enc = which == 0 ? ada_c_reuse_enc : ada_z_reuse_enc;
                    const act_codec::Prior* rp = which == 0 ? &prev_ada_c_for_check : &prev_ada_z_for_check;
                    act_codec::EncodeOptions opts;
                    opts.selector = which == 0 ? act_codec::Selector::ContiguousOpt
                                               : act_codec::Selector::ZeroAware;
                    std::vector<uint8_t> e1, e4;
                    std::vector<uint16_t> d1, d4;
                    act_codec::encode(vals.data(), vals.size(), e1, opts, nullptr);
                    act_codec::encode_parallel(vals.data(), vals.size(), e4, 4, opts, nullptr);
                    id.online_enc_1t4t_identical = (e1 == e4) && (e1 == on_enc);
                    const bool ok1 = act_codec::decode(e1.data(), e1.size(), d1);
                    const bool ok4 = act_codec::decode_parallel(e1.data(), e1.size(), d4, 4);
                    id.online_dec_1t4t_identical = ok1 && ok4 && (d1 == d4);
                    id.online_dec4_roundtrip_ok = ok4 && (d4 == vals);
                    if (row.reuse_measured) {
                        id.reuse_checked = true;
                        e1.clear(); e4.clear();
                        act_codec::encode(vals.data(), vals.size(), e1, opts, rp);
                        act_codec::encode_parallel(vals.data(), vals.size(), e4, 4, opts, rp);
                        id.reuse_enc_1t4t_identical = (e1 == e4) && (e1 == ru_enc);
                        d1.clear(); d4.clear();
                        const bool rok1 = act_codec::decode(e1.data(), e1.size(), d1);
                        const bool rok4 = act_codec::decode_parallel(e1.data(), e1.size(), d4, 4);
                        id.reuse_dec_1t4t_identical = rok1 && rok4 && (d1 == d4);
                        id.reuse_dec4_roundtrip_ok = rok4 && (d4 == vals);
                    }
                }
            }

            if (!selected) continue;

            if (!pivco_id.all_ok() || !ada_c_id.all_ok() || !ada_z_id.all_ok()) {
                ++failed;
                ++ident_failed;
            }

            if (!pivco_row.roundtrip_ok || !ada_c_row.roundtrip_ok || !ada_z_row.roundtrip_ok)
                ++failed;
            if ((pivco_row.reuse_measured && !pivco_row.reuse_roundtrip_ok) ||
                (ada_c_row.reuse_measured && !ada_c_row.reuse_roundtrip_ok) ||
                (ada_z_row.reuse_measured && !ada_z_row.reuse_roundtrip_ok))
                ++failed;

            isa_pivco = act_codec::pivco_bf16::pivco_prims_backend_name();
            if (backend != isa_pivco) {
                std::cerr << "FATAL isa_pivco_prims changed to " << isa_pivco << "\n";
                return 3;
            }

            out << '{' << "\"model\":\"" << json_escape(model) << "\","
                << "\"operator\":\"" << json_escape(op) << "\","
                << "\"bin_file\":\"" << json_escape(bin_path) << "\","
                << "\"index_file\":\"" << json_escape(index_path) << "\","
                << "\"tensor_index\":" << rec.index << ',' << "\"step\":" << rec.step << ','
                << "\"layer\":" << (rec.layer.empty() ? "null" : rec.layer) << ','
                << "\"shape\":" << (rec.shape.empty() ? "null" : rec.shape) << ','
                << "\"dtype\":\"" << json_escape(rec.dtype) << "\","
                << "\"offset\":" << rec.offset << ',' << "\"orig_bytes\":" << rec.nbytes << ','
                << "\"warmup\":" << warmup << ',' << "\"repeats\":" << repeats << ','
                << "\"threads_fixed\":[1,4],"
                << "\"timing_agg\":\"median\","
                << "\"reuse_prior_definition\":\"For each codec, fit_prior on the previous tensor "
                   "in the same operator .bf16 file (ascending tensor_index). online = encode with "
                   "prior=nullptr (fit on current tensor inside encode). AdaCode always applies a "
                   "provided Prior. PivCo applies it only if prior covers all present exponents; "
                   "otherwise encode() refits and reuse_prior_applied=false.\","
                << "\"isa_bf16_simd\":\"" << isa_bf16 << "\","
                << "\"isa_pivco_prims\":\"" << isa_pivco << "\","
                << "\"isa_adacode_simd\":\"" << isa_ada << "\","
                << "\"comp_size_rule_pivco\":\"bytes of full PBF1 payload from encode(): 20B header "
                   "+ codebook + sign_mant stream + block length table + per-block PivCo payloads "
                   "(incl. PivCo 2B N headers) OR raw-fallback/single-symbol payloads\","
                << "\"comp_size_rule_adacode\":\"bytes of full ADAC v1 payload from encode(): 20B "
                   "header + packed exponent codes / raw path + exception lists and block_base as "
                   "emitted (all wire overhead included)\",";
            emit_codec_json(out, "pivco_bf16", pivco_row);
            out << ',';
            emit_codec_json(out, "adacode_contiguous_opt", ada_c_row);
            out << ',';
            emit_codec_json(out, "adacode_zero_aware", ada_z_row);
            out << ",\"identity_1t_4t\":{";
            emit_ident_json(out, "pivco_bf16", pivco_id);
            out << ',';
            emit_ident_json(out, "adacode_contiguous_opt", ada_c_id);
            out << ',';
            emit_ident_json(out, "adacode_zero_aware", ada_z_id);
            out << "}";
            out << "}\n";
            out.flush();
            ++measured;
            if ((measured % 25) == 0) {
                std::cerr << "progress measured=" << measured << " failed=" << failed
                          << " op=" << op << " nbytes=" << rec.nbytes << "\n";
            }
        }
        if (max_tensors > 0 && measured >= max_tensors) break;
    }
    pclose(pipe);
    std::cerr << "DONE measured=" << measured << " failed=" << failed
              << " sample_found=" << sample_found << " sample_expected=" << sample.size()
              << " ident_failed=" << ident_failed
              << " final_isa_pivco_prims=" << act_codec::pivco_bf16::pivco_prims_backend_name() << "\n";
    if (use_sample && sample_found != sample.size()) return 4;
    return failed == 0 ? 0 : 1;
}
