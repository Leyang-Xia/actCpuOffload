#include "act_codec/adacode.hpp"
#include "act_codec/adacode_fp8.hpp"
#include "act_codec/pivco_bf16.hpp"
#include "act_codec/fse_codec.hpp"
#include "act_codec/pivco_fp8.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct BenchRow {
    std::string dtype;
    std::string algo;
    std::string mode;
    size_t threads = 1;
    size_t raw_bytes = 0;
    size_t comp_bytes = 0;
    double compression_ratio_pct = 0.0;
    double enc_median_us = 0.0;
    double enc_mb_s = 0.0;
    double dec_median_us = 0.0;
    double dec_mb_s = 0.0;
    bool roundtrip_ok = false;
    std::string isa_adacode_simd;
    std::string isa_e5m2_pack3;
    std::string isa_pivco_split_merge;
    std::string isa_pivco_prims;
};

double median_us(std::vector<double>& samples) {
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    return (n & 1u) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        std::cerr << "Failed to open input file: " << path << "\n";
        std::exit(2);
    }
    const std::streamsize sz = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0) in.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

std::vector<uint16_t> gen_synth_bf16(size_t n_elems, const std::string& dist, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> out(n_elems);
    if (dist == "uniform") {
        for (size_t i = 0; i < n_elems; ++i) out[i] = static_cast<uint16_t>(rng() & 0xFFFFu);
        return out;
    }
    std::normal_distribution<float> norm(0.0f, 0.5f);
    for (size_t i = 0; i < n_elems; ++i) {
        float v = norm(rng);
        if (dist == "zero_heavy" && (rng() % 100) < 40) v = 0.0f;
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        out[i] = static_cast<uint16_t>(bits >> 16);
    }
    return out;
}

std::vector<uint8_t> gen_synth_fp8(size_t n_elems, bool is_e4m3, const std::string& dist, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> out(n_elems);
    if (dist == "uniform") {
        for (size_t i = 0; i < n_elems; ++i) out[i] = static_cast<uint8_t>(rng() & 0xFFu);
        return out;
    }
    std::normal_distribution<double> norm(0.0, 0.5);
    const int bias = is_e4m3 ? 7 : 15;
    const int max_exp = is_e4m3 ? 15 : 30;
    for (size_t i = 0; i < n_elems; ++i) {
        double v = norm(rng);
        if (dist == "zero_heavy" && (rng() % 100) < 40) v = 0.0;
        const uint8_t sign = (v < 0.0) ? 1u : 0u;
        const double av = std::fabs(v);
        uint8_t exp = 0;
        uint8_t mant = 0;
        if (av > 0.0) {
            int e2 = 0;
            const double frac = std::frexp(av, &e2);  // av = frac * 2^e2, frac in [0.5, 1)
            int be = (e2 - 1) + bias;
            if (be <= 0) {
                exp = 0;
                mant = static_cast<uint8_t>(rng() & (is_e4m3 ? 7u : 3u));
            } else if (be >= max_exp) {
                exp = static_cast<uint8_t>(max_exp);
                mant = is_e4m3 ? 6u : 3u;
            } else {
                exp = static_cast<uint8_t>(be);
                const double m = (frac * 2.0 - 1.0) * (is_e4m3 ? 8.0 : 4.0);
                mant = static_cast<uint8_t>(std::min<int>(is_e4m3 ? 7 : 3, static_cast<int>(m)));
            }
        }
        if (is_e4m3) out[i] = static_cast<uint8_t>((sign << 7) | ((exp & 0x0Fu) << 3) | (mant & 0x07u));
        else out[i] = static_cast<uint8_t>((sign << 7) | ((exp & 0x1Fu) << 2) | (mant & 0x03u));
    }
    return out;
}

std::vector<size_t> parse_threads(const std::string& s) {
    std::vector<size_t> res;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) res.push_back(static_cast<size_t>(std::stoul(item)));
    }
    if (res.empty()) res.push_back(1);
    return res;
}

void fill_isa(BenchRow& r) {
    r.isa_adacode_simd = (r.dtype == "bf16") ? act_codec::simd_backend_name()
                                             : act_codec::adacode_fp8::simd_backend_name();
    r.isa_e5m2_pack3 = (r.dtype == "e5m2") ? act_codec::adacode_fp8::e5m2_pack3_backend_name() : "n/a";
    r.isa_pivco_split_merge = (r.dtype == "bf16") ? act_codec::pivco_bf16::bf16_simd_backend_name()
                                                  : act_codec::pivco_fp8::fp8_simd_backend_name();
    r.isa_pivco_prims = std::string(act_codec::pivco_fp8::pivco_prims_backend_name()) + " (histogram=scalar)";
}

#include "fse_bench.hpp"

std::vector<std::string> parse_algos(const std::string& s) {
    if (s == "all") return {"adacode", "pivco"};
    std::vector<std::string> res;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) res.push_back(item);
    }
    return res;
}

BenchRow run_bf16(const std::vector<uint16_t>& data, const std::string& algo, const std::string& mode,
                  size_t threads, int warmup, int repeats, const std::string& phase, bool verify,
                  const FseBenchConfig& fse_cfg) {
    if (algo == "fse") {
        return run_fse_bf16(data, mode, threads, warmup, repeats, phase, verify, fse_cfg);
    }
    if (algo != "adacode" && algo != "pivco") {
        std::cerr << "Unknown algo: " << algo << "\n";
        std::exit(2);
    }
    BenchRow r;
    r.dtype = "bf16";
    r.algo = algo;
    r.mode = mode;
    r.threads = threads;
    r.raw_bytes = data.size() * 2;
    fill_isa(r);

    std::vector<uint8_t> enc;
    std::vector<uint16_t> dec;
    std::vector<double> enc_us, dec_us;
    enc_us.reserve(repeats);
    dec_us.reserve(repeats);

    if (algo == "adacode") {
        act_codec::EncodeOptions opts;
        act_codec::Prior prior;
        const act_codec::Prior* prior_ptr = nullptr;
        if (mode == "reuse") {
            prior = act_codec::fit_prior(data.data(), data.size(), opts.selector, opts.fixed_nbits, opts.codebook_version);
            prior_ptr = &prior;
        }
        auto do_enc = [&]() {
            if (threads <= 1) act_codec::encode(data.data(), data.size(), enc, opts, prior_ptr);
            else act_codec::encode_parallel(data.data(), data.size(), enc, threads, opts, prior_ptr);
        };
        auto do_dec = [&]() {
            return (threads <= 1) ? act_codec::decode(enc.data(), enc.size(), dec)
                                  : act_codec::decode_parallel(enc.data(), enc.size(), dec, threads);
        };
        const bool do_encode_phase = (phase != "decode");
        const bool do_decode_phase = (phase != "encode");
        if (phase == "both") {
            for (int i = 0; i < warmup; ++i) { do_enc(); do_dec(); }
        } else if (phase == "encode") {
            for (int i = 0; i < warmup; ++i) do_enc();
        } else {
            do_enc();  // one pre-encode outside the timed loop to obtain the compressed stream
            for (int i = 0; i < warmup; ++i) do_dec();
        }
        if (do_encode_phase) {
            for (int i = 0; i < repeats; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                do_enc();
                auto t1 = std::chrono::steady_clock::now();
                enc_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
        }
        bool ok = true;
        if (do_decode_phase) {
            for (int i = 0; i < repeats; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                ok = do_dec() && ok;
                auto t1 = std::chrono::steady_clock::now();
                dec_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
        }
        if (phase == "encode" && verify) {
            ok = do_dec();  // single roundtrip check outside the timed loop
        }
        r.roundtrip_ok = verify ? (ok && (dec == data)) : ok;
    } else {
        act_codec::pivco_bf16::EncodeOptions opts;
        act_codec::pivco_bf16::Prior prior;
        const act_codec::pivco_bf16::Prior* prior_ptr = nullptr;
        if (mode == "reuse") {
            prior = act_codec::pivco_bf16::fit_prior(data.data(), data.size(), opts.codebook_version);
            prior_ptr = &prior;
        }
        auto do_enc = [&]() {
            if (threads <= 1) act_codec::pivco_bf16::encode(data.data(), data.size(), enc, opts, prior_ptr);
            else act_codec::pivco_bf16::encode_parallel(data.data(), data.size(), enc, threads, opts, prior_ptr);
        };
        auto do_dec = [&]() {
            return (threads <= 1) ? act_codec::pivco_bf16::decode(enc.data(), enc.size(), dec)
                                  : act_codec::pivco_bf16::decode_parallel(enc.data(), enc.size(), dec, threads);
        };
        const bool do_encode_phase = (phase != "decode");
        const bool do_decode_phase = (phase != "encode");
        if (phase == "both") {
            for (int i = 0; i < warmup; ++i) { do_enc(); do_dec(); }
        } else if (phase == "encode") {
            for (int i = 0; i < warmup; ++i) do_enc();
        } else {
            do_enc();  // one pre-encode outside the timed loop to obtain the compressed stream
            for (int i = 0; i < warmup; ++i) do_dec();
        }
        if (do_encode_phase) {
            for (int i = 0; i < repeats; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                do_enc();
                auto t1 = std::chrono::steady_clock::now();
                enc_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
        }
        bool ok = true;
        if (do_decode_phase) {
            for (int i = 0; i < repeats; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                ok = do_dec() && ok;
                auto t1 = std::chrono::steady_clock::now();
                dec_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
        }
        if (phase == "encode" && verify) {
            ok = do_dec();  // single roundtrip check outside the timed loop
        }
        r.roundtrip_ok = verify ? (ok && (dec == data)) : ok;
    }

    r.comp_bytes = enc.size();
    r.compression_ratio_pct = (r.raw_bytes > 0) ? (1.0 - double(r.comp_bytes) / double(r.raw_bytes)) * 100.0 : 0.0;
    r.enc_median_us = median_us(enc_us);
    r.dec_median_us = median_us(dec_us);
    r.enc_mb_s = (r.enc_median_us > 0.0) ? (double(r.raw_bytes) / 1e6) / (r.enc_median_us / 1e6) : 0.0;
    r.dec_mb_s = (r.dec_median_us > 0.0) ? (double(r.raw_bytes) / 1e6) / (r.dec_median_us / 1e6) : 0.0;
    return r;
}

BenchRow run_fp8(const std::vector<uint8_t>& data, const std::string& dtype, const std::string& algo,
                 const std::string& mode, size_t threads, int warmup, int repeats,
                 const std::string& phase, bool verify, const FseBenchConfig& fse_cfg) {
    if (algo == "fse") {
        return run_fse_fp8(data, dtype, mode, threads, warmup, repeats, phase, verify, fse_cfg);
    }
    if (algo != "adacode" && algo != "pivco") {
        std::cerr << "Unknown algo: " << algo << "\n";
        std::exit(2);
    }
    BenchRow r;
    r.dtype = dtype;
    r.algo = algo;
    r.mode = mode;
    r.threads = threads;
    r.raw_bytes = data.size();
    fill_isa(r);

    const bool is_e4 = (dtype == "e4m3");
    std::vector<uint8_t> enc, dec;
    std::vector<double> enc_us, dec_us;
    enc_us.reserve(repeats);
    dec_us.reserve(repeats);

    if (algo == "adacode") {
        const auto fmt = is_e4 ? act_codec::adacode_fp8::Format::E4M3FN : act_codec::adacode_fp8::Format::E5M2;
        act_codec::adacode_fp8::EncodeOptions opts;
        act_codec::adacode_fp8::Prior prior;
        const act_codec::adacode_fp8::Prior* prior_ptr = nullptr;
        if (mode == "reuse") {
            prior = act_codec::adacode_fp8::fit_prior(data.data(), data.size(), fmt, opts.selector, opts.fixed_nbits, opts.block_shift, opts.codebook_version);
            prior_ptr = &prior;
        }
        auto do_enc = [&]() {
            if (threads <= 1) act_codec::adacode_fp8::encode(data.data(), data.size(), fmt, enc, opts, prior_ptr);
            else act_codec::adacode_fp8::encode_parallel(data.data(), data.size(), fmt, enc, threads, opts, prior_ptr);
        };
        auto do_dec = [&]() {
            return (threads <= 1) ? act_codec::adacode_fp8::decode(enc.data(), enc.size(), dec)
                                  : act_codec::adacode_fp8::decode_parallel(enc.data(), enc.size(), dec, threads);
        };
        const bool do_encode_phase = (phase != "decode");
        const bool do_decode_phase = (phase != "encode");
        if (phase == "both") {
            for (int i = 0; i < warmup; ++i) { do_enc(); do_dec(); }
        } else if (phase == "encode") {
            for (int i = 0; i < warmup; ++i) do_enc();
        } else {
            do_enc();  // one pre-encode outside the timed loop to obtain the compressed stream
            for (int i = 0; i < warmup; ++i) do_dec();
        }
        if (do_encode_phase) {
            for (int i = 0; i < repeats; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                do_enc();
                auto t1 = std::chrono::steady_clock::now();
                enc_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
        }
        bool ok = true;
        if (do_decode_phase) {
            for (int i = 0; i < repeats; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                ok = do_dec() && ok;
                auto t1 = std::chrono::steady_clock::now();
                dec_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
        }
        if (phase == "encode" && verify) {
            ok = do_dec();  // single roundtrip check outside the timed loop
        }
        r.roundtrip_ok = verify ? (ok && (dec == data)) : ok;
    } else {
        const auto fmt = is_e4 ? act_codec::pivco_fp8::Format::E4M3FN : act_codec::pivco_fp8::Format::E5M2;
        act_codec::pivco_fp8::EncodeOptions opts;
        act_codec::pivco_fp8::Prior prior;
        const act_codec::pivco_fp8::Prior* prior_ptr = nullptr;
        if (mode == "reuse") {
            prior = act_codec::pivco_fp8::fit_prior(data.data(), data.size(), fmt, opts.codebook_version);
            prior_ptr = &prior;
        }
        auto do_enc = [&]() {
            if (threads <= 1) act_codec::pivco_fp8::encode(data.data(), data.size(), fmt, enc, opts, prior_ptr);
            else act_codec::pivco_fp8::encode_parallel(data.data(), data.size(), fmt, enc, threads, opts, prior_ptr);
        };
        auto do_dec = [&]() {
            return (threads <= 1) ? act_codec::pivco_fp8::decode(enc.data(), enc.size(), dec)
                                  : act_codec::pivco_fp8::decode_parallel(enc.data(), enc.size(), dec, threads);
        };
        const bool do_encode_phase = (phase != "decode");
        const bool do_decode_phase = (phase != "encode");
        if (phase == "both") {
            for (int i = 0; i < warmup; ++i) { do_enc(); do_dec(); }
        } else if (phase == "encode") {
            for (int i = 0; i < warmup; ++i) do_enc();
        } else {
            do_enc();  // one pre-encode outside the timed loop to obtain the compressed stream
            for (int i = 0; i < warmup; ++i) do_dec();
        }
        if (do_encode_phase) {
            for (int i = 0; i < repeats; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                do_enc();
                auto t1 = std::chrono::steady_clock::now();
                enc_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
        }
        bool ok = true;
        if (do_decode_phase) {
            for (int i = 0; i < repeats; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                ok = do_dec() && ok;
                auto t1 = std::chrono::steady_clock::now();
                dec_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
        }
        if (phase == "encode" && verify) {
            ok = do_dec();  // single roundtrip check outside the timed loop
        }
        r.roundtrip_ok = verify ? (ok && (dec == data)) : ok;
    }

    r.comp_bytes = enc.size();
    r.compression_ratio_pct = (r.raw_bytes > 0) ? (1.0 - double(r.comp_bytes) / double(r.raw_bytes)) * 100.0 : 0.0;
    r.enc_median_us = median_us(enc_us);
    r.dec_median_us = median_us(dec_us);
    r.enc_mb_s = (r.enc_median_us > 0.0) ? (double(r.raw_bytes) / 1e6) / (r.enc_median_us / 1e6) : 0.0;
    r.dec_mb_s = (r.dec_median_us > 0.0) ? (double(r.raw_bytes) / 1e6) / (r.dec_median_us / 1e6) : 0.0;
    return r;
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " [options]\n"
              << "  --dtype <bf16|e4m3|e5m2|all>     (default: all)\n"
              << "  --algo <adacode|pivco|fse|all|a,b> (default: all = adacode,pivco; 3-way: adacode,pivco,fse)\n"
              << "  --mode <online|reuse|all>        (default: all)\n"
              << "  --threads <list>                 (default: 1,4)\n"
              << "  --size <bytes>                   (default: 1048576)\n"
              << "  --input <path>                   (optional raw binary file)\n"
              << "  --dist <gaussian|zero_heavy|uniform> (default: gaussian)\n"
              << "  --warmup <N>                     (default: 5)\n"
              << "  --repeats <N>                    (default: 30)\n"
              << "  --format <table|csv|json>        (default: table)\n"
              << "  --phase <both|encode|decode>     (default: both; encode/decode time only that phase)\n"
              << "  --no-verify                      (skip the roundtrip comparison; decode status is still checked)\n"
              << "  --fse-table-log <5..12>          (FSE-only: override tableLog; default E4M3/E5M2=9, BF16=10)\n"
              << "  --fse-external-prior             (FSE-only with --mode reuse: omit inline NCount descriptor)\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string dtype_arg = "all";
    std::string algo_arg = "all";
    std::string mode_arg = "all";
    std::string threads_arg = "1,4";
    std::string input_path;
    std::string dist = "gaussian";
    std::string out_fmt = "table";
    size_t raw_size = 1048576;
    int warmup = 5;
    int repeats = 30;
    std::string phase = "both";
    bool verify = true;
    bool size_specified = false;
    FseBenchConfig fse_cfg;
    bool fse_table_log_specified = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << flag << "\n"; std::exit(2); }
            return argv[++i];
        };
        if (a == "--dtype") dtype_arg = need_val("--dtype");
        else if (a == "--algo") algo_arg = need_val("--algo");
        else if (a == "--mode") mode_arg = need_val("--mode");
        else if (a == "--threads") threads_arg = need_val("--threads");
        else if (a == "--size") { raw_size = static_cast<size_t>(std::stoull(need_val("--size"))); size_specified = true; }
        else if (a == "--input") input_path = need_val("--input");
        else if (a == "--dist") dist = need_val("--dist");
        else if (a == "--warmup") warmup = std::stoi(need_val("--warmup"));
        else if (a == "--repeats") repeats = std::stoi(need_val("--repeats"));
        else if (a == "--format") out_fmt = need_val("--format");
        else if (a == "--phase") phase = need_val("--phase");
        else if (a == "--no-verify") verify = false;
        else if (a == "--fse-table-log") {
            const std::string value = need_val("--fse-table-log");
            int v = 0;
            try {
                size_t consumed = 0;
                v = std::stoi(value, &consumed);
                if (consumed != value.size() || value.find_first_not_of("0123456789") != std::string::npos) {
                    throw std::invalid_argument("invalid integer");
                }
            } catch (const std::invalid_argument&) {
                std::cerr << "Invalid --fse-table-log value: '" << value
                          << "'; expected an integer in [5, 12]\n";
                return 2;
            } catch (const std::out_of_range&) {
                std::cerr << "--fse-table-log value out of range: '" << value
                          << "'; expected an integer in [5, 12]\n";
                return 2;
            }
            if (v < 5 || v > 12) {
                std::cerr << "--fse-table-log must be in [5, 12]\n";
                return 2;
            }
            fse_cfg.table_log = static_cast<uint8_t>(v);
            fse_table_log_specified = true;
        }
        else if (a == "--fse-external-prior") fse_cfg.external_prior = true;
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else { std::cerr << "Unknown arg: " << a << "\n"; print_usage(argv[0]); return 2; }
    }

    std::vector<std::string> dtypes = (dtype_arg == "all") ? std::vector<std::string>{"bf16", "e4m3", "e5m2"}
                                                           : std::vector<std::string>{dtype_arg};
    std::vector<std::string> algos = parse_algos(algo_arg);
    if (algos.empty()) {
        std::cerr << "--algo list is empty\n";
        return 2;
    }
    for (const auto& al : algos) {
        if (al != "adacode" && al != "pivco" && al != "fse") {
            std::cerr << "Unknown --algo: " << al << "\n";
            return 2;
        }
    }
    std::vector<std::string> modes = (mode_arg == "all") ? std::vector<std::string>{"online", "reuse"}
                                                         : std::vector<std::string>{mode_arg};
    std::vector<size_t> thread_list = parse_threads(threads_arg);

    if (fse_table_log_specified || fse_cfg.external_prior) {
        if (algos.size() != 1 || algos[0] != "fse") {
            std::cerr << "--fse-table-log / --fse-external-prior require --algo fse only\n";
            return 2;
        }
    }
    if (fse_cfg.external_prior && (modes.size() != 1 || modes[0] != "reuse")) {
        std::cerr << "--fse-external-prior requires --mode reuse\n";
        return 2;
    }
    if (phase != "both" && phase != "encode" && phase != "decode") {
        std::cerr << "--phase must be both|encode|decode\n";
        return 2;
    }

    if (!input_path.empty() && dtypes.size() != 1) {
        std::cerr << "--input requires a single --dtype (bf16|e4m3|e5m2)\n";
        return 2;
    }

    std::vector<BenchRow> rows;
    for (const auto& dt : dtypes) {
        if (dt == "bf16") {
            std::vector<uint16_t> bf16;
            if (!input_path.empty()) {
                auto bytes = read_file_bytes(input_path);
                // --size truncates only when given explicitly; otherwise the whole file is used.
                if (size_specified && bytes.size() > raw_size) bytes.resize(raw_size);
                if (bytes.size() % 2 != 0) {
                    std::cerr << "BF16 --input byte length must be even, got " << bytes.size() << "\n";
                    return 2;
                }
                if (bytes.empty()) {
                    std::cerr << "BF16 --input is empty\n";
                    return 2;
                }
                bf16.resize(bytes.size() / 2);
                std::memcpy(bf16.data(), bytes.data(), bf16.size() * 2);
            } else {
                bf16 = gen_synth_bf16(raw_size / 2, dist, 42);
            }
            for (const auto& algo : algos) {
                for (const auto& mode : modes) {
                    for (size_t th : thread_list) {
                        rows.push_back(run_bf16(bf16, algo, mode, th, warmup, repeats, phase, verify, fse_cfg));
                    }
                }
            }
        } else if (dt == "e4m3" || dt == "e5m2") {
            std::vector<uint8_t> fp8;
            if (input_path.empty()) {
                fp8 = gen_synth_fp8(raw_size, dt == "e4m3", dist, dt == "e4m3" ? 43u : 44u);
            } else {
                fp8 = read_file_bytes(input_path);
                if (size_specified && fp8.size() > raw_size) fp8.resize(raw_size);
                if (fp8.empty()) {
                    std::cerr << "FP8 --input is empty\n";
                    return 2;
                }
            }
            for (const auto& algo : algos) {
                for (const auto& mode : modes) {
                    for (size_t th : thread_list) {
                        rows.push_back(run_fp8(fp8, dt, algo, mode, th, warmup, repeats, phase, verify, fse_cfg));
                    }
                }
            }
        } else {
            std::cerr << "Unsupported dtype: " << dt << "\n";
            return 2;
        }
    }

    if (out_fmt == "csv") {
        std::cout << "dtype,algo,mode,threads,raw_bytes,comp_bytes,compression_ratio_pct,"
                  << "enc_median_us,enc_mb_s,dec_median_us,dec_mb_s,roundtrip_ok,"
                  << "isa_adacode_simd,isa_e5m2_pack3,isa_pivco_split_merge,isa_pivco_prims\n";
        for (const auto& r : rows) {
            std::cout << r.dtype << "," << r.algo << "," << r.mode << "," << r.threads << ","
                      << r.raw_bytes << "," << r.comp_bytes << "," << std::fixed << std::setprecision(4)
                      << r.compression_ratio_pct << "," << std::setprecision(2) << r.enc_median_us << ","
                      << r.enc_mb_s << "," << r.dec_median_us << "," << r.dec_mb_s << ","
                      << (r.roundtrip_ok ? "true" : "false") << ",\"" << r.isa_adacode_simd << "\",\""
                      << r.isa_e5m2_pack3 << "\",\"" << r.isa_pivco_split_merge << "\",\""
                      << r.isa_pivco_prims << "\"\n";
        }
    } else if (out_fmt == "json") {
        std::cout << "[\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            std::cout << "  {\"dtype\":\"" << r.dtype << "\",\"algo\":\"" << r.algo
                      << "\",\"mode\":\"" << r.mode << "\",\"threads\":" << r.threads
                      << ",\"raw_bytes\":" << r.raw_bytes << ",\"comp_bytes\":" << r.comp_bytes
                      << ",\"compression_ratio_pct\":" << std::fixed << std::setprecision(4) << r.compression_ratio_pct
                      << ",\"enc_median_us\":" << std::setprecision(2) << r.enc_median_us
                      << ",\"enc_mb_s\":" << r.enc_mb_s
                      << ",\"dec_median_us\":" << r.dec_median_us
                      << ",\"dec_mb_s\":" << r.dec_mb_s
                      << ",\"roundtrip_ok\":" << (r.roundtrip_ok ? "true" : "false")
                      << ",\"isa_adacode_simd\":\"" << r.isa_adacode_simd
                      << "\",\"isa_e5m2_pack3\":\"" << r.isa_e5m2_pack3
                      << "\",\"isa_pivco_split_merge\":\"" << r.isa_pivco_split_merge
                      << "\",\"isa_pivco_prims\":\"" << r.isa_pivco_prims << "\"}";
            if (i + 1 < rows.size()) std::cout << ",";
            std::cout << "\n";
        }
        std::cout << "]\n";
    } else {
        std::cout << "Runtime ISA: "
                  << "isa_adacode_bf16_simd=" << act_codec::simd_backend_name()
                  << " | isa_adacode_fp8_simd=" << act_codec::adacode_fp8::simd_backend_name()
                  << " | isa_e5m2_pack3=" << act_codec::adacode_fp8::e5m2_pack3_backend_name()
                  << " | isa_pivco_split_merge=" << act_codec::pivco_fp8::fp8_simd_backend_name()
                  << " | isa_pivco_prims=" << act_codec::pivco_fp8::pivco_prims_backend_name()
                  << " (histogram=scalar)\n\n";
        std::cout << std::left << std::setw(6) << "dtype" << std::setw(9) << "algo"
                  << std::setw(8) << "mode" << std::setw(4) << "T"
                  << std::right << std::setw(10) << "raw_B" << std::setw(10) << "comp_B"
                  << std::setw(10) << "ratio(%)" << std::setw(11) << "enc_us"
                  << std::setw(11) << "enc_MB/s" << std::setw(11) << "dec_us"
                  << std::setw(11) << "dec_MB/s" << std::setw(6) << "ok" << "\n";
        std::cout << std::string(107, '-') << "\n";
        for (const auto& r : rows) {
            std::cout << std::left << std::setw(6) << r.dtype << std::setw(9) << r.algo
                      << std::setw(8) << r.mode << std::setw(4) << r.threads
                      << std::right << std::setw(10) << r.raw_bytes << std::setw(10) << r.comp_bytes
                      << std::setw(10) << std::fixed << std::setprecision(2) << r.compression_ratio_pct
                      << std::setw(11) << r.enc_median_us << std::setw(11) << r.enc_mb_s
                      << std::setw(11) << r.dec_median_us << std::setw(11) << r.dec_mb_s
                      << std::setw(6) << (r.roundtrip_ok ? "PASS" : "FAIL") << "\n";
        }
    }
    return 0;
}
