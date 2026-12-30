#pragma once

// Helper included inside codec_bench_cli.cpp's anonymous namespace after BenchRow,
// median_us, and fill_isa are defined.

struct FseBenchConfig {
    uint8_t table_log = 0;
    bool external_prior = false;
};

inline BenchRow run_fse_bf16(const std::vector<uint16_t>& data, const std::string& mode,
                             size_t threads, int warmup, int repeats, const std::string& phase,
                             bool verify, const FseBenchConfig& cfg) {
    BenchRow r;
    r.dtype = "bf16";
    r.algo = "fse";
    r.mode = mode;
    r.threads = threads;
    r.raw_bytes = data.size() * 2;
    fill_isa(r);

    std::vector<uint8_t> enc;
    std::vector<uint16_t> dec;
    std::vector<double> enc_us, dec_us;
    enc_us.reserve(repeats);
    dec_us.reserve(repeats);

    act_codec::fse_codec::EncodeOptions opts;
    opts.table_log = cfg.table_log;
    opts.external_prior = (mode == "reuse") && cfg.external_prior;

    act_codec::fse_codec::Prior prior;
    const act_codec::fse_codec::Prior* prior_ptr = nullptr;
    if (mode == "reuse") {
        prior = act_codec::fse_codec::fit_prior(data.data(), data.size(), cfg.table_log);
        prior_ptr = &prior;
    }

    auto do_enc = [&]() {
        if (threads <= 1) {
            act_codec::fse_codec::encode(data.data(), data.size(), enc, opts, prior_ptr);
        } else {
            act_codec::fse_codec::encode_parallel(data.data(), data.size(), enc, threads, opts, prior_ptr);
        }
    };
    auto do_dec = [&]() {
        return (threads <= 1)
                   ? act_codec::fse_codec::decode(enc.data(), enc.size(), dec, nullptr, prior_ptr)
                   : act_codec::fse_codec::decode_parallel(enc.data(), enc.size(), dec, threads,
                                                           nullptr, prior_ptr);
    };

    const bool do_encode_phase = (phase != "decode");
    const bool do_decode_phase = (phase != "encode");
    if (phase == "both") {
        for (int i = 0; i < warmup; ++i) { do_enc(); do_dec(); }
    } else if (phase == "encode") {
        for (int i = 0; i < warmup; ++i) do_enc();
    } else {
        do_enc();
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
        ok = do_dec();
    }
    r.roundtrip_ok = verify ? (ok && (dec == data)) : ok;

    r.comp_bytes = enc.size();
    r.compression_ratio_pct =
        (r.raw_bytes > 0) ? (1.0 - double(r.comp_bytes) / double(r.raw_bytes)) * 100.0 : 0.0;
    r.enc_median_us = median_us(enc_us);
    r.dec_median_us = median_us(dec_us);
    r.enc_mb_s = (r.enc_median_us > 0.0) ? (double(r.raw_bytes) / 1e6) / (r.enc_median_us / 1e6) : 0.0;
    r.dec_mb_s = (r.dec_median_us > 0.0) ? (double(r.raw_bytes) / 1e6) / (r.dec_median_us / 1e6) : 0.0;
    return r;
}

inline BenchRow run_fse_fp8(const std::vector<uint8_t>& data, const std::string& dtype,
                            const std::string& mode, size_t threads, int warmup, int repeats,
                            const std::string& phase, bool verify, const FseBenchConfig& cfg) {
    BenchRow r;
    r.dtype = dtype;
    r.algo = "fse";
    r.mode = mode;
    r.threads = threads;
    r.raw_bytes = data.size();
    fill_isa(r);

    std::vector<uint8_t> enc;
    std::vector<uint8_t> dec;
    std::vector<double> enc_us, dec_us;
    enc_us.reserve(repeats);
    dec_us.reserve(repeats);

    const auto fmt = (dtype == "e4m3") ? act_codec::fse_codec::Format::E4M3FN
                                       : act_codec::fse_codec::Format::E5M2;
    act_codec::fse_codec::EncodeOptions opts;
    opts.table_log = cfg.table_log;
    opts.external_prior = (mode == "reuse") && cfg.external_prior;

    act_codec::fse_codec::Prior prior;
    const act_codec::fse_codec::Prior* prior_ptr = nullptr;
    if (mode == "reuse") {
        prior = act_codec::fse_codec::fit_prior(data.data(), data.size(), fmt, cfg.table_log);
        prior_ptr = &prior;
    }

    auto do_enc = [&]() {
        if (threads <= 1) {
            act_codec::fse_codec::encode(data.data(), data.size(), fmt, enc, opts, prior_ptr);
        } else {
            act_codec::fse_codec::encode_parallel(data.data(), data.size(), fmt, enc, threads, opts, prior_ptr);
        }
    };
    auto do_dec = [&]() {
        return (threads <= 1)
                   ? act_codec::fse_codec::decode(enc.data(), enc.size(), dec, nullptr, prior_ptr)
                   : act_codec::fse_codec::decode_parallel(enc.data(), enc.size(), dec, threads,
                                                           nullptr, prior_ptr);
    };

    const bool do_encode_phase = (phase != "decode");
    const bool do_decode_phase = (phase != "encode");
    if (phase == "both") {
        for (int i = 0; i < warmup; ++i) { do_enc(); do_dec(); }
    } else if (phase == "encode") {
        for (int i = 0; i < warmup; ++i) do_enc();
    } else {
        do_enc();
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
        ok = do_dec();
    }
    r.roundtrip_ok = verify ? (ok && (dec == data)) : ok;

    r.comp_bytes = enc.size();
    r.compression_ratio_pct =
        (r.raw_bytes > 0) ? (1.0 - double(r.comp_bytes) / double(r.raw_bytes)) * 100.0 : 0.0;
    r.enc_median_us = median_us(enc_us);
    r.dec_median_us = median_us(dec_us);
    r.enc_mb_s = (r.enc_median_us > 0.0) ? (double(r.raw_bytes) / 1e6) / (r.enc_median_us / 1e6) : 0.0;
    r.dec_mb_s = (r.dec_median_us > 0.0) ? (double(r.raw_bytes) / 1e6) / (r.dec_median_us / 1e6) : 0.0;
    return r;
}
