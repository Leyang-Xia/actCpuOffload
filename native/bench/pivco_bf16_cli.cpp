#include "act_codec/pivco_bf16.hpp"

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {
bool read_file(const std::string& path, std::vector<uint8_t>& data) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamsize sz = in.tellg();
    in.seekg(0, std::ios::beg);
    data.resize(static_cast<size_t>(sz));
    if (sz > 0 && !in.read(reinterpret_cast<char*>(data.data()), sz)) return false;
    return true;
}
bool write_file(const std::string& path, const uint8_t* ptr, size_t len) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    if (len > 0 && !out.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(len))) return false;
    return true;
}
std::vector<uint16_t> bytes_to_u16_le(const std::vector<uint8_t>& bytes) {
    const size_t n = bytes.size() / 2;
    std::vector<uint16_t> vals(n);
    for (size_t i = 0; i < n; ++i) {
        vals[i] = static_cast<uint16_t>(bytes[i * 2]) | (static_cast<uint16_t>(bytes[i * 2 + 1]) << 8);
    }
    return vals;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage:\n"
                  << "  pivco_bf16_cli encode <input.bf16> <output.pbf1> [threads] [block_size]\n"
                  << "  pivco_bf16_cli decode <input.pbf1> <output.bf16> [threads]\n"
                  << "  pivco_bf16_cli bench  <input.bf16> [iters] [threads] [block_size]\n";
        return 2;
    }
    const std::string cmd = argv[1];
    const std::string in_path = argv[2];
    std::vector<uint8_t> in_bytes;
    if (!read_file(in_path, in_bytes)) {
        std::cerr << "Failed to read " << in_path << "\n";
        return 1;
    }
    if (cmd == "encode") {
        if (argc < 4) return 2;
        if (in_bytes.size() % 2 != 0) return 1;
        const size_t threads = (argc >= 5) ? static_cast<size_t>(std::stoul(argv[4])) : 1;
        act_codec::pivco_bf16::EncodeOptions opts;
        if (argc >= 6) opts.block_size = static_cast<uint32_t>(std::stoul(argv[5]));
        const auto vals = bytes_to_u16_le(in_bytes);
        std::vector<uint8_t> encoded;
        if (threads <= 1) act_codec::pivco_bf16::encode(vals.data(), vals.size(), encoded, opts);
        else act_codec::pivco_bf16::encode_parallel(vals.data(), vals.size(), encoded, threads, opts);
        return write_file(argv[3], encoded.data(), encoded.size()) ? 0 : 1;
    }
    if (cmd == "decode") {
        if (argc < 4) return 2;
        const size_t threads = (argc >= 5) ? static_cast<size_t>(std::stoul(argv[4])) : 1;
        std::vector<uint16_t> vals;
        const bool ok = (threads <= 1)
                            ? act_codec::pivco_bf16::decode(in_bytes.data(), in_bytes.size(), vals)
                            : act_codec::pivco_bf16::decode_parallel(in_bytes.data(), in_bytes.size(), vals, threads);
        if (!ok) return 1;
        std::vector<uint8_t> out_bytes(vals.size() * 2);
        for (size_t i = 0; i < vals.size(); ++i) {
            out_bytes[i * 2] = static_cast<uint8_t>(vals[i] & 0xFFu);
            out_bytes[i * 2 + 1] = static_cast<uint8_t>((vals[i] >> 8) & 0xFFu);
        }
        return write_file(argv[3], out_bytes.data(), out_bytes.size()) ? 0 : 1;
    }
    if (cmd == "bench") {
        if (in_bytes.size() % 2 != 0) return 1;
        const size_t iters = (argc >= 4) ? static_cast<size_t>(std::stoul(argv[3])) : 10;
        const size_t threads = (argc >= 5) ? static_cast<size_t>(std::stoul(argv[4])) : 1;
        act_codec::pivco_bf16::EncodeOptions opts;
        if (argc >= 6) opts.block_size = static_cast<uint32_t>(std::stoul(argv[5]));
        const auto vals = bytes_to_u16_le(in_bytes);
        std::vector<uint8_t> encoded;
        std::vector<uint16_t> decoded;
        if (threads <= 1) act_codec::pivco_bf16::encode(vals.data(), vals.size(), encoded, opts);
        else act_codec::pivco_bf16::encode_parallel(vals.data(), vals.size(), encoded, threads, opts);
        act_codec::pivco_bf16::Header hdr{};
        const bool ok = (threads <= 1)
                            ? act_codec::pivco_bf16::decode(encoded.data(), encoded.size(), decoded, &hdr)
                            : act_codec::pivco_bf16::decode_parallel(encoded.data(), encoded.size(), decoded, threads, &hdr);
        if (!ok || decoded != vals) { std::cerr << "Roundtrip verification FAILED\n"; return 1; }
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t it = 0; it < iters; ++it) {
            if (threads <= 1) act_codec::pivco_bf16::encode(vals.data(), vals.size(), encoded, opts);
            else act_codec::pivco_bf16::encode_parallel(vals.data(), vals.size(), encoded, threads, opts);
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (size_t it = 0; it < iters; ++it) {
            if (threads <= 1) act_codec::pivco_bf16::decode(encoded.data(), encoded.size(), decoded);
            else act_codec::pivco_bf16::decode_parallel(encoded.data(), encoded.size(), decoded, threads);
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double enc_sec = std::chrono::duration<double>(t1 - t0).count();
        const double dec_sec = std::chrono::duration<double>(t2 - t1).count();
        const double orig_gb = static_cast<double>(in_bytes.size()) * static_cast<double>(iters) / 1e9;
        const double comp_rate = act_codec::pivco_bf16::compression_rate_percent(in_bytes.size(), encoded.size());
        std::cout << std::fixed << std::setprecision(2)
                  << "bf16_simd=" << act_codec::pivco_bf16::bf16_simd_backend_name()
                  << " pivco_prims=" << act_codec::pivco_bf16::pivco_prims_backend_name()
                  << " threads=" << threads
                  << " block_size=" << hdr.block_size
                  << " orig_bytes=" << in_bytes.size()
                  << " comp_bytes=" << encoded.size()
                  << " comp_rate_pct=" << comp_rate
                  << " raw_fallback=" << (hdr.raw_fallback() ? 1 : 0)
                  << " single_symbol=" << (hdr.single_symbol() ? 1 : 0)
                  << " enc_gbps=" << (enc_sec > 0.0 ? orig_gb / enc_sec : 0.0)
                  << " dec_gbps=" << (dec_sec > 0.0 ? orig_gb / dec_sec : 0.0)
                  << " roundtrip=OK\n";
        return 0;
    }
    return 2;
}
