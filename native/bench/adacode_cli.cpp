#include "act_codec/adacode.hpp"

#include <cstdint>
#include <fstream>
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: adacode_cli <encode|decode> <input_path> <output_path> [selector] [threads]\n";
        return 2;
    }
    const std::string cmd = argv[1];
    const std::string in_path = argv[2];
    const std::string out_path = argv[3];

    std::vector<uint8_t> in_bytes;
    if (!read_file(in_path, in_bytes)) {
        std::cerr << "Failed to read " << in_path << "\n";
        return 1;
    }

    if (cmd == "encode") {
        if (in_bytes.size() % 2 != 0) {
            std::cerr << "Raw BF16 input byte size must be even\n";
            return 1;
        }
        const size_t n = in_bytes.size() / 2;
        std::vector<uint16_t> vals(n);
        for (size_t i = 0; i < n; ++i) {
            vals[i] = static_cast<uint16_t>(in_bytes[i * 2]) | (static_cast<uint16_t>(in_bytes[i * 2 + 1]) << 8);
        }
        act_codec::EncodeOptions opts;
        if (argc >= 5) {
            const std::string sel = argv[4];
            if (sel == "adacode_topk") opts.selector = act_codec::Selector::AdacodeTopK;
            else if (sel == "zero_aware") opts.selector = act_codec::Selector::ZeroAware;
            else opts.selector = act_codec::Selector::ContiguousOpt;
        }
        std::vector<uint8_t> encoded;
        act_codec::encode(vals.data(), vals.size(), encoded, opts);
        if (!write_file(out_path, encoded.data(), encoded.size())) {
            std::cerr << "Failed to write " << out_path << "\n";
            return 1;
        }
        return 0;
    }

    if (cmd == "decode") {
        size_t threads = (argc >= 5) ? static_cast<size_t>(std::stoul(argv[4])) : 1;
        std::vector<uint16_t> vals;
        if (!act_codec::decode_parallel(in_bytes.data(), in_bytes.size(), vals, threads)) {
            std::cerr << "Failed to decode ADAC payload\n";
            return 1;
        }
        std::vector<uint8_t> out_bytes(vals.size() * 2);
        for (size_t i = 0; i < vals.size(); ++i) {
            out_bytes[i * 2] = static_cast<uint8_t>(vals[i] & 0xFFu);
            out_bytes[i * 2 + 1] = static_cast<uint8_t>((vals[i] >> 8) & 0xFFu);
        }
        if (!write_file(out_path, out_bytes.data(), out_bytes.size())) {
            std::cerr << "Failed to write " << out_path << "\n";
            return 1;
        }
        return 0;
    }

    std::cerr << "Unknown subcommand: " << cmd << "\n";
    return 2;
}
