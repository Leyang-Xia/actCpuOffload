import sys
src='/workspace/pivco_baseline_xp/real_compare/avx2/src/compare_saved_tensors_avx2_sample.cpp'
dst='/workspace/pivco_mt_opt_full_avx2/compare_saved_tensors_mt_opt_full_avx2.cpp'
s=open(src).read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt,(a,s.count(a))
    s=s.replace(a,b)

rep('''    // XP variant: fixed PivCo prims backend + optional sample list. Protocol otherwise unchanged.
    if (argc < 6) {
        std::cerr << "Usage: compare_saved_tensors_avx2_sample <model_name> <saved_dir> <out_jsonl> "
                     "<backend_name> <sample_tsv|-> [warmup=1] [repeats=5]\\n";
        return 2;
    }
''','''    // XP full-run harness (optimized PivCo, PivCo prims fixed to x86_avx2).
    // Derived from compare_saved_tensors_avx2_sample.cpp; protocol unchanged; sample path must be "-".
    // Adds untimed 1T-vs-4T output-identity checks recorded per codec.
    if (argc < 6) {
        std::cerr << "Usage: compare_saved_tensors_mt_opt_full_avx2 <model_name> <saved_dir> <out_jsonl> "
                     "x86_avx2 - [warmup=1] [repeats=5]\\n";
        return 2;
    }
''')
rep('''    const std::string backend = argv[4];
''','''    const std::string backend = argv[4];
    if (backend != "x86_avx2") {
        std::cerr << "FATAL this harness only accepts backend x86_avx2, got " << backend << "\\n";
        return 3;
    }
    if (std::string(argv[5]) != "-") {
        std::cerr << "FATAL full run requires sample path '-'\\n";
        return 3;
    }
    {
        std::ifstream probe(out_path);
        if (probe.good()) {
            std::cerr << "FATAL output already exists, refusing to overwrite " << out_path << "\\n";
            return 3;
        }
    }
''')

# identity struct
rep('''void emit_codec_json(std::ostream& os, const char* name, const TimingRow& r) {''','''struct IdentRow {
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
    os << '"' << name << "\\":{"
       << "\\"online_enc_1t4t_identical\\":" << b(r.online_enc_1t4t_identical) << ','
       << "\\"online_dec_1t4t_identical\\":" << b(r.online_dec_1t4t_identical) << ','
       << "\\"online_dec4_roundtrip_ok\\":" << b(r.online_dec4_roundtrip_ok) << ','
       << "\\"reuse_checked\\":" << b(r.reuse_checked) << ',';
    if (r.reuse_checked) {
        os << "\\"reuse_enc_1t4t_identical\\":" << b(r.reuse_enc_1t4t_identical) << ','
           << "\\"reuse_dec_1t4t_identical\\":" << b(r.reuse_dec_1t4t_identical) << ','
           << "\\"reuse_dec4_roundtrip_ok\\":" << b(r.reuse_dec4_roundtrip_ok) << ',';
    } else {
        os << "\\"reuse_enc_1t4t_identical\\":null,"
           << "\\"reuse_dec_1t4t_identical\\":null,"
           << "\\"reuse_dec4_roundtrip_ok\\":null,";
    }
    os << "\\"all_ok\\":" << b(r.all_ok()) << '}';
}

void emit_codec_json(std::ostream& os, const char* name, const TimingRow& r) {''')

rep('''            TimingRow pivco_row, ada_c_row, ada_z_row;
''','''            TimingRow pivco_row, ada_c_row, ada_z_row;
            IdentRow pivco_id, ada_c_id, ada_z_id;
            std::vector<uint8_t> pivco_online_enc, pivco_reuse_enc;
            std::vector<uint8_t> ada_c_online_enc, ada_c_reuse_enc;
            std::vector<uint8_t> ada_z_online_enc, ada_z_reuse_enc;
''')

# capture payloads (copies, untimed)
rep('''                enc1();
                pivco_row.comp_bytes = enc.size();''','''                enc1();
                pivco_row.comp_bytes = enc.size();
                pivco_online_enc = enc;''')
rep('''                    r1();
                    pivco_row.reuse_comp_bytes = static_cast<int64_t>(enc.size());
                    std::vector<uint8_t> reuse_enc = enc;''','''                    r1();
                    pivco_row.reuse_comp_bytes = static_cast<int64_t>(enc.size());
                    std::vector<uint8_t> reuse_enc = enc;
                    pivco_reuse_enc = reuse_enc;''')
rep('''                enc1();
                ada_c_row.comp_bytes = enc.size();''','''                enc1();
                ada_c_row.comp_bytes = enc.size();
                ada_c_online_enc = enc;''')
rep('''                    r1();
                    ada_c_row.reuse_comp_bytes = static_cast<int64_t>(enc.size());
                    std::vector<uint8_t> reuse_enc = enc;''','''                    r1();
                    ada_c_row.reuse_comp_bytes = static_cast<int64_t>(enc.size());
                    std::vector<uint8_t> reuse_enc = enc;
                    ada_c_reuse_enc = reuse_enc;''')
rep('''                enc1();
                ada_z_row.comp_bytes = enc.size();''','''                enc1();
                ada_z_row.comp_bytes = enc.size();
                ada_z_online_enc = enc;''')
rep('''                    r1();
                    ada_z_row.reuse_comp_bytes = static_cast<int64_t>(enc.size());
                    std::vector<uint8_t> reuse_enc = enc;''','''                    r1();
                    ada_z_row.reuse_comp_bytes = static_cast<int64_t>(enc.size());
                    std::vector<uint8_t> reuse_enc = enc;
                    ada_z_reuse_enc = reuse_enc;''')

checks = r'''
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
'''
# problem: prev priors are overwritten before the check point. Save copies before overwrite.
rep('''            // prior of this tensor becomes the prior for the next tensor in the file,
            // whether or not this tensor is sampled
            prev_pivco = act_codec::pivco_bf16::fit_prior(vals.data(), vals.size());''','''            const bool chk_have_prev_pivco = have_prev_pivco;
            const act_codec::pivco_bf16::Prior prev_pivco_for_check = prev_pivco;
            (void)chk_have_prev_pivco;
            // prior of this tensor becomes the prior for the next tensor in the file,
            // whether or not this tensor is sampled
            prev_pivco = act_codec::pivco_bf16::fit_prior(vals.data(), vals.size());''')
rep('''            prev_ada_c = act_codec::fit_prior(vals.data(), vals.size(),
                                              act_codec::Selector::ContiguousOpt);''','''            const act_codec::Prior prev_ada_c_for_check = prev_ada_c;
            prev_ada_c = act_codec::fit_prior(vals.data(), vals.size(),
                                              act_codec::Selector::ContiguousOpt);''')
rep('''            prev_ada_z =
                act_codec::fit_prior(vals.data(), vals.size(), act_codec::Selector::ZeroAware);''','''            const act_codec::Prior prev_ada_z_for_check = prev_ada_z;
            prev_ada_z =
                act_codec::fit_prior(vals.data(), vals.size(), act_codec::Selector::ZeroAware);''')

rep('''            if (!selected) continue;
''', checks + '''
            if (!selected) continue;

            if (!pivco_id.all_ok() || !ada_c_id.all_ok() || !ada_z_id.all_ok()) {
                ++failed;
                ++ident_failed;
            }
''')
rep('''    size_t measured = 0;
    size_t failed = 0;''','''    size_t measured = 0;
    size_t failed = 0;
    size_t ident_failed = 0;''')
rep('''            emit_codec_json(out, "adacode_zero_aware", ada_z_row);
            out << "}\\n";''','''            emit_codec_json(out, "adacode_zero_aware", ada_z_row);
            out << ",\\"identity_1t_4t\\":{";
            emit_ident_json(out, "pivco_bf16", pivco_id);
            out << ',';
            emit_ident_json(out, "adacode_contiguous_opt", ada_c_id);
            out << ',';
            emit_ident_json(out, "adacode_zero_aware", ada_z_id);
            out << "}";
            out << "}\\n";''')
rep('''              << " final_isa_pivco_prims=" << act_codec::pivco_bf16::pivco_prims_backend_name() << "\\n";''','''              << " ident_failed=" << ident_failed
              << " final_isa_pivco_prims=" << act_codec::pivco_bf16::pivco_prims_backend_name() << "\\n";''')
open(dst,'w').write(s)
print('ok')
