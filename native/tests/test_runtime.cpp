#include "act_codec/runtime.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

#define REQUIRE(cond)                                                                         \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::cerr << "Assertion failed at " << __FILE__ << ":" << __LINE__ << ": " #cond  \
                      << "\n";                                                                \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

std::vector<uint16_t> make_bf16(size_t n, uint8_t center_exp, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = rng() % 1000;
        uint8_t exp = center_exp;
        if (r < 40) exp = static_cast<uint8_t>(center_exp - 2);
        else if (r < 220) exp = static_cast<uint8_t>(center_exp - 1);
        else if (r < 680) exp = center_exp;
        else if (r < 920) exp = static_cast<uint8_t>(center_exp + 1);
        else if (r < 985) exp = static_cast<uint8_t>(center_exp + 2);
        else exp = static_cast<uint8_t>(center_exp + 6);
        const uint16_t sign = static_cast<uint16_t>(rng() & 1u);
        const uint16_t mant = static_cast<uint16_t>(rng() & 0x7Fu);
        out[i] = static_cast<uint16_t>((sign << 15) | (static_cast<uint16_t>(exp) << 7) | mant);
    }
    return out;
}

}  // namespace

int main() {
    using namespace act_codec::runtime;

    // 1. SharedArenaPool: 32B sign_mass alignment, coalescing, tail shrinking, and zero leaks.
    {
        SharedArenaPool arena(2u * 1024u * 1024u);
        uint8_t* p1 = nullptr;
        size_t cap1 = 0;
        uint64_t s1 = arena.allocate(400000, &p1, &cap1);
        REQUIRE(s1 != 0);
        REQUIRE(cap1 >= 400000);
        // sign_mass sits at p1 + 20 -> must be 32-byte aligned for AVX2 NT stores!
        REQUIRE((reinterpret_cast<uintptr_t>(p1 + act_codec::kAdacHeaderSize) & 31u) == 0);

        uint8_t* p2 = nullptr;
        uint64_t s2 = arena.allocate(300000, &p2);
        REQUIRE(s2 != 0);
        REQUIRE((reinterpret_cast<uintptr_t>(p2 + act_codec::kAdacHeaderSize) & 31u) == 0);

        arena.shrink_tail(s1, 120000);
        const uint8_t* gp1 = nullptr;
        size_t gbytes1 = 0;
        REQUIRE(arena.get(s1, &gp1, &gbytes1));
        REQUIRE(gp1 == p1);
        REQUIRE(gbytes1 == 120000);

        // Non-LIFO free (free s1 then s2) must coalesce cleanly back to 1 free span!
        REQUIRE(arena.free(s1));
        REQUIRE(arena.free(s2));
        auto st = arena.stats();
        REQUIRE(st.current_live_span_bytes == 0);
        REQUIRE(st.current_payload_bytes == 0);
        REQUIRE(st.external_fragmentation_ratio == 0.0);
        REQUIRE(st.alloc_count == 2);
        REQUIRE(st.free_count == 2);
    }

    // 1b. SharedArenaPool: exact-sized large chunks (> chunk_bytes/2) and empty-chunk eviction on growth.
    {
        SharedArenaPool arena(16u * 1024u * 1024u);
        uint8_t* p1 = nullptr;
        uint64_t s1 = arena.allocate(10u * 1024u * 1024u, &p1);
        REQUIRE(s1 != 0);
        REQUIRE(arena.free(s1));
        uint8_t* p2 = nullptr;
        uint64_t s2 = arena.allocate(12u * 1024u * 1024u, &p2);
        REQUIRE(s2 != 0);
        const auto st = arena.stats();
        REQUIRE(st.peak_committed_bytes <= 13u * 1024u * 1024u);
        REQUIRE(st.current_committed_bytes <= 13u * 1024u * 1024u);
        REQUIRE(arena.free(s2));
    }

    // 1c. Defaults and cold sampled predictor seeding keep first-step committed arena tight.
    {
        HostStoreConfig dcfg;
        REQUIRE(dcfg.nt_store_policy == NtStorePolicy::Auto);
        REQUIRE(dcfg.nt_store_llc_bytes == 0);
        REQUIRE(dcfg.arena_chunk_bytes == 16u * 1024u * 1024u);

        const size_t detected_llc = detect_host_llc_bytes();
        REQUIRE(detected_llc >= (size_t{1} << 20));
        REQUIRE(detected_llc <= (size_t{4} << 30));

        constexpr size_t kMib = size_t{1} << 20;
        // Policy Off / On override everything.
        REQUIRE(!resolve_nt_store_decision(NtStorePolicy::Off, 192 * kMib, 256 * kMib, 64 * kMib, 8));
        REQUIRE(resolve_nt_store_decision(NtStorePolicy::On, 1 * kMib, 1 * kMib, 64 * kMib, 1));
        // Auto stays off for <= 2 workers or tensors < 4 MiB or working set <= LLC.
        REQUIRE(!resolve_nt_store_decision(NtStorePolicy::Auto, 192 * kMib, 192 * kMib, 64 * kMib, 2));
        REQUIRE(!resolve_nt_store_decision(NtStorePolicy::Auto, 192 * kMib, 192 * kMib, 64 * kMib, 1));
        REQUIRE(!resolve_nt_store_decision(NtStorePolicy::Auto, 2 * kMib, 128 * kMib, 64 * kMib, 8));
        REQUIRE(!resolve_nt_store_decision(NtStorePolicy::Auto, 48 * kMib, 64 * kMib, 64 * kMib, 8));
        // Auto turns on when workers > 2, tensor >= 4 MiB, and either tensor or working set > LLC.
        REQUIRE(resolve_nt_store_decision(NtStorePolicy::Auto, 192 * kMib, 192 * kMib, 96 * kMib, 8));
        REQUIRE(resolve_nt_store_decision(NtStorePolicy::Auto, 8 * kMib, 100 * kMib, 96 * kMib, 8));

        CompressedHostStore store(dcfg);
        REQUIRE(store.effective_llc_bytes() == detected_llc);
        auto t = make_bf16(4u * 1024u * 1024u, 125, 31415);  // 8 MiB raw, ~2% exc
        auto er = store.encode_sync(777, t.data(), t.size());
        REQUIRE(er.status == JobStatus::Completed);
        REQUIRE(er.slot_id != 0);
        const auto st = store.stats();
        REQUIRE(st.arena.overflow_count == 0);
        REQUIRE(st.arena.peak_live_span_bytes < (er.raw_bytes * 75) / 100);
        REQUIRE(st.arena.peak_live_span_bytes <= er.stored_bytes + (er.raw_bytes / 20));
        REQUIRE(st.effective_llc_bytes == detected_llc);
        REQUIRE(st.nt_store_policy == NtStorePolicy::Auto);
        std::vector<uint16_t> out(t.size(), 0);
        auto dr = store.decode_sync(er.slot_id, out.data(), out.size(), true);
        REQUIRE(dr.status == JobStatus::Completed);
        REQUIRE(out == t);
    }

    // 1d. Live CompressedHostStore dynamic working-set NT-store switching under Auto policy.
    {
        HostStoreConfig acfg;
        acfg.num_workers = 4;
        acfg.arena_chunk_bytes = 8u * 1024u * 1024u;
        acfg.nt_store_policy = NtStorePolicy::Auto;
        acfg.nt_store_llc_bytes = 6u * 1024u * 1024u;  // 6 MiB LLC threshold
        CompressedHostStore astore(acfg);
        REQUIRE(astore.effective_llc_bytes() == 6u * 1024u * 1024u);

        // 4 MiB tensor with empty arena: working_set 4 MiB <= 6 MiB -> NT off.
        auto t4 = make_bf16(2u * 1024u * 1024u, 125, 404);
        auto er1 = astore.encode_sync(11, t4.data(), t4.size());
        REQUIRE(er1.status == JobStatus::Completed);
        REQUIRE(astore.stats().nt_store_encode_jobs == 0);

        // 8 MiB tensor -> exceeds 6 MiB LLC -> NT on when hw_threads > 2.
        auto t8 = make_bf16(4u * 1024u * 1024u, 125, 808);
        auto er2 = astore.encode_sync(12, t8.data(), t8.size());
        REQUIRE(er2.status == JobStatus::Completed);
        std::vector<uint16_t> out8(t8.size(), 0);
        auto dr2 = astore.decode_sync(er2.slot_id, out8.data(), out8.size(), true);
        REQUIRE(dr2.status == JobStatus::Completed);
        REQUIRE(out8 == t8);
        if (act_codec::max_hardware_threads() > 2) {
            REQUIRE(astore.stats().nt_store_encode_jobs == 1);
            REQUIRE(astore.stats().nt_store_decode_jobs == 1);
        } else {
            REQUIRE(astore.stats().nt_store_encode_jobs == 0);
            REQUIRE(astore.stats().nt_store_decode_jobs == 0);
        }
        REQUIRE(astore.free_slot(er1.slot_id));
    }

    // 2. ExcRatioQuantilePredictor: shape-invariant across MoE token swings.
    {
        ExcRatioQuantilePredictor pred(16, 0.99, 0.03);
        const uint64_t key = 0x12345678ULL;
        for (int step = 0; step < 12; ++step) {
            pred.observe(key, 0.05 + 0.002 * step);  // max ~0.072
        }
        const size_t small_n = 131072;
        const size_t large_n = 524288;
        const size_t small_pred = pred.predict_bytes(key, small_n, 3, 10);
        const size_t large_pred = pred.predict_bytes(key, large_n, 3, 10);
        REQUIRE(large_pred > small_pred * 3);
        REQUIRE(small_pred < act_codec::encoded_max_size(small_n));
    }

    // 3. CompressedHostStore: sync + async multi-slice encode/decode, rare overflow, noise raw fallback,
    //    cancel-while-queued, promote, and 1F1B non-LIFO roundtrip.
    {
        HostStoreConfig cfg;
        cfg.num_workers = 4;
        cfg.arena_chunk_bytes = 8u * 1024u * 1024u;
        cfg.slice_bytes = 512u * 1024u;  // force multiple slices on >= 1 MiB tensors
        cfg.nt_store_policy = NtStorePolicy::On;
        CompressedHostStore store(cfg);

        // Sync roundtrip
        auto t_sync = make_bf16(262144, 126, 77);
        auto er_sync = store.encode_sync(111, t_sync.data(), t_sync.size());
        REQUIRE(er_sync.status == JobStatus::Completed);
        REQUIRE(er_sync.slot_id != 0);
        REQUIRE(er_sync.stored_bytes < er_sync.raw_bytes);
        std::vector<uint16_t> out_sync(t_sync.size(), 0);
        auto dr_sync = store.decode_sync(er_sync.slot_id, out_sync.data(), out_sync.size(), true);
        REQUIRE(dr_sync.status == JobStatus::Completed);
        REQUIRE(out_sync == t_sync);

        // Async multi-slice roundtrip (3 MiB BF16 = 1.5M elems -> 3 slices)
        constexpr size_t kBigN = 1572864;
        std::vector<std::vector<uint16_t>> inputs;
        std::vector<uint64_t> enc_jobs;
        for (int i = 0; i < 6; ++i) {
            inputs.push_back(make_bf16(kBigN, static_cast<uint8_t>(124 + (i % 3)), 900 + i));
        }
        for (int i = 0; i < 6; ++i) {
            enc_jobs.push_back(store.submit_encode(
                static_cast<uint64_t>(200 + i),
                inputs[i].data(),
                inputs[i].size(),
                static_cast<double>(100 - i)));
        }

        std::vector<EncodeJobResult> enc_res(6);
        // Non-LIFO completion order simulating 1F1B (consume 0, 2, 1, 5, 4, 3)
        for (int idx : {0, 2, 1, 5, 4, 3}) {
            enc_res[idx] = store.wait_encode(enc_jobs[idx]);
            REQUIRE(enc_res[idx].status == JobStatus::Completed);
            REQUIRE(enc_res[idx].slot_id != 0);
        }

        // Submit decode jobs at Prefetch, promote one to Demand, verify bit-exact!
        std::vector<std::vector<uint16_t>> outputs(6, std::vector<uint16_t>(kBigN, 0));
        std::vector<uint64_t> dec_jobs(6);
        for (int idx = 0; idx < 6; ++idx) {
            dec_jobs[idx] = store.submit_decode(
                enc_res[idx].slot_id,
                outputs[idx].data(),
                outputs[idx].size(),
                JobPriorityTier::PrefetchDecode,
                static_cast<double>(10.0 + idx),
                true);
        }
        store.promote_job(dec_jobs[4], JobPriorityTier::DemandDecode, 1.0);
        for (int idx = 0; idx < 6; ++idx) {
            auto dr = store.wait_decode(dec_jobs[idx]);
            REQUIRE(dr.status == JobStatus::Completed);
            REQUIRE(dr.decoded_elements == kBigN);
            REQUIRE(outputs[idx] == inputs[idx]);
        }

        // Incompressible noise triggers raw fallback cleanly and still decodes bit-exact.
        std::mt19937 rng(321);
        std::vector<uint16_t> noise(kBigN);
        for (auto& v : noise) v = static_cast<uint16_t>(rng() & 0xFFFFu);
        uint64_t j_noise = store.submit_encode(999, noise.data(), noise.size(), 1.0);
        auto er_noise = store.wait_encode(j_noise);
        REQUIRE(er_noise.status == JobStatus::Completed);
        REQUIRE(er_noise.raw_fallback);
        REQUIRE(er_noise.slot_id != 0);
        std::vector<uint16_t> noise_out(kBigN, 0);
        auto dr_noise = store.decode_sync(er_noise.slot_id, noise_out.data(), noise_out.size(), true);
        REQUIRE(dr_noise.status == JobStatus::Completed);
        REQUIRE(noise_out == noise);

        // Distribution shift overflow test: train predictor on tight exp=126 (~3% exc),
        // then feed key_hash a shifted tensor (~25% exc) with same prior -> triggers overflow copy cleanly!
        auto low_exc = make_bf16(262144, 126, 1001);
        for (int s = 0; s < 3; ++s) {
            auto r = store.encode_sync(5555, low_exc.data(), low_exc.size());
            REQUIRE(r.status == JobStatus::Completed);
            store.free_slot(r.slot_id);
        }
        // Build shifted tensor (center exp=127 where ~50% miss 126's narrow window)
        auto shifted = make_bf16(262144, 130, 2002);
        uint64_t j_ov = store.submit_encode(5555, shifted.data(), shifted.size(), 10.0);
        auto r_ov = store.wait_encode(j_ov);
        REQUIRE(r_ov.status == JobStatus::Completed);
        std::vector<uint16_t> ov_out(shifted.size(), 0);
        auto dr_ov = store.decode_sync(r_ov.slot_id, ov_out.data(), ov_out.size(), true);
        REQUIRE(dr_ov.status == JobStatus::Completed);
        REQUIRE(ov_out == shifted);

        store.wait_idle();
        auto final_stats = store.stats();
        REQUIRE(final_stats.arena.current_live_span_bytes == 0);
        REQUIRE(final_stats.arena.current_payload_bytes == 0);
        REQUIRE(final_stats.failed_jobs == 0);
    }

    // 4. C-ABI smoke test
    {
        ActrStoreConfig cfg{};
        cfg.num_workers = 2;
        cfg.arena_chunk_bytes = 4u * 1024u * 1024u;
        cfg.selector = 1;
        cfg.block_shift = 10;
        cfg.adjuster_update_interval = 4;
        cfg.outlier_trigger_ratio = 0.15;
        cfg.sample_stride = 32;
        cfg.slice_bytes = 1024u * 1024u;
        cfg.fallback_on_expansion = 1;
        cfg.nt_store_policy = 1;
        cfg.nt_store_llc_bytes = 64u * 1024u * 1024u;
        cfg.allow_raw_in_arena = 1;

        ActrStoreHandle* h = actr_store_create(&cfg);
        REQUIRE(h != nullptr);
        auto buf = make_bf16(131072, 125, 88);
        ActrEncodeResult er = actr_encode_sync(h, 42, buf.data(), buf.size());
        REQUIRE(er.status == 2);
        REQUIRE(er.slot_id != 0);
        std::vector<uint16_t> out(buf.size(), 0);
        ActrDecodeResult dr = actr_decode_sync(h, er.slot_id, out.data(), out.size(), 1);
        REQUIRE(dr.status == 2);
        REQUIRE(out == buf);
        ActrStoreStats st{};
        actr_get_stats(h, &st);
        REQUIRE(st.arena_current_live_span_bytes == 0);
        REQUIRE(st.encode_jobs == 1);
        REQUIRE(st.decode_jobs == 1);
        REQUIRE(st.nt_store_encode_jobs == 1);
        REQUIRE(st.nt_store_decode_jobs == 1);
        REQUIRE(st.effective_llc_bytes == 64u * 1024u * 1024u);
        REQUIRE(st.nt_store_policy == 1);
        actr_store_destroy(h);
    }

    // 5. SliceScratchPool reuse, 2 MiB slice default, wait_next_encode OOO completion, and cancel_job
    {
        HostStoreConfig dflt;
        REQUIRE(dflt.slice_bytes == size_t{2} * 1024u * 1024u);

        HostStoreConfig ocfg;
        ocfg.num_workers = 4;
        ocfg.slice_bytes = 512u * 1024u;
        ocfg.arena_chunk_bytes = 8u * 1024u * 1024u;
        CompressedHostStore ostore(ocfg);

        constexpr size_t kBigN = 1572864;  // 3 MiB -> 3 slices
        std::vector<std::vector<uint16_t>> vecs;
        for (int i = 0; i < 6; ++i) {
            vecs.push_back(make_bf16(kBigN, static_cast<uint8_t>(124 + (i % 3)), 4000 + i));
        }

        // Submit multiple encodes and reap via wait_next_encode across 2 rounds to exercise scratch reuse.
        for (int round = 0; round < 2; ++round) {
            std::unordered_map<uint64_t, size_t> jid_to_idx;
            for (size_t i = 0; i < vecs.size(); ++i) {
                const uint64_t jid = ostore.submit_encode(
                    9000 + i, vecs[i].data(), vecs[i].size(), static_cast<double>(i));
                jid_to_idx[jid] = i;
            }
            size_t reaped = 0;
            while (reaped < vecs.size()) {
                uint64_t done_jid = 0;
                EncodeJobResult eres;
                if (!ostore.wait_next_encode(&done_jid, &eres, 1.0)) {
                    REQUIRE(false);
                }
                REQUIRE(jid_to_idx.count(done_jid) == 1);
                REQUIRE(eres.status == JobStatus::Completed);
                REQUIRE(eres.slot_id != 0);
                const size_t idx = jid_to_idx[done_jid];
                std::vector<uint16_t> out(kBigN, 0);
                auto dres = ostore.decode_sync(eres.slot_id, out.data(), out.size(), true);
                REQUIRE(dres.status == JobStatus::Completed);
                REQUIRE(out == vecs[idx]);
                ++reaped;
            }
            uint64_t extra_jid = 0;
            EncodeJobResult extra_res;
            REQUIRE(!ostore.wait_next_encode(&extra_jid, &extra_res, 0.0));
        }

        // Fast-path cancel on single-worker store must not leave phantom wait_next_encode items.
        HostStoreConfig scfg;
        scfg.num_workers = 1;
        scfg.slice_bytes = 512u * 1024u;
        CompressedHostStore sstore(scfg);
        std::vector<uint64_t> jids;
        for (int i = 0; i < 10; ++i) {
            jids.push_back(sstore.submit_encode(700 + i, vecs[i % vecs.size()].data(), kBigN, static_cast<double>(i)));
        }
        size_t fast_cancelled = 0;
        for (int i = 9; i >= 0; --i) {
            if (sstore.cancel_job(jids[static_cast<size_t>(i)])) {
                ++fast_cancelled;
            }
        }
        size_t remaining = 10 - fast_cancelled;
        size_t popped_count = 0;
        while (popped_count < remaining) {
            uint64_t done_jid = 0;
            EncodeJobResult eres;
            REQUIRE(sstore.wait_next_encode(&done_jid, &eres, 2.0));
            if (eres.status == JobStatus::Completed && eres.slot_id != 0) {
                REQUIRE(sstore.free_slot(eres.slot_id));
            }
            ++popped_count;
        }
        uint64_t extra_jid = 0;
        EncodeJobResult extra_res;
        REQUIRE(!sstore.wait_next_encode(&extra_jid, &extra_res, 0.01));
    }

    std::cout << "test_runtime: ALL TESTS PASSED\n";
    return 0;
}
