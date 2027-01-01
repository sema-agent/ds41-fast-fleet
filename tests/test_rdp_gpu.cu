#include "ds41_rdp.hpp"
#include <cassert>
#include <random>

#ifdef DS41_RDP_RUNTIME_TEST
#define MINV_RIG_ONLY
#include "test_prefill_m_invariance_gpu.cu"

namespace {
using Runtime = ds41::runtime::Ds41Tp4Runtime;

uint64_t checked_rows(const Runtime& rt) {
    uint64_t checked = 0, errors = 0;
    rt.rdp_audit_counts(checked, errors);
    CHECK_TRUE(!errors, "unexpected RDP audit record");
    return checked;
}

void test_layer_entry(Runtime& rt, Arena& arena, int valid_layer = 0) {
    const auto before = checked_rows(rt);
    int32_t slot = 0, token = 1, pos = 0;
    auto* h4 = static_cast<__nv_bfloat16*>(
        arena.alloc(ds41::kHcMult * ds41::kHiddenSize * sizeof(__nv_bfloat16)));
    auto* mix = static_cast<float*>(arena.alloc(ds41::kHcMult * sizeof(float)));
    std::string err;
    auto reject = [&](Runtime& runtime, int layer, int rows, const char* reason) {
        err.clear();
        CHECK_TRUE(!runtime.forward_single_layer_device(layer, &slot, &token, &pos, rows, h4, mix, &err),
                   "unexpected layer dispatch");
        CHECK_TRUE(err.find(reason) != std::string::npos, err.c_str());
    };
    Runtime uninitialized;
    reject(uninitialized, 0, 1, "not initialized");
    reject(rt, -1, 1, "layer");
    reject(rt, ds41::kNumLayers, 1, "layer");
    for (int m : {-1, 0, 16385}) reject(rt, valid_layer, m, "batch size");

    CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
    CHECK_CUDA(cudaStreamBeginCapture(rt.stream(), cudaStreamCaptureModeThreadLocal));
    reject(rt, valid_layer, 1, "stream capture");
    cudaStreamCaptureStatus status;
    CHECK_CUDA(cudaStreamIsCapturing(rt.stream(), &status));
    CHECK_TRUE(status == cudaStreamCaptureStatusActive, "caller capture invalidated");
    CHECK_CUDA(cudaMemsetAsync(mix, 0, ds41::kHcMult * sizeof(float), rt.stream()));
    cudaGraph_t graph = nullptr;
    CHECK_CUDA(cudaStreamEndCapture(rt.stream(), &graph));
    size_t nodes = 0;
    CHECK_CUDA(cudaGraphGetNodes(graph, nullptr, &nodes));
    CHECK_TRUE(nodes == 1 && checked_rows(rt) == before, "expected only the caller memset");
    CHECK_CUDA(cudaGraphDestroy(graph));
}

// Supplying the initial streams bypasses the forced short-prompt prefill class.
// With no diagnostic logits requested, L39 computes eight attention rows and
// only the last MoE row. Its FFN hook must set bit 79 on packed row zero only.
void test_terminal_moe(Rig& rig) {
    constexpr int rows = 8;
    constexpr size_t elems = size_t(rows) * ds41::kHcMult * ds41::kHiddenSize;
    auto* init = static_cast<__nv_bfloat16*>(rig.arena.alloc(elems * sizeof(__nv_bfloat16)));
    fill_bf16_k<<<64, 256>>>(init, elems, 101u, .25f);
    CHECK_CUDA(cudaDeviceSynchronize());
    int32_t slots[rows]{}, toks[rows]{}, pos[rows]{};
    for (int i = 0; i < rows; ++i) { toks[i] = token_at(i); pos[i] = i; }
    rig.chunk_start = 0;
    rig.chunk_rows = rows;
    rig.comm.reset_counters();
    std::array<std::thread, 4> workers;
    for (int r = 0; r < 4; ++r) workers[r] = std::thread([&, r] {
        auto& rt = rig.rts[r];
        CHECK_TRUE(rt.kv_pool().reset_slot(0), "terminal slot");
        const auto before = checked_rows(rt);
        ds41::runtime::ForwardOutput out{};
        out.lm_head_last_row_only = true;
        std::string err;
        CHECK_TRUE(rt.forward_tokens(slots, toks, pos, rows, nullptr, &out, init, nullptr, &err, rows),
                   err.c_str());
        // The encoder, decoder and trimmed L39 each start a fresh epoch.
        CHECK_TRUE(checked_rows(rt) == before + 3 * rows, "L39 last_moe_only phase missing");
    });
    for (auto& worker : workers) worker.join();
}

// The four-rank prefill rig synchronizes on the host during reductions. Use a
// device-only replicated contribution for each shard's graph capture/replay test.
__global__ void replicated_sum(float* d, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        d[i] *= 4.f;
}

ds41::runtime::Tp4CommHooks replicated_comm() {
    ds41::runtime::Tp4CommHooks comm{};
    comm.is_graph_capturable = true;
    comm.graph_max_allreduce_elems = size_t(1) << 22;
    comm.allreduce_f32 = [](float* d, size_t n, cudaStream_t stream, uint32_t) {
        replicated_sum<<<32, 256, 0, stream>>>(d, n);
        return cudaGetLastError() == cudaSuccess;
    };
    comm.allreduce_f32_bf16ag = comm.allreduce_f32;
    return comm;
}

// L3 normally reuses L2's selection within a forward, but a standalone call
// must give the same result regardless of the last L2 batch on another slot.
void test_standalone_selection(const ds41::runtime::Ds41ModelWeights& weights,
                               ds41::runtime::ForwardConfig cfg) {
    cfg.start_layer = 2;
    cfg.end_layer = 4;
    Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, replicated_comm(), {}, &err), err.c_str());
    for (int slot : {0, 1}) CHECK_TRUE(rt.kv_pool().reset_slot(slot), "selection slot");
    constexpr size_t elems = ds41::kHcMult * ds41::kHiddenSize;
    Arena arena;
    auto* h4 = static_cast<__nv_bfloat16*>(arena.alloc(elems * sizeof(__nv_bfloat16)));
    const float initial_mix[ds41::kHcMult] = {1.f};
    auto* mix = static_cast<float*>(arena.alloc(sizeof(initial_mix)));
    auto run = [&](int layer, int32_t slot, int32_t pos) {
        const int32_t token = pos + 1;
        fill_bf16_k<<<64, 256, 0, rt.stream()>>>(h4, elems, 101 + 128*slot + pos, .25f);
        CHECK_CUDA(cudaMemcpyAsync(mix, initial_mix, sizeof(initial_mix), cudaMemcpyHostToDevice, rt.stream()));
        CHECK_TRUE(rt.forward_single_layer_device(layer, &slot, &token, &pos, 1, h4, mix, &err), err.c_str());
        CHECK_CUDA(cudaStreamSynchronize(rt.stream()));
    };
    run(2, 0, 0);
    run(2, 0, 1); // Give slot 0 a real compressed entry, so stale selection is observable.
    run(2, 1, 0); // Zero entries selected.
    run(3, 0, 0);
    run(3, 0, 1);
    std::vector<uint16_t> expected(elems), got(elems);
    CHECK_CUDA(cudaMemcpy(expected.data(), h4, elems*2, cudaMemcpyDeviceToHost));
    run(2, 1, 1); // One entry selected for an unrelated slot.
    run(3, 0, 1);
    CHECK_CUDA(cudaMemcpy(got.data(), h4, elems*2, cudaMemcpyDeviceToHost));
    CHECK_TRUE(got == expected, "standalone L3 reused a previous L2 selection");
}

// Exercise a KV source so both sliding-window and compressed writes use real device metadata.
void test_standalone(const ds41::runtime::Ds41ModelWeights& weights, const ds41::rdp::File& file) {
    constexpr int layer = 2, rows = 2;
    constexpr size_t elems = size_t(rows) * ds41::kHcMult * ds41::kHiddenSize;
    constexpr size_t ring_elems = ds41::kSwaWindow * ds41::kHeadDim;
    ds41::runtime::ForwardConfig cfg{};
    cfg.start_layer = layer;
    cfg.end_layer = layer+1;
    cfg.max_slots = 2;
    cfg.max_batch_tokens = 256;
    cfg.kv_pool_tokens = 16384;
    cfg.max_model_len = 4096;
    cfg.run_lm_head = false;
    test_standalone_selection(weights, cfg);
    Runtime rt;
    std::string err;
    CHECK_TRUE(!rt.set_rdp(file, 1, 7, true, &err) && !rt.glp_device_bytes(), "uninitialized set_rdp");
    CHECK_TRUE(rt.init(&weights, cfg, replicated_comm(), {}, &err), err.c_str());
    CHECK_TRUE(rt.set_rdp(file, 1, 7, true, &err), err.c_str());
    auto& kv = rt.kv_pool();
    Arena arena;
    auto* h4 = static_cast<__nv_bfloat16*>(arena.alloc(elems * 2));
    std::vector<float> initial_mix(rows * ds41::kHcMult, 0.f);
    for (int m = 0; m < rows; ++m) initial_mix[m * ds41::kHcMult] = 1.f;
    auto* mix = arena.upload(initial_mix);
    int32_t slots[rows]{}, tokens[rows]{1,2}, pos[rows]{0,1};
    auto forward = [&] {
        return rt.forward_single_layer_device(layer, slots, tokens, pos, rows, h4, mix, &err);
    };
    for (int bad : {-1, cfg.max_slots}) {
        slots[1] = bad;
        CHECK_TRUE(!forward() && err.find("slot_id") != std::string::npos, "accepted invalid slot");
    }
    slots[1] = 0;
    for (int bad : {-1, cfg.max_model_len}) {
        pos[1] = bad;
        CHECK_TRUE(!forward() && err.find("position") != std::string::npos, "accepted invalid position");
    }
    pos[1] = 1;
    auto ring = [&](int slot) {
        std::vector<uint16_t> result(rows * ds41::kHeadDim);
        const auto* src = kv.d_win_ring() + (slot * kv.num_layers() + layer) * ring_elems;
        CHECK_CUDA(cudaMemcpy(result.data(), src, result.size()*2, cudaMemcpyDeviceToHost));
        return result;
    };
    auto compressed = [&](int slot) {
        // L2 is source zero. Two rows create one packed 288-byte entry.
        CHECK_TRUE(kv.slot_comp_len(slot, 0) == 1, "unexpected compressed KV length");
        int32_t page = -1;
        const auto* table = kv.d_page_tables() + slot * ds41::kNumKvSources * kv.max_pages_per_slot();
        CHECK_CUDA(cudaMemcpy(&page, table, sizeof(page), cudaMemcpyDeviceToHost));
        CHECK_TRUE(page >= 0, "missing compressed KV page");
        std::array<uint8_t, 288> result;
        CHECK_CUDA(cudaMemcpy(result.data(), kv.d_comp_kv_fp4_pool() + size_t(page)*64*result.size(),
                              result.size(), cudaMemcpyDeviceToHost));
        return result;
    };
    auto prepare = [&](int slot, int seed) {
        slots[0] = slots[1] = slot;
        fill_bf16_k<<<64, 256, 0, rt.stream()>>>(h4, elems, seed, .25f);
        CHECK_CUDA(cudaMemcpyAsync(mix, initial_mix.data(), initial_mix.size()*sizeof(float),
                                   cudaMemcpyHostToDevice, rt.stream()));
    };
    // Obtain independent references through forward_tokens' decode metadata slab.
    std::vector<uint16_t> expected[2];
    std::array<uint8_t, 288> packed[2];
    std::vector<__nv_bfloat16> output[2];
    for (int i : {0,1}) {
        CHECK_TRUE(kv.reset_slot(0), "reference slot");
        prepare(0, 101+128*i);
        ds41::runtime::ForwardOutput out{};
        output[i].resize(elems);
        out.h_streams4_bf16_out = output[i].data();
        CHECK_TRUE(rt.forward_tokens(slots, tokens, pos, rows, nullptr, &out, h4, mix, &err), err.c_str());
        expected[i] = ring(0);
        packed[i] = compressed(0);
    }
    CHECK_TRUE(expected[0] != expected[1], "indistinguishable KV references");
    CHECK_TRUE(kv.reset_slot(1), "second slot");

    const auto bytes = rt.glp_device_bytes();
    const auto checked = checked_rows(rt);
    auto retained = [&](uint64_t n) {
        return bytes && rt.glp_device_bytes() == bytes && rt.glp_cache_namespace_id() == 7 &&
               rt.glp_active() && rt.glp_steers_range(layer, layer+1) && checked_rows(rt) == n;
    };
    for (int i = 0; i < 6; ++i) {
        auto bad = file;
        switch (i) {
        case 0: bad.bases.back().q.back() = NAN; break;
        case 1: bad.hooks.back().s = INFINITY; break;
        case 2: bad.hooks.back() = bad.hooks.front(); break;
        case 3: bad.hooks.back().basis = 999; break;
        case 4: bad.parts = 4; break;
        case 5: ++bad.n_attn; break;
        }
        CHECK_TRUE(!rt.set_rdp(bad, 1, 8, false, &err) && retained(checked), "replacement lost active hooks");
    }

    bool completed = false;
    ds41::runtime::SlotStateCheckpoint snap;
    CHECK_TRUE(rt.begin_async_checkpoint_slot_state(0, snap, [&] {
        CHECK_TRUE(ring(0) == expected[1], "KV mutated before checkpoint callback");
        completed = true;
    }, &err), err.c_str());
    CHECK_TRUE(rt.has_pending_async_checkpoint() && !completed, "checkpoint did not start asynchronously");
    test_layer_entry(rt, arena, layer);
    CHECK_TRUE(rt.has_pending_async_checkpoint() && !completed, "capture rejection consumed checkpoint");
    for (int slot : {0,1}) {
        prepare(slot, 101+128*slot);
        CHECK_TRUE(forward(), err.c_str());
        CHECK_TRUE(!rt.has_pending_async_checkpoint() && completed && snap.seq_len == rows,
                   "standalone layer did not finish checkpoint");
        CHECK_TRUE(std::equal(expected[1].begin(), expected[1].end(),
                             snap.win_ring_bf16.begin() + layer * ring_elems), "checkpoint saw new KV");
        std::vector<__nv_bfloat16> got(elems);
        CHECK_CUDA(cudaMemcpy(got.data(), h4, elems*2, cudaMemcpyDeviceToHost));
        CHECK_TRUE(!memcmp(got.data(), output[slot].data(), elems*2), "standalone attention output mismatch");
        CHECK_TRUE(ring(0) == expected[0] && ring(slot) == expected[slot], "standalone KV slot corruption");
        CHECK_TRUE(compressed(0) == packed[0] && compressed(slot) == packed[slot], "compressed KV slot corruption");
        CHECK_TRUE(!rt.slot_state_faulted(slot), "healthy standalone slot marked faulted");
    }
    CHECK_TRUE(retained(checked + 2*rows), "audit after invalid replacement");
    for (int trial = 0; trial < 2; ++trial) {
        rt.clear_slot_state_fault(1);
        CHECK_TRUE(!rt.slot_state_faulted(1), "fault not cleared");
        CHECK_CUDA(cudaMemsetAsync(h4, 0xff, elems*2, rt.stream())); // BF16 NaNs
        CHECK_TRUE(forward(), err.c_str());
        CHECK_TRUE(rt.slot_state_faulted(1) && !rt.slot_state_faulted(0), "missing or misdirected fresh KV fault");
    }

    // Quarantine is permanent. Leave this last so the process owns the retained allocations until exit.
    const auto final_checked = checked_rows(rt);
    rt.mark_teardown_quarantined();
    CHECK_TRUE(!forward() && err.find("quarantined") != std::string::npos, "quarantined layer");
    CHECK_TRUE(!rt.set_rdp(file, 1, 9, false, &err) && retained(final_checked), "quarantined set_rdp");
    rt.clear_glp();
    CHECK_TRUE(retained(final_checked), "quarantined clear_glp freed state");
    puts("PASS standalone KV parity, checkpoint, numerical faults, replacement and quarantine");
}

void test_decode_graphs(const ds41::runtime::Ds41ModelWeights& weights, const ds41::rdp::File& file) {
    auto comm = replicated_comm();
    ds41::runtime::ForwardConfig cfg{};
    cfg.max_slots = 2;
    cfg.max_batch_tokens = 256;
    cfg.kv_pool_tokens = 16384;
    cfg.run_lm_head = false;
    Runtime rt;
    std::string err;
    CHECK_TRUE(rt.init(&weights, cfg, comm, {}, &err), err.c_str());
    CHECK_TRUE(rt.set_rdp(file, 1, 2, true, &err), err.c_str());
    for (int slot : {0, 1}) CHECK_TRUE(rt.kv_pool().reset_slot(slot), "decode slot");
    for (int32_t pos = 0; pos < 3; ++pos) {
        for (int32_t slot : {0, 1}) {
            rt.set_step_glp_active(slot == 1);
            const auto prev = rt.decode_graph_stats();
            const auto before = checked_rows(rt);
            const int32_t tok = token_at(pos);
            ds41::runtime::ForwardOutput out{};
            CHECK_TRUE(rt.forward_tokens(&slot, &tok, &pos, 1, nullptr, &out, nullptr, nullptr, &err),
                       err.c_str());
            const auto now = rt.decode_graph_stats();
            CHECK_TRUE(!now.capture_failures && !now.eager_fallbacks, "decode graph fallback");
            CHECK_TRUE(pos ? now.hits > prev.hits : now.captures > prev.captures, "wrong graph class");
            CHECK_TRUE(checked_rows(rt) == before + 1, "decode replay audit missing");
        }
    }
}
} // namespace

// G4 uses the same four-rank TP4 rig and chunk/resume convention as GLP.
int main(int argc, char** argv) {
    setenv("DS41_SYNC_ASYNC_CKPT","1",1);
    setenv("DS41_BATCH_INVARIANT_EXACT","1",1);
    setenv("DS41_PREFILL_PINGPONG_MIN_M","3584",1);
    setenv("DS41_PREFILL_SLICE_TEST","3",1);
    setenv("DS41_PREFILL_PAIRED_32K_W1W3","1",1);
    setenv("DS41_PREFILL_CQSP64_ALL_CHUNKS","1",1);
    setenv("DS41_PREFILL_MHC_SKIP_H4B","1",1);
    setenv("DS41_PREFILL_MHC64","0",1);
    setenv("DS41_L39_PREFILL_TAIL_TRIM","1",1);
    setenv("DS41_CUDA_GRAPH","1",1);
    unsetenv("DS41_PREFILL_PINGPONG");
    unsetenv("MINV_GLP");
    if (const char* path = std::getenv("MINV_TOKENS")) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        assert(in.good());
        g_tokens.resize(size_t(in.tellg())/4);
        in.seekg(0);
        in.read(reinterpret_cast<char*>(g_tokens.data()),g_tokens.size()*4);
    }
    ds41::rdp::File f;
    f.parts = 2;
    f.n_attn = 32;
    std::mt19937 rng(41022);
    ds41::rdp::Basis b{2,std::vector<float>(2*ds41::rdp::kDim)};
    for (auto& x : b.q) x = (int(rng()%2049)-1024)*0x1p-15f;
    f.bases.push_back(b);
    for (uint16_t i = 0; i < 32; ++i) f.hooks.push_back({i,1,0,1.f+i/32.f});
    if (argc == 2 && !strcmp(argv[1], "--layer-only")) {
        Arena arena;
        std::array<ds41::runtime::Ds41ModelWeights, 4> ws;
        build_sharded_tp4_models(arena, ws);
        test_standalone(ws[0], f);
        return 0;
    }
    Rig rig(65536);
    const bool expect_pp = ds41::glp::glp_pingpong_switch_snapshot();
    std::string diag;
    auto same = [](const EndState& a,const EndState& b) {
        assert(a.ring == b.ring && a.comp == b.comp && a.idx_k == b.idx_k && a.tok == b.tok);
        assert(!memcmp(a.score.data(),b.score.data(),sizeof(a.score)));
        for (int r = 0; r < 4; ++r) {
            const auto& x = a.last_logits[r];
            const auto& y = b.last_logits[r];
            assert(x.size() == y.size() && (x.empty() || !memcmp(x.data(),y.data(),x.size()*4)));
        }
    };
    const auto stock = run_turns(rig,{8192},&diag);
    for (auto& rt : rig.rts) {
        CHECK_TRUE(rt.set_rdp(f,1,1,true,&diag), diag.c_str());
        rt.set_step_glp_active(false);
    }
    test_layer_entry(rig.rts[0], rig.arena);
    same(stock,run_turns(rig,{8192},&diag));
    for (auto& rt : rig.rts) rt.set_step_glp_active(true);
    for (int n : {4096,8192,16384,30242}) {
        unsetenv("DS41_PREFILL_PINGPONG");
        const auto pp = run_turns(rig,{n},&diag);
        for (auto& rt : rig.rts)
            CHECK_TRUE((rt.last_prefill_diag().pp_mode != 0) == expect_pp, "DS41_PP_GLP mode mismatch");
        // Stable cross-process receipt over the same fields as same(), excluding scheduler diagnostics.
        std::vector<uint8_t> hashes;
        auto add = [&](const auto& v) {
            const auto digest = ds41::glp::sha256_bytes(reinterpret_cast<const uint8_t*>(v.data()),
                                                         v.size() * sizeof(v[0]));
            hashes.insert(hashes.end(), digest.begin(), digest.end());
        };
        for (int r = 0; r < 4; ++r) {
            add(pp.ring[r]);
            for (const auto& v : pp.comp[r]) add(v);
            for (const auto& v : pp.idx_k[r]) add(v);
            add(pp.last_logits[r]);
        }
        add(pp.score);
        add(pp.tok);
        printf("RDP parity %d %s\n", n, ds41::glp::sha256_to_hex(
            ds41::glp::sha256_bytes(hashes.data(), hashes.size())).c_str());
        fflush(stdout);
        if (n == 8192) assert(pp.ring != stock.ring);
        setenv("DS41_PREFILL_PINGPONG","0",1);
        const auto sb = run_turns(rig,{n},&diag);
        for (auto& rt : rig.rts) assert(rt.last_prefill_diag().pp_mode == 0);
        same(pp,sb);
        unsetenv("DS41_PREFILL_PINGPONG");
        if (n == 30242) {
            same(pp,run_turns(rig,{21536,n},&diag));
            same(pp,run_turns(rig,{21536,-18176,n},&diag));
        }
    }
    // Interior hooks interrupt FFN-to-next fusion in both halves of the model.
    // L39 also exercises the final bitmap word and the terminal row special case.
    f.parts = 6;
    ++f.n_attn;
    f.hooks.push_back({39,1,0,1.f});
    for (int layer : {2,8,19,20,24,32,38,39}) {
        f.hooks.push_back({uint16_t(layer),2,0,1.f});
        ++f.n_ffn;
    }
    for (auto& rt : rig.rts) {
        CHECK_TRUE(checked_rows(rt) > 0, "attention audit missing");
        CHECK_TRUE(rt.set_rdp(f,1,2,true,&diag), diag.c_str());
        CHECK_TRUE(rt.glp_blocks_pingpong_for_range(0,20), "FFN encoder eligible for ping-pong");
        CHECK_TRUE(rt.glp_blocks_pingpong_for_range(20,40), "FFN decoder eligible for ping-pong");
    }
    const auto steered = run_turns(rig,{8192},&diag);
    CHECK_TRUE(steered.ring != stock.ring, "steering did not affect KV");
    for (const auto& rt : rig.rts) {
        const auto& d = rt.last_prefill_diag();
        CHECK_TRUE(!d.pp_mode && d.sp_layers && d.use_skip_h4b, "missing SP band-buffer FFN path");
        CHECK_TRUE(checked_rows(rt) > 0, "attention + FFN audit missing");
    }
    setenv("DS41_PREFILL_MHC_SKIP_H4B","0",1);
    same(steered,run_turns(rig,{8192},&diag));
    for (auto& rt : rig.rts) {
        const auto& d = rt.last_prefill_diag();
        CHECK_TRUE(d.sp_layers && !d.use_skip_h4b, "missing SP direct FFN path");
        rt.set_step_glp_active(false);
        CHECK_TRUE(!rt.glp_blocks_pingpong(), "stock path suppressed");
    }
    setenv("DS41_PREFILL_MHC_SKIP_H4B","1",1);
    same(stock,run_turns(rig,{8192},&diag));
    for (auto& rt : rig.rts) {
        CHECK_TRUE(rt.last_prefill_diag().pp_mode && checked_rows(rt), "stock ping-pong lost");
        rt.set_step_glp_active(true);
    }
    test_terminal_moe(rig);
    const auto sequential = run_turns(rig,{30242},&diag);
    same(sequential,run_turns(rig,{30242},&diag,true));
    for (auto& rt : rig.rts) {
        const auto& paired = rt.paired_32k_diag();
        CHECK_TRUE(!paired.paired_invocations && paired.fallback_invocations == 1 &&
                   !strcmp(paired.last_fallback_reason, "glp_blocks_encoder_pingpong"),
                   paired.last_fallback_reason);
        CHECK_TRUE(checked_rows(rt) > 0, "sequential fallback audit missing");
        rt.destroy();
    }
    for (const auto& weights : rig.ws) test_decode_graphs(weights, f);
    test_standalone(rig.ws[0], f);
    puts("PASS RDP runtime invariance, attn+ffn, L39, paired fallback and mixed decode graphs");
}
#else
#include "kernels/ds41_rdp.cu"
using namespace ds41::cuda::rdp;
using ds41::rdp::kDim;

static void ok(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr,"CUDA error %s\n",cudaGetErrorString(e));
        std::abort();
    }
}

int main() {
    cudaStream_t stream;
    ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    float *dq, *df;
    __nv_bfloat16* db;
    uint32_t *epoch, *rec;
    constexpr size_t max_rows = 4096, count = max_rows*kDim;
    ok(cudaMalloc(&dq,4*kDim*4));
    ok(cudaMalloc(&df,count*4));
    ok(cudaMalloc(&db,count*2));
    ok(cudaMalloc(&epoch,4));
    ok(cudaMalloc(&rec,max_rows*16));
    ok(cudaMemsetAsync(rec,0,max_rows*16,stream));
    std::mt19937 rng(41022);
    std::vector<float> q(4*kDim), input(count);
    for (auto& u : q) u = (int(rng()%2049)-1024)*0x1p-15f;
    for (auto& x : input) x = (int(rng()%65537)-32768)*0x1p-14f;
    const uint32_t edge[]{0,0x80000000,1,0x80000001,0x10000,0x80010000,0x3f808000,
                          0x3f818000,0x3fff8000,0xbfff7fff,0x7fffff};
    memcpy(input.data(),edge,sizeof edge);
    std::vector<uint16_t> raw(count),golden;
    for (size_t i = 0; i < count; ++i) raw[i] = ds41::f32_to_bf16_rn_cpu(input[i]);
    ok(cudaMemcpyAsync(dq,q.data(),q.size()*4,cudaMemcpyHostToDevice,stream));
    assert(launch_project_bf16(db,1,{dq,5,1},stream) == cudaErrorInvalidValue);
    ok(launch_project_f32canon(df,0,{dq,1,1},stream));
    uint32_t e = 0;
    for (int k = 1; k <= 4; ++k) {
        const DevHook hook{dq,k,1.375f};
        auto expected = raw;
        for (size_t r = 0; r < max_rows; ++r)
            ds41::rdp::project_row_bf16_ref(expected.data()+r*kDim,q.data(),k,hook.a);
        for (int rows : {1,7,256,4096}) {
            const size_t n = size_t(rows)*kDim;
            std::vector<uint16_t> got(n);
            std::vector<float> out(n);
            std::vector<uint32_t> words(rows*4);
            for (bool audit : {false,true}) {
                ++e;
                const AuditArg attn{rec,epoch,32}, ffn{rec,epoch,79};
                ok(cudaMemcpyAsync(epoch,&e,4,cudaMemcpyHostToDevice,stream));
                ok(cudaMemcpyAsync(db,raw.data(),n*2,cudaMemcpyHostToDevice,stream));
                ok(cudaMemcpyAsync(df,input.data(),n*4,cudaMemcpyHostToDevice,stream));
                ok(launch_project_bf16(db,rows,hook,stream,audit ? &attn : nullptr));
                ok(launch_project_f32canon(df,rows,hook,stream,audit ? &ffn : nullptr));
                ok(cudaMemcpyAsync(got.data(),db,n*2,cudaMemcpyDeviceToHost,stream));
                ok(cudaMemcpyAsync(out.data(),df,n*4,cudaMemcpyDeviceToHost,stream));
                ok(cudaMemcpyAsync(words.data(),rec,rows*16,cudaMemcpyDeviceToHost,stream));
                ok(cudaStreamSynchronize(stream));
                assert(!memcmp(got.data(),expected.data(),n*2));
                for (size_t i = 0; i < n; ++i) {
                    const float x = ds41::bf16_to_f32_cpu(expected[i]);
                    assert(!memcmp(&x,&out[i],4));
                }
                for (int r = 0; r < rows; ++r) {
                    const auto* w = words.data()+4*r;
                    if (audit) assert(w[0] == e && !w[1] && w[2] == 1 && w[3] == 0x8000);
                    else assert(w[0] != e);
                }
                if (!audit && rows == 1) golden.insert(golden.end(),got.begin(),got.end());
            }
        }
    }
    assert(ds41::glp::sha256_to_hex(ds41::glp::sha256_bytes(
        reinterpret_cast<const uint8_t*>(golden.data()),golden.size()*2)) ==
        "dfc81a983300a9d558fd9e822de14cd15a37c0849d0f33dc22059867e095e723");

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    const AuditArg site{rec,epoch,31};
    ok(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ok(launch_project_bf16(db,7,{dq,2,1},stream,&site));
    ok(cudaStreamEndCapture(stream,&graph));
    ok(cudaGraphInstantiate(&exec,graph,0));
    for (int replay = 0; replay < 3; ++replay) {
        ++e;
        ok(cudaMemcpyAsync(epoch,&e,4,cudaMemcpyHostToDevice,stream));
        ok(cudaGraphLaunch(exec,stream));
        uint32_t records[7][4];
        ok(cudaMemcpyAsync(records,rec,sizeof records,cudaMemcpyDeviceToHost,stream));
        ok(cudaStreamSynchronize(stream));
        for (const auto& r : records) assert(r[0] == e && r[1] == 0x80000000u && !r[2] && !r[3]);
    }
    ok(cudaGraphExecDestroy(exec));
    ok(cudaGraphDestroy(graph));
    ok(cudaStreamDestroy(stream));
    ok(cudaFree(rec)); ok(cudaFree(epoch)); ok(cudaFree(db)); ok(cudaFree(df)); ok(cudaFree(dq));
    puts("PASS RDP GPU (64 comparisons, 3 graph replays)");
}
#endif
