// src/engine/10b_nvme_kv.cuh — NVMe tier of the prefix cache (DS41_NVME_KV): spill and restore of
// parked slots. Rank 0 decides and broadcasts CMD_NVME_KV; every rank uses its own file.
#ifndef DS41_ENGINE_TU
#error "src/engine/10b_nvme_kv.cuh must only be included from src/ds41_engine.cu"
#endif
namespace nvk = ds41::nvme_kv;

inline uint64_t nvme_kv_cmd_namespace(const ds41_engine_t* engine, const WireNvmeKvCmd& c) noexcept {
    return (c.reserved & kNvmeKvFlagStockNs) != 0u
        ? ds41::glp::kStockCacheNamespaceId
        : engine->cache_namespace_id;
}

// The stored byte stream of slot positions [0, len): hash chain, optional rank-0 vision metadata
// (NVMe KV v3), tokens, snapshot arrays, KV and index pages. Used in both directions; the snapshot
// and vision metadata vectors already have their final size.
inline bool nvme_kv_segments(ds41_engine_t* engine, int32_t slot, int32_t len, std::vector<uint64_t>& chain,
                             std::vector<uint8_t>* vis_meta_buf,
                             int32_t* tokens, ds41::runtime::SlotStateCheckpoint* snap, nvk::SegmentList* out) {
    auto& pool = engine->tp4_runtime.kv_pool();
    out->add(chain.data(), chain.size() * sizeof(uint64_t), false);
    if (vis_meta_buf && !vis_meta_buf->empty()) {
        out->add(vis_meta_buf->data(), vis_meta_buf->size(), false);
    }
    out->add(tokens, static_cast<size_t>(len) * sizeof(int32_t), false);
    if (snap) {
        out->add(snap->win_ring_bf16.data(), snap->win_ring_bf16.size() * 2u, false);
        out->add(snap->carry_ckv.data(), snap->carry_ckv.size() * 4u, false);
        out->add(snap->carry_cscore.data(), snap->carry_cscore.size() * 4u, false);
        out->add(snap->taps_bf16.data(), snap->taps_bf16.size() * 2u, false);
        out->add(snap->last_hidden_bf16.data(), snap->last_hidden_bf16.size() * 2u, false);
        out->add(snap->dspark_win_kv_bf16.data(), snap->dspark_win_kv_bf16.size() * 2u, false);
    }
    constexpr size_t kv_page = static_cast<size_t>(ds41::kv_layout::kKvPageTokens) * ds41::kKvEntryBytes;
    constexpr size_t idx_page = sizeof(ds41::longctx::PackedIndexPage);
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        const int pages = ds41::kv_layout::kv_pages_for_entries(static_cast<size_t>(len / ds41::kKvCompressRatios[src]));
        const auto& tbl = pool.slot_page_table(slot, src);
        if (pages > static_cast<int>(tbl.size())) return false;
        for (int i = 0; i < pages; ++i) {
            const int32_t pg = tbl[static_cast<size_t>(i)];
            if (pg < 0 || pg >= pool.total_pages()) return false;
            out->add(pool.d_comp_kv_fp4_pool() + static_cast<size_t>(pg) * kv_page, kv_page, true);
        }
        for (int i = 0; i < pages; ++i) {
            out->add(pool.d_idx_k_packed_pool() + tbl[static_cast<size_t>(i)], idx_page, true);
        }
    }
    return true;
}

inline bool nvme_kv_slot_has_images(const ds41_engine_t* engine, int32_t slot) {
    const size_t s = static_cast<size_t>(slot);
    return slot >= 0 && s < engine->slot_images.size() && !engine->slot_images[s].empty();
}

// DS41_NVME_KV_IMAGES is off: what is written, kept and read back follows plain text rules.
inline bool nvme_kv_plain_rules(const ds41_engine_t* engine) noexcept {
    return !engine->nvme_kv->cfg.images;
}

inline bool nvme_kv_allow_decode_ckpt_for_slot(const ds41_engine_t*, int32_t) noexcept {
    return false;
}

inline bool nvme_kv_sha256_file(const std::string& path, nvk::Digest* out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    ds41::kv_l2::Sha256 h;
    std::vector<uint8_t> buf(1u << 20);
    size_t n = 0, total = 0;
    while ((n = std::fread(buf.data(), 1u, buf.size(), f)) > 0u) { h.update(buf.data(), n); total += n; }
    const bool ok = std::ferror(f) == 0 && total > 0u;
    std::fclose(f);
    *out = h.finish();
    return ok;
}

// Everything that can change the stored bytes or their meaning. Strict on purpose: any other
// DS41_* setting than the tier's own (and the launch id) also empties the file.
inline bool nvme_kv_identity(ds41_engine_t* engine, nvk::Digest* out, std::string* err) {
    ds41::kv_l2::Sha256 h;
    auto str = [&](const std::string& s) { h.update_le64(s.size()); h.update(s.data(), s.size()); };
    auto u64 = [&](uint64_t v) { h.update_le64(v); };
    str("ds41 nvme kv identity v1");
    const auto& pool = engine->tp4_runtime.kv_pool();
    for (uint64_t v : {static_cast<uint64_t>(nvk::kFormatVersion), static_cast<uint64_t>(sizeof(nvk::RecordMeta)),
                       static_cast<uint64_t>(nvk::kBlockBytes), static_cast<uint64_t>(ds41::kv_layout::kKvPageTokens),
                       static_cast<uint64_t>(ds41::kKvEntryBytes), static_cast<uint64_t>(sizeof(ds41::longctx::PackedIndexPage)),
                       static_cast<uint64_t>(ds41::kNumKvSources), static_cast<uint64_t>(ds41::kSwaWindow),
                       static_cast<uint64_t>(ds41::kHeadDim), static_cast<uint64_t>(ds41::kHiddenSize),
                       static_cast<uint64_t>(pool.num_layers()), static_cast<uint64_t>(pool.packed_only() ? 1 : 0),
                       static_cast<uint64_t>(engine->cfg.rank), static_cast<uint64_t>(engine->cfg.world_size),
                       static_cast<uint64_t>(engine->max_prefill_chunk), static_cast<uint64_t>(engine->vision_enabled ? 1 : 0),
                       engine->startup_digest, engine->cache_namespace_id,
                       engine->tp4_runtime.dspark_override_digest_u64()}) u64(v);
    for (int r : ds41::kKvCompressRatios) u64(static_cast<uint64_t>(r));
    const auto th = engine->tp4_runtime.prefix_resume_dispatch_thresholds();
    u64(static_cast<uint64_t>(th.sp_min_m));
    u64(static_cast<uint64_t>(th.pp_min_m));
    if (engine->glp_file.enabled) h.update(engine->glp_file.effective_digest.data(), engine->glp_file.effective_digest.size());

    Dl_info di{};
    nvk::Digest lib{};
    if (::dladdr(reinterpret_cast<const void*>(&ds41_engine_create), &di) == 0 || !di.dli_fname ||
        !nvme_kv_sha256_file(di.dli_fname, &lib)) { *err = "cannot hash the engine library"; return false; }
    h.update(lib.data(), lib.size());
    const auto& hdr = engine->vmm_loader.header();
    h.update(hdr.checkpoint_sha256, sizeof(hdr.checkpoint_sha256));
    u64(engine->vmm_loader.num_tensors());
    u64(engine->vmm_loader.payload_bytes() + engine->draft_experts.absorbed_bytes());
    struct stat st{};
    if (!engine->cfg.pack_path || ::stat(engine->cfg.pack_path, &st) != 0) { *err = "cannot stat the pack"; return false; }
    u64(static_cast<uint64_t>(st.st_size));
    u64(static_cast<uint64_t>(st.st_mtim.tv_sec));
    u64(static_cast<uint64_t>(st.st_mtim.tv_nsec));
    std::vector<std::string> env;
    for (char** e = ::environ; e && *e; ++e) {
        const std::string s(*e);
        if (nvk::env_in_identity(s, engine->kv_vmm_enabled, engine->cfg.world_size)) env.push_back(s);
    }
    std::sort(env.begin(), env.end());
    for (const auto& s : env) str(s);
    *out = h.finish();
    return true;
}

// End of ds41_engine_create, on every rank when DS41_NVME_KV=1 (the setting is part of the startup
// agreement). Never fails the boot for a local problem: one vote turns the tier off on all ranks.
// Returns false only if the vote transport failed.
inline bool nvme_kv_open(ds41_engine_t* engine) {
    std::unique_ptr<NvmeKvState> tier;
    std::string err, fresh;
    char err_buf[256]{};
    const bool ok = [&]() noexcept { try {
        tier = std::make_unique<NvmeKvState>();
        tier->cfg = nvk::TierConfig::from_env();
        if (!engine->prefix_park_enabled) { err = "needs DS41_PREFIX_PARK=1"; return false; }
        if (!engine->tp4_runtime.kv_pool().packed_only()) { err = "needs DS41_KV_PACKED_ONLY=1"; return false; }
        if (tier->cfg.dir.empty()) { err = "no directory (DS41_NVME_KV_DIR or HOME)"; return false; }
        nvk::Digest id{};
        if (!nvme_kv_identity(engine, &id, &err)) return false;
        auto store = std::make_shared<nvk::Store>();
        nvk::StoreConfig sc;
        sc.dir = tier->cfg.dir;
        sc.rank = engine->cfg.rank;
        sc.file_bytes = tier->cfg.file_bytes;
        sc.min_free_bytes = tier->cfg.min_free_bytes;
        sc.ttl_s = tier->cfg.ttl_s;
        if (!store->open(sc, id, &err, &fresh)) return false;
        void* host = nullptr;
        if (cudaHostAlloc(&host, nvk::Reader::kStagingBytes + nvk::kBlockBytes, cudaHostAllocDefault) != cudaSuccess) {
            err = "no pinned memory";
            return false;
        }
        tier->staging = static_cast<uint8_t*>(host);
        tier->store = store;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaStreamCreate(&tier->spill_stream) != cudaSuccess ||
            cudaStreamCreate(&tier->restore_stream) != cudaSuccess ||
            cudaEventCreateWithFlags(&tier->half_ev[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&tier->half_ev[1], cudaEventDisableTiming) != cudaSuccess) {
            err = "CUDA stream or event creation failed";
            return false;
        }
        if (engine->cfg.rank == 0) {
            // Expired records are gone before anything can look them up. The other ranks learn it
            // from the first retain command, which precedes the first restore.
            if (!store->expire(static_cast<int64_t>(std::time(nullptr))).empty() &&
                !(store->flush_clears() && store->sync())) { err = "write error"; return false; }
            // Token hash chains + optional NVMe v3 vision metadata of the kept records.
            std::vector<uint64_t> uids = store->uids();
            for (uint64_t uid : uids) {
                nvk::Record r;
                const bool good = store->find(uid, &r) && nvk::Reader::read_head(*store, r, tier->staging);
                const size_t n = good ? static_cast<size_t>(r.m.len / nvk::kChainStep) : 0u;
                const size_t chain_bytes = n * 8u;
                const size_t vbytes = good ? static_cast<size_t>(r.m.vision_meta_bytes) : 0u;
                if (!good || chain_bytes > nvk::kQuarterBytes || vbytes > nvk::kQuarterBytes - chain_bytes) {
                    (void)store->drop(uid);
                    continue;
                }
                std::vector<uint64_t> chain(n);
                std::memcpy(chain.data(), tier->staging, chain_bytes);
                ds41::vision_submit::NvmeVisionMeta vm{};
                std::array<uint8_t, 32> expected_sha{};
                std::memcpy(expected_sha.data(), r.m.vision_meta_sha256, 32u);
                if (!ds41::vision_submit::deserialize_nvme_vision_meta(
                        vbytes ? (tier->staging + chain_bytes) : nullptr, vbytes, expected_sha, &vm)) {
                    (void)store->drop(uid);
                    continue;
                }
                if (r.m.vision_meta_bytes != 0u && !tier->cfg.images) continue; // not looked at, ages out
                tier->index.put(r.m, std::move(chain), std::move(vm.marks), vm.vision_identity_sha256);
            }
            tier->seen.resize(engine->cfg.max_slots);
        }
        tier->reader.start(store, tier->staging, tier->cfg.read_threads);
        tier->writer.start(store, tier->cfg, tier->staging + nvk::Reader::kStagingBytes,
                           [dev]() {
                               (void)cudaSetDevice(dev);
#ifdef __linux__
                               // Stay off the performance cores (5-9, 15-19) that decode and Engram use.
                               cpu_set_t cs;
                               CPU_ZERO(&cs);
                               for (int c : {0, 1, 2, 3, 4, 10, 11, 12, 13, 14}) CPU_SET(c, &cs);
                               if (std::thread::hardware_concurrency() == 20u) (void)sched_setaffinity(0, sizeof(cs), &cs);
#endif
                           },
                           {},
                           tier->gpu_sync_lost);
        tier->writer.kick(); // erase what an earlier run left unreferenced
        return true;
    } catch (const std::bad_alloc&) {
        // Fixed stack buffer: zero heap allocations and zero dangling pointers after catch exits!
        std::snprintf(err_buf, sizeof(err_buf), "out of memory during nvme_kv startup");
        return false;
    } catch (const std::exception& ex) {
        std::snprintf(err_buf, sizeof(err_buf), "%s", ex.what() ? ex.what() : "nvme_kv startup std::exception");
        return false;
    } catch (...) {
        std::snprintf(err_buf, sizeof(err_buf), "nvme_kv startup exception");
        return false;
    } }();
    bool all = false;
    if (!engine->tp4_runtime.vote_all_ranks(ok, &all)) return false;
    if (!all) {
        const char* why = ok ? "another rank cannot use it"
                             : (!err.empty() ? err.c_str() : (err_buf[0] != '\0' ? err_buf : "startup failed"));
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv OFF: %s\n", engine->cfg.rank, why);
        return true; // tier is destroyed here
    }
    std::fprintf(stderr,
        "[ds41_engine] rank=%u nvme_kv ON file=%s GiB=%.1f o_direct=%d records=%zu%s%s ttl_h=%.1f write=%.0f busy=%.0f MB/s "
        "(conversations are stored on this disk; wipe: scripts/nvme_kv_ctl.py wipe)\n",
        engine->cfg.rank, tier->store->path().c_str(), static_cast<double>(tier->cfg.file_bytes) / 1073741824.0,
        tier->store->direct() ? 1 : 0, tier->store->count(), fresh.empty() ? "" : " emptied: ", fresh.c_str(),
        static_cast<double>(tier->cfg.ttl_s) / 3600.0, tier->cfg.write_mbps, tier->cfg.busy_write_mbps);
    if (engine->cfg.rank == 0 && tier->cfg.images) {
        std::fprintf(stderr, "[ds41_engine] rank=0 DS41_NVME_KV_IMAGES=1 (conversations with images are stored too)\n");
    }
    engine->nvme_kv = std::move(tier);
    return true;
}

// With the tier off: remind the operator of a file left from an earlier run.
inline void nvme_kv_note_leftover(const ds41_engine_t* engine) {
    const auto c = nvk::TierConfig::from_env();
    if (c.dir.empty()) return;
    const std::string p = nvk::Store::file_path(c.dir, engine->cfg.rank);
    if (::access(p.c_str(), F_OK) == 0) {
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv is off but %s still holds stored conversations "
                             "(scripts/nvme_kv_ctl.py wipe)\n", engine->cfg.rank, p.c_str());
    }
}

// TP=2 NVMe Co-Tenancy Gate & Write Pacer (`write_qd = 2`, atomic `expert_demand_active`):
// Credit: Christopher Owen (`_kv_uring.c`).
// Pauses background NVMe KV L2 spill writes during active TP=2 decode or live cold expert demand
// and bounds concurrent KV-L2 writes strictly to `kTp2NvmeKvWriteQd = 2`, resuming cleanly during
// idle and prefill gaps. Strictly no-op on world_size != 2.
inline constexpr uint32_t kTp2NvmeKvWriteQd = 2u;

struct Tp2NvmeKvPacer {
    std::atomic<uint32_t> expert_demand_active{0u};
    std::atomic<uint32_t> active_write_qd{0u};

    void enter_expert_demand() noexcept {
        expert_demand_active.fetch_add(1u, std::memory_order_acq_rel);
    }
    void exit_expert_demand() noexcept {
        uint32_t cur = expert_demand_active.load(std::memory_order_acquire);
        while (cur > 0u && !expert_demand_active.compare_exchange_weak(cur, cur - 1u, std::memory_order_acq_rel)) {}
    }
    bool is_expert_demand_active() const noexcept {
        return expert_demand_active.load(std::memory_order_acquire) != 0u;
    }

    bool try_acquire_write_slot() noexcept {
        if (is_expert_demand_active()) return false;
        uint32_t cur = active_write_qd.load(std::memory_order_acquire);
        while (true) {
            if (is_expert_demand_active() || cur >= kTp2NvmeKvWriteQd) return false;
            if (active_write_qd.compare_exchange_weak(cur, cur + 1u, std::memory_order_acq_rel)) {
                if (is_expert_demand_active()) {
                    release_write_slot();
                    return false;
                }
                return true;
            }
        }
    }

    void release_write_slot() noexcept {
        uint32_t cur = active_write_qd.load(std::memory_order_acquire);
        while (cur > 0u && !active_write_qd.compare_exchange_weak(cur, cur - 1u, std::memory_order_acq_rel)) {}
    }
};

inline Tp2NvmeKvPacer& tp2_nvme_kv_pacer() noexcept {
    static Tp2NvmeKvPacer pacer;
    return pacer;
}

inline bool nvme_kv_should_pause_for_tp2_decode_locked(
    const ds41_engine_t* engine,
    bool in_decode_step = false
) noexcept {
    if (!nvme_offload_active_locked(engine)) return false;
    if (in_decode_step || engine->tp2_decode_active || tp2_nvme_kv_pacer().is_expert_demand_active()) return true;
    if (engine->cfg.rank == 0u) {
        for (const auto& kv : engine->reqs) {
            if (kv.second.prefill_done > 0 && kv.second.prefill_done >= static_cast<int32_t>(kv.second.prompt.size())) {
                return true;
            }
        }
    }
    return false;
}

inline void nvme_kv_sync_offload_decode_pause_locked(
    ds41_engine_t* engine,
    bool in_decode_step
) noexcept {
    if (!engine) return;
    const bool want_pause = nvme_kv_should_pause_for_tp2_decode_locked(engine, in_decode_step);
    if (want_pause == engine->nvme_kv_tp2_decode_paused) return;
    engine->nvme_kv_tp2_decode_paused = want_pause;
    if (engine->nvme_kv) {
        engine->nvme_kv->writer.pause(want_pause);
    }
}

// RAII scope guard toggling TP=2 decode-active + atomic `expert_demand_active` state on BOTH
// the runtime (NVMe arbiter / proxy) and the background NVMe KV L2 writer across a decode step,
// and waking the active-inference-only Engram APST keepalive during active inference steps.
struct Tp2DecodeActiveScopeGuard {
    ds41_engine_t* eng = nullptr;
    bool active = false;
    bool engram_apst_active = false;

    Tp2DecodeActiveScopeGuard(ds41_engine_t* e, bool is_decode) noexcept : eng(e) {
        if (eng && eng->engram_store.any_active()) {
            eng->engram_store.set_inference_active(true);
            engram_apst_active = true;
        }
        if (!is_decode || !nvme_offload_active_locked(eng)) return;
        active = true;
        eng->tp2_decode_active = true;
        tp2_nvme_kv_pacer().enter_expert_demand();
        eng->tp4_runtime.tp2_set_decode_active(true);
        nvme_kv_sync_offload_decode_pause_locked(eng, /*in_decode_step=*/true);
    }

    ~Tp2DecodeActiveScopeGuard() noexcept {
        if (active && eng) {
            eng->tp2_decode_active = false;
            tp2_nvme_kv_pacer().exit_expert_demand();
            eng->tp4_runtime.tp2_set_decode_active(false);
            nvme_kv_sync_offload_decode_pause_locked(eng, /*in_decode_step=*/false);
        }
        if (engram_apst_active && eng) {
            eng->engram_store.set_inference_active(false);
            engram_apst_active = false;
        }
    }

    Tp2DecodeActiveScopeGuard(const Tp2DecodeActiveScopeGuard&) = delete;
    Tp2DecodeActiveScopeGuard& operator=(const Tp2DecodeActiveScopeGuard&) = delete;
};

// ---------------------------------------------------------------------------- spill
// Every rank: queue the copy of a parked slot. Local problems only mean that this rank will vote
// "no" when the record is wanted.
inline void nvme_kv_begin_spill_impl(ds41_engine_t* engine, const WireNvmeKvCmd& c,
                                     nvk::RecordMeta* meta_out, std::vector<uint64_t>* chain_out,
                                     std::shared_ptr<std::vector<uint8_t>> vis_meta_bytes = nullptr) {
    auto& t = engine->nvme_kv;
    const size_t s = static_cast<size_t>(c.slot);
    if (!t || c.slot < 0 || s >= engine->slot_history.size() || c.len <= 0) return;
    // Numerical quarantine: this rank saw NaN/Inf in the slot's KV. A fault word does not survive a
    // restore, so the state must not reach the disk; the missing record then votes "no".
    if (engine->tp4_runtime.slot_state_faulted(c.slot)) return;
    auto& hist = engine->slot_history[s];
    const auto& pool = engine->tp4_runtime.kv_pool();
    if (hist.size() < static_cast<size_t>(c.len) || pool.slot_seq_len(c.slot) < c.len) return;
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        if (pool.slot_comp_len(c.slot, src) < c.len / ds41::kKvCompressRatios[src]) return;
    }
    auto chain = std::make_shared<std::vector<uint64_t>>(nvk::token_chain(hist.data(), static_cast<size_t>(c.len)));
    if (nvk::prefix_hash(*chain, hist.data(), c.len) != c.token_digest) {
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv spill slot=%d: token history differs from rank 0\n",
                     engine->cfg.rank, c.slot);
        return;
    }
    if (engine->cfg.rank == 0 && c.vision_meta_bytes > 0u) {
        if (!vis_meta_bytes || vis_meta_bytes->size() != static_cast<size_t>(c.vision_meta_bytes)) return;
    } else {
        vis_meta_bytes.reset();
    }
    ds41::runtime::SlotStateCheckpoint* snap = nullptr;
    nvk::RecordMeta m{};
    m.uid = c.uid;
    m.token_digest = c.token_digest;
    m.namespace_id = nvme_kv_cmd_namespace(engine, c);
    m.created_unix = c.now_unix;
    m.len = c.len;
    m.ckpt_len = c.ckpt_len;
    m.strict_end = c.strict_end;
    m.strict_chunk = c.strict_chunk;
    m.strict_frozen = c.strict_frozen;
    m.relaxed_end = c.relaxed_end;
    m.reserved = 0u;
    std::memcpy(m.vision_meta_sha256, c.vision_meta_sha256, 32u);
    m.vision_meta_bytes = c.vision_meta_bytes;
    m.prov_seg_count = c.prov_seg_count;
    m.prov_seg_overflow = c.prov_seg_overflow;
    std::memcpy(m.prov_segs_sha256, c.prov_segs_sha256, 32u);
    if (engine->cfg.rank == 0 && s < engine->slot_resume_prov.size()) {
        auto pv_clipped = engine->slot_resume_prov[s];
        pv_clipped.clip_segs(c.len);
        nvk::store_provenance_into_meta(pv_clipped, &m);
    }
    if (c.ckpt_len > 0) {
        if (!flush_pending_async_checkpoint_locked(engine)) return;
        snap = &engine->slot_checkpoints[s][0];
        if (!snap->valid() || snap->resident_in_place || snap->seq_len != c.ckpt_len) return;
        m.ckpt_hash = nvk::prefix_hash(*chain, hist.data(), c.ckpt_len);
        m.snap.num_layers = snap->num_layers;
        m.snap.num_taps = snap->num_taps;
        for (int i = 0; i < 4; ++i) m.snap.comp_len[i] = snap->comp_len[static_cast<size_t>(i)];
        for (int i = 0; i < 3; ++i) m.snap.carry_pos[i] = snap->carry_pos[static_cast<size_t>(i)];
        m.snap.dspark_num_layers = snap->dspark_num_layers;
        m.snap.dspark_win_last_pos = snap->dspark_win_last_pos;
        m.snap.dspark_win_valid_count = snap->dspark_win_valid_count;
    }
    auto segs = std::make_shared<nvk::SegmentList>();
    if (!nvme_kv_segments(engine, c.slot, c.len, *chain, vis_meta_bytes.get(), hist.data(), snap, segs.get())) return;
    m.payload_bytes = segs->bytes();
    // The slot's last writes were queued on the engine stream.
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return;
    std::shared_ptr<void> ev_owner(static_cast<void*>(ev), [](void* p) { cudaEventDestroy(static_cast<cudaEvent_t>(p)); });
    if (cudaEventRecord(ev, engine->tp4_runtime.stream()) != cudaSuccess) return;
    if (t->has_gpu_sync_lost()) return;
    nvk::SpillJob job;
    if (!t->store->reserve(m, &job.rec)) return;
    // Release reserved directory entry & blocks if any setup step BEFORE writer.submit() throws!
    // Once submit() is entered, Writer::submit() owns release-on-throw of job.rec directly.
    struct ReserveGuard {
        std::shared_ptr<nvk::Store> store;
        const nvk::Record* rec = nullptr;
        ~ReserveGuard() noexcept {
            if (store && rec) {
                try { store->release(*rec); } catch (...) {}
            }
        }
        void disarm() noexcept { rec = nullptr; }
    } reserve_guard{t->store, &job.rec};
    job.slot = c.slot;
    for (uint32_t i = 0; i < c.n_supersede && i < kNvmeKvMaxSupersede; ++i) job.supersede.push_back(c.supersede[i]);
    const cudaStream_t st = t->spill_stream;
    const auto* rt = &engine->tp4_runtime;
    const int32_t spill_slot = c.slot;
    auto gpu_sync_lost = t->gpu_sync_lost;
    const bool is_tp2 = nvme_offload_active_locked(engine);
    job.read = [segs, chain, vis_meta_bytes, ev_owner, st, rt, spill_slot, gpu_sync_lost, is_tp2](uint64_t off, size_t n, uint8_t* dst) -> nvk::CopyResult {
        if (gpu_sync_lost && gpu_sync_lost->load(std::memory_order_acquire)) return false;
        // Stage B W2: Enforce write_qd <= 2 and atomic expert_demand_active yield on TP=2!
        struct WriteQdGuard {
            bool active = false;
            ~WriteQdGuard() noexcept { if (active) tp2_nvme_kv_pacer().release_write_slot(); }
        } qd_guard{};
        if (is_tp2) {
            // A decode step is running. The writer asks again: a failed copy would lose the conversation for good.
            if (!tp2_nvme_kv_pacer().try_acquire_write_slot()) return nvk::CopyResult::kBusy;
            qd_guard.active = true;
        }
        bool device = false;
        if (off == 0 && cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(ev_owner.get()), 0) != cudaSuccess) return false;
        const bool ok = segs->for_range(off, n, [&](uint8_t* p, size_t at, size_t bytes, bool dev) {
            if (!dev) { std::memcpy(dst + at, p, bytes); return true; }
            device = true;
            return cudaMemcpyAsync(dst + at, p, bytes, cudaMemcpyDeviceToHost, st) == cudaSuccess;
        });
        // Always wait, also after a failure: no copy may outlive this call.
        // If synchronization fails after queueing GPU D2H copies, publish terminal GPU fence loss
        // so the writer immediately halts staging reuse and pages/VMM slabs/staging are quarantined!
        bool copied = true;
        if (device && cudaStreamSynchronize(st) != cudaSuccess) {
            copied = false;
            if (gpu_sync_lost) gpu_sync_lost->store(true, std::memory_order_release);
        }
        // The engine stream has finished the slot's writes by now, so its fault word is final.
        return copied && ok && !rt->slot_state_faulted(spill_slot);
    };
    if (chain_out) *chain_out = *chain;
    if (meta_out) *meta_out = job.rec.m;
    reserve_guard.disarm();
    t->writer.submit(std::move(job));
}
// Storing is optional work: running out of host memory here must not end the engine step.
inline void nvme_kv_begin_spill_locked(ds41_engine_t* engine, const WireNvmeKvCmd& c,
                                       nvk::RecordMeta* meta_out = nullptr, std::vector<uint64_t>* chain_out = nullptr,
                                       std::shared_ptr<std::vector<uint8_t>> vis_meta_bytes = nullptr) {
    try {
        nvme_kv_begin_spill_impl(engine, c, meta_out, chain_out, std::move(vis_meta_bytes));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv spill slot=%d skipped: %s\n", engine->cfg.rank, c.slot, e.what());
    }
}

inline void nvme_kv_sync_index(NvmeKvState& t) {
    const bool idle = t.writer.pending() == 0u; // read first: then a missing record is final
    for (auto it = t.announced.begin(); it != t.announced.end();) {
        if (t.store->find(it->first, nullptr)) {
            t.index.put(it->second.m, std::move(it->second.chain),
                        std::move(it->second.marks), it->second.vision_identity_sha256);
            it = t.announced.erase(it);
        } else if (idle) {
            it = t.announced.erase(it); // cancelled or failed
        } else {
            ++it;
        }
    }
    t.index.retain(t.store->uids());
}

// Rank 0: start at most one spill of a cold parked donor. `flush` ignores the idle delay.
// Returns false only if the broadcast failed.
inline bool nvme_kv_spill_one_locked(ds41_engine_t* engine, bool flush, bool* began = nullptr) {
    if (began) *began = false;
    auto& t = *engine->nvme_kv;
    if (!flush && nvme_kv_should_pause_for_tp2_decode_locked(engine, /*in_decode_step=*/false)) {
        nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/true);
        return true;
    }
    const auto now = std::chrono::steady_clock::now();
    const auto delay = std::chrono::milliseconds(flush ? 0 : t.cfg.delay_ms);
    nvme_kv_sync_index(t);
    int32_t pick = -1;
    for (int32_t s = 0; s < static_cast<int32_t>(t.seen.size()); ++s) {
        auto& seen = t.seen[static_cast<size_t>(s)];
        const auto* ps = engine->parked_mgr.parked(s);
        if (!ps) { seen = NvmeKvState::Seen{}; continue; }
        if (ps->serial != seen.serial) seen = {ps->serial, ps->lru_tick, now, false};
        else if (ps->lru_tick != seen.lru) { seen.lru = ps->lru_tick; seen.since = now; }
        if (seen.done || now - seen.since < delay) continue;
        if (pick < 0 || seen.since < t.seen[static_cast<size_t>(pick)].since) pick = s;
    }
    if (pick < 0 || t.writer.pending() != 0u) return true;
    if (!flush_pending_async_checkpoint_locked(engine)) return false;

    const auto* ps = engine->parked_mgr.parked(pick);
    if (!ps) { t.seen[static_cast<size_t>(pick)] = NvmeKvState::Seen{}; return true; }
    const auto& prov = engine->slot_resume_prov[static_cast<size_t>(pick)];
    const bool pick_ckpt0_decode_derived = false;
    int32_t ckpt = 0;
    const auto& snap = engine->slot_checkpoints[static_cast<size_t>(pick)][0];
    if (!pick_ckpt0_decode_derived || nvme_kv_allow_decode_ckpt_for_slot(engine, pick)) {
        for (const auto& c : ps->checkpoints) {
            if (c.ckpt_id == 0 && snap.valid() && !snap.resident_in_place && snap.seq_len == c.seq_len) ckpt = c.seq_len;
        }
    }
    const int32_t slot_len = std::min<int32_t>(ps->kv_tokens, engine->tp4_runtime.kv_pool().slot_seq_len(pick));
    const int32_t len = nvk::stored_len(prov, ckpt, slot_len);
    t.seen[static_cast<size_t>(pick)].done = true; // one attempt per parked state
    const uint64_t slot_ns = ps->namespace_id;
    const bool valid_ns = (slot_ns == engine->cache_namespace_id) ||
                          (slot_ns == ds41::glp::kStockCacheNamespaceId);
    if (!valid_ns || ps->salt_id != 0ULL) return true;
    if (nvme_kv_slot_has_images(engine, pick) && !t.cfg.images) return true;
    if (len < t.cfg.min_tokens) return true;
    const bool plain = nvme_kv_plain_rules(engine);

    const auto check_slot_vis_spillable = [&](int32_t slot, int32_t target_len,
                                              ds41::prefix_image::Marks* out_marks,
                                              std::array<uint8_t, 32>* out_vis_id,
                                              std::shared_ptr<std::vector<uint8_t>>* out_buf,
                                              std::array<uint8_t, 32>* out_sha,
                                              uint32_t* out_nbytes) -> bool {
        if (!nvme_kv_slot_has_images(engine, slot)) return true;
        if (!t.cfg.images || !engine->prefix_xmodal_enabled) return false;
        ds41::prefix_image::Marks marks_upto;
        for (const auto& mk : engine->slot_images[static_cast<size_t>(slot)]) {
            if (mk.start < target_len) {
                if (mk.end() > target_len) return false; // partial image span at boundary: skip spill safely
                marks_upto.push_back(mk);
            }
        }
        std::array<uint8_t, 32> vid{};
        std::shared_ptr<std::vector<uint8_t>> buf;
        std::array<uint8_t, 32> sha{};
        uint32_t nbytes = 0u;
        if (!marks_upto.empty()) {
            if (static_cast<size_t>(slot) < engine->slot_vision_identity_valid.size() &&
                engine->slot_vision_identity_valid[static_cast<size_t>(slot)]) {
                vid = engine->slot_vision_identity[static_cast<size_t>(slot)];
            }
            ds41::vision_submit::NvmeVisionMeta vm{};
            vm.vision_identity_sha256 = vid;
            vm.marks = marks_upto;
            buf = std::make_shared<std::vector<uint8_t>>();
            if (!ds41::vision_submit::serialize_nvme_vision_meta(vm, buf.get(), &sha)) {
                return false;
            }
            const size_t chain_bytes = static_cast<size_t>(target_len / nvk::kChainStep) * 8u;
            if (buf->size() > nvk::kQuarterBytes - std::min(chain_bytes, nvk::kQuarterBytes)) {
                return false;
            }
            nbytes = static_cast<uint32_t>(buf->size());
        }
        if (out_marks) *out_marks = std::move(marks_upto);
        if (out_vis_id) *out_vis_id = vid;
        if (out_buf) *out_buf = std::move(buf);
        if (out_sha) *out_sha = sha;
        if (out_nbytes) *out_nbytes = nbytes;
        return true;
    };

    // NVMe KV v3: serialize image marks & verified vision_identity_sha256 for visual slots.
    ds41::prefix_image::Marks slot_marks;
    std::array<uint8_t, 32> slot_vis_id{};
    std::shared_ptr<std::vector<uint8_t>> vis_meta_buf;
    std::array<uint8_t, 32> vis_meta_sha{};
    uint32_t vis_meta_bytes = 0u;
    if (!check_slot_vis_spillable(pick, len, &slot_marks, &slot_vis_id, &vis_meta_buf, &vis_meta_sha, &vis_meta_bytes)) {
        return true;
    }
    // A longer parked turn of the same conversation (with matching images, at least equal spillable
    // checkpoint strength, and valid spillable metadata of its own) will be stored instead; never let
    // a resume-only or unspillable donor suppress a usable checkpoint.
    static const ds41::prefix_image::Marks kEmptyMarksSpill{};
    for (int32_t s = 0; s < static_cast<int32_t>(t.seen.size()); ++s) {
        const auto* o = engine->parked_mgr.parked(s);
        if (s == pick || !o || o->namespace_id != ps->namespace_id || o->salt_id != ps->salt_id ||
            (!t.cfg.images && nvme_kv_slot_has_images(engine, s))) continue;
        const auto& op = engine->slot_resume_prov[static_cast<size_t>(s)];
        const bool o_dec = false;
        int32_t o_ckpt = 0;
        const auto& o_snap = engine->slot_checkpoints[static_cast<size_t>(s)][0];
        if (!o_dec || nvme_kv_allow_decode_ckpt_for_slot(engine, s)) {
            for (const auto& oc : o->checkpoints) {
                if (oc.ckpt_id == 0 && o_snap.valid() && !o_snap.resident_in_place && o_snap.seq_len == oc.seq_len) {
                    o_ckpt = oc.seq_len;
                }
            }
        }
        if (!nvk::stored_instead({ps->kv_tokens, ps->serial, ckpt, pick_ckpt0_decode_derived},
                                 {o->kv_tokens, o->serial, o_ckpt, o_dec}, plain)) continue;
        if (!plain) {
            const int32_t o_slot_len = std::min<int32_t>(o->kv_tokens, engine->tp4_runtime.kv_pool().slot_seq_len(s));
            const int32_t o_len = nvk::stored_len(op, o_ckpt, o_slot_len);
            ds41::prefix_image::Marks o_vis_marks;
            std::array<uint8_t, 32> o_vis_id{};
            if (o_len < std::max(len, t.cfg.min_tokens) ||
                !check_slot_vis_spillable(s, o_len, &o_vis_marks, &o_vis_id, nullptr, nullptr, nullptr)) {
                continue;
            }
            if ((!o_vis_marks.empty() || !slot_marks.empty()) && o_vis_id != slot_vis_id) {
                continue;
            }
        }
        const auto& o_marks = (static_cast<size_t>(s) < engine->slot_images.size())
            ? engine->slot_images[static_cast<size_t>(s)]
            : kEmptyMarksSpill;
        if (op.relaxed_end >= len && static_cast<int32_t>(o->tokens.size()) >= len &&
            std::equal(ps->tokens.begin(), ps->tokens.begin() + len, o->tokens.begin()) &&
            ds41::prefix_image::image_match_cap(o_marks, slot_marks, len) >= len) return true;
    }
    const std::vector<uint64_t> chain = nvk::token_chain(ps->tokens.data(), static_cast<size_t>(len));
    const uint64_t digest = nvk::prefix_hash(chain, ps->tokens.data(), len);
    const std::array<uint8_t, 32>* pick_vis_id =
        (static_cast<size_t>(pick) < engine->slot_vision_identity_valid.size() &&
         engine->slot_vision_identity_valid[static_cast<size_t>(pick)])
            ? &engine->slot_vision_identity[static_cast<size_t>(pick)]
            : nullptr;
    if (plain ? t.index.covers_plain(chain, len, prov.relaxed_end, ckpt, slot_ns)
              : t.index.covers(chain, len, prov.relaxed_end, ckpt, slot_ns, &slot_marks,
                               vis_meta_sha.data(), vis_meta_bytes, pick_vis_id,
                               digest, ckpt > 0 && pick_ckpt0_decode_derived)) {
        return true;
    }

    WireNvmeKvCmd c{};
    c.kind = kNvmeKvSpill;
    c.slot = pick;
    static_assert(sizeof(std::random_device::result_type) == 4u);
    std::random_device rd;
    c.uid = ((static_cast<uint64_t>(rd()) << 32) | rd()) | 1ULL;
    c.token_digest = digest;
    c.now_unix = static_cast<int64_t>(std::time(nullptr));
    c.len = len;
    c.ckpt_len = ckpt;
    c.strict_end = prov.strict_end;
    c.strict_chunk = prov.strict_chunk;
    c.strict_frozen = prov.strict_frozen ? 1 : 0;
    c.relaxed_end = prov.relaxed_end;
    {
        auto pv_clipped = prov;
        pv_clipped.clip_segs(len);
        const uint16_t n_segs = std::min<uint16_t>(
            pv_clipped.seg_count, static_cast<uint16_t>(ds41::prefix_resume::kMaxProvSegs));
        c.prov_seg_count = n_segs;
        c.prov_seg_overflow = pv_clipped.seg_overflow;
        const auto psha = nvk::compute_prov_segs_sha256(pv_clipped.segs.data(), n_segs, pv_clipped.seg_overflow);
        std::memcpy(c.prov_segs_sha256, psha.data(), 32u);
    }
    std::memcpy(c.vision_meta_sha256, vis_meta_sha.data(), 32u);
    c.vision_meta_bytes = vis_meta_bytes;
    if (slot_ns == ds41::glp::kStockCacheNamespaceId &&
        engine->cache_namespace_id != ds41::glp::kStockCacheNamespaceId) {
        c.reserved |= kNvmeKvFlagStockNs;
    }
    for (uint64_t uid : plain
             ? t.index.covered_by_plain(chain, len, prov.relaxed_end, slot_ns, kNvmeKvMaxSupersede)
             : t.index.covered_by(chain, len, prov.relaxed_end, slot_ns, kNvmeKvMaxSupersede,
                                  &slot_marks, vis_meta_sha.data(), vis_meta_bytes, pick_vis_id, digest,
                                  ckpt, false)) {
        c.supersede[c.n_supersede++] = uid;
    }
    if (engine->cluster.is_active() && !engine->cluster.broadcast_nvme_kv(c)) {
        if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "nvme_kv spill broadcast failed");
        abort_cluster_fatal_locked(engine);
        return false;
    }
    nvk::RecordMeta m{};
    std::vector<uint64_t> kept;
    nvme_kv_begin_spill_locked(engine, c, &m, &kept, std::move(vis_meta_buf));
    if (m.uid != 0) t.announced[m.uid] = {m, std::move(kept), std::move(slot_marks), slot_vis_id};
    if (began) *began = true;
    return true;
}

// Rank 0: forget records past the TTL and tell every rank which records stay. Sent when something
// expired, once after the start (before any restore) and hourly, which also removes records that
// only some ranks still hold. Returns false only if the broadcast failed.
inline bool nvme_kv_expire_locked(ds41_engine_t* engine) {
    auto& t = *engine->nvme_kv;
    const int64_t wall = static_cast<int64_t>(std::time(nullptr));
    const auto expired = t.store->expire(wall);
    for (uint64_t uid : expired) t.index.erase(uid);
    const auto now = std::chrono::steady_clock::now();
    if (expired.empty() && now < t.next_retain) return true;
    t.next_retain = now + std::chrono::hours(1);
    t.writer.kick();
    if (!expired.empty()) {
        std::fprintf(stderr, "[ds41_engine] nvme_kv expired %zu record(s), %zu left\n", expired.size(), t.store->count());
    }
    if (!engine->cluster.is_active()) return true;
    const std::vector<WireNvmeKvLive> live = t.store->live(wall);
    WireNvmeKvCmd c{};
    c.kind = kNvmeKvRetain;
    c.slot = -1;
    c.now_unix = wall;
    c.n_supersede = static_cast<uint32_t>(live.size());
    if (!engine->cluster.broadcast_nvme_kv(c, &live)) {
        if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "nvme_kv retain broadcast failed");
        abort_cluster_fatal_locked(engine);
        return false;
    }
    if (engine->kv_vmm_enabled && engine->cfg.rank == 0) {
        // Confirm worker consumption of kNvmeKvRetain and advance ctrl_synced_epoch_ via
        // the existing bounded 0-slab kKvVmmOpProbe barrier so a subsequent request-local
        // OOM during admission stays cleanly recoverable (DS41_ERR_OOM_FLOOR)!
        WireKvVmmCmd probe{};
        probe.op = kKvVmmOpProbe;
        probe.n_slabs = 0u;
        probe.tx_id = engine->alloc_kv_vmm_tx_id();
        probe.flags = 0u;
        probe.floor_mib = ds41::resolve_min_free_ram_mib(engine->cfg.min_free_ram_mib);
        const auto dl = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(ds41::kv_vmm::kDefaultTxTimeoutMs);
        const std::vector<int32_t> empty_slabs;
        if (!engine->cluster.broadcast_kv_vmm_sync(probe, empty_slabs, dl)) {
            latch_kv_vmm_fatal_locked(engine, "nvme_kv retain ack probe broadcast failed");
            abort_cluster_fatal_locked(engine);
            return false;
        }
        if (!kv_vmm_apply_sync_locked(engine, probe, empty_slabs)) {
            return false;
        }
    }
    return true;
}

// Rank 0: a request reused in-memory donor `slot`. Its stored record counts as used too.
inline void nvme_kv_note_hit_locked(ds41_engine_t* engine, int32_t slot, uint64_t req_ns_id) {
    auto& t = *engine->nvme_kv;
    const size_t s = static_cast<size_t>(slot);
    if (slot < 0 || s >= engine->slot_history.size() || t.index.size() == 0u) return;
    if (!flush_pending_async_checkpoint_locked(engine)) return;
    const auto& hist = engine->slot_history[s];
    const auto& ck = engine->slot_checkpoints[s][0];
    const bool decode_derived = false;
    const int32_t len = nvk::stored_len(
        engine->slot_resume_prov[s],
        ((!decode_derived || nvme_kv_allow_decode_ckpt_for_slot(engine, slot)) && ck.valid()) ? ck.seq_len : 0,
        static_cast<int32_t>(hist.size()));
    if (len < t.cfg.min_tokens) return;
    const auto chain = nvk::token_chain(hist.data(), static_cast<size_t>(len));
    const int64_t wall = static_cast<int64_t>(std::time(nullptr));
    const ds41::prefix_image::Marks* sm = (t.cfg.images && s < engine->slot_images.size()) ? &engine->slot_images[s] : nullptr;
    for (uint64_t uid : t.index.same_line(chain, len, req_ns_id, sm)) t.store->touch(uid, wall);
    t.writer.kick();
}

// Every rank, only while it has no work: operator wipe requests.
inline void nvme_kv_maintain_locked(ds41_engine_t* engine) {
    auto& t = *engine->nvme_kv;
    const auto now = std::chrono::steady_clock::now();
    if (now < t.next_maint) return;
    t.next_maint = now + std::chrono::seconds(1);
    const std::string marker = t.cfg.dir + "/rank" + std::to_string(engine->cfg.rank) + ".wipe";
    if (::access(marker.c_str(), F_OK) == 0) {
        t.writer.cancel_slot(-1);
        if (t.writer.halt_sweep(1000) && t.writer.drain(1000, false)) {
            const bool ok = t.store->wipe();
            t.index.clear();
            t.announced.clear();
            for (auto& s : t.seen) s.done = true; // do not store the same parked turns again
            std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv wipe %s\n", engine->cfg.rank, ok ? "done" : "FAILED");
            if (ok) (void)::unlink(marker.c_str());
        }
    }
}

// False: the next nvme_kv_tick_locked would only read the clock.
inline bool nvme_kv_tick_due(const ds41_engine_t* engine, std::chrono::steady_clock::time_point now) noexcept {
    return engine->nvme_kv &&
        (now >= engine->nvme_kv->next_tick || (engine->reqs.empty() && now >= engine->nvme_kv->next_maint));
}

// Rank 0: at most once per 250 ms. Returns false only if a broadcast failed.
inline bool nvme_kv_tick_locked(ds41_engine_t* engine) {
    auto& t = *engine->nvme_kv;
    nvme_kv_sync_offload_decode_pause_locked(engine, /*in_decode_step=*/false);
    if (engine->reqs.empty()) nvme_kv_maintain_locked(engine);
    const auto now = std::chrono::steady_clock::now();
    if (now < t.next_tick) return true;
    t.next_tick = now + std::chrono::milliseconds(250);
    if (!nvme_kv_expire_locked(engine)) return false;
    if (engine->nvme_kv_tp2_decode_paused) return true;
    return nvme_kv_spill_one_locked(engine, /*flush=*/false);
}

// DS41_FIRST_TOKEN_FIRST: true if the step should return its tokens first and leave the due NVMe and KV
// pool ticks to the next step or idle tick. Those can take a TCP round over all ranks or unmap slabs.
inline bool defer_step_maintenance_locked(ds41_engine_t* engine, const std::vector<ds41_step_token_t>& produced) {
    const auto now = std::chrono::steady_clock::now();
    auto& since = engine->maint_deferred_since;
    const bool waiting = since.time_since_epoch().count() != 0;
    ds41::first_token::MaintInput in{};
    in.enabled = engine->first_token_first;
    in.due = nvme_kv_tick_due(engine, now) || kv_vmm_shrink_tick_due(engine, now);
    in.carries_last_token = std::any_of(
        produced.begin(), produced.end(), [](const ds41_step_token_t& t) { return t.is_finished != 0u; });
    in.deferred_ms = waiting ? std::chrono::duration_cast<std::chrono::milliseconds>(now - since).count() : 0;
    const bool defer = ds41::first_token::defer_maintenance(in) && !engine_has_terminal_fault(engine);
    if (!defer) since = {};
    else if (!waiting) since = now;
    return defer;
}

// Clean shutdown. Rank 0 sends the remaining donors before CMD_SHUTDOWN; workers finish theirs.
inline void nvme_kv_close(ds41_engine_t* engine) {
    if (!engine->nvme_kv) return;
    auto& t = *engine->nvme_kv;
    // Release any TP=2 decode pause before draining shutdown spills.
    engine->nvme_kv_tp2_decode_paused = false;
    t.writer.pause(false);
    // Never schedule or drain spills if GPU stream synchronization was lost!
    if (t.has_gpu_sync_lost()) return;
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(t.cfg.flush_ms);
    auto left = [&]() { return std::chrono::duration_cast<std::chrono::milliseconds>(end - std::chrono::steady_clock::now()).count(); };
    bool done = t.writer.drain(std::max<int64_t>(0, left()), true);
    if (t.has_gpu_sync_lost()) return;
    const bool cluster_ok_for_spill = (engine->cfg.world_size <= 1u)
        ? true
        : (engine->cluster.is_active() && engine->cluster.is_healthy());
    if (engine->cfg.rank == 0 && !engine->terminal_fault && engine->reqs.empty() && cluster_ok_for_spill) {
        while (done && !t.has_gpu_sync_lost() && left() > 0) {
            bool began = false;
            if (!nvme_kv_spill_one_locked(engine, /*flush=*/true, &began)) break;
            if (!began) {
                bool more = false;
                for (size_t s = 0; s < t.seen.size(); ++s) {
                    more = more || (engine->parked_mgr.is_parked(static_cast<int32_t>(s)) && !t.seen[s].done);
                }
                if (!more) break;
                continue;
            }
            done = t.writer.drain(std::max<int64_t>(0, left()), true);
        }
    }
    if (done && !t.has_gpu_sync_lost() && t.writer.halt_sweep(500)) { // last-use times; an unfinished erase goes on at the next start
        (void)t.store->flush_clears();
        (void)t.store->flush_usage();
        (void)t.store->sync();
    }
    const auto st = t.writer.stats();
    std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv close: records=%zu spilled=%llu cancelled=%llu failed=%llu complete=%d\n",
                 engine->cfg.rank, t.store->count(), static_cast<unsigned long long>(st.spilled),
                 static_cast<unsigned long long>(st.cancelled), static_cast<unsigned long long>(st.failed), done ? 1 : 0);
}

// ---------------------------------------------------------------------------- restore
// Every rank: read, verify and place record `uid` into the empty slot. Nothing uses the slot
// before all ranks voted yes. On failure the caller resets the slot.
inline bool nvme_kv_apply_restore_locked(
    ds41_engine_t* engine,
    const WireNvmeKvCmd& c,
    bool* stream_sync_failed = nullptr
) {
    if (stream_sync_failed) *stream_sync_failed = false;
    if (!engine->nvme_kv) return false;
    auto& t = *engine->nvme_kv;
    if (t.has_gpu_sync_lost()) {
        // Unresolved prior NVMe DMA fence: refuse to reuse staging or touch destination pages!
        if (stream_sync_failed) *stream_sync_failed = true;
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto& pool = engine->tp4_runtime.kv_pool();
    auto fail = [&](const std::string& why) {
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv restore uid=%016llx slot=%d failed: %s\n", engine->cfg.rank,
                     static_cast<unsigned long long>(c.uid), c.slot, why.c_str());
        return false;
    };
    const size_t s = static_cast<size_t>(c.slot);
    if (c.slot < 0 || s >= engine->slot_history.size()) return fail("bad slot");
    nvk::Record r;
    if (!t.store->find(c.uid, &r)) return fail("not stored on this rank");
    const nvk::RecordMeta& m = r.m;
    if (m.len != c.len || m.ckpt_len != c.ckpt_len || m.token_digest != c.token_digest ||
        m.relaxed_end != c.relaxed_end || m.strict_end != c.strict_end ||
        m.strict_chunk != c.strict_chunk || m.strict_frozen != c.strict_frozen ||
        m.vision_meta_bytes != c.vision_meta_bytes ||
        std::memcmp(m.vision_meta_sha256, c.vision_meta_sha256, 32u) != 0 ||
        !nvk::verify_meta_prov_commitment(
            m, c.prov_segs_sha256, c.prov_seg_count, c.prov_seg_overflow,
            /*verify_local_table=*/(engine->cfg.rank == 0)) ||
        nvk::record_ckpt_decode_derived(m) ||
        nvk::record_ced_replay_128(m) ||
        m.namespace_id != nvme_kv_cmd_namespace(engine, c)) {
        return fail("record does not match rank 0");
    }
    if (pool.slot_seq_len(c.slot) != 0 || pool.has_active_fork()) return fail("slot is not empty");

    std::vector<uint64_t> chain(static_cast<size_t>(m.len / nvk::kChainStep));
    std::vector<uint8_t> vis_meta_buf;
    if (engine->cfg.rank == 0 && m.vision_meta_bytes > 0u) {
        if (m.vision_meta_bytes > nvk::kQuarterBytes) return fail("vision metadata size");
        vis_meta_buf.resize(static_cast<size_t>(m.vision_meta_bytes));
    }
    std::vector<int32_t> tokens(static_cast<size_t>(m.len));
    ds41::runtime::SlotStateCheckpoint snap;
    if (m.ckpt_len > 0) {
        if (m.snap.num_layers != pool.num_layers() || m.snap.num_taps < 0 || m.snap.num_taps > 16 ||
            m.snap.dspark_num_layers < 0 || m.snap.dspark_num_layers > 16) return fail("snapshot geometry");
        const size_t ring = static_cast<size_t>(ds41::kSwaWindow) * ds41::kHeadDim;
        snap.seq_len = m.ckpt_len;
        snap.num_layers = m.snap.num_layers;
        snap.num_taps = m.snap.num_taps;
        for (int i = 0; i < 4; ++i) snap.comp_len[static_cast<size_t>(i)] = m.snap.comp_len[i];
        for (int i = 0; i < 3; ++i) snap.carry_pos[static_cast<size_t>(i)] = m.snap.carry_pos[i];
        snap.win_ring_bf16.resize(static_cast<size_t>(snap.num_layers) * ring);
        snap.carry_ckv.resize(3u * ds41::kHeadDim);
        snap.carry_cscore.resize(3u * ds41::kHeadDim);
        snap.taps_bf16.resize(static_cast<size_t>(snap.num_taps) * ds41::kHiddenSize);
        snap.last_hidden_bf16.resize(static_cast<size_t>(ds41::kHiddenSize));
        snap.dspark_num_layers = m.snap.dspark_num_layers;
        snap.dspark_win_last_pos = m.snap.dspark_win_last_pos;
        snap.dspark_win_valid_count = m.snap.dspark_win_valid_count;
        if (snap.dspark_win_valid_count > 0) snap.dspark_win_kv_bf16.resize(static_cast<size_t>(snap.dspark_num_layers) * ring);
    }
    const cudaStream_t es = engine->tp4_runtime.stream();
    int need_comp[ds41::kNumKvSources];
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        need_comp[src] = m.len / ds41::kKvCompressRatios[src];
    }
    if (!pool.ensure_compressed_capacity_all_sources(c.slot, need_comp, es)) return fail("no KV pages");
    auto mark_sync_failed = [&]() noexcept {
        if (stream_sync_failed) *stream_sync_failed = true;
        if (t.gpu_sync_lost) t.gpu_sync_lost->store(true, std::memory_order_release);
        t.writer.mark_gpu_faulted();
    };
    // Page-table uploads done, and no earlier work still reads the recycled pages.
    if (cudaStreamSynchronize(es) != cudaSuccess) {
        mark_sync_failed();
        return fail("stream sync");
    }
    nvk::SegmentList segs;
    if (!nvme_kv_segments(engine, c.slot, m.len, chain, vis_meta_buf.empty() ? nullptr : &vis_meta_buf,
                          tokens.data(), m.ckpt_len > 0 ? &snap : nullptr, &segs) ||
        segs.bytes() != m.payload_bytes) return fail("payload layout");

    const cudaStream_t rs = t.restore_stream;
    struct InFlight { // also on an exception: no copy may outlive this call
        nvk::Writer& w;
        cudaStream_t s;
        bool* sync_fail = nullptr;
        std::shared_ptr<std::atomic<bool>> gpu_lost;
        const bool* keep_paused = nullptr;
        InFlight(nvk::Writer& writer, cudaStream_t stream, bool* sf,
                 std::shared_ptr<std::atomic<bool>> gl, const bool* kp)
            : w(writer), s(stream), sync_fail(sf), gpu_lost(std::move(gl)), keep_paused(kp) { w.pause(true); }
        ~InFlight() noexcept {
            if (cudaStreamSynchronize(s) != cudaSuccess) {
                if (sync_fail) *sync_fail = true;
                if (gpu_lost) gpu_lost->store(true, std::memory_order_release);
                w.mark_gpu_faulted();
            }
            w.pause(keep_paused != nullptr && *keep_paused);
        }
    } in_flight(t.writer, rs, stream_sync_failed, t.gpu_sync_lost, &engine->nvme_kv_tp2_decode_paused);
    std::string err;
    bool ok = t.reader.read(
        r, t0 + std::chrono::milliseconds(t.cfg.deadline_ms),
        [&](int half, uint64_t off, size_t n, const uint8_t* p) {
            return segs.for_range(off, n, [&](uint8_t* dst, size_t at, size_t bytes, bool dev) {
                if (!dev) { std::memcpy(dst, p + at, bytes); return true; }
                return cudaMemcpyAsync(dst, p + at, bytes, cudaMemcpyHostToDevice, rs) == cudaSuccess;
            }) && cudaEventRecord(t.half_ev[half], rs) == cudaSuccess;
        },
        [&](int half) {
            if (cudaEventSynchronize(t.half_ev[half]) != cudaSuccess) {
                mark_sync_failed();
                return false;
            }
            return true;
        }, &err);
    if (t.reader.dead() && err != "reader is off") {
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv WARNING: a read did not end within DS41_NVME_KV_DEADLINE_MS=%lld: nothing is read from this file until the next start\n",
                     engine->cfg.rank, static_cast<long long>(t.cfg.deadline_ms));
    }
    const bool synced = cudaStreamSynchronize(rs) == cudaSuccess; // also before a rollback frees the pages
    if (!synced) mark_sync_failed();
    if (!ok || !synced) return fail(ok ? "device copy" : err);
    if (nvk::prefix_hash(chain, tokens.data(), m.len) != m.token_digest ||
        nvk::token_chain(tokens.data(), tokens.size()) != chain) return fail("token digest");
    ds41::vision_submit::NvmeVisionMeta restored_vm{};
    if (engine->cfg.rank == 0) {
        std::array<uint8_t, 32> expected_sha{};
        std::memcpy(expected_sha.data(), m.vision_meta_sha256, 32u);
        if (!ds41::vision_submit::deserialize_nvme_vision_meta(
                vis_meta_buf.empty() ? nullptr : vis_meta_buf.data(),
                vis_meta_buf.size(), expected_sha, &restored_vm)) {
            return fail("vision metadata digest");
        }
    }
    const double read_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (t.cfg.verify_device) { // read the pages back and compare with the CRCs taken at spill time
        for (uint32_t b = 0; b < m.n_blocks; ++b) {
            const uint64_t off = static_cast<uint64_t>(b) * nvk::kBlockBytes;
            uint8_t* buf = t.staging;
            std::memset(buf, 0, nvk::kBlockBytes);
            ok = segs.for_range(off, nvk::kBlockBytes, [&](uint8_t* p, size_t at, size_t bytes, bool dev) {
                if (!dev) { std::memcpy(buf + at, p, bytes); return true; }
                return cudaMemcpyAsync(buf + at, p, bytes, cudaMemcpyDeviceToHost, rs) == cudaSuccess;
            });
            const bool verify_synced = (cudaStreamSynchronize(rs) == cudaSuccess);
            if (!verify_synced) mark_sync_failed();
            ok = verify_synced && ok;
            if (!ok || nvk::block_crc(buf) != r.crc[b]) return fail("device readback differs in block " + std::to_string(b));
        }
    }

    pool.csa2_certs().invalidate_slot(c.slot); // the index keys came from the file
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        pool.set_slot_comp_len(c.slot, src, m.len / ds41::kKvCompressRatios[src]);
    }
    pool.set_slot_seq_len(c.slot, m.len);
    engine->slot_history[s] = std::move(tokens);
    if (engine->cfg.rank == 0) {
        if (s < engine->slot_images.size()) {
            engine->slot_images[s] = std::move(restored_vm.marks);
        }
        if (s < engine->slot_vision_identity.size() && s < engine->slot_vision_identity_valid.size()) {
            engine->slot_vision_identity[s] = restored_vm.vision_identity_sha256;
            const bool has_valid_spool_vis_id =
                (s < engine->slot_images.size() && !engine->slot_images[s].empty()) &&
                !ds41::img_spool::detail::is_all_zero_key(restored_vm.vision_identity_sha256);
            engine->slot_vision_identity_valid[s] = has_valid_spool_vis_id ? 1u : 0u;
        }
    }
    trim_idle_ckpt_buffers_locked(engine);
    clear_slot_checkpoints_locked(engine, c.slot);
    if (m.ckpt_len > 0) engine->slot_checkpoints[s][0] = std::move(snap);
    t.store->touch(c.uid, c.now_unix); // restarts the TTL, rank 0 clock
    // Explicit final restore-stream fence BEFORE returning true so InFlight::~InFlight() cannot
    // observe a fresh sync failure after apply_restore has already returned true!
    if (cudaStreamSynchronize(rs) != cudaSuccess) {
        mark_sync_failed();
        return fail("final stream fence");
    }
    std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv restore uid=%016llx slot=%d len=%d ckpt=%d MiB=%u copies=%zu read_ms=%.1f verified=%s\n",
                 engine->cfg.rank, static_cast<unsigned long long>(c.uid), c.slot, m.len, m.ckpt_len, m.n_blocks, segs.count(),
                 read_ms, t.cfg.verify_device ? "file+device" : "file");
    return true;
}

// Same two-vote protocol as a resume. Any "no" resets the slot and forgets the record on every
// rank. Returns false only when fatal on every rank.
inline bool nvme_kv_restore_and_vote_locked(ds41_engine_t* engine, const WireNvmeKvCmd& c, bool* committed) {
    if (committed) *committed = false;
    bool stream_sync_failed = false;
    const auto outcome = ds41::prefix_resume::run_resume_admission(
        [&]() {
            const bool applied = nvme_kv_apply_restore_locked(engine, c, &stream_sync_failed);
            if (stream_sync_failed && engine->nvme_kv && engine->nvme_kv->gpu_sync_lost) {
                // Persist unified GPU fence loss in NvmeKvState so shutdown quarantines the
                // shared pinned staging buffer & restore_stream and halts the writer immediately!
                engine->nvme_kv->gpu_sync_lost->store(true, std::memory_order_release);
                engine->nvme_kv->writer.mark_gpu_faulted();
            }
            // Incorporate final fence result directly into the vote so a failed fence NEVER votes YES!
            return applied && !stream_sync_failed;
        },
        [&](bool mine, bool* all_ok) {
            const bool ok = engine->tp4_runtime.vote_all_ranks(mine, all_ok);
            if (ok && engine->cluster.is_active() && engine->cfg.rank == 0) engine->cluster.note_collective_sync();
            return ok;
        },
        [&]() {
            if (stream_sync_failed) {
                // Restore stream/event completion could not be established (regardless of KV backend):
                // NEVER recycle pages with unresolved GPU/DMA writes! Quarantine runtime and escalate
                // to a terminal distributed fault across all ranks!
                if (engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
                    engine->tp4_runtime.mark_teardown_quarantined();
                }
                return false;
            }
            if (engine->nvme_kv) {
                (void)engine->nvme_kv->store->drop(c.uid);
                engine->nvme_kv->writer.kick();
            }
            return reset_slot_local_fenced_locked(engine, c.slot);
        });
    // One more vote after a failed restore. Rank 0 cannot see the reader of another rank, and each new attempt with a dead
    // one would cost a good record.
    bool readers_ok = true, reader_vote_ok = true;
    if (outcome == ds41::prefix_resume::ResumeAdmission::kRolledBack) { // the same on every rank
        reader_vote_ok = engine->tp4_runtime.vote_all_ranks(engine->nvme_kv && !engine->nvme_kv->reader.dead(), &readers_ok);
    }
    if (reader_vote_ok && !readers_ok && engine->nvme_kv && !engine->nvme_kv->restores_off) {
        engine->nvme_kv->restores_off = true;
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv WARNING: a rank cannot read its stored conversations any more: no restores until the next start\n",
                     engine->cfg.rank);
    }
    if (outcome == ds41::prefix_resume::ResumeAdmission::kFatal || stream_sync_failed || !reader_vote_ok) {
        if (stream_sync_failed && engine->use_tp4_runtime && engine->tp4_runtime.is_initialized()) {
            engine->tp4_runtime.mark_teardown_quarantined();
        }
        if (engine->kv_vmm_enabled || stream_sync_failed) {
            latch_kv_vmm_fatal_locked(engine, stream_sync_failed
                ? "nvme_kv restore stream sync failed"
                : "nvme_kv restore vote/rollback failed");
        }
        std::fprintf(stderr, "[ds41_engine] rank=%u nvme_kv restore FATAL (vote transport, stream fence, or rollback failed)\n", engine->cfg.rank);
        abort_cluster_fatal_locked(engine);
        return false;
    }
    if (committed) *committed = outcome == ds41::prefix_resume::ResumeAdmission::kCommitted;
    return true;
}

// Rank 0, at admission before the parked-slot lookup: if a stored record would leave clearly fewer
// rows to prefill than anything in memory, bring it back as an ordinary parked slot. The lookup
// that follows treats it like any other donor. Returns false only on a fatal error.
inline bool nvme_kv_maybe_restore_locked(ds41_engine_t* engine, const int32_t* prompt, size_t prompt_len,
                                         uint64_t req_ns_id, bool req_glp_active,
                                         uint64_t req_prompt, uint64_t req_max_tok, uint64_t kv_pool_tokens,
                                         const ds41::prefix_image::Marks* prompt_marks = nullptr,
                                         bool may_use_decode_ckpt = true,
                                         const ds41::nvme_kv::VisionIdentityCtx* vis_ctx = nullptr) {
    auto& t = *engine->nvme_kv;
    t.writer.note_activity();
    if (t.reader.dead() || t.restores_off || static_cast<int64_t>(prompt_len) < t.cfg.min_tokens) return true;
    if (!nvme_kv_expire_locked(engine)) return false; // an expired record is never a candidate
    nvme_kv_sync_index(t);
    if (t.index.size() == 0u) return true;
    const int32_t P = static_cast<int32_t>(prompt_len);
    const auto th = prefix_dispatch_thresholds(engine, req_glp_active);
    const int32_t level = engine->batch_invariant_exact ? engine->prefix_resume_level : 0;
    const auto chain = nvk::token_chain(prompt, prompt_len);
    const bool vis_class_matters =
        engine->vision_enabled && engine->tp4_runtime.vision_chunk_changes_dispatch_for_glp(req_glp_active);
    const auto best = t.index.best(
        prompt, P, chain, req_ns_id, level, engine->max_prefill_chunk, th, engine->prefix_micro_cont_enabled,
        prompt_marks, vis_class_matters, /*allow_mixed_reuse=*/false,
        /*allow_decode_ckpt=*/false,
        /*allow_decode_ckpt_images=*/false,
        vis_ctx, /*exact_tail_cont_enabled=*/true);
    if (best.uid == 0u || best.rows + t.cfg.min_save > P) return true;

    static const ds41::prefix_image::Marks kEmptyMarks{};
    const auto& pmarks = prompt_marks ? *prompt_marks : kEmptyMarks;
    const bool plain = nvme_kv_plain_rules(engine);
    // The snapshots are looked at below, and one of a parked slot may still be on its way to the host.
    if (!plain && !flush_pending_async_checkpoint_locked(engine)) return false;
    int32_t mem_rows = P, mem_slot = -1;
    for (const auto& cand : engine->parked_mgr.lcp_candidates_in_namespace(
             prompt, prompt_len, nvk::kChainStep, req_ns_id, 0ULL)) {
        const auto* ps = engine->parked_mgr.parked(cand.slot_id);
        const size_t cs = static_cast<size_t>(cand.slot_id);
        if (plain) {
            std::array<std::pair<int32_t, int32_t>, ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot> have{};
            size_t n_have = 0;
            for (const auto& e : ps->checkpoints) {
                if (e.seq_len <= cand.lcp && n_have < have.size()) have[n_have++] = {e.ckpt_id, e.seq_len};
            }
            const int32_t left = nvk::rows_left(level, P, cand.lcp,
                std::min<int32_t>(cand.kv_tokens, engine->tp4_runtime.kv_pool().slot_seq_len(cand.slot_id)),
                have.data(), n_have, engine->max_prefill_chunk, engine->slot_resume_prov[cs], th,
                engine->prefix_micro_cont_enabled, nullptr, false, false, false, false, true, true);
            if (left < mem_rows) { mem_rows = left; mem_slot = cand.slot_id; }
            continue;
        }
        const auto& dmarks = (cs < engine->slot_images.size()) ? engine->slot_images[cs] : kEmptyMarks;
        const bool any_img = !dmarks.empty() || !pmarks.empty();
        const int32_t cold_chunk = ds41::prefix_resume::long_lane_chunk(engine->max_prefill_chunk);
        const int32_t eff_lcp = any_img
            ? image_reuse_cap_with_vision_identity_locked(
                  engine, cand.slot_id, pmarks, !pmarks.empty(),
                  vis_ctx ? vis_ctx->is_spool_req : false,
                  vis_ctx ? vis_ctx->req_has_vis_id : false,
                  vis_ctx ? vis_ctx->req_vis_id : std::array<uint8_t, 32>{},
                  vis_ctx ? vis_ctx->req_img_vis_id_known : nullptr,
                  cand.lcp, cold_chunk, vis_class_matters).cap
            : cand.lcp;
        if (eff_lcp <= 0) continue;
        std::array<std::pair<int32_t, int32_t>, ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot> ck{};
        const bool allow_dec_ram = false;
        const bool allow_dec_ram_img_base = false;
        const bool donor_dec_derived = false;
        const size_t n = nvk::collect_ram_donor_checkpoints(
            ps->checkpoints, eff_lcp, ds41::ParkedSlotPrefixManager::kMaxCheckpointsPerSlot,
            ck.data(), ck.size(), [&](int32_t ckpt_id, int32_t seq_len) -> bool {
                if (cs >= engine->slot_checkpoints.size() || cs >= engine->slot_history.size()) return false;
                const int32_t store_id = ds41::pre_think_ckpt::storage_ckpt_id(ckpt_id);
                if (store_id < 0 || store_id >= ds41::ParkedSlotPrefixManager::kMaxStoredCheckpoints) return false;
                const auto& snap = engine->slot_checkpoints[cs][static_cast<size_t>(store_id)];
                const bool is_pt = ds41::pre_think_ckpt::is_pre_think_ckpt(ckpt_id);
                if (is_pt) {
                    if (!engine->pre_think_ckpt_enabled || !snap.pre_think_valid_for(seq_len) ||
                        engine->slot_history[cs].size() < static_cast<size_t>(seq_len)) {
                        return false;
                    }
                } else {
                    if (!snap.valid() || snap.seq_len != seq_len ||
                        engine->slot_history[cs].size() < static_cast<size_t>(seq_len)) {
                        return false;
                    }
                }
                const bool can_share =
                    engine->prefix_share_enabled && // prompts with images share too, see compute_share_plan
                    ds41::pre_think_ckpt::share_snapshot_eligible(
                        snap.valid(), snap.resident_in_place, snap.seq_len, ckpt_id, seq_len,
                        engine->pre_think_ckpt_enabled, snap.pre_think_valid_for(seq_len));
                if (!can_share &&
                    engine->tp4_runtime.kv_pool().pages_shared_from(cand.slot_id, seq_len)) {
                    return false;
                }
                return true;
            });
        // Keep resident cold ckpt 1 eligible for the strict gate even when snap0 is invalid;
        // only gate decode-ckpt relaxation on ckpt 1 via ckpt1_tail_clean (parity with 14_c_api.cuh).
        bool ckpt1_tail_clean = true;
        if (allow_dec_ram_img_base) {
            for (size_t ci = 0; ci < n; ++ci) {
                if (ck[ci].first != 1) continue;
                const int32_t seq_len = ck[ci].second;
                if (cs >= engine->slot_checkpoints.size()) {
                    ckpt1_tail_clean = false;
                } else {
                    const auto& snap0 = engine->slot_checkpoints[cs][0];
                    if (!snap0.valid() || snap0.seq_len <= 0 || snap0.seq_len > seq_len) {
                        ckpt1_tail_clean = false;
                    } else if (snap0.seq_len < seq_len &&
                               (ds41::prefix_image::overlaps(dmarks, snap0.seq_len, seq_len) ||
                                ds41::prefix_image::overlaps(pmarks, snap0.seq_len, seq_len))) {
                        ckpt1_tail_clean = false;
                    }
                }
            }
        }
        const int32_t rows = nvk::rows_left(level, P, eff_lcp,
            std::min<int32_t>(cand.kv_tokens, engine->tp4_runtime.kv_pool().slot_seq_len(cand.slot_id)),
            ck.data(), n, engine->max_prefill_chunk, engine->slot_resume_prov[cs], th,
            engine->prefix_micro_cont_enabled, any_img ? &pmarks : nullptr, /*allow_mixed_reuse=*/false,
            allow_dec_ram, donor_dec_derived, allow_dec_ram_img_base, ckpt1_tail_clean, true);
        if (rows < mem_rows) { mem_rows = rows; mem_slot = cand.slot_id; }
    }
    if (!nvk::worth_restore(best.rows, t.cfg.min_save, mem_rows)) return true;
    if (t.cfg.count_l20 && pmarks.empty()) {
        int32_t l20_slot = -1, l20_rows = 0;
        if (plan_l20_resume_locked(engine, prompt, prompt_len, req_ns_id, req_glp_active, 0ULL, mem_rows,
                                   &l20_slot, &l20_rows).found &&
            l20_rows < mem_rows) {
            if (!nvk::worth_restore(best.rows, t.cfg.min_save, l20_rows)) {
                std::fprintf(stderr, "[ds41_engine] nvme_kv stays on disk: rows_left=%d, slot=%d in memory leaves %d (without its layer-20 checkpoints %d) P=%d\n",
                             best.rows, l20_slot, l20_rows, mem_rows, P);
                return true;
            }
            mem_rows = l20_rows;
            mem_slot = l20_slot;
        }
    }

    nvk::Record r;
    if (!t.store->find(best.uid, &r)) return true;
    // Room for the record and for the whole request beside it (the shared prefix is counted twice
    // here, so the normal admission below always fits).
    const auto* pool = &engine->tp4_runtime.kv_pool();
    ds41::KvAdmissionBudget b;
    reserve_active_kv_budget_locked(engine, pool, b);
    b.reserve(pool, -1, req_prompt, req_max_tok, /*track_slot_progress=*/false);
    b.reserve(pool, -1, static_cast<uint64_t>(r.m.len), 0, /*track_slot_progress=*/false);
    if (b.tokens > kv_pool_tokens) return true;
    // Unified logical + VMM + free-slot loop: every slot-pressure eviction ALSO re-verifies
    // b.fits() and VMM mapped capacity so evicting a shared donor can never violate the budget!
    for (;;) {
        if (!b.fits(pool, kv_pool_tokens, engine->parked_mgr.total_parked_kv_tokens())) {
            const int32_t victim = engine->parked_mgr.select_lru_evict_slot(mem_slot);
            if (victim < 0) return true;
            if (!evict_parked_slot_lockstep_locked(engine, victim)) return false;
            continue;
        }
        if (engine->kv_vmm_enabled) {
            bool vmm_fatal = false;
            if (!ensure_kv_vmm_pages_lockstep_locked(
                    engine, b.vmm_pages, ds41::kv_vmm::kForkReservePages, mem_slot, /*allow_evict=*/false, &vmm_fatal)) {
                if (vmm_fatal) return false;
                const int32_t victim = engine->parked_mgr.select_lru_evict_slot(mem_slot);
                if (victim < 0) return true; // skip NVMe restore cleanly above floor
                if (!evict_parked_slot_lockstep_locked(engine, victim)) return false;
                continue; // ALWAYS re-check logical b.fits() after any VMM-driven eviction!
            }
        }
        if (!has_free_slot_locked(engine)) {
            const int32_t victim = select_slot_victim_locked(engine, mem_slot);
            if (victim < 0) return true;
            if (!evict_parked_slot_lockstep_locked(engine, victim)) return false;
            continue; // Re-verify b.fits() and VMM capacity after slot-pressure eviction!
        }
        break;
    }
    const int32_t slot = alloc_slot_locked(engine);
    if (slot < 0) return true;
    // RAII slot ownership guard: prevents orphaning a live restored slot if host OOM throws
    // between restore commit and park_slot() completion!
    struct NvmeRestoreSlotGuard {
        ds41_engine_t* eng = nullptr;
        int32_t s = -1;
        bool committed_on_cluster = false;
        ~NvmeRestoreSlotGuard() noexcept {
            if (!eng || s < 0) return;
            if (committed_on_cluster) {
                bool ok = false;
                try { ok = reset_slot_vmm_ack_or_lockstep_locked(eng, s); } catch (...) { ok = false; }
                if (!ok) {
                    latch_kv_vmm_fatal_locked(eng, "nvme_kv restore slot guard reset failed");
                    if (static_cast<size_t>(s) < eng->slot_in_use.size()) eng->slot_in_use[static_cast<size_t>(s)] = 0u;
                }
            } else if (static_cast<size_t>(s) < eng->slot_in_use.size()) {
                eng->slot_in_use[static_cast<size_t>(s)] = 0u;
            }
        }
        void disarm() noexcept { s = -1; }
    } restore_slot_guard{engine, slot, false};
    WireNvmeKvCmd c{};
    c.kind = kNvmeKvRestore;
    c.slot = slot;
    c.uid = r.m.uid;
    c.token_digest = r.m.token_digest;
    c.len = r.m.len;
    c.ckpt_len = r.m.ckpt_len;
    c.strict_end = r.m.strict_end;
    c.strict_chunk = r.m.strict_chunk;
    c.strict_frozen = r.m.strict_frozen;
    c.relaxed_end = r.m.relaxed_end;
    c.prov_seg_count = r.m.prov_seg_count;
    c.prov_seg_overflow = r.m.prov_seg_overflow;
    std::memcpy(c.prov_segs_sha256, r.m.prov_segs_sha256, 32u);
    std::memcpy(c.vision_meta_sha256, r.m.vision_meta_sha256, 32u);
    c.vision_meta_bytes = r.m.vision_meta_bytes;
    c.now_unix = static_cast<int64_t>(std::time(nullptr));
    if (req_ns_id == ds41::glp::kStockCacheNamespaceId &&
        engine->cache_namespace_id != ds41::glp::kStockCacheNamespaceId) {
        c.reserved |= kNvmeKvFlagStockNs;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (engine->cluster.is_active() && !engine->cluster.broadcast_nvme_kv(c)) {
        if (engine->kv_vmm_enabled) latch_kv_vmm_fatal_locked(engine, "nvme_kv restore broadcast failed");
        abort_cluster_fatal_locked(engine);
        return false;
    }
    bool committed = false;
    if (!nvme_kv_restore_and_vote_locked(engine, c, &committed)) return false;
    if (!committed) {
        restore_slot_guard.disarm(); // every rank already reset the slot & cleared slot_in_use
        ++t.restore_failures;
        t.index.erase(c.uid);
        return true; // every rank reset the slot; use memory or prefill cold
    }
    restore_slot_guard.committed_on_cluster = true;
    engine->slot_resume_prov[static_cast<size_t>(slot)] = nvk::provenance_of(r.m);
    std::vector<ds41::ParkedSlotPrefixManager::CheckpointEntry> ckpts;
    if (r.m.ckpt_len > 0) ckpts.push_back({0, r.m.ckpt_len});
    if (!engine->parked_mgr.park_slot_in_namespace(
            slot, engine->slot_history[static_cast<size_t>(slot)], std::move(ckpts),
            req_ns_id, 0ULL, /*allow_without_checkpoint=*/true)) {
        restore_slot_guard.disarm();
        const bool ok = reset_slot_vmm_ack_or_lockstep_locked(engine, slot);
        if (!ok) latch_kv_vmm_fatal_locked(engine, "nvme_kv park_slot fallback reset failed");
        return ok;
    }
    restore_slot_guard.disarm();
    const auto* ps = engine->parked_mgr.parked(slot);
    t.seen[static_cast<size_t>(slot)] = {ps->serial, ps->lru_tick, std::chrono::steady_clock::now(), true};
    ++t.restores;
    std::fprintf(stderr, "[ds41_engine] nvme_kv hit slot=%d len=%d ckpt=%d rows_left=%d instead_of=%d P=%d total_ms=%.1f\n",
                 slot, r.m.len, r.m.ckpt_len, best.rows, mem_rows, P,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return enforce_parked_limits_locked(engine, slot);
}
