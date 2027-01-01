// src/engine/10d_rank_status.cuh — the engine's side of include/ds41_rank_status.hpp: what the front end asks through
// ds41_prod_abi.h. Reads only: nothing here changes a request, a slot or the order of the work.
#ifndef DS41_ENGINE_TU
#error "src/engine/10d_rank_status.cuh must only be included from src/ds41_engine.cu"
#endif

// Without the engine mutex, any thread. The flags are std::atomic<bool>, set monotonically on fatal paths.
inline uint32_t rank_status_fault(const ds41_engine_t* e) noexcept {
    const bool given_up = e->fatal_faulted.load(std::memory_order_acquire) ||
                          e->terminal_fault.load(std::memory_order_acquire) ||
                          e->kv_vmm_faulted.load(std::memory_order_acquire) || e->cluster.given_up();
    return given_up ? ds41::rank_status::kFaultTransport : 0u;
}

// Every rank, right behind the startup agreement: nonces, deployment and UDP ports.
inline ds41_status_t rank_status_exchange(ds41_engine_t* e) {
    using Start = ds41::rank_status::Monitor::Start;
    constexpr const char* kWhat = "rank status";
    const int rank = static_cast<int>(e->cfg.rank);
    ds41::rank_status::Deploy deploy;
    const char* wrong = ds41::rank_status::Deploy::parse(std::getenv("DS41_DEPLOY_TX_ID"), std::getenv("DS41_DEPLOY_GENERATION"),
                                                         std::getenv("DS41_DEPLOY_RELEASE_SHA"), deploy);
    if (wrong) std::fprintf(stderr, "[ds41_engine] rank=%d FATAL(exit 78): %s\n", rank, wrong);
    // As in the agreement: rank 0 gives up first.
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(kStartupExchangeSec * (rank == 0 ? 1 : 2));
    const auto start = e->rank_status.monitor.exchange(
        e->cfg.rank, e->cfg.world_size, wrong, deploy,
        [&](int peer) { return e->cluster.ctrl_fd(peer); },
        [&](int peer, const void* data, size_t n) { return send_startup(rank, peer, e->cluster.ctrl_fd(peer), data, n, until, kWhat); },
        [&](int peer, void* data, size_t n) { return recv_startup(rank, peer, e->cluster.ctrl_fd(peer), data, n, until, kWhat); });
    if (start == Start::Ok) return DS41_OK;
    if (start == Start::DeployDiffers) {
        std::fprintf(stderr, "[ds41_engine] rank=%d FATAL(exit 78): the ranks do not belong to one deployment\n", rank);
        return DS41_ERR_CONFIG;
    }
    std::fprintf(stderr, "[ds41_engine] rank=%d FATAL: rank status: no exchange with the other ranks\n", rank);
    return DS41_ERR_INTERNAL;
}

// Every rank, at the end of ds41_engine_create. False: a thread is missing that ends a rank which hangs.
inline bool rank_status_start(ds41_engine_t* e) noexcept {
    auto& rs = e->rank_status;
    if (e->cfg.world_size <= 1u || !e->use_tp4_runtime) return true;
    uint64_t silence_ms = 15000u;
    if (const char* s = std::getenv("DS41_PEER_SILENCE_EXIT_MS"); s && *s) (void)ds41::rank_status::Deploy::parse_generation(s, silence_ms);
    rs.monitor.leave_when_silent(std::min<uint64_t>(silence_ms, 86400000u));
    try {
        if (e->kv_vmm_enabled) {
            const auto& vmm = e->tp4_runtime.kv_pool().vmm_state();
            rs.kv_scratch.reserve(static_cast<size_t>(vmm.num_slabs()));
            // Seed with slabs already mapped at boot (already reflected in MemAvailable) so the
            // first ds41_engine_cluster_mem_v2 call does not double-subtract initial VMM slabs.
            rs.kv_mapped_bytes = vmm.physical_mapped_bytes();
            rs.kv_mapped_high = rs.kv_mapped_bytes;
            rs.kv_mapped_round_ns = 0u;
        }
    } catch (...) {
        // kv_bytes() then counts the whole unmapped pool.
    }
    const uint64_t floor = ds41::resolve_min_free_ram_mib(e->cfg.min_free_ram_mib) * ds41::rank_status::kMiB;
    const bool on = rs.monitor.start(floor, [e] { return rank_status_fault(e); }, [] {
        uint64_t mib = 0u;
        return ds41::kv_vmm::read_proc_memavailable_mib_noalloc(mib) ? mib * ds41::rank_status::kMiB : 0u;
    });
    rs.reports_memory = on && e->cfg.world_size == static_cast<uint32_t>(ds41::rank_status::kRanks);
    const bool guarded = on && rs.fault_exit.start(e->cfg.rank, "gave up after a fault", 5000u, [e] { return rank_status_fault(e) != 0u; });
    std::fprintf(stderr, "[ds41_engine] rank=%u peer silence: %s, DS41_PEER_SILENCE_EXIT_MS=%llu\n", e->cfg.rank,
                 on && silence_ms ? "on" : "OFF", static_cast<unsigned long long>(silence_ms));
    if (e->cfg.rank != 0u && on) return guarded;
    const auto& d = rs.monitor.digest();
    std::fprintf(stderr, "[ds41_engine] rank=%u rank status: %s, every %llu ms, floor=%llu MiB, start=%02x%02x%02x%02x generation=%llu\n",
                 e->cfg.rank, on ? "on" : "OFF (no thread)", static_cast<unsigned long long>(ds41::rank_status::kPeriodNs / ds41::rank_status::kNsPerMs),
                 static_cast<unsigned long long>(floor / ds41::rank_status::kMiB), d[0], d[1], d[2], d[3],
                 static_cast<unsigned long long>(rs.monitor.deploy().generation));
    return guarded;
}

// What the admitted requests may still take from the memory of each rank. Pools that are filled at startup do not count:
// weights, runtime buffers, the Engram row cache, the NVMe staging and the async checkpoint stage. No allocation.
inline ds41::rank_status::Demand rank_status_demand_locked(const ds41_engine_t* e) noexcept {
    using ds41::rank_status::add_sat;
    ds41::rank_status::Demand d;
    const auto every_rank = [&](uint64_t n) { d.rank0 = add_sat(d.rank0, n); d.worker = add_sat(d.worker, n); };
    const auto missing = [](uint64_t need, uint64_t have) { return need - std::min(need, have); };

    // KV pages, as the admission counts them.
    const auto* pool = e->kv_vmm_enabled ? &e->tp4_runtime.kv_pool() : nullptr;
    ds41::KvAdmissionBudget kv{};
    reserve_active_kv_budget_locked(e, pool, kv);
    if (pool && pool->vmm_enabled()) {
        every_rank(ds41::rank_status::kv_bytes(pool->vmm_state(), kv.pages, e->rank_status.kv_scratch));
        // Mapped since the monitor round that sampled MemAvailable: hold the deduction across
        // repeated API reads within the same round, and only advance the baseline when a newer
        // monitor round has completed.
        auto& rs = e->rank_status;
        const uint64_t cur_round = rs.monitor.latest_mono_ns();
        const uint64_t mapped = pool->vmm_state().physical_mapped_bytes();
        if (cur_round != 0u && cur_round != rs.kv_mapped_round_ns) {
            if (rs.kv_mapped_round_ns != 0u) {
                rs.kv_mapped_bytes = rs.kv_mapped_high;
            }
            rs.kv_mapped_round_ns = cur_round;
            rs.kv_mapped_high = mapped;
        } else if (mapped > rs.kv_mapped_high) {
            rs.kv_mapped_high = mapped;
        }
        if (mapped < rs.kv_mapped_bytes) rs.kv_mapped_bytes = mapped;
        every_rank(missing(mapped, rs.kv_mapped_bytes));
    }

    // Prefix snapshots in host memory. DS41_PREFIX_CKPT_HOST_MIB bounds those of the parked slots; the slots in use may
    // have theirs on top.
    if (e->prefix_park_enabled) {
        const auto one = ds41::sync_opt::compute_async_ckpt_layout(
            ds41::kNumLayers, ds41::kSwaWindow, ds41::kHeadDim, ds41::kHiddenSize, ds41::kDsparkLayers, ds41::kDsparkLayers);
        const uint64_t pt_extra = e->pre_think_ckpt_enabled ? ds41::pre_think_ckpt::kCarryBytesPerRank : 0u;
        const uint64_t per_slot =
            ds41::ParkedSlotPrefixManager::kMaxStoredCheckpoints * (one.valid ? one.total_bytes : 0u) + pt_extra;
        const uint64_t cap = std::min<uint64_t>(e->slot_checkpoints.size() * per_slot,
                                                add_sat(e->prefix_ckpt_host_budget, e->reqs.size() * per_slot));
        // A snapshot that is still being copied counts as not there yet.
        every_rank(missing(cap, e->tp4_runtime.has_pending_async_checkpoint() ? 0u : ckpt_host_bytes_total(e)));
    }

    uint64_t native_vis_rows = 0u;
    uint64_t spool_vis_rows = 0u;
    for (const auto& item : e->reqs) {
        const ActiveReq& q = item.second;
        const uint64_t end = q.prompt.size() + static_cast<uint64_t>(q.params.max_tokens);
        const uint64_t have = static_cast<size_t>(q.slot_id) < e->slot_history.size()
            ? e->slot_history[static_cast<size_t>(q.slot_id)].size() : 0u;
        d.rank0 = add_sat(d.rank0, missing(end, have) * sizeof(int32_t));
        // Per future token in the draft indices: map node, allocator and buckets.
        constexpr uint64_t kNode = 64u;
        const uint64_t left = static_cast<uint64_t>(std::max(0, static_cast<int>(q.params.max_tokens) - q.generated));
        const uint64_t deferred = q.sam_prompt.armed ? std::min(q.prompt.size(), ds41::first_token::kIndexTailTokens) : 0u;
        d.rank0 = add_sat(d.rank0, (left + deferred) * (sizeof(int32_t) + 3u * kNode));
        d.rank0 = add_sat(d.rank0, q.pld_index ? sizeof(*q.pld_index)
            : left * (2u * kNode + sizeof(int32_t) * (1u + ds41::CopyPredictionDrafter::kMaxOccPerGram)));
        if (q.has_vision && !q.vis_positions.empty() && static_cast<int64_t>(q.vis_positions.back()) >= q.prefill_done) {
            if (q.vis_storage == ds41::vision_tx::VisionStorageKind::kExternalSpool) {
                const uint64_t peak = (q.vis_peak_chunk_rows > 0u)
                    ? static_cast<uint64_t>(q.vis_peak_chunk_rows)
                    : std::min<uint64_t>(q.vis_positions.size(), ds41::vision_tx::kVisionChunkMaxRows);
                spool_vis_rows = std::max<uint64_t>(spool_vis_rows, peak);
            } else {
                native_vis_rows = std::max<uint64_t>(native_vis_rows, q.vis_positions.size());
            }
        }
    }
    d.worker = add_sat(d.worker, kv.tokens * sizeof(int32_t)); // the histories of all slots, without what they have

    // Images: every transfer uses the same chunk buffers, so only the largest chunk still to come.
    // ExternalSpool streams <= kVisionChunkMaxRows (160 MiB) per chunk using preallocated rank-0 and
    // worker slabs (already subtracted from MemAvailable); deduct preallocated slab bytes so a 128-image
    // / 131K-row request is never overcharged at full-request size.
    const uint64_t vision_rows = std::max(native_vis_rows, spool_vis_rows);
    const uint64_t rows_bytes = vision_rows * ds41::vision_roce::kVisionRowBytesBf16;
    const uint64_t pos_bytes = vision_rows * sizeof(uint32_t);
    const uint64_t r0_extra_slab = (spool_vis_rows > 0u)
        ? missing(spool_vis_rows * ds41::vision_roce::kVisionRowBytesBf16, e->rank0_vis_chunk_slab.nbytes)
        : 0u;
    bool tcp_vis_path = false;
    if (e->cluster.is_active() && vision_rows > 0u) {
        const uint32_t plan_rows = static_cast<uint32_t>(std::min<uint64_t>(
            vision_rows, static_cast<uint64_t>(ds41::vision_tx::kVisionChunkMaxRows)));
        const auto vplan_budget = ds41::vision_roce::plan_vision_roce_bcast_rows_state(
            plan_rows, ds41::vision_roce::kVisionRowBytesBf16,
            e->cluster.vision_roce_chunk_cap_bytes(),
            e->cluster.vision_roce_transport_state());
        tcp_vis_path = !vplan_budget.use_roce();
    }
    const uint64_t r0_tcp_wire_extra = (tcp_vis_path && vision_rows > 0u)
        ? missing(add_sat(rows_bytes, pos_bytes + 64u), e->cluster.tx_vis_tcp_buf_capacity())
        : 0u;
    d.rank0 = add_sat(d.rank0,
        add_sat(add_sat(rows_bytes + pos_bytes, add_sat(r0_extra_slab, r0_tcp_wire_extra)),
                e->vision_jobs.pending_row_bytes()));
    const uint64_t prealloc_worker_slab =
        (e->vision_enabled && e->use_tp4_runtime)
            ? (static_cast<uint64_t>(ds41::vision_tx::kVisionChunkMaxRows) * ds41::vision_roce::kVisionRowBytesBf16)
            : 0u;
    const uint64_t worker_slab_growth = missing(rows_bytes, prealloc_worker_slab);
    d.worker = add_sat(d.worker, add_sat(rows_bytes + 2u * pos_bytes, worker_slab_growth));
    return d;
}

// Between two steps: the counts for ds41_engine_runtime_stats.
inline void rank_status_count_locked(const ds41_engine_t* e) noexcept {
    auto& rs = e->rank_status;
    uint64_t rows = 0u;
    uint32_t decoding = 0u;
    for (const auto& item : e->reqs) {
        const ActiveReq& q = item.second;
        if (q.cancelled) continue;
        const int64_t left = static_cast<int64_t>(q.prompt.size()) - q.prefill_done;
        if (left > 0) rows += static_cast<uint64_t>(left); else ++decoding;
    }
    rs.prefill_rem_tokens.store(rows, std::memory_order_relaxed);
    rs.decoding.store(decoding, std::memory_order_relaxed);
    if (engine_has_terminal_fault(e)) rs.fault.store(ds41::rank_status::kFaultTransport, std::memory_order_relaxed);
    if (!e->nvme_kv || !e->nvme_kv->store) return;
    const uint64_t now = ds41::rank_status::clock_ns(CLOCK_MONOTONIC);
    if (now < rs.disk_due_ns) return;
    rs.disk_due_ns = now + 1000u * ds41::rank_status::kNsPerMs; // the writer thread of the tier takes the same mutex
    try {
        const auto& store = *e->nvme_kv->store;
        rs.disk_used_bytes.store(static_cast<uint64_t>(store.total_blocks() - store.free_blocks()) * ds41::nvme_kv::kBlockBytes,
                                 std::memory_order_relaxed);
    } catch (...) {
    }
}
