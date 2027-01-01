// src/engine/14b_prod_c_api.cuh — the functions of include/ds41_prod_abi.h
#ifndef DS41_ENGINE_TU
#error "src/engine/14b_prod_c_api.cuh must only be included from src/ds41_engine.cu"
#endif

#include "ds41_reuse_exact_policy.hpp"

extern "C" {

ds41_status_t ds41_engine_cluster_mem_v2(const ds41_engine_t* engine, ds41_cluster_mem_v2_t* out) {
    if (!engine || !out) return DS41_ERR_INVALID_ARG;
    auto& rs = engine->rank_status;
    if (engine->cfg.rank != 0u) return DS41_ERR_INVALID_ARG;
    if (!rs.reports_memory) return DS41_ERR_NOT_FOUND;
    try {
        // Never behind a step: then the requests cannot be read, and every rank counts as busy.
        // Release engine->mu BEFORE waiting for the first monitor round so inference steps never block.
        ds41::rank_status::Demand demand;
        bool faulted = rank_status_fault(engine) != 0u;
        bool busy = false;
        {
            std::unique_lock<std::mutex> lk(const_cast<ds41_engine_t*>(engine)->mu, std::try_to_lock);
            busy = !lk;
            if (lk) {
                faulted = faulted || engine_has_terminal_fault(engine) || !engine->cluster.is_healthy();
                demand = rank_status_demand_locked(engine);
                rs.monitor.set_demand(demand);
            }
        }
        // The first call may come before the first round has ended. No request runs yet.
        const auto round = rs.monitor.latest(std::chrono::milliseconds(200));
        const uint64_t now = ds41::rank_status::clock_ns(CLOCK_MONOTONIC);
        std::lock_guard<std::mutex> plk(rs.published_mu);
        rs.published.fill(rs.monitor.engine_gen(), round, faulted, busy, demand, now, out);
        return DS41_OK;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_runtime_stats(const ds41_engine_t* engine, ds41_runtime_stats_t* out) {
    if (!engine || !out) return DS41_ERR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    auto& rs = engine->rank_status;
    if (std::unique_lock<std::mutex> lk(const_cast<ds41_engine_t*>(engine)->mu, std::try_to_lock); lk) rank_status_count_locked(engine);
    out->engine_gen = rs.monitor.engine_gen();
    out->prefill_rem_tokens = rs.prefill_rem_tokens.load(std::memory_order_relaxed);
    out->active_decode_reqs = rs.decoding.load(std::memory_order_relaxed);
    out->disk_tier_active = engine->nvme_kv ? 1u : 0u; // set at create, freed at destroy
    out->disk_tier_used_bytes = rs.disk_used_bytes.load(std::memory_order_relaxed);
    out->fault_latch = std::max(rs.fault.load(std::memory_order_relaxed), rank_status_fault(engine));
    engine->vision_transport_counters.snapshot(
        &out->vision_roce_dir0_bytes,
        &out->vision_roce_dir1_bytes,
        &out->vision_tcp_bytes);
    return DS41_OK;
}

ds41_status_t ds41_engine_cluster_identity(const ds41_engine_t* engine, ds41_cluster_identity_t* out) {
    if (!engine || !out) return DS41_ERR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    const auto& m = engine->rank_status.monitor;
    out->startup_digest = engine->startup_digest;
    out->deploy_generation = m.deploy().generation;
    out->engine_gen = m.engine_gen();
    out->world_size = engine->cfg.world_size;
    out->rank = engine->cfg.rank;
    std::memcpy(out->startup_nonce_digest, m.digest().data(), sizeof(out->startup_nonce_digest));
    std::memcpy(out->instance_nonce, m.nonce().data(), sizeof(out->instance_nonce));
    std::memcpy(out->deploy_tx_id, m.deploy().tx_id.data(), std::min(m.deploy().tx_id.size(), sizeof(out->deploy_tx_id) - 1u));
    return DS41_OK;
}

ds41_status_t ds41_engine_verify_cluster_release(ds41_engine_t* engine, uint64_t expected_generation,
                                                 const uint8_t expected_nonce_digest[32], uint32_t timeout_ms) {
    if (!engine || !expected_nonce_digest || engine->cfg.rank != 0u) return DS41_ERR_INVALID_ARG;
    auto& m = engine->rank_status.monitor;
    if (rank_status_fault(engine) != 0u || (engine->cfg.world_size > 1u && !m.running())) return DS41_ERR_INTERNAL;
    if (m.deploy().generation != expected_generation ||
        std::memcmp(m.digest().data(), expected_nonce_digest, m.digest().size()) != 0) return DS41_ERR_ADMISSION;
    if (engine->cfg.world_size <= 1u) return DS41_OK;
    try {
        return m.verify(timeout_ms) && rank_status_fault(engine) == 0u ? DS41_OK : DS41_ERR_INTERNAL;
    } catch (...) {
        return DS41_ERR_INTERNAL;
    }
}

ds41_status_t ds41_engine_sched_switches(const ds41_engine_t* engine, ds41_sched_switches_t* out) {
    if (!engine || !out) return DS41_ERR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    const auto& slice = engine->slice.cfg;
    out->version = DS41_SCHED_SWITCHES_VERSION;
    out->struct_size = static_cast<uint32_t>(sizeof(ds41_sched_switches_t));
    out->early_done = engine->end_early_enabled ? 1u : 0u;
    out->late_pause = 0u; // this engine has none
    out->pf_merge_held = engine->slice.held_atomic.load(std::memory_order_relaxed) > 0 ? 1u : 0u;
    out->nested_prefill_enabled = engine->batch_prefill_enabled ? 1u : 0u;
    out->copy_spec = engine->copy_draft_enabled ? 1u : 0u;
    out->slice_enabled = slice.enabled ? 1u : 0u;
    out->reuse_exact = ds41_effective_reuse_exact(
        engine->cfg.reuse_exact,
        /*prefix_reuse_decode_ckpt_enabled=*/false,
        /*ced_replay_128_enabled=*/false);
    out->admit_k = static_cast<int32_t>(engine->spec_k);
    out->admit_ms = slice.enabled ? slice.grace_ms : 0;
    out->pf_yield_new = slice.enabled ? slice.min_rows : 0;
    out->pf_merge = engine->batch_prefill_enabled ? 1 : 0;
    out->prefill_slice_tokens = slice.enabled ? slice.min_rows : engine->max_prefill_chunk;
    out->max_slots = engine->cfg.max_slots;
    out->pf_yield_ms = slice.enabled ? static_cast<double>(slice.gap_ms) : 0.0; // bgate_a, bgate_b: this engine has none
    return DS41_OK;
}

} // extern "C"
