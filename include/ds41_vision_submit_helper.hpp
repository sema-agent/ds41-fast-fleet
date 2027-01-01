#pragma once
// ============================================================================
// include/ds41_vision_submit_helper.hpp — Cross-face helper for Spool submit
//   validation, O(1) sliding-window chunk peak calculation (C01 / C02 / T17 / T20),
//   canonical NVMe KV v3 vision metadata serialization + SHA-256 (C04 / T22),
//   lock-free AsyncCancelTable (for ds41_engine_cancel_async), and
//   pure-C++ Spool chunk streaming assembly + VisionTxFsm.
// ============================================================================

#include "ds41_fast.h"
#include "ds41_host_worker_pool.hpp"
#include "ds41_img_spool.hpp"
#include "ds41_prefix_image.hpp"
#include "ds41_vision_inject.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace ds41::vision_submit {

enum class CancelMarkStatus : uint8_t {
    kOk        = 0u,
    kNotFound  = 1u,
    kTableFull = 2u,
};

// Collision-safe, duplicate-free, wait-free-read async cancel table (never acquires engine->mu).
// Tracks active request IDs so late cancels for finished requests return kNotFound instead of
// poisoning reused IDs or filling the cancel slots during idle periods.
// Checked before SSD spool reads and immediately before CMD_VISION_CHUNK publication so
// `ds41_engine_cancel_async` cancels blocked step reads promptly.
struct AsyncCancelTable {
    static constexpr uint32_t kCancelCap = 256u;
    mutable std::mutex cancel_mu_;
    std::array<uint64_t, kCancelCap> active_ids_{};
    std::array<std::atomic<uint64_t>, kCancelCap> cancel_ids_{};

    AsyncCancelTable() noexcept {
        active_ids_.fill(0ULL);
        for (auto& id : cancel_ids_) id.store(0ULL, std::memory_order_relaxed);
    }

    // Registers an active request on submit (clears any stale cancel entry for req_id).
    bool register_active(uint64_t req_id) noexcept {
        if (req_id == 0ULL) return false;
        std::lock_guard<std::mutex> lk(cancel_mu_);
        for (size_t i = 0u; i < kCancelCap; ++i) {
            if (cancel_ids_[i].load(std::memory_order_relaxed) == req_id) {
                cancel_ids_[i].store(0ULL, std::memory_order_release);
            }
        }
        size_t free_idx = kCancelCap;
        for (size_t i = 0u; i < kCancelCap; ++i) {
            if (active_ids_[i] == req_id) return true;
            if (active_ids_[i] == 0ULL && free_idx == kCancelCap) free_idx = i;
        }
        if (free_idx == kCancelCap) return false;
        active_ids_[free_idx] = req_id;
        return true;
    }

    // Unregisters a request on finish/erase/abort (removes from BOTH active and cancel tables).
    void unregister_active(uint64_t req_id) noexcept {
        if (req_id == 0ULL) return;
        std::lock_guard<std::mutex> lk(cancel_mu_);
        for (size_t i = 0u; i < kCancelCap; ++i) {
            if (active_ids_[i] == req_id) active_ids_[i] = 0ULL;
            if (cancel_ids_[i].load(std::memory_order_relaxed) == req_id) {
                cancel_ids_[i].store(0ULL, std::memory_order_release);
            }
        }
    }

    // Checked public entry point: rejects inactive/finished req_id with kNotFound so late cancels
    // never linger to kill future requests reusing the same ID.
    CancelMarkStatus mark_cancel_async_checked(uint64_t req_id) noexcept {
        if (req_id == 0ULL) return CancelMarkStatus::kNotFound;
        std::lock_guard<std::mutex> lk(cancel_mu_);
        bool is_active = false;
        for (size_t i = 0u; i < kCancelCap; ++i) {
            if (active_ids_[i] == req_id) {
                is_active = true;
                break;
            }
        }
        if (!is_active) return CancelMarkStatus::kNotFound;
        size_t free_idx = kCancelCap;
        for (size_t i = 0u; i < kCancelCap; ++i) {
            const uint64_t cur = cancel_ids_[i].load(std::memory_order_relaxed);
            if (cur == req_id) return CancelMarkStatus::kOk;
            if (cur == 0ULL && free_idx == kCancelCap) free_idx = i;
        }
        if (free_idx == kCancelCap) return CancelMarkStatus::kTableFull;
        cancel_ids_[free_idx].store(req_id, std::memory_order_release);
        return CancelMarkStatus::kOk;
    }

    // Direct mark helper (retained for unit tests exercising the raw wait-free cancel slots).
    bool mark_cancel_async(uint64_t req_id) noexcept {
        if (req_id == 0ULL) return false;
        std::lock_guard<std::mutex> lk(cancel_mu_);
        size_t free_idx = kCancelCap;
        for (size_t i = 0u; i < kCancelCap; ++i) {
            const uint64_t cur = cancel_ids_[i].load(std::memory_order_relaxed);
            if (cur == req_id) return true;
            if (cur == 0ULL && free_idx == kCancelCap) free_idx = i;
        }
        if (free_idx == kCancelCap) return false;
        cancel_ids_[free_idx].store(req_id, std::memory_order_release);
        return true;
    }

    // Wait-free full-table acquire scan: NEVER misses entries after sibling deletion.
    bool is_cancelled_async(uint64_t req_id) const noexcept {
        if (req_id == 0ULL) return false;
        for (size_t i = 0u; i < kCancelCap; ++i) {
            if (cancel_ids_[i].load(std::memory_order_acquire) == req_id) return true;
        }
        return false;
    }

    void clear_cancel_async(uint64_t req_id) noexcept {
        if (req_id == 0ULL) return;
        std::lock_guard<std::mutex> lk(cancel_mu_);
        for (size_t i = 0u; i < kCancelCap; ++i) {
            if (cancel_ids_[i].load(std::memory_order_relaxed) == req_id) {
                cancel_ids_[i].store(0ULL, std::memory_order_release);
            }
        }
    }

    void clear_all() noexcept {
        std::lock_guard<std::mutex> lk(cancel_mu_);
        active_ids_.fill(0ULL);
        for (size_t i = 0u; i < kCancelCap; ++i) {
            cancel_ids_[i].store(0ULL, std::memory_order_release);
        }
    }
};

inline constexpr char     kNvmeVisionMetaMagic[4] = {'N', 'V', 'M', '3'};
inline constexpr uint32_t kNvmeVisionMetaVersion  = 3u;
inline constexpr size_t   kNvmeVisionMetaHdrBytes = 44u; // 4 magic + 4 version + 32 identity + 4 num_marks
inline constexpr size_t   kNvmeVisionMarkBytes    = 48u; // 4 start + 4 len + 4 n_vit_h + 4 n_vit_w + 32 source_id

// Exact sliding-window maximum visual rows inside any window of width <= `window_w` starting at
// or after `prefill_done` (prevents underestimating unaligned checkpoint continuations).
inline uint32_t compute_peak_chunk_rows(
    const std::vector<uint32_t>& vis_positions,
    uint32_t prefill_done,
    uint32_t window_w) noexcept {
    if (vis_positions.empty() || window_w == 0u) return 0u;
    const uint32_t cap = std::min(window_w, ds41::vision_tx::kVisionChunkMaxRows);
    const auto begin = std::lower_bound(vis_positions.begin(), vis_positions.end(), prefill_done);
    if (begin == vis_positions.end()) return 0u;
    uint32_t peak = 0u;
    auto right = begin;
    for (auto left = begin; left != vis_positions.end(); ++left) {
        const uint64_t limit = static_cast<uint64_t>(*left) + static_cast<uint64_t>(cap);
        while (right != vis_positions.end() && static_cast<uint64_t>(*right) < limit) ++right;
        const uint32_t cnt = static_cast<uint32_t>(right - left);
        if (cnt > peak) peak = cnt;
        if (peak >= cap) return cap;
    }
    return peak;
}

// Request-level Native vs ExternalSpool input matrix check (C02 / T20).
inline bool classify_request_vision_storage(
    uint8_t engine_vision_mode,
    const ds41_submit_opts_t* opts,
    const ds41_image_ref_t* images,
    size_t num_images,
    ds41::vision_tx::VisionStorageKind* out_kind) noexcept {
    using ds41::vision_tx::VisionStorageKind;
    if (!out_kind) return false;
    *out_kind = VisionStorageKind::kNone;
    if (engine_vision_mode > DS41_VISION_MODE_EXTERNAL_SPOOL) return false;
    if (opts && opts->vision_mode > DS41_REQ_VISION_SPOOL) return false;
    const bool want_spool = (opts != nullptr) && (opts->vision_mode == DS41_REQ_VISION_SPOOL);
    if (num_images == 0u) {
        if (want_spool) return false;
        return true;
    }
    if (!images || engine_vision_mode == DS41_VISION_MODE_OFF) return false;
    if (want_spool) {
        for (size_t i = 0u; i < num_images; ++i) {
            const auto& im = images[i];
            if (im.patches_f32 || im.features_bf16 || im.features_out) return false;
            if ((im.flags & ~DS41_IMAGE_FLAG_SPOOL) != 0u) return false;
            if ((im.flags & DS41_IMAGE_FLAG_SPOOL) != 0u) {
                if (im.spool_batch_handle == 0ULL || im.spool_file_gen == 0ULL) return false;
            } else {
                if (im.spool_batch_handle != 0ULL || im.spool_file_gen != 0ULL) return false;
            }
        }
        *out_kind = VisionStorageKind::kExternalSpool;
        return true;
    }
    // Native path forbidden in external-spool-only mode (enable_vision == 2).
    if (engine_vision_mode != DS41_VISION_MODE_NATIVE) return false;
    for (size_t i = 0u; i < num_images; ++i) {
        const auto& im = images[i];
        if ((im.flags & ~DS41_IMAGE_FLAG_VERIFY) != 0u) return false;
        if (im.spool_batch_handle != 0ULL || im.spool_file_gen != 0ULL) return false;
    }
    *out_kind = VisionStorageKind::kNativeDevice;
    return true;
}

// NVMe KV v3 vision metadata wire record (stored in rank-0 record payload + hashed into RecordMeta/WireNvmeKvCmd).
struct NvmeVisionMeta {
    std::array<uint8_t, 32> vision_identity_sha256{};
    ds41::prefix_image::Marks marks;
};

// Canonical little-endian serialization + SHA-256 over the full encoded payload (C04 / T22).
// Empty marks serialize to 0 bytes with all-zero SHA-256 (text-only invariance).
inline bool serialize_nvme_vision_meta(const NvmeVisionMeta& meta, std::vector<uint8_t>* out_bytes,
                                       std::array<uint8_t, 32>* out_sha256) {
    if (!out_bytes || !out_sha256) return false;
    out_bytes->clear();
    out_sha256->fill(0u);
    if (meta.marks.empty()) return true;
    if (meta.marks.size() > ds41::vision_tx::kVisionSpoolMaxImagesPerReq) return false;

    int64_t prev_end = 0;
    uint64_t total_rows = 0ULL;
    for (size_t i = 0u; i < meta.marks.size(); ++i) {
        const auto& m = meta.marks[i];
        if (m.start < 0 || m.len <= 0 || m.n_vit_h == 0u || m.n_vit_w == 0u ||
            m.n_vit_h > ds41::vision::kVisionMaxVitDim || m.n_vit_w > ds41::vision::kVisionMaxVitDim ||
            static_cast<uint64_t>(m.n_vit_h) * static_cast<uint64_t>(m.n_vit_w) > ds41::vision::kVisionMaxPatches) {
            return false;
        }
        const uint32_t exp_llm_h = ds41::vision::ceil_div_u32(m.n_vit_h, ds41::vision::kVisionDownsampleRatio);
        const uint32_t exp_llm_w = ds41::vision::ceil_div_u32(m.n_vit_w, ds41::vision::kVisionDownsampleRatio);
        const uint32_t exp_len = ds41::vision::num_image_tokens(exp_llm_h, exp_llm_w);
        if (exp_len > ds41::vision::kVisionMaxTokens || static_cast<uint32_t>(m.len) != exp_len) {
            return false;
        }
        if (i > 0u && static_cast<int64_t>(m.start) < prev_end) return false;
        prev_end = static_cast<int64_t>(m.start) + static_cast<int64_t>(m.len);
        total_rows += static_cast<uint64_t>(m.len);
        if (total_rows > ds41::vision_tx::kVisionSpoolMaxTokensPerReq) return false;
    }

    const size_t total_bytes = kNvmeVisionMetaHdrBytes + meta.marks.size() * kNvmeVisionMarkBytes;
    out_bytes->assign(total_bytes, 0u);
    uint8_t* p = out_bytes->data();
    std::memcpy(p + 0u, kNvmeVisionMetaMagic, 4u);
    ds41::img_spool::detail::put_u32_le(p + 4u, kNvmeVisionMetaVersion);
    std::memcpy(p + 8u, meta.vision_identity_sha256.data(), 32u);
    ds41::img_spool::detail::put_u32_le(p + 40u, static_cast<uint32_t>(meta.marks.size()));

    size_t off = kNvmeVisionMetaHdrBytes;
    for (const auto& m : meta.marks) {
        ds41::img_spool::detail::put_u32_le(p + off + 0u, static_cast<uint32_t>(m.start));
        ds41::img_spool::detail::put_u32_le(p + off + 4u, static_cast<uint32_t>(m.len));
        ds41::img_spool::detail::put_u32_le(p + off + 8u, m.n_vit_h);
        ds41::img_spool::detail::put_u32_le(p + off + 12u, m.n_vit_w);
        std::memcpy(p + off + 16u, m.id.data(), 32u);
        off += kNvmeVisionMarkBytes;
    }

    *out_sha256 = ds41::img_spool::detail::sha256_bytes(out_bytes->data(), out_bytes->size());
    return true;
}

// Fail-closed deserialization: verifies exact SHA-256, magic, version, length, bounds, and monotonicity.
inline bool deserialize_nvme_vision_meta(const uint8_t* data, size_t nbytes,
                                         const std::array<uint8_t, 32>& expected_sha256,
                                         NvmeVisionMeta* out_meta) {
    if (!out_meta) return false;
    *out_meta = NvmeVisionMeta{};
    if (nbytes == 0u) {
        for (uint8_t b : expected_sha256) if (b != 0u) return false;
        return true;
    }
    if (!data || nbytes < kNvmeVisionMetaHdrBytes) return false;

    const auto actual_sha = ds41::img_spool::detail::sha256_bytes(data, nbytes);
    if (actual_sha != expected_sha256) return false;

    if (std::memcmp(data + 0u, kNvmeVisionMetaMagic, 4u) != 0) return false;
    if (ds41::img_spool::detail::get_u32_le(data + 4u) != kNvmeVisionMetaVersion) return false;

    const uint32_t num_marks = ds41::img_spool::detail::get_u32_le(data + 40u);
    if (num_marks == 0u || num_marks > ds41::vision_tx::kVisionSpoolMaxImagesPerReq) return false;
    const size_t expected_bytes = kNvmeVisionMetaHdrBytes + static_cast<size_t>(num_marks) * kNvmeVisionMarkBytes;
    if (nbytes != expected_bytes) return false;

    NvmeVisionMeta parsed{};
    std::memcpy(parsed.vision_identity_sha256.data(), data + 8u, 32u);
    parsed.marks.resize(num_marks);

    int64_t prev_end = 0;
    uint64_t total_rows = 0ULL;
    size_t off = kNvmeVisionMetaHdrBytes;
    for (uint32_t i = 0u; i < num_marks; ++i) {
        auto& m = parsed.marks[i];
        m.start   = static_cast<int32_t>(ds41::img_spool::detail::get_u32_le(data + off + 0u));
        m.len     = static_cast<int32_t>(ds41::img_spool::detail::get_u32_le(data + off + 4u));
        m.n_vit_h = ds41::img_spool::detail::get_u32_le(data + off + 8u);
        m.n_vit_w = ds41::img_spool::detail::get_u32_le(data + off + 12u);
        std::memcpy(m.id.data(), data + off + 16u, 32u);
        off += kNvmeVisionMarkBytes;

        if (m.start < 0 || m.len <= 0 || m.n_vit_h == 0u || m.n_vit_w == 0u ||
            m.n_vit_h > ds41::vision::kVisionMaxVitDim || m.n_vit_w > ds41::vision::kVisionMaxVitDim ||
            static_cast<uint64_t>(m.n_vit_h) * static_cast<uint64_t>(m.n_vit_w) > ds41::vision::kVisionMaxPatches) {
            return false;
        }
        const uint32_t exp_llm_h = ds41::vision::ceil_div_u32(m.n_vit_h, ds41::vision::kVisionDownsampleRatio);
        const uint32_t exp_llm_w = ds41::vision::ceil_div_u32(m.n_vit_w, ds41::vision::kVisionDownsampleRatio);
        const uint32_t exp_len = ds41::vision::num_image_tokens(exp_llm_h, exp_llm_w);
        if (exp_len > ds41::vision::kVisionMaxTokens || static_cast<uint32_t>(m.len) != exp_len) {
            return false;
        }
        if (i > 0u && static_cast<int64_t>(m.start) < prev_end) return false;
        prev_end = static_cast<int64_t>(m.start) + static_cast<int64_t>(m.len);
        total_rows += static_cast<uint64_t>(m.len);
        if (total_rows > ds41::vision_tx::kVisionSpoolMaxTokensPerReq) return false;
    }

    *out_meta = std::move(parsed);
    return true;
}

// ============================================================================
// Pure-C++ Spool Chunk Streaming Assembly & VisionChunkTx State Machine Helpers
// (Shared by 12_step_tp4.cuh, 11_worker_step.cuh, and Face-2 host TSan/ASan tests)
// ============================================================================

inline constexpr uint32_t kDefaultSpoolIoTimeoutMs = ds41::img_spool::kDefaultSpoolIoTimeoutMs;
inline constexpr uint32_t kSpoolParallelAssembleLanes = 4u;

inline bool spool_parallel_assemble_enabled() noexcept {
    const char* e = std::getenv("DS41_SPOOL_PARALLEL_ASSEMBLE");
    if (!e || !*e) return true;
    return std::strcmp(e, "0") != 0;
}

enum class SpoolChunkAssembleStatus : uint8_t {
    kOk        = 0u,
    kEmpty     = 1u,
    kCancelled = 2u,
    kFault     = 3u, // See out_fault_subcode (DS41_FAULT_VIS_SPOOL_CORRUPT/IO_TIMEOUT/OOM)
};

// Assembles all BF16 rows overlapping prefill chunk `[c_lo, c_hi)` from `pins` into `out_bf16`
// (starting at local offset 0) and populates `out_positions` (strictly ascending absolute positions).
// Uses up to 4 independent verification lanes (calling thread + up to 3 dedicated worker threads,
// never submitting synchronous verify tasks onto DiskImageSpool's pread pool) when multiple images
// overlap the chunk and DS41_SPOOL_PARALLEL_ASSEMBLE != 0.
// Enforces a single finite absolute deadline (normalizing io_timeout_ms == 0 to 5000 ms), external
// cancellation priority, and deterministic lowest-prompt-index fault subcode reporting.
inline SpoolChunkAssembleStatus assemble_spool_chunk_rows(
    ds41::img_spool::DiskImageSpool& spool,
    const std::vector<ds41::vision_tx::SpoolPinRef>& pins,
    const uint32_t* expected_positions,
    uint32_t expected_cnt,
    uint32_t c_lo,
    uint32_t c_hi,
    uint64_t req_id,
    const AsyncCancelTable* cancel_tbl,
    std::vector<uint16_t>& out_bf16,
    std::vector<uint32_t>& out_positions,
    uint32_t* out_fault_subcode = nullptr,
    uint32_t io_timeout_ms = 0u,
    ds41::HostWorkerPool* assemble_pool = nullptr) {
    if (out_fault_subcode) *out_fault_subcode = 0u;
    out_positions.clear();
    const uint32_t effective_timeout_ms =
        (io_timeout_ms == 0u) ? ds41::img_spool::kDefaultSpoolIoTimeoutMs : io_timeout_ms;
    const auto deadline_tp =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(effective_timeout_ms);
    if (cancel_tbl && cancel_tbl->is_cancelled_async(req_id)) {
        return SpoolChunkAssembleStatus::kCancelled;
    }
    auto precheck_fail = [&](uint32_t subcode) noexcept -> SpoolChunkAssembleStatus {
        if (cancel_tbl && cancel_tbl->is_cancelled_async(req_id)) {
            return SpoolChunkAssembleStatus::kCancelled;
        }
        if (out_fault_subcode) *out_fault_subcode = subcode;
        return SpoolChunkAssembleStatus::kFault;
    };
    if (c_lo >= c_hi) {
        out_bf16.clear();
        return SpoolChunkAssembleStatus::kEmpty;
    }
    if (expected_cnt == 0u) {
        uint64_t prev_p_start = 0ULL;
        uint64_t prev_p_end = 0ULL;
        for (size_t i = 0u; i < pins.size(); ++i) {
            const auto& pin = pins[i];
            const uint64_t p_start64 = static_cast<uint64_t>(pin.span_start);
            const uint64_t p_end64 = p_start64 + static_cast<uint64_t>(pin.span_len);
            if (!pin.valid() ||
                p_end64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
                p_start64 < prev_p_start ||
                p_start64 < prev_p_end) {
                return precheck_fail(DS41_FAULT_VIS_SPOOL_CORRUPT);
            }
            for (size_t j = 0u; j < i; ++j) {
                if (pins[j].key == pin.key &&
                    (pins[j].file_gen != pin.file_gen ||
                     pins[j].span_len != pin.span_len ||
                     pins[j].vision_identity_sha256 != pin.vision_identity_sha256)) {
                    return precheck_fail(DS41_FAULT_VIS_SPOOL_CORRUPT);
                }
            }
            prev_p_start = p_start64;
            prev_p_end = p_end64;
            if (p_end64 > static_cast<uint64_t>(c_lo) && p_start64 < static_cast<uint64_t>(c_hi)) {
                return precheck_fail(DS41_FAULT_VIS_SPOOL_CORRUPT);
            }
        }
        if (cancel_tbl && cancel_tbl->is_cancelled_async(req_id)) {
            return SpoolChunkAssembleStatus::kCancelled;
        }
        out_bf16.clear();
        return SpoolChunkAssembleStatus::kEmpty;
    }
    if (!expected_positions || expected_cnt > ds41::vision_tx::kVisionChunkMaxRows) {
        return precheck_fail(DS41_FAULT_VIS_SPOOL_CORRUPT);
    }

    // Capture active lifecycle generation BEFORE Step 1 pre-validation & Step 2 allocation (M2)
    // so concurrent shutdown() / shutdown()+init() across any phase returns kCancelled.
    uint64_t enter_gen = 0ULL;
    if (!spool.active_and_lifecycle_gen(&enter_gen)) {
        return SpoolChunkAssembleStatus::kCancelled;
    }

    // Step 1: Single-threaded construction & full validation of the immutable ordered span plan.
    // Scans ALL pins (no early break) validating pin.valid(), strict non-overlap, overflow safety,
    // and consistent (file_gen, span_len, vision_identity_sha256) for any duplicate key across all pins.
    struct SpanTask {
        size_t pin_idx = 0u;
        uint32_t local_lo = 0u;
        uint32_t local_hi = 0u;
        uint32_t ov_lo = 0u;
        uint32_t ov_hi = 0u;
        size_t dst_row_offset = 0u;
    };
    std::vector<SpanTask> tasks;
    uint32_t assembled = 0u;
    uint64_t prev_p_start = 0ULL;
    uint64_t prev_p_end = 0ULL;
    uint32_t prev_ov_hi = 0u;
    try {
        tasks.reserve(std::min<size_t>(pins.size(), static_cast<size_t>(expected_cnt)));
    } catch (...) {
        return precheck_fail(DS41_FAULT_VIS_OOM);
    }
    for (size_t i = 0u; i < pins.size(); ++i) {
        const auto& pin = pins[i];
        const uint64_t p_start64 = static_cast<uint64_t>(pin.span_start);
        const uint64_t p_end64 = p_start64 + static_cast<uint64_t>(pin.span_len);
        if (!pin.valid() ||
            p_end64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
            p_start64 < prev_p_start ||
            p_start64 < prev_p_end) {
            return precheck_fail(DS41_FAULT_VIS_SPOOL_CORRUPT);
        }
        for (size_t j = 0u; j < i; ++j) {
            if (pins[j].key == pin.key &&
                (pins[j].file_gen != pin.file_gen ||
                 pins[j].span_len != pin.span_len ||
                 pins[j].vision_identity_sha256 != pin.vision_identity_sha256)) {
                return precheck_fail(DS41_FAULT_VIS_SPOOL_CORRUPT);
            }
        }
        prev_p_start = p_start64;
        prev_p_end = p_end64;
        if (p_end64 <= static_cast<uint64_t>(c_lo) || p_start64 >= static_cast<uint64_t>(c_hi)) {
            continue;
        }

        const uint32_t ov_lo = std::max(pin.span_start, c_lo);
        const uint32_t ov_hi = std::min(static_cast<uint32_t>(p_end64), c_hi);
        if (ov_lo < prev_ov_hi) {
            return precheck_fail(DS41_FAULT_VIS_SPOOL_CORRUPT);
        }
        prev_ov_hi = ov_hi;
        const uint32_t ov_cnt = ov_hi - ov_lo;
        if (ov_cnt == 0u) continue;
        if (ov_cnt > expected_cnt - assembled) {
            return precheck_fail(DS41_FAULT_VIS_SPOOL_CORRUPT);
        }
        for (uint32_t r = 0u; r < ov_cnt; ++r) {
            if (expected_positions[assembled + r] != ov_lo + r) {
                return precheck_fail(DS41_FAULT_VIS_SPOOL_CORRUPT);
            }
        }
        try {
            tasks.push_back(SpanTask{
                i,
                ov_lo - pin.span_start,
                ov_hi - pin.span_start,
                ov_lo,
                ov_hi,
                static_cast<size_t>(assembled),
            });
        } catch (...) {
            return precheck_fail(DS41_FAULT_VIS_OOM);
        }
        assembled += ov_cnt;
    }
    if (assembled != expected_cnt || tasks.empty()) {
        return precheck_fail(DS41_FAULT_VIS_SPOOL_CORRUPT);
    }

    // Step 2: Single allocation for disjoint BF16 destination slices + result table.
    struct TaskResult {
        ds41_status_t rc = DS41_ERR_NOT_FOUND;
        uint32_t subcode = 0u;
        bool ran = false;
    };
    const size_t total_elems =
        static_cast<size_t>(expected_cnt) * static_cast<size_t>(ds41::vision::kVisionTextHidden);
    std::vector<TaskResult> results;
    try {
        out_bf16.resize(total_elems);
        out_positions.reserve(expected_cnt);
        results.resize(tasks.size());
    } catch (...) {
        return precheck_fail(DS41_FAULT_VIS_OOM);
    }

    // Step 3: Execute up to 4 independent verification lanes sharing one exact absolute deadline
    // and zero-allocation CancelCheckFn callbacks (no std::function allocation inside noexcept lanes).
    const size_t num_tasks = tasks.size();
    std::atomic<size_t> next_idx{0u};
    std::atomic<size_t> earliest_fail_idx{num_tasks};
    std::atomic<bool> ext_cancelled{false};
    std::atomic<bool> pool_cancelled{false};

    struct LaneCancelCtx {
        const AsyncCancelTable* cancel_tbl;
        uint64_t req_id;
        std::atomic<bool>* ext_cancelled;
        const std::atomic<size_t>* earliest_fail_idx;
        size_t idx;
        bool sibling_cancelled = false;
    };
    auto lane_cancel_fn = +[](void* raw) noexcept -> bool {
        auto* ctx = static_cast<LaneCancelCtx*>(raw);
        if (ctx->cancel_tbl && ctx->cancel_tbl->is_cancelled_async(ctx->req_id)) {
            ctx->ext_cancelled->store(true, std::memory_order_release);
            return true;
        }
        if (ctx->idx > ctx->earliest_fail_idx->load(std::memory_order_acquire)) {
            ctx->sibling_cancelled = true;
            return true;
        }
        return false;
    };

    auto run_lane = [&]() noexcept {
        for (;;) {
            if (ext_cancelled.load(std::memory_order_acquire) ||
                pool_cancelled.load(std::memory_order_acquire)) {
                break;
            }
            if (cancel_tbl && cancel_tbl->is_cancelled_async(req_id)) {
                ext_cancelled.store(true, std::memory_order_release);
                break;
            }
            const size_t idx = next_idx.fetch_add(1u, std::memory_order_acq_rel);
            if (idx >= num_tasks) break;
            if (idx > earliest_fail_idx.load(std::memory_order_acquire)) {
                break;
            }
            if (std::chrono::steady_clock::now() >= deadline_tp) {
                results[idx].rc = DS41_ERR_INTERNAL;
                results[idx].subcode = DS41_FAULT_VIS_IO_TIMEOUT;
                results[idx].ran = true;
                size_t cur = earliest_fail_idx.load(std::memory_order_acquire);
                while (idx < cur && !earliest_fail_idx.compare_exchange_weak(
                           cur, idx, std::memory_order_acq_rel, std::memory_order_acquire)) {
                }
                continue;
            }
            const SpanTask& t = tasks[idx];
            const auto& pin = pins[t.pin_idx];
            uint16_t* dst = out_bf16.data() +
                            t.dst_row_offset * static_cast<size_t>(ds41::vision::kVisionTextHidden);
            LaneCancelCtx cctx{cancel_tbl, req_id, &ext_cancelled, &earliest_fail_idx, idx, false};
            uint32_t sub = 0u;
            const ds41_status_t rc = spool.read_rows_verified_until(
                pin.key, pin.file_gen, pin.vision_identity_sha256,
                t.local_lo, t.local_hi, dst, deadline_tp, &sub, lane_cancel_fn, &cctx);
            results[idx].rc = rc;
            results[idx].subcode = sub;
            results[idx].ran = true;
            if (rc == DS41_ERR_CANCELLED) {
                if (cancel_tbl && cancel_tbl->is_cancelled_async(req_id)) {
                    ext_cancelled.store(true, std::memory_order_release);
                } else if (!cctx.sibling_cancelled) {
                    pool_cancelled.store(true, std::memory_order_release);
                }
            } else if (rc == DS41_ERR_NOT_FOUND && !spool.is_active_and_gen(enter_gen)) {
                results[idx].rc = DS41_ERR_CANCELLED;
                results[idx].subcode = 0u;
                pool_cancelled.store(true, std::memory_order_release);
            } else if (rc != DS41_OK) {
                size_t cur = earliest_fail_idx.load(std::memory_order_acquire);
                while (idx < cur && !earliest_fail_idx.compare_exchange_weak(
                           cur, idx, std::memory_order_acq_rel, std::memory_order_acquire)) {
                }
            }
        }
    };

    const size_t num_extra_workers =
        (num_tasks > 1u && spool_parallel_assemble_enabled())
            ? std::min<size_t>(static_cast<size_t>(kSpoolParallelAssembleLanes - 1u), num_tasks - 1u)
            : 0u;
    if (num_extra_workers > 0u && assemble_pool != nullptr) {
        const size_t n_lanes = num_extra_workers + 1u;
        try {
            assemble_pool->parallel_for(n_lanes, 1u, [&](size_t, size_t) {
                run_lane();
            });
        } catch (...) {
            // If persistent worker startup fails (e.g. EAGAIN), drain all remaining tasks on caller.
            run_lane();
        }
    } else if (num_extra_workers > 0u) {
        std::vector<std::thread> workers;
        struct ThreadJoinGuard {
            std::vector<std::thread>& w;
            ~ThreadJoinGuard() noexcept {
                for (auto& t : w) {
                    if (t.joinable()) {
                        try { t.join(); } catch (...) {}
                    }
                }
            }
        } join_guard{workers};
        try {
            workers.reserve(num_extra_workers);
            for (size_t w = 0u; w < num_extra_workers; ++w) {
                workers.emplace_back(run_lane);
            }
        } catch (...) {
            // Remaining work completes safely on caller + already-spawned lanes.
        }
        run_lane();
    } else {
        run_lane();
    }

    // Step 4: Post-join deterministic verdict: check is_active_and_gen(enter_gen) FIRST (which
    // locks spool_mu_), then check external cancel -> lowest prompt-order fault -> pool/lifecycle
    // cancel -> deadline without any intermediate mutex wait (M3).
    const bool lifecycle_ok = spool.is_active_and_gen(enter_gen);
    if (ext_cancelled.load(std::memory_order_acquire) ||
        (cancel_tbl && cancel_tbl->is_cancelled_async(req_id))) {
        out_positions.clear();
        return SpoolChunkAssembleStatus::kCancelled;
    }
    for (size_t i = 0u; i < num_tasks; ++i) {
        if (results[i].ran && results[i].rc != DS41_OK && results[i].rc != DS41_ERR_CANCELLED) {
            // If lifecycle changed/stopped and a sibling returned NOT_FOUND due to old file_gen
            // in a new lifecycle, normalize to kCancelled rather than misreporting SPOOL_CORRUPT (M2).
            if (!lifecycle_ok && results[i].rc == DS41_ERR_NOT_FOUND) {
                out_positions.clear();
                return SpoolChunkAssembleStatus::kCancelled;
            }
            if (out_fault_subcode) {
                *out_fault_subcode = (results[i].subcode != 0u)
                    ? results[i].subcode
                    : DS41_FAULT_VIS_SPOOL_CORRUPT;
            }
            out_positions.clear();
            return SpoolChunkAssembleStatus::kFault;
        }
    }
    if (pool_cancelled.load(std::memory_order_acquire) || !lifecycle_ok) {
        out_positions.clear();
        return SpoolChunkAssembleStatus::kCancelled;
    }
    for (size_t i = 0u; i < num_tasks; ++i) {
        if (!results[i].ran || results[i].rc != DS41_OK) {
            if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_SPOOL_CORRUPT;
            out_positions.clear();
            return SpoolChunkAssembleStatus::kFault;
        }
    }
    if (cancel_tbl && cancel_tbl->is_cancelled_async(req_id)) {
        out_positions.clear();
        return SpoolChunkAssembleStatus::kCancelled;
    }
    if (std::chrono::steady_clock::now() >= deadline_tp) {
        if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_IO_TIMEOUT;
        out_positions.clear();
        return SpoolChunkAssembleStatus::kFault;
    }

    for (const SpanTask& t : tasks) {
        for (uint32_t pos = t.ov_lo; pos < t.ov_hi; ++pos) {
            out_positions.push_back(pos);
        }
    }
    if (out_positions.size() != expected_cnt) {
        if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_SPOOL_CORRUPT;
        out_positions.clear();
        return SpoolChunkAssembleStatus::kFault;
    }
    return SpoolChunkAssembleStatus::kOk;
}

// Uniform VisionChunkTx state transitions (kIdle -> kStaging -> kPublished -> kForwarding ->
// (kSuspended -> kForwarding) -> kFenced -> kIdle / kQuarantined; C03 / T10 / T21).
struct VisionTxFsm {
    static bool begin_staging(ds41::vision_tx::VisionChunkTx& tx, uint32_t seq, bool is_roce, void* done_ev) noexcept {
        using ds41::vision_tx::VisionTxState;
        if (tx.quarantined() || tx.state != VisionTxState::kIdle) return false;
        tx.state = VisionTxState::kStaging;
        tx.seq = seq;
        tx.slice_gen = 0u;
        tx.is_roce = is_roce;
        tx.slab_leased = true;
        tx.host_stage_busy = true;
        tx.ev_recorded = false;
        tx.done_ev = done_ev;
        tx.tx_tp = std::chrono::steady_clock::now();
        return true;
    }

    static bool mark_published(ds41::vision_tx::VisionChunkTx& tx) noexcept {
        using ds41::vision_tx::VisionTxState;
        if (tx.state != VisionTxState::kStaging) return false;
        tx.state = VisionTxState::kPublished;
        tx.host_stage_busy = false;
        tx.tx_tp = std::chrono::steady_clock::now();
        return true;
    }

    static bool enter_forwarding(ds41::vision_tx::VisionChunkTx& tx) noexcept {
        using ds41::vision_tx::VisionTxState;
        if (tx.state != VisionTxState::kPublished && tx.state != VisionTxState::kStaging) return false;
        tx.state = VisionTxState::kForwarding;
        tx.host_stage_busy = false;
        return true;
    }

    static bool suspend_to(ds41::vision_tx::VisionChunkTx& src, ds41::vision_tx::VisionChunkTx& dst,
                           uint32_t slice_gen) noexcept {
        using ds41::vision_tx::VisionTxState;
        if (src.state != VisionTxState::kForwarding && src.state != VisionTxState::kPublished) return false;
        if (dst.quarantined() || dst.active()) return false;
        dst = std::move(src);
        dst.state = VisionTxState::kSuspended;
        dst.slice_gen = slice_gen;
        dst.tx_tp = std::chrono::steady_clock::now();
        return true;
    }

    static bool resume_from_suspended(ds41::vision_tx::VisionChunkTx& tx, uint32_t slice_gen) noexcept {
        using ds41::vision_tx::VisionTxState;
        if (tx.state != VisionTxState::kSuspended || tx.slice_gen != slice_gen) return false;
        tx.state = VisionTxState::kForwarding;
        return true;
    }

    template <typename RecordFn, typename SyncFn>
    static bool fence_and_finish(ds41::vision_tx::VisionChunkTx& tx, RecordFn&& record_ev, SyncFn&& sync_ev) noexcept {
        using ds41::vision_tx::VisionTxState;
        if (tx.quarantined()) return false;
        if (tx.state == VisionTxState::kIdle) return true;
        if (tx.done_ev != nullptr) {
            if (!tx.ev_recorded) {
                if (!record_ev(tx.done_ev)) {
                    tx.mark_quarantined();
                    return false;
                }
                tx.ev_recorded = true;
            }
            if (!sync_ev(tx.done_ev)) {
                tx.mark_quarantined();
                return false;
            }
        }
        tx.state = VisionTxState::kFenced;
        tx.reset_to_idle();
        return true;
    }
};

} // namespace ds41::vision_submit
