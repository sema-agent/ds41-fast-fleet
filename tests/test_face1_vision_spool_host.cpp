// Face-1 Host Unit Test: Vision Spool Submit Classification, Span Validation,
// O(1) Sliding-Window Peak Rows, AsyncCancelTable, & DiskImageSpool Block Math (T01/T02/T04/T05/T06/T17/T20).

#include "ds41_fast.h"
#include "ds41_img_spool.hpp"
#include "ds41_vision_submit_helper.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

// Include production validate_spool_image_spans() extracted directly from src/engine/14_c_api.cuh.
namespace face1_prod {
#include "face1_spool_validate.inc"
} // namespace face1_prod

namespace {

using ds41::vision_tx::VisionStorageKind;
using ds41::vision_submit::AsyncCancelTable;
using ds41::vision_submit::classify_request_vision_storage;
using ds41::vision_submit::compute_peak_chunk_rows;

static ds41_image_ref_t make_spool_img(uint32_t pos, uint32_t rows, uint64_t handle = 7ULL, uint64_t gen = 3ULL) {
    ds41_image_ref_t im{};
    im.span_start = pos;
    im.span_len = rows;
    im.flags = DS41_IMAGE_FLAG_SPOOL;
    im.spool_batch_handle = handle;
    im.spool_file_gen = gen;
    im.source_id[0] = static_cast<uint8_t>((pos & 0xFFu) | 1u);
    return im;
}

static ds41_image_ref_t make_native_img(uint32_t pos, uint32_t rows, const uint16_t* feat_ptr) {
    ds41_image_ref_t im{};
    im.span_start = pos;
    im.span_len = rows;
    im.flags = 0u;
    im.features_bf16 = feat_ptr;
    im.source_id[0] = static_cast<uint8_t>((pos & 0xFFu) | 2u);
    return im;
}

static ds41::vision::ImageSpanMeta make_span(uint32_t pos, uint32_t n_llm_h, uint32_t n_llm_w) {
    ds41::vision::ImageSpanMeta s{};
    s.n_llm_h = n_llm_h;
    s.n_llm_w = n_llm_w;
    s.n_vit_h = n_llm_h * ds41::vision::kVisionDownsampleRatio;
    s.n_vit_w = n_llm_w * ds41::vision::kVisionDownsampleRatio;
    s.span_start = pos;
    s.span_len = ds41::vision::num_image_tokens(n_llm_h, n_llm_w);
    return s;
}

static void test_classify_matrix() {
    VisionStorageKind kind = VisionStorageKind::kNativeDevice;
    ds41_submit_opts_t opts_native{};
    opts_native.vision_mode = DS41_REQ_VISION_DEFAULT;
    ds41_submit_opts_t opts_spool{};
    opts_spool.vision_mode = DS41_REQ_VISION_SPOOL;
    ds41_submit_opts_t opts_bad{};
    opts_bad.vision_mode = 99u;

    // L01: illegal engine_vision_mode (> 2) rejected even for text-only requests.
    CHECK(!classify_request_vision_storage(3u, nullptr, nullptr, 0, &kind));
    CHECK(!classify_request_vision_storage(255u, &opts_native, nullptr, 0, &kind));
    CHECK(!classify_request_vision_storage(1u, &opts_bad, nullptr, 0, &kind));

    // Text-only requests: valid for modes 0/1/2 with default/null opts, rejected if want_spool.
    for (uint8_t m = 0u; m <= 2u; ++m) {
        CHECK(classify_request_vision_storage(m, nullptr, nullptr, 0, &kind));
        CHECK(kind == VisionStorageKind::kNone);
        CHECK(classify_request_vision_storage(m, &opts_native, nullptr, 0, &kind));
        CHECK(kind == VisionStorageKind::kNone);
        CHECK(!classify_request_vision_storage(m, &opts_spool, nullptr, 0, &kind));
    }

    // Images rejected when engine_vision_mode == 0 (OFF).
    const uint16_t dummy_bf16[4] = {1, 2, 3, 4};
    ds41_image_ref_t nat = make_native_img(0, 64, dummy_bf16);
    ds41_image_ref_t sp = make_spool_img(0, 64);
    CHECK(!classify_request_vision_storage(DS41_VISION_MODE_OFF, &opts_native, &nat, 1, &kind));
    CHECK(!classify_request_vision_storage(DS41_VISION_MODE_OFF, &opts_spool, &sp, 1, &kind));

    // Native requests: allowed in mode 1 (NATIVE), forbidden in mode 2 (EXTERNAL_SPOOL).
    CHECK(classify_request_vision_storage(DS41_VISION_MODE_NATIVE, &opts_native, &nat, 1, &kind));
    CHECK(kind == VisionStorageKind::kNativeDevice);
    CHECK(classify_request_vision_storage(DS41_VISION_MODE_NATIVE, nullptr, &nat, 1, &kind));
    CHECK(kind == VisionStorageKind::kNativeDevice);
    CHECK(!classify_request_vision_storage(DS41_VISION_MODE_EXTERNAL_SPOOL, &opts_native, &nat, 1, &kind));

    // Native request carrying spool fields or DS41_IMAGE_FLAG_SPOOL must be rejected.
    ds41_image_ref_t bad_nat = nat;
    bad_nat.flags = DS41_IMAGE_FLAG_SPOOL;
    CHECK(!classify_request_vision_storage(DS41_VISION_MODE_NATIVE, &opts_native, &bad_nat, 1, &kind));
    bad_nat = nat;
    bad_nat.spool_batch_handle = 1ULL;
    CHECK(!classify_request_vision_storage(DS41_VISION_MODE_NATIVE, &opts_native, &bad_nat, 1, &kind));

    // Spool requests: allowed in BOTH mode 1 (mixed) and mode 2 (external-spool-only).
    for (uint8_t m : {static_cast<uint8_t>(DS41_VISION_MODE_NATIVE),
                      static_cast<uint8_t>(DS41_VISION_MODE_EXTERNAL_SPOOL)}) {
        CHECK(classify_request_vision_storage(m, &opts_spool, &sp, 1, &kind));
        CHECK(kind == VisionStorageKind::kExternalSpool);

        // Cache-probe / skipped spool entry (flags == 0, handle == 0, gen == 0) is also valid on submit!
        ds41_image_ref_t probe{};
        probe.span_start = 100;
        probe.span_len = 64;
        probe.flags = 0u;
        probe.source_id[0] = 0x33u;
        CHECK(classify_request_vision_storage(m, &opts_spool, &probe, 1, &kind));
        CHECK(kind == VisionStorageKind::kExternalSpool);

        // Spool request with device/host pointers or missing handle/gen must be rejected.
        ds41_image_ref_t bad_sp = sp;
        bad_sp.features_bf16 = dummy_bf16;
        CHECK(!classify_request_vision_storage(m, &opts_spool, &bad_sp, 1, &kind));
        bad_sp = sp;
        bad_sp.spool_batch_handle = 0ULL;
        CHECK(!classify_request_vision_storage(m, &opts_spool, &bad_sp, 1, &kind));
        bad_sp = sp;
        bad_sp.spool_file_gen = 0ULL;
        CHECK(!classify_request_vision_storage(m, &opts_spool, &bad_sp, 1, &kind));
        bad_sp = sp;
        bad_sp.flags |= DS41_IMAGE_FLAG_VERIFY;
        CHECK(!classify_request_vision_storage(m, &opts_spool, &bad_sp, 1, &kind));
    }
}

static void test_validate_spool_spans_limits() {
    // num_image_tokens(h, w) = h * (w + 1) + 2.
    // (2 x 510) -> 2 * 511 + 2 = 1024 tokens (<= kVisionMaxTokens=1024, n_vit=6x1530, patches=9180<=16384).
    // 128 images x 1024 tokens = EXACTLY 131,072 visual tokens -> PASS!
    const int32_t kImgTok = static_cast<int32_t>(ds41::vision::kVisionPlaceholderId);
    const uint32_t kPerImg = ds41::vision::num_image_tokens(2u, 510u);
    CHECK(kPerImg == ds41::vision::kVisionMaxTokens);
    CHECK(128u * kPerImg == ds41::vision_tx::kVisionSpoolMaxTokensPerReq);

    std::vector<int32_t> prompt(128u * (kPerImg + 1u) + 64u, 42);
    std::vector<ds41::vision::ImageSpanMeta> spans;
    spans.reserve(128u);
    uint32_t cursor = 1u;
    for (uint32_t i = 0u; i < 128u; ++i) {
        for (uint32_t j = 0u; j < kPerImg; ++j) prompt[cursor + j] = kImgTok;
        spans.push_back(make_span(cursor, 2u, 510u));
        cursor += kPerImg + 1u;
    }
    std::string err;
    CHECK(face1_prod::validate_spool_image_spans(
        prompt.data(), prompt.size(), spans.data(), spans.size(), &err));

    // 129 images -> REJECT!
    const uint32_t small_len = ds41::vision::num_image_tokens(1u, 1u);
    for (uint32_t j = 0u; j < small_len; ++j) prompt.push_back(kImgTok);
    spans.push_back(make_span(static_cast<uint32_t>(prompt.size() - small_len), 1u, 1u));
    CHECK(!face1_prod::validate_spool_image_spans(
        prompt.data(), prompt.size(), spans.data(), spans.size(), &err));

    // > kVisionMaxTokens single-image span (33x31 -> 1058 > 1024) -> REJECT!
    const uint32_t kOverImg = ds41::vision::num_image_tokens(33u, 31u);
    CHECK(kOverImg > ds41::vision::kVisionMaxTokens);
    std::vector<int32_t> big_prompt(kOverImg + 64u, kImgTok);
    std::vector<ds41::vision::ImageSpanMeta> big_spans = {make_span(0u, 33u, 31u)};
    CHECK(!face1_prod::validate_spool_image_spans(
        big_prompt.data(), big_prompt.size(), big_spans.data(), big_spans.size(), &err));

    // Unsorted / overlapping spans -> REJECT!
    std::vector<int32_t> small_prompt(512u, 42);
    const auto s0 = make_span(10u, 4u, 4u); // len = 22
    const auto s1 = make_span(25u, 4u, 4u); // overlaps [10, 32)
    for (uint32_t p = 10u; p < 50u; ++p) small_prompt[p] = kImgTok;
    std::vector<ds41::vision::ImageSpanMeta> overlap = {s0, s1};
    CHECK(!face1_prod::validate_spool_image_spans(
        small_prompt.data(), small_prompt.size(), overlap.data(), overlap.size(), &err));

    // Non-image token inside declared span -> REJECT!
    std::vector<int32_t> one_prompt(128u, 42);
    for (uint32_t p = s0.span_start; p < s0.span_start + s0.span_len; ++p) one_prompt[p] = kImgTok;
    std::vector<ds41::vision::ImageSpanMeta> one = {s0};
    CHECK(face1_prod::validate_spool_image_spans(
        one_prompt.data(), one_prompt.size(), one.data(), one.size(), &err));
    one_prompt[15u] = 99;
    CHECK(!face1_prod::validate_spool_image_spans(
        one_prompt.data(), one_prompt.size(), one.data(), one.size(), &err));
    one_prompt[15u] = kImgTok;
    // Stray image placeholder outside declared span -> REJECT!
    one_prompt[100u] = kImgTok;
    CHECK(!face1_prod::validate_spool_image_spans(
        one_prompt.data(), one_prompt.size(), one.data(), one.size(), &err));
}

static void test_sliding_window_peak_and_async_cancel() {
    // 128 images x 1024 tokens spaced by 2048 tokens -> 131,072 total visual rows,
    // any 16384-token window covers at most 8 images = 8192 visual rows (<= 16384).
    std::vector<uint32_t> vis_pos;
    vis_pos.reserve(131072u);
    for (uint32_t img = 0u; img < 128u; ++img) {
        const uint32_t base = img * 2048u + 100u;
        for (uint32_t r = 0u; r < 1024u; ++r) vis_pos.push_back(base + r);
    }
    CHECK(compute_peak_chunk_rows(vis_pos, 0u, 16384u) == 8192u);
    // Unaligned continuation starting mid-image (prefill_done = 100 + 512):
    CHECK(compute_peak_chunk_rows(vis_pos, 612u, 16384u) == 8192u);
    // Past all images -> peak == 0.
    CHECK(compute_peak_chunk_rows(vis_pos, 128u * 2048u + 2000u, 16384u) == 0u);

    // Dense 20,000 contiguous visual tokens -> peak is clamped to 16,384 (kVisionChunkMaxRows).
    std::vector<uint32_t> dense(20000u);
    for (uint32_t i = 0u; i < 20000u; ++i) dense[i] = i;
    CHECK(compute_peak_chunk_rows(dense, 0u, 32768u) == ds41::vision_tx::kVisionChunkMaxRows);

    // AsyncCancelTable: duplicate-free, wait-free read, full capacity, clean clear.
    AsyncCancelTable tbl;
    CHECK(!tbl.mark_cancel_async(0ULL));
    CHECK(!tbl.is_cancelled_async(0ULL));
    for (uint64_t id = 1ULL; id <= AsyncCancelTable::kCancelCap; ++id) {
        CHECK(tbl.mark_cancel_async(id));
        CHECK(tbl.mark_cancel_async(id)); // idempotent duplicate
        CHECK(tbl.is_cancelled_async(id));
    }
    CHECK(!tbl.mark_cancel_async(AsyncCancelTable::kCancelCap + 1ULL)); // full
    tbl.clear_cancel_async(42ULL);
    CHECK(!tbl.is_cancelled_async(42ULL));
    CHECK(tbl.is_cancelled_async(AsyncCancelTable::kCancelCap)); // sibling survives deletion
    CHECK(tbl.mark_cancel_async(999ULL));
    CHECK(tbl.is_cancelled_async(999ULL));
    tbl.clear_all();
    CHECK(!tbl.is_cancelled_async(999ULL));
    CHECK(!tbl.is_cancelled_async(1ULL));

    // Active-checked cancel registry: late cancels on finished/unknown IDs return kNotFound
    // and never poison reused request IDs or consume cancel slots during idle periods.
    using ds41::vision_submit::CancelMarkStatus;
    CHECK(tbl.mark_cancel_async_checked(0ULL) == CancelMarkStatus::kNotFound);
    CHECK(tbl.mark_cancel_async_checked(100ULL) == CancelMarkStatus::kNotFound);
    CHECK(!tbl.is_cancelled_async(100ULL));
    CHECK(tbl.register_active(100ULL));
    CHECK(tbl.mark_cancel_async_checked(100ULL) == CancelMarkStatus::kOk);
    CHECK(tbl.mark_cancel_async_checked(100ULL) == CancelMarkStatus::kOk); // idempotent
    CHECK(tbl.is_cancelled_async(100ULL));
    tbl.unregister_active(100ULL);
    CHECK(!tbl.is_cancelled_async(100ULL));
    // Late cancel after finish must return kNotFound and not poison subsequent ID reuse:
    CHECK(tbl.mark_cancel_async_checked(100ULL) == CancelMarkStatus::kNotFound);
    CHECK(tbl.register_active(100ULL));
    CHECK(!tbl.is_cancelled_async(100ULL));
    tbl.unregister_active(100ULL);
    // Repeated late cancels across many distinct IDs never fill the table:
    for (uint64_t id = 1000ULL; id < 1500ULL; ++id) {
        CHECK(tbl.mark_cancel_async_checked(id) == CancelMarkStatus::kNotFound);
    }
    CHECK(tbl.register_active(2000ULL));
    CHECK(tbl.mark_cancel_async_checked(2000ULL) == CancelMarkStatus::kOk);
    tbl.clear_all();
    CHECK(tbl.mark_cancel_async_checked(2000ULL) == CancelMarkStatus::kNotFound);
}

static void test_spool_block_helper_and_abi_v5_contract() {
    // ABI v7 constants sanity check: min_p, vision_mode, and vision_host_mib coexist in ds41_submit_opts_t (24 B).
    static_assert(DS41_ABI_VERSION == 7u);
    static_assert(DS41_SUBMIT_OPTS_ABI_VERSION == 7u);
    static_assert(sizeof(ds41_submit_opts_t) == 24u);
    static_assert(offsetof(ds41_submit_opts_t, vision_mode) == 10u);
    static_assert(offsetof(ds41_submit_opts_t, min_p) == 12u);
    static_assert(offsetof(ds41_submit_opts_t, vision_host_mib) == 16u);
    static_assert(DS41_CAP_TOKEN_FILTER == (1ULL << 13));
    static_assert(DS41_CAP_VISION_DP_AUTO == (1ULL << 14));
    static_assert(DS41_CAP_RDP == (1ULL << 15));
    static_assert(DS41_CAP_IMG_SPOOL == (1ULL << 16));
    static_assert(DS41_CAP_HOST_CREDIT_SHM == (1ULL << 17));
    static_assert(DS41_VISION_MODE_OFF == 0u);
    static_assert(DS41_VISION_MODE_NATIVE == 1u);
    static_assert(DS41_VISION_MODE_EXTERNAL_SPOOL == 2u);
    static_assert(DS41_REQ_VISION_DEFAULT == 0u);
    static_assert(DS41_REQ_VISION_SPOOL == 1u);
    static_assert(DS41_FAULT_VIS_SPOOL_CORRUPT == 4u);
    static_assert(DS41_FAULT_VIS_IO_TIMEOUT == 5u);
    static_assert(DS41_FAULT_VIS_OOM == 6u);

    // M02: exact multiples of 256 rows (e.g., 1024) must have 256 rows on last block (never 0!).
    CHECK(ds41::img_spool::spool_block_row_len(1024u, 0u) == 256u);
    CHECK(ds41::img_spool::spool_block_row_len(1024u, 3u) == 256u);
    CHECK(ds41::img_spool::spool_block_row_len(1024u, 4u) == 0u);
    CHECK(ds41::img_spool::spool_block_row_len(1000u, 3u) == 232u);
    CHECK(ds41::img_spool::spool_block_row_len(1u, 0u) == 1u);
}

} // namespace

int main() {
    test_classify_matrix();
    test_validate_spool_spans_limits();
    test_sliding_window_peak_and_async_cancel();
    test_spool_block_helper_and_abi_v5_contract();
    std::printf("PASS: test_face1_vision_spool_host (T01/T02/T04/T05/T06/T17/T20)\n");
    return 0;
}
