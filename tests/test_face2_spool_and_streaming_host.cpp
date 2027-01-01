// ============================================================================
// tests/test_face2_spool_and_streaming_host.cpp — Comprehensive Host/TSan/ASan
//   Contract Tests for Face-2:
//     - T03: Cross-16,384 chunk boundary [15872, 16896) bit-exact Spool streaming
//            assembly with local offset 0 VisionInjectDesc & exact coverage check
//     - T09: DiskImageSpool permissions (0700/0600), startup scan (.tmp.* cleanup,
//            multi-gen keep-newest, mtime trim without wiping valid .vsp),
//            all-pinned ENOSPC, injected write ENOSPC, dir fsync verification,
//            and 4-bucket capacity conservation
//     - M02 / M05: Per-256-row block SHA-256 across 255/256/257/512/1024 rows,
//            tail-block corruption drop -> DS41_FAULT_VIS_SPOOL_CORRUPT,
//            clone_engine_pin identity/rows verification & identity mismatch drop
//     - T10 / T21: Move-only VisionChunkTx state machine (suspend/resume/cancel/
//            cudaEventRecord failure -> kQuarantined) + safe slab reallocation
//     - T18: Two concurrent requests contending on tight DiskImageSpool cap
//            (single-lock all-or-nothing acquire_batch -> zero deadlock!)
//     - T19: A writes X waits Y, B writes Y waits X + waiter cancel mid-flight
//            (2-phase write-then-wait acyclic protocol, reject wait with writer)
//     - C01 / C02 / C04 / H04: validate_vl_image_spans_with_limits (128/131072 vs
//            32/16384), VDP1 locked 32/16384, NVMe v3 vision metadata canonical
//            LE serialize/deserialize + SHA-256 tamper rejection, bidirectional
//            ring4 dir0/dir1 + TCP byte counters, and FaultControl <=1ms abort
// ============================================================================

#include "ds41_fast.h"
#include "ds41_img_spool.hpp"
#include "ds41_vision_dp.hpp"
#include "ds41_vision_inject.hpp"
#include "ds41_vision_roce_bcast.hpp"
#include "ds41_vision_submit_helper.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// L03: Always-evaluated assertion macro (never compiled out under -DNDEBUG!).
#define FACE2_CHECK(cond)                                                               \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "FACE2_CHECK FAILED at %s:%d: %s\n",                   \
                         __FILE__, __LINE__, #cond);                                    \
            std::abort();                                                               \
        }                                                                               \
    } while (0)

namespace {

using namespace ds41::img_spool;
using namespace ds41::vision;
using namespace ds41::vision_tx;
using namespace ds41::vision_submit;
using namespace ds41::vision_roce;

std::string make_temp_dir(const char* tag) {
    std::string tmpl = std::string("/tmp/ds41_face2_") + tag + "_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* res = ::mkdtemp(buf.data());
    FACE2_CHECK(res != nullptr);
    return std::string(res);
}

void rm_rf_dir(const std::string& dir) {
    DIR* dp = ::opendir(dir.c_str());
    if (!dp) return;
    while (struct dirent* de = ::readdir(dp)) {
        const std::string name(de->d_name);
        if (name == "." || name == "..") continue;
        (void)::unlink((dir + "/" + name).c_str());
    }
    ::closedir(dp);
    (void)::rmdir(dir.c_str());
}

std::array<uint8_t, 32> make_key(uint8_t tag) {
    std::array<uint8_t, 32> k{};
    for (size_t i = 0u; i < 32u; ++i) k[i] = static_cast<uint8_t>(tag ^ static_cast<uint8_t>(i * 13u + 7u));
    return k;
}

std::vector<uint16_t> make_pattern_rows(uint32_t rows, uint16_t seed) {
    std::vector<uint16_t> out(static_cast<size_t>(rows) * kVisionTextHidden);
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint16_t base = static_cast<uint16_t>(seed + r * 31u);
        uint16_t* dst = out.data() + static_cast<size_t>(r) * kVisionTextHidden;
        for (uint32_t c = 0u; c < kVisionTextHidden; ++c) {
            dst[c] = static_cast<uint16_t>(base ^ static_cast<uint16_t>(c * 17u + 3u));
        }
    }
    return out;
}

void assert_bucket_invariants(const DiskImageSpool& spool) {
    const ds41_spool_stats_t s = spool.stats();
    FACE2_CHECK(s.committed_bytes == s.pinned_bytes + s.evictable_bytes);
    FACE2_CHECK(s.committed_bytes + s.temp_bytes + s.reserved_bytes <= s.cap_bytes);
}

int cancel_check_atomic(void* user) {
    auto* flag = static_cast<std::atomic<bool>*>(user);
    return flag && flag->load(std::memory_order_acquire) ? 1 : 0;
}

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value) : name_(name ? name : "") {
        const char* prev = std::getenv(name_.c_str());
        if (prev) {
            had_prev_ = true;
            prev_ = prev;
        }
        if (value) {
            ::setenv(name_.c_str(), value, 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }
    ~ScopedEnvVar() {
        if (name_.empty()) return;
        if (had_prev_) {
            ::setenv(name_.c_str(), prev_.c_str(), 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }
    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
private:
    std::string name_;
    bool had_prev_ = false;
    std::string prev_;
};

// ----------------------------------------------------------------------------
// 1. M02 / M05 / T09: Block SHA-256 (255/256/257/512/1024), tail corruption,
//    identity check, permissions 0700/0600, dir fsync, startup scan recovery
// ----------------------------------------------------------------------------
void test_spool_block_sha256_corruption_and_recovery() {
    const std::string dir = make_temp_dir("m02_t09");
    const auto vis_id_a = make_key(0xAAu);
    const auto vis_id_b = make_key(0xBBu);

    const uint32_t row_cases[] = {255u, 256u, 257u, 512u, 1024u};
    uint64_t cap = 0ULL;
    for (uint32_t r : row_cases) cap += spool_disk_bytes(r);
    cap += spool_disk_bytes(1024u) * 2ULL;

    {
        DiskImageSpool spool;
        std::string err;
        FACE2_CHECK(spool.init(dir, cap, &err));
        FACE2_CHECK(spool.is_active());

        // M07: Second concurrent DiskImageSpool instance on the SAME directory MUST fail exclusive flock!
        {
            DiskImageSpool dup;
            std::string dup_err;
            FACE2_CHECK(!dup.init(dir, cap, &dup_err));
            FACE2_CHECK(!dup.is_active());
        }

        // M13: All-zero spool_key MUST be rejected with DS41_ERR_INVALID_ARG!
        {
            ds41_spool_key_req_t zreq{};
            zreq.rows = 64u;
            uint64_t zbh = 0ULL;
            ds41_spool_key_res_t zres{};
            FACE2_CHECK(spool.acquire_batch(&zreq, 1u, 100u, nullptr, nullptr, &zbh, &zres) == DS41_ERR_INVALID_ARG);
        }

        // Verify 0700 directory permission!
        struct stat dst{};
        FACE2_CHECK(::stat(dir.c_str(), &dst) == 0);
        FACE2_CHECK((dst.st_mode & 0777) == 0700);

        std::vector<std::array<uint8_t, 32>> keys;
        std::vector<uint64_t> gens;

        for (size_t idx = 0u; idx < sizeof(row_cases) / sizeof(row_cases[0]); ++idx) {
            const uint32_t rows = row_cases[idx];
            const auto key = make_key(static_cast<uint8_t>(0x10u + idx));
            const auto payload = make_pattern_rows(rows, static_cast<uint16_t>(100u + idx));

            ds41_spool_key_req_t req{};
            std::memcpy(req.spool_key, key.data(), 32u);
            req.rows = rows;
            uint64_t bh = 0ULL;
            ds41_spool_key_res_t res{};
            FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh, &res) == DS41_OK);
            FACE2_CHECK(res.state == DS41_SPOOL_KEY_WRITER_OWNED);
            assert_bucket_invariants(spool);

            const uint64_t fsyncs_before = spool.dir_fsyncs_total();
            uint64_t fgen = 0ULL;
            FACE2_CHECK(spool.commit_key(bh, key.data(), vis_id_a.data(), rows, payload.data(), &fgen) == DS41_OK);
            FACE2_CHECK(fgen > 0ULL);
            FACE2_CHECK(spool.dir_fsyncs_total() == fsyncs_before + 1ULL);
            assert_bucket_invariants(spool);

            // Verify 0600 file permission!
            const std::string fpath = spool.vsp_path_for(key, fgen);
            struct stat fst{};
            FACE2_CHECK(::stat(fpath.c_str(), &fst) == 0);
            FACE2_CHECK((fst.st_mode & 0777) == 0600);

            // Verify clone_engine_pin returns committed identity & rows (M05)!
            SpoolPinMeta meta{};
            FACE2_CHECK(spool.clone_engine_pin(bh, key, fgen, &meta));
            FACE2_CHECK(meta.vision_identity_sha256 == vis_id_a);
            FACE2_CHECK(meta.rows == rows);

            // Release caller batch while engine pin still keeps file pinned!
            spool.release_batch(bh);
            FACE2_CHECK(spool.stats().pinned_bytes >= spool_disk_bytes(rows));

            // Verify partial & full reads across block boundaries (including last row!)
            std::vector<uint16_t> out(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
            uint32_t sub = 99u;
            FACE2_CHECK(spool.read_rows_verified(key, fgen, vis_id_a, 0u, rows, out.data(), &sub) == DS41_OK);
            FACE2_CHECK(sub == 0u);
            FACE2_CHECK(out == payload);

            // Sub-slice crossing 256-row boundary when rows > 256
            if (rows >= 257u) {
                std::vector<uint16_t> sub_out(3u * kVisionTextHidden, 0u);
                FACE2_CHECK(spool.read_rows_verified(key, fgen, vis_id_a, 254u, 257u, sub_out.data(), &sub) == DS41_OK);
                FACE2_CHECK(std::memcmp(sub_out.data(), payload.data() + 254u * kVisionTextHidden,
                                        3u * kVisionTextHidden * sizeof(uint16_t)) == 0);
            }

            spool.release_engine_pin(key, fgen);
            assert_bucket_invariants(spool);
            keys.push_back(key);
            gens.push_back(fgen);
        }

        // M02: Corrupt a single byte in the LAST block of the 1024-row entry (block 3, rows 768..1023)!
        {
            const auto& k1024 = keys.back();
            const uint64_t g1024 = gens.back();
            const std::string p1024 = spool.vsp_path_for(k1024, g1024);
            const int fd = ::open(p1024.c_str(), O_RDWR);
            FACE2_CHECK(fd >= 0);
            struct stat st{};
            FACE2_CHECK(::fstat(fd, &st) == 0);
            uint8_t last_byte = 0u;
            FACE2_CHECK(::pread(fd, &last_byte, 1u, st.st_size - 1) == 1);
            last_byte ^= 0xFFu;
            FACE2_CHECK(::pwrite(fd, &last_byte, 1u, st.st_size - 1) == 1);
            ::close(fd);

            std::vector<uint16_t> buf(kVisionTextHidden, 0u);
            uint32_t fault_sub = 0u;
            FACE2_CHECK(spool.read_rows_verified(k1024, g1024, vis_id_a, 1023u, 1024u, buf.data(), &fault_sub) != DS41_OK);
            FACE2_CHECK(fault_sub == DS41_FAULT_VIS_SPOOL_CORRUPT);
            FACE2_CHECK(spool.stats().corrupt_drops_total >= 1ULL);
            // Corrupt file must be unlinked promptly by the async unlink worker!
            struct stat st_after{};
            bool unlinked = false;
            for (int tries = 0; tries < 500; ++tries) {
                if (::stat(p1024.c_str(), &st_after) != 0) {
                    unlinked = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            FACE2_CHECK(unlinked);
        }

        // M05: Identity mismatch on read_rows_verified must drop and report DS41_FAULT_VIS_SPOOL_CORRUPT!
        {
            std::vector<uint16_t> buf(kVisionTextHidden, 0u);
            uint32_t fault_sub = 0u;
            FACE2_CHECK(spool.read_rows_verified(keys[0], gens[0], vis_id_b, 0u, 1u, buf.data(), &fault_sub) != DS41_OK);
            FACE2_CHECK(fault_sub == DS41_FAULT_VIS_SPOOL_CORRUPT);
        }
    } // `spool` destructs here, releasing exclusive flock before `spool2.init(dir, ...)` (M07)!

    std::string err;

    // T09: Startup scan cleans residual .tmp.*, keeps newest valid gen per key, preserves valid .vsp, trims excess by mtime!
    {
        // Create residual .tmp file
        const std::string tmp_junk = dir + "/.tmp.deadbeef.999";
        const int tfd = ::open(tmp_junk.c_str(), O_CREAT | O_RDWR, 0600);
        FACE2_CHECK(tfd >= 0);
        ::close(tfd);

        // Re-init with tight cap that keeps only the 2 newest remaining valid files (256, 257, 512 survived!)
        const uint64_t trim_cap = spool_disk_bytes(512u) + spool_disk_bytes(257u);
        DiskImageSpool spool2;
        FACE2_CHECK(spool2.init(dir, trim_cap, &err));
        assert_bucket_invariants(spool2);
        // .tmp.* must be gone!
        struct stat st_tmp{};
        FACE2_CHECK(::stat(tmp_junk.c_str(), &st_tmp) != 0);
        // Valid .vsp files NOT unconditionally wiped!
        FACE2_CHECK(spool2.stats().committed_bytes > 0ULL);
        FACE2_CHECK(spool2.stats().committed_bytes <= trim_cap);
    }

    // T09 + L01: Injected write ENOSPC, all-pinned ENOSPC, and impossible mixed hit+miss fast-reject!
    {
        DiskImageSpool spool3;
        const uint64_t one_cap = spool_disk_bytes(256u);
        FACE2_CHECK(spool3.init(dir + "_enospc", one_cap, &err));
        const auto k1 = make_key(0x51u);
        const auto k2 = make_key(0x52u);
        const auto pay = make_pattern_rows(256u, 7u);

        // Injected ENOSPC during commit_key
        spool3.set_test_inject_write_errno(ENOSPC);
        ds41_spool_key_req_t r1{};
        std::memcpy(r1.spool_key, k1.data(), 32u);
        r1.rows = 256u;
        uint64_t bh1 = 0ULL;
        ds41_spool_key_res_t res1{};
        FACE2_CHECK(spool3.acquire_batch(&r1, 1u, 100u, nullptr, nullptr, &bh1, &res1) == DS41_OK);
        uint64_t g1 = 0ULL;
        FACE2_CHECK(spool3.commit_key(bh1, k1.data(), vis_id_a.data(), 256u, pay.data(), &g1) == DS41_ERR_OOM_FLOOR);
        FACE2_CHECK(spool3.stats().enospc_total >= 1ULL);
        spool3.release_batch(bh1);
        FACE2_CHECK(spool3.stats().temp_bytes == 0ULL && spool3.stats().reserved_bytes == 0ULL);
        assert_bucket_invariants(spool3);

        // Now commit k1 cleanly and keep it pinned; k2 must fail OOM_FLOOR with 0 leaked reservations!
        spool3.set_test_inject_write_errno(0);
        FACE2_CHECK(spool3.acquire_batch(&r1, 1u, 100u, nullptr, nullptr, &bh1, &res1) == DS41_OK);
        FACE2_CHECK(spool3.commit_key(bh1, k1.data(), vis_id_a.data(), 256u, pay.data(), &g1) == DS41_OK);

        ds41_spool_key_req_t r2{};
        std::memcpy(r2.spool_key, k2.data(), 32u);
        r2.rows = 256u;
        uint64_t bh2 = 0ULL;
        ds41_spool_key_res_t res2{};
        FACE2_CHECK(spool3.acquire_batch(&r2, 1u, 30u, nullptr, nullptr, &bh2, &res2) == DS41_ERR_OOM_FLOOR);
        FACE2_CHECK(bh2 == 0ULL);
        assert_bucket_invariants(spool3);
        spool3.release_batch(bh1);
        FACE2_CHECK(spool3.stats().pinned_bytes == 0ULL);
        FACE2_CHECK(spool3.stats().evictable_bytes == spool_disk_bytes(256u));

        // L01: Requesting {k1 (hit), k2 (miss)} under 1-key cap MUST fail immediately (< 100ms), NOT wait 2000ms!
        ds41_spool_key_req_t both[2]{r1, r2};
        ds41_spool_key_res_t both_res[2]{};
        uint64_t bh_both = 0ULL;
        const auto t_l01 = std::chrono::steady_clock::now();
        FACE2_CHECK(spool3.acquire_batch(both, 2u, 2000u, nullptr, nullptr, &bh_both, both_res) == DS41_ERR_OOM_FLOOR);
        const auto l01_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_l01).count();
        FACE2_CHECK(l01_ms < 200LL);
    }
    rm_rf_dir(dir + "_enospc");

    rm_rf_dir(dir);
    std::printf("[PASS] test_spool_block_sha256_corruption_and_recovery (M02/M05/M07/M13/T09/L01)\n");
}

// ----------------------------------------------------------------------------
// 2. T03: Cross-16,384 boundary [15872, 16896) bit-exact streaming assembly
// ----------------------------------------------------------------------------
void test_t03_cross_16384_boundary_bit_exact() {
    const std::string dir = make_temp_dir("t03");
    const auto vis_id = make_key(0xCCu);
    const auto img_key = make_key(0x33u);
    const uint32_t img_rows = 1024u;
    const auto full_img = make_pattern_rows(img_rows, 555u);

    DiskImageSpool spool;
    FACE2_CHECK(spool.init(dir, spool_disk_bytes(img_rows) * 4ULL));

    ds41_spool_key_req_t req{};
    std::memcpy(req.spool_key, img_key.data(), 32u);
    req.rows = img_rows;
    uint64_t bh = 0ULL;
    ds41_spool_key_res_t res{};
    FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh, &res) == DS41_OK);
    uint64_t fgen = 0ULL;
    FACE2_CHECK(spool.commit_key(bh, img_key.data(), vis_id.data(), img_rows, full_img.data(), &fgen) == DS41_OK);

    // Image spans prompt positions [15872, 16896) straddling chunk 0 [0, 16384) and chunk 1 [16384, 20000)!
    std::vector<SpoolPinRef> pins(1u);
    pins[0].key = img_key;
    pins[0].vision_identity_sha256 = vis_id;
    pins[0].file_gen = fgen;
    pins[0].span_start = 15872u;
    pins[0].span_len = 1024u;

    std::vector<uint32_t> vis_pos;
    for (uint32_t p = 15872u; p < 16896u; ++p) vis_pos.push_back(p);

    AsyncCancelTable fc;
    std::vector<uint16_t> chunk0_bf16, chunk1_bf16;
    std::vector<uint32_t> chunk0_pos, chunk1_pos;
    uint32_t sub = 0u;

    // Chunk 0: [0, 16384) -> expects 512 rows [15872, 16384) at local offset 0..511!
    FACE2_CHECK(assemble_spool_chunk_rows(
                    spool, pins, vis_pos.data(), 512u, 0u, 16384u, 77ULL, &fc,
                    chunk0_bf16, chunk0_pos, &sub) == SpoolChunkAssembleStatus::kOk);
    FACE2_CHECK(chunk0_pos.size() == 512u && chunk0_pos.front() == 15872u && chunk0_pos.back() == 16383u);
    FACE2_CHECK(std::memcmp(chunk0_bf16.data(), full_img.data(), 512u * kVisionTextHidden * sizeof(uint16_t)) == 0);

    // Chunk 1: [16384, 20000) -> expects 512 rows [16384, 16896) at local offset 0..511!
    FACE2_CHECK(assemble_spool_chunk_rows(
                    spool, pins, vis_pos.data() + 512u, 512u, 16384u, 20000u, 77ULL, &fc,
                    chunk1_bf16, chunk1_pos, &sub) == SpoolChunkAssembleStatus::kOk);
    FACE2_CHECK(chunk1_pos.size() == 512u && chunk1_pos.front() == 16384u && chunk1_pos.back() == 16895u);
    FACE2_CHECK(std::memcmp(chunk1_bf16.data(), full_img.data() + 512u * kVisionTextHidden,
                            512u * kVisionTextHidden * sizeof(uint16_t)) == 0);

    // Verify VisionInjectDesc with local offset 0 + require_exact_coverage=true matches chunk 1 1-to-1!
    std::vector<int32_t> c1_toks(20000u - 16384u, 42);
    std::vector<int32_t> c1_pos(20000u - 16384u);
    for (size_t i = 0u; i < c1_pos.size(); ++i) {
        c1_pos[i] = 16384 + static_cast<int32_t>(i);
        if (c1_pos[i] < 16896) c1_toks[i] = ds41::kImageTokenId;
    }
    VisionInjectDesc desc{};
    desc.d_embeds_bf16 = chunk1_bf16.data();
    desc.h_positions = chunk1_pos.data();
    desc.num_embeds = 512u;
    desc.require_exact_coverage = true;
    ChunkVisionPlan plan{};
    std::string perr;
    FACE2_CHECK(plan_chunk_vision_injection(c1_toks.data(), c1_pos.data(), static_cast<int>(c1_pos.size()),
                                            desc, true, plan, &perr));
    FACE2_CHECK(plan.chunk_rows.size() == 512u);
    FACE2_CHECK(plan.chunk_rows[0] == 0u && plan.embed_indices[0] == 0u);
    FACE2_CHECK(plan.chunk_rows[511] == 511u && plan.embed_indices[511] == 511u);

    // Fail-closed coverage check: drop last chunk position -> must reject!
    FACE2_CHECK(!plan_chunk_vision_injection(c1_toks.data(), c1_pos.data(), 511, desc, true, plan, &perr));

    // M11: Extra unmatched placeholder token MUST be rejected when require_exact_coverage=true!
    {
        int32_t extra_toks[2] = {ds41::kImageTokenId, ds41::kImageTokenId};
        int32_t extra_pos[2] = {10, 11};
        uint32_t one_pos[1] = {10u};
        VisionInjectDesc one_desc{};
        one_desc.d_embeds_bf16 = chunk1_bf16.data();
        one_desc.h_positions = one_pos;
        one_desc.num_embeds = 1u;
        one_desc.require_exact_coverage = true;
        FACE2_CHECK(!plan_chunk_vision_injection(extra_toks, extra_pos, 2, one_desc, true, plan, &perr));

        // Zero-embedding descriptor with an unmatched placeholder token MUST also be rejected!
        VisionInjectDesc zero_desc{};
        zero_desc.num_embeds = 0u;
        zero_desc.require_exact_coverage = true;
        FACE2_CHECK(!plan_chunk_vision_injection(extra_toks, extra_pos, 1, zero_desc, true, plan, &perr));
    }

    // Lock-free async cancel aborts BEFORE reading spool!
    FACE2_CHECK(fc.mark_cancel_async(77ULL));
    FACE2_CHECK(assemble_spool_chunk_rows(
                    spool, pins, vis_pos.data(), 512u, 0u, 16384u, 77ULL, &fc,
                    chunk0_bf16, chunk0_pos, &sub) == SpoolChunkAssembleStatus::kCancelled);

    spool.release_batch(bh);
    rm_rf_dir(dir);
    std::printf("[PASS] test_t03_cross_16384_boundary_bit_exact (T03/M11)\n");
}

// ----------------------------------------------------------------------------
// 3. T18: Two concurrent requests contending on tight DiskImageSpool cap -> ZERO deadlock
// ----------------------------------------------------------------------------
void test_t18_all_or_nothing_no_deadlock() {
    const std::string dir = make_temp_dir("t18");
    const auto vis_id = make_key(0xEEu);
    const uint32_t rows = 64u;
    const uint64_t unit = spool_disk_bytes(rows);
    // Capacity holds ONLY 2 keys total!
    // Pre-populate key A (hit for req 1) and key B (hit for req 2).
    // Req 1 wants {A, C}, Req 2 wants {B, D} concurrently:
    // If either pinned its hit before waiting for space -> classic AB/BA deadlock!
    // Single-lock all-or-nothing MUST NOT pin hit while waiting -> zero deadlock!
    DiskImageSpool spool;
    FACE2_CHECK(spool.init(dir, unit * 2ULL));

    const auto kA = make_key(0x01u), kB = make_key(0x02u), kC = make_key(0x03u), kD = make_key(0x04u);
    const auto pay = make_pattern_rows(rows, 11u);
    auto seed_key = [&](const std::array<uint8_t, 32>& k) {
        ds41_spool_key_req_t rq{};
        std::memcpy(rq.spool_key, k.data(), 32u);
        rq.rows = rows;
        uint64_t h = 0ULL;
        ds41_spool_key_res_t rs{};
        FACE2_CHECK(spool.acquire_batch(&rq, 1u, 1000u, nullptr, nullptr, &h, &rs) == DS41_OK);
        uint64_t g = 0ULL;
        FACE2_CHECK(spool.commit_key(h, k.data(), vis_id.data(), rows, pay.data(), &g) == DS41_OK);
        spool.release_batch(h);
    };
    seed_key(kA);
    seed_key(kB);

    std::atomic<int> succeeded{0};
    auto worker = [&](const std::array<uint8_t, 32>& hit_k, const std::array<uint8_t, 32>& new_k) {
        for (int round = 0; round < 6; ++round) {
            ds41_spool_key_req_t reqs[2]{};
            std::memcpy(reqs[0].spool_key, hit_k.data(), 32u);
            reqs[0].rows = rows;
            std::memcpy(reqs[1].spool_key, new_k.data(), 32u);
            reqs[1].rows = rows;
            uint64_t h = 0ULL;
            ds41_spool_key_res_t res[2]{};
            const ds41_status_t st = spool.acquire_batch(reqs, 2u, 2000u, nullptr, nullptr, &h, res);
            FACE2_CHECK(st == DS41_OK);
            for (int i = 0; i < 2; ++i) {
                if (res[i].state == DS41_SPOOL_KEY_WRITER_OWNED) {
                    uint64_t g = 0ULL;
                    FACE2_CHECK(spool.commit_key(h, reqs[i].spool_key, vis_id.data(), rows, pay.data(), &g) == DS41_OK);
                }
            }
            FACE2_CHECK(spool.wait_inflight(h, 2000u, nullptr, nullptr, res, 2u) == DS41_OK);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            spool.release_batch(h);
            succeeded.fetch_add(1, std::memory_order_relaxed);
        }
    };

    std::thread t1(worker, kA, kC);
    std::thread t2(worker, kB, kD);
    t1.join();
    t2.join();
    FACE2_CHECK(succeeded.load() == 12);
    assert_bucket_invariants(spool);
    FACE2_CHECK(spool.stats().pinned_bytes == 0ULL && spool.stats().reserved_bytes == 0ULL && spool.stats().temp_bytes == 0ULL);
    rm_rf_dir(dir);
    std::printf("[PASS] test_t18_all_or_nothing_no_deadlock\n");
}

// ----------------------------------------------------------------------------
// 4. T19: A writes X waits Y, B writes Y waits X + waiter cancel mid-flight
// ----------------------------------------------------------------------------
void test_t19_two_phase_write_then_wait_and_cancel() {
    const std::string dir = make_temp_dir("t19");
    const auto vis_id = make_key(0xDDu);
    const uint32_t rows = 64u;
    DiskImageSpool spool;
    FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 8ULL));

    const auto kX = make_key(0x71u), kY = make_key(0x72u), kZ = make_key(0x73u);
    const auto pay = make_pattern_rows(rows, 22u);

    // First: A claims writer on X, B claims writer on Y (waiter on X), then C joins waiter on Z and cancels!
    ds41_spool_key_req_t rqX{}, rqYX[2]{};
    std::memcpy(rqX.spool_key, kX.data(), 32u); rqX.rows = rows;
    std::memcpy(rqYX[0].spool_key, kY.data(), 32u); rqYX[0].rows = rows;
    std::memcpy(rqYX[1].spool_key, kX.data(), 32u); rqYX[1].rows = rows;

    // A acquires X (writer), B acquires {Y(writer), X(waiter)}
    uint64_t hA = 0ULL, hB = 0ULL;
    ds41_spool_key_res_t resA{}, resB[2]{};
    FACE2_CHECK(spool.acquire_batch(&rqX, 1u, 1000u, nullptr, nullptr, &hA, &resA) == DS41_OK);
    FACE2_CHECK(resA.state == DS41_SPOOL_KEY_WRITER_OWNED);
    FACE2_CHECK(spool.acquire_batch(rqYX, 2u, 1000u, nullptr, nullptr, &hB, resB) == DS41_OK);
    FACE2_CHECK(resB[0].state == DS41_SPOOL_KEY_WRITER_OWNED);
    FACE2_CHECK(resB[1].state == DS41_SPOOL_KEY_WAITER_INFLIGHT);

    // T19 enforcement: B calling wait_inflight BEFORE finishing WRITER_OWNED Y MUST fail INVALID_ARG!
    FACE2_CHECK(spool.wait_inflight(hB, 1000u, nullptr, nullptr, resB, 2u) == DS41_ERR_INVALID_ARG);

    // Both finish their WRITER_OWNED keys concurrently, then B waits on X -> strictly acyclic!
    std::thread thA([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        uint64_t gX = 0ULL;
        FACE2_CHECK(spool.commit_key(hA, kX.data(), vis_id.data(), rows, pay.data(), &gX) == DS41_OK);
    });
    std::thread thB([&]() {
        uint64_t gY = 0ULL;
        FACE2_CHECK(spool.commit_key(hB, kY.data(), vis_id.data(), rows, pay.data(), &gY) == DS41_OK);
        FACE2_CHECK(spool.wait_inflight(hB, 2000u, nullptr, nullptr, resB, 2u) == DS41_OK);
        FACE2_CHECK(resB[0].state == DS41_SPOOL_KEY_HIT_PINNED && resB[0].file_gen == gY);
        FACE2_CHECK(resB[1].state == DS41_SPOOL_KEY_HIT_PINNED && resB[1].file_gen > 0ULL);
    });
    thA.join();
    thB.join();
    spool.release_batch(hA);
    spool.release_batch(hB);
    FACE2_CHECK(spool.stats().pinned_bytes == 0ULL);

    // Waiter cancellation mid-flight + M09 regression (retrying wait_inflight after timeout/cancel NEVER returns DS41_OK!)
    ds41_spool_key_req_t rqZ{};
    std::memcpy(rqZ.spool_key, kZ.data(), 32u); rqZ.rows = rows;
    uint64_t hW1 = 0ULL, hW2 = 0ULL, hW3 = 0ULL;
    ds41_spool_key_res_t rW1{}, rW2{}, rW3{};
    FACE2_CHECK(spool.acquire_batch(&rqZ, 1u, 1000u, nullptr, nullptr, &hW1, &rW1) == DS41_OK);
    FACE2_CHECK(spool.acquire_batch(&rqZ, 1u, 1000u, nullptr, nullptr, &hW2, &rW2) == DS41_OK);
    FACE2_CHECK(spool.acquire_batch(&rqZ, 1u, 1000u, nullptr, nullptr, &hW3, &rW3) == DS41_OK);
    FACE2_CHECK(rW1.state == DS41_SPOOL_KEY_WRITER_OWNED && rW2.state == DS41_SPOOL_KEY_WAITER_INFLIGHT &&
                rW3.state == DS41_SPOOL_KEY_WAITER_INFLIGHT);

    // M09: W3 times out (DS41_ERR_ADMISSION), then calls wait_inflight again -> MUST return DS41_ERR_NOT_FOUND (NOT DS41_OK!)
    FACE2_CHECK(spool.wait_inflight(hW3, 20u, nullptr, nullptr, &rW3, 1u) == DS41_ERR_ADMISSION);
    FACE2_CHECK(spool.wait_inflight(hW3, 20u, nullptr, nullptr, &rW3, 1u) == DS41_ERR_NOT_FOUND);
    spool.release_batch(hW3);

    std::atomic<bool> cancel_w2{false};
    std::thread thCancel([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        cancel_w2.store(true, std::memory_order_release);
    });
    FACE2_CHECK(spool.wait_inflight(hW2, 5000u, cancel_check_atomic, &cancel_w2, &rW2, 1u) == DS41_ERR_CANCELLED);
    thCancel.join();
    spool.release_batch(hW2);
    FACE2_CHECK(spool.abort_key(hW1, kZ.data()) == DS41_OK);
    spool.release_batch(hW1);
    FACE2_CHECK(spool.stats().pinned_bytes == 0ULL && spool.stats().reserved_bytes == 0ULL && spool.stats().temp_bytes == 0ULL);
    assert_bucket_invariants(spool);

    rm_rf_dir(dir);
    std::printf("[PASS] test_t19_two_phase_write_then_wait_and_cancel (T19/M09)\n");
}

// ----------------------------------------------------------------------------
// 5. T10 / T21: Move-only VisionChunkTx suspend/resume/cancel/quarantine
// ----------------------------------------------------------------------------
void test_t10_t21_vision_tx_fsm_and_quarantine() {
    int dummy_ev = 1;
    VisionChunkTx main_tx;
    VisionChunkTx slice_tx;

    // Normal path: kIdle -> kStaging -> kPublished -> kForwarding -> kSuspended -> kForwarding -> kFenced -> kIdle
    FACE2_CHECK(VisionTxFsm::begin_staging(main_tx, 42u, true, &dummy_ev));
    FACE2_CHECK(main_tx.state == VisionTxState::kStaging && main_tx.slab_leased);
    SpoolPinRef pin{};
    pin.key = make_key(0x99u);
    pin.file_gen = 7ULL;
    pin.span_start = 0u;
    pin.span_len = 184u;
    main_tx.active_pins.push_back(pin);

    FACE2_CHECK(VisionTxFsm::mark_published(main_tx));
    FACE2_CHECK(VisionTxFsm::enter_forwarding(main_tx));
    FACE2_CHECK(VisionTxFsm::suspend_to(main_tx, slice_tx, 9u));
    // Move-only invariant: source MUST be reset to kIdle with 0 pins!
    FACE2_CHECK(main_tx.state == VisionTxState::kIdle && main_tx.active_pins.empty() && !main_tx.active());
    FACE2_CHECK(slice_tx.state == VisionTxState::kSuspended && slice_tx.slice_gen == 9u && slice_tx.active_pins.size() == 1u);

    // Wrong generation resume rejected!
    FACE2_CHECK(!VisionTxFsm::resume_from_suspended(slice_tx, 10u));
    FACE2_CHECK(VisionTxFsm::resume_from_suspended(slice_tx, 9u));
    FACE2_CHECK(slice_tx.state == VisionTxState::kForwarding);

    int rec_calls = 0, sync_calls = 0;
    FACE2_CHECK(VisionTxFsm::fence_and_finish(
        slice_tx,
        [&](void* ev) { FACE2_CHECK(ev == &dummy_ev); ++rec_calls; return true; },
        [&](void* ev) { FACE2_CHECK(ev == &dummy_ev); ++sync_calls; return true; }));
    FACE2_CHECK(rec_calls == 1 && sync_calls == 1);
    FACE2_CHECK(slice_tx.state == VisionTxState::kIdle && !slice_tx.active());

    // T21: cudaEventRecord failure -> kQuarantined (cannot be reused!)
    VisionChunkTx bad_tx;
    FACE2_CHECK(VisionTxFsm::begin_staging(bad_tx, 43u, false, &dummy_ev));
    FACE2_CHECK(!VisionTxFsm::fence_and_finish(
        bad_tx,
        [](void*) { return false; },
        [](void*) { return true; }));
    FACE2_CHECK(bad_tx.quarantined() && bad_tx.slab_leased);
    FACE2_CHECK(!VisionTxFsm::begin_staging(bad_tx, 44u, false, &dummy_ev));

    std::printf("[PASS] test_t10_t21_vision_tx_fsm_and_quarantine\n");
}

// ----------------------------------------------------------------------------
// 6. C01 / C04 / H04: Spool vs Native limits, VDP1 lock, NVMe v3 meta, RoCE counters & <=1ms fault abort
// ----------------------------------------------------------------------------
void test_limits_nvme_v3_and_roce_fault_abort() {
    // Separate limits: 128 images / 131,072 rows allowed for Spool, rejected for Native (32 / 16,384)
    {
        std::vector<int32_t> prompt(128u * 1024u, 42);
        std::vector<ImageSpanMeta> spans(128u);
        for (uint32_t i = 0u; i < 128u; ++i) {
            // n_vit=93x93 -> n_llm=31x31 -> 31*32+2 = 994 <= 1024
            spans[i] = {93u, 93u, 31u, 31u, i * 1024u, 994u};
            for (uint32_t k = 0u; k < 994u; ++k) {
                prompt[static_cast<size_t>(i * 1024u + k)] = ds41::kImageTokenId;
            }
        }
        std::string err;
        FACE2_CHECK(validate_vl_image_spans(prompt.data(), prompt.size(), spans.data(), spans.size(), &err));
        FACE2_CHECK(!validate_vl_image_spans_with_limits(
            prompt.data(), prompt.size(), spans.data(), spans.size(),
            ds41::vision::kVisionMaxNewImages, ds41::vision::kVisionMaxTokensPerReq, &err));
        FACE2_CHECK(validate_vl_image_spans_with_limits(
            prompt.data(), prompt.size(), spans.data(), spans.size(),
            kVisionSpoolMaxImagesPerReq, kVisionSpoolMaxTokensPerReq, &err));

        // Admission/execution parity: a single stray kImageTokenId outside validated spans MUST be rejected!
        prompt[994u] = ds41::kImageTokenId;
        FACE2_CHECK(!validate_vl_image_spans_with_limits(
            prompt.data(), prompt.size(), spans.data(), spans.size(),
            kVisionSpoolMaxImagesPerReq, kVisionSpoolMaxTokensPerReq, &err));
        prompt[994u] = 42;

        // 129th image exceeds Spool limit!
        spans.push_back({3u, 3u, 1u, 1u, 128u * 1024u, 4u});
        prompt.resize(128u * 1024u + 4u, ds41::kImageTokenId);
        FACE2_CHECK(!validate_vl_image_spans_with_limits(
            prompt.data(), prompt.size(), spans.data(), spans.size(),
            kVisionSpoolMaxImagesPerReq, kVisionSpoolMaxTokensPerReq, &err));
    }

    // VDP1 native vision batch limit (128 images; dynamic row limit in v0.22.1)
    static_assert(ds41::vision::kVisionMaxNewImages == 128u);
    FACE2_CHECK(ds41::vision_dp::valid_batch_size(128u));
    FACE2_CHECK(!ds41::vision_dp::valid_batch_size(129u));

    // NVMe v3 vision metadata canonical LE round-trip & SHA-256 tamper rejection (C04 / T22)
    {
        NvmeVisionMeta meta{};
        meta.vision_identity_sha256 = make_key(0xA1u);
        meta.marks.push_back({10, 184, 39u, 39u, make_key(0xB1u)});
        meta.marks.push_back({500, 994, 93u, 93u, make_key(0xB2u)});

        std::vector<uint8_t> wire;
        std::array<uint8_t, 32> sha{};
        FACE2_CHECK(serialize_nvme_vision_meta(meta, &wire, &sha));
        FACE2_CHECK(wire.size() == kNvmeVisionMetaHdrBytes + 2u * kNvmeVisionMarkBytes);

        NvmeVisionMeta parsed{};
        FACE2_CHECK(deserialize_nvme_vision_meta(wire.data(), wire.size(), sha, &parsed));
        FACE2_CHECK(parsed.vision_identity_sha256 == meta.vision_identity_sha256);
        FACE2_CHECK(parsed.marks.size() == 2u);
        FACE2_CHECK(parsed.marks[0].start == 10 && parsed.marks[0].len == 184 && parsed.marks[0].id == meta.marks[0].id);
        FACE2_CHECK(parsed.marks[1].start == 500 && parsed.marks[1].len == 994 && parsed.marks[1].id == meta.marks[1].id);

        // Tamper 1 bit -> SHA-256 mismatch rejected!
        wire[15] ^= 0x01u;
        FACE2_CHECK(!deserialize_nvme_vision_meta(wire.data(), wire.size(), sha, &parsed));

        // Empty marks -> 0 bytes, all-zero SHA
        NvmeVisionMeta empty{};
        FACE2_CHECK(serialize_nvme_vision_meta(empty, &wire, &sha));
        FACE2_CHECK(wire.empty());
        FACE2_CHECK(deserialize_nvme_vision_meta(nullptr, 0u, sha, &parsed));
    }

    // Bidirectional ring4 (dir0 + dir1) & TCP byte counters
    {
        VisionTransportByteCounters cnt{};
        cnt.record_roce_chunk_bytes(102400u, ds41::comm::kRingFlagRing4Split, /*is_ring4=*/true);
        uint64_t d0 = 0ULL, d1 = 0ULL, tcp = 0ULL;
        cnt.snapshot(&d0, &d1, &tcp);
        FACE2_CHECK(d0 > 0ULL && d1 > 0ULL && d0 + d1 == 102400ULL && tcp == 0ULL);
        cnt.record_tcp_bytes(20480u);
        cnt.snapshot(&d0, &d1, &tcp);
        FACE2_CHECK(tcp == 20480ULL);
    }

    // H04 + L02: ring_host_wait_slot_faultable & ring_host_wait_send_credit_faultable abort <= 1ms on FaultControl!
    {
        ds41::comm::GpuDirectRingControl ctrl{};
        ctrl.world_size = 4u;
        ctrl.self_rank = 1u;
        ctrl.direct_mr_enabled = 1u;
        ctrl.initial_seq = 0ULL;
        ctrl.slots[1].op = ds41::comm::GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP;
        ctrl.slots[1].elem_count = 4096u;
        ctrl.slots[1].send_done_seq = 0ULL;
        ctrl.slots[1].cpu_done_seq = 0ULL;

        std::atomic<uint32_t> fault_latch{0u};
        std::atomic<bool> started{false};
        std::chrono::steady_clock::time_point latch_tp{};
        std::thread latcher([&]() {
            while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            latch_tp = std::chrono::steady_clock::now();
            fault_latch.store(1u, std::memory_order_release);
        });
        started.store(true, std::memory_order_release);
        const bool ok = ring_host_wait_slot_faultable(&ctrl, 1ULL, 5000u, &fault_latch);
        const auto wake_tp = std::chrono::steady_clock::now();
        latcher.join();
        FACE2_CHECK(!ok);
        const auto abort_us = std::chrono::duration_cast<std::chrono::microseconds>(wake_tp - latch_tp).count();
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
        constexpr long long kMaxAbortUs = 5000LL; // Sanitizer runtime scheduling tolerance
#else
        constexpr long long kMaxAbortUs = 1000LL; // Production H04 contract: <= 1ms
#endif
        FACE2_CHECK(abort_us < kMaxAbortUs);

        // Also verify wait_send_credit_faultable aborts immediately when already faulted!
        const auto t0 = std::chrono::steady_clock::now();
        FACE2_CHECK(!ring_host_wait_send_credit_faultable(&ctrl, 4ULL, 5000u, &fault_latch));
        const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count();
        FACE2_CHECK(dt_us < 1000LL);
    }

    std::printf("[PASS] test_limits_nvme_v3_and_roce_fault_abort (C01/C04/H04/L02)\n");
}

static void test_peek_meta_and_shutdown_reopen_same_process() {
    const std::string dir = make_temp_dir("shutdown_reopen");
    const uint64_t cap = 64ULL << 20;
    DiskImageSpool sp;
    std::string err;
    FACE2_CHECK(sp.init(dir, cap, &err));

    const auto k = make_key(77u);
    const auto id = make_key(99u);
    const uint32_t rows = 512u;
    std::vector<uint16_t> data(static_cast<size_t>(rows) * 5120u, 0x3C00u);

    ds41_spool_key_req_t req{};
    std::memcpy(req.spool_key, k.data(), 32u);
    req.rows = rows;
    uint64_t bh = 0ULL;
    ds41_spool_key_res_t res{};
    FACE2_CHECK(sp.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh, &res) == DS41_OK);
    FACE2_CHECK(res.state == DS41_SPOOL_KEY_WRITER_OWNED);
    uint64_t fgen = 0ULL;
    // Reject all-zero vision_identity_sha256 so Spool entries can never collide with native all-zero NVMe metadata!
    const std::array<uint8_t, 32> zero_id{};
    FACE2_CHECK(sp.commit_key(bh, k.data(), zero_id.data(), rows, data.data(), &fgen) == DS41_ERR_INVALID_ARG);
    FACE2_CHECK(sp.commit_key(bh, k.data(), id.data(), rows, data.data(), &fgen) == DS41_OK);

    // peek_batch_pin_meta verifies handle/key/gen/identity/rows WITHOUT mutating pin_count.
    ds41::img_spool::SpoolPinMeta meta{};
    FACE2_CHECK(sp.peek_batch_pin_meta(bh, k, fgen, &meta));
    FACE2_CHECK(meta.rows == rows);
    FACE2_CHECK(meta.vision_identity_sha256 == id);
    FACE2_CHECK(!sp.peek_batch_pin_meta(bh, k, fgen + 1ULL, &meta));
    FACE2_CHECK(!sp.peek_batch_pin_meta(bh + 999ULL, k, fgen, &meta));

    // Clone an engine pin, release batch, verify pinned_bytes > 0, then release engine pin & shutdown().
    FACE2_CHECK(sp.clone_engine_pin(bh, k, fgen, &meta));
    sp.release_batch(bh);
    FACE2_CHECK(sp.stats().pinned_bytes > 0ULL);

    sp.release_engine_pin(k, fgen);
    FACE2_CHECK(sp.stats().pinned_bytes == 0ULL);

    // Calling shutdown() explicitly (e.g. from GPU-quarantined engine destroy) releases flock
    // while `sp` remains alive in quarantine, allowing a fresh DiskImageSpool in the same process!
    sp.shutdown();
    sp.shutdown(); // idempotent

    DiskImageSpool sp2;
    FACE2_CHECK(sp2.init(dir, cap, &err));
    const auto st2 = sp2.stats();
    FACE2_CHECK(st2.committed_bytes > 0ULL);
    FACE2_CHECK(st2.pinned_bytes == 0ULL);
    sp2.shutdown();

    rm_rf_dir(dir);
    std::printf("[PASS] test_peek_meta_and_shutdown_reopen_same_process\n");
}

// ----------------------------------------------------------------------------
// 7. P0-2: SHA-256 hardware vs portable reference & FIPS 180-4 differential tests
// ----------------------------------------------------------------------------
static std::array<uint8_t, 32> reference_portable_sha256(const uint8_t* data, size_t len) noexcept {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64]{};
    size_t off = 0u;
    if (data && len >= 64u) {
        const size_t nblk = len / 64u;
        ds41::sha256::blocks_portable(state, data, nblk);
        off = nblk * 64u;
    }
    const size_t rem = len - off;
    if (rem > 0u && data) std::memcpy(buf, data + off, rem);
    size_t held = rem;
    const uint64_t bits = static_cast<uint64_t>(len) * 8ULL;
    buf[held++] = 0x80u;
    if (held > 56u) {
        std::memset(buf + held, 0, 64u - held);
        ds41::sha256::blocks_portable(state, buf, 1u);
        held = 0u;
    }
    std::memset(buf + held, 0, 56u - held);
    for (int i = 0; i < 8; ++i) {
        buf[56 + i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    }
    ds41::sha256::blocks_portable(state, buf, 1u);
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 32; ++i) {
        out[static_cast<size_t>(i)] = static_cast<uint8_t>(state[i / 4] >> (24 - 8 * (i % 4)));
    }
    return out;
}

static std::array<uint8_t, 32> hex_to_digest(const char* hex64) {
    std::array<uint8_t, 32> d{};
    FACE2_CHECK(ds41::img_spool::detail::hex_to_key(hex64, d));
    return d;
}

void test_sha256_differential_and_unaligned() {
    // 1. Official FIPS 180-4 test vectors.
    {
        const auto d_empty = detail::sha256_bytes(nullptr, 0u);
        FACE2_CHECK(d_empty == hex_to_digest("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));

        const char* abc = "abc";
        const auto d_abc = detail::sha256_bytes(reinterpret_cast<const uint8_t*>(abc), 3u);
        FACE2_CHECK(d_abc == hex_to_digest("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));

        const char* v448 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        const auto d_v448 = detail::sha256_bytes(reinterpret_cast<const uint8_t*>(v448), 56u);
        FACE2_CHECK(d_v448 == hex_to_digest("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));

        const char* v896 =
            "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
            "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
        const auto d_v896 = detail::sha256_bytes(reinterpret_cast<const uint8_t*>(v896), 112u);
        FACE2_CHECK(d_v896 == hex_to_digest("cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"));

        std::vector<uint8_t> million_a(1000000u, static_cast<uint8_t>('a'));
        const auto d_1m = detail::sha256_bytes(million_a.data(), million_a.size());
        FACE2_CHECK(d_1m == hex_to_digest("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
    }

    // 2. Boundary lengths + spool block sizes across unaligned pointer offsets (+0, +1, +3, +7).
    const size_t lengths[] = {
        0u, 1u, 55u, 56u, 63u, 64u, 65u, 127u, 128u,
        255u * 5120u * 2u,
        256u * 5120u * 2u,
        257u * 5120u * 2u
    };
    const size_t offsets[] = {0u, 1u, 3u, 7u};
    const size_t max_len = 257u * 5120u * 2u;
    std::vector<uint8_t> backing(max_len + 16u);
    for (size_t i = 0u; i < backing.size(); ++i) {
        backing[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 7));
    }

    for (size_t off : offsets) {
        for (size_t len : lengths) {
            const uint8_t* ptr = backing.data() + off;
            const auto got = detail::sha256_bytes(ptr, len);
            const auto exp_portable = reference_portable_sha256(ptr, len);
            FACE2_CHECK(got == exp_portable);
        }
    }

    // Independently established expected digests for large unaligned spool block inputs.
    struct IndependentVector {
        size_t off;
        size_t len;
        const char* hex;
    } indep[] = {
        {0u, 255u * 5120u * 2u, "3d1c2c9492aedea2812384ba5e3e4cab4507e812f8ad723519557220f25973d9"},
        {0u, 256u * 5120u * 2u, "b2ed64df8079ce41b4e991dea8f3c2e4d0b42f007b10e13376db26cd623f82d4"},
        {0u, 257u * 5120u * 2u, "8195b42867c31e161417ac6a26414677fbd5676a966aef100b67c6089b2e7ba3"},
        {1u, 255u * 5120u * 2u, "b40763861fd8bd5641a8c5be7ca61495f52447062154c721ee0d6875fb6fe85c"},
        {1u, 256u * 5120u * 2u, "d3ce3c1366b220231c33844f7dc4c985c03f7e6b2bab545926f4433a97f3fa23"},
        {1u, 257u * 5120u * 2u, "385fa861232efcdfdb677a06ebd97b8add0231f95608cf92d925009e69b8aed3"},
        {3u, 255u * 5120u * 2u, "dc48fbfbb48ed4484b44b3b2bf80e06e53826a1f27063c411692b3d18215d327"},
        {3u, 256u * 5120u * 2u, "a23934c829b9d26565e63ece4a29f84fb4fc5883fb9ef6f223c8d933545bcf7c"},
        {3u, 257u * 5120u * 2u, "ca250708ef126e116b34cd299d018dd888a385c75bc566c548a682529e9d0b3b"},
        {7u, 255u * 5120u * 2u, "7b957054cede54f8f969ec3a5bde5b7a3ce6ef5d92419d9aa1a8b087975c2172"},
        {7u, 256u * 5120u * 2u, "0cedceeb8843858b3d212355317fd091c46fdea84fd9d2e47e4e91dae9ebc41b"},
        {7u, 257u * 5120u * 2u, "316113d8fea05a413c818a6cd2d123dc9c7046d75cb098120801e64856f86498"},
    };
    for (const auto& iv : indep) {
        FACE2_CHECK(detail::sha256_bytes(backing.data() + iv.off, iv.len) == hex_to_digest(iv.hex));
    }
    std::printf("[PASS] test_sha256_differential_and_unaligned (P0-2, arm_accel=%d)\n",
                ds41::sha256::accelerated() ? 1 : 0);
}

// ----------------------------------------------------------------------------
// 8. P0-3: Persistent bounded I/O pool, 2x2.5MiB double-buffered pipeline,
//    DS41_IMG_SPOOL_IO_THREADS clamping, shutdown drain/detach, cancel & bounds,
//    cross-generation corrupt isolation (HIGH-02), cancel-vs-done priority (MEDIUM-05)
// ----------------------------------------------------------------------------
void test_persistent_io_pool_and_double_buffer_pipeline() {
    // MEDIUM-03: Pin DS41_IMG_SPOOL_IO_THREADS=4 with RAII ScopedEnvVar so host env never affects tests.
    ScopedEnvVar pin_default_threads("DS41_IMG_SPOOL_IO_THREADS", "4");

    // Verify DS41_IMG_SPOOL_IO_THREADS env clamping [1, 16] and worker spawn fail safety.
    {
        const std::string dir_env = make_temp_dir("p03_env");
        {
            ScopedEnvVar env_hi("DS41_IMG_SPOOL_IO_THREADS", "99");
            DiskImageSpool sp_hi;
            FACE2_CHECK(sp_hi.init(dir_env, 16ULL << 20));
            FACE2_CHECK(sp_hi.io_worker_threads_created() == DiskImageSpool::kMaxIoThreads);
            sp_hi.shutdown();
        }
        {
            ScopedEnvVar env_lo("DS41_IMG_SPOOL_IO_THREADS", "0");
            DiskImageSpool sp_lo;
            FACE2_CHECK(sp_lo.init(dir_env, 16ULL << 20));
            FACE2_CHECK(sp_lo.io_worker_threads_created() == DiskImageSpool::kMinIoThreads);
            sp_lo.shutdown();
        }
        {
            ScopedEnvVar env_bad("DS41_IMG_SPOOL_IO_THREADS", "invalid");
            DiskImageSpool sp_def;
            sp_def.set_test_inject_worker_spawn_fail_at(1);
            std::string serr;
            FACE2_CHECK(!sp_def.init(dir_env, 16ULL << 20, &serr));
            FACE2_CHECK(!sp_def.is_active());
            FACE2_CHECK(sp_def.io_worker_threads_created() == 1ULL);
            sp_def.set_test_inject_worker_spawn_fail_at(-1);
            FACE2_CHECK(sp_def.init(dir_env, 16ULL << 20, &serr));
            FACE2_CHECK(sp_def.io_worker_threads_created() == 1ULL + DiskImageSpool::kDefaultIoThreads);
            sp_def.shutdown();
        }
        rm_rf_dir(dir_env);
    }

    const std::string dir = make_temp_dir("p03_pool");
    const auto vis_id = make_key(0x5Au);
    const auto k1024 = make_key(0x61u);
    const auto k777 = make_key(0x62u);
    const auto pay1024 = make_pattern_rows(1024u, 321u);
    const auto pay777 = make_pattern_rows(777u, 654u);

    DiskImageSpool spool;
    std::string err;
    FACE2_CHECK(spool.init(dir, spool_disk_bytes(1024u) * 8ULL, &err));
    FACE2_CHECK(spool.io_worker_threads_created() == DiskImageSpool::kDefaultIoThreads);
    FACE2_CHECK(spool.io_jobs_executed() == 0ULL);

    ds41_spool_key_req_t reqs[2]{};
    std::memcpy(reqs[0].spool_key, k1024.data(), 32u); reqs[0].rows = 1024u;
    std::memcpy(reqs[1].spool_key, k777.data(), 32u);  reqs[1].rows = 777u;
    uint64_t bh = 0ULL;
    ds41_spool_key_res_t res[2]{};
    FACE2_CHECK(spool.acquire_batch(reqs, 2u, 1000u, nullptr, nullptr, &bh, res) == DS41_OK);
    uint64_t g1024 = 0ULL, g777 = 0ULL;
    FACE2_CHECK(spool.commit_key(bh, k1024.data(), vis_id.data(), 1024u, pay1024.data(), &g1024) == DS41_OK);
    FACE2_CHECK(spool.commit_key(bh, k777.data(), vis_id.data(), 777u, pay777.data(), &g777) == DS41_OK);

    // Sync path (no timeout/cancel): double-buffered prefetch reuses 2x2.5MiB pool buffers with zero new allocs.
    uint64_t allocs_steady = 0ULL;
    {
        std::vector<uint16_t> out(1024u * kVisionTextHidden, 0u);
        uint32_t sub = 0u;
        FACE2_CHECK(spool.read_rows_verified(k1024, g1024, vis_id, 0u, 1024u, out.data(), &sub) == DS41_OK);
        FACE2_CHECK(out == pay1024);
        FACE2_CHECK(spool.peak_live_io_buffers() <= 2u);
        allocs_steady = spool.io_buffer_allocations();
        FACE2_CHECK(allocs_steady >= 1ULL && allocs_steady <= 2ULL);

        // Second multi-block read MUST reuse cached 2x2.5MiB buffers with ZERO additional heap allocations!
        std::fill(out.begin(), out.end(), 0u);
        FACE2_CHECK(spool.read_rows_verified(k1024, g1024, vis_id, 0u, 1024u, out.data(), &sub) == DS41_OK);
        FACE2_CHECK(out == pay1024);
        FACE2_CHECK(spool.io_buffer_allocations() == allocs_steady);
    }

    // LOW-03: Deterministic proof of real double-buffered prefetch & SHA-256 verification overlap.
    // Block 1 pread stays trapped in the worker pool while block 0 SHA-256 verification starts AND finishes!
    auto never_cancel = []() noexcept -> bool { return false; };
    {
        std::atomic<bool> pre_sync_ok{false};
        std::atomic<bool> overlap_sync_observed{false};
        // Wave 3 Face C (HIGH-1): default io_timeout_ms=0 normalizes to 5000ms bounded async I/O,
        // so block 0 also uses the worker pool -> skip_count=1u traps block 1 prefetch during block 0 SHA-256.
        spool.set_test_read_barrier(1u, /*skip_count=*/1u);
        spool.set_test_pre_verify_hook([&](uint32_t blk_idx) {
            if (blk_idx == 0u) {
                FACE2_CHECK(spool.wait_test_read_barrier_entered(1u, 5000u));
                FACE2_CHECK(spool.outstanding_io_jobs() == 1u);
                FACE2_CHECK(spool.live_io_buffers() == 2u);
                pre_sync_ok.store(true, std::memory_order_release);
            }
        });
        spool.set_test_post_verify_hook([&](uint32_t blk_idx) {
            if (blk_idx == 0u) {
                FACE2_CHECK(pre_sync_ok.load(std::memory_order_acquire));
                FACE2_CHECK(spool.test_read_barrier_entered() == 1u);
                FACE2_CHECK(spool.outstanding_io_jobs() == 1u);
                FACE2_CHECK(spool.live_io_buffers() == 2u);
                overlap_sync_observed.store(true, std::memory_order_release);
                spool.release_test_read_barrier();
            }
        });
        std::vector<uint16_t> out(512u * kVisionTextHidden, 0u);
        uint32_t sub = 0u;
        FACE2_CHECK(spool.read_rows_verified(k1024, g1024, vis_id, 0u, 512u, out.data(), &sub) == DS41_OK);
        FACE2_CHECK(overlap_sync_observed.load(std::memory_order_acquire));
        FACE2_CHECK(std::memcmp(out.data(), pay1024.data(), 512u * kVisionTextHidden * sizeof(uint16_t)) == 0);
        FACE2_CHECK(spool.wait_io_idle_for_test(5000u));

        // Async path overlap: skip block 0 pread, trap block 1 pread throughout entire block 0 SHA-256 verify.
        std::atomic<bool> pre_async_ok{false};
        std::atomic<bool> overlap_async_observed{false};
        spool.set_test_read_barrier(1u, /*skip_count=*/1u);
        spool.set_test_pre_verify_hook([&](uint32_t blk_idx) {
            if (blk_idx == 0u) {
                FACE2_CHECK(spool.wait_test_read_barrier_entered(1u, 5000u));
                FACE2_CHECK(spool.outstanding_io_jobs() == 1u);
                FACE2_CHECK(spool.live_io_buffers() == 2u);
                pre_async_ok.store(true, std::memory_order_release);
            }
        });
        spool.set_test_post_verify_hook([&](uint32_t blk_idx) {
            if (blk_idx == 0u) {
                FACE2_CHECK(pre_async_ok.load(std::memory_order_acquire));
                FACE2_CHECK(spool.test_read_barrier_entered() == 1u);
                FACE2_CHECK(spool.outstanding_io_jobs() == 1u);
                FACE2_CHECK(spool.live_io_buffers() == 2u);
                overlap_async_observed.store(true, std::memory_order_release);
                spool.release_test_read_barrier();
            }
        });
        std::fill(out.begin(), out.end(), 0u);
        FACE2_CHECK(spool.read_rows_verified(k1024, g1024, vis_id, 0u, 512u, out.data(), &sub, 5000u, never_cancel) == DS41_OK);
        FACE2_CHECK(overlap_async_observed.load(std::memory_order_acquire));
        FACE2_CHECK(std::memcmp(out.data(), pay1024.data(), 512u * kVisionTextHidden * sizeof(uint16_t)) == 0);
        spool.set_test_pre_verify_hook({});
        spool.set_test_post_verify_hook({});
        FACE2_CHECK(spool.wait_io_idle_for_test(5000u));
        FACE2_CHECK(spool.io_buffer_allocations() == allocs_steady);
    }

    // Partial cross-block reads with cancel callback (exercises persistent pool + double buffer).
    struct SliceCase {
        uint32_t lo;
        uint32_t hi;
        bool use_777;
    } cases[] = {
        {200u, 800u, false},
        {255u, 257u, false},
        {512u, 1024u, false},
        {0u, 1024u, false},
        {250u, 777u, true},
        {0u, 777u, true},
        {767u, 777u, true},
    };
    for (int round = 0; round < 4; ++round) {
        for (const auto& sc : cases) {
            const uint32_t cnt = sc.hi - sc.lo;
            std::vector<uint16_t> out(static_cast<size_t>(cnt) * kVisionTextHidden, 0u);
            uint32_t sub = 0u;
            const auto& k = sc.use_777 ? k777 : k1024;
            const uint64_t g = sc.use_777 ? g777 : g1024;
            const auto& ref = sc.use_777 ? pay777 : pay1024;
            FACE2_CHECK(spool.read_rows_verified(k, g, vis_id, sc.lo, sc.hi, out.data(), &sub, 5000u, never_cancel) == DS41_OK);
            FACE2_CHECK(sub == 0u);
            FACE2_CHECK(std::memcmp(out.data(), ref.data() + static_cast<size_t>(sc.lo) * kVisionTextHidden,
                                    static_cast<size_t>(cnt) * kVisionTextHidden * sizeof(uint16_t)) == 0);
        }
    }
    FACE2_CHECK(spool.io_worker_threads_created() == DiskImageSpool::kDefaultIoThreads);
    FACE2_CHECK(spool.io_jobs_executed() > 50ULL);
    FACE2_CHECK(spool.wait_io_idle_for_test(5000u));
    FACE2_CHECK(spool.outstanding_io_jobs() == 0u);
    FACE2_CHECK(spool.io_buffer_allocations() == allocs_steady);

    // Deterministic barrier-driven mid-read cancel (zero brittle sleep/timing assertions): healthy file survives.
    {
        spool.set_test_read_barrier(1u, /*skip_count=*/0u);
        std::atomic<bool> cancel_flag{false};
        std::vector<uint16_t> out(1024u * kVisionTextHidden, 0u);
        uint32_t sub = 0u;
        ds41_status_t rc = DS41_OK;
        std::thread reader([&]() {
            rc = spool.read_rows_verified(
                k1024, g1024, vis_id, 0u, 1024u, out.data(), &sub, 5000u,
                [&]() noexcept { return cancel_flag.load(std::memory_order_acquire); });
        });
        FACE2_CHECK(spool.wait_test_read_barrier_entered(1u, 5000u));
        cancel_flag.store(true, std::memory_order_release);
        reader.join();
        FACE2_CHECK(rc == DS41_ERR_CANCELLED);
        spool.release_test_read_barrier();
        FACE2_CHECK(spool.wait_io_idle_for_test(5000u));
        FACE2_CHECK(spool.outstanding_io_jobs() == 0u);
        FACE2_CHECK(spool.read_rows_verified(k1024, g1024, vis_id, 0u, 1024u, out.data(), &sub, 5000u, never_cancel) == DS41_OK);
        FACE2_CHECK(out == pay1024);
    }

    // Deterministic barrier-driven timeout: returns IO_TIMEOUT cleanly, orphaned job releases slot, file survives.
    {
        spool.set_test_read_barrier(1u, /*skip_count=*/0u);
        std::vector<uint16_t> out(512u * kVisionTextHidden, 0u);
        uint32_t sub = 0u;
        const ds41_status_t rc = spool.read_rows_verified(
            k1024, g1024, vis_id, 0u, 512u, out.data(), &sub, 25u, never_cancel);
        FACE2_CHECK(rc == DS41_ERR_INTERNAL && sub == DS41_FAULT_VIS_IO_TIMEOUT);
        spool.release_test_read_barrier();
        FACE2_CHECK(spool.wait_io_idle_for_test(5000u));
        FACE2_CHECK(spool.outstanding_io_jobs() == 0u);
        FACE2_CHECK(spool.read_rows_verified(k1024, g1024, vis_id, 0u, 512u, out.data(), &sub, 5000u, never_cancel) == DS41_OK);
        FACE2_CHECK(std::memcmp(out.data(), pay1024.data(), 512u * kVisionTextHidden * sizeof(uint16_t)) == 0);
    }

    // MEDIUM-01: True one-shot cancel callback returning true OR throwing concurrently with
    // block-0 pread publishing job->done MUST win in await_io_job_locked!
    {
        FACE2_CHECK(spool.wait_io_idle_for_test(5000u));
        std::vector<uint16_t> out(256u * kVisionTextHidden, 0u);
        uint32_t sub = 0u;

        auto run_one_shot_cancel = [&](bool throw_on_cancel) {
            std::mutex done_mu;
            std::condition_variable done_cv;
            bool pread_done_published = false;
            std::atomic<bool> one_shot_fired{false};

            spool.set_test_read_barrier(1u, /*skip_count=*/0u);
            spool.set_test_post_done_hook([&]() {
                {
                    std::lock_guard<std::mutex> dlk(done_mu);
                    pread_done_published = true;
                }
                done_cv.notify_all();
            });

            const ds41_status_t rc = spool.read_rows_verified(
                k1024, g1024, vis_id, 0u, 256u, out.data(), &sub, 5000u,
                [&]() -> bool {
                    if (spool.test_read_barrier_entered() == 0u) return false;
                    if (one_shot_fired.exchange(true, std::memory_order_acq_rel)) return false;
                    // Inside await_io_job_locked for block 0 pread: release worker and wait until
                    // job->done == true & job->cv.notify_all() has been published, then cancel once!
                    spool.release_test_read_barrier();
                    std::unique_lock<std::mutex> dlk(done_mu);
                    FACE2_CHECK(done_cv.wait_for(dlk, std::chrono::milliseconds(5000),
                                                 [&]() { return pread_done_published; }));
                    if (throw_on_cancel) {
                        throw std::runtime_error("one-shot cancel exception");
                    }
                    return true;
                });
            FACE2_CHECK(one_shot_fired.load(std::memory_order_acquire));
            FACE2_CHECK(rc == DS41_ERR_CANCELLED);
            spool.set_test_post_done_hook({});
            spool.release_test_read_barrier();
            FACE2_CHECK(spool.wait_io_idle_for_test(5000u));
        };

        run_one_shot_cancel(/*throw_on_cancel=*/false);
        run_one_shot_cancel(/*throw_on_cancel=*/true);
    }

    // Injected I/O exhaustion & enqueue alloc fail preserve healthy file.
    {
        spool.set_test_inject_io_exhausted(true);
        std::vector<uint16_t> out(256u * kVisionTextHidden, 0u);
        uint32_t sub = 0u;
        FACE2_CHECK(spool.read_rows_verified(k1024, g1024, vis_id, 0u, 256u, out.data(), &sub, 1000u, never_cancel) == DS41_ERR_OOM_FLOOR);
        FACE2_CHECK(sub == DS41_FAULT_VIS_OOM);
        spool.set_test_inject_io_exhausted(false);

        spool.set_test_inject_enqueue_alloc_fail(true);
        FACE2_CHECK(spool.read_rows_verified(k1024, g1024, vis_id, 0u, 256u, out.data(), &sub, 1000u, never_cancel) == DS41_ERR_OOM_FLOOR);
        spool.set_test_inject_enqueue_alloc_fail(false);

        FACE2_CHECK(spool.read_rows_verified(k1024, g1024, vis_id, 0u, 256u, out.data(), &sub, 1000u, never_cancel) == DS41_OK);
    }

    // High-concurrency multi-threaded read_rows_verified stress test.
    {
        constexpr int kThreads = 8;
        std::vector<std::thread> readers;
        readers.reserve(kThreads);
        for (int tid = 0; tid < kThreads; ++tid) {
            readers.emplace_back([&, tid]() {
                for (int iter = 0; iter < 16; ++iter) {
                    const bool use777 = ((tid + iter) % 2) != 0;
                    const uint32_t lo = use777 ? 200u : 128u;
                    const uint32_t hi = use777 ? 777u : 900u;
                    const uint32_t cnt = hi - lo;
                    std::vector<uint16_t> out(static_cast<size_t>(cnt) * kVisionTextHidden, 0u);
                    uint32_t sub = 0u;
                    const auto& k = use777 ? k777 : k1024;
                    const uint64_t g = use777 ? g777 : g1024;
                    const auto& ref = use777 ? pay777 : pay1024;
                    FACE2_CHECK(spool.read_rows_verified(
                        k, g, vis_id, lo, hi, out.data(), &sub, 5000u, never_cancel) == DS41_OK);
                    FACE2_CHECK(std::memcmp(out.data(), ref.data() + static_cast<size_t>(lo) * kVisionTextHidden,
                                            static_cast<size_t>(cnt) * kVisionTextHidden * sizeof(uint16_t)) == 0);
                }
            });
        }
        for (auto& t : readers) t.join();
        FACE2_CHECK(spool.wait_io_idle_for_test(5000u));
        FACE2_CHECK(spool.outstanding_io_jobs() == 0u);
        FACE2_CHECK(spool.live_io_buffers() == 0u);
        FACE2_CHECK(spool.peak_live_io_buffers() <= DiskImageSpool::kMaxLiveBuffers);
        FACE2_CHECK(spool.io_worker_threads_created() == DiskImageSpool::kDefaultIoThreads);
    }

    // L3: Deterministic worker barrier around payload write — start competing read BEFORE releasing orphan.
    {
        spool.set_test_read_barrier(1u);
        std::atomic<bool> cancel_orphan{false};
        std::vector<uint16_t> out_orphan(256u * kVisionTextHidden, 0xA5A5u);
        uint32_t sub_orphan = 0u;
        std::thread th_orphan([&]() {
            const ds41_status_t rc = spool.read_rows_verified(
                k1024, g1024, vis_id, 0u, 256u, out_orphan.data(), &sub_orphan, 5000u,
                [&]() noexcept { return cancel_orphan.load(std::memory_order_acquire); });
            FACE2_CHECK(rc == DS41_ERR_CANCELLED);
        });
        FACE2_CHECK(spool.wait_test_read_barrier_entered(1u, 5000u));
        FACE2_CHECK(spool.test_read_barrier_entered() == 1u);
        cancel_orphan.store(true, std::memory_order_release);
        th_orphan.join();

        FACE2_CHECK(spool.outstanding_io_jobs() == 1u);
        FACE2_CHECK(spool.live_io_buffers() == 1u);
        std::vector<uint16_t> out_live(777u * kVisionTextHidden, 0u);
        uint32_t sub_live = 0u;
        FACE2_CHECK(spool.read_rows_verified(
            k777, g777, vis_id, 0u, 777u, out_live.data(), &sub_live, 5000u, never_cancel) == DS41_OK);
        FACE2_CHECK(out_live == pay777);

        spool.release_test_read_barrier();
        FACE2_CHECK(spool.wait_io_idle_for_test(5000u));
        FACE2_CHECK(spool.outstanding_io_jobs() == 0u);
        FACE2_CHECK(spool.live_io_buffers() == 0u);
        for (uint16_t v : out_orphan) FACE2_CHECK(v == 0xA5A5u);
    }

    // L4: 16 synchronized concurrent readers saturate kMaxPendingIoJobs=8 & kMaxLiveBuffers=8.
    {
        spool.reset_test_peak_io_counters();
        spool.set_test_read_barrier(8u);
        spool.set_test_post_header_barrier(8u);
        constexpr int kAdmitted = 8;
        constexpr int kOversub = 8;
        std::atomic<bool> cancel_admitted{false};
        std::atomic<int> ok_cnt{0};
        std::atomic<int> oom_cnt{0};
        std::atomic<int> cancel_cnt{0};
        std::atomic<int> other_cnt{0};
        std::vector<std::thread> admitted_threads;
        admitted_threads.reserve(kAdmitted);
        for (int i = 0; i < kAdmitted; ++i) {
            admitted_threads.emplace_back([&]() {
                std::vector<uint16_t> out(256u * kVisionTextHidden, 0u);
                uint32_t sub = 0u;
                const ds41_status_t rc = spool.read_rows_verified(
                    k1024, g1024, vis_id, 0u, 256u, out.data(), &sub, 5000u,
                    [&]() noexcept { return cancel_admitted.load(std::memory_order_acquire); });
                if (rc == DS41_OK) ok_cnt.fetch_add(1, std::memory_order_relaxed);
                else if (rc == DS41_ERR_OOM_FLOOR && sub == DS41_FAULT_VIS_OOM) oom_cnt.fetch_add(1, std::memory_order_relaxed);
                else if (rc == DS41_ERR_CANCELLED) cancel_cnt.fetch_add(1, std::memory_order_relaxed);
                else other_cnt.fetch_add(1, std::memory_order_relaxed);
            });
        }
        FACE2_CHECK(spool.wait_test_read_barrier_entered(4u, 5000u));
        FACE2_CHECK(spool.wait_io_counts_for_test(
            DiskImageSpool::kMaxPendingIoJobs, 4u, DiskImageSpool::kMaxLiveBuffers, 5000u));
        FACE2_CHECK(spool.test_read_barrier_entered() == 4u);
        FACE2_CHECK(spool.outstanding_io_jobs() == DiskImageSpool::kMaxPendingIoJobs);
        FACE2_CHECK(spool.live_io_buffers() == DiskImageSpool::kMaxLiveBuffers);
        FACE2_CHECK(spool.queued_io_jobs() == 4u);

        std::vector<std::thread> oversub_threads;
        oversub_threads.reserve(kOversub);
        for (int i = 0; i < kOversub; ++i) {
            oversub_threads.emplace_back([&]() {
                std::vector<uint16_t> out(256u * kVisionTextHidden, 0u);
                uint32_t sub = 0u;
                const ds41_status_t rc = spool.read_rows_verified(
                    k1024, g1024, vis_id, 0u, 256u, out.data(), &sub, 5000u, never_cancel);
                if (rc == DS41_OK) ok_cnt.fetch_add(1, std::memory_order_relaxed);
                else if (rc == DS41_ERR_OOM_FLOOR && sub == DS41_FAULT_VIS_OOM) oom_cnt.fetch_add(1, std::memory_order_relaxed);
                else if (rc == DS41_ERR_CANCELLED) cancel_cnt.fetch_add(1, std::memory_order_relaxed);
                else other_cnt.fetch_add(1, std::memory_order_relaxed);
            });
        }
        for (auto& t : oversub_threads) t.join();
        FACE2_CHECK(oom_cnt.load() == kOversub);
        FACE2_CHECK(spool.peak_outstanding_io_jobs() == DiskImageSpool::kMaxPendingIoJobs);
        FACE2_CHECK(spool.peak_live_io_buffers() == DiskImageSpool::kMaxLiveBuffers);

        cancel_admitted.store(true, std::memory_order_release);
        for (auto& t : admitted_threads) t.join();
        spool.set_test_post_header_barrier(0u);
        spool.release_test_read_barrier();
        FACE2_CHECK(cancel_cnt.load() == kAdmitted);
        FACE2_CHECK(ok_cnt.load() == 0);
        FACE2_CHECK(other_cnt.load() == 0);
        FACE2_CHECK(spool.wait_io_idle_for_test(5000u));
        FACE2_CHECK(spool.outstanding_io_jobs() == 0u);
        FACE2_CHECK(spool.live_io_buffers() == 0u);
        std::vector<uint16_t> out_rec(1024u * kVisionTextHidden, 0u);
        uint32_t sub_rec = 0u;
        FACE2_CHECK(spool.read_rows_verified(
            k1024, g1024, vis_id, 0u, 1024u, out_rec.data(), &sub_rec, 5000u, never_cancel) == DS41_OK);
        FACE2_CHECK(out_rec == pay1024);
    }

    // Flip 1 bit in middle block (block 1) of k1024 during multi-block read -> exact reject + drop.
    {
        const std::string p = spool.vsp_path_for(k1024, g1024);
        const int fd = ::open(p.c_str(), O_RDWR);
        FACE2_CHECK(fd >= 0);
        const off_t blk1_off = static_cast<off_t>(spool_header_bytes(1024u)) +
                               static_cast<off_t>(256u * kVisionTextHidden * sizeof(uint16_t)) + 123;
        uint8_t byte_val = 0u;
        FACE2_CHECK(::pread(fd, &byte_val, 1u, blk1_off) == 1);
        byte_val ^= 0x01u;
        FACE2_CHECK(::pwrite(fd, &byte_val, 1u, blk1_off) == 1);
        ::close(fd);

        std::vector<uint16_t> out(1024u * kVisionTextHidden, 0u);
        uint32_t sub = 0u;
        FACE2_CHECK(spool.read_rows_verified(
            k1024, g1024, vis_id, 0u, 1024u, out.data(), &sub, 5000u, never_cancel) == DS41_ERR_INTERNAL);
        FACE2_CHECK(sub == DS41_FAULT_VIS_SPOOL_CORRUPT);
    }

    // Deterministic shutdown() drain of queued jobs + slow-worker detach without blocking or UAF.
    // Note: release_test_read_barrier() is called ONLY AFTER shutdown() returns, proving shutdown()
    // does NOT deadlock on the 4 slow workers blocked in the barrier.
    {
        spool.set_test_shutdown_drain_wait_ms(20u);
        spool.set_test_read_barrier(4u);
        spool.set_test_post_header_barrier(8u);
        constexpr int kQReaders = 8;
        std::atomic<int> cancelled_cnt{0};
        std::vector<std::thread> qthreads;
        qthreads.reserve(kQReaders);
        for (int i = 0; i < kQReaders; ++i) {
            qthreads.emplace_back([&]() {
                std::vector<uint16_t> out(256u * kVisionTextHidden, 0u);
                uint32_t sub = 0u;
                // No deadline (io_timeout_ms = 0) + never_cancel: relies on pool->stop wakeup (HIGH-02)!
                const ds41_status_t rc = spool.read_rows_verified(
                    k777, g777, vis_id, 0u, 256u, out.data(), &sub, 0u, never_cancel);
                if (rc == DS41_ERR_CANCELLED) cancelled_cnt.fetch_add(1, std::memory_order_relaxed);
            });
        }
        FACE2_CHECK(spool.wait_test_read_barrier_entered(4u, 5000u));
        FACE2_CHECK(spool.wait_io_counts_for_test(8u, 4u, 0u, 5000u));
        FACE2_CHECK(spool.test_read_barrier_entered() == 4u);
        FACE2_CHECK(spool.queued_io_jobs() == 4u);

        spool.shutdown();
        FACE2_CHECK(spool.queued_io_jobs() == 0u);
        for (auto& t : qthreads) t.join();
        FACE2_CHECK(cancelled_cnt.load() == kQReaders);

        spool.set_test_post_header_barrier(0u);
        spool.release_test_read_barrier();
    }

    rm_rf_dir(dir);
    std::printf("[PASS] test_persistent_io_pool_and_double_buffer_pipeline (P0-3/MEDIUM-03/MEDIUM-05/LOW-03)\n");
}

// ----------------------------------------------------------------------------
// 9. HIGH-02: Cross-generation read_rows_verified isolation + SpoolPerfStats
//    on commit_key & read_rows_verified
// ----------------------------------------------------------------------------
void test_high02_cross_gen_isolation_and_perf_stats() {
    ScopedEnvVar pin_default_threads("DS41_IMG_SPOOL_IO_THREADS", "4");
    auto never_cancel = []() noexcept -> bool { return false; };

    // Part A (HIGH-02):
    //   1) Slow read with no deadline (io_timeout_ms=0) blocked in pool wakes immediately on shutdown().
    //   2) Stale read paused right before SHA-256 verification of a corrupt block in gen 1 MUST NOT
    //      drop the healthy (K, gen=1) file installed after shutdown() + init(new_dir)!
    {
        const std::string dir1 = make_temp_dir("h02_g1");
        const std::string dir2 = make_temp_dir("h02_g2");
        const auto vis_id = make_key(0x71u);
        const auto k = make_key(0x72u);
        const uint32_t rows = 256u;
        const auto pay1 = make_pattern_rows(rows, 101u);
        const auto pay2 = make_pattern_rows(rows, 202u);

        DiskImageSpool spool;
        std::string err;
        FACE2_CHECK(spool.init(dir1, spool_disk_bytes(rows) * 4ULL, &err));

        ds41_spool_key_req_t req{};
        std::memcpy(req.spool_key, k.data(), 32u);
        req.rows = rows;
        uint64_t bh1 = 0ULL;
        ds41_spool_key_res_t res1{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh1, &res1) == DS41_OK);
        uint64_t g1 = 0ULL;
        FACE2_CHECK(spool.commit_key(bh1, k.data(), vis_id.data(), rows, pay1.data(), &g1) == DS41_OK);
        FACE2_CHECK(g1 > 0ULL);
        spool.release_batch(bh1);

        // Sub-case 1: Unbounded slow read wakes immediately when shutdown() stops the pool, then init(dir2) succeeds.
        spool.set_test_read_barrier(1u);
        std::vector<uint16_t> out_slow(rows * kVisionTextHidden, 0u);
        uint32_t sub_slow = 0u;
        ds41_status_t rc_slow = DS41_OK;
        std::thread th_slow([&]() {
            rc_slow = spool.read_rows_verified(
                k, g1, vis_id, 0u, rows, out_slow.data(), &sub_slow, /*io_timeout_ms=*/0u, never_cancel);
        });
        FACE2_CHECK(spool.wait_test_read_barrier_entered(1u, 5000u));
        spool.shutdown();
        // th_slow MUST exit immediately even before release_test_read_barrier()!
        th_slow.join();
        FACE2_CHECK(rc_slow == DS41_ERR_CANCELLED);
        spool.release_test_read_barrier();

        // Re-init on dir1, acquire the new runtime file_gen for recovered K, and corrupt payload byte on disk.
        FACE2_CHECK(spool.init(dir1, spool_disk_bytes(rows) * 4ULL, &err));
        uint64_t bh_re = 0ULL;
        ds41_spool_key_res_t res_re{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh_re, &res_re) == DS41_OK);
        FACE2_CHECK(res_re.state == DS41_SPOOL_KEY_HIT_PINNED);
        const uint64_t g1_re = res_re.file_gen;
        FACE2_CHECK(g1_re > g1);
        spool.release_batch(bh_re);
        {
            const std::string p1 = spool.vsp_path_for(k, g1_re);
            const int fd = ::open(p1.c_str(), O_RDWR);
            FACE2_CHECK(fd >= 0);
            const off_t pay_off = static_cast<off_t>(spool_header_bytes(rows)) + 64;
            uint8_t bval = 0u;
            FACE2_CHECK(::pread(fd, &bval, 1u, pay_off) == 1);
            bval ^= 0x5Au;
            FACE2_CHECK(::pwrite(fd, &bval, 1u, pay_off) == 1);
            ::close(fd);
        }

        // Sub-case 2: Old reader reads corrupt block 0, pauses right before SHA-256 verify;
        // main thread calls shutdown() + init(dir2) with healthy K; then releases old reader.
        std::mutex hook_mu;
        std::condition_variable hook_cv;
        bool old_paused = false;
        bool release_old = false;
        spool.set_test_pre_verify_hook([&](uint32_t) {
            std::unique_lock<std::mutex> hlk(hook_mu);
            old_paused = true;
            hook_cv.notify_all();
            hook_cv.wait(hlk, [&]() { return release_old; });
        });

        std::vector<uint16_t> out_stale(rows * kVisionTextHidden, 0u);
        uint32_t sub_stale = 0u;
        ds41_status_t rc_stale = DS41_OK;
        std::thread th_stale([&]() {
            rc_stale = spool.read_rows_verified(
                k, g1_re, vis_id, 0u, rows, out_stale.data(), &sub_stale, 0u, {});
        });

        {
            std::unique_lock<std::mutex> hlk(hook_mu);
            FACE2_CHECK(hook_cv.wait_for(hlk, std::chrono::milliseconds(5000), [&]() { return old_paused; }));
        }

        // Shutdown gen 1 and init gen 2 (dir2) with same key K: runtime file_gen strictly advances!
        spool.shutdown();
        spool.set_test_pre_verify_hook({});
        FACE2_CHECK(spool.init(dir2, spool_disk_bytes(rows) * 4ULL, &err));
        uint64_t bh2 = 0ULL;
        ds41_spool_key_res_t res2{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh2, &res2) == DS41_OK);
        FACE2_CHECK(res2.state == DS41_SPOOL_KEY_WRITER_OWNED);
        uint64_t g2 = 0ULL;
        FACE2_CHECK(spool.commit_key(bh2, k.data(), vis_id.data(), rows, pay2.data(), &g2) == DS41_OK);
        FACE2_CHECK(g2 > g1_re);
        spool.release_batch(bh2);

        // Release old reader to detect corruption and call drop_corrupt_if_gen().
        {
            std::lock_guard<std::mutex> hlk(hook_mu);
            release_old = true;
        }
        hook_cv.notify_all();
        th_stale.join();

        FACE2_CHECK(rc_stale == DS41_ERR_NOT_FOUND);
        FACE2_CHECK(spool.stats().corrupt_drops_total == 0ULL);

        // New lifecycle's healthy (K, gen=1) MUST be 100% intact and readable!
        std::vector<uint16_t> out_new(rows * kVisionTextHidden, 0u);
        uint32_t sub_new = 0u;
        FACE2_CHECK(spool.read_rows_verified(
            k, g2, vis_id, 0u, rows, out_new.data(), &sub_new, 5000u, never_cancel) == DS41_OK);
        FACE2_CHECK(out_new == pay2);

        spool.shutdown();
        rm_rf_dir(dir1);
        rm_rf_dir(dir2);
    }

    // Part B: Verify SpoolPerfStats telemetry on commit_key & read_rows_verified and monotonicity across init().
    {
        const std::string dir = make_temp_dir("perf_stats");
        const auto vis_id = make_key(0x7Eu);
        constexpr size_t kN = 4u;
        const uint32_t rows = 300u; // 2 blocks per image (256 + 44)

        DiskImageSpool spool;
        std::string err;
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * (kN + 4u), &err));

        std::vector<std::array<uint8_t, 32>> keys(kN);
        std::vector<std::vector<uint16_t>> payloads(kN);
        std::vector<ds41_spool_key_req_t> reqs(kN);
        for (size_t i = 0u; i < kN; ++i) {
            keys[i] = make_key(static_cast<uint8_t>(0x80u + i));
            payloads[i] = make_pattern_rows(rows, static_cast<uint16_t>(900u + i));
            std::memcpy(reqs[i].spool_key, keys[i].data(), 32u);
            reqs[i].rows = rows;
        }
        uint64_t bh = 0ULL;
        std::vector<ds41_spool_key_res_t> res(kN);
        FACE2_CHECK(spool.acquire_batch(reqs.data(), kN, 1000u, nullptr, nullptr, &bh, res.data()) == DS41_OK);

        std::vector<uint64_t> fgens(kN, 0ULL);
        for (size_t i = 0u; i < kN; ++i) {
            FACE2_CHECK(spool.commit_key(bh, keys[i].data(), vis_id.data(), rows, payloads[i].data(), &fgens[i]) == DS41_OK);
            FACE2_CHECK(fgens[i] > 0ULL);
        }
        spool.release_batch(bh);

        for (size_t i = 0u; i < kN; ++i) {
            std::vector<uint16_t> out(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
            uint32_t sub = 0u;
            FACE2_CHECK(spool.read_rows_verified(
                keys[i], fgens[i], vis_id, 0u, rows, out.data(), &sub, 5000u, never_cancel) == DS41_OK);
            FACE2_CHECK(out == payloads[i]);
        }

        const SpoolPerfStats ps = spool.perf_stats();
        const uint64_t expected_bytes = static_cast<uint64_t>(kN) * rows * ds41::vision_tx::kVisionRowBytesBf16;
        FACE2_CHECK(ps.commit_calls == kN);
        FACE2_CHECK(ps.commit_keys == kN);
        FACE2_CHECK(ps.commit_bytes == expected_bytes);
        FACE2_CHECK(ps.commit_sha_ns_total > 0ULL);
        FACE2_CHECK(ps.commit_io_ns_total > 0ULL);
        FACE2_CHECK(ps.dir_fsync_count == kN);
        FACE2_CHECK(ps.dir_fsync_ns_total > 0ULL);
        FACE2_CHECK(ps.read_calls == kN);
        FACE2_CHECK(ps.read_bytes == expected_bytes);
        FACE2_CHECK(ps.blocks_verified == kN * 2ULL);
        FACE2_CHECK(ps.read_sha_ns_total > 0ULL);
        FACE2_CHECK(ps.read_io_ns_total > 0ULL);

        // Verify SpoolPerfStats remains monotonic across shutdown() + init() restart on the same instance,
        // and recovered entries receive a strictly newer runtime file_gen > fgens[0] (HIGH-02).
        spool.shutdown();
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * (kN + 4u), &err));
        FACE2_CHECK(spool.perf_stats().commit_calls == kN);
        FACE2_CHECK(spool.perf_stats().read_calls == kN);

        std::vector<uint16_t> out(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
        uint32_t sub = 0u;
        FACE2_CHECK(spool.read_rows_verified(
            keys[0], fgens[0], vis_id, 0u, rows, out.data(), &sub, 5000u, never_cancel) == DS41_ERR_NOT_FOUND);

        uint64_t bh_reopen = 0ULL;
        ds41_spool_key_res_t res_reopen{};
        FACE2_CHECK(spool.acquire_batch(&reqs[0], 1u, 1000u, nullptr, nullptr, &bh_reopen, &res_reopen) == DS41_OK);
        FACE2_CHECK(res_reopen.state == DS41_SPOOL_KEY_HIT_PINNED);
        FACE2_CHECK(res_reopen.file_gen > fgens[0]);
        FACE2_CHECK(spool.read_rows_verified(
            keys[0], res_reopen.file_gen, vis_id, 0u, rows, out.data(), &sub, 5000u, never_cancel) == DS41_OK);
        FACE2_CHECK(out == payloads[0]);
        spool.release_batch(bh_reopen);
        FACE2_CHECK(spool.perf_stats().read_calls == kN + 1ULL);
        FACE2_CHECK(spool.perf_stats().commit_calls == kN);

        spool.shutdown();
        rm_rf_dir(dir);
    }
    std::printf("[PASS] test_high02_cross_gen_isolation_and_perf_stats (HIGH-02/LOW-01)\n");
}

// ----------------------------------------------------------------------------
// 10. R8 Zero-Issue Closure Tests:
//     - MEDIUM-02: immediate buf ownership transfer prevents 3rd buffer alloc
//     - HIGH-01: same-dir restart rejects delayed cross-gen unlink
//     - HIGH-02 + HIGH-03: shutdown waits active commit_key + serializes init/shutdown
// ----------------------------------------------------------------------------
void test_r8_lifecycle_and_buffer_ownership_closure() {
    ScopedEnvVar pin_threads("DS41_IMG_SPOOL_IO_THREADS", "4");
    auto never_cancel = []() noexcept -> bool { return false; };

    // MEDIUM-02: Even if block-0 worker stalls right after job->done + cv.notify_all()
    // (still holding item.pread_job on worker stack), single-reader steady-state
    // io_buffer_allocations() MUST remain strictly == 2 (never allocates a 3rd buffer).
    {
        const std::string dir = make_temp_dir("r8_m02");
        const auto vis_id = make_key(0xA1u);
        const auto k = make_key(0xA2u);
        const uint32_t rows = 1024u; // 4 blocks
        const auto pay = make_pattern_rows(rows, 321u);

        DiskImageSpool spool;
        std::string err;
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 4ULL, &err));

        ds41_spool_key_req_t req{};
        std::memcpy(req.spool_key, k.data(), 32u);
        req.rows = rows;
        uint64_t bh = 0ULL;
        ds41_spool_key_res_t res{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh, &res) == DS41_OK);
        uint64_t fg = 0ULL;
        FACE2_CHECK(spool.commit_key(bh, k.data(), vis_id.data(), rows, pay.data(), &fg) == DS41_OK);
        spool.release_batch(bh);

        std::mutex stall_mu;
        std::condition_variable stall_cv;
        std::atomic<bool> stalled_first_worker{false};
        bool worker_entered = false;
        bool release_worker = false;
        spool.set_test_post_done_hook([&]() {
            if (!stalled_first_worker.exchange(true, std::memory_order_acq_rel)) {
                std::unique_lock<std::mutex> wlk(stall_mu);
                worker_entered = true;
                stall_cv.notify_all();
                stall_cv.wait(wlk, [&]() { return release_worker; });
            }
        });

        std::vector<uint16_t> out(rows * kVisionTextHidden, 0u);
        uint32_t sub = 0u;
        // Explicit async block-0 path (io_timeout_ms=5000, never_cancel) verifies buffer handoff on
        // block 0 + double-buffered prefetch without allocating a 3rd buffer.
        FACE2_CHECK(spool.read_rows_verified(
            k, fg, vis_id, 0u, rows, out.data(), &sub, 5000u, never_cancel) == DS41_OK);
        FACE2_CHECK(out == pay);
        {
            std::unique_lock<std::mutex> wlk(stall_mu);
            FACE2_CHECK(stall_cv.wait_for(wlk, std::chrono::milliseconds(5000), [&]() { return worker_entered; }));
        }
        // Assert strictly == 2 BEFORE releasing the stalled block-0 worker!
        FACE2_CHECK(spool.io_buffer_allocations() == 2ULL);

        {
            std::lock_guard<std::mutex> wlk(stall_mu);
            release_worker = true;
        }
        stall_cv.notify_all();
        spool.set_test_post_done_hook({});
        FACE2_CHECK(spool.wait_io_idle_for_test(5000u));
        spool.shutdown();
        rm_rf_dir(dir);
    }

    // HIGH-01: Same-directory restart rejects delayed cross-gen unlink from old reader.
    {
        const std::string dir = make_temp_dir("r8_h01");
        const auto vis_id = make_key(0xB1u);
        const auto k = make_key(0xB2u);
        const uint32_t rows = 256u;
        const auto pay1 = make_pattern_rows(rows, 401u);
        const auto pay2 = make_pattern_rows(rows, 402u);

        DiskImageSpool spool;
        std::string err;
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 4ULL, &err));

        ds41_spool_key_req_t req{};
        std::memcpy(req.spool_key, k.data(), 32u);
        req.rows = rows;
        uint64_t bh1 = 0ULL;
        ds41_spool_key_res_t res1{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh1, &res1) == DS41_OK);
        uint64_t g1 = 0ULL;
        FACE2_CHECK(spool.commit_key(bh1, k.data(), vis_id.data(), rows, pay1.data(), &g1) == DS41_OK);
        FACE2_CHECK(g1 > 0ULL);
        spool.release_batch(bh1);

        // Corrupt K.<g1>.vsp header (block_sha256[0]) on disk so old reader invokes
        // drop_corrupt_if_gen() and same-dir init() cleans it so K.<g2>.vsp is written healthy.
        {
            const std::string p1 = spool.vsp_path_for(k, g1);
            const int fd = ::open(p1.c_str(), O_RDWR);
            FACE2_CHECK(fd >= 0);
            const off_t hdr_off = static_cast<off_t>(kSpoolFixedHeaderSize);
            uint8_t bval = 0u;
            FACE2_CHECK(::pread(fd, &bval, 1u, hdr_off) == 1);
            bval ^= 0xFFu;
            FACE2_CHECK(::pwrite(fd, &bval, 1u, hdr_off) == 1);
            ::close(fd);
        }

        std::mutex hmu;
        std::condition_variable hcv;
        bool old_paused_before_enqueue = false;
        bool release_old_enqueue = false;
        spool.set_test_pre_enqueue_unlink_hook([&]() {
            std::unique_lock<std::mutex> lk(hmu);
            old_paused_before_enqueue = true;
            hcv.notify_all();
            hcv.wait(lk, [&]() { return release_old_enqueue; });
        });

        std::vector<uint16_t> out_old(rows * kVisionTextHidden, 0u);
        uint32_t sub_old = 0u;
        ds41_status_t rc_old = DS41_OK;
        std::thread old_reader([&]() {
            rc_old = spool.read_rows_verified(
                k, g1, vis_id, 0u, rows, out_old.data(), &sub_old, 5000u, never_cancel);
        });

        {
            std::unique_lock<std::mutex> lk(hmu);
            FACE2_CHECK(hcv.wait_for(lk, std::chrono::milliseconds(5000),
                                     [&]() { return old_paused_before_enqueue; }));
        }

        // Restart on the SAME directory and commit healthy K.<g2>.vsp.
        spool.shutdown();
        spool.set_test_pre_enqueue_unlink_hook({});
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 4ULL, &err));
        const uint64_t drops_after_init = spool.stats().corrupt_drops_total;
        FACE2_CHECK(drops_after_init == 1ULL);
        uint64_t bh2 = 0ULL;
        ds41_spool_key_res_t res2{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh2, &res2) == DS41_OK);
        FACE2_CHECK(res2.state == DS41_SPOOL_KEY_WRITER_OWNED);
        uint64_t g2 = 0ULL;
        FACE2_CHECK(spool.commit_key(bh2, k.data(), vis_id.data(), rows, pay2.data(), &g2) == DS41_OK);
        FACE2_CHECK(g2 > g1);
        spool.release_batch(bh2);

        // Release old reader to attempt enqueue_unlink_job with stale expected_gen.
        {
            std::lock_guard<std::mutex> lk(hmu);
            release_old_enqueue = true;
        }
        hcv.notify_all();
        old_reader.join();
        FACE2_CHECK(rc_old == DS41_ERR_INTERNAL);

        // Deterministically wait for unlink queue/workers to be idle, then verify healthy K.<g2>.vsp
        // in the new lifecycle is 100% intact and readable!
        FACE2_CHECK(spool.wait_unlink_idle_for_test(5000u));
        FACE2_CHECK(spool.stats().corrupt_drops_total == drops_after_init);
        std::vector<uint16_t> out_new(rows * kVisionTextHidden, 0u);
        uint32_t sub_new = 0u;
        FACE2_CHECK(spool.read_rows_verified(
            k, g2, vis_id, 0u, rows, out_new.data(), &sub_new, 5000u, never_cancel) == DS41_OK);
        FACE2_CHECK(out_new == pay2);

        spool.shutdown();
        rm_rf_dir(dir);
    }

    // HIGH-02 + HIGH-03: shutdown() waits for in-flight commit_key paused at fsync,
    // temp_bytes_ never underflows, and same-directory re-init works cleanly.
    {
        const std::string dir = make_temp_dir("r8_h02");
        const auto vis_id = make_key(0xC1u);
        const auto k = make_key(0xC2u);
        const uint32_t rows = 256u;
        const auto pay1 = make_pattern_rows(rows, 501u);
        const auto pay2 = make_pattern_rows(rows, 502u);

        DiskImageSpool spool;
        std::string err;
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 4ULL, &err));

        ds41_spool_key_req_t req{};
        std::memcpy(req.spool_key, k.data(), 32u);
        req.rows = rows;
        uint64_t bh1 = 0ULL;
        ds41_spool_key_res_t res1{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh1, &res1) == DS41_OK);

        std::mutex fmu;
        std::condition_variable fcv;
        bool commit_at_fsync = false;
        bool release_commit_fsync = false;
        spool.set_test_commit_fsync_hook([&]() {
            std::unique_lock<std::mutex> lk(fmu);
            commit_at_fsync = true;
            fcv.notify_all();
            fcv.wait(lk, [&]() { return release_commit_fsync; });
        });

        uint64_t g1 = 0ULL;
        ds41_status_t commit_rc = DS41_OK;
        std::thread writer([&]() {
            commit_rc = spool.commit_key(bh1, k.data(), vis_id.data(), rows, pay1.data(), &g1);
        });

        {
            std::unique_lock<std::mutex> lk(fmu);
            FACE2_CHECK(fcv.wait_for(lk, std::chrono::milliseconds(5000), [&]() { return commit_at_fsync; }));
        }
        FACE2_CHECK(spool.stats().temp_bytes == spool_disk_bytes(rows));

        std::atomic<bool> shutdown_done{false};
        std::thread stopper([&]() {
            spool.shutdown();
            shutdown_done.store(true, std::memory_order_release);
        });

        // Deterministically wait until shutdown has marked spool inactive and entered the
        // active_commit_ops_ drain wait, then confirm shutdown is still blocked on the commit.
        FACE2_CHECK(spool.wait_test_shutdown_waiting_commits(5000u));
        FACE2_CHECK(!spool.is_active());
        FACE2_CHECK(!shutdown_done.load(std::memory_order_acquire));

        {
            std::lock_guard<std::mutex> lk(fmu);
            release_commit_fsync = true;
        }
        fcv.notify_all();
        writer.join();
        stopper.join();

        FACE2_CHECK(shutdown_done.load(std::memory_order_acquire));
        FACE2_CHECK(commit_rc == DS41_ERR_NOT_FOUND);
        FACE2_CHECK(spool.stats().temp_bytes == 0ULL);
        FACE2_CHECK(spool.stats().committed_bytes == 0ULL);

        // Re-init same directory without calling shutdown() first (also tests HIGH-03 init cleanup)
        // and verify zero corruption and healthy commit/read.
        spool.set_test_commit_fsync_hook({});
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 4ULL, &err));
        FACE2_CHECK(spool.stats().temp_bytes == 0ULL);
        FACE2_CHECK(spool.stats().corrupt_drops_total == 0ULL);

        uint64_t bh2 = 0ULL;
        ds41_spool_key_res_t res2{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh2, &res2) == DS41_OK);
        FACE2_CHECK(res2.state == DS41_SPOOL_KEY_WRITER_OWNED);
        uint64_t g2 = 0ULL;
        FACE2_CHECK(spool.commit_key(bh2, k.data(), vis_id.data(), rows, pay2.data(), &g2) == DS41_OK);
        spool.release_batch(bh2);

        std::vector<uint16_t> out(rows * kVisionTextHidden, 0u);
        uint32_t sub = 0u;
        FACE2_CHECK(spool.read_rows_verified(
            k, g2, vis_id, 0u, rows, out.data(), &sub, 5000u, never_cancel) == DS41_OK);
        FACE2_CHECK(out == pay2);

        // Concurrent init()/shutdown() stress under lifecycle_mu_.
        std::thread t_init([&]() {
            for (int i = 0; i < 8; ++i) {
                std::string e;
                FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 4ULL, &e));
            }
        });
        std::thread t_shut([&]() {
            for (int i = 0; i < 8; ++i) {
                spool.shutdown();
            }
        });
        t_init.join();
        t_shut.join();
        spool.shutdown();
        rm_rf_dir(dir);
    }

    std::printf("[PASS] test_r8_lifecycle_and_buffer_ownership_closure (HIGH-01/HIGH-02/HIGH-03/MEDIUM-02)\n");
}

// ----------------------------------------------------------------------------
// 11. R9 Final Zero-Issue Closure Tests (3H / 5M / 2L):
//     - HIGH-01 + MEDIUM-03: Monotonic batch handles + post-wait lifecycle_gen_ check
//     - HIGH-02: Same-dir restart with stale SpoolPinRef + paused reader at first cancel check
//     - HIGH-03: should_cancel calls spool.stats()/is_active() with zero deadlock
//     - MEDIUM-01: stop_unlink_workers drains queued jobs before exit/flock release
//     - MEDIUM-02: 8-reader saturated loop has 0 spurious DS41_ERR_OOM_FLOOR
//     - MEDIUM-05: init() fails closed on transient startup EMFILE
//     - LOW-01: ScopedFd cleanup when commit_fsync_hook throws
// ----------------------------------------------------------------------------
void test_r9_all_findings_closure() {
    ScopedEnvVar pin_threads("DS41_IMG_SPOOL_IO_THREADS", "4");
    auto never_cancel = []() noexcept -> bool { return false; };

    // 1. HIGH-01 + MEDIUM-03: Monotonic batch handle + acquire_batch/wait_inflight/release_batch
    //    reject cross-lifecycle continuation on shutdown() / init(new_dir).
    {
        const std::string dir1 = make_temp_dir("r9_h01_d1");
        const std::string dir2 = make_temp_dir("r9_h01_d2");
        const auto vis_id = make_key(0xD1u);
        const auto k1 = make_key(0xD2u);
        const auto k2 = make_key(0xD3u);
        const uint32_t rows = 256u;
        const auto pay1 = make_pattern_rows(rows, 601u);

        DiskImageSpool spool;
        std::string err;
        FACE2_CHECK(spool.init(dir1, spool_disk_bytes(rows), &err)); // holds exactly 1 key

        ds41_spool_key_req_t req1{};
        std::memcpy(req1.spool_key, k1.data(), 32u);
        req1.rows = rows;
        uint64_t bh1 = 0ULL;
        ds41_spool_key_res_t res1{};
        FACE2_CHECK(spool.acquire_batch(&req1, 1u, 1000u, nullptr, nullptr, &bh1, &res1) == DS41_OK);
        uint64_t g1 = 0ULL;
        FACE2_CHECK(spool.commit_key(bh1, k1.data(), vis_id.data(), rows, pay1.data(), &g1) == DS41_OK);

        // acquire_batch for k2 blocks on tight cap while k1 is pinned;
        // concurrently call init(dir2) so blocked acquire_batch wakes up on lifecycle_gen_ change
        // and exits DS41_ERR_NOT_FOUND without migrating to dir2!
        std::mutex amu;
        std::condition_variable acv;
        bool cancel_called_first = false;
        bool allow_acquire_progress = false;
        struct AcqCancelCtx {
            std::mutex* mu;
            std::condition_variable* cv;
            bool* entered;
            bool* proceed;
        } actx{&amu, &acv, &cancel_called_first, &allow_acquire_progress};
        auto acq_cancel_cb = [](void* u) -> int {
            auto* c = static_cast<AcqCancelCtx*>(u);
            std::unique_lock<std::mutex> lk(*c->mu);
            if (!*c->entered) {
                *c->entered = true;
                c->cv->notify_all();
                c->cv->wait(lk, [&]() { return *c->proceed; });
            }
            return 0;
        };

        ds41_spool_key_req_t req2{};
        std::memcpy(req2.spool_key, k2.data(), 32u);
        req2.rows = rows;
        uint64_t bh_blocked = 999ULL;
        ds41_spool_key_res_t res_blocked{};
        ds41_status_t acq_rc = DS41_OK;
        std::thread t_acq([&]() {
            acq_rc = spool.acquire_batch(&req2, 1u, 5000u, acq_cancel_cb, &actx, &bh_blocked, &res_blocked);
        });
        {
            std::unique_lock<std::mutex> lk(amu);
            FACE2_CHECK(acv.wait_for(lk, std::chrono::milliseconds(5000), [&]() { return cancel_called_first; }));
        }
        // Re-init on dir2 while t_acq is unlocked in should_cancel.
        FACE2_CHECK(spool.init(dir2, spool_disk_bytes(rows) * 4ULL, &err));
        {
            std::lock_guard<std::mutex> lk(amu);
            allow_acquire_progress = true;
        }
        acv.notify_all();
        t_acq.join();
        FACE2_CHECK(acq_rc == DS41_ERR_NOT_FOUND);
        FACE2_CHECK(bh_blocked == 0ULL);

        // Next batch handle in dir2 MUST be strictly > bh1 (never reset to 1)!
        uint64_t bh2 = 0ULL;
        ds41_spool_key_res_t res2{};
        FACE2_CHECK(spool.acquire_batch(&req1, 1u, 1000u, nullptr, nullptr, &bh2, &res2) == DS41_OK);
        FACE2_CHECK(bh2 > bh1);

        // wait_inflight blocked on writer k1 -> concurrent shutdown() returns DS41_ERR_NOT_FOUND immediately.
        uint64_t bh_wait = 0ULL;
        ds41_spool_key_res_t res_wait{};
        FACE2_CHECK(spool.acquire_batch(&req1, 1u, 1000u, nullptr, nullptr, &bh_wait, &res_wait) == DS41_OK);
        FACE2_CHECK(res_wait.state == DS41_SPOOL_KEY_WAITER_INFLIGHT);

        std::mutex wmu;
        std::condition_variable wcv;
        bool wait_entered_cancel = false;
        bool release_wait_cancel = false;
        struct WaitCancelCtx {
            std::mutex* mu;
            std::condition_variable* cv;
            bool* entered;
            bool* release;
        } wctx{&wmu, &wcv, &wait_entered_cancel, &release_wait_cancel};
        auto wait_cancel_cb = [](void* u) -> int {
            auto* c = static_cast<WaitCancelCtx*>(u);
            std::unique_lock<std::mutex> lk(*c->mu);
            if (!*c->entered) {
                *c->entered = true;
                c->cv->notify_all();
                c->cv->wait(lk, [&]() { return *c->release; });
            }
            return 0;
        };
        ds41_status_t w_rc = DS41_OK;
        std::thread t_wait([&]() {
            w_rc = spool.wait_inflight(bh_wait, 5000u, wait_cancel_cb, &wctx, &res_wait, 1u);
        });
        {
            std::unique_lock<std::mutex> lk(wmu);
            FACE2_CHECK(wcv.wait_for(lk, std::chrono::milliseconds(5000), [&]() { return wait_entered_cancel; }));
        }
        // Shutdown while t_wait is paused in should_cancel, then release cancel cb.
        spool.shutdown();
        {
            std::lock_guard<std::mutex> lk(wmu);
            release_wait_cancel = true;
        }
        wcv.notify_all();
        t_wait.join();
        FACE2_CHECK(w_rc == DS41_ERR_NOT_FOUND);

        // release_batch blocked on active_commits > 0 -> concurrent shutdown() wakes it cleanly.
        FACE2_CHECK(spool.init(dir2, spool_disk_bytes(rows) * 4ULL, &err));
        ds41_spool_key_req_t req_pair[2]{req1, req2};
        ds41_spool_key_res_t res_pair[2]{};
        uint64_t bh3 = 0ULL;
        FACE2_CHECK(spool.acquire_batch(req_pair, 2u, 1000u, nullptr, nullptr, &bh3, res_pair) == DS41_OK);
        FACE2_CHECK(bh3 > bh2);
        uint64_t g3_k1 = 0ULL;
        FACE2_CHECK(spool.commit_key(bh3, k1.data(), vis_id.data(), rows, pay1.data(), &g3_k1) == DS41_OK);
        FACE2_CHECK(spool.peek_batch_pin_meta(bh3, k1, g3_k1));

        std::mutex cmu;
        std::condition_variable ccv;
        bool at_fsync = false;
        bool release_fsync = false;
        spool.set_test_commit_fsync_hook([&]() {
            std::unique_lock<std::mutex> lk(cmu);
            at_fsync = true;
            ccv.notify_all();
            ccv.wait(lk, [&]() { return release_fsync; });
        });
        uint64_t g3_k2 = 0ULL;
        ds41_status_t c3_rc = DS41_OK;
        std::thread t_com([&]() {
            c3_rc = spool.commit_key(bh3, k2.data(), vis_id.data(), rows, pay1.data(), &g3_k2);
        });
        {
            std::unique_lock<std::mutex> lk(cmu);
            FACE2_CHECK(ccv.wait_for(lk, std::chrono::milliseconds(5000), [&]() { return at_fsync; }));
        }
        std::thread t_rel([&]() {
            spool.release_batch(bh3);
        });
        // Deterministically wait until t_rel has marked bh3 releasing and entered active_commits wait!
        while (spool.peek_batch_pin_meta(bh3, k1, g3_k1)) {
            std::this_thread::yield();
        }
        std::thread t_shut([&]() {
            spool.shutdown();
        });
        FACE2_CHECK(spool.wait_test_shutdown_waiting_commits(5000u));
        {
            std::lock_guard<std::mutex> lk(cmu);
            release_fsync = true;
        }
        ccv.notify_all();
        t_com.join();
        t_rel.join();
        t_shut.join();
        FACE2_CHECK(c3_rc == DS41_ERR_NOT_FOUND);
        spool.set_test_commit_fsync_hook({});

        rm_rf_dir(dir1);
        rm_rf_dir(dir2);
    }

    // 2. HIGH-02: Same-directory restart with stale SpoolPinRef + old reader paused in first cancel check.
    {
        const std::string dir = make_temp_dir("r9_h02_samedir");
        const auto vis_id = make_key(0xE1u);
        const auto k = make_key(0xE2u);
        const uint32_t rows = 256u;
        const uint64_t db = spool_disk_bytes(rows);
        const auto pay1 = make_pattern_rows(rows, 701u);

        DiskImageSpool spool;
        std::string err;
        FACE2_CHECK(spool.init(dir, db * 4ULL, &err));

        ds41_spool_key_req_t req{};
        std::memcpy(req.spool_key, k.data(), 32u);
        req.rows = rows;
        uint64_t bh1 = 0ULL;
        ds41_spool_key_res_t res1{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh1, &res1) == DS41_OK);
        uint64_t gen1 = 0ULL;
        FACE2_CHECK(spool.commit_key(bh1, k.data(), vis_id.data(), rows, pay1.data(), &gen1) == DS41_OK);
        SpoolPinMeta meta1{};
        FACE2_CHECK(spool.clone_engine_pin(bh1, k, gen1, &meta1));
        spool.release_batch(bh1);
        FACE2_CHECK(spool.stats().pinned_bytes == db);

        // Old reader pauses right at its VERY FIRST should_cancel invocation (before spool_mu_!).
        std::mutex rmu;
        std::condition_variable rcv;
        bool reader_paused = false;
        bool release_reader = false;
        std::vector<uint16_t> out_old(rows * kVisionTextHidden, 0u);
        uint32_t sub_old = 0u;
        ds41_status_t rc_old = DS41_OK;
        std::thread old_reader([&]() {
            rc_old = spool.read_rows_verified(
                k, gen1, vis_id, 0u, rows, out_old.data(), &sub_old, 0u,
                [&]() -> bool {
                    std::unique_lock<std::mutex> lk(rmu);
                    if (!reader_paused) {
                        reader_paused = true;
                        rcv.notify_all();
                        rcv.wait(lk, [&]() { return release_reader; });
                    }
                    return false;
                });
        });
        {
            std::unique_lock<std::mutex> lk(rmu);
            FACE2_CHECK(rcv.wait_for(lk, std::chrono::milliseconds(5000), [&]() { return reader_paused; }));
        }

        // Same-directory restart recovers K with a strictly newer runtime file_gen > gen1!
        spool.shutdown();
        FACE2_CHECK(spool.init(dir, db * 4ULL, &err));
        uint64_t bh2 = 0ULL;
        ds41_spool_key_res_t res2{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh2, &res2) == DS41_OK);
        FACE2_CHECK(res2.state == DS41_SPOOL_KEY_HIT_PINNED);
        const uint64_t gen_rec = res2.file_gen;
        FACE2_CHECK(gen_rec > gen1);
        SpoolPinMeta meta2{};
        FACE2_CHECK(spool.clone_engine_pin(bh2, k, gen_rec, &meta2));
        spool.release_batch(bh2);
        FACE2_CHECK(spool.stats().pinned_bytes == db);

        // Stale release_engine_pin(K, gen1) MUST NOT decrement the new pin!
        spool.release_engine_pin(k, gen1);
        FACE2_CHECK(spool.stats().pinned_bytes == db);

        // Wake old reader -> checks (K, gen1) under spool_mu_, sees gen1 != ce.file_gen -> DS41_ERR_NOT_FOUND!
        {
            std::lock_guard<std::mutex> lk(rmu);
            release_reader = true;
        }
        rcv.notify_all();
        old_reader.join();
        FACE2_CHECK(rc_old == DS41_ERR_NOT_FOUND);
        FACE2_CHECK(spool.stats().corrupt_drops_total == 0ULL);
        FACE2_CHECK(spool.stats().pinned_bytes == db);
        FACE2_CHECK(spool.stats().committed_bytes == db);

        // New entry data is 100% intact and readable via gen_rec!
        std::vector<uint16_t> out_new(rows * kVisionTextHidden, 0u);
        uint32_t sub_new = 0u;
        FACE2_CHECK(spool.read_rows_verified(
            k, gen_rec, vis_id, 0u, rows, out_new.data(), &sub_new, 5000u, never_cancel) == DS41_OK);
        FACE2_CHECK(out_new == pay1);
        spool.release_engine_pin(k, gen_rec);
        FACE2_CHECK(spool.stats().pinned_bytes == 0ULL);
        spool.shutdown();

        // Even a brand-new DiskImageSpool instance reopening the same directory gets gen_inst2 > gen_rec!
        DiskImageSpool spool2;
        FACE2_CHECK(spool2.init(dir, db * 4ULL, &err));
        uint64_t bh_inst2 = 0ULL;
        ds41_spool_key_res_t res_inst2{};
        FACE2_CHECK(spool2.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh_inst2, &res_inst2) == DS41_OK);
        FACE2_CHECK(res_inst2.state == DS41_SPOOL_KEY_HIT_PINNED);
        FACE2_CHECK(res_inst2.file_gen > gen_rec);
        spool2.release_batch(bh_inst2);
        spool2.shutdown();
        rm_rf_dir(dir);
    }

    // 3. HIGH-03: should_cancel callback in acquire_batch() & wait_inflight() calls spool.stats() and
    //    spool.is_active() with zero deadlock!
    {
        const std::string dir = make_temp_dir("r9_h03_cancel");
        const auto k = make_key(0xF1u);
        const uint32_t rows = 256u;

        DiskImageSpool spool;
        std::string err;
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 4ULL, &err));

        struct ReentrantCtx {
            DiskImageSpool* sp;
            int calls = 0;
            bool active_seen = false;
            uint64_t cap_seen = 0ULL;
            int ret_val = 0;
        };
        auto reentrant_cb = [](void* u) -> int {
            auto* c = static_cast<ReentrantCtx*>(u);
            ++c->calls;
            c->active_seen = c->sp->is_active();
            c->cap_seen = c->sp->stats().cap_bytes;
            return c->ret_val;
        };

        ds41_spool_key_req_t req{};
        std::memcpy(req.spool_key, k.data(), 32u);
        req.rows = rows;

        ReentrantCtx ctx_acq{&spool, 0, false, 0ULL, 0};
        uint64_t bh_w = 0ULL;
        ds41_spool_key_res_t res_w{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, reentrant_cb, &ctx_acq, &bh_w, &res_w) == DS41_OK);
        FACE2_CHECK(ctx_acq.calls >= 1 && ctx_acq.active_seen && ctx_acq.cap_seen > 0ULL);

        // Waiter batch enters wait_inflight and calls stats()/is_active() inside should_cancel before cancelling.
        uint64_t bh_waiter = 0ULL;
        ds41_spool_key_res_t res_waiter{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh_waiter, &res_waiter) == DS41_OK);
        FACE2_CHECK(res_waiter.state == DS41_SPOOL_KEY_WAITER_INFLIGHT);

        ReentrantCtx ctx_wait{&spool, 0, false, 0ULL, 1};
        FACE2_CHECK(spool.wait_inflight(bh_waiter, 1000u, reentrant_cb, &ctx_wait, &res_waiter, 1u) == DS41_ERR_CANCELLED);
        FACE2_CHECK(ctx_wait.calls == 1 && ctx_wait.active_seen && ctx_wait.cap_seen > 0ULL);

        spool.release_batch(bh_waiter);
        spool.release_batch(bh_w);
        spool.shutdown();
        rm_rf_dir(dir);
    }

    // 4. MEDIUM-01: stop_unlink_workers() drains already-queued unlink jobs before exiting & releasing flock.
    {
        const std::string dir = make_temp_dir("r9_m01_unlink");
        const auto vis_id = make_key(0x11u);
        const uint32_t rows = 256u;
        const auto pay = make_pattern_rows(rows, 801u);

        DiskImageSpool spool;
        std::string err;
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 8ULL, &err));

        std::array<std::array<uint8_t, 32>, 3> keys = {make_key(0x12u), make_key(0x13u), make_key(0x14u)};
        std::array<uint64_t, 3> gens{};
        std::array<std::string, 3> paths{};
        for (size_t i = 0u; i < 3u; ++i) {
            ds41_spool_key_req_t rq{};
            std::memcpy(rq.spool_key, keys[i].data(), 32u);
            rq.rows = rows;
            uint64_t bh = 0ULL;
            ds41_spool_key_res_t rs{};
            FACE2_CHECK(spool.acquire_batch(&rq, 1u, 1000u, nullptr, nullptr, &bh, &rs) == DS41_OK);
            FACE2_CHECK(spool.commit_key(bh, keys[i].data(), vis_id.data(), rows, pay.data(), &gens[i]) == DS41_OK);
            spool.release_batch(bh);
            paths[i] = spool.vsp_path_for(keys[i], gens[i]);

            // Corrupt payload byte so read_rows_verified triggers drop_corrupt_if_gen.
            const int fd = ::open(paths[i].c_str(), O_RDWR);
            FACE2_CHECK(fd >= 0);
            const off_t off = static_cast<off_t>(spool_header_bytes(rows)) + 16;
            uint8_t b = 0u;
            FACE2_CHECK(::pread(fd, &b, 1u, off) == 1);
            b ^= 0xFFu;
            FACE2_CHECK(::pwrite(fd, &b, 1u, off) == 1);
            ::close(fd);
        }

        // Block both unlink workers on jobs 0 & 1, then enqueue corrupt job 2 while workers are blocked!
        spool.set_test_unlink_barrier(2u);
        std::vector<uint16_t> tmp_out(rows * kVisionTextHidden, 0u);
        uint32_t sub = 0u;
        FACE2_CHECK(spool.read_rows_verified(keys[0], gens[0], vis_id, 0u, rows, tmp_out.data(), &sub) == DS41_ERR_INTERNAL);
        FACE2_CHECK(spool.read_rows_verified(keys[1], gens[1], vis_id, 0u, rows, tmp_out.data(), &sub) == DS41_ERR_INTERNAL);
        FACE2_CHECK(spool.wait_test_unlink_barrier_entered(2u, 5000u));

        // 3rd corrupt file enters unlink_queue_ while both workers are blocked.
        FACE2_CHECK(spool.read_rows_verified(keys[2], gens[2], vis_id, 0u, rows, tmp_out.data(), &sub) == DS41_ERR_INTERNAL);

        // Call shutdown(), wait until stop_unlink_workers() sets unlink_stop_ = true, then release workers.
        std::thread stopper([&]() { spool.shutdown(); });
        FACE2_CHECK(spool.wait_test_unlink_stopping(5000u));
        spool.release_test_unlink_barrier();
        stopper.join();

        // All 3 corrupt files MUST be physically unlinked before shutdown() returned!
        struct stat st{};
        for (size_t i = 0u; i < 3u; ++i) {
            FACE2_CHECK(::stat(paths[i].c_str(), &st) != 0 && errno == ENOENT);
        }

        // Re-init on the same directory: 3rd corrupt file NEVER resurrects!
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 8ULL, &err));
        FACE2_CHECK(spool.stats().committed_bytes == 0ULL);
        FACE2_CHECK(spool.stats().corrupt_drops_total == 0ULL);
        spool.shutdown();
        rm_rf_dir(dir);
    }

    // 5. MEDIUM-02: 8 saturated concurrent reader threads looping back-to-back async reads ->
    //    strictly 0 spurious DS41_ERR_OOM_FLOOR!
    {
        const std::string dir = make_temp_dir("r9_m02_sat8");
        const auto vis_id = make_key(0x21u);
        const auto k = make_key(0x22u);
        const uint32_t rows = 256u;
        const auto pay = make_pattern_rows(rows, 901u);

        DiskImageSpool spool;
        std::string err;
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 4ULL, &err));

        ds41_spool_key_req_t req{};
        std::memcpy(req.spool_key, k.data(), 32u);
        req.rows = rows;
        uint64_t bh = 0ULL;
        ds41_spool_key_res_t res{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh, &res) == DS41_OK);
        uint64_t gen = 0ULL;
        FACE2_CHECK(spool.commit_key(bh, k.data(), vis_id.data(), rows, pay.data(), &gen) == DS41_OK);
        spool.release_batch(bh);

        constexpr uint32_t kSatThreads = DiskImageSpool::kMaxPendingIoJobs; // 8
        constexpr int kIters = 100;
        std::atomic<int> oom_errors{0};
        std::atomic<int> other_errors{0};
        std::atomic<int> ok_reads{0};
        std::vector<std::thread> threads;
        threads.reserve(kSatThreads);
        for (uint32_t t = 0u; t < kSatThreads; ++t) {
            threads.emplace_back([&]() {
                std::vector<uint16_t> out(rows * kVisionTextHidden, 0u);
                for (int it = 0; it < kIters; ++it) {
                    uint32_t sub = 0u;
                    const ds41_status_t rc = spool.read_rows_verified(
                        k, gen, vis_id, 0u, rows, out.data(), &sub, 5000u, never_cancel);
                    if (rc == DS41_OK) {
                        ok_reads.fetch_add(1, std::memory_order_relaxed);
                    } else if (rc == DS41_ERR_OOM_FLOOR) {
                        oom_errors.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        other_errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& t : threads) t.join();
        FACE2_CHECK(oom_errors.load() == 0);
        FACE2_CHECK(other_errors.load() == 0);
        FACE2_CHECK(ok_reads.load() == static_cast<int>(kSatThreads) * kIters);
        FACE2_CHECK(spool.wait_io_idle_for_test(5000u));
        spool.shutdown();
        rm_rf_dir(dir);
    }

    // 6. MEDIUM-05 + LOW-01: init() fails closed on transient startup EMFILE (preserving file),
    //    and throwing commit_fsync_hook cleanly closes ScopedFd without leaking temp files.
    {
        const std::string dir = make_temp_dir("r9_m05_l01");
        const auto vis_id = make_key(0x31u);
        const auto k1 = make_key(0x32u);
        const auto k2 = make_key(0x33u);
        const uint32_t rows = 256u;
        const auto pay = make_pattern_rows(rows, 951u);

        DiskImageSpool spool;
        std::string err;
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 4ULL, &err));

        ds41_spool_key_req_t req1{};
        std::memcpy(req1.spool_key, k1.data(), 32u);
        req1.rows = rows;
        uint64_t bh1 = 0ULL;
        ds41_spool_key_res_t res1{};
        FACE2_CHECK(spool.acquire_batch(&req1, 1u, 1000u, nullptr, nullptr, &bh1, &res1) == DS41_OK);
        uint64_t g1 = 0ULL;
        FACE2_CHECK(spool.commit_key(bh1, k1.data(), vis_id.data(), rows, pay.data(), &g1) == DS41_OK);
        const std::string p1 = spool.vsp_path_for(k1, g1);

        // LOW-01: Throwing commit_fsync_hook cleans up ScopedFd and temp file safely.
        ds41_spool_key_req_t req2{};
        std::memcpy(req2.spool_key, k2.data(), 32u);
        req2.rows = rows;
        uint64_t bh2 = 0ULL;
        ds41_spool_key_res_t res2{};
        FACE2_CHECK(spool.acquire_batch(&req2, 1u, 1000u, nullptr, nullptr, &bh2, &res2) == DS41_OK);
        spool.set_test_commit_fsync_hook([]() {
            throw std::runtime_error("injected commit_fsync_hook failure");
        });
        uint64_t g2 = 0ULL;
        FACE2_CHECK(spool.commit_key(bh2, k2.data(), vis_id.data(), rows, pay.data(), &g2) != DS41_OK);
        spool.set_test_commit_fsync_hook({});
        spool.release_batch(bh2);
        spool.release_batch(bh1);
        FACE2_CHECK(spool.stats().temp_bytes == 0ULL);
        spool.shutdown();

        // MEDIUM-05: Injected startup EMFILE fails closed (init returns false) AND preserves k1 on disk.
        spool.set_test_inject_startup_open_errno(EMFILE);
        err.clear();
        FACE2_CHECK(!spool.init(dir, spool_disk_bytes(rows) * 4ULL, &err));
        FACE2_CHECK(!err.empty());
        FACE2_CHECK(!spool.is_active());
        struct stat st{};
        FACE2_CHECK(::stat(p1.c_str(), &st) == 0);

        spool.set_test_inject_startup_open_errno(0);
        FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows) * 4ULL, &err));
        FACE2_CHECK(spool.is_active());
        FACE2_CHECK(spool.stats().committed_bytes == spool_disk_bytes(rows));
        spool.shutdown();
        rm_rf_dir(dir);
    }

    std::printf("[PASS] test_r9_all_findings_closure (3H/5M/2L)\n");
}

void test_persistent_assemble_pool_and_fallback() {
    using namespace ds41::img_spool;
    using namespace ds41::vision_submit;
    using namespace ds41::vision_tx;

    const std::string dir = make_temp_dir("ds41_w4_pool_");
    DiskImageSpool spool;
    std::string err;
    const uint32_t rows_per_img = 16u;
    const uint32_t n_imgs = 8u;
    FACE2_CHECK(spool.init(dir, spool_disk_bytes(rows_per_img) * 16ULL, &err));

    std::vector<SpoolPinRef> pins;
    std::vector<uint32_t> expected_pos;
    std::vector<uint16_t> expected_bf16;
    std::vector<uint64_t> bhs;
    for (uint32_t i = 0u; i < n_imgs; ++i) {
        const auto k = make_key(static_cast<uint8_t>(0x30u + i));
        const auto vis_id = make_key(static_cast<uint8_t>(0x80u + i));
        const auto pay = make_pattern_rows(rows_per_img, static_cast<uint16_t>(0x1200u + i * 37u));
        ds41_spool_key_req_t req{};
        std::memcpy(req.spool_key, k.data(), 32u);
        req.rows = rows_per_img;
        uint64_t bh = 0ULL;
        ds41_spool_key_res_t res{};
        FACE2_CHECK(spool.acquire_batch(&req, 1u, 2000u, nullptr, nullptr, &bh, &res) == DS41_OK);
        uint64_t gen = 0ULL;
        FACE2_CHECK(spool.commit_key(bh, k.data(), vis_id.data(), rows_per_img, pay.data(), &gen) == DS41_OK);
        bhs.push_back(bh);
        SpoolPinRef pin{};
        pin.key = k;
        pin.vision_identity_sha256 = vis_id;
        pin.file_gen = gen;
        pin.span_start = 100u + i * (rows_per_img + 4u);
        pin.span_len = rows_per_img;
        pins.push_back(pin);
        for (uint32_t r = 0u; r < rows_per_img; ++r) expected_pos.push_back(pin.span_start + r);
        expected_bf16.insert(expected_bf16.end(), pay.begin(), pay.end());
    }

    // 1) Persistent HostWorkerPool parallel assembly across 8 images -> bit-exact match.
    ds41::HostWorkerPool pool(static_cast<int>(kSpoolParallelAssembleLanes));
    std::vector<uint16_t> out_bf16;
    std::vector<uint32_t> out_pos;
    uint32_t sub = 0u;
    const auto st1 = assemble_spool_chunk_rows(
        spool, pins, expected_pos.data(), static_cast<uint32_t>(expected_pos.size()),
        0u, 10000u, 9001ULL, nullptr, out_bf16, out_pos, &sub, 5000u, &pool);
    FACE2_CHECK(st1 == SpoolChunkAssembleStatus::kOk && sub == 0u);
    FACE2_CHECK(out_pos == expected_pos);
    FACE2_CHECK(out_bf16 == expected_bf16);

    // 2) Inject worker startup failure on fresh pool -> fallback drains all 8 tasks bit-exact on caller.
    ds41::HostWorkerPool fail_pool(static_cast<int>(kSpoolParallelAssembleLanes));
    fail_pool.fail_next_start(1);
    out_bf16.clear();
    out_pos.clear();
    const auto st2 = assemble_spool_chunk_rows(
        spool, pins, expected_pos.data(), static_cast<uint32_t>(expected_pos.size()),
        0u, 10000u, 9002ULL, nullptr, out_bf16, out_pos, &sub, 5000u, &fail_pool);
    FACE2_CHECK(st2 == SpoolChunkAssembleStatus::kOk && sub == 0u);
    FACE2_CHECK(out_pos == expected_pos);
    FACE2_CHECK(out_bf16 == expected_bf16);

    pool.stop();
    fail_pool.stop();
    for (auto bh : bhs) spool.release_batch(bh);
    spool.shutdown();
    rm_rf_dir(dir);
    std::printf("[PASS] test_persistent_assemble_pool_and_fallback\n");
}

} // namespace

int main() {
    test_spool_block_sha256_corruption_and_recovery();
    test_t03_cross_16384_boundary_bit_exact();
    test_t18_all_or_nothing_no_deadlock();
    test_t19_two_phase_write_then_wait_and_cancel();
    test_t10_t21_vision_tx_fsm_and_quarantine();
    test_limits_nvme_v3_and_roce_fault_abort();
    test_peek_meta_and_shutdown_reopen_same_process();
    test_sha256_differential_and_unaligned();
    test_persistent_io_pool_and_double_buffer_pipeline();
    test_high02_cross_gen_isolation_and_perf_stats();
    test_r8_lifecycle_and_buffer_ownership_closure();
    test_r9_all_findings_closure();
    test_persistent_assemble_pool_and_fallback();
    std::printf("test_face2_spool_and_streaming_host: ALL PASSED\n");
    return 0;
}
