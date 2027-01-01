// tests/test_img_spool_host.cpp — Wave 3 Face C DiskImageSpool & 4-way parallel assembly host tests.
// Covers:
//   - High-1 (§C Case 1): 4 readers stuck at barrier + 4 cancelled -> 5th healthy image (io_timeout_ms=0)
//     fails fast with DS41_FAULT_VIS_IO_TIMEOUT without retiring healthy file; clean recovery after release.
//   - Medium-1 (§C Case 3): W commits A -> drop_corrupt(A) -> W commits B -> R wait_inflight() returns
//     DS41_ERR_NOT_FOUND with A=NONE, B=HIT_PINNED, and zero pin leak after release_batch().
//   - 4-way parallel assemble_spool_chunk_rows(): A/B parity (env=1 vs env=0), single-image path,
//     common chunk deadline, external cancel priority, deterministic lowest-prompt-index fault subcode,
//     concurrent shutdown / lifecycle switch cancellation, and zero partial publication.

#include "ds41_vision_submit_helper.hpp"
#include "ds41_fast.h"
#include "ds41_img_spool.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using ds41::img_spool::DiskImageSpool;
using ds41::img_spool::kDefaultSpoolIoTimeoutMs;
using ds41::img_spool::spool_disk_bytes;
using ds41::img_spool::spool_header_bytes;
using ds41::vision_submit::AsyncCancelTable;
using ds41::vision_submit::SpoolChunkAssembleStatus;
using ds41::vision_submit::assemble_spool_chunk_rows;
using ds41::vision_tx::SpoolPinRef;
using ds41::vision::kVisionTextHidden;

#define SPOOL_CHECK(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            std::abort();                                                              \
        }                                                                              \
    } while (0)

namespace {

struct ScopedEnvVar {
    std::string name;
    bool had_old = false;
    std::string old_val;

    ScopedEnvVar(const char* n, const char* v) : name(n) {
        const char* cur = std::getenv(n);
        if (cur) {
            had_old = true;
            old_val = cur;
        }
        ::setenv(n, v, 1);
    }
    ~ScopedEnvVar() {
        if (had_old) {
            ::setenv(name.c_str(), old_val.c_str(), 1);
        } else {
            ::unsetenv(name.c_str());
        }
    }
    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
};

static std::string make_temp_dir(const char* tag) {
    static std::atomic<uint64_t> seq{0ULL};
    const uint64_t id = seq.fetch_add(1ULL, std::memory_order_relaxed);
    std::string p = "/tmp/ds41_img_spool_" + std::string(tag) + "_" +
                    std::to_string(static_cast<unsigned long long>(::getpid())) + "_" +
                    std::to_string(static_cast<unsigned long long>(id));
    SPOOL_CHECK(::mkdir(p.c_str(), 0700) == 0);
    return p;
}

static void rm_rf_dir(const std::string& dir) {
    DIR* dp = ::opendir(dir.c_str());
    if (dp) {
        while (struct dirent* de = ::readdir(dp)) {
            const std::string n(de->d_name);
            if (n == "." || n == "..") continue;
            const std::string full = dir + "/" + n;
            ::unlink(full.c_str());
        }
        ::closedir(dp);
    }
    ::rmdir(dir.c_str());
}

static DiskImageSpool::Key make_key(uint8_t seed, uint8_t tag = 0u) {
    DiskImageSpool::Key k{};
    for (size_t i = 0u; i < 32u; ++i) {
        k[i] = static_cast<uint8_t>(seed ^ static_cast<uint8_t>(i * 13u + 7u));
    }
    k[0] = (seed == 0u && tag == 0u) ? 1u : seed;
    k[31] = tag;
    return k;
}

static std::vector<uint16_t> make_pattern_rows(uint32_t rows, uint32_t salt) {
    std::vector<uint16_t> out(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint16_t v0 = static_cast<uint16_t>((r * 37u + salt) & 0xFFFFu);
        for (uint32_t c = 0u; c < kVisionTextHidden; ++c) {
            out[static_cast<size_t>(r) * kVisionTextHidden + c] =
                static_cast<uint16_t>(v0 ^ static_cast<uint16_t>(c * 3u));
        }
    }
    return out;
}

static uint64_t commit_one_key(
    DiskImageSpool& spool,
    const DiskImageSpool::Key& key,
    const DiskImageSpool::Key& vis_id,
    uint32_t rows,
    const std::vector<uint16_t>& pay) {
    ds41_spool_key_req_t req{};
    std::memcpy(req.spool_key, key.data(), 32u);
    req.rows = rows;
    uint64_t bh = 0ULL;
    ds41_spool_key_res_t res{};
    SPOOL_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh, &res) == DS41_OK);
    uint64_t fgen = 0ULL;
    SPOOL_CHECK(spool.commit_key(bh, key.data(), vis_id.data(), rows, pay.data(), &fgen) == DS41_OK);
    SPOOL_CHECK(fgen > 0ULL);
    spool.release_batch(bh);
    return fgen;
}

// ============================================================================
// §C Case 1 + HIGH-1: 4 blocked & cancelled readers stall the read pool ->
// 5th healthy image (io_timeout_ms = 0, normalized to finite deadline + stall
// detector) fast-fails with DS41_FAULT_VIS_IO_TIMEOUT without retiring the
// healthy file; release barrier recovers cleanly with zero jobs/buffers leaked.
// ============================================================================
static void test_secC_case1_stalled_pool_fast_fail() {
    ScopedEnvVar pin_threads("DS41_IMG_SPOOL_IO_THREADS", "4");
    const std::string dir = make_temp_dir("secC_c1");
    const auto vis_id = make_key(0x21u, 1u);
    const uint32_t rows = 128u;

    DiskImageSpool spool;
    std::string err;
    SPOOL_CHECK(spool.init(dir, spool_disk_bytes(rows) * 16ULL, &err));
    SPOOL_CHECK(spool.io_worker_threads_created() == DiskImageSpool::kDefaultIoThreads);

    std::array<DiskImageSpool::Key, 5> keys{};
    std::array<uint64_t, 5> gens{};
    std::array<std::vector<uint16_t>, 5> pays{};
    for (size_t i = 0u; i < 5u; ++i) {
        keys[i] = make_key(0x30u, static_cast<uint8_t>(i + 1u));
        pays[i] = make_pattern_rows(rows, static_cast<uint32_t>(100u + i));
        gens[i] = commit_one_key(spool, keys[i], vis_id, rows, pays[i]);
    }

    // Also verify default stall threshold (~5000ms) is strictly finite (< 8000ms).
    // Trap all 4 worker threads in the read barrier one by one, then cancel all 4 callers.
    spool.set_test_read_barrier(4u);
    std::array<std::atomic<bool>, 4> cancel_flags{};
    std::vector<std::thread> stuck_threads;
    stuck_threads.reserve(4u);
    auto t_sat = std::chrono::steady_clock::now();
    for (size_t i = 0u; i < 4u; ++i) {
        if (i == 3u) t_sat = std::chrono::steady_clock::now();
        cancel_flags[i].store(false, std::memory_order_relaxed);
        stuck_threads.emplace_back([&, i]() {
            std::vector<uint16_t> out(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
            uint32_t sub = 0u;
            const ds41_status_t rc = spool.read_rows_verified(
                keys[i], gens[i], vis_id, 0u, rows, out.data(), &sub, 0u,
                [&, i]() noexcept { return cancel_flags[i].load(std::memory_order_acquire); });
            SPOOL_CHECK(rc == DS41_ERR_CANCELLED);
        });
        SPOOL_CHECK(spool.wait_test_read_barrier_entered(static_cast<uint32_t>(i + 1u), 5000u));
    }

    for (size_t i = 0u; i < 4u; ++i) {
        cancel_flags[i].store(true, std::memory_order_release);
    }
    for (auto& t : stuck_threads) t.join();
    SPOOL_CHECK(spool.test_read_barrier_entered() == 4u);

    // 5th healthy image read with io_timeout_ms = 0 AND never_cancel MUST NOT hang:
    // pool stall detector (kDefaultPoolStallThresholdMs == 5000ms) + normalized finite deadline
    // must fail with DS41_FAULT_VIS_IO_TIMEOUT at ~5000ms without retiring key[4] as corrupt!
    auto never_cancel = []() noexcept -> bool { return false; };
    {
        std::vector<uint16_t> out5(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
        uint32_t sub5 = 0u;
        const auto t0 = std::chrono::steady_clock::now();
        const ds41_status_t rc5 = spool.read_rows_verified(
            keys[4], gens[4], vis_id, 0u, rows, out5.data(), &sub5, /*io_timeout_ms=*/0u, never_cancel);
        const auto t_done = std::chrono::steady_clock::now();
        const auto since_sat_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_done - t_sat).count();
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_done - t0).count();
        SPOOL_CHECK(rc5 == DS41_ERR_INTERNAL);
        SPOOL_CHECK(sub5 == DS41_FAULT_VIS_IO_TIMEOUT);
        SPOOL_CHECK(since_sat_ms >= 4500 && elapsed_ms < 8000);
        SPOOL_CHECK(spool.stats().corrupt_drops_total == 0ULL);

        // Once the pool is already flagged stalled, a subsequent healthy request (even with a 30s
        // timeout) fast-fails immediately without queueing!
        uint32_t sub6 = 0u;
        const auto t1 = std::chrono::steady_clock::now();
        const ds41_status_t rc6 = spool.read_rows_verified(
            keys[4], gens[4], vis_id, 0u, rows, out5.data(), &sub6, /*io_timeout_ms=*/30000u, never_cancel);
        const auto fast_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t1).count();
        SPOOL_CHECK(rc6 == DS41_ERR_INTERNAL && sub6 == DS41_FAULT_VIS_IO_TIMEOUT);
        SPOOL_CHECK(fast_ms < 500);
    }

    // Release the barrier -> all counters/buffers drain to 0 and healthy 5th image reads bit-exact!
    spool.release_test_read_barrier();
    SPOOL_CHECK(spool.wait_io_idle_for_test(5000u));
    SPOOL_CHECK(spool.outstanding_io_jobs() == 0u);
    SPOOL_CHECK(spool.live_io_buffers() == 0u);
    SPOOL_CHECK(spool.queued_io_jobs() == 0u);

    {
        std::vector<uint16_t> out5(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
        uint32_t sub5 = 0u;
        SPOOL_CHECK(spool.read_rows_verified(
            keys[4], gens[4], vis_id, 0u, rows, out5.data(), &sub5, 0u, never_cancel) == DS41_OK);
        SPOOL_CHECK(sub5 == 0u);
        SPOOL_CHECK(out5 == pays[4]);
    }

    // Verify assemble_spool_chunk_rows() normalizes io_timeout_ms=0 to 5000ms even WITHOUT
    // pool-wide stall (stall threshold disabled, L2), AND fast-fails when pool stall is enabled.
    {
        ScopedEnvVar one_thr("DS41_IMG_SPOOL_IO_THREADS", "1");
        const std::string dir1a = make_temp_dir("secC_c1_asm_5s");
        DiskImageSpool sp1a;
        std::string err1a;
        SPOOL_CHECK(sp1a.init(dir1a, spool_disk_bytes(rows) * 4ULL, &err1a));
        const uint64_t g1a = commit_one_key(sp1a, keys[4], vis_id, rows, pays[4]);
        sp1a.set_test_pool_stall_threshold_ms(0u);
        sp1a.set_test_read_barrier(1u);

        SpoolPinRef pin4{};
        pin4.key = keys[4];
        pin4.vision_identity_sha256 = vis_id;
        pin4.file_gen = g1a;
        pin4.span_start = 0u;
        pin4.span_len = rows;
        std::vector<uint32_t> exp_pos(rows);
        for (uint32_t r = 0u; r < rows; ++r) exp_pos[r] = r;
        std::vector<uint16_t> out_bf16;
        std::vector<uint32_t> out_pos;
        uint32_t sub_asm = 0u;
        AsyncCancelTable ctbl;
        const auto t_asm0 = std::chrono::steady_clock::now();
        const auto ast = assemble_spool_chunk_rows(
            sp1a, {pin4}, exp_pos.data(), rows, 0u, 16384u, 9001ULL, &ctbl,
            out_bf16, out_pos, &sub_asm, /*io_timeout_ms=*/0u);
        const auto asm_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_asm0).count();
        SPOOL_CHECK(ast == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_asm == DS41_FAULT_VIS_IO_TIMEOUT);
        SPOOL_CHECK(out_pos.empty());
        SPOOL_CHECK(asm_ms >= 4500 && asm_ms < 10000);

        sp1a.release_test_read_barrier();
        SPOOL_CHECK(sp1a.wait_io_idle_for_test(5000u));
        SPOOL_CHECK(sp1a.outstanding_io_jobs() == 0u);
        SPOOL_CHECK(sp1a.live_io_buffers() == 0u);
        sp1a.shutdown();
        rm_rf_dir(dir1a);
    }

    // M5 + L2: 16-worker pool (exceeds kMaxPendingIoJobs=8) + IoBufferPool::acquire_wait() stall check:
    //  a) 16-worker pool with 8 blocked syscall workers saturating all 8 queue slots triggers stall
    //     detector after threshold with DS41_FAULT_VIS_IO_TIMEOUT (NOT DS41_FAULT_VIS_OOM).
    //  b) 4-worker pool with 2-block files saturates all 8 live buffers while holding only 4 slots ->
    //     5th caller enters IoBufferPool::acquire_wait() and fast-fails with DS41_FAULT_VIS_IO_TIMEOUT!
    {
        ScopedEnvVar sixteen_thr("DS41_IMG_SPOOL_IO_THREADS", "16");
        const std::string dir16 = make_temp_dir("secC_c1_16w");
        DiskImageSpool sp16;
        std::string err16;
        SPOOL_CHECK(sp16.init(dir16, spool_disk_bytes(rows) * 16ULL, &err16));
        SPOOL_CHECK(sp16.io_worker_threads_created() == 16u);
        const uint64_t g16 = commit_one_key(sp16, keys[0], vis_id, rows, pays[0]);
        sp16.set_test_pool_stall_threshold_ms(300u);
        sp16.set_test_read_barrier(8u);
        std::array<std::atomic<bool>, 8> c16{};
        std::vector<std::thread> st16;
        for (size_t i = 0u; i < 8u; ++i) {
            c16[i].store(false, std::memory_order_relaxed);
            st16.emplace_back([&, i]() {
                std::vector<uint16_t> out(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
                uint32_t sub = 0u;
                (void)sp16.read_rows_verified(
                    keys[0], g16, vis_id, 0u, rows, out.data(), &sub, 5000u,
                    [&, i]() noexcept { return c16[i].load(std::memory_order_acquire); });
            });
            SPOOL_CHECK(sp16.wait_test_read_barrier_entered(static_cast<uint32_t>(i + 1u), 5000u));
        }
        // Cancel the 8 blocked callers and wait past the configured stall threshold (300ms) ->
        // pool stall detector now fires (effective_stall_worker_cap == 8 < 16) and the 9th healthy
        // read fast-fails immediately with DS41_FAULT_VIS_IO_TIMEOUT (NOT DS41_FAULT_VIS_OOM)!
        for (size_t i = 0u; i < 8u; ++i) c16[i].store(true, std::memory_order_release);
        for (auto& t : st16) t.join();
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        std::vector<uint16_t> out9(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
        uint32_t sub9 = 0u;
        const auto t16 = std::chrono::steady_clock::now();
        const ds41_status_t rc9 = sp16.read_rows_verified(
            keys[0], g16, vis_id, 0u, rows, out9.data(), &sub9, /*io_timeout_ms=*/0u, never_cancel);
        const auto ms16 = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t16).count();
        SPOOL_CHECK(rc9 == DS41_ERR_INTERNAL && sub9 == DS41_FAULT_VIS_IO_TIMEOUT);
        SPOOL_CHECK(ms16 < 500);
        sp16.release_test_read_barrier();
        SPOOL_CHECK(sp16.wait_io_idle_for_test(5000u));
        sp16.shutdown();
        rm_rf_dir(dir16);
    }
    // L2: 3-worker pool: 5 readers hold 5 buffers in pre_verify_hook, then 4 readers pass
    // post_header_barrier(4u): 3 trap in read_barrier(3u) holding buffers 6..8 (8/8 live, 3/8 slots),
    // and the 4th enters IoBufferPool::acquire_wait() where stall detector fast-fails it in ~150ms!
    {
        ScopedEnvVar three_thr("DS41_IMG_SPOOL_IO_THREADS", "3");
        const std::string dir3b = make_temp_dir("secC_c1_bufw");
        DiskImageSpool sp3;
        std::string err3b;
        SPOOL_CHECK(sp3.init(dir3b, spool_disk_bytes(rows) * 8ULL, &err3b));
        const uint64_t g3b = commit_one_key(sp3, keys[0], vis_id, rows, pays[0]);

        std::mutex bmu;
        std::condition_variable bcv;
        uint32_t pv_count = 0u;
        bool rel_pv = false;
        sp3.set_test_pre_verify_hook([&](uint32_t) {
            std::unique_lock<std::mutex> lk(bmu);
            ++pv_count;
            bcv.notify_all();
            bcv.wait(lk, [&]() { return rel_pv; });
        });
        std::vector<std::thread> t_bufs;
        for (size_t i = 0u; i < 5u; ++i) {
            t_bufs.emplace_back([&]() {
                std::vector<uint16_t> out(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
                uint32_t sub = 0u;
                (void)sp3.read_rows_verified(keys[0], g3b, vis_id, 0u, rows, out.data(), &sub, 5000u);
            });
        }
        {
            std::unique_lock<std::mutex> lk(bmu);
            SPOOL_CHECK(bcv.wait_for(lk, std::chrono::milliseconds(5000), [&]() { return pv_count == 5u; }));
        }
        SPOOL_CHECK(sp3.live_io_buffers() == 5u);
        SPOOL_CHECK(sp3.outstanding_io_jobs() == 0u);

        sp3.set_test_pool_stall_threshold_ms(150u);
        sp3.set_test_post_header_barrier(4u);
        sp3.set_test_read_barrier(3u);
        std::mutex to_mu;
        std::condition_variable to_cv;
        uint32_t timed_out_cnt = 0u;
        // Wait until ALL 4 callers in grp return DS41_FAULT_VIS_IO_TIMEOUT BEFORE barrier/buffer
        // release (using 5000ms explicit timeout so even if 3 workers time out via read_barrier,
        // the 4th MUST have fast-failed via IoBufferPool::acquire_wait() in < 2000ms, L1!).
        std::vector<std::thread> grp;
        const auto t_bw = std::chrono::steady_clock::now();
        for (size_t i = 0u; i < 4u; ++i) {
            grp.emplace_back([&]() {
                std::vector<uint16_t> out(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
                uint32_t sub = 0u;
                const ds41_status_t rc = sp3.read_rows_verified(
                    keys[0], g3b, vis_id, 0u, rows, out.data(), &sub, /*io_timeout_ms=*/5000u, never_cancel);
                if (rc == DS41_ERR_INTERNAL && sub == DS41_FAULT_VIS_IO_TIMEOUT) {
                    std::lock_guard<std::mutex> lk(to_mu);
                    ++timed_out_cnt;
                    to_cv.notify_all();
                }
            });
        }
        {
            std::unique_lock<std::mutex> lk(to_mu);
            SPOOL_CHECK(to_cv.wait_for(lk, std::chrono::milliseconds(2000), [&]() { return timed_out_cnt == 4u; }));
        }
        const auto bw_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_bw).count();
        SPOOL_CHECK(bw_ms < 2000);
        SPOOL_CHECK(sp3.test_read_barrier_entered() == 3u);
        SPOOL_CHECK(sp3.queued_io_jobs() == 0u);

        {
            std::lock_guard<std::mutex> lk(bmu);
            rel_pv = true;
        }
        bcv.notify_all();
        sp3.set_test_post_header_barrier(0u);
        sp3.release_test_read_barrier();
        for (auto& t : grp) t.join();
        for (auto& t : t_bufs) t.join();
        sp3.set_test_pre_verify_hook({});
        SPOOL_CHECK(sp3.wait_io_idle_for_test(5000u));
        sp3.shutdown();
        rm_rf_dir(dir3b);
    }

    // Verify 3 stuck workers + 1 free worker does NOT false-trigger pool stall (MEDIUM-4).
    {
        spool.set_test_pool_stall_threshold_ms(100u);
        spool.set_test_read_barrier(3u);
        std::array<std::atomic<bool>, 3> c3{};
        std::vector<std::thread> st3;
        for (size_t i = 0u; i < 3u; ++i) {
            c3[i].store(false, std::memory_order_relaxed);
            st3.emplace_back([&, i]() {
                std::vector<uint16_t> out(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
                uint32_t sub = 0u;
                (void)spool.read_rows_verified(
                    keys[i], gens[i], vis_id, 0u, rows, out.data(), &sub, 5000u,
                    [&, i]() noexcept { return c3[i].load(std::memory_order_acquire); });
            });
            SPOOL_CHECK(spool.wait_test_read_barrier_entered(static_cast<uint32_t>(i + 1u), 5000u));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        std::vector<uint16_t> out4(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
        uint32_t sub4 = 0u;
        SPOOL_CHECK(spool.read_rows_verified(
            keys[4], gens[4], vis_id, 0u, rows, out4.data(), &sub4, 5000u, never_cancel) == DS41_OK);
        SPOOL_CHECK(out4 == pays[4]);
        for (size_t i = 0u; i < 3u; ++i) c3[i].store(true, std::memory_order_release);
        for (auto& t : st3) t.join();
        spool.release_test_read_barrier();
        SPOOL_CHECK(spool.wait_io_idle_for_test(5000u));
        spool.set_test_pool_stall_threshold_ms(ds41::img_spool::kDefaultPoolStallThresholdMs);
    }

    // Verify default kDefaultPoolStallThresholdMs (5000ms): all 4 I/O workers stalled for 2s
    // MUST still succeed without false-triggering DS41_FAULT_VIS_IO_TIMEOUT.
    {
        static_assert(ds41::img_spool::kDefaultPoolStallThresholdMs == 5000u,
                      "default pool stall threshold must tolerate 2s disk stall");
        spool.set_test_read_barrier(4u);
        std::array<ds41_status_t, 4> rcs{};
        std::array<uint32_t, 4> subs{};
        std::array<std::vector<uint16_t>, 4> outs;
        std::vector<std::thread> st4;
        for (size_t i = 0u; i < 4u; ++i) {
            outs[i].assign(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
            st4.emplace_back([&, i]() {
                rcs[i] = spool.read_rows_verified(
                    keys[i], gens[i], vis_id, 0u, rows, outs[i].data(), &subs[i],
                    /*io_timeout_ms=*/5000u, never_cancel);
            });
        }
        SPOOL_CHECK(spool.wait_test_read_barrier_entered(4u, 5000u));
        std::this_thread::sleep_for(std::chrono::milliseconds(2000));
        spool.release_test_read_barrier();
        for (auto& t : st4) t.join();
        for (size_t i = 0u; i < 4u; ++i) {
            SPOOL_CHECK(rcs[i] == DS41_OK && subs[i] == 0u);
            SPOOL_CHECK(outs[i] == pays[i]);
        }
        SPOOL_CHECK(spool.wait_io_idle_for_test(5000u));
    }

    // Verify io_timeout_ms=0 normalizes to kDefaultSpoolIoTimeoutMs (5000ms) even WITHOUT
    // pool-wide stall (1 worker blocked in 1-thread pool with stall threshold disabled, LOW-2).
    {
        ScopedEnvVar one_thr("DS41_IMG_SPOOL_IO_THREADS", "1");
        const std::string dir1 = make_temp_dir("secC_c1_5s");
        DiskImageSpool sp1;
        std::string err1;
        SPOOL_CHECK(sp1.init(dir1, spool_disk_bytes(rows) * 4ULL, &err1));
        const uint64_t g1 = commit_one_key(sp1, keys[0], vis_id, rows, pays[0]);
        sp1.set_test_pool_stall_threshold_ms(0u);
        sp1.set_test_read_barrier(1u);
        std::vector<uint16_t> out1(static_cast<size_t>(rows) * kVisionTextHidden, 0u);
        uint32_t sub1 = 0u;
        const auto t0 = std::chrono::steady_clock::now();
        const ds41_status_t rc1 = sp1.read_rows_verified(
            keys[0], g1, vis_id, 0u, rows, out1.data(), &sub1, /*io_timeout_ms=*/0u, never_cancel);
        const auto ms1 = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        SPOOL_CHECK(rc1 == DS41_ERR_INTERNAL && sub1 == DS41_FAULT_VIS_IO_TIMEOUT);
        SPOOL_CHECK(ms1 >= 4500 && ms1 < 10000);
        sp1.release_test_read_barrier();
        SPOOL_CHECK(sp1.wait_io_idle_for_test(5000u));
        sp1.shutdown();
        rm_rf_dir(dir1);
    }

    // Verify acquire_batch/wait_inflight retain zero-timeout immediate semantics (including
    // capacity exhaustion and waiter paths, < 200ms, L3).
    {
        ds41_spool_key_req_t req{};
        const auto k_miss = make_key(0x39u, 9u);
        std::memcpy(req.spool_key, k_miss.data(), 32u);
        req.rows = rows;
        uint64_t bh_w = 0ULL;
        ds41_spool_key_res_t res_w{};
        SPOOL_CHECK(spool.acquire_batch(&req, 1u, 0u, nullptr, nullptr, &bh_w, &res_w) == DS41_OK);
        SPOOL_CHECK(res_w.state == DS41_SPOOL_KEY_WRITER_OWNED);

        uint64_t bh_r = 0ULL;
        ds41_spool_key_res_t res_r{};
        SPOOL_CHECK(spool.acquire_batch(&req, 1u, 0u, nullptr, nullptr, &bh_r, &res_r) == DS41_OK);
        SPOOL_CHECK(res_r.state == DS41_SPOOL_KEY_WAITER_INFLIGHT);
        const auto tw0 = std::chrono::steady_clock::now();
        SPOOL_CHECK(spool.wait_inflight(bh_r, 0u, nullptr, nullptr, &res_r, 1u) == DS41_ERR_ADMISSION);
        SPOOL_CHECK(std::chrono::steady_clock::now() - tw0 < std::chrono::milliseconds(200));

        // Pin keys[0..4] (5 slots) + bh_w (1 slot) = 6 non-evictable slots out of 16,
        // so acquire_batch(12 keys, 0u) hits capacity shortage and MUST return DS41_ERR_OOM_FLOOR < 200ms!
        ds41_spool_key_req_t pin_reqs[5]{};
        ds41_spool_key_res_t pin_res[5]{};
        for (size_t i = 0u; i < 5u; ++i) {
            std::memcpy(pin_reqs[i].spool_key, keys[i].data(), 32u);
            pin_reqs[i].rows = rows;
        }
        uint64_t bh_pin = 0ULL;
        SPOOL_CHECK(spool.acquire_batch(pin_reqs, 5u, 1000u, nullptr, nullptr, &bh_pin, pin_res) == DS41_OK);
        std::vector<ds41_spool_key_req_t> fill_reqs(12u);
        std::vector<ds41_spool_key_res_t> fill_res(12u);
        for (size_t i = 0u; i < 12u; ++i) {
            const auto kf = make_key(0x80u, static_cast<uint8_t>(i + 1u));
            std::memcpy(fill_reqs[i].spool_key, kf.data(), 32u);
            fill_reqs[i].rows = rows;
        }
        uint64_t bh_fill = 0ULL;
        const auto ta0 = std::chrono::steady_clock::now();
        SPOOL_CHECK(spool.acquire_batch(fill_reqs.data(), 12u, 0u, nullptr, nullptr, &bh_fill, fill_res.data()) == DS41_ERR_OOM_FLOOR);
        SPOOL_CHECK(std::chrono::steady_clock::now() - ta0 < std::chrono::milliseconds(200));
        spool.release_batch(bh_pin);
        spool.release_batch(bh_r);
        spool.release_batch(bh_w);
    }

    spool.shutdown();
    rm_rf_dir(dir);
    std::printf("[PASS] test_secC_case1_stalled_pool_fast_fail\n");
}

// ============================================================================
// §C Case 3 + MEDIUM-1: W acquires (A, B), R waits on (A, B).
// W commits A -> drop_corrupt(A, genA) -> W commits B -> R calls wait_inflight()
// MUST return DS41_ERR_NOT_FOUND with A=NONE (file_gen=0), B=HIT_PINNED,
// peek_batch_pin_meta(A) == false, peek_batch_pin_meta(B) == true,
// and release_batch(R) leaks zero pins / zero pinned_bytes!
// ============================================================================
static void test_secC_case3_retired_corrupt_wait_inflight() {
    const std::string dir = make_temp_dir("secC_c3");
    const auto vis_id = make_key(0x51u, 1u);
    const auto keyA = make_key(0x52u, 2u);
    const auto keyB = make_key(0x53u, 3u);
    const uint32_t rows = 128u;
    const auto payA = make_pattern_rows(rows, 301u);
    const auto payB = make_pattern_rows(rows, 302u);

    DiskImageSpool spool;
    std::string err;
    SPOOL_CHECK(spool.init(dir, spool_disk_bytes(rows) * 8ULL, &err));

    ds41_spool_key_req_t reqs[2]{};
    std::memcpy(reqs[0].spool_key, keyA.data(), 32u);
    reqs[0].rows = rows;
    std::memcpy(reqs[1].spool_key, keyB.data(), 32u);
    reqs[1].rows = rows;

    uint64_t bh_w = 0ULL;
    ds41_spool_key_res_t res_w[2]{};
    SPOOL_CHECK(spool.acquire_batch(reqs, 2u, 1000u, nullptr, nullptr, &bh_w, res_w) == DS41_OK);
    SPOOL_CHECK(res_w[0].state == DS41_SPOOL_KEY_WRITER_OWNED);
    SPOOL_CHECK(res_w[1].state == DS41_SPOOL_KEY_WRITER_OWNED);

    uint64_t bh_r = 0ULL;
    ds41_spool_key_res_t res_r[2]{};
    SPOOL_CHECK(spool.acquire_batch(reqs, 2u, 1000u, nullptr, nullptr, &bh_r, res_r) == DS41_OK);
    SPOOL_CHECK(res_r[0].state == DS41_SPOOL_KEY_WAITER_INFLIGHT);
    SPOOL_CHECK(res_r[1].state == DS41_SPOOL_KEY_WAITER_INFLIGHT);

    // 1) W commits A -> R's pinned_keys records (A, genA).
    uint64_t genA = 0ULL;
    SPOOL_CHECK(spool.commit_key(bh_w, keyA.data(), vis_id.data(), rows, payA.data(), &genA) == DS41_OK);
    SPOOL_CHECK(genA > 0ULL);

    // 2) Concurrent reader discovers A is corrupt -> drop_corrupt(A, genA) moves A to retired_corrupt_.
    spool.drop_corrupt(keyA, genA);

    // 3) W commits B -> R's waiter_keys becomes empty.
    uint64_t genB = 0ULL;
    SPOOL_CHECK(spool.commit_key(bh_w, keyB.data(), vis_id.data(), rows, payB.data(), &genB) == DS41_OK);
    SPOOL_CHECK(genB > 0ULL);

    // 4) R calls wait_inflight() (exercise both should_cancel==nullptr and non-null paths).
    ds41_spool_key_res_t wait_out[2]{};
    const ds41_status_t wrc = spool.wait_inflight(bh_r, 1000u, nullptr, nullptr, wait_out, 2u);
    SPOOL_CHECK(wrc == DS41_ERR_NOT_FOUND);
    SPOOL_CHECK(wait_out[0].state == DS41_SPOOL_KEY_NONE);
    SPOOL_CHECK(wait_out[0].file_gen == 0ULL);
    SPOOL_CHECK(wait_out[1].state == DS41_SPOOL_KEY_HIT_PINNED);
    SPOOL_CHECK(wait_out[1].file_gen == genB);

    // Retrying wait_inflight() (even with n=0 or should_cancel!=nullptr) MUST also fail closed!
    auto never_cancel = [](void*) noexcept -> int { return 0; };
    SPOOL_CHECK(spool.wait_inflight(bh_r, 1000u, never_cancel, nullptr, nullptr, 0u) == DS41_ERR_NOT_FOUND);
    ds41_spool_key_res_t wait_out2[2]{};
    SPOOL_CHECK(spool.wait_inflight(bh_r, 1000u, never_cancel, nullptr, wait_out2, 2u) == DS41_ERR_NOT_FOUND);
    SPOOL_CHECK(wait_out2[0].state == DS41_SPOOL_KEY_NONE);
    SPOOL_CHECK(wait_out2[1].state == DS41_SPOOL_KEY_HIT_PINNED);

    // Peek meta matches: A fails, B succeeds.
    ds41::img_spool::SpoolPinMeta metaA{}, metaB{};
    SPOOL_CHECK(!spool.peek_batch_pin_meta(bh_r, keyA, genA, &metaA));
    SPOOL_CHECK(spool.peek_batch_pin_meta(bh_r, keyB, genB, &metaB));
    SPOOL_CHECK(metaB.rows == rows && metaB.vision_identity_sha256 == vis_id);

    // Release both batches and wait for async unlink -> ZERO pinned_bytes & A retired cleanly!
    spool.release_batch(bh_w);
    spool.release_batch(bh_r);
    SPOOL_CHECK(spool.wait_unlink_idle_for_test(5000u));
    const auto st = spool.stats();
    SPOOL_CHECK(st.pinned_bytes == 0ULL);
    SPOOL_CHECK(st.committed_bytes == spool_disk_bytes(rows)); // Only B remains evictable!
    SPOOL_CHECK(st.evictable_bytes == spool_disk_bytes(rows));

    // Also test the second exit path inside wait_inflight() (when should_cancel != nullptr wakes
    // on commit B right after A was retired).
    {
        const auto keyC = make_key(0x54u, 4u);
        const auto keyD = make_key(0x55u, 5u);
        ds41_spool_key_req_t reqs2[2]{};
        std::memcpy(reqs2[0].spool_key, keyC.data(), 32u); reqs2[0].rows = rows;
        std::memcpy(reqs2[1].spool_key, keyD.data(), 32u); reqs2[1].rows = rows;
        uint64_t bh_w2 = 0ULL, bh_r2 = 0ULL;
        ds41_spool_key_res_t tmp_res[2]{};
        SPOOL_CHECK(spool.acquire_batch(reqs2, 2u, 1000u, nullptr, nullptr, &bh_w2, tmp_res) == DS41_OK);
        SPOOL_CHECK(spool.acquire_batch(reqs2, 2u, 1000u, nullptr, nullptr, &bh_r2, tmp_res) == DS41_OK);

        uint64_t genC = 0ULL;
        SPOOL_CHECK(spool.commit_key(bh_w2, keyC.data(), vis_id.data(), rows, payA.data(), &genC) == DS41_OK);
        spool.drop_corrupt(keyC, genC);

        // Deterministically exercise wait_inflight()'s SECOND exit path (LOW-4):
        // commit key D *inside* should_cancel while spool_mu_ is unlocked, then return 0 (no cancel).
        // wait_inflight() re-locks spool_mu_, sees waiter_keys empty, and exits via the second
        // finalize_wait_results_locked() return, reporting DS41_ERR_NOT_FOUND with C=NONE, D=HIT_PINNED.
        struct CommitOnCancelCtx {
            DiskImageSpool* spool;
            uint64_t bh_w2;
            const uint8_t* keyD;
            const uint8_t* vis_id;
            uint32_t rows;
            const uint16_t* payB;
            uint64_t genD = 0ULL;
            bool committed = false;
        } cb_ctx{&spool, bh_w2, keyD.data(), vis_id.data(), rows, payB.data(), 0ULL, false};
        auto commit_inside_cancel = [](void* raw) noexcept -> int {
            auto* c = static_cast<CommitOnCancelCtx*>(raw);
            if (!c->committed) {
                c->committed = true;
                SPOOL_CHECK(c->spool->commit_key(
                    c->bh_w2, c->keyD, c->vis_id, c->rows, c->payB, &c->genD) == DS41_OK);
            }
            return 0;
        };
        ds41_spool_key_res_t out2[2]{};
        SPOOL_CHECK(spool.wait_inflight(bh_r2, 2000u, commit_inside_cancel, &cb_ctx, out2, 2u) == DS41_ERR_NOT_FOUND);
        SPOOL_CHECK(cb_ctx.committed && cb_ctx.genD > 0ULL);
        SPOOL_CHECK(out2[0].state == DS41_SPOOL_KEY_NONE && out2[0].file_gen == 0ULL);
        SPOOL_CHECK(out2[1].state == DS41_SPOOL_KEY_HIT_PINNED && out2[1].file_gen == cb_ctx.genD);
        spool.release_batch(bh_w2);
        spool.release_batch(bh_r2);
        SPOOL_CHECK(spool.wait_unlink_idle_for_test(5000u));
        SPOOL_CHECK(spool.stats().pinned_bytes == 0ULL);
    }

    spool.shutdown();
    rm_rf_dir(dir);
    std::printf("[PASS] test_secC_case3_retired_corrupt_wait_inflight\n");
}

// ============================================================================
// 4-way Parallel Spool Assembly Tests (Angle 3 §4.1):
//   1. Multi-image (10 images, partial boundary overlaps) A/B parity (parallel=1 vs 0)
//   2. Single-image path (tasks.size() == 1)
//   3. Concurrent external cancellation priority + zero partial output
//   4. Deterministic lowest-prompt-index fault subcode across completion races
//   5. Invalid span / unsorted / overlap / mismatch pre-validation
// ============================================================================
static void test_parallel_spool_assembly() {
    ScopedEnvVar pin_threads("DS41_IMG_SPOOL_IO_THREADS", "4");
    ScopedEnvVar pin_par("DS41_SPOOL_PARALLEL_ASSEMBLE", "1");
    const std::string dir = make_temp_dir("par_asm");
    const auto vis_id = make_key(0x61u, 1u);
    constexpr size_t kNumImgs = 10u;
    const uint32_t rows_per_img = 128u;

    DiskImageSpool spool;
    std::string err;
    SPOOL_CHECK(spool.init(dir, spool_disk_bytes(rows_per_img) * 32ULL, &err));

    std::vector<DiskImageSpool::Key> keys(kNumImgs);
    std::vector<uint64_t> gens(kNumImgs);
    std::vector<std::vector<uint16_t>> pays(kNumImgs);
    std::vector<SpoolPinRef> pins(kNumImgs);
    std::vector<uint32_t> all_pos;

    // Layout: img 0 ends at c_lo (excluded), img 1 straddles c_lo=1000, img 2..8 inside [1000, 5000),
    // img 9 straddles c_hi=5000.
    const uint32_t c_lo = 1000u;
    const uint32_t c_hi = 5000u;
    uint32_t cursor = 800u; // img 0: [800, 928) (outside), img 1: [950, 1078) (overlaps [1000, 1078))
    for (size_t i = 0u; i < kNumImgs; ++i) {
        keys[i] = make_key(0x70u, static_cast<uint8_t>(i + 1u));
        pays[i] = make_pattern_rows(rows_per_img, static_cast<uint32_t>(400u + i));
        gens[i] = commit_one_key(spool, keys[i], vis_id, rows_per_img, pays[i]);

        uint32_t span_start = cursor;
        if (i == 0u) span_start = 800u;
        else if (i == 1u) span_start = 950u;
        else if (i == kNumImgs - 1u) span_start = 4950u;
        else span_start = 1200u + static_cast<uint32_t>(i - 2u) * 300u;
        cursor = span_start + rows_per_img;

        pins[i].key = keys[i];
        pins[i].vision_identity_sha256 = vis_id;
        pins[i].file_gen = gens[i];
        pins[i].span_start = span_start;
        pins[i].span_len = rows_per_img;
    }

    std::vector<uint32_t> exp_pos;
    std::vector<uint16_t> exp_bf16;
    for (size_t i = 0u; i < kNumImgs; ++i) {
        const uint32_t p_lo = pins[i].span_start;
        const uint32_t p_hi = pins[i].span_end();
        if (p_hi <= c_lo || p_lo >= c_hi) continue;
        const uint32_t ov_lo = std::max(p_lo, c_lo);
        const uint32_t ov_hi = std::min(p_hi, c_hi);
        for (uint32_t p = ov_lo; p < ov_hi; ++p) {
            exp_pos.push_back(p);
            const size_t src_row = static_cast<size_t>(p - p_lo);
            const size_t off = src_row * kVisionTextHidden;
            exp_bf16.insert(exp_bf16.end(), pays[i].begin() + off, pays[i].begin() + off + kVisionTextHidden);
        }
    }
    const uint32_t exp_cnt = static_cast<uint32_t>(exp_pos.size());
    SPOOL_CHECK(exp_cnt == 78u + 7u * 128u + 50u);

    AsyncCancelTable ctbl;
    SPOOL_CHECK(ctbl.register_active(101ULL));

    // 1. A/B parity & distinct verification-lane thread count (L4):
    //    default (unset) = parallel (>1 threads); "0" = strictly 1 caller thread; single-image = 1 thread.
    std::vector<uint16_t> bf16_def, bf16_par, bf16_ser;
    std::vector<uint32_t> pos_def, pos_par, pos_ser;
    uint32_t sub_def = 0u, sub_par = 0u, sub_ser = 0u;
    std::mutex tid_mu;
    std::set<std::thread::id> seen_tids;
    spool.set_test_pre_verify_hook([&](uint32_t) {
        std::lock_guard<std::mutex> lk(tid_mu);
        seen_tids.insert(std::this_thread::get_id());
    });
    {
        ::unsetenv("DS41_SPOOL_PARALLEL_ASSEMBLE");
        seen_tids.clear();
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, pins, exp_pos.data(), exp_cnt, c_lo, c_hi,
                        101ULL, &ctbl, bf16_def, pos_def, &sub_def) == SpoolChunkAssembleStatus::kOk);
        SPOOL_CHECK(sub_def == 0u && pos_def == exp_pos && bf16_def == exp_bf16);
        SPOOL_CHECK(seen_tids.size() > 1u); // Default parallel spawns verify lanes!
    }
    {
        ScopedEnvVar par_on("DS41_SPOOL_PARALLEL_ASSEMBLE", "1");
        seen_tids.clear();
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, pins, exp_pos.data(), exp_cnt, c_lo, c_hi,
                        101ULL, &ctbl, bf16_par, pos_par, &sub_par) == SpoolChunkAssembleStatus::kOk);
        SPOOL_CHECK(sub_par == 0u);
        SPOOL_CHECK(pos_par == exp_pos);
        SPOOL_CHECK(bf16_par == exp_bf16);
        SPOOL_CHECK(seen_tids.size() >= 2u && seen_tids.size() <= 4u); // Bounded multi-lane parallelism (L3)
    }
    {
        ScopedEnvVar par_off("DS41_SPOOL_PARALLEL_ASSEMBLE", "0");
        seen_tids.clear();
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, pins, exp_pos.data(), exp_cnt, c_lo, c_hi,
                        101ULL, &ctbl, bf16_ser, pos_ser, &sub_ser) == SpoolChunkAssembleStatus::kOk);
        SPOOL_CHECK(sub_ser == 0u);
        SPOOL_CHECK(pos_ser == exp_pos);
        SPOOL_CHECK(bf16_ser == exp_bf16);
        SPOOL_CHECK(seen_tids.size() == 1u);
        SPOOL_CHECK(*seen_tids.begin() == std::this_thread::get_id());
    }

    // 2. Single-image boundary (c_lo = 1200, c_hi = 1328 -> only pin 2 overlaps -> caller thread only).
    {
        std::vector<uint32_t> s_pos(rows_per_img);
        for (uint32_t r = 0u; r < rows_per_img; ++r) s_pos[r] = 1200u + r;
        std::vector<uint16_t> out_s;
        std::vector<uint32_t> pos_s;
        uint32_t sub_s = 0u;
        seen_tids.clear();
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, pins, s_pos.data(), rows_per_img, 1200u, 1328u,
                        101ULL, &ctbl, out_s, pos_s, &sub_s) == SpoolChunkAssembleStatus::kOk);
        SPOOL_CHECK(pos_s == s_pos && out_s == pays[2]);
        SPOOL_CHECK(seen_tids.size() == 1u && *seen_tids.begin() == std::this_thread::get_id());
    }
    spool.set_test_pre_verify_hook({});

    // 3. Pre-validation checks (unsorted, overlapping, trailing out-of-order after c_hi,
    //    expected_cnt=0 with overlap, duplicate key mismatch, arithmetic overflow, mismatched positions).
    {
        std::vector<uint16_t> out_bad;
        std::vector<uint32_t> pos_bad;
        uint32_t sub_bad = 0u;

        // Provide expected positions matching pins[2] [1200, 1328) + pins[1]'s valid chunk
        // intersection [1000, 1078) so position/count validation would pass and ONLY unsorted triggers (L2).
        std::vector<uint32_t> pin2_pos;
        for (uint32_t r = 0u; r < rows_per_img; ++r) pin2_pos.push_back(pins[2].span_start + r);
        for (uint32_t p = c_lo; p < pins[1].span_end(); ++p) pin2_pos.push_back(p);
        std::vector<SpoolPinRef> unsorted = {pins[2], pins[1]};
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, unsorted, pin2_pos.data(), static_cast<uint32_t>(pin2_pos.size()), c_lo, c_hi,
                        101ULL, &ctbl, out_bad, pos_bad, &sub_bad) == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_bad == DS41_FAULT_VIS_SPOOL_CORRUPT);

        // Overlapping pins where first pin matches pin2_pos[0..127], second pin overlaps first:
        pin2_pos.resize(rows_per_img * 2u);
        for (uint32_t r = 0u; r < rows_per_img; ++r) pin2_pos[rows_per_img + r] = pins[2].span_start + r;
        std::vector<SpoolPinRef> overlapping = {pins[2], pins[2]};
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, overlapping, pin2_pos.data(), rows_per_img * 2u, c_lo, c_hi,
                        101ULL, &ctbl, out_bad, pos_bad, &sub_bad) == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_bad == DS41_FAULT_VIS_SPOOL_CORRUPT);

        // Trailing out-of-order pin after a >= c_hi pin (MEDIUM-8):
        SpoolPinRef p_after = pins[2];
        p_after.span_start = c_hi + 100u;
        SpoolPinRef p_back = pins[3];
        p_back.span_start = pins[2].span_end() + 10u;
        std::vector<uint32_t> only_p2(rows_per_img);
        for (uint32_t r = 0u; r < rows_per_img; ++r) only_p2[r] = pins[2].span_start + r;
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, {pins[2], p_after, p_back}, only_p2.data(), rows_per_img, c_lo, c_hi,
                        101ULL, &ctbl, out_bad, pos_bad, &sub_bad) == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_bad == DS41_FAULT_VIS_SPOOL_CORRUPT);

        // expected_cnt == 0 with an overlapping pin MUST fail closed (MEDIUM-8):
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, {pins[2]}, nullptr, 0u, c_lo, c_hi,
                        101ULL, &ctbl, out_bad, pos_bad, &sub_bad) == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_bad == DS41_FAULT_VIS_SPOOL_CORRUPT);

        // Duplicate key in same chunk with conflicting vision_identity_sha256 or span_len MUST fail precheck (M3):
        SpoolPinRef dup_bad = pins[2];
        dup_bad.span_start = pins[2].span_end() + 10u;
        dup_bad.vision_identity_sha256[0] ^= 0xFFu;
        std::vector<uint32_t> dup_pos(rows_per_img * 2u);
        for (uint32_t r = 0u; r < rows_per_img; ++r) dup_pos[r] = pins[2].span_start + r;
        for (uint32_t r = 0u; r < rows_per_img; ++r) dup_pos[rows_per_img + r] = dup_bad.span_start + r;
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, {pins[2], dup_bad}, dup_pos.data(), rows_per_img * 2u, c_lo, c_hi,
                        101ULL, &ctbl, out_bad, pos_bad, &sub_bad) == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_bad == DS41_FAULT_VIS_SPOOL_CORRUPT);

        // Conflicting span_len on duplicate key in same chunk (M3): MUST fail in precheck and
        // MUST NOT retire pins[2] as corrupt!
        SpoolPinRef dup_len_bad = pins[2];
        dup_len_bad.span_start = pins[2].span_end() + 10u;
        dup_len_bad.span_len = rows_per_img + 1u;
        std::vector<uint32_t> dup_len_pos(rows_per_img + dup_len_bad.span_len);
        for (uint32_t r = 0u; r < rows_per_img; ++r) dup_len_pos[r] = pins[2].span_start + r;
        for (uint32_t r = 0u; r < dup_len_bad.span_len; ++r) dup_len_pos[rows_per_img + r] = dup_len_bad.span_start + r;
        const uint64_t drops_pre = spool.stats().corrupt_drops_total;
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, {pins[2], dup_len_bad}, dup_len_pos.data(),
                        static_cast<uint32_t>(dup_len_pos.size()), c_lo, c_hi,
                        101ULL, &ctbl, out_bad, pos_bad, &sub_bad) == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_bad == DS41_FAULT_VIS_SPOOL_CORRUPT);
        SPOOL_CHECK(spool.stats().corrupt_drops_total == drops_pre);

        // M3 + L3: expected_cnt == 0 rejects non-overlapping invalid/conflicting pins AND
        // entry cancellation wins cleanly with empty output:
        SpoolPinRef out_ovf = pins[0];
        out_ovf.span_len = 0u;
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, {pins[0], out_ovf}, nullptr, 0u, c_lo, c_hi,
                        101ULL, &ctbl, out_bad, pos_bad, &sub_bad) == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_bad == DS41_FAULT_VIS_SPOOL_CORRUPT);
        SPOOL_CHECK(ctbl.register_active(303ULL));
        SPOOL_CHECK(ctbl.mark_cancel_async_checked(303ULL) == ds41::vision_submit::CancelMarkStatus::kOk);
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, {pins[0]}, nullptr, 0u, c_lo, c_hi,
                        303ULL, &ctbl, out_bad, pos_bad, &sub_bad) == SpoolChunkAssembleStatus::kCancelled);
        ctbl.unregister_active(303ULL);

        // Arithmetic overflow check with all 15 valid expected_pos [0xFFFFFFF0..0xFFFFFFFE] (L2):
        SpoolPinRef ovf = pins[2];
        ovf.span_start = 0xFFFFFFF0u;
        ovf.span_len = 32u;
        std::vector<uint32_t> ovf_pos(15u);
        for (uint32_t i = 0u; i < 15u; ++i) ovf_pos[i] = 0xFFFFFFF0u + i;
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, {ovf}, ovf_pos.data(), 15u, 0xFFFFFFE0u, 0xFFFFFFFFu,
                        101ULL, &ctbl, out_bad, pos_bad, &sub_bad) == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_bad == DS41_FAULT_VIS_SPOOL_CORRUPT);

        std::vector<uint32_t> bad_pos = exp_pos;
        bad_pos[10] ^= 1u;
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, pins, bad_pos.data(), exp_cnt, c_lo, c_hi,
                        101ULL, &ctbl, out_bad, pos_bad, &sub_bad) == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_bad == DS41_FAULT_VIS_SPOOL_CORRUPT);
    }

    // 3b. Shared chunk deadline across multi-image waves (each individual read < 60ms,
    //     cumulative > 60ms -> MUST fail with DS41_FAULT_VIS_IO_TIMEOUT, LOW-2).
    {
        spool.set_test_inject_read_delay_ms(35u);
        std::vector<uint16_t> out_dl;
        std::vector<uint32_t> pos_dl;
        uint32_t sub_dl = 0u;
        const auto ast_dl = assemble_spool_chunk_rows(
            spool, pins, exp_pos.data(), exp_cnt, c_lo, c_hi,
            101ULL, &ctbl, out_dl, pos_dl, &sub_dl, /*io_timeout_ms=*/60u);
        spool.set_test_inject_read_delay_ms(0u);
        SPOOL_CHECK(ast_dl == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_dl == DS41_FAULT_VIS_IO_TIMEOUT);
        SPOOL_CHECK(pos_dl.empty());
    }

    // 4. Concurrent external cancel during multi-image parallel assemble -> kCancelled wins
    //    deterministically EVEN AFTER another lane has ALREADY recorded a corrupt fault (M5),
    //    and out_positions remains empty!
    //    Setup: lane idx 0 reads a healthy 2-block (512-row) file and pauses in pre_verify_hook(1).
    //    Lane idx 1 reads a 1-block corrupt file on disk -> fails SHA-256 (corrupt_drops_total +1)
    //    and records DS41_FAULT_VIS_SPOOL_CORRUPT BEFORE external cancel is marked!
    {
        SPOOL_CHECK(ctbl.register_active(202ULL));
        const uint32_t big_rows = 512u;
        const auto k_big0 = make_key(0x7Cu, 90u);
        const auto pay_big0 = make_pattern_rows(big_rows, 901u);
        const uint64_t g_big0 = commit_one_key(spool, k_big0, vis_id, big_rows, pay_big0);

        const auto k_bad1 = make_key(0x7Du, 91u);
        const auto pay_bad1 = make_pattern_rows(rows_per_img, 902u);
        const uint64_t g_bad1 = commit_one_key(spool, k_bad1, vis_id, rows_per_img, pay_bad1);
        {
            const std::string bad1_path = spool.vsp_path_for(k_bad1, g_bad1);
            const int fd1 = ::open(bad1_path.c_str(), O_RDWR);
            SPOOL_CHECK(fd1 >= 0);
            const off_t off1 = static_cast<off_t>(spool_header_bytes(rows_per_img)) + 16;
            uint8_t b = 0u;
            SPOOL_CHECK(::pread(fd1, &b, 1u, off1) == 1);
            b ^= 0x5Au;
            SPOOL_CHECK(::pwrite(fd1, &b, 1u, off1) == 1);
            ::close(fd1);
        }

        std::vector<SpoolPinRef> c_pins(4u);
        c_pins[0] = SpoolPinRef{k_big0, vis_id, g_big0, 1000u, big_rows};
        c_pins[1] = SpoolPinRef{k_bad1, vis_id, g_bad1, 1600u, rows_per_img};
        c_pins[2] = pins[4];
        c_pins[2].span_start = 1800u;
        c_pins[3] = pins[5];
        c_pins[3].span_start = 2000u;
        std::vector<uint32_t> c_pos;
        for (const auto& p : c_pins) {
            for (uint32_t x = p.span_start; x < p.span_end(); ++x) c_pos.push_back(x);
        }

        std::mutex b1_mu;
        std::condition_variable b1_cv;
        bool in_b1 = false;
        bool rel_b1 = false;
        spool.set_test_pre_verify_hook([&](uint32_t blk_idx) {
            if (blk_idx == 1u) {
                std::unique_lock<std::mutex> lk(b1_mu);
                in_b1 = true;
                b1_cv.notify_all();
                b1_cv.wait(lk, [&]() { return rel_b1; });
            }
        });
        const uint64_t drops_before = spool.stats().corrupt_drops_total;
        std::vector<uint16_t> out_c;
        std::vector<uint32_t> pos_c;
        uint32_t sub_c = 99u;
        SpoolChunkAssembleStatus st_c = SpoolChunkAssembleStatus::kOk;
        std::thread worker([&]() {
            st_c = assemble_spool_chunk_rows(
                spool, c_pins, c_pos.data(), static_cast<uint32_t>(c_pos.size()), 1000u, 3000u,
                202ULL, &ctbl, out_c, pos_c, &sub_c, 5000u);
        });
        {
            std::unique_lock<std::mutex> lk(b1_mu);
            SPOOL_CHECK(b1_cv.wait_for(lk, std::chrono::milliseconds(5000), [&]() { return in_b1; }));
        }
        // Wait until lane 1's SHA-256 mismatch retired & physically unlinked k_bad1,
        // and allow lane 1 to exit read_rows_verified_until & record results[1] before cancelling 202ULL (L2).
        const auto td = std::chrono::steady_clock::now();
        while (spool.stats().corrupt_drops_total < drops_before + 1ULL ||
               ::access(spool.vsp_path_for(k_bad1, g_bad1).c_str(), F_OK) == 0) {
            SPOOL_CHECK(std::chrono::steady_clock::now() - td < std::chrono::milliseconds(5000));
            std::this_thread::yield();
        }
        SPOOL_CHECK(spool.wait_unlink_idle_for_test(5000u));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        SPOOL_CHECK(ctbl.mark_cancel_async_checked(202ULL) == ds41::vision_submit::CancelMarkStatus::kOk);
        {
            std::lock_guard<std::mutex> lk(b1_mu);
            rel_b1 = true;
        }
        b1_cv.notify_all();
        worker.join();
        spool.set_test_pre_verify_hook({});
        SPOOL_CHECK(st_c == SpoolChunkAssembleStatus::kCancelled);
        SPOOL_CHECK(sub_c == 0u);
        SPOOL_CHECK(pos_c.empty());
        SPOOL_CHECK(spool.wait_io_idle_for_test(5000u));
        SPOOL_CHECK(spool.wait_unlink_idle_for_test(5000u));
        ctbl.unregister_active(202ULL);
    }

    // 5. Deterministic lowest-prompt-index fault subcode across completion races:
    //    - Pin 2 (index 1 in chunk) has wrong vision_identity_sha256 -> fast CORRUPT!
    //    - Pin 1 (index 0 in chunk) has EIO injected on payload OR timeout -> slower IO_TIMEOUT!
    //    Wait: pin 1 (idx 0) has IO_TIMEOUT, pin 2 (idx 1) has CORRUPT (which fails in lock without I/O,
    //    far faster than pin 1!). Lowest failing prompt-order index is idx 0 -> MUST return IO_TIMEOUT!
    {
        std::vector<SpoolPinRef> race_pins(pins.begin() + 1, pins.begin() + 5); // 4 overlapping pins
        std::vector<uint32_t> r_pos;
        for (const auto& p : race_pins) {
            const uint32_t ov_lo = std::max(p.span_start, c_lo);
            const uint32_t ov_hi = std::min(p.span_end(), c_hi);
            for (uint32_t x = ov_lo; x < ov_hi; ++x) r_pos.push_back(x);
        }
        const uint32_t r_cnt = static_cast<uint32_t>(r_pos.size());

        // Case 5a: idx 0 gets slow IO_TIMEOUT (via pread delay + tight timeout or EIO after delay),
        // while idx 1 gets instant CORRUPT (identity mismatch -> rejected immediately before header I/O).
        // Because idx 0 < idx 1, idx 0 MUST NOT be sibling-cancelled, and MUST report DS41_FAULT_VIS_IO_TIMEOUT!
        // Note: identity mismatch in pin 1 would retire keys[2], so use a separate temp key for corruption!
        const auto k_corrupt = make_key(0x7Fu, 99u);
        const uint64_t g_corrupt = commit_one_key(spool, k_corrupt, vis_id, rows_per_img, pays[0]);
        race_pins[1].key = k_corrupt;
        race_pins[1].file_gen = g_corrupt;
        race_pins[1].vision_identity_sha256[0] ^= 0xFFu; // instant CORRUPT on idx 1!
        spool.set_test_inject_payload_pread_errno(EIO);
        // idx 0 (and idx 2, 3) will hit payload EIO (DS41_FAULT_VIS_IO_TIMEOUT), while idx 1 hits instant CORRUPT.
        // Delay idx 0 slightly? Actually even without delay or with pre_verify_hook / read_delay_ms=20:
        const uint64_t drops_before = spool.stats().corrupt_drops_total;
        spool.set_test_inject_read_delay_ms(40u);
        std::vector<uint16_t> out_r;
        std::vector<uint32_t> pos_r;
        uint32_t sub_r = 0u;
        const auto t_race0 = std::chrono::steady_clock::now();
        const auto st_r = assemble_spool_chunk_rows(
            spool, race_pins, r_pos.data(), r_cnt, c_lo, c_hi,
            101ULL, &ctbl, out_r, pos_r, &sub_r, 5000u);
        const auto race_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_race0).count();
        spool.set_test_inject_read_delay_ms(0u);
        spool.set_test_inject_payload_pread_errno(0);
        SPOOL_CHECK(st_r == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_r == DS41_FAULT_VIS_IO_TIMEOUT);
        SPOOL_CHECK(race_ms >= 30);
        SPOOL_CHECK(spool.stats().corrupt_drops_total == drops_before + 1ULL);
        SPOOL_CHECK(pos_r.empty());

        // Case 5b: Reverse — idx 0 is CORRUPT (corrupt payload byte on disk + 25ms delay) while idx 1
        // fails immediately with EIO (IO_TIMEOUT) or wrong identity! Actually if we corrupt idx 0's file
        // on disk with a 25ms read delay, and idx 1 hits instant EIO? Wait: payload_pread_errno is global.
        // Instead: corrupt idx 0's file on disk (with read_delay_ms=30 so idx 0 takes 30ms to hash-fail
        // with CORRUPT), while idx 1 has mismatched identity? Wait: mismatched identity fails in 0ms
        // WITHOUT delay! So idx 1 fails in 0ms with CORRUPT (same code), OR use wrong-gen + OOM?
        // Better: idx 0 has mismatched identity (CORRUPT, instant? No, we want idx 0 SLOWER than idx 1!).
        // Corrupt idx 0 on disk + read_delay_ms=25ms -> idx 0 takes 25ms then returns CORRUPT!
        // Meanwhile idx 1 has invalid/uncommitted file_gen? No, that's also CORRUPT.
        // What gives idx 1 a DIFFERENT fault code faster than 25ms?
        // Set io_timeout_ms = 5000, wait: if idx 0 fails with CORRUPT after 25ms, and idx 1 has
        // wrong identity? That's also CORRUPT. How about testing idx 0 = CORRUPT (via bad byte on disk)
        // vs idx 1 = IO_TIMEOUT? Wait: we already proved idx 0 (slow IO_TIMEOUT) beats idx 1 (fast CORRUPT)!
        // That directly proves:
        //   (1) idx 1's faster failure does NOT cancel idx 0, AND
        //   (2) idx 0's subcode (IO_TIMEOUT) deterministically wins over idx 1's faster subcode (CORRUPT)!
        // Let's also verify bit-flip corruption on idx 0 with healthy idx 1..3 returns DS41_FAULT_VIS_SPOOL_CORRUPT!
        const auto k_bad0 = make_key(0x7Eu, 98u);
        const uint64_t g_bad0 = commit_one_key(spool, k_bad0, vis_id, rows_per_img, pays[0]);
        const std::string bad_path = spool.vsp_path_for(k_bad0, g_bad0);
        const int bfd = ::open(bad_path.c_str(), O_RDWR);
        SPOOL_CHECK(bfd >= 0);
        const off_t boff = static_cast<off_t>(spool_header_bytes(rows_per_img)) + 32;
        uint8_t bval = 0u;
        SPOOL_CHECK(::pread(bfd, &bval, 1u, boff) == 1);
        bval ^= 0x42u;
        SPOOL_CHECK(::pwrite(bfd, &bval, 1u, boff) == 1);
        ::close(bfd);

        race_pins[0].key = k_bad0;
        race_pins[0].file_gen = g_bad0;
        race_pins[1] = pins[2];
        uint32_t sub_c0 = 0u;
        SPOOL_CHECK(assemble_spool_chunk_rows(
                        spool, race_pins, r_pos.data(), r_cnt, c_lo, c_hi,
                        101ULL, &ctbl, out_r, pos_r, &sub_c0, 5000u) == SpoolChunkAssembleStatus::kFault);
        SPOOL_CHECK(sub_c0 == DS41_FAULT_VIS_SPOOL_CORRUPT);
        SPOOL_CHECK(pos_r.empty());
    }

    // 6. Concurrent spool.shutdown() during assemble_spool_chunk_rows() -> returns kCancelled!
    {
        spool.set_test_read_barrier(4u);
        std::vector<uint16_t> out_sd;
        std::vector<uint32_t> pos_sd;
        uint32_t sub_sd = 0u;
        SpoolChunkAssembleStatus st_sd = SpoolChunkAssembleStatus::kOk;
        std::thread worker([&]() {
            st_sd = assemble_spool_chunk_rows(
                spool, pins, exp_pos.data(), exp_cnt, c_lo, c_hi,
                101ULL, &ctbl, out_sd, pos_sd, &sub_sd, 5000u);
        });
        SPOOL_CHECK(spool.wait_test_read_barrier_entered(4u, 5000u));
        spool.shutdown();
        worker.join();
        spool.release_test_read_barrier();
        SPOOL_CHECK(st_sd == SpoolChunkAssembleStatus::kCancelled);
        SPOOL_CHECK(pos_sd.empty());
    }
    // 6b (R4 M2 + M4): ETIMEDOUT maps to DS41_FAULT_VIS_IO_TIMEOUT (not OOM), and
    // 0-arg shutdown() + init() during assemble_spool_chunk_rows() returns kCancelled (NOT SPOOL_CORRUPT).
    {
        SPOOL_CHECK(spool.init(dir, spool_disk_bytes(rows_per_img) * 32ULL, &err));
        for (size_t i = 0u; i < kNumImgs; ++i) {
            ds41_spool_key_req_t req{};
            std::memcpy(req.spool_key, keys[i].data(), 32u);
            req.rows = rows_per_img;
            uint64_t bh = 0ULL;
            ds41_spool_key_res_t res{};
            SPOOL_CHECK(spool.acquire_batch(&req, 1u, 1000u, nullptr, nullptr, &bh, &res) == DS41_OK);
            gens[i] = res.file_gen;
            pins[i].file_gen = gens[i];
            spool.release_batch(bh);
        }
        // M4: ETIMEDOUT -> DS41_FAULT_VIS_IO_TIMEOUT
        {
            spool.set_test_inject_payload_pread_errno(ETIMEDOUT);
            std::vector<uint16_t> out_to(static_cast<size_t>(rows_per_img) * kVisionTextHidden, 0u);
            uint32_t sub_to = 0u;
            SPOOL_CHECK(spool.read_rows_verified(
                keys[2], gens[2], vis_id, 0u, rows_per_img, out_to.data(), &sub_to, 5000u) == DS41_ERR_INTERNAL);
            SPOOL_CHECK(sub_to == DS41_FAULT_VIS_IO_TIMEOUT);
            spool.set_test_inject_payload_pread_errno(0);
        }
        // M2: Lifecycle switch via 0-arg shutdown() + init() during assemble_spool_chunk_rows() -> kCancelled!
        std::mutex lc_mu;
        std::condition_variable lc_cv;
        std::atomic<bool> in_lc_pv{false};
        bool rel_lc_pv = false;
        spool.set_test_pre_verify_hook([&](uint32_t) {
            bool exp = false;
            if (in_lc_pv.compare_exchange_strong(exp, true, std::memory_order_acq_rel)) {
                std::unique_lock<std::mutex> lk(lc_mu);
                lc_cv.notify_all();
                lc_cv.wait(lk, [&]() { return rel_lc_pv; });
            }
        });
        std::vector<uint16_t> out_lc;
        std::vector<uint32_t> pos_lc;
        uint32_t sub_lc = 0u;
        SpoolChunkAssembleStatus st_lc = SpoolChunkAssembleStatus::kOk;
        std::thread lc_w([&]() {
            st_lc = assemble_spool_chunk_rows(
                spool, pins, exp_pos.data(), exp_cnt, c_lo, c_hi,
                101ULL, &ctbl, out_lc, pos_lc, &sub_lc, 5000u);
        });
        {
            std::unique_lock<std::mutex> lk(lc_mu);
            SPOOL_CHECK(lc_cv.wait_for(lk, std::chrono::milliseconds(5000), [&]() {
                return in_lc_pv.load(std::memory_order_acquire);
            }));
        }
        spool.shutdown();
        SPOOL_CHECK(spool.init(dir, spool_disk_bytes(rows_per_img) * 32ULL, &err));
        {
            std::lock_guard<std::mutex> lk(lc_mu);
            rel_lc_pv = true;
        }
        lc_cv.notify_all();
        lc_w.join();
        spool.set_test_pre_verify_hook({});
        SPOOL_CHECK(st_lc == SpoolChunkAssembleStatus::kCancelled);
        SPOOL_CHECK(pos_lc.empty());
        spool.shutdown();
    }

    rm_rf_dir(dir);
    std::printf("[PASS] test_parallel_spool_assembly\n");
}

} // namespace

int main() {
    test_secC_case1_stalled_pool_fast_fail();
    test_secC_case3_retired_corrupt_wait_inflight();
    test_parallel_spool_assembly();
    std::printf("test_img_spool_host: OK\n");
    return 0;
}
