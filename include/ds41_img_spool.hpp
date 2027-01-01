#pragma once
// ============================================================================
// include/ds41_img_spool.hpp — 16 GiB SSD DiskImageSpool (C01 / T09 / T18 / T19)
//
// Zero-CUDA C++17 implementation owned exclusively by Face-2.
// Guarantees:
//   - Directory 0700, .tmp/.vsp files 0600, default DS41_IMG_SPOOL_GIB=16.
//   - Startup scan cleans residual .tmp.*, validates .vsp headers (keeping only
//     the newest valid generation per spool_key), and trims excess files by
//     mtime without wiping valid entries.
//   - .vsp binary format binds magic, version=1, spool_key[32],
//     vision_identity_sha256[32], file_gen, rows, payload_bytes, block_rows=256,
//     block_sha256[ceil(rows/256)] (using exact spool_block_row_len(rows, idx)),
//     and header_sha256.
//   - Four mutually exclusive capacity buckets (4 KiB disk-aligned with header):
//       committed_bytes (= pinned_bytes + evictable_bytes)
//       + temp_bytes + reserved_bytes <= cap_bytes.
//   - Single-lock all-or-nothing acquire_batch() (T18 deadlock-free: never holds
//     any pin or writer slot while waiting for space).
//   - Single-writer coalescing + 2-phase write-then-wait acyclic protocol (T19):
//     commit_key writes .tmp.<gen> -> fsync + DONTNEED -> rename -> dir fsync
//     -> atomic temp->committed with initial pin_count = 1 + waiters (zero
//     eviction window); wait_inflight rejects callers holding WRITER_OWNED keys.
//   - read_rows_verified verifies header key/gen/identity and per-256-row block
//     SHA-256 in an independent 2.5 MiB staging buffer, drops corrupt entries
//     automatically, and reports DS41_FAULT_VIS_SPOOL_CORRUPT.
// ============================================================================

#include "ds41_fast.h"
#include "ds41_sha256.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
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
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ds41::vision_tx {

// Four independent vision capacity domains (never conflated across semantics; C01).
inline constexpr uint32_t kVisionSpoolMaxImagesPerReq  = 128u;
inline constexpr uint32_t kVisionSpoolMaxTokensPerReq  = 131072u; // 131,072 * 5120 * 2 B = 1,280 MiB = 1.25 GiB
inline constexpr uint32_t kVisionNativeMaxImagesPerReq = 128u;
inline constexpr uint32_t kVisionNativeMaxTokensPerReq = 26214u;
inline constexpr uint32_t kVisionChunkMaxRows          = 16384u;  // 16,384 * 5120 * 2 B = 160 MiB per rank
inline constexpr uint64_t kVisionRowBytesBf16          = 5120ULL * 2ULL;

enum class VisionStorageKind : uint8_t {
    kNone          = 0u,
    kNativeDevice  = 1u,
    kExternalSpool = 2u,
};

enum class VisionTxState : uint8_t {
    kIdle        = 0u,
    kStaging     = 1u,
    kPublished   = 2u,
    kForwarding  = 3u,
    kSuspended   = 4u,
    kFenced      = 5u,
    kQuarantined = 6u,
};

struct SpoolPinRef {
    std::array<uint8_t, 32> key{};
    std::array<uint8_t, 32> vision_identity_sha256{};
    uint64_t file_gen = 0ULL;
    uint32_t span_start = 0u;
    uint32_t span_len = 0u;

    uint32_t span_end() const noexcept { return span_start + span_len; }
    bool valid() const noexcept { return file_gen != 0ULL && span_len > 0u; }
};

// Move-only transaction ownership record shared across rank 0, worker, and PrefillSliceRun (C03 / M03).
// Moving transfers ownership cleanly and resets the moved-from source to kIdle so two objects
// can NEVER simultaneously claim active transaction / slab / pin ownership.
struct VisionChunkTx {
    VisionTxState state = VisionTxState::kIdle;
    uint32_t seq = 0u;
    uint32_t slice_gen = 0u;
    bool is_roce = false;
    bool slab_leased = false;
    bool host_stage_busy = false;
    bool ev_recorded = false;
    void* done_ev = nullptr; // Non-owning cudaEvent_t handle (event lifecycle owned by engine)
    std::chrono::steady_clock::time_point tx_tp{};
    std::vector<SpoolPinRef> active_pins;

    VisionChunkTx() = default;
    VisionChunkTx(const VisionChunkTx&) = delete;
    VisionChunkTx& operator=(const VisionChunkTx&) = delete;

    VisionChunkTx(VisionChunkTx&& o) noexcept
        : state(std::exchange(o.state, VisionTxState::kIdle)),
          seq(std::exchange(o.seq, 0u)),
          slice_gen(std::exchange(o.slice_gen, 0u)),
          is_roce(std::exchange(o.is_roce, false)),
          slab_leased(std::exchange(o.slab_leased, false)),
          host_stage_busy(std::exchange(o.host_stage_busy, false)),
          ev_recorded(std::exchange(o.ev_recorded, false)),
          done_ev(std::exchange(o.done_ev, nullptr)),
          tx_tp(std::exchange(o.tx_tp, std::chrono::steady_clock::time_point{})),
          active_pins(std::move(o.active_pins)) {
        o.active_pins.clear();
    }

    VisionChunkTx& operator=(VisionChunkTx&& o) noexcept {
        if (this != &o) {
            state = std::exchange(o.state, VisionTxState::kIdle);
            seq = std::exchange(o.seq, 0u);
            slice_gen = std::exchange(o.slice_gen, 0u);
            is_roce = std::exchange(o.is_roce, false);
            slab_leased = std::exchange(o.slab_leased, false);
            host_stage_busy = std::exchange(o.host_stage_busy, false);
            ev_recorded = std::exchange(o.ev_recorded, false);
            done_ev = std::exchange(o.done_ev, nullptr);
            tx_tp = std::exchange(o.tx_tp, std::chrono::steady_clock::time_point{});
            active_pins = std::move(o.active_pins);
            o.active_pins.clear();
        }
        return *this;
    }

    void reset_to_idle() noexcept {
        state = VisionTxState::kIdle;
        seq = 0u;
        slice_gen = 0u;
        is_roce = false;
        slab_leased = false;
        host_stage_busy = false;
        ev_recorded = false;
        tx_tp = std::chrono::steady_clock::time_point{};
        active_pins.clear();
    }

    void mark_quarantined() noexcept {
        state = VisionTxState::kQuarantined;
        slab_leased = true; // Never reuse slab once quarantined
    }

    bool active() const noexcept {
        return state != VisionTxState::kIdle && state != VisionTxState::kQuarantined;
    }
    bool quarantined() const noexcept { return state == VisionTxState::kQuarantined; }
};

} // namespace ds41::vision_tx

namespace ds41::img_spool {

inline constexpr uint32_t kSpoolBlockRows       = 256u; // Per-256-row block SHA-256 verification unit
inline constexpr uint32_t kSpoolFormatVersion   = 1u;
inline constexpr uint32_t kSpoolFixedHeaderSize = 112u;
inline constexpr uint64_t kSpoolDiskBlockAlign  = 4096ULL;
inline constexpr uint64_t kDefaultSpoolGiB      = 16ULL;
inline constexpr uint32_t kSpoolMaxRowsPerKey   = ds41::vision_tx::kVisionChunkMaxRows; // 16384 (production image <= 1024)
inline constexpr uint32_t kDefaultSpoolIoTimeoutMs     = 5000u;
inline constexpr uint32_t kDefaultPoolStallThresholdMs = 5000u;
inline constexpr char     kSpoolMagic[8]        = {'D', 'S', '4', '1', 'V', 'S', 'P', '1'};

// Exact row count covered by block `block_idx` (M02: never 0 for multiples of 256 like rows=1024!).
inline constexpr uint32_t spool_block_row_len(uint32_t total_rows, uint32_t block_idx) noexcept {
    const uint32_t start = block_idx * kSpoolBlockRows;
    if (start >= total_rows) return 0u;
    const uint32_t rem = total_rows - start;
    return rem < kSpoolBlockRows ? rem : kSpoolBlockRows;
}

inline constexpr uint32_t spool_num_blocks(uint32_t total_rows) noexcept {
    return (total_rows == 0u) ? 0u : ((total_rows + kSpoolBlockRows - 1u) / kSpoolBlockRows);
}

inline constexpr uint32_t spool_header_bytes(uint32_t total_rows) noexcept {
    return kSpoolFixedHeaderSize + spool_num_blocks(total_rows) * 32u + 32u;
}

inline constexpr uint64_t spool_align_4k(uint64_t n) noexcept {
    return (n + (kSpoolDiskBlockAlign - 1ULL)) & ~(kSpoolDiskBlockAlign - 1ULL);
}

// Total disk footprint billed against cap_bytes (header + payload, rounded up to 4 KiB).
inline constexpr uint64_t spool_disk_bytes(uint32_t total_rows) noexcept {
    if (total_rows == 0u) return 0ULL;
    const uint64_t hdr = static_cast<uint64_t>(spool_header_bytes(total_rows));
    const uint64_t pay = static_cast<uint64_t>(total_rows) * ds41::vision_tx::kVisionRowBytesBf16;
    return spool_align_4k(hdr + pay);
}

inline std::string default_spool_dir() {
    const char* env = std::getenv("DS41_IMG_SPOOL_DIR");
    if (env && env[0] != '\0') return std::string(env);
    return "/var/lib/ds41-img-spool";
}

inline uint64_t default_spool_cap_bytes() noexcept {
    const char* env = std::getenv("DS41_IMG_SPOOL_CAP_GIB");
    if (!env || env[0] == '\0') env = std::getenv("DS41_IMG_SPOOL_GIB");
    uint64_t gib = kDefaultSpoolGiB;
    if (env && env[0] != '\0') {
        char* end = nullptr;
        const unsigned long long v = std::strtoull(env, &end, 10);
        if (end && end != env && *end == '\0' && v > 0ULL && v <= 4096ULL) {
            gib = static_cast<uint64_t>(v);
        }
    }
    return gib * 1024ULL * 1024ULL * 1024ULL;
}

// Metadata returned atomically when engine clones a verified Spool pin (M05).
struct SpoolPinMeta {
    std::array<uint8_t, 32> vision_identity_sha256{};
    uint32_t rows = 0u;
};

// P1-5 / LOW-02: Lightweight per-instance SHA-256 and I/O telemetry snapshot.
// Cumulative counters (commit_calls, commit_keys, commit_bytes, dir_fsync_count,
// read_calls, read_bytes, blocks_verified, and all *_total fields) are
// monotonically non-decreasing across init() restarts on the same DiskImageSpool
// instance; last_*_ns fields record the most recent operation duration and may
// increase or decrease. Each field is backed by an independent
// std::atomic<uint64_t> updated with memory_order_relaxed; snapshots are
// approximate telemetry with no cross-field linearizability guarantee.
struct SpoolPerfStats {
    uint64_t commit_calls = 0ULL;
    uint64_t commit_keys = 0ULL;
    uint64_t commit_bytes = 0ULL;
    uint64_t commit_sha_ns_total = 0ULL;
    uint64_t commit_io_ns_total = 0ULL;
    uint64_t last_commit_sha_ns = 0ULL;
    uint64_t last_commit_io_ns = 0ULL;

    uint64_t dir_fsync_count = 0ULL;
    uint64_t dir_fsync_ns_total = 0ULL;
    uint64_t last_dir_fsync_ns = 0ULL;

    uint64_t read_calls = 0ULL;
    uint64_t read_bytes = 0ULL;
    uint64_t blocks_verified = 0ULL;
    uint64_t read_sha_ns_total = 0ULL;
    uint64_t read_io_ns_total = 0ULL;
    uint64_t last_read_sha_ns = 0ULL;
    uint64_t last_read_io_ns = 0ULL;
};

namespace detail {

// P0-2: Hardware-accelerated FIPS 180-4 SHA-256 via ds41::sha256::of (ARMv8 crypto when supported,
// byte-exact portable fallback otherwise; zero arm_neon.h dependency for CUDA TU compatibility).
inline std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) noexcept {
    return ::ds41::sha256::of(data, len);
}

inline void put_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void put_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
}

inline uint32_t get_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline uint64_t get_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0ULL;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(src[i]) << (i * 8);
    return v;
}

inline std::string key_to_hex(const std::array<uint8_t, 32>& k) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64u, '0');
    for (size_t i = 0u; i < 32u; ++i) {
        s[i * 2u]      = kHex[(k[i] >> 4) & 0xFu];
        s[i * 2u + 1u] = kHex[k[i] & 0xFu];
    }
    return s;
}

inline bool hex_to_key(const char* hex64, std::array<uint8_t, 32>& out) noexcept {
    auto nib = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0u; i < 32u; ++i) {
        const int hi = nib(hex64[i * 2u]);
        const int lo = nib(hex64[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

inline bool parse_vsp_filename(const std::string& name, std::array<uint8_t, 32>& out_key, uint64_t& out_gen) noexcept {
    // Expected: <64-hex>.<uint64-gen>.vsp
    if (name.size() < 64u + 1u + 1u + 4u) return false;
    if (name.compare(name.size() - 4u, 4u, ".vsp") != 0) return false;
    if (name[64u] != '.') return false;
    if (!hex_to_key(name.c_str(), out_key)) return false;
    const size_t gen_start = 65u;
    const size_t gen_len = name.size() - 4u - gen_start;
    if (gen_len == 0u || gen_len > 20u) return false;
    uint64_t gen = 0ULL;
    for (size_t i = 0u; i < gen_len; ++i) {
        const char c = name[gen_start + i];
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (gen > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) return false;
        gen = gen * 10ULL + d;
    }
    if (gen == 0ULL) return false;
    out_gen = gen;
    return true;
}

inline bool write_all_fd(int fd, const uint8_t* data, size_t len, int* err_out = nullptr) noexcept {
    size_t off = 0u;
    while (off < len) {
        const ssize_t n = ::write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err_out) *err_out = errno;
            return false;
        }
        if (n == 0) {
            if (err_out) *err_out = EIO;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

enum class ReadRc : uint8_t {
    kOk         = 0u,
    kTruncated  = 1u,
    kSyscallErr = 2u,
};

inline bool is_non_corrupt_errno(int err) noexcept {
    switch (err) {
        case ENOMEM:
        case EMFILE:
        case ENFILE:
        case EAGAIN:
#if defined(EWOULDBLOCK) && (EWOULDBLOCK != EAGAIN)
        case EWOULDBLOCK:
#endif
        case EBUSY:
        case EIO:
        case EINTR:
        case ETIMEDOUT:
        case ENOSPC:
#ifdef ESTALE
        case ESTALE:
#endif
            return true;
        default:
            return false;
    }
}

inline ReadRc pread_all_fd_rc(int fd, uint8_t* dst, size_t len, off_t offset, int* err_out = nullptr) noexcept {
    if (err_out) *err_out = 0;
    size_t off = 0u;
    while (off < len) {
        const ssize_t n = ::pread(fd, dst + off, len - off, offset + static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err_out) *err_out = errno;
            return ReadRc::kSyscallErr;
        }
        if (n == 0) {
            return ReadRc::kTruncated;
        }
        off += static_cast<size_t>(n);
    }
    return ReadRc::kOk;
}

inline bool pread_all_fd(int fd, uint8_t* dst, size_t len, off_t offset, int* err_out = nullptr) noexcept {
    const ReadRc rc = pread_all_fd_rc(fd, dst, len, offset, err_out);
    if (rc == ReadRc::kTruncated && err_out && *err_out == 0) *err_out = EIO;
    return rc == ReadRc::kOk;
}

inline void fadvise_dontneed(int fd, off_t offset, off_t len) noexcept {
#ifdef __linux__
    (void)::posix_fadvise(fd, offset, len, POSIX_FADV_DONTNEED);
#else
    (void)fd; (void)offset; (void)len;
#endif
}

inline bool mkdir_p_0700(const std::string& path, std::string* err) {
    if (path.empty()) {
        if (err) *err = "empty spool directory path";
        return false;
    }
    size_t pos = 0u;
    if (path[0] == '/') pos = 1u;
    while (pos <= path.size()) {
        const size_t next = path.find('/', pos);
        const std::string sub = (next == std::string::npos) ? path : path.substr(0u, next);
        if (!sub.empty()) {
            if (::mkdir(sub.c_str(), 0700) != 0 && errno != EEXIST) {
                if (err) *err = "mkdir(" + sub + ") failed: " + std::strerror(errno);
                return false;
            }
        }
        if (next == std::string::npos) break;
        pos = next + 1u;
    }
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
        if (err) *err = "spool path is not a directory: " + path;
        return false;
    }
    if (::chmod(path.c_str(), 0700) != 0) {
        if (err) *err = "chmod(0700, " + path + ") failed: " + std::strerror(errno);
        return false;
    }
    return true;
}

inline bool unlink_confirmed(const std::string& path) noexcept {
    return ::unlink(path.c_str()) == 0 || errno == ENOENT;
}

inline bool is_all_zero_key(const std::array<uint8_t, 32>& k) noexcept {
    for (uint8_t b : k) {
        if (b != 0u) return false;
    }
    return true;
}

inline bool safe_call_cancel(ds41_cancel_check_fn should_cancel, void* cancel_user) noexcept {
    if (!should_cancel) return false;
    try {
        return should_cancel(cancel_user) != 0;
    } catch (...) {
        return true;
    }
}

inline bool fsync_directory(const std::string& dir, int* err_out = nullptr) noexcept {
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd < 0) {
        if (err_out) *err_out = errno;
        return false;
    }
    int rc = 0;
    do {
        rc = ::fsync(dfd);
    } while (rc < 0 && errno == EINTR);
    const int saved = (rc < 0) ? errno : 0;
    ::close(dfd);
    if (rc < 0) {
        if (err_out) *err_out = saved;
        return false;
    }
    return true;
}

inline constexpr uint32_t kSpoolMaxBlocks =
    (kSpoolMaxRowsPerKey + kSpoolBlockRows - 1u) / kSpoolBlockRows;
inline constexpr uint32_t kSpoolMaxHeaderBytes =
    kSpoolFixedHeaderSize + kSpoolMaxBlocks * 32u + 32u;

struct ParsedVspHeader {
    std::array<uint8_t, 32> spool_key{};
    std::array<uint8_t, 32> vision_identity_sha256{};
    uint64_t file_gen = 0ULL;
    uint32_t rows = 0u;
    uint32_t num_blocks = 0u;
    uint64_t payload_bytes = 0ULL;
    uint32_t header_bytes = 0u;
    std::array<std::array<uint8_t, 32>, kSpoolMaxBlocks> block_sha256{};
};

inline bool build_vsp_header(
    const std::array<uint8_t, 32>& spool_key,
    const std::array<uint8_t, 32>& vision_identity_sha256,
    uint64_t file_gen,
    uint32_t rows,
    const uint16_t* bf16_rows,
    std::vector<uint8_t>& out_hdr,
    uint64_t* out_sha_ns = nullptr) {
    if (out_sha_ns) *out_sha_ns = 0ULL;
    if (rows == 0u || rows > kSpoolMaxRowsPerKey || !bf16_rows || file_gen == 0ULL) return false;
    const uint32_t nblk = spool_num_blocks(rows);
    const uint32_t hbytes = spool_header_bytes(rows);
    const uint64_t pbytes = static_cast<uint64_t>(rows) * ds41::vision_tx::kVisionRowBytesBf16;

    out_hdr.assign(hbytes, 0u);
    std::memcpy(out_hdr.data() + 0u, kSpoolMagic, 8u);
    put_u32_le(out_hdr.data() + 8u, kSpoolFormatVersion);
    put_u32_le(out_hdr.data() + 12u, kSpoolBlockRows);
    std::memcpy(out_hdr.data() + 16u, spool_key.data(), 32u);
    std::memcpy(out_hdr.data() + 48u, vision_identity_sha256.data(), 32u);
    put_u64_le(out_hdr.data() + 80u, file_gen);
    put_u32_le(out_hdr.data() + 88u, rows);
    put_u32_le(out_hdr.data() + 92u, nblk);
    put_u64_le(out_hdr.data() + 96u, pbytes);
    put_u32_le(out_hdr.data() + 104u, hbytes);
    put_u32_le(out_hdr.data() + 108u, 0u);

    const auto sha_t0 = std::chrono::steady_clock::now();
    const uint8_t* pay = reinterpret_cast<const uint8_t*>(bf16_rows);
    for (uint32_t b = 0u; b < nblk; ++b) {
        const uint32_t blen = spool_block_row_len(rows, b);
        const size_t boff = static_cast<size_t>(b) * static_cast<size_t>(kSpoolBlockRows) *
                            static_cast<size_t>(ds41::vision_tx::kVisionRowBytesBf16);
        const size_t bbytes = static_cast<size_t>(blen) * static_cast<size_t>(ds41::vision_tx::kVisionRowBytesBf16);
        const auto digest = sha256_bytes(pay + boff, bbytes);
        std::memcpy(out_hdr.data() + kSpoolFixedHeaderSize + static_cast<size_t>(b) * 32u, digest.data(), 32u);
    }
    const auto hdr_sha = sha256_bytes(out_hdr.data(), static_cast<size_t>(hbytes - 32u));
    std::memcpy(out_hdr.data() + (hbytes - 32u), hdr_sha.data(), 32u);
    if (out_sha_ns) {
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - sha_t0).count();
        *out_sha_ns = (dt > 0) ? static_cast<uint64_t>(dt) : 0ULL;
    }
    return true;
}

enum class HeaderVerifyRc : uint8_t {
    kOk         = 0u,
    kCorrupt    = 1u,
    kSyscallErr = 2u,
};

inline HeaderVerifyRc read_and_verify_vsp_header_rc(
    int fd,
    uint64_t actual_file_size,
    ParsedVspHeader& out,
    int* err_out = nullptr,
    int inject_pread_errno = 0
) noexcept {
    if (err_out) *err_out = 0;
    if (inject_pread_errno != 0) {
        if (err_out) *err_out = inject_pread_errno;
        return HeaderVerifyRc::kSyscallErr;
    }
    if (actual_file_size < static_cast<uint64_t>(kSpoolFixedHeaderSize + 64u)) {
        return HeaderVerifyRc::kCorrupt;
    }
    uint8_t fixed[kSpoolFixedHeaderSize];
    int rerr = 0;
    const ReadRc rc0 = pread_all_fd_rc(fd, fixed, kSpoolFixedHeaderSize, 0, &rerr);
    if (rc0 == ReadRc::kSyscallErr) {
        if (err_out) *err_out = rerr;
        return HeaderVerifyRc::kSyscallErr;
    }
    if (rc0 != ReadRc::kOk) return HeaderVerifyRc::kCorrupt;
    if (std::memcmp(fixed, kSpoolMagic, 8u) != 0) return HeaderVerifyRc::kCorrupt;
    if (get_u32_le(fixed + 8u) != kSpoolFormatVersion) return HeaderVerifyRc::kCorrupt;
    if (get_u32_le(fixed + 12u) != kSpoolBlockRows) return HeaderVerifyRc::kCorrupt;

    const uint64_t file_gen = get_u64_le(fixed + 80u);
    const uint32_t rows = get_u32_le(fixed + 88u);
    const uint32_t nblk = get_u32_le(fixed + 92u);
    const uint64_t pbytes = get_u64_le(fixed + 96u);
    const uint32_t hbytes = get_u32_le(fixed + 104u);
    const uint32_t reserved = get_u32_le(fixed + 108u);

    if (file_gen == 0ULL || rows == 0u || rows > kSpoolMaxRowsPerKey || reserved != 0u) return HeaderVerifyRc::kCorrupt;
    if (nblk == 0u || nblk > kSpoolMaxBlocks || nblk != spool_num_blocks(rows)) return HeaderVerifyRc::kCorrupt;
    if (hbytes > kSpoolMaxHeaderBytes || hbytes != spool_header_bytes(rows)) return HeaderVerifyRc::kCorrupt;
    if (pbytes != static_cast<uint64_t>(rows) * ds41::vision_tx::kVisionRowBytesBf16) return HeaderVerifyRc::kCorrupt;
    if (actual_file_size != static_cast<uint64_t>(hbytes) + pbytes) return HeaderVerifyRc::kCorrupt;

    // H-R2-07: Fixed stack-allocated buffer (<= 2192 B) — zero heap allocation during header parse!
    uint8_t raw_hdr[kSpoolMaxHeaderBytes];
    std::memcpy(raw_hdr, fixed, kSpoolFixedHeaderSize);
    const ReadRc rc1 = pread_all_fd_rc(
        fd, raw_hdr + kSpoolFixedHeaderSize,
        static_cast<size_t>(hbytes - kSpoolFixedHeaderSize),
        static_cast<off_t>(kSpoolFixedHeaderSize), &rerr);
    if (rc1 == ReadRc::kSyscallErr) {
        if (err_out) *err_out = rerr;
        return HeaderVerifyRc::kSyscallErr;
    }
    if (rc1 != ReadRc::kOk) return HeaderVerifyRc::kCorrupt;
    const auto expect_sha = sha256_bytes(raw_hdr, static_cast<size_t>(hbytes - 32u));
    if (std::memcmp(expect_sha.data(), raw_hdr + (hbytes - 32u), 32u) != 0) return HeaderVerifyRc::kCorrupt;

    std::memcpy(out.spool_key.data(), fixed + 16u, 32u);
    std::memcpy(out.vision_identity_sha256.data(), fixed + 48u, 32u);
    if (is_all_zero_key(out.spool_key) || is_all_zero_key(out.vision_identity_sha256)) {
        return HeaderVerifyRc::kCorrupt;
    }
    out.file_gen = file_gen;
    out.rows = rows;
    out.num_blocks = nblk;
    out.payload_bytes = pbytes;
    out.header_bytes = hbytes;
    for (uint32_t b = 0u; b < nblk; ++b) {
        std::memcpy(out.block_sha256[b].data(),
                    raw_hdr + kSpoolFixedHeaderSize + static_cast<size_t>(b) * 32u, 32u);
    }
    return HeaderVerifyRc::kOk;
}

inline bool read_and_verify_vsp_header(int fd, uint64_t actual_file_size, ParsedVspHeader& out) noexcept {
    return read_and_verify_vsp_header_rc(fd, actual_file_size, out) == HeaderVerifyRc::kOk;
}

inline int64_t stat_mtime_ns(const struct stat& st) noexcept {
#ifdef __APPLE__
    return static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
           static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
    return static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
           static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
}

} // namespace detail

class DiskImageSpool {
public:
    using Key = std::array<uint8_t, 32>;
    using CancelCheckFn = bool (*)(void*) noexcept;

    DiskImageSpool() = default;
    ~DiskImageSpool() {
        shutdown();
    }

    // Idempotent non-GPU teardown: releases all in-memory pins/batches, stops async unlink
    // workers, and unlocks/closes the directory flock so a GPU-quarantined engine never
    // strands the spool directory lock or blocks engine recreation in the same process.
    void shutdown() noexcept {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        shutdown_with_lifecycle_lock_held();
    }
    DiskImageSpool(const DiskImageSpool&) = delete;
    DiskImageSpool& operator=(const DiskImageSpool&) = delete;

    bool init(const std::string& dir, uint64_t cap_bytes, std::string* err = nullptr) {
        std::lock_guard<std::mutex> life_lk(lifecycle_mu_);
        if (dir.empty() || cap_bytes == 0ULL) {
            if (err) *err = "invalid spool dir or cap_bytes";
            return false;
        }
        shutdown_with_lifecycle_lock_held();
        if (!detail::mkdir_p_0700(dir, err)) return false;

        // M07: Establish exclusive non-blocking directory ownership BEFORE scanning/cleaning so
        // concurrent DiskImageSpool instances on the same directory cannot delete each other's files.
        const std::string lock_path = dir + "/.spool.lock";
        const int new_lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0600);
        if (new_lock_fd < 0) {
            if (err) *err = "open(" + lock_path + ") failed: " + std::strerror(errno);
            return false;
        }
        (void)::fchmod(new_lock_fd, 0600);
        if (::flock(new_lock_fd, LOCK_EX | LOCK_NB) != 0) {
            const int saved = errno;
            ::close(new_lock_fd);
            if (err) *err = "spool directory already locked by another instance: " + std::string(std::strerror(saved));
            return false;
        }
        struct LockGuard {
            int fd;
            ~LockGuard() noexcept {
                if (fd >= 0) {
                    (void)::flock(fd, LOCK_UN);
                    ::close(fd);
                }
            }
        } lock_guard{new_lock_fd};

        struct ScannedEntry {
            Key key{};
            std::array<uint8_t, 32> vision_identity_sha256{};
            uint64_t file_gen = 0ULL;
            uint32_t rows = 0u;
            uint64_t disk_bytes = 0ULL;
            int64_t  mtime_ns = 0LL;
            std::string path;
        };

        std::map<Key, ScannedEntry> newest_by_key;
        uint64_t max_gen = 0ULL;
        uint64_t corrupt_drops = 0ULL;
        uint64_t evictions = 0ULL;

        struct ScopedDir {
            DIR* dp = nullptr;
            ~ScopedDir() noexcept { if (dp) ::closedir(dp); }
        };
        ScopedDir dir_guard{::opendir(dir.c_str())};
        if (!dir_guard.dp) {
            if (err) *err = "opendir(" + dir + ") failed: " + std::strerror(errno);
            return false;
        }
        for (;;) {
            errno = 0;
            struct dirent* de = ::readdir(dir_guard.dp);
            if (!de) {
                if (errno != 0) {
                    if (err) *err = "readdir(" + dir + ") failed: " + std::strerror(errno);
                    return false;
                }
                break;
            }
            const std::string name(de->d_name);
            if (name == "." || name == ".." || name == ".spool.lock") continue;
            const std::string full = dir + "/" + name;

            // Clean any residual temp files from prior crashes.
            if (name.find(".tmp.") != std::string::npos || name.rfind(".tmp", 0u) == 0u) {
                (void)::unlink(full.c_str());
                continue;
            }
            if (name.size() < 4u || name.compare(name.size() - 4u, 4u, ".vsp") != 0) {
                continue;
            }

            Key fname_key{};
            uint64_t fname_gen = 0ULL;
            if (!detail::parse_vsp_filename(name, fname_key, fname_gen)) {
                (void)::unlink(full.c_str());
                ++corrupt_drops;
                continue;
            }

            struct stat st{};
            if (::lstat(full.c_str(), &st) != 0) {
                const int serr = errno;
                if (serr == ENOENT) {
                    continue;
                }
                // MEDIUM-05: Fail closed on transient/resource errors during startup scan so we never
                // operate with unknown disk footprint or max disk file_gen.
                if (detail::is_non_corrupt_errno(serr)) {
                    if (err) {
                        *err = "transient lstat error during spool init (" + full + "): " +
                               std::strerror(serr);
                    }
                    return false;
                }
                (void)::unlink(full.c_str());
                ++corrupt_drops;
                continue;
            }
            if (!S_ISREG(st.st_mode)) {
                (void)::unlink(full.c_str());
                ++corrupt_drops;
                continue;
            }

            const int inj_open_err = test_inject_startup_open_errno_.load(std::memory_order_acquire);
            const int fd = (inj_open_err != 0) ? -1 : ::open(full.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
            if (fd < 0) {
                const int oerr = (inj_open_err != 0) ? inj_open_err : errno;
                if (oerr == ENOENT) {
                    continue;
                }
                // MEDIUM-05: Never unlink healthy files AND fail closed on EMFILE/ENFILE/ENOMEM/EIO/etc.
                if (detail::is_non_corrupt_errno(oerr)) {
                    if (err) {
                        *err = "transient open error during spool init (" + full + "): " +
                               std::strerror(oerr);
                    }
                    return false;
                }
                (void)::unlink(full.c_str());
                ++corrupt_drops;
                continue;
            }
            detail::ParsedVspHeader hdr{};
            int hdr_err = 0;
            const detail::HeaderVerifyRc hrc = detail::read_and_verify_vsp_header_rc(
                fd, static_cast<uint64_t>(st.st_size), hdr, &hdr_err,
                test_inject_header_pread_errno_.load(std::memory_order_acquire));
            detail::fadvise_dontneed(fd, 0, 0);
            ::close(fd);

            if (hrc == detail::HeaderVerifyRc::kSyscallErr) {
                // MEDIUM-05: Preserve file and fail closed on transient syscall error during header verification!
                if (err) {
                    *err = "transient header read error during spool init (" + full + "): " +
                           std::strerror(hdr_err != 0 ? hdr_err : EIO);
                }
                return false;
            }
            if (hrc != detail::HeaderVerifyRc::kOk || hdr.spool_key != fname_key || hdr.file_gen != fname_gen) {
                (void)::unlink(full.c_str());
                ++corrupt_drops;
                continue;
            }
            (void)::chmod(full.c_str(), 0600);
            if (hdr.file_gen > max_gen) max_gen = hdr.file_gen;

            ScannedEntry se{};
            se.key = hdr.spool_key;
            se.vision_identity_sha256 = hdr.vision_identity_sha256;
            se.file_gen = hdr.file_gen;
            se.rows = hdr.rows;
            se.disk_bytes = spool_disk_bytes(hdr.rows);
            se.mtime_ns = detail::stat_mtime_ns(st);
            se.path = full;

            auto it = newest_by_key.find(se.key);
            if (it == newest_by_key.end()) {
                newest_by_key.emplace(se.key, std::move(se));
            } else if (se.file_gen > it->second.file_gen) {
                (void)::unlink(it->second.path.c_str());
                it->second = std::move(se);
            } else {
                (void)::unlink(se.path.c_str());
            }
        }
        if (dir_guard.dp) {
            ::closedir(dir_guard.dp);
            dir_guard.dp = nullptr;
        }

        // Trim surviving valid entries by ascending mtime until within cap_bytes.
        std::vector<ScannedEntry> surviving;
        surviving.reserve(newest_by_key.size());
        uint64_t total_disk = 0ULL;
        for (auto& kv : newest_by_key) {
            total_disk += kv.second.disk_bytes;
            surviving.push_back(std::move(kv.second));
        }
        std::sort(surviving.begin(), surviving.end(), [](const ScannedEntry& a, const ScannedEntry& b) {
            if (a.mtime_ns != b.mtime_ns) return a.mtime_ns < b.mtime_ns;
            if (a.file_gen != b.file_gen) return a.file_gen < b.file_gen;
            return a.key < b.key;
        });

        // M08: Credit freed capacity ONLY when unlink() succeeds or confirms ENOENT.
        std::vector<ScannedEntry> kept;
        kept.reserve(surviving.size());
        for (size_t i = 0u; i < surviving.size(); ++i) {
            if (total_disk > cap_bytes && detail::unlink_confirmed(surviving[i].path)) {
                total_disk -= surviving[i].disk_bytes;
                ++evictions;
            } else {
                kept.push_back(std::move(surviving[i]));
            }
        }
        if (total_disk > cap_bytes) {
            if (err) *err = "spool occupancy exceeds cap_bytes after trimming";
            return false;
        }

        // Prepare all potentially throwing containers BEFORE starting the persistent I/O pool
        // or taking spool_mu_, and guard both new/old pools with RAII PoolStopGuard (MEDIUM-02).
        std::map<Key, CommittedEntry> new_committed;
        uint64_t init_committed_bytes = 0ULL;
        uint64_t init_lru_clock = 0ULL;
        for (size_t i = 0u; i < kept.size(); ++i) {
            const auto& se = kept[i];
            CommittedEntry ce{};
            ce.key = se.key;
            ce.vision_identity_sha256 = se.vision_identity_sha256;
            ce.disk_file_gen = se.file_gen;
            ce.file_gen = 0ULL; // Assigned monotonically via next_file_gen_ + global_file_gen_floor below.
            ce.rows = se.rows;
            ce.disk_bytes = se.disk_bytes;
            ce.pin_count = 0u;
            ce.lru_tick = ++init_lru_clock;
            ce.path = se.path;
            init_committed_bytes += ce.disk_bytes;
            new_committed.emplace(ce.key, std::move(ce));
        }
        std::string new_dir = dir;

        struct PoolStopGuard {
            std::shared_ptr<IoPoolState> pool;
            ~PoolStopGuard() noexcept {
                if (pool) stop_io_pool(std::move(pool));
            }
            std::shared_ptr<IoPoolState> release() noexcept {
                return std::move(pool);
            }
        };

        PoolStopGuard new_pool_guard{start_io_pool()};
        if (!new_pool_guard.pool) {
            if (err) *err = "failed to start bounded read I/O pool";
            return false;
        }
        uint64_t next_gen = 0ULL;
        uint64_t cur_next_file_gen = 1ULL;
        {
            std::lock_guard<std::mutex> lk(spool_mu_);
            next_gen = lifecycle_gen_ + 1ULL;
            if (next_gen == 0ULL) next_gen = 1ULL;
            cur_next_file_gen = next_file_gen_;
        }
        if (!start_unlink_workers(next_gen)) {
            stop_unlink_workers();
            if (err) *err = "failed to start async unlink workers";
            return false;
        }
        if (max_gen == std::numeric_limits<uint64_t>::max()) {
            stop_unlink_workers();
            if (err) *err = "spool file_gen space exhausted on disk";
            return false;
        }
        const uint64_t disk_floor = max_gen + 1ULL;
        const uint64_t local_floor = std::max<uint64_t>({1ULL, cur_next_file_gen, disk_floor});
        const uint64_t assigned_base = reserve_file_gen_range(
            local_floor, static_cast<uint64_t>(new_committed.size()));
        if (assigned_base == 0ULL) {
            stop_unlink_workers();
            if (err) *err = "spool runtime file_gen space exhausted";
            return false;
        }
        uint64_t assign_gen = assigned_base;
        for (auto& kv : new_committed) {
            kv.second.file_gen = assign_gen++;
        }
        PoolStopGuard old_pool_guard{};
        {
            std::lock_guard<std::mutex> lk(spool_mu_);
            if (dir_lock_fd_ >= 0) {
                (void)::flock(dir_lock_fd_, LOCK_UN);
                ::close(dir_lock_fd_);
            }
            dir_lock_fd_ = lock_guard.fd;
            lock_guard.fd = -1;
            dir_ = std::move(new_dir);
            cap_bytes_ = cap_bytes;
            committed_.clear();
            retired_corrupt_.clear();
            retiring_.clear();
            inflight_.clear();
            batches_.clear();
            committed_.swap(new_committed);
            committed_bytes_ = init_committed_bytes;
            pinned_bytes_ = 0ULL;
            evictable_bytes_ = init_committed_bytes;
            temp_bytes_ = 0ULL;
            reserved_bytes_ = 0ULL;
            retiring_bytes_ = 0ULL;
            hits_total_ = 0ULL;
            misses_total_ = 0ULL;
            evictions_total_ = evictions;
            corrupt_drops_total_ = corrupt_drops;
            enospc_total_ = 0ULL;
            dir_fsyncs_total_.store(0ULL, std::memory_order_relaxed);
            lru_clock_ = init_lru_clock;
            next_file_gen_ = assign_gen;
            if (next_file_gen_ == 0ULL) next_file_gen_ = 1ULL;
            if (next_batch_handle_ == 0ULL) next_batch_handle_ = 1ULL;
            if (next_retire_id_ == 0ULL) next_retire_id_ = 1ULL;
            old_pool_guard.pool = new_pool_guard.release();
            std::swap(io_pool_, old_pool_guard.pool);
            lifecycle_gen_ = next_gen;
            active_ = true;
            active_flag_.store(true, std::memory_order_release);
        }
        return true;
    }

    bool is_active() const noexcept {
        std::lock_guard<std::mutex> lk(spool_mu_);
        return active_;
    }

    bool active_and_lifecycle_gen(uint64_t* out_gen) const noexcept {
        if (!out_gen) return false;
        std::lock_guard<std::mutex> lk(spool_mu_);
        if (!active_) return false;
        *out_gen = lifecycle_gen_;
        return true;
    }

    bool is_active_and_gen(uint64_t expected_gen) const noexcept {
        std::lock_guard<std::mutex> lk(spool_mu_);
        return active_ && lifecycle_gen_ == expected_gen;
    }

    // Single-lock all-or-nothing atomic acquisition (eliminates T18 deadlock).
    ds41_status_t acquire_batch(
        const ds41_spool_key_req_t* reqs,
        size_t n,
        uint32_t timeout_ms,
        ds41_cancel_check_fn should_cancel,
        void* cancel_user,
        uint64_t* out_batch_handle,
        ds41_spool_key_res_t* out_res) {
        if (out_batch_handle) *out_batch_handle = 0ULL;
        if (!out_batch_handle || (n > 0u && (!reqs || !out_res))) {
            return DS41_ERR_INVALID_ARG;
        }
        if (n == 0u) {
            std::lock_guard<std::mutex> lk(spool_mu_);
            if (!active_) return DS41_ERR_NOT_FOUND;
            const uint64_t h = alloc_batch_handle_locked();
            batches_.emplace(h, BatchState{});
            *out_batch_handle = h;
            return DS41_OK;
        }
        if (n > ds41::vision_tx::kVisionSpoolMaxImagesPerReq * 4u) {
            return DS41_ERR_INVALID_ARG;
        }

        // Deduplicate & sort unique keys in canonical lexicographic order.
        struct UniqueReq {
            Key key{};
            uint32_t rows = 0u;
            uint64_t disk_bytes = 0ULL;
        };
        std::map<Key, uint32_t> unique_map;
        std::vector<Key> orig_keys;
        orig_keys.reserve(n);
        for (size_t i = 0u; i < n; ++i) {
            if (reqs[i].reserved != 0u || reqs[i].rows == 0u || reqs[i].rows > kSpoolMaxRowsPerKey) {
                return DS41_ERR_INVALID_ARG;
            }
            Key k{};
            std::memcpy(k.data(), reqs[i].spool_key, 32u);
            // M13: Reject all-zero unknown source_id in Spool so unrelated unknown images never coalesce!
            if (detail::is_all_zero_key(k)) {
                return DS41_ERR_INVALID_ARG;
            }
            auto it = unique_map.find(k);
            if (it != unique_map.end()) {
                if (it->second != reqs[i].rows) return DS41_ERR_INVALID_ARG;
            } else {
                unique_map.emplace(k, reqs[i].rows);
            }
            orig_keys.push_back(k);
        }

        std::vector<UniqueReq> ureqs;
        ureqs.reserve(unique_map.size());
        uint64_t max_possible_new = 0ULL;
        for (const auto& kv : unique_map) {
            const uint64_t db = spool_disk_bytes(kv.second);
            ureqs.push_back({kv.first, kv.second, db});
            if (max_possible_new > std::numeric_limits<uint64_t>::max() - db) {
                return DS41_ERR_OOM_FLOOR;
            }
            max_possible_new += db;
        }

        const auto deadline = (timeout_ms > 0u)
            ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms))
            : std::chrono::steady_clock::time_point{};

        std::unique_lock<std::mutex> lk(spool_mu_);
        if (!active_) return DS41_ERR_NOT_FOUND;
        const uint64_t enter_gen = lifecycle_gen_;

        // L01: Fail immediately if the total unique footprint of this batch exceeds cap_bytes_
        // (even for mixed hit/miss batches, hits cannot be evicted to make room for misses).
        if (max_possible_new > cap_bytes_) {
            ++enospc_total_;
            return DS41_ERR_OOM_FLOOR;
        }

        for (;;) {
            if (!active_ || lifecycle_gen_ != enter_gen) return DS41_ERR_NOT_FOUND;
            if (should_cancel) {
                const ds41_cancel_check_fn cancel_fn = should_cancel;
                void* const cancel_arg = cancel_user;
                lk.unlock();
                const bool canceled = detail::safe_call_cancel(cancel_fn, cancel_arg);
                lk.lock();
                if (!active_ || lifecycle_gen_ != enter_gen) return DS41_ERR_NOT_FOUND;
                if (canceled) {
                    return DS41_ERR_CANCELLED;
                }
            }

            // Classify all unique keys under ONE lock acquisition without modifying ANY state!
            std::vector<const UniqueReq*> hits;
            std::vector<const UniqueReq*> waiters;
            std::vector<const UniqueReq*> missing;
            hits.reserve(ureqs.size());
            waiters.reserve(ureqs.size());
            missing.reserve(ureqs.size());

            std::set<Key> hit_key_set;
            uint64_t need_bytes = 0ULL;

            for (const auto& ur : ureqs) {
                auto cit = committed_.find(ur.key);
                if (cit != committed_.end()) {
                    if (cit->second.rows != ur.rows) {
                        return DS41_ERR_INVALID_ARG;
                    }
                    hits.push_back(&ur);
                    hit_key_set.insert(ur.key);
                    continue;
                }
                auto iit = inflight_.find(ur.key);
                if (iit != inflight_.end()) {
                    if (iit->second.rows != ur.rows) {
                        return DS41_ERR_INVALID_ARG;
                    }
                    waiters.push_back(&ur);
                    continue;
                }
                missing.push_back(&ur);
                need_bytes += ur.disk_bytes;
            }

            // Impossible even on an empty spool? Fail immediately without waiting.
            if (need_bytes > cap_bytes_) {
                ++enospc_total_;
                return DS41_ERR_OOM_FLOOR;
            }

            const uint64_t used_now = committed_bytes_ + temp_bytes_ + reserved_bytes_ + retiring_bytes_;
            const uint64_t free_now = (cap_bytes_ >= used_now) ? (cap_bytes_ - used_now) : 0ULL;

            // Compute evictable bytes EXCLUDING keys in our own hit_key_set!
            uint64_t evictable_other = 0ULL;
            if (need_bytes > free_now) {
                for (const auto& kv : committed_) {
                    if (kv.second.pin_count == 0u && hit_key_set.find(kv.first) == hit_key_set.end()) {
                        evictable_other += kv.second.disk_bytes;
                    }
                }
            }

            // H-05 + M-R4-05: Never call synchronous ::unlink() while holding spool_mu_!
            // Count pending retiring_bytes_ (non-failed unlinks already in flight) toward planned
            // free capacity so repeated 20ms admission retries do NOT evict unrelated victims while
            // the first unlink is still finishing!
            uint64_t pending_reclaimable = 0ULL;
            for (const auto& rkv : retiring_) {
                if (!rkv.second.unlink_failed) pending_reclaimable += rkv.second.disk_bytes;
            }
            const uint64_t free_plus_pending = free_now + pending_reclaimable;
            if (need_bytes > free_plus_pending && free_plus_pending + evictable_other >= need_bytes) {
                std::vector<std::pair<uint64_t, Key>> cands;
                for (const auto& kv : committed_) {
                    if (kv.second.pin_count == 0u && hit_key_set.find(kv.first) == hit_key_set.end()) {
                        cands.emplace_back(kv.second.lru_tick, kv.first);
                    }
                }
                std::sort(cands.begin(), cands.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                uint64_t planned_free = free_plus_pending;
                const uint64_t unlink_gen = lifecycle_gen_;
                struct EvictPlan {
                    Key key{};
                    uint64_t rid = 0ULL;
                    uint64_t db = 0ULL;
                    RetiringEntry re{};
                };
                std::vector<EvictPlan> plans;
                std::vector<UnlinkJob> to_unlink;
                try {
                    plans.reserve(cands.size());
                    to_unlink.reserve(cands.size());
                    uint64_t sim_rid = next_retire_id_;
                    for (const auto& c : cands) {
                        if (planned_free >= need_bytes) break;
                        auto cit = committed_.find(c.second);
                        if (cit == committed_.end() || cit->second.pin_count != 0u) continue;
                        const uint64_t rid = sim_rid++;
                        if (sim_rid == 0ULL) sim_rid = 1ULL;
                        const uint64_t db = cit->second.disk_bytes;
                        EvictPlan ep{};
                        ep.key = c.second;
                        ep.rid = rid;
                        ep.db = db;
                        ep.re.id = rid;
                        ep.re.disk_bytes = db;
                        ep.re.path = cit->second.path;
                        ep.re.is_eviction = true;
                        UnlinkJob uj{};
                        uj.retire_id = rid;
                        uj.lifecycle_gen = unlink_gen;
                        uj.path = ep.re.path;
                        uj.is_eviction = true;
                        uj.is_corrupt_pinned = false;
                        plans.push_back(std::move(ep));
                        to_unlink.push_back(std::move(uj));
                        planned_free += db;
                    }
                } catch (...) {
                    return DS41_ERR_OOM_FLOOR;
                }
                if (!to_unlink.empty()) {
                    // MEDIUM-04: Reserve/populate retiring_ with full rollback BEFORE erasing committed_
                    // or mutating capacity counters so an exception never leaves dangling state.
                    std::vector<uint64_t> inserted_rids;
                    try {
                        inserted_rids.reserve(plans.size());
                        retiring_.reserve(retiring_.size() + plans.size());
                        for (auto& ep : plans) {
                            retiring_.emplace(ep.rid, std::move(ep.re));
                            inserted_rids.push_back(ep.rid);
                        }
                    } catch (...) {
                        for (uint64_t rid : inserted_rids) retiring_.erase(rid);
                        return DS41_ERR_OOM_FLOOR;
                    }
                    next_retire_id_ += static_cast<uint64_t>(plans.size());
                    if (next_retire_id_ == 0ULL) next_retire_id_ = 1ULL;
                    for (const auto& ep : plans) {
                        committed_bytes_ -= ep.db;
                        evictable_bytes_ -= ep.db;
                        retiring_bytes_ += ep.db;
                        committed_.erase(ep.key);
                    }
                    // Release spool_mu_ BEFORE enqueueing/running filesystem unlink!
                    lk.unlock();
                    const bool unlink_queued = enqueue_unlink_jobs(std::move(to_unlink), unlink_gen);
                    lk.lock();
                    if (!active_ || lifecycle_gen_ != enter_gen) return DS41_ERR_NOT_FOUND;
                    if (!unlink_queued) {
                        for (uint64_t rid : inserted_rids) {
                            auto rit = retiring_.find(rid);
                            if (rit != retiring_.end()) rit->second.unlink_failed = true;
                        }
                    }
                    const uint64_t used_post = committed_bytes_ + temp_bytes_ + reserved_bytes_ + retiring_bytes_;
                    const uint64_t free_post = (cap_bytes_ >= used_post) ? (cap_bytes_ - used_post) : 0ULL;
                    if (free_post >= need_bytes) continue;
                    // Fall through to wait on spool_cv_ until async unlink confirms space (or timeout/cancel).
                }
            }

            if (free_now >= need_bytes) {
                // --- Exception-safe atomic commit phase (H06 / H-05) ---
                // Step 2: Build ALL allocating containers BEFORE mutating shared pins/reservations (H06)!
                const uint64_t handle = alloc_batch_handle_locked();
                std::vector<Key> added_inflight;
                std::vector<Key> added_waiters;
                bool batch_inserted = false;
                try {
                    BatchState bs{};
                    bs.orig_keys = orig_keys;
                    for (const UniqueReq* ur : hits) {
                        bs.pinned_keys.emplace(ur->key, committed_.at(ur->key).file_gen);
                    }
                    for (const UniqueReq* ur : waiters) {
                        bs.waiter_keys.insert(ur->key);
                    }
                    for (const UniqueReq* ur : missing) {
                        bs.writer_keys.insert(ur->key);
                    }

                    // Insert batch and inflight/waiter entries; roll back completely if any allocation throws.
                    auto [bit_new, ok_b] = batches_.emplace(handle, std::move(bs));
                    if (!ok_b) return DS41_ERR_INTERNAL;
                    batch_inserted = true;

                    added_waiters.reserve(waiters.size());
                    for (const UniqueReq* ur : waiters) {
                        inflight_.at(ur->key).waiter_batches.insert(handle);
                        added_waiters.push_back(ur->key);
                    }
                    added_inflight.reserve(missing.size());
                    for (const UniqueReq* ur : missing) {
                        InflightEntry inf{};
                        inf.key = ur->key;
                        inf.writer_batch = handle;
                        inf.rows = ur->rows;
                        inf.disk_bytes = ur->disk_bytes;
                        inflight_.emplace(ur->key, std::move(inf));
                        added_inflight.push_back(ur->key);
                    }

                    // Step 3 (strictly noexcept scalar commits — 0 allocations below!):
                    for (const UniqueReq* ur : hits) {
                        auto& ce = committed_.at(ur->key);
                        if (ce.pin_count == 0u) {
                            evictable_bytes_ -= ce.disk_bytes;
                            pinned_bytes_ += ce.disk_bytes;
                        }
                        ++ce.pin_count;
                        ce.lru_tick = ++lru_clock_;
                        ++hits_total_;
                    }
                    for (const UniqueReq* ur : waiters) {
                        (void)ur;
                        ++misses_total_;
                    }
                    for (const UniqueReq* ur : missing) {
                        reserved_bytes_ += ur->disk_bytes;
                        ++misses_total_;
                    }

                    const auto& saved_bs = bit_new->second;
                    for (size_t i = 0u; i < n; ++i) {
                        const Key& k = saved_bs.orig_keys[i];
                        out_res[i] = ds41_spool_key_res_t{};
                        auto pit = saved_bs.pinned_keys.find(k);
                        if (pit != saved_bs.pinned_keys.end()) {
                            out_res[i].state = DS41_SPOOL_KEY_HIT_PINNED;
                            out_res[i].file_gen = pit->second;
                        } else if (saved_bs.writer_keys.count(k) != 0u) {
                            out_res[i].state = DS41_SPOOL_KEY_WRITER_OWNED;
                            out_res[i].file_gen = 0ULL;
                        } else {
                            out_res[i].state = DS41_SPOOL_KEY_WAITER_INFLIGHT;
                            out_res[i].file_gen = 0ULL;
                        }
                    }
                    *out_batch_handle = handle;
                    return DS41_OK;
                } catch (...) {
                    for (const Key& k : added_inflight) inflight_.erase(k);
                    for (const Key& k : added_waiters) {
                        auto iit = inflight_.find(k);
                        if (iit != inflight_.end()) iit->second.waiter_batches.erase(handle);
                    }
                    if (batch_inserted) batches_.erase(handle);
                    return DS41_ERR_OOM_FLOOR;
                }
            }

            // Insufficient space: release lock WITHOUT pinning any hit or claiming any writer!
            if (timeout_ms == 0u || std::chrono::steady_clock::now() >= deadline) {
                ++enospc_total_;
                return DS41_ERR_OOM_FLOOR;
            }
            const auto next_wake = std::min(
                deadline,
                std::chrono::steady_clock::now() + std::chrono::milliseconds(20));
            spool_cv_.wait_until(lk, next_wake);
            if (!active_ || lifecycle_gen_ != enter_gen) return DS41_ERR_NOT_FOUND;
        }
    }

    ds41_status_t commit_key(
        uint64_t batch_handle,
        const uint8_t spool_key[32],
        const uint8_t vision_identity_sha256[32],
        uint32_t rows,
        const uint16_t* bf16_rows,
        uint64_t* out_file_gen) {
        if (out_file_gen) *out_file_gen = 0ULL;
        if (batch_handle == 0ULL || !spool_key || !vision_identity_sha256 || !bf16_rows ||
            rows == 0u || rows > kSpoolMaxRowsPerKey) {
            return DS41_ERR_INVALID_ARG;
        }
        Key key{};
        std::memcpy(key.data(), spool_key, 32u);
        if (detail::is_all_zero_key(key)) {
            return DS41_ERR_INVALID_ARG;
        }
        std::array<uint8_t, 32> vis_id{};
        std::memcpy(vis_id.data(), vision_identity_sha256, 32u);
        if (detail::is_all_zero_key(vis_id)) {
            return DS41_ERR_INVALID_ARG;
        }

        // H05: Pre-allocate hex string outside lock before transitioning ownership/active_commits!
        std::string hex;
        try {
            hex = detail::key_to_hex(key);
        } catch (...) {
            return DS41_ERR_OOM_FLOOR;
        }

        uint64_t file_gen = 0ULL;
        uint64_t disk_bytes = 0ULL;
        uint64_t commit_gen = 0ULL;
        std::string tmp_path;
        std::string final_path;
        std::string dir_copy;

        // Phase 1 (under lock): validate ownership, prepare paths, then atomically transition reserved -> temp.
        {
            std::lock_guard<std::mutex> lk(spool_mu_);
            if (!active_) return DS41_ERR_NOT_FOUND;
            auto bit = batches_.find(batch_handle);
            if (bit == batches_.end() || bit->second.releasing) return DS41_ERR_NOT_FOUND;
            if (bit->second.writer_keys.count(key) == 0u) return DS41_ERR_INVALID_ARG;
            auto iit = inflight_.find(key);
            if (iit == inflight_.end() || iit->second.writer_batch != batch_handle ||
                iit->second.committing || iit->second.rows != rows) {
                return DS41_ERR_INVALID_ARG;
            }

            const uint64_t cand_gen = reserve_file_gen_range(next_file_gen_, 1ULL);
            if (cand_gen == 0ULL) {
                return DS41_ERR_INTERNAL;
            }
            try {
                dir_copy = dir_;
                tmp_path = dir_ + "/.tmp." + hex + "." + std::to_string(cand_gen);
                final_path = dir_ + "/" + hex + "." + std::to_string(cand_gen) + ".vsp";
            } catch (...) {
                return DS41_ERR_OOM_FLOOR;
            }

            // Strictly noexcept state transition below!
            file_gen = cand_gen;
            next_file_gen_ = cand_gen + 1ULL;
            if (next_file_gen_ == 0ULL) next_file_gen_ = 1ULL;
            disk_bytes = iit->second.disk_bytes;
            iit->second.committing = true;
            iit->second.file_gen = file_gen;
            ++bit->second.active_commits;
            commit_gen = lifecycle_gen_;
            ++active_commit_ops_;

            reserved_bytes_ -= disk_bytes;
            temp_bytes_ += disk_bytes;
        }

        // H05: Nonthrowing rollback guard guarantees active_commits, temp_bytes_, waiters, and
        // active_commit_ops_ are ALWAYS resolved under generation isolation even on exception.
        bool io_ok = false;
        int io_errno = 0;
        bool renamed = false;
        bool finalized = false;

        struct CommitRollbackGuard {
            DiskImageSpool* self;
            uint64_t batch_handle;
            Key key;
            uint64_t disk_bytes;
            uint64_t commit_gen;
            const std::string* tmp_path;
            const std::string* final_path;
            bool* renamed;
            bool* finalized;
            ~CommitRollbackGuard() noexcept {
                if (!*finalized) {
                    if (!*renamed) {
                        (void)::unlink(tmp_path->c_str());
                    } else {
                        (void)::unlink(final_path->c_str());
                    }
                }
                std::lock_guard<std::mutex> lk(self->spool_mu_);
                if (!*finalized && self->lifecycle_gen_ == commit_gen) {
                    self->temp_bytes_ -= disk_bytes;
                    auto bit = self->batches_.find(batch_handle);
                    if (bit != self->batches_.end()) {
                        if (bit->second.active_commits > 0u) --bit->second.active_commits;
                        bit->second.writer_keys.erase(key);
                    }
                    auto iit = self->inflight_.find(key);
                    if (iit != self->inflight_.end()) {
                        for (uint64_t wh : iit->second.waiter_batches) {
                            auto wbit = self->batches_.find(wh);
                            if (wbit != self->batches_.end() && wbit->second.waiter_keys.erase(key) > 0u) {
                                try { wbit->second.aborted_waiter_keys.insert(key); } catch (...) {}
                                wbit->second.waiter_failed = true;
                            }
                        }
                        self->inflight_.erase(iit);
                    }
                }
                if (self->active_commit_ops_ > 0ULL) --self->active_commit_ops_;
                self->spool_cv_.notify_all();
            }
        } rollback_guard{this, batch_handle, key, disk_bytes, commit_gen, &tmp_path, &final_path, &renamed, &finalized};

        // Phase 2 (unlocked disk I/O): build header, write .tmp, fsync + DONTNEED, rename, dir fsync.
        uint64_t commit_sha_ns = 0ULL;
        uint64_t commit_io_ns = 0ULL;
        try {
            do {
                const int injected = test_inject_write_errno_.load(std::memory_order_acquire);
                if (injected != 0) {
                    io_errno = injected;
                    break;
                }
                std::vector<uint8_t> hdr;
                if (!detail::build_vsp_header(key, vis_id, file_gen, rows, bf16_rows, hdr, &commit_sha_ns)) {
                    io_errno = EINVAL;
                    break;
                }
                const auto io_t0 = std::chrono::steady_clock::now();
                ScopedFd tmp_fd(::open(tmp_path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600));
                if (tmp_fd.fd < 0) {
                    io_errno = errno;
                    break;
                }
                (void)::fchmod(tmp_fd.fd, 0600);
                const size_t pay_bytes = static_cast<size_t>(rows) *
                                         static_cast<size_t>(ds41::vision_tx::kVisionRowBytesBf16);
                bool w_ok = detail::write_all_fd(tmp_fd.fd, hdr.data(), hdr.size(), &io_errno) &&
                            detail::write_all_fd(tmp_fd.fd, reinterpret_cast<const uint8_t*>(bf16_rows), pay_bytes, &io_errno);
                if (w_ok && io_hooks_) {
                    std::function<void()> fsync_hook;
                    {
                        std::lock_guard<std::mutex> hlk(io_hooks_->pre_verify_hook_mu);
                        fsync_hook = io_hooks_->commit_fsync_hook;
                    }
                    if (fsync_hook) {
                        fsync_hook();
                    }
                }
                if (w_ok) {
                    int frc = 0;
                    do {
                        frc = ::fsync(tmp_fd.fd);
                    } while (frc < 0 && errno == EINTR);
                    if (frc < 0) {
                        io_errno = errno;
                        w_ok = false;
                    }
                }
                if (w_ok) {
                    detail::fadvise_dontneed(tmp_fd.fd, 0, 0);
                }
                if (::close(tmp_fd.release()) != 0 && w_ok) {
                    io_errno = errno;
                    w_ok = false;
                }
                if (!w_ok) break;

                if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
                    io_errno = errno;
                    break;
                }
                renamed = true;

                const auto dir_t0 = std::chrono::steady_clock::now();
                if (!detail::fsync_directory(dir_copy, &io_errno)) {
                    break;
                }
                const auto now_tp = std::chrono::steady_clock::now();
                const auto dir_dt = std::chrono::duration_cast<std::chrono::nanoseconds>(now_tp - dir_t0).count();
                const auto io_dt = std::chrono::duration_cast<std::chrono::nanoseconds>(now_tp - io_t0).count();
                const uint64_t dir_ns = (dir_dt > 0) ? static_cast<uint64_t>(dir_dt) : 0ULL;
                if (io_dt > 0) commit_io_ns = static_cast<uint64_t>(io_dt);
                dir_fsyncs_total_.fetch_add(1ULL, std::memory_order_relaxed);
                dir_fsync_count_total_.fetch_add(1ULL, std::memory_order_relaxed);
                dir_fsync_ns_total_.fetch_add(dir_ns, std::memory_order_relaxed);
                last_dir_fsync_ns_.store(dir_ns, std::memory_order_relaxed);
                io_ok = true;
            } while (false);
        } catch (...) {
            io_ok = false;
            io_errno = ENOMEM;
        }

        if (!io_ok) {
            if (!renamed) {
                (void)::unlink(tmp_path.c_str());
            } else {
                (void)::unlink(final_path.c_str());
            }
        }

        // Phase 3 (single atomic lock): publish temp -> committed with pin_count = 1 + waiters (ZERO eviction window!)
        // or rollback temp -> free and notify aborted waiters.
        {
            std::lock_guard<std::mutex> lk(spool_mu_);
            auto bit = batches_.find(batch_handle);
            auto iit = inflight_.find(key);

            if (active_ && lifecycle_gen_ == commit_gen &&
                io_ok && bit != batches_.end() && iit != inflight_.end()) {
                std::vector<uint64_t> promoted_waiters;
                bool writer_pinned = false;
                bool committed_inserted = false;
                try {
                    CommittedEntry ce{};
                    ce.key = key;
                    ce.vision_identity_sha256 = vis_id;
                    ce.file_gen = file_gen;
                    ce.disk_file_gen = file_gen;
                    ce.rows = rows;
                    ce.disk_bytes = disk_bytes;
                    ce.pin_count = 1u;
                    ce.lru_tick = lru_clock_ + 1ULL;
                    ce.path = final_path;

                    auto [cit_new, ins_ok] = committed_.emplace(key, std::move(ce));
                    if (!ins_ok) throw std::bad_alloc();
                    committed_inserted = true;

                    bit->second.pinned_keys.emplace(key, file_gen);
                    writer_pinned = true;

                    promoted_waiters.reserve(iit->second.waiter_batches.size());
                    for (uint64_t wh : iit->second.waiter_batches) {
                        auto wbit = batches_.find(wh);
                        if (wbit != batches_.end() && wbit->second.waiter_keys.count(key) > 0u) {
                            wbit->second.pinned_keys.emplace(key, file_gen);
                            promoted_waiters.push_back(wh);
                        }
                    }

                    // Strictly noexcept publication commit below!
                    for (uint64_t wh : promoted_waiters) {
                        batches_.at(wh).waiter_keys.erase(key);
                    }
                    cit_new->second.pin_count = 1u + static_cast<uint32_t>(promoted_waiters.size());
                    ++lru_clock_;
                    if (bit->second.active_commits > 0u) --bit->second.active_commits;
                    bit->second.writer_keys.erase(key);
                    temp_bytes_ -= disk_bytes;
                    committed_bytes_ += disk_bytes;
                    pinned_bytes_ += disk_bytes;
                    inflight_.erase(iit);
                    finalized = true;
                    spool_cv_.notify_all();
                    const uint64_t pay_bytes =
                        static_cast<uint64_t>(rows) * ds41::vision_tx::kVisionRowBytesBf16;
                    record_commit_perf(1ULL, pay_bytes, commit_sha_ns, commit_io_ns);
                    if (out_file_gen) *out_file_gen = file_gen;
                    return DS41_OK;
                } catch (...) {
                    for (uint64_t wh : promoted_waiters) {
                        auto wbit = batches_.find(wh);
                        if (wbit != batches_.end()) wbit->second.pinned_keys.erase(key);
                    }
                    if (writer_pinned) bit->second.pinned_keys.erase(key);
                    if (committed_inserted) committed_.erase(key);
                    io_errno = ENOMEM;
                    // Fall through to rollback_guard on return!
                }
            }

            if (!active_ || lifecycle_gen_ != commit_gen) {
                return DS41_ERR_NOT_FOUND;
            }
            if (io_errno == ENOSPC || io_errno == EDQUOT) {
                ++enospc_total_;
            }
            // Let CommitRollbackGuard clean up temp_bytes_, active_commits, waiters, and unlinked file cleanly.
            return (io_errno == ENOSPC || io_errno == EDQUOT || io_errno == ENOMEM)
                ? DS41_ERR_OOM_FLOOR
                : DS41_ERR_INTERNAL;
        }
    }

    ds41_status_t abort_key(uint64_t batch_handle, const uint8_t spool_key[32]) {
        if (batch_handle == 0ULL || !spool_key) return DS41_ERR_INVALID_ARG;
        Key key{};
        std::memcpy(key.data(), spool_key, 32u);

        std::lock_guard<std::mutex> lk(spool_mu_);
        if (!active_) return DS41_ERR_NOT_FOUND;
        auto bit = batches_.find(batch_handle);
        if (bit == batches_.end() || bit->second.releasing) return DS41_ERR_NOT_FOUND;
        if (bit->second.writer_keys.count(key) == 0u) return DS41_ERR_INVALID_ARG;
        auto iit = inflight_.find(key);
        if (iit == inflight_.end() || iit->second.writer_batch != batch_handle || iit->second.committing) {
            return DS41_ERR_INVALID_ARG;
        }

        abort_inflight_key_locked(bit->second, iit);
        spool_cv_.notify_all();
        return DS41_OK;
    }

    // Two-phase acyclic wait (T19): strictly rejects callers holding any pending WRITER_OWNED key!
    ds41_status_t wait_inflight(
        uint64_t batch_handle,
        uint32_t timeout_ms,
        ds41_cancel_check_fn should_cancel,
        void* cancel_user,
        ds41_spool_key_res_t* inout_res,
        size_t n) {
        if (batch_handle == 0ULL || (n > 0u && !inout_res)) return DS41_ERR_INVALID_ARG;

        const auto deadline = (timeout_ms > 0u)
            ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms))
            : std::chrono::steady_clock::time_point{};

        std::unique_lock<std::mutex> lk(spool_mu_);
        if (!active_) return DS41_ERR_NOT_FOUND;
        const uint64_t enter_gen = lifecycle_gen_;
        auto bit = batches_.find(batch_handle);
        if (bit == batches_.end() || bit->second.releasing) return DS41_ERR_NOT_FOUND;

        // T19 invariant: caller MUST finish all WRITER_OWNED keys BEFORE waiting on any waiter key!
        if (!bit->second.writer_keys.empty()) {
            return DS41_ERR_INVALID_ARG;
        }
        if (n != 0u && n != bit->second.orig_keys.size()) {
            return DS41_ERR_INVALID_ARG;
        }

        for (;;) {
            if (!active_ || lifecycle_gen_ != enter_gen) return DS41_ERR_NOT_FOUND;
            bit = batches_.find(batch_handle);
            if (bit == batches_.end() || bit->second.releasing) return DS41_ERR_NOT_FOUND;
            if (bit->second.waiter_keys.empty()) {
                return finalize_wait_results_locked(bit->second, inout_res, n);
            }
            if (should_cancel) {
                const ds41_cancel_check_fn cancel_fn = should_cancel;
                void* const cancel_arg = cancel_user;
                lk.unlock();
                const bool canceled = detail::safe_call_cancel(cancel_fn, cancel_arg);
                lk.lock();
                if (!active_ || lifecycle_gen_ != enter_gen) return DS41_ERR_NOT_FOUND;
                bit = batches_.find(batch_handle);
                if (bit == batches_.end() || bit->second.releasing) return DS41_ERR_NOT_FOUND;
                if (canceled) {
                    detach_waiters_locked(batch_handle, bit->second, /*mark_failed=*/true);
                    fill_batch_results_locked(bit->second, inout_res, n);
                    spool_cv_.notify_all();
                    return DS41_ERR_CANCELLED;
                }
                if (bit->second.waiter_keys.empty()) {
                    return finalize_wait_results_locked(bit->second, inout_res, n);
                }
            }
            if (timeout_ms == 0u || std::chrono::steady_clock::now() >= deadline) {
                detach_waiters_locked(batch_handle, bit->second, /*mark_failed=*/true);
                fill_batch_results_locked(bit->second, inout_res, n);
                spool_cv_.notify_all();
                return DS41_ERR_ADMISSION;
            }
            const auto next_wake = std::min(
                deadline,
                std::chrono::steady_clock::now() + std::chrono::milliseconds(20));
            spool_cv_.wait_until(lk, next_wake);
            if (!active_ || lifecycle_gen_ != enter_gen) return DS41_ERR_NOT_FOUND;
        }
    }

    void release_batch(uint64_t batch_handle) noexcept {
        if (batch_handle == 0ULL) return;
        std::unique_lock<std::mutex> lk(spool_mu_);
        const uint64_t enter_gen = lifecycle_gen_;
        if (!active_) return;
        auto bit = batches_.find(batch_handle);
        if (bit == batches_.end()) return;
        bit->second.releasing = true;
        // Wait for any concurrent commit_key on this batch to finish its unlocked I/O.
        while (bit->second.active_commits > 0u) {
            spool_cv_.wait(lk);
            if (!active_ || lifecycle_gen_ != enter_gen) return;
            bit = batches_.find(batch_handle);
            if (bit == batches_.end()) return;
        }

        // Auto-abort any remaining WRITER_OWNED keys.
        while (!bit->second.writer_keys.empty()) {
            const Key k = *bit->second.writer_keys.begin();
            auto iit = inflight_.find(k);
            if (iit != inflight_.end() && iit->second.writer_batch == batch_handle) {
                abort_inflight_key_locked(bit->second, iit);
            } else {
                bit->second.writer_keys.erase(k);
            }
        }

        // Detach any remaining WAITER_INFLIGHT keys.
        detach_waiters_locked(batch_handle, bit->second, /*mark_failed=*/true);

        // Release all pins held by this batch.
        for (const auto& kv : bit->second.pinned_keys) {
            decrement_pin_locked(kv.first, kv.second);
        }

        batches_.erase(bit);
        spool_cv_.notify_all();
    }

    // Called by engine submit under engine->mu: atomically clones an independent engine pin bound
    // to (key, file_gen) verified to belong to `batch_handle`, returning its committed identity & rows (C02 / M05).
    // Read-only pin metadata inspection (no pin_count or LRU mutation).
    // Used during submit admission and prefix-reuse vision_identity_sha256 matching BEFORE any
    // slot mutation or pin cloning occurs.
    bool peek_batch_pin_meta(
        uint64_t batch_handle,
        const Key& key,
        uint64_t file_gen,
        SpoolPinMeta* out_meta = nullptr) const noexcept {
        if (batch_handle == 0ULL || file_gen == 0ULL || detail::is_all_zero_key(key)) return false;
        std::lock_guard<std::mutex> lk(spool_mu_);
        if (!active_) return false;
        auto bit = batches_.find(batch_handle);
        if (bit == batches_.end() || bit->second.releasing) return false;
        auto pit = bit->second.pinned_keys.find(key);
        if (pit == bit->second.pinned_keys.end() || pit->second != file_gen) return false;

        auto cit = committed_.find(key);
        if (cit == committed_.end() || cit->second.file_gen != file_gen) return false;
        if (detail::is_all_zero_key(cit->second.vision_identity_sha256)) return false;

        if (out_meta) {
            out_meta->vision_identity_sha256 = cit->second.vision_identity_sha256;
            out_meta->rows = cit->second.rows;
        }
        return true;
    }

    bool clone_engine_pin(
        uint64_t batch_handle,
        const Key& key,
        uint64_t file_gen,
        SpoolPinMeta* out_meta = nullptr) {
        if (out_meta) *out_meta = SpoolPinMeta{};
        if (batch_handle == 0ULL || file_gen == 0ULL || detail::is_all_zero_key(key)) return false;

        std::lock_guard<std::mutex> lk(spool_mu_);
        if (!active_) return false;
        auto bit = batches_.find(batch_handle);
        if (bit == batches_.end() || bit->second.releasing) return false;
        auto pit = bit->second.pinned_keys.find(key);
        if (pit == bit->second.pinned_keys.end() || pit->second != file_gen) return false;

        auto cit = committed_.find(key);
        if (cit == committed_.end() || cit->second.file_gen != file_gen) return false;
        if (detail::is_all_zero_key(cit->second.vision_identity_sha256)) return false;

        ++cit->second.pin_count;
        cit->second.lru_tick = ++lru_clock_;
        if (out_meta) {
            out_meta->vision_identity_sha256 = cit->second.vision_identity_sha256;
            out_meta->rows = cit->second.rows;
        }
        return true;
    }

    void release_engine_pin(const Key& key, uint64_t file_gen) noexcept {
        if (file_gen == 0ULL) return;
        std::lock_guard<std::mutex> lk(spool_mu_);
        if (!active_) return;
        decrement_pin_locked(key, file_gen);
        spool_cv_.notify_all();
    }

    static constexpr uint32_t kMaxPendingIoJobs = 8u;
    static constexpr uint32_t kMaxOutstandingIoJobs = kMaxPendingIoJobs;
    static constexpr uint32_t kDefaultIoThreads = 4u;
    static constexpr uint32_t kMinIoThreads = 1u;
    static constexpr uint32_t kMaxIoThreads = 16u;
    static constexpr uint32_t kMaxLiveBuffers = 8u;

    void set_test_inject_read_delay_ms(uint32_t delay_ms) noexcept {
        if (io_hooks_) io_hooks_->read_delay_ms.store(delay_ms, std::memory_order_release);
    }

    void set_test_inject_header_delay_ms(uint32_t delay_ms) noexcept {
        if (io_hooks_) io_hooks_->header_delay_ms.store(delay_ms, std::memory_order_release);
    }

    void set_test_inject_io_exhausted(bool exhausted) noexcept {
        if (io_hooks_) io_hooks_->io_exhausted.store(exhausted, std::memory_order_release);
    }

    void set_test_inject_unlink_delay_ms(uint32_t delay_ms) noexcept {
        test_inject_unlink_delay_ms_.store(delay_ms, std::memory_order_release);
    }

    void set_test_inject_header_pread_errno(int err_no) noexcept {
        test_inject_header_pread_errno_.store(err_no, std::memory_order_release);
        if (io_hooks_) io_hooks_->header_pread_errno.store(err_no, std::memory_order_release);
    }

    void set_test_inject_payload_pread_errno(int err_no) noexcept {
        if (io_hooks_) io_hooks_->payload_pread_errno.store(err_no, std::memory_order_release);
    }

    void set_test_inject_startup_open_errno(int err_no) noexcept {
        test_inject_startup_open_errno_.store(err_no, std::memory_order_release);
    }

    void set_test_read_barrier(uint32_t limit, uint32_t skip_count = 0u) noexcept {
        if (!io_hooks_) return;
        std::lock_guard<std::mutex> blk(io_hooks_->barrier_mu);
        io_hooks_->read_barrier_entered.store(0u, std::memory_order_release);
        io_hooks_->read_barrier_skip.store(skip_count, std::memory_order_release);
        io_hooks_->read_barrier_release.store(limit == 0u, std::memory_order_release);
        io_hooks_->read_barrier_limit.store(limit, std::memory_order_release);
    }

    uint32_t test_read_barrier_entered() const noexcept {
        return io_hooks_ ? io_hooks_->read_barrier_entered.load(std::memory_order_acquire) : 0u;
    }

    bool wait_test_read_barrier_entered(uint32_t target, uint32_t timeout_ms = 5000u) const noexcept {
        if (!io_hooks_) return false;
        std::unique_lock<std::mutex> blk(io_hooks_->barrier_mu);
        return io_hooks_->barrier_cv.wait_for(
            blk, std::chrono::milliseconds(timeout_ms), [&]() {
                return io_hooks_->read_barrier_entered.load(std::memory_order_acquire) >= target;
            });
    }

    void release_test_read_barrier() noexcept {
        if (!io_hooks_) return;
        {
            std::lock_guard<std::mutex> blk(io_hooks_->barrier_mu);
            io_hooks_->read_barrier_release.store(true, std::memory_order_release);
            io_hooks_->read_barrier_limit.store(0u, std::memory_order_release);
            io_hooks_->read_barrier_skip.store(0u, std::memory_order_release);
        }
        io_hooks_->barrier_cv.notify_all();
    }

    void set_test_pre_verify_hook(std::function<void(uint32_t)> hook) {
        if (!io_hooks_) return;
        std::lock_guard<std::mutex> hlk(io_hooks_->pre_verify_hook_mu);
        io_hooks_->pre_verify_hook = std::move(hook);
    }

    void set_test_post_verify_hook(std::function<void(uint32_t)> hook) {
        if (!io_hooks_) return;
        std::lock_guard<std::mutex> hlk(io_hooks_->pre_verify_hook_mu);
        io_hooks_->post_verify_hook = std::move(hook);
    }

    void set_test_post_done_hook(std::function<void()> hook) {
        if (!io_hooks_) return;
        std::lock_guard<std::mutex> hlk(io_hooks_->pre_verify_hook_mu);
        io_hooks_->post_done_hook = std::move(hook);
    }

    void set_test_pre_enqueue_unlink_hook(std::function<void()> hook) {
        if (!io_hooks_) return;
        std::lock_guard<std::mutex> hlk(io_hooks_->pre_verify_hook_mu);
        io_hooks_->pre_enqueue_unlink_hook = std::move(hook);
    }

    void set_test_commit_fsync_hook(std::function<void()> hook) {
        if (!io_hooks_) return;
        std::lock_guard<std::mutex> hlk(io_hooks_->pre_verify_hook_mu);
        io_hooks_->commit_fsync_hook = std::move(hook);
    }

    void set_test_post_header_barrier(uint32_t target) noexcept {
        if (!io_hooks_) return;
        {
            std::lock_guard<std::mutex> blk(io_hooks_->barrier_mu);
            io_hooks_->post_header_arrived.store(0u, std::memory_order_release);
            io_hooks_->post_header_target.store(target, std::memory_order_release);
        }
        if (target == 0u) io_hooks_->barrier_cv.notify_all();
    }

    void set_test_shutdown_drain_wait_ms(uint32_t ms) noexcept {
        if (io_hooks_) io_hooks_->shutdown_drain_wait_ms.store(ms, std::memory_order_release);
    }

    void set_test_pool_stall_threshold_ms(uint32_t ms) noexcept {
        if (io_hooks_) io_hooks_->pool_stall_threshold_ms.store(ms, std::memory_order_release);
    }

    void set_test_unlink_barrier(uint32_t limit) noexcept {
        if (!io_hooks_) return;
        std::lock_guard<std::mutex> blk(io_hooks_->barrier_mu);
        io_hooks_->unlink_barrier_entered.store(0u, std::memory_order_release);
        io_hooks_->unlink_barrier_release.store(limit == 0u, std::memory_order_release);
        io_hooks_->unlink_barrier_limit.store(limit, std::memory_order_release);
    }

    bool wait_test_unlink_barrier_entered(uint32_t target, uint32_t timeout_ms = 5000u) const noexcept {
        if (!io_hooks_) return false;
        std::unique_lock<std::mutex> blk(io_hooks_->barrier_mu);
        return io_hooks_->barrier_cv.wait_for(
            blk, std::chrono::milliseconds(timeout_ms), [&]() {
                return io_hooks_->unlink_barrier_entered.load(std::memory_order_acquire) >= target;
            });
    }

    void release_test_unlink_barrier() noexcept {
        if (!io_hooks_) return;
        {
            std::lock_guard<std::mutex> blk(io_hooks_->barrier_mu);
            io_hooks_->unlink_barrier_release.store(true, std::memory_order_release);
            io_hooks_->unlink_barrier_limit.store(0u, std::memory_order_release);
        }
        io_hooks_->barrier_cv.notify_all();
    }

    bool wait_test_unlink_stopping(uint32_t timeout_ms = 5000u) const noexcept {
        std::unique_lock<std::mutex> ulk(unlink_mu_);
        return unlink_cv_.wait_for(
            ulk, std::chrono::milliseconds(timeout_ms),
            [&]() { return unlink_stop_; });
    }

    bool wait_unlink_idle_for_test(uint32_t timeout_ms = 5000u) const noexcept {
        std::unique_lock<std::mutex> ulk(unlink_mu_);
        return unlink_cv_.wait_for(
            ulk, std::chrono::milliseconds(timeout_ms),
            [&]() { return unlink_queue_.empty() && unlink_active_workers_ == 0u; });
    }

    bool wait_test_shutdown_waiting_commits(uint32_t timeout_ms = 5000u) const noexcept {
        std::unique_lock<std::mutex> lk(spool_mu_);
        return spool_cv_.wait_for(
            lk, std::chrono::milliseconds(timeout_ms),
            [&]() { return shutdown_waiting_commits_; });
    }

    void set_test_inject_worker_spawn_fail_at(int worker_idx) noexcept {
        if (io_hooks_) io_hooks_->worker_spawn_fail_at.store(worker_idx, std::memory_order_release);
    }

    void set_test_inject_enqueue_alloc_fail(bool fail) noexcept {
        if (io_hooks_) io_hooks_->enqueue_alloc_fail.store(fail, std::memory_order_release);
    }

    void reset_test_peak_io_counters() noexcept {
        std::lock_guard<std::mutex> lk(spool_mu_);
        last_peak_outstanding_io_jobs_ = 0u;
        last_peak_live_io_buffers_ = 0u;
        if (io_pool_) {
            io_pool_->peak_outstanding_jobs.store(0u, std::memory_order_release);
            if (io_pool_->buf_pool) {
                io_pool_->buf_pool->peak_live_count.store(0u, std::memory_order_release);
            }
        }
    }

    uint64_t retiring_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(spool_mu_);
        return retiring_bytes_;
    }

    size_t queued_io_jobs() const noexcept {
        std::shared_ptr<IoPoolState> pool;
        {
            std::lock_guard<std::mutex> lk(spool_mu_);
            pool = io_pool_;
        }
        if (!pool) return 0u;
        std::lock_guard<std::mutex> ilk(pool->mu);
        return pool->queue.size();
    }

    uint32_t outstanding_io_jobs() const noexcept {
        std::lock_guard<std::mutex> lk(spool_mu_);
        return (io_pool_ && io_pool_->outstanding_jobs)
            ? io_pool_->outstanding_jobs->load(std::memory_order_acquire)
            : 0u;
    }

    uint32_t peak_outstanding_io_jobs() const noexcept {
        std::lock_guard<std::mutex> lk(spool_mu_);
        return io_pool_
            ? io_pool_->peak_outstanding_jobs.load(std::memory_order_acquire)
            : last_peak_outstanding_io_jobs_;
    }

    uint32_t live_io_buffers() const noexcept {
        std::lock_guard<std::mutex> lk(spool_mu_);
        return (io_pool_ && io_pool_->buf_pool)
            ? io_pool_->buf_pool->live_count.load(std::memory_order_acquire)
            : 0u;
    }

    uint32_t peak_live_io_buffers() const noexcept {
        std::lock_guard<std::mutex> lk(spool_mu_);
        return (io_pool_ && io_pool_->buf_pool)
            ? io_pool_->buf_pool->peak_live_count.load(std::memory_order_acquire)
            : last_peak_live_io_buffers_;
    }

    uint64_t io_worker_threads_created() const noexcept {
        return io_hooks_ ? io_hooks_->worker_threads_created.load(std::memory_order_acquire) : 0ULL;
    }

    uint64_t io_jobs_executed() const noexcept {
        return io_hooks_ ? io_hooks_->jobs_executed.load(std::memory_order_acquire) : 0ULL;
    }

    uint64_t io_buffer_allocations() const noexcept {
        std::lock_guard<std::mutex> lk(spool_mu_);
        return (io_pool_ && io_pool_->buf_pool)
            ? io_pool_->buf_pool->alloc_count.load(std::memory_order_acquire)
            : last_io_buffer_allocations_;
    }

    bool wait_io_idle_for_test(uint32_t timeout_ms = 5000u) const noexcept {
        std::shared_ptr<IoPoolState> pool;
        {
            std::lock_guard<std::mutex> lk(spool_mu_);
            pool = io_pool_;
        }
        if (!pool || !pool->outstanding_jobs) return true;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        {
            std::unique_lock<std::mutex> ilk(pool->mu);
            if (!pool->idle_cv.wait_until(ilk, deadline, [&]() {
                    const bool jobs_zero = pool->outstanding_jobs->load(std::memory_order_acquire) == 0u;
                    const bool hooks_zero = !pool->hooks ||
                        pool->hooks->active_post_done_hooks.load(std::memory_order_acquire) == 0u;
                    return jobs_zero && hooks_zero;
                })) {
                return false;
            }
        }
        if (pool->buf_pool) {
            std::unique_lock<std::mutex> blk(pool->buf_pool->mu);
            if (!pool->buf_pool->live_cv.wait_until(blk, deadline, [&]() {
                    return pool->buf_pool->live_count.load(std::memory_order_acquire) == 0u;
                })) {
                return false;
            }
        }
        return true;
    }

    bool wait_io_counts_for_test(
        uint32_t min_outstanding,
        size_t min_queued,
        uint32_t min_live_bufs,
        uint32_t timeout_ms = 5000u) const noexcept {
        std::shared_ptr<IoPoolState> pool;
        {
            std::lock_guard<std::mutex> lk(spool_mu_);
            pool = io_pool_;
        }
        if (!pool || !pool->outstanding_jobs) return false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        {
            std::unique_lock<std::mutex> ilk(pool->mu);
            if (!pool->idle_cv.wait_until(ilk, deadline, [&]() {
                    return pool->outstanding_jobs->load(std::memory_order_acquire) >= min_outstanding &&
                           pool->queue.size() >= min_queued;
                })) {
                return false;
            }
        }
        if (min_live_bufs > 0u && pool->buf_pool) {
            std::unique_lock<std::mutex> blk(pool->buf_pool->mu);
            if (!pool->buf_pool->live_cv.wait_until(blk, deadline, [&]() {
                    return pool->buf_pool->live_count.load(std::memory_order_acquire) >= min_live_bufs;
                })) {
                return false;
            }
        }
        return true;
    }

    // Reads [row_lo, row_hi) up to an explicit absolute `deadline_tp` using zero-allocation `CancelCheckFn`
    // (shared directly by assemble_spool_chunk_rows so all lanes obey one exact deadline with no
    // std::function heap allocation inside noexcept lanes).
    ds41_status_t read_rows_verified_until(
        const Key& key,
        uint64_t file_gen,
        const std::array<uint8_t, 32>& expected_vision_identity_sha256,
        uint32_t row_lo,
        uint32_t row_hi,
        uint16_t* dst_bf16,
        std::chrono::steady_clock::time_point deadline_tp,
        uint32_t* out_fault_subcode = nullptr,
        CancelCheckFn should_cancel = nullptr,
        void* cancel_ctx = nullptr) noexcept {
        if (out_fault_subcode) *out_fault_subcode = 0u;
        if (file_gen == 0ULL || row_lo >= row_hi || !dst_bf16 || detail::is_all_zero_key(key)) {
            return DS41_ERR_INVALID_ARG;
        }
        if (safe_call_cancel_fn(should_cancel, cancel_ctx)) {
            return DS41_ERR_CANCELLED;
        }
        const bool has_deadline = true;
        auto io_timed_out = [&]() noexcept -> bool {
            return std::chrono::steady_clock::now() >= deadline_tp;
        };
        if (io_timed_out()) {
            if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_IO_TIMEOUT;
            return DS41_ERR_INTERNAL;
        }

        std::string path;
        std::shared_ptr<IoPoolState> pool;
        uint32_t expected_rows = 0u;
        uint64_t expected_disk_file_gen = 0ULL;
        uint64_t read_gen = 0ULL;
        UnlinkJob deferred_corrupt_unlink{};
        bool has_deferred_corrupt_unlink = false;
        {
            std::lock_guard<std::mutex> lk(spool_mu_);
            if (!active_) {
                if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_SPOOL_CORRUPT;
                return DS41_ERR_NOT_FOUND;
            }
            read_gen = lifecycle_gen_;
            auto cit = committed_.find(key);
            if (cit == committed_.end() || cit->second.file_gen != file_gen) {
                if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_SPOOL_CORRUPT;
                return DS41_ERR_NOT_FOUND;
            }
            if (cit->second.vision_identity_sha256 != expected_vision_identity_sha256 ||
                row_hi > cit->second.rows) {
                has_deferred_corrupt_unlink = retire_corrupt_locked(key, file_gen, deferred_corrupt_unlink);
                spool_cv_.notify_all();
            } else {
                try {
                    path = cit->second.path;
                } catch (const std::bad_alloc&) {
                    if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_OOM;
                    return DS41_ERR_OOM_FLOOR;
                }
                pool = io_pool_;
                expected_rows = cit->second.rows;
                expected_disk_file_gen = cit->second.disk_file_gen;
            }
        }
        if (has_deferred_corrupt_unlink) {
            (void)enqueue_unlink_job(std::move(deferred_corrupt_unlink), read_gen);
            if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_SPOOL_CORRUPT;
            return DS41_ERR_INTERNAL;
        }
        if (path.empty()) {
            if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_SPOOL_CORRUPT;
            return DS41_ERR_INTERNAL;
        }

        const auto fail_corrupt = [&]() noexcept -> ds41_status_t {
            if (!drop_corrupt_if_gen(key, file_gen, read_gen)) {
                if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_SPOOL_CORRUPT;
                return DS41_ERR_NOT_FOUND;
            }
            if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_SPOOL_CORRUPT;
            return DS41_ERR_INTERNAL;
        };

        const uint32_t inj_delay_ms = io_hooks_ ? io_hooks_->read_delay_ms.load(std::memory_order_acquire) : 0u;
        const uint32_t inj_hdr_delay_ms = io_hooks_ ? io_hooks_->header_delay_ms.load(std::memory_order_acquire) : 0u;
        const bool inj_exhausted = io_hooks_ && io_hooks_->io_exhausted.load(std::memory_order_acquire);
        const bool use_async_io = has_deadline || (should_cancel != nullptr) ||
                                  inj_delay_ms > 0u || inj_hdr_delay_ms > 0u || inj_exhausted;

        std::shared_ptr<ScopedFd> fd_ref;
        detail::ParsedVspHeader hdr{};
        uint64_t total_read_io_ns = 0ULL;
        uint64_t total_read_sha_ns = 0ULL;
        uint64_t blocks_verified = 0ULL;

        auto map_io_err = [&](AsyncIoRc rc) noexcept -> ds41_status_t {
            if (rc == AsyncIoRc::kCancelled) return DS41_ERR_CANCELLED;
            if (rc == AsyncIoRc::kTimeout) {
                if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_IO_TIMEOUT;
                return DS41_ERR_INTERNAL;
            }
            if (rc == AsyncIoRc::kExhausted) {
                // M-R2-13 / M-03: Resource exhaustion / ENOMEM / EMFILE / EAGAIN / EBUSY
                // never unlinks a valid committed spool file.
                if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_OOM;
                return DS41_ERR_OOM_FLOOR;
            }
            if (rc == AsyncIoRc::kIoError) {
                // M-03: Non-destructive I/O error preserves file on disk.
                if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_IO_TIMEOUT;
                return DS41_ERR_INTERNAL;
            }
            return fail_corrupt();
        };

        if (use_async_io) {
            if (safe_call_cancel_fn(should_cancel, cancel_ctx)) return DS41_ERR_CANCELLED;
            if (io_timed_out()) {
                if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_IO_TIMEOUT;
                return DS41_ERR_INTERNAL;
            }
            const auto hdr_t0 = std::chrono::steady_clock::now();
            const AsyncIoRc hrc = run_pool_open_and_header(
                pool, path, inj_hdr_delay_ms, has_deadline, deadline_tp, should_cancel, cancel_ctx, fd_ref, &hdr);
            const auto hdr_dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - hdr_t0).count();
            if (hdr_dt > 0) total_read_io_ns += static_cast<uint64_t>(hdr_dt);
            if (hrc != AsyncIoRc::kOk || !fd_ref || fd_ref->fd < 0) {
                return (hrc == AsyncIoRc::kOk) ? fail_corrupt() : map_io_err(hrc);
            }
        } else {
            const auto hdr_t0 = std::chrono::steady_clock::now();
            const int raw_fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
            if (raw_fd < 0) {
                const int err = errno;
                if (detail::is_non_corrupt_errno(err)) {
                    if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_OOM;
                    return DS41_ERR_OOM_FLOOR;
                }
                return fail_corrupt();
            }
            try {
                fd_ref = std::make_shared<ScopedFd>(raw_fd);
            } catch (...) {
                ::close(raw_fd);
                if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_OOM;
                return DS41_ERR_OOM_FLOOR;
            }
            struct stat st{};
            if (::fstat(fd_ref->fd, &st) != 0) {
                const int err = errno;
                if (detail::is_non_corrupt_errno(err)) {
                    if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_OOM;
                    return DS41_ERR_OOM_FLOOR;
                }
                return fail_corrupt();
            }
            if (!S_ISREG(st.st_mode)) {
                return fail_corrupt();
            }
            int herr = 0;
            const int inj_herr = io_hooks_ ? io_hooks_->header_pread_errno.load(std::memory_order_acquire) : 0;
            const detail::HeaderVerifyRc hrc = detail::read_and_verify_vsp_header_rc(
                fd_ref->fd, static_cast<uint64_t>(st.st_size), hdr, &herr, inj_herr);
            if (hrc == detail::HeaderVerifyRc::kSyscallErr) {
                if (herr == ECANCELED) return DS41_ERR_CANCELLED;
                const bool is_to = (herr == EIO || herr == ETIMEDOUT);
                if (out_fault_subcode) {
                    *out_fault_subcode = is_to ? DS41_FAULT_VIS_IO_TIMEOUT : DS41_FAULT_VIS_OOM;
                }
                return is_to ? DS41_ERR_INTERNAL : DS41_ERR_OOM_FLOOR;
            }
            if (hrc != detail::HeaderVerifyRc::kOk) {
                return fail_corrupt();
            }
            const auto hdr_dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - hdr_t0).count();
            if (hdr_dt > 0) total_read_io_ns += static_cast<uint64_t>(hdr_dt);
        }

        if (hdr.spool_key != key ||
            hdr.file_gen != expected_disk_file_gen ||
            hdr.vision_identity_sha256 != expected_vision_identity_sha256 ||
            hdr.rows != expected_rows ||
            row_hi > hdr.rows) {
            return fail_corrupt();
        }

        if (use_async_io && io_hooks_) {
            const uint32_t ph_target = io_hooks_->post_header_target.load(std::memory_order_acquire);
            if (ph_target > 0u) {
                std::unique_lock<std::mutex> blk(io_hooks_->barrier_mu);
                const uint32_t ticket =
                    io_hooks_->post_header_arrived.fetch_add(1u, std::memory_order_acq_rel);
                if (ticket + 1u >= ph_target) {
                    io_hooks_->barrier_cv.notify_all();
                } else {
                    io_hooks_->barrier_cv.wait(blk, [&]() {
                        return io_hooks_->post_header_target.load(std::memory_order_acquire) == 0u ||
                               io_hooks_->post_header_arrived.load(std::memory_order_acquire) >= ph_target;
                    });
                }
            }
        }

        constexpr size_t kRowBytes = static_cast<size_t>(ds41::vision_tx::kVisionRowBytesBf16);
        const uint32_t b_lo = row_lo / kSpoolBlockRows;
        const uint32_t b_hi = (row_hi - 1u) / kSpoolBlockRows;
        uint8_t* dst_bytes = reinterpret_cast<uint8_t*>(dst_bf16);

        auto block_params = [&](uint32_t b, size_t& out_bytes, off_t& out_off) noexcept -> bool {
            const uint32_t blk_rows = spool_block_row_len(hdr.rows, b);
            if (blk_rows == 0u || b >= hdr.num_blocks || b >= detail::kSpoolMaxBlocks) {
                return false;
            }
            out_bytes = static_cast<size_t>(blk_rows) * kRowBytes;
            out_off = static_cast<off_t>(hdr.header_bytes) +
                      static_cast<off_t>(static_cast<uint64_t>(b) * kSpoolBlockRows * kRowBytes);
            return true;
        };

        std::shared_ptr<AsyncPreadJob> cur_job;
        for (uint32_t b = b_lo; b <= b_hi; ++b) {
            if (safe_call_cancel_fn(should_cancel, cancel_ctx)) {
                if (cur_job) cur_job->abandoned.store(true, std::memory_order_release);
                return DS41_ERR_CANCELLED;
            }
            if (io_timed_out()) {
                if (cur_job) cur_job->abandoned.store(true, std::memory_order_release);
                if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_IO_TIMEOUT;
                return DS41_ERR_INTERNAL;
            }

            size_t blk_bytes = 0u;
            off_t blk_off = 0;
            if (!block_params(b, blk_bytes, blk_off)) {
                if (cur_job) cur_job->abandoned.store(true, std::memory_order_release);
                return fail_corrupt();
            }
            const uint32_t blk_rows = spool_block_row_len(hdr.rows, b);

            const uint8_t* blk_data = nullptr;
            std::shared_ptr<uint8_t[]> cur_buf;
            if (use_async_io) {
                if (!cur_job) {
                    const AsyncIoRc sub_rc = submit_bounded_io_job(
                        pool, fd_ref, blk_off, blk_bytes, inj_delay_ms,
                        /*allow_wait_buf=*/true, has_deadline, deadline_tp, should_cancel, cancel_ctx, cur_job);
                    if (sub_rc != AsyncIoRc::kOk) {
                        return map_io_err(sub_rc);
                    }
                }
                const AsyncIoRc io_rc = await_pool_pread_job(
                    pool, cur_job, has_deadline, deadline_tp, should_cancel, cancel_ctx);
                if (io_rc != AsyncIoRc::kOk) {
                    return map_io_err(io_rc);
                }
                total_read_io_ns += cur_job->io_ns;
                cur_buf = std::move(cur_job->buf);
                cur_job.reset();
                blk_data = cur_buf.get();
            } else if (cur_job) {
                const AsyncIoRc io_rc = await_pool_pread_job(
                    pool, cur_job, false, std::chrono::steady_clock::time_point::max(), nullptr, nullptr);
                if (io_rc != AsyncIoRc::kOk) {
                    return map_io_err(io_rc);
                }
                total_read_io_ns += cur_job->io_ns;
                cur_buf = std::move(cur_job->buf);
                cur_job.reset();
                blk_data = cur_buf.get();
            } else {
                try {
                    if (pool && pool->buf_pool) {
                        bool c = false, t = false;
                        cur_buf = pool->buf_pool->acquire_wait(
                            blk_bytes, false, std::chrono::steady_clock::time_point::max(),
                            nullptr, nullptr, c, t, &pool->stop,
                            +[](const void* p) noexcept -> bool {
                                return is_pool_stalled_raw(static_cast<const IoPoolState*>(p));
                            },
                            pool.get());
                        if (!cur_buf && c) return DS41_ERR_CANCELLED;
                    }
                } catch (...) {
                    cur_buf.reset();
                }
                if (!cur_buf) {
                    if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_OOM;
                    return DS41_ERR_OOM_FLOOR;
                }
                const auto io_t0 = std::chrono::steady_clock::now();
                const int inj_perr = io_hooks_ ? io_hooks_->payload_pread_errno.load(std::memory_order_acquire) : 0;
                int rerr = 0;
                const detail::ReadRc rrc = (inj_perr != 0)
                    ? (rerr = inj_perr, detail::ReadRc::kSyscallErr)
                    : detail::pread_all_fd_rc(fd_ref->fd, cur_buf.get(), blk_bytes, blk_off, &rerr);
                if (rrc == detail::ReadRc::kSyscallErr) {
                    if (rerr == ECANCELED) return DS41_ERR_CANCELLED;
                    const bool is_to = (rerr == EIO || rerr == ETIMEDOUT);
                    if (out_fault_subcode) {
                        *out_fault_subcode = is_to ? DS41_FAULT_VIS_IO_TIMEOUT : DS41_FAULT_VIS_OOM;
                    }
                    return is_to ? DS41_ERR_INTERNAL : DS41_ERR_OOM_FLOOR;
                }
                if (rrc != detail::ReadRc::kOk) {
                    return fail_corrupt();
                }
                detail::fadvise_dontneed(fd_ref->fd, blk_off, static_cast<off_t>(blk_bytes));
                const auto io_dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - io_t0).count();
                if (io_dt > 0) total_read_io_ns += static_cast<uint64_t>(io_dt);
                blk_data = cur_buf.get();
            }

            if (safe_call_cancel_fn(should_cancel, cancel_ctx)) {
                return DS41_ERR_CANCELLED;
            }
            if (io_timed_out()) {
                if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_IO_TIMEOUT;
                return DS41_ERR_INTERNAL;
            }

            // 2x2.5MiB double-buffered prefetch: submit block b+1 to IoPoolState BEFORE hashing block b.
            // Uses allow_wait_buf=false so prefetch never blocks if all kMaxLiveBuffers are busy.
            std::shared_ptr<AsyncPreadJob> next_job;
            if (b < b_hi && !inj_exhausted && pool) {
                size_t next_bytes = 0u;
                off_t next_off = 0;
                if (block_params(b + 1u, next_bytes, next_off)) {
                    const AsyncIoRc pf_rc = submit_bounded_io_job(
                        pool, fd_ref, next_off, next_bytes, inj_delay_ms,
                        /*allow_wait_buf=*/false, has_deadline, deadline_tp, should_cancel, cancel_ctx, next_job);
                    if (pf_rc != AsyncIoRc::kOk) {
                        next_job.reset();
                    }
                }
            }

            if (io_hooks_) {
                try {
                    std::function<void(uint32_t)> hook;
                    {
                        std::lock_guard<std::mutex> hlk(io_hooks_->pre_verify_hook_mu);
                        hook = io_hooks_->pre_verify_hook;
                    }
                    if (hook) {
                        hook(b);
                    }
                } catch (...) {
                }
            }

            const auto sha_t0 = std::chrono::steady_clock::now();
            const auto actual_sha = detail::sha256_bytes(blk_data, blk_bytes);
            const auto sha_dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - sha_t0).count();
            if (sha_dt > 0) total_read_sha_ns += static_cast<uint64_t>(sha_dt);
            ++blocks_verified;
            if (io_hooks_) {
                try {
                    std::function<void(uint32_t)> hook;
                    {
                        std::lock_guard<std::mutex> hlk(io_hooks_->pre_verify_hook_mu);
                        hook = io_hooks_->post_verify_hook;
                    }
                    if (hook) {
                        hook(b);
                    }
                } catch (...) {
                }
            }
            if (actual_sha != hdr.block_sha256[b]) {
                if (next_job) next_job->abandoned.store(true, std::memory_order_release);
                return fail_corrupt();
            }

            if (safe_call_cancel_fn(should_cancel, cancel_ctx) ||
                (pool && pool->stop.load(std::memory_order_acquire))) {
                if (next_job) next_job->abandoned.store(true, std::memory_order_release);
                return DS41_ERR_CANCELLED;
            }
            if (io_timed_out()) {
                if (next_job) next_job->abandoned.store(true, std::memory_order_release);
                if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_IO_TIMEOUT;
                return DS41_ERR_INTERNAL;
            }

            // Copy ONLY the intersection rows [copy_lo, copy_hi) into dst_bf16.
            const uint32_t blk_start = b * kSpoolBlockRows;
            const uint32_t blk_end = blk_start + blk_rows;
            const uint32_t copy_lo = std::max(row_lo, blk_start);
            const uint32_t copy_hi = std::min(row_hi, blk_end);
            if (copy_lo < copy_hi) {
                const size_t src_off = static_cast<size_t>(copy_lo - blk_start) * kRowBytes;
                const size_t dst_off = static_cast<size_t>(copy_lo - row_lo) * kRowBytes;
                const size_t copy_bytes = static_cast<size_t>(copy_hi - copy_lo) * kRowBytes;
                std::memcpy(dst_bytes + dst_off, blk_data + src_off, copy_bytes);
            }

            // Return slot 0 buffer to IoBufferPool before next iteration's prefetch.
            cur_buf.reset();
            cur_job = std::move(next_job);
        }
        if (safe_call_cancel_fn(should_cancel, cancel_ctx) ||
            (pool && pool->stop.load(std::memory_order_acquire)) ||
            !active_flag_.load(std::memory_order_acquire)) {
            return DS41_ERR_CANCELLED;
        }
        if (io_timed_out()) {
            if (out_fault_subcode) *out_fault_subcode = DS41_FAULT_VIS_IO_TIMEOUT;
            return DS41_ERR_INTERNAL;
        }
        record_read_perf(static_cast<uint64_t>(row_hi - row_lo) * kRowBytes, blocks_verified,
                         total_read_sha_ns, total_read_io_ns);
        return DS41_OK;
    }

    // Reads [row_lo, row_hi) with per-256-row block SHA-256 + header key/gen/identity check (C01 / M02 / M05).
    // P0-3: Uses bounded persistent I/O worker pool (DS41_IMG_SPOOL_IO_THREADS default 4, [1,16],
    // max kMaxPendingIoJobs = 8) with 2-slot double-buffered 2.5 MiB reusable buffers (overlaps block b
    // hardware SHA-256 + copy on the caller with pool pread of block b+1) and reference-counted ScopedFd /
    // IoBufferPool so cancelled/timed-out/shutdown orphaned jobs never dangle, leak, or block.
    ds41_status_t read_rows_verified(
        const Key& key,
        uint64_t file_gen,
        const std::array<uint8_t, 32>& expected_vision_identity_sha256,
        uint32_t row_lo,
        uint32_t row_hi,
        uint16_t* dst_bf16,
        uint32_t* out_fault_subcode = nullptr,
        uint32_t io_timeout_ms = 0u,
        const std::function<bool()>& should_cancel = {}) {
        if (out_fault_subcode) *out_fault_subcode = 0u;
        if (file_gen == 0ULL || row_lo >= row_hi || !dst_bf16 || detail::is_all_zero_key(key)) {
            return DS41_ERR_INVALID_ARG;
        }
        // HIGH-1: Normalize io_timeout_ms == 0 to finite default kDefaultSpoolIoTimeoutMs (5000 ms).
        const uint32_t eff_timeout_ms =
            (io_timeout_ms == 0u) ? kDefaultSpoolIoTimeoutMs : io_timeout_ms;
        const auto deadline_tp =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_timeout_ms);
        CancelCheckFn cfn = nullptr;
        void* cctx = nullptr;
        if (should_cancel) {
            cfn = +[](void* p) noexcept -> bool {
                return safe_call_cancel(*static_cast<const std::function<bool()>*>(p));
            };
            cctx = const_cast<void*>(static_cast<const void*>(&should_cancel));
        }
        return read_rows_verified_until(
            key, file_gen, expected_vision_identity_sha256,
            row_lo, row_hi, dst_bf16, deadline_tp, out_fault_subcode, cfn, cctx);
    }

    void drop_corrupt(const Key& key, uint64_t file_gen) noexcept {
        if (file_gen == 0ULL) return;
        UnlinkJob uj{};
        bool schedule = false;
        uint64_t expected_gen = 0ULL;
        {
            std::lock_guard<std::mutex> lk(spool_mu_);
            if (!active_) return;
            expected_gen = lifecycle_gen_;
            schedule = retire_corrupt_locked(key, file_gen, uj);
            spool_cv_.notify_all();
        }
        // H-05: Unlink happens asynchronously OUTSIDE spool_mu_ and off the inference thread!
        if (schedule) {
            (void)enqueue_unlink_job(std::move(uj), expected_gen);
        }
    }

    // Cross-generation isolated corrupt drop for read_rows_verified (HIGH-01 / HIGH-02):
    // verifies active_ && lifecycle_gen_ == expected_lifecycle_gen under spool_mu_ so a
    // stale reader from an old lifecycle never drops a healthy entry in a new lifecycle.
    bool drop_corrupt_if_gen(
        const Key& key,
        uint64_t file_gen,
        uint64_t expected_lifecycle_gen) noexcept {
        if (file_gen == 0ULL) return false;
        UnlinkJob uj{};
        bool schedule = false;
        bool same_gen = false;
        {
            std::lock_guard<std::mutex> lk(spool_mu_);
            if (active_ && lifecycle_gen_ == expected_lifecycle_gen) {
                same_gen = true;
                schedule = retire_corrupt_locked(key, file_gen, uj);
                spool_cv_.notify_all();
            }
        }
        if (schedule) {
            if (io_hooks_) {
                try {
                    std::function<void()> hook;
                    {
                        std::lock_guard<std::mutex> hlk(io_hooks_->pre_verify_hook_mu);
                        hook = io_hooks_->pre_enqueue_unlink_hook;
                    }
                    if (hook) {
                        hook();
                    }
                } catch (...) {
                }
            }
            const bool pinned = uj.is_corrupt_pinned;
            const uint64_t rid = uj.retire_id;
            if (!enqueue_unlink_job(std::move(uj), expected_lifecycle_gen) && !pinned) {
                std::lock_guard<std::mutex> lk(spool_mu_);
                if (active_ && lifecycle_gen_ == expected_lifecycle_gen) {
                    auto rit = retiring_.find(rid);
                    if (rit != retiring_.end()) rit->second.unlink_failed = true;
                }
            }
        }
        return same_gen;
    }

    ds41_spool_stats_t stats() const noexcept {
        std::lock_guard<std::mutex> lk(spool_mu_);
        ds41_spool_stats_t s{};
        s.cap_bytes = cap_bytes_;
        s.committed_bytes = committed_bytes_;
        s.pinned_bytes = pinned_bytes_;
        s.evictable_bytes = evictable_bytes_;
        s.temp_bytes = temp_bytes_;
        s.reserved_bytes = reserved_bytes_;
        s.hits_total = hits_total_;
        s.misses_total = misses_total_;
        s.evictions_total = evictions_total_;
        s.corrupt_drops_total = corrupt_drops_total_;
        s.enospc_total = enospc_total_;
        return s;
    }

    // Diagnostic / unit-test observability helpers.
    uint64_t dir_fsyncs_total() const noexcept {
        return dir_fsyncs_total_.load(std::memory_order_acquire);
    }
    SpoolPerfStats perf_stats() const noexcept {
        SpoolPerfStats ps{};
        ps.commit_calls = commit_calls_total_.load(std::memory_order_acquire);
        ps.commit_keys = commit_keys_total_.load(std::memory_order_acquire);
        ps.commit_bytes = commit_bytes_total_.load(std::memory_order_acquire);
        ps.commit_sha_ns_total = commit_sha_ns_total_.load(std::memory_order_acquire);
        ps.commit_io_ns_total = commit_io_ns_total_.load(std::memory_order_acquire);
        ps.last_commit_sha_ns = last_commit_sha_ns_.load(std::memory_order_acquire);
        ps.last_commit_io_ns = last_commit_io_ns_.load(std::memory_order_acquire);
        ps.dir_fsync_count = dir_fsync_count_total_.load(std::memory_order_acquire);
        ps.dir_fsync_ns_total = dir_fsync_ns_total_.load(std::memory_order_acquire);
        ps.last_dir_fsync_ns = last_dir_fsync_ns_.load(std::memory_order_acquire);
        ps.read_calls = read_calls_total_.load(std::memory_order_acquire);
        ps.read_bytes = read_bytes_total_.load(std::memory_order_acquire);
        ps.blocks_verified = blocks_verified_total_.load(std::memory_order_acquire);
        ps.read_sha_ns_total = read_sha_ns_total_.load(std::memory_order_acquire);
        ps.read_io_ns_total = read_io_ns_total_.load(std::memory_order_acquire);
        ps.last_read_sha_ns = last_read_sha_ns_.load(std::memory_order_acquire);
        ps.last_read_io_ns = last_read_io_ns_.load(std::memory_order_acquire);
        return ps;
    }
    void set_test_inject_write_errno(int err_no) noexcept {
        test_inject_write_errno_.store(err_no, std::memory_order_release);
    }
    std::string vsp_path_for(const Key& key, uint64_t file_gen) const {
        std::lock_guard<std::mutex> lk(spool_mu_);
        auto cit = committed_.find(key);
        if (cit != committed_.end() && cit->second.file_gen == file_gen) {
            return cit->second.path;
        }
        return dir_ + "/" + detail::key_to_hex(key) + "." + std::to_string(file_gen) + ".vsp";
    }

private:
    struct CommittedEntry {
        Key key{};
        std::array<uint8_t, 32> vision_identity_sha256{};
        uint64_t file_gen = 0ULL;
        uint64_t disk_file_gen = 0ULL;
        uint32_t rows = 0u;
        uint64_t disk_bytes = 0ULL;
        uint32_t pin_count = 0u;
        uint64_t lru_tick = 0ULL;
        bool unlinked = false;
        std::string path;
    };

    struct InflightEntry {
        Key key{};
        uint64_t writer_batch = 0ULL;
        uint64_t file_gen = 0ULL;
        uint32_t rows = 0u;
        uint64_t disk_bytes = 0ULL;
        bool committing = false;
        std::set<uint64_t> waiter_batches;
    };

    struct BatchState {
        std::vector<Key> orig_keys;
        std::map<Key, uint64_t> pinned_keys; // key -> file_gen
        std::set<Key> writer_keys;
        std::set<Key> waiter_keys;
        std::set<Key> aborted_waiter_keys;
        uint32_t active_commits = 0u;
        bool releasing = false;
        bool waiter_failed = false;
    };

    uint64_t alloc_batch_handle_locked() noexcept {
        uint64_t h = next_batch_handle_++;
        if (h == 0ULL) h = next_batch_handle_++;
        return h;
    }

    void abort_inflight_key_locked(BatchState& writer_bs, std::map<Key, InflightEntry>::iterator iit) noexcept {
        const Key k = iit->first;
        const uint64_t db = iit->second.disk_bytes;
        reserved_bytes_ -= db;
        for (uint64_t wh : iit->second.waiter_batches) {
            auto wbit = batches_.find(wh);
            if (wbit != batches_.end() && wbit->second.waiter_keys.erase(k) > 0u) {
                wbit->second.waiter_failed = true;
                try { wbit->second.aborted_waiter_keys.insert(k); } catch (...) {}
            }
        }
        writer_bs.writer_keys.erase(k);
        inflight_.erase(iit);
    }

    void detach_waiters_locked(uint64_t batch_handle, BatchState& bs, bool mark_failed) {
        for (const Key& k : bs.waiter_keys) {
            auto iit = inflight_.find(k);
            if (iit != inflight_.end()) {
                iit->second.waiter_batches.erase(batch_handle);
            }
            if (mark_failed) {
                try { bs.aborted_waiter_keys.insert(k); } catch (...) {}
                bs.waiter_failed = true;
            }
        }
        bs.waiter_keys.clear();
    }

    bool is_live_committed_pin_locked(const Key& k, uint64_t expected_gen) const noexcept {
        if (expected_gen == 0ULL) return false;
        const auto cit = committed_.find(k);
        if (cit == committed_.end()) return false;
        if (cit->second.file_gen != expected_gen) return false;
        if (cit->second.pin_count == 0u) return false;
        if (detail::is_all_zero_key(cit->second.vision_identity_sha256)) return false;
        return true;
    }

    void fill_batch_results_locked(const BatchState& bs, ds41_spool_key_res_t* inout_res, size_t n) const {
        if (!inout_res || n == 0u || bs.orig_keys.size() != n) return;
        for (size_t i = 0u; i < n; ++i) {
            const Key& k = bs.orig_keys[i];
            inout_res[i] = ds41_spool_key_res_t{};
            auto pit = bs.pinned_keys.find(k);
            if (pit != bs.pinned_keys.end()) {
                if (is_live_committed_pin_locked(k, pit->second)) {
                    inout_res[i].state = DS41_SPOOL_KEY_HIT_PINNED;
                    inout_res[i].file_gen = pit->second;
                } else {
                    inout_res[i].state = DS41_SPOOL_KEY_NONE;
                    inout_res[i].file_gen = 0ULL;
                }
            } else if (bs.writer_keys.count(k) != 0u) {
                inout_res[i].state = DS41_SPOOL_KEY_WRITER_OWNED;
                inout_res[i].file_gen = 0ULL;
            } else if (bs.waiter_keys.count(k) != 0u) {
                inout_res[i].state = DS41_SPOOL_KEY_WAITER_INFLIGHT;
                inout_res[i].file_gen = 0ULL;
            } else {
                inout_res[i].state = DS41_SPOOL_KEY_NONE;
                inout_res[i].file_gen = 0ULL;
            }
        }
    }

    // MEDIUM-1: Shared completion recheck under spool_mu_ for both success exits of wait_inflight().
    // Verifies every pinned_key is still present in committed_ with matching runtime file_gen and
    // live pin_count; retired corrupt entries are reported as DS41_SPOOL_KEY_NONE and force
    // DS41_ERR_NOT_FOUND while preserving pinned_keys for subsequent release_batch() cleanup.
    ds41_status_t finalize_wait_results_locked(BatchState& bs, ds41_spool_key_res_t* inout_res, size_t n) noexcept {
        bool failed = bs.waiter_failed || !bs.aborted_waiter_keys.empty();
        for (const auto& kv : bs.pinned_keys) {
            if (!is_live_committed_pin_locked(kv.first, kv.second)) {
                failed = true;
            }
        }
        fill_batch_results_locked(bs, inout_res, n);
        if (failed) {
            bs.waiter_failed = true;
            return DS41_ERR_NOT_FOUND;
        }
        return DS41_OK;
    }

    struct RetiringEntry {
        uint64_t id = 0ULL;
        uint64_t disk_bytes = 0ULL;
        std::string path;
        bool is_eviction = false;
        bool unlink_failed = false;
    };

    void shutdown_with_lifecycle_lock_held() noexcept {
        std::shared_ptr<IoPoolState> old_io_pool;
        {
            std::lock_guard<std::mutex> lk(spool_mu_);
            active_ = false;
            active_flag_.store(false, std::memory_order_release);
            if (io_pool_) {
                last_peak_outstanding_io_jobs_ =
                    io_pool_->peak_outstanding_jobs.load(std::memory_order_acquire);
                if (io_pool_->buf_pool) {
                    last_peak_live_io_buffers_ =
                        io_pool_->buf_pool->peak_live_count.load(std::memory_order_acquire);
                    last_io_buffer_allocations_ =
                        io_pool_->buf_pool->alloc_count.load(std::memory_order_acquire);
                }
                old_io_pool = std::move(io_pool_);
            }
        }
        spool_cv_.notify_all();
        stop_io_pool(std::move(old_io_pool));
        {
            std::unique_lock<std::mutex> lk(spool_mu_);
            shutdown_waiting_commits_ = (active_commit_ops_ > 0ULL);
            spool_cv_.notify_all();
            spool_cv_.wait(lk, [&]() { return active_commit_ops_ == 0ULL; });
            shutdown_waiting_commits_ = false;
        }
        stop_unlink_workers();
        {
            std::lock_guard<std::mutex> lk(spool_mu_);
            ++lifecycle_gen_;
            committed_.clear();
            retired_corrupt_.clear();
            retiring_.clear();
            inflight_.clear();
            batches_.clear();
            committed_bytes_ = 0ULL;
            pinned_bytes_ = 0ULL;
            evictable_bytes_ = 0ULL;
            temp_bytes_ = 0ULL;
            reserved_bytes_ = 0ULL;
            retiring_bytes_ = 0ULL;
            if (dir_lock_fd_ >= 0) {
                (void)::flock(dir_lock_fd_, LOCK_UN);
                ::close(dir_lock_fd_);
                dir_lock_fd_ = -1;
            }
        }
        spool_cv_.notify_all();
    }

    struct UnlinkJob {
        uint64_t retire_id = 0ULL;
        uint64_t lifecycle_gen = 0ULL;
        Key corrupt_key{};
        uint64_t corrupt_gen = 0ULL;
        std::string path;
        bool is_eviction = false;
        bool is_corrupt_pinned = false;
    };

    bool start_unlink_workers(uint64_t gen) noexcept {
        std::lock_guard<std::mutex> ulk(unlink_mu_);
        unlink_lifecycle_gen_ = gen;
        unlink_stop_ = false;
        if (!unlink_workers_.empty()) return true;
        try {
            constexpr size_t kNumUnlinkWorkers = 2u;
            unlink_workers_.reserve(kNumUnlinkWorkers);
            for (size_t i = 0u; i < kNumUnlinkWorkers; ++i) {
                unlink_workers_.emplace_back([this]() noexcept { unlink_worker_loop(); });
            }
        } catch (...) {
        }
        return !unlink_workers_.empty();
    }

    void stop_unlink_workers() noexcept {
        std::vector<std::thread> workers;
        {
            std::lock_guard<std::mutex> ulk(unlink_mu_);
            ++unlink_lifecycle_gen_;
            unlink_stop_ = true;
            // MEDIUM-01: Keep already-queued unlink jobs and drain them cleanly before releasing flock.
            workers.swap(unlink_workers_);
        }
        unlink_cv_.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) {
                try { t.join(); } catch (...) {}
            }
        }
    }

    bool enqueue_unlink_job(UnlinkJob job, uint64_t expected_gen) noexcept {
        bool queued = false;
        try {
            {
                std::lock_guard<std::mutex> ulk(unlink_mu_);
                if (!unlink_workers_.empty() && !unlink_stop_ &&
                    unlink_lifecycle_gen_ == expected_gen) {
                    job.lifecycle_gen = expected_gen;
                    unlink_queue_.push_back(std::move(job));
                    queued = true;
                }
            }
            if (queued) {
                unlink_cv_.notify_all();
            }
            // H-R4-07: NEVER run synchronous filesystem unlink inline on the inference thread!
            // Keep bytes conservatively charged in retiring_bytes_ / retired_corrupt_ on dispatch failure.
        } catch (...) {
            queued = false;
        }
        return queued;
    }

    bool enqueue_unlink_jobs(std::vector<UnlinkJob> jobs, uint64_t expected_gen) noexcept {
        if (jobs.empty()) return true;
        bool queued = false;
        try {
            {
                std::lock_guard<std::mutex> ulk(unlink_mu_);
                if (!unlink_workers_.empty() && !unlink_stop_ &&
                    unlink_lifecycle_gen_ == expected_gen) {
                    const size_t base_sz = unlink_queue_.size();
                    try {
                        for (auto& j : jobs) {
                            j.lifecycle_gen = expected_gen;
                            unlink_queue_.push_back(std::move(j));
                        }
                        queued = true;
                    } catch (...) {
                        while (unlink_queue_.size() > base_sz) {
                            unlink_queue_.pop_back();
                        }
                        queued = false;
                    }
                }
            }
            unlink_cv_.notify_all();
            // H-R4-07: NEVER run synchronous filesystem unlink inline on the inference thread!
        } catch (...) {
            queued = false;
            unlink_cv_.notify_all();
        }
        return queued;
    }

    void execute_unlink_job(const UnlinkJob& job) noexcept {
        const uint32_t delay_ms = test_inject_unlink_delay_ms_.load(std::memory_order_acquire);
        if (delay_ms > 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
        if (io_hooks_) {
            const uint32_t lim = io_hooks_->unlink_barrier_limit.load(std::memory_order_acquire);
            if (lim > 0u) {
                const uint32_t ticket =
                    io_hooks_->unlink_barrier_entered.fetch_add(1u, std::memory_order_acq_rel);
                if (ticket < lim) {
                    std::unique_lock<std::mutex> blk(io_hooks_->barrier_mu);
                    io_hooks_->barrier_cv.notify_all();
                    io_hooks_->barrier_cv.wait(blk, [&]() {
                        return io_hooks_->unlink_barrier_release.load(std::memory_order_acquire);
                    });
                }
            }
        }
        const bool ok = detail::unlink_confirmed(job.path);
        std::lock_guard<std::mutex> lk(spool_mu_);
        if (lifecycle_gen_ != job.lifecycle_gen) {
            return;
        }
        if (job.is_corrupt_pinned) {
            auto rit = retired_corrupt_.find({job.corrupt_key, job.corrupt_gen});
            if (rit != retired_corrupt_.end()) {
                if (ok) {
                    rit->second.unlinked = true;
                    if (rit->second.pin_count == 0u) {
                        committed_bytes_ -= rit->second.disk_bytes;
                        pinned_bytes_ -= rit->second.disk_bytes;
                        retired_corrupt_.erase(rit);
                    }
                }
            }
        } else {
            auto rit = retiring_.find(job.retire_id);
            if (rit != retiring_.end()) {
                if (ok) {
                    // M08 / H-05: Credit freed capacity ONLY after unlink confirms!
                    retiring_bytes_ -= rit->second.disk_bytes;
                    if (rit->second.is_eviction) ++evictions_total_;
                    retiring_.erase(rit);
                } else {
                    // Keep disk_bytes charged in retiring_bytes_ so capacity is NEVER over-credited!
                    rit->second.unlink_failed = true;
                }
            }
        }
        spool_cv_.notify_all();
    }

    void unlink_worker_loop() noexcept {
        for (;;) {
            UnlinkJob job{};
            {
                std::unique_lock<std::mutex> ulk(unlink_mu_);
                unlink_cv_.wait(ulk, [&]() { return unlink_stop_ || !unlink_queue_.empty(); });
                if (unlink_stop_ && unlink_queue_.empty()) break;
                if (unlink_queue_.empty()) continue;
                job = std::move(unlink_queue_.front());
                unlink_queue_.pop_front();
                ++unlink_active_workers_;
            }
            execute_unlink_job(job);
            {
                std::lock_guard<std::mutex> ulk(unlink_mu_);
                if (unlink_active_workers_ > 0u) --unlink_active_workers_;
            }
            unlink_cv_.notify_all();
        }
    }

    void decrement_pin_locked(const Key& key, uint64_t file_gen) noexcept {
        auto cit = committed_.find(key);
        if (cit != committed_.end() && cit->second.file_gen == file_gen) {
            if (cit->second.pin_count > 0u) {
                --cit->second.pin_count;
                if (cit->second.pin_count == 0u) {
                    pinned_bytes_ -= cit->second.disk_bytes;
                    evictable_bytes_ += cit->second.disk_bytes;
                    cit->second.lru_tick = ++lru_clock_;
                }
            }
            return;
        }
        auto rit = retired_corrupt_.find({key, file_gen});
        if (rit != retired_corrupt_.end()) {
            if (rit->second.pin_count > 0u) {
                --rit->second.pin_count;
            }
            // H-05: NEVER call synchronous ::unlink() under spool_mu_!
            // If async unlink already confirmed, reclaim immediately; otherwise the async unlink
            // worker reclaims committed_bytes_ / pinned_bytes_ upon completion!
            if (rit->second.pin_count == 0u && rit->second.unlinked) {
                committed_bytes_ -= rit->second.disk_bytes;
                pinned_bytes_ -= rit->second.disk_bytes;
                retired_corrupt_.erase(rit);
            }
        }
    }

    // H-05: Transitions a confirmed-corrupt entry into Retiring under spool_mu_ WITHOUT calling
    // ::unlink() under the mutex! Caller dispatches `out_job` after releasing spool_mu_.
    bool retire_corrupt_locked(const Key& key, uint64_t file_gen, UnlinkJob& out_job) noexcept {
        auto cit = committed_.find(key);
        if (cit == committed_.end() || cit->second.file_gen != file_gen) return false;
        ++corrupt_drops_total_;
        const uint64_t db = cit->second.disk_bytes;
        if (cit->second.pin_count == 0u) {
            const uint64_t rid = next_retire_id_++;
            try {
                RetiringEntry re{};
                re.id = rid;
                re.disk_bytes = db;
                re.path = cit->second.path;
                re.is_eviction = false;
                out_job = UnlinkJob{};
                out_job.retire_id = rid;
                out_job.lifecycle_gen = lifecycle_gen_;
                out_job.path = re.path;
                out_job.is_eviction = false;
                out_job.is_corrupt_pinned = false;
                retiring_.emplace(rid, std::move(re));
                committed_bytes_ -= db;
                evictable_bytes_ -= db;
                retiring_bytes_ += db;
                committed_.erase(cit);
                return true;
            } catch (...) {
                return false;
            }
        } else {
            // Keep bytes accounted in committed_bytes_ + pinned_bytes_ until pins drain AND async unlink confirms.
            try {
                out_job = UnlinkJob{};
                out_job.lifecycle_gen = lifecycle_gen_;
                out_job.corrupt_key = key;
                out_job.corrupt_gen = file_gen;
                out_job.path = cit->second.path;
                out_job.is_eviction = false;
                out_job.is_corrupt_pinned = true;
                auto [rit, ins_ok] = retired_corrupt_.emplace(std::make_pair(key, file_gen), CommittedEntry{});
                if (!ins_ok) return false;
                rit->second = std::move(cit->second);
                rit->second.unlinked = false;
                committed_.erase(cit);
                return true;
            } catch (...) {
                return false;
            }
        }
    }

    static std::atomic<uint64_t>& global_file_gen_floor() noexcept {
        static std::atomic<uint64_t> floor{1ULL};
        return floor;
    }

    static uint64_t reserve_file_gen_range(uint64_t local_floor, uint64_t count) noexcept {
        auto& fl = global_file_gen_floor();
        uint64_t cur = fl.load(std::memory_order_acquire);
        uint64_t base = 0ULL;
        uint64_t next = 0ULL;
        do {
            base = std::max<uint64_t>({1ULL, local_floor, cur});
            if (base == std::numeric_limits<uint64_t>::max()) {
                return 0ULL;
            }
            if (count > std::numeric_limits<uint64_t>::max() - base) {
                return 0ULL;
            }
            next = base + count;
        } while (!fl.compare_exchange_weak(
            cur, next, std::memory_order_acq_rel, std::memory_order_acquire));
        return base;
    }

    // Lock order invariant: lifecycle_mu_ is always outermost (only init(), shutdown(), ~DiskImageSpool()).
    std::mutex lifecycle_mu_;
    mutable std::mutex spool_mu_;
    mutable std::condition_variable spool_cv_;
    bool active_ = false;
    std::atomic<bool> active_flag_{false};
    bool shutdown_waiting_commits_ = false;
    uint64_t lifecycle_gen_ = 0ULL;
    uint64_t active_commit_ops_ = 0ULL;
    int dir_lock_fd_ = -1;
    std::string dir_;
    uint64_t cap_bytes_ = 0ULL;

    std::map<Key, CommittedEntry> committed_;
    std::map<std::pair<Key, uint64_t>, CommittedEntry> retired_corrupt_;
    std::unordered_map<uint64_t, RetiringEntry> retiring_;
    std::map<Key, InflightEntry> inflight_;
    std::unordered_map<uint64_t, BatchState> batches_;

    uint64_t committed_bytes_ = 0ULL;
    uint64_t pinned_bytes_ = 0ULL;
    uint64_t evictable_bytes_ = 0ULL;
    uint64_t temp_bytes_ = 0ULL;
    uint64_t reserved_bytes_ = 0ULL;
    uint64_t retiring_bytes_ = 0ULL;

    uint64_t hits_total_ = 0ULL;
    uint64_t misses_total_ = 0ULL;
    uint64_t evictions_total_ = 0ULL;
    uint64_t corrupt_drops_total_ = 0ULL;
    uint64_t enospc_total_ = 0ULL;

    uint64_t lru_clock_ = 0ULL;
    uint64_t next_file_gen_ = 1ULL;
    uint64_t next_batch_handle_ = 1ULL;
    uint64_t next_retire_id_ = 1ULL;

    // Dedicated async unlink executor (NEVER acquires spool_mu_ during ::unlink()).
    mutable std::mutex unlink_mu_;
    mutable std::condition_variable unlink_cv_;
    std::deque<UnlinkJob> unlink_queue_;
    std::vector<std::thread> unlink_workers_;
    size_t unlink_active_workers_ = 0u;
    bool unlink_stop_ = false;
    uint64_t unlink_lifecycle_gen_ = 0ULL;

    // P0-3: Persistent generation-isolated bounded read I/O pool (max kMaxPendingIoJobs = 8)
    // + fixed-array 2x2.5MiB zero-reallocation IoBufferPool (kMaxLiveBuffers = 8, kMaxCached = 2).
    enum class AsyncIoRc : uint8_t {
        kOk        = 0u,
        kCancelled = 1u,
        kTimeout   = 2u,
        kExhausted = 3u,
        kCorrupt   = 4u,
        kIoError   = 5u,
    };

    static constexpr size_t kIoBlockBufCapacity =
        static_cast<size_t>(kSpoolBlockRows) * static_cast<size_t>(ds41::vision_tx::kVisionRowBytesBf16);

    static bool safe_call_cancel(const std::function<bool()>& should_cancel) noexcept {
        if (!should_cancel) return false;
        try {
            return should_cancel();
        } catch (...) {
            return true;
        }
    }

    static bool safe_call_cancel_fn(CancelCheckFn should_cancel, void* cancel_ctx) noexcept {
        if (!should_cancel) return false;
        return should_cancel(cancel_ctx);
    }

    static uint32_t parse_io_threads_env() noexcept {
        const char* env = std::getenv("DS41_IMG_SPOOL_IO_THREADS");
        if (!env || env[0] < '0' || env[0] > '9') return kDefaultIoThreads;
        char* end = nullptr;
        errno = 0;
        const unsigned long v = std::strtoul(env, &end, 10);
        if (errno != 0 || !end || end == env || *end != '\0') return kDefaultIoThreads;
        if (v < kMinIoThreads) return kMinIoThreads;
        if (v > kMaxIoThreads) return kMaxIoThreads;
        return static_cast<uint32_t>(v);
    }

    struct ScopedFd {
        int fd = -1;
        explicit ScopedFd(int f = -1) noexcept : fd(f) {}
        int release() noexcept {
            const int r = fd;
            fd = -1;
            return r;
        }
        ~ScopedFd() noexcept {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
        }
        ScopedFd(const ScopedFd&) = delete;
        ScopedFd& operator=(const ScopedFd&) = delete;
    };

    struct IoHooks {
        std::atomic<uint32_t> read_delay_ms{0u};
        std::atomic<uint32_t> header_delay_ms{0u};
        std::atomic<bool> io_exhausted{false};
        std::atomic<int> header_pread_errno{0};
        std::atomic<int> payload_pread_errno{0};
        std::atomic<uint32_t> shutdown_drain_wait_ms{200u};
        std::atomic<uint32_t> pool_stall_threshold_ms{kDefaultPoolStallThresholdMs};
        std::atomic<int> worker_spawn_fail_at{-1};
        std::atomic<bool> enqueue_alloc_fail{false};
        std::atomic<uint64_t> worker_threads_created{0ULL};
        std::atomic<uint64_t> jobs_executed{0ULL};

        std::mutex barrier_mu;
        std::condition_variable barrier_cv;
        std::atomic<uint32_t> read_barrier_limit{0u};
        std::atomic<uint32_t> read_barrier_skip{0u};
        std::atomic<uint32_t> read_barrier_entered{0u};
        std::atomic<bool> read_barrier_release{true};
        std::atomic<uint32_t> unlink_barrier_limit{0u};
        std::atomic<uint32_t> unlink_barrier_entered{0u};
        std::atomic<bool> unlink_barrier_release{true};
        std::atomic<uint32_t> post_header_target{0u};
        std::atomic<uint32_t> post_header_arrived{0u};
        std::atomic<uint32_t> active_post_done_hooks{0u};
        std::mutex pre_verify_hook_mu;
        std::function<void(uint32_t)> pre_verify_hook;
        std::function<void(uint32_t)> post_verify_hook;
        std::function<void()> post_done_hook;
        std::function<void()> pre_enqueue_unlink_hook;
        std::function<void()> commit_fsync_hook;
    };

    struct IoBufferPool : std::enable_shared_from_this<IoBufferPool> {
        static constexpr size_t kMaxCached = 2u;
        std::mutex mu;
        std::condition_variable live_cv;
        std::array<std::unique_ptr<uint8_t[]>, kMaxCached> free_bufs_{};
        size_t free_count_ = 0u;
        bool closed = false;
        std::atomic<uint32_t> live_count{0u};
        std::atomic<uint32_t> peak_live_count{0u};
        std::atomic<uint64_t> alloc_count{0ULL};

        std::shared_ptr<uint8_t[]> make_lease_locked(
            std::unique_lock<std::mutex>& lk,
            size_t nbytes) {
            const uint32_t new_live = live_count.load(std::memory_order_relaxed) + 1u;
            live_count.store(new_live, std::memory_order_release);
            uint32_t pk = peak_live_count.load(std::memory_order_acquire);
            while (new_live > pk &&
                   !peak_live_count.compare_exchange_weak(
                       pk, new_live, std::memory_order_acq_rel, std::memory_order_acquire)) {
            }
            live_cv.notify_all();

            const bool cacheable = (nbytes <= kIoBlockBufCapacity);
            std::unique_ptr<uint8_t[]> raw;
            if (cacheable && free_count_ > 0u) {
                raw = std::move(free_bufs_[--free_count_]);
            }
            lk.unlock();

            bool slot_held = true;
            try {
                if (!raw) {
                    const size_t alloc_bytes = cacheable ? kIoBlockBufCapacity : nbytes;
                    raw = std::unique_ptr<uint8_t[]>(new uint8_t[alloc_bytes]);
                    alloc_count.fetch_add(1ULL, std::memory_order_relaxed);
                }
                std::weak_ptr<IoBufferPool> wp = weak_from_this();
                uint8_t* ptr = raw.release();
                slot_held = false;
                return std::shared_ptr<uint8_t[]>(
                    ptr,
                    [wp, cacheable](uint8_t* p) noexcept {
                        std::unique_ptr<uint8_t[]> to_delete;
                        if (auto sp = wp.lock()) {
                            {
                                std::lock_guard<std::mutex> dlk(sp->mu);
                                if (p) {
                                    if (cacheable && !sp->closed && sp->free_count_ < kMaxCached) {
                                        sp->free_bufs_[sp->free_count_++].reset(p);
                                    } else {
                                        to_delete.reset(p);
                                    }
                                }
                                sp->live_count.fetch_sub(1u, std::memory_order_acq_rel);
                            }
                            sp->live_cv.notify_all();
                            return;
                        }
                        delete[] p;
                    });
            } catch (...) {
                if (slot_held) {
                    {
                        std::lock_guard<std::mutex> dlk(mu);
                        live_count.fetch_sub(1u, std::memory_order_acq_rel);
                    }
                    live_cv.notify_all();
                }
                throw;
            }
        }

        std::shared_ptr<uint8_t[]> try_acquire(size_t nbytes) {
            std::unique_lock<std::mutex> lk(mu);
            if (live_count.load(std::memory_order_relaxed) >= kMaxLiveBuffers) {
                return nullptr;
            }
            return make_lease_locked(lk, nbytes);
        }

        std::shared_ptr<uint8_t[]> acquire_wait(
            size_t nbytes,
            bool has_deadline,
            std::chrono::steady_clock::time_point deadline_tp,
            CancelCheckFn should_cancel,
            void* cancel_ctx,
            bool& out_cancelled,
            bool& out_timed_out,
            const std::atomic<bool>* pool_stop = nullptr,
            bool (*is_stalled_fn)(const void*) noexcept = nullptr,
            const void* stall_ctx = nullptr) {
            out_cancelled = false;
            out_timed_out = false;
            std::unique_lock<std::mutex> lk(mu);
            while (live_count.load(std::memory_order_relaxed) >= kMaxLiveBuffers) {
                if (pool_stop && pool_stop->load(std::memory_order_acquire)) {
                    out_cancelled = true;
                    return nullptr;
                }
                if (should_cancel) {
                    lk.unlock();
                    const bool c = safe_call_cancel_fn(should_cancel, cancel_ctx);
                    lk.lock();
                    if (c || (pool_stop && pool_stop->load(std::memory_order_acquire))) {
                        out_cancelled = true;
                        return nullptr;
                    }
                    if (live_count.load(std::memory_order_relaxed) < kMaxLiveBuffers) break;
                }
                if (is_stalled_fn && is_stalled_fn(stall_ctx)) {
                    out_timed_out = true;
                    return nullptr;
                }
                const auto now = std::chrono::steady_clock::now();
                if (has_deadline && now >= deadline_tp) {
                    out_timed_out = true;
                    return nullptr;
                }
                const auto slice = now + std::chrono::milliseconds(10);
                const auto wake = (has_deadline && deadline_tp < slice) ? deadline_tp : slice;
                (void)live_cv.wait_until(lk, wake, [&]() {
                    return live_count.load(std::memory_order_relaxed) < kMaxLiveBuffers ||
                           (pool_stop && pool_stop->load(std::memory_order_acquire));
                });
            }
            return make_lease_locked(lk, nbytes);
        }

        void clear() noexcept {
            std::array<std::unique_ptr<uint8_t[]>, kMaxCached> trash{};
            {
                std::lock_guard<std::mutex> lk(mu);
                closed = true;
                for (size_t i = 0u; i < free_count_; ++i) {
                    trash[i] = std::move(free_bufs_[i]);
                }
                free_count_ = 0u;
            }
        }
    };

    struct AsyncOpenHeaderJob {
        std::string path;
        uint32_t inject_delay_ms = 0u;
        int inject_hdr_pread_errno = 0;
        std::shared_ptr<std::atomic<uint32_t>> slot_counter;
        std::atomic<bool> abandoned{false};
        std::shared_ptr<ScopedFd> out_fd;
        detail::ParsedVspHeader hdr{};
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        bool ok = false;
        bool cancelled = false;
        bool resource_exhausted = false;
        bool io_error = false;
        int err_no = 0;
    };

    struct AsyncPreadJob {
        std::shared_ptr<ScopedFd> fd_ref;
        off_t offset = 0;
        size_t nbytes = 0u;
        uint32_t inject_delay_ms = 0u;
        int inject_payload_pread_errno = 0;
        std::shared_ptr<std::atomic<uint32_t>> slot_counter;
        std::atomic<bool> abandoned{false};
        std::shared_ptr<uint8_t[]> buf;
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        bool cancelled = false;
        detail::ReadRc read_rc = detail::ReadRc::kTruncated;
        int err_no = 0;
        uint64_t io_ns = 0ULL;
    };

    struct IoWorkItem {
        std::shared_ptr<AsyncOpenHeaderJob> open_job;
        std::shared_ptr<AsyncPreadJob> pread_job;
    };

    struct IoPoolState {
        std::shared_ptr<IoHooks> hooks;
        std::shared_ptr<std::atomic<uint32_t>> outstanding_jobs;
        std::shared_ptr<IoBufferPool> buf_pool;
        std::atomic<uint32_t> peak_outstanding_jobs{0u};
        uint32_t num_workers = kDefaultIoThreads;
        std::mutex mu;
        std::condition_variable cv;
        std::condition_variable idle_cv;
        std::deque<IoWorkItem> queue;
        std::array<IoWorkItem, kMaxPendingIoJobs> active_jobs_{};
        std::array<std::thread, kMaxIoThreads> workers{};
        std::array<std::atomic<bool>, kMaxIoThreads> worker_exited{};
        bool started = false;
        std::atomic<bool> stop{false};
        std::mutex exit_mu;
        std::condition_variable exit_cv;
        std::atomic<uint32_t> active_workers{0u};

        // HIGH-1: Pool-wide stall detection (tracks workers blocked in kernel pread/open + progress).
        std::array<bool, kMaxIoThreads> worker_in_syscall{};
        std::array<int64_t, kMaxIoThreads> worker_syscall_start_ns{};
        uint32_t syscall_workers = 0u;
        int64_t last_progress_ns = 0;
        int64_t all_entered_ns = 0;
        std::atomic<uint64_t> stall_seq{0ULL};
        std::atomic<int64_t> stall_since_ns{0};
    };

    static int64_t steady_now_ns() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static uint32_t effective_stall_worker_cap(const std::shared_ptr<IoPoolState>& pool) noexcept {
        return std::min(pool->num_workers, kMaxPendingIoJobs);
    }

    static void update_stall_atomics_locked(const std::shared_ptr<IoPoolState>& pool) noexcept {
        const uint32_t stall_cap = effective_stall_worker_cap(pool);
        if (stall_cap > 0u && pool->syscall_workers >= stall_cap) {
            int64_t oldest_ns = std::numeric_limits<int64_t>::max();
            for (uint32_t i = 0u; i < pool->num_workers; ++i) {
                if (pool->worker_in_syscall[i] && pool->worker_syscall_start_ns[i] > 0 &&
                    pool->worker_syscall_start_ns[i] < oldest_ns) {
                    oldest_ns = pool->worker_syscall_start_ns[i];
                }
            }
            if (oldest_ns == std::numeric_limits<int64_t>::max()) {
                oldest_ns = steady_now_ns();
            }
            const int64_t anchor_ns = std::max({oldest_ns, pool->last_progress_ns, pool->all_entered_ns});
            pool->stall_since_ns.store(anchor_ns, std::memory_order_release);
            const uint64_t cur_seq = pool->stall_seq.load(std::memory_order_relaxed);
            if ((cur_seq & 1ULL) == 0ULL) {
                pool->stall_seq.store(cur_seq + 1ULL, std::memory_order_release);
            }
        } else {
            const uint64_t cur_seq = pool->stall_seq.load(std::memory_order_relaxed);
            if ((cur_seq & 1ULL) != 0ULL) {
                pool->stall_seq.store(cur_seq + 1ULL, std::memory_order_release);
            }
            pool->stall_since_ns.store(0, std::memory_order_release);
        }
    }

    struct WorkerSyscallGuard {
        std::shared_ptr<IoPoolState> pool;
        size_t worker_idx = kMaxIoThreads;
        bool active = false;

        WorkerSyscallGuard(const std::shared_ptr<IoPoolState>& p, size_t widx) noexcept
            : pool(p), worker_idx(widx) {
            if (!pool || worker_idx >= pool->num_workers) return;
            std::lock_guard<std::mutex> ilk(pool->mu);
            const int64_t now_ns = steady_now_ns();
            const uint32_t stall_cap = effective_stall_worker_cap(pool);
            if (!pool->worker_in_syscall[worker_idx]) {
                pool->worker_in_syscall[worker_idx] = true;
                pool->worker_syscall_start_ns[worker_idx] = now_ns;
                ++pool->syscall_workers;
                if (stall_cap > 0u && pool->syscall_workers >= stall_cap && pool->all_entered_ns == 0) {
                    pool->all_entered_ns = now_ns;
                }
                update_stall_atomics_locked(pool);
            }
            active = true;
        }

        ~WorkerSyscallGuard() noexcept {
            if (!active || !pool || worker_idx >= pool->num_workers) return;
            std::lock_guard<std::mutex> ilk(pool->mu);
            const int64_t now_ns = steady_now_ns();
            const uint32_t stall_cap = effective_stall_worker_cap(pool);
            if (pool->worker_in_syscall[worker_idx]) {
                pool->worker_in_syscall[worker_idx] = false;
                pool->worker_syscall_start_ns[worker_idx] = 0;
                if (pool->syscall_workers > 0u) --pool->syscall_workers;
            }
            if (pool->syscall_workers < stall_cap) {
                pool->all_entered_ns = 0;
            }
            pool->last_progress_ns = now_ns;
            update_stall_atomics_locked(pool);
        }

        WorkerSyscallGuard(const WorkerSyscallGuard&) = delete;
        WorkerSyscallGuard& operator=(const WorkerSyscallGuard&) = delete;
    };

    static bool is_pool_stalled_raw(const IoPoolState* pool) noexcept {
        if (!pool || pool->stop.load(std::memory_order_acquire)) return false;
        const uint64_t s0 = pool->stall_seq.load(std::memory_order_acquire);
        if ((s0 & 1ULL) == 0ULL) return false;
        const int64_t since_ns = pool->stall_since_ns.load(std::memory_order_acquire);
        if (since_ns <= 0) return false;
        const uint32_t thresh_ms = pool->hooks
            ? pool->hooks->pool_stall_threshold_ms.load(std::memory_order_acquire)
            : kDefaultPoolStallThresholdMs;
        if (thresh_ms == 0u) return false;
        const int64_t now_ns = steady_now_ns();
        if (pool->stall_seq.load(std::memory_order_acquire) != s0) return false;
        const int64_t thresh_ns = static_cast<int64_t>(thresh_ms) * 1000000LL;
        return (now_ns - since_ns) >= thresh_ns;
    }

    static bool is_pool_stalled(const std::shared_ptr<IoPoolState>& pool) noexcept {
        return is_pool_stalled_raw(pool.get());
    }

    enum class EnqueueRc : uint8_t {
        kOk          = 0u,
        kStopped     = 1u,
        kAllocFailed = 2u,
    };

    bool try_acquire_io_slot(const std::shared_ptr<IoPoolState>& pool) const noexcept {
        if (io_hooks_ && io_hooks_->io_exhausted.load(std::memory_order_acquire)) return false;
        if (!pool || !pool->outstanding_jobs) return false;
        auto& counter = *pool->outstanding_jobs;
        uint32_t cur = counter.load(std::memory_order_acquire);
        while (cur < kMaxPendingIoJobs) {
            if (counter.compare_exchange_weak(
                    cur, cur + 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
                const uint32_t new_cnt = cur + 1u;
                uint32_t pk = pool->peak_outstanding_jobs.load(std::memory_order_acquire);
                while (new_cnt > pk &&
                       !pool->peak_outstanding_jobs.compare_exchange_weak(
                           pk, new_cnt, std::memory_order_acq_rel, std::memory_order_acquire)) {
                }
                return true;
            }
        }
        return false;
    }

    std::shared_ptr<IoPoolState> start_io_pool() noexcept {
        std::shared_ptr<IoPoolState> pool;
        try {
            pool = std::make_shared<IoPoolState>();
            pool->outstanding_jobs = std::make_shared<std::atomic<uint32_t>>(0u);
            pool->buf_pool = std::make_shared<IoBufferPool>();
            pool->hooks = io_hooks_;
            pool->num_workers = parse_io_threads_env();
            pool->last_progress_ns = steady_now_ns();
        } catch (...) {
            return nullptr;
        }
        bool spawn_failed = false;
        {
            std::lock_guard<std::mutex> ilk(pool->mu);
            try {
                for (uint32_t i = 0u; i < pool->num_workers; ++i) {
                    if (io_hooks_ &&
                        io_hooks_->worker_spawn_fail_at.load(std::memory_order_acquire) == static_cast<int>(i)) {
                        throw std::runtime_error("injected worker spawn failure");
                    }
                    pool->worker_exited[i].store(false, std::memory_order_relaxed);
                    pool->active_workers.fetch_add(1u, std::memory_order_relaxed);
                    try {
                        pool->workers[i] = std::thread([pool, idx = static_cast<size_t>(i)]() noexcept {
                            io_worker_loop(pool, idx);
                        });
                    } catch (...) {
                        pool->active_workers.fetch_sub(1u, std::memory_order_relaxed);
                        throw;
                    }
                    if (io_hooks_) io_hooks_->worker_threads_created.fetch_add(1ULL, std::memory_order_relaxed);
                }
                pool->started = true;
            } catch (...) {
                spawn_failed = true;
                pool->stop.store(true, std::memory_order_release);
            }
        }
        if (spawn_failed) {
            pool->cv.notify_all();
            std::array<std::thread, kMaxIoThreads> to_join{};
            {
                std::lock_guard<std::mutex> ilk(pool->mu);
                for (uint32_t i = 0u; i < pool->num_workers; ++i) {
                    to_join[i] = std::move(pool->workers[i]);
                }
            }
            for (uint32_t i = 0u; i < pool->num_workers; ++i) {
                if (to_join[i].joinable()) {
                    try { to_join[i].join(); } catch (...) {}
                }
            }
            if (pool->buf_pool) pool->buf_pool->clear();
            return nullptr;
        }
        return pool;
    }

    static void stop_io_pool(std::shared_ptr<IoPoolState> pool) noexcept {
        if (!pool) return;
        std::array<std::thread, kMaxIoThreads> workers{};
        std::array<IoWorkItem, kMaxPendingIoJobs> active_to_cancel{};
        const uint32_t nworkers = pool->num_workers;
        {
            std::lock_guard<std::mutex> ilk(pool->mu);
            pool->stop.store(true, std::memory_order_release);
            pool->started = false;
            for (uint32_t i = 0u; i < nworkers; ++i) {
                workers[i] = std::move(pool->workers[i]);
            }
            for (size_t i = 0u; i < kMaxPendingIoJobs; ++i) {
                active_to_cancel[i] = std::move(pool->active_jobs_[i]);
            }
        }
        pool->cv.notify_all();
        pool->idle_cv.notify_all();
        if (pool->buf_pool) pool->buf_pool->live_cv.notify_all();

        // HIGH-02: Cancel and wake all active in-flight waiters immediately when the pool stops,
        // even when a caller has no deadline (io_timeout_ms == 0).
        for (auto& active : active_to_cancel) {
            if (active.open_job) {
                active.open_job->abandoned.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> jlk(active.open_job->mu);
                    active.open_job->cancelled = true;
                }
                active.open_job->cv.notify_all();
            }
            if (active.pread_job) {
                active.pread_job->abandoned.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> jlk(active.pread_job->mu);
                    active.pread_job->cancelled = true;
                }
                active.pread_job->cv.notify_all();
            }
        }

        // Drain queued items in-place with zero heap allocations.
        for (;;) {
            IoWorkItem item{};
            {
                std::lock_guard<std::mutex> ilk(pool->mu);
                if (pool->queue.empty()) break;
                item = std::move(pool->queue.front());
                pool->queue.pop_front();
            }
            if (item.open_job) {
                execute_open_header_job(pool, item.open_job, /*stopping=*/true);
            } else if (item.pread_job) {
                execute_pread_job(pool, item.pread_job, /*stopping=*/true);
            }
        }

        const uint32_t wait_ms = pool->hooks
            ? pool->hooks->shutdown_drain_wait_ms.load(std::memory_order_acquire)
            : 200u;
        {
            std::unique_lock<std::mutex> elk(pool->exit_mu);
            (void)pool->exit_cv.wait_for(
                elk, std::chrono::milliseconds(wait_ms),
                [&]() { return pool->active_workers.load(std::memory_order_acquire) == 0u; });
        }

        // Join exited workers; detach slow blocked syscall workers (UAF-free: capture shared_ptr<IoPoolState>).
        for (uint32_t i = 0u; i < nworkers; ++i) {
            auto& t = workers[i];
            if (!t.joinable()) continue;
            if (pool->worker_exited[i].load(std::memory_order_acquire)) {
                try { t.join(); } catch (...) {}
            } else {
                t.detach();
            }
        }
        if (pool->buf_pool) pool->buf_pool->clear();
    }

    static EnqueueRc enqueue_io_item(const std::shared_ptr<IoPoolState>& pool, IoWorkItem item) noexcept {
        if (!pool) return EnqueueRc::kStopped;
        try {
            std::lock_guard<std::mutex> ilk(pool->mu);
            if (pool->stop.load(std::memory_order_acquire) || !pool->started) return EnqueueRc::kStopped;
            if (pool->hooks && pool->hooks->enqueue_alloc_fail.load(std::memory_order_acquire)) {
                throw std::bad_alloc();
            }
            IoWorkItem reg_item = item;
            pool->queue.push_back(std::move(item));
            for (auto& slot : pool->active_jobs_) {
                if (!slot.open_job && !slot.pread_job) {
                    slot = std::move(reg_item);
                    break;
                }
            }
            pool->cv.notify_one();
            pool->idle_cv.notify_all();
            return EnqueueRc::kOk;
        } catch (...) {
            return EnqueueRc::kAllocFailed;
        }
    }

    static void release_io_slot(
        const std::shared_ptr<IoPoolState>& pool,
        std::shared_ptr<std::atomic<uint32_t>>& slot_counter) noexcept {
        if (!slot_counter) return;
        const uint32_t prev = slot_counter->fetch_sub(1u, std::memory_order_acq_rel);
        slot_counter.reset();
        if (prev == 1u && pool) {
            std::lock_guard<std::mutex> ilk(pool->mu);
            pool->idle_cv.notify_all();
        }
    }

    template <typename JobT, typename PublishFn>
    static void complete_pool_job(
        const std::shared_ptr<IoPoolState>& pool,
        const std::shared_ptr<JobT>& job,
        PublishFn&& publish_fn) noexcept {
        if (!pool) {
            {
                std::lock_guard<std::mutex> lk(job->mu);
                publish_fn();
                job->done = true;
            }
            job->cv.notify_all();
            release_io_slot(pool, job->slot_counter);
            return;
        }
        IoWorkItem removed_reg{};
        std::shared_ptr<std::atomic<uint32_t>> sc;
        bool became_idle = false;
        {
            // MEDIUM-02 / R7 LOW-01: Hold pool->mu -> job->mu (matching stop_io_pool order)
            // to atomically unregister, return the I/O slot, and publish job->done = true
            // BEFORE waking any caller!
            std::lock_guard<std::mutex> ilk(pool->mu);
            for (auto& slot : pool->active_jobs_) {
                if constexpr (std::is_same_v<JobT, AsyncOpenHeaderJob>) {
                    if (slot.open_job.get() == job.get()) {
                        removed_reg = std::move(slot);
                        break;
                    }
                } else {
                    if (slot.pread_job.get() == job.get()) {
                        removed_reg = std::move(slot);
                        break;
                    }
                }
            }
            sc = std::move(job->slot_counter);
            if (sc) {
                became_idle = (sc->fetch_sub(1u, std::memory_order_acq_rel) == 1u);
            }
            {
                std::lock_guard<std::mutex> lk(job->mu);
                publish_fn();
                job->done = true;
            }
        }
        job->cv.notify_all();
        if (became_idle) pool->idle_cv.notify_all();
        (void)removed_reg;
    }

    static void execute_open_header_job(
        const std::shared_ptr<IoPoolState>& pool,
        const std::shared_ptr<AsyncOpenHeaderJob>& job,
        bool stopping,
        size_t worker_idx = kMaxIoThreads) noexcept {
        std::shared_ptr<ScopedFd> fd_ref;
        bool ok = false;
        bool cancelled = false;
        bool exhausted = false;
        bool io_err = false;
        int saved_err = 0;
        detail::ParsedVspHeader parsed{};

        if (stopping || job->abandoned.load(std::memory_order_acquire)) {
            cancelled = true;
            saved_err = ECANCELED;
        } else {
            WorkerSyscallGuard syscall_guard(pool, worker_idx);
            if (pool && pool->hooks) pool->hooks->jobs_executed.fetch_add(1ULL, std::memory_order_relaxed);
            if (job->inject_delay_ms > 0u) {
                std::this_thread::sleep_for(std::chrono::milliseconds(job->inject_delay_ms));
            }
            if (job->abandoned.load(std::memory_order_acquire)) {
                cancelled = true;
                saved_err = ECANCELED;
            } else {
                const int raw_fd = ::open(job->path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
                if (raw_fd < 0) {
                    saved_err = errno;
                    if (saved_err == ECANCELED) cancelled = true;
                    else if (detail::is_non_corrupt_errno(saved_err)) {
                        if (saved_err == EIO || saved_err == ETIMEDOUT) io_err = true;
                        else exhausted = true;
                    }
                } else {
                    try {
                        fd_ref = std::make_shared<ScopedFd>(raw_fd);
                    } catch (...) {
                        ::close(raw_fd);
                        exhausted = true;
                        saved_err = ENOMEM;
                    }
                }
                if (fd_ref) {
                    struct stat st{};
                    if (::fstat(fd_ref->fd, &st) != 0) {
                        saved_err = errno;
                        if (saved_err == ECANCELED) cancelled = true;
                        else if (detail::is_non_corrupt_errno(saved_err)) {
                            if (saved_err == EIO || saved_err == ETIMEDOUT) io_err = true;
                            else exhausted = true;
                        }
                        fd_ref.reset();
                    } else if (!S_ISREG(st.st_mode)) {
                        fd_ref.reset();
                    } else {
                        const detail::HeaderVerifyRc hrc = detail::read_and_verify_vsp_header_rc(
                            fd_ref->fd, static_cast<uint64_t>(st.st_size), parsed, &saved_err,
                            job->inject_hdr_pread_errno);
                        if (hrc == detail::HeaderVerifyRc::kOk) {
                            ok = true;
                        } else {
                            if (hrc == detail::HeaderVerifyRc::kSyscallErr) {
                                if (saved_err == ECANCELED) cancelled = true;
                                else if (saved_err == EIO || saved_err == ETIMEDOUT) io_err = true;
                                else exhausted = true;
                            }
                            fd_ref.reset();
                        }
                    }
                }
            }
        }

        complete_pool_job(pool, job, [&]() noexcept {
            job->out_fd = std::move(fd_ref);
            job->hdr = parsed;
            job->ok = ok;
            job->cancelled = job->cancelled || cancelled;
            job->resource_exhausted = exhausted;
            job->io_error = io_err;
            job->err_no = saved_err;
        });
    }

    static void execute_pread_job(
        const std::shared_ptr<IoPoolState>& pool,
        const std::shared_ptr<AsyncPreadJob>& job,
        bool stopping,
        size_t worker_idx = kMaxIoThreads) noexcept {
        detail::ReadRc rrc = detail::ReadRc::kSyscallErr;
        int rerr = 0;
        bool cancelled = false;
        uint64_t io_ns = 0ULL;

        if (stopping || job->abandoned.load(std::memory_order_acquire)) {
            cancelled = true;
            rerr = ECANCELED;
        } else {
            WorkerSyscallGuard syscall_guard(pool, worker_idx);
            if (pool && pool->hooks) pool->hooks->jobs_executed.fetch_add(1ULL, std::memory_order_relaxed);
            if (job->inject_delay_ms > 0u) {
                std::this_thread::sleep_for(std::chrono::milliseconds(job->inject_delay_ms));
            }
            if (job->abandoned.load(std::memory_order_acquire)) {
                cancelled = true;
                rerr = ECANCELED;
            } else {
                if (pool && pool->hooks) {
                    const uint32_t lim = pool->hooks->read_barrier_limit.load(std::memory_order_acquire);
                    if (lim > 0u) {
                        bool should_trap = true;
                        uint32_t skip = pool->hooks->read_barrier_skip.load(std::memory_order_acquire);
                        while (skip > 0u) {
                            if (pool->hooks->read_barrier_skip.compare_exchange_weak(
                                    skip, skip - 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
                                should_trap = false;
                                break;
                            }
                        }
                        if (should_trap) {
                            const uint32_t ticket =
                                pool->hooks->read_barrier_entered.fetch_add(1u, std::memory_order_acq_rel);
                            if (ticket < lim) {
                                std::unique_lock<std::mutex> blk(pool->hooks->barrier_mu);
                                pool->hooks->barrier_cv.notify_all();
                                pool->hooks->barrier_cv.wait(blk, [&]() {
                                    return pool->hooks->read_barrier_release.load(std::memory_order_acquire);
                                });
                            }
                        }
                    }
                }
                const auto io_t0 = std::chrono::steady_clock::now();
                rrc = (job->inject_payload_pread_errno != 0)
                    ? (rerr = job->inject_payload_pread_errno, detail::ReadRc::kSyscallErr)
                    : detail::pread_all_fd_rc(job->fd_ref->fd, job->buf.get(), job->nbytes, job->offset, &rerr);
                if (rrc == detail::ReadRc::kOk) {
                    detail::fadvise_dontneed(job->fd_ref->fd, job->offset, static_cast<off_t>(job->nbytes));
                }
                const auto io_dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - io_t0).count();
                if (io_dt > 0) io_ns = static_cast<uint64_t>(io_dt);
            }
        }

        std::function<void()> captured_post_done_hook;
        bool tracked_post_done = false;
        if (pool && pool->hooks) {
            try {
                std::lock_guard<std::mutex> hlk(pool->hooks->pre_verify_hook_mu);
                captured_post_done_hook = pool->hooks->post_done_hook;
            } catch (...) {
            }
            if (captured_post_done_hook) {
                pool->hooks->active_post_done_hooks.fetch_add(1u, std::memory_order_acq_rel);
                tracked_post_done = true;
            }
        }
        complete_pool_job(pool, job, [&]() noexcept {
            job->cancelled = job->cancelled || cancelled;
            job->read_rc = rrc;
            job->err_no = rerr;
            job->io_ns = io_ns;
        });
        if (tracked_post_done) {
            try {
                captured_post_done_hook();
            } catch (...) {
            }
            if (pool->hooks->active_post_done_hooks.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> ilk(pool->mu);
                pool->idle_cv.notify_all();
            }
        }
    }

    static void io_worker_loop(const std::shared_ptr<IoPoolState>& pool, size_t worker_idx) noexcept {
        for (;;) {
            IoWorkItem item{};
            bool stopping = false;
            {
                std::unique_lock<std::mutex> ilk(pool->mu);
                pool->cv.wait(ilk, [&]() {
                    return pool->stop.load(std::memory_order_acquire) || !pool->queue.empty();
                });
                if (pool->queue.empty()) {
                    if (pool->stop.load(std::memory_order_acquire)) break;
                    continue;
                }
                item = std::move(pool->queue.front());
                pool->queue.pop_front();
                stopping = pool->stop.load(std::memory_order_acquire);
            }
            if (item.open_job) {
                execute_open_header_job(pool, item.open_job, stopping, worker_idx);
            } else if (item.pread_job) {
                execute_pread_job(pool, item.pread_job, stopping, worker_idx);
            }
        }
        pool->worker_exited[worker_idx].store(true, std::memory_order_release);
        if (pool->active_workers.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            std::lock_guard<std::mutex> elk(pool->exit_mu);
            pool->exit_cv.notify_all();
        }
    }

    template <typename JobT>
    static bool await_io_job_locked(
        std::unique_lock<std::mutex>& lk,
        const std::shared_ptr<IoPoolState>& pool,
        const std::shared_ptr<JobT>& job,
        bool has_deadline,
        std::chrono::steady_clock::time_point deadline_tp,
        CancelCheckFn should_cancel,
        void* cancel_ctx,
        bool& out_cancelled,
        bool& out_timed_out) noexcept {
        out_cancelled = false;
        out_timed_out = false;
        const auto is_pool_stopped = [&]() noexcept -> bool {
            return !pool || pool->stop.load(std::memory_order_acquire);
        };
        for (;;) {
            if (job->cancelled || is_pool_stopped()) {
                job->abandoned.store(true, std::memory_order_release);
                out_cancelled = true;
                return false;
            }
            if (should_cancel) {
                lk.unlock();
                const bool cancelled = safe_call_cancel_fn(should_cancel, cancel_ctx);
                lk.lock();
                // MEDIUM-05 / HIGH-02: Evaluate cancel / pool stop BEFORE job->done so a concurrent
                // completion never swallows an active cancellation or shutdown wakeup.
                if (cancelled || job->cancelled || is_pool_stopped()) {
                    job->abandoned.store(true, std::memory_order_release);
                    out_cancelled = true;
                    return false;
                }
            }
            if (job->done) {
                return true;
            }
            if (is_pool_stalled(pool)) {
                job->abandoned.store(true, std::memory_order_release);
                out_timed_out = true;
                return false;
            }
            const auto now = std::chrono::steady_clock::now();
            if (has_deadline && now >= deadline_tp) {
                job->abandoned.store(true, std::memory_order_release);
                out_timed_out = true;
                return false;
            }
            const auto slice = now + std::chrono::milliseconds(20);
            const auto wake = (has_deadline && deadline_tp < slice) ? deadline_tp : slice;
            (void)job->cv.wait_until(lk, wake, [&]() {
                return job->done || job->cancelled || is_pool_stopped();
            });
        }
    }

    AsyncIoRc run_pool_open_and_header(
        const std::shared_ptr<IoPoolState>& pool,
        const std::string& path,
        uint32_t inject_delay_ms,
        bool has_deadline,
        std::chrono::steady_clock::time_point deadline_tp,
        CancelCheckFn should_cancel,
        void* cancel_ctx,
        std::shared_ptr<ScopedFd>& out_fd,
        detail::ParsedVspHeader* out_hdr
    ) noexcept {
        out_fd.reset();
        if (!pool || pool->stop.load(std::memory_order_acquire)) return AsyncIoRc::kCancelled;
        if (is_pool_stalled(pool)) return AsyncIoRc::kTimeout;
        if (!try_acquire_io_slot(pool)) {
            return pool->stop.load(std::memory_order_acquire) ? AsyncIoRc::kCancelled : AsyncIoRc::kExhausted;
        }
        auto slot_counter = pool->outstanding_jobs;
        std::shared_ptr<AsyncOpenHeaderJob> job;
        try {
            job = std::make_shared<AsyncOpenHeaderJob>();
            job->path = path;
            job->inject_delay_ms = inject_delay_ms;
            job->inject_hdr_pread_errno = io_hooks_
                ? io_hooks_->header_pread_errno.load(std::memory_order_acquire)
                : 0;
            job->slot_counter = slot_counter;
        } catch (...) {
            release_io_slot(pool, slot_counter);
            return AsyncIoRc::kExhausted;
        }
        IoWorkItem item{};
        item.open_job = job;
        const EnqueueRc erc = enqueue_io_item(pool, std::move(item));
        if (erc != EnqueueRc::kOk) {
            release_io_slot(pool, slot_counter);
            return (erc == EnqueueRc::kStopped) ? AsyncIoRc::kCancelled : AsyncIoRc::kExhausted;
        }
        std::unique_lock<std::mutex> lk(job->mu);
        bool wait_cancelled = false;
        bool wait_timed_out = false;
        if (!await_io_job_locked(lk, pool, job, has_deadline, deadline_tp, should_cancel, cancel_ctx, wait_cancelled, wait_timed_out)) {
            return wait_cancelled ? AsyncIoRc::kCancelled : AsyncIoRc::kTimeout;
        }
        if (job->ok) {
            out_fd = std::move(job->out_fd);
            if (out_hdr) *out_hdr = job->hdr;
            return AsyncIoRc::kOk;
        }
        if (job->cancelled) return AsyncIoRc::kCancelled;
        if (job->resource_exhausted) return AsyncIoRc::kExhausted;
        if (job->io_error) return AsyncIoRc::kIoError;
        return AsyncIoRc::kCorrupt;
    }

    AsyncIoRc submit_bounded_io_job(
        const std::shared_ptr<IoPoolState>& pool,
        const std::shared_ptr<ScopedFd>& fd_ref,
        off_t offset,
        size_t nbytes,
        uint32_t inject_delay_ms,
        bool allow_wait_buf,
        bool has_deadline,
        std::chrono::steady_clock::time_point deadline_tp,
        CancelCheckFn should_cancel,
        void* cancel_ctx,
        std::shared_ptr<AsyncPreadJob>& out_job
    ) noexcept {
        out_job.reset();
        if (!pool || pool->stop.load(std::memory_order_acquire)) return AsyncIoRc::kCancelled;
        if (!fd_ref || fd_ref->fd < 0 || !pool->buf_pool) return AsyncIoRc::kExhausted;
        if (is_pool_stalled(pool)) return AsyncIoRc::kTimeout;
        if (!try_acquire_io_slot(pool)) {
            return pool->stop.load(std::memory_order_acquire) ? AsyncIoRc::kCancelled : AsyncIoRc::kExhausted;
        }
        auto slot_counter = pool->outstanding_jobs;
        std::shared_ptr<AsyncPreadJob> job;
        try {
            job = std::make_shared<AsyncPreadJob>();
            job->fd_ref = fd_ref;
            job->offset = offset;
            job->nbytes = nbytes;
            job->inject_delay_ms = inject_delay_ms;
            job->inject_payload_pread_errno = io_hooks_
                ? io_hooks_->payload_pread_errno.load(std::memory_order_acquire)
                : 0;
            job->slot_counter = slot_counter;
            if (allow_wait_buf) {
                bool buf_cancelled = false;
                bool buf_timed_out = false;
                job->buf = pool->buf_pool->acquire_wait(
                    nbytes, has_deadline, deadline_tp, should_cancel, cancel_ctx,
                    buf_cancelled, buf_timed_out, &pool->stop,
                    +[](const void* p) noexcept -> bool {
                        return is_pool_stalled_raw(static_cast<const IoPoolState*>(p));
                    },
                    pool.get());
                if (!job->buf) {
                    release_io_slot(pool, slot_counter);
                    if (buf_cancelled) return AsyncIoRc::kCancelled;
                    if (buf_timed_out) return AsyncIoRc::kTimeout;
                    return AsyncIoRc::kExhausted;
                }
            } else {
                job->buf = pool->buf_pool->try_acquire(nbytes);
                if (!job->buf) {
                    release_io_slot(pool, slot_counter);
                    return AsyncIoRc::kExhausted;
                }
            }
        } catch (...) {
            release_io_slot(pool, slot_counter);
            return AsyncIoRc::kExhausted;
        }
        IoWorkItem item{};
        item.pread_job = job;
        const EnqueueRc erc = enqueue_io_item(pool, std::move(item));
        if (erc != EnqueueRc::kOk) {
            release_io_slot(pool, slot_counter);
            return (erc == EnqueueRc::kStopped) ? AsyncIoRc::kCancelled : AsyncIoRc::kExhausted;
        }
        out_job = std::move(job);
        return AsyncIoRc::kOk;
    }

    AsyncIoRc await_pool_pread_job(
        const std::shared_ptr<IoPoolState>& pool,
        const std::shared_ptr<AsyncPreadJob>& job,
        bool has_deadline,
        std::chrono::steady_clock::time_point deadline_tp,
        CancelCheckFn should_cancel,
        void* cancel_ctx
    ) const noexcept {
        std::unique_lock<std::mutex> lk(job->mu);
        bool wait_cancelled = false;
        bool wait_timed_out = false;
        if (!await_io_job_locked(lk, pool, job, has_deadline, deadline_tp, should_cancel, cancel_ctx, wait_cancelled, wait_timed_out)) {
            return wait_cancelled ? AsyncIoRc::kCancelled : AsyncIoRc::kTimeout;
        }
        if (job->cancelled) return AsyncIoRc::kCancelled;
        if (job->read_rc == detail::ReadRc::kOk) return AsyncIoRc::kOk;
        if (job->read_rc == detail::ReadRc::kSyscallErr) {
            if (job->err_no == ECANCELED) return AsyncIoRc::kCancelled;
            return (job->err_no == EIO || job->err_no == ETIMEDOUT)
                ? AsyncIoRc::kIoError
                : AsyncIoRc::kExhausted;
        }
        return AsyncIoRc::kCorrupt;
    }

    void record_commit_perf(uint64_t keys, uint64_t bytes, uint64_t sha_ns, uint64_t io_ns) noexcept {
        commit_calls_total_.fetch_add(1ULL, std::memory_order_relaxed);
        commit_keys_total_.fetch_add(keys, std::memory_order_relaxed);
        commit_bytes_total_.fetch_add(bytes, std::memory_order_relaxed);
        commit_sha_ns_total_.fetch_add(sha_ns, std::memory_order_relaxed);
        commit_io_ns_total_.fetch_add(io_ns, std::memory_order_relaxed);
        last_commit_sha_ns_.store(sha_ns, std::memory_order_relaxed);
        last_commit_io_ns_.store(io_ns, std::memory_order_relaxed);
    }

    void record_read_perf(uint64_t bytes, uint64_t blocks, uint64_t sha_ns, uint64_t io_ns) noexcept {
        read_calls_total_.fetch_add(1ULL, std::memory_order_relaxed);
        read_bytes_total_.fetch_add(bytes, std::memory_order_relaxed);
        blocks_verified_total_.fetch_add(blocks, std::memory_order_relaxed);
        read_sha_ns_total_.fetch_add(sha_ns, std::memory_order_relaxed);
        read_io_ns_total_.fetch_add(io_ns, std::memory_order_relaxed);
        last_read_sha_ns_.store(sha_ns, std::memory_order_relaxed);
        last_read_io_ns_.store(io_ns, std::memory_order_relaxed);
    }

    std::shared_ptr<IoPoolState> io_pool_;
    std::shared_ptr<IoHooks> io_hooks_ = std::make_shared<IoHooks>();
    uint32_t last_peak_outstanding_io_jobs_ = 0u;
    uint32_t last_peak_live_io_buffers_ = 0u;
    uint64_t last_io_buffer_allocations_ = 0ULL;
    std::atomic<uint64_t> dir_fsyncs_total_{0ULL};
    std::atomic<uint64_t> commit_calls_total_{0ULL};
    std::atomic<uint64_t> commit_keys_total_{0ULL};
    std::atomic<uint64_t> commit_bytes_total_{0ULL};
    std::atomic<uint64_t> commit_sha_ns_total_{0ULL};
    std::atomic<uint64_t> commit_io_ns_total_{0ULL};
    std::atomic<uint64_t> last_commit_sha_ns_{0ULL};
    std::atomic<uint64_t> last_commit_io_ns_{0ULL};
    std::atomic<uint64_t> dir_fsync_count_total_{0ULL};
    std::atomic<uint64_t> dir_fsync_ns_total_{0ULL};
    std::atomic<uint64_t> last_dir_fsync_ns_{0ULL};
    std::atomic<uint64_t> read_calls_total_{0ULL};
    std::atomic<uint64_t> read_bytes_total_{0ULL};
    std::atomic<uint64_t> blocks_verified_total_{0ULL};
    std::atomic<uint64_t> read_sha_ns_total_{0ULL};
    std::atomic<uint64_t> read_io_ns_total_{0ULL};
    std::atomic<uint64_t> last_read_sha_ns_{0ULL};
    std::atomic<uint64_t> last_read_io_ns_{0ULL};
    std::atomic<int> test_inject_write_errno_{0};
    std::atomic<uint32_t> test_inject_unlink_delay_ms_{0u};
    std::atomic<int> test_inject_header_pread_errno_{0};
    std::atomic<int> test_inject_startup_open_errno_{0};
};

} // namespace ds41::img_spool
