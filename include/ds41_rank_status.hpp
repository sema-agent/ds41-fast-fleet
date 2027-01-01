#pragma once
// What rank 0 can say about the four ranks without the inference commands: their free memory, their faults, and that
// they are the ones that started together (include/ds41_prod_abi.h). Taken over from the production line
// (ds41_cluster_mem_credit.hpp, ds41_cluster_mem_transport.hpp, ds41_startup_nonce.hpp), with one change: there the
// step thread asked the ranks itself, once a second, and waited up to 150 ms for one that does not answer. Here a
// thread of rank 0 asks and the step thread only reads.
//
// Messages, all on a UDP socket per worker next to the TCP control connection, none in the command stream:
//   once at startup, over TCP: Hello (72 bytes) from every worker, Welcome (48 bytes) back;
//   once a second, over UDP:   Ask (72 bytes) to every worker, Answer (88 bytes) back: 480 bytes a second for four
//                              ranks, 648 with the IP and UDP headers. A round ends after 150 ms at the latest;
//   ds41_engine_verify_cluster_release: one more round, with the time limit of the caller.
// A worker answers from a thread of its own, without the engine mutex: also while it computes.
#include "ds41_config.h"
#include "ds41_fast.h"
#include "ds41_kv_vmm.hpp"
#include "ds41_spec_memory.hpp" // SHA-256

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace ds41::rank_status {

inline constexpr int      kRanks          = 4;
inline constexpr uint64_t kMiB            = 1ULL << 20;
inline constexpr uint64_t kNsPerMs        = 1000000ULL;
inline constexpr uint64_t kPeriodNs       = 1000ULL * kNsPerMs; // between two rounds
inline constexpr uint64_t kRoundLimitNs   = 150ULL * kNsPerMs;  // of one round
inline constexpr uint64_t kHoldMaxNs      = 8500ULL * kNsPerMs; // a rank that is silent keeps its last sample this long
inline constexpr uint32_t kFaultTransport = 1u;                 // the production line's code for "the engine has given up"

inline uint64_t clock_ns(clockid_t id) noexcept {
    timespec t{};
    if (::clock_gettime(id, &t) != 0 || t.tv_sec < 0 || t.tv_nsec < 0) return 0;
    return uint64_t(t.tv_sec) * 1000000000ULL + uint64_t(t.tv_nsec);
}

// One line without the stdio lock, and without a wait for a reader of the log that is gone. Then the end.
__attribute__((format(printf, 2, 3))) inline void leave_with(void (*leave)(int), const char* fmt, ...) noexcept {
    char line[256] = {};
    va_list ap;
    va_start(ap, fmt); (void)std::vsnprintf(line, sizeof(line), fmt, ap); va_end(ap);
    pollfd p{2, POLLOUT, 0};
    if (::poll(&p, 1, 0) > 0 && (p.revents & POLLOUT) && ::write(2, line, std::strlen(line)) < 0) {}
    leave(1);
}
// Ends the process `limit_ms` after `due` was first true, whatever the other threads wait for: a fault, a teardown.
struct ExitTimer {
    std::atomic<bool> stop_{false};
    std::thread t_;
    ~ExitTimer() { stop(); }
    void stop() noexcept { stop_ = true; if (t_.joinable()) t_.join(); }
    bool start(uint32_t rank, const char* what, uint64_t limit_ms, std::function<bool()> due, void (*leave)(int) = ::_exit) noexcept {
        try { t_ = std::thread([=]() noexcept {
            for (uint64_t since = 0u; !stop_; std::this_thread::sleep_for(std::chrono::milliseconds(100))) {
                if (!since && due()) since = clock_ns(CLOCK_MONOTONIC);
                if (since && clock_ns(CLOCK_MONOTONIC) - since >= limit_ms * kNsPerMs)
                    return leave_with(leave, "[ds41_engine] rank=%u FATAL: %s, still here after %llu ms: exit 1\n", rank, what, (unsigned long long)limit_ms);
            }
        }); } catch (...) { return false; }
        return true;
    }
};
// Counts from the first word of a rank: one that still loads is not silent. heard 0: nothing yet, or an orderly end.
inline bool silent(uint64_t heard, uint64_t now, uint64_t limit) noexcept { return limit && heard && now > heard && now - heard >= limit; }

struct Deadline {
    uint64_t start;
    uint64_t limit_ns;
    uint64_t remaining() const noexcept {
        const uint64_t now = clock_ns(CLOCK_MONOTONIC);
        if (!start || now < start || now - start >= limit_ns) return 0;
        return limit_ns - (now - start);
    }
    bool operator()() const noexcept { return remaining() != 0; }
};

// ---------------------------------------------------------------------------------------------------------------------
// Who started together

using Nonce  = std::array<uint8_t, 16>;
using Digest = std::array<uint8_t, 32>;

inline Nonce random_nonce() noexcept {
    Nonce n{};
    size_t off = 0;
    const int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    while (fd >= 0 && off < n.size()) {
        const ssize_t got = ::read(fd, n.data() + off, n.size() - off);
        if (got > 0) off += size_t(got);
        else if (got == 0 || errno != EINTR) break;
    }
    if (fd >= 0) ::close(fd);
    if (off < n.size()) {
        const uint64_t a = clock_ns(CLOCK_MONOTONIC) ^ (uint64_t(::getpid()) << 40), b = clock_ns(CLOCK_REALTIME);
        std::memcpy(n.data(), &a, 8);
        std::memcpy(n.data() + 8, &b, 8);
    }
    return n;
}

// Same bytes as front/src/admin_sock.rs: the tag with its NUL, the number of ranks (little endian), the nonces by rank.
inline Digest nonce_digest(const Nonce* nonces, uint32_t world) noexcept {
    static constexpr char kTag[] = "ds41-startup-nonce-v1";
    static_assert(sizeof(kTag) == 22u, "the tag counts with its NUL");
    spec_mem::detail::Sha256 h;
    h.update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag));
    const uint8_t le[4] = {uint8_t(world), uint8_t(world >> 8), uint8_t(world >> 16), uint8_t(world >> 24)};
    h.update(le, sizeof(le));
    for (uint32_t r = 0; r < world; ++r) h.update(nonces[r].data(), nonces[r].size());
    return h.finalize();
}

// DS41_DEPLOY_TX_ID, DS41_DEPLOY_GENERATION: both or none. DS41_DEPLOY_RELEASE_SHA: free text, only compared.
struct Deploy {
    std::string tx_id;
    uint64_t generation = 0;
    std::string release;

    static bool valid_tx_id(const char* s) noexcept {
        const size_t len = std::strlen(s);
        return len <= 127u && std::all_of(s, s + len, [](char c) {
            return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
                   c == ':' || c == '-';
        });
    }
    static bool parse_generation(const char* s, uint64_t& out) noexcept {
        uint64_t v = 0;
        for (const char* p = s; *p; ++p) {
            if (*p < '0' || *p > '9') return false;
            const uint64_t d = uint64_t(*p - '0');
            if (v > (UINT64_MAX - d) / 10u) return false;
            v = v * 10u + d;
        }
        out = v;
        return *s != '\0';
    }
    // Null means unset. nullptr: valid; else what is wrong.
    static const char* parse(const char* tx, const char* gen, const char* rel, Deploy& out) {
        out = {};
        const bool has_tx = tx && *tx, has_gen = gen && *gen;
        if (has_tx && !valid_tx_id(tx)) return "DS41_DEPLOY_TX_ID must be at most 127 characters of A-Z a-z 0-9 . _ : -";
        if (has_gen && !parse_generation(gen, out.generation)) return "DS41_DEPLOY_GENERATION must be an unsigned number";
        if (has_tx != (has_gen && out.generation > 0u) || (has_gen && !has_tx))
            return "DS41_DEPLOY_TX_ID and DS41_DEPLOY_GENERATION (above 0) belong together: set both or none";
        if (has_tx) out.tx_id = tx;
        if (rel) out.release = rel;
        return nullptr;
    }
    Digest digest() const noexcept {
        spec_mem::detail::Sha256 h;
        const std::string all = tx_id + '\n' + std::to_string(generation) + '\n' + release;
        h.update(reinterpret_cast<const uint8_t*>(all.data()), all.size());
        return h.finalize();
    }
};

struct Hello {
    uint32_t magic;
    uint32_t rank;
    uint32_t udp_port; // 0: no socket, rank 0 then never has a sample of this rank
    uint32_t deploy_ok;
    uint64_t reserved;
    uint8_t  nonce[16];
    uint8_t  deploy[32];
};
struct Welcome {
    uint32_t magic;
    uint32_t verdict;
    uint32_t udp_port;
    uint32_t reserved;
    uint8_t  digest[32];
};
static_assert(sizeof(Hello) == 72 && sizeof(Welcome) == 48, "startup messages");
inline constexpr uint32_t kHelloMagic = 0x314E4B52u; // "RKN1", changes with the messages below too

struct Ask {
    uint64_t magic;
    uint64_t round;
    uint32_t rank;
    uint32_t world;
    uint64_t reserved;
    uint64_t generation;
    uint8_t  digest[32];
};
struct Answer {
    uint64_t magic;
    uint64_t round;
    uint32_t rank;
    uint32_t same_start;  // generation and digest are those of the question
    uint32_t fault;
    uint32_t reserved;
    uint64_t avail_bytes; // 0: could not be read
    uint64_t floor_bytes;
    uint64_t generation;
    uint8_t  digest[32];
};
static_assert(sizeof(Ask) == 72 && sizeof(Answer) == 88, "memory messages");
inline constexpr uint64_t kAskMagic = 0x3141534B4E415244ULL, kAnswerMagic = 0x31534E414B415244ULL, kByeMagic = 0x314559424B415244ULL;

// A connected datagram socket on the private interface of a TCP control connection: the kernel drops what other
// addresses and ports send.
class Peer {
public:
    Peer() = default;
    Peer(const Peer&) = delete;
    Peer& operator=(const Peer&) = delete;
    ~Peer() { reset(); }
    void reset() noexcept {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }
    int fd() const noexcept { return fd_; }

    uint16_t open(int control) noexcept {
        reset();
        sockaddr_in local{};
        socklen_t len = sizeof(local);
        if (::getsockname(control, reinterpret_cast<sockaddr*>(&local), &len) || local.sin_family != AF_INET) return 0;
        local.sin_port = 0;
        fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (fd_ < 0 || ::fcntl(fd_, F_SETFD, FD_CLOEXEC) < 0 || ::fcntl(fd_, F_SETFL, O_NONBLOCK) < 0 ||
            ::bind(fd_, reinterpret_cast<sockaddr*>(&local), sizeof(local)) ||
            ::getsockname(fd_, reinterpret_cast<sockaddr*>(&local), &len)) {
            reset();
            return 0;
        }
        return ntohs(local.sin_port);
    }
    void connect_to(int control, uint32_t port) noexcept {
        sockaddr_in remote{};
        socklen_t len = sizeof(remote);
        if (fd_ < 0 || port == 0u || port > 65535u ||
            ::getpeername(control, reinterpret_cast<sockaddr*>(&remote), &len) || remote.sin_family != AF_INET) {
            reset();
            return;
        }
        remote.sin_port = htons(uint16_t(port));
        if (::connect(fd_, reinterpret_cast<sockaddr*>(&remote), sizeof(remote))) reset();
    }
    template <class T>
    bool send(const T& data) const noexcept {
        return ::send(fd_, &data, sizeof(data), MSG_DONTWAIT) == ssize_t(sizeof(data));
    }
    enum class Receive { Match, Discard, Empty, Gone };
    template <class T>
    Receive receive(T& data) const noexcept {
        unsigned char buf[sizeof(T) + 1]; // one spare byte shows a longer datagram
        const auto n = ::recv(fd_, buf, sizeof(buf), MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) return Receive::Empty;
            return errno == EINTR || errno == EMSGSIZE ? Receive::Discard : Receive::Gone; // refused: nobody has the port
        }
        if (n != ssize_t(sizeof(T))) return Receive::Discard;
        std::memcpy(&data, buf, sizeof(data));
        return Receive::Match;
    }

private:
    int fd_ = -1;
};

// ---------------------------------------------------------------------------------------------------------------------
// Memory

constexpr int64_t floor_mib(int64_t bytes) noexcept {
    constexpr int64_t unit = int64_t(kMiB);
    return bytes / unit - (bytes % unit < 0);
}

inline uint64_t add_sat(uint64_t a, uint64_t b) noexcept { return b > UINT64_MAX - a ? UINT64_MAX : a + b; }

struct Sample {
    uint64_t avail_mib = 0;
    int64_t credit_mib = 0;
    constexpr bool valid() const noexcept {
        constexpr int64_t max_mib = INT64_MAX / int64_t(kMiB);
        return avail_mib && avail_mib <= uint64_t(max_mib) &&
               credit_mib <= int64_t(avail_mib) - int64_t(kMinAllowedFreeRamMiB) && credit_mib >= int64_t(avail_mib) - (max_mib + 1);
    }
};

// Both subtractions in bytes. What cannot be represented is no sample.
constexpr Sample credit(uint64_t available, uint64_t floor, uint64_t committed) noexcept {
    if (available < kMiB || available > uint64_t(INT64_MAX) || floor > uint64_t(INT64_MAX) ||
        committed > uint64_t(INT64_MAX) - floor) return {};
    return {available / kMiB, floor_mib(int64_t(available) - int64_t(floor) - int64_t(committed))};
}

// What the admitted requests may still allocate. Rank 0 works it out for all: the ranks map the same KV slabs and
// hold the same requests.
struct Demand {
    uint64_t rank0 = 0;
    uint64_t worker = 0;
    uint64_t of(int r) const noexcept { return r == 0 ? rank0 : worker; }
    // MemAvailable is up to a round old. A request may have taken memory since then, which is no demand any more and not
    // in that figure either, so the larger demand of the two times counts: too much for a second, never too little.
    static Demand larger(const Demand& a, const Demand& b) noexcept {
        return {std::max(a.rank0, b.rank0), std::max(a.worker, b.worker)};
    }
};

// Bytes that growing the KV pool to `growth_pages` more free pages would map.
inline uint64_t kv_bytes(const kv_vmm::ElasticKvVmm& vmm, int growth_pages, std::vector<int32_t>& scratch) noexcept {
    if (!vmm.initialized() || growth_pages < 0) return UINT64_MAX;
    const uint64_t unmapped = vmm.reserved_va_bytes() - vmm.physical_mapped_bytes();
    if (growth_pages <= vmm.free_pages() || !unmapped) return 0;
    if (growth_pages > vmm.total_pages() || scratch.capacity() < size_t(vmm.num_slabs())) return unmapped;
    vmm.select_slabs_to_map(growth_pages, 0, scratch);
    return std::min<uint64_t>(unmapped, vmm.estimate_map_additional_bytes(scratch));
}

// One round of questions. ranks[r] only counts with DS41_RANK_MEM_OK.
struct Round {
    uint64_t mono_ns = 0; // rank 0's clocks, read before the first question went out
    uint64_t unix_ms = 0;
    std::array<uint32_t, kRanks> status{};
    std::array<uint64_t, kRanks> avail_bytes{};
    std::array<uint64_t, kRanks> floor_bytes{};
    Demand demand{}; // at that time
};

// The answers handed to the front end, with its rules for a rank that is silent.
struct Published {
    uint64_t sample_gen = 0;
    std::array<Sample, kRanks> last{};
    std::array<uint64_t, kRanks> mono_ns{};
    std::array<uint64_t, kRanks> unix_ms{};

    void fill(uint64_t engine_gen, const Round& round, bool faulted, bool busy, const Demand& now_demand, uint64_t now_ns,
              ds41_cluster_mem_v2_t* out) noexcept {
        *out = {};
        out->engine_gen = engine_gen;
        out->sample_gen = ++sample_gen;
        const Demand demand = Demand::larger(round.demand, now_demand);
        const bool round_stale =
            (round.mono_ns == 0u || now_ns < round.mono_ns || now_ns - round.mono_ns > kHoldMaxNs);
        for (int r = 0; r < kRanks; ++r) {
            const size_t i = size_t(r);
            uint32_t st = faulted ? uint32_t(DS41_RANK_MEM_FAULTED) : round.status[i];
            if (st == DS41_RANK_MEM_OK && round_stale) {
                st = DS41_RANK_MEM_TIMEOUT; // cached OK round expired while monitor could not refresh
            }
            if (st == DS41_RANK_MEM_OK && busy) {
                st = DS41_RANK_MEM_BUSY; // what the requests need is not known now
            } else if (st == DS41_RANK_MEM_OK) {
                const Sample s = credit(round.avail_bytes[i], round.floor_bytes[i], demand.of(r));
                if (s.valid()) {
                    last[i] = s;
                    mono_ns[i] = round.mono_ns;
                    unix_ms[i] = round.unix_ms;
                } else {
                    st = DS41_RANK_MEM_MISSING;
                }
            }
            out->rank_status[i] = st;
            const bool silent = st == DS41_RANK_MEM_BUSY || st == DS41_RANK_MEM_TIMEOUT;
            if (st != DS41_RANK_MEM_OK && !silent) mono_ns[i] = 0; // later silence must not bring it back
            if (!mono_ns[i] || now_ns < mono_ns[i] || (silent && now_ns - mono_ns[i] > kHoldMaxNs)) continue;
            out->avail_mib[i] = last[i].avail_mib;
            out->credit_mib[i] = last[i].credit_mib;
            out->sampled_mono_ns[i] = mono_ns[i];
            out->sampled_unix_ms[i] = unix_ms[i];
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------

class Monitor {
public:
    enum class Start { Ok, DeployDiffers, Failed };

    Monitor() = default;
    Monitor(const Monitor&) = delete;
    Monitor& operator=(const Monitor&) = delete;
    ~Monitor() { stop(); }

    const Nonce& nonce() const noexcept { return nonce_; }
    const Digest& digest() const noexcept { return digest_; }
    const Deploy& deploy() const noexcept { return deploy_; }
    uint64_t engine_gen() const noexcept { return deploy_.generation ? deploy_.generation : 1u; }
    bool running() const noexcept { return thread_.joinable(); }

    // Startup, every rank at the same point, while the control connection carries nothing else. ctrl(r): its descriptor.
    // send(r, data, bytes) and recv(r, data, bytes) are bounded in time and say in the log why they fail.
    template <class Ctrl, class Send, class Recv>
    Start exchange(uint32_t rank, uint32_t world, const char* deploy_error, const Deploy& deploy, Ctrl ctrl, Send send, Recv recv) {
        rank_ = rank;
        world_ = world;
        deploy_ = deploy;
        nonce_ = random_nonce();
        digest_ = {};
        if (world <= 1u || world > uint32_t(kRanks)) {
            digest_ = nonce_digest(&nonce_, 1u);
            return deploy_error ? Start::DeployDiffers : Start::Ok;
        }
        const Digest mine = deploy.digest();
        if (rank != 0u) {
            Hello h{};
            h.magic = kHelloMagic;
            h.rank = rank;
            h.udp_port = peer_[0].open(ctrl(0));
            h.deploy_ok = deploy_error ? 0u : 1u;
            std::memcpy(h.nonce, nonce_.data(), sizeof(h.nonce));
            std::memcpy(h.deploy, mine.data(), sizeof(h.deploy));
            Welcome w{};
            if (!send(0, &h, sizeof(h)) || !recv(0, &w, sizeof(w)) || w.magic != kHelloMagic) return Start::Failed;
            if (w.verdict != kSame) return Start::DeployDiffers;
            std::memcpy(digest_.data(), w.digest, sizeof(w.digest));
            peer_[0].connect_to(ctrl(0), w.udp_port);
            // Of no round, so rank 0 drops it. A stateful firewall on this host now lets rank 0's questions in.
            if (peer_[0].fd() >= 0) (void)peer_[0].send(Answer{});
            return Start::Ok;
        }
        std::array<Nonce, kRanks> nonces{};
        nonces[0] = nonce_;
        std::array<uint32_t, kRanks> port{};
        bool same = !deploy_error;
        for (uint32_t r = 1; r < world; ++r) {
            Hello h{};
            if (!recv(int(r), &h, sizeof(h))) return Start::Failed;
            if (h.magic != kHelloMagic || h.rank != r) {
                std::fprintf(stderr, "[ds41_engine] rank=0 rank status: rank %u runs another build\n", r);
                return Start::Failed;
            }
            if (h.deploy_ok != 1u || std::memcmp(h.deploy, mine.data(), sizeof(h.deploy)) != 0) {
                std::fprintf(stderr, "[ds41_engine] rank=0 DS41_DEPLOY_TX_ID, _GENERATION or _RELEASE_SHA of rank %u %s\n", r,
                             h.deploy_ok != 1u ? "are not valid (see its log)" : "are not those of rank 0");
                same = false;
            }
            std::memcpy(nonces[r].data(), h.nonce, sizeof(h.nonce));
            port[r] = h.udp_port;
        }
        digest_ = nonce_digest(nonces.data(), world);
        bool sent = true;
        for (uint32_t r = 1; r < world; ++r) {
            Welcome w{};
            w.magic = kHelloMagic;
            w.verdict = same ? kSame : kDiffer;
            std::memcpy(w.digest, digest_.data(), sizeof(w.digest));
            if (same) {
                w.udp_port = peer_[r].open(ctrl(int(r)));
                peer_[r].connect_to(ctrl(int(r)), port[r]);
                if (peer_[r].fd() < 0) w.udp_port = 0u;
            }
            sent = send(int(r), &w, sizeof(w)) && sent;
        }
        return !sent ? Start::Failed : same ? Start::Ok : Start::DeployDiffers;
    }

    // `fault`: not 0 once this rank has given up. `avail`: MemAvailable in bytes, 0 if unknown. Both are called by the
    // thread of the monitor and must not take the engine mutex. False: no thread, no memory reports.
    bool start(uint64_t floor_bytes, std::function<uint32_t()> fault, std::function<uint64_t()> avail,
               uint64_t period_ns = kPeriodNs) noexcept {
        if (thread_.joinable() || world_ <= 1u || world_ > uint32_t(kRanks) || ::pipe(stop_pipe_) != 0) return false;
        try {
            floor_bytes_ = floor_bytes;
            period_ns_ = period_ns;
            fault_ = std::move(fault);
            avail_ = std::move(avail);
            for (int fd : stop_pipe_) (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);
            thread_ = std::thread([this]() noexcept { rank_ == 0u ? ask_loop() : answer_loop(); });
            return true;
        } catch (...) {
            close_pipe();
            return false;
        }
    }

    // Before start(): the process ends when another rank has not been heard for so long (rank 0), or rank 0 (the others).
    void leave_when_silent(uint64_t ms, void (*leave)(int) = ::_exit) noexcept { silence_ns_ = ms * kNsPerMs; leave_ = leave; }

    void stop() noexcept {
        if (thread_.joinable()) {
            const char c = 0;
            while (::write(stop_pipe_[1], &c, 1) < 0 && errno == EINTR) {}
            try { thread_.join(); } catch (...) {}
            close_pipe();
        }
        std::lock_guard<std::timed_mutex> lk(io_mu_);
        Ask bye{}; // an orderly end is no silence. Twice: the first send may only report an old error
        bye.magic = kByeMagic; bye.world = world_;
        for (bye.rank = 1; rank_ == 0u && bye.rank < world_; ++bye.rank)
            for (int twice = 0; twice < 2; ++twice) (void)peer_[bye.rank].send(bye);
        for (auto& p : peer_) p.reset();
    }

    // The next rounds are weighed with this demand.
    void set_demand(const Demand& d) noexcept {
        std::lock_guard<std::mutex> lk(round_mu_);
        demand_ = d;
    }
    // Monotonic timestamp of the latest completed monitor round (lockless read for VMM growth attribution).
    uint64_t latest_mono_ns() const noexcept { return latest_round_mono_ns_.load(std::memory_order_acquire); }

    // The last finished round. Only before the first one there is something to wait for, and only `first_wait` long.
    Round latest(std::chrono::milliseconds first_wait) {
        std::unique_lock<std::mutex> lk(round_mu_);
        if (round_.mono_ns == 0u) round_cv_.wait_for(lk, first_wait, [&] { return round_.mono_ns != 0u; });
        return round_;
    }

    // Rank 0, any thread: every other rank answers in time, has no fault and was started with this one.
    bool verify(uint32_t timeout_ms) {
        const uint64_t now = clock_ns(CLOCK_MONOTONIC);
        Round r{};
        if (!ask_all(Deadline{now, uint64_t(timeout_ms ? timeout_ms : 1000u) * kNsPerMs}, r)) return false;
        for (uint32_t i = 1; i < world_; ++i) if (r.status[i] != DS41_RANK_MEM_OK) return false;
        return true;
    }

private:
    static constexpr uint32_t kSame = 1u, kDiffer = 2u;

    void close_pipe() noexcept {
        for (int& fd : stop_pipe_) {
            if (fd >= 0) ::close(fd);
            fd = -1;
        }
    }
    static int poll_ms(uint64_t ns) noexcept { return int(std::min<uint64_t>(ns / kNsPerMs + 1u, 60000u)); }

    // One question to every worker, then their answers until the deadline. False: another caller held the sockets that long.
    bool ask_all(Deadline deadline, Round& out) {
        std::unique_lock<std::timed_mutex> lk(io_mu_, std::defer_lock);
        if (!lk.try_lock_for(std::chrono::nanoseconds(deadline.remaining()))) return false;
        Ask q{};
        q.magic = kAskMagic;
        q.round = ++last_round_;
        q.world = world_;
        q.generation = deploy_.generation;
        std::memcpy(q.digest, digest_.data(), sizeof(q.digest));
        pollfd fds[kRanks]{};
        int pending = 0;
        for (uint32_t r = 1; r < world_; ++r) {
            fds[r].fd = -1;
            fds[r].events = POLLIN;
            q.rank = r;
            if (peer_[r].fd() < 0) { out.status[r] = DS41_RANK_MEM_DEAD; continue; }
            // The first send after a worker went away reports that and sends nothing: once more tells whether it is back.
            if (!peer_[r].send(q) && !peer_[r].send(q)) {
                out.status[r] = errno == EAGAIN || errno == EWOULDBLOCK ? DS41_RANK_MEM_TIMEOUT : DS41_RANK_MEM_DEAD;
                continue;
            }
            out.status[r] = DS41_RANK_MEM_TIMEOUT;
            fds[r].fd = peer_[r].fd();
            ++pending;
        }
        while (pending > 0) {
            const uint64_t left = deadline.remaining();
            if (!left) break;
            const int n = ::poll(fds + 1, nfds_t(world_ - 1u), poll_ms(left));
            if (n < 0 && errno != EINTR) break;
            for (uint32_t r = 1; n > 0 && r < world_; ++r) {
                if (fds[r].fd < 0 || !fds[r].revents) continue;
                Answer a{};
                const auto got = peer_[r].receive(a);
                if (got == Peer::Receive::Discard || got == Peer::Receive::Empty) continue;
                if (got == Peer::Receive::Match) {
                    if (a.magic != kAnswerMagic || a.rank != r) continue;
                    const bool same = a.same_start == 1u && a.generation == q.generation &&
                                      std::memcmp(a.digest, q.digest, sizeof(q.digest)) == 0;
                    if (same) heard_[r] = clock_ns(CLOCK_MONOTONIC); // a late answer too: slow is not gone
                    if (a.round != q.round) continue; // of an earlier round
                    out.status[r] = a.fault ? DS41_RANK_MEM_FAULTED : same ? DS41_RANK_MEM_OK : DS41_RANK_MEM_MISSING;
                    out.avail_bytes[r] = a.avail_bytes;
                    out.floor_bytes[r] = a.floor_bytes;
                } else {
                    out.status[r] = DS41_RANK_MEM_DEAD;
                }
                fds[r].fd = -1;
                --pending;
            }
        }
        return true;
    }

    bool gone_silent() noexcept {
        const uint64_t now = clock_ns(CLOCK_MONOTONIC);
        for (uint32_t r = 0; r < world_; ++r) {
            const uint64_t heard = heard_[r];
            if (!silent(heard, now, silence_ns_)) continue;
            leave_with(leave_, "[ds41_engine] rank=%u FATAL: rank %u silent for %llu ms: exit 1\n", rank_, r, (unsigned long long)((now - heard) / kNsPerMs));
            return true;
        }
        return false;
    }

    void ask_loop() noexcept {
        for (;;) {
            Round r{};
            r.mono_ns = clock_ns(CLOCK_MONOTONIC);
            r.unix_ms = clock_ns(CLOCK_REALTIME) / kNsPerMs;
            {
                std::lock_guard<std::mutex> lk(round_mu_);
                r.demand = demand_;
            }
            r.avail_bytes[0] = avail_();
            r.floor_bytes[0] = floor_bytes_;
            r.status[0] = fault_() ? DS41_RANK_MEM_FAULTED : DS41_RANK_MEM_OK;
            if (r.mono_ns && r.unix_ms && ask_all(Deadline{r.mono_ns, kRoundLimitNs}, r)) {
                {
                    std::lock_guard<std::mutex> lk(round_mu_);
                    round_ = r;
                }
                latest_round_mono_ns_.store(r.mono_ns, std::memory_order_release);
                round_cv_.notify_all();
            }
            if (gone_silent()) return;
            pollfd p{stop_pipe_[0], POLLIN, 0};
            const uint64_t spent = clock_ns(CLOCK_MONOTONIC) - r.mono_ns;
            if (::poll(&p, 1, poll_ms(spent < period_ns_ ? period_ns_ - spent : kNsPerMs)) > 0) return;
        }
    }

    void answer_loop() noexcept {
        for (;;) {
            pollfd p[2] = {{stop_pipe_[0], POLLIN, 0}, {peer_[0].fd(), POLLIN, 0}};
            const int n = ::poll(p, 2, silence_ns_ ? poll_ms(std::min(silence_ns_ / 4u, 1000u * kNsPerMs)) : -1);
            if (n < 0 && errno != EINTR) return;
            if (n == 0 && gone_silent()) return; // never while questions wait: this process itself may have been frozen
            if (n <= 0) continue;
            if (p[0].revents) return;
            Ask q{};
            const auto got = peer_[0].receive(q);
            if (got == Peer::Receive::Gone) { // rank 0 has closed its socket: this worker is about to stop too
                pollfd s{stop_pipe_[0], POLLIN, 0};
                if (::poll(&s, 1, 100) > 0) return;
                continue;
            }
            if (got != Peer::Receive::Match || (q.magic != kAskMagic && q.magic != kByeMagic) || q.rank != rank_ || q.world != world_) continue;
            heard_[0] = q.magic == kByeMagic ? 0u : clock_ns(CLOCK_MONOTONIC);
            if (q.magic == kByeMagic) continue;
            Answer a{};
            a.magic = kAnswerMagic;
            a.round = q.round;
            a.rank = rank_;
            a.same_start = q.generation == deploy_.generation && std::memcmp(q.digest, digest_.data(), digest_.size()) == 0;
            a.fault = fault_();
            a.avail_bytes = avail_();
            a.floor_bytes = floor_bytes_;
            a.generation = deploy_.generation;
            std::memcpy(a.digest, digest_.data(), sizeof(a.digest));
            (void)peer_[0].send(a);
        }
    }

    uint32_t rank_ = 0u, world_ = 0u;
    Deploy deploy_{};
    Nonce nonce_{};
    Digest digest_{};
    std::array<Peer, kRanks> peer_{}; // rank 0: [r] to worker r; a worker: [0] to rank 0
    std::timed_mutex io_mu_;
    uint64_t last_round_ = 0;         // guarded by io_mu_

    uint64_t floor_bytes_ = 0, period_ns_ = kPeriodNs;
    std::function<uint32_t()> fault_;
    std::function<uint64_t()> avail_;

    std::mutex round_mu_;
    std::condition_variable round_cv_;
    Round round_{};
    std::atomic<uint64_t> latest_round_mono_ns_{0};
    Demand demand_{};

    std::array<std::atomic<uint64_t>, kRanks> heard_{}; // when. Rank 0: [r], the others: [0]
    uint64_t silence_ns_ = 0u;
    void (*leave_)(int) = ::_exit;

    int stop_pipe_[2] = {-1, -1};
    std::thread thread_;
};

// The part of ds41_engine_t (src/engine/10d_rank_status.cuh).
struct EngineSide {
    Monitor monitor;
    bool reports_memory = false; // four ranks and the thread runs. Fixed at create

    std::mutex published_mu;
    Published published;

    // Under the engine mutex.
    std::vector<int32_t> kv_scratch;
    uint64_t kv_mapped_bytes = 0;       // mapped KV bytes already reflected by `kv_mapped_round_ns`
    uint64_t kv_mapped_high = 0;        // highest mapped KV bytes seen before the next monitor round
    uint64_t kv_mapped_round_ns = 0;    // monitor round mono_ns that `kv_mapped_bytes` corresponds to
    uint64_t disk_due_ns = 0;

    // For ds41_engine_runtime_stats while a step runs.
    std::atomic<uint64_t> prefill_rem_tokens{0};
    std::atomic<uint64_t> disk_used_bytes{0};
    std::atomic<uint32_t> decoding{0};
    std::atomic<uint32_t> fault{0};
    ExitTimer fault_exit; // a rank that has given up ends, also when its cleanup hangs
};

} // namespace ds41::rank_status
