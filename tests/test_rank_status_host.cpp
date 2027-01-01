// tests/test_rank_status_host.cpp — include/ds41_rank_status.hpp without a GPU: four "ranks" in one process with real
// TCP control connections and UDP sockets on the loopback interface. What a rank that is gone, frozen, broken or from
// another start looks like to rank 0, and that nobody waits for it longer than the limit.
#include "ds41_rank_status.hpp"

#include <arpa/inet.h>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(__SANITIZE_THREAD__) && defined(__linux__)
// std::timed_mutex::try_lock_for ends in this call, which ThreadSanitizer does not know (it then reports every unlock).
// The same with one that it knows. Where the address layout does not suit it: setarch -R build/test_rank_status_host_tsan
#include <pthread.h>
extern "C" int pthread_mutex_clocklock(pthread_mutex_t* m, clockid_t clock, const timespec* until) noexcept {
    for (;;) {
        if (::pthread_mutex_trylock(m) == 0) return 0;
        timespec now{};
        ::clock_gettime(clock, &now);
        if (now.tv_sec > until->tv_sec || (now.tv_sec == until->tv_sec && now.tv_nsec >= until->tv_nsec)) return ETIMEDOUT;
        ::usleep(200);
    }
}
#endif

using namespace ds41::rank_status;

namespace {

int g_checks = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

constexpr uint64_t kGiB = 1ULL << 30;

double ms_since(uint64_t t0) { return double(clock_ns(CLOCK_MONOTONIC) - t0) / 1e6; }

bool send_all(int fd, const void* data, size_t n) {
    const char* p = static_cast<const char*>(data);
    while (n > 0) {
        const ssize_t k = ::send(fd, p, n, MSG_NOSIGNAL);
        if (k <= 0) return false;
        p += k;
        n -= size_t(k);
    }
    return true;
}
bool recv_all(int fd, void* data, size_t n) {
    char* p = static_cast<char*>(data);
    while (n > 0) {
        const ssize_t k = ::recv(fd, p, n, 0);
        if (k <= 0) return false;
        p += k;
        n -= size_t(k);
    }
    return true;
}

// A connected TCP pair on 127.0.0.1.
void tcp_pair(int& a, int& b) {
    const int l = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(addr);
    CHECK(l >= 0 && ::bind(l, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0 && ::listen(l, 1) == 0);
    CHECK(::getsockname(l, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
    b = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(::connect(b, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    a = ::accept(l, nullptr, nullptr);
    CHECK(a >= 0);
    ::close(l);
}

struct Rank {
    Monitor m;
    std::atomic<uint32_t> fault{0};
    std::atomic<uint64_t> avail{0};
    std::atomic<int> freeze_ms{0}; // the next answers take this long
    Monitor::Start start = Monitor::Start::Failed;
};

struct Cluster {
    int world;
    std::vector<std::unique_ptr<Rank>> r;
    int up[kRanks] = {-1, -1, -1, -1}, down[kRanks] = {-1, -1, -1, -1}; // rank 0's end, the worker's end

    explicit Cluster(int w) : world(w) {
        for (int i = 0; i < w; ++i) {
            r.push_back(std::make_unique<Rank>());
            r.back()->avail = uint64_t(40 + i) * kGiB;
            if (i > 0) tcp_pair(up[i], down[i]);
        }
    }
    ~Cluster() {
        for (auto& x : r) x->m.stop();
        for (int i = 1; i < world; ++i) {
            ::close(up[i]);
            ::close(down[i]);
        }
    }
    void exchange(const std::vector<Deploy>& deploy, int invalid = -1) {
        std::vector<std::thread> t;
        for (int i = 0; i < world; ++i) {
            t.emplace_back([&, i] {
                const auto ctrl = [&, i](int peer) { return i == 0 ? up[peer] : down[i]; };
                r[size_t(i)]->start = r[size_t(i)]->m.exchange(
                    uint32_t(i), uint32_t(world), i == invalid ? "not valid" : nullptr, deploy[size_t(i)], ctrl,
                    [&](int p, const void* d, size_t n) { return send_all(ctrl(p), d, n); },
                    [&](int p, void* d, size_t n) { return recv_all(ctrl(p), d, n); });
                // The process of a rank that failed ends, and with it its connections.
                if (r[size_t(i)]->start == Monitor::Start::Failed && i == 0)
                    for (int p = 1; p < world; ++p) ::shutdown(up[p], SHUT_RDWR);
            });
        }
        for (auto& x : t) x.join();
    }
    void run(uint64_t period_ms) {
        for (int i = world - 1; i >= 0; --i) {
            Rank* x = r[size_t(i)].get();
            CHECK(x->m.start(uint64_t(8 + i) * kGiB, [x] { return x->fault.load(); }, [x] {
                if (const int ms = x->freeze_ms.load(); ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
                return x->avail.load();
            }, period_ms * kNsPerMs));
        }
    }
    // The first round that began after now.
    Round next_round() {
        const uint64_t t0 = clock_ns(CLOCK_MONOTONIC);
        for (int i = 0; i < 2000; ++i) {
            const Round x = r[0]->m.latest(std::chrono::milliseconds(500));
            if (x.mono_ns > t0) return x;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(!"no round");
        return {};
    }
};

std::string hex(const Digest& d) {
    std::string s;
    char b[3];
    for (uint8_t x : d) {
        std::snprintf(b, sizeof(b), "%02x", x);
        s += b;
    }
    return s;
}

void test_digest_and_deploy() {
    Nonce n[4];
    for (int i = 0; i < 4; ++i) n[i].fill(uint8_t(0x11 * (i + 1)));
    // python3: sha256(b"ds41-startup-nonce-v1\0" + (4).to_bytes(4, "little") + b"\x11"*16 + b"\x22"*16 + b"\x33"*16 + b"\x44"*16)
    CHECK(hex(nonce_digest(n, 4)) == "53cc4a1723a30a7ca425a4c6032cd800b2e049df50cd72dbdcce17078a970d16");
    CHECK(hex(nonce_digest(n, 1)) == "39920d11ca3bdfa6bf4bd62ccd1c9a0ab9a156947e7274606d431375e9618592");
    CHECK(random_nonce() != random_nonce());

    Deploy d;
    CHECK(Deploy::parse(nullptr, nullptr, nullptr, d) == nullptr && d.generation == 0u && d.tx_id.empty());
    CHECK(Deploy::parse("", "", "", d) == nullptr);
    CHECK(Deploy::parse("tx-1.a:b_c", "17", "abc", d) == nullptr && d.generation == 17u && d.tx_id == "tx-1.a:b_c");
    CHECK(Deploy::parse("tx", "18446744073709551615", nullptr, d) == nullptr && d.generation == UINT64_MAX);
    for (const char* gen : {"0", "17x", " 17", "-1", "18446744073709551616"}) CHECK(Deploy::parse("tx", gen, nullptr, d) != nullptr);
    CHECK(Deploy::parse("tx", nullptr, nullptr, d) != nullptr);
    CHECK(Deploy::parse(nullptr, "17", nullptr, d) != nullptr);
    CHECK(Deploy::parse("a b", "17", nullptr, d) != nullptr);
    CHECK(Deploy::parse(std::string(127, 'a').c_str(), "1", nullptr, d) == nullptr);
    CHECK(Deploy::parse(std::string(128, 'a').c_str(), "1", nullptr, d) != nullptr);
}

void test_credit() {
    CHECK(floor_mib(-1) == -1 && floor_mib(int64_t(kMiB)) == 1 && floor_mib(int64_t(kMiB) - 1) == 0);
    const Sample s = credit(40 * kGiB, 8 * kGiB, 2 * kGiB);
    CHECK(s.valid() && s.avail_mib == 40u * 1024u && s.credit_mib == 30 * 1024);
    CHECK(credit(10 * kGiB, 8 * kGiB, 4 * kGiB).credit_mib == -2 * 1024); // below zero is a figure too
    CHECK(!credit(0, 8 * kGiB, 0).valid());
    CHECK(!credit(40 * kGiB, 8 * kGiB, UINT64_MAX).valid()); // a demand nobody can say
    CHECK(add_sat(UINT64_MAX - 1u, 5u) == UINT64_MAX);
    const Demand d = Demand::larger({5, 1}, {2, 9});
    CHECK(d.of(0) == 5u && d.of(1) == 9u && d.of(3) == 9u);
}

void test_kv_bytes() {
    ds41::kv_vmm::ElasticKvVmm vmm;
    std::vector<int32_t> scratch;
    CHECK(kv_bytes(vmm, 1, scratch) == UINT64_MAX);
    const size_t page_bytes[2] = {4096u, 8192u};
    CHECK(vmm.init(8192, 2048, 2u << 20, 2, page_bytes));
    CHECK(vmm.num_slabs() == 4 && vmm.physical_mapped_bytes() == 0u);
    CHECK(kv_bytes(vmm, 100, scratch) == vmm.reserved_va_bytes()); // no scratch: all that is not mapped
    scratch.reserve(4u);
    CHECK(kv_bytes(vmm, 0, scratch) == 0u && kv_bytes(vmm, -1, scratch) == UINT64_MAX);
    const uint64_t one = kv_bytes(vmm, 100, scratch), two = kv_bytes(vmm, 2049, scratch);
    CHECK(one == 2048u * 12288u && two == 2u * one && kv_bytes(vmm, 100000, scratch) == vmm.reserved_va_bytes());
}

void test_published() {
    Published p;
    ds41_cluster_mem_v2_t out{};
    Round r{};
    const uint64_t t0 = 100ULL * 1000u * kNsPerMs;
    p.fill(1, r, false, false, {}, t0, &out); // before the first round
    CHECK(out.engine_gen == 1u && out.sample_gen == 1u);
    for (int i = 0; i < 4; ++i) CHECK(out.rank_status[i] == DS41_RANK_MEM_MISSING && out.avail_mib[i] == 0u && out.sampled_mono_ns[i] == 0u);

    r.mono_ns = t0;
    r.unix_ms = 5000u;
    r.status.fill(DS41_RANK_MEM_OK);
    r.avail_bytes = {40 * kGiB, 41 * kGiB, 42 * kGiB, 43 * kGiB};
    r.floor_bytes.fill(8 * kGiB);
    r.demand = {kGiB, 2 * kGiB};
    p.fill(7, r, false, false, {3 * kGiB, kGiB}, t0, &out);
    CHECK(out.engine_gen == 7u && out.sample_gen == 2u);
    CHECK(out.credit_mib[0] == 29 * 1024 && out.credit_mib[1] == 31 * 1024 && out.credit_mib[3] == 33 * 1024); // the larger demand
    CHECK(out.sampled_mono_ns[2] == t0 && out.sampled_unix_ms[2] == 5000u && out.avail_mib[2] == 42u * 1024u);

    // Rank 2 is silent: its sample stays, with its own time, for 8.5 s.
    r.mono_ns = t0 + 1000u * kNsPerMs;
    r.unix_ms = 6000u;
    r.status[2] = DS41_RANK_MEM_TIMEOUT;
    p.fill(7, r, false, false, {}, r.mono_ns, &out);
    CHECK(out.rank_status[2] == DS41_RANK_MEM_TIMEOUT && out.avail_mib[2] == 42u * 1024u && out.sampled_unix_ms[2] == 5000u);
    CHECK(out.rank_status[1] == DS41_RANK_MEM_OK && out.sampled_unix_ms[1] == 6000u);
    p.fill(7, r, false, false, {}, t0 + kHoldMaxNs, &out);
    CHECK(out.avail_mib[2] != 0u);
    p.fill(7, r, false, false, {}, t0 + kHoldMaxNs + 1u, &out);
    CHECK(out.rank_status[2] == DS41_RANK_MEM_TIMEOUT && out.avail_mib[2] == 0u && out.credit_mib[2] == 0 && out.sampled_mono_ns[2] == 0u);

    // A step runs: no rank has a new figure, all keep theirs.
    r.status[2] = DS41_RANK_MEM_OK;
    r.mono_ns = t0 + 9000u * kNsPerMs;
    p.fill(7, r, false, false, {}, r.mono_ns, &out);
    p.fill(7, r, false, true, {}, r.mono_ns + kNsPerMs, &out);
    for (int i = 0; i < 4; ++i) CHECK(out.rank_status[i] == DS41_RANK_MEM_BUSY && out.avail_mib[i] == uint64_t(40 + i) * 1024u);

    // Gone, and silent afterwards: the old figure does not come back.
    r.status[3] = DS41_RANK_MEM_DEAD;
    p.fill(7, r, false, false, {}, r.mono_ns, &out);
    CHECK(out.rank_status[3] == DS41_RANK_MEM_DEAD && out.avail_mib[3] == 0u && out.sampled_unix_ms[3] == 0u);
    r.status[3] = DS41_RANK_MEM_TIMEOUT;
    p.fill(7, r, false, false, {}, r.mono_ns, &out);
    CHECK(out.rank_status[3] == DS41_RANK_MEM_TIMEOUT && out.avail_mib[3] == 0u && out.credit_mib[3] == 0);

    // The thread that asks got stuck: its last round was good, but it is no news any more after 8.5 s.
    {
        Published q;
        Round old = r;
        old.status.fill(DS41_RANK_MEM_OK);
        q.fill(7, old, false, false, {}, old.mono_ns + kHoldMaxNs, &out);
        CHECK(out.rank_status[1] == DS41_RANK_MEM_OK && out.avail_mib[1] == 41u * 1024u && out.sampled_mono_ns[1] == old.mono_ns);
        q.fill(7, old, false, false, {}, old.mono_ns + kHoldMaxNs + 1u, &out);
        for (int i = 0; i < 4; ++i) CHECK(out.rank_status[i] == DS41_RANK_MEM_TIMEOUT && out.avail_mib[i] == 0u && out.sampled_mono_ns[i] == 0u);
        q.fill(7, old, false, true, {}, old.mono_ns + kHoldMaxNs + 1u, &out); // also while a step runs
        CHECK(out.rank_status[0] == DS41_RANK_MEM_TIMEOUT && out.avail_mib[0] == 0u);
    }

    // The engine has a fault, or nobody knows the demand: no figure at all.
    r.status[3] = DS41_RANK_MEM_OK;
    p.fill(7, r, false, false, {0, UINT64_MAX}, r.mono_ns, &out);
    CHECK(out.rank_status[0] == DS41_RANK_MEM_OK && out.rank_status[1] == DS41_RANK_MEM_MISSING && out.avail_mib[1] == 0u);
    p.fill(7, r, true, false, {}, r.mono_ns, &out);
    for (int i = 0; i < 4; ++i) CHECK(out.rank_status[i] == DS41_RANK_MEM_FAULTED && out.avail_mib[i] == 0u && out.sampled_mono_ns[i] == 0u);
    CHECK(out.sample_gen == 11u);
}

void test_four_ranks() {
    Cluster c(4);
    Deploy d;
    CHECK(Deploy::parse("tx-7", "7", "sha", d) == nullptr);
    c.exchange({d, d, d, d});
    Nonce n[4];
    for (int i = 0; i < 4; ++i) {
        CHECK(c.r[size_t(i)]->start == Monitor::Start::Ok);
        CHECK(c.r[size_t(i)]->m.digest() == c.r[0]->m.digest());
        CHECK(c.r[size_t(i)]->m.engine_gen() == 7u);
        n[i] = c.r[size_t(i)]->m.nonce();
    }
    CHECK(c.r[0]->m.digest() == nonce_digest(n, 4) && n[0] != n[1]);
    c.r[0]->m.set_demand({11, 22});
    c.run(20);
    Round x = c.next_round();
    CHECK(x.unix_ms != 0u && x.demand.rank0 == 11u && x.demand.worker == 22u);
    for (int i = 0; i < 4; ++i) {
        CHECK(x.status[size_t(i)] == DS41_RANK_MEM_OK);
        CHECK(x.avail_bytes[size_t(i)] == uint64_t(40 + i) * kGiB && x.floor_bytes[size_t(i)] == uint64_t(8 + i) * kGiB);
    }
    CHECK(c.r[0]->m.verify(1000));

    // The figure moves, and rounds do not mix.
    c.r[2]->avail = 5 * kGiB;
    CHECK(c.next_round().avail_bytes[2] == 5 * kGiB);

    // Rank 3 answers after 400 ms. The rounds end after 150 ms, reading the last one takes no time, and the release
    // check gives up at its own limit.
    c.r[3]->freeze_ms = 400;
    x = c.next_round();
    x = c.next_round();
    CHECK(x.status[3] == DS41_RANK_MEM_TIMEOUT && x.status[1] == DS41_RANK_MEM_OK && x.status[2] == DS41_RANK_MEM_OK);
    for (int i = 0; i < 20; ++i) {
        const uint64_t t0 = clock_ns(CLOCK_MONOTONIC);
        (void)c.r[0]->m.latest(std::chrono::milliseconds(200));
        CHECK(ms_since(t0) < 50.0);
    }
    uint64_t t0 = clock_ns(CLOCK_MONOTONIC);
    CHECK(!c.r[0]->m.verify(200));
    CHECK(ms_since(t0) < 1000.0);
    c.r[3]->freeze_ms = 0;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    x = c.next_round();
    CHECK(x.status[3] == DS41_RANK_MEM_OK); // late answers of old rounds were dropped, new ones count
    CHECK(c.r[0]->m.verify(1000));

    // A rank that has given up says so.
    c.r[1]->fault = kFaultTransport;
    CHECK(c.next_round().status[1] == DS41_RANK_MEM_FAULTED);
    CHECK(!c.r[0]->m.verify(1000));
    c.r[1]->fault = 0u;
    CHECK(c.next_round().status[1] == DS41_RANK_MEM_OK);

    // One that cannot read its memory has no figure, but it is there.
    c.r[1]->avail = 0u;
    x = c.next_round();
    CHECK(x.status[1] == DS41_RANK_MEM_OK && x.avail_bytes[1] == 0u);

    // A process that ended: known at once on Linux via loopback UDP ECONNREFUSED
    // (macOS lo0 connected UDP does not synchronously deliver ECONNREFUSED, so status may be TIMEOUT there).
    c.r[2]->m.stop();
    x = c.next_round();
    x = c.next_round();
#ifdef __APPLE__
    CHECK((x.status[2] == DS41_RANK_MEM_DEAD || x.status[2] == DS41_RANK_MEM_TIMEOUT) && x.status[3] == DS41_RANK_MEM_OK);
#else
    CHECK(x.status[2] == DS41_RANK_MEM_DEAD && x.status[3] == DS41_RANK_MEM_OK);
#endif
    t0 = clock_ns(CLOCK_MONOTONIC);
    CHECK(!c.r[0]->m.verify(5000));
    CHECK(ms_since(t0) < 2000.0);

    // Stopping does not wait for the period either.
    t0 = clock_ns(CLOCK_MONOTONIC);
    c.r[0]->m.stop();
    CHECK(ms_since(t0) < 1000.0);
}

void test_other_starts() {
    Deploy a, b;
    CHECK(Deploy::parse("tx-7", "7", nullptr, a) == nullptr && Deploy::parse("tx-8", "7", nullptr, b) == nullptr);
    for (int bad = 0; bad < 4; ++bad) { // one rank of another deployment: no rank starts
        Cluster c(4);
        std::vector<Deploy> d(4, a);
        d[size_t(bad)] = b;
        c.exchange(d);
        for (auto& x : c.r) CHECK(x->start == Monitor::Start::DeployDiffers);
    }
    for (int bad = 0; bad < 4; bad += 3) {
        Cluster c(4);
        c.exchange(std::vector<Deploy>(4, a), bad);
        for (auto& x : c.r) CHECK(x->start == Monitor::Start::DeployDiffers);
    }
    {
        Cluster x(4), y(4); // every start has its own nonces
        x.exchange(std::vector<Deploy>(4));
        y.exchange(std::vector<Deploy>(4));
        CHECK(x.r[0]->start == Monitor::Start::Ok && y.r[0]->start == Monitor::Start::Ok);
        CHECK(x.r[0]->m.digest() != y.r[0]->m.digest());
        CHECK(x.r[0]->m.engine_gen() == 1u); // never 0: the front end takes that for "no engine"
    }
    {
        Cluster c(2); // two ranks: no memory report for the front end, but the same start
        c.exchange(std::vector<Deploy>(2));
        c.run(20);
        CHECK(c.next_round().status[1] == DS41_RANK_MEM_OK && c.r[0]->m.verify(1000));
    }
    {
        Monitor m;
        const auto none = [](int, const void*, size_t) { return false; };
        const auto none_r = [](int, void*, size_t) { return false; };
        CHECK(m.exchange(0, 1, nullptr, {}, [](int) { return -1; }, none, none_r) == Monitor::Start::Ok);
        CHECK(m.digest() != Digest{} && !m.start(0, [] { return 0u; }, [] { return uint64_t(0); }));
    }
    {
        Cluster c(4); // rank 2 closes its connection instead of answering
        ::shutdown(c.down[2], SHUT_RDWR);
        c.exchange(std::vector<Deploy>(4));
        CHECK(c.r[0]->start == Monitor::Start::Failed && c.r[2]->start == Monitor::Start::Failed);
    }
}

std::atomic<int> g_left[kRanks];
template <int I> void left(int code) { g_left[I] += code; }
int left_sum() { return g_left[0] + g_left[1] + g_left[2] + g_left[3]; }
void pause_ms(int n) { std::this_thread::sleep_for(std::chrono::milliseconds(n)); }

// Four ranks with a round every 20 ms that leave after 400 ms of silence (in the field: 1 s and 15 s).
struct Silence : Cluster {
    explicit Silence(uint64_t ms = 400u) : Cluster(4) {
        exchange(std::vector<Deploy>(4));
        void (*const leave[])(int) = {left<0>, left<1>, left<2>, left<3>};
        for (int i = 0; i < 4; ++i) { g_left[i] = 0; r[size_t(i)]->m.leave_when_silent(ms, leave[i]); }
    }
};

void test_silence() {
    CHECK(!silent(0u, 99u, 10u) && !silent(5u, 99u, 0u) && !silent(50u, 49u, 10u) && !silent(50u, 59u, 10u) && silent(50u, 60u, 10u));
    {
        Silence c; // a long prompt: no step ends for three limits, but the ranks answer from a thread of their own
        c.run(20);
        pause_ms(1200);
        CHECK(left_sum() == 0);
        c.r[2]->freeze_ms = 200; // one rank is stuck for half a limit and comes back, twice
        pause_ms(100); c.r[2]->freeze_ms = 0; pause_ms(300);
        c.r[2]->freeze_ms = 200; pause_ms(100); c.r[2]->freeze_ms = 0; pause_ms(600);
        CHECK(left_sum() == 0);
        c.r[3]->freeze_ms = 200; // a rank so busy that every answer comes too late for its round
        pause_ms(1200);
        CHECK(left_sum() == 0 && c.next_round().status[3] == DS41_RANK_MEM_TIMEOUT);
        c.r[3]->freeze_ms = 0; pause_ms(600);
        c.r[0]->freeze_ms = 200; // the switch drops everything for as long: nobody is asked, nobody is heard
        pause_ms(50); c.r[0]->freeze_ms = 0; pause_ms(800);
        CHECK(left_sum() == 0);
        c.r[0]->m.stop(); // an orderly end of rank 0, the others still close their files
        pause_ms(1200);
        CHECK(left_sum() == 0);
    }
    {
        Silence c; // loading: rank 0 comes last, or one of the others does. No clock runs before the first word
        const auto start = [&](int i) { return c.r[size_t(i)]->m.start(0u, [] { return 0u; }, [] { return kGiB; }, 20u * kNsPerMs); };
        CHECK(start(1) && start(2));
        pause_ms(1000);
        CHECK(left_sum() == 0 && start(0));
        pause_ms(1000);
        CHECK(left_sum() == 0 && start(3));
        pause_ms(600);
        CHECK(left_sum() == 0);
    }
    {
        Silence c; // the host of rank 0 is gone: all the others leave
        c.run(20);
        pause_ms(200);
        c.r[0]->freeze_ms = 1500;
        pause_ms(300);
        CHECK(left_sum() == 0);
        pause_ms(700);
        CHECK(g_left[1] == 1 && g_left[2] == 1 && g_left[3] == 1);
        c.r[0]->freeze_ms = 0;
    }
    {
        Silence c; // the process of rank 2 is gone: rank 0 leaves, the others do when they are no longer asked
        c.run(20);
        pause_ms(200);
        c.r[2]->m.stop();
        pause_ms(300);
        CHECK(left_sum() == 0);
        pause_ms(400);
        CHECK(g_left[0] == 1 && g_left[2] == 0);
        pause_ms(700);
        CHECK(g_left[1] == 1 && g_left[3] == 1);
    }
    {
        Silence c(0u); // off
        c.run(20);
        pause_ms(100);
        c.r[2]->m.stop();
        c.r[0]->freeze_ms = 900;
        pause_ms(900);
        CHECK(left_sum() == 0);
        c.r[0]->freeze_ms = 0;
    }
}

void test_exit_timer() {
    g_left[0] = 0;
    std::atomic<bool> fault{false};
    {
        ExitTimer t;
        CHECK(t.start(0u, "test", 400u, [&] { return fault.load(); }, left<0>));
        pause_ms(800);
        CHECK(g_left[0] == 0); // no fault, however long
        fault = true;
        pause_ms(250);
        CHECK(g_left[0] == 0); // the time for the error replies
        pause_ms(600);
        CHECK(g_left[0] == 1);
    }
    {
        ExitTimer t; // the cleanup was done in time
        CHECK(t.start(0u, "test", 400u, [] { return true; }, left<0>));
        pause_ms(200);
        t.stop();
        pause_ms(500);
        CHECK(g_left[0] == 1);
    }
}

} // namespace

int main() {
    test_digest_and_deploy();
    test_credit();
    test_kv_bytes();
    test_published();
    test_four_ranks();
    test_other_starts();
    test_silence();
    test_exit_timer();
    std::printf("test_rank_status_host: %d checks passed\n", g_checks);
    return 0;
}
