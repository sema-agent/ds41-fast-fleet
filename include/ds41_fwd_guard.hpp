#pragma once
// A forward pass that does not come back ends the process, and the supervisor starts the ranks again. When a rank dies the
// others may wait for its data on the GPU, which counts spins, while the host has no limit. Every rank times its own passes.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <poll.h>
#include <thread>
#include <unistd.h>
namespace ds41::fwd_guard {
inline constexpr uint64_t kMs = 1000000u, kDefaultLimitMs = 18000u, kMaxLimitMs = 86400000u, kGraceMs = 5000u;
struct Watch { // the pass that runs now; start 0: none
    std::atomic<uint64_t> start{0u}, count{0u};
    std::atomic<int> rows{0}, on{0};
    std::atomic<const char*> kind{""};
};
inline Watch& watch() noexcept { static Watch w; return w; }
inline uint64_t now_ns() noexcept { return uint64_t(std::chrono::nanoseconds(std::chrono::steady_clock::now().time_since_epoch()).count()); }
inline uint64_t limit_ms(const char* s) noexcept { // DS41_FWD_DEADLINE_MS. 0: off. What is no number leaves the default
    char* end = nullptr; const unsigned long long v = s && *s >= '0' && *s <= '9' ? std::strtoull(s, &end, 10) : 0u;
    return !end || *end ? kDefaultLimitMs : v < kMaxLimitMs ? v : kMaxLimitMs;
}
struct Scope { // one pass. Inside another one it does nothing: the outer pass is timed
    Watch& w; const bool mine;
    Scope(const char* kind, int rows, Watch& on = watch()) noexcept : w(on), mine(on.on && !on.start) {
        if (mine) { w.rows = rows; w.kind = kind; ++w.count; w.start = now_ns(); }
    }
    ~Scope() { if (mine) w.start = 0u; }
};
struct Pause { // a long prompt lets other passes run in between: its clock stops, and starts afresh
    Watch& w; const int rows; const char* const kind; const bool was;
    explicit Pause(Watch& on = watch()) noexcept : w(on), rows(on.rows), kind(on.kind), was(on.start.exchange(0u) != 0u) {}
    ~Pause() { if (was) { w.rows = rows; w.kind = kind; w.start = now_ns(); } }
};
enum class Act { None, Report, Exit }; struct Seen { uint64_t start = 0u, at = 0u; }; // the pass that was reported, and when
inline Act decide(uint64_t start, uint64_t now, uint64_t limit, uint64_t grace, Seen& seen) noexcept {
    if (!limit || !start || now < start || now - start < limit) return Act::None;
    if (seen.start != start) { seen = {start, now}; return Act::Report; }
    return now - seen.at >= grace ? Act::Exit : Act::None;
}
struct Watcher {
    std::atomic<bool> stop_{false};
    std::thread t_;
    ~Watcher() { stop(); }
    void stop() noexcept { stop_ = true; if (t_.joinable()) t_.join(); }
    bool start(uint32_t rank, uint64_t limit, uint64_t grace = kGraceMs, Watch& w = watch(), void (*leave)(int) = ::_exit) noexcept {
        if (!limit || t_.joinable()) return false;
        try { t_ = std::thread([=, &w]() noexcept { run(rank, limit * kMs, grace * kMs, w, leave); }); } catch (...) { return false; }
        w.on = 1; return true;
    }
    void run(uint32_t rank, uint64_t limit, uint64_t grace, Watch& w, void (*leave)(int)) noexcept {
        for (Seen seen; !stop_; std::this_thread::sleep_for(std::chrono::milliseconds(100))) {
            const uint64_t start = w.start, now = now_ns();
            const Act act = decide(start, now, limit, grace, seen);
            if (act == Act::None) continue;
            char line[256]; // no stdio lock, and no wait for a reader of the log that is gone
            const int n = std::snprintf(line, sizeof(line), "[ds41_engine] rank=%u FATAL: forward pass %llu (%s, %d rows) has not come back for %llu ms: %s\n",
                rank, (unsigned long long)w.count, w.kind.load(), int(w.rows), (unsigned long long)((now - start) / kMs), act == Act::Exit ? "exit 1" : "exit 1 soon unless it does");
            pollfd p{2, POLLOUT, 0}; if (::poll(&p, 1, 0) > 0 && (p.revents & POLLOUT) && ::write(2, line, size_t(n)) < 0) {}
            if (act == Act::Exit) return leave(1);
        }
    }
};
} // namespace ds41::fwd_guard
