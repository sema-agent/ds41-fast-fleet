// tests/test_fwd_guard_host.cpp — include/ds41_fwd_guard.hpp without a GPU: when a pass counts as stuck, that a pass inside
// another one and a parked prompt do not, and that the thread writes one line, waits for the grace and only then leaves.
#include "ds41_fwd_guard.hpp"

#include <fcntl.h>
#include <string>

using namespace ds41::fwd_guard;

namespace {

int g_checks = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

std::atomic<int> g_left{0};
std::atomic<uint64_t> g_left_at{0u};
void leave(int code) { g_left_at = now_ns(); g_left = code; }
void ms(int n) { std::this_thread::sleep_for(std::chrono::milliseconds(n)); }

// Standard error goes into a pipe for the life of this object.
struct Stderr {
    int fd[2]{-1, -1}, old = -1;
    Stderr() { if (::pipe(fd) || (old = ::dup(2)) < 0 || ::dup2(fd[1], 2) < 0) std::exit(1); ::fcntl(fd[0], F_SETFL, O_NONBLOCK); }
    ~Stderr() { ::dup2(old, 2); ::close(old); ::close(fd[0]); ::close(fd[1]); }
    std::string text() {
        std::string s;
        char b[4096];
        for (ssize_t n; (n = ::read(fd[0], b, sizeof(b))) > 0;) s.append(b, size_t(n));
        return s;
    }
};
int lines(const std::string& s) { int n = 0; for (char c : s) n += c == '\n'; return n; }

void test_decide() {
    Seen seen;
    CHECK(decide(0u, 1000u, 10u, 5u, seen) == Act::None);      // no pass runs
    CHECK(decide(100u, 1000u, 0u, 5u, seen) == Act::None);     // off
    CHECK(decide(100u, 99u, 10u, 5u, seen) == Act::None);      // began after the clock was read
    CHECK(decide(100u, 109u, 10u, 5u, seen) == Act::None);
    CHECK(seen.start == 0u);
    CHECK(decide(100u, 110u, 10u, 5u, seen) == Act::Report);   // once
    CHECK(decide(100u, 111u, 10u, 5u, seen) == Act::None);
    CHECK(decide(100u, 114u, 10u, 5u, seen) == Act::None);
    CHECK(decide(100u, 115u, 10u, 5u, seen) == Act::Exit);
    CHECK(decide(0u, 115u, 10u, 5u, seen) == Act::None);       // it did come back
    CHECK(decide(112u, 121u, 10u, 5u, seen) == Act::None);     // the next pass has a limit of its own
    CHECK(decide(112u, 122u, 10u, 5u, seen) == Act::Report);
    CHECK(decide(500u, 9000u, 10u, 5u, seen) == Act::Report);  // seen late: the grace still counts from the report
    CHECK(decide(500u, 9004u, 10u, 5u, seen) == Act::None);
    CHECK(decide(500u, 9005u, 10u, 5u, seen) == Act::Exit);
}

void test_limit() {
    CHECK(limit_ms(nullptr) == 18000u && limit_ms("") == 18000u);
    CHECK(limit_ms("0") == 0u && limit_ms("25000") == 25000u);
    CHECK(limit_ms("-1") == 18000u && limit_ms("18s") == 18000u && limit_ms(" 5") == 18000u && limit_ms("on") == 18000u);
    CHECK(limit_ms("99999999999999999999999") == kMaxLimitMs);
}

void test_scope() {
    Watch w;
    { Scope s("writing", 8, w); CHECK(w.start == 0u && w.count == 0u && w.rows == 0); } // off: nothing is touched
    { Pause p(w); }
    CHECK(w.start == 0u);
    w.on = true;
    {
        Scope outer("reading", 4096, w);
        const uint64_t t0 = w.start;
        CHECK(t0 != 0u && w.count == 1u && w.rows == 4096 && w.kind.load() == std::string("reading"));
        { Scope inner("drafting", 3, w); CHECK(w.start == t0 && w.count == 1u && w.rows == 4096); }
        CHECK(w.start == t0); // the end of an inner pass does not stop the outer clock
        ms(2);
        {
            Pause parked(w);
            CHECK(w.start == 0u);
            { Scope other("writing", 5, w); CHECK(w.start != 0u && w.start != t0 && w.count == 2u && w.rows == 5); }
            CHECK(w.start == 0u);
        }
        CHECK(w.start > t0 && w.rows == 4096 && w.kind.load() == std::string("reading")); // afresh, and it is the prompt again
    }
    CHECK(w.start == 0u);
}

void test_thread() {
    Watch w;
    Stderr err;
    { Watcher off; CHECK(!off.start(0u, 0u, 200u, w, leave) && !w.on); ms(250); }
    Watcher t;
    CHECK(t.start(2u, 400u, 400u, w, leave) && w.on && !t.start(2u, 400u, 400u, w, leave));
    for (int i = 0; i < 30; ++i) { Scope s("writing", 1, w); ms(20); }   // many passes, longer than the limit together
    { Scope s("reading", 9, w); for (int i = 0; i < 4; ++i) { ms(200); Pause p(w); ms(300); } } // parked again and again
    ms(200);
    CHECK(err.text().empty() && g_left == 0);
    { Scope s("reading", 77, w); ms(600); }                               // late, but back within the grace
    ms(600);
    const std::string late = err.text();
    CHECK(lines(late) == 1 && late.find("rank=2 FATAL") != std::string::npos && late.find("(reading, 77 rows)") != std::string::npos);
    CHECK(g_left == 0);
    {
        Scope s("writing", 6, w);
        const uint64_t t0 = w.start;
        ms(1500);
        CHECK(g_left == 1 && g_left_at - t0 >= 800u * kMs && g_left_at - t0 < 1400u * kMs);
    }
    const std::string stuck = err.text();
    CHECK(lines(stuck) == 2 && stuck.find("(writing, 6 rows)") != std::string::npos && stuck.find(": exit 1\n") != std::string::npos);
    t.stop();
}

void test_full_pipe() { // nobody reads the log: the process still has to end
    Watch w;
    Stderr err;
    ::fcntl(err.fd[1], F_SETFL, O_NONBLOCK);
    char junk[4096] = {};
    while (::write(err.fd[1], junk, sizeof(junk)) > 0) {}
    ::fcntl(err.fd[1], F_SETFL, 0);
    g_left = 0;
    Watcher t;
    CHECK(t.start(0u, 100u, 100u, w, leave));
    Scope s("writing", 1, w);
    ms(900);
    CHECK(g_left == 1);
}

} // namespace

int main() {
    test_decide();
    test_limit();
    test_scope();
    test_thread();
    test_full_pipe();
    std::printf("test_fwd_guard_host: %d checks passed\n", g_checks);
}
