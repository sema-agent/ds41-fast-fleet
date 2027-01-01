#pragma once
// ============================================================================
// include/ds41_evict_spare.hpp: which parked prompt goes when a slot is needed (DS41_PREFIX_EVICT_SPARE, default 0).
//
// Plain LRU looks at age only. Twelve questions about new documents then push out every parked prompt of the documents
// asked before, although many of the others differ from each other in the last few hundred tokens only. A document that has
// no parked prompt left comes back from the NVMe at best, without the Layer-20 checkpoints, and the next question about it
// replays 5.1K rows.
//
// With "1" the oldest parked prompt that another one can stand in for goes first. T can stand in for S if a prompt that
// continues S to its last token would leave at most kMaxRows rows to prefill on T: same rules as a request's own lookup
// (checkpoints, Layer-20 checkpoints, exactness gates). A common system prompt or tool table is not enough: both prompts
// have to agree almost up to the end of S. If no prompt can be spared, LRU decides as before.
//
// Rank 0 decides and broadcasts the slot, as for every eviction. What a request computes does not change. Slot pressure only:
// a spare prompt shares most of its pages, so evicting it frees little of the KV pool.
// ============================================================================

#include "ds41_l20_ckpt.hpp"
#include "ds41_nvme_kv_tier.hpp"
#include "ds41_prefix_resume.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace ds41::evict_spare {

// Half an hour of real arrivals, replayed offline with 32 slots at one, two and three times the speed: 512 to 1,024 rows
// give nearly the same result, 256 spares too few prompts and 2,176 costs more than it saves.
inline constexpr int32_t kMaxRows = 768;
inline constexpr int32_t kNever = std::numeric_limits<int32_t>::max();

inline bool enabled_from_env() noexcept {
    const char* e = std::getenv("DS41_PREFIX_EVICT_SPARE");
    return e && std::strcmp(e, "1") == 0;
}

// Common beginning of `s` and the first `t_len` tokens of `t`, or -1 if more than `max_rows` tokens of `s` lie behind it.
inline int32_t near_full_lcp(const std::vector<int32_t>& s, const std::vector<int32_t>& t, int32_t t_len,
                             int32_t max_rows) noexcept {
    const int32_t n = static_cast<int32_t>(s.size());
    const int32_t lim = std::min({n, static_cast<int32_t>(t.size()), t_len});
    const int32_t need = std::max(1, n - max_rows);
    if (lim < need || s[static_cast<size_t>(need) - 1u] != t[static_cast<size_t>(need) - 1u] ||
        !std::equal(s.begin(), s.begin() + need, t.begin())) return -1;
    int32_t at = need;
    while (at < lim && s[static_cast<size_t>(at)] == t[static_cast<size_t>(at)]) ++at;
    return at;
}

// A parked prompt that may stand in for others (up to 3 logical checkpoints: 0, 1, and kCkptPreThink=2).
struct Donor {
    static constexpr size_t kMaxLogicalCkpts = 3u;
    const std::vector<int32_t>* tokens = nullptr;
    int32_t len = 0;                                                     // positions with KV
    std::array<std::pair<int32_t, int32_t>, kMaxLogicalCkpts> ckpts{};   // {ckpt_id, seq_len}
    size_t n_ckpts = 0;
    l20_ckpt::Meta l20;                                                  // empty if DS41_L20_CKPT is off
    prefix_resume::Provenance prov{};
};

// Rows left to prefill on `t` for a prompt that continues the parked tokens `s`; kNever if more than kMaxRows.
inline int32_t rows_left_on(const std::vector<int32_t>& s, const Donor& t, int32_t level, int32_t chunk,
                            const prefix_resume::DispatchThresholds& th, bool micro_cont,
                            bool exact_tail_cont = true) noexcept {
    if (!t.tokens || s.empty()) return kNever;
    const int32_t lcp = near_full_lcp(s, *t.tokens, t.len, kMaxRows);
    if (lcp < 0) return kNever;
    const int32_t P = static_cast<int32_t>(s.size()) + 1;
    std::array<std::pair<int32_t, int32_t>, Donor::kMaxLogicalCkpts> ck{};
    size_t n = 0;
    for (size_t i = 0; i < t.n_ckpts && n < ck.size(); ++i) if (t.ckpts[i].second <= lcp) ck[n++] = t.ckpts[i];
    int32_t rows = nvme_kv::rows_left(level, P, lcp, t.len, ck.data(), n, chunk, t.prov, th, micro_cont,
                                      nullptr, false, false, false, false, true, exact_tail_cont);
    const auto p = l20_ckpt::plan(t.l20, lcp, P, chunk, t.prov, th);
    if (p.found) rows = std::min(rows, p.frontier_rows() / 2 + p.new_rows());
    return rows <= kMaxRows ? rows : kNever;
}

struct Candidate {
    int32_t slot = -1;
    uint64_t lru_tick = 0;
    bool pinned = false; // a running request started from it: its next turn is not parked yet
};

// The least recently used of `c` that another one of `c` can stand in for, or -1. Never `keep_slot`, never a pinned one; both
// may stand in for others. `rows_left(s, t)`: see rows_left_on(). `stand_in` (optional): the slot that takes over.
template <class RowsLeft>
inline int32_t pick(Candidate* c, size_t n, int32_t keep_slot, RowsLeft&& rows_left, int32_t* stand_in = nullptr) {
    std::sort(c, c + n, [](const Candidate& a, const Candidate& b) {
        return a.lru_tick != b.lru_tick ? a.lru_tick < b.lru_tick : a.slot < b.slot;
    });
    for (size_t i = 0; i < n; ++i) {
        if (c[i].slot == keep_slot || c[i].pinned) continue;
        for (size_t j = n; j-- > 0;) { // the most recent one first: it stays longest
            if (j == i || rows_left(c[i].slot, c[j].slot) == kNever) continue;
            if (stand_in) *stand_in = c[j].slot;
            return c[i].slot;
        }
    }
    return -1;
}

} // namespace ds41::evict_spare
