#pragma once

#include "ds41_fast.h"
#include "ds41_glp.hpp"
#include "ds41_startup_agree.hpp"

#include <cmath>
#include <cstring>
#include <functional>

namespace ds41::rdp {
inline constexpr int kDim = 5120, kLayers = 40, kMaxK = 4, kExConfig = 78;
enum class Err : uint32_t {
    Ok, BadSwitch, FileUnreadable, BadFormat, TailShaMismatch, NotFinite,
    DuplicateEntry, SharedParts, NoHooks, RanksDiffer, Conflict
};
const char* err_name(Err) noexcept;
struct Switch {
    bool on = false;
    std::string file;
    uint32_t parts = 0;
    bool audit = false;
};
struct Hook { uint16_t layer; uint8_t part; uint16_t basis; float s; };
struct Basis { int k; std::vector<float> q; };
struct File {
    Err err = Err::Ok;
    std::string why;
    std::array<uint8_t,32> file_sha{}, eff{};
    uint32_t parts = 0;
    std::vector<Basis> bases;
    std::vector<Hook> hooks;
    int n_attn = 0, n_ffn = 0, n_shared_dropped = 0;
    std::string source;
};
bool parse_switch(const char* v, const char* audit_env, Switch* out, std::string* why);
File check(const uint8_t* b, size_t n, uint32_t parts_switch);
File load(const Switch&);
enum class Backend { Tp4, NoPack, Mock };
Err boot(const ds41_init_cfg_t& cfg, Backend backend, Switch& sw, File& file, GlpFile& glp);
inline void record_boot_error(StartupAgreement& local, Err err) noexcept {
    local.settings = (local.settings & ~kStartupRdpBitsMask) | STARTUP_FLAG_RDP_ERR;
    local.glp_digest_u64 = uint64_t(err);
}
void fill_info(const Switch& sw, const File& file, ds41_rdp_info_t& info) noexcept;
void report_failure(const ds41_init_cfg_t& cfg, Err err, const std::string& ranks);
void clear_fatal_file(uint32_t rank) noexcept;
inline uint8_t request_flags(bool on, uint8_t flags) noexcept {
    return on && !flags ? DS41_REQ_FLAG_GLP_DISABLE : flags;
}
uint64_t ident(const std::array<uint8_t,32>& eff, float lambda) noexcept;
bool normalize_lambda(bool rdp_on, double req, float* out, const char** code) noexcept;
void to_glp_file(const File&, float lambda, GlpFile& out);
Err classify_agreement(const StartupAgreement* all, int n, std::string* ranks_csv);
ds41_status_t startup_verdict(const ds41_init_cfg_t& cfg, const StartupAgreement& local,
                              const std::function<bool(const void*, void*, size_t, uint32_t)>& gather);
std::string fatal_line(Err, const std::string& ranks_csv, const std::string& flags);
bool write_fatal_file(const char* path, const std::string& line) noexcept;
bool write_synthetic(const std::string& path, const std::vector<Basis>&, const std::vector<Hook>&,
                     const std::string& prov);

// All three entry points reject invalid k before reading or modifying any buffer.
// FP32 result before the final store. Only lane zero's reduction tree is needed.
// The in-place form is safe because every coefficient is ready before the first store.
inline bool project_row_ref(const float* xhat, const float* q, int k, float a, float* y) {
    if (k < 1 || k > kMaxK) return false;
    float c[kMaxK]{};
    for (int j = 0; j < k; ++j) {
        for (int w = 0; w < 8; ++w) {
            float lanes[32]{};
            for (int l = 0; l < 32; ++l)
                for (int i = w * 32 + l; i < kDim; i += 256)
                    lanes[l] = std::fmaf(q[j*kDim+i], xhat[i], lanes[l]);
            for (int offset = 16; offset; offset >>= 1)
                for (int l = 0; l < offset; ++l)
                    lanes[l] += lanes[l + offset];
            c[j] = w ? c[j] + lanes[0] : lanes[0];
        }
    }
    for (int i = 0; i < kDim; ++i) {
        float t = q[i] * c[0];
        for (int j = 1; j < k; ++j) t = std::fmaf(q[j*kDim+i], c[j], t);
        y[i] = std::fmaf(-a, t, xhat[i]);
    }
    return true;
}

inline bool project_row_bf16_ref(uint16_t* row, const float* q, int k, float a) {
    if (k < 1 || k > kMaxK) return false;
    float x[kDim];
    for (int i = 0; i < kDim; ++i) x[i] = bf16_to_f32_cpu(row[i]);
    project_row_ref(x, q, k, a, x);
    for (int i = 0; i < kDim; ++i) row[i] = f32_to_bf16_rn_cpu(x[i]);
    return true;
}

inline bool project_row_f32canon_ref(float* row, const float* q, int k, float a) {
    if (k < 1 || k > kMaxK) return false;
    uint16_t x[kDim];
    for (int i = 0; i < kDim; ++i) x[i] = f32_to_bf16_rn_cpu(row[i]);
    project_row_bf16_ref(x, q, k, a);
    for (int i = 0; i < kDim; ++i) row[i] = bf16_to_f32_cpu(x[i]);
    return true;
}

inline constexpr int kAuditWords = 3, kAuditStride = 4;
inline constexpr bool valid_audit_span(int first, int count, int capacity) noexcept {
    return first >= 0 && count >= 0 && first <= capacity && count <= capacity - first;
}

struct AuditPlan { int rows; bool steered; };
inline constexpr AuditPlan audit_query_plan(int kv_rows, int query_rows, bool steered) noexcept {
    // A KV-only phase has no expected writes. Watch the full live input range for
    // a projection accidentally dispatched with the KV count instead of the query count.
    return query_rows == 0 ? AuditPlan{kv_rows, false} : AuditPlan{query_rows, steered};
}

template<class Hooked>
inline void audit_want(int first, int end, Hooked hooked, uint32_t (&want)[kAuditWords]) {
    for (auto& w : want) w = 0;
    for (int l = first; l < end; ++l)
        for (int p = 1; p <= 2; ++p) {
            const int bit = 2*l + p - 1;
            if (hooked(l,p)) want[bit >> 5] |= 1u << (bit & 31);
        }
}

template<class Report>
inline int audit_compare(const uint32_t* rec, int n, uint32_t epoch, const uint32_t (&want)[kAuditWords],
                         const float* lam, uint64_t* checked, Report report, int max_report = 3) {
    int bad = 0;
    for (int i = 0; i < n; ++i, rec += kAuditStride) {
        if (lam[i] < 0) continue;
        ++*checked;
        const bool current = rec[0] == epoch;
        for (int w = 0; w < kAuditWords; ++w) {
            const uint32_t got = current ? rec[1+w] : 0, expected = lam[i] ? want[w] : 0;
            if (got != expected || (!lam[i] && current && w == 2)) {
                if (bad < max_report) report(i, w, got, expected);
                ++bad;
                break;
            }
        }
    }
    return bad;
}
} // namespace ds41::rdp

namespace ds41::cuda::rdp {
struct DevHook { const float* q; int k; float a; };
struct AuditArg { uint32_t* rec; const uint32_t* epoch; int bit; };
}
