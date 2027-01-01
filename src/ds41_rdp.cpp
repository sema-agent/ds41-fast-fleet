#include "ds41_rdp.hpp"
#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <iterator>
#include <limits.h>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ds41::rdp {
namespace {
constexpr size_t max_bytes = 64u << 20;
using Bytes = std::vector<uint8_t>;
constexpr const char* err_names[] = {
    "ok", "bad_switch", "file_unreadable", "bad_format", "tail_sha_mismatch", "not_finite",
    "duplicate_entry", "shared_parts", "no_hooks", "ranks_differ", "conflict"
};

uint32_t u32(const uint8_t* p) {
    return p[0] | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
uint16_t u16(const uint8_t* p) { return p[0] | p[1] << 8; }
float as_float(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
uint32_t bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}
void put(Bytes& b, uint32_t x, int n = 4) {
    for (int i = 0; i < n; ++i) b.push_back(uint8_t(x >> (8*i)));
}
File failure(Err e, const char* why) {
    File f;
    f.err = e;
    f.why = why;
    return f;
}
} // namespace

const char* err_name(Err e) noexcept {
    return size_t(e) < std::size(err_names) ? err_names[size_t(e)] : "bad_switch";
}

bool parse_switch(const char* v, const char* audit_env, Switch* out, std::string* why) {
    *out = {};
    if (why) why->clear();
    if (!v || !*v) return true;
    auto bad = [&](const char* msg) {
        if (why) *why = msg;
        return false;
    };
    Switch sw;
    sw.on = true;
    bool allow = false, audit = false;
    const std::string s(v);
    for (size_t i = 0; i <= s.size();) {
        const size_t j = std::min(s.find(',', i), s.size());
        const auto kv = s.substr(i, j-i);
        const auto eq = kv.find('=');
        if (eq == std::string::npos || !eq || eq+1 == kv.size()) return bad("expected key=value");
        const auto key = kv.substr(0,eq), val = kv.substr(eq+1);
        if (key == "file" && sw.file.empty()) sw.file = val;
        else if (key == "parts" && !sw.parts && (val == "attn" || val == "attn+ffn"))
            sw.parts = val == "attn" ? 2 : 6;
        else if (key == "allow" && !allow && val == "0:1") allow = true;
        else if (key == "audit" && !audit && (val == "0" || val == "1")) {
            sw.audit = val == "1";
            audit = true;
        } else return bad("unknown, repeated or invalid RDP option");
        i = j + 1;
    }
    if (sw.file.empty()) return bad("file required");
    if (audit_env && *audit_env) {
        if (!std::strcmp(audit_env, "1")) sw.audit = true;
        else if (std::strcmp(audit_env, "0")) return bad("invalid audit switch");
    }
    *out = std::move(sw);
    return true;
}

File check(const uint8_t* b, size_t n, uint32_t parts_switch) {
    if (!b || n < 160 || n > max_bytes || std::memcmp(b, "DSRDP001", 8))
        return failure(Err::BadFormat, "size or magic");
    const size_t body = n - 32;
    const auto tail = glp::sha256_bytes(b, body);
    if (std::memcmp(tail.data(), b+body, 32)) return failure(Err::TailShaMismatch, "tail checksum");
    const uint32_t nb = u32(b+24), ne = u32(b+28), pb = u32(b+32);
    if (u32(b+8) != 1 || u32(b+12) != kDim || u32(b+16) != kLayers || u32(b+20) != 1 ||
        !nb || nb > 256 || !ne || ne > 120 || pb > (1u << 20) ||
        std::any_of(b+36, b+128, [](uint8_t x){ return x != 0; }))
        return failure(Err::BadFormat, "invalid header");

    File f;
    size_t pos = 128;
    for (uint32_t i = 0; i < nb; ++i) {
        if (pos+4 > body) return failure(Err::BadFormat, "missing rank");
        const uint32_t k = u32(b+pos);
        pos += 4;
        if (!k || k > kMaxK || pos + k*kDim*4 > body) return failure(Err::BadFormat, "invalid basis");
        Basis basis{int(k), std::vector<float>(k*kDim)};
        for (float& x : basis.q) {
            x = as_float(u32(b+pos));
            pos += 4;
            if (!std::isfinite(x)) return failure(Err::NotFinite, "nonfinite basis");
        }
        f.bases.push_back(std::move(basis));
    }
    if (pos + ne*12 + pb != body) return failure(Err::BadFormat, "length mismatch");
    bool seen[kLayers][4]{};
    uint32_t present = 0;
    for (uint32_t i = 0; i < ne; ++i, pos += 12) {
        const auto p = b + pos;
        Hook h{u16(p), p[2], u16(p+4), as_float(u32(p+8))};
        if (h.layer >= kLayers || h.part < 1 || h.part > 3 || p[3] || h.basis >= nb || u16(p+6))
            return failure(Err::BadFormat, "invalid entry");
        if (!std::isfinite(h.s)) return failure(Err::NotFinite, "nonfinite strength");
        if (seen[h.layer][h.part]) return failure(Err::DuplicateEntry, "duplicate hook");
        seen[h.layer][h.part] = true;
        if (h.s == 0) continue;
        present |= 1u << h.part;
        if (parts_switch && !(parts_switch & (1u << h.part))) {
            f.n_shared_dropped += h.part == 3;
            continue;
        }
        f.hooks.push_back(h);
        f.n_attn += h.part == 1;
        f.n_ffn += h.part == 2;
    }
    f.parts = parts_switch ? parts_switch : present;
    if (f.parts & 8) return failure(Err::SharedParts, "shared entries require explicit parts");
    if (f.hooks.empty()) return failure(Err::NoHooks, "no effective hooks");
    std::sort(f.hooks.begin(), f.hooks.end(), [](const Hook& x, const Hook& y){
        return x.layer == y.layer ? x.part < y.part : x.layer < y.layer;
    });
    const std::string prov(reinterpret_cast<const char*>(b+pos), pb);
    const std::string key = "\"source_repo\": \"";
    const auto at = prov.find(key);
    if (at != std::string::npos) {
        const auto start = at + key.size(), end = prov.find('"', start);
        if (end != std::string::npos && end - start < 200) f.source = prov.substr(start, end-start);
    }
    f.file_sha = glp::sha256_bytes(b,n);
    const std::string tag = "DSRDP-EFF-1";
    Bytes digest(tag.begin(), tag.end());
    digest.insert(digest.end(), f.file_sha.begin(), f.file_sha.end());
    put(digest, f.parts);
    for (const Hook& h : f.hooks) {
        put(digest, h.layer, 2);
        put(digest, h.part, 1);
        put(digest, h.basis, 2);
        put(digest, bits(h.s));
    }
    f.eff = glp::sha256_bytes(digest.data(), digest.size());
    return f;
}

File load(const Switch& sw) {
    const int fd = ::open(sw.file.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
    if (fd < 0) return failure(Err::FileUnreadable, "open failed");
    struct Close { int fd; ~Close() { ::close(fd); } } close_fd{fd};
    struct stat st{};
    if (fstat(fd, &st) || !S_ISREG(st.st_mode)) return failure(Err::FileUnreadable, "not regular");
    if (size_t(st.st_size) > max_bytes) return failure(Err::BadFormat, "too large");
    Bytes bytes(st.st_size);
    for (size_t pos = 0; pos < bytes.size();) {
        const ssize_t got = ::read(fd, bytes.data()+pos, bytes.size()-pos);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return failure(Err::FileUnreadable, "short read");
        pos += got;
    }
    return check(bytes.data(), bytes.size(), sw.parts);
}

uint64_t ident(const std::array<uint8_t,32>& eff, float lambda) noexcept {
    if (lambda == 0) return 0;
    uint64_t h = 0xcbf29ce484222325ULL;
    auto feed = [&](uint8_t b){ h = (h ^ b) * 0x100000001b3ULL; };
    for (char c : "dsgb10 rdp ident") if (c) feed(c);
    for (int i = 0; i < 8; ++i) feed(eff[i]);
    for (int i = 0; i < 4; ++i) feed(uint8_t(bits(lambda) >> (8*i)));
    return h ? h : 1;
}

bool normalize_lambda(bool on, double req, float* out, const char** code) noexcept {
    const char* error = nullptr;
    if (!std::isfinite(req)) error = "rdp_lambda_invalid";
    else if (!on && req != 0) error = "rdp_disabled";
    else if (req >= -1e-6 && req <= 1e-6) *out = 0;
    else if (req >= 1.0 - 1e-6 && req <= 1.0 + 1e-6) *out = 1;
    else error = "rdp_lambda_not_allowed";
    if (code) *code = error;
    return !error;
}

void to_glp_file(const File& f, float lambda, GlpFile& out) {
    out = {};
    out.enabled = true;
    out.file_alpha = out.effective_alpha = 1.f;
    out.hook_point = (f.parts & 4) ? GlpHookPoint::RdpAttnFfn : GlpHookPoint::RdpAttn;
    out.hook_point_str = (f.parts & 4) ? "rdp_attn_ffn" : "rdp_attn";
    out.file_sha256 = f.file_sha;
    out.file_sha256_hex = glp::sha256_to_hex(f.file_sha);
    out.effective_digest = f.eff;
    out.effective_digest_hex = glp::sha256_to_hex(f.eff);
    out.cache_namespace_id = ident(f.eff, lambda);
    out.cache_namespace_tag = "rdp-" + out.effective_digest_hex.substr(0,16);
}

Err classify_agreement(const StartupAgreement* all, int n, std::string* ranks_csv) {
    ranks_csv->clear();
    auto add = [&](int r){
        if (!ranks_csv->empty()) *ranks_csv += ',';
        *ranks_csv += std::to_string(r);
    };
    Err first = Err::Ok;
    bool any = false;
    for (int r = 0; r < n; ++r) {
        const uint32_t rdp_bits = all[r].settings & kStartupRdpBitsMask;
        any |= (rdp_bits & STARTUP_FLAG_RDP_ON) != 0;
        if (!(rdp_bits & STARTUP_FLAG_RDP_ERR)) continue;
        add(r);
        const auto code = all[r].glp_digest_u64;
        if (first == Err::Ok)
            first = code && code <= uint64_t(Err::Conflict) ? Err(code) : Err::BadSwitch;
    }
    if (!any || first != Err::Ok) return first;
    const uint32_t r0_rdp = all[0].settings & kStartupRdpBitsMask;
    for (int r = 1; r < n; ++r)
        if ((all[r].settings & kStartupRdpBitsMask) != r0_rdp || all[r].glp_digest_u64 != all[0].glp_digest_u64)
            add(r);
    return ranks_csv->empty() ? Err::Ok : Err::RanksDiffer;
}

ds41_status_t startup_verdict(const ds41_init_cfg_t& cfg, const StartupAgreement& local,
                              const std::function<bool(const void*, void*, size_t, uint32_t)>& gather) {
    if (!cfg.world_size || cfg.world_size > uint32_t(kWorldSize) || cfg.rank >= cfg.world_size)
        return DS41_ERR_INVALID_ARG;
    StartupAgreement all[kWorldSize]{local};
    const int n = cfg.peers && *cfg.peers ? int(cfg.world_size) : 1;
    if (n > 1 && (!gather || !gather(&local, all, sizeof(local), 0x5244501u))) return DS41_ERR_INTERNAL;
    std::string ranks;
    const auto verdict = classify_agreement(all, n, &ranks);
    if (verdict == Err::Ok) return DS41_OK;
    report_failure(cfg, verdict, ranks);
    return DS41_ERR_CONFIG;
}

namespace {
std::string format_fatal_line(Err err, const std::string& ranks, const char* flags) {
    // Only ranks in the supported TP topology and fixed public conflict flags.
    const bool valid = !ranks.empty() && ranks.size() <= 7 && ranks.size()%2 == 1 &&
        ranks.find_first_not_of("0123,") == std::string::npos;
    std::string csv = valid ? ranks : "-";
    for (size_t i = 0; valid && i < ranks.size(); ++i)
        if ((ranks[i] == ',') != (i%2 == 1)) csv = "-";
    return std::string("rdp_config_error err=") + err_name(err) + " ranks=" + csv +
           " flags=" + (err == Err::Conflict ? flags : "-") + "\n";
}

bool same_file(const struct stat& a, const struct stat& b) noexcept {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino;
}

constexpr size_t max_fatal_bytes = 256;

bool is_valid_rdp_fatal_report(std::string_view bytes) noexcept {
    if (bytes.empty()) return true;
    constexpr std::string_view prefix = "rdp_config_error err=", rank_key = " ranks=", flag_key = " flags=";
    if (bytes.size() > max_fatal_bytes || bytes.find('\0') != bytes.npos ||
        bytes.find('\n') != bytes.size()-1 || bytes.substr(0, prefix.size()) != prefix) return false;
    bytes.remove_prefix(prefix.size());
    bytes.remove_suffix(1);
    const auto rank_at = bytes.find(rank_key);
    if (rank_at == bytes.npos) return false;
    const auto name = bytes.substr(0, rank_at);
    // Skip Err::Ok. A successful startup never writes a fatal report.
    if (std::find(std::begin(err_names) + 1, std::end(err_names), name) == std::end(err_names)) return false;

    bytes.remove_prefix(rank_at + rank_key.size());
    const auto flag_at = bytes.find(flag_key);
    if (flag_at == bytes.npos) return false;
    const auto ranks = bytes.substr(0, flag_at);
    if (ranks.empty() || ranks.front() == ',' || ranks.back() == ',' || ranks.find(",,") != ranks.npos ||
        ranks.find_first_not_of("0123456789,") != ranks.npos) return false;
    const auto flags = bytes.substr(flag_at + flag_key.size());
    return flags == "-" || (flags.size() > 2 && flags.substr(0, 2) == "0x" &&
                            flags.find_first_not_of("0123456789abcdefABCDEF", 2) == flags.npos);
}

// A malformed or repeated switch may still name an input. Check all file fields,
// including hard links and paths reached through symlinks, before modifying output.
bool aliases_artifact(const char* path, const struct stat* opened = nullptr) noexcept {
    const char* raw = std::getenv("DS41_RDP");
    if (!path || !*path || !raw) return false;
    struct stat target{};
    if (!opened && !::stat(path, &target)) opened = &target;
    std::string_view rest(raw);
    while (!rest.empty()) {
        const auto comma = rest.find(',');
        const auto field = rest.substr(0, comma);
        if (field.substr(0, 5) == "file=") {
            const auto input = field.substr(5);
            if (input == path) return true;
            if (opened && input.size() < PATH_MAX) {
                char name[PATH_MAX];
                std::memcpy(name, input.data(), input.size());
                name[input.size()] = 0;
                struct stat st{};
                if (!::stat(name, &st) && same_file(st, *opened)) return true;
            }
        }
        if (comma == std::string_view::npos) break;
        rest.remove_prefix(comma + 1);
    }
    return false;
}

// A clear never creates or unlinks a path. Both operations hold the same lock
// from the first read through the last mutation of the opened inode.
bool update_fatal_file(const char* path, std::string_view line) noexcept {
    if (!path || !*path || aliases_artifact(path)) return false;
    const int flags = O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK | O_NOCTTY;
    const int fd = ::open(path, flags | (line.empty() ? 0 : O_CREAT), 0600);
    if (fd < 0) return false;
    struct stat st{}, current{};
    char bytes[max_fatal_bytes + 1];
    bool ok = !::fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_nlink == 1 &&
              !::flock(fd, LOCK_EX | LOCK_NB) && !aliases_artifact(path, &st);
    if (ok) {
        const ssize_t n = ::pread(fd, bytes, sizeof(bytes), 0);
        ok = n >= 0 && !::lstat(path, &current) && same_file(st, current) && current.st_nlink == 1 &&
             current.st_size == n && is_valid_rdp_fatal_report({bytes, size_t(n)}) &&
             (n == 0 || !::ftruncate(fd, 0));
    }
    size_t pos = 0;
    while (ok && pos < line.size()) {
        const ssize_t n = ::pwrite(fd, line.data() + pos, line.size() - pos, off_t(pos));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        pos += size_t(n);
    }
    return ::close(fd) == 0 && ok && pos == line.size();
}
} // namespace

std::string fatal_line(Err err, const std::string& ranks, const std::string& flags) {
    return format_fatal_line(err, ranks, flags == "glp" ? "0x1" : flags == "tp3" ? "0x2" : "-");
}

bool write_fatal_file(const char* path, const std::string& line) noexcept {
    return !line.empty() && is_valid_rdp_fatal_report(line) && update_fatal_file(path, line);
}

bool write_synthetic(const std::string& path, const std::vector<Basis>& bases,
                     const std::vector<Hook>& hooks, const std::string& prov) {
    const std::string magic = "DSRDP001";
    Bytes b(magic.begin(), magic.end());
    put(b,1); put(b,kDim); put(b,kLayers); put(b,1);
    put(b,bases.size()); put(b,hooks.size()); put(b,prov.size());
    b.resize(128);
    for (const auto& basis : bases) {
        put(b,basis.k);
        for (float x : basis.q) put(b,bits(x));
    }
    for (const auto& h : hooks) {
        put(b,h.layer,2); put(b,h.part,2); put(b,h.basis); put(b,bits(h.s));
    }
    b.insert(b.end(), prov.begin(), prov.end());
    const auto tail = glp::sha256_bytes(b.data(),b.size());
    b.insert(b.end(), tail.begin(), tail.end());
    auto fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    const auto written = std::fwrite(b.data(), 1, b.size(), fp);
    return std::fclose(fp) == 0 && written == b.size();
}
} // namespace ds41::rdp

namespace ds41::rdp {
Err boot(const ds41_init_cfg_t& cfg, Backend backend, Switch& sw, File& file, GlpFile& glp) {
    std::string why;
    const char* round = std::getenv("DS41_RDP_ROUND");
    if (!parse_switch(std::getenv("DS41_RDP"), std::getenv("DS41_RDP_AUDIT"), &sw, &why) ||
        (round && std::strcmp(round,"bf16"))) return Err::BadSwitch;
    if (!sw.on) {
        if (!cfg.rank) std::fprintf(stderr,"rdp: off\n");
        return Err::Ok;
    }
    if ((cfg.glp_path && *cfg.glp_path) || tp::request_rejected(sw.on, &tp::TpFeaturePolicy::rdp, cfg.world_size))
        return Err::Conflict;
    if (backend == Backend::NoPack || aliases_artifact(std::getenv("DS41_FATAL_FILE")))
        return Err::BadSwitch;
    file = load(sw);
    if (file.err != Err::Ok) return file.err;
    to_glp_file(file,1.f,glp);
    if (cfg.rank) return Err::Ok;
    auto source = file.source;
    for (char& c : source) if (uint8_t(c) < 32 || c == 127) c = '?';
    std::fprintf(stderr,"rdp: on, file %.16s, eff %.16s, parts %s, hooks %d/%d (attn/ffn), allow {0,1}, source %s\nrdp: hooks",
                 glp.file_sha256_hex.c_str(), glp.effective_digest_hex.c_str(),
                 file.parts & 4 ? "attn+ffn" : "attn", file.n_attn, file.n_ffn, source.c_str());
    for (const auto& h : file.hooks)
        std::fprintf(stderr," L%d%c:%.4g",h.layer,h.part == 1 ? 'a' : 'f',h.s);
    std::fputc('\n',stderr);
    if (file.n_shared_dropped) std::fprintf(stderr,"rdp: dropped %d shared hooks\n",file.n_shared_dropped);
    double worst = 0;
    for (const auto& b : file.bases)
        for (int i = 0; i < b.k; ++i)
            for (int j = 0; j <= i; ++j) {
                double dot = 0;
                for (int d = 0; d < kDim; ++d) dot += double(b.q[i*kDim+d])*b.q[j*kDim+d];
                worst = std::max(worst,std::abs(dot - (i == j)));
            }
    if (worst > 1e-3) std::fprintf(stderr,"rdp: warning max|Q^T Q-I|=%.5g\n",worst);
    return Err::Ok;
}

void fill_info(const Switch& sw, const File& file, ds41_rdp_info_t& info) noexcept {
    info = {};
    if (!sw.on) return;
    info.rdp_on = 1;
    info.n_allow = 2;
    info.allow[1] = 1;
    std::memcpy(info.digest8,file.eff.data(),8);
    info.parts_mask = file.parts;
    info.n_attn = file.n_attn;
    info.n_ffn = file.n_ffn;
    info.audit = sw.audit;
    std::memcpy(info.file_sha8,file.file_sha.data(),8);
}

void report_failure(const ds41_init_cfg_t& cfg, Err err, const std::string& ranks) {
    if (cfg.rank) return;
    const bool tp3 = tp::request_rejected(true, &tp::TpFeaturePolicy::rdp, cfg.world_size);
    const char* flags = tp3 ? "tp3" : "glp";
    std::fputs(format_fatal_line(err, ranks, flags).c_str(), stderr);
    const char* path = std::getenv("DS41_FATAL_FILE");
    if (path && *path && !write_fatal_file(path, fatal_line(err, ranks, flags)))
        std::fputs("rdp: fatal file write failed\n", stderr);
}

void clear_fatal_file(uint32_t rank) noexcept {
    const char* path = std::getenv("DS41_FATAL_FILE");
    if (!rank) (void)update_fatal_file(path, {});
}
} // namespace ds41::rdp
