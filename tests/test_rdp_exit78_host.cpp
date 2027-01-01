#include "ds41_rdp.hpp"
#include <cassert>
#include <fcntl.h>
#include <fstream>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace ds41::rdp;

static std::string contents(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), {});
}

// Each process boots its own switch. Local socket pairs replace the four NICs.
static void test_asymmetric(ds41_init_cfg_t cfg, const std::string& path, const char* fatal,
                            int bad, bool shared_artifact = false) {
    cfg.world_size = 4;
    cfg.peers = "host-test";
    const auto saved_a = contents(path);
    const auto saved_b = contents(fatal);
    if (!shared_artifact) assert(!unlink(fatal));
    ds41::StartupAgreement all[4]{};
    int peers[4]{};
    pid_t children[4]{};
    for (int r = 0; r < 4; ++r) {
        int pair[2];
        assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, pair));
        children[r] = fork();
        assert(children[r] >= 0);
        if (!children[r]) {
            close(pair[0]);
            alarm(30);
            cfg.rank = r;
            std::string input = "file=" + path;
            if (shared_artifact) {
                if (r == bad) input = std::string("file=") + fatal;
                if (r == 0) setenv("DS41_FATAL_FILE", fatal, 1);
                else unsetenv("DS41_FATAL_FILE");
            } else if (r == bad) {
                input += ",bad_switch";
            }
            setenv("DS41_RDP", input.c_str(), 1);
            Switch sw;
            File f;
            ds41::GlpFile glp;
            const auto err = boot(cfg, Backend::Tp4, sw, f, glp);
            ds41::StartupAgreement local{};
            local.abi_version = cfg.abi_version;
            local.world_size = 4;
            local.max_slots = cfg.max_slots;
            local.kv_pool_tokens = 524288;
            local.max_graph_m = 64;
            if (err != Err::Ok) {
                record_boot_error(local, err);
            } else {
                assert(sw.on);
                local.flags = ds41::STARTUP_FLAG_GLP_ENABLED;
                local.settings = ds41::STARTUP_FLAG_RDP_ON;
                local.glp_digest_u64 = glp.cache_namespace_id;
            }
            const auto rc = startup_verdict(cfg, local, [&](const void* in, void* out, size_t n, uint32_t) {
                return n == sizeof(local) && write(pair[1], in, n) == ssize_t(n) &&
                       recv(pair[1], out, sizeof(all), MSG_WAITALL) == ssize_t(sizeof(all));
            });
            _exit(rc == DS41_ERR_CONFIG ? DS41_EX_CONFIG : 1);
        }
        close(pair[1]);
        peers[r] = pair[0];
    }
    for (int r = 0; r < 4; ++r)
        assert(recv(peers[r], &all[r], sizeof(all[r]), MSG_WAITALL) == ssize_t(sizeof(all[r])));
    std::string report;
    assert(!ds41::verify_cluster_agreement(all, 4, &report));
    if (shared_artifact) {
        std::string ranks;
        assert(classify_agreement(all, 4, &ranks) == Err::RanksDiffer && ranks == "2");
    } else {
        assert(report.find("rdp_err") != std::string::npos);
    }
    // Release rank zero last to prove other ranks never touch the fatal file.
    for (int r = 3; r >= 0; --r) {
        assert(write(peers[r], all, sizeof(all)) == ssize_t(sizeof(all)));
        close(peers[r]);
        int status = 0;
        assert(waitpid(children[r], &status, 0) == children[r] && WIFEXITED(status) && WEXITSTATUS(status) == 78);
        if (shared_artifact) {
            assert(contents(path) == saved_a && contents(fatal) == saved_b);
        } else if (r) assert(access(fatal, F_OK) != 0);
    }
    if (!shared_artifact)
        assert(contents(fatal) == "rdp_config_error err=bad_switch ranks=" + std::to_string(bad) + " flags=-\n");
}

static void test_fatal_paths(ds41_init_cfg_t cfg, const std::string& path, const char* fatal) {
    const auto saved = contents(path);
    const auto line = fatal_line(Err::BadSwitch, "0", "-");
    Switch sw;
    File f;
    ds41::GlpFile glp;
    assert(boot(cfg, Backend::NoPack, sw, f, glp) == Err::BadSwitch);
    assert(!write_fatal_file(path.c_str(), line));
    for (bool hard : {true, false}) {
        assert(!(hard ? link(path.c_str(), fatal) : symlink(path.c_str(), fatal)));
        assert(boot(cfg, Backend::Tp4, sw, f, glp) == Err::BadSwitch);
        assert(!write_fatal_file(fatal, line));
        clear_fatal_file(0);
        assert(contents(path) == saved && contents(fatal) == saved);
        assert(!unlink(fatal));
    }
    assert(!mkfifo(fatal, 0600));
    assert(!write_fatal_file(fatal, line));
    clear_fatal_file(0);
    assert(!unlink(fatal));
    const std::string prefix = "rdp_config_error err=bad_switch ranks=0 flags=0x";
    const auto limit = prefix + std::string(255 - prefix.size(), 'A') + "\n";
    for (const auto& unknown : std::vector<std::string>{
             "untouched rdp_config_error", "rdp_config_error_backup", "x",
             "rdp_config_error err=bad_switch ranks=0 flags=-\nExtra user note\n",
             "rdp_config_error err=unknown ranks=0 flags=-\n",
             "rdp_config_error err=bad_switch ranks=0,,1 flags=-\n",
             "rdp_config_error err=conflict ranks=0 flags=glp\n",
             prefix + "\n", prefix + "G\n", prefix + '1' + '\0' + "\n",
             line.substr(0, line.size()-1), limit.substr(0, 255) + "A\n"}) {
        std::ofstream(fatal, std::ios::binary) << unknown;
        assert(!write_fatal_file(fatal, line));
        assert(contents(fatal) == unknown);
        clear_fatal_file(0);
        assert(contents(fatal) == unknown);
    }
    std::ofstream(fatal) << limit;
    const int locked = open(fatal, O_RDWR);
    assert(locked >= 0 && !flock(locked, LOCK_EX | LOCK_NB));
    alarm(10);
    assert(!write_fatal_file(fatal, line));
    assert(contents(fatal) == limit);
    clear_fatal_file(0);
    assert(contents(fatal) == limit);
    alarm(0);
    assert(!close(locked));
    assert(write_fatal_file(fatal, line));
    const auto other = path + ".link";
    assert(!link(fatal, other.c_str()));
    assert(!write_fatal_file(fatal, fatal_line(Err::Conflict, "0", "glp")));
    clear_fatal_file(0);
    assert(contents(fatal) == line && !unlink(other.c_str()));
    assert(write_fatal_file(fatal, line));
    clear_fatal_file(2);
    assert(contents(fatal) == line);
    clear_fatal_file(0);
    assert(!access(fatal, F_OK) && contents(fatal).empty());
    assert(!unlink(fatal));
}

int main() {
    static_assert(sizeof(ds41_init_cfg_t) == 80 && alignof(ds41_init_cfg_t) == 8 && sizeof(ds41_rdp_info_t) == 80);
    char name[] = "/tmp/ds41-exit-XXXXXX";
    const int fd = mkstemp(name);
    assert(fd >= 0 && !close(fd));
    unsetenv("DS41_RDP_AUDIT");
    unsetenv("DS41_RDP_ROUND");
    setenv("DS41_FATAL_FILE",name,1);
    ds41_init_cfg_t cfg{};
    cfg.abi_version = DS41_ABI_VERSION;
    cfg.max_slots = 1;
    cfg.world_size = 1;
    auto run = [&](const char* env, const char* expected) {
        const pid_t pid = fork();
        assert(pid >= 0);
        if (!pid) {
            setenv("DS41_RDP",env,1);
            ds41_engine_t* engine = nullptr;
            const auto rc = ds41_engine_create(&cfg,&engine);
            _exit(rc == DS41_ERR_CONFIG && !engine ? DS41_EX_CONFIG : 1);
        }
        int status = 0;
        assert(waitpid(pid,&status,0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 78);
        assert(contents(name) == expected);
    };
    run("file=/nonexistent","rdp_config_error err=file_unreadable ranks=0 flags=-\n");
    cfg.glp_path = "/missing-glp";
    run("file=/nonexistent","rdp_config_error err=conflict ranks=0 flags=0x1\n");
    cfg.glp_path = nullptr;
    cfg.world_size = 3;
    run("file=/nonexistent","rdp_config_error err=conflict ranks=0 flags=0x2\n");
    cfg.world_size = 1;
    run("file=secret,token=hidden","rdp_config_error err=bad_switch ranks=0 flags=-\n");
    setenv("DS41_RDP_ROUND","fp32",1);
    run("file=/nonexistent","rdp_config_error err=bad_switch ranks=0 flags=-\n");
    unsetenv("DS41_RDP_ROUND");

    Basis b{1,std::vector<float>(kDim)};
    b.q[1] = 1;
    const auto path = std::string(name)+".dsrdp";
    assert(write_synthetic(path,{b},{{39,2,0,1},{0,1,0,1}},""));
    for (int bad : {0, 2}) test_asymmetric(cfg, path, name, bad);
    const auto peer = std::string(name) + ".peer.dsrdp";
    assert(write_synthetic(peer,{b},{{0,1,0,2}},""));
    test_asymmetric(cfg, path, peer.c_str(), 2, true);
    assert(!unlink(peer.c_str()));
    setenv("DS41_RDP",("file="+path+",audit=1").c_str(),1);
    ds41_engine_t* e = nullptr;
    assert(ds41_engine_create(&cfg,&e) == DS41_OK && !access(name,F_OK) && contents(name).empty());
    assert(!unlink(name));
    ds41_engine_info_t info{};
    assert(ds41_engine_info(e,&info) == DS41_OK && (info.capabilities & DS41_CAP_RDP));
    assert(info.glp_hook_point == DS41_GLP_HOOK_RDP_ATTN_FFN && info.glp_steered_layers == 2);
    ds41_rdp_info_t ri{};
    assert(ds41_engine_rdp_info(e,&ri) == DS41_OK && ri.rdp_on && ri.n_allow == 2 && ri.allow[1] == 1);
    assert(ri.parts_mask == 6 && ri.n_attn == 1 && ri.n_ffn == 1 && ri.audit);
    assert(request_flags(true,0) == DS41_REQ_FLAG_GLP_DISABLE && request_flags(false,0) == 0);
    ds41_engine_destroy(e);
    test_fatal_paths(cfg, path, name);
    assert(!unlink(path.c_str()));
    puts("PASS test_rdp_exit78_host (5 local refusals, 3 four-rank refusals, mock startup, fatal paths)");
}
