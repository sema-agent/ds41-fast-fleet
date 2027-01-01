#include "ds41_rdp.hpp"
#include "ds41_dual_glp.hpp"
#include <cassert>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

using namespace ds41::rdp;
using ds41::glp::sha256_bytes;
using ds41::glp::sha256_to_hex;
using Bytes = std::vector<uint8_t>;

static void test_switch_and_identity() {
    Switch sw;
    std::string why;
    assert(parse_switch(nullptr,"1",&sw,&why) && !sw.on);
    assert(parse_switch("file=a=b,parts=attn+ffn,audit=0,allow=0:1","1",&sw,&why));
    assert(sw.on && sw.parts == 6 && sw.audit && sw.file == "a=b");
    assert(parse_switch("audit=1,file=x,parts=attn",nullptr,&sw,&why) && sw.parts == 2 && sw.audit);
    for (auto s : {"unknown=x,file=x","file=x,file=y","file=x,parts=ffn","allow=0:1:2,file=x",
                   "file=x,audit=2","parts=attn","file=","file=x,","file=x,audit=1,audit=0"})
        assert(!parse_switch(s,nullptr,&sw,&why) && !why.empty());
    std::array<uint8_t,32> eff{0xc3,0x8c,0x36,0xd9,0x28,0xba,0x7e,0x95};
    const auto ns = ident(eff,1);
    assert(ns == 0x7f78b03ab3de546cULL && !ident(eff,-0.f));
    using ds41::dual_glp::resolve_request_glp;
    const auto off = resolve_request_glp(DS41_REQ_FLAG_GLP_DISABLE,true,true,ns);
    const auto on = resolve_request_glp(DS41_REQ_FLAG_GLP_ENABLE,true,true,ns);
    assert(off.valid && !off.glp_active && !off.cache_namespace_id);
    assert(on.valid && on.glp_active && on.cache_namespace_id == ns);
    float val;
    const char* code;
    for (double x : {0.,-0.,1.,1.+5e-7,-1e-6,1e-6,0.999999,1.000001}) {
        assert(normalize_lambda(true,x,&val,&code) && !code && !std::signbit(val));
        assert(val == (x > .5 ? 1 : 0));
    }
    for (double x : {.5,2.,-0.000001001,0.000001001,0.999998999,1.000001001}) assert(!normalize_lambda(true,x,&val,&code) && !strcmp(code,"rdp_lambda_not_allowed"));
    for (double x : {NAN,INFINITY}) assert(!normalize_lambda(false,x,&val,&code) && !strcmp(code,"rdp_lambda_invalid"));
    assert(!normalize_lambda(false,1,&val,&code) && !strcmp(code,"rdp_disabled"));
    using ds41::GlpHookPoint;
    for (auto h : {GlpHookPoint::RdpAttn,GlpHookPoint::RdpAttnFfn,GlpHookPoint::PostLayerResidual}) {
        assert(glp_layer_blocks_pingpong(true,h,true) == (h != GlpHookPoint::RdpAttn));
        assert(glp_layer_blocks_pingpong(true,h,false));
        assert(!glp_layer_blocks_pingpong(false,h,false));
    }
}

static void test_agreement() {
    ds41::StartupAgreement ranks[4]{};
    std::string csv;
    for (auto& r : ranks) {
        r.abi_version = DS41_ABI_VERSION;
        r.world_size = 4;
        r.max_slots = 16;
        r.kv_pool_tokens = 524288;
        r.max_graph_m = 64;
        r.settings = ds41::STARTUP_SETTING_DENSE_RAW | ds41::STARTUP_FLAG_RDP_ON;
        r.flags = ds41::STARTUP_FLAG_GLP_ENABLED;
        r.glp_digest_u64 = 42;
    }
    auto verdict = [&]{return classify_agreement(ranks,4,&csv);};
    assert(verdict() == Err::Ok && csv.empty());
    std::string report;
    assert(ds41::verify_cluster_agreement(ranks,4,&report));
    ranks[2].settings |= ds41::STARTUP_RDP_AUDIT;
    assert(!ds41::verify_cluster_agreement(ranks,4,&report));
    assert(report.find("glp_enabled|rdp_on|rdp_audit") != std::string::npos);
    assert(report.find("diff=[rdp_audit]") != std::string::npos);
    assert(verdict() == Err::RanksDiffer && csv == "2");
    ranks[2].settings = ds41::STARTUP_SETTING_DENSE_RAW | ds41::STARTUP_FLAG_RDP_ERR;
    ranks[2].glp_digest_u64 = uint64_t(Err::BadFormat);
    assert(verdict() == Err::BadFormat && csv == "2");
    ranks[3].settings = ds41::STARTUP_SETTING_DENSE_RAW | ds41::STARTUP_FLAG_RDP_ERR;
    ranks[3].glp_digest_u64 = uint64_t(Err::NoHooks);
    assert(verdict() == Err::BadFormat && csv == "2,3");
    ranks[2] = ranks[3] = ranks[0];
    ranks[1].glp_digest_u64 = ranks[3].glp_digest_u64 = 43;
    assert(verdict() == Err::RanksDiffer && csv == "1,3");
    ranks[1] = ranks[3] = ranks[0];
    ranks[0].settings = ds41::STARTUP_SETTING_DENSE_RAW;
    assert(verdict() == Err::RanksDiffer && csv == "1,2,3");
    for (auto& r : ranks) {
        r.settings = ds41::STARTUP_SETTING_DENSE_RAW | ds41::STARTUP_FLAG_RDP_ERR;
        r.flags = 0;
        r.glp_digest_u64 = uint64_t(Err::FileUnreadable);
    }
    assert(ds41::verify_cluster_agreement(ranks,4,&report));
    assert(verdict() == Err::FileUnreadable && csv == "0,1,2,3");
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < i; ++j) {
            auto fold = [](int v) {
                return ds41::fold_rdp_startup_agreement(123, (v & 1) ? 6 : 2, v & 2, v & 4, v & 8);
            };
            assert(fold(i) != fold(j));
        }
    assert(fatal_line(Err::Conflict,"0\n/path","token") == "rdp_config_error err=conflict ranks=- flags=-\n");
    int i = 1;
    for (auto name : {"bad_switch","file_unreadable","bad_format","tail_sha_mismatch","not_finite",
                      "duplicate_entry","shared_parts","no_hooks","ranks_differ","conflict"})
        assert(!strcmp(err_name(Err(i++)),name));
}

static void test_file() {
    char dir[] = "/tmp/ds41-rdp-XXXXXX";
    assert(mkdtemp(dir));
    const auto path = std::string(dir)+"/file";
    Switch sw{true,path};
    Basis basis{2,std::vector<float>(2*kDim)};
    basis.q[0] = basis.q[kDim+1] = 1;
    std::vector<Hook> hooks;
    for (int l = 31; l >= 0; --l) hooks.push_back({uint16_t(l),1,0,1+l/32.f});
    auto write = [&](const std::vector<Hook>& h){
        assert(write_synthetic(path,{basis},h,R"({"source_repo": "test"})"));
        return load(sw);
    };
    auto f = write(hooks);
    assert(f.err == Err::Ok && f.n_attn == 32 && !f.n_ffn && f.source == "test" && f.parts == 2);
    std::ifstream stream(path,std::ios::binary);
    Bytes bytes((std::istreambuf_iterator<char>(stream)),{});
    const auto hash = sha256_bytes(bytes.data(),bytes.size());
    assert(hash == f.file_sha);
    std::string digest("DSRDP-EFF-1");
    digest.append(reinterpret_cast<const char*>(hash.data()),32);
    digest.append("\x02\0\0\0",4);
    for (int i = 0; i < 32; ++i) {
        assert(f.hooks.at(i).layer == i && f.hooks[i].s == 1+i/32.f);
        const char* entry = reinterpret_cast<const char*>(bytes.data()+132+kDim*8+(31-i)*12);
        digest.append(entry,3).append(entry+4,2).append(entry+8,4);
    }
    assert(sha256_bytes(reinterpret_cast<const uint8_t*>(digest.data()),digest.size()) == f.eff);
    ds41::GlpFile g;
    to_glp_file(f,1,g);
    assert(g.enabled && g.layers.empty() && g.cache_namespace_id == ident(f.eff,1));
    assert(g.cache_namespace_tag == "rdp-"+sha256_to_hex(f.eff).substr(0,16));
    auto damaged = [&](size_t pos,uint32_t x,Err expected,bool fix=true){
        auto b = bytes;
        memcpy(b.data()+pos,&x,4);
        if (fix) memcpy(b.data()+b.size()-32,sha256_bytes(b.data(),b.size()-32).data(),32);
        assert(check(b.data(),b.size(),0).err == expected);
    };
    damaged(0,0,Err::BadFormat,false);
    damaged(12,5119,Err::TailShaMismatch,false);
    damaged(12,5119,Err::BadFormat);
    damaged(36,1,Err::BadFormat);
    damaged(128,5,Err::BadFormat);
    damaged(132,0x7fc00000,Err::NotFinite);
    damaged(132+8*kDim+8,0x7f800000,Err::NotFinite);
    damaged(132+8*kDim,0x01010000,Err::BadFormat);
    damaged(32,0,Err::BadFormat);
    assert(check(bytes.data(),159,0).err == Err::BadFormat);
    bytes.back() ^= 1;
    assert(check(bytes.data(),bytes.size(),0).err == Err::TailShaMismatch);
    bytes.resize(170);
    memcpy(bytes.data()+138,sha256_bytes(bytes.data(),138).data(),32);
    assert(check(bytes.data(),bytes.size(),0).err == Err::BadFormat);
    assert(write({{2,1,0,1},{2,1,0,2}}).err == Err::DuplicateEntry);
    assert(write({{2,1,0,0},{2,1,0,2}}).err == Err::DuplicateEntry);
    assert(write({{2,1,0,-0.f}}).err == Err::NoHooks);
    assert(write({{2,3,0,1},{2,1,0,1}}).err == Err::SharedParts);
    sw.parts = 2;
    assert(load(sw).n_shared_dropped == 1);
    assert(write({{1,2,0,1}}).err == Err::NoHooks);
    f = write({{3,2,0,1},{3,1,0,1},{4,1,0,0}});
    sw.parts = 0;
    const auto both = load(sw);
    assert(f.hooks.size() == 1 && both.hooks.size() == 2 && both.hooks[0].part == 1 && f.eff != both.eff);
    assert(!truncate(path.c_str(),65<<20) && load(sw).err == Err::BadFormat);
    assert(!unlink(path.c_str()) && !mkfifo(path.c_str(),0600));
    assert(load(sw).err == Err::FileUnreadable);
    assert(!unlink(path.c_str()));
    sw.file = dir;
    assert(load(sw).err == Err::FileUnreadable);
    assert(!rmdir(dir));
}

static void golden() {
    const char* path = std::getenv("DS41_RDP_GOLDEN");
    if (!path || !*path) { puts("SKIP DS41_RDP_GOLDEN"); return; }
    const auto f = load(Switch{true,path});
    assert(f.err == Err::Ok && f.n_attn == 32 && !f.n_ffn);
    assert(sha256_to_hex(f.file_sha).substr(0,16) == "6522d55b0e584567");
    assert(sha256_to_hex(f.eff).substr(0,16) == "c38c36d928ba7e95");
    for (const auto& b : f.bases) assert(b.k == 2);
    std::string line;
    for (int i = 0; i < 32; ++i) {
        assert(f.hooks[i].layer == i);
        char s[48];
        snprintf(s,sizeof s," L%da:%.4g",i,f.hooks[i].s);
        line += s;
    }
    assert(line == " L0a:1.04 L1a:1.227 L2a:1.414 L3a:1.602 L4a:1.789 L5a:1.976 L6a:2.163 L7a:2.35"
                   " L8a:2.537 L9a:2.725 L10a:2.912 L11a:3.099 L12a:3.286 L13a:3.473 L14a:3.66 L15a:3.847"
                   " L16a:3.858 L17a:3.671 L18a:3.483 L19a:3.296 L20a:3.109 L21a:2.922 L22a:2.735 L23a:2.548"
                   " L24a:2.361 L25a:2.173 L26a:1.986 L27a:1.799 L28a:1.612 L29a:1.425 L30a:1.238 L31a:1.05");
}

int main() {
    test_switch_and_identity();
    test_agreement();
    test_file();
    golden();
    puts("PASS test_rdp_loader_host");
}
