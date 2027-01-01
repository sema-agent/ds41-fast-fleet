#include "ds41_rdp.hpp"
#include <cassert>
#include <climits>
#include <random>

using namespace ds41::rdp;

// Independent device simulation: keep the full register file and run all
// 32 lanes of each XOR shuffle, including lanes other than lane zero.
static void simulate(const float* x, const float* q, int k, float a, float* y) {
    float reg[256][20], dot[256][4]{}, next[256][4], c[4]{};
    for (int t = 0; t < 256; ++t)
        for (int m = 0; m < 20; ++m) {
            const int i = t + 256*m;
            reg[t][m] = x[i];
            for (int j = 0; j < k; ++j)
                dot[t][j] = std::fmaf(q[kDim*j+i], reg[t][m], dot[t][j]);
        }
    for (int d : {16,8,4,2,1}) {
        for (int t = 0; t < 256; ++t)
            for (int j = 0; j < 4; ++j) next[t][j] = dot[t][j]+dot[t^d][j];
        std::memcpy(dot,next,sizeof dot);
    }
    for (int j = 0; j < k; ++j) {
        c[j] = dot[0][j];
        for (int t = 32; t < 256; t += 32) c[j] += dot[t][j];
    }
    for (int t = 0; t < 256; ++t)
        for (int m = 0; m < 20; ++m) {
            const int i = t + 256*m;
            float v = q[i]*c[0];
            for (int j = 1; j < k; ++j) v = std::fmaf(q[j*kDim+i],c[j],v);
            y[i] = std::fmaf(-a,v,reg[t][m]);
        }
}

static void test_invalid_k() {
    for (int k : {-1, 0, kMaxK + 1, 1000000}) {
        // Invalid k must be rejected even before the first conversion or load.
        assert(!project_row_ref(nullptr, nullptr, k, 1, nullptr));
        assert(!project_row_bf16_ref(nullptr, nullptr, k, 1));
        assert(!project_row_f32canon_ref(nullptr, nullptr, k, 1));
    }
}

static void test_math() {
    std::mt19937 rng(41022);
    std::vector<float> q(4*kDim);
    for (auto& v : q) v = (int(rng()%2049)-1024)*0x1p-15f;
    std::vector<uint16_t> golden;
    for (int r = 0; r < 64; ++r) {
        float x[kDim], xhat[kDim], ref[kDim], expected[kDim], f[kDim];
        for (auto& v : x) v = (int(rng()%65537)-32768)*0x1p-14f;
        const uint32_t edge[]{0, 0x80000000, 1, 0x80000001, 0x10000, 0x80010000, 0x3f808000,
                              0x3f818000, 0x3fff8000, 0xbfff7fff, 0x7fffff};
        std::memcpy(x,edge,sizeof edge);
        for (int i = 0; i < kDim; ++i) xhat[i] = ds41::bf16_to_f32_cpu(ds41::f32_to_bf16_rn_cpu(x[i]));
        for (int k = 1; k <= 4; ++k) {
            const float a = 1.375f;
            simulate(xhat,q.data(),k,a,expected);
            project_row_ref(xhat,q.data(),k,a,ref);
            assert(!std::memcmp(expected,ref,sizeof ref));
            uint16_t b[kDim];
            for (int i = 0; i < kDim; ++i) b[i] = ds41::f32_to_bf16_rn_cpu(x[i]);
            project_row_bf16_ref(b,q.data(),k,a);
            for (auto input : {x,xhat}) {
                std::memcpy(f,input,sizeof f);
                project_row_f32canon_ref(f,q.data(),k,a);
                for (int i = 0; i < kDim; ++i) {
                    assert(b[i] == ds41::f32_to_bf16_rn_cpu(expected[i]));
                    const float exact = ds41::bf16_to_f32_cpu(b[i]);
                    assert(!std::memcmp(&exact,&f[i],4));
                }
            }
            if (!r) golden.insert(golden.end(),b,b+kDim);
            project_row_ref(xhat,q.data(),k,0,ref);
            simulate(xhat,q.data(),k,0,expected);
            assert(!std::memcmp(ref,expected,sizeof ref));
            for (int i = 0; i < kDim; ++i) assert(ref[i] == xhat[i]);
        }
    }
    const auto sha = ds41::glp::sha256_to_hex(ds41::glp::sha256_bytes(
        reinterpret_cast<const uint8_t*>(golden.data()), golden.size()*2));
    std::fprintf(stderr,"RDP golden %s\n",sha.c_str());
    assert(sha == "dfc81a983300a9d558fd9e822de14cd15a37c0849d0f33dc22059867e095e723");
    // Disjoint unit vectors with 1024 equal entries each.
    std::fill(q.begin(),q.end(),0);
    float row[kDim];
    for (int i = 0; i < kDim; ++i) row[i] = float(i%127)/128;
    for (int j = 0; j < 4; ++j)
        for (int i = j*1024; i < (j+1)*1024; ++i) q[j*kDim+i] = 1.f/32;
    project_row_f32canon_ref(row,q.data(),4,1);
    for (int j = 0; j < 4; ++j) {
        double residual = 0;
        for (int i = 0; i < kDim; ++i) residual += row[i]*q[j*kDim+i];
        assert(std::abs(residual) < 32./1024);
    }
}

static void test_audit() {
    static_assert(valid_audit_span(1, 3, 4) && valid_audit_span(4, 0, 4));
    static_assert(!valid_audit_span(-1, 2, 4) && !valid_audit_span(0, -1, 4));
    static_assert(!valid_audit_span(1, INT_MAX, INT_MAX) && !valid_audit_span(0, 5, 4));
    uint32_t want[3];
    audit_want(1,40,[](int l,int p){return l == 0 || l == 16 || (l == 39 && p == 2);},want);
    assert(!want[0] && want[1] == 3 && want[2] == 0x8000);
    const uint32_t rec[][4]{{5,0,3,0x8000},{5,0,1,0x8000},{5,1,0,0},{4,1,0,0},{4,0,3,0x8000}};
    const float lambda[]{1,1,0,0,1};
    uint64_t checked = 0;
    int reports = 0;
    const int errors = audit_compare(&rec[0][0],5,5,want,lambda,&checked,
        [&](int row,int word,uint32_t got,uint32_t expected) {
            assert(row == 1 || row == 2 || row == 4);
            assert(word < 2 && got != expected);
            ++reports;
        });
    assert(errors == 3 && checked == 5 && reports == 3);

    // A stale epoch is clean, a fresh write even on the last KV-only row is an error.
    const auto plan = audit_query_plan(3, 0, true);
    assert(plan.rows == 3 && !plan.steered);
    const float kv_lambda[3]{};
    uint32_t kv[3*kAuditStride]{4, 1};
    checked = 0;
    auto compare_kv = [&] {
        return audit_compare(kv, plan.rows, 5, want, kv_lambda, &checked,
            [](int row, int word, uint32_t got, uint32_t expected) {
                assert(row == 2 && word == 2 && got == 0x8000 && !expected);
            });
    };
    assert(compare_kv() == 0 && checked == 3);
    kv[8] = 5;
    kv[11] = 0x8000;
    assert(compare_kv() == 1 && checked == 6);
}

int main() {
    test_invalid_k();
    test_math();
    test_audit();
    puts("PASS test_rdp_math_host (256 rows, 4 ranks, 2 canonical buffers, audit)");
}
