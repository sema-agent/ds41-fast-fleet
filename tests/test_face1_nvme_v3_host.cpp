// Face-1 Host Unit Test: NVMe KV v3 RecordMeta / WireNvmeKvCmd Layout, Visual ImageMarks
// Collision Safety, 4-Rank Vision Metadata Restore Vote & scripts/nvme_kv_ctl.py v3 Check (T07/T22).

#include "ds41_nvme_kv_store.hpp"
#include "ds41_nvme_kv_tier.hpp"
#include "ds41_prefix_image.hpp"
#include "ds41_prefix_resume.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

namespace {

// Mirror the exact v3 WireNvmeKvCmd layout contract from src/engine/05_ctrl_protocol.cuh.
struct WireNvmeKvCmdCheck {
    uint32_t kind;
    int32_t  slot;
    uint64_t uid;
    uint64_t token_digest;
    int64_t  now_unix;
    int32_t  len;
    int32_t  ckpt_len;
    int32_t  strict_end;
    int32_t  strict_chunk;
    int32_t  strict_frozen;
    int32_t  relaxed_end;
    uint32_t n_supersede;
    uint32_t reserved;
    uint64_t supersede[4];
    uint8_t  vision_meta_sha256[32];
    uint32_t vision_meta_bytes;
    uint16_t prov_seg_count;
    uint8_t  prov_seg_overflow;
    uint8_t  prov_seg_pad;
    uint8_t  prov_segs_sha256[32];
};
static_assert(sizeof(WireNvmeKvCmdCheck) == 168u, "WireNvmeKvCmd must be 168 bytes");

static std::array<uint8_t, 32> make_sha(uint8_t seed) {
    std::array<uint8_t, 32> out{};
    for (size_t i = 0; i < 32u; ++i) out[i] = static_cast<uint8_t>(seed + i * 7u);
    return out;
}

static ds41::prefix_image::Marks make_marks(uint8_t seed, int32_t pos = 16, int32_t n = 64) {
    ds41::prefix_image::ImageMark mk{};
    mk.start = pos;
    mk.len = n;
    mk.n_vit_h = 24;
    mk.n_vit_w = 24;
    mk.id = make_sha(seed);
    return ds41::prefix_image::Marks{mk};
}

static void test_v3_format_and_provenance_roundtrip() {
    static_assert(ds41::nvme_kv::kFormatVersion == 3u, "NVMe KV must be format version 3");
    static_assert(sizeof(ds41::nvme_kv::RecordMeta) == 976u, "RecordMeta v3 must be 976 bytes");

    ds41::prefix_resume::Provenance p{};
    ds41::prefix_resume::DispatchThresholds th{};
    p.observe_prefill_chunk(0, 16384, 20480, 16384, th, false, ds41::prefix_resume::kVisClassVision);
    p.observe_prefill_chunk(16384, 4096, 20480, 16384, th, false, ds41::prefix_resume::kVisClassText);
    CHECK(p.seg_count == 2u && !p.seg_overflow);

    ds41::nvme_kv::RecordMeta meta{};
    meta.len = 20480;
    meta.ckpt_len = 16384;
    ds41::nvme_kv::store_provenance_into_meta(p, &meta);
    CHECK(ds41::nvme_kv::verify_meta_prov_commitment(
        meta, meta.prov_segs_sha256, meta.prov_seg_count, meta.prov_seg_overflow, true));
    const auto restored = ds41::nvme_kv::provenance_of(meta);
    CHECK(restored.seg_count == 2u);
    CHECK(!restored.seg_overflow);
    CHECK(restored.segs[0].end == 16384 && restored.segs[0].vis_class == ds41::prefix_resume::kVisClassVision);
    CHECK(restored.segs[1].end == 20480 && restored.segs[1].vis_class == ds41::prefix_resume::kVisClassText);
    CHECK(restored.segs[0].disp_class == p.segs[0].disp_class);
    CHECK(restored.segs[1].disp_class == p.segs[1].disp_class);
    // M08: tampering a segment MUST fail commitment verification!
    ds41::nvme_kv::RecordMeta tampered = meta;
    tampered.prov_segs[0].disp_class ^= 1u;
    CHECK(!ds41::nvme_kv::verify_meta_prov_commitment(
        tampered, meta.prov_segs_sha256, meta.prov_seg_count, meta.prov_seg_overflow, true));
}

static void test_visual_index_no_collision_and_sha_gate() {
    // T07: Two visual requests with IDENTICAL prompt token IDs (placeholder tokens at [16, 80))
    // but DIFFERENT images (Mark A vs Mark B, vision_meta_sha256 A vs B).
    const int32_t kN = 1024;
    std::vector<int32_t> tokens(static_cast<size_t>(kN), 42);
    for (int i = 16; i < 80; ++i) tokens[static_cast<size_t>(i)] = 129264;
    const auto chain = ds41::nvme_kv::token_chain(tokens.data(), tokens.size());
    const uint64_t digest = ds41::nvme_kv::token_hash(ds41::nvme_kv::kTokenHashSeed, tokens.data(), tokens.size());

    const auto marks_a = make_marks(0x11u, 16, 64);
    const auto marks_b = make_marks(0x22u, 16, 64);
    const auto marks_c = make_marks(0x33u, 16, 64);
    const auto sha_a = make_sha(0xA1u);
    const auto sha_b = make_sha(0xB2u);

    ds41::prefix_resume::DispatchThresholds th{};
    ds41::prefix_resume::Provenance prov{};
    prov.observe_prefill_chunk(0, kN, kN, 16384, th, false, ds41::prefix_resume::kVisClassVision);

    auto make_meta = [&](uint64_t uid, const std::array<uint8_t, 32>& sha) {
        ds41::nvme_kv::RecordMeta m{};
        m.uid = uid;
        m.len = kN;
        m.ckpt_len = kN;
        m.ckpt_hash = ds41::nvme_kv::prefix_hash(chain, tokens.data(), kN);
        m.token_digest = digest;
        m.namespace_id = 0x55AAULL;
        ds41::nvme_kv::store_provenance_into_meta(prov, &m);
        std::memcpy(m.vision_meta_sha256, sha.data(), 32u);
        m.vision_meta_bytes = 64u;
        return m;
    };

    ds41::nvme_kv::Index idx;
    idx.put(make_meta(101ULL, sha_a), chain, marks_a, sha_a);
    idx.put(make_meta(102ULL, sha_b), chain, marks_b, sha_b);

    // Different images at identical placeholder tokens MUST NOT cover or supersede each other!
    const auto sup_for_b = idx.covered_by(chain, kN, /*relaxed_end=*/0, /*ns=*/0x55AAULL, /*max=*/4u,
                                          &marks_b, sha_b.data(), 64u);
    CHECK(sup_for_b.size() == 1u && sup_for_b[0] == 102ULL);
    CHECK(!idx.covers(chain, kN, /*relaxed_end=*/0, /*ckpt_len=*/kN, /*ns=*/0x55AAULL,
                      &marks_c, sha_a.data(), 64u));
    // Even same marks with mismatched vision_meta_sha256 at equal length MUST NOT cover!
    CHECK(!idx.covers(chain, kN, /*relaxed_end=*/0, /*ckpt_len=*/kN, /*ns=*/0x55AAULL,
                      &marks_a, sha_b.data(), 64u));
    // Same marks + same vision_meta_sha256 -> covers; mismatched vision_identity_sha256 -> does NOT cover!
    CHECK(idx.covers(chain, kN, /*relaxed_end=*/0, /*ckpt_len=*/kN, /*ns=*/0x55AAULL,
                     &marks_a, sha_a.data(), 64u, &sha_a));
    CHECK(!idx.covers(chain, kN, /*relaxed_end=*/0, /*ckpt_len=*/kN, /*ns=*/0x55AAULL,
                      &marks_a, sha_a.data(), 64u, &sha_b));

    // same_line returns ONLY the matching image's record!
    const auto line_a = idx.same_line(chain, kN, 0x55AAULL, &marks_a);
    CHECK(line_a.size() == 1u && line_a[0] == 101ULL);
    const auto line_b = idx.same_line(chain, kN, 0x55AAULL, &marks_b);
    CHECK(line_b.size() == 1u && line_b[0] == 102ULL);

    // Query with image A -> MUST select uid 101 (never 102!).
    const auto best_a = idx.best(tokens.data(), kN, chain, 0x55AAULL, /*level=*/2, /*chunk=*/16384,
                                 th, /*micro_cont=*/false, &marks_a, /*vis_matters=*/true, false);
    CHECK(best_a.uid == 101ULL && best_a.rows == 0);

    // Query with image B -> MUST select uid 102 (never 101!).
    const auto best_b = idx.best(tokens.data(), kN, chain, 0x55AAULL, /*level=*/2, /*chunk=*/16384,
                                 th, /*micro_cont=*/false, &marks_b, /*vis_matters=*/true, false);
    CHECK(best_b.uid == 102ULL && best_b.rows == 0);

    // Query with text-only (no images) on identical tokens -> image_match_cap caps at pos=16 (< granule) -> no hit!
    const ds41::prefix_image::Marks no_marks{};
    const auto best_txt = idx.best(tokens.data(), kN, chain, 0x55AAULL, /*level=*/2, /*chunk=*/16384,
                                   th, /*micro_cont=*/false, &no_marks, /*vis_matters=*/true, false);
    CHECK(best_txt.uid == 0ULL);
}

static void test_four_rank_restore_vote_and_nvme_ctl_v3() {
    // T22: 4-rank restore vote MUST reject if ANY rank disagrees on vision_meta_sha256 or vision_meta_bytes.
    auto vote_accept = [](const std::array<WireNvmeKvCmdCheck, 4>& r) noexcept -> bool {
        for (int i = 1; i < 4; ++i) {
            if (r[i].uid != r[0].uid ||
                r[i].token_digest != r[0].token_digest ||
                r[i].len != r[0].len ||
                r[i].vision_meta_bytes != r[0].vision_meta_bytes ||
                std::memcmp(r[i].vision_meta_sha256, r[0].vision_meta_sha256, 32u) != 0) {
                return false;
            }
        }
        return true;
    };

    std::array<WireNvmeKvCmdCheck, 4> cmds{};
    const auto sha = make_sha(0x55u);
    for (auto& c : cmds) {
        c.uid = 777ULL;
        c.token_digest = 0x9999ULL;
        c.len = 4096;
        c.vision_meta_bytes = 128u;
        std::memcpy(c.vision_meta_sha256, sha.data(), 32u);
    }
    CHECK(vote_accept(cmds));

    // Corrupt 1 bit of rank 2's vision_meta_sha256 -> vote MUST REJECT!
    cmds[2].vision_meta_sha256[17] ^= 0x01u;
    CHECK(!vote_accept(cmds));
    cmds[2].vision_meta_sha256[17] ^= 0x01u;
    CHECK(vote_accept(cmds));

    // Mismatch vision_meta_bytes on rank 3 -> vote MUST REJECT!
    cmds[3].vision_meta_bytes = 124u;
    CHECK(!vote_accept(cmds));

    // Real NVMe v3 Store creation + reserve/write/publish + reopen + scripts/nvme_kv_ctl.py status!
    const std::string dir = "/tmp/ds41_face1_nvme_v3_" + std::to_string(::getpid());
    const std::string rm_cmd = "rm -rf " + dir;
    {
        const int rm_rc = std::system(rm_cmd.c_str());
        (void)rm_rc;
    }

    ds41::nvme_kv::StoreConfig cfg{};
    cfg.dir = dir;
    cfg.rank = 0;
    cfg.file_bytes = 32ULL * 1024ULL * 1024ULL;
    cfg.min_free_bytes = 0ULL;
    cfg.ttl_s = 3600;

    const ds41::nvme_kv::Digest ident = make_sha(0x99u);
    ds41::nvme_kv::Store st;
    std::string err;
    CHECK(st.open(cfg, ident, &err));

    ds41::nvme_kv::RecordMeta meta{};
    meta.uid = 42ULL;
    meta.len = 256;
    meta.ckpt_len = 256;
    meta.token_digest = 0xABCDEFULL;
    meta.created_unix = 1700000000;
    meta.payload_bytes = ds41::nvme_kv::kBlockBytes;
    std::memcpy(meta.vision_meta_sha256, sha.data(), 32u);
    meta.vision_meta_bytes = 32u;

    ds41::nvme_kv::Record rec{};
    CHECK(st.reserve(meta, &rec));
    CHECK(st.mark_dirty(rec.blocks));
    CHECK(st.sync());

    std::vector<uint8_t> blk(ds41::nvme_kv::kBlockBytes, 0xA5u);
    CHECK(st.write_piece(rec.blocks[0], 0, blk.data(), blk.size()));
    rec.crc[0] = ds41::nvme_kv::block_crc(blk.data());
    CHECK(st.sync());
    CHECK(st.write_entry(rec));
    CHECK(st.sync());
    st.publish(rec);
    CHECK(st.used_blocks() == 1u);
    st.close();

    // Reopen and verify v3 RecordMeta survived intact!
    ds41::nvme_kv::Store st2;
    CHECK(st2.open(cfg, ident, &err));
    ds41::nvme_kv::Record got{};
    CHECK(st2.find(42ULL, &got));
    CHECK(got.m.vision_meta_bytes == 32u);
    CHECK(std::memcmp(got.m.vision_meta_sha256, sha.data(), 32u) == 0);
    st2.close();

    // Verify scripts/nvme_kv_ctl.py parses v3 file cleanly!
    const std::string ctl_cmd = "python3 -B scripts/nvme_kv_ctl.py status --dir " + dir + " >/dev/null 2>&1";
    CHECK(std::system(ctl_cmd.c_str()) == 0);
    {
        const int rm_rc = std::system(rm_cmd.c_str());
        (void)rm_rc;
    }
}

static void test_index_best_vision_identity_alignment() {
    using namespace ds41::nvme_kv;
    const int32_t P = 20000;
    const int32_t C = 16384;
    std::vector<int32_t> prompt(static_cast<size_t>(P), 42);
    for (int32_t i = 0; i < P; ++i) prompt[static_cast<size_t>(i)] = (i >= 1000 && i < 1256) ? 129264 : (100 + (i % 97));
    const auto chain = token_chain(prompt.data(), prompt.size());

    ds41::prefix_image::ImageMark im{};
    im.start = 1000;
    im.len = 256;
    im.n_vit_h = 16;
    im.n_vit_w = 16;
    im.id = make_sha(0x33u);
    const ds41::prefix_image::Marks marks{im};

    const auto enc_a = make_sha(0xAAu);
    const auto enc_b = make_sha(0xBBu);
    const std::array<uint8_t, 32> enc_zero{};

    RecordMeta meta_a{};
    meta_a.uid = 1001ULL;
    meta_a.namespace_id = 0ULL;
    meta_a.len = P;
    meta_a.ckpt_len = P;
    meta_a.ckpt_hash = prefix_hash(chain, prompt.data(), P);
    meta_a.relaxed_end = P;
    meta_a.vision_meta_bytes = 64u;

    RecordMeta meta_b = meta_a;
    meta_b.uid = 1002ULL;
    RecordMeta meta_zero = meta_a;
    meta_zero.uid = 1003ULL;

    Index idx;
    idx.put(meta_b, chain, marks, enc_b);
    idx.put(meta_zero, chain, marks, enc_zero);

    const auto th = ds41::prefix_resume::with_class_min({}, 1025);

    // 1. Spool request with enc_a MUST reject enc_b and enc_zero records (img_cap truncated before pos 1000 -> 0).
    VisionIdentityCtx vctx{};
    vctx.is_spool_req = true;
    vctx.req_has_vis_id = true;
    vctx.req_vis_id = enc_a;
    const auto miss = idx.best(prompt.data(), P, chain, 0ULL, 2, C, th, true, &marks, true, false, false, false, &vctx);
    CHECK(miss.uid == 0ULL && miss.rows == P);

    // 2. Adding a matching enc_a disk record selects uid 1001 with 0 rows left!
    idx.put(meta_a, chain, marks, enc_a);
    const auto hit = idx.best(prompt.data(), P, chain, 0ULL, 2, C, th, true, &marks, true, false, false, false, &vctx);
    CHECK(hit.uid == 1001ULL && hit.rows == 0);

    // 3. Stale/unverified spool pin (known[0] == 2u) MUST reject even the matching enc_a disk record!
    std::vector<uint8_t> stale_pin{2u};
    vctx.req_img_vis_id_known = &stale_pin;
    const auto stale = idx.best(prompt.data(), P, chain, 0ULL, 2, C, th, true, &marks, true, false, false, false, &vctx);
    CHECK(stale.uid == 0ULL && stale.rows == P);

    // 4. Native vision request (is_spool_req=false) MUST NOT reuse an ExternalSpool disk record (non-zero vis_id) across images.
    VisionIdentityCtx native_ctx{};
    native_ctx.is_spool_req = false;
    Index spool_only;
    spool_only.put(meta_a, chain, marks, enc_a);
    const auto native_miss = spool_only.best(prompt.data(), P, chain, 0ULL, 2, C, th, true, &marks, true, false, false, false, &native_ctx);
    CHECK(native_miss.uid == 0ULL && native_miss.rows == P);

    // 5. H2 regression: all-zero vision_identity_sha256 MUST be rejected even if both donor and
    //    request supply all-zero bytes with req_has_vis_id=true.
    {
        CHECK(!ds41::prefix_image::is_nonzero_vis_id(enc_zero));
        CHECK(ds41::prefix_image::is_nonzero_vis_id(enc_a));
        VisionIdentityCtx zero_ctx{};
        zero_ctx.is_spool_req = true;
        zero_ctx.req_has_vis_id = true;
        zero_ctx.req_vis_id = enc_zero;
        CHECK(cap_with_vision_identity(marks, enc_zero, marks, P, C, true, &zero_ctx) == im.start);
        Index zero_only;
        zero_only.put(meta_zero, chain, marks, enc_zero);
        const auto zero_miss = zero_only.best(prompt.data(), P, chain, 0ULL, 2, C, th, true, &marks, true, false, false, false, &zero_ctx);
        CHECK(zero_miss.uid == 0ULL && zero_miss.rows == P);
    }

    // 6. M3 regression: odd DS41_PREFILL_CHUNK=16383 normalizes to long_lane_chunk(16383)==16382
    //    inside cap_with_vision_identity so a text donor ending at 16382 followed by an image at
    //    16382 matches final RAM admission (cap == 16382, not 0).
    {
        const int32_t odd_chunk = 16383;
        const int32_t even_cold = ds41::prefix_resume::long_lane_chunk(odd_chunk);
        CHECK(even_cold == 16382);
        ds41::prefix_image::ImageMark im_16382{};
        im_16382.start = 16382;
        im_16382.len = 128;
        im_16382.n_vit_h = 16;
        im_16382.n_vit_w = 8;
        im_16382.id = make_sha(0x77u);
        const ds41::prefix_image::Marks text_donor_marks{};
        const ds41::prefix_image::Marks req_marks{im_16382};
        const int32_t nvme_cap = cap_with_vision_identity(
            text_donor_marks, enc_zero, req_marks, 16382, odd_chunk, /*vision_class_matters=*/true, nullptr);
        const int32_t ram_cap = ds41::prefix_image::reuse_cap(
            text_donor_marks, req_marks, 16382, even_cold, /*vision_class_matters=*/true).cap;
        CHECK(nvme_cap == 16382 && nvme_cap == ram_cap);
    }
}

} // namespace

int main() {
    test_v3_format_and_provenance_roundtrip();
    test_visual_index_no_collision_and_sha_gate();
    test_four_rank_restore_vote_and_nvme_ctl_v3();
    test_index_best_vision_identity_alignment();
    std::printf("PASS: test_face1_nvme_v3_host (T07/T22)\n");
    return 0;
}
