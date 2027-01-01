// Part of ds41_fast.h (included there, inside extern "C"): what the front end needs to run a cluster behind a
// router. Five optional symbols, resolved with dlsym. The structs are those of the production line (ABI v4 there),
// byte for byte: front/src/ffi_prod.rs reads them by layout.
#ifndef DS41_PROD_ABI_H
#define DS41_PROD_ABI_H

typedef enum ds41_rank_mem_status_t {
    DS41_RANK_MEM_MISSING = 0,
    DS41_RANK_MEM_OK      = 1,
    DS41_RANK_MEM_BUSY    = 2,
    DS41_RANK_MEM_TIMEOUT = 3,
    DS41_RANK_MEM_DEAD    = 4,
    DS41_RANK_MEM_FAULTED = 5
} ds41_rank_mem_status_t;

typedef struct ds41_cluster_mem_v2_t {
    uint64_t engine_gen;
    uint64_t sample_gen;
    uint64_t avail_mib[4];
    int64_t  credit_mib[4];
    uint64_t sampled_mono_ns[4]; // Rank-0 CLOCK_MONOTONIC stamped BEFORE UDP fan-out
    uint64_t sampled_unix_ms[4]; // Rank-0 CLOCK_REALTIME stamped BEFORE UDP fan-out
    uint32_t rank_status[4];     // ds41_rank_mem_status_t
} ds41_cluster_mem_v2_t;

// Rank 0 of four, between steps. Never waits for another rank: a thread of its own asks them once a second, and this
// hands over the last answers. credit_mib = MemAvailable - the floor (DS41_MIN_FREE_MIB) - what the admitted requests may
// still take on that rank. All zero for a rank without a sample that is good now. A rank that does not answer keeps its
// last sample, with the time of that sample, for 8.5 s (DS41_RANK_MEM_TIMEOUT). DS41_ERR_NOT_FOUND: not four ranks.
ds41_status_t ds41_engine_cluster_mem_v2(const ds41_engine_t* engine, ds41_cluster_mem_v2_t* out);

typedef struct ds41_runtime_stats_t {
    uint64_t engine_gen;
    uint64_t prefill_rem_tokens;     // prompt tokens of the admitted requests that no pass has processed yet
    uint64_t disk_tier_used_bytes;   // of the DS41_NVME_KV file, on this rank, at most a second old
    uint64_t vision_roce_dir0_bytes; // this line does not count these three: always 0
    uint64_t vision_roce_dir1_bytes;
    uint64_t vision_tcp_bytes;
    uint32_t active_decode_reqs;
    uint32_t disk_tier_active;
    uint32_t fault_latch;            // not 0: the engine has given up, every further step fails
    uint32_t reserved;
} ds41_runtime_stats_t;

// Any thread. Does not wait: while a step runs, the counts are those of the last call between two steps.
ds41_status_t ds41_engine_runtime_stats(const ds41_engine_t* engine, ds41_runtime_stats_t* out);

typedef struct ds41_cluster_identity_t {
    uint64_t startup_digest;
    uint64_t deploy_generation;
    uint64_t engine_gen;
    uint64_t receipt_seq;              // this line writes no receipts: always 0
    uint32_t world_size;
    uint32_t rank;
    uint8_t  startup_nonce_digest[32]; // SHA256("ds41-startup-nonce-v1\0" || LE32(W) || r0..r{W-1})
    uint8_t  instance_nonce[16];
    char     deploy_tx_id[128];
} ds41_cluster_identity_t;

// Any thread. Fixed at ds41_engine_create, where the ranks exchange their nonces and compare DS41_DEPLOY_TX_ID,
// DS41_DEPLOY_GENERATION and DS41_DEPLOY_RELEASE_SHA (ranks that differ do not start: DS41_ERR_CONFIG).
ds41_status_t ds41_engine_cluster_identity(const ds41_engine_t* engine, ds41_cluster_identity_t* out);

// Rank 0, any thread. DS41_OK: within timeout_ms (0 = 1000) every other rank has answered, is without a fault, and was
// started together with this one (generation and nonce digest). DS41_ERR_ADMISSION: this rank itself has other values
// than the expected ones. DS41_ERR_INTERNAL: a rank did not answer, has a fault, or belongs to another start.
ds41_status_t ds41_engine_verify_cluster_release(
    ds41_engine_t* engine,
    uint64_t expected_generation,
    const uint8_t expected_nonce_digest[32],
    uint32_t timeout_ms
);

// Versioned snapshot of effective runtime scheduler switches.
#define DS41_SCHED_SWITCHES_VERSION 1u
typedef struct ds41_sched_switches_t {
    uint32_t version;                // DS41_SCHED_SWITCHES_VERSION
    uint32_t struct_size;            // sizeof(ds41_sched_switches_t)
    uint8_t  early_done;             // effective DS41_END_EARLY
    uint8_t  late_pause;             // effective late pause (0 unless active)
    uint8_t  pf_merge_held;          // effective prefill merge held state
    uint8_t  nested_prefill_enabled; // effective nested/batch prefill enabled
    uint8_t  copy_spec;              // effective DS41_COPY_DRAFT
    uint8_t  slice_enabled;          // effective DS41_PREFILL_SLICE
    uint8_t  reuse_exact;            // effective exact reuse
    uint8_t  reserved0;
    int32_t  admit_k;                // effective spec_k
    int32_t  admit_ms;               // effective slice grace_ms
    int32_t  pf_yield_new;           // effective slice min_rows
    int32_t  pf_merge;               // effective batch_prefill_enabled ? 1 : 0
    int32_t  prefill_slice_tokens;   // effective max_prefill_chunk / slice threshold
    uint32_t max_slots;              // effective max_slots
    double   bgate_a;                // effective bgate_a
    double   bgate_b;                // effective bgate_b
    double   pf_yield_ms;            // effective slice gap_ms (0.0 when slicing disabled)
} ds41_sched_switches_t;

ds41_status_t ds41_engine_sched_switches(const ds41_engine_t* engine, ds41_sched_switches_t* out);

#ifdef __cplusplus
static_assert(sizeof(ds41_cluster_mem_v2_t) == 160, "ds41_cluster_mem_v2_t size");
static_assert(offsetof(ds41_cluster_mem_v2_t, avail_mib) == 16, "cluster_mem_v2 avail_mib offset");
static_assert(offsetof(ds41_cluster_mem_v2_t, credit_mib) == 48, "cluster_mem_v2 credit_mib offset");
static_assert(offsetof(ds41_cluster_mem_v2_t, sampled_mono_ns) == 80, "cluster_mem_v2 sampled_mono_ns offset");
static_assert(offsetof(ds41_cluster_mem_v2_t, sampled_unix_ms) == 112, "cluster_mem_v2 sampled_unix_ms offset");
static_assert(offsetof(ds41_cluster_mem_v2_t, rank_status) == 144, "cluster_mem_v2 rank_status offset");
static_assert(sizeof(ds41_runtime_stats_t) == 64, "ds41_runtime_stats_t size");
static_assert(offsetof(ds41_runtime_stats_t, vision_roce_dir0_bytes) == 24, "runtime_stats dir0 offset");
static_assert(offsetof(ds41_runtime_stats_t, vision_roce_dir1_bytes) == 32, "runtime_stats dir1 offset");
static_assert(offsetof(ds41_runtime_stats_t, active_decode_reqs) == 48, "runtime_stats active_decode_reqs offset");
static_assert(offsetof(ds41_runtime_stats_t, fault_latch) == 56, "runtime_stats fault_latch offset");
static_assert(sizeof(ds41_cluster_identity_t) == 216, "ds41_cluster_identity_t size");
static_assert(offsetof(ds41_cluster_identity_t, startup_nonce_digest) == 40, "cluster_identity nonce_digest offset");
static_assert(offsetof(ds41_cluster_identity_t, instance_nonce) == 72, "cluster_identity instance_nonce offset");
static_assert(offsetof(ds41_cluster_identity_t, deploy_tx_id) == 88, "cluster_identity deploy_tx_id offset");
static_assert(sizeof(ds41_sched_switches_t) == 64, "ds41_sched_switches_t size");
static_assert(offsetof(ds41_sched_switches_t, admit_k) == 16, "sched_switches admit_k offset");
static_assert(offsetof(ds41_sched_switches_t, max_slots) == 36, "sched_switches max_slots offset");
static_assert(offsetof(ds41_sched_switches_t, bgate_a) == 40, "sched_switches bgate_a offset");
static_assert(offsetof(ds41_sched_switches_t, pf_yield_ms) == 56, "sched_switches pf_yield_ms offset");
#endif

#endif // DS41_PROD_ABI_H
