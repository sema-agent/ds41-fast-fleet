# Compatibility & Failure Modes

## 1. Startup Agreement & Mixed-Version Refusal

On TP=2, TP=3, and TP=4 clusters, all ranks exchange a cryptographic startup agreement digest covering:

- Engine ABI version and collective wire flags (`DS41_VISION_ROCE_BCAST`, `DS41_ROCE_PREFILL_CTRL`, `DS41_PREFILL_MULTI_PAIR_CMD`, etc.)
- Memory/KV layout and prefix-reuse policies (`DS41_KV_VMM`, `DS41_PREFIX_RESUME`, `DS41_PREFIX_REUSE_DECODE_CKPT`, `DS41_PREFIX_REUSE_DECODE_CKPT_IMAGES`, `DS41_CED_REPLAY_128`, `DS41_CED_EARLY_C4`, `DS41_FORCE_PREFILL_FAST`, `DS41_PRE_THINK_CKPT`, `DS41_DRAFT_VOCAB`)
- Model pack checkpoint SHA-256 and Vision capability state (`vision_enabled`, `has_bias_vl`, `DS41_IMG_SPOOL_DIR`)

Any mismatch across ranks causes an immediate fail-closed exit before serving traffic. Never mix `libds41_fast.so` or `ds41-serve` binaries across ranks.

## 2. Fail-Fast Configuration Guards

The engine and `deploy/ds_fleet.py` reject unsafe or unsupported combinations at startup before allocating GPU memory:

| Guard | Condition | Behavior |
| :--- | :--- | :--- |
| Retired expert-adopt guard | `DS41_PAGE_KINDS_EXPERT_ADOPT != 0` | Engine returns `DS41_ERR_CONFIG`; `ds_fleet.py validate` rejects |
| Unsupported H8 4-switch combo | `DS41_CED_EARLY_C4=1` with `DS41_PF_SCRATCH=0`, `DS41_CED_C4_FUSED_IDX_AG=0`, and `DS41_CQSP64_PHYS_CACHE=0` | Engine refuses init; `ds_fleet.py validate` rejects |
| UMA host-credit floor mismatch | `DS41_MIN_FREE_MIB < host_credit_floor_mib` or `DS41_PAGE_KINDS_KEEP_FREE_MIB < DS41_MIN_FREE_MIB + 512` | `ds_fleet.py validate` rejects |
| Router fail-closed startup | `deepseek-router` started without `--allowed-worker-urls`, admin key files, or empty `--workers-json` without `--bootstrap-empty` | Exits immediately with `EX_CONFIG` (`78`) |
| NVMe-KV / Image Spool directory permissions | Directory not mode `0700` or not owned by service user | Fails closed; never follows symlinks |

## 3. NVMe-KV Cache Compatibility Across Profiles

NVMe-KV files record a full compatibility signature (pack SHA-256, TP world size, `DS41_PREFIX_REUSE_DECODE_CKPT`, `DS41_NVME_KV_IMAGES`, `DS41_CED_REPLAY_128` / `math_prov_sig`, and chunk geometry).

- Switching between incompatible profiles **never** corrupts or mixes cached states.
- To preserve warm caches when testing or rolling back between `tp4-strict-cold`, `tp4-strict-decode-reuse`, and `tp4-low-ttft-ced128`, `deploy/ds_fleet.py` assigns each profile its own non-destructive subdirectory:
  - `<nvme_kv_base_dir>/strict-cold-v1/`
  - `<nvme_kv_base_dir>/strict-decode-reuse-v1/`
  - `<nvme_kv_base_dir>/ced128-v1/`
- Rolling back to a prior profile immediately re-attaches its intact warm NVMe-KV cache without wiping disk state.

## 4. Upgrading from Upstream `knapcio/ds41-fast v0.22.1`

| Artifact | Compatible with `v0.22.1`? | Action Required |
| :--- | :--- | :--- |
| Packed model weights (`rank0..3.ds41`, Engram tables) | **Yes** | Keep existing packs unchanged |
| `libds41_fast.so` & `ds41-serve` | Must match across all ranks | Stage new immutable release directory and restart ring |
| `scripts/cluster.conf` | Compatible | Remove any deprecated `DS41_PAGE_KINDS_EXPERT_ADOPT` overrides; prefer `deploy/ds_fleet.py` for multi-node fleets |
| Existing `DS41_NVME_KV` files | Re-initialized if new compatibility fields enabled | Use profile-scoped subdirectories via `deploy/ds_fleet.py` |
