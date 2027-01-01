# Negative Results & Retired Experiments

Publishing what **failed** or proved neutral on real Blackwell GB10 hardware prevents future operators and contributors from re-implementing dead ends.

## 1. `DS41_PAGE_KINDS_EXPERT_ADOPT` (Disabled Fail-Fast)

- **Hypothesis:** Adopting sorted 2 MiB UMA physical handles directly for routed MoE experts (`DS41_PAGE_KINDS_EXPERT_ADOPT=1`) would capture full single-kind DRAM bandwidth (`~255 GB/s`) instead of mixed-kind bandwidth (`~234 GB/s`) on long-lived 4-node clusters.
- **Empirical Finding:** Across 10 consecutive boot attempts (`0/10`) on fragmented 4-node TP4 DGX Spark hosts, reserving ~2.2 GiB of additional per-rank handle overhead under realistic UMA fragmentation caused boot budget exhaustion or silent fallback to dense-only mode without recovering sustained end-to-end decode throughput.
- **Disposition in `v1.0.0`:** Permanently disabled in the open-source release. Setting any non-zero value for `DS41_PAGE_KINDS_EXPERT_ADOPT` now fails fast at engine initialization (`DS41_ERR_CONFIG`) and is rejected by `deploy/ds_fleet.py validate`. Use `DS41_PAGE_KINDS=2` (with `DS41_PAGE_KINDS_KEEP_FREE_MIB=8192`) for reliable dense-weight sorting on TP4 hosts.

## 2. `DS41_CED_EARLY_C4` (Default Flipped `1 → 0`)

- **Hypothesis:** Entering Cyclic-4 sequence parallelism at layer 20 before CED row trimming starts (`DS41_CED_EARLY_C4=1`) would accelerate mid-length prefill tails on TP4.
- **Empirical Finding:** Paired 4-node sweeps measured neutral end-to-end latency (`±6 ms`, within run-to-run noise) while exposing an unsupported 4-switch edge combination (`DS41_PF_SCRATCH=0`, `DS41_CED_C4_FUSED_IDX_AG=0`, `DS41_CQSP64_PHYS_CACHE=0`).
- **Disposition in `v1.0.0`:** Binary default flipped to `0` (`include/ds41_prefill_cyclic4_ced.cuh`), and the unsupported 4-switch combination is rejected fail-fast at init (`src/runtime/22_init_lifecycle.cuh`, covered by `tests/test_cyclic4_ced_host.cpp`).

## 3. `DS41_FORCE_PREFILL_FAST=31` on Multimodal Deployments

- **Finding:** Enabling bit 16 (`value = 31`) shards 256–639 row prefill chunks on TP4, which alters chunking behavior for multimodal payloads and caused regressions on image-bearing workloads.
- **Disposition in `v1.0.0`:** All shipped profiles pin `DS41_FORCE_PREFILL_FAST=15` (verified across both pure-text and multimodal workloads).

## 4. `DS41_SPOOL_PARALLEL_ASSEMBLE=1` & `DS41_BUDGET_EXPERT_PRICE=1`

- **Finding:** Neither switch delivered a reproducible net win across paired TP4 benchmarks; both add scheduling/memory complexity without justified gain.
- **Disposition in `v1.0.0`:** Explicitly pinned to `0` across all shipped profiles in `deploy/profiles/*.conf`.
