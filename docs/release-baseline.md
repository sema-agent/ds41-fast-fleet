# Release Baseline & Scope Matrix

This document defines the exact software baseline, component inventory, and verified scope of **`sema-agent/ds41-fast-fleet`** (`v1.0.0+ds41.0.22.1`, derived from MIT-licensed `knapcio/ds41-fast v0.22.1`, commit `9812e0dacb17baf688a02325749a48e6a8707e03`; maintained by [Sema Agent](https://sema-agent.com)). See [UPSTREAM.md](../UPSTREAM.md) for the exact cherry-pick commit index.

## 1. Component Inventory

| Component | Path | License | Included in Repo | Scope Notes |
| :--- | :--- | :--- | :--- | :--- |
| C++/CUDA Inference Engine | `include/`, `src/`, `kernels/`, `pack/` | MIT | Yes | Enhanced Blackwell GB10 (`sm_121a`) engine for DeepSeek-V4.1-Flash-1214 |
| OpenAI/Anthropic HTTP Frontend | `front/` | MIT | Yes | `ds41-serve` with streaming, prefix cache, built-in ViT, external vision client + ABI v7 `DiskImageSpool`, `/health/load` v2, `admin.sock`, `LoopGuard` |
| Multi-Ring Prefix & UMA Router | `router/` | MIT | Yes | `deepseek-router` Rust crate + `router/scripts/dr-admin.py` (fail-closed config, no hardcoded private endpoints) |
| Transactional Fleet Deployer | `deploy/` | MIT | Yes | `ds_fleet.py`, `switch_registry.json`, profile `.conf` files, canonical `systemd` templates, strict offline fault-injection tests |
| Verification & Benchmark Suite | `benchmarks/` | MIT | Yes | Tracks `T0–T6b`, `render_tables.py`, `make_synthetic_rdp.py`, `mock_vision_encoder.py` |
| Model Checkpoint Weights | External download | Upstream license | No | User downloads official DeepSeek-V4.1-Flash-1214 weights and packs with `pack/` |
| External Vision Encoder Server | External service | N/A | No | Client, ABI v7 `DiskImageSpool`, RoCE broadcast, and conformance mock (`benchmarks/mock_vision_encoder.py`) are included |
| Production RDP Adapter Weights | External artifact | N/A | No | Engine/frontend RDP runtime + `benchmarks/make_synthetic_rdp.py` conformance generator are included |

## 2. Shipped Configuration Profiles

All profile files in `deploy/profiles/*.conf` are machine-validated against `deploy/switch_registry.json`.

| Profile | File | Numerical Tier | `DS41_PREFIX_REUSE_DECODE_CKPT` | `DS41_CED_REPLAY_128` | Cache Namespace | Intended Use |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `tp4-strict-cold` | `deploy/profiles/tp4-strict-cold.conf` | `strict-cold-0ulp` | `0` | `0` | `strict-cold-v1` | Reference 0-ULP cold-prefill and speculative equivalence |
| `tp4-strict-decode-reuse` | `deploy/profiles/tp4-strict-decode-reuse.conf` | `strict-decode-reuse` | `1` | `0` | `strict-decode-reuse-v1` | Recommended multi-turn production profile (text + multimodal decode-ckpt reuse, `K=5 == K=0` within path) |
| `tp4-low-ttft-ced128` | `deploy/profiles/tp4-low-ttft-ced128.conf` | `bounded-swa-replay-128` | `1` | `1` | `ced128-v1` | Opt-in low-TTFT profile (`math_prov_sig=0x1`, NOT bit-exact vs replay-off; isolated NVMe-KV namespace) |

## 3. Supported vs. Experimental vs. Disabled Switches

| Switch | Origin | Binary Default | Status | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `DS41_PREFIX_REUSE_DECODE_CKPT` | Fleet addition | `0` | Supported opt-in | Multi-turn text decode-checkpoint reuse (`reuse_exact=0` vs cold prefill) |
| `DS41_PREFIX_REUSE_DECODE_CKPT_IMAGES` | Fleet addition | `0` | Supported opt-in | Extends decode-checkpoint reuse to multimodal chats with pure-text follow-ups |
| `DS41_NVME_KV` / `DS41_NVME_KV_IMAGES` | `v0.22.1` / Fleet addition | `0` / `0` | Supported opt-in | `O_DIRECT` persistent NVMe KV cache (text from upstream, multimodal v3 + online `extend()` added here) |
| `DS41_VISION_ROCE_BCAST` | `v0.22.1` | `0` | Supported opt-in | RoCE BF16 feature broadcast across TP4 switched ranks |
| `DS41_IMG_SPOOL_DIR` | Fleet addition | unset | Supported opt-in | ABI v7 rank-0 disk feature spool up to 128 images / 131,072 visual tokens (requires `--external-vision-url`) |
| `DS41_CED_REPLAY_128` | Fleet addition | `0` | Supported opt-in | 128-row bounded decoder SWA replay (`L20..39`; `math_prov_sig=0x1`; separate NVMe-KV namespace) |
| `DS41_CED_EARLY_C4` | Fleet addition | `0` | Experimental opt-in | Default OFF (neutral ±6 ms on 4-node sweeps); 4-switch unsupported combo rejected fail-fast at init |
| `DS41_PAGE_KINDS` | `v0.22.1` | `1` | Supported | GB10 2 MiB UMA page-kind sorting (`2` recommended on fragmented TP4 hosts) |
| `DS41_PAGE_KINDS_EXPERT_ADOPT` | Retired | `0` | Disabled | Non-zero values rejected fail-fast (`DS41_ERR_CONFIG`); see [Negative Results](negative-results.md) |
| `DS41_FILTER_SHORTLIST` | `v0.22.1` | `1` | Supported | 0-ULP bit-exact Top-8 shortlist for `top_p`/`top_k`/`min_p` |
| `DS41_PRE_THINK_CKPT` | `v0.22.1` | `1` | Supported | 0-ULP bit-exact `P-1` pre-think continuation checkpoint |
| `DS41_PREFIX_INFLIGHT_SHARE` | `v0.22.1` | `1` | Supported | 0-ULP bit-exact sharing with concurrently prefilling donor requests |
| `DS41_LOOP_GUARD` | Fleet addition | `0` | Supported opt-in | Bounded-memory streaming-safe & tool-call-aware repetition guard |

## 4. Capability & Topology Support Matrix

| Capability | TP=1 / TP=2 | TP=3 Ring | TP=4 Switched | TP=4 Switchless Ring | Validation Scope |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Core lossless engine (`v0.22.1` base) | Upstream | Upstream | Verified | Verified | Upstream + TP4 lab |
| `DS41_PREFIX_REUSE_DECODE_CKPT` + `_IMAGES` | Supported | Supported | Verified | Verified | Host tests + TP4 lab |
| `DS41_NVME_KV` + `DS41_NVME_KV_IMAGES` | Supported | Supported | Verified | Verified | Host tests + TP4 lab |
| `DS41_CED_REPLAY_128` (`math_prov_sig=0x1`) | Not applicable | Not applicable | Opt-in verified | Opt-in verified | Host tests + TP4 lab |
| External vision + `DiskImageSpool` (ABI v6) | Supported | Supported | Verified (RoCE) | Verified (RoCE) | Protocol tests + mock encoder |
| RDP Runtime (`DSRDP001`) | Supported | Supported | Verified | Verified | Host tests + synthetic pack |
| `deepseek-router` single-ring (`T6a`) | Supported | Supported | Verified | Verified | Cargo tests + TP4 lab |
| `deepseek-router` dual-ring (`T6b` / `T6c`) | Supported | Supported | Lab (`T6b`) / 8-node (`T6c`) | Lab (`T6b`) / 8-node (`T6c`) | 4-node lab rehearses `T6b` (secondary stub); 8-node `2xTP4` HA requires 8 physical nodes (`T6c`) |
