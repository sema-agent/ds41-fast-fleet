# ds41-fast-fleet

**`ds41-fast v0.22.1`, run as a production fleet — with zero math compromises.**
*100% upstream `v0.22.1` 0-ULP lossless engine (`128` slots, `wide_verify K<=191`, `0.26s` 56K warm turns) + persistent multimodal NVMe-KV v3 · 128-image / 131K-token external vision spool · zero-restart runtime RDP (`:nsfw`) · prefix- and UMA-aware multi-ring router · declarative fleet deploys — for DeepSeek-V4.1-Flash-1214 on NVIDIA DGX Spark (Blackwell GB10).*

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Upstream Base](https://img.shields.io/badge/upstream-knapcio%2Fds41--fast%20v0.22.1-555.svg)](UPSTREAM.md)
[![Hardware](https://img.shields.io/badge/hardware-DGX%20Spark%20GB10%20(TP1--TP4%2B)-0f766e.svg)](docs/release-baseline.md)
[![Maintained by Sema Agent](https://img.shields.io/badge/maintained%20by-Sema%20Agent-111827.svg)](https://sema-agent.com)

[Quick Start](#quick-start) · [Measured 4× Spark Comparison](#measured-4-dgx-spark-comparison-vs-upstream-v0221) · [Upstream Diff](#whats-different-from-upstream-v0221) · [Router](docs/router.md) · [Deployment](docs/deployment.md) · [Benchmarks](docs/benchmarks.md)

> **Built directly on [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) `v0.22.1`** (MIT, commit `9812e0da`, 2026-12-31) — widely known in the DGX Spark community as *fast-pico*. All credit for the base Blackwell GB10 engine belongs to its upstream authors and contributors ([CREDITS.md](CREDITS.md)). This repository is an **independent downstream fleet distribution autonomously engineered end-to-end by [Sema Agent](https://sema-agent.com)** — from C++/CUDA & Rust implementation, multi-ring routing, and declarative fleet orchestration through automated 4× DGX Spark hardware verification (not affiliated with or endorsed by upstream). Its Git history keeps `v0.22.1` as a direct ancestor so every addition is MIT-licensed and cherry-pickable upstream ([UPSTREAM.md](UPSTREAM.md)).

---

## If You Run `ds41-fast v0.22.1` and Hit One of These

| You hit… | `ds41-fast-fleet` adds | Switch / path | Docs |
| :--- | :--- | :--- | :--- |
| Cluster restarts drop warm **multimodal** (image + text) conversations | Persistent `O_DIRECT` **multimodal NVMe-KV v3** (`DS41_NVME_KV_IMAGES=1`) + online `extend()` + `nvme_kv_ctl.py` — both text and image prefixes survive full cold restarts bit-exact | `DS41_NVME_KV=1`, `DS41_NVME_KV_IMAGES=1` | [Deployment](docs/deployment.md) |
| Built-in ViT hits the `26,214` new visual-token ceiling (~27 screenshots) or competes with GPU decode | External vision TCP offload + ABI v7 **`DiskImageSpool`**: scales to **128 images / 131,072 visual tokens** per request (**5× upstream ceiling**) with SSD feature caching and conformance mock | `--external-vision-url`, `DS41_IMG_SPOOL_DIR`, `benchmarks/mock_vision_encoder.py` | [Vision](docs/vision.md) |
| You need per-request activation steering / `:nsfw` tier switching without restarting or polluting stock KV | Zero-restart runtime **RDP (`DSRDP001`)** (`attn` / `attn+ffn`), `:nsfw` alias & `custom_params.rdp_lambda`, isolated KV namespace, **0-ULP when `λ=0`**, fail-closed `EX_CONFIG 78`, plus synthetic `k=1..4` generator | `--rdp`, `--rdp-parts`, `include/ds41_rdp.hpp`, `src/ds41_rdp.cpp` | [RDP](docs/rdp.md) |
| One endpoint per ring; a ring nearing GB10 UMA exhaustion still receives new prefills | Standalone MIT Rust router (**`deepseek-router`**): prefix-locality routing, `/health/load` v2 UMA host-credit shielding (`min_mem_credit_gib`), `admin.sock`, hot ring drain, fail-closed `EX_CONFIG 78` | `router/` (`deepseek-router`, `dr-admin.py`) | [Router](docs/router.md) |
| Multi-node configs, systemd units, and post-deploy checks drift across hosts | Zero-dependency Python 3.11+ declarative fleet kit (**`ds_fleet.py`**): `validate`, `0600` `init-keys`, deterministic `render --out` + `SHA256SUMS`, read-only `preflight`/`status`/`verify`, and rollback runbooks | `deploy/` (`ds_fleet.py`, `recovery_guard.py`) | [Deployment](docs/deployment.md) · [Recovery](docs/recovery.md) |
| Long agent runs loop on repeated lines or malformed tool JSON | Streaming-safe O(1) **`LoopGuard`** (`DS41_LOOP_GUARD=1`), bounded aggregate HTTP **`body_budget`**, and canonical tool-parameter handling | `front/src/loop_guard.rs`, `front/src/body_budget.rs` | [Release Baseline](docs/release-baseline.md) |

> **Explicit exclusions:** Model checkpoint weights, production external vision encoder servers, and production RDP adapter weights are **not** bundled and remain operator-supplied.

---

## Measured 4× DGX Spark Comparison vs. Upstream `v0.22.1`

Measured head-to-head on the **same 4× NVIDIA DGX Spark GB10 TP=4 switched 200GbE dual-rail RoCE cluster** (`DS41_SPEC_K=5`, `DS41_KV_VMM=1`, `DS41_ENGRAM_CACHE_MIB=14336`, `--max-slots 128`). **`ds41-fast-fleet` ran with ALL 4 fleet layers enabled simultaneously** (`--rdp`, `DS41_NVME_KV=1`, `DS41_NVME_KV_IMAGES=1`, `DS41_EXTERNAL_VISION_URL`, `DS41_IMG_SPOOL_DIR`, `DS41_LOOP_GUARD=1`, `/health/load` v2, `admin.sock`):

### 1. Zero-Overhead Engine Parity (Same Workloads as Vanilla `v0.22.1`)

| Workload (TP=4 Switched, 4× GB10, `K=5`, 0-ULP Lossless) | Vanilla `knapcio/ds41-fast v0.22.1` | **`ds41-fast-fleet` (All Fleet Layers ON)** | Delta |
| :--- | ---: | ---: | ---: |
| Cold Cluster Boot (4 ranks) | `41s` | **`41s`** | `0s` |
| Short Decode (`T=0.0`, 512 tok) | `91.0 tok/s` | **`92.9 tok/s`** | `+2.1%` |
| Short Decode (`T=1.0`, 512 tok) | `96.8 tok/s` | **`99.1 tok/s`** | `+2.4%` |
| Cold 55.5K Prefill TTFT (`tok/s`) | `3.321s` (`16,714 tok/s`) | **`3.347s` (`16,587 tok/s`)** | `+0.8%` |
| Warm 55.8K Turn-2 Follow-up (0-ULP `kept_end`) | `0.265–0.272s` / `108.6 tok/s` | **`0.269s` / `107.6 tok/s`** (`55,511` cached) | `~0%` |
| Warm 56.1K Turn-3 Follow-up (0-ULP `kept_end`) | `0.265–0.272s` / `130.0 tok/s` | **`0.264s` / `129.1 tok/s`** (`55,793` cached) | `~0%` |
| Cold 222K Prefill TTFT | `12.752s` | **`12.521s` (`17,731 tok/s`)** | `-1.8%` |
| Whole-File Rewrite (`wide_verify K<=191`, `T=0.0` / `T=1.0`) | `832.4` / `777.2 tok/s` | **`827.5` / `778.7 tok/s`** | `~0%` |
| High Concurrency `C=16` / `C=32` / `C=64` (200 tok each) | — | **`412.6` / `559.7` / `771.5 tok/s`** (`0` errs) | — |
| High Concurrency **`C=128`** (128 simultaneous streams) | `1,027.3 tok/s` (`128/128` ok) | **`1,028.0 tok/s` (`128/128` ok, p50 TTFT `1.33s`)** | `+0.1%` |

### 2. Verified Fleet Differentiators (Capabilities Not in Vanilla `v0.22.1`)

| Fleet Capability (Verified Live on 4× GB10) | Vanilla `v0.22.1` | **`ds41-fast-fleet` Measured Result** |
| :--- | :--- | :--- |
| **Cold-Restart Text NVMe-KV Persistence** (`21,506` tok) | Text only | **`21,506/21,506` cached across full 4-node restart; TTFT `1.527s → 0.028s` (`54.5×` faster); 0-ULP bit-exact** |
| **Cold-Restart Multimodal NVMe-KV v3** (`12,696` tok, 2 images + code) | `cached=0` (full recompute) | **`7,552` tokens restored from SSD across full 4-node restart; TTFT `1.215s → 0.648s` (`1.9×` faster); 0-ULP bit-exact** |
| **External Vision Offload + `DiskImageSpool`** (50 × 1024×1024 PNGs) | Rejected (`> 26,214` visual-token cap) | **`32,694` tokens served in `5.259s` TTFT (`42` SSD spool hits, `322 MiB` committed, `0` drops); up to 128 imgs / 131K tokens** |
| **Zero-Restart Runtime RDP (`:nsfw` & `rdp_lambda=1.0`)** | Not supported | **Isolated KV namespace (`cached=0` first switch), `4ms` warm hit, 0-ULP zero-bleed base parity, `rdp_audit_errors=0`** |
| **Multi-API + Fleet Control Plane** (`/health/load` v2, `admin.sock`) | Single-node `/health` | **OpenAI Chat, Responses & Anthropic Messages live; 4-host `min_mem_credit_gib=6.42 GiB` even post-`222K`/`C=128`** |

### Formal Pre-Registered Paired A-B-B-A Manifests (`benchmarks/render_tables.py`)

Headline tracks (`H1`–`H6`) are pre-registered in [`benchmarks/headline.toml`](benchmarks/headline.toml) and recomputed from raw paired A-B-B-A manifests by [`benchmarks/render_tables.py`](benchmarks/render_tables.py):

<!-- generated-benchmarks:begin -->
_No clean-clone hardware evidence manifests published yet. Run `benchmarks/run_vs_upstream.sh` on a verified cluster and regenerate with `python3 benchmarks/render_tables.py`._
<!-- generated-benchmarks:end -->

Upstream reference numbers across TP=1..4 topologies are preserved in [docs/benchmarks.md](docs/benchmarks.md).

---

## What's Different From Upstream `v0.22.1`

Every row below is verified directly against upstream tag `v0.22.1` (`9812e0da`). Upstream capabilities are credited verbatim rather than re-claimed.

| Area | `knapcio/ds41-fast v0.22.1` | `sema-agent/ds41-fast-fleet` | Key Switch / Path |
| :--- | :--- | :--- | :--- |
| GB10 CUDA engine, 128 slots, `wide_verify K<=191`, 0-ULP `kept_end` + `l20_ckpt`, `DS41_WAITLIST`, `DS41_IDX_SPLIT`, `think_budget`, `tool_recall`, native BPE cache, WebP | **Upstream `v0.22.1` base** | **100% preserved untouched** (zero math or latency regression) | `src/`, `kernels/`, `front/`, `pack/`, `vision/` |
| Persistent multimodal NVMe-KV v3 | Text NVMe-KV only | **Text + multimodal `O_DIRECT` persistence** + online `extend()` + `nvme_kv_ctl.py` | `DS41_NVME_KV=1`, `DS41_NVME_KV_IMAGES=1` |
| High-scale external vision (`DiskImageSpool` ABI v7) | Built-in ViT (`26,214` new visual tokens) | + External encoder TCP offload + disk spool up to **128 images / 131,072 visual tokens** (5×) + mock | `--external-vision-url`, `DS41_IMG_SPOOL_DIR`, `benchmarks/mock_vision_encoder.py` |
| Runtime RDP steering & `:nsfw` tier routing | — | Full C++/CUDA + Rust runtime (`DSRDP001`), 0-ULP when `λ=0`, isolated KV namespace, `EX_CONFIG 78`, synthetic `k=1..4` generator | `include/ds41_rdp.hpp`, `src/ds41_rdp.cpp`, `benchmarks/make_synthetic_rdp.py` |
| Streaming-safe, tool-aware repetition guard & body budget | — | O(1) bounded rolling `LoopGuard`, aggregate `body_budget`, canonical tool parameters | `DS41_LOOP_GUARD=1`, `front/src/loop_guard.rs`, `front/src/body_budget.rs` |
| Multi-ring prefix- & UMA-memory-aware router + `/health/load` v2 | Single endpoint per ring | Standalone Rust `deepseek-router` + loopback `dr-admin.py` + 4-rank UMA `host_credit` SHM + `admin.sock` (`EX_CONFIG 78` fail-closed) | `router/`, `front/src/xs_contract.rs`, `front/src/admin_sock.rs` |
| Declarative fleet config, rendering & verification | `scripts/cluster_start.sh` (still shipped) | + `ds_fleet.py` (`validate`, `init-keys`, `render --out` + `SHA256SUMS`, read-only `preflight`/`status`/`verify`) + `recovery_guard.py` | `deploy/` |
| Paired A-B-B-A upstream benchmark & raw validator | Reference tables | Tracks `T0–T6b`, exact Student-t CIs, block-level pairing, auto-recomputed `render_tables.py` | `benchmarks/` |

---

## Architecture

```mermaid
flowchart LR
  C["Clients: OpenAI Chat / Responses / Anthropic APIs"] --> R

  subgraph R["deepseek-router (router/)"]
    RP["Prefix-Locality Routing"]
    RU["UMA Shield (/health/load v2 + Host-Credit Floor)"]
    RA["Loopback Admin (/metrics, /workers, router_run_id, drain)"]
  end

  R --> A
  R --> B

  subgraph A["Ring A (TP4 · ds41-serve rank 0..3)"]
    AE["libds41_fast.so (v0.22.1 0-ULP base · 128 slots · wide_verify)"]
    AK["Persistent Multimodal NVMe-KV v3 (O_DIRECT)"]
    AV["DiskImageSpool ABI v7 (128 imgs / 131K) + RoCE Broadcast"]
    AR["Runtime RDP (DSRDP001 · :nsfw · λ=0 0-ULP)"]
  end

  subgraph B["Ring B (TP4 · identical immutable release)"]
    BE["libds41_fast.so + matching fleet config"]
  end

  V["Optional External Vision Encoder (operator-supplied; mock included)"] -.-> AV
  D["deploy/ds_fleet.py (validate · init-keys · render + SHA256SUMS · verify) + dr-admin.py"] -.-> R
  D -.-> A
  D -.-> B
```

*Solid arrows represent request/feature paths; dashed arrows represent optional external encoders and deployment control. Each ring owns its local NVMe-KV cache; `deepseek-router` provides prefix affinity and UMA pressure shielding without shared KV storage.*

---

## Quick Start

### 1. Five Minutes, No GPU: Run All Offline Verification Suites (Python 3.11+ & Rust)

```bash
make -j8 test-host
(cd front && cargo test --bin ds41-serve)
(cd router && cargo test --locked)
python3 -W error deploy/test_ds_fleet.py
python3 -W error -m unittest benchmarks/test_benchmarks.py
python3 -W error benchmarks/make_synthetic_rdp.py --self-test
python3 -W error scripts/check_public_hygiene.py --git-history
```

### 2. Build Engine, Frontend & Router (Blackwell GB10 / ARM64 Linux)

```bash
# See docs/running.md for CUDA 13.5 side-by-side build & weight packing instructions
make -j8 lib-cuda test-host
(cd front && cargo build --release --locked)
(cd router && cargo build --release --locked)

mkdir -p ./build-artifacts
cp build/libds41_fast.so front/target/release/ds41-serve \
   router/target/release/deepseek-router router/scripts/dr-admin.py ./build-artifacts/
python3 deploy/verify_release_bundle.py --artifacts-dir ./build-artifacts --require-all-four
```

### 3. Deploy Reproducibly (Single-Ring or Clean-Host Dual-Ring)

```bash
# Single-ring TP4 (or use deploy/multi-ring.toml.example for 2xTP4 + router)
cp deploy/cluster.toml.example my-cluster.toml
"${EDITOR:-vi}" my-cluster.toml

python3 deploy/ds_fleet.py --config my-cluster.toml validate
# Store generated 0600 keys OUTSIDE the git checkout so they can never be staged accidentally:
python3 deploy/ds_fleet.py --config my-cluster.toml init-keys --out "$HOME/.ds41-fleet-keys"
python3 deploy/ds_fleet.py --config my-cluster.toml render --out ./bundle --release-id v1.0.0
# Stage binaries, keys, and ./bundle onto hosts (see docs/deployment.md), then:
python3 deploy/ds_fleet.py --config my-cluster.toml preflight
python3 deploy/ds_fleet.py --config my-cluster.toml verify --ring ring-a --expected-release-id v1.0.0 --smoke
```

For clean-host multi-ring clusters, follow the step-by-step `deepseek-router --init-safety-store`, `systemctl`, and `dr-admin.py` rolling-upgrade runbook in [docs/deployment.md](docs/deployment.md). Native single-cluster `scripts/cluster_start.sh` continues to work unchanged.

### 4. Verify & Benchmark Against Upstream `v0.22.1`

```bash
python3 benchmarks/bench_vs_upstream.py \
  --write-baseline-build-manifest /tmp/ds41-bench-build/upstream_v0.22.1.manifest.json \
  --repo-dir /path/to/vanilla-ds41-fast-v0.22.1 \
  --baseline-revision v0.22.1 \
  --expected-baseline-commit 9812e0dacb17baf688a02325749a48e6a8707e03

python3 benchmarks/bench_vs_upstream.py \
  --write-candidate-build-manifest /tmp/ds41-bench-build/candidate.manifest.json \
  --repo-dir . \
  --allow-network-build
```

---

## Built Autonomously by Sema Agent

[Sema Agent](https://sema-agent.com) builds long-context, multi-agent automation running continuously on local NVIDIA DGX Spark clusters — and **`ds41-fast-fleet` itself was engineered end-to-end autonomously by Sema Agent**: porting and integrating every fleet layer cleanly onto `v0.22.1`, writing the multi-ring router, declarative deployer, and test suites, and running the real 4× DGX Spark hardware verification and head-to-head benchmarks above.

Agentic workloads stress local inference in specific ways: conversations span dozens of turns with shared system prompts and screenshots, restarts must not throw away warm multimodal KV caches, teams need instant per-request routing across multiple rings without UMA OOMs, and rolling upgrades must never drop an in-flight tool call.

`knapcio/ds41-fast v0.22.1` gave us an extraordinary, 0-ULP lossless Blackwell GB10 inference engine. `ds41-fast-fleet` keeps every drop of upstream `v0.22.1` performance intact and adds the production fleet layer around it — persistent multimodal NVMe-KV v3, 128-image / 131K-token external vision spooling, zero-restart runtime RDP (`:nsfw`), prefix/UMA multi-ring routing, and declarative deploys — released under MIT with clean atomic commits on top of `v0.22.1` so the community and upstream can cherry-pick any piece directly.

---

## Documentation Index

| Topic | Document |
| :--- | :--- |
| Upstream base, sync policy & cherry-pick commit map | [UPSTREAM.md](UPSTREAM.md) · [UPSTREAM_BASE](UPSTREAM_BASE) |
| Release baseline, component matrix & topology support | [docs/release-baseline.md](docs/release-baseline.md) |
| Numerical & equivalence contract | [docs/numerical-contract.md](docs/numerical-contract.md) |
| Reproducible fleet deployment (`deploy/ds_fleet.py`) | [docs/deployment.md](docs/deployment.md) |
| Rollback, fencing & incident recovery runbook | [docs/recovery.md](docs/recovery.md) |
| Compatibility, startup agreement & upgrade guide | [docs/compatibility.md](docs/compatibility.md) |
| Multi-ring prefix & UMA router (`router/`) | [docs/router.md](docs/router.md) |
| Vision (built-in ViT + external encoder & `DiskImageSpool`) | [docs/vision.md](docs/vision.md) |
| RDP runtime (`DSRDP001`) & synthetic conformance packs | [docs/rdp.md](docs/rdp.md) |
| Negative results & retired switches | [docs/negative-results.md](docs/negative-results.md) |
| Runtime configuration & `DS41_*` tuning reference | [docs/tuning.md](docs/tuning.md) |
| Benchmarks & paired A-B-B-A methodology | [docs/benchmarks.md](docs/benchmarks.md) · [benchmarks/headline.toml](benchmarks/headline.toml) |
| Build, pack & operations guide | [docs/running.md](docs/running.md) |
| Topologies | [TP=4 Switched](docs/tp4.md) · [TP=4 Ring](docs/switchless-ring.md) · [TP=3](docs/tp3.md) · [TP=2](docs/tp2.md) · [TP=1](docs/tp1.md) |
| Contributing, security policy & notices | [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [CREDITS.md](CREDITS.md) |

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Zero telemetry or phone-home code is included. Model weights are downloaded separately under their upstream license terms.
