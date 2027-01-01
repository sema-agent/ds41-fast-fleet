# Residual-Stream Directional Projection (RDP) Runtime

`ds41-fast-fleet` adds a zero-copy-overhead **Residual-Stream Directional Projection (RDP)** runtime (`include/ds41_rdp.hpp`, `src/ds41_rdp.cpp`, `front/src/rdp.rs`) supporting per-request dynamic steering, `:nsfw` tier routing, and strict baseline isolation on DeepSeek-V4.1-Flash-1214.

## 1. Architecture & Isolation Guarantees

- **Zero Cost When Inactive (`λ = 0`):** Requests not selecting an RDP adapter tier execute the unmodified target forward pass with **0-ULP** bit-exact output and zero extra GPU kernels. `/health/load` unconditionally advertises `rdp_selector_contract: 2`, `rdp_allow` (`[0.0]` when disabled), and a 128-bit CSPRNG `worker_instance_id` matching the `X-DS-Worker-Instance` response header.
- **Per-Request Routing (`:nsfw` Alias & `custom_params.rdp_lambda`):** Callers select steering per request via the configured model alias suffix (e.g. `<model>:nsfw`) or explicit `custom_params.rdp_lambda`. `deepseek-router` enforces a unified per-client-key `ConsumerKey::allows_canonical` check across `POST` and `/v1/models` (returning HTTP `403 permission_error` on unauthorized tiers), uses bounded 1-handshake `X-DS-Handshake: 1` (`Connection: keep-alive` -> single `POST` -> `Connection: close`) transport probing with cumulative request-index coverage persisted in `SafetyStore`, and returns HTTP `503` fail-closed on unverified transport mismatches.
- **Per-Request Cache Isolation:** Mixed batches containing baseline (`λ = 0`) and RDP-steered (`λ > 0`) requests never cross-contaminate KV caches, prefix-cache entries, or speculative drafts. Prefix keys incorporate the active RDP identity hash so baseline and steered conversations stay cleanly partitioned.
- **Fail-Closed Binary Loader (`DSRDP001`):** `.dsrdp` adapter packs are verified at load time for magic header (`DSRDP001`), schema version, dimension match (`H = 5120`), finite weights, and SHA-256 integrity. Invalid packs refuse startup with exit code `78` (`test_rdp_exit78_host`).
- **Attention & FFN Hooks:** Supports rank-`K` directional projections across selected transformer layers (attention output and/or FFN output hooks) compatible with TP=4 collectives and speculative verification.

## 2. Public Conformance Testing (Without Private Weights)

Production alignment adapter weights are **not** bundled in this repository; operators supply and govern their own adapter packs. To verify the RDP loader, fail-closed checks, request isolation, and serving overhead on any cluster, generate a deterministic full-rank orthonormal synthetic `.dsrdp` pack:

```bash
# Self-test generator & binary format verifier (k = 1..4)
python3 benchmarks/make_synthetic_rdp.py --self-test

# Generate a deterministic synthetic pack for Track T0.3 & Track T4
python3 benchmarks/make_synthetic_rdp.py \
  --out /tmp/synthetic_test.dsrdp \
  --parts attn \
  --rank-k 2 \
  --strength 0.05
```

> **Scope note:** `benchmarks/make_synthetic_rdp.py` produces deterministic finite orthonormal tensors solely to validate the `DSRDP001` binary contract, baseline isolation (`T0.3`), and runtime throughput overhead (`T4`). It does **not** represent real alignment quality.

## 3. Offline Verification Targets

```bash
make test-host   # Includes test_rdp_math_host, test_rdp_loader_host, test_rdp_exit78_host
```
