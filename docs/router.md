# Multi-Ring Prefix- & UMA-Memory-Aware Router (`router/`)

`deepseek-router` (`router/`) is a lightweight, standalone Rust reverse proxy designed to front one or more `ds41-serve` TP rings behind a single OpenAI + Anthropic API endpoint.

## 1. Key Capabilities

- **Prefix-Locality Routing:** Tracks normalized prompt prefix hashes across rings and routes multi-turn follow-ups and shared-system-prompt traffic back to the ring holding the warm KV cache.
- **UMA Memory-Pressure Shielding:** Polls each ring's `/health/load` (minimum `MemAvailable` across all ranks, active slots, queued requests, and host-credit floor) and shields rings approaching memory limits by steering new requests to healthier sibling rings. For default router admission (`allow_legacy_unverified_credit=false`), rank 0 of each TP4 ring must pass four distinct rank keys via `--load-hosts` (e.g. `r0,r1,r2,r3`, which `scripts/cluster_start.sh` sets automatically via `DS41_LOAD_HOSTS` on TP4) matching the ring's `expected_hosts` list in `--workers-json` / `POST /workers`, so `/health/load` reports `engine_load_supported=true` and verified per-rank memory credit.
- **Fail-Closed Startup & Admin Security:** Contains **zero** hardcoded private worker IPs or credentials. `--allowed-worker-urls` and admin key files are unconditionally required; starting without `--workers-json` (or with `[]`) exits with `EX_CONFIG` (`78`) unless `--bootstrap-empty` is explicitly passed. Separates the data plane (`--data-host`/`--data-port`) from a loopback-bound authenticated admin plane (`--admin-host`/`--admin-port`).
- **Live Ring Management & Drain Control:** Supports hot adding/removing rings without dropping in-flight streams via `router/scripts/dr-admin.py` (with declarative config rendering and read-only verification in `deploy/ds_fleet.py`).

## 2. Building & Testing

```bash
cd router
cargo test --locked
cargo build --release --locked
```

## 3. HTTP Endpoints

### Data Plane

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health`, `GET /liveness` | Router process liveness |
| `GET /readiness` | Returns `200` when at least one healthy worker ring is routable |
| `GET /v1/models` | Aggregated model list |
| `POST /v1/chat/completions` | OpenAI Chat Completions streaming & non-streaming proxy |
| `POST /v1/messages`, `/anthropic/v1/messages`, `/v1/messages/count_tokens`, `/anthropic/v1/messages/count_tokens` | Anthropic Messages & token-count proxy |

> **Direct-only endpoints:** `POST /v1/responses` and `POST /v1/completions` are served directly by `ds41-serve` and are **not** routed by `deepseek-router`.

### Admin Plane (Bind to Loopback Only)

| Method & Path | Purpose |
| :--- | :--- |
| `GET /metrics` | Prometheus metrics (routing decisions, cache affinity hits, errors, worker load) |
| `GET /workers` | Current registered rings and health/load snapshots |
| `POST /workers` | Dynamically register a worker ring (must match `--allowed-worker-urls`) |
| `DELETE /workers/{id}` | Initiate graceful removal (`HTTP 202`); poll `GET /workers` until absent |
| `POST /workers/{id}/reset-latches` | Clear circuit-breaker / error latches after recovery |
| `POST /admin/drain` / `POST /admin/undrain` | Global router drain toggle |
| `GET /admin/drain-status` | Active in-flight stream counts during drain |
| `GET /admin/recent-decisions` | Bounded ring buffer of recent routing decisions (zero prompt text) |

## 4. Validating Single-Ring vs. Dual-Ring Topologies

- **4-Node Lab (`T6a` / `T6b`):** A 4-node DGX Spark cluster validates single-ring proxy overhead (`T6a`) and multi-ring admin telemetry observation (`T6b`, requiring at least two registered workers via a secondary stub backend). Drain, stop-fence, and failover safety state transitions are tested directly in `router/` (`cargo test --locked`) and `router/scripts/test_dr_admin.py`.
- **8-Node Dual-Ring HA (`T6c`):** Full production 2×TP4 live failover throughput requires 8 physical nodes (two independent TP4 rings) and is explicitly tracked as a separate validation scope (`T6c`).
