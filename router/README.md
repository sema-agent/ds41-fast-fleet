# `deepseek-router` — Multi-Ring Prefix- & UMA-Memory-Aware Router

Standalone MIT-licensed Rust reverse proxy for fronting one or more `ds41-serve` TP rings behind a unified OpenAI (`POST /v1/chat/completions`, `GET /v1/models`), Anthropic (`POST /v1/messages`, `POST /anthropic/v1/messages`, `POST /v1/messages/count_tokens`, `POST /anthropic/v1/messages/count_tokens`), health (`/health`, `/liveness`, `/readiness`), and admin (`/metrics`, `/workers`, `/admin/*`) API.

> **Endpoint scope**: `POST /v1/responses` and `POST /v1/completions` are served directly by `ds41-serve` and are not routed by `deepseek-router`.

## Build & Test

```bash
cargo test --locked
cargo build --release --locked
```

## Fail-Closed Configuration

`deepseek-router` ships with **zero** hardcoded private IPs, hostnames, or credentials. `--allowed-worker-urls` (`ALLOWED_WORKER_URLS`) is **unconditionally required**; `--bootstrap-empty` permits starting with an empty/missing `--workers-json` for management-only bootstrap while keeping `--allowed-worker-urls` and admin key files mandatory:

| `--allowed-worker-urls` | `--workers-json` | `--bootstrap-empty` | Startup Result |
| :--- | :--- | :--- | :--- |
| Missing / empty | Any | Either | Exit `78` (`EX_CONFIG`) |
| Present | Missing | No | Exit `78` (`EX_CONFIG`) |
| Present | Empty (`[]`) | No | Exit `78` (`EX_CONFIG`) |
| Present | Missing or `[]` | Yes | Accepted (management-only until workers added) |
| Present | Valid non-empty list | No | Accepted |

Example launch (replace RFC 5737 addresses and provide `0600` key files):

```bash
./target/release/deepseek-router \
  --data-host 127.0.0.1 --data-port 8080 \
  --admin-host 127.0.0.1 --admin-port 18080 \
  --allowed-worker-urls http://198.51.100.11:8199,http://198.51.100.21:8199 \
  --workers-json '[{"id":"ring-a","url":"http://198.51.100.11:8199"},{"id":"ring-b","url":"http://198.51.100.21:8199"}]'
```

## Operational CLI

`router/scripts/dr-admin.py` talks to the loopback admin port for inspecting `/workers`, `/metrics`, `/admin/recent-decisions`, and initiating graceful drains. For transactional multi-node fleet upgrades with persistent fencing and sibling capacity gates, see [`deploy/README.md`](../deploy/README.md) and [`docs/router.md`](../docs/router.md).
