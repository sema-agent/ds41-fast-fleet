# Security Policy

## Deployment Security Baseline

1. **Bind `ds41-serve` and `deepseek-router` admin ports to loopback or private management networks only.** `ds41-serve` does not implement multi-tenant authentication when exposed directly; place `deepseek-router` or an authenticated reverse proxy in front of production rings.
2. **Never commit credentials or cluster-specific secret files.** Use `deploy/ds_fleet.py init-keys` to provision `0600` key files directly on target hosts. All `DS41_NVME_KV_DIR` and `DS41_IMG_SPOOL_DIR` paths must be mode `0700`, owned by the service user, and never symlinks.
3. **Router fail-closed startup:** `deepseek-router` unconditionally requires `--allowed-worker-urls` and valid admin key files (`EX_CONFIG`, exit `78` if missing). `--bootstrap-empty` permits an empty initial worker list only when an explicit allowlist and admin keys are configured. Do not disable SSRF / worker-URL allowlist checks.
4. **Prefix-cache isolation:** Cached prefixes are shared across requests with the same `cache_salt`. For untrusted multi-tenant callers, enforce per-tenant `cache_salt` or disable shared caching (`DS41_PREFIX_PARK=0`).
5. **Image input hygiene:** Remote URLs and local `file://` image paths are rejected by `ds41-serve` to prevent SSRF; only inline base64 PNG/JPEG payloads bounded by strict pixel and memory limits are accepted.
6. **Zero telemetry:** `ds41-fast-fleet` (`ds41-serve`, `libds41_fast.so`, `deepseek-router`, `ds_fleet.py`, and `benchmarks/`) sends zero analytics, usage pings, or phone-home traffic.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via GitHub Security Advisories on this repository rather than opening a public issue. Include reproduction steps, affected commit SHA, and topology details.
