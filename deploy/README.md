# `deploy/` — Declarative Fleet Config, Rendering & Read-Only Verification Kit

Zero-external-dependency Python 3.11+ deployment kit (`tomllib` stdlib) for reproducible single-ring and multi-ring `ds41-fast` + `deepseek-router` clusters.

`deploy/` intentionally separates **deterministic configuration & verification** from **host orchestration**: `ds_fleet.py` validates topology/switch/memory contracts, generates local `0600` keys, renders immutable per-host bundles with `SHA256SUMS`, and runs read-only `preflight` / `status` / `verify` checks. Actual rollouts, rolling drains, and rollbacks execute transparent standard commands (`rsync`/`install`, `systemctl`, `router/scripts/dr-admin.py`, and `deepseek-router --inspect-safety-store`) documented in [docs/deployment.md](../docs/deployment.md) and [docs/recovery.md](../docs/recovery.md).

## Contents

| Path | Purpose |
| :--- | :--- |
| `ds_fleet.py` | Declarative CLI (6 subcommands): `validate`, `init-keys`, `render`, `preflight`, `status`, `verify` |
| `fleet_contract.py` | C++-parity switch/profile/memory contract validator & UMA host-credit floor invariants |
| `switch_registry.json` | Machine-checked single source of truth for release switches, valid values, and profile contracts |
| `profiles/*.conf` | Three shipped TP=4 profile environment files (`tp4-strict-cold`, `tp4-strict-decode-reuse`, `tp4-low-ttft-ced128`) |
| `cluster.toml.example` | Example single-ring TP=4 manifest (RFC 5737 placeholder IPs) |
| `multi-ring.toml.example` | Example dual-ring + `deepseek-router` manifest (RFC 5737 placeholder IPs) |
| `systemd/*.tmpl` | Hardened `systemd` unit templates (`ds41-rank@.service.tmpl`, `deepseek-router.service.tmpl`, `ds-diag-expire`) |
| `verify_release_bundle.py` | 4-artifact release bundle verifier (`ds41-serve`, `libds41_fast.so`, `deepseek-router`, `dr-admin.py`) |
| `test_ds_fleet.py` | Offline unit test suite covering contract parity, key safety, deterministic rendering, `SHA256SUMS`, and read-only probe verification |

## Quick Verification

```bash
python3 -m unittest discover -s deploy -p 'test_*.py' -v
python3 deploy/ds_fleet.py --config deploy/cluster.toml.example validate
python3 deploy/ds_fleet.py --config deploy/multi-ring.toml.example validate
```

See [docs/deployment.md](../docs/deployment.md) and [docs/recovery.md](../docs/recovery.md) for full deployment, rolling upgrade, and recovery runbooks.
