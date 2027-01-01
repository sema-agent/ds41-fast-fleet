# Reproducible Fleet Deployment (`deploy/ds_fleet.py`)

Repeatability and auditability are first-class requirements of this release. `deploy/ds_fleet.py` is a zero-external-dependency (Python 3.11+ stdlib `tomllib`) declarative configuration validator, local key generator, deterministic bundle renderer, and read-only verification CLI for single-ring and multi-ring DGX Spark clusters.

Rather than hiding multi-host `systemd` and router mutations inside a custom SSH transaction daemon, `ds_fleet.py` strictly separates **deterministic rendering & read-only checks** from **host orchestration**. Operators apply rendered bundles using standard tools (`rsync`/`install`, `ln -sfn`, `systemctl`, `router/scripts/dr-admin.py`, and `deepseek-router --inspect-safety-store`) or feed the rendered bundle directly into Ansible / CI.

## 1. Design Guarantees

- **Strict C++-Parity Contract Validation (`validate`):** Validates `cluster.toml` / `multi-ring.toml` against `deploy/switch_registry.json` and `deploy/profiles/*.conf`, enforcing strict TOML booleans, non-root `service_user`, non-loopback `allow_remote_bind` parity, numeric `tcp://IP:PORT` external vision endpoints, colon-free `model_name`/`model_aliases`, loopback `router.admin_host`, `.db` `router.state_path`, router diagnostic bounds (`ttl 1..=72h`, `max_mib 64..=16384`, privacy-safe `--diag-events-only` default unless `diag_capture_bodies = true`), canonical frontend RDP tiers (`[0.0, 1.0]`), retired `DS41_PAGE_KINDS_EXPERT_ADOPT=0`, H8 4-switch guard, two-pass UMA memory floor invariants (`DS41_MIN_FREE_MIB >= host_credit_floor_mib`, `DS41_PAGE_KINDS_KEEP_FREE_MIB >= DS41_MIN_FREE_MIB + 512`, exact round-trip `router.mem_low_hard_gib * 1024 == host_credit_floor_mib`), and zero per-host path or TCP port collisions.
- **Zero-Leak Local Key Generation (`init-keys`):** Generates `0600` key files inside a `0700` local directory (never printing plaintext secrets to stdout or manifests), keeping the router's `LANE_API_KEY` identical to every ring rank-0 `api_key_file`, and emitting valid JSONL `router-client-keys` and admin `router-cp-keys`.
- **Deterministic Per-Host Bundles & `SHA256SUMS` (`render --out <dir>`):** Renders per-host `host-credit.env` (host-wide `DS41_HOST_CREDIT_SHM`, `DS41_HOST_CREDIT_FLOOR_MIB`, `DSGB10_HOST_CREDIT_FLOOR_MIB`, `DS41_MIN_FREE_MIB`), per-ring/rank `env.conf` (strictly omitting host-credit variables), `launch_spec.json`, concrete `systemd` units (`ds41-rank-<ring>-rank<N>.service`, `deepseek-router.service`, and conditional `ds-diag-expire.{service,timer}`), router `workers.env` / `workers.json` (supporting `--exclude-ring <id>` for restart-safe rolling maintenance), `manifest.json`, and a GNU-compatible `SHA256SUMS` file. Renders serialize per destination via `flock`, use no-replace publication for absent targets, refuse non-bundle directories/unrelated files/symlinks/cwd ancestors on `--force`, and re-validate any displaced backup before cleanup.
- **Non-Destructive Profile-Scoped NVMe-KV Namespaces:** Each profile writes to `<nvme_kv_root>/<cache_compat_namespace>/` (`strict-cold-v1`, `strict-decode-reuse-v1`, `ced128-v1`), preserving warm caches when testing or rolling back across profiles.
- **Read-Only Readiness & Contract Verification (`preflight`, `status`, `verify`):** Uses single-line shell-quoted `BatchMode=yes` read-only SSH probes (zero host mutations, no proxy traversal) to verify binaries, `ldd` shared libraries, weight/RDP packs on every participating rank, `MemAvailable`, NVMe disk headroom, RDMA devices, `0600` key permissions & cross-host lane-key SHA-256 parity, active release symlinks & `/proc/<pid>/exe`, `/health/load` numerical attestations (`math_prov_sig`, `sched_switches.reuse_exact`, `disk_tier_active`, exact rank keys/freshness/floor/`>= 16 MiB` cold credit headroom, strict numeric `rdp_allow`), mode-specific `/health/vision` payloads, live router persistent safety-store ownership (`active_run=true`, locked `store_lock_uncontested=false`, exact `resolved_db_path`, matching `safety_store_id`), conditional `ds-diag-expire.timer` liveness, `--off-pool` stop-fence & concurrent-admission checks, and optional 1-token `--smoke` inference.

## 2. Clean-Host Deployment Runbook

### Step 1 — Validate Manifest, Generate Keys, and Render Bundle

```bash
# 1. Copy and edit a cluster manifest (replace RFC 5737 example IPs)
cp deploy/cluster.toml.example my-cluster.toml
# Or for a dual-ring (2xTP4) + router topology:
cp deploy/multi-ring.toml.example my-fleet.toml

# 2. Verify build artifacts offline (all 4 binaries/scripts: SHA-256, CLI/protocol flags, ELF + native symbols;
#    live DS41_ABI_VERSION & CUDA/RoCE runtime checks are gated by target-host startup + `ds_fleet.py verify`)
python3 deploy/verify_release_bundle.py --artifacts-dir ./build-artifacts --require-all-four

# 3. Validate manifest, profile parity, memory floors, and path/port uniqueness
python3 deploy/ds_fleet.py --config my-fleet.toml validate

# 4. Generate 0600 key files OUTSIDE the git checkout (secret values are never printed)
KEYS_DIR="$HOME/.ds41-fleet-keys"
python3 deploy/ds_fleet.py --config my-fleet.toml init-keys --out "$KEYS_DIR"

# 5. Render initial per-host configs (ranks + bootstrap), systemd units, and SHA256SUMS
python3 deploy/ds_fleet.py --config my-fleet.toml render --out ./bundle-init --release-id v1.0.0
(cd ./bundle-init && sha256sum -c SHA256SUMS)
```

### Step 2 — Stage Binaries, Keys, and Rendered Files

On each **rank host** (`ring-a` ranks `0..3`, `ring-b` ranks `0..3`), install the **root-owned immutable** release directory (never writable by `service_user`), flip `current`, install `host-credit.env` and the `systemd` unit, separate writable runtime/cache directories owned by `ds41`, and (on rank 0 only) install the `0600` lane key inside a non-service-writable `0750 root:ds41` secrets directory:

```bash
# Example for ring-a rank 0 on 198.51.100.11 (repeat per host using ./bundle-init/manifest.json & "$KEYS_DIR/keys-manifest.json")
# Immutable release tree & static config (root:root, NOT writable by ds41):
sudo install -d -m 0755 -o root -g root \
  /opt/ds41-fleet /opt/ds41-fleet/rings /opt/ds41-fleet/rings/ring-a /opt/ds41-fleet/rings/ring-a/releases \
  /opt/ds41-fleet/rings/ring-a/releases/v1.0.0/{bin,lib,env} \
  /etc/ds41-fleet /run/ds41-fleet
sudo install -d -m 0750 -o root -g ds41 /etc/ds41-fleet/secrets
# Separate service-writable NVMe cache root (ds41-serve creates profile subdirs as 0700):
sudo install -d -m 0750 -o ds41 -g ds41 /var/cache/ds41-nvme-kv

sudo install -m 0755 -o root -g root ./build-artifacts/ds41-serve      /opt/ds41-fleet/rings/ring-a/releases/v1.0.0/bin/ds41-serve
sudo install -m 0755 -o root -g root ./build-artifacts/libds41_fast.so /opt/ds41-fleet/rings/ring-a/releases/v1.0.0/lib/libds41_fast.so
sudo install -m 0644 -o root -g root ./bundle-init/hosts/198.51.100.11/rings/ring-a/rank0/env.conf \
  /opt/ds41-fleet/rings/ring-a/releases/v1.0.0/env/rank0.env
sudo ln -sfn /opt/ds41-fleet/rings/ring-a/releases/v1.0.0 /opt/ds41-fleet/rings/ring-a/current
sudo install -m 0644 -o root -g root ./bundle-init/hosts/198.51.100.11/host-credit.env /etc/ds41-fleet/host-credit.env
sudo install -m 0644 -o root -g root ./bundle-init/hosts/198.51.100.11/systemd/ds41-rank-ring-a-rank0.service \
  /etc/systemd/system/ds41-rank-ring-a-rank0.service
# Rank 0 only (0600 owned by service_user inside root:ds41 0750 secrets dir):
sudo install -m 0600 -o ds41 -g ds41 "$KEYS_DIR/lane.api-key" /etc/ds41-fleet/secrets/ring-a.api-key
```

On the **router host** (`198.51.100.10`, when `[router] enabled = true`), stage **root-owned immutable** binaries, `dr-admin.py`, and static config directories (keeping only `/var/lib/deepseek-router` and any optional diagnostic capture directory writable by `ds41`), initialize the persistent SQLite safety store as the non-root `service_user`, pin its `safety_store_id`, and install the rendered router unit (plus the conditional diagnostic expiry timer if `diag_capture_dir` is set):

```bash
# Immutable release tree & static config (root:root, NOT writable by ds41):
sudo install -d -m 0755 -o root -g root \
  /opt/ds41-fleet /opt/ds41-fleet/router /opt/ds41-fleet/router/releases \
  /opt/ds41-fleet/router/releases/v1.0.0/{bin,scripts} \
  /etc/ds41-fleet
sudo install -d -m 0750 -o root -g ds41 /etc/ds41-fleet/secrets
# Separate service-writable safety-store database directory:
sudo install -d -m 0750 -o ds41 -g ds41 /var/lib/deepseek-router

sudo install -m 0755 -o root -g root ./build-artifacts/deepseek-router /opt/ds41-fleet/router/releases/v1.0.0/bin/deepseek-router
sudo install -m 0755 -o root -g root ./build-artifacts/dr-admin.py     /opt/ds41-fleet/router/releases/v1.0.0/scripts/dr-admin.py
sudo ln -sfn /opt/ds41-fleet/router/releases/v1.0.0 /opt/ds41-fleet/router/current

sudo install -m 0600 -o ds41 -g ds41 "$KEYS_DIR/router-lane-key.env" /etc/ds41-fleet/secrets/router-lane-key.env
sudo install -m 0600 -o ds41 -g ds41 "$KEYS_DIR/router-client-keys"  /etc/ds41-fleet/secrets/router-client-keys
sudo install -m 0600 -o ds41 -g ds41 "$KEYS_DIR/router-cp-keys"      /etc/ds41-fleet/secrets/router-cp-keys

# Generate and persist INIT_OP_ID in the parent shell (reused ONLY for an idempotent retry of this exact init;
# abort immediately if uuidgen exits non-zero or emits empty output), then initialize, inspect, cross-verify
# BOTH safety_store_id and store_init_op_id without Python `assert` (safe under PYTHONOPTIMIZE / -O), render
# into a SEPARATE ./bundle-pinned directory (never reusing unpinned ./bundle-init!), verify checksums and
# --require-existing-safety-store-id, and install + reload in ONE fail-fast subshell:
INIT_UUID="$(uuidgen)" || exit 1
[ -n "$INIT_UUID" ] || { echo "uuidgen produced empty output" >&2; exit 1; }
INIT_OP_ID="init-v100-${INIT_UUID}"
(
  set -euo pipefail
  test -n "$INIT_UUID"
  INIT_JSON="$(sudo -u ds41 /opt/ds41-fleet/router/current/bin/deepseek-router \
    --init-safety-store /var/lib/deepseek-router/router-state.db \
    --mode create-fresh \
    --init-op-id "$INIT_OP_ID")"
  INSP_JSON="$(sudo -u ds41 /opt/ds41-fleet/router/current/bin/deepseek-router \
    --inspect-safety-store /var/lib/deepseek-router/router-state.db)"
  PINNED_ID="$(python3 -c '
import json, re, sys
init_d, insp_d, want_op = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
iid, sid = init_d.get("safety_store_id"), insp_d.get("safety_store_id")
init_op, insp_op = init_d.get("store_init_op_id"), insp_d.get("store_init_op_id")
if not (isinstance(iid, str) and re.fullmatch(r"[0-9a-f]{32}", iid) and iid == sid):
    raise SystemExit(f"safety_store_id mismatch: init={iid!r} inspect={sid!r}")
if init_op != want_op or insp_op != want_op:
    raise SystemExit(f"store_init_op_id mismatch: init={init_op!r} inspect={insp_op!r} want={want_op!r}")
print(iid)
' "$INIT_JSON" "$INSP_JSON" "$INIT_OP_ID")"
  python3 deploy/ds_fleet.py --config my-fleet.toml render \
    --out ./bundle-pinned --release-id v1.0.0 --safety-store-id "$PINNED_ID"
  (cd ./bundle-pinned && sha256sum -c SHA256SUMS)
  grep -Fq -- "--require-existing-safety-store-id ${PINNED_ID}" \
    ./bundle-pinned/hosts/198.51.100.10/systemd/deepseek-router.service
  sudo install -m 0644 -o root -g root ./bundle-pinned/hosts/198.51.100.10/host-credit.env /etc/ds41-fleet/host-credit.env
  sudo install -m 0644 -o root -g root ./bundle-pinned/hosts/198.51.100.10/router/workers.env /etc/ds41-fleet/router-workers.env
  sudo install -m 0644 -o root -g root ./bundle-pinned/hosts/198.51.100.10/systemd/deepseek-router.service \
    /etc/systemd/system/deepseek-router.service
  cmp -s ./bundle-pinned/hosts/198.51.100.10/systemd/deepseek-router.service /etc/systemd/system/deepseek-router.service
  sudo systemctl daemon-reload
  test "$(systemctl show -p NeedDaemonReload --value deepseek-router.service)" = "no"
  # Strict loaded-unit check (zero DropInPaths, exact executable path + full argv[], exact ordered mandatory EnvironmentFiles):
  POST_EXEC="$(systemctl show -p ExecStart --value deepseek-router.service)"
  POST_ENVF="$(systemctl show -p EnvironmentFiles --value deepseek-router.service)"
  POST_DROPINS="$(systemctl show -p DropInPaths --value deepseek-router.service)"
  python3 - ./bundle-pinned/hosts/198.51.100.10/systemd/deepseek-router.service "$POST_EXEC" "$POST_ENVF" "$POST_DROPINS" "$PINNED_ID" <<'PY'
import pathlib, re, shlex, sys
unit_src, p_exec, p_envf, p_dropins, want_ssid = sys.argv[1:]
if p_dropins.strip():
    raise SystemExit(f"unexpected DropInPaths: {p_dropins!r}")
unit_lines = pathlib.Path(unit_src).read_text(encoding="utf-8").splitlines()
want_argv = shlex.split([ln[len("ExecStart="):].strip() for ln in unit_lines if ln.startswith("ExecStart=")][0])
want_env_files = [ln[len("EnvironmentFile="):].strip() for ln in unit_lines if ln.startswith("EnvironmentFile=")]
m_ex = re.fullmatch(
    r"\s*\{\s*path=([^;{}]+?)\s*;\s*argv\[\]=([^;{}]+?)\s*;\s*ignore_errors=(yes|no)"
    r"(?:\s*;\s*(?:start_time|stop_time|pid|code|status|flags)=[^;{}]*)*\s*\}\s*",
    p_exec,
)
if not m_ex or m_ex.group(3) != "no" or m_ex.group(1).strip() != want_argv[0] or shlex.split(m_ex.group(2).strip()) != want_argv:
    raise SystemExit(f"loaded ExecStart mismatch: {p_exec!r}")
if f"--require-existing-safety-store-id" not in want_argv or want_ssid not in want_argv:
    raise SystemExit("pinned safety_store_id missing from verified argv")
env_pairs = re.findall(r"(\S+)\s+\(ignore_errors=(yes|no)\)", p_envf)
if not env_pairs or " ".join(f"{p} (ignore_errors={ig})" for p, ig in env_pairs) != " ".join(p_envf.split()):
    raise SystemExit(f"malformed loaded EnvironmentFiles: {p_envf!r}")
if any(ig != "no" for _, ig in env_pairs) or [p for p, _ in env_pairs] != want_env_files:
    raise SystemExit(f"loaded EnvironmentFiles mismatch: {env_pairs!r}")
PY
)
# Read the verified pinned store ID back from the loaded systemd unit for Step 3 verify:
SAFETY_STORE_ID="$(systemctl show -p ExecStart --value deepseek-router.service | \
  python3 -c 'import re,sys; m=re.search(r"--require-existing-safety-store-id\s+([0-9a-f]{32})", sys.stdin.read()); (print(m.group(1)) if m else sys.exit("missing pinned safety_store_id in ExecStart"))')"

# Only when router.diag_capture_dir is non-empty (0700 directory; --diag-events-only is enabled by default;
# set router.diag_capture_bodies = true ONLY with explicit retention & access approval):
# sudo install -d -m 0700 -o ds41 -g ds41 <diag_capture_dir>
# sudo install -m 0644 -o root -g root ./bundle-pinned/hosts/198.51.100.10/systemd/ds-diag-expire.{service,timer} /etc/systemd/system/
```

### Step 3 — Preflight, Start, and Verify

```bash
# 1. Read-only preflight across all hosts (binaries, ldd, packs, RAM, disk, RDMA, 0600 key parity).
#    Do NOT start ranks or router unless preflight exits 0!
(
  set -euo pipefail
  python3 deploy/ds_fleet.py --config my-fleet.toml preflight
)

# 2. ONLY after preflight exits 0, reload systemd and start all ranks (worker ranks 1..3 + rank 0) + router:
#    On each rank host:   sudo systemctl daemon-reload && sudo systemctl enable --now ds41-rank-ring-a-rank<N>.service
#    On the router host:  sudo systemctl daemon-reload && sudo systemctl enable --now deepseek-router.service
#    (If router.diag_capture_dir is set, also run: sudo systemctl enable --now ds-diag-expire.timer)

# 3. Verify live status, release symlinks, /proc/pid/exe, numerical attestations, router persistence & 1-token smoke
python3 deploy/ds_fleet.py --config my-fleet.toml status
python3 deploy/ds_fleet.py --config my-fleet.toml verify \
  --expected-release-id v1.0.0 \
  --expected-router-release-id v1.0.0 \
  --expected-safety-store-id "$SAFETY_STORE_ID" \
  --smoke
```

## 3. Zero-Downtime Dual-Ring Rolling Upgrade Runbook

To upgrade `ring-a` from `v1.0.0` to `v1.0.1` while `ring-b` serves live traffic (remaining restart-safe even if `deepseek-router` restarts mid-window), follow the single-source-of-truth safety invariants in [Recovery §0](recovery.md) (Rules 0.1–0.4):

1. **Pre-stage `/opt/ds41-fleet/rings/ring-a/releases/v1.0.1/{bin,lib,env}`** on all 4 ranks of `ring-a` (do not flip `current` yet), and inspect live router + durable SQLite state read-only:
   ```bash
   ADMIN="python3 /opt/ds41-fleet/router/current/scripts/dr-admin.py --admin-url http://127.0.0.1:29000 --cp-key-file /etc/ds41-fleet/secrets/router-cp-keys --structured"
   $ADMIN drain-status
   $ADMIN workers
   sudo -u ds41 /opt/ds41-fleet/router/current/bin/deepseek-router --inspect-safety-store /var/lib/deepseek-router/router-state.db
   ```
   Verify `SAFETY_STORE_ID` and `ROUTER_STATE_PATH` agree across live `/workers`, `--inspect-safety-store`, and the loaded systemd unit (hard-stop per [Recovery §0 Rule 0.1](recovery.md) if they disagree!). Confirm sibling `ring-b` is `eligible == true` and `routable_cold == true`, `clean_shutdown_allowed == true`, `safety_store_dirty == false`, and `ring-a` has `pending_delete_op == null`, `pending_fence_retraction == null`, `removal_commit_in_flight == false`, and `state != "draining"`. Record `ROUTER_RUN_ID`, `admit_generation`, `ring-a`'s `REG_GEN`, `ORIG_DEL_GEN`, and `url`.
2. **Atomically render, checksum-verify, store-pin-verify, and install the restart-safe `ring-a`-excluded startup config BEFORE requesting removal** using the single fail-fast per-transaction `mktemp -d` workflow in [Recovery §0 Rule 0.3](recovery.md) (`FLEET_CFG="my-fleet.toml"`, `TARGET_RELEASE="v1.0.1"`, `ROUTER_HOST_DIR="198.51.100.10"`, `EXPECT_EXCLUDED_JSON='["ring-a"]'` — or ALL non-surviving rings per Rule 0.2 — `EXPECT_BOOTSTRAP_EMPTY="false"`, `CONFIRMED_FULL_RESTORE="no"`).
   *(Installing the excluded startup file first eliminates the crash window where `deepseek-router` commits a stop fence and restarts while `ring-a` is still in `WORKERS_JSON`, which exits `78` / `EX_CONFIG` at `router/src/engine.rs:11386-11395`.)*
3. **Abort / early-restart safety (governed strictly by [Recovery §0 Rules 0.1–0.3](recovery.md)):**
   - **Pre-removal abort (BEFORE Step 4 `$ADMIN remove`):** confirm [Recovery §0 Rule 0.2](recovery.md) positive live+durable restoration gate, then restore full `workers.env` via Rule 0.3 (`CONFIRMED_FULL_RESTORE="yes"`) and run `ds_fleet.py verify --ring ring-a`.
   - **Post-removal cancellation (AFTER Step 4 `$ADMIN remove` sent, even if ambiguous or timed out):** **KEEP the excluded startup config installed!** Call `$ADMIN delete-abort --worker-id ring-a --delete-op-id "$DEL_OP_ID" --expected-delete-gen "$ORIG_DEL_GEN" --expected-run-id "$ROUTER_RUN_ID" --expected-reg-gen "$REG_GEN"`. On ANY HTTP `409`/`500` or timeout, classify strictly per **[Recovery §0 Rule 0.1](recovery.md)** (store-identity hard-stop -> bounded 60 s wait + Storage-Failure Escalation -> `unresolved_named_prepub_reservation` reconciliation -> all 4 Case 0 prongs a–d INCLUDING latched `clean_shutdown_allowed == false` and two-snapshot settled live-vs-disk safety-store disagreement!). Because an immediate idle-worker Stage 2 retraction (`router/src/server.rs:15490-15503, 12430-12442`) leaves `delete_generation` unchanged, NEVER restore `ring-a` into `workers.env` without BOTH Rule 0.2's positive live+durable gate AND proof that `delete_generation > $ORIG_DEL_GEN` (via fresh `$ADMIN workers` or HTTP `200` `delete-abort`). If `deepseek-router` restarts after Step 2 and before Step 4 created a fence, follow [Recovery §2.3 Path 0](recovery.md).
4. **Gracefully drain & remove `ring-a` with unique per-transaction op IDs, ALL FIVE rolling-delete guards, and a stop fence:**
   ```bash
   TX_TAG="$(date -u +%Y%m%dT%H%M%SZ)"
   DEL_OP_ID="upg-ring-a-v101-${TX_TAG}"
   SF_OP_ID="sf-ring-a-v101-${TX_TAG}"
   ACTIVE_SF_OP_ID="$SF_OP_ID"
   $ADMIN remove ring-a \
     --delete-op-id "$DEL_OP_ID" \
     --expected-delete-gen "${ORIG_DEL_GEN:?}" \
     --expected-run-id "${ROUTER_RUN_ID:?}" \
     --expected-reg-gen "${REG_GEN:?}" \
     --expected-url "http://198.51.100.11:8000" \
     --hold-stop-fence \
     --stop-fence-op-id "$SF_OP_ID"
   ```
   *(On HTTP `409`/`500` or timeout, classify strictly per [Recovery §0 Rule 0.1](recovery.md) before retrying or cancelling.)*
5. **Confirm committed stop fence, clean unsettled/quarantine state, AND engine quiescence BEFORE stopping any rank:**
   Poll `$ADMIN workers` and `--inspect-safety-store` and verify ALL THREE conditions:
   1. `ring-a` is absent from `workers[]`, `pending_add_ids`, `pending_add_endpoints`, `unsettled_worker_writes`, and `quarantined_startup_workers`, `clean_shutdown_allowed == true`, `safety_store_dirty == false`, AND `unclean_coverage_reconciled_epoch == unclean_crash_epoch`;
   2. Both live `endpoint_stop_fences[]` and durable `active_stop_fences[]` show `http://198.51.100.11:8000` with `worker_id == "ring-a"`, `op_id == "$ACTIVE_SF_OP_ID"`, `clearing_by == null`, **`removal_committed == true`**, and EITHER **`coverage_verified == true`** (`auth_mode == "coverage_verified"`) OR authorized Path B **`auth_mode == "maintenance_force_lease"`** (`draining == false`, Path B Step B3 survivor coverage verified or logged approval);
   3. Rank 0 `/health/load` (`curl -s http://198.51.100.11:8000/health/load`) reports `active_slots == 0 && queued_reqs == 0`.

   > **Incident / non-2xx guard (check in STRICT order per [Recovery §0 Rule 0.1](recovery.md)):**
   > 1. **FIRST — Rule 0.1 Classification (Store-Identity Hard-Stop -> Bounded 60 s Wait / Storage-Failure Escalation including `safety_store_dirty` -> `unresolved_named_prepub_reservation` Reconciliation -> Case 0 Prongs a–d):** if settled (`in_flight_admin_writes == 0 && in_flight_probes == 0 && pending_settlement == 0`) AND ANY Case 0 prong holds (`unresolved_delete_stop_fence` / `unresolved_finalize_stop_fence` / `unresolved_clear_stop_fence` / `unresolved_stop_fence_acquire` / `unresolved_quarantine_recovery` / `safety_store_error`, persistent `removal_commit_in_flight == true`, irrevocably latched `safety_store_dirty == true` over healthy storage / `clean_shutdown_allowed == false` / >60 s persistence stall, OR two-snapshot settled live-versus-disk safety-store disagreement) -> do NOT call `clear-stop-fence`, `finalize-stop-fence`, or `undrain`; follow [Recovery §1 Case 0 & §0 Rules 0.2–0.4](recovery.md) (exclude ALL non-surviving members via Rule 0.3 -> external traffic hold upstream of `data_port` before restart -> restart -> fresh Case 0 lease + 5-counter quiescence gate -> drain-compatible Path 0/A/B -> undrain & positively confirm `draining == false` while keeping external hold active -> undrained Path C -> verify reconciliation -> remove external hold; pass `--also-excluded-ring <r>` only for committed-fenced siblings).
   > 2. **SECOND — Clean Stage 2 pending retraction (`pending_fence_retraction != null`, zero Case 0 prongs):** do NOT stop ranks or call `finalize-stop-fence`; follow [Recovery §1 Subcase B-retract](recovery.md) (`$ADMIN clear-stop-fence`, carrying `--owner`/`--expected-generation` if drained).
   > 3. **THIRD — Clean Stage 3 pending finalization or absent fence (zero Case 0 prongs):** do NOT stop ranks; follow [Recovery §2.3](recovery.md) (Path 0 -> Path A or Path B + Path C; for never-registered reservation-only endpoints follow Rule 0.1 item 3 without `acquire-stop-fence`), update `ACTIVE_SF_OP_ID`, and re-verify Step 5.
6. **Cut over `ring-a` ranks (`0..3`):**
   Stop rank 0 first, then ranks `1..3` (`sudo systemctl stop ds41-rank-ring-a-rank<N>.service`), flip `sudo ln -sfn /opt/ds41-fleet/rings/ring-a/releases/v1.0.1 /opt/ds41-fleet/rings/ring-a/current` on all 4 ranks, install any updated unit file + `sudo systemctl daemon-reload`, and start all 4 ranks (`sudo systemctl start ds41-rank-ring-a-rank<N>.service`).
7. **Verify `ring-a` off-pool (validates initial router snapshot BEFORE any rank probe/smoke, then verifies ranks, live loaded & on-disk lane-key parity, rank-key/freshness/timestamp/headroom attestations, vision mode, smoke, restart-safe unit & `workers.env`, finalized live+durable stop fence, reconciled crash epochs, zero durable/live pending admissions, sibling identity/health, AND post-verify router stability):**
   ```bash
   python3 deploy/ds_fleet.py --config my-fleet.toml verify \
     --ring ring-a \
     --off-pool \
     --expected-stop-fence-op-id "${ACTIVE_SF_OP_ID:?}" \
     --expected-release-id v1.0.1 \
     --expected-router-release-id "${ROUTER_RELEASE_ID:?}" \
     --expected-safety-store-id "${SAFETY_STORE_ID:?}" \
     --smoke
     # Append --allow-maintenance-fence ONLY when resuming from an explicitly authorized Step 5 Path B maintenance_force_lease fence.
   ```
8. **Mint a unique per-transaction `ADMIT_OP_ID`, save the original admission tuple, re-admit `ring-a`, confirm admission landed cleanly, and ONLY THEN atomically restore full `workers.env`:**
   Because `deepseek-router` permanently records durable admission reservations/receipts and rejects reused `--admit-op-id` tokens with `409 admit_op_id_already_used` across repeated upgrades or rollbacks (`router/src/server.rs:13770-13795`), **mint a fresh unique `ADMIT_OP_ID` for every new admission transaction (including rollbacks and repeat upgrades)** and record its exact original `(ADMIT_OP_ID, ORIG_ADMIT_GEN, ORIG_RUN_ID)` BEFORE calling `$ADMIN add`:
   ```bash
   # Read & persist the original submission tuple BEFORE submitting add:
   $ADMIN workers
   ADMIT_OP_ID="admit-ring-a-v101-$(date -u +%Y%m%dT%H%M%SZ)"
   ORIG_ADMIT_GEN="<admit_generation>"
   ORIG_RUN_ID="<router_run_id>"

   $ADMIN add ring-a http://198.51.100.11:8000 \
     --hosts a1,a2,a3,a4 \
     --admit-op-id "$ADMIT_OP_ID" \
     --expected-admit-gen "$ORIG_ADMIT_GEN" \
     --expected-run-id "$ORIG_RUN_ID" \
     --clear-stop-fence-op-id "$ACTIVE_SF_OP_ID"
   ```
   *(If `rdp.enabled = true`, also pass `--verified-rdp-tiers 0.0,1.0`. On timeout/ambiguous failure, check `$ADMIN admit-receipt --admit-op-id "$ADMIT_OP_ID"` and `$ADMIN workers` first — reuse `($ADMIT_OP_ID, $ORIG_ADMIT_GEN, $ORIG_RUN_ID)` ONLY for idempotent retry or `admit-abort` of that exact transaction; if a prior attempt was rejected before reservation with `409` generation conflict or explicitly aborted, mint a **new** unique `ADMIT_OP_ID` with fresh `admit_generation` and `router_run_id`!)*

   **Gate startup `workers.env` restoration strictly on [Recovery §0 Rule 0.2](recovery.md) (Positive Live+Durable Restoration Gate) and install via [Recovery §0 Rule 0.3](recovery.md) (single fail-fast `mktemp -d` transaction pinning `safety_store_id`, `router_state_path`, `excluded_rings`, and `bootstrap_empty`)!**
   - Run fresh `$ADMIN workers` AND `--inspect-safety-store`: confirm `ring-a` is live-registered & durably `committed_registered == true` with matching `committed_reg_epoch`, `eligible == true`, `clean_shutdown_allowed == true`, `safety_store_dirty == false`, and zero fences/pending-adds/unsettled/quarantine on included rings.
   - **If another ring (e.g., `ring-b` during Case 0 progressive recovery) remains fenced:** set `EXPECT_EXCLUDED_JSON='["ring-b"]'`, `EXPECT_BOOTSTRAP_EMPTY="false"`, `CONFIRMED_FULL_RESTORE="no"`, and execute the Rule 0.3 transaction (installs reduced `workers.env` and restores the ordinary unit if transitioning off `--bootstrap-empty`), then verify & admit `ring-b` before installing full membership!
   - **ONLY once ALL fences are globally empty and EVERY configured ring passes Rule 0.2:** set `EXPECT_EXCLUDED_JSON="[]"`, `EXPECT_BOOTSTRAP_EMPTY="false"`, `CONFIRMED_FULL_RESTORE="yes"`, and execute the Rule 0.3 transaction (`TARGET_RELEASE="v1.0.1"`).
9. **Final in-pool verification (run ONLY once `EXPECT_EXCLUDED_JSON="[]"` and all fences are cleared; also verifies installed `router.workers_env_file` matches full startup membership):**
   ```bash
   python3 deploy/ds_fleet.py --config my-fleet.toml verify \
     --ring ring-a \
     --expected-release-id v1.0.1 \
     --expected-router-release-id "${ROUTER_RELEASE_ID:?}" \
     --expected-safety-store-id "${SAFETY_STORE_ID:?}"
   ```
   Repeat Steps 1–9 for `ring-b`.

## 4. Changing the Host-Credit Floor (`host_credit_floor_mib`)

Because both `deepseek-router` (`--mem-low-hard-gib` in `ExecStart`) and the shared memory ledger (`<fleet.host_credit_shm>`) enforce exact byte alignment against `host_credit_floor_mib`, update the floor during a maintenance window:

1. **Read the existing pinned `safety_store_id`** from `sudo -u ds41 /opt/ds41-fleet/router/current/bin/deepseek-router --inspect-safety-store /var/lib/deepseek-router/router-state.db`.
2. **Update `my-fleet.toml`** (`fleet.host_credit_floor_mib`, exact matching `router.mem_low_hard_gib = floor / 1024`, `router.mem_high_ok_gib >= mem_low_hard_gib`, and any profile/ring `DS41_PAGE_KINDS_KEEP_FREE_MIB >= new_floor + 512`), validate, and re-render WITH the existing `--safety-store-id`:
   ```bash
   python3 deploy/ds_fleet.py --config my-fleet.toml validate
   python3 deploy/ds_fleet.py --config my-fleet.toml render \
     --out ./bundle --release-id "${CURRENT_RELEASE_ID:?}" \
     --safety-store-id "${SAFETY_STORE_ID:?}" --force
   (cd ./bundle && sha256sum -c SHA256SUMS)
   ```
3. **Stop the router and all ranks**, confirming zero running processes (`pgrep -x ds41-serve` and `pgrep -x deepseek-router` empty) and offline safety store lock uncontested (`--inspect-safety-store` reports `"store_lock_uncontested": true`).
4. **Remove the stale configured SHM ledger and install ALL updated files across every host:**
   - Remove `<fleet.host_credit_shm>` and `<fleet.host_credit_shm>.lock` (default `/dev/shm/ds41-mem-credit.shm` and `.lock`) on every host.
   - Install the newly rendered `host-credit.env` to `<fleet.host_credit_env_file>` on every host.
   - Install the newly rendered `deepseek-router.service` (carrying the updated `--mem-low-hard-gib` and pinned `--require-existing-safety-store-id`) on the router host, plus any updated rank `env.conf` / unit files on rank hosts.
   - Run `sudo systemctl daemon-reload` on every host and `python3 deploy/ds_fleet.py --config my-fleet.toml preflight`.
5. **Start all ranks and `deepseek-router.service`, then verify:**
   ```bash
   python3 deploy/ds_fleet.py --config my-fleet.toml verify \
     --expected-safety-store-id "${SAFETY_STORE_ID:?}" \
     --smoke
   ```

> **Quick single-ring lab launcher:** `scripts/cluster_start.sh` continues to work unchanged for quick dev/single-ring launches. When fronting a `scripts/cluster_start.sh` TP4 ring with `deepseek-router`, rank 0 automatically passes `--load-hosts "$DS41_LOAD_HOSTS"` (default `r0,r1,r2,r3`); configure the router's `expected_hosts` list to match those four keys so `/health/load` reports `engine_load_supported=true`.

## 5. Offline Verification Suite

```bash
python3 -W error -m unittest discover -s deploy -p 'test_*.py' -v
```

See [Recovery Runbook](recovery.md) for rollback, stop-fence finalization/clearing, and incident procedures.
