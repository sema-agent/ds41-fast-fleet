# Recovery, Rollback & Incident Runbook

Because every release lives in an immutable directory (`/opt/ds41-fleet/rings/<ring>/releases/<release_id>/`) with profile-scoped NVMe-KV namespaces, rollbacks are deterministic and transparent using `dr-admin.py`, `systemctl`, and `deploy/ds_fleet.py`.

---

## 0. Router Safety & Incident Invariants (Single Source of Truth)

Every rollback, upgrade, cancellation, and incident recovery path in this runbook and in [Deployment Guide §3](deployment.md) obeys the four rules below. **Never duplicate or weaken these predicates.** Serialize topology mutations so only one operator modifies router state or startup config at a time.

### Rule 0.1 — Classification Precedence (Check in Exact Order!)

Always read fresh `$ADMIN workers`, `$ADMIN drain-status`, and `sudo -u ds41 /opt/ds41-fleet/router/current/bin/deepseek-router --inspect-safety-store /var/lib/deepseek-router/router-state.db` before acting:

1. **Hard-Stop Store-Identity Mismatch (DO NOT RESTART!):**
   If live `/workers.safety_store_id`, `--inspect-safety-store.safety_store_id`, loaded unit `--require-existing-safety-store-id`, or `resolved_db_path` disagree, **STOP immediately** — restarting crashes with an identity mismatch at `router/src/store.rs:4733-4744`. Repair the store file or pin discrepancy before any restart or render.
2. **Bounded Transient Wait & Storage-Failure Escalation (including `safety_store_dirty`):**
   Inspect `in_flight_admin_writes`, `in_flight_probes`, `pending_settlement`, `unflushed_credit_debt_urls`, AND **`safety_store_dirty`** (`router/src/server.rs:16304-16309` excludes `safety_store_dirty` from `pending_settlement`, while `router/src/store.rs:6800-6808, 6966-6973` independently latches `safety_store_dirty == true` on ambiguous commits or failed readbacks!).
   - When `in_flight_admin_writes > 0 || in_flight_probes > 0 || pending_settlement > 0` (including probe-driven non-fenced deferred reaps at `router/src/server.rs:9750, 10590, 10633`), wait within a **bounded 60 s observation window** while inspecting `active_requests`, `active_streams`, `parse_inflight`, `upstream_inflight`, `in_flight_admin_writes`, `in_flight_probes`, `unflushed_credit_debt_urls`, and `safety_store_dirty`.
   - If all counters reach `0` AND `safety_store_dirty == false`, re-read fresh snapshots and proceed to Step 3.
   - If `safety_store_dirty == true`, OR if request/stream/probe counters reach `0` while `unflushed_credit_debt_urls` or `pending_settlement > 0` fails to clear within 60 s (e.g., locked, read-only, full, or failed SQLite storage, `router/tests/integration.rs:17013-17102`), enter **Storage-Failure Escalation**: **KEEP the external traffic hold and active drain lease intact** — do **NOT** undrain, do **NOT** restore startup membership, and do **NOT** blindly restart onto unhealthy storage! Repair SQLite/disk health and confirm `--inspect-safety-store` readback succeeds first. Once storage health is confirmed: if settlement completes and `safety_store_dirty == false`, reclassify from Step 1; if `safety_store_dirty == true` remains latched on a settled snapshot over healthy storage, route to Step 4 (**Case 0** prong c) for controlled restart under Rules 0.2–0.4!
3. **Reconcilable `RESERVED` Admissions (`unresolved_named_prepub_reservation` — NOT a Case 0 Restart Trigger!):**
   Because startup reconstructs durable unresolved `RESERVED` admissions with `unresolved_named_prepub_reservation` (`router/src/engine.rs:9001-9013, 11653-11664`), restarting on this reason loops endlessly! Check `$ADMIN admit-receipt --admit-op-id "<op_id>"` and `--inspect-safety-store`:
   - **Same-run abort (ONLY with operator's verified original submission tuple from THIS run):** if you hold the recorded original `(ADMIT_OP_ID, ORIG_ADMIT_GEN, ORIG_RUN_ID)` matching current `router_run_id` and `admit-receipt` reports `found == false`, abort via `$ADMIN admit-abort --admit-op-id "$ADMIT_OP_ID" --worker-id "<wid>" --expected-admit-gen "$ORIG_ADMIT_GEN" --expected-run-id "$ORIG_RUN_ID"`.
   - **Prior-run OR unknown-origin first-admission crash (`committed_reg_epoch == 0 && committed_registered == false`):**
     - **With NO `worker_ext` row in `--inspect-safety-store` (standalone `RESERVED`, zero `records[]` and zero `pending_admit_records[]`):** do **NOT** call `acquire-stop-fence` (`finalize-stop-fence` rejects with `409 missing_safety_record_for_target`, `router/src/server.rs:21759-21771`). Inventory ALL unresolved `RESERVED` op IDs across the router and reconcile atomically via undrained **§2.3 Path C (Reservation-Only Override Branch)** using `"allow_maintenance_drain": true` (required for BOTH equal and unequal crash epochs because `router/src/engine.rs:11834-11858` rejects missing `worker_safety`/`worker_ext` with `409 uncertain_safety_history` even when epochs match; see `router/tests/integration.rs:33010-33051`).
     - **With a never-committed `worker_ext` row (`records[]` has `committed_reg_epoch == 0 && committed_registered == false`, e.g., durable `pending_admit_records[]` written before publication at `router/src/server.rs:14475-14489`):** do **NOT** call `acquire-stop-fence` (finalizing an epoch-0 fence produces `committed_reg_epoch == 0`, which `ds_fleet.py verify --off-pool` rejects as never-committed!). Instead, inventory ALL outstanding op IDs for the target (`worker_ext.pending_admit_op`, `pending_admit_records[]`, live `unsettled_worker_writes[]`) and reconcile via undrained **§2.3 Path C (Epoch-0 First-Admission `worker_ext` Branch)** — `"allow_maintenance_drain": false` when crash epochs are equal and safety is certain (`router/src/engine.rs:11845-11855`), or after Path B Step B3 with `"allow_maintenance_drain": true` when crash epochs are unequal or safety is uncertain.
     - **After Path C clears either never-committed state:** keep the ring out of startup `workers.env` and do **NOT** pass it to `--also-excluded-ring` (it has zero stop fence). Once its ranks are ready, admit it **directly** via `$ADMIN add` **WITHOUT `--clear-stop-fence-op-id`** (which commits `committed_reg_epoch` `0 -> 1`), then pass Rule 0.2's Positive Live+Durable Restoration Gate, install updated `workers.env` via Rule 0.3, and run in-pool `verify`!
4. **Case 0 — Irreversible Guard, Latched Shutdown Prohibition / Dirty Store, or Persistent Settled Divergence (Controlled Restart Required):**
   Applies when settled (`in_flight_admin_writes == 0 && in_flight_probes == 0 && pending_settlement == 0`, with SQLite/disk health verified!) AND **ANY** of prongs **(a)–(d)** holds:
   - **(a) Retained irreversible guard:** `unsettled_worker_writes[]` contains `unresolved_delete_stop_fence`, `unresolved_finalize_stop_fence`, `unresolved_clear_stop_fence`, `unresolved_stop_fence_acquire`, `unresolved_quarantine_recovery` (`router/src/server.rs:12253, 12403, 12597, 15406, 20826-20839, 21512, 22170, 22460-22480`), or `safety_store_error`;
   - **(b) Persistent `removal_commit_in_flight == true`** across two consecutive settled snapshots;
   - **(c) Irrevocably latched `safety_store_dirty == true` OR `clean_shutdown_allowed == false`:** `safety_store_dirty == true` persists over verified healthy storage, OR `clean_shutdown_allowed == false` persists with **ZERO** retryable `safety_write_gate_uncommitted` entries in `unsettled_worker_writes[]` (uniquely proving `forbid_clean_shutdown == true` per `router/src/store.rs:10833-10846`, e.g., after ambiguous `ack-reconciled-membership` readback at `server.rs:19735-19745` or `admit-abort` readback at `17223-17229`), OR explicitly retryable worker-safety persistence (`safety_uncommitted`, `safety_write_gate_uncommitted`, `pending_veto_persist`, `safety_write_in_flight`, `pending_stageb_confirm`, `pending_stageb_veto_restore`) fails to flush within a bounded **60 s** retry window after verifying SQLite/disk health;
   - **(d) Persistent live-versus-disk safety-store disagreement** across **two consecutive settled snapshots** (with stable `router_run_id`, `admit_generation`, `inventory_epoch`, and matching `drain_generation` so an in-between commit cannot mimic divergence) comparing live `/workers` (`workers[]`, `endpoint_stop_fences[]`, crash epochs) against `--inspect-safety-store` (`records[]`, `active_stop_fences[]`, `pending_admit_records[]`, crash epochs).
   - *(Wait instead of restarting ONLY while explicitly retryable worker-safety persistence entries are actively flushing within the bounded 60 s window (`router/src/server.rs:8927-8967`) and `safety_store_dirty == false` and prongs (a), (b), and (d) are absent! Any unrecognized `clean_shutdown_allowed == false` reason fails closed for operator inspection.)*

### Rule 0.2 — Startup Exclusion Set, Positive Live+Durable Restoration Gate & `--also-excluded-ring` Scope

- **Complete startup exclusion set:** `deepseek-router` exits `78` (`EX_CONFIG`, `router/src/engine.rs:11386-11395`, `router/src/main.rs:866-876`) if **ANY** member in `WORKERS_JSON` matches a durable active stop fence, and exits `78` if `WORKERS_JSON='[]'` without `--bootstrap-empty` (`router/src/main.rs:235-239`). Therefore, startup `WORKERS_JSON` MUST exclude EVERY ring that lacks fresh correlated **live AND durable** proof of healthy committed registration — including: the removal target, every live/durably fenced ring, every draining/pending-delete/pending-add/unsettled/quarantined ring, every never-registered reservation-only ring, AND every absent unfenced Case A4 ring!
- **Zero-survivor stop gate:** `bootstrap_empty` is `true` iff excluding all non-surviving rings leaves **zero** safe survivors. **STOP and record explicit operator fleet-downtime approval** before installing `--bootstrap-empty` or restarting an empty pool!
- **Positive Live+Durable Restoration Gate (MANDATORY immediately before installing restored or full `workers.env`):**
  - For **EVERY ring included** in the restored `workers.env`, confirm from fresh correlated `$ADMIN workers` AND `--inspect-safety-store` (`router/src/store.rs:13458-13489`):
    1. Live `/workers`: registered with exact configured `worker_id`, canonical `url`, `expected_hosts`, `eligible == true`, positive `reg_gen`, matching `committed_reg_epoch`, `clean_shutdown_allowed == true`, **`safety_store_dirty == false`**, and **scoped to included worker IDs & canonical endpoints**: zero active stop fences, zero `pending_add_ids`/`pending_add_endpoints`, zero `unsettled_worker_writes`, and zero `quarantined_startup_workers`;
    2. Durable `--inspect-safety-store`: matching `records[]` row with `committed_registered == true`, matching `committed_reg_epoch`, `pending_admit_op == null`, and **scoped to included worker IDs & canonical endpoints**: zero `active_stop_fences` and zero `pending_admit_records`.
  - During **partial progressive restoration** (e.g., `ring-a` admitted while `ring-b` remains excluded): also verify exact live+durable fence parity (or clean non-registration for a never-registered ring) for every remaining excluded ring.
  - During **full restoration** (`EXPECT_EXCLUDED_JSON="[]"`): additionally confirm **GLOBAL** emptiness of `endpoint_stop_fences`, `active_stop_fences`, `pending_add_ids`/`pending_add_endpoints`, `unsettled_worker_writes`, `quarantined_startup_workers`, and `pending_admit_records`.
- **Startup exclusions vs `--also-excluded-ring` verification-ready exclusions:** `ds_fleet.py verify --off-pool --also-excluded-ring <r>` requires `<r>` to be absent, settled, and covered by exactly 1 committed live+durable stop fence with positive `committed_reg_epoch >= 1` (`deploy/ds_fleet.py`). Reconcile any unfinalized/draining/quarantined/absent-A4a excluded sibling before running `--off-pool` cutover verification; never pass a never-committed ring (`committed_reg_epoch == 0` `worker_ext` OR zero-`worker_ext` reservation-only ring) to `--also-excluded-ring` — reconcile it via Path C and admit it directly without `--clear-stop-fence-op-id`.

### Rule 0.3 — Single Fail-Fast Per-Transaction Render, Store-Pin Check & Atomic Install

NEVER reuse a shared mutable `--force` staging directory across steps, NEVER silently default an exclusion list to empty `""`, NEVER hardcode `/etc/ds41-fleet/router-workers.env` when `router.workers_env_file` may be customized, and NEVER rely on Python `assert` (which `python3 -O` / `PYTHONOPTIMIZE` strips)! Every startup-config change runs inside ONE fail-fast transaction:

```bash
# Required inputs (bash ${VAR:?} fails fast if any variable is unset or empty!):
#   FLEET_CFG               — cluster/multi-ring TOML path
#   TARGET_RELEASE          — release ID (e.g. v1.0.0 or v1.0.1)
#   ROUTER_HOST_DIR         — host subdir under hosts/ (e.g. 198.51.100.10)
#   SAFETY_STORE_ID         — exact 32-hex safety_store_id verified from live /workers AND --inspect-safety-store
#   ROUTER_STATE_PATH       — exact resolved_db_path verified from --inspect-safety-store (e.g. /var/lib/deepseek-router/router-state.db)
#   EXPECT_EXCLUDED_JSON    — JSON array of ALL excluded ring IDs, e.g. '["ring-a"]', '["ring-a","ring-b"]', or '[]'
#   EXPECT_BOOTSTRAP_EMPTY  — 'true' (zero safe survivors — requires logged downtime approval!) or 'false'
#   CONFIRMED_FULL_RESTORE  — MUST be 'yes' (after Rule 0.2 live+durable check) whenever parsed EXPECT_EXCLUDED_JSON is empty, else 'no'
(
  set -euo pipefail
  : "${FLEET_CFG:?}" "${TARGET_RELEASE:?}" "${ROUTER_HOST_DIR:?}" "${SAFETY_STORE_ID:?}" "${ROUTER_STATE_PATH:?}"
  : "${EXPECT_EXCLUDED_JSON:?}" "${EXPECT_BOOTSTRAP_EMPTY:?}" "${CONFIRMED_FULL_RESTORE:?}"
  if [ "$EXPECT_BOOTSTRAP_EMPTY" != "true" ] && [ "$EXPECT_BOOTSTRAP_EMPTY" != "false" ]; then
    echo "EXPECT_BOOTSTRAP_EMPTY must be 'true' or 'false'" >&2
    exit 1
  fi

  # Parse and validate EXPECT_EXCLUDED_JSON ONCE (no raw string comparison, no unchecked process substitution, no assert!):
  EXCL_RINGS_LINES="$(python3 - "$EXPECT_EXCLUDED_JSON" "$CONFIRMED_FULL_RESTORE" <<'PY'
import json, re, sys
raw_json, confirm = sys.argv[1], sys.argv[2]
try:
    arr = json.loads(raw_json)
except Exception as exc:
    raise SystemExit(f"invalid EXPECT_EXCLUDED_JSON: {exc}")
if not isinstance(arr, list) or not all(isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9._-]+", x) for x in arr):
    raise SystemExit("EXPECT_EXCLUDED_JSON must be a JSON array of valid ring ID strings")
if len(set(arr)) != len(arr):
    raise SystemExit("EXPECT_EXCLUDED_JSON contains duplicate ring IDs")
if len(arr) == 0 and confirm != "yes":
    raise SystemExit("REFUSING full membership installation without affirmative CONFIRMED_FULL_RESTORE=yes after Rule 0.2 check")
for rid in sorted(arr):
    print(rid)
PY
)"

  STAGE_DIR="$(mktemp -d /tmp/ds41-bundle.XXXXXX)"
  trap 'rm -rf "$STAGE_DIR"' EXIT

  EXCL_ARGS=()
  if [ -n "$EXCL_RINGS_LINES" ]; then
    while IFS= read -r rid; do
      EXCL_ARGS+=(--exclude-ring "$rid")
    done <<< "$EXCL_RINGS_LINES"
  fi

  BS_ARGS=()
  [ "$EXPECT_BOOTSTRAP_EMPTY" = "true" ] && BS_ARGS+=(--bootstrap-empty)

  python3 deploy/ds_fleet.py --config "$FLEET_CFG" render \
    --out "$STAGE_DIR/bundle" --release-id "$TARGET_RELEASE" \
    --safety-store-id "$SAFETY_STORE_ID" "${EXCL_ARGS[@]}" "${BS_ARGS[@]}"
  (cd "$STAGE_DIR/bundle" && sha256sum -c SHA256SUMS)

  # Verify manifest pins, exact rendered workers.json == (all configured rings - excluded), exact ExecStart argv tokens,
  # and derive configured workers_env_file from install_map (ZERO assert — safe under python3 -O!):
  WENV_DEST="$(python3 - "$STAGE_DIR/bundle" "$FLEET_CFG" "$EXPECT_EXCLUDED_JSON" "$EXPECT_BOOTSTRAP_EMPTY" "$SAFETY_STORE_ID" "$ROUTER_STATE_PATH" "$ROUTER_HOST_DIR" <<'PY'
import json, pathlib, shlex, sys, tomllib
bdir, cfg_path, exp_ex_s, exp_bs_s, want_ssid, want_db, rhdir = sys.argv[1:]
want_ex = sorted(json.loads(exp_ex_s))
want_bs = (exp_bs_s == "true")
cfg_doc = tomllib.loads(pathlib.Path(cfg_path).read_text(encoding="utf-8"))
all_cfg_rings = sorted(r["id"] for r in (cfg_doc.get("rings") or []) if isinstance(r, dict) and isinstance(r.get("id"), str))
if not all_cfg_rings:
    raise SystemExit("cluster config defines zero rings")
if not set(want_ex).issubset(set(all_cfg_rings)):
    raise SystemExit(f"EXPECT_EXCLUDED_JSON contains unknown ring(s): {sorted(set(want_ex) - set(all_cfg_rings))!r}")
expected_included = sorted(set(all_cfg_rings) - set(want_ex))
if want_bs and expected_included:
    raise SystemExit(
        f"refusing EXPECT_BOOTSTRAP_EMPTY=true with surviving non-excluded ring(s) {expected_included!r}; "
        "exclude all rings explicitly only with logged zero-survivor downtime approval"
    )
if (not want_bs) and (not expected_included):
    raise SystemExit("EXPECT_EXCLUDED_JSON excludes all configured rings but EXPECT_BOOTSTRAP_EMPTY=false")

m = json.loads((pathlib.Path(bdir) / "manifest.json").read_text(encoding="utf-8"))
if m.get("excluded_rings") != want_ex:
    raise SystemExit(f"excluded_rings mismatch: got={m.get('excluded_rings')!r} want={want_ex!r}")
if m.get("bootstrap_empty") is not want_bs:
    raise SystemExit(f"bootstrap_empty mismatch: got={m.get('bootstrap_empty')!r} want={want_bs!r}")
if m.get("safety_store_id") != want_ssid:
    raise SystemExit(f"safety_store_id mismatch: got={m.get('safety_store_id')!r} want={want_ssid!r}")
if m.get("router_state_path") != want_db:
    raise SystemExit(f"router_state_path mismatch: got={m.get('router_state_path')!r} want={want_db!r}")

wjson = json.loads((pathlib.Path(bdir) / "hosts" / rhdir / "router" / "workers.json").read_text(encoding="utf-8"))
if not isinstance(wjson, list) or sorted(w.get("id") for w in wjson if isinstance(w, dict)) != expected_included:
    raise SystemExit(f"rendered workers.json membership mismatch: got={wjson!r} expected_ids={expected_included!r}")

wenv_rel = f"hosts/{rhdir}/router/workers.env"
imap = [e for e in (m.get("install_map") or []) if isinstance(e, dict) and e.get("local_relpath") == wenv_rel]
if len(imap) != 1 or not isinstance(imap[0].get("target_path"), str) or not imap[0]["target_path"].startswith("/"):
    raise SystemExit(f"install_map missing unique absolute target_path for {wenv_rel}")
wenv_dest = imap[0]["target_path"]

unit_lines = (pathlib.Path(bdir) / "hosts" / rhdir / "systemd" / "deepseek-router.service").read_text(encoding="utf-8").splitlines()
exec_lines = [ln[len("ExecStart="):].strip() for ln in unit_lines if ln.startswith("ExecStart=")]
if len(exec_lines) != 1:
    raise SystemExit(f"rendered unit expected 1 ExecStart= line, found {len(exec_lines)}")
argv = shlex.split(exec_lines[0])
def _opt_vals(flag: str) -> list[str]:
    vals: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == flag and i + 1 < len(argv):
            vals.append(argv[i + 1])
            i += 2
            continue
        if argv[i].startswith(flag + "="):
            vals.append(argv[i].split("=", 1)[1])
        i += 1
    return vals
if _opt_vals("--require-existing-safety-store-id") != [want_ssid]:
    raise SystemExit(f"rendered ExecStart --require-existing-safety-store-id mismatch: {_opt_vals('--require-existing-safety-store-id')!r}")
if _opt_vals("--state-path") != [want_db]:
    raise SystemExit(f"rendered ExecStart --state-path mismatch: {_opt_vals('--state-path')!r}")
if _opt_vals("--workers-json") or _opt_vals("--allowed-worker-urls") or ("--allow-ephemeral-state" in argv):
    raise SystemExit("rendered ExecStart must not inline --workers-json, --allowed-worker-urls, or --allow-ephemeral-state")
if ("--bootstrap-empty" in argv) is not want_bs:
    raise SystemExit(f"rendered ExecStart --bootstrap-empty mismatch (want={want_bs})")
env_files = [ln[len("EnvironmentFile="):].strip() for ln in unit_lines if ln.startswith("EnvironmentFile=")]
if any(ef.startswith("-") for ef in env_files) or wenv_dest not in env_files:
    raise SystemExit(f"rendered unit EnvironmentFile= list {env_files!r} must be mandatory and include {wenv_dest!r}")
print(wenv_dest)
PY
)"
  : "${WENV_DEST:?}"

  WENV_SRC="$STAGE_DIR/bundle/hosts/$ROUTER_HOST_DIR/router/workers.env"
  UNIT_SRC="$STAGE_DIR/bundle/hosts/$ROUTER_HOST_DIR/systemd/deepseek-router.service"
  LOADED_ENV_FILES="$(systemctl show -p EnvironmentFiles --value deepseek-router.service)"
  LOADED_EXEC="$(systemctl show -p ExecStart --value deepseek-router.service)"

  # Exclusively created transaction-owned temp files (NEVER use fixed .tmp paths that could collide with managed files!)
  UNIT_TMP=""
  WENV_TMP=""
  cleanup_tx() {
    [ -n "$UNIT_TMP" ] && sudo rm -f -- "$UNIT_TMP" || true
    [ -n "$WENV_TMP" ] && sudo rm -f -- "$WENV_TMP" || true
    rm -rf -- "$STAGE_DIR"
  }
  trap cleanup_tx EXIT

  fsync_path_strict() {
    local target="$1" is_dir="$2"
    sudo python3 -c 'import os, sys; fl = os.O_RDONLY | (getattr(os, "O_DIRECTORY", 0) if sys.argv[2] == "dir" else 0); fd = os.open(sys.argv[1], fl); os.fsync(fd); os.close(fd)' "$target" "$is_dir"
  }

  atomic_install_root_0644() {
    local src="$1" dst="$2" kind="$3" tmpf dst_dir
    dst_dir="$(dirname -- "$dst")"
    tmpf="$(sudo mktemp "${dst}.ds41tx.XXXXXX")"
    if [ "$kind" = "unit" ]; then UNIT_TMP="$tmpf"; else WENV_TMP="$tmpf"; fi
    sudo install -m 0644 -o root -g root "$src" "$tmpf"
    # Crash-durable publication (matching SQLite synchronous=EXTRA at router/src/store.rs:3277-3281):
    # sync staged file contents BEFORE rename and destination directory AFTER rename!
    fsync_path_strict "$tmpf" file
    sudo mv -f -- "$tmpf" "$dst"
    if [ "$kind" = "unit" ]; then UNIT_TMP=""; else WENV_TMP=""; fi
    fsync_path_strict "$dst_dir" dir
    cmp -s "$src" "$dst"
  }

  # Strict loaded systemd verifier (ZERO assert): checks zero DropInPaths, exact executable path AND complete
  # argv[] (rejecting unconsumed trailing fields/overrides), AND exact ordered mandatory EnvironmentFiles!
  verify_loaded_router_unit() {
    local p_exec p_envf p_dropins
    p_exec="$(systemctl show -p ExecStart --value deepseek-router.service)"
    p_envf="$(systemctl show -p EnvironmentFiles --value deepseek-router.service)"
    p_dropins="$(systemctl show -p DropInPaths --value deepseek-router.service)"
    python3 - "$UNIT_SRC" "$p_exec" "$p_envf" "$p_dropins" "$SAFETY_STORE_ID" "$ROUTER_STATE_PATH" "$WENV_DEST" "$EXPECT_BOOTSTRAP_EMPTY" <<'PY'
import pathlib, re, shlex, sys
unit_src, p_exec, p_envf, p_dropins, want_ssid, want_db, wenv_dest, exp_bs_s = sys.argv[1:]
want_bs = (exp_bs_s == "true")
if p_dropins.strip():
    raise SystemExit(f"unexpected systemd DropInPaths on deepseek-router.service: {p_dropins!r}")

unit_lines = pathlib.Path(unit_src).read_text(encoding="utf-8").splitlines()
want_argv = shlex.split([ln[len("ExecStart="):].strip() for ln in unit_lines if ln.startswith("ExecStart=")][0])
want_env_files = [ln[len("EnvironmentFile="):].strip() for ln in unit_lines if ln.startswith("EnvironmentFile=")]

# Strict full-string parser for systemd `systemctl show -p ExecStart --value`:
# Validates BOTH `path=` AND complete `argv[]=`, and rejects extra blocks or unknown trailing fields!
m_ex = re.fullmatch(
    r"\s*\{\s*path=([^;{}]+?)\s*;\s*argv\[\]=([^;{}]+?)\s*;\s*ignore_errors=(yes|no)"
    r"(?:\s*;\s*(?:start_time|stop_time|pid|code|status|flags)=[^;{}]*)*\s*\}\s*",
    p_exec,
)
if not m_ex:
    raise SystemExit(f"malformed, multi-entry, or unconsumed loaded ExecStart: {p_exec!r}")
loaded_path = m_ex.group(1).strip()
loaded_argv = shlex.split(m_ex.group(2).strip())
loaded_ign = m_ex.group(3)
if loaded_ign != "no":
    raise SystemExit(f"loaded ExecStart must have ignore_errors=no (got {loaded_ign!r})")
if loaded_path != want_argv[0]:
    raise SystemExit(f"loaded ExecStart path mismatch: loaded={loaded_path!r} want={want_argv[0]!r}")
if loaded_argv != want_argv:
    raise SystemExit(f"loaded ExecStart argv mismatch:\n  loaded={loaded_argv!r}\n  want  ={want_argv!r}")
if ("--bootstrap-empty" in loaded_argv) is not want_bs:
    raise SystemExit(f"loaded ExecStart --bootstrap-empty mismatch (want={want_bs})")

env_pairs = re.findall(r"(\S+)\s+\(ignore_errors=(yes|no)\)", p_envf)
if not env_pairs or " ".join(f"{p} (ignore_errors={ig})" for p, ig in env_pairs) != " ".join(p_envf.split()):
    raise SystemExit(f"malformed loaded EnvironmentFiles output: {p_envf!r}")
if any(ig != "no" for _, ig in env_pairs):
    raise SystemExit(f"loaded EnvironmentFiles contains optional (ignore_errors=yes) entry: {env_pairs!r}")
loaded_env_files = [p for p, _ in env_pairs]
if loaded_env_files != want_env_files or wenv_dest not in loaded_env_files:
    raise SystemExit(f"loaded EnvironmentFiles mismatch: loaded={loaded_env_files!r} want={want_env_files!r}")
PY
  }

  if [ "$EXPECT_BOOTSTRAP_EMPTY" = "true" ]; then
    # Empty pool: install, reload, and STRICTLY VERIFY loaded --bootstrap-empty unit BEFORE publishing empty workers.env!
    atomic_install_root_0644 "$UNIT_SRC" /etc/systemd/system/deepseek-router.service unit
    sudo systemctl daemon-reload
    test "$(systemctl show -p NeedDaemonReload --value deepseek-router.service)" = "no"
    verify_loaded_router_unit

    atomic_install_root_0644 "$WENV_SRC" "$WENV_DEST" wenv
  else
    # Non-empty pool: publish non-empty workers.env FIRST, then update unit SECOND if unit/EnvFiles/bootstrap drifted!
    atomic_install_root_0644 "$WENV_SRC" "$WENV_DEST" wenv

    if ! cmp -s "$UNIT_SRC" /etc/systemd/system/deepseek-router.service || \
       printf '%s\n' "$LOADED_EXEC" | grep -Fq -- "--bootstrap-empty" || \
       ! printf '%s\n' "$LOADED_ENV_FILES" | grep -Fq -- "$WENV_DEST"; then
      atomic_install_root_0644 "$UNIT_SRC" /etc/systemd/system/deepseek-router.service unit
      sudo systemctl daemon-reload
      test "$(systemctl show -p NeedDaemonReload --value deepseek-router.service)" = "no"
    fi
  fi

  # Final post-install readback verification of loaded unit!
  verify_loaded_router_unit
)
```

### Rule 0.4 — Drain-Lease Ownership, 5-Counter Quiescence Gate & External Traffic Hold

- **Distinguish lease state before touching drain:** Read `$ADMIN drain-status` and `$ADMIN workers`. NEVER reuse an ownerless drain (`owner == null`), a foreign-owned lease, a protected migration/reconcile freeze, or a `rollback_sealed == true` state (the router rejects finalization under freezes/seals at `router/src/server.rs:16313-16321, 21683-21689` and rejects different-owner `drain` at `server.rs:16427-16482`).
- **Two separate lease setup branches (NEVER overwrite an active owned lease with a hardcoded owner!):**
  - **Lease Branch A (Reusing your existing active named lease, e.g., Case 0 `maint-case0-<tx>`):** skip `$ADMIN drain`; export your active `DRAIN_OWNER`, `DRAIN_GEN`, and `ROUTER_RUN_ID`.
  - **Lease Branch B (Router is currently undrained — acquiring a fresh unique lease):**
    ```bash
    # ONLY run when fresh `$ADMIN drain-status` confirms draining == false:
    $ADMIN drain-status
    DRAIN_OWNER="maint-op-$(date -u +%Y%m%dT%H%M%SZ)"
    $ADMIN drain --owner "$DRAIN_OWNER" --expected-generation "${CUR_DRAIN_GEN:?}" --expected-run-id "${ROUTER_RUN_ID:?}"
    # Record the returned incremented generation into DRAIN_GEN:
    DRAIN_GEN="<returned_generation>"
    ```
- **Shared 5-Counter Quiescence & Ownership Gate (MANDATORY after BOTH Branch A and Branch B!):**
  Poll ONE fresh `$ADMIN drain-status` response and confirm **ALL** of (`router/src/server.rs:16304-16327, 18965-18983`):
  - `draining == true`, `owner == "$DRAIN_OWNER"`, `generation == "$DRAIN_GEN"`, `router_run_id == "$ROUTER_RUN_ID"`, `rollback_sealed == false`, zero protected freeze;
  - **ALL FIVE quiescence counters == `0`**: `active_requests == 0`, `active_streams == 0`, `parse_inflight == 0`, `upstream_inflight == 0`, `pending_settlement == 0`!
  - *(If request/stream counters reach `0` while `pending_settlement > 0` or `unflushed_credit_debt_urls` stays non-empty past 60 s, stop for Rule 0.1 Storage-Failure Escalation.)*
- **External traffic hold across router restart (`router/src/server.rs:22848-22853`):**
  Production units omit `--start-topology-frozen-owner` and unset `DEEPSEEK_ROUTER_START_TOPOLOGY_FROZEN_OWNER`, so a restarted router boots **undrained** (`draining == false`, new `router_run_id`, invalidating EVERY previous lease tuple!). Whenever restarting a drained router (or with unverified survivor coverage):
  1. Apply an **independent external traffic hold** upstream of `data_port` (remove router from upstream LB/proxy pool or block external `data_port` traffic while keeping `127.0.0.1:admin_port` reachable) and confirm `active_requests == 0` **BEFORE** `sudo systemctl restart deepseek-router.service`.
  2. Immediately after restart, read the **new `ROUTER_RUN_ID`** and initial `CUR_DRAIN_GEN`, run **Lease Branch B** + the **Shared 5-Counter Quiescence Gate** (`DRAIN_OWNER="maint-case0-<tx>"`), and carry `${DRAIN_OWNER:?}`, `${DRAIN_GEN:?}`, `${ROUTER_RUN_ID:?}` through ALL drain-compatible §2.3 steps (`acquire-stop-fence`, drained `clear-stop-fence`, Path A / Path B `finalize-stop-fence` + `refresh-drained-probes` + survivor coverage checks).
  3. Release the drain lease (`$ADMIN undrain --owner "${DRAIN_OWNER:?}" --expected-generation "${DRAIN_GEN:?}" --expected-run-id "${ROUTER_RUN_ID:?}"`) and **positively confirm fresh `$ADMIN drain-status` shows `draining == false` on unchanged `ROUTER_RUN_ID`** (`router/src/server.rs:16985-17015` — HTTP 200 does not guarantee `draining == false` if superseded!) **WHILE KEEPING THE EXTERNAL TRAFFIC HOLD ACTIVE**.
  4. Execute undrained-only **§2.3 Path C (`ack-reconciled-membership`, `router/src/server.rs:19168-19172`)** under the active external traffic hold (plus any stale-quarantine controlled restart if needed).
  5. Confirm fresh `$ADMIN workers` + `--inspect-safety-store` show clean reconciliation & verified survivor coverage (or logged zero-survivor approval), and **ONLY THEN explicitly remove the external traffic hold**!

---

## 1. Rolling Back a Ring (`v1.0.1` -> `v1.0.0`)

Set `FLEET_CFG`, `RING_A_HOSTS`, `ROUTER_HOST_DIR`, `SAFETY_STORE_ID`, and `ROUTER_STATE_PATH` once for your topology:
- **Multi-ring + router** (derived from `deploy/multi-ring.toml.example`): `FLEET_CFG="my-fleet.toml"`, `RING_A_HOSTS="a1,a2,a3,a4"`, `ROUTER_HOST_DIR="198.51.100.10"`.
- **Single-ring + router**: copy `deploy/cluster.toml.example` and append an enabled `[router]` section matching `deploy/multi-ring.toml.example`; `RING_A_HOSTS="n1,n2,n3,n4"`.

1. **Inspect live cluster, drain status, durable SQLite store, and classify per §0 Rule 0.1 (read-only):**
   ```bash
   python3 deploy/ds_fleet.py --config "$FLEET_CFG" status --ring ring-a
   ADMIN="python3 /opt/ds41-fleet/router/current/scripts/dr-admin.py --admin-url http://127.0.0.1:29000 --cp-key-file /etc/ds41-fleet/secrets/router-cp-keys --structured"
   $ADMIN drain-status
   $ADMIN workers
   sudo -u ds41 /opt/ds41-fleet/router/current/bin/deepseek-router --inspect-safety-store /var/lib/deepseek-router/router-state.db
   ```
   Record verified `SAFETY_STORE_ID`, `ROUTER_STATE_PATH`, `ROUTER_RUN_ID`, and classify strictly per **§0 Rule 0.1**:
   - **Store-identity mismatch -> STOP** (do NOT restart).
   - **Transient in-flight (`in_flight_admin_writes > 0 || in_flight_probes > 0 || pending_settlement > 0`) -> bounded 60 s wait** (or Storage-Failure Escalation per Rule 0.1).
   - **`unresolved_named_prepub_reservation` -> exact-op reconciliation** per Rule 0.1 item 3 (NOT Case 0 restart!).
   - **Case 0 (any of Rule 0.1 prongs a–d):**
     1. Correlate EVERY unresolved/fenced/non-surviving ring across BOTH live `/workers` and `--inspect-safety-store` per **Rule 0.2** to derive `EXPECT_EXCLUDED_JSON` and `EXPECT_BOOTSTRAP_EMPTY` (STOP for explicit operator downtime approval if `EXPECT_BOOTSTRAP_EMPTY="true"`!).
     2. Install the complete multi-member restart-safe startup config via **Rule 0.3** (`TARGET_RELEASE="v1.0.0"`, `CONFIRMED_FULL_RESTORE="no"`).
     3. Apply **Rule 0.4's external traffic hold** BEFORE `sudo systemctl restart deepseek-router.service` whenever draining or coverage is unverified; restart, acquire a fresh Case 0 drain lease on the new `ROUTER_RUN_ID`, complete drain-compatible §2.3 steps carrying `${DRAIN_OWNER:?}`/`${DRAIN_GEN:?}`, undrain & positively confirm `draining == false` while keeping the external hold active, run undrained Path C, verify reconciliation, and ONLY THEN remove the external hold!
   - **Case A1 (`ring-a` absent, committed `coverage_verified` fence):** preserve `op_id` as `ACTIVE_SF_OP_ID`, ensure Step 2 startup config excludes ALL non-surviving rings, confirm `unclean_coverage_reconciled_epoch == unclean_crash_epoch` (run Path C with `"authorized_excluded": []` if unequal) and `quarantined_startup_workers == []` (run §2.3 pre-gated restart if quarantined, returning directly to Step 4 cutover before re-admitting), then proceed to Steps 4–5.
   - **Case A2 (`ring-a` absent, committed `maintenance_force_lease` fence):** preserve `op_id` as `ACTIVE_SF_OP_ID`, confirm Step 2 startup config, Path B Step B3 survivor coverage checks (or logged approval), `draining == false`, reconciled crash epochs, and empty quarantine, then proceed to Steps 4–5 passing `--allow-maintenance-fence`.
   - **Case A3 (`ring-a` absent, unfinalized fence, `removal_committed == false`):** keep ranks untouched, complete Step 2, finalize via §2.3 Path A or Path B (+ Path C & quarantine resolution if needed), preserve `op_id` as `ACTIVE_SF_OP_ID`, then follow Case A1 or A2.
   - **Case A4 (`ring-a` absent, NO active stop fence):** keep ranks untouched, confirm Step 2 excludes `ring-a` (and any other non-surviving ring), and inspect `--inspect-safety-store` `records[]` BEFORE calling `acquire-stop-fence`:
     - **Case A4a — Previously committed ring (`records[]` row exists with `committed_reg_epoch >= 1`):** execute §2.3 Path 0 (`acquire-stop-fence` using `endpoint_fence_gens[ep]`) + Path A or Path B, record `ACTIVE_SF_OP_ID`, then follow Case A1 or A2 (`verify --off-pool` -> `$ADMIN add --clear-stop-fence-op-id`).
     - **Case A4b — Never-committed first-admission crash (`records[]` row exists with `committed_reg_epoch == 0 && committed_registered == false`, OR zero `records[]` row with reservation-only `unresolved_named_prepub_reservation`):** do **NOT** call `acquire-stop-fence`! Follow **Rule 0.1 item 3** -> **§2.3 Path C** (Epoch-0 First-Admission `worker_ext` Branch or Reservation-Only Override Branch) to reconcile ALL unresolved op IDs atomically, keep `ring-a` excluded from startup `workers.env` and `--also-excluded-ring`, cut over/verify ranks if needed, and admit `ring-a` **directly** via `$ADMIN add` **WITHOUT `--clear-stop-fence-op-id`** (promoting `committed_reg_epoch` `0 -> 1`) before restoring `workers.env` via Rules 0.2–0.3 and running in-pool `verify`! *(If an epoch-0 stop fence was previously finalized by mistake, reconcile any pending admits, clear it via §2.4 `clear-stop-fence`, and follow this direct-admission path.)*
   - **Case B (`ring-a` still registered in `workers[]`):**
     - **Subcase B-retract (`pending_fence_retraction != null`, zero Case 0 prongs):** do NOT call `finalize-stop-fence` (`409 worker_or_admission_active`). Confirm settled counters (`in_flight_admin_writes == 0 && in_flight_probes == 0 && removal_commit_in_flight == false`) and clear with the exact `pending_fence_retraction` tuple (`router/src/server.rs:22295-22303, 22498-22554`):
       ```bash
       # Undrained router: omit --owner / --expected-generation.
       # Drained router (holding verified active lease per Rule 0.4): MUST pass --owner "${DRAIN_OWNER:?}" --expected-generation "${DRAIN_GEN:?}"!
       $ADMIN clear-stop-fence \
         --op-id "${RETRACTION_OP_ID:?}" \
         --endpoint "http://198.51.100.11:8000" \
         --expected-fence-gen "${RETRACTION_FENCE_GEN:?}" \
         --expected-run-id "${ROUTER_RUN_ID:?}"
       # (When drained under verified lease, append: --owner "${DRAIN_OWNER:?}" --expected-generation "${DRAIN_GEN:?}")
       ```
       If `clear-stop-fence` fails ambiguously and retains `unresolved_clear_stop_fence`, route immediately to **Case 0** (Rule 0.1) instead of retrying in a loop! On HTTP `200`, re-run `$ADMIN workers` to confirm `pending_fence_retraction == null` and reclassify with refreshed `delete_generation` + `reg_gen`.
     - **Subcase B-pending-delete (`pending_delete_op != null` OR `state == "draining"` OR `"ring-a"` in `pending_delete_workers[]`):** do NOT mint new `DEL_OP_ID` / `SF_OP_ID`. Complete Step 2, wait for drain or replay the exact `pending_delete_op` tuple, then re-run `$ADMIN workers` + `--inspect-safety-store` and reclassify from **Rule 0.1**.
     - **Subcase B-normal:** record `ROUTER_RUN_ID`, `reg_gen`, and `delete_generation`, then execute Steps 2–3.

2. **(BOTH Case A & Case B) Atomically install restart-safe startup config excluding ALL non-surviving rings BEFORE removing `ring-a` (or finalizing a fence):**
   Derive the complete exclusion set per **§0 Rule 0.2** (`EXPECT_EXCLUDED_JSON='["ring-a"]'` for a clean 2-ring rollback; `'["ring-a","ring-b"]'` if `ring-b` is also fenced/non-surviving; `EXPECT_BOOTSTRAP_EMPTY="true"` ONLY if zero safe survivors remain and downtime approval is logged) and run the **§0 Rule 0.3** single fail-fast transaction (`TARGET_RELEASE="v1.0.0"`, `CONFIRMED_FULL_RESTORE="no"`).

   *(**Abort / cancellation guard (strictly governed by §0 Rules 0.1–0.3):**
   - **Case A (active fence exists):** NEVER restore excluded rings on abort — keep excluded startup config until Step 5 re-admission passes Rule 0.2's positive live+durable restoration gate.
   - **Case B pre-removal abort (BEFORE Step 3 `$ADMIN remove`):** release any acquired drain lease and confirm `draining == false` on unchanged `ROUTER_RUN_ID`, verify Rule 0.2's positive live+durable gate for all restored rings, then run the Rule 0.3 transaction with `CONFIRMED_FULL_RESTORE="yes"` (if restoring full membership).
   - **Case B post-removal cancellation (AFTER Step 3 `$ADMIN remove` sent, even if ambiguous/timed out):** KEEP excluded startup config installed! For multi-ring rolling DELETE, call `$ADMIN delete-abort --worker-id ring-a --delete-op-id "$DEL_OP_ID" --expected-delete-gen "$ORIG_DEL_GEN" --expected-run-id "$ROUTER_RUN_ID" --expected-reg-gen "$REG_GEN"`. On ANY HTTP `409`/`500` or timeout, classify strictly per **§0 Rule 0.1** (including bounded 60 s wait, Case 0 prongs a–d, and two-snapshot settled live-vs-disk agreement!). Because an immediate idle-worker Stage 2 retraction (`router/src/server.rs:15490-15503, 12430-12442`) leaves `delete_generation` unchanged, NEVER restore `ring-a` into `workers.env` without BOTH Rule 0.2's positive live+durable gate AND proof that `delete_generation > $ORIG_DEL_GEN` (via fresh `$ADMIN workers` or HTTP `200` `delete-abort`). For single-ring leased `--force` removal, verify settled live+durable agreement per Rule 0.1 -> release the exact lease & positively confirm `draining == false` -> verify Rule 0.2 before restoring via Rule 0.3!)*

3. **(Case B only) Drain and remove `ring-a` with a stop fence:**
   - **Multi-ring topology (healthy sibling covers traffic — 5-guard rolling DELETE):**
     ```bash
     TX_TAG="$(date -u +%Y%m%dT%H%M%SZ)"
     DEL_OP_ID="rb-ring-a-v100-${TX_TAG}"
     SF_OP_ID="sf-rb-ring-a-v100-${TX_TAG}"
     $ADMIN remove ring-a \
       --delete-op-id "$DEL_OP_ID" \
       --expected-delete-gen "${ORIG_DEL_GEN:?}" \
       --expected-run-id "${ROUTER_RUN_ID:?}" \
       --expected-reg-gen "${REG_GEN:?}" \
       --expected-url "http://198.51.100.11:8000" \
       --hold-stop-fence \
       --stop-fence-op-id "$SF_OP_ID"
     ```
     *(On HTTP `409`/`500` or timeout, classify strictly per **§0 Rule 0.1** before choosing Subcase B-retract, §2.3 finalization, or Case 0.)*
   - **Single-ring topology (zero surviving siblings — named maintenance drain lease + 6-guard leased `--force` DELETE, `router/src/server.rs:11823-11839`):**
     Record explicit operator approval for zero-survivor maintenance downtime, execute **§0 Rule 0.4 Lease Branch B + Shared 5-Counter Quiescence Gate** (`DRAIN_OWNER`, `DRAIN_GEN`, `ROUTER_RUN_ID`), then execute **Block 3b (removal + inspection)** FIRST — NEVER combine removal and `undrain` into one pasted block!
     ```bash
     # 3b. Remove last worker via 6-guard leased --force DELETE (omit --delete-op-id / --expected-delete-gen!):
     TX_TAG="$(date -u +%Y%m%dT%H%M%SZ)"
     SF_OP_ID="sf-rb-ring-a-v100-${TX_TAG}"
     (
       set -euo pipefail
       $ADMIN remove ring-a \
         --force \
         --owner "${DRAIN_OWNER:?}" \
         --expected-generation "${DRAIN_GEN:?}" \
         --expected-run-id "${ROUTER_RUN_ID:?}" \
         --expected-reg-gen "${REG_GEN:?}" \
         --expected-url "http://198.51.100.11:8000" \
         --hold-stop-fence \
         --stop-fence-op-id "$SF_OP_ID"
     )
     ```
     **3c. Settlement & failure classification (strictly per §0 Rule 0.1!):**
     - On HTTP `200 removed_pending_persistence`, HTTP `500 state_persistence_failed`, non-zero exit, or timeout: **KEEP the drain lease active** and classify via **§0 Rule 0.1** (bounded 60 s wait + Storage-Failure Escalation if `safety_store_dirty == true` or `unflushed_credit_debt_urls` stalls + ALL FOUR Case 0 prongs a–d INCLUDING two-snapshot settled live-vs-disk safety-store disagreement!).
     - On confirmed rollback (ONLY when Rule 0.1 confirms settled counters == `0`, ZERO Case 0 prongs a–d, `clean_shutdown_allowed == true`, `safety_store_dirty == false`, `unsettled_worker_writes == []`, `ring-a` healthy in BOTH live `/workers` AND durable `--inspect-safety-store` with zero live/durable stop fence): either retry 3b with refreshed `reg_gen` & new `SF_OP_ID`, or undrain with exact tuple, positively confirm `draining == false`, and restore via Rule 0.3.
     - **3d. Guarded lease release (SEPARATE fail-fast block — unwraps `dr-admin.py --structured` envelopes and validates fresh snapshots + store identity BEFORE calling `undrain`!):**
     ```bash
     (
       set -euo pipefail
       : "${DRAIN_OWNER:?}" "${DRAIN_GEN:?}" "${ROUTER_RUN_ID:?}" "${SF_OP_ID:?}" "${SAFETY_STORE_ID:?}" "${ROUTER_STATE_PATH:?}"
       TARGET_EP="${TARGET_EP:-http://198.51.100.11:8000}"
       DRAIN_ENV_JSON="$($ADMIN drain-status)"
       WORKERS_ENV_JSON="$($ADMIN workers)"
       STORE_JSON="$(sudo -u ds41 /opt/ds41-fleet/router/current/bin/deepseek-router --inspect-safety-store "$ROUTER_STATE_PATH")"

       # Executable settlement, store-identity & fence-parity gate (unwraps --structured envelopes; ZERO assert!):
       python3 - "$DRAIN_ENV_JSON" "$WORKERS_ENV_JSON" "$STORE_JSON" "$DRAIN_OWNER" "$DRAIN_GEN" "$ROUTER_RUN_ID" "$SF_OP_ID" "$SAFETY_STORE_ID" "$ROUTER_STATE_PATH" "$TARGET_EP" <<'PY'
import ipaddress, json, sys
def _canon_ep(raw: object) -> str | None:
    if not isinstance(raw, str):
        return None
    u = raw.strip().rstrip("/")
    if not u or len(u) > 256 or "://" not in u:
        return None
    sch, rest = u.split("://", 1)
    if sch.lower() != "http" or not rest or any(ord(c) <= 32 or ord(c) >= 127 for c in rest) or any(c in rest for c in "?#/\\@"):
        return None
    if rest.startswith("["):
        eb = rest.find("]")
        if eb < 0 or eb + 1 >= len(rest) or rest[eb + 1] != ":":
            return None
        inner, pstr = rest[1:eb], rest[eb + 2:]
        if "%" in inner:
            return None
        try:
            ip6 = ipaddress.IPv6Address(inner)
        except ValueError:
            return None
        ch = str(ip6.ipv4_mapped) if ip6.ipv4_mapped is not None else str(ip6)
        hp = f"[{ch}]" if ":" in ch else ch
    else:
        if rest.count(":") != 1:
            return None
        h, pstr = rest.split(":", 1)
        if not h:
            return None
        hl = h.lower()
        try:
            hp = str(ipaddress.IPv4Address(hl))
        except ValueError:
            hp = hl
    if not pstr.isdigit() or not (0 <= int(pstr) <= 65535):
        return None
    return f"http://{hp}:{int(pstr)}"

def _unwrap_structured(raw_s: str, label: str) -> dict:
    env = json.loads(raw_s)
    if not isinstance(env, dict) or env.get("http_status") != 200 or not isinstance(env.get("body"), dict):
        raise SystemExit(f"{label} --structured envelope invalid or non-200: http_status={env.get('http_status') if isinstance(env, dict) else None!r}")
    return env["body"]

dr = _unwrap_structured(sys.argv[1], "drain-status")
wk = _unwrap_structured(sys.argv[2], "workers")
st = json.loads(sys.argv[3])
want_owner, want_gen, want_rid, want_op = sys.argv[4], int(sys.argv[5]), sys.argv[6], sys.argv[7]
want_ssid, want_db, want_ep = sys.argv[8], sys.argv[9], _canon_ep(sys.argv[10])
if want_ep is None:
    raise SystemExit(f"invalid TARGET_EP: {sys.argv[10]!r}")

if not isinstance(st, dict):
    raise SystemExit("--inspect-safety-store output is not a JSON object")
if st.get("db_exists") is not True or st.get("safety_store_persistent") is not True or st.get("active_run") is not True or st.get("store_lock_uncontested") is not False:
    raise SystemExit(
        f"--inspect-safety-store store status invalid: db_exists={st.get('db_exists')!r}, "
        f"persistent={st.get('safety_store_persistent')!r}, active_run={st.get('active_run')!r}, "
        f"lock_uncontested={st.get('store_lock_uncontested')!r}"
    )
if dr.get("safety_store_id") != want_ssid or wk.get("safety_store_id") != want_ssid or st.get("safety_store_id") != want_ssid:
    raise SystemExit(
        f"safety_store_id mismatch (Rule 0.1 hard-stop!): drain={dr.get('safety_store_id')!r} "
        f"workers={wk.get('safety_store_id')!r} store={st.get('safety_store_id')!r} want={want_ssid!r}"
    )
if st.get("resolved_db_path") != want_db:
    raise SystemExit(f"resolved_db_path mismatch: got={st.get('resolved_db_path')!r} want={want_db!r}")
def _pos_int(v: object) -> int | None:
    return v if (isinstance(v, int) and not isinstance(v, bool) and v >= 1) else None
if want_gen < 1 or dr.get("draining") is not True or dr.get("owner") != want_owner or _pos_int(dr.get("generation")) != want_gen or dr.get("router_run_id") != want_rid:
    raise SystemExit(f"drain-status lease mismatch: {dr!r}")
if dr.get("rollback_sealed") is True:
    raise SystemExit("refusing undrain while rollback_sealed == true")
for ck in ("active_requests", "active_streams", "parse_inflight", "upstream_inflight", "pending_settlement"):
    if dr.get(ck) != 0:
        raise SystemExit(f"quiescence counter {ck}={dr.get(ck)!r} != 0; keep lease held and classify via Rule 0.1")
if wk.get("router_run_id") != want_rid or wk.get("in_flight_admin_writes") != 0:
    raise SystemExit("live /workers router_run_id or in_flight_admin_writes not settled")
if wk.get("clean_shutdown_allowed") is not True or wk.get("safety_store_dirty") is not False:
    raise SystemExit(f"unclean/dirty router state blocks undrain (clean={wk.get('clean_shutdown_allowed')!r}, dirty={wk.get('safety_store_dirty')!r})")
if wk.get("unsettled_worker_writes") != [] or wk.get("workers") != []:
    raise SystemExit("workers[] or unsettled_worker_writes[] non-empty; refusing undrain")
raw_lf = wk.get("endpoint_stop_fences")
raw_df = st.get("active_stop_fences")
raw_recs = st.get("records")
raw_par = st.get("pending_admit_records")
if not isinstance(raw_lf, list) or not isinstance(raw_df, list) or not isinstance(raw_recs, list) or not isinstance(raw_par, list):
    raise SystemExit("missing or non-list stop-fence / safety-store inventory (endpoint_stop_fences, active_stop_fences, records, pending_admit_records)")
lf = [f for f in raw_lf if isinstance(f, dict) and f.get("worker_id") == "ring-a" and f.get("op_id") == want_op]
df = [f for f in raw_df if isinstance(f, dict) and f.get("worker_id") == "ring-a" and f.get("op_id") == want_op]
if len(lf) != 1 or len(df) != 1:
    raise SystemExit(f"missing matching live/durable stop fence for ring-a op_id={want_op!r}")
lf_gen = _pos_int(lf[0].get("fence_gen"))
df_gen = _pos_int(df[0].get("fence_gen"))
if lf_gen is None or df_gen is None or lf_gen != df_gen:
    raise SystemExit(f"missing or mismatched positive integer fence_gen: live={lf[0].get('fence_gen')!r} disk={df[0].get('fence_gen')!r}")
lf_cre = _pos_int(lf[0].get("committed_reg_epoch"))
df_cre = _pos_int(df[0].get("committed_reg_epoch"))
if lf_cre is None or df_cre is None or lf_cre != df_cre:
    raise SystemExit(f"missing or mismatched positive integer committed_reg_epoch: live={lf[0].get('committed_reg_epoch')!r} disk={df[0].get('committed_reg_epoch')!r}")
if (
    _canon_ep(lf[0].get("endpoint")) != want_ep
    or lf[0].get("removal_committed") is not True
    or lf[0].get("coverage_verified") is not False
    or lf[0].get("auth_mode") != "maintenance_force_lease"
    or lf[0].get("auth_source") != "allow_maintenance_drain"
    or "clearing_by" not in lf[0]
    or lf[0]["clearing_by"] is not None
    or lf[0].get("auth_drain_owner") != want_owner
    or _pos_int(lf[0].get("auth_drain_gen")) != want_gen
    or lf[0].get("committed_run_id") != want_rid
):
    raise SystemExit(f"live stop fence mismatch or contradictory metadata: {lf[0]!r}")
if (
    df[0].get("active") is not True
    or df[0].get("removal_committed") is not True
    or df[0].get("coverage_verified") is not False
    or df[0].get("auth_mode") != "maintenance_force_lease"
    or df[0].get("auth_source") != "allow_maintenance_drain"
    or _canon_ep(df[0].get("endpoint")) != want_ep
    or df[0].get("auth_drain_owner") != want_owner
    or _pos_int(df[0].get("auth_drain_gen")) != want_gen
    or df[0].get("committed_run_id") != want_rid
):
    raise SystemExit(f"durable stop fence mismatch or contradictory metadata: disk={df[0]!r} live={lf[0]!r}")
for p_f in ("worker_id", "op_id", "fence_gen", "removal_committed", "coverage_verified", "auth_mode", "auth_source", "auth_drain_owner", "auth_drain_gen", "committed_reg_epoch", "committed_run_id"):
    if p_f not in lf[0] or p_f not in df[0]:
        raise SystemExit(f"live or durable stop fence missing required field {p_f!r}")
    lv, dv = lf[0][p_f], df[0][p_f]
    if type(lv) is not type(dv) or lv != dv:
        raise SystemExit(f"live vs durable stop fence field {p_f!r} mismatch: live={lv!r} disk={dv!r}")
for s_f in ("op_id", "auth_drain_owner", "committed_run_id"):
    sv = lf[0][s_f]
    if not isinstance(sv, str) or not sv.strip() or (sv.startswith("<") and sv.endswith(">")):
        raise SystemExit(f"stop fence field {s_f!r} invalid or sentinel value: {sv!r}")
recs_3d = [r for r in raw_recs if isinstance(r, dict) and r.get("worker_id") == "ring-a" and _canon_ep(r.get("url") or r.get("endpoint")) == want_ep]
if len(recs_3d) != 1:
    raise SystemExit(f"missing unique durable records[] row for ring-a ({want_ep})")
if recs_3d[0].get("committed_registered") is not False or "pending_admit_op" not in recs_3d[0] or recs_3d[0]["pending_admit_op"] is not None or _pos_int(recs_3d[0].get("committed_reg_epoch")) != lf_cre:
    raise SystemExit(f"durable records[] row inconsistent with committed stop fence: {recs_3d[0]!r}")
if any(isinstance(p, dict) and (p.get("worker_id") == "ring-a" or _canon_ep(p.get("url") or p.get("endpoint")) == want_ep) for p in raw_par):
    raise SystemExit("durable pending_admit_records[] still contains an entry for ring-a")
PY

       $ADMIN undrain --owner "$DRAIN_OWNER" --expected-generation "$DRAIN_GEN" --expected-run-id "$ROUTER_RUN_ID"
       POST_DRAIN_ENV="$($ADMIN drain-status)"
       python3 - "$POST_DRAIN_ENV" "$ROUTER_RUN_ID" "$SAFETY_STORE_ID" <<'PY'
import json, sys
env = json.loads(sys.argv[1])
if not isinstance(env, dict) or env.get("http_status") != 200 or not isinstance(env.get("body"), dict):
    raise SystemExit(f"post-undrain drain-status --structured envelope invalid or non-200: {env!r}")
pd = env["body"]
if pd.get("draining") is not False or pd.get("router_run_id") != sys.argv[2] or pd.get("safety_store_id") != sys.argv[3]:
    raise SystemExit(f"undrain did not land cleanly on unchanged router_run_id/safety_store_id: {pd!r}")
PY
     )
     ```
   Set `ACTIVE_SF_OP_ID="$SF_OP_ID"`.

4. **(BOTH Case A & Case B) Re-verify startup config, committed fence & quiescence, then flip `ring-a` back to `v1.0.0`:**
   Confirm ALL THREE before stopping any rank:
   - Installed startup `workers.env` (the `workers_env_file` verified by Rule 0.3) excludes `ring-a` AND every other non-surviving ring per **§0 Rule 0.2**;
   - Fresh `$ADMIN workers` AND `--inspect-safety-store` confirm `ring-a` is absent with committed live+durable stop fence `ACTIVE_SF_OP_ID` (`removal_committed == true`, `clearing_by == null`, `auth_mode == "coverage_verified"` or authorized `"maintenance_force_lease"` with `draining == false`), `clean_shutdown_allowed == true`, `safety_store_dirty == false`, `unclean_coverage_reconciled_epoch == unclean_crash_epoch`, and zero `quarantined_startup_workers` / `unsettled_worker_writes` / `pending_add_*`;
   - Rank 0 `/health/load` reports `active_slots == 0 && queued_reqs == 0` (if reachable).
   Then stop rank 0 first, stop ranks `1..3`, flip `current`, and restart (set `RANK_IDX` per host: stop `0` first, then `1..3`):
   ```bash
   sudo systemctl stop "ds41-rank-ring-a-rank${RANK_IDX:?}.service"
   sudo ln -sfn /opt/ds41-fleet/rings/ring-a/releases/v1.0.0 /opt/ds41-fleet/rings/ring-a/current
   sudo systemctl daemon-reload
   sudo systemctl start "ds41-rank-ring-a-rank${RANK_IDX:?}.service"
   ```

5. **Verify `ring-a` off-pool, re-admit with unique per-transaction `ADMIT_OP_ID`, pass §0 Rule 0.2 positive live+durable restoration gate, and install updated startup config via §0 Rule 0.3:**

   **Step 5a — Executable off-pool verification gate (MUST exit `0` before Step 5b!):**
   Per **§0 Rule 0.2**, pass `--also-excluded-ring <r>` for every OTHER excluded ring that is absent, settled, and covered by 1 committed live+durable stop fence (reconcile any unfinalized/quarantined/absent-A4 sibling first; never pass a never-registered reservation-only ring), and pass `--allow-maintenance-fence` ONLY for single-ring leased `--force` or authorized Path B `maintenance_force_lease` fences:
   ```bash
   # Set VERIFY_EXTRA_ARGS=() for ordinary multi-ring coverage_verified fence, or populate explicitly:
   #   e.g. VERIFY_EXTRA_ARGS=(--allow-maintenance-fence --also-excluded-ring ring-b)
   (
     set -euo pipefail
     : "${FLEET_CFG:?}" "${ACTIVE_SF_OP_ID:?}" "${ROUTER_RELEASE_ID:?}" "${SAFETY_STORE_ID:?}"
     python3 deploy/ds_fleet.py --config "$FLEET_CFG" verify \
       --ring ring-a \
       --off-pool \
       --expected-stop-fence-op-id "$ACTIVE_SF_OP_ID" \
       --expected-release-id v1.0.0 \
       --expected-router-release-id "$ROUTER_RELEASE_ID" \
       --expected-safety-store-id "$SAFETY_STORE_ID" \
       "${VERIFY_EXTRA_ARGS[@]}" \
       --smoke
   )
   ```
   **STOP if Step 5a exits non-zero!**

   **Step 5b — Record original admission tuple in parent shell & re-admit:**
   ```bash
   $ADMIN workers
   ADMIT_OP_ID="admit-rb-ring-a-v100-$(date -u +%Y%m%dT%H%M%SZ)"
   ORIG_ADMIT_GEN="<admit_generation>"
   ORIG_RUN_ID="<router_run_id>"
   printf 'ADMIT_OP_ID=%s ORIG_ADMIT_GEN=%s ORIG_RUN_ID=%s\n' "$ADMIT_OP_ID" "$ORIG_ADMIT_GEN" "$ORIG_RUN_ID"

   (
     set -euo pipefail
     : "${ADMIT_OP_ID:?}" "${ORIG_ADMIT_GEN:?}" "${ORIG_RUN_ID:?}" "${RING_A_HOSTS:?}" "${ACTIVE_SF_OP_ID:?}"
     $ADMIN add ring-a http://198.51.100.11:8000 \
       --hosts "$RING_A_HOSTS" \
       --admit-op-id "$ADMIT_OP_ID" \
       --expected-admit-gen "$ORIG_ADMIT_GEN" \
       --expected-run-id "$ORIG_RUN_ID" \
       --clear-stop-fence-op-id "$ACTIVE_SF_OP_ID"
   )
   ```
   *(If `rdp.enabled = true`, also pass `--verified-rdp-tiers 0.0,1.0`. On timeout/ambiguous failure, inspect `$ADMIN admit-receipt --admit-op-id "$ADMIT_OP_ID"` + `$ADMIN workers` + `--inspect-safety-store` per Rule 0.1; reuse `($ADMIT_OP_ID, $ORIG_ADMIT_GEN, $ORIG_RUN_ID)` ONLY for idempotent retry or `admit-abort` of that exact transaction!)*

   **Step 5c — Positive Live+Durable Restoration Gate & Progressive/Final Startup Config Install (§0 Rules 0.2 & 0.3):**
   Run fresh `$ADMIN workers` AND `--inspect-safety-store` and verify **§0 Rule 0.2's Positive Live+Durable Restoration Gate**:
   - **Partial progressive restoration** (another ring such as `ring-b` still has an active stop fence): set `EXPECT_EXCLUDED_JSON='["ring-b"]'`, `EXPECT_BOOTSTRAP_EMPTY="false"`, `CONFIRMED_FULL_RESTORE="no"`, and run the **§0 Rule 0.3** transaction (installs reduced `workers.env` containing `ring-a` while keeping `ring-b` excluded, and restores the ordinary non-`--bootstrap-empty` unit automatically when transitioning from a zero-survivor empty pool to non-empty!). Then repeat Steps 4–5 for `ring-b` (now without `--also-excluded-ring`)!
   - **Full restoration** (ALL fences globally empty and EVERY configured ring positively confirmed live + durably registered per Rule 0.2): set `EXPECT_EXCLUDED_JSON="[]"`, `EXPECT_BOOTSTRAP_EMPTY="false"`, `CONFIRMED_FULL_RESTORE="yes"`, run the **§0 Rule 0.3** transaction, and run final in-pool verification:
   ```bash
   python3 deploy/ds_fleet.py --config "$FLEET_CFG" verify \
     --ring ring-a \
     --expected-release-id v1.0.0 \
     --expected-router-release-id "${ROUTER_RELEASE_ID:?}" \
     --expected-safety-store-id "${SAFETY_STORE_ID:?}"
   ```

---

## 2. Router Safety Store, Stop-Fence Finalization & Router Rollback Precheck

1. **Inspect persistent SQLite safety store (read-only, as non-root `service_user`):**
   ```bash
   sudo -u ds41 /opt/ds41-fleet/router/current/bin/deepseek-router \
     --inspect-safety-store /var/lib/deepseek-router/router-state.db
   ```
2. **Check active drains, stop fences, or quarantined workers:**
   ```bash
   $ADMIN drain-status
   $ADMIN workers
   ```
3. **Recovering a pending stop-fence finalization (`stop_fence_finalize_pending` / `removal_committed == false`), unresolved pending admissions, or an unreconciled crash epoch:**
   Keep the ring's ranks untouched, ensure startup config excludes ALL non-surviving rings via **§0 Rules 0.2–0.3**, and inspect `--inspect-safety-store` + `$ADMIN workers` + `$ADMIN drain-status` first. Compute `stale_pending_admit_op` strictly per `router/src/store.rs`: if `pending_admit_op` is non-null AND `pending_admit_run_id != router_run_id` -> `"<pending_admit_op>"`, else `null`.

   - **Path 0 — Absent previously-committed worker (`worker_ext` row exists with `committed_reg_epoch >= 1`) with NO active stop fence:**
     *(For a never-committed endpoint — either a reservation-only endpoint with NO `worker_ext` row OR a first-admission crash `worker_ext` row with `committed_reg_epoch == 0 && committed_registered == false` — do **NOT** run Path 0! Follow **§0 Rule 0.1 item 3** -> **Path C** and direct admission without `--clear-stop-fence-op-id`!)*
     Read `ROUTER_RUN_ID` and `EXPECTED_FENCE_GEN` from `/workers.endpoint_fence_gens["http://198.51.100.11:8000"]` (defaults to `0` ONLY if the endpoint key is absent from a present `endpoint_fence_gens` map; `router/src/server.rs:11686-11689, 21097-21105`).
     - **Path 0a (Router is UNDRAINED, `draining == false`):**
       ```bash
       SF_OP_ID="sf-ring-a-early-$(date -u +%Y%m%dT%H%M%SZ)"
       $ADMIN acquire-stop-fence \
         --worker-id ring-a \
         --endpoint "http://198.51.100.11:8000" \
         --op-id "$SF_OP_ID" \
         --expected-fence-gen "${EXPECTED_FENCE_GEN:?}" \
         --expected-run-id "${ROUTER_RUN_ID:?}"
       ```
     - **Path 0b (Router is DRAINED under your verified active lease per §0 Rule 0.4, e.g., Case 0 — `router/src/server.rs:20996-21004`):**
       ```bash
       SF_OP_ID="sf-ring-a-early-$(date -u +%Y%m%dT%H%M%SZ)"
       $ADMIN acquire-stop-fence \
         --worker-id ring-a \
         --endpoint "http://198.51.100.11:8000" \
         --op-id "$SF_OP_ID" \
         --expected-fence-gen "${EXPECTED_FENCE_GEN:?}" \
         --expected-run-id "${ROUTER_RUN_ID:?}" \
         --owner "${DRAIN_OWNER:?}" \
         --expected-generation "${DRAIN_GEN:?}"
       ```
     Then choose **Path A** (ONLY when `unclean_crash_epoch == unclean_coverage_reconciled_epoch`, zero `uncertain_safety`/`uncertain_tier_safety` on `ring-a` or survivors, AND healthy sibling coverage exists so `check-coverage` returns `"safe": true`) OR **Path B** (for zero-survivor `last_eligible_worker`, `unclean_crash_epoch > unclean_coverage_reconciled_epoch`, or `uncertain_safety == true || uncertain_tier_safety == true` on `ring-a` — note Path C does NOT clear `uncertain_*` on an absent target's `worker_safety` row, `router/src/store.rs:5604-5611`, `engine.rs:11834-11845`!).

   - **Path A — Prepared/acquired stop fence on a clean crash epoch with healthy sibling coverage:**
     ```bash
     $ADMIN check-coverage --body-json '{
       "absent_target_refs": [{
         "target": {
           "worker_id": "ring-a",
           "url": "http://198.51.100.11:8000",
           "committed_reg_epoch": <committed_reg_epoch>,
           "coverage_rev": <coverage_rev>,
           "stale_pending_admit_op": <stale_pending_admit_op_or_null>
         }
       }],
       "expected_run_id": "<router_run_id>"
     }'

     $ADMIN finalize-stop-fence --body-json '{
       "worker_id": "ring-a",
       "endpoint": "http://198.51.100.11:8000",
       "op_id": "<pending_fence_op_id>",
       "expected_fence_gen": <fence_gen>,
       "expected_run_id": "<router_run_id>",
       "original_committed_reg_epoch": <committed_reg_epoch>,
       "target": <evaluated_target_obligations_0_target>,
       "target_coverage_snapshot": <evaluated_target_obligations_0_coverage_snapshot>,
       "authorized_admit_op_ids": []
     }'
     ```
     *(If `409 unaccounted_or_stale_registrations` reports standalone `RESERVED` op IDs in `mismatches[]`, verify each via `$ADMIN admit-receipt` and include them in `"authorized_admit_op_ids"`.)* Confirm `removal_committed == true && coverage_verified == true`.

   - **Path B — Prepared/acquired stop fence during unreconciled crash epoch, `uncertain_safety_history`, or authorized zero-survivor (`last_eligible_worker`) exclusion:**
     Derive `ring-a`'s durable coverage obligation strictly from its `--inspect-safety-store` `records[]` row using the exact `WorkerExtRecord::to_coverage_obligation` conversion in `router/src/store.rs:195-204, 13469-13489` (fail closed if ANY field is missing or malformed!):
     - `is_eligible = record["last_eligible_before_drain"]` (`bool`)
     - `need_auth = record["cumulative_need_auth"]` (`bool`)
     - `protected_tiers = sorted({float(t) for t in record["cumulative_protected_tiers"] if float(t) != 0.0})`
     - `had_confirmed_v2 = bool(record["cumulative_had_confirmed_v2"]) or (record["last_confirmed_rdp_selector_contract"] >= 2)`
     1. **Step B1 — Establish & verify owned maintenance drain lease per §0 Rule 0.4:**
        Execute **Lease Branch A** (if already holding your active Case 0 lease — do NOT call `$ADMIN drain` with a different owner!) **OR Lease Branch B** (if currently undrained), then pass **§0 Rule 0.4's Shared 5-Counter Quiescence & Ownership Gate** so `DRAIN_OWNER`, `DRAIN_GEN`, and `ROUTER_RUN_ID` are verified and quiescent!
     2. **Step B2 — Inventory target-scoped reservations & finalize stop fence under verified active lease (SEPARATE fail-fast block!):**
        Before submitting `finalize-stop-fence`, inspect `$ADMIN workers` `unsettled_worker_writes[]` and `--inspect-safety-store` `pending_admit_records[]` for **EVERY** target-scoped unresolved `RESERVED` admission matching `worker_id == "ring-a"` OR canonical endpoint (`router/src/server.rs:13089-13123, 21888-21907`, `router/tests/integration.rs:34623-34695`). Independently verify every extra op ID via `$ADMIN admit-receipt --admit-op-id "<op_id>"` and export them as a JSON array in `B2_AUTH_ADMIT_OPS_JSON` (e.g. `'[]'` when none, or `'["op-a","op-b"]'` when additional target-scoped reservations exist):
        ```bash
        # Set B2_AUTH_ADMIT_OPS_JSON='[]' when zero extra target-scoped reservations exist,
        # or list ALL independently verified target-scoped op IDs (e.g. '["ad-stale-1","ad-stale-2"]'):
        (
          set -euo pipefail
          $ADMIN finalize-stop-fence --body-json "{
            \"worker_id\": \"ring-a\",
            \"endpoint\": \"http://198.51.100.11:8000\",
            \"op_id\": \"${PENDING_FENCE_OP_ID:?}\",
            \"expected_fence_gen\": ${FENCE_GEN:?},
            \"expected_run_id\": \"${ROUTER_RUN_ID:?}\",
            \"original_committed_reg_epoch\": ${COMMITTED_REG_EPOCH:?},
            \"target\": {
              \"worker_id\": \"ring-a\",
              \"url\": \"http://198.51.100.11:8000\",
              \"committed_reg_epoch\": ${COMMITTED_REG_EPOCH:?},
              \"coverage_rev\": ${COVERAGE_REV:?},
              \"stale_pending_admit_op\": ${STALE_PENDING_ADMIT_OP_JSON:?}
            },
            \"allow_maintenance_drain\": true,
            \"auth_source\": \"allow_maintenance_drain\",
            \"drain_owner\": \"${DRAIN_OWNER:?}\",
            \"drain_gen\": ${DRAIN_GEN:?},
            \"authorized_admit_op_ids\": ${B2_AUTH_ADMIT_OPS_JSON:?}
          }"
        )
        ```
        **B2 failure / ambiguous outcome, same-lease 409 retry & uncovered obligation guard (strictly per §0 Rule 0.1):**
        - On ANY non-200 Step B2 outcome, **KEEP `${DRAIN_OWNER:?}` / `${DRAIN_GEN:?}` active** and poll `$ADMIN drain-status` on that **same lease tuple** (observing Rule 0.1's bounded 60 s window and Storage-Failure Escalation if `safety_store_dirty == true` or `unflushed_credit_debt_urls` stalls!).
        - **HTTP `409 unaccounted_or_stale_registrations` / `target_version_mismatch` / `stop_fence_mismatch` (same-lease retry):** keep `${DRAIN_OWNER:?}` / `${DRAIN_GEN:?}` active, inspect `mismatches[]` plus fresh `$ADMIN workers` and `--inspect-safety-store`, confirm `in_flight_admin_writes == 0 && safety_store_dirty == false`, independently verify every reported target-scoped op ID via `$ADMIN admit-receipt --admit-op-id "<op_id>"`, refresh `COVERAGE_REV`, `STALE_PENDING_ADMIT_OP_JSON`, `FENCE_GEN`, and `B2_AUTH_ADMIT_OPS_JSON` (including ALL verified target-scoped op IDs), and retry Step B2 under the **same** verified lease (`DRAIN_OWNER`, `DRAIN_GEN`, `ROUTER_RUN_ID`)!
        - **Finalization landed** (`pending_settlement == 0`, `in_flight_admin_writes == 0`, `in_flight_probes == 0`, `safety_store_dirty == false`, same `ROUTER_RUN_ID`, zero `finalize_stop_fence`/`unresolved_*`, BOTH live & durable `removal_committed == true`): MUST pass Step B3 below (or logged operator approval) before Step B4!
        - **Confirmed clean rollback** (ONLY when ALL hold after settlement: same `${DRAIN_OWNER:?}`/`${DRAIN_GEN:?}`/`${ROUTER_RUN_ID:?}`, all 5 quiescence counters == `0`, `in_flight_admin_writes == 0`, `in_flight_probes == 0`, `clean_shutdown_allowed == true`, `safety_store_dirty == false`, zero `finalize_stop_fence`/`unresolved_*`/`safety_store_error`, live AND durable `removal_committed == false` with unchanged `committed_registered`/`pending_admit_op`/`coverage_rev` vs pre-B2 baseline, plus confirming `$ADMIN drain-status` still quiescent on the same lease): safe to release `${DRAIN_OWNER:?}` via Step B4.
        - **Still unresolved or divergent:** classify strictly via **§0 Rule 0.1** (all 4 Case 0 prongs a–d, including persistent live-vs-disk disagreement -> Rule 0.4 external traffic hold -> restart -> fresh Case 0 lease -> drain-compatible Path 0/A/B -> undrain & confirm `draining == false` under external hold -> undrained Path C -> remove external hold!).
        - **Uncovered survivor obligation:** do NOT undrain until survivor health is restored or explicit operator approval for reduced coverage is recorded.

     3. **Step B3 — Fail-fast drained probe refresh & fresh correlated live survivor coverage gate (SEPARATE fail-fast transaction!):**
        Derives `MEM_LOW_HARD_GIB` (configured `--mem-low-hard-gib` / `DS41_HOST_CREDIT_FLOOR_MIB / 1024`) and `LOAD_STALE_SECS` (configured `--load-stale-secs`, default `10.0`) from the deployed router configuration, collects `B3_LIVE_LOADS_JSON` from each cold-routable survivor's rank-0 `/health/load` right after `refresh-drained-probes`, and invokes the unified [`deploy/recovery_guard.py`](../deploy/recovery_guard.py) `check-b3` gate in an explicit mode:
        - **`--mode post-b2-fence`** (default after Step B2 finalized a stop fence on a retired previously-committed target): verifies matching finalized live & durable stop fences (`op_id`, `fence_gen`, `removal_committed`, `coverage_verified`, `committed_reg_epoch`, `committed_run_id`, `auth_source`, `auth_drain_owner`, `auth_drain_gen`), retired durable record (`committed_registered == false`, `committed_reg_epoch >= 1`, `pending_admit_op == null`), and target absence from both pre/post `/workers`.
        - **`--mode path-c-batch`** (before Step B4 + Path C whenever batch-level `ALLOW_MAINT_OVERRIDE="yes"` applies to a batch with any `epoch0_worker_ext` target — including mixed batches pairing a `reservation_only` target with a clean-epoch `epoch0_worker_ext` target!): cross-checks exact live-vs-durable inventory parity (including URL-less standalone `RESERVED` admissions resolved uniquely by `(worker_id, op_id)`), evaluates every `epoch0_worker_ext` target's coverage obligations, and emits a bound JSON attestation (`B3_ATTEST_JSON`) consumed by `recovery_guard.py build-path-c`.
        - In **both** modes, explicitly excludes every fenced/planned target (by ID and canonical endpoint) from survivor selection and enforces exact router structural cold-admission capacity & full supported-v2 load schema (`router/src/engine.rs:119-120, 6190, 6273-6280, 6337-6366, 6411-6412, 7299-7307, 8308-8313, 9905-9918, 9986-9995`), rank telemetry freshness (`router/src/engine.rs:7490-7560`), and exact fresh tier matching (`router/src/engine.rs:5729-5778`).
        ```bash
        # Export B3_MODE="post-b2-fence" (with ACTIVE_SF_OP_ID & FENCE_GEN after Step B2)
        # OR B3_MODE="path-c-batch" (with B3_PLANNED_RESV_JSON="$AUTH_TARGETS_JSON" before Path C)
        B3_ATTEST_JSON="$(
          set -euo pipefail
          : "${DRAIN_OWNER:?}" "${DRAIN_GEN:?}" "${ROUTER_RUN_ID:?}" "${SAFETY_STORE_ID:?}" "${ROUTER_STATE_PATH:?}"
          B3_MODE="${B3_MODE:-post-b2-fence}"
          # Derive MEM_LOW_HARD_GIB and LOAD_STALE_SECS from deployed deepseek-router.service (and host-credit.env) unless explicitly set:
          B3_EXEC_LINE="$(systemctl show -p ExecStart --value deepseek-router.service || true)"
          if [ -z "${MEM_LOW_HARD_GIB:-}" ]; then
            MEM_LOW_HARD_GIB="$(printf '%s\n' "$B3_EXEC_LINE" | awk '{for(i=1;i<=NF;i++){if($i=="--mem-low-hard-gib"&&i<NF){print $(i+1);exit}else if(index($i,"--mem-low-hard-gib=")==1){sub(/^--mem-low-hard-gib=/,"",$i);print $i;exit}}}')"
          fi
          if [ -z "${MEM_LOW_HARD_GIB:-}" ] && [ -r "${HOST_CREDIT_ENV_FILE:-/etc/ds41-fleet/host-credit.env}" ]; then
            MEM_LOW_HARD_GIB="$(awk -F= '/^DS41_HOST_CREDIT_FLOOR_MIB=/{printf "%.9f\n", ($2+0)/1024.0; exit}' "${HOST_CREDIT_ENV_FILE:-/etc/ds41-fleet/host-credit.env}")"
          fi
          if [ -z "${LOAD_STALE_SECS:-}" ]; then
            LOAD_STALE_SECS="$(printf '%s\n' "$B3_EXEC_LINE" | awk '{for(i=1;i<=NF;i++){if($i=="--load-stale-secs"&&i<NF){print $(i+1);exit}else if(index($i,"--load-stale-secs=")==1){sub(/^--load-stale-secs=/,"",$i);print $i;exit}}}')"
            LOAD_STALE_SECS="${LOAD_STALE_SECS:-10.0}"
          fi
          : "${MEM_LOW_HARD_GIB:?MEM_LOW_HARD_GIB must be derived from deployed router config or set explicitly}" "${LOAD_STALE_SECS:?}"
          B3_REFRESH_ENV="$($ADMIN refresh-drained-probes \
            --owner "$DRAIN_OWNER" \
            --expected-generation "$DRAIN_GEN" \
            --expected-run-id "$ROUTER_RUN_ID")"
          B3_DRAIN_ENV="$($ADMIN drain-status)"
          B3_WORKERS_PRE_ENV="$($ADMIN workers)"
          B3_STORE_JSON="$(sudo -u ds41 /opt/ds41-fleet/router/current/bin/deepseek-router --inspect-safety-store "$ROUTER_STATE_PATH")"
          # Fetch fresh rank-0 /health/load (with fetch timestamp + X-DS-Worker-Instance header) for every cold-routable survivor:
          B3_LIVE_LOADS_JSON="$(python3 - "$B3_WORKERS_PRE_ENV" <<'PY'
import json, sys, time, urllib.request
env = json.loads(sys.argv[1])
if not isinstance(env, dict) or env.get("http_status") != 200 or not isinstance(env.get("body"), dict):
    raise SystemExit("B3 pre /workers --structured envelope invalid or non-200")
out = {}
for w in env["body"].get("workers") or []:
    if isinstance(w, dict) and w.get("eligible") is True and w.get("routable_cold") is True:
        wid, url = w.get("id"), w.get("url")
        if isinstance(wid, str) and isinstance(url, str):
            with urllib.request.urlopen(url.rstrip("/") + "/health/load", timeout=5) as resp:
                if resp.status != 200:
                    raise SystemExit(f"B3 live /health/load HTTP {resp.status} for {wid}")
                raw_wi = resp.headers.get("X-DS-Worker-Instance") if resp.headers else None
                out[wid] = {
                    "fetch_unix_ts": time.time(),
                    "header_worker_instance_id": raw_wi.strip() if isinstance(raw_wi, str) and raw_wi.strip() else None,
                    "body": json.loads(resp.read().decode("utf-8")),
                }
print(json.dumps(out))
PY
)"
          B3_WORKERS_POST_ENV="$($ADMIN workers)"

          B3_MODE_ARGS=()
          if [ "$B3_MODE" = "post-b2-fence" ]; then
            : "${ACTIVE_SF_OP_ID:?}" "${FENCE_GEN:?}"
            B3_MODE_ARGS+=(
              --target-id "ring-a"
              --target-url "http://198.51.100.11:8000"
              --expected-stop-fence-op-id "$ACTIVE_SF_OP_ID"
              --expected-fence-gen "$FENCE_GEN"
            )
          else
            : "${B3_PLANNED_RESV_JSON:?}"
            B3_MODE_ARGS+=(--planned-targets-json "$B3_PLANNED_RESV_JSON")
          fi

          python3 deploy/recovery_guard.py check-b3 \
            --mode "$B3_MODE" \
            --refresh-json "$B3_REFRESH_ENV" \
            --drain-json "$B3_DRAIN_ENV" \
            --workers-pre-json "$B3_WORKERS_PRE_ENV" \
            --workers-post-json "$B3_WORKERS_POST_ENV" \
            --safety-store-json "$B3_STORE_JSON" \
            --live-loads-json "$B3_LIVE_LOADS_JSON" \
            --drain-owner "$DRAIN_OWNER" \
            --drain-gen "$DRAIN_GEN" \
            --router-run-id "$ROUTER_RUN_ID" \
            --safety-store-id "$SAFETY_STORE_ID" \
            --state-path "$ROUTER_STATE_PATH" \
            --load-stale-secs "$LOAD_STALE_SECS" \
            --mem-low-hard-gib "$MEM_LOW_HARD_GIB" \
            --approved-reduced-coverage "${APPROVED_REDUCED_COVERAGE:-no}" \
            "${B3_MODE_ARGS[@]}"
        )"
        ```
     4. **Step B4 — Release verified active lease (`${DRAIN_OWNER:?}`, `${DRAIN_GEN:?}`, `${ROUTER_RUN_ID:?}`) and POSITIVELY CONFIRM `draining == false`:**
        ```bash
        # Keep any Case 0 external traffic hold active until Path C finishes!
        $ADMIN undrain --owner "${DRAIN_OWNER:?}" --expected-generation "${DRAIN_GEN:?}" --expected-run-id "${ROUTER_RUN_ID:?}"
        $ADMIN drain-status   # MUST confirm draining == false && router_run_id == "$ROUTER_RUN_ID" BEFORE Path C!
        ```

     **Stale `quarantined_startup_workers` pre-gated controlled restart (ONLY if `$ADMIN workers` still lists excluded ring(s) in `quarantined_startup_workers` after Path A or Path B + Path C):**
     1. Install the complete multi-member excluded startup config via **§0 Rule 0.3** (excluding EVERY non-surviving ring per Rule 0.2 — NEVER single-ring only!).
     2. Pass the pre-restart certification gate (including `--also-excluded-ring <r>` for any other committed-fenced excluded ring):
        ```bash
        python3 deploy/ds_fleet.py --config "${FLEET_CFG:?}" verify \
          --ring ring-a --off-pool \
          --expected-stop-fence-op-id "${ACTIVE_SF_OP_ID:?}" \
          --allow-stale-quarantine \
          --expected-router-release-id "${ROUTER_RELEASE_ID:?}" \
          --expected-safety-store-id "${SAFETY_STORE_ID:?}" \
          "${VERIFY_EXTRA_ARGS[@]}"
        ```
     3. Confirm `$ADMIN drain-status` shows `draining == false && pending_settlement == 0` -> execute serialized `sudo systemctl restart deepseek-router.service` -> confirm fresh `$ADMIN workers` + `--inspect-safety-store` show new `ROUTER_RUN_ID`, `quarantined_startup_workers == []`, `unsettled_worker_writes == []`, live+durable fence parity, and equal crash epochs -> return to Step 4 rank cutover before re-admitting!

   - **Path C — Clearing crash-reconstructed `pending_admit_records` / `unsettled_worker_writes` / `quarantined_startup_workers` and advancing `unclean_coverage_reconciled_epoch` (MUST run UNDRAINED, `router/src/server.rs:19168-19172`):**
     Confirm fresh `$ADMIN drain-status` shows `draining == false` on unchanged `ROUTER_RUN_ID` first (under any active Case 0 external traffic hold!).
     - **Default coverage-checked call (`"allow_maintenance_drain": false` FIRST):** construct exact `(target, coverage_snapshot)` from `$ADMIN check-coverage`, `409 mismatches[]`, or `--inspect-safety-store` `records[]` (never empty defaults for registered targets; use `"authorized_excluded": []` ONLY when advancing `unclean_coverage_reconciled_epoch` after Path B already cleared `committed_registered` and zero unaccounted records remain):
       ```bash
       $ADMIN ack-reconciled-membership --body-json '{
         "authorized_excluded": [{
           "target": {
             "worker_id": "ring-a",
             "url": "http://198.51.100.11:8000",
             "committed_reg_epoch": <committed_reg_epoch>,
             "coverage_rev": <coverage_rev>,
             "stale_pending_admit_op": <stale_pending_admit_op_or_null>
           },
           "coverage_snapshot": <actual_coverage_snapshot_from_inspect_or_mismatches>,
           "authorized_admit_op_ids": [<exact_stale_op_ids_to_abort_or_empty>]
         }],
         "intended_restored": [],
         "expected_run_id": "<router_run_id>",
         "allow_maintenance_drain": false
       }'
       ```
     - **Never-Committed First-Admission & Multi-Reservation Atomic Reconciliation (TWO distinct never-committed cases — NEVER call `acquire-stop-fence`!):**
       1. **Previously-committed target (`committed_reg_epoch >= 1` in `records[]`) on unclean crash epoch:** complete **Path B Step B3** survivor coverage gate (or record explicit operator approval) BEFORE submitting `"allow_maintenance_drain": true` with the target's exact `(target, coverage_snapshot)` from `--inspect-safety-store` (or use Path 0 + Path B if fencing for off-pool cutover).
       2. **Never-Committed First-Admission `worker_ext` (`committed_reg_epoch == 0 && committed_registered == false` in `records[]`, e.g., durable `pending_admit_records[]` row from a first-admission pre-pub crash at `router/src/server.rs:14475-14489`) OR Reservation-Only Override (zero `records[]` AND zero `pending_admit_records[]`, `router/src/store.rs:13454-13489`, `router/src/engine.rs:11653-11664`):**
          - Because the router's global reconciliation planner (`router/src/server.rs:13312-13385`) requires explicit authorization for **EVERY** outstanding unresolved operation across the router in **ONE atomic `ack-reconciled-membership` request** (`409 unaccounted_or_stale_registrations` if even a second reservation for the same target is omitted; `router/tests/integration.rs:33238-33302`), inventory ALL unresolved operations first from `$ADMIN workers` `unsettled_worker_writes[]`, `--inspect-safety-store` `pending_admit_records[]` / `records[]`, and `$ADMIN admit-receipt` / `409 mismatches[]`, group independently verified op IDs per `(worker_id, url)` into `AUTH_TARGETS_JSON`, and submit the complete `authorized_excluded` set atomically via `authorized_admit_op_ids`!
          - **Batch-level mode & Step B3 selection (`router/src/server.rs:19523-19540` applies `allow_maintenance_drain` to the ENTIRE batch!):**
            - Pure `"mode": "epoch0_worker_ext"` batch on a **clean crash epoch** (`unclean_crash_epoch == unclean_coverage_reconciled_epoch` and certain safety across durable target(s) and live workers): set `ALLOW_MAINT_OVERRIDE="no"` (`"allow_maintenance_drain": false` succeeds directly with the router's live coverage check, `router/src/engine.rs:11845-11855`).
            - Pure `"mode": "reservation_only"` batch (zero `records[]` AND zero `pending_admit_records[]` for every target, including valid URL-less standalone `RESERVED` admissions at `router/src/store.rs:12540-12546` uniquely mapped to a configured target by `(worker_id, op_id)`): Do **NOT** run Path B Step B3; set `ALLOW_MAINT_OVERRIDE="yes"` (`"allow_maintenance_drain": true` is required for both equal and unequal crash epochs at `router/src/engine.rs:11834-11858`, `router/tests/integration.rs:33010-33051`).
            - **ANY batch where `ALLOW_MAINT_OVERRIDE="yes"` is needed AND at least one target has `"mode": "epoch0_worker_ext"`** (whether due to an unclean crash epoch, uncertain safety, OR a **mixed batch** combining a `reservation_only` sibling with a clean-epoch `epoch0_worker_ext` target!): export `B3_MODE="path-c-batch"` and `B3_PLANNED_RESV_JSON="$AUTH_TARGETS_JSON"`, complete **Path B Step B1 + Step B3 (`recovery_guard.py check-b3 --mode path-c-batch`, capturing `B3_ATTEST_JSON`) + Step B4** (`undrain` and confirm `draining == false`!), and then pass `--b3-attestation-json "$B3_ATTEST_JSON"` to `recovery_guard.py build-path-c` with `ALLOW_MAINT_OVERRIDE="yes"`.
          - Run the unified [`deploy/recovery_guard.py`](../deploy/recovery_guard.py) `build-path-c` guard below (re-verifies exact live-vs-durable inventory parity right before submission, resolves URL-less reservations uniquely by `(worker_id, op_id)`, enforces the bound `B3_ATTEST_JSON` whenever `ALLOW_MAINT_OVERRIDE="yes"` covers any durable target, and emits the exact atomic `authorized_excluded` payload), submit once, verify `unsettled_worker_writes == []` & `pending_admit_records == []`, and later admit the never-committed ring **directly** via `$ADMIN add` **WITHOUT `--clear-stop-fence-op-id`** (promoting `committed_reg_epoch` `0 -> 1`):
            ```bash
            # Example AUTH_TARGETS_JSON (group ALL independently verified op IDs per target, incl. any URL-less reservation):
            #   Single/multi reservation-only:
            #     AUTH_TARGETS_JSON='[{"worker_id":"ring-a","url":"http://198.51.100.11:8000","mode":"reservation_only","op_ids":["ad-resv-1","ad-resv-2"]}]'
            #     ALLOW_MAINT_OVERRIDE="yes"
            #   Clean-epoch first-admission epoch-0 worker_ext crash (no reservation_only sibling):
            #     AUTH_TARGETS_JSON='[{"worker_id":"ring-a","url":"http://198.51.100.11:8000","mode":"epoch0_worker_ext","op_ids":["ad-first-1"]}]'
            #     ALLOW_MAINT_OVERRIDE="no"
            #   Mixed or unclean batch with any epoch0_worker_ext target: run Step B3 with B3_MODE=path-c-batch first -> pass B3_ATTEST_JSON!
            (
              set -euo pipefail
              : "${ROUTER_RUN_ID:?}" "${SAFETY_STORE_ID:?}" "${ROUTER_STATE_PATH:?}" "${AUTH_TARGETS_JSON:?}" "${ALLOW_MAINT_OVERRIDE:?}"
              C_DRAIN_ENV="$($ADMIN drain-status)"
              C_WORKERS_ENV="$($ADMIN workers)"
              C_STORE_JSON="$(sudo -u ds41 /opt/ds41-fleet/router/current/bin/deepseek-router --inspect-safety-store "$ROUTER_STATE_PATH")"
              ACK_BODY_JSON="$(python3 deploy/recovery_guard.py build-path-c \
                --drain-json "$C_DRAIN_ENV" \
                --workers-json "$C_WORKERS_ENV" \
                --safety-store-json "$C_STORE_JSON" \
                --router-run-id "$ROUTER_RUN_ID" \
                --safety-store-id "$SAFETY_STORE_ID" \
                --state-path "$ROUTER_STATE_PATH" \
                --targets-json "$AUTH_TARGETS_JSON" \
                --allow-maint-override "$ALLOW_MAINT_OVERRIDE" \
                --approved-downtime "${APPROVED_DOWNTIME:-no}" \
                --approved-reduced-coverage "${APPROVED_REDUCED_COVERAGE:-no}" \
                --b3-attestation-json "${B3_ATTEST_JSON:-}")"
              $ADMIN ack-reconciled-membership --body-json "$ACK_BODY_JSON"
            )
            ```
       In BOTH branches, confirm afterward that `unclean_coverage_reconciled_epoch == unclean_crash_epoch`, `unsettled_worker_writes == []`, `quarantined_startup_workers == []`, and `pending_admit_records == []`.

   - **Ordinary quiescent reconcile-freeze (ONLY when `unsettled_worker_writes == []` and no workers are draining):**
     Acquire a named drain per Rule 0.4 Lease Branch B + 5-Counter Quiescence Gate, refresh probes, call `$ADMIN commit-reconcile-freeze`, and **always release** (on success or abort) with `--reconcile-release`:
     ```bash
     $ADMIN undrain --owner "${DRAIN_OWNER:?}" --expected-generation "${DRAIN_GEN:?}" --expected-run-id "${ROUTER_RUN_ID:?}" --reconcile-release
     ```

4. **Clear an abandoned stop fence (only after confirming target ring is permanently retired or recovered):**
   ```bash
   $ADMIN clear-stop-fence \
     --op-id "${STOP_FENCE_OP_ID:?}" \
     --endpoint "http://198.51.100.11:8000" \
     --expected-fence-gen "${FENCE_GEN:?}" \
     --expected-run-id "${ROUTER_RUN_ID:?}"
   # (When drained under verified lease per Rule 0.4, append: --owner "${DRAIN_OWNER:?}" --expected-generation "${DRAIN_GEN:?}")
   ```

5. **Pre-check & rollback certification before rolling back `deepseek-router` itself:**
   - **Step A — Verify the distinct candidate router's data-plane authorization (`rollback-precheck`) BEFORE draining production:**
     Provision a **distinct** candidate router instance (staging host `http://198.51.100.99:30000` or isolated port `:30001` with its own `--state-path` and `--client-keys`, NEVER production `:30000` or a rank-0 port):
     ```bash
     python3 /opt/ds41-fleet/router/current/scripts/dr-admin.py rollback-precheck \
       --target-url http://198.51.100.99:30000 \
       --allowed-targets http://198.51.100.99:30000 \
       --client-key-file /etc/ds41-fleet/secrets/rollback-probe-client-key \
       --allow-model deepseek-v4.1-flash \
       --deny-model deepseek-v4.1-flash:nsfw \
       --allowed-tier 0.0 \
       --denied-tier 1.0
     ```
   - **Step B — Place production router in an ownerless drain** (0 of 3 named-tuple flags; rollback certification requires `owner == null`) and wait for all 5 quiescence counters == `0`:
     ```bash
     $ADMIN drain
     $ADMIN drain-status
     ```
   - **Step C — Certify rollback safety against the rendered compact candidate `workers.json`** (`--rollback-workers-json` is mandatory on a populated fleet):
     ```bash
     $ADMIN workers --check-rollback-safe \
       --rollback-workers-json "$(cat "${CANDIDATE_BUNDLE:?}/hosts/198.51.100.10/router/workers.json")"
     ```
     Require `"rollback_to_main_safe": true`, `"clean_shutdown_allowed": true`, `"rollback_blocked_urls": []`, and `"rollback_key_mismatch_urls": []`.
   - **If Step C fails — resume live service safely:**
     ```bash
     $ADMIN undrain
     curl -sf http://127.0.0.1:30000/readiness
     ```
   - *(If `router.diag_capture_dir` is enabled, keep `ds-diag-expire.timer` enabled and active across router rollbacks.)*

---

## 3. Common Failure Signatures & Remediation

| Failure Signature | Likely Cause | Action |
| :--- | :--- | :--- |
| Engine exits with `DS41_ERR_CONFIG` at init | `DS41_PAGE_KINDS_EXPERT_ADOPT != 0` or unsupported H8 4-switch combination | Remove non-zero `DS41_PAGE_KINDS_EXPERT_ADOPT`; run `ds_fleet.py validate` |
| Startup agreement mismatch across ranks | Mixed `libds41_fast.so` / `ds41-serve` binary or differing `DS41_*` env var on one rank | Re-render via `ds_fleet.py render`, align `current` symlinks across all 4 ranks, and restart together |
| `deepseek-router` exits with code `78` (`EX_CONFIG`) | Missing `--allowed-worker-urls`, missing/unusable admin key in `--cp-keys`, floor mismatch vs `--mem-low-hard-gib`, fenced ring left in `workers.env`, or empty `--workers-json` without `--bootstrap-empty` | Run `ds_fleet.py validate` + `preflight`; check `host-credit.env`, `router-workers.env`, and `deepseek-router.service` via §0 Rule 0.3 |
| `preflight` fails on `lane API key SHA-256 mismatch` | Router `LANE_API_KEY` differs from a ring rank-0 `api_key_file` | Re-install matching `0600` key files generated by `ds_fleet.py init-keys` |
| `MemAvailable` approaching `DS41_MIN_FREE_MIB` | Heavy concurrent KV + fragmented 2 MiB pages | Check `ds_fleet.py status` / `/health/load`; router UMA pressure shielding automatically steers new prefills to sibling rings |
| External vision HTTP `503` with `Retry-After` or `verify` fails on `/health/vision` | External encoder unreachable or server started in native/off mode instead of external | Text-only traffic continues unaffected; check `/health/vision` JSON (`external_vision=true, ready=true`) and numeric `tcp://IP:PORT` encoder endpoint |
| NVMe-KV cache empty after profile switch | Switched between `strict-cold`, `strict-decode-reuse`, and `ced128` | Expected safety isolation; each profile has its own subdirectory under `<nvme_kv_root>/` |
