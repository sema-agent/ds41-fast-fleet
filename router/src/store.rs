//! Dedicated single-OS-thread SQLite3 safety ledger (`dlopen`), exclusive `flock`,
//! full R10 two-phase JSON/sidecar migration, and `SafetyWriteGate` shutdown barrier.
//!
//! Zero external database crates: loads `libsqlite3.so.0` (Linux) or `libsqlite3.dylib` (macOS test fallback)
//! dynamically via `libc::dlopen` / `libc::dlsym`. Any load/startup/drift error fails closed.

use crate::crypto::{hex_encode, Sha256};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::os::raw::{c_char, c_int, c_uchar, c_void};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const WRITE_QUEUE_CAPACITY: usize = 64;
const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;
const SQLITE_OPEN_READONLY: c_int = 0x0000_0001;
const SQLITE_OPEN_READWRITE: c_int = 0x0000_0002;
#[cfg(unix)]
const SQLITE_OPEN_NOFOLLOW: c_int = 0x0100_0000;
const SQLITE_TEXT: c_int = 3;
const SQLITE_TRANSIENT: isize = -1;

pub const STORE_INSTANCE_ID_META_KEY: &str = "store_instance_id_v1";
pub const STORE_INIT_OP_ID_META_KEY: &str = "store_init_op_id_v1";
pub const INVENTORY_EPOCH_META_KEY: &str = "inventory_epoch_v1";
pub const UNCLEAN_CRASH_EPOCH_META_KEY: &str = "unclean_crash_epoch_v1";
pub const UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY: &str = "unclean_coverage_reconciled_epoch_v1";
pub const WORKER_EXT_PREFIX: &str = "worker_ext_v1:";
pub const STOP_FENCE_PREFIX: &str = "stop_fence_v1:";
pub const ADMIT_OP_RESERVATION_PREFIX: &str = "admit_op_reservation_v1:";
pub const ADMIT_COMMIT_RECEIPT_PREFIX: &str = "admit_commit_receipt_v1:";

pub fn is_valid_hex_32(s: &str) -> bool {
    s.len() == 32 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn is_valid_op_token(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
}

pub fn generate_csprng_hex_128() -> Result<String, StoreError> {
    let mut buf = [0u8; 16];
    let mut f = File::open("/dev/urandom")
        .map_err(|e| StoreError::fatal(format!("failed to open /dev/urandom: {e}")))?;
    f.read_exact(&mut buf)
        .map_err(|e| StoreError::fatal(format!("failed to read /dev/urandom: {e}")))?;
    Ok(hex_encode(&buf))
}

pub fn worker_ext_meta_key(worker_id: &str, url: &str) -> String {
    format!("{WORKER_EXT_PREFIX}{}", worker_safety_key(worker_id, url))
}

pub fn stop_fence_meta_key(canon_ep: &str) -> String {
    format!("{STOP_FENCE_PREFIX}{canon_ep}")
}

pub fn admit_op_reservation_meta_key(op_id: &str) -> String {
    format!("{ADMIT_OP_RESERVATION_PREFIX}{op_id}")
}

pub fn admit_commit_receipt_meta_key(op_id: &str) -> String {
    format!("{ADMIT_COMMIT_RECEIPT_PREFIX}{op_id}")
}

fn default_fence_auth_mode() -> String {
    "none".to_string()
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VersionedTarget {
    pub worker_id: String,
    pub url: String,
    pub committed_reg_epoch: u64,
    pub coverage_rev: u64,
    pub stale_pending_admit_op: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CoverageObligation {
    pub worker_id: String,
    pub url: String,
    #[serde(default)]
    pub is_eligible: bool,
    #[serde(default)]
    pub need_auth: bool,
    #[serde(default)]
    pub protected_tiers: Vec<f64>,
    #[serde(default)]
    pub had_confirmed_v2: bool,
}

impl CoverageObligation {
    pub fn union_with(&self, other: &Self) -> Self {
        let mut tiers = self.protected_tiers.clone();
        tiers.extend_from_slice(&other.protected_tiers);
        Self {
            worker_id: self.worker_id.clone(),
            url: self.url.clone(),
            is_eligible: self.is_eligible || other.is_eligible,
            need_auth: self.need_auth || other.need_auth,
            protected_tiers: normalize_tiers(&tiers),
            had_confirmed_v2: self.had_confirmed_v2 || other.had_confirmed_v2,
        }
    }
}

/// Extended per-worker safety, v2 contract, cumulative coverage, and durable registration
/// metadata stored atomically in SQLite `meta` under `worker_ext_v1:<wid|url>` (Rev 66 §§1.2, 1.3).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkerExtRecord {
    pub last_confirmed_rdp_selector_contract: u32,
    pub v2_handshake_transport_veto_instance: Option<String>,
    pub cumulative_protected_tiers: Vec<f64>,
    pub cumulative_need_auth: bool,
    pub cumulative_had_confirmed_v2: bool,
    pub last_eligible_before_drain: bool,
    pub committed_registered: bool,
    pub committed_reg_epoch: u64,
    pub coverage_rev: u64,
    pub pending_admit_op: Option<String>,
    pub pending_admit_run_id: Option<String>,
}

impl WorkerExtRecord {
    pub fn normalized(&self) -> Self {
        Self {
            last_confirmed_rdp_selector_contract: self.last_confirmed_rdp_selector_contract,
            v2_handshake_transport_veto_instance: self.v2_handshake_transport_veto_instance.clone(),
            cumulative_protected_tiers: normalize_tiers(&self.cumulative_protected_tiers),
            cumulative_need_auth: self.cumulative_need_auth,
            cumulative_had_confirmed_v2: self.cumulative_had_confirmed_v2,
            last_eligible_before_drain: self.last_eligible_before_drain,
            committed_registered: self.committed_registered,
            committed_reg_epoch: self.committed_reg_epoch,
            coverage_rev: self.coverage_rev,
            pending_admit_op: self.pending_admit_op.clone(),
            pending_admit_run_id: self.pending_admit_run_id.clone(),
        }
    }

    pub fn merge_cumulative_restrictive(&mut self, other: &Self) -> bool {
        let before_tiers = normalize_tiers(&self.cumulative_protected_tiers);
        let before_auth = self.cumulative_need_auth;
        let before_v2 = self.cumulative_had_confirmed_v2;
        let before_eligible = self.last_eligible_before_drain;
        let mut combined = before_tiers.clone();
        combined.extend_from_slice(&other.cumulative_protected_tiers);
        let next_tiers = normalize_tiers(&combined);
        let next_auth = before_auth || other.cumulative_need_auth;
        let next_v2 = before_v2
            || other.cumulative_had_confirmed_v2
            || other.last_confirmed_rdp_selector_contract >= 2;
        let next_eligible = before_eligible || other.last_eligible_before_drain;
        let changed = next_tiers != before_tiers
            || next_auth != before_auth
            || next_v2 != before_v2
            || next_eligible != before_eligible;
        self.cumulative_protected_tiers = next_tiers;
        self.cumulative_need_auth = next_auth;
        self.cumulative_had_confirmed_v2 = next_v2;
        self.last_eligible_before_drain = next_eligible;
        if other.last_confirmed_rdp_selector_contract > self.last_confirmed_rdp_selector_contract {
            self.last_confirmed_rdp_selector_contract = other.last_confirmed_rdp_selector_contract;
        }
        if self.v2_handshake_transport_veto_instance.is_none()
            && other.v2_handshake_transport_veto_instance.is_some()
        {
            self.v2_handshake_transport_veto_instance =
                other.v2_handshake_transport_veto_instance.clone();
        }
        if changed {
            self.coverage_rev = self.coverage_rev.max(other.coverage_rev).saturating_add(1);
        } else {
            self.coverage_rev = self.coverage_rev.max(other.coverage_rev);
        }
        changed
    }

    pub fn to_coverage_obligation(&self, worker_id: &str, url: &str) -> CoverageObligation {
        CoverageObligation {
            worker_id: worker_id.to_string(),
            url: url.to_string(),
            is_eligible: self.last_eligible_before_drain,
            need_auth: self.cumulative_need_auth,
            protected_tiers: normalize_tiers(&self.cumulative_protected_tiers),
            had_confirmed_v2: self.cumulative_had_confirmed_v2
                || self.last_confirmed_rdp_selector_contract >= 2,
        }
    }

    pub fn to_versioned_target(&self, worker_id: &str, url: &str, current_run_id: &str) -> VersionedTarget {
        let stale_pending_admit_op = match (&self.pending_admit_op, &self.pending_admit_run_id) {
            (Some(op), run_id) if run_id.as_deref() != Some(current_run_id) => Some(op.clone()),
            _ => None,
        };
        VersionedTarget {
            worker_id: worker_id.to_string(),
            url: url.to_string(),
            committed_reg_epoch: self.committed_reg_epoch,
            coverage_rev: self.coverage_rev,
            stale_pending_admit_op,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StopFenceClearReceipt {
    pub op_id: String,
    pub cleared_from_gen: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StopFenceRecord {
    pub fence_gen: u64,
    pub active: bool,
    pub worker_id: Option<String>,
    pub endpoint: String,
    pub op_id: Option<String>,
    #[serde(default)]
    pub transferred_from: Option<(String, u64)>,
    #[serde(default)]
    pub removal_committed: bool,
    #[serde(default)]
    pub coverage_verified: bool,
    #[serde(default = "default_fence_auth_mode")]
    pub auth_mode: String,
    #[serde(default)]
    pub auth_source: Option<String>,
    #[serde(default)]
    pub auth_drain_owner: Option<String>,
    #[serde(default)]
    pub auth_drain_gen: Option<u64>,
    #[serde(default)]
    pub prepared_reg_gen: Option<u64>,
    #[serde(default)]
    pub prepared_reg_epoch: Option<u64>,
    #[serde(default)]
    pub committed_worker_id: Option<String>,
    #[serde(default)]
    pub committed_reg_epoch: Option<u64>,
    #[serde(default)]
    pub committed_reg_gen: Option<u64>,
    #[serde(default)]
    pub committed_run_id: Option<String>,
    #[serde(default)]
    pub last_clear_receipt: Option<StopFenceClearReceipt>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmitOpReservation {
    pub admit_op_id: String,
    pub worker_id: String,
    pub url: Option<String>,
    pub expected_admit_gen: u64,
    pub router_run_id: String,
    pub state: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmitCommitReceipt {
    pub admit_op_id: String,
    pub worker_id: String,
    pub url: String,
    pub expected_admit_gen: u64,
    pub committed_reg_epoch: u64,
    pub coverage_rev: u64,
    pub router_run_id: String,
    pub coverage_snapshot: CoverageObligation,
}

/// Directory-wide legacy/foreign router artifact scan (Rev 66 §1.5).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyRouterArtifactScan {
    pub legacy_json_candidates: Vec<String>,
    pub prior_migrated_archives: Vec<String>,
    pub dirty_or_reset_sidecars: Vec<String>,
    pub foreign_db_files: Vec<String>,
    pub has_any_legacy_json_or_sidecar: bool,
}

fn is_own_init_temp_file(db_name: &str, name: &str) -> bool {
    let prefix = format!("{db_name}.init.");
    let Some(rest) = name.strip_prefix(&prefix) else {
        return false;
    };
    rest.ends_with(".tmp")
        || rest.ends_with(".tmp-journal")
        || rest.ends_with(".tmp-wal")
        || rest.ends_with(".tmp-shm")
}

fn cleanup_stale_init_temp_files(resolved_db_path: &Path) -> Result<bool, StoreError> {
    let parent = resolved_db_path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.exists() {
        return Ok(false);
    }
    let db_name = resolved_db_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if db_name.is_empty() {
        return Ok(false);
    }
    let rd = fs::read_dir(parent).map_err(|e| {
        StoreError::fatal(format!(
            "failed scanning router store dir {} for stale init temp files: {e}",
            parent.display()
        ))
    })?;
    let mut removed_any = false;
    for entry in rd {
        let entry = entry.map_err(|e| {
            StoreError::fatal(format!(
                "failed reading dir entry in {} during init temp cleanup: {e}",
                parent.display()
            ))
        })?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if is_own_init_temp_file(db_name, &name) {
            let p = entry.path();
            if p != resolved_db_path {
                match fs::remove_file(&p) {
                    Ok(()) => removed_any = true,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => {
                        return Err(StoreError::fatal(format!(
                            "failed removing stale init temp file {}: {e}",
                            p.display()
                        )));
                    }
                }
            }
        }
    }
    if removed_any {
        fsync_path(parent)?;
    }
    Ok(removed_any)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedSafetyEpochs {
    inventory_epoch: u64,
    unclean_crash_epoch: u64,
    unclean_coverage_reconciled_epoch: u64,
}

fn parse_strict_epoch_u64(key: &str, raw: Option<&String>) -> Result<u64, StoreError> {
    match raw {
        None => Ok(0),
        Some(s) => {
            if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
                return Err(StoreError::fatal(format!(
                    "corrupt safety store: invalid u64 meta {key}='{s}'"
                )));
            }
            s.parse::<u64>().map_err(|_| {
                StoreError::fatal(format!(
                    "corrupt safety store: invalid u64 meta {key}='{s}'"
                ))
            })
        }
    }
}

fn parse_and_validate_safety_epochs(
    meta: &HashMap<String, String>,
) -> Result<ParsedSafetyEpochs, StoreError> {
    let inventory_epoch =
        parse_strict_epoch_u64(INVENTORY_EPOCH_META_KEY, meta.get(INVENTORY_EPOCH_META_KEY))?;
    let mut unclean_crash_epoch = parse_strict_epoch_u64(
        UNCLEAN_CRASH_EPOCH_META_KEY,
        meta.get(UNCLEAN_CRASH_EPOCH_META_KEY),
    )?;
    let unclean_coverage_reconciled_epoch = parse_strict_epoch_u64(
        UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY,
        meta.get(UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY),
    )?;
    for bk in ["active_run", "unclean_recovery_epoch"] {
        if let Some(v) = meta.get(bk) {
            if v != "0" && v != "1" {
                return Err(StoreError::fatal(format!(
                    "corrupt safety store: invalid boolean meta {bk}='{v}'"
                )));
            }
        }
    }
    let has_legacy_unclean = meta.get("unclean_recovery_epoch").map(String::as_str) == Some("1");
    let has_explicit_crash_key = meta.contains_key(UNCLEAN_CRASH_EPOCH_META_KEY);
    if has_explicit_crash_key && unclean_crash_epoch == 0 && has_legacy_unclean {
        return Err(StoreError::fatal(
            "corrupt safety store: inconsistent unclean_recovery_epoch='1' with unclean_crash_epoch_v1='0'",
        ));
    }
    if !has_explicit_crash_key && has_legacy_unclean {
        unclean_crash_epoch = 1;
    }
    if unclean_coverage_reconciled_epoch > unclean_crash_epoch {
        return Err(StoreError::fatal(format!(
            "corrupt safety store: inconsistent epochs {UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY}={unclean_coverage_reconciled_epoch} > {UNCLEAN_CRASH_EPOCH_META_KEY}={unclean_crash_epoch}"
        )));
    }
    Ok(ParsedSafetyEpochs {
        inventory_epoch,
        unclean_crash_epoch,
        unclean_coverage_reconciled_epoch,
    })
}

/// Exhaustively scan `dirname(resolved_db_path)` across ALL basenames for any legacy JSON,
/// `.migrated*` archive, `.dirty*`/`.reset-guard*`/`.reset*`/`.corrupt*`/`.bak*` sidecar, or
/// foreign SQLite DB file (Rev 66 §1.5).
pub fn scan_legacy_router_artifacts(resolved_db_path: &Path) -> Result<LegacyRouterArtifactScan, StoreError> {
    let parent = resolved_db_path.parent().unwrap_or_else(|| Path::new("."));
    let mut scan = LegacyRouterArtifactScan::default();
    if !parent.exists() {
        return Ok(scan);
    }
    let db_name = resolved_db_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let own_files = [
        db_name.to_string(),
        format!("{db_name}-wal"),
        format!("{db_name}-shm"),
        format!("{db_name}-journal"),
        format!("{db_name}.lock"),
    ];
    let rd = fs::read_dir(parent).map_err(|e| {
        StoreError::fatal(format!("failed to scan router store directory {}: {e}", parent.display()))
    })?;
    for entry in rd {
        let entry = entry.map_err(|e| {
            StoreError::fatal(format!("failed reading directory entry in {}: {e}", parent.display()))
        })?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if own_files.iter().any(|o| o == &name) || is_own_init_temp_file(db_name, &name) {
            continue;
        }
        if name.ends_with(".json") {
            scan.legacy_json_candidates.push(name);
        } else if name.ends_with(".migrated") || name.contains(".migrated.") {
            scan.prior_migrated_archives.push(name);
        } else if name.ends_with(".dirty")
            || name.contains(".dirty.")
            || name.ends_with(".reset-guard")
            || name.contains(".reset-guard.")
            || name.ends_with(".reset")
            || name.contains(".reset.")
            || name.contains(".corrupt")
            || name.contains(".bak")
        {
            scan.dirty_or_reset_sidecars.push(name);
        } else if name.ends_with(".db")
            || name.contains(".db-")
            || name.ends_with(".db.lock")
            || name.contains(".sqlite")
        {
            scan.foreign_db_files.push(name);
        }
    }
    scan.legacy_json_candidates.sort();
    scan.prior_migrated_archives.sort();
    scan.dirty_or_reset_sidecars.sort();
    scan.foreign_db_files.sort();
    scan.has_any_legacy_json_or_sidecar = !scan.legacy_json_candidates.is_empty()
        || !scan.prior_migrated_archives.is_empty()
        || !scan.dirty_or_reset_sidecars.is_empty()
        || !scan.foreign_db_files.is_empty();
    Ok(scan)
}

/// Atomic SQLite operation for single-transaction Rev 66 §1.3 commits.
#[derive(Debug, Clone)]
pub enum AtomicStoreOp {
    UpsertSafety {
        worker_id: String,
        url: String,
        rec: SafetyRecord,
    },
    SetMeta {
        key: String,
        val: String,
    },
    /// Store-side CAS update for `worker_ext_v1:*`: refuses to overwrite a row whose
    /// `committed_registered` is `false` or whose `committed_reg_epoch != expected_committed_reg_epoch`,
    /// and refuses to insert a missing row unless `expected_committed_reg_epoch == 0`.
    UpdateWorkerExtIfCommittedEpoch {
        key: String,
        expected_committed_reg_epoch: u64,
        val: String,
    },
    InsertMetaAbsentOnly {
        key: String,
        val: String,
    },
    InsertMetaImmutableOrIdentical {
        key: String,
        val: String,
    },
    InsertMetaOrIgnore {
        key: String,
        val: String,
    },
    DeleteMeta {
        key: String,
    },
    ClearPendingAdmitWhere {
        op_id: String,
        router_run_id: String,
    },
    /// Bi-directional transactional CAS (abort side): inside the atomic write transaction,
    /// verify `admit_commit_receipt_v1:<op_id>` does NOT exist (else rollback & return
    /// `StoreError::receipt_already_committed`) AND `admit_op_reservation_v1:<op_id>` is
    /// strictly `"RESERVED"` (or absent only when `allow_absent_insert == true`), then
    /// atomically write `"ABORTED"` and optionally clear matching `worker_ext.pending_admit_op`.
    AbortReservationIfNoReceipt {
        op_id: String,
        aborted_reservation: AdmitOpReservation,
        clear_pending_run_id: Option<String>,
        allow_absent_insert: bool,
    },
    /// Bi-directional transactional CAS (commit side): inside the atomic write transaction
    /// for initial named commit AND `RetryPendingCommit`, verify `admit_op_reservation_v1:<op_id>`
    /// exists and is strictly `"RESERVED"` (and no contradictory receipt exists), then
    /// atomically transition `"RESERVED" -> "COMMITTED"` alongside inserting immutable
    /// `admit_commit_receipt_v1:<op_id>`. Unconditionally rejects `"ABORTED"` or missing rows.
    CommitAdmissionIfReserved {
        op_id: String,
        committed_reservation: AdmitOpReservation,
        receipt: AdmitCommitReceipt,
    },
    SetInventoryEpoch {
        expected_prev: u64,
        next: u64,
    },
    SetUncleanCoverageReconciledEpoch(u64),
}

// ============================================================================
// Errors & Data Model
// ============================================================================

#[derive(Debug, Clone)]
pub struct StoreError {
    pub is_config_fatal: bool,
    pub commit_outcome_unknown: bool,
    pub stale_inventory_epoch: bool,
    pub receipt_already_committed: bool,
    pub corrupt_contradictory_admission_state: bool,
    pub message: String,
}

impl StoreError {
    pub fn fatal(msg: impl Into<String>) -> Self {
        Self {
            is_config_fatal: true,
            commit_outcome_unknown: false,
            stale_inventory_epoch: false,
            receipt_already_committed: false,
            corrupt_contradictory_admission_state: false,
            message: msg.into(),
        }
    }

    pub fn runtime(msg: impl Into<String>) -> Self {
        Self {
            is_config_fatal: false,
            commit_outcome_unknown: false,
            stale_inventory_epoch: false,
            receipt_already_committed: false,
            corrupt_contradictory_admission_state: false,
            message: msg.into(),
        }
    }

    pub fn commit_unknown(msg: impl Into<String>) -> Self {
        Self {
            is_config_fatal: false,
            commit_outcome_unknown: true,
            stale_inventory_epoch: false,
            receipt_already_committed: false,
            corrupt_contradictory_admission_state: false,
            message: msg.into(),
        }
    }

    pub fn stale_inventory_epoch(msg: impl Into<String>) -> Self {
        Self {
            is_config_fatal: false,
            commit_outcome_unknown: false,
            stale_inventory_epoch: true,
            receipt_already_committed: false,
            corrupt_contradictory_admission_state: false,
            message: msg.into(),
        }
    }

    pub fn receipt_already_committed(msg: impl Into<String>) -> Self {
        Self {
            is_config_fatal: false,
            commit_outcome_unknown: false,
            stale_inventory_epoch: false,
            receipt_already_committed: true,
            corrupt_contradictory_admission_state: false,
            message: msg.into(),
        }
    }

    pub fn corrupt_contradictory_admission_state(msg: impl Into<String>) -> Self {
        Self {
            is_config_fatal: true,
            commit_outcome_unknown: false,
            stale_inventory_epoch: false,
            receipt_already_committed: false,
            corrupt_contradictory_admission_state: true,
            message: msg.into(),
        }
    }

    pub fn is_commit_outcome_unknown(&self) -> bool {
        self.commit_outcome_unknown
    }

    pub fn is_stale_inventory_epoch(&self) -> bool {
        self.stale_inventory_epoch
    }

    pub fn is_receipt_already_committed(&self) -> bool {
        self.receipt_already_committed
    }

    pub fn is_corrupt_contradictory_admission_state(&self) -> bool {
        self.corrupt_contradictory_admission_state
    }
}

/// Fault-injection modes for simulating ambiguous SQLite `COMMIT` outcomes in `exec_atomic_ops`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ExecAtomicOpsFaultMode {
    None = 0,
    /// Commit on disk first, then discard connection without updating in-memory caches and
    /// return a `commit_outcome_unknown` error (simulating post-commit IOERR / dir-fsync loss).
    AmbiguousAfterCommitLanded = 1,
    /// Roll back before `COMMIT`, discard connection, and return a `commit_outcome_unknown`
    /// error (simulating ambiguous commit failure where the transaction did not land on disk).
    AmbiguousDidNotLand = 2,
}

/// Consistent disk read-back snapshot used to reconcile an ambiguous membership commit.
#[derive(Debug, Clone, PartialEq)]
pub struct DurableAdmissionSnapshot {
    pub worker_ext: Option<WorkerExtRecord>,
    pub alias_records: Vec<(String, WorkerExtRecord)>,
    pub inventory_epoch: u64,
    pub stop_fence: Option<StopFenceRecord>,
}

impl DurableAdmissionSnapshot {
    pub fn normalized(&self) -> Self {
        let mut aliases: Vec<(String, WorkerExtRecord)> = self
            .alias_records
            .iter()
            .map(|(u, ext)| (u.clone(), ext.normalized()))
            .collect();
        aliases.sort_by(|a, b| a.0.cmp(&b.0));
        Self {
            worker_ext: self.worker_ext.as_ref().map(|x| x.normalized()),
            alias_records: aliases,
            inventory_epoch: self.inventory_epoch,
            stop_fence: self.stop_fence.clone(),
        }
    }
}

/// Consistent disk read-back snapshot used to reconcile an ambiguous named pre-publication batch.
#[derive(Debug, Clone, PartialEq)]
pub struct DurableNamedPrepubSnapshot {
    pub worker_ext: Option<WorkerExtRecord>,
    pub alias_records: Vec<(String, WorkerExtRecord)>,
    pub admit_reservation: Option<AdmitOpReservation>,
}

impl DurableNamedPrepubSnapshot {
    pub fn normalized(&self) -> Self {
        let mut aliases: Vec<(String, WorkerExtRecord)> = self
            .alias_records
            .iter()
            .map(|(u, ext)| (u.clone(), ext.normalized()))
            .collect();
        aliases.sort_by(|a, b| a.0.cmp(&b.0));
        Self {
            worker_ext: self.worker_ext.as_ref().map(|x| x.normalized()),
            alias_records: aliases,
            admit_reservation: self.admit_reservation.clone(),
        }
    }
}

/// Consistent disk read-back snapshot used to reconcile an ambiguous final named membership
/// commit or verify durable receipt/reservation/registration/epoch/fence state before `admit-abort`.
#[derive(Debug, Clone, PartialEq)]
pub struct DurableNamedCommitSnapshot {
    pub worker_ext: Option<WorkerExtRecord>,
    pub alias_records: Vec<(String, WorkerExtRecord)>,
    pub inventory_epoch: u64,
    pub stop_fence: Option<StopFenceRecord>,
    pub admit_reservation: Option<AdmitOpReservation>,
    pub admit_receipt: Option<AdmitCommitReceipt>,
}

impl DurableNamedCommitSnapshot {
    pub fn normalized(&self) -> Self {
        let mut aliases: Vec<(String, WorkerExtRecord)> = self
            .alias_records
            .iter()
            .map(|(u, ext)| (u.clone(), ext.normalized()))
            .collect();
        aliases.sort_by(|a, b| a.0.cmp(&b.0));
        Self {
            worker_ext: self.worker_ext.as_ref().map(|x| x.normalized()),
            alias_records: aliases,
            inventory_epoch: self.inventory_epoch,
            stop_fence: self.stop_fence.clone(),
            admit_reservation: self.admit_reservation.clone(),
            admit_receipt: self.admit_receipt.clone(),
        }
    }
}

/// Durable unresolved pending admission discovered in SQLite (`admit_op_reservation_v1:*`
/// with `state == "RESERVED"` and/or `worker_ext_v1:*` with `pending_admit_op.is_some()`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DurablePendingAdmission {
    pub admit_op_id: String,
    pub worker_id: String,
    pub expected_admit_gen: u64,
    pub router_run_id: String,
    pub canon_ep: Option<String>,
    pub raw_urls: Vec<String>,
}

/// Consistent disk read-back snapshot used to reconcile an ambiguous
/// `ack-reconciled-membership` commit outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct DurableReconciledMembershipSnapshot {
    pub inventory_epoch: u64,
    pub unclean_coverage_reconciled_epoch: u64,
    pub worker_exts: Vec<(String, String, Option<WorkerExtRecord>)>,
    pub admit_reservations: Vec<(String, Option<AdmitOpReservation>)>,
}

/// Single 16-state default-deny admission invariant violation surfaced by startup,
/// `DurableAdmissionInventory::from_verified_snapshot`, and `inspect_safety_store`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionStateViolation {
    pub op_id: String,
    pub violation: String,
    pub detail: String,
}

/// Summary of an audited offline transactional repair performed by
/// `SafetyStoreHandle::repair_contradictory_admissions_offline`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfflineAdmissionRepairReport {
    pub promoted_to_committed: Vec<String>,
    pub cleared_pending_ops: Vec<String>,
    pub cleared_orphan_pending_ops: Vec<String>,
}

/// Verified durable snapshot of admission & membership inventory read atomically from SQLite
/// under `read_verified_meta_snapshot` (`worker_ext_v1:*`, `admit_op_reservation_v1:*`,
/// `admit_commit_receipt_v1:*`, `inventory_epoch`, and `unclean_coverage_reconciled_epoch`).
#[derive(Debug, Clone)]
pub struct DurableAdmissionInventory {
    pub inventory_epoch: u64,
    pub unclean_coverage_reconciled_epoch: u64,
    pub worker_ext_entries: Vec<(String, String, WorkerExtRecord)>,
    pub reservations: BTreeMap<String, AdmitOpReservation>,
    pub receipts: BTreeMap<String, AdmitCommitReceipt>,
    pub stop_fences: BTreeMap<String, StopFenceRecord>,
    pub unresolved_pending: Vec<DurablePendingAdmission>,
}

impl DurableAdmissionInventory {
    pub fn from_verified_snapshot(
        meta: &HashMap<String, String>,
        inv_epoch: u64,
    ) -> Result<Self, StoreError> {
        parse_durable_admission_inventory_from_meta(meta, inv_epoch)
    }

    pub fn resolve_worker_ext(
        &self,
        worker_id: &str,
        canon_ep: &str,
    ) -> Result<Option<(String, WorkerExtRecord)>, StoreError> {
        resolve_worker_ext_in_entries(&self.worker_ext_entries, worker_id, canon_ep)
    }
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for StoreError {}

/// What the SQLite owner thread REALLY did at shutdown (reported back through `JoinHandle` / oneshot).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CleanShutdownOutcome {
    /// `active_run='0'` (and every pending restrictive row) was committed and read back by the commit.
    CleanedZero,
    /// `active_run` intentionally stays `'1'`: the write-gate barrier forbade a clean zero, a worker key is
    /// still unresolved, or there is no on-disk store at all. NOT a process failure.
    KeptActiveByGate,
    /// A clean zero was requested and allowed, but failed or was cancelled strictly BEFORE `COMMIT`
    /// started (e.g. `SQLITE_BUSY` or deadline before commit): `active_run='1'` is guaranteed on disk.
    CommitFailed(String),
    /// A clean zero `COMMIT` had ALREADY been initiated when the shared shutdown deadline expired,
    /// so whether `active_run='0'` reached disk is unknown (exit non-zero, never assume `active_run=1`).
    CommitOutcomeUnknown(String),
}

const SHUTDOWN_COMMIT_IDLE: u8 = 0;
const SHUTDOWN_COMMIT_CANCELLED: u8 = 1;
const SHUTDOWN_COMMIT_STARTED: u8 = 2;
const SHUTDOWN_COMMIT_DONE: u8 = 3;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SafetyRecord {
    pub maint: bool,
    pub zero_capacity_latched: bool,
    pub uncertain_safety: bool,
    pub uncertain_tier_safety: bool,
    pub has_seen_authoritative_rdp_allow: bool,
    pub last_confirmed_rdp_tiers: Vec<f64>,
}

impl SafetyRecord {
    pub fn normalized(&self) -> Self {
        Self {
            maint: self.maint,
            zero_capacity_latched: self.zero_capacity_latched,
            uncertain_safety: self.uncertain_safety,
            uncertain_tier_safety: self.uncertain_tier_safety,
            has_seen_authoritative_rdp_allow: self.has_seen_authoritative_rdp_allow,
            last_confirmed_rdp_tiers: normalize_tiers(&self.last_confirmed_rdp_tiers),
        }
    }

    pub fn has_restrictive(&self) -> bool {
        self.maint
            || self.zero_capacity_latched
            || self.uncertain_safety
            || self.uncertain_tier_safety
            || self.has_seen_authoritative_rdp_allow
            || !self.last_confirmed_rdp_tiers.is_empty()
    }

    pub fn merge_restrictive(base: Option<&Self>, overlay: &Self) -> Self {
        match base {
            None => overlay.normalized(),
            Some(b) => {
                let mut combined = Vec::with_capacity(
                    b.last_confirmed_rdp_tiers.len() + overlay.last_confirmed_rdp_tiers.len(),
                );
                combined.extend_from_slice(&b.last_confirmed_rdp_tiers);
                combined.extend_from_slice(&overlay.last_confirmed_rdp_tiers);
                Self {
                    maint: b.maint || overlay.maint,
                    zero_capacity_latched: b.zero_capacity_latched || overlay.zero_capacity_latched,
                    uncertain_safety: b.uncertain_safety || overlay.uncertain_safety,
                    uncertain_tier_safety: b.uncertain_tier_safety || overlay.uncertain_tier_safety,
                    has_seen_authoritative_rdp_allow: b.has_seen_authoritative_rdp_allow
                        || overlay.has_seen_authoritative_rdp_allow,
                    last_confirmed_rdp_tiers: normalize_tiers(&combined),
                }
            }
        }
    }
}

pub fn normalize_tiers(tiers: &[f64]) -> Vec<f64> {
    let mut out: Vec<f64> = tiers
        .iter()
        .copied()
        .filter(|&x| x.is_finite() && x != 0.0)
        .collect();
    out.sort_by(|a, b| a.total_cmp(b));
    out.dedup_by(|a, b| *a == *b);
    out
}

/// Authoritative per-bit latch clearances proved by a valid Stage B `/health/load` probe,
/// applied atomically inside the SAME SQLite transaction as the active worker's safety record so
/// routing is never restored ahead of historical alias latch persistence (Review Code R29 M1).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AliasLatchClear {
    pub maint: bool,
    pub zero_capacity_latched: bool,
    pub uncertain_safety: bool,
    pub uncertain_tier_safety: bool,
    /// Optional monotonic sample expiry deadline verified inside SQLite `BEGIN IMMEDIATE` before
    /// committing alias clearances so an expired Stage B sample never clears historical aliases
    /// (Review Code R30 M1).
    pub deadline_mono: Option<f64>,
}

impl AliasLatchClear {
    pub fn any(self) -> bool {
        self.maint || self.zero_capacity_latched || self.uncertain_safety || self.uncertain_tier_safety
    }
}

pub fn validate_persisted_worker_id(id: &str) -> Result<(), String> {
    if id.trim().is_empty() {
        return Err("worker id must not be empty".to_string());
    }
    if id.as_bytes().contains(&0) {
        return Err("worker id must not contain embedded NUL bytes".to_string());
    }
    Ok(())
}

pub fn worker_safety_key(worker_id: &str, url: &str) -> String {
    format!("{worker_id}|{url}")
}

// ============================================================================
// Canonical State Path Resolution
// ============================================================================

fn lexical_abspath(raw: &str) -> Result<PathBuf, StoreError> {
    let trimmed = raw.trim();
    let p = Path::new(trimmed);
    let joined = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| StoreError::fatal(format!("failed to read cwd: {e}")))?
            .join(p)
    };
    let mut out = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::Prefix(pre) => out.push(pre.as_os_str()),
            Component::RootDir => out.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(seg) => out.push(seg),
        }
    }
    if out.as_os_str().is_empty() {
        out.push("/");
    }
    Ok(out)
}

/// Map legacy `.json` or canonical/custom `.db` paths per R10-REDESIGN-V4 Rev 4 §2.1.
/// Returns `(db_path, lock_path, legacy_json_path)`.
pub fn resolve_canonical_state_paths(raw_path: &str) -> Result<(PathBuf, PathBuf, PathBuf), StoreError> {
    let abs_raw = lexical_abspath(raw_path)?;
    let parent = abs_raw
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let is_json = abs_raw
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.ends_with(".json"));
    let (db_path, legacy_json_path) = if is_json {
        (parent.join("router-state.db"), abs_raw)
    } else {
        (abs_raw, parent.join("state.json"))
    };
    let lock_path = PathBuf::from(format!("{}.lock", db_path.display()));
    Ok((db_path, lock_path, legacy_json_path))
}

#[cfg(unix)]
fn count_own_init_temp_hardlinks(real_db_path: &Path, db_meta: &fs::Metadata) -> u64 {
    let Some(parent) = real_db_path.parent() else {
        return 0;
    };
    let Some(db_name) = real_db_path.file_name().and_then(|s| s.to_str()) else {
        return 0;
    };
    let Ok(rd) = fs::read_dir(parent) else {
        return 0;
    };
    let target_dev = db_meta.dev();
    let target_ino = db_meta.ino();
    let mut matches: u64 = 0;
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !is_own_init_temp_file(db_name, &name) {
            continue;
        }
        let p = entry.path();
        if p == real_db_path {
            continue;
        }
        if let Ok(m) = fs::symlink_metadata(&p) {
            if m.file_type().is_file() && m.dev() == target_dev && m.ino() == target_ino {
                matches = matches.saturating_add(1);
            }
        }
    }
    matches
}

fn validate_db_leaf_regular_no_links(
    real_db_path: &Path,
    must_exist: bool,
    allow_own_init_temp_links: bool,
) -> Result<(), StoreError> {
    match fs::symlink_metadata(real_db_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(StoreError::fatal(format!(
                    "safety store database {} MUST NOT be a symlink",
                    real_db_path.display()
                )));
            }
            if !meta.file_type().is_file() {
                return Err(StoreError::fatal(format!(
                    "safety store database {} is not a regular file",
                    real_db_path.display()
                )));
            }
            #[cfg(unix)]
            {
                let nlink = meta.nlink();
                if nlink > 1 {
                    let allowed_extra = if allow_own_init_temp_links {
                        count_own_init_temp_hardlinks(real_db_path, &meta)
                    } else {
                        0
                    };
                    if nlink.saturating_sub(1) != allowed_extra {
                        return Err(StoreError::fatal(format!(
                            "safety store database {} MUST NOT be hard-linked (nlink={nlink})",
                            real_db_path.display()
                        )));
                    }
                }
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if must_exist {
                Err(StoreError::fatal(format!(
                    "safety store database does not exist: {}",
                    real_db_path.display()
                )))
            } else {
                Ok(())
            }
        }
        Err(e) => Err(StoreError::fatal(format!(
            "failed to inspect safety store database {}: {e}",
            real_db_path.display()
        ))),
    }
}

/// Unifies canonical parent-directory resolution, DB leaf symlink/hard-link rejection, and
/// sidecar `.lock` derivation between runtime `open_and_initialize`, fresh store init, and
/// `repair_contradictory_admissions_offline`.
fn resolve_verified_db_and_lock_paths(
    db_path: &Path,
    legacy_json_path: &Path,
    must_exist: bool,
    allow_own_init_temp_links: bool,
) -> Result<(PathBuf, PathBuf, PathBuf), StoreError> {
    let parent = db_path.parent().unwrap_or_else(|| Path::new("."));
    let db_name = db_path.file_name().ok_or_else(|| {
        StoreError::fatal(format!(
            "invalid safety store database path (missing filename): {}",
            db_path.display()
        ))
    })?;
    if !must_exist {
        fs::create_dir_all(parent).map_err(|e| {
            StoreError::fatal(format!(
                "failed to create state dir {}: {e}",
                parent.display()
            ))
        })?;
    } else if !parent.is_dir() {
        return Err(StoreError::fatal(format!(
            "safety store directory does not exist: {}",
            parent.display()
        )));
    }
    let real_parent = fs::canonicalize(parent).map_err(|e| {
        StoreError::fatal(format!(
            "failed to canonicalize state dir {}: {e}",
            parent.display()
        ))
    })?;
    if !real_parent.is_dir() {
        return Err(StoreError::fatal(format!(
            "safety store canonical parent is not a directory: {}",
            real_parent.display()
        )));
    }
    let real_db_path = real_parent.join(db_name);
    let real_lock_path = PathBuf::from(format!("{}.lock", real_db_path.display()));
    let real_legacy_path = legacy_json_path
        .file_name()
        .map(|n| real_parent.join(n))
        .unwrap_or_else(|| legacy_json_path.to_path_buf());
    validate_db_leaf_regular_no_links(&real_db_path, must_exist, allow_own_init_temp_links)?;
    Ok((real_db_path, real_lock_path, real_legacy_path))
}

fn acquire_verified_exclusive_store_lock(
    real_lock_path: &Path,
    real_db_path: &Path,
    must_exist: bool,
    allow_own_init_temp_links: bool,
    context: &str,
) -> Result<(File, Option<(File, (u64, u64))>), StoreError> {
    validate_db_leaf_regular_no_links(real_db_path, must_exist, allow_own_init_temp_links)?;
    let mut lock_opts = OpenOptions::new();
    lock_opts.create(true).read(true).write(true).truncate(false);
    #[cfg(unix)]
    {
        lock_opts.custom_flags(libc::O_NOFOLLOW).mode(0o600);
    }
    let lock_file = lock_opts.open(real_lock_path).map_err(|e| {
        StoreError::fatal(format!(
            "{context}: failed to open state lock {}: {e}",
            real_lock_path.display()
        ))
    })?;
    let lock_meta = lock_file.metadata().map_err(|e| {
        StoreError::fatal(format!(
            "{context}: failed to stat state lock {}: {e}",
            real_lock_path.display()
        ))
    })?;
    if !lock_meta.is_file() {
        return Err(StoreError::fatal(format!(
            "{context}: state lock {} is not a regular file",
            real_lock_path.display()
        )));
    }
    #[cfg(unix)]
    {
        if lock_meta.nlink() > 1 {
            return Err(StoreError::fatal(format!(
                "{context}: state lock {} MUST NOT be hard-linked (nlink={})",
                real_lock_path.display(),
                lock_meta.nlink()
            )));
        }
        fs::set_permissions(real_lock_path, fs::Permissions::from_mode(0o600)).map_err(|e| {
            StoreError::fatal(format!(
                "{context}: failed to chmod 0600 on {}: {e}",
                real_lock_path.display()
            ))
        })?;
        use std::os::unix::io::AsRawFd;
        let rc = unsafe { libc::flock(lock_file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            return Err(StoreError::fatal(format!(
                "{context}: failed to acquire exclusive flock on {} (contested by a running router): {err}",
                real_lock_path.display()
            )));
        }
    }
    // Re-validate DB leaf under the held lock (and keep its O_NOFOLLOW verification fd open
    // until `open_verified_sqlite_connection` binds the SQLite open to the same inode).
    validate_db_leaf_regular_no_links(real_db_path, must_exist, allow_own_init_temp_links)?;
    let locked_db = match fs::symlink_metadata(real_db_path) {
        Ok(_) => {
            let mut db_opts = OpenOptions::new();
            db_opts.read(true);
            #[cfg(unix)]
            {
                db_opts.custom_flags(libc::O_NOFOLLOW);
            }
            let db_file = db_opts.open(real_db_path).map_err(|e| {
                StoreError::fatal(format!(
                    "{context}: failed to verify safety store database {} with O_NOFOLLOW: {e}",
                    real_db_path.display()
                ))
            })?;
            let db_meta = db_file.metadata().map_err(|e| {
                StoreError::fatal(format!(
                    "{context}: failed to stat safety store database {}: {e}",
                    real_db_path.display()
                ))
            })?;
            if !db_meta.is_file() {
                return Err(StoreError::fatal(format!(
                    "{context}: safety store database {} is not a regular file",
                    real_db_path.display()
                )));
            }
            #[cfg(unix)]
            {
                let nlink = db_meta.nlink();
                if nlink > 1 {
                    let allowed_extra = if allow_own_init_temp_links {
                        count_own_init_temp_hardlinks(real_db_path, &db_meta)
                    } else {
                        0
                    };
                    if nlink.saturating_sub(1) != allowed_extra {
                        return Err(StoreError::fatal(format!(
                            "{context}: safety store database {} MUST NOT be hard-linked (nlink={nlink})",
                            real_db_path.display()
                        )));
                    }
                }
            }
            let db_id = (db_meta.dev(), db_meta.ino());
            Some((db_file, db_id))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !must_exist => None,
        Err(e) => {
            return Err(StoreError::fatal(format!(
                "{context}: failed to inspect safety store database {}: {e}",
                real_db_path.display()
            )));
        }
    };
    Ok((lock_file, locked_db))
}

// ============================================================================
// Dynamic SQLite3 C FFI (dlopen)
// ============================================================================

#[repr(C)]
struct Sqlite3 {
    _private: [u8; 0],
}

#[repr(C)]
struct Sqlite3Stmt {
    _private: [u8; 0],
}

#[cfg(unix)]
type SqliteSyscallPtr = unsafe extern "C" fn();

#[repr(C)]
#[allow(dead_code)]
struct Sqlite3Vfs {
    i_version: c_int,
    sz_os_file: c_int,
    mx_pathname: c_int,
    p_next: *mut Sqlite3Vfs,
    z_name: *const c_char,
    p_app_data: *mut c_void,
    x_open: *const c_void,
    x_delete: *const c_void,
    x_access: *const c_void,
    x_full_pathname: *const c_void,
    x_dl_open: *const c_void,
    x_dl_error: *const c_void,
    x_dl_sym: *const c_void,
    x_dl_close: *const c_void,
    x_randomness: *const c_void,
    x_sleep: *const c_void,
    x_current_time: *const c_void,
    x_get_last_error: *const c_void,
    x_current_time_int64: *const c_void,
    #[cfg(unix)]
    x_set_system_call: Option<
        unsafe extern "C" fn(*mut Sqlite3Vfs, *const c_char, Option<SqliteSyscallPtr>) -> c_int,
    >,
    #[cfg(not(unix))]
    x_set_system_call: *const c_void,
    #[cfg(unix)]
    x_get_system_call:
        Option<unsafe extern "C" fn(*mut Sqlite3Vfs, *const c_char) -> Option<SqliteSyscallPtr>>,
    #[cfg(not(unix))]
    x_get_system_call: *const c_void,
    #[cfg(unix)]
    x_next_system_call: Option<unsafe extern "C" fn(*mut Sqlite3Vfs, *const c_char) -> *const c_char>,
    #[cfg(not(unix))]
    x_next_system_call: *const c_void,
}

type SqliteOpenV2Fn = unsafe extern "C" fn(*const c_char, *mut *mut Sqlite3, c_int, *const c_char) -> c_int;
type SqliteCloseV2Fn = unsafe extern "C" fn(*mut Sqlite3) -> c_int;
type SqliteExecFn = unsafe extern "C" fn(
    *mut Sqlite3,
    *const c_char,
    *const c_void,
    *mut c_void,
    *mut *mut c_char,
) -> c_int;
type SqlitePrepareV2Fn = unsafe extern "C" fn(
    *mut Sqlite3,
    *const c_char,
    c_int,
    *mut *mut Sqlite3Stmt,
    *mut *const c_char,
) -> c_int;
type SqliteStepFn = unsafe extern "C" fn(*mut Sqlite3Stmt) -> c_int;
type SqliteFinalizeFn = unsafe extern "C" fn(*mut Sqlite3Stmt) -> c_int;
type SqliteBindTextFn = unsafe extern "C" fn(*mut Sqlite3Stmt, c_int, *const c_char, c_int, isize) -> c_int;
type SqliteBindInt64Fn = unsafe extern "C" fn(*mut Sqlite3Stmt, c_int, i64) -> c_int;
type SqliteColumnTextFn = unsafe extern "C" fn(*mut Sqlite3Stmt, c_int) -> *const c_uchar;
type SqliteColumnBlobFn = unsafe extern "C" fn(*mut Sqlite3Stmt, c_int) -> *const c_void;
type SqliteColumnTypeFn = unsafe extern "C" fn(*mut Sqlite3Stmt, c_int) -> c_int;
type SqliteColumnBytesFn = unsafe extern "C" fn(*mut Sqlite3Stmt, c_int) -> c_int;
type SqliteColumnInt64Fn = unsafe extern "C" fn(*mut Sqlite3Stmt, c_int) -> i64;
type SqliteColumnCountFn = unsafe extern "C" fn(*mut Sqlite3Stmt) -> c_int;
type SqliteBusyTimeoutFn = unsafe extern "C" fn(*mut Sqlite3, c_int) -> c_int;
type SqliteErrmsgFn = unsafe extern "C" fn(*mut Sqlite3) -> *const c_char;
type SqliteFreeFn = unsafe extern "C" fn(*mut c_void);
type SqliteLibversionFn = unsafe extern "C" fn() -> *const c_char;
type SqliteVfsFindFn = unsafe extern "C" fn(*const c_char) -> *mut Sqlite3Vfs;

struct SqliteApi {
    open_v2: SqliteOpenV2Fn,
    close_v2: SqliteCloseV2Fn,
    exec: SqliteExecFn,
    prepare_v2: SqlitePrepareV2Fn,
    step: SqliteStepFn,
    finalize: SqliteFinalizeFn,
    bind_text: SqliteBindTextFn,
    bind_int64: SqliteBindInt64Fn,
    column_text: SqliteColumnTextFn,
    column_blob: SqliteColumnBlobFn,
    column_type: SqliteColumnTypeFn,
    column_bytes: SqliteColumnBytesFn,
    column_int64: SqliteColumnInt64Fn,
    column_count: SqliteColumnCountFn,
    busy_timeout: SqliteBusyTimeoutFn,
    errmsg: SqliteErrmsgFn,
    free: SqliteFreeFn,
    libversion: SqliteLibversionFn,
    #[allow(dead_code)]
    vfs_find: SqliteVfsFindFn,
}

unsafe impl Send for SqliteApi {}
unsafe impl Sync for SqliteApi {}

static SQLITE_API: OnceLock<Result<SqliteApi, String>> = OnceLock::new();

unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Result<T, String> {
    let _ = libc::dlerror();
    let ptr = libc::dlsym(handle, name.as_ptr());
    if ptr.is_null() {
        let err_ptr = libc::dlerror();
        let detail = if err_ptr.is_null() {
            "unknown dlsym error".to_string()
        } else {
            CStr::from_ptr(err_ptr).to_string_lossy().into_owned()
        };
        return Err(format!("missing sqlite3 symbol {}: {detail}", name.to_string_lossy()));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

fn get_sqlite_api() -> Result<&'static SqliteApi, StoreError> {
    let res = SQLITE_API.get_or_init(|| unsafe {
        #[cfg(target_os = "linux")]
        let candidates: &[&CStr] = &[c"libsqlite3.so.0"];
        #[cfg(target_os = "macos")]
        let candidates: &[&CStr] = &[c"libsqlite3.dylib"];
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        let candidates: &[&CStr] = &[c"libsqlite3.so.0"];

        let mut handle: *mut c_void = ptr::null_mut();
        let mut last_err = String::new();
        for lib in candidates {
            handle = libc::dlopen(lib.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if !handle.is_null() {
                break;
            }
            let ep = libc::dlerror();
            last_err = if ep.is_null() {
                "dlopen returned null".to_string()
            } else {
                CStr::from_ptr(ep).to_string_lossy().into_owned()
            };
        }
        if handle.is_null() {
            return Err(format!("failed to dlopen libsqlite3: {last_err}"));
        }
        Ok(SqliteApi {
            open_v2: load_sym(handle, c"sqlite3_open_v2")?,
            close_v2: load_sym(handle, c"sqlite3_close_v2")?,
            exec: load_sym(handle, c"sqlite3_exec")?,
            prepare_v2: load_sym(handle, c"sqlite3_prepare_v2")?,
            step: load_sym(handle, c"sqlite3_step")?,
            finalize: load_sym(handle, c"sqlite3_finalize")?,
            bind_text: load_sym(handle, c"sqlite3_bind_text")?,
            bind_int64: load_sym(handle, c"sqlite3_bind_int64")?,
            column_text: load_sym(handle, c"sqlite3_column_text")?,
            column_blob: load_sym(handle, c"sqlite3_column_blob")?,
            column_type: load_sym(handle, c"sqlite3_column_type")?,
            column_bytes: load_sym(handle, c"sqlite3_column_bytes")?,
            column_int64: load_sym(handle, c"sqlite3_column_int64")?,
            column_count: load_sym(handle, c"sqlite3_column_count")?,
            busy_timeout: load_sym(handle, c"sqlite3_busy_timeout")?,
            errmsg: load_sym(handle, c"sqlite3_errmsg")?,
            free: load_sym(handle, c"sqlite3_free")?,
            libversion: load_sym(handle, c"sqlite3_libversion")?,
            vfs_find: load_sym(handle, c"sqlite3_vfs_find")?,
        })
    });
    match res {
        Ok(api) => Ok(api),
        Err(msg) => Err(StoreError::fatal(msg.clone())),
    }
}

/// Resolve runtime `dlopen` `libsqlite3` realpath via `dladdr`, `sqlite3_libversion()`, and SHA-256
/// for `--print-runtime-deps` benchmark provenance (Rev 66 §1.5).
pub fn runtime_sqlite_dep_info() -> Result<Value, StoreError> {
    let api = get_sqlite_api()?;
    let version = unsafe {
        let p = (api.libversion)();
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    let mut info = std::mem::MaybeUninit::<libc::Dl_info>::zeroed();
    let ok = unsafe { libc::dladdr(api.open_v2 as *const c_void, info.as_mut_ptr()) };
    if ok == 0 {
        return Err(StoreError::fatal("dladdr failed for dlopen'd libsqlite3"));
    }
    let info = unsafe { info.assume_init() };
    if info.dli_fname.is_null() {
        return Err(StoreError::fatal("dladdr returned null dli_fname for libsqlite3"));
    }
    let raw_path = unsafe { CStr::from_ptr(info.dli_fname).to_string_lossy().into_owned() };
    let realpath = fs::canonicalize(&raw_path)
        .unwrap_or_else(|_| PathBuf::from(&raw_path));
    let mut fh = File::open(&realpath).map_err(|e| {
        StoreError::fatal(format!("failed to open libsqlite3 {}: {e}", realpath.display()))
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = fh.read(&mut buf).map_err(|e| {
            StoreError::fatal(format!("failed to read libsqlite3 {}: {e}", realpath.display()))
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let sha256 = hex_encode(&hasher.finalize());
    Ok(serde_json::json!({
        "libsqlite3_path": raw_path,
        "libsqlite3_realpath": realpath.to_string_lossy(),
        "libsqlite3_sha256": sha256,
        "sqlite3_libversion": version,
        "sqlite3_version": version,
    }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DbEncoding {
    Utf8,
    Utf16Le,
    Utf16Be,
}

const STAGEB_RESTORE_PREFIX: &str = "stageb_restore_v1:";
const UNATTRIBUTABLE_LEGACY_META_KEY: &str = "unattributable_legacy_safety_v1";

fn is_ascii_prefix_in_any_encoding(raw: &[u8], ascii_prefix: &str) -> bool {
    let pb = ascii_prefix.as_bytes();
    if raw.starts_with(pb) {
        return true;
    }
    if raw.len() >= pb.len() * 2 {
        let matches_le = pb
            .iter()
            .enumerate()
            .all(|(i, &b)| raw[2 * i] == b && raw[2 * i + 1] == 0);
        if matches_le {
            return true;
        }
        let matches_be = pb
            .iter()
            .enumerate()
            .all(|(i, &b)| raw[2 * i] == 0 && raw[2 * i + 1] == b);
        if matches_be {
            return true;
        }
    }
    false
}

fn legacy_migrated_worker_id(raw_key: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(raw_key);
    let hex = hex_encode(&hasher.finalize());
    format!("__legacy_id_{}", &hex[..16])
}

fn rank_deadlines_json_has_v2(raw: &str) -> bool {
    serde_json::from_str::<Value>(raw)
        .ok()
        .and_then(|v| v.get("gens")?.as_object().cloned())
        .is_some_and(|gens| gens.keys().any(|gk| gk.starts_with("v2:")))
}

fn is_canonical_rank_gen_key(gkey: &str) -> bool {
    if gkey == "v1" {
        return true;
    }
    gkey.strip_prefix("v2:")
        .and_then(|s| s.parse::<u64>().ok().filter(|&g| g != 0).map(|g| format!("v2:{g}")))
        .is_some_and(|canon| canon == gkey)
}

/// Pure RFC 8259 byte-slice validator for `rank_deadlines_v1` JSON payloads (ZERO `serde_json::Value`,
/// immune to `serde_json` `arbitrary_precision` object-as-number spoofing and duplicate-key collapse;
/// Review W2A-R8/R9):
/// - Rejects duplicate object keys (after full `\uXXXX` / surrogate-pair unescaping) at every nesting
///   depth (top-level, `gens`, and host maps).
/// - Rejects non-canonical generation aliases (`v2:07`, `v2:+7`), empty `gens={}`, empty host maps,
///   unknown top-level keys, non-finite floats, mixed pair/scalar schemas, object-shaped leaves, and
///   trailing bytes.
/// - When `allow_r8_scalar` is true, also accepts the historical R8 single-float schema (`host -> num`)
///   provided every leaf is a literal JSON number token with no duplicate or alias keys.
fn validate_strict_rank_deadlines_json(raw: &str, allow_r8_scalar: bool) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum EntryKind {
        Pair,
        Scalar,
    }

    struct Parser<'a> {
        s: &'a str,
        b: &'a [u8],
        i: usize,
    }

    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
                self.i += 1;
            }
        }

        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.b.get(self.i).copied()
        }

        fn expect(&mut self, ch: u8) -> Result<(), ()> {
            self.skip_ws();
            if self.b.get(self.i) == Some(&ch) {
                self.i += 1;
                Ok(())
            } else {
                Err(())
            }
        }

        fn parse_hex4(&mut self) -> Result<u16, ()> {
            if self.i + 4 > self.b.len()
                || !self.b[self.i..self.i + 4].iter().all(u8::is_ascii_hexdigit)
            {
                return Err(());
            }
            let s = &self.s[self.i..self.i + 4];
            let v = u16::from_str_radix(s, 16).map_err(|_| ())?;
            self.i += 4;
            Ok(v)
        }

        fn parse_string(&mut self) -> Result<String, ()> {
            self.expect(b'"')?;
            let mut out = String::new();
            while self.i < self.b.len() {
                let c = self.b[self.i];
                if c == b'"' {
                    self.i += 1;
                    return Ok(out);
                }
                if c < 0x20 {
                    return Err(());
                }
                if c == b'\\' {
                    self.i += 1;
                    if self.i >= self.b.len() {
                        return Err(());
                    }
                    let esc = self.b[self.i];
                    self.i += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u1 = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&u1) {
                                if self.i + 2 > self.b.len()
                                    || self.b[self.i] != b'\\'
                                    || self.b[self.i + 1] != b'u'
                                {
                                    return Err(());
                                }
                                self.i += 2;
                                let u2 = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&u2) {
                                    return Err(());
                                }
                                let cp = 0x10000
                                    + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                out.push(char::from_u32(cp).ok_or(())?);
                            } else if (0xDC00..=0xDFFF).contains(&u1) {
                                return Err(());
                            } else {
                                out.push(char::from_u32(u1 as u32).ok_or(())?);
                            }
                        }
                        _ => return Err(()),
                    }
                } else {
                    // `self.s` is already validated UTF-8 and ASCII delimiters (`"`, `\`, <0x20)
                    // are never UTF-8 continuation bytes, so slicing the unescaped span is O(N)
                    // instead of O(N^2) (Review W2A-R10 M3).
                    let start = self.i;
                    while self.i < self.b.len() {
                        let ch = self.b[self.i];
                        if ch == b'"' || ch == b'\\' || ch < 0x20 {
                            break;
                        }
                        self.i += 1;
                    }
                    out.push_str(&self.s[start..self.i]);
                }
            }
            Err(())
        }

        fn parse_finite_number(&mut self) -> Result<f64, ()> {
            self.skip_ws();
            let start = self.i;
            if self.b.get(self.i) == Some(&b'-') {
                self.i += 1;
            }
            match self.b.get(self.i).copied() {
                Some(b'0') => self.i += 1,
                Some(b'1'..=b'9') => {
                    self.i += 1;
                    while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                        self.i += 1;
                    }
                }
                _ => return Err(()),
            }
            if self.b.get(self.i) == Some(&b'.') {
                self.i += 1;
                if !self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                    return Err(());
                }
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
                self.i += 1;
                if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                    self.i += 1;
                }
                if !self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                    return Err(());
                }
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| ())?;
            let v: f64 = s.parse().map_err(|_| ())?;
            if v.is_finite() { Ok(v) } else { Err(()) }
        }

        fn parse_host_val(&mut self, allow_scalar: bool) -> Result<EntryKind, ()> {
            match self.peek() {
                Some(b'[') => {
                    self.i += 1;
                    let _a = self.parse_finite_number()?;
                    self.expect(b',')?;
                    let _b = self.parse_finite_number()?;
                    self.expect(b']')?;
                    Ok(EntryKind::Pair)
                }
                Some(b'-' | b'0'..=b'9') if allow_scalar => {
                    let _v = self.parse_finite_number()?;
                    Ok(EntryKind::Scalar)
                }
                _ => Err(()),
            }
        }

        fn parse_host_map(&mut self, allow_scalar: bool) -> Result<EntryKind, ()> {
            self.expect(b'{')?;
            if self.peek() == Some(b'}') {
                return Err(());
            }
            let mut seen = HashSet::new();
            let mut kind: Option<EntryKind> = None;
            loop {
                let host = self.parse_string()?;
                if !seen.insert(host) {
                    return Err(());
                }
                self.expect(b':')?;
                let k = self.parse_host_val(allow_scalar)?;
                match kind {
                    None => kind = Some(k),
                    Some(prev) if prev == k => {}
                    Some(_) => return Err(()),
                }
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b'}') => {
                        self.i += 1;
                        return kind.ok_or(());
                    }
                    _ => return Err(()),
                }
            }
        }

        fn parse_gens_map(&mut self, allow_scalar: bool) -> Result<(), ()> {
            self.expect(b'{')?;
            if self.peek() == Some(b'}') {
                return Err(());
            }
            let mut seen = HashSet::new();
            let mut kind: Option<EntryKind> = None;
            loop {
                let gkey = self.parse_string()?;
                if !is_canonical_rank_gen_key(&gkey) || !seen.insert(gkey) {
                    return Err(());
                }
                self.expect(b':')?;
                let k = self.parse_host_map(allow_scalar)?;
                match kind {
                    None => kind = Some(k),
                    Some(prev) if prev == k => {}
                    Some(_) => return Err(()),
                }
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b'}') => {
                        self.i += 1;
                        return kind.map(|_| ()).ok_or(());
                    }
                    _ => return Err(()),
                }
            }
        }

        fn parse_root(&mut self, allow_scalar: bool) -> Result<(), ()> {
            self.expect(b'{')?;
            if self.peek() == Some(b'}') {
                return Err(());
            }
            let mut seen_boot = false;
            let mut seen_gens = false;
            loop {
                let key = self.parse_string()?;
                self.expect(b':')?;
                match key.as_str() {
                    "boot_id" => {
                        if seen_boot {
                            return Err(());
                        }
                        let _ = self.parse_string()?;
                        seen_boot = true;
                    }
                    "gens" => {
                        if seen_gens {
                            return Err(());
                        }
                        self.parse_gens_map(allow_scalar)?;
                        seen_gens = true;
                    }
                    _ => return Err(()),
                }
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b'}') => {
                        self.i += 1;
                        break;
                    }
                    _ => return Err(()),
                }
            }
            if !seen_boot || !seen_gens {
                return Err(());
            }
            self.skip_ws();
            if self.i != self.b.len() {
                return Err(());
            }
            Ok(())
        }
    }

    let mut p = Parser { s: raw, b: raw.as_bytes(), i: 0 };
    p.parse_root(allow_r8_scalar).is_ok()
}

/// Strictly validate a persisted `credit_debt_v1:*` JSON ledger against the exact runtime schema
/// without `serde_json::Value` (immune to `arbitrary_precision` object spoofing and duplicate-key
/// collapse). Any unknown key, duplicate key, wrong field type, non-array `pending`, or partly
/// malformed 3-/4-column entry returns `false` so startup preserves the raw row and fences the
/// canonical endpoint instead of silently dropping recoverable debt (Review ItemA-R3 H1).
fn validate_strict_credit_debt_json(raw: &str) -> bool {
    struct Parser<'a> {
        s: &'a str,
        b: &'a [u8],
        i: usize,
    }
    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
                self.i += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.b.get(self.i).copied()
        }
        fn expect_byte(&mut self, ch: u8) -> Result<(), ()> {
            self.skip_ws();
            if self.b.get(self.i) == Some(&ch) {
                self.i += 1;
                Ok(())
            } else {
                Err(())
            }
        }
        fn expect_lit(&mut self, lit: &[u8]) -> Result<(), ()> {
            self.skip_ws();
            if self.b.get(self.i..self.i + lit.len()) == Some(lit) {
                self.i += lit.len();
                Ok(())
            } else {
                Err(())
            }
        }
        fn parse_hex4(&mut self) -> Result<u16, ()> {
            if self.i + 4 > self.b.len() {
                return Err(());
            }
            let mut val = 0u16;
            for j in 0..4 {
                let d = match self.b[self.i + j] {
                    b'0'..=b'9' => (self.b[self.i + j] - b'0') as u16,
                    b'a'..=b'f' => (self.b[self.i + j] - b'a' + 10) as u16,
                    b'A'..=b'F' => (self.b[self.i + j] - b'A' + 10) as u16,
                    _ => return Err(()),
                };
                val = (val << 4) | d;
            }
            self.i += 4;
            Ok(val)
        }
        fn parse_string(&mut self) -> Result<String, ()> {
            self.expect_byte(b'"')?;
            let mut out = String::new();
            while self.i < self.b.len() {
                let c = self.b[self.i];
                if c == b'"' {
                    self.i += 1;
                    return Ok(out);
                }
                if c < 0x20 {
                    return Err(());
                }
                if c == b'\\' {
                    self.i += 1;
                    if self.i >= self.b.len() {
                        return Err(());
                    }
                    let esc = self.b[self.i];
                    self.i += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u1 = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&u1) {
                                if self.i + 2 > self.b.len()
                                    || self.b[self.i] != b'\\'
                                    || self.b[self.i + 1] != b'u'
                                {
                                    return Err(());
                                }
                                self.i += 2;
                                let u2 = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&u2) {
                                    return Err(());
                                }
                                let cp = 0x10000
                                    + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                out.push(char::from_u32(cp).ok_or(())?);
                            } else if (0xDC00..=0xDFFF).contains(&u1) {
                                return Err(());
                            } else {
                                out.push(char::from_u32(u1 as u32).ok_or(())?);
                            }
                        }
                        _ => return Err(()),
                    }
                } else {
                    let start = self.i;
                    while self.i < self.b.len() {
                        let ch = self.b[self.i];
                        if ch == b'"' || ch == b'\\' || ch < 0x20 {
                            break;
                        }
                        self.i += 1;
                    }
                    out.push_str(&self.s[start..self.i]);
                }
            }
            Err(())
        }
        fn parse_bool(&mut self) -> Result<bool, ()> {
            match self.peek() {
                Some(b't') => {
                    self.expect_lit(b"true")?;
                    Ok(true)
                }
                Some(b'f') => {
                    self.expect_lit(b"false")?;
                    Ok(false)
                }
                _ => Err(()),
            }
        }
        fn parse_positive_finite_f64(&mut self) -> Result<f64, ()> {
            self.skip_ws();
            let start = self.i;
            if self.b.get(self.i) == Some(&b'-') {
                self.i += 1;
            }
            match self.b.get(self.i).copied() {
                Some(b'0') => self.i += 1,
                Some(b'1'..=b'9') => {
                    self.i += 1;
                    while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                        self.i += 1;
                    }
                }
                _ => return Err(()),
            }
            if self.b.get(self.i) == Some(&b'.') {
                self.i += 1;
                if !self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                    return Err(());
                }
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
                self.i += 1;
                if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                    self.i += 1;
                }
                if !self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                    return Err(());
                }
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| ())?;
            let v: f64 = s.parse().map_err(|_| ())?;
            if v.is_finite() && v > 0.0 { Ok(v) } else { Err(()) }
        }
        fn parse_nullable_nonzero_u64(&mut self) -> Result<Option<u64>, ()> {
            match self.peek() {
                Some(b'n') => {
                    self.expect_lit(b"null")?;
                    Ok(None)
                }
                Some(b'1'..=b'9') => {
                    let start = self.i;
                    while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                        self.i += 1;
                    }
                    // Reject fractional or exponent forms for integer engine_gen.
                    if matches!(self.b.get(self.i), Some(b'.' | b'e' | b'E')) {
                        return Err(());
                    }
                    let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| ())?;
                    let v: u64 = s.parse().map_err(|_| ())?;
                    if v > 0 { Ok(Some(v)) } else { Err(()) }
                }
                _ => Err(()),
            }
        }
        fn parse_pending_row(&mut self) -> Result<(), ()> {
            self.expect_byte(b'[')?;
            let _peak_gib = self.parse_positive_finite_f64()?;
            self.expect_byte(b',')?;
            let _engine_gen = self.parse_nullable_nonzero_u64()?;
            self.expect_byte(b',')?;
            let _abort_ts = self.parse_positive_finite_f64()?;
            match self.peek() {
                Some(b']') => {
                    self.i += 1;
                    Ok(())
                }
                Some(b',') => {
                    self.i += 1;
                    let _v2_flag = self.parse_bool()?;
                    self.expect_byte(b']')?;
                    Ok(())
                }
                _ => Err(()),
            }
        }
        fn parse_pending_array(&mut self) -> Result<(), ()> {
            self.expect_byte(b'[')?;
            if self.peek() == Some(b']') {
                self.i += 1;
                return Ok(());
            }
            loop {
                self.parse_pending_row()?;
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b']') => {
                        self.i += 1;
                        return Ok(());
                    }
                    _ => return Err(()),
                }
            }
        }
        fn parse_root(&mut self) -> Result<(), ()> {
            self.expect_byte(b'{')?;
            let mut seen = HashSet::<String>::new();
            if self.peek() == Some(b'}') {
                self.i += 1;
                self.skip_ws();
                return if self.i == self.b.len() { Ok(()) } else { Err(()) };
            }
            loop {
                let k = self.parse_string()?;
                if !seen.insert(k.clone()) {
                    return Err(());
                }
                self.expect_byte(b':')?;
                match k.as_str() {
                    "boot_id" => match self.peek() {
                        Some(b'n') => self.expect_lit(b"null")?,
                        Some(b'"') => {
                            let _ = self.parse_string()?;
                        }
                        _ => return Err(()),
                    },
                    "fenced" | "ever_seen_v2" | "pure_legacy" => {
                        let _ = self.parse_bool()?;
                    }
                    "pending" => self.parse_pending_array()?,
                    _ => return Err(()),
                }
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b'}') => {
                        self.i += 1;
                        break;
                    }
                    _ => return Err(()),
                }
            }
            self.skip_ws();
            if self.i == self.b.len() { Ok(()) } else { Err(()) }
        }
    }
    let mut p = Parser {
        s: raw,
        b: raw.as_bytes(),
        i: 0,
    };
    p.parse_root().is_ok()
}

/// Strictly validate a persisted `causal_fence_v1:*` JSON object without `serde_json::Value`
/// (immune to duplicate-key collapse and `arbitrary_precision` spoofing; Review Surface B R9 H1).
/// Requires the exact closed 3-key schema `{"boot_id": string|null, "aborts": [[run_id, seq|null, ts], ...], "overflow_ts": f64|null}`
/// so `{}` / missing fields / `"aborts": null` / extra keys NEVER silently clear a persisted fence!
pub(crate) fn validate_strict_causal_fence_json(raw: &str) -> bool {
    // Hard size bound (Review Surface B Redesign-R1 M3): valid 64-entry + detached snapshots are
    // well under 32 KiB; reject oversized corrupted rows in O(1) before scanning.
    if raw.len() > 256 * 1024 {
        return false;
    }
    struct Parser<'a> {
        s: &'a str,
        b: &'a [u8],
        i: usize,
    }
    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
                self.i += 1;
            }
        }
        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.b.get(self.i).copied()
        }
        fn expect_byte(&mut self, ch: u8) -> Result<(), ()> {
            self.skip_ws();
            if self.b.get(self.i) == Some(&ch) {
                self.i += 1;
                Ok(())
            } else {
                Err(())
            }
        }
        fn expect_lit(&mut self, lit: &[u8]) -> Result<(), ()> {
            self.skip_ws();
            if self.b.get(self.i..self.i + lit.len()) == Some(lit) {
                self.i += lit.len();
                Ok(())
            } else {
                Err(())
            }
        }
        fn parse_hex4(&mut self) -> Result<u16, ()> {
            if self.i + 4 > self.b.len() {
                return Err(());
            }
            let mut val = 0u16;
            for j in 0..4 {
                let d = match self.b[self.i + j] {
                    b'0'..=b'9' => (self.b[self.i + j] - b'0') as u16,
                    b'a'..=b'f' => (self.b[self.i + j] - b'a' + 10) as u16,
                    b'A'..=b'F' => (self.b[self.i + j] - b'A' + 10) as u16,
                    _ => return Err(()),
                };
                val = (val << 4) | d;
            }
            self.i += 4;
            Ok(val)
        }
        fn parse_string(&mut self, max_bytes: usize) -> Result<String, ()> {
            self.expect_byte(b'"')?;
            let mut out = String::new();
            while self.i < self.b.len() {
                let c = self.b[self.i];
                if c == b'"' {
                    self.i += 1;
                    return Ok(out);
                }
                if c == b'\\' {
                    self.i += 1;
                    let esc = *self.b.get(self.i).ok_or(())?;
                    self.i += 1;
                    let ch = match esc {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{0008}',
                        b'f' => '\u{000C}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let u1 = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&u1) {
                                if self.b.get(self.i..self.i + 2) != Some(b"\\u") {
                                    return Err(());
                                }
                                self.i += 2;
                                let u2 = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&u2) {
                                    return Err(());
                                }
                                let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                char::from_u32(cp).ok_or(())?
                            } else if (0xDC00..=0xDFFF).contains(&u1) {
                                return Err(());
                            } else {
                                char::from_u32(u1 as u32).ok_or(())?
                            }
                        }
                        _ => return Err(()),
                    };
                    if out.len() + ch.len_utf8() > max_bytes {
                        return Err(());
                    }
                    out.push(ch);
                    continue;
                }
                if c < 0x20 {
                    return Err(());
                }
                // `self.s` is already validated UTF-8 and `self.i` always advances by full UTF-8
                // char widths, so decoding the next scalar is O(1) (no O(n^2) re-validation).
                let ch = self.s[self.i..].chars().next().ok_or(())?;
                let clen = ch.len_utf8();
                if out.len() + clen > max_bytes {
                    return Err(());
                }
                out.push(ch);
                self.i += clen;
            }
            Err(())
        }
        fn parse_positive_finite_f64(&mut self) -> Result<f64, ()> {
            self.skip_ws();
            let start = self.i;
            if self.b.get(self.i) == Some(&b'-') {
                self.i += 1;
            }
            match self.b.get(self.i).copied() {
                Some(b'0') => self.i += 1,
                Some(b'1'..=b'9') => {
                    self.i += 1;
                    while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                        self.i += 1;
                    }
                }
                _ => return Err(()),
            }
            if self.b.get(self.i) == Some(&b'.') {
                self.i += 1;
                if !self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                    return Err(());
                }
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
                self.i += 1;
                if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                    self.i += 1;
                }
                if !self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                    return Err(());
                }
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| ())?;
            let v: f64 = s.parse().map_err(|_| ())?;
            if v.is_finite() && v > 0.0 { Ok(v) } else { Err(()) }
        }
        fn parse_nullable_nonzero_u64(&mut self) -> Result<Option<u64>, ()> {
            match self.peek() {
                Some(b'n') => {
                    self.expect_lit(b"null")?;
                    Ok(None)
                }
                Some(b'1'..=b'9') => {
                    let start = self.i;
                    while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                        self.i += 1;
                    }
                    if matches!(self.b.get(self.i), Some(b'.' | b'e' | b'E')) {
                        return Err(());
                    }
                    let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| ())?;
                    let v: u64 = s.parse().map_err(|_| ())?;
                    if v > 0 { Ok(Some(v)) } else { Err(()) }
                }
                _ => Err(()),
            }
        }
        fn parse_abort_row(&mut self) -> Result<(), ()> {
            self.expect_byte(b'[')?;
            let rid = self.parse_string(64)?;
            if rid.is_empty() {
                return Err(());
            }
            self.expect_byte(b',')?;
            let _seq = self.parse_nullable_nonzero_u64()?;
            self.expect_byte(b',')?;
            let _ts = self.parse_positive_finite_f64()?;
            self.expect_byte(b']')
        }
        fn parse_aborts_array(&mut self) -> Result<(), ()> {
            self.expect_byte(b'[')?;
            if self.peek() == Some(b']') {
                self.i += 1;
                return Ok(());
            }
            let mut count = 0usize;
            loop {
                count += 1;
                if count > 1024 {
                    return Err(());
                }
                self.parse_abort_row()?;
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b']') => {
                        self.i += 1;
                        return Ok(());
                    }
                    _ => return Err(()),
                }
            }
        }
        fn parse_root(&mut self) -> Result<(), ()> {
            self.expect_byte(b'{')?;
            let mut seen = HashSet::<String>::new();
            if self.peek() == Some(b'}') {
                // Reject `{}` — required fields `boot_id`, `aborts`, `overflow_ts` MUST be present!
                return Err(());
            }
            loop {
                let k = self.parse_string(32)?;
                if !seen.insert(k.clone()) {
                    return Err(());
                }
                self.expect_byte(b':')?;
                match k.as_str() {
                    "boot_id" => match self.peek() {
                        Some(b'n') => self.expect_lit(b"null")?,
                        Some(b'"') => {
                            let s = self.parse_string(128)?;
                            if s.is_empty() {
                                return Err(());
                            }
                        }
                        _ => return Err(()),
                    },
                    "aborts" => self.parse_aborts_array()?,
                    "overflow_ts" => match self.peek() {
                        Some(b'n') => self.expect_lit(b"null")?,
                        _ => {
                            let _ = self.parse_positive_finite_f64()?;
                        }
                    },
                    _ => return Err(()),
                }
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b'}') => {
                        self.i += 1;
                        break;
                    }
                    _ => return Err(()),
                }
            }
            if seen.len() != 3 {
                return Err(());
            }
            self.skip_ws();
            if self.i == self.b.len() { Ok(()) } else { Err(()) }
        }
    }
    let mut p = Parser {
        s: raw,
        b: raw.as_bytes(),
        i: 0,
    };
    p.parse_root().is_ok()
}

struct RawMetaRow {
    rowid: i64,
    k_type: c_int,
    k_raw: Vec<u8>,
    k_text: Option<String>,
    v_type: c_int,
    v_raw: Vec<u8>,
    v_text: Option<String>,
}

struct RawWorkerSafetyRow {
    rowid: i64,
    k_type: c_int,
    k_text: Option<String>,
    rec: Result<SafetyRecord, StoreError>,
}

struct SqliteConn {
    api: &'static SqliteApi,
    db: *mut Sqlite3,
    encoding: DbEncoding,
    in_transaction: bool,
}

struct StmtGuard {
    api: &'static SqliteApi,
    stmt: *mut Sqlite3Stmt,
}

impl Drop for StmtGuard {
    fn drop(&mut self) {
        if !self.stmt.is_null() {
            unsafe {
                (self.api.finalize)(self.stmt);
            }
            self.stmt = ptr::null_mut();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SqliteOpenMode {
    ReadOnly,
    ExistingReadWrite,
    CreateExclusiveFresh,
    OpenOrCreateExclusive,
}

#[cfg(test)]
type PathHookMap = Mutex<HashMap<PathBuf, Box<dyn FnOnce(&Path) + Send>>>;

#[cfg(test)]
static BEFORE_EXCLUSIVE_CREATE_TEST_HOOK: OnceLock<PathHookMap> = OnceLock::new();

#[cfg(test)]
static PRE_SQLITE_OPEN_TEST_HOOK: OnceLock<PathHookMap> = OnceLock::new();

#[cfg(test)]
static AFTER_SQLITE_OPEN_BEFORE_VERIFY_TEST_HOOK: OnceLock<PathHookMap> = OnceLock::new();

#[cfg(test)]
static BEFORE_FRESH_INIT_HARDLINK_TEST_HOOK: OnceLock<PathHookMap> = OnceLock::new();

#[cfg(test)]
fn set_path_hook<F>(cell: &OnceLock<PathHookMap>, target_path: PathBuf, hook: F)
where
    F: FnOnce(&Path) + Send + 'static,
{
    let map = cell.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = match map.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.insert(target_path, Box::new(hook));
}

#[cfg(test)]
fn clear_path_hook(cell: &OnceLock<PathHookMap>, target_path: &Path) {
    if let Some(map) = cell.get() {
        let mut guard = match map.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.remove(target_path);
    }
}

#[cfg(test)]
fn maybe_run_path_hook(cell: &OnceLock<PathHookMap>, db_path: &Path) {
    if let Some(map) = cell.get() {
        let hook_opt = {
            let mut guard = match map.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.remove(db_path)
        };
        if let Some(f) = hook_opt {
            f(db_path);
        }
    }
}

#[cfg(test)]
fn set_before_exclusive_create_test_hook<F>(target_path: PathBuf, hook: F)
where
    F: FnOnce(&Path) + Send + 'static,
{
    set_path_hook(&BEFORE_EXCLUSIVE_CREATE_TEST_HOOK, target_path, hook);
}

#[cfg(test)]
fn clear_before_exclusive_create_test_hook(target_path: &Path) {
    clear_path_hook(&BEFORE_EXCLUSIVE_CREATE_TEST_HOOK, target_path);
}

#[cfg(test)]
fn maybe_run_before_exclusive_create_test_hook(db_path: &Path) {
    maybe_run_path_hook(&BEFORE_EXCLUSIVE_CREATE_TEST_HOOK, db_path);
}

#[cfg(test)]
fn set_pre_sqlite_open_test_hook<F>(target_path: PathBuf, hook: F)
where
    F: FnOnce(&Path) + Send + 'static,
{
    set_path_hook(&PRE_SQLITE_OPEN_TEST_HOOK, target_path, hook);
}

#[cfg(test)]
fn clear_pre_sqlite_open_test_hook(target_path: &Path) {
    clear_path_hook(&PRE_SQLITE_OPEN_TEST_HOOK, target_path);
}

#[cfg(test)]
fn maybe_run_pre_sqlite_open_test_hook(db_path: &Path) {
    maybe_run_path_hook(&PRE_SQLITE_OPEN_TEST_HOOK, db_path);
}

#[cfg(test)]
fn set_after_sqlite_open_before_verify_test_hook<F>(target_path: PathBuf, hook: F)
where
    F: FnOnce(&Path) + Send + 'static,
{
    set_path_hook(
        &AFTER_SQLITE_OPEN_BEFORE_VERIFY_TEST_HOOK,
        target_path,
        hook,
    );
}

#[cfg(test)]
fn clear_after_sqlite_open_before_verify_test_hook(target_path: &Path) {
    clear_path_hook(&AFTER_SQLITE_OPEN_BEFORE_VERIFY_TEST_HOOK, target_path);
}

#[cfg(test)]
fn maybe_run_after_sqlite_open_before_verify_test_hook(db_path: &Path) {
    maybe_run_path_hook(&AFTER_SQLITE_OPEN_BEFORE_VERIFY_TEST_HOOK, db_path);
}

#[cfg(test)]
fn set_before_fresh_init_hardlink_test_hook<F>(target_path: PathBuf, hook: F)
where
    F: FnOnce(&Path) + Send + 'static,
{
    set_path_hook(&BEFORE_FRESH_INIT_HARDLINK_TEST_HOOK, target_path, hook);
}

#[cfg(test)]
fn clear_before_fresh_init_hardlink_test_hook(target_path: &Path) {
    clear_path_hook(&BEFORE_FRESH_INIT_HARDLINK_TEST_HOOK, target_path);
}

#[cfg(test)]
fn maybe_run_before_fresh_init_hardlink_test_hook(db_path: &Path) {
    maybe_run_path_hook(&BEFORE_FRESH_INIT_HARDLINK_TEST_HOOK, db_path);
}

#[cfg(unix)]
struct ActiveSqliteOpenVerify {
    expected_c_path: CString,
    expected_identity: (u64, u64),
    require_read_write: bool,
    verified_match: bool,
    rejection_reason: Option<String>,
}

#[cfg(all(test, unix))]
thread_local! {
    static FAIL_NEXT_VERIFIED_RW_OPEN_EACCES_ONCE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(unix)]
thread_local! {
    static ACTIVE_SQLITE_OPEN_VERIFY: RefCell<Option<ActiveSqliteOpenVerify>> =
        const { RefCell::new(None) };
}

#[cfg(unix)]
struct SqliteOpenVerifyGuard {
    active: bool,
}

#[cfg(unix)]
impl SqliteOpenVerifyGuard {
    fn install(
        expected_c_path: CString,
        expected_identity: (u64, u64),
        require_read_write: bool,
    ) -> Result<Self, StoreError> {
        let installed = ACTIVE_SQLITE_OPEN_VERIFY.with(|cell| {
            let mut slot = cell.borrow_mut();
            if slot.is_some() {
                return false;
            }
            *slot = Some(ActiveSqliteOpenVerify {
                expected_c_path,
                expected_identity,
                require_read_write,
                verified_match: false,
                rejection_reason: None,
            });
            true
        });
        if !installed {
            return Err(StoreError::fatal(
                "nested SQLite open verification context is not allowed on the same thread",
            ));
        }
        Ok(Self { active: true })
    }

    fn finish(mut self) -> (bool, Option<String>) {
        self.active = false;
        ACTIVE_SQLITE_OPEN_VERIFY.with(|cell| match cell.borrow_mut().take() {
            Some(ctx) => (ctx.verified_match, ctx.rejection_reason),
            None => (
                false,
                Some("SQLite open verification context vanished".to_string()),
            ),
        })
    }
}

#[cfg(unix)]
impl Drop for SqliteOpenVerifyGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = ACTIVE_SQLITE_OPEN_VERIFY.try_with(|cell| {
                if let Ok(mut slot) = cell.try_borrow_mut() {
                    let _ = slot.take();
                }
            });
        }
    }
}

#[cfg(unix)]
static SQLITE_VFS_OPEN_VERIFIER_INIT: OnceLock<Result<(), String>> = OnceLock::new();

#[cfg(unix)]
unsafe fn set_unix_errno(err: c_int) {
    #[cfg(target_os = "linux")]
    {
        *libc::__errno_location() = err;
    }
    #[cfg(target_os = "macos")]
    {
        *libc::__error() = err;
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = err;
    }
}

#[cfg(unix)]
unsafe extern "C" fn verified_sqlite_unix_open(
    path: *const c_char,
    flags: c_int,
    mode: c_int,
) -> c_int {
    if path.is_null() {
        set_unix_errno(libc::EINVAL);
        return -1;
    }

    enum MatchAction {
        PassThrough,
        AlreadyRejected,
        Verify {
            expected_identity: (u64, u64),
            require_read_write: bool,
        },
    }

    let path_bytes = CStr::from_ptr(path).to_bytes();
    let action = ACTIVE_SQLITE_OPEN_VERIFY
        .try_with(|cell| {
            let Ok(slot) = cell.try_borrow() else {
                return MatchAction::PassThrough;
            };
            match slot.as_ref() {
                Some(ctx) if path_bytes == ctx.expected_c_path.as_bytes() => {
                    if ctx.rejection_reason.is_some() {
                        MatchAction::AlreadyRejected
                    } else {
                        MatchAction::Verify {
                            expected_identity: ctx.expected_identity,
                            require_read_write: ctx.require_read_write,
                        }
                    }
                }
                _ => MatchAction::PassThrough,
            }
        })
        .unwrap_or(MatchAction::PassThrough);

    let (expected_identity, require_read_write) = match action {
        MatchAction::PassThrough => {
            return libc::open(path, flags, mode as libc::c_uint);
        }
        MatchAction::AlreadyRejected => {
            set_unix_errno(libc::EACCES);
            return -1;
        }
        MatchAction::Verify {
            expected_identity,
            require_read_write,
        } => (expected_identity, require_read_write),
    };

    // Defensive check: verified main-DB opens NEVER permit O_CREAT.
    if (flags & libc::O_CREAT) != 0 {
        let _ = ACTIVE_SQLITE_OPEN_VERIFY.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                if let Some(ctx) = slot.as_mut() {
                    if ctx.rejection_reason.is_none() {
                        ctx.rejection_reason = Some(
                            "descriptor-level fd verification (SQLite VFS open) rejected unexpected O_CREAT on main database path"
                                .to_string(),
                        );
                    }
                }
            }
        });
        set_unix_errno(libc::EACCES);
        return -1;
    }

    // Enforce exact requested access mode so a failed read-write open can NEVER silently
    // succeed through SQLite's O_RDONLY fallback retry on the expected inode.
    let acc_mode = flags & libc::O_ACCMODE;
    if require_read_write && acc_mode != libc::O_RDWR {
        let _ = ACTIVE_SQLITE_OPEN_VERIFY.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                if let Some(ctx) = slot.as_mut() {
                    if ctx.rejection_reason.is_none() {
                        ctx.rejection_reason = Some(format!(
                            "descriptor-level fd verification (SQLite VFS open) rejected read-only/non-RDWR fallback access mode (flags=0x{:x}, acc_mode=0x{:x}) for read-write open",
                            flags, acc_mode
                        ));
                    }
                }
            }
        });
        set_unix_errno(libc::EACCES);
        return -1;
    }
    if !require_read_write && acc_mode != libc::O_RDONLY {
        let _ = ACTIVE_SQLITE_OPEN_VERIFY.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                if let Some(ctx) = slot.as_mut() {
                    if ctx.rejection_reason.is_none() {
                        ctx.rejection_reason = Some(format!(
                            "descriptor-level fd verification (SQLite VFS open) rejected unexpected writable access mode (flags=0x{:x}, acc_mode=0x{:x}) for read-only open",
                            flags, acc_mode
                        ));
                    }
                }
            }
        });
        set_unix_errno(libc::EACCES);
        return -1;
    }

    // Enforce O_NOFOLLOW on the exact open() syscall without conflicting with macOS
    // O_NOFOLLOW_ANY (0x2000_0000), which macOS rejects with EINVAL if OR'd with O_NOFOLLOW.
    #[cfg(target_os = "macos")]
    const MACOS_O_NOFOLLOW_ANY: c_int = 0x2000_0000;
    #[cfg(target_os = "macos")]
    let eff_flags = if (flags & MACOS_O_NOFOLLOW_ANY) == 0 {
        flags | libc::O_NOFOLLOW
    } else {
        flags
    };
    #[cfg(not(target_os = "macos"))]
    let eff_flags = flags | libc::O_NOFOLLOW;

    #[cfg(test)]
    if require_read_write
        && acc_mode == libc::O_RDWR
        && FAIL_NEXT_VERIFIED_RW_OPEN_EACCES_ONCE
            .try_with(|flag| flag.replace(false))
            .unwrap_or(false)
    {
        set_unix_errno(libc::EACCES);
        return -1;
    }

    let fd = libc::open(path, eff_flags, mode as libc::c_uint);
    if fd < 0 {
        return fd;
    }

    // Direct descriptor-level verification on the EXACT OS fd about to be handed to SQLite,
    // BEFORE SQLite receives the descriptor, reads a single byte, or executes pager recovery!
    let mut st = std::mem::MaybeUninit::<libc::stat>::zeroed();
    let fstat_rc = libc::fstat(fd, st.as_mut_ptr());
    let check_err: Option<String> = if fstat_rc != 0 {
        Some(format!(
            "descriptor-level fd verification (SQLite VFS open) failed: fstat(fd={fd}) returned rc={fstat_rc}"
        ))
    } else {
        let st = st.assume_init();
        let actual_id = (st.st_dev as u64, st.st_ino as u64);
        if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
            Some(format!(
                "descriptor-level fd verification (SQLite VFS open) rejected non-regular file (mode=0o{:o})",
                st.st_mode as u32
            ))
        } else if st.st_nlink != 1 {
            Some(format!(
                "descriptor-level fd verification (SQLite VFS open) rejected hard-linked database (nlink={})",
                st.st_nlink as u64
            ))
        } else if actual_id != expected_identity {
            Some(format!(
                "database was replaced between verification and SQLite open (descriptor-level fd verification via SQLite VFS open: expected {:?}, got {:?})",
                expected_identity, actual_id
            ))
        } else {
            None
        }
    };

    if let Some(reason) = check_err {
        let _ = libc::close(fd);
        let _ = ACTIVE_SQLITE_OPEN_VERIFY.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                if let Some(ctx) = slot.as_mut() {
                    if ctx.rejection_reason.is_none() {
                        ctx.rejection_reason = Some(reason);
                    }
                }
            }
        });
        set_unix_errno(libc::EACCES);
        return -1;
    }

    let _ = ACTIVE_SQLITE_OPEN_VERIFY.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut() {
            if let Some(ctx) = slot.as_mut() {
                ctx.verified_match = true;
            }
        }
    });
    fd
}

#[cfg(unix)]
fn ensure_sqlite_vfs_open_verifier_installed(api: &'static SqliteApi) -> Result<(), StoreError> {
    let res = SQLITE_VFS_OPEN_VERIFIER_INIT.get_or_init(|| unsafe {
        let vfs = (api.vfs_find)(ptr::null());
        if vfs.is_null() {
            return Err(
                "sqlite3_vfs_find(NULL) returned null; cannot install verified SQLite unix open syscall"
                    .to_string(),
            );
        }
        let vfs_ref = &*vfs;
        if vfs_ref.i_version < 3 {
            return Err(format!(
                "default SQLite VFS iVersion={} < 3; cannot install verified SQLite unix open syscall",
                vfs_ref.i_version
            ));
        }
        let Some(x_set_syscall) = vfs_ref.x_set_system_call else {
            return Err(
                "default SQLite VFS has null xSetSystemCall; cannot install verified SQLite unix open syscall"
                    .to_string(),
            );
        };
        let syscall_ptr: SqliteSyscallPtr = std::mem::transmute::<
            unsafe extern "C" fn(*const c_char, c_int, c_int) -> c_int,
            SqliteSyscallPtr,
        >(verified_sqlite_unix_open);
        let rc = x_set_syscall(vfs, c"open".as_ptr(), Some(syscall_ptr));
        if rc != SQLITE_OK {
            return Err(format!(
                "SQLite VFS xSetSystemCall(\"open\") failed with rc={rc}"
            ));
        }
        Ok(())
    });
    match res {
        Ok(()) => Ok(()),
        Err(msg) => Err(StoreError::fatal(msg.clone())),
    }
}

fn canonicalize_parent_preserving_leaf(
    db_path: &Path,
    context: &str,
) -> Result<PathBuf, StoreError> {
    let file_name = db_path.file_name().ok_or_else(|| {
        StoreError::fatal(format!(
            "{context}: safety store database path {} has no filename",
            db_path.display()
        ))
    })?;
    let parent = db_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let canon_parent = fs::canonicalize(parent).map_err(|e| {
        StoreError::fatal(format!(
            "{context}: failed to canonicalize parent directory {} for {}: {e}",
            parent.display(),
            db_path.display()
        ))
    })?;
    Ok(canon_parent.join(file_name))
}

fn open_existing_verify_fd(
    db_path: &Path,
    expected_db_inode: Option<(u64, u64)>,
    context: &str,
) -> Result<(File, (u64, u64)), StoreError> {
    let lmeta = fs::symlink_metadata(db_path).map_err(|e| {
        StoreError::fatal(format!(
            "{context}: failed to inspect safety store database {}: {e}",
            db_path.display()
        ))
    })?;
    if lmeta.file_type().is_symlink() {
        return Err(StoreError::fatal(format!(
            "{context}: safety store database {} MUST NOT be a symlink",
            db_path.display()
        )));
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let fd = opts.open(db_path).map_err(|e| {
        StoreError::fatal(format!(
            "{context}: failed to open verification fd for {} with O_NOFOLLOW: {e}",
            db_path.display()
        ))
    })?;
    let meta = fd.metadata().map_err(|e| {
        StoreError::fatal(format!(
            "{context}: failed to fstat verification fd for {}: {e}",
            db_path.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(StoreError::fatal(format!(
            "{context}: safety store database {} is not a regular file",
            db_path.display()
        )));
    }
    #[cfg(unix)]
    {
        if meta.nlink() != 1 {
            return Err(StoreError::fatal(format!(
                "{context}: safety store database {} MUST NOT be hard-linked (nlink={})",
                db_path.display(),
                meta.nlink()
            )));
        }
    }
    let id = (meta.dev(), meta.ino());
    if (lmeta.dev(), lmeta.ino()) != id {
        return Err(StoreError::fatal(format!(
            "{context}: database {} changed between lstat and O_NOFOLLOW open",
            db_path.display()
        )));
    }
    if let Some(exp_id) = expected_db_inode {
        if id != exp_id {
            return Err(StoreError::fatal(format!(
                "{context}: database {} file identity changed before open (expected {:?}, got {:?})",
                db_path.display(),
                exp_id,
                id
            )));
        }
    }
    Ok((fd, id))
}

fn create_exclusive_db_file(
    db_path: &Path,
    context: &str,
) -> Result<(File, (u64, u64)), StoreError> {
    #[cfg(test)]
    maybe_run_before_exclusive_create_test_hook(db_path);

    #[cfg(unix)]
    let fd = {
        use std::os::unix::io::FromRawFd;
        let c_path = CString::new(db_path.to_string_lossy().as_bytes()).map_err(|_| {
            StoreError::fatal(format!(
                "{context}: invalid NUL byte in safety store database path {}",
                db_path.display()
            ))
        })?;
        let raw_fd = unsafe {
            libc::open(
                c_path.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if raw_fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(StoreError::fatal(format!(
                "{context}: exclusive fresh database creation failed for {} (O_CREAT|O_EXCL|O_NOFOLLOW): {err}",
                db_path.display()
            )));
        }
        unsafe { File::from_raw_fd(raw_fd) }
    };
    #[cfg(not(unix))]
    let fd = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(db_path)
        .map_err(|e| {
            StoreError::fatal(format!(
                "{context}: exclusive fresh database creation failed for {}: {e}",
                db_path.display()
            ))
        })?;

    let meta = fd.metadata().map_err(|e| {
        StoreError::fatal(format!(
            "{context}: failed to fstat freshly created database {}: {e}",
            db_path.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(StoreError::fatal(format!(
            "{context}: freshly created database {} is not a regular file",
            db_path.display()
        )));
    }
    #[cfg(unix)]
    {
        if meta.nlink() != 1 {
            return Err(StoreError::fatal(format!(
                "{context}: freshly created database {} MUST NOT be hard-linked (nlink={})",
                db_path.display(),
                meta.nlink()
            )));
        }
        fd.set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|e| {
                StoreError::fatal(format!(
                    "{context}: failed to chmod 0600 on freshly created database {}: {e}",
                    db_path.display()
                ))
            })?;
    }
    let id = (meta.dev(), meta.ino());
    let parent_dir = db_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fsync_path(parent_dir)?;
    Ok((fd, id))
}

/// Unified verified SQLite opener used by runtime open/init, runtime reconnect, init replay,
/// and offline repair.
/// - NEVER passes `SQLITE_OPEN_CREATE` to `sqlite3_open_v2`: fresh databases are created
///   exclusively via `O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW` first (failing closed on `EEXIST`).
/// - Keeps an open `verify_fd` pinned to `pre_identity = (st_dev, st_ino)` across `sqlite3_open_v2`
///   and verifies directly inside SQLite's Unix VFS `"open"` syscall (`xSetSystemCall`) via
///   `fstat(fd)` on the EXACT OS file descriptor about to be returned to SQLite — BEFORE SQLite
///   ever receives `fd`, reads a byte, or executes hot rollback journal / WAL pager recovery!
fn open_verified_sqlite_connection(
    db_path: &Path,
    mode: SqliteOpenMode,
    expected_db_inode: Option<(u64, u64)>,
    context: &str,
) -> Result<(SqliteConn, (u64, u64)), StoreError> {
    let readonly = matches!(mode, SqliteOpenMode::ReadOnly);
    let api = get_sqlite_api()?;
    #[cfg(unix)]
    ensure_sqlite_vfs_open_verifier_installed(api)?;

    let canonical_db_path = canonicalize_parent_preserving_leaf(db_path, context)?;

    // Step A: ALWAYS establish an open `verify_fd` + `pre_identity = (st_dev, st_ino)` for BOTH
    // existing and freshly created DBs before invoking `sqlite3_open_v2`, and HOLD `verify_fd`
    // open across `sqlite3_open_v2` so the kernel cannot recycle `pre_identity`.
    let (verify_fd, pre_identity): (File, (u64, u64)) = match mode {
        SqliteOpenMode::CreateExclusiveFresh => {
            if expected_db_inode.is_some() {
                return Err(StoreError::fatal(format!(
                    "{context}: internal error: CreateExclusiveFresh called with expected_db_inode for {}",
                    canonical_db_path.display()
                )));
            }
            create_exclusive_db_file(&canonical_db_path, context)?
        }
        SqliteOpenMode::ReadOnly | SqliteOpenMode::ExistingReadWrite => {
            open_existing_verify_fd(&canonical_db_path, expected_db_inode, context)?
        }
        SqliteOpenMode::OpenOrCreateExclusive => {
            if expected_db_inode.is_some() {
                open_existing_verify_fd(&canonical_db_path, expected_db_inode, context)?
            } else {
                match fs::symlink_metadata(&canonical_db_path) {
                    Ok(_) => open_existing_verify_fd(&canonical_db_path, None, context)?,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        create_exclusive_db_file(&canonical_db_path, context)?
                    }
                    Err(e) => {
                        return Err(StoreError::fatal(format!(
                            "{context}: failed to inspect safety store database {}: {e}",
                            canonical_db_path.display()
                        )));
                    }
                }
            }
        }
    };

    let expected_c_path =
        CString::new(canonical_db_path.to_string_lossy().as_bytes()).map_err(|_| {
            StoreError::fatal(format!(
                "{context}: invalid NUL byte in sqlite db path {}",
                canonical_db_path.display()
            ))
        })?;

    #[cfg(test)]
    maybe_run_pre_sqlite_open_test_hook(&canonical_db_path);

    let base_flags = if readonly {
        SQLITE_OPEN_READONLY
    } else {
        SQLITE_OPEN_READWRITE
    };
    #[cfg(unix)]
    let effective_flags = base_flags | SQLITE_OPEN_NOFOLLOW;
    #[cfg(not(unix))]
    let effective_flags = base_flags;

    // Step B: Install thread-local VFS `"open"` verifier bound strictly to `(expected_c_path, pre_identity, !readonly)`,
    // then call `sqlite3_open_v2` WITHOUT `SQLITE_OPEN_CREATE`.
    #[cfg(unix)]
    let verify_guard =
        SqliteOpenVerifyGuard::install(expected_c_path.clone(), pre_identity, !readonly)?;

    let mut db: *mut Sqlite3 = ptr::null_mut();
    let rc = unsafe {
        (api.open_v2)(
            expected_c_path.as_ptr(),
            &mut db,
            effective_flags,
            ptr::null(),
        )
    };

    #[cfg(test)]
    maybe_run_after_sqlite_open_before_verify_test_hook(&canonical_db_path);

    // Step C: Inspect VFS `"open"` verifier outcome IMMEDIATELY after `sqlite3_open_v2` returns,
    // BEFORE any `busy_timeout`, PRAGMA, `SELECT`, `fchmod`, or transaction!
    #[cfg(unix)]
    let (verified_match, rejection_reason) = verify_guard.finish();

    #[cfg(unix)]
    if let Some(reason) = rejection_reason {
        if !db.is_null() {
            unsafe {
                (api.close_v2)(db);
            }
        }
        return Err(StoreError::fatal(format!(
            "{context}: {}: {reason}",
            canonical_db_path.display()
        )));
    }

    if rc != SQLITE_OK || db.is_null() {
        let msg = if !db.is_null() {
            let err = unsafe {
                CStr::from_ptr((api.errmsg)(db))
                    .to_string_lossy()
                    .into_owned()
            };
            unsafe {
                (api.close_v2)(db);
            }
            err
        } else {
            format!("rc={rc}")
        };
        return Err(StoreError::fatal(format!(
            "{context}: failed to open SQLite DB {}: {msg}",
            canonical_db_path.display()
        )));
    }

    #[cfg(unix)]
    if !verified_match {
        unsafe {
            (api.close_v2)(db);
        }
        return Err(StoreError::fatal(format!(
            "{context}: database {} was replaced between verification and SQLite open (descriptor-level fd verification via SQLite VFS open did not observe verified inode {:?})",
            canonical_db_path.display(),
            pre_identity
        )));
    }

    let mut conn = SqliteConn {
        api,
        db,
        encoding: DbEncoding::Utf8,
        in_transaction: false,
    };
    let bt_rc = unsafe { (api.busy_timeout)(conn.db, 5000) };
    if bt_rc != SQLITE_OK {
        return Err(StoreError::fatal(format!(
            "{context}: failed to set SQLite busy_timeout=5000: {}",
            conn.last_err()
        )));
    }

    // Verified at the exact OS descriptor handed to SQLite! Only NOW apply mutating PRAGMAs and
    // fchmod directly on `verify_fd` (bound to `pre_identity`).
    if !readonly {
        let jm = conn.query_single_text("PRAGMA journal_mode=DELETE")?;
        if !jm
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("delete"))
        {
            return Err(StoreError::fatal(format!(
                "failed to enforce SQLite journal_mode=DELETE (got {jm:?})"
            )));
        }
        conn.exec("PRAGMA synchronous=EXTRA")?;
        let sync_val = conn.query_single_i64("PRAGMA synchronous")?;
        if sync_val != Some(3) {
            return Err(StoreError::fatal(format!(
                "failed to enforce SQLite synchronous=EXTRA (got {sync_val:?})"
            )));
        }
    }
    let enc_str = conn.query_single_text("PRAGMA encoding")?;
    conn.encoding = match enc_str.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("utf-8") => DbEncoding::Utf8,
        Some("utf-16le") => DbEncoding::Utf16Le,
        Some("utf-16be") => DbEncoding::Utf16Be,
        _ => {
            return Err(StoreError::fatal(format!(
                "unsupported SQLite PRAGMA encoding {enc_str:?}"
            )));
        }
    };
    #[cfg(unix)]
    if !readonly {
        verify_fd
            .set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|e| {
                StoreError::fatal(format!(
                    "failed to chmod 0600 on {}: {e}",
                    canonical_db_path.display()
                ))
            })?;
    }
    drop(verify_fd);
    Ok((conn, pre_identity))
}

impl SqliteConn {
    fn open(db_path: &Path) -> Result<Self, StoreError> {
        open_verified_sqlite_connection(
            db_path,
            SqliteOpenMode::OpenOrCreateExclusive,
            None,
            "sqlite open",
        )
        .map(|(conn, _)| conn)
    }

    fn open_existing_rw(db_path: &Path) -> Result<Self, StoreError> {
        open_verified_sqlite_connection(
            db_path,
            SqliteOpenMode::ExistingReadWrite,
            None,
            "sqlite open",
        )
        .map(|(conn, _)| conn)
    }

    fn open_readonly(db_path: &Path) -> Result<Self, StoreError> {
        open_verified_sqlite_connection(
            db_path,
            SqliteOpenMode::ReadOnly,
            None,
            "sqlite readonly open",
        )
        .map(|(conn, _)| conn)
    }

    fn last_err(&self) -> String {
        unsafe {
            let p = (self.api.errmsg)(self.db);
            if p.is_null() {
                "unknown sqlite error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    fn exec(&self, sql: &str) -> Result<(), StoreError> {
        let sql_c = CString::new(sql)
            .map_err(|_| StoreError::runtime("NUL byte in SQL statement"))?;
        let mut errmsg: *mut c_char = ptr::null_mut();
        let rc = unsafe { (self.api.exec)(self.db, sql_c.as_ptr(), ptr::null(), ptr::null_mut(), &mut errmsg) };
        if rc != SQLITE_OK {
            let msg = if !errmsg.is_null() {
                let s = unsafe { CStr::from_ptr(errmsg).to_string_lossy().into_owned() };
                unsafe { (self.api.free)(errmsg as *mut c_void) };
                s
            } else {
                self.last_err()
            };
            return Err(StoreError::runtime(format!("sqlite exec failed (rc={rc}): {msg}")));
        }
        Ok(())
    }

    fn prepare(&self, sql: &str) -> Result<StmtGuard, StoreError> {
        let mut stmt: *mut Sqlite3Stmt = ptr::null_mut();
        let bytes = sql.as_bytes();
        let rc = unsafe {
            (self.api.prepare_v2)(
                self.db,
                bytes.as_ptr() as *const c_char,
                bytes.len() as c_int,
                &mut stmt,
                ptr::null_mut(),
            )
        };
        if rc != SQLITE_OK || stmt.is_null() {
            return Err(StoreError::runtime(format!(
                "sqlite prepare failed (rc={rc}): {}",
                self.last_err()
            )));
        }
        Ok(StmtGuard {
            api: self.api,
            stmt,
        })
    }

    fn bind_text(&self, stmt: &StmtGuard, idx: c_int, val: &str) -> Result<(), StoreError> {
        let b = val.as_bytes();
        let ptr = if b.is_empty() {
            c"".as_ptr()
        } else {
            b.as_ptr() as *const c_char
        };
        let rc = unsafe {
            (self.api.bind_text)(stmt.stmt, idx, ptr, b.len() as c_int, SQLITE_TRANSIENT)
        };
        if rc != SQLITE_OK {
            return Err(StoreError::runtime(format!(
                "sqlite bind_text failed (rc={rc}): {}",
                self.last_err()
            )));
        }
        Ok(())
    }

    fn bind_i64(&self, stmt: &StmtGuard, idx: c_int, val: i64) -> Result<(), StoreError> {
        let rc = unsafe { (self.api.bind_int64)(stmt.stmt, idx, val) };
        if rc != SQLITE_OK {
            return Err(StoreError::runtime(format!(
                "sqlite bind_int64 failed (rc={rc}): {}",
                self.last_err()
            )));
        }
        Ok(())
    }

    fn col_text(&self, stmt: &StmtGuard, col: c_int) -> String {
        unsafe {
            let p = (self.api.column_text)(stmt.stmt, col);
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            }
        }
    }

    fn col_raw_bytes(&self, stmt: &StmtGuard, col: c_int, field: &str) -> Result<(c_int, Vec<u8>), StoreError> {
        unsafe {
            let col_type = (self.api.column_type)(stmt.stmt, col);
            let p = (self.api.column_blob)(stmt.stmt, col) as *const u8;
            let n = (self.api.column_bytes)(stmt.stmt, col);
            if p.is_null() || n == 0 {
                return Ok((col_type, Vec::new()));
            }
            if n < 0 {
                return Err(StoreError::fatal(format!(
                    "negative sqlite column_bytes ({n}) reading {field}"
                )));
            }
            Ok((col_type, std::slice::from_raw_parts(p, n as usize).to_vec()))
        }
    }

    /// Strictly decode raw SQLite TEXT column bytes according to the database's active
    /// `PRAGMA encoding` (`UTF-8`, `UTF-16le`, or `UTF-16be`), preserving embedded NUL characters
    /// and rejecting odd-length UTF-16 or unpaired surrogates without silent `U+FFFD` replacement
    /// (Review Code R36 M2).
    fn decode_db_text_strict(&self, raw: &[u8], field: &str) -> Result<String, StoreError> {
        match self.encoding {
            DbEncoding::Utf8 => String::from_utf8(raw.to_vec()).map_err(|e| {
                StoreError::fatal(format!("invalid UTF-8 in sqlite column {field}: {e}"))
            }),
            DbEncoding::Utf16Le | DbEncoding::Utf16Be => {
                if raw.len() % 2 != 0 {
                    return Err(StoreError::fatal(format!(
                        "odd byte length ({}) in UTF-16 sqlite column {field}",
                        raw.len()
                    )));
                }
                let units: Vec<u16> = raw
                    .chunks_exact(2)
                    .map(|c| match self.encoding {
                        DbEncoding::Utf16Le => u16::from_le_bytes([c[0], c[1]]),
                        DbEncoding::Utf16Be => u16::from_be_bytes([c[0], c[1]]),
                        DbEncoding::Utf8 => unreachable!(),
                    })
                    .collect();
                let mut out = String::with_capacity(units.len());
                for ch in char::decode_utf16(units) {
                    let c = ch.map_err(|e| {
                        StoreError::fatal(format!(
                            "invalid UTF-16 surrogate in sqlite column {field}: {e}"
                        ))
                    })?;
                    out.push(c);
                }
                Ok(out)
            }
        }
    }

    /// Strict full-length text reader using `sqlite3_column_type` + `sqlite3_column_blob` +
    /// `sqlite3_column_bytes` that handles UTF-8 / UTF-16le / UTF-16be DBs and rejects BLOB
    /// storage, embedded NUL code points, and invalid UTF-8/UTF-16 (Review R34 M2 + R35 M1 + R36 M2).
    fn col_text_strict(&self, stmt: &StmtGuard, col: c_int, field: &str) -> Result<String, StoreError> {
        let (col_type, raw) = self.col_raw_bytes(stmt, col, field)?;
        if col_type != SQLITE_TEXT {
            return Err(StoreError::fatal(format!(
                "non-TEXT sqlite storage type ({col_type}) reading {field}"
            )));
        }
        let s = self.decode_db_text_strict(&raw, field)?;
        if s.as_bytes().contains(&0) {
            return Err(StoreError::fatal(format!(
                "embedded NUL byte in sqlite column {field}"
            )));
        }
        Ok(s)
    }

    fn col_i64(&self, stmt: &StmtGuard, col: c_int) -> i64 {
        unsafe { (self.api.column_int64)(stmt.stmt, col) }
    }

    fn query_single_text(&self, sql: &str) -> Result<Option<String>, StoreError> {
        let stmt = self.prepare(sql)?;
        let rc = unsafe { (self.api.step)(stmt.stmt) };
        if rc == SQLITE_ROW {
            if unsafe { (self.api.column_count)(stmt.stmt) } < 1 {
                return Ok(None);
            }
            Ok(Some(self.col_text(&stmt, 0)))
        } else if rc == SQLITE_DONE {
            Ok(None)
        } else {
            Err(StoreError::runtime(format!(
                "sqlite step failed (rc={rc}): {}",
                self.last_err()
            )))
        }
    }

    fn query_single_i64(&self, sql: &str) -> Result<Option<i64>, StoreError> {
        let stmt = self.prepare(sql)?;
        let rc = unsafe { (self.api.step)(stmt.stmt) };
        if rc == SQLITE_ROW {
            if unsafe { (self.api.column_count)(stmt.stmt) } < 1 {
                return Ok(None);
            }
            Ok(Some(self.col_i64(&stmt, 0)))
        } else if rc == SQLITE_DONE {
            Ok(None)
        } else {
            Err(StoreError::runtime(format!(
                "sqlite step failed (rc={rc}): {}",
                self.last_err()
            )))
        }
    }

    fn begin_deferred(&mut self) -> Result<(), StoreError> {
        self.exec("BEGIN DEFERRED")?;
        self.in_transaction = true;
        Ok(())
    }

    fn begin_immediate(&mut self) -> Result<(), StoreError> {
        self.exec("BEGIN IMMEDIATE")?;
        self.in_transaction = true;
        Ok(())
    }

    fn begin_exclusive(&mut self) -> Result<(), StoreError> {
        self.exec("BEGIN EXCLUSIVE")?;
        self.in_transaction = true;
        Ok(())
    }

    fn set_busy_timeout_ms(&mut self, ms: i32) -> Result<(), StoreError> {
        let clamped = ms.clamp(0, 60_000) as c_int;
        let rc = unsafe { (self.api.busy_timeout)(self.db, clamped) };
        if rc != SQLITE_OK {
            return Err(StoreError::runtime(format!(
                "sqlite busy_timeout({clamped}) failed (rc={rc}): {}",
                self.last_err()
            )));
        }
        Ok(())
    }

    fn commit(&mut self) -> Result<(), StoreError> {
        self.exec("COMMIT")?;
        self.in_transaction = false;
        Ok(())
    }

    fn rollback(&mut self) -> Result<(), StoreError> {
        let res = self.exec("ROLLBACK");
        if res.is_ok() {
            self.in_transaction = false;
        }
        res
    }

    fn read_meta_rows_raw(&self) -> Result<Vec<RawMetaRow>, StoreError> {
        let stmt = self.prepare("SELECT rowid, k, v FROM meta")?;
        let mut out = Vec::new();
        loop {
            let rc = unsafe { (self.api.step)(stmt.stmt) };
            match rc {
                SQLITE_ROW => {
                    let rowid = self.col_i64(&stmt, 0);
                    let (k_type, k_raw) = self.col_raw_bytes(&stmt, 1, "meta.k")?;
                    let k_text = if k_type == SQLITE_TEXT {
                        self.decode_db_text_strict(&k_raw, "meta.k").ok()
                    } else {
                        None
                    };
                    let (v_type, v_raw) = self.col_raw_bytes(&stmt, 2, "meta.v")?;
                    let v_text = if v_type == SQLITE_TEXT {
                        self.decode_db_text_strict(&v_raw, "meta.v").ok()
                    } else {
                        None
                    };
                    out.push(RawMetaRow {
                        rowid,
                        k_type,
                        k_raw,
                        k_text,
                        v_type,
                        v_raw,
                        v_text,
                    });
                }
                SQLITE_DONE => break,
                _ => {
                    return Err(StoreError::runtime(format!(
                        "sqlite read_meta_rows_raw failed (rc={rc}): {}",
                        self.last_err()
                    )));
                }
            }
        }
        Ok(out)
    }

    fn delete_meta_by_rowid(&self, rowid: i64) -> Result<(), StoreError> {
        let stmt = self.prepare("DELETE FROM meta WHERE rowid = ?1")?;
        self.bind_i64(&stmt, 1, rowid)?;
        let rc = unsafe { (self.api.step)(stmt.stmt) };
        if rc != SQLITE_DONE {
            return Err(StoreError::runtime(format!(
                "sqlite delete_meta_by_rowid({rowid}) failed (rc={rc}): {}",
                self.last_err()
            )));
        }
        Ok(())
    }

    fn delete_worker_safety_by_rowid(&self, rowid: i64) -> Result<(), StoreError> {
        let stmt = self.prepare("DELETE FROM worker_safety WHERE rowid = ?1")?;
        self.bind_i64(&stmt, 1, rowid)?;
        let rc = unsafe { (self.api.step)(stmt.stmt) };
        if rc != SQLITE_DONE {
            return Err(StoreError::runtime(format!(
                "sqlite delete_worker_safety_by_rowid({rowid}) failed (rc={rc}): {}",
                self.last_err()
            )));
        }
        Ok(())
    }

    #[cfg(test)]
    fn read_meta(&self) -> Result<HashMap<String, String>, StoreError> {
        let raw_rows = self.read_meta_rows_raw()?;
        let mut out = HashMap::new();
        for row in raw_rows {
            let is_stageb = row
                .k_text
                .as_deref()
                .is_some_and(|s| s.starts_with(STAGEB_RESTORE_PREFIX))
                || is_ascii_prefix_in_any_encoding(&row.k_raw, STAGEB_RESTORE_PREFIX);
            if is_stageb {
                if row.k_type != SQLITE_TEXT {
                    return Err(StoreError::fatal(
                        "corrupt stageb_restore_v1 key (non-TEXT storage type)",
                    ));
                }
                let k = row.k_text.ok_or_else(|| {
                    StoreError::fatal("corrupt encoding in stageb_restore_v1 key")
                })?;
                if k.as_bytes().contains(&0) {
                    return Err(StoreError::fatal(
                        "corrupt stageb_restore_v1 key (embedded NUL)",
                    ));
                }
                if row.v_type != SQLITE_TEXT {
                    return Err(StoreError::fatal(
                        "corrupt stageb_restore_v1 value (non-TEXT storage type)",
                    ));
                }
                let v = row.v_text.ok_or_else(|| {
                    StoreError::fatal("corrupt encoding in stageb_restore_v1 value")
                })?;
                if v.as_bytes().contains(&0) {
                    return Err(StoreError::fatal(
                        "corrupt stageb_restore_v1 value (embedded NUL)",
                    ));
                }
                out.insert(k, v);
            } else if let Some(k) = row.k_text {
                let v = row
                    .v_text
                    .unwrap_or_else(|| String::from_utf8_lossy(&row.v_raw).into_owned());
                out.insert(k, v);
            }
        }
        Ok(out)
    }

    fn get_meta(&self, k: &str) -> Result<Option<String>, StoreError> {
        let stmt = self.prepare("SELECT v FROM meta WHERE k = ?1")?;
        self.bind_text(&stmt, 1, k)?;
        let rc = unsafe { (self.api.step)(stmt.stmt) };
        match rc {
            SQLITE_ROW => Ok(Some(self.col_text_strict(&stmt, 0, "meta.v")?)),
            SQLITE_DONE => Ok(None),
            _ => Err(StoreError::runtime(format!(
                "sqlite get_meta failed (rc={rc}): {}",
                self.last_err()
            ))),
        }
    }

    /// Scans `meta.k` by decoded DB-encoding TEXT AND raw multi-encoding BLOB prefix so neither
    /// UTF-16 DBs nor BLOB-typed / malformed `stageb_restore_v1:` rows can slip past
    /// (Review Code R35 M1 + R36 M2).
    fn has_any_stageb_restore(&self) -> Result<bool, StoreError> {
        let stmt = self.prepare("SELECT k FROM meta")?;
        loop {
            let rc = unsafe { (self.api.step)(stmt.stmt) };
            match rc {
                SQLITE_ROW => {
                    let (k_type, k_bytes) = self.col_raw_bytes(&stmt, 0, "meta.k")?;
                    if k_type == SQLITE_TEXT {
                        match self.decode_db_text_strict(&k_bytes, "meta.k") {
                            Ok(k) => {
                                if k.starts_with(STAGEB_RESTORE_PREFIX) {
                                    return Ok(true);
                                }
                            }
                            Err(_) => {
                                if is_ascii_prefix_in_any_encoding(&k_bytes, STAGEB_RESTORE_PREFIX) {
                                    return Ok(true);
                                }
                            }
                        }
                    } else if is_ascii_prefix_in_any_encoding(&k_bytes, STAGEB_RESTORE_PREFIX) {
                        return Ok(true);
                    }
                }
                SQLITE_DONE => return Ok(false),
                _ => {
                    return Err(StoreError::runtime(format!(
                        "sqlite has_any_stageb_restore failed (rc={rc}): {}",
                        self.last_err()
                    )));
                }
            }
        }
    }

    /// Returns true if any `stageb_restore_v1:<wid|url>` marker on disk belongs to `target_canon`
    /// (same physical endpoint under ANY worker ID or URL spelling), OR is non-TEXT / invalid
    /// UTF-8 / UTF-16 / NUL-bearing / empty-ID / un-canonicalizable URL (strict fail-closed;
    /// Review R34 H1 + R35 M1 + R36 M2). Only cleanly parsed markers provably belonging to another
    /// endpoint are skipped.
    fn has_stageb_restore_for_endpoint(&self, target_canon: &str) -> Result<bool, StoreError> {
        let stmt = self.prepare("SELECT k FROM meta")?;
        loop {
            let rc = unsafe { (self.api.step)(stmt.stmt) };
            match rc {
                SQLITE_ROW => {
                    let (k_type, k_bytes) = self.col_raw_bytes(&stmt, 0, "meta.k")?;
                    if k_type != SQLITE_TEXT {
                        if is_ascii_prefix_in_any_encoding(&k_bytes, STAGEB_RESTORE_PREFIX) {
                            return Ok(true);
                        }
                        continue;
                    }
                    let Ok(k) = self.decode_db_text_strict(&k_bytes, "meta.k") else {
                        if is_ascii_prefix_in_any_encoding(&k_bytes, STAGEB_RESTORE_PREFIX) {
                            return Ok(true);
                        }
                        continue;
                    };
                    let Some(rest) = k.strip_prefix(STAGEB_RESTORE_PREFIX) else {
                        continue;
                    };
                    if k.as_bytes().contains(&0) {
                        return Ok(true);
                    }
                    let Some((wid, p_url)) = rest.rsplit_once('|') else {
                        return Ok(true);
                    };
                    if validate_persisted_worker_id(wid).is_err() {
                        return Ok(true);
                    }
                    let Ok(p_canon) = crate::auth::canonical_endpoint_key(p_url) else {
                        return Ok(true);
                    };
                    if p_canon == target_canon {
                        return Ok(true);
                    }
                }
                SQLITE_DONE => return Ok(false),
                _ => {
                    return Err(StoreError::runtime(format!(
                        "sqlite has_stageb_restore_for_endpoint failed (rc={rc}): {}",
                        self.last_err()
                    )));
                }
            }
        }
    }

    fn set_meta(&self, k: &str, v: &str) -> Result<(), StoreError> {
        if k.as_bytes().contains(&0) {
            return Err(StoreError::runtime("refusing to write meta key with embedded NUL"));
        }
        let stmt = self.prepare("INSERT OR REPLACE INTO meta(k, v) VALUES (?1, ?2)")?;
        self.bind_text(&stmt, 1, k)?;
        self.bind_text(&stmt, 2, v)?;
        let rc = unsafe { (self.api.step)(stmt.stmt) };
        if rc != SQLITE_DONE {
            return Err(StoreError::runtime(format!(
                "sqlite set_meta({k}) failed (rc={rc}): {}",
                self.last_err()
            )));
        }
        Ok(())
    }

    fn insert_meta_no_replace(&self, k: &str, v: &str) -> Result<(), StoreError> {
        if k.as_bytes().contains(&0) {
            return Err(StoreError::runtime("refusing to write meta key with embedded NUL"));
        }
        let stmt = self.prepare("INSERT INTO meta(k, v) VALUES (?1, ?2)")?;
        self.bind_text(&stmt, 1, k)?;
        self.bind_text(&stmt, 2, v)?;
        let rc = unsafe { (self.api.step)(stmt.stmt) };
        if rc != SQLITE_DONE {
            return Err(StoreError::runtime(format!(
                "sqlite insert_meta_no_replace({k}) failed (rc={rc}): {}",
                self.last_err()
            )));
        }
        Ok(())
    }

    fn insert_or_ignore_meta(&self, k: &str, v: &str) -> Result<(), StoreError> {
        if k.as_bytes().contains(&0) {
            return Err(StoreError::runtime("refusing to write meta key with embedded NUL"));
        }
        let stmt = self.prepare("INSERT OR IGNORE INTO meta(k, v) VALUES (?1, ?2)")?;
        self.bind_text(&stmt, 1, k)?;
        self.bind_text(&stmt, 2, v)?;
        let rc = unsafe { (self.api.step)(stmt.stmt) };
        if rc != SQLITE_DONE {
            return Err(StoreError::runtime(format!(
                "sqlite insert_or_ignore_meta({k}) failed (rc={rc}): {}",
                self.last_err()
            )));
        }
        Ok(())
    }

    fn delete_meta(&self, k: &str) -> Result<(), StoreError> {
        let stmt = self.prepare("DELETE FROM meta WHERE k = ?1")?;
        self.bind_text(&stmt, 1, k)?;
        let rc = unsafe { (self.api.step)(stmt.stmt) };
        if rc != SQLITE_DONE {
            return Err(StoreError::runtime(format!(
                "sqlite delete_meta({k}) failed (rc={rc}): {}",
                self.last_err()
            )));
        }
        Ok(())
    }

    fn upsert_row(&self, key: &str, rec: &SafetyRecord) -> Result<(), StoreError> {
        if key.as_bytes().contains(&0) {
            return Err(StoreError::runtime("refusing to write worker_safety key with embedded NUL"));
        }
        let tiers = normalize_tiers(&rec.last_confirmed_rdp_tiers);
        let tiers_json = serde_json::to_string(&tiers)
            .map_err(|e| StoreError::runtime(format!("serialize tiers failed: {e}")))?;
        let stmt = self.prepare(
            "INSERT INTO worker_safety (
                worker_key, maint, zero_capacity_latched, uncertain_safety,
                uncertain_tier_safety, has_seen_authoritative_rdp_allow, last_confirmed_rdp_tiers
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            ON CONFLICT(worker_key) DO UPDATE SET
                maint = excluded.maint,
                zero_capacity_latched = excluded.zero_capacity_latched,
                uncertain_safety = excluded.uncertain_safety,
                uncertain_tier_safety = excluded.uncertain_tier_safety,
                has_seen_authoritative_rdp_allow = excluded.has_seen_authoritative_rdp_allow,
                last_confirmed_rdp_tiers = excluded.last_confirmed_rdp_tiers",
        )?;
        self.bind_text(&stmt, 1, key)?;
        self.bind_i64(&stmt, 2, i64::from(rec.maint))?;
        self.bind_i64(&stmt, 3, i64::from(rec.zero_capacity_latched))?;
        self.bind_i64(&stmt, 4, i64::from(rec.uncertain_safety))?;
        self.bind_i64(&stmt, 5, i64::from(rec.uncertain_tier_safety))?;
        self.bind_i64(&stmt, 6, i64::from(rec.has_seen_authoritative_rdp_allow))?;
        self.bind_text(&stmt, 7, &tiers_json)?;
        let rc = unsafe { (self.api.step)(stmt.stmt) };
        if rc != SQLITE_DONE {
            return Err(StoreError::runtime(format!(
                "sqlite upsert_row failed (rc={rc}): {}",
                self.last_err()
            )));
        }
        Ok(())
    }

    fn read_all_rows_raw(&self) -> Result<Vec<RawWorkerSafetyRow>, StoreError> {
        let stmt = self.prepare(
            "SELECT rowid, worker_key, maint, zero_capacity_latched, uncertain_safety,
                    uncertain_tier_safety, has_seen_authoritative_rdp_allow, last_confirmed_rdp_tiers
             FROM worker_safety",
        )?;
        let mut out = Vec::new();
        loop {
            let rc = unsafe { (self.api.step)(stmt.stmt) };
            match rc {
                SQLITE_ROW => {
                    let rowid = self.col_i64(&stmt, 0);
                    let (k_type, k_raw) = self.col_raw_bytes(&stmt, 1, "worker_safety.worker_key")?;
                    let k_text = if k_type == SQLITE_TEXT {
                        self.decode_db_text_strict(&k_raw, "worker_safety.worker_key").ok()
                    } else {
                        None
                    };
                    let key_label = k_text
                        .clone()
                        .unwrap_or_else(|| format!("<raw rowid={rowid}>"));
                    let rec = self
                        .col_text_strict(&stmt, 7, "worker_safety.last_confirmed_rdp_tiers")
                        .and_then(|tiers_raw| {
                            let tiers_val: Value =
                                serde_json::from_str(&tiers_raw).map_err(|e| {
                                    StoreError::fatal(format!(
                                        "corrupt last_confirmed_rdp_tiers JSON for {key_label:?}: {e}"
                                    ))
                                })?;
                            let tiers = parse_tiers_value(&tiers_val, &key_label)?;
                            Ok(SafetyRecord {
                                maint: self.col_i64(&stmt, 2) != 0,
                                zero_capacity_latched: self.col_i64(&stmt, 3) != 0,
                                uncertain_safety: self.col_i64(&stmt, 4) != 0,
                                uncertain_tier_safety: self.col_i64(&stmt, 5) != 0,
                                has_seen_authoritative_rdp_allow: self.col_i64(&stmt, 6) != 0,
                                last_confirmed_rdp_tiers: tiers,
                            })
                        });
                    out.push(RawWorkerSafetyRow {
                        rowid,
                        k_type,
                        k_text,
                        rec,
                    });
                }
                SQLITE_DONE => break,
                _ => {
                    return Err(StoreError::runtime(format!(
                        "sqlite read_all_rows_raw failed (rc={rc}): {}",
                        self.last_err()
                    )));
                }
            }
        }
        Ok(out)
    }

    fn read_all_rows(&self) -> Result<HashMap<String, SafetyRecord>, StoreError> {
        let mut out = HashMap::new();
        for row in self.read_all_rows_raw()? {
            let Some(k) = row.k_text else {
                continue;
            };
            let valid_key = !k.as_bytes().contains(&0)
                && k.rsplit_once('|').is_some_and(|(wid, url)| {
                    validate_persisted_worker_id(wid).is_ok()
                        && crate::auth::canonical_endpoint_key(url).is_ok()
                });
            if !valid_key {
                continue;
            }
            out.insert(k, row.rec?);
        }
        Ok(out)
    }
}

impl Drop for SqliteConn {
    fn drop(&mut self) {
        if !self.db.is_null() {
            unsafe {
                (self.api.close_v2)(self.db);
            }
            self.db = ptr::null_mut();
        }
    }
}

// ============================================================================
// R10 Legacy JSON / Sidecar Parsers & Fingerprinting
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ManifestEntry {
    mtime_ns: i128,
    sha256: String,
    size: u64,
}

impl ManifestEntry {
    fn matches_size_sha(&self, exp: Option<&Self>) -> bool {
        exp.is_some_and(|e| self.size == e.size && self.sha256 == e.sha256)
    }
}

fn fingerprint_file(path: &Path) -> Result<ManifestEntry, StoreError> {
    let st = fs::metadata(path).map_err(|e| {
        StoreError::fatal(format!("stat failed for {}: {e}", path.display()))
    })?;
    let mut fh = File::open(path).map_err(|e| {
        StoreError::fatal(format!("open failed for {}: {e}", path.display()))
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = fh.read(&mut buf).map_err(|e| {
            StoreError::fatal(format!("read failed for {}: {e}", path.display()))
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let mtime_ns = (st.mtime() as i128) * 1_000_000_000 + (st.mtime_nsec() as i128);
    Ok(ManifestEntry {
        mtime_ns,
        sha256: hex_encode(&hasher.finalize()),
        size: st.len(),
    })
}

fn value_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn parse_tiers_value(val: &Value, key: &str) -> Result<Vec<f64>, StoreError> {
    let arr = val.as_array().ok_or_else(|| {
        StoreError::fatal(format!("corrupt last_confirmed_rdp_tiers for {key:?}"))
    })?;
    let mut raw = Vec::with_capacity(arr.len());
    for item in arr {
        let f = match item {
            Value::Number(n) => n.as_f64(),
            _ => None,
        }
        .filter(|v| v.is_finite())
        .ok_or_else(|| StoreError::fatal(format!("corrupt last_confirmed_rdp_tiers for {key:?}")))?;
        raw.push(f);
    }
    Ok(normalize_tiers(&raw))
}

fn normalize_rec_map(obj: &Map<String, Value>, k: &str) -> Result<SafetyRecord, StoreError> {
    let tiers = match obj.get("last_confirmed_rdp_tiers") {
        None => Vec::new(),
        Some(v) => parse_tiers_value(v, k)?,
    };
    Ok(SafetyRecord {
        maint: value_truthy(obj.get("maint")),
        zero_capacity_latched: value_truthy(obj.get("zero_capacity_latched")),
        uncertain_safety: value_truthy(obj.get("uncertain_safety")),
        uncertain_tier_safety: value_truthy(obj.get("uncertain_tier_safety")),
        has_seen_authoritative_rdp_allow: value_truthy(obj.get("has_seen_authoritative_rdp_allow")),
        last_confirmed_rdp_tiers: tiers,
    })
}

fn validate_legacy_rec_strict(
    obj: &Map<String, Value>,
    k: &str,
    path: &Path,
) -> Result<SafetyRecord, StoreError> {
    const BOOL_KEYS: &[&str] = &[
        "maint",
        "zero_capacity_latched",
        "uncertain_safety",
        "uncertain_tier_safety",
        "has_seen_authoritative_rdp_allow",
    ];
    if obj.is_empty() {
        return Err(StoreError::fatal(format!(
            "corrupt empty/non-dict safety record for {k:?} in {}",
            path.display()
        )));
    }
    for key in obj.keys() {
        let allowed = BOOL_KEYS.contains(&key.as_str()) || key == "last_confirmed_rdp_tiers";
        if !allowed {
            return Err(StoreError::fatal(format!(
                "unknown safety record key {key:?} for {k:?} in {}",
                path.display()
            )));
        }
    }
    for &bk in BOOL_KEYS {
        if let Some(v) = obj.get(bk) {
            if !v.is_boolean() {
                return Err(StoreError::fatal(format!(
                    "corrupt non-bool {bk:?} for {k:?} in {}",
                    path.display()
                )));
            }
        }
    }
    normalize_rec_map(obj, k)
}

fn parse_nonneg_int(val: &Value) -> Option<u64> {
    match val {
        Value::Number(n) => n.as_u64(),
        _ => None,
    }
}

fn parse_legacy_state_file(
    path: &Path,
) -> Result<(BTreeMap<String, SafetyRecord>, bool, HashMap<String, u64>), StoreError> {
    let raw_bytes = fs::read(path).map_err(|e| {
        StoreError::fatal(format!("failed reading legacy state {}: {e}", path.display()))
    })?;
    let raw: Value = serde_json::from_slice(&raw_bytes).map_err(|e| {
        StoreError::fatal(format!("corrupt legacy router safety state {}: {e}", path.display()))
    })?;
    let raw_obj = raw.as_object().ok_or_else(|| {
        StoreError::fatal(format!("corrupt legacy router safety state file: {}", path.display()))
    })?;
    let workers_obj = raw_obj
        .get("workers")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            StoreError::fatal(format!("corrupt legacy router safety state file: {}", path.display()))
        })?;
    let mut out = BTreeMap::new();
    for (k, v) in workers_obj {
        let v_obj = v.as_object().ok_or_else(|| {
            StoreError::fatal(format!("corrupt legacy worker safety record: {k:?}"))
        })?;
        out.insert(k.clone(), normalize_rec_map(v_obj, k)?);
    }

    let mut gen_map = HashMap::new();
    if let Some(raw_gens) = raw_obj.get("record_generations") {
        let gen_obj = raw_gens.as_object().ok_or_else(|| {
            StoreError::fatal(format!("corrupt legacy record_generations in {}", path.display()))
        })?;
        for (k, v) in gen_obj {
            let g = parse_nonneg_int(v).ok_or_else(|| {
                StoreError::fatal(format!("corrupt legacy record generation for {k:?}"))
            })?;
            gen_map.insert(k.clone(), g);
        }
    }

    let epoch = value_truthy(raw_obj.get("unclean_recovery_epoch"));
    Ok((out, epoch, gen_map))
}

fn parse_legacy_guard_file(path: &Path) -> Result<Vec<(String, u64, SafetyRecord)>, StoreError> {
    let raw_bytes = fs::read(path).map_err(|e| {
        StoreError::fatal(format!("failed reading guard file {}: {e}", path.display()))
    })?;
    let raw: Value = serde_json::from_slice(&raw_bytes).map_err(|e| {
        StoreError::fatal(format!("corrupt legacy reset-guard file {}: {e}", path.display()))
    })?;
    let raw_obj = raw.as_object().ok_or_else(|| {
        StoreError::fatal(format!("corrupt legacy reset-guard file: {}", path.display()))
    })?;
    let workers_obj = raw_obj
        .get("workers")
        .and_then(Value::as_object)
        .filter(|w| !w.is_empty())
        .ok_or_else(|| {
            StoreError::fatal(format!("corrupt legacy reset-guard file: {}", path.display()))
        })?;

    let file_gen = match raw_obj.get("guard_gen") {
        None => 0,
        Some(v) => parse_nonneg_int(v).ok_or_else(|| {
            StoreError::fatal(format!(
                "corrupt legacy reset-guard guard_gen in {}",
                path.display()
            ))
        })?,
    };

    let mut out = Vec::with_capacity(workers_obj.len());
    for (k, v) in workers_obj {
        if k.is_empty() {
            return Err(StoreError::fatal("corrupt legacy reset-guard empty key"));
        }
        let v_obj = v
            .as_object()
            .filter(|o| !o.is_empty())
            .ok_or_else(|| StoreError::fatal(format!("corrupt legacy reset-guard entry: {k:?}")))?;

        if v_obj.contains_key("tx") || v_obj.contains_key("rec") || v_obj.contains_key("guard_gen") {
            let tx = v_obj.get("tx").and_then(parse_nonneg_int).filter(|&x| x >= 1);
            let rec_obj = v_obj.get("rec").and_then(Value::as_object);
            if tx.is_none() || rec_obj.is_none() {
                return Err(StoreError::fatal(format!(
                    "corrupt wrapped reset-guard entry for {k:?} in {}",
                    path.display()
                )));
            }
            for wk in v_obj.keys() {
                if !matches!(wk.as_str(), "tx" | "rec" | "guard_gen") {
                    return Err(StoreError::fatal(format!(
                        "unknown wrapped reset-guard key {wk:?} for {k:?} in {}",
                        path.display()
                    )));
                }
            }
            let g_gen = match v_obj.get("guard_gen") {
                None => file_gen,
                Some(gv) => parse_nonneg_int(gv).ok_or_else(|| {
                    StoreError::fatal(format!("corrupt legacy reset-guard guard_gen for {k:?}"))
                })?,
            };
            let rec = validate_legacy_rec_strict(rec_obj.unwrap(), k, path)?;
            out.push((k.clone(), g_gen, rec));
        } else {
            let rec = validate_legacy_rec_strict(v_obj, k, path)?;
            out.push((k.clone(), file_gen, rec));
        }
    }
    Ok(out)
}

fn infer_primary_base_from_manifest(
    saved_manifest: &BTreeMap<String, ManifestEntry>,
    current_base: &str,
) -> Result<String, StoreError> {
    let mut primaries: Vec<String> = Vec::new();
    let mut sidecar_bases: HashSet<String> = HashSet::new();
    for name in saved_manifest.keys() {
        if let Some(sb) = name.strip_suffix(".dirty.migrating-check") {
            sidecar_bases.insert(sb.to_string());
        } else if let Some(sb) = name.strip_suffix(".dirty") {
            sidecar_bases.insert(sb.to_string());
        } else if let Some((sb, _)) = name.split_once(".reset-guard") {
            sidecar_bases.insert(sb.to_string());
        } else if name.ends_with(".migrating-check") {
            continue;
        } else {
            primaries.push(name.clone());
        }
    }
    if primaries.len() == 1 {
        return Ok(primaries.into_iter().next().unwrap());
    }
    if primaries.len() > 1 {
        if primaries.iter().any(|p| p == current_base) {
            return Ok(current_base.to_string());
        }
        return Err(StoreError::fatal(format!(
            "ambiguous legacy migration manifest ({primaries:?}) without r10_legacy_base; pass original JSON path"
        )));
    }
    if sidecar_bases.len() == 1 {
        return Ok(sidecar_bases.into_iter().next().unwrap());
    }
    Ok(current_base.to_string())
}

fn list_migrated_archives(parent: &Path) -> Result<Vec<PathBuf>, StoreError> {
    if !parent.is_dir() {
        return Ok(Vec::new());
    }
    let mut names = Vec::new();
    for ent in fs::read_dir(parent)
        .map_err(|e| StoreError::fatal(format!("failed reading dir {}: {e}", parent.display())))?
    {
        let ent = ent.map_err(|e| StoreError::fatal(format!("dir entry error: {e}")))?;
        let name = ent.file_name().to_string_lossy().into_owned();
        if name.ends_with(".migrated") {
            names.push(name);
        }
    }
    names.sort();
    Ok(names.into_iter().map(|n| parent.join(n)).collect())
}

fn list_legacy_artifacts(
    legacy_json_path: &Path,
    extra_bases: &[String],
) -> Result<Vec<PathBuf>, StoreError> {
    let parent = legacy_json_path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        return Ok(Vec::new());
    }
    let cur_base = legacy_json_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let mut bases = vec![cur_base];
    for eb in extra_bases {
        if !eb.is_empty() && !bases.iter().any(|b| b == eb) {
            bases.push(eb.clone());
        }
    }
    let mut entries = Vec::new();
    for ent in fs::read_dir(parent)
        .map_err(|e| StoreError::fatal(format!("failed reading dir {}: {e}", parent.display())))?
    {
        let ent = ent.map_err(|e| StoreError::fatal(format!("dir entry error: {e}")))?;
        entries.push(ent.file_name().to_string_lossy().into_owned());
    }
    entries.sort();

    let mut found = Vec::new();
    let mut seen = HashSet::new();
    for base in &bases {
        let guard_pref = format!("{base}.reset-guard.");
        let dirty_name = format!("{base}.dirty");
        let dirty_staged = format!("{base}.dirty.migrating-check");
        let guard_exact = format!("{base}.reset-guard");
        for name in &entries {
            if name == base
                || name == &dirty_name
                || name == &dirty_staged
                || name == &guard_exact
                || name.starts_with(&guard_pref)
            {
                let full = parent.join(name);
                if seen.insert(full.clone()) {
                    found.push(full);
                }
            }
        }
    }
    Ok(found)
}

fn scan_legacy_manifest(
    legacy_json_path: &Path,
    extra_bases: &[String],
) -> Result<BTreeMap<String, ManifestEntry>, StoreError> {
    let mut out = BTreeMap::new();
    for p in list_legacy_artifacts(legacy_json_path, extra_bases)? {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        out.insert(name, fingerprint_file(&p)?);
    }
    Ok(out)
}

fn sync_parent_dir(path: &Path) {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
}

fn cleanup_migrated_legacy_artifacts(
    legacy_json_path: &Path,
    expected_manifest: &BTreeMap<String, ManifestEntry>,
    primary_base: &str,
) -> Result<(), StoreError> {
    let parent = legacy_json_path.parent().unwrap_or_else(|| Path::new("."));
    let base = if primary_base.is_empty() {
        legacy_json_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
    } else {
        primary_base
    };
    let extra = if base.is_empty() {
        Vec::new()
    } else {
        vec![base.to_string()]
    };
    let staged_suffix = ".migrating-check";

    // 1) Pre-cleanup verification across both current and persisted legacy basenames
    let current = scan_legacy_manifest(legacy_json_path, &extra)?;
    let mut staged_to_unlink = Vec::new();
    for (name, cur) in &current {
        if let Some(orig) = name.strip_suffix(staged_suffix) {
            if !cur.matches_size_sha(expected_manifest.get(orig)) {
                return Err(StoreError::fatal(format!(
                    "staged legacy R10 artifact {name} drifted before cleanup; preserving artifacts and refusing startup"
                )));
            }
            staged_to_unlink.push(parent.join(name));
        } else if !cur.matches_size_sha(expected_manifest.get(name)) {
            return Err(StoreError::fatal(format!(
                "legacy R10 artifact {name} drifted before cleanup; preserving artifacts and refusing startup"
            )));
        }
    }
    let migrated_dst = parent.join(format!("{base}.migrated"));
    if expected_manifest.contains_key(base) && migrated_dst.exists() {
        let mig_fp = fingerprint_file(&migrated_dst)?;
        if !mig_fp.matches_size_sha(expected_manifest.get(base)) {
            return Err(StoreError::fatal(format!(
                "archived legacy R10 artifact {base}.migrated drifted; preserving archive and refusing startup"
            )));
        }
    }

    // 2) Finish unlinking any already-verified interrupted .migrating-check copies
    for sp in staged_to_unlink {
        if sp.exists() {
            let sp_name = sp.file_name().and_then(|s| s.to_str()).unwrap_or("");
            let orig = sp_name.strip_suffix(staged_suffix).unwrap_or("");
            let cur_fp = fingerprint_file(&sp)?;
            if !cur_fp.matches_size_sha(expected_manifest.get(orig)) {
                return Err(StoreError::fatal(format!(
                    "staged legacy R10 artifact {sp_name} changed during cleanup; preserving and refusing startup"
                )));
            }
            fs::remove_file(&sp).map_err(|e| {
                StoreError::fatal(format!("failed to unlink {sp_name}: {e}"))
            })?;
        }
    }

    // 3) Archive primary JSON and rename-verify-unlink remaining sidecars
    for (name, exp) in expected_manifest {
        let full = parent.join(name);
        if !full.exists() {
            continue;
        }
        let cur_fp = fingerprint_file(&full)?;
        if !cur_fp.matches_size_sha(Some(exp)) {
            return Err(StoreError::fatal(format!(
                "legacy R10 artifact {name} drifted during cleanup; preserving artifacts and refusing startup"
            )));
        }
        if name == base {
            fs::rename(&full, &migrated_dst).map_err(|e| {
                StoreError::fatal(format!("failed to rename {name} to archive: {e}"))
            })?;
            let after_fp = fingerprint_file(&migrated_dst)?;
            if !after_fp.matches_size_sha(Some(exp)) {
                return Err(StoreError::fatal(format!(
                    "legacy R10 artifact {name} changed during archive rename; preserving {} and refusing startup",
                    migrated_dst.display()
                )));
            }
        } else {
            let staged = parent.join(format!("{name}{staged_suffix}"));
            fs::rename(&full, &staged).map_err(|e| {
                StoreError::fatal(format!("failed to stage sidecar {name}: {e}"))
            })?;
            let staged_fp = fingerprint_file(&staged)?;
            if !staged_fp.matches_size_sha(Some(exp)) {
                if !full.exists() {
                    let _ = fs::rename(&staged, &full);
                }
                return Err(StoreError::fatal(format!(
                    "legacy R10 sidecar {name} changed during cleanup; preserving artifact and refusing startup"
                )));
            }
            fs::remove_file(&staged).map_err(|e| {
                StoreError::fatal(format!("failed to unlink staged sidecar {name}: {e}"))
            })?;
        }
    }

    // 4) Sync directory FIRST, then verify zero remaining legacy files AND intact archive copy
    sync_parent_dir(legacy_json_path);
    let remaining = scan_legacy_manifest(legacy_json_path, &extra)?;
    if !remaining.is_empty() {
        let keys: Vec<_> = remaining.keys().cloned().collect();
        return Err(StoreError::fatal(format!(
            "unexpected legacy R10 artifacts appeared during cleanup ({keys:?}); refusing startup"
        )));
    }
    if expected_manifest.contains_key(base) {
        if !migrated_dst.exists() {
            return Err(StoreError::fatal(format!(
                "archived legacy R10 artifact {base}.migrated missing after cleanup; refusing startup"
            )));
        }
        let mig_fp = fingerprint_file(&migrated_dst)?;
        if !mig_fp.matches_size_sha(expected_manifest.get(base)) {
            return Err(StoreError::fatal(format!(
                "archived legacy R10 artifact {base}.migrated changed after cleanup; refusing startup"
            )));
        }
    }
    Ok(())
}

// ============================================================================
// Persistent SQLite Worker State (Exclusive to single OS thread)
// ============================================================================

fn validate_stageb_restore_preimages(
    mk: &str,
    entries: &[(String, SafetyRecord)],
) -> Result<(), StoreError> {
    if entries.is_empty() {
        return Err(StoreError::fatal(format!(
            "empty stageb_restore_v1 marker {mk} in state db"
        )));
    }
    for (pk, _) in entries {
        let valid_key = !pk.as_bytes().contains(&0)
            && pk.rsplit_once('|').is_some_and(|(wid, url)| {
                validate_persisted_worker_id(wid).is_ok()
                    && crate::auth::canonical_endpoint_key(url).is_ok()
            });
        if !valid_key {
            return Err(StoreError::fatal(format!(
                "invalid worker_key in stageb_restore_v1 marker {mk}: {pk:?}"
            )));
        }
    }
    Ok(())
}

fn parse_stageb_restore_preimages(
    mk: &str,
    raw: &str,
) -> Result<Vec<(String, SafetyRecord)>, StoreError> {
    if raw.as_bytes().contains(&0) {
        return Err(StoreError::fatal(format!(
            "corrupt stageb_restore_v1 marker {mk}: embedded NUL byte"
        )));
    }
    let entries: Vec<(String, SafetyRecord)> = serde_json::from_str(raw).map_err(|e| {
        StoreError::fatal(format!(
            "corrupt stageb_restore_v1 marker {mk} in state db: {e}"
        ))
    })?;
    validate_stageb_restore_preimages(mk, &entries)?;
    Ok(entries)
}

/// Startup-only Stage B pre-image replay parser (Review Code R36/W2A-R1 H1):
/// Accepts legacy pre-upgrade markers whose `worker_key` had a blank/whitespace-only worker ID
/// paired with a valid canonicalizable URL, deterministically migrating that key to the SAME
/// `__legacy_id_<hash>|<canon_url>` used by `worker_safety` migration. Still fails closed on
/// empty payloads, corrupt JSON, embedded NUL bytes, missing `|`, or un-canonicalizable URLs.
fn parse_stageb_restore_preimages_startup(
    mk: &str,
    raw: &str,
) -> Result<Vec<(String, SafetyRecord)>, StoreError> {
    if raw.as_bytes().contains(&0) {
        return Err(StoreError::fatal(format!(
            "corrupt stageb_restore_v1 marker {mk}: embedded NUL byte"
        )));
    }
    let entries: Vec<(String, SafetyRecord)> = serde_json::from_str(raw).map_err(|e| {
        StoreError::fatal(format!(
            "corrupt stageb_restore_v1 marker {mk} in state db: {e}"
        ))
    })?;
    if entries.is_empty() {
        return Err(StoreError::fatal(format!(
            "empty stageb_restore_v1 marker {mk} in state db"
        )));
    }
    let mut normalized = Vec::with_capacity(entries.len());
    for (pk, rec) in entries {
        if pk.as_bytes().contains(&0) {
            return Err(StoreError::fatal(format!(
                "invalid NUL worker_key in stageb_restore_v1 marker {mk}: {pk:?}"
            )));
        }
        let Some((wid, url)) = pk.rsplit_once('|') else {
            return Err(StoreError::fatal(format!(
                "invalid worker_key in stageb_restore_v1 marker {mk}: {pk:?}"
            )));
        };
        let Ok(canon_url) = crate::auth::canonical_endpoint_key(url) else {
            return Err(StoreError::fatal(format!(
                "invalid URL in stageb_restore_v1 marker {mk}: {pk:?}"
            )));
        };
        if validate_persisted_worker_id(wid).is_ok() {
            normalized.push((pk, rec));
        } else {
            // Attributable legacy blank/whitespace worker ID from pre-Wave-2A build:
            // map deterministically to the same migrated key as startup `worker_safety` migration.
            let migrated_key = format!("{}|{canon_url}", legacy_migrated_worker_id(pk.as_bytes()));
            normalized.push((migrated_key, rec));
        }
    }
    validate_stageb_restore_preimages(mk, &normalized)?;
    Ok(normalized)
}

struct DbThreadState {
    db_path: PathBuf,
    expected_store_instance_id: String,
    expected_db_identity: (u64, u64),
    // `conn` MUST precede `lock_file` (and `Drop` enforces it explicitly) so SQLite always closes
    // and rolls back strictly BEFORE `flock` is released, even during unwinding (Review W2A-R5 M1).
    conn: Option<SqliteConn>,
    lock_file: Option<File>,
    records_cache: Arc<RwLock<HashMap<String, SafetyRecord>>>,
    meta_blobs_cache: Arc<RwLock<HashMap<String, String>>>,
    local_records: HashMap<String, SafetyRecord>,
    local_meta_blobs: HashMap<String, String>,
    /// Monotonic revision watermark per meta key (prevents out-of-order stale URL debt writes
    /// from overwriting a newer revision committed by a re-registered worker; Review Code R8 H1).
    local_meta_revs: HashMap<String, u64>,
    pending_restrictive: HashMap<String, SafetyRecord>,
    unresolved_keys: HashSet<String>,
    /// Restrictive union of any unattributable legacy `worker_safety` / `meta` rows left untouched
    /// on disk (non-TEXT, corrupt encoding, missing `|`, or un-canonicalizable URL). Forces
    /// fail-closed inheritance on all workers, refuses Stage B clearance, and blocks rollback
    /// (Review Code R36 H1 + H2).
    unattributable_legacy_safety: Option<SafetyRecord>,
    /// Meta keys whose on-disk SQLite rows failed validation or collided at startup: kept out of
    /// runtime caches and guarded against replacement or deletion so original bytes stay intact
    /// across worker registration and restarts (Review W2A-R9 H1 + M1).
    protected_meta_keys: HashSet<String>,
    dirty: bool,
    dirty_flag: Arc<AtomicBool>,
}

impl Drop for DbThreadState {
    fn drop(&mut self) {
        self.discard_conn();
        if let Some(lf) = self.lock_file.take() {
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::flock(lf.as_raw_fd(), libc::LOCK_UN);
            }
            drop(lf);
        }
    }
}

impl DbThreadState {
    fn set_dirty(&mut self, v: bool) {
        self.dirty = v;
        self.dirty_flag.store(v, Ordering::Release);
    }

    fn open_and_initialize(
        db_path: PathBuf,
        _lock_path: PathBuf,
        legacy_json_path: PathBuf,
        allow_r10_migration: bool,
        start_uncertain: bool,
        require_existing_safety_store_id: Option<&str>,
        records_cache: Arc<RwLock<HashMap<String, SafetyRecord>>>,
        meta_blobs_cache: Arc<RwLock<HashMap<String, String>>>,
        dirty_flag: Arc<AtomicBool>,
    ) -> Result<(Self, bool, bool, Option<SafetyRecord>, bool, String, u64, u64, u64), StoreError> {
        if let Some(req_id) = require_existing_safety_store_id {
            if !is_valid_hex_32(req_id) {
                return Err(StoreError::fatal(format!(
                    "invalid --require-existing-safety-store-id '{req_id}' (expected 32 lowercase hex chars)"
                )));
            }
        }
        let must_exist = require_existing_safety_store_id.is_some();
        let (db_path, lock_path, legacy_json_path) =
            resolve_verified_db_and_lock_paths(&db_path, &legacy_json_path, must_exist, true)?;
        let (lock_file, locked_db_guard) = acquire_verified_exclusive_store_lock(
            &lock_path,
            &db_path,
            must_exist,
            true,
            "runtime store open",
        )?;
        let locked_db_identity = locked_db_guard.as_ref().map(|(_, id)| *id);

        // Safely clean up any interrupted fresh-init temporary files under the exclusive flock
        // without ever touching the published database file.
        let _ = cleanup_stale_init_temp_files(&db_path)?;
        // After cleaning stale own `.init.*.tmp` links, enforce strict nlink == 1!
        validate_db_leaf_regular_no_links(&db_path, must_exist, false)?;

        // Guard 1: Refuse creating a fresh/empty DB when *.migrated archives already exist
        let db_existed = fs::metadata(&db_path).map(|m| m.len() > 0).unwrap_or(false);
        let legacy_parent = legacy_json_path.parent().unwrap_or_else(|| Path::new("."));
        let existing_archives = list_migrated_archives(legacy_parent)?;
        if !db_existed && !existing_archives.is_empty() {
            let names: Vec<_> = existing_archives
                .iter()
                .filter_map(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()))
                .collect();
            return Err(StoreError::fatal(format!(
                "migration archive(s) {names:?} present without existing SQLite DB; refusing fresh startup until latest router-state.db is restored"
            )));
        }

        let open_mode = if require_existing_safety_store_id.is_some()
            || locked_db_identity.is_some()
        {
            // Strictly existing DB open (NEVER passes SQLITE_OPEN_CREATE) per Rev 66 §1.5!
            SqliteOpenMode::ExistingReadWrite
        } else {
            // DB was absent under exclusive flock -> create exclusively via O_CREAT|O_EXCL|O_NOFOLLOW!
            SqliteOpenMode::CreateExclusiveFresh
        };
        let (mut conn, expected_db_identity) = open_verified_sqlite_connection(
            &db_path,
            open_mode,
            locked_db_identity,
            "runtime store open",
        )?;
        drop(locked_db_guard);
        if let Some(expected_id) = require_existing_safety_store_id {
            // Verify store_instance_id_v1 BEFORE mutating active_run or schema!
            let actual_id = conn.get_meta(STORE_INSTANCE_ID_META_KEY).map_err(|e| {
                StoreError::fatal(format!(
                    "failed reading {STORE_INSTANCE_ID_META_KEY} from existing safety store: {e}"
                ))
            })?;
            if actual_id.as_deref() != Some(expected_id) {
                return Err(StoreError::fatal(format!(
                    "safety_store_id mismatch: expected {expected_id}, found {actual_id:?}"
                )));
            }
        }
        conn.exec("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")?;
        conn.exec(
            "CREATE TABLE IF NOT EXISTS worker_safety (
                worker_key TEXT PRIMARY KEY,
                maint INTEGER NOT NULL,
                zero_capacity_latched INTEGER NOT NULL,
                uncertain_safety INTEGER NOT NULL,
                uncertain_tier_safety INTEGER NOT NULL,
                has_seen_authoritative_rdp_allow INTEGER NOT NULL,
                last_confirmed_rdp_tiers TEXT NOT NULL
            )",
        )?;

        let mut unclean_startup = false;
        let mut unclean_recovery_epoch = false;
        let mut unattributable_legacy_safety: Option<SafetyRecord> = None;
        let mut causal_unattributable_corrupt = false;
        let mut protected_meta_keys: HashSet<String> = HashSet::new();
        let mut post_commit_cleanup: Option<(BTreeMap<String, ManifestEntry>, String)> = None;
        let mut extra_bases: Vec<String> = Vec::new();
        let mut manifest_now: BTreeMap<String, ManifestEntry> = BTreeMap::new();
        let fresh_store_id_cand = generate_csprng_hex_128()?;
        let mut resolved_store_id = String::new();
        let mut resolved_inventory_epoch: u64 = 0;
        let mut resolved_unclean_crash_epoch: u64 = 0;
        let mut resolved_unclean_reconciled_epoch: u64 = 0;

        conn.begin_immediate()?;
        let loaded = (|| -> Result<
            (HashMap<String, SafetyRecord>, HashMap<String, String>),
            StoreError,
        > {
            // Read raw meta rows with full byte length and DB-encoding awareness so UTF-16 DBs
            // and legacy blank/NUL `rank_deadlines_v1:` keys are never truncated by `CStr`
            // (Review Code R36 H2 + M2).
            let raw_meta_rows = conn.read_meta_rows_raw()?;
            let mut all_existing_meta_keys: HashSet<String> = HashSet::new();
            let mut meta: HashMap<String, String> = HashMap::new();
            let mut seen_stop_fence_endpoints: HashSet<String> = HashSet::new();
            let mut seen_active_stop_fence_workers: HashSet<String> = HashSet::new();
            let mut rank_meta_migrations: Vec<(i64, String, String, String)> = Vec::new();
            let mut v2_provenance_canon_urls: BTreeSet<String> = BTreeSet::new();
            let latch_unattributable_meta = |slot: &mut Option<SafetyRecord>, ep: &mut bool| {
                let rec = SafetyRecord {
                    uncertain_safety: true,
                    uncertain_tier_safety: true,
                    ..SafetyRecord::default()
                };
                *slot = Some(SafetyRecord::merge_restrictive(slot.as_ref(), &rec));
                *ep = true;
            };
            let fail_closed_unattributable_record = || SafetyRecord {
                maint: true,
                zero_capacity_latched: true,
                uncertain_safety: true,
                uncertain_tier_safety: true,
                has_seen_authoritative_rdp_allow: false,
                last_confirmed_rdp_tiers: Vec::new(),
            };
            let decode_raw_key_candidates = |raw: &[u8]| -> Vec<String> {
                let mut out = Vec::new();
                if let Ok(s) = std::str::from_utf8(raw) {
                    out.push(s.to_string());
                }
                if raw.len() >= 2 && raw.len() % 2 == 0 {
                    let le: Vec<u16> = raw
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    if let Ok(s) = String::from_utf16(&le) {
                        out.push(s);
                    }
                    let be: Vec<u16> = raw
                        .chunks_exact(2)
                        .map(|c| u16::from_be_bytes([c[0], c[1]]))
                        .collect();
                    if let Ok(s) = String::from_utf16(&be) {
                        out.push(s);
                    }
                }
                out
            };
            let protect_rank_key_and_derived = |protected: &mut HashSet<String>, key: String| {
                if let Some(rest) = key.strip_prefix("rank_deadlines_v1:") {
                    if let Some((wid, raw_url)) = rest.rsplit_once('|') {
                        if let Ok(canon_url) = crate::auth::canonical_endpoint_key(raw_url) {
                            if key.as_bytes().contains(&0) || validate_persisted_worker_id(wid).is_err() {
                                let migrated_id = legacy_migrated_worker_id(rest.as_bytes());
                                protected.insert(format!("rank_deadlines_v1:{migrated_id}|{canon_url}"));
                            }
                        }
                    }
                }
                protected.insert(key);
            };
            for row in raw_meta_rows {
                if let Some(ref kt) = row.k_text {
                    all_existing_meta_keys.insert(kt.clone());
                } else {
                    for cand in decode_raw_key_candidates(&row.k_raw) {
                        all_existing_meta_keys.insert(cand);
                    }
                }
                let is_unattr_latch = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s == UNATTRIBUTABLE_LEGACY_META_KEY)
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, UNATTRIBUTABLE_LEGACY_META_KEY);
                if is_unattr_latch {
                    let parsed = (row.k_type == SQLITE_TEXT && row.v_type == SQLITE_TEXT)
                        .then(|| row.v_text.as_deref())
                        .flatten()
                        .and_then(|raw| serde_json::from_str::<SafetyRecord>(raw).ok())
                        .map(|r| r.normalized())
                        .unwrap_or_else(fail_closed_unattributable_record);
                    unattributable_legacy_safety = Some(SafetyRecord::merge_restrictive(
                        unattributable_legacy_safety.as_ref(),
                        &parsed,
                    ));
                    unclean_recovery_epoch = true;
                    continue;
                }
                let is_stageb = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with(STAGEB_RESTORE_PREFIX))
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, STAGEB_RESTORE_PREFIX);
                if is_stageb {
                    if row.k_type != SQLITE_TEXT {
                        return Err(StoreError::fatal(
                            "corrupt stageb_restore_v1 key (non-TEXT storage type)",
                        ));
                    }
                    let k = row.k_text.ok_or_else(|| {
                        StoreError::fatal("corrupt encoding in stageb_restore_v1 key")
                    })?;
                    if k.as_bytes().contains(&0) {
                        return Err(StoreError::fatal(
                            "corrupt stageb_restore_v1 key (embedded NUL)",
                        ));
                    }
                    if row.v_type != SQLITE_TEXT {
                        return Err(StoreError::fatal(
                            "corrupt stageb_restore_v1 value (non-TEXT storage type)",
                        ));
                    }
                    let v = row.v_text.ok_or_else(|| {
                        StoreError::fatal("corrupt encoding in stageb_restore_v1 value")
                    })?;
                    if v.as_bytes().contains(&0) {
                        return Err(StoreError::fatal(
                            "corrupt stageb_restore_v1 value (embedded NUL)",
                        ));
                    }
                    meta.insert(k, v);
                    continue;
                }

                let is_stop_fence = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with(STOP_FENCE_PREFIX))
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, STOP_FENCE_PREFIX);
                if is_stop_fence {
                    if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                        return Err(StoreError::fatal(
                            "corrupt stop_fence_v1 meta row (non-TEXT storage type)",
                        ));
                    }
                    let k = row.k_text.ok_or_else(|| {
                        StoreError::fatal("corrupt encoding in stop_fence_v1 key")
                    })?;
                    let v = row.v_text.ok_or_else(|| {
                        StoreError::fatal("corrupt encoding in stop_fence_v1 value")
                    })?;
                    let (canon_ep, frec) = parse_and_validate_stop_fence_row(&k, &v)?;
                    if !seen_stop_fence_endpoints.insert(canon_ep.clone()) {
                        return Err(StoreError::fatal(format!(
                            "corrupt safety store: duplicate stop_fence_v1 canonical endpoint '{canon_ep}'"
                        )));
                    }
                    if frec.active {
                        if let Some(ref wid) = frec.worker_id {
                            if !seen_active_stop_fence_workers.insert(wid.clone()) {
                                return Err(StoreError::fatal(format!(
                                    "corrupt safety store: multiple active stop fences for worker_id '{wid}'"
                                )));
                            }
                        }
                    }
                    meta.insert(k, v);
                    continue;
                }

                let is_worker_ext = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with(WORKER_EXT_PREFIX))
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, WORKER_EXT_PREFIX);
                if is_worker_ext {
                    if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                        return Err(StoreError::fatal(
                            "corrupt worker_ext_v1 meta row (non-TEXT storage type)",
                        ));
                    }
                    let k = row.k_text.ok_or_else(|| {
                        StoreError::fatal("corrupt encoding in worker_ext_v1 key")
                    })?;
                    let v = row.v_text.ok_or_else(|| {
                        StoreError::fatal("corrupt encoding in worker_ext_v1 value")
                    })?;
                    let _ = parse_and_validate_worker_ext_row(&k, &v)?;
                    meta.insert(k, v);
                    continue;
                }

                let is_admit_resv = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with(ADMIT_OP_RESERVATION_PREFIX))
                    || row.k_raw.starts_with(ADMIT_OP_RESERVATION_PREFIX.as_bytes())
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, ADMIT_OP_RESERVATION_PREFIX);
                if is_admit_resv {
                    if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                        return Err(StoreError::fatal(
                            "corrupt admit_op_reservation_v1 meta row (non-TEXT storage type)",
                        ));
                    }
                    let k = row.k_text.ok_or_else(|| {
                        StoreError::fatal("corrupt encoding in admit_op_reservation_v1 key")
                    })?;
                    let v = row.v_text.ok_or_else(|| {
                        StoreError::fatal("corrupt encoding in admit_op_reservation_v1 value")
                    })?;
                    let _ = parse_and_validate_admit_reservation_row(&k, &v)?;
                    meta.insert(k, v);
                    continue;
                }

                let is_admit_rcpt = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with(ADMIT_COMMIT_RECEIPT_PREFIX))
                    || row.k_raw.starts_with(ADMIT_COMMIT_RECEIPT_PREFIX.as_bytes())
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, ADMIT_COMMIT_RECEIPT_PREFIX);
                if is_admit_rcpt {
                    if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                        return Err(StoreError::fatal(
                            "corrupt admit_commit_receipt_v1 meta row (non-TEXT storage type)",
                        ));
                    }
                    let k = row.k_text.ok_or_else(|| {
                        StoreError::fatal("corrupt encoding in admit_commit_receipt_v1 key")
                    })?;
                    let v = row.v_text.ok_or_else(|| {
                        StoreError::fatal("corrupt encoding in admit_commit_receipt_v1 value")
                    })?;
                    let _ = parse_and_validate_admit_receipt_row(&k, &v)?;
                    meta.insert(k, v);
                    continue;
                }

                let is_rank_dl = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with("rank_deadlines_v1:"))
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, "rank_deadlines_v1:");
                let is_credit_debt = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with("credit_debt_v1:"))
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, "credit_debt_v1:");
                let is_causal_fence = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with("causal_fence_v1:"))
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, "causal_fence_v1:");
                if is_rank_dl {
                    let (Some(k), Some(v)) = (
                        (row.k_type == SQLITE_TEXT).then_some(row.k_text.clone()).flatten(),
                        (row.v_type == SQLITE_TEXT).then_some(row.v_text).flatten(),
                    ) else {
                        if let Some(kt) = row.k_text {
                            protect_rank_key_and_derived(&mut protected_meta_keys, kt);
                        } else {
                            for cand in decode_raw_key_candidates(&row.k_raw) {
                                protect_rank_key_and_derived(&mut protected_meta_keys, cand);
                            }
                        }
                        latch_unattributable_meta(
                            &mut unattributable_legacy_safety,
                            &mut unclean_recovery_epoch,
                        );
                        continue;
                    };
                    let Some(rest) = k.strip_prefix("rank_deadlines_v1:") else {
                        latch_unattributable_meta(
                            &mut unattributable_legacy_safety,
                            &mut unclean_recovery_epoch,
                        );
                        continue;
                    };
                    let Some((wid, raw_url)) = rest.rsplit_once('|') else {
                        latch_unattributable_meta(
                            &mut unattributable_legacy_safety,
                            &mut unclean_recovery_epoch,
                        );
                        continue;
                    };
                    let Ok(canon_url) = crate::auth::canonical_endpoint_key(raw_url) else {
                        latch_unattributable_meta(
                            &mut unattributable_legacy_safety,
                            &mut unclean_recovery_epoch,
                        );
                        continue;
                    };
                    if rank_deadlines_json_has_v2(&v) {
                        v2_provenance_canon_urls.insert(canon_url.clone());
                    }
                    if !k.as_bytes().contains(&0) && validate_persisted_worker_id(wid).is_ok() {
                        meta.insert(k, v);
                    } else {
                        let migrated_id = legacy_migrated_worker_id(rest.as_bytes());
                        let migrated_mk = format!("rank_deadlines_v1:{migrated_id}|{canon_url}");
                        rank_meta_migrations.push((row.rowid, k, migrated_mk, v));
                    }
                    continue;
                }
                if is_credit_debt {
                    let protect_debt_key = |protected: &mut HashSet<String>, raw_key: String| {
                        if !raw_key.as_bytes().contains(&0) {
                            if let Some(u) = raw_key.strip_prefix("credit_debt_v1:") {
                                if let Ok(c) = crate::auth::canonical_endpoint_key(u) {
                                    protected.insert(format!("credit_debt_v1:{c}"));
                                }
                            }
                        }
                        protected.insert(raw_key);
                    };
                    let (Some(k), Some(v)) = (
                        (row.k_type == SQLITE_TEXT).then_some(row.k_text.clone()).flatten(),
                        (row.v_type == SQLITE_TEXT).then_some(row.v_text).flatten(),
                    ) else {
                        if let Some(kt) = row.k_text {
                            protect_debt_key(&mut protected_meta_keys, kt);
                        } else {
                            for cand in decode_raw_key_candidates(&row.k_raw) {
                                protect_debt_key(&mut protected_meta_keys, cand);
                            }
                        }
                        latch_unattributable_meta(
                            &mut unattributable_legacy_safety,
                            &mut unclean_recovery_epoch,
                        );
                        continue;
                    };
                    let canon_dest = if !k.as_bytes().contains(&0) {
                        k.strip_prefix("credit_debt_v1:")
                            .and_then(|u| crate::auth::canonical_endpoint_key(u).ok())
                            .map(|c| format!("credit_debt_v1:{c}"))
                    } else {
                        None
                    };
                    let valid_debt =
                        canon_dest.is_some() && validate_strict_credit_debt_json(&v);
                    if valid_debt {
                        meta.insert(k, v);
                    } else {
                        protect_debt_key(&mut protected_meta_keys, k);
                        latch_unattributable_meta(
                            &mut unattributable_legacy_safety,
                            &mut unclean_recovery_epoch,
                        );
                    }
                    continue;
                }
                if is_causal_fence {
                    let protect_causal_key = |protected: &mut HashSet<String>, raw_key: String| {
                        if !raw_key.as_bytes().contains(&0) {
                            if let Some(u) = raw_key.strip_prefix("causal_fence_v1:") {
                                if let Ok(c) = crate::auth::canonical_endpoint_key(u) {
                                    protected.insert(format!("causal_fence_v1:{c}"));
                                }
                            }
                        }
                        protected.insert(raw_key);
                    };
                    let text_key = (row.k_type == SQLITE_TEXT)
                        .then_some(row.k_text.clone())
                        .flatten()
                        .filter(|k| !k.as_bytes().contains(&0));
                    let canon_dest = text_key
                        .as_deref()
                        .and_then(|k| k.strip_prefix("causal_fence_v1:"))
                        .and_then(|u| crate::auth::canonical_endpoint_key(u).ok())
                        .map(|c| format!("causal_fence_v1:{c}"));
                    let text_val = (row.v_type == SQLITE_TEXT).then_some(row.v_text).flatten();
                    match (text_key, canon_dest, text_val) {
                        (Some(k), Some(canon_k), Some(v))
                            if k == canon_k && validate_strict_causal_fence_json(&v) =>
                        {
                            meta.insert(k, v);
                        }
                        (Some(k), Some(_), _) => {
                            // Uniquely attributable canonical URL with corrupted value (SQLite BLOB,
                            // non-UTF-8, `{}`, `aborts: null`, missing/extra/duplicate keys) OR
                            // noncanonical alias key (e.g. trailing `/`): protect ONLY this URL so
                            // `RouterEngine` permanently fences Wave 2 on it without touching global
                            // `unattributable_legacy_safety`, Wave 1 Stage B, or any other healthy
                            // URL (Review Surface B R10 High #1 + High #2).
                            protect_causal_key(&mut protected_meta_keys, k);
                        }
                        (opt_k, None, _) => {
                            // Truly unattributable `causal_fence_v1:` key (BLOB key, NUL byte, or
                            // unparseable URL): protect any decoded candidates and arm the Wave-2-only
                            // global `causal_unattributable_corrupt` flag (never bricks Wave 1 Stage B).
                            if let Some(kt) = opt_k.or(row.k_text) {
                                protect_causal_key(&mut protected_meta_keys, kt);
                            } else {
                                for cand in decode_raw_key_candidates(&row.k_raw) {
                                    protect_causal_key(&mut protected_meta_keys, cand);
                                }
                            }
                            causal_unattributable_corrupt = true;
                        }
                        (None, Some(_), _) => unreachable!(),
                    }
                    continue;
                }

                let scalar_epoch_keys = [
                    "active_run",
                    "unclean_recovery_epoch",
                    INVENTORY_EPOCH_META_KEY,
                    UNCLEAN_CRASH_EPOCH_META_KEY,
                    UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY,
                ];
                let matched_scalar = scalar_epoch_keys.iter().copied().find(|&sk| {
                    row.k_text.as_deref() == Some(sk)
                        || is_ascii_prefix_in_any_encoding(&row.k_raw, sk)
                });
                if let Some(sk) = matched_scalar {
                    if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                        return Err(StoreError::fatal(format!(
                            "corrupt safety store: non-TEXT storage type for meta {sk}"
                        )));
                    }
                    let k = row.k_text.ok_or_else(|| {
                        StoreError::fatal(format!("corrupt safety store: undecodable key for {sk}"))
                    })?;
                    let v = row.v_text.ok_or_else(|| {
                        StoreError::fatal(format!("corrupt safety store: undecodable value for {sk}"))
                    })?;
                    if k.as_bytes().contains(&0) || v.as_bytes().contains(&0) {
                        return Err(StoreError::fatal(format!(
                            "corrupt safety store: embedded NUL in meta {sk}"
                        )));
                    }
                    meta.insert(k, v);
                    continue;
                }

                if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                    return Err(StoreError::fatal(format!(
                        "corrupt safety store: non-TEXT meta row at startup (rowid={}, k_type={}, v_type={})",
                        row.rowid, row.k_type, row.v_type
                    )));
                }
                let k = row.k_text.ok_or_else(|| {
                    StoreError::fatal(format!(
                        "corrupt safety store: undecodable meta key at startup (rowid={})",
                        row.rowid
                    ))
                })?;
                let v = row.v_text.ok_or_else(|| {
                    StoreError::fatal(format!(
                        "corrupt safety store: undecodable meta value at startup for key '{k}' (rowid={})",
                        row.rowid
                    ))
                })?;
                if k.as_bytes().contains(&0) || v.as_bytes().contains(&0) {
                    return Err(StoreError::fatal(format!(
                        "corrupt safety store: embedded NUL byte in meta row '{k}' at startup (rowid={})",
                        row.rowid
                    )));
                }
                meta.insert(k, v);
            }
            for (old_rowid, src_mk, migrated_mk, incoming_v) in rank_meta_migrations {
                if protected_meta_keys.contains(&src_mk) || protected_meta_keys.contains(&migrated_mk) {
                    // Legacy source key (or derived destination) collided with a BLOB/rejected row:
                    // preserve ALL original rows untouched on disk, protect both source & destination,
                    // exclude destination from runtime caches, and fail closed (Review W2A-final M1).
                    protected_meta_keys.insert(src_mk);
                    protected_meta_keys.insert(migrated_mk);
                    latch_unattributable_meta(
                        &mut unattributable_legacy_safety,
                        &mut unclean_recovery_epoch,
                    );
                    continue;
                }
                if !validate_strict_rank_deadlines_json(&incoming_v, false) {
                    // Malformed, partly malformed, duplicate-key, empty-gens, or non-canonical
                    // legacy rank row: leave untouched on disk and latch fail-closed uncertainty
                    // (Review W2A-R8 fail-closed redesign).
                    protected_meta_keys.insert(src_mk);
                    protected_meta_keys.insert(migrated_mk);
                    latch_unattributable_meta(
                        &mut unattributable_legacy_safety,
                        &mut unclean_recovery_epoch,
                    );
                    continue;
                }
                // Check raw SQLite destination occupancy BEFORE inserting so even a BLOB or
                // undecodable destination key can NEVER be overwritten (Review W2A-R9 H1).
                if all_existing_meta_keys.contains(&migrated_mk) {
                    if !protected_meta_keys.contains(&migrated_mk)
                        && meta.get(&migrated_mk).is_some_and(|e| e == &incoming_v)
                    {
                        // Exact byte-for-byte idempotent duplicate of a strictly canonical row.
                        conn.delete_meta_by_rowid(old_rowid)?;
                    } else {
                        // Non-identical or unreadable collision: NEVER overwrite destination or
                        // delete legacy source; protect destination key and fail closed.
                        protected_meta_keys.insert(src_mk);
                        protected_meta_keys.insert(migrated_mk);
                        latch_unattributable_meta(
                            &mut unattributable_legacy_safety,
                            &mut unclean_recovery_epoch,
                        );
                    }
                } else {
                    // Plain INSERT (no OR REPLACE) guarantees SQLite PK enforces non-overwrite.
                    conn.insert_meta_no_replace(&migrated_mk, &incoming_v)?;
                    conn.delete_meta_by_rowid(old_rowid)?;
                    all_existing_meta_keys.insert(migrated_mk.clone());
                    meta.insert(migrated_mk, incoming_v);
                }
            }
            // Strictly validate every remaining valid-ID `rank_deadlines_v1:*` row without
            // rewriting disk: any rejected row is removed from the runtime cache AND marked
            // protected so worker registration never rewrites or deletes it (Review W2A-R9 M1).
            let rejected_rank_keys: Vec<String> = meta
                .iter()
                .filter(|(rk, raw_v)| {
                    rk.starts_with("rank_deadlines_v1:")
                        && !validate_strict_rank_deadlines_json(raw_v, true)
                })
                .map(|(rk, _)| rk.clone())
                .collect();
            for rk in rejected_rank_keys {
                meta.remove(&rk);
                protected_meta_keys.insert(rk);
                latch_unattributable_meta(
                    &mut unattributable_legacy_safety,
                    &mut unclean_recovery_epoch,
                );
            }
            // Exclude EVERY protected key (including valid-vs-valid colliding destinations) from
            // runtime caches so neither side of an unresolved collision drives runtime freshness
            // (Review W2A-R10 M1).
            for pk in &protected_meta_keys {
                meta.remove(pk);
            }
            let already_migrated = meta.get("r10_json_migrated").map(String::as_str) == Some("1");
            let cleanup_pending = meta.get("r10_cleanup_pending").map(String::as_str) == Some("1");
            let saved_base = meta.get("r10_legacy_base").cloned().unwrap_or_default();
            let cur_base = legacy_json_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();

            // Guard 2 (Indep-H3, regardless of DB size): unmigrated DB + *.migrated archive -> refuse!
            if !already_migrated && !list_migrated_archives(legacy_parent)?.is_empty() {
                return Err(StoreError::fatal(
                    "migration archive (*.migrated) present alongside unmigrated/empty SQLite DB; refusing startup until latest router-state.db is restored",
                ));
            }

            if already_migrated {
                let raw_saved = meta.get("r10_migrated_manifest").ok_or_else(|| {
                    StoreError::fatal("migrated DB missing recorded migration manifest")
                })?;
                let saved_manifest: BTreeMap<String, ManifestEntry> =
                    serde_json::from_str(raw_saved).map_err(|e| {
                        StoreError::fatal(format!("corrupt r10_migrated_manifest: {e}"))
                    })?;
                let eff_base = if !saved_base.is_empty() {
                    saved_base
                } else {
                    infer_primary_base_from_manifest(&saved_manifest, &cur_base)?
                };
                if !meta.contains_key("r10_legacy_base") && !eff_base.is_empty() {
                    conn.set_meta("r10_legacy_base", &eff_base)?;
                }
                if !eff_base.is_empty() {
                    extra_bases = vec![eff_base.clone()];
                }
                manifest_now = scan_legacy_manifest(&legacy_json_path, &extra_bases)?;

                let staged_suffix = ".migrating-check";
                for (name, info) in &manifest_now {
                    let exp = if cleanup_pending && name.ends_with(staged_suffix) {
                        let orig = &name[..name.len() - staged_suffix.len()];
                        saved_manifest.get(orig)
                    } else {
                        saved_manifest.get(name)
                    };
                    if !info.matches_size_sha(exp) {
                        return Err(StoreError::fatal(format!(
                            "legacy R10 artifact {name:?} drifted after migration; refusing startup until reconciled"
                        )));
                    }
                }

                // Verify primary rollback archive ONLY when eff_base is in saved_manifest
                if !eff_base.is_empty() && saved_manifest.contains_key(&eff_base) {
                    let migrated_dst = legacy_parent.join(format!("{eff_base}.migrated"));
                    let exp_mig = saved_manifest.get(&eff_base);
                    if migrated_dst.exists() {
                        let cur_mig = fingerprint_file(&migrated_dst)?;
                        if !cur_mig.matches_size_sha(exp_mig) {
                            return Err(StoreError::fatal(format!(
                                "archived legacy R10 artifact {eff_base}.migrated drifted; refusing startup until reconciled"
                            )));
                        }
                    } else if !(cleanup_pending && manifest_now.contains_key(&eff_base)) {
                        return Err(StoreError::fatal(format!(
                            "archived legacy R10 artifact {eff_base}.migrated missing; refusing startup until reconciled"
                        )));
                    }
                }

                if !manifest_now.is_empty() || cleanup_pending {
                    post_commit_cleanup = Some((saved_manifest, eff_base));
                }
            } else {
                manifest_now = scan_legacy_manifest(&legacy_json_path, &extra_bases)?;
                if !manifest_now.is_empty() {
                    let base_j = cur_base;
                    let dirty_name = format!("{base_j}.dirty");
                    let has_dirty = manifest_now.contains_key(&dirty_name);
                    if has_dirty && !allow_r10_migration {
                        return Err(StoreError::fatal(format!(
                            "legacy R10 .dirty marker present ({dirty_name}); stop legacy writer and pass --migrate-from-r10 / ALLOW_R10_JSON_MIGRATION=1"
                        )));
                    }

                    let mut imported: BTreeMap<String, SafetyRecord> = BTreeMap::new();
                    let mut stored_epoch = false;
                    let mut gens: HashMap<String, u64> = HashMap::new();
                    if manifest_now.contains_key(&base_j) {
                        let (imp, ep, g) = parse_legacy_state_file(&legacy_json_path)?;
                        imported = imp;
                        stored_epoch = ep;
                        gens = g;
                    }

                    let guard_exact = format!("{base_j}.reset-guard");
                    let guard_pref = format!("{base_j}.reset-guard.");
                    for name in manifest_now.keys() {
                        if name == &guard_exact || name.starts_with(&guard_pref) {
                            let entries = parse_legacy_guard_file(&legacy_parent.join(name))?;
                            for (k, g_gen, rec) in entries {
                                if g_gen >= gens.get(&k).copied().unwrap_or(0) {
                                    let merged = SafetyRecord::merge_restrictive(
                                        imported.get(&k),
                                        &rec,
                                    );
                                    imported.insert(k, merged);
                                }
                            }
                        }
                    }

                    let imported_epoch = stored_epoch || has_dirty;
                    if has_dirty {
                        unclean_startup = true;
                        for v in imported.values_mut() {
                            v.uncertain_safety = true;
                            v.uncertain_tier_safety = true;
                        }
                    }

                    let mut existing_rows = conn.read_all_rows()?;
                    for (k, v) in &imported {
                        let target_key = if !k.as_bytes().contains(&0)
                            && k.rsplit_once('|').is_some_and(|(wid, url)| {
                                validate_persisted_worker_id(wid).is_ok()
                                    && crate::auth::canonical_endpoint_key(url).is_ok()
                            }) {
                            k.clone()
                        } else if let Some((_, url)) = k.rsplit_once('|') {
                            if let Ok(canon_url) = crate::auth::canonical_endpoint_key(url) {
                                format!("{}|{canon_url}", legacy_migrated_worker_id(k.as_bytes()))
                            } else {
                                if v.has_restrictive() || v.has_seen_authoritative_rdp_allow {
                                    unattributable_legacy_safety = Some(
                                        SafetyRecord::merge_restrictive(
                                            unattributable_legacy_safety.as_ref(),
                                            v,
                                        ),
                                    );
                                    unclean_recovery_epoch = true;
                                }
                                continue;
                            }
                        } else {
                            if v.has_restrictive() || v.has_seen_authoritative_rdp_allow {
                                unattributable_legacy_safety = Some(
                                    SafetyRecord::merge_restrictive(
                                        unattributable_legacy_safety.as_ref(),
                                        v,
                                    ),
                                );
                                unclean_recovery_epoch = true;
                            }
                            continue;
                        };
                        let merged = SafetyRecord::merge_restrictive(existing_rows.get(&target_key), v);
                        conn.upsert_row(&target_key, &merged)?;
                        existing_rows.insert(target_key, merged);
                    }
                    if has_dirty {
                        conn.exec(
                            "UPDATE worker_safety SET uncertain_safety = 1, uncertain_tier_safety = 1",
                        )?;
                    }
                    if imported_epoch {
                        unclean_recovery_epoch = true;
                        conn.set_meta("unclean_recovery_epoch", "1")?;
                    }
                    conn.set_meta("r10_json_migrated", "1")?;
                    conn.set_meta("r10_cleanup_pending", "1")?;
                    conn.set_meta("r10_legacy_base", &base_j)?;
                    let manifest_json = serde_json::to_string(&manifest_now).map_err(|e| {
                        StoreError::fatal(format!("failed serializing manifest: {e}"))
                    })?;
                    conn.set_meta("r10_migrated_manifest", &manifest_json)?;
                    post_commit_cleanup = Some((manifest_now.clone(), base_j));
                }
            }

            // Atomically migrate legacy `worker_safety` rows whose worker ID is empty/whitespace
            // or contains embedded NUL bytes onto a valid deterministic migrated ID for their
            // canonical endpoint (preserving every restrictive latch), and fail-closed latch any
            // unattributable malformed row without deleting it (Review Code R36 H1 + H2).
            let raw_safety_rows = conn.read_all_rows_raw()?;
            let mut canonical_rows: HashMap<String, SafetyRecord> = HashMap::new();
            let mut legacy_safety_migrations: Vec<(i64, String, SafetyRecord)> = Vec::new();
            for row in raw_safety_rows {
                let valid_key = row.k_type == SQLITE_TEXT
                    && row.k_text.as_deref().is_some_and(|k| {
                        !k.as_bytes().contains(&0)
                            && k.rsplit_once('|').is_some_and(|(wid, url)| {
                                validate_persisted_worker_id(wid).is_ok()
                                    && crate::auth::canonical_endpoint_key(url).is_ok()
                            })
                    });
                if valid_key {
                    let k = row.k_text.unwrap();
                    let rec = row.rec?;
                    canonical_rows.insert(k, rec);
                    continue;
                }
                if row.k_type == SQLITE_TEXT {
                    if let Some(ref k) = row.k_text {
                        if let Some((_, raw_url)) = k.rsplit_once('|') {
                            if let Ok(canon_url) = crate::auth::canonical_endpoint_key(raw_url) {
                                let rec = row.rec?;
                                let migrated_key = format!(
                                    "{}|{canon_url}",
                                    legacy_migrated_worker_id(k.as_bytes())
                                );
                                legacy_safety_migrations.push((row.rowid, migrated_key, rec));
                                continue;
                            }
                        }
                    }
                }
                let rec = match row.rec {
                    Ok(r) => r,
                    Err(_) => SafetyRecord {
                        maint: true,
                        zero_capacity_latched: true,
                        uncertain_safety: true,
                        uncertain_tier_safety: true,
                        has_seen_authoritative_rdp_allow: false,
                        last_confirmed_rdp_tiers: Vec::new(),
                    },
                };
                if rec.has_restrictive() || rec.has_seen_authoritative_rdp_allow {
                    unattributable_legacy_safety = Some(SafetyRecord::merge_restrictive(
                        unattributable_legacy_safety.as_ref(),
                        &rec,
                    ));
                    unclean_recovery_epoch = true;
                }
            }
            for (old_rowid, migrated_key, rec) in legacy_safety_migrations {
                let merged =
                    SafetyRecord::merge_restrictive(canonical_rows.get(&migrated_key), &rec);
                conn.upsert_row(&migrated_key, &merged)?;
                conn.delete_worker_safety_by_rowid(old_rowid)?;
                canonical_rows.insert(migrated_key, merged);
            }

            // Crash recovery for unconfirmed Stage B latch clearances (Review Code R31 H1):
            // if a previous run crashed after committing a latch-clearing Stage B transaction but
            // before confirming/deleting its `stageb_restore_v1:<key>` pre-image, replay the exact
            // pre-image restrictively onto `worker_safety` BEFORE applying `active_run=1` uncertainty.
            let mut stageb_restore_keys: Vec<String> = meta
                .keys()
                .filter(|k| k.starts_with("stageb_restore_v1:"))
                .cloned()
                .collect();
            stageb_restore_keys.sort();
            if !stageb_restore_keys.is_empty() {
                let mut cur_rows = conn.read_all_rows()?;
                for mk in stageb_restore_keys {
                    if let Some(raw) = meta.remove(&mk) {
                        let entries = parse_stageb_restore_preimages_startup(&mk, &raw)?;
                        for (pk, pre_rec) in entries {
                            let merged = SafetyRecord::merge_restrictive(cur_rows.get(&pk), &pre_rec);
                            conn.upsert_row(&pk, &merged)?;
                            cur_rows.insert(pk, merged);
                        }
                    }
                    conn.delete_meta(&mk)?;
                }
            }

            // Persist immutable 128-bit CSPRNG store identity once via INSERT OR IGNORE (Rev 66 §1.3).
            conn.insert_or_ignore_meta(STORE_INSTANCE_ID_META_KEY, &fresh_store_id_cand)?;
            resolved_store_id = conn
                .get_meta(STORE_INSTANCE_ID_META_KEY)?
                .filter(|s| is_valid_hex_32(s))
                .ok_or_else(|| {
                    StoreError::fatal("corrupt or missing store_instance_id_v1 in safety store")
                })?;
            if let Some(expected_id) = require_existing_safety_store_id {
                if resolved_store_id != expected_id {
                    return Err(StoreError::fatal(format!(
                        "safety_store_id mismatch inside tx: expected {expected_id}, got {resolved_store_id}"
                    )));
                }
            }
            let parsed_epochs = parse_and_validate_safety_epochs(&meta)?;
            let _ = DurableAdmissionInventory::from_verified_snapshot(
                &meta,
                parsed_epochs.inventory_epoch,
            )?;
            resolved_inventory_epoch = parsed_epochs.inventory_epoch;
            resolved_unclean_crash_epoch = parsed_epochs.unclean_crash_epoch;
            resolved_unclean_reconciled_epoch = parsed_epochs.unclean_coverage_reconciled_epoch;

            let mut bump_unclean_crash_epoch = false;
            if meta.get("active_run").map(String::as_str) == Some("1") {
                unclean_startup = true;
                unclean_recovery_epoch = true;
                bump_unclean_crash_epoch = true;
                conn.exec(
                    "UPDATE worker_safety SET uncertain_safety = 1, uncertain_tier_safety = 1",
                )?;
                conn.set_meta("unclean_recovery_epoch", "1")?;
            } else if meta.get("unclean_recovery_epoch").map(String::as_str) == Some("1") {
                unclean_recovery_epoch = true;
            }

            if start_uncertain {
                unclean_recovery_epoch = true;
                bump_unclean_crash_epoch = true;
                conn.exec(
                    "UPDATE worker_safety SET uncertain_safety = 1, uncertain_tier_safety = 1",
                )?;
                conn.set_meta("unclean_recovery_epoch", "1")?;
            }
            if bump_unclean_crash_epoch {
                resolved_unclean_crash_epoch = resolved_unclean_crash_epoch.saturating_add(1);
                conn.set_meta(
                    UNCLEAN_CRASH_EPOCH_META_KEY,
                    &resolved_unclean_crash_epoch.to_string(),
                )?;
            } else if unclean_recovery_epoch && resolved_unclean_crash_epoch == 0 {
                resolved_unclean_crash_epoch = 1;
                conn.set_meta(UNCLEAN_CRASH_EPOCH_META_KEY, "1")?;
            }
            if let Some(ref mut unattr) = unattributable_legacy_safety {
                if unclean_startup || start_uncertain {
                    unattr.uncertain_safety = true;
                    unattr.uncertain_tier_safety = true;
                }
                *unattr = unattr.normalized();
                unclean_recovery_epoch = true;
                conn.set_meta("unclean_recovery_epoch", "1")?;
                // Persist the unattributable restrictive aggregate in SQLite `meta` inside the
                // same startup/migration transaction so R10 JSON archival + restart can NEVER lose
                // the original maint/zero_capacity/tier restriction (Review W2A-R1 H2).
                let unattr_json = serde_json::to_string(unattr).map_err(|e| {
                    StoreError::fatal(format!(
                        "failed serializing {UNATTRIBUTABLE_LEGACY_META_KEY}: {e}"
                    ))
                })?;
                conn.set_meta(UNATTRIBUTABLE_LEGACY_META_KEY, &unattr_json)?;
            }

            conn.set_meta("active_run", "1")?;
            let rows = conn.read_all_rows()?;
            // Preserve cross-boot v2 provenance for EVERY canonical endpoint inside the startup
            // SQLite tx so a subsequent v1 probe overwriting `rank_deadlines_v1` followed by an
            // immediate crash before `credit_debt_v1` flushes can never erase cross-boot v2
            // provenance (Review Code R14 H1 + R15 H1).
            let mut sorted_meta_keys: Vec<String> = meta
                .keys()
                .filter(|k| k.starts_with("rank_deadlines_v1:"))
                .cloned()
                .collect();
            sorted_meta_keys.sort();
            for mk in sorted_meta_keys {
                let Some(rest) = mk.strip_prefix("rank_deadlines_v1:") else { continue };
                let Some((_, raw_url)) = rest.rsplit_once('|') else { continue };
                let Some(raw) = meta.get(&mk) else { continue };
                let had_v2 = rank_deadlines_json_has_v2(raw);
                if !had_v2 {
                    continue;
                }
                if let Ok(canon_url) = crate::auth::canonical_endpoint_key(raw_url) {
                    v2_provenance_canon_urls.insert(canon_url);
                }
            }
            for canon_url in v2_provenance_canon_urls {
                let dk = crate::engine::credit_debt_meta_key(&canon_url);
                // Check raw destination occupancy & protection BEFORE synthesizing a debt row so
                // a rejected BLOB-valued or BLOB-keyed credit-debt row is NEVER overwritten with
                // an empty ledger (Review W2A-final M2).
                if protected_meta_keys.contains(&dk)
                    || (all_existing_meta_keys.contains(&dk) && !meta.contains_key(&dk))
                {
                    protected_meta_keys.insert(dk);
                    continue;
                }
                let mut root = match meta.get(&dk) {
                    Some(s) => match serde_json::from_str::<serde_json::Map<String, Value>>(s) {
                        Ok(map) => map,
                        Err(_) => {
                            protected_meta_keys.insert(dk);
                            continue;
                        }
                    },
                    None => serde_json::Map::new(),
                };
                if root.get("ever_seen_v2").and_then(Value::as_bool) != Some(true)
                    || root.get("pure_legacy").and_then(Value::as_bool) == Some(true)
                {
                    root.insert("ever_seen_v2".to_string(), Value::Bool(true));
                    root.insert("pure_legacy".to_string(), Value::Bool(false));
                    root.entry("fenced".to_string()).or_insert(Value::Bool(false));
                    root.entry("pending".to_string()).or_insert_with(|| Value::Array(Vec::new()));
                    let updated = Value::Object(root).to_string();
                    if meta.contains_key(&dk) {
                        conn.set_meta(&dk, &updated)?;
                    } else {
                        conn.insert_meta_no_replace(&dk, &updated)?;
                        all_existing_meta_keys.insert(dk.clone());
                    }
                    meta.insert(dk, updated);
                }
            }
            let manifest_check = scan_legacy_manifest(&legacy_json_path, &extra_bases)?;
            if manifest_check != manifest_now {
                return Err(StoreError::fatal(
                    "legacy R10 source files changed before migration COMMIT; aborting and rolling back",
                ));
            }
            let rank_meta: HashMap<String, String> = meta
                .into_iter()
                .filter(|(k, _)| {
                    k.starts_with("rank_deadlines_v1:")
                        || k.starts_with("credit_debt_v1:")
                        || k.starts_with("causal_fence_v1:")
                        || k.starts_with(WORKER_EXT_PREFIX)
                        || k.starts_with(STOP_FENCE_PREFIX)
                        || k.starts_with(ADMIT_OP_RESERVATION_PREFIX)
                        || k.starts_with(ADMIT_COMMIT_RECEIPT_PREFIX)
                        || k == STORE_INSTANCE_ID_META_KEY
                        || k == STORE_INIT_OP_ID_META_KEY
                        || k == INVENTORY_EPOCH_META_KEY
                        || k == UNCLEAN_CRASH_EPOCH_META_KEY
                        || k == UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY
                })
                .collect();
            conn.commit()?;
            Ok((rows, rank_meta))
        })();

        let (loaded_rows, loaded_meta_blobs) = match loaded {
            Ok(r) => r,
            Err(e) => {
                if conn.in_transaction {
                    let _ = conn.rollback();
                }
                return Err(e);
            }
        };

        {
            let mut w = records_cache.write().unwrap();
            *w = loaded_rows.clone();
        }
        {
            let mut mw = meta_blobs_cache.write().unwrap();
            *mw = loaded_meta_blobs.clone();
        }

        // Unconditional post-COMMIT drift check BEFORE cleanup or serving
        let manifest_after = scan_legacy_manifest(&legacy_json_path, &extra_bases)?;
        if manifest_after != manifest_now {
            return Err(StoreError::fatal(
                "legacy R10 source files drifted after migration COMMIT; preserving files and refusing startup until reconciled",
            ));
        }

        if let Some((saved_manifest_c, eff_base_c)) = post_commit_cleanup {
            cleanup_migrated_legacy_artifacts(&legacy_json_path, &saved_manifest_c, &eff_base_c)?;
            let verify_bases = if eff_base_c.is_empty() {
                Vec::new()
            } else {
                vec![eff_base_c.clone()]
            };

            let verify_cleanup_clean = || -> Result<(), StoreError> {
                if !eff_base_c.is_empty() && saved_manifest_c.contains_key(&eff_base_c) {
                    let mig_p = legacy_parent.join(format!("{eff_base_c}.migrated"));
                    if !mig_p.exists() {
                        return Err(StoreError::fatal(format!(
                            "archived legacy R10 artifact {eff_base_c}.migrated missing before commit"
                        )));
                    }
                    let cur_p = fingerprint_file(&mig_p)?;
                    if !cur_p.matches_size_sha(saved_manifest_c.get(&eff_base_c)) {
                        return Err(StoreError::fatal(format!(
                            "archived legacy R10 artifact {eff_base_c}.migrated drifted before commit"
                        )));
                    }
                }
                let late_rem = scan_legacy_manifest(&legacy_json_path, &verify_bases)?;
                if !late_rem.is_empty() {
                    let keys: Vec<_> = late_rem.keys().cloned().collect();
                    return Err(StoreError::fatal(format!(
                        "legacy R10 artifacts appeared before cleanup completion ({keys:?}); refusing startup"
                    )));
                }
                Ok(())
            };

            conn.begin_immediate()?;
            let stage2_res = (|| -> Result<(), StoreError> {
                verify_cleanup_clean()?;
                conn.set_meta("r10_cleanup_pending", "0")?;
                conn.commit()?;
                Ok(())
            })();
            if let Err(e) = stage2_res {
                if conn.in_transaction {
                    let _ = conn.rollback();
                }
                return Err(e);
            }

            if let Err(e) = verify_cleanup_clean() {
                if conn.begin_immediate().is_ok() {
                    let _ = conn.set_meta("r10_cleanup_pending", "1");
                    let _ = conn.commit();
                    if conn.in_transaction {
                        let _ = conn.rollback();
                    }
                }
                return Err(e);
            }
        }

        Ok((
            Self {
                db_path,
                expected_store_instance_id: resolved_store_id.clone(),
                expected_db_identity,
                lock_file: Some(lock_file),
                conn: Some(conn),
                records_cache,
                meta_blobs_cache,
                local_records: loaded_rows,
                local_meta_blobs: loaded_meta_blobs,
                local_meta_revs: HashMap::new(),
                pending_restrictive: HashMap::new(),
                unresolved_keys: HashSet::new(),
                unattributable_legacy_safety: unattributable_legacy_safety.clone(),
                protected_meta_keys,
                dirty: false,
                dirty_flag,
            },
            unclean_startup,
            unclean_recovery_epoch,
            unattributable_legacy_safety,
            causal_unattributable_corrupt,
            resolved_store_id,
            resolved_inventory_epoch,
            resolved_unclean_crash_epoch,
            resolved_unclean_reconciled_epoch,
        ))
    }

    fn ensure_conn(&mut self) -> Result<&mut SqliteConn, StoreError> {
        if self.conn.is_none() {
            // Reconnection after `discard_conn` MUST fail closed: NEVER pass `SQLITE_OPEN_CREATE`,
            // bind an O_NOFOLLOW verification fd across `sqlite3_open_v2(..., SQLITE_OPEN_NOFOLLOW)`
            // against `self.expected_db_identity` BEFORE any mutating PRAGMA, and verify exact
            // `store_instance_id_v1` equality before allowing any read or write.
            let (conn, _post_id) = open_verified_sqlite_connection(
                &self.db_path,
                SqliteOpenMode::ExistingReadWrite,
                Some(self.expected_db_identity),
                "safety store reconnect refused",
            )
            .map_err(|e| {
                self.set_dirty(true);
                StoreError::runtime(e.message)
            })?;
            let actual_id = conn.get_meta(STORE_INSTANCE_ID_META_KEY).map_err(|e| {
                self.set_dirty(true);
                StoreError::runtime(format!(
                    "safety store reconnect failed reading {STORE_INSTANCE_ID_META_KEY}: {e}"
                ))
            })?;
            if actual_id.as_deref() != Some(self.expected_store_instance_id.as_str()) {
                self.set_dirty(true);
                return Err(StoreError::runtime(format!(
                    "safety store reconnect refused: store_instance_id mismatch (expected {}, got {:?})",
                    self.expected_store_instance_id, actual_id
                )));
            }
            self.conn = Some(conn);
        }
        Ok(self.conn.as_mut().unwrap())
    }

    fn discard_conn(&mut self) {
        self.conn = None;
    }

    fn exec_upsert_tx(
        &mut self,
        staged: &mut HashMap<String, SafetyRecord>,
        meta_blob: Option<&(String, String)>,
        extra_meta_set: Option<&(String, String)>,
        extra_meta_batch: &[(String, u64, String)],
        extra_meta_dels: &[String],
        deadline_mono: Option<f64>,
        reject_stageb_for_canon: Option<&str>,
        merge_and_delete_restore_key: Option<&str>,
    ) -> Result<bool, StoreError> {
        self.ensure_conn()?;
        let mut in_commit = false;
        let mut deleted_restore_marker = false;
        let res = (|| -> Result<(), StoreError> {
            let conn = self.conn.as_mut().unwrap();
            if let Some(dl) = deadline_mono {
                let rem_s = dl - crate::engine::monotonic_now();
                if rem_s <= 0.0 {
                    return Err(StoreError::runtime(
                        "staged clearance expired before sqlite commit",
                    ));
                }
                let rem_ms = (rem_s * 1000.0).ceil().clamp(1.0, 5000.0) as i32;
                let _ = conn.set_busy_timeout_ms(rem_ms);
                // Use BEGIN EXCLUSIVE in DELETE journal mode so no concurrent reader can block
                // COMMIT past `deadline_mono` after the deadline check succeeds (Review Code R31 H1).
                conn.begin_exclusive()?;
                if crate::engine::monotonic_now() > dl {
                    return Err(StoreError::runtime(
                        "staged clearance expired before sqlite commit",
                    ));
                }
            } else {
                conn.begin_immediate()?;
            }
            // Authoritative in-transaction disk endpoint check so neither stale in-memory caches
            // nor cross-ID same-endpoint re-registrations can ever bypass an unresolved
            // `stageb_restore_v1:*` marker on disk (Review Code R33 H1 + R34 H1).
            if let Some(canon) = reject_stageb_for_canon {
                if conn.has_stageb_restore_for_endpoint(canon)? {
                    return Err(StoreError::runtime(
                        "pending unconfirmed stageb_restore_v1 exists on disk for endpoint; refusing new Stage B clearance",
                    ));
                }
            }
            if let Some(rk) = merge_and_delete_restore_key {
                if let Some(raw) = conn.get_meta(rk)? {
                    let preimages = parse_stageb_restore_preimages(rk, &raw).map_err(|e| {
                        StoreError::runtime(format!(
                            "corrupt {rk} pre-image on disk (preserving marker and rolling back): {e}"
                        ))
                    })?;
                    let disk_rows = conn.read_all_rows()?;
                    for (pk, pre_rec) in preimages {
                        let base = staged
                            .get(&pk)
                            .or_else(|| disk_rows.get(&pk))
                            .or_else(|| self.local_records.get(&pk));
                        let merged = SafetyRecord::merge_restrictive(base, &pre_rec.normalized());
                        staged.insert(pk, merged);
                    }
                    deleted_restore_marker = true;
                }
            }
            for (pk, val) in staged.iter() {
                conn.upsert_row(pk, val)?;
            }
            if let Some((mk, mv)) = meta_blob {
                conn.set_meta(mk, mv)?;
            }
            if let Some((ek, ev)) = extra_meta_set {
                conn.set_meta(ek, ev)?;
            }
            for (bk, _, bv) in extra_meta_batch {
                conn.set_meta(bk, bv)?;
            }
            for dk in extra_meta_dels {
                conn.delete_meta(dk)?;
            }
            if deleted_restore_marker {
                if let Some(rk) = merge_and_delete_restore_key {
                    conn.delete_meta(rk)?;
                }
            }
            in_commit = true;
            conn.commit()?;
            Ok(())
        })();
        if deadline_mono.is_some() {
            if let Some(conn) = self.conn.as_mut() {
                let _ = conn.set_busy_timeout_ms(5000);
            }
        }

        if let Err(err) = res {
            if in_commit {
                self.discard_conn();
                self.unresolved_keys.extend(staged.keys().cloned());
                self.set_dirty(true);
            } else if let Some(conn) = self.conn.as_mut() {
                if conn.in_transaction && conn.rollback().is_err() {
                    self.discard_conn();
                    self.unresolved_keys.extend(staged.keys().cloned());
                    self.set_dirty(true);
                }
            }
            return Err(err);
        }
        Ok(deleted_restore_marker)
    }

    fn handle_put_record(
        &mut self,
        worker_id: &str,
        url: &str,
        rec: SafetyRecord,
        meta_blob: Option<(String, String)>,
        extra_meta_blobs: Vec<(String, String)>,
        alias_clear: Option<AliasLatchClear>,
        alias_restore: Option<Vec<(String, SafetyRecord)>>,
    ) -> Result<(), StoreError> {
        let key = worker_safety_key(worker_id, url);
        // Never overwrite a startup-rejected or colliding rank_deadlines_v1 row on worker
        // registration or probes (Review W2A-R9 M1).
        let meta_blob = meta_blob.filter(|(mk, _)| !self.protected_meta_keys.contains(mk));
        let extra_meta_blobs: Vec<(String, String)> = extra_meta_blobs
            .into_iter()
            .filter(|(mk, _)| !self.protected_meta_keys.contains(mk))
            .collect();
        let mut norm = rec.normalized();
        let restore_key = format!("stageb_restore_v1:{key}");

        // Collect any historical alias rows sharing the same canonical physical endpoint whose
        // proved-cleared latches must be updated atomically inside THIS SQLite transaction (R29 M1),
        // or restored atomically on post-commit Stage B veto (R30 M1 + R32 H1 + R33 H1).
        let mut alias_updates: Vec<(String, SafetyRecord, SafetyRecord)> = Vec::new();
        let deadline_mono = alias_clear.and_then(|c| c.deadline_mono);
        let is_alias_restore = alias_restore.is_some();
        if !is_alias_restore && alias_clear.is_some() && self.local_meta_blobs.contains_key(&restore_key) {
            return Err(StoreError::runtime(
                "pending unconfirmed stageb_restore_v1 pre-image must be resolved before new Stage B clearance",
            ));
        }
        if let Some(restores) = alias_restore {
            let mut merged_restores: BTreeMap<String, SafetyRecord> = BTreeMap::new();
            for (ak, prev) in restores {
                if ak == key {
                    norm = SafetyRecord::merge_restrictive(Some(&norm), &prev.normalized());
                } else {
                    merged_restores
                        .entry(ak)
                        .and_modify(|cur| {
                            *cur = SafetyRecord::merge_restrictive(Some(cur), &prev.normalized());
                        })
                        .or_insert_with(|| prev.normalized());
                }
            }
            for (ak, prev) in merged_restores {
                let merged = SafetyRecord::merge_restrictive(
                    self.local_records.get(&ak),
                    &prev.normalized(),
                );
                let existing = self.local_records.get(&ak).cloned().unwrap_or_default();
                if merged != existing || merged.has_restrictive() {
                    alias_updates.push((ak, merged.clone(), merged));
                }
            }
        } else if let Some(clear) = alias_clear.filter(|c| c.any()) {
            let target_canon = crate::auth::canonical_endpoint_key(url)
                .unwrap_or_else(|_| url.to_string());
            let mut alias_keys: Vec<String> = self
                .local_records
                .keys()
                .chain(self.pending_restrictive.keys())
                .filter(|pk| {
                    *pk != &key
                        && pk.rsplit_once('|').is_some_and(|(_, p_url)| {
                            crate::auth::canonical_endpoint_key(p_url)
                                .unwrap_or_else(|_| p_url.to_string())
                                == target_canon
                        })
                })
                .cloned()
                .collect();
            alias_keys.sort();
            alias_keys.dedup();
            for ak in alias_keys {
                let existing = SafetyRecord::merge_restrictive(
                    self.local_records.get(&ak),
                    self.pending_restrictive
                        .get(&ak)
                        .or_else(|| self.local_records.get(&ak))
                        .unwrap_or(&SafetyRecord::default()),
                );
                let mut next = existing.clone();
                if clear.maint {
                    next.maint = false;
                }
                if clear.zero_capacity_latched {
                    next.zero_capacity_latched = false;
                }
                if clear.uncertain_safety {
                    next.uncertain_safety = false;
                }
                if clear.uncertain_tier_safety {
                    next.uncertain_tier_safety = false;
                }
                let next = next.normalized();
                if next != existing {
                    alias_updates.push((ak, existing, next));
                }
            }
        }

        let mut extra_meta_set: Option<(String, String)> = None;
        let extra_meta_dels: Vec<String> = Vec::new();
        if !is_alias_restore && alias_clear.is_some() {
            if self.unattributable_legacy_safety.is_some() {
                return Err(StoreError::runtime(
                    "unattributable legacy safety row present on disk; refusing Stage B clearance",
                ));
            }
            let prev_self = match (self.local_records.get(&key), self.pending_restrictive.get(&key))
            {
                (None, None) => None,
                (l, Some(p)) => Some(SafetyRecord::merge_restrictive(l, p)),
                (Some(l), None) => Some(l.clone()),
            };
            let self_clearing_latch = prev_self.as_ref().is_some_and(|p| {
                (p.maint && !norm.maint) || (p.zero_capacity_latched && !norm.zero_capacity_latched)
            });
            if self_clearing_latch || !alias_updates.is_empty() {
                let mut preimages: Vec<(String, SafetyRecord)> = Vec::new();
                if let Some(p) = prev_self {
                    if self_clearing_latch {
                        preimages.push((key.clone(), p.normalized()));
                    }
                }
                for (ak, existing, _) in &alias_updates {
                    preimages.push((ak.clone(), existing.normalized()));
                }
                // Belt-and-suspenders guard (Review Code R36 H1): refuse writing any
                // `stageb_restore_v1:` payload that `parse_stageb_restore_preimages` would reject!
                validate_stageb_restore_preimages(&restore_key, &preimages)
                    .map_err(|e| StoreError::runtime(format!("refusing Stage B clearance: {e}")))?;
                let payload = serde_json::to_string(&preimages).map_err(|e| {
                    StoreError::runtime(format!("failed serializing stageb_restore_v1 preimages: {e}"))
                })?;
                extra_meta_set = Some((restore_key.clone(), payload));
            }
        }

        let meta_unchanged = meta_blob
            .as_ref()
            .map_or(true, |(mk, mv)| self.local_meta_blobs.get(mk) == Some(mv))
            && extra_meta_blobs
                .iter()
                .all(|(mk, mv)| self.local_meta_blobs.get(mk) == Some(mv));
        // Zero-write fast path: still verifies via a read-only SQLite `SELECT` (zero disk writes)
        // when `alias_clear.is_some()` that no `stageb_restore_v1:*` marker exists on disk for
        // THIS canonical endpoint under ANY worker ID before allowing Stage B clearance (R34 H1).
        let target_canon_for_guard =
            crate::auth::canonical_endpoint_key(url).unwrap_or_else(|_| url.to_string());
        if !is_alias_restore
            && !self.unresolved_keys.contains(&key)
            && self.pending_restrictive.is_empty()
            && !self.dirty
            && self.local_records.get(&key) == Some(&norm)
            && meta_unchanged
            && alias_updates.is_empty()
            && extra_meta_set.is_none()
            && extra_meta_dels.is_empty()
        {
            if alias_clear.is_some()
                && self
                    .ensure_conn()?
                    .has_stageb_restore_for_endpoint(&target_canon_for_guard)?
            {
                return Err(StoreError::runtime(
                    "pending unconfirmed stageb_restore_v1 exists on disk for endpoint; refusing Stage B clearance",
                ));
            }
            return Ok(());
        }

        if let Some(dl) = deadline_mono {
            if crate::engine::monotonic_now() > dl {
                return Err(StoreError::runtime(
                    "staged clearance expired before sqlite commit",
                ));
            }
        }

        if norm.has_restrictive() {
            let merged =
                SafetyRecord::merge_restrictive(self.pending_restrictive.get(&key), &norm);
            self.pending_restrictive.insert(key.clone(), merged);
            self.set_dirty(true);
        }

        let mut staged: HashMap<String, SafetyRecord> = HashMap::new();
        staged.insert(key.clone(), norm);
        for (ak, existing, next) in alias_updates {
            let keep = SafetyRecord::merge_restrictive(self.pending_restrictive.get(&ak), &existing);
            self.pending_restrictive.insert(ak.clone(), keep);
            self.set_dirty(true);
            staged.insert(ak, next);
        }
        for (pk, pv) in &self.pending_restrictive {
            if !staged.contains_key(pk) {
                staged.insert(
                    pk.clone(),
                    SafetyRecord::merge_restrictive(self.local_records.get(pk), pv),
                );
            }
        }

        let reject_stageb_for_canon =
            (!is_alias_restore && alias_clear.is_some()).then_some(target_canon_for_guard.as_str());
        let merge_and_del_restore = is_alias_restore.then_some(restore_key.as_str());
        let extra_meta_batch: Vec<(String, u64, String)> = extra_meta_blobs
            .iter()
            .map(|(k, v)| (k.clone(), 0u64, v.clone()))
            .collect();
        let deleted_restore_marker = self.exec_upsert_tx(
            &mut staged,
            meta_blob.as_ref(),
            extra_meta_set.as_ref(),
            &extra_meta_batch,
            &extra_meta_dels,
            deadline_mono,
            reject_stageb_for_canon,
            merge_and_del_restore,
        )?;

        {
            let mut cache = self.records_cache.write().unwrap();
            for (pk, val) in staged {
                self.local_records.insert(pk.clone(), val.clone());
                cache.insert(pk.clone(), val);
                self.pending_restrictive.remove(&pk);
                self.unresolved_keys.remove(&pk);
            }
        }
        if let Some((mk, mv)) = meta_blob {
            self.local_meta_blobs.insert(mk.clone(), mv.clone());
            self.meta_blobs_cache.write().unwrap().insert(mk, mv);
        }
        if !extra_meta_blobs.is_empty() {
            let mut mcache = self.meta_blobs_cache.write().unwrap();
            for (ek, ev) in extra_meta_blobs {
                self.local_meta_blobs.insert(ek.clone(), ev.clone());
                mcache.insert(ek, ev);
            }
        }
        if let Some((ek, ev)) = extra_meta_set {
            self.local_meta_blobs.insert(ek.clone(), ev.clone());
            self.meta_blobs_cache.write().unwrap().insert(ek, ev);
        }
        if !extra_meta_dels.is_empty() || deleted_restore_marker {
            let mut mcache = self.meta_blobs_cache.write().unwrap();
            for dk in extra_meta_dels {
                self.local_meta_blobs.remove(&dk);
                mcache.remove(&dk);
            }
            if deleted_restore_marker {
                self.local_meta_blobs.remove(&restore_key);
                mcache.remove(&restore_key);
            }
        }
        self.set_dirty(!self.pending_restrictive.is_empty() || !self.unresolved_keys.is_empty());
        Ok(())
    }

    fn handle_delete_meta_blob(&mut self, key: String) -> Result<(), StoreError> {
        if self.protected_meta_keys.contains(&key) {
            return Ok(());
        }
        if !self.dirty && !self.local_meta_blobs.contains_key(&key) {
            return Ok(());
        }
        let conn = self.ensure_conn()?;
        conn.begin_immediate()?;
        if let Err(e) = conn.delete_meta(&key).and_then(|_| conn.commit()) {
            let _ = conn.rollback();
            return Err(e);
        }
        self.local_meta_revs.remove(&key);
        self.local_meta_blobs.remove(&key);
        self.meta_blobs_cache.write().unwrap().remove(&key);
        Ok(())
    }

    fn handle_exec_atomic_ops(
        &mut self,
        ops: Vec<AtomicStoreOp>,
        inventory_epoch_atom: &Arc<AtomicU64>,
        inventory_epoch_dirty: &Arc<AtomicBool>,
        unclean_reconciled_epoch_atom: &Arc<AtomicU64>,
        ambiguous_fault: &std::sync::atomic::AtomicU8,
        ambiguous_skip: &AtomicUsize,
    ) -> Result<(), StoreError> {
        if ops.is_empty() {
            return Ok(());
        }
        validate_atomic_batch_admission_cas_isolation(&ops)?;
        self.ensure_conn()?;
        let mut staged_records: HashMap<String, SafetyRecord> = HashMap::new();
        let mut staged_meta_ops: Vec<(String, Option<String>)> = Vec::new();
        let mut touched_cas_ops: Vec<PostBatchCasExpectation> = Vec::new();
        let mut next_inv_epoch: Option<u64> = None;
        let mut next_reconciled_epoch: Option<u64> = None;
        let mut in_commit = false;

        let tx_res = (|| -> Result<(), StoreError> {
            let conn = self.conn.as_mut().unwrap();
            conn.begin_immediate()?;
            for op in ops {
                match op {
                    AtomicStoreOp::UpsertSafety { worker_id, url, rec } => {
                        let k = worker_safety_key(&worker_id, &url);
                        let norm = rec.normalized();
                        conn.upsert_row(&k, &norm)?;
                        staged_records.insert(k, norm);
                    }
                    AtomicStoreOp::SetMeta { key, val } => {
                        if self.protected_meta_keys.contains(&key) {
                            return Err(StoreError::runtime(format!("protected_meta_key:{key}")));
                        }
                        conn.set_meta(&key, &val)?;
                        staged_meta_ops.push((key, Some(val)));
                    }
                    AtomicStoreOp::UpdateWorkerExtIfCommittedEpoch {
                        key,
                        expected_committed_reg_epoch,
                        val,
                    } => {
                        if self.protected_meta_keys.contains(&key) {
                            return Err(StoreError::runtime(format!("protected_meta_key:{key}")));
                        }
                        match conn.get_meta(&key)? {
                            Some(existing_raw) => {
                                let (_, _, existing) =
                                    parse_and_validate_worker_ext_row(&key, &existing_raw)
                                        .map_err(|e| {
                                            StoreError::runtime(format!(
                                                "worker_ext_cas_corrupt:{key}:{}",
                                                e.message
                                            ))
                                        })?;
                                if !existing.committed_registered
                                    || existing.committed_reg_epoch != expected_committed_reg_epoch
                                {
                                    return Err(StoreError::runtime(format!(
                                        "worker_ext_cas_mismatch:{key}:committed={},epoch={},expected={expected_committed_reg_epoch}",
                                        existing.committed_registered,
                                        existing.committed_reg_epoch
                                    )));
                                }
                            }
                            None => {
                                if expected_committed_reg_epoch != 0 {
                                    return Err(StoreError::runtime(format!(
                                        "worker_ext_cas_mismatch:{key}:missing,expected={expected_committed_reg_epoch}"
                                    )));
                                }
                            }
                        }
                        conn.set_meta(&key, &val)?;
                        staged_meta_ops.push((key, Some(val)));
                    }
                    AtomicStoreOp::InsertMetaAbsentOnly { key, val } => {
                        if self.protected_meta_keys.contains(&key) {
                            return Err(StoreError::runtime(format!("protected_meta_key:{key}")));
                        }
                        if conn.get_meta(&key)?.is_some() {
                            return Err(StoreError::runtime("admit_op_id_already_used"));
                        }
                        conn.insert_meta_no_replace(&key, &val)?;
                        staged_meta_ops.push((key, Some(val)));
                    }
                    AtomicStoreOp::InsertMetaImmutableOrIdentical { key, val } => {
                        if self.protected_meta_keys.contains(&key) {
                            return Err(StoreError::runtime(format!("protected_meta_key:{key}")));
                        }
                        if let Some(existing) = conn.get_meta(&key)? {
                            if existing != val {
                                return Err(StoreError::runtime("immutable_meta_conflict"));
                            }
                        } else {
                            conn.insert_meta_no_replace(&key, &val)?;
                        }
                        staged_meta_ops.push((key, Some(val)));
                    }
                    AtomicStoreOp::InsertMetaOrIgnore { key, val } => {
                        if self.protected_meta_keys.contains(&key) {
                            return Err(StoreError::runtime(format!("protected_meta_key:{key}")));
                        }
                        let existing = conn.get_meta(&key)?;
                        if existing.is_none() {
                            conn.insert_or_ignore_meta(&key, &val)?;
                            staged_meta_ops.push((key, Some(val)));
                        }
                    }
                    AtomicStoreOp::DeleteMeta { key } => {
                        if !self.protected_meta_keys.contains(&key) {
                            conn.delete_meta(&key)?;
                            staged_meta_ops.push((key, None));
                        }
                    }
                    AtomicStoreOp::ClearPendingAdmitWhere { op_id, router_run_id } => {
                        // Scan live SQLite meta rows inside this transaction so conditional clear
                        // is atomic against disk truth (Rev 66 §1.3).
                        let all_meta = conn.read_meta_rows_raw()?;
                        for row in all_meta {
                            let is_wext = row
                                .k_text
                                .as_deref()
                                .is_some_and(|s| s.starts_with(WORKER_EXT_PREFIX))
                                || is_ascii_prefix_in_any_encoding(&row.k_raw, WORKER_EXT_PREFIX);
                            if !is_wext {
                                continue;
                            }
                            if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                                return Err(StoreError::fatal(format!(
                                    "corrupt safety store: non-TEXT worker_ext_v1 meta row (rowid={})",
                                    row.rowid
                                )));
                            }
                            let (Some(mk), Some(mv)) = (row.k_text, row.v_text) else {
                                return Err(StoreError::fatal(format!(
                                    "corrupt safety store: undecodable worker_ext_v1 meta row (rowid={})",
                                    row.rowid
                                )));
                            };
                            let (_, _, mut ext) = parse_and_validate_worker_ext_row(&mk, &mv)?;
                            if ext.pending_admit_op.as_deref() == Some(op_id.as_str())
                                && ext.pending_admit_run_id.as_deref()
                                    == Some(router_run_id.as_str())
                            {
                                ext.pending_admit_op = None;
                                ext.pending_admit_run_id = None;
                                let updated = serde_json::to_string(&ext).map_err(|e| {
                                    StoreError::runtime(format!("serialize worker_ext failed: {e}"))
                                })?;
                                conn.set_meta(&mk, &updated)?;
                                staged_meta_ops.push((mk, Some(updated)));
                            }
                        }
                    }
                    AtomicStoreOp::AbortReservationIfNoReceipt {
                        op_id,
                        aborted_reservation,
                        clear_pending_run_id,
                        allow_absent_insert,
                    } => {
                        if !is_valid_op_token(&op_id)
                            || aborted_reservation.admit_op_id != op_id
                            || aborted_reservation.state != "ABORTED"
                        {
                            return Err(StoreError::runtime(format!(
                                "invalid AbortReservationIfNoReceipt payload for '{op_id}'"
                            )));
                        }
                        let rcpt_key = admit_commit_receipt_meta_key(&op_id);
                        let resv_key = admit_op_reservation_meta_key(&op_id);
                        if self.protected_meta_keys.contains(&rcpt_key)
                            || self.protected_meta_keys.contains(&resv_key)
                        {
                            return Err(StoreError::runtime(format!(
                                "protected_meta_key:{resv_key}"
                            )));
                        }
                        let ab_val = serde_json::to_string(&aborted_reservation).map_err(|e| {
                            StoreError::runtime(format!("serialize aborted reservation failed: {e}"))
                        })?;
                        let parsed_aborted =
                            parse_and_validate_admit_reservation_row(&resv_key, &ab_val)?;
                        if let Some(raw_rcpt) = conn.get_meta(&rcpt_key)? {
                            let _ = parse_and_validate_admit_receipt_row(&rcpt_key, &raw_rcpt)?;
                            return Err(StoreError::receipt_already_committed(format!(
                                "already_committed: immutable receipt exists for admit_op_id '{op_id}'"
                            )));
                        }
                        let mut existing_aborted_resv: Option<AdmitOpReservation> = None;
                        match conn.get_meta(&resv_key)? {
                            Some(raw_resv) => {
                                let existing =
                                    parse_and_validate_admit_reservation_row(&resv_key, &raw_resv)?;
                                if existing.state == "COMMITTED" {
                                    return Err(StoreError::receipt_already_committed(format!(
                                        "already_committed: reservation already COMMITTED for '{op_id}'"
                                    )));
                                }
                                if existing.state != "RESERVED" && existing.state != "ABORTED" {
                                    return Err(StoreError::runtime(format!(
                                        "abort_reservation_cas_mismatch: op_id='{op_id}', state='{}'",
                                        existing.state
                                    )));
                                }
                                if !reservations_match_identity(&existing, &aborted_reservation)? {
                                    return Err(StoreError::runtime(format!(
                                        "abort_reservation_payload_mismatch: op_id='{op_id}', existing_worker='{}', req_worker='{}'",
                                        existing.worker_id, aborted_reservation.worker_id
                                    )));
                                }
                                if existing.state == "ABORTED" {
                                    existing_aborted_resv = Some(existing);
                                }
                            }
                            None => {
                                if !allow_absent_insert {
                                    return Err(StoreError::runtime(format!(
                                        "abort_reservation_missing: op_id='{op_id}'"
                                    )));
                                }
                            }
                        }
                        let expected_reservation = if let Some(existing_aborted) =
                            existing_aborted_resv
                        {
                            // Already-ABORTED replay MUST NEVER mutate or silently repair
                            // contradictory residual `pending_admit_op` rows! Fail closed if ANY
                            // `worker_ext` row across ALL runs/aliases references this `op_id`.
                            let all_meta = conn.read_meta_rows_raw()?;
                            for row in all_meta {
                                let is_wext = row
                                    .k_text
                                    .as_deref()
                                    .is_some_and(|s| s.starts_with(WORKER_EXT_PREFIX))
                                    || is_ascii_prefix_in_any_encoding(&row.k_raw, WORKER_EXT_PREFIX);
                                if !is_wext {
                                    continue;
                                }
                                if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                                    return Err(StoreError::fatal(format!(
                                        "corrupt safety store: non-TEXT worker_ext_v1 meta row (rowid={})",
                                        row.rowid
                                    )));
                                }
                                let (Some(mk), Some(mv)) = (row.k_text, row.v_text) else {
                                    return Err(StoreError::fatal(format!(
                                        "corrupt safety store: undecodable worker_ext_v1 meta row (rowid={})",
                                        row.rowid
                                    )));
                                };
                                let (wid, raw_url, ext) =
                                    parse_and_validate_worker_ext_row(&mk, &mv)?;
                                if ext.pending_admit_op.as_deref() == Some(op_id.as_str()) {
                                    return Err(StoreError::corrupt_contradictory_admission_state(
                                        format!(
                                            "aborted_vs_pending_ext: already-ABORTED reservation for '{op_id}' has contradictory residual worker_ext.pending_admit_op on worker_id='{wid}', url='{raw_url}', pending_run_id='{}'",
                                            ext.pending_admit_run_id.as_deref().unwrap_or("")
                                        ),
                                    ));
                                }
                            }
                            existing_aborted
                        } else {
                            conn.set_meta(&resv_key, &ab_val)?;
                            staged_meta_ops.push((resv_key, Some(ab_val)));
                            if let Some(run_id) = clear_pending_run_id {
                                let all_meta = conn.read_meta_rows_raw()?;
                                for row in all_meta {
                                    let is_wext = row
                                        .k_text
                                        .as_deref()
                                        .is_some_and(|s| s.starts_with(WORKER_EXT_PREFIX))
                                        || is_ascii_prefix_in_any_encoding(
                                            &row.k_raw,
                                            WORKER_EXT_PREFIX,
                                        );
                                    if !is_wext {
                                        continue;
                                    }
                                    if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                                        return Err(StoreError::fatal(format!(
                                            "corrupt safety store: non-TEXT worker_ext_v1 meta row (rowid={})",
                                            row.rowid
                                        )));
                                    }
                                    let (Some(mk), Some(mv)) = (row.k_text, row.v_text) else {
                                        return Err(StoreError::fatal(format!(
                                            "corrupt safety store: undecodable worker_ext_v1 meta row (rowid={})",
                                            row.rowid
                                        )));
                                    };
                                    let (_, _, mut ext) =
                                        parse_and_validate_worker_ext_row(&mk, &mv)?;
                                    if ext.pending_admit_op.as_deref() == Some(op_id.as_str())
                                        && ext.pending_admit_run_id.as_deref()
                                            == Some(run_id.as_str())
                                    {
                                        ext.pending_admit_op = None;
                                        ext.pending_admit_run_id = None;
                                        let updated = serde_json::to_string(&ext).map_err(|e| {
                                            StoreError::runtime(format!(
                                                "serialize worker_ext failed: {e}"
                                            ))
                                        })?;
                                        conn.set_meta(&mk, &updated)?;
                                        staged_meta_ops.push((mk, Some(updated)));
                                    }
                                }
                            }
                            parsed_aborted
                        };
                        touched_cas_ops.push(PostBatchCasExpectation::Aborted {
                            op_id,
                            expected_reservation,
                        });
                    }
                    AtomicStoreOp::CommitAdmissionIfReserved {
                        op_id,
                        committed_reservation,
                        receipt,
                    } => {
                        if !is_valid_op_token(&op_id)
                            || committed_reservation.admit_op_id != op_id
                            || committed_reservation.state != "COMMITTED"
                            || receipt.admit_op_id != op_id
                            || committed_reservation.worker_id != receipt.worker_id
                            || committed_reservation.expected_admit_gen != receipt.expected_admit_gen
                            || committed_reservation.router_run_id != receipt.router_run_id
                        {
                            return Err(StoreError::runtime(format!(
                                "invalid CommitAdmissionIfReserved payload for '{op_id}'"
                            )));
                        }
                        let resv_key = admit_op_reservation_meta_key(&op_id);
                        let rcpt_key = admit_commit_receipt_meta_key(&op_id);
                        if self.protected_meta_keys.contains(&resv_key)
                            || self.protected_meta_keys.contains(&rcpt_key)
                        {
                            return Err(StoreError::runtime(format!(
                                "protected_meta_key:{resv_key}"
                            )));
                        }
                        let Some(raw_resv) = conn.get_meta(&resv_key)? else {
                            return Err(StoreError::runtime(format!(
                                "commit_admission_reservation_missing:{op_id}"
                            )));
                        };
                        let existing_resv =
                            parse_and_validate_admit_reservation_row(&resv_key, &raw_resv)?;
                        if existing_resv.state != "RESERVED" {
                            return Err(StoreError::runtime(format!(
                                "commit_admission_reservation_not_reserved:{op_id}:state={}",
                                existing_resv.state
                            )));
                        }
                        let rcpt_canon = crate::auth::canonical_endpoint_key(&receipt.url)
                            .map_err(|e| {
                                StoreError::runtime(format!(
                                    "commit_admission_invalid_receipt_url:{op_id}:{e}"
                                ))
                            })?;
                        let comm_ep_matches = match committed_reservation.url.as_deref() {
                            Some(u) => {
                                crate::auth::canonical_endpoint_key(u)
                                    .ok()
                                    .as_deref()
                                    == Some(rcpt_canon.as_str())
                            }
                            None => existing_resv.url.is_none(),
                        };
                        let resv_ep_matches = existing_resv.url.as_deref().is_none_or(|u| {
                            crate::auth::canonical_endpoint_key(u)
                                .ok()
                                .as_deref()
                                == Some(rcpt_canon.as_str())
                        });
                        if existing_resv.worker_id != committed_reservation.worker_id
                            || existing_resv.expected_admit_gen
                                != committed_reservation.expected_admit_gen
                            || existing_resv.router_run_id != committed_reservation.router_run_id
                            || !resv_ep_matches
                            || !comm_ep_matches
                        {
                            return Err(StoreError::runtime(format!(
                                "commit_admission_reservation_mismatch:{op_id}"
                            )));
                        }
                        if conn.get_meta(&rcpt_key)?.is_some() {
                            return Err(StoreError::corrupt_contradictory_admission_state(format!(
                                "receipt_vs_reserved: receipt already exists while reservation is RESERVED for '{op_id}'"
                            )));
                        }
                        let resv_val = serde_json::to_string(&committed_reservation).map_err(|e| {
                            StoreError::runtime(format!("serialize committed reservation failed: {e}"))
                        })?;
                        let rcpt_val = serde_json::to_string(&receipt).map_err(|e| {
                            StoreError::runtime(format!("serialize admit receipt failed: {e}"))
                        })?;
                        let expected_reservation =
                            parse_and_validate_admit_reservation_row(&resv_key, &resv_val)?;
                        let expected_receipt =
                            parse_and_validate_admit_receipt_row(&rcpt_key, &rcpt_val)?;
                        conn.set_meta(&resv_key, &resv_val)?;
                        conn.insert_meta_no_replace(&rcpt_key, &rcpt_val)?;
                        staged_meta_ops.push((resv_key, Some(resv_val)));
                        staged_meta_ops.push((rcpt_key, Some(rcpt_val)));
                        touched_cas_ops.push(PostBatchCasExpectation::Committed {
                            op_id,
                            expected_reservation,
                            expected_receipt,
                        });
                    }
                    AtomicStoreOp::SetInventoryEpoch { expected_prev, next } => {
                        let raw_cur = conn.get_meta(INVENTORY_EPOCH_META_KEY)?;
                        let cur_ep =
                            parse_strict_epoch_u64(INVENTORY_EPOCH_META_KEY, raw_cur.as_ref())?;
                        if cur_ep != expected_prev {
                            return Err(StoreError::stale_inventory_epoch(format!(
                                "inventory_epoch_cas_mismatch: durable={cur_ep}, expected_prev={expected_prev}, next={next}"
                            )));
                        }
                        if next <= expected_prev {
                            return Err(StoreError::runtime(format!(
                                "inventory_epoch_non_monotonic: expected_prev={expected_prev}, next={next}"
                            )));
                        }
                        let s = next.to_string();
                        conn.set_meta(INVENTORY_EPOCH_META_KEY, &s)?;
                        staged_meta_ops.push((INVENTORY_EPOCH_META_KEY.to_string(), Some(s)));
                        next_inv_epoch = Some(next);
                    }
                    AtomicStoreOp::SetUncleanCoverageReconciledEpoch(ep) => {
                        let s = ep.to_string();
                        conn.set_meta(UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY, &s)?;
                        staged_meta_ops.push((
                            UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY.to_string(),
                            Some(s),
                        ));
                        next_reconciled_epoch = Some(ep);
                    }
                }
            }
            if !touched_cas_ops.is_empty() {
                let post_rows = conn.read_meta_rows_raw()?;
                let mut post_meta: HashMap<String, String> = HashMap::new();
                for row in post_rows {
                    let is_admit_meta = row.k_text.as_deref().is_some_and(|s| {
                        s.starts_with(WORKER_EXT_PREFIX)
                            || s.starts_with(ADMIT_OP_RESERVATION_PREFIX)
                            || s.starts_with(ADMIT_COMMIT_RECEIPT_PREFIX)
                    }) || is_ascii_prefix_in_any_encoding(&row.k_raw, WORKER_EXT_PREFIX)
                        || is_ascii_prefix_in_any_encoding(&row.k_raw, ADMIT_OP_RESERVATION_PREFIX)
                        || is_ascii_prefix_in_any_encoding(&row.k_raw, ADMIT_COMMIT_RECEIPT_PREFIX);
                    if !is_admit_meta {
                        continue;
                    }
                    if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                        return Err(StoreError::fatal(format!(
                            "corrupt safety store: non-TEXT admission meta row (rowid={})",
                            row.rowid
                        )));
                    }
                    let (Some(mk), Some(mv)) = (row.k_text, row.v_text) else {
                        return Err(StoreError::fatal(format!(
                            "corrupt safety store: undecodable admission meta row (rowid={})",
                            row.rowid
                        )));
                    };
                    if mk.as_bytes().contains(&0) || mv.as_bytes().contains(&0) {
                        return Err(StoreError::fatal(format!(
                            "corrupt safety store: embedded NUL in admission meta row '{mk}' (rowid={})",
                            row.rowid
                        )));
                    }
                    post_meta.insert(mk, mv);
                }
                verify_post_batch_admission_invariants(&post_meta, &touched_cas_ops)?;
            }
            let fault_mode = if ambiguous_fault.load(Ordering::Acquire)
                != ExecAtomicOpsFaultMode::None as u8
            {
                let skip = ambiguous_skip.load(Ordering::Acquire);
                if skip > 0 {
                    ambiguous_skip.store(skip - 1, Ordering::Release);
                    ExecAtomicOpsFaultMode::None as u8
                } else {
                    ambiguous_fault.swap(ExecAtomicOpsFaultMode::None as u8, Ordering::AcqRel)
                }
            } else {
                ExecAtomicOpsFaultMode::None as u8
            };
            if fault_mode == ExecAtomicOpsFaultMode::AmbiguousDidNotLand as u8 {
                let _ = conn.rollback();
                return Err(StoreError::commit_unknown(
                    "injected ambiguous atomic ops commit failure (did not land on disk)",
                ));
            }
            in_commit = true;
            conn.commit()?;
            if fault_mode == ExecAtomicOpsFaultMode::AmbiguousAfterCommitLanded as u8 {
                return Err(StoreError::commit_unknown(
                    "injected ambiguous post-commit failure (landed on disk)",
                ));
            }
            Ok(())
        })();

        if let Err(e) = tx_res {
            if in_commit || e.is_commit_outcome_unknown() {
                self.discard_conn();
                self.set_dirty(true);
                // Mark dirty on EVERY ambiguous atomic commit (not only `SetInventoryEpoch`),
                // because landed named pre-publications write `RESERVED` + `worker_ext` without
                // changing `inventory_epoch`, leaving `meta_blobs_cache` potentially stale!
                inventory_epoch_dirty.store(true, Ordering::Release);
                return Err(if e.is_commit_outcome_unknown() {
                    e
                } else {
                    StoreError::commit_unknown(format!("atomic ops COMMIT outcome unknown: {e}"))
                });
            } else if let Some(conn) = self.conn.as_mut() {
                if conn.in_transaction {
                    if let Err(rb_err) = conn.rollback() {
                        self.discard_conn();
                        self.set_dirty(true);
                        inventory_epoch_dirty.store(true, Ordering::Release);
                        return Err(StoreError::commit_unknown(format!(
                            "atomic ops ROLLBACK failed after pre-commit error ({e}): {rb_err}"
                        )));
                    }
                }
            }
            return Err(e);
        }

        if !staged_records.is_empty() {
            let mut cache = self.records_cache.write().unwrap();
            for (k, v) in staged_records {
                self.local_records.insert(k.clone(), v.clone());
                cache.insert(k.clone(), v);
                self.pending_restrictive.remove(&k);
                self.unresolved_keys.remove(&k);
            }
        }
        if !staged_meta_ops.is_empty() {
            let mut mcache = self.meta_blobs_cache.write().unwrap();
            for (k, val_opt) in staged_meta_ops {
                match val_opt {
                    Some(v) => {
                        self.local_meta_blobs.insert(k.clone(), v.clone());
                        mcache.insert(k, v);
                    }
                    None => {
                        self.local_meta_blobs.remove(&k);
                        mcache.remove(&k);
                    }
                }
            }
        }
        if let Some(ep) = next_inv_epoch {
            inventory_epoch_atom.store(ep, Ordering::Release);
        }
        if let Some(ep) = next_reconciled_epoch {
            unclean_reconciled_epoch_atom.store(ep, Ordering::Release);
        }
        Ok(())
    }

    fn read_verified_meta_snapshot<T>(
        &mut self,
        inventory_epoch_atom: &Arc<AtomicU64>,
        inventory_epoch_dirty: &Arc<AtomicBool>,
        unclean_reconciled_epoch_atom: &Arc<AtomicU64>,
        extract: impl FnOnce(&HashMap<String, String>, u64) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        // Reopen verified existing SQLite DB (verifying (dev, ino) & store_instance_id_v1).
        self.ensure_conn()?;
        let mut fresh_meta_all: HashMap<String, String> = HashMap::new();
        let snap_res = (|| -> Result<(T, u64, u64, HashMap<String, SafetyRecord>), StoreError> {
            let conn = self.conn.as_mut().unwrap();
            conn.begin_deferred()?;
            let raw_rows = conn.read_meta_rows_raw()?;
            for row in raw_rows {
                // Only previously-protected legacy `causal_fence_v1:` / `credit_debt_v1:` /
                // `rank_deadlines_v1:` rows may carry non-TEXT storage on disk (matching startup
                // fail-closed permanent-fencing semantics). Every other meta row — including
                // `admit_commit_receipt_v1:`, `admit_op_reservation_v1:`, `worker_ext_v1:`,
                // `stop_fence_v1:`, and epoch keys — MUST be strict UTF-8 TEXT without embedded
                // NUL bytes; NULL, INTEGER, REAL, BLOB, or invalid UTF-8 fails closed with an
                // error instead of being silently dropped!
                let is_protected_legacy = row.k_text.as_deref().is_some_and(|k| {
                    (k.starts_with("causal_fence_v1:")
                        || k.starts_with("credit_debt_v1:")
                        || k.starts_with("rank_deadlines_v1:"))
                        && self.protected_meta_keys.contains(k)
                });
                if is_protected_legacy {
                    continue;
                }
                if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                    return Err(StoreError::fatal(format!(
                        "corrupt safety store: non-TEXT meta row (rowid={}, k_type={}, v_type={})",
                        row.rowid, row.k_type, row.v_type
                    )));
                }
                let k = row.k_text.ok_or_else(|| {
                    StoreError::fatal(format!(
                        "corrupt safety store: undecodable meta key (rowid={})",
                        row.rowid
                    ))
                })?;
                let v = row.v_text.ok_or_else(|| {
                    StoreError::fatal(format!(
                        "corrupt safety store: undecodable meta value for key '{k}' (rowid={})",
                        row.rowid
                    ))
                })?;
                if k.as_bytes().contains(&0) || v.as_bytes().contains(&0) {
                    return Err(StoreError::fatal(format!(
                        "corrupt safety store: embedded NUL byte in meta row '{k}' (rowid={})",
                        row.rowid
                    )));
                }
                fresh_meta_all.insert(k, v);
            }
            let fresh_records = conn.read_all_rows()?;
            let inv_epoch = parse_strict_epoch_u64(
                INVENTORY_EPOCH_META_KEY,
                fresh_meta_all.get(INVENTORY_EPOCH_META_KEY),
            )?;
            let rec_epoch = parse_strict_epoch_u64(
                UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY,
                fresh_meta_all.get(UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY),
            )?;
            let _ = DurableAdmissionInventory::from_verified_snapshot(&fresh_meta_all, inv_epoch)?;
            let extracted = extract(&fresh_meta_all, inv_epoch)?;
            conn.commit()?;
            Ok((extracted, inv_epoch, rec_epoch, fresh_records))
        })();

        match snap_res {
            Ok((extracted, inv_epoch, rec_epoch, fresh_records)) => {
                let filtered_meta: HashMap<String, String> = fresh_meta_all
                    .into_iter()
                    .filter(|(k, _)| {
                        !self.protected_meta_keys.contains(k)
                            && (k.starts_with("rank_deadlines_v1:")
                                || k.starts_with("credit_debt_v1:")
                                || k.starts_with("causal_fence_v1:")
                                || k.starts_with("stageb_restore_v1:")
                                || k.starts_with(WORKER_EXT_PREFIX)
                                || k.starts_with(STOP_FENCE_PREFIX)
                                || k.starts_with(ADMIT_OP_RESERVATION_PREFIX)
                                || k.starts_with(ADMIT_COMMIT_RECEIPT_PREFIX)
                                || k == STORE_INSTANCE_ID_META_KEY
                                || k == STORE_INIT_OP_ID_META_KEY
                                || k == INVENTORY_EPOCH_META_KEY
                                || k == UNCLEAN_CRASH_EPOCH_META_KEY
                                || k == UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY)
                    })
                    .collect();
                self.local_records = fresh_records.clone();
                *self.records_cache.write().unwrap() = fresh_records;
                self.local_meta_blobs = filtered_meta.clone();
                *self.meta_blobs_cache.write().unwrap() = filtered_meta;
                inventory_epoch_atom.store(inv_epoch, Ordering::Release);
                inventory_epoch_dirty.store(false, Ordering::Release);
                unclean_reconciled_epoch_atom.store(rec_epoch, Ordering::Release);
                self.set_dirty(
                    !self.pending_restrictive.is_empty() || !self.unresolved_keys.is_empty(),
                );
                Ok(extracted)
            }
            Err(e) => {
                if let Some(conn) = self.conn.as_mut() {
                    if conn.in_transaction && conn.rollback().is_err() {
                        self.discard_conn();
                    }
                }
                self.set_dirty(true);
                Err(e)
            }
        }
    }

    fn handle_refresh_verified_inventory_epoch(
        &mut self,
        inventory_epoch_atom: &Arc<AtomicU64>,
        inventory_epoch_dirty: &Arc<AtomicBool>,
        unclean_reconciled_epoch_atom: &Arc<AtomicU64>,
    ) -> Result<u64, StoreError> {
        self.read_verified_meta_snapshot(
            inventory_epoch_atom,
            inventory_epoch_dirty,
            unclean_reconciled_epoch_atom,
            |_meta, inv_epoch| Ok(inv_epoch),
        )
    }

    fn handle_read_durable_admission_snapshot(
        &mut self,
        worker_id: &str,
        norm_url: &str,
        canon_ep: &str,
        stop_fence_ep: Option<&str>,
        inventory_epoch_atom: &Arc<AtomicU64>,
        inventory_epoch_dirty: &Arc<AtomicBool>,
        unclean_reconciled_epoch_atom: &Arc<AtomicU64>,
    ) -> Result<DurableAdmissionSnapshot, StoreError> {
        self.read_verified_meta_snapshot(
            inventory_epoch_atom,
            inventory_epoch_dirty,
            unclean_reconciled_epoch_atom,
            |meta, inv_epoch| {
                parse_admission_snapshot_from_meta(
                    meta,
                    worker_id,
                    norm_url,
                    canon_ep,
                    stop_fence_ep,
                    inv_epoch,
                )
            },
        )
    }

    fn handle_read_durable_stop_fences(
        &mut self,
        endpoints: &[String],
        inventory_epoch_atom: &Arc<AtomicU64>,
        inventory_epoch_dirty: &Arc<AtomicBool>,
        unclean_reconciled_epoch_atom: &Arc<AtomicU64>,
    ) -> Result<Vec<(String, Option<StopFenceRecord>)>, StoreError> {
        self.read_verified_meta_snapshot(
            inventory_epoch_atom,
            inventory_epoch_dirty,
            unclean_reconciled_epoch_atom,
            |meta, _| parse_stop_fences_from_meta(meta, endpoints),
        )
    }

    fn handle_read_durable_named_prepub_snapshot(
        &mut self,
        worker_id: &str,
        norm_url: &str,
        canon_ep: &str,
        admit_op_id: &str,
        inventory_epoch_atom: &Arc<AtomicU64>,
        inventory_epoch_dirty: &Arc<AtomicBool>,
        unclean_reconciled_epoch_atom: &Arc<AtomicU64>,
    ) -> Result<DurableNamedPrepubSnapshot, StoreError> {
        self.read_verified_meta_snapshot(
            inventory_epoch_atom,
            inventory_epoch_dirty,
            unclean_reconciled_epoch_atom,
            |meta, _| {
                parse_named_prepub_snapshot_from_meta(
                    meta,
                    worker_id,
                    norm_url,
                    canon_ep,
                    admit_op_id,
                )
            },
        )
    }

    fn handle_read_durable_named_commit_snapshot(
        &mut self,
        worker_id: &str,
        norm_url: Option<&str>,
        canon_ep: Option<&str>,
        stop_fence_ep: Option<&str>,
        admit_op_id: &str,
        inventory_epoch_atom: &Arc<AtomicU64>,
        inventory_epoch_dirty: &Arc<AtomicBool>,
        unclean_reconciled_epoch_atom: &Arc<AtomicU64>,
    ) -> Result<DurableNamedCommitSnapshot, StoreError> {
        self.read_verified_meta_snapshot(
            inventory_epoch_atom,
            inventory_epoch_dirty,
            unclean_reconciled_epoch_atom,
            |meta, inv_epoch| {
                parse_named_commit_snapshot_from_meta(
                    meta,
                    worker_id,
                    norm_url,
                    canon_ep,
                    stop_fence_ep,
                    admit_op_id,
                    inv_epoch,
                )
            },
        )
    }

    fn handle_read_durable_admit_receipt(
        &mut self,
        admit_op_id: &str,
        inventory_epoch_atom: &Arc<AtomicU64>,
        inventory_epoch_dirty: &Arc<AtomicBool>,
        unclean_reconciled_epoch_atom: &Arc<AtomicU64>,
    ) -> Result<Option<AdmitCommitReceipt>, StoreError> {
        self.read_verified_meta_snapshot(
            inventory_epoch_atom,
            inventory_epoch_dirty,
            unclean_reconciled_epoch_atom,
            |meta, _| parse_admit_receipt_from_meta(meta, admit_op_id),
        )
    }

    fn handle_read_durable_reconciled_membership_snapshot(
        &mut self,
        worker_ext_keys: &[(String, String)],
        admit_op_ids: &[String],
        inventory_epoch_atom: &Arc<AtomicU64>,
        inventory_epoch_dirty: &Arc<AtomicBool>,
        unclean_reconciled_epoch_atom: &Arc<AtomicU64>,
    ) -> Result<DurableReconciledMembershipSnapshot, StoreError> {
        self.read_verified_meta_snapshot(
            inventory_epoch_atom,
            inventory_epoch_dirty,
            unclean_reconciled_epoch_atom,
            |meta, inv_epoch| {
                parse_reconciled_membership_snapshot_from_meta(
                    meta,
                    worker_ext_keys,
                    admit_op_ids,
                    inv_epoch,
                )
            },
        )
    }

    fn handle_read_durable_admission_inventory(
        &mut self,
        inventory_epoch_atom: &Arc<AtomicU64>,
        inventory_epoch_dirty: &Arc<AtomicBool>,
        unclean_reconciled_epoch_atom: &Arc<AtomicU64>,
    ) -> Result<DurableAdmissionInventory, StoreError> {
        self.read_verified_meta_snapshot(
            inventory_epoch_atom,
            inventory_epoch_dirty,
            unclean_reconciled_epoch_atom,
            |meta, inv_epoch| parse_durable_admission_inventory_from_meta(meta, inv_epoch),
        )
    }

    fn handle_put_meta_blob(
        &mut self,
        key: String,
        val: String,
        min_rev: Option<u64>,
    ) -> Result<bool, StoreError> {
        if self.protected_meta_keys.contains(&key) {
            return Err(StoreError::runtime(format!(
                "protected meta key refused overwrite: {key}"
            )));
        }
        if let Some(rev) = min_rev {
            if self.local_meta_revs.get(&key).is_some_and(|&cur| rev <= cur) {
                return Ok(false);
            }
        }
        if !self.dirty && self.local_meta_blobs.get(&key) == Some(&val) {
            if let Some(rev) = min_rev {
                self.local_meta_revs.insert(key, rev);
            }
            return Ok(true);
        }
        let conn = self.ensure_conn()?;
        conn.begin_immediate()?;
        if let Err(e) = conn.set_meta(&key, &val).and_then(|_| conn.commit()) {
            let _ = conn.rollback();
            return Err(e);
        }
        if let Some(rev) = min_rev {
            self.local_meta_revs.insert(key.clone(), rev);
        }
        self.local_meta_blobs.insert(key.clone(), val.clone());
        self.meta_blobs_cache.write().unwrap().insert(key, val);
        Ok(true)
    }

    /// Atomically persist a batch of monotone `(key, rev, val)` meta rows inside ONE SQLite
    /// `BEGIN IMMEDIATE ... COMMIT` transaction (Review Surface B R8 Medium #1): either EVERY
    /// dirty key in the batch commits together, or NONE commit and caches remain untouched.
    fn handle_put_meta_blobs_batch(
        &mut self,
        items: Vec<(String, u64, String)>,
    ) -> Result<Vec<(String, u64)>, StoreError> {
        for (key, _, _) in &items {
            if self.protected_meta_keys.contains(key) {
                return Err(StoreError::runtime(format!(
                    "protected meta key refused overwrite: {key}"
                )));
            }
        }
        let mut to_write: Vec<(String, u64, String)> = Vec::new();
        let mut noop_advances: Vec<(String, u64)> = Vec::new();
        let mut all_covered: Vec<(String, u64)> = Vec::with_capacity(items.len());
        for (key, rev, val) in items {
            all_covered.push((key.clone(), rev));
            if self.local_meta_revs.get(&key).is_some_and(|&cur| rev <= cur) {
                continue;
            }
            if !self.dirty && self.local_meta_blobs.get(&key) == Some(&val) {
                noop_advances.push((key, rev));
                continue;
            }
            to_write.push((key, rev, val));
        }
        if !to_write.is_empty() {
            let conn = self.ensure_conn()?;
            conn.begin_immediate()?;
            let res = (|| -> Result<(), StoreError> {
                for (k, _, v) in &to_write {
                    conn.set_meta(k, v)?;
                }
                conn.commit()
            })();
            if let Err(e) = res {
                let _ = conn.rollback();
                return Err(e);
            }
            let mut cache = self.meta_blobs_cache.write().unwrap();
            for (k, rev, v) in to_write {
                self.local_meta_revs.insert(k.clone(), rev);
                self.local_meta_blobs.insert(k.clone(), v.clone());
                cache.insert(k, v);
            }
        }
        for (k, rev) in noop_advances {
            self.local_meta_revs.insert(k, rev);
        }
        Ok(all_covered)
    }

    fn handle_migrate_meta_blobs_atomic(
        &mut self,
        groups: Vec<(String, u64, String, Vec<String>)>,
    ) -> Result<Vec<String>, StoreError> {
        // Group each canonical destination write with its source alias deletions: if the
        // destination key is protected (e.g. BLOB collision/rejected row), preserve the ENTIRE
        // group untouched (neither write destination nor delete any source alias) and omit it
        // from the returned committed-key list (Review ItemA-R1 H1).
        let mut active_writes: Vec<(String, u64, String)> = Vec::new();
        let mut active_deletes: Vec<String> = Vec::new();
        for (dest_key, rev, dest_val, del_keys) in groups {
            if self.protected_meta_keys.contains(&dest_key) {
                continue;
            }
            active_writes.push((dest_key, rev, dest_val));
            for dk in del_keys {
                if !self.protected_meta_keys.contains(&dk) {
                    active_deletes.push(dk);
                }
            }
        }
        if active_writes.is_empty() && active_deletes.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.ensure_conn()?;
        conn.begin_immediate()?;
        let res = (|| -> Result<(), StoreError> {
            for (k, _, v) in &active_writes {
                conn.set_meta(k, v)?;
            }
            for dk in &active_deletes {
                conn.delete_meta(dk)?;
            }
            conn.commit()?;
            Ok(())
        })();
        if let Err(e) = res {
            let _ = conn.rollback();
            return Err(e);
        }
        let mut committed = Vec::with_capacity(active_writes.len());
        let mut cache = self.meta_blobs_cache.write().unwrap();
        for (k, rev, v) in active_writes {
            committed.push(k.clone());
            self.local_meta_revs.insert(k.clone(), rev);
            self.local_meta_blobs.insert(k.clone(), v.clone());
            cache.insert(k, v);
        }
        for dk in active_deletes {
            self.local_meta_revs.remove(&dk);
            self.local_meta_blobs.remove(&dk);
            cache.remove(&dk);
        }
        Ok(committed)
    }

    fn handle_put_reset_guarded(
        &mut self,
        worker_id: &str,
        url: &str,
        prev_rec: SafetyRecord,
        cleared_rec: SafetyRecord,
        meta_batch: Vec<(String, u64, String, bool)>,
    ) -> Result<(), StoreError> {
        for (mk, rev, _, must_write) in &meta_batch {
            if self.protected_meta_keys.contains(mk) {
                return Err(StoreError::runtime(format!(
                    "protected meta key refused overwrite: {mk}"
                )));
            }
            // Review Surface B Redesign-R1 High #1: if a planned fence clear (`must_write == true`)
            // was superseded by an equal-or-newer revision already committed to SQLite, abort the
            // ENTIRE reset transaction BEFORE touching `worker_safety` so the caller never falsely
            // reports 200 without durably clearing the fence on disk!
            if *must_write {
                if let Some(&cur) = self.local_meta_revs.get(mk) {
                    if *rev <= cur {
                        return Err(StoreError::runtime(format!(
                            "reset fence superseded for {mk}: planned rev {rev} <= committed rev {cur}"
                        )));
                    }
                }
            }
        }
        let mut to_write_meta: Vec<(String, u64, String)> = Vec::new();
        for (mk, rev, mv, _) in meta_batch {
            if self.local_meta_revs.get(&mk).is_some_and(|&cur| rev <= cur) {
                continue;
            }
            to_write_meta.push((mk, rev, mv));
        }
        let key = worker_safety_key(worker_id, url);
        let target_canon = crate::auth::canonical_endpoint_key(url)
            .unwrap_or_else(|_| url.to_string());
        let prev_norm = prev_rec.normalized();
        let cleared_norm = cleared_rec.normalized();

        let self_prev = SafetyRecord::merge_restrictive(
            self.local_records.get(&key),
            &SafetyRecord::merge_restrictive(
                Some(&prev_norm),
                self.pending_restrictive.get(&key).unwrap_or(&prev_norm),
            ),
        );
        self.pending_restrictive.insert(key.clone(), self_prev.clone());
        self.set_dirty(true);

        // Atomically clear latches across ALL persisted safety rows sharing the same canonical
        // physical endpoint (different worker ID or alternate IPv6/IPv4-mapped URL spelling) in
        // ONE SQLite transaction while preserving row existence, `last_confirmed_rdp_tiers`, and
        // `rank_deadlines_v1` watermarks so explicitly cleared latches never resurrect on restart
        // or spelling switch (Review Code R27 M1).
        let mut alias_keys: Vec<String> = self
            .local_records
            .keys()
            .chain(self.pending_restrictive.keys())
            .filter(|pk| {
                *pk != &key
                    && pk.rsplit_once('|').is_some_and(|(_, p_url)| {
                        crate::auth::canonical_endpoint_key(p_url)
                            .unwrap_or_else(|_| p_url.to_string())
                            == target_canon
                    })
            })
            .cloned()
            .collect();
        alias_keys.sort();
        alias_keys.dedup();

        let mut staged: HashMap<String, SafetyRecord> = HashMap::new();
        staged.insert(key.clone(), cleared_norm);
        for ak in &alias_keys {
            let existing = SafetyRecord::merge_restrictive(
                self.local_records.get(ak),
                self.pending_restrictive
                    .get(ak)
                    .or_else(|| self.local_records.get(ak))
                    .unwrap_or(&SafetyRecord::default()),
            );
            if existing.has_restrictive() || existing.has_seen_authoritative_rdp_allow {
                self.pending_restrictive.insert(ak.clone(), existing.clone());
                staged.insert(
                    ak.clone(),
                    SafetyRecord {
                        maint: false,
                        zero_capacity_latched: false,
                        uncertain_safety: false,
                        uncertain_tier_safety: false,
                        has_seen_authoritative_rdp_allow: false,
                        last_confirmed_rdp_tiers: existing.last_confirmed_rdp_tiers,
                    }
                    .normalized(),
                );
            }
        }
        for (pk, pv) in &self.pending_restrictive {
            if !staged.contains_key(pk) {
                staged.insert(
                    pk.clone(),
                    SafetyRecord::merge_restrictive(self.local_records.get(pk), pv),
                );
            }
        }

        let mut stale_restore_keys: Vec<String> = self
            .local_meta_blobs
            .keys()
            .filter(|mk| {
                mk.strip_prefix("stageb_restore_v1:")
                    .and_then(|rest| rest.rsplit_once('|'))
                    .is_some_and(|(_, p_url)| {
                        crate::auth::canonical_endpoint_key(p_url)
                            .unwrap_or_else(|_| p_url.to_string())
                            == target_canon
                    })
            })
            .cloned()
            .collect();
        stale_restore_keys.sort();

        // Review Indep2 High #1: commit cleared `worker_safety` (self + aliases), cleared fence
        // metadata (`credit_debt_v1` / `causal_fence_v1`), AND deletion of stale `stageb_restore_v1:*`
        // markers in ONE single atomic SQLite `BEGIN IMMEDIATE ... COMMIT` transaction (zero
        // two-phase unconfirmed marker / crash window). Callers guarantee idle exclusivity via
        // `probe_lock(&wid)` + `reset_commit_in_flight = true` + canonical URL uniqueness; any
        // error or crash before `COMMIT` rolls back the ENTIRE transaction cleanly!
        self.exec_upsert_tx(
            &mut staged,
            None,
            None,
            &to_write_meta,
            &stale_restore_keys,
            None,
            None,
            None,
        )?;

        {
            let mut cache = self.records_cache.write().unwrap();
            for (pk, val) in staged {
                self.local_records.insert(pk.clone(), val.clone());
                cache.insert(pk.clone(), val);
                self.pending_restrictive.remove(&pk);
                self.unresolved_keys.remove(&pk);
            }
        }
        if !stale_restore_keys.is_empty() || !to_write_meta.is_empty() {
            let mut mcache = self.meta_blobs_cache.write().unwrap();
            for dk in stale_restore_keys {
                self.local_meta_blobs.remove(&dk);
                mcache.remove(&dk);
            }
            for (mk, rev, mv) in to_write_meta {
                self.local_meta_revs.insert(mk.clone(), rev);
                self.local_meta_blobs.insert(mk.clone(), mv.clone());
                mcache.insert(mk, mv);
            }
        }
        self.set_dirty(!self.pending_restrictive.is_empty() || !self.unresolved_keys.is_empty());
        Ok(())
    }

    fn handle_shutdown(
        mut self,
        allow_clean_zero: bool,
        deadline: Option<Instant>,
        abort_flag: &AtomicBool,
        commit_state: &std::sync::atomic::AtomicU8,
        shutdown_commit_delay_ms: &std::sync::atomic::AtomicU64,
        shutdown_hub: &Arc<ShutdownOutcomeHub>,
        done_tx: Option<ShutdownDoneTx>,
    ) -> CleanShutdownOutcome {
        let mut outcome = if abort_flag.load(Ordering::Acquire) {
            CleanShutdownOutcome::CommitFailed(
                "clean shutdown aborted before SQLite COMMIT (active_run guaranteed 1)".to_string(),
            )
        } else {
            CleanShutdownOutcome::KeptActiveByGate
        };
        let has_stageb_restore = self
            .local_meta_blobs
            .keys()
            .any(|k| k.starts_with("stageb_restore_v1:"));
        if allow_clean_zero
            && self.unresolved_keys.is_empty()
            && !has_stageb_restore
            && self.unattributable_legacy_safety.is_none()
        {
            if abort_flag.load(Ordering::Acquire)
                || deadline.is_some_and(|dl| Instant::now() >= dl)
                || commit_state.load(Ordering::Acquire) == SHUTDOWN_COMMIT_CANCELLED
            {
                let _ = commit_state.compare_exchange(
                    SHUTDOWN_COMMIT_IDLE,
                    SHUTDOWN_COMMIT_CANCELLED,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                );
                outcome = CleanShutdownOutcome::CommitFailed(
                    "clean shutdown cancelled before SQLite COMMIT: deadline exhausted".to_string(),
                );
            } else {
                outcome = match self.ensure_conn() {
                    Err(e) => CleanShutdownOutcome::CommitFailed(format!(
                        "cannot open state db for clean shutdown: {e}"
                    )),
                    Ok(_) => {
                        let mut staged: HashMap<String, SafetyRecord> = HashMap::new();
                        for (pk, pv) in &self.pending_restrictive {
                            staged.insert(
                                pk.clone(),
                                SafetyRecord::merge_restrictive(self.local_records.get(pk), pv),
                            );
                        }
                        let mut in_commit = false;
                        let mut blocked_by_disk_restore = false;
                        let res = (|| -> Result<(), StoreError> {
                            let conn = self.conn.as_mut().unwrap();
                            if let Some(dl) = deadline {
                                let rem = dl.saturating_duration_since(Instant::now());
                                if rem.is_zero() || abort_flag.load(Ordering::Acquire) {
                                    return Err(StoreError::runtime(
                                        "clean shutdown cancelled before lock acquisition",
                                    ));
                                }
                                // Leave a small margin so SQLite reports SQLITE_BUSY cleanly before
                                // the caller's bounded wait fires (Review R32 M3 + R33 M1).
                                let lock_ms =
                                    rem.as_millis().saturating_sub(20).clamp(1, 5000) as i32;
                                let _ = conn.set_busy_timeout_ms(lock_ms);
                                conn.begin_exclusive()?;
                            } else {
                                conn.begin_immediate()?;
                            }
                            if conn.has_any_stageb_restore()? {
                                blocked_by_disk_restore = true;
                                return Err(StoreError::runtime(
                                    "pending stageb_restore_v1 on disk forbids clean zero",
                                ));
                            }
                            for (pk, val) in &staged {
                                conn.upsert_row(pk, val)?;
                            }
                            conn.set_meta("active_run", "0")?;
                            // Atomically claim COMMIT authority against caller deadline cancellation
                            // so caller & owner thread strictly agree on whether COMMIT started
                            // (Review Code R34 M1).
                            if abort_flag.load(Ordering::Acquire)
                                || deadline.is_some_and(|dl| Instant::now() >= dl)
                                || commit_state
                                    .compare_exchange(
                                        SHUTDOWN_COMMIT_IDLE,
                                        SHUTDOWN_COMMIT_STARTED,
                                        Ordering::SeqCst,
                                        Ordering::SeqCst,
                                    )
                                    .is_err()
                            {
                                return Err(StoreError::runtime(
                                    "clean shutdown cancelled before SQLite COMMIT",
                                ));
                            }
                            in_commit = true;
                            let delay_ms = shutdown_commit_delay_ms.load(Ordering::Acquire);
                            if delay_ms > 0 {
                                std::thread::sleep(Duration::from_millis(delay_ms));
                            }
                            conn.commit()?;
                            commit_state.store(SHUTDOWN_COMMIT_DONE, Ordering::SeqCst);
                            Ok(())
                        })();
                        match res {
                            Ok(()) => {
                                let mut cache = self
                                    .records_cache
                                    .write()
                                    .unwrap_or_else(|e| e.into_inner());
                                for (pk, val) in staged {
                                    self.local_records.insert(pk.clone(), val.clone());
                                    cache.insert(pk.clone(), val);
                                    self.pending_restrictive.remove(&pk);
                                    self.unresolved_keys.remove(&pk);
                                }
                                drop(cache);
                                self.set_dirty(
                                    !self.pending_restrictive.is_empty()
                                        || !self.unresolved_keys.is_empty(),
                                );
                                CleanShutdownOutcome::CleanedZero
                            }
                            Err(e) => {
                                if in_commit {
                                    self.discard_conn();
                                    self.unresolved_keys.extend(staged.keys().cloned());
                                    self.set_dirty(true);
                                } else if let Some(conn) = self.conn.as_mut() {
                                    if conn.in_transaction && conn.rollback().is_err() {
                                        self.discard_conn();
                                    }
                                }
                                if blocked_by_disk_restore {
                                    CleanShutdownOutcome::KeptActiveByGate
                                } else if in_commit {
                                    // Once COMMIT started (`in_commit == true`), an error such as
                                    // `IOERR_DIR_FSYNC` after journal deletion cannot prove
                                    // `active_run=1` remained on disk (Review Code R35 M2).
                                    CleanShutdownOutcome::CommitOutcomeUnknown(format!(
                                        "clean shutdown COMMIT failed after commit started (disk outcome unknown): {e}"
                                    ))
                                } else {
                                    CleanShutdownOutcome::CommitFailed(format!(
                                        "clean shutdown write failed: {e}"
                                    ))
                                }
                            }
                        }
                    }
                };
            }
        }

        // Close SQLite connection BEFORE releasing flock
        self.discard_conn();
        if let Some(lf) = self.lock_file.take() {
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::flock(lf.as_raw_fd(), libc::LOCK_UN);
            }
            drop(lf);
        }
        // Publish terminal outcome directly from the SQLite owner strictly AFTER closing SQLite
        // and releasing flock, so cancelling the initiating async caller can NEVER strand async or
        // blocking followers (Review W2A-R4 M1).
        let recorded = shutdown_hub.publish(outcome.clone());
        if let Some(tx) = done_tx {
            tx.send(recorded.clone());
        }
        recorded
    }
}

// ============================================================================
// Actor Commands & SafetyStoreHandle
// ============================================================================

enum ReplyTx {
    Sync(mpsc::SyncSender<Result<(), StoreError>>),
    Async(tokio::sync::oneshot::Sender<Result<(), StoreError>>),
}

impl ReplyTx {
    fn send(self, res: Result<(), StoreError>) {
        match self {
            ReplyTx::Sync(tx) => {
                let _ = tx.send(res);
            }
            ReplyTx::Async(tx) => {
                let _ = tx.send(res);
            }
        }
    }
}

enum MetaReplyTx {
    Sync(mpsc::SyncSender<Result<bool, StoreError>>),
    Async(tokio::sync::oneshot::Sender<Result<bool, StoreError>>),
}

impl MetaReplyTx {
    fn is_closed(&self) -> bool {
        match self {
            MetaReplyTx::Sync(_) => false,
            MetaReplyTx::Async(tx) => tx.is_closed(),
        }
    }

    fn send(self, res: Result<bool, StoreError>) {
        match self {
            MetaReplyTx::Sync(tx) => {
                let _ = tx.send(res);
            }
            MetaReplyTx::Async(tx) => {
                let _ = tx.send(res);
            }
        }
    }
}

enum BatchMetaReplyTx {
    Sync(mpsc::SyncSender<Result<Vec<(String, u64)>, StoreError>>),
    Async(tokio::sync::oneshot::Sender<Result<Vec<(String, u64)>, StoreError>>),
}

impl BatchMetaReplyTx {
    fn is_closed(&self) -> bool {
        match self {
            BatchMetaReplyTx::Sync(_) => false,
            BatchMetaReplyTx::Async(tx) => tx.is_closed(),
        }
    }

    fn send(self, res: Result<Vec<(String, u64)>, StoreError>) {
        match self {
            BatchMetaReplyTx::Sync(tx) => {
                let _ = tx.send(res);
            }
            BatchMetaReplyTx::Async(tx) => {
                let _ = tx.send(res);
            }
        }
    }
}

enum ShutdownDoneTx {
    Sync(mpsc::SyncSender<CleanShutdownOutcome>),
    Async(tokio::sync::oneshot::Sender<CleanShutdownOutcome>),
}

impl ShutdownDoneTx {
    fn send(self, out: CleanShutdownOutcome) {
        match self {
            ShutdownDoneTx::Sync(tx) => {
                let _ = tx.send(out);
            }
            ShutdownDoneTx::Async(tx) => {
                let _ = tx.send(out);
            }
        }
    }
}

enum DbCmd {
    PutRecord {
        worker_id: String,
        url: String,
        rec: SafetyRecord,
        meta_blob: Option<(String, String)>,
        extra_meta_blobs: Vec<(String, String)>,
        alias_clear: Option<AliasLatchClear>,
        alias_restore: Option<Vec<(String, SafetyRecord)>>,
        reply: ReplyTx,
    },
    ExecAtomicOps {
        ops: Vec<AtomicStoreOp>,
        reply: ReplyTx,
    },
    ReadDurableAdmissionSnapshot {
        worker_id: String,
        norm_url: String,
        canon_ep: String,
        stop_fence_ep: Option<String>,
        reply: tokio::sync::oneshot::Sender<Result<DurableAdmissionSnapshot, StoreError>>,
    },
    ReadDurableStopFences {
        endpoints: Vec<String>,
        reply: tokio::sync::oneshot::Sender<
            Result<Vec<(String, Option<StopFenceRecord>)>, StoreError>,
        >,
    },
    ReadDurableNamedPrepubSnapshot {
        worker_id: String,
        norm_url: String,
        canon_ep: String,
        admit_op_id: String,
        reply: tokio::sync::oneshot::Sender<Result<DurableNamedPrepubSnapshot, StoreError>>,
    },
    ReadDurableNamedCommitSnapshot {
        worker_id: String,
        norm_url: Option<String>,
        canon_ep: Option<String>,
        stop_fence_ep: Option<String>,
        admit_op_id: String,
        reply: tokio::sync::oneshot::Sender<Result<DurableNamedCommitSnapshot, StoreError>>,
    },
    ReadDurableAdmitReceipt {
        admit_op_id: String,
        reply: tokio::sync::oneshot::Sender<Result<Option<AdmitCommitReceipt>, StoreError>>,
    },
    ReadDurableReconciledMembershipSnapshot {
        worker_ext_keys: Vec<(String, String)>,
        admit_op_ids: Vec<String>,
        reply:
            tokio::sync::oneshot::Sender<Result<DurableReconciledMembershipSnapshot, StoreError>>,
    },
    ReadDurableAdmissionInventory {
        reply: tokio::sync::oneshot::Sender<Result<DurableAdmissionInventory, StoreError>>,
    },
    RefreshVerifiedInventoryEpoch {
        reply: tokio::sync::oneshot::Sender<Result<u64, StoreError>>,
    },
    PutResetGuarded {
        worker_id: String,
        url: String,
        prev_rec: SafetyRecord,
        cleared_rec: SafetyRecord,
        meta_batch: Vec<(String, u64, String, bool)>,
        reply: ReplyTx,
    },
    PutMetaBlob {
        key: String,
        val: String,
        min_rev: Option<u64>,
        skippable_if_closed: bool,
        reply: MetaReplyTx,
    },
    PutMetaBlobsBatch {
        items: Vec<(String, u64, String)>,
        skippable_if_closed: bool,
        reply: BatchMetaReplyTx,
    },
    MigrateMetaBlobsAtomic {
        groups: Vec<(String, u64, String, Vec<String>)>,
        reply: mpsc::SyncSender<Result<Vec<String>, StoreError>>,
    },
    DeleteMetaBlob {
        key: String,
        reply: ReplyTx,
    },
    Shutdown {
        allow_clean_zero: bool,
        deadline: Option<Instant>,
        done_tx: Option<ShutdownDoneTx>,
    },
    #[cfg(test)]
    InjectUnresolvedKey {
        key: String,
        reply: ReplyTx,
    },
    #[cfg(test)]
    ForceDiscardConn {
        reply: ReplyTx,
    },
}

struct ThreadControl {
    tx: Option<mpsc::SyncSender<DbCmd>>,
    join: Option<JoinHandle<CleanShutdownOutcome>>,
}

struct ShutdownOutcomeHub {
    outcome: Mutex<Option<CleanShutdownOutcome>>,
    cv: Condvar,
    notify: tokio::sync::Notify,
}

impl ShutdownOutcomeHub {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            outcome: Mutex::new(None),
            cv: Condvar::new(),
            notify: tokio::sync::Notify::new(),
        })
    }

    fn publish(&self, o: CleanShutdownOutcome) -> CleanShutdownOutcome {
        let mut slot = self.outcome.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(o);
        }
        let recorded = slot.clone().unwrap();
        drop(slot);
        self.cv.notify_all();
        self.notify.notify_waiters();
        recorded
    }

    fn get(&self) -> Option<CleanShutdownOutcome> {
        self.outcome.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

struct PanicPublishGuard {
    hub: Arc<ShutdownOutcomeHub>,
    commit_state: Arc<std::sync::atomic::AtomicU8>,
    armed: bool,
}

impl Drop for PanicPublishGuard {
    fn drop(&mut self) {
        if self.armed {
            // Declared strictly before `DbThreadState` in the SQLite owner thread, so SQLite is
            // already closed and `flock` already released before waking followers. Classify from
            // the recorded COMMIT phase so a post-COMMIT unwind never reports `CommitFailed`
            // (Review W2A-R5 M1).
            let out = match self.commit_state.load(Ordering::SeqCst) {
                SHUTDOWN_COMMIT_DONE => CleanShutdownOutcome::CleanedZero,
                SHUTDOWN_COMMIT_STARTED => CleanShutdownOutcome::CommitOutcomeUnknown(
                    "sqlite owner thread panicked after SQLite COMMIT started (disk outcome unknown)"
                        .to_string(),
                ),
                _ => CleanShutdownOutcome::CommitFailed(
                    "sqlite owner thread panicked before SQLite COMMIT".to_string(),
                ),
            };
            let _ = self.hub.publish(out);
        }
    }
}

struct SafetyStoreInner {
    db_path: Option<PathBuf>,
    lock_path: Option<PathBuf>,
    legacy_json_path: Option<PathBuf>,
    store_instance_id: Option<String>,
    inventory_epoch: Arc<AtomicU64>,
    inventory_epoch_dirty: Arc<AtomicBool>,
    unclean_crash_epoch: Arc<AtomicU64>,
    unclean_coverage_reconciled_epoch: Arc<AtomicU64>,
    unclean_startup: bool,
    unclean_recovery_epoch: bool,
    unattributable_legacy_safety: Option<SafetyRecord>,
    causal_unattributable_corrupt: bool,
    protected_meta_keys: Arc<HashSet<String>>,
    records_cache: Arc<RwLock<HashMap<String, SafetyRecord>>>,
    meta_blobs_cache: Arc<RwLock<HashMap<String, String>>>,
    ephemeral_meta_revs: Mutex<HashMap<String, u64>>,
    ephemeral_mu: Mutex<()>,
    shutdown_mu: Mutex<()>,
    /// Shared terminal outcome hub published by the SQLite owner thread (or abort/ephemeral path),
    /// waking all concurrent async and blocking waiters even if the initiating future is cancelled.
    shutdown_hub: Arc<ShutdownOutcomeHub>,
    /// Emergency shutdown abort fence: once set, the SQLite owner thread skips every remaining
    /// queued command and exits without writing `active_run='0'` (Review Code R19 H1).
    abort_flag: Arc<AtomicBool>,
    /// Shared atomic coordination between caller deadline cancellation and SQLite final `COMMIT`
    /// (`0=Idle / 1=CancelledBeforeCommit / 2=CommitStarted / 3=CommittedZero`; Review R34 M1).
    shutdown_commit_state: Arc<std::sync::atomic::AtomicU8>,
    /// True whenever the SQLite actor holds uncommitted `pending_restrictive` or `unresolved_keys`.
    dirty_flag: Arc<AtomicBool>,
    /// Test-only fault injection counter for `put_meta_blob_monotone_cancellable_async`.
    cancellable_meta_write_fail_once: AtomicUsize,
    /// Test-only fault injection counter for `exec_atomic_ops_async`.
    exec_atomic_ops_fail_once: AtomicUsize,
    /// Test-only skip counter before consuming `exec_atomic_ops_fail_once`.
    exec_atomic_ops_fail_skip: AtomicUsize,
    /// Test-only fault injection mode for simulating ambiguous SQLite `COMMIT` outcomes.
    exec_atomic_ops_ambiguous_fault: Arc<std::sync::atomic::AtomicU8>,
    /// Test-only skip counter before consuming `exec_atomic_ops_ambiguous_fault`.
    exec_atomic_ops_ambiguous_skip: Arc<AtomicUsize>,
    /// Test-only fault injection counter for durable readback verification calls.
    reconcile_readback_fail_once: AtomicUsize,
    /// Test-only skip counter before consuming `reconcile_readback_fail_once`.
    reconcile_readback_fail_skip: AtomicUsize,
    /// Test-only delay (ms) injected before `exec_atomic_ops_async` submits to SQLite.
    exec_atomic_ops_delay_ms: AtomicU64,
    /// Test-only delay injected right before final SQLite `COMMIT` in `handle_shutdown` to test
    /// bounded shutdown confirmation under stalled disk sync (Review Code R33 M1).
    shutdown_commit_delay_ms: Arc<std::sync::atomic::AtomicU64>,
    ctrl: Mutex<ThreadControl>,
}

impl Drop for SafetyStoreInner {
    fn drop(&mut self) {
        let (tx, join) = {
            let mut c = self.ctrl.lock().unwrap();
            (c.tx.take(), c.join.take())
        };
        if let Some(tx) = tx {
            let _ = tx.send(DbCmd::Shutdown {
                allow_clean_zero: false,
                deadline: None,
                done_tx: None,
            });
            drop(tx);
        }
        if let Some(jh) = join {
            let _ = jh.join();
        }
    }
}

#[derive(Clone)]
pub struct SafetyStoreHandle {
    inner: Arc<SafetyStoreInner>,
}

impl SafetyStoreHandle {
    pub fn open(
        state_path: Option<&str>,
        allow_r10_migration: bool,
        start_uncertain: bool,
    ) -> Result<Self, StoreError> {
        Self::open_with_options(state_path, allow_r10_migration, start_uncertain, None)
    }

    pub fn open_with_options(
        state_path: Option<&str>,
        allow_r10_migration: bool,
        start_uncertain: bool,
        require_existing_safety_store_id: Option<&str>,
    ) -> Result<Self, StoreError> {
        let raw_path = state_path.map(str::trim).filter(|s| !s.is_empty());
        let records_cache = Arc::new(RwLock::new(HashMap::new()));
        let meta_blobs_cache = Arc::new(RwLock::new(HashMap::new()));

        let Some(raw) = raw_path else {
            if require_existing_safety_store_id.is_some() {
                return Err(StoreError::fatal(
                    "--require-existing-safety-store-id requires a persistent --state-path (incompatible with ephemeral state)",
                ));
            }
            return Ok(Self {
                inner: Arc::new(SafetyStoreInner {
                    db_path: None,
                    lock_path: None,
                    legacy_json_path: None,
                    store_instance_id: None,
                    inventory_epoch: Arc::new(AtomicU64::new(0)),
                    inventory_epoch_dirty: Arc::new(AtomicBool::new(false)),
                    unclean_crash_epoch: Arc::new(AtomicU64::new(u64::from(start_uncertain))),
                    unclean_coverage_reconciled_epoch: Arc::new(AtomicU64::new(0)),
                    unclean_startup: false,
                    unclean_recovery_epoch: start_uncertain,
                    unattributable_legacy_safety: None,
                    causal_unattributable_corrupt: false,
                    protected_meta_keys: Arc::new(HashSet::new()),
                    records_cache,
                    meta_blobs_cache,
                    ephemeral_meta_revs: Mutex::new(HashMap::new()),
                    ephemeral_mu: Mutex::new(()),
                    shutdown_mu: Mutex::new(()),
                    shutdown_hub: ShutdownOutcomeHub::new(),
                    abort_flag: Arc::new(AtomicBool::new(false)),
                    shutdown_commit_state: Arc::new(std::sync::atomic::AtomicU8::new(SHUTDOWN_COMMIT_IDLE)),
                    dirty_flag: Arc::new(AtomicBool::new(false)),
                    cancellable_meta_write_fail_once: AtomicUsize::new(0),
                    exec_atomic_ops_fail_once: AtomicUsize::new(0),
                    exec_atomic_ops_fail_skip: AtomicUsize::new(0),
                    exec_atomic_ops_ambiguous_fault: Arc::new(std::sync::atomic::AtomicU8::new(
                        ExecAtomicOpsFaultMode::None as u8,
                    )),
                    exec_atomic_ops_ambiguous_skip: Arc::new(AtomicUsize::new(0)),
                    reconcile_readback_fail_once: AtomicUsize::new(0),
                    reconcile_readback_fail_skip: AtomicUsize::new(0),
                    exec_atomic_ops_delay_ms: AtomicU64::new(0),
                    shutdown_commit_delay_ms: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                    ctrl: Mutex::new(ThreadControl {
                        tx: None,
                        join: None,
                    }),
                }),
            });
        };

        if let Some(req_id) = require_existing_safety_store_id {
            if !is_valid_hex_32(req_id) {
                return Err(StoreError::fatal(format!(
                    "invalid --require-existing-safety-store-id '{req_id}' (expected 32 lowercase hex chars)"
                )));
            }
        }
        let (lex_db_path, _lex_lock_path, lex_legacy_json_path) =
            resolve_canonical_state_paths(raw)?;
        let (db_path, lock_path, legacy_json_path) = resolve_verified_db_and_lock_paths(
            &lex_db_path,
            &lex_legacy_json_path,
            require_existing_safety_store_id.is_some(),
            true,
        )?;
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<DbCmd>(WRITE_QUEUE_CAPACITY);
        let (init_tx, init_rx) = mpsc::sync_channel::<
            Result<(bool, bool, Option<SafetyRecord>, bool, HashSet<String>, String, u64, u64, u64), StoreError>,
        >(1);

        let db_path_t = db_path.clone();
        let lock_path_t = lock_path.clone();
        let legacy_path_t = legacy_json_path.clone();
        let req_store_id_t = require_existing_safety_store_id.map(str::to_string);
        let cache_t = Arc::clone(&records_cache);
        let meta_cache_t = Arc::clone(&meta_blobs_cache);
        let abort_flag = Arc::new(AtomicBool::new(false));
        let abort_flag_t = Arc::clone(&abort_flag);
        let shutdown_commit_state = Arc::new(std::sync::atomic::AtomicU8::new(SHUTDOWN_COMMIT_IDLE));
        let shutdown_commit_state_t = Arc::clone(&shutdown_commit_state);
        let dirty_flag = Arc::new(AtomicBool::new(false));
        let dirty_flag_t = Arc::clone(&dirty_flag);
        let shutdown_commit_delay_ms = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let shutdown_commit_delay_ms_t = Arc::clone(&shutdown_commit_delay_ms);
        let shutdown_hub = ShutdownOutcomeHub::new();
        let shutdown_hub_t = Arc::clone(&shutdown_hub);
        let inventory_epoch_atom = Arc::new(AtomicU64::new(0));
        let inventory_epoch_t = Arc::clone(&inventory_epoch_atom);
        let inventory_epoch_dirty = Arc::new(AtomicBool::new(false));
        let inventory_epoch_dirty_t = Arc::clone(&inventory_epoch_dirty);
        let unclean_reconciled_epoch_atom = Arc::new(AtomicU64::new(0));
        let unclean_reconciled_epoch_t = Arc::clone(&unclean_reconciled_epoch_atom);
        let exec_atomic_ops_ambiguous_fault = Arc::new(std::sync::atomic::AtomicU8::new(
            ExecAtomicOpsFaultMode::None as u8,
        ));
        let exec_atomic_ops_ambiguous_fault_t = Arc::clone(&exec_atomic_ops_ambiguous_fault);
        let exec_atomic_ops_ambiguous_skip = Arc::new(AtomicUsize::new(0));
        let exec_atomic_ops_ambiguous_skip_t = Arc::clone(&exec_atomic_ops_ambiguous_skip);

        let join = std::thread::Builder::new()
            .name("ds-router-sqlite".to_string())
            .spawn(move || {
                let mut panic_guard = PanicPublishGuard {
                    hub: Arc::clone(&shutdown_hub_t),
                    commit_state: Arc::clone(&shutdown_commit_state_t),
                    armed: true,
                };
                let init_res = DbThreadState::open_and_initialize(
                    db_path_t,
                    lock_path_t,
                    legacy_path_t,
                    allow_r10_migration,
                    start_uncertain,
                    req_store_id_t.as_deref(),
                    cache_t,
                    meta_cache_t,
                    dirty_flag_t,
                );
                let mut state = match init_res {
                    Ok((st, unclean_st, unclean_ep, unattr, causal_unattr, store_id, inv_ep, crash_ep, rec_ep)) => {
                        let protected = st.protected_meta_keys.clone();
                        inventory_epoch_t.store(inv_ep, Ordering::Release);
                        unclean_reconciled_epoch_t.store(rec_ep, Ordering::Release);
                        let _ = init_tx.send(Ok((
                            unclean_st,
                            unclean_ep,
                            unattr,
                            causal_unattr,
                            protected,
                            store_id,
                            inv_ep,
                            crash_ep,
                            rec_ep,
                        )));
                        st
                    }
                    Err(e) => {
                        panic_guard.armed = false;
                        let _ = init_tx.send(Err(e));
                        return CleanShutdownOutcome::KeptActiveByGate;
                    }
                };

                let mut allow_clean = false;
                let mut shutdown_deadline: Option<Instant> = None;
                let mut shutdown_done_tx: Option<ShutdownDoneTx> = None;
                while let Ok(cmd) = cmd_rx.recv() {
                    if abort_flag_t.load(Ordering::Acquire) {
                        allow_clean = false;
                        if let DbCmd::Shutdown { done_tx, .. } = cmd {
                            shutdown_done_tx = done_tx;
                        }
                        break;
                    }
                    match cmd {
                        DbCmd::PutRecord {
                            worker_id,
                            url,
                            rec,
                            meta_blob,
                            extra_meta_blobs,
                            alias_clear,
                            alias_restore,
                            reply,
                        } => {
                            let r = state.handle_put_record(
                                &worker_id,
                                &url,
                                rec,
                                meta_blob,
                                extra_meta_blobs,
                                alias_clear,
                                alias_restore,
                            );
                            reply.send(r);
                        }
                        DbCmd::ExecAtomicOps { ops, reply } => {
                            let r = state.handle_exec_atomic_ops(
                                ops,
                                &inventory_epoch_t,
                                &inventory_epoch_dirty_t,
                                &unclean_reconciled_epoch_t,
                                &exec_atomic_ops_ambiguous_fault_t,
                                &exec_atomic_ops_ambiguous_skip_t,
                            );
                            reply.send(r);
                        }
                        DbCmd::ReadDurableAdmissionSnapshot {
                            worker_id,
                            norm_url,
                            canon_ep,
                            stop_fence_ep,
                            reply,
                        } => {
                            let r = state.handle_read_durable_admission_snapshot(
                                &worker_id,
                                &norm_url,
                                &canon_ep,
                                stop_fence_ep.as_deref(),
                                &inventory_epoch_t,
                                &inventory_epoch_dirty_t,
                                &unclean_reconciled_epoch_t,
                            );
                            let _ = reply.send(r);
                        }
                        DbCmd::ReadDurableStopFences { endpoints, reply } => {
                            let r = state.handle_read_durable_stop_fences(
                                &endpoints,
                                &inventory_epoch_t,
                                &inventory_epoch_dirty_t,
                                &unclean_reconciled_epoch_t,
                            );
                            let _ = reply.send(r);
                        }
                        DbCmd::ReadDurableNamedPrepubSnapshot {
                            worker_id,
                            norm_url,
                            canon_ep,
                            admit_op_id,
                            reply,
                        } => {
                            let r = state.handle_read_durable_named_prepub_snapshot(
                                &worker_id,
                                &norm_url,
                                &canon_ep,
                                &admit_op_id,
                                &inventory_epoch_t,
                                &inventory_epoch_dirty_t,
                                &unclean_reconciled_epoch_t,
                            );
                            let _ = reply.send(r);
                        }
                        DbCmd::ReadDurableNamedCommitSnapshot {
                            worker_id,
                            norm_url,
                            canon_ep,
                            stop_fence_ep,
                            admit_op_id,
                            reply,
                        } => {
                            let r = state.handle_read_durable_named_commit_snapshot(
                                &worker_id,
                                norm_url.as_deref(),
                                canon_ep.as_deref(),
                                stop_fence_ep.as_deref(),
                                &admit_op_id,
                                &inventory_epoch_t,
                                &inventory_epoch_dirty_t,
                                &unclean_reconciled_epoch_t,
                            );
                            let _ = reply.send(r);
                        }
                        DbCmd::ReadDurableAdmitReceipt { admit_op_id, reply } => {
                            let r = state.handle_read_durable_admit_receipt(
                                &admit_op_id,
                                &inventory_epoch_t,
                                &inventory_epoch_dirty_t,
                                &unclean_reconciled_epoch_t,
                            );
                            let _ = reply.send(r);
                        }
                        DbCmd::ReadDurableReconciledMembershipSnapshot {
                            worker_ext_keys,
                            admit_op_ids,
                            reply,
                        } => {
                            let r = state.handle_read_durable_reconciled_membership_snapshot(
                                &worker_ext_keys,
                                &admit_op_ids,
                                &inventory_epoch_t,
                                &inventory_epoch_dirty_t,
                                &unclean_reconciled_epoch_t,
                            );
                            let _ = reply.send(r);
                        }
                        DbCmd::ReadDurableAdmissionInventory { reply } => {
                            let r = state.handle_read_durable_admission_inventory(
                                &inventory_epoch_t,
                                &inventory_epoch_dirty_t,
                                &unclean_reconciled_epoch_t,
                            );
                            let _ = reply.send(r);
                        }
                        DbCmd::RefreshVerifiedInventoryEpoch { reply } => {
                            let r = state.handle_refresh_verified_inventory_epoch(
                                &inventory_epoch_t,
                                &inventory_epoch_dirty_t,
                                &unclean_reconciled_epoch_t,
                            );
                            let _ = reply.send(r);
                        }
                        DbCmd::PutResetGuarded {
                            worker_id,
                            url,
                            prev_rec,
                            cleared_rec,
                            meta_batch,
                            reply,
                        } => {
                            let r = state.handle_put_reset_guarded(
                                &worker_id,
                                &url,
                                prev_rec,
                                cleared_rec,
                                meta_batch,
                            );
                            reply.send(r);
                        }
                        DbCmd::PutMetaBlob { key, val, min_rev, skippable_if_closed, reply } => {
                            if skippable_if_closed && reply.is_closed() {
                                continue;
                            }
                            let r = state.handle_put_meta_blob(key, val, min_rev);
                            reply.send(r);
                        }
                        DbCmd::PutMetaBlobsBatch { items, skippable_if_closed, reply } => {
                            if skippable_if_closed && reply.is_closed() {
                                continue;
                            }
                            let r = state.handle_put_meta_blobs_batch(items);
                            reply.send(r);
                        }
                        DbCmd::MigrateMetaBlobsAtomic { groups, reply } => {
                            let r = state.handle_migrate_meta_blobs_atomic(groups);
                            let _ = reply.send(r);
                        }
                        DbCmd::DeleteMetaBlob { key, reply } => {
                            let r = state.handle_delete_meta_blob(key);
                            reply.send(r);
                        }
                        DbCmd::Shutdown { allow_clean_zero, deadline, done_tx } => {
                            allow_clean = allow_clean_zero;
                            shutdown_deadline = deadline;
                            shutdown_done_tx = done_tx;
                            break;
                        }
                        #[cfg(test)]
                        DbCmd::InjectUnresolvedKey { key, reply } => {
                            state.unresolved_keys.insert(key);
                            state.set_dirty(true);
                            reply.send(Ok(()));
                        }
                        #[cfg(test)]
                        DbCmd::ForceDiscardConn { reply } => {
                            state.discard_conn();
                            reply.send(Ok(()));
                        }
                    }
                }
                let out = state.handle_shutdown(
                    allow_clean,
                    shutdown_deadline,
                    &abort_flag_t,
                    &shutdown_commit_state_t,
                    &shutdown_commit_delay_ms_t,
                    &shutdown_hub_t,
                    shutdown_done_tx,
                );
                panic_guard.armed = false;
                out
            })
            .map_err(|e| StoreError::fatal(format!("failed to spawn sqlite thread: {e}")))?;

        let (
            unclean_startup,
            unclean_recovery_epoch,
            unattributable_legacy_safety,
            causal_unattributable_corrupt,
            protected_meta_keys,
            store_instance_id,
            inv_ep,
            crash_ep,
            rec_ep,
        ) =
            match init_rx.recv() {
                Ok(Ok(flags)) => flags,
                Ok(Err(e)) => {
                    let _ = join.join();
                    return Err(e);
                }
                Err(_) => {
                    let _ = join.join();
                    return Err(StoreError::fatal(
                        "sqlite thread exited unexpectedly during startup",
                    ));
                }
            };
        inventory_epoch_atom.store(inv_ep, Ordering::Release);
        unclean_reconciled_epoch_atom.store(rec_ep, Ordering::Release);

        Ok(Self {
            inner: Arc::new(SafetyStoreInner {
                db_path: Some(db_path),
                lock_path: Some(lock_path),
                legacy_json_path: Some(legacy_json_path),
                store_instance_id: Some(store_instance_id),
                inventory_epoch: inventory_epoch_atom,
                inventory_epoch_dirty,
                unclean_crash_epoch: Arc::new(AtomicU64::new(crash_ep)),
                unclean_coverage_reconciled_epoch: unclean_reconciled_epoch_atom,
                unclean_startup,
                unclean_recovery_epoch,
                unattributable_legacy_safety,
                causal_unattributable_corrupt,
                protected_meta_keys: Arc::new(protected_meta_keys),
                records_cache,
                meta_blobs_cache,
                ephemeral_meta_revs: Mutex::new(HashMap::new()),
                ephemeral_mu: Mutex::new(()),
                shutdown_mu: Mutex::new(()),
                shutdown_hub,
                abort_flag,
                shutdown_commit_state,
                dirty_flag,
                cancellable_meta_write_fail_once: AtomicUsize::new(0),
                exec_atomic_ops_fail_once: AtomicUsize::new(0),
                exec_atomic_ops_fail_skip: AtomicUsize::new(0),
                exec_atomic_ops_ambiguous_fault,
                exec_atomic_ops_ambiguous_skip,
                reconcile_readback_fail_once: AtomicUsize::new(0),
                reconcile_readback_fail_skip: AtomicUsize::new(0),
                exec_atomic_ops_delay_ms: AtomicU64::new(0),
                shutdown_commit_delay_ms,
                ctrl: Mutex::new(ThreadControl {
                    tx: Some(cmd_tx),
                    join: Some(join),
                }),
            }),
        })
    }

    pub fn is_ephemeral(&self) -> bool {
        self.inner.db_path.is_none()
    }

    pub fn is_persistent(&self) -> bool {
        !self.is_ephemeral()
    }

    pub fn store_instance_id(&self) -> Option<&str> {
        self.inner.store_instance_id.as_deref()
    }

    pub fn inventory_epoch(&self) -> u64 {
        self.inner.inventory_epoch.load(Ordering::Acquire)
    }

    pub fn is_inventory_epoch_dirty(&self) -> bool {
        self.inner.inventory_epoch_dirty.load(Ordering::Acquire)
    }

    pub fn unclean_crash_epoch(&self) -> u64 {
        self.inner.unclean_crash_epoch.load(Ordering::Acquire)
    }

    pub fn unclean_coverage_reconciled_epoch(&self) -> u64 {
        self.inner
            .unclean_coverage_reconciled_epoch
            .load(Ordering::Acquire)
    }

    pub fn get_worker_ext(&self, worker_id: &str, url: &str) -> Option<WorkerExtRecord> {
        let mk = worker_ext_meta_key(worker_id, url);
        self.get_meta_blob(&mk)
            .and_then(|raw| parse_and_validate_worker_ext_row(&mk, &raw).ok())
            .map(|(_, _, ext)| ext)
    }

    pub fn all_worker_ext_entries(&self) -> Result<Vec<(String, String, WorkerExtRecord)>, StoreError> {
        let mut out = Vec::new();
        for (mk, raw) in self.meta_blobs_with_prefix(WORKER_EXT_PREFIX) {
            let (wid, url, ext) = parse_and_validate_worker_ext_row(&mk, &raw)?;
            out.push((wid, url, ext));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        Ok(out)
    }

    /// Resolve the canonical `WorkerExtRecord` for `(worker_id, canonical_endpoint_key(url))`
    /// across ALL stored raw-URL alias rows. Fails closed if ANY `worker_ext_v1:` row is corrupt
    /// OR if multiple alias rows exist with conflicting registration/pending-admission identity.
    pub fn resolve_worker_ext_by_canon(
        &self,
        worker_id: &str,
        canon_ep: &str,
    ) -> Result<Option<(String, WorkerExtRecord)>, StoreError> {
        let entries = self.all_worker_ext_entries()?;
        resolve_worker_ext_in_entries(&entries, worker_id, canon_ep)
    }

    pub fn get_stop_fence(&self, canon_ep: &str) -> Option<StopFenceRecord> {
        let mk = stop_fence_meta_key(canon_ep);
        self.get_meta_blob(&mk)
            .and_then(|raw| parse_and_validate_stop_fence_row(&mk, &raw).ok())
            .map(|(_, rec)| rec)
    }

    pub fn all_stop_fences(&self) -> Result<Vec<StopFenceRecord>, StoreError> {
        let mut out = Vec::new();
        let mut seen_endpoints: HashSet<String> = HashSet::new();
        let mut active_workers: HashSet<String> = HashSet::new();
        for (mk, raw) in self.meta_blobs_with_prefix(STOP_FENCE_PREFIX) {
            let (key_canon, rec) = parse_and_validate_stop_fence_row(&mk, &raw)?;
            if !seen_endpoints.insert(key_canon.clone()) {
                return Err(StoreError::fatal(format!(
                    "corrupt safety store: duplicate stop_fence_v1 canonical endpoint '{key_canon}'"
                )));
            }
            if rec.active {
                if let Some(ref wid) = rec.worker_id {
                    if !active_workers.insert(wid.clone()) {
                        return Err(StoreError::fatal(format!(
                            "corrupt safety store: multiple active stop fences for worker_id '{wid}'"
                        )));
                    }
                }
            }
            out.push(rec);
        }
        out.sort_by(|a, b| a.endpoint.cmp(&b.endpoint));
        Ok(out)
    }

    pub fn get_admit_reservation(&self, op_id: &str) -> Option<AdmitOpReservation> {
        let mk = admit_op_reservation_meta_key(op_id);
        self.get_meta_blob(&mk)
            .and_then(|raw| parse_and_validate_admit_reservation_row(&mk, &raw).ok())
    }

    pub fn get_admit_receipt(&self, op_id: &str) -> Option<AdmitCommitReceipt> {
        let mk = admit_commit_receipt_meta_key(op_id);
        self.get_meta_blob(&mk)
            .and_then(|raw| parse_and_validate_admit_receipt_row(&mk, &raw).ok())
    }

    /// List ALL unresolved durable pending admissions from verified admission inventory
    /// (`DurableAdmissionInventory::from_verified_snapshot`), enforcing the Default-Deny
    /// 16-state matrix across receipts, reservations, and `worker_ext.pending_admit_op`.
    pub fn all_unresolved_pending_admissions(
        &self,
    ) -> Result<Vec<DurablePendingAdmission>, StoreError> {
        let meta = self.inner.meta_blobs_cache.read().unwrap().clone();
        let inv = DurableAdmissionInventory::from_verified_snapshot(&meta, self.inventory_epoch())?;
        Ok(inv.unresolved_pending)
    }

    pub fn db_path(&self) -> Option<&Path> {
        self.inner.db_path.as_deref()
    }

    pub fn lock_path(&self) -> Option<&Path> {
        self.inner.lock_path.as_deref()
    }

    pub fn legacy_json_path(&self) -> Option<&Path> {
        self.inner.legacy_json_path.as_deref()
    }

    pub fn unclean_startup(&self) -> bool {
        self.inner.unclean_startup
    }

    pub fn unclean_recovery_epoch(&self) -> bool {
        self.inner.unclean_recovery_epoch
    }

    pub fn unattributable_legacy_safety(&self) -> Option<SafetyRecord> {
        self.inner.unattributable_legacy_safety.clone()
    }

    pub fn causal_unattributable_corrupt(&self) -> bool {
        self.inner.causal_unattributable_corrupt
    }

    pub fn is_meta_key_protected(&self, key: &str) -> bool {
        self.inner.protected_meta_keys.contains(key)
    }

    pub fn protected_meta_keys_with_prefix(&self, prefix: &str) -> Vec<String> {
        let mut out: Vec<String> = self
            .inner
            .protected_meta_keys
            .iter()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        out.sort();
        out
    }

    /// Lock-free relative to SQLite I/O: microsecond read from `Arc<RwLock<_>>` snapshot.
    pub fn get(&self, worker_id: &str, url: &str) -> Option<SafetyRecord> {
        let key = worker_safety_key(worker_id, url);
        self.inner.records_cache.read().unwrap().get(&key).cloned()
    }

    pub fn get_meta_blob(&self, key: &str) -> Option<String> {
        self.inner.meta_blobs_cache.read().unwrap().get(key).cloned()
    }

    pub fn meta_blobs_with_prefix(&self, prefix: &str) -> Vec<(String, String)> {
        self.inner
            .meta_blobs_cache
            .read()
            .unwrap()
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// Return all distinct normalized upstream URLs present in persisted `worker_safety` rows
    /// (`wid|url`) so unclean recovery arms fences even for URLs temporarily absent from startup
    /// config. Uses `rsplit_once('|')` + scheme verification so historical worker IDs containing
    /// `|` characters never corrupt the extracted URL (Review Code R8 H2 + R9 M1).
    pub fn all_worker_safety_urls(&self) -> Vec<String> {
        let mut urls: HashSet<String> = HashSet::new();
        for key in self.inner.records_cache.read().unwrap().keys() {
            if let Some((_, url)) = key.rsplit_once('|') {
                if url.starts_with("http://") || url.starts_with("https://") {
                    urls.insert(url.to_string());
                }
            }
        }
        urls.into_iter().collect()
    }

    /// Return all persisted `(worker_id, exact_url, SafetyRecord)` rows so the rollback gate can
    /// verify exact `main`-compatible `worker_safety` keys verbatim.
    pub fn all_worker_safety_entries(&self) -> Vec<(String, String, SafetyRecord)> {
        self.inner
            .records_cache
            .read()
            .unwrap()
            .iter()
            .filter_map(|(key, rec)| {
                let (wid, url) = key.rsplit_once('|')?;
                if url.starts_with("http://") || url.starts_with("https://") {
                    Some((wid.to_string(), url.to_string(), rec.clone()))
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn put_meta_blob(&self, key: &str, val: &str) -> Result<(), StoreError> {
        let _ = self.put_meta_blob_inner(key, val, None)?;
        Ok(())
    }

    pub fn put_meta_blob_monotone(&self, key: &str, rev: u64, val: &str) -> Result<bool, StoreError> {
        self.put_meta_blob_inner(key, val, Some(rev))
    }

    /// Atomically write canonical migrated meta blobs and delete their paired source alias keys
    /// in ONE SQLite transaction so a crash or I/O error between write and delete can never cause
    /// double-counted debt on restart (Review Code R11 M1). Any group whose destination key is
    /// protected is skipped in full (preserving source aliases on disk) and excluded from the
    /// returned list of committed destination keys (Review ItemA-R1 H1).
    pub fn migrate_meta_blobs_atomic(
        &self,
        groups: Vec<(String, u64, String, Vec<String>)>,
    ) -> Result<Vec<String>, StoreError> {
        if groups.is_empty() {
            return Ok(Vec::new());
        }
        if self.is_ephemeral() {
            let _g = self.inner.ephemeral_mu.lock().unwrap();
            let mut revs = self.inner.ephemeral_meta_revs.lock().unwrap();
            let mut cache = self.inner.meta_blobs_cache.write().unwrap();
            let mut committed = Vec::with_capacity(groups.len());
            for (k, rev, v, del_keys) in groups {
                committed.push(k.clone());
                revs.insert(k.clone(), rev);
                cache.insert(k, v);
                for dk in del_keys {
                    revs.remove(&dk);
                    cache.remove(&dk);
                }
            }
            return Ok(committed);
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = mpsc::sync_channel(1);
        tx.send(DbCmd::MigrateMetaBlobsAtomic {
            groups,
            reply: rtx,
        })
        .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
        rrx.recv()
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    fn put_meta_blob_inner(
        &self,
        key: &str,
        val: &str,
        min_rev: Option<u64>,
    ) -> Result<bool, StoreError> {
        if self.is_ephemeral() {
            let _g = self.inner.ephemeral_mu.lock().unwrap();
            if let Some(rev) = min_rev {
                let mut revs = self.inner.ephemeral_meta_revs.lock().unwrap();
                if revs.get(key).is_some_and(|&cur| rev <= cur) {
                    return Ok(false);
                }
                revs.insert(key.to_string(), rev);
            }
            self.inner
                .meta_blobs_cache
                .write()
                .unwrap()
                .insert(key.to_string(), val.to_string());
            return Ok(true);
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = mpsc::sync_channel(1);
        tx.send(DbCmd::PutMetaBlob {
            key: key.to_string(),
            val: val.to_string(),
            min_rev,
            skippable_if_closed: false,
            reply: MetaReplyTx::Sync(rtx),
        })
        .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
        rrx.recv()
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    pub fn put_meta_blobs_monotone_batch(
        &self,
        items: Vec<(String, u64, String)>,
    ) -> Result<Vec<(String, u64)>, StoreError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if self.is_ephemeral() {
            return self.put_meta_blobs_batch_ephemeral(items);
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = mpsc::sync_channel(1);
        tx.send(DbCmd::PutMetaBlobsBatch {
            items,
            skippable_if_closed: false,
            reply: BatchMetaReplyTx::Sync(rtx),
        })
        .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
        rrx.recv()
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    pub async fn put_meta_blobs_monotone_batch_async(
        &self,
        items: Vec<(String, u64, String)>,
    ) -> Result<Vec<(String, u64)>, StoreError> {
        self.put_meta_blobs_monotone_batch_async_inner(items, false)
            .await
    }

    pub async fn put_meta_blobs_monotone_batch_cancellable_async(
        &self,
        items: Vec<(String, u64, String)>,
    ) -> Result<Vec<(String, u64)>, StoreError> {
        let mut cur = self
            .inner
            .cancellable_meta_write_fail_once
            .load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_sub(1) else {
                break;
            };
            match self.inner.cancellable_meta_write_fail_once.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Err(StoreError::runtime(
                        "injected transient cancellable sqlite meta write failure",
                    ));
                }
                Err(actual) => cur = actual,
            }
        }
        self.put_meta_blobs_monotone_batch_async_inner(items, true)
            .await
    }

    fn put_meta_blobs_batch_ephemeral(
        &self,
        items: Vec<(String, u64, String)>,
    ) -> Result<Vec<(String, u64)>, StoreError> {
        let _g = self.inner.ephemeral_mu.lock().unwrap();
        for (key, _, _) in &items {
            if self.inner.protected_meta_keys.contains(key) {
                return Err(StoreError::runtime(format!(
                    "protected meta key refused overwrite: {key}"
                )));
            }
        }
        let mut revs = self.inner.ephemeral_meta_revs.lock().unwrap();
        let mut cache = self.inner.meta_blobs_cache.write().unwrap();
        let mut covered = Vec::with_capacity(items.len());
        for (key, rev, val) in items {
            covered.push((key.clone(), rev));
            if revs.get(&key).is_some_and(|&cur| rev <= cur) {
                continue;
            }
            revs.insert(key.clone(), rev);
            cache.insert(key, val);
        }
        Ok(covered)
    }

    async fn put_meta_blobs_monotone_batch_async_inner(
        &self,
        items: Vec<(String, u64, String)>,
        skippable_if_closed: bool,
    ) -> Result<Vec<(String, u64)>, StoreError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if self.is_ephemeral() {
            return self.put_meta_blobs_batch_ephemeral(items);
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::PutMetaBlobsBatch {
            items,
            skippable_if_closed,
            reply: BatchMetaReplyTx::Async(rtx),
        };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    pub async fn put_meta_blob_monotone_async(
        &self,
        key: &str,
        rev: u64,
        val: &str,
    ) -> Result<bool, StoreError> {
        self.put_meta_blob_monotone_async_inner(key, rev, val, false)
            .await
    }

    /// Test-only fault injection: make the next `n` calls to
    /// `put_meta_blob_monotone_cancellable_async` fail with a transient SQLite runtime error.
    pub fn set_cancellable_meta_write_fail_count(&self, n: usize) {
        self.inner
            .cancellable_meta_write_fail_once
            .store(n, Ordering::Release);
    }

    /// Background best-effort monotone meta write (used by `spawn_url_credit_debt_flush`):
    /// if the caller cancels (e.g. on `SIGTERM` when shutdown Step 4.4 takes over flushing all
    /// dirty URLs), a still-queued command whose reply channel is closed is skipped immediately
    /// instead of burning `N * 5s` busy waits ahead of Step 4.4.
    pub async fn put_meta_blob_monotone_cancellable_async(
        &self,
        key: &str,
        rev: u64,
        val: &str,
    ) -> Result<bool, StoreError> {
        let mut cur = self
            .inner
            .cancellable_meta_write_fail_once
            .load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_sub(1) else {
                break;
            };
            match self.inner.cancellable_meta_write_fail_once.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Err(StoreError::runtime(
                        "injected transient cancellable sqlite meta write failure",
                    ));
                }
                Err(actual) => cur = actual,
            }
        }
        self.put_meta_blob_monotone_async_inner(key, rev, val, true)
            .await
    }

    async fn put_meta_blob_monotone_async_inner(
        &self,
        key: &str,
        rev: u64,
        val: &str,
        skippable_if_closed: bool,
    ) -> Result<bool, StoreError> {
        if self.is_ephemeral() {
            return self.put_meta_blob_inner(key, val, Some(rev));
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::PutMetaBlob {
            key: key.to_string(),
            val: val.to_string(),
            min_rev: Some(rev),
            skippable_if_closed,
            reply: MetaReplyTx::Async(rtx),
        };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    fn get_tx(&self) -> Result<mpsc::SyncSender<DbCmd>, StoreError> {
        self.inner
            .ctrl
            .lock()
            .unwrap()
            .tx
            .clone()
            .ok_or_else(|| StoreError::runtime("safety store already shut down"))
    }

    pub fn is_dirty(&self) -> bool {
        self.inner.dirty_flag.load(Ordering::Acquire)
    }

    pub fn put_record(
        &self,
        worker_id: &str,
        url: &str,
        rec: &SafetyRecord,
    ) -> Result<(), StoreError> {
        self.put_record_with_meta(worker_id, url, rec, None)
    }

    pub fn put_record_with_meta(
        &self,
        worker_id: &str,
        url: &str,
        rec: &SafetyRecord,
        meta_blob: Option<(String, String)>,
    ) -> Result<(), StoreError> {
        self.put_record_with_meta_and_alias_clear(worker_id, url, rec, meta_blob, None)
    }

    pub fn put_record_with_meta_and_alias_clear(
        &self,
        worker_id: &str,
        url: &str,
        rec: &SafetyRecord,
        meta_blob: Option<(String, String)>,
        alias_clear: Option<AliasLatchClear>,
    ) -> Result<(), StoreError> {
        if self.is_ephemeral() {
            let _g = self.inner.ephemeral_mu.lock().unwrap();
            let key = worker_safety_key(worker_id, url);
            let mut cache = self.inner.records_cache.write().unwrap();
            cache.insert(key.clone(), rec.normalized());
            if let Some(clear) = alias_clear.filter(|c| c.any()) {
                let target_canon = crate::auth::canonical_endpoint_key(url)
                    .unwrap_or_else(|_| url.to_string());
                let alias_keys: Vec<String> = cache
                    .keys()
                    .filter(|pk| {
                        *pk != &key
                            && pk.rsplit_once('|').is_some_and(|(_, p_url)| {
                                crate::auth::canonical_endpoint_key(p_url)
                                    .unwrap_or_else(|_| p_url.to_string())
                                    == target_canon
                            })
                    })
                    .cloned()
                    .collect();
                for ak in alias_keys {
                    if let Some(existing) = cache.get_mut(&ak) {
                        if clear.maint {
                            existing.maint = false;
                        }
                        if clear.zero_capacity_latched {
                            existing.zero_capacity_latched = false;
                        }
                        if clear.uncertain_safety {
                            existing.uncertain_safety = false;
                        }
                        if clear.uncertain_tier_safety {
                            existing.uncertain_tier_safety = false;
                        }
                    }
                }
            }
            drop(cache);
            if let Some((mk, mv)) = meta_blob {
                self.inner.meta_blobs_cache.write().unwrap().insert(mk, mv);
            }
            return Ok(());
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = mpsc::sync_channel(1);
        tx.send(DbCmd::PutRecord {
            worker_id: worker_id.to_string(),
            url: url.to_string(),
            rec: rec.normalized(),
            meta_blob,
            extra_meta_blobs: Vec::new(),
            alias_clear,
            alias_restore: None,
            reply: ReplyTx::Sync(rtx),
        })
        .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
        rrx.recv()
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    pub async fn put_record_async(
        &self,
        worker_id: &str,
        url: &str,
        rec: &SafetyRecord,
    ) -> Result<(), StoreError> {
        self.put_record_async_with_meta(worker_id, url, rec, None).await
    }

    pub async fn put_record_async_with_meta(
        &self,
        worker_id: &str,
        url: &str,
        rec: &SafetyRecord,
        meta_blob: Option<(String, String)>,
    ) -> Result<(), StoreError> {
        self.put_record_async_with_meta_and_alias_clear(worker_id, url, rec, meta_blob, None)
            .await
    }

    pub async fn put_record_async_with_meta_and_alias_clear(
        &self,
        worker_id: &str,
        url: &str,
        rec: &SafetyRecord,
        meta_blob: Option<(String, String)>,
        alias_clear: Option<AliasLatchClear>,
    ) -> Result<(), StoreError> {
        self.put_record_async_inner(worker_id, url, rec, meta_blob, Vec::new(), alias_clear, None)
            .await
    }

    pub async fn put_record_async_with_meta_ext_and_alias_clear(
        &self,
        worker_id: &str,
        url: &str,
        rec: &SafetyRecord,
        meta_blob: Option<(String, String)>,
        extra_meta_blobs: Vec<(String, String)>,
        alias_clear: Option<AliasLatchClear>,
    ) -> Result<(), StoreError> {
        self.put_record_async_inner(
            worker_id,
            url,
            rec,
            meta_blob,
            extra_meta_blobs,
            alias_clear,
            None,
        )
        .await
    }

    pub async fn put_record_async_with_alias_restore(
        &self,
        worker_id: &str,
        url: &str,
        rec: &SafetyRecord,
        alias_restore: Vec<(String, SafetyRecord)>,
    ) -> Result<(), StoreError> {
        self.put_record_async_inner(
            worker_id,
            url,
            rec,
            None,
            Vec::new(),
            None,
            Some(alias_restore),
        )
        .await
    }

    async fn put_record_async_inner(
        &self,
        worker_id: &str,
        url: &str,
        rec: &SafetyRecord,
        meta_blob: Option<(String, String)>,
        extra_meta_blobs: Vec<(String, String)>,
        alias_clear: Option<AliasLatchClear>,
        alias_restore: Option<Vec<(String, SafetyRecord)>>,
    ) -> Result<(), StoreError> {
        if self.is_ephemeral() {
            let _g = self.inner.ephemeral_mu.lock().unwrap();
            let key = worker_safety_key(worker_id, url);
            let mut cache = self.inner.records_cache.write().unwrap();
            if let Some(dl) = alias_clear.and_then(|c| c.deadline_mono) {
                if crate::engine::monotonic_now() > dl {
                    return Err(StoreError::runtime(
                        "staged clearance expired before sqlite commit",
                    ));
                }
            }
            cache.insert(key.clone(), rec.normalized());
            if let Some(restores) = alias_restore {
                let restore_key = format!("{STAGEB_RESTORE_PREFIX}{key}");
                let mut mcache = self.inner.meta_blobs_cache.write().unwrap();
                if let Some(raw) = mcache.remove(&restore_key) {
                    if let Ok(preimages) = parse_stageb_restore_preimages(&restore_key, &raw) {
                        for (pk, pre_rec) in preimages {
                            let merged = SafetyRecord::merge_restrictive(cache.get(&pk), &pre_rec.normalized());
                            cache.insert(pk, merged);
                        }
                    }
                }
                drop(mcache);
                for (ak, prev) in restores {
                    if ak != key {
                        let merged = SafetyRecord::merge_restrictive(cache.get(&ak), &prev.normalized());
                        cache.insert(ak, merged);
                    }
                }
            } else if let Some(clear) = alias_clear.filter(|c| c.any()) {
                let target_canon = crate::auth::canonical_endpoint_key(url)
                    .unwrap_or_else(|_| url.to_string());
                let alias_keys: Vec<String> = cache
                    .keys()
                    .filter(|pk| {
                        *pk != &key
                            && pk.rsplit_once('|').is_some_and(|(_, p_url)| {
                                crate::auth::canonical_endpoint_key(p_url)
                                    .unwrap_or_else(|_| p_url.to_string())
                                    == target_canon
                            })
                    })
                    .cloned()
                    .collect();
                for ak in alias_keys {
                    if let Some(existing) = cache.get_mut(&ak) {
                        if clear.maint {
                            existing.maint = false;
                        }
                        if clear.zero_capacity_latched {
                            existing.zero_capacity_latched = false;
                        }
                        if clear.uncertain_safety {
                            existing.uncertain_safety = false;
                        }
                        if clear.uncertain_tier_safety {
                            existing.uncertain_tier_safety = false;
                        }
                    }
                }
            }
            drop(cache);
            if let Some((mk, mv)) = meta_blob {
                self.inner.meta_blobs_cache.write().unwrap().insert(mk, mv);
            }
            if !extra_meta_blobs.is_empty() {
                let mut mcache = self.inner.meta_blobs_cache.write().unwrap();
                for (ek, ev) in extra_meta_blobs {
                    mcache.insert(ek, ev);
                }
            }
            return Ok(());
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::PutRecord {
            worker_id: worker_id.to_string(),
            url: url.to_string(),
            rec: rec.normalized(),
            meta_blob,
            extra_meta_blobs,
            alias_clear,
            alias_restore,
            reply: ReplyTx::Async(rtx),
        };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    fn exec_atomic_ops_ephemeral(&self, ops: Vec<AtomicStoreOp>) -> Result<(), StoreError> {
        if ops.is_empty() {
            return Ok(());
        }
        validate_atomic_batch_admission_cas_isolation(&ops)?;
        let _g = self.inner.ephemeral_mu.lock().unwrap();
        let mut records = self.inner.records_cache.read().unwrap().clone();
        let mut meta = self.inner.meta_blobs_cache.read().unwrap().clone();
        let mut next_inv: Option<u64> = None;
        let mut next_rec: Option<u64> = None;
        let mut touched_cas_ops: Vec<PostBatchCasExpectation> = Vec::new();
        for op in ops {
            match op {
                AtomicStoreOp::UpsertSafety { worker_id, url, rec } => {
                    records.insert(worker_safety_key(&worker_id, &url), rec.normalized());
                }
                AtomicStoreOp::SetMeta { key, val } => {
                    if self.inner.protected_meta_keys.contains(&key) {
                        return Err(StoreError::runtime(format!("protected_meta_key:{key}")));
                    }
                    meta.insert(key, val);
                }
                AtomicStoreOp::UpdateWorkerExtIfCommittedEpoch {
                    key,
                    expected_committed_reg_epoch,
                    val,
                } => {
                    if self.inner.protected_meta_keys.contains(&key) {
                        return Err(StoreError::runtime(format!("protected_meta_key:{key}")));
                    }
                    match meta.get(&key) {
                        Some(existing_raw) => {
                            let (_, _, existing) =
                                parse_and_validate_worker_ext_row(&key, existing_raw).map_err(
                                    |e| {
                                        StoreError::runtime(format!(
                                            "worker_ext_cas_corrupt:{key}:{}",
                                            e.message
                                        ))
                                    },
                                )?;
                            if !existing.committed_registered
                                || existing.committed_reg_epoch != expected_committed_reg_epoch
                            {
                                return Err(StoreError::runtime(format!(
                                    "worker_ext_cas_mismatch:{key}:committed={},epoch={},expected={expected_committed_reg_epoch}",
                                    existing.committed_registered,
                                    existing.committed_reg_epoch
                                )));
                            }
                        }
                        None => {
                            if expected_committed_reg_epoch != 0 {
                                return Err(StoreError::runtime(format!(
                                    "worker_ext_cas_mismatch:{key}:missing,expected={expected_committed_reg_epoch}"
                                )));
                            }
                        }
                    }
                    meta.insert(key, val);
                }
                AtomicStoreOp::InsertMetaAbsentOnly { key, val } => {
                    if self.inner.protected_meta_keys.contains(&key) {
                        return Err(StoreError::runtime(format!("protected_meta_key:{key}")));
                    }
                    if meta.contains_key(&key) {
                        return Err(StoreError::runtime("admit_op_id_already_used"));
                    }
                    meta.insert(key, val);
                }
                AtomicStoreOp::InsertMetaImmutableOrIdentical { key, val } => {
                    if self.inner.protected_meta_keys.contains(&key) {
                        return Err(StoreError::runtime(format!("protected_meta_key:{key}")));
                    }
                    if let Some(existing) = meta.get(&key) {
                        if existing != &val {
                            return Err(StoreError::runtime("immutable_meta_conflict"));
                        }
                    } else {
                        meta.insert(key, val);
                    }
                }
                AtomicStoreOp::InsertMetaOrIgnore { key, val } => {
                    if self.inner.protected_meta_keys.contains(&key) {
                        return Err(StoreError::runtime(format!("protected_meta_key:{key}")));
                    }
                    meta.entry(key).or_insert(val);
                }
                AtomicStoreOp::DeleteMeta { key } => {
                    if !self.inner.protected_meta_keys.contains(&key) {
                        meta.remove(&key);
                    }
                }
                AtomicStoreOp::ClearPendingAdmitWhere { op_id, router_run_id } => {
                    let keys: Vec<String> = meta
                        .keys()
                        .filter(|k| k.starts_with(WORKER_EXT_PREFIX))
                        .cloned()
                        .collect();
                    for mk in keys {
                        if let Some(raw) = meta.get(&mk).cloned() {
                            let (_, _, mut ext) = parse_and_validate_worker_ext_row(&mk, &raw)?;
                            if ext.pending_admit_op.as_deref() == Some(op_id.as_str())
                                && ext.pending_admit_run_id.as_deref()
                                    == Some(router_run_id.as_str())
                            {
                                ext.pending_admit_op = None;
                                ext.pending_admit_run_id = None;
                                let s = serde_json::to_string(&ext).map_err(|e| {
                                    StoreError::runtime(format!("serialize worker_ext failed: {e}"))
                                })?;
                                meta.insert(mk, s);
                            }
                        }
                    }
                }
                AtomicStoreOp::AbortReservationIfNoReceipt {
                    op_id,
                    aborted_reservation,
                    clear_pending_run_id,
                    allow_absent_insert,
                } => {
                    if !is_valid_op_token(&op_id)
                        || aborted_reservation.admit_op_id != op_id
                        || aborted_reservation.state != "ABORTED"
                    {
                        return Err(StoreError::runtime(format!(
                            "invalid AbortReservationIfNoReceipt payload for '{op_id}'"
                        )));
                    }
                    let rcpt_key = admit_commit_receipt_meta_key(&op_id);
                    let resv_key = admit_op_reservation_meta_key(&op_id);
                    if self.inner.protected_meta_keys.contains(&rcpt_key)
                        || self.inner.protected_meta_keys.contains(&resv_key)
                    {
                        return Err(StoreError::runtime(format!("protected_meta_key:{resv_key}")));
                    }
                    let ab_val = serde_json::to_string(&aborted_reservation).map_err(|e| {
                        StoreError::runtime(format!("serialize aborted reservation failed: {e}"))
                    })?;
                    let parsed_aborted =
                        parse_and_validate_admit_reservation_row(&resv_key, &ab_val)?;
                    if let Some(raw_rcpt) = meta.get(&rcpt_key) {
                        let _ = parse_and_validate_admit_receipt_row(&rcpt_key, raw_rcpt)?;
                        return Err(StoreError::receipt_already_committed(format!(
                            "already_committed: immutable receipt exists for admit_op_id '{op_id}'"
                        )));
                    }
                    let mut existing_aborted_resv: Option<AdmitOpReservation> = None;
                    match meta.get(&resv_key) {
                        Some(raw_resv) => {
                            let existing =
                                parse_and_validate_admit_reservation_row(&resv_key, raw_resv)?;
                            if existing.state == "COMMITTED" {
                                return Err(StoreError::receipt_already_committed(format!(
                                    "already_committed: reservation already COMMITTED for '{op_id}'"
                                )));
                            }
                            if existing.state != "RESERVED" && existing.state != "ABORTED" {
                                return Err(StoreError::runtime(format!(
                                    "abort_reservation_cas_mismatch: op_id='{op_id}', state='{}'",
                                    existing.state
                                )));
                            }
                            if !reservations_match_identity(&existing, &aborted_reservation)? {
                                return Err(StoreError::runtime(format!(
                                    "abort_reservation_payload_mismatch: op_id='{op_id}', existing_worker='{}', req_worker='{}'",
                                    existing.worker_id, aborted_reservation.worker_id
                                )));
                            }
                            if existing.state == "ABORTED" {
                                existing_aborted_resv = Some(existing);
                            }
                        }
                        None => {
                            if !allow_absent_insert {
                                return Err(StoreError::runtime(format!(
                                    "abort_reservation_missing: op_id='{op_id}'"
                                )));
                            }
                        }
                    }
                    let expected_reservation = if let Some(existing_aborted) = existing_aborted_resv
                    {
                        // Already-ABORTED replay MUST NEVER mutate or silently repair
                        // contradictory residual `pending_admit_op` rows! Fail closed if ANY
                        // `worker_ext` row across ALL runs/aliases references this `op_id`.
                        for (mk, raw) in &meta {
                            if !mk.starts_with(WORKER_EXT_PREFIX) {
                                continue;
                            }
                            let (wid, raw_url, ext) = parse_and_validate_worker_ext_row(mk, raw)?;
                            if ext.pending_admit_op.as_deref() == Some(op_id.as_str()) {
                                return Err(StoreError::corrupt_contradictory_admission_state(
                                    format!(
                                        "aborted_vs_pending_ext: already-ABORTED reservation for '{op_id}' has contradictory residual worker_ext.pending_admit_op on worker_id='{wid}', url='{raw_url}', pending_run_id='{}'",
                                        ext.pending_admit_run_id.as_deref().unwrap_or("")
                                    ),
                                ));
                            }
                        }
                        existing_aborted
                    } else {
                        meta.insert(resv_key, ab_val);
                        if let Some(run_id) = clear_pending_run_id {
                            let keys: Vec<String> = meta
                                .keys()
                                .filter(|k| k.starts_with(WORKER_EXT_PREFIX))
                                .cloned()
                                .collect();
                            for mk in keys {
                                if let Some(raw) = meta.get(&mk).cloned() {
                                    let (_, _, mut ext) =
                                        parse_and_validate_worker_ext_row(&mk, &raw)?;
                                    if ext.pending_admit_op.as_deref() == Some(op_id.as_str())
                                        && ext.pending_admit_run_id.as_deref()
                                            == Some(run_id.as_str())
                                    {
                                        ext.pending_admit_op = None;
                                        ext.pending_admit_run_id = None;
                                        let s = serde_json::to_string(&ext).map_err(|e| {
                                            StoreError::runtime(format!(
                                                "serialize worker_ext failed: {e}"
                                            ))
                                        })?;
                                        meta.insert(mk, s);
                                    }
                                }
                            }
                        }
                        parsed_aborted
                    };
                    touched_cas_ops.push(PostBatchCasExpectation::Aborted {
                        op_id,
                        expected_reservation,
                    });
                }
                AtomicStoreOp::CommitAdmissionIfReserved {
                    op_id,
                    committed_reservation,
                    receipt,
                } => {
                    if !is_valid_op_token(&op_id)
                        || committed_reservation.admit_op_id != op_id
                        || committed_reservation.state != "COMMITTED"
                        || receipt.admit_op_id != op_id
                        || committed_reservation.worker_id != receipt.worker_id
                        || committed_reservation.expected_admit_gen != receipt.expected_admit_gen
                        || committed_reservation.router_run_id != receipt.router_run_id
                    {
                        return Err(StoreError::runtime(format!(
                            "invalid CommitAdmissionIfReserved payload for '{op_id}'"
                        )));
                    }
                    let resv_key = admit_op_reservation_meta_key(&op_id);
                    let rcpt_key = admit_commit_receipt_meta_key(&op_id);
                    if self.inner.protected_meta_keys.contains(&resv_key)
                        || self.inner.protected_meta_keys.contains(&rcpt_key)
                    {
                        return Err(StoreError::runtime(format!("protected_meta_key:{resv_key}")));
                    }
                    let Some(raw_resv) = meta.get(&resv_key) else {
                        return Err(StoreError::runtime(format!(
                            "commit_admission_reservation_missing:{op_id}"
                        )));
                    };
                    let existing_resv =
                        parse_and_validate_admit_reservation_row(&resv_key, raw_resv)?;
                    if existing_resv.state != "RESERVED" {
                        return Err(StoreError::runtime(format!(
                            "commit_admission_reservation_not_reserved:{op_id}:state={}",
                            existing_resv.state
                        )));
                    }
                    let rcpt_canon = crate::auth::canonical_endpoint_key(&receipt.url).map_err(
                        |e| {
                            StoreError::runtime(format!(
                                "commit_admission_invalid_receipt_url:{op_id}:{e}"
                            ))
                        },
                    )?;
                    let comm_ep_matches = match committed_reservation.url.as_deref() {
                        Some(u) => {
                            crate::auth::canonical_endpoint_key(u)
                                .ok()
                                .as_deref()
                                == Some(rcpt_canon.as_str())
                        }
                        None => existing_resv.url.is_none(),
                    };
                    let resv_ep_matches = existing_resv.url.as_deref().is_none_or(|u| {
                        crate::auth::canonical_endpoint_key(u)
                            .ok()
                            .as_deref()
                            == Some(rcpt_canon.as_str())
                    });
                    if existing_resv.worker_id != committed_reservation.worker_id
                        || existing_resv.expected_admit_gen
                            != committed_reservation.expected_admit_gen
                        || existing_resv.router_run_id != committed_reservation.router_run_id
                        || !resv_ep_matches
                        || !comm_ep_matches
                    {
                        return Err(StoreError::runtime(format!(
                            "commit_admission_reservation_mismatch:{op_id}"
                        )));
                    }
                    if meta.contains_key(&rcpt_key) {
                        return Err(StoreError::corrupt_contradictory_admission_state(format!(
                            "receipt_vs_reserved: receipt already exists while reservation is RESERVED for '{op_id}'"
                        )));
                    }
                    let resv_val = serde_json::to_string(&committed_reservation).map_err(|e| {
                        StoreError::runtime(format!("serialize committed reservation failed: {e}"))
                    })?;
                    let rcpt_val = serde_json::to_string(&receipt).map_err(|e| {
                        StoreError::runtime(format!("serialize admit receipt failed: {e}"))
                    })?;
                    let expected_reservation =
                        parse_and_validate_admit_reservation_row(&resv_key, &resv_val)?;
                    let expected_receipt =
                        parse_and_validate_admit_receipt_row(&rcpt_key, &rcpt_val)?;
                    meta.insert(resv_key, resv_val);
                    meta.insert(rcpt_key, rcpt_val);
                    touched_cas_ops.push(PostBatchCasExpectation::Committed {
                        op_id,
                        expected_reservation,
                        expected_receipt,
                    });
                }
                AtomicStoreOp::SetInventoryEpoch { expected_prev, next } => {
                    let cur_ep = parse_strict_epoch_u64(
                        INVENTORY_EPOCH_META_KEY,
                        meta.get(INVENTORY_EPOCH_META_KEY),
                    )?;
                    if cur_ep != expected_prev {
                        return Err(StoreError::stale_inventory_epoch(format!(
                            "inventory_epoch_cas_mismatch: durable={cur_ep}, expected_prev={expected_prev}, next={next}"
                        )));
                    }
                    if next <= expected_prev {
                        return Err(StoreError::runtime(format!(
                            "inventory_epoch_non_monotonic: expected_prev={expected_prev}, next={next}"
                        )));
                    }
                    meta.insert(INVENTORY_EPOCH_META_KEY.to_string(), next.to_string());
                    next_inv = Some(next);
                }
                AtomicStoreOp::SetUncleanCoverageReconciledEpoch(ep) => {
                    meta.insert(
                        UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY.to_string(),
                        ep.to_string(),
                    );
                    next_rec = Some(ep);
                }
            }
        }
        if !touched_cas_ops.is_empty() {
            verify_post_batch_admission_invariants(&meta, &touched_cas_ops)?;
        }
        *self.inner.records_cache.write().unwrap() = records;
        *self.inner.meta_blobs_cache.write().unwrap() = meta;
        if let Some(ep) = next_inv {
            self.inner.inventory_epoch.store(ep, Ordering::Release);
        }
        if let Some(ep) = next_rec {
            self.inner
                .unclean_coverage_reconciled_epoch
                .store(ep, Ordering::Release);
        }
        Ok(())
    }

    pub fn exec_atomic_ops(&self, ops: Vec<AtomicStoreOp>) -> Result<(), StoreError> {
        if ops.is_empty() {
            return Ok(());
        }
        if self.is_ephemeral() {
            return self.exec_atomic_ops_ephemeral(ops);
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = mpsc::sync_channel(1);
        tx.send(DbCmd::ExecAtomicOps {
            ops,
            reply: ReplyTx::Sync(rtx),
        })
        .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
        rrx.recv()
            .map_err(|_| StoreError::commit_unknown("sqlite thread dropped reply"))?
    }

    /// Test-only fault injection: make the next `n` calls to `exec_atomic_ops_async`
    /// fail with a definitive pre-commit transient SQLite runtime error.
    pub fn set_exec_atomic_ops_fail_count(&self, n: usize) {
        self.inner
            .exec_atomic_ops_fail_skip
            .store(0, Ordering::Release);
        self.inner
            .exec_atomic_ops_fail_once
            .store(n, Ordering::Release);
    }

    /// Test-only fault injection: skip `skip` `exec_atomic_ops_async` calls, then fail the next
    /// `count` calls with a definitive pre-commit transient SQLite runtime error.
    pub fn set_exec_atomic_ops_fail_after(&self, skip: usize, count: usize) {
        self.inner
            .exec_atomic_ops_fail_skip
            .store(skip, Ordering::Release);
        self.inner
            .exec_atomic_ops_fail_once
            .store(count, Ordering::Release);
    }

    /// Test-only fault injection: trigger one ambiguous commit outcome on the next SQLite
    /// `exec_atomic_ops` transaction.
    pub fn set_exec_atomic_ops_ambiguous_fault(&self, mode: ExecAtomicOpsFaultMode) {
        self.inner
            .exec_atomic_ops_ambiguous_skip
            .store(0, Ordering::Release);
        self.inner
            .exec_atomic_ops_ambiguous_fault
            .store(mode as u8, Ordering::Release);
    }

    /// Test-only fault injection: skip `skip` SQLite `exec_atomic_ops` transactions, then trigger
    /// one ambiguous commit outcome on the next transaction.
    pub fn set_exec_atomic_ops_ambiguous_fault_after(
        &self,
        skip: usize,
        mode: ExecAtomicOpsFaultMode,
    ) {
        self.inner
            .exec_atomic_ops_ambiguous_skip
            .store(skip, Ordering::Release);
        self.inner
            .exec_atomic_ops_ambiguous_fault
            .store(mode as u8, Ordering::Release);
    }

    /// Test-only fault injection: make the next `n` durable readback calls fail
    /// (simulating unreadable/mismatched store).
    pub fn set_reconcile_readback_fail_count(&self, n: usize) {
        self.inner
            .reconcile_readback_fail_skip
            .store(0, Ordering::Release);
        self.inner
            .reconcile_readback_fail_once
            .store(n, Ordering::Release);
    }

    /// Test-only fault injection: allow the next `skip_reads` durable readback calls to succeed,
    /// then fail the following `fail_count` readback calls.
    pub fn inject_readback_failure_after_skips(&self, skip_reads: usize, fail_count: usize) {
        self.inner
            .reconcile_readback_fail_skip
            .store(skip_reads, Ordering::Release);
        self.inner
            .reconcile_readback_fail_once
            .store(fail_count, Ordering::Release);
    }

    /// Test-only delay injection: sleep `ms` milliseconds before submitting `exec_atomic_ops_async`.
    pub fn set_exec_atomic_ops_delay_ms(&self, ms: u64) {
        self.inner
            .exec_atomic_ops_delay_ms
            .store(ms, Ordering::Release);
    }

    pub async fn exec_atomic_ops_async(&self, ops: Vec<AtomicStoreOp>) -> Result<(), StoreError> {
        if ops.is_empty() {
            return Ok(());
        }
        let delay_ms = self.inner.exec_atomic_ops_delay_ms.load(Ordering::Acquire);
        if delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        }
        if self.inner.exec_atomic_ops_fail_once.load(Ordering::Acquire) > 0 {
            let mut skipped = false;
            let mut cur_skip = self.inner.exec_atomic_ops_fail_skip.load(Ordering::Acquire);
            while let Some(next_skip) = cur_skip.checked_sub(1) {
                match self.inner.exec_atomic_ops_fail_skip.compare_exchange_weak(
                    cur_skip,
                    next_skip,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        skipped = true;
                        break;
                    }
                    Err(actual) => cur_skip = actual,
                }
            }
            if !skipped {
                let mut cur = self.inner.exec_atomic_ops_fail_once.load(Ordering::Acquire);
                loop {
                    let Some(next) = cur.checked_sub(1) else {
                        break;
                    };
                    match self.inner.exec_atomic_ops_fail_once.compare_exchange_weak(
                        cur,
                        next,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            return Err(StoreError::runtime(
                                "injected transient atomic ops sqlite failure",
                            ));
                        }
                        Err(actual) => cur = actual,
                    }
                }
            }
        }
        if self.is_ephemeral() {
            return self.exec_atomic_ops_ephemeral(ops);
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::ExecAtomicOps {
            ops,
            reply: ReplyTx::Async(rtx),
        };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| {
                        StoreError::commit_unknown(format!("spawn_blocking join error: {e}"))
                    })?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::commit_unknown("sqlite thread dropped reply"))?
    }

    fn consume_reconcile_readback_fault(&self) -> Result<(), StoreError> {
        if self
            .inner
            .reconcile_readback_fail_once
            .load(Ordering::Acquire)
            == 0
        {
            return Ok(());
        }
        let mut cur_skip = self
            .inner
            .reconcile_readback_fail_skip
            .load(Ordering::Acquire);
        while let Some(next_skip) = cur_skip.checked_sub(1) {
            match self
                .inner
                .reconcile_readback_fail_skip
                .compare_exchange_weak(cur_skip, next_skip, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Ok(()),
                Err(actual) => cur_skip = actual,
            }
        }
        let mut cur = self
            .inner
            .reconcile_readback_fail_once
            .load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_sub(1) else {
                return Ok(());
            };
            match self
                .inner
                .reconcile_readback_fail_once
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    return Err(StoreError::runtime(
                        "injected durable admission verification failure",
                    ));
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Capture the pre-commit admission snapshot (`worker_ext`, canonical aliases,
    /// `inventory_epoch`, and optional `stop_fence`) from the current in-memory metadata cache
    /// BEFORE executing an unnamed membership commit so rollback reconciliation can recognize
    /// unchanged pre-existing committed registrations without wedging.
    pub fn cached_admission_snapshot(
        &self,
        worker_id: &str,
        norm_url: &str,
        canon_ep: &str,
        stop_fence_ep: Option<&str>,
    ) -> Result<DurableAdmissionSnapshot, StoreError> {
        let meta = self.inner.meta_blobs_cache.read().unwrap().clone();
        let inv_epoch = self.inventory_epoch();
        parse_admission_snapshot_from_meta(
            &meta,
            worker_id,
            norm_url,
            canon_ep,
            stop_fence_ep,
            inv_epoch,
        )
    }

    /// Capture the pre-commit named pre-publication snapshot (`worker_ext`, canonical aliases,
    /// and `admit_op_reservation_v1:<admit_op_id>`) from the current in-memory metadata cache
    /// BEFORE executing the named pre-publication SQLite batch.
    pub fn cached_named_prepub_snapshot(
        &self,
        worker_id: &str,
        norm_url: &str,
        canon_ep: &str,
        admit_op_id: &str,
    ) -> Result<DurableNamedPrepubSnapshot, StoreError> {
        let meta = self.inner.meta_blobs_cache.read().unwrap().clone();
        parse_named_prepub_snapshot_from_meta(&meta, worker_id, norm_url, canon_ep, admit_op_id)
    }

    /// Capture the pre-commit named membership snapshot (`worker_ext`, canonical aliases,
    /// `inventory_epoch`, optional `stop_fence`, `admit_op_reservation_v1:<admit_op_id>`, and
    /// `admit_commit_receipt_v1:<admit_op_id>`) from the current in-memory metadata cache BEFORE
    /// executing the final named membership commit.
    pub fn cached_named_commit_snapshot(
        &self,
        worker_id: &str,
        norm_url: Option<&str>,
        canon_ep: Option<&str>,
        stop_fence_ep: Option<&str>,
        admit_op_id: &str,
    ) -> Result<DurableNamedCommitSnapshot, StoreError> {
        let meta = self.inner.meta_blobs_cache.read().unwrap().clone();
        let inv_epoch = self.inventory_epoch();
        let _ = DurableAdmissionInventory::from_verified_snapshot(&meta, inv_epoch)?;
        parse_named_commit_snapshot_from_meta(
            &meta,
            worker_id,
            norm_url,
            canon_ep,
            stop_fence_ep,
            admit_op_id,
            inv_epoch,
        )
    }

    /// Reopen the verified existing SQLite store (verifying filesystem `(dev, ino)` and
    /// `store_instance_id_v1`) and read back one consistent durable snapshot of `worker_ext`,
    /// canonical aliases, `inventory_epoch`, and optional `stop_fence` to reconcile an ambiguous
    /// membership commit outcome.
    pub async fn read_durable_admission_snapshot_async(
        &self,
        worker_id: &str,
        norm_url: &str,
        canon_ep: &str,
        stop_fence_ep: Option<&str>,
    ) -> Result<DurableAdmissionSnapshot, StoreError> {
        self.consume_reconcile_readback_fault()?;
        if self.is_ephemeral() {
            let meta = self.inner.meta_blobs_cache.read().unwrap().clone();
            let inv_epoch = self.inventory_epoch();
            let _ = DurableAdmissionInventory::from_verified_snapshot(&meta, inv_epoch)?;
            return parse_admission_snapshot_from_meta(
                &meta,
                worker_id,
                norm_url,
                canon_ep,
                stop_fence_ep,
                inv_epoch,
            );
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::ReadDurableAdmissionSnapshot {
            worker_id: worker_id.to_string(),
            norm_url: norm_url.to_string(),
            canon_ep: canon_ep.to_string(),
            stop_fence_ep: stop_fence_ep.map(str::to_string),
            reply: rtx,
        };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    /// Reopen the verified existing SQLite store and read back one consistent durable snapshot
    /// of the requested `stop_fence_v1:<endpoint>` records (for reconciling ambiguous single-endpoint
    /// stop-fence acquisition and two-sided stop-fence transfer).
    pub async fn read_durable_stop_fences_async(
        &self,
        endpoints: &[String],
    ) -> Result<Vec<(String, Option<StopFenceRecord>)>, StoreError> {
        self.consume_reconcile_readback_fault()?;
        if self.is_ephemeral() {
            let meta = self.inner.meta_blobs_cache.read().unwrap().clone();
            let _ =
                DurableAdmissionInventory::from_verified_snapshot(&meta, self.inventory_epoch())?;
            return parse_stop_fences_from_meta(&meta, endpoints);
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::ReadDurableStopFences {
            endpoints: endpoints.to_vec(),
            reply: rtx,
        };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    /// Reopen the verified existing SQLite store and read back one consistent durable snapshot
    /// of `worker_ext`, canonical aliases, and `admit_op_reservation_v1:<admit_op_id>` (for
    /// reconciling an ambiguous named pre-publication batch).
    pub async fn read_durable_named_prepub_snapshot_async(
        &self,
        worker_id: &str,
        norm_url: &str,
        canon_ep: &str,
        admit_op_id: &str,
    ) -> Result<DurableNamedPrepubSnapshot, StoreError> {
        self.consume_reconcile_readback_fault()?;
        if self.is_ephemeral() {
            let meta = self.inner.meta_blobs_cache.read().unwrap().clone();
            let _ =
                DurableAdmissionInventory::from_verified_snapshot(&meta, self.inventory_epoch())?;
            return parse_named_prepub_snapshot_from_meta(
                &meta,
                worker_id,
                norm_url,
                canon_ep,
                admit_op_id,
            );
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::ReadDurableNamedPrepubSnapshot {
            worker_id: worker_id.to_string(),
            norm_url: norm_url.to_string(),
            canon_ep: canon_ep.to_string(),
            admit_op_id: admit_op_id.to_string(),
            reply: rtx,
        };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    /// Reopen the verified existing SQLite store and read back one consistent durable snapshot
    /// of `worker_ext`, canonical aliases, `inventory_epoch`, optional `stop_fence`,
    /// `admit_op_reservation_v1:<admit_op_id>`, and `admit_commit_receipt_v1:<admit_op_id>`
    /// (for reconciling an ambiguous final named membership commit and guarding `admit-abort`
    /// against landed receipts).
    pub async fn read_durable_named_commit_snapshot_async(
        &self,
        worker_id: &str,
        norm_url: Option<&str>,
        canon_ep: Option<&str>,
        stop_fence_ep: Option<&str>,
        admit_op_id: &str,
    ) -> Result<DurableNamedCommitSnapshot, StoreError> {
        self.consume_reconcile_readback_fault()?;
        if self.is_ephemeral() {
            return self.cached_named_commit_snapshot(
                worker_id,
                norm_url,
                canon_ep,
                stop_fence_ep,
                admit_op_id,
            );
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::ReadDurableNamedCommitSnapshot {
            worker_id: worker_id.to_string(),
            norm_url: norm_url.map(str::to_string),
            canon_ep: canon_ep.map(str::to_string),
            stop_fence_ep: stop_fence_ep.map(str::to_string),
            admit_op_id: admit_op_id.to_string(),
            reply: rtx,
        };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    /// Reopen the verified existing SQLite store (verifying filesystem `(dev, ino)` and
    /// `store_instance_id_v1`), refresh `inventory_epoch_atom` and caches from disk, and clear
    /// `inventory_epoch_dirty` ONLY on verified durable readback success.
    pub async fn refresh_verified_inventory_epoch_async(&self) -> Result<u64, StoreError> {
        self.consume_reconcile_readback_fault()?;
        if self.is_ephemeral() {
            self.inner
                .inventory_epoch_dirty
                .store(false, Ordering::Release);
            return Ok(self.inventory_epoch());
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::RefreshVerifiedInventoryEpoch { reply: rtx };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    /// Ensure `inventory_epoch` is verified against durable SQLite truth before computing
    /// `next_inventory_epoch` for any membership mutation. If `inventory_epoch_dirty` is set
    /// (e.g. after an ambiguous `COMMIT` whose readback failed), forces a verified SQLite refresh
    /// and fails closed on error!
    pub async fn ensure_verified_inventory_epoch_async(&self) -> Result<u64, StoreError> {
        if !self.is_inventory_epoch_dirty() {
            return Ok(self.inventory_epoch());
        }
        self.refresh_verified_inventory_epoch_async().await
    }

    /// Reopen the verified existing SQLite store (verifying filesystem `(dev, ino)` and
    /// `store_instance_id_v1`), refresh the metadata cache, and perform an authoritative durable
    /// lookup of `admit_commit_receipt_v1:<admit_op_id>`. Fails closed on unreadable or corrupt DB.
    pub async fn read_durable_admit_receipt_async(
        &self,
        admit_op_id: &str,
    ) -> Result<Option<AdmitCommitReceipt>, StoreError> {
        self.consume_reconcile_readback_fault()?;
        if self.is_ephemeral() {
            let meta = self.inner.meta_blobs_cache.read().unwrap().clone();
            let _ =
                DurableAdmissionInventory::from_verified_snapshot(&meta, self.inventory_epoch())?;
            return parse_admit_receipt_from_meta(&meta, admit_op_id);
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::ReadDurableAdmitReceipt {
            admit_op_id: admit_op_id.to_string(),
            reply: rtx,
        };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    /// Reopen the verified existing SQLite store and read back one consistent durable snapshot of
    /// ALL admission & membership metadata (`worker_ext_v1:*`, `admit_op_reservation_v1:*`,
    /// `admit_commit_receipt_v1:*`, `inventory_epoch`, and `unclean_coverage_reconciled_epoch`),
    /// refreshing in-memory caches and failing closed on unreadable or corrupt durable state.
    pub async fn read_verified_durable_admission_inventory_async(
        &self,
    ) -> Result<DurableAdmissionInventory, StoreError> {
        self.consume_reconcile_readback_fault()?;
        if self.is_ephemeral() {
            let meta = self.inner.meta_blobs_cache.read().unwrap().clone();
            let inv_epoch = self.inventory_epoch();
            return parse_durable_admission_inventory_from_meta(&meta, inv_epoch);
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::ReadDurableAdmissionInventory { reply: rtx };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    /// Reopen the verified existing SQLite store and read back one consistent durable snapshot of
    /// `inventory_epoch`, `unclean_coverage_reconciled_epoch`, requested `worker_ext_v1:*` rows,
    /// and requested `admit_op_reservation_v1:*` rows (for reconciling an ambiguous
    /// `ack-reconciled-membership` commit outcome).
    pub async fn read_durable_reconciled_membership_snapshot_async(
        &self,
        worker_ext_keys: &[(String, String)],
        admit_op_ids: &[String],
    ) -> Result<DurableReconciledMembershipSnapshot, StoreError> {
        self.consume_reconcile_readback_fault()?;
        if self.is_ephemeral() {
            let meta = self.inner.meta_blobs_cache.read().unwrap().clone();
            let inv_epoch = self.inventory_epoch();
            let _ = DurableAdmissionInventory::from_verified_snapshot(&meta, inv_epoch)?;
            return parse_reconciled_membership_snapshot_from_meta(
                &meta,
                worker_ext_keys,
                admit_op_ids,
                inv_epoch,
            );
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::ReadDurableReconciledMembershipSnapshot {
            worker_ext_keys: worker_ext_keys.to_vec(),
            admit_op_ids: admit_op_ids.to_vec(),
            reply: rtx,
        };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    pub fn put_reset_guarded(
        &self,
        worker_id: &str,
        url: &str,
        prev_rec: &SafetyRecord,
        cleared_rec: &SafetyRecord,
    ) -> Result<(), StoreError> {
        if self.is_ephemeral() {
            let _g = self.inner.ephemeral_mu.lock().unwrap();
            let key = worker_safety_key(worker_id, url);
            let target_canon = crate::auth::canonical_endpoint_key(url)
                .unwrap_or_else(|_| url.to_string());
            let mut cache = self.inner.records_cache.write().unwrap();
            cache.insert(key.clone(), cleared_rec.normalized());
            let alias_keys: Vec<String> = cache
                .keys()
                .filter(|pk| {
                    *pk != &key
                        && pk.rsplit_once('|').is_some_and(|(_, p_url)| {
                            crate::auth::canonical_endpoint_key(p_url)
                                .unwrap_or_else(|_| p_url.to_string())
                                == target_canon
                        })
                })
                .cloned()
                .collect();
            for ak in alias_keys {
                if let Some(existing) = cache.get(&ak).cloned() {
                    if existing.has_restrictive() || existing.has_seen_authoritative_rdp_allow {
                        cache.insert(
                            ak,
                            SafetyRecord {
                                maint: false,
                                zero_capacity_latched: false,
                                uncertain_safety: false,
                                uncertain_tier_safety: false,
                                has_seen_authoritative_rdp_allow: false,
                                last_confirmed_rdp_tiers: existing.last_confirmed_rdp_tiers,
                            }
                            .normalized(),
                        );
                    }
                }
            }
            return Ok(());
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = mpsc::sync_channel(1);
        tx.send(DbCmd::PutResetGuarded {
            worker_id: worker_id.to_string(),
            url: url.to_string(),
            prev_rec: prev_rec.normalized(),
            cleared_rec: cleared_rec.normalized(),
            meta_batch: Vec::new(),
            reply: ReplyTx::Sync(rtx),
        })
        .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
        rrx.recv()
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    pub async fn put_reset_guarded_async(
        &self,
        worker_id: &str,
        url: &str,
        prev_rec: &SafetyRecord,
        cleared_rec: &SafetyRecord,
        meta_batch: Vec<(String, u64, String, bool)>,
    ) -> Result<(), StoreError> {
        if self.is_ephemeral() {
            let _g = self.inner.ephemeral_mu.lock().unwrap();
            let mut revs = self.inner.ephemeral_meta_revs.lock().unwrap();
            for (mk, rev, _, must_write) in &meta_batch {
                if self.inner.protected_meta_keys.contains(mk) {
                    return Err(StoreError::runtime(format!(
                        "protected meta key refused overwrite: {mk}"
                    )));
                }
                if *must_write {
                    if let Some(&cur) = revs.get(mk) {
                        if *rev <= cur {
                            return Err(StoreError::runtime(format!(
                                "reset fence superseded for {mk}: planned rev {rev} <= committed rev {cur}"
                            )));
                        }
                    }
                }
            }
            let target_canon = crate::auth::canonical_endpoint_key(url)
                .unwrap_or_else(|_| url.to_string());
            let mut mcache = self.inner.meta_blobs_cache.write().unwrap();
            let stale: Vec<String> = mcache
                .keys()
                .filter(|mk| {
                    mk.strip_prefix(STAGEB_RESTORE_PREFIX)
                        .and_then(|rest| rest.rsplit_once('|'))
                        .is_some_and(|(_, p_url)| {
                            crate::auth::canonical_endpoint_key(p_url)
                                .unwrap_or_else(|_| p_url.to_string())
                                == target_canon
                        })
                })
                .cloned()
                .collect();
            for mk in stale {
                mcache.remove(&mk);
            }
            if !meta_batch.is_empty() {
                for (mk, rev, mv, _) in meta_batch {
                    if revs.get(&mk).is_some_and(|&cur| rev <= cur) {
                        continue;
                    }
                    revs.insert(mk.clone(), rev);
                    mcache.insert(mk, mv);
                }
            }
            drop(mcache);
            drop(revs);
            drop(_g);
            return self.put_reset_guarded(worker_id, url, prev_rec, cleared_rec);
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::PutResetGuarded {
            worker_id: worker_id.to_string(),
            url: url.to_string(),
            prev_rec: prev_rec.normalized(),
            cleared_rec: cleared_rec.normalized(),
            meta_batch,
            reply: ReplyTx::Async(rtx),
        };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    pub async fn delete_meta_blob_async(&self, key: &str) -> Result<(), StoreError> {
        if self.is_ephemeral() {
            let _g = self.inner.ephemeral_mu.lock().unwrap();
            self.inner.meta_blobs_cache.write().unwrap().remove(key);
            return Ok(());
        }
        let tx = self.get_tx()?;
        let (rtx, rrx) = tokio::sync::oneshot::channel();
        let cmd = DbCmd::DeleteMetaBlob {
            key: key.to_string(),
            reply: ReplyTx::Async(rtx),
        };
        match tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::TrySendError::Full(cmd)) => {
                tokio::task::spawn_blocking(move || tx.send(cmd))
                    .await
                    .map_err(|e| StoreError::runtime(format!("spawn_blocking join error: {e}")))?
                    .map_err(|_| StoreError::runtime("sqlite thread closed"))?;
            }
            Err(mpsc::TrySendError::Disconnected(_)) => {
                return Err(StoreError::runtime("sqlite thread closed"));
            }
        }
        rrx.await
            .map_err(|_| StoreError::runtime("sqlite thread dropped reply"))?
    }

    /// Test hook: inject a delay (ms) right before final SQLite `COMMIT` in `handle_shutdown`.
    pub fn set_shutdown_commit_delay_ms(&self, ms: u64) {
        self.inner
            .shutdown_commit_delay_ms
            .store(ms, Ordering::Release);
    }

    /// Idempotently drain the OS thread queue, optionally flush & write `active_run='0'`,
    /// close `sqlite3*`, release `flock`, and `join()` the OS thread. Returns what the owner thread
    /// REALLY did (never swallows a failed `COMMIT`); repeated calls return the first outcome.
    pub fn clean_shutdown(&self, allow_clean_zero: bool) -> CleanShutdownOutcome {
        self.clean_shutdown_with_deadline(allow_clean_zero, None)
    }

    fn resolve_timeout_outcome(&self) -> CleanShutdownOutcome {
        self.inner.abort_flag.store(true, Ordering::SeqCst);
        match self.inner.shutdown_commit_state.compare_exchange(
            SHUTDOWN_COMMIT_IDLE,
            SHUTDOWN_COMMIT_CANCELLED,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(_) | Err(SHUTDOWN_COMMIT_CANCELLED) => CleanShutdownOutcome::CommitFailed(
                "clean shutdown cancelled before SQLite COMMIT at deadline (active_run guaranteed 1)"
                    .to_string(),
            ),
            Err(SHUTDOWN_COMMIT_STARTED) => CleanShutdownOutcome::CommitOutcomeUnknown(
                "clean shutdown timed out after SQLite COMMIT started (unknown whether active_run=0 reached disk)"
                    .to_string(),
            ),
            Err(SHUTDOWN_COMMIT_DONE) => CleanShutdownOutcome::CommitOutcomeUnknown(
                "clean shutdown committed active_run=0 but SQLite close / flock release still pending at deadline"
                    .to_string(),
            ),
            Err(_) => CleanShutdownOutcome::CommitOutcomeUnknown(
                "clean shutdown timed out in unknown commit state".to_string(),
            ),
        }
    }

    fn record_shutdown_outcome(&self, o: CleanShutdownOutcome) -> CleanShutdownOutcome {
        self.inner.shutdown_hub.publish(o)
    }

    async fn await_in_progress_shutdown_async(&self, deadline: Instant) -> CleanShutdownOutcome {
        loop {
            let notified = self.inner.shutdown_hub.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(existing) = self.inner.shutdown_hub.get() {
                return existing;
            }
            if Instant::now() >= deadline {
                return CleanShutdownOutcome::CommitOutcomeUnknown(
                    "concurrent shutdown timed out waiting for in-progress SQLite shutdown"
                        .to_string(),
                );
            }
            let tdl = tokio::time::Instant::from_std(deadline);
            if tokio::time::timeout_at(tdl, notified).await.is_err() {
                return self.inner.shutdown_hub.get().unwrap_or_else(|| {
                    CleanShutdownOutcome::CommitOutcomeUnknown(
                        "concurrent shutdown timed out waiting for in-progress SQLite shutdown"
                            .to_string(),
                    )
                });
            }
        }
    }

    fn wait_in_progress_shutdown_blocking(
        &self,
        deadline: Option<Instant>,
    ) -> CleanShutdownOutcome {
        let mut slot = self
            .inner
            .shutdown_hub
            .outcome
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(ref existing) = *slot {
                return existing.clone();
            }
            match deadline {
                Some(dl) => {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        return CleanShutdownOutcome::CommitOutcomeUnknown(
                            "concurrent shutdown timed out waiting for in-progress SQLite shutdown"
                                .to_string(),
                        );
                    }
                    let (next, wr) = self
                        .inner
                        .shutdown_hub
                        .cv
                        .wait_timeout(slot, rem)
                        .unwrap_or_else(|e| e.into_inner());
                    slot = next;
                    if wr.timed_out() {
                        return slot.clone().unwrap_or_else(|| {
                            CleanShutdownOutcome::CommitOutcomeUnknown(
                                "concurrent shutdown timed out waiting for in-progress SQLite shutdown"
                                    .to_string(),
                            )
                        });
                    }
                }
                None => {
                    slot = self
                        .inner
                        .shutdown_hub
                        .cv
                        .wait(slot)
                        .unwrap_or_else(|e| e.into_inner());
                }
            }
        }
    }

    /// Direct async clean shutdown bounded by the shared absolute `deadline` WITHOUT hopping
    /// through Tokio's `spawn_blocking` pool (zero blocking-pool queueing latency; Review R34 H2/M1).
    pub async fn clean_shutdown_async_with_deadline(
        &self,
        allow_clean_zero: bool,
        deadline: Instant,
    ) -> CleanShutdownOutcome {
        let (tx, join) = {
            let _sd = self.inner.shutdown_mu.lock().unwrap();
            let mut c = self.inner.ctrl.lock().unwrap();
            (c.tx.take(), c.join.take())
        };
        if join.is_none() && self.inner.db_path.is_none() {
            let out = if allow_clean_zero {
                CleanShutdownOutcome::CleanedZero
            } else {
                CleanShutdownOutcome::KeptActiveByGate
            };
            return self.record_shutdown_outcome(out);
        }
        if let Some(jh) = join {
            let expired_before_start = allow_clean_zero && Instant::now() >= deadline;
            if expired_before_start {
                self.inner.abort_flag.store(true, Ordering::SeqCst);
                let _ = self.inner.shutdown_commit_state.compare_exchange(
                    SHUTDOWN_COMMIT_IDLE,
                    SHUTDOWN_COMMIT_CANCELLED,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                );
            }
            let (done_tx, done_rx) = tokio::sync::oneshot::channel::<CleanShutdownOutcome>();
            let send_ok = if let Some(tx) = tx {
                let cmd = DbCmd::Shutdown {
                    allow_clean_zero: allow_clean_zero && !expired_before_start,
                    deadline: Some(deadline),
                    done_tx: Some(ShutdownDoneTx::Async(done_tx)),
                };
                let ok = tx.try_send(cmd).is_ok();
                if !ok {
                    // Record enqueue failure strictly BEFORE dropping `tx` so the SQLite owner
                    // cannot observe channel closure with `abort_flag=false` and publish fake
                    // `KeptActiveByGate` (Review W2A-R6 M2).
                    self.inner.abort_flag.store(true, Ordering::SeqCst);
                    let _ = self.inner.shutdown_commit_state.compare_exchange(
                        SHUTDOWN_COMMIT_IDLE,
                        SHUTDOWN_COMMIT_CANCELLED,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    );
                }
                drop(tx);
                ok
            } else {
                false
            };
            // NEVER publish caller-local deadline/timeout outcomes into `shutdown_hub`: ONLY the
            // SQLite owner publishes into `shutdown_hub` strictly AFTER closing SQLite and
            // releasing `flock`, so followers and retries always observe the real durable outcome
            // (Review W2A-R5 H1).
            if expired_before_start {
                drop(jh);
                return self.inner.shutdown_hub.get().unwrap_or_else(|| {
                    CleanShutdownOutcome::CommitFailed(
                        "clean shutdown cancelled before SQLite COMMIT: deadline exhausted"
                            .to_string(),
                    )
                });
            }
            if !send_ok {
                drop(jh);
                return self
                    .inner
                    .shutdown_hub
                    .get()
                    .unwrap_or_else(|| self.resolve_timeout_outcome());
            }
            let tdl = tokio::time::Instant::from_std(deadline);
            return match tokio::time::timeout_at(tdl, done_rx).await {
                Ok(Ok(out)) => {
                    // `handle_shutdown` closes SQLite, releases `flock`, and publishes to
                    // `shutdown_hub` strictly BEFORE sending on `done_tx` (Review Code R35 H2).
                    drop(jh);
                    out
                }
                Ok(Err(_)) | Err(_) => {
                    // Keep deadline/disconnect results strictly local to this caller; do not
                    // poison `shutdown_hub` while the SQLite owner may still hold `flock`.
                    drop(jh);
                    self.inner
                        .shutdown_hub
                        .get()
                        .unwrap_or_else(|| self.resolve_timeout_outcome())
                }
            };
        }
        // Another caller already initiated shutdown: await the SQLite owner's authoritative
        // outcome up to our own deadline without mutating `shutdown_hub` (Review W2A-R3 M1 + R5 H1).
        self.await_in_progress_shutdown_async(deadline).await
    }

    /// Same as `clean_shutdown`, enforcing a hard absolute `deadline` across BOTH lock acquisition
    /// and final SQLite `COMMIT` confirmation via shared atomic commit-authority state
    /// (`CleanedZero` / `KeptActiveByGate` / `CommitFailed` / `CommitOutcomeUnknown`; Review R31–R34).
    pub fn clean_shutdown_with_deadline(
        &self,
        allow_clean_zero: bool,
        deadline: Option<Instant>,
    ) -> CleanShutdownOutcome {
        let (tx, join) = {
            let _sd = self.inner.shutdown_mu.lock().unwrap();
            let mut c = self.inner.ctrl.lock().unwrap();
            (c.tx.take(), c.join.take())
        };
        if join.is_none() && self.inner.db_path.is_none() {
            let out = if allow_clean_zero {
                CleanShutdownOutcome::CleanedZero
            } else {
                CleanShutdownOutcome::KeptActiveByGate
            };
            return self.record_shutdown_outcome(out);
        }
        if let Some(jh) = join {
            if let Some(dl) = deadline {
                let expired_before_start = allow_clean_zero && Instant::now() >= dl;
                if expired_before_start {
                    self.inner.abort_flag.store(true, Ordering::SeqCst);
                    let _ = self.inner.shutdown_commit_state.compare_exchange(
                        SHUTDOWN_COMMIT_IDLE,
                        SHUTDOWN_COMMIT_CANCELLED,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    );
                }
                let (done_tx, done_rx) = mpsc::sync_channel::<CleanShutdownOutcome>(1);
                let send_ok = if let Some(tx) = tx {
                    let cmd = DbCmd::Shutdown {
                        allow_clean_zero: allow_clean_zero && !expired_before_start,
                        deadline: Some(dl),
                        done_tx: Some(ShutdownDoneTx::Sync(done_tx)),
                    };
                    let ok = tx.try_send(cmd).is_ok();
                    if !ok {
                        // Record enqueue failure strictly BEFORE dropping `tx` so the SQLite owner
                        // publishes `CommitFailed` rather than `KeptActiveByGate` (Review W2A-R6 M2).
                        self.inner.abort_flag.store(true, Ordering::SeqCst);
                        let _ = self.inner.shutdown_commit_state.compare_exchange(
                            SHUTDOWN_COMMIT_IDLE,
                            SHUTDOWN_COMMIT_CANCELLED,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        );
                    }
                    drop(tx);
                    ok
                } else {
                    false
                };
                // Keep caller-local deadline outcomes out of `shutdown_hub` (Review W2A-R5 H1).
                if expired_before_start {
                    drop(jh);
                    return self.inner.shutdown_hub.get().unwrap_or_else(|| {
                        CleanShutdownOutcome::CommitFailed(
                            "clean shutdown cancelled before SQLite COMMIT: deadline exhausted"
                                .to_string(),
                        )
                    });
                }
                if !send_ok {
                    drop(jh);
                    return self
                        .inner
                        .shutdown_hub
                        .get()
                        .unwrap_or_else(|| self.resolve_timeout_outcome());
                }
                let wait = dl.saturating_duration_since(Instant::now());
                return match done_rx.recv_timeout(wait) {
                    Ok(out) => {
                        let _ = jh.join();
                        out
                    }
                    Err(mpsc::RecvTimeoutError::Timeout)
                    | Err(mpsc::RecvTimeoutError::Disconnected) => {
                        drop(jh);
                        self.inner
                            .shutdown_hub
                            .get()
                            .unwrap_or_else(|| self.resolve_timeout_outcome())
                    }
                };
            } else {
                if let Some(tx) = tx {
                    let _ = tx.send(DbCmd::Shutdown {
                        allow_clean_zero,
                        deadline: None,
                        done_tx: None,
                    });
                    drop(tx);
                }
                let joined = jh.join();
                if let Some(published) = self.inner.shutdown_hub.get() {
                    return published;
                }
                return joined.unwrap_or_else(|_| {
                    CleanShutdownOutcome::CommitFailed(
                        "sqlite owner thread panicked during shutdown".to_string(),
                    )
                });
            }
        }
        self.wait_in_progress_shutdown_blocking(deadline)
    }

    /// Emergency deadline-bounded shutdown exit: ONLY called when Step 4.4 credit-debt flush
    /// already failed/timed out BEFORE `clean_shutdown` was ever invoked (so `handle_shutdown(true)`
    /// is unreachable and `active_run='1'` stays durably on disk). Signals `abort_flag` and detaches
    /// the OS thread without waiting on `join()` or poisoning `shutdown_hub` before `flock` release.
    pub fn abort_shutdown_detached(&self, reason: String) -> CleanShutdownOutcome {
        self.inner.abort_flag.store(true, Ordering::SeqCst);
        let (tx, join) = {
            let mut c = self.inner.ctrl.lock().unwrap();
            (c.tx.take(), c.join.take())
        };
        drop(tx);
        drop(join);
        let out = CleanShutdownOutcome::CommitFailed(reason);
        if self.inner.db_path.is_none() {
            self.record_shutdown_outcome(out)
        } else {
            self.inner.shutdown_hub.get().unwrap_or(out)
        }
    }

    #[cfg(test)]
    fn inject_unresolved_key_for_test(&self, key: &str) {
        let tx = self.get_tx().unwrap();
        let (rtx, rrx) = mpsc::sync_channel(1);
        tx.send(DbCmd::InjectUnresolvedKey {
            key: key.to_string(),
            reply: ReplyTx::Sync(rtx),
        })
        .unwrap();
        rrx.recv().unwrap().unwrap();
    }

    #[cfg(test)]
    fn force_discard_conn_for_test(&self) {
        let tx = self.get_tx().unwrap();
        let (rtx, rrx) = mpsc::sync_channel(1);
        tx.send(DbCmd::ForceDiscardConn {
            reply: ReplyTx::Sync(rtx),
        })
        .unwrap();
        rrx.recv().unwrap().unwrap();
    }
}

// ============================================================================
// SafetyWriteGate & WriteProducerGuard (Shutdown Barrier)
// ============================================================================

#[derive(Debug, Clone)]
pub struct RetiredPersistedWorker {
    pub url: String,
    pub covered_seq: u64,
    /// True iff safety record, rank deadlines, and absence of `stageb_restore_v1:<wid|url>` were
    /// verified directly at retirement BEFORE releasing `probe_lock` + engine lock (so later
    /// legitimate re-registration of the same `(wid, url)` can never block clearing this retired
    /// generation once its URL debt settles; Review Code R32 M1).
    pub safety_verified_at_retire: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteGateDrainOutcome {
    /// All active write producers drained before the deadline and no uncommitted safety
    /// observation remains outstanding.
    DrainedClean,
    /// All active write producers drained before the deadline, but an uncommitted observation
    /// forbids writing `active_run = 0`.
    DrainedDirty,
    /// The deadline expired while at least one write producer was still active.
    TimedOut(usize),
}

#[derive(Debug)]
pub struct SafetyWriteGate {
    closed: AtomicBool,
    active_write_producers: AtomicUsize,
    forbid_clean_shutdown: AtomicBool,
    /// Per-(worker_id, reg_gen) highest uncommitted observation sequence number so a transient
    /// SQLite write failure can be cleared ONLY after a subsequent durable write & readback proves
    /// coverage of that worker/generation/observation (Review Code R30 M2).
    uncommitted_workers: Mutex<HashMap<(String, u64), u64>>,
    /// Retired workers whose final safety record + rank_deadlines were durably persisted during
    /// `DELETE /workers` (or deferred drain reap) before removal, allowing write-gate recovery once
    /// readback, store cleanliness, and URL debt all settle (Review Code R31 M2).
    retired_persisted_workers: Mutex<HashMap<(String, u64), RetiredPersistedWorker>>,
    next_obs_seq: std::sync::atomic::AtomicU64,
    drain_notify: tokio::sync::Notify,
    sync_mu: Mutex<()>,
    sync_cv: Condvar,
}

impl Default for SafetyWriteGate {
    fn default() -> Self {
        Self::new()
    }
}

impl SafetyWriteGate {
    pub fn new() -> Self {
        Self {
            closed: AtomicBool::new(false),
            active_write_producers: AtomicUsize::new(0),
            forbid_clean_shutdown: AtomicBool::new(false),
            uncommitted_workers: Mutex::new(HashMap::new()),
            retired_persisted_workers: Mutex::new(HashMap::new()),
            next_obs_seq: std::sync::atomic::AtomicU64::new(0),
            drain_notify: tokio::sync::Notify::new(),
            sync_mu: Mutex::new(()),
            sync_cv: Condvar::new(),
        }
    }

    pub fn new_arc() -> Arc<Self> {
        Arc::new(Self::new())
    }

    pub fn active_producers(&self) -> usize {
        self.active_write_producers.load(Ordering::Acquire)
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub fn current_obs_seq(&self) -> u64 {
        self.next_obs_seq.load(Ordering::Acquire)
    }

    pub fn allows_clean_shutdown(&self) -> bool {
        !self.forbid_clean_shutdown.load(Ordering::Acquire)
            && self.uncommitted_workers.lock().unwrap().is_empty()
    }

    pub fn clean_shutdown_forbidden(&self) -> bool {
        self.forbid_clean_shutdown.load(Ordering::Acquire)
    }

    /// Irrevocably mark the shutdown write gate dirty so clean `active_run = 0` shutdown is
    /// refused (used when an ambiguous durable fence or named pre-publication commit cannot be
    /// verified on disk).
    pub fn forbid_clean_shutdown(&self) {
        self.forbid_clean_shutdown.store(true, Ordering::Release);
    }

    pub fn uncommitted_worker_entries(&self) -> Vec<(String, u64, u64)> {
        self.uncommitted_workers
            .lock()
            .unwrap()
            .iter()
            .map(|((w, g), &s)| (w.clone(), *g, s))
            .collect()
    }

    pub fn has_worker_uncommitted(&self, worker_id: &str, reg_gen: u64) -> bool {
        self.uncommitted_workers
            .lock()
            .unwrap()
            .contains_key(&(worker_id.to_string(), reg_gen))
    }

    /// Directly mark an uncommitted safety/veto observation for `(worker_id, reg_gen)` on the
    /// shutdown write gate and return its monotonic observation sequence token. The token can ONLY
    /// be cleared via `clear_worker_uncommitted_up_to` once SQLite persistence positively commits.
    pub fn mark_worker_uncommitted(&self, worker_id: &str, reg_gen: u64) -> u64 {
        let seq = self.next_obs_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let mut map = self.uncommitted_workers.lock().unwrap();
        map.entry((worker_id.to_string(), reg_gen))
            .and_modify(|cur| *cur = (*cur).max(seq))
            .or_insert(seq);
        seq
    }

    pub fn mark_worker_retired_persisted(
        &self,
        worker_id: &str,
        reg_gen: u64,
        url: String,
        covered_seq: u64,
        safety_verified_at_retire: bool,
    ) {
        let mut r = self.retired_persisted_workers.lock().unwrap();
        r.insert(
            (worker_id.to_string(), reg_gen),
            RetiredPersistedWorker {
                url,
                covered_seq,
                safety_verified_at_retire,
            },
        );
    }

    pub fn retired_persisted_for(
        &self,
        worker_id: &str,
        reg_gen: u64,
    ) -> Option<RetiredPersistedWorker> {
        self.retired_persisted_workers
            .lock()
            .unwrap()
            .get(&(worker_id.to_string(), reg_gen))
            .cloned()
    }

    pub fn clear_worker_uncommitted_up_to(&self, worker_id: &str, reg_gen: u64, covered_seq: u64) {
        let key = (worker_id.to_string(), reg_gen);
        let removed = {
            let mut map = self.uncommitted_workers.lock().unwrap();
            if map.get(&key).is_some_and(|&seq| seq <= covered_seq) {
                map.remove(&key);
                true
            } else {
                false
            }
        };
        if removed {
            self.retired_persisted_workers.lock().unwrap().remove(&key);
        }
    }

    pub fn try_enter(&self) -> Option<WriteProducerGuard<'_>> {
        if self.enter_raw() {
            Some(WriteProducerGuard {
                gate: self,
                uncommitted_observation: false,
            })
        } else {
            None
        }
    }

    pub fn try_enter_owned(self: &Arc<Self>) -> Option<OwnedWriteProducerGuard> {
        if self.enter_raw() {
            Some(OwnedWriteProducerGuard {
                gate: Arc::clone(self),
                uncommitted_observation: false,
                worker_scope: None,
            })
        } else {
            None
        }
    }

    fn enter_raw(&self) -> bool {
        if self.closed.load(Ordering::Acquire) {
            return false;
        }
        self.active_write_producers.fetch_add(1, Ordering::SeqCst);
        if self.closed.load(Ordering::SeqCst) {
            self.release_producer(false, None);
            return false;
        }
        true
    }

    fn release_producer(
        &self,
        uncommitted_observation: bool,
        worker_scope: Option<(String, u64, u64)>,
    ) {
        if uncommitted_observation {
            if let Some((wid, gen, seq)) = worker_scope {
                let mut map = self.uncommitted_workers.lock().unwrap();
                map.entry((wid, gen))
                    .and_modify(|cur| *cur = (*cur).max(seq))
                    .or_insert(seq);
            } else {
                self.forbid_clean_shutdown.store(true, Ordering::Release);
            }
        }
        let prev = self.active_write_producers.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            {
                let _g = self.sync_mu.lock().unwrap();
            }
            self.sync_cv.notify_all();
            self.drain_notify.notify_waiters();
        }
    }

    /// Close admission and wait up to `deadline` for all active write producers to finish.
    /// Returns an authoritative `WriteGateDrainOutcome` so callers do not race by re-checking
    /// `active_producers()` after timeout (Review Code R36 M1).
    pub async fn close_and_wait_drain_until(&self, deadline: Instant) -> WriteGateDrainOutcome {
        self.closed.store(true, Ordering::SeqCst);
        let tdeadline = tokio::time::Instant::from_std(deadline);
        loop {
            let notified = self.drain_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            if self.active_write_producers.load(Ordering::SeqCst) == 0 {
                return if self.allows_clean_shutdown() {
                    WriteGateDrainOutcome::DrainedClean
                } else {
                    WriteGateDrainOutcome::DrainedDirty
                };
            }

            if Instant::now() >= deadline {
                let rem = self.active_write_producers.load(Ordering::SeqCst);
                return if rem == 0 {
                    if self.allows_clean_shutdown() {
                        WriteGateDrainOutcome::DrainedClean
                    } else {
                        WriteGateDrainOutcome::DrainedDirty
                    }
                } else {
                    WriteGateDrainOutcome::TimedOut(rem)
                };
            }
            if tokio::time::timeout_at(tdeadline, notified).await.is_err() {
                let rem = self.active_write_producers.load(Ordering::SeqCst);
                return if rem == 0 {
                    if self.allows_clean_shutdown() {
                        WriteGateDrainOutcome::DrainedClean
                    } else {
                        WriteGateDrainOutcome::DrainedDirty
                    }
                } else {
                    WriteGateDrainOutcome::TimedOut(rem)
                };
            }
        }
    }

    /// Close admission and wait up to `timeout` for all active write producers to finish.
    /// Returns `true` (`allow_clean_zero = true`) ONLY if `active_write_producers == 0` was
    /// confirmed before timeout AND no uncommitted safety observation remains outstanding.
    pub async fn close_and_wait_drain(&self, timeout: Duration) -> bool {
        self.close_and_wait_drain_until(Instant::now() + timeout).await
            == WriteGateDrainOutcome::DrainedClean
    }

    /// Blocking variant of `close_and_wait_drain` for non-Tokio callers/tests.
    pub fn close_and_wait_drain_blocking(&self, timeout: Duration) -> bool {
        self.closed.store(true, Ordering::SeqCst);
        let deadline = Instant::now() + timeout;
        let mut guard = self.sync_mu.lock().unwrap();
        loop {
            if self.active_write_producers.load(Ordering::SeqCst) == 0 {
                return self.allows_clean_shutdown();
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (g, wait_res) = self.sync_cv.wait_timeout(guard, deadline - now).unwrap();
            guard = g;
            if wait_res.timed_out() {
                if self.active_write_producers.load(Ordering::SeqCst) == 0 {
                    return self.allows_clean_shutdown();
                }
                return false;
            }
        }
    }
}

pub struct WriteProducerGuard<'a> {
    gate: &'a SafetyWriteGate,
    uncommitted_observation: bool,
}

impl<'a> WriteProducerGuard<'a> {
    pub fn mark_observed(&mut self) {
        self.uncommitted_observation = true;
    }

    pub fn mark_committed(&mut self) {
        self.uncommitted_observation = false;
    }

    pub fn is_uncommitted(&self) -> bool {
        self.uncommitted_observation
    }
}

impl Drop for WriteProducerGuard<'_> {
    fn drop(&mut self) {
        self.gate.release_producer(self.uncommitted_observation, None);
    }
}

pub struct OwnedWriteProducerGuard {
    gate: Arc<SafetyWriteGate>,
    uncommitted_observation: bool,
    worker_scope: Option<(String, u64, u64)>,
}

impl OwnedWriteProducerGuard {
    pub fn mark_observed(&mut self) {
        self.uncommitted_observation = true;
        self.worker_scope = None;
    }

    pub fn mark_observed_for_worker(&mut self, worker_id: &str, reg_gen: u64) -> u64 {
        let seq = self.gate.next_obs_seq.fetch_add(1, Ordering::AcqRel) + 1;
        self.uncommitted_observation = true;
        self.worker_scope = Some((worker_id.to_string(), reg_gen, seq));
        seq
    }

    pub fn mark_committed(&mut self) {
        self.uncommitted_observation = false;
    }

    pub fn is_uncommitted(&self) -> bool {
        self.uncommitted_observation
    }
}

impl Drop for OwnedWriteProducerGuard {
    fn drop(&mut self) {
        self.gate
            .release_producer(self.uncommitted_observation, self.worker_scope.take());
    }
}

// ============================================================================
// Offline CLI SafetyStore Provisioning & Inspection (Rev 66 §1.5, Option A)
// ============================================================================

fn fsync_path(path: &Path) -> Result<(), StoreError> {
    let f = File::open(path)
        .map_err(|e| StoreError::fatal(format!("failed to open {} for fsync: {e}", path.display())))?;
    f.sync_all()
        .map_err(|e| StoreError::fatal(format!("fsync failed for {}: {e}", path.display())))
}

/// Returns `true` if a persisted `causal_fence_v1:` JSON blob is malformed OR has non-empty
/// `aborts` OR non-null `overflow_ts` (shared by `inspect_safety_store` and `Engine::active_causal_fence_urls`).
pub fn is_causal_fence_blob_active(raw: &str) -> bool {
    if !validate_strict_causal_fence_json(raw) {
        return true;
    }
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return true;
    };
    let Some(obj) = val.as_object() else {
        return true;
    };
    let has_aborts = obj
        .get("aborts")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    let has_overflow = obj
        .get("overflow_ts")
        .is_some_and(|v| !v.is_null());
    has_aborts || has_overflow
}

/// `--init-safety-store <configured_state_path> --mode create-fresh --init-op-id <uuid>` (Rev 66 §1.5).
/// Runs directory-wide `scan_legacy_router_artifacts` UNCONDITIONALLY on BOTH fresh creation AND
/// matching-`store_init_op_id_v1` replay!
pub fn init_safety_store_create_fresh(
    configured_state_path: &str,
    init_op_id: &str,
) -> Result<Value, StoreError> {
    init_safety_store_create_fresh_inner(configured_state_path, init_op_id, false)
}

fn verify_existing_init_replay(
    resolved_db_path: &Path,
    init_op_id: &str,
    expected_db_inode: Option<(u64, u64)>,
) -> Result<String, StoreError> {
    // Replay branch: open strictly existing DB read-only (NEVER SQLITE_OPEN_CREATE, NEVER mutate
    // or chmod an existing file before verifying store_init_op_id_v1!).
    let (conn, _post_id) = open_verified_sqlite_connection(
        resolved_db_path,
        SqliteOpenMode::ReadOnly,
        expected_db_inode,
        "init safety store replay",
    )?;
    let existing_op = conn.get_meta(STORE_INIT_OP_ID_META_KEY).unwrap_or(None);
    let existing_id = conn.get_meta(STORE_INSTANCE_ID_META_KEY).unwrap_or(None);
    if existing_op.as_deref() != Some(init_op_id)
        || !existing_id.as_deref().is_some_and(is_valid_hex_32)
    {
        return Err(StoreError::fatal(format!(
            "existing_or_legacy_router_state_refused: existing DB {} has store_init_op_id={existing_op:?} (expected {init_op_id:?})",
            resolved_db_path.display()
        )));
    }
    Ok(existing_id.unwrap())
}

fn init_safety_store_create_fresh_inner(
    configured_state_path: &str,
    init_op_id: &str,
    abort_before_publish: bool,
) -> Result<Value, StoreError> {
    if !is_valid_op_token(init_op_id) {
        return Err(StoreError::fatal(format!(
            "invalid --init-op-id '{init_op_id}' (expected 1..=64 of [A-Za-z0-9._:-])"
        )));
    }
    let (lex_db_path, _lex_lock_path, lex_legacy_json_path) =
        resolve_canonical_state_paths(configured_state_path)?;
    let (resolved_db_path, lock_path, _legacy_json_path) =
        resolve_verified_db_and_lock_paths(&lex_db_path, &lex_legacy_json_path, false, true)?;
    let parent = resolved_db_path
        .parent()
        .unwrap_or_else(|| Path::new("."));
    let (lock_file, locked_db_guard) = acquire_verified_exclusive_store_lock(
        &lock_path,
        &resolved_db_path,
        false,
        true,
        "init safety store",
    )?;
    let locked_db_identity = locked_db_guard.as_ref().map(|(_, id)| *id);

    // Safely clean up any stale interrupted `.init.*.tmp` temp files under the exclusive flock
    // without ever touching a published database file.
    let _ = cleanup_stale_init_temp_files(&resolved_db_path)?;
    // After cleaning stale own `.init.*.tmp` links, enforce strict nlink == 1!
    validate_db_leaf_regular_no_links(&resolved_db_path, false, false)?;

    // UNCONDITIONAL directory-wide scan on BOTH fresh creation AND matching-init-op-id replay!
    let scan = scan_legacy_router_artifacts(&resolved_db_path)?;
    if scan.has_any_legacy_json_or_sidecar {
        return Err(StoreError::fatal(format!(
            "existing_or_legacy_router_state_refused: legacy/foreign artifacts in {}: json={:?} migrated={:?} sidecars={:?} foreign_dbs={:?}",
            parent.display(),
            scan.legacy_json_candidates,
            scan.prior_migrated_archives,
            scan.dirty_or_reset_sidecars,
            scan.foreign_db_files,
        )));
    }

    // Fresh-vs-replay decision is bound strictly to the verified DB state observed under the
    // exclusive sidecar flock (`locked_db_identity`): if absent under flock, any intervening file
    // appearing at `resolved_db_path` MUST fail closed WITHOUT opening, probing, or chmod-ing it!
    let (safety_store_id, created) = if locked_db_identity.is_none() {
        if fs::symlink_metadata(&resolved_db_path).is_ok() {
            return Err(StoreError::fatal(format!(
                "fresh_init_publication_race_already_exists: intervening file appeared at {} after exclusive flock observed absent DB (init_op_id={init_op_id})",
                resolved_db_path.display()
            )));
        }
        let db_name = resolved_db_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| StoreError::fatal("invalid safety store database filename"))?;
        let tmp_path = parent.join(format!("{db_name}.init.{init_op_id}.tmp"));
        // Create private mode-0600 staging file in the same directory so the final DB path is
        // NEVER exposed in an uninitialized/partial state on crash.
        let tmp_file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(&tmp_path)
            .map_err(|e| {
                StoreError::fatal(format!(
                    "failed to create init temp file {}: {e}",
                    tmp_path.display()
                ))
            })?;
        let tmp_meta = tmp_file.metadata().map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            StoreError::fatal(format!(
                "failed to stat init temp file {}: {e}",
                tmp_path.display()
            ))
        })?;
        let tmp_identity = (tmp_meta.dev(), tmp_meta.ino());
        tmp_file
            .set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                StoreError::fatal(format!("failed to chmod 0600 on {}: {e}", tmp_path.display()))
            })?;

        let init_res = (|| -> Result<String, StoreError> {
            let (mut conn, _) = open_verified_sqlite_connection(
                &tmp_path,
                SqliteOpenMode::ExistingReadWrite,
                Some(tmp_identity),
                "init safety store temp open",
            )?;
            drop(tmp_file);
            let fresh_id = generate_csprng_hex_128()?;
            conn.begin_immediate()?;
            let res = (|| -> Result<String, StoreError> {
                conn.exec(
                    "CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)",
                )?;
                conn.exec(
                    "CREATE TABLE IF NOT EXISTS worker_safety (
                        worker_key TEXT PRIMARY KEY,
                        maint INTEGER NOT NULL,
                        zero_capacity_latched INTEGER NOT NULL,
                        uncertain_safety INTEGER NOT NULL,
                        uncertain_tier_safety INTEGER NOT NULL,
                        has_seen_authoritative_rdp_allow INTEGER NOT NULL,
                        last_confirmed_rdp_tiers TEXT NOT NULL
                    )",
                )?;
                conn.insert_or_ignore_meta(STORE_INSTANCE_ID_META_KEY, &fresh_id)?;
                conn.set_meta(STORE_INIT_OP_ID_META_KEY, init_op_id)?;
                conn.set_meta("active_run", "0")?;
                conn.set_meta(INVENTORY_EPOCH_META_KEY, "0")?;
                conn.set_meta(UNCLEAN_CRASH_EPOCH_META_KEY, "0")?;
                conn.set_meta(UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY, "0")?;
                let id = conn
                    .get_meta(STORE_INSTANCE_ID_META_KEY)?
                    .filter(|s| is_valid_hex_32(s))
                    .ok_or_else(|| {
                        StoreError::fatal("failed reading initialized store_instance_id_v1")
                    })?;
                conn.commit()?;
                Ok(id)
            })();
            match res {
                Ok(id) => {
                    // Close SQLite cleanly in journal_mode=DELETE so zero orphan sidecars exist.
                    drop(conn);
                    fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600)).map_err(
                        |e| {
                            StoreError::fatal(format!(
                                "failed to chmod 0600 on {}: {e}",
                                tmp_path.display()
                            ))
                        },
                    )?;
                    fsync_path(&tmp_path)?;
                    Ok(id)
                }
                Err(e) => {
                    if conn.in_transaction {
                        let _ = conn.rollback();
                    }
                    drop(conn);
                    Err(e)
                }
            }
        })();
        let id = match init_res {
            Ok(id) => id,
            Err(e) => {
                let _ = cleanup_stale_init_temp_files(&resolved_db_path);
                return Err(e);
            }
        };
        if abort_before_publish {
            return Err(StoreError::runtime(
                "injected interruption before atomic safety store publication",
            ));
        }

        #[cfg(test)]
        maybe_run_before_fresh_init_hardlink_test_hook(&resolved_db_path);

        // Atomically publish WITHOUT overwriting an existing database file via `hard_link`.
        // Because the DB was absent under the exclusive flock, `AlreadyExists` means an
        // intervening file appeared at `resolved_db_path`: fail closed IMMEDIATELY without
        // ever opening, reading, running PRAGMAs on, or chmod-ing the intervening file!
        match fs::hard_link(&tmp_path, &resolved_db_path) {
            Ok(()) => {
                let _ = fs::remove_file(&tmp_path);
                fsync_path(parent)?;
                (id, true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let _ = fs::remove_file(&tmp_path);
                let _ = fsync_path(parent);
                return Err(StoreError::fatal(format!(
                    "fresh_init_publication_race_already_exists: intervening file appeared at {} while publishing fresh safety store under exclusive flock (init_op_id={init_op_id})",
                    resolved_db_path.display()
                )));
            }
            Err(e) => {
                let _ = cleanup_stale_init_temp_files(&resolved_db_path);
                return Err(StoreError::fatal(format!(
                    "failed atomically publishing initialized safety store {} -> {}: {e}",
                    tmp_path.display(),
                    resolved_db_path.display()
                )));
            }
        }
    } else {
        let existing_id =
            verify_existing_init_replay(&resolved_db_path, init_op_id, locked_db_identity)?;
        (existing_id, false)
    };
    drop(locked_db_guard);

    let resolved_db_realpath = fs::canonicalize(&resolved_db_path).map_err(|e| {
        StoreError::fatal(format!(
            "failed resolving realpath of {}: {e}",
            resolved_db_path.display()
        ))
    })?;
    Ok(serde_json::json!({
        "resolved_db_path": resolved_db_path.to_string_lossy(),
        "resolved_db_realpath": resolved_db_realpath.to_string_lossy(),
        "safety_store_id": safety_store_id,
        "store_init_op_id": init_op_id,
        "created": created,
    }))
}

pub fn resolve_worker_ext_in_entries(
    entries: &[(String, String, WorkerExtRecord)],
    worker_id: &str,
    canon_ep: &str,
) -> Result<Option<(String, WorkerExtRecord)>, StoreError> {
    let mut matches: Vec<(String, WorkerExtRecord)> = Vec::new();
    for (p_id, p_url, p_ext) in entries {
        if p_id != worker_id {
            continue;
        }
        let p_canon = crate::auth::canonical_endpoint_key(p_url).map_err(|e| {
            StoreError::fatal(format!("corrupt worker_ext_v1 canonical url '{p_url}': {e}"))
        })?;
        if p_canon == canon_ep {
            matches.push((p_url.clone(), p_ext.clone()));
        }
    }
    if matches.is_empty() {
        return Ok(None);
    }
    if matches.len() == 1 {
        return Ok(matches.into_iter().next());
    }
    let first = &matches[0].1;
    let conflicting = matches[1..].iter().any(|(_, ext)| {
        ext.committed_registered != first.committed_registered
            || ext.committed_reg_epoch != first.committed_reg_epoch
            || ext.pending_admit_op != first.pending_admit_op
            || ext.pending_admit_run_id != first.pending_admit_run_id
    });
    if conflicting {
        return Err(StoreError::fatal(format!(
            "ambiguous_worker_ext_alias: conflicting worker_ext_v1 alias records for worker_id={worker_id} endpoint={canon_ep}"
        )));
    }
    let mut merged = first.clone();
    let mut chosen_url = matches[0].0.clone();
    for (u, ext) in &matches[1..] {
        merged.merge_cumulative_restrictive(ext);
        merged.coverage_rev = merged.coverage_rev.max(ext.coverage_rev);
        if u == canon_ep {
            chosen_url = u.clone();
        }
    }
    Ok(Some((chosen_url, merged)))
}

const MAX_STRICT_JSON_DEPTH: usize = 128;

struct StrictJsonScanner<'a> {
    raw: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> StrictJsonScanner<'a> {
    fn new(raw: &'a str) -> Self {
        Self {
            raw,
            bytes: raw.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn scan_string_slice(&mut self) -> Result<&'a str, String> {
        if self.peek() != Some(b'"') {
            return Err("expected JSON string".to_string());
        }
        let start = self.pos;
        self.pos += 1;
        let mut escaped = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if escaped {
                escaped = false;
                continue;
            }
            if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                return Ok(&self.raw[start..self.pos]);
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_string(&mut self) -> Result<String, String> {
        let slice = self.scan_string_slice()?;
        serde_json::from_str::<String>(slice).map_err(|e| format!("invalid JSON string: {e}"))
    }

    fn parse_number(&mut self) -> Result<serde_json::Number, String> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E' => self.pos += 1,
                _ => break,
            }
        }
        let slice = &self.raw[start..self.pos];
        if slice.is_empty() {
            return Err("expected JSON number".to_string());
        }
        serde_json::from_str::<serde_json::Number>(slice)
            .map_err(|e| format!("invalid JSON number: {e}"))
    }

    fn parse_value(&mut self) -> Result<Value, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object().map(Value::Object),
            Some(b'[') => self.parse_array().map(Value::Array),
            Some(b'"') => self.parse_string().map(Value::String),
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(Value::Number),
            Some(b't') => {
                if self.raw[self.pos..].starts_with("true") {
                    self.pos += 4;
                    Ok(Value::Bool(true))
                } else {
                    Err("invalid JSON literal".to_string())
                }
            }
            Some(b'f') => {
                if self.raw[self.pos..].starts_with("false") {
                    self.pos += 5;
                    Ok(Value::Bool(false))
                } else {
                    Err("invalid JSON literal".to_string())
                }
            }
            Some(b'n') => {
                if self.raw[self.pos..].starts_with("null") {
                    self.pos += 4;
                    Ok(Value::Null)
                } else {
                    Err("invalid JSON literal".to_string())
                }
            }
            _ => Err("unexpected token in JSON value".to_string()),
        }
    }

    fn parse_object(&mut self) -> Result<Map<String, Value>, String> {
        if self.peek() != Some(b'{') {
            return Err("expected JSON object".to_string());
        }
        if self.depth >= MAX_STRICT_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.depth += 1;
        self.pos += 1;
        self.skip_ws();
        let mut out = Map::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(out);
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            if out.contains_key(&k) {
                self.depth -= 1;
                return Err(format!("duplicate_json_key:{k}"));
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                self.depth -= 1;
                return Err("expected ':' after JSON object key".to_string());
            }
            self.pos += 1;
            let v = self.parse_value()?;
            out.insert(k, v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(out);
                }
                _ => {
                    self.depth -= 1;
                    return Err("expected ',' or '}' in JSON object".to_string());
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<Vec<Value>, String> {
        if self.peek() != Some(b'[') {
            return Err("expected JSON array".to_string());
        }
        if self.depth >= MAX_STRICT_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.depth += 1;
        self.pos += 1;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(out);
        }
        loop {
            let v = self.parse_value()?;
            out.push(v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(out);
                }
                _ => {
                    self.depth -= 1;
                    return Err("expected ',' or ']' in JSON array".to_string());
                }
            }
        }
    }
}

/// Strictly parse a JSON object directly from raw JSON text while rejecting duplicate object
/// keys at EVERY nesting depth (top-level, nested objects, objects inside arrays) AND never
/// coercing ordinary JSON objects like `{"$serde_json::private::Number": "1"}` into numbers.
pub fn parse_strict_json_object_no_dup_keys(raw: &str) -> Result<Map<String, Value>, String> {
    let mut scanner = StrictJsonScanner::new(raw);
    scanner.skip_ws();
    let map = scanner.parse_object()?;
    scanner.skip_ws();
    if scanner.pos != scanner.bytes.len() {
        return Err("trailing characters after JSON object".to_string());
    }
    Ok(map)
}

pub fn validate_json_object_no_dup_keys(raw: &str) -> Result<(), String> {
    parse_strict_json_object_no_dup_keys(raw).map(|_| ())
}

fn reservations_match_identity(
    existing: &AdmitOpReservation,
    incoming: &AdmitOpReservation,
) -> Result<bool, StoreError> {
    if existing.admit_op_id != incoming.admit_op_id
        || existing.worker_id != incoming.worker_id
        || existing.expected_admit_gen != incoming.expected_admit_gen
        || existing.router_run_id != incoming.router_run_id
    {
        return Ok(false);
    }
    match (existing.url.as_deref(), incoming.url.as_deref()) {
        (None, None) => Ok(true),
        (Some(u1), Some(u2)) => {
            let c1 = crate::auth::canonical_endpoint_key(u1).map_err(|e| {
                StoreError::runtime(format!("invalid existing reservation url '{u1}': {e}"))
            })?;
            let c2 = crate::auth::canonical_endpoint_key(u2).map_err(|e| {
                StoreError::runtime(format!("invalid incoming reservation url '{u2}': {e}"))
            })?;
            Ok(c1 == c2)
        }
        _ => Ok(false),
    }
}

/// Pre-execution admission CAS batch isolation check:
/// When a batch contains ANY `CommitAdmissionIfReserved` or `AbortReservationIfNoReceipt`,
/// reject ANY generic metadata mutation (`SetMeta`, `DeleteMeta`, `InsertMetaAbsentOnly`,
/// `InsertMetaImmutableOrIdentical`, `InsertMetaOrIgnore`, `UpdateWorkerExtIfCommittedEpoch`)
/// in the same batch whose key targets `admit_op_reservation_v1:*` or
/// `admit_commit_receipt_v1:*` — regardless of whether it appears BEFORE or AFTER the CAS op!
/// Also reject duplicate admission CAS ops for the same `op_id` in a single batch.
fn validate_atomic_batch_admission_cas_isolation(ops: &[AtomicStoreOp]) -> Result<(), StoreError> {
    let mut cas_op_ids: HashSet<&str> = HashSet::new();
    for op in ops {
        match op {
            AtomicStoreOp::CommitAdmissionIfReserved { op_id, .. }
            | AtomicStoreOp::AbortReservationIfNoReceipt { op_id, .. } => {
                if !cas_op_ids.insert(op_id.as_str()) {
                    return Err(StoreError::corrupt_contradictory_admission_state(format!(
                        "duplicate_admission_cas_op_in_batch: op_id='{op_id}'"
                    )));
                }
            }
            _ => {}
        }
    }
    if cas_op_ids.is_empty() {
        return Ok(());
    }
    for op in ops {
        let generic_key = match op {
            AtomicStoreOp::SetMeta { key, .. }
            | AtomicStoreOp::DeleteMeta { key }
            | AtomicStoreOp::InsertMetaAbsentOnly { key, .. }
            | AtomicStoreOp::InsertMetaImmutableOrIdentical { key, .. }
            | AtomicStoreOp::InsertMetaOrIgnore { key, .. }
            | AtomicStoreOp::UpdateWorkerExtIfCommittedEpoch { key, .. } => Some(key.as_str()),
            _ => None,
        };
        if let Some(key) = generic_key {
            if key.starts_with(ADMIT_OP_RESERVATION_PREFIX)
                || key.starts_with(ADMIT_COMMIT_RECEIPT_PREFIX)
            {
                return Err(StoreError::corrupt_contradictory_admission_state(format!(
                    "admission_cas_batch_generic_meta_conflict: generic meta op on protected admission key '{key}' is forbidden in a batch containing admission CAS ops"
                )));
            }
        }
    }
    Ok(())
}

enum PostBatchCasExpectation {
    Committed {
        op_id: String,
        expected_reservation: AdmitOpReservation,
        expected_receipt: AdmitCommitReceipt,
    },
    Aborted {
        op_id: String,
        expected_reservation: AdmitOpReservation,
    },
}

fn verify_post_batch_admission_invariants(
    meta: &HashMap<String, String>,
    touched: &[PostBatchCasExpectation],
) -> Result<(), StoreError> {
    let parsed = parse_and_audit_admission_meta(meta)?;
    for expectation in touched {
        let (op_id, expected_state) = match expectation {
            PostBatchCasExpectation::Committed { op_id, .. } => (op_id.as_str(), "COMMITTED"),
            PostBatchCasExpectation::Aborted { op_id, .. } => (op_id.as_str(), "ABORTED"),
        };
        if let Some(pending_rows) = parsed.pending_by_op.get(op_id) {
            if let Some((wid, raw_url, _, run_id)) = pending_rows.first() {
                return Err(StoreError::corrupt_contradictory_admission_state(format!(
                    "post_batch_residual_pending_admit_op: op_id='{op_id}', expected_state='{expected_state}', worker_id='{wid}', url='{raw_url}', pending_run_id='{run_id}'"
                )));
            }
        }
        let rcpt = parsed.receipts.get(op_id);
        let resv = parsed.reservations.get(op_id);
        match expectation {
            PostBatchCasExpectation::Committed {
                expected_reservation,
                expected_receipt,
                ..
            } => {
                let (Some(c), Some(r)) = (rcpt, resv) else {
                    return Err(StoreError::corrupt_contradictory_admission_state(format!(
                        "post_batch_commit_invariant_failed: op_id='{op_id}', receipt_present={}, resv_present={}",
                        rcpt.is_some(),
                        resv.is_some()
                    )));
                };
                if r.state != "COMMITTED" {
                    return Err(StoreError::corrupt_contradictory_admission_state(format!(
                        "post_batch_commit_state_mismatch: op_id='{op_id}', state='{}'",
                        r.state
                    )));
                }
                if r != expected_reservation {
                    return Err(StoreError::corrupt_contradictory_admission_state(format!(
                        "post_batch_commit_reservation_tampered: op_id='{op_id}', expected_worker='{}', actual_worker='{}', expected_gen={}, actual_gen={}",
                        expected_reservation.worker_id,
                        r.worker_id,
                        expected_reservation.expected_admit_gen,
                        r.expected_admit_gen
                    )));
                }
                if c != expected_receipt {
                    return Err(StoreError::corrupt_contradictory_admission_state(format!(
                        "post_batch_commit_receipt_tampered: op_id='{op_id}', expected_epoch={}, actual_epoch={}, expected_rev={}, actual_rev={}",
                        expected_receipt.committed_reg_epoch,
                        c.committed_reg_epoch,
                        expected_receipt.coverage_rev,
                        c.coverage_rev
                    )));
                }
                let c_canon = crate::auth::canonical_endpoint_key(&c.url).map_err(|e| {
                    StoreError::runtime(format!("post_batch_invalid_receipt_url:{op_id}:{e}"))
                })?;
                let r_ep_ok = match r.url.as_deref() {
                    Some(u) if !u.is_empty() => {
                        crate::auth::canonical_endpoint_key(u).ok().as_deref()
                            == Some(c_canon.as_str())
                    }
                    _ => true,
                };
                if c.worker_id != r.worker_id
                    || c.expected_admit_gen != r.expected_admit_gen
                    || c.router_run_id != r.router_run_id
                    || !r_ep_ok
                {
                    return Err(StoreError::corrupt_contradictory_admission_state(format!(
                        "post_batch_commit_payload_mismatch: op_id='{op_id}'"
                    )));
                }
            }
            PostBatchCasExpectation::Aborted {
                expected_reservation,
                ..
            } => {
                if rcpt.is_some() {
                    return Err(StoreError::corrupt_contradictory_admission_state(format!(
                        "post_batch_abort_has_receipt: op_id='{op_id}'"
                    )));
                }
                let Some(r) = resv else {
                    return Err(StoreError::corrupt_contradictory_admission_state(format!(
                        "post_batch_abort_missing_reservation: op_id='{op_id}'"
                    )));
                };
                if r.state != "ABORTED" {
                    return Err(StoreError::corrupt_contradictory_admission_state(format!(
                        "post_batch_abort_state_mismatch: op_id='{op_id}', state='{}'",
                        r.state
                    )));
                }
                if r != expected_reservation {
                    return Err(StoreError::corrupt_contradictory_admission_state(format!(
                        "post_batch_abort_reservation_tampered: op_id='{op_id}', expected_worker='{}', actual_worker='{}', expected_gen={}, actual_gen={}",
                        expected_reservation.worker_id,
                        r.worker_id,
                        expected_reservation.expected_admit_gen,
                        r.expected_admit_gen
                    )));
                }
            }
        }
        if let Some(v) = parsed.violations.iter().find(|v| v.op_id == op_id) {
            return Err(StoreError::corrupt_contradictory_admission_state(format!(
                "post_batch_admission_matrix_violation: {}:{} ({})",
                v.op_id, v.violation, v.detail
            )));
        }
    }
    Ok(())
}

pub fn parse_and_validate_worker_ext_row(
    mk: &str,
    raw: &str,
) -> Result<(String, String, WorkerExtRecord), StoreError> {
    if mk.as_bytes().contains(&0) || raw.as_bytes().contains(&0) {
        return Err(StoreError::fatal(
            "corrupt worker_ext_v1 meta row (embedded NUL byte)",
        ));
    }
    let rest = mk.strip_prefix(WORKER_EXT_PREFIX).ok_or_else(|| {
        StoreError::fatal(format!("corrupt worker_ext_v1 key '{mk}' (missing prefix)"))
    })?;
    let (wid, url) = rest.rsplit_once('|').ok_or_else(|| {
        StoreError::fatal(format!(
            "corrupt worker_ext_v1 key '{mk}' (expected worker_id|url)"
        ))
    })?;
    validate_persisted_worker_id(wid).map_err(|msg| {
        StoreError::fatal(format!("corrupt worker_ext_v1 worker_id '{wid}': {msg}"))
    })?;
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(StoreError::fatal(format!(
            "corrupt worker_ext_v1 url '{url}' (expected http:// or https://)"
        )));
    }
    let key_canon = crate::auth::canonical_endpoint_key(url).map_err(|e| {
        StoreError::fatal(format!("corrupt worker_ext_v1 url '{url}': {e}"))
    })?;
    let obj = parse_strict_json_object_no_dup_keys(raw).map_err(|e| {
        StoreError::fatal(format!(
            "corrupt worker_ext_v1 JSON for key '{mk}': {e}"
        ))
    })?;
    const REQUIRED_FIELDS: &[&str] = &[
        "last_confirmed_rdp_selector_contract",
        "v2_handshake_transport_veto_instance",
        "cumulative_protected_tiers",
        "cumulative_need_auth",
        "cumulative_had_confirmed_v2",
        "last_eligible_before_drain",
        "committed_registered",
        "committed_reg_epoch",
        "coverage_rev",
        "pending_admit_op",
        "pending_admit_run_id",
    ];
    for req_field in REQUIRED_FIELDS {
        if !obj.contains_key(*req_field) {
            return Err(StoreError::fatal(format!(
                "corrupt worker_ext_v1 missing required field '{req_field}' in key '{mk}'"
            )));
        }
    }
    if let Some(id_val) = obj.get("worker_id") {
        let Some(rec_wid) = id_val.as_str().filter(|s| !s.is_empty()) else {
            return Err(StoreError::fatal(format!(
                "corrupt worker_ext_v1 invalid worker_id field in key '{mk}'"
            )));
        };
        if rec_wid != wid {
            return Err(StoreError::fatal(format!(
                "corrupt worker_ext_v1 worker_id mismatch in key '{mk}': key='{wid}' vs record='{rec_wid}'"
            )));
        }
    }
    if let Some(url_val) = obj.get("url") {
        let Some(rec_url) = url_val.as_str().filter(|s| !s.is_empty()) else {
            return Err(StoreError::fatal(format!(
                "corrupt worker_ext_v1 invalid url field in key '{mk}'"
            )));
        };
        let rec_canon = crate::auth::canonical_endpoint_key(rec_url).map_err(|e| {
            StoreError::fatal(format!(
                "corrupt worker_ext_v1 record url '{rec_url}' in key '{mk}': {e}"
            ))
        })?;
        if rec_canon != key_canon {
            return Err(StoreError::fatal(format!(
                "corrupt worker_ext_v1 url mismatch in key '{mk}': key='{key_canon}' vs record='{rec_canon}'"
            )));
        }
    }
    let ext: WorkerExtRecord = serde_json::from_str(raw).map_err(|e| {
        StoreError::fatal(format!(
            "corrupt worker_ext_v1 JSON for key '{mk}': {e}"
        ))
    })?;
    if ext.cumulative_protected_tiers.iter().any(|t| !t.is_finite()) {
        return Err(StoreError::fatal(format!(
            "corrupt worker_ext_v1 non-finite tier in key '{mk}'"
        )));
    }
    if ext.pending_admit_op.is_some() != ext.pending_admit_run_id.is_some() {
        return Err(StoreError::fatal(format!(
            "corrupt worker_ext_v1 mismatched pending_admit_op/pending_admit_run_id in key '{mk}'"
        )));
    }
    if let Some(ref op) = ext.pending_admit_op {
        if !is_valid_op_token(op) {
            return Err(StoreError::fatal(format!(
                "corrupt worker_ext_v1 invalid pending_admit_op '{op}' in key '{mk}'"
            )));
        }
        if ext
            .pending_admit_run_id
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
        {
            return Err(StoreError::fatal(format!(
                "corrupt worker_ext_v1 missing pending_admit_run_id for pending_admit_op '{op}' in key '{mk}'"
            )));
        }
    }
    if let Some(ref veto_inst) = ext.v2_handshake_transport_veto_instance {
        if veto_inst.trim().is_empty() {
            return Err(StoreError::fatal(format!(
                "corrupt worker_ext_v1 empty v2_handshake_transport_veto_instance in key '{mk}'"
            )));
        }
    }
    if ext.last_confirmed_rdp_selector_contract >= 2 && !ext.cumulative_had_confirmed_v2 {
        return Err(StoreError::fatal(format!(
            "corrupt worker_ext_v1 last_confirmed_rdp_selector_contract >= 2 without cumulative_had_confirmed_v2 in key '{mk}'"
        )));
    }
    Ok((wid.to_string(), url.to_string(), ext))
}

pub fn parse_and_validate_admit_reservation_row(
    mk: &str,
    raw: &str,
) -> Result<AdmitOpReservation, StoreError> {
    if mk.as_bytes().contains(&0) || raw.as_bytes().contains(&0) {
        return Err(StoreError::fatal(
            "corrupt admit_op_reservation_v1 meta row (embedded NUL byte)",
        ));
    }
    let key_op = mk
        .strip_prefix(ADMIT_OP_RESERVATION_PREFIX)
        .ok_or_else(|| {
            StoreError::fatal(format!(
                "corrupt admit_op_reservation_v1 key '{mk}' (missing prefix)"
            ))
        })?;
    if !is_valid_op_token(key_op) {
        return Err(StoreError::fatal(format!(
            "corrupt admit_op_reservation_v1 key '{mk}': invalid admit_op_id '{key_op}'"
        )));
    }
    validate_json_object_no_dup_keys(raw).map_err(|e| {
        StoreError::fatal(format!(
            "corrupt admit_op_reservation_v1 JSON for key '{mk}': {e}"
        ))
    })?;
    let resv: AdmitOpReservation = serde_json::from_str(raw).map_err(|e| {
        StoreError::fatal(format!(
            "corrupt admit_op_reservation_v1 JSON for key '{mk}': {e}"
        ))
    })?;
    if resv.admit_op_id != key_op {
        return Err(StoreError::fatal(format!(
            "corrupt admit_op_reservation_v1 op_id mismatch for key '{mk}': key='{key_op}' != record='{}'",
            resv.admit_op_id
        )));
    }
    if !matches!(resv.state.as_str(), "RESERVED" | "COMMITTED" | "ABORTED") {
        return Err(StoreError::fatal(format!(
            "corrupt admit_op_reservation_v1 invalid state '{}' for key '{mk}'",
            resv.state
        )));
    }
    validate_persisted_worker_id(&resv.worker_id).map_err(|msg| {
        StoreError::fatal(format!(
            "corrupt admit_op_reservation_v1 worker_id '{}' in key '{mk}': {msg}",
            resv.worker_id
        ))
    })?;
    if resv.router_run_id.trim().is_empty() {
        return Err(StoreError::fatal(format!(
            "corrupt admit_op_reservation_v1 empty router_run_id in key '{mk}'"
        )));
    }
    if let Some(ref u) = resv.url {
        if !(u.starts_with("http://") || u.starts_with("https://")) {
            return Err(StoreError::fatal(format!(
                "corrupt admit_op_reservation_v1 url '{u}' in key '{mk}' (expected http:// or https://)"
            )));
        }
        let _ = crate::auth::canonical_endpoint_key(u).map_err(|e| {
            StoreError::fatal(format!(
                "corrupt admit_op_reservation_v1 canonical url '{u}' in key '{mk}': {e}"
            ))
        })?;
    }
    Ok(resv)
}

pub fn parse_and_validate_admit_receipt_row(
    mk: &str,
    raw: &str,
) -> Result<AdmitCommitReceipt, StoreError> {
    if mk.as_bytes().contains(&0) || raw.as_bytes().contains(&0) {
        return Err(StoreError::fatal(
            "corrupt admit_commit_receipt_v1 meta row (embedded NUL byte)",
        ));
    }
    let key_op = mk
        .strip_prefix(ADMIT_COMMIT_RECEIPT_PREFIX)
        .ok_or_else(|| {
            StoreError::fatal(format!(
                "corrupt admit_commit_receipt_v1 key '{mk}' (missing prefix)"
            ))
        })?;
    if !is_valid_op_token(key_op) {
        return Err(StoreError::fatal(format!(
            "corrupt admit_commit_receipt_v1 key '{mk}': invalid admit_op_id '{key_op}'"
        )));
    }
    validate_json_object_no_dup_keys(raw).map_err(|e| {
        StoreError::fatal(format!(
            "corrupt admit_commit_receipt_v1 JSON for key '{mk}': {e}"
        ))
    })?;
    let rcpt: AdmitCommitReceipt = serde_json::from_str(raw).map_err(|e| {
        StoreError::fatal(format!(
            "corrupt admit_commit_receipt_v1 JSON for key '{mk}': {e}"
        ))
    })?;
    if rcpt.admit_op_id != key_op {
        return Err(StoreError::fatal(format!(
            "corrupt admit_commit_receipt_v1 op_id mismatch for key '{mk}': key='{key_op}' != record='{}'",
            rcpt.admit_op_id
        )));
    }
    validate_persisted_worker_id(&rcpt.worker_id).map_err(|msg| {
        StoreError::fatal(format!(
            "corrupt admit_commit_receipt_v1 worker_id '{}' in key '{mk}': {msg}",
            rcpt.worker_id
        ))
    })?;
    if !(rcpt.url.starts_with("http://") || rcpt.url.starts_with("https://")) {
        return Err(StoreError::fatal(format!(
            "corrupt admit_commit_receipt_v1 url '{}' in key '{mk}' (expected http:// or https://)",
            rcpt.url
        )));
    }
    let _ = crate::auth::canonical_endpoint_key(&rcpt.url).map_err(|e| {
        StoreError::fatal(format!(
            "corrupt admit_commit_receipt_v1 canonical url '{}' in key '{mk}': {e}",
            rcpt.url
        ))
    })?;
    if rcpt.router_run_id.trim().is_empty() {
        return Err(StoreError::fatal(format!(
            "corrupt admit_commit_receipt_v1 empty router_run_id in key '{mk}'"
        )));
    }
    if rcpt
        .coverage_snapshot
        .protected_tiers
        .iter()
        .any(|t| !t.is_finite())
    {
        return Err(StoreError::fatal(format!(
            "corrupt admit_commit_receipt_v1 non-finite tier in key '{mk}'"
        )));
    }
    Ok(rcpt)
}

pub fn parse_and_validate_stop_fence_row(
    mk: &str,
    raw: &str,
) -> Result<(String, StopFenceRecord), StoreError> {
    if mk.as_bytes().contains(&0) || raw.as_bytes().contains(&0) {
        return Err(StoreError::fatal(
            "corrupt stop_fence_v1 meta row (embedded NUL byte)",
        ));
    }
    let key_ep = mk.strip_prefix(STOP_FENCE_PREFIX).ok_or_else(|| {
        StoreError::fatal(format!("corrupt stop_fence_v1 key '{mk}' (missing prefix)"))
    })?;
    let key_canon = crate::auth::canonical_endpoint_key(key_ep).map_err(|e| {
        StoreError::fatal(format!("corrupt stop_fence_v1 key endpoint '{key_ep}': {e}"))
    })?;
    if key_ep != key_canon {
        return Err(StoreError::fatal(format!(
            "corrupt stop_fence_v1 key '{mk}': non-canonical endpoint key (expected '{key_canon}')"
        )));
    }
    validate_json_object_no_dup_keys(raw).map_err(|e| {
        StoreError::fatal(format!(
            "corrupt stop_fence_v1 JSON for key '{mk}': {e}"
        ))
    })?;
    let rec: StopFenceRecord = serde_json::from_str(raw).map_err(|e| {
        StoreError::fatal(format!(
            "corrupt stop_fence_v1 JSON for key '{mk}': {e}"
        ))
    })?;
    let rec_canon = crate::auth::canonical_endpoint_key(&rec.endpoint).map_err(|e| {
        StoreError::fatal(format!(
            "corrupt stop_fence_v1 record endpoint '{}' in key '{mk}': {e}",
            rec.endpoint
        ))
    })?;
    if rec_canon != key_canon {
        return Err(StoreError::fatal(format!(
            "corrupt stop_fence_v1 endpoint mismatch in key '{mk}': key='{key_canon}' vs record='{rec_canon}'"
        )));
    }
    if !matches!(
        rec.auth_mode.as_str(),
        "none" | "prepared" | "coverage_verified" | "maintenance_force_lease"
    ) {
        return Err(StoreError::fatal(format!(
            "corrupt stop_fence_v1 unknown auth_mode '{}' in key '{mk}'",
            rec.auth_mode
        )));
    }
    if rec.active {
        if rec.fence_gen == 0 {
            return Err(StoreError::fatal(format!(
                "corrupt active stop_fence_v1 in key '{mk}': fence_gen must be >= 1"
            )));
        }
        if !rec.op_id.as_deref().is_some_and(is_valid_op_token) {
            return Err(StoreError::fatal(format!(
                "corrupt active stop_fence_v1 in key '{mk}': missing or invalid op_id"
            )));
        }
        if let Some(ref wid) = rec.worker_id {
            validate_persisted_worker_id(wid).map_err(|msg| {
                StoreError::fatal(format!(
                    "corrupt active stop_fence_v1 worker_id '{wid}' in key '{mk}': {msg}"
                ))
            })?;
        }
        if rec.auth_mode == "prepared" && (rec.removal_committed || rec.worker_id.is_none()) {
            return Err(StoreError::fatal(format!(
                "corrupt prepared stop_fence_v1 in key '{mk}': invalid removal_committed/worker_id"
            )));
        }
        if matches!(
            rec.auth_mode.as_str(),
            "coverage_verified" | "maintenance_force_lease"
        ) && !rec.removal_committed
        {
            return Err(StoreError::fatal(format!(
                "corrupt committed stop_fence_v1 in key '{mk}': removal_committed must be true"
            )));
        }
    }
    Ok((key_canon, rec))
}

fn parse_admission_snapshot_from_meta(
    meta: &HashMap<String, String>,
    worker_id: &str,
    norm_url: &str,
    canon_ep: &str,
    stop_fence_ep: Option<&str>,
    inv_epoch: u64,
) -> Result<DurableAdmissionSnapshot, StoreError> {
    let target_key = worker_ext_meta_key(worker_id, norm_url);
    let mut worker_ext: Option<WorkerExtRecord> = None;
    let mut alias_records: Vec<(String, WorkerExtRecord)> = Vec::new();
    for (mk, raw) in meta {
        if !mk.starts_with(WORKER_EXT_PREFIX) {
            continue;
        }
        let (p_id, p_url, p_ext) = parse_and_validate_worker_ext_row(mk, raw)?;
        if mk == &target_key {
            worker_ext = Some(p_ext);
        } else if p_id == worker_id {
            let p_canon = crate::auth::canonical_endpoint_key(&p_url).map_err(|e| {
                StoreError::fatal(format!(
                    "corrupt worker_ext_v1 canonical url '{p_url}': {e}"
                ))
            })?;
            if p_canon == canon_ep {
                alias_records.push((p_url, p_ext));
            }
        }
    }
    alias_records.sort_by(|a, b| a.0.cmp(&b.0));
    let stop_fence = if let Some(ep) = stop_fence_ep {
        let sf_key = stop_fence_meta_key(ep);
        match meta.get(&sf_key) {
            Some(raw) => Some(parse_and_validate_stop_fence_row(&sf_key, raw)?.1),
            None => None,
        }
    } else {
        None
    };
    Ok(DurableAdmissionSnapshot {
        worker_ext,
        alias_records,
        inventory_epoch: inv_epoch,
        stop_fence,
    })
}

fn parse_stop_fences_from_meta(
    meta: &HashMap<String, String>,
    endpoints: &[String],
) -> Result<Vec<(String, Option<StopFenceRecord>)>, StoreError> {
    let mut out = Vec::with_capacity(endpoints.len());
    for ep in endpoints {
        let sf_key = stop_fence_meta_key(ep);
        let rec = match meta.get(&sf_key) {
            Some(raw) => Some(parse_and_validate_stop_fence_row(&sf_key, raw)?.1),
            None => None,
        };
        out.push((ep.clone(), rec));
    }
    Ok(out)
}

fn parse_named_prepub_snapshot_from_meta(
    meta: &HashMap<String, String>,
    worker_id: &str,
    norm_url: &str,
    canon_ep: &str,
    admit_op_id: &str,
) -> Result<DurableNamedPrepubSnapshot, StoreError> {
    let target_key = worker_ext_meta_key(worker_id, norm_url);
    let mut worker_ext: Option<WorkerExtRecord> = None;
    let mut alias_records: Vec<(String, WorkerExtRecord)> = Vec::new();
    for (mk, raw) in meta {
        if !mk.starts_with(WORKER_EXT_PREFIX) {
            continue;
        }
        let (p_id, p_url, p_ext) = parse_and_validate_worker_ext_row(mk, raw)?;
        if mk == &target_key {
            worker_ext = Some(p_ext);
        } else if p_id == worker_id {
            let p_canon = crate::auth::canonical_endpoint_key(&p_url).map_err(|e| {
                StoreError::fatal(format!(
                    "corrupt worker_ext_v1 canonical url '{p_url}': {e}"
                ))
            })?;
            if p_canon == canon_ep {
                alias_records.push((p_url, p_ext));
            }
        }
    }
    alias_records.sort_by(|a, b| a.0.cmp(&b.0));
    let resv_key = admit_op_reservation_meta_key(admit_op_id);
    let admit_reservation = match meta.get(&resv_key) {
        Some(raw) => Some(parse_and_validate_admit_reservation_row(&resv_key, raw)?),
        None => None,
    };
    Ok(DurableNamedPrepubSnapshot {
        worker_ext,
        alias_records,
        admit_reservation,
    })
}

fn parse_named_commit_snapshot_from_meta(
    meta: &HashMap<String, String>,
    worker_id: &str,
    norm_url: Option<&str>,
    canon_ep: Option<&str>,
    stop_fence_ep: Option<&str>,
    admit_op_id: &str,
    inv_epoch: u64,
) -> Result<DurableNamedCommitSnapshot, StoreError> {
    let resv_key = admit_op_reservation_meta_key(admit_op_id);
    let admit_reservation = match meta.get(&resv_key) {
        Some(raw) => Some(parse_and_validate_admit_reservation_row(&resv_key, raw)?),
        None => None,
    };
    let admit_receipt = parse_admit_receipt_from_meta(meta, admit_op_id)?;

    let eff_norm_url: Option<&str> =
        norm_url.or_else(|| admit_receipt.as_ref().map(|r| r.url.as_str()));
    let eff_canon_ep: Option<String> = canon_ep
        .map(str::to_string)
        .or_else(|| {
            eff_norm_url.and_then(|u| crate::auth::canonical_endpoint_key(u).ok())
        })
        .or_else(|| admit_reservation.as_ref().and_then(|r| r.url.clone()));

    let target_key: Option<String> =
        eff_norm_url.map(|u| worker_ext_meta_key(worker_id, u));
    let mut worker_ext: Option<WorkerExtRecord> = None;
    let mut alias_records: Vec<(String, WorkerExtRecord)> = Vec::new();
    for (mk, raw) in meta {
        if !mk.starts_with(WORKER_EXT_PREFIX) {
            continue;
        }
        let (p_id, p_url, p_ext) = parse_and_validate_worker_ext_row(mk, raw)?;
        if target_key.as_deref() == Some(mk.as_str()) {
            worker_ext = Some(p_ext);
        } else if p_id == worker_id {
            if let Some(ref ce) = eff_canon_ep {
                let p_canon = crate::auth::canonical_endpoint_key(&p_url).map_err(|e| {
                    StoreError::fatal(format!(
                        "corrupt worker_ext_v1 canonical url '{p_url}': {e}"
                    ))
                })?;
                if &p_canon == ce {
                    alias_records.push((p_url, p_ext));
                }
            }
        }
    }
    alias_records.sort_by(|a, b| a.0.cmp(&b.0));

    let stop_fence = if let Some(ep) = stop_fence_ep {
        let sf_key = stop_fence_meta_key(ep);
        match meta.get(&sf_key) {
            Some(raw) => Some(parse_and_validate_stop_fence_row(&sf_key, raw)?.1),
            None => None,
        }
    } else {
        None
    };

    Ok(DurableNamedCommitSnapshot {
        worker_ext,
        alias_records,
        inventory_epoch: inv_epoch,
        stop_fence,
        admit_reservation,
        admit_receipt,
    })
}

fn parse_admit_receipt_from_meta(
    meta: &HashMap<String, String>,
    admit_op_id: &str,
) -> Result<Option<AdmitCommitReceipt>, StoreError> {
    let rcpt_key = admit_commit_receipt_meta_key(admit_op_id);
    match meta.get(&rcpt_key) {
        Some(raw) => Ok(Some(parse_and_validate_admit_receipt_row(&rcpt_key, raw)?)),
        None => Ok(None),
    }
}

fn parse_reconciled_membership_snapshot_from_meta(
    meta: &HashMap<String, String>,
    worker_ext_keys: &[(String, String)],
    admit_op_ids: &[String],
    inv_epoch: u64,
) -> Result<DurableReconciledMembershipSnapshot, StoreError> {
    let rec_epoch = parse_strict_epoch_u64(
        UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY,
        meta.get(UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY),
    )?;
    let mut worker_exts = Vec::with_capacity(worker_ext_keys.len());
    for (wid, raw_url) in worker_ext_keys {
        let mk = worker_ext_meta_key(wid, raw_url);
        let ext = match meta.get(&mk) {
            Some(raw) => Some(parse_and_validate_worker_ext_row(&mk, raw)?.2),
            None => None,
        };
        worker_exts.push((wid.clone(), raw_url.clone(), ext));
    }
    let mut admit_reservations = Vec::with_capacity(admit_op_ids.len());
    for op_id in admit_op_ids {
        let rk = admit_op_reservation_meta_key(op_id);
        let resv = match meta.get(&rk) {
            Some(raw) => Some(parse_and_validate_admit_reservation_row(&rk, raw)?),
            None => None,
        };
        admit_reservations.push((op_id.clone(), resv));
    }
    Ok(DurableReconciledMembershipSnapshot {
        inventory_epoch: inv_epoch,
        unclean_coverage_reconciled_epoch: rec_epoch,
        worker_exts,
        admit_reservations,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdmissionResvState {
    None,
    Reserved,
    Committed,
    Aborted,
}

fn classify_resv_state(resv: Option<&AdmitOpReservation>) -> Result<AdmissionResvState, StoreError> {
    match resv.map(|r| r.state.as_str()) {
        None => Ok(AdmissionResvState::None),
        Some("RESERVED") => Ok(AdmissionResvState::Reserved),
        Some("COMMITTED") => Ok(AdmissionResvState::Committed),
        Some("ABORTED") => Ok(AdmissionResvState::Aborted),
        Some(other) => Err(StoreError::fatal(format!(
            "corrupt admit_op_reservation_v1 invalid state '{other}'"
        ))),
    }
}

struct ParsedAdmissionMeta {
    worker_ext_entries: Vec<(String, String, WorkerExtRecord)>,
    reservations: BTreeMap<String, AdmitOpReservation>,
    receipts: BTreeMap<String, AdmitCommitReceipt>,
    pending_by_op: BTreeMap<String, Vec<(String, String, String, String)>>, // (wid, raw_url, canon_ep, run_id)
    violations: Vec<AdmissionStateViolation>,
}

fn parse_and_audit_admission_meta(
    meta: &HashMap<String, String>,
) -> Result<ParsedAdmissionMeta, StoreError> {
    let mut worker_ext_entries: Vec<(String, String, WorkerExtRecord)> = Vec::new();
    let mut reservations: BTreeMap<String, AdmitOpReservation> = BTreeMap::new();
    let mut receipts: BTreeMap<String, AdmitCommitReceipt> = BTreeMap::new();
    for (mk, raw) in meta {
        if mk.starts_with(WORKER_EXT_PREFIX) {
            worker_ext_entries.push(parse_and_validate_worker_ext_row(mk, raw)?);
        } else if mk.starts_with(ADMIT_OP_RESERVATION_PREFIX) {
            let resv = parse_and_validate_admit_reservation_row(mk, raw)?;
            reservations.insert(resv.admit_op_id.clone(), resv);
        } else if mk.starts_with(ADMIT_COMMIT_RECEIPT_PREFIX) {
            let rcpt = parse_and_validate_admit_receipt_row(mk, raw)?;
            receipts.insert(rcpt.admit_op_id.clone(), rcpt);
        }
    }
    worker_ext_entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut pending_by_op: BTreeMap<String, Vec<(String, String, String, String)>> = BTreeMap::new();
    for (wid, raw_url, ext) in &worker_ext_entries {
        let Some(ref op_id) = ext.pending_admit_op else {
            continue;
        };
        let canon_ep = crate::auth::canonical_endpoint_key(raw_url).map_err(|e| {
            StoreError::fatal(format!(
                "corrupt worker_ext_v1 canonical url '{raw_url}': {e}"
            ))
        })?;
        let run_id = ext.pending_admit_run_id.clone().unwrap_or_default();
        pending_by_op.entry(op_id.clone()).or_default().push((
            wid.clone(),
            raw_url.clone(),
            canon_ep,
            run_id,
        ));
    }

    let mut all_op_ids: BTreeSet<String> = BTreeSet::new();
    for k in receipts.keys() {
        all_op_ids.insert(k.clone());
    }
    for k in reservations.keys() {
        all_op_ids.insert(k.clone());
    }
    for k in pending_by_op.keys() {
        all_op_ids.insert(k.clone());
    }

    let mut violations: Vec<AdmissionStateViolation> = Vec::new();
    for op_id in all_op_ids {
        let rcpt = receipts.get(&op_id);
        let resv = reservations.get(&op_id);
        let pending_list = pending_by_op.get(&op_id).map(Vec::as_slice).unwrap_or(&[]);
        let resv_state = classify_resv_state(resv)?;
        let rcpt_present = rcpt.is_some();
        let pending_present = !pending_list.is_empty();

        // Default-Deny 16-state matrix across (receipt_present, reservation_state, pending_admit_op_present).
        // ONLY 5 valid combinations are allowlisted; ALL other 11 combinations fail closed!
        match (rcpt_present, resv_state, pending_present) {
            (false, AdmissionResvState::None, false)
            | (false, AdmissionResvState::Reserved, false)
            | (false, AdmissionResvState::Aborted, false) => {}
            (false, AdmissionResvState::Reserved, true) => {
                let r = resv.unwrap();
                let r_canon = match r.url.as_deref() {
                    Some(u) if !u.is_empty() => Some(
                        crate::auth::canonical_endpoint_key(u).map_err(|e| {
                            StoreError::fatal(format!(
                                "corrupt admit_op_reservation_v1 canonical url '{u}': {e}"
                            ))
                        })?,
                    ),
                    _ => None,
                };
                let mut seen_canon: Option<&str> = r_canon.as_deref();
                for (wid, _raw_url, canon_ep, run_id) in pending_list {
                    if wid != &r.worker_id {
                        violations.push(AdmissionStateViolation {
                            op_id: op_id.clone(),
                            violation: "pending_ext_vs_reservation_mismatch".to_string(),
                            detail: format!(
                                "pending_admit_op worker_id '{wid}' != reservation worker_id '{}'",
                                r.worker_id
                            ),
                        });
                    }
                    if let Some(prev_canon) = seen_canon {
                        if prev_canon != canon_ep.as_str() {
                            violations.push(AdmissionStateViolation {
                                op_id: op_id.clone(),
                                violation: "pending_ext_vs_reservation_mismatch".to_string(),
                                detail: format!(
                                    "pending_admit_op endpoint '{canon_ep}' != '{prev_canon}'"
                                ),
                            });
                        }
                    } else {
                        seen_canon = Some(canon_ep.as_str());
                    }
                    if !run_id.is_empty() && run_id != &r.router_run_id {
                        violations.push(AdmissionStateViolation {
                            op_id: op_id.clone(),
                            violation: "pending_ext_vs_reservation_mismatch".to_string(),
                            detail: format!(
                                "pending_admit_run_id '{run_id}' != reservation router_run_id '{}'",
                                r.router_run_id
                            ),
                        });
                    }
                }
            }
            (true, AdmissionResvState::Committed, false) => {
                let c = rcpt.unwrap();
                let r = resv.unwrap();
                let c_canon = crate::auth::canonical_endpoint_key(&c.url).map_err(|e| {
                    StoreError::fatal(format!(
                        "corrupt admit_commit_receipt_v1 canonical url '{}': {e}",
                        c.url
                    ))
                })?;
                let r_ep_ok = match r.url.as_deref() {
                    Some(u) if !u.is_empty() => {
                        let r_canon = crate::auth::canonical_endpoint_key(u).map_err(|e| {
                            StoreError::fatal(format!(
                                "corrupt admit_op_reservation_v1 canonical url '{u}': {e}"
                            ))
                        })?;
                        r_canon == c_canon
                    }
                    _ => true,
                };
                if c.worker_id != r.worker_id
                    || c.expected_admit_gen != r.expected_admit_gen
                    || c.router_run_id != r.router_run_id
                    || !r_ep_ok
                {
                    violations.push(AdmissionStateViolation {
                        op_id: op_id.clone(),
                        violation: "receipt_vs_reservation_payload_mismatch".to_string(),
                        detail: format!(
                            "receipt ({}, gen={}, run={}) != committed reservation ({}, gen={}, run={})",
                            c.worker_id,
                            c.expected_admit_gen,
                            c.router_run_id,
                            r.worker_id,
                            r.expected_admit_gen,
                            r.router_run_id
                        ),
                    });
                }
            }
            // All 11 disallowed combinations (Default-Deny):
            (false, AdmissionResvState::None, true) => {
                violations.push(AdmissionStateViolation {
                    op_id: op_id.clone(),
                    violation: "orphan_pending_admit_op".to_string(),
                    detail: "worker_ext.pending_admit_op present without RESERVED reservation or receipt"
                        .to_string(),
                });
            }
            (true, AdmissionResvState::Aborted, false | true) => {
                violations.push(AdmissionStateViolation {
                    op_id: op_id.clone(),
                    violation: "receipt_vs_aborted".to_string(),
                    detail: format!(
                        "immutable commit receipt coexists with ABORTED reservation (pending_ext={pending_present})"
                    ),
                });
            }
            (true, AdmissionResvState::Reserved, false | true) => {
                violations.push(AdmissionStateViolation {
                    op_id: op_id.clone(),
                    violation: "receipt_vs_reserved".to_string(),
                    detail: format!(
                        "immutable commit receipt coexists with RESERVED reservation (pending_ext={pending_present})"
                    ),
                });
            }
            (true, AdmissionResvState::None, false | true) => {
                violations.push(AdmissionStateViolation {
                    op_id: op_id.clone(),
                    violation: "receipt_missing_reservation".to_string(),
                    detail: format!(
                        "immutable commit receipt present without matching COMMITTED reservation (pending_ext={pending_present})"
                    ),
                });
            }
            (true, AdmissionResvState::Committed, true) => {
                violations.push(AdmissionStateViolation {
                    op_id: op_id.clone(),
                    violation: "receipt_vs_pending_ext".to_string(),
                    detail: "immutable commit receipt + COMMITTED reservation still has residual worker_ext.pending_admit_op"
                        .to_string(),
                });
            }
            (false, AdmissionResvState::Committed, false | true) => {
                violations.push(AdmissionStateViolation {
                    op_id: op_id.clone(),
                    violation: "committed_missing_receipt".to_string(),
                    detail: format!(
                        "COMMITTED reservation present without immutable commit receipt (pending_ext={pending_present})"
                    ),
                });
            }
            (false, AdmissionResvState::Aborted, true) => {
                violations.push(AdmissionStateViolation {
                    op_id: op_id.clone(),
                    violation: "aborted_vs_pending_ext".to_string(),
                    detail: "ABORTED reservation still has residual worker_ext.pending_admit_op"
                        .to_string(),
                });
            }
        }
    }

    Ok(ParsedAdmissionMeta {
        worker_ext_entries,
        reservations,
        receipts,
        pending_by_op,
        violations,
    })
}

pub fn audit_admission_state_matrix_from_meta(
    meta: &HashMap<String, String>,
) -> Result<Vec<AdmissionStateViolation>, StoreError> {
    Ok(parse_and_audit_admission_meta(meta)?.violations)
}

fn format_admission_violations(violations: &[AdmissionStateViolation]) -> String {
    violations
        .iter()
        .map(|v| format!("{}:{} ({})", v.op_id, v.violation, v.detail))
        .collect::<Vec<_>>()
        .join("; ")
}

fn parse_durable_admission_inventory_from_meta(
    meta: &HashMap<String, String>,
    inv_epoch: u64,
) -> Result<DurableAdmissionInventory, StoreError> {
    let rec_epoch = parse_strict_epoch_u64(
        UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY,
        meta.get(UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY),
    )?;
    let parsed = parse_and_audit_admission_meta(meta)?;
    if !parsed.violations.is_empty() {
        return Err(StoreError::corrupt_contradictory_admission_state(format!(
            "corrupt contradictory admission state: {}",
            format_admission_violations(&parsed.violations)
        )));
    }

    let mut unresolved_pending: Vec<DurablePendingAdmission> = Vec::new();
    for resv in parsed.reservations.values() {
        if resv.state != "RESERVED" {
            continue;
        }
        let mut canon_ep = match resv.url.as_deref() {
            Some(u) if !u.is_empty() => Some(crate::auth::canonical_endpoint_key(u).map_err(
                |e| {
                    StoreError::fatal(format!(
                        "corrupt admit_op_reservation_v1 canonical url '{u}': {e}"
                    ))
                },
            )?),
            _ => None,
        };
        let mut raw_urls: Vec<String> = Vec::new();
        if let Some(entries) = parsed.pending_by_op.get(&resv.admit_op_id) {
            for (_wid, raw_url, ep, _run_id) in entries {
                if canon_ep.is_none() {
                    canon_ep = Some(ep.clone());
                }
                if !raw_urls.contains(raw_url) {
                    raw_urls.push(raw_url.clone());
                }
            }
        }
        raw_urls.sort();
        raw_urls.dedup();
        unresolved_pending.push(DurablePendingAdmission {
            admit_op_id: resv.admit_op_id.clone(),
            worker_id: resv.worker_id.clone(),
            expected_admit_gen: resv.expected_admit_gen,
            router_run_id: resv.router_run_id.clone(),
            canon_ep,
            raw_urls,
        });
    }

    let mut stop_fences: BTreeMap<String, StopFenceRecord> = BTreeMap::new();
    for (mk, raw) in meta {
        if mk.starts_with(STOP_FENCE_PREFIX) {
            let (key_canon, rec) = parse_and_validate_stop_fence_row(mk, raw)?;
            if stop_fences.insert(key_canon.clone(), rec).is_some() {
                return Err(StoreError::fatal(format!(
                    "corrupt safety store: duplicate stop_fence_v1 canonical endpoint '{key_canon}'"
                )));
            }
        }
    }

    Ok(DurableAdmissionInventory {
        inventory_epoch: inv_epoch,
        unclean_coverage_reconciled_epoch: rec_epoch,
        worker_ext_entries: parsed.worker_ext_entries,
        reservations: parsed.reservations,
        receipts: parsed.receipts,
        stop_fences,
        unresolved_pending,
    })
}

/// Strictly read-only diagnostic helper listing all 16-state admission matrix violations
/// in an on-disk safety store (used for pre-upgrade gating & offline repair planning).
pub fn inspect_admission_state_violations(
    configured_state_path: &str,
) -> Result<Vec<AdmissionStateViolation>, StoreError> {
    let (resolved_db_path, _lock_path, _legacy_path) =
        resolve_canonical_state_paths(configured_state_path)?;
    if !resolved_db_path.is_file() {
        return Ok(Vec::new());
    }
    let conn = SqliteConn::open_readonly(&resolved_db_path)?;
    conn.exec("BEGIN DEFERRED")?;
    let res = (|| -> Result<Vec<AdmissionStateViolation>, StoreError> {
        let raw_rows = conn.read_meta_rows_raw()?;
        let mut meta_map: HashMap<String, String> = HashMap::new();
        for row in raw_rows {
            let is_admit_meta = row.k_text.as_deref().is_some_and(|s| {
                s.starts_with(WORKER_EXT_PREFIX)
                    || s.starts_with(ADMIT_OP_RESERVATION_PREFIX)
                    || s.starts_with(ADMIT_COMMIT_RECEIPT_PREFIX)
            }) || is_ascii_prefix_in_any_encoding(&row.k_raw, WORKER_EXT_PREFIX)
                || is_ascii_prefix_in_any_encoding(&row.k_raw, ADMIT_OP_RESERVATION_PREFIX)
                || is_ascii_prefix_in_any_encoding(&row.k_raw, ADMIT_COMMIT_RECEIPT_PREFIX);
            if !is_admit_meta {
                continue;
            }
            if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                return Err(StoreError::fatal(
                    "corrupt safety store: non-TEXT admission meta row",
                ));
            }
            let k = row
                .k_text
                .ok_or_else(|| StoreError::fatal("corrupt safety store: undecodable meta key"))?;
            let v = row
                .v_text
                .ok_or_else(|| StoreError::fatal("corrupt safety store: undecodable meta value"))?;
            meta_map.insert(k, v);
        }
        audit_admission_state_matrix_from_meta(&meta_map)
    })();
    let _ = conn.exec("ROLLBACK");
    res
}

impl SafetyStoreHandle {
    /// Audited offline transactional repair helper for contradictory admission states.
    ///
    /// Acquires exclusive non-blocking `flock(LOCK_EX | LOCK_NB)` on `{db_path}.lock` (refusing
    /// if a live router holds the lock) and runs ONE atomic `BEGIN IMMEDIATE ... COMMIT`
    /// transaction:
    /// - NEVER writes `"ABORTED"` when an immutable commit receipt exists;
    /// - For receipt-backed contradictions (`(T, RESERVED, F|T)`, `(T, COMMITTED, T)`,
    ///   `(T, None, F|T)`): validates receipt payload consistency against any reservation /
    ///   `worker_ext.pending_admit_op`, promotes/reconstructs `COMMITTED`, and clears matching
    ///   `pending_admit_op`;
    /// - For `(F, None, T)` (`orphan_pending_admit_op`): clears orphan `pending_admit_op`;
    /// - Refuses fail-closed (rolls back) on `(T, ABORTED, *)`, `(F, COMMITTED, *)`,
    ///   `(F, ABORTED, T)`, or any payload conflict!
    pub fn repair_contradictory_admissions_offline(
        configured_state_path: &str,
    ) -> Result<OfflineAdmissionRepairReport, StoreError> {
        let (lex_db_path, _lex_lock_path, lex_legacy_path) =
            resolve_canonical_state_paths(configured_state_path)?;
        let (resolved_db_path, lock_path, _legacy_path) =
            resolve_verified_db_and_lock_paths(&lex_db_path, &lex_legacy_path, true, false)?;
        let (lock_file, locked_db_guard) = acquire_verified_exclusive_store_lock(
            &lock_path,
            &resolved_db_path,
            true,
            false,
            "offline repair refused",
        )?;
        let locked_db_identity = locked_db_guard.as_ref().map(|(_, id)| *id);

        let (mut conn, _db_identity) = open_verified_sqlite_connection(
            &resolved_db_path,
            SqliteOpenMode::ExistingReadWrite,
            locked_db_identity,
            "offline repair refused",
        )?;
        drop(locked_db_guard);
        conn.begin_immediate()?;
        let tx_res = (|| -> Result<OfflineAdmissionRepairReport, StoreError> {
            let raw_rows = conn.read_meta_rows_raw()?;
            let mut meta_map: HashMap<String, String> = HashMap::new();
            for row in raw_rows {
                let is_admit_or_epoch = row.k_text.as_deref().is_some_and(|s| {
                    s.starts_with(WORKER_EXT_PREFIX)
                        || s.starts_with(ADMIT_OP_RESERVATION_PREFIX)
                        || s.starts_with(ADMIT_COMMIT_RECEIPT_PREFIX)
                        || s == INVENTORY_EPOCH_META_KEY
                        || s == UNCLEAN_CRASH_EPOCH_META_KEY
                        || s == UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY
                }) || is_ascii_prefix_in_any_encoding(&row.k_raw, WORKER_EXT_PREFIX)
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, ADMIT_OP_RESERVATION_PREFIX)
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, ADMIT_COMMIT_RECEIPT_PREFIX);
                if !is_admit_or_epoch {
                    continue;
                }
                if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                    return Err(StoreError::fatal(
                        "offline repair refused: non-TEXT admission or epoch meta row",
                    ));
                }
                let k = row.k_text.ok_or_else(|| {
                    StoreError::fatal("offline repair refused: undecodable meta key")
                })?;
                let v = row.v_text.ok_or_else(|| {
                    StoreError::fatal("offline repair refused: undecodable meta value")
                })?;
                if k.as_bytes().contains(&0) || v.as_bytes().contains(&0) {
                    return Err(StoreError::fatal(
                        "offline repair refused: embedded NUL in admission meta row",
                    ));
                }
                meta_map.insert(k, v);
            }

            let inv_epoch = parse_strict_epoch_u64(
                INVENTORY_EPOCH_META_KEY,
                meta_map.get(INVENTORY_EPOCH_META_KEY),
            )?;
            let parsed = parse_and_audit_admission_meta(&meta_map)?;
            let mut ext_by_mk: BTreeMap<String, WorkerExtRecord> = BTreeMap::new();
            for (wid, raw_url, ext) in &parsed.worker_ext_entries {
                ext_by_mk.insert(worker_ext_meta_key(wid, raw_url), ext.clone());
            }
            let mut dirty_ext_keys: BTreeSet<String> = BTreeSet::new();
            let mut updated_resvs: BTreeMap<String, AdmitOpReservation> = BTreeMap::new();
            let mut report = OfflineAdmissionRepairReport::default();

            let mut all_op_ids: BTreeSet<String> = BTreeSet::new();
            for k in parsed.receipts.keys() {
                all_op_ids.insert(k.clone());
            }
            for k in parsed.reservations.keys() {
                all_op_ids.insert(k.clone());
            }
            for k in parsed.pending_by_op.keys() {
                all_op_ids.insert(k.clone());
            }

            for op_id in all_op_ids {
                let rcpt = parsed.receipts.get(&op_id);
                let resv = parsed.reservations.get(&op_id);
                let pending_list = parsed
                    .pending_by_op
                    .get(&op_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let resv_state = classify_resv_state(resv)?;
                let rcpt_present = rcpt.is_some();
                let pending_present = !pending_list.is_empty();

                match (rcpt_present, resv_state, pending_present) {
                    (false, AdmissionResvState::None, false)
                    | (false, AdmissionResvState::Reserved, false)
                    | (false, AdmissionResvState::Aborted, false) => {}
                    (false, AdmissionResvState::Reserved, true)
                    | (true, AdmissionResvState::Committed, false) => {
                        // Valid state combination, but check if payload violation was recorded.
                        if let Some(v) = parsed.violations.iter().find(|v| v.op_id == op_id) {
                            return Err(StoreError::corrupt_contradictory_admission_state(format!(
                                "offline repair refused unrecoverable payload conflict for '{op_id}': {}: {}",
                                v.violation, v.detail
                            )));
                        }
                    }
                    // Receipt-backed repairable contradictions: NEVER write ABORTED!
                    (true, AdmissionResvState::Reserved, false | true)
                    | (true, AdmissionResvState::Committed, true)
                    | (true, AdmissionResvState::None, false | true) => {
                        let c = rcpt.unwrap();
                        let c_canon = crate::auth::canonical_endpoint_key(&c.url).map_err(|e| {
                            StoreError::fatal(format!(
                                "offline repair refused: invalid receipt url '{}': {e}",
                                c.url
                            ))
                        })?;
                        if let Some(r) = resv {
                            let r_ep_ok = match r.url.as_deref() {
                                Some(u) if !u.is_empty() => {
                                    crate::auth::canonical_endpoint_key(u).map_err(|e| {
                                        StoreError::fatal(format!(
                                            "offline repair refused: invalid reservation url '{u}': {e}"
                                        ))
                                    })? == c_canon
                                }
                                _ => true,
                            };
                            if c.worker_id != r.worker_id
                                || c.expected_admit_gen != r.expected_admit_gen
                                || c.router_run_id != r.router_run_id
                                || !r_ep_ok
                            {
                                return Err(StoreError::corrupt_contradictory_admission_state(
                                    format!(
                                        "offline repair refused: receipt payload conflicts with reservation for '{op_id}'"
                                    ),
                                ));
                            }
                        }
                        for (wid, _raw_url, ep, run_id) in pending_list {
                            if wid != &c.worker_id
                                || ep != &c_canon
                                || (!run_id.is_empty() && run_id != &c.router_run_id)
                            {
                                return Err(StoreError::corrupt_contradictory_admission_state(
                                    format!(
                                        "offline repair refused: receipt payload conflicts with worker_ext pending_admit_op for '{op_id}'"
                                    ),
                                ));
                            }
                        }
                        if resv_state != AdmissionResvState::Committed {
                            let committed = AdmitOpReservation {
                                admit_op_id: op_id.clone(),
                                worker_id: c.worker_id.clone(),
                                url: Some(c_canon.clone()),
                                expected_admit_gen: c.expected_admit_gen,
                                router_run_id: c.router_run_id.clone(),
                                state: "COMMITTED".to_string(),
                            };
                            updated_resvs.insert(op_id.clone(), committed);
                            report.promoted_to_committed.push(op_id.clone());
                        }
                        if pending_present {
                            for (wid, raw_url, _ep, _run_id) in pending_list {
                                let mk = worker_ext_meta_key(wid, raw_url);
                                if let Some(ext) = ext_by_mk.get_mut(&mk) {
                                    ext.pending_admit_op = None;
                                    ext.pending_admit_run_id = None;
                                    dirty_ext_keys.insert(mk);
                                }
                            }
                            report.cleared_pending_ops.push(op_id.clone());
                        }
                    }
                    // Orphan pending_admit_op without receipt or reservation: clear orphan field.
                    (false, AdmissionResvState::None, true) => {
                        for (wid, raw_url, _ep, _run_id) in pending_list {
                            let mk = worker_ext_meta_key(wid, raw_url);
                            if let Some(ext) = ext_by_mk.get_mut(&mk) {
                                ext.pending_admit_op = None;
                                ext.pending_admit_run_id = None;
                                dirty_ext_keys.insert(mk);
                            }
                        }
                        report.cleared_orphan_pending_ops.push(op_id.clone());
                    }
                    // Unrecoverable / terminal contradictions: REFUSE fail-closed!
                    (true, AdmissionResvState::Aborted, false | true) => {
                        return Err(StoreError::corrupt_contradictory_admission_state(format!(
                            "offline repair refused: receipt_vs_aborted for '{op_id}' requires manual cold rebuild"
                        )));
                    }
                    (false, AdmissionResvState::Committed, false | true) => {
                        return Err(StoreError::corrupt_contradictory_admission_state(format!(
                            "offline repair refused: committed_missing_receipt for '{op_id}' requires manual cold rebuild"
                        )));
                    }
                    (false, AdmissionResvState::Aborted, true) => {
                        return Err(StoreError::corrupt_contradictory_admission_state(format!(
                            "offline repair refused: aborted_vs_pending_ext for '{op_id}' requires manual inspection"
                        )));
                    }
                }
            }

            for (op_id, resv) in updated_resvs {
                let rk = admit_op_reservation_meta_key(&op_id);
                let val = serde_json::to_string(&resv).map_err(|e| {
                    StoreError::runtime(format!("serialize repaired reservation failed: {e}"))
                })?;
                conn.set_meta(&rk, &val)?;
                meta_map.insert(rk, val);
            }
            for mk in dirty_ext_keys {
                if let Some(ext) = ext_by_mk.get(&mk) {
                    let val = serde_json::to_string(ext).map_err(|e| {
                        StoreError::runtime(format!("serialize repaired worker_ext failed: {e}"))
                    })?;
                    conn.set_meta(&mk, &val)?;
                    meta_map.insert(mk, val);
                }
            }

            // Re-verify post-repair snapshot passes the full 16-state Default-Deny matrix BEFORE COMMIT!
            let _ = DurableAdmissionInventory::from_verified_snapshot(&meta_map, inv_epoch)?;
            conn.commit()?;
            Ok(report)
        })();

        if tx_res.is_err() && conn.in_transaction {
            let _ = conn.rollback();
        }
        drop(lock_file);
        tx_res
    }
}

/// `--inspect-safety-store <configured_state_path>` (Rev 66 §1.5, Option A).
/// Strictly read-only: NEVER mutates `active_run`, NEVER creates missing DB or lock files.
/// Acquires `{resolved_db_path}.lock` (`LOCK_EX | LOCK_NB`) BEFORE scanning legacy artifacts and
/// reading SQLite in ONE consistent read-only snapshot, failing closed on any unreadable or
/// malformed safety-critical metadata or worker safety row.
pub fn inspect_safety_store(configured_state_path: &str) -> Result<Value, StoreError> {
    let (lex_db_path, lex_lock_path, resolved_legacy_json_path) =
        resolve_canonical_state_paths(configured_state_path)?;
    let (resolved_db_path, lock_path) = match lex_db_path
        .parent()
        .and_then(|p| fs::canonicalize(p).ok())
        .zip(lex_db_path.file_name())
    {
        Some((real_parent, db_name)) => {
            let real_db = real_parent.join(db_name);
            let real_lock = PathBuf::from(format!("{}.lock", real_db.display()));
            (real_db, real_lock)
        }
        None => (lex_db_path, lex_lock_path),
    };

    // Acquire non-blocking flock(LOCK_EX | LOCK_NB) on existing regular (non-symlink) `{db_path}.lock`
    // FIRST, BEFORE scanning legacy artifacts or reading SQLite, holding it across the entire snapshot!
    // NEVER report `store_lock_uncontested = true` unless a real lock FD is open and `flock` succeeded.
    let mut held_lock_file: Option<File> = None;
    let store_lock_uncontested = match fs::symlink_metadata(&lock_path) {
        Ok(meta) if meta.file_type().is_file() => {
            use std::os::unix::fs::OpenOptionsExt;
            use std::os::unix::io::AsRawFd;
            match OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&lock_path)
            {
                Ok(f) => {
                    if f.metadata().is_ok_and(|m| m.is_file())
                        && unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0
                    {
                        held_lock_file = Some(f);
                        true
                    } else {
                        false
                    }
                }
                Err(_) => false,
            }
        }
        _ => false,
    };

    let scan = scan_legacy_router_artifacts(&resolved_db_path)?;
    let resolved_db_realpath = fs::canonicalize(&resolved_db_path)
        .ok()
        .map(|p| p.to_string_lossy().into_owned());
    let db_exists = resolved_db_path.is_file();

    let mut safety_store_persistent = false;
    let mut safety_store_id: Option<String> = None;
    let mut store_init_op_id: Option<String> = None;
    let mut active_run = false;
    let mut unattributable_legacy_safety = false;
    let mut causal_unattributable_corrupt = false;
    let mut corrupt_causal_set: BTreeSet<String> = BTreeSet::new();
    let mut active_causal_set: BTreeSet<String> = BTreeSet::new();
    let mut unclean_crash_epoch: u64 = 0;
    let mut unclean_coverage_reconciled_epoch: u64 = 0;
    let mut active_stop_fences: Vec<Value> = Vec::new();
    let mut pending_admit_records: Vec<Value> = Vec::new();
    let mut records: Vec<Value> = Vec::new();

    if db_exists {
        let conn = SqliteConn::open_readonly(&resolved_db_path)?;
        safety_store_persistent = true;
        // Hold ONE consistent read-only SQLite snapshot across `meta` and `worker_safety`.
        conn.exec("BEGIN DEFERRED")?;
        let snap_res = (|| -> Result<(), StoreError> {
            let raw_meta_rows = conn.read_meta_rows_raw()?;
            let mut meta_map: HashMap<String, String> = HashMap::new();
            let mut ext_by_key: BTreeMap<String, WorkerExtRecord> = BTreeMap::new();
            let mut fences: Vec<StopFenceRecord> = Vec::new();
            let mut seen_fence_endpoints: HashSet<String> = HashSet::new();
            let mut active_fence_workers: HashSet<String> = HashSet::new();

            for row in raw_meta_rows {
                let is_causal = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with("causal_fence_v1:"))
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, "causal_fence_v1:");
                if is_causal {
                    let valid_key = row
                        .k_text
                        .as_deref()
                        .filter(|k| !k.as_bytes().contains(&0))
                        .and_then(|k| k.strip_prefix("causal_fence_v1:"))
                        .and_then(|u| crate::auth::canonical_endpoint_key(u).ok());
                    match (valid_key, row.v_text.as_deref()) {
                        (Some(canon), Some(v)) => {
                            if !validate_strict_causal_fence_json(v) {
                                corrupt_causal_set.insert(canon.clone());
                                active_causal_set.insert(canon);
                            } else if is_causal_fence_blob_active(v) {
                                active_causal_set.insert(canon);
                            }
                        }
                        (Some(canon), None) => {
                            corrupt_causal_set.insert(canon.clone());
                            active_causal_set.insert(canon);
                        }
                        (None, _) => {
                            causal_unattributable_corrupt = true;
                        }
                    }
                    if let (Some(k), Some(v)) = (row.k_text, row.v_text) {
                        meta_map.insert(k, v);
                    }
                    continue;
                }

                // Fail closed on any non-TEXT or undecodable safety-critical meta row!
                let require_text_kv = |label: &str, r: &RawMetaRow| -> Result<(String, String), StoreError> {
                    if r.k_type != SQLITE_TEXT || r.v_type != SQLITE_TEXT {
                        return Err(StoreError::fatal(format!(
                            "corrupt safety store: non-TEXT {label} meta row"
                        )));
                    }
                    let k = r.k_text.clone().ok_or_else(|| {
                        StoreError::fatal(format!("corrupt safety store: undecodable {label} key"))
                    })?;
                    let v = r.v_text.clone().ok_or_else(|| {
                        StoreError::fatal(format!("corrupt safety store: undecodable {label} value"))
                    })?;
                    if k.as_bytes().contains(&0) || v.as_bytes().contains(&0) {
                        return Err(StoreError::fatal(format!(
                            "corrupt safety store: embedded NUL in {label} meta row"
                        )));
                    }
                    Ok((k, v))
                };

                let is_stop_fence = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with(STOP_FENCE_PREFIX))
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, STOP_FENCE_PREFIX);
                if is_stop_fence {
                    let (k, v) = require_text_kv("stop_fence_v1", &row)?;
                    let (canon_ep, fence) = parse_and_validate_stop_fence_row(&k, &v)?;
                    if !seen_fence_endpoints.insert(canon_ep.clone()) {
                        return Err(StoreError::fatal(format!(
                            "corrupt safety store: duplicate stop_fence_v1 canonical endpoint '{canon_ep}'"
                        )));
                    }
                    if fence.active {
                        if let Some(ref wid) = fence.worker_id {
                            if !active_fence_workers.insert(wid.clone()) {
                                return Err(StoreError::fatal(format!(
                                    "corrupt safety store: multiple active stop fences for worker_id '{wid}'"
                                )));
                            }
                        }
                        fences.push(fence);
                    }
                    meta_map.insert(k, v);
                    continue;
                }

                let is_worker_ext = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with(WORKER_EXT_PREFIX))
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, WORKER_EXT_PREFIX);
                if is_worker_ext {
                    let (k, v) = require_text_kv("worker_ext_v1", &row)?;
                    let (wid, url, ext) = parse_and_validate_worker_ext_row(&k, &v)?;
                    ext_by_key.insert(worker_safety_key(&wid, &url), ext);
                    meta_map.insert(k, v);
                    continue;
                }

                let is_admit_resv = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with(ADMIT_OP_RESERVATION_PREFIX))
                    || row.k_raw.starts_with(ADMIT_OP_RESERVATION_PREFIX.as_bytes())
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, ADMIT_OP_RESERVATION_PREFIX);
                if is_admit_resv {
                    let (k, v) = require_text_kv("admit_op_reservation_v1", &row)?;
                    let _ = parse_and_validate_admit_reservation_row(&k, &v)?;
                    meta_map.insert(k, v);
                    continue;
                }

                let is_admit_rcpt = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with(ADMIT_COMMIT_RECEIPT_PREFIX))
                    || row.k_raw.starts_with(ADMIT_COMMIT_RECEIPT_PREFIX.as_bytes())
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, ADMIT_COMMIT_RECEIPT_PREFIX);
                if is_admit_rcpt {
                    let (k, v) = require_text_kv("admit_commit_receipt_v1", &row)?;
                    let _ = parse_and_validate_admit_receipt_row(&k, &v)?;
                    meta_map.insert(k, v);
                    continue;
                }

                let is_stageb = row
                    .k_text
                    .as_deref()
                    .is_some_and(|s| s.starts_with(STAGEB_RESTORE_PREFIX))
                    || is_ascii_prefix_in_any_encoding(&row.k_raw, STAGEB_RESTORE_PREFIX);
                if is_stageb {
                    let (k, v) = require_text_kv("stageb_restore_v1", &row)?;
                    meta_map.insert(k, v);
                    continue;
                }

                let scalar_critical_keys = [
                    "active_run",
                    "unclean_recovery_epoch",
                    STORE_INSTANCE_ID_META_KEY,
                    STORE_INIT_OP_ID_META_KEY,
                    INVENTORY_EPOCH_META_KEY,
                    UNCLEAN_CRASH_EPOCH_META_KEY,
                    UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY,
                    UNATTRIBUTABLE_LEGACY_META_KEY,
                ];
                let matched_scalar = scalar_critical_keys.iter().copied().find(|&sk| {
                    row.k_text.as_deref() == Some(sk)
                        || is_ascii_prefix_in_any_encoding(&row.k_raw, sk)
                });
                if let Some(sk) = matched_scalar {
                    let (k, v) = require_text_kv(sk, &row)?;
                    if k == sk {
                        match sk {
                            "active_run" | "unclean_recovery_epoch" => {
                                if v != "0" && v != "1" {
                                    return Err(StoreError::fatal(format!(
                                        "corrupt safety store: invalid boolean meta {sk}='{v}'"
                                    )));
                                }
                            }
                            INVENTORY_EPOCH_META_KEY
                            | UNCLEAN_CRASH_EPOCH_META_KEY
                            | UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY => {
                                let _ = parse_strict_epoch_u64(sk, Some(&v))?;
                            }
                            STORE_INSTANCE_ID_META_KEY => {
                                if !is_valid_hex_32(&v) {
                                    return Err(StoreError::fatal(format!(
                                        "corrupt safety store: invalid store_instance_id_v1 '{v}'"
                                    )));
                                }
                            }
                            STORE_INIT_OP_ID_META_KEY => {
                                if !is_valid_op_token(&v) {
                                    return Err(StoreError::fatal(format!(
                                        "corrupt safety store: invalid store_init_op_id_v1 '{v}'"
                                    )));
                                }
                            }
                            UNATTRIBUTABLE_LEGACY_META_KEY => {
                                serde_json::from_str::<SafetyRecord>(&v).map_err(|e| {
                                    StoreError::fatal(format!(
                                        "corrupt safety store: invalid {UNATTRIBUTABLE_LEGACY_META_KEY} JSON: {e}"
                                    ))
                                })?;
                            }
                            _ => {}
                        }
                    }
                    meta_map.insert(k, v);
                    continue;
                }

                // Reject completely undecodable non-TEXT meta rows rather than silently ignoring them.
                if row.k_type != SQLITE_TEXT || row.v_type != SQLITE_TEXT {
                    return Err(StoreError::fatal(
                        "corrupt safety store: undecodable non-TEXT row in meta table",
                    ));
                }
                let k = row.k_text.ok_or_else(|| {
                    StoreError::fatal("corrupt safety store: undecodable key in meta table")
                })?;
                let v = row.v_text.ok_or_else(|| {
                    StoreError::fatal("corrupt safety store: undecodable value in meta table")
                })?;
                meta_map.insert(k, v);
            }

            safety_store_id = meta_map.get(STORE_INSTANCE_ID_META_KEY).cloned();
            store_init_op_id = meta_map.get(STORE_INIT_OP_ID_META_KEY).cloned();
            active_run = meta_map.get("active_run").map(String::as_str) == Some("1");
            unattributable_legacy_safety = meta_map.contains_key(UNATTRIBUTABLE_LEGACY_META_KEY);
            let parsed_epochs = parse_and_validate_safety_epochs(&meta_map)?;
            let _ = DurableAdmissionInventory::from_verified_snapshot(
                &meta_map,
                parsed_epochs.inventory_epoch,
            )?;
            unclean_crash_epoch = parsed_epochs.unclean_crash_epoch;
            unclean_coverage_reconciled_epoch = parsed_epochs.unclean_coverage_reconciled_epoch;

            fences.sort_by(|a, b| a.endpoint.cmp(&b.endpoint));
            for f in fences {
                active_stop_fences.push(serde_json::to_value(&f).unwrap_or(Value::Null));
            }

            // Read and strictly validate EVERY worker_safety row (NEVER unwrap_or_default!).
            let raw_safety_rows = conn.read_all_rows_raw()?;
            let mut safety_rows: HashMap<String, SafetyRecord> = HashMap::new();
            for row in raw_safety_rows {
                if row.k_type != SQLITE_TEXT {
                    return Err(StoreError::fatal(
                        "corrupt safety store: non-TEXT key in worker_safety table",
                    ));
                }
                let k = row.k_text.ok_or_else(|| {
                    StoreError::fatal(
                        "corrupt safety store: undecodable key in worker_safety table",
                    )
                })?;
                if k.as_bytes().contains(&0) {
                    return Err(StoreError::fatal(
                        "corrupt safety store: embedded NUL in worker_safety key",
                    ));
                }
                let (wid, url) = k.rsplit_once('|').ok_or_else(|| {
                    StoreError::fatal(format!(
                        "corrupt safety store: malformed worker_safety key '{k}'"
                    ))
                })?;
                validate_persisted_worker_id(wid).map_err(|msg| {
                    StoreError::fatal(format!(
                        "corrupt safety store: invalid worker_safety worker_id '{wid}': {msg}"
                    ))
                })?;
                crate::auth::canonical_endpoint_key(url).map_err(|e| {
                    StoreError::fatal(format!(
                        "corrupt safety store: invalid worker_safety url '{url}': {e}"
                    ))
                })?;
                let rec = row.rec?;
                safety_rows.insert(k, rec);
            }

            let mut all_keys: BTreeSet<String> = BTreeSet::new();
            for k in safety_rows.keys() {
                all_keys.insert(k.clone());
            }
            for k in ext_by_key.keys() {
                all_keys.insert(k.clone());
            }
            for k in all_keys {
                let Some((wid, url)) = k.rsplit_once('|') else { continue };
                let srec = safety_rows.get(&k).cloned().unwrap_or_default();
                let ext = ext_by_key.get(&k).cloned().unwrap_or_default();
                if let Some(ref op) = ext.pending_admit_op {
                    pending_admit_records.push(serde_json::json!({
                        "worker_id": wid,
                        "url": url,
                        "pending_admit_op": op,
                        "pending_admit_run_id": ext.pending_admit_run_id,
                        "committed_registered": ext.committed_registered,
                        "committed_reg_epoch": ext.committed_reg_epoch,
                        "coverage_rev": ext.coverage_rev,
                    }));
                }
                records.push(serde_json::json!({
                    "worker_id": wid,
                    "url": url,
                    "maint": srec.maint,
                    "zero_capacity_latched": srec.zero_capacity_latched,
                    "uncertain_safety": srec.uncertain_safety,
                    "uncertain_tier_safety": srec.uncertain_tier_safety,
                    "has_seen_authoritative_rdp_allow": srec.has_seen_authoritative_rdp_allow,
                    "last_confirmed_rdp_tiers": srec.last_confirmed_rdp_tiers,
                    "last_confirmed_rdp_selector_contract": ext.last_confirmed_rdp_selector_contract,
                    "v2_handshake_transport_veto_instance": ext.v2_handshake_transport_veto_instance,
                    "cumulative_protected_tiers": ext.cumulative_protected_tiers,
                    "cumulative_need_auth": ext.cumulative_need_auth,
                    "cumulative_had_confirmed_v2": ext.cumulative_had_confirmed_v2,
                    "last_eligible_before_drain": ext.last_eligible_before_drain,
                    "committed_registered": ext.committed_registered,
                    "committed_reg_epoch": ext.committed_reg_epoch,
                    "coverage_rev": ext.coverage_rev,
                    "pending_admit_op": ext.pending_admit_op,
                    "pending_admit_run_id": ext.pending_admit_run_id,
                }));
            }
            Ok(())
        })();
        let _ = conn.exec("ROLLBACK");
        snap_res?;
    }
    drop(held_lock_file);

    let effective_unclean_crash = active_run
        || unattributable_legacy_safety
        || unclean_crash_epoch > unclean_coverage_reconciled_epoch;
    let corrupt_causal_fence_urls: Vec<String> = corrupt_causal_set.into_iter().collect();
    let active_causal_fence_urls: Vec<String> = active_causal_set.into_iter().collect();

    Ok(serde_json::json!({
        "resolved_db_path": resolved_db_path.to_string_lossy(),
        "resolved_db_realpath": resolved_db_realpath,
        "db_exists": db_exists,
        "resolved_legacy_json_path": resolved_legacy_json_path.to_string_lossy(),
        "legacy_json_candidates": scan.legacy_json_candidates,
        "prior_migrated_archives": scan.prior_migrated_archives,
        "dirty_or_reset_sidecars": scan.dirty_or_reset_sidecars,
        "foreign_db_files": scan.foreign_db_files,
        "has_any_legacy_json_or_sidecar": scan.has_any_legacy_json_or_sidecar,
        "store_lock_uncontested": store_lock_uncontested,
        "safety_store_persistent": safety_store_persistent,
        "safety_store_id": safety_store_id,
        "store_init_op_id": store_init_op_id,
        "active_run": active_run,
        "unattributable_legacy_safety": unattributable_legacy_safety,
        "causal_unattributable_corrupt": causal_unattributable_corrupt,
        "corrupt_causal_fence_urls": corrupt_causal_fence_urls,
        "active_causal_fence_urls": active_causal_fence_urls,
        "unclean_crash_epoch": unclean_crash_epoch,
        "unclean_coverage_reconciled_epoch": unclean_coverage_reconciled_epoch,
        "effective_unclean_crash": effective_unclean_crash,
        "active_stop_fences": active_stop_fences,
        "pending_admit_records": pending_admit_records,
        "admission_state_violations": Vec::<AdmissionStateViolation>::new(),
        "records": records,
    }))
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let p = std::env::temp_dir().join(format!(
                "ds_router_store_test_{prefix}_{}_{}",
                std::process::id(),
                ns
            ));
            fs::create_dir_all(&p).unwrap();
            Self { path: p }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }

        fn write(&self, name: &str, content: &str) -> PathBuf {
            let p = self.join(name);
            let mut f = File::create(&p).unwrap();
            f.write_all(content.as_bytes()).unwrap();
            p
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn read_sqlite_meta(db_path: &Path) -> HashMap<String, String> {
        let conn = SqliteConn::open(db_path).unwrap();
        conn.read_meta().unwrap()
    }

    #[test]
    fn canonical_path_resolution_matches_python() {
        let (db1, lock1, leg1) = resolve_canonical_state_paths("/tmp/ds/state.json").unwrap();
        assert_eq!(db1, PathBuf::from("/tmp/ds/router-state.db"));
        assert_eq!(lock1, PathBuf::from("/tmp/ds/router-state.db.lock"));
        assert_eq!(leg1, PathBuf::from("/tmp/ds/state.json"));

        let (db2, lock2, leg2) = resolve_canonical_state_paths("/tmp/ds/custom.db").unwrap();
        assert_eq!(db2, PathBuf::from("/tmp/ds/custom.db"));
        assert_eq!(lock2, PathBuf::from("/tmp/ds/custom.db.lock"));
        assert_eq!(leg2, PathBuf::from("/tmp/ds/state.json"));
    }

    #[test]
    fn flock_mutual_exclusion_and_pragmas_enforced() {
        let td = TempDir::new("flock_pragma");
        let db_p = td.join("router-state.db");
        let db_s = db_p.to_string_lossy().into_owned();

        let s1 = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
        let err = SafetyStoreHandle::open(Some(&db_s), false, false).err().unwrap();
        assert!(err.message.contains("flock"));

        // Verify PRAGMA journal_mode=DELETE & synchronous=EXTRA via direct connection
        let c = SqliteConn::open(&db_p).unwrap();
        assert_eq!(
            c.query_single_text("PRAGMA journal_mode").unwrap().as_deref(),
            Some("delete")
        );
        assert_eq!(c.query_single_i64("PRAGMA synchronous").unwrap(), Some(3));
        drop(c);

        // Unclean drop leaves active_run='1'
        s1.clean_shutdown(false);
        assert_eq!(read_sqlite_meta(&db_p).get("active_run").map(String::as_str), Some("1"));

        // Re-open sees active_run='1' -> unclean_startup & unclean_recovery_epoch
        let s2 = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
        assert!(s2.unclean_startup());
        assert!(s2.unclean_recovery_epoch());
        s2.clean_shutdown(true);
        assert_eq!(read_sqlite_meta(&db_p).get("active_run").map(String::as_str), Some("0"));
    }

    #[test]
    fn clean_shutdown_reports_real_outcome_and_never_swallows_a_failed_commit() {
        // ---- CommitFailed: a second connection holds a read transaction past the 5 s busy timeout ----
        let td = TempDir::new("m3_commit_failed");
        let db_p = td.join("router-state.db");
        let db_s = db_p.to_string_lossy().into_owned();
        let store = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
        assert_eq!(read_sqlite_meta(&db_p).get("active_run").map(String::as_str), Some("1"));
        let holder = SqliteConn::open(&db_p).unwrap();
        holder.exec("BEGIN").unwrap();
        holder.query_single_i64("SELECT count(*) FROM meta").unwrap(); // SHARED lock held until ROLLBACK
        let t0 = std::time::Instant::now();
        let out = store.clean_shutdown(true);
        match &out {
            CleanShutdownOutcome::CommitFailed(m)
            | CleanShutdownOutcome::CommitOutcomeUnknown(m) => {
                assert!(m.contains("COMMIT"), "{m}")
            }
            other => panic!("expected CommitFailed or CommitOutcomeUnknown, got {other:?}"),
        }
        assert!(t0.elapsed() >= Duration::from_secs(1), "COMMIT waited for the busy timeout: {:?}", t0.elapsed());
        // idempotent: the first outcome is returned again, nothing is retried
        assert_eq!(store.clean_shutdown(true), out);
        holder.exec("ROLLBACK").unwrap();
        drop(holder);
        assert_eq!(read_sqlite_meta(&db_p).get("active_run").map(String::as_str), Some("1"), "disk still dirty");
        // the next start recovers as unclean (this is exactly why the process must not exit 0)
        let s2 = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
        assert!(s2.unclean_startup());
        // ---- CleanedZero ----
        assert_eq!(s2.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        assert_eq!(read_sqlite_meta(&db_p).get("active_run").map(String::as_str), Some("0"));
        // ---- KeptActiveByGate: barrier forbids a clean zero ----
        let s3 = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
        assert_eq!(s3.clean_shutdown(false), CleanShutdownOutcome::KeptActiveByGate);
        assert_eq!(read_sqlite_meta(&db_p).get("active_run").map(String::as_str), Some("1"));
        // ---- KeptActiveByGate: unresolved key blocks the zero even when allowed ----
        let s4 = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
        s4.inject_unresolved_key_for_test("w1|http://127.0.0.1:8000");
        assert_eq!(s4.clean_shutdown(true), CleanShutdownOutcome::KeptActiveByGate);
        // ---- ephemeral store: nothing on disk ----
        let e = SafetyStoreHandle::open(None, false, false).unwrap();
        assert_eq!(e.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        let e2 = SafetyStoreHandle::open(None, false, false).unwrap();
        assert_eq!(e2.clean_shutdown(false), CleanShutdownOutcome::KeptActiveByGate);
    }

    #[test]
    fn r10_migration_inherits_epoch_and_rejects_nonempty_db_with_migrated_archive() {
        let td = TempDir::new("r10_epoch_guard");
        let json_p = td.write(
            "state.json",
            r#"{
                "unclean_recovery_epoch": true,
                "record_generations": {"w1|http://127.0.0.1:8000": 2},
                "workers": {
                    "w1|http://127.0.0.1:8000": {
                        "maint": false,
                        "zero_capacity_latched": false,
                        "uncertain_safety": false,
                        "uncertain_tier_safety": false,
                        "has_seen_authoritative_rdp_allow": true,
                        "last_confirmed_rdp_tiers": [1.0, 0.0, 1.0]
                    }
                }
            }"#,
        );
        let json_s = json_p.to_string_lossy().into_owned();
        let db_p = td.join("router-state.db");

        // Migrate cleanly (no .dirty) -> inherits unclean_recovery_epoch = true
        let store = SafetyStoreHandle::open(Some(&json_s), false, false).unwrap();
        assert!(db_p.exists());
        assert!(store.unclean_recovery_epoch());
        assert!(!json_p.exists());
        assert!(td.join("state.json.migrated").exists());
        let rec = store.get("w1", "http://127.0.0.1:8000").unwrap();
        assert!(rec.has_seen_authoritative_rdp_allow);
        assert_eq!(rec.last_confirmed_rdp_tiers, vec![1.0]);
        store.clean_shutdown(true);

        // Clean restart still preserves unclean_recovery_epoch = true
        let store2 = SafetyStoreHandle::open(Some(&json_s), false, false).unwrap();
        assert!(store2.unclean_recovery_epoch());
        store2.clean_shutdown(true);

        // Non-empty unmigrated DB + *.migrated archive must fail-closed (Indep-H3)!
        let bad_db = td.join("unmigrated-nonempty.db");
        {
            let c = SqliteConn::open(&bad_db).unwrap();
            c.exec("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
                .unwrap();
            c.set_meta("active_run", "0").unwrap();
        }
        assert!(fs::metadata(&bad_db).unwrap().len() > 0);
        let err = SafetyStoreHandle::open(Some(bad_db.to_str().unwrap()), false, false)
            .err()
            .unwrap();
        assert!(err.message.contains("*.migrated"));
    }

    #[test]
    fn r10_resume_after_stage1_commit_before_first_rename() {
        let td = TempDir::new("r10_resume_stage1");
        let json_p = td.write(
            "state.json",
            r#"{
                "workers": {
                    "w1|http://127.0.0.1:8000": {
                        "maint": true,
                        "zero_capacity_latched": false,
                        "uncertain_safety": false,
                        "uncertain_tier_safety": false,
                        "has_seen_authoritative_rdp_allow": false,
                        "last_confirmed_rdp_tiers": []
                    }
                }
            }"#,
        );
        let fp = fingerprint_file(&json_p).unwrap();
        let mut manifest = BTreeMap::new();
        manifest.insert("state.json".to_string(), fp);
        let db_p = td.join("router-state.db");
        {
            let mut c = SqliteConn::open(&db_p).unwrap();
            c.exec("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)").unwrap();
            c.exec(
                "CREATE TABLE worker_safety (
                    worker_key TEXT PRIMARY KEY,
                    maint INTEGER NOT NULL,
                    zero_capacity_latched INTEGER NOT NULL,
                    uncertain_safety INTEGER NOT NULL,
                    uncertain_tier_safety INTEGER NOT NULL,
                    has_seen_authoritative_rdp_allow INTEGER NOT NULL,
                    last_confirmed_rdp_tiers TEXT NOT NULL
                )",
            )
            .unwrap();
            c.begin_immediate().unwrap();
            c.upsert_row(
                "w1|http://127.0.0.1:8000",
                &SafetyRecord {
                    maint: true,
                    ..Default::default()
                },
            )
            .unwrap();
            c.set_meta("r10_json_migrated", "1").unwrap();
            c.set_meta("r10_cleanup_pending", "1").unwrap();
            c.set_meta("r10_legacy_base", "state.json").unwrap();
            c.set_meta(
                "r10_migrated_manifest",
                &serde_json::to_string(&manifest).unwrap(),
            )
            .unwrap();
            c.set_meta("active_run", "1").unwrap();
            c.commit().unwrap();
        }

        // Restart resumes Stage 2 cleanup: renames state.json -> state.json.migrated and sets cleanup_pending='0'
        let store = SafetyStoreHandle::open(Some(json_p.to_str().unwrap()), false, false).unwrap();
        assert!(!json_p.exists());
        assert!(td.join("state.json.migrated").exists());
        assert!(store.get("w1", "http://127.0.0.1:8000").unwrap().maint);
        store.clean_shutdown(true);

        let meta = read_sqlite_meta(&db_p);
        assert_eq!(meta.get("r10_cleanup_pending").map(String::as_str), Some("0"));
        assert_eq!(meta.get("active_run").map(String::as_str), Some("0"));
    }

    #[test]
    fn r10_reset_guard_only_migration_and_clean_restart() {
        let td = TempDir::new("r10_guard_only");
        let guard_p = td.write(
            "state.json.reset-guard",
            r#"{
                "guard_gen": 3,
                "workers": {
                    "w1|http://127.0.0.1:8000": {
                        "tx": 1,
                        "guard_gen": 4,
                        "rec": {
                            "maint": true,
                            "zero_capacity_latched": false
                        }
                    }
                }
            }"#,
        );
        let json_p = td.join("state.json"); // does NOT exist
        let db_p = td.join("router-state.db");

        let s1 = SafetyStoreHandle::open(Some(json_p.to_str().unwrap()), false, false).unwrap();
        assert!(!guard_p.exists());
        assert!(!td.join("state.json.migrated").exists());
        assert!(s1.get("w1", "http://127.0.0.1:8000").unwrap().maint);
        s1.clean_shutdown(true);

        // Second clean restart MUST succeed even without state.json.migrated
        let s2 = SafetyStoreHandle::open(Some(json_p.to_str().unwrap()), false, false).unwrap();
        assert!(!s2.unclean_startup());
        assert!(s2.get("w1", "http://127.0.0.1:8000").unwrap().maint);
        s2.clean_shutdown(true);
        assert_eq!(read_sqlite_meta(&db_p).get("active_run").map(String::as_str), Some("0"));
    }

    #[test]
    fn python_sqlite3_bidirectional_interop() {
        let td = TempDir::new("py_interop");
        let db_p = td.join("router-state.db");

        // 1) Python writes router-state.db via SafetyStateStore
        let py_write = r#"
import sys
sys.path.insert(0, "tools/deepseek-router")
from index_and_routing import SafetyStateStore
s = SafetyStateStore(sys.argv[1])
s.put_record("w1", "http://127.0.0.1:8000", {
    "maint": False,
    "zero_capacity_latched": True,
    "uncertain_safety": False,
    "uncertain_tier_safety": False,
    "has_seen_authoritative_rdp_allow": True,
    "last_confirmed_rdp_tiers": [1.0, 2.0],
})
s.mark_clean_shutdown()
"#;
        let out = Command::new("python3")
            .args(["-c", py_write, db_p.to_str().unwrap()])
            .output();
        let Ok(out) = out else {
            return; // skip only if python3 unavailable
        };
        if !out.status.success() {
            // If running from synced remote dir without tools/deepseek-router, fallback to raw sqlite3 schema
            let py_raw = r#"
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1], isolation_level=None)
conn.execute("PRAGMA journal_mode=DELETE")
conn.execute("PRAGMA synchronous=EXTRA")
conn.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
conn.execute("CREATE TABLE worker_safety (worker_key TEXT PRIMARY KEY, maint INTEGER NOT NULL, zero_capacity_latched INTEGER NOT NULL, uncertain_safety INTEGER NOT NULL, uncertain_tier_safety INTEGER NOT NULL, has_seen_authoritative_rdp_allow INTEGER NOT NULL, last_confirmed_rdp_tiers TEXT NOT NULL)")
conn.execute("INSERT INTO meta VALUES ('active_run', '0')")
conn.execute("INSERT INTO worker_safety VALUES ('w1|http://127.0.0.1:8000', 0, 1, 0, 0, 1, '[1.0, 2.0]')")
conn.close()
"#;
            let st = Command::new("python3")
                .args(["-c", py_raw, db_p.to_str().unwrap()])
                .status()
                .unwrap();
            assert!(st.success());
        }

        // 2) Rust opens, inherits, updates, and cleanly shuts down with active_run='0'
        let store = SafetyStoreHandle::open(Some(db_p.to_str().unwrap()), false, false).unwrap();
        assert!(!store.unclean_startup());
        let rec = store.get("w1", "http://127.0.0.1:8000").unwrap();
        assert!(rec.zero_capacity_latched);
        assert!(rec.has_seen_authoritative_rdp_allow);
        assert_eq!(rec.last_confirmed_rdp_tiers, vec![1.0, 2.0]);

        store
            .put_reset_guarded(
                "w1",
                "http://127.0.0.1:8000",
                &rec,
                &SafetyRecord {
                    last_confirmed_rdp_tiers: vec![1.0, 2.0],
                    ..Default::default()
                },
            )
            .unwrap();
        store.clean_shutdown(true);

        // 3) Python re-opens and verifies active_run=='0' and updated record
        let py_read = r#"
import json, sqlite3, sys
conn = sqlite3.connect(sys.argv[1], isolation_level=None)
meta = dict(conn.execute("SELECT k, v FROM meta").fetchall())
assert meta["active_run"] == "0", meta
row = conn.execute("SELECT zero_capacity_latched, last_confirmed_rdp_tiers FROM worker_safety WHERE worker_key='w1|http://127.0.0.1:8000'").fetchone()
assert row[0] == 0 and json.loads(row[1]) == [1.0, 2.0], row
conn.close()
"#;
        let st = Command::new("python3")
            .args(["-c", py_read, db_p.to_str().unwrap()])
            .status()
            .unwrap();
        assert!(st.success());
    }

    #[tokio::test]
    async fn write_gate_cancelled_observation_timeout_and_clean_drain() {
        let td = TempDir::new("write_gate");
        let db_p = td.join("router-state.db");
        let db_s = db_p.to_string_lossy().into_owned();

        // Case 1: Guard observes Stage A tightening, dropped before sending -> allow_clean_zero = false -> active_run='1'
        {
            let store = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
            let gate = SafetyWriteGate::new();
            {
                let mut g = gate.try_enter().unwrap();
                g.mark_observed();
                // simulated task cancel before channel send & mark_committed()
            }
            let allow_clean = gate.close_and_wait_drain(Duration::from_millis(200)).await;
            assert!(!allow_clean);
            assert!(gate.try_enter().is_none());
            store.clean_shutdown(allow_clean);
            assert_eq!(read_sqlite_meta(&db_p).get("active_run").map(String::as_str), Some("1"));
        }

        // Reset clean
        {
            let store = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
            assert!(store.unclean_startup());
            store.clean_shutdown(true);
            assert_eq!(read_sqlite_meta(&db_p).get("active_run").map(String::as_str), Some("0"));
        }

        // Case 2: Drain timeout while producer still active -> allow_clean_zero = false -> active_run='1'
        {
            let store = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
            let gate = SafetyWriteGate::new();
            let mut g = gate.try_enter().unwrap();
            g.mark_observed();
            let allow_clean = gate.close_and_wait_drain(Duration::from_millis(20)).await;
            assert!(!allow_clean);
            g.mark_committed();
            drop(g);
            store.clean_shutdown(allow_clean);
            assert_eq!(read_sqlite_meta(&db_p).get("active_run").map(String::as_str), Some("1"));
        }

        // Reset clean
        {
            let store = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
            store.clean_shutdown(true);
        }

        // Case 3: Committed producer drains cleanly before deadline -> allow_clean_zero = true -> active_run='0'
        {
            let store = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
            let gate = SafetyWriteGate::new_arc();
            let mut g = gate.try_enter_owned().unwrap();
            g.mark_observed();
            store
                .put_record_async(
                    "w1",
                    "http://127.0.0.1:8000",
                    &SafetyRecord {
                        maint: true,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            g.mark_committed();
            let gate2 = Arc::clone(&gate);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(15)).await;
                drop(g);
            });
            let allow_clean = gate2.close_and_wait_drain(Duration::from_millis(500)).await;
            assert!(allow_clean);
            store.clean_shutdown(allow_clean);
            assert_eq!(read_sqlite_meta(&db_p).get("active_run").map(String::as_str), Some("0"));
        }

        // Case 4: Unresolved key blocks clean zero even if allow_clean_zero = true
        {
            let store = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
            store.inject_unresolved_key_for_test("w1|http://127.0.0.1:8000");
            store.clean_shutdown(true);
            assert_eq!(read_sqlite_meta(&db_p).get("active_run").map(String::as_str), Some("1"));
        }
    }

    #[test]
    fn r10_dirty_requires_flag_and_tampered_archive_fails_closed() {
        let td = TempDir::new("r10_dirty_tamper");
        let json_p = td.write(
            "state.json",
            r#"{"workers":{"w1|http://127.0.0.1:8000":{"maint":false}}}"#,
        );
        let dirty_p = td.write("state.json.dirty", "dirty");
        let guard_s = td.write(
            "state.json.reset-guard.worker1",
            r#"{"guard_gen": 1, "workers": {"w2|http://127.0.0.1:8001": {"zero_capacity_latched": true}}}"#,
        );

        // Without allow_r10_migration, .dirty MUST refuse
        let err = SafetyStoreHandle::open(Some(json_p.to_str().unwrap()), false, false)
            .err()
            .unwrap();
        assert!(err.message.contains(".dirty"));

        // With allow_r10_migration=true, migrates both primary, .dirty, and suffixed .reset-guard.*
        let store = SafetyStoreHandle::open(Some(json_p.to_str().unwrap()), true, false).unwrap();
        assert!(store.unclean_startup());
        assert!(store.unclean_recovery_epoch());
        assert!(!dirty_p.exists());
        assert!(!guard_s.exists());
        let r1 = store.get("w1", "http://127.0.0.1:8000").unwrap();
        assert!(r1.uncertain_safety && r1.uncertain_tier_safety);
        let r2 = store.get("w2", "http://127.0.0.1:8001").unwrap();
        assert!(r2.zero_capacity_latched && r2.uncertain_safety && r2.uncertain_tier_safety);
        store.clean_shutdown(true);

        // Tamper with state.json.migrated -> next startup MUST fail-closed!
        fs::write(td.join("state.json.migrated"), b"tampered!").unwrap();
        let err_tamper = SafetyStoreHandle::open(Some(json_p.to_str().unwrap()), false, false)
            .err()
            .unwrap();
        assert!(err_tamper.message.contains("drifted"));
    }

    #[tokio::test]
    async fn audit_r36_write_gate_drain_outcomes_and_commit_classification() {
        // 1) TimedOut outcome stays authoritative even if producer drops immediately afterwards.
        let gate = SafetyWriteGate::new_arc();
        let g = gate.try_enter_owned().unwrap();
        let out = gate
            .close_and_wait_drain_until(Instant::now() + Duration::from_millis(20))
            .await;
        assert_eq!(out, WriteGateDrainOutcome::TimedOut(1));
        drop(g);
        assert_eq!(gate.active_producers(), 0);

        // 2) DrainedDirty when producer had uncommitted observation.
        let gate2 = SafetyWriteGate::new_arc();
        let mut g2 = gate2.try_enter_owned().unwrap();
        g2.mark_observed();
        drop(g2);
        let out2 = gate2
            .close_and_wait_drain_until(Instant::now() + Duration::from_millis(50))
            .await;
        assert_eq!(out2, WriteGateDrainOutcome::DrainedDirty);

        // 3) DrainedClean when producer committed cleanly.
        let gate3 = SafetyWriteGate::new_arc();
        let mut g3 = gate3.try_enter_owned().unwrap();
        g3.mark_observed();
        g3.mark_committed();
        drop(g3);
        let out3 = gate3
            .close_and_wait_drain_until(Instant::now() + Duration::from_millis(50))
            .await;
        assert_eq!(out3, WriteGateDrainOutcome::DrainedClean);

        // 4) Exact classification of pre-commit deadline exhaustion vs post-commit-authority unknown.
        // Use separate TempDirs because `.json` legacy state paths share `<dir>/router-state.db.lock`
        // and `s_a`'s detached SQLite thread may still be unwinding its flock when `s_b` opens.
        let td_a = TempDir::new("r36_commit_class_a");
        let db_a = td_a.join("a.json");
        let s_a = SafetyStoreHandle::open(Some(db_a.to_str().unwrap()), false, false).unwrap();
        let out_a = s_a
            .clean_shutdown_async_with_deadline(true, Instant::now() - Duration::from_millis(1))
            .await;
        assert!(
            matches!(out_a, CleanShutdownOutcome::CommitFailed(_)),
            "pre-commit expired deadline must report CommitFailed, got {out_a:?}"
        );

        let td_b = TempDir::new("r36_commit_class_b");
        let db_b = td_b.join("b.json");
        let s_b = SafetyStoreHandle::open(Some(db_b.to_str().unwrap()), false, false).unwrap();
        s_b.set_shutdown_commit_delay_ms(500);
        let out_b = s_b
            .clean_shutdown_async_with_deadline(true, Instant::now() + Duration::from_millis(80))
            .await;
        assert!(
            matches!(out_b, CleanShutdownOutcome::CommitOutcomeUnknown(_)),
            "post-commit-authority stall must report CommitOutcomeUnknown, got {out_b:?}"
        );

        // 5) Strict streaming validation for `rank_deadlines_v1` (Review W2A-R8 fail-closed
        //    redesign): accepts canonical `[at, dl]` & historical R8 scalar (when allowed), and
        //    rejects duplicate JSON members at any nesting depth, non-canonical aliases (`v2:07`,
        //    `v2:+7`), empty `gens={}`, empty host maps, partly malformed entries, and trailing junk.
        assert!(validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v1":{"h0":[1.0,2.0]},"v2:7":{"h0":[10.0,80.0]}}}"#,
            false,
        ));
        assert!(validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v2:1":{"h0:0":10.0}}}"#,
            true,
        ));
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v2:1":{"h0:0":10.0}}}"#,
            false,
        ));
        // Duplicate keys at top-level, gens, and host maps (including R8 scalar) MUST be rejected:
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[1.0,2.0],"h1":null},"v2:7":{"h0":[1.0,2.0]}}}"#,
            true,
        ));
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v2:1":{"h0":10.0,"h0":20.0}}}"#,
            true,
        ));
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","boot_id":"b2","gens":{"v2:7":{"h0":[1.0,2.0]}}}"#,
            true,
        ));
        // Non-canonical aliases (`v2:07`, `v2:+7`), empty gens, partly malformed, trailing tokens:
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v2:07":{"h0":[1.0,2.0]}}}"#,
            true,
        ));
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v2:+7":{"h0":[1.0,2.0]}}}"#,
            true,
        ));
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{}}"#,
            true,
        ));
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[1.0,2.0],"h1":null}}}"#,
            true,
        ));
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[1.0,2.0]}}} trailing"#,
            true,
        ));
        // Review W2A-R9 M2: JSON objects disguised as serde_json private numbers MUST be rejected
        // for both scalar and pair leaves (even with \u0024 unicode escape)!
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[{"$serde_json::private::Number":"1.0"},2.0]}}}"#,
            true,
        ));
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v2:7":{"h0":{"\u0024serde_json::private::Number":"10.0"}}}}"#,
            true,
        ));
        // Escaped duplicate key ("v2:\u0037" vs "v2:7") and malformed \u+061 MUST be rejected:
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v2:\u0037":{"h0":[1.0,2.0]},"v2:7":{"h0":[1.0,2.0]}}}"#,
            true,
        ));
        assert!(!validate_strict_rank_deadlines_json(
            r#"{"boot_id":"b1","gens":{"v2:7":{"h\u+061":[1.0,2.0]}}}"#,
            true,
        ));

        // 6) Concurrent shutdown callers under a stalled SQLite owner MUST wait for the shared
        //    outcome (or report CommitOutcomeUnknown on their own deadline), NEVER fake KeptActiveByGate
        //    while SQLite is still stalled (Review W2A-R3 M1).
        let td_c = TempDir::new("r36_concurrent_sd");
        let db_c = td_c.join("c.json");
        let s_c = SafetyStoreHandle::open(Some(db_c.to_str().unwrap()), false, false).unwrap();
        s_c.set_shutdown_commit_delay_ms(400);
        let s_c1 = s_c.clone();
        let s_c2 = s_c.clone();
        let h1 = tokio::spawn(async move {
            s_c1.clean_shutdown_async_with_deadline(true, Instant::now() + Duration::from_millis(120))
                .await
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        let out2 = s_c2
            .clean_shutdown_async_with_deadline(true, Instant::now() + Duration::from_millis(40))
            .await;
        assert!(
            matches!(out2, CleanShutdownOutcome::CommitOutcomeUnknown(_)),
            "second concurrent shutdown caller must not report KeptActiveByGate while SQLite stalled, got {out2:?}"
        );
        let out1 = h1.await.unwrap();
        assert!(matches!(out1, CleanShutdownOutcome::CommitOutcomeUnknown(_)));

        // 7) Review W2A-R4 M1: cancelling the initiating async shutdown after SQLite receives the
        //    command MUST NOT strand async or blocking followers (owner publishes directly to hub).
        let td_d = TempDir::new("r36_cancel_init_sd");
        let db_d = td_d.join("d.json");
        let s_d = SafetyStoreHandle::open(Some(db_d.to_str().unwrap()), false, false).unwrap();
        s_d.set_shutdown_commit_delay_ms(80);
        let s_d1 = s_d.clone();
        let h_init = tokio::spawn(async move {
            s_d1.clean_shutdown_async_with_deadline(true, Instant::now() + Duration::from_secs(2))
                .await
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        h_init.abort();
        let _ = h_init.await;
        // Both an async follower AND a blocking follower MUST receive CleanedZero once owner finishes!
        let async_follow = s_d
            .clean_shutdown_async_with_deadline(true, Instant::now() + Duration::from_secs(2))
            .await;
        assert_eq!(async_follow, CleanShutdownOutcome::CleanedZero);
        let s_d_blk = s_d.clone();
        let blk_follow = tokio::task::spawn_blocking(move || s_d_blk.clean_shutdown(true))
            .await
            .unwrap();
        assert_eq!(blk_follow, CleanShutdownOutcome::CleanedZero);

        // 8) Review W2A-R5 H1: initiator deadline expiry after COMMIT starts MUST stay local and
        //    NEVER poison `shutdown_hub`; followers/retries wait until SQLite closes & releases
        //    `flock`, observe the real `CleanedZero`, and a successor immediately acquires `flock`.
        let td_e = TempDir::new("r36_timeout_no_poison");
        let db_e = td_e.join("e.json");
        let s_e = SafetyStoreHandle::open(Some(db_e.to_str().unwrap()), false, false).unwrap();
        s_e.set_shutdown_commit_delay_ms(180);
        let init_timeout = s_e
            .clean_shutdown_async_with_deadline(true, Instant::now() + Duration::from_millis(50))
            .await;
        assert!(
            matches!(init_timeout, CleanShutdownOutcome::CommitOutcomeUnknown(_)),
            "timed-out initiator must see local CommitOutcomeUnknown, got {init_timeout:?}"
        );
        // Retry (async + blocking) waits for owner completion & flock release and sees CleanedZero:
        let retry_async = s_e
            .clean_shutdown_async_with_deadline(true, Instant::now() + Duration::from_secs(2))
            .await;
        assert_eq!(retry_async, CleanShutdownOutcome::CleanedZero);
        let s_e_blk = s_e.clone();
        let retry_blk = tokio::task::spawn_blocking(move || s_e_blk.clean_shutdown(true))
            .await
            .unwrap();
        assert_eq!(retry_blk, CleanShutdownOutcome::CleanedZero);
        // Successor opens cleanly right away (flock released & active_run=0 durable):
        let s_e2 = SafetyStoreHandle::open(Some(db_e.to_str().unwrap()), false, false).unwrap();
        assert!(!s_e2.unclean_startup());
        assert_eq!(s_e2.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);

        // 9) Review W2A-R5 M1: PanicPublishGuard classifies post-COMMIT unwind accurately
        //    (`CleanedZero` / `CommitOutcomeUnknown` / `CommitFailed`) instead of forcing CommitFailed.
        for (state_val, expect_clean, expect_unknown) in [
            (SHUTDOWN_COMMIT_IDLE, false, false),
            (SHUTDOWN_COMMIT_STARTED, false, true),
            (SHUTDOWN_COMMIT_DONE, true, false),
        ] {
            let hub = ShutdownOutcomeHub::new();
            let cs = Arc::new(std::sync::atomic::AtomicU8::new(state_val));
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _guard = PanicPublishGuard {
                    hub: Arc::clone(&hub),
                    commit_state: Arc::clone(&cs),
                    armed: true,
                };
                panic!("simulated unwind");
            }));
            let got = hub.get().unwrap();
            if expect_clean {
                assert_eq!(got, CleanShutdownOutcome::CleanedZero);
            } else if expect_unknown {
                assert!(matches!(got, CleanShutdownOutcome::CommitOutcomeUnknown(_)));
            } else {
                assert!(matches!(got, CleanShutdownOutcome::CommitFailed(_)));
            }
        }

        // 10) End-to-end DB startup tests (Review W2A-R8 fail-closed redesign):
        //     (a) Partly malformed destination colliding with valid incoming legacy row preserves
        //         BOTH rows byte-for-byte on disk and persists fail-closed uncertainty across restart!
        let td_col = TempDir::new("r36_r8_partly_malformed_dest");
        let db_c_leg = td_col.join("c.json");
        let db_c_path = td_col.join("router-state.db");
        {
            let s0 = SafetyStoreHandle::open(Some(db_c_leg.to_str().unwrap()), false, false).unwrap();
            assert_eq!(s0.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        let cc = SqliteConn::open(&db_c_path).unwrap();
        let c_leg_key = "rank_deadlines_v1: |http://198.51.100.10:8000";
        let c_mig_id = legacy_migrated_worker_id(b" |http://198.51.100.10:8000");
        let c_dest_key = format!("rank_deadlines_v1:{c_mig_id}|http://198.51.100.10:8000");
        let c_dest_val = r#"{"boot_id":"b1","gens":{"v2:1":{"h_only_dest":[10.0,100.0]},"v2:2":null}}"#;
        let c_src_val = r#"{"boot_id":"b1","gens":{"v2:1":{"h_src":[12.0,90.0]}}}"#;
        cc.set_meta(&c_dest_key, c_dest_val).unwrap();
        cc.set_meta(c_leg_key, c_src_val).unwrap();
        drop(cc);
        let s_col1 = SafetyStoreHandle::open(Some(db_c_leg.to_str().unwrap()), false, false).unwrap();
        assert!(
            s_col1.unattributable_legacy_safety().is_some(),
            "collision with partly malformed destination must latch fail-closed uncertainty"
        );
        assert_eq!(s_col1.clean_shutdown(true), CleanShutdownOutcome::KeptActiveByGate);
        let cc_v = SqliteConn::open(&db_c_path).unwrap();
        let mc = cc_v.read_meta().unwrap();
        assert_eq!(mc.get(&c_dest_key).map(String::as_str), Some(c_dest_val));
        assert_eq!(mc.get(c_leg_key).map(String::as_str), Some(c_src_val));
        drop(cc_v);
        let s_col2 = SafetyStoreHandle::open(Some(db_c_leg.to_str().unwrap()), false, false).unwrap();
        assert!(s_col2.unattributable_legacy_safety().is_some());
        assert_eq!(s_col2.clean_shutdown(true), CleanShutdownOutcome::KeptActiveByGate);

        //     (b) Duplicate JSON member in a legacy row AND valid-key non-canonical alias (`v2:07`+`v2:7`)
        //         AND valid-key lone `gens={}` all preserve disk rows byte-for-byte and fail closed!
        for (tag, k, v) in [
            (
                "r36_r8_dup_key",
                "rank_deadlines_v1: |http://198.51.100.11:8000",
                r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[1.0,2.0],"h1":null},"v2:7":{"h0":[1.0,2.0]}}}"#,
            ),
            (
                "r36_r8_alias_valid",
                "rank_deadlines_v1:w_alias|http://198.51.100.12:8000",
                r#"{"boot_id":"b1","gens":{"v2:07":{"h0":[20.0,90.0]},"v2:7":{"h0":[15.0,120.0]}}}"#,
            ),
            (
                "r36_r8_empty_gens",
                "rank_deadlines_v1:w_empty|http://198.51.100.13:8000",
                r#"{"boot_id":"b1","gens":{}}"#,
            ),
        ] {
            let td_x = TempDir::new(tag);
            let leg_x = td_x.join("x.json");
            let db_x = td_x.join("router-state.db");
            {
                let s0 = SafetyStoreHandle::open(Some(leg_x.to_str().unwrap()), false, false).unwrap();
                assert_eq!(s0.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
            }
            let cx = SqliteConn::open(&db_x).unwrap();
            cx.set_meta(k, v).unwrap();
            drop(cx);
            let sx = SafetyStoreHandle::open(Some(leg_x.to_str().unwrap()), false, false).unwrap();
            assert!(
                sx.unattributable_legacy_safety().is_some(),
                "{tag}: must latch fail-closed uncertainty"
            );
            assert_eq!(sx.clean_shutdown(true), CleanShutdownOutcome::KeptActiveByGate);
            let cx_v = SqliteConn::open(&db_x).unwrap();
            assert_eq!(cx_v.read_meta().unwrap().get(k).map(String::as_str), Some(v));
        }

        //     (c) Review W2A-R9 H1 + M1:
        //         - Unreadable BLOB destination at migrated key MUST NOT be overwritten and legacy
        //           source MUST remain untouched on disk alongside fail-closed latch.
        //         - Attempting runtime `put_record` / `put_meta_blob` / `delete_meta_blob` on a
        //           startup-rejected exact-key rank_deadlines row MUST preserve original SQLite bytes!
        const SQLITE_BLOB_TYPE: c_int = 4;
        let td_r9 = TempDir::new("r36_r9_blob_dest_and_protected");
        let leg_r9 = td_r9.join("r9.json");
        let db_r9 = td_r9.join("router-state.db");
        {
            let s0 = SafetyStoreHandle::open(Some(leg_r9.to_str().unwrap()), false, false).unwrap();
            assert_eq!(s0.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        let c9 = SqliteConn::open(&db_r9).unwrap();
        let leg_src_key = "rank_deadlines_v1: |http://198.51.100.14:8000";
        let mig14 = legacy_migrated_worker_id(b" |http://198.51.100.14:8000");
        let dest_blob_key = format!("rank_deadlines_v1:{mig14}|http://198.51.100.14:8000");
        let valid_src_v = r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[1.0,2.0]}}}"#;
        let rej_exact_key = "rank_deadlines_v1:w_rej|http://198.51.100.15:8000";
        let rej_exact_val = r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[1.0,2.0],"h0":[3.0,4.0]}}}"#;
        c9.set_meta(leg_src_key, valid_src_v).unwrap();
        c9.set_meta(rej_exact_key, rej_exact_val).unwrap();
        c9.exec(&format!(
            "INSERT INTO meta(k, v) VALUES ('{dest_blob_key}', X'DEADBEEF')"
        ))
        .unwrap();
        drop(c9);
        let s9 = SafetyStoreHandle::open(Some(leg_r9.to_str().unwrap()), false, false).unwrap();
        assert!(s9.unattributable_legacy_safety().is_some());
        assert!(s9.get_meta_blob(rej_exact_key).is_none());
        s9.put_record_with_meta(
            "w_rej",
            "http://198.51.100.15:8000",
            &SafetyRecord::default(),
            Some((
                rej_exact_key.to_string(),
                r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[9.0,9.0]}}}"#.to_string(),
            )),
        )
        .unwrap();
        let _ = s9.put_meta_blob(
            rej_exact_key,
            r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[9.0,9.0]}}}"#,
        );
        let _ = s9.delete_meta_blob_async(rej_exact_key).await;
        assert_eq!(s9.clean_shutdown(true), CleanShutdownOutcome::KeptActiveByGate);
        let c9v = SqliteConn::open(&db_r9).unwrap();
        let rows9 = c9v.read_meta_rows_raw().unwrap();
        assert!(
            rows9
                .iter()
                .any(|r| r.k_text.as_deref() == Some(dest_blob_key.as_str())
                    && r.v_type == SQLITE_BLOB_TYPE
                    && r.v_raw == vec![0xDE, 0xAD, 0xBE, 0xEF]),
            "unreadable BLOB destination must remain byte-for-byte untouched"
        );
        assert!(
            rows9
                .iter()
                .any(|r| r.k_text.as_deref() == Some(leg_src_key)
                    && r.v_text.as_deref() == Some(valid_src_v)),
            "legacy source colliding with BLOB destination must remain untouched"
        );
        assert!(
            rows9
                .iter()
                .any(|r| r.k_text.as_deref() == Some(rej_exact_key)
                    && r.v_text.as_deref() == Some(rej_exact_val)),
            "rejected exact-key row must survive worker registration/overwrite/delete attempts"
        );

        //     (d) Review W2A-R10 M1 + M2: valid-vs-valid colliding destination stays on disk AND is
        //         excluded from BOTH exact-key and prefix runtime caches; `\u+061` legacy row fails
        //         validation, leaves source untouched, creates no destination, and latches uncertainty.
        let td_r10 = TempDir::new("r36_r10_valid_collision_and_hex");
        let leg_r10 = td_r10.join("r10.json");
        let db_r10 = td_r10.join("router-state.db");
        {
            let s0 = SafetyStoreHandle::open(Some(leg_r10.to_str().unwrap()), false, false).unwrap();
            assert_eq!(s0.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        let c10 = SqliteConn::open(&db_r10).unwrap();
        let vcol_src_k = "rank_deadlines_v1: |http://198.51.100.16:8000";
        let mig16 = legacy_migrated_worker_id(b" |http://198.51.100.16:8000");
        let vcol_dst_k = format!("rank_deadlines_v1:{mig16}|http://198.51.100.16:8000");
        let vcol_dst_v = r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[1.0,10.0]}}}"#;
        let vcol_src_v = r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[2.0,20.0]}}}"#;
        let plus_src_k = "rank_deadlines_v1: |http://198.51.100.17:8000";
        let mig17 = legacy_migrated_worker_id(b" |http://198.51.100.17:8000");
        let plus_dst_k = format!("rank_deadlines_v1:{mig17}|http://198.51.100.17:8000");
        let plus_src_v = r#"{"boot_id":"b1","gens":{"v2:7":{"h\u+061":[1.0,10.0]}}}"#;
        c10.set_meta(&vcol_dst_k, vcol_dst_v).unwrap();
        c10.set_meta(vcol_src_k, vcol_src_v).unwrap();
        c10.set_meta(plus_src_k, plus_src_v).unwrap();
        drop(c10);
        let s10 = SafetyStoreHandle::open(Some(leg_r10.to_str().unwrap()), false, false).unwrap();
        assert!(s10.unattributable_legacy_safety().is_some());
        assert!(s10.get_meta_blob(&vcol_dst_k).is_none());
        assert!(s10.meta_blobs_with_prefix("rank_deadlines_v1:").is_empty());
        assert_eq!(s10.clean_shutdown(true), CleanShutdownOutcome::KeptActiveByGate);
        let c10v = SqliteConn::open(&db_r10).unwrap();
        let m10 = c10v.read_meta().unwrap();
        assert_eq!(m10.get(&vcol_dst_k).map(String::as_str), Some(vcol_dst_v));
        assert_eq!(m10.get(vcol_src_k).map(String::as_str), Some(vcol_src_v));
        assert_eq!(m10.get(plus_src_k).map(String::as_str), Some(plus_src_v));
        assert!(!m10.contains_key(&plus_dst_k));

        //     (e) Review W2A-R11 M1: BLOB-typed `meta.k` destination key blocks migration, keeps
        //         both original rows untouched, creates no TEXT destination, and excludes from cache.
        let td_r11 = TempDir::new("r36_r11_blob_key_dest");
        let leg_r11 = td_r11.join("r11.json");
        let db_r11 = td_r11.join("router-state.db");
        {
            let s0 = SafetyStoreHandle::open(Some(leg_r11.to_str().unwrap()), false, false).unwrap();
            assert_eq!(s0.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        let c11 = SqliteConn::open(&db_r11).unwrap();
        let bk_src_k = "rank_deadlines_v1: |http://198.51.100.18:8000";
        let mig18 = legacy_migrated_worker_id(b" |http://198.51.100.18:8000");
        let bk_dst_k = format!("rank_deadlines_v1:{mig18}|http://198.51.100.18:8000");
        let bk_src_v = r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[1.0,10.0]}}}"#;
        c11.set_meta(bk_src_k, bk_src_v).unwrap();
        c11.exec(&format!(
            "INSERT INTO meta(k, v) VALUES (CAST('{bk_dst_k}' AS BLOB), '{bk_src_v}')"
        ))
        .unwrap();
        drop(c11);
        let s11 = SafetyStoreHandle::open(Some(leg_r11.to_str().unwrap()), false, false).unwrap();
        assert!(s11.unattributable_legacy_safety().is_some());
        assert!(s11.get_meta_blob(&bk_dst_k).is_none());
        assert!(s11.meta_blobs_with_prefix("rank_deadlines_v1:").is_empty());
        assert_eq!(s11.clean_shutdown(true), CleanShutdownOutcome::KeptActiveByGate);
        let c11v = SqliteConn::open(&db_r11).unwrap();
        let rows11 = c11v.read_meta_rows_raw().unwrap();
        assert!(rows11.iter().any(|r| r.k_type == SQLITE_BLOB_TYPE && r.k_raw == bk_dst_k.as_bytes()));
        assert!(!rows11.iter().any(|r| r.k_type == SQLITE_TEXT && r.k_text.as_deref() == Some(bk_dst_k.as_str())));
        assert!(rows11.iter().any(|r| r.k_text.as_deref() == Some(bk_src_k)));

        //     (f) Review W2A-final M1: BLOB collision at the LEGACY SOURCE KEY (matching TEXT and
        //         BLOB source keys with different values, vacant destination) MUST preserve both
        //         original source rows untouched, create NO destination row, exclude the derived
        //         destination from runtime caches, and latch fail-closed uncertainty.
        let td_m1 = TempDir::new("w2a_final_m1_blob_legacy_src_collision");
        let leg_m1 = td_m1.join("m1.json");
        let db_m1 = td_m1.join("router-state.db");
        {
            let s0 = SafetyStoreHandle::open(Some(leg_m1.to_str().unwrap()), false, false).unwrap();
            assert_eq!(s0.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        let cm1 = SqliteConn::open(&db_m1).unwrap();
        let src_col_k = "rank_deadlines_v1: |http://198.51.100.19:8000";
        let mig19 = legacy_migrated_worker_id(b" |http://198.51.100.19:8000");
        let dst_col_k = format!("rank_deadlines_v1:{mig19}|http://198.51.100.19:8000");
        let src_text_v = r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[1.0,10.0]}}}"#;
        let src_blob_v = r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[9.0,90.0]}}}"#;
        cm1.set_meta(src_col_k, src_text_v).unwrap();
        cm1.exec(&format!(
            "INSERT INTO meta(k, v) VALUES (CAST('{src_col_k}' AS BLOB), '{src_blob_v}')"
        ))
        .unwrap();
        drop(cm1);
        let sm1 = SafetyStoreHandle::open(Some(leg_m1.to_str().unwrap()), false, false).unwrap();
        assert!(sm1.unattributable_legacy_safety().is_some());
        assert!(sm1.get_meta_blob(&dst_col_k).is_none());
        assert!(sm1.get_meta_blob(src_col_k).is_none());
        assert!(sm1.meta_blobs_with_prefix("rank_deadlines_v1:").is_empty());
        // Attempting runtime writes to the protected derived destination must also be blocked.
        let _ = sm1.put_meta_blob(&dst_col_k, src_text_v);
        assert_eq!(sm1.clean_shutdown(true), CleanShutdownOutcome::KeptActiveByGate);
        let cm1v = SqliteConn::open(&db_m1).unwrap();
        let rows_m1 = cm1v.read_meta_rows_raw().unwrap();
        assert!(
            rows_m1.iter().any(|r| r.k_type == SQLITE_TEXT
                && r.k_text.as_deref() == Some(src_col_k)
                && r.v_text.as_deref() == Some(src_text_v)),
            "TEXT legacy source row must remain intact on BLOB source-key collision"
        );
        assert!(
            rows_m1.iter().any(|r| r.k_type == SQLITE_BLOB_TYPE
                && r.k_raw == src_col_k.as_bytes()
                && r.v_text.as_deref() == Some(src_blob_v)),
            "BLOB legacy source row must remain intact on BLOB source-key collision"
        );
        assert!(
            !rows_m1.iter().any(|r| r.k_text.as_deref() == Some(dst_col_k.as_str())),
            "derived destination key must NOT be inserted when legacy source key collides with BLOB"
        );

        //     (g) Review W2A-final M2: Canonical TEXT `credit_debt_v1` key with a BLOB value
        //         (containing recoverable pending debt JSON bytes) alongside a valid v2 rank row
        //         for the same endpoint MUST preserve the BLOB debt row byte-for-byte (never
        //         overwritten by startup v2 backfill) and keep the fail-closed uncertainty latch.
        let td_m2 = TempDir::new("w2a_final_m2_blob_credit_debt_preserved");
        let leg_m2 = td_m2.join("m2.json");
        let db_m2 = td_m2.join("router-state.db");
        {
            let s0 = SafetyStoreHandle::open(Some(leg_m2.to_str().unwrap()), false, false).unwrap();
            assert_eq!(s0.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        let cm2 = SqliteConn::open(&db_m2).unwrap();
        let rank_v2_k = "rank_deadlines_v1:w20|http://198.51.100.20:8000";
        let rank_v2_v = r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[1.0,2.0]}}}"#;
        let debt_k = "credit_debt_v1:http://198.51.100.20:8000";
        let debt_blob_bytes = br#"{"boot_id":"b1","fenced":true,"ever_seen_v2":true,"pending":[[0.42,7,100.0]]}"#;
        cm2.set_meta(rank_v2_k, rank_v2_v).unwrap();
        let debt_hex: String = debt_blob_bytes.iter().map(|b| format!("{b:02X}")).collect();
        cm2.exec(&format!(
            "INSERT INTO meta(k, v) VALUES ('{debt_k}', X'{debt_hex}')"
        ))
        .unwrap();
        drop(cm2);
        let sm2 = SafetyStoreHandle::open(Some(leg_m2.to_str().unwrap()), false, false).unwrap();
        let unattr_m2 = sm2
            .unattributable_legacy_safety()
            .expect("rejected BLOB credit-debt row must latch unattributable uncertainty");
        assert!(unattr_m2.uncertain_safety && unattr_m2.uncertain_tier_safety);
        assert!(sm2.unclean_recovery_epoch());
        assert!(sm2.is_meta_key_protected(debt_k));
        assert!(sm2.get_meta_blob(debt_k).is_none());
        // Protected credit-debt keys MUST return Err (distinct from Ok(false) already-covered)
        // so callers never falsely acknowledge unwritten revisions as durable (Review ItemA-R2 H1).
        let write_res = sm2.put_meta_blob_monotone(
            debt_k,
            1,
            r#"{"boot_id":"b1","fenced":false,"ever_seen_v2":true,"pending":[]}"#,
        );
        assert!(
            write_res.is_err(),
            "protected credit-debt key write must return Err, not Ok(false): {write_res:?}"
        );
        assert_eq!(sm2.clean_shutdown(true), CleanShutdownOutcome::KeptActiveByGate);
        let cm2v = SqliteConn::open(&db_m2).unwrap();
        let rows_m2 = cm2v.read_meta_rows_raw().unwrap();
        assert!(
            rows_m2.iter().any(|r| r.k_type == SQLITE_TEXT
                && r.k_text.as_deref() == Some(debt_k)
                && r.v_type == SQLITE_BLOB_TYPE
                && r.v_raw == debt_blob_bytes),
            "BLOB credit-debt row must be preserved byte-for-byte and never overwritten by startup v2 backfill"
        );
    }

    #[test]
    fn audit_itema_r3_partly_malformed_credit_debt_alias_preserved_across_restarts() {
        // Valid 3-column and 4-column credit-debt ledgers pass strict validation.
        assert!(validate_strict_credit_debt_json(
            r#"{"boot_id":"b1","fenced":true,"ever_seen_v2":true,"pure_legacy":false,"pending":[[0.5,7,100.0],[0.25,null,101.5,true]]}"#
        ));
        assert!(validate_strict_credit_debt_json(
            r#"{"boot_id":null,"pending":[]}"#
        ));
        // Non-array pending, partly invalid pending row, unknown key, or duplicate key MUST fail closed.
        assert!(!validate_strict_credit_debt_json(
            r#"{"boot_id":"b1","pending":{"bad":1}}"#
        ));
        assert!(!validate_strict_credit_debt_json(
            r#"{"boot_id":"b1","pending":[[0.5,7,100.0],["corrupt",0,-1]]}"#
        ));
        assert!(!validate_strict_credit_debt_json(
            r#"{"boot_id":"b1","pending":[[0.5,7,100.0]],"unknown_future_field":1}"#
        ));
        assert!(!validate_strict_credit_debt_json(
            r#"{"boot_id":"b1","fenced":true,"fenced":false}"#
        ));

        let td = TempDir::new("audit_itema_r3_malformed_debt_alias");
        let leg = td.join("r3.json");
        let db = td.join("router-state.db");
        {
            let s0 = SafetyStoreHandle::open(Some(leg.to_str().unwrap()), false, false).unwrap();
            assert_eq!(s0.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        let alias_k = "credit_debt_v1:http://198.51.100.21:8000/";
        let canon_k = "credit_debt_v1:http://198.51.100.21:8000";
        let alias_v = r#"{"boot_id":"b1","fenced":true,"pending":[[0.42,7,100.0],["future_v9",1,2]]}"#;
        {
            let c = SqliteConn::open(&db).unwrap();
            c.set_meta(alias_k, alias_v).unwrap();
        }
        // Across TWO consecutive open/shutdown cycles, the partly malformed alias MUST remain
        // preserved byte-for-byte, both alias & canonical keys MUST be protected, and normal
        // bounded shutdown with `allow_clean_zero=false` MUST release flock cleanly for immediate reopen.
        for _ in 0..2 {
            let s = SafetyStoreHandle::open(Some(leg.to_str().unwrap()), false, false).unwrap();
            assert!(s.is_meta_key_protected(alias_k));
            assert!(s.is_meta_key_protected(canon_k));
            assert!(s.get_meta_blob(alias_k).is_none());
            assert!(s.get_meta_blob(canon_k).is_none());
            assert!(s.unclean_recovery_epoch());
            assert!(s.put_meta_blob_monotone(canon_k, 1, r#"{"pending":[]}"#).is_err());
            assert_eq!(s.clean_shutdown(false), CleanShutdownOutcome::KeptActiveByGate);
            let c = SqliteConn::open(&db).unwrap();
            let rows = c.read_meta_rows_raw().unwrap();
            assert!(rows.iter().any(|r| r.k_text.as_deref() == Some(alias_k) && r.v_text.as_deref() == Some(alias_v)));
            assert!(!rows.iter().any(|r| r.k_text.as_deref() == Some(canon_k)));
        }

        // Review ItemA-R4 H1: Noncanonical TEXT alias key with BLOB value AND decodable BLOB alias
        // key MUST BOTH protect the derived canonical endpoint key so startup v2 backfill cannot
        // synthesize an empty canonical ledger and clear the endpoint fence.
        const SQLITE_BLOB_TYPE: c_int = 4;
        let td2 = TempDir::new("audit_itema_r4_blob_alias_protects_canonical");
        let leg2 = td2.join("r4.json");
        let db2 = td2.join("router-state.db");
        {
            let s0 = SafetyStoreHandle::open(Some(leg2.to_str().unwrap()), false, false).unwrap();
            assert_eq!(s0.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        let text_alias_k = "credit_debt_v1:http://198.51.100.22:8000/";
        let canon22_k = "credit_debt_v1:http://198.51.100.22:8000";
        let blob_alias_k_bytes = b"credit_debt_v1:http://198.51.100.23:8000/";
        let canon23_k = "credit_debt_v1:http://198.51.100.23:8000";
        let raw_debt_bytes = br#"{"boot_id":"b1","fenced":true,"pending":[[0.5,7,100.0]]}"#;
        let debt_hex: String = raw_debt_bytes.iter().map(|b| format!("{b:02X}")).collect();
        let key23_hex: String = blob_alias_k_bytes.iter().map(|b| format!("{b:02X}")).collect();
        let rank22_k = "rank_deadlines_v1:w22|http://198.51.100.22:8000";
        let rank23_k = "rank_deadlines_v1:w23|http://198.51.100.23:8000";
        let rank_v2_json = r#"{"boot_id":"b1","gens":{"v2:7":{"h0":[1.0,2.0]}}}"#;
        {
            let c = SqliteConn::open(&db2).unwrap();
            c.set_meta(rank22_k, rank_v2_json).unwrap();
            c.set_meta(rank23_k, rank_v2_json).unwrap();
            c.exec(&format!("INSERT INTO meta(k, v) VALUES ('{text_alias_k}', X'{debt_hex}')")).unwrap();
            c.exec(&format!("INSERT INTO meta(k, v) VALUES (X'{key23_hex}', X'{debt_hex}')")).unwrap();
        }
        for _ in 0..2 {
            let s = SafetyStoreHandle::open(Some(leg2.to_str().unwrap()), false, false).unwrap();
            assert!(s.is_meta_key_protected(text_alias_k));
            assert!(s.is_meta_key_protected(canon22_k));
            assert!(s.is_meta_key_protected(canon23_k));
            assert!(s.put_meta_blob_monotone(canon22_k, 1, r#"{"pending":[]}"#).is_err());
            assert!(s.put_meta_blob_monotone(canon23_k, 1, r#"{"pending":[]}"#).is_err());
            assert!(s.unclean_recovery_epoch());
            assert_eq!(s.clean_shutdown(false), CleanShutdownOutcome::KeptActiveByGate);
            let c = SqliteConn::open(&db2).unwrap();
            let rows = c.read_meta_rows_raw().unwrap();
            assert!(rows.iter().any(|r| r.k_type == SQLITE_TEXT && r.k_text.as_deref() == Some(text_alias_k) && r.v_type == SQLITE_BLOB_TYPE && r.v_raw == raw_debt_bytes));
            assert!(rows.iter().any(|r| r.k_type == SQLITE_BLOB_TYPE && r.k_raw == blob_alias_k_bytes && r.v_type == SQLITE_BLOB_TYPE && r.v_raw == raw_debt_bytes));
            assert!(!rows.iter().any(|r| r.k_text.as_deref() == Some(canon22_k)));
            assert!(!rows.iter().any(|r| r.k_text.as_deref() == Some(canon23_k)));
        }
    }

    #[test]
    fn audit_w2_r8_causal_fence_startup_reload_and_atomic_dual_key_batch() {
        let dir = TempDir::new("w2_r8_causal_reload_batch");
        let leg = dir.join("state.json");
        let causal_k = "causal_fence_v1:http://198.51.100.88:8000";
        let causal_v = r#"{"boot_id":"b8","aborts":[["old-run-88",7,123.5]],"overflow_ts":null}"#;
        let debt_k = "credit_debt_v1:http://198.51.100.88:8000";
        let debt_v = r#"{"boot_id":"b8","fenced":false,"ever_seen_v2":true,"pure_legacy":false,"pending":[]}"#;
        let db = {
            let s1 = SafetyStoreHandle::open(Some(leg.to_str().unwrap()), false, false).unwrap();
            let dbp = s1.db_path().unwrap().to_path_buf();
            let committed = s1
                .put_meta_blobs_monotone_batch(vec![
                    (debt_k.to_string(), 1, debt_v.to_string()),
                    (causal_k.to_string(), 1, causal_v.to_string()),
                ])
                .unwrap();
            assert_eq!(committed.len(), 2);
            assert_eq!(s1.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
            dbp
        };
        // Clean reopen MUST populate `meta_blobs_cache` with `causal_fence_v1:` (R8 High #1)!
        {
            let s2 = SafetyStoreHandle::open(Some(leg.to_str().unwrap()), false, false).unwrap();
            assert!(!s2.unclean_startup());
            let loaded = s2.meta_blobs_with_prefix("causal_fence_v1:");
            assert_eq!(loaded, vec![(causal_k.to_string(), causal_v.to_string())]);
            assert_eq!(s2.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        // Atomic batch rollback test (R8 Medium #1): inject a corrupted protected key as item #2;
        // batch write MUST fail WITHOUT persisting item #1 on disk or in cache!
        let prot_k = "credit_debt_v1:http://198.51.100.89:8000";
        let fresh_causal_k = "causal_fence_v1:http://198.51.100.89:8000";
        {
            let c = SqliteConn::open(&db).unwrap();
            c.exec(&format!("INSERT INTO meta(k, v) VALUES ('{prot_k}', X'DEADBEEF')")).unwrap();
        }
        {
            let s3 = SafetyStoreHandle::open(Some(leg.to_str().unwrap()), false, false).unwrap();
            assert!(s3.is_meta_key_protected(prot_k));
            let err = s3.put_meta_blobs_monotone_batch(vec![
                (fresh_causal_k.to_string(), 1, causal_v.to_string()),
                (prot_k.to_string(), 1, debt_v.to_string()),
            ]);
            assert!(err.is_err(), "batch with protected second key MUST fail atomically");
            assert!(
                s3.get_meta_blob(fresh_causal_k).is_none(),
                "failed atomic batch MUST NOT commit first key to cache"
            );
            assert_eq!(s3.clean_shutdown(false), CleanShutdownOutcome::KeptActiveByGate);
            let c = SqliteConn::open(&db).unwrap();
            let rows = c.read_meta_rows_raw().unwrap();
            assert!(
                !rows.iter().any(|r| r.k_text.as_deref() == Some(fresh_causal_k)),
                "failed atomic batch MUST NOT persist first key on disk"
            );
        }
        // Strict `causal_fence_v1` JSON validation (Review Surface B R9 High #1):
        // reject `{}`, missing keys, `aborts: null`, extra keys, and duplicate keys!
        assert!(validate_strict_causal_fence_json(causal_v));
        assert!(validate_strict_causal_fence_json(r#"{"boot_id":null,"aborts":[],"overflow_ts":null}"#));
        assert!(!validate_strict_causal_fence_json("{}"));
        assert!(!validate_strict_causal_fence_json(r#"{"boot_id":"b","aborts":null,"overflow_ts":null}"#));
        assert!(!validate_strict_causal_fence_json(r#"{"boot_id":"b","overflow_ts":null}"#));
        assert!(!validate_strict_causal_fence_json(r#"{"boot_id":"b","aborts":[]}"#));
        assert!(!validate_strict_causal_fence_json(r#"{"boot_id":"b","aborts":[],"overflow_ts":null,"extra":1}"#));
        assert!(!validate_strict_causal_fence_json(r#"{"boot_id":"b","aborts":[["r",1,1.0]],"aborts":[],"overflow_ts":null}"#));

        // Review Surface B R10 High #1/#2 redesign:
        //  (a) Attributable TEXT `causal_fence_v1:<url>` with BLOB value AND noncanonical TEXT alias
        //      key MUST protect ONLY that URL without latching `unattributable_legacy_safety`,
        //      `unclean_recovery_epoch`, or `causal_unattributable_corrupt` (Wave 1 Stage B and
        //      clean `active_run=0` shutdown remain 100% isolated!).
        //  (b) Unattributable BLOB key (`CAST('causal_fence_v1:...' AS BLOB)`) MUST set
        //      `causal_unattributable_corrupt() == true` and protect decoded candidates, while STILL
        //      keeping `unattributable_legacy_safety == None` and `!unclean_recovery_epoch()`!
        let dir_r10 = TempDir::new("w2_r10_causal_blob_isolation");
        let leg_r10 = dir_r10.join("state.json");
        let db_r10 = {
            let s0 = SafetyStoreHandle::open(Some(leg_r10.to_str().unwrap()), false, false).unwrap();
            let p = s0.db_path().unwrap().to_path_buf();
            assert_eq!(s0.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
            p
        };
        let blob_val_k = "causal_fence_v1:http://198.51.100.90:8000";
        let alias_k = "causal_fence_v1:http://198.51.100.91:8000/";
        let alias_canon_k = "causal_fence_v1:http://198.51.100.91:8000";
        {
            let c = SqliteConn::open(&db_r10).unwrap();
            c.exec(&format!("INSERT INTO meta(k, v) VALUES ('{blob_val_k}', X'DEADBEEF')")).unwrap();
            c.set_meta(alias_k, causal_v).unwrap();
        }
        {
            let s = SafetyStoreHandle::open(Some(leg_r10.to_str().unwrap()), false, false).unwrap();
            assert!(!s.unclean_startup());
            assert!(!s.unclean_recovery_epoch());
            assert!(s.unattributable_legacy_safety().is_none());
            assert!(!s.causal_unattributable_corrupt());
            assert!(s.is_meta_key_protected(blob_val_k));
            assert!(s.is_meta_key_protected(alias_k));
            assert!(s.is_meta_key_protected(alias_canon_k));
            assert!(s.get_meta_blob(blob_val_k).is_none());
            assert!(s.get_meta_blob(alias_k).is_none());
            assert!(s.get_meta_blob(alias_canon_k).is_none());
            assert_eq!(s.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        // Now inject a truly unattributable BLOB-typed `causal_fence_v1:` key!
        let blob_key_raw = b"causal_fence_v1:http://198.51.100.92:8000";
        let blob_key_hex: String = blob_key_raw.iter().map(|b| format!("{b:02X}")).collect();
        {
            let c = SqliteConn::open(&db_r10).unwrap();
            c.exec(&format!("INSERT INTO meta(k, v) VALUES (X'{blob_key_hex}', '{causal_v}')")).unwrap();
        }
        {
            let s = SafetyStoreHandle::open(Some(leg_r10.to_str().unwrap()), false, false).unwrap();
            assert!(!s.unclean_startup());
            assert!(!s.unclean_recovery_epoch());
            assert!(s.unattributable_legacy_safety().is_none());
            assert!(s.causal_unattributable_corrupt());
            assert!(s.is_meta_key_protected("causal_fence_v1:http://198.51.100.92:8000"));
            assert_eq!(s.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }

        // Review Surface B Redesign-R1 M3: oversized corrupt `causal_fence_v1` row (2 MiB) MUST be
        // rejected in linear/O(1) time without stalling startup!
        let huge_bad = format!(r#"{{"boot_id":"{}","aborts":[],"overflow_ts":null}}"#, "x".repeat(2 * 1024 * 1024));
        let t0 = std::time::Instant::now();
        assert!(!validate_strict_causal_fence_json(&huge_bad));
        assert!(t0.elapsed() < Duration::from_millis(50), "oversized causal row validation stalled: {:?}", t0.elapsed());

        // Review Surface B Redesign-R1 H1: `PutResetGuarded` with `must_write == true` at an
        // equal-or-older revision MUST abort the ENTIRE transaction (neither `worker_safety` nor
        // `meta` modified!) so an equal-revision background flush can NEVER trick reset-latches
        // into reporting 200 without durably clearing the fence on disk!
        let dir_sup = TempDir::new("w2_redesign_r1_h1_reset_superseded");
        let leg_sup = dir_sup.join("state.json");
        let s_sup = SafetyStoreHandle::open(Some(leg_sup.to_str().unwrap()), false, false).unwrap();
        let prev_rec = SafetyRecord { maint: true, ..SafetyRecord::default() };
        let clr_rec = SafetyRecord::default();
        s_sup.put_record("w0", "http://198.51.100.93:8000", &prev_rec).unwrap();
        let ck_sup = "causal_fence_v1:http://198.51.100.93:8000";
        s_sup
            .put_meta_blobs_monotone_batch(vec![(ck_sup.to_string(), 2, causal_v.to_string())])
            .unwrap();
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let err_sup = rt.block_on(s_sup.put_reset_guarded_async(
            "w0",
            "http://198.51.100.93:8000",
            &prev_rec,
            &clr_rec,
            vec![(ck_sup.to_string(), 2, r#"{"boot_id":null,"aborts":[],"overflow_ts":null}"#.to_string(), true)],
        ));
        assert!(
            err_sup.as_ref().is_err_and(|e| e.message.contains("reset fence superseded")),
            "equal-rev must_write PutResetGuarded MUST abort atomically: {err_sup:?}"
        );
        assert_eq!(s_sup.get("w0", "http://198.51.100.93:8000").unwrap().maint, true, "aborted reset MUST keep maint=true");
        assert_eq!(s_sup.get_meta_blob(ck_sup).as_deref(), Some(causal_v), "aborted reset MUST keep old causal_fence_v1");
        assert_eq!(s_sup.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);

        // Review Indep2 High #1: single-tx atomic `PutResetGuarded` MUST NEVER leave an unconfirmed
        // reset window where `causal_fence_v1` is cleared while latches are still unconfirmed:
        //   (a) If `PutResetGuarded` aborts (`reset fence superseded` or `SQLITE_BUSY`), `worker_safety`,
        //       any pre-existing `stageb_restore_v1:*` alias marker, AND `causal_fence_v1` ALL survive
        //       100% intact across crash reopen;
        //   (b) Once `PutResetGuarded` commits, `worker_safety` (self + alias), stale marker deletion,
        //       AND cleared `causal_fence_v1` ALL commit together atomically in ONE SQLite tx with zero
        //       dangling `stageb_restore_v1:*` markers!
        let dir_m1 = TempDir::new("w2_indep2_h1_single_tx_atomic_reset");
        let leg_m1 = dir_m1.join("state.json");
        let url_m1 = "http://198.51.100.94:8000";
        let alias_key_m1 = worker_safety_key("w_alias", url_m1);
        let ck_m1 = format!("causal_fence_v1:{url_m1}");
        let causal_abort_m1 = r#"{"boot_id":null,"aborts":[["r-m1",99,10.0]],"overflow_ts":null}"#;
        let self_prev_m1 = SafetyRecord {
            uncertain_tier_safety: true,
            has_seen_authoritative_rdp_allow: true,
            ..SafetyRecord::default()
        };
        let alias_prev_m1 = SafetyRecord {
            maint: true,
            zero_capacity_latched: true,
            ..SafetyRecord::default()
        };
        {
            let s_m1 = SafetyStoreHandle::open(Some(leg_m1.to_str().unwrap()), false, false).unwrap();
            s_m1.put_record("w0", url_m1, &self_prev_m1).unwrap();
            s_m1.put_record("w_alias", url_m1, &SafetyRecord::default()).unwrap();
            let pre_blob = serde_json::to_string(&vec![(alias_key_m1.clone(), alias_prev_m1.clone())]).unwrap();
            s_m1.put_meta_blob(&format!("stageb_restore_v1:{alias_key_m1}"), &pre_blob).unwrap();
            rt.block_on(s_m1.put_meta_blobs_monotone_batch_async(vec![(
                ck_m1.clone(),
                2,
                causal_abort_m1.to_string(),
            )]))
            .unwrap();

            // 1. Superseded reset (planned rev 2 <= committed rev 2) MUST abort atomically BEFORE
            //    touching SQLite: self, alias restore marker, AND causal_fence_v1 ALL remain intact!
            let err_m1 = rt.block_on(s_m1.put_reset_guarded_async(
                "w0",
                url_m1,
                &self_prev_m1,
                &SafetyRecord::default(),
                vec![(
                    ck_m1.clone(),
                    2,
                    r#"{"boot_id":null,"aborts":[],"overflow_ts":null}"#.to_string(),
                    true,
                )],
            ));
            assert!(err_m1.is_err());
            assert_eq!(s_m1.get_meta_blob(&ck_m1).as_deref(), Some(causal_abort_m1));
            assert!(s_m1.get_meta_blob(&format!("stageb_restore_v1:{alias_key_m1}")).is_some());
            // Drop WITHOUT clean_shutdown (simulating crash after failed reset) -> reopen MUST preserve
            // self latches, alias preimage replayed onto `w_alias`, AND `causal_fence_v1`!
        }
        {
            let s_reopen_aborted = SafetyStoreHandle::open(Some(leg_m1.to_str().unwrap()), false, false).unwrap();
            assert!(s_reopen_aborted.unclean_startup());
            let got_self = s_reopen_aborted.get("w0", url_m1).unwrap();
            assert!(got_self.uncertain_tier_safety && got_self.has_seen_authoritative_rdp_allow);
            let got_alias = s_reopen_aborted.get("w_alias", url_m1).unwrap();
            assert!(
                got_alias.maint && got_alias.zero_capacity_latched,
                "aborted reset MUST preserve alias preimage across crash reopen: {got_alias:?}"
            );
            assert_eq!(
                s_reopen_aborted.get_meta_blob(&ck_m1).as_deref(),
                Some(causal_abort_m1),
                "aborted reset MUST preserve persisted causal aborts across crash reopen"
            );

            // 2. Now commit single-tx `PutResetGuarded` at rev 3: self, alias, stale markers, AND
            //    `causal_fence_v1` ALL commit together atomically with ZERO dangling restore marker!
            rt.block_on(s_reopen_aborted.put_reset_guarded_async(
                "w0",
                url_m1,
                &got_self,
                &SafetyRecord::default(),
                vec![(
                    ck_m1.clone(),
                    3,
                    r#"{"boot_id":null,"aborts":[],"overflow_ts":null}"#.to_string(),
                    true,
                )],
            ))
            .unwrap();
            assert!(
                s_reopen_aborted.meta_blobs_with_prefix("stageb_restore_v1:").is_empty(),
                "single-tx committed reset MUST NOT leave any dangling stageb_restore_v1 marker"
            );
            assert_eq!(s_reopen_aborted.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        {
            let s_final = SafetyStoreHandle::open(Some(leg_m1.to_str().unwrap()), false, false).unwrap();
            assert!(!s_final.unclean_startup());
            let got_self = s_final.get("w0", url_m1).unwrap();
            assert!(!got_self.has_restrictive() && !got_self.has_seen_authoritative_rdp_allow);
            let got_alias = s_final.get("w_alias", url_m1).unwrap();
            assert!(!got_alias.has_restrictive() && !got_alias.has_seen_authoritative_rdp_allow);
            assert_eq!(
                s_final.get_meta_blob(&ck_m1).as_deref(),
                Some(r#"{"boot_id":null,"aborts":[],"overflow_ts":null}"#)
            );
            assert!(s_final.meta_blobs_with_prefix("stageb_restore_v1:").is_empty());
            assert_eq!(s_final.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
    }

    #[test]
    fn reconnect_after_discard_fails_closed_on_deleted_swapped_or_mismatched_store_id() {
        let td = TempDir::new("reconnect_identity_guard");
        let db_p = td.join("router-state.db");
        let db_s = db_p.to_string_lossy().into_owned();
        let other_dir = TempDir::new("reconnect_identity_other");
        let other_db = other_dir.join("router-state.db");
        let other_s = other_db.to_string_lossy().into_owned();

        // Prepare a second distinct database with a different store_instance_id_v1.
        let other_id = {
            let s_other = SafetyStoreHandle::open(Some(&other_s), false, false).unwrap();
            let id = s_other.store_instance_id().unwrap().to_string();
            assert_eq!(s_other.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
            id
        };

        let s1 = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
        let orig_id = s1.store_instance_id().unwrap().to_string();
        assert_ne!(orig_id, other_id);

        // 1) Intact DB after discard_conn reconnects cleanly and succeeds.
        s1.force_discard_conn_for_test();
        s1.put_record("w0", "http://127.0.0.1:8001", &SafetyRecord::default())
            .unwrap();

        // 2) Deleted DB after discard_conn fails closed and NEVER recreates the DB file.
        s1.force_discard_conn_for_test();
        fs::remove_file(&db_p).unwrap();
        let del_err = s1
            .put_record("w0", "http://127.0.0.1:8002", &SafetyRecord::default())
            .unwrap_err();
        assert!(
            del_err.message.contains("missing or unreadable")
                || del_err.message.contains("failed to inspect safety store database"),
            "unexpected error: {del_err}"
        );
        assert!(
            !db_p.exists(),
            "reconnect MUST NOT recreate a deleted safety store DB"
        );
        assert!(s1.is_dirty());

        // 3) Swapped DB file with a different store_instance_id_v1 fails closed without writing.
        fs::rename(&other_db, &db_p).unwrap();
        let swap_err = s1
            .exec_atomic_ops(vec![AtomicStoreOp::SetInventoryEpoch {
                expected_prev: 0,
                next: 77,
            }])
            .unwrap_err();
        assert!(
            swap_err.message.contains("file identity changed")
                || swap_err.message.contains("store_instance_id mismatch"),
            "unexpected error: {swap_err}"
        );
        let swapped_meta = read_sqlite_meta(&db_p);
        assert_eq!(
            swapped_meta.get(STORE_INSTANCE_ID_META_KEY).map(String::as_str),
            Some(other_id.as_str())
        );
        assert_ne!(
            swapped_meta.get(INVENTORY_EPOCH_META_KEY).map(String::as_str),
            Some("77"),
            "swapped DB MUST NOT accept writes from the old store handle"
        );
        let _ = s1.clean_shutdown(false);

        // 4) Same inode with mutated store_instance_id_v1 fails closed on ID mismatch.
        let td2 = TempDir::new("reconnect_same_inode_mismatch");
        let db_p2 = td2.join("router-state.db");
        let db_s2 = db_p2.to_string_lossy().into_owned();
        let s2 = SafetyStoreHandle::open(Some(&db_s2), false, false).unwrap();
        s2.force_discard_conn_for_test();
        {
            let mut raw_conn = SqliteConn::open_existing_rw(&db_p2).unwrap();
            raw_conn.begin_immediate().unwrap();
            raw_conn
                .set_meta(STORE_INSTANCE_ID_META_KEY, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
                .unwrap();
            raw_conn.commit().unwrap();
        }
        let id_err = s2
            .exec_atomic_ops(vec![AtomicStoreOp::SetInventoryEpoch {
                expected_prev: 0,
                next: 88,
            }])
            .unwrap_err();
        assert!(
            id_err.message.contains("store_instance_id mismatch"),
            "unexpected error: {id_err}"
        );
        assert_ne!(
            read_sqlite_meta(&db_p2)
                .get(INVENTORY_EPOCH_META_KEY)
                .map(String::as_str),
            Some("88")
        );
        let _ = s2.clean_shutdown(false);
    }

    #[test]
    fn startup_and_inspect_reject_malformed_overflow_and_inconsistent_epochs_without_mutating_active_run() {
        let malformed_vals = ["", "-1", "+5", " 1", "1 ", "abc", "18446744073709551616"];
        let epoch_keys = [
            INVENTORY_EPOCH_META_KEY,
            UNCLEAN_CRASH_EPOCH_META_KEY,
            UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY,
        ];

        for key in epoch_keys {
            for bad_val in malformed_vals {
                let td = TempDir::new("bad_epoch_val");
                let db_p = td.join("router-state.db");
                let db_s = db_p.to_string_lossy().into_owned();
                let _ = init_safety_store_create_fresh(&db_s, "op-bad-epoch").unwrap();
                {
                    let mut c = SqliteConn::open_existing_rw(&db_p).unwrap();
                    c.begin_immediate().unwrap();
                    c.set_meta(key, bad_val).unwrap();
                    c.commit().unwrap();
                }
                assert!(
                    inspect_safety_store(&db_s).is_err(),
                    "inspect_safety_store must reject {key}='{bad_val}'"
                );
                assert!(
                    SafetyStoreHandle::open(Some(&db_s), false, false).is_err(),
                    "startup open must reject {key}='{bad_val}'"
                );
                assert_eq!(
                    read_sqlite_meta(&db_p).get("active_run").map(String::as_str),
                    Some("0"),
                    "rejected startup for {key}='{bad_val}' must NOT mutate active_run"
                );
            }
        }

        // Inconsistent: reconciled_epoch (2) > crash_epoch (1)
        {
            let td = TempDir::new("inconsistent_reconciled_gt_crash");
            let db_p = td.join("router-state.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let _ = init_safety_store_create_fresh(&db_s, "op-incons-1").unwrap();
            {
                let mut c = SqliteConn::open_existing_rw(&db_p).unwrap();
                c.begin_immediate().unwrap();
                c.set_meta(UNCLEAN_CRASH_EPOCH_META_KEY, "1").unwrap();
                c.set_meta(UNCLEAN_COVERAGE_RECONCILED_EPOCH_META_KEY, "2").unwrap();
                c.commit().unwrap();
            }
            assert!(inspect_safety_store(&db_s).is_err());
            assert!(SafetyStoreHandle::open(Some(&db_s), false, false).is_err());
            assert_eq!(
                read_sqlite_meta(&db_p).get("active_run").map(String::as_str),
                Some("0")
            );
        }

        // Inconsistent: unclean_recovery_epoch='1' with explicit unclean_crash_epoch_v1='0'
        {
            let td = TempDir::new("inconsistent_recovery_flag_zero_crash");
            let db_p = td.join("router-state.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let _ = init_safety_store_create_fresh(&db_s, "op-incons-2").unwrap();
            {
                let mut c = SqliteConn::open_existing_rw(&db_p).unwrap();
                c.begin_immediate().unwrap();
                c.set_meta("unclean_recovery_epoch", "1").unwrap();
                c.set_meta(UNCLEAN_CRASH_EPOCH_META_KEY, "0").unwrap();
                c.commit().unwrap();
            }
            assert!(inspect_safety_store(&db_s).is_err());
            assert!(SafetyStoreHandle::open(Some(&db_s), false, false).is_err());
            assert_eq!(
                read_sqlite_meta(&db_p).get("active_run").map(String::as_str),
                Some("0")
            );
        }
    }

    #[test]
    fn init_safety_store_atomic_publish_recovers_from_pre_publish_and_post_link_interruption() {
        let td = TempDir::new("atomic_init_publish");
        let db_p = td.join("router-state.db");
        let db_s = db_p.to_string_lossy().into_owned();
        let tmp_p = td.join("router-state.db.init.op-atomic-1.tmp");

        // 1) Simulate interruption AFTER staging & committing temp DB, BEFORE atomic hard_link publish.
        let err = init_safety_store_create_fresh_inner(&db_s, "op-atomic-1", true).unwrap_err();
        assert!(err.message.contains("injected interruption"));
        assert!(
            !db_p.exists(),
            "final DB path MUST NOT exist when interrupted before atomic publication"
        );
        assert!(tmp_p.exists(), "staged temp file remains from interrupted run");
        assert!(
            !scan_legacy_router_artifacts(&db_p)
                .unwrap()
                .has_any_legacy_json_or_sidecar,
            "own interrupted init temp file must not be misclassified as foreign/legacy artifact"
        );

        // 2) Same-op replay cleans up stale temp file and atomically creates & publishes DB.
        let created_v = init_safety_store_create_fresh(&db_s, "op-atomic-1").unwrap();
        assert_eq!(created_v["created"], serde_json::json!(true));
        let store_id = created_v["safety_store_id"].as_str().unwrap().to_string();
        assert!(is_valid_hex_32(&store_id));
        assert!(db_p.exists());
        assert!(!tmp_p.exists(), "temp file must be removed after atomic hard_link publish");

        // 3) Simulate crash AFTER hard_link and BEFORE temp unlink: replay succeeds idempotently.
        fs::hard_link(&db_p, &tmp_p).unwrap();
        let replay_v = init_safety_store_create_fresh(&db_s, "op-atomic-1").unwrap();
        assert_eq!(replay_v["created"], serde_json::json!(false));
        assert_eq!(replay_v["safety_store_id"], serde_json::json!(store_id));
        assert!(db_p.exists());
        assert!(!tmp_p.exists(), "stale post-link temp file must be cleaned on replay");

        // 4) Different init_op_id is still refused against the published DB.
        let diff_err = init_safety_store_create_fresh(&db_s, "op-atomic-other").unwrap_err();
        assert!(
            diff_err.message.contains("existing_or_legacy_router_state_refused"),
            "unexpected error: {diff_err}"
        );
    }

    #[test]
    fn strict_json_parser_rejects_duplicate_keys_top_level_and_nested_including_clear_pending_both_stores() {
        // 1) Direct parser unit tests (top-level, nested object, object inside array, valid object).
        assert!(parse_strict_json_object_no_dup_keys(r#"{"a":1,"b":{"c":[1,{"d":2}]},"e":"ok"}"#).is_ok());
        let e_top = parse_strict_json_object_no_dup_keys(r#"{"a":1,"a":2}"#).unwrap_err();
        assert!(e_top.contains("duplicate_json_key:a"), "unexpected err: {e_top}");
        let e_nested = parse_strict_json_object_no_dup_keys(r#"{"a":{"k":1,"k":2}}"#).unwrap_err();
        assert!(e_nested.contains("duplicate_json_key:k"), "unexpected err: {e_nested}");
        let e_arr = parse_strict_json_object_no_dup_keys(r#"{"arr":[1,{"x":true,"x":false}]}"#).unwrap_err();
        assert!(e_arr.contains("duplicate_json_key:x"), "unexpected err: {e_arr}");

        // 2) Validators reject duplicate keys in worker_ext, reservation, and receipt (including nested coverage_snapshot!).
        let url = "http://127.0.0.1:41950";
        let dup_wext = r#"{"last_confirmed_rdp_selector_contract":0,"v2_handshake_transport_veto_instance":null,"cumulative_protected_tiers":[],"cumulative_need_auth":false,"cumulative_had_confirmed_v2":false,"last_eligible_before_drain":false,"committed_registered":false,"committed_reg_epoch":0,"coverage_rev":0,"pending_admit_op":"op-dup","pending_admit_op":null,"pending_admit_run_id":null}"#;
        let err_wext = parse_and_validate_worker_ext_row(&worker_ext_meta_key("w1", url), dup_wext).unwrap_err();
        assert!(err_wext.message.contains("duplicate_json_key:pending_admit_op"), "err={err_wext}");

        let dup_resv = r#"{"admit_op_id":"op-dup","worker_id":"w1","url":"http://127.0.0.1:41950","expected_admit_gen":0,"router_run_id":"r1","state":"RESERVED","state":"ABORTED"}"#;
        let err_resv = parse_and_validate_admit_reservation_row(&admit_op_reservation_meta_key("op-dup"), dup_resv).unwrap_err();
        assert!(err_resv.message.contains("duplicate_json_key:state"), "err={err_resv}");

        let dup_rcpt = r#"{"admit_op_id":"op-dup","worker_id":"w1","url":"http://127.0.0.1:41950","expected_admit_gen":0,"committed_reg_epoch":1,"coverage_rev":1,"router_run_id":"r1","coverage_snapshot":{"worker_id":"w1","url":"http://127.0.0.1:41950","is_eligible":true,"is_eligible":false,"need_auth":false,"protected_tiers":[],"had_confirmed_v2":false}}"#;
        let err_rcpt = parse_and_validate_admit_receipt_row(&admit_commit_receipt_meta_key("op-dup"), dup_rcpt).unwrap_err();
        assert!(err_rcpt.message.contains("duplicate_json_key:is_eligible"), "err={err_rcpt}");

        // 3) ClearPendingAdmitWhere rejects duplicate-key worker_ext and rolls back ENTIRE tx on BOTH SQLite and ephemeral stores!
        let resv_reserved = AdmitOpReservation {
            admit_op_id: "op-dup-clr".to_string(),
            worker_id: "w1".to_string(),
            url: Some(url.to_string()),
            expected_admit_gen: 0,
            router_run_id: "r1".to_string(),
            state: "RESERVED".to_string(),
        };
        let mut resv_aborted = resv_reserved.clone();
        resv_aborted.state = "ABORTED".to_string();

        // SQLite store
        {
            let td = TempDir::new("dup_key_clr_sqlite");
            let db_p = td.join("router-state.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let store = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
            store
                .exec_atomic_ops(vec![AtomicStoreOp::SetMeta {
                    key: admit_op_reservation_meta_key("op-dup-clr"),
                    val: serde_json::to_string(&resv_reserved).unwrap(),
                }])
                .unwrap();
            {
                let mut c = SqliteConn::open_existing_rw(&db_p).unwrap();
                c.begin_immediate().unwrap();
                c.set_meta(&worker_ext_meta_key("w1", url), dup_wext).unwrap();
                c.commit().unwrap();
            }
            let err = store
                .exec_atomic_ops(vec![
                    AtomicStoreOp::ClearPendingAdmitWhere {
                        op_id: "op-dup-clr".to_string(),
                        router_run_id: "r1".to_string(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: admit_op_reservation_meta_key("op-dup-clr"),
                        val: serde_json::to_string(&resv_aborted).unwrap(),
                    },
                ])
                .unwrap_err();
            assert!(err.message.contains("duplicate_json_key"), "err={err}");
            let meta_disk = read_sqlite_meta(&db_p);
            let resv_disk: AdmitOpReservation =
                serde_json::from_str(&meta_disk[&admit_op_reservation_meta_key("op-dup-clr")]).unwrap();
            assert_eq!(resv_disk.state, "RESERVED", "SQLite tx MUST roll back on dup key");
            let _ = store.clean_shutdown(true);
        }

        // Ephemeral store
        {
            let store = SafetyStoreHandle::open(None, false, false).unwrap();
            store
                .exec_atomic_ops(vec![AtomicStoreOp::SetMeta {
                    key: admit_op_reservation_meta_key("op-dup-clr"),
                    val: serde_json::to_string(&resv_reserved).unwrap(),
                }])
                .unwrap();
            store.put_meta_blob(&worker_ext_meta_key("w1", url), dup_wext).unwrap();
            let err = store
                .exec_atomic_ops(vec![
                    AtomicStoreOp::ClearPendingAdmitWhere {
                        op_id: "op-dup-clr".to_string(),
                        router_run_id: "r1".to_string(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: admit_op_reservation_meta_key("op-dup-clr"),
                        val: serde_json::to_string(&resv_aborted).unwrap(),
                    },
                ])
                .unwrap_err();
            assert!(err.message.contains("duplicate_json_key"), "err={err}");
            assert_eq!(
                store.get_admit_reservation("op-dup-clr").unwrap().state,
                "RESERVED",
                "ephemeral tx MUST roll back on dup key"
            );
        }
    }

    #[test]
    fn admission_state_matrix_all_16_combinations_startup_snapshot_inspect_and_offline_repair() {
        let url = "http://127.0.0.1:41960";
        let op_id = "op-mat-1";
        let mk_rcpt = || AdmitCommitReceipt {
            admit_op_id: op_id.to_string(),
            worker_id: "w1".to_string(),
            url: url.to_string(),
            expected_admit_gen: 0,
            committed_reg_epoch: 1,
            coverage_rev: 1,
            router_run_id: "run-mat".to_string(),
            coverage_snapshot: CoverageObligation {
                worker_id: "w1".to_string(),
                url: url.to_string(),
                is_eligible: true,
                need_auth: false,
                protected_tiers: Vec::new(),
                had_confirmed_v2: false,
            },
        };
        let mk_resv = |state: &str| AdmitOpReservation {
            admit_op_id: op_id.to_string(),
            worker_id: "w1".to_string(),
            url: Some(url.to_string()),
            expected_admit_gen: 0,
            router_run_id: "run-mat".to_string(),
            state: state.to_string(),
        };
        let mk_ext = |pending: bool| WorkerExtRecord {
            pending_admit_op: pending.then(|| op_id.to_string()),
            pending_admit_run_id: pending.then(|| "run-mat".to_string()),
            ..Default::default()
        };

        // All 16 combinations of (receipt_present, resv_state, pending_present):
        // ONLY 5 allowlisted; ALL 11 others MUST fail closed at snapshot, startup, AND inspect!
        let cases: Vec<(bool, Option<&str>, bool, Option<&str>)> = vec![
            // 5 allowlisted valid states:
            (false, None, false, None),
            (false, Some("RESERVED"), false, None),
            (false, Some("RESERVED"), true, None),
            (false, Some("ABORTED"), false, None),
            (true, Some("COMMITTED"), false, None),
            // 11 default-denied invalid states:
            (false, None, true, Some("orphan_pending_admit_op")),
            (true, Some("ABORTED"), false, Some("receipt_vs_aborted")),
            (true, Some("ABORTED"), true, Some("receipt_vs_aborted")),
            (true, Some("RESERVED"), false, Some("receipt_vs_reserved")),
            (true, Some("RESERVED"), true, Some("receipt_vs_reserved")),
            (true, None, false, Some("receipt_missing_reservation")),
            (true, None, true, Some("receipt_missing_reservation")),
            (true, Some("COMMITTED"), true, Some("receipt_vs_pending_ext")),
            (false, Some("COMMITTED"), false, Some("committed_missing_receipt")),
            (false, Some("COMMITTED"), true, Some("committed_missing_receipt")),
            (false, Some("ABORTED"), true, Some("aborted_vs_pending_ext")),
        ];
        assert_eq!(cases.len(), 16);

        for (rcpt_on, resv_st, pend_on, expected_violation) in cases {
            let mut meta = HashMap::new();
            if rcpt_on {
                meta.insert(
                    admit_commit_receipt_meta_key(op_id),
                    serde_json::to_string(&mk_rcpt()).unwrap(),
                );
            }
            if let Some(st) = resv_st {
                meta.insert(
                    admit_op_reservation_meta_key(op_id),
                    serde_json::to_string(&mk_resv(st)).unwrap(),
                );
            }
            if pend_on {
                meta.insert(
                    worker_ext_meta_key("w1", url),
                    serde_json::to_string(&mk_ext(true)).unwrap(),
                );
            }

            // 1) In-memory `DurableAdmissionInventory::from_verified_snapshot`
            let snap_res = DurableAdmissionInventory::from_verified_snapshot(&meta, 1);

            // 2) On-disk SQLite DB: startup `SafetyStoreHandle::open` & `inspect_safety_store`
            let td = TempDir::new("matrix_16_state");
            let db_p = td.join("router-state.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let _ = init_safety_store_create_fresh(&db_s, "op-init-mat").unwrap();
            {
                let mut c = SqliteConn::open_existing_rw(&db_p).unwrap();
                c.begin_immediate().unwrap();
                for (k, v) in &meta {
                    c.set_meta(k, v).unwrap();
                }
                c.commit().unwrap();
            }
            let insp_res = inspect_safety_store(&db_s);
            let open_res = SafetyStoreHandle::open(Some(&db_s), false, false);

            match expected_violation {
                None => {
                    assert!(
                        snap_res.is_ok(),
                        "valid state ({rcpt_on},{resv_st:?},{pend_on}) MUST pass snapshot: {snap_res:?}"
                    );
                    assert!(
                        insp_res.is_ok(),
                        "valid state ({rcpt_on},{resv_st:?},{pend_on}) MUST pass inspect: {insp_res:?}"
                    );
                    let h = open_res.unwrap_or_else(|e| {
                        panic!("valid state ({rcpt_on},{resv_st:?},{pend_on}) MUST pass startup: {e}")
                    });
                    let _ = h.clean_shutdown(true);
                }
                Some(label) => {
                    let se = snap_res.expect_err(&format!(
                        "invalid state ({rcpt_on},{resv_st:?},{pend_on}) MUST fail snapshot"
                    ));
                    assert!(se.is_corrupt_contradictory_admission_state(), "se={se}");
                    assert!(se.message.contains(label), "expected '{label}' in '{se}'");

                    let ie = insp_res.expect_err(&format!(
                        "invalid state ({rcpt_on},{resv_st:?},{pend_on}) MUST fail inspect"
                    ));
                    assert!(ie.is_corrupt_contradictory_admission_state(), "ie={ie}");
                    assert!(ie.message.contains(label), "expected '{label}' in '{ie}'");

                    let oe = open_res.err().unwrap_or_else(|| {
                        panic!("invalid state ({rcpt_on},{resv_st:?},{pend_on}) MUST fail startup")
                    });
                    assert!(oe.is_corrupt_contradictory_admission_state(), "oe={oe}");
                    assert!(oe.message.contains(label), "expected '{label}' in '{oe}'");
                    assert_eq!(
                        read_sqlite_meta(&db_p).get("active_run").map(String::as_str),
                        Some("0"),
                        "rejected startup MUST NOT mutate active_run"
                    );
                }
            }
        }

        // Offline audited repair tests:
        // (a) (true, RESERVED, true) -> promoted to COMMITTED + cleared pending_admit_op (NEVER ABORTED!)
        {
            let td = TempDir::new("repair_rcpt_reserved");
            let db_p = td.join("router-state.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let _ = init_safety_store_create_fresh(&db_s, "op-rep-1").unwrap();
            {
                let mut c = SqliteConn::open_existing_rw(&db_p).unwrap();
                c.begin_immediate().unwrap();
                c.set_meta(&admit_commit_receipt_meta_key(op_id), &serde_json::to_string(&mk_rcpt()).unwrap()).unwrap();
                c.set_meta(&admit_op_reservation_meta_key(op_id), &serde_json::to_string(&mk_resv("RESERVED")).unwrap()).unwrap();
                c.set_meta(&worker_ext_meta_key("w1", url), &serde_json::to_string(&mk_ext(true)).unwrap()).unwrap();
                c.commit().unwrap();
            }
            let rep = SafetyStoreHandle::repair_contradictory_admissions_offline(&db_s).unwrap();
            assert_eq!(rep.promoted_to_committed, vec![op_id.to_string()]);
            assert_eq!(rep.cleared_pending_ops, vec![op_id.to_string()]);
            let meta_after = read_sqlite_meta(&db_p);
            let resv_after: AdmitOpReservation =
                serde_json::from_str(&meta_after[&admit_op_reservation_meta_key(op_id)]).unwrap();
            assert_eq!(resv_after.state, "COMMITTED", "MUST promote to COMMITTED, NEVER ABORTED!");
            let ext_after: WorkerExtRecord =
                serde_json::from_str(&meta_after[&worker_ext_meta_key("w1", url)]).unwrap();
            assert!(ext_after.pending_admit_op.is_none());
            assert!(inspect_safety_store(&db_s).is_ok());
            let h = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
            let _ = h.clean_shutdown(true);
        }

        // (b) (false, None, true) orphan_pending_admit_op -> cleared cleanly
        {
            let td = TempDir::new("repair_orphan_pending");
            let db_p = td.join("router-state.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let _ = init_safety_store_create_fresh(&db_s, "op-rep-2").unwrap();
            {
                let mut c = SqliteConn::open_existing_rw(&db_p).unwrap();
                c.begin_immediate().unwrap();
                c.set_meta(&worker_ext_meta_key("w1", url), &serde_json::to_string(&mk_ext(true)).unwrap()).unwrap();
                c.commit().unwrap();
            }
            let rep = SafetyStoreHandle::repair_contradictory_admissions_offline(&db_s).unwrap();
            assert_eq!(rep.cleared_orphan_pending_ops, vec![op_id.to_string()]);
            assert!(inspect_safety_store(&db_s).is_ok());
            let h = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
            let _ = h.clean_shutdown(true);
        }

        // (c) (true, ABORTED, false) -> REFUSED fail-closed without mutating DB!
        {
            let td = TempDir::new("repair_refuse_rcpt_aborted");
            let db_p = td.join("router-state.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let _ = init_safety_store_create_fresh(&db_s, "op-rep-3").unwrap();
            {
                let mut c = SqliteConn::open_existing_rw(&db_p).unwrap();
                c.begin_immediate().unwrap();
                c.set_meta(&admit_commit_receipt_meta_key(op_id), &serde_json::to_string(&mk_rcpt()).unwrap()).unwrap();
                c.set_meta(&admit_op_reservation_meta_key(op_id), &serde_json::to_string(&mk_resv("ABORTED")).unwrap()).unwrap();
                c.commit().unwrap();
            }
            let err = SafetyStoreHandle::repair_contradictory_admissions_offline(&db_s).unwrap_err();
            assert!(err.is_corrupt_contradictory_admission_state());
            assert!(err.message.contains("receipt_vs_aborted"), "err={err}");
        }
    }

    #[test]
    fn bidirectional_cas_prevents_both_commit_before_abort_and_abort_before_commit_races() {
        let url = "http://127.0.0.1:41970";
        for persistent in [true, false] {
            let td = TempDir::new("bidir_cas");
            let db_p = td.join("router-state.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let store = SafetyStoreHandle::open(persistent.then_some(db_s.as_str()), false, false).unwrap();

            // Ordering A: Commit lands BEFORE Abort -> AbortReservationIfNoReceipt MUST roll back with receipt_already_committed!
            let op_a = "op-race-a";
            let resv_a = AdmitOpReservation {
                admit_op_id: op_a.to_string(),
                worker_id: "w1".to_string(),
                url: Some(url.to_string()),
                expected_admit_gen: 0,
                router_run_id: "run-race".to_string(),
                state: "RESERVED".to_string(),
            };
            let mut resv_a_comm = resv_a.clone();
            resv_a_comm.state = "COMMITTED".to_string();
            let mut resv_a_ab = resv_a.clone();
            resv_a_ab.state = "ABORTED".to_string();
            let rcpt_a = AdmitCommitReceipt {
                admit_op_id: op_a.to_string(),
                worker_id: "w1".to_string(),
                url: url.to_string(),
                expected_admit_gen: 0,
                committed_reg_epoch: 1,
                coverage_rev: 1,
                router_run_id: "run-race".to_string(),
                coverage_snapshot: CoverageObligation::default(),
            };
            store
                .exec_atomic_ops(vec![AtomicStoreOp::InsertMetaAbsentOnly {
                    key: admit_op_reservation_meta_key(op_a),
                    val: serde_json::to_string(&resv_a).unwrap(),
                }])
                .unwrap();
            store
                .exec_atomic_ops(vec![AtomicStoreOp::CommitAdmissionIfReserved {
                    op_id: op_a.to_string(),
                    committed_reservation: resv_a_comm.clone(),
                    receipt: rcpt_a.clone(),
                }])
                .unwrap();
            let ab_err = store
                .exec_atomic_ops(vec![AtomicStoreOp::AbortReservationIfNoReceipt {
                    op_id: op_a.to_string(),
                    aborted_reservation: resv_a_ab,
                    clear_pending_run_id: Some("run-race".to_string()),
                    allow_absent_insert: false,
                }])
                .unwrap_err();
            assert!(
                ab_err.is_receipt_already_committed(),
                "persistent={persistent}: expected receipt_already_committed, got {ab_err}"
            );
            assert_eq!(store.get_admit_reservation(op_a).unwrap().state, "COMMITTED");
            assert!(store.get_admit_receipt(op_a).is_some());

            // Ordering B: Abort lands BEFORE Commit -> CommitAdmissionIfReserved MUST unconditionally roll back!
            let op_b = "op-race-b";
            let resv_b = AdmitOpReservation {
                admit_op_id: op_b.to_string(),
                worker_id: "w1".to_string(),
                url: Some(url.to_string()),
                expected_admit_gen: 1,
                router_run_id: "run-race".to_string(),
                state: "RESERVED".to_string(),
            };
            let mut resv_b_ab = resv_b.clone();
            resv_b_ab.state = "ABORTED".to_string();
            let mut resv_b_comm = resv_b.clone();
            resv_b_comm.state = "COMMITTED".to_string();
            let rcpt_b = AdmitCommitReceipt {
                admit_op_id: op_b.to_string(),
                worker_id: "w1".to_string(),
                url: url.to_string(),
                expected_admit_gen: 1,
                committed_reg_epoch: 2,
                coverage_rev: 2,
                router_run_id: "run-race".to_string(),
                coverage_snapshot: CoverageObligation::default(),
            };
            store
                .exec_atomic_ops(vec![AtomicStoreOp::InsertMetaAbsentOnly {
                    key: admit_op_reservation_meta_key(op_b),
                    val: serde_json::to_string(&resv_b).unwrap(),
                }])
                .unwrap();
            store
                .exec_atomic_ops(vec![AtomicStoreOp::AbortReservationIfNoReceipt {
                    op_id: op_b.to_string(),
                    aborted_reservation: resv_b_ab,
                    clear_pending_run_id: Some("run-race".to_string()),
                    allow_absent_insert: false,
                }])
                .unwrap();
            let comm_err = store
                .exec_atomic_ops(vec![AtomicStoreOp::CommitAdmissionIfReserved {
                    op_id: op_b.to_string(),
                    committed_reservation: resv_b_comm,
                    receipt: rcpt_b,
                }])
                .unwrap_err();
            assert!(
                comm_err.message.contains("commit_admission_reservation_not_reserved"),
                "persistent={persistent}: expected not_reserved rejection, got {comm_err}"
            );
            assert_eq!(store.get_admit_reservation(op_b).unwrap().state, "ABORTED");
            assert!(
                store.get_admit_receipt(op_b).is_none(),
                "persistent={persistent}: rolled-back commit MUST NOT write receipt!"
            );

            // Ordering C: Missing reservation -> CommitAdmissionIfReserved MUST unconditionally roll back!
            let op_c = "op-race-missing";
            let resv_c_comm = AdmitOpReservation {
                admit_op_id: op_c.to_string(),
                worker_id: "w1".to_string(),
                url: Some(url.to_string()),
                expected_admit_gen: 2,
                router_run_id: "run-race".to_string(),
                state: "COMMITTED".to_string(),
            };
            let rcpt_c = AdmitCommitReceipt {
                admit_op_id: op_c.to_string(),
                worker_id: "w1".to_string(),
                url: url.to_string(),
                expected_admit_gen: 2,
                committed_reg_epoch: 3,
                coverage_rev: 3,
                router_run_id: "run-race".to_string(),
                coverage_snapshot: CoverageObligation::default(),
            };
            let miss_err = store
                .exec_atomic_ops(vec![AtomicStoreOp::CommitAdmissionIfReserved {
                    op_id: op_c.to_string(),
                    committed_reservation: resv_c_comm,
                    receipt: rcpt_c,
                }])
                .unwrap_err();
            assert!(miss_err.message.contains("commit_admission_reservation_missing"));
            assert!(store.get_admit_receipt(op_c).is_none());

            if persistent {
                let _ = store.clean_shutdown(true);
            }
        }
    }

    #[test]
    fn worker_ext_merge_cumulative_restrictive_preserves_last_eligible_before_drain() {
        let mut a = WorkerExtRecord {
            last_eligible_before_drain: false,
            ..Default::default()
        };
        let b = WorkerExtRecord {
            last_eligible_before_drain: true,
            ..Default::default()
        };
        assert!(a.merge_cumulative_restrictive(&b));
        assert!(a.last_eligible_before_drain);
        assert!(!a.merge_cumulative_restrictive(&WorkerExtRecord::default()));
        assert!(a.last_eligible_before_drain);
    }

    #[test]
    fn post_batch_admission_cas_rejects_residual_pending_ext_and_payload_mismatches_both_stores() {
        let url_short = "http://[::1]:41975";
        let url_long = "http://[0:0:0:0:0:0:0:1]:41975";
        let op_id = "op-post-inv-1";

        for persistent in [true, false] {
            let td = TempDir::new("post_batch_cas_inv");
            let db_p = td.join("router-state.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let store =
                SafetyStoreHandle::open(persistent.then_some(db_s.as_str()), false, false).unwrap();

            // Seed valid (F, RESERVED, T) with pending worker_ext across two IPv6 URL aliases!
            let resv = AdmitOpReservation {
                admit_op_id: op_id.to_string(),
                worker_id: "w1".to_string(),
                url: Some(url_short.to_string()),
                expected_admit_gen: 0,
                router_run_id: "run-inv-1".to_string(),
                state: "RESERVED".to_string(),
            };
            let pending_ext = WorkerExtRecord {
                pending_admit_op: Some(op_id.to_string()),
                pending_admit_run_id: Some("run-inv-1".to_string()),
                ..Default::default()
            };
            store
                .exec_atomic_ops(vec![
                    AtomicStoreOp::InsertMetaAbsentOnly {
                        key: admit_op_reservation_meta_key(op_id),
                        val: serde_json::to_string(&resv).unwrap(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: worker_ext_meta_key("w1", url_short),
                        val: serde_json::to_string(&pending_ext).unwrap(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: worker_ext_meta_key("w1", url_long),
                        val: serde_json::to_string(&pending_ext).unwrap(),
                    },
                ])
                .unwrap();

            // 1) CommitAdmissionIfReserved alone without clearing pending_admit_op MUST fail & roll back!
            let mut resv_comm = resv.clone();
            resv_comm.state = "COMMITTED".to_string();
            let rcpt = AdmitCommitReceipt {
                admit_op_id: op_id.to_string(),
                worker_id: "w1".to_string(),
                url: url_short.to_string(),
                expected_admit_gen: 0,
                committed_reg_epoch: 1,
                coverage_rev: 1,
                router_run_id: "run-inv-1".to_string(),
                coverage_snapshot: CoverageObligation::default(),
            };
            let err_comm_pend = store
                .exec_atomic_ops(vec![AtomicStoreOp::CommitAdmissionIfReserved {
                    op_id: op_id.to_string(),
                    committed_reservation: resv_comm.clone(),
                    receipt: rcpt.clone(),
                }])
                .unwrap_err();
            assert!(
                err_comm_pend
                    .message
                    .contains("post_batch_residual_pending_admit_op"),
                "persistent={persistent}: expected residual pending rejection, got {err_comm_pend}"
            );
            assert_eq!(
                store.get_admit_reservation(op_id).unwrap().state,
                "RESERVED",
                "persistent={persistent}: failed CommitAdmissionIfReserved MUST roll back"
            );
            assert!(store.get_admit_receipt(op_id).is_none());
            assert!(store.all_unresolved_pending_admissions().is_ok());

            // 2) AbortReservationIfNoReceipt with clear_pending_run_id=None MUST fail & roll back!
            let mut resv_ab = resv.clone();
            resv_ab.state = "ABORTED".to_string();
            let err_ab_none = store
                .exec_atomic_ops(vec![AtomicStoreOp::AbortReservationIfNoReceipt {
                    op_id: op_id.to_string(),
                    aborted_reservation: resv_ab.clone(),
                    clear_pending_run_id: None,
                    allow_absent_insert: false,
                }])
                .unwrap_err();
            assert!(
                err_ab_none
                    .message
                    .contains("post_batch_residual_pending_admit_op"),
                "persistent={persistent}: expected residual pending rejection (None run_id), got {err_ab_none}"
            );
            assert_eq!(store.get_admit_reservation(op_id).unwrap().state, "RESERVED");

            // 3) AbortReservationIfNoReceipt with mismatched clear_pending_run_id MUST fail & roll back!
            let err_ab_wrong_run = store
                .exec_atomic_ops(vec![AtomicStoreOp::AbortReservationIfNoReceipt {
                    op_id: op_id.to_string(),
                    aborted_reservation: resv_ab.clone(),
                    clear_pending_run_id: Some("wrong-run".to_string()),
                    allow_absent_insert: false,
                }])
                .unwrap_err();
            assert!(
                err_ab_wrong_run
                    .message
                    .contains("post_batch_residual_pending_admit_op"),
                "persistent={persistent}: expected residual pending rejection (wrong run_id), got {err_ab_wrong_run}"
            );
            assert_eq!(store.get_admit_reservation(op_id).unwrap().state, "RESERVED");

            // 4) Mismatched payloads on BOTH CommitAdmissionIfReserved and AbortReservationIfNoReceipt MUST fail!
            let mut bad_comm = resv_comm.clone();
            bad_comm.url = Some("http://127.0.0.1:49999".to_string());
            let mut bad_rcpt = rcpt.clone();
            bad_rcpt.url = "http://127.0.0.1:49999".to_string();
            let err_comm_bad_ep = store
                .exec_atomic_ops(vec![AtomicStoreOp::CommitAdmissionIfReserved {
                    op_id: op_id.to_string(),
                    committed_reservation: bad_comm,
                    receipt: bad_rcpt,
                }])
                .unwrap_err();
            assert!(
                err_comm_bad_ep
                    .message
                    .contains("commit_admission_reservation_mismatch"),
                "persistent={persistent}: err={err_comm_bad_ep}"
            );

            let mut bad_ab_gen = resv_ab.clone();
            bad_ab_gen.expected_admit_gen = 99;
            let err_ab_bad_gen = store
                .exec_atomic_ops(vec![AtomicStoreOp::AbortReservationIfNoReceipt {
                    op_id: op_id.to_string(),
                    aborted_reservation: bad_ab_gen,
                    clear_pending_run_id: Some("run-inv-1".to_string()),
                    allow_absent_insert: false,
                }])
                .unwrap_err();
            assert!(
                err_ab_bad_gen
                    .message
                    .contains("abort_reservation_payload_mismatch"),
                "persistent={persistent}: err={err_ab_bad_gen}"
            );

            let mut bad_ab_ep = resv_ab.clone();
            bad_ab_ep.url = Some("http://127.0.0.1:49999".to_string());
            let err_ab_bad_ep = store
                .exec_atomic_ops(vec![AtomicStoreOp::AbortReservationIfNoReceipt {
                    op_id: op_id.to_string(),
                    aborted_reservation: bad_ab_ep,
                    clear_pending_run_id: Some("run-inv-1".to_string()),
                    allow_absent_insert: false,
                }])
                .unwrap_err();
            assert!(
                err_ab_bad_ep
                    .message
                    .contains("abort_reservation_payload_mismatch"),
                "persistent={persistent}: err={err_ab_bad_ep}"
            );

            // 5) Properly clearing pending rows with matching run_id succeeds -> (F, ABORTED, F),
            //    and retrying the EXACT same AbortReservationIfNoReceipt is idempotent!
            store
                .exec_atomic_ops(vec![AtomicStoreOp::AbortReservationIfNoReceipt {
                    op_id: op_id.to_string(),
                    aborted_reservation: resv_ab.clone(),
                    clear_pending_run_id: Some("run-inv-1".to_string()),
                    allow_absent_insert: false,
                }])
                .unwrap();
            assert_eq!(store.get_admit_reservation(op_id).unwrap().state, "ABORTED");
            assert!(store
                .get_worker_ext("w1", url_short)
                .unwrap()
                .pending_admit_op
                .is_none());
            assert!(store
                .get_worker_ext("w1", url_long)
                .unwrap()
                .pending_admit_op
                .is_none());

            // Idempotent retry on already-ABORTED reservation succeeds when payload matches:
            store
                .exec_atomic_ops(vec![AtomicStoreOp::AbortReservationIfNoReceipt {
                    op_id: op_id.to_string(),
                    aborted_reservation: resv_ab.clone(),
                    clear_pending_run_id: Some("run-inv-1".to_string()),
                    allow_absent_insert: false,
                }])
                .unwrap();

            // Mismatched retry on already-ABORTED reservation MUST still fail closed!
            let mut bad_retry = resv_ab.clone();
            bad_retry.router_run_id = "other-run".to_string();
            let err_bad_retry = store
                .exec_atomic_ops(vec![AtomicStoreOp::AbortReservationIfNoReceipt {
                    op_id: op_id.to_string(),
                    aborted_reservation: bad_retry,
                    clear_pending_run_id: Some("other-run".to_string()),
                    allow_absent_insert: false,
                }])
                .unwrap_err();
            assert!(
                err_bad_retry
                    .message
                    .contains("abort_reservation_payload_mismatch"),
                "persistent={persistent}: err={err_bad_retry}"
            );

            assert!(store.all_unresolved_pending_admissions().unwrap().is_empty());
            if persistent {
                let _ = store.clean_shutdown(true);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn offline_repair_rejects_db_symlink_hardlink_and_contests_symlinked_parent_lock() {
        let td = TempDir::new("offline_repair_lock_aliases");
        let real_dir = td.join("real");
        let alias_dir = td.join("alias");
        fs::create_dir_all(&real_dir).unwrap();
        fs::create_dir_all(&alias_dir).unwrap();
        let db_real = real_dir.join("safety.db");
        let db_real_s = db_real.to_string_lossy().into_owned();

        // Keep live SafetyStoreHandle open holding the real canonical sidecar lock!
        let live_store = SafetyStoreHandle::open(Some(&db_real_s), false, false).unwrap();

        // (a) Symlink directly to safety.db MUST be rejected without creating a separate lock!
        let db_sym = alias_dir.join("safety_sym.db");
        std::os::unix::fs::symlink(&db_real, &db_sym).unwrap();
        let sym_err = SafetyStoreHandle::repair_contradictory_admissions_offline(
            &db_sym.to_string_lossy(),
        )
        .unwrap_err();
        assert!(
            sym_err.message.contains("symlink"),
            "expected symlink rejection, got: {sym_err}"
        );
        assert!(
            !alias_dir.join("safety_sym.db.lock").exists(),
            "rejected DB symlink MUST NOT create a sidecar lock file"
        );

        // (b) Hard link to safety.db MUST be rejected (nlink > 1) without creating a separate lock!
        let db_hard = alias_dir.join("safety_hard.db");
        fs::hard_link(&db_real, &db_hard).unwrap();
        let hard_err = SafetyStoreHandle::repair_contradictory_admissions_offline(
            &db_hard.to_string_lossy(),
        )
        .unwrap_err();
        assert!(
            hard_err.message.contains("hard-linked"),
            "expected hard-link rejection, got: {hard_err}"
        );
        assert!(
            !alias_dir.join("safety_hard.db.lock").exists(),
            "rejected DB hard link MUST NOT create a sidecar lock file"
        );
        // Remove hard link so nlink returns to 1 for test (c).
        fs::remove_file(&db_hard).unwrap();

        // (c) Symlinked parent directory pointing to real_dir MUST resolve to the EXACT same
        //     canonical `.lock` file and fail with lock contestation against the live store!
        let link_parent = td.join("link_parent");
        std::os::unix::fs::symlink(&real_dir, &link_parent).unwrap();
        let db_via_link_parent = link_parent.join("safety.db");
        let parent_err = SafetyStoreHandle::repair_contradictory_admissions_offline(
            &db_via_link_parent.to_string_lossy(),
        )
        .unwrap_err();
        assert!(
            parent_err.message.contains("contested") || parent_err.message.contains("flock"),
            "expected live-lock contestation through symlinked parent dir, got: {parent_err}"
        );

        // After cleanly shutting down the live store, offline repair via link_parent succeeds!
        assert_eq!(
            live_store.clean_shutdown(true),
            CleanShutdownOutcome::CleanedZero
        );
        let ok_rep = SafetyStoreHandle::repair_contradictory_admissions_offline(
            &db_via_link_parent.to_string_lossy(),
        )
        .unwrap();
        assert!(ok_rep.promoted_to_committed.is_empty());
    }

    #[test]
    fn strict_json_rejects_synthetic_serde_number_object_and_unifies_cached_getters() {
        let url = "http://127.0.0.1:41976";

        // 1) Ordinary object `{"$serde_json::private::Number": "1"}` MUST remain a JSON object,
        //    NEVER coerced to a synthetic JSON number!
        let parsed_obj =
            parse_strict_json_object_no_dup_keys(r#"{"n":{"$serde_json::private::Number":"1"}}"#)
                .unwrap();
        assert!(
            parsed_obj.get("n").unwrap().is_object(),
            "synthetic serde_json number object MUST stay Value::Object, got {:?}",
            parsed_obj.get("n")
        );
        assert!(!parsed_obj.get("n").unwrap().is_number());

        // Legitimate integers, negatives, decimals, and u64::MAX MUST succeed!
        let valid_nums = parse_strict_json_object_no_dup_keys(
            r#"{"zero":0,"pos":42,"neg":-7,"dec":3.14159,"exp":1.5e-3,"max_u64":18446744073709551615}"#,
        )
        .unwrap();
        assert!(valid_nums.get("zero").unwrap().is_number());
        assert!(valid_nums.get("neg").unwrap().is_number());
        assert!(valid_nums.get("dec").unwrap().is_number());
        assert!(valid_nums.get("max_u64").unwrap().is_number());

        // 2) Stored numeric fields containing `{"$serde_json::private::Number": "1"}` MUST be
        //    rejected as invalid type by ALL row validators AND cached getters!
        let synth_wext = r#"{"last_confirmed_rdp_selector_contract":0,"v2_handshake_transport_veto_instance":null,"cumulative_protected_tiers":[],"cumulative_need_auth":false,"cumulative_had_confirmed_v2":false,"last_eligible_before_drain":false,"committed_registered":true,"committed_reg_epoch":{"$serde_json::private::Number":"1"},"coverage_rev":1,"pending_admit_op":null,"pending_admit_run_id":null}"#;
        assert!(
            parse_and_validate_worker_ext_row(&worker_ext_meta_key("w1", url), synth_wext).is_err(),
            "worker_ext with synthetic number object MUST be rejected"
        );

        let synth_resv = r#"{"admit_op_id":"op-synth","worker_id":"w1","url":"http://127.0.0.1:41976","expected_admit_gen":{"$serde_json::private::Number":"1"},"router_run_id":"r1","state":"RESERVED"}"#;
        assert!(
            parse_and_validate_admit_reservation_row(
                &admit_op_reservation_meta_key("op-synth"),
                synth_resv,
            )
            .is_err(),
            "admit_reservation with synthetic number object MUST be rejected"
        );

        let synth_rcpt = r#"{"admit_op_id":"op-synth","worker_id":"w1","url":"http://127.0.0.1:41976","expected_admit_gen":0,"committed_reg_epoch":{"$serde_json::private::Number":"1"},"coverage_rev":1,"router_run_id":"r1","coverage_snapshot":{"worker_id":"w1","url":"http://127.0.0.1:41976","is_eligible":true,"need_auth":false,"protected_tiers":[],"had_confirmed_v2":false}}"#;
        assert!(
            parse_and_validate_admit_receipt_row(
                &admit_commit_receipt_meta_key("op-synth"),
                synth_rcpt,
            )
            .is_err(),
            "admit_receipt with synthetic number object MUST be rejected"
        );

        let synth_fence = r#"{"fence_gen":{"$serde_json::private::Number":"1"},"active":true,"worker_id":"w1","endpoint":"http://127.0.0.1:41976","op_id":"sf-1","auth_mode":"prepared"}"#;
        assert!(
            parse_and_validate_stop_fence_row(&stop_fence_meta_key(url), synth_fence).is_err(),
            "stop_fence with synthetic number object MUST be rejected"
        );

        // 3) Cached getters MUST route through the exact same strict validation (rejecting BOTH
        //    synthetic number objects AND top-level / nested / array duplicate keys)!
        let dup_wext = r#"{"last_confirmed_rdp_selector_contract":0,"v2_handshake_transport_veto_instance":null,"cumulative_protected_tiers":[],"cumulative_need_auth":false,"cumulative_had_confirmed_v2":false,"last_eligible_before_drain":false,"committed_registered":true,"committed_reg_epoch":1,"committed_reg_epoch":2,"coverage_rev":1,"pending_admit_op":null,"pending_admit_run_id":null}"#;
        let dup_resv = r#"{"admit_op_id":"op-dup-cache","worker_id":"w1","url":"http://127.0.0.1:41976","expected_admit_gen":0,"router_run_id":"r1","state":"RESERVED","state":"ABORTED"}"#;
        let dup_rcpt = r#"{"admit_op_id":"op-dup-cache","worker_id":"w1","url":"http://127.0.0.1:41976","expected_admit_gen":0,"committed_reg_epoch":1,"coverage_rev":1,"router_run_id":"r1","coverage_snapshot":{"worker_id":"w1","url":"http://127.0.0.1:41976","is_eligible":true,"is_eligible":false,"need_auth":false,"protected_tiers":[],"had_confirmed_v2":false}}"#;
        let dup_fence = r#"{"fence_gen":1,"fence_gen":2,"active":true,"worker_id":"w1","endpoint":"http://127.0.0.1:41976","op_id":"sf-1","auth_mode":"prepared"}"#;

        let store = SafetyStoreHandle::open(None, false, false).unwrap();
        // Synthetic number rows in cache -> all 4 cached getters MUST return None!
        store
            .put_meta_blob(&worker_ext_meta_key("w1", url), synth_wext)
            .unwrap();
        store
            .put_meta_blob(&admit_op_reservation_meta_key("op-synth"), synth_resv)
            .unwrap();
        store
            .put_meta_blob(&admit_commit_receipt_meta_key("op-synth"), synth_rcpt)
            .unwrap();
        store
            .put_meta_blob(&stop_fence_meta_key(url), synth_fence)
            .unwrap();
        assert!(store.get_worker_ext("w1", url).is_none());
        assert!(store.get_admit_reservation("op-synth").is_none());
        assert!(store.get_admit_receipt("op-synth").is_none());
        assert!(store.get_stop_fence(url).is_none());

        // Duplicate-key rows in cache -> all 4 cached getters MUST return None!
        store
            .put_meta_blob(&worker_ext_meta_key("w2", url), dup_wext)
            .unwrap();
        store
            .put_meta_blob(&admit_op_reservation_meta_key("op-dup-cache"), dup_resv)
            .unwrap();
        store
            .put_meta_blob(&admit_commit_receipt_meta_key("op-dup-cache"), dup_rcpt)
            .unwrap();
        store
            .put_meta_blob(&stop_fence_meta_key("http://127.0.0.1:41977"), dup_fence)
            .unwrap();
        assert!(store.get_worker_ext("w2", url).is_none());
        assert!(store.get_admit_reservation("op-dup-cache").is_none());
        assert!(store.get_admit_receipt("op-dup-cache").is_none());
        assert!(store.get_stop_fence("http://127.0.0.1:41977").is_none());
    }

    #[test]
    fn post_batch_cas_verification_rejects_same_batch_payload_tampering_both_backends() {
        let url_w1 = "http://127.0.0.1:41980";
        let url_w2 = "http://127.0.0.1:41981";
        for persistent in [false, true] {
            let td = TempDir::new(if persistent {
                "post_batch_tamper_sqlite"
            } else {
                "post_batch_tamper_ephem"
            });
            let db_p = td.join("safety.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let store = if persistent {
                SafetyStoreHandle::open(Some(&db_s), false, false).unwrap()
            } else {
                SafetyStoreHandle::open(None, false, false).unwrap()
            };

            // 1) AbortReservationIfNoReceipt followed by conflicting SetMeta replacing the
            //    ABORTED reservation with another worker/generation MUST fail & roll back!
            let op_ab = "op-tamper-abort";
            let resv_ab_init = AdmitOpReservation {
                admit_op_id: op_ab.to_string(),
                worker_id: "w1".to_string(),
                url: Some(url_w1.to_string()),
                expected_admit_gen: 0,
                router_run_id: "run-tamper-1".to_string(),
                state: "RESERVED".to_string(),
            };
            let ext_ab_init = WorkerExtRecord {
                committed_registered: false,
                committed_reg_epoch: 0,
                coverage_rev: 1,
                pending_admit_op: Some(op_ab.to_string()),
                pending_admit_run_id: Some("run-tamper-1".to_string()),
                ..Default::default()
            };
            store
                .exec_atomic_ops(vec![
                    AtomicStoreOp::SetMeta {
                        key: admit_op_reservation_meta_key(op_ab),
                        val: serde_json::to_string(&resv_ab_init).unwrap(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: worker_ext_meta_key("w1", url_w1),
                        val: serde_json::to_string(&ext_ab_init).unwrap(),
                    },
                ])
                .unwrap();

            let mut resv_ab_expected = resv_ab_init.clone();
            resv_ab_expected.state = "ABORTED".to_string();
            let tampered_ab_resv = AdmitOpReservation {
                admit_op_id: op_ab.to_string(),
                worker_id: "w2".to_string(),
                url: Some(url_w2.to_string()),
                expected_admit_gen: 99,
                router_run_id: "run-tamper-1".to_string(),
                state: "ABORTED".to_string(),
            };
            let err_ab_tamper = store
                .exec_atomic_ops(vec![
                    AtomicStoreOp::AbortReservationIfNoReceipt {
                        op_id: op_ab.to_string(),
                        aborted_reservation: resv_ab_expected,
                        clear_pending_run_id: Some("run-tamper-1".to_string()),
                        allow_absent_insert: false,
                    },
                    AtomicStoreOp::SetMeta {
                        key: admit_op_reservation_meta_key(op_ab),
                        val: serde_json::to_string(&tampered_ab_resv).unwrap(),
                    },
                ])
                .unwrap_err();
            assert!(
                err_ab_tamper.is_corrupt_contradictory_admission_state()
                    && err_ab_tamper
                        .message
                        .contains("admission_cas_batch_generic_meta_conflict"),
                "persistent={persistent}: expected admission_cas_batch_generic_meta_conflict, got {err_ab_tamper}"
            );
            // Whole batch MUST have rolled back cleanly!
            let after_ab = store.get_admit_reservation(op_ab).unwrap();
            assert_eq!(after_ab, resv_ab_init);
            assert_eq!(
                store
                    .get_worker_ext("w1", url_w1)
                    .unwrap()
                    .pending_admit_op
                    .as_deref(),
                Some(op_ab)
            );

            // 2) CommitAdmissionIfReserved followed by conflicting SetMeta altering receipt's
            //    committed_reg_epoch, coverage_rev, or coverage_snapshot MUST fail & roll back!
            let op_cm = "op-tamper-commit";
            let resv_cm_init = AdmitOpReservation {
                admit_op_id: op_cm.to_string(),
                worker_id: "w2".to_string(),
                url: Some(url_w2.to_string()),
                expected_admit_gen: 1,
                router_run_id: "run-tamper-1".to_string(),
                state: "RESERVED".to_string(),
            };
            let ext_cm_init = WorkerExtRecord {
                committed_registered: false,
                committed_reg_epoch: 0,
                coverage_rev: 1,
                pending_admit_op: Some(op_cm.to_string()),
                pending_admit_run_id: Some("run-tamper-1".to_string()),
                ..Default::default()
            };
            store
                .exec_atomic_ops(vec![
                    AtomicStoreOp::SetMeta {
                        key: admit_op_reservation_meta_key(op_cm),
                        val: serde_json::to_string(&resv_cm_init).unwrap(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: worker_ext_meta_key("w2", url_w2),
                        val: serde_json::to_string(&ext_cm_init).unwrap(),
                    },
                ])
                .unwrap();

            let mut resv_cm_expected = resv_cm_init.clone();
            resv_cm_expected.state = "COMMITTED".to_string();
            let rcpt_expected = AdmitCommitReceipt {
                admit_op_id: op_cm.to_string(),
                worker_id: "w2".to_string(),
                url: url_w2.to_string(),
                expected_admit_gen: 1,
                committed_reg_epoch: 5,
                coverage_rev: 3,
                router_run_id: "run-tamper-1".to_string(),
                coverage_snapshot: CoverageObligation {
                    worker_id: "w2".to_string(),
                    url: url_w2.to_string(),
                    is_eligible: true,
                    need_auth: true,
                    protected_tiers: vec![0.5],
                    had_confirmed_v2: true,
                },
            };
            let mut ext_cm_cleared = ext_cm_init.clone();
            ext_cm_cleared.committed_registered = true;
            ext_cm_cleared.committed_reg_epoch = 5;
            ext_cm_cleared.coverage_rev = 3;
            ext_cm_cleared.pending_admit_op = None;
            ext_cm_cleared.pending_admit_run_id = None;

            let mut tampered_rcpt = rcpt_expected.clone();
            tampered_rcpt.committed_reg_epoch = 999;
            tampered_rcpt.coverage_rev = 888;
            tampered_rcpt.coverage_snapshot.is_eligible = false;
            tampered_rcpt.coverage_snapshot.protected_tiers = vec![];

            let err_cm_tamper = store
                .exec_atomic_ops(vec![
                    AtomicStoreOp::SetMeta {
                        key: worker_ext_meta_key("w2", url_w2),
                        val: serde_json::to_string(&ext_cm_cleared).unwrap(),
                    },
                    AtomicStoreOp::CommitAdmissionIfReserved {
                        op_id: op_cm.to_string(),
                        committed_reservation: resv_cm_expected.clone(),
                        receipt: rcpt_expected.clone(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: admit_commit_receipt_meta_key(op_cm),
                        val: serde_json::to_string(&tampered_rcpt).unwrap(),
                    },
                ])
                .unwrap_err();
            assert!(
                err_cm_tamper.is_corrupt_contradictory_admission_state()
                    && err_cm_tamper
                        .message
                        .contains("admission_cas_batch_generic_meta_conflict"),
                "persistent={persistent}: expected admission_cas_batch_generic_meta_conflict, got {err_cm_tamper}"
            );
            // Whole batch MUST have rolled back cleanly!
            assert_eq!(store.get_admit_reservation(op_cm).unwrap(), resv_cm_init);
            assert!(store.get_admit_receipt(op_cm).is_none());
            assert_eq!(
                store
                    .get_worker_ext("w2", url_w2)
                    .unwrap()
                    .pending_admit_op
                    .as_deref(),
                Some(op_cm)
            );

            if persistent {
                let _ = store.clean_shutdown(true);
            }
        }
    }

    #[test]
    fn already_aborted_replay_fails_closed_on_contradictory_pending_ext_without_silent_repair() {
        let url = "http://127.0.0.1:41982";
        for persistent in [false, true] {
            let td = TempDir::new(if persistent {
                "aborted_vs_pending_sqlite"
            } else {
                "aborted_vs_pending_ephem"
            });
            let db_p = td.join("safety.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let store = if persistent {
                SafetyStoreHandle::open(Some(&db_s), false, false).unwrap()
            } else {
                SafetyStoreHandle::open(None, false, false).unwrap()
            };

            let op_id = "op-aborted-corrupt";
            let run_id = "run-match-1";
            let resv_ab = AdmitOpReservation {
                admit_op_id: op_id.to_string(),
                worker_id: "w1".to_string(),
                url: Some(url.to_string()),
                expected_admit_gen: 0,
                router_run_id: run_id.to_string(),
                state: "ABORTED".to_string(),
            };
            let ext_pending = WorkerExtRecord {
                committed_registered: false,
                committed_reg_epoch: 0,
                coverage_rev: 1,
                pending_admit_op: Some(op_id.to_string()),
                pending_admit_run_id: Some(run_id.to_string()),
                ..Default::default()
            };
            // Seed corrupt (receipt=F, reservation=ABORTED, pending=T) with MATCHING run_id!
            store
                .put_meta_blob(
                    &admit_op_reservation_meta_key(op_id),
                    &serde_json::to_string(&resv_ab).unwrap(),
                )
                .unwrap();
            store
                .put_meta_blob(
                    &worker_ext_meta_key("w1", url),
                    &serde_json::to_string(&ext_pending).unwrap(),
                )
                .unwrap();

            let err = store
                .exec_atomic_ops(vec![AtomicStoreOp::AbortReservationIfNoReceipt {
                    op_id: op_id.to_string(),
                    aborted_reservation: resv_ab.clone(),
                    clear_pending_run_id: Some(run_id.to_string()),
                    allow_absent_insert: false,
                }])
                .unwrap_err();
            assert!(
                err.is_corrupt_contradictory_admission_state()
                    && err.message.contains("aborted_vs_pending_ext"),
                "persistent={persistent}: expected aborted_vs_pending_ext fail-closed error, got {err}"
            );

            // Corrupt state MUST remain untouched (ZERO silent repair)!
            let ext_after = store.get_worker_ext("w1", url).unwrap();
            assert_eq!(ext_after.pending_admit_op.as_deref(), Some(op_id));
            assert_eq!(ext_after.pending_admit_run_id.as_deref(), Some(run_id));
            assert_eq!(store.get_admit_reservation(op_id).unwrap(), resv_ab);

            if persistent {
                let _ = store.clean_shutdown(true);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn pre_sqlite_open_leaf_swap_rejected_without_mutating_substituted_db_runtime_and_offline_repair()
    {
        let td = TempDir::new("pre_sqlite_open_leaf_swap");
        let db_target = td.join("target.db");
        let db_decoy_rt = td.join("decoy_rt.db");
        let db_decoy_rep = td.join("decoy_rep.db");
        let db_target_s = db_target.to_string_lossy().into_owned();
        let db_decoy_rt_s = db_decoy_rt.to_string_lossy().into_owned();
        let db_decoy_rep_s = db_decoy_rep.to_string_lossy().into_owned();

        // Initialize target DB and two distinct decoy SQLite DBs cleanly in DELETE mode.
        {
            let s = SafetyStoreHandle::open(Some(&db_target_s), false, false).unwrap();
            assert_eq!(s.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        {
            let s = SafetyStoreHandle::open(Some(&db_decoy_rt_s), false, false).unwrap();
            s.put_meta_blob("decoy_marker_v1", "runtime_decoy").unwrap();
            assert_eq!(s.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        {
            let s = SafetyStoreHandle::open(Some(&db_decoy_rep_s), false, false).unwrap();
            // Seed a repairable orphan_pending_admit_op on decoy_rep so any accidental offline
            // repair transaction would visibly mutate decoy_rep!
            let orphan_ext = WorkerExtRecord {
                committed_registered: false,
                committed_reg_epoch: 0,
                coverage_rev: 1,
                pending_admit_op: Some("op-decoy-orphan".to_string()),
                pending_admit_run_id: Some("prior-decoy-run".to_string()),
                ..Default::default()
            };
            s.put_meta_blob(
                &worker_ext_meta_key("w_decoy", "http://127.0.0.1:41983"),
                &serde_json::to_string(&orphan_ext).unwrap(),
            )
            .unwrap();
            assert_eq!(s.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }

        // Give decoys distinct permissions (0o640) so we also verify even chmod 0600 NEVER runs!
        fs::set_permissions(&db_decoy_rt, fs::Permissions::from_mode(0o640)).unwrap();
        fs::set_permissions(&db_decoy_rep, fs::Permissions::from_mode(0o640)).unwrap();
        let canon_target = fs::canonicalize(&db_target).unwrap();

        // 1) Runtime open: swap DB leaf right between Step A (verify_fd) and Step B (sqlite3_open_v2).
        let decoy_rt_bytes_before = fs::read(&db_decoy_rt).unwrap();
        let decoy_rt_mtime_before = fs::metadata(&db_decoy_rt).unwrap().modified().unwrap();
        let decoy_rt_for_hook = db_decoy_rt.clone();
        set_pre_sqlite_open_test_hook(canon_target.clone(), move |p| {
            fs::rename(&decoy_rt_for_hook, p).unwrap();
        });
        let rt_err = match SafetyStoreHandle::open(Some(&db_target_s), false, false) {
            Ok(_) => panic!("expected runtime open to reject pre-sqlite3_open_v2 leaf swap"),
            Err(e) => e,
        };
        clear_pre_sqlite_open_test_hook(&canon_target);
        assert!(
            rt_err
                .message
                .contains("replaced between verification and SQLite open"),
            "runtime open MUST reject pre-sqlite3_open_v2 leaf swap, got: {rt_err}"
        );
        assert_eq!(
            fs::read(&canon_target).unwrap(),
            decoy_rt_bytes_before,
            "substituted DB bytes MUST remain completely unmodified after rejected runtime open"
        );
        assert_eq!(
            fs::metadata(&canon_target).unwrap().modified().unwrap(),
            decoy_rt_mtime_before,
            "substituted DB mtime MUST remain unchanged after rejected runtime open"
        );
        assert_eq!(
            fs::metadata(&canon_target).unwrap().mode() & 0o777,
            0o640,
            "substituted DB permissions MUST remain untouched after rejected runtime open"
        );

        // 2) Offline repair: swap DB leaf right between Step A (verify_fd) and Step B (sqlite3_open_v2).
        let decoy_rep_bytes_before = fs::read(&db_decoy_rep).unwrap();
        let decoy_rep_mtime_before = fs::metadata(&db_decoy_rep).unwrap().modified().unwrap();
        let decoy_rep_for_hook = db_decoy_rep.clone();
        set_pre_sqlite_open_test_hook(canon_target.clone(), move |p| {
            fs::rename(&decoy_rep_for_hook, p).unwrap();
        });
        let rep_err =
            SafetyStoreHandle::repair_contradictory_admissions_offline(&db_target_s).unwrap_err();
        clear_pre_sqlite_open_test_hook(&canon_target);
        assert!(
            rep_err
                .message
                .contains("replaced between verification and SQLite open"),
            "offline repair MUST reject pre-sqlite3_open_v2 leaf swap, got: {rep_err}"
        );
        assert_eq!(
            fs::read(&canon_target).unwrap(),
            decoy_rep_bytes_before,
            "substituted DB bytes MUST remain completely unmodified after rejected offline repair"
        );
        assert_eq!(
            fs::metadata(&canon_target).unwrap().modified().unwrap(),
            decoy_rep_mtime_before,
            "substituted DB mtime MUST remain unchanged after rejected offline repair"
        );
        assert_eq!(
            fs::metadata(&canon_target).unwrap().mode() & 0o777,
            0o640,
            "substituted DB permissions MUST remain untouched after rejected offline repair"
        );
        // The decoy's repairable orphan_pending_admit_op MUST still be untouched!
        let violations = inspect_admission_state_violations(&db_target_s).unwrap();
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].violation, "orphan_pending_admit_op");
        assert_eq!(violations[0].op_id, "op-decoy-orphan");
    }

    #[cfg(unix)]
    #[test]
    fn aba_substitution_and_restoration_rejected_without_mutating_substituted_db_runtime_and_offline_repair()
    {
        let td = TempDir::new("aba_sqlite_open");
        let db_target = td.join("target.db");
        let db_decoy_rt = td.join("decoy_rt.db");
        let db_decoy_rep = td.join("decoy_rep.db");
        let db_saved_a = td.join("saved_a.db");
        let db_target_s = db_target.to_string_lossy().into_owned();
        let db_decoy_rt_s = db_decoy_rt.to_string_lossy().into_owned();
        let db_decoy_rep_s = db_decoy_rep.to_string_lossy().into_owned();

        {
            let s = SafetyStoreHandle::open(Some(&db_target_s), false, false).unwrap();
            assert_eq!(s.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        {
            let s = SafetyStoreHandle::open(Some(&db_decoy_rt_s), false, false).unwrap();
            s.put_meta_blob("decoy_marker_v1", "aba_runtime_decoy")
                .unwrap();
            assert_eq!(s.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        {
            let s = SafetyStoreHandle::open(Some(&db_decoy_rep_s), false, false).unwrap();
            let orphan_ext = WorkerExtRecord {
                committed_registered: false,
                committed_reg_epoch: 0,
                coverage_rev: 1,
                pending_admit_op: Some("op-aba-decoy-orphan".to_string()),
                pending_admit_run_id: Some("prior-aba-decoy-run".to_string()),
                ..Default::default()
            };
            s.put_meta_blob(
                &worker_ext_meta_key("w_aba_decoy", "http://127.0.0.1:41984"),
                &serde_json::to_string(&orphan_ext).unwrap(),
            )
            .unwrap();
            assert_eq!(s.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }

        fs::set_permissions(&db_decoy_rt, fs::Permissions::from_mode(0o640)).unwrap();
        fs::set_permissions(&db_decoy_rep, fs::Permissions::from_mode(0o640)).unwrap();
        let canon_target = fs::canonicalize(&db_target).unwrap();
        let canon_dir = canon_target.parent().unwrap().to_path_buf();
        let canon_saved_a = canon_dir.join(db_saved_a.file_name().unwrap());
        let canon_decoy_rt = fs::canonicalize(&db_decoy_rt).unwrap();
        let canon_decoy_rep = fs::canonicalize(&db_decoy_rep).unwrap();

        // 1) Runtime open ABA + concurrent matching descriptor to inode A:
        //    swap A -> B AND open a fresh concurrent File descriptor pointing to inode A right
        //    before sqlite3_open_v2, then restore B -> A after sqlite3_open_v2 returns!
        let decoy_rt_bytes_before = fs::read(&canon_decoy_rt).unwrap();
        let decoy_rt_mtime_before = fs::metadata(&canon_decoy_rt).unwrap().modified().unwrap();
        let rt_decoy_pre = canon_decoy_rt.clone();
        let rt_saved_pre = canon_saved_a.clone();
        let rt_concurrent_fd: Arc<Mutex<Option<File>>> = Arc::new(Mutex::new(None));
        let rt_concurrent_fd_hook = Arc::clone(&rt_concurrent_fd);
        set_pre_sqlite_open_test_hook(canon_target.clone(), move |p| {
            fs::rename(p, &rt_saved_pre).unwrap();
            *rt_concurrent_fd_hook.lock().unwrap() = Some(File::open(&rt_saved_pre).unwrap());
            fs::rename(&rt_decoy_pre, p).unwrap();
        });
        let rt_decoy_post = canon_decoy_rt.clone();
        let rt_saved_post = canon_saved_a.clone();
        set_after_sqlite_open_before_verify_test_hook(canon_target.clone(), move |p| {
            fs::rename(p, &rt_decoy_post).unwrap();
            fs::rename(&rt_saved_post, p).unwrap();
        });
        let rt_err = match SafetyStoreHandle::open(Some(&db_target_s), false, false) {
            Ok(_) => panic!("expected runtime open to reject ABA substitution-and-restoration"),
            Err(e) => e,
        };
        clear_pre_sqlite_open_test_hook(&canon_target);
        clear_after_sqlite_open_before_verify_test_hook(&canon_target);
        assert!(
            rt_concurrent_fd.lock().unwrap().take().is_some(),
            "expected concurrent matching descriptor for inode A to be held across sqlite3_open_v2"
        );
        assert!(
            rt_err
                .message
                .contains("descriptor-level fd verification"),
            "runtime open MUST catch ABA swap via descriptor-level fd verification even with a concurrent matching descriptor, got: {rt_err}"
        );
        assert_eq!(
            fs::read(&canon_decoy_rt).unwrap(),
            decoy_rt_bytes_before,
            "ABA substituted DB B bytes MUST remain byte-for-byte identical after runtime reject"
        );
        assert_eq!(
            fs::metadata(&canon_decoy_rt).unwrap().modified().unwrap(),
            decoy_rt_mtime_before,
            "ABA substituted DB B mtime MUST remain unchanged after runtime reject"
        );
        assert_eq!(
            fs::metadata(&canon_decoy_rt).unwrap().mode() & 0o777,
            0o640,
            "ABA substituted DB B permissions MUST remain untouched after runtime reject"
        );

        // 2) Offline repair ABA + concurrent matching descriptor to inode A:
        //    swap A -> B_rep AND open a concurrent descriptor to inode A before open,
        //    then restore B_rep -> A right after sqlite3_open_v2 returns!
        let decoy_rep_bytes_before = fs::read(&canon_decoy_rep).unwrap();
        let decoy_rep_mtime_before = fs::metadata(&canon_decoy_rep).unwrap().modified().unwrap();
        let rep_decoy_pre = canon_decoy_rep.clone();
        let rep_saved_pre = canon_saved_a.clone();
        let rep_concurrent_fd: Arc<Mutex<Option<File>>> = Arc::new(Mutex::new(None));
        let rep_concurrent_fd_hook = Arc::clone(&rep_concurrent_fd);
        set_pre_sqlite_open_test_hook(canon_target.clone(), move |p| {
            fs::rename(p, &rep_saved_pre).unwrap();
            *rep_concurrent_fd_hook.lock().unwrap() = Some(File::open(&rep_saved_pre).unwrap());
            fs::rename(&rep_decoy_pre, p).unwrap();
        });
        let rep_decoy_post = canon_decoy_rep.clone();
        let rep_saved_post = canon_saved_a.clone();
        set_after_sqlite_open_before_verify_test_hook(canon_target.clone(), move |p| {
            fs::rename(p, &rep_decoy_post).unwrap();
            fs::rename(&rep_saved_post, p).unwrap();
        });
        let rep_err =
            SafetyStoreHandle::repair_contradictory_admissions_offline(&db_target_s).unwrap_err();
        clear_pre_sqlite_open_test_hook(&canon_target);
        clear_after_sqlite_open_before_verify_test_hook(&canon_target);
        assert!(
            rep_concurrent_fd.lock().unwrap().take().is_some(),
            "expected concurrent matching descriptor for inode A to be held across offline repair open"
        );
        assert!(
            rep_err
                .message
                .contains("descriptor-level fd verification"),
            "offline repair MUST catch ABA swap via descriptor-level fd verification even with a concurrent matching descriptor, got: {rep_err}"
        );
        assert_eq!(
            fs::read(&canon_decoy_rep).unwrap(),
            decoy_rep_bytes_before,
            "ABA substituted DB B_rep bytes MUST remain byte-for-byte identical after repair reject"
        );
        assert_eq!(
            fs::metadata(&canon_decoy_rep).unwrap().modified().unwrap(),
            decoy_rep_mtime_before,
            "ABA substituted DB B_rep mtime MUST remain unchanged after repair reject"
        );
        assert_eq!(
            fs::metadata(&canon_decoy_rep).unwrap().mode() & 0o777,
            0o640,
            "ABA substituted DB B_rep permissions MUST remain untouched after repair reject"
        );
        let violations = inspect_admission_state_violations(&db_decoy_rep_s).unwrap();
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].violation, "orphan_pending_admit_op");
        assert_eq!(violations[0].op_id, "op-aba-decoy-orphan");
    }

    #[cfg(unix)]
    #[test]
    fn exclusive_fresh_creation_race_rejected_without_mutating_intervening_file() {
        let td = TempDir::new("exclusive_fresh_create_race");
        let canon_dir = fs::canonicalize(&td.path).unwrap();
        let db_target = canon_dir.join("fresh.db");
        let intervening = canon_dir.join("intervening.bin");
        let payload = b"intervening-non-sqlite-file-must-never-be-touched";
        fs::write(&intervening, payload).unwrap();
        fs::set_permissions(&intervening, fs::Permissions::from_mode(0o640)).unwrap();
        let mtime_before = fs::metadata(&intervening).unwrap().modified().unwrap();

        let intervening_for_hook = intervening.clone();
        set_before_exclusive_create_test_hook(db_target.clone(), move |p| {
            fs::rename(&intervening_for_hook, p).unwrap();
        });
        let db_target_s = db_target.to_string_lossy().into_owned();
        let err = match SafetyStoreHandle::open(Some(&db_target_s), false, false) {
            Ok(_) => panic!("expected fresh-creation EEXIST race to fail closed"),
            Err(e) => e,
        };
        clear_before_exclusive_create_test_hook(&db_target);
        assert!(
            err.message
                .contains("exclusive fresh database creation failed"),
            "expected exclusive fresh creation failure, got: {err}"
        );
        assert_eq!(
            fs::read(&db_target).unwrap(),
            payload,
            "intervening file bytes MUST remain untouched on EEXIST fail-closed"
        );
        assert_eq!(
            fs::metadata(&db_target).unwrap().modified().unwrap(),
            mtime_before,
            "intervening file mtime MUST remain untouched on EEXIST fail-closed"
        );
        assert_eq!(
            fs::metadata(&db_target).unwrap().mode() & 0o777,
            0o640,
            "intervening file permissions MUST remain untouched on EEXIST fail-closed"
        );
    }

    #[test]
    fn pre_cas_generic_meta_ops_cannot_defeat_admission_cas_both_backends() {
        let url_w1 = "http://127.0.0.1:41985";
        for persistent in [false, true] {
            let td = TempDir::new(if persistent {
                "pre_cas_defeat_sqlite"
            } else {
                "pre_cas_defeat_ephem"
            });
            let db_p = td.join("safety.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let store = if persistent {
                SafetyStoreHandle::open(Some(&db_s), false, false).unwrap()
            } else {
                SafetyStoreHandle::open(None, false, false).unwrap()
            };

            // 1) Seed an existing ABORTED reservation -> batch with
            //    [SetMeta(admit_resv, RESERVED), CommitAdmissionIfReserved] MUST fail closed
            //    and keep ABORTED untouched with ZERO receipt!
            let op_ab = "op-pre-cas-aborted";
            let resv_ab = AdmitOpReservation {
                admit_op_id: op_ab.to_string(),
                worker_id: "w1".to_string(),
                url: Some(url_w1.to_string()),
                expected_admit_gen: 0,
                router_run_id: "run-precas-1".to_string(),
                state: "ABORTED".to_string(),
            };
            store
                .put_meta_blob(
                    &admit_op_reservation_meta_key(op_ab),
                    &serde_json::to_string(&resv_ab).unwrap(),
                )
                .unwrap();

            let mut resv_spoof_reserved = resv_ab.clone();
            resv_spoof_reserved.state = "RESERVED".to_string();
            let mut resv_committed = resv_ab.clone();
            resv_committed.state = "COMMITTED".to_string();
            let rcpt_commit = AdmitCommitReceipt {
                admit_op_id: op_ab.to_string(),
                worker_id: "w1".to_string(),
                url: url_w1.to_string(),
                expected_admit_gen: 0,
                committed_reg_epoch: 1,
                coverage_rev: 1,
                router_run_id: "run-precas-1".to_string(),
                coverage_snapshot: CoverageObligation {
                    worker_id: "w1".to_string(),
                    url: url_w1.to_string(),
                    is_eligible: true,
                    need_auth: false,
                    protected_tiers: vec![],
                    had_confirmed_v2: false,
                },
            };
            let err_commit = store
                .exec_atomic_ops(vec![
                    AtomicStoreOp::SetMeta {
                        key: admit_op_reservation_meta_key(op_ab),
                        val: serde_json::to_string(&resv_spoof_reserved).unwrap(),
                    },
                    AtomicStoreOp::CommitAdmissionIfReserved {
                        op_id: op_ab.to_string(),
                        committed_reservation: resv_committed,
                        receipt: rcpt_commit,
                    },
                ])
                .unwrap_err();
            assert!(
                err_commit.is_corrupt_contradictory_admission_state()
                    && err_commit
                        .message
                        .contains("admission_cas_batch_generic_meta_conflict"),
                "persistent={persistent}: expected admission_cas_batch_generic_meta_conflict, got {err_commit}"
            );
            assert_eq!(store.get_admit_reservation(op_ab).unwrap(), resv_ab);
            assert!(store.get_admit_receipt(op_ab).is_none());

            // 2) Seed an existing COMMITTED reservation + receipt -> batch with
            //    [DeleteMeta(admit_rcpt), DeleteMeta(admit_resv), AbortReservationIfNoReceipt]
            //    MUST fail closed and preserve BOTH receipt & COMMITTED reservation!
            let op_cm = "op-pre-cas-committed";
            let resv_cm = AdmitOpReservation {
                admit_op_id: op_cm.to_string(),
                worker_id: "w1".to_string(),
                url: Some(url_w1.to_string()),
                expected_admit_gen: 1,
                router_run_id: "run-precas-1".to_string(),
                state: "COMMITTED".to_string(),
            };
            let rcpt_cm = AdmitCommitReceipt {
                admit_op_id: op_cm.to_string(),
                worker_id: "w1".to_string(),
                url: url_w1.to_string(),
                expected_admit_gen: 1,
                committed_reg_epoch: 2,
                coverage_rev: 1,
                router_run_id: "run-precas-1".to_string(),
                coverage_snapshot: CoverageObligation {
                    worker_id: "w1".to_string(),
                    url: url_w1.to_string(),
                    is_eligible: true,
                    need_auth: false,
                    protected_tiers: vec![],
                    had_confirmed_v2: false,
                },
            };
            store
                .exec_atomic_ops(vec![
                    AtomicStoreOp::SetMeta {
                        key: admit_op_reservation_meta_key(op_cm),
                        val: serde_json::to_string(&resv_cm).unwrap(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: admit_commit_receipt_meta_key(op_cm),
                        val: serde_json::to_string(&rcpt_cm).unwrap(),
                    },
                ])
                .unwrap();
            let mut resv_cm_ab = resv_cm.clone();
            resv_cm_ab.state = "ABORTED".to_string();
            let err_abort = store
                .exec_atomic_ops(vec![
                    AtomicStoreOp::DeleteMeta {
                        key: admit_commit_receipt_meta_key(op_cm),
                    },
                    AtomicStoreOp::DeleteMeta {
                        key: admit_op_reservation_meta_key(op_cm),
                    },
                    AtomicStoreOp::AbortReservationIfNoReceipt {
                        op_id: op_cm.to_string(),
                        aborted_reservation: resv_cm_ab,
                        clear_pending_run_id: Some("run-precas-1".to_string()),
                        allow_absent_insert: true,
                    },
                ])
                .unwrap_err();
            assert!(
                err_abort.is_corrupt_contradictory_admission_state()
                    && err_abort
                        .message
                        .contains("admission_cas_batch_generic_meta_conflict"),
                "persistent={persistent}: expected admission_cas_batch_generic_meta_conflict, got {err_abort}"
            );
            assert_eq!(store.get_admit_reservation(op_cm).unwrap(), resv_cm);
            assert_eq!(store.get_admit_receipt(op_cm).unwrap(), rcpt_cm);

            if persistent {
                let _ = store.clean_shutdown(true);
            }
        }
    }

    #[test]
    fn delete_then_restore_cache_publication_parity_both_backends() {
        let url_w1 = "http://127.0.0.1:41987";
        for persistent in [false, true] {
            let td = TempDir::new(if persistent {
                "del_restore_cache_sqlite"
            } else {
                "del_restore_cache_ephem"
            });
            let db_p = td.join("safety.db");
            let db_s = db_p.to_string_lossy().into_owned();
            let store = if persistent {
                SafetyStoreHandle::open(Some(&db_s), false, false).unwrap()
            } else {
                SafetyStoreHandle::open(None, false, false).unwrap()
            };

            let op_id = "op-del-restore-1";
            let resv_key = admit_op_reservation_meta_key(op_id);
            let rcpt_key = admit_commit_receipt_meta_key(op_id);
            let wext_key = worker_ext_meta_key("w1", url_w1);
            let drop_key = admit_op_reservation_meta_key("op-set-then-del");

            let resv_old = AdmitOpReservation {
                admit_op_id: op_id.to_string(),
                worker_id: "w1".to_string(),
                url: Some(url_w1.to_string()),
                expected_admit_gen: 0,
                router_run_id: "run-order-1".to_string(),
                state: "RESERVED".to_string(),
            };
            let resv_new = AdmitOpReservation {
                state: "COMMITTED".to_string(),
                ..resv_old.clone()
            };
            let rcpt_old = AdmitCommitReceipt {
                admit_op_id: op_id.to_string(),
                worker_id: "w1".to_string(),
                url: url_w1.to_string(),
                expected_admit_gen: 0,
                committed_reg_epoch: 1,
                coverage_rev: 1,
                router_run_id: "run-order-1".to_string(),
                coverage_snapshot: CoverageObligation {
                    worker_id: "w1".to_string(),
                    url: url_w1.to_string(),
                    is_eligible: false,
                    need_auth: false,
                    protected_tiers: vec![],
                    had_confirmed_v2: false,
                },
            };
            let rcpt_new = AdmitCommitReceipt {
                committed_reg_epoch: 2,
                coverage_rev: 2,
                ..rcpt_old.clone()
            };
            let wext_old = WorkerExtRecord {
                committed_registered: true,
                committed_reg_epoch: 1,
                coverage_rev: 1,
                ..Default::default()
            };
            let wext_new = WorkerExtRecord {
                committed_registered: true,
                committed_reg_epoch: 2,
                coverage_rev: 2,
                ..Default::default()
            };

            // Seed initial values.
            store
                .exec_atomic_ops(vec![
                    AtomicStoreOp::SetMeta {
                        key: resv_key.clone(),
                        val: serde_json::to_string(&resv_old).unwrap(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: rcpt_key.clone(),
                        val: serde_json::to_string(&rcpt_old).unwrap(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: wext_key.clone(),
                        val: serde_json::to_string(&wext_old).unwrap(),
                    },
                ])
                .unwrap();

            // Single atomic batch: DeleteMeta(k) THEN SetMeta(k, v_new), plus SetMeta(drop) THEN DeleteMeta(drop).
            store
                .exec_atomic_ops(vec![
                    AtomicStoreOp::DeleteMeta {
                        key: resv_key.clone(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: resv_key.clone(),
                        val: serde_json::to_string(&resv_new).unwrap(),
                    },
                    AtomicStoreOp::DeleteMeta {
                        key: rcpt_key.clone(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: rcpt_key.clone(),
                        val: serde_json::to_string(&rcpt_new).unwrap(),
                    },
                    AtomicStoreOp::DeleteMeta {
                        key: wext_key.clone(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: wext_key.clone(),
                        val: serde_json::to_string(&wext_new).unwrap(),
                    },
                    AtomicStoreOp::SetMeta {
                        key: drop_key.clone(),
                        val: serde_json::to_string(&resv_old).unwrap(),
                    },
                    AtomicStoreOp::DeleteMeta {
                        key: drop_key.clone(),
                    },
                ])
                .unwrap();

            // Cached getters MUST observe last-operation-wins identically on BOTH SQLite and ephemeral!
            assert_eq!(store.get_admit_reservation(op_id), Some(resv_new.clone()));
            assert_eq!(store.get_admit_receipt(op_id), Some(rcpt_new.clone()));
            assert_eq!(store.get_worker_ext("w1", url_w1), Some(wext_new.clone()));
            assert!(store.get_meta_blob(&drop_key).is_none());

            if persistent {
                assert_eq!(
                    store.clean_shutdown(true),
                    CleanShutdownOutcome::CleanedZero
                );
                let reopened = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
                assert_eq!(reopened.get_admit_reservation(op_id), Some(resv_new));
                assert_eq!(reopened.get_admit_receipt(op_id), Some(rcpt_new));
                assert_eq!(reopened.get_worker_ext("w1", url_w1), Some(wext_new));
                assert!(reopened.get_meta_blob(&drop_key).is_none());
                let _ = reopened.clean_shutdown(true);
            }
        }
    }

    #[test]
    fn ephemeral_cached_named_commit_snapshot_runs_all_runs_16_state_audit() {
        let url_w1 = "http://127.0.0.1:41988";
        let store = SafetyStoreHandle::open(None, false, false).unwrap();
        let op_id = "op-eph-audit";
        let resv_ab = AdmitOpReservation {
            admit_op_id: op_id.to_string(),
            worker_id: "w1".to_string(),
            url: Some(url_w1.to_string()),
            expected_admit_gen: 0,
            router_run_id: "run-cur-1".to_string(),
            state: "ABORTED".to_string(),
        };
        store
            .put_meta_blob(
                &admit_op_reservation_meta_key(op_id),
                &serde_json::to_string(&resv_ab).unwrap(),
            )
            .unwrap();

        for pending_run in ["run-cur-1", "run-other-prior"] {
            let ext_pending = WorkerExtRecord {
                committed_registered: false,
                committed_reg_epoch: 0,
                coverage_rev: 1,
                pending_admit_op: Some(op_id.to_string()),
                pending_admit_run_id: Some(pending_run.to_string()),
                ..Default::default()
            };
            store
                .put_meta_blob(
                    &worker_ext_meta_key("w1", url_w1),
                    &serde_json::to_string(&ext_pending).unwrap(),
                )
                .unwrap();
            let err = store
                .cached_named_commit_snapshot("w1", Some(url_w1), Some(url_w1), None, op_id)
                .unwrap_err();
            assert!(
                err.is_corrupt_contradictory_admission_state()
                    && err.message.contains("aborted_vs_pending_ext"),
                "pending_run={pending_run}: ephemeral snapshot MUST fail closed with aborted_vs_pending_ext, got {err}"
            );
        }
    }

    #[cfg(unix)]
    fn create_crashed_sqlite_db_with_hot_rollback_journal(
        dir: &Path,
        prefix: &str,
    ) -> (PathBuf, PathBuf, Vec<u8>, Vec<u8>) {
        let td_seed = TempDir::new(&format!("hot_seed_{prefix}"));
        let seed_db = td_seed.join(&format!("{prefix}_seed.db"));
        let seed_db_s = seed_db.to_string_lossy().into_owned();
        {
            let s = SafetyStoreHandle::open(Some(&seed_db_s), false, false).unwrap();
            s.put_meta_blob("hot_journal_marker_v1", "committed_original")
                .unwrap();
            assert_eq!(s.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        let seed_journal = PathBuf::from(format!("{}-journal", seed_db.display()));
        let (db_bytes, journal_bytes) = {
            let mut conn = SqliteConn::open_existing_rw(&seed_db).unwrap();
            conn.exec("PRAGMA cache_size = 1").unwrap();
            conn.begin_immediate().unwrap();
            let pad = "X".repeat(4096);
            for i in 0..20 {
                conn.set_meta(&format!("hot_pad_{i}"), &pad).unwrap();
            }
            conn.set_meta("hot_journal_marker_v1", "uncommitted_dirty")
                .unwrap();
            assert!(
                seed_journal.exists(),
                "expected SQLite to materialize real hot rollback journal at {}",
                seed_journal.display()
            );
            let db_snap = fs::read(&seed_db).unwrap();
            let j_snap = fs::read(&seed_journal).unwrap();
            assert!(
                j_snap.starts_with(&[0xd9, 0xd5, 0x05, 0xf9, 0x20, 0xa1, 0x63, 0xd7]),
                "hot rollback journal must start with SQLite rollback journal magic"
            );
            conn.rollback().unwrap();
            (db_snap, j_snap)
        };
        drop(td_seed);

        let crashed_db = dir.join(format!("{prefix}.db"));
        let crashed_journal = PathBuf::from(format!("{}-journal", crashed_db.display()));
        fs::write(&crashed_db, &db_bytes).unwrap();
        fs::write(&crashed_journal, &journal_bytes).unwrap();
        fs::set_permissions(&crashed_db, fs::Permissions::from_mode(0o640)).unwrap();
        fs::set_permissions(&crashed_journal, fs::Permissions::from_mode(0o640)).unwrap();
        (crashed_db, crashed_journal, db_bytes, journal_bytes)
    }

    #[cfg(unix)]
    #[test]
    fn hot_rollback_journal_substituted_db_rejected_without_recovery_runtime_and_offline_repair() {
        let td_target = TempDir::new("hot_journal_target");
        let td_decoy = TempDir::new("hot_journal_decoy");
        let db_target = td_target.join("target.db");
        let db_target_s = db_target.to_string_lossy().into_owned();
        {
            let s = SafetyStoreHandle::open(Some(&db_target_s), false, false).unwrap();
            assert_eq!(s.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }
        let canon_target = fs::canonicalize(&db_target).unwrap();
        let target_journal = PathBuf::from(format!("{}-journal", canon_target.display()));
        let saved_a = td_decoy.join("saved_a.db");

        // 1) Runtime open: swap A -> B (with real hot rollback journal) right before sqlite3_open_v2.
        let (decoy_rt_db, decoy_rt_journal, rt_db_bytes, rt_journal_bytes) =
            create_crashed_sqlite_db_with_hot_rollback_journal(&td_decoy.path, "decoy_rt_hot");
        let rt_db_for_hook = decoy_rt_db.clone();
        let rt_j_for_hook = decoy_rt_journal.clone();
        let rt_saved_a = saved_a.clone();
        let rt_target_j = target_journal.clone();
        set_pre_sqlite_open_test_hook(canon_target.clone(), move |p| {
            fs::rename(p, &rt_saved_a).unwrap();
            fs::rename(&rt_db_for_hook, p).unwrap();
            fs::rename(&rt_j_for_hook, &rt_target_j).unwrap();
        });
        let rt_err = match SafetyStoreHandle::open(Some(&db_target_s), false, false) {
            Ok(_) => panic!("expected runtime open to reject substituted DB with hot rollback journal"),
            Err(e) => e,
        };
        clear_pre_sqlite_open_test_hook(&canon_target);
        assert!(
            rt_err
                .message
                .contains("replaced between verification and SQLite open")
                && rt_err
                    .message
                    .contains("descriptor-level fd verification"),
            "runtime open MUST reject swapped hot-journal DB inside VFS open before pager recovery, got: {rt_err}"
        );
        assert!(
            target_journal.exists(),
            "hot rollback journal MUST still exist (SQLite pager recovery MUST NOT have run!)"
        );
        assert_eq!(
            fs::read(&target_journal).unwrap(),
            rt_journal_bytes,
            "hot rollback journal bytes MUST remain 100% unchanged after rejected runtime open"
        );
        assert_eq!(
            fs::read(&canon_target).unwrap(),
            rt_db_bytes,
            "substituted DB bytes MUST remain 100% unchanged after rejected runtime open"
        );
        assert_eq!(
            fs::metadata(&canon_target).unwrap().mode() & 0o777,
            0o640,
            "substituted DB permissions MUST remain untouched after rejected runtime open"
        );

        // Cleanly restore target A and remove swapped B + hot journal before offline repair test.
        fs::rename(&canon_target, &decoy_rt_db).unwrap();
        fs::rename(&target_journal, &decoy_rt_journal).unwrap();
        fs::rename(&saved_a, &canon_target).unwrap();

        // 2) Offline repair: swap A -> B_rep (with real hot rollback journal) right before sqlite3_open_v2.
        let (decoy_rep_db, decoy_rep_journal, rep_db_bytes, rep_journal_bytes) =
            create_crashed_sqlite_db_with_hot_rollback_journal(&td_decoy.path, "decoy_rep_hot");
        let rep_db_for_hook = decoy_rep_db.clone();
        let rep_j_for_hook = decoy_rep_journal.clone();
        let rep_saved_a = saved_a.clone();
        let rep_target_j = target_journal.clone();
        set_pre_sqlite_open_test_hook(canon_target.clone(), move |p| {
            fs::rename(p, &rep_saved_a).unwrap();
            fs::rename(&rep_db_for_hook, p).unwrap();
            fs::rename(&rep_j_for_hook, &rep_target_j).unwrap();
        });
        let rep_err =
            SafetyStoreHandle::repair_contradictory_admissions_offline(&db_target_s).unwrap_err();
        clear_pre_sqlite_open_test_hook(&canon_target);
        assert!(
            rep_err
                .message
                .contains("replaced between verification and SQLite open")
                && rep_err
                    .message
                    .contains("descriptor-level fd verification"),
            "offline repair MUST reject swapped hot-journal DB inside VFS open before pager recovery, got: {rep_err}"
        );
        assert!(
            target_journal.exists(),
            "hot rollback journal MUST still exist after rejected offline repair"
        );
        assert_eq!(
            fs::read(&target_journal).unwrap(),
            rep_journal_bytes,
            "hot rollback journal bytes MUST remain 100% unchanged after rejected offline repair"
        );
        assert_eq!(
            fs::read(&canon_target).unwrap(),
            rep_db_bytes,
            "substituted DB bytes MUST remain 100% unchanged after rejected offline repair"
        );
        assert_eq!(
            fs::metadata(&canon_target).unwrap().mode() & 0o777,
            0o640,
            "substituted DB permissions MUST remain untouched after rejected offline repair"
        );
    }

    #[cfg(unix)]
    #[test]
    fn init_fresh_publication_eexist_race_rejected_without_touching_intervening_db() {
        let td = TempDir::new("init_fresh_pub_eexist_race");
        let td_staging = TempDir::new("init_fresh_pub_eexist_staging");
        let canon_dir = fs::canonicalize(&td.path).unwrap();
        let db_target = canon_dir.join("router-state.db");
        let db_target_s = db_target.to_string_lossy().into_owned();

        let intervening_src = td_staging.join("intervening.db");
        let sentinel = b"intervening-sentinel-bytes-must-not-be-opened-or-chmodded";
        fs::write(&intervening_src, sentinel).unwrap();
        fs::set_permissions(&intervening_src, fs::Permissions::from_mode(0o644)).unwrap();
        let mtime_before = fs::metadata(&intervening_src).unwrap().modified().unwrap();

        let intervening_for_hook = intervening_src.clone();
        set_before_fresh_init_hardlink_test_hook(db_target.clone(), move |p| {
            fs::rename(&intervening_for_hook, p).unwrap();
        });
        let err = init_safety_store_create_fresh(&db_target_s, "op-pub-race-1").unwrap_err();
        clear_before_fresh_init_hardlink_test_hook(&db_target);

        assert!(
            err.message
                .contains("fresh_init_publication_race_already_exists"),
            "expected fresh_init_publication_race_already_exists fail-closed error, got: {err}"
        );
        assert_eq!(
            fs::read(&db_target).unwrap(),
            sentinel,
            "intervening file bytes MUST remain 100% unchanged after rejected hard_link EEXIST"
        );
        assert_eq!(
            fs::metadata(&db_target).unwrap().mode() & 0o777,
            0o644,
            "intervening file permissions (0o644) MUST remain 100% unchanged"
        );
        assert_eq!(
            fs::metadata(&db_target).unwrap().modified().unwrap(),
            mtime_before,
            "intervening file mtime MUST remain 100% unchanged"
        );
        let tmp_p = canon_dir.join("router-state.db.init.op-pub-race-1.tmp");
        assert!(
            !tmp_p.exists(),
            "staged init temp file MUST be cleaned up after EEXIST publication race"
        );
    }

    #[cfg(unix)]
    #[test]
    fn read_write_open_rejects_sqlite_readonly_fallback_without_chmod() {
        use std::os::unix::fs::PermissionsExt;

        let td = TempDir::new("rw_rejects_ro_fallback");
        let db = td.join("router-state.db");
        let db_s = db.to_string_lossy().into_owned();
        {
            let s = SafetyStoreHandle::open(Some(&db_s), false, false).unwrap();
            s.put_meta_blob("ro_fallback_marker", "orig").unwrap();
            assert_eq!(s.clean_shutdown(true), CleanShutdownOutcome::CleanedZero);
        }

        // Case 1 (works under both root and non-root): arm the thread-local O_RDWR EACCES fault
        // INSIDE the SQLite worker thread via set_pre_sqlite_open_test_hook so SQLite attempts
        // its O_RDONLY fallback retry on the expected inode and verify it was consumed + rejected.
        fs::set_permissions(&db, fs::Permissions::from_mode(0o640)).unwrap();
        let canon_db = fs::canonicalize(&db).unwrap();
        let armed = Arc::new(AtomicBool::new(false));
        let consumed = Arc::new(AtomicBool::new(false));
        let armed_hook = Arc::clone(&armed);
        set_pre_sqlite_open_test_hook(canon_db.clone(), move |_p| {
            FAIL_NEXT_VERIFIED_RW_OPEN_EACCES_ONCE.with(|flag| flag.set(true));
            armed_hook.store(true, Ordering::Release);
        });
        let consumed_hook = Arc::clone(&consumed);
        set_after_sqlite_open_before_verify_test_hook(canon_db.clone(), move |_p| {
            let was_consumed = !FAIL_NEXT_VERIFIED_RW_OPEN_EACCES_ONCE.with(|flag| flag.replace(false));
            consumed_hook.store(was_consumed, Ordering::Release);
        });
        let open_err = match SafetyStoreHandle::open(Some(&db_s), false, false) {
            Ok(_) => panic!("read-write open MUST reject SQLite O_RDONLY fallback retry"),
            Err(e) => e,
        };
        clear_pre_sqlite_open_test_hook(&canon_db);
        clear_after_sqlite_open_before_verify_test_hook(&canon_db);
        assert!(
            armed.load(Ordering::Acquire),
            "pre-open hook MUST have armed O_RDWR EACCES fault on the SQLite worker thread"
        );
        assert!(
            consumed.load(Ordering::Acquire),
            "SQLite VFS open verifier MUST have consumed the O_RDWR EACCES fault"
        );
        assert!(
            open_err.message.contains("fallback access mode"),
            "expected fallback-specific rejection on O_RDONLY retry, got: {open_err}"
        );
        assert_eq!(
            fs::metadata(&db).unwrap().mode() & 0o777,
            0o640,
            "failed read-write open MUST NOT mutate permissions via fchmod"
        );

        // Case 2 (non-root): real OS-enforced 0o400 read-only file triggers EACCES -> O_RDONLY retry.
        if unsafe { libc::geteuid() } != 0 {
            fs::set_permissions(&db, fs::Permissions::from_mode(0o400)).unwrap();
            let err_ro = match SafetyStoreHandle::open(Some(&db_s), false, false) {
                Ok(_) => panic!("read-write open MUST fail closed on 0o400 read-only DB"),
                Err(e) => e,
            };
            assert!(
                err_ro.message.contains("fallback access mode"),
                "expected fallback-specific rejection on 0o400 DB, got: {err_ro}"
            );
            assert_eq!(
                fs::metadata(&db).unwrap().mode() & 0o777,
                0o400,
                "0o400 permissions MUST remain untouched after rejected read-write open"
            );
            fs::set_permissions(&db, fs::Permissions::from_mode(0o600)).unwrap();
        }
    }
}
