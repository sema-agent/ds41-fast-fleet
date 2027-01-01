//! `front.admin.sock` control socket (`0600`), `--start-held` default-isolation lifecycle,
//! and 4-rank conditional `release` verification (C07 / C08 / M06).

#![allow(dead_code)]

use crate::json::{parse_json, JsonVal};
use crate::{body_budget, ffi, host_credit, json_escape, sha256, tools_canon, xs_contract};
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const LOCK_EX: i32 = 2;
const LOCK_NB: i32 = 4;

extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdminState {
    Serving,
    Held,
    Faulted,
}

impl AdminState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Serving => "serving",
            Self::Held => "held",
            Self::Faulted => "faulted",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldKind {
    None,
    Startup,
    OperatorAnonymous,
    Named,
}

impl HoldKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Startup => "startup",
            Self::OperatorAnonymous => "operator_anonymous",
            Self::Named => "named",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ReleaseActor {
    Named(String),
    Startup,
}

const MAX_ABORTED_OPS: usize = 64;

#[derive(Debug, Clone)]
pub struct AdminMeta {
    pub tx_id: String,
    pub generation: u64,
    pub startup_digest: String,
    pub cluster_nonces_sha256: Option<String>,
    pub world_size: u32,
    pub engine_gen: u64,
    pub worker_instance_id: String,
    pub require_conditional_release: bool,
    pub has_startup_nonces: bool,
}

pub const MAX_DEPLOY_TX_ID_LEN: usize = 127;

/// M-R2-11: Validate `DS41_DEPLOY_TX_ID` length (<= 127 B, matching C ABI buffer without truncation)
/// and strict syntax `[A-Za-z0-9._:-]+`. Empty string is allowed (unset).
pub fn validate_deploy_tx_id(s: &str) -> Result<(), String> {
    if s.is_empty() {
        return Ok(());
    }
    if s.len() > MAX_DEPLOY_TX_ID_LEN {
        return Err(format!(
            "DS41_DEPLOY_TX_ID length {} exceeds max {} bytes",
            s.len(),
            MAX_DEPLOY_TX_ID_LEN
        ));
    }
    if !s
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
    {
        return Err(format!(
            "DS41_DEPLOY_TX_ID '{s}' contains invalid characters (allowed: [A-Za-z0-9._:-]+)"
        ));
    }
    Ok(())
}

/// M-R2-11: Strictly parse `DS41_DEPLOY_GENERATION` as complete ASCII base-10 `u64` (no junk suffix).
pub fn parse_deploy_generation_strict(s: &str) -> Result<u64, String> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "invalid DS41_DEPLOY_GENERATION '{s}' (expected strict unsigned integer)"
        ));
    }
    s.parse::<u64>()
        .map_err(|_| format!("DS41_DEPLOY_GENERATION '{s}' overflows u64"))
}

/// M-08: Validate the COMPLETE deployment tuple and conditional-release requirements:
/// - Both `tx_id` and `gen_env` empty is valid ONLY when conditional release is NOT required.
/// - Partial tuples (e.g. `generation > 0` with empty `tx_id`, or `tx_id` with `generation == 0`)
///   are ALWAYS rejected (exit 78) so an unreleasable held service can never start!
pub fn validate_deploy_tuple(
    tx_id: Option<&str>,
    gen_env: Option<&str>,
    require_conditional: bool,
) -> Result<(), String> {
    let tx = tx_id.unwrap_or("");
    validate_deploy_tx_id(tx)?;
    let gen_opt = match gen_env {
        Some(s) if !s.is_empty() => Some(parse_deploy_generation_strict(s)?),
        _ => None,
    };
    let has_tx = !tx.is_empty();
    let has_pos_gen = gen_opt.is_some_and(|g| g > 0);
    if !has_tx && gen_opt.is_none() {
        if require_conditional {
            return Err(
                "conditional release (--start-held / DS41_START_HELD=1 / DS41_REQUIRE_CONDITIONAL_RELEASE=1) requires both non-empty DS41_DEPLOY_TX_ID and DS41_DEPLOY_GENERATION > 0"
                    .to_string(),
            );
        }
        return Ok(());
    }
    if has_tx && has_pos_gen {
        return Ok(());
    }
    Err(format!(
        "incomplete deployment tuple (DS41_DEPLOY_TX_ID='{tx}', DS41_DEPLOY_GENERATION={:?}): both must be unset or both valid with generation > 0",
        gen_opt
    ))
}

/// Validates `DS41_DEPLOY_TX_ID` and `DS41_DEPLOY_GENERATION` env vars and effective held-mode
/// release policy at startup (exit 78 on error).
pub fn validate_deploy_env_for_mode(cli_start_held: bool) -> Result<(), String> {
    let tx = std::env::var("DS41_DEPLOY_TX_ID").ok();
    let gen_s = std::env::var("DS41_DEPLOY_GENERATION").ok();
    let env_held = std::env::var("DS41_START_HELD").as_deref() == Ok("1");
    let env_req_cond = std::env::var("DS41_REQUIRE_CONDITIONAL_RELEASE").as_deref() == Ok("1");
    validate_deploy_tuple(
        tx.as_deref(),
        gen_s.as_deref(),
        cli_start_held || env_held || env_req_cond,
    )
}

#[allow(dead_code)]
pub fn validate_deploy_env() -> Result<(), String> {
    validate_deploy_env_for_mode(false)
}

impl AdminMeta {
    /// M-08: Unified conditional-release derivation from effective CLI `--start-held` OR env
    /// `DS41_START_HELD=1` OR non-empty deployment tuple OR `DS41_REQUIRE_CONDITIONAL_RELEASE=1`.
    pub fn from_cluster_identity_with_held(
        id: &crate::ffi::Ds41ClusterIdentity,
        start_held: bool,
    ) -> Self {
        let tx_id_c = id.deploy_tx_id_str();
        let tx_id = if !tx_id_c.is_empty() {
            tx_id_c
        } else {
            std::env::var("DS41_DEPLOY_TX_ID").unwrap_or_default()
        };
        let generation = if id.deploy_generation > 0 {
            id.deploy_generation
        } else {
            std::env::var("DS41_DEPLOY_GENERATION")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };
        let non_zero_digest = id.startup_nonce_digest.iter().any(|&b| b != 0);
        let digest_hex = non_zero_digest.then(|| hex_bytes(&id.startup_nonce_digest));
        let require_conditional_release = start_held
            || (!tx_id.is_empty() && generation > 0)
            || std::env::var("DS41_START_HELD").as_deref() == Ok("1")
            || std::env::var("DS41_REQUIRE_CONDITIONAL_RELEASE").as_deref() == Ok("1");
        Self {
            tx_id,
            generation,
            startup_digest: format!("{:016x}", id.startup_digest),
            cluster_nonces_sha256: digest_hex,
            world_size: id.world_size.max(1),
            engine_gen: id.engine_gen,
            worker_instance_id: xs_contract::worker_instance_id().to_string(),
            require_conditional_release,
            has_startup_nonces: non_zero_digest,
        }
    }

    /// Builds `AdminMeta` from the C++ rank-0 consensus identity exposed via C ABI (M11 / H10).
    /// Never reads rank 1..3 receipt files from rank 0's local filesystem!
    #[allow(dead_code)]
    pub fn from_cluster_identity(id: &crate::ffi::Ds41ClusterIdentity) -> Self {
        Self::from_cluster_identity_with_held(
            id,
            std::env::var("DS41_START_HELD").as_deref() == Ok("1"),
        )
    }

    /// Fallback when the loaded engine library does not export `ds41_engine_cluster_identity`.
    pub fn from_env_with_held(startup_digest: u64, engine_gen: u64, start_held: bool) -> Self {
        let tx_id = std::env::var("DS41_DEPLOY_TX_ID").unwrap_or_default();
        let generation = std::env::var("DS41_DEPLOY_GENERATION")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let env_nonces = std::env::var("DS41_CLUSTER_NONCES_SHA256")
            .ok()
            .map(|s| s.trim().trim_start_matches("0x").to_ascii_lowercase())
            .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()));
        let has_startup_nonces = env_nonces.is_some();
        let require_conditional_release = start_held
            || (!tx_id.is_empty() && generation > 0)
            || std::env::var("DS41_START_HELD").as_deref() == Ok("1")
            || std::env::var("DS41_REQUIRE_CONDITIONAL_RELEASE").as_deref() == Ok("1");
        Self {
            tx_id,
            generation,
            startup_digest: format!("{startup_digest:016x}"),
            cluster_nonces_sha256: env_nonces,
            world_size: 4,
            engine_gen,
            worker_instance_id: xs_contract::worker_instance_id().to_string(),
            require_conditional_release,
            has_startup_nonces,
        }
    }

    #[allow(dead_code)]
    pub fn from_env(startup_digest: u64, engine_gen: u64) -> Self {
        Self::from_env_with_held(
            startup_digest,
            engine_gen,
            std::env::var("DS41_START_HELD").as_deref() == Ok("1"),
        )
    }
}

pub fn hex_bytes(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Strictly decodes a canonical 32-character lowercase hex `instance_nonce` into 16 raw bytes (H10).
pub fn decode_canonical_nonce_hex(s: &str) -> Option<[u8; 16]> {
    if s.len() != 32 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

/// Strictly decodes a 64-character lowercase hex SHA-256 digest into 32 raw bytes.
pub fn decode_sha256_hex(s: &str) -> Option<[u8; 32]> {
    let trimmed = s.trim().trim_start_matches("0x").trim_start_matches("0X");
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&lower[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

/// Frozen cross-language Startup Nonce Digest (H10, 100% byte-for-byte identical to C++):
///   `SHA256("ds41-startup-nonce-v1\0" || LE32(world_size) || rank0_nonce_16B || ... || rank{W-1}_nonce_16B)`
/// Returns 64 lowercase hex characters. Each `instance_nonce` must be 32 lowercase hex characters.
pub fn compute_startup_nonce_digest(nonces: &[&str]) -> Result<String, String> {
    if nonces.is_empty() {
        return Err("nonces must be non-empty".to_string());
    }
    let world_size = u32::try_from(nonces.len()).map_err(|_| "world_size overflow".to_string())?;
    let mut decoded: Vec<[u8; 16]> = Vec::with_capacity(nonces.len());
    for (idx, s) in nonces.iter().enumerate() {
        decoded.push(decode_canonical_nonce_hex(s).ok_or_else(|| {
            format!("rank{idx} instance_nonce must be canonical 32 lowercase hex chars")
        })?);
    }
    let w_le = world_size.to_le_bytes();
    let mut parts: Vec<&[u8]> = Vec::with_capacity(2 + decoded.len());
    parts.push(b"ds41-startup-nonce-v1\0");
    parts.push(&w_le);
    for n in &decoded {
        parts.push(n.as_slice());
    }
    let digest = sha256::digest(&parts);
    Ok(hex_bytes(&digest))
}

/// Convenience wrapper for 4-rank canonical Startup Nonce Digest.
pub fn compute_cluster_nonces_sha256(nonces: [&str; 4]) -> String {
    compute_startup_nonce_digest(&nonces)
        .expect("compute_cluster_nonces_sha256 requires canonical 32-char lowercase hex nonces")
}

/// Parsed single-rank receipt (for C++ <-> Rust interop verification; never used by rank 0 to read remote ranks).
#[derive(Debug, Clone)]
pub struct ParsedRankReceipt {
    pub rank: u32,
    pub world_size: u32,
    pub receipt_seq: u64,
    pub deploy_tx_id: String,
    pub deploy_generation: u64,
    pub startup_digest: String,
    pub instance_nonce: String,
    pub startup_nonce_digest: String,
    pub vision_roce_dir0_bytes: u64,
    pub vision_roce_dir1_bytes: u64,
    pub vision_tcp_bytes: u64,
}

/// Parses a single C++-emitted `rank<r>.receipt.json` document and validates canonical nonce formats.
pub fn parse_rank_receipt_json(raw: &str) -> Result<ParsedRankReceipt, String> {
    let j = parse_json(raw).map_err(|e| format!("invalid receipt JSON: {e}"))?;
    let rank = j
        .get("rank")
        .and_then(JsonVal::as_f64)
        .ok_or_else(|| "missing rank".to_string())? as u32;
    let world_size = j
        .get("world_size")
        .and_then(JsonVal::as_f64)
        .ok_or_else(|| "missing world_size".to_string())? as u32;
    let receipt_seq = j.get("receipt_seq").and_then(JsonVal::as_f64).unwrap_or(0.0) as u64;
    let deploy_tx_id = j
        .get("deploy_tx_id")
        .or_else(|| j.get("tx_id"))
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string();
    let deploy_generation = j
        .get("deploy_generation")
        .or_else(|| j.get("generation"))
        .and_then(JsonVal::as_f64)
        .unwrap_or(0.0) as u64;
    let startup_digest = j
        .get("startup_digest")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string();
    let instance_nonce = j
        .get("instance_nonce")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "missing instance_nonce".to_string())?
        .to_string();
    if decode_canonical_nonce_hex(&instance_nonce).is_none() {
        return Err(format!("non-canonical instance_nonce '{instance_nonce}'"));
    }
    let startup_nonce_digest = j
        .get("startup_nonce_digest")
        .or_else(|| j.get("cluster_nonces_sha256"))
        .and_then(JsonVal::as_str)
        .ok_or_else(|| "missing startup_nonce_digest".to_string())?
        .to_string();
    if decode_sha256_hex(&startup_nonce_digest).is_none() {
        return Err(format!("invalid startup_nonce_digest '{startup_nonce_digest}'"));
    }
    Ok(ParsedRankReceipt {
        rank,
        world_size,
        receipt_seq,
        deploy_tx_id,
        deploy_generation,
        startup_digest,
        instance_nonce,
        startup_nonce_digest,
        vision_roce_dir0_bytes: j.get("vision_roce_dir0_bytes").and_then(JsonVal::as_f64).unwrap_or(0.0) as u64,
        vision_roce_dir1_bytes: j.get("vision_roce_dir1_bytes").and_then(JsonVal::as_f64).unwrap_or(0.0) as u64,
        vision_tcp_bytes: j.get("vision_tcp_bytes").and_then(JsonVal::as_f64).unwrap_or(0.0) as u64,
    })
}

/// Verifies a slice of parsed per-rank receipts collected from all nodes (e.g. by the deployer or
/// interop tests): recomputes the canonical `ds41-startup-nonce-v1` digest and asserts agreement.
pub fn verify_cluster_receipts(receipts: &[ParsedRankReceipt]) -> Result<String, String> {
    if receipts.is_empty() {
        return Err("empty receipt set".to_string());
    }
    let world_size = receipts[0].world_size as usize;
    if world_size == 0 || receipts.len() != world_size {
        return Err(format!(
            "receipt count {} does not match world_size {}",
            receipts.len(),
            world_size
        ));
    }
    let mut by_rank: Vec<Option<&ParsedRankReceipt>> = vec![None; world_size];
    for rec in receipts {
        let r = rec.rank as usize;
        if r >= world_size || by_rank[r].is_some() {
            return Err(format!("duplicate or out-of-range rank {} in receipts", rec.rank));
        }
        by_rank[r] = Some(rec);
    }
    let nonces: Vec<&str> = by_rank
        .iter()
        .map(|o| o.unwrap().instance_nonce.as_str())
        .collect();
    let computed = compute_startup_nonce_digest(&nonces)?;
    for (r, rec_opt) in by_rank.iter().enumerate() {
        let rec = rec_opt.unwrap();
        if rec.startup_nonce_digest != computed {
            return Err(format!(
                "rank{r} receipt startup_nonce_digest mismatch (expected {computed}, got {})",
                rec.startup_nonce_digest
            ));
        }
    }
    Ok(computed)
}

#[derive(Debug, Default, Clone, Copy)]
pub struct AdminExtraMetrics {
    pub waiting: u64,
    pub body_committed_bytes: u64,
    pub body_materialized_bytes: u64,
    pub body_rejected_413: u64,
    pub body_rejected_429: u64,
}

/// Fresh 4-rank probe bound to `(expected_generation, expected_startup_nonce_digest, allow_busy)` (M11).
/// `allow_busy = false` on conditional `release` (strict `DS41_RANK_MEM_OK` on all ranks);
/// `allow_busy = true` on live `status` queries (accepts transient `DS41_RANK_MEM_BUSY` while GPU steps hold `engine->mu`).
pub type LiveReleaseProbe = Box<dyn Fn(u64, &[u8; 32], bool) -> Result<(), String> + Send + Sync>;
pub type ExtraMetricsFn = Box<dyn Fn() -> AdminExtraMetrics + Send + Sync>;

struct Inner {
    state: AdminState,
    hold_kind: HoldKind,
    hold_generation: u64,
    hold_owner: Option<String>,
    last_released: Option<(ReleaseActor, u64)>,
    aborted_ops: VecDeque<(String, u64)>,
    held_since: Option<Instant>,
    in_flight: u32,
    waiting: u32,
    last_activity: Instant,
    passed: u64,
    refused: u64,
    hold_count: u64,
    release_count: u64,
}

pub struct AdminGate {
    faulted: AtomicBool,
    inner: Mutex<Inner>,
    release_lock: Mutex<()>,
    meta: AdminMeta,
    live_probe: OnceLock<LiveReleaseProbe>,
    extra_metrics: OnceLock<ExtraMetricsFn>,
}

pub struct InFlightGuard {
    gate: Arc<AdminGate>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let mut g = self.gate.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.in_flight = g.in_flight.saturating_sub(1);
        g.last_activity = Instant::now();
    }
}

impl AdminGate {
    pub fn new(start_held: bool, meta: AdminMeta) -> Arc<Self> {
        let now = Instant::now();
        Arc::new(Self {
            faulted: AtomicBool::new(false),
            inner: Mutex::new(Inner {
                state: if start_held { AdminState::Held } else { AdminState::Serving },
                hold_kind: if start_held { HoldKind::Startup } else { HoldKind::None },
                hold_generation: 0,
                hold_owner: None,
                last_released: None,
                aborted_ops: VecDeque::with_capacity(MAX_ABORTED_OPS),
                held_since: start_held.then_some(now),
                in_flight: 0,
                waiting: 0,
                last_activity: now,
                passed: 0,
                refused: 0,
                hold_count: u64::from(start_held),
                release_count: 0,
            }),
            release_lock: Mutex::new(()),
            meta,
            live_probe: OnceLock::new(),
            extra_metrics: OnceLock::new(),
        })
    }

    pub fn set_live_probe(&self, f: LiveReleaseProbe) {
        let _ = self.live_probe.set(f);
    }

    pub fn set_extra_metrics(&self, f: ExtraMetricsFn) {
        let _ = self.extra_metrics.set(f);
    }

    pub fn state(&self) -> AdminState {
        if self.faulted.load(Ordering::Acquire) {
            return AdminState::Faulted;
        }
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).state
    }

    pub fn is_held(&self) -> bool {
        self.state() == AdminState::Held
    }

    pub fn is_faulted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
            || self.inner.lock().unwrap_or_else(|e| e.into_inner()).state == AdminState::Faulted
    }

    pub fn set_faulted(&self) {
        self.faulted.store(true, Ordering::SeqCst);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.state = AdminState::Faulted;
    }

    pub fn meta(&self) -> &AdminMeta {
        &self.meta
    }

    pub fn try_begin_request(self: &Arc<Self>) -> Result<InFlightGuard, AdminState> {
        if self.faulted.load(Ordering::Acquire) {
            if let Ok(mut g) = self.inner.try_lock() {
                g.state = AdminState::Faulted;
                g.refused = g.refused.saturating_add(1);
            }
            return Err(AdminState::Faulted);
        }
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if self.faulted.load(Ordering::Acquire) || g.state == AdminState::Faulted {
            g.state = AdminState::Faulted;
            g.refused = g.refused.saturating_add(1);
            return Err(AdminState::Faulted);
        }
        g.last_activity = Instant::now();
        match g.state {
            AdminState::Serving => {
                g.in_flight = g.in_flight.saturating_add(1);
                g.passed = g.passed.saturating_add(1);
                Ok(InFlightGuard { gate: Arc::clone(self) })
            }
            st @ (AdminState::Held | AdminState::Faulted) => {
                g.refused = g.refused.saturating_add(1);
                Err(st)
            }
        }
    }

    fn valid_owner_token(s: &str) -> bool {
        !s.is_empty()
            && s.len() <= 64
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
    }

    fn push_aborted_op(g: &mut Inner, owner: String, gen: u64) {
        if g.aborted_ops.iter().any(|(o, h)| o == &owner && *h == gen) {
            return;
        }
        if g.aborted_ops.len() >= MAX_ABORTED_OPS {
            g.aborted_ops.pop_front();
        }
        g.aborted_ops.push_back((owner, gen));
    }

    fn incarnation_mismatch_json(&self) -> String {
        format!(
            r#"{{"ok":false,"error":"incarnation_mismatch","actual_worker_instance_id":"{}","actual_engine_gen":"{:016x}"}}"#,
            json_escape(&self.meta.worker_instance_id),
            self.meta.engine_gen,
        )
    }

    fn verify_incarnation(
        &self,
        expected_worker_instance_id: &str,
        expected_engine_gen: &str,
        expected_nonce_digest: &str,
    ) -> Result<(), String> {
        if expected_worker_instance_id != self.meta.worker_instance_id {
            return Err(self.incarnation_mismatch_json());
        }
        let want_egen = format!("{:016x}", self.meta.engine_gen);
        if expected_engine_gen.len() != 16
            || !expected_engine_gen.bytes().all(|b| b.is_ascii_hexdigit())
            || !expected_engine_gen.eq_ignore_ascii_case(&want_egen)
        {
            return Err(self.incarnation_mismatch_json());
        }
        let nonce_matches = if expected_nonce_digest == "none" {
            self.meta.cluster_nonces_sha256.is_none()
        } else if let Some(norm) = Self::normalize_sha256_hex(expected_nonce_digest) {
            self.meta.cluster_nonces_sha256.as_deref() == Some(norm.as_str())
        } else {
            false
        };
        if !nonce_matches {
            return Err(self.incarnation_mismatch_json());
        }
        Ok(())
    }

    fn parse_kv_tokens<'a>(
        tokens: &[&'a str],
        require_owner: bool,
        allow_release_kind: bool,
    ) -> Result<ParsedTuple<'a>, &'static str> {
        let mut owner: Option<&'a str> = None;
        let mut release_kind: Option<&'a str> = None;
        let mut expected_hold_gen: Option<u64> = None;
        let mut expected_worker_instance_id: Option<&'a str> = None;
        let mut expected_engine_gen: Option<&'a str> = None;
        let mut expected_nonce_digest: Option<&'a str> = None;
        for &tok in tokens {
            let Some((k, v)) = tok.split_once('=') else {
                return Err("malformed_named_args");
            };
            if v.is_empty() {
                return Err("malformed_named_args");
            }
            match k {
                "owner" if require_owner => {
                    if owner.is_some() || !Self::valid_owner_token(v) {
                        return Err("malformed_named_args");
                    }
                    owner = Some(v);
                }
                "release_kind" if allow_release_kind => {
                    if release_kind.is_some() || v != "startup" {
                        return Err("malformed_named_args");
                    }
                    release_kind = Some(v);
                }
                "expected_hold_gen" => {
                    if expected_hold_gen.is_some() {
                        return Err("malformed_named_args");
                    }
                    let parsed = parse_deploy_generation_strict(v).map_err(|_| "malformed_named_args")?;
                    expected_hold_gen = Some(parsed);
                }
                "expected_worker_instance_id" => {
                    if expected_worker_instance_id.is_some() {
                        return Err("malformed_named_args");
                    }
                    expected_worker_instance_id = Some(v);
                }
                "expected_engine_gen" => {
                    if expected_engine_gen.is_some() {
                        return Err("malformed_named_args");
                    }
                    expected_engine_gen = Some(v);
                }
                "expected_nonce_digest" => {
                    if expected_nonce_digest.is_some() {
                        return Err("malformed_named_args");
                    }
                    expected_nonce_digest = Some(v);
                }
                _ => return Err("malformed_named_args"),
            }
        }
        if allow_release_kind && owner.is_some() && release_kind.is_some() {
            return Err("malformed_named_args");
        }
        if require_owner && !allow_release_kind && owner.is_none() {
            return Err("malformed_named_args");
        }
        if allow_release_kind && owner.is_none() && release_kind.is_none() {
            return Err("malformed_named_args");
        }
        Ok(ParsedTuple {
            owner,
            release_kind,
            expected_hold_gen: expected_hold_gen.ok_or("malformed_named_args")?,
            expected_worker_instance_id: expected_worker_instance_id.ok_or("malformed_named_args")?,
            expected_engine_gen: expected_engine_gen.ok_or("malformed_named_args")?,
            expected_nonce_digest: expected_nonce_digest.ok_or("malformed_named_args")?,
        })
    }

    fn err_json(msg: &str) -> String {
        if msg.starts_with('{') {
            msg.to_string()
        } else {
            format!(r#"{{"ok":false,"error":"{}"}}"#, json_escape(msg))
        }
    }

    pub fn hold(&self, idle: Duration) -> Result<String, String> {
        self.hold_with_args(idle, &[])
    }

    pub fn hold_with_args(&self, idle: Duration, args: &[&str]) -> Result<String, String> {
        if self.faulted.load(Ordering::Acquire) {
            return Err("engine is faulted".to_string());
        }
        let named = if args.is_empty() {
            None
        } else if args.len() == 5 {
            Some(Self::parse_kv_tokens(args, true, false).map_err(str::to_string)?)
        } else {
            return Err("malformed_named_args".to_string());
        };
        let extra_waiting = self.extra_metrics.get().map_or(0, |f| f().waiting);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if self.faulted.load(Ordering::Acquire) || g.state == AdminState::Faulted {
            g.state = AdminState::Faulted;
            return Err("engine is faulted".to_string());
        }
        if let Some(ref tup) = named {
            self.verify_incarnation(
                tup.expected_worker_instance_id,
                tup.expected_engine_gen,
                tup.expected_nonce_digest,
            )?;
            let owner = tup.owner.expect("named hold requires owner");
            let g0 = tup.expected_hold_gen;
            if g.aborted_ops.iter().any(|(o, h)| o == owner && *h == g0) {
                return Err("hold_aborted".to_string());
            }
            if g.state == AdminState::Held {
                if g.hold_kind == HoldKind::Named
                    && g.hold_owner.as_deref() == Some(owner)
                    && (g0 == g.hold_generation || g.hold_generation.checked_sub(1) == Some(g0))
                {
                    return Ok(format!(
                        r#"{{"ok":true,"state":"held","hold_kind":"named","changed":false,"hold_owner":"{}","hold_generation":{}}}"#,
                        json_escape(owner),
                        g.hold_generation,
                    ));
                }
                if g.hold_kind == HoldKind::Startup && g.hold_generation == g0 {
                    g.hold_kind = HoldKind::Named;
                    g.hold_owner = Some(owner.to_string());
                    g.hold_generation = g.hold_generation.saturating_add(1);
                    g.last_released = None;
                    g.hold_count = g.hold_count.saturating_add(1);
                    return Ok(format!(
                        r#"{{"ok":true,"state":"held","hold_kind":"named","changed":true,"adopted_startup_hold":true,"hold_owner":"{}","hold_generation":{}}}"#,
                        json_escape(owner),
                        g.hold_generation,
                    ));
                }
                return Err("already_held_by_other".to_string());
            }
            if g.hold_generation != g0 {
                return Err("hold_generation_mismatch".to_string());
            }
        } else if g.state == AdminState::Held {
            return Err("already_held_by_other".to_string());
        }
        let total_waiting = (g.waiting as u64).max(extra_waiting);
        if g.in_flight > 0 || total_waiting > 0 || g.last_activity.elapsed() < idle {
            return Err(format!(
                "busy: in_flight={} waiting={} idle_s={}",
                g.in_flight,
                total_waiting,
                g.last_activity.elapsed().as_secs()
            ));
        }
        g.state = AdminState::Held;
        g.hold_kind = if named.is_some() { HoldKind::Named } else { HoldKind::OperatorAnonymous };
        g.hold_generation = g.hold_generation.saturating_add(1);
        g.hold_owner = named.as_ref().and_then(|t| t.owner.map(str::to_string));
        g.last_released = None;
        g.held_since = Some(Instant::now());
        g.hold_count = g.hold_count.saturating_add(1);
        let owner_json = match g.hold_owner.as_deref() {
            Some(o) => format!("\"{}\"", json_escape(o)),
            None => "null".to_string(),
        };
        Ok(format!(
            r#"{{"ok":true,"state":"held","hold_kind":"{}","changed":true,"hold_owner":{},"hold_generation":{}}}"#,
            g.hold_kind.as_str(),
            owner_json,
            g.hold_generation,
        ))
    }

    pub fn abort_hold(&self, args: &[&str]) -> Result<String, String> {
        if self.faulted.load(Ordering::Acquire) {
            return Err("engine is faulted".to_string());
        }
        if args.len() != 5 {
            return Err("malformed_named_args".to_string());
        }
        let tup = Self::parse_kv_tokens(args, true, false).map_err(str::to_string)?;
        let owner = tup.owner.expect("abort_hold requires owner");
        let g0 = tup.expected_hold_gen;

        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if self.faulted.load(Ordering::Acquire) || g.state == AdminState::Faulted {
            g.state = AdminState::Faulted;
            return Err("engine is faulted".to_string());
        }
        self.verify_incarnation(
            tup.expected_worker_instance_id,
            tup.expected_engine_gen,
            tup.expected_nonce_digest,
        )?;
        if g.state == AdminState::Held
            && g.hold_kind == HoldKind::Named
            && g.hold_owner.as_deref() == Some(owner)
            && g0.checked_add(1) == Some(g.hold_generation)
        {
            return Err(format!(
                r#"{{"ok":false,"error":"already_acquired","hold_generation":{}}}"#,
                g.hold_generation
            ));
        }
        let matches_current_named = g.state == AdminState::Held
            && g.hold_kind == HoldKind::Named
            && g.hold_owner.as_deref() == Some(owner);
        if g.aborted_ops.iter().any(|(o, h)| o == owner && *h == g0)
            || g.last_released
                .as_ref()
                .is_some_and(|(a, h)| matches!(a, ReleaseActor::Named(o) if o == owner) && *h == g0)
            || (g.hold_generation > g0 && !matches_current_named)
        {
            return Ok(format!(
                r#"{{"ok":true,"state":"{}","hold_kind":"{}","aborted":true,"hold_generation":{}}}"#,
                g.state.as_str(),
                g.hold_kind.as_str(),
                g.hold_generation,
            ));
        }
        if (g.state == AdminState::Serving || (g.state == AdminState::Held && g.hold_kind == HoldKind::Startup))
            && g.hold_generation == g0
        {
            g.hold_generation = g.hold_generation.saturating_add(1);
            Self::push_aborted_op(&mut g, owner.to_string(), g0);
            return Ok(format!(
                r#"{{"ok":true,"state":"{}","hold_kind":"{}","aborted":true,"hold_generation":{}}}"#,
                g.state.as_str(),
                g.hold_kind.as_str(),
                g.hold_generation,
            ));
        }
        if g.state == AdminState::Held && g.hold_kind != HoldKind::Startup {
            Err("already_held_by_other".to_string())
        } else {
            Err("hold_generation_mismatch".to_string())
        }
    }

    pub fn fence_startup_hold(&self, args: &[&str]) -> Result<String, String> {
        if self.faulted.load(Ordering::Acquire) {
            return Err("engine is faulted".to_string());
        }
        let _rel_guard = self.release_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.faulted.load(Ordering::Acquire) {
            return Err("engine is faulted".to_string());
        }
        if args.len() != 4 {
            return Err("malformed_named_args".to_string());
        }
        let tup = Self::parse_kv_tokens(args, false, false).map_err(str::to_string)?;
        let g0 = tup.expected_hold_gen;

        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if self.faulted.load(Ordering::Acquire) || g.state == AdminState::Faulted {
            g.state = AdminState::Faulted;
            return Err("engine is faulted".to_string());
        }
        self.verify_incarnation(
            tup.expected_worker_instance_id,
            tup.expected_engine_gen,
            tup.expected_nonce_digest,
        )?;
        if g.state == AdminState::Serving {
            return Err(format!(
                r#"{{"ok":false,"error":"already_serving","state":"serving","hold_generation":{}}}"#,
                g.hold_generation
            ));
        }
        if g.state == AdminState::Held && g.hold_kind == HoldKind::Startup {
            if g.hold_generation == g0 {
                g.hold_generation = g.hold_generation.saturating_add(1);
                return Ok(format!(
                    r#"{{"ok":true,"state":"held","hold_kind":"startup","fenced":true,"hold_generation":{}}}"#,
                    g.hold_generation
                ));
            }
            if g.hold_generation > g0 {
                return Ok(format!(
                    r#"{{"ok":true,"state":"held","hold_kind":"startup","fenced":true,"hold_generation":{}}}"#,
                    g.hold_generation
                ));
            }
            return Err("hold_generation_mismatch".to_string());
        }
        Err("not_startup_held".to_string())
    }

    fn normalize_hex16(s: &str) -> Option<String> {
        let trimmed = s.trim().trim_start_matches("0x").trim_start_matches("0X");
        if trimmed.is_empty() || trimmed.len() > 16 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        u64::from_str_radix(trimmed, 16).ok().map(|v| format!("{v:016x}"))
    }

    fn normalize_sha256_hex(s: &str) -> Option<String> {
        let trimmed = s.trim().trim_start_matches("0x").trim_start_matches("0X");
        if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            Some(trimmed.to_ascii_lowercase())
        } else {
            None
        }
    }

    pub fn release(&self, args: &[&str]) -> Result<String, String> {
        if self.faulted.load(Ordering::Acquire) {
            return Err("engine is faulted; refusing release".to_string());
        }
        let _rel_guard = self.release_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.faulted.load(Ordering::Acquire) {
            return Err("engine is faulted; refusing release".to_string());
        }

        // Split leading positional tokens (0 or 4) from trailing key=value tokens (0 or 5).
        let first_kv = args.iter().position(|t| t.contains('=')).unwrap_or(args.len());
        let (pos_args, kv_args) = (&args[..first_kv], &args[first_kv..]);
        if !matches!(pos_args.len(), 0 | 4) {
            return Err("malformed_release_args".to_string());
        }
        enum ReleaseForm<'a> {
            LegacyUnnamed,
            Startup(ParsedTuple<'a>),
            Named(ParsedTuple<'a>),
        }
        let form = if kv_args.is_empty() {
            ReleaseForm::LegacyUnnamed
        } else if kv_args.len() == 5 {
            let tup = Self::parse_kv_tokens(kv_args, true, true).map_err(str::to_string)?;
            if tup.release_kind == Some("startup") {
                ReleaseForm::Startup(tup)
            } else {
                ReleaseForm::Named(tup)
            }
        } else {
            return Err("malformed_named_args".to_string());
        };

        // Phase 1: under inner lock (short, non-blocking).
        let (snap_gen, snap_kind, snap_owner, actor_opt, supplied_nonces) = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if self.faulted.load(Ordering::Acquire) || g.state == AdminState::Faulted {
                g.state = AdminState::Faulted;
                return Err("engine is faulted; refusing release".to_string());
            }
            match &form {
                ReleaseForm::Startup(tup) | ReleaseForm::Named(tup) => {
                    self.verify_incarnation(
                        tup.expected_worker_instance_id,
                        tup.expected_engine_gen,
                        tup.expected_nonce_digest,
                    )?;
                }
                ReleaseForm::LegacyUnnamed => {}
            }

            // Universal conditional deployment proof validation (enforced identically on ALL THREE forms).
            let mut supplied_nonces: Option<String> = None;
            match pos_args {
                [] => {
                    if self.meta.require_conditional_release {
                        return Err(
                            "conditional release requires <tx_id> <generation> <startup_digest> <cluster_nonces_sha256>"
                                .to_string(),
                        );
                    }
                }
                [tx_id, gen_s, digest_s, nonces_sha_s] => {
                    validate_deploy_tx_id(tx_id)?;
                    if *tx_id != self.meta.tx_id {
                        return Err(format!(
                            "tx_id mismatch: expected '{}', got '{}'",
                            self.meta.tx_id, tx_id
                        ));
                    }
                    let gen = parse_deploy_generation_strict(gen_s)?;
                    if gen != self.meta.generation {
                        return Err(format!(
                            "generation mismatch: expected {}, got {}",
                            self.meta.generation, gen
                        ));
                    }
                    let digest = Self::normalize_hex16(digest_s)
                        .ok_or_else(|| format!("invalid startup_digest '{digest_s}'"))?;
                    let want_digest = Self::normalize_hex16(&self.meta.startup_digest)
                        .unwrap_or_else(|| self.meta.startup_digest.clone());
                    if digest != want_digest {
                        return Err(format!(
                            "startup_digest mismatch: expected {want_digest}, got {digest}"
                        ));
                    }
                    let nonces_sha = Self::normalize_sha256_hex(nonces_sha_s)
                        .ok_or_else(|| "invalid cluster_nonces_sha256 (expected 64 hex chars)".to_string())?;
                    match self.meta.cluster_nonces_sha256.as_deref() {
                        Some(expected) if nonces_sha != expected => {
                            return Err(format!(
                                "startup_nonce_digest mismatch: expected {expected}, got {nonces_sha}"
                            ));
                        }
                        None => {
                            return Err("missing startup_nonce_digest from C++ rank-0 consensus".to_string());
                        }
                        _ => {}
                    }
                    supplied_nonces = Some(nonces_sha);
                }
                _ => unreachable!(),
            }
            if self.meta.require_conditional_release && !self.meta.has_startup_nonces {
                return Err("conditional release refused: missing startup 4-rank nonces".to_string());
            }

            // Read-only replay & monotonic supersession (for Forms 2 & 3, AFTER incarnation & proof checks).
            let actor_and_h = match &form {
                ReleaseForm::Startup(tup) => Some((ReleaseActor::Startup, tup.expected_hold_gen)),
                ReleaseForm::Named(tup) => Some((
                    ReleaseActor::Named(tup.owner.expect("named release requires owner").to_string()),
                    tup.expected_hold_gen,
                )),
                ReleaseForm::LegacyUnnamed => None,
            };
            if let Some((ref actor, h)) = actor_and_h {
                if g.last_released.as_ref().is_some_and(|(a, gen)| a == actor && *gen == h) {
                    return Ok(format!(
                        r#"{{"ok":true,"state":"{}","changed":false,"hold_generation":{}}}"#,
                        g.state.as_str(),
                        g.hold_generation
                    ));
                }
                let matches_actor = match actor {
                    ReleaseActor::Startup => g.hold_kind == HoldKind::Startup,
                    ReleaseActor::Named(o) => {
                        g.hold_kind == HoldKind::Named && g.hold_owner.as_deref() == Some(o.as_str())
                    }
                };
                if g.hold_generation > h && !(g.state == AdminState::Held && matches_actor) {
                    return Ok(format!(
                        r#"{{"ok":true,"state":"{}","changed":false,"already_released_superseded":true,"hold_generation":{}}}"#,
                        g.state.as_str(),
                        g.hold_generation
                    ));
                }
            }

            // Strict symmetric mutating-release HoldKind check.
            match &form {
                ReleaseForm::Named(tup) => {
                    let owner = tup.owner.expect("named release requires owner");
                    let h = tup.expected_hold_gen;
                    if g.state != AdminState::Held {
                        return Err("not_held".to_string());
                    }
                    match g.hold_kind {
                        HoldKind::OperatorAnonymous => {
                            return Err("cannot_release_anonymous_hold_with_named_owner".to_string());
                        }
                        HoldKind::Startup => {
                            return Err("cannot_release_startup_hold_with_named_owner".to_string());
                        }
                        HoldKind::Named => {
                            if g.hold_owner.as_deref() != Some(owner) {
                                return Err("already_held_by_other".to_string());
                            }
                            if g.hold_generation != h {
                                return Err("hold_generation_mismatch".to_string());
                            }
                        }
                        HoldKind::None => return Err("not_held".to_string()),
                    }
                }
                ReleaseForm::Startup(tup) => {
                    let h = tup.expected_hold_gen;
                    if g.state != AdminState::Held || g.hold_kind != HoldKind::Startup {
                        return Err("not_startup_held".to_string());
                    }
                    if g.hold_generation != h {
                        return Err("hold_generation_mismatch".to_string());
                    }
                }
                ReleaseForm::LegacyUnnamed => {
                    if g.state != AdminState::Held {
                        return Err("not_held".to_string());
                    }
                    match g.hold_kind {
                        HoldKind::Startup => {
                            return Err("startup_hold_requires_incarnation_tuple".to_string());
                        }
                        HoldKind::Named => {
                            return Err("named_hold_requires_owner_tuple".to_string());
                        }
                        HoldKind::OperatorAnonymous => {}
                        HoldKind::None => return Err("not_held".to_string()),
                    }
                }
            }

            (
                g.hold_generation,
                g.hold_kind,
                g.hold_owner.clone(),
                actor_and_h.map(|(a, _)| a),
                supplied_nonces,
            )
        };

        // Phase 2: live probe with `inner` unlocked (holding `release_lock` only).
        if !host_credit::is_live() {
            return Err("host credit ledger lost or corrupted".to_string());
        }
        let probe_digest_hex = supplied_nonces
            .as_deref()
            .or(self.meta.cluster_nonces_sha256.as_deref());
        if let Some(probe) = self.live_probe.get() {
            let digest_bytes = probe_digest_hex
                .and_then(decode_sha256_hex)
                .unwrap_or([0u8; 32]);
            probe(self.meta.generation, &digest_bytes, false)?;
        }
        if !host_credit::is_live() {
            return Err("host credit ledger lost or corrupted".to_string());
        }

        // Phase 3: re-lock `inner` and atomically commit Serving transition.
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if self.faulted.load(Ordering::SeqCst) || g.state == AdminState::Faulted {
            g.state = AdminState::Faulted;
            return Err("engine faulted during release verification".to_string());
        }
        if g.state != AdminState::Held
            || g.hold_generation != snap_gen
            || g.hold_kind != snap_kind
            || g.hold_owner != snap_owner
        {
            return Err("hold_state_changed_during_release".to_string());
        }
        g.state = AdminState::Serving;
        g.hold_kind = HoldKind::None;
        g.hold_generation = g.hold_generation.saturating_add(1);
        g.hold_owner = None;
        if let Some(actor) = actor_opt {
            g.last_released = Some((actor, snap_gen));
        }
        g.held_since = None;
        g.last_activity = Instant::now();
        g.release_count = g.release_count.saturating_add(1);
        Ok(format!(
            r#"{{"ok":true,"state":"serving","changed":true,"hold_generation":{}}}"#,
            g.hold_generation
        ))
    }

    pub fn status_json(&self) -> String {
        let (state, hold_kind, hold_owner, hold_generation, held_s, in_flight, g_waiting, idle_s, passed, refused, hold_count, release_count) = {
            let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let st = if self.faulted.load(Ordering::Acquire) {
                AdminState::Faulted
            } else {
                g.state
            };
            (
                st,
                g.hold_kind,
                g.hold_owner.clone(),
                g.hold_generation,
                g.held_since.map_or(0, |t| t.elapsed().as_secs()),
                g.in_flight,
                g.waiting,
                g.last_activity.elapsed().as_secs(),
                g.passed,
                g.refused,
                g.hold_count,
                g.release_count,
            )
        };
        let extra = self.extra_metrics.get().map_or_else(AdminExtraMetrics::default, |f| f());
        let waiting = (g_waiting as u64).max(extra.waiting);
        let canon = tools_canon::snapshot();
        let shm_live = host_credit::is_live();
        let shm_mapped = host_credit::is_mapped() && shm_live;
        let ranks_ok = state != AdminState::Faulted
            && shm_live
            && match self.live_probe.get() {
                Some(p) => {
                    let digest_bytes = self
                        .meta
                        .cluster_nonces_sha256
                        .as_deref()
                        .and_then(decode_sha256_hex)
                        .unwrap_or([0u8; 32]);
                    p(self.meta.generation, &digest_bytes, true).is_ok()
                }
                None => true,
            };
        let nonces_json = match self.meta.cluster_nonces_sha256.as_deref() {
            Some(sha) => format!("\"{}\"", json_escape(sha)),
            None => "null".to_string(),
        };
        let hold_owner_json = match hold_owner.as_deref() {
            Some(owner) => format!("\"{}\"", json_escape(owner)),
            None => "null".to_string(),
        };
        format!(
            "{{\"ok\":true,\"state\":\"{}\",\"held\":{},\"hold_kind\":\"{}\",\"hold_owner\":{},\"hold_generation\":{},\
             \"worker_instance_id\":\"{}\",\"require_conditional_release\":{},\
             \"in_flight\":{},\"waiting\":{},\"idle_s\":{},\"held_s\":{},\
             \"passed\":{},\"refused\":{},\"hold_count\":{},\"release_count\":{},\
             \"deploy_tx_id\":\"{}\",\"tx_id\":\"{}\",\"deploy_generation\":{},\"generation\":{},\
             \"world_size\":{},\"startup_digest\":\"{}\",\"startup_nonce_digest\":{},\"cluster_nonces_sha256\":{},\
             \"has_startup_nonces\":{},\"engine_gen\":\"{:016x}\",\"shm_mapped\":{},\"ranks_healthy\":{},\
             \"body_committed_bytes\":{},\"body_materialized_bytes\":{},\"body_inflight_bytes\":{},\
             \"body_rejected_413\":{},\"body_rejected_429\":{},\
             \"tools_json_canonicalized_total\":{},\"tools_json_canonicalized_objs\":{}}}",
            state.as_str(),
            state == AdminState::Held,
            hold_kind.as_str(),
            hold_owner_json,
            hold_generation,
            json_escape(&self.meta.worker_instance_id),
            self.meta.require_conditional_release,
            in_flight,
            waiting,
            idle_s,
            held_s,
            passed,
            refused,
            hold_count,
            release_count,
            json_escape(&self.meta.tx_id),
            json_escape(&self.meta.tx_id),
            self.meta.generation,
            self.meta.generation,
            self.meta.world_size,
            json_escape(&self.meta.startup_digest),
            nonces_json,
            nonces_json,
            self.meta.has_startup_nonces,
            self.meta.engine_gen,
            shm_mapped,
            ranks_ok,
            extra.body_committed_bytes,
            extra.body_materialized_bytes,
            extra.body_committed_bytes.max(extra.body_materialized_bytes),
            extra.body_rejected_413,
            extra.body_rejected_429,
            canon.canonicalized_requests,
            canon.reordered_objects,
        )
    }

    pub fn command(&self, line: &str) -> String {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["status"] => self.status_json(),
            ["hold", n, rest @ ..] => match n.parse::<u64>() {
                Ok(secs) => match self.hold_with_args(Duration::from_secs(secs), rest) {
                    Ok(json) => json,
                    Err(e) => Self::err_json(&e),
                },
                Err(_) => r#"{"ok":false,"error":"usage: hold <idle_s> [named 5-tuple]"}"#.to_string(),
            },
            ["abort_hold", rest @ ..] => match self.abort_hold(rest) {
                Ok(json) => json,
                Err(e) => Self::err_json(&e),
            },
            ["fence_startup_hold", rest @ ..] => match self.fence_startup_hold(rest) {
                Ok(json) => json,
                Err(e) => Self::err_json(&e),
            },
            ["release", rest @ ..] => match self.release(rest) {
                Ok(json) => json,
                Err(e) => Self::err_json(&e),
            },
            _ => r#"{"ok":false,"error":"unknown command; expected: status | hold <idle_s> [...] | abort_hold <5-tuple> | fence_startup_hold <4-tuple> | release [...]"}"#.to_string(),
        }
    }
}

struct ParsedTuple<'a> {
    owner: Option<&'a str>,
    release_kind: Option<&'a str>,
    expected_hold_gen: u64,
    expected_worker_instance_id: &'a str,
    expected_engine_gen: &'a str,
    expected_nonce_digest: &'a str,
}

static GLOBAL_ADMIN: OnceLock<Arc<AdminGate>> = OnceLock::new();

pub fn install_global(gate: Arc<AdminGate>) -> Result<(), String> {
    GLOBAL_ADMIN
        .set(gate)
        .map_err(|_| "admin gate already installed".to_string())
}

pub fn global() -> Option<&'static Arc<AdminGate>> {
    GLOBAL_ADMIN.get()
}

pub fn is_held_global() -> bool {
    GLOBAL_ADMIN.get().is_some_and(|g| g.is_held())
}

pub fn set_faulted_global() {
    if let Some(g) = GLOBAL_ADMIN.get() {
        g.set_faulted();
    }
}

pub struct AdminSocketHandle {
    path: PathBuf,
    sock_dev_ino: (u64, u64),
    lock_path: PathBuf,
    _lock_file: File,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for AdminSocketHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        if let Ok(m) = fs::symlink_metadata(&self.path) {
            if (m.dev(), m.ino()) == self.sock_dev_ino {
                let _ = fs::remove_file(&self.path);
            }
        }
        let _ = fs::remove_file(&self.lock_path);
    }
}

/// Binds `path` with mode `0600` and serves `hold`, `release`, `status` until `shutdown`, fault, or handle drop.
pub fn bind_and_spawn(
    path: PathBuf,
    gate: Arc<AdminGate>,
    shutdown: &'static AtomicBool,
) -> Result<AdminSocketHandle, String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create admin socket dir {}: {e}", parent.display()))?;
    }
    let mut lock_os = path.as_os_str().to_os_string();
    lock_os.push(".lock");
    let lock_path = PathBuf::from(lock_os);
    let lock_file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .mode(0o600)
        .open(&lock_path)
        .map_err(|e| format!("failed to open admin lock {}: {e}", lock_path.display()))?;
    if unsafe { flock(lock_file.as_raw_fd(), LOCK_EX | LOCK_NB) } != 0 {
        return Err(format!(
            "admin socket {} is locked by another live instance",
            path.display()
        ));
    }

    match fs::symlink_metadata(&path) {
        Ok(m) if m.file_type().is_socket() => {
            if UnixStream::connect(&path).is_ok() {
                return Err(format!(
                    "refusing to overwrite active admin socket {}",
                    path.display()
                ));
            }
            fs::remove_file(&path)
                .map_err(|e| format!("failed to remove stale admin socket {}: {e}", path.display()))?;
        }
        Ok(_) => {
            return Err(format!(
                "refusing to overwrite non-socket path {}",
                path.display()
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("admin socket stat {} failed: {e}", path.display())),
    }
    let listener = UnixListener::bind(&path)
        .map_err(|e| format!("failed to bind admin socket {}: {e}", path.display()))?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("chmod 0600 {} failed: {e}", path.display()))?;
    let sock_meta = fs::symlink_metadata(&path)
        .map_err(|e| format!("stat admin socket {} failed: {e}", path.display()))?;
    let sock_dev_ino = (sock_meta.dev(), sock_meta.ino());
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking {} failed: {e}", path.display()))?;

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let active_clients = Arc::new(AtomicUsize::new(0));
    let thread = std::thread::Builder::new()
        .name("ds41-admin-sock".to_string())
        .spawn(move || {
            while !stop_bg.load(Ordering::Acquire)
                && !shutdown.load(Ordering::Acquire)
                && !gate.is_faulted()
            {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        if active_clients.load(Ordering::Acquire) >= 16 {
                            let _ = stream.write_all(b"{\"ok\":false,\"error\":\"too many admin connections\"}\n");
                            continue;
                        }
                        active_clients.fetch_add(1, Ordering::AcqRel);
                        let gate_c = Arc::clone(&gate);
                        let active_c = Arc::clone(&active_clients);
                        if std::thread::Builder::new()
                            .name("ds41-admin-req".to_string())
                            .spawn(move || {
                                struct Dec(Arc<AtomicUsize>);
                                impl Drop for Dec {
                                    fn drop(&mut self) {
                                        self.0.fetch_sub(1, Ordering::AcqRel);
                                    }
                                }
                                let _dec = Dec(active_c);
                                let _ = stream.set_nonblocking(false);
                                let _ = stream.set_read_timeout(Some(Duration::from_secs(1)));
                                let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                                let mut line = String::new();
                                let reply = {
                                    let mut reader = BufReader::new(std::io::Read::take(&mut stream, 1025));
                                    match reader.read_line(&mut line) {
                                        Ok(_) if !line.is_empty() && line.len() <= 1024 && line.ends_with('\n') => {
                                            gate_c.command(line.trim())
                                        }
                                        Ok(_) if !line.is_empty() => {
                                            r#"{"ok":false,"error":"command too long or truncated without newline"}"#
                                                .to_string()
                                        }
                                        _ => r#"{"ok":false,"error":"empty or timed out command"}"#.to_string(),
                                    }
                                };
                                let _ = stream.write_all(reply.as_bytes());
                                let _ = stream.write_all(b"\n");
                                let _ = stream.flush();
                            })
                            .is_err()
                        {
                            active_clients.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            drop(listener);
        })
        .map_err(|e| format!("spawn admin socket thread failed: {e}"))?;

    Ok(AdminSocketHandle {
        path,
        sock_dev_ino,
        lock_path,
        _lock_file: lock_file,
        stop,
        thread: Some(thread),
    })
}

/// All ranks answered for the same engine. `allow_busy`: also with a sample that is a little old, which is what a rank gives
/// while it computes.
fn ranks_healthy(v2: &ffi::Ds41ClusterMemV2, allow_busy: bool) -> bool {
    let busy = |r: usize| {
        allow_busy && v2.rank_status[r] == ffi::DS41_RANK_MEM_BUSY && v2.sampled_mono_ns[r] != 0 && v2.avail_mib[r] > 0
    };
    v2.engine_gen != 0 && (0..4).all(|r| v2.rank_status[r] == ffi::DS41_RANK_MEM_OK || busy(r))
}

/// The gate of this server, with its socket if `--admin-sock` names one.
pub(crate) fn start(
    engine: &Arc<ffi::LoadedEngine>,
    driver: &Arc<crate::EngineDriver>,
    cli: &crate::CliConfig,
) -> Option<AdminSocketHandle> {
    let info = engine.info();
    let engine_gen = engine.runtime_stats().map_or(0, |s| s.engine_gen);
    // Rank 0 of the engine has what the ranks agreed on. Without that the environment has to name it.
    let meta = match engine.cluster_identity() {
        Ok(id) => AdminMeta::from_cluster_identity_with_held(&id, cli.start_held),
        Err(_) => AdminMeta::from_env_with_held(info.startup_digest, engine_gen, cli.start_held),
    };
    let gate = AdminGate::new(cli.start_held, meta);
    let probed = Arc::downgrade(engine);
    let strict = !cli.allow_scaffold;
    let expected_gen = AtomicU64::new(engine_gen);
    gate.set_live_probe(Box::new(move |generation, nonces, allow_busy| {
        let engine = probed.upgrade().ok_or("engine_dropped")?;
        match engine.verify_cluster_release(generation, nonces, 1000) {
            ffi::DS41_OK => {}
            ffi::DS41_ERR_NOT_FOUND if !strict => {}
            rc => return Err(format!("verify_cluster_release_failed:{rc}")),
        }
        let v2 = match engine.cluster_mem_v2() {
            Ok(v2) => v2,
            Err(ffi::DS41_ERR_NOT_FOUND) if !strict => return Ok(()),
            Err(rc) => return Err(format!("cluster_mem_v2_failed:{rc}")),
        };
        if strict && v2.engine_gen == 0 {
            return Err("missing_engine_gen".to_string());
        }
        if strict && !ranks_healthy(&v2, allow_busy) {
            return Err("rank_not_healthy".to_string());
        }
        if v2.rank_status.iter().any(|s| matches!(*s, ffi::DS41_RANK_MEM_DEAD | ffi::DS41_RANK_MEM_FAULTED)) {
            return Err("rank_dead_or_faulted".to_string());
        }
        if v2.engine_gen != 0 {
            // The first one seen counts, if there was none at startup.
            let seen = expected_gen.compare_exchange(0, v2.engine_gen, Ordering::AcqRel, Ordering::Acquire);
            if seen.is_err_and(|first| first != v2.engine_gen) {
                return Err("engine_gen_changed".to_string());
            }
        }
        Ok(())
    }));
    let queue = Arc::downgrade(driver);
    gate.set_extra_metrics(Box::new(move || {
        let (committed, materialized) = host_credit::global().map_or((0, 0), |l| l.snapshot_totals());
        AdminExtraMetrics {
            waiting: queue.upgrade().map_or(0, |d| d.queue_depth()),
            body_committed_bytes: committed,
            body_materialized_bytes: materialized,
            body_rejected_413: body_budget::REJECTED_413.load(Ordering::Relaxed),
            body_rejected_429: body_budget::REJECTED_429.load(Ordering::Relaxed),
        }
    }));
    if let Err(err) = install_global(Arc::clone(&gate)) {
        eprintln!("ds41-serve: {err}");
    }
    let path = cli.admin_sock.clone()?;
    Some(bind_and_spawn(path.clone(), gate, &crate::SHUTDOWN_REQUESTED).unwrap_or_else(|err| {
        eprintln!("ds41-serve: fatal: cannot bind --admin-sock {}: {err}", path.display());
        std::process::exit(1);
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::net::UnixStream;

    fn test_meta() -> AdminMeta {
        let sha = compute_cluster_nonces_sha256([
            "11111111111111111111111111111111",
            "22222222222222222222222222222222",
            "33333333333333333333333333333333",
            "44444444444444444444444444444444",
        ]);
        AdminMeta {
            tx_id: "tx-20261225-01".to_string(),
            generation: 7,
            startup_digest: "0011223344556677".to_string(),
            cluster_nonces_sha256: Some(sha),
            world_size: 4,
            engine_gen: 42,
            worker_instance_id: xs_contract::worker_instance_id().to_string(),
            require_conditional_release: true,
            has_startup_nonces: true,
        }
    }

    #[test]
    fn start_held_hold_release_and_rank_restart_rejection() {
        let dir = std::env::temp_dir().join(format!("ds41-admin-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let meta = test_meta();
        let sha = meta.cluster_nonces_sha256.clone().unwrap();
        let expected_bytes = decode_sha256_hex(&sha).unwrap();
        assert!(meta.has_startup_nonces);
        let gate = AdminGate::new(true, meta);
        let simulated_rank2_restarted = Arc::new(AtomicBool::new(false));
        let simulated_rank_busy = Arc::new(AtomicBool::new(false));
        let flag_c = Arc::clone(&simulated_rank2_restarted);
        let busy_c = Arc::clone(&simulated_rank_busy);
        gate.set_live_probe(Box::new(move |gen, digest, allow_busy| {
            if gen != 7 {
                return Err(format!("live probe generation mismatch: {gen}"));
            }
            if digest != &expected_bytes {
                return Err("live probe digest mismatch".to_string());
            }
            if flag_c.load(Ordering::Acquire) {
                return Err("live 4-rank probe detected rank 2 restart".to_string());
            }
            if busy_c.load(Ordering::Acquire) && !allow_busy {
                return Err("rank_not_healthy".to_string());
            }
            Ok(())
        }));
        assert_eq!(gate.state(), AdminState::Held);
        assert!(gate.try_begin_request().is_err());

        let wid = gate.meta().worker_instance_id.clone();

        // Transient BUSY rank must still be rejected by strict conditional release, while live status stays healthy!
        simulated_rank_busy.store(true, Ordering::Release);
        let r_busy_rel = gate.command(&format!(
            "release tx-20261225-01 7 0011223344556677 {sha} release_kind=startup expected_hold_gen=0 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(r_busy_rel.contains(r#""ok":false"#) && r_busy_rel.contains("rank_not_healthy"), "{r_busy_rel}");
        assert!(gate.status_json().contains(r#""ranks_healthy":true"#));
        simulated_rank_busy.store(false, Ordering::Release);

        // Bare release must be rejected when conditional release is required.
        let r0 = gate.command("release");
        assert!(r0.contains(r#""ok":false"#), "{r0}");
        assert_eq!(gate.state(), AdminState::Held);

        // Wrong startup_nonce_digest must be rejected.
        let bad_sha = "f".repeat(64);
        let r_bad = gate.command(&format!(
            "release tx-20261225-01 7 0011223344556677 {bad_sha}"
        ));
        assert!(r_bad.contains(r#""ok":false"#), "{r_bad}");
        assert_eq!(gate.state(), AdminState::Held);

        // Simulate rank 2 restarting BEFORE release -> live 4-rank probe rejects WITHOUT reading local rank1..3 files!
        simulated_rank2_restarted.store(true, Ordering::Release);
        let r_restarted = gate.command(&format!(
            "release tx-20261225-01 7 0011223344556677 {sha} release_kind=startup expected_hold_gen=0 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(r_restarted.contains(r#""ok":false"#) && r_restarted.contains("restart"), "{r_restarted}");
        assert_eq!(gate.state(), AdminState::Held);

        // Healthy 4-rank live probe: Form-1 unnamed release on HoldKind::Startup MUST fail!
        simulated_rank2_restarted.store(false, Ordering::Release);
        let r_form1_rejected = gate.command(&format!(
            "release tx-20261225-01 7 0x0011223344556677 {sha}"
        ));
        assert!(
            r_form1_rejected.contains(r#""ok":false"#)
                && r_form1_rejected.contains("startup_hold_requires_incarnation_tuple"),
            "{r_form1_rejected}"
        );
        assert_eq!(gate.state(), AdminState::Held);

        // Form-2 incarnation-bound startup release succeeds!
        let r_ok = gate.command(&format!(
            "release tx-20261225-01 7 0x0011223344556677 {sha} release_kind=startup expected_hold_gen=0 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert_eq!(r_ok, r#"{"ok":true,"state":"serving","changed":true,"hold_generation":1}"#);
        assert_eq!(gate.state(), AdminState::Serving);

        // Live request blocks hold <idle_s>; once dropped, hold 0 succeeds as OperatorAnonymous.
        let guard = gate.try_begin_request().unwrap();
        assert!(gate.command("hold 0").contains(r#""ok":false"#));
        drop(guard);
        let r_anon = gate.command("hold 0");
        assert!(
            r_anon.contains(r#""ok":true"#)
                && r_anon.contains(r#""hold_kind":"operator_anonymous""#)
                && r_anon.contains(r#""hold_generation":2"#),
            "{r_anon}"
        );

        // Socket binding 0600 + status JSON check.
        static STOP: AtomicBool = AtomicBool::new(false);
        let sock_path = dir.join("front.admin.sock");
        let handle = bind_and_spawn(sock_path.clone(), Arc::clone(&gate), &STOP).unwrap();
        let mode = fs::metadata(&sock_path).unwrap().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let mut cli = UnixStream::connect(&sock_path).unwrap();
        cli.write_all(b"status\n").unwrap();
        let mut resp = String::new();
        std::io::Read::read_to_string(&mut cli, &mut resp).unwrap();
        let j = parse_json(resp.trim()).unwrap();
        assert_eq!(j.get("state").and_then(JsonVal::as_str), Some("held"));
        assert_eq!(
            j.get("startup_nonce_digest").and_then(JsonVal::as_str),
            Some(sha.as_str())
        );
        assert_eq!(j.get("hold_count").and_then(JsonVal::as_f64), Some(2.0));

        STOP.store(true, Ordering::Release);
        drop(handle);
        assert!(!sock_path.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpp_rust_startup_nonce_digest_and_receipt_interop() {
        // Exact known-answer vector verified byte-for-byte against C++ ds41::startup_nonce::compute_digest
        // and Python3 hashlib.sha256("ds41-startup-nonce-v1\0" || LE32(4) || rank0..3).
        let n0 = "01010101010101010101010101010101";
        let n1 = "02020202020202020202020202020202";
        let n2 = "03030303030303030303030303030303";
        let n3 = "04040404040404040404040404040404";
        let expected_hex = "74d56d759b41c9321bef17b3b6e53c1982e0ad98020863b40cb88a57adb9ea61";
        assert_eq!(compute_cluster_nonces_sha256([n0, n1, n2, n3]), expected_hex);
        assert!(compute_startup_nonce_digest(&["0101010101010101010101010101010A"]).is_err());

        // Parse 4 receipts formatted identically to C++ ds41::startup_nonce::format_rank_receipt_json.
        let nonces = [n0, n1, n2, n3];
        let mut parsed = Vec::new();
        for (r, nonce) in nonces.iter().enumerate() {
            let json_str = format!(
                r#"{{"rank":{r},"world_size":4,"pid":12345,"engine_gen":99,"receipt_seq":3,"startup_digest":"0123456789abcdef","deploy_tx_id":"tx-optb-r1","tx_id":"tx-optb-r1","deploy_generation":17,"generation":17,"release_digest":"","instance_nonce":"{nonce}","startup_nonce_digest":"{expected_hex}","cluster_nonces_sha256":"{expected_hex}","vision_mode":2,"vision_roce_dir0_bytes":40960,"vision_roce_dir1_bytes":40960,"vision_tcp_bytes":0,"fault_latch":0}}"#
            );
            let rec = parse_rank_receipt_json(&json_str).expect("C++ receipt must parse cleanly");
            assert_eq!(rec.rank, r as u32);
            assert_eq!(rec.receipt_seq, 3);
            assert_eq!(rec.deploy_tx_id, "tx-optb-r1");
            assert_eq!(rec.deploy_generation, 17);
            assert_eq!(rec.vision_roce_dir0_bytes, 40960);
            parsed.push(rec);
        }
        assert_eq!(verify_cluster_receipts(&parsed).unwrap(), expected_hex);

        // Tampering rank 2's nonce MUST fail cross-rank digest verification.
        let mut tampered = parsed.clone();
        tampered[2].instance_nonce = "ff030303030303030303030303030303".to_string();
        assert!(verify_cluster_receipts(&tampered).is_err());

        // AdminMeta::from_cluster_identity pulls consensus identity directly from C ABI struct.
        let mut cid = crate::ffi::Ds41ClusterIdentity {
            startup_digest: 0x0123456789abcdef,
            deploy_generation: 17,
            engine_gen: 99,
            receipt_seq: 3,
            world_size: 4,
            rank: 0,
            startup_nonce_digest: decode_sha256_hex(expected_hex).unwrap(),
            instance_nonce: [1u8; 16],
            deploy_tx_id: [0; 128],
        };
        for (i, b) in b"tx-optb-r1".iter().enumerate() {
            cid.deploy_tx_id[i] = *b as std::ffi::c_char;
        }
        let meta = AdminMeta::from_cluster_identity(&cid);
        assert_eq!(meta.tx_id, "tx-optb-r1");
        assert_eq!(meta.generation, 17);
        assert_eq!(meta.startup_digest, "0123456789abcdef");
        assert_eq!(meta.cluster_nonces_sha256.as_deref(), Some(expected_hex));
        assert!(meta.has_startup_nonces);
        assert!(meta.require_conditional_release);
    }

    #[test]
    fn r3_m08_deploy_tuple_and_cli_env_held_equivalence() {
        // Both unset allowed when conditional release not required.
        assert!(validate_deploy_tuple(None, None, false).is_ok());
        // Complete tuple allowed in both modes.
        assert!(validate_deploy_tuple(Some("tx-1"), Some("3"), false).is_ok());
        assert!(validate_deploy_tuple(Some("tx-1"), Some("3"), true).is_ok());
        // Incomplete tuples MUST fail!
        assert!(validate_deploy_tuple(None, Some("3"), false).is_err());
        assert!(validate_deploy_tuple(Some(""), Some("3"), true).is_err());
        assert!(validate_deploy_tuple(Some("tx-1"), None, false).is_err());
        assert!(validate_deploy_tuple(Some("tx-1"), Some("0"), true).is_err());
        // Conditional release with empty tuple MUST fail!
        assert!(validate_deploy_tuple(None, None, true).is_err());

        // CLI --start-held=true sets require_conditional_release identically to DS41_START_HELD=1.
        let id = crate::ffi::Ds41ClusterIdentity::default();
        let meta_cli_held = AdminMeta::from_cluster_identity_with_held(&id, true);
        let meta_cli_unheld = AdminMeta::from_cluster_identity_with_held(&id, false);
        assert!(meta_cli_held.require_conditional_release);
        if std::env::var("DS41_START_HELD").as_deref() != Ok("1")
            && std::env::var("DS41_REQUIRE_CONDITIONAL_RELEASE").as_deref() != Ok("1")
            && std::env::var("DS41_DEPLOY_TX_ID").unwrap_or_default().is_empty()
        {
            assert!(!meta_cli_unheld.require_conditional_release);
        }
    }

    #[test]
    fn a_busy_rank_counts_only_with_a_fresh_sample() {
        let ok_v2 = ffi::Ds41ClusterMemV2 {
            engine_gen: 7,
            sample_gen: 1,
            avail_mib: [8000; 4],
            credit_mib: [4000; 4],
            sampled_mono_ns: [1_000_000; 4],
            sampled_unix_ms: [1_700_000_000_000; 4],
            rank_status: [ffi::DS41_RANK_MEM_OK; 4],
        };
        assert!(ranks_healthy(&ok_v2, false));
        assert!(ranks_healthy(&ok_v2, true));

        // Transient GPU-step BUSY with fresh cached sample (<= 8.5s): status OK, release rejected!
        let mut fresh_busy = ok_v2;
        fresh_busy.rank_status = [ffi::DS41_RANK_MEM_BUSY; 4];
        assert!(!ranks_healthy(&fresh_busy, false));
        assert!(ranks_healthy(&fresh_busy, true));

        // First-ever BUSY or expired > 8.5s / persistent worker SHM failure (publish_v2 zeroes mono_ns & avail_mib):
        // MUST fail closed even for status (allow_busy = true)!
        let mut stale_busy = fresh_busy;
        stale_busy.sampled_mono_ns[2] = 0;
        stale_busy.avail_mib[2] = 0;
        assert!(!ranks_healthy(&stale_busy, true));

        let mut zero_avail_busy = fresh_busy;
        zero_avail_busy.avail_mib[1] = 0;
        assert!(!ranks_healthy(&zero_avail_busy, true));

        // DEAD / FAULTED / TIMEOUT / MISSING MUST always fail closed!
        for bad in [
            ffi::DS41_RANK_MEM_DEAD,
            ffi::DS41_RANK_MEM_FAULTED,
            ffi::DS41_RANK_MEM_TIMEOUT,
            ffi::DS41_RANK_MEM_MISSING,
        ] {
            let mut v = ok_v2;
            v.rank_status[3] = bad;
            assert!(!ranks_healthy(&v, false));
            assert!(!ranks_healthy(&v, true));
        }

        let mut no_gen = ok_v2;
        no_gen.engine_gen = 0;
        assert!(!ranks_healthy(&no_gen, true));
    }

    #[test]
    fn incarnation_bound_hold_cas_abort_fence_and_three_form_release() {
        let mut meta = test_meta();
        let sha = meta.cluster_nonces_sha256.clone().unwrap();
        let wid = meta.worker_instance_id.clone();

        // 1. Startup hold: Form-1 rejected, fence_startup_hold advances gen 0 -> 1, Startup->Named adoption works.
        let gate_startup = AdminGate::new(true, meta.clone());
        let st_j = parse_json(&gate_startup.status_json()).unwrap();
        assert_eq!(st_j.get("hold_kind").and_then(JsonVal::as_str), Some("startup"));
        assert_eq!(st_j.get("hold_generation").and_then(JsonVal::as_f64), Some(0.0));
        assert_eq!(st_j.get("worker_instance_id").and_then(JsonVal::as_str), Some(wid.as_str()));

        let f1 = gate_startup.command(&format!("release tx-20261225-01 7 0011223344556677 {sha}"));
        assert!(f1.contains("startup_hold_requires_incarnation_tuple"), "{f1}");

        // fence_startup_hold bumps gen 0 -> 1, blocking delayed Form-2 release with expected_hold_gen=0
        let fenced = gate_startup.command(&format!(
            "fence_startup_hold expected_hold_gen=0 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(fenced.contains(r#""fenced":true"#) && fenced.contains(r#""hold_generation":1"#), "{fenced}");
        let stale_f2 = gate_startup.command(&format!(
            "release tx-20261225-01 7 0011223344556677 {sha} release_kind=startup expected_hold_gen=0 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(stale_f2.contains("hold_generation_mismatch"), "{stale_f2}");
        let post_fence_legacy = gate_startup.command(&format!("release tx-20261225-01 7 0011223344556677 {sha}"));
        assert!(post_fence_legacy.contains("startup_hold_requires_incarnation_tuple"), "{post_fence_legacy}");

        // Adopt Startup -> Named at gen 1 -> gen 2
        let adopted = gate_startup.command(&format!(
            "hold 0 owner=ctrl-a expected_hold_gen=1 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(adopted.contains(r#""adopted_startup_hold":true"#) && adopted.contains(r#""hold_generation":2"#), "{adopted}");
        // Lost-ack replay with g0 = 1 or 2 succeeds idempotently
        let replay = gate_startup.command(&format!(
            "hold 0 owner=ctrl-a expected_hold_gen=1 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(replay.contains(r#""changed":false"#) && replay.contains(r#""hold_generation":2"#), "{replay}");

        // abort_hold with g0=1 returns already_acquired
        let ab_acq = gate_startup.command(&format!(
            "abort_hold owner=ctrl-a expected_hold_gen=1 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(ab_acq.contains("already_acquired") && ab_acq.contains(r#""hold_generation":2"#), "{ab_acq}");

        // Form-3 named release with missing/stale 4-tuple rejected when require_conditional_release=true
        let missing_4t = gate_startup.command(&format!(
            "release owner=ctrl-a expected_hold_gen=2 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(missing_4t.contains(r#""ok":false"#), "{missing_4t}");

        // Valid Form-3 named release transitions 2 -> 3, then lost-ack replay is read-only changed:false
        let rel_ok = gate_startup.command(&format!(
            "release tx-20261225-01 7 0011223344556677 {sha} owner=ctrl-a expected_hold_gen=2 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(rel_ok.contains(r#""changed":true"#) && rel_ok.contains(r#""hold_generation":3"#), "{rel_ok}");
        let rel_rep = gate_startup.command(&format!(
            "release tx-20261225-01 7 0011223344556677 {sha} owner=ctrl-a expected_hold_gen=2 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(rel_rep.contains(r#""changed":false"#) && rel_rep.contains(r#""hold_generation":3"#), "{rel_rep}");

        // 2. OperatorAnonymous hold cannot be stolen by named hold or released by Form-3 owner
        let op_hold = gate_startup.command("hold 0");
        assert!(op_hold.contains(r#""hold_kind":"operator_anonymous""#) && op_hold.contains(r#""hold_generation":4"#), "{op_hold}");
        let steal = gate_startup.command(&format!(
            "hold 0 owner=ctrl-b expected_hold_gen=4 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(steal.contains("already_held_by_other"), "{steal}");
        let steal_rel = gate_startup.command(&format!(
            "release tx-20261225-01 7 0011223344556677 {sha} owner=ctrl-b expected_hold_gen=4 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(steal_rel.contains("cannot_release_anonymous_hold_with_named_owner"), "{steal_rel}");
        // Form-1 legacy release works on OperatorAnonymous
        let op_rel = gate_startup.command(&format!("release tx-20261225-01 7 0011223344556677 {sha}"));
        assert!(op_rel.contains(r#""state":"serving""#) && op_rel.contains(r#""hold_generation":5"#), "{op_rel}");

        // 3. abort_hold before arrival advances gen 5 -> 6 and permanently fences delayed hold
        let ab_ok = gate_startup.command(&format!(
            "abort_hold owner=ctrl-c expected_hold_gen=5 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(ab_ok.contains(r#""aborted":true"#) && ab_ok.contains(r#""hold_generation":6"#), "{ab_ok}");
        let fenced_hold = gate_startup.command(&format!(
            "hold 0 owner=ctrl-c expected_hold_gen=5 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(fenced_hold.contains("hold_aborted"), "{fenced_hold}");

        // 4. Incarnation mismatch returns structured JSON error (including non-16-hex engine_gen)
        let short_egen = gate_startup.command(&format!(
            "hold 0 owner=ctrl-c expected_hold_gen=6 expected_worker_instance_id={wid} expected_engine_gen=2a expected_nonce_digest={sha}"
        ));
        assert!(short_egen.contains("incarnation_mismatch"), "{short_egen}");
        let bad_inc = gate_startup.command(&format!(
            "hold 0 owner=ctrl-c expected_hold_gen=6 expected_worker_instance_id={} expected_engine_gen=000000000000002a expected_nonce_digest={sha}",
            "0".repeat(32)
        ));
        assert!(bad_inc.contains("incarnation_mismatch") && bad_inc.contains(&wid) && bad_inc.contains("000000000000002a"), "{bad_inc}");

        // 5. Startup Form-2 lost-ack replay, supersession, and legacy rejection after fencing.
        let gate_f2 = AdminGate::new(true, meta.clone());
        let rel_f2 = gate_f2.command(&format!(
            "release tx-20261225-01 7 0011223344556677 {sha} release_kind=startup expected_hold_gen=0 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(rel_f2.contains(r#""changed":true"#) && rel_f2.contains(r#""hold_generation":1"#), "{rel_f2}");
        let rel_f2_replay = gate_f2.command(&format!(
            "release tx-20261225-01 7 0011223344556677 {sha} release_kind=startup expected_hold_gen=0 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(rel_f2_replay.contains(r#""changed":false"#) && rel_f2_replay.contains(r#""hold_generation":1"#), "{rel_f2_replay}");
        let hold_after_f2 = gate_f2.command(&format!(
            "hold 0 owner=ctrl-d expected_hold_gen=1 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(hold_after_f2.contains(r#""hold_generation":2"#), "{hold_after_f2}");
        let superseded_f2 = gate_f2.command(&format!(
            "release tx-20261225-01 7 0011223344556677 {sha} release_kind=startup expected_hold_gen=0 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(superseded_f2.contains(r#""already_released_superseded":true"#), "{superseded_f2}");

        // 6. require_conditional_release = false still enforces Form-1 vs Form-2 vs Form-3 isolation and 4-tuple validation when supplied
        meta.require_conditional_release = false;
        let gate_uncond = AdminGate::new(true, meta);
        assert!(gate_uncond.command("release").contains("startup_hold_requires_incarnation_tuple"));
        let bad_4t = gate_uncond.command(&format!(
            "release wrong-tx 7 0011223344556677 {sha} release_kind=startup expected_hold_gen=0 expected_worker_instance_id={wid} expected_engine_gen=000000000000002a expected_nonce_digest={sha}"
        ));
        assert!(bad_4t.contains("tx_id mismatch"), "{bad_4t}");
    }
}
