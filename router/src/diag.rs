//! Opt-in bounded local diagnostic capture (disabled by default).
//!
//! Records per-request routing decision traces (`events-YYYYMMDD-HH.jsonl`) and sanitized
//! request JSON bodies (`bodies/YYYYMMDD-HH/<ts_ms>-<req_seq>.json`) locally for short-term
//! cache-drop forensics.
//!
//! Safety & hygiene invariants:
//! - Strictly opt-in (`--diag-capture-dir` / `ROUTER_DIAG_CAPTURE_DIR`); disabled by default.
//! - TTL is hard-capped at `MAX_DIAG_TTL_HOURS` (72h) and enforced by immutable capture
//!   timestamps on an independent wall-clock sweep deadline (never starved by steady traffic).
//! - Total disk usage is strictly gated BEFORE writing BOTH bodies and event lines to `max_mib`,
//!   pruning down to `max_bytes - incoming` oldest-first across record types.
//! - Total in-memory queued/in-flight body bytes are strictly pre-reserved (tracking `Vec::capacity()`)
//!   under `MAX_QUEUED_BODY_BYTES` (32 MiB) and never retain `BodyLease` / `host_credit`.
//! - Never records HTTP headers, API keys, or authorization tokens.
//! - Directories are validated non-symlink `0700` owned by current uid; files are opened with
//!   `O_NOFOLLOW` (`O_EXCL` for new bodies, unlinked on any partial write or event-append error)
//!   and `0600` permissions.
//! - Base64 image payloads are redacted at EVERY size (including short images and JSON-escaped
//!   `data:image\/...` / `\uXXXX` encodings and Anthropic `source.data`) while preserving all
//!   non-image text/JSON byte-for-byte.
//! - Completely non-blocking and fail-open: init errors, full queues, or I/O errors drop only
//!   diagnostics and never block inference or router shutdown.

use crate::budget::ChunkedBody;
use crate::crypto::Blake2b16;
use crate::engine::CandidateTrace;
use crate::protocol::RouteMeta;
use serde::Serialize;
use serde_json::json;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const MIN_DIAG_TTL_HOURS: u64 = 1;
pub const MAX_DIAG_TTL_HOURS: u64 = 72;
pub const DEFAULT_DIAG_TTL_HOURS: u64 = 72;
/// Subtracted from configured TTL so periodic sweeps (e.g. 5m timer + 15s jitter) always
/// delete expired files strictly before the hard `ttl_hours` ceiling even while offline.
pub const DIAG_SWEEP_SAFETY_MARGIN_SECS: u64 = 600;
pub const MIN_DIAG_MAX_MIB: u64 = 64;
pub const MAX_DIAG_MAX_MIB: u64 = 16_384;
pub const DEFAULT_DIAG_MAX_MIB: u64 = 2_048;

pub fn effective_diag_ttl(ttl_hours: u64) -> Duration {
    Duration::from_secs(
        ttl_hours
            .saturating_mul(3600)
            .saturating_sub(DIAG_SWEEP_SAFETY_MARGIN_SECS)
            .max(60),
    )
}

const CHANNEL_CAPACITY: usize = 64;
const MAX_QUEUED_BODY_BYTES: usize = 32 * 1024 * 1024;
const MAX_SINGLE_BODY_BYTES: usize = 8 * 1024 * 1024;
const MAX_REDACT_INPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_CONCURRENT_PREPS: usize = 2;
const REDACT_PROBE_BYTES: usize = 4096;
const SWEEP_INTERVAL: Duration = Duration::from_secs(60);
const SWEEP_WRITE_BYTES_TRIGGER: u64 = 16 * 1024 * 1024;
const DIAG_MARKER_FILE: &str = ".deepseek-router-diag-v1";
const DIAG_MARKER_CONTENT: &[u8] = b"deepseek-router-diag-v1\n";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagCaptureConfig {
    pub dir: PathBuf,
    pub ttl_hours: u64,
    pub max_mib: u64,
}

impl DiagCaptureConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.dir.as_os_str().is_empty() {
            return Err("diag capture dir must not be empty".into());
        }
        if !(MIN_DIAG_TTL_HOURS..=MAX_DIAG_TTL_HOURS).contains(&self.ttl_hours) {
            return Err(format!(
                "diag capture ttl_hours must be in {MIN_DIAG_TTL_HOURS}..={MAX_DIAG_TTL_HOURS}"
            ));
        }
        if !(MIN_DIAG_MAX_MIB..=MAX_DIAG_MAX_MIB).contains(&self.max_mib) {
            return Err(format!(
                "diag capture max_mib must be in {MIN_DIAG_MAX_MIB}..={MAX_DIAG_MAX_MIB}"
            ));
        }
        Ok(())
    }
}

pub fn wall_unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Format UTC `YYYYMMDD-HH` from Unix epoch seconds (Howard Hinnant civil-from-days).
pub fn utc_hour_bucket(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let hour = (unix_secs % 86_400) / 3_600;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}{m:02}{d:02}-{hour:02}")
}

/// Exact inverse of `utc_hour_bucket`: parse UTC `YYYYMMDD-HH` into hour-start Unix seconds.
pub fn parse_utc_hour_bucket_secs(bucket: &str) -> Option<u64> {
    if !bucket.is_ascii() || bucket.len() != 11 || bucket.as_bytes()[8] != b'-' {
        return None;
    }
    let y: i64 = bucket[0..4].parse().ok()?;
    let m: u64 = bucket[4..6].parse().ok()?;
    let d: u64 = bucket[6..8].parse().ok()?;
    let h: u64 = bucket[9..11].parse().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) || h > 23 {
        return None;
    }
    let y_adj = if m <= 2 { y - 1 } else { y };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = (y_adj - era * 400) as u64;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    if days < 0 {
        return None;
    }
    let secs = (days as u64).checked_mul(86_400)?.checked_add(h * 3_600)?;
    if utc_hour_bucket(secs) != bucket {
        return None;
    }
    Some(secs)
}

fn hex_digest(d: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(d.len() * 2);
    for &b in d {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

#[derive(Debug)]
struct QueuedBytesGuard {
    counter: Arc<AtomicUsize>,
    bytes: usize,
}

impl QueuedBytesGuard {
    fn shrink_to(&mut self, actual: usize) {
        if actual < self.bytes {
            let diff = self.bytes - actual;
            self.counter.fetch_sub(diff, Ordering::AcqRel);
            self.bytes = actual;
        }
    }
}

impl Drop for QueuedBytesGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.counter.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

struct PrepSlotGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for PrepSlotGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Prepared request body held until the request is dispatched to a worker (or dropped).
#[derive(Debug)]
pub struct PreparedDiagBody {
    bytes: Option<Vec<u8>>,
    skipped_reason: Option<&'static str>,
    _guard: Option<QueuedBytesGuard>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnchorSample {
    pub hex: String,
    pub bytes: usize,
}

#[derive(Debug, Clone)]
pub struct RouteRecordInput {
    pub dispatch_ts_ms: u64,
    pub req_deadline_ts_ms: Option<u64>,
    pub endpoint: String,
    pub model: String,
    pub model_family: String,
    pub thinking_mode: bool,
    pub effort_budget: String,
    pub is_stream: bool,
    pub effective_lambda: f64,
    pub has_enabled_tools: bool,
    pub session_hash_present: bool,
    pub anchor_skip_reason: &'static str,
    pub body_bytes: usize,
    pub canonical_prompt_bytes: usize,
    pub canonical_image_bytes: usize,
    pub canonical_prompt_lossy: bool,
    pub est_img_rows: usize,
    pub max_tokens: Option<u64>,
    pub folded_strings: u64,
    pub folded_bytes: u64,
    pub anchor_count: usize,
    pub anchor0: Option<AnchorSample>,
    pub anchor1: Option<AnchorSample>,
    pub anchor_last: Option<AnchorSample>,
    pub worker: String,
    pub reason: &'static str,
    pub cost_routing_mode: &'static str,
    pub cost_scoring_version: &'static str,
    pub cost_choice: Option<&'static str>,
    pub match_set_bucket: Option<&'static str>,
    pub warm_nest_used: bool,
    pub warm_nest_changed_winner: bool,
    pub warm_nest_probe_sent: bool,
    pub warm_nest_probe_failover_from: Option<String>,
    pub warm_nest_probe_reject_reason: Option<&'static str>,
    pub warm_nest_probe_reject_ms: Option<f64>,
    pub candidates: Vec<CandidateTrace>,
}

impl RouteRecordInput {
    #[allow(clippy::too_many_arguments)]
    pub fn from_meta(
        dispatch_ts_ms: u64,
        meta: &RouteMeta,
        anchors: &[([u8; 16], usize)],
        body_bytes: usize,
        est_img_rows: usize,
        max_tokens: Option<u64>,
        worker: String,
        reason: &'static str,
        cost_routing_mode: &'static str,
        cost_scoring_version: &'static str,
        cost_choice: Option<&'static str>,
        match_set_bucket: Option<&'static str>,
        warm_nest_changed_winner: bool,
        candidates: Vec<CandidateTrace>,
    ) -> Self {
        let mk = |idx: usize| {
            anchors.get(idx).map(|(h, off)| AnchorSample {
                hex: hex_digest(h),
                bytes: *off,
            })
        };
        let anchor_last = if anchors.len() > 1 {
            mk(anchors.len() - 1)
        } else {
            None
        };
        Self {
            dispatch_ts_ms,
            req_deadline_ts_ms: None,
            endpoint: meta.endpoint.clone(),
            model: meta.model.clone(),
            model_family: meta.model_family.clone(),
            thinking_mode: meta.thinking_mode,
            effort_budget: meta.effort_budget.clone(),
            is_stream: meta.is_stream,
            effective_lambda: meta.effective_lambda,
            has_enabled_tools: meta.has_enabled_tools,
            session_hash_present: meta.session_hash.is_some(),
            anchor_skip_reason: meta.anchor_skip_reason.as_str(),
            body_bytes,
            canonical_prompt_bytes: meta.canonical_prompt_bytes,
            canonical_image_bytes: meta.canonical_image_bytes,
            canonical_prompt_lossy: meta.canonical_prompt_lossy,
            est_img_rows,
            max_tokens,
            folded_strings: meta.folded_strings,
            folded_bytes: meta.folded_bytes,
            anchor_count: anchors.len(),
            anchor0: mk(0),
            anchor1: if anchors.len() > 2 { mk(1) } else { None },
            anchor_last,
            worker,
            reason,
            cost_routing_mode,
            cost_scoring_version,
            cost_choice,
            match_set_bucket,
            warm_nest_used: false,
            warm_nest_changed_winner,
            warm_nest_probe_sent: false,
            warm_nest_probe_failover_from: None,
            warm_nest_probe_reject_reason: None,
            warm_nest_probe_reject_ms: None,
            candidates,
        }
    }

    pub fn with_req_deadline_ts_ms(mut self, deadline_ts_ms: Option<u64>) -> Self {
        self.req_deadline_ts_ms = deadline_ts_ms;
        self
    }

    pub fn with_warm_nest_used(mut self, used: bool) -> Self {
        self.warm_nest_used = used;
        self
    }

    pub fn with_warm_nest_probe(
        mut self,
        probe_sent: bool,
        failover_from: Option<String>,
        reject_reason: Option<&'static str>,
        reject_ms: Option<f64>,
    ) -> Self {
        self.warm_nest_probe_sent = probe_sent;
        self.warm_nest_probe_failover_from = failover_from;
        self.warm_nest_probe_reject_reason = reject_reason;
        self.warm_nest_probe_reject_ms = reject_ms;
        self
    }
}

#[derive(Debug, Clone)]
pub struct ProbeAttemptRecordInput {
    pub req_seq: u64,
    pub ts_ms: u64,
    pub req_deadline_ts_ms: Option<u64>,
    pub endpoint: String,
    pub worker: String,
    pub reason: &'static str,
    pub cost_routing_mode: &'static str,
    pub cost_scoring_version: &'static str,
}

#[derive(Debug, Clone)]
pub struct DoneRecordInput {
    pub req_seq: u64,
    pub worker: String,
    pub reason: &'static str,
    pub status: u16,
    pub exit: &'static str,
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cache_usage: &'static str,
    pub ttft_ms: Option<f64>,
    pub total_ms: f64,
}

enum DiagMsg {
    ProbeAttempt(ProbeAttemptRecordInput),
    Route {
        req_seq: u64,
        info: Box<RouteRecordInput>,
        body: Option<PreparedDiagBody>,
    },
    Done {
        ts_ms: u64,
        info: DoneRecordInput,
    },
}

pub struct DiagCapture {
    events_only: bool,
    tx: Option<SyncSender<DiagMsg>>,
    shutdown: Arc<AtomicBool>,
    next_seq: AtomicU64,
    queued_bytes: Arc<AtomicUsize>,
    active_preps: Arc<AtomicUsize>,
    written_events: Arc<AtomicU64>,
    dropped_events: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
}

impl DiagCapture {
    pub fn start(cfg: DiagCaptureConfig) -> io::Result<Self> {
        Self::start_with_mode(cfg, false)
    }

    pub fn start_with_mode(cfg: DiagCaptureConfig, events_only: bool) -> io::Result<Self> {
        cfg.validate()
            .map_err(|m| io::Error::new(io::ErrorKind::InvalidInput, m))?;
        let marker_lock = ensure_root_dir_and_marker(&cfg.dir)?;
        if !events_only {
            ensure_private_dir(&cfg.dir.join("bodies"))?;
        }

        let run_id = format!("{}-{:x}", wall_unix_now_ms(), std::process::id());
        let (tx, rx) = mpsc::sync_channel::<DiagMsg>(CHANNEL_CAPACITY);
        let shutdown = Arc::new(AtomicBool::new(false));
        let written_events = Arc::new(AtomicU64::new(0));
        let dropped_events = Arc::new(AtomicU64::new(0));
        let w_cnt = written_events.clone();
        let d_cnt = dropped_events.clone();
        let sd = shutdown.clone();

        let worker = thread::Builder::new()
            .name("diag-capture".into())
            .spawn(move || {
                let _lock = marker_lock;
                writer_loop(cfg, run_id, rx, sd, w_cnt, d_cnt, events_only);
            })?;

        Ok(Self {
            events_only,
            tx: Some(tx),
            shutdown,
            next_seq: AtomicU64::new(1),
            queued_bytes: Arc::new(AtomicUsize::new(0)),
            active_preps: Arc::new(AtomicUsize::new(0)),
            written_events,
            dropped_events,
            worker: Some(worker),
        })
    }

    pub fn written_events(&self) -> u64 {
        self.written_events.load(Ordering::Relaxed)
    }

    pub fn dropped_events(&self) -> u64 {
        self.dropped_events.load(Ordering::Relaxed)
    }

    fn try_acquire_prep_slot(&self) -> Option<PrepSlotGuard> {
        let mut cur = self.active_preps.load(Ordering::Acquire);
        loop {
            if cur >= MAX_CONCURRENT_PREPS {
                return None;
            }
            match self.active_preps.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(PrepSlotGuard { counter: self.active_preps.clone() }),
                Err(actual) => cur = actual,
            }
        }
    }

    fn try_reserve_bytes(&self, n: usize) -> Option<QueuedBytesGuard> {
        if n == 0 {
            return Some(QueuedBytesGuard {
                counter: self.queued_bytes.clone(),
                bytes: 0,
            });
        }
        let mut cur = self.queued_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(n)?;
            if next > MAX_QUEUED_BODY_BYTES {
                return None;
            }
            match self.queued_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(QueuedBytesGuard {
                        counter: self.queued_bytes.clone(),
                        bytes: n,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Snapshot and redact the request JSON body under strict pre-reserved RAM & concurrency caps.
    /// Every request passes through the `memchr2` image redactor so short images, escaped
    /// `data:image\/...` / `\uXXXX` URLs, and Anthropic `source.data` blobs are redacted at all sizes.
    pub fn prepare_body(
        &self,
        body: &ChunkedBody,
        has_images: bool,
        has_folded_strings: bool,
    ) -> PreparedDiagBody {
        if self.events_only {
            return PreparedDiagBody { bytes: None, skipped_reason: Some("events_only"), _guard: None };
        }
        if self.shutdown.load(Ordering::Acquire) {
            return PreparedDiagBody {
                bytes: None,
                skipped_reason: Some("shutting_down"),
                _guard: None,
            };
        }
        let Some(_prep_slot) = self.try_acquire_prep_slot() else {
            return PreparedDiagBody {
                bytes: None,
                skipped_reason: Some("prep_busy"),
                _guard: None,
            };
        };
        if body.len() > MAX_REDACT_INPUT_BYTES {
            return PreparedDiagBody {
                bytes: None,
                skipped_reason: Some("raw_too_large"),
                _guard: None,
            };
        }

        // Pre-reserve the exact output cap + probe scratch BEFORE scanning or allocating.
        let out_cap = body.len().saturating_add(1024).min(MAX_SINGLE_BODY_BYTES);
        let pre_reserve = out_cap.saturating_add(REDACT_PROBE_BYTES);
        let Some(mut guard) = self.try_reserve_bytes(pre_reserve) else {
            return PreparedDiagBody {
                bytes: None,
                skipped_reason: Some("queue_ram_cap"),
                _guard: None,
            };
        };
        match redact_b64_images_chunked(body, has_images, has_folded_strings, out_cap) {
            Some(mut redacted) => {
                redacted.shrink_to_fit();
                // Charge full retained capacity (never undercount spare Vec allocation).
                let retained = redacted.capacity();
                if retained <= guard.bytes {
                    guard.shrink_to(retained);
                }
                PreparedDiagBody {
                    bytes: Some(redacted),
                    skipped_reason: None,
                    _guard: Some(guard),
                }
            }
            None => PreparedDiagBody {
                bytes: None,
                skipped_reason: Some("body_too_large"),
                _guard: None,
            },
        }
    }

    pub fn reserve_req_seq(&self) -> u64 {
        self.next_seq.fetch_add(1, Ordering::Relaxed)
    }

    pub fn record_probe_attempt(&self, info: ProbeAttemptRecordInput) {
        if let Some(ref tx) = self.tx {
            match tx.try_send(DiagMsg::ProbeAttempt(info)) {
                Ok(()) => {}
                Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                    self.dropped_events.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    pub fn record_route(&self, info: RouteRecordInput, body: Option<PreparedDiagBody>) -> u64 {
        let req_seq = self.reserve_req_seq();
        self.record_route_with_seq(req_seq, info, body)
    }

    pub fn record_route_with_seq(
        &self,
        req_seq: u64,
        info: RouteRecordInput,
        body: Option<PreparedDiagBody>,
    ) -> u64 {
        if let Some(ref tx) = self.tx {
            match tx.try_send(DiagMsg::Route {
                req_seq,
                info: Box::new(info),
                body,
            }) {
                Ok(()) => {}
                Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                    self.dropped_events.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        req_seq
    }

    pub fn record_done(&self, info: DoneRecordInput) {
        if let Some(ref tx) = self.tx {
            let ts_ms = wall_unix_now_ms();
            match tx.try_send(DiagMsg::Done { ts_ms, info }) {
                Ok(()) => {}
                Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                    self.dropped_events.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
}

impl Drop for DiagCapture {
    fn drop(&mut self) {
        // Non-blocking shutdown: signal the background writer to exit without draining queued
        // records and detach its handle so a stalled mount can never hang router exit.
        self.shutdown.store(true, Ordering::Release);
        self.tx.take();
        let _ = self.worker.take();
    }
}

fn ensure_private_dir(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        if fs::symlink_metadata(path).is_err() {
            fs::DirBuilder::new().recursive(true).mode(0o700).create(path)?;
        }
        let meta = fs::symlink_metadata(path)?;
        if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("diag path must be a non-symlink directory: {}", path.display()),
            ));
        }
        let euid = unsafe { libc::geteuid() };
        if meta.uid() != euid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("diag dir uid {} does not match euid {}", meta.uid(), euid),
            ));
        }
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
        let after = fs::symlink_metadata(path)?;
        if after.file_type().is_symlink() || !after.file_type().is_dir() || (after.mode() & 0o077) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("diag dir permissions not private: {}", path.display()),
            ));
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(path)
    }
}

fn open_private_append(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
        let f = opts.open(path)?;
        let meta = f.metadata()?;
        let euid = unsafe { libc::geteuid() };
        if !meta.file_type().is_file() || meta.uid() != euid || (meta.mode() & 0o077) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("diag event file is not a private regular file: {}", path.display()),
            ));
        }
        Ok(f)
    }
    #[cfg(not(unix))]
    {
        opts.open(path)
    }
}

fn write_private_file_new(path: &Path, data: &[u8]) -> io::Result<()> {
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    let mut f = opts.open(path)?;
    if let Err(e) = f.write_all(data) {
        drop(f);
        let _ = fs::remove_file(path);
        return Err(e);
    }
    advise_cold(&f);
    Ok(())
}

#[cfg(unix)]
fn open_dir_nofollow(path: &Path) -> io::Result<std::os::fd::OwnedFd> {
    use std::ffi::CString;
    use std::os::fd::FromRawFd;
    use std::os::unix::ffi::OsStrExt;
    let cpath = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "diag path contains NUL"))?;
    let fd = unsafe {
        libc::open(
            cpath.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })
}

#[cfg(unix)]
fn openat_dir_nofollow(dir_fd: std::os::fd::RawFd, name: &str) -> io::Result<std::os::fd::OwnedFd> {
    use std::ffi::CString;
    use std::os::fd::FromRawFd;
    if name.contains('/') || name == "." || name == ".." {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid diag subdir name"));
    }
    let cname = CString::new(name)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "diag name contains NUL"))?;
    let fd = unsafe {
        libc::openat(
            dir_fd,
            cname.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })
}

#[cfg(unix)]
fn fstat_fd(fd: std::os::fd::RawFd) -> io::Result<libc::stat> {
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    if unsafe { libc::fstat(fd, st.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { st.assume_init() })
}

#[cfg(unix)]
fn fstatat_nofollow(dir_fd: std::os::fd::RawFd, name: &str) -> io::Result<libc::stat> {
    use std::ffi::CString;
    let cname = CString::new(name)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "diag name contains NUL"))?;
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    if unsafe { libc::fstatat(dir_fd, cname.as_ptr(), st.as_mut_ptr(), libc::AT_SYMLINK_NOFOLLOW) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { st.assume_init() })
}

#[cfg(unix)]
fn unlinkat_name(dir_fd: std::os::fd::RawFd, name: &str, flags: libc::c_int) -> io::Result<()> {
    use std::ffi::CString;
    if name.contains('/') || name == "." || name == ".." {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid diag entry name"));
    }
    let cname = CString::new(name)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "diag name contains NUL"))?;
    if unsafe { libc::unlinkat(dir_fd, cname.as_ptr(), flags) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(unix)]
fn open_validated_root_dir(dir: &Path) -> io::Result<std::os::fd::OwnedFd> {
    use std::ffi::CString;
    use std::io::Read;
    use std::os::fd::{AsRawFd, FromRawFd};

    let dir_fd = open_dir_nofollow(dir)?;
    let dst = fstat_fd(dir_fd.as_raw_fd())?;
    let euid = unsafe { libc::geteuid() };
    if dst.st_uid != euid || (dst.st_mode & 0o077) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "diag capture dir has wrong owner or permissions",
        ));
    }

    let cmarker = CString::new(DIAG_MARKER_FILE).unwrap();
    let mfd = unsafe {
        libc::openat(
            dir_fd.as_raw_fd(),
            cmarker.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if mfd < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut mf = unsafe { File::from_raw_fd(mfd) };
    let mst = fstat_fd(mf.as_raw_fd())?;
    if (mst.st_mode & libc::S_IFMT) != libc::S_IFREG {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "diag ownership marker is not a regular file",
        ));
    }
    if mst.st_uid != euid || (mst.st_mode & 0o077) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "diag ownership marker has wrong owner or permissions",
        ));
    }
    let mut buf = [0u8; 64];
    let n = mf.read(&mut buf)?;
    if &buf[..n] != DIAG_MARKER_CONTENT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "diag ownership marker content mismatch",
        ));
    }
    Ok(dir_fd)
}

fn verify_diag_marker(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        let _ = open_validated_root_dir(dir)?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let marker = dir.join(DIAG_MARKER_FILE);
        let meta = fs::symlink_metadata(&marker)?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "diag ownership marker is not a regular file",
            ));
        }
        let data = fs::read(&marker)?;
        if data != DIAG_MARKER_CONTENT {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "diag ownership marker content mismatch",
            ));
        }
        Ok(())
    }
}

/// One-shot retention sweep sharing the exact same marker/owner/mode/non-symlink
/// validation and filename rules as live capture. Intended for standalone systemd timer use
/// so TTL expiry and unlink/permission failures always surface to systemd whether the router
/// is running or stopped. Safe to run concurrently with a live writer because it only unlinks
/// immutable expired files (`>= effective_diag_ttl`) and treats `ENOENT` races as already gone.
pub fn sweep_once(dir: &Path, ttl_hours: u64, now: SystemTime) -> io::Result<u64> {
    if !(MIN_DIAG_TTL_HOURS..=MAX_DIAG_TTL_HOURS).contains(&ttl_hours) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("diag capture ttl_hours must be in {MIN_DIAG_TTL_HOURS}..={MAX_DIAG_TTL_HOURS}"),
        ));
    }
    match fs::symlink_metadata(dir) {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    }
    let (rem, failed) = prune_diag_dir_inner(dir, effective_diag_ttl(ttl_hours), u64::MAX, now)?;
    if failed > 0 {
        return Err(io::Error::other(format!(
            "failed to remove {failed} expired diag capture file(s)"
        )));
    }
    Ok(rem)
}

fn ensure_root_dir_and_marker(dir: &Path) -> io::Result<File> {
    // Validate existing directory AND any existing marker BEFORE changing any permissions
    // so a refused directory is never chmodded.
    if let Ok(meta) = fs::symlink_metadata(dir) {
        if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("diag path must be a non-symlink directory: {}", dir.display()),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let euid = unsafe { libc::geteuid() };
            if meta.uid() != euid {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("diag dir uid {} does not match euid {}", meta.uid(), euid),
                ));
            }
        }
        let marker = dir.join(DIAG_MARKER_FILE);
        if fs::symlink_metadata(&marker).is_ok() {
            verify_diag_marker(dir)?;
        } else if fs::read_dir(dir)?.next().is_some() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("refusing to use non-empty directory without {DIAG_MARKER_FILE}"),
            ));
        }
    }
    ensure_private_dir(dir)?;
    ensure_diag_marker(dir)?;
    acquire_marker_lock(dir)
}

fn acquire_marker_lock(dir: &Path) -> io::Result<File> {
    let marker = dir.join(DIAG_MARKER_FILE);
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let f = opts.open(&marker)?;
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "diag capture directory is already locked by another writer",
            ));
        }
    }
    Ok(f)
}

fn append_private_line(path: &Path, buf: &[u8]) -> io::Result<()> {
    let mut f = open_private_append(path)?;
    let pre_len = f.metadata()?.len();
    if let Err(e) = f.write_all(buf) {
        let _ = f.set_len(pre_len);
        return Err(e);
    }
    Ok(())
}

fn ensure_diag_marker(dir: &Path) -> io::Result<()> {
    let marker = dir.join(DIAG_MARKER_FILE);
    if fs::symlink_metadata(&marker).is_ok() {
        return verify_diag_marker(dir);
    }
    // Refuse to adopt a pre-existing non-empty directory that lacks our ownership marker,
    // so retention sweeps can never touch unrelated application files.
    if fs::read_dir(dir)?.next().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("refusing to use non-empty directory without {DIAG_MARKER_FILE}"),
        ));
    }
    write_private_file_new(&marker, DIAG_MARKER_CONTENT)
}

fn serialize_route_line(
    run_id: &str,
    req_seq: u64,
    info: &RouteRecordInput,
    body_rel: Option<&str>,
    body_skipped: Option<&str>,
) -> io::Result<Vec<u8>> {
    let mut line = json!({
        "event": "route",
        "run_id": run_id,
        "ts_ms": info.dispatch_ts_ms,
        "req_seq": req_seq,
        "endpoint": info.endpoint,
        "model": info.model,
        "model_family": info.model_family,
        "thinking_mode": info.thinking_mode,
        "effort_budget": info.effort_budget,
        "is_stream": info.is_stream,
        "effective_lambda": info.effective_lambda,
        "has_enabled_tools": info.has_enabled_tools,
        "session_hash_present": info.session_hash_present,
        "anchor_skip_reason": info.anchor_skip_reason,
        "body_bytes": info.body_bytes,
        "canonical_prompt_bytes": info.canonical_prompt_bytes,
        "canonical_image_bytes": info.canonical_image_bytes,
        "canonical_prompt_lossy": info.canonical_prompt_lossy,
        "est_img_rows": info.est_img_rows,
        "max_tokens": info.max_tokens,
        "folded_strings": info.folded_strings,
        "folded_bytes": info.folded_bytes,
        "anchor_count": info.anchor_count,
        "anchor0": info.anchor0,
        "anchor1": info.anchor1,
        "anchor_last": info.anchor_last,
        "worker": info.worker,
        "reason": info.reason,
        "cost_routing_mode": info.cost_routing_mode,
        "cost_scoring_version": info.cost_scoring_version,
        "cost_choice": info.cost_choice,
        "match_set_bucket": info.match_set_bucket,
        "warm_nest_used": info.warm_nest_used,
        "warm_nest_changed_winner": info.warm_nest_changed_winner,
        "warm_nest_probe_sent": info.warm_nest_probe_sent,
        "warm_nest_probe_failover_from": info.warm_nest_probe_failover_from,
        "warm_nest_probe_reject_reason": info.warm_nest_probe_reject_reason,
        "warm_nest_probe_reject_ms": info.warm_nest_probe_reject_ms,
        "candidates": info.candidates,
        "body_file": body_rel,
        "body_skipped": body_skipped,
    });
    line["req_deadline_ts_ms"] = json!(info.req_deadline_ts_ms);
    let mut buf = serde_json::to_vec(&line).map_err(io::Error::other)?;
    buf.push(b'\n');
    Ok(buf)
}

fn serialize_probe_attempt_line(run_id: &str, info: &ProbeAttemptRecordInput) -> io::Result<Vec<u8>> {
    let line = json!({
        "event": "probe_attempt",
        "run_id": run_id,
        "ts_ms": info.ts_ms,
        "req_deadline_ts_ms": info.req_deadline_ts_ms,
        "req_seq": info.req_seq,
        "endpoint": info.endpoint,
        "worker": info.worker,
        "reason": info.reason,
        "cost_routing_mode": info.cost_routing_mode,
        "cost_scoring_version": info.cost_scoring_version,
        "warm_nest_probe_sent": true,
    });
    let mut buf = serde_json::to_vec(&line).map_err(io::Error::other)?;
    buf.push(b'\n');
    Ok(buf)
}

fn serialize_done_line(run_id: &str, ts_ms: u64, info: &DoneRecordInput) -> io::Result<Vec<u8>> {
    let line = json!({
        "event": "done",
        "run_id": run_id,
        "ts_ms": ts_ms,
        "req_seq": info.req_seq,
        "worker": info.worker,
        "reason": info.reason,
        "status": info.status,
        "exit": info.exit,
        "prompt_tokens": info.prompt_tokens,
        "cached_tokens": info.cached_tokens,
        "output_tokens": info.output_tokens,
        "cache_usage": info.cache_usage,
        "ttft_ms": info.ttft_ms,
        "total_ms": info.total_ms,
    });
    let mut buf = serde_json::to_vec(&line).map_err(io::Error::other)?;
    buf.push(b'\n');
    Ok(buf)
}

/// Select numeric fields explicitly. New model, worker, anchor or body metadata
/// cannot enter this format implicitly when the full diagnostic schema grows.
fn numeric_event(msg: &DiagMsg) -> serde_json::Value {
    match msg {
        DiagMsg::ProbeAttempt(info) => json!({
            "event": "probe_attempt", "ts_ms": info.ts_ms, "req_seq": info.req_seq,
            "req_deadline_ts_ms": info.req_deadline_ts_ms
        }),
        DiagMsg::Route { req_seq, info, .. } => json!({
            "event": "route", "ts_ms": info.dispatch_ts_ms, "req_seq": req_seq,
            "is_stream": info.is_stream, "thinking_mode": info.thinking_mode,
            "body_bytes": info.body_bytes, "est_img_rows": info.est_img_rows,
            "max_tokens": info.max_tokens, "anchor_count": info.anchor_count,
            "warm_nest_used": info.warm_nest_used,
            "warm_nest_probe_sent": info.warm_nest_probe_sent,
            "warm_nest_probe_reject_ms": info.warm_nest_probe_reject_ms,
            "candidates": info.candidates.iter().map(|c| json!({
                "score_ms": c.score_ms, "wait_ms": c.wait_ms, "recompute_ms": c.recompute_ms,
                "matched_bytes": c.matched_bytes, "new_tokens": c.new_tokens,
                "decode_contention_ms": c.decode_contention_ms,
                "est_out_tokens": c.est_out_tokens
            })).collect::<Vec<_>>()
        }),
        DiagMsg::Done { ts_ms, info } => json!({
            "event": "done", "ts_ms": ts_ms, "req_seq": info.req_seq,
            "status": info.status, "prompt_tokens": info.prompt_tokens,
            "cached_tokens": info.cached_tokens, "output_tokens": info.output_tokens,
            "ttft_ms": info.ttft_ms, "total_ms": info.total_ms
        }),
    }
}

// An hourly file may already have been removed by quota enforcement. Reopen
// only existing private regular files. Keeping an fd across sweeps would pin
// unlinked data and defeat the writer's disk limit.
#[cfg(target_os = "linux")]
fn advise_rotated_log(dir: &Path, hour: u64) {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let bucket = utc_hour_bucket(hour * 3600);
    let path = dir.join(format!("events-{bucket}.jsonl"));
    if let Ok(file) = OpenOptions::new().write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(path)
    {
        if file.metadata().is_ok_and(|m| m.is_file() && m.uid() == unsafe { libc::geteuid() }
                                      && m.mode() & 0o077 == 0) {
            advise_cold(&file);
        }
    }
}

fn advise_cold(_file: &File) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        if _file.sync_data().is_ok() {
            unsafe { libc::posix_fadvise(_file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED); }
        }
    }
}

fn writer_loop(
    cfg: DiagCaptureConfig,
    run_id: String,
    rx: mpsc::Receiver<DiagMsg>,
    shutdown: Arc<AtomicBool>,
    written_events: Arc<AtomicU64>,
    dropped_events: Arc<AtomicU64>,
    events_only: bool,
) {
    #[cfg(target_os = "linux")]
    let mut previous_hour = None;
    let ttl = effective_diag_ttl(cfg.ttl_hours);
    let max_bytes = cfg.max_mib.saturating_mul(1024 * 1024);
    let mut est_dir_bytes = prune_diag_dir(&cfg.dir, ttl, max_bytes, SystemTime::now()).unwrap_or(max_bytes);
    let mut bytes_since_sweep: u64 = 0;
    let mut next_sweep = Instant::now() + SWEEP_INTERVAL;

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let now_inst = Instant::now();
        if now_inst >= next_sweep {
            if let Ok(rem) = prune_diag_dir(&cfg.dir, ttl, max_bytes, SystemTime::now()) {
                est_dir_bytes = rem;
            }
            bytes_since_sweep = 0;
            next_sweep = Instant::now() + SWEEP_INTERVAL;
        }
        let wait = next_sweep.saturating_duration_since(Instant::now());
        match rx.recv_timeout(wait) {
            Ok(msg) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                let ts_ms = match &msg {
                    DiagMsg::ProbeAttempt(info) => info.ts_ms,
                    DiagMsg::Route { info, .. } => info.dispatch_ts_ms,
                    DiagMsg::Done { ts_ms, .. } => *ts_ms,
                };
                let wrote = if events_only {
                    let line = numeric_event(&msg);
                    let mut buf = line.to_string().into_bytes();
                    buf.push(b'\n');
                    append_event_with_quota(&cfg.dir, ttl, max_bytes, &mut est_dir_bytes,
                                            &mut next_sweep, ts_ms, buf, SystemTime::now())
                } else {
                    match msg {
                        DiagMsg::ProbeAttempt(info) => write_probe_attempt_with_quota(
                            &cfg.dir,
                            &run_id,
                            ttl,
                            max_bytes,
                            &mut est_dir_bytes,
                            &mut next_sweep,
                            &info,
                            SystemTime::now(),
                        ),
                        DiagMsg::Route { req_seq, info, body } => write_route_with_quota(
                            &cfg.dir,
                            &run_id,
                            ttl,
                            max_bytes,
                            &mut est_dir_bytes,
                            &mut next_sweep,
                            req_seq,
                            &info,
                            body,
                            SystemTime::now(),
                        ),
                        DiagMsg::Done { ts_ms, info } => write_done_with_quota(
                            &cfg.dir,
                            &run_id,
                            ttl,
                            max_bytes,
                            &mut est_dir_bytes,
                            &mut next_sweep,
                            ts_ms,
                            &info,
                            SystemTime::now(),
                        ),
                    }
                };
                #[cfg(target_os = "linux")]
                if wrote.is_ok() {
                    let hour = ts_ms / 3_600_000;
                    if let Some(old) = previous_hour.replace(hour).filter(|&old| old != hour) {
                        advise_rotated_log(&cfg.dir, old);
                    }
                }
                match wrote {
                    Ok(n) => {
                        written_events.fetch_add(1, Ordering::Relaxed);
                        bytes_since_sweep = bytes_since_sweep.saturating_add(n);
                        if bytes_since_sweep >= SWEEP_WRITE_BYTES_TRIGGER {
                            if let Ok(rem) = prune_diag_dir(&cfg.dir, ttl, max_bytes, SystemTime::now()) {
                                est_dir_bytes = rem;
                            }
                            bytes_since_sweep = 0;
                            next_sweep = Instant::now() + SWEEP_INTERVAL;
                        }
                    }
                    Err(_) => {
                        dropped_events.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if let Ok(rem) = prune_diag_dir(&cfg.dir, ttl, max_bytes, SystemTime::now()) {
                    est_dir_bytes = rem;
                }
                bytes_since_sweep = 0;
                next_sweep = Instant::now() + SWEEP_INTERVAL;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    #[cfg(target_os = "linux")]
    if let Some(old) = previous_hour {
        advise_rotated_log(&cfg.dir, old);
    }
}

#[allow(clippy::too_many_arguments)]
fn write_route_with_quota(
    dir: &Path,
    run_id: &str,
    ttl: Duration,
    max_bytes: u64,
    est_dir_bytes: &mut u64,
    next_sweep: &mut Instant,
    req_seq: u64,
    info: &RouteRecordInput,
    body: Option<PreparedDiagBody>,
    now: SystemTime,
) -> io::Result<u64> {
    verify_diag_marker(dir)?;
    ensure_private_dir(dir)?;
    let bucket = utc_hour_bucket(info.dispatch_ts_ms / 1000);
    let fname = format!("{}-{}-{}.json", info.dispatch_ts_ms, run_id, req_seq);
    let candidate_rel = format!("bodies/{bucket}/{fname}");

    // Borrow `body` throughout the write so its `QueuedBytesGuard` RAM reservation stays
    // held until the buffer is actually written and dropped.
    let initial_skip = body.as_ref().and_then(|p| p.skipped_reason);
    let ev_with_body = if body.as_ref().and_then(|p| p.bytes.as_deref()).is_some() {
        Some(serialize_route_line(run_id, req_seq, info, Some(&candidate_rel), None)?)
    } else {
        None
    };

    let want_body_total = match (body.as_ref().and_then(|p| p.bytes.as_deref()), &ev_with_body) {
        (Some(b), Some(ev)) => (b.len() as u64).saturating_add(ev.len() as u64),
        _ => 0,
    };
    if want_body_total > 0 && est_dir_bytes.saturating_add(want_body_total) > max_bytes {
        if let Ok(rem) = prune_diag_dir(dir, ttl, max_bytes.saturating_sub(want_body_total), now) {
            *est_dir_bytes = rem;
            *next_sweep = Instant::now() + SWEEP_INTERVAL;
        }
    }

    let mut written: u64 = 0;
    let mut body_full: Option<PathBuf> = None;
    let mut final_ev: Option<Vec<u8>> = None;
    let mut skip_reason = initial_skip;

    if let (Some(bytes), Some(ev)) = (body.as_ref().and_then(|p| p.bytes.as_deref()), ev_with_body) {
        if est_dir_bytes.saturating_add(want_body_total) <= max_bytes {
            let bodies_root = dir.join("bodies");
            let sub = bodies_root.join(&bucket);
            if ensure_private_dir(&bodies_root).is_ok() && ensure_private_dir(&sub).is_ok() {
                let full = sub.join(&fname);
                match write_private_file_new(&full, bytes) {
                    Ok(()) => {
                        written = bytes.len() as u64;
                        body_full = Some(full);
                        final_ev = Some(ev);
                    }
                    Err(_) => {
                        skip_reason = Some("io_error");
                    }
                }
            } else {
                skip_reason = Some("io_error");
            }
        } else {
            skip_reason = Some("disk_quota");
        }
    }
    drop(body);

    let ev_buf = match final_ev {
        Some(ev) => ev,
        None => {
            let ev = serialize_route_line(run_id, req_seq, info, None, skip_reason)?;
            let ev_len = ev.len() as u64;
            if est_dir_bytes.saturating_add(ev_len) > max_bytes {
                if let Ok(rem) = prune_diag_dir(dir, ttl, max_bytes.saturating_sub(ev_len), now) {
                    *est_dir_bytes = rem;
                    *next_sweep = Instant::now() + SWEEP_INTERVAL;
                }
                if est_dir_bytes.saturating_add(ev_len) > max_bytes {
                    return Err(io::Error::other("diag disk quota exceeded"));
                }
            }
            ev
        }
    };

    let ev_path = dir.join(format!("events-{bucket}.jsonl"));
    let write_res = append_private_line(&ev_path, &ev_buf);
    if let Err(e) = write_res {
        if let Some(full) = body_full {
            let _ = fs::remove_file(full);
        }
        return Err(e);
    }
    let total_written = written.saturating_add(ev_buf.len() as u64);
    *est_dir_bytes = est_dir_bytes.saturating_add(total_written);
    Ok(total_written)
}

#[allow(clippy::too_many_arguments)]
fn write_probe_attempt_with_quota(
    dir: &Path,
    run_id: &str,
    ttl: Duration,
    max_bytes: u64,
    est_dir_bytes: &mut u64,
    next_sweep: &mut Instant,
    info: &ProbeAttemptRecordInput,
    now: SystemTime,
) -> io::Result<u64> {
    let buf = serialize_probe_attempt_line(run_id, info)?;
    append_event_with_quota(dir, ttl, max_bytes, est_dir_bytes, next_sweep, info.ts_ms, buf, now)
}

#[allow(clippy::too_many_arguments)]
fn write_done_with_quota(
    dir: &Path,
    run_id: &str,
    ttl: Duration,
    max_bytes: u64,
    est_dir_bytes: &mut u64,
    next_sweep: &mut Instant,
    ts_ms: u64,
    info: &DoneRecordInput,
    now: SystemTime,
) -> io::Result<u64> {
    let buf = serialize_done_line(run_id, ts_ms, info)?;
    append_event_with_quota(dir, ttl, max_bytes, est_dir_bytes, next_sweep, ts_ms, buf, now)
}

#[allow(clippy::too_many_arguments)]
fn append_event_with_quota(
    dir: &Path, ttl: Duration, max_bytes: u64, est_dir_bytes: &mut u64,
    next_sweep: &mut Instant, ts_ms: u64, ev_buf: Vec<u8>, now: SystemTime,
) -> io::Result<u64> {
    verify_diag_marker(dir)?;
    ensure_private_dir(dir)?;
    let ev_len = ev_buf.len() as u64;
    if est_dir_bytes.saturating_add(ev_len) > max_bytes {
        if let Ok(rem) = prune_diag_dir(dir, ttl, max_bytes.saturating_sub(ev_len), now) {
            *est_dir_bytes = rem;
            *next_sweep = Instant::now() + SWEEP_INTERVAL;
        }
        if est_dir_bytes.saturating_add(ev_len) > max_bytes {
            return Err(io::Error::other("diag disk quota exceeded"));
        }
    }
    let bucket = utc_hour_bucket(ts_ms / 1000);
    let ev_path = dir.join(format!("events-{bucket}.jsonl"));
    append_private_line(&ev_path, &ev_buf)?;
    *est_dir_bytes = est_dir_bytes.saturating_add(ev_len);
    Ok(ev_len)
}

#[derive(Debug)]
struct DiagFileEntry {
    bucket: Option<String>,
    name: String,
    is_current_event: bool,
    capture_secs: u64,
    len: u64,
}

fn parse_strict_body_ts_secs(fname: &str) -> Option<u64> {
    let stem = fname.strip_suffix(".json")?;
    // Format: `<ts_ms>-<run_ts>-<pid_hex>-<seq>.json` (or legacy `<ts_ms>-<seq>.json`)
    let mut parts = stem.split('-');
    let ms_str = parts.next()?;
    if ms_str.is_empty() || !ms_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let rest: Vec<&str> = parts.collect();
    let valid_rest = match rest.as_slice() {
        [seq] => !seq.is_empty() && seq.bytes().all(|b| b.is_ascii_digit()),
        [rts, pid, seq] => {
            !rts.is_empty() && rts.bytes().all(|b| b.is_ascii_digit())
                && !pid.is_empty() && pid.bytes().all(|b| b.is_ascii_hexdigit())
                && !seq.is_empty() && seq.bytes().all(|b| b.is_ascii_digit())
        }
        _ => false,
    };
    if !valid_rest {
        return None;
    }
    let ms: u64 = ms_str.parse().ok()?;
    Some(ms / 1000)
}

/// Remove ONLY marker-owned files matching our strict capture naming format whose immutable
/// capture timestamp exceeds `ttl`, then enforce `max_bytes` strictly oldest-first across
/// record types. On Unix, all validation, stat, traversal, and unlinking operate relative to
/// validated `O_DIRECTORY | O_NOFOLLOW` directory descriptors.
pub fn prune_diag_dir(dir: &Path, ttl: Duration, max_bytes: u64, now: SystemTime) -> io::Result<u64> {
    prune_diag_dir_inner(dir, ttl, max_bytes, now).map(|(rem, _)| rem)
}

fn prune_diag_dir_inner(dir: &Path, ttl: Duration, max_bytes: u64, now: SystemTime) -> io::Result<(u64, u64)> {
    let mut entries: Vec<DiagFileEntry> = Vec::new();
    let mut unremoved_bytes: u64 = 0;
    let mut expired_unlink_failures: u64 = 0;
    let mut first_scan_err: Option<io::Error> = None;
    let now_secs = now.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let ttl_secs = ttl.as_secs();
    let cur_bucket = utc_hour_bucket(now_secs);
    let cur_ev_name = format!("events-{cur_bucket}.jsonl");

    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let root_fd = open_validated_root_dir(dir)?;
        match fs::read_dir(dir) {
            Ok(root_iter) => {
                for item in root_iter {
                    let item = match item {
                        Ok(it) => it,
                        Err(e) => {
                            first_scan_err.get_or_insert(e);
                            continue;
                        }
                    };
                    let name = item.file_name();
                    let Some(ns) = name.to_str() else { continue };
                    let Some(bucket) = ns.strip_prefix("events-").and_then(|s| s.strip_suffix(".jsonl")) else {
                        continue;
                    };
                    let Some(capture_secs) = parse_utc_hour_bucket_secs(bucket) else {
                        continue;
                    };
                    let st = match fstatat_nofollow(root_fd.as_raw_fd(), ns) {
                        Ok(s) => s,
                        Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                        Err(e) => {
                            first_scan_err.get_or_insert(e);
                            continue;
                        }
                    };
                    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
                        continue;
                    }
                    let len = st.st_size.max(0) as u64;
                    if now_secs.saturating_sub(capture_secs) >= ttl_secs {
                        match unlinkat_name(root_fd.as_raw_fd(), ns, 0) {
                            Ok(()) => {}
                            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                            Err(_) => {
                                unremoved_bytes = unremoved_bytes.saturating_add(len);
                                expired_unlink_failures = expired_unlink_failures.saturating_add(1);
                            }
                        }
                        continue;
                    }
                    entries.push(DiagFileEntry {
                        bucket: None,
                        name: ns.to_string(),
                        is_current_event: ns == cur_ev_name,
                        capture_secs,
                        len,
                    });
                }
            }
            Err(e) => {
                first_scan_err.get_or_insert(e);
            }
        }

        let bodies_fd_opt = match openat_dir_nofollow(root_fd.as_raw_fd(), "bodies") {
            Ok(fd) => Some(fd),
            Err(e)
                if e.kind() == io::ErrorKind::NotFound
                    || matches!(e.raw_os_error(), Some(libc::ENOTDIR) | Some(libc::ELOOP)) =>
            {
                None
            }
            Err(e) => {
                first_scan_err.get_or_insert(e);
                None
            }
        };
        if let Some(bodies_fd) = bodies_fd_opt {
            let bodies_path = dir.join("bodies");
            match fs::read_dir(&bodies_path) {
                Ok(bodies_iter) => {
                    for sub in bodies_iter {
                        let sub = match sub {
                            Ok(s) => s,
                            Err(e) => {
                                first_scan_err.get_or_insert(e);
                                continue;
                            }
                        };
                        let sub_name = sub.file_name();
                        let Some(sub_str) = sub_name.to_str() else { continue };
                        if parse_utc_hour_bucket_secs(sub_str).is_none() {
                            continue;
                        }
                        let sub_fd = match openat_dir_nofollow(bodies_fd.as_raw_fd(), sub_str) {
                            Ok(fd) => fd,
                            Err(e)
                                if e.kind() == io::ErrorKind::NotFound
                                    || matches!(e.raw_os_error(), Some(libc::ENOTDIR) | Some(libc::ELOOP)) =>
                            {
                                continue;
                            }
                            Err(e) => {
                                first_scan_err.get_or_insert(e);
                                continue;
                            }
                        };
                        let sub_iter = match fs::read_dir(bodies_path.join(sub_str)) {
                            Ok(it) => it,
                            Err(e) => {
                                first_scan_err.get_or_insert(e);
                                continue;
                            }
                        };
                        let mut kept_any = false;
                        for item in sub_iter {
                            let item = match item {
                                Ok(it) => it,
                                Err(e) => {
                                    first_scan_err.get_or_insert(e);
                                    kept_any = true;
                                    continue;
                                }
                            };
                            let fname = item.file_name();
                            let Some(fn_str) = fname.to_str() else {
                                kept_any = true;
                                continue;
                            };
                            let Some(capture_secs) = parse_strict_body_ts_secs(fn_str) else {
                                kept_any = true;
                                continue;
                            };
                            let st = match fstatat_nofollow(sub_fd.as_raw_fd(), fn_str) {
                                Ok(s) => s,
                                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                                Err(e) => {
                                    first_scan_err.get_or_insert(e);
                                    kept_any = true;
                                    continue;
                                }
                            };
                            if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
                                kept_any = true;
                                continue;
                            }
                            let len = st.st_size.max(0) as u64;
                            if now_secs.saturating_sub(capture_secs) >= ttl_secs {
                                match unlinkat_name(sub_fd.as_raw_fd(), fn_str, 0) {
                                    Ok(()) => {}
                                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                                    Err(_) => {
                                        unremoved_bytes = unremoved_bytes.saturating_add(len);
                                        expired_unlink_failures = expired_unlink_failures.saturating_add(1);
                                        kept_any = true;
                                    }
                                }
                                continue;
                            }
                            kept_any = true;
                            entries.push(DiagFileEntry {
                                bucket: Some(sub_str.to_string()),
                                name: fn_str.to_string(),
                                is_current_event: false,
                                capture_secs,
                                len,
                            });
                        }
                        drop(sub_fd);
                        if !kept_any && sub_str != cur_bucket {
                            let _ = unlinkat_name(bodies_fd.as_raw_fd(), sub_str, libc::AT_REMOVEDIR);
                        }
                    }
                }
                Err(e) => {
                    first_scan_err.get_or_insert(e);
                }
            }
        }

        let mut total: u64 = unremoved_bytes.saturating_add(entries.iter().map(|e| e.len).sum::<u64>());
        if total > max_bytes {
            let target = (max_bytes / 100).saturating_mul(85);
            entries.sort_by(|a, b| {
                a.is_current_event
                    .cmp(&b.is_current_event)
                    .then_with(|| a.capture_secs.cmp(&b.capture_secs))
                    .then_with(|| a.bucket.cmp(&b.bucket))
                    .then_with(|| a.name.cmp(&b.name))
            });
            let bodies_fd_opt = openat_dir_nofollow(root_fd.as_raw_fd(), "bodies").ok();
            for e in entries {
                if total <= target {
                    break;
                }
                let removed = match (&e.bucket, &bodies_fd_opt) {
                    (None, _) => unlinkat_name(root_fd.as_raw_fd(), &e.name, 0).is_ok(),
                    (Some(b), Some(bfd)) => openat_dir_nofollow(bfd.as_raw_fd(), b)
                        .and_then(|sfd| unlinkat_name(sfd.as_raw_fd(), &e.name, 0))
                        .is_ok(),
                    (Some(_), None) => false,
                };
                if removed {
                    total = total.saturating_sub(e.len);
                }
            }
        }
        if let Some(err) = first_scan_err {
            return Err(err);
        }
        Ok((total, expired_unlink_failures))
    }

    #[cfg(not(unix))]
    {
        verify_diag_marker(dir)?;
        for item in fs::read_dir(dir)? {
            let item = item?;
            let ft = item.file_type()?;
            if ft.is_symlink() || !ft.is_file() {
                continue;
            }
            let name = item.file_name();
            let Some(ns) = name.to_str() else { continue };
            let Some(bucket) = ns.strip_prefix("events-").and_then(|s| s.strip_suffix(".jsonl")) else {
                continue;
            };
            let Some(capture_secs) = parse_utc_hour_bucket_secs(bucket) else {
                continue;
            };
            let path = item.path();
            let meta = fs::symlink_metadata(&path)?;
            if now_secs.saturating_sub(capture_secs) >= ttl_secs {
                if fs::remove_file(&path).is_err() {
                    unremoved_bytes = unremoved_bytes.saturating_add(meta.len());
                    expired_unlink_failures = expired_unlink_failures.saturating_add(1);
                }
                continue;
            }
            entries.push(DiagFileEntry {
                bucket: None,
                name: ns.to_string(),
                is_current_event: ns == cur_ev_name,
                capture_secs,
                len: meta.len(),
            });
        }
        let bodies_dir = dir.join("bodies");
        if let Ok(bmeta) = fs::symlink_metadata(&bodies_dir) {
            if !bmeta.file_type().is_symlink() && bmeta.file_type().is_dir() {
                for sub in fs::read_dir(&bodies_dir)? {
                    let sub = sub?;
                    let ft = sub.file_type()?;
                    if ft.is_symlink() || !ft.is_dir() {
                        continue;
                    }
                    let sub_name = sub.file_name();
                    let Some(sub_str) = sub_name.to_str() else { continue };
                    if parse_utc_hour_bucket_secs(sub_str).is_none() {
                        continue;
                    }
                    let sub_path = sub.path();
                    let mut kept_any = false;
                    for item in fs::read_dir(&sub_path)? {
                        let item = item?;
                        let fft = item.file_type()?;
                        if fft.is_symlink() || !fft.is_file() {
                            kept_any = true;
                            continue;
                        }
                        let fname = item.file_name();
                        let Some(fn_str) = fname.to_str() else {
                            kept_any = true;
                            continue;
                        };
                        let Some(capture_secs) = parse_strict_body_ts_secs(fn_str) else {
                            kept_any = true;
                            continue;
                        };
                        let path = item.path();
                        let meta = fs::symlink_metadata(&path)?;
                        if now_secs.saturating_sub(capture_secs) >= ttl_secs {
                            if fs::remove_file(&path).is_err() {
                                unremoved_bytes = unremoved_bytes.saturating_add(meta.len());
                                expired_unlink_failures = expired_unlink_failures.saturating_add(1);
                                kept_any = true;
                            }
                            continue;
                        }
                        kept_any = true;
                        entries.push(DiagFileEntry {
                            bucket: Some(sub_str.to_string()),
                            name: fn_str.to_string(),
                            is_current_event: false,
                            capture_secs,
                            len: meta.len(),
                        });
                    }
                    if !kept_any && sub_str != cur_bucket {
                        let _ = fs::remove_dir(&sub_path);
                    }
                }
            }
        }
        let mut total: u64 = unremoved_bytes.saturating_add(entries.iter().map(|e| e.len).sum::<u64>());
        if total <= max_bytes {
            return Ok((total, expired_unlink_failures));
        }
        let target = (max_bytes / 100).saturating_mul(85);
        entries.sort_by(|a, b| {
            a.is_current_event
                .cmp(&b.is_current_event)
                .then_with(|| a.capture_secs.cmp(&b.capture_secs))
                .then_with(|| a.bucket.cmp(&b.bucket))
                .then_with(|| a.name.cmp(&b.name))
        });
        for e in entries {
            if total <= target {
                break;
            }
            let path = match &e.bucket {
                None => dir.join(&e.name),
                Some(b) => dir.join("bodies").join(b).join(&e.name),
            };
            if fs::remove_file(&path).is_ok() {
                total = total.saturating_sub(e.len);
            }
        }
        Ok((total, expired_unlink_failures))
    }
}

fn is_b64_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'-' | b'_')
}

/// Unescape the prefix of a JSON string (up to `max_out` ASCII/UTF-8 bytes) so escaped forms
/// like `data:image\/png;base64,...` or `\u0064ata:image/png;base64,...` are recognized identically.
fn decode_json_prefix(raw: &[u8], max_out: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len().min(max_out));
    let mut i = 0;
    while i < raw.len() && out.len() < max_out {
        if raw[i] == b'\\' && i + 1 < raw.len() {
            i += 1;
            match raw[i] {
                b'"' => out.push(b'"'),
                b'\\' => out.push(b'\\'),
                b'/' => out.push(b'/'),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0c),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'u' if i + 4 < raw.len() => {
                    if let Ok(hex) = std::str::from_utf8(&raw[i + 1..i + 5]) {
                        if let Ok(cp) = u16::from_str_radix(hex, 16) {
                            if cp < 0x80 {
                                out.push(cp as u8);
                            } else {
                                out.push(b'?');
                            }
                            i += 5;
                            continue;
                        }
                    }
                    out.push(b'u');
                }
                other => out.push(other),
            }
            i += 1;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    out
}

fn is_data_image_uri(raw: &[u8]) -> bool {
    // Redact ANY `data:image/` URI regardless of MIME parameter length or `;base64,` offset.
    let head = decode_json_prefix(raw, 16);
    head.len() >= 11 && head[..11].eq_ignore_ascii_case(b"data:image/")
}

fn should_redact_string(
    raw: &[u8],
    after_colon_key: Option<&[u8]>,
    has_images: bool,
    has_folded_strings: bool,
    is_probe_overflow: bool,
) -> bool {
    if is_data_image_uri(raw) {
        return true;
    }
    // Anthropic inline image payload: `{"type":"base64","media_type":"image/...","data":"..."}`
    // Redact `"data"` values at EVERY size whenever the request contains any image block.
    if has_images && after_colon_key == Some(b"data".as_slice()) {
        return true;
    }
    if is_probe_overflow
        && (has_folded_strings || has_images)
        && raw.len() >= REDACT_PROBE_BYTES
        && raw.iter().all(|&b| is_b64_byte(b))
    {
        return true;
    }
    false
}

/// Stream-copy raw JSON bytes while replacing base64 image string literals at EVERY size
/// (including short images, JSON-escaped `data:image\/...` / `\uXXXX`, and Anthropic `source.data`)
/// with compact `__diag_redacted_b64:len=<N>:b2b16=<16hex>__` placeholders. Uses `memchr2` slice
/// scanning for multi-megabyte blobs while preserving all non-image text/prompts/tools verbatim.
/// Returns `None` if output would exceed `max_out`.
pub fn redact_b64_images_chunked(
    body: &ChunkedBody,
    has_images: bool,
    has_folded_strings: bool,
    max_out: usize,
) -> Option<Vec<u8>> {
    enum StrState {
        Outside,
        Probing { buf: Vec<u8>, escaped: bool, value_key: Option<Vec<u8>> },
        PassThrough { escaped: bool },
        Redacting { hasher: Blake2b16, len: usize, escaped: bool },
    }

    // Pre-allocate exact reserved `max_out` capacity upfront so Vec never triggers a 2x
    // geometric reallocation beyond the RAM reservation while scanning.
    let mut out = Vec::with_capacity(max_out);
    let mut state = StrState::Outside;
    let mut pending_key: Option<Vec<u8>> = None;
    let mut expect_value_for_key: Option<Vec<u8>> = None;

    let push_slice = |out: &mut Vec<u8>, s: &[u8]| -> Option<()> {
        if out.len().saturating_add(s.len()) > max_out {
            return None;
        }
        out.extend_from_slice(s);
        Some(())
    };

    for chunk in body.chunks() {
        let mut s: &[u8] = chunk.as_ref();
        while !s.is_empty() {
            match &mut state {
                StrState::Outside => {
                    let b = s[0];
                    push_slice(&mut out, &s[..1])?;
                    s = &s[1..];
                    match b {
                        b'"' => {
                            let vk = expect_value_for_key.take();
                            pending_key = None;
                            state = StrState::Probing {
                                buf: Vec::with_capacity(128),
                                escaped: false,
                                value_key: vk,
                            };
                        }
                        b':' => {
                            expect_value_for_key = pending_key.take();
                        }
                        b' ' | b'\t' | b'\r' | b'\n' => {}
                        _ => {
                            pending_key = None;
                            expect_value_for_key = None;
                        }
                    }
                }
                StrState::PassThrough { escaped } => {
                    if *escaped {
                        push_slice(&mut out, &s[..1])?;
                        s = &s[1..];
                        *escaped = false;
                        continue;
                    }
                    if let Some(pos) = memchr::memchr2(b'"', b'\\', s) {
                        let b = s[pos];
                        push_slice(&mut out, &s[..=pos])?;
                        s = &s[pos + 1..];
                        if b == b'\\' {
                            *escaped = true;
                        } else {
                            state = StrState::Outside;
                        }
                    } else {
                        push_slice(&mut out, s)?;
                        break;
                    }
                }
                StrState::Redacting { hasher, len, escaped } => {
                    if *escaped {
                        hasher.update(&s[..1]);
                        *len += 1;
                        s = &s[1..];
                        *escaped = false;
                        continue;
                    }
                    if let Some(pos) = memchr::memchr2(b'"', b'\\', s) {
                        let b = s[pos];
                        if b == b'\\' {
                            hasher.update(&s[..=pos]);
                            *len += pos + 1;
                            s = &s[pos + 1..];
                            *escaped = true;
                        } else {
                            if pos > 0 {
                                hasher.update(&s[..pos]);
                                *len += pos;
                            }
                            s = &s[pos + 1..];
                            let digest = hasher.clone().finalize();
                            let tag = format!(
                                "__diag_redacted_b64:len={}:b2b16={}__\"",
                                *len,
                                &hex_digest(&digest)[..16]
                            );
                            push_slice(&mut out, tag.as_bytes())?;
                            state = StrState::Outside;
                        }
                    } else {
                        hasher.update(s);
                        *len += s.len();
                        break;
                    }
                }
                StrState::Probing { buf, escaped, value_key } => {
                    let b = s[0];
                    s = &s[1..];
                    if *escaped {
                        *escaped = false;
                        buf.push(b);
                    } else if b == b'\\' {
                        *escaped = true;
                        buf.push(b);
                    } else if b == b'"' {
                        let vk = value_key.as_deref();
                        if should_redact_string(buf, vk, has_images, has_folded_strings, false) {
                            let mut hasher = Blake2b16::new();
                            hasher.update(buf);
                            let digest = hasher.finalize();
                            let tag = format!(
                                "__diag_redacted_b64:len={}:b2b16={}__\"",
                                buf.len(),
                                &hex_digest(&digest)[..16]
                            );
                            push_slice(&mut out, tag.as_bytes())?;
                        } else {
                            // Remember short strings that could be object keys (`"data"`, `"url"`, `"image_url"`).
                            if vk.is_none() && buf.len() <= 32 {
                                let decoded = decode_json_prefix(buf, 32);
                                if decoded == b"data" || decoded == b"url" || decoded == b"image_url" {
                                    pending_key = Some(decoded);
                                }
                            }
                            push_slice(&mut out, buf)?;
                            push_slice(&mut out, b"\"")?;
                        }
                        state = StrState::Outside;
                        continue;
                    } else {
                        buf.push(b);
                    }
                    if let StrState::Probing { buf, escaped, value_key } = &mut state {
                        if buf.len() >= REDACT_PROBE_BYTES {
                            let esc = *escaped;
                            if should_redact_string(
                                buf,
                                value_key.as_deref(),
                                has_images,
                                has_folded_strings,
                                true,
                            ) {
                                let mut hasher = Blake2b16::new();
                                hasher.update(buf);
                                let len = buf.len();
                                state = StrState::Redacting {
                                    hasher,
                                    len,
                                    escaped: esc,
                                };
                            } else {
                                push_slice(&mut out, buf)?;
                                state = StrState::PassThrough { escaped: esc };
                            }
                        }
                    }
                }
            }
        }
    }

    match state {
        StrState::Outside | StrState::PassThrough { .. } => {}
        StrState::Probing { buf, .. } => {
            push_slice(&mut out, &buf)?;
        }
        StrState::Redacting { hasher, len, .. } => {
            let digest = hasher.finalize();
            let tag = format!(
                "__diag_redacted_b64:len={}:b2b16={}__",
                len,
                &hex_digest(&digest)[..16]
            );
            push_slice(&mut out, tag.as_bytes())?;
        }
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    #[test]
    fn events_only_never_persists_request_or_worker_text() {
        let dir = std::env::temp_dir().join(format!("diag-events-{}", std::process::id()));
        let cfg = DiagCaptureConfig { dir: dir.clone(), ttl_hours: 1, max_mib: 64 };
        let capture = DiagCapture::start_with_mode(cfg, true).unwrap();
        let body = ChunkedBody::from_chunks(vec![Bytes::from_static(b"private-test-sentinel")]);
        let prepared = capture.prepare_body(&body, false, false);
        assert!(prepared.bytes.is_none() && prepared._guard.is_none());
        capture.record_done(DoneRecordInput {
            req_seq: 1, worker: "private-test-sentinel".into(), reason: "private-test-sentinel",
            exit: "ok", status: 200, prompt_tokens: Some(3), cached_tokens: Some(0),
            output_tokens: Some(1), cache_usage: "miss", ttft_ms: None, total_ms: 8.0,
        });
        let deadline = Instant::now() + Duration::from_secs(3);
        while capture.written_events() == 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(capture.written_events(), 1);
        drop(capture);
        assert!(!dir.join("bodies").exists());
        let file = fs::read_dir(&dir).unwrap().flatten().map(|e| e.path())
            .find(|p| p.extension().is_some_and(|ext| ext == "jsonl")).unwrap();
        let line = fs::read_to_string(file).unwrap();
        assert!(!line.contains("private-test-sentinel"));
        assert_eq!(serde_json::from_str::<serde_json::Value>(&line).unwrap()["status"], 200);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ttl_hard_capped_at_72_hours() {
        let base = DiagCaptureConfig {
            dir: PathBuf::from("/tmp/diag-test"),
            ttl_hours: 72,
            max_mib: 512,
        };
        assert!(base.validate().is_ok());
        assert!(DiagCaptureConfig { ttl_hours: 73, ..base.clone() }.validate().is_err());
        assert!(DiagCaptureConfig { ttl_hours: 0, ..base }.validate().is_err());
    }

    #[test]
    fn redactor_replaces_short_escaped_and_large_b64_images_preserving_text() {
        let long_sys = "System prompt line with spaces & 汉字 \"quoted\" \\path. ".repeat(400);
        // Raw JSON includes:
        // 1) short OpenAI image with escaped slashes (`data:image\/png;base64,...`)
        // 2) short OpenAI image with `\u0064` unicode escape
        // 3) short Anthropic image `"data": "iVBORw0KGgo="`
        // 4) large 12KB image
        // 5) long non-image system prompt (must stay verbatim)
        let raw_json = format!(
            concat!(
                r#"{{"model":"deepseek-v4.1-flash","messages":["#,
                r#"{{"role":"system","content":{}}},"#,
                r#"{{"role":"user","content":["#,
                r#"{{"type":"image_url","image_url":{{"url":"data:image\/png;param={};base64,iVBORw0KGgo="}}}},"#,
                r#"{{"type":"image_url","image_url":"\u0064ata:image\/jpeg;base64,/9j/4AAQ"}},"#,
                r#"{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"iVBORshort="}}}},"#,
                r#"{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{}"}}}},"#,
                r#"{{"type":"text","text":"describe"}}"#,
                r#"]}}]}}"#
            ),
            serde_json::to_string(&long_sys).unwrap(),
            "x".repeat(160),
            "B".repeat(12_000),
        );
        let chunks: Vec<Bytes> = raw_json.as_bytes().chunks(97).map(Bytes::copy_from_slice).collect();
        let body = ChunkedBody::from_chunks(chunks);
        let redacted = redact_b64_images_chunked(&body, true, false, MAX_SINGLE_BODY_BYTES).unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&redacted).expect("valid JSON");
        assert_eq!(parsed["messages"][0]["content"].as_str().unwrap(), long_sys);
        let u0 = parsed["messages"][1]["content"][0]["image_url"]["url"].as_str().unwrap();
        let u1 = parsed["messages"][1]["content"][1]["image_url"].as_str().unwrap();
        let d2 = parsed["messages"][1]["content"][2]["source"]["data"].as_str().unwrap();
        let d3 = parsed["messages"][1]["content"][3]["source"]["data"].as_str().unwrap();
        for (idx, val) in [u0, u1, d2, d3].into_iter().enumerate() {
            assert!(
                val.starts_with("__diag_redacted_b64:len="),
                "image[{idx}] was not redacted: {val}"
            );
        }
        assert_eq!(parsed["messages"][1]["content"][4]["text"].as_str().unwrap(), "describe");
    }

    #[test]
    fn utc_hour_bucket_roundtrip() {
        for ts in [0u64, 3_600, 1_700_000_400, 1_796_796_000, 1_893_456_000] {
            let aligned = (ts / 3_600) * 3_600;
            let b = utc_hour_bucket(aligned);
            assert_eq!(parse_utc_hour_bucket_secs(&b), Some(aligned), "bucket={b}");
        }
        assert_eq!(parse_utc_hour_bucket_secs("20260230-00"), None);
        assert_eq!(parse_utc_hour_bucket_secs("bad"), None);
        // Non-ASCII UTF-8 string of exact length 11 with '-' at byte 8 must not panic.
        assert_eq!(parse_utc_hour_bucket_secs("汉汉ab-00"), None);
    }

    #[test]
    fn prune_enforces_immutable_ttl_and_quota_gates_event_writes() {
        let dir = std::env::temp_dir().join(format!(
            "ds-router-diag-quota-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let base_s = 1_796_796_000u64; // 2026-12-09 06:00:00 UTC
        let old_bucket = utc_hour_bucket(base_s);
        ensure_private_dir(&dir).unwrap();
        ensure_diag_marker(&dir).unwrap();
        let bodies = dir.join("bodies").join(&old_bucket);
        ensure_private_dir(&bodies).unwrap();
        // Unrelated file in bodies/ and non-bucket subdir must NEVER be touched by retention.
        let unrelated = bodies.join("keep-me.txt");
        write_private_file_new(&unrelated, b"unrelated").unwrap();
        let unrelated_sub = dir.join("bodies").join("other-app");
        ensure_private_dir(&unrelated_sub).unwrap();
        let unrelated_sub_file = unrelated_sub.join("data.bin");
        write_private_file_new(&unrelated_sub_file, b"keep").unwrap();

        let ev_old = dir.join(format!("events-{old_bucket}.jsonl"));
        let f1 = bodies.join(format!("{}-1.json", (base_s + 600) * 1000));
        let f2 = bodies.join(format!("{}-2.json", (base_s + 1200) * 1000));
        write_private_file_new(&ev_old, &vec![b'e'; 1000]).unwrap();
        write_private_file_new(&f1, &vec![b'a'; 1000]).unwrap();
        write_private_file_new(&f2, &vec![b'b'; 1000]).unwrap();

        // Write a done record at T+1h with max_bytes=2100: must prune old files down BEFORE
        // writing and never exceed max_bytes.
        let t_1h = UNIX_EPOCH + Duration::from_secs(base_s + 3_600);
        let mut est = 3000u64;
        let mut next_sw = Instant::now() + SWEEP_INTERVAL;
        let done = DoneRecordInput {
            req_seq: 9,
            worker: "w1".into(),
            reason: "prefix_hit",
            status: 200,
            exit: "sse_eof",
            prompt_tokens: Some(100),
            cached_tokens: Some(90),
            output_tokens: Some(10),
            cache_usage: "hit",
            ttft_ms: Some(100.0),
            total_ms: 500.0,
        };
        let wrote = write_done_with_quota(
            &dir,
            "1000-1",
            Duration::from_secs(72 * 3600),
            2100,
            &mut est,
            &mut next_sw,
            (base_s + 3_600) * 1000,
            &done,
            t_1h,
        )
        .unwrap();
        assert!(est <= 2100, "est={est} exceeded max_bytes=2100");
        assert!(wrote > 0);
        assert!(!ev_old.exists(), "oldest event file evicted first");

        // Tighter quota smaller than one done line must reject the event write cleanly.
        let mut est_full = 50u64;
        let err = write_done_with_quota(
            &dir,
            "1000-1",
            Duration::from_secs(72 * 3600),
            50,
            &mut est_full,
            &mut next_sw,
            (base_s + 3_600) * 1000,
            &done,
            t_1h,
        );
        assert!(err.is_err(), "event write exceeding max_bytes must be gated");

        // Immutable hour-bucket expiry at T+72h even with fresh mtime.
        let ev_72 = dir.join(format!("events-{old_bucket}.jsonl"));
        write_private_file_new(&ev_72, b"fresh-mtime\n").unwrap();
        let t_72h = UNIX_EPOCH + Duration::from_secs(base_s + 72 * 3_600);
        let _ = prune_diag_dir(&dir, Duration::from_secs(72 * 3600), 100_000, t_72h).unwrap();
        assert!(!ev_72.exists());
        assert!(unrelated.exists(), "unrelated file must never be deleted");
        assert!(unrelated_sub_file.exists(), "unrelated subdir file must never be deleted");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_non_empty_unmarked_capture_dir_without_altering_perms() {
        let dir = std::env::temp_dir().join(format!("ds-router-diag-unmarked-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        }
        write_private_file_new(&dir.join("app-data.txt"), b"important").unwrap();
        let res = DiagCapture::start(DiagCaptureConfig {
            dir: dir.clone(),
            ttl_hours: 72,
            max_mib: 64,
        });
        assert!(res.is_err());
        assert!(dir.join("app-data.txt").exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(fs::symlink_metadata(&dir).unwrap().mode() & 0o777, 0o755);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlink_capture_dir() {
        let base = std::env::temp_dir().join(format!("ds-router-diag-sym-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let real = base.join("real");
        let link = base.join("link");
        ensure_private_dir(&real).unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let res = DiagCapture::start(DiagCaptureConfig {
            dir: link,
            ttl_hours: 72,
            max_mib: 64,
        });
        assert!(res.is_err());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn sweep_once_enforces_effective_ttl_offline_and_rejects_bad_marker() {
        let dir = std::env::temp_dir().join(format!("ds-router-diag-sweep-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _lock = ensure_root_dir_and_marker(&dir).unwrap();
        let base_s = 1_770_000_000u64 - (1_770_000_000u64 % 3_600);
        let bucket = utc_hour_bucket(base_s);
        let bodies = dir.join("bodies").join(&bucket);
        ensure_private_dir(&bodies).unwrap();
        let body_file = bodies.join(format!("{}-1000-1a-1.json", base_s * 1000));
        let ev_file = dir.join(format!("events-{bucket}.jsonl"));
        let keep_file = dir.join("keep-me.txt");
        write_private_file_new(&body_file, b"{}").unwrap();
        write_private_file_new(&ev_file, b"{}\n").unwrap();
        write_private_file_new(&keep_file, b"unrelated").unwrap();

        let sibling_s = base_s + 3_600;
        let sibling_bucket = utc_hour_bucket(sibling_s);
        let sibling_bodies = dir.join("bodies").join(&sibling_bucket);
        ensure_private_dir(&sibling_bodies).unwrap();
        let sibling_expired_body = sibling_bodies.join(format!("{}-1000-1a-3.json", sibling_s * 1000));
        write_private_file_new(&sibling_expired_body, b"{}").unwrap();

        let fresh_s = base_s + 72 * 3_600;
        let fresh_bucket = utc_hour_bucket(fresh_s);
        let fresh_bodies = dir.join("bodies").join(&fresh_bucket);
        ensure_private_dir(&fresh_bodies).unwrap();
        let fresh_body = fresh_bodies.join(format!("{}-1000-1a-2.json", fresh_s * 1000));
        write_private_file_new(&fresh_body, b"{}").unwrap();

        // Both `base_s` and `sibling_s` are expired (>= 71h50m); `fresh_s` is fresh (1h old).
        let t_expired = UNIX_EPOCH + Duration::from_secs(sibling_s + 72 * 3_600 - DIAG_SWEEP_SAFETY_MARGIN_SECS);

        // Bad marker permissions (0644) must reject sweep without deleting anything.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let marker = dir.join(DIAG_MARKER_FILE);
            fs::set_permissions(&marker, fs::Permissions::from_mode(0o644)).unwrap();
            assert!(sweep_once(&dir, 72, t_expired).is_err());
            assert!(body_file.exists());
            assert!(sibling_expired_body.exists());
            fs::set_permissions(&marker, fs::Permissions::from_mode(0o600)).unwrap();
        }

        // Unreadable bucket (0000) must NOT abort sweeping healthy sibling buckets, yet MUST still
        // return Err while the live writer holds `_lock` so systemd sees the fault.
        #[cfg(unix)]
        if unsafe { libc::geteuid() } != 0 {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&bodies, fs::Permissions::from_mode(0o000)).unwrap();
            let unreadable_res = sweep_once(&dir, 72, t_expired);
            fs::set_permissions(&bodies, fs::Permissions::from_mode(0o700)).unwrap();
            assert!(unreadable_res.is_err(), "unreadable bucket dir (EACCES) must surface as Err");
            assert!(body_file.exists());
            assert!(
                !sibling_expired_body.exists(),
                "healthy sibling bucket must still be cleaned even when another bucket is 0000"
            );
            assert!(!sibling_bodies.exists(), "empty healthy sibling bucket removed");
            assert!(fresh_body.exists(), "fresh capture must survive");

            fs::set_permissions(&bodies, fs::Permissions::from_mode(0o500)).unwrap();
            let err_res = sweep_once(&dir, 72, t_expired);
            fs::set_permissions(&bodies, fs::Permissions::from_mode(0o700)).unwrap();
            assert!(err_res.is_err(), "unlink failure on expired body must surface as Err");
            assert!(body_file.exists());
            let _ = write_private_file_new(&ev_file, b"{}\n");
        }

        // Sweep at 71h50m (even while live writer holds `_lock`) removes expired files while
        // preserving both fresh (<71h50m) captures and unrelated files.
        let rem = sweep_once(&dir, 72, t_expired).unwrap();
        assert_eq!(rem, 2);
        assert!(!body_file.exists());
        assert!(!ev_file.exists());
        assert!(!bodies.exists(), "empty expired bucket dir removed");
        assert!(fresh_body.exists(), "non-expired capture must survive");
        assert!(keep_file.exists(), "unrelated file must survive");
        drop(_lock);

        // Missing directory is a clean no-op.
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(sweep_once(&dir, 72, t_expired).unwrap(), 0);
    }
}
