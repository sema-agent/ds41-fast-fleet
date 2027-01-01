//! Prometheus 0.0.4 metrics registry and text renderer.
//!
//! 1:1 mirror of `MetricsRegistry` and `handle_metrics` from `tools/deepseek-router/server.py`,
//! including Phase 2 `BODY_BUCKETS` (`128 / 256 / 384 MiB`) and folding counters.

use crate::engine::{CostShadowDisagreeReason, EngineMetricsSnapshot, RouterEngine};
use crate::protocol::AnchorSkipReason;
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

pub const MAX_WORKER_LABEL_SLOTS: usize = 64;
pub const OTHER_WORKER_LABEL: &str = "_other";

pub fn is_valid_worker_label(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'))
}

#[derive(Debug, Default)]
pub struct WorkerLabelSanitizer {
    slots: HashSet<String>,
}

impl WorkerLabelSanitizer {
    /// Allocate a whitelist slot ONLY during worker registration / startup restoration.
    pub fn register(&mut self, id: &str) -> String {
        if id == OTHER_WORKER_LABEL || !is_valid_worker_label(id) {
            return OTHER_WORKER_LABEL.to_string();
        }
        if self.slots.contains(id) {
            return id.to_string();
        }
        if self.slots.len() < MAX_WORKER_LABEL_SLOTS {
            self.slots.insert(id.to_string());
            return id.to_string();
        }
        OTHER_WORKER_LABEL.to_string()
    }

    /// Read-only label projection for counters, gauges, and settlement; NEVER allocates new slots.
    pub fn sanitize(&self, id: &str) -> String {
        if id != OTHER_WORKER_LABEL && is_valid_worker_label(id) && self.slots.contains(id) {
            id.to_string()
        } else {
            OTHER_WORKER_LABEL.to_string()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CausalSkipReason {
    PermanentlyFenced = 0,
    Overflow = 1,
    PendingAborts = 2,
}

impl CausalSkipReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PermanentlyFenced => "permanently_fenced",
            Self::Overflow => "overflow",
            Self::PendingAborts => "pending_aborts",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CausalFreshProbeOutcome {
    HttpErr = 0,
    Cancelled = 1,
    StaleGen = 2,
    ParsedCausal = 3,
    ParsedNoCausal = 4,
    ParseMalformed = 5,
}

impl CausalFreshProbeOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HttpErr => "http_err",
            Self::Cancelled => "cancelled",
            Self::StaleGen => "stale_gen",
            Self::ParsedCausal => "parsed_causal",
            Self::ParsedNoCausal => "parsed_no_causal",
            Self::ParseMalformed => "parse_malformed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CausalSampleOutcome {
    Accepted = 0,
    RejectedStale = 1,
    RejectedWatermark = 2,
    RejectedOther = 3,
}

impl CausalSampleOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::RejectedStale => "rejected_stale",
            Self::RejectedWatermark => "rejected_watermark",
            Self::RejectedOther => "rejected_other",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BodyBudgetRejectReason {
    OverflowLatch = 0,
    ReqOverCap = 1,
    InflightOnly = 2,
    PendingEstOnly = 3,
    CancelDebtOnly = 4,
    Combined = 5,
}

impl BodyBudgetRejectReason {
    pub const ALL: [Self; 6] = [
        Self::OverflowLatch,
        Self::ReqOverCap,
        Self::InflightOnly,
        Self::PendingEstOnly,
        Self::CancelDebtOnly,
        Self::Combined,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::OverflowLatch => "overflow_latch",
            Self::ReqOverCap => "req_over_cap",
            Self::InflightOnly => "inflight_only",
            Self::PendingEstOnly => "pending_est_only",
            Self::CancelDebtOnly => "cancel_debt_only",
            Self::Combined => "combined",
        }
    }

    pub fn as_u8_plus_1(self) -> u8 {
        self as u8 + 1
    }

    pub fn from_u8_plus_1(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::OverflowLatch),
            2 => Some(Self::ReqOverCap),
            3 => Some(Self::InflightOnly),
            4 => Some(Self::PendingEstOnly),
            5 => Some(Self::CancelDebtOnly),
            6 => Some(Self::Combined),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WarmNestProbeOrigin {
    RamCached = 0,
    NewImagesRam = 1,
    NewImagesDiskTier = 2,
}

impl WarmNestProbeOrigin {
    pub const ALL: [Self; 3] = [
        Self::RamCached,
        Self::NewImagesRam,
        Self::NewImagesDiskTier,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::RamCached => "ram_cached",
            Self::NewImagesRam => "new_images_ram",
            Self::NewImagesDiskTier => "new_images_disk_tier",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WarmNestProbePathEvent {
    AttemptAllowed = 0,
    CancelledBeforeSend = 1,
    Sent = 2,
    Accepted = 3,
    Rejected = 4,
    UnknownTerminal = 5,
    RerouteSwitchedRing = 6,
    RerouteSameRingFallback = 7,
    RerouteBudgetExhausted = 8,
}

impl WarmNestProbePathEvent {
    pub const ALL: [Self; 9] = [
        Self::AttemptAllowed,
        Self::CancelledBeforeSend,
        Self::Sent,
        Self::Accepted,
        Self::Rejected,
        Self::UnknownTerminal,
        Self::RerouteSwitchedRing,
        Self::RerouteSameRingFallback,
        Self::RerouteBudgetExhausted,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::AttemptAllowed => "attempt_allowed",
            Self::CancelledBeforeSend => "cancelled_before_send",
            Self::Sent => "sent",
            Self::Accepted => "accepted",
            Self::Rejected => "rejected",
            Self::UnknownTerminal => "unknown_terminal",
            Self::RerouteSwitchedRing => "reroute_switched_ring",
            Self::RerouteSameRingFallback => "reroute_same_ring_fallback",
            Self::RerouteBudgetExhausted => "reroute_budget_exhausted",
        }
    }
}

pub const WARM_NEST_PROBE_REJECT_REASONS: [&str; 11] = [
    "on_disk",
    "no_source",
    "no_session",
    "not_yield_eligible",
    "no_ram_persist",
    "session_busy",
    "unsupported",
    "new_images_unspooled",
    "no_slot",
    "persist_would_spill",
    "other",
];

pub fn canonical_warm_nest_reject_reason(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "on_disk" => "on_disk",
        "no_source" => "no_source",
        "no_session" => "no_session",
        "not_yield_eligible" => "not_yield_eligible",
        "no_ram_persist" => "no_ram_persist",
        "session_busy" => "session_busy",
        "unsupported" => "unsupported",
        "new_images_unspooled" => "new_images_unspooled",
        "no_slot" => "no_slot",
        "persist_would_spill" => "persist_would_spill",
        _ => "other",
    }
}

pub const WARM_NEST_REJECT_MS_BUCKETS: &[(&str, f64)] = &[
    ("0.25", 0.25),
    ("0.5", 0.5),
    ("1.0", 1.0),
    ("2.5", 2.5),
    ("5.0", 5.0),
    ("10.0", 10.0),
    ("25.0", 25.0),
    ("50.0", 50.0),
    ("100.0", 100.0),
    ("250.0", 250.0),
    ("500.0", 500.0),
    ("1000.0", 1000.0),
];

pub const ANCHOR_SKIP_REASONS: [&str; 5] = [
    "preamble_depth",
    "preamble_key_len",
    "preamble_truncated",
    "no_messages",
    "other",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VisionFallbackReason {
    AmbiguousImageBlocks = 0,
    BaselineWarmImages = 1,
    LegacyWorker = 2,
    MixedFleet = 3,
    VisionStale = 4,
    NonchunkedWorker = 5,
    EncoderTimeoutDegraded = 6,
    InvalidPolicy = 7,
    HeterogeneousPolicy = 8,
    InflightScanCap = 9,
    PermitDebtOverflow = 10,
    PermitSaturated = 11,
    BodyBudgetSaturated = 12,
    DivertNoIdleConn = 13,
    PreWriteRevoked = 14,
}

impl VisionFallbackReason {
    pub const ALL: [Self; 15] = [
        Self::AmbiguousImageBlocks,
        Self::BaselineWarmImages,
        Self::LegacyWorker,
        Self::MixedFleet,
        Self::VisionStale,
        Self::NonchunkedWorker,
        Self::EncoderTimeoutDegraded,
        Self::InvalidPolicy,
        Self::HeterogeneousPolicy,
        Self::InflightScanCap,
        Self::PermitDebtOverflow,
        Self::PermitSaturated,
        Self::BodyBudgetSaturated,
        Self::DivertNoIdleConn,
        Self::PreWriteRevoked,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::AmbiguousImageBlocks => "ambiguous_image_blocks",
            Self::BaselineWarmImages => "baseline_warm_images",
            Self::LegacyWorker => "legacy_worker",
            Self::MixedFleet => "mixed_fleet",
            Self::VisionStale => "vision_stale",
            Self::NonchunkedWorker => "nonchunked_worker",
            Self::EncoderTimeoutDegraded => "encoder_timeout_degraded",
            Self::InvalidPolicy => "invalid_policy",
            Self::HeterogeneousPolicy => "heterogeneous_policy",
            Self::InflightScanCap => "inflight_scan_cap",
            Self::PermitDebtOverflow => "permit_debt_overflow",
            Self::PermitSaturated => "permit_saturated",
            Self::BodyBudgetSaturated => "body_budget_saturated",
            Self::DivertNoIdleConn => "divert_no_idle_conn",
            Self::PreWriteRevoked => "pre_write_revoked",
        }
    }
}

pub const TTFT_BUCKETS: &[(&str, f64)] = &[
    ("0.05", 0.05),
    ("0.1", 0.1),
    ("0.25", 0.25),
    ("0.5", 0.5),
    ("1.0", 1.0),
    ("2.5", 2.5),
    ("5.0", 5.0),
    ("15.0", 15.0),
    ("20.0", 20.0),
    ("30.0", 30.0),
    ("45.0", 45.0),
    ("60.0", 60.0),
    ("300.0", 300.0),
];

const TPOT_BUCKETS: &[(&str, f64)] = &[
    ("0.005", 0.005), ("0.008", 0.008), ("0.01", 0.01), ("0.012", 0.012),
    ("0.015", 0.015), ("0.02", 0.02), ("0.03", 0.03), ("0.05", 0.05),
    ("0.1", 0.1), ("0.25", 0.25), ("0.5", 0.5), ("1.0", 1.0), ("5.0", 5.0),
];

pub const BODY_BUCKETS: &[u64] = &[
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
    67108864,
    134217728,
    268435456,
    402653184,
];

#[derive(Debug, Clone, Copy, Default)]
pub struct RuntimeGauges {
    pub active_requests: usize,
    pub draining: bool,
    pub inflight_body_bytes: usize,
    pub parse_tasks_inflight: usize,
    pub upstream_keepalive: (u64, u64),
    pub host_credit_floor_bytes: Option<u64>,
}

#[derive(Debug, Clone)]
struct DurationHistogram {
    bounds: &'static [(&'static str, f64)],
    buckets: BTreeMap<(String, String), (Vec<u64>, u64, f64)>,
}

impl DurationHistogram {
    fn new(bounds: &'static [(&'static str, f64)]) -> Self {
        Self { bounds, buckets: BTreeMap::new() }
    }

    fn observe(&mut self, worker: &str, endpoint: &str, seconds: f64) {
        let (buckets, count, sum) = self.buckets.entry((worker.into(), endpoint.into()))
            .or_insert_with(|| (vec![0; self.bounds.len()], 0, 0.0));
        *sum += seconds;
        *count += 1;
        for (bucket, (_, bound)) in buckets.iter_mut().zip(self.bounds) {
            *bucket += u64::from(seconds <= *bound);
        }
    }

    fn render(&self, name: &str, out: &mut String) {
        let _ = writeln!(out, "# TYPE {name} histogram");
        for ((worker, endpoint), (buckets, count, sum)) in &self.buckets {
            let labels = format!("worker=\"{}\",endpoint=\"{}\"", esc(worker), esc(endpoint));
            for ((label, _), value) in self.bounds.iter().zip(buckets) {
                let _ = writeln!(out, "{name}_bucket{{{labels},le=\"{label}\"}} {value}");
            }
            let _ = writeln!(out, "{name}_bucket{{{labels},le=\"+Inf\"}} {count}");
            let _ = writeln!(out, "{name}_sum{{{labels}}} {sum:.6}");
            let _ = writeln!(out, "{name}_count{{{labels}}} {count}");
        }
    }
}

#[derive(Debug, Clone)]
struct WarmNestRejectMsHistogram {
    bounds: &'static [(&'static str, f64)],
    buckets: BTreeMap<String, (Vec<u64>, u64, f64)>,
}

impl WarmNestRejectMsHistogram {
    fn new(bounds: &'static [(&'static str, f64)]) -> Self {
        Self { bounds, buckets: BTreeMap::new() }
    }

    fn observe(&mut self, worker: &str, ms: f64) {
        let clamped = if ms.is_finite() && ms >= 0.0 { ms } else { 0.0 };
        let (buckets, count, sum) = self
            .buckets
            .entry(worker.into())
            .or_insert_with(|| (vec![0; self.bounds.len()], 0, 0.0));
        *sum += clamped;
        *count += 1;
        for (bucket, (_, bound)) in buckets.iter_mut().zip(self.bounds) {
            *bucket += u64::from(clamped <= *bound);
        }
    }

    fn render(&self, name: &str, out: &mut String) {
        let _ = writeln!(out, "# TYPE {name} histogram");
        for (worker, (buckets, count, sum)) in &self.buckets {
            let labels = format!("worker=\"{}\"", esc(worker));
            for ((label, _), value) in self.bounds.iter().zip(buckets) {
                let _ = writeln!(out, "{name}_bucket{{{labels},le=\"{label}\"}} {value}");
            }
            let _ = writeln!(out, "{name}_bucket{{{labels},le=\"+Inf\"}} {count}");
            let _ = writeln!(out, "{name}_sum{{{labels}}} {sum:.6}");
            let _ = writeln!(out, "{name}_count{{{labels}}} {count}");
        }
    }
}

#[derive(Debug, Clone, Default)]
struct AdmissionMetricsMaps {
    warm_nest_probe_sent_total: BTreeMap<String, u64>,
    warm_nest_probe_rejected_total: BTreeMap<(String, &'static str), u64>,
    warm_nest_probe_failover_total: BTreeMap<(String, String, &'static str), u64>,
    /// Terminal outcomes sharing the single `admission_maps` snapshot with `sent`/`rejected`/
    /// `fallback_attempted` so single scrapes never report terminals exceeding denominators:
    /// `[accepted, unknown_terminal, fallback_completed]`.
    warm_nest_probe_terminal_outcomes: [u64; 3],
    cost_route_decisions: BTreeMap<(&'static str, &'static str), u64>,
    cost_shadow_disagree_by_reason: [u64; 5],
    image_spool_affinity_predicted_hit_delta_total: BTreeMap<String, u64>,
}

const WARM_NEST_PROBE_OUTCOMES: [&str; 6] = [
    "sent",
    "accepted",
    "rejected",
    "unknown_terminal",
    "fallback_attempted",
    "fallback_completed",
];

#[derive(Debug, Clone)]
struct MetricsInner {
    requests_total: BTreeMap<(String, String, String, u16), u64>,
    failover_total: BTreeMap<(String, String, String), u64>,
    warm_nest_probe_reject_ms: WarmNestRejectMsHistogram,
    warm_nest_skip_total: BTreeMap<&'static str, u64>,
    ttft: DurationHistogram,
    tpot: DurationHistogram,
    tpot_unmeasured: u64,
    buffered_duration: DurationHistogram,
    no_semantic_output: u64,
    credit_rejected: u64,
    cache_usage: [u64; 3],
    cache_hit_depth: [u64; 5],
    prefix_continuity: [u64; 3],
    body_counts: BTreeMap<(String, String), u64>,
    body_sum: BTreeMap<String, f64>,
    body_total: BTreeMap<String, u64>,
    anchor_skip_total: [u64; 5],         // preamble_depth, preamble_key_len, preamble_truncated, no_messages, other
    folded_strings_total: u64,
    folded_bytes_total: u64,
    fetch_slices_total: u64,
    ghost_hit_total: BTreeMap<String, u64>,
    causal_candidate_skip_total: BTreeMap<(String, CausalSkipReason), u64>,
    causal_fresh_probe_sent_total: BTreeMap<String, u64>,
    causal_fresh_probe_response_total: BTreeMap<(String, CausalFreshProbeOutcome), u64>,
    causal_sample_total: BTreeMap<(String, CausalSampleOutcome), u64>,
    causal_aborts_cleared_operator_reset_total: BTreeMap<String, u64>,
    causal_overflow_cleared_operator_reset_total: BTreeMap<String, u64>,
}

impl Default for MetricsInner {
    fn default() -> Self {
        Self {
            requests_total: BTreeMap::new(),
            failover_total: BTreeMap::new(),
            warm_nest_probe_reject_ms: WarmNestRejectMsHistogram::new(WARM_NEST_REJECT_MS_BUCKETS),
            warm_nest_skip_total: BTreeMap::new(),
            ttft: DurationHistogram::new(TTFT_BUCKETS),
            tpot: DurationHistogram::new(TPOT_BUCKETS),
            tpot_unmeasured: 0,
            buffered_duration: DurationHistogram::new(TTFT_BUCKETS),
            no_semantic_output: 0,
            credit_rejected: 0,
            cache_usage: [0; 3],
            cache_hit_depth: [0; 5],
            prefix_continuity: [0; 3],
            body_counts: BTreeMap::new(),
            body_sum: BTreeMap::new(),
            body_total: BTreeMap::new(),
            anchor_skip_total: [0, 0, 0, 0, 0],
            folded_strings_total: 0,
            folded_bytes_total: 0,
            fetch_slices_total: 0,
            ghost_hit_total: BTreeMap::new(),
            causal_candidate_skip_total: BTreeMap::new(),
            causal_fresh_probe_sent_total: BTreeMap::new(),
            causal_fresh_probe_response_total: BTreeMap::new(),
            causal_sample_total: BTreeMap::new(),
            causal_aborts_cleared_operator_reset_total: BTreeMap::new(),
            causal_overflow_cleared_operator_reset_total: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Default)]
pub struct MetricsRegistry {
    inner: Mutex<MetricsInner>,
    /// First-byte admission path worker-keyed counters isolated from `inner` so
    /// deep-cloning high-cardinality historical `requests_total`/histograms never blocks
    /// deferred admission counter flushes.
    admission_maps: Mutex<AdmissionMetricsMaps>,
    warm_nest_probe_path_total: [[std::sync::atomic::AtomicU64; 9]; 3],
    warm_nest_cap_masks: [std::sync::atomic::AtomicU64; 8],
    vision_fallback_total: [std::sync::atomic::AtomicU64; 15],
    vision_body_budget_fallback_total: [[std::sync::atomic::AtomicU64; 6]; 2],
    credit_unverified: std::sync::atomic::AtomicU64,
    session_ring_switch_total: [std::sync::atomic::AtomicU64; 3],
    process_start_time_seconds: u64,
    label_sanitizer: Arc<Mutex<WorkerLabelSanitizer>>,
    #[cfg(test)]
    pub(crate) test_admission_maps_lock_waiters: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    pub(crate) test_inner_lock_waiters: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    pub(crate) test_hold_inside_exact_ack_clone: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    pub(crate) test_inside_exact_ack_clone_entered: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    pub(crate) test_hold_inside_admission_maps_clone: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    pub(crate) test_inside_admission_maps_clone_entered: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    pub(crate) test_hold_inside_inner_clone: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    pub(crate) test_inside_inner_clone_entered: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    pub(crate) test_hold_after_inner_clone: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    pub(crate) test_after_inner_clone_entered: std::sync::atomic::AtomicUsize,
}

impl MetricsRegistry {
    fn current_unix_secs() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }

    pub fn new() -> Self {
        Self {
            process_start_time_seconds: Self::current_unix_secs(),
            ..Self::default()
        }
    }

    pub fn with_label_sanitizer(label_sanitizer: Arc<Mutex<WorkerLabelSanitizer>>) -> Self {
        Self {
            process_start_time_seconds: Self::current_unix_secs(),
            label_sanitizer,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub(crate) fn admission_failover_key_count_for_test(&self) -> usize {
        self.admission_maps
            .lock()
            .unwrap()
            .warm_nest_probe_failover_total
            .len()
    }

    pub fn sanitize_worker_label(&self, id: &str) -> String {
        self.label_sanitizer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sanitize(id)
    }

    pub fn inc_causal_candidate_skip(&self, worker: &str, reason: CausalSkipReason) {
        let wid = self.sanitize_worker_label(worker);
        #[cfg(test)]
        self.test_inner_lock_waiters
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        let mut inner = self.inner.lock().unwrap();
        *inner.causal_candidate_skip_total.entry((wid, reason)).or_insert(0) += 1;
    }

    pub fn inc_causal_fresh_probe_sent(&self, worker: &str) {
        let wid = self.sanitize_worker_label(worker);
        let mut inner = self.inner.lock().unwrap();
        *inner.causal_fresh_probe_sent_total.entry(wid).or_insert(0) += 1;
    }

    pub fn inc_causal_fresh_probe_response(&self, worker: &str, outcome: CausalFreshProbeOutcome) {
        let wid = self.sanitize_worker_label(worker);
        let mut inner = self.inner.lock().unwrap();
        *inner
            .causal_fresh_probe_response_total
            .entry((wid, outcome))
            .or_insert(0) += 1;
    }

    pub fn inc_causal_sample(&self, worker: &str, outcome: CausalSampleOutcome) {
        let wid = self.sanitize_worker_label(worker);
        let mut inner = self.inner.lock().unwrap();
        *inner.causal_sample_total.entry((wid, outcome)).or_insert(0) += 1;
    }

    pub fn inc_causal_aborts_cleared_operator_reset(&self, worker: &str, count: u64) {
        if count == 0 {
            return;
        }
        let wid = self.sanitize_worker_label(worker);
        #[cfg(test)]
        self.test_inner_lock_waiters
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        let mut inner = self.inner.lock().unwrap();
        *inner
            .causal_aborts_cleared_operator_reset_total
            .entry(wid)
            .or_insert(0) += count;
    }

    pub fn inc_causal_overflow_cleared_operator_reset(&self, worker: &str) {
        let wid = self.sanitize_worker_label(worker);
        let mut inner = self.inner.lock().unwrap();
        *inner
            .causal_overflow_cleared_operator_reset_total
            .entry(wid)
            .or_insert(0) += 1;
    }

    pub fn inc_vision_body_budget_fallback(&self, stage: &str, reason: BodyBudgetRejectReason) {
        let s_idx = match stage {
            "select" => 0,
            "recheck" => 1,
            _ => return,
        };
        self.vision_body_budget_fallback_total[s_idx][reason as usize]
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn inc_warm_nest_probe_path(
        &self,
        origin: WarmNestProbeOrigin,
        event: WarmNestProbePathEvent,
    ) {
        self.warm_nest_probe_path_total[origin as usize][event as usize]
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn observe_fold(&self, folded_strings: u64, folded_bytes: u64, fetch_slices: u64) {
        if folded_strings == 0 && folded_bytes == 0 && fetch_slices == 0 {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        inner.folded_strings_total += folded_strings;
        inner.folded_bytes_total += folded_bytes;
        inner.fetch_slices_total += fetch_slices;
    }

    pub fn inc_session_switch(&self, outcome: &str) {
        let idx = match outcome {
            "same" => 0,
            "switched" => 1,
            "unknown" => 2,
            _ => return,
        };
        self.session_ring_switch_total[idx].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn inc_anchor_skip(&self, reason: AnchorSkipReason) {
        let idx = match reason {
            AnchorSkipReason::None => return,
            AnchorSkipReason::PreambleDepth => 0,
            AnchorSkipReason::PreambleKeyLen => 1,
            AnchorSkipReason::PreambleTruncated => 2,
            AnchorSkipReason::NoMessages => 3,
            AnchorSkipReason::Other => 4,
        };
        let mut inner = self.inner.lock().unwrap();
        inner.anchor_skip_total[idx] += 1;
    }

    pub fn inc_req(&self, worker: &str, endpoint: &str, reason: &str, status: u16) {
        let mut inner = self.inner.lock().unwrap();
        let key = (
            worker.to_string(),
            endpoint.to_string(),
            reason.to_string(),
            status,
        );
        *inner.requests_total.entry(key).or_insert(0) += 1;
    }

    pub fn inc_failover(&self, from_w: &str, to_w: &str, cause: &str) {
        let mut inner = self.inner.lock().unwrap();
        let key = (from_w.to_string(), to_w.to_string(), cause.to_string());
        *inner.failover_total.entry(key).or_insert(0) += 1;
    }

    pub fn inc_warm_nest_probe_sent(&self, worker: &str) {
        #[cfg(test)]
        self.test_admission_maps_lock_waiters
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        let mut maps = self.admission_maps.lock().unwrap();
        *maps.warm_nest_probe_sent_total.entry(worker.to_string()).or_insert(0) += 1;
    }

    pub fn inc_warm_nest_probe_rejected(&self, worker: &str, reason: &'static str, ms: f64) {
        let reason = canonical_warm_nest_reject_reason(reason);
        {
            let mut maps = self.admission_maps.lock().unwrap();
            *maps
                .warm_nest_probe_rejected_total
                .entry((worker.to_string(), reason))
                .or_insert(0) += 1;
        }
        self.inner.lock().unwrap().warm_nest_probe_reject_ms.observe(worker, ms);
    }

    pub fn inc_warm_nest_probe_failover(&self, from_w: &str, to_w: &str, reason: &'static str) {
        let reason = canonical_warm_nest_reject_reason(reason);
        #[cfg(test)]
        self.test_admission_maps_lock_waiters
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        let mut maps = self.admission_maps.lock().unwrap();
        *maps
            .warm_nest_probe_failover_total
            .entry((from_w.to_string(), to_w.to_string(), reason))
            .or_insert(0) += 1;
    }

    pub fn inc_warm_nest_cap_mask(&self, mask: u8) {
        self.warm_nest_cap_masks[usize::from(mask)]
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn inc_warm_nest_probe_outcome(&self, outcome: &'static str) {
        let slot = match outcome {
            "accepted" => 0,
            "unknown_terminal" => 1,
            "fallback_completed" => 2,
            _ => return,
        };
        self.admission_maps.lock().unwrap().warm_nest_probe_terminal_outcomes[slot] += 1;
    }

    pub fn inc_warm_nest_skip(&self, reason: &'static str) {
        let mut inner = self.inner.lock().unwrap();
        *inner.warm_nest_skip_total.entry(reason).or_insert(0) += 1;
    }

    pub fn inc_image_spool_affinity_predicted_hit_delta(&self, worker: &str, delta: u64) {
        if delta == 0 {
            return;
        }
        let mut maps = self.admission_maps.lock().unwrap();
        *maps
            .image_spool_affinity_predicted_hit_delta_total
            .entry(worker.to_string())
            .or_insert(0) += delta;
    }

    pub fn observe_ttft(&self, worker: &str, endpoint: &str, sec: f64) {
        self.inner.lock().unwrap().ttft.observe(worker, endpoint, sec);
    }

    pub fn observe_tpot(&self, worker: &str, endpoint: &str, sec: f64) {
        self.inner.lock().unwrap().tpot.observe(worker, endpoint, sec);
    }

    pub fn inc_tpot_unmeasured(&self) {
        self.inner.lock().unwrap().tpot_unmeasured += 1;
    }

    pub fn observe_buffered_duration(&self, worker: &str, endpoint: &str, sec: f64) {
        self.inner.lock().unwrap().buffered_duration.observe(worker, endpoint, sec);
    }

    pub fn inc_no_semantic_output(&self) {
        self.inner.lock().unwrap().no_semantic_output += 1;
    }

    pub fn inc_credit_unverified(&self) {
        self.credit_unverified.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn observe_cost_route(&self, mode: &'static str, choice: &'static str, reason: Option<CostShadowDisagreeReason>) {
        let mut maps = self.admission_maps.lock().unwrap();
        if let Some(reason) = reason {
            maps.cost_shadow_disagree_by_reason[reason as usize] += 1;
        }
        *maps.cost_route_decisions.entry((mode, choice)).or_default() += 1;
    }

    pub fn observe_cache_depth(&self, depth: crate::sse::CacheDepth) {
        self.inner.lock().unwrap().cache_hit_depth[depth as usize] += 1;
    }

    pub(crate) fn observe_prefix_continuity(&self, outcome: crate::engine::PrefixContinuity) {
        self.inner.lock().unwrap().prefix_continuity[outcome as usize] += 1;
    }

    pub fn observe_cache_usage(&self, usage: crate::sse::CacheUsage) {
        #[cfg(test)]
        self.test_inner_lock_waiters
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        self.inner.lock().unwrap().cache_usage[usage as usize] += 1;
    }

    pub fn inc_credit_rejected(&self) {
        self.inner.lock().unwrap().credit_rejected += 1;
    }

    pub fn inc_ghost_hit(&self, worker: &str) {
        *self.inner.lock().unwrap().ghost_hit_total.entry(worker.to_string()).or_insert(0) += 1;
    }

    pub fn inc_vision_fallback(&self, reason: VisionFallbackReason) {
        self.vision_fallback_total[reason as usize]
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn vision_fallback_count(&self, reason: VisionFallbackReason) -> u64 {
        self.vision_fallback_total[reason as usize]
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn observe_body(&self, endpoint: &str, nbytes: usize) {
        let mut inner = self.inner.lock().unwrap();
        *inner.body_sum.entry(endpoint.to_string()).or_insert(0.0) += nbytes as f64;
        *inner.body_total.entry(endpoint.to_string()).or_insert(0) += 1;
        let n_u64 = nbytes as u64;
        for &bound in BODY_BUCKETS {
            if n_u64 <= bound {
                let bk = (endpoint.to_string(), bound.to_string());
                *inner.body_counts.entry(bk).or_insert(0) += 1;
            }
        }
        let inf_k = (endpoint.to_string(), "+Inf".to_string());
        *inner.body_counts.entry(inf_k).or_insert(0) += 1;
    }

    pub fn render_prometheus(&self, engine: &RouterEngine, gauges: RuntimeGauges) -> String {
        let snap = engine.metrics_snapshot();
        self.render_prometheus_from_snapshot(&snap, gauges)
    }

    pub fn render_prometheus_without_shadow(&self, engine: &RouterEngine, gauges: RuntimeGauges) -> String {
        let snap = engine.metrics_snapshot();
        self.render_prometheus_from_snapshot_without_shadow(&snap, gauges)
    }

    pub fn render_prometheus_from_snapshot(&self, snap: &EngineMetricsSnapshot, gauges: RuntimeGauges) -> String {
        let mut out = self.render_prometheus_from_snapshot_without_shadow(snap, gauges);
        Self::append_prefix_shadow_prometheus(&mut out, snap.prefix_shadow);
        out
    }

    pub fn render_prometheus_from_snapshot_without_shadow(
        &self,
        snap: &EngineMetricsSnapshot,
        gauges: RuntimeGauges,
    ) -> String {
        let worker_labels: Vec<String> = snap
            .workers
            .iter()
            .map(|w| w.sanitized_worker_label.clone())
            .collect();
        let resolved_workers: Vec<(bool, (usize, f64, bool, bool))> = snap
            .workers
            .iter()
            .map(|w| w.resolve_outside_eng(snap.ts))
            .collect();
        self.render_prometheus_with_resolved(snap, gauges, &worker_labels, &resolved_workers)
    }

    pub fn render_prometheus_with_resolved(
        &self,
        snap: &EngineMetricsSnapshot,
        gauges: RuntimeGauges,
        worker_labels: &[String],
        resolved_workers: &[(bool, (usize, f64, bool, bool))],
    ) -> String {
        // Phase 2 (strictly outside `eng` lock): aggregate `_other` gauges, snapshot `exact_ack_map`,
        // sample lock-free atomics + lightweight `admission_maps`, and deep-clone historical
        // `MetricsInner` under its own isolated mutex, then drop ALL locks before formatting.
        let mut causal_gauges: BTreeMap<String, (usize, f64, bool, bool)> = BTreeMap::new();
        for (label, &(_, (pending, oldest_s, overflow, perm_fenced))) in
            worker_labels.iter().zip(resolved_workers)
        {
            let agg = causal_gauges.entry(label.clone()).or_insert((0, 0.0, false, false));
            agg.0 = agg.0.saturating_add(pending);
            agg.1 = agg.1.max(oldest_s);
            agg.2 |= overflow;
            agg.3 |= perm_fenced;
        }
        let exact_ack_map = {
            let guard = snap
                .causal_exact_ack_cleared
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            #[cfg(test)]
            {
                self.test_inside_exact_ack_clone_entered
                    .fetch_add(1, std::sync::atomic::Ordering::Release);
                while self
                    .test_hold_inside_exact_ack_clone
                    .load(std::sync::atomic::Ordering::Acquire)
                {
                    std::thread::yield_now();
                }
            }
            guard.clone()
        };

        let admission_maps = {
            let guard = self.admission_maps.lock().unwrap();
            #[cfg(test)]
            {
                self.test_inside_admission_maps_clone_entered
                    .fetch_add(1, std::sync::atomic::Ordering::Release);
                while self
                    .test_hold_inside_admission_maps_clone
                    .load(std::sync::atomic::Ordering::Acquire)
                {
                    std::thread::yield_now();
                }
            }
            guard.clone()
        };
        let credit_unverified = self.credit_unverified.load(std::sync::atomic::Ordering::Relaxed);
        let session_ring_switch_total = [
            self.session_ring_switch_total[0].load(std::sync::atomic::Ordering::Relaxed),
            self.session_ring_switch_total[1].load(std::sync::atomic::Ordering::Relaxed),
            self.session_ring_switch_total[2].load(std::sync::atomic::Ordering::Relaxed),
        ];
        let warm_nest_cap_masks = std::array::from_fn::<u64, 8, _>(|i| {
            self.warm_nest_cap_masks[i].load(std::sync::atomic::Ordering::Relaxed)
        });
        let vision_fallback_total = std::array::from_fn::<u64, 15, _>(|i| {
            self.vision_fallback_total[i].load(std::sync::atomic::Ordering::Relaxed)
        });
        let mut vision_body_budget_fallback_total = [[0u64; 6]; 2];
        for s in 0..2 {
            for r in 0..6 {
                vision_body_budget_fallback_total[s][r] =
                    self.vision_body_budget_fallback_total[s][r].load(std::sync::atomic::Ordering::Relaxed);
            }
        }
        let mut warm_nest_probe_path_total = [[0u64; 9]; 3];
        for o in 0..3 {
            for e in 0..9 {
                warm_nest_probe_path_total[o][e] =
                    self.warm_nest_probe_path_total[o][e].load(std::sync::atomic::Ordering::Relaxed);
            }
        }

        let inner = {
            let guard = self.inner.lock().unwrap();
            #[cfg(test)]
            {
                self.test_inside_inner_clone_entered
                    .fetch_add(1, std::sync::atomic::Ordering::Release);
                while self
                    .test_hold_inside_inner_clone
                    .load(std::sync::atomic::Ordering::Acquire)
                {
                    std::thread::yield_now();
                }
            }
            guard.clone()
        };
        #[cfg(test)]
        {
            self.test_after_inner_clone_entered
                .fetch_add(1, std::sync::atomic::Ordering::Release);
            while self
                .test_hold_after_inner_clone
                .load(std::sync::atomic::Ordering::Acquire)
            {
                std::thread::yield_now();
            }
        }
        let mut out = String::with_capacity(4096);

        let estimator = &snap.output_estimator_v2;
        if estimator.measured > 0 {
            let n = estimator.measured as f64;
            let _ = writeln!(out, "deepseek_router_output_estimator_v2_signed_err {}", estimator.signed_error_sum / n);
            let _ = writeln!(out, "deepseek_router_output_estimator_v2_abs_err {}", estimator.absolute_error_sum / n);
        }
        let _ = writeln!(out, "deepseek_router_output_estimator_v2_measured_total {}", estimator.measured);
        let _ = writeln!(out, "deepseek_router_output_estimator_v2_tail_underest_total {}", estimator.tail_underest);
        let _ = writeln!(out, "deepseek_router_output_estimator_v2_tail_samples_total {}", estimator.tail_samples);
        let _ = writeln!(out, "deepseek_router_output_estimator_v2_censored_total {}", estimator.censored);

        let _ = writeln!(out, "# TYPE deepseek_router_prefill_estimate_clamped_total counter");
        let _ = writeln!(out, "deepseek_router_prefill_estimate_clamped_total {}", snap.prefill_estimate_clamped);
        let _ = writeln!(out, "# TYPE deepseek_router_cost_route_decisions_total counter");
        for ((mode, choice), n) in &admission_maps.cost_route_decisions {
            let _ = writeln!(out, "deepseek_router_cost_route_decisions_total{{mode=\"{mode}\",choice=\"{choice}\"}} {n}");
        }
        let _ = writeln!(out, "# TYPE deepseek_router_cost_shadow_disagree_total counter");
        let _ = writeln!(
            out,
            "deepseek_router_cost_shadow_disagree_total {}",
            admission_maps.cost_shadow_disagree_by_reason.iter().sum::<u64>()
        );
        let _ = writeln!(out, "# TYPE deepseek_router_cost_shadow_disagree_by_reason_total counter");
        use CostShadowDisagreeReason::{WaitVsRecompute, WarningZone, ColdTiebreak, ColdScoring, Other};
        for reason in [WaitVsRecompute, WarningZone, ColdTiebreak, ColdScoring, Other] {
            let n = admission_maps.cost_shadow_disagree_by_reason[reason as usize];
            let _ = writeln!(out, "deepseek_router_cost_shadow_disagree_by_reason_total{{reason=\"{}\"}} {n}", reason.as_str());
        }
        let _ = writeln!(out, "# TYPE deepseek_router_affinity_usage_calibration_total counter");
        use crate::sse::CacheUsage::{Hit, Miss, Unknown};
        for outcome in [Hit, Miss, Unknown] {
            let _ = writeln!(out, "deepseek_router_affinity_usage_calibration_total{{outcome=\"{}\"}} {}", outcome.as_str(), inner.cache_usage[outcome as usize]);
        }
        let _ = writeln!(out, "# TYPE deepseek_router_cache_hit_depth_total counter");
        for depth in crate::sse::CacheDepth::ALL {
            let _ = writeln!(out, "deepseek_router_cache_hit_depth_total{{depth=\"{}\"}} {}", depth.as_str(), inner.cache_hit_depth[depth as usize]);
        }
        let _ = writeln!(out, "# TYPE deepseek_router_prefix_continuity_total counter");
        for outcome in crate::engine::PrefixContinuity::ALL {
            let _ = writeln!(out, "deepseek_router_prefix_continuity_total{{outcome=\"{}\"}} {}", outcome.as_str(), inner.prefix_continuity[outcome as usize]);
        }
        let _ = writeln!(out, "# TYPE deepseek_router_ghost_hit_total counter");
        for (wid, n) in &inner.ghost_hit_total {
            let _ = writeln!(out, "deepseek_router_ghost_hit_total{{worker=\"{}\"}} {n}", esc(wid));
        }
        let _ = writeln!(out, "# TYPE deepseek_router_upstream_keepalive_total counter");
        for (outcome, n) in [("configured", gauges.upstream_keepalive.0), ("failed", gauges.upstream_keepalive.1)] {
            let _ = writeln!(out, "deepseek_router_upstream_keepalive_total{{outcome=\"{outcome}\"}} {n}");
        }
        let _ = writeln!(out, "# TYPE deepseek_router_process_start_time_seconds gauge");
        let _ = writeln!(
            out,
            "deepseek_router_process_start_time_seconds {}",
            self.process_start_time_seconds
        );
        let _ = writeln!(out, "# TYPE deepseek_router_active_requests gauge");
        let _ = writeln!(out, "deepseek_router_active_requests {}", gauges.active_requests);
        let _ = writeln!(out, "# TYPE deepseek_router_draining gauge");
        let _ = writeln!(
            out,
            "deepseek_router_draining {}",
            if gauges.draining { 1 } else { 0 }
        );
        let _ = writeln!(out, "# TYPE deepseek_router_inflight_body_bytes gauge");
        let _ = writeln!(
            out,
            "deepseek_router_inflight_body_bytes {}",
            gauges.inflight_body_bytes
        );
        let _ = writeln!(out, "# TYPE deepseek_router_parse_tasks_inflight gauge");
        let _ = writeln!(
            out,
            "deepseek_router_parse_tasks_inflight {}",
            gauges.parse_tasks_inflight
        );
        let _ = writeln!(out, "# TYPE deepseek_router_prefix_entries gauge");
        let _ = writeln!(
            out,
            "deepseek_router_prefix_entries {}",
            snap.prefix_entries
        );
        let _ = writeln!(out, "# TYPE deepseek_router_session_entries gauge");
        let _ = writeln!(
            out,
            "deepseek_router_session_entries {}",
            snap.session_entries
        );
        let _ = writeln!(
            out,
            "# TYPE deepseek_router_deferred_delete_aborted_total counter"
        );
        let _ = writeln!(
            out,
            "deepseek_router_deferred_delete_aborted_total {}",
            snap.deferred_delete_aborted_coverage_lost
        );

        let _ = writeln!(out, "# TYPE deepseek_router_mem_low_hard_gib gauge");
        let _ = writeln!(out, "deepseek_router_mem_low_hard_gib {}", snap.mem_low_hard_gib);
        let _ = writeln!(out, "# TYPE deepseek_router_mem_high_ok_gib gauge");
        let _ = writeln!(out, "deepseek_router_mem_high_ok_gib {}", snap.mem_high_ok_gib);
        if let Some(floor_bytes) = gauges.host_credit_floor_bytes {
            let _ = writeln!(out, "# TYPE deepseek_router_host_credit_floor_gib gauge");
            let _ = writeln!(
                out,
                "deepseek_router_host_credit_floor_gib {}",
                floor_bytes as f64 / 1_073_741_824.0
            );
        }

        let _ = writeln!(out, "# TYPE deepseek_router_inflight gauge");
        let _ = writeln!(out, "# TYPE deepseek_router_worker_eligible gauge");
        let _ = writeln!(out, "# TYPE deepseek_router_worker_hot_only gauge");
        let _ = writeln!(out, "# TYPE deepseek_router_worker_in_warning_zone gauge");
        let _ = writeln!(out, "# TYPE deepseek_router_worker_mem_avail_gib gauge");
        for name in ["active_slots", "queued_reqs", "min_mem_credit_gib"] {
            let _ = writeln!(out, "# TYPE deepseek_router_worker_{name} gauge");
        }
        for (w, &(eligible, _)) in snap.workers.iter().zip(resolved_workers) {
            let wid = esc(&w.worker_id);
            let _ = writeln!(out, "deepseek_router_inflight{{worker=\"{wid}\"}} {}", w.local_inflight);
            let _ = writeln!(
                out,
                "deepseek_router_worker_eligible{{worker=\"{wid}\"}} {}",
                if eligible { 1 } else { 0 }
            );
            let _ = writeln!(
                out,
                "deepseek_router_worker_hot_only{{worker=\"{wid}\"}} {}",
                if w.hot_only { 1 } else { 0 }
            );
            let _ = writeln!(
                out,
                "deepseek_router_worker_in_warning_zone{{worker=\"{wid}\"}} {}",
                if w.in_warning_zone { 1 } else { 0 }
            );
            if let Some(min_credit) = w.v2_min_mem_credit_gib {
                let _ = writeln!(out, "deepseek_router_worker_active_slots{{worker=\"{wid}\"}} {}", w.active_slots);
                let _ = writeln!(out, "deepseek_router_worker_queued_reqs{{worker=\"{wid}\"}} {}", w.queued_reqs);
                let _ = writeln!(out, "deepseek_router_worker_min_mem_credit_gib{{worker=\"{wid}\"}} {}", min_credit);
            }
            if let Some(mem) = w.min_mem_avail_gib {
                let _ = writeln!(
                    out,
                    "deepseek_router_worker_mem_avail_gib{{worker=\"{wid}\"}} {mem:.2}"
                );
            }
        }

        let _ = writeln!(out, "# TYPE deepseek_router_requests_total counter");
        for ((wid, ep, reason, st), cnt) in &inner.requests_total {
            let _ = writeln!(
                out,
                "deepseek_router_requests_total{{worker=\"{}\",endpoint=\"{}\",reason=\"{}\",status=\"{}\"}} {}",
                esc(wid),
                esc(ep),
                esc(reason),
                st,
                cnt
            );
        }

        let _ = writeln!(out, "# TYPE deepseek_router_failover_total counter");
        for ((fw, tw, cause), cnt) in &inner.failover_total {
            let _ = writeln!(
                out,
                "deepseek_router_failover_total{{from_worker=\"{}\",to_worker=\"{}\",cause=\"{}\"}} {}",
                esc(fw),
                esc(tw),
                esc(cause),
                cnt
            );
        }

        let _ = writeln!(out, "# TYPE deepseek_router_warm_nest_probe_sent_total counter");
        for (wid, cnt) in &admission_maps.warm_nest_probe_sent_total {
            let _ = writeln!(
                out,
                "deepseek_router_warm_nest_probe_sent_total{{worker=\"{}\"}} {}",
                esc(wid),
                cnt
            );
        }

        let _ = writeln!(out, "# TYPE deepseek_router_warm_nest_probe_rejected_total counter");
        for ((wid, reason), cnt) in &admission_maps.warm_nest_probe_rejected_total {
            let _ = writeln!(
                out,
                "deepseek_router_warm_nest_probe_rejected_total{{worker=\"{}\",reason=\"{}\"}} {}",
                esc(wid),
                reason,
                cnt
            );
        }

        let _ = writeln!(out, "# TYPE deepseek_router_warm_nest_probe_failover_total counter");
        for ((fw, tw, reason), cnt) in &admission_maps.warm_nest_probe_failover_total {
            let _ = writeln!(
                out,
                "deepseek_router_warm_nest_probe_failover_total{{from_worker=\"{}\",to_worker=\"{}\",reason=\"{}\"}} {}",
                esc(fw),
                esc(tw),
                reason,
                cnt
            );
        }

        let sent_total: u64 = admission_maps.warm_nest_probe_sent_total.values().copied().sum();
        let rejected_total: u64 = admission_maps.warm_nest_probe_rejected_total.values().copied().sum();
        let fallback_attempted_total: u64 = admission_maps.warm_nest_probe_failover_total.values().copied().sum();
        let _ = writeln!(out, "# TYPE deepseek_router_warm_nest_probe_total counter");
        for (idx, outcome) in WARM_NEST_PROBE_OUTCOMES.iter().enumerate() {
            let count = match idx {
                0 => sent_total,
                1 => admission_maps.warm_nest_probe_terminal_outcomes[0],
                2 => rejected_total,
                3 => admission_maps.warm_nest_probe_terminal_outcomes[1],
                4 => fallback_attempted_total,
                5 => admission_maps.warm_nest_probe_terminal_outcomes[2],
                _ => 0,
            };
            let _ = writeln!(out, "deepseek_router_warm_nest_probe_total{{outcome=\"{outcome}\"}} {count}");
        }
        let _ = writeln!(out, "# TYPE deepseek_router_warm_nest_image_cap_mask_total counter");
        for (mask, count) in warm_nest_cap_masks.iter().enumerate().skip(1) {
            let _ = writeln!(out, "deepseek_router_warm_nest_image_cap_mask_total{{mask=\"{mask}\"}} {count}");
        }
        let mut coarse = BTreeMap::<_, u64>::new();
        for (&reason, &count) in &inner.warm_nest_skip_total {
            *coarse.entry(crate::engine::coarse_warm_nest_reason(reason)).or_default() += count;
        }
        let _ = writeln!(out, "# TYPE deepseek_router_warm_nest_skip_coarse_total counter");
        for (reason, count) in &coarse {
            let _ = writeln!(out, "deepseek_router_warm_nest_skip_coarse_total{{reason=\"{reason}\"}} {count}");
        }
        // The existing family serves both exact legacy reason selectors and
        // individual detail selectors. The detail family has one count per
        // decision and is the denominator for aggregate rates.
        let _ = writeln!(out, "# TYPE deepseek_router_warm_nest_skip_detail_total counter");
        for (reason, count) in &inner.warm_nest_skip_total {
            let _ = writeln!(out, "deepseek_router_warm_nest_skip_detail_total{{reason=\"{reason}\"}} {count}");
        }
        let _ = writeln!(out, "# TYPE deepseek_router_warm_nest_skip_total counter");
        for (&reason, &count) in &inner.warm_nest_skip_total {
            if !coarse.contains_key(reason) {
                let _ = writeln!(out, "deepseek_router_warm_nest_skip_total{{reason=\"{reason}\"}} {count}");
            }
        }
        for (reason, count) in coarse {
            let _ = writeln!(out, "deepseek_router_warm_nest_skip_total{{reason=\"{reason}\"}} {count}");
        }

        let _ = writeln!(
            out,
            "# TYPE deepseek_router_image_spool_affinity_predicted_hit_delta_total counter"
        );
        for (wid, cnt) in &admission_maps.image_spool_affinity_predicted_hit_delta_total {
            let _ = writeln!(
                out,
                "deepseek_router_image_spool_affinity_predicted_hit_delta_total{{worker=\"{}\"}} {}",
                esc(wid),
                cnt
            );
        }

        inner
            .warm_nest_probe_reject_ms
            .render("deepseek_router_warm_nest_probe_reject_ms", &mut out);

        inner.ttft.render("deepseek_router_ttft_seconds", &mut out);
        inner.tpot.render("deepseek_router_tpot_seconds", &mut out);
        inner.buffered_duration.render("deepseek_router_request_duration_seconds", &mut out);
        for (name, value) in [
            ("credit_unverified", credit_unverified),
            ("credit_rejected", inner.credit_rejected),
            ("no_semantic_output", inner.no_semantic_output),
            ("tpot_unmeasured", inner.tpot_unmeasured),
        ] {
            let _ = writeln!(out, "# TYPE deepseek_router_{name}_total counter");
            let _ = writeln!(out, "deepseek_router_{name}_total {value}");
        }

        let _ = writeln!(out, "# TYPE deepseek_router_body_bytes histogram");
        for ((ep, le), cnt) in &inner.body_counts {
            let _ = writeln!(
                out,
                "deepseek_router_body_bytes_bucket{{endpoint=\"{}\",le=\"{}\"}} {}",
                esc(ep),
                esc(le),
                cnt
            );
        }
        for (ep, s) in &inner.body_sum {
            let tot = inner.body_total.get(ep).copied().unwrap_or(0);
            let _ = writeln!(
                out,
                "deepseek_router_body_bytes_sum{{endpoint=\"{}\"}} {:.0}",
                esc(ep),
                s
            );
            let _ = writeln!(
                out,
                "deepseek_router_body_bytes_count{{endpoint=\"{}\"}} {}",
                esc(ep),
                tot
            );
        }

        let _ = writeln!(
            out,
            "# TYPE deepseek_router_prefix_match_set_size_total counter"
        );
        let pm = &snap.prefix_match_set_size_total;
        let _ = writeln!(
            out,
            "deepseek_router_prefix_match_set_size_total{{bucket=\"0\"}} {}",
            pm.bucket_0
        );
        let _ = writeln!(
            out,
            "deepseek_router_prefix_match_set_size_total{{bucket=\"1\"}} {}",
            pm.bucket_1
        );
        let _ = writeln!(
            out,
            "deepseek_router_prefix_match_set_size_total{{bucket=\"2plus\"}} {}",
            pm.bucket_2plus
        );

        let _ = writeln!(
            out,
            "# TYPE deepseek_router_prefix_tiebreak_attempted_total counter"
        );
        let _ = writeln!(
            out,
            "deepseek_router_prefix_tiebreak_attempted_total {}",
            snap.prefix_tiebreak_attempted_total
        );

        let _ = writeln!(
            out,
            "# TYPE deepseek_router_prefix_tiebreak_selected_total counter"
        );
        let _ = writeln!(
            out,
            "deepseek_router_prefix_tiebreak_selected_total {}",
            snap.prefix_tiebreak_selected_total
        );

        let _ = writeln!(
            out,
            "# TYPE deepseek_router_session_ring_switch_total counter"
        );
        for (idx, outcome) in ["same", "switched", "unknown"].iter().enumerate() {
            let _ = writeln!(
                out,
                "deepseek_router_session_ring_switch_total{{outcome=\"{outcome}\"}} {}",
                session_ring_switch_total[idx]
            );
        }

        let _ = writeln!(
            out,
            "# HELP deepseek_router_anchor_skip_total Requests on generation paths whose prefix anchors were empty, by skip reason"
        );
        let _ = writeln!(
            out,
            "# TYPE deepseek_router_anchor_skip_total counter"
        );
        for (idx, reason) in ANCHOR_SKIP_REASONS.iter().enumerate() {
            let _ = writeln!(
                out,
                "deepseek_router_anchor_skip_total{{reason=\"{reason}\"}} {}",
                inner.anchor_skip_total[idx]
            );
        }

        let _ = writeln!(out, "# TYPE deepseek_router_folded_strings_total counter");
        let _ = writeln!(
            out,
            "deepseek_router_folded_strings_total {}",
            inner.folded_strings_total
        );
        let _ = writeln!(out, "# TYPE deepseek_router_folded_bytes_total counter");
        let _ = writeln!(
            out,
            "deepseek_router_folded_bytes_total {}",
            inner.folded_bytes_total
        );
        let _ = writeln!(out, "# TYPE deepseek_router_fetch_slices_total counter");
        let _ = writeln!(
            out,
            "deepseek_router_fetch_slices_total {}",
            inner.fetch_slices_total
        );

        let _ = writeln!(out, "# TYPE deepseek_router_vision_fallback_total counter");
        for reason in VisionFallbackReason::ALL {
            let n = vision_fallback_total[reason as usize];
            let _ = writeln!(
                out,
                "deepseek_router_vision_fallback_total{{reason=\"{}\"}} {n}",
                reason.as_str()
            );
        }

        // ---- Track B §1.1: Causal gate dynamic gauges + sanitized counters (already aggregated outside `eng` lock) ----
        let _ = writeln!(out, "# TYPE deepseek_router_causal_pending_aborts gauge");
        for (wid, (pending, _, _, _)) in &causal_gauges {
            let _ = writeln!(out, "deepseek_router_causal_pending_aborts{{worker=\"{}\"}} {pending}", esc(wid));
        }
        let _ = writeln!(out, "# TYPE deepseek_router_causal_oldest_pending_seconds gauge");
        for (wid, (_, oldest_s, _, _)) in &causal_gauges {
            if *oldest_s == 0.0 {
                let _ = writeln!(out, "deepseek_router_causal_oldest_pending_seconds{{worker=\"{}\"}} 0.0", esc(wid));
            } else {
                let _ = writeln!(out, "deepseek_router_causal_oldest_pending_seconds{{worker=\"{}\"}} {oldest_s:.6}", esc(wid));
            }
        }
        let _ = writeln!(out, "# TYPE deepseek_router_causal_overflow gauge");
        for (wid, (_, _, overflow, _)) in &causal_gauges {
            let _ = writeln!(
                out,
                "deepseek_router_causal_overflow{{worker=\"{}\"}} {}",
                esc(wid),
                u8::from(*overflow)
            );
        }
        let _ = writeln!(out, "# TYPE deepseek_router_causal_permanently_fenced gauge");
        for (wid, (_, _, _, perm_fenced)) in &causal_gauges {
            let _ = writeln!(
                out,
                "deepseek_router_causal_permanently_fenced{{worker=\"{}\"}} {}",
                esc(wid),
                u8::from(*perm_fenced)
            );
        }

        let _ = writeln!(out, "# TYPE deepseek_router_causal_candidate_skip_total counter");
        for ((wid, reason), cnt) in &inner.causal_candidate_skip_total {
            let _ = writeln!(
                out,
                "deepseek_router_causal_candidate_skip_total{{worker=\"{}\",reason=\"{}\"}} {cnt}",
                esc(wid),
                reason.as_str()
            );
        }
        let _ = writeln!(out, "# TYPE deepseek_router_causal_fresh_probe_sent_total counter");
        for (wid, cnt) in &inner.causal_fresh_probe_sent_total {
            let _ = writeln!(
                out,
                "deepseek_router_causal_fresh_probe_sent_total{{worker=\"{}\"}} {cnt}",
                esc(wid)
            );
        }
        let _ = writeln!(out, "# TYPE deepseek_router_causal_fresh_probe_response_total counter");
        for ((wid, outcome), cnt) in &inner.causal_fresh_probe_response_total {
            let _ = writeln!(
                out,
                "deepseek_router_causal_fresh_probe_response_total{{worker=\"{}\",outcome=\"{}\"}} {cnt}",
                esc(wid),
                outcome.as_str()
            );
        }
        let _ = writeln!(out, "# TYPE deepseek_router_causal_sample_total counter");
        for ((wid, outcome), cnt) in &inner.causal_sample_total {
            let _ = writeln!(
                out,
                "deepseek_router_causal_sample_total{{worker=\"{}\",outcome=\"{}\"}} {cnt}",
                esc(wid),
                outcome.as_str()
            );
        }
        let _ = writeln!(out, "# TYPE deepseek_router_causal_aborts_cleared_total counter");
        for (wid, cnt) in &exact_ack_map {
            let _ = writeln!(
                out,
                "deepseek_router_causal_aborts_cleared_total{{worker=\"{}\",reason=\"exact_ack\"}} {cnt}",
                esc(wid)
            );
        }
        for (wid, cnt) in &inner.causal_aborts_cleared_operator_reset_total {
            let _ = writeln!(
                out,
                "deepseek_router_causal_aborts_cleared_total{{worker=\"{}\",reason=\"operator_reset\"}} {cnt}",
                esc(wid)
            );
        }
        let _ = writeln!(out, "# TYPE deepseek_router_causal_overflow_cleared_total counter");
        for (wid, cnt) in &inner.causal_overflow_cleared_operator_reset_total {
            let _ = writeln!(
                out,
                "deepseek_router_causal_overflow_cleared_total{{worker=\"{}\",reason=\"operator_reset\"}} {cnt}",
                esc(wid)
            );
        }

        // ---- Track B §1.3: Vision body budget fallback breakdown ----
        let _ = writeln!(
            out,
            "# TYPE deepseek_router_vision_body_budget_fallback_total counter"
        );
        for (s_idx, stage) in ["select", "recheck"].iter().enumerate() {
            for reason in BodyBudgetRejectReason::ALL {
                let _ = writeln!(
                    out,
                    "deepseek_router_vision_body_budget_fallback_total{{stage=\"{stage}\",reason=\"{}\"}} {}",
                    reason.as_str(),
                    vision_body_budget_fallback_total[s_idx][reason as usize]
                );
            }
        }

        // ---- Track B §1.4: Warm-nest probe path attribution ----
        let _ = writeln!(
            out,
            "# TYPE deepseek_router_warm_nest_probe_path_total counter"
        );
        for origin in WarmNestProbeOrigin::ALL {
            for event in WarmNestProbePathEvent::ALL {
                let _ = writeln!(
                    out,
                    "deepseek_router_warm_nest_probe_path_total{{origin=\"{}\",event=\"{}\"}} {}",
                    origin.as_str(),
                    event.as_str(),
                    warm_nest_probe_path_total[origin as usize][event as usize]
                );
            }
        }

        out
    }

    pub fn append_prefix_shadow_prometheus(out: &mut String, shadow: crate::engine::PrefixShadowMetrics) {
        let _ = writeln!(out, "# TYPE deepseek_router_prefix_shadow_lookups_total counter");
        let _ = writeln!(
            out,
            "deepseek_router_prefix_shadow_lookups_total {}",
            shadow.lookups_total
        );
        let _ = writeln!(
            out,
            "# TYPE deepseek_router_prefix_shadow_evicted_reappear_total counter"
        );
        for (b_idx, bucket) in ["0_50k", "50k_100k"].iter().enumerate() {
            for (s_idx, scope) in ["full_miss", "deeper_than_hit"].iter().enumerate() {
                let _ = writeln!(
                    out,
                    "deepseek_router_prefix_shadow_evicted_reappear_total{{bucket=\"{bucket}\",scope=\"{scope}\"}} {}",
                    shadow.evicted_reappear_total[b_idx][s_idx]
                );
            }
        }
        let _ = writeln!(
            out,
            "# TYPE deepseek_router_prefix_shadow_evictions_recorded_total counter"
        );
        let _ = writeln!(
            out,
            "deepseek_router_prefix_shadow_evictions_recorded_total {}",
            shadow.evictions_recorded_total
        );
    }
}

fn esc(s: &str) -> String {
    if !s.contains(['\\', '"', '\n']) {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::parse_allowed_worker_urls;
    use crate::engine::{
        monotonic_now, DEFAULT_MEM_HIGH_OK_GIB, DEFAULT_MEM_LOW_HARD_GIB,
        DEFAULT_PREFIX_MAX_ENTRIES, DEFAULT_SESSION_MAX_ENTRIES, DEFAULT_TTL_S,
    };

    #[test]
    fn prometheus_renders_all_metrics_and_phase2_128_256_384_mib_buckets() {
        let allowed = parse_allowed_worker_urls("http://198.51.100.11:8000").unwrap();
        let mut engine = RouterEngine::new(
            allowed,
            DEFAULT_PREFIX_MAX_ENTRIES,
            DEFAULT_SESSION_MAX_ENTRIES,
            DEFAULT_TTL_S,
            DEFAULT_MEM_LOW_HARD_GIB,
            DEFAULT_MEM_HIGH_OK_GIB,
            20.0,
            None,
            false,
            false,
        )
        .unwrap();
        let w = engine
            .add_worker("ring-a", "http://198.51.100.11:8000", vec![], None, 20.0)
            .unwrap();
        w.local_inflight = 2;
        w.min_mem_avail_gib = Some(5.25);

        let reg = MetricsRegistry::new();
        use CostShadowDisagreeReason::{ColdScoring, ColdTiebreak, Other, WaitVsRecompute, WarningZone};
        for (reason, count) in [
            (WaitVsRecompute, 1),
            (WarningZone, 2),
            (ColdTiebreak, 3),
            (ColdScoring, 5),
            (Other, 4),
        ] {
            for _ in 0..count {
                reg.observe_cost_route("shadow", "cold", Some(reason));
            }
        }
        reg.observe_cost_route("shadow", "cold", None);
        reg.inc_req("ring-a", "/v1/chat/completions", "prefix_hit", 200);
        reg.inc_failover("ring-a", "ring-b", "connect_timeout");
        reg.observe_tpot("ring-a", "/v1/chat/completions", 0.0105);
        reg.observe_ttft("ring-a", "/v1/chat/completions", 0.32);
        reg.observe_body("/v1/chat/completions", 300 * 1024 * 1024); // 300 MiB -> hits 384 MiB bucket & +Inf
        reg.inc_session_switch("same");
        reg.inc_anchor_skip(AnchorSkipReason::None); // no-op
        reg.inc_anchor_skip(AnchorSkipReason::PreambleDepth);
        reg.inc_anchor_skip(AnchorSkipReason::PreambleDepth);
        reg.inc_anchor_skip(AnchorSkipReason::PreambleKeyLen);
        reg.inc_anchor_skip(AnchorSkipReason::PreambleTruncated);
        reg.inc_anchor_skip(AnchorSkipReason::NoMessages);
        reg.inc_anchor_skip(AnchorSkipReason::Other);
        reg.observe_fold(3, 102400, 0);

        let text = reg.render_prometheus(
            &engine,
            RuntimeGauges {
                active_requests: 5,
                draining: true,
                inflight_body_bytes: 1024,
                parse_tasks_inflight: 1,
                upstream_keepalive: (0, 0),
                host_credit_floor_bytes: Some(4096 << 20),
            },
        );

        assert!(text.contains("deepseek_router_cost_shadow_disagree_total 15\n"));
        for (label, n) in [
            ("wait_vs_recompute", 1),
            ("warning_zone", 2),
            ("cold_tiebreak", 3),
            ("cold_scoring", 5),
            ("other", 4),
        ] {
            assert!(text.contains(&format!("deepseek_router_cost_shadow_disagree_by_reason_total{{reason=\"{label}\"}} {n}\n")));
        }
        assert!(text.contains("deepseek_router_active_requests 5\n"));
        assert!(text.contains("deepseek_router_mem_low_hard_gib 4\n"));
        assert!(text.contains("deepseek_router_mem_high_ok_gib 5\n"));
        assert!(text.contains("deepseek_router_host_credit_floor_gib 4\n"));
        assert!(text.contains("deepseek_router_draining 1\n"));
        assert!(text.contains("deepseek_router_inflight_body_bytes 1024\n"));
        assert!(text.contains("deepseek_router_parse_tasks_inflight 1\n"));
        assert!(text.contains("deepseek_router_inflight{worker=\"ds-116\"} 2\n"));
        assert!(text.contains("deepseek_router_worker_mem_avail_gib{worker=\"ds-116\"} 5.25\n"));
        assert!(text.contains("deepseek_router_worker_in_warning_zone{worker=\"ds-116\"} 0\n"));
        assert!(text.contains("deepseek_router_requests_total{worker=\"ds-116\",endpoint=\"/v1/chat/completions\",reason=\"prefix_hit\",status=\"200\"} 1\n"));
        assert!(text.contains("deepseek_router_failover_total{from_worker=\"ds-116\",to_worker=\"ds-110\",cause=\"connect_timeout\"} 1\n"));
        assert!(text.contains("deepseek_router_ttft_seconds_bucket{worker=\"ds-116\",endpoint=\"/v1/chat/completions\",le=\"0.5\"} 1\n"));
        assert!(text.contains("deepseek_router_ttft_seconds_bucket{worker=\"ds-116\",endpoint=\"/v1/chat/completions\",le=\"+Inf\"} 1\n"));
        for le in ["20.0", "30.0", "45.0", "60.0"] {
            assert!(text.contains(&format!("deepseek_router_ttft_seconds_bucket{{worker=\"ds-116\",endpoint=\"/v1/chat/completions\",le=\"{le}\"}} 1")));
        }
        for (le, count) in [("0.005", 0), ("0.01", 0), ("0.012", 1), ("0.05", 1), ("+Inf", 1)] {
            assert!(text.contains(&format!("deepseek_router_tpot_seconds_bucket{{worker=\"ds-116\",endpoint=\"/v1/chat/completions\",le=\"{le}\"}} {count}\n")));
        }
        assert!(text.contains("# HELP deepseek_router_anchor_skip_total "));
        assert!(text.contains("# TYPE deepseek_router_anchor_skip_total counter\n"));
        assert!(text.contains("deepseek_router_anchor_skip_total{reason=\"preamble_depth\"} 2\n"));
        assert!(text.contains("deepseek_router_anchor_skip_total{reason=\"preamble_key_len\"} 1\n"));
        assert!(text.contains("deepseek_router_anchor_skip_total{reason=\"preamble_truncated\"} 1\n"));
        assert!(text.contains("deepseek_router_anchor_skip_total{reason=\"no_messages\"} 1\n"));
        assert!(text.contains("deepseek_router_anchor_skip_total{reason=\"other\"} 1\n"));

        // Verify all 12 Phase 2 BODY_BUCKETS + +Inf exist and 300 MiB falls into 402653184 (384 MiB) and +Inf, NOT 268435456 (256 MiB)
        assert!(text.contains("deepseek_router_body_bytes_bucket{endpoint=\"/v1/chat/completions\",le=\"402653184\"} 1\n"));
        assert!(text.contains("deepseek_router_body_bytes_bucket{endpoint=\"/v1/chat/completions\",le=\"+Inf\"} 1\n"));
        assert!(!text.contains("le=\"268435456\""));
        assert!(!text.contains("le=\"134217728\""));

        // Observe a small 512B body to verify all 12 finite buckets are emitted
        reg.observe_body("/v1/messages", 512);
        reg.observe_prefix_continuity(crate::engine::PrefixContinuity::CrossRingDualWarm);
        reg.observe_cache_depth(crate::sse::CacheDepth::Shallow);
        engine.workers.get_mut("ring-a").unwrap().set_load_stale(true);
        let text2 = reg.render_prometheus(&engine, RuntimeGauges::default());
        assert!(!text2.contains("deepseek_router_worker_mem_avail_gib{worker="));
        for b in BODY_BUCKETS {
            assert!(
                text2.contains(&format!(
                    "deepseek_router_body_bytes_bucket{{endpoint=\"/v1/messages\",le=\"{b}\"}} 1\n"
                )),
                "missing body bucket {b}"
            );
        }
        assert!(text2.contains("deepseek_router_body_bytes_bucket{endpoint=\"/v1/messages\",le=\"+Inf\"} 1\n"));
        assert!(text2.contains("deepseek_router_prefix_continuity_total{outcome=\"cross_ring_dual_warm\"} 1\n"));
        assert!(text2.contains("deepseek_router_cache_hit_depth_total{depth=\"shallow\"} 1\n"));
        assert!(text2.contains("deepseek_router_folded_strings_total 3\n"));
        assert!(text2.contains("deepseek_router_folded_bytes_total 102400\n"));
        assert!(text2.contains("deepseek_router_fetch_slices_total 0\n"));
        assert!(text2.contains("deepseek_router_session_ring_switch_total{outcome=\"same\"} 1\n"));
        assert!(text2.contains("deepseek_router_session_ring_switch_total{outcome=\"switched\"} 0\n"));
        assert!(text2.contains("deepseek_router_session_ring_switch_total{outcome=\"unknown\"} 0\n"));
    }

    #[test]
    fn prometheus_warning_zone_tracks_configured_high_ok_and_freshness() {
        let allowed = parse_allowed_worker_urls("http://198.51.100.11:8000").unwrap();
        let mut engine = RouterEngine::new(
            allowed,
            DEFAULT_PREFIX_MAX_ENTRIES,
            DEFAULT_SESSION_MAX_ENTRIES,
            DEFAULT_TTL_S,
            4.0,
            5.0,
            20.0,
            None,
            false,
            false,
        )
        .unwrap();
        let w = engine
            .add_worker("ring-a", "http://198.51.100.11:8000", vec![], None, 20.0)
            .unwrap();
        let now_mono = crate::engine::monotonic_now();
        let now_wall = crate::engine::parse_iso8601_unix_s("2026-12-04T02:00:00Z");
        let make_payload = |avail_gib: f64| {
            let credit_gib = (avail_gib - 4.0).max(0.0);
            let hosts: Vec<_> = (114..=117)
                .map(|h| {
                    serde_json::json!({
                        "host": format!("{h}"),
                        "fresh": true,
                        "at": "2026-12-04T02:00:00Z",
                        "mem_avail_gib": avail_gib,
                        "mem_credit_gib": credit_gib,
                    })
                })
                .collect();
            serde_json::json!({
                "schema_version": 2,
                "engine_load_supported": true,
                "engine_gen": "deadbeefcafebabe",
                "max_slots": 4,
                "active_slots": 0,
                "queued_reqs": 0,
                "maint": false,
                "min_mem_credit_gib": credit_gib,
                "hosts": hosts,
            })
        };
        let (ok, fresh) = w.apply_load_payload(&make_payload(4.5), now_wall, 20.0, Some(now_mono));
        assert!(ok && fresh, "4.5 GiB v2 load payload should be accepted");
        let reg = MetricsRegistry::new();
        let gauges = RuntimeGauges {
            host_credit_floor_bytes: Some(4096 << 20),
            ..RuntimeGauges::default()
        };
        let text_warn = reg.render_prometheus(&engine, gauges);
        assert!(text_warn.contains("deepseek_router_mem_low_hard_gib 4\n"));
        assert!(text_warn.contains("deepseek_router_mem_high_ok_gib 5\n"));
        assert!(text_warn.contains("deepseek_router_host_credit_floor_gib 4\n"));
        assert!(text_warn.contains("deepseek_router_worker_in_warning_zone{worker=\"ds-116\"} 1\n"));

        let w = engine.workers.get_mut("ring-a").unwrap();
        let (ok2, fresh2) = w.apply_load_payload(&make_payload(5.1), now_wall, 20.0, Some(now_mono));
        assert!(ok2 && fresh2, "5.1 GiB v2 load payload should be accepted");
        let text_ok = reg.render_prometheus(&engine, gauges);
        assert!(text_ok.contains("deepseek_router_worker_in_warning_zone{worker=\"ds-116\"} 0\n"));

        let w = engine.workers.get_mut("ring-a").unwrap();
        let (ok3, fresh3) = w.apply_load_payload(&make_payload(4.5), now_wall, 20.0, Some(now_mono));
        assert!(ok3 && fresh3);
        w.set_load_stale(true);
        let text_stale = reg.render_prometheus(&engine, gauges);
        assert!(text_stale.contains("deepseek_router_worker_in_warning_zone{worker=\"ds-116\"} 0\n"));
    }

    #[test]
    fn vision_fallback_metrics_render_all_reasons_unconditionally() {
        let allowed = parse_allowed_worker_urls("http://198.51.100.11:8000").unwrap();
        let engine = RouterEngine::new(
            allowed,
            DEFAULT_PREFIX_MAX_ENTRIES,
            DEFAULT_SESSION_MAX_ENTRIES,
            DEFAULT_TTL_S,
            DEFAULT_MEM_LOW_HARD_GIB,
            DEFAULT_MEM_HIGH_OK_GIB,
            20.0,
            None,
            false,
            false,
        )
        .unwrap();
        let reg = MetricsRegistry::new();
        reg.inc_vision_fallback(VisionFallbackReason::BodyBudgetSaturated);
        reg.inc_vision_fallback(VisionFallbackReason::BodyBudgetSaturated);
        reg.inc_vision_fallback(VisionFallbackReason::DivertNoIdleConn);
        reg.inc_vision_fallback(VisionFallbackReason::PreWriteRevoked);
        assert_eq!(reg.vision_fallback_count(VisionFallbackReason::BodyBudgetSaturated), 2);
        let text = reg.render_prometheus(&engine, RuntimeGauges::default());
        assert!(text.contains("# TYPE deepseek_router_vision_fallback_total counter\n"));
        assert!(text.contains("deepseek_router_vision_fallback_total{reason=\"body_budget_saturated\"} 2\n"));
        assert!(text.contains("deepseek_router_vision_fallback_total{reason=\"divert_no_idle_conn\"} 1\n"));
        assert!(text.contains("deepseek_router_vision_fallback_total{reason=\"pre_write_revoked\"} 1\n"));
        for reason in VisionFallbackReason::ALL {
            assert!(
                text.contains(&format!("deepseek_router_vision_fallback_total{{reason=\"{}\"}} ", reason.as_str())),
                "missing rendered reason {}",
                reason.as_str()
            );
        }
    }

    #[test]
    fn warm_nest_probe_metrics_and_canonical_reasons() {
        for r in WARM_NEST_PROBE_REJECT_REASONS {
            assert_eq!(canonical_warm_nest_reject_reason(r), r);
        }
        assert_eq!(canonical_warm_nest_reject_reason(" ON_DISK "), "on_disk");
        assert_eq!(canonical_warm_nest_reject_reason("unknown_reason_xyz"), "other");

        let allowed = parse_allowed_worker_urls("http://198.51.100.11:8000").unwrap();
        let engine = RouterEngine::new(
            allowed,
            DEFAULT_PREFIX_MAX_ENTRIES,
            DEFAULT_SESSION_MAX_ENTRIES,
            DEFAULT_TTL_S,
            DEFAULT_MEM_LOW_HARD_GIB,
            DEFAULT_MEM_HIGH_OK_GIB,
            20.0,
            None,
            false,
            false,
        )
        .unwrap();
        let reg = MetricsRegistry::new();
        reg.inc_warm_nest_probe_sent("ring-a");
        reg.inc_warm_nest_probe_sent("ring-a");
        reg.inc_warm_nest_probe_rejected("ring-a", "on_disk", 0.75);
        reg.inc_warm_nest_probe_rejected("ring-a", "bogus", 3.2);
        reg.inc_warm_nest_probe_failover("ring-a", "ring-b", "on_disk");
        reg.inc_warm_nest_skip("cached_images_only");
        reg.inc_warm_nest_skip("new_images");
        reg.inc_warm_nest_skip("mutable_url");
        reg.inc_warm_nest_skip("lossy_walk");
        reg.inc_warm_nest_cap_mask(7);
        reg.inc_warm_nest_probe_outcome("fallback_completed");
        let text = reg.render_prometheus(&engine, RuntimeGauges::default());
        assert!(text.contains("deepseek_router_warm_nest_image_cap_mask_total{mask=\"7\"} 1\n"));
        assert!(text.contains("deepseek_router_warm_nest_skip_coarse_total{reason=\"new_images\"} 3\n"));
        for (outcome, count) in [("sent", 2), ("rejected", 2), ("fallback_attempted", 1), ("fallback_completed", 1), ("unknown_terminal", 0), ("accepted", 0)] {
            assert!(text.contains(&format!("deepseek_router_warm_nest_probe_total{{outcome=\"{outcome}\"}} {count}\n")));
        }
        assert!(text.contains("deepseek_router_warm_nest_probe_sent_total{worker=\"ds-116\"} 2\n"));
        assert!(text.contains("deepseek_router_warm_nest_probe_rejected_total{worker=\"ds-116\",reason=\"on_disk\"} 1\n"));
        assert!(text.contains("deepseek_router_warm_nest_probe_rejected_total{worker=\"ds-116\",reason=\"other\"} 1\n"));
        assert!(text.contains("deepseek_router_warm_nest_probe_failover_total{from_worker=\"ds-116\",to_worker=\"ds-110\",reason=\"on_disk\"} 1\n"));
        assert!(text.contains("deepseek_router_warm_nest_probe_reject_ms_bucket{worker=\"ds-116\",le=\"0.5\"} 0\n"));
        assert!(text.contains("deepseek_router_warm_nest_probe_reject_ms_bucket{worker=\"ds-116\",le=\"1.0\"} 1\n"));
        assert!(text.contains("deepseek_router_warm_nest_probe_reject_ms_bucket{worker=\"ds-116\",le=\"5.0\"} 2\n"));
        assert!(text.contains("deepseek_router_warm_nest_probe_reject_ms_count{worker=\"ds-116\"} 2\n"));
        assert!(text.contains("deepseek_router_warm_nest_skip_total{reason=\"cached_images_only\"} 1\n"));
        assert!(text.contains("deepseek_router_warm_nest_skip_total{reason=\"new_images\"} 3\n"));

        reg.inc_image_spool_affinity_predicted_hit_delta("ring-a", 64);
        reg.inc_image_spool_affinity_predicted_hit_delta("ring-a", 16);
        reg.inc_image_spool_affinity_predicted_hit_delta("ring-b", 0);
        let text2 = reg.render_prometheus(&engine, RuntimeGauges::default());
        assert!(text2.contains("# TYPE deepseek_router_image_spool_affinity_predicted_hit_delta_total counter\n"));
        assert!(text2.contains("deepseek_router_image_spool_affinity_predicted_hit_delta_total{worker=\"ds-116\"} 80\n"));
        assert!(!text2.contains("deepseek_router_image_spool_affinity_predicted_hit_delta_total{worker=\"ds-110\"}"));
    }

    #[test]
    fn track_b_worker_label_sanitizer_whitelist_and_other_gauge_aggregation() {
        let mut sanitizer = WorkerLabelSanitizer::default();
        assert_eq!(sanitizer.register("_other"), "_other");
        assert_eq!(sanitizer.register("bad/worker?id"), "_other");
        assert_eq!(sanitizer.register(""), "_other");
        assert_eq!(sanitizer.register(&"a".repeat(65)), "_other");
        // Counter/lookup path MUST NOT allocate whitelist slots for unregistered IDs:
        assert_eq!(sanitizer.sanitize("unregistered-probe"), "_other");
        for i in 0..MAX_WORKER_LABEL_SLOTS {
            let id = format!("w-{i:02}");
            assert_eq!(sanitizer.register(&id), id);
            assert_eq!(sanitizer.sanitize(&id), id);
        }
        // Existing slot stays addressable; 65th distinct valid ID and `_other` both fold without eviction.
        assert_eq!(sanitizer.register("w-00"), "w-00");
        assert_eq!(sanitizer.register("w-overflow-64"), "_other");
        assert_eq!(sanitizer.sanitize("w-overflow-65"), "_other");
        assert_eq!(sanitizer.sanitize("_other"), "_other");

        // Dynamic gauge projection: no `_other` when no registered worker folds;
        // multiple folded workers aggregate into a SINGLE `_other` series per gauge metric!
        let mut allowed = Vec::new();
        for i in 0..68 {
            allowed.push(format!("http://198.51.100.{}:{}", 10 + (i / 100), 8000 + i));
        }
        let allowed_urls = parse_allowed_worker_urls(&allowed.join(",")).unwrap();
        let mut eng = RouterEngine::new(
            allowed_urls,
            DEFAULT_PREFIX_MAX_ENTRIES,
            DEFAULT_SESSION_MAX_ENTRIES,
            DEFAULT_TTL_S,
            DEFAULT_MEM_LOW_HARD_GIB,
            DEFAULT_MEM_HIGH_OK_GIB,
            20.0,
            None,
            false,
            false,
        )
        .unwrap();
        let reg = MetricsRegistry::with_label_sanitizer(eng.label_sanitizer());
        // Counter calls with unregistered IDs BEFORE registration MUST NOT consume any whitelist slot:
        for i in 0..10 {
            reg.inc_causal_fresh_probe_sent(&format!("unreg-ghost-{i}"));
        }
        eng.add_worker("w-valid", &allowed[0], vec![], None, 60.0).unwrap();
        let t_clean = reg.render_prometheus(&eng, RuntimeGauges::default());
        assert!(t_clean.contains("deepseek_router_causal_pending_aborts{worker=\"w-valid\"} 0\n"));
        assert!(!t_clean.contains("deepseek_router_causal_pending_aborts{worker=\"_other\"}"));
        assert!(t_clean.contains("deepseek_router_causal_fresh_probe_sent_total{worker=\"_other\"} 10\n"));

        // Fill the remaining 63 slots via REAL worker registrations (`add_worker`):
        for i in 0..(MAX_WORKER_LABEL_SLOTS - 1) {
            eng.add_worker(&format!("slot-{i}"), &allowed[1 + i], vec![], None, 60.0).unwrap();
        }
        eng.add_worker("bad/wid", &allowed[64], vec![], None, 60.0).unwrap();
        eng.add_worker("overflow-w2", &allowed[65], vec![], None, 60.0).unwrap();

        let now = monotonic_now();
        eng.inject_causal_test_state("bad/wid", "r1", &[1, 2], now - 40.0, true, false);
        eng.inject_causal_test_state("overflow-w2", "r1", &[3], now - 5.0, false, true);
        let text = reg.render_prometheus(&eng, RuntimeGauges::default());
        let track_b_lines: String = text
            .lines()
            .filter(|l| {
                l.starts_with("deepseek_router_causal_")
                    || l.starts_with("deepseek_router_prefix_shadow_")
                    || l.starts_with("deepseek_router_vision_body_budget_")
                    || l.starts_with("deepseek_router_warm_nest_probe_path_")
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!track_b_lines.contains("bad/wid"), "{track_b_lines}");
        assert!(!track_b_lines.contains("overflow-w2"), "{track_b_lines}");
        assert_eq!(text.matches("deepseek_router_causal_pending_aborts{worker=\"_other\"}").count(), 1);
        assert!(text.contains("deepseek_router_causal_pending_aborts{worker=\"_other\"} 3\n"), "{text}");
        assert!(text.contains("deepseek_router_causal_overflow{worker=\"_other\"} 1\n"), "{text}");
        assert!(text.contains("deepseek_router_causal_permanently_fenced{worker=\"_other\"} 1\n"), "{text}");
        // Max oldest age among both folded workers (~40s).
        let oldest_line = text
            .lines()
            .find(|l| l.starts_with("deepseek_router_causal_oldest_pending_seconds{worker=\"_other\"} "))
            .unwrap();
        let oldest_val: f64 = oldest_line.split_whitespace().nth(1).unwrap().parse().unwrap();
        assert!((35.0..=50.0).contains(&oldest_val), "oldest_val={oldest_val}");
        // Worker deletion cleanly drops its gauges (`_other` disappears once folded workers removed).
        eng.workers.shift_remove("bad/wid");
        eng.workers.shift_remove("overflow-w2");
        let t_after_del = reg.render_prometheus(&eng, RuntimeGauges::default());
        assert!(!t_after_del.contains("deepseek_router_causal_pending_aborts{worker=\"_other\"}"));
    }
}
