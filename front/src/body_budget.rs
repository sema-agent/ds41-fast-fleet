//! Limits on what HTTP bodies may take of the host's memory: `--max-body-mib` for one request (413) and
//! `--max-inflight-body-mib` for all of them together (429 and Retry-After), the latter also entered in the ledger that
//! the processes of a host share (`host_credit.rs`).
//!
//! The production frontend charged every string and node of the parsed JSON on its own. Here a request is charged its
//! body as it is announced, and once more its body for the parsed copy; the charge falls when the buffers do. What a body
//! can grow to when parsed is bounded by `MAX_JSON_NODES`, and what a prompt costs the tokenizer by `MAX_PROMPT_BYTES`.

use crate::{encoding1214, host_credit};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

const MIB: usize = 1024 * 1024;
pub const CHUNKED_LEASE_BATCH_BYTES: usize = 256 * 1024;
pub const DEFAULT_MAX_BODY_MIB: usize = 384;
pub const DEFAULT_MAX_INFLIGHT_BODY_MIB: usize = 1536;
/// Values, keys and containers of one JSON text.
pub const MAX_JSON_NODES: usize = 2_000_000;
/// Text of one prompt, without the markup of the template. The tokenizer needs a multiple of it.
pub const MAX_PROMPT_BYTES: usize = 32 * MIB;

pub static REJECTED_413: AtomicU64 = AtomicU64::new(0);
pub static REJECTED_429: AtomicU64 = AtomicU64::new(0);

/// `--max-body-mib` and `--max-inflight-body-mib`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub body_mib: usize,
    pub inflight_mib: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self { body_mib: DEFAULT_MAX_BODY_MIB, inflight_mib: DEFAULT_MAX_INFLIGHT_BODY_MIB }
    }
}

impl Limits {
    pub fn body_bytes(&self) -> usize {
        self.body_mib.saturating_mul(MIB)
    }

    pub fn set(&mut self, flag: &str, value: &str) -> Result<(), String> {
        let (slot, max) = match flag {
            "--max-body-mib" => (&mut self.body_mib, 4096),
            _ => (&mut self.inflight_mib, 16_384),
        };
        *slot = value
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=max).contains(n))
            .ok_or_else(|| format!("invalid {flag} '{value}': expected 1..={max}"))?;
        Ok(())
    }
}

pub struct Budget {
    cap: usize,
    live: AtomicUsize,
    ledger: Option<Arc<host_credit::HttpBodyLedger>>,
    #[cfg(test)]
    reserve_calls: AtomicUsize,
}

impl Budget {
    pub fn new(cap: usize, ledger: Option<Arc<host_credit::HttpBodyLedger>>) -> Arc<Self> {
        Arc::new(Self {
            cap,
            live: AtomicUsize::new(0),
            ledger,
            #[cfg(test)]
            reserve_calls: AtomicUsize::new(0),
        })
    }

    #[cfg(test)]
    pub fn live(&self) -> usize {
        self.live.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub fn reserve_calls(&self) -> usize {
        self.reserve_calls.load(Ordering::Acquire)
    }

    fn try_reserve(&self, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        #[cfg(test)]
        self.reserve_calls.fetch_add(1, Ordering::Relaxed);
        let fits = |live: usize| live.checked_add(bytes).filter(|&n| n <= self.cap);
        if self.live.try_update(Ordering::AcqRel, Ordering::Acquire, fits).is_err() {
            return false;
        }
        if self.ledger.as_ref().is_some_and(|l| l.try_reserve_committed(bytes as u64).is_err()) {
            self.live.fetch_sub(bytes, Ordering::AcqRel);
            return false;
        }
        true
    }

    fn release(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.live.fetch_sub(bytes, Ordering::AcqRel);
        if let Some(ledger) = &self.ledger {
            let _ = ledger.release_bytes(bytes as u64, 0);
        }
    }
}

static GLOBAL: OnceLock<Arc<Budget>> = OnceLock::new();

fn install_with<F>(
    limits: &Limits,
    slot: &OnceLock<Arc<Budget>>,
    ledger_configured: bool,
    init_ledger: F,
) -> Result<Arc<Budget>, String>
where
    F: FnOnce() -> std::io::Result<Arc<host_credit::HttpBodyLedger>>,
{
    let ledger = if ledger_configured {
        match init_ledger() {
            Ok(ledger) => Some(ledger),
            Err(e) => return Err(format!("cannot map the host's memory ledger: {e}")),
        }
    } else {
        None
    };
    Ok(Arc::clone(slot.get_or_init(|| Budget::new(limits.inflight_mib.saturating_mul(MIB), ledger))))
}

/// Called once at startup. The ledger is mapped here and not at the first request, so that a host on which it cannot be
/// mapped is found out while nothing is served yet.
#[allow(dead_code)]
pub fn install(limits: &Limits) -> Result<Arc<Budget>, String> {
    install_with_configured(limits, host_credit::resolve_shm_path_from_env().is_some())
}

pub fn install_with_configured(limits: &Limits, ledger_configured: bool) -> Result<Arc<Budget>, String> {
    install_with(limits, &GLOBAL, ledger_configured, host_credit::eager_init)
}

/// What one request holds of the budget. It gives it back when it is dropped.
pub struct Lease {
    budget: Arc<Budget>,
    held: usize,
    body_bytes: Option<usize>,
}

impl Lease {
    pub fn new(budget: &Arc<Budget>) -> Self {
        Self { budget: Arc::clone(budget), held: 0, body_bytes: None }
    }

    #[inline]
    pub fn set_body_bytes(&mut self, bytes: usize) {
        self.body_bytes = Some(bytes);
    }

    #[cfg(test)]
    #[inline]
    pub fn held(&self) -> usize {
        self.held
    }

    #[inline]
    pub fn reserved(&self) -> usize {
        self.held
    }

    /// False: it does not fit now.
    pub fn grow(&mut self, bytes: usize) -> bool {
        let ok = self.budget.try_reserve(bytes);
        if ok {
            self.held += bytes;
        }
        ok
    }

    /// Reserve at least `needed_total` bytes on this lease in `max(deficit, batch_bytes)` steps
    /// (falling back to exact `deficit` near cap so small requests fit without false 429).
    pub fn reserve_up_to(&mut self, needed_total: usize, batch_bytes: usize) -> bool {
        let deficit = needed_total.saturating_sub(self.held);
        if deficit == 0 {
            return true;
        }
        let step = deficit.max(batch_bytes);
        if self.grow(step) {
            return true;
        }
        step > deficit && self.grow(deficit)
    }

    pub fn shrink_to(&mut self, bytes: usize) {
        let freed = self.held.saturating_sub(bytes);
        self.held -= freed;
        self.budget.release(freed);
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.shrink_to(0);
    }
}

thread_local! {
    /// The lease of the request that this thread serves.
    static CURRENT: RefCell<Option<Lease>> = const { RefCell::new(None) };
}

/// The request of this thread holds `lease` until the guard is dropped, or until `release`.
pub struct Current(());

pub fn hold(lease: Lease) -> Current {
    CURRENT.with(|c| *c.borrow_mut() = Some(lease));
    Current(())
}

impl Drop for Current {
    fn drop(&mut self) {
        CURRENT.with(|c| *c.borrow_mut() = None);
    }
}

/// The parsed copy of a body is about to be made. The error is the whole response.
pub fn charge_parsed_copy(anthropic: bool) -> Result<(), String> {
    let fits = CURRENT.with(|c| match c.borrow_mut().as_mut() {
        Some(lease) => {
            let need = lease.body_bytes.unwrap_or(lease.held);
            lease.grow(need)
        }
        None => true,
    });
    if fits {
        return Ok(());
    }
    REJECTED_429.fetch_add(1, Ordering::Relaxed);
    let msg = "inflight HTTP body memory budget exceeded";
    Err(too_many(&if anthropic {
        format!(r#"{{"type":"error","error":{{"type":"overloaded_error","message":"{msg}"}}}}"#)
    } else {
        format!(r#"{{"error":{{"message":"{msg}","type":"server_error","code":"inflight_body_budget_exceeded"}}}}"#)
    }))
}

/// The body and its parsed copy are gone, and the request may still run for minutes.
pub fn release() {
    CURRENT.with(|c| {
        if let Some(lease) = c.borrow_mut().as_mut() {
            lease.shrink_to(0);
        }
    });
}

pub fn too_many(body: &str) -> String {
    format!(
        "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nRetry-After: 1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn payload_too_large(msg: &str, anthropic: bool) -> String {
    REJECTED_413.fetch_add(1, Ordering::Relaxed);
    let body = if anthropic {
        format!(r#"{{"type":"error","error":{{"type":"invalid_request_error","message":"{msg}"}}}}"#)
    } else {
        format!(r#"{{"error":{{"message":"{msg}","type":"invalid_request_error","code":"payload_too_large"}}}}"#)
    };
    crate::http_json_error("413 Payload Too Large", &body)
}

/// The response if `bytes` of text are more than the tokenizer is given.
pub fn text_too_long(bytes: usize, anthropic: bool) -> Option<String> {
    (bytes > MAX_PROMPT_BYTES).then(|| {
        payload_too_large(
            &format!("Prompt literal text ({bytes} bytes) exceeds pre-tokenizer limit ({MAX_PROMPT_BYTES} bytes)."),
            anthropic,
        )
    })
}

pub fn prompt_too_long(encoded: &encoding1214::EncodedPrompt, anthropic: bool) -> Option<String> {
    let markup: usize = encoded.special_spans.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
    text_too_long(encoded.text.len().saturating_sub(markup), anthropic)
}

pub const TOO_MANY_NODES: &str = "JSON node count exceeds limit";

/// The response to a body that is not read: too much of it, or no JSON.
pub fn bad_json(err: &str, anthropic: bool) -> String {
    if err.starts_with(TOO_MANY_NODES) {
        return payload_too_large(err, anthropic);
    }
    if anthropic {
        return crate::anthropic_invalid_error(&format!("invalid JSON: {err}"));
    }
    crate::http_json_error("400 Bad Request", &format!("{{\"error\":\"invalid JSON: {}\"}}", crate::json_escape(err)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_holds_its_body_twice_and_gives_it_back() {
        let budget = Budget::new(100, None);
        let mut a = Lease::new(&budget);
        assert!(a.grow(40));
        assert_eq!(budget.live(), 40);
        let current = hold(a);
        assert!(charge_parsed_copy(false).is_ok());
        assert_eq!(budget.live(), 80);

        // Another one does not fit now, and it leaves nothing behind.
        let mut b = Lease::new(&budget);
        assert!(!b.grow(30));
        drop(b);
        assert_eq!(budget.live(), 80);

        release();
        assert_eq!(budget.live(), 0);
        let mut c = Lease::new(&budget);
        assert!(c.grow(100));
        drop(c);
        drop(current);
        assert_eq!(budget.live(), 0);
    }

    #[test]
    fn a_copy_that_does_not_fit_is_a_429_with_retry_after() {
        let budget = Budget::new(100, None);
        let mut lease = Lease::new(&budget);
        assert!(lease.grow(60));
        let current = hold(lease);
        for (anthropic, code) in [(false, "inflight_body_budget_exceeded"), (true, "overloaded_error")] {
            let reply = charge_parsed_copy(anthropic).unwrap_err();
            assert!(reply.starts_with("HTTP/1.1 429 ") && reply.contains("\r\nRetry-After: 1\r\n"), "{reply}");
            assert!(reply.contains(code), "{reply}");
        }
        assert_eq!(budget.live(), 60);
        drop(current);
        assert_eq!(budget.live(), 0);
        // A thread without a request has nothing to charge.
        assert!(charge_parsed_copy(false).is_ok());
        release();
    }

    #[test]
    fn the_flags_and_their_ranges() {
        let mut limits = Limits::default();
        assert_eq!((limits.body_mib, limits.inflight_mib), (384, 1536));
        limits.set("--max-body-mib", "4096").unwrap();
        limits.set("--max-inflight-body-mib", "16384").unwrap();
        assert_eq!(limits.body_bytes(), 4096 * MIB);
        for (flag, value) in [
            ("--max-body-mib", "0"), ("--max-body-mib", "4097"), ("--max-body-mib", "x"),
            ("--max-inflight-body-mib", "0"), ("--max-inflight-body-mib", "16385"),
        ] {
            assert!(limits.set(flag, value).unwrap_err().contains(flag));
        }
    }

    #[test]
    fn json_with_too_many_nodes_is_a_413() {
        let ok = format!("[{}0]", "0,".repeat(MAX_JSON_NODES - 2));
        assert!(crate::parse_json(&ok).is_ok());
        let over = format!("[{}0]", "0,".repeat(MAX_JSON_NODES));
        let err = crate::parse_json(&over).unwrap_err();
        for anthropic in [false, true] {
            assert!(bad_json(&err, anthropic).starts_with("HTTP/1.1 413 "), "{err}");
            assert!(bad_json("unexpected EOF", anthropic).starts_with("HTTP/1.1 400 "));
        }
        assert!(text_too_long(MAX_PROMPT_BYTES, false).is_none());
        assert!(text_too_long(MAX_PROMPT_BYTES + 1, true).unwrap().starts_with("HTTP/1.1 413 "));
    }

    #[test]
    fn batched_lease_reserves_in_steps_and_falls_back_near_cap() {
        let budget = Budget::new(300_000, None);
        let mut lease = Lease::new(&budget);
        // 16 x 8 KiB reads within first 256 KiB batch = only 1 reserve call!
        for i in 1..=16 {
            assert!(lease.reserve_up_to(i * 8192, CHUNKED_LEASE_BATCH_BYTES));
        }
        assert_eq!(budget.reserve_calls(), 1);
        assert_eq!(lease.held(), CHUNKED_LEASE_BATCH_BYTES);
        assert_eq!(budget.live(), CHUNKED_LEASE_BATCH_BYTES);

        // Next read crosses 256 KiB; 256 KiB more would exceed 300_000 cap, so exact deficit fits!
        assert!(lease.reserve_up_to(270_000, CHUNKED_LEASE_BATCH_BYTES));
        assert_eq!(lease.held(), 270_000);
        assert_eq!(budget.live(), 270_000);

        // Exceeding remaining cap fails cleanly without altering held.
        assert!(!lease.reserve_up_to(300_001, CHUNKED_LEASE_BATCH_BYTES));
        assert_eq!(lease.held(), 270_000);

        lease.shrink_to(128_000);
        assert_eq!(lease.held(), 128_000);
        assert_eq!(budget.live(), 128_000);
        drop(lease);
        assert_eq!(budget.live(), 0);
    }

    #[test]
    fn rank0_install_propagates_unsupported_when_ledger_configured() {
        let limits = Limits::default();
        let slot: OnceLock<Arc<Budget>> = OnceLock::new();
        let err = match install_with(&limits, &slot, true, || {
            Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "injected O_TMPFILE unsupported",
            ))
        }) {
            Ok(_) => panic!("configured ledger must propagate ErrorKind::Unsupported"),
            Err(e) => e,
        };
        assert!(err.contains("cannot map the host's memory ledger"), "{err}");
        assert!(err.contains("injected O_TMPFILE unsupported"), "{err}");
        assert!(slot.get().is_none(), "failed install must not initialize budget slot");

        let slot_off: OnceLock<Arc<Budget>> = OnceLock::new();
        let budget = install_with(&limits, &slot_off, false, || {
            Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "must not be called when explicitly disabled",
            ))
        })
        .expect("explicitly disabled ledger should install without initializing SHM");
        assert!(budget.ledger.is_none());
    }
}
