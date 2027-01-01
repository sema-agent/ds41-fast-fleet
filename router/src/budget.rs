//! Global + per-consumer atomic byte budget with RAII `BudgetGuard` and `ChunkedBody` / `BodyLease`.
//!
//! Because `ChunkedBody` and `BudgetGuard` live together inside `BodyLease`, `inflight_body_bytes`
//! can NEVER drop to zero while raw request chunks remain resident in memory, and can NEVER leak
//! on cancellation, timeout, error, or panic.

use bytes::Bytes;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const TRIM_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;
const TRIM_INTERVAL_MS: u64 = 2_000;

#[cfg(all(target_os = "linux", target_env = "gnu"))]
unsafe extern "C" {
    fn malloc_trim(pad: usize) -> i32;
}

/// Reason a [`BudgetGuard::try_grow_checked`] reservation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetExceeded {
    Global,
    Consumer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrimAction {
    None,
    TrimNow,
    SpawnTimer { gen: u64, delay: Duration },
}

#[derive(Debug)]
struct TrimState {
    pending_freed: usize,
    last_trim_ms: Option<u64>,
    timer_gen: u64,
    timer_active: bool,
}

#[derive(Debug)]
struct TrimGate {
    state: Mutex<TrimState>,
    epoch: OnceLock<Instant>,
}

impl TrimGate {
    const fn new() -> Self {
        Self {
            state: Mutex::new(TrimState {
                pending_freed: 0,
                last_trim_ms: None,
                timer_gen: 0,
                timer_active: false,
            }),
            epoch: OnceLock::new(),
        }
    }

    fn now_ms(&self) -> u64 {
        let t0 = self.epoch.get_or_init(Instant::now);
        t0.elapsed().as_millis() as u64
    }

    fn evaluate_locked(st: &mut TrimState, now_ms: u64) -> TrimAction {
        if st.pending_freed < TRIM_THRESHOLD_BYTES {
            return TrimAction::None;
        }
        if let Some(last) = st.last_trim_ms {
            let elapsed = now_ms.saturating_sub(last);
            if elapsed < TRIM_INTERVAL_MS {
                if !st.timer_active {
                    st.timer_active = true;
                    st.timer_gen += 1;
                    return TrimAction::SpawnTimer {
                        gen: st.timer_gen,
                        delay: Duration::from_millis(TRIM_INTERVAL_MS - elapsed),
                    };
                }
                return TrimAction::None;
            }
        }
        st.pending_freed = 0;
        st.last_trim_ms = Some(now_ms);
        st.timer_active = false;
        st.timer_gen += 1;
        TrimAction::TrimNow
    }

    /// Record `released_bytes` of actually freed buffers and return the next action under one lock.
    fn on_release(&self, released_bytes: usize, now_ms: u64) -> TrimAction {
        if released_bytes == 0 {
            return TrimAction::None;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.pending_freed = st.pending_freed.saturating_add(released_bytes);
        Self::evaluate_locked(&mut st, now_ms)
    }

    /// Called by a trailing timer generation `gen` upon waking: stale generations exit if a newer
    /// timer owns the slot, otherwise re-evaluate and rearm if cooldown hasn't elapsed yet.
    fn on_timer_wake(&self, gen: u64, now_ms: u64) -> TrimAction {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if gen != st.timer_gen {
            if st.timer_active {
                return TrimAction::None;
            }
        } else {
            st.timer_active = false;
        }
        Self::evaluate_locked(&mut st, now_ms)
    }

    fn clear_timer_if_gen(&self, gen: u64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if gen == st.timer_gen {
            st.timer_active = false;
        }
    }
}

fn do_malloc_trim() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: `malloc_trim(0)` is a thread-safe glibc function that returns free arena pages to the OS.
    unsafe {
        let _ = malloc_trim(0);
    }
}

/// Notify the trim gate after actually freeing `released_bytes` of heap-backed buffers.
/// Always dispatches `malloc_trim(0)` to Tokio's blocking pool when inside a runtime so async
/// request workers are never stalled.
pub(crate) fn notify_freed_bytes(released_bytes: usize) {
    static GATE: TrimGate = TrimGate::new();
    let now_ms = GATE.now_ms();
    match GATE.on_release(released_bytes, now_ms) {
        TrimAction::None => {}
        TrimAction::TrimNow => {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn_blocking(do_malloc_trim);
            } else {
                do_malloc_trim();
            }
        }
        TrimAction::SpawnTimer { gen, delay } => {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let blocking = handle.clone();
                handle.spawn(async move {
                    let mut cur_gen = gen;
                    let mut cur_delay = delay;
                    loop {
                        tokio::time::sleep(cur_delay).await;
                        match GATE.on_timer_wake(cur_gen, GATE.now_ms()) {
                            TrimAction::None => break,
                            TrimAction::TrimNow => {
                                blocking.spawn_blocking(do_malloc_trim);
                                break;
                            }
                            TrimAction::SpawnTimer { gen: next_gen, delay: next_delay } => {
                                cur_gen = next_gen;
                                cur_delay = next_delay;
                            }
                        }
                    }
                });
            } else {
                GATE.clear_timer_if_gen(gen);
            }
        }
    }
}

#[derive(Debug)]
struct BudgetInner {
    max_total: usize,
    max_per_consumer: usize,
    used_total: usize,
    per_consumer: HashMap<String, usize>,
}

/// Thread-safe global + per-consumer byte budget (for both inflight request bodies & buffered responses).
#[derive(Clone, Debug)]
pub struct ByteBudget {
    inner: Arc<Mutex<BudgetInner>>,
}

impl ByteBudget {
    pub fn new(max_total: usize, max_per_consumer: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(BudgetInner {
                max_total,
                max_per_consumer,
                used_total: 0,
                per_consumer: HashMap::new(),
            })),
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.inner.lock().unwrap().used_total
    }

    pub fn consumer_used_bytes(&self, consumer_id: &str) -> usize {
        self.inner
            .lock()
            .unwrap()
            .per_consumer
            .get(consumer_id)
            .copied()
            .unwrap_or(0)
    }

    /// Create an empty RAII guard bound to `consumer_id`.
    pub fn empty_guard(&self, consumer_id: impl Into<String>) -> BudgetGuard {
        BudgetGuard {
            budget: self.clone(),
            consumer_id: consumer_id.into(),
            reserved: 0,
        }
    }

    /// Try to atomically reserve `amount` bytes under global + per-consumer limits.
    pub fn try_acquire(&self, amount: usize, consumer_id: impl Into<String>) -> Option<BudgetGuard> {
        let mut g = self.empty_guard(consumer_id);
        if g.try_grow(amount) {
            Some(g)
        } else {
            None
        }
    }
}

/// RAII reservation handle. Automatically releases ALL reserved bytes on `Drop`.
#[derive(Debug)]
pub struct BudgetGuard {
    budget: ByteBudget,
    consumer_id: String,
    reserved: usize,
}

impl BudgetGuard {
    pub fn reserved_bytes(&self) -> usize {
        self.reserved
    }

    pub fn consumer_id(&self) -> &str {
        &self.consumer_id
    }

    /// Atomically add `delta` bytes to this reservation. Returns `false` (leaving reservation unchanged) if over cap.
    pub fn try_grow(&mut self, delta: usize) -> bool {
        self.try_grow_checked(delta).is_ok()
    }

    /// Atomically add `delta` bytes to this reservation, distinguishing global vs per-consumer exhaustion.
    pub fn try_grow_checked(&mut self, delta: usize) -> Result<(), BudgetExceeded> {
        if delta == 0 {
            return Ok(());
        }
        let mut inner = self.budget.inner.lock().unwrap();
        let next_total = match inner.used_total.checked_add(delta) {
            Some(v) if v <= inner.max_total => v,
            _ => return Err(BudgetExceeded::Global),
        };
        let cur_c = inner.per_consumer.get(&self.consumer_id).copied().unwrap_or(0);
        let next_c = match cur_c.checked_add(delta) {
            Some(v) if v <= inner.max_per_consumer => v,
            _ => return Err(BudgetExceeded::Consumer),
        };
        inner.used_total = next_total;
        inner.per_consumer.insert(self.consumer_id.clone(), next_c);
        self.reserved += delta;
        Ok(())
    }

    /// Explicitly shrink the reservation (e.g., if pre-reserved `Content-Length` exceeded actual bytes).
    pub fn release_excess(&mut self, keep_bytes: usize) {
        if keep_bytes >= self.reserved {
            return;
        }
        let drop_n = self.reserved - keep_bytes;
        self.release_n(drop_n);
    }

    /// Release all reserved bytes immediately (used by `BodyLease::drop` before allocator trimming).
    pub(crate) fn release_now(&mut self) {
        let n = self.reserved;
        if n > 0 {
            self.release_n(n);
        }
    }

    fn release_n(&mut self, n: usize) {
        if n == 0 {
            return;
        }
        let take = n.min(self.reserved);
        let mut inner = self.budget.inner.lock().unwrap();
        inner.used_total = inner.used_total.saturating_sub(take);
        if let Some(c) = inner.per_consumer.get_mut(&self.consumer_id) {
            *c = c.saturating_sub(take);
            if *c == 0 {
                inner.per_consumer.remove(&self.consumer_id);
            }
        }
        self.reserved -= take;
    }
}

impl Drop for BudgetGuard {
    fn drop(&mut self) {
        let n = self.reserved;
        if n > 0 {
            self.release_n(n);
        }
    }
}

/// Zero-contiguous-copy chunked body storage (~64 KiB `Bytes` slices + O(log N) prefix-sum offset index).
#[derive(Debug, Clone, Default)]
pub struct ChunkedBody {
    chunks: Vec<Bytes>,
    prefix_ends: Vec<usize>,
    total_len: usize,
}

impl ChunkedBody {
    pub fn from_chunks(chunks: Vec<Bytes>) -> Self {
        let mut filtered = Vec::with_capacity(chunks.len());
        let mut prefix_ends = Vec::with_capacity(chunks.len());
        let mut total = 0usize;
        for c in chunks {
            if !c.is_empty() {
                total += c.len();
                filtered.push(c);
                prefix_ends.push(total);
            }
        }
        Self { chunks: filtered, prefix_ends, total_len: total }
    }

    pub fn from_bytes(b: Bytes) -> Self {
        if b.is_empty() {
            Self { chunks: Vec::new(), prefix_ends: Vec::new(), total_len: 0 }
        } else {
            let n = b.len();
            Self { chunks: vec![b], prefix_ends: vec![n], total_len: n }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.total_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    #[inline]
    pub fn chunks(&self) -> &[Bytes] {
        &self.chunks
    }

    /// Iterate zero-copy slices covering `[start, end)` in O(log N + touched_chunks).
    pub fn iter_range(&self, start: usize, end: usize) -> RangeIter<'_> {
        let s = start.min(self.total_len);
        let e = end.min(self.total_len).max(s);
        if s == e {
            return RangeIter { body: self, chunk_idx: self.chunks.len(), pos: e, end: e };
        }
        let chunk_idx = self.prefix_ends.partition_point(|&pe| pe <= s);
        RangeIter { body: self, chunk_idx, pos: s, end: e }
    }

    /// Read single byte at `offset`, if in bounds.
    #[inline]
    pub fn byte_at(&self, offset: usize) -> Option<u8> {
        if offset >= self.total_len {
            return None;
        }
        let idx = self.prefix_ends.partition_point(|&pe| pe <= offset);
        let chunk_start = if idx == 0 { 0 } else { self.prefix_ends[idx - 1] };
        Some(self.chunks[idx][offset - chunk_start])
    }
}

pub struct RangeIter<'a> {
    body: &'a ChunkedBody,
    chunk_idx: usize,
    pos: usize,
    end: usize,
}

impl<'a> Iterator for RangeIter<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.end || self.chunk_idx >= self.body.chunks.len() {
            return None;
        }
        let chunk = &self.body.chunks[self.chunk_idx];
        let chunk_end = self.body.prefix_ends[self.chunk_idx];
        let chunk_start = chunk_end - chunk.len();
        let lo = self.pos - chunk_start;
        let hi = (self.end.min(chunk_end)) - chunk_start;
        self.pos = chunk_start + hi;
        self.chunk_idx += 1;
        Some(&chunk[lo..hi])
    }
}

/// Binds raw `ChunkedBody` chunks and their `BudgetGuard` into one atomic lifetime.
/// Cloned via `Arc<BodyLease>` across handler, parser blocking task, and `TrackedIo` upload state.
#[derive(Debug)]
pub struct BodyLease {
    pub body: ChunkedBody,
    _guard: BudgetGuard,
}

impl BodyLease {
    pub fn new(body: ChunkedBody, guard: BudgetGuard) -> Self {
        Self { body, _guard: guard }
    }

    pub fn reserved_bytes(&self) -> usize {
        self._guard.reserved_bytes()
    }
}

impl Drop for BodyLease {
    fn drop(&mut self) {
        let freed = self.body.len();
        // Free the raw Bytes slices and return the byte budget BEFORE dispatching allocator trim.
        let _ = std::mem::take(&mut self.body);
        self._guard.release_now();
        if freed > 0 {
            notify_freed_bytes(freed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_guard_enforces_global_and_consumer_and_drops_to_zero() {
        let b = ByteBudget::new(100, 60);
        let mut g1 = b.try_acquire(50, "c1").unwrap();
        assert_eq!(b.used_bytes(), 50);
        assert!(!g1.try_grow(15)); // exceeds 60 per-consumer
        assert!(g1.try_grow(10));
        assert_eq!(b.used_bytes(), 60);
        assert!(b.try_acquire(45, "c2").is_none()); // exceeds 100 global
        let g2 = b.try_acquire(40, "c2").unwrap();
        assert_eq!(b.used_bytes(), 100);
        drop(g1);
        assert_eq!(b.used_bytes(), 40);
        assert_eq!(b.consumer_used_bytes("c1"), 0);
        drop(g2);
        assert_eq!(b.used_bytes(), 0);
    }

    #[test]
    fn chunked_body_range_iter_across_boundaries() {
        let body = ChunkedBody::from_chunks(vec![
            Bytes::from_static(b"hello "),
            Bytes::from_static(b""),
            Bytes::from_static(b"world"),
            Bytes::from_static(b"!123"),
        ]);
        assert_eq!(body.len(), 15);
        let got: Vec<u8> = body.iter_range(3, 13).flat_map(|s| s.iter().copied()).collect();
        assert_eq!(got, b"lo world!1");
        assert_eq!(body.byte_at(0), Some(b'h'));
        assert_eq!(body.byte_at(6), Some(b'w'));
        assert_eq!(body.byte_at(14), Some(b'3'));
        assert_eq!(body.byte_at(15), None);
    }

    #[test]
    fn budget_guard_distinguishes_global_and_consumer_exhaustion() {
        let b = ByteBudget::new(100, 60);
        let mut g1 = b.try_acquire(50, "c1").unwrap();
        assert_eq!(g1.try_grow_checked(15), Err(BudgetExceeded::Consumer));
        assert_eq!(g1.try_grow_checked(10), Ok(()));
        let mut g2 = b.try_acquire(30, "c2").unwrap();
        assert_eq!(g2.try_grow_checked(15), Err(BudgetExceeded::Global));
        assert_eq!(g2.try_grow_checked(10), Ok(()));
    }

    #[test]
    fn trim_gate_enforces_16_mib_threshold_2s_throttle_and_stale_timer_safety() {
        let gate = TrimGate::new();
        assert_eq!(gate.on_release(0, 0), TrimAction::None);
        assert_eq!(gate.on_release(8 * 1024 * 1024, 50), TrimAction::None);
        assert_eq!(gate.on_release(8 * 1024 * 1024, 100), TrimAction::TrimNow); // 16 MiB, trim #1 at 100 ms

        // Burst release during cooldown spawns timer gen=2.
        let TrimAction::SpawnTimer { gen: g2, delay: d2 } = gate.on_release(32 * 1024 * 1024, 500) else {
            panic!("expected SpawnTimer");
        };
        assert_eq!(d2, Duration::from_millis(1_600));
        // Duplicate release during cooldown does not spawn another timer.
        assert_eq!(gate.on_release(16 * 1024 * 1024, 800), TrimAction::None);

        // Race: immediate trim #2 runs at 2100 ms BEFORE stale timer gen=2 wakes, then release #3 arrives at 2105 ms.
        assert_eq!(gate.on_release(16 * 1024 * 1024, 2_100), TrimAction::TrimNow);
        let TrimAction::SpawnTimer { gen: g4, delay: d4 } = gate.on_release(16 * 1024 * 1024, 2_105) else {
            panic!("expected new trailing timer after immediate trim");
        };
        assert_ne!(g4, g2);
        assert_eq!(d4, Duration::from_millis(1_995));

        // Stale timer gen=2 wakes at 2110 ms: must exit cleanly without disturbing gen=4!
        assert_eq!(gate.on_timer_wake(g2, 2_110), TrimAction::None);
        // If gen=4 wakes slightly early at 4050 ms, it rearms for the remaining 50 ms.
        let TrimAction::SpawnTimer { gen: g5, delay: d5 } = gate.on_timer_wake(g4, 4_050) else {
            panic!("expected rearm");
        };
        assert_eq!(d5, Duration::from_millis(50));
        // At 4100 ms, gen=5 trims the pending 16 MiB and drains to idle.
        assert_eq!(gate.on_timer_wake(g5, 4_100), TrimAction::TrimNow);
        assert_eq!(gate.on_timer_wake(g5, 6_500), TrimAction::None);
    }
}
