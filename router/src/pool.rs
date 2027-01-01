//! Physically-licensed global upstream connection pool + direct `TcpStream` / `httparse` HTTP/1.1 client.
//!
//! Invariants (`DESIGN.md §3.4`):
//! - Every physical socket owns exactly ONE global `pool_sem` permit from creation until it is closed, so
//!   `in_use + idle <= max_connections` always holds (default 256).
//! - A connection is bound to `(worker_reg_gen, normalized_url)`; the idle map is keyed by that pair, and a
//!   connection returned for a stale / replaced worker is closed instead of pooled, so a request can never be
//!   written to an old backend that happened to reuse the same worker id.
//! - `acquire` runs inside ONE absolute pool deadline: reuse same-key idle (no permit needed) -> new permit ->
//!   evict the oldest idle connection of ANOTHER key -> wait on `{pool_changed, pool_sem}` until the deadline
//!   (`PoolSaturated`, which must not penalise the worker). Connect has its own independent timeout.
//! - Exchange (`exchange_request`): the FIRST head bytes are committed atomically with the caller's admission
//!   check: `writable().await` (no lock held) -> ONE synchronous critical section (`SendGate::with_admission`,
//!   no `.await` possible) that re-validates the worker and calls the non-blocking `try_write` -> on
//!   `WouldBlock` re-wait and re-validate. Zero bytes sent means the request can still be retried elsewhere
//!   (`ExchangeError::NotSent` hands the lease back); after the first byte NOTHING is ever retried.
//! - After the first byte the upload (rest of head + body + `flush()`) and the response-head reader run
//!   CONCURRENTLY on the two socket halves: a final response that arrives before the upload ended (413 / 401 /
//!   429 ...) stops the upload, marks the connection non-reusable and is forwarded as-is; a peer that answers and
//!   immediately closes (EPIPE / RST while writing) is read for its already-buffered final head before giving up.
//! - The `Arc<BodyLease>` is owned by the upload future and released exactly when `flush()` succeeded (before the
//!   response head is complete), on any error, on an early final response, or when the future is dropped.

use crate::budget::BodyLease;
use bytes::{Bytes, BytesMut};
use socket2::{SockRef, TcpKeepalive};
use std::collections::{HashMap, VecDeque};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, TryAcquireError};

pub const DEFAULT_MAX_CONNECTIONS: usize = 256;
pub const MAX_RESPONSE_HEAD_BYTES: usize = 64 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 4096;
const MAX_TRAILER_BYTES: usize = 64 * 1024;
const READ_RESERVE: usize = 16 * 1024;
const MAX_RESPONSE_HEADERS: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PoolKey {
    pub worker_reg_gen: u64,
    pub normalized_url: String,
}

impl PoolKey {
    pub fn new(worker_reg_gen: u64, normalized_url: impl Into<String>) -> Self {
        Self { worker_reg_gen, normalized_url: normalized_url.into() }
    }
}

#[derive(Debug)]
pub enum AcquireError {
    /// All permits are held by in-use connections for the whole `pool_timeout`: `503 server_error` +
    /// `Retry-After: 2`; MUST NOT call `record_conn_failure` / penalise the worker.
    PoolSaturated,
    /// TCP connect exceeded `connect_timeout` (counts as a worker connection failure).
    ConnectTimeout,
    /// The caller's whole-request deadline ran out while waiting for a permit or while connecting: a ROUTER
    /// timeout, never a worker fault (no `record_conn_failure`, no failover).
    TotalTimeout,
    /// TCP connect error (counts as a worker connection failure).
    ConnectFailed(io::Error),
    BadUrl,
    Closed,
}

#[derive(Debug)]
pub enum SendError {
    /// A single write / flush made no progress within `upload_write_timeout`.
    WriteTimeout,
    /// The whole upload exceeded `upload_total_timeout`.
    UploadTimeout,
    /// The whole-request deadline expired.
    TotalTimeout,
    Io(io::Error),
    BadRequest(&'static str),
}

#[derive(Debug)]
pub enum ReadError {
    /// No bytes within `sock_read_timeout`.
    Timeout,
    /// The whole-request deadline expired.
    TotalTimeout,
    /// EOF before a complete response head.
    Disconnected,
    /// EOF in the middle of a framed body.
    Truncated,
    HeadTooLarge,
    BadResponse(&'static str),
    Io(io::Error),
}

#[derive(Debug)]
pub enum GetError {
    BadUrl,
    ConnectTimeout,
    ConnectFailed(io::Error),
    Send(io::Error),
    Read(ReadErrorKind),
    TooLarge,
}

#[derive(Debug)]
pub enum ReadErrorKind {
    Timeout,
    Disconnected,
    Bad,
    Io(io::Error),
}

// ---------------------------------------------------------------------------------------------
// Pool
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct PoolConfig {
    pub max_connections: usize,
    /// Idle connections older than this are discarded instead of reused.
    pub idle_ttl: Duration,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self { max_connections: DEFAULT_MAX_CONNECTIONS, idle_ttl: Duration::from_secs(15) }
    }
}

/// A permit that, when dropped, releases the global slot AND wakes pool waiters.
struct PermitHold {
    permit: Option<OwnedSemaphorePermit>,
    notify: Arc<Notify>,
}

impl Drop for PermitHold {
    fn drop(&mut self) {
        if self.permit.take().is_some() {
            self.notify.notify_waiters();
        }
    }
}

struct IdleConn {
    stream: TcpStream,
    hold: PermitHold,
    last_used: Instant,
}

struct PoolInner {
    sem: Arc<Semaphore>,
    max: usize,
    cfg: PoolConfig,
    idle: Mutex<HashMap<PoolKey, VecDeque<IdleConn>>>,
    pool_changed: Arc<Notify>,
    keepalive_configured: AtomicU64,
    keepalive_failed: AtomicU64,
    waiters_entered: AtomicU64,
    wait_total_timeouts: AtomicU64,
}

#[derive(Clone)]
pub struct UpstreamPool {
    inner: Arc<PoolInner>,
}

/// One physical upstream connection: socket + global permit + exact identity.
pub struct PooledConn {
    stream: Option<TcpStream>,
    hold: Option<PermitHold>,
    pub key: PoolKey,
    pub last_used: Instant,
    host_header: String,
    force_close: bool,
}

impl std::fmt::Debug for PooledConn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PooledConn").field("key", &self.key).finish()
    }
}

impl PooledConn {
    pub fn stream_mut(&mut self) -> &mut TcpStream {
        self.stream.as_mut().expect("stream present")
    }
    pub fn host_header(&self) -> &str {
        &self.host_header
    }
    pub fn set_force_close(&mut self) {
        self.force_close = true;
    }
    pub fn peer_addr(&self) -> io::Result<std::net::SocketAddr> {
        self.stream.as_ref().expect("stream present").peer_addr()
    }
}

impl Drop for PooledConn {
    fn drop(&mut self) {
        // close the socket first, then release the permit (PermitHold::drop notifies waiters)
        drop(self.stream.take());
        drop(self.hold.take());
    }
}

/// `http://host:port[/...]` -> (`host:port` to connect, `Host` header value).
pub fn split_url(url: &str) -> Option<(String, String)> {
    let rest = url.strip_prefix("http://")?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') || authority.bytes().any(|b| b <= b' ' || b == 0x7f) {
        return None;
    }
    let has_port = if authority.starts_with('[') {
        authority.rfind("]:").is_some()
    } else {
        authority.contains(':')
    };
    let hostport = if has_port { authority.to_string() } else { format!("{authority}:80") };
    Some((hostport, authority.to_string()))
}

/// `true` iff the idle socket is healthy: no EOF, no stray bytes, no error.
/// Strictly non-consuming socket liveness peek (`MSG_PEEK | MSG_DONTWAIT` only; NEVER calls
/// `try_read` so unsolicited bytes arriving after the peek are never consumed; Review W1-Indep M1).
fn conn_is_clean_peek_only(stream: &TcpStream) -> bool {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let mut b = [0u8; 1];
        // SAFETY: valid fd owned by `stream`, 1-byte writable buffer, non-blocking peek.
        let r = unsafe {
            libc::recv(
                stream.as_raw_fd(),
                b.as_mut_ptr() as *mut libc::c_void,
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        r == -1 && io::Error::last_os_error().kind() == io::ErrorKind::WouldBlock
    }
    #[cfg(not(unix))]
    {
        let _ = stream;
        false
    }
}

fn conn_is_clean(stream: &TcpStream) -> bool {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let mut b = [0u8; 1];
        // SAFETY: valid fd owned by `stream`, 1-byte writable buffer, non-blocking peek.
        let r = unsafe { libc::recv(stream.as_raw_fd(), b.as_mut_ptr() as *mut libc::c_void, 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
        if r != -1 {
            return false; // 0 = peer closed, >0 = unsolicited bytes
        }
        if io::Error::last_os_error().kind() != io::ErrorKind::WouldBlock {
            return false;
        }
    }
    let mut b = [0u8; 1];
    matches!(stream.try_read(&mut b), Err(e) if e.kind() == io::ErrorKind::WouldBlock)
}

impl UpstreamPool {
    pub fn new(max_connections: usize) -> Self {
        Self::with_config(PoolConfig { max_connections, ..PoolConfig::default() })
    }

    pub fn with_config(cfg: PoolConfig) -> Self {
        Self {
            inner: Arc::new(PoolInner {
                sem: Arc::new(Semaphore::new(cfg.max_connections)),
                max: cfg.max_connections,
                cfg,
                idle: Mutex::new(HashMap::new()),
                pool_changed: Arc::new(Notify::new()),
                keepalive_configured: AtomicU64::new(0),
                keepalive_failed: AtomicU64::new(0),
                waiters_entered: AtomicU64::new(0),
                wait_total_timeouts: AtomicU64::new(0),
            }),
        }
    }

    pub fn max_connections(&self) -> usize {
        self.inner.max
    }

    pub fn pool_changed(&self) -> Arc<Notify> {
        self.inner.pool_changed.clone()
    }

    /// `in_use + idle` physical sockets (== permits currently held).
    pub fn total_sockets(&self) -> usize {
        self.inner.max - self.inner.sem.available_permits()
    }

    pub fn idle_count(&self) -> usize {
        self.inner.idle.lock().unwrap().values().map(|q| q.len()).sum()
    }

    pub fn waiters_entered_count(&self) -> u64 {
        self.inner.waiters_entered.load(Ordering::Acquire)
    }

    pub fn wait_total_timeout_count(&self) -> u64 {
        self.inner.wait_total_timeouts.load(Ordering::Acquire)
    }

    pub fn idle_for(&self, key: &PoolKey) -> usize {
        self.inner.idle.lock().unwrap().get(key).map_or(0, |q| q.len())
    }

    pub fn in_use_count(&self) -> usize {
        self.total_sockets().saturating_sub(self.idle_count())
    }

    /// Counts of newly connected sockets whose TCP keepalive setup succeeded or failed.
    pub fn keepalive_counts(&self) -> (u64, u64) {
        (
            self.inner.keepalive_configured.load(Ordering::Relaxed),
            self.inner.keepalive_failed.load(Ordering::Relaxed),
        )
    }

    /// Close every idle connection whose key fails `keep` (worker removed / re-registered).
    pub fn retain_idle(&self, keep: impl Fn(&PoolKey) -> bool) -> usize {
        let mut dropped: Vec<IdleConn> = Vec::new();
        {
            let mut m = self.inner.idle.lock().unwrap();
            let doomed: Vec<PoolKey> = m.keys().filter(|k| !keep(k)).cloned().collect();
            for k in doomed {
                if let Some(q) = m.remove(&k) {
                    dropped.extend(q);
                }
            }
        }
        let n = dropped.len();
        drop(dropped);
        n
    }

    /// Drop idle connections older than the TTL.
    pub fn prune_expired(&self) -> usize {
        let ttl = self.inner.cfg.idle_ttl;
        let mut dropped: Vec<IdleConn> = Vec::new();
        {
            let mut m = self.inner.idle.lock().unwrap();
            for q in m.values_mut() {
                let mut keep = VecDeque::with_capacity(q.len());
                for c in q.drain(..) {
                    if c.last_used.elapsed() > ttl {
                        dropped.push(c);
                    } else {
                        keep.push_back(c);
                    }
                }
                *q = keep;
            }
            m.retain(|_, q| !q.is_empty());
        }
        let n = dropped.len();
        drop(dropped);
        n
    }

    fn make_conn(&self, key: &PoolKey, stream: TcpStream, hold: PermitHold, host_header: String) -> PooledConn {
        PooledConn {
            stream: Some(stream),
            hold: Some(hold),
            key: key.clone(),
            last_used: Instant::now(),
            host_header,
            force_close: false,
        }
    }

    /// Non-blocking pop of a ready, clean idle connection for `key` without acquiring a new
    /// semaphore permit or initiating TCP connect. Safe to call under outer `eng` lock (`eng -> pool`).
    pub fn try_take_idle_for_key(&self, key: &PoolKey) -> Option<PooledConn> {
        self.take_idle_for_key(key)
    }

    /// Read-only peek checking whether `key` currently has at least one non-expired, clean idle
    /// socket without popping sockets, consuming bytes, or mutating pool counters (Review W1-R4 M3 + W1-Indep M1).
    pub fn has_usable_idle_for_key(&self, key: &PoolKey) -> bool {
        let m = self.inner.idle.lock().unwrap();
        let Some(q) = m.get(key) else {
            return false;
        };
        q.iter().rev().any(|c| {
            c.last_used.elapsed() <= self.inner.cfg.idle_ttl && conn_is_clean_peek_only(&c.stream)
        })
    }

    /// Guarded idle checkout that removes a socket ONLY when it finds a clean, non-expired idle
    /// socket; on a miss (empty, expired, or dirty sockets), leaves every queued socket, permit
    /// count, and pool waiter notification completely untouched (Review W1-Indep M1).
    pub fn try_take_usable_idle_for_key_guarded(&self, key: &PoolKey) -> Option<PooledConn> {
        let taken = {
            let mut m = self.inner.idle.lock().unwrap();
            let q = m.get_mut(key)?;
            let idx = q.iter().rposition(|c| {
                c.last_used.elapsed() <= self.inner.cfg.idle_ttl
                    && conn_is_clean_peek_only(&c.stream)
            })?;
            let c = q.remove(idx)?;
            if q.is_empty() {
                m.remove(key);
            }
            c
        };
        let host = split_url(&key.normalized_url).map(|x| x.1).unwrap_or_default();
        Some(self.make_conn(key, taken.stream, taken.hold, host))
    }

    fn take_idle_for_key(&self, key: &PoolKey) -> Option<PooledConn> {
        loop {
            let cand = {
                let mut m = self.inner.idle.lock().unwrap();
                let c = m.get_mut(key).and_then(|q| q.pop_back());
                if m.get(key).map_or(false, |q| q.is_empty()) {
                    m.remove(key);
                }
                c
            };
            let c = cand?;
            if c.last_used.elapsed() > self.inner.cfg.idle_ttl || !conn_is_clean(&c.stream) {
                drop(c); // closes socket, frees permit, notifies
                continue;
            }
            let host = split_url(&key.normalized_url).map(|x| x.1).unwrap_or_default();
            return Some(self.make_conn(key, c.stream, c.hold, host));
        }
    }

    /// Evict the globally oldest idle connection that belongs to a DIFFERENT key. Returns whether one was closed.
    fn evict_oldest_other(&self, key: &PoolKey) -> bool {
        let victim = {
            let mut m = self.inner.idle.lock().unwrap();
            let mut best: Option<(PoolKey, Instant)> = None;
            for (k, q) in m.iter() {
                if k == key {
                    continue;
                }
                if let Some(front) = q.front() {
                    if best.as_ref().map_or(true, |(_, t)| front.last_used < *t) {
                        best = Some((k.clone(), front.last_used));
                    }
                }
            }
            match best {
                Some((k, _)) => {
                    let v = m.get_mut(&k).and_then(|q| q.pop_front());
                    if m.get(&k).map_or(false, |q| q.is_empty()) {
                        m.remove(&k);
                    }
                    v
                }
                None => None,
            }
        };
        match victim {
            Some(c) => {
                drop(c);
                true
            }
            None => false,
        }
    }

    /// [`UpstreamPool::acquire_until`] without a whole-request deadline (pool tests / callers outside a request).
    pub async fn acquire(&self, key: &PoolKey, pool_timeout: Duration, connect_timeout: Duration) -> Result<PooledConn, AcquireError> {
        self.acquire_until(key, pool_timeout, connect_timeout, Instant::now() + Duration::from_secs(365 * 24 * 3600)).await
    }

    /// Acquire a ready connection for `key`: reuse same-key idle -> permit -> connect. The permit wait is bounded
    /// by `min(pool_timeout, total_deadline - now)`; the connect budget is RE-DERIVED after the wait as
    /// `min(connect_timeout, total_deadline - now)`, so wait + connect can never exceed the absolute
    /// `total_deadline`. Running out of `total_deadline` yields [`AcquireError::TotalTimeout`] (not a pool /
    /// connect failure).
    pub async fn acquire_until(
        &self,
        key: &PoolKey,
        pool_timeout: Duration,
        connect_timeout: Duration,
        total_deadline: Instant,
    ) -> Result<PooledConn, AcquireError> {
        self.acquire_until_inner(key, pool_timeout, connect_timeout, total_deadline, true).await
    }

    /// Acquire a BRAND-NEW TCP socket for `key` (never reusing an idle pooled socket) while still
    /// governed by `pool_sem`, `pool_timeout`, `connect_timeout`, and `total_deadline`. Used for
    /// connection-bound `X-DS-Handshake: 1` v2 capability verification (Rev 66 §1.2).
    pub async fn acquire_fresh_until(
        &self,
        key: &PoolKey,
        pool_timeout: Duration,
        connect_timeout: Duration,
        total_deadline: Instant,
    ) -> Result<PooledConn, AcquireError> {
        self.acquire_until_inner(key, pool_timeout, connect_timeout, total_deadline, false).await
    }

    /// Evict the globally oldest idle connection across ANY key (used when acquiring a fresh socket
    /// under full pool saturation).
    fn evict_oldest_any(&self) -> bool {
        let victim = {
            let mut m = self.inner.idle.lock().unwrap();
            let mut best: Option<(PoolKey, Instant)> = None;
            for (k, q) in m.iter() {
                if let Some(front) = q.front() {
                    if best.as_ref().map_or(true, |(_, t)| front.last_used < *t) {
                        best = Some((k.clone(), front.last_used));
                    }
                }
            }
            match best {
                Some((k, _)) => {
                    let v = m.get_mut(&k).and_then(|q| q.pop_front());
                    if m.get(&k).map_or(false, |q| q.is_empty()) {
                        m.remove(&k);
                    }
                    v
                }
                None => None,
            }
        };
        match victim {
            Some(c) => {
                drop(c);
                true
            }
            None => false,
        }
    }

    async fn acquire_until_inner(
        &self,
        key: &PoolKey,
        pool_timeout: Duration,
        connect_timeout: Duration,
        total_deadline: Instant,
        allow_idle_reuse: bool,
    ) -> Result<PooledConn, AcquireError> {
        let (hostport, host_header) = split_url(&key.normalized_url).ok_or(AcquireError::BadUrl)?;
        let start = Instant::now();
        if start >= total_deadline {
            return Err(AcquireError::TotalTimeout);
        }
        let total_rem = total_deadline - start;
        let wait_is_total = total_rem <= pool_timeout;
        let deadline = tokio::time::Instant::now() + pool_timeout.min(total_rem);
        let inner = &self.inner;
        let permit: OwnedSemaphorePermit;
        loop {
            // Arm the notification BEFORE inspecting state so no wake-up can be missed.
            let notified = inner.pool_changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            // 1. ready idle connection for exactly this key: needs no permit at all.
            if allow_idle_reuse {
                if let Some(c) = self.take_idle_for_key(key) {
                    return Ok(c);
                }
            }
            // 2. fresh permit
            match inner.sem.clone().try_acquire_owned() {
                Ok(p) => {
                    permit = p;
                    break;
                }
                Err(TryAcquireError::Closed) => return Err(AcquireError::Closed),
                Err(TryAcquireError::NoPermits) => {}
            }
            // 2b. all permits taken: evict the oldest idle connection, retry
            let evicted = if allow_idle_reuse {
                self.evict_oldest_other(key)
            } else {
                self.evict_oldest_any()
            };
            if evicted {
                if let Ok(p) = inner.sem.clone().try_acquire_owned() {
                    permit = p;
                    break;
                }
                continue;
            }
            // 3. everything in use: wait for a pool change or a freed permit until the deadline
            inner.waiters_entered.fetch_add(1, Ordering::AcqRel);
            tokio::select! {
                _ = &mut notified => continue,
                p = inner.sem.clone().acquire_owned() => {
                    match p {
                        Ok(p) => {
                            // a same-key connection may have been returned meanwhile: prefer it
                            if allow_idle_reuse {
                                if let Some(c) = self.take_idle_for_key(key) {
                                    drop(p);
                                    inner.pool_changed.notify_waiters();
                                    return Ok(c);
                                }
                            }
                            permit = p;
                            break;
                        }
                        Err(_) => return Err(AcquireError::Closed),
                    }
                }
                _ = tokio::time::sleep_until(deadline) => {
                    if wait_is_total {
                        inner.wait_total_timeouts.fetch_add(1, Ordering::AcqRel);
                        return Err(AcquireError::TotalTimeout);
                    }
                    return Err(AcquireError::PoolSaturated);
                }
            }
        }
        let hold = PermitHold { permit: Some(permit), notify: inner.pool_changed.clone() };
        // the connect budget is whatever is left of the ONE absolute deadline after the permit wait
        let rem_after_wait = total_deadline.saturating_duration_since(Instant::now());
        if rem_after_wait.is_zero() {
            return Err(AcquireError::TotalTimeout); // `hold` drops: permit freed + waiters notified
        }
        let connect_is_total = rem_after_wait < connect_timeout;
        let conn_res = tokio::time::timeout(connect_timeout.min(rem_after_wait), TcpStream::connect(hostport.as_str())).await;
        // Arbitrate against the ONE absolute deadline FIRST so a concurrent connect error on the exact tick
        // the whole-request deadline expired is never misclassified as ConnectFailed and charged to the worker.
        if Instant::now() >= total_deadline {
            return Err(AcquireError::TotalTimeout);
        }
        match conn_res {
            Err(_) if connect_is_total => Err(AcquireError::TotalTimeout),
            Err(_) => Err(AcquireError::ConnectTimeout), // `hold` drops: permit freed + waiters notified
            Ok(Err(e)) => Err(AcquireError::ConnectFailed(e)),
            Ok(Ok(stream)) => {
                let _ = stream.set_nodelay(true);
                let keepalive = TcpKeepalive::new().with_time(Duration::from_secs(15));
                #[cfg(any(target_os = "linux", target_os = "macos"))]
                let keepalive = keepalive.with_interval(Duration::from_secs(5)).with_retries(3);
                // Track local socket-option failures separately from worker health.
                let socket = SockRef::from(&stream);
                let configured = socket.set_tcp_keepalive(&keepalive).is_ok();
                #[cfg(target_os = "linux")]
                let configured = {
                    // Keepalive detects idle peers. TCP_USER_TIMEOUT also bounds outstanding writes.
                    let timeout_ok = socket.set_tcp_user_timeout(Some(Duration::from_secs(30))).is_ok();
                    configured && timeout_ok
                };
                let counter = if configured {
                    &inner.keepalive_configured
                } else {
                    &inner.keepalive_failed
                };
                counter.fetch_add(1, Ordering::Relaxed);
                Ok(self.make_conn(key, stream, hold, host_header))
            }
        }
    }

    /// Return a connection after a fully-read, reusable response. `is_still_valid` must reflect whether
    /// `(worker_reg_gen, url)` still names a live worker; otherwise the socket is closed instead of pooled.
    pub fn release_idle(&self, mut conn: PooledConn, is_still_valid: bool) {
        if !is_still_valid {
            drop(conn);
            return;
        }
        let (Some(stream), Some(hold)) = (conn.stream.take(), conn.hold.take()) else { return };
        let key = conn.key.clone();
        let idle = IdleConn { stream, hold, last_used: Instant::now() };
        self.inner.idle.lock().unwrap().entry(key).or_default().push_back(idle);
        self.inner.pool_changed.notify_waiters();
    }

    /// Return a clean unused connection (zero bytes sent) back to the idle pool. Callers MUST
    /// verify worker liveness and `reg_gen` while holding the outer engine lock before calling
    /// (`eng -> pool` lock order) so stale connections from removed workers never re-enter the pool.
    pub fn put_idle(&self, conn: PooledConn) {
        let clean = conn.stream.as_ref().is_some_and(conn_is_clean);
        self.release_idle(conn, clean);
    }
}

// ---------------------------------------------------------------------------------------------
// Upload
// ---------------------------------------------------------------------------------------------

fn is_token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' | b'^' | b'_' | b'`' | b'|' | b'~')
        })
}

fn is_framing_header(name: &str) -> bool {
    ["host", "content-length", "transfer-encoding", "connection", "expect", "upgrade", "te", "trailer"]
        .iter()
        .any(|h| name.eq_ignore_ascii_case(h))
}

fn build_request_head(
    method: &str,
    path: &str,
    host: &str,
    headers: &[(String, String)],
    content_length: Option<usize>,
    close: bool,
) -> Result<Vec<u8>, SendError> {
    if !is_token(method) {
        return Err(SendError::BadRequest("bad method"));
    }
    if path.is_empty() || !path.starts_with('/') || path.bytes().any(|b| b <= b' ' || b == 0x7f) {
        return Err(SendError::BadRequest("bad path"));
    }
    let mut out = Vec::with_capacity(256 + headers.len() * 48);
    out.extend_from_slice(method.as_bytes());
    out.push(b' ');
    out.extend_from_slice(path.as_bytes());
    out.extend_from_slice(b" HTTP/1.1\r\nHost: ");
    out.extend_from_slice(host.as_bytes());
    out.extend_from_slice(b"\r\n");
    if let Some(n) = content_length {
        out.extend_from_slice(format!("Content-Length: {n}\r\n").as_bytes());
    }
    if close {
        out.extend_from_slice(b"Connection: close\r\n");
    }
    for (k, v) in headers {
        if is_framing_header(k) {
            continue;
        }
        if !is_token(k) || v.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return Err(SendError::BadRequest("bad header"));
        }
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(b": ");
        out.extend_from_slice(v.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"\r\n");
    Ok(out)
}

/// Remaining budget for one write step: `min(write_timeout, upload_total_remaining, total_remaining)`.
fn write_step(write_timeout: Duration, upload_deadline: Instant, total_deadline: Instant) -> Result<(Duration, SendError), SendError> {
    let now = Instant::now();
    if now >= total_deadline {
        return Err(SendError::TotalTimeout);
    }
    if now >= upload_deadline {
        return Err(SendError::UploadTimeout);
    }
    let up_rem = upload_deadline - now;
    let tot_rem = total_deadline - now;
    let mut d = write_timeout;
    let mut kind = SendError::WriteTimeout;
    if up_rem < d {
        d = up_rem;
        kind = SendError::UploadTimeout;
    }
    if tot_rem < d {
        d = tot_rem;
        kind = SendError::TotalTimeout;
    }
    Ok((d, kind))
}

async fn timed_write<W: AsyncWrite + Unpin>(
    stream: &mut W,
    data: &[u8],
    write_timeout: Duration,
    upload_deadline: Instant,
    total_deadline: Instant,
) -> Result<(), SendError> {
    let (d, kind) = write_step(write_timeout, upload_deadline, total_deadline)?;
    match tokio::time::timeout(d, stream.write_all(data)).await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => Err(SendError::Io(e)),
        Err(_) => Err(kind),
    }
}

/// Admission gate for the FIRST write of a request. It runs inside ONE synchronous critical section (it cannot
/// `.await`): re-validate the destination (worker still registered with the same generation, still eligible, tier
/// still supported ...) and, only if still legitimate, call `write` - a NON-BLOCKING `try_write` of the head bytes -
/// BEFORE leaving the critical section, so a concurrent revocation (`DELETE ?force`, Stage-A veto) can never
/// interleave between the check and the first byte. Return `None` if the destination was revoked (`write` is NOT
/// run, nothing was sent); otherwise `Some(result of write)`. When the result is `Ok(n > 0)` the gate commits its
/// routing metrics still inside the critical section.
pub trait SendGate: Send + Sync {
    fn with_admission(&self, write: &mut dyn FnMut() -> io::Result<usize>) -> Option<io::Result<usize>>;
    /// Optional hook invoked immediately when the request body finishes flushing to the upstream
    /// socket (BEFORE waiting for upstream response headers; Review Code R7 M5).
    fn on_body_sent(&self) {}
    /// Optional `(final_write_start_ns, final_write_done_ns)` atomic timestamp slots updated around
    /// the dedicated 1-byte final write boundary in `upload_rest` (Item 4 Slim §2.2 (D)).
    fn final_write_slots(&self) -> Option<(Arc<AtomicU64>, Arc<AtomicU64>)> {
        None
    }
    /// Optional hook invoked when `with_admission` returns `None` (zero bytes sent) so the caller
    /// can check worker liveness + generation under `eng -> pool` lock order and return the unused
    /// socket via `pool.put_idle(conn)`. Default drops `conn`.
    fn on_revoked_unused_conn(&self, _pool: &UpstreamPool, _conn: PooledConn) {}
}

/// Gate for callers whose destination cannot be revoked.
pub struct AlwaysAdmit;

impl SendGate for AlwaysAdmit {
    fn with_admission(&self, write: &mut dyn FnMut() -> io::Result<usize>) -> Option<io::Result<usize>> {
        Some(write())
    }
}

/// Closure-backed gate (tests / small callers).
pub struct FnGate<F>(pub F);

impl<F> SendGate for FnGate<F>
where
    F: Fn(&mut dyn FnMut() -> io::Result<usize>) -> Option<io::Result<usize>> + Send + Sync,
{
    fn with_admission(&self, write: &mut dyn FnMut() -> io::Result<usize>) -> Option<io::Result<usize>> {
        (self.0)(write)
    }
}

#[derive(Debug)]
pub enum NotSentReason {
    /// The gate revoked the destination before the first byte.
    Revoked,
    /// Per-write timeout expired waiting for socket writability before the first byte (Review Opt-A R11 M1).
    WriteTimeout,
    /// Per-attempt upload timeout expired waiting for socket writability before the first byte (Review Opt-A R11 M1).
    UploadTimeout,
    /// Per-attempt upload timeout expired inside the router's admission gate on an already-writable
    /// socket before `try_write` ever ran: fail over / terminate 504 cleanly WITHOUT tripping the
    /// healthy worker's TCP circuit breaker (Review Opt-A R13 M1).
    AdmissionUploadTimeout,
    /// The socket failed before the first byte (stale / reset connection).
    Io(io::Error),
}

pub enum ExchangeError {
    /// ZERO bytes left userspace: the lease is handed back so the caller may retry on another worker.
    NotSent { lease: Arc<BodyLease>, reason: NotSentReason },
    /// Failure after (or while trying to commit) the first byte, or a head that cannot be built: never retried.
    Send(SendError),
    /// The response head could not be read.
    Read(ReadError),
}

impl std::fmt::Debug for ExchangeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExchangeError::NotSent { reason, .. } => write!(f, "NotSent({reason:?})"),
            ExchangeError::Send(e) => write!(f, "Send({e:?})"),
            ExchangeError::Read(e) => write!(f, "Read({e:?})"),
        }
    }
}

pub struct ExchangeParams<'a> {
    pub method: &'a str,
    pub path: &'a str,
    pub headers: &'a [(String, String)],
    /// A single write / flush that makes no progress for this long fails.
    pub upload_write_timeout: Duration,
    /// Whole upload (head + body + flush).
    pub upload_total_timeout: Duration,
    /// Per-read idle timeout while waiting for the response head AFTER the upload finished.
    pub header_timeout: Duration,
    /// Whole-request hard deadline.
    pub total_deadline: Instant,
}

/// How long to wait for an already-buffered final head after a write hit EPIPE / RST.
const EARLY_CLOSE_GRACE: Duration = Duration::from_secs(1);

fn is_peer_closed(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted)
}

async fn write_final_byte<W: AsyncWrite + Unpin>(
    wr: &mut W,
    last_byte: &[u8],
    write_timeout: Duration,
    upload_deadline: Instant,
    total_deadline: Instant,
    final_write_slots: Option<&(Arc<AtomicU64>, Arc<AtomicU64>)>,
) -> Result<(), SendError> {
    debug_assert_eq!(last_byte.len(), 1);
    if let Some((start_ns, _)) = final_write_slots {
        start_ns.store(crate::engine::monotonic_now_ns(), Ordering::Release);
    }
    loop {
        let (d, kind) = write_step(write_timeout, upload_deadline, total_deadline)?;
        match tokio::time::timeout(d, wr.write(last_byte)).await {
            Ok(Ok(1)) => {
                if let Some((_, done_ns)) = final_write_slots {
                    done_ns.store(crate::engine::monotonic_now_ns(), Ordering::Release);
                }
                return Ok(());
            }
            Ok(Ok(0)) => {
                return Err(SendError::Io(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "upstream accepted zero bytes on final byte",
                )));
            }
            Ok(Ok(_)) => unreachable!("1-byte write returned > 1"),
            Ok(Err(e)) if e.kind() == io::ErrorKind::Interrupted => continue,
            Ok(Err(e)) => return Err(SendError::Io(e)),
            Err(_) => return Err(kind),
        }
    }
}

/// Rest of head + body chunks + flush. OWNS the lease: it is dropped when this future completes (after `flush()`
/// succeeded, or on any error) or when it is dropped mid-way (early final response / client cancel).
/// Writes all prefix bytes before the final 1 byte first (leaving `final_write_start_ns == 0` across any short
/// writes), then stamps `final_write_start_ns` right before writing the final 1 byte and `final_write_done_ns`
/// only after `Ok(1)` returns.
pub(crate) async fn upload_rest<W: AsyncWrite + Unpin>(
    wr: &mut W,
    head_rest: &[u8],
    lease: Arc<BodyLease>,
    write_timeout: Duration,
    upload_deadline: Instant,
    total_deadline: Instant,
    final_write_slots: Option<(Arc<AtomicU64>, Arc<AtomicU64>)>,
) -> Result<(), SendError> {
    let last_non_empty = lease.body.chunks().iter().rposition(|c| !c.is_empty());
    if let Some(last_idx) = last_non_empty {
        if !head_rest.is_empty() {
            timed_write(wr, head_rest, write_timeout, upload_deadline, total_deadline).await?;
        }
        let body_chunks = lease.body.chunks();
        for chunk in &body_chunks[..last_idx] {
            if !chunk.is_empty() {
                timed_write(wr, chunk, write_timeout, upload_deadline, total_deadline).await?;
            }
        }
        let last_chunk: &[u8] = &body_chunks[last_idx];
        let split_at = last_chunk.len() - 1;
        if split_at > 0 {
            timed_write(wr, &last_chunk[..split_at], write_timeout, upload_deadline, total_deadline).await?;
        }
        write_final_byte(
            wr,
            &last_chunk[split_at..],
            write_timeout,
            upload_deadline,
            total_deadline,
            final_write_slots.as_ref(),
        )
        .await?;
    } else if !head_rest.is_empty() {
        let split_at = head_rest.len() - 1;
        if split_at > 0 {
            timed_write(wr, &head_rest[..split_at], write_timeout, upload_deadline, total_deadline).await?;
        }
        write_final_byte(
            wr,
            &head_rest[split_at..],
            write_timeout,
            upload_deadline,
            total_deadline,
            final_write_slots.as_ref(),
        )
        .await?;
    } else if let Some((ref start_ns, ref done_ns)) = final_write_slots {
        let now_ns = crate::engine::monotonic_now_ns();
        start_ns.store(now_ns, Ordering::Release);
        done_ns.store(now_ns, Ordering::Release);
    }
    let (d, kind) = write_step(write_timeout, upload_deadline, total_deadline)?;
    match tokio::time::timeout(d, wr.flush()).await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(e)) => Err(SendError::Io(e)),
        Err(_) => Err(kind),
    }
}

/// Send one request and return the response as soon as its FINAL head is complete.
///
/// 1. First write (atomic with the admission, see [`SendGate`]); zero bytes sent => [`ExchangeError::NotSent`].
/// 2. After the first byte: upload and response-head reading run concurrently. Normal path: the upload + `flush()`
///    finish first -> the `BodyLease` is released immediately, then the head reader keeps its buffered bytes and
///    runs to completion. Early path: a complete final head arrives while the upload is still running -> the
///    upload is dropped (lease released), the connection is marked NON-reusable and the response is returned.
pub async fn exchange_request(
    conn: PooledConn,
    pool: UpstreamPool,
    validator: Option<ValidFn>,
    p: ExchangeParams<'_>,
    body_lease: Arc<BodyLease>,
    gate: &dyn SendGate,
) -> Result<UpstreamResponse, ExchangeError> {
    let mut conn = conn;
    let force_close = conn.force_close;
    let head = build_request_head(p.method, p.path, conn.host_header(), p.headers, Some(body_lease.body.len()), force_close)
        .map_err(ExchangeError::Send)?;
    let upload_deadline = Instant::now() + p.upload_total_timeout;

    // ---- phase 1: commit the first head bytes inside the caller's critical section ----
    let first = {
        let stream = conn.stream_mut();
        let mut observed_socket_backpressure = false;
        loop {
            let (d, kind) = match write_step(p.upload_write_timeout, upload_deadline, p.total_deadline) {
                Ok(step) => step,
                Err(SendError::WriteTimeout) => {
                    let reason = if observed_socket_backpressure {
                        NotSentReason::WriteTimeout
                    } else {
                        NotSentReason::AdmissionUploadTimeout
                    };
                    return Err(ExchangeError::NotSent { lease: body_lease, reason });
                }
                Err(SendError::UploadTimeout) => {
                    // Expiration before any socket writability wait / WouldBlock is router-local
                    // (e.g. scheduler delay or zero budget) and MUST NOT penalize the worker's
                    // TCP circuit breaker (Review Opt-A R14 M1).
                    let reason = if observed_socket_backpressure {
                        NotSentReason::UploadTimeout
                    } else {
                        NotSentReason::AdmissionUploadTimeout
                    };
                    return Err(ExchangeError::NotSent { lease: body_lease, reason });
                }
                Err(e) => return Err(ExchangeError::Send(e)),
            };
            match tokio::time::timeout(d, stream.writable()).await {
                Err(_) => match kind {
                    SendError::WriteTimeout => {
                        return Err(ExchangeError::NotSent { lease: body_lease, reason: NotSentReason::WriteTimeout });
                    }
                    SendError::UploadTimeout => {
                        return Err(ExchangeError::NotSent { lease: body_lease, reason: NotSentReason::UploadTimeout });
                    }
                    other => return Err(ExchangeError::Send(other)),
                },
                Ok(Err(e)) => return Err(ExchangeError::NotSent { lease: body_lease, reason: NotSentReason::Io(e) }),
                Ok(Ok(())) => {}
            }
            // NO await below until the critical section ended: admission check + non-blocking first write. Both
            // absolute deadlines (`total_deadline` and per-attempt `upload_deadline`) are re-checked INSIDE the
            // critical section, right before the first byte (the gate may have waited on the engine lock for a
            // long time): past `total_deadline` terminates cleanly (`SendError::TotalTimeout`); past only
            // `upload_deadline` preserves `BodyLease` as `NotSent(UploadTimeout)` for failover (Review Opt-A R12 M1).
            enum GateDeadline {
                None,
                Total,
                Upload,
            }
            let mut deadline_hit = GateDeadline::None;
            let admitted = gate.with_admission(&mut || {
                let now = Instant::now();
                if now >= p.total_deadline {
                    deadline_hit = GateDeadline::Total;
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "request total timeout before the first byte"));
                }
                if now >= upload_deadline {
                    deadline_hit = GateDeadline::Upload;
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "request upload timeout before the first byte"));
                }
                stream.try_write(&head)
            });
            match deadline_hit {
                GateDeadline::Total => {
                    return Err(ExchangeError::Send(SendError::TotalTimeout)); // zero bytes sent, not a worker fault
                }
                GateDeadline::Upload => {
                    return Err(ExchangeError::NotSent {
                        lease: body_lease,
                        reason: NotSentReason::AdmissionUploadTimeout,
                    });
                }
                GateDeadline::None => {}
            }
            match admitted {
                None => break None,
                Some(Ok(0)) => {
                    let e = io::Error::new(io::ErrorKind::WriteZero, "upstream accepted zero bytes");
                    return Err(ExchangeError::NotSent { lease: body_lease, reason: NotSentReason::Io(e) });
                }
                Some(Ok(n)) => break Some(n), // first byte is in the kernel send buffer AND the worker was legitimate
                Some(Err(e)) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted) => {
                    if e.kind() == io::ErrorKind::WouldBlock {
                        observed_socket_backpressure = true;
                    }
                    continue;
                }
                Some(Err(e)) => return Err(ExchangeError::NotSent { lease: body_lease, reason: NotSentReason::Io(e) }),
            }
        }
    };
    let Some(first) = first else {
        gate.on_revoked_unused_conn(&pool, conn);
        let now = Instant::now();
        if now >= p.total_deadline {
            // Whole-request deadline expired while waiting for or evaluating admission (e.g. lock
            // delay turned load snapshot stale so admission returned `None`): terminate cleanly
            // with `TotalTimeout` instead of masking timeout as 503 `Revoked` (Review Opt-A R13 M2).
            return Err(ExchangeError::Send(SendError::TotalTimeout));
        }
        if now >= upload_deadline {
            // Per-attempt upload budget expired while waiting for or evaluating admission before
            // admission returned `None`: return `NotSent(AdmissionUploadTimeout)` preserving
            // `BodyLease` without tripping the worker breaker (Review Opt-A R16 M2).
            return Err(ExchangeError::NotSent {
                lease: body_lease,
                reason: NotSentReason::AdmissionUploadTimeout,
            });
        }
        return Err(ExchangeError::NotSent { lease: body_lease, reason: NotSentReason::Revoked });
    };

    // ---- phase 2: upload || response head; from here on NEVER retry ----
    let outcome: Result<(RespCore, bool, Option<Instant>), ExchangeError> = {
        let head_rest = &head[first..];
        let (mut rd, mut wr) = conn.stream_mut().split();
        let up = upload_rest(
            &mut wr,
            head_rest,
            body_lease,
            p.upload_write_timeout,
            upload_deadline,
            p.total_deadline,
            gate.final_write_slots(),
        );
        tokio::pin!(up);
        let mut upload_done = false;
        let mut body_sent_at: Option<Instant> = None;
        let mut buf = BytesMut::with_capacity(READ_RESERVE);
        loop {
            match RespCore::parse_head(&mut buf) {
                Ok(Some(core)) => break Ok((core, !upload_done, body_sent_at)),
                Ok(None) => {}
                Err(e) => break Err(ExchangeError::Read(e)),
            }
            if upload_done {
                match timed_read(&mut rd, &mut buf, p.header_timeout, p.total_deadline).await {
                    Ok(0) => break Err(ExchangeError::Read(ReadError::Disconnected)),
                    Ok(_) => {}
                    Err(e) => break Err(ExchangeError::Read(e)),
                }
                continue;
            }
            buf.reserve(READ_RESERVE);
            tokio::select! {
                r = &mut up => match r {
                    Ok(()) => {
                        upload_done = true; // lease already released by the finished future
                        body_sent_at = Some(Instant::now());
                        gate.on_body_sent();
                    }
                    Err(SendError::Io(e)) if is_peer_closed(&e) => {
                        // The peer may have answered (e.g. 413) and closed while we were still writing: its final
                        // head can already sit in the kernel receive buffer.
                        break match drain_final_head(&mut rd, &mut buf, p.total_deadline).await {
                            Some(core) => Ok((core, true, None)),
                            None => Err(ExchangeError::Send(SendError::Io(e))),
                        };
                    }
                    Err(e) => break Err(ExchangeError::Send(e)),
                },
                n = rd.read_buf(&mut buf) => match n {
                    Ok(0) => break Err(ExchangeError::Read(ReadError::Disconnected)),
                    Ok(_) => {}
                    Err(e) => break Err(ExchangeError::Read(ReadError::Io(e))),
                },
            }
        }
        // `up` (and with it the lease, if the upload was still running) is dropped here: no pending write remains.
    };
    match outcome {
        Err(e) => Err(e), // `conn` drops: socket closed, permit freed, never pooled
        Ok((mut core, early, body_sent_at)) => {
            if force_close {
                core.reusable = false;
            }
            // Even when a small request finished writing into the local TCP send buffer before the engine read
            // the body, a `Connection: close` 401/413 rejection may still wait for our write-side EOF before
            // finishing its error body. Half-close and apply bounded status-preserving tail read in both cases.
            let early = early || (!core.reusable && matches!(core.status, 401 | 413));
            if early {
                core.reusable = false; // half-written or closing rejection: the connection must be closed after use
                // Tell the engine its request ends here (FIN) while the READ half stays open for the rest of
                // the rejection. An engine that waits for the request EOF before finishing its 413/401 body
                // can therefore never deadlock us into the long read timeout.
                let _ = tokio::time::timeout(Duration::from_secs(1), conn.stream_mut().shutdown()).await;
            }
            conn.last_used = Instant::now();
            Ok(UpstreamResponse::from_core(conn, pool, validator, core, early, body_sent_at))
        }
    }
}

/// Read whatever the kernel still buffers (bounded) and return the final response head if it is complete.
async fn drain_final_head<R: AsyncRead + Unpin>(rd: &mut R, buf: &mut BytesMut, total_deadline: Instant) -> Option<RespCore> {
    let end = Instant::now() + EARLY_CLOSE_GRACE;
    loop {
        match RespCore::parse_head(buf) {
            Ok(Some(core)) => return Some(core),
            Ok(None) => {}
            Err(_) => return None,
        }
        let now = Instant::now();
        if now >= end {
            return None;
        }
        match timed_read(rd, buf, end - now, total_deadline).await {
            Ok(0) | Err(_) => {
                // EOF / ECONNRESET after the last buffered byte: one last parse of what we have
                return RespCore::parse_head(buf).ok().flatten();
            }
            Ok(_) => {}
        }
    }
}

/// Body-less request (GET probes through the pool).
pub async fn send_request_no_body(
    mut conn: PooledConn,
    method: &str,
    path: &str,
    headers: &[(String, String)],
    write_timeout: Duration,
    total_deadline: Instant,
) -> Result<PooledConn, SendError> {
    let head = build_request_head(method, path, conn.host_header(), headers, None, false)?;
    let upload_deadline = Instant::now() + write_timeout;
    timed_write(conn.stream_mut(), &head, write_timeout, upload_deadline, total_deadline).await?;
    Ok(conn)
}

// ---------------------------------------------------------------------------------------------
// Response framing core (generic over AsyncRead for deterministic tests)
// ---------------------------------------------------------------------------------------------

enum ChunkState {
    Size,
    Data(u64),
    DataCrlf,
    Trailer(usize),
    Done,
}

enum Body {
    None,
    Length(u64),
    Chunked(ChunkState),
    UntilClose,
}

struct RespCore {
    status: u16,
    reason: String,
    headers: Vec<(String, Vec<u8>)>,
    body: Body,
    declared_len: Option<u64>,
    reusable: bool,
    buf: BytesMut,
    finished: bool,
    read_batch_id: u64,
}

async fn timed_read<S: AsyncRead + Unpin>(
    s: &mut S,
    buf: &mut BytesMut,
    sock_read_timeout: Duration,
    total_deadline: Instant,
) -> Result<usize, ReadError> {
    let now = Instant::now();
    if now >= total_deadline {
        return Err(ReadError::TotalTimeout);
    }
    let rem = total_deadline - now;
    let (d, total_is_min) = if rem < sock_read_timeout { (rem, true) } else { (sock_read_timeout, false) };
    buf.reserve(READ_RESERVE);
    match tokio::time::timeout(d, s.read_buf(buf)).await {
        Ok(Ok(n)) => Ok(n),
        Ok(Err(e)) => Err(ReadError::Io(e)),
        Err(_) => Err(if total_is_min { ReadError::TotalTimeout } else { ReadError::Timeout }),
    }
}

fn header_get<'a>(headers: &'a [(String, Vec<u8>)], name: &str) -> impl Iterator<Item = &'a [u8]> {
    let name = name.to_ascii_lowercase();
    headers.iter().filter(move |(k, _)| k.eq_ignore_ascii_case(&name)).map(|(_, v)| v.as_slice())
}

fn trim_ows(mut v: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = v {
        if *first == b' ' || *first == b'\t' {
            v = rest;
        } else {
            break;
        }
    }
    while let [rest @ .., last] = v {
        if *last == b' ' || *last == b'\t' {
            v = rest;
        } else {
            break;
        }
    }
    v
}

fn has_token(values: impl Iterator<Item = impl AsRef<[u8]>>, token: &str) -> bool {
    for v in values {
        for part in v.as_ref().split(|&b| b == b',') {
            if trim_ows(part).eq_ignore_ascii_case(token.as_bytes()) {
                return true;
            }
        }
    }
    false
}

impl RespCore {
    /// Parse a complete FINAL response head out of `buf` (interim `1xx` heads are skipped). `Ok(None)` = more
    /// bytes needed. On success the remaining bytes (body prefix) are moved into the returned core.
    fn parse_head(buf: &mut BytesMut) -> Result<Option<RespCore>, ReadError> {
        loop {
            let mut hdrs = [httparse::EMPTY_HEADER; MAX_RESPONSE_HEADERS];
            let mut resp = httparse::Response::new(&mut hdrs);
            match resp.parse(buf) {
                Ok(httparse::Status::Complete(n)) => {
                    let status = resp.code.unwrap_or(0);
                    let minor = resp.version.unwrap_or(0);
                    let reason = resp.reason.unwrap_or("").to_string();
                    let headers: Vec<(String, Vec<u8>)> = resp.headers.iter().map(|h| (h.name.to_string(), h.value.to_vec())).collect();
                    let _ = buf.split_to(n);
                    if (100..200).contains(&status) {
                        if status == 101 {
                            return Err(ReadError::BadResponse("unexpected 101"));
                        }
                        continue; // interim response: skip, parse the next head
                    }
                    let mut core = RespCore { status, reason, headers, body: Body::None, declared_len: None, reusable: minor == 1, buf: std::mem::take(buf), finished: false, read_batch_id: 0 };
                    core.frame(minor)?;
                    return Ok(Some(core));
                }
                Ok(httparse::Status::Partial) => {
                    if buf.len() > MAX_RESPONSE_HEAD_BYTES {
                        return Err(ReadError::HeadTooLarge);
                    }
                    return Ok(None);
                }
                Err(httparse::Error::TooManyHeaders) => return Err(ReadError::HeadTooLarge),
                Err(_) => return Err(ReadError::BadResponse("malformed response head")),
            }
        }
    }

    async fn read_head<S: AsyncRead + Unpin>(s: &mut S, sock_read_timeout: Duration, total_deadline: Instant) -> Result<RespCore, ReadError> {
        let mut buf = BytesMut::with_capacity(READ_RESERVE);
        loop {
            if let Some(core) = Self::parse_head(&mut buf)? {
                return Ok(core);
            }
            let n = timed_read(s, &mut buf, sock_read_timeout, total_deadline).await?;
            if n == 0 {
                return Err(ReadError::Disconnected);
            }
            if buf.len() > MAX_RESPONSE_HEAD_BYTES + READ_RESERVE {
                return Err(ReadError::HeadTooLarge);
            }
        }
    }

    fn frame(&mut self, minor: u8) -> Result<(), ReadError> {
        if has_token(header_get(&self.headers, "connection"), "close") {
            self.reusable = false;
        }
        if minor != 1 {
            self.reusable = false;
        }
        if self.status == 204 || self.status == 304 {
            self.body = Body::None;
            return Ok(());
        }
        let te: Vec<&[u8]> = header_get(&self.headers, "transfer-encoding").collect();
        let cls: Vec<&[u8]> = header_get(&self.headers, "content-length").collect();
        if !te.is_empty() {
            if has_token(te.iter().copied(), "chunked") && te.last().map_or(false, |v| v.split(|&b| b == b',').last().map_or(false, |t| trim_ows(t).eq_ignore_ascii_case(b"chunked"))) {
                self.body = Body::Chunked(ChunkState::Size);
            } else {
                self.body = Body::UntilClose;
                self.reusable = false;
            }
            if !cls.is_empty() {
                self.reusable = false; // TE + CL: smuggling-shaped, never reuse
            }
            return Ok(());
        }
        if !cls.is_empty() {
            let mut val: Option<u64> = None;
            for c in cls {
                for part in c.split(|&b| b == b',') {
                    let p = trim_ows(part);
                    if p.is_empty() || p.len() > 18 || !p.iter().all(|b| b.is_ascii_digit()) {
                        return Err(ReadError::BadResponse("bad content-length"));
                    }
                    let n: u64 = std::str::from_utf8(p).unwrap().parse().map_err(|_| ReadError::BadResponse("bad content-length"))?;
                    match val {
                        Some(v) if v != n => return Err(ReadError::BadResponse("conflicting content-length")),
                        _ => val = Some(n),
                    }
                }
            }
            self.declared_len = val;
            self.body = Body::Length(val.unwrap());
            return Ok(());
        }
        self.body = Body::UntilClose;
        self.reusable = false;
        Ok(())
    }

    /// Next piece of body bytes as soon as any are available (SSE-friendly, zero extra buffering).
    /// `Ok(None)` = clean end of body (also sets `finished`).
    async fn next_chunk<S: AsyncRead + Unpin>(
        &mut self,
        s: &mut S,
        sock_read_timeout: Duration,
        total_deadline: Instant,
    ) -> Result<Option<Bytes>, ReadError> {
        loop {
            if self.finished {
                return Ok(None);
            }
            match &mut self.body {
                Body::None => {
                    self.finished = true;
                    return Ok(None);
                }
                Body::Length(rem) => {
                    if *rem == 0 {
                        self.finished = true;
                        return Ok(None);
                    }
                    if !self.buf.is_empty() {
                        let take = (self.buf.len() as u64).min(*rem) as usize;
                        *rem -= take as u64;
                        return Ok(Some(self.buf.split_to(take).freeze()));
                    }
                }
                Body::UntilClose => {
                    if !self.buf.is_empty() {
                        let n = self.buf.len();
                        return Ok(Some(self.buf.split_to(n).freeze()));
                    }
                }
                Body::Chunked(st) => match st {
                    ChunkState::Size => {
                        if let Some(pos) = memchr::memchr(b'\n', &self.buf) {
                            let line = self.buf.split_to(pos + 1);
                            let mut l: &[u8] = &line[..line.len() - 1];
                            if l.last() == Some(&b'\r') {
                                l = &l[..l.len() - 1];
                            }
                            let hex_part = l.split(|&b| b == b';').next().unwrap_or(&[]);
                            let hex = trim_ows(hex_part);
                            if hex.is_empty() || hex.len() > 16 || !hex.iter().all(|b| b.is_ascii_hexdigit()) {
                                return Err(ReadError::BadResponse("bad chunk size"));
                            }
                            let sz = u64::from_str_radix(std::str::from_utf8(hex).unwrap(), 16).map_err(|_| ReadError::BadResponse("bad chunk size"))?;
                            *st = if sz == 0 { ChunkState::Trailer(0) } else { ChunkState::Data(sz) };
                            continue;
                        }
                        if self.buf.len() > MAX_CHUNK_LINE_BYTES {
                            return Err(ReadError::BadResponse("chunk size line too long"));
                        }
                    }
                    ChunkState::Data(rem) => {
                        if !self.buf.is_empty() {
                            let take = (self.buf.len() as u64).min(*rem) as usize;
                            *rem -= take as u64;
                            let out = self.buf.split_to(take).freeze();
                            if *rem == 0 {
                                *st = ChunkState::DataCrlf;
                            }
                            return Ok(Some(out));
                        }
                    }
                    ChunkState::DataCrlf => {
                        if self.buf.len() >= 2 {
                            if &self.buf[..2] != b"\r\n" {
                                return Err(ReadError::BadResponse("missing chunk CRLF"));
                            }
                            let _ = self.buf.split_to(2);
                            *st = ChunkState::Size;
                            continue;
                        }
                    }
                    ChunkState::Trailer(seen) => {
                        if let Some(pos) = memchr::memchr(b'\n', &self.buf) {
                            let line = self.buf.split_to(pos + 1);
                            let blank = line.len() == 1 || (line.len() == 2 && &line[..] == b"\r\n");
                            if blank {
                                *st = ChunkState::Done;
                            } else {
                                *seen += line.len();
                                if *seen > MAX_TRAILER_BYTES {
                                    return Err(ReadError::BadResponse("trailers too large"));
                                }
                            }
                            continue;
                        }
                        if self.buf.len() > MAX_CHUNK_LINE_BYTES {
                            return Err(ReadError::BadResponse("trailer line too long"));
                        }
                    }
                    ChunkState::Done => {
                        self.finished = true;
                        return Ok(None);
                    }
                },
            }
            // need more bytes
            let n = timed_read(s, &mut self.buf, sock_read_timeout, total_deadline).await?;
            if n > 0 {
                self.read_batch_id += 1;
            }
            if n == 0 {
                return match self.body {
                    Body::UntilClose => {
                        self.finished = true;
                        self.reusable = false;
                        Ok(None)
                    }
                    _ => Err(ReadError::Truncated),
                };
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// UpstreamResponse
// ---------------------------------------------------------------------------------------------

pub type ValidFn = Arc<dyn Fn(&PoolKey) -> bool + Send + Sync>;

/// Streaming HTTP/1.1 response bound to its pooled connection.
pub struct UpstreamResponse {
    pub status: u16,
    pub reason: String,
    pub headers: Vec<(String, Vec<u8>)>,
    core: RespCore,
    conn: Option<PooledConn>,
    pool: UpstreamPool,
    validator: Option<ValidFn>,
    /// The final head arrived while the request upload was still running (the upload was abandoned).
    early_final: bool,
    /// Instant when the full request body finished flushing to the upstream socket (used for pure engine TTFT calibration).
    body_sent_at: Option<Instant>,
}

impl std::fmt::Debug for UpstreamResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UpstreamResponse").field("status", &self.status).field("reusable", &self.core.reusable).finish()
    }
}

impl UpstreamResponse {
    /// Read the response head (`httparse`, <= 64 KiB, `min(sock_read_timeout, total_remaining)` per read).
    /// Interim `1xx` heads are skipped. `validator` decides on completion whether the connection may be pooled.
    pub async fn read_head(
        mut conn: PooledConn,
        pool: UpstreamPool,
        validator: Option<ValidFn>,
        sock_read_timeout: Duration,
        total_deadline: Instant,
    ) -> Result<UpstreamResponse, ReadError> {
        let core = RespCore::read_head(conn.stream_mut(), sock_read_timeout, total_deadline).await?;
        Ok(Self::from_core(conn, pool, validator, core, false, None))
    }

    /// `true` when the upstream answered before it had received the whole request (upload abandoned, connection
    /// will be closed after this response).
    pub fn is_early_final(&self) -> bool {
        self.early_final
    }

    /// Instant when the full request body finished flushing to the upstream socket.
    pub fn body_sent_at(&self) -> Option<Instant> {
        self.body_sent_at
    }

    pub fn is_close_delimited(&self) -> bool {
        matches!(self.core.body, Body::UntilClose)
    }

    fn from_core(
        conn: PooledConn,
        pool: UpstreamPool,
        validator: Option<ValidFn>,
        core: RespCore,
        early_final: bool,
        body_sent_at: Option<Instant>,
    ) -> UpstreamResponse {
        UpstreamResponse {
            status: core.status,
            reason: core.reason.clone(),
            headers: core.headers.clone(),
            core,
            conn: Some(conn),
            pool,
            validator,
            early_final,
            body_sent_at,
        }
    }

    pub fn header(&self, name: &str) -> Option<&[u8]> {
        header_get(&self.headers, name).next()
    }

    pub fn content_length(&self) -> Option<u64> {
        self.core.declared_len
    }

    pub fn is_chunked(&self) -> bool {
        matches!(self.core.body, Body::Chunked(_))
    }

    pub fn is_finished(&self) -> bool {
        self.core.finished
    }

    /// Monotonic counter incremented on each underlying socket read (`read_buf > 0`),
    /// so chunks decoded from the same TCP read share the same batch ID.
    pub fn read_batch_id(&self) -> u64 {
        self.core.read_batch_id
    }

    /// Whether the connection will be returned to the pool on clean completion.
    pub fn is_reusable(&self) -> bool {
        self.core.reusable
    }

    /// Next body bytes (`None` = complete). On completion of a reusable response the connection goes back to
    /// the idle pool via `release_idle(conn, validator(key))`; on any error it is closed.
    pub async fn next_body_chunk(&mut self, sock_read_timeout: Duration, total_deadline: Instant) -> Result<Option<Bytes>, ReadError> {
        if self.core.finished {
            return Ok(None);
        }
        let Some(conn) = self.conn.as_mut() else { return Ok(None) };
        let r = self.core.next_chunk(conn.stream_mut(), sock_read_timeout, total_deadline).await;
        match r {
            Ok(Some(b)) => Ok(Some(b)),
            Ok(None) => {
                self.finish();
                Ok(None)
            }
            Err(e) => {
                // Keep `self.conn` held until the caller calls `abort()` (or drops `UpstreamResponse`)
                // so SSE forwarders can revoke provisional live-fork affinity STRICTLY BEFORE closing
                // the upstream socket (Review ItemA-R3 M3). Mark finished + non-reusable so the socket
                // can never be read again or returned to the idle pool.
                self.core.finished = true;
                self.core.reusable = false;
                Err(e)
            }
        }
    }

    fn finish(&mut self) {
        let Some(conn) = self.conn.take() else { return };
        if self.core.reusable && self.core.buf.is_empty() && self.core.finished {
            let valid = self.validator.as_ref().map_or(true, |v| v(&conn.key));
            self.pool.release_idle(conn, valid);
        } else {
            drop(conn);
        }
    }

    /// Drain a small response body bounded by `max_bytes`, `max_wait`, and the request's absolute
    /// `req_deadline` (reserving `min_failover_headroom` for replay failover priority, Review Opt-A R2
    /// Medium #2) so a keep-alive socket can be cleanly returned to the idle pool without starving
    /// failover. Any body bytes already buffered with the response head still complete in 0 ms; if
    /// more socket reads are needed and remaining failover headroom is tight, aborts immediately.
    /// Returns `true` iff clean EOF was reached within all limits; otherwise closes the socket and returns `false`.
    pub async fn drain_small_for_reuse(
        mut self,
        max_bytes: usize,
        max_wait: Duration,
        req_deadline: Instant,
        min_failover_headroom: Duration,
    ) -> bool {
        if !self.core.reusable {
            self.abort();
            return false;
        }
        if let Some(len) = self.core.declared_len {
            if len > max_bytes as u64 {
                self.abort();
                return false;
            }
        }
        let now = Instant::now();
        let allowed_wait = req_deadline
            .saturating_duration_since(now)
            .saturating_sub(min_failover_headroom)
            .min(max_wait);
        let deadline = now + allowed_wait;
        let mut seen: usize = 0;
        loop {
            let rem = deadline.saturating_duration_since(Instant::now());
            match self.next_body_chunk(rem, deadline).await {
                Ok(None) => return true,
                Ok(Some(chunk)) => {
                    seen = seen.saturating_add(chunk.len());
                    if seen > max_bytes {
                        self.abort();
                        return false;
                    }
                }
                Err(_) => {
                    self.abort();
                    return false;
                }
            }
        }
    }

    /// Abort: close the socket (e.g. client went away mid-stream). Never pooled.
    pub fn abort(mut self) {
        self.conn = None;
    }
}

// ---------------------------------------------------------------------------------------------
// Lightweight bounded GET for health / model probes
// ---------------------------------------------------------------------------------------------

#[derive(Debug)]
pub struct BoundedResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

fn kind_of(e: ReadError) -> ReadErrorKind {
    match e {
        ReadError::Timeout | ReadError::TotalTimeout => ReadErrorKind::Timeout,
        ReadError::Disconnected | ReadError::Truncated => ReadErrorKind::Disconnected,
        ReadError::Io(e) => ReadErrorKind::Io(e),
        _ => ReadErrorKind::Bad,
    }
}

/// `GET {url}{path}` on a dedicated socket (no pool, never follows redirects). One shared
/// absolute `deadline = Instant::now() + timeout` bounds connect, write, response head, and body
/// together; the body is read strictly bounded by `max_bytes`.
pub async fn get_bounded(
    url: &str,
    path: &str,
    auth_header: Option<&str>,
    timeout: Duration,
    max_bytes: usize,
) -> Result<BoundedResponse, GetError> {
    let (hostport, host) = split_url(url).ok_or(GetError::BadUrl)?;
    let deadline = Instant::now() + timeout;
    let rem = || deadline.saturating_duration_since(Instant::now());
    let connect_budget = rem();
    if connect_budget.is_zero() {
        return Err(GetError::ConnectTimeout);
    }
    let mut stream = match tokio::time::timeout(connect_budget, TcpStream::connect(hostport.as_str())).await {
        Err(_) => return Err(GetError::ConnectTimeout),
        Ok(Err(e)) => return Err(GetError::ConnectFailed(e)),
        Ok(Ok(s)) => s,
    };
    let _ = stream.set_nodelay(true);
    let mut hdrs: Vec<(String, String)> = vec![("Accept".into(), "application/json".into())];
    if let Some(a) = auth_header {
        hdrs.push(("Authorization".into(), a.to_string()));
    }
    let head = build_request_head("GET", path, &host, &hdrs, None, true).map_err(|_| GetError::BadUrl)?;
    let write_budget = rem();
    if write_budget.is_zero() {
        return Err(GetError::Read(ReadErrorKind::Timeout));
    }
    match tokio::time::timeout(write_budget, stream.write_all(&head)).await {
        Err(_) => return Err(GetError::Read(ReadErrorKind::Timeout)),
        Ok(Err(e)) => return Err(GetError::Send(e)),
        Ok(Ok(())) => {}
    }
    let mut core = RespCore::read_head(&mut stream, timeout, deadline).await.map_err(|e| GetError::Read(kind_of(e)))?;
    if let Body::Length(n) = core.body {
        if n > max_bytes as u64 {
            return Err(GetError::TooLarge);
        }
    }
    let mut body: Vec<u8> = Vec::new();
    while let Some(chunk) = core.next_chunk(&mut stream, timeout, deadline).await.map_err(|e| GetError::Read(kind_of(e)))? {
        if Instant::now() > deadline {
            return Err(GetError::Read(ReadErrorKind::Timeout));
        }
        if body.len() + chunk.len() > max_bytes {
            return Err(GetError::TooLarge);
        }
        body.extend_from_slice(&chunk);
    }
    if Instant::now() > deadline {
        return Err(GetError::Read(ReadErrorKind::Timeout));
    }
    Ok(BoundedResponse { status: core.status, body })
}

#[derive(Debug, Clone)]
pub struct V2HandshakeResponse {
    pub status: u16,
    pub is_keep_alive: bool,
    pub worker_instance_header: Option<String>,
    pub body: Vec<u8>,
}

/// Execute a bounded 1-handshake `GET /health/load` (`X-DS-Handshake: 1`, `Connection: keep-alive`)
/// directly on an existing `PooledConn` TCP socket so the router can verify live `v2` capability
/// and `worker_instance_id` on the EXACT socket before sending a `v2`-dependent `POST` (Rev 66 §1.2).
pub async fn perform_v2_handshake_on_conn(
    conn: &mut PooledConn,
    timeout: Duration,
    total_deadline: Instant,
    max_bytes: usize,
) -> Result<V2HandshakeResponse, GetError> {
    let deadline = (Instant::now() + timeout).min(total_deadline);
    if Instant::now() >= deadline {
        return Err(GetError::Read(ReadErrorKind::Timeout));
    }
    let req_bytes = format!(
        "GET /health/load HTTP/1.1\r\nHost: {}\r\nX-DS-Handshake: 1\r\nConnection: keep-alive\r\n\r\n",
        conn.host_header()
    );
    let rem = deadline.saturating_duration_since(Instant::now());
    match tokio::time::timeout(rem, conn.stream_mut().write_all(req_bytes.as_bytes())).await {
        Err(_) => return Err(GetError::Read(ReadErrorKind::Timeout)),
        Ok(Err(e)) => return Err(GetError::Send(e)),
        Ok(Ok(())) => {}
    }
    let mut core = RespCore::read_head(conn.stream_mut(), timeout, deadline)
        .await
        .map_err(|e| GetError::Read(kind_of(e)))?;
    if let Body::Length(n) = core.body {
        if n > max_bytes as u64 {
            return Err(GetError::TooLarge);
        }
    }
    let mut body: Vec<u8> = Vec::new();
    while let Some(chunk) = core
        .next_chunk(conn.stream_mut(), timeout, deadline)
        .await
        .map_err(|e| GetError::Read(kind_of(e)))?
    {
        if Instant::now() > deadline {
            return Err(GetError::Read(ReadErrorKind::Timeout));
        }
        if body.len() + chunk.len() > max_bytes {
            return Err(GetError::TooLarge);
        }
        body.extend_from_slice(&chunk);
    }
    let has_keep_alive = has_token(header_get(&core.headers, "connection"), "keep-alive");
    let is_keep_alive = core.reusable && has_keep_alive && core.finished && core.buf.is_empty();
    let worker_instance_header = header_get(&core.headers, "x-ds-worker-instance")
        .next()
        .and_then(|b| std::str::from_utf8(b).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    Ok(V2HandshakeResponse {
        status: core.status,
        is_keep_alive,
        worker_instance_header,
        body,
    })
}

/// Standalone bounded `GET /health/load` with `X-DS-Handshake: 1` + `Connection: keep-alive`
/// on a fresh TCP socket (closed immediately afterwards without `POST`) for background v2
/// transport verification & veto clearance (Rev 66 §1.2).
pub async fn get_bounded_v2_handshake(
    url: &str,
    timeout: Duration,
    max_bytes: usize,
) -> Result<V2HandshakeResponse, GetError> {
    let (hostport, host) = split_url(url).ok_or(GetError::BadUrl)?;
    let deadline = Instant::now() + timeout;
    let mut stream = match tokio::time::timeout(timeout, TcpStream::connect(hostport.as_str())).await {
        Err(_) => return Err(GetError::ConnectTimeout),
        Ok(Err(e)) => return Err(GetError::ConnectFailed(e)),
        Ok(Ok(s)) => s,
    };
    let _ = stream.set_nodelay(true);
    let req_bytes = format!(
        "GET /health/load HTTP/1.1\r\nHost: {host}\r\nX-DS-Handshake: 1\r\nConnection: keep-alive\r\n\r\n"
    );
    let write_budget = deadline.saturating_duration_since(Instant::now());
    if write_budget.is_zero() {
        return Err(GetError::Read(ReadErrorKind::Timeout));
    }
    match tokio::time::timeout(write_budget, stream.write_all(req_bytes.as_bytes())).await {
        Err(_) => return Err(GetError::Read(ReadErrorKind::Timeout)),
        Ok(Err(e)) => return Err(GetError::Send(e)),
        Ok(Ok(())) => {}
    }
    let mut core = RespCore::read_head(&mut stream, timeout, deadline)
        .await
        .map_err(|e| GetError::Read(kind_of(e)))?;
    if let Body::Length(n) = core.body {
        if n > max_bytes as u64 {
            return Err(GetError::TooLarge);
        }
    }
    let mut body: Vec<u8> = Vec::new();
    while let Some(chunk) = core
        .next_chunk(&mut stream, timeout, deadline)
        .await
        .map_err(|e| GetError::Read(kind_of(e)))?
    {
        if Instant::now() > deadline {
            return Err(GetError::Read(ReadErrorKind::Timeout));
        }
        if body.len() + chunk.len() > max_bytes {
            return Err(GetError::TooLarge);
        }
        body.extend_from_slice(&chunk);
    }
    let has_keep_alive = has_token(header_get(&core.headers, "connection"), "keep-alive");
    let is_keep_alive = core.reusable && has_keep_alive && core.finished && core.buf.is_empty();
    let worker_instance_header = header_get(&core.headers, "x-ds-worker-instance")
        .next()
        .and_then(|b| std::str::from_utf8(b).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    Ok(V2HandshakeResponse {
        status: core.status,
        is_keep_alive,
        worker_instance_header,
        body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::{BodyLease, ByteBudget, ChunkedBody};
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::net::{TcpListener, TcpSocket};

    #[derive(Clone)]
    enum Mode {
        /// Read full request, answer 200 with `Content-Length`, keep-alive.
        Echo,
        /// Read full request, wait, answer.
        Slow(Duration),
        /// Read full request, then send the raw pieces (with delays) and optionally close.
        Raw(Vec<(Duration, Vec<u8>)>, bool),
        /// Read the request head + `n` body bytes, then stop reading forever (upload stalls).
        StallAfter(usize),
        /// Never read at all.
        NoRead,
        /// Read ONLY the request head, immediately answer with `reply` (a final response), then keep the socket
        /// open for `hold` without reading the body (`close == false`), or close at once with the body unread
        /// (`close == true`, the kernel answers further client data with RST).
        EarlyFinal { reply: Vec<u8>, hold: Duration, close: bool },
        /// Read ONLY the request head, answer `head` (a final response HEAD with a `Content-Length`), then keep
        /// reading the request until the client's write half is closed (TCP FIN); only AFTER that EOF write `body`
        /// and close. A client that never half-closes deadlocks against this peer.
        EarlyHeadWaitEof { head: Vec<u8>, body: Vec<u8> },
    }

    struct Srv {
        url: String,
        accepted: Arc<AtomicUsize>,
        requests: Arc<AtomicUsize>,
        closed: Arc<AtomicUsize>,
        body_bytes: Arc<AtomicUsize>,
        /// request-EOF observed by an `EarlyHeadWaitEof` peer
        eof_seen: Arc<AtomicUsize>,
    }

    async fn read_request(s: &mut TcpStream, buf: &mut Vec<u8>) -> Option<usize> {
        loop {
            if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&buf[..p]).to_ascii_lowercase();
                let cl: usize = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0)))
                    .unwrap_or(0);
                let need = p + 4 + cl;
                while buf.len() < need {
                    let mut tmp = vec![0u8; 65536];
                    let n = s.read(&mut tmp).await.ok()?;
                    if n == 0 {
                        return None;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                buf.drain(..need);
                return Some(cl);
            }
            let mut tmp = vec![0u8; 65536];
            let n = s.read(&mut tmp).await.ok()?;
            if n == 0 {
                return None;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
    }

    async fn spawn_srv(mode: Mode) -> Srv {
        let sock = TcpSocket::new_v4().unwrap();
        if matches!(mode, Mode::StallAfter(_) | Mode::NoRead | Mode::EarlyFinal { .. } | Mode::EarlyHeadWaitEof { .. }) {
            sock.set_recv_buffer_size(4096).unwrap();
        }
        sock.bind("127.0.0.1:0".parse::<SocketAddr>().unwrap()).unwrap();
        let listener: TcpListener = sock.listen(64).unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = Srv {
            url: format!("http://{addr}"),
            accepted: Arc::new(AtomicUsize::new(0)),
            requests: Arc::new(AtomicUsize::new(0)),
            closed: Arc::new(AtomicUsize::new(0)),
            body_bytes: Arc::new(AtomicUsize::new(0)),
            eof_seen: Arc::new(AtomicUsize::new(0)),
        };
        let eof_seen = srv.eof_seen.clone();
        let (acc, req, clo, bb) = (srv.accepted.clone(), srv.requests.clone(), srv.closed.clone(), srv.body_bytes.clone());
        tokio::spawn(async move {
            let mut held: Vec<TcpStream> = Vec::new();
            loop {
                let Ok((mut s, _)) = listener.accept().await else { return };
                acc.fetch_add(1, Ordering::SeqCst);
                let mode = mode.clone();
                let (req, clo, bb) = (req.clone(), clo.clone(), bb.clone());
                let eof_seen = eof_seen.clone();
                if matches!(mode, Mode::NoRead) {
                    held.push(s);
                    continue;
                }
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    if let Mode::EarlyFinal { reply, hold, close } = &mode {
                        loop {
                            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                            let mut tmp = [0u8; 4096];
                            match s.read(&mut tmp).await {
                                Ok(0) | Err(_) => {
                                    clo.fetch_add(1, Ordering::SeqCst);
                                    return;
                                }
                                Ok(k) => buf.extend_from_slice(&tmp[..k]),
                            }
                        }
                        req.fetch_add(1, Ordering::SeqCst);
                        let _ = s.write_all(reply).await;
                        let _ = s.flush().await;
                        if *close {
                            clo.fetch_add(1, Ordering::SeqCst);
                            return;
                        }
                        tokio::time::sleep(*hold).await;
                        return;
                    }
                    if let Mode::EarlyHeadWaitEof { head, body } = &mode {
                        loop {
                            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                            let mut tmp = [0u8; 4096];
                            match s.read(&mut tmp).await {
                                Ok(0) | Err(_) => {
                                    clo.fetch_add(1, Ordering::SeqCst);
                                    return;
                                }
                                Ok(k) => buf.extend_from_slice(&tmp[..k]),
                            }
                        }
                        req.fetch_add(1, Ordering::SeqCst);
                        let _ = s.write_all(head).await;
                        let _ = s.flush().await;
                        // drain whatever is left of the upload and wait for the client's write-half EOF
                        let eof = tokio::time::timeout(Duration::from_secs(8), async {
                            let mut tmp = vec![0u8; 65536];
                            loop {
                                match s.read(&mut tmp).await {
                                    Ok(0) => return true,
                                    Ok(_) => {}
                                    Err(_) => return false,
                                }
                            }
                        })
                        .await;
                        if matches!(eof, Ok(true)) {
                            eof_seen.fetch_add(1, Ordering::SeqCst);
                        }
                        let _ = s.write_all(body).await;
                        let _ = s.shutdown().await;
                        clo.fetch_add(1, Ordering::SeqCst);
                        return;
                    }
                    if let Mode::StallAfter(n) = mode {
                        // read head
                        loop {
                            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                            let mut tmp = [0u8; 4096];
                            match s.read(&mut tmp).await {
                                Ok(0) | Err(_) => {
                                    clo.fetch_add(1, Ordering::SeqCst);
                                    return;
                                }
                                Ok(k) => buf.extend_from_slice(&tmp[..k]),
                            }
                        }
                        let p = buf.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
                        while buf.len() < p + n {
                            let mut tmp = [0u8; 4096];
                            match s.read(&mut tmp).await {
                                Ok(0) | Err(_) => return,
                                Ok(k) => buf.extend_from_slice(&tmp[..k]),
                            }
                        }
                        // stall: hold the socket open without reading
                        tokio::time::sleep(Duration::from_secs(120)).await;
                        return;
                    }
                    loop {
                        let Some(cl) = read_request(&mut s, &mut buf).await else {
                            clo.fetch_add(1, Ordering::SeqCst);
                            return;
                        };
                        req.fetch_add(1, Ordering::SeqCst);
                        bb.fetch_add(cl, Ordering::SeqCst);
                        match &mode {
                            Mode::Echo => {
                                let body = b"srv-ok";
                                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: text/plain\r\n\r\n", body.len());
                                let _ = s.write_all(head.as_bytes()).await;
                                let _ = s.write_all(body).await;
                            }
                            Mode::Slow(d) => {
                                tokio::time::sleep(*d).await;
                                let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok").await;
                            }
                            Mode::Raw(pieces, close) => {
                                for (d, bytes) in pieces {
                                    tokio::time::sleep(*d).await;
                                    let _ = s.write_all(bytes).await;
                                    let _ = s.flush().await;
                                }
                                if *close {
                                    clo.fetch_add(1, Ordering::SeqCst);
                                    return;
                                }
                            }
                            _ => unreachable!(),
                        }
                    }
                });
            }
        });
        srv
    }

    fn reply_413() -> Vec<u8> {
        let body = br#"{"error":"payload too large"}"#;
        let mut v = format!(
            "HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        v.extend_from_slice(body);
        v
    }

    fn far(secs: u64) -> Instant {
        Instant::now() + Duration::from_secs(secs)
    }

    /// Exchange through an always-admitting gate.
    #[allow(clippy::too_many_arguments)]
    async fn exchange(
        c: PooledConn,
        pool: &UpstreamPool,
        validator: Option<ValidFn>,
        method: &str,
        path: &str,
        headers: &[(String, String)],
        lease: Arc<BodyLease>,
        write_to: Duration,
        upload_to: Duration,
        header_to: Duration,
        deadline: Instant,
    ) -> Result<UpstreamResponse, ExchangeError> {
        exchange_request(
            c,
            pool.clone(),
            validator,
            ExchangeParams {
                method,
                path,
                headers,
                upload_write_timeout: write_to,
                upload_total_timeout: upload_to,
                header_timeout: header_to,
                total_deadline: deadline,
            },
            lease,
            &AlwaysAdmit,
        )
        .await
    }

    fn lease_of(budget: &ByteBudget, chunks: Vec<Bytes>) -> Arc<BodyLease> {
        let body = ChunkedBody::from_chunks(chunks);
        let g = budget.try_acquire(body.len(), "c").unwrap();
        Arc::new(BodyLease::new(body, g))
    }

    fn big_chunks(total: usize) -> Vec<Bytes> {
        let one = Bytes::from(vec![b'x'; 64 * 1024]);
        (0..total / (64 * 1024)).map(|_| one.clone()).collect()
    }

    const T: Duration = Duration::from_millis(500);

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[tokio::test]
    async fn pooled_socket_has_keepalive_and_reuse_does_not_recount_setup() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let key = PoolKey::new(1, format!("http://{}", listener.local_addr().unwrap()));
        let pool = UpstreamPool::new(1);
        let mut conn = pool.acquire(&key, T, T).await.unwrap();
        let sock = SockRef::from(&*conn.stream_mut());
        assert!(sock.keepalive().unwrap());
        assert_eq!(sock.tcp_keepalive_time().unwrap(), Duration::from_secs(15));
        assert_eq!(sock.tcp_keepalive_interval().unwrap(), Duration::from_secs(5));
        assert_eq!(sock.tcp_keepalive_retries().unwrap(), 3);
        #[cfg(target_os = "linux")]
        assert_eq!(sock.tcp_user_timeout().unwrap(), Some(Duration::from_secs(30)));
        assert_eq!(pool.keepalive_counts(), (1, 0));

        pool.release_idle(conn, true);
        let mut reused = pool.acquire(&key, T, T).await.unwrap();
        assert!(SockRef::from(&*reused.stream_mut()).keepalive().unwrap());
        assert_eq!(pool.keepalive_counts(), (1, 0));
    }

    async fn wait_until(what: &str, mut f: impl FnMut() -> bool) {
        let t0 = Instant::now();
        while !f() {
            assert!(t0.elapsed() < Duration::from_secs(10), "timeout waiting for {what}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Wait until `c == n`, then make sure it stays there (accept counters are updated asynchronously).
    async fn settle_eq(what: &str, c: &Arc<AtomicUsize>, n: usize) {
        wait_until(what, || c.load(Ordering::SeqCst) == n).await;
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(c.load(Ordering::SeqCst), n, "{what} (must stay)");
    }

    // ---------------------------------------------------------------------------------------
    // Pool capacity / identity
    // ---------------------------------------------------------------------------------------

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn pool_capacity_two_reuse_evict_wait_saturate() {
        let (a, b, c) = (spawn_srv(Mode::Echo).await, spawn_srv(Mode::Echo).await, spawn_srv(Mode::Echo).await);
        let pool = UpstreamPool::new(2);
        let (ka, kb, kc) = (PoolKey::new(1, a.url.clone()), PoolKey::new(2, b.url.clone()), PoolKey::new(3, c.url.clone()));

        // two A connections, then both idle: pool is FULL of idle sockets
        let c1 = pool.acquire(&ka, T, T).await.unwrap();
        let c2 = pool.acquire(&ka, T, T).await.unwrap();
        assert_eq!(pool.total_sockets(), 2);
        pool.release_idle(c1, true);
        pool.release_idle(c2, true);
        assert_eq!((pool.idle_count(), pool.total_sockets()), (2, 2));

        // same key: reuse succeeds although all permits are held by idle sockets (no 503)
        let c3 = pool.acquire(&ka, T, T).await.unwrap();
        assert_eq!(pool.total_sockets(), 2);
        settle_eq("A reused, no new TCP connect", &a.accepted, 2).await;
        pool.release_idle(c3, true);

        // new key: evicts the other key's idle connection, never exceeds the cap
        let cb = pool.acquire(&kb, T, T).await.unwrap();
        assert_eq!(pool.total_sockets(), 2);
        assert_eq!(pool.idle_for(&ka), 1);
        settle_eq("B connected once", &b.accepted, 1).await;
        wait_until("evicted socket closed", || a.closed.load(Ordering::SeqCst) == 1).await;

        // both in use
        let ca = pool.acquire(&ka, T, T).await.unwrap();
        assert_eq!((pool.in_use_count(), pool.idle_count(), pool.total_sockets()), (2, 0, 2));

        // saturated: 503 path, never penalises the worker and never connects
        let t0 = Instant::now();
        let r = pool.acquire(&kc, Duration::from_millis(150), T).await;
        assert!(matches!(r, Err(AcquireError::PoolSaturated)), "{r:?}");
        assert!(t0.elapsed() >= Duration::from_millis(140) && t0.elapsed() < Duration::from_millis(900));
        settle_eq("C never dialled while saturated", &c.accepted, 0).await;
        assert_eq!(pool.total_sockets(), 2);

        // waiter for another key is woken when a connection returns to idle (evict-then-connect)
        let (p2, kc2) = (pool.clone(), kc.clone());
        let waiter = tokio::spawn(async move { p2.acquire(&kc2, Duration::from_secs(5), Duration::from_secs(1)).await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!waiter.is_finished());
        pool.release_idle(ca, true);
        let cc = waiter.await.unwrap().expect("woken by pool_changed");
        assert_eq!(pool.total_sockets(), 2);
        settle_eq("C dialled once", &c.accepted, 1).await;
        assert_eq!(pool.idle_for(&ka), 0);

        // waiter for the SAME key as a returning connection reuses it (no connect)
        let (p3, kb3) = (pool.clone(), kb.clone());
        let waiter2 = tokio::spawn(async move { p3.acquire(&kb3, Duration::from_secs(5), Duration::from_secs(1)).await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!waiter2.is_finished());
        pool.release_idle(cb, true);
        let cb2 = waiter2.await.unwrap().unwrap();
        settle_eq("same-key waiter reuses the returned socket", &b.accepted, 1).await;
        assert_eq!(pool.total_sockets(), 2);

        // waiter woken by a plain permit release (connection dropped / closed)
        let (p4, ka4) = (pool.clone(), ka.clone());
        let waiter3 = tokio::spawn(async move { p4.acquire(&ka4, Duration::from_secs(5), Duration::from_secs(1)).await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!waiter3.is_finished());
        drop(cc);
        let ca2 = waiter3.await.unwrap().unwrap();
        settle_eq("A dialled third time", &a.accepted, 3).await;
        assert!(pool.total_sockets() <= 2);

        drop((cb2, ca2));
        wait_until("all released", || pool.total_sockets() == 0).await;
        assert_eq!(pool.idle_count(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn same_id_new_url_or_gen_never_reuses_old_idle_connection() {
        let (old, new) = (spawn_srv(Mode::Echo).await, spawn_srv(Mode::Echo).await);
        let pool = UpstreamPool::new(8);
        let budget = ByteBudget::new(1 << 20, 1 << 20);
        let k_old = PoolKey::new(1, old.url.clone());
        let c = pool.acquire(&k_old, T, T).await.unwrap();
        pool.release_idle(c, true);
        assert_eq!(pool.idle_for(&k_old), 1);

        // same worker id re-registered with a different URL => new reg_gen + new URL: must dial the new backend
        let k_new = PoolKey::new(2, new.url.clone());
        let c = pool.acquire(&k_new, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{\"x\":1}")]);
        let mut resp = exchange(c, &pool, None, "POST", "/v1/chat/completions", &[], lease, T, T, T, far(5)).await.unwrap();
        while resp.next_body_chunk(T, far(5)).await.unwrap().is_some() {}
        assert_eq!(old.requests.load(Ordering::SeqCst), 0, "old backend received ZERO requests");
        assert_eq!(new.requests.load(Ordering::SeqCst), 1);

        // same URL, different reg_gen (remove + re-add): old idle socket is NOT reused either
        let k_gen2 = PoolKey::new(2, old.url.clone());
        let c = pool.acquire(&k_gen2, T, T).await.unwrap();
        settle_eq("fresh TCP connection, not the gen-1 idle one", &old.accepted, 2).await;
        drop(c);

        // returning a connection for a replaced worker closes it instead of pooling it
        let c = pool.acquire(&k_new, T, T).await.unwrap();
        let before = pool.idle_count();
        pool.release_idle(c, false);
        assert_eq!(pool.idle_count(), before);
        wait_until("invalid conn closed", || new.closed.load(Ordering::SeqCst) >= 1).await;

        // retain_idle purges stale generations
        assert!(pool.retain_idle(|k| k.worker_reg_gen >= 2) >= 1);
        assert_eq!(pool.idle_for(&k_old), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn connect_failures_and_timeouts_classified() {
        let pool = UpstreamPool::new(4);
        // closed port
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        drop(l);
        let r = pool.acquire(&PoolKey::new(1, url), T, Duration::from_secs(1)).await;
        assert!(matches!(r, Err(AcquireError::ConnectFailed(_))), "{r:?}");
        assert_eq!(pool.total_sockets(), 0, "permit returned after failed connect");
        let r = pool.acquire(&PoolKey::new(1, "ftp://x"), T, T).await;
        assert!(matches!(r, Err(AcquireError::BadUrl)));
        // unroutable RFC 5737 TEST-NET-2 address -> ConnectTimeout (or ConnectFailed if rejected immediately)
        let r = pool.acquire(&PoolKey::new(1, "http://198.51.100.1:81"), T, Duration::from_millis(150)).await;
        assert!(matches!(r, Err(AcquireError::ConnectTimeout) | Err(AcquireError::ConnectFailed(_))), "{r:?}");
        assert_eq!(pool.total_sockets(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn stale_idle_connection_is_detected_and_skipped() {
        let a = spawn_srv(Mode::Raw(vec![(Duration::from_millis(0), b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".to_vec())], true)).await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(1 << 20, 1 << 20);
        let ka = PoolKey::new(1, a.url.clone());
        let c = pool.acquire(&ka, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{}")]);
        let mut r = exchange(c, &pool, None, "POST", "/x", &[], lease, T, T, T, far(5)).await.unwrap();
        assert!(r.next_body_chunk(T, far(5)).await.unwrap().is_none());
        assert_eq!(pool.idle_for(&ka), 1);
        // server closes its side after the response
        wait_until("server close", || a.closed.load(Ordering::SeqCst) == 1).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        let _c2 = pool.acquire(&ka, T, T).await.unwrap();
        settle_eq("EOF'd idle socket discarded; fresh connect", &a.accepted, 2).await;
        assert_eq!(pool.total_sockets(), 1);
    }

    // ---------------------------------------------------------------------------------------
    // Upload / BodyLease lifetime
    // ---------------------------------------------------------------------------------------

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn upload_last_chunk_blocks_timeout_keeps_lease_until_timeout_then_zero() {
        // 3 small chunks the server reads, then one 32 MiB LAST chunk that can never be written
        let srv = spawn_srv(Mode::StallAfter(3 * 1024)).await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(256 << 20, 256 << 20);
        let key = PoolKey::new(1, srv.url.clone());
        let mut chunks: Vec<Bytes> = (0..3).map(|_| Bytes::from(vec![b'a'; 1024])).collect();
        chunks.push(Bytes::from(vec![b'z'; 32 * 1024 * 1024]));
        let lease = lease_of(&budget, chunks);
        let total = lease.body.len();
        assert_eq!(budget.used_bytes(), total);
        let conn = pool.acquire(&key, T, T).await.unwrap();
        let t0 = Instant::now();
        let pool_for_task = pool.clone();
        let task = tokio::spawn(async move {
            let hdrs = vec![("content-type".to_string(), "application/json".to_string())];
            let pool2 = pool_for_task;
            exchange(
                conn,
                &pool2,
                None,
                "POST",
                "/v1/chat/completions",
                &hdrs,
                lease,
                Duration::from_millis(400),
                Duration::from_secs(60),
                Duration::from_secs(60),
                far(60),
            )
            .await
            .map(|_| ())
        });
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(!task.is_finished());
        assert_eq!(budget.used_bytes(), total, "lease still held while the last chunk is blocked");
        let r = task.await.unwrap();
        assert!(matches!(r, Err(ExchangeError::Send(SendError::WriteTimeout))), "{:?}", r.err());
        assert!(t0.elapsed() >= Duration::from_millis(350));
        assert_eq!(budget.used_bytes(), 0, "lease released when the write timed out");
        assert_eq!(pool.total_sockets(), 0, "failed upload connection closed, permit freed, never pooled");
        assert_eq!(pool.idle_count(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn upload_total_timeout_and_client_cancel_release_lease() {
        let srv = spawn_srv(Mode::NoRead).await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(256 << 20, 256 << 20);
        let key = PoolKey::new(1, srv.url.clone());
        // total upload timeout (write timeout is generous)
        let lease = lease_of(&budget, big_chunks(64 << 20));
        let conn = pool.acquire(&key, T, T).await.unwrap();
        let r = exchange(conn, &pool, None, "POST", "/x", &[], lease, Duration::from_secs(30), Duration::from_millis(300), T, far(60)).await;
        assert!(matches!(r, Err(ExchangeError::Send(SendError::UploadTimeout))), "{:?}", r.err());
        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(pool.total_sockets(), 0);
        // whole-request deadline
        let lease = lease_of(&budget, big_chunks(64 << 20));
        let conn = pool.acquire(&key, T, T).await.unwrap();
        let r = exchange(conn, &pool, None, "POST", "/x", &[], lease, Duration::from_secs(30), Duration::from_secs(30), T, far(1) - Duration::from_millis(700)).await;
        assert!(matches!(r, Err(ExchangeError::Send(SendError::TotalTimeout))), "{:?}", r.err());
        assert_eq!(budget.used_bytes(), 0);
        // client cancel mid-upload: dropping the future frees the lease and the socket immediately
        let lease = lease_of(&budget, big_chunks(64 << 20));
        let total = lease.body.len();
        let conn = pool.acquire(&key, T, T).await.unwrap();
        let pool_c = pool.clone();
        let task = tokio::spawn(async move {
            exchange(conn, &pool_c, None, "POST", "/x", &[], lease, Duration::from_secs(30), Duration::from_secs(30), T, far(60)).await.map(|_| ())
        });
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(budget.used_bytes(), total);
        task.abort();
        let _ = task.await;
        assert_eq!(budget.used_bytes(), 0, "cancelled upload released the BodyLease immediately");
        assert_eq!(pool.total_sockets(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn big_upload_lease_zero_after_flush_before_response_head() {
        // H2 normal path: upload + flush finish first -> the BodyLease is released IMMEDIATELY (the engine is still
        // "prefilling" for 500 ms); the already-running head reader then completes with the same buffered state.
        let srv = spawn_srv(Mode::Slow(Duration::from_millis(500))).await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(256 << 20, 256 << 20);
        let key = PoolKey::new(1, srv.url.clone());
        let lease = lease_of(&budget, big_chunks(16 << 20));
        let total = lease.body.len();
        assert_eq!(budget.used_bytes(), total);
        let conn = pool.acquire(&key, T, T).await.unwrap();
        let t0 = Instant::now();
        let pool2 = pool.clone();
        let task = tokio::spawn(async move {
            exchange(conn, &pool2, None, "POST", "/v1/chat/completions", &[], lease, Duration::from_secs(10), Duration::from_secs(30), Duration::from_secs(10), far(60)).await
        });
        wait_until("engine read the whole upload", || srv.body_bytes.load(Ordering::SeqCst) == total).await;
        wait_until("lease released right after flush", || budget.used_bytes() == 0).await;
        assert!(!task.is_finished(), "response head still pending (prefill): the release did not wait for it");
        let mut resp = task.await.unwrap().unwrap();
        assert!(t0.elapsed() >= Duration::from_millis(300), "server delayed the head");
        assert_eq!(resp.status, 200);
        assert!(resp.is_reusable(), "normal path keeps keep-alive");
        assert_eq!(budget.used_bytes(), 0);
        while resp.next_body_chunk(T, far(5)).await.unwrap().is_some() {}
        assert_eq!(pool.idle_count(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn request_head_validation_blocks_injection() {
        let budget = ByteBudget::new(1 << 20, 1 << 20);
        let srv = spawn_srv(Mode::Echo).await;
        let pool = UpstreamPool::new(2);
        let key = PoolKey::new(1, srv.url.clone());
        for (m, p, h) in [
            ("PO ST", "/x", ("a", "b")),
            ("POST", "/x y", ("a", "b")),
            ("POST", "/x\r\nHost: evil", ("a", "b")),
            ("POST", "/x", ("a", "b\r\nX-Evil: 1")),
            ("POST", "/x", ("a b", "c")),
            ("POST", "x", ("a", "b")),
        ] {
            let c = pool.acquire(&key, T, T).await.unwrap();
            let lease = lease_of(&budget, vec![Bytes::from_static(b"{}")]);
            let r = exchange(c, &pool, None, m, p, &[(h.0.to_string(), h.1.to_string())], lease, T, T, T, far(5)).await;
            assert!(matches!(r, Err(ExchangeError::Send(SendError::BadRequest(_)))), "{m} {p} {h:?}");
        }
        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(srv.requests.load(Ordering::SeqCst), 0);
        // framing headers supplied by the caller are ignored (router owns Host / Content-Length)
        let c = pool.acquire(&key, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{\"k\":1}")]);
        let mut resp = exchange(
            c,
            &pool,
            None,
            "POST",
            "/x",
            &[("Content-Length".into(), "999".into()), ("Host".into(), "evil".into()), ("Transfer-Encoding".into(), "chunked".into()), ("x-ok".into(), "1".into())],
            lease,
            T,
            T,
            T,
            far(5),
        )
        .await
        .unwrap();
        while resp.next_body_chunk(T, far(5)).await.unwrap().is_some() {}
        assert_eq!(srv.body_bytes.load(Ordering::SeqCst), 7);
    }

    // ---------------------------------------------------------------------------------------
    // Response reader
    // ---------------------------------------------------------------------------------------

    async fn core_collect(wire: Vec<u8>, piece: usize) -> Result<(RespCore, Vec<u8>), ReadError> {
        let (mut w, mut r) = tokio::io::duplex(64);
        let writer = tokio::spawn(async move {
            for c in wire.chunks(piece) {
                if w.write_all(c).await.is_err() {
                    return;
                }
                tokio::task::yield_now().await;
            }
        });
        let mut core = RespCore::read_head(&mut r, Duration::from_secs(2), far(10)).await?;
        let mut body = Vec::new();
        while let Some(b) = core.next_chunk(&mut r, Duration::from_secs(2), far(10)).await? {
            body.extend_from_slice(&b);
        }
        let _ = writer.await;
        Ok((core, body))
    }

    #[tokio::test]
    async fn response_framing_every_split() {
        let cl = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\ncontent-length: 11\r\n\r\nhello world".to_vec();
        let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\nX-Trail: 1\r\n\r\n".to_vec();
        let until_close = b"HTTP/1.1 200 OK\r\n\r\nhello world".to_vec();
        for piece in [1usize, 2, 3, 7, 64, 4096] {
            let (c, b) = core_collect(cl.clone(), piece).await.unwrap();
            assert_eq!((c.status, &b[..], c.reusable, c.finished), (200, &b"hello world"[..], true, true), "cl piece={piece}");
            let (c, b) = core_collect(chunked.clone(), piece).await.unwrap();
            assert_eq!((&b[..], c.reusable, c.buf.len()), (&b"hello world"[..], true, 0), "chunked piece={piece}");
            let (c, b) = core_collect(until_close.clone(), piece).await.unwrap();
            assert_eq!((&b[..], c.reusable), (&b"hello world"[..], false), "until-close piece={piece}");
        }
        // interim 100 skipped, 204 has no body, Connection: close / HTTP/1.0 never reusable
        let (c, b) = core_collect(b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok".to_vec(), 5).await.unwrap();
        assert_eq!((c.status, &b[..]), (200, &b"ok"[..]));
        let (c, b) = core_collect(b"HTTP/1.1 204 No Content\r\nContent-Length: 5\r\n\r\n".to_vec(), 5).await.unwrap();
        assert_eq!((c.status, b.len(), c.reusable), (204, 0, true));
        let (c, _) = core_collect(b"HTTP/1.1 200 OK\r\nConnection: Keep-Alive, Close\r\nContent-Length: 0\r\n\r\n".to_vec(), 9).await.unwrap();
        assert!(!c.reusable);
        let (c, _) = core_collect(b"HTTP/1.0 200 OK\r\nContent-Length: 0\r\n\r\n".to_vec(), 9).await.unwrap();
        assert!(!c.reusable);
        // TE + CL together: framed as chunked but never reused
        let (c, b) = core_collect(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\n\r\n".to_vec(), 4).await.unwrap();
        assert_eq!((&b[..], c.reusable), (&b"ok"[..], false));
        // extra pipelined garbage after the body => leftover => finish() will not pool it
        let (c, _) = core_collect(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nokGARBAGE".to_vec(), 64).await.unwrap();
        assert!(!c.buf.is_empty());
    }

    #[tokio::test]
    async fn response_framing_errors() {
        assert!(matches!(core_collect(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc".to_vec(), 8).await, Err(ReadError::Truncated)));
        assert!(matches!(core_collect(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nab".to_vec(), 8).await, Err(ReadError::Truncated)));
        assert!(matches!(core_collect(b"HTTP/1.1 200 OK\r\nCont".to_vec(), 8).await, Err(ReadError::Disconnected)));
        assert!(matches!(core_collect(b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab".to_vec(), 8).await, Err(ReadError::BadResponse(_))));
        assert!(matches!(core_collect(b"HTTP/1.1 200 OK\r\nContent-Length: -1\r\n\r\n".to_vec(), 8).await, Err(ReadError::BadResponse(_))));
        assert!(matches!(core_collect(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n".to_vec(), 8).await, Err(ReadError::BadResponse(_))));
        assert!(matches!(core_collect(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nokXX".to_vec(), 8).await, Err(ReadError::BadResponse(_))));
        assert!(matches!(core_collect(b"garbage\r\n\r\n".to_vec(), 8).await, Err(ReadError::BadResponse(_))));
        assert!(matches!(core_collect(b"HTTP/1.1 101 Switching\r\n\r\n".to_vec(), 8).await, Err(ReadError::BadResponse(_))));
        // head > 64 KiB
        let mut big = b"HTTP/1.1 200 OK\r\n".to_vec();
        for i in 0..4000 {
            big.extend_from_slice(format!("X-H{}: {}\r\n", i % 100, "v".repeat(40)).as_bytes());
        }
        big.extend_from_slice(b"\r\n");
        assert!(matches!(core_collect(big, 4096).await, Err(ReadError::HeadTooLarge)));
        // one huge single header value > 64 KiB
        let mut big = b"HTTP/1.1 200 OK\r\nX: ".to_vec();
        big.extend(std::iter::repeat(b'a').take(70_000));
        big.extend_from_slice(b"\r\n\r\n");
        assert!(matches!(core_collect(big, 4096).await, Err(ReadError::HeadTooLarge)));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sse_chunked_zero_buffer_passthrough_and_timeouts() {
        let head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        let ev1 = b"d\r\ndata: first\n\n\r\n".to_vec();
        let ev2 = b"e\r\ndata: second\n\n\r\n".to_vec();
        let srv = spawn_srv(Mode::Raw(
            vec![
                (Duration::from_millis(0), [head.clone(), ev1.clone()].concat()),
                (Duration::from_millis(400), ev2.clone()),
                (Duration::from_millis(0), b"0\r\n\r\n".to_vec()),
            ],
            false,
        ))
        .await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(1 << 20, 1 << 20);
        let key = PoolKey::new(1, srv.url.clone());
        let c = pool.acquire(&key, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{}")]);
        let t0 = Instant::now();
        let mut resp = exchange(c, &pool, None, "POST", "/x", &[], lease, T, T, Duration::from_secs(5), far(10)).await.unwrap();
        assert!(resp.is_chunked());
        let first = resp.next_body_chunk(Duration::from_secs(5), far(10)).await.unwrap().unwrap();
        assert_eq!(&first[..], b"data: first\n\n");
        assert!(t0.elapsed() < Duration::from_millis(300), "first SSE event delivered without waiting for the next");
        let second = resp.next_body_chunk(Duration::from_secs(5), far(10)).await.unwrap().unwrap();
        assert_eq!(&second[..], b"data: second\n\n");
        assert!(t0.elapsed() >= Duration::from_millis(350));
        assert!(resp.next_body_chunk(Duration::from_secs(5), far(10)).await.unwrap().is_none());
        assert_eq!(pool.idle_count(), 1, "clean EOF of a reusable response returns the connection");

        // sock_read_timeout while waiting for the next SSE chunk: connection closed, nothing pooled
        let srv2 = spawn_srv(Mode::Raw(vec![(Duration::from_millis(0), [head.clone(), ev1.clone()].concat()), (Duration::from_secs(30), ev2.clone())], false)).await;
        let key2 = PoolKey::new(2, srv2.url.clone());
        let c = pool.acquire(&key2, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{}")]);
        let mut resp = exchange(c, &pool, None, "POST", "/x", &[], lease, T, T, Duration::from_millis(200), far(10)).await.unwrap();
        assert!(resp.next_body_chunk(Duration::from_millis(200), far(10)).await.unwrap().is_some());
        let r = resp.next_body_chunk(Duration::from_millis(200), far(10)).await;
        assert!(matches!(r, Err(ReadError::Timeout)), "{r:?}");
        assert_eq!(pool.idle_for(&key2), 0);
        drop(resp);
        wait_until("srv2 conn freed", || pool.total_sockets() == 1).await;

        // response head timeout (server never answers) and total deadline
        let srv3 = spawn_srv(Mode::Slow(Duration::from_secs(30))).await;
        let key3 = PoolKey::new(3, srv3.url.clone());
        let c = pool.acquire(&key3, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{}")]);
        let r = exchange(c, &pool, None, "POST", "/x", &[], lease, T, T, Duration::from_millis(200), far(10)).await;
        assert!(matches!(r, Err(ExchangeError::Read(ReadError::Timeout))), "{:?}", r.err());
        let c = pool.acquire(&key3, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{}")]);
        let r = exchange(c, &pool, None, "POST", "/x", &[], lease, T, T, Duration::from_secs(30), Instant::now() + Duration::from_millis(200)).await;
        assert!(matches!(r, Err(ExchangeError::Read(ReadError::TotalTimeout))), "{:?}", r.err());
        assert_eq!(budget.used_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn keepalive_reuse_validator_and_connection_close() {
        let srv = spawn_srv(Mode::Echo).await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(1 << 20, 1 << 20);
        let key = PoolKey::new(7, srv.url.clone());
        let valid: ValidFn = Arc::new(|k: &PoolKey| k.worker_reg_gen == 7);
        for i in 0..3 {
            let c = pool.acquire(&key, T, T).await.unwrap();
            let lease = lease_of(&budget, vec![Bytes::from_static(b"{\"a\":1}")]);
            let mut r = exchange(c, &pool, Some(valid.clone()), "POST", "/v1/messages", &[], lease, T, T, T, far(5)).await.unwrap();
            assert_eq!(r.content_length(), Some(6));
            assert_eq!(r.header("Content-Type"), Some(&b"text/plain"[..]));
            let mut body = Vec::new();
            while let Some(b) = r.next_body_chunk(T, far(5)).await.unwrap() {
                body.extend_from_slice(&b);
            }
            assert_eq!(body, b"srv-ok", "iter {i}");
            assert_eq!(pool.idle_count(), 1);
        }
        settle_eq("3 requests over ONE keep-alive socket", &srv.accepted, 1).await;
        assert_eq!(srv.requests.load(Ordering::SeqCst), 3);

        // validator says the worker is gone => closed, not pooled
        let key_stale = PoolKey::new(8, srv.url.clone());
        let c = pool.acquire(&key_stale, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{}")]);
        let mut r = exchange(c, &pool, Some(valid.clone()), "POST", "/x", &[], lease, T, T, T, far(5)).await.unwrap();
        while r.next_body_chunk(T, far(5)).await.unwrap().is_some() {}
        assert_eq!(pool.idle_for(&key_stale), 0);
        assert_eq!(pool.total_sockets(), 1);

        // Connection: close response: fully read but never pooled
        let srv2 = spawn_srv(Mode::Raw(vec![(Duration::from_millis(0), b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 2\r\n\r\nok".to_vec())], true)).await;
        let k2 = PoolKey::new(1, srv2.url.clone());
        let c = pool.acquire(&k2, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{}")]);
        let mut r = exchange(c, &pool, None, "POST", "/x", &[], lease, T, T, T, far(5)).await.unwrap();
        assert!(!r.is_reusable());
        while r.next_body_chunk(T, far(5)).await.unwrap().is_some() {}
        assert_eq!(pool.idle_for(&k2), 0);
        // an incomplete body that is dropped never returns to the pool
        let srv3 = spawn_srv(Mode::Raw(vec![(Duration::from_millis(0), b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc".to_vec())], false)).await;
        let k3 = PoolKey::new(1, srv3.url.clone());
        let c = pool.acquire(&k3, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{}")]);
        let mut r = exchange(c, &pool, None, "POST", "/x", &[], lease, T, T, T, far(5)).await.unwrap();
        assert_eq!(&r.next_body_chunk(T, far(5)).await.unwrap().unwrap()[..], b"abc");
        r.abort();
        assert_eq!(pool.idle_for(&k3), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn get_bounded_probe_behaviour() {
        let ok = spawn_srv(Mode::Echo).await;
        let r = get_bounded(&ok.url, "/v1/models", Some("Bearer t"), Duration::from_secs(2), 1024).await.unwrap();
        assert_eq!((r.status, &r.body[..]), (200, &b"srv-ok"[..]));
        // body larger than max_bytes (content-length pre-check)
        let big = spawn_srv(Mode::Raw(vec![(Duration::from_millis(0), b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\n".to_vec())], false)).await;
        assert!(matches!(get_bounded(&big.url, "/x", None, Duration::from_secs(2), 1024).await, Err(GetError::TooLarge)));
        // chunked bounded accumulation
        let ch = spawn_srv(Mode::Raw(vec![(Duration::from_millis(0), [b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec(), format!("400\r\n{}\r\n400\r\n{}\r\n0\r\n\r\n", "a".repeat(1024), "b".repeat(1024)).into_bytes()].concat())], false)).await;
        assert!(matches!(get_bounded(&ch.url, "/x", None, Duration::from_secs(2), 1500).await, Err(GetError::TooLarge)));
        let r = get_bounded(&ch.url, "/x", None, Duration::from_secs(2), 4096).await.unwrap();
        assert_eq!(r.body.len(), 2048);
        // redirects are never followed; status is returned as-is
        let rd = spawn_srv(Mode::Raw(vec![(Duration::from_millis(0), b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/\r\nContent-Length: 0\r\n\r\n".to_vec())], false)).await;
        assert_eq!(get_bounded(&rd.url, "/x", None, Duration::from_secs(2), 1024).await.unwrap().status, 302);
        // slow server => timeout
        let slow = spawn_srv(Mode::Slow(Duration::from_secs(30))).await;
        let t0 = Instant::now();
        assert!(matches!(get_bounded(&slow.url, "/x", None, Duration::from_millis(250), 1024).await, Err(GetError::Read(ReadErrorKind::Timeout))));
        assert!(t0.elapsed() < Duration::from_secs(2));
        // refused
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        drop(l);
        assert!(matches!(get_bounded(&url, "/x", None, Duration::from_secs(1), 10).await, Err(GetError::ConnectFailed(_))));
        assert!(matches!(get_bounded("https://x", "/x", None, Duration::from_secs(1), 10).await, Err(GetError::BadUrl)));
    }

    #[test]
    fn url_splitting_and_pool_limits() {
        assert_eq!(split_url("http://198.51.100.1:8000"), Some(("198.51.100.1:8000".into(), "198.51.100.1:8000".into())));
        assert_eq!(split_url("http://host"), Some(("host:80".into(), "host".into())));
        assert_eq!(split_url("http://[::1]:9"), Some(("[::1]:9".into(), "[::1]:9".into())));
        assert_eq!(split_url("http://a:1/path?x"), Some(("a:1".into(), "a:1".into())));
        assert_eq!(split_url("http://u@h:1"), None);
        assert_eq!(split_url("https://h:1"), None);
        assert_eq!(split_url("http://"), None);
        assert_eq!(UpstreamPool::new(DEFAULT_MAX_CONNECTIONS).max_connections(), 256);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn full_256_pool_idle_reuse_and_eviction() {
        // 256 idle connections fill the pool: target worker still reuses; a new worker evicts; total never exceeds 256
        let a = spawn_srv(Mode::Echo).await;
        let b = spawn_srv(Mode::Echo).await;
        let pool = UpstreamPool::new(256);
        let (ka, kb) = (PoolKey::new(1, a.url.clone()), PoolKey::new(2, b.url.clone()));
        let mut conns = Vec::new();
        for _ in 0..256 {
            conns.push(pool.acquire(&ka, T, T).await.unwrap());
        }
        assert_eq!(pool.total_sockets(), 256);
        // all in use: saturated, not penalising
        assert!(matches!(pool.acquire(&kb, Duration::from_millis(100), T).await, Err(AcquireError::PoolSaturated)));
        for c in conns {
            pool.release_idle(c, true);
        }
        assert_eq!((pool.idle_count(), pool.total_sockets()), (256, 256));
        let c = pool.acquire(&ka, T, T).await.unwrap();
        settle_eq("target worker reused an idle socket", &a.accepted, 256).await;
        let cb = pool.acquire(&kb, T, T).await.unwrap();
        assert_eq!(pool.total_sockets(), 256);
        assert_eq!(pool.idle_for(&ka), 254);
        drop((c, cb));
    }

    // ---------------------------------------------------------------------------------------
    // H1: first write is atomic with the admission check
    // ---------------------------------------------------------------------------------------

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn revoked_before_first_byte_sends_zero_bytes_returns_the_lease_and_retry_works() {
        let revoked = spawn_srv(Mode::Echo).await;
        let healthy = spawn_srv(Mode::Echo).await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(1 << 20, 1 << 20);
        let conn = pool.acquire(&PoolKey::new(1, revoked.url.clone()), T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{\"k\":1}")]);
        let calls = AtomicUsize::new(0);
        let gate = FnGate(|_write: &mut dyn FnMut() -> io::Result<usize>| {
            calls.fetch_add(1, Ordering::SeqCst);
            None // the worker was force-deleted / vetoed right before the first byte
        });
        let r = exchange_request(
            conn,
            pool.clone(),
            None,
            ExchangeParams { method: "POST", path: "/x", headers: &[], upload_write_timeout: T, upload_total_timeout: T, header_timeout: T, total_deadline: far(5) },
            lease,
            &gate,
        )
        .await;
        let lease = match r {
            Err(ExchangeError::NotSent { lease, reason: NotSentReason::Revoked }) => lease,
            other => panic!("expected NotSent(Revoked), got {other:?}"),
        };
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(budget.used_bytes(), lease.body.len(), "the lease is handed back intact (not released, not consumed)");
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(revoked.requests.load(Ordering::SeqCst), 0, "revoked upstream received ZERO requests");
        assert_eq!(revoked.body_bytes.load(Ordering::SeqCst), 0);
        assert_eq!(pool.total_sockets(), 0, "the unused connection was closed");
        // the SAME lease is replayed on the healthy candidate: exactly one request, full body
        let conn2 = pool.acquire(&PoolKey::new(2, healthy.url.clone()), T, T).await.unwrap();
        let mut resp = exchange(conn2, &pool, None, "POST", "/x", &[], lease, T, T, T, far(5)).await.unwrap();
        while resp.next_body_chunk(T, far(5)).await.unwrap().is_some() {}
        assert_eq!((healthy.requests.load(Ordering::SeqCst), healthy.body_bytes.load(Ordering::SeqCst)), (1, 7));
        assert_eq!(budget.used_bytes(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn gate_is_reevaluated_after_every_wouldblock_and_commits_only_on_written_bytes() {
        let srv = spawn_srv(Mode::Echo).await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(1 << 20, 1 << 20);
        let key = PoolKey::new(1, srv.url.clone());
        let params = |d: Instant| ExchangeParams { method: "POST", path: "/x", headers: &[], upload_write_timeout: T, upload_total_timeout: T, header_timeout: T, total_deadline: d };

        // (a) WouldBlock, then revoked on the re-check: zero bytes
        let conn = pool.acquire(&key, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{}")]);
        let calls = AtomicUsize::new(0);
        let gate = FnGate(|_w: &mut dyn FnMut() -> io::Result<usize>| match calls.fetch_add(1, Ordering::SeqCst) {
            0 => Some(Err(io::Error::from(io::ErrorKind::WouldBlock))),
            _ => None,
        });
        let r = exchange_request(conn, pool.clone(), None, params(far(5)), lease, &gate).await;
        assert!(matches!(r, Err(ExchangeError::NotSent { reason: NotSentReason::Revoked, .. })), "{r:?}");
        assert_eq!(calls.load(Ordering::SeqCst), 2, "the admission check ran again after WouldBlock");
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(srv.requests.load(Ordering::SeqCst), 0);
        drop(r);
        assert_eq!(budget.used_bytes(), 0);

        // (b) WouldBlock, then admitted: the commit hook fires exactly once, for the call that wrote n > 0
        let conn = pool.acquire(&key, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{\"a\":1}")]);
        let (calls, commits) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let gate = FnGate(|w: &mut dyn FnMut() -> io::Result<usize>| match calls.fetch_add(1, Ordering::SeqCst) {
            0 => Some(Err(io::Error::from(io::ErrorKind::WouldBlock))),
            _ => {
                let r = w();
                if matches!(r, Ok(n) if n > 0) {
                    commits.fetch_add(1, Ordering::SeqCst);
                }
                Some(r)
            }
        });
        let mut resp = exchange_request(conn, pool.clone(), None, params(far(5)), lease, &gate).await.unwrap();
        while resp.next_body_chunk(T, far(5)).await.unwrap().is_some() {}
        assert_eq!((calls.load(Ordering::SeqCst), commits.load(Ordering::SeqCst)), (2, 1));
        assert_eq!((srv.requests.load(Ordering::SeqCst), srv.body_bytes.load(Ordering::SeqCst)), (1, 7));

        // (c) socket error before any byte: still "not sent" (retry-eligible), lease handed back
        let conn = pool.acquire(&key, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{}")]);
        let gate = FnGate(|_w: &mut dyn FnMut() -> io::Result<usize>| Some(Err(io::Error::from(io::ErrorKind::BrokenPipe))));
        let r = exchange_request(conn, pool.clone(), None, params(far(5)), lease, &gate).await;
        assert!(matches!(r, Err(ExchangeError::NotSent { reason: NotSentReason::Io(_), .. })), "{r:?}");
        drop(r);
        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(srv.requests.load(Ordering::SeqCst), 1, "no second request");
    }

    // ---------------------------------------------------------------------------------------
    // H2: early final response while the upload is still running
    // ---------------------------------------------------------------------------------------

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn early_413_stops_the_upload_marks_the_connection_closing_and_is_forwarded_in_milliseconds() {
        // the engine reads only the head, answers 413 at once and keeps the connection open for 5 s without
        // reading the 8 MiB body (tiny receive buffer: the upload can never finish)
        let srv = spawn_srv(Mode::EarlyFinal { reply: reply_413(), hold: Duration::from_secs(5), close: false }).await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(256 << 20, 256 << 20);
        let key = PoolKey::new(1, srv.url.clone());
        let lease = lease_of(&budget, big_chunks(8 << 20));
        assert_eq!(budget.used_bytes(), 8 << 20);
        let conn = pool.acquire(&key, T, T).await.unwrap();
        let t0 = Instant::now();
        // write timeout 30 s / total 60 s: a router that waits for the upload would take 30 s and report a timeout
        let mut resp = exchange(conn, &pool, None, "POST", "/v1/chat/completions", &[], lease, Duration::from_secs(30), Duration::from_secs(60), Duration::from_secs(30), far(60))
            .await
            .expect("early final response must be forwarded, not turned into a timeout");
        assert!(t0.elapsed() < Duration::from_secs(2), "forwarded in milliseconds, took {:?}", t0.elapsed());
        assert_eq!(resp.status, 413);
        assert!(!resp.is_reusable(), "half-written request: the connection must be closed after this response");
        assert_eq!(budget.used_bytes(), 0, "BodyLease released as soon as the upload was abandoned");
        let mut body = Vec::new();
        while let Some(b) = resp.next_body_chunk(T, far(5)).await.unwrap() {
            body.extend_from_slice(&b);
        }
        assert_eq!(body, br#"{"error":"payload too large"}"#);
        assert_eq!(pool.idle_count(), 0, "never pooled");
        wait_until("connection closed + permit freed", || pool.total_sockets() == 0).await;
        assert_eq!(srv.requests.load(Ordering::SeqCst), 1, "no retry");
        assert!(t0.elapsed() < Duration::from_secs(3));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn early_final_response_then_immediate_close_is_forwarded_not_a_502() {
        // the engine answers 413 and CLOSES with the body unread: the client sees the response bytes first, then
        // EPIPE / RST on its writes. The real status must win.
        let srv = spawn_srv(Mode::EarlyFinal { reply: reply_413(), hold: Duration::ZERO, close: true }).await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(256 << 20, 256 << 20);
        let key = PoolKey::new(1, srv.url.clone());
        for _ in 0..5 {
            let lease = lease_of(&budget, big_chunks(8 << 20));
            let conn = pool.acquire(&key, T, T).await.unwrap();
            let mut resp = exchange(conn, &pool, None, "POST", "/x", &[], lease, Duration::from_secs(30), Duration::from_secs(60), Duration::from_secs(30), far(60))
                .await
                .expect("the buffered final head must be forwarded");
            assert_eq!(resp.status, 413);
            assert!(!resp.is_reusable());
            assert_eq!(budget.used_bytes(), 0);
            // the body may be truncated by the RST; it must never produce a pooled connection
            while let Ok(Some(_)) = resp.next_body_chunk(T, far(5)).await {}
            assert_eq!(pool.idle_count(), 0);
        }
        // a peer that closes WITHOUT any response is a genuine disconnect
        let silent = spawn_srv(Mode::EarlyFinal { reply: Vec::new(), hold: Duration::ZERO, close: true }).await;
        let lease = lease_of(&budget, big_chunks(8 << 20));
        let conn = pool.acquire(&PoolKey::new(2, silent.url.clone()), T, T).await.unwrap();
        let r = exchange(conn, &pool, None, "POST", "/x", &[], lease, Duration::from_secs(30), Duration::from_secs(60), Duration::from_secs(30), far(60)).await;
        assert!(matches!(r, Err(ExchangeError::Read(_)) | Err(ExchangeError::Send(SendError::Io(_)))), "{r:?}");
        assert_eq!(budget.used_bytes(), 0);
        drop(r);
        wait_until("all sockets closed", || pool.total_sockets() == 0).await;
    }

    #[tokio::test]
    async fn drain_final_head_reads_a_buffered_head_even_after_the_peer_is_gone() {
        // complete final head (after an interim 100) already buffered, then EOF
        let (mut w, mut r) = tokio::io::duplex(4096);
        w.write_all(b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\n\r\nno").await.unwrap();
        drop(w);
        let mut buf = BytesMut::new();
        let core = drain_final_head(&mut r, &mut buf, far(5)).await.expect("final head");
        assert_eq!(core.status, 401);
        assert_eq!(&core.buf[..], b"no");
        // partial head then EOF: nothing to forward
        let (mut w, mut r) = tokio::io::duplex(4096);
        w.write_all(b"HTTP/1.1 413 Payload").await.unwrap();
        drop(w);
        assert!(drain_final_head(&mut r, &mut BytesMut::new(), far(5)).await.is_none());
        // nothing at all
        let (w, mut r) = tokio::io::duplex(4096);
        drop(w);
        assert!(drain_final_head(&mut r, &mut BytesMut::new(), far(5)).await.is_none());
        // a head already sitting in the caller's buffer (read by the concurrent reader before the write error)
        let (w, mut r) = tokio::io::duplex(64);
        drop(w);
        let mut buf = BytesMut::from(&b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 0\r\n\r\n"[..]);
        assert_eq!(drain_final_head(&mut r, &mut buf, far(5)).await.unwrap().status, 429);
    }

    // ---------------------------------------------------------------------------------------
    // R2b-M1: early rejection half-closes the write side (peer waiting for request EOF can finish its 413)
    // ---------------------------------------------------------------------------------------

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn early_rejection_half_closes_the_write_side_so_a_peer_that_waits_for_request_eof_can_finish_its_413() {
        let full = reply_413();
        let cut = full.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let srv = spawn_srv(Mode::EarlyHeadWaitEof { head: full[..cut].to_vec(), body: full[cut..].to_vec() }).await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(256 << 20, 256 << 20);
        let key = PoolKey::new(1, srv.url.clone());
        let lease = lease_of(&budget, big_chunks(8 << 20));
        let conn = pool.acquire(&key, T, T).await.unwrap();
        let t0 = Instant::now();
        let mut resp = exchange(conn, &pool, None, "POST", "/x", &[], lease, Duration::from_secs(30), Duration::from_secs(60), Duration::from_secs(30), far(60))
            .await
            .expect("early final head");
        assert_eq!(resp.status, 413);
        assert!(resp.is_early_final() && !resp.is_reusable());
        let mut body = Vec::new();
        while let Some(b) = resp.next_body_chunk(Duration::from_secs(5), far(10)).await.expect("the rest of the 413 must arrive") {
            body.extend_from_slice(&b);
        }
        assert_eq!(body, br#"{"error":"payload too large"}"#);
        assert!(t0.elapsed() < Duration::from_secs(3), "no deadlock against the EOF-waiting peer: {:?}", t0.elapsed());
        assert_eq!(srv.eof_seen.load(Ordering::SeqCst), 1, "the peer saw the request half-close (FIN)");
        assert_eq!(budget.used_bytes(), 0);
        drop(resp);
        assert_eq!(pool.idle_count(), 0, "never pooled");
        wait_until("socket closed + permit freed", || pool.total_sockets() == 0).await;
    }

    // ---------------------------------------------------------------------------------------
    // R2b-M2: pool wait + connect + first write share ONE absolute deadline
    // ---------------------------------------------------------------------------------------

    /// A listener whose accept queue is full: further `connect()`s hang (SYN dropped). `None` when the kernel
    /// does not behave that way (the caller skips).
    async fn hanging_connect_target() -> Option<(TcpListener, Vec<TcpStream>, String)> {
        let sock = TcpSocket::new_v4().unwrap();
        sock.bind("127.0.0.1:0".parse::<SocketAddr>().unwrap()).unwrap();
        let l = sock.listen(1).unwrap();
        let addr = l.local_addr().unwrap();
        let mut fillers = Vec::new();
        for _ in 0..16 {
            match tokio::time::timeout(Duration::from_millis(150), TcpStream::connect(addr)).await {
                Ok(Ok(c)) => fillers.push(c),
                _ => break,
            }
        }
        // precondition: the next connect really hangs
        let hangs = tokio::time::timeout(Duration::from_millis(200), TcpStream::connect(addr)).await.is_err();
        hangs.then(|| (l, fillers, format!("http://{addr}")))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn acquire_until_never_spends_more_than_the_absolute_deadline_across_wait_and_connect() {
        let Some((_l, _fill, hang_url)) = hanging_connect_target().await else {
            eprintln!("skipped: this kernel does not hang connects on a full accept queue");
            return;
        };
        let srv = spawn_srv(Mode::Echo).await;
        let pool = UpstreamPool::new(1);
        let ka = PoolKey::new(1, srv.url.clone());
        let kb = PoolKey::new(2, hang_url.clone());
        // (a) permit wait eats most of the budget, THEN the connect hangs: wait + connect must stay <= total
        let held = pool.acquire(&ka, T, T).await.unwrap();
        let t0 = Instant::now();
        let total = t0 + Duration::from_millis(800);
        let (p2, kb2) = (pool.clone(), kb.clone());
        let waiter = tokio::spawn(async move { p2.acquire_until(&kb2, Duration::from_secs(5), Duration::from_secs(5), total).await });
        tokio::time::sleep(Duration::from_millis(500)).await;
        drop(held); // permit freed -> connect starts with ~300 ms of the absolute budget left
        let r = waiter.await.unwrap();
        let el = t0.elapsed();
        assert!(matches!(r, Err(AcquireError::TotalTimeout)), "total-deadline exhaustion is a TotalTimeout, not a connect failure: {r:?}");
        assert!(el >= Duration::from_millis(750) && el <= Duration::from_millis(1100), "wait + connect bounded by the ONE deadline (not ~2x): {el:?}");
        wait_until("permit returned", || pool.total_sockets() == 0).await;
        // (b) a connect that times out on its OWN limit (deadline far away) stays a ConnectTimeout
        let r = pool.acquire_until(&kb, T, Duration::from_millis(150), far(30)).await;
        assert!(matches!(r, Err(AcquireError::ConnectTimeout)), "{r:?}");
        // (c) a permit wait that hits the pool's own limit stays PoolSaturated; hitting the deadline first is TotalTimeout
        let held = pool.acquire(&ka, T, T).await.unwrap();
        let r = pool.acquire_until(&kb, Duration::from_millis(150), T, far(30)).await;
        assert!(matches!(r, Err(AcquireError::PoolSaturated)), "{r:?}");
        let t1 = Instant::now();
        let r = pool.acquire_until(&kb, Duration::from_secs(5), T, t1 + Duration::from_millis(200)).await;
        assert!(matches!(r, Err(AcquireError::TotalTimeout)), "{r:?}");
        assert!(t1.elapsed() < Duration::from_millis(600), "{:?}", t1.elapsed());
        // (d) an already expired deadline fails at once, even when an idle connection exists
        drop(held);
        let c = pool.acquire(&ka, T, T).await.unwrap();
        pool.release_idle(c, true);
        assert_eq!(pool.idle_for(&ka), 1);
        let r = pool.acquire_until(&ka, T, T, Instant::now() - Duration::from_millis(1)).await;
        assert!(matches!(r, Err(AcquireError::TotalTimeout)), "{r:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_total_deadline_is_rechecked_inside_the_gate_critical_section_and_nothing_is_written_after_it() {
        let srv = spawn_srv(Mode::Echo).await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(64 << 20, 64 << 20);
        let key = PoolKey::new(1, srv.url.clone());
        let conn = pool.acquire(&key, T, T).await.unwrap();
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{\"a\":1}")]);
        // the gate waits (like a contended engine lock) past the deadline BEFORE it runs the write
        let ran_write = AtomicUsize::new(0);
        let gate = FnGate(|w: &mut dyn FnMut() -> io::Result<usize>| {
            std::thread::sleep(Duration::from_millis(250));
            let r = w();
            ran_write.fetch_add(1, Ordering::SeqCst);
            Some(r)
        });
        let params = ExchangeParams {
            method: "POST",
            path: "/x",
            headers: &[],
            upload_write_timeout: Duration::from_secs(5),
            upload_total_timeout: Duration::from_secs(5),
            header_timeout: Duration::from_secs(5),
            total_deadline: Instant::now() + Duration::from_millis(120),
        };
        let r = exchange_request(conn, pool.clone(), None, params, lease, &gate).await;
        assert!(matches!(r, Err(ExchangeError::Send(SendError::TotalTimeout))), "{r:?}");
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(srv.requests.load(Ordering::SeqCst), 0, "the upstream saw ZERO requests");
        assert_eq!(srv.accepted.load(Ordering::SeqCst), 1);
        assert_eq!(budget.used_bytes(), 0);
        assert_eq!(ran_write.load(Ordering::SeqCst), 1, "the gate itself ran, its write closure refused");
        drop(r);
        wait_until("socket closed", || pool.total_sockets() == 0).await;
    }

    #[tokio::test]
    async fn get_bounded_shares_one_absolute_deadline_across_connect_write_and_read() {
        let srv = spawn_srv(Mode::Slow(Duration::from_millis(250))).await;
        let t0 = Instant::now();
        let err = get_bounded(&srv.url, "/health/load", None, Duration::from_millis(120), 65536).await.unwrap_err();
        assert!(matches!(err, GetError::Read(ReadErrorKind::Timeout)), "{err:?}");
        assert!(t0.elapsed() < Duration::from_millis(220), "elapsed {:?}", t0.elapsed());
        // Zero timeout fails immediately at the shared deadline before even connecting.
        let err0 = get_bounded(&srv.url, "/health/load", None, Duration::ZERO, 65536).await.unwrap_err();
        assert!(matches!(err0, GetError::ConnectTimeout), "{err0:?}");
    }

    #[tokio::test]
    async fn t5_upload_rest_one_byte_final_write_boundary_short_write_and_pending() {
        use std::pin::Pin;
        use std::task::{Context, Poll, Waker};

        struct StepWriterState {
            /// Max bytes allowed in total so far.
            allow_total: usize,
            written: Vec<u8>,
            /// Number of times `poll_write` saw a 1-byte slice while blocked.
            final_byte_pending_hits: usize,
            waker: Option<Waker>,
        }
        struct StepWriter(Arc<Mutex<StepWriterState>>);
        impl AsyncWrite for StepWriter {
            fn poll_write(
                self: Pin<&mut Self>,
                cx: &mut Context<'_>,
                buf: &[u8],
            ) -> Poll<io::Result<usize>> {
                let mut st = self.0.lock().unwrap();
                let rem = st.allow_total.saturating_sub(st.written.len());
                if rem == 0 {
                    if buf.len() == 1 {
                        st.final_byte_pending_hits += 1;
                    }
                    st.waker = Some(cx.waker().clone());
                    return Poll::Pending;
                }
                let take = rem.min(buf.len());
                st.written.extend_from_slice(&buf[..take]);
                Poll::Ready(Ok(take))
            }
            fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
                Poll::Ready(Ok(()))
            }
            fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
                Poll::Ready(Ok(()))
            }
        }

        let budget = ByteBudget::new(1024, 1024);
        // 10-byte body: prefix = 9 bytes, final byte = 1 byte.
        let lease = lease_of(&budget, vec![Bytes::from_static(b"0123456789")]);
        let start_ns = Arc::new(AtomicU64::new(0));
        let done_ns = Arc::new(AtomicU64::new(0));
        // Phase 1: allow only 5 bytes (half of the 9-byte prefix => short write in last chunk).
        let state = Arc::new(Mutex::new(StepWriterState {
            allow_total: 5,
            written: Vec::new(),
            final_byte_pending_hits: 0,
            waker: None,
        }));
        let mut wr = StepWriter(state.clone());
        let s_clone = start_ns.clone();
        let d_clone = done_ns.clone();
        let dl = Instant::now() + Duration::from_secs(5);
        let task = tokio::spawn(async move {
            upload_rest(&mut wr, b"", lease, Duration::from_secs(5), dl, dl, Some((s_clone, d_clone))).await
        });

        wait_until("short write accepted first 5 bytes", || {
            state.lock().unwrap().written.len() == 5
        })
        .await;
        assert_eq!(start_ns.load(Ordering::Acquire), 0, "short write of prefix must keep final_write_start_ns == 0");
        assert_eq!(done_ns.load(Ordering::Acquire), 0);

        // Phase 2: allow remaining 4 prefix bytes (total 9), block on the dedicated 1-byte final write.
        {
            let mut st = state.lock().unwrap();
            st.allow_total = 9;
            if let Some(w) = st.waker.take() {
                w.wake();
            }
        }
        wait_until("final 1-byte write hit Pending", || {
            let st = state.lock().unwrap();
            st.written.len() == 9 && st.final_byte_pending_hits >= 1
        })
        .await;
        let s_ts = start_ns.load(Ordering::Acquire);
        assert!(s_ts > 0, "final_write_start_ns must be stamped right before 1-byte final write");
        assert_eq!(done_ns.load(Ordering::Acquire), 0, "final_write_done_ns must remain 0 while 1-byte write is Pending");

        // Phase 3: allow final 1 byte (`Ok(1)`).
        {
            let mut st = state.lock().unwrap();
            st.allow_total = 10;
            if let Some(w) = st.waker.take() {
                w.wake();
            }
        }
        task.await.unwrap().expect("upload_rest must finish cleanly");
        let d_ts = done_ns.load(Ordering::Acquire);
        assert!(d_ts >= s_ts && d_ts > 0, "final_write_done_ns ({d_ts}) must be >= start ({s_ts})");
        assert_eq!(state.lock().unwrap().written, b"0123456789");
    }

    #[tokio::test]
    async fn t4_try_take_idle_put_idle_and_revoked_unused_conn_hook() {
        let srv = spawn_srv(Mode::Echo).await;
        let pool = UpstreamPool::new(1);
        let key = PoolKey::new(1, &srv.url);
        // Empty pool: non-blocking pop returns None and consumes zero permits.
        assert!(pool.try_take_idle_for_key(&key).is_none());
        assert_eq!(pool.total_sockets(), 0);

        // Populate 1 idle connection.
        let c = pool.acquire(&key, Duration::from_secs(2), Duration::from_secs(2)).await.unwrap();
        pool.put_idle(c);
        assert_eq!(pool.idle_for(&key), 1);

        let ready = pool.try_take_idle_for_key(&key).expect("ready idle conn");
        assert_eq!(pool.idle_for(&key), 0);

        struct RevokePutBackGate {
            calls: AtomicUsize,
            hook_called: AtomicUsize,
        }
        impl SendGate for RevokePutBackGate {
            fn with_admission(&self, _write: &mut dyn FnMut() -> io::Result<usize>) -> Option<io::Result<usize>> {
                // First attempt returns WouldBlock (0 bytes written); second attempt vetoes -> None.
                match self.calls.fetch_add(1, Ordering::SeqCst) {
                    0 => Some(Err(io::Error::from(io::ErrorKind::WouldBlock))),
                    _ => None,
                }
            }
            fn on_revoked_unused_conn(&self, pool: &UpstreamPool, conn: PooledConn) {
                self.hook_called.fetch_add(1, Ordering::SeqCst);
                pool.put_idle(conn);
            }
        }

        let budget = ByteBudget::new(1024, 1024);
        let lease = lease_of(&budget, vec![Bytes::from_static(b"{}")]);
        let gate = RevokePutBackGate {
            calls: AtomicUsize::new(0),
            hook_called: AtomicUsize::new(0),
        };
        let req_params = ExchangeParams {
            method: "POST",
            path: "/v1/chat/completions",
            headers: &[],
            upload_write_timeout: Duration::from_secs(5),
            upload_total_timeout: Duration::from_secs(5),
            header_timeout: Duration::from_secs(5),
            total_deadline: far(5),
        };
        let r = exchange_request(ready, pool.clone(), None, req_params, lease, &gate).await;
        assert!(matches!(r, Err(ExchangeError::NotSent { reason: NotSentReason::Revoked, .. })));
        assert_eq!(gate.calls.load(Ordering::SeqCst), 2, "WouldBlock must retry admission before veto");
        assert_eq!(gate.hook_called.load(Ordering::SeqCst), 1);
        assert_eq!(pool.idle_for(&key), 1, "clean unused socket must be returned via put_idle");
        assert_eq!(srv.requests.load(Ordering::SeqCst), 0, "zero bytes sent on WouldBlock -> Revoked");
    }

    #[tokio::test]
    async fn has_usable_idle_for_key_is_read_only_and_detects_clean_vs_empty() {
        let srv = spawn_srv(Mode::Echo).await;
        let pool = UpstreamPool::new(4);
        let key = PoolKey::new(1, &srv.url);
        assert!(!pool.has_usable_idle_for_key(&key), "empty pool must report false");
        let conn = pool
            .acquire(&key, Duration::from_secs(2), Duration::from_secs(2))
            .await
            .unwrap();
        pool.put_idle(conn);
        assert_eq!(pool.idle_for(&key), 1);
        // Repeated read-only peeks must leave the clean idle socket intact in the pool:
        assert!(pool.has_usable_idle_for_key(&key));
        assert!(pool.has_usable_idle_for_key(&key));
        assert_eq!(pool.idle_for(&key), 1, "read-only peek must never pop or drop idle socket");
        let popped = pool.try_take_usable_idle_for_key_guarded(&key);
        assert!(popped.is_some(), "socket must remain available to guarded checkout");
        assert!(!pool.has_usable_idle_for_key(&key));

        // Review W1-Indep M1: guarded miss on expired OR dirty sockets must leave idle deque,
        // permit count, and waiter notifications completely untouched!
        let short_pool = UpstreamPool::with_config(PoolConfig {
            max_connections: 1,
            idle_ttl: Duration::from_millis(25),
            ..PoolConfig::default()
        });
        let c_exp = short_pool
            .acquire(&key, Duration::from_secs(2), Duration::from_secs(2))
            .await
            .unwrap();
        short_pool.put_idle(c_exp);
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(short_pool.idle_for(&key), 1);
        assert_eq!(short_pool.total_sockets(), 1);
        assert_eq!(short_pool.inner.sem.available_permits(), 0);
        let notify = short_pool.inner.pool_changed.clone();
        let notified = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let notified_c = notified.clone();
        let waiter = tokio::spawn(async move {
            notify.notified().await;
            notified_c.store(true, Ordering::SeqCst);
        });
        tokio::task::yield_now().await;
        assert!(!short_pool.has_usable_idle_for_key(&key));
        assert!(short_pool.try_take_usable_idle_for_key_guarded(&key).is_none());
        tokio::task::yield_now().await;
        assert_eq!(short_pool.idle_for(&key), 1, "guarded miss must NOT drop expired socket");
        assert_eq!(short_pool.total_sockets(), 1, "guarded miss must NOT close expired socket");
        assert_eq!(short_pool.inner.sem.available_permits(), 0, "guarded miss must NOT release permit");
        assert!(!notified.load(Ordering::SeqCst), "guarded miss must NOT wake pool waiters");
        waiter.abort();

        // Dirty socket (peer sent 1 unsolicited byte): `has_usable_idle_for_key` + guarded miss
        // must NOT consume the byte or remove the socket from the pool!
        let dirty_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dirty_addr = dirty_listener.local_addr().unwrap();
        let dirty_task = tokio::spawn(async move {
            let (mut sock, _) = dirty_listener.accept().await.unwrap();
            let _ = tokio::io::AsyncWriteExt::write_all(&mut sock, b"X").await;
            tokio::time::sleep(Duration::from_secs(5)).await;
        });
        let dirty_pool = UpstreamPool::new(1);
        let dirty_key = PoolKey::new(2, format!("http://{dirty_addr}"));
        let c_dirty = dirty_pool
            .acquire(&dirty_key, Duration::from_secs(2), Duration::from_secs(2))
            .await
            .unwrap();
        dirty_pool.put_idle(c_dirty);
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(!dirty_pool.has_usable_idle_for_key(&dirty_key));
        assert!(dirty_pool.try_take_usable_idle_for_key_guarded(&dirty_key).is_none());
        // Checking a SECOND time must STILL report false (proving the unsolicited byte was NOT consumed!):
        assert!(!dirty_pool.has_usable_idle_for_key(&dirty_key));
        assert_eq!(dirty_pool.idle_for(&dirty_key), 1);
        assert_eq!(dirty_pool.total_sockets(), 1);
        dirty_task.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn opt_a_r11_m1_phase1_write_and_upload_timeout_return_notsent_with_lease() {
        let srv = spawn_srv(Mode::NoRead).await;
        let pool = UpstreamPool::new(4);
        let budget = ByteBudget::new(8 << 20, 8 << 20);
        let key = PoolKey::new(1, srv.url.clone());

        // Helper: acquire a connected socket to `NoRead` and fill its kernel send buffer until
        // non-blocking `try_write` returns `WouldBlock`, forcing phase-1 `stream.writable()` to block!
        async fn make_unwritable(pool: &UpstreamPool, key: &PoolKey) -> PooledConn {
            let mut conn = pool.acquire(key, T, T).await.unwrap();
            let junk = vec![b'Z'; 65536];
            let mut filled = 0usize;
            loop {
                match conn.stream_mut().try_write(&junk) {
                    Ok(0) => break,
                    Ok(n) => {
                        filled += n;
                        if filled > (64 << 20) {
                            panic!("loopback send buffer did not saturate");
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                    Err(e) => panic!("unexpected try_write error: {e}"),
                }
            }
            conn
        }

        let gate_calls = Arc::new(AtomicUsize::new(0));
        let gc = gate_calls.clone();
        let gate = FnGate(move |w: &mut dyn FnMut() -> io::Result<usize>| {
            gc.fetch_add(1, Ordering::SeqCst);
            Some(w())
        });

        // 1. Per-write timeout before first byte -> NotSent(WriteTimeout) with BodyLease intact!
        let conn1 = make_unwritable(&pool, &key).await;
        let lease1 = lease_of(&budget, vec![Bytes::from_static(b"probe-failover-body")]);
        let len1 = lease1.body.len();
        let p1 = ExchangeParams {
            method: "POST",
            path: "/v1/chat/completions",
            headers: &[],
            upload_write_timeout: Duration::from_millis(80),
            upload_total_timeout: Duration::from_secs(5),
            header_timeout: T,
            total_deadline: far(5),
        };
        let r1 = exchange_request(conn1, pool.clone(), None, p1, lease1, &gate).await;
        let returned_lease1 = match r1 {
            Err(ExchangeError::NotSent { lease, reason: NotSentReason::WriteTimeout }) => lease,
            other => panic!("expected NotSent(WriteTimeout), got {other:?}"),
        };
        assert_eq!(gate_calls.load(Ordering::SeqCst), 0, "gate must never fire on phase-1 WriteTimeout");
        assert_eq!(budget.used_bytes(), len1, "BodyLease must stay alive for failover retry");
        drop(returned_lease1);
        assert_eq!(budget.used_bytes(), 0);

        // 2. Per-attempt upload timeout before first byte -> NotSent(UploadTimeout) with BodyLease intact!
        let conn2 = make_unwritable(&pool, &key).await;
        let lease2 = lease_of(&budget, vec![Bytes::from_static(b"probe-failover-body-2")]);
        let len2 = lease2.body.len();
        let p2 = ExchangeParams {
            method: "POST",
            path: "/v1/chat/completions",
            headers: &[],
            upload_write_timeout: Duration::from_secs(5),
            upload_total_timeout: Duration::from_millis(80),
            header_timeout: T,
            total_deadline: far(5),
        };
        let r2 = exchange_request(conn2, pool.clone(), None, p2, lease2, &gate).await;
        let returned_lease2 = match r2 {
            Err(ExchangeError::NotSent { lease, reason: NotSentReason::UploadTimeout }) => lease,
            other => panic!("expected NotSent(UploadTimeout), got {other:?}"),
        };
        assert_eq!(gate_calls.load(Ordering::SeqCst), 0);
        assert_eq!(budget.used_bytes(), len2);
        drop(returned_lease2);
        assert_eq!(budget.used_bytes(), 0);

        // 3. Whole-request TotalTimeout before first byte -> Send(TotalTimeout) (terminates, drops lease)!
        let conn3 = make_unwritable(&pool, &key).await;
        let lease3 = lease_of(&budget, vec![Bytes::from_static(b"probe-failover-body-3")]);
        let p3 = ExchangeParams {
            method: "POST",
            path: "/v1/chat/completions",
            headers: &[],
            upload_write_timeout: Duration::from_secs(5),
            upload_total_timeout: Duration::from_secs(5),
            header_timeout: T,
            total_deadline: Instant::now() + Duration::from_millis(80),
        };
        let r3 = exchange_request(conn3, pool.clone(), None, p3, lease3, &gate).await;
        assert!(matches!(r3, Err(ExchangeError::Send(SendError::TotalTimeout))), "got {r3:?}");
        assert_eq!(gate_calls.load(Ordering::SeqCst), 0);
        assert_eq!(budget.used_bytes(), 0);

        // 4. Writable socket whose admission gate blocks past `upload_total_timeout` (while
        //    `total_deadline` is still far): MUST re-check `upload_deadline` inside the critical
        //    section, write ZERO bytes, and return `NotSent(UploadTimeout)` with `BodyLease` intact
        //    (Review Opt-A R12 M1)!
        let seen_bytes = Arc::new(AtomicUsize::new(0));
        let sb_srv = seen_bytes.clone();
        let listener_w = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_w = listener_w.local_addr().unwrap();
        let srv_w = tokio::spawn(async move {
            loop {
                let Ok((mut s, _)) = listener_w.accept().await else { break };
                let sb = sb_srv.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    while let Ok(n) = tokio::io::AsyncReadExt::read(&mut s, &mut buf).await {
                        if n == 0 {
                            break;
                        }
                        sb.fetch_add(n, Ordering::SeqCst);
                    }
                });
            }
        });
        let key_w = PoolKey::new(2, format!("http://{addr_w}"));
        let slow_gate = FnGate(move |w: &mut dyn FnMut() -> io::Result<usize>| {
            std::thread::sleep(Duration::from_millis(120));
            Some(w())
        });
        let conn4 = pool.acquire(&key_w, T, T).await.unwrap();
        let lease4 = lease_of(&budget, vec![Bytes::from_static(b"probe-failover-writable-4")]);
        let len4 = lease4.body.len();
        let p4 = ExchangeParams {
            method: "POST",
            path: "/v1/chat/completions",
            headers: &[],
            upload_write_timeout: Duration::from_secs(5),
            upload_total_timeout: Duration::from_millis(60),
            header_timeout: T,
            total_deadline: far(5),
        };
        let r4 = exchange_request(conn4, pool.clone(), None, p4, lease4, &slow_gate).await;
        let returned_lease4 = match r4 {
            Err(ExchangeError::NotSent { lease, reason: NotSentReason::AdmissionUploadTimeout }) => lease,
            other => panic!("R12/R13 M1: expected NotSent(AdmissionUploadTimeout) on writable socket past admission, got {other:?}"),
        };
        assert_eq!(budget.used_bytes(), len4, "R12 M1: BodyLease must stay alive after admission UploadTimeout");
        drop(returned_lease4);
        assert_eq!(budget.used_bytes(), 0);

        // 5. Writable socket whose admission gate blocks past `total_deadline`: MUST stay terminal
        //    `Send(TotalTimeout)` with zero bytes written and lease dropped!
        let conn5 = pool.acquire(&key_w, T, T).await.unwrap();
        let lease5 = lease_of(&budget, vec![Bytes::from_static(b"probe-failover-writable-5")]);
        let p5 = ExchangeParams {
            method: "POST",
            path: "/v1/chat/completions",
            headers: &[],
            upload_write_timeout: Duration::from_secs(5),
            upload_total_timeout: Duration::from_secs(5),
            header_timeout: T,
            total_deadline: Instant::now() + Duration::from_millis(60),
        };
        let r5 = exchange_request(conn5, pool.clone(), None, p5, lease5, &slow_gate).await;
        assert!(matches!(r5, Err(ExchangeError::Send(SendError::TotalTimeout))), "R12 M1: got {r5:?}");
        assert_eq!(budget.used_bytes(), 0);

        // 6. Delayed admission denial (`None`) after `total_deadline` expired: MUST return terminal
        //    `Send(TotalTimeout)` (NOT `NotSent(Revoked)`!), zero bytes written, lease dropped
        //    (Review Opt-A R13 M2)!
        let slow_deny_gate = FnGate(move |_w: &mut dyn FnMut() -> io::Result<usize>| {
            std::thread::sleep(Duration::from_millis(120));
            None
        });
        let conn6 = pool.acquire(&key_w, T, T).await.unwrap();
        let lease6 = lease_of(&budget, vec![Bytes::from_static(b"probe-failover-writable-6")]);
        let p6 = ExchangeParams {
            method: "POST",
            path: "/v1/chat/completions",
            headers: &[],
            upload_write_timeout: Duration::from_secs(5),
            upload_total_timeout: Duration::from_secs(5),
            header_timeout: T,
            total_deadline: Instant::now() + Duration::from_millis(60),
        };
        let r6 = exchange_request(conn6, pool.clone(), None, p6, lease6, &slow_deny_gate).await;
        assert!(matches!(r6, Err(ExchangeError::Send(SendError::TotalTimeout))), "R13 M2: got {r6:?}");
        assert_eq!(budget.used_bytes(), 0);

        // 7. Upload budget already expired before the first socket wait (`upload_total_timeout == 0`
        //    on a writable socket while `total_deadline` is far): MUST classify as router-side
        //    `NotSent(AdmissionUploadTimeout)` preserving `BodyLease` without charging worker breaker
        //    (Review Opt-A R14 M1)!
        let conn7 = pool.acquire(&key_w, T, T).await.unwrap();
        let lease7 = lease_of(&budget, vec![Bytes::from_static(b"probe-failover-writable-7")]);
        let len7 = lease7.body.len();
        let p7 = ExchangeParams {
            method: "POST",
            path: "/v1/chat/completions",
            headers: &[],
            upload_write_timeout: Duration::from_secs(5),
            upload_total_timeout: Duration::ZERO,
            header_timeout: T,
            total_deadline: far(5),
        };
        let r7 = exchange_request(conn7, pool.clone(), None, p7, lease7, &gate).await;
        let returned_lease7 = match r7 {
            Err(ExchangeError::NotSent { lease, reason: NotSentReason::AdmissionUploadTimeout }) => lease,
            other => panic!("R14 M1: expected NotSent(AdmissionUploadTimeout) before first socket wait, got {other:?}"),
        };
        assert_eq!(budget.used_bytes(), len7, "R14 M1: BodyLease preserved on pre-socket upload expiry");
        drop(returned_lease7);
        assert_eq!(budget.used_bytes(), 0);

        // 8. Delayed admission denial (`None`) when `upload_total_timeout` expired while
        //    `total_deadline` is still live: MUST return `NotSent(AdmissionUploadTimeout)` with
        //    `BodyLease` intact (NOT `NotSent(Revoked)`!) (Review Opt-A R16 M2)!
        let conn8 = pool.acquire(&key_w, T, T).await.unwrap();
        let lease8 = lease_of(&budget, vec![Bytes::from_static(b"probe-failover-writable-8")]);
        let len8 = lease8.body.len();
        let p8 = ExchangeParams {
            method: "POST",
            path: "/v1/chat/completions",
            headers: &[],
            upload_write_timeout: Duration::from_secs(5),
            upload_total_timeout: Duration::from_millis(60),
            header_timeout: T,
            total_deadline: far(5),
        };
        let r8 = exchange_request(conn8, pool.clone(), None, p8, lease8, &slow_deny_gate).await;
        let returned_lease8 = match r8 {
            Err(ExchangeError::NotSent { lease, reason: NotSentReason::AdmissionUploadTimeout }) => lease,
            other => panic!("R16 M2: expected NotSent(AdmissionUploadTimeout) on delayed denial past upload_deadline, got {other:?}"),
        };
        assert_eq!(budget.used_bytes(), len8, "R16 M2: BodyLease preserved on delayed denial upload expiry");
        drop(returned_lease8);
        assert_eq!(budget.used_bytes(), 0);
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(seen_bytes.load(Ordering::SeqCst), 0, "R12/R13/R14/R16: zero bytes may enter writable socket past deadline");
        srv_w.abort();
    }
}
