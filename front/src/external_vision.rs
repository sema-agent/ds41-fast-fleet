//! `--external-vision-url` / `DS41_EXTERNAL_VISION_URL`: offloads ViT encoding to an external
//! vision service instead of the in-process engine ViT. Provides background identity probing,
//! bounded queuing, micro-batching, and cancellation polling within 200 ms after client disconnect.
//!
//! Two feature transport modes are supported:
//! - Direct memory features (`DS41_IMG_SPOOL_DIR` unset): features are passed in memory via
//!   `ds41_image_ref_t::features_bf16`, subject to the 26,214 image-token per-request ceiling.
//! - Disk-backed image spool (`DS41_IMG_SPOOL_DIR` set, ABI v6 `DS41_CAP_IMG_SPOOL`): features are
//!   spooled on rank-0 local storage and broadcast to workers (over RoCE when
//!   `DS41_VISION_ROCE_BCAST=1`), supporting up to 128 images / 131,072 image tokens per request
//!   in 16,384-row cluster chunks (subject to total context, body size, RAM, and disk budgets).
//!
//! Text-only requests never wait for the external encoder, including at startup. If the encoder is
//! unreachable, only requests requiring new image encoding fail with HTTP 503 and `Retry-After`.

use crate::vision::{self, Picture, PreparedImage};
use crate::vision_cache::{FeatureBuf, FeatureCache, Grid, Lookup, SourceId, FEATURE_DIM};
use crate::{parse_json, JsonVal};
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

const MAX_FRAME: usize = 256 << 20;
const MAX_HEADER: usize = 1 << 20;

pub const MAX_BATCH_IMAGES: usize = 8;
pub const MAX_BATCH_RAW_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_BATCH_RESP_BYTES: usize = 40 * 1024 * 1024; // 4 full 1024-row images (4 * 10 MiB)
pub const MAX_SINGLE_RAW_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_BATCH_TIMEOUT_MS: u64 = 90_000;
pub const DEFAULT_PROBE_INTERVAL_MS: u64 = 5_000;
const DEFAULT_MAX_CONCURRENCY: usize = 4;
const DEFAULT_MAX_QUEUE: usize = 32;
const POLL_SLICE_MS: i32 = 20;
const BF16_ROW_BYTES: usize = FEATURE_DIM * 2; // 10,240 B

/// M-R2-03: Live cancellation + absolute HTTP deadline token polled across RPC admission,
/// serialized identity probes, non-blocking connect, and socket read/write loops.
#[derive(Clone, Copy)]
pub struct CancelToken<'a> {
    flag: &'a AtomicBool,
    live_pred: Option<&'a dyn Fn() -> bool>,
    deadline: Option<Instant>,
}

impl<'a> CancelToken<'a> {
    pub fn from_flag(flag: &'a AtomicBool) -> Self {
        Self {
            flag,
            live_pred: None,
            deadline: None,
        }
    }

    pub fn with_live(
        flag: &'a AtomicBool,
        live_pred: &'a dyn Fn() -> bool,
        deadline: Instant,
    ) -> Self {
        Self {
            flag,
            live_pred: Some(live_pred),
            deadline: Some(deadline),
        }
    }

    pub fn flag(&self) -> &'a AtomicBool {
        self.flag
    }

    pub fn is_cancelled(&self) -> bool {
        if self.flag.load(Ordering::Acquire) {
            return true;
        }
        if let Some(pred) = self.live_pred {
            if pred() {
                self.flag.store(true, Ordering::Release);
                return true;
            }
        }
        if let Some(dl) = self.deadline {
            if Instant::now() >= dl {
                self.flag.store(true, Ordering::Release);
                return true;
            }
        }
        false
    }

    pub fn effective_deadline(&self, local_deadline: Instant) -> Instant {
        match self.deadline {
            Some(dl) => dl.min(local_deadline),
            None => local_deadline,
        }
    }
}

static CLIENT: OnceLock<ExternalVision> = OnceLock::new();
static REQUESTS: AtomicU64 = AtomicU64::new(0);
static IMAGES: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
static MISMATCH: AtomicU64 = AtomicU64::new(0);
static REKEYS: AtomicU64 = AtomicU64::new(0);
static CANCELLED: AtomicU64 = AtomicU64::new(0);

pub fn prometheus() -> String {
    let mut out = String::new();
    for (key, value) in [
        ("requests", &REQUESTS),
        ("images", &IMAGES),
        ("errors", &ERRORS),
        ("identity_mismatch", &MISMATCH),
        ("identity_rekeys", &REKEYS),
        ("cancelled", &CANCELLED),
    ] {
        let name = format!("ds41_external_vision_{key}_total");
        out.push_str(&format!(
            "# TYPE {name} counter\n{name} {}\n",
            value.load(Ordering::Relaxed)
        ));
    }
    out
}

#[derive(Debug)]
pub enum ExtErr {
    BadImage(String),
    Unavailable(String),
    Identity,
}

impl ExtErr {
    pub fn message(&self) -> &str {
        match self {
            Self::BadImage(s) | Self::Unavailable(s) => s,
            Self::Identity => "vision_unavailable: the vision encoder has just changed, send the request again",
        }
    }
}

impl From<io::Error> for ExtErr {
    fn from(e: io::Error) -> Self {
        Self::Unavailable(format!("external vision I/O failed: {e}"))
    }
}

fn invalid() -> ExtErr {
    ExtErr::Unavailable("invalid external vision response".into())
}

/// Immutable identity snapshot bound to a monotonically increasing generation (C04 / T08 / T23).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionIdentitySnapshot {
    pub gen: u64,
    pub model_id: String,
    pub identity_sha256: [u8; 32],
}

pub fn compute_identity_sha256(model_id: &str) -> [u8; 32] {
    crate::sha256::digest(&[
        b"ds41-ext-vision-identity/v2\0",
        &(model_id.len() as u64).to_le_bytes(),
        model_id.as_bytes(),
    ])
}

#[derive(Default)]
struct IdentityState {
    current: Option<Arc<VisionIdentitySnapshot>>,
    last_gen: u64,
    available: bool,
    last_probe_ok: Option<Instant>,
}

struct RpcAdmission {
    max_inflight: usize,
    max_queue: usize,
    state: Mutex<AdmissionState>,
    cv: Condvar,
}

#[derive(Default)]
struct AdmissionState {
    inflight: usize,
    queued: usize,
}

struct RpcPermit<'a> {
    adm: &'a RpcAdmission,
}

impl Drop for RpcPermit<'_> {
    fn drop(&mut self) {
        let mut g = self.adm.state.lock().unwrap_or_else(|e| e.into_inner());
        g.inflight = g.inflight.saturating_sub(1);
        self.adm.cv.notify_all();
    }
}

impl RpcAdmission {
    fn new(max_inflight: usize, max_queue: usize) -> Self {
        Self {
            max_inflight: max_inflight.max(1),
            max_queue,
            state: Mutex::new(AdmissionState::default()),
            cv: Condvar::new(),
        }
    }

    fn acquire(&self, deadline: Instant, cancel: CancelToken<'_>) -> Result<RpcPermit<'_>, ExtErr> {
        let deadline = cancel.effective_deadline(deadline);
        if cancel.is_cancelled() {
            CANCELLED.fetch_add(1, Ordering::Relaxed);
            return Err(ExtErr::Unavailable("external vision request cancelled".into()));
        }
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.inflight < self.max_inflight {
            g.inflight += 1;
            return Ok(RpcPermit { adm: self });
        }
        if g.queued >= self.max_queue {
            return Err(ExtErr::Unavailable(
                "vision_overloaded: queue full (Retry-After: 1)".into(),
            ));
        }
        g.queued += 1;
        loop {
            if cancel.is_cancelled() {
                g.queued = g.queued.saturating_sub(1);
                self.cv.notify_all();
                CANCELLED.fetch_add(1, Ordering::Relaxed);
                return Err(ExtErr::Unavailable("external vision request cancelled".into()));
            }
            if g.inflight < self.max_inflight {
                g.queued = g.queued.saturating_sub(1);
                g.inflight += 1;
                return Ok(RpcPermit { adm: self });
            }
            let now = Instant::now();
            if now >= deadline {
                g.queued = g.queued.saturating_sub(1);
                return Err(ExtErr::Unavailable(
                    "vision_overloaded: queue timeout (Retry-After: 1)".into(),
                ));
            }
            let slice = deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(POLL_SLICE_MS as u64));
            let (ng, _) = self.cv.wait_timeout(g, slice).unwrap_or_else(|e| e.into_inner());
            g = ng;
        }
    }

    #[cfg(test)]
    fn inflight_count(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).inflight
    }
}

#[derive(Default)]
struct ProbeState {
    in_flight: bool,
    seq: u64,
    last_ok: Option<Arc<VisionIdentitySnapshot>>,
    last_err: Option<String>,
    last_cancelled: bool,
}

pub struct ExternalVision {
    addr: SocketAddr,
    timeout: Duration,
    probe_interval: Duration,
    identity: RwLock<IdentityState>,
    probe_state: Mutex<ProbeState>,
    probe_cv: Condvar,
    admission: RpcAdmission,
}

impl std::fmt::Debug for ExternalVision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ExternalVision({})", self.addr)
    }
}

fn address(url: &str) -> Result<SocketAddr, String> {
    url.strip_prefix("tcp://")
        .or_else(|| url.strip_prefix("http://"))
        .and_then(|addr| addr.parse::<SocketAddr>().ok())
        .filter(|addr| addr.port() != 0)
        .ok_or_else(|| "DS41_EXTERNAL_VISION_URL requires tcp://IP:PORT or http://IP:PORT".into())
}

// ============================================================================
// Non-blocking POSIX poll connect / read / write (aborts <= 25ms on cancel!)
// ============================================================================

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

const POLLIN: i16 = 0x0001;
const POLLOUT: i16 = 0x0004;
const POLLERR: i16 = 0x0008;
const POLLHUP: i16 = 0x0010;

#[cfg(target_os = "macos")]
const AF_INET_C: i32 = 2;
#[cfg(target_os = "macos")]
const AF_INET6_C: i32 = 30;
#[cfg(target_os = "macos")]
const SOCK_STREAM_C: i32 = 1;
#[cfg(target_os = "macos")]
const F_GETFL_C: i32 = 3;
#[cfg(target_os = "macos")]
const F_SETFL_C: i32 = 4;
#[cfg(target_os = "macos")]
const O_NONBLOCK_C: i32 = 0x0004;
#[cfg(target_os = "macos")]
const SOL_SOCKET_C: i32 = 0xffff;
#[cfg(target_os = "macos")]
const SO_ERROR_C: i32 = 0x1007;

#[cfg(target_os = "linux")]
const AF_INET_C: i32 = 2;
#[cfg(target_os = "linux")]
const AF_INET6_C: i32 = 10;
#[cfg(target_os = "linux")]
const SOCK_STREAM_C: i32 = 1;
#[cfg(target_os = "linux")]
const F_GETFL_C: i32 = 3;
#[cfg(target_os = "linux")]
const F_SETFL_C: i32 = 4;
#[cfg(target_os = "linux")]
const O_NONBLOCK_C: i32 = 0x0800;
#[cfg(target_os = "linux")]
const SOL_SOCKET_C: i32 = 1;
#[cfg(target_os = "linux")]
const SO_ERROR_C: i32 = 4;

#[cfg(target_os = "macos")]
#[repr(C)]
struct SockAddrIn {
    sin_len: u8,
    sin_family: u8,
    sin_port: u16,
    sin_addr: [u8; 4],
    sin_zero: [u8; 8],
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct SockAddrIn {
    sin_family: u16,
    sin_port: u16,
    sin_addr: [u8; 4],
    sin_zero: [u8; 8],
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct SockAddrIn6 {
    sin6_len: u8,
    sin6_family: u8,
    sin6_port: u16,
    sin6_flowinfo: u32,
    sin6_addr: [u8; 16],
    sin6_scope_id: u32,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct SockAddrIn6 {
    sin6_family: u16,
    sin6_port: u16,
    sin6_flowinfo: u32,
    sin6_addr: [u8; 16],
    sin6_scope_id: u32,
}

#[cfg(target_os = "macos")]
type NfdsT = u32;
#[cfg(not(target_os = "macos"))]
type NfdsT = usize;

extern "C" {
    fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn connect(fd: i32, addr: *const std::ffi::c_void, len: u32) -> i32;
    fn poll(fds: *mut PollFd, nfds: NfdsT, timeout: i32) -> i32;
    fn getsockopt(
        fd: i32,
        level: i32,
        optname: i32,
        optval: *mut std::ffi::c_void,
        optlen: *mut u32,
    ) -> i32;
    fn close(fd: i32) -> i32;
}

fn poll_wait_cancel(fd: RawFd, events: i16, deadline: Instant, cancel: CancelToken<'_>) -> io::Result<()> {
    let deadline = cancel.effective_deadline(deadline);
    loop {
        if cancel.is_cancelled() {
            return Err(io::Error::new(io::ErrorKind::ConnectionAborted, "cancelled"));
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(io::ErrorKind::TimedOut.into());
        }
        let rem_ms = deadline
            .saturating_duration_since(now)
            .as_millis()
            .min(POLL_SLICE_MS as u128) as i32;
        let wait_ms = rem_ms.max(1);
        let mut pfd = PollFd { fd, events, revents: 0 };
        let rc = unsafe { poll(&mut pfd, 1, wait_ms) };
        if rc > 0 {
            if (pfd.revents & (POLLERR | POLLHUP)) != 0 && (pfd.revents & events) == 0 {
                return Err(io::Error::new(io::ErrorKind::ConnectionReset, "peer closed/error"));
            }
            return Ok(());
        }
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }
}

fn connect_nonblocking_cancel(
    addr: SocketAddr,
    deadline: Instant,
    cancel: CancelToken<'_>,
) -> io::Result<TcpStream> {
    let deadline = cancel.effective_deadline(deadline);
    if cancel.is_cancelled() {
        return Err(io::Error::new(io::ErrorKind::ConnectionAborted, "cancelled"));
    }
    if Instant::now() >= deadline {
        return Err(io::ErrorKind::TimedOut.into());
    }
    let family = match addr.ip() {
        IpAddr::V4(_) => AF_INET_C,
        IpAddr::V6(_) => AF_INET6_C,
    };
    let fd = unsafe { socket(family, SOCK_STREAM_C, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    struct FdGuard(RawFd);
    impl Drop for FdGuard {
        fn drop(&mut self) {
            if self.0 >= 0 {
                unsafe { close(self.0) };
            }
        }
    }
    let mut guard = FdGuard(fd);

    let flags = unsafe { fcntl(fd, F_GETFL_C, 0) };
    if flags < 0 || unsafe { fcntl(fd, F_SETFL_C, flags | O_NONBLOCK_C) } < 0 {
        return Err(io::Error::last_os_error());
    }

    let rc = match addr {
        SocketAddr::V4(v4) => {
            #[cfg(target_os = "macos")]
            let sa = SockAddrIn {
                sin_len: std::mem::size_of::<SockAddrIn>() as u8,
                sin_family: AF_INET_C as u8,
                sin_port: v4.port().to_be(),
                sin_addr: v4.ip().octets(),
                sin_zero: [0; 8],
            };
            #[cfg(target_os = "linux")]
            let sa = SockAddrIn {
                sin_family: AF_INET_C as u16,
                sin_port: v4.port().to_be(),
                sin_addr: v4.ip().octets(),
                sin_zero: [0; 8],
            };
            unsafe {
                connect(
                    fd,
                    (&sa as *const SockAddrIn).cast(),
                    std::mem::size_of::<SockAddrIn>() as u32,
                )
            }
        }
        SocketAddr::V6(v6) => {
            #[cfg(target_os = "macos")]
            let sa = SockAddrIn6 {
                sin6_len: std::mem::size_of::<SockAddrIn6>() as u8,
                sin6_family: AF_INET6_C as u8,
                sin6_port: v6.port().to_be(),
                sin6_flowinfo: v6.flowinfo(),
                sin6_addr: v6.ip().octets(),
                sin6_scope_id: v6.scope_id(),
            };
            #[cfg(target_os = "linux")]
            let sa = SockAddrIn6 {
                sin6_family: AF_INET6_C as u16,
                sin6_port: v6.port().to_be(),
                sin6_flowinfo: v6.flowinfo(),
                sin6_addr: v6.ip().octets(),
                sin6_scope_id: v6.scope_id(),
            };
            unsafe {
                connect(
                    fd,
                    (&sa as *const SockAddrIn6).cast(),
                    std::mem::size_of::<SockAddrIn6>() as u32,
                )
            }
        }
    };

    if rc < 0 {
        let err = io::Error::last_os_error();
        let raw_errno = err.raw_os_error().unwrap_or(0);
        // EINPROGRESS (36 on macOS, 115 on Linux)
        #[cfg(target_os = "macos")]
        const EINPROGRESS: i32 = 36;
        #[cfg(target_os = "linux")]
        const EINPROGRESS: i32 = 115;
        if raw_errno != EINPROGRESS && err.kind() != io::ErrorKind::WouldBlock {
            return Err(err);
        }
        poll_wait_cancel(fd, POLLOUT, deadline, cancel)?;
        let mut so_err: i32 = 0;
        let mut len: u32 = std::mem::size_of::<i32>() as u32;
        if unsafe {
            getsockopt(
                fd,
                SOL_SOCKET_C,
                SO_ERROR_C,
                (&mut so_err as *mut i32).cast(),
                &mut len,
            )
        } < 0
        {
            return Err(io::Error::last_os_error());
        }
        if so_err != 0 {
            return Err(io::Error::from_raw_os_error(so_err));
        }
    }

    let raw = guard.0;
    guard.0 = -1;
    let stream = unsafe { TcpStream::from_raw_fd(raw) };
    let _ = stream.set_nodelay(true);
    Ok(stream)
}

struct Rpc<'a> {
    socket: TcpStream,
    deadline: Instant,
    cancel: CancelToken<'a>,
}

impl Read for Rpc<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            if self.cancel.is_cancelled() {
                return Err(io::Error::new(io::ErrorKind::ConnectionAborted, "cancelled"));
            }
            match self.socket.read(buf) {
                Ok(n) => return Ok(n),
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    poll_wait_cancel(self.socket.as_raw_fd(), POLLIN, self.deadline, self.cancel)?;
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }
}

impl Write for Rpc<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        loop {
            if self.cancel.is_cancelled() {
                return Err(io::Error::new(io::ErrorKind::ConnectionAborted, "cancelled"));
            }
            match self.socket.write(buf) {
                Ok(n) => return Ok(n),
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                    poll_wait_cancel(self.socket.as_raw_fd(), POLLOUT, self.deadline, self.cancel)?;
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn exchange<'a>(
    addr: SocketAddr,
    timeout: Duration,
    body: &[u8],
    cancel: CancelToken<'a>,
) -> Result<(Rpc<'a>, JsonVal, u64), ExtErr> {
    if body.is_empty() || body.len() > MAX_FRAME {
        return Err(ExtErr::BadImage("image frame too large".into()));
    }
    let deadline = cancel.effective_deadline(Instant::now() + timeout);
    let socket = connect_nonblocking_cancel(addr, deadline, cancel)?;
    let mut rpc = Rpc { socket, deadline, cancel };
    rpc.write_all(&(body.len() as u32).to_le_bytes())?;
    rpc.write_all(body)?;
    let mut size = [0u8; 4];
    rpc.read_exact(&mut size)?;
    let len = u32::from_le_bytes(size) as usize;
    if !(1..=MAX_HEADER).contains(&len) {
        return Err(invalid());
    }
    let mut header = vec![0; len];
    rpc.read_exact(&mut header)?;
    let h = parse_json(std::str::from_utf8(&header).map_err(|_| invalid())?).map_err(|_| invalid())?;
    let mut size = [0u8; 8];
    rpc.read_exact(&mut size)?;
    let payload = u64::from_le_bytes(size);
    if payload > MAX_FRAME as u64 {
        return Err(invalid());
    }
    match h.get("ok").and_then(JsonVal::as_bool) {
        Some(true) => Ok((rpc, h, payload)),
        Some(false) if payload == 0 && integer(h.get("code")) == Some(400) => Err(ExtErr::BadImage(
            h.get("error")
                .and_then(JsonVal::as_str)
                .unwrap_or("invalid image")
                .into(),
        )),
        _ => Err(invalid()),
    }
}

fn integer<T: std::str::FromStr>(v: Option<&JsonVal>) -> Option<T> {
    if let Some(JsonVal::Num(n)) = v {
        n.parse().ok()
    } else {
        None
    }
}

// vision_encoder.py::_decode_bytes sends the first eight SHA-256 bytes as a little-endian u64.
pub(crate) fn source_hash(raw: &[u8]) -> u64 {
    u64::from_le_bytes(crate::sha256::digest(&[raw])[..8].try_into().unwrap())
}

fn probe_with_cancel(addr: SocketAddr, timeout: Duration, cancel: CancelToken<'_>) -> Result<String, ExtErr> {
    let (_, h, n) = exchange(addr, timeout, br#"{"op":"id","touch_idle":true}"#, cancel)?;
    h.get("model_id")
        .and_then(JsonVal::as_str)
        // Opaque, case-sensitive pico-vision identity. Preserve printable bytes verbatim.
        .filter(|id| n == 0 && (1..=256).contains(&id.len()) && id.bytes().all(|b| (b' '..=b'~').contains(&b)))
        .map(str::to_owned)
        .ok_or_else(invalid)
}

fn probe(addr: SocketAddr, timeout: Duration) -> Result<String, ExtErr> {
    let never = AtomicBool::new(false);
    probe_with_cancel(addr, timeout, CancelToken::from_flag(&never))
}

fn append_base64(out: &mut Vec<u8>, raw: &[u8]) {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for chunk in raw.chunks(3) {
        let n = u32::from_be_bytes([
            0,
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ]);
        for i in 0..4 {
            out.push(if i <= chunk.len() {
                TABLE[((n >> (18 - i * 6)) & 63) as usize]
            } else {
                b'='
            })
        }
    }
}

/// Deterministic micro-batch planner enforcing ALL FOUR production limits simultaneously (MEDIUM-03):
///   - `MAX_SINGLE_RAW_BYTES = 16 MiB`
///   - `MAX_BATCH_IMAGES = 8`
///   - `MAX_BATCH_RAW_BYTES = 16 MiB`
///   - `MAX_BATCH_RESP_BYTES = 40 MiB` (BF16 payload = `span_tokens * 10240`, sealing at 4 full 1024-row images)
pub fn plan_micro_batches(items: &[(usize, u32)]) -> Result<Vec<Vec<usize>>, ExtErr> {
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    let mut cur_raw: usize = 0;
    let mut cur_resp: usize = 0;

    for (idx, &(raw_len, span_tokens)) in items.iter().enumerate() {
        if raw_len > MAX_SINGLE_RAW_BYTES {
            return Err(ExtErr::BadImage(format!(
                "single image raw size ({raw_len} B) exceeds limit ({MAX_SINGLE_RAW_BYTES} B)"
            )));
        }
        let resp_bytes = (span_tokens as usize)
            .checked_mul(BF16_ROW_BYTES)
            .ok_or_else(|| ExtErr::BadImage("image feature size overflow".into()))?;
        if resp_bytes > MAX_BATCH_RESP_BYTES {
            return Err(ExtErr::BadImage(format!(
                "single image feature size ({resp_bytes} B) exceeds batch response limit ({MAX_BATCH_RESP_BYTES} B)"
            )));
        }
        let fits = !cur.is_empty()
            && cur.len() < MAX_BATCH_IMAGES
            && cur_raw.saturating_add(raw_len) <= MAX_BATCH_RAW_BYTES
            && cur_resp.saturating_add(resp_bytes) <= MAX_BATCH_RESP_BYTES;
        if !fits && !cur.is_empty() {
            batches.push(std::mem::take(&mut cur));
            cur_raw = 0;
            cur_resp = 0;
        }
        cur.push(idx);
        cur_raw += raw_len;
        cur_resp += resp_bytes;
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    Ok(batches)
}

/// Single source of truth for external vision URL resolution (used by both engine startup
/// `external_vision_spool` mode selection in `main.rs` and `external_vision::init`).
/// Precedence: `DS41_EXTERNAL_VISION_URL` overrides `--external-vision-url`; an explicitly empty
/// env var disables external vision even when the CLI flag is present.
pub fn resolved_url(flag: Option<&str>) -> Result<Option<String>, String> {
    let url = match std::env::var("DS41_EXTERNAL_VISION_URL") {
        Ok(v) => v,
        Err(std::env::VarError::NotPresent) => flag.unwrap_or_default().to_string(),
        Err(_) => return Err("invalid DS41_EXTERNAL_VISION_URL".into()),
    };
    if url.is_empty() {
        Ok(None)
    } else {
        Ok(Some(url))
    }
}

/// Validates external vision endpoint URL syntax (`tcp://IP:PORT`) before loading the engine.
pub fn validate_url(url: &str) -> Result<(), String> {
    address(url).map(|_| ())
}

fn from_env(flag: Option<&str>) -> Result<Option<ExternalVision>, String> {
    fn env(key: &str) -> Result<String, String> {
        match std::env::var(key) {
            Ok(v) => Ok(v),
            Err(std::env::VarError::NotPresent) => Ok(String::new()),
            Err(_) => Err(format!("invalid {key}")),
        }
    }
    fn number(key: &str, default: u64) -> Result<u64, String> {
        let s = env(key)?;
        if s.is_empty() {
            return Ok(default);
        }
        s.parse::<u64>().map_err(|_| format!("invalid {key}"))
    }
    let Some(url) = resolved_url(flag)? else {
        return Ok(None);
    };
    let addr = address(&url)?;
    let timeout = Duration::from_millis(number("DS41_EXTERNAL_VISION_TIMEOUT_MS", DEFAULT_BATCH_TIMEOUT_MS)?);
    let probe_interval = Duration::from_millis(number("DS41_EXTERNAL_VISION_PROBE_INTERVAL_MS", DEFAULT_PROBE_INTERVAL_MS)?.max(100));
    let max_conc = number("DS41_EXTERNAL_VISION_MAX_CONCURRENCY", DEFAULT_MAX_CONCURRENCY as u64)? as usize;
    let max_queue = number("DS41_EXTERNAL_VISION_MAX_QUEUE", DEFAULT_MAX_QUEUE as u64)? as usize;
    if timeout.is_zero() || Instant::now().checked_add(timeout).is_none() {
        return Err("invalid DS41_EXTERNAL_VISION_TIMEOUT_MS".into());
    }

    // Startup decoupling (C01-C04): perform one quick initial probe (bounded by 2s),
    // but NEVER block or fail pure-text startup if pico-vision is unreachable!
    let client = ExternalVision::new_disconnected(addr, timeout, probe_interval, max_conc, max_queue);
    let init_budget = timeout.min(Duration::from_secs(2));
    if let Ok(model_id) = probe(addr, init_budget) {
        client.apply_probed_identity(model_id);
    } else {
        eprintln!(
            "ds41-serve: external vision backend {addr} unreachable at startup; pure-text serving enabled, background probe active every {}ms",
            probe_interval.as_millis()
        );
    }
    Ok(Some(client))
}

/// `flag` is `--external-vision-url`. The environment variable goes first, as in production.
pub fn init(flag: Option<&str>) -> Result<(), String> {
    if let Some(c) = from_env(flag)? {
        CLIENT.set(c).map_err(|_| "external vision already initialized")?;
        if let Some(global_client) = CLIENT.get() {
            global_client.spawn_background_probe();
        }
    }
    Ok(())
}

pub fn global() -> Option<&'static ExternalVision> {
    CLIENT.get()
}

pub fn resolve_or_defer_with_identity(
    raw: Vec<u8>,
    cache: &FeatureCache,
    vid: &VisionIdentitySnapshot,
) -> Result<PreparedImage, String> {
    if raw.len() > MAX_SINGLE_RAW_BYTES {
        return Err(format!(
            "single image raw size ({} B) exceeds limit ({MAX_SINGLE_RAW_BYTES} B)",
            raw.len()
        ));
    }
    let id = FeatureCache::source_id_for_identity(&vid.identity_sha256, &raw);
    // Retain `raw` EVEN on L1 hit until submission succeeds (DS41_OK) so rekey/reconstruct never loses bytes,
    // and never pin an L1 Arc<FeatureBuf> on PreparedImage (Phase A looks up L1 transiently only for WRITER_OWNED).
    if let Lookup::Hit(grid, _) | Lookup::Known(grid) = cache.lookup(&id) {
        let mut img = PreparedImage::deferred_external(grid, id, raw)?;
        img.identity_sha256 = Some(vid.identity_sha256);
        return Ok(img);
    }
    let (w, h) = vision::image_dimensions(&raw)?;
    let p = vision::plan_image_grid_1214(w, h)?;
    let mut img = PreparedImage::deferred_external(
        Grid {
            n_vit_h: p.n_vit_h,
            n_vit_w: p.n_vit_w,
            n_llm_h: p.n_llm_h,
            n_llm_w: p.n_llm_w,
            span_tokens: p.span_tokens,
        },
        id,
        raw,
    )?;
    img.identity_sha256 = Some(vid.identity_sha256);
    Ok(img)
}

impl ExternalVision {
    pub(crate) fn new_disconnected(
        addr: SocketAddr,
        timeout: Duration,
        probe_interval: Duration,
        max_conc: usize,
        max_queue: usize,
    ) -> Self {
        Self {
            addr,
            timeout,
            probe_interval,
            identity: RwLock::new(IdentityState::default()),
            probe_state: Mutex::new(ProbeState::default()),
            probe_cv: Condvar::new(),
            admission: RpcAdmission::new(max_conc, max_queue),
        }
    }

    fn spawn_background_probe(&'static self) {
        let _ = std::thread::Builder::new()
            .name("ds41-ext-vision-probe".to_string())
            .spawn(move || loop {
                std::thread::sleep(self.probe_interval);
                let _ = self.refresh_identity();
            });
    }

    /// The encoder as it was last seen, also while it is away: what is cached or in a reused prefix came from it.
    pub fn last_known_identity(&self) -> Option<Arc<VisionIdentitySnapshot>> {
        self.identity.read().unwrap_or_else(|e| e.into_inner()).current.clone()
    }

    #[cfg(test)]
    pub(crate) fn mark_unavailable_for_test(&self) {
        self.identity.write().unwrap_or_else(|e| e.into_inner()).available = false;
    }

    pub fn current_identity(&self) -> Option<Arc<VisionIdentitySnapshot>> {
        let g = self.identity.read().unwrap_or_else(|e| e.into_inner());
        if g.available {
            g.current.as_ref().map(Arc::clone)
        } else {
            None
        }
    }

    pub fn current_identity_gen(&self) -> u64 {
        self.identity.read().unwrap_or_else(|e| e.into_inner()).last_gen
    }

    /// Returns `(available, generation, model_id)` snapshot for `/health/vision` (M12).
    pub fn health_snapshot(&self) -> (bool, u64, String) {
        let g = self.identity.read().unwrap_or_else(|e| e.into_inner());
        let avail = g.available && g.current.is_some();
        match &g.current {
            Some(s) => (avail, s.gen, s.model_id.clone()),
            None => (false, g.last_gen, String::new()),
        }
    }

    /// Monotonically advances `(gen, identity_sha256)` ONLY when a freshly probed `model_id`
    /// differs from the currently active snapshot. Never decrements `gen` or regresses on stale replies!
    fn apply_probed_identity(&self, fresh_model_id: String) -> Arc<VisionIdentitySnapshot> {
        let mut g = self.identity.write().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if let Some(cur) = g.current.as_ref().map(Arc::clone) {
            if cur.model_id == fresh_model_id {
                g.available = true;
                g.last_probe_ok = Some(now);
                return cur;
            }
            REKEYS.fetch_add(1, Ordering::Relaxed);
        }
        let next_gen = g.last_gen.saturating_add(1).max(1);
        let snap = Arc::new(VisionIdentitySnapshot {
            gen: next_gen,
            identity_sha256: compute_identity_sha256(&fresh_model_id),
            model_id: fresh_model_id,
        });
        g.last_gen = next_gen;
        g.current = Some(Arc::clone(&snap));
        g.available = true;
        g.last_probe_ok = Some(now);
        snap
    }

    /// Serialized fresh probe against `pico-vision` (T08 / T23 / M01):
    /// Only one probe runs at a time; concurrent callers wait on `probe_cv` with bounded
    /// 20ms cancel polling (`<= 200ms` abort target) and NEVER overwrite global identity
    /// from an arbitrary late RPC response!
    pub fn refresh_identity(&self) -> Result<Arc<VisionIdentitySnapshot>, ExtErr> {
        let never = AtomicBool::new(false);
        self.refresh_identity_cancellable(&never)
    }

    pub fn refresh_identity_cancellable(
        &self,
        cancelled: &AtomicBool,
    ) -> Result<Arc<VisionIdentitySnapshot>, ExtErr> {
        self.refresh_identity_with_cancel(CancelToken::from_flag(cancelled))
    }

    pub fn refresh_identity_with_cancel(
        &self,
        cancel: CancelToken<'_>,
    ) -> Result<Arc<VisionIdentitySnapshot>, ExtErr> {
        if cancel.is_cancelled() {
            CANCELLED.fetch_add(1, Ordering::Relaxed);
            return Err(ExtErr::Unavailable("external vision request cancelled".into()));
        }
        let budget = self.timeout.min(Duration::from_secs(5));
        let deadline = cancel.effective_deadline(Instant::now() + budget);

        loop {
            let mut st = self.probe_state.lock().unwrap_or_else(|e| e.into_inner());
            if st.in_flight {
                let target_seq = st.seq;
                while st.in_flight && st.seq == target_seq {
                    if cancel.is_cancelled() {
                        CANCELLED.fetch_add(1, Ordering::Relaxed);
                        return Err(ExtErr::Unavailable("external vision request cancelled".into()));
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(ExtErr::Unavailable(
                            "vision_unavailable: identity probe timed out (Retry-After: 5)".into(),
                        ));
                    }
                    let slice = deadline
                        .saturating_duration_since(now)
                        .min(Duration::from_millis(POLL_SLICE_MS as u64));
                    let (ng, _) = self
                        .probe_cv
                        .wait_timeout(st, slice)
                        .unwrap_or_else(|e| e.into_inner());
                    st = ng;
                }
                if st.seq != target_seq {
                    if let Some(snap) = st.last_ok.as_ref().map(Arc::clone) {
                        return Ok(snap);
                    }
                    if st.last_cancelled {
                        // Leader was cancelled by its own caller; retry loop if we are still alive!
                        drop(st);
                        if cancel.is_cancelled() {
                            CANCELLED.fetch_add(1, Ordering::Relaxed);
                            return Err(ExtErr::Unavailable("external vision request cancelled".into()));
                        }
                        continue;
                    }
                    let msg = st
                        .last_err
                        .clone()
                        .unwrap_or_else(|| "vision_unavailable: probe failed (Retry-After: 5)".into());
                    return Err(ExtErr::Unavailable(msg));
                }
                continue;
            }

            // Become the single serialized probe leader.
            st.in_flight = true;
            drop(st);

            struct ProbeLeaderGuard<'a> {
                ev: &'a ExternalVision,
                completed: bool,
            }
            impl Drop for ProbeLeaderGuard<'_> {
                fn drop(&mut self) {
                    if !self.completed {
                        let mut st = self.ev.probe_state.lock().unwrap_or_else(|e| e.into_inner());
                        st.in_flight = false;
                        st.seq = st.seq.saturating_add(1);
                        st.last_ok = None;
                        st.last_cancelled = true;
                        st.last_err = Some("external vision probe aborted".into());
                        self.ev.probe_cv.notify_all();
                    }
                }
            }
            let mut leader_guard = ProbeLeaderGuard { ev: self, completed: false };

            let rem = deadline.saturating_duration_since(Instant::now());
            let probe_res = if rem.is_zero() {
                Err(ExtErr::Unavailable("identity probe timed out".into()))
            } else {
                probe_with_cancel(self.addr, rem, cancel)
            };

            let was_cancelled = cancel.is_cancelled();
            match probe_res {
                Ok(model_id) => {
                    let snap = self.apply_probed_identity(model_id);
                    let mut st = self.probe_state.lock().unwrap_or_else(|e| e.into_inner());
                    st.in_flight = false;
                    st.seq = st.seq.saturating_add(1);
                    st.last_ok = Some(Arc::clone(&snap));
                    st.last_err = None;
                    st.last_cancelled = false;
                    leader_guard.completed = true;
                    self.probe_cv.notify_all();
                    return Ok(snap);
                }
                Err(e) => {
                    if !was_cancelled {
                        let mut g = self.identity.write().unwrap_or_else(|e| e.into_inner());
                        g.available = false;
                    } else {
                        CANCELLED.fetch_add(1, Ordering::Relaxed);
                    }
                    let msg = if was_cancelled {
                        "external vision request cancelled".to_string()
                    } else {
                        format!("vision_unavailable: {} (Retry-After: 5)", e.message())
                    };
                    let mut st = self.probe_state.lock().unwrap_or_else(|e| e.into_inner());
                    st.in_flight = false;
                    st.seq = st.seq.saturating_add(1);
                    st.last_ok = None;
                    st.last_err = Some(msg.clone());
                    st.last_cancelled = was_cancelled;
                    leader_guard.completed = true;
                    self.probe_cv.notify_all();
                    return Err(ExtErr::Unavailable(msg));
                }
            }
        }
    }

    #[allow(dead_code)]
    pub fn require_identity(&self) -> Result<Arc<VisionIdentitySnapshot>, ExtErr> {
        let never = AtomicBool::new(false);
        self.require_identity_with_cancel(CancelToken::from_flag(&never))
    }

    pub fn require_identity_with_cancel(
        &self,
        cancel: CancelToken<'_>,
    ) -> Result<Arc<VisionIdentitySnapshot>, ExtErr> {
        if cancel.is_cancelled() {
            CANCELLED.fetch_add(1, Ordering::Relaxed);
            return Err(ExtErr::Unavailable("external vision request cancelled".into()));
        }
        if let Some(snap) = self.current_identity() {
            return Ok(snap);
        }
        self.refresh_identity_with_cancel(cancel)
    }

    /// Streaming micro-batch encoder for DiskImageSpool:
    /// Encodes ONLY the specified deduplicated `target_indices` subset under immutable `req_vid`,
    /// reserving BF16 host memory ONLY for the single active micro-batch (`<= 40 MiB` under the
    /// 256 MiB aggregate vision host budget), invoking `on_batch` immediately so the caller commits
    /// each micro-batch to Spool and drops transient BF16 buffers before encoding the next batch.
    pub fn encode_streaming_batches_for_identity_with_cancel<F>(
        &self,
        req_vid: &VisionIdentitySnapshot,
        images: &[PreparedImage],
        target_indices: &[usize],
        cache: &FeatureCache,
        cancel: CancelToken<'_>,
        mut on_batch: F,
    ) -> Result<(), ExtErr>
    where
        F: FnMut(&[(usize, SourceId, Arc<FeatureBuf>)]) -> Result<(), ExtErr>,
    {
        if images.is_empty() || target_indices.is_empty() {
            return Ok(());
        }
        if cancel.is_cancelled() {
            CANCELLED.fetch_add(1, Ordering::Relaxed);
            return Err(ExtErr::Unavailable("external vision request cancelled".into()));
        }
        if self.current_identity_gen() > req_vid.gen {
            return Err(ExtErr::Identity);
        }

        let mut unique_indices: Vec<usize> = Vec::new();
        let mut seen: std::collections::HashSet<SourceId> = std::collections::HashSet::new();
        for &idx in target_indices {
            if idx >= images.len() || images[idx].features.is_some() {
                continue;
            }
            if seen.insert(images[idx].source_id) {
                unique_indices.push(idx);
            }
        }
        if unique_indices.is_empty() {
            return Ok(());
        }

        let batch_meta: Vec<(usize, u32)> = unique_indices
            .iter()
            .map(|&idx| (images[idx].raw_bytes().len(), images[idx].span_tokens))
            .collect();
        let planned_batches = plan_micro_batches(&batch_meta)?;

        REQUESTS.fetch_add(1, Ordering::Relaxed);
        IMAGES.fetch_add(unique_indices.len() as u64, Ordering::Relaxed);

        for batch_positions in planned_batches {
            if cancel.is_cancelled() {
                CANCELLED.fetch_add(1, Ordering::Relaxed);
                return Err(ExtErr::Unavailable("external vision request cancelled".into()));
            }
            if self.current_identity_gen() > req_vid.gen {
                return Err(ExtErr::Identity);
            }
            let batch_img_idxs: Vec<usize> = batch_positions.iter().map(|&p| unique_indices[p]).collect();
            let batch_pics: Vec<Picture<'_>> = batch_img_idxs
                .iter()
                .map(|&i| Picture {
                    raw: images[i].raw_bytes(),
                    grid: images[i].grid(),
                    source_id: images[i].source_id,
                })
                .collect();
            let result = self.execute_single_batch_streaming(req_vid, &batch_pics, cancel);
            match result {
                Ok((staged, _resp_res)) => {
                    let mut batch_out: Vec<(usize, SourceId, Arc<FeatureBuf>)> =
                        Vec::with_capacity(batch_img_idxs.len());
                    for (&img_idx, buf) in batch_img_idxs.iter().zip(staged) {
                        let img = &images[img_idx];
                        if self.current_identity_gen() == req_vid.gen {
                            cache.admit_shared(img.source_id, img.grid(), Some(Arc::clone(&buf)));
                        }
                        batch_out.push((img_idx, img.source_id, buf));
                    }
                    on_batch(&batch_out)?;
                    // Drop `batch_out` and `_resp_res` BEFORE starting the next micro-batch!
                }
                Err(err) => {
                    ERRORS.fetch_add(1, Ordering::Relaxed);
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    fn execute_single_batch_streaming(
        &self,
        req_vid: &VisionIdentitySnapshot,
        batch: &[Picture<'_>],
        cancel: CancelToken<'_>,
    ) -> Result<(Vec<Arc<FeatureBuf>>, vision::VisionHostReservation), ExtErr> {
        let deadline = cancel.effective_deadline(Instant::now() + self.timeout);
        let _permit = self.admission.acquire(deadline, cancel)?;

        if cancel.is_cancelled() {
            CANCELLED.fetch_add(1, Ordering::Relaxed);
            return Err(ExtErr::Unavailable("external vision request cancelled".into()));
        }

        let (mut rpc, h, payload) = {
            let capacity = 13
                + batch
                    .iter()
                    .map(|p| 12 + p.raw.len().div_ceil(3) * 4)
                    .sum::<usize>();
            if capacity > MAX_FRAME {
                return Err(ExtErr::BadImage("image frame too large".into()));
            }
            // Reserve transient base64 request staging against the 256 MiB host vision cap,
            // releasing it BEFORE reading the BF16 response payload.
            let _req_res = vision::VisionHostReservation::try_reserve(capacity)
                .map_err(|e| ExtErr::Unavailable(format!("vision_overloaded: {e}")))?;
            let mut body = Vec::with_capacity(capacity);
            body.extend_from_slice(br#"{"images":["#);
            for (bi, picture) in batch.iter().enumerate() {
                if bi > 0 {
                    body.push(b',');
                }
                body.extend_from_slice(br#"{"data":""#);
                append_base64(&mut body, picture.raw);
                body.extend_from_slice(br#""}"#);
            }
            body.extend_from_slice(b"]}");

            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(ExtErr::Unavailable("external vision batch timed out".into()));
            }
            exchange(self.addr, rem, &body, cancel)?
        };

        // NEVER overwrite global identity directly from RPC response!
        // Discard response without writing cache, then perform a serialized fresh probe.
        if h.get("model_id").and_then(JsonVal::as_str) != Some(req_vid.model_id.as_str()) {
            MISMATCH.fetch_add(1, Ordering::Relaxed);
            drop(rpc);
            drop(_permit);
            let _ = self.refresh_identity_with_cancel(cancel);
            return Err(ExtErr::Identity);
        }

        let meta = h.get("images").and_then(JsonVal::as_arr).ok_or_else(invalid)?;
        let expected = batch
            .iter()
            .map(|p| u64::from(p.grid.span_tokens) * FEATURE_DIM as u64 * 2)
            .sum::<u64>();
        if meta.len() != batch.len() || payload != expected {
            return Err(invalid());
        }
        for (p, m) in batch.iter().zip(meta) {
            let grid = m.get("grid").and_then(JsonVal::as_arr).ok_or_else(invalid)?;
            let dims = [p.grid.n_vit_h, p.grid.n_vit_w, p.grid.n_llm_h, p.grid.n_llm_w];
            if integer(m.get("rows")) != Some(p.grid.span_tokens)
                || grid.len() != 4
                || grid.iter().zip(dims).any(|(v, d)| integer(Some(v)) != Some(d))
                || integer(m.get("bytes")) != Some(p.raw.len())
                || integer(m.get("hash")) != Some(source_hash(p.raw))
            {
                return Err(invalid());
            }
        }

        // Reserve transient BF16 micro-batch buffer (<= 40 MiB) under 256 MiB host vision budget.
        let resp_res = vision::VisionHostReservation::try_reserve(expected as usize)
            .map_err(|e| ExtErr::Unavailable(format!("vision_overloaded: {e}")))?;

        let mut staged = Vec::with_capacity(batch.len());
        for p in batch {
            let mut buf = FeatureBuf::zeroed(p.grid.span_tokens as usize * FEATURE_DIM)
                .ok_or_else(|| ExtErr::Unavailable("external vision buffer allocation failed".into()))?;
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), buf.bytes() as usize)
            };
            rpc.read_exact(bytes)?;
            if cfg!(target_endian = "big") {
                for v in buf.as_mut_slice() {
                    *v = u16::from_le(*v);
                }
            }
            staged.push(Arc::new(buf));
        }

        if self.current_identity_gen() > req_vid.gen {
            return Err(ExtErr::Identity);
        }
        Ok((staged, resp_res))
    }

    /// The rows of these pictures, in their order. The same picture is sent once.
    fn encode(
        &self,
        seen: &VisionIdentitySnapshot,
        pictures: &[Picture<'_>],
        cancel: CancelToken<'_>,
    ) -> Result<Vec<Arc<FeatureBuf>>, ExtErr> {
        let mut first: HashMap<SourceId, usize> = HashMap::new();
        let mut unique: Vec<Picture<'_>> = Vec::new();
        for p in pictures {
            first.entry(p.source_id).or_insert_with(|| {
                unique.push(*p);
                unique.len() - 1
            });
        }
        let sizes: Vec<(usize, u32)> = unique.iter().map(|p| (p.raw.len(), p.grid.span_tokens)).collect();
        REQUESTS.fetch_add(1, Ordering::Relaxed);
        IMAGES.fetch_add(unique.len() as u64, Ordering::Relaxed);
        let mut rows = Vec::with_capacity(unique.len());
        for batch in plan_micro_batches(&sizes)? {
            let batch: Vec<Picture<'_>> = batch.into_iter().map(|i| unique[i]).collect();
            rows.extend(self.execute_single_batch(seen, &batch, cancel).inspect_err(|_| {
                ERRORS.fetch_add(1, Ordering::Relaxed);
            })?);
        }
        Ok(pictures.iter().map(|p| Arc::clone(&rows[first[&p.source_id]])).collect())
    }

    fn execute_single_batch(
        &self,
        req_vid: &VisionIdentitySnapshot,
        batch: &[Picture<'_>],
        cancel: CancelToken<'_>,
    ) -> Result<Vec<Arc<FeatureBuf>>, ExtErr> {
        let deadline = cancel.effective_deadline(Instant::now() + self.timeout);
        let _permit = self.admission.acquire(deadline, cancel)?;

        if cancel.is_cancelled() {
            CANCELLED.fetch_add(1, Ordering::Relaxed);
            return Err(ExtErr::Unavailable("external vision request cancelled".into()));
        }

        let (mut rpc, h, payload) = {
            let capacity = 13
                + batch
                    .iter()
                    .map(|p| 12 + p.raw.len().div_ceil(3) * 4)
                    .sum::<usize>();
            if capacity > MAX_FRAME {
                return Err(ExtErr::BadImage("image frame too large".into()));
            }
            let _room = room(capacity)?;
            let mut body = Vec::with_capacity(capacity);
            body.extend_from_slice(br#"{"images":["#);
            for (bi, picture) in batch.iter().enumerate() {
                if bi > 0 {
                    body.push(b',');
                }
                body.extend_from_slice(br#"{"data":""#);
                append_base64(&mut body, picture.raw);
                body.extend_from_slice(br#""}"#);
            }
            body.extend_from_slice(b"]}");

            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(ExtErr::Unavailable("external vision batch timed out".into()));
            }
            exchange(self.addr, rem, &body, cancel)?
            // `body` and its room are given back before the rows arrive.
        };

        // T08 / T23: NEVER overwrite global identity directly from RPC response!
        // Discard response without writing cache, then perform a serialized fresh probe.
        if h.get("model_id").and_then(JsonVal::as_str) != Some(req_vid.model_id.as_str()) {
            MISMATCH.fetch_add(1, Ordering::Relaxed);
            drop(rpc);
            drop(_permit);
            let _ = self.refresh_identity_with_cancel(cancel);
            return Err(ExtErr::Identity);
        }

        let meta = h.get("images").and_then(JsonVal::as_arr).ok_or_else(invalid)?;
        let expected = batch
            .iter()
            .map(|p| u64::from(p.grid.span_tokens) * FEATURE_DIM as u64 * 2)
            .sum::<u64>();
        if meta.len() != batch.len() || payload != expected {
            return Err(invalid());
        }
        for (p, m) in batch.iter().zip(meta) {
            let grid = m.get("grid").and_then(JsonVal::as_arr).ok_or_else(invalid)?;
            let dims = [p.grid.n_vit_h, p.grid.n_vit_w, p.grid.n_llm_h, p.grid.n_llm_w];
            if integer(m.get("rows")) != Some(p.grid.span_tokens)
                || grid.len() != 4
                || grid.iter().zip(dims).any(|(v, d)| integer(Some(v)) != Some(d))
                || integer(m.get("bytes")) != Some(p.raw.len())
                || integer(m.get("hash")) != Some(source_hash(p.raw))
            {
                return Err(invalid());
            }
        }

        // Stage entire micro-batch before admitting anything (safe against mid-stream truncation/cancel).
        let mut staged = Vec::with_capacity(batch.len());
        for p in batch {
            let mut buf = FeatureBuf::zeroed(p.grid.span_tokens as usize * FEATURE_DIM)
                .ok_or_else(|| ExtErr::Unavailable("external vision buffer allocation failed".into()))?;
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), buf.bytes() as usize)
            };
            rpc.read_exact(bytes)?;
            if cfg!(target_endian = "big") {
                for v in buf.as_mut_slice() {
                    *v = u16::from_le(*v);
                }
            }
            staged.push(Arc::new(buf));
        }

        // Re-check generation freshness after payload read; if global moved on, refuse mixing!
        if self.current_identity_gen() > req_vid.gen {
            return Err(ExtErr::Identity);
        }
        Ok(staged)
    }
}

// ============================================================================
// Between a request and the client
// ============================================================================

/// What all requests together hold of base64 for the encoder and of rows that the engine has not taken yet: the largest
/// request (256 MiB of rows) and a few usual ones. The engine takes 256 MiB of rows at a time, whoever they belong to.
const MAX_HELD_BYTES: usize = 512 << 20;
static HELD_BYTES: AtomicUsize = AtomicUsize::new(0);

fn room(bytes: usize) -> Result<vision::VisionHostReservation, ExtErr> {
    vision::VisionHostGuard::try_reserve_in(&HELD_BYTES, bytes, MAX_HELD_BYTES)
        .map_err(|e| ExtErr::Unavailable(format!("vision_overloaded: {e}")))
}

/// The id of a source under the last known encoder, plus the `identity_sha256` it was bound to
/// so `submit_images_spool_two_phase_with_cancel` avoids re-hashing unchanged images in O(1).
pub fn source_id_with_identity(client: &ExternalVision, raw: &[u8]) -> (SourceId, Option<[u8; 32]>) {
    match client.last_known_identity() {
        Some(seen) => (
            FeatureCache::source_id_for_identity(&seen.identity_sha256, raw),
            Some(seen.identity_sha256),
        ),
        None => ([0; 32], None),
    }
}

/// The id of a source under the last known encoder. Without one: zero, which matches nothing, until `provide` asks again.
#[cfg(test)]
pub fn source_id(client: &ExternalVision, raw: &[u8]) -> SourceId {
    source_id_with_identity(client, raw).0
}

/// Encodes the pictures the engine asked for. `disconnected` and `deadline` are those of the request.
pub fn provide(
    client: &ExternalVision,
    pictures: &mut [Picture<'_>],
    deadline: Option<Instant>,
    disconnected: &dyn Fn() -> bool,
) -> Result<(Vec<Arc<FeatureBuf>>, vision::VisionHostReservation), vision::SubmitResolveError> {
    let gone = AtomicBool::new(false);
    let cancel = match deadline {
        Some(deadline) => CancelToken::with_live(&gone, disconnected, deadline),
        None => CancelToken::from_flag(&gone),
    };
    let result = (|| {
        let seen = client.require_identity_with_cancel(cancel)?;
        for p in pictures.iter_mut() {
            let id = FeatureCache::source_id_for_identity(&seen.identity_sha256, p.raw);
            // Another encoder than the one that the ids of this request were made for: other images of it may be cached or in
            // the prefix under the old one. A new request has all its ids from the new one.
            if p.source_id != id && p.source_id != [0; 32] {
                return Err(ExtErr::Identity);
            }
            p.source_id = id;
        }
        let rows = pictures.iter().map(|p| p.grid.span_tokens as usize * BF16_ROW_BYTES).sum();
        let room = room(rows)?;
        Ok((client.encode(&seen, pictures, cancel)?, room))
    })();
    result.map_err(|err| {
        if disconnected() {
            return vision::SubmitResolveError::Disconnected;
        }
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return vision::SubmitResolveError::TimedOut;
        }
        let rc = if matches!(err, ExtErr::BadImage(_)) { BAD_IMAGE } else { UNAVAILABLE };
        LAST_ERROR.with(|e| *e.borrow_mut() = err.message().to_string());
        vision::SubmitResolveError::Engine(rc)
    })
}

/// Codes that no engine has, for `refused`. The text of the error is the last one of this thread.
const UNAVAILABLE: i32 = -2_000_000;
const BAD_IMAGE: i32 = -2_000_001;

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

/// The answer to a submit that failed in `provide`.
pub fn refused(rc: i32, anthropic: bool) -> Option<String> {
    let text = LAST_ERROR.with(|e| e.borrow().clone());
    match rc {
        UNAVAILABLE => Some(unavailable(&text, anthropic)),
        BAD_IMAGE if anthropic => Some(crate::anthropic_invalid_error(&text)),
        BAD_IMAGE => Some(crate::http_json_error("400 Bad Request", &format!(r#"{{"error":"{}"}}"#, crate::json_escape(&text)))),
        _ => None,
    }
}

/// 503 and Retry-After: the router and the clients know this one as "the encoder is away".
pub fn unavailable(text: &str, anthropic: bool) -> String {
    let text = crate::json_escape(text);
    let body = if anthropic {
        format!(r#"{{"type":"error","error":{{"type":"overloaded_error","message":"{text}"}}}}"#)
    } else {
        format!(r#"{{"error":{{"message":"{text}","type":"server_error","code":"vision_unavailable"}}}}"#)
    };
    crate::http_json_error("503 Service Unavailable", &body).replacen("\r\n", "\r\nRetry-After: 1\r\n", 1)
}

/// `GET /health/vision` while an encoder is configured. The gates of the rings compare `mode` with `external_spool`: it is the
/// name for an external encoder there, also here without a spool.
pub fn health(client: &ExternalVision, vision_enabled: bool) -> (bool, String) {
    let (available, generation, model_id) = client.health_snapshot();
    let ready = available && vision_enabled;
    let state = if ready { r#""status":"ok","ready":true"# } else { r#""status":"error","ready":false"# };
    let error = if ready { "" } else { r#","error":"external vision encoder unavailable""# };
    let body = format!(
        r#"{{{state},"vision_enabled":{vision_enabled},"external_vision":true,"mode":"external_spool","generation":{generation},"model_id":"{}"{error}}}"#,
        crate::json_escape(&model_id)
    );
    (ready, body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::{Preparing, SubmitResolveError};
    use crate::vision_cache::Grid;
    use std::net::TcpListener;
    use std::thread::{self, JoinHandle};

    const ID: &str = "pico-vision/v1:ViT-1214@gb10";
    const ID_V2: &str = "pico-vision/v2:ViT-1214@gb10-rekey";

    fn unseen(addr: SocketAddr, timeout: Duration) -> ExternalVision {
        ExternalVision::new_disconnected(addr, timeout, Duration::from_secs(5), DEFAULT_MAX_CONCURRENCY, DEFAULT_MAX_QUEUE)
    }

    fn client(addr: SocketAddr) -> ExternalVision {
        let c = unseen(addr, Duration::from_secs(3));
        c.apply_probed_identity(ID.into());
        c
    }

    /// A file and the size of the image in it.
    type Source = (Vec<u8>, Grid);

    fn source(raw: Vec<u8>) -> Source {
        let (w, h) = crate::image_head::dimensions(&raw).unwrap();
        let grid = vision::plan_image_grid_1214(w, h).unwrap().grid();
        (raw, grid)
    }

    fn png(w: u8, pixels: &[u8]) -> Vec<u8> {
        vision::decode_base64(&crate::tests::png_base64(u32::from(w), 2, pixels)).unwrap()
    }

    fn sources(n: u8) -> Vec<Source> {
        (2..2 + n).map(|w| source(png(w, &vec![0; 2 * (1 + 3 * w as usize)]))).collect()
    }

    fn pictures<'a>(sources: &'a [Source], model_id: &str) -> Vec<Picture<'a>> {
        let id = compute_identity_sha256(model_id);
        sources
            .iter()
            .map(|(raw, grid)| Picture { raw, grid: *grid, source_id: FeatureCache::source_id_for_identity(&id, raw) })
            .collect()
    }

    fn encode(c: &ExternalVision, sources: &[Source]) -> Result<Vec<Arc<FeatureBuf>>, ExtErr> {
        let never = AtomicBool::new(false);
        let seen = c.require_identity_with_cancel(CancelToken::from_flag(&never))?;
        c.encode(&seen, &pictures(sources, &seen.model_id), CancelToken::from_flag(&never))
    }

    /// An encoder for one connection.
    fn fake(reply: impl FnOnce(&mut TcpStream, JsonVal) + Send + 'static) -> (ExternalVision, JoinHandle<()>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let c = client(l.local_addr().unwrap());
        let handle = thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let request = received(&mut s);
            reply(&mut s, request);
            l.set_nonblocking(true).unwrap();
            assert_eq!(l.accept().unwrap_err().kind(), io::ErrorKind::WouldBlock);
        });
        (c, handle)
    }

    fn received(s: &mut TcpStream) -> JsonVal {
        let mut n = [0; 4];
        s.read_exact(&mut n).unwrap();
        let mut b = vec![0; u32::from_le_bytes(n) as usize];
        s.read_exact(&mut b).unwrap();
        parse_json(std::str::from_utf8(&b).unwrap()).unwrap()
    }

    fn header(s: &mut TcpStream, h: &str, n: u64) {
        s.write_all(&(h.len() as u32).to_le_bytes()).unwrap();
        s.write_all(h.as_bytes()).unwrap();
        s.write_all(&n.to_le_bytes()).unwrap();
    }

    fn success_for(sources: &[Source], model_id: &str) -> (String, u64) {
        let mut n = 0;
        let meta: Vec<String> = sources
            .iter()
            .map(|(raw, g)| {
                n += g.span_tokens as u64 * FEATURE_DIM as u64 * 2;
                format!(
                    r#"{{"rows":{},"grid":[{},{},{},{}],"bytes":{},"hash":{}}}"#,
                    g.span_tokens, g.n_vit_h, g.n_vit_w, g.n_llm_h, g.n_llm_w, raw.len(), source_hash(raw)
                )
            })
            .collect();
        (format!(r#"{{"ok":true,"model_id":"{model_id}","images":[{}]}}"#, meta.join(",")), n)
    }

    fn success(sources: &[Source]) -> (String, u64) {
        success_for(sources, ID)
    }

    /// Answers with the numbers 0 to 4095 again and again.
    fn good(sources: &[Source]) -> (ExternalVision, JoinHandle<()>) {
        let (h, n) = success(sources);
        let raws: Vec<_> = sources.iter().map(|s| s.0.clone()).collect();
        fake(move |s, r| {
            let recs = r.get("images").unwrap().as_arr().unwrap();
            assert_eq!(recs.len(), raws.len());
            for (rec, b) in recs.iter().zip(raws) {
                assert!(rec.get("url").is_none());
                assert_eq!(vision::decode_base64(rec.get("data").unwrap().as_str().unwrap()).unwrap(), b);
            }
            header(s, &h, n);
            let chunk: Vec<_> = (0..4096u16).flat_map(u16::to_le_bytes).collect();
            for i in (0..n as usize).step_by(chunk.len()) {
                s.write_all(&chunk[..chunk.len().min(n as usize - i)]).unwrap();
            }
            assert_eq!(s.read(&mut [0]).unwrap(), 0);
        })
    }

    #[test]
    fn e1_addresses_and_probe() {
        for src in ["tcp://127.0.0.1:18950", "http://[::1]:8"] {
            assert!(address(src).is_ok())
        }
        for src in ["tcp://localhost:80", "tcp://1.2.3.4", "https://1.2.3.4:8", "http://1.2.3.4:0"] {
            assert!(address(src).is_err())
        }
        let (c, t) = fake(|s, r| {
            assert_eq!(r.get("op").unwrap().as_str(), Some("id"));
            assert_eq!(r.get("touch_idle").unwrap().as_bool(), Some(true));
            header(s, &format!(r#"{{"ok":true,"model_id":"{ID}"}}"#), 0);
        });
        assert_eq!(probe(c.addr, c.timeout).unwrap(), ID);
        t.join().unwrap();
    }

    #[test]
    fn opaque_model_id_bounds() {
        for (id, ok) in [
            ("v".into(), true), ("a".repeat(64), true), ("~".repeat(256), true), (" V1 / weights:abc! ".into(), true),
            (String::new(), false), ("x".repeat(257), false), ("model\nid".into(), false), ("bad\x7f".into(), false), ("模型".into(), false),
        ] {
            let reply = format!(r#"{{"ok":true,"model_id":"{}"}}"#, crate::json_escape(&id));
            let (c, t) = fake(move |s, _| header(s, &reply, 0));
            let actual = probe(c.addr, c.timeout).ok();
            t.join().unwrap();
            assert_eq!(actual, ok.then_some(id));
        }
    }

    #[test]
    fn rows_arrive_in_the_order_of_the_images_and_the_same_image_is_sent_once() {
        let two = sources(2);
        assert_ne!(two[0].1.n_vit_w, two[1].1.n_vit_w);
        let (c, t) = good(&two);
        let again = [two[0].clone(), two[1].clone(), two[0].clone()];
        let rows = encode(&c, &again).unwrap();
        t.join().unwrap();
        for (j, &v) in rows[..2].iter().flat_map(|r| r.as_slice()).enumerate() {
            assert_eq!(v, (j % 4096) as u16)
        }
        assert!(Arc::ptr_eq(&rows[0], &rows[2]));

        let five = sources(5);
        let (c, t) = good(&five);
        assert_eq!(encode(&c, &five).unwrap().len(), 5);
        t.join().unwrap();
    }

    #[test]
    fn e4_invalid_metadata() {
        let one = sources(1);
        let (h, n) = success(&one);
        for (hdr, len) in [
            (h.replace("\"rows\":", "\"rows\":9"), n),
            (h.clone(), n - 1),
            (h.clone(), n + 1),
            (h.replace("\"grid\":[", "\"grid\":[9"), n),
            (h.replace("\"bytes\":", "\"bytes\":9"), n),
            (h.replace("\"bytes\"", "\"missing_bytes\""), n),
            (h.replace("\"hash\"", "\"missing_hash\""), n),
        ] {
            let (c, t) = fake(move |s, _| header(s, &hdr, len));
            assert_eq!(encode(&c, &one).unwrap_err().message(), invalid().message());
            t.join().unwrap();
        }
    }

    #[test]
    fn reordered_images_of_one_size_are_refused() {
        assert_eq!(source_hash(b"abc"), 0xeacf018fbf1678ba);
        let mut pixels = [0; 14];
        pixels[1] = 255;
        let mut two = vec![source(png(2, &[0; 14])), source(png(2, &pixels))];
        assert!(two[0].1 == two[1].1 && two[0].0.len() == two[1].0.len() && two[0].0 != two[1].0);
        let (h, n) = success(&two);
        two.swap(0, 1);
        let (c, t) = fake(move |s, _| header(s, &h, n));
        assert_eq!(encode(&c, &two).unwrap_err().message(), invalid().message());
        t.join().unwrap();
    }

    #[test]
    fn micro_batches() {
        // 4 full 1024-row images = 4 * 10 MiB = 40 MiB seal a batch; the 5th starts the next one.
        assert_eq!(plan_micro_batches(&[(100_000, 1024); 5]).unwrap(), [vec![0, 1, 2, 3], vec![4]]);
        let tiny = plan_micro_batches(&[(1024, 16); 9]).unwrap();
        assert_eq!(tiny.iter().map(Vec::len).collect::<Vec<_>>(), [8, 1]);
        assert!(matches!(plan_micro_batches(&[(MAX_SINGLE_RAW_BYTES + 1, 184)]), Err(ExtErr::BadImage(_))));
        assert_eq!(plan_micro_batches(&[(6 * 1024 * 1024, 184); 3]).unwrap(), [vec![0, 1], vec![2]]);
    }

    /// Accepts one connection and says nothing until it is told to stop.
    fn stalled() -> (SocketAddr, Arc<AtomicBool>, JoinHandle<()>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let server = thread::spawn(move || {
            let _s = l.accept().unwrap();
            while !stopped.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(10));
            }
        });
        (addr, stop, server)
    }

    #[test]
    fn a_client_that_leaves_ends_the_wait_within_200_ms() {
        let one = sources(1);
        let (addr, stop, server) = stalled();
        let c = client(addr);
        let start = Instant::now();
        let gone = || start.elapsed() > Duration::from_millis(40);
        let result = provide(&c, &mut pictures(&one, ID), Some(start + Duration::from_secs(60)), &gone);
        let took = start.elapsed();
        stop.store(true, Ordering::Release);
        server.join().unwrap();
        assert!(matches!(result, Err(SubmitResolveError::Disconnected)));
        assert!(took < Duration::from_millis(200), "{took:?}");
        assert_eq!(c.admission.inflight_count(), 0);

        // The deadline of the request ends it the same way.
        let (addr, stop, server) = stalled();
        let c = client(addr);
        let start = Instant::now();
        let result = provide(&c, &mut pictures(&one, ID), Some(start + Duration::from_millis(50)), &|| false);
        stop.store(true, Ordering::Release);
        server.join().unwrap();
        assert!(matches!(result, Err(SubmitResolveError::TimedOut)) && start.elapsed() < Duration::from_millis(250));
    }

    #[test]
    fn a_stalled_probe_ends_with_its_clients() {
        let (addr, stop, server) = stalled();
        let c = Arc::new(unseen(addr, Duration::from_secs(5)));
        let gone = Arc::new(AtomicBool::new(false));
        let wait = |ms| {
            thread::sleep(Duration::from_millis(ms));
            let (c, gone) = (Arc::clone(&c), Arc::clone(&gone));
            thread::spawn(move || {
                let start = Instant::now();
                (c.require_identity_with_cancel(CancelToken::from_flag(&gone)).is_err(), start.elapsed())
            })
        };
        let (leader, waiter) = (wait(0), wait(15));
        thread::sleep(Duration::from_millis(35));
        gone.store(true, Ordering::Release);
        for t in [leader, waiter] {
            let (failed, took) = t.join().unwrap();
            assert!(failed && took < Duration::from_millis(200), "{took:?}");
        }
        stop.store(true, Ordering::Release);
        server.join().unwrap();
    }

    #[test]
    fn error_codes_and_answers() {
        for code in [400, 503] {
            let (c, t) = fake(move |s, _| header(s, &format!(r#"{{"ok":false,"code":{code},"error":"no \"good\""}}"#), 0));
            let one = sources(1);
            let Err(SubmitResolveError::Engine(rc)) = provide(&c, &mut pictures(&one, ID), None, &|| false) else { panic!() };
            t.join().unwrap();
            for anthropic in [false, true] {
                let answer = refused(rc, anthropic).unwrap();
                let body = parse_json(answer.split_once("\r\n\r\n").unwrap().1).unwrap();
                assert!(body.get("error").is_some(), "{answer}");
                if code == 400 {
                    assert!(answer.starts_with("HTTP/1.1 400 ") && answer.contains(r#"no \"good\""#), "{answer}");
                } else {
                    assert!(answer.starts_with("HTTP/1.1 503 ") && answer.contains("\r\nRetry-After: 1\r\n"), "{answer}");
                    assert_eq!(body.get("error").unwrap().get("code").is_some(), !anthropic);
                }
            }
        }
        assert!([crate::ffi::DS41_ERR_OOM_FLOOR, crate::ffi::DS41_ERR_INTERNAL, 0, -1_000_300].iter().all(|&rc| refused(rc, false).is_none()));
    }

    #[test]
    fn e7_deadlines_and_truncation() {
        let two = sources(2);
        for stall in [true, false] {
            let (h, n) = success(&two);
            let (mut c, t) = fake(move |s, _| {
                if stall {
                    thread::sleep(Duration::from_millis(350));
                    return;
                }
                header(s, &h, n);
                s.write_all(&vec![0; n as usize - 1]).unwrap();
            });
            if stall {
                c.timeout = Duration::from_millis(80);
            }
            let start = Instant::now();
            assert!(matches!(encode(&c, &two), Err(ExtErr::Unavailable(_))));
            assert!(!stall || start.elapsed() < Duration::from_millis(300));
            t.join().unwrap();
        }
    }

    #[test]
    fn e8_untrusted_lengths() {
        let one = sources(1);
        for huge_header in [true, false] {
            let (h, _) = success(&one);
            let (c, t) = fake(move |s, _| {
                if huge_header {
                    s.write_all(&u32::MAX.to_le_bytes()).unwrap()
                } else {
                    header(s, &h, u64::MAX)
                }
            });
            assert!(matches!(encode(&c, &one), Err(ExtErr::Unavailable(_))));
            t.join().unwrap();
        }
    }

    /// The ids of a request are made when it arrives. An encoder that changed since then makes no rows for them.
    #[test]
    fn another_encoder_ends_the_request_and_the_next_one_works() {
        let one = sources(1);
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let c = client(l.local_addr().unwrap());
        let served = one.clone();
        let t = thread::spawn(move || {
            let (h, n) = success_for(&served, ID_V2);
            for _ in 0..3 {
                let (mut s, _) = l.accept().unwrap();
                if received(&mut s).get("op").is_some() {
                    header(&mut s, &format!(r#"{{"ok":true,"model_id":"{ID_V2}"}}"#), 0);
                } else {
                    header(&mut s, &h, n);
                    let _ = s.write_all(&vec![7; n as usize]);
                }
            }
        });
        let before = c.current_identity().unwrap();
        // The encoder answers with another name: its rows are thrown away, and it is asked for its name.
        let result = provide(&c, &mut pictures(&one, ID), None, &|| false);
        assert!(matches!(result, Err(SubmitResolveError::Engine(UNAVAILABLE))));
        let now = c.current_identity().unwrap();
        assert!(now.model_id == ID_V2 && now.gen == before.gen + 1);
        // An older request with an id of the old encoder gets nothing any more, without a call.
        assert!(provide(&c, &mut pictures(&one, ID), None, &|| false).is_err());
        // A request that came before the first answer of any encoder gets its id now.
        let mut unknown = pictures(&one, ID);
        unknown[0].source_id = [0; 32];
        let (rows, _room) = provide(&c, &mut unknown, None, &|| false).unwrap();
        assert!(rows[0].as_slice().iter().all(|&v| v == 0x0707));
        assert_eq!(unknown[0].source_id, FeatureCache::source_id_for_identity(&now.identity_sha256, &one[0].0));
        t.join().unwrap();
    }

    #[test]
    fn an_image_waits_as_a_file_and_not_as_pixels() {
        let c: &'static ExternalVision = Box::leak(Box::new(client("127.0.0.1:1".parse().unwrap())));
        let cache = FeatureCache::new(64 << 20, 0, false, Box::new(|| None));
        cache.activate(b"x");
        let request = Preparing::new(&|| false, 0);
        // 640 x 480, and nothing of it but the head: the encoder decodes it.
        let mut webp = b"RIFF\x16\0\0\0WEBPVP8 \x0a\0\0\0\0\0\0\x9d\x01\x2a".to_vec();
        webp.extend([640u16.to_le_bytes(), 480u16.to_le_bytes()].concat());
        let mut img = vision::resolve_external(&crate::tests::to_base64(&webp), c, &cache, &request).unwrap();
        let r = img.ffi_ref(false);
        assert!(r.patches_f32.is_null() && r.features_bf16.is_null() && r.features_out.is_null());
        assert_eq!(r.span_len, vision::plan_image_grid_1214(640, 480).unwrap().span_tokens);
        assert_eq!(r.source_id, source_id(c, &webp));
        // A second one finds the rows of the first one.
        cache.admit(r.source_id, vision::plan_image_grid_1214(640, 480).unwrap().grid(), FeatureBuf::zeroed(r.span_len as usize * FEATURE_DIM));
        let mut hit = vision::resolve_external(&crate::tests::to_base64(&webp), c, &cache, &request).unwrap();
        assert!(!hit.ffi_ref(false).features_bf16.is_null());
        for bad in [&b"GIF87a"[..], b"not an image", b""] {
            assert!(vision::resolve_external(&crate::tests::to_base64(bad), c, &cache, &request).is_err());
        }
    }

    #[test]
    fn which_images_are_left_out() {
        let left = |n: usize| {
            let request = Preparing::new(&|| false, 0);
            request.leave_out(n);
            (0..n).map(|_| request.leaves_out_next()).collect::<Vec<bool>>()
        };
        for n in [0, 1, 33, 128] {
            assert!(left(n).iter().all(|out| !out), "{n}");
        }
        for (n, out) in [(129, 32), (130, 32), (160, 32), (161, 64), (500, 384)] {
            let l = left(n);
            assert!(l.iter().enumerate().all(|(i, &o)| o == (16..16 + out).contains(&i)), "{n}");
            assert!(n - out <= vision::MAX_IMAGES_PER_REQUEST);
        }
        crate::xs_contract::set_images_omitted(0);
    }

    #[test]
    fn resolved_url_env_precedence_and_empty_disables_cli() {
        let prev = std::env::var_os("DS41_EXTERNAL_VISION_URL");
        // Unset env -> falls back to CLI flag
        std::env::remove_var("DS41_EXTERNAL_VISION_URL");
        assert_eq!(resolved_url(None).unwrap(), None);
        assert_eq!(resolved_url(Some("tcp://127.0.0.1:18950")).unwrap().as_deref(), Some("tcp://127.0.0.1:18950"));
        // Explicit empty env -> disables external vision even when CLI flag is set
        std::env::set_var("DS41_EXTERNAL_VISION_URL", "");
        assert_eq!(resolved_url(Some("tcp://127.0.0.1:18950")).unwrap(), None);
        // Non-empty env -> overrides CLI flag
        std::env::set_var("DS41_EXTERNAL_VISION_URL", "tcp://198.51.100.1:18950");
        assert_eq!(resolved_url(Some("tcp://127.0.0.1:18950")).unwrap().as_deref(), Some("tcp://198.51.100.1:18950"));
        match prev {
            Some(v) => std::env::set_var("DS41_EXTERNAL_VISION_URL", v),
            None => std::env::remove_var("DS41_EXTERNAL_VISION_URL"),
        }
    }
}
