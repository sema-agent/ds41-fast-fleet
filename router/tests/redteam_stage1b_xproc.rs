//! Stage 1B 独立双源对抗测试门 · 源 B：跨进程 Linux `/dev/shm`、崩溃恢复与并发竞态黑盒对抗。
//!
//! 只用公开 crate API + 真实回环 TCP/HTTP + 真实 Linux `/dev/shm` 临时页（`/dev/shm/rt1b-*.shm`，用完即删）。
//! 不读任何真实钥匙文件，所有钥匙均为本文件内的合成值。
//!
//! 运行（GB10 / Linux ARM64）：
//!   cargo test --test redteam_stage1b_xproc                 # 门内用例（应全绿）
//!   cargo test --test redteam_stage1b_xproc -- --ignored    # 发现项复现（`finding_*`，在 HEAD 9503b8b0d 上预期为红）
//!
//! 进程模型：
//! * 每个 Linux 用例先把自己按 `--exact` 重新拉起成独立子进程（带 `DSGB10_HOST_CREDIT_FLOOR_MIB=1`，
//!   避免改全局环境变量与并行用例互扰；父进程侧串行化，避免多个用例同时扰动 `MemAvailable`）。
//! * 「兄弟进程」也是本测试二进制按角色重入（`zz_rt1b_child_role_entry` + `RT1B_ROLE`）：
//!   - `hog`：经公开 API 占掉 `MemAvailable - 余量` 的信用，按 stdin 指令释放 / 重占；
//!   - `slotfill`：经公开 API 占满剩余的 64 个共享槽；
//!   - `mutex_holder`：按 4096B ABI 直接 mmap 同一页，持有鲁棒互斥锁 + 初始化 flock，并像 C 对端那样
//!     在锁内手写一个 `ALLOCATING` 租约槽，然后等父进程 `SIGKILL` / `SIGSTOP`。
//! * 共享页的「槽位归零」一律用原始 4096B 读盘（`read_raw`）在 ABI 层核对，不经过被测代码。

#![allow(dead_code, unused_imports, unused_variables, unused_mut, clippy::all)]

use deepseek_router::auth::{parse_allowed_worker_urls, ConsumerKey, ControlPlaneKey, KeyStore};
use deepseek_router::engine::WorkerHealthState;
use deepseek_router::host_credit::HostCreditShm;
use deepseek_router::server::{AppState, RouterConfig, RouterServer};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

const MIB: usize = 1 << 20;
const MODEL: &str = "deepseek-flash";
const LANE: &str = "rt1b-lane-synthetic-key-0b5e7a";
const K_A: &str = "rt1b-consumer-a-synthetic-71c2d9";
const K_B: &str = "rt1b-consumer-b-synthetic-8d13ea";
const K_C: &str = "rt1b-consumer-c-synthetic-9e24fb";
const K_ADMIN: &str = "rt1b-admin-synthetic-key-a0350c";
const MODELS_BODY: &str = r#"{"object":"list","data":[{"id":"deepseek-flash"}]}"#;
const OK_BODY: &[u8] = br#"{"id":"rt1b","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"completion_tokens":1}}"#;
const LAST_CHUNK: &[u8] = b"0\r\n\r\n";

// =============================================================================================
// Generic HTTP helpers (independent implementation; nothing copied from tests/integration.rs)
// =============================================================================================

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn dechunk(mut b: &[u8]) -> (Vec<u8>, bool) {
    let mut out = Vec::new();
    loop {
        let Some(p) = find(b, b"\r\n") else { return (out, false) };
        let line = std::str::from_utf8(&b[..p]).unwrap_or("x");
        let Ok(size) = usize::from_str_radix(line.split(';').next().unwrap_or("x").trim(), 16) else {
            return (out, false);
        };
        b = &b[p + 2..];
        if size == 0 {
            return (out, true);
        }
        if b.len() < size + 2 {
            out.extend_from_slice(b);
            return (out, false);
        }
        out.extend_from_slice(&b[..size]);
        b = &b[size + 2..];
    }
}

#[derive(Debug, Clone)]
struct Resp {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    complete: bool,
}

impl Resp {
    fn header(&self, n: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == n).map(|(_, v)| v.as_str())
    }
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

fn parse_resp(raw: &[u8]) -> Option<Resp> {
    let p = find(raw, b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..p]).into_owned();
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next()?.split(' ').nth(1)?.parse().ok()?;
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':').map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string())))
        .collect();
    let rest = &raw[p + 4..];
    let chunked = headers
        .iter()
        .any(|(k, v)| k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked"));
    let (body, complete) = if chunked { dechunk(rest) } else { (rest.to_vec(), true) };
    Some(Resp { status, headers, body, complete })
}

async fn read_until_eof(s: &mut TcpStream, timeout: Duration) -> Vec<u8> {
    let mut buf = Vec::new();
    let _ = tokio::time::timeout(timeout, s.read_to_end(&mut buf)).await;
    buf
}

/// Read only up to the end of the response head (the router may answer before the body was sent).
async fn read_head_only(s: &mut TcpStream, timeout: Duration) -> Option<Resp> {
    let fut = async {
        let mut buf = Vec::new();
        loop {
            if let Some(p) = find(&buf, b"\r\n\r\n") {
                return parse_resp(&buf[..p + 4]);
            }
            let mut tmp = [0u8; 4096];
            match s.read(&mut tmp).await {
                Ok(0) | Err(_) => return None,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
            }
        }
    };
    tokio::time::timeout(timeout, fut).await.ok().flatten()
}

fn req_head(addr: SocketAddr, key: &str, framing: &str) -> String {
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nConnection: close\r\n{framing}\r\n"
    )
}

fn chunk(data: &[u8]) -> Vec<u8> {
    let mut v = format!("{:x}\r\n", data.len()).into_bytes();
    v.extend_from_slice(data);
    v.extend_from_slice(b"\r\n");
    v
}

async fn post_cl(addr: SocketAddr, key: &str, body: &[u8], timeout: Duration) -> Resp {
    let raw = post_cl_raw(addr, key, body, timeout).await;
    parse_resp(&raw).unwrap_or_else(|| panic!("no HTTP response from router ({} raw bytes)", raw.len()))
}

/// Like `post_cl`, but `None` when the router closed / reset without a readable response (an early
/// fail-closed answer to a large upload can be lost to the TCP RST caused by the unread body).
async fn post_cl_opt(addr: SocketAddr, key: &str, body: &[u8], timeout: Duration) -> Option<Resp> {
    parse_resp(&post_cl_raw(addr, key, body, timeout).await)
}

async fn post_cl_raw(addr: SocketAddr, key: &str, body: &[u8], timeout: Duration) -> Vec<u8> {
    let mut s = TcpStream::connect(addr).await.expect("connect router");
    let head = req_head(addr, key, &format!("Content-Length: {}\r\n", body.len()));
    s.write_all(head.as_bytes()).await.expect("write request head");
    let _ = s.write_all(body).await;
    read_until_eof(&mut s, timeout).await
}

async fn post(addr: SocketAddr, key: &str, body: &[u8]) -> Resp {
    post_cl(addr, key, body, Duration::from_secs(60)).await
}

async fn post_chunked(addr: SocketAddr, key: &str, body: &[u8]) -> Resp {
    let mut s = TcpStream::connect(addr).await.expect("connect router");
    let mut pkt = req_head(addr, key, "Transfer-Encoding: chunked\r\n").into_bytes();
    pkt.extend_from_slice(&chunk(body));
    pkt.extend_from_slice(LAST_CHUNK);
    let _ = s.write_all(&pkt).await;
    let raw = read_until_eof(&mut s, Duration::from_secs(60)).await;
    parse_resp(&raw).unwrap_or_else(|| panic!("no HTTP response to chunked request ({} raw bytes)", raw.len()))
}

/// A chunked upload whose head and first half are sent, the rest held back by the caller.
async fn open_held_chunked(addr: SocketAddr, key: &str, tag: &str) -> (TcpStream, Vec<u8>) {
    let body = chat_200b(tag);
    let (a, b) = body.split_at(body.len() / 2);
    let mut s = TcpStream::connect(addr).await.expect("connect router");
    let mut pkt = req_head(addr, key, "Transfer-Encoding: chunked\r\n").into_bytes();
    pkt.extend_from_slice(&chunk(a));
    s.write_all(&pkt).await.expect("write held chunked head");
    let mut tail = chunk(b);
    tail.extend_from_slice(LAST_CHUNK);
    (s, tail)
}

/// Blocking client on a std thread (used where tokio workers may be blocked by the system under test).
fn std_request(addr: SocketAddr, raw: &[u8], timeout: Duration) -> Option<u16> {
    use std::io::{Read, Write};
    let mut s = std::net::TcpStream::connect_timeout(&addr, timeout).ok()?;
    s.set_read_timeout(Some(timeout)).ok()?;
    s.set_write_timeout(Some(timeout)).ok()?;
    s.write_all(raw).ok()?;
    let start = Instant::now();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    loop {
        if let Some(p) = find(&buf, b"\r\n\r\n") {
            return parse_resp(&buf[..p + 4]).map(|r| r.status);
        }
        if start.elapsed() > timeout {
            return None;
        }
        match s.read(&mut tmp) {
            Ok(0) | Err(_) => return None,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
    }
}

fn chat(text: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": 1})).unwrap()
}

fn chat_stream(text: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": 8, "stream": true}))
        .unwrap()
}

/// A ~200-byte non-stream chat body.
fn chat_200b(tag: &str) -> Vec<u8> {
    let mut t = format!("rt1b-small-{tag}-");
    loop {
        let b = chat(&t);
        if b.len() >= 200 {
            return b;
        }
        t.push('x');
    }
}

/// A valid JSON chat body of exactly `total` bytes (one big folded string).
fn big_chat(total: usize) -> Vec<u8> {
    // Wrap large payload inside a data:image/png;base64 URL so the router folds it via the
    // base64 image path rather than rejecting it at the 16 MiB plain-text parser arena limit.
    let pre = format!(
        "{{\"model\":\"{MODEL}\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/png;base64,"
    );
    let post = "\"}}]}],\"max_tokens\":1}";
    let fill = total.saturating_sub(pre.len() + post.len());
    let mut v = Vec::with_capacity(pre.len() + fill + post.len());
    v.extend_from_slice(pre.as_bytes());
    v.resize(pre.len() + fill, b'A');
    v.extend_from_slice(post.as_bytes());
    v
}

fn metric(text: &str, key: &str) -> f64 {
    text.lines()
        .find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix(' ')).and_then(|v| v.trim().parse::<f64>().ok()))
        .unwrap_or(0.0)
}

async fn wait_until(what: &str, timeout: Duration, mut f: impl FnMut() -> bool) {
    let end = Instant::now() + timeout;
    while !f() {
        if Instant::now() >= end {
            panic!("timed out waiting for: {what}");
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn assert_all_released(st: &AppState) {
    wait_until("router budgets / counters back to zero", Duration::from_secs(15), || {
        st.active_requests() == 0
            && st.inflight_body_bytes() == 0
            && st.inflight_response_bytes() == 0
            && st.parse_tasks_inflight() == 0
    })
    .await;
}

fn v2_load(credit_gib: f64) -> String {
    let at = deepseek_router::engine::wall_unix_now_s();
    let hosts: Vec<Value> = (0..4)
        .map(|r| json!({"host": format!("r{r}"), "at": at, "fresh": true, "mem_avail_gib": 6.0, "mem_credit_gib": credit_gib}))
        .collect();
    json!({"schema_version": 2, "engine_load_supported": true, "engine_gen": "5eedfacecafe0001",
        "min_mem_credit_gib": credit_gib, "max_slots": 4, "active_slots": 0, "queued_reqs": 0,
        "maint": false, "hosts": hosts})
    .to_string()
}

// =============================================================================================
// Mock engine
// =============================================================================================

#[derive(Clone)]
enum Up {
    Json { status: u16, body: Vec<u8>, delay: Duration },
    /// chunked SSE; every `(delay_before, raw_event_bytes)` becomes its own HTTP chunk / TCP write
    Sse(Vec<(Duration, Vec<u8>)>),
    /// 200 head announcing `announce` body bytes, then only `send` bytes and close
    Truncated { announce: usize, send: usize },
}

fn ok_json() -> Up {
    Up::Json { status: 200, body: OK_BODY.to_vec(), delay: Duration::ZERO }
}

struct MockSt {
    up: Mutex<Up>,
    load: Mutex<(u16, String)>,
    posts: AtomicUsize,
    post_body_bytes: AtomicUsize,
    /// bytes received on a connection that never formed a complete request head (partial first write)
    stray_bytes: AtomicUsize,
}

struct Mock {
    addr: SocketAddr,
    st: Arc<MockSt>,
    accept: Mutex<Option<JoinHandle<()>>>,
}

impl Mock {
    async fn start(up: Up) -> Arc<Mock> {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock engine");
        let addr = listener.local_addr().unwrap();
        let st = Arc::new(MockSt {
            up: Mutex::new(up),
            load: Mutex::new((404, String::new())),
            posts: AtomicUsize::new(0),
            post_body_bytes: AtomicUsize::new(0),
            stray_bytes: AtomicUsize::new(0),
        });
        let st2 = st.clone();
        let h = tokio::spawn(async move {
            loop {
                let Ok((s, _)) = listener.accept().await else { return };
                let _ = s.set_nodelay(true);
                tokio::spawn(mock_conn(s, st2.clone()));
            }
        });
        Arc::new(Mock { addr, st, accept: Mutex::new(Some(h)) })
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn set(&self, up: Up) {
        *self.st.up.lock().unwrap() = up;
    }

    fn set_load(&self, code: u16, body: impl Into<String>) {
        *self.st.load.lock().unwrap() = (code, body.into());
    }

    fn posts(&self) -> usize {
        self.st.posts.load(Ordering::SeqCst)
    }

    fn stray(&self) -> usize {
        self.st.stray_bytes.load(Ordering::SeqCst)
    }

    /// Close the listening socket: later connects are refused (live connections keep running).
    async fn stop(&self) {
        let h = self.accept.lock().unwrap().take();
        if let Some(h) = h {
            h.abort();
            let _ = h.await;
        }
    }
}

async fn write_simple(s: &mut TcpStream, status: u16, body: &[u8]) -> bool {
    let mut pkt =
        format!("HTTP/1.1 {status} RT\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", body.len())
            .into_bytes();
    pkt.extend_from_slice(body);
    s.write_all(&pkt).await.is_ok()
}

async fn mock_conn(mut s: TcpStream, st: Arc<MockSt>) {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let head_end = loop {
            if let Some(p) = find(&buf, b"\r\n\r\n") {
                break p;
            }
            let mut tmp = [0u8; 16 * 1024];
            match s.read(&mut tmp).await {
                Ok(0) | Err(_) => {
                    st.stray_bytes.fetch_add(buf.len(), Ordering::SeqCst);
                    return;
                }
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
            }
        };
        let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
        buf.drain(..head_end + 4);
        let mut lines = head.split("\r\n");
        let mut first = lines.next().unwrap_or("").split(' ');
        let method = first.next().unwrap_or("").to_string();
        let path = first.next().unwrap_or("").split('?').next().unwrap_or("").to_string();
        let hdrs: HashMap<String, String> = lines
            .filter_map(|l| l.split_once(':').map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string())))
            .collect();
        if method == "GET" {
            let (code, body): (u16, Vec<u8>) = match path.as_str() {
                "/health" => (200, br#"{"status":"ok"}"#.to_vec()),
                "/health/load" => {
                    let (c, b) = st.load.lock().unwrap().clone();
                    (c, b.into_bytes())
                }
                "/v1/models" => (200, MODELS_BODY.as_bytes().to_vec()),
                _ => (404, b"{}".to_vec()),
            };
            if !write_simple(&mut s, code, &body).await {
                return;
            }
            continue;
        }
        st.posts.fetch_add(1, Ordering::SeqCst);
        let cl: usize = hdrs.get("content-length").and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        let mut have = buf.len().min(cl);
        buf.drain(..have);
        let mut tmp = vec![0u8; 64 * 1024];
        while have < cl {
            let want = (cl - have).min(tmp.len());
            match s.read(&mut tmp[..want]).await {
                Ok(0) | Err(_) => return,
                Ok(n) => have += n,
            }
        }
        st.post_body_bytes.fetch_add(cl, Ordering::SeqCst);
        let up = st.up.lock().unwrap().clone();
        match up {
            Up::Json { status, body, delay } => {
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                if !write_simple(&mut s, status, &body).await {
                    return;
                }
            }
            Up::Sse(events) => {
                let head: &[u8] =
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
                if s.write_all(head).await.is_err() {
                    return;
                }
                for (d, ev) in events {
                    if !d.is_zero() {
                        tokio::time::sleep(d).await;
                    }
                    if s.write_all(&chunk(&ev)).await.is_err() {
                        return;
                    }
                }
                if s.write_all(LAST_CHUNK).await.is_err() {
                    return;
                }
            }
            Up::Truncated { announce, send } => {
                let mut pkt =
                    format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {announce}\r\n\r\n")
                        .into_bytes();
                pkt.extend(std::iter::repeat(b'{').take(send));
                let _ = s.write_all(&pkt).await;
                let _ = s.flush().await;
                return;
            }
        }
    }
}

// =============================================================================================
// Router harness
// =============================================================================================

fn keystore() -> KeyStore {
    let ck = |id: &str, secret: &str| ConsumerKey {
        key_id: id.to_string(),
        consumer: id.to_string(),
        allowed_models: None,
        allowed_lambdas: None,
        secret: secret.to_string(),
    };
    KeyStore::new(
        LANE.to_string(),
        vec![ck("ca", K_A), ck("cb", K_B), ck("cc", K_C)],
        vec![ControlPlaneKey { key_id: "adm".into(), name: "admin".into(), role: "admin".into(), secret: K_ADMIN.into() }],
        false,
    )
    .unwrap()
}

fn base_cfg() -> RouterConfig {
    let mut c = RouterConfig::default();
    c.host_credit_enabled = false;
    c.allow_unaligned_host_credit_floor = true;
    c.allow_legacy_unverified_credit = true;
    c.data_host = "127.0.0.1".into();
    c.data_port = 0;
    c.admin_host = "127.0.0.1".into();
    c.admin_port = 0;
    c.probe_interval = Duration::from_secs(3600);
    c.probe_timeout = Duration::from_secs(2);
    c.shutdown_drain_timeout = Duration::from_secs(5);
    c
}

struct H {
    server: Option<RouterServer>,
    st: Arc<AppState>,
    data: SocketAddr,
    mocks: Vec<Arc<Mock>>,
}

impl H {
    async fn shutdown(mut self) {
        if let Some(s) = self.server.take() {
            let _ = s.shutdown().await;
        }
    }
}

async fn start_router(cfg: RouterConfig, mocks: &[Arc<Mock>]) -> H {
    let csv: Vec<String> = mocks.iter().map(|m| m.url()).collect();
    let allowed = parse_allowed_worker_urls(&csv.join(",")).unwrap();
    let mut engine = cfg.build_engine(allowed, None, false, false).unwrap();
    for (i, m) in mocks.iter().enumerate() {
        engine.add_worker(&format!("w{i}"), &m.url(), vec![], Some(vec![0.0, 1.0]), cfg.models_ttl_s()).unwrap();
    }
    let server = RouterServer::start(cfg, keystore(), engine).await.expect("router start");
    let st = server.state().clone();
    let data = server.data_addr();
    H { server: Some(server), st, data, mocks: mocks.to_vec() }
}

fn worker(st: &AppState, id: &str) -> (usize, WorkerHealthState, usize) {
    st.with_engine(|e| {
        let w = &e.workers[id];
        (w.consecutive_conn_failures, w.state, w.local_inflight)
    })
}

// =============================================================================================
// Linux-only cross-process machinery
// =============================================================================================

#[cfg(target_os = "linux")]
mod lx {
    use super::*;
    use deepseek_router::host_credit::HostCreditLease;
    use std::io::{BufRead, BufReader, Write};
    use std::os::fd::AsRawFd;
    use std::path::{Path, PathBuf};
    use std::sync::mpsc;

    pub const ABI_SIZE: usize = 4096;
    pub const ABI_MAGIC: u64 = 0x4843524453474231;
    pub const SLOT_BASE: usize = 128;
    pub const SLOT_SIZE: usize = 56;
    pub const SLOTS: usize = 64;

    static SERIAL: Mutex<()> = Mutex::new(());
    static SEQ: AtomicUsize = AtomicUsize::new(0);

    /// Run `body` in an isolated re-exec of this test binary (exact test name, 1 MiB floor for the shared page).
    pub fn reexec_or_run(name: &str, body: impl FnOnce()) {
        if std::env::var_os("RT1B_ROLE").is_some() {
            return;
        }
        match std::env::var("RT1B_CHILD") {
            Ok(n) if n == name => {
                body();
                if let Some(marker) = std::env::var_os("RT1B_MARKER") {
                    std::fs::write(marker, b"ok").expect("write completion marker");
                }
                return;
            }
            Ok(_) => return,
            Err(_) => {}
        }
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let marker = std::env::temp_dir().join(format!(
            "rt1b-marker-{}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::SeqCst),
            name
        ));
        let _ = std::fs::remove_file(&marker);
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--nocapture", "--test-threads=1", "--include-ignored"])
            .env("RT1B_CHILD", name)
            .env("RT1B_MARKER", &marker)
            .env("DSGB10_HOST_CREDIT_FLOOR_MIB", "1")
            .env_remove("RT1B_ROLE")
            .stdin(Stdio::null())
            .spawn()
            .expect("re-exec test binary");
        let deadline = Instant::now() + Duration::from_secs(420);
        loop {
            if let Some(st) = child.try_wait().unwrap() {
                assert!(st.success(), "isolated run of {name} failed: {st:?}");
                break;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("isolated run of {name} exceeded 420 s");
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(marker.exists(), "isolated run of {name} did not execute the test body (filter mismatch?)");
        let _ = std::fs::remove_file(&marker);
    }

    pub fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build().unwrap()
    }

    /// A private 4096B host-credit page under `/dev/shm` (falls back to the temp dir), removed on drop.
    pub struct Page {
        pub path: PathBuf,
    }

    impl Page {
        pub fn new(tag: &str) -> Self {
            let dir = if Path::new("/dev/shm").is_dir() { PathBuf::from("/dev/shm") } else { std::env::temp_dir() };
            let path =
                dir.join(format!("rt1b-{tag}-{}-{}.shm", std::process::id(), SEQ.fetch_add(1, Ordering::SeqCst)));
            let _ = std::fs::remove_file(&path);
            Page { path }
        }
    }

    impl Drop for Page {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
            let _ = std::fs::remove_file(format!("{}.lock", self.path.display()));
        }
    }

    pub fn shm_cfg(page: &Page) -> RouterConfig {
        let mut c = base_cfg();
        c.host_credit_enabled = true;
        c.host_credit_shm = page.path.clone();
        c.max_body_bytes = 384 * MIB;
        c
    }

    pub fn self_pid() -> i32 {
        std::process::id() as i32
    }

    pub fn mem_available() -> u64 {
        std::fs::read_to_string("/proc/meminfo")
            .expect("read /proc/meminfo")
            .lines()
            .find_map(|l| {
                let mut it = l.strip_prefix("MemAvailable:")?.split_ascii_whitespace();
                let kb: u64 = it.next()?.parse().ok()?;
                Some(kb * 1024)
            })
            .expect("MemAvailable")
    }

    #[derive(Debug, Clone, Copy)]
    pub struct RawSlot {
        pub idx: usize,
        pub lease_id: u64,
        pub pid: i32,
        pub state: u32,
        pub ticks: u64,
        pub reserved: u64,
        pub materialized: u64,
        pub role: u32,
    }

    #[derive(Debug)]
    pub struct RawPage {
        pub magic: u64,
        pub version: u32,
        pub initialized: u32,
        pub floor: u64,
        pub engram: u64,
        pub next_lease_id: u64,
        pub slots: Vec<RawSlot>,
    }

    fn u64_at(b: &[u8], o: usize) -> u64 {
        u64::from_ne_bytes(b[o..o + 8].try_into().unwrap())
    }
    fn u32_at(b: &[u8], o: usize) -> u32 {
        u32::from_ne_bytes(b[o..o + 4].try_into().unwrap())
    }

    /// Independent ABI v1 decoder: plain `read(2)` of the 4096B page, no crate code involved.
    pub fn read_raw(path: &Path) -> RawPage {
        let b = std::fs::read(path).expect("read raw host credit page");
        assert_eq!(b.len(), ABI_SIZE, "host credit page must stay exactly 4096 bytes");
        let slots = (0..SLOTS)
            .map(|i| {
                let o = SLOT_BASE + i * SLOT_SIZE;
                RawSlot {
                    idx: i,
                    lease_id: u64_at(&b, o),
                    pid: u32_at(&b, o + 8) as i32,
                    state: u32_at(&b, o + 12),
                    ticks: u64_at(&b, o + 16),
                    reserved: u64_at(&b, o + 24),
                    materialized: u64_at(&b, o + 32),
                    role: u32_at(&b, o + 48),
                }
            })
            .collect();
        let page = RawPage {
            magic: u64_at(&b, 0),
            version: u32_at(&b, 8),
            initialized: u32_at(&b, 12),
            floor: u64_at(&b, 80),
            engram: u64_at(&b, 88),
            next_lease_id: u64_at(&b, 96),
            slots,
        };
        assert_eq!((page.magic, page.version, page.initialized), (ABI_MAGIC, 1, 1), "ABI header damaged");
        page
    }

    impl RawPage {
        pub fn busy(&self) -> Vec<RawSlot> {
            self.slots.iter().copied().filter(|s| s.state != 0).collect()
        }
        pub fn busy_by(&self, pid: i32) -> Vec<RawSlot> {
            self.slots.iter().copied().filter(|s| s.state != 0 && s.pid == pid).collect()
        }
        pub fn remaining_estimate(&self, avail: u64) -> u64 {
            self.busy().iter().fold(avail.saturating_sub(self.floor).saturating_sub(self.engram), |c, s| {
                c.saturating_sub(s.reserved.saturating_sub(s.materialized))
            })
        }
    }

    pub fn router_busy(page: &Page) -> usize {
        read_raw(&page.path).busy_by(self_pid()).len()
    }

    /// A sibling process: this same test binary re-entered in a role.
    pub struct Peer {
        child: std::process::Child,
        stdin: Option<std::process::ChildStdin>,
        rx: mpsc::Receiver<String>,
        pub pid: u32,
    }

    impl Peer {
        pub fn spawn(role: &str, page: &Path, envs: &[(&str, &str)]) -> Peer {
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.args(["zz_rt1b_child_role_entry", "--exact", "--nocapture", "--test-threads=1"])
                .env("RT1B_ROLE", role)
                .env("RT1B_PAGE", page)
                .env("DSGB10_HOST_CREDIT_FLOOR_MIB", "1")
                .env_remove("RT1B_CHILD")
                .env_remove("RT1B_MARKER")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit());
            for (k, v) in envs {
                cmd.env(k, v);
            }
            let mut child = cmd.spawn().expect("spawn sibling process");
            let stdout = child.stdout.take().unwrap();
            let stdin = child.stdin.take();
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                for line in BufReader::new(stdout).lines() {
                    let Ok(line) = line else { break };
                    if let Some(i) = line.find("@@RT1B ") {
                        let _ = tx.send(line[i + 7..].to_string());
                    }
                }
            });
            let pid = child.id();
            Peer { child, stdin, rx, pid }
        }

        pub fn expect(&mut self, tag: &str, timeout: Duration) -> String {
            let end = Instant::now() + timeout;
            loop {
                let left = end.saturating_duration_since(Instant::now());
                match self.rx.recv_timeout(left) {
                    Ok(l) if l.starts_with(tag) => return l[tag.len()..].trim().to_string(),
                    Ok(l) if l.starts_with("ERR") => panic!("sibling {} failed: {l}", self.pid),
                    Ok(_) => continue,
                    Err(_) => panic!("sibling {} did not report {tag} within {timeout:?}", self.pid),
                }
            }
        }

        pub fn send(&mut self, line: &str) {
            let s = self.stdin.as_mut().expect("sibling stdin");
            writeln!(s, "{line}").expect("write sibling stdin");
            s.flush().expect("flush sibling stdin");
        }

        pub fn signal(&self, sig: libc::c_int) {
            unsafe {
                libc::kill(self.pid as libc::pid_t, sig);
            }
        }

        /// `Child::kill` is SIGKILL on Unix; reap it so the PID is provably gone.
        pub fn sigkill(&mut self) -> std::process::ExitStatus {
            let _ = self.child.kill();
            self.child.wait().expect("reap sibling")
        }

        /// Close stdin (= "exit") and wait for a clean exit.
        pub fn finish(&mut self) -> std::process::ExitStatus {
            drop(self.stdin.take());
            let end = Instant::now() + Duration::from_secs(20);
            loop {
                if let Some(st) = self.child.try_wait().unwrap() {
                    return st;
                }
                if Instant::now() >= end {
                    return self.sigkill();
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }

    impl Drop for Peer {
        fn drop(&mut self) {
            if let Ok(None) = self.child.try_wait() {
                let _ = self.child.kill();
                let _ = self.child.wait();
            }
        }
    }

    /// Re-hog until the shared page really has "a little" credit left: `must_fail` cannot be reserved,
    /// `must_pass` can. Retries absorb `MemAvailable` drift on a busy host.
    pub fn ensure_low_credit(hog: &mut Peer, peer: &HostCreditShm, must_fail: u64, must_pass: u64) {
        for attempt in 0..8 {
            let fail_ok = peer.reserve(must_fail).is_err();
            let pass_ok = peer.reserve(must_pass).is_ok();
            if fail_ok && pass_ok {
                return;
            }
            eprintln!("[rt1b] low-credit precondition drift (attempt {attempt}: fail_ok={fail_ok} pass_ok={pass_ok}), re-hogging");
            hog.send("rehog");
            hog.expect("READY", Duration::from_secs(30));
        }
        panic!("could not establish the low-credit precondition (MemAvailable too volatile on this host)");
    }

    // ----------------------------------------------------------------------------------------
    // sibling roles
    // ----------------------------------------------------------------------------------------

    fn say(s: &str) {
        let mut o = std::io::stdout().lock();
        let _ = writeln!(o, "@@RT1B {s}");
        let _ = o.flush();
    }

    fn env_mib(k: &str) -> Option<u64> {
        std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok()).map(|m| m << 20)
    }

    fn hog_lease(shm: &HostCreditShm, leave: u64) -> Result<(HostCreditLease, u64), String> {
        let mut last = String::new();
        for _ in 0..50 {
            let bytes = mem_available().saturating_sub(leave).max(1);
            match shm.reserve(bytes) {
                Ok(l) => return Ok((l, bytes)),
                Err(e) => last = e.to_string(),
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Err(last)
    }

    fn self_start_ticks() -> u64 {
        let stat = std::fs::read("/proc/self/stat").unwrap();
        let end = stat.iter().rposition(|&b| b == b')').unwrap();
        let f: Vec<&[u8]> = stat[end + 1..].split(|b| b.is_ascii_whitespace()).filter(|f| !f.is_empty()).collect();
        std::str::from_utf8(f[19]).unwrap().parse().unwrap()
    }

    fn mono_ns() -> u64 {
        let mut t: libc::timespec = unsafe { std::mem::zeroed() };
        unsafe {
            libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t);
        }
        t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
    }

    pub fn run_role(role: &str) {
        let page = PathBuf::from(std::env::var_os("RT1B_PAGE").expect("RT1B_PAGE"));
        let shm = match HostCreditShm::open(&page) {
            Ok(s) => s,
            Err(e) => {
                say(&format!("ERR open {e}"));
                return;
            }
        };
        match role {
            "hog" => role_hog(&shm),
            "slotfill" => role_slotfill(&shm),
            "mutex_holder" => role_mutex_holder(&shm, &page),
            other => say(&format!("ERR unknown role {other}")),
        }
    }

    fn role_hog(shm: &HostCreditShm) {
        let leave = env_mib("RT1B_LEAVE_MIB").expect("RT1B_LEAVE_MIB");
        let mut lease = match hog_lease(shm, leave) {
            Ok((l, b)) => {
                say(&format!("READY {b}"));
                Some(l)
            }
            Err(e) => {
                say(&format!("ERR hog {e}"));
                return;
            }
        };
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let Ok(line) = line else { break };
            match line.trim() {
                "rehog" => {
                    drop(lease.take());
                    match hog_lease(shm, leave) {
                        Ok((l, b)) => {
                            lease = Some(l);
                            say(&format!("READY {b}"));
                        }
                        Err(e) => {
                            say(&format!("ERR hog {e}"));
                            return;
                        }
                    }
                }
                "release" => {
                    drop(lease.take());
                    say("RELEASED");
                }
                "exit" => break,
                _ => {}
            }
        }
        drop(lease);
    }

    fn role_slotfill(shm: &HostCreditShm) {
        let keep = std::env::var("RT1B_KEEP_FREE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let mut held = Vec::new();
        while held.len() < SLOTS {
            match shm.reserve_slot() {
                Ok(l) => held.push(l),
                Err(_) => break,
            }
        }
        for _ in 0..keep.min(held.len()) {
            held.pop();
        }
        say(&format!("FILLED {}", held.len()));
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let Ok(line) = line else { break };
            match line.trim() {
                "release" => {
                    held.clear();
                    say("RELEASED");
                }
                "exit" => break,
                _ => {}
            }
        }
    }

    /// Behaves like a C peer (pico-engine / dsfront) on the same 4096B ABI: take a credit lease through the
    /// public API, then mmap the page directly, lock the robust mutex, publish a hand-written ALLOCATING slot,
    /// grab the initialization flock too, report, and wait to be SIGKILLed / SIGSTOPped while holding both.
    fn role_mutex_holder(shm: &HostCreditShm, page: &Path) {
        let _hog = match env_mib("RT1B_LEAVE_MIB") {
            Some(leave) => match hog_lease(shm, leave) {
                Ok((l, _)) => Some(l),
                Err(e) => {
                    say(&format!("ERR hog {e}"));
                    return;
                }
            },
            None => None,
        };
        let cslot = env_mib("RT1B_CSLOT_MIB").unwrap_or(0);
        let file = std::fs::OpenOptions::new().read(true).write(true).open(page).expect("open page");
        let fd = file.as_raw_fd();
        let base = unsafe {
            libc::mmap(std::ptr::null_mut(), ABI_SIZE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0)
        };
        if base == libc::MAP_FAILED {
            say("ERR mmap");
            return;
        }
        let base = base as *mut u8;
        let mut cidx: i64 = -1;
        unsafe {
            let m = base.add(16) as *mut libc::pthread_mutex_t;
            let rc = libc::pthread_mutex_lock(m);
            if rc == libc::EOWNERDEAD {
                libc::pthread_mutex_consistent(m);
            } else if rc != 0 {
                say(&format!("ERR lock {rc}"));
                return;
            }
            if cslot > 0 {
                for i in 0..SLOTS {
                    let s = base.add(SLOT_BASE + i * SLOT_SIZE);
                    let state = &*(s.add(12) as *const AtomicU32);
                    if state.load(Ordering::Acquire) != 0 {
                        continue;
                    }
                    let next = base.add(96) as *mut u64;
                    let id = std::ptr::read_volatile(next);
                    std::ptr::write_volatile(next, id.wrapping_add(1));
                    std::ptr::write_volatile(s as *mut u64, id);
                    std::ptr::write_volatile(s.add(8) as *mut i32, std::process::id() as i32);
                    std::ptr::write_volatile(s.add(16) as *mut u64, self_start_ticks());
                    std::ptr::write_volatile(s.add(24) as *mut u64, cslot);
                    std::ptr::write_volatile(s.add(32) as *mut u64, 0);
                    std::ptr::write_volatile(s.add(40) as *mut u64, mono_ns());
                    std::ptr::write_volatile(s.add(48) as *mut u32, 2);
                    std::ptr::write_volatile(s.add(52) as *mut u32, 0);
                    state.store(2, Ordering::Release);
                    cidx = i as i64;
                    break;
                }
            }
            loop {
                if libc::flock(fd, libc::LOCK_EX) == 0 {
                    break;
                }
                if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                    say("ERR flock");
                    return;
                }
            }
        }
        say(&format!("LOCKED {cidx}"));
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }
}

/// Entry point for sibling processes; a no-op in normal runs.
#[test]
fn zz_rt1b_child_role_entry() {
    let Ok(role) = std::env::var("RT1B_ROLE") else { return };
    #[cfg(target_os = "linux")]
    lx::run_role(&role);
}

// =============================================================================================
// 1. Real cross-process 4096B HostCreditShm contention + SIGKILL / EOWNERDEAD recovery (Linux)
// =============================================================================================

#[cfg(target_os = "linux")]
#[test]
fn xproc_sigkill_mutex_owner_eownerdead_recovery_through_live_router() {
    lx::reexec_or_run("xproc_sigkill_mutex_owner_eownerdead_recovery_through_live_router", || {
        lx::rt().block_on(t1a_body())
    });
}

#[cfg(target_os = "linux")]
async fn t1a_body() {
    use std::os::unix::process::ExitStatusExt;
    const REQ: usize = 48 * MIB;
    let page = lx::Page::new("eownerdead");
    let peer = HostCreditShm::open(&page.path).expect("open host credit page");
    let mock = Mock::start(ok_json()).await;
    let h = start_router(lx::shm_cfg(&page), &[mock.clone()]).await;
    assert_eq!(post(h.data, K_A, &chat("warm")).await.status, 200);
    let me = lx::self_pid();

    // ---- Phase A: a router thread is already WAITING on the robust mutex when its owner is SIGKILLed.
    let mut holder = lx::Peer::spawn("mutex_holder", &page.path, &[("RT1B_LEAVE_MIB", "16"), ("RT1B_CSLOT_MIB", "1024")]);
    holder.expect("LOCKED", Duration::from_secs(30));
    let raw = lx::read_raw(&page.path);
    let held = raw.busy_by(holder.pid as i32);
    assert_eq!(held.len(), 2, "sibling must own its API lease + its hand-written C-ABI slot: {held:?}");
    assert!(held.iter().any(|s| s.role == 2 && s.reserved == 1024 << 20 && s.state == 2), "C-ABI slot not visible: {held:?}");
    let addr = h.data;
    let body = big_chat(REQ);
    let waiter = tokio::spawn(async move { post_cl_opt(addr, K_A, &body, Duration::from_secs(90)).await });
    std::thread::sleep(Duration::from_millis(200));
    assert!(!waiter.is_finished(), "a live sibling holds the robust mutex: the credit-gated request must be waiting on it");
    let status = holder.sigkill();
    assert_eq!(status.signal(), Some(libc::SIGKILL));
    let r = tokio::time::timeout(Duration::from_secs(60), waiter)
        .await
        .expect("router stayed stuck in pthread_mutex_lock after the owner was SIGKILLed")
        .expect("join waiter");
    // The waiter must never hang. 200 = dead slots swept in time; 503 / reset = the waiter observed EOWNERDEAD
    // while the dying PID was still visible in /proc (see report finding F4) and failed closed.
    match &r {
        Some(r) if r.status == 200 => {}
        Some(r) if r.status == 503 => {
            eprintln!("[rt1b] OBSERVED F4: EOWNERDEAD waiter failed closed (503) before the dead owner's PID vanished")
        }
        None => eprintln!("[rt1b] OBSERVED F4: EOWNERDEAD waiter failed closed (connection reset after early refusal)"),
        Some(r) => panic!("waiter after owner SIGKILL got {} {}", r.status, r.text()),
    }

    // ---- Phase B: owner SIGKILLed while nobody waits; the NEXT big request is the one that sees EOWNERDEAD.
    let mut holder2 = lx::Peer::spawn("mutex_holder", &page.path, &[("RT1B_LEAVE_MIB", "16"), ("RT1B_CSLOT_MIB", "1024")]);
    holder2.expect("LOCKED", Duration::from_secs(30));
    let raw = lx::read_raw(&page.path);
    assert_eq!(raw.busy_by(holder2.pid as i32).len(), 2, "{:?}", raw.busy());
    let est = raw.remaining_estimate(lx::mem_available());
    if est >= REQ as u64 {
        eprintln!("[rt1b] WARN MemAvailable drift: remaining estimate {est} >= {REQ}; credit discrimination weakened (slot checks still hold)");
    }
    // The sibling also holds the init flock: a new opener must block now and proceed after the SIGKILL.
    let (otx, orx) = std::sync::mpsc::channel::<Result<(), String>>();
    let p2 = page.path.clone();
    std::thread::spawn(move || {
        let r = HostCreditShm::open(&p2).map(drop).map_err(|e| e.to_string());
        let _ = otx.send(r);
    });
    std::thread::sleep(Duration::from_millis(300));
    assert!(matches!(orx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)), "init flock must be held by the live sibling");
    let status = holder2.sigkill();
    assert_eq!(status.signal(), Some(libc::SIGKILL));
    orx.recv_timeout(Duration::from_secs(10))
        .expect("HostCreditShm::open stuck in flock after the holder died")
        .expect("re-open after holder death");
    let t0 = Instant::now();
    let r = post_cl_opt(h.data, K_A, &big_chat(REQ), Duration::from_secs(90))
        .await
        .expect("next big request after owner death got no response (refused early => dead PID slots not swept)");
    assert_eq!(r.status, 200, "next big request after owner death must recover EOWNERDEAD + sweep dead PID slots: {}", r.text());
    eprintln!("[rt1b] EOWNERDEAD recovery request took {:?}", t0.elapsed());
    wait_until("all dead-PID / router slots gone from the raw page", Duration::from_secs(15), || {
        lx::read_raw(&page.path).busy().is_empty()
    })
    .await;
    // The mutex is consistent again (missing pthread_mutex_consistent would make it ENOTRECOVERABLE).
    assert_eq!(post(h.data, K_A, &big_chat(8 * MIB)).await.status, 200);
    drop(peer.reserve(MIB as u64).expect("ledger mutex unusable after EOWNERDEAD recovery"));
    assert_all_released(&h.st).await;
    wait_until("router slots zero", Duration::from_secs(10), || lx::router_busy(&page) == 0).await;
    assert!(lx::read_raw(&page.path).busy().is_empty());
    h.shutdown().await;
}

#[cfg(target_os = "linux")]
#[test]
fn xproc_sibling_credit_hog_rejects_oversized_then_recovers_on_release() {
    lx::reexec_or_run("xproc_sibling_credit_hog_rejects_oversized_then_recovers_on_release", || {
        lx::rt().block_on(t1b_body())
    });
}

#[cfg(target_os = "linux")]
async fn t1b_body() {
    const REQ: usize = 48 * MIB;
    let page = lx::Page::new("hog");
    let peer = HostCreditShm::open(&page.path).expect("open host credit page");
    let mock = Mock::start(ok_json()).await;
    let h = start_router(lx::shm_cfg(&page), &[mock.clone()]).await;
    let mut hog = lx::Peer::spawn("hog", &page.path, &[("RT1B_LEAVE_MIB", "16")]);
    hog.expect("READY", Duration::from_secs(30));
    lx::ensure_low_credit(&mut hog, &peer, REQ as u64, 4 << 20);

    // tiny requests are NOT starved by low credit (no blind reservation for small bodies)
    assert_eq!(post(h.data, K_A, &chat("tiny-under-hog")).await.status, 200);
    let posts0 = mock.posts();

    // oversized framed body: refused from the headers, before the client uploads a single body byte
    let mut s = TcpStream::connect(h.data).await.unwrap();
    s.write_all(req_head(h.data, K_A, &format!("Content-Length: {REQ}\r\n")).as_bytes()).await.unwrap();
    let r = read_head_only(&mut s, Duration::from_secs(10)).await.expect("router must answer from headers, not wait");
    assert!(matches!(r.status, 503 | 429), "oversized request under sibling hog: {}", r.status);
    assert_eq!(r.header("retry-after"), Some("2"));
    drop(s);
    assert_eq!(mock.posts(), posts0, "refused request must make zero upstream attempts");
    assert_all_released(&h.st).await;
    wait_until("rejections leave no router slot", Duration::from_secs(10), || lx::router_busy(&page) == 0).await;

    // a LIVE sibling releases (no death / sweep involved): the router recovers immediately
    hog.send("release");
    hog.expect("RELEASED", Duration::from_secs(10));
    let r = post_cl_opt(h.data, K_A, &big_chat(REQ), Duration::from_secs(90))
        .await
        .expect("no response after the sibling released (refused early => credit not returned)");
    assert_eq!(r.status, 200, "after the sibling released: {}", r.text());
    assert_eq!(mock.posts(), posts0 + 1);
    assert_all_released(&h.st).await;
    wait_until("raw page empty", Duration::from_secs(10), || lx::read_raw(&page.path).busy().is_empty()).await;
    assert!(hog.finish().success());
    h.shutdown().await;
}

// =============================================================================================
// 2. chunked small packets under low credit + 64 global slots anti-starvation
// =============================================================================================

#[cfg(target_os = "linux")]
#[test]
fn xproc_low_credit_16_concurrent_small_chunked_all_admitted_and_slots_zero() {
    lx::reexec_or_run("xproc_low_credit_16_concurrent_small_chunked_all_admitted_and_slots_zero", || {
        lx::rt().block_on(t2a_body())
    });
}

#[cfg(target_os = "linux")]
async fn t2a_body() {
    let page = lx::Page::new("chunk16");
    let peer = HostCreditShm::open(&page.path).expect("open host credit page");
    let mock = Mock::start(ok_json()).await;
    let mut cfg = lx::shm_cfg(&page); // max_body_bytes = 384 MiB: a blind cap-sized reservation could never fit
    cfg.max_host_credit_leases = 48; // isolate the BYTE behaviour from the default slot sub-caps (see F3)
    cfg.max_per_consumer_host_credit_leases = 48;
    let h = start_router(cfg, &[mock.clone()]).await;
    let mut hog = lx::Peer::spawn("hog", &page.path, &[("RT1B_LEAVE_MIB", "260")]);
    hog.expect("READY", Duration::from_secs(30));
    lx::ensure_low_credit(&mut hog, &peer, 384 << 20, 64 << 20);
    let me = lx::self_pid();

    let mut held = Vec::new();
    for i in 0..16 {
        held.push(open_held_chunked(h.data, K_A, &format!("{i:02}")).await);
    }
    wait_until("16 chunked uploads each hold a shm lease at the same time", Duration::from_secs(15), || {
        lx::router_busy(&page) == 16
    })
    .await;
    let raw = lx::read_raw(&page.path);
    let mine = raw.busy_by(me);
    for s in &mine {
        assert!(s.reserved <= 2 << 20, "chunked upload reserved {} bytes up front (blind deduction)", s.reserved);
    }
    let total: u64 = mine.iter().map(|s| s.reserved).sum();
    assert!(total <= 32 << 20, "16 small chunked uploads reserved {total} bytes");

    let mut tasks = Vec::new();
    for (mut s, tail) in held {
        tasks.push(tokio::spawn(async move {
            s.write_all(&tail).await.expect("write chunked tail");
            let raw = read_until_eof(&mut s, Duration::from_secs(30)).await;
            parse_resp(&raw).map(|r| r.status)
        }));
    }
    let mut statuses = Vec::new();
    for t in tasks {
        statuses.push(t.await.unwrap());
    }
    assert!(statuses.iter().all(|s| *s == Some(200)), "low credit must not 429/503 small chunked chats: {statuses:?}");
    assert_eq!(mock.posts(), 16);
    wait_until("router-owned shm slots back to zero", Duration::from_secs(15), || lx::router_busy(&page) == 0).await;
    assert_all_released(&h.st).await;
    let busy = lx::read_raw(&page.path).busy();
    assert_eq!(busy.len(), 1, "only the sibling hog may remain: {busy:?}");
    assert_eq!(busy[0].pid, hog.pid as i32);
    hog.send("release");
    hog.expect("RELEASED", Duration::from_secs(10));
    assert!(lx::read_raw(&page.path).busy().is_empty());
    assert!(hog.finish().success());
    h.shutdown().await;
}

#[cfg(target_os = "linux")]
#[test]
fn xproc_oversized_chunked_stream_cut_midway_by_try_grow_and_fully_released() {
    lx::reexec_or_run("xproc_oversized_chunked_stream_cut_midway_by_try_grow_and_fully_released", || {
        lx::rt().block_on(t2b_body())
    });
}

#[cfg(target_os = "linux")]
async fn t2b_body() {
    const CAP: usize = 384 * MIB;
    const PIECE: usize = 64 * 1024;
    let page = lx::Page::new("chunkcut");
    let peer = HostCreditShm::open(&page.path).expect("open host credit page");
    let mock = Mock::start(ok_json()).await;
    let h = start_router(lx::shm_cfg(&page), &[mock.clone()]).await;
    let mut hog = lx::Peer::spawn("hog", &page.path, &[("RT1B_LEAVE_MIB", "48")]);
    hog.expect("READY", Duration::from_secs(30));
    lx::ensure_low_credit(&mut hog, &peer, 128 << 20, 8 << 20);
    let me = lx::self_pid();
    let avail_before = lx::mem_available();

    let s = TcpStream::connect(h.data).await.unwrap();
    let (mut rd, mut wr) = s.into_split();
    let reader = tokio::spawn(async move {
        let mut buf = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(120), rd.read_to_end(&mut buf)).await;
        buf
    });
    wr.write_all(req_head(h.data, K_A, "Transfer-Encoding: chunked\r\n").as_bytes()).await.unwrap();
    let prefix = format!("{{\"model\":\"{MODEL}\",\"messages\":[{{\"role\":\"user\",\"content\":\"");
    wr.write_all(&chunk(prefix.as_bytes())).await.unwrap();
    let piece = chunk(&vec![b'a'; PIECE]);
    let mut sent = prefix.len();
    let mut samples: Vec<(usize, u64)> = Vec::new();
    let mut stop = "cap";
    while sent < CAP {
        if reader.is_finished() {
            stop = "response";
            break;
        }
        match tokio::time::timeout(Duration::from_secs(5), wr.write_all(&piece)).await {
            Ok(Ok(())) => sent += PIECE,
            Ok(Err(_)) => {
                stop = "write_error";
                break;
            }
            Err(_) => {
                stop = "write_stall";
                break;
            }
        }
        if sent % (2 * MIB) < PIECE {
            let reserved = lx::read_raw(&page.path).busy_by(me).iter().map(|s| s.reserved).max().unwrap_or(0);
            samples.push((sent, reserved));
        }
    }
    drop(wr);
    let raw = tokio::time::timeout(Duration::from_secs(60), reader).await.expect("response reader stuck").unwrap();
    let avail_after = lx::mem_available();
    let resp = parse_resp(&raw);
    eprintln!(
        "[rt1b] chunked cut: stop={stop} sent={sent} status={:?} samples={} avail_delta_mib={}",
        resp.as_ref().map(|r| r.status),
        samples.len(),
        (avail_after as i128 - avail_before as i128) / (MIB as i128),
    );
    let max_sent = (160 * MIB)
        .saturating_add(avail_after.saturating_sub(avail_before) as usize)
        .min(CAP);
    assert_ne!(stop, "cap", "chunked stream reached cap {CAP} without being cut by try_grow");
    assert!(sent < max_sent, "router let {sent} bytes of an over-budget chunked stream in (bound {max_sent}, cap {CAP})");
    if let Some(r) = &resp {
        assert!(matches!(r.status, 503 | 429), "over-budget chunked stream answered {} {}", r.status, r.text());
    }
    for (at, reserved) in &samples {
        assert!(*reserved <= *at as u64 + (2 << 20), "reservation {reserved} ran ahead of received bytes {at} (not incremental)");
    }
    assert_eq!(mock.posts(), 0, "a cut upload must never reach the engine");
    wait_until("router slot released after the cut", Duration::from_secs(15), || lx::router_busy(&page) == 0).await;
    assert_all_released(&h.st).await;
    // Prove directly at the raw 4096B ABI level that 100% of the router's slot & reserved bytes
    // are cleared before absorbing any unrelated live-host MemAvailable downward drift.
    let busy_after = lx::read_raw(&page.path).busy();
    assert_eq!(busy_after.len(), 1, "only the sibling hog may remain after cut: {busy_after:?}");
    assert_eq!(busy_after[0].pid, hog.pid as i32);
    if lx::read_raw(&page.path).remaining_estimate(lx::mem_available()) < (16 << 20) {
        lx::ensure_low_credit(&mut hog, &peer, 128 << 20, 8 << 20);
    }
    assert!(peer.reserve(8 << 20).is_ok(), "byte budget of the cut stream was not returned to the host ledger");
    // the host is still usable for small chunked traffic right after the cut
    assert_eq!(post_chunked(h.data, K_A, &chat_200b("after-cut")).await.status, 200);
    hog.send("release");
    hog.expect("RELEASED", Duration::from_secs(10));
    wait_until("raw page empty", Duration::from_secs(10), || lx::read_raw(&page.path).busy().is_empty()).await;
    assert!(hog.finish().success());
    h.shutdown().await;
}

#[cfg(target_os = "linux")]
#[test]
fn xproc_router_never_exceeds_48_of_64_slots_and_fails_closed_when_host_full() {
    lx::reexec_or_run("xproc_router_never_exceeds_48_of_64_slots_and_fails_closed_when_host_full", || {
        lx::rt().block_on(t2c_body())
    });
}

#[cfg(target_os = "linux")]
async fn t2c_body() {
    let page = lx::Page::new("slots64");
    let peer = HostCreditShm::open(&page.path).expect("open host credit page");
    let mock = Mock::start(Up::Json { status: 200, body: OK_BODY.to_vec(), delay: Duration::from_secs(6) }).await;
    let mut cfg = lx::shm_cfg(&page);
    cfg.max_host_credit_leases = 48; // the hard maximum accepted by RouterServer::start
    cfg.max_per_consumer_host_credit_leases = 48;
    let h = start_router(cfg, &[mock.clone()]).await;

    // Phase 1: 24 slow chunked uploads saturate the upload share (48 / 2).
    let mut held = Vec::new();
    for i in 0..24 {
        held.push(open_held_chunked(h.data, K_A, &format!("held-{i}")).await);
    }
    wait_until("24 held uploads own 24 shm slots", Duration::from_secs(15), || lx::router_busy(&page) == 24).await;
    let mut extra = TcpStream::connect(h.data).await.unwrap();
    extra.write_all(req_head(h.data, K_A, "Transfer-Encoding: chunked\r\n").as_bytes()).await.unwrap();
    let r = read_head_only(&mut extra, Duration::from_secs(5)).await.expect("25th upload must be answered, never parked");
    assert_eq!(r.status, 503, "upload share exhausted must fail closed");

    // Phase 2: 24 non-stream requests pinned upstream hold pre-acquired response slots.
    let mut inflight = Vec::new();
    for i in 0..24 {
        let addr = h.data;
        inflight.push(tokio::spawn(async move { post(addr, K_A, &chat(&format!("inflight-{i}"))).await.status }));
    }
    wait_until("24 requests reached upstream", Duration::from_secs(10), || mock.posts() == 24).await;
    wait_until("router holds exactly 48 shm slots", Duration::from_secs(10), || lx::router_busy(&page) == 48).await;
    let r = post_cl(h.data, K_A, &chat("49th"), Duration::from_secs(10)).await;
    assert_eq!(r.status, 503, "49th router lease must be refused: {}", r.text());
    assert_eq!(mock.posts(), 24, "slot refusal must happen before the upstream POST");

    // A sibling process can still take exactly 64 - 48 = 16 host-wide slots.
    let mut sib = lx::Peer::spawn("slotfill", &page.path, &[]);
    let n: usize = sib.expect("FILLED", Duration::from_secs(20)).parse().unwrap();
    assert_eq!(n, 16, "router must leave exactly 16 of the 64 host slots to siblings");
    assert_eq!(lx::read_raw(&page.path).busy().len(), 64);
    // With the host 100% full, already-forwarded responses still complete on their pre-acquired slots.
    for t in inflight {
        assert_eq!(t.await.unwrap(), 200);
    }
    drop(held);
    drop(extra);
    wait_until("router slots released", Duration::from_secs(20), || lx::router_busy(&page) == 0).await;
    assert_all_released(&h.st).await;
    sib.send("release");
    sib.expect("RELEASED", Duration::from_secs(10));

    // Phase 3: a sibling holding ALL 64 slots -> router fails closed fast (no hang), recovers on release.
    mock.set(ok_json());
    let mut sib2 = lx::Peer::spawn("slotfill", &page.path, &[]);
    assert_eq!(sib2.expect("FILLED", Duration::from_secs(20)).parse::<usize>().unwrap(), 64);
    let posts0 = mock.posts();
    let t0 = Instant::now();
    let r = post_cl(h.data, K_A, &chat("starved"), Duration::from_secs(10)).await;
    assert_eq!(r.status, 503);
    assert_eq!(r.header("retry-after"), Some("2"));
    let mut starved = TcpStream::connect(h.data).await.unwrap();
    starved.write_all(req_head(h.data, K_A, "Transfer-Encoding: chunked\r\n").as_bytes()).await.unwrap();
    let r = read_head_only(&mut starved, Duration::from_secs(5)).await.expect("starved chunked upload must be answered");
    assert_eq!(r.status, 503);
    drop(starved);
    assert!(t0.elapsed() < Duration::from_secs(5), "host-full refusals took {:?}", t0.elapsed());
    assert_eq!(mock.posts(), posts0);
    sib2.send("release");
    sib2.expect("RELEASED", Duration::from_secs(10));
    assert_eq!(post(h.data, K_A, &chat("recovered")).await.status, 200);
    assert_eq!(post_chunked(h.data, K_A, &chat_200b("recovered-chunked")).await.status, 200);
    assert!(sib.finish().success());
    assert!(sib2.finish().success());
    wait_until("raw page empty", Duration::from_secs(10), || lx::read_raw(&page.path).busy().is_empty()).await;
    assert_all_released(&h.st).await;
    drop(peer);
    h.shutdown().await;
}

// =============================================================================================
// 3. SendGate pre-first-byte revocation, 5xx isolation, semantic TTFT
// =============================================================================================

#[cfg(target_os = "linux")]
#[test]
fn xproc_sendgate_revocation_before_first_byte_zero_upstream_bytes_zero_leases() {
    lx::reexec_or_run("xproc_sendgate_revocation_before_first_byte_zero_upstream_bytes_zero_leases", || {
        lx::rt().block_on(t3a_body())
    });
}

#[cfg(target_os = "linux")]
async fn t3a_body() {
    let me = lx::self_pid();
    for kind in ["credit_drop", "load_probe_error"] {
        let page = lx::Page::new(&format!("gate-{kind}"));
        let peer = HostCreditShm::open(&page.path).expect("open host credit page");
        let mock = Mock::start(ok_json()).await;
        mock.set_load(200, v2_load(0.5));
        let mut cfg = lx::shm_cfg(&page);
        cfg.allow_legacy_unverified_credit = false;
        let h = start_router(cfg, &[mock.clone()]).await;
        mock.set_load(200, v2_load(0.5));
        h.st.probe_all_once().await;
        assert_eq!(post(h.data, K_A, &chat("warm")).await.status, 200, "{kind}: warm-up");
        let posts0 = mock.posts();
        let stray0 = mock.stray();
        let rejected0 = metric(&h.st.metrics_text(), "deepseek_router_credit_rejected_total");

        h.st.set_pause_before_send(true);
        let addr = h.data;
        let req = tokio::spawn(async move { post(addr, K_A, &chat("gated")).await });
        wait_until("parked between ring selection and the first upstream byte", Duration::from_secs(10), || {
            h.st.pre_send_reached() == 1
        })
        .await;
        assert_eq!(lx::router_busy(&page), 1, "{kind}: the pre-acquired response lease must exist before the first byte");
        assert_eq!(worker(&h.st, "w0").2, 1);
        // concurrent /health/load probe revokes the credit while the request is parked
        match kind {
            "credit_drop" => mock.set_load(200, v2_load(0.001)),
            _ => mock.set_load(500, ""),
        }
        h.st.probe_all_once().await;
        h.st.release_pre_send(1);
        let r = tokio::time::timeout(Duration::from_secs(20), req).await.expect("gated request hung").unwrap();
        assert_eq!(r.status, 503, "{kind}: {}", r.text());
        assert_eq!(r.header("retry-after"), Some("2"));
        wait_until("router slot released", Duration::from_secs(10), || lx::router_busy(&page) == 0).await;
        assert_all_released(&h.st).await;
        assert_eq!(worker(&h.st, "w0").2, 0, "{kind}: local_inflight leaked");
        if kind == "credit_drop" {
            assert_eq!(metric(&h.st.metrics_text(), "deepseek_router_credit_rejected_total") - rejected0, 1.0);
        }
        h.st.set_pause_before_send(false);
        h.shutdown().await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(mock.posts(), posts0, "{kind}: upstream saw a POST head after revocation");
        assert_eq!(mock.stray(), stray0, "{kind}: upstream received partial bytes after revocation");
        assert!(lx::read_raw(&page.path).busy().is_empty());
        drop(peer);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn xproc_sendgate_revoked_ring_fails_over_with_same_lease_and_zero_bytes() {
    lx::reexec_or_run("xproc_sendgate_revoked_ring_fails_over_with_same_lease_and_zero_bytes", || {
        lx::rt().block_on(t3b_body())
    });
}

#[cfg(target_os = "linux")]
async fn t3b_body() {
    let page = lx::Page::new("gate-failover");
    let peer = HostCreditShm::open(&page.path).expect("open host credit page");
    let m0 = Mock::start(ok_json()).await;
    let m1 = Mock::start(ok_json()).await;
    m0.set_load(200, v2_load(0.5));
    m1.set_load(200, v2_load(0.5));
    let mut cfg = lx::shm_cfg(&page);
    cfg.allow_legacy_unverified_credit = false;
    let h = start_router(cfg, &[m0.clone(), m1.clone()]).await;
    m0.set_load(200, v2_load(0.5));
    m1.set_load(200, v2_load(0.5));
    h.st.probe_all_once().await;
    let rejected0 = metric(&h.st.metrics_text(), "deepseek_router_credit_rejected_total");

    h.st.set_pause_before_send(true);
    let addr = h.data;
    let req = tokio::spawn(async move { post(addr, K_A, &chat("failover")).await });
    wait_until("first attempt parked", Duration::from_secs(10), || h.st.pre_send_reached() == 1).await;
    let sel = if worker(&h.st, "w0").2 == 1 { 0 } else { 1 };
    let alt = 1 - sel;
    let (sel_id, alt_id) = (format!("w{sel}"), format!("w{alt}"));
    assert_eq!(worker(&h.st, &sel_id).2, 1, "exactly one ring selected");
    assert_eq!(lx::router_busy(&page), 1);
    h.mocks[sel].set_load(200, v2_load(0.001));
    h.mocks[alt].set_load(200, v2_load(0.5));
    h.st.probe_all_once().await;
    h.st.release_pre_send(1);
    wait_until("second attempt parked on the other ring", Duration::from_secs(10), || h.st.pre_send_reached() == 2).await;
    assert_eq!(worker(&h.st, &sel_id).2, 0, "revoked ring's in-flight reservation not returned");
    assert_eq!(worker(&h.st, &alt_id).2, 1);
    assert_eq!(lx::router_busy(&page), 1, "failover must reuse the same pre-acquired lease, not take a second slot");
    h.st.release_pre_send(1);
    let r = tokio::time::timeout(Duration::from_secs(20), req).await.expect("failover hung").unwrap();
    assert_eq!(r.status, 200, "{}", r.text());
    h.st.set_pause_before_send(false);
    assert_eq!(h.mocks[alt].posts(), 1);
    assert_eq!(metric(&h.st.metrics_text(), "deepseek_router_credit_rejected_total"), rejected0);
    wait_until("router slot released", Duration::from_secs(10), || lx::router_busy(&page) == 0).await;
    assert_all_released(&h.st).await;
    h.shutdown().await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(m0.posts() + m1.posts(), 1, "exactly one upstream POST in total");
    assert_eq!(h_mock_stray(&[m0.clone(), m1.clone()]), 0, "revoked ring received partial bytes");
    drop(peer);
}

fn h_mock_stray(ms: &[Arc<Mock>]) -> usize {
    ms.iter().map(|m| m.stray()).sum()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn upstream_5xx_never_silently_retried_and_failure_streak_accounting() {
    let m0 = Mock::start(ok_json()).await;
    let m1 = Mock::start(ok_json()).await;
    let h = start_router(base_cfg(), &[m0.clone(), m1.clone()]).await;
    h.st.with_engine(|e| {
        for w in ["w0", "w1"] {
            e.workers.get_mut(w).unwrap().consecutive_conn_failures = 2;
        }
    });
    let posts = || m0.posts() + m1.posts();
    for code in [500u16, 502, 503] {
        let body = format!(r#"{{"error":{{"message":"rt1b-upstream-{code}","type":"server_error"}}}}"#).into_bytes();
        for m in [&m0, &m1] {
            m.set(Up::Json { status: code, body: body.clone(), delay: Duration::ZERO });
        }
        let before = posts();
        let r = post(h.data, K_A, &chat(&format!("5xx-{code}"))).await;
        assert_eq!(r.status, code, "upstream {code} must be passed through: {}", r.text());
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(posts(), before + 1, "upstream {code}: silent retry after bytes were sent");
        for w in ["w0", "w1"] {
            let (streak, state, inflight) = worker(&h.st, w);
            assert_eq!((streak, state, inflight), (2, WorkerHealthState::Healthy, 0), "{w} after upstream {code}");
        }
    }
    for m in [&m0, &m1] {
        m.set(ok_json());
    }
    let (p0, p1) = (m0.posts(), m1.posts());
    assert_eq!(post(h.data, K_A, &chat("recover")).await.status, 200);
    let (served, other) = if m0.posts() > p0 { ("w0", "w1") } else { ("w1", "w0") };
    assert_eq!(m0.posts() + m1.posts(), p0 + p1 + 1);
    assert_eq!(worker(&h.st, served).0, 0, "a 2xx exchange resets the serving ring's streak");
    assert_eq!(worker(&h.st, other).0, 2, "the other ring's streak is untouched");
    // a 200 head whose body is then truncated: 502, still no retry
    for m in [&m0, &m1] {
        m.set(Up::Truncated { announce: 4096, send: 16 });
    }
    let before = posts();
    let r = post(h.data, K_A, &chat("truncated")).await;
    assert_eq!(r.status, 502, "{}", r.text());
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(posts(), before + 1, "truncated body must not be retried");
    assert_all_released(&h.st).await;
    h.shutdown().await;

    // connect-level failures (zero bytes sent) DO accumulate and trip the breaker at 3
    let m2 = Mock::start(ok_json()).await;
    let h2 = start_router(base_cfg(), &[m2.clone()]).await;
    assert_eq!(worker(&h2.st, "w0").1, WorkerHealthState::Healthy);
    m2.stop().await;
    for k in 1..=3usize {
        let r = post(h2.data, K_A, &chat("refused")).await;
        assert_eq!(r.status, 502, "connect refused #{k}: {}", r.text());
        assert_eq!(worker(&h2.st, "w0").0, k, "streak after connect failure #{k}");
    }
    assert_eq!(worker(&h2.st, "w0").1, WorkerHealthState::Unhealthy);
    assert_eq!(post(h2.data, K_A, &chat("tripped")).await.status, 503);
    assert_eq!(m2.posts(), 0);
    assert_all_released(&h2.st).await;
    h2.shutdown().await;
}

fn sse(json: &str) -> Vec<u8> {
    format!("data: {json}\n\n").into_bytes()
}

fn sse_crlf(json: &str) -> Vec<u8> {
    format!("data: {json}\r\n\r\n").into_bytes()
}

const ROLE_ONLY: &str = r#"{"id":"rt1b","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"}}]}"#;
const TTFT_COUNT: &str = r#"deepseek_router_ttft_seconds_count{worker="w0",endpoint="/v1/chat/completions"}"#;
const TTFT_SUM: &str = r#"deepseek_router_ttft_seconds_sum{worker="w0",endpoint="/v1/chat/completions"}"#;
const TTFT_LE_01: &str = r#"deepseek_router_ttft_seconds_bucket{worker="w0",endpoint="/v1/chat/completions",le="0.1"}"#;
const TTFT_LE_025: &str = r#"deepseek_router_ttft_seconds_bucket{worker="w0",endpoint="/v1/chat/completions",le="0.25"}"#;
const TPOT_COUNT: &str = r#"deepseek_router_tpot_seconds_count{worker="w0",endpoint="/v1/chat/completions"}"#;
const TPOT_SUM: &str = r#"deepseek_router_tpot_seconds_sum{worker="w0",endpoint="/v1/chat/completions"}"#;
const TPOT_UNMEASURED: &str = "deepseek_router_tpot_unmeasured_total";
const NO_SEMANTIC: &str = "deepseek_router_no_semantic_output_total";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn semantic_ttft_skips_role_and_empty_frames_and_empty_reply_has_own_denominator() {
    let ms = Duration::from_millis;
    // role-only frame at once, then non-semantic noise, first real token only after >= 280 ms
    let script = vec![
        (ms(0), sse(ROLE_ONLY)),
        (ms(20), b": keep-alive\r\n\r\n".to_vec()),
        (ms(20), sse_crlf(r#"{"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}"#)),
        (ms(20), sse(r#"{"choices":[{"index":0,"delta":{"content":null,"reasoning_content":""}}]}"#)),
        (ms(20), sse(r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0}]}}]}"#)),
        (ms(200), sse(r#"{"choices":[{"index":0,"delta":{"content":"Hel"}}]}"#)),
        (ms(60), sse_crlf(r#"{"choices":[{"index":0,"delta":{"content":"lo"}}]}"#)),
        (ms(10), sse(r#"{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":2}}"#)),
        (ms(0), b"data: [DONE]\n\n".to_vec()),
    ];
    let m = Mock::start(Up::Sse(script)).await;
    let h = start_router(base_cfg(), &[m.clone()]).await;
    let r = post(h.data, K_A, &chat_stream("ttft")).await;
    assert_eq!(r.status, 200);
    assert!(r.complete, "SSE must end with the terminal chunk");
    let text = r.text();
    assert!(text.contains("Hel") && text.contains("lo") && text.contains("[DONE]"), "{text}");
    let t = h.st.metrics_text();
    assert_eq!(metric(&t, TTFT_COUNT), 1.0, "{t}");
    assert_eq!(metric(&t, TTFT_LE_01), 0.0, "TTFT recorded at the empty role frame");
    assert_eq!(metric(&t, TTFT_LE_025), 0.0, "TTFT recorded before the first real token");
    assert!(metric(&t, TTFT_SUM) >= 0.27, "TTFT {} < first-token delay", metric(&t, TTFT_SUM));
    let tpot_n = metric(&t, TPOT_COUNT);
    let unmeasured = metric(&t, TPOT_UNMEASURED);
    assert_eq!(tpot_n + unmeasured, 1.0, "one 2-token stream = exactly one TPOT outcome");
    if tpot_n == 1.0 {
        let s = metric(&t, TPOT_SUM);
        assert!((0.03..0.25).contains(&s), "TPOT {s} must cover token gaps only, not the pre-token wait");
    }
    assert_eq!(metric(&t, NO_SEMANTIC), 0.0);

    // pure empty reply: role frame + empty content + 0 tokens -> its own denominator only
    m.set(Up::Sse(vec![
        (ms(0), sse(ROLE_ONLY)),
        (ms(20), sse(r#"{"choices":[{"index":0,"delta":{"content":""},"finish_reason":"stop"}]}"#)),
        (ms(10), sse(r#"{"choices":[],"usage":{"completion_tokens":0}}"#)),
        (ms(0), b"data: [DONE]\n\n".to_vec()),
    ]));
    let r = post(h.data, K_A, &chat_stream("empty")).await;
    assert_eq!(r.status, 200);
    assert!(r.complete);
    let t2 = h.st.metrics_text();
    assert_eq!(metric(&t2, TTFT_COUNT), 1.0, "empty reply polluted TTFT");
    assert_eq!(metric(&t2, TPOT_COUNT) + metric(&t2, TPOT_UNMEASURED), 1.0, "empty reply polluted TPOT");
    assert_eq!(metric(&t2, NO_SEMANTIC), 1.0);

    // reasoning-first stream: reasoning_content is semantic output
    m.set(Up::Sse(vec![
        (ms(0), sse(ROLE_ONLY)),
        (ms(150), sse(r#"{"choices":[{"index":0,"delta":{"reasoning_content":"think"}}]}"#)),
        (ms(40), sse(r#"{"choices":[{"index":0,"delta":{"content":"x"}}]}"#)),
        (ms(5), sse(r#"{"choices":[],"usage":{"completion_tokens":2}}"#)),
        (ms(0), b"data: [DONE]\n\n".to_vec()),
    ]));
    let sum_before = metric(&t2, TTFT_SUM);
    let r = post(h.data, K_A, &chat_stream("reasoning")).await;
    assert_eq!(r.status, 200);
    let t3 = h.st.metrics_text();
    assert_eq!(metric(&t3, TTFT_COUNT), 2.0);
    assert!(metric(&t3, TTFT_SUM) - sum_before >= 0.14, "reasoning-first TTFT recorded at the role frame");
    assert_eq!(metric(&t3, NO_SEMANTIC), 1.0);
    assert_all_released(&h.st).await;
    h.shutdown().await;
}

// =============================================================================================
// Findings (expected RED on HEAD 9503b8b0d; run with `-- --ignored`)
// =============================================================================================

/// F1: a live sibling that stops while holding the robust mutex (SIGSTOP / cgroup freezer / debugger)
/// blocks router tokio workers inside `pthread_mutex_lock` without any bound: credit-gated requests never
/// fail closed and, once all workers are parked, even `/health` stops answering.
#[cfg(target_os = "linux")]
#[test]
fn finding_f1_stopped_sibling_holding_mutex_freezes_router() {
    lx::reexec_or_run("finding_f1_stopped_sibling_holding_mutex_freezes_router", || lx::rt().block_on(f1_body()));
}

#[cfg(target_os = "linux")]
async fn f1_body() {
    let page = lx::Page::new("f1");
    let peer = HostCreditShm::open(&page.path).expect("open host credit page");
    let mock = Mock::start(ok_json()).await;
    let h = start_router(lx::shm_cfg(&page), &[mock.clone()]).await;
    assert_eq!(post(h.data, K_A, &chat("warm")).await.status, 200);
    let mut holder = lx::Peer::spawn("mutex_holder", &page.path, &[]);
    holder.expect("LOCKED", Duration::from_secs(30));
    holder.signal(libc::SIGSTOP);
    let addr = h.data;
    let body = big_chat(MIB);
    let mut raw = req_head(addr, K_A, &format!("Content-Length: {}\r\n", body.len())).into_bytes();
    raw.extend_from_slice(&body);
    let clients: Vec<_> = (0..6)
        .map(|_| {
            let raw = raw.clone();
            std::thread::spawn(move || std_request(addr, &raw, Duration::from_secs(4)))
        })
        .collect();
    std::thread::sleep(Duration::from_millis(500));
    let health = std_request(addr, format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(), Duration::from_secs(3));
    let results: Vec<Option<u16>> = clients.into_iter().map(|c| c.join().unwrap()).collect();
    let _ = holder.sigkill(); // releases the futex (EOWNERDEAD) so the router can recover
    eprintln!("[rt1b] F1 health={health:?} credit-gated={results:?}");
    let r = post_cl(h.data, K_A, &chat("after-owner-death"), Duration::from_secs(30)).await;
    assert_eq!(r.status, 200, "router must recover once the stuck owner dies");
    assert_eq!(health, Some(200), "FINDING F1: /health unanswered for 3 s while a stopped sibling holds the host-credit mutex");
    assert!(
        results.iter().all(|s| s.is_some()),
        "FINDING F1: credit-gated requests neither completed nor failed closed within 4 s: {results:?}"
    );
    drop(peer);
}

/// F2: with the production defaults (16 / 8, not configurable from the CLI), every non-stream request
/// pins one router host-credit slot for the WHOLE upstream inference, so the 17th concurrent non-stream
/// request is refused with 503 even though `max_active_requests` is 200 and no memory is short.
#[cfg(target_os = "linux")]
#[test]
fn finding_f2_default_caps_turn_17th_inflight_nonstream_into_503() {
    lx::reexec_or_run("finding_f2_default_caps_turn_17th_inflight_nonstream_into_503", || lx::rt().block_on(f2_body()));
}

#[cfg(target_os = "linux")]
async fn f2_body() {
    let page = lx::Page::new("f2");
    let peer = HostCreditShm::open(&page.path).expect("open host credit page");
    let mock = Mock::start(Up::Json { status: 200, body: OK_BODY.to_vec(), delay: Duration::from_secs(3) }).await;
    let h = start_router(lx::shm_cfg(&page), &[mock.clone()]).await; // default 16 / 8
    let keys: Vec<&'static str> = std::iter::repeat(K_A).take(6).chain(std::iter::repeat(K_B).take(6)).chain(std::iter::repeat(K_C).take(5)).collect();
    let mut tasks = Vec::new();
    for (i, key) in keys.into_iter().enumerate() {
        let addr = h.data;
        tasks.push(tokio::spawn(async move { post(addr, key, &chat(&format!("f2-{i}"))).await.status }));
    }
    let mut statuses = Vec::new();
    for t in tasks {
        statuses.push(t.await.unwrap());
    }
    assert_all_released(&h.st).await;
    let rejected = statuses.iter().filter(|s| **s == 503).count();
    assert_eq!(rejected, 0, "FINDING F2: {rejected} of 17 concurrent non-stream requests got 503 (statuses {statuses:?})");
    drop(peer);
    h.shutdown().await;
}

/// F3: with the production defaults a single consumer can have only 4 chunked uploads in flight; the 5th
/// overlapping small chunked chat is refused with 503 regardless of available memory.
#[cfg(target_os = "linux")]
#[test]
fn finding_f3_default_caps_refuse_5th_overlapping_small_chunked_upload() {
    lx::reexec_or_run("finding_f3_default_caps_refuse_5th_overlapping_small_chunked_upload", || lx::rt().block_on(f3_body()));
}

#[cfg(target_os = "linux")]
async fn f3_body() {
    let page = lx::Page::new("f3");
    let peer = HostCreditShm::open(&page.path).expect("open host credit page");
    let mock = Mock::start(ok_json()).await;
    let h = start_router(lx::shm_cfg(&page), &[mock.clone()]).await; // default 16 / 8
    let mut held = Vec::new();
    for i in 0..5 {
        held.push(open_held_chunked(h.data, K_A, &format!("f3-{i}")).await);
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    let mut tasks = Vec::new();
    for (mut s, tail) in held {
        tasks.push(tokio::spawn(async move {
            let _ = s.write_all(&tail).await;
            let raw = read_until_eof(&mut s, Duration::from_secs(30)).await;
            parse_resp(&raw).map(|r| r.status)
        }));
    }
    let mut statuses = Vec::new();
    for t in tasks {
        statuses.push(t.await.unwrap());
    }
    assert_all_released(&h.st).await;
    assert!(
        statuses.iter().all(|s| *s == Some(200)),
        "FINDING F3: overlapping small chunked chats from one consumer were refused: {statuses:?}"
    );
    drop(peer);
    h.shutdown().await;
}
