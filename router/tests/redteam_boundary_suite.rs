//! Boundary & State-Machine Adversarial Test Suite.
//!
//! Strictly exercises the public `deepseek_router::*` crate API and loopback HTTP/SQLite
//! integration surfaces across four protocol, state-machine, and malformed-boundary axes:
//!   A1. `engine_gen` boundary matrix, bad-probe credit revocation without rank-deadline wipe,
//!       and `A -> v1 -> A` / `A -> B -> A` cross-generation frozen-rank replay prevention;
//!   A2. Explicit JSON `null` fail-closed override in `sched_switches` / top-level chunk caps,
//!       and Stage A immediate tightening vs. Stage B commit-gated relaxation under SQLite delay;
//!   A3. Byte-for-byte deterministic `export_rank_deadlines_meta` serialization across insertion
//!       permutations and physical SQLite `synchronous=EXTRA` zero-write verification;
//!   A4. Non-streaming OpenAI/Anthropic `tool_call.id`-only responses forbidden from publishing
//!       hot-prefix anchors, and non-forced `DELETE` drain reap cancellation when target recovers
//!       cold credit while the sole sibling ring drops to hot-only.

use bytes::Bytes;
use deepseek_router::auth::{parse_allowed_worker_urls, ConsumerKey, ControlPlaneKey, KeyStore};
use deepseek_router::engine::{
    os_boot_id, parse_engine_gen, rank_deadlines_meta_key, wall_unix_now_s, AttestedImageChunkCap,
    LoadProbeStatus, ReapOutcome, RemoveOutcome, RequestFootprint, RouterEngine, SelectedWorker,
    SelectionReason, WorkerHealthState, WorkerState, DEFAULT_LOAD_STALE_S,
    DEFAULT_MEM_HIGH_OK_GIB, DEFAULT_MEM_LOW_HARD_GIB, DEFAULT_PREFIX_MAX_ENTRIES,
    DEFAULT_SESSION_MAX_ENTRIES, DEFAULT_TTL_S,
};
use deepseek_router::server::{AppState, RouterConfig, RouterServer, ShutdownReport};
use deepseek_router::sse::{
    inspect_non_stream_success, inspect_non_stream_success_chunks, WireProtocol,
};
use deepseek_router::store::CleanShutdownOutcome;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpSocket, TcpStream};
use tokio::sync::Notify;
use tokio::task::JoinHandle;

const LANE_KEY: &str = "rt-carbon-lane-synth-01";
const KEY_CLIENT: &str = "rt-carbon-client-synth-02";
const KEY_ADMIN: &str = "rt-carbon-admin-synth-03";
const KEY_VIEW: &str = "rt-carbon-view-synth-04";

// =============================================================================================
// Minimal Isolated Test Harness & Loopback Mock Upstream
// =============================================================================================

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ds_router_rt_carbon_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        Self { path: dir }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

async fn wait_until(desc: &str, timeout: Duration, mut pred: impl FnMut() -> bool) {
    let deadline = Instant::now() + timeout;
    loop {
        if pred() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for condition: {desc}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[derive(Clone)]
enum MockReply {
    Json {
        status: u16,
        body: Vec<u8>,
    },
    HoldUntil {
        entered: Arc<Notify>,
        release: Arc<Notify>,
        body: Vec<u8>,
    },
}

fn ok_openai_json() -> MockReply {
    MockReply::Json {
        status: 200,
        body: br#"{"id":"cmpl-rt","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":1,"total_tokens":9}}"#.to_vec(),
    }
}

struct MockUpstreamState {
    reply: Mutex<MockReply>,
    health_status: AtomicU16,
    load_resp: Mutex<(u16, String)>,
    post_count: AtomicUsize,
}

struct MockUpstream {
    addr: SocketAddr,
    st: Arc<MockUpstreamState>,
    accept_task: Mutex<Option<JoinHandle<()>>>,
}

impl MockUpstream {
    async fn start(initial: MockReply) -> Arc<Self> {
        let sock = TcpSocket::new_v4().unwrap();
        sock.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let listener: TcpListener = sock.listen(128).unwrap();
        let addr = listener.local_addr().unwrap();
        let st = Arc::new(MockUpstreamState {
            reply: Mutex::new(initial),
            health_status: AtomicU16::new(200),
            load_resp: Mutex::new((404, String::new())),
            post_count: AtomicUsize::new(0),
        });
        let st_loop = st.clone();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    return;
                };
                let st_conn = st_loop.clone();
                tokio::spawn(serve_mock_conn(stream, st_conn));
            }
        });
        Arc::new(Self {
            addr,
            st,
            accept_task: Mutex::new(Some(handle)),
        })
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn set_load(&self, status: u16, body: impl Into<String>) {
        *self.st.load_resp.lock().unwrap() = (status, body.into());
    }

    fn set_reply(&self, reply: MockReply) {
        *self.st.reply.lock().unwrap() = reply;
    }

    fn posts(&self) -> usize {
        self.st.post_count.load(Ordering::SeqCst)
    }
}

impl Drop for MockUpstream {
    fn drop(&mut self) {
        if let Some(h) = self.accept_task.lock().unwrap().take() {
            h.abort();
        }
    }
}

fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

async fn read_http_head(
    s: &mut TcpStream,
    buf: &mut Vec<u8>,
) -> Option<(String, String, HashMap<String, String>, usize)> {
    loop {
        if let Some(pos) = find_bytes(buf, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..pos]).into_owned();
            let mut lines = head.split("\r\n");
            let req_line = lines.next()?;
            let mut parts = req_line.split(' ');
            let method = parts.next()?.to_string();
            let path = parts.next()?.to_string();
            let hdrs: HashMap<String, String> = lines
                .filter_map(|l| {
                    l.split_once(':')
                        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
                })
                .collect();
            return Some((method, path, hdrs, pos + 4));
        }
        let mut tmp = [0u8; 4096];
        let n = s.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
}

async fn write_http_simple(s: &mut TcpStream, status: u16, ctype: &str, body: &[u8]) -> bool {
    let head = format!(
        "HTTP/1.1 {status} OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    s.write_all(head.as_bytes()).await.is_ok() && s.write_all(body).await.is_ok()
}

async fn serve_mock_conn(mut s: TcpStream, st: Arc<MockUpstreamState>) {
    let mut buf = Vec::new();
    loop {
        let Some((method, path, hdrs, head_len)) = read_http_head(&mut s, &mut buf).await else {
            return;
        };
        let path_only = path.split('?').next().unwrap_or("");
        if method == "GET" {
            buf.drain(..head_len);
            let ok = match path_only {
                "/health" => {
                    let code = st.health_status.load(Ordering::SeqCst);
                    write_http_simple(&mut s, code, "application/json", br#"{"status":"ok"}"#).await
                }
                "/health/load" => {
                    let (code, body) = st.load_resp.lock().unwrap().clone();
                    write_http_simple(&mut s, code, "application/json", body.as_bytes()).await
                }
                "/v1/models" => {
                    write_http_simple(
                        &mut s,
                        200,
                        "application/json",
                        br#"{"object":"list","data":[{"id":"deepseek-flash"}]}"#,
                    )
                    .await
                }
                _ => write_http_simple(&mut s, 404, "application/json", b"{}").await,
            };
            if !ok {
                return;
            }
            continue;
        }

        st.post_count.fetch_add(1, Ordering::SeqCst);
        let cl: usize = hdrs
            .get("content-length")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        buf.drain(..head_len.min(buf.len()));
        let mut have = buf.len().min(cl);
        buf.drain(..have);
        while have < cl {
            let mut tmp = vec![0u8; 16384];
            let want = (cl - have).min(tmp.len());
            let Ok(n) = s.read(&mut tmp[..want]).await else {
                return;
            };
            if n == 0 {
                return;
            }
            have += n;
        }
        let reply = st.reply.lock().unwrap().clone();
        match reply {
            MockReply::Json { status, body } => {
                if !write_http_simple(&mut s, status, "application/json", &body).await {
                    return;
                }
            }
            MockReply::HoldUntil {
                entered,
                release,
                body,
            } => {
                entered.notify_one();
                release.notified().await;
                if !write_http_simple(&mut s, 200, "application/json", &body).await {
                    return;
                }
            }
        }
    }
}

struct SimpleResp {
    status: u16,
    body: Vec<u8>,
}

impl SimpleResp {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "expected JSON response body ({e}): {:?}",
                String::from_utf8_lossy(&self.body)
            )
        })
    }
}

fn decode_chunked_body(mut raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(pos) = find_bytes(raw, b"\r\n") {
        let Ok(sz) = usize::from_str_radix(std::str::from_utf8(&raw[..pos]).unwrap_or("x").trim(), 16)
        else {
            break;
        };
        raw = &raw[pos + 2..];
        if sz == 0 || raw.len() < sz + 2 {
            break;
        }
        out.extend_from_slice(&raw[..sz]);
        raw = &raw[sz + 2..];
    }
    out
}

async fn raw_http(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> SimpleResp {
    let mut s = TcpStream::connect(addr).await.expect("connect router");
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if !body.is_empty() || method == "POST" {
        req.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes()).await.unwrap();
    if !body.is_empty() {
        s.write_all(body).await.unwrap();
    }
    let mut raw = Vec::new();
    tokio::time::timeout(Duration::from_secs(15), s.read_to_end(&mut raw))
        .await
        .expect("http read timeout")
        .expect("http read io");
    let split = find_bytes(&raw, b"\r\n\r\n").expect("http response header delimiter");
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let mut lines = head.split("\r\n");
    let status: u16 = lines
        .next()
        .unwrap()
        .split(' ')
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let is_chunked = lines.any(|l| {
        l.split_once(':').is_some_and(|(k, v)| {
            k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
        })
    });
    let payload = if is_chunked {
        decode_chunked_body(&raw[split + 4..])
    } else {
        raw[split + 4..].to_vec()
    };
    SimpleResp {
        status,
        body: payload,
    }
}

async fn post_data(addr: SocketAddr, path: &str, body: &[u8]) -> SimpleResp {
    let bearer = format!("Bearer {KEY_CLIENT}");
    let hdrs: Vec<(&str, &str)> = if path.starts_with("/v1/messages") {
        vec![("x-api-key", KEY_CLIENT), ("content-type", "application/json")]
    } else {
        vec![
            ("authorization", bearer.as_str()),
            ("content-type", "application/json"),
        ]
    };
    raw_http(addr, "POST", path, &hdrs, body).await
}

async fn call_admin(addr: SocketAddr, method: &str, path: &str, key: &str, body: &[u8]) -> SimpleResp {
    let bearer = format!("Bearer {key}");
    let hdrs = vec![
        ("authorization", bearer.as_str()),
        ("content-type", "application/json"),
    ];
    raw_http(addr, method, path, &hdrs, body).await
}

fn test_keystore() -> KeyStore {
    KeyStore::new(
        LANE_KEY.to_string(),
        vec![ConsumerKey {
            key_id: "wild".into(),
            consumer: "wild".into(),
            allowed_models: None,
            allowed_lambdas: None,
            secret: KEY_CLIENT.into(),
        }],
        vec![
            ControlPlaneKey {
                key_id: "adm".into(),
                name: "admin".into(),
                role: "admin".into(),
                secret: KEY_ADMIN.into(),
            },
            ControlPlaneKey {
                key_id: "vw".into(),
                name: "viewer".into(),
                role: "viewer".into(),
                secret: KEY_VIEW.into(),
            },
        ],
        false,
    )
    .expect("valid synthetic keystore")
}

fn base_router_cfg() -> RouterConfig {
    let mut cfg = RouterConfig::default();
    cfg.host_credit_enabled = false;
    cfg.allow_legacy_unverified_credit = false;
    cfg.data_host = "127.0.0.1".into();
    cfg.data_port = 0;
    cfg.admin_host = "127.0.0.1".into();
    cfg.admin_port = 0;
    cfg.probe_interval = Duration::from_secs(3600);
    cfg.probe_timeout = Duration::from_secs(2);
    cfg.shutdown_drain_timeout = Duration::from_secs(5);
    cfg
}

struct LiveRouter {
    server: Option<RouterServer>,
    st: Arc<AppState>,
    data: SocketAddr,
    admin: SocketAddr,
}

impl LiveRouter {
    async fn start(
        cfg: RouterConfig,
        mocks: &[Arc<MockUpstream>],
        state_path: Option<&str>,
    ) -> Self {
        let urls: Vec<String> = mocks.iter().map(|m| m.url()).collect();
        let allowed = parse_allowed_worker_urls(&urls.join(",")).unwrap();
        let mut engine = cfg.build_engine(allowed, state_path, false, false).unwrap();
        for (idx, m) in mocks.iter().enumerate() {
            engine
                .add_worker(
                    &format!("w{idx}"),
                    &m.url(),
                    vec![],
                    Some(vec![0.0, 1.0]),
                    cfg.models_ttl_s(),
                )
                .unwrap();
        }
        let server = RouterServer::start(cfg, test_keystore(), engine)
            .await
            .expect("start RouterServer");
        let st = server.state().clone();
        let data = server.data_addr();
        let admin = server.admin_addr();
        Self {
            server: Some(server),
            st,
            data,
            admin,
        }
    }

    async fn shutdown(&mut self) -> ShutdownReport {
        self.server
            .take()
            .expect("RouterServer still live")
            .shutdown()
            .await
    }
}

fn new_standalone_engine(state_path: Option<&str>) -> RouterEngine {
    let allowed =
        parse_allowed_worker_urls("http://127.0.0.1:18001,http://127.0.0.1:18002").unwrap();
    RouterEngine::new(
        allowed,
        DEFAULT_PREFIX_MAX_ENTRIES,
        DEFAULT_SESSION_MAX_ENTRIES,
        DEFAULT_TTL_S,
        DEFAULT_MEM_LOW_HARD_GIB,
        DEFAULT_MEM_HIGH_OK_GIB,
        20.0,
        state_path,
        false,
        false,
    )
    .expect("construct RouterEngine")
}

fn make_v2_load(
    engine_gen: Value,
    rank_ats: [f64; 4],
    mem_avail_gib: f64,
    credit_gib: f64,
    extra: Value,
) -> Value {
    let hosts: Vec<Value> = (0..4)
        .map(|i| {
            json!({
                "host": format!("r{i}"),
                "at": rank_ats[i],
                "fresh": true,
                "mem_avail_gib": mem_avail_gib,
                "mem_credit_gib": credit_gib,
            })
        })
        .collect();
    let mut obj = serde_json::Map::new();
    obj.insert("schema_version".into(), json!(2));
    obj.insert("engine_load_supported".into(), json!(true));
    obj.insert("engine_gen".into(), engine_gen);
    obj.insert("maint".into(), json!(false));
    obj.insert("max_slots".into(), json!(8));
    obj.insert("active_slots".into(), json!(0));
    obj.insert("queued_reqs".into(), json!(0));
    obj.insert("min_mem_credit_gib".into(), json!(credit_gib));
    obj.insert("hosts".into(), Value::Array(hosts));
    if let Some(ext) = extra.as_object() {
        for (k, v) in ext {
            obj.insert(k.clone(), v.clone());
        }
    }
    Value::Object(obj)
}

fn multi_image_openai_body(n_images: usize) -> Vec<u8> {
    let imgs =
        vec![json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}); n_images];
    serde_json::to_vec(&json!({
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": imgs}],
        "max_tokens": 1
    }))
    .unwrap()
}

// =============================================================================================
// A1. `engine_gen` Boundary Matrix & Frozen-Rank Replay Adversarial Tests
// =============================================================================================

#[test]
fn redteam_a1_engine_gen_boundaries_and_bad_probe_preserves_frozen_rank_deadlines() {
    // 1. Valid 16-hex strings (including >= 2^63 high-bit values) and positive u64 values pass.
    let u64_max_json: Value = serde_json::from_str("18446744073709551615").unwrap();
    for (wire, expected) in [
        (json!("0000000000000001"), 1u64),
        (json!("deadbeefcafebabe"), 0xdead_beef_cafe_babe),
        (json!("DEADBEEFCAFEBABE"), 0xdead_beef_cafe_babe),
        (json!("ffffffffffffffff"), u64::MAX),
        (json!("a"), 10),
        (json!(1u64), 1),
        (json!(u64::MAX), u64::MAX),
        (u64_max_json, u64::MAX),
    ] {
        assert_eq!(
            parse_engine_gen(&wire),
            Some(expected),
            "valid engine_gen should be accepted: {wire}"
        );
    }

    // 2. Empty string, zero, negative, >16 hex chars (17 chars), non-ASCII, signed/prefixed,
    //    u64 overflow (2^64), float, bool, null, and containers must all fail closed.
    let overflow_u64: Value = serde_json::from_str("18446744073709551616").unwrap();
    let float_one: Value = serde_json::from_str("1.0").unwrap();
    for bad in [
        json!(""),
        json!("0"),
        json!("0000000000000000"),
        json!(0),
        json!(-1),
        json!(i64::MIN),
        json!("-1"),
        json!("-0000000000000001"),
        json!("+1"),
        json!("0x1"),
        json!("00000000000000001"), // 17 hex chars
        json!("1deadbeefcafebabe"), // 17 hex chars
        json!(" deadbeefcafebabe"),
        json!("deadbeefcafebabe "),
        json!("Ｆ"),                // non-ASCII fullwidth hex lookalike
        json!("deadbeefcafebabé"),  // non-ASCII multibyte UTF-8
        json!("000000000000000g"),
        overflow_u64,
        float_one,
        json!(true),
        Value::Null,
        json!(["deadbeefcafebabe"]),
        json!({"hex": "deadbeefcafebabe"}),
    ] {
        assert_eq!(
            parse_engine_gen(&bad),
            None,
            "malformed engine_gen must be rejected: {bad}"
        );
    }

    // 3. Missing-`engine_gen` bad v2 probe immediately revokes live credit, yet NEVER clears
    //    the earliest monotonic deadline recorded for same-generation frozen ranks.
    let mut eng = new_standalone_engine(None);
    let wall0 = 1_700_000_000.0;
    let gen_a = "a1b2c3d4e5f60718";
    {
        let w = eng
            .add_worker("w0", "http://127.0.0.1:18001", vec![], None, 20.0)
            .unwrap();
        // Rank r0 is future-skewed by +20s (within 30s skew tolerance) and freezes;
        // earliest monotonic deadline on mono=100.0 is 110.0.
        let sample_a = make_v2_load(
            json!(gen_a),
            [wall0 + 20.0, wall0, wall0, wall0],
            6.5,
            1.0,
            json!({}),
        );
        assert_eq!(
            w.apply_load_payload(&sample_a, Some(wall0), DEFAULT_LOAD_STALE_S, Some(100.0)),
            (true, true)
        );
        w.state = WorkerHealthState::Healthy;
    }
    let sel_initial = SelectedWorker::from(&eng.workers["w0"]);
    assert!(eng.is_routable_cold(&eng.workers["w0"], 109.9));
    assert!(!eng.is_routable_cold(&eng.workers["w0"], 110.05));

    // At mono=104.0, a bad v2 probe omitting `engine_gen` arrives:
    // credit MUST be revoked immediately, without wiping gen_a's rank deadline table.
    let mut missing_gen = make_v2_load(
        json!(gen_a),
        [wall0 + 20.0, wall0 + 4.0, wall0 + 4.0, wall0 + 4.0],
        6.5,
        1.0,
        json!({}),
    );
    missing_gen.as_object_mut().unwrap().remove("engine_gen");
    {
        let w = eng.workers.get_mut("w0").unwrap();
        assert_eq!(
            w.apply_load_payload(
                &missing_gen,
                Some(wall0 + 4.0),
                DEFAULT_LOAD_STALE_S,
                Some(104.0)
            ),
            (false, false)
        );
        assert_eq!(w.latest_load_probe_status, LoadProbeStatus::Error);
        assert!(w.v2.is_none());
        assert!(!w.admit_load_fresh);
    }
    assert!(!eng.is_routable_cold(&eng.workers["w0"], 104.0));
    assert_eq!(
        eng.candidate_credit(
            &sel_initial,
            RequestFootprint::default(),
            &[],
            None,
            false,
            None,
            Some(104.0)
        ),
        None
    );

    // Replaying gen_a at mono=107.0 (with r1..r3 updated to wall0+7.0, r0 STILL frozen at wall0+20.0)
    // may only restore the REMAINING 3.0s up to mono=110.0, NEVER a fresh 10s window [107, 117]!
    let replay_before_dl = make_v2_load(
        json!(gen_a),
        [wall0 + 20.0, wall0 + 7.0, wall0 + 7.0, wall0 + 7.0],
        6.5,
        1.0,
        json!({}),
    );
    assert_eq!(
        eng.workers.get_mut("w0").unwrap().apply_load_payload(
            &replay_before_dl,
            Some(wall0 + 7.0),
            DEFAULT_LOAD_STALE_S,
            Some(107.0)
        ),
        (true, true)
    );
    assert!(eng.is_routable_cold(&eng.workers["w0"], 109.9));
    assert!(
        !eng.is_routable_cold(&eng.workers["w0"], 110.05),
        "frozen rank r0 must still expire at original deadline 110.0 after missing-engine_gen probe"
    );

    // Inject missing-`engine_gen` probe again at mono=109.5, then replay gen_a at mono=110.5
    // (wall0+10.5 is still within 30s skew of r0's wall0+20.0): MUST be rejected outright!
    assert_eq!(
        eng.workers.get_mut("w0").unwrap().apply_load_payload(
            &missing_gen,
            Some(wall0 + 9.5),
            DEFAULT_LOAD_STALE_S,
            Some(109.5)
        ),
        (false, false)
    );
    let replay_after_dl = make_v2_load(
        json!(gen_a),
        [wall0 + 20.0, wall0 + 10.5, wall0 + 10.5, wall0 + 10.5],
        6.5,
        1.0,
        json!({}),
    );
    assert_eq!(
        eng.workers.get_mut("w0").unwrap().apply_load_payload(
            &replay_after_dl,
            Some(wall0 + 10.5),
            DEFAULT_LOAD_STALE_S,
            Some(110.5)
        ),
        (false, false),
        "same-generation frozen rank replay past mono=110.0 must be rejected"
    );
    assert!(!eng.is_routable_cold(&eng.workers["w0"], 110.5));
}

#[tokio::test]
async fn redteam_a1_cross_gen_bounces_a_v1_a_and_a_b_a_never_renew_frozen_rank_credit() {
    let wall0 = 1_700_100_000.0;

    // ---- Scenario 1: A -> v1 -> A (both pre-deadline cap & post-deadline rejection) ----
    {
        let mut eng = new_standalone_engine(None);
        let gen_a = "0000000000000aa1";
        let w = eng
            .add_worker("w0", "http://127.0.0.1:18001", vec![], None, 20.0)
            .unwrap();
        w.state = WorkerHealthState::Healthy;

        let sample_a0 = make_v2_load(
            json!(gen_a),
            [wall0 + 25.0, wall0, wall0, wall0],
            6.5,
            1.0,
            json!({}),
        );
        assert_eq!(
            w.apply_load_payload(&sample_a0, Some(wall0), 10.0, Some(500.0)),
            (true, true)
        );

        let v1_probe = json!({
            "schema_version": 1,
            "maint": false,
            "max_slots": 8,
            "active_slots": 0,
            "queued_reqs": 0,
            "hosts": {
                "r0": {"mem_avail_gib": 6.5, "at": wall0 + 4.0},
                "r1": {"mem_avail_gib": 6.5, "at": wall0 + 4.0},
                "r2": {"mem_avail_gib": 6.5, "at": wall0 + 4.0},
                "r3": {"mem_avail_gib": 6.5, "at": wall0 + 4.0}
            }
        });
        assert_eq!(
            eng.workers
                .get_mut("w0")
                .unwrap()
                .apply_load_payload(&v1_probe, Some(wall0 + 4.0), 10.0, Some(504.0)),
            (true, true)
        );

        // Bounce back to A at mono=507.0 with r0 still frozen at wall0+25.0 and r1..r3 fresh:
        // must NOT issue a new 10s window [507, 517]; deadline remains strictly 510.0!
        let sample_a_pre = make_v2_load(
            json!(gen_a),
            [wall0 + 25.0, wall0 + 7.0, wall0 + 7.0, wall0 + 7.0],
            6.5,
            1.0,
            json!({}),
        );
        assert_eq!(
            eng.workers.get_mut("w0").unwrap().apply_load_payload(
                &sample_a_pre,
                Some(wall0 + 7.0),
                10.0,
                Some(507.0)
            ),
            (true, true)
        );
        assert!(eng.is_routable_cold(&eng.workers["w0"], 509.9));
        assert!(
            !eng.is_routable_cold(&eng.workers["w0"], 510.05),
            "A -> v1 -> A must not grant a fresh 10s credit window to frozen rank r0"
        );

        // Bounce through v1 again at mono=510.5, then replay A at mono=511.0 -> outright reject!
        let v1_probe2 = json!({
            "schema_version": 1,
            "maint": false,
            "max_slots": 8,
            "active_slots": 0,
            "queued_reqs": 0,
            "hosts": {
                "r0": {"mem_avail_gib": 6.5, "at": wall0 + 10.5},
                "r1": {"mem_avail_gib": 6.5, "at": wall0 + 10.5},
                "r2": {"mem_avail_gib": 6.5, "at": wall0 + 10.5},
                "r3": {"mem_avail_gib": 6.5, "at": wall0 + 10.5}
            }
        });
        assert!(
            eng.workers
                .get_mut("w0")
                .unwrap()
                .apply_load_payload(&v1_probe2, Some(wall0 + 10.5), 10.0, Some(510.5))
                .0
        );
        let sample_a_post = make_v2_load(
            json!(gen_a),
            [wall0 + 25.0, wall0 + 11.0, wall0 + 11.0, wall0 + 11.0],
            6.5,
            1.0,
            json!({}),
        );
        assert_eq!(
            eng.workers.get_mut("w0").unwrap().apply_load_payload(
                &sample_a_post,
                Some(wall0 + 11.0),
                10.0,
                Some(511.0)
            ),
            (false, false)
        );
        assert!(!eng.is_routable_cold(&eng.workers["w0"], 511.0));
    }

    // ---- Scenario 2: A -> B -> A (both pre-deadline cap & post-deadline rejection) ----
    {
        let mut eng = new_standalone_engine(None);
        let gen_a = "0000000000000aa2";
        let gen_b = "0000000000000bb2";
        let w = eng
            .add_worker("w0", "http://127.0.0.1:18001", vec![], None, 20.0)
            .unwrap();
        w.state = WorkerHealthState::Healthy;

        let sample_a0 = make_v2_load(
            json!(gen_a),
            [wall0 + 25.0, wall0, wall0, wall0],
            6.5,
            1.0,
            json!({}),
        );
        assert!(w.apply_load_payload(&sample_a0, Some(wall0), 10.0, Some(800.0)).0);

        let sample_b1 = make_v2_load(
            json!(gen_b),
            [wall0 + 3.0; 4],
            6.5,
            1.0,
            json!({}),
        );
        assert!(
            eng.workers
                .get_mut("w0")
                .unwrap()
                .apply_load_payload(&sample_b1, Some(wall0 + 3.0), 10.0, Some(803.0))
                .0
        );

        // Return to A at mono=806.0: frozen rank r0 still expires at 810.0, NOT 816.0!
        let sample_a_pre = make_v2_load(
            json!(gen_a),
            [wall0 + 25.0, wall0 + 6.0, wall0 + 6.0, wall0 + 6.0],
            6.5,
            1.0,
            json!({}),
        );
        assert!(
            eng.workers
                .get_mut("w0")
                .unwrap()
                .apply_load_payload(&sample_a_pre, Some(wall0 + 6.0), 10.0, Some(806.0))
                .0
        );
        let sel_a = SelectedWorker::from(&eng.workers["w0"]);
        assert_eq!(
            eng.candidate_credit(
                &sel_a,
                RequestFootprint::default(),
                &[],
                None,
                false,
                None,
                Some(809.9)
            ),
            Some(false)
        );
        assert_eq!(
            eng.candidate_credit(
                &sel_a,
                RequestFootprint::default(),
                &[],
                None,
                false,
                None,
                Some(810.05)
            ),
            None,
            "A -> B -> A must preserve A's original 810.0 monotonic deadline"
        );

        // Bounce to B at mono=810.5, then replay A at mono=811.5 -> rejected!
        let sample_b2 = make_v2_load(
            json!(gen_b),
            [wall0 + 10.5; 4],
            6.5,
            1.0,
            json!({}),
        );
        assert!(
            eng.workers
                .get_mut("w0")
                .unwrap()
                .apply_load_payload(&sample_b2, Some(wall0 + 10.5), 10.0, Some(810.5))
                .0
        );
        let sample_a_post = make_v2_load(
            json!(gen_a),
            [wall0 + 25.0, wall0 + 11.5, wall0 + 11.5, wall0 + 11.5],
            6.5,
            1.0,
            json!({}),
        );
        assert_eq!(
            eng.workers.get_mut("w0").unwrap().apply_load_payload(
                &sample_a_post,
                Some(wall0 + 11.5),
                10.0,
                Some(811.5)
            ),
            (false, false)
        );
    }

    // ---- Scenario 3: Live HTTP RouterServer rejects malformed engine_gen even with legacy opt-in ----
    let mock = MockUpstream::start(ok_openai_json()).await;
    let now = wall_unix_now_s();
    mock.set_load(
        200,
        make_v2_load(json!("deadbeefcafebabe"), [now; 4], 6.5, 1.0, json!({})).to_string(),
    );
    let mut cfg = base_router_cfg();
    cfg.allow_legacy_unverified_credit = true;
    let mut router = LiveRouter::start(cfg, std::slice::from_ref(&mock), None).await;
    let req_body = serde_json::to_vec(&json!({
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "ping"}]
    }))
    .unwrap();
    assert_eq!(post_data(router.data, "/v1/chat/completions", &req_body).await.status, 200);

    for bad_gen in [
        json!(""),
        json!(0),
        json!(-7),
        json!("1deadbeefcafebabe"),
        json!("deadbeefcafebabＦ"),
    ] {
        let now_i = wall_unix_now_s();
        mock.set_load(
            200,
            make_v2_load(bad_gen.clone(), [now_i; 4], 6.5, 1.0, json!({})).to_string(),
        );
        router.st.probe_all_once().await;
        assert_eq!(
            raw_http(router.data, "GET", "/readiness", &[], b"").await.status,
            503,
            "readiness must fail closed for bad engine_gen={bad_gen}"
        );
        assert_eq!(
            post_data(router.data, "/v1/chat/completions", &req_body)
                .await
                .status,
            503,
            "POST must fail closed for bad engine_gen={bad_gen}"
        );
    }
    assert_eq!(mock.posts(), 1, "rejected probes must block all upstream POSTs");
    router.shutdown().await;
}

// =============================================================================================
// A2. Explicit `null` Override & Stage A Immediate Tightening vs. Stage B Relaxation
// =============================================================================================

#[tokio::test]
async fn redteam_a2_explicit_null_sched_switches_fail_closed_and_block_static_attestation() {
    let credit_266_mib = 266.0 / 1024.0;
    let body_60_imgs = multi_image_openai_body(60);

    // Positive control + four explicit-null adversarial overrides, all tested WITH a matching
    // static `AttestedImageChunkCap` to prove explicit null blocks BOTH live and static caps.
    let cases: Vec<(&str, Value, u16)> = vec![
        (
            "valid_chunked_vision_17600",
            json!({
                "chunked_vision": true,
                "cluster_img_cap_rows": 17_600,
                "sched_switches": {"early_done": true, "chunked_vision": true}
            }),
            200,
        ),
        (
            "sched_switches_chunked_vision_null",
            json!({
                "chunked_vision": true,
                "cluster_img_cap_rows": 17_600,
                "sched_switches": {"chunked_vision": null}
            }),
            503,
        ),
        (
            "sched_switches_cluster_img_cap_rows_null",
            json!({
                "chunked_vision": true,
                "cluster_img_cap_rows": 17_600,
                "sched_switches": {"cluster_img_cap_rows": null}
            }),
            503,
        ),
        (
            "sched_switches_image_chunk_rows_null",
            json!({
                "chunked_vision": true,
                "cluster_img_cap_rows": 17_600,
                "sched_switches": {"image_chunk_rows": null}
            }),
            503,
        ),
        (
            "top_level_cluster_img_cap_rows_null",
            json!({
                "chunked_vision": true,
                "cluster_img_cap_rows": null,
                "sched_switches": {"early_done": true}
            }),
            503,
        ),
    ];

    for (label, extra, want_status) in cases {
        let mock = MockUpstream::start(ok_openai_json()).await;
        let now = wall_unix_now_s();
        mock.set_load(
            200,
            make_v2_load(
                json!("deadbeefcafebabe"),
                [now; 4],
                5.26,
                credit_266_mib,
                extra,
            )
            .to_string(),
        );
        let mut router = LiveRouter::start(base_router_cfg(), &[mock.clone()], None).await;
        router.st.with_engine(|e| {
            e.workers.get_mut("w0").unwrap().attested_image_chunk_rows = Some(
                AttestedImageChunkCap {
                    engine_gen: 0xdead_beef_cafe_babe,
                    max_rows: 17_600,
                },
            );
        });
        let resp = post_data(router.data, "/v1/chat/completions", &body_60_imgs).await;
        assert_eq!(
            resp.status, want_status,
            "case {label}: expected HTTP {want_status}, got {}",
            resp.status
        );
        assert_eq!(
            mock.posts(),
            usize::from(want_status == 200),
            "case {label}: unexpected upstream POST count"
        );
        router.shutdown().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn redteam_a2_sqlite_delay_stage_a_tightens_immediately_and_stage_b_gates_relaxation() {
    let td = TempDir::new("a2_stage_ab");
    let db_path = td.join("router-state.db");
    let credit_266_mib = 266.0 / 1024.0;
    let body_60_imgs = multi_image_openai_body(60);
    let gen = "0000000000a251ab";

    let mock = MockUpstream::start(ok_openai_json()).await;
    let base_wall = wall_unix_now_s();
    mock.set_load(
        200,
        make_v2_load(
            json!(gen),
            [base_wall; 4],
            5.26,
            credit_266_mib,
            json!({"chunked_vision": true, "cluster_img_cap_rows": 17_600}),
        )
        .to_string(),
    );

    let mut router = LiveRouter::start(
        base_router_cfg(),
        std::slice::from_ref(&mock),
        Some(db_path.to_str().unwrap()),
    )
    .await;

    // Step 1: Committed 17,600-row cap (~171.9 MiB <= 266 MiB) admits 60-image request.
    assert_eq!(
        post_data(router.data, "/v1/chat/completions", &body_60_imgs)
            .await
            .status,
        200
    );
    assert_eq!(mock.posts(), 1);

    // Step 2: Same-gen snapshot revokes cap via `sched_switches.chunked_vision: null` while SQLite
    // commit is delayed: Stage A MUST reject 60 images IMMEDIATELY before Stage B commits!
    router.st.set_probe_commit_delay(Duration::from_millis(800));
    mock.set_load(
        200,
        make_v2_load(
            json!(gen),
            [base_wall + 1.0; 4],
            5.26,
            credit_266_mib,
            json!({
                "chunked_vision": true,
                "cluster_img_cap_rows": 17_600,
                "sched_switches": {"chunked_vision": null}
            }),
        )
        .to_string(),
    );
    let st_p1 = router.st.clone();
    let probe_revoke = tokio::spawn(async move { st_p1.probe_all_once().await });
    wait_until(
        "probe parked in Stage A -> Stage B commit delay (null revocation)",
        Duration::from_secs(3),
        || {
            router.st.write_gate().active_producers() == 1
                && router
                    .st
                    .with_engine(|e| e.workers["w0"].effective_image_chunk_rows().is_none())
        },
    )
    .await;
    let r_stage_a_null = post_data(router.data, "/v1/chat/completions", &body_60_imgs).await;
    assert_eq!(
        r_stage_a_null.status, 503,
        "Stage A must immediately revoke chunk cap on explicit null before SQLite commit"
    );
    assert_eq!(
        router.st.write_gate().active_producers(),
        1,
        "rejection must occur while SQLite commit is still pending"
    );
    probe_revoke.await.unwrap();
    assert_eq!(mock.posts(), 1);

    // Re-commit 17,600 synchronously so we can test Stage A cap enlargement (17,600 -> 32,000).
    router.st.set_probe_commit_delay(Duration::ZERO);
    mock.set_load(
        200,
        make_v2_load(
            json!(gen),
            [base_wall + 2.0; 4],
            5.26,
            credit_266_mib,
            json!({"chunked_vision": true, "cluster_img_cap_rows": 17_600}),
        )
        .to_string(),
    );
    router.st.probe_all_once().await;
    assert_eq!(
        post_data(router.data, "/v1/chat/completions", &body_60_imgs)
            .await
            .status,
        200
    );
    assert_eq!(mock.posts(), 2);

    // Step 3: Enlarging cap 17,600 -> 32,000 (~312.5 MiB > 266 MiB) MUST reject immediately in Stage A!
    router.st.set_probe_commit_delay(Duration::from_millis(800));
    mock.set_load(
        200,
        make_v2_load(
            json!(gen),
            [base_wall + 3.0; 4],
            5.26,
            credit_266_mib,
            json!({"chunked_vision": true, "cluster_img_cap_rows": 32_000}),
        )
        .to_string(),
    );
    let st_p2 = router.st.clone();
    let probe_enlarge = tokio::spawn(async move { st_p2.probe_all_once().await });
    wait_until(
        "probe parked in Stage A -> Stage B commit delay (cap enlargement)",
        Duration::from_secs(3),
        || {
            router.st.write_gate().active_producers() == 1
                && router.st.with_engine(|e| {
                    e.workers["w0"].effective_image_chunk_rows() == Some(32_000)
                })
        },
    )
    .await;
    let r_stage_a_enlarge = post_data(router.data, "/v1/chat/completions", &body_60_imgs).await;
    assert_eq!(
        r_stage_a_enlarge.status, 503,
        "Stage A must immediately enforce enlarged 32,000-row cap before SQLite commit"
    );
    assert_eq!(router.st.write_gate().active_producers(), 1);
    probe_enlarge.await.unwrap();
    assert_eq!(mock.posts(), 2);

    // Step 4: Shrinking cap 32,000 -> 17,600 (relaxing peak estimate) MUST NOT admit during
    // Stage A / SQLite commit delay; it may ONLY admit AFTER Stage B commits!
    mock.set_load(
        200,
        make_v2_load(
            json!(gen),
            [base_wall + 4.0; 4],
            5.26,
            credit_266_mib,
            json!({"chunked_vision": true, "cluster_img_cap_rows": 17_600}),
        )
        .to_string(),
    );
    let st_p3 = router.st.clone();
    let probe_shrink = tokio::spawn(async move { st_p3.probe_all_once().await });
    wait_until(
        "probe parked in Stage A -> Stage B commit delay (cap shrink)",
        Duration::from_secs(3),
        || router.st.write_gate().active_producers() == 1,
    )
    .await;
    assert_eq!(
        router
            .st
            .with_engine(|e| e.workers["w0"].effective_image_chunk_rows()),
        Some(32_000),
        "Stage A must keep conservative 32,000-row cap until SQLite commit completes"
    );
    let r_before_stage_b = post_data(router.data, "/v1/chat/completions", &body_60_imgs).await;
    assert_eq!(
        r_before_stage_b.status, 503,
        "shrinking cap must remain blocked while SQLite commit is still in flight"
    );
    assert_eq!(router.st.write_gate().active_producers(), 1);

    // Wait for Stage B commit to complete -> 60 images are now admitted!
    probe_shrink.await.unwrap();
    assert_eq!(
        router
            .st
            .with_engine(|e| e.workers["w0"].effective_image_chunk_rows()),
        Some(17_600)
    );
    assert_eq!(
        post_data(router.data, "/v1/chat/completions", &body_60_imgs)
            .await
            .status,
        200
    );
    assert_eq!(mock.posts(), 3);

    router.st.set_probe_commit_delay(Duration::ZERO);
    let rep = router.shutdown().await;
    assert!(rep.allow_clean_zero);
    assert_eq!(rep.clean, CleanShutdownOutcome::CleanedZero);
}

// =============================================================================================
// A3. `export_rank_deadlines_meta` Deterministic Byte-Exact & SQLite Zero-Write Adversarial Test
// =============================================================================================

fn sqlite_file_change_counter(db_path: &Path) -> u32 {
    let raw = std::fs::read(db_path).expect("read router-state.db header");
    assert!(
        raw.len() >= 28 && &raw[..16] == b"SQLite format 3\0",
        "unexpected SQLite header in {}",
        db_path.display()
    );
    u32::from_be_bytes([raw[24], raw[25], raw[26], raw[27]])
}

#[test]
fn redteam_a3_export_rank_deadlines_deterministic_and_sqlite_zero_write() {
    assert!(
        os_boot_id().is_some(),
        "target host must provide OS boot_id for rank_deadlines_meta persistence"
    );
    let wall = 1_700_200_000.0;
    let url = "http://127.0.0.1:18001";

    let build_v2_ordered_hosts = |gen_hex: &str, host_order: [&str; 4], at_base: f64| -> Value {
        let hosts: Vec<Value> = host_order
            .into_iter()
            .map(|h| {
                let off = match h {
                    "rank-a" => 0.0,
                    "rank-b" => 1.0,
                    "rank-c" => 2.0,
                    "rank-d" => 3.0,
                    _ => unreachable!(),
                };
                json!({
                    "host": h,
                    "at": at_base + off,
                    "fresh": true,
                    "mem_avail_gib": 6.5,
                    "mem_credit_gib": 1.0
                })
            })
            .collect();
        json!({
            "schema_version": 2,
            "engine_load_supported": true,
            "engine_gen": gen_hex,
            "maint": false,
            "max_slots": 8,
            "active_slots": 0,
            "queued_reqs": 0,
            "min_mem_credit_gib": 1.0,
            "hosts": hosts
        })
    };

    let build_v1_ordered_hosts = |host_order: [&str; 4], at_base: f64| -> Value {
        let mut hosts = serde_json::Map::new();
        for h in host_order {
            hosts.insert(
                h.to_string(),
                json!({"mem_avail_gib": 6.5, "at": at_base}),
            );
        }
        json!({
            "schema_version": 1,
            "maint": false,
            "max_slots": 8,
            "active_slots": 0,
            "queued_reqs": 0,
            "hosts": Value::Object(hosts)
        })
    };

    let expected_hosts: Vec<String> = ["rank-a", "rank-b", "rank-c", "rank-d"]
        .into_iter()
        .map(String::from)
        .collect();

    // Worker 1: insert generations (v1 -> 2 -> 10 -> deadbeefcafebabe) and hosts (a, b, c, d).
    let mut w_fwd = WorkerState::new("w0", url, expected_hosts.clone(), None, 20.0);
    assert!(
        w_fwd
            .apply_load_payload(
                &build_v1_ordered_hosts(["rank-a", "rank-b", "rank-c", "rank-d"], wall),
                Some(wall + 3.0),
                10.0,
                Some(100.0)
            )
            .0
    );
    for (gen_hex, mono) in [
        ("0000000000000002", 101.0),
        ("000000000000000a", 102.0),
        ("deadbeefcafebabe", 103.0),
    ] {
        assert!(
            w_fwd
                .apply_load_payload(
                    &build_v2_ordered_hosts(gen_hex, ["rank-a", "rank-b", "rank-c", "rank-d"], wall),
                    Some(wall + 3.0),
                    10.0,
                    Some(mono)
                )
                .0
        );
    }

    // Worker 2: insert the EXACT same logical deadlines in scrambled generation & host order!
    let mut w_perm = WorkerState::new("w0", url, expected_hosts.clone(), None, 20.0);
    for (gen_hex, mono, order) in [
        (
            "deadbeefcafebabe",
            103.0,
            ["rank-d", "rank-b", "rank-a", "rank-c"],
        ),
        (
            "0000000000000002",
            101.0,
            ["rank-c", "rank-d", "rank-b", "rank-a"],
        ),
        (
            "000000000000000a",
            102.0,
            ["rank-b", "rank-c", "rank-d", "rank-a"],
        ),
    ] {
        assert!(
            w_perm
                .apply_load_payload(
                    &build_v2_ordered_hosts(gen_hex, order, wall),
                    Some(wall + 3.0),
                    10.0,
                    Some(mono)
                )
                .0
        );
    }
    assert!(
        w_perm
            .apply_load_payload(
                &build_v1_ordered_hosts(["rank-c", "rank-a", "rank-d", "rank-b"], wall),
                Some(wall + 3.0),
                10.0,
                Some(100.0)
            )
            .0
    );

    let (key_fwd, json_fwd) = w_fwd.export_rank_deadlines_meta().expect("export fwd");
    let (key_perm, json_perm) = w_perm.export_rank_deadlines_meta().expect("export perm");
    assert_eq!(key_fwd, rank_deadlines_meta_key("w0", url));
    assert_eq!(key_fwd, key_perm);
    assert_eq!(
        json_fwd.as_bytes(),
        json_perm.as_bytes(),
        "export_rank_deadlines_meta JSON must be byte-for-byte identical regardless of insertion order"
    );

    // Also verify `import_rank_deadlines_json` from a deliberately scrambled JSON key order
    // re-exports the exact same byte sequence.
    let parsed: Value = serde_json::from_str(&json_fwd).unwrap();
    let boot_id = parsed["boot_id"].as_str().unwrap();
    let mut scrambled_gens = serde_json::Map::new();
    for gk in ["v2:16045690984503098046", "v2:2", "v1", "v2:10"] {
        let orig_rmap = parsed["gens"][gk].as_object().unwrap();
        let mut rev_rmap = serde_json::Map::new();
        for rk in ["rank-d", "rank-b", "rank-c", "rank-a"] {
            rev_rmap.insert(rk.to_string(), orig_rmap[rk].clone());
        }
        scrambled_gens.insert(gk.to_string(), Value::Object(rev_rmap));
    }
    let scrambled_raw = json!({"boot_id": boot_id, "gens": Value::Object(scrambled_gens)}).to_string();
    assert_ne!(
        scrambled_raw.as_bytes(),
        json_fwd.as_bytes(),
        "sanity: serde_json/preserve_order keeps scrambled input order before import"
    );
    let mut w_reimported = WorkerState::new("w0", url, expected_hosts.clone(), None, 20.0);
    w_reimported.import_rank_deadlines_json(&scrambled_raw, 105.0);
    let (_, json_reimported) = w_reimported
        .export_rank_deadlines_meta()
        .expect("export reimported");
    assert_eq!(json_reimported.as_bytes(), json_fwd.as_bytes());

    // Physical SQLite zero-write proof via SQLite header File Change Counter (bytes 24..28):
    let td = TempDir::new("a3_zero_write");
    let db_path = td.join("router-state.db");
    let mut eng = new_standalone_engine(Some(db_path.to_str().unwrap()));
    {
        let w0 = eng
            .add_worker("w0", url, expected_hosts, None, 20.0)
            .unwrap();
        w0.import_rank_deadlines_json(&json_fwd, 105.0);
    }
    let chg_init = sqlite_file_change_counter(&db_path);
    eng.persist_worker_safety("w0", None).unwrap();
    let chg_first = sqlite_file_change_counter(&db_path);
    assert!(
        chg_first > chg_init,
        "initial persistence must commit 1 SQLite transaction"
    );
    assert_eq!(
        eng.safety_store.get_meta_blob(&key_fwd).as_deref(),
        Some(json_fwd.as_str())
    );

    // Rebuild w0's rank deadlines via scrambled insertion order (identical SafetyRecord + deadlines)
    // and persist again: SQLite File Change Counter MUST NOT advance!
    {
        let w0 = eng.workers.get_mut("w0").unwrap();
        w0.import_rank_deadlines_json(&scrambled_raw, 105.0);
    }
    eng.persist_worker_safety("w0", None).unwrap();
    let chg_second = sqlite_file_change_counter(&db_path);
    assert_eq!(
        chg_second, chg_first,
        "permuted insertion of identical rank deadlines must hit SQLite zero-write fast path"
    );

    // Positive control: advancing rank timestamps by +1s MUST trigger exactly 1 new SQLite commit.
    {
        let w0 = eng.workers.get_mut("w0").unwrap();
        assert!(
            w0.apply_load_payload(
                &build_v2_ordered_hosts(
                    "deadbeefcafebabe",
                    ["rank-a", "rank-b", "rank-c", "rank-d"],
                    wall + 5.0
                ),
                Some(wall + 8.0),
                10.0,
                Some(108.0)
            )
            .0
        );
    }
    eng.persist_worker_safety("w0", None).unwrap();
    let chg_third = sqlite_file_change_counter(&db_path);
    assert_eq!(
        chg_third,
        chg_first + 1,
        "genuine deadline update must commit a new SQLite write transaction"
    );

    assert_eq!(
        eng.safety_store.clean_shutdown(true),
        CleanShutdownOutcome::CleanedZero
    );
}

// =============================================================================================
// A4. Buffered `tool_call.id`-Only Anchor Suppression & Non-Forced DELETE Reap Coverage Guard
// =============================================================================================

#[tokio::test]
async fn redteam_a4_buffered_id_only_tool_calls_never_publish_hot_prefix_anchors() {
    // 1. Direct & 1-byte / 7-byte segmented-slab scanner verification across OpenAI & Anthropic.
    let bad_openai_bodies: &[&[u8]] = &[
        br#"{"id":"c1","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_only_id"}]}}]}"#,
        br#"{"id":"c2","choices":[{"index":0,"message":{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{}}]}}]}"#,
        br#"{"id":"c3","choices":[{"index":0,"message":{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup"}}]}}]}"#,
        br#"{"id":"c4","choices":[{"index":0,"message":{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"arguments":"{\"x\":1}"}}]}}]}"#,
        br#"{"id":"c5","choices":[{"index":0,"message":{"role":"assistant","tool_calls":[{"id":"","type":"function","function":{"name":"lookup","arguments":"{}"}}]}}]}"#,
    ];
    for raw in bad_openai_bodies {
        assert!(
            !inspect_non_stream_success(WireProtocol::OpenAi, raw),
            "incomplete OpenAI tool_call must be rejected: {}",
            String::from_utf8_lossy(raw)
        );
        for step in [1usize, 7, 19] {
            let slabs: Vec<Bytes> = raw.chunks(step).map(Bytes::copy_from_slice).collect();
            assert!(!inspect_non_stream_success_chunks(WireProtocol::OpenAi, &slabs));
        }
    }

    let bad_anthropic_bodies: &[&[u8]] = &[
        br#"{"id":"m1","type":"message","role":"assistant","content":[{"type":"tool_use","id":"toolu_only_id"}]}"#,
        br#"{"id":"m2","type":"message","role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"lookup"}]}"#,
        br#"{"id":"m3","type":"message","role":"assistant","content":[{"type":"tool_use","id":"toolu_1","input":{"q":"x"}}]}"#,
        br#"{"id":"m4","type":"message","role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"lookup","input":"not_an_object"}]}"#,
        br#"{"id":"m5","type":"message","role":"assistant","content":[{"type":"tool_use","id":"","name":"lookup","input":{}}]}"#,
    ];
    for raw in bad_anthropic_bodies {
        assert!(
            !inspect_non_stream_success(WireProtocol::Anthropic, raw),
            "incomplete Anthropic tool_use must be rejected: {}",
            String::from_utf8_lossy(raw)
        );
        for step in [1usize, 5, 17] {
            let slabs: Vec<Bytes> = raw.chunks(step).map(Bytes::copy_from_slice).collect();
            assert!(!inspect_non_stream_success_chunks(
                WireProtocol::Anthropic,
                &slabs
            ));
        }
    }

    // 2. End-to-end RouterServer proof: a >= 4 KiB small-text request receiving an ID-only
    //    buffered 200 tool_call MUST NOT publish hot-prefix anchors, so subsequent zero-credit
    //    hot-only admission MUST reject it with 503!
    let mock = MockUpstream::start(ok_openai_json()).await;
    let t0_a4 = wall_unix_now_s();
    mock.set_load(
        200,
        make_v2_load(
            json!("deadbeefcafebabe"),
            [t0_a4; 4],
            6.5,
            1.0,
            json!({}),
        )
        .to_string(),
    );
    let mut router = LiveRouter::start(base_router_cfg(), std::slice::from_ref(&mock), None).await;

    let long_oai_prompt = "Preamble-OpenAI-".repeat(320); // ~5,120 B (> 2,048 B anchor threshold, <= 64 KiB)
    let oai_req = serde_json::to_vec(&json!({
        "model": "deepseek-flash",
        "stream": false,
        "messages": [{"role": "user", "content": long_oai_prompt}]
    }))
    .unwrap();

    let long_anth_prompt = "Preamble-Anthropic-".repeat(300); // ~5,700 B
    let anth_req = serde_json::to_vec(&json!({
        "model": "deepseek-flash",
        "max_tokens": 16,
        "stream": false,
        "messages": [{"role": "user", "content": long_anth_prompt}]
    }))
    .unwrap();

    // Warm attempt with ID-only OpenAI buffered 200 response:
    mock.set_reply(MockReply::Json {
        status: 200,
        body: br#"{"id":"cmpl-id-only","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_id_only","type":"function","function":{}}]},"finish_reason":"tool_calls"}]}"#.to_vec(),
    });
    assert_eq!(
        post_data(router.data, "/v1/chat/completions", &oai_req)
            .await
            .status,
        200
    );

    // Warm attempt with ID-only Anthropic buffered 200 response:
    mock.set_reply(MockReply::Json {
        status: 200,
        body: br#"{"id":"msg-id-only","type":"message","role":"assistant","content":[{"type":"tool_use","id":"toolu_id_only"}],"stop_reason":"tool_use"}"#.to_vec(),
    });
    assert_eq!(
        post_data(router.data, "/v1/messages", &anth_req)
            .await
            .status,
        200
    );

    // Drop w0 to zero-credit hot-only (mem_avail=5.2 >= 5.0 GiB, credit=0.0):
    mock.set_load(
        200,
        make_v2_load(
            json!("deadbeefcafebabe"),
            [t0_a4 + 1.0; 4],
            5.2,
            0.0,
            json!({}),
        )
        .to_string(),
    );
    router.st.probe_all_once().await;

    // Neither request may bypass cold-credit rejection because NO hot-prefix anchor was published!
    assert_eq!(
        post_data(router.data, "/v1/chat/completions", &oai_req)
            .await
            .status,
        503,
        "OpenAI ID-only buffered tool_call must not publish hot-prefix anchors"
    );
    assert_eq!(
        post_data(router.data, "/v1/messages", &anth_req)
            .await
            .status,
        503,
        "Anthropic ID-only buffered tool_use must not publish hot-prefix anchors"
    );
    assert_eq!(mock.posts(), 2);

    // Positive control: complete OpenAI tool_call (id + function.name + function.arguments) DOES
    // publish anchors and subsequently routes under hot-only zero credit!
    mock.set_load(
        200,
        make_v2_load(
            json!("deadbeefcafebabe"),
            [t0_a4 + 2.0; 4],
            6.5,
            1.0,
            json!({}),
        )
        .to_string(),
    );
    router.st.probe_all_once().await;
    mock.set_reply(MockReply::Json {
        status: 200,
        body: br#"{"id":"cmpl-full-tool","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_full","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"sh\"}"}}]},"finish_reason":"tool_calls"}]}"#.to_vec(),
    });
    assert_eq!(
        post_data(router.data, "/v1/chat/completions", &oai_req)
            .await
            .status,
        200
    );
    assert!(
        !router.st.with_engine(|e| e.prefix_index.is_empty()),
        "complete buffered tool_call must publish prefix anchors"
    );
    mock.set_load(
        200,
        make_v2_load(
            json!("deadbeefcafebabe"),
            [t0_a4 + 3.0; 4],
            5.2,
            0.0,
            json!({}),
        )
    .to_string(),
    );
    router.st.probe_all_once().await;
    // Rev 2.1 (audit H3): zero credit is NEVER waived even with a published Terminal prefix anchor.
    assert_eq!(
        post_data(router.data, "/v1/chat/completions", &oai_req)
            .await
            .status,
        503,
        "zero-credit worker must fail closed even after Terminal anchor publication"
    );

    router.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn redteam_a4_non_forced_delete_reap_cancels_when_target_recovers_and_sibling_loses_cold_credit()
{
    // 1. Direct state-machine check: w0 starts non-forced DELETE while ineligible (`maint=true`,
    //    `pending_remove_was_eligible == false`, `local_inflight == 1`), then recovers health &
    //    cold credit during drain while sole sibling w1 drops to hot-only (`credit=0.0`).
    {
        let mut eng = new_standalone_engine(None);
        let wall = 1_700_300_000.0;
        let cold_ok = make_v2_load(json!("000000000000a401"), [wall; 4], 6.5, 1.0, json!({}));
        let maint_on = make_v2_load(
            json!("000000000000a401"),
            [wall + 1.0; 4],
            6.5,
            1.0,
            json!({"maint": true}),
        );
        let hot_only = make_v2_load(
            json!("000000000000a401"),
            [wall + 2.0; 4],
            5.2,
            0.0,
            json!({}),
        );
        let recovered = make_v2_load(
            json!("000000000000a401"),
            [wall + 2.0; 4],
            6.5,
            1.0,
            json!({}),
        );

        for (id, url) in [("w0", "http://127.0.0.1:18001"), ("w1", "http://127.0.0.1:18002")] {
            let w = eng.add_worker(id, url, vec![], None, 20.0).unwrap();
            assert!(w.apply_load_payload(&cold_ok, Some(wall), 10.0, Some(10.0)).0);
            w.state = WorkerHealthState::Healthy;
            w.last_health_ok = true;
        }
        assert!(
            eng.workers
                .get_mut("w0")
                .unwrap()
                .apply_load_payload(&maint_on, Some(wall + 1.0), 10.0, Some(11.0))
                .0
        );
        eng.workers.get_mut("w0").unwrap().local_inflight = 1;
        assert_eq!(
            eng.precheck_delete_coverage("w0", None, Some(11.5)),
            None,
            "sibling w1 is cold-routable when DELETE begins"
        );
        assert_eq!(
            eng.remove_worker("w0", false, None, Some(11.5), false)
                .unwrap(),
            RemoveOutcome::Draining
        );
        assert!(!eng.workers["w0"].pending_remove_was_eligible);

        // During drain: w0 clears maint & regains cold credit; w1 loses cold credit (hot-only).
        assert!(
            eng.workers
                .get_mut("w0")
                .unwrap()
                .apply_load_payload(&recovered, Some(wall + 2.0), 10.0, Some(12.0))
                .0
        );
        assert!(
            eng.workers
                .get_mut("w1")
                .unwrap()
                .apply_load_payload(&hot_only, Some(wall + 2.0), 10.0, Some(12.0))
                .0
        );
        assert!(!eng.is_hot_only(&eng.workers["w1"], 12.5));
        assert!(!eng.is_routable_cold(&eng.workers["w1"], 12.5));

        eng.workers.get_mut("w0").unwrap().local_inflight = 0;
        let reap = eng.maybe_reap_drained("w0", Some(13.0), false).unwrap();
        assert_eq!(reap, ReapOutcome::LastEligibleWorker);
        assert_eq!(eng.deferred_delete_aborted_coverage_lost, 1);
        assert_eq!(eng.workers["w0"].state, WorkerHealthState::Healthy);
        assert!(eng.is_routable_cold(&eng.workers["w0"], 13.0));
        let (sel, reason, _) = eng.select_worker_for_request(
            RequestFootprint::default(),
            &[],
            None,
            None,
            false,
            None,
            Some(13.0),
            false,
        );
        assert_eq!(sel.unwrap().worker_id, "w0");
        assert_eq!(reason, SelectionReason::ColdBalance);
    }

    // 2. End-to-end live RouterServer + SQLite deferred-reap verification over real HTTP:
    let td = TempDir::new("a4_live_reap");
    let db_path = td.join("router-state.db");
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let m0 = MockUpstream::start(MockReply::HoldUntil {
        entered: entered.clone(),
        release: release.clone(),
        body: br#"{"id":"held","choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}]}"#.to_vec(),
    })
    .await;
    let m1 = MockUpstream::start(ok_openai_json()).await;

    let t0 = wall_unix_now_s();
    m0.set_load(
        200,
        make_v2_load(json!("000000000000a410"), [t0; 4], 6.5, 1.0, json!({})).to_string(),
    );
    // Initially keep w1 low-credit or higher-load so the first cold request deterministically lands on w0!
    m1.set_load(
        200,
        make_v2_load(
            json!("000000000000a411"),
            [t0; 4],
            6.5,
            1.0,
            json!({"queued_reqs": 6}),
        )
        .to_string(),
    );

    let mut router = LiveRouter::start(
        base_router_cfg(),
        &[m0.clone(), m1.clone()],
        Some(db_path.to_str().unwrap()),
    )
    .await;

    // Launch an in-flight request that lands on w0 and blocks inside m0 until `release`.
    let data_addr = router.data;
    let inflight_req = tokio::spawn(async move {
        let body = serde_json::to_vec(&json!({
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "hold-on-w0"}]
        }))
        .unwrap();
        post_data(data_addr, "/v1/chat/completions", &body).await
    });
    entered.notified().await;
    assert_eq!(
        router.st.with_engine(|e| e.workers["w0"].local_inflight),
        1
    );

    // Put w0 into `maint=true` BEFORE calling non-forced `DELETE /workers/w0` so w0 enters
    // Draining with `pending_remove_was_eligible == false`.
    m0.set_load(
        200,
        make_v2_load(
            json!("000000000000a410"),
            [t0 + 1.0; 4],
            6.5,
            1.0,
            json!({"maint": true}),
        )
        .to_string(),
    );
    router.st.probe_all_once().await;
    assert!(router.st.with_engine(|e| e.workers["w0"].maint));

    let del_resp = call_admin(router.admin, "DELETE", "/workers/w0", KEY_ADMIN, b"").await;
    assert_eq!(del_resp.status, 202);
    assert_eq!(del_resp.json()["status"], json!("draining"));
    assert!(router
        .st
        .with_engine(|e| !e.workers["w0"].pending_remove_was_eligible));

    // During drain: w0 recovers (`maint=false`, cold credit 1.0 GiB), while sole sibling w1
    // loses cold credit (`min_mem_credit_gib=0.0` hot-only)!
    m0.set_reply(ok_openai_json());
    m0.set_load(
        200,
        make_v2_load(
            json!("000000000000a410"),
            [t0 + 2.0; 4],
            6.5,
            1.0,
            json!({"maint": false}),
        )
        .to_string(),
    );
    m1.set_load(
        200,
        make_v2_load(
            json!("000000000000a411"),
            [t0 + 2.0; 4],
            5.2,
            0.0,
            json!({"queued_reqs": 0}),
        )
        .to_string(),
    );
    // Probe w1 while w0 still has local_inflight == 1 so w1 is already hot-only when w0 drains.
    router.st.probe_all_once().await;

    // Release w0's held request: `WorkerInflightGuard::drop` triggers the deferred reap probe,
    // which refreshes w0's recovered load and MUST cancel deletion to preserve cluster cold capacity!
    let done_cancelled = AtomicBool::new(false);
    release.notify_one();
    assert_eq!(inflight_req.await.unwrap().status, 200);
    wait_until(
        "deferred drain reap cancels deletion and restores w0 to Healthy",
        Duration::from_secs(5),
        || {
            let ok = router.st.with_engine(|e| {
                e.workers
                    .get("w0")
                    .is_some_and(|w| w.state == WorkerHealthState::Healthy && !w.maint)
                    && e.deferred_delete_aborted_coverage_lost == 1
            });
            if ok {
                done_cancelled.store(true, Ordering::Relaxed);
            }
            ok
        },
    )
    .await;
    assert!(done_cancelled.load(Ordering::Relaxed));

    let metrics = router.st.metrics_text();
    assert!(
        metrics.contains("deepseek_router_deferred_delete_aborted_total 1\n"),
        "expected deferred_delete_aborted_total counter in metrics:\n{metrics}"
    );
    let ready = raw_http(router.data, "GET", "/readiness", &[], b"").await;
    assert_eq!(ready.status, 200);
    assert_eq!(ready.json()["eligible"], json!(1));

    // Confirm restored w0 actively serves subsequent cold traffic!
    let cold_body = serde_json::to_vec(&json!({
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "post-reap-cold-traffic"}]
    }))
    .unwrap();
    assert_eq!(
        post_data(router.data, "/v1/chat/completions", &cold_body)
            .await
            .status,
        200
    );
    assert_eq!(m0.posts(), 2);
    assert_eq!(m1.posts(), 0, "hot-only sibling w1 must not receive cold traffic");

    let rep = router.shutdown().await;
    assert!(rep.allow_clean_zero);
}
