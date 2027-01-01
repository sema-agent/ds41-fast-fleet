//! Starts the real `ds41-serve` binary with the mock engine: the exit code of a bad configuration, and what `main` wires
//! together. No test writes a key file: what a key opens and what a wrong one gets is in src/xs_contract_tests.rs, with
//! keys that are only in memory.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[allow(dead_code)]
#[path = "../src/sha256.rs"]
mod sha256;

const EX_CONFIG: i32 = 78;
const CHAT: &str = r#"{"messages":[{"role":"user","content":"Hi"}],"temperature":0,"max_tokens":4}"#;
const NONCES: &str = "ab54a98ceb1f0ad2ab54a98ceb1f0ad2ab54a98ceb1f0ad2ab54a98ceb1f0ad2";

/// Kills the process when the test ends, however it ends.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Running {
    fn exit_code(&mut self) -> Option<i32> {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            if let Some(status) = self.0.try_wait().expect("wait") {
                return status.code();
            }
            assert!(Instant::now() < deadline, "ds41-serve is still running");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn terminate(&self) {
        let pid = self.0.id().to_string();
        assert!(Command::new("kill").args(["-TERM", &pid]).status().unwrap().success());
    }
}

fn command(dir: &Path, args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ds41-serve"));
    c.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    // Never the ledger of the host the tests run on.
    c.env("DS41_HOST_CREDIT_SHM", dir.join("credit.shm")).env("DSGB10_HOST_CREDIT_FLOOR_MIB", "1");
    for name in ["DS41_DEPLOY_TX_ID", "DS41_DEPLOY_GENERATION", "DS41_START_HELD", "DS41_CLUSTER_NONCES_SHA256", "DS41_RDP", "DS41_EXTERNAL_VISION_URL", "DS41_LOOP_GUARD", "DS41_NO_LOOP_GUARD", "DS41_SORT_TOOL_KEYS"] {
        c.env_remove(name);
    }
    c
}

/// An own directory for the files of one test.
fn directory(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("xs-startup-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn exit_of(args: &[&str]) -> (Option<i32>, String) {
    let dir = directory("exit");
    let mut child = Running(command(&dir, args).stderr(Stdio::piped()).spawn().expect("start ds41-serve"));
    let mut stderr = String::new();
    let _ = child.0.stderr.take().expect("stderr").read_to_string(&mut stderr);
    (child.exit_code(), stderr)
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").expect("loopback TCP").local_addr().unwrap().port()
}

fn start(dir: &Path, port: u16, args: &[&str], env: &[(&str, &str)]) -> Running {
    let bind = format!("127.0.0.1:{port}");
    let mut c = command(dir, &["--bind", &bind, "--allow-scaffold", "--max-slots", "4"]);
    if !args.contains(&"--vision") {
        c.arg("--no-vision");
    }
    let log = std::fs::File::create(dir.join("stderr")).unwrap();
    let mut server = Running(c.args(args).envs(env.iter().copied()).stderr(log).spawn().expect("start ds41-serve"));
    let deadline = Instant::now() + Duration::from_secs(60);
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        let said = std::fs::read_to_string(dir.join("stderr")).unwrap_or_default();
        assert!(server.0.try_wait().unwrap().is_none() && Instant::now() < deadline, "did not start: {said}");
        std::thread::sleep(Duration::from_millis(20));
    }
    server
}

fn http(port: u16, request: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut response = String::new();
    let _ = stream.read_to_string(&mut response);
    response
}

fn get(port: u16, path: &str) -> String {
    http(port, &format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"))
}

fn post(port: u16, path: &str, headers: &str, body: &str) -> String {
    http(port, &format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n{headers}Content-Length: {}\r\n\r\n{body}",
        body.len()
    ))
}

fn is_200(response: &str) -> bool {
    response.starts_with("HTTP/1.1 200 OK\r\n") && response.contains("\r\nX-Ds-Images-Omitted: 0\r\n")
}

fn admin(socket: &Path, line: &str) -> String {
    let mut s = UnixStream::connect(socket).unwrap();
    s.write_all(format!("{line}\n").as_bytes()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    out
}

#[test]
fn bad_configuration_exits_78() {
    let cases: [(&[&str], &str); 14] = [
        (&["--no-such-flag"], "unknown CLI flag"),
        (&["--max-slots", "0"], "--max-slots"),
        (&["--worker", "--rank", "9"], "--rank"),
        // A remote bind needs its flag, and a key.
        (&["--bind", "192.0.2.1:18899"], "non-loopback"),
        (&["--bind", "192.0.2.1:18899", "--allow-remote-bind"], "--api-key-file"),
        (&["--api-key-file", "/nonexistent/key"], "--api-key-file"),
        (&["--load-hosts", "a,b,c"], "--load-hosts"),
        (&["--max-body-mib", "0"], "--max-body-mib"),
        (&["--default-max-tokens", "131073"], "--default-max-tokens"),
        (&["--shutdown-drain-timeout-s", "3601"], "--shutdown-drain-timeout-s"),
        (&["--start-held"], "--admin-sock"),
        (&["--external-vision-url", "tcp://encoder:18950", "--allow-scaffold", "--bind", "127.0.0.1:1"], "tcp://IP:PORT"),
        (&["--external-vision-url", "tcp://127.0.0.1:1", "--no-vision", "--allow-scaffold", "--bind", "127.0.0.1:1"], "external vision requires --vision"),
        // The mock engine loads, and serving it needs --allow-scaffold.
        (&["--no-vision", "--bind", "127.0.0.1:1", "--tokenizer", "/nonexistent"], "--allow-scaffold"),
    ];
    for (args, expect) in cases {
        let (code, stderr) = exit_of(args);
        assert_eq!(code, Some(EX_CONFIG), "{args:?}: {stderr}");
        assert!(stderr.contains(expect), "{args:?}: {stderr}");
    }
    // The deployment that rank 0 is part of has to be complete. It looks after the engine is there, like production: the other
    // machines have met it by then, and end with it.
    let dir = directory("tuple");
    let mut child = command(&dir, &["--no-vision", "--allow-scaffold", "--bind", "127.0.0.1:1"]);
    let mut child = Running(child.env("DS41_DEPLOY_TX_ID", "tx-xs-test-1").stderr(Stdio::piped()).spawn().unwrap());
    let mut stderr = String::new();
    let _ = child.0.stderr.take().unwrap().read_to_string(&mut stderr);
    assert_eq!(child.exit_code(), Some(EX_CONFIG), "{stderr}");
    assert!(stderr.contains("DS41_DEPLOY_GENERATION"), "{stderr}");
    // These may be a mount that is not there yet: 1, so that they are tried again.
    let (code, stderr) = exit_of(&["--lib", "/nonexistent/libds41.so", "--bind", "127.0.0.1:1", "--tokenizer", "/nonexistent"]);
    assert_eq!(code, Some(1), "{stderr}");
    let (code, stderr) = exit_of(&["--no-vision", "--allow-scaffold", "--bind", "127.0.0.1:1", "--tokenizer", "/nonexistent"]);
    assert_eq!(code, Some(1), "{stderr}");
}

#[test]
fn the_server_as_main_wires_it() {
    let dir = directory("wired");
    let port = free_port();
    let maint = dir.join("MAINT");
    let socket = dir.join("front.admin.sock");
    let mut server = start(&dir, port, &[
        "--load-hosts", "rank0,rank1,rank2,rank3", "--maint-file", maint.to_str().unwrap(),
        "--admin-sock", socket.to_str().unwrap(), "--model-name", "m", "--model-alias", "a", "--model-alias", "b",
        "--sort-tool-keys", "--default-max-tokens", "7", "--max-body-mib", "1", "--max-inflight-body-mib", "2", "--shutdown-drain-timeout-s", "20",
    ], &[("DS41_MOCK_CLUSTER_MEM", "98304:90112:200,90624:82432:200,92416:84224:200,103424:95232:200")]);

    assert!(is_200(&get(port, "/health")));
    let vision = get(port, "/health/vision");
    assert!(is_200(&vision) && vision.contains(r#""ready":false,"vision_enabled":false,"external_vision":false,"mode":"off""#), "{vision}");
    let load = get(port, "/health/load?fresh=1");
    assert!(is_200(&load), "{load}");
    for part in [
        r#""schema_version":2,"engine_load_supported":true,"maint":false"#, r#""max_slots":4,"active_slots":0,"queued_reqs":0"#,
        r#""math_prov_sig":"0x0000000000000000""#, r#""tools_params_canonicalized":true"#, r#""min_mem_credit_gib":80.5"#, r#""frontend":"ds41-serve""#,
    ] {
        assert!(load.contains(part), "{part} is missing: {load}");
    }
    assert_eq!(load.matches(r#""fresh":true"#).count(), 4, "{load}");
    std::fs::write(&maint, b"").unwrap();
    let load = get(port, "/health/load");
    assert!(is_200(&load) && load.contains(r#""maint":true"#), "{load}");
    std::fs::remove_file(&maint).unwrap();

    let models = get(port, "/v1/models");
    assert!(is_200(&models) && models.matches(r#""root":"m""#).count() == 3, "{models}");
    assert!(
        models.contains(r#""id":"b""#)
            && models.contains(r#""input_modalities":["text"]"#)
            && models.contains(r#""default_output_tokens":7"#),
        "{models}"
    );

    // Without max_tokens the answer has the length of the flag, on every route that has one.
    let open = r#"{"model":"a","messages":[{"role":"user","content":"Hi"}],"temperature":0}"#;
    let answer = post(port, "/v1/chat/completions", "", open);
    assert!(is_200(&answer) && answer.contains(r#""completion_tokens":7"#) && answer.contains(r#""prompt_cache_hit_tokens":"#), "{answer}");
    let answer = post(port, "/anthropic/v1/messages", "x-ds-priority: high\r\n", open);
    assert!(is_200(&answer) && answer.contains(r#""output_tokens":7"#), "{answer}");
    let answer = post(port, "/v1/completions", "", r#"{"prompt":"Hi","temperature":0}"#);
    assert!(is_200(&answer) && answer.contains(r#""completion_tokens":7"#), "{answer}");
    let stream = post(port, "/v1/chat/completions", "", &CHAT.replace("\"max", "\"stream\":true,\"max"));
    assert!(is_200(&stream) && stream.contains(r#""choices":[],"usage":{"#) && stream.ends_with("data: [DONE]\n\n"), "{stream}");
    for (path, body) in [
        ("/v1/chat/completions", CHAT), ("/v1/messages", CHAT), ("/v1/messages/count_tokens", CHAT),
        ("/v1/completions", r#"{"prompt":"Hi"}"#), ("/v1/responses", r#"{"input":"Hi"}"#),
    ] {
        let wrong = post(port, path, "", &body.replacen('{', r#"{"model":"other","#, 1));
        assert!(wrong.starts_with("HTTP/1.1 400 ") && wrong.contains("is not served here"), "{path}: {wrong}");
    }

    // Too much for one request, and for all of them together: the answer comes before the body is read.
    let announced = |mib: usize| http(port, &format!(
        "POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\n\r\n", mib * 1024 * 1024 - 200
    ));
    assert!(announced(2).starts_with("HTTP/1.1 413 "));
    let mut held = Vec::new();
    for _ in 0..2 {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let head = format!("POST /tokenize HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n", 1024 * 1024 - 200);
        s.write_all(head.as_bytes()).unwrap();
        let mut go = [0; 12];
        s.read_exact(&mut go).unwrap(); // it has its share of the budget
        held.push(s);
    }
    let busy = announced(1);
    assert!(busy.starts_with("HTTP/1.1 429 ") && busy.contains("\r\nRetry-After: 1\r\n"), "{busy}");
    drop(held);

    let status = admin(&socket, "status");
    for part in [
        r#""ok":true,"state":"serving","held":false"#, r#""in_flight":0"#, r#""shm_mapped":true"#, r#""ranks_healthy":true"#,
        r#""body_rejected_413":1,"body_rejected_429":1"#,
    ] {
        assert!(status.contains(part), "{part} is missing: {status}");
    }

    // A stop lets the answer that is being written end, and the server ends with 0.
    let mut slow = TcpStream::connect(("127.0.0.1", port)).unwrap();
    slow.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: {}\r\n\r\n", CHAT.len()).as_bytes()).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    server.terminate();
    std::thread::sleep(Duration::from_millis(500));
    slow.write_all(CHAT.as_bytes()).unwrap();
    let mut answer = String::new();
    slow.read_to_string(&mut answer).unwrap();
    assert!(is_200(&answer) && answer.contains(r#""completion_tokens":4"#), "{answer}");
    assert_eq!(server.exit_code(), Some(0));
    assert!(!socket.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_server_started_held_answers_nothing_until_it_is_released() {
    let dir = directory("held");
    let port = free_port();
    let socket = dir.join("front.admin.sock");
    let _server = start(&dir, port, &["--admin-sock", socket.to_str().unwrap(), "--start-held"], &[
        ("DS41_DEPLOY_TX_ID", "tx-xs-test-1"), ("DS41_DEPLOY_GENERATION", "7"), ("DS41_CLUSTER_NONCES_SHA256", NONCES),
    ]);
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(std::fs::metadata(&socket).unwrap().permissions().mode() & 0o777, 0o600);

    let health = get(port, "/health");
    assert!(health.starts_with("HTTP/1.1 503 ") && health.ends_with(r#"{"status":"held"}"#), "{health}");
    let load = get(port, "/health/load");
    assert!(is_200(&load) && load.contains(r#""maint":true"#), "{load}");
    let refused = post(port, "/v1/chat/completions", "", CHAT);
    assert!(refused.starts_with("HTTP/1.1 503 ") && refused.contains("\r\nRetry-After: 1\r\n") && refused.contains("server_held"), "{refused}");

    let status = admin(&socket, "status");
    assert!(status.contains(r#""state":"held""#) && status.contains(NONCES), "{status}");
    let digest = status.split_once(r#""startup_digest":""#).unwrap().1[..16].to_string();
    let wid = status.split_once(r#""worker_instance_id":""#).unwrap().1.split('"').next().unwrap().to_string();
    let egen = status.split_once(r#""engine_gen":""#).unwrap().1.split('"').next().unwrap().to_string();
    assert!(admin(&socket, "release").contains(r#""ok":false"#));
    assert!(admin(&socket, &format!("release tx-xs-test-1 8 {digest} {NONCES}")).contains("generation mismatch"));
    assert!(admin(&socket, &format!("release tx-xs-test-1 7 {digest} {NONCES}")).contains("startup_hold_requires_incarnation_tuple"));
    let released = admin(&socket, &format!(
        "release tx-xs-test-1 7 {digest} {NONCES} release_kind=startup expected_hold_gen=0 expected_worker_instance_id={wid} expected_engine_gen={egen} expected_nonce_digest={NONCES}"
    ));
    assert!(released.contains(r#""ok":true"#) && released.contains(r#""state":"serving""#), "{released}");
    assert!(is_200(&get(port, "/health")));
    assert!(is_200(&post(port, "/v1/chat/completions", "", CHAT)));

    let held = admin(&socket, "hold 0");
    assert!(held.contains(r#""ok":true"#) && held.contains(r#""state":"held""#), "{held}");
    assert!(get(port, "/health").starts_with("HTTP/1.1 503 "));
    let _ = std::fs::remove_dir_all(&dir);
}

/// An encoder for images whose plan is 39 x 39 patches (up to 544 x 544 pixels). It counts the images it gets. Its rows are
/// those that the mock engine makes for an image of this id, and that one refuses any others: so each image gets its own.
struct Encoder {
    port: u16,
    up: Arc<AtomicBool>,
    images: Arc<AtomicUsize>,
}

impl Encoder {
    const ROWS: usize = 13 * 14 + 2;

    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (up, images) = (Arc::new(AtomicBool::new(true)), Arc::new(AtomicUsize::new(0)));
        let (is_up, count) = (Arc::clone(&up), Arc::clone(&images));
        std::thread::spawn(move || {
            for s in listener.incoming() {
                let mut s = s.unwrap();
                let (mut n, mut body) = ([0; 4], Vec::new());
                if !is_up.load(Ordering::SeqCst) || s.read_exact(&mut n).is_err() {
                    continue;
                }
                (&mut s).take(u32::from_le_bytes(n).into()).read_to_end(&mut body).unwrap();
                let (header, rows) = Self::answer(std::str::from_utf8(&body).unwrap(), &count);
                let head = [&(header.len() as u32).to_le_bytes()[..], header.as_bytes(), &(rows.len() as u64).to_le_bytes()].concat();
                let _ = s.write_all(&head).and_then(|()| s.write_all(&rows));
            }
        });
        Self { port, up, images }
    }

    fn rows(file: &[u8]) -> Vec<u8> {
        const NAME: &[u8] = b"test-encoder/v1";
        let encoder = sha256::digest(&[b"ds41-ext-vision-identity/v2\0", &(NAME.len() as u64).to_le_bytes(), NAME]);
        let id = sha256::digest(&[b"ds41-vision-1214/stb+pil-bicubic/v1\0", b"ext-id-sha256/v2\0", &encoder, file]);
        (0..Self::ROWS * 5120)
            .flat_map(|i| (u16::from(id[i % 32]) << 8 ^ u16::from(id[i / 32 % 32]) ^ (i as u32).wrapping_mul(40503) as u16).to_le_bytes())
            .collect()
    }

    fn answer(request: &str, count: &AtomicUsize) -> (String, Vec<u8>) {
        if request.contains(r#""op":"id""#) {
            return (r#"{"ok":true,"model_id":"test-encoder/v1"}"#.to_string(), Vec::new());
        }
        let mut rows = Vec::new();
        let images: Vec<String> = request.split(r#""data":""#).skip(1).map(|rest| {
            let raw = from_base64(rest.split('"').next().unwrap());
            let hash = u64::from_le_bytes(sha256::digest(&[&raw])[..8].try_into().unwrap());
            rows.extend(Self::rows(&raw));
            format!(r#"{{"rows":{},"grid":[39,39,13,13],"bytes":{},"hash":{hash}}}"#, Self::ROWS, raw.len())
        }).collect();
        count.fetch_add(images.len(), Ordering::SeqCst);
        (format!(r#"{{"ok":true,"model_id":"test-encoder/v1","images":[{}]}}"#, images.join(",")), rows)
    }

    /// How many images came since the last time.
    fn got(&self) -> usize {
        self.images.swap(0, Ordering::SeqCst)
    }
}

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn to_base64(raw: &[u8]) -> String {
    raw.chunks(3).flat_map(|c| {
        let n = u32::from_be_bytes([0, c[0], *c.get(1).unwrap_or(&0), *c.get(2).unwrap_or(&0)]);
        (0..4).map(move |i| if i <= c.len() { BASE64[((n >> (18 - 6 * i)) & 63) as usize] as char } else { '=' })
    }).collect()
}

fn from_base64(text: &str) -> Vec<u8> {
    let digits: Vec<u32> = text.bytes().take_while(|&b| b != b'=').map(|b| BASE64.iter().position(|&t| t == b).unwrap() as u32).collect();
    digits.chunks(4).flat_map(|c| {
        let n = c.iter().fold(0, |n, d| n << 6 | d) << (6 * (4 - c.len()));
        n.to_be_bytes()[1..c.len()].to_vec()
    }).collect()
}

/// The head of a PNG of one pixel, and `n` to tell it from others: this frontend only reads the size.
fn png(n: usize) -> String {
    let mut file = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR\0\0\0\x01\0\0\0\x01\x08\x02\0\0\0\x90\x77\x53\xde\0\0\0\x08tEXt".to_vec();
    file.extend((n as u64).to_be_bytes());
    file.extend(b"\0\0\0\0\0\0\0\0IEND\xae\x42\x60\x82");
    to_base64(&file)
}

fn webp() -> String {
    let size = 544u16.to_le_bytes();
    to_base64(&[&b"RIFF\x16\0\0\0WEBPVP8 \x0a\0\0\0\0\0\0\x9d\x01\x2a"[..], &size, &size].concat())
}

fn chat_with(images: impl Iterator<Item = (&'static str, String)>) -> String {
    let blocks: Vec<String> = images
        .map(|(kind, data)| format!(r#"{{"type":"image_url","image_url":{{"url":"data:image/{kind};base64,{data}"}}}}"#))
        .collect();
    format!(r#"{{"messages":[{{"role":"user","content":[{}]}}],"temperature":0,"max_tokens":4}}"#, blocks.join(","))
}

fn build_external_spool_mock_lib(dir: &Path) -> PathBuf {
    let c_path = dir.join("spool_mock.c");
    let so_path = dir.join("libds41_spool_mock.so");
    let include_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../include");
    let src = r#"
#include "ds41_fast.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_KEYS 512
#define MAX_REQS 64

struct ds41_engine_t {
    uint32_t max_model_len;
    uint32_t max_slots;
    uint8_t vision_active;
    uint64_t next_gen;
    uint64_t next_batch;
    size_t n_keys;
    uint8_t keys[MAX_KEYS][32];
    uint64_t gens[MAX_KEYS];
    size_t n_reqs;
    uint64_t reqs[MAX_REQS];
    ds41_metrics_t metrics;
};

static int find_key(const ds41_engine_t* e, const uint8_t key[32]) {
    for (size_t i = 0; i < e->n_keys; ++i) {
        if (memcmp(e->keys[i], key, 32) == 0) return (int)i;
    }
    return -1;
}

ds41_status_t ds41_engine_create(const ds41_init_cfg_t* cfg, ds41_engine_t** out_engine) {
    if (!cfg || !out_engine) return DS41_ERR_INVALID_ARG;
    if (cfg->abi_version != DS41_ABI_VERSION) return DS41_ERR_ABI_MISMATCH;
    ds41_engine_t* e = (ds41_engine_t*)calloc(1, sizeof(ds41_engine_t));
    if (!e) return DS41_ERR_OOM_FLOOR;
    e->max_model_len = cfg->max_model_len ? cfg->max_model_len : 131072;
    e->max_slots = cfg->max_slots ? cfg->max_slots : 4;
    e->vision_active = cfg->enable_vision;
    e->next_gen = 1;
    e->next_batch = 1;
    *out_engine = e;
    return DS41_OK;
}

void ds41_engine_destroy(ds41_engine_t* engine) {
    free(engine);
}

ds41_status_t ds41_engine_info(const ds41_engine_t* engine, ds41_engine_info_t* out_info) {
    if (!engine || !out_info) return DS41_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = DS41_ABI_VERSION;
    out_info->max_model_len = engine->max_model_len;
    out_info->capabilities = DS41_CAP_VISION_PACK_1214 | DS41_CAP_IMG_SPOOL;
    out_info->kv_pool_tokens = 65536;
    out_info->max_slots = engine->max_slots;
    out_info->vision_active = engine->vision_active;
    snprintf(out_info->engine_name, sizeof(out_info->engine_name), "mock-spool");
    return DS41_OK;
}

static ds41_status_t enqueue_req(ds41_engine_t* e, uint64_t req_id) {
    if (e->n_reqs >= MAX_REQS) return DS41_ERR_ADMISSION;
    e->reqs[e->n_reqs++] = req_id;
    e->metrics.active_slots = (uint32_t)e->n_reqs;
    return DS41_OK;
}

ds41_status_t ds41_engine_submit(ds41_engine_t* e, const ds41_req_params_t* p, const int32_t* tok, size_t n) {
    (void)tok; (void)n;
    if (!e || !p) return DS41_ERR_INVALID_ARG;
    return enqueue_req(e, p->request_id);
}

ds41_status_t ds41_engine_submit_ex(
    ds41_engine_t* e, const ds41_req_params_t* p, const int32_t* tok, size_t n,
    const ds41_submit_opts_t* opts, uint32_t* out_cached) {
    (void)tok; (void)n; (void)opts;
    if (out_cached) *out_cached = 0;
    if (!e || !p) return DS41_ERR_INVALID_ARG;
    return enqueue_req(e, p->request_id);
}

ds41_status_t ds41_engine_submit_vl(
    ds41_engine_t* e, const ds41_req_params_t* p, const int32_t* tok, size_t n,
    const ds41_image_input_t* imgs, size_t n_imgs) {
    (void)e; (void)p; (void)tok; (void)n; (void)imgs; (void)n_imgs;
    return DS41_ERR_NOT_FOUND;
}

ds41_status_t ds41_engine_submit_images(
    ds41_engine_t* e, const ds41_req_params_t* p, const int32_t* tok, size_t n,
    ds41_image_ref_t* imgs, size_t n_imgs) {
    return ds41_engine_submit_images_ex(e, p, tok, n, imgs, n_imgs, NULL, NULL);
}

ds41_status_t ds41_engine_submit_images_ex(
    ds41_engine_t* e, const ds41_req_params_t* p, const int32_t* tok, size_t n,
    ds41_image_ref_t* imgs, size_t n_imgs, const ds41_submit_opts_t* opts, uint32_t* out_cached) {
    (void)tok; (void)n; (void)opts;
    if (out_cached) *out_cached = 0;
    if (!e || !p) return DS41_ERR_INVALID_ARG;
    int missing = 0;
    for (size_t i = 0; i < n_imgs; ++i) {
        if ((imgs[i].flags & DS41_IMAGE_FLAG_SPOOL) && imgs[i].spool_batch_handle != 0 && imgs[i].spool_file_gen != 0) {
            imgs[i].result = DS41_IMAGE_SPOOLED;
        } else if (find_key(e, imgs[i].source_id) >= 0) {
            imgs[i].result = DS41_IMAGE_SKIPPED;
        } else {
            imgs[i].result = DS41_IMAGE_NEEDED;
            missing = 1;
        }
    }
    if (missing) return DS41_ERR_IMAGE_DATA;
    return enqueue_req(e, p->request_id);
}

ds41_status_t ds41_engine_spool_acquire_batch(
    ds41_engine_t* e, const ds41_spool_key_req_t* reqs, size_t n, uint32_t timeout_ms,
    ds41_cancel_check_fn sc, void* cu, uint64_t* out_handle, ds41_spool_key_res_t* out_res) {
    (void)timeout_ms; (void)sc; (void)cu;
    if (!e || !reqs || !out_handle || !out_res) return DS41_ERR_INVALID_ARG;
    *out_handle = e->next_batch++;
    for (size_t i = 0; i < n; ++i) {
        int idx = find_key(e, reqs[i].spool_key);
        if (idx >= 0) {
            out_res[i].state = DS41_SPOOL_KEY_HIT_PINNED;
            out_res[i].reserved = 0;
            out_res[i].file_gen = e->gens[idx];
        } else {
            out_res[i].state = DS41_SPOOL_KEY_WRITER_OWNED;
            out_res[i].reserved = 0;
            out_res[i].file_gen = 0;
        }
    }
    return DS41_OK;
}

ds41_status_t ds41_engine_spool_commit_key(
    ds41_engine_t* e, uint64_t batch_handle, const uint8_t key[32],
    const uint8_t vid[32], uint32_t rows, const uint16_t* bf16, uint64_t* out_gen) {
    (void)batch_handle; (void)vid; (void)rows; (void)bf16;
    if (!e || !key || !out_gen) return DS41_ERR_INVALID_ARG;
    int idx = find_key(e, key);
    if (idx < 0) {
        if (e->n_keys >= MAX_KEYS) return DS41_ERR_OOM_FLOOR;
        idx = (int)e->n_keys++;
        memcpy(e->keys[idx], key, 32);
        e->gens[idx] = e->next_gen++;
    }
    *out_gen = e->gens[idx];
    return DS41_OK;
}

ds41_status_t ds41_engine_spool_abort_key(ds41_engine_t* e, uint64_t bh, const uint8_t key[32]) {
    (void)e; (void)bh; (void)key;
    return DS41_OK;
}

ds41_status_t ds41_engine_spool_wait_inflight(
    ds41_engine_t* e, uint64_t bh, uint32_t timeout_ms, ds41_cancel_check_fn sc, void* cu,
    ds41_spool_key_res_t* res, size_t n) {
    (void)e; (void)bh; (void)timeout_ms; (void)sc; (void)cu; (void)res; (void)n;
    return DS41_OK;
}

void ds41_engine_spool_release_batch(ds41_engine_t* e, uint64_t bh) {
    (void)e; (void)bh;
}

ds41_status_t ds41_engine_spool_stats(const ds41_engine_t* e, ds41_spool_stats_t* out) {
    if (!e || !out) return DS41_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    out->cap_bytes = 1ULL << 30;
    return DS41_OK;
}

ds41_status_t ds41_engine_cancel(ds41_engine_t* e, uint64_t req_id) {
    if (!e) return DS41_ERR_INVALID_ARG;
    for (size_t i = 0; i < e->n_reqs; ++i) {
        if (e->reqs[i] == req_id) {
            e->reqs[i] = e->reqs[--e->n_reqs];
            e->metrics.active_slots = (uint32_t)e->n_reqs;
            return DS41_OK;
        }
    }
    return DS41_ERR_NOT_FOUND;
}

ds41_status_t ds41_engine_cancel_async(ds41_engine_t* e, uint64_t req_id) {
    (void)e; (void)req_id;
    return DS41_OK;
}

ds41_status_t ds41_engine_abort_all(ds41_engine_t* e) {
    if (!e) return DS41_ERR_INVALID_ARG;
    e->n_reqs = 0;
    e->metrics.active_slots = 0;
    return DS41_OK;
}

ds41_status_t ds41_engine_step(ds41_engine_t* e, ds41_step_token_t* out, size_t max_out, size_t* out_n) {
    if (!e || !out || !out_n) return DS41_ERR_INVALID_ARG;
    size_t n = 0;
    while (e->n_reqs > 0 && n < max_out) {
        uint64_t id = e->reqs[--e->n_reqs];
        out[n].request_id = id;
        out[n].token_id = 1;
        out[n].is_finished = 1;
        out[n].finish_reason = 1;
        out[n].from_sam = 0;
        out[n].reserved = 0;
        ++n;
    }
    e->metrics.steps_total++;
    e->metrics.emitted_tokens_total += n;
    e->metrics.active_slots = (uint32_t)e->n_reqs;
    *out_n = n;
    return DS41_OK;
}

ds41_status_t ds41_engine_step_early(
    ds41_engine_t* e, ds41_step_token_t* out, size_t max_out, size_t* out_n,
    ds41_early_tokens_fn on_early, void* user) {
    (void)on_early; (void)user;
    return ds41_engine_step(e, out, max_out, out_n);
}

ds41_status_t ds41_engine_health_generate(ds41_engine_t* e, uint32_t timeout_ms) {
    (void)e; (void)timeout_ms;
    return DS41_OK;
}

ds41_status_t ds41_engine_metrics(const ds41_engine_t* e, ds41_metrics_t* out) {
    if (!e || !out) return DS41_ERR_INVALID_ARG;
    *out = e->metrics;
    return DS41_OK;
}
"#;
    std::fs::write(&c_path, src).unwrap();
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let status = Command::new(&cc)
        .args(["-O2", "-shared", "-fPIC", "-I"])
        .arg(&include_dir)
        .arg(&c_path)
        .arg("-o")
        .arg(&so_path)
        .status()
        .expect("compile spool mock");
    assert!(status.success(), "cc failed building spool_mock.c");
    so_path
}

#[test]
fn images_go_to_the_external_encoder() {
    let encoder = Encoder::start();
    let dir = directory("vision");
    let lib = build_external_spool_mock_lib(&dir);
    let port = free_port();
    let url = format!("tcp://127.0.0.1:{}", encoder.port);
    let _server = start(&dir, port, &["--vision", "--lib", lib.to_str().unwrap(), "--external-vision-url", &url], &[("DS41_EXTERNAL_VISION_PROBE_INTERVAL_MS", "100")]);
    let send = |body: &str| post(port, "/v1/chat/completions", "", body);
    let one = |n: usize| chat_with(std::iter::once(("png", png(n))));

    let health = get(port, "/health/vision");
    assert!(is_200(&health) && health.ends_with(
        r#"{"status":"ok","ready":true,"vision_enabled":true,"external_vision":true,"mode":"external_spool","generation":1,"model_id":"test-encoder/v1"}"#
    ), "{health}");
    let load = get(port, "/health/load");
    assert!(
        load.contains(r#""cluster_img_cap_rows":16384"#)
            && load.contains(r#""req_img_max_count":128,"req_img_max_rows":131072"#),
        "{load}"
    );

    // Counting tokens needs no encoder. The second request with an image does not, either.
    let counted = post(port, "/v1/messages/count_tokens", "", &one(1));
    assert!(is_200(&counted) && encoder.got() == 0, "{counted}");
    for calls in [1, 0] {
        let answer = send(&one(1));
        assert!(is_200(&answer), "{answer}");
        assert_eq!(encoder.got(), calls);
    }
    // WebP, the other routes, and an image in a tool result.
    let answer = send(&chat_with(std::iter::once(("webp", webp()))));
    assert!(is_200(&answer) && encoder.got() == 1, "{answer}");
    let source = |n: usize| format!(r#"{{"type":"image","source":{{"type":"base64","media_type":"image/png","data":"{}"}}}}"#, png(n));
    let messages = format!(
        r#"{{"messages":[{{"role":"user","content":[{}]}},{{"role":"assistant","content":[{{"type":"tool_use","id":"t1","name":"f","input":{{}}}}]}},{{"role":"user","content":[{{"type":"tool_result","tool_use_id":"t1","content":[{}]}}]}}],"max_tokens":4}}"#,
        source(2), source(3)
    );
    let answer = post(port, "/v1/messages", "", &messages);
    assert!(is_200(&answer) && encoder.got() == 2, "{answer}");
    let responses = |n: usize| format!(
        r#"{{"input":[{{"role":"user","content":[{{"type":"input_image","image_url":"data:image/png;base64,{}"}}]}}],"max_output_tokens":4,"store":false}}"#,
        png(n)
    );
    let answer = post(port, "/v1/responses", "", &responses(4));
    assert!(is_200(&answer) && encoder.got() == 1, "{answer}");

    // 129 images: 32 are left out after the first 16, and the answer says so.
    let answer = send(&chat_with((0..129).map(|n| ("png", png(1000 + n)))));
    assert!(answer.starts_with("HTTP/1.1 200 ") && answer.contains("\r\nX-Ds-Images-Omitted: 32\r\n"), "{answer}");
    assert_eq!(encoder.got(), 97);
    assert!(is_200(&send(CHAT)));

    // Without the encoder: text and images that were there before go on, new images get a 503.
    encoder.up.store(false, Ordering::SeqCst);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let health = get(port, "/health/vision");
        if health.starts_with("HTTP/1.1 503 ") {
            assert!(health.contains(r#""status":"error","ready":false,"vision_enabled":true,"external_vision":true"#), "{health}");
            break;
        }
        assert!(Instant::now() < deadline, "{health}");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(is_200(&get(port, "/health")) && is_200(&send(CHAT)) && is_200(&send(&one(1))));
    for (path, body, expect) in [
        ("/v1/chat/completions", one(5), r#""code":"vision_unavailable""#),
        ("/v1/chat/completions", one(5).replacen('{', r#"{"stream":true,"#, 1), r#""code":"vision_unavailable""#),
        ("/v1/messages", one(5), r#""type":"overloaded_error""#),
        ("/v1/messages", one(5).replacen('{', r#"{"stream":true,"#, 1), r#""type":"overloaded_error""#),
        ("/v1/responses", responses(5), r#""code":"vision_unavailable""#),
        ("/v1/responses", responses(5).replacen('{', r#"{"stream":true,"#, 1), r#""code":"vision_unavailable""#),
    ] {
        let answer = post(port, path, "", &body);
        assert!(answer.starts_with("HTTP/1.1 503 ") && answer.contains("\r\nRetry-After: 1\r\n") && answer.contains(expect), "{path}: {answer}");
    }
    assert_eq!(encoder.got(), 0);
    encoder.up.store(true, Ordering::SeqCst);
    let answer = send(&one(5)); // it asks at once, whatever the probe in the background saw last
    assert!(is_200(&answer) && encoder.got() == 1, "{answer}");

    let metrics = get(port, "/metrics");
    for name in ["ds41_external_vision_images_total 103", "ds41_external_vision_identity_rekeys_total 0", "# TYPE ds41_external_vision_errors_total counter"] {
        assert!(metrics.contains(name), "{name}: {metrics}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The mock engine writes the same 90 tokens again and again: a loop after 4 x 90. Only `--loop-guard` ends it there.
#[test]
fn an_answer_that_loops_ends_early_and_gives_its_place_back() {
    let limit = 30_000;
    let routes = [
        ("/v1/chat/completions", r#""messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"none","max_tokens""#, r#""finish_reason":"length","stop_reason":"repetition_guard""#, r#""completion_tokens":"#),
        ("/v1/completions", r#""prompt":"Hi","max_tokens""#, r#""finish_reason":"length","stop_reason":"repetition_guard""#, r#""completion_tokens":"#),
        ("/v1/messages", r#""messages":[{"role":"user","content":"Hi"}],"max_tokens""#, r#""stop_reason":"repetition_guard""#, r#""output_tokens":"#),
        ("/v1/responses", r#""input":"Hi","store":false,"max_output_tokens""#, r#""incomplete_details":{"reason":"repetition_guard"}"#, r#""output_tokens":"#),
    ];
    let body = |fields: &str, stream: bool, max: usize| {
        let usage = if stream && fields.contains("prompt") { r#","stream_options":{"include_usage":true}"# } else { "" };
        format!(r#"{{{fields}:{max},"temperature":0,"stream":{stream}{usage}}}"#)
    };
    let number = |text: &str, key: &str| -> usize {
        let rest = text.rsplit(key).next().unwrap().trim_start();
        rest.split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap_or_else(|_| panic!("{key} in {text}"))
    };
    let dir = directory("loops");
    let port = free_port();
    let _server = start(&dir, port, &["--loop-guard"], &[("DS41_MOCK_STEP_US", "500")]);
    let mut trips = 0;
    for (path, fields, reason, used) in routes {
        for stream in [false, true] {
            let before = number(&get(port, "/metrics"), "\nds41_emitted_tokens_total");
            let answer = post(port, path, "", &body(fields, stream, limit));
            trips += 1;
            assert!(is_200(&answer) && answer.contains(reason), "{path}: {answer}");
            assert_eq!(number(&answer, used), 360, "{path}: {answer}");
            // The engine stopped, and the place is free.
            let deadline = Instant::now() + Duration::from_secs(5);
            while !get(port, "/health/load").contains(r#""active_slots":0,"queued_reqs":0"#) {
                assert!(Instant::now() < deadline, "{path}: the place is still taken");
                std::thread::sleep(Duration::from_millis(5));
            }
            let written = number(&get(port, "/metrics"), "\nds41_emitted_tokens_total") - before;
            assert!((360..=620).contains(&written), "{path}: the engine wrote {written}"); // at most 256 steps ahead of us
            std::thread::sleep(Duration::from_millis(50));
            assert_eq!(number(&get(port, "/metrics"), "\nds41_emitted_tokens_total") - before, written, "{path}: it writes on");
        }
    }
    let metrics = get(port, "/metrics");
    assert_eq!(number(&metrics, "\nds41_loop_guard_trips_total"), trips);
    assert!(metrics.contains("outcome=\"ok\"} 8\n"), "{metrics}");

    // By default, and with a switch that turns it off, whatever else is there: the answers go on and are counted.
    let (step, on, off) = (("DS41_MOCK_STEP_US", "500"), ("DS41_LOOP_GUARD", "1"), ("DS41_NO_LOOP_GUARD", "1"));
    for (args, env, ends) in [
        (&[][..], &[step][..], false),
        (&["--loop-guard", "--no-loop-guard"], &[step], false),
        (&["--loop-guard"], &[step, off], false),
        (&[], &[step, on, off], false),
        (&[], &[step, on], true),
    ] {
        let port = free_port();
        let _server = start(&dir, port, args, env);
        for (path, fields, reason, used) in routes {
            for stream in [false, true] {
                let answer = post(port, path, "", &body(fields, stream, 450));
                assert!(is_200(&answer) && answer.contains(reason) == ends, "{args:?} {env:?} {path}: {answer}");
                assert_eq!(number(&answer, used), if ends { 360 } else { 450 }, "{args:?} {env:?} {path}: {answer}");
            }
        }
        let metrics = get(port, "/metrics");
        assert_eq!(number(&metrics, "\nds41_loop_guard_trips_total"), if ends { 8 } else { 0 });
        assert_eq!(number(&metrics, "\nds41_loop_guard_matches_total"), 8);
        let load = get(port, "/health/load");
        assert!(load.contains(r#""tools_params_canonicalized":false"#), "{load}");
        assert!(load.contains(&format!(r#""loop_guard_cuts":{ends},"loop_guard_matches":8,"#)), "{load}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn parse_proc_maps_line(ln: &str) -> Option<(&str, &str)> {
    let mut rest = ln.trim_start();
    let mut perms = "";
    for field_idx in 0..5 {
        let end = rest.find(|c: char| c.is_ascii_whitespace())?;
        let tok = &rest[..end];
        if field_idx == 1 {
            perms = tok;
        }
        rest = rest[end..].trim_start();
    }
    (!rest.is_empty()).then_some((perms, rest))
}

#[test]
fn proc_maps_parser_preserves_paths_with_spaces() {
    let line = "7f1234560000-7f1234561000 rw-s 00000000 00:1a 123456   /tmp/dir with spaces/worker-shm/credit.shm";
    assert_eq!(
        parse_proc_maps_line(line),
        Some(("rw-s", "/tmp/dir with spaces/worker-shm/credit.shm"))
    );
    assert_eq!(parse_proc_maps_line("7f12-7f13 r--p 0000 00:00 0"), None);
}

// host_credit SHM ledger is Linux-only (non-Linux hosts return ErrorKind::Unsupported in host_credit::eager_init);
// on Linux, fail loudly if the mock library is missing (never silent-skip) and assert the exact mapped SHM path.
#[cfg(target_os = "linux")]
#[test]
fn worker_maps_host_credit_shm_when_enabled() {
    let dir = directory("worker-shm");
    let shm_path = dir.join("credit.shm");
    let lib = std::env::var("DS41_MOCK_LIB").unwrap_or_else(|_| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../build/libds41_mock.so")
            .to_string_lossy()
            .into_owned()
    });
    assert!(
        Path::new(&lib).is_file(),
        "missing mock engine library at {lib}; build ../build/libds41_mock.so or set DS41_MOCK_LIB"
    );
    let canon_dir = std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
    let expected_raw = shm_path.to_string_lossy().into_owned();
    let expected_canon = canon_dir.join("credit.shm").to_string_lossy().into_owned();
    let child = command(&dir, &["--worker", "--rank", "1", "--world-size", "4", "--lib", &lib])
        .spawn()
        .expect("spawn worker");
    let mut running = Running(child);
    let pid = running.0.id();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut mapped = false;
    while Instant::now() < deadline {
        if let Ok(maps) = std::fs::read_to_string(format!("/proc/{pid}/maps")) {
            if maps.lines().any(|ln| {
                parse_proc_maps_line(ln).is_some_and(|(perms, path_col)| {
                    perms.contains("rw-s")
                        && (path_col == expected_raw.as_str()
                            || path_col == expected_canon.as_str())
                })
            }) {
                mapped = true;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(mapped, "worker pid {pid} did not map {}", shm_path.display());
    running.terminate();
    let _ = running.exit_code();
    let _ = std::fs::remove_dir_all(&dir);
}
