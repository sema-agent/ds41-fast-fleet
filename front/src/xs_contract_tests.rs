use super::*;
use crate::{ffi, parse_json, EngineDriver, JsonVal, StepRecv};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const KEY: &str = "xs-test-key-0123456789";
const CHAT_BODY: &str = r#"{"messages":[{"role":"user","content":"Hi"}],"temperature":0,"max_tokens":4,"reasoning_effort":0}"#;

fn mock_driver(slots: u32) -> EngineDriver {
    let engine = Arc::new(ffi::LoadedEngine::load(crate::default_lib_path(), slots).expect("load mock lib"));
    EngineDriver::new(engine)
}

fn keyed() -> Config {
    Config { key_digest: Some(sha256::digest(&[KEY.as_bytes()])), ..Config::open() }
}

fn host_names() -> [String; RANKS] {
    ["rank0", "rank1", "rank2", "rank3"].map(String::from)
}

/// Runs the gate: what it passed on, and what it wrote.
fn run(cfg: &Config, backend: &impl EngineBackend, req: &str) -> (Option<String>, String) {
    let mut out = Vec::new();
    let passed = gate_with(cfg, backend, req.to_string(), &mut out);
    (passed, String::from_utf8(out).unwrap())
}

fn get(path: &str, headers: &str) -> String {
    format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{headers}\r\n")
}

fn post(path: &str, headers: &str, body: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n{headers}Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

fn json_body(response: &str) -> JsonVal {
    parse_json(response.split_once("\r\n\r\n").expect("a body").1).expect("a JSON body")
}

fn unix_now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_millis() as u64
}

fn unix_now() -> f64 {
    unix_now_ms() as f64 / 1000.0
}

/// A rank with `avail_gib` available, of which the engine keeps 8 GiB as its floor.
fn rank(avail_gib: i64, sampled_unix_ms: u64) -> RankMem {
    RankMem { avail_mib: (avail_gib * 1024) as u64, credit_mib: (avail_gib - 8) * 1024, sampled_unix_ms }
}

/// A sample that its source, asked just now, says is `age_ms` old.
fn aged(avail_gib: i64, age_ms: u64) -> RankSample {
    RankSample::v1(rank(avail_gib, unix_now_ms() - age_ms), age_ms, Instant::now())
}

/// Four ranks with the given available memory, each `age_ms` old by the word of the source.
struct Ranks {
    avail_gib: [i64; RANKS],
    age_ms: [u64; RANKS],
}

impl RankMemSource for Ranks {
    fn sample(&self) -> Option<[RankSample; RANKS]> {
        Some(std::array::from_fn(|i| aged(self.avail_gib[i], self.age_ms[i])))
    }
}

/// A memory source whose samples are 4.9 s old when it is asked and that takes 0.4 s to hand them over.
struct Slow;

impl RankMemSource for Slow {
    fn sample(&self) -> Option<[RankSample; RANKS]> {
        let sample = aged(64, 8_300);
        std::thread::sleep(Duration::from_millis(400));
        Some([sample; RANKS])
    }
}

/// A memory source that holds what it was last given.
struct Held(Mutex<Option<[RankSample; RANKS]>>);

impl RankMemSource for Arc<Held> {
    fn sample(&self) -> Option<[RankSample; RANKS]> {
        *self.0.lock().unwrap()
    }
}

/// An engine during one of whose reads the memory source gets another content: as when the
/// thread that drives the engine takes a sample while a request thread puts an answer together.
/// `on_queue_depth`: the content changes when the queue depth is read, otherwise when the metrics are.
struct TurnsWhileRead {
    source: Arc<Held>,
    then: Option<[RankSample; RANKS]>,
    on_queue_depth: bool,
}

impl EngineBackend for TurnsWhileRead {
    fn max_model_len(&self) -> usize {
        8192
    }
    fn submit_request<'a>(&'a self, _: &ffi::Ds41ReqParams, _: Vec<i32>) -> Result<StepRecv<'a>, i32> {
        Err(ffi::DS41_ERR_ADMISSION)
    }
    fn metrics_snapshot(&self) -> ffi::Ds41Metrics {
        if !self.on_queue_depth {
            *self.source.0.lock().unwrap() = self.then;
        }
        ffi::Ds41Metrics::default()
    }
    fn queue_depth(&self) -> u64 {
        if self.on_queue_depth {
            *self.source.0.lock().unwrap() = self.then;
        }
        0
    }
    fn max_slots(&self) -> u32 {
        8
    }
}

/// An engine with three requests running and five waiting.
struct Busy;

impl EngineBackend for Busy {
    fn max_model_len(&self) -> usize {
        8192
    }
    fn submit_request<'a>(&'a self, _: &ffi::Ds41ReqParams, _: Vec<i32>) -> Result<StepRecv<'a>, i32> {
        Err(ffi::DS41_ERR_ADMISSION)
    }
    fn metrics_snapshot(&self) -> ffi::Ds41Metrics {
        ffi::Ds41Metrics { active_slots: 3, ..Default::default() }
    }
    fn queue_depth(&self) -> u64 {
        5
    }
    fn max_slots(&self) -> u32 {
        8
    }
}

/// A memory source that fails to sample.
struct NoSample;

impl RankMemSource for NoSample {
    fn sample(&self) -> Option<[RankSample; RANKS]> {
        None
    }
}

/// An engine that reports a fault.
struct Faulted;

impl EngineBackend for Faulted {
    fn max_model_len(&self) -> usize {
        8192
    }
    fn submit_request<'a>(&'a self, _: &ffi::Ds41ReqParams, _: Vec<i32>) -> Result<StepRecv<'a>, i32> {
        Err(ffi::DS41_ERR_INTERNAL)
    }
    fn metrics_snapshot(&self) -> ffi::Ds41Metrics {
        ffi::Ds41Metrics::default()
    }
    fn max_slots(&self) -> u32 {
        8
    }
    fn is_healthy(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------------------------------------
// The router's side, restated from its source so that the tests do not follow the code under test.
//
// These two functions judge ONE response by its shape. They are not the router: its state across
// samples (the maintenance and zero-capacity latches, credit debt, the memory floor, the admission
// of a request) is not modelled here. The fixture in testdata/ is meant to be fed to the router's
// own tests for that.
// ---------------------------------------------------------------------------------------------

#[derive(Debug, PartialEq)]
enum Verdict {
    /// Would be staged as a complete v2 sample (the router commits it later, engine.rs:6419).
    Full,
    /// `engine_load_supported: false`: only maintenance is attested.
    Compat,
    Rejected(&'static str),
}

fn as_u64(v: Option<&JsonVal>) -> Option<u64> {
    match v? {
        JsonVal::Num(n) => n.parse::<u64>().ok(),
        _ => None,
    }
}

fn finite(v: Option<&JsonVal>) -> Option<f64> {
    v?.as_f64().filter(|f| f.is_finite())
}

/// deepseek-router-rs `stage_load_payload_with_sent` (engine.rs:5899-6019) and
/// `parse_host_snapshot_inner` (engine.rs:6952-7026), with the router's default 10 s staleness.
/// Stricter than the router in two places that this frontend never uses: the router also takes
/// `hosts` as an object of four, and `at` as an ISO-8601 string.
fn router_sample_verdict(v: &JsonVal, expected_hosts: &[&str], wall: f64) -> Verdict {
    use Verdict::Rejected;
    if !matches!(v, JsonVal::Obj(_)) {
        return Rejected("not an object");
    }
    let version = match v.get("schema_version") {
        None => 1,
        Some(x) => match as_u64(Some(x)) {
            Some(n @ (1 | 2)) => n,
            _ => return Rejected("schema_version"),
        },
    };
    let v2 = version == 2;
    let supported = v.get("engine_load_supported").and_then(JsonVal::as_bool);
    if let Some(allow) = v.get("rdp_allow") {
        let ok = allow.as_arr().is_some_and(|a| a.len() <= 32 && a.iter().all(|x| finite(Some(x)).is_some()));
        if !ok {
            return Rejected("rdp_allow");
        }
    }
    if v.get("maint").and_then(JsonVal::as_bool).is_none() {
        return Rejected("maint");
    }
    if v2 && supported == Some(false) {
        return Verdict::Compat;
    }
    if v2 && supported != Some(true) {
        return Rejected("engine_load_supported");
    }
    for key in ["max_slots", "active_slots", "queued_reqs"] {
        if as_u64(v.get(key)).is_none() {
            return Rejected(key);
        }
    }
    let Some(hosts) = v.get("hosts").and_then(JsonVal::as_arr).filter(|h| v2 && h.len() == 4) else {
        return Rejected("hosts");
    };
    let mut seen: Vec<&str> = Vec::new();
    for host in hosts {
        let Some(name) = host.get("host").and_then(JsonVal::as_str).filter(|n| !n.is_empty() && !seen.contains(n))
        else {
            return Rejected("hosts[].host");
        };
        seen.push(name);
        let Some(at) = finite(host.get("at")) else {
            return Rejected("hosts[].at");
        };
        if !(-30.0..=10.0).contains(&(wall - at)) {
            return Rejected("hosts[].at age");
        }
        if finite(host.get("mem_avail_gib")).filter(|m| *m >= 0.0).is_none() {
            return Rejected("hosts[].mem_avail_gib");
        }
        if host.get("fresh").and_then(JsonVal::as_bool) != Some(true) {
            return Rejected("hosts[].fresh");
        }
        if finite(host.get("mem_credit_gib")).is_none() {
            return Rejected("hosts[].mem_credit_gib");
        }
    }
    if !expected_hosts.is_empty()
        && (seen.len() != expected_hosts.len() || !seen.iter().all(|n| expected_hosts.contains(n)))
    {
        return Rejected("expected hosts");
    }
    let engine_gen = match v.get("engine_gen") {
        Some(JsonVal::Num(n)) => n.parse::<u64>().ok(),
        Some(JsonVal::Str(s)) if (1..=16).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit()) => {
            u64::from_str_radix(s, 16).ok()
        }
        _ => None,
    };
    if engine_gen.filter(|&g| g != 0).is_none() {
        return Rejected("engine_gen");
    }
    if finite(v.get("min_mem_credit_gib")).is_none() {
        return Rejected("min_mem_credit_gib");
    }
    Verdict::Full
}

/// The router latches a worker whose sample says `max_slots: 0` (engine.rs:5814-5817), whatever the rest says.
fn router_zero_capacity_veto(v: &JsonVal) -> bool {
    as_u64(v.get("max_slots")) == Some(0)
}

/// deepseek-router-rs `replayable_probe_reject` (server.rs:7172-7204) with the reasons of metrics.rs:225-253:
/// the reason when the response is a refusal the router may replay on another worker.
fn router_replayable_reject(response: &str) -> Option<String> {
    const KNOWN: [&str; 10] = [
        "on_disk", "no_source", "no_session", "not_yield_eligible", "no_ram_persist", "session_busy",
        "unsupported", "new_images_unspooled", "no_slot", "persist_would_spill",
    ];
    let head = response.split_once("\r\n\r\n")?.0;
    let mut lines = head.lines();
    if lines.next()?.split_whitespace().nth(1)? != "503" {
        return None;
    }
    let token = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b));
    let (mut reason, mut saw_type) = (None, false);
    for line in lines {
        let (name, value) = line.split_once(':')?;
        let (name, value) = (name.trim(), value.trim());
        if name.eq_ignore_ascii_case("content-type") {
            if saw_type || value.contains(',') || value.to_ascii_lowercase().contains("text/event-stream") {
                return None;
            }
            saw_type = true;
            let mut parts = value.split(';').map(str::trim);
            let (kind, subtype) = parts.next()?.split_once('/')?;
            if !token(kind) || !token(subtype) || kind.contains('*') || subtype.contains('*') {
                return None;
            }
            for parameter in parts {
                let (key, val) = parameter.split_once('=')?;
                let val = val.trim();
                let val = val.strip_prefix('"').and_then(|v| v.strip_suffix('"')).unwrap_or(val);
                if !token(key.trim()) || !token(val) {
                    return None;
                }
            }
        }
        if name.eq_ignore_ascii_case("x-ds-warm-nest-reject") {
            if reason.is_some() {
                return None;
            }
            reason = Some(value.to_ascii_lowercase());
        }
    }
    reason.filter(|r| KNOWN.contains(&r.as_str()))
}

/// The status code and body of an HTTP response written by the gate.
fn status_and_body(response: &str) -> (u16, &str) {
    let (head, body) = response.split_once("\r\n\r\n").expect("a body");
    (head.split_whitespace().nth(1).expect("a status").parse().expect("a status code"), body)
}

/// What every failed probe must look like to the router: 503, and a body that neither sets the
/// maintenance latch nor carries slots, hosts or credit (server.rs:8261-8267, 8311-8323).
fn assert_failed_probe(status: u16, body: &str) {
    assert_eq!(status, 503, "{body}");
    assert_eq!(
        body,
        r#"{"schema_version":2,"engine_load_supported":false,"maint":false,"router_seq_causal_v1":false,"frontend":"ds41-serve"}"#
    );
}

fn same_json(a: &JsonVal, b: &JsonVal) -> bool {
    match (a, b) {
        (JsonVal::Null, JsonVal::Null) => true,
        (JsonVal::Bool(x), JsonVal::Bool(y)) => x == y,
        (JsonVal::Num(x), JsonVal::Num(y)) => x.parse::<f64>().ok() == y.parse::<f64>().ok(),
        (JsonVal::Str(x), JsonVal::Str(y)) => x == y,
        (JsonVal::Arr(x), JsonVal::Arr(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same_json(p, q)),
        (JsonVal::Obj(x), JsonVal::Obj(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|((k, p), (l, q))| k == l && same_json(p, q))
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------
// GET /health/load
// ---------------------------------------------------------------------------------------------

#[test]
fn load_is_compat_while_no_rank_memory_exists() {
    let driver = mock_driver(3);
    // Host names alone do not make the sample complete.
    let cfg = Config { load_hosts: Some(host_names()), ..Config::open() };
    for path in ["/health/load", "/health/load?fresh=1"] {
        let (passed, resp) = run(&cfg, &driver, &get(path, ""));
        assert!(passed.is_none());
        assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{resp}");
        assert!(resp.contains("\r\nCache-Control: no-store\r\n"), "{resp}");
        let j = json_body(&resp);
        assert_eq!(router_sample_verdict(&j, &[], unix_now()), Verdict::Compat, "{resp}");
        assert!(!router_zero_capacity_veto(&j));
        assert_eq!(j.get("maint").and_then(JsonVal::as_bool), Some(false));
        // Slots come from the mock engine the driver wraps.
        assert_eq!(as_u64(j.get("max_slots")), Some(3));
        assert_eq!(as_u64(j.get("active_slots")), Some(0));
        assert_eq!(as_u64(j.get("queued_reqs")), Some(0));
        assert!(j.get("hosts").is_none() && j.get("min_mem_credit_gib").is_none(), "{resp}");
        assert_eq!(j.get("router_seq_causal_v1").and_then(JsonVal::as_bool), Some(false));
        let gen = j.get("engine_gen").and_then(JsonVal::as_str).expect("engine_gen");
        assert!(gen.len() == 16 && u64::from_str_radix(gen, 16).is_ok_and(|g| g != 0), "{gen}");
    }
    // The three counts are read from the backend, each from its own call.
    let (status, body) = {
        let resp = run(&cfg, &Busy, &get("/health/load", "")).1;
        let (status, body) = status_and_body(&resp);
        (status, parse_json(body).expect("JSON"))
    };
    assert_eq!(status, 200);
    assert_eq!(
        [as_u64(body.get("max_slots")), as_u64(body.get("active_slots")), as_u64(body.get("queued_reqs"))],
        [Some(8), Some(3), Some(5)]
    );

    // The generation is fixed for a configuration. That two starts differ is checked on the real binary
    // (tests/xs_startup.rs).
    let first = json_body(&run(&cfg, &driver, &get("/health/load", "")).1);
    let again = json_body(&run(&cfg, &driver, &get("/health/load", "")).1);
    assert!(same_json(first.get("engine_gen").unwrap(), again.get("engine_gen").unwrap()));
}

#[test]
fn load_is_full_only_with_fresh_memory_of_all_four_ranks() {
    let driver = mock_driver(5);
    let ranks = |age_ms| Some(Box::new(Ranks { avail_gib: [96, 88, 90, 101], age_ms }) as Box<dyn RankMemSource>);
    let cfg = |age_ms| Config { load_hosts: Some(host_names()), rank_mem: ranks(age_ms), ..Config::open() };
    let fresh = |resp: &str| -> Vec<bool> {
        let j = json_body(resp);
        let hosts = j.get("hosts").and_then(JsonVal::as_arr).expect("hosts");
        hosts.iter().map(|h| h.get("fresh").and_then(JsonVal::as_bool).expect("fresh")).collect()
    };

    let (_, resp) = run(&cfg([200; RANKS]), &driver, &get("/health/load", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK\r\n") && resp.contains("\r\nCache-Control: no-store\r\n"), "{resp}");
    let j = json_body(&resp);
    assert_eq!(router_sample_verdict(&j, &RANK_NAMES, unix_now()), Verdict::Full, "{resp}");
    assert_eq!(as_u64(j.get("max_slots")), Some(5));
    // The smallest credit is the one the source gave for the rank with 88 GiB.
    assert_eq!(j.get("min_mem_credit_gib").and_then(JsonVal::as_f64), Some(80.0));
    // A router configured with other host names refuses the sample.
    assert_eq!(
        router_sample_verdict(&j, &["a", "b", "c", "d"], unix_now()),
        Verdict::Rejected("expected hosts")
    );

    // One rank sampled 9 s ago: past the 8.5 s freshness limit (`RANK_FRESH_MS`),
    // so the router refuses the whole sample instead of admitting on three ranks.
    let (_, resp) = run(&cfg([200, 200, 9_000, 200]), &driver, &get("/health/load", ""));
    // Still 200: the router must read this body and reject the sample, which a 503 would not say.
    assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{resp}");
    let j = json_body(&resp);
    assert_eq!(fresh(&resp), [true, true, false, true]);
    // The stale rank still says what it last had; only the total is withheld.
    let hosts = j.get("hosts").and_then(JsonVal::as_arr).expect("hosts");
    assert_eq!(hosts[2].get("mem_avail_gib").and_then(JsonVal::as_f64), Some(90.0));
    assert_eq!(hosts[2].get("mem_credit_gib").and_then(JsonVal::as_f64), Some(82.0));
    assert!(matches!(j.get("min_mem_credit_gib"), Some(JsonVal::Null)), "{resp}");
    assert_eq!(router_sample_verdict(&j, &RANK_NAMES, unix_now()), Verdict::Rejected("hosts[].fresh"));

    // A source that cannot sample is a failed probe, not the compatibility form the router may admit on.
    let none = Config { load_hosts: Some(host_names()), rank_mem: Some(Box::new(NoSample)), ..Config::open() };
    let (_, resp) = run(&none, &driver, &get("/health/load", ""));
    let (status, body) = status_and_body(&resp);
    assert_failed_probe(status, body);
    // And so is a source without the host names to report it under.
    let nameless = Config { rank_mem: ranks([200; RANKS]), ..Config::open() };
    let (_, resp) = run(&nameless, &driver, &get("/health/load", ""));
    let (status, body) = status_and_body(&resp);
    assert_failed_probe(status, body);

    // A rank with less memory than the engine's floor has negative credit, and the sample says so.
    let low = Config {
        load_hosts: Some(host_names()),
        rank_mem: Some(Box::new(Ranks { avail_gib: [96, 6, 90, 101], age_ms: [200; RANKS] })),
        ..Config::open()
    };
    let resp = run(&low, &driver, &get("/health/load", "")).1;
    assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{resp}");
    let j = json_body(&resp);
    assert_eq!(j.get("min_mem_credit_gib").and_then(JsonVal::as_f64), Some(-2.0));
    assert_eq!(router_sample_verdict(&j, &RANK_NAMES, unix_now()), Verdict::Full, "{resp}");

    // What the source takes to hand its samples over counts as age: 4.9 s old when it was asked,
    // 0.4 s to answer, 5.3 s, past this frontend's 5 s.
    let slow = Config { load_hosts: Some(host_names()), rank_mem: Some(Box::new(Slow)), ..Config::open() };
    let resp = run(&slow, &driver, &get("/health/load", "")).1;
    assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{resp}");
    assert_eq!(fresh(&resp), [false; RANKS], "{resp}");
    assert!(matches!(json_body(&resp).get("min_mem_credit_gib"), Some(JsonVal::Null)), "{resp}");
}

/// The memory is the last thing an answer reads. What the source came to hold while the answer
/// was being put together is what is answered, not a copy from before.
#[test]
fn load_answers_with_the_memory_as_it_is_when_everything_else_was_read() {
    let good: [RankSample; RANKS] = std::array::from_fn(|i| aged([96, 88, 90, 101][i], 200));
    let mut one_unread = good;
    one_unread[1].mem.sampled_unix_ms = 0;
    let mut one_stale = good;
    one_stale[3].age_ms = 9_000;
    // The content changes during the last of the other reads, and in a second pass during the
    // one before it: both times the answer must be the same.
    let answer = |first: Option<[RankSample; RANKS]>, then: Option<[RankSample; RANKS]>| {
        let [last, earlier] = [true, false].map(|on_queue_depth| {
            let source = Arc::new(Held(Mutex::new(first)));
            let cfg = Config {
                load_hosts: Some(host_names()),
                rank_mem: Some(Box::new(Arc::clone(&source))),
                engine_gen: 7,
                ..Config::open()
            };
            let resp = run(&cfg, &TurnsWhileRead { source, then, on_queue_depth }, &get("/health/load", "")).1;
            let (status, body) = status_and_body(&resp);
            (status, body.to_string())
        });
        assert_eq!(last, earlier);
        last
    };
    let flags = |body: &str| -> Vec<bool> {
        let j = parse_json(body).unwrap_or_else(|e| panic!("{e}: {body}"));
        let hosts = j.get("hosts").and_then(JsonVal::as_arr).expect("hosts");
        hosts.iter().map(|h| h.get("fresh").and_then(JsonVal::as_bool).expect("fresh")).collect()
    };
    let total = |body: &str| parse_json(body).unwrap().get("min_mem_credit_gib").and_then(JsonVal::as_f64);

    // Nothing changes meanwhile: the full form with a total.
    let (status, body) = answer(Some(good), Some(good));
    assert_eq!((status, flags(&body), total(&body)), (200, vec![true; RANKS], Some(80.0)), "{body}");
    // Four fresh ranks when the answer began, a failed call by the time the memory is read.
    let (status, body) = answer(Some(good), None);
    assert_failed_probe(status, &body);
    // Four fresh ranks when the answer began, one of them unread or stale by then.
    let (status, body) = answer(Some(good), Some(one_unread));
    assert_eq!((status, flags(&body)), (200, vec![true, false, true, true]), "{body}");
    assert!(body.contains(r#"{"host":"rank1","mem_avail_gib":0,"mem_credit_gib":null,"at":0,"fresh":false}"#), "{body}");
    assert!(body.contains(r#""min_mem_credit_gib":null"#), "{body}");
    let (status, body) = answer(Some(good), Some(one_stale));
    assert_eq!((status, flags(&body)), (200, vec![true, true, true, false]), "{body}");
    assert!(body.contains(r#""min_mem_credit_gib":null"#), "{body}");
    // And the other way round: a failure when the answer began, a good sample by then.
    let (status, body) = answer(None, Some(good));
    assert_eq!((status, flags(&body), total(&body)), (200, vec![true; RANKS], Some(80.0)), "{body}");
}

fn inputs<'a>(hosts: Option<&'a [String; RANKS]>, ranks: Option<[(RankMem, u64); RANKS]>) -> LoadInputs<'a> {
    LoadInputs::basic(
        false,
        true,
        4,
        2,
        1,
        7,
        hosts,
        true,
        ranks,
    )
}

#[test]
fn load_is_compat_only_without_a_source_and_never_reports_zero_slots() {
    let hosts = host_names();
    let ranks = [(rank(64, 1_000_000), 1_000); RANKS];
    let verdict = |inp: &LoadInputs| {
        let (status, body) = load_body(inp);
        let j = parse_json(&body).unwrap_or_else(|e| panic!("{e}: {body}"));
        assert!(!router_zero_capacity_veto(&j) && !body.contains("\"max_slots\":0"), "{body}");
        (status, router_sample_verdict(&j, &[], 1001.0))
    };
    assert_eq!(verdict(&inputs(Some(&hosts), Some(ranks))), (200, Verdict::Full));
    // No source: the compatibility form, with or without host names.
    for hosts in [Some(&hosts), None] {
        let mut inp = inputs(hosts, None);
        inp.rank_source = false;
        assert_eq!(verdict(&inp), (200, Verdict::Compat));
    }
    // A source that failed as a whole, or that has no names to report under: a failed probe.
    let failed = |inp: &LoadInputs| {
        let (status, body) = load_body(inp);
        assert_failed_probe(status, &body);
    };
    failed(&inputs(Some(&hosts), None));
    failed(&inputs(None, Some(ranks)));
    // An unknown slot limit: a failed probe as well, and the key is never sent as 0.
    for (rank_source, ranks) in [(true, Some(ranks)), (false, None)] {
        let mut inp = inputs(Some(&hosts), ranks);
        (inp.rank_source, inp.max_slots) = (rank_source, 0);
        failed(&inp);
    }
    // An engine fault or a shutdown in progress, whatever else is known.
    for (rank_source, ranks) in [(true, Some(ranks)), (false, None)] {
        let mut inp = inputs(Some(&hosts), ranks);
        (inp.rank_source, inp.serving) = (rank_source, false);
        failed(&inp);
    }
    // A sample is fresh up to 8.5 seconds (`RANK_FRESH_MS`), that included (C06).
    for (age, fresh) in [(0, true), (8_500, true), (8_501, false), (u64::MAX, false)] {
        let mut aged = ranks;
        aged[0].1 = age;
        let j = parse_json(&load_body(&inputs(Some(&hosts), Some(aged))).1).unwrap();
        let first = &j.get("hosts").and_then(JsonVal::as_arr).unwrap()[0];
        assert_eq!(first.get("fresh").and_then(JsonVal::as_bool), Some(fresh), "age {age}");
        // Stale, the rank still says what it has; the total is what is withheld, as an explicit null.
        assert_eq!(first.get("mem_credit_gib").and_then(JsonVal::as_f64), Some(56.0), "age {age}");
        match j.get("min_mem_credit_gib") {
            Some(JsonVal::Null) => assert!(!fresh, "age {age}"),
            total => assert_eq!((total.and_then(JsonVal::as_f64), fresh), (Some(56.0), true), "age {age}"),
        }
    }
}

/// A rank the source could not read is said to be unread: nothing is made up for it, the other
/// three keep their figures, and the total is withheld so that the router rejects the sample.
#[test]
fn load_rank_that_cannot_be_read_is_reported_as_unread() {
    const UNREAD: &str = r#"{"host":"rank2","mem_avail_gib":0,"mem_credit_gib":null,"at":0,"fresh":false}"#;
    let hosts = host_names();
    let now = 1_798_156_801_500;
    // Three ranks that differ, so that one cannot stand in for another unnoticed.
    let others = [rank(64, now - 300), rank(72, now - 400), rank(80, now - 500)];
    let others_written = [
        r#"{"host":"rank0","mem_avail_gib":64,"mem_credit_gib":56,"at":1798156801.200,"fresh":true}"#,
        r#"{"host":"rank1","mem_avail_gib":72,"mem_credit_gib":64,"at":1798156801.100,"fresh":true}"#,
        r#"{"host":"rank3","mem_avail_gib":80,"mem_credit_gib":72,"at":1798156801.000,"fresh":true}"#,
    ];
    let body_with = |third: RankMem| {
        let ranks = [others[0], others[1], third, others[2]].map(|mem| (mem, 300));
        let (status, body) = load_body(&inputs(Some(&hosts), Some(ranks)));
        assert_eq!(status, 200, "{body}");
        for written in others_written {
            assert!(body.contains(written), "{third:?}: {body}");
        }
        body
    };
    let max = MAX_HOST_MIB as i64;
    let at = |avail_mib: u64, credit_mib: i64| RankMem { avail_mib, credit_mib, sampled_unix_ms: now - 300 };
    let unread = [
        // no sample
        RankMem { sampled_unix_ms: 0, ..others[0] },
        // figures no host has: nothing available, more than 16 TiB, credit above what is available
        // or below minus 16 TiB (a 64 GiB host reported in bytes or in kB where MiB are meant lands here)
        at(0, 0),
        at(0, -1024),
        at(MAX_HOST_MIB + 1, 0),
        at(u64::MAX, 0),
        at(64 << 30, 56 << 30),
        at(64 << 20, 56 << 20),
        at(65_536, 65_537),
        at(65_536, -max - 1),
        at(65_536, i64::MIN),
        at(65_536, i64::MAX),
    ];
    for third in unread {
        let body = body_with(third);
        assert!(body.contains(&format!(",{UNREAD},")), "{third:?}: {body}");
        assert!(body.contains(r#"],"min_mem_credit_gib":null,"#), "{third:?}: {body}");
        let j = parse_json(&body).unwrap_or_else(|e| panic!("{e}: {body}"));
        assert_ne!(router_sample_verdict(&j, &[], now as f64 / 1000.0), Verdict::Full, "{body}");
    }
    // The largest and the smallest figures that are still a host's.
    for (third, avail_gib, credit_gib) in [
        (at(1, 1), 1.0 / 1024.0, 1.0 / 1024.0),
        (at(1, -max), 1.0 / 1024.0, -16_384.0),
        (at(MAX_HOST_MIB, max), 16_384.0, 16_384.0),
        (at(65_536, 0), 64.0, 0.0),
        (at(65_536, -1), 64.0, -1.0 / 1024.0),
    ] {
        let body = body_with(third);
        let j = parse_json(&body).unwrap_or_else(|e| panic!("{e}: {body}"));
        let host = &j.get("hosts").and_then(JsonVal::as_arr).unwrap()[2];
        assert_eq!(host.get("fresh").and_then(JsonVal::as_bool), Some(true), "{body}");
        assert_eq!(host.get("mem_avail_gib").and_then(JsonVal::as_f64), Some(avail_gib), "{body}");
        assert_eq!(host.get("mem_credit_gib").and_then(JsonVal::as_f64), Some(credit_gib), "{body}");
        assert_eq!(j.get("min_mem_credit_gib").and_then(JsonVal::as_f64), Some(credit_gib.min(56.0)), "{body}");
        assert_eq!(router_sample_verdict(&j, &[], now as f64 / 1000.0), Verdict::Full, "{body}");
    }
    // The guard is against orders of magnitude, not against every unit mistake: a host that has
    // 8 GiB left and reports it in kB is taken for one with 8192 GiB.
    let body = body_with(at(8 << 20, 4 << 20));
    assert!(body.contains(r#"{"host":"rank2","mem_avail_gib":8192,"mem_credit_gib":4096,"#), "{body}");
    // The engine's name for a sample is written as it came, whatever it is, and has no part in
    // whether the sample is fresh: that is the age alone.
    for (age, fresh) in [(300, true), (9_000, false)] {
        let ranks = [others[0], others[1], RankMem { sampled_unix_ms: u64::MAX, ..others[0] }, others[2]];
        let (_, body) = load_body(&inputs(Some(&hosts), Some(ranks.map(|mem| (mem, age)))));
        assert!(body.contains(&format!(r#""at":18446744073709551.615,"fresh":{fresh}}}"#)), "{body}");
        let j = parse_json(&body).unwrap_or_else(|e| panic!("{e}: {body}"));
        assert_eq!(matches!(j.get("min_mem_credit_gib"), Some(JsonVal::Null)), !fresh, "{body}");
    }
    // All four unread is still the full form with nothing in it, not a failed probe and not the compatibility form.
    let none = (RankMem { avail_mib: 0, credit_mib: 0, sampled_unix_ms: 0 }, 0);
    let (status, body) = load_body(&inputs(Some(&hosts), Some([none; RANKS])));
    assert_eq!(status, 200);
    assert!(body.contains(r#""engine_load_supported":true"#) && body.contains(r#""min_mem_credit_gib":null"#), "{body}");
    assert_eq!(body.matches(r#""mem_avail_gib":0,"mem_credit_gib":null,"at":0,"fresh":false"#).count(), RANKS, "{body}");
}

/// The age of a sample is its source's own figure plus the time since the source was asked, by
/// the monotonic clock of this process. No wall clock comes into it.
#[test]
fn a_sample_ages_by_the_monotonic_clock_from_the_moment_its_source_was_asked() {
    let asked = Instant::now();
    let sample = RankSample::v1(rank(64, 1_000), 300, asked);
    assert_eq!(sample.age_ms_at(asked, 0), 300);
    assert_eq!(sample.age_ms_at(asked + Duration::from_millis(8_200), 0), 8_500);
    assert_eq!(sample.age_ms_at(asked + Duration::from_millis(8_201), 0), 8_501);
    // A part of a millisecond counts as a whole one: the age is never understated.
    assert_eq!(sample.age_ms_at(asked + Duration::from_nanos(1), 0), 301);
    assert_eq!(sample.age_ms_at(asked + Duration::from_millis(8_200) + Duration::from_nanos(1), 0), 8_501);
    let at_the_limit = RankSample { age_ms: 8_500, ..sample };
    assert_eq!(at_the_limit.age_ms_at(asked, 0), 8_500);
    assert_eq!(at_the_limit.age_ms_at(asked + Duration::from_nanos(1), 0), 8_501);
    let just_under = RankSample { age_ms: 8_499, ..sample };
    assert_eq!(just_under.age_ms_at(asked + Duration::from_millis(1), 0), 8_500);
    assert_eq!(just_under.age_ms_at(asked + Duration::from_nanos(1_000_001), 0), 8_501);
    assert_eq!(sample.age_ms_at(asked + Duration::from_secs(3_600), 0), 3_600_300);
    // Never less than the source said, and no overflow.
    if let Some(before) = asked.checked_sub(Duration::from_secs(1)) {
        assert_eq!(sample.age_ms_at(before, 0), 300);
    }
    assert_eq!(RankSample { age_ms: u64::MAX, ..sample }.age_ms_at(asked + Duration::from_secs(1), 0), u64::MAX);
    assert_eq!(RankSample { age_ms: 0, ..sample }.age_ms_at(asked, 0), 0);

    // Single-clock v2 sample ages from `sampled_mono_ns` without double-counting BUSY/TIMEOUT stalls.
    let s2 = RankSample::v2(rank(64, 1_000), 1_000_000_000);
    assert_eq!(s2.age_ms_at(asked, 1_000_000_000), 0);
    assert_eq!(s2.age_ms_at(asked, 9_500_000_000), 8_500);
    assert_eq!(s2.age_ms_at(asked, 9_500_000_001), 8_501);
}

#[test]
fn load_maintenance_and_fault() {
    let hosts = host_names();
    let inputs = |maint, serving| LoadInputs {
        rdp_allow: Some(vec![0.0, 1.0]),
        ..LoadInputs::basic(maint, serving, 4, 0, 0, 7, None, false, None)
    };
    // Maintenance is said with 200 so that the router reads the body, also over a faulted engine,
    // and also by a frontend that has the memory of its ranks: the answer carries common fields
    // including `"rdp_allow":[0.0,1.0]` when RDP is on (fixes A-H1 / C-H1 100% 503 block!).
    for serving in [true, false] {
        let with_memory = LoadInputs {
            hosts: Some(&hosts),
            rank_source: true,
            ranks: Some([(rank(64, 1_000), 500); RANKS]),
            ..inputs(true, serving)
        };
        for inp in [inputs(true, serving), with_memory] {
            let (status, body) = load_body(&inp);
            assert_eq!(status, 200);
            let parsed = parse_json(&body).unwrap();
            assert_eq!(parsed.get("maint").and_then(JsonVal::as_bool), Some(true), "{body}");
            assert_eq!(parsed.get("engine_load_supported").and_then(JsonVal::as_bool), Some(false), "{body}");
            assert!(body.contains(r#""rdp_allow":[0.0,1.0]"#), "{body}");
            assert!(body.contains(r#""chunked_vision":true"#), "{body}");
            assert!(body.contains(r#""cluster_img_cap_rows":26214"#), "{body}");
            assert!(body.contains(r#""req_img_max_count":128"#), "{body}");
            assert!(body.contains(r#""req_img_max_rows":26214"#), "{body}");
            assert!(body.contains(r#""img_max_h":128,"img_pin_p":16,"img_batch_b":32"#), "{body}");
            assert!(body.contains(r#""math_prov_sig":"0x0000000000000000""#), "{body}");
            assert!(body.contains(r#""tools_params_canonicalized":false"#), "{body}");
            assert_eq!(router_sample_verdict(&parsed, &[], 0.0), Verdict::Compat);
        }
    }
    // External DiskImageSpool mode advertises 16384 cluster chunk rows / 128 imgs / 131072 rows.
    {
        let spool_inp = LoadInputs { img_spool: true, ..inputs(true, true) };
        let (status, body) = load_body(&spool_inp);
        assert_eq!(status, 200);
        assert!(body.contains(r#""chunked_vision":true"#), "{body}");
        assert!(body.contains(r#""cluster_img_cap_rows":16384"#), "{body}");
        assert!(body.contains(r#""req_img_max_count":128,"req_img_max_rows":131072"#), "{body}");
        assert!(body.contains(r#""img_max_h":128,"img_pin_p":16,"img_batch_b":32"#), "{body}");
        assert!(body.contains(r#""math_prov_sig":"0x0000000000000000""#), "{body}");
        assert!(body.contains(r#""tools_params_canonicalized":false"#), "{body}");
    }
    // A fault is 503: the router counts a failed probe and does not read a clearance from it.
    let (status, body) = load_body(&inputs(false, false));
    assert_failed_probe(status, &body);

    // Through the gate: the maintenance file, then an engine that reports a fault.
    let path = std::env::temp_dir().join(format!("xs-contract-maint-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let cfg = Config { maint_file: Some(path.clone()), ..Config::open() };
    let driver = mock_driver(2);
    let maint = |cfg: &Config| {
        json_body(&run(cfg, &driver, &get("/health/load", "")).1).get("maint").and_then(JsonVal::as_bool)
    };
    assert_eq!(maint(&cfg), Some(false));
    std::fs::write(&path, b"").unwrap();
    assert_eq!(maint(&cfg), Some(true));
    std::fs::remove_file(&path).unwrap();
    assert_eq!(maint(&cfg), Some(false));

    let (passed, resp) = run(&Config::open(), &Faulted, &get("/health/load", ""));
    assert!(passed.is_none());
    assert!(resp.starts_with("HTTP/1.1 503 Service Unavailable\r\n"), "{resp}");
    assert!(resp.contains("\r\nRetry-After: 1\r\n"), "{resp}");
    let (status, body) = status_and_body(&resp);
    assert_failed_probe(status, body);
}

#[test]
fn load_active_slots_follow_the_mock_engine() {
    let driver = mock_driver(2);
    let active = || {
        let resp = run(&Config::open(), &driver, &get("/health/load", "")).1;
        as_u64(json_body(&resp).get("active_slots")).expect("active_slots")
    };
    assert_eq!(active(), 0);
    // An unread stream is cancelled after 256 pending batches, so look right after its first token.
    let mut seen = 0;
    for attempt in 0..8u64 {
        let params = ffi::Ds41ReqParams {
            request_id: crate::NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed),
            seed: 11 + attempt,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            max_tokens: 32768,
            reasoning_effort: 0,
            thinking_mode: 0,
        };
        let rx = driver.submit(&params, vec![0, 5, 6, 7]).expect("submit");
        let first = rx.recv_timeout(Duration::from_secs(5)).expect("first token").expect("ok");
        assert!(!first.is_empty());
        // Keep reading so that the stream stays alive while the driver refreshes its metrics.
        for _ in 0..200 {
            seen = active();
            if seen >= 1 || rx.recv_timeout(Duration::from_secs(5)).is_err() {
                break;
            }
        }
        drop(rx);
        if seen >= 1 {
            break;
        }
    }
    assert_eq!(seen, 1, "a running request must show as one active slot");
    let deadline = Instant::now() + Duration::from_secs(5);
    while active() != 0 {
        assert!(Instant::now() < deadline, "the slot was not released");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// The fixture for the router's contract tests: it is what `load_body` writes for a complete sample,
/// it has every key the router requires with the required type, and the router's rules accept it.
#[test]
fn load_sample_fixture_matches_the_code_and_the_router() {
    let sample = parse_json(include_str!("../testdata/xs_health_load_sample.json")).expect("sample JSON");
    let hosts = host_names();
    // The test vector of front/XS-ENGINE-MEM-SYMBOL.md: what the engine wrote for its four ranks.
    let sampled = [1_798_156_800_250, 1_798_156_800_500, 1_798_156_800_750, 1_798_156_801_000];
    let age_ms = [1_250, 1_000, 750, 500];
    let avail = [98_304, 90_624, 92_416, 103_424];
    let credit = [90_112, 82_432, 84_224, 95_232];
    let (status, body) = load_body(&LoadInputs::basic(
        false,
        true,
        16,
        3,
        1,
        0x00c0_ffee_1234_5678,
        Some(&hosts),
        true,
        Some(std::array::from_fn(|i| {
            (RankMem { avail_mib: avail[i], credit_mib: credit[i], sampled_unix_ms: sampled[i] }, age_ms[i])
        })),
    ));
    assert_eq!(status, 200);
    let rendered = parse_json(&body).unwrap();
    if let (JsonVal::Obj(rendered_fields), JsonVal::Obj(sample_fields)) = (&rendered, &sample) {
        for (k, v) in sample_fields {
            let got = rendered_fields.iter().find(|(rk, _)| rk == k).map(|(_, rv)| rv)
                .unwrap_or_else(|| panic!("missing fixture key {k} in {body}"));
            assert!(same_json(got, v), "fixture mismatch on {k}: {body}");
        }
    }
    assert!(body.contains(r#""math_prov_sig":"0x0000000000000000""#), "{body}");
    assert!(body.contains(r#""chunked_vision":true"#), "{body}");
    assert!(body.contains(r#""img_max_h":128,"img_pin_p":16,"img_batch_b":32"#), "{body}");

    // Required keys and their types, one by one (front/XS-CONTRACT.md 2.1).
    assert_eq!(as_u64(sample.get("schema_version")), Some(2));
    assert_eq!(sample.get("engine_load_supported").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(sample.get("maint").and_then(JsonVal::as_bool), Some(false));
    for key in ["max_slots", "active_slots", "queued_reqs"] {
        assert!(as_u64(sample.get(key)).is_some(), "{key} must be a non-negative integer");
    }
    assert!(as_u64(sample.get("max_slots")).unwrap() > 0);
    let gen = sample.get("engine_gen").and_then(JsonVal::as_str).expect("engine_gen is a hex string");
    assert!((1..=16).contains(&gen.len()) && u64::from_str_radix(gen, 16).is_ok_and(|g| g != 0));
    assert!(finite(sample.get("min_mem_credit_gib")).is_some());
    let sample_hosts = sample.get("hosts").and_then(JsonVal::as_arr).expect("hosts is an array");
    assert_eq!(sample_hosts.len(), RANKS);
    for host in sample_hosts {
        assert!(host.get("host").and_then(JsonVal::as_str).is_some_and(|h| !h.is_empty()));
        assert!(finite(host.get("at")).is_some());
        assert!(finite(host.get("mem_avail_gib")).is_some_and(|m| m >= 0.0));
        assert!(finite(host.get("mem_credit_gib")).is_some());
        assert_eq!(host.get("fresh").and_then(JsonVal::as_bool), Some(true));
    }
    assert_eq!(
        router_sample_verdict(&sample, &["rank0", "rank1", "rank2", "rank3"], 1_798_156_801.5),
        Verdict::Full
    );
    // The same sample read 11 s later is past the router's staleness limit.
    assert_eq!(router_sample_verdict(&sample, &[], 1_798_156_812.0), Verdict::Rejected("hosts[].at age"));
}

// ---------------------------------------------------------------------------------------------
// The memory of the ranks, from the engine: ds41_engine_cluster_mem_mib, here of the mock library
// ---------------------------------------------------------------------------------------------

const NEVER: Duration = Duration::from_secs(3600);
const RANK_NAMES: [&str; RANKS] = ["rank0", "rank1", "rank2", "rank3"];

fn mock_engine(slots: u32) -> ffi::LoadedEngine {
    ffi::LoadedEngine::load(crate::default_lib_path(), slots).expect("load mock lib")
}

/// What the mock engine is told to answer: these figures, each rank `age_ms` old by the engine's
/// word and named by the time that long before now.
fn mock_figures(avail_mib: [u64; RANKS], credit_mib: [i64; RANKS], age_ms: [u64; RANKS]) -> ffi::MockClusterMem {
    let now = unix_now_ms();
    ffi::MockClusterMem {
        status: ffi::DS41_OK,
        live: 0,
        sleep_ms: 0,
        reserved: 0,
        avail_mib,
        credit_mib,
        age_ms,
        sampled_unix_ms: age_ms.map(|age| now - age),
    }
}

/// The same for ranks with `avail_gib` available and credit 8 GiB below it.
fn mock_mem(avail_gib: [i64; RANKS], age_ms: [u64; RANKS]) -> ffi::MockClusterMem {
    mock_figures(avail_gib.map(|gib| (gib * 1024) as u64), avail_gib.map(|gib| (gib - 8) * 1024), age_ms)
}

/// As a rank that is sampled all the time: at every call each sample is 200 ms old and named by
/// the clock at that call.
fn mock_live(avail_gib: [i64; RANKS]) -> ffi::MockClusterMem {
    ffi::MockClusterMem { live: 1, ..mock_mem(avail_gib, [200; RANKS]) }
}

/// The configuration `install` makes for this engine, with the sampling period of the test.
fn attached(engine: &ffi::LoadedEngine, with_hosts: bool, period: Duration) -> (Config, &'static str) {
    let mut cfg = Config { load_hosts: with_hosts.then(host_names), ..Config::open() };
    let form = attach_rank_mem(&mut cfg, engine, period);
    (cfg, form)
}

/// As when the sampling period has passed: the next `rank_mem_tick` asks the engine.
fn make_due(engine: &ffi::LoadedEngine) {
    engine.prod.xs_mem.get().expect("a memory source").state().due = Instant::now();
}

/// As when `ms` have passed by the monotonic clock since the engine was asked (the wall clock stays).
fn grow_older(engine: &ffi::LoadedEngine, ms: u64) {
    let mut state = engine.prod.xs_mem.get().expect("a memory source").state();
    for sample in state.last.iter_mut().flatten() {
        sample.asked = sample.asked.checked_sub(Duration::from_millis(ms)).expect("a monotonic clock that old");
    }
}

fn load(cfg: &Config, backend: &impl EngineBackend) -> (u16, String) {
    let resp = run(cfg, backend, &get("/health/load?fresh=1", "")).1;
    let (status, body) = status_and_body(&resp);
    (status, body.to_string())
}

fn fresh_flags(body: &str) -> Vec<bool> {
    let j = parse_json(body).unwrap_or_else(|e| panic!("{e}: {body}"));
    let hosts = j.get("hosts").and_then(JsonVal::as_arr).expect("hosts");
    hosts.iter().map(|h| h.get("fresh").and_then(JsonVal::as_bool).expect("fresh")).collect()
}

/// The numbers of the four hosts as written: `[mem_avail_gib, mem_credit_gib]`, `None` for `null`.
fn host_figures(body: &str) -> Vec<[Option<f64>; 2]> {
    let j = parse_json(body).unwrap_or_else(|e| panic!("{e}: {body}"));
    let hosts = j.get("hosts").and_then(JsonVal::as_arr).expect("hosts");
    hosts.iter().map(|h| ["mem_avail_gib", "mem_credit_gib"].map(|key| h.get(key).and_then(JsonVal::as_f64))).collect()
}

fn min_credit(body: &str) -> Option<f64> {
    parse_json(body).unwrap_or_else(|e| panic!("{e}: {body}")).get("min_mem_credit_gib").and_then(JsonVal::as_f64)
}

fn assert_compat(cfg: &Config, engine: &ffi::LoadedEngine) {
    let (status, body) = load(cfg, engine);
    let j = parse_json(&body).unwrap_or_else(|e| panic!("{e}: {body}"));
    assert_eq!((status, router_sample_verdict(&j, &[], unix_now())), (200, Verdict::Compat), "{body}");
    assert!(j.get("hosts").is_none() && j.get("min_mem_credit_gib").is_none(), "{body}");
}

/// Which form the load endpoint has is settled once, at startup, by the host names and by what the
/// engine library answers the first time. Later answers never turn one form into the other.
#[test]
fn the_engine_settles_the_load_form_at_startup() {
    let good = mock_mem([96, 88, 90, 101], [300; RANKS]);

    // The mock engine as it comes: it has the symbol and says that it does not report memory.
    let engine = mock_engine(3);
    let (cfg, form) = attached(&engine, true, NEVER);
    assert!(form.contains("compatibility form") && form.contains("does not report"), "{form}");
    assert!(cfg.rank_mem.is_none() && engine.prod.xs_mem.get().is_none());
    assert_eq!(rank_mem_wait(&engine), None);
    assert!(!rank_mem_tick(&engine));
    assert_compat(&cfg, &engine);
    // It was asked once. An engine that changes its mind is not asked again, and the form stays.
    engine.mock_cluster_mem(Some(&good));
    assert!(!rank_mem_tick(&engine));
    assert_compat(&cfg, &engine);
    assert_eq!(engine.mock_cluster_mem(None).total, 1);

    // A library without the symbol.
    let mut engine = mock_engine(3);
    engine.forget_cluster_mem();
    assert_eq!(engine.cluster_mem_mib(), None);
    let (cfg, form) = attached(&engine, true, NEVER);
    assert!(form.contains("compatibility form") && form.contains("has no ds41_engine_cluster_mem_mib"), "{form}");
    assert!(cfg.rank_mem.is_none() && engine.prod.xs_mem.get().is_none());
    assert_compat(&cfg, &engine);
    assert_eq!(engine.mock_cluster_mem(None).total, 0);

    // An engine that reports memory, but no host names to report it under: it is not even asked.
    let engine = mock_engine(3);
    engine.mock_cluster_mem(Some(&good));
    let (cfg, form) = attached(&engine, false, NEVER);
    assert!(form.contains("compatibility form") && form.contains("no --load-hosts"), "{form}");
    assert!(cfg.rank_mem.is_none() && engine.prod.xs_mem.get().is_none());
    assert_compat(&cfg, &engine);
    assert_eq!(engine.mock_cluster_mem(None).total, 0);

    // Both: the full form, from the sample taken at startup.
    let engine = mock_engine(3);
    engine.mock_cluster_mem(Some(&mock_mem([96, 88, 90, 101], [300; RANKS])));
    let (cfg, form) = attached(&engine, true, NEVER);
    assert!(form.contains("full form"), "{form}");
    let (status, body) = load(&cfg, &engine);
    let j = parse_json(&body).unwrap_or_else(|e| panic!("{e}: {body}"));
    assert_eq!((status, router_sample_verdict(&j, &RANK_NAMES, unix_now())), (200, Verdict::Full), "{body}");
    assert_eq!(min_credit(&body), Some(80.0));
    assert_eq!(as_u64(j.get("max_slots")), Some(3));

    // An engine whose first answer is a failure other than "never": the full form, and a failed probe
    // until a sample comes. Not the compatibility form, which the router may admit on.
    let engine = mock_engine(3);
    engine.mock_cluster_mem(Some(&ffi::MockClusterMem { status: ffi::DS41_ERR_INTERNAL, ..good }));
    let (cfg, form) = attached(&engine, true, NEVER);
    assert!(form.contains("full form"), "{form}");
    let (status, body) = load(&cfg, &engine);
    assert_failed_probe(status, &body);
    engine.mock_cluster_mem(Some(&mock_mem([96, 88, 90, 101], [300; RANKS])));
    let (status, body) = load(&cfg, &engine);
    assert_failed_probe(status, &body);
    make_due(&engine);
    assert!(rank_mem_tick(&engine));
    let (status, body) = load(&cfg, &engine);
    assert_eq!((status, router_sample_verdict(&parse_json(&body).unwrap(), &RANK_NAMES, unix_now())), (200, Verdict::Full), "{body}");
}

/// The endpoint says what the last tick left: it does not ask the engine, it writes the figures
/// the engine gave and no others, a rank the engine could not sample is reported as unread, and a
/// call that fails is a failed probe.
#[test]
fn the_load_endpoint_reads_the_last_sample_of_the_engine() {
    let engine = mock_engine(3);
    engine.mock_cluster_mem(Some(&mock_mem([96, 88, 90, 101], [300; RANKS])));
    let (cfg, _) = attached(&engine, true, NEVER);
    let sample = |set: &ffi::MockClusterMem| {
        engine.mock_cluster_mem(Some(set));
        make_due(&engine);
        assert!(rank_mem_tick(&engine));
        load(&cfg, &engine)
    };

    let first = load(&cfg, &engine);
    assert_eq!((first.0, min_credit(&first.1)), (200, Some(80.0)), "{}", first.1);
    assert_eq!(engine.mock_cluster_mem(None).total, 1, "asked once, at startup");
    // The engine has other figures by now. Probes do not ask it: they repeat the sample, date included.
    engine.mock_cluster_mem(Some(&mock_mem([50, 51, 52, 53], [100; RANKS])));
    for _ in 0..5 {
        assert_eq!(load(&cfg, &engine), first);
    }
    assert!(!rank_mem_tick(&engine), "the period has not passed");
    assert_eq!(engine.mock_cluster_mem(None).total, 1);
    // The tick that is due asks once, and the endpoint has the new figures.
    make_due(&engine);
    assert!(rank_mem_tick(&engine) && !rank_mem_tick(&engine));
    assert_eq!(engine.mock_cluster_mem(None).total, 2);
    let (status, body) = load(&cfg, &engine);
    assert_eq!((status, min_credit(&body)), (200, Some(42.0)), "{body}");

    // The credit is the engine's own figure for each rank, not something worked out here: four
    // ranks with the same memory available and credits that follow no rule, one of them negative,
    // none a whole number of GiB.
    let (status, body) = sample(&mock_figures([65_536; RANKS], [57_344, -1_536, 12_345, 100], [300; RANKS]));
    assert_eq!(status, 200);
    assert_eq!(
        host_figures(&body),
        [[Some(64.0), Some(56.0)], [Some(64.0), Some(-1.5)], [Some(64.0), Some(12_345.0 / 1024.0)], [Some(64.0), Some(100.0 / 1024.0)]]
    );
    assert_eq!(min_credit(&body), Some(-1.5));
    // The rank with the least memory available is not the one with the least credit.
    let (_, body) = sample(&mock_figures([65_536, 32_768, 98_304, 81_920], [2_048, 20_480, 1_024, 4_096], [300; RANKS]));
    assert_eq!(
        host_figures(&body),
        [[Some(64.0), Some(2.0)], [Some(32.0), Some(20.0)], [Some(96.0), Some(1.0)], [Some(80.0), Some(4.0)]]
    );
    assert_eq!(min_credit(&body), Some(1.0));

    // One rank without a sample: unread, the other three as they are, no total.
    let mut partial = mock_mem([96, 88, 90, 101], [300; RANKS]);
    partial.sampled_unix_ms[1] = 0;
    let (status, body) = sample(&partial);
    assert_eq!(status, 200);
    assert!(body.contains(r#"{"host":"rank1","mem_avail_gib":0,"mem_credit_gib":null,"at":0,"fresh":false}"#), "{body}");
    assert_eq!(fresh_flags(&body), [true, false, true, true]);
    assert_eq!(
        host_figures(&body),
        [[Some(96.0), Some(88.0)], [Some(0.0), None], [Some(90.0), Some(82.0)], [Some(101.0), Some(93.0)]]
    );
    assert!(body.contains(r#""min_mem_credit_gib":null"#), "{body}");
    assert_ne!(router_sample_verdict(&parse_json(&body).unwrap(), &RANK_NAMES, unix_now()), Verdict::Full);

    // One rank whose sample is nine seconds old: its figures, not fresh, no total.
    let (status, body) = sample(&mock_mem([96, 88, 90, 101], [300, 300, 300, 9_000]));
    assert_eq!((status, fresh_flags(&body)), (200, vec![true, true, true, false]), "{body}");
    assert_eq!(host_figures(&body)[3], [Some(101.0), Some(93.0)]);
    assert!(body.contains(r#""min_mem_credit_gib":null"#), "{body}");

    // The call fails as a whole, or the engine now says "never": a failed probe either way.
    for status in [ffi::DS41_ERR_INTERNAL, ffi::DS41_ERR_NOT_FOUND, ffi::DS41_ERR_INVALID_ARG, 7] {
        let (code, body) = sample(&ffi::MockClusterMem { status, ..mock_mem([96, 88, 90, 101], [300; RANKS]) });
        assert_failed_probe(code, &body);
    }
    // And the next good sample is served again.
    let (status, body) = sample(&mock_mem([96, 88, 90, 101], [300; RANKS]));
    assert_eq!((status, min_credit(&body), fresh_flags(&body)), (200, Some(80.0), vec![true; RANKS]), "{body}");

    // Whether a rank is fresh is the engine's word for its age and nothing else. The names of the
    // samples (`at`) are written as they came, an hour ahead of the clock or an hour behind it,
    // and do not make a sample stale or fresh.
    let hour = 3_600_000;
    let now = unix_now_ms();
    let odd_names = [now + hour, now - hour, 1, u64::MAX];
    let (status, body) = sample(&ffi::MockClusterMem { sampled_unix_ms: odd_names, ..mock_mem([96, 88, 90, 101], [300; RANKS]) });
    assert_eq!((status, fresh_flags(&body), min_credit(&body)), (200, vec![true; RANKS], Some(80.0)), "{body}");
    for name in odd_names {
        assert!(body.contains(&format!(r#""at":{}.{:03},"fresh":true"#, name / 1000, name % 1000)), "{body}");
    }
    let (status, body) = sample(&mock_mem([96, 88, 90, 101], [300, 8_501, 300, 300]));
    assert_eq!((status, fresh_flags(&body)), (200, vec![true, false, true, true]), "{body}");
    assert!(body.contains(r#""min_mem_credit_gib":null"#), "{body}");

    // The mock's other way of answering, used by the tests of the real binary: ranks that are
    // sampled all the time.
    let live = ffi::MockClusterMem { age_ms: [200, 200, u64::MAX, 200], ..mock_live([96, 88, 90, 101]) };
    let (status, body) = sample(&live);
    assert_eq!((status, fresh_flags(&body)), (200, vec![true, true, false, true]), "{body}");
    let at = parse_json(&body).unwrap().get("hosts").and_then(JsonVal::as_arr).unwrap()[0].get("at").and_then(JsonVal::as_f64);
    assert!(at.is_some_and(|at| (0.1..=3.0).contains(&(unix_now() - at))), "{body}");
}

/// A sample goes stale by the monotonic clock without anybody asking the engine, and the time the
/// engine takes to answer counts as age. Here the wall clock stands still while seconds pass by
/// the monotonic one.
#[test]
fn a_sample_of_the_engine_ages_by_the_monotonic_clock() {
    let engine = mock_engine(3);
    engine.mock_cluster_mem(Some(&mock_mem([96, 88, 90, 101], [300; RANKS])));
    let (cfg, _) = attached(&engine, true, NEVER);
    let ask = |set: &ffi::MockClusterMem| {
        engine.mock_cluster_mem(Some(set));
        make_due(&engine);
        assert!(rank_mem_tick(&engine));
        load(&cfg, &engine)
    };
    let stale = |answer: (u16, String)| {
        assert_eq!((answer.0, fresh_flags(&answer.1)), (200, vec![false; RANKS]), "{}", answer.1);
        assert!(answer.1.contains(r#""min_mem_credit_gib":null"#), "{}", answer.1);
        // Stale ranks keep their figures.
        assert_eq!(host_figures(&answer.1)[0], [Some(96.0), Some(88.0)]);
    };
    let (status, body) = load(&cfg, &engine);
    assert_eq!((status, fresh_flags(&body), min_credit(&body)), (200, vec![true; RANKS], Some(80.0)), "{body}");

    // Six seconds later it is still fresh (<= 8.5s), three seconds after that it is not: nobody asked the engine.
    grow_older(&engine, 6_000);
    assert_eq!(fresh_flags(&load(&cfg, &engine).1), [true; RANKS]);
    grow_older(&engine, 3_000);
    stale(load(&cfg, &engine));
    assert_eq!(engine.mock_cluster_mem(None).total, 1);

    // Asked again, the engine says its samples are 8.8 s old by now (past 8.5s): reported stale.
    stale(ask(&mock_mem([96, 88, 90, 101], [8_800; RANKS])));
    // Samples the engine calls 8.3 s old, in a call that takes 0.3 s: 8.6 s when the call is back.
    stale(ask(&ffi::MockClusterMem { sleep_ms: 300, ..mock_mem([96, 88, 90, 101], [8_300; RANKS]) }));
    // Samples it calls 3 s old, in the same slow call: fresh, and stale 5.3 s later (8.6s > 8.5s).
    let slow = ffi::MockClusterMem { sleep_ms: 300, ..mock_mem([96, 88, 90, 101], [3_000; RANKS]) };
    let (status, body) = ask(&slow);
    assert_eq!((status, fresh_flags(&body), min_credit(&body)), (200, vec![true; RANKS], Some(80.0)), "{body}");
    grow_older(&engine, 5_300);
    stale(load(&cfg, &engine));

    // The call at startup is counted the same way: 8.3 s old by the engine's word, 0.3 s to answer.
    let engine = mock_engine(3);
    engine.mock_cluster_mem(Some(&ffi::MockClusterMem { sleep_ms: 300, ..mock_mem([96, 88, 90, 101], [8_300; RANKS]) }));
    let (cfg, form) = attached(&engine, true, NEVER);
    assert!(form.contains("full form"), "{form}");
    let (status, body) = load(&cfg, &engine);
    assert_eq!((status, fresh_flags(&body)), (200, vec![false; RANKS]), "{body}");
    assert!(body.contains(r#""min_mem_credit_gib":null"#), "{body}");
}

static IDLE_TICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// An idle tick as the real engine has one (the mock library does not): asks to be called again in 5 ms.
unsafe extern "C" fn idle_tick_every_5_ms(_engine: *mut std::ffi::c_void, next_ms: *mut u32) -> i32 {
    IDLE_TICKS.fetch_add(1, Ordering::Relaxed);
    unsafe { *next_ms = 5 };
    ffi::DS41_OK
}

fn request(seed: u64, max_tokens: i32) -> ffi::Ds41ReqParams {
    ffi::Ds41ReqParams {
        request_id: crate::NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed),
        seed,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        max_tokens,
        reasoning_effort: 0,
        thinking_mode: 0,
    }
}

/// Runs one request until its stream ends and returns the number of batches read. A reader that
/// falls too far behind loses its stream (upstream's limit on waiting batches): that ends it too.
/// An engine error or a stream that stops without ending is a failure.
fn run_to_end(driver: &EngineDriver, seed: u64, max_tokens: i32) -> usize {
    use std::sync::mpsc::RecvTimeoutError;
    let rx = driver.submit(&request(seed, max_tokens), vec![0, 5, 6, 7]).expect("submit");
    let mut batches = 0;
    loop {
        match rx.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok(batch)) => {
                batches += 1;
                if batch.iter().any(|t| t.is_finished != 0) {
                    return batches;
                }
            }
            Ok(Err(rc)) => panic!("the engine failed request {seed}: {rc}"),
            Err(RecvTimeoutError::Disconnected) => return batches,
            Err(RecvTimeoutError::Timeout) => panic!("the stream of request {seed} stopped after {batches} batches"),
        }
    }
}

fn wait_until(what: &str, mut ok: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !ok() {
        assert!(Instant::now() < deadline, "{what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// The thread that drives the engine takes the samples, and no other thread does after startup:
/// while it is idle (the mock library has no idle tick, so it wakes for them by itself) and
/// between the steps of running requests, with and without a load probe asking for metrics.
#[test]
fn the_thread_that_drives_the_engine_takes_the_samples() {
    let engine = Arc::new(mock_engine(2));
    engine.mock_cluster_mem(Some(&mock_live([96, 88, 90, 101])));
    let (cfg, form) = attached(&engine, true, Duration::from_millis(1));
    assert!(form.contains("full form"), "{form}");
    assert_eq!(engine.mock_cluster_mem(None).total, 1, "the call at startup, on this thread");
    let driver = EngineDriver::new(Arc::clone(&engine));
    let calls = || engine.mock_cluster_mem(None);

    // One request first, so that the mock engine knows which thread steps it.
    assert!(run_to_end(&driver, 20, 4) >= 1);

    // Busy, and nobody has probed yet: samples are taken while requests are active. (That alone
    // does not tell where in the driver's loop they are taken.)
    let before = calls().with_requests;
    let mut seed = 100;
    wait_until("no memory sample while requests ran, without a probe", || {
        seed += 1;
        run_to_end(&driver, seed, 512);
        std::thread::sleep(Duration::from_millis(2));
        calls().with_requests > before
    });

    // Idle.
    let start = calls().total;
    wait_until("an idle driver takes no memory samples", || calls().total >= start + 5);
    let (status, body) = load(&cfg, &driver);
    let j = parse_json(&body).unwrap_or_else(|e| panic!("{e}: {body}"));
    assert_eq!((status, router_sample_verdict(&j, &RANK_NAMES, unix_now())), (200, Verdict::Full), "{body}");

    // Busy, with probes. A request that runs for thousands of steps is read batch by batch; every
    // few batches a probe asks the driver for new metrics. The count is read while the request
    // runs: 300 more unfinished batches follow it, and a stream holds at most 256 that wait.
    let mut gained = 0;
    for attempt in 0..16u64 {
        let rx = driver.submit(&request(21 + attempt, 32768), vec![0, 5, 6, 7]).expect("submit");
        let unfinished = || {
            matches!(rx.recv_timeout(Duration::from_secs(5)), Ok(Ok(batch)) if !batch.iter().any(|t| t.is_finished != 0))
        };
        if !unfinished() {
            continue;
        }
        let before = calls().total;
        let mut batches = 0;
        while batches < 4000 && unfinished() {
            batches += 1;
            if batches % 64 == 0 {
                let _ = load(&cfg, &driver);
            }
        }
        let after = calls().total;
        let mut more = 0;
        while more < 300 && unfinished() {
            more += 1;
        }
        drop(rx);
        if more == 300 && after > before {
            gained = after - before;
            break;
        }
    }
    assert!(gained >= 1, "a busy driver took no memory sample between its steps");

    // Every call since the first step came from the thread that steps the engine.
    let seen = calls();
    assert_eq!(seen.off_step_thread, 0, "{seen:?}");
    // Once `shutdown` has returned nobody asks any more, and the engine is this test's alone
    // again: the main thread can destroy it, as upstream's shutdown order needs.
    driver.shutdown();
    let stopped = calls().total;
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(calls().total, stopped);
    drop(driver);
    assert_eq!(Arc::strong_count(&engine), 1);
}

/// With an engine that has an idle tick, as the real one has by default, both go on while the
/// driver is idle: the tick at the pace it asks for, and the memory samples. A sample that takes
/// longer than the sampling period does not crowd the idle tick out, and the next sample is not
/// asked for before a whole period has passed since the last one came back.
#[test]
fn memory_samples_and_the_idle_tick_of_the_engine_both_keep_their_turn() {
    const PERIOD: Duration = Duration::from_millis(10);
    let mut engine = mock_engine(2);
    engine.fake_idle_tick(idle_tick_every_5_ms);
    let engine = Arc::new(engine);
    let quick = mock_live([96, 88, 90, 101]);
    engine.mock_cluster_mem(Some(&quick));
    let (cfg, form) = attached(&engine, true, PERIOD);
    assert!(form.contains("full form"), "{form}");
    let driver = EngineDriver::new(Arc::clone(&engine));
    let ticks = || IDLE_TICKS.load(Ordering::Relaxed);
    let samples = || engine.mock_cluster_mem(None).total;

    let (ticks_0, samples_0) = (ticks(), samples());
    wait_until("idle ticks or memory samples stopped", || ticks() >= ticks_0 + 10 && samples() >= samples_0 + 5);
    assert_eq!(fresh_flags(&load(&cfg, &driver).1), [true; RANKS]);

    // Every sample now takes 30 ms, three times the period.
    engine.mock_cluster_mem(Some(&ffi::MockClusterMem { sleep_ms: 30, ..quick }));
    let (ticks_1, samples_1) = (ticks(), samples());
    wait_until("slow memory samples stopped", || samples() >= samples_1 + 6);
    // Between two samples the period passes again, and with it at least one idle tick.
    let (ticks_2, samples_2) = (ticks(), samples());
    assert!(ticks_2 - ticks_1 >= (samples_2 - samples_1) / 2, "{} idle ticks during {} slow samples", ticks_2 - ticks_1, samples_2 - samples_1);
    assert_eq!(fresh_flags(&load(&cfg, &driver).1), [true; RANKS]);
    driver.shutdown();
    // As the engine saw it: from the return of one call to the entry of the next, never less than
    // the period. The slow calls included, so the period is counted from the end of a call.
    let seen = engine.mock_cluster_mem(None);
    assert!(seen.min_gap_us >= PERIOD.as_micros() as u64, "{seen:?}");
    assert_eq!(seen.off_step_thread, 0, "{seen:?}");
}

static SLOW_IDLE_TICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// An idle tick that asks to be called again in a minute.
unsafe extern "C" fn idle_tick_every_minute(_engine: *mut std::ffi::c_void, next_ms: *mut u32) -> i32 {
    SLOW_IDLE_TICKS.fetch_add(1, Ordering::Relaxed);
    unsafe { *next_ms = 60_000 };
    ffi::DS41_OK
}

/// An idle driver waits for whichever is due first, the memory sample or the engine's idle tick,
/// and does only the one that is due: an idle tick that is a minute away does not hold the samples
/// back, and the samples do not bring the idle tick forward.
#[test]
fn memory_samples_do_not_wait_for_an_idle_tick_that_is_far_off() {
    let mut engine = mock_engine(2);
    engine.fake_idle_tick(idle_tick_every_minute);
    let engine = Arc::new(engine);
    engine.mock_cluster_mem(Some(&mock_live([96, 88, 90, 101])));
    let (cfg, form) = attached(&engine, true, Duration::from_millis(10));
    assert!(form.contains("full form"), "{form}");
    let driver = EngineDriver::new(Arc::clone(&engine));
    let samples = || engine.mock_cluster_mem(None).total;

    let start = samples();
    wait_until("memory samples wait for the idle tick", || samples() >= start + 20);
    assert_eq!(fresh_flags(&load(&cfg, &driver).1), [true; RANKS]);
    // The one idle tick is the driver's first, before it began to wait.
    assert_eq!(SLOW_IDLE_TICKS.load(Ordering::Relaxed), 1);
    driver.shutdown();
}

static TENTH_IDLE_TICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// An idle tick that asks to be called again in 100 ms.
unsafe extern "C" fn idle_tick_every_100_ms(_engine: *mut std::ffi::c_void, next_ms: *mut u32) -> i32 {
    TENTH_IDLE_TICKS.fetch_add(1, Ordering::Relaxed);
    unsafe { *next_ms = 100 };
    ffi::DS41_OK
}

/// With an idle tick every 100 ms and a sample every 10 ms, the idle tick still comes when it is
/// due, with samples in between, and not before: the samples do not put its deadline off.
#[test]
fn an_idle_tick_that_is_due_is_done_between_memory_samples() {
    let mut engine = mock_engine(2);
    engine.fake_idle_tick(idle_tick_every_100_ms);
    let engine = Arc::new(engine);
    engine.mock_cluster_mem(Some(&mock_live([96, 88, 90, 101])));
    let (_, form) = attached(&engine, true, Duration::from_millis(10));
    assert!(form.contains("full form"), "{form}");
    let begun = Instant::now();
    let driver = EngineDriver::new(Arc::clone(&engine));
    let ticks = || TENTH_IDLE_TICKS.load(Ordering::Relaxed);
    let samples = || engine.mock_cluster_mem(None).total;

    // The driver's first idle tick, and then three more as each falls due.
    let samples_0 = samples();
    wait_until("the idle tick did not come back between memory samples", || ticks() >= 4);
    let (seen, elapsed, taken) = (ticks(), begun.elapsed(), samples() - samples_0);
    // Never sooner than every 100 ms after the first ...
    assert!((seen - 1) * 100 <= elapsed.as_millis() as u64, "{seen} idle ticks in {elapsed:?}");
    // ... and the samples went on meanwhile: three idle periods are thirty sampling periods.
    assert!(taken >= 6, "{taken} memory samples during {seen} idle ticks");
    driver.shutdown();
}

// ---------------------------------------------------------------------------------------------
// Authentication
// ---------------------------------------------------------------------------------------------

#[test]
fn without_a_key_nothing_is_asked() {
    let driver = mock_driver(2);
    let req = post("/v1/chat/completions", "", CHAT_BODY);
    let (passed, resp) = run(&Config::open(), &driver, &req);
    assert_eq!(passed.as_deref(), Some(req.as_str()));
    assert!(resp.is_empty());
}

#[test]
fn key_is_required_everywhere_but_the_two_probes() {
    let driver = mock_driver(2);
    let cfg = keyed();
    let bearer = format!("Authorization: Bearer {KEY}\r\n");
    let x_api_key = format!("x-api-key: {KEY}\r\n");
    let chat = |headers: &str| run(&cfg, &driver, &post("/v1/chat/completions", headers, CHAT_BODY));

    // Accepted: either header, any case of the scheme and of the header name.
    for headers in [bearer.clone(), x_api_key.clone(), format!("AUTHORIZATION: bearer {KEY}\r\n"), format!("X-Api-Key:{KEY}\r\n")] {
        let (passed, resp) = chat(&headers);
        assert!(passed.is_some() && resp.is_empty(), "{headers:?} -> {resp}");
    }
    // The request reaches upstream's handler and the mock engine answers it.
    let (passed, _) = chat(&bearer);
    let answer = crate::handle_http_with_backend(&driver, crate::default_fallback_tokenizer(), false, &passed.unwrap(), &|| false);
    assert!(answer.starts_with("HTTP/1.1 200 OK") && answer.contains("\"completion_tokens\":4"), "{answer}");

    // Refused: nothing, a wrong key, a prefix or an extension of the key, another scheme, the header twice,
    // and a key that is only in the body.
    let short = &KEY[..KEY.len() - 1];
    let refused = [
        String::new(),
        "Authorization: Bearer wrong\r\n".to_string(),
        format!("Authorization: Bearer {short}\r\n"),
        format!("Authorization: Bearer {KEY}x\r\n"),
        "Authorization: Bearer \r\n".to_string(),
        format!("Authorization: Basic {KEY}\r\n"),
        format!("Authorization: {KEY}\r\n"),
        format!("{bearer}Authorization: Bearer wrong\r\n"),
        format!("Authorization: Bearer wrong\r\n{bearer}"),
        format!("{x_api_key}{x_api_key}"),
        format!("x-api-key: {}\r\n", "k".repeat(4096)),
    ];
    for headers in &refused {
        let (passed, resp) = chat(headers);
        assert!(passed.is_none(), "{headers:?} was let through");
        assert!(resp.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{headers:?} -> {resp}");
        assert!(resp.contains("\r\nWWW-Authenticate: Bearer\r\n"), "{resp}");
        assert!(!resp.contains(KEY) && !resp.contains("wrong"), "the reply repeats a credential: {resp}");
        assert_eq!(json_body(&resp).get("error").and_then(|e| e.get("type")).and_then(JsonVal::as_str), Some("authentication_error"));
    }
    let body_only = format!("{{\"note\":\"\r\nAuthorization: Bearer {KEY}\r\nx-api-key: {KEY}\r\n\"}}");
    // `None` is the whole refusal: `serve_owned_http_request` returns without routing the request.
    // That the engine is not reached is checked on the real binary (tests/xs_startup.rs).
    assert!(run(&cfg, &driver, &post("/v1/chat/completions", "", &body_only)).0.is_none());

    // The Anthropic paths answer in the Anthropic error shape.
    for path in ["/v1/messages", "/anthropic/v1/messages", "/anthropic/v1/messages/count_tokens"] {
        let (passed, resp) = run(&cfg, &driver, &post(path, "", "{}"));
        assert!(passed.is_none() && resp.starts_with("HTTP/1.1 401 "), "{path}: {resp}");
        let j = json_body(&resp);
        assert_eq!(j.get("type").and_then(JsonVal::as_str), Some("error"));
        assert_eq!(j.get("error").and_then(|e| e.get("type")).and_then(JsonVal::as_str), Some("authentication_error"));
    }

    // Open without a key: GET /health, GET /health/load, and GET /health/vision (C07).
    assert!(run(&cfg, &driver, &get("/health", "")).0.is_some());
    assert!(run(&cfg, &driver, &get("/health/vision", "")).0.is_some());
    assert!(run(&cfg, &driver, &get("/health/load", "")).1.starts_with("HTTP/1.1 200 OK"));
    assert!(run(&cfg, &driver, &get("/health/load?fresh=1", "")).1.starts_with("HTTP/1.1 200 OK"));
    for (method, path) in [
        ("GET", "/v1/models"),
        ("GET", "/metrics"),
        ("GET", "/health_generate"),
        ("GET", "/health/loadx"),
        ("GET", "/v1/responses/resp_1"),
        ("POST", "/health"),
        ("POST", "/health/load"),
        ("POST", "/tokenize"),
        ("DELETE", "/v1/responses/resp_1"),
    ] {
        let req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        let (passed, resp) = run(&cfg, &driver, &req);
        assert!(passed.is_none() && resp.starts_with("HTTP/1.1 401 "), "{method} {path}: {resp}");
    }
    // With the key the router's model probe is answered by upstream as before.
    let (passed, _) = run(&cfg, &driver, &get("/v1/models", &bearer));
    let models = crate::handle_http_with_backend(&driver, crate::default_fallback_tokenizer(), false, &passed.unwrap(), &|| false);
    assert!(models.starts_with("HTTP/1.1 200 OK") && models.contains("\"data\":["), "{models}");
}

/// The key itself is only ever in memory here: no test writes a key file.
#[test]
fn key_file_and_bind_rules() {
    let cli = |key: Option<&str>| Cli { api_key_file: key.map(String::from), ..Cli::default() };

    // Surrounding whitespace is not part of the key; only its digest is kept.
    let digest = key_digest("the-path", format!("  {KEY}\r\n").as_bytes()).unwrap();
    assert_eq!(digest, sha256::digest(&[KEY.as_bytes()]));
    assert!(key_matches(KEY.as_bytes(), &digest));
    assert!(!key_matches(b"", &digest));

    // No key: loopback only.
    assert!(startup(&cli(None), "127.0.0.1:8199", true).is_ok_and(|c| c.key_digest.is_none()));
    let err = startup(&cli(None), "192.0.2.1:8199", false).err().expect("refused");
    assert!(err.contains("--api-key-file") && err.contains("192.0.2.1:8199"), "{err}");

    // Unusable keys are refused, and the message never repeats what the file holds.
    let secret = "s3cr3t-part";
    for bad in [
        String::new(),
        " \n\t\r\n".to_string(),
        format!("{secret} tail"),
        format!("{secret}\n{secret}"),
        format!("{secret}\u{7}"),
        format!("{secret}\u{e9}"),
        "k".repeat(MAX_KEY_BYTES + 1),
    ] {
        let err = key_digest("the-path", bad.as_bytes()).unwrap_err();
        assert!(err.contains("--api-key-file the-path"), "{err}");
        assert!(!err.contains(secret) && !err.contains("kkkk"), "{err}");
    }
    assert!(key_digest("the-path", "k".repeat(MAX_KEY_BYTES).as_bytes()).is_ok(), "the longest allowed key");
    for loopback in [true, false] {
        let err = startup(&cli(Some("/nonexistent/key")), "127.0.0.1:8199", loopback).err().expect("refused");
        assert!(err.contains("--api-key-file /nonexistent/key"), "{err}");
    }
}

// ---------------------------------------------------------------------------------------------
// /anthropic aliases
// ---------------------------------------------------------------------------------------------

#[test]
fn anthropic_aliases_reach_the_upstream_handlers() {
    let driver = mock_driver(2);
    let tok = crate::default_fallback_tokenizer();
    let cfg = keyed();
    let key = format!("x-api-key: {KEY}\r\n");
    let serve = |req: &str| {
        let (passed, resp) = run(&cfg, &driver, req);
        assert!(resp.is_empty(), "{resp}");
        let passed = passed.expect("passed on");
        let answer = crate::handle_http_with_backend(&driver, tok, false, &passed, &|| false);
        (passed, answer)
    };

    // The text of the alias inside the body is not a path.
    let messages = r#"{"model":"DeepSeek-V4.1-Flash-1214","max_tokens":3,"temperature":0,"messages":[{"role":"user","content":"POST /anthropic/v1/messages"}]}"#;
    let (passed, answer) = serve(&post("/anthropic/v1/messages", &key, messages));
    assert!(passed.starts_with("POST /v1/messages HTTP/1.1\r\n"), "{passed}");
    assert!(passed.ends_with(messages));
    assert!(answer.starts_with("HTTP/1.1 200 OK") && answer.contains("\"output_tokens\":3"), "{answer}");

    let count = r#"{"messages":[{"role":"user","content":"Go"}]}"#;
    let (passed, answer) = serve(&post("/anthropic/v1/messages/count_tokens", &key, count));
    assert!(passed.starts_with("POST /v1/messages/count_tokens HTTP/1.1\r\n"), "{passed}");
    assert!(answer.starts_with("HTTP/1.1 200 OK") && answer.contains("\"input_tokens\":"), "{answer}");
    // The alias and the path upstream always had give the same answer.
    let (_, direct) = serve(&post("/v1/messages/count_tokens", &key, count));
    assert_eq!(answer, direct);

    // A query string stays; without the alias the frontend answered 404.
    let (passed, _) = serve(&post("/anthropic/v1/messages/count_tokens?beta=true", &key, count));
    assert!(passed.starts_with("POST /v1/messages/count_tokens?beta=true HTTP/1.1\r\n"), "{passed}");
    let upstream = crate::handle_http_with_backend(&driver, tok, false, &post("/anthropic/v1/messages", "", messages), &|| false);
    assert!(upstream.starts_with("HTTP/1.1 404 "), "{upstream}");

    // Only the two paths are aliases.
    for path in ["/anthropic/v1/models", "/anthropic/v1/messages/batches", "/anthropic/v1/messagesx", "/anthropic"] {
        let req = post(path, &key, "{}");
        let (passed, answer) = serve(&req);
        assert_eq!(passed, req);
        assert!(answer.starts_with("HTTP/1.1 404 "), "{path}: {answer}");
    }
}

// ---------------------------------------------------------------------------------------------
// Warm nest and the router's other headers
// ---------------------------------------------------------------------------------------------

#[test]
fn warm_nest_probe_is_refused_in_the_form_the_router_replays() {
    let driver = mock_driver(2);
    let cfg = keyed();
    let key = format!("Authorization: Bearer {KEY}\r\n");
    for (path, anthropic) in [("/v1/chat/completions", false), ("/v1/messages", true), ("/anthropic/v1/messages", true)] {
        for value in ["1", "true", "TRUE", "yes", "YES"] {
            let headers = format!("{key}x-ds-router-seq: run-1:42\r\nX-Warm-Nest-Require-Ram: {value}\r\n");
            let (passed, resp) = run(&cfg, &driver, &post(path, &headers, CHAT_BODY));
            assert!(passed.is_none(), "{path} {value}");
            assert_eq!(router_replayable_reject(&resp).as_deref(), Some("unsupported"), "{resp}");
            assert!(resp.contains("\r\nRetry-After: 1\r\n") && resp.contains("\r\nCache-Control: no-store\r\n"), "{resp}");
            assert_eq!(json_body(&resp).get("type").and_then(JsonVal::as_str) == Some("error"), anthropic, "{resp}");
        }
    }
    // Without a key the refusal is not given: an unauthenticated caller learns nothing about the engine.
    let (_, resp) = run(&cfg, &driver, &post("/v1/chat/completions", "x-warm-nest-require-ram: 1\r\n", CHAT_BODY));
    assert!(resp.starts_with("HTTP/1.1 401 "), "{resp}");
    assert_eq!(router_replayable_reject(&resp), None);

    // Not a probe: the header absent, or with a value that does not ask for one. The router's sequence
    // header and the client's session header are read by nobody here and do not stop the request.
    for extra in ["", "x-warm-nest-require-ram: 0\r\n", "x-warm-nest-require-ram: \r\n", "x-warm-nest-require-ram: True\r\n"] {
        let headers = format!("{key}x-ds-router-seq: run-1:43\r\nx-session-id: s-1\r\n{extra}");
        let req = post("/v1/chat/completions", &headers, CHAT_BODY);
        let (passed, resp) = run(&cfg, &driver, &req);
        assert!(resp.is_empty(), "{extra:?}: {resp}");
        let answer = crate::handle_http_with_backend(&driver, crate::default_fallback_tokenizer(), false, &passed.unwrap(), &|| false);
        assert!(answer.starts_with("HTTP/1.1 200 OK"), "{extra:?}: {answer}");
        // Every 200 leaves with X-Ds-Images-Omitted: 0; x-ds-router-seq is absent.
        let head = sent(&[&answer]).split_once("\r\n\r\n").unwrap().0.to_ascii_lowercase();
        assert!(head.contains("x-ds-images-omitted: 0") && !head.contains("x-ds-router-seq"), "{head}");
    }
    // The header in the body is not a header.
    let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"\r\nx-warm-nest-require-ram: 1\r\n\"}]}";
    assert!(run(&cfg, &driver, &post("/v1/chat/completions", &key, body)).0.is_some());
    // The health probe stays a health probe, with or without a key, whatever else it carries; and
    // the load probe is answered before the header is looked at.
    for headers in ["x-warm-nest-require-ram: 1\r\n".to_string(), format!("{key}x-warm-nest-require-ram: 1\r\n")] {
        let req = get("/health", &headers);
        let (passed, resp) = run(&cfg, &driver, &req);
        assert!(resp.is_empty() && passed.as_deref() == Some(req.as_str()), "{headers:?}: {resp}");
        let answer = crate::handle_http_with_backend(&driver, crate::default_fallback_tokenizer(), false, &req, &|| false);
        assert!(answer.starts_with("HTTP/1.1 200 OK"), "{answer}");
        assert!(run(&cfg, &driver, &get("/health/load", &headers)).1.starts_with("HTTP/1.1 200 OK"));
    }
    // Any other request with the key and the header is refused, a GET as well.
    let (passed, resp) = run(&cfg, &driver, &get("/v1/models", &format!("{key}x-warm-nest-require-ram: 1\r\n")));
    assert!(passed.is_none() && router_replayable_reject(&resp).is_some(), "{resp}");
}

/// What `router_replayable_reject` must refuse, so that the test above cannot pass by accident.
#[test]
fn router_reject_rules_as_restated_here() {
    let resp = |status: &str, headers: &str| format!("HTTP/1.1 {status}\r\n{headers}\r\n{{}}");
    let ok = "Content-Type: application/json\r\nX-DS-Warm-Nest-Reject: unsupported\r\n";
    assert_eq!(router_replayable_reject(&resp("503 Service Unavailable", ok)).as_deref(), Some("unsupported"));
    assert_eq!(router_replayable_reject(&resp("500 Internal Server Error", ok)), None);
    assert_eq!(router_replayable_reject(&resp("503 Service Unavailable", "Content-Type: application/json\r\n")), None);
    // The router does not ask for a content type, and strips one pair of quotes from a parameter.
    for fine in [
        "X-DS-Warm-Nest-Reject: unsupported\r\n",
        "Content-Type: application/json; charset=\"utf-8\"\r\nX-DS-Warm-Nest-Reject: unsupported\r\n",
    ] {
        assert_eq!(router_replayable_reject(&resp("503 Service Unavailable", fine)).as_deref(), Some("unsupported"), "{fine}");
    }
    for bad in [
        "X-DS-Warm-Nest-Reject: mystery\r\n",
        "X-DS-Warm-Nest-Reject: other\r\n",
        "X-DS-Warm-Nest-Reject: unsupported\r\nX-DS-Warm-Nest-Reject: unsupported\r\n",
        "Content-Type: text/event-stream\r\nX-DS-Warm-Nest-Reject: unsupported\r\n",
        "Content-Type: application/json; charset=\"utf-8\r\nX-DS-Warm-Nest-Reject: unsupported\r\n",
        "Content-Type: application/json\r\nContent-Type: application/json\r\nX-DS-Warm-Nest-Reject: unsupported\r\n",
    ] {
        assert_eq!(router_replayable_reject(&resp("503 Service Unavailable", bad)), None, "{bad}");
    }
}

// ---------------------------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------------------------

#[test]
fn command_line_flags_are_taken_out_and_checked() {
    let args = |list: &[&str]| -> Vec<String> { list.iter().map(|s| s.to_string()).collect() };
    let (cli, rest) = split_args(&args(&[
        "ds41-serve", "--bind", "127.0.0.1:1", "--api-key-file", "/k", "--allow-scaffold",
        "--load-hosts=a,b,c,d", "--maint-file", "/m", "--no-vision",
    ]))
    .unwrap();
    assert_eq!(cli, Cli { api_key_file: Some("/k".into()), load_hosts: Some("a,b,c,d".into()), maint_file: Some("/m".into()) });
    assert_eq!(rest, args(&["ds41-serve", "--bind", "127.0.0.1:1", "--allow-scaffold", "--no-vision"]));
    // What is left is upstream's command line, unchanged in order; an unknown flag is still its error.
    assert!(crate::parse_cli_with_slots(&rest, None).is_ok());
    let (_, rest) = split_args(&args(&["ds41-serve", "--no-such-flag"])).unwrap();
    assert!(crate::parse_cli_with_slots(&rest, None).is_err());

    for bad in [
        &["ds41-serve", "--api-key-file"][..],
        &["ds41-serve", "--api-key-file", "--bind"],
        &["ds41-serve", "--api-key-file="],
        &["ds41-serve", "--api-key-file", "/a", "--api-key-file=/b"],
        &["ds41-serve", "--maint-file"],
        &["ds41-serve", "--load-hosts"],
    ] {
        assert!(split_args(&args(bad)).is_err(), "{bad:?}");
    }

    assert_eq!(parse_load_hosts("a, b-1 ,c.d,e_f").unwrap(), ["a", "b-1", "c.d", "e_f"].map(String::from));
    for bad in ["", "a,b,c", "a,b,c,d,e", "a,b,,d", "a,a,b,c", "a,b,c,d e", "a,b,c,\"d\"", &format!("a,b,c,{}", "h".repeat(65))] {
        assert!(parse_load_hosts(bad).is_err(), "{bad:?}");
    }
    let cli = Cli { load_hosts: Some("a,b,c".into()), ..Cli::default() };
    assert!(startup(&cli, "127.0.0.1:1", true).is_err());
}

#[test]
fn v2_tracker_handles_busy_timeout_dead_faulted_and_engine_gen_change() {
    let mut t = V2Tracker::default();
    let base_v2 = |gen: u64, sgen: u64, st: [u32; 4], mono: [u64; 4], unix: [u64; 4]| ffi::Ds41ClusterMemV2 {
        engine_gen: gen,
        sample_gen: sgen,
        avail_mib: [90_000; 4],
        credit_mib: [40_000; 4],
        sampled_mono_ns: mono,
        sampled_unix_ms: unix,
        rank_status: st,
    };
    let s1 = t.apply(&base_v2(
        0x1111,
        1,
        [ffi::DS41_RANK_MEM_OK; 4],
        [1_000_000_000; 4],
        [1_798_156_800_000; 4],
    ));
    assert!(!t.any_rank_dead);
    assert!(s1.iter().all(|r| r.mem.readable() && r.sampled_mono_ns == 1_000_000_000));

    // BUSY (2) & TIMEOUT (3) retain previous sample and MUST NOT refresh timestamps!
    let s2 = t.apply(&base_v2(
        0x1111,
        2,
        [
            ffi::DS41_RANK_MEM_BUSY,
            ffi::DS41_RANK_MEM_TIMEOUT,
            ffi::DS41_RANK_MEM_OK,
            ffi::DS41_RANK_MEM_OK,
        ],
        [9_999_000_000, 9_999_000_000, 2_000_000_000, 2_000_000_000],
        [1_798_156_899_000, 1_798_156_899_000, 1_798_156_802_000, 1_798_156_802_000],
    ));
    assert!(!t.any_rank_dead);
    assert_eq!(s2[0].sampled_mono_ns, 1_000_000_000);
    assert_eq!(s2[0].mem.sampled_unix_ms, 1_798_156_800_000);
    assert_eq!(s2[1].sampled_mono_ns, 1_000_000_000);
    assert_eq!(s2[2].sampled_mono_ns, 2_000_000_000);

    // M07: Duplicate sample_gen (== 2) MUST be ignored (no timestamp refresh / no state mutation).
    let s2_dup = t.apply(&base_v2(
        0x1111,
        2,
        [ffi::DS41_RANK_MEM_OK; 4],
        [2_500_000_000; 4],
        [1_798_156_802_500; 4],
    ));
    assert_eq!(s2_dup[0].sampled_mono_ns, 1_000_000_000);

    // DEAD (4) / FAULTED (5) immediately invalidates rank sample -> min_mem_credit_gib=null
    let s3 = t.apply(&base_v2(
        0x1111,
        3,
        [ffi::DS41_RANK_MEM_OK, ffi::DS41_RANK_MEM_DEAD, ffi::DS41_RANK_MEM_OK, ffi::DS41_RANK_MEM_OK],
        [3_000_000_000; 4],
        [1_798_156_803_000; 4],
    ));
    assert!(t.any_rank_dead);
    assert!(!s3[1].mem.readable());
    let hosts = host_names();
    let (_, body) = load_body(&LoadInputs::basic(
        false,
        true,
        4,
        0,
        0,
        0x1111,
        Some(&hosts),
        true,
        Some(s3.map(|s| (s.mem, 0))),
    ));
    assert!(body.contains(r#""min_mem_credit_gib":null"#), "{body}");

    // engine_gen change clears prior samples immediately!
    let s4 = t.apply(&base_v2(
        0x2222,
        1,
        [ffi::DS41_RANK_MEM_OK, ffi::DS41_RANK_MEM_BUSY, ffi::DS41_RANK_MEM_BUSY, ffi::DS41_RANK_MEM_OK],
        [4_000_000_000; 4],
        [1_798_156_804_000; 4],
    ));
    assert!(s4[0].mem.readable() && !s4[1].mem.readable());

    // M07: Regressed engine_gen (0x1111 < 0x2222) MUST be rejected without clobbering 0x2222!
    let s5_old = t.apply(&base_v2(
        0x1111,
        99,
        [ffi::DS41_RANK_MEM_OK; 4],
        [5_000_000_000; 4],
        [1_798_156_805_000; 4],
    ));
    assert!(s5_old[0].mem.readable() && !s5_old[1].mem.readable());
    assert_eq!(t.engine_gen, 0x2222);

    // L-R2-02: Invalid engine_gen == 0 clears retained samples WITHOUT resetting monotonic watermark!
    let s6_zero = t.apply(&base_v2(
        0,
        100,
        [ffi::DS41_RANK_MEM_OK; 4],
        [6_000_000_000; 4],
        [1_798_156_806_000; 4],
    ));
    assert!(s6_zero.iter().all(|r| !r.mem.readable()));
    assert!(t.initialized && t.engine_gen == 0x2222);
    // Delayed sample from older engine_gen (0x2221 < 0x2222) MUST still be rejected!
    let s7_stale = t.apply(&base_v2(
        0x2221,
        1,
        [ffi::DS41_RANK_MEM_OK; 4],
        [7_000_000_000; 4],
        [1_798_156_807_000; 4],
    ));
    assert!(s7_stale.iter().all(|r| !r.mem.readable()));
    assert_eq!(t.engine_gen, 0x2222);
}

#[test]
fn all_200_load_branches_preserve_rdp_allow_when_rdp_on() {
    let hosts = host_names();
    let ranks = Some([(rank(64, 1_000_000), 100); RANKS]);
    for (maint, h, r) in [
        (false, None, None),
        (false, Some(&hosts), ranks),
        (true, None, None),
        (true, Some(&hosts), ranks),
    ] {
        let mut inp = LoadInputs::basic(maint, true, 4, 0, 0, 7, h, h.is_some(), r);
        inp.rdp_allow = Some(vec![0.0, 1.0]);
        inp.rdp_audit_checked = 42;
        inp.rdp_audit_errors = 0;
        let (status, body) = load_body(&inp);
        assert_eq!(status, 200, "{body}");
        assert!(body.contains(r#""rdp_allow":[0.0,1.0]"#), "missing rdp_allow in {body}");
        assert!(body.contains(r#""rdp_audit_checked":42,"rdp_audit_errors":0"#), "{body}");
    }
}

#[test]
fn what_the_engine_did_not_say_is_null() {
    const SWITCHES: [&str; 14] = [
        "early_done", "late_pause", "pf_merge_held", "nested_prefill_enabled", "copy", "admit_k", "admit_ms", "pf_yield_new",
        "pf_merge", "slice", "reuse_exact", "bgate_a", "bgate_b", "pf_yield_ms",
    ];
    const STATS: [&str; 5] =
        ["prefill_rem_tokens", "est_queue_wait_ms", "active_decode_reqs", "disk_tier_active", "disk_tier_used_bytes"];
    let hosts = host_names();
    let ranks = Some([(rank(64, 1_000_000), 100); RANKS]);
    for (stats, state) in
        [(EngineStats::Live, "live"), (EngineStats::Stale, "stale"), (EngineStats::Unavailable, "unavailable")]
    {
        let mut inp = LoadInputs::basic(false, true, 64, 2, 0, 7, Some(&hosts), true, ranks);
        inp.engine_stats = stats;
        inp.prefill_rem_tokens = 5000;
        inp.disk_tier_active = true;
        let (status, body) = load_body(&inp);
        assert_eq!(status, 200, "{body}");
        let root = parse_json(&body).expect("valid load json");
        assert_eq!(root.get("engine_stats").and_then(JsonVal::as_str), Some(state), "{body}");
        // The router takes null for "does not report this", not for a broken report.
        assert_eq!(router_sample_verdict(&root, &RANK_NAMES, 1_000.0), Verdict::Full, "{body}");
        for k in STATS {
            assert_eq!(matches!(root.get(k), Some(JsonVal::Null)), stats == EngineStats::Unavailable, "{k} in {body}");
        }
        let switches = root.get("sched_switches").expect("sched_switches present");
        for k in SWITCHES {
            assert!(matches!(switches.get(k), Some(JsonVal::Null)), "{k} in {body}");
        }
    }
}

/// /health/load through the driver thread, with an engine that counts and that stops to answer for a while.
#[test]
fn load_marks_old_engine_numbers_and_has_the_audit_counts_of_now() {
    use std::{ffi::c_void, sync::atomic::{AtomicBool, AtomicU64}};
    static FAILS: AtomicBool = AtomicBool::new(false);
    static AUDITED: AtomicU64 = AtomicU64::new(10);
    unsafe extern "C" fn stats(_: *const c_void, out: *mut ffi::Ds41RuntimeStats) -> i32 {
        if FAILS.load(Ordering::Acquire) {
            return ffi::DS41_ERR_INTERNAL;
        }
        (*out).prefill_rem_tokens = 7;
        (*out).disk_tier_active = 1;
        ffi::DS41_OK
    }
    unsafe extern "C" fn rdp(_: *const c_void, out: *mut ffi::Ds41RdpInfo) -> i32 {
        (*out).rdp_on = 1;
        (*out).audit_checked = AUDITED.load(Ordering::Acquire);
        ffi::DS41_OK
    }
    let load = |driver: &crate::EngineDriver, expect: &[&str]| {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let reply = load_reply_with_keepalive(&Config::open(), driver, false).0;
            if expect.iter().all(|part| reply.contains(part)) {
                return;
            }
            assert!(Instant::now() < deadline, "{expect:?}: {reply}");
            std::thread::sleep(Duration::from_millis(20));
        }
    };
    let library = || ffi::LoadedEngine::load_with_cfg(crate::default_lib_path(), &Default::default()).unwrap();

    let mut engine = library();
    engine.answer_with(stats, rdp);
    let driver = crate::EngineDriver::with_coalesce_us(Arc::new(engine), 0);
    let numbers = r#""prefill_rem_tokens":7,"#;
    load(&driver, &[r#""engine_stats":"live""#, numbers, r#""disk_tier_active":true"#, r#""rdp_audit_checked":10,"#]);
    AUDITED.store(11, Ordering::Release);
    load(&driver, &[r#""rdp_audit_checked":11,"#]);
    FAILS.store(true, Ordering::Release);
    load(&driver, &[r#""engine_stats":"stale""#, numbers]);
    FAILS.store(false, Ordering::Release);
    load(&driver, &[r#""engine_stats":"live""#, numbers]);

    // A library without the function.
    let driver = crate::EngineDriver::with_coalesce_us(Arc::new(library()), 0);
    load(&driver, &[r#""engine_stats":"unavailable""#, r#""prefill_rem_tokens":null,"est_queue_wait_ms":null,"active_decode_reqs":null"#, r#""disk_tier_active":null"#]);
}

#[test]
fn r3_m16_sched_switches_reflect_live_engine_snapshot() {
    let hosts = host_names();
    let ranks = Some([(rank(64, 1_000_000), 100); RANKS]);
    let snap = ffi::Ds41SchedSwitches {
        version: ffi::DS41_SCHED_SWITCHES_VERSION,
        struct_size: std::mem::size_of::<ffi::Ds41SchedSwitches>() as u32,
        early_done: 1,
        late_pause: 0,
        pf_merge_held: 0,
        nested_prefill_enabled: 0,
        copy_spec: 0,
        slice_enabled: 0,
        reuse_exact: 0,
        reserved0: 0,
        admit_k: 4,
        admit_ms: 0,
        pf_yield_new: 0,
        pf_merge: 0,
        prefill_slice_tokens: 4096,
        max_slots: 32,
        bgate_a: 0.0,
        bgate_b: 0.0,
        pf_yield_ms: 0.0,
    };
    for maint in [false, true] {
        let mut inp = LoadInputs::basic(maint, true, 32, 0, 0, 7, Some(&hosts), true, ranks);
        inp.sched_switches = Some(snap);
        let (status, body) = load_body(&inp);
        assert_eq!(status, 200, "maint={maint}: {body}");
        let root = parse_json(&body).expect("valid load json");
        let sw = root.get("sched_switches").expect("sched_switches present");
        assert_eq!(sw.get("reuse_exact").and_then(JsonVal::as_f64), Some(0.0), "{body}");
        assert_eq!(sw.get("slice").and_then(JsonVal::as_f64), Some(0.0), "{body}");
        assert_eq!(sw.get("copy").and_then(JsonVal::as_bool), Some(false), "{body}");
        assert_eq!(sw.get("nested_prefill_enabled").and_then(JsonVal::as_bool), Some(false), "{body}");
        assert_eq!(sw.get("pf_yield_ms").and_then(JsonVal::as_f64), Some(0.0), "{body}");
        assert_eq!(sw.get("admit_k").and_then(JsonVal::as_f64), Some(4.0), "{body}");
    }
}

#[test]
fn est_queue_wait_keeps_zero_when_ewma_uncalibrated_for_router_peer_pricing() {
    let hosts = host_names();
    let ranks = Some([(rank(64, 1_000_000), 100); RANKS]);

    // 1. Idle + uncalibrated -> est_queue_wait_ms = 0, ewma = 0.
    let inp_idle = LoadInputs::basic(false, true, 64, 0, 0, 7, Some(&hosts), true, ranks);
    let (s0, b0) = load_body(&inp_idle);
    assert_eq!(s0, 200);
    let j0 = parse_json(&b0).expect("valid json");
    assert_eq!(j0.get("est_queue_wait_ms").and_then(JsonVal::as_f64), Some(0.0), "{b0}");
    assert_eq!(as_u64(j0.get("ewma_prefill_us_per_ktok")), Some(0), "{b0}");

    // 2. Uncalibrated (ewma == 0) with active prefill_rem_tokens -> est_queue_wait_ms stays 0.0
    //    so deepseek-router (`raw_wait_ms <= 0.0`) preserves its own peer-rate in-flight estimate
    //    instead of collapsing it to INFLIGHT_STEP_MS (50ms) against a mismatched fixed fallback.
    let mut inp_first = LoadInputs::basic(false, true, 64, 1, 0, 7, Some(&hosts), true, ranks);
    inp_first.prefill_rem_tokens = 100_000;
    inp_first.ewma_prefill_us_per_ktok = 0;
    let (s1, b1) = load_body(&inp_first);
    assert_eq!(s1, 200);
    let j1 = parse_json(&b1).expect("valid json");
    assert_eq!(j1.get("est_queue_wait_ms").and_then(JsonVal::as_f64), Some(0.0), "{b1}");
    assert_eq!(as_u64(j1.get("ewma_prefill_us_per_ktok")), Some(0), "{b1}");

    // 3. Once calibrated (e.g., 60,000 us/ktok) -> est_queue_wait_ms uses live EWMA (6,000 ms).
    let mut inp_cal = inp_first;
    inp_cal.ewma_prefill_us_per_ktok = 60_000;
    inp_cal.ewma_prefill_sample_age_s = Some(0);
    let (s2, b2) = load_body(&inp_cal);
    assert_eq!(s2, 200);
    let j2 = parse_json(&b2).expect("valid json");
    assert_eq!(j2.get("est_queue_wait_ms").and_then(JsonVal::as_f64), Some(6_000.0), "{b2}");
    assert_eq!(as_u64(j2.get("ewma_prefill_us_per_ktok")), Some(60_000), "{b2}");
    assert_eq!(as_u64(j2.get("ewma_prefill_sample_age_s")), Some(0), "{b2}");
}

#[test]
fn load_body_and_reply_expose_ewma_observability_counters_and_sample_age() {
    let hosts = host_names();
    let ranks = Some([(rank(64, 1_000_000), 100); RANKS]);

    // 1. Uncalibrated (ewma == 0): sample_age_s MUST serialize as null even if a stale Some(9) is set.
    let mut inp = LoadInputs::basic(false, true, 64, 0, 0, 7, Some(&hosts), true, ranks);
    inp.ewma_prefill_accepted_samples = 1;
    inp.ewma_prefill_rejected_samples = 14;
    inp.ewma_prefill_stale_resets = 1;
    inp.ewma_prefill_sample_age_s = Some(9);
    let (s0, b0) = load_body(&inp);
    assert_eq!(s0, 200);
    let j0 = parse_json(&b0).expect("valid json");
    assert_eq!(as_u64(j0.get("ewma_prefill_accepted_samples")), Some(1), "{b0}");
    assert_eq!(as_u64(j0.get("ewma_prefill_rejected_samples")), Some(14), "{b0}");
    assert_eq!(as_u64(j0.get("ewma_prefill_stale_resets")), Some(1), "{b0}");
    assert!(matches!(j0.get("ewma_prefill_sample_age_s"), Some(JsonVal::Null)), "{b0}");

    // 2. Calibrated (ewma > 0) in both normal and maint modes: emits non-null sample_age_s.
    inp.ewma_prefill_us_per_ktok = 70_975;
    inp.ewma_prefill_sample_age_s = Some(42);
    for maint in [false, true] {
        inp.maint = maint;
        let (st, body) = load_body(&inp);
        assert_eq!(st, 200);
        let j = parse_json(&body).expect("valid json");
        assert_eq!(as_u64(j.get("ewma_prefill_us_per_ktok")), Some(70_975), "{body}");
        assert_eq!(as_u64(j.get("ewma_prefill_accepted_samples")), Some(1), "{body}");
        assert_eq!(as_u64(j.get("ewma_prefill_rejected_samples")), Some(14), "{body}");
        assert_eq!(as_u64(j.get("ewma_prefill_stale_resets")), Some(1), "{body}");
        assert_eq!(as_u64(j.get("ewma_prefill_sample_age_s")), Some(42), "{body}");
    }

    // 3. End-to-end `load_reply` via EngineBackend::ewma_prefill_telemetry().
    struct TelemetryBackend {
        telemetry: crate::EwmaTelemetry,
    }
    impl EngineBackend for TelemetryBackend {
        fn max_model_len(&self) -> usize { 8192 }
        fn metrics_snapshot(&self) -> ffi::Ds41Metrics { ffi::Ds41Metrics::default() }
        fn max_slots(&self) -> u32 { 16 }
        fn ewma_prefill_telemetry(&self) -> crate::EwmaTelemetry { self.telemetry }
        fn submit_request<'a>(
            &'a self, _: &ffi::Ds41ReqParams, _: Vec<i32>,
        ) -> Result<StepRecv<'a>, i32> {
            Err(ffi::DS41_ERR_NOT_FOUND)
        }
    }
    let cfg = Config::open();
    let b_active = TelemetryBackend {
        telemetry: crate::EwmaTelemetry {
            ewma_us_per_ktok: 81_234,
            accepted_samples: 3,
            rejected_samples: 19,
            stale_resets: 2,
            last_sample_at: Some(Instant::now() - Duration::from_secs(12)),
            expires_at: Some(Instant::now() + Duration::from_secs(1_788)),
        },
    };
    let (status_a, body_a) = load(&cfg, &b_active);
    assert_eq!(status_a, 200);
    let ja = parse_json(&body_a).expect("valid json");
    assert_eq!(as_u64(ja.get("ewma_prefill_us_per_ktok")), Some(81_234), "{body_a}");
    assert_eq!(as_u64(ja.get("ewma_prefill_accepted_samples")), Some(3), "{body_a}");
    assert_eq!(as_u64(ja.get("ewma_prefill_rejected_samples")), Some(19), "{body_a}");
    assert_eq!(as_u64(ja.get("ewma_prefill_stale_resets")), Some(2), "{body_a}");
    let age_a = as_u64(ja.get("ewma_prefill_sample_age_s")).expect("non-null age_s");
    assert!((12..=15).contains(&age_a), "expected ~12s age, got {age_a} in {body_a}");

    // Past `expires_at` (even if driver loop has not run `expire_if_stale` yet): /health/load
    // enforces read-side expiry immediately (ewma=0, sample_age_s=null).
    let b_past_deadline = TelemetryBackend {
        telemetry: crate::EwmaTelemetry {
            ewma_us_per_ktok: 885_000,
            accepted_samples: 3,
            rejected_samples: 19,
            stale_resets: 2,
            last_sample_at: Some(Instant::now() - Duration::from_secs(10)),
            expires_at: Some(Instant::now() - Duration::from_secs(1)),
        },
    };
    let (status_e, body_e) = load(&cfg, &b_past_deadline);
    assert_eq!(status_e, 200);
    let je = parse_json(&body_e).expect("valid json");
    assert_eq!(as_u64(je.get("ewma_prefill_us_per_ktok")), Some(0), "{body_e}");
    assert!(matches!(je.get("ewma_prefill_sample_age_s"), Some(JsonVal::Null)), "{body_e}");

    let b_idle = TelemetryBackend {
        telemetry: crate::EwmaTelemetry {
            ewma_us_per_ktok: 0,
            accepted_samples: 3,
            rejected_samples: 19,
            stale_resets: 3,
            last_sample_at: None,
            expires_at: None,
        },
    };
    let (status_i, body_i) = load(&cfg, &b_idle);
    assert_eq!(status_i, 200);
    let ji = parse_json(&body_i).expect("valid json");
    assert_eq!(as_u64(ji.get("ewma_prefill_us_per_ktok")), Some(0), "{body_i}");
    assert_eq!(as_u64(ji.get("ewma_prefill_stale_resets")), Some(3), "{body_i}");
    assert!(matches!(ji.get("ewma_prefill_sample_age_s"), Some(JsonVal::Null)), "{body_i}");
}

/// What the client gets if these pieces are written one after the other.
fn sent(pieces: &[&str]) -> String {
    let mut out = Vec::new();
    let mut writer = ImagesOmitted::new(&mut out);
    for piece in pieces {
        writer.write_all(piece.as_bytes()).unwrap();
    }
    writer.flush().unwrap();
    String::from_utf8(out).unwrap()
}

#[test]
fn every_200_says_that_no_image_was_left_out() {
    let ok = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n";
    let marked = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nX-Ds-Images-Omitted: 0\r\n\r\n";
    assert_eq!(sent(&[ok, "{}"]), format!("{marked}{{}}"));
    assert_eq!(sent(&[&format!("{ok}{{}}")]), format!("{marked}{{}}"));
    // The end of the head cut anywhere, and the same bytes again in the body.
    for cut in ok.len() - 4..ok.len() {
        assert_eq!(sent(&[&ok[..cut], &ok[cut..], ok]), format!("{marked}{ok}"));
    }
    let other = "HTTP/1.1 200 OK\r\nx-ds-images-omitted: 3\r\n\r\n{}";
    assert_eq!(sent(&[other]), other);
    let busy = "HTTP/1.1 503 Service Unavailable\r\n\r\n{}";
    assert_eq!(sent(&[busy]), busy);
    assert_eq!(sent(&["no head at all"]), "no head at all");
    let long = "x".repeat(20_000);
    assert_eq!(sent(&[&long, ok]), format!("{long}{ok}"));
}

#[test]
fn the_priority_of_a_request_ends_with_it() {
    for (value, priority) in [
        ("high", Some(50)), (" HIGH ", Some(50)), ("normal", Some(0)), ("Low", Some(-50)), ("77", Some(77)),
        ("-150", Some(-100)), ("bogus", None), ("", None),
    ] {
        assert_eq!(parse_priority(value), priority, "{value}");
    }
    {
        let _guard = PriorityGuard::of("POST /v1/chat/completions HTTP/1.1\r\nX-DS-Priority: high\r\n\r\nx-ds-priority: low\r\n");
        assert_eq!(super::priority(), 50);
    }
    assert_eq!(super::priority(), 0);
}

#[test]
fn a_head_request_is_refused_without_a_body() {
    let driver = mock_driver(2);
    let head = |path: &str| run(&keyed(), &driver, &format!("HEAD {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")).1;
    let resp = head("/v1/models");
    assert!(resp.starts_with("HTTP/1.1 401 ") && resp.ends_with("\r\n\r\n"), "{resp}");
}

#[test]
fn v2_tracker_accepts_credit_decrease_on_equal_timestamp_without_refresh() {
    let mut t = V2Tracker::default();
    let v1 = ffi::Ds41ClusterMemV2 {
        engine_gen: 0x2222,
        sample_gen: 1,
        avail_mib: [90_000; 4],
        credit_mib: [6_000; 4],
        sampled_mono_ns: [5_000_000_000; 4],
        sampled_unix_ms: [1_798_156_800_000; 4],
        rank_status: [ffi::DS41_RANK_MEM_OK; 4],
    };
    let s1 = t.apply(&v1);
    assert_eq!(s1[0].mem.credit_mib, 6_000);
    assert_eq!(s1[0].mem.sampled_unix_ms, 1_798_156_800_000);

    // Strictly newer sample_gen at the SAME sampled_mono_ns with lower credit_mib (e.g. post-admission):
    // MUST accept the conservative decrease WITHOUT refreshing sampled_unix_ms or sampled_mono_ns.
    let v2 = ffi::Ds41ClusterMemV2 {
        engine_gen: 0x2222,
        sample_gen: 2,
        avail_mib: [88_000, 95_000, 90_000, 90_000],
        credit_mib: [1_000, 9_000, 6_000, 6_000],
        sampled_mono_ns: [5_000_000_000; 4],
        sampled_unix_ms: [1_798_156_809_999; 4],
        rank_status: [ffi::DS41_RANK_MEM_OK; 4],
    };
    let s2 = t.apply(&v2);
    // Rank 0 decreased: credit & avail lowered, timestamps NOT refreshed!
    assert_eq!(s2[0].mem.credit_mib, 1_000);
    assert_eq!(s2[0].mem.avail_mib, 88_000);
    assert_eq!(s2[0].mem.sampled_unix_ms, 1_798_156_800_000);
    assert_eq!(s2[0].sampled_mono_ns, 5_000_000_000);
    // Rank 1 increased at equal mono_ns: MUST NOT inflate credit/avail or refresh timestamps!
    assert_eq!(s2[1].mem.credit_mib, 6_000);
    assert_eq!(s2[1].mem.avail_mib, 90_000);
    assert_eq!(s2[1].mem.sampled_unix_ms, 1_798_156_800_000);
}

#[test]
fn worker_instance_id_rdp_contract_v2_and_handshake_headers() {
    let wid = worker_instance_id();
    assert!(is_valid_worker_instance_id(wid), "worker_instance_id must be 32 lowercase hex: {wid}");
    assert_eq!(wid, worker_instance_id(), "worker_instance_id must be stable within process");

    // RDP disabled: every 200 /health/load emits rdp_selector_contract=2, worker_instance_id, and unconditional rdp_allow:[0.0]
    let driver = mock_driver(2);
    let cfg = Config { load_hosts: Some(host_names()), ..Config::open() };
    let (_, resp) = run(&cfg, &driver, &get("/health/load", ""));
    assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{resp}");
    assert!(resp.contains("\r\nConnection: close\r\n"), "{resp}");
    let j = json_body(&resp);
    assert_eq!(as_u64(j.get("rdp_selector_contract")), Some(2), "{resp}");
    assert_eq!(j.get("worker_instance_id").and_then(JsonVal::as_str), Some(wid), "{resp}");
    let allow = j.get("rdp_allow").and_then(JsonVal::as_arr).expect("rdp_allow must be present when RDP disabled");
    assert_eq!(allow.len(), 1);
    assert_eq!(allow[0].as_f64(), Some(0.0));

    // Handshake GET /health/load with X-DS-Handshake: 1 and Connection: keep-alive returns 200 Connection: keep-alive
    let mut out = Vec::new();
    let hs_req = get("/health/load", "X-DS-Handshake: 1\r\nConnection: keep-alive\r\n");
    let (passed, keep_alive) = gate_with_conn(&cfg, &driver, hs_req, &mut out, true);
    assert!(passed.is_none() && keep_alive);
    let hs_resp = String::from_utf8(out).unwrap();
    assert!(hs_resp.starts_with("HTTP/1.1 200 OK\r\n"), "{hs_resp}");
    assert!(hs_resp.contains("\r\nConnection: keep-alive\r\n"), "{hs_resp}");
    let hs_j = json_body(&hs_resp);
    assert_eq!(as_u64(hs_j.get("rdp_selector_contract")), Some(2));
    assert_eq!(hs_j.get("worker_instance_id").and_then(JsonVal::as_str), Some(wid));

    // Handshake with non-empty body or Transfer-Encoding is rejected with 400 Connection: close
    for bad_hs in [
        "GET /health/load HTTP/1.1\r\nHost: 127.0.0.1\r\nX-DS-Handshake: 1\r\nConnection: keep-alive\r\nContent-Length: 2\r\n\r\n{}",
        "GET /health/load HTTP/1.1\r\nHost: 127.0.0.1\r\nX-DS-Handshake: 1\r\nConnection: keep-alive\r\nTransfer-Encoding: chunked\r\n\r\n",
    ] {
        let mut bad_out = Vec::new();
        let (p, ka) = gate_with_conn(&cfg, &driver, bad_hs.to_string(), &mut bad_out, true);
        assert!(p.is_none() && !ka);
        let bad_resp = String::from_utf8(bad_out).unwrap();
        assert!(bad_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{bad_resp}");
        assert!(bad_resp.contains("\r\nConnection: close\r\n"), "{bad_resp}");
    }

    // WorkerInstanceWriter injects X-DS-Worker-Instance on all HTTP/1.1 responses (200, 400, 503)
    for raw_resp in [
        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}",
        "HTTP/1.1 400 Bad Request\r\nContent-Length: 2\r\n\r\n{}",
        "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 2\r\n\r\n{}",
    ] {
        let mut buf = Vec::new();
        {
            let mut w = WorkerInstanceWriter::new(&mut buf);
            w.write_all(raw_resp.as_bytes()).unwrap();
            w.flush().unwrap();
        }
        let got = String::from_utf8(buf).unwrap();
        assert!(got.contains(&format!("\r\nX-DS-Worker-Instance: {wid}\r\n")), "{got}");
    }
}
