//! What the production router (deepseek-router-rs) expects from an engine frontend and upstream
//! ds41-serve does not provide: the load endpoint, key authentication, the `/anthropic` path
//! aliases, a refusal for warm-nest probes, single-clock `cluster_mem_v2` tracking, and exit code 78
//! for a bad configuration.

use crate::{ffi, sha256, EngineBackend};
use std::fmt::Write as _;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// `EX_CONFIG` of sysexits.h: the configuration is wrong and a restart will not cure it.
pub const EX_CONFIG: i32 = 78;
/// The router is built for exactly four ranks.
pub const RANKS: usize = 4;
const MAX_KEY_BYTES: usize = 512;

#[cfg(target_os = "linux")]
fn fill_os_csprng(buf: &mut [u8]) -> std::io::Result<()> {
    extern "C" {
        fn getrandom(buf: *mut core::ffi::c_void, buflen: usize, flags: u32) -> isize;
    }
    let mut off = 0usize;
    while off < buf.len() {
        let rc = unsafe { getrandom(buf[off..].as_mut_ptr().cast(), buf.len() - off, 0) };
        if rc > 0 {
            off += rc as usize;
        } else if rc == -1 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            if err.raw_os_error() == Some(38 /* ENOSYS */) {
                break;
            }
            return Err(err);
        } else {
            break;
        }
    }
    if off == buf.len() {
        return Ok(());
    }
    use std::io::Read as _;
    std::fs::File::open("/dev/urandom")?.read_exact(&mut buf[off..])
}

#[cfg(not(target_os = "linux"))]
fn fill_os_csprng(buf: &mut [u8]) -> std::io::Result<()> {
    use std::io::Read as _;
    std::fs::File::open("/dev/urandom")?.read_exact(buf)
}

/// Per-start 128-bit CSPRNG `worker_instance_id` (32 lowercase hex chars).
/// Minted once per process at startup, independent of `engine_gen` / `DS41_DEPLOY_GENERATION`.
pub fn worker_instance_id() -> &'static str {
    static WORKER_INSTANCE_ID: OnceLock<String> = OnceLock::new();
    WORKER_INSTANCE_ID.get_or_init(|| {
        let mut bytes = [0u8; 16];
        fill_os_csprng(&mut bytes).expect("OS CSPRNG unavailable for worker_instance_id");
        let mut s = String::with_capacity(32);
        for b in bytes {
            let _ = write!(s, "{b:02x}");
        }
        s
    })
}

#[cfg(test)]
pub fn is_valid_worker_instance_id(s: &str) -> bool {
    s.len() == 32 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
/// A rank sample older than 8.5 s is reported as not fresh (router limit is 10 s; C06).
pub const RANK_FRESH_MS: u64 = 8_500;
/// 16 TiB. A larger figure is a unit mistake of the source, not the memory of a host.
const MAX_HOST_MIB: u64 = 1 << 24;
const MIB_PER_GIB: f64 = 1024.0;
/// How often the engine is asked for the memory of its ranks.
const RANK_MEM_PERIOD: Duration = Duration::from_secs(1);

// What /health/load says about images:
// - external_spool (ABI v6 DiskImageSpool): 16,384-row cluster chunks, 128 images / 131,072 rows per request.
// - native (device slab): 26,214 rows cluster & per-request cap, 128 new images per request (up to 1,024 historical).
pub const SPOOL_CLUSTER_IMG_CAP_ROWS: u32 = 16_384;
pub const SPOOL_REQ_IMG_MAX_COUNT: usize = crate::vision::MAX_SPOOL_IMAGES_PER_REQUEST;
pub const SPOOL_REQ_IMG_MAX_ROWS: u32 = crate::vision::MAX_SPOOL_VISION_TOKENS_PER_REQUEST;
pub const NATIVE_CLUSTER_IMG_CAP_ROWS: u32 = crate::vision::MAX_VISION_TOKENS_PER_REQUEST;
pub const NATIVE_REQ_IMG_MAX_COUNT: usize = crate::vision::MAX_NEW_IMAGES;
pub const NATIVE_REQ_IMG_MAX_ROWS: u32 = crate::vision::MAX_VISION_TOKENS_PER_REQUEST;
pub const IMG_MAX_H: usize = 128;
pub const IMG_PIN_P: usize = 16;
pub const IMG_BATCH_B: usize = 32;

/// Single source of truth for `(cluster_img_cap_rows, req_img_max_count, req_img_max_rows)`
/// shared by `/health/load`, fallback `/health/load`, and request-time image admission.
pub const fn vision_cap_limits(img_spool: bool) -> (u32, usize, u32) {
    if img_spool {
        (SPOOL_CLUSTER_IMG_CAP_ROWS, SPOOL_REQ_IMG_MAX_COUNT, SPOOL_REQ_IMG_MAX_ROWS)
    } else {
        (NATIVE_CLUSTER_IMG_CAP_ROWS, NATIVE_REQ_IMG_MAX_COUNT, NATIVE_REQ_IMG_MAX_ROWS)
    }
}

/// Report a configuration error and exit 78.
pub fn die_config(message: &str) -> ! {
    eprintln!("ds41-serve: {message}");
    std::process::exit(EX_CONFIG)
}

#[cfg(unix)]
pub fn mono_now_ns() -> u64 {
    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }
    extern "C" {
        fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
    }
    #[cfg(target_os = "macos")]
    const CLOCK_MONOTONIC: i32 = 6;
    #[cfg(not(target_os = "macos"))]
    const CLOCK_MONOTONIC: i32 = 1;
    let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe {
        clock_gettime(CLOCK_MONOTONIC, &mut ts);
    }
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64)
}

#[cfg(not(unix))]
pub fn mono_now_ns() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

// ---------------------------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Default, PartialEq)]
pub struct Cli {
    pub api_key_file: Option<String>,
    pub load_hosts: Option<String>,
    pub maint_file: Option<String>,
}

/// Take this module's flags out of the command line; the rest goes to upstream's parser unchanged.
pub fn split_args(args: &[String]) -> Result<(Cli, Vec<String>), String> {
    let mut cli = Cli::default();
    let mut rest = Vec::with_capacity(args.len());
    rest.extend(args.first().cloned());
    let mut i = 1usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (arg, None),
        };
        let slot = match flag {
            "--api-key-file" => &mut cli.api_key_file,
            "--load-hosts" => &mut cli.load_hosts,
            "--maint-file" => &mut cli.maint_file,
            _ => {
                rest.push(args[i].clone());
                i += 1;
                continue;
            }
        };
        let value = match inline {
            Some(value) => {
                i += 1;
                value.to_string()
            }
            None => {
                let value = args.get(i + 1).ok_or_else(|| format!("missing value for {flag}"))?;
                i += 2;
                value.clone()
            }
        };
        if value.is_empty() || value.starts_with("--") {
            return Err(format!("{flag} requires a non-empty value"));
        }
        if slot.replace(value).is_some() {
            return Err(format!("duplicate {flag} flag"));
        }
    }
    Ok((cli, rest))
}

// ---------------------------------------------------------------------------------------------
// Configuration & Single-Clock Cluster Memory
// ---------------------------------------------------------------------------------------------

/// The host memory of one rank as its source gave it, in MiB: what is available, and what the
/// engine may still take of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RankMem {
    pub avail_mib: u64,
    pub credit_mib: i64,
    /// The engine's name for the sample, written to the router as `at`. 0: there is no sample.
    pub sampled_unix_ms: u64,
}

impl RankMem {
    /// A sample, and with figures a host can have. Anything else is a rank that could not be read.
    fn readable(&self) -> bool {
        self.sampled_unix_ms != 0
            && (1..=MAX_HOST_MIB).contains(&self.avail_mib)
            && (-(MAX_HOST_MIB as i64)..=self.avail_mib as i64).contains(&self.credit_mib)
    }
}

/// A rank's figures and how old they are.
///
/// For `cluster_mem_v2`, `sampled_mono_ns > 0` holds the rank-0 `CLOCK_MONOTONIC` timestamp
/// stamped before UDP fan-out, so age is `now_mono_ns - sampled_mono_ns` directly with zero
/// double-counting. For v1 (`sampled_mono_ns == 0`), falls back to `age_ms + (now - asked)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RankSample {
    pub mem: RankMem,
    pub age_ms: u64,
    pub asked: Instant,
    pub sampled_mono_ns: u64,
}

impl RankSample {
    pub fn v1(mem: RankMem, age_ms: u64, asked: Instant) -> Self {
        Self { mem, age_ms, asked, sampled_mono_ns: 0 }
    }

    pub fn v2(mem: RankMem, sampled_mono_ns: u64) -> Self {
        Self { mem, age_ms: 0, asked: Instant::now(), sampled_mono_ns }
    }

    fn age_ms_at(&self, now: Instant, now_mono_ns: u64) -> u64 {
        if self.sampled_mono_ns > 0 {
            let delta_ns = now_mono_ns.saturating_sub(self.sampled_mono_ns);
            return delta_ns.div_ceil(1_000_000);
        }
        let since = now.saturating_duration_since(self.asked).as_nanos().div_ceil(1_000_000);
        self.age_ms.saturating_add(u64::try_from(since).unwrap_or(u64::MAX))
    }
}

/// Where the memory of all four ranks comes from. `None`: the source failed as a whole.
pub trait RankMemSource: Send + Sync {
    fn sample(&self) -> Option<[RankSample; RANKS]>;

    fn sample_with_gen(&self) -> (Option<[RankSample; RANKS]>, u64) {
        (self.sample(), 0)
    }
}

/// Per-rank retained state for single-clock `cluster_mem_v2` consumption (C06).
#[derive(Default)]
struct V2Tracker {
    initialized: bool,
    engine_gen: u64,
    sample_gen: u64,
    ranks: [Option<RankSample>; RANKS],
    any_rank_dead: bool,
}

impl V2Tracker {
    fn apply(&mut self, v2: &ffi::Ds41ClusterMemV2) -> [RankSample; RANKS] {
        // L-R2-02: Invalid engine_gen == 0 invalidates retained samples ONLY — NEVER resets
        // `initialized`, `engine_gen`, or `sample_gen` monotonic rejection watermarks!
        if v2.engine_gen == 0 {
            self.ranks = [None; RANKS];
            self.any_rank_dead = true;
            return self.materialize();
        }
        if !self.initialized {
            self.engine_gen = v2.engine_gen;
            self.sample_gen = v2.sample_gen;
            self.initialized = true;
        } else if v2.engine_gen < self.engine_gen {
            // M07: Strictly reject older engine_gen — NEVER treat a regressed generation as a new epoch!
            return self.materialize();
        } else if v2.engine_gen > self.engine_gen {
            // M07: Newer engine_gen invalidates all 4 retained rank samples; must observe fresh OK samples.
            self.ranks = [None; RANKS];
            self.any_rank_dead = true;
            self.engine_gen = v2.engine_gen;
            self.sample_gen = v2.sample_gen;
        } else if v2.sample_gen <= self.sample_gen {
            // M07: Reject BOTH duplicate (==) AND older (<) sample generations within the same engine_gen!
            return self.materialize();
        } else {
            self.sample_gen = v2.sample_gen;
        }

        for r in 0..RANKS {
            match v2.rank_status[r] {
                ffi::DS41_RANK_MEM_OK => {
                    let mem = RankMem {
                        avail_mib: v2.avail_mib[r],
                        credit_mib: v2.credit_mib[r],
                        sampled_unix_ms: v2.sampled_unix_ms[r],
                    };
                    if v2.sampled_mono_ns[r] > 0 && mem.readable() {
                        match self.ranks[r].as_mut() {
                            None => {
                                self.ranks[r] = Some(RankSample::v2(mem, v2.sampled_mono_ns[r]));
                            }
                            Some(old) if v2.sampled_mono_ns[r] > old.sampled_mono_ns => {
                                *old = RankSample::v2(mem, v2.sampled_mono_ns[r]);
                            }
                            Some(old) if v2.sampled_mono_ns[r] == old.sampled_mono_ns => {
                                // Strictly newer sample_gen at the same monitor timestamp (e.g.
                                // recalculation after new admission): accept conservative decreases
                                // WITHOUT refreshing sampled_unix_ms or sampled_mono_ns.
                                if mem.credit_mib < old.mem.credit_mib {
                                    old.mem.credit_mib = mem.credit_mib;
                                }
                                if mem.avail_mib < old.mem.avail_mib {
                                    old.mem.avail_mib = mem.avail_mib;
                                }
                            }
                            Some(_) => {}
                        }
                    } else {
                        self.ranks[r] = None;
                    }
                }
                ffi::DS41_RANK_MEM_BUSY | ffi::DS41_RANK_MEM_TIMEOUT => {
                    // Retain previous sample WITHOUT refreshing sampled_unix_ms or sampled_mono_ns!
                }
                ffi::DS41_RANK_MEM_DEAD | ffi::DS41_RANK_MEM_FAULTED => {
                    // Dead / faulted rank immediately invalidates sample (min_mem_credit_gib -> null).
                    self.ranks[r] = None;
                    self.any_rank_dead = true;
                }
                _ => {
                    // DS41_RANK_MEM_MISSING or unknown -> immediately invalidate.
                    self.ranks[r] = None;
                }
            }
        }
        self.materialize()
    }

    fn materialize(&self) -> [RankSample; RANKS] {
        std::array::from_fn(|r| {
            self.ranks[r].unwrap_or_else(|| RankSample {
                mem: RankMem { avail_mib: 0, credit_mib: 0, sampled_unix_ms: 0 },
                age_ms: 0,
                asked: Instant::now(),
                sampled_mono_ns: 0,
            })
        })
    }
}

/// The memory of the ranks of one engine.
pub struct EngineMem {
    period: Duration,
    use_v2: bool,
    state: Mutex<MemState>,
}

struct MemState {
    last: Option<[RankSample; RANKS]>,
    v2: V2Tracker,
    due: Instant,
}

impl EngineMem {
    fn new_v1(first: Result<ffi::ClusterMem, i32>, asked: Instant, period: Duration) -> Self {
        let mut state = MemState { last: None, v2: V2Tracker::default(), due: asked };
        state.take_v1(first.ok(), asked, period);
        Self { period, use_v2: false, state: Mutex::new(state) }
    }

    fn new_v2(first: Result<ffi::Ds41ClusterMemV2, i32>, period: Duration) -> Self {
        let now = Instant::now();
        let mut state = MemState { last: None, v2: V2Tracker::default(), due: now };
        state.take_v2(first.ok().as_ref(), period);
        Self { period, use_v2: true, state: Mutex::new(state) }
    }

    fn state(&self) -> MutexGuard<'_, MemState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait(&self) -> Duration {
        self.state().due.saturating_duration_since(Instant::now())
    }

    #[allow(dead_code)]
    pub fn has_dead_or_restarted_rank(&self) -> bool {
        self.state().v2.any_rank_dead
    }

    #[allow(dead_code)]
    pub fn v2_engine_gen(&self) -> u64 {
        self.state().v2.engine_gen
    }

    fn tick(&self, engine: &ffi::LoadedEngine) -> bool {
        let asked = Instant::now();
        {
            let mut state = self.state();
            if asked < state.due {
                return false;
            }
            state.due = asked + self.period;
        }
        if self.use_v2 {
            let answer = engine.cluster_mem_v2().ok();
            self.state().take_v2(answer.as_ref(), self.period);
        } else {
            let answer = engine.cluster_mem_mib().and_then(Result::ok);
            self.state().take_v1(answer, asked, self.period);
        }
        true
    }
}

impl MemState {
    fn take_v1(&mut self, answer: Option<ffi::ClusterMem>, asked: Instant, period: Duration) {
        self.last = answer.map(|m| {
            std::array::from_fn(|r| {
                RankSample::v1(
                    RankMem {
                        avail_mib: m.avail_mib[r],
                        credit_mib: m.credit_mib[r],
                        sampled_unix_ms: m.sampled_unix_ms[r],
                    },
                    m.age_ms[r],
                    asked,
                )
            })
        });
        self.due = Instant::now() + period;
    }

    fn take_v2(&mut self, answer: Option<&ffi::Ds41ClusterMemV2>, period: Duration) {
        self.last = answer.map(|v2| self.v2.apply(v2));
        self.due = Instant::now() + period;
    }
}

impl RankMemSource for Arc<EngineMem> {
    fn sample(&self) -> Option<[RankSample; RANKS]> {
        self.state().last
    }

    fn sample_with_gen(&self) -> (Option<[RankSample; RANKS]>, u64) {
        let g = self.state();
        (g.last, if self.use_v2 { g.v2.engine_gen } else { 0 })
    }
}

pub fn rank_mem_wait(engine: &ffi::LoadedEngine) -> Option<Duration> {
    engine.prod.xs_mem.get().map(|mem| mem.wait())
}

pub fn rank_mem_tick(engine: &ffi::LoadedEngine) -> bool {
    engine.prod.xs_mem.get().is_some_and(|mem| mem.tick(engine))
}

pub(crate) fn attach_rank_mem(cfg: &mut Config, engine: &ffi::LoadedEngine, period: Duration) -> &'static str {
    if cfg.load_hosts.is_none() {
        return "the compatibility form (memory credit unverified): no --load-hosts";
    }
    match engine.cluster_mem_v2() {
        Ok(v2) => {
            let mem = engine.prod.xs_mem.get_or_init(|| Arc::new(EngineMem::new_v2(Ok(v2), period)));
            cfg.rank_mem = Some(Box::new(Arc::clone(mem)));
            return "the full form (cluster_mem_v2 single-clock): the engine reports the memory of its ranks";
        }
        Err(ffi::DS41_ERR_NOT_FOUND) => {}
        Err(rc) => {
            // Transient v2 failure on an engine that implements cluster_mem_v2: stay in full form (503 until healthy).
            let mem = engine.prod.xs_mem.get_or_init(|| Arc::new(EngineMem::new_v2(Err(rc), period)));
            cfg.rank_mem = Some(Box::new(Arc::clone(mem)));
            return "the full form (cluster_mem_v2): initial sample pending";
        }
    }
    let asked = Instant::now();
    let first = match engine.cluster_mem_mib() {
        None => {
            return "the compatibility form (memory credit unverified): the engine library has no ds41_engine_cluster_mem_mib"
        }
        Some(Err(ffi::DS41_ERR_NOT_FOUND)) => {
            return "the compatibility form (memory credit unverified): this engine does not report the memory of its ranks"
        }
        Some(first) => first,
    };
    let mem = engine.prod.xs_mem.get_or_init(|| Arc::new(EngineMem::new_v1(first, asked, period)));
    cfg.rank_mem = Some(Box::new(Arc::clone(mem)));
    "the full form: the engine reports the memory of its ranks"
}

pub struct Config {
    key_digest: Option<[u8; 32]>,
    load_hosts: Option<[String; RANKS]>,
    maint_file: Option<PathBuf>,
    engine_gen: u64,
    rank_mem: Option<Box<dyn RankMemSource>>,
}

impl Config {
    pub fn open() -> Self {
        Self { key_digest: None, load_hosts: None, maint_file: None, engine_gen: new_engine_gen(), rank_mem: None }
    }
}

pub fn startup(cli: &Cli, bind_addr: &str, loopback: bool) -> Result<Config, String> {
    let key_digest = cli.api_key_file.as_deref().map(read_key_file).transpose()?;
    if key_digest.is_none() && !loopback {
        return Err(format!(
            "refusing to serve on non-loopback address '{bind_addr}' without --api-key-file"
        ));
    }
    let load_hosts = cli.load_hosts.as_deref().map(parse_load_hosts).transpose()?;
    Ok(Config {
        key_digest,
        load_hosts,
        maint_file: cli.maint_file.as_ref().map(PathBuf::from),
        ..Config::open()
    })
}

fn read_key_file(path: &str) -> Result<[u8; 32], String> {
    let raw = std::fs::read(path).map_err(|e| format!("--api-key-file {path}: {e}"))?;
    key_digest(path, &raw)
}

fn key_digest(path: &str, raw: &[u8]) -> Result<[u8; 32], String> {
    let key = raw.trim_ascii();
    if key.is_empty() {
        return Err(format!("--api-key-file {path}: the file is empty"));
    }
    if key.len() > MAX_KEY_BYTES {
        return Err(format!("--api-key-file {path}: the key is longer than {MAX_KEY_BYTES} bytes"));
    }
    if !key.iter().all(|b| (0x21..=0x7e).contains(b)) {
        return Err(format!(
            "--api-key-file {path}: the key must be printable ASCII without spaces"
        ));
    }
    Ok(sha256::digest(&[key]))
}

fn parse_load_hosts(value: &str) -> Result<[String; RANKS], String> {
    let names: Vec<String> = value.split(',').map(|s| s.trim().to_string()).collect();
    let valid = |name: &String| {
        !name.is_empty()
            && name.len() <= 64
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    let distinct = names.iter().enumerate().all(|(i, name)| !names[..i].contains(name));
    if names.len() != RANKS || !names.iter().all(valid) || !distinct {
        return Err(format!(
            "--load-hosts needs {RANKS} distinct comma-separated names of letters, digits, '.', '_' or '-'"
        ));
    }
    names.try_into().map_err(|_| "--load-hosts: internal error".to_string())
}

fn new_engine_gen() -> u64 {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let mut x = nanos ^ (u64::from(std::process::id()) << 32) ^ 0x9E37_79B9_7F4A_7C15;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    x.max(1)
}

static CONFIG: OnceLock<Config> = OnceLock::new();

pub fn install(mut cfg: Config, engine: &ffi::LoadedEngine) {
    let form = attach_rank_mem(&mut cfg, engine, RANK_MEM_PERIOD);
    eprintln!("ds41-serve: the load endpoint answers in {form}");
    if CONFIG.set(cfg).is_err() {
        die_config("internal error: the request gate already has a configuration");
    }
}

fn config() -> &'static Config {
    CONFIG.get_or_init(Config::open)
}

// ---------------------------------------------------------------------------------------------
// Per request
// ---------------------------------------------------------------------------------------------

pub(crate) fn gate_conn<B: EngineBackend>(
    backend: &B,
    req: String,
    writer: &mut impl Write,
    allow_keepalive: bool,
) -> (Option<String>, bool) {
    gate_with_conn(config(), backend, req, writer, allow_keepalive)
}

#[cfg(test)]
pub(crate) fn gate_with<B: EngineBackend>(
    cfg: &Config,
    backend: &B,
    req: String,
    writer: &mut impl Write,
) -> Option<String> {
    gate_with_conn(cfg, backend, req, writer, false).0
}

pub(crate) fn is_rdp_handshake_request(head: &str) -> bool {
    let mut parts = head.lines().next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("");
    let path = target.split_once('?').map_or(target, |(p, _)| p);
    if method != "GET" || path != "/health/load" {
        return false;
    }
    let mut hs = header_values(head, "x-ds-handshake");
    let Some(first_hs) = hs.next() else {
        return false;
    };
    if first_hs != "1" || hs.any(|v| v != "1") {
        return false;
    }
    let mut has_keep_alive = false;
    let mut has_close = false;
    for val in header_values(head, "connection") {
        for tok in val.split(',').map(str::trim) {
            if tok.eq_ignore_ascii_case("keep-alive") {
                has_keep_alive = true;
            } else if tok.eq_ignore_ascii_case("close") {
                has_close = true;
            }
        }
    }
    has_keep_alive && !has_close
}

pub(crate) fn handshake_has_forbidden_body_or_te(head: &str, body: &str) -> bool {
    if !body.is_empty() || header_values(head, "transfer-encoding").next().is_some() {
        return true;
    }
    header_values(head, "content-length").any(|v| {
        v.split(',').map(str::trim).any(|part| {
            !part.is_empty() && part.parse::<u64>().ok() != Some(0)
        })
    })
}

pub(crate) fn gate_with_conn<B: EngineBackend>(
    cfg: &Config,
    backend: &B,
    mut req: String,
    writer: &mut impl Write,
    allow_keepalive: bool,
) -> (Option<String>, bool) {
    let head_len = req.find("\r\n\r\n").unwrap_or(req.len());
    let is_head = req.starts_with("HEAD ");
    let reply_close = |writer: &mut _, response: &str| -> (Option<String>, bool) {
        (reply(writer, &crate::omit_body_for_head(is_head, response.to_string())), false)
    };
    let (method, path) = {
        let mut parts = req[..head_len].lines().next().unwrap_or("").split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let target = parts.next().unwrap_or("");
        (method, target.split_once('?').map_or(target, |(path, _)| path).to_string())
    };
    // Unauthenticated read-only probe whitelist: /health, /health/load, /health/vision (C07).
    let open = method == "GET" && matches!(path.as_str(), "/health" | "/health/load" | "/health/vision");
    let anthropic = path.starts_with("/anthropic/") || path.starts_with("/v1/messages");

    if let Some(want) = &cfg.key_digest {
        if !open && !key_presented(&req[..head_len], want) {
            return reply_close(writer, &unauthorized(anthropic));
        }
    }
    if method == "GET" && path == "/health/load" {
        let head = &req[..head_len];
        let body = req.split_once("\r\n\r\n").map_or("", |(_, b)| b);
        let want_keepalive = is_rdp_handshake_request(head);
        if want_keepalive && handshake_has_forbidden_body_or_te(head, body) {
            let err_body = r#"{"error":{"message":"GET /health/load handshake must not carry a body or Transfer-Encoding","type":"invalid_request_error","code":"invalid_request"}}"#;
            return reply_close(writer, &http_reply("400 Bad Request", "", err_body));
        }
        let (resp, keep_alive_ok) = load_reply_with_keepalive(cfg, backend, allow_keepalive && want_keepalive);
        let body_out = crate::omit_body_for_head(is_head, resp);
        if writer.write_all(body_out.as_bytes()).is_err() || writer.flush().is_err() {
            return (None, false);
        }
        return (None, keep_alive_ok);
    }
    if !open && header_values(&req[..head_len], "x-warm-nest-require-ram").any(is_truthy) {
        return reply_close(writer, &warm_nest_refusal(anthropic));
    }
    if path == "/anthropic/v1/messages" || path == "/anthropic/v1/messages/count_tokens" {
        if let Some(at) = req[..head_len].find("/anthropic/v1/messages") {
            req.replace_range(at..at + "/anthropic".len(), "");
        }
    }
    (Some(req), false)
}

fn reply<W: Write>(writer: &mut W, response: &str) -> Option<String> {
    let _ = writer.write_all(response.as_bytes());
    let _ = writer.flush();
    None
}

pub(crate) fn http_reply(status: &str, extra_headers: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

pub(crate) fn http_reply_keepalive(status: &str, extra_headers: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n{extra_headers}Content-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}",
        body.len()
    )
}

fn header_values<'a>(head: &'a str, name: &'a str) -> impl Iterator<Item = &'a str> {
    head.lines().skip(1).filter_map(move |line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

fn is_truthy(value: &str) -> bool {
    matches!(value, "1" | "true" | "TRUE" | "yes" | "YES")
}

// ---------------------------------------------------------------------------------------------
// Authentication
// ---------------------------------------------------------------------------------------------

fn key_presented(head: &str, want: &[u8; 32]) -> bool {
    let mut authorization = header_values(head, "authorization");
    let mut api_key = header_values(head, "x-api-key");
    let (first_auth, first_key) = (authorization.next(), api_key.next());
    if authorization.next().is_some() || api_key.next().is_some() {
        return false;
    }
    let bearer = first_auth.and_then(|value| {
        let (scheme, token) = value.split_once(' ')?;
        scheme.eq_ignore_ascii_case("bearer").then(|| token.trim())
    });
    let mut ok = false;
    for candidate in [bearer, first_key].into_iter().flatten() {
        ok |= key_matches(candidate.as_bytes(), want);
    }
    ok
}

fn key_matches(candidate: &[u8], want: &[u8; 32]) -> bool {
    if candidate.len() > MAX_KEY_BYTES {
        return false;
    }
    let got = sha256::digest(&[candidate]);
    let mut diff = 0u8;
    for (a, b) in got.iter().zip(want.iter()) {
        diff |= a ^ b;
    }
    diff == 0
}

fn unauthorized(anthropic: bool) -> String {
    let body = if anthropic {
        r#"{"type":"error","error":{"type":"authentication_error","message":"invalid or missing API key"}}"#
    } else {
        r#"{"error":{"message":"invalid or missing API key","type":"authentication_error","param":null,"code":"invalid_api_key"}}"#
    };
    http_reply("401 Unauthorized", "WWW-Authenticate: Bearer\r\n", body)
}

// ---------------------------------------------------------------------------------------------
// Warm nest
// ---------------------------------------------------------------------------------------------

fn warm_nest_refusal(anthropic: bool) -> String {
    let body = if anthropic {
        r#"{"type":"error","error":{"type":"overloaded_error","message":"warm_nest_reject:unsupported"}}"#
    } else {
        r#"{"error":{"message":"warm_nest_reject:unsupported","type":"server_error","param":null,"code":"warm_nest_rejected"}}"#
    };
    http_reply(
        "503 Service Unavailable",
        "Retry-After: 1\r\nX-DS-Warm-Nest-Reject: unsupported\r\nCache-Control: no-store\r\n",
        body,
    )
}

// ---------------------------------------------------------------------------------------------
// GET /health/load (Unified common serializer across all 200 branches)
// ---------------------------------------------------------------------------------------------

/// Where the numbers of the engine in /health/load are from (`engine_stats`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum EngineStats {
    Live,
    /// The engine answered before and does not now.
    Stale,
    /// It never did, or its library has no such function: the keys are there, with null.
    Unavailable,
}

pub(crate) struct LoadInputs<'a> {
    /// The operator's maintenance file exists or admin hold is active.
    pub maint: bool,
    /// The engine is healthy and the process is not shutting down.
    pub serving: bool,
    pub max_slots: u32,
    pub active_slots: u32,
    pub queued_reqs: u64,
    pub engine_gen: u64,
    pub hosts: Option<&'a [String; RANKS]>,
    pub rank_source: bool,
    pub ranks: Option<[(RankMem, u64); RANKS]>,
    pub math_prov_sig: u64,
    /// Of `prefill_rem_tokens`, `active_decode_reqs`, `disk_tier_active` and `disk_tier_used_bytes`.
    pub engine_stats: EngineStats,
    pub prefill_rem_tokens: u64,
    pub active_decode_reqs: u32,
    pub ewma_prefill_us_per_ktok: u64,
    pub ewma_prefill_accepted_samples: u64,
    pub ewma_prefill_rejected_samples: u64,
    pub ewma_prefill_stale_resets: u64,
    pub ewma_prefill_sample_age_s: Option<u64>,
    pub disk_tier_active: bool,
    pub disk_tier_used_bytes: u64,
    pub rdp_allow: Option<Vec<f32>>,
    pub rdp_audit_checked: u64,
    pub rdp_audit_errors: u64,
    /// The switches the engine runs with. `None`: it did not say, and the report has null for each.
    pub sched_switches: Option<crate::ffi::Ds41SchedSwitches>,
    /// True when ABI v5 external DiskImageSpool mode is active on the engine.
    pub img_spool: bool,
}

impl<'a> LoadInputs<'a> {
    #[allow(dead_code)]
    pub(crate) fn basic(
        maint: bool,
        serving: bool,
        max_slots: u32,
        active_slots: u32,
        queued_reqs: u64,
        engine_gen: u64,
        hosts: Option<&'a [String; RANKS]>,
        rank_source: bool,
        ranks: Option<[(RankMem, u64); RANKS]>,
    ) -> Self {
        Self {
            maint,
            serving,
            max_slots,
            active_slots,
            queued_reqs,
            engine_gen,
            hosts,
            rank_source,
            ranks,
            math_prov_sig: 0,
            engine_stats: EngineStats::Live,
            prefill_rem_tokens: 0,
            active_decode_reqs: 0,
            ewma_prefill_us_per_ktok: 0,
            ewma_prefill_accepted_samples: 0,
            ewma_prefill_rejected_samples: 0,
            ewma_prefill_stale_resets: 0,
            ewma_prefill_sample_age_s: None,
            disk_tier_active: false,
            disk_tier_used_bytes: 0,
            rdp_allow: None,
            rdp_audit_checked: 0,
            rdp_audit_errors: 0,
            sched_switches: None,
            img_spool: false,
        }
    }
}

fn format_rdp_allow(allow: &[f32]) -> String {
    let mut out = String::from("[");
    for (i, &v) in allow.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if v.fract() == 0.0 {
            let _ = write!(out, "{v:.1}");
        } else {
            let _ = write!(out, "{v}");
        }
    }
    out.push(']');
    out
}

/// Shared common serializer invoked across ALL 200 `/health/load` branches (normal, compat, maint/held).
/// Note: when `ewma_prefill_us_per_ktok == 0` (uncalibrated), `est_queue_wait_ms` MUST stay `0.0`
/// (never synthesize a hardcoded rate!) so `deepseek-router` (`engine.rs:5231` `raw_wait_ms <= 0.0`
/// and `13573`) retains its own peer-rate in-flight prefill estimate without under-pricing.
fn format_sched_switches(switches: Option<&crate::ffi::Ds41SchedSwitches>) -> String {
    let Some(s) = switches else {
        let keys = [
            "early_done", "late_pause", "pf_merge_held", "nested_prefill_enabled", "copy", "admit_k", "admit_ms", "pf_yield_new",
            "pf_merge", "slice", "reuse_exact", "bgate_a", "bgate_b", "pf_yield_ms",
        ];
        return format!("{{{}}}", keys.map(|k| format!("\"{k}\":null")).join(","));
    };
    format!(
        "{{\"early_done\":{},\"late_pause\":{},\"pf_merge_held\":{},\"nested_prefill_enabled\":{},\"copy\":{},\"admit_k\":{},\
         \"admit_ms\":{},\"pf_yield_new\":{},\"pf_merge\":{},\"slice\":{},\"reuse_exact\":{},\"bgate_a\":{:.1},\"bgate_b\":{:.1},\
         \"pf_yield_ms\":{:.1}}}",
        s.early_done != 0, s.late_pause != 0, s.pf_merge_held != 0, s.nested_prefill_enabled != 0, s.copy_spec != 0, s.admit_k,
        s.admit_ms, s.pf_yield_new, s.pf_merge, i32::from(s.slice_enabled != 0), i32::from(s.reuse_exact != 0), s.bgate_a, s.bgate_b,
        s.pf_yield_ms
    )
}

fn push_common_load_fields(b: &mut String, inp: &LoadInputs) {
    let est_wait_ms =
        (inp.prefill_rem_tokens as f64 * inp.ewma_prefill_us_per_ktok as f64) / 1_000_000.0;
    let allow_slice = inp.rdp_allow.as_deref().unwrap_or(&[0.0]);
    let _ = write!(
        b,
        ",\"rdp_selector_contract\":2,\"worker_instance_id\":\"{}\",\"rdp_allow\":{}",
        worker_instance_id(),
        format_rdp_allow(allow_slice)
    );
    // Never a guess: what the engine did not say is null, and `engine_stats` tells whether the rest is of now.
    let known = |value: &dyn std::fmt::Display| {
        if inp.engine_stats == EngineStats::Unavailable { "null".to_string() } else { value.to_string() }
    };
    let state = match inp.engine_stats {
        EngineStats::Live => "live",
        EngineStats::Stale => "stale",
        EngineStats::Unavailable => "unavailable",
    };
    let _ = write!(
        b,
        ",\"engine_stats\":\"{state}\",\"math_prov_sig\":\"0x{:016x}\",\"prefill_rem_tokens\":{},\"est_queue_wait_ms\":{},\"active_decode_reqs\":{},\
         \"ewma_prefill_us_per_ktok\":{},\"ewma_prefill_accepted_samples\":{},\"ewma_prefill_rejected_samples\":{},\
         \"ewma_prefill_stale_resets\":{},\"ewma_prefill_sample_age_s\":",
        inp.math_prov_sig,
        known(&inp.prefill_rem_tokens),
        known(&est_wait_ms),
        known(&inp.active_decode_reqs),
        inp.ewma_prefill_us_per_ktok,
        inp.ewma_prefill_accepted_samples,
        inp.ewma_prefill_rejected_samples,
        inp.ewma_prefill_stale_resets,
    );
    if inp.ewma_prefill_us_per_ktok > 0 {
        if let Some(age_s) = inp.ewma_prefill_sample_age_s {
            let _ = write!(b, "{age_s}");
        } else {
            b.push_str("null");
        }
    } else {
        b.push_str("null");
    }
    let (cluster_cap_rows, req_max_count, req_max_rows) = vision_cap_limits(inp.img_spool);
    let _ = write!(
        b,
        ",\"disk_tier_active\":{},\"disk_tier_used_bytes\":{},\
         \"sched_switches\":{},\
         \"chunked_vision\":true,\"cluster_img_cap_rows\":{cluster_cap_rows},\
         \"req_img_max_count\":{req_max_count},\"req_img_max_rows\":{req_max_rows},\
         \"img_max_h\":{IMG_MAX_H},\"img_pin_p\":{IMG_PIN_P},\"img_batch_b\":{IMG_BATCH_B},\
         \"tools_params_canonicalized\":{},\"loop_guard_cuts\":{},\"loop_guard_matches\":{},\
         \"rdp_audit_checked\":{},\"rdp_audit_errors\":{}",
        known(&inp.disk_tier_active),
        known(&inp.disk_tier_used_bytes),
        format_sched_switches(inp.sched_switches.as_ref()),
        crate::tools_canon::sorts(),
        crate::loop_guard::cuts(),
        crate::loop_guard::matches_total(),
        inp.rdp_audit_checked,
        inp.rdp_audit_errors,
    );
}

fn load_reply_with_keepalive<B: EngineBackend>(cfg: &Config, backend: &B, keep_alive: bool) -> (String, bool) {
    let maint_file = cfg.maint_file.as_ref().is_some_and(|p| p.try_exists().unwrap_or(true));
    let maint = maint_file || crate::admin_sock::is_held_global();
    let healthy = backend.is_healthy()
        && crate::host_credit::is_live()
        && !crate::SHUTDOWN_REQUESTED.load(Ordering::Acquire);
    let (max_slots, active_slots, queued_reqs) =
        (backend.max_slots(), backend.metrics_snapshot().active_slots, backend.queue_depth());
    let rt = backend.runtime_stats_snapshot();
    let rdp = backend.rdp_info_snapshot();
    let (rdp_allow, rdp_audit_checked, rdp_audit_errors) = if let Some(info) = rdp {
        if info.rdp_on != 0 {
            let n = (info.n_allow as usize).min(info.allow.len());
            let allow = if n > 0 { info.allow[..n].to_vec() } else { vec![0.0, 1.0] };
            (Some(allow), info.audit_checked, info.audit_errors)
        } else {
            (Some(vec![0.0]), 0, 0)
        }
    } else if backend.model_catalog().rdp {
        (Some(vec![0.0, 1.0]), 0, 0)
    } else {
        (Some(vec![0.0]), 0, 0)
    };
    let (mut ranks, v2_gen) = match cfg.rank_mem.as_ref() {
        Some(source) => source.sample_with_gen(),
        None => (None, 0),
    };
    let rt_gen = rt.as_ref().map(|s| s.engine_gen).filter(|&g| g != 0);
    if v2_gen != 0 && rt_gen.is_some_and(|rg| rg != v2_gen) {
        ranks = None;
    }
    let ewma_snap = backend.ewma_prefill_telemetry();
    let now = Instant::now();
    let now_mono_ns = mono_now_ns();
    let (ewma_us_per_ktok, ewma_sample_age_s) = ewma_snap.effective_at(now);
    let ranks = ranks.map(|samples| samples.map(|s| (s.mem, s.age_ms_at(now, now_mono_ns))));
    let inputs = LoadInputs {
        maint,
        serving: healthy,
        max_slots,
        active_slots,
        queued_reqs,
        engine_gen: rt_gen.unwrap_or_else(|| if v2_gen != 0 { v2_gen } else { cfg.engine_gen }),
        hosts: cfg.load_hosts.as_ref(),
        rank_source: cfg.rank_mem.is_some(),
        ranks,
        math_prov_sig: backend.math_prov_sig(),
        engine_stats: match rt {
            None => EngineStats::Unavailable,
            Some(_) if backend.runtime_stats_are_old() => EngineStats::Stale,
            Some(_) => EngineStats::Live,
        },
        prefill_rem_tokens: rt.as_ref().map_or(0, |s| s.prefill_rem_tokens),
        active_decode_reqs: rt.as_ref().map_or(0, |s| s.active_decode_reqs),
        ewma_prefill_us_per_ktok: ewma_us_per_ktok,
        ewma_prefill_accepted_samples: ewma_snap.accepted_samples,
        ewma_prefill_rejected_samples: ewma_snap.rejected_samples,
        ewma_prefill_stale_resets: ewma_snap.stale_resets,
        ewma_prefill_sample_age_s: ewma_sample_age_s,
        disk_tier_active: rt.as_ref().is_some_and(|s| s.disk_tier_active != 0),
        disk_tier_used_bytes: rt.as_ref().map_or(0, |s| s.disk_tier_used_bytes),
        rdp_allow,
        rdp_audit_checked,
        rdp_audit_errors,
        sched_switches: backend.sched_switches_snapshot(),
        img_spool: backend.img_spool_enabled(),
    };
    let (status, body) = load_body(&inputs);
    if status == 200 {
        let extra = "Cache-Control: no-store\r\nX-Ds-Images-Omitted: 0\r\n";
        if keep_alive {
            (http_reply_keepalive("200 OK", extra, &body), true)
        } else {
            (http_reply("200 OK", extra, &body), false)
        }
    } else {
        (http_reply("503 Service Unavailable", "Retry-After: 1\r\nCache-Control: no-store\r\n", &body), false)
    }
}

const LOAD_TAIL: &str = ",\"router_seq_causal_v1\":false,\"frontend\":\"ds41-serve\"}";

pub(crate) fn load_body(inp: &LoadInputs) -> (u16, String) {
    let mut b = String::with_capacity(1024);
    b.push_str("{\"schema_version\":2");
    if inp.maint {
        b.push_str(",\"engine_load_supported\":false,\"maint\":true");
        push_common_load_fields(&mut b, inp);
        b.push_str(LOAD_TAIL);
        return (200, b);
    }
    let full = match (inp.hosts, &inp.ranks) {
        (Some(hosts), Some(ranks)) if inp.rank_source => Some((hosts, ranks)),
        _ => None,
    };
    if !inp.serving || inp.max_slots == 0 || (inp.rank_source && full.is_none()) {
        b.push_str(",\"engine_load_supported\":false,\"maint\":false");
        b.push_str(LOAD_TAIL);
        return (503, b);
    }
    let _ = write!(
        b,
        ",\"engine_load_supported\":{},\"maint\":false,\"engine_gen\":\"{:016x}\",\"max_slots\":{},\"active_slots\":{},\"queued_reqs\":{}",
        full.is_some(),
        inp.engine_gen,
        inp.max_slots,
        inp.active_slots,
        inp.queued_reqs
    );
    push_common_load_fields(&mut b, inp);
    if let Some((hosts, ranks)) = full {
        let mut min_credit = Some(i64::MAX);
        b.push_str(",\"hosts\":[");
        for (i, (host, (rank, age_ms))) in hosts.iter().zip(ranks.iter()).enumerate() {
            let fresh = rank.readable() && *age_ms <= RANK_FRESH_MS;
            min_credit = min_credit.filter(|_| fresh).map(|m| m.min(rank.credit_mib));
            if i > 0 {
                b.push(',');
            }
            b.push_str("{\"host\":\"");
            crate::push_json_escaped(&mut b, host);
            if rank.readable() {
                let _ = write!(
                    b,
                    "\",\"mem_avail_gib\":{},\"mem_credit_gib\":{},\"at\":{}.{:03},\"fresh\":{}}}",
                    rank.avail_mib as f64 / MIB_PER_GIB,
                    rank.credit_mib as f64 / MIB_PER_GIB,
                    rank.sampled_unix_ms / 1000,
                    rank.sampled_unix_ms % 1000,
                    fresh
                );
            } else {
                b.push_str("\",\"mem_avail_gib\":0,\"mem_credit_gib\":null,\"at\":0,\"fresh\":false}");
            }
        }
        b.push(']');
        match min_credit {
            Some(credit) => {
                let _ = write!(b, ",\"min_mem_credit_gib\":{}", credit as f64 / MIB_PER_GIB);
            }
            None => b.push_str(",\"min_mem_credit_gib\":null"),
        }
    }
    b.push_str(LOAD_TAIL);
    (200, b)
}

// ---------------------------------------------------------------------------------------------
// The rest of what every request passes: priority, admin gate, X-Ds-Images-Omitted
// ---------------------------------------------------------------------------------------------

thread_local! {
    /// `x-ds-priority` of the request that this thread serves.
    static PRIORITY: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

/// The larger goes to the engine first.
pub fn priority() -> i32 {
    PRIORITY.with(|p| p.get())
}

fn parse_priority(raw: &str) -> Option<i32> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "high" => Some(50),
        "normal" => Some(0),
        "low" => Some(-50),
        number => number.parse::<i32>().ok().map(|v| v.clamp(-100, 100)),
    }
}

pub struct PriorityGuard(());

impl PriorityGuard {
    pub fn of(req: &str) -> Self {
        let head = req.split_once("\r\n\r\n").map_or(req, |(head, _)| head);
        let priority = header_values(head, "x-ds-priority").filter_map(parse_priority).last();
        PRIORITY.with(|p| p.set(priority.unwrap_or(0)));
        Self(())
    }
}

impl Drop for PriorityGuard {
    fn drop(&mut self) {
        PRIORITY.with(|p| p.set(0));
    }
}

/// Counts the request for `hold`, or refuses it while the server is held or has failed. `None`: answered.
pub fn admit(req: &str, writer: &mut impl Write) -> Option<Option<crate::admin_sock::InFlightGuard>> {
    let Some(gate) = crate::admin_sock::global() else { return Some(None) };
    let mut parts = req.split_whitespace();
    let (method, target) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let path = target.split_once('?').map_or(target, |(path, _)| path);
    if matches!(method, "GET" | "HEAD") && matches!(path, "/health" | "/health/vision") {
        return Some(None);
    }
    let state = match gate.try_begin_request() {
        Ok(guard) => return Some(Some(guard)),
        Err(state) => state.as_str(),
    };
    let body = if path.starts_with("/v1/messages") {
        format!(r#"{{"type":"error","error":{{"type":"overloaded_error","message":"server is {state}"}}}}"#)
    } else {
        format!(r#"{{"error":{{"message":"server is {state}","type":"server_error","code":"server_{state}"}}}}"#)
    };
    let response = http_reply("503 Service Unavailable", "Retry-After: 1\r\n", &body);
    let _ = writer.write_all(crate::omit_body_for_head(method == "HEAD", response).as_bytes());
    let _ = writer.flush();
    None
}

thread_local! {
    /// How many images the request of this thread has a placeholder for (`vision::Preparing::leave_out`).
    static IMAGES_OMITTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub fn set_images_omitted(n: usize) {
    IMAGES_OMITTED.set(n);
}

#[cfg(test)]
pub fn images_omitted_for_test() -> usize {
    IMAGES_OMITTED.get()
}

/// Puts `X-Ds-Images-Omitted: 0` into the head of every 200 that has none, and passes the rest through. The head arrives
/// in one piece; what has no end of a head in its first 16 KiB is left as it is.
pub struct ImagesOmitted<'a, W: Write> {
    inner: &'a mut W,
    head: Option<Vec<u8>>,
}

impl<'a, W: Write> ImagesOmitted<'a, W> {
    pub fn new(inner: &'a mut W) -> Self {
        set_images_omitted(0);
        Self { inner, head: Some(Vec::new()) }
    }
}

impl<W: Write> Write for ImagesOmitted<'_, W> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        const MAX_HEAD: usize = 16 * 1024;
        let Some(head) = &mut self.head else { return self.inner.write(data) };
        let from = head.len().saturating_sub(3);
        head.extend_from_slice(data);
        let end = head[from..].windows(4).position(|w| w == b"\r\n\r\n").map(|at| from + at);
        if end.is_none() && head.len() <= MAX_HEAD {
            return Ok(data.len());
        }
        let mut all = self.head.take().unwrap_or_default();
        if let Some(end) = end.filter(|_| all.starts_with(b"HTTP/1.1 200 ")) {
            if !String::from_utf8_lossy(&all[..end]).to_ascii_lowercase().contains("\r\nx-ds-images-omitted:") {
                let omitted = format!("\r\nX-Ds-Images-Omitted: {}", IMAGES_OMITTED.get());
                all.splice(end..end, omitted.into_bytes());
            }
        }
        self.inner.write_all(&all)?;
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.head.as_ref().is_some_and(|head| !head.is_empty()) {
            let head = self.head.take().unwrap_or_default();
            self.inner.write_all(&head)?;
        }
        self.inner.flush()
    }
}

/// Ensures every HTTP/1.1 response carries `X-DS-Worker-Instance: <32-hex>`.
pub struct WorkerInstanceWriter<'a, W: Write> {
    inner: &'a mut W,
    head: Option<Vec<u8>>,
}

impl<'a, W: Write> WorkerInstanceWriter<'a, W> {
    pub fn new(inner: &'a mut W) -> Self {
        Self { inner, head: Some(Vec::new()) }
    }
}

impl<W: Write> Write for WorkerInstanceWriter<'_, W> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        const MAX_HEAD: usize = 16 * 1024;
        let Some(head) = &mut self.head else { return self.inner.write(data) };
        let from = head.len().saturating_sub(3);
        head.extend_from_slice(data);
        let end = head[from..].windows(4).position(|w| w == b"\r\n\r\n").map(|at| from + at);
        if end.is_none() && head.len() <= MAX_HEAD {
            return Ok(data.len());
        }
        let mut all = self.head.take().unwrap_or_default();
        if let Some(end) = end.filter(|_| all.starts_with(b"HTTP/1.1 ") && !all.starts_with(b"HTTP/1.1 100 ")) {
            if !String::from_utf8_lossy(&all[..end]).to_ascii_lowercase().contains("\r\nx-ds-worker-instance:") {
                let hdr = format!("\r\nX-DS-Worker-Instance: {}", worker_instance_id());
                all.splice(end..end, hdr.into_bytes());
            }
        }
        self.inner.write_all(&all)?;
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.head.as_ref().is_some_and(|head| !head.is_empty()) {
            let head = self.head.take().unwrap_or_default();
            self.inner.write_all(&head)?;
        }
        self.inner.flush()
    }
}

pub(crate) fn with_worker_instance_header(mut resp: String) -> String {
    if resp.starts_with("HTTP/1.1 ") && !resp.starts_with("HTTP/1.1 100 ") {
        if let Some(end) = resp.find("\r\n\r\n") {
            if !resp[..end].to_ascii_lowercase().contains("\r\nx-ds-worker-instance:") {
                let hdr = format!("\r\nX-DS-Worker-Instance: {}", worker_instance_id());
                resp.insert_str(end, &hdr);
            }
        }
    }
    resp
}

// ---------------------------------------------------------------------------------------------
// GET /health/vision and the entries of GET /v1/models
// ---------------------------------------------------------------------------------------------

pub fn vision_health(native: bool) -> String {
    if let Some(client) = crate::external_vision::global() {
        let (ready, body) = crate::external_vision::health(client, native);
        let status = if ready { "200 OK" } else { "503 Service Unavailable" };
        return http_reply(status, "Cache-Control: no-store\r\n", &body);
    }
    let mode = if native { "native" } else { "off" };
    let body = format!(
        r#"{{"status":"ok","ready":{native},"vision_enabled":{native},"external_vision":false,"mode":"{mode}","generation":0}}"#
    );
    http_reply("200 OK", "Cache-Control: no-store\r\n", &body)
}

pub fn model_entries(
    catalog: &crate::ModelCatalog,
    max_len: usize,
    max_output_tokens: usize,
    default_output_tokens: usize,
    vision: bool,
) -> Vec<String> {
    let mut ids = Vec::new();
    for base in std::iter::once(&catalog.primary_id).chain(&catalog.aliases) {
        ids.push(base.clone());
        if catalog.rdp {
            ids.push(format!("{base}{}", crate::rdp::ALIAS));
        }
    }
    ids.extend(catalog.glp_id.clone());
    let root = crate::json_escape(&catalog.primary_id);
    let input = if vision { r#"["text","image"]"# } else { r#"["text"]"# };
    ids.iter()
        .map(|id| {
            let id = crate::json_escape(id);
            format!(
                r#"{{"id":"{id}","object":"model","created":0,"owned_by":"ds41","root":"{root}","max_model_len":{max_len},"name":"{id}","context_window":{max_len},"input_modalities":{input},"output_modalities":["text"],"reasoning_effort_presets":[0,25,50,75,100],"max_output_tokens":{max_output_tokens},"default_output_tokens":{default_output_tokens}}}"#
            )
        })
        .collect()
}

#[cfg(test)]
#[path = "xs_contract_tests.rs"]
mod tests;
